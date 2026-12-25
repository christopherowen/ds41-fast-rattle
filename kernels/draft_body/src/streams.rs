//! The four streams between the layers, in one kernel a step where the main model has several. A layer's output goes
//! into the streams by the row's mixing numbers. Their mix is the next layer's input, and gets its norm and its e4m3
//! codes in the same kernel. The numbers come from products of the streams, whose sums eight blocks share.

use crate::parts::{Word, e4m3x2, evict_first, floats, load_8, load_16, product, scale_for};
use crate::ring::State;
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::{DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract};
use cuda_device::{ptx_asm, thread, threadfence, warp};
use ds41_common::{HIDDEN, Quad, inverse, put};

/// Groups of eight values in a row.
const EIGHTS: usize = HIDDEN / 8;

/// The sum of a row's squares. While the squares are far from the limits of a float, they go into a float and what its
/// rounding loses, and otherwise into a double.
#[derive(Clone, Copy)]
struct Squares {
    high: f32,
    low: f32,
    rest: f64,
}

/// A sum of nothing.
const NONE: Squares = Squares { high: 0.0, low: 0.0, rest: 0.0 };

impl Squares {
    /// Adds the squares of two values.
    #[inline(always)]
    fn add(&mut self, pair: (f32, f32)) {
        self.add_one(float::mul_rn_f32(pair.0, pair.0));
        self.add_one(float::mul_rn_f32(pair.1, pair.1));
    }

    #[inline(always)]
    fn add_one(&mut self, x: f32) {
        let sum = self.high + x;
        let v = sum - self.high;
        self.low += (self.high - (sum - v)) + (x - v);
        self.high = sum;
    }

    /// Adds the squares of two values as doubles.
    #[inline(always)]
    fn add_wide(&mut self, pair: (f32, f32)) {
        self.rest += pair.0 as f64 * pair.0 as f64 + pair.1 as f64 * pair.1 as f64;
    }

    #[inline(always)]
    fn total(self) -> f64 {
        self.rest + (self.high as f64 + self.low as f64)
    }
}

/// Whether the square of one of two bf16 values may be out of a float's range.
#[inline(always)]
fn is_extreme(pair: u32) -> bool {
    let (a, b) = (pair & 0x7FFF, pair >> 16 & 0x7FFF);
    (a != 0 && a.wrapping_sub(0x2080) >= 0x3F00) | (b != 0 && b.wrapping_sub(0x2080) >= 0x3F00)
}

/// The sum of four values by their weights, in the C++ compiler's order.
#[inline(always)]
fn mix(by: [f32; 4], a: f32, b: f32, c: f32, d: f32) -> f32 {
    by[3].mul_add(d, by[2].mul_add(c, by[0].mul_add(a, by[1] * b)))
}

/// The sum of a warp's doubles, in lane 0.
macro_rules! warp_total {
    ($mine:expr) => {{
        let mut sum: f64 = $mine;
        sum += warp::shuffle_down_f64(sum, 16);
        sum += warp::shuffle_down_f64(sum, 8);
        sum += warp::shuffle_down_f64(sum, 4);
        sum += warp::shuffle_down_f64(sum, 2);
        sum += warp::shuffle_down_f64(sum, 1);
        sum
    }};
}

/// One over the root of the mean of `count` squares, whose sum is in eight parts.
macro_rules! inverse_root {
    ($of:ident, $count:expr, $epsilon:ident) => {{
        let mut sum = unsafe { $of[0] };
        each!(I in [1 2 3 4 5 6 7] {
            sum += unsafe { $of[I] };
        });
        (1.0 / (sum / $count as f64 + $epsilon as f64).sqrt()) as f32
    }};
}

/// Four values of a row by its scale and the norm's weights, which are either `wide` or `narrow`.
#[inline(always)]
fn normed_four(values: u64, wide: &[f32], narrow: &[u64], at: usize, by: f32) -> (u32, u32) {
    let (a, b) = convert::cvt_f32x2_bf16x2(values as u32);
    let (c, d) = convert::cvt_f32x2_bf16x2((values >> 32) as u32);
    let ((e, f), (g, h)) = if wide.is_empty() {
        let weights = narrow[at];
        (convert::cvt_f32x2_bf16x2(weights as u32), convert::cvt_f32x2_bf16x2((weights >> 32) as u32))
    } else {
        ((wide[at * 4], wide[at * 4 + 1]), (wide[at * 4 + 2], wide[at * 4 + 3]))
    };
    (convert::cvt_bf16x2_f32(e * (a * by), f * (b * by)), convert::cvt_bf16x2_f32(g * (c * by), h * (d * by)))
}

/// Norms a row, writes it, and writes its codes. Eight threads share a scale, and each has four values.
macro_rules! norm_and_quantize {
    ($mixed:ident, $by:ident, $row:ident, $thread:ident, $wide:ident, $narrow:ident => $normed:ident, $codes:ident,
     $scales:ident) => {
        each!(TURN in [0 1 2 3 4] {
            let at = TURN * 256 + $thread;
            let (low, high) = normed_four(unsafe { $mixed[at] }, $wide, $narrow, at, $by);
            put!($normed, $row * (HIDDEN / 4) + at, low as u64 | (high as u64) << 32);
            let ((a, b), (c, d)) = (convert::cvt_f32x2_bf16x2(low), convert::cvt_f32x2_bf16x2(high));
            let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
            most = most.max(warp::shuffle_xor_f32(most, 4));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            let scale = scale_for(most);
            let by = inverse(scale);
            put!($codes, $row * (HIDDEN / 4) + at, e4m3x2(a, b, by) | e4m3x2(c, d, by) << 16);
            if $thread % 8 == 0 {
                put!($scales, $row * (HIDDEN / 32) + at / 8, scale as u8);
            }
        });
    };
}

#[cuda_module]
pub mod start {
    use super::*;

    /// `dspark_dedup_embed_mhc_init_norm_quant_kernel` (ds41_dspark_body_opt.cuh:640): the embeddings of tokens, as all
    /// four streams, and as the first layer's input after its norm. Also the scale of each row's streams.
    ///
    /// The table is either `wide` or `narrow`, and so are the norm's weights. A token out of range counts as token 0.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 4 * 640 * tokens.len(), scales.len() == tokens.len(), normed.len() == 1280 * tokens.len(),
        codes.len() == 1280 * tokens.len(), code_scales.len() == 160 * tokens.len(), tokens.len() <= grid.x,
    ))]
    pub fn start_streams(
        tokens: &[i32], wide: &[Quad], narrow: &[u128], wide_norm: &[f32], narrow_norm: &[u64],
        mut streams: DisjointSlice<u128>, mut scales: DisjointSlice<f32>, mut normed: DisjointSlice<u64>,
        mut codes: DisjointSlice<u32>, mut code_scales: DisjointSlice<u8>, epsilon: f32,
    ) {
        static mut ROW: SharedArray<u64, 1280, 16> = SharedArray::UNINIT;
        static mut MIXED: SharedArray<u64, 1280, 16> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut MIXED_SQUARES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let known = if wide.is_empty() { narrow.len() / EIGHTS } else { wide.len() / (2 * EIGHTS) };
        let token = tokens[row] as usize;
        let token = if token < known { token } else { 0 };
        let mut squares = 0.0f64;
        let mut at = thread;
        while at < EIGHTS {
            let values = if wide.is_empty() {
                narrow[token * EIGHTS + at]
            } else {
                let (low, high) = (wide[(token * EIGHTS + at) * 2], wide[(token * EIGHTS + at) * 2 + 1]);
                let ([a, b, c, d], [e, f, g, h]) = (floats(low), floats(high));
                let (low, next) = (convert::cvt_bf16x2_f32(a, b), convert::cvt_bf16x2_f32(c, d));
                let (third, last) = (convert::cvt_bf16x2_f32(e, f), convert::cvt_bf16x2_f32(g, h));
                low as u128 | (next as u128) << 32 | (third as u128) << 64 | (last as u128) << 96
            };
            each!(STREAM in [0 1 2 3] {
                put!(streams, (row * 4 + STREAM) * EIGHTS + at, values);
            });
            // The mix of the streams by the weights 1, 0, 0 and 0.
            let mut mixed = 0u128;
            each!(I in [0 1 2 3] {
                let (a, b) = convert::cvt_f32x2_bf16x2((values >> (I * 32)) as u32);
                let pair = convert::cvt_bf16x2_f32(0.0f32.mul_add(a, a), 0.0f32.mul_add(b, b));
                let (a, b) = convert::cvt_f32x2_bf16x2(pair);
                squares += a as f64 * a as f64 + b as f64 * b as f64;
                mixed |= (pair as u128) << (I * 32);
            });
            unsafe {
                ROW[at * 2] = values as u64;
                ROW[at * 2 + 1] = (values >> 64) as u64;
                MIXED[at * 2] = mixed as u64;
                MIXED[at * 2 + 1] = (mixed >> 64) as u64;
            }
            at += 256;
        }
        thread::sync_threads();
        // The streams' squares, added as if they were read one stream after the other.
        let mut all = 0.0f64;
        let mut at = thread;
        while at < 4 * EIGHTS {
            let place = at % EIGHTS;
            each!(HALF in [0 1] {
                let values = unsafe { ROW[place * 2 + HALF] };
                let (a, b) = convert::cvt_f32x2_bf16x2(values as u32);
                all += a as f64 * a as f64 + b as f64 * b as f64;
                let (a, b) = convert::cvt_f32x2_bf16x2((values >> 32) as u32);
                all += a as f64 * a as f64 + b as f64 * b as f64;
            });
            at += 256;
        }
        let (all, squares) = (warp_total!(all), warp_total!(squares));
        if thread % 32 == 0 {
            unsafe {
                SQUARES[thread / 32] = all;
                MIXED_SQUARES[thread / 32] = squares;
            }
        }
        thread::sync_threads();
        if thread == 0 {
            let by = inverse_root!(SQUARES, (4 * HIDDEN), epsilon);
            put!(scales, row, by);
        } else if thread == 32 {
            let by = inverse_root!(MIXED_SQUARES, HIDDEN, epsilon);
            unsafe { SCALE[0] = by };
        }
        thread::sync_threads();
        let by = unsafe { SCALE[0] };
        norm_and_quantize!(MIXED, by, row, thread, wide_norm, narrow_norm => normed, codes, code_scales);
    }
}

/// Four bf16 values.
#[inline(always)]
fn four(it: u64) -> [f32; 4] {
    let (a, b) = convert::cvt_f32x2_bf16x2(it as u32);
    let (c, d) = convert::cvt_f32x2_bf16x2((it >> 32) as u32);
    [a, b, c, d]
}

/// The sum of a row, or a column, of the 4 x 4 numbers that 16 lanes have. `$first` is the lane of its first one.
macro_rules! line {
    ($value:ident, $mask:ident, $first:expr, $step:literal) => {{
        let first: u32 = $first;
        let a = warp::shuffle_f32_sync($mask, $value, first);
        let b = warp::shuffle_f32_sync($mask, $value, first + $step);
        let c = warp::shuffle_f32_sync($mask, $value, first + 2 * $step);
        let d = warp::shuffle_f32_sync($mask, $value, first + 3 * $step);
        a + b + c + d
    }};
}

/// Half a warp makes a row's mixing numbers: four weights for the layer's input, four for its output, and a 4 x 4
/// matrix whose rows and columns get sums of 1 by dividing 20 times. `$parts` has eight sums for each of the 24
/// numbers.
macro_rules! balance {
    ($row:ident, $thread:ident, $parts:ident, $scales:ident, $wide_factors:ident, $narrow_factors:ident,
     $wide_offsets:ident,
     $narrow_offsets:ident => $before:ident, $after:ident, $matrix:ident) => {{
        let place = $thread % 16;
        let base = ($thread & 16) as u32;
        let mask: u32 = 0xFFFF << base;
        let by = $scales[$row];
        let number = |at: usize| -> f32 {
            let at = ($row * 24 + at) * 2;
            let ([a, b, c, d], [e, f, g, h]) = (floats($parts[at].past_l1()), floats($parts[at + 1].past_l1()));
            (((a + b) + (c + d)) + ((e + f) + (g + h))) * by
        };
        if place < 4 {
            let first = number(place).mul_add(
                dense!($wide_factors, $narrow_factors, 0), dense!($wide_offsets, $narrow_offsets, place),
            );
            let second = number(4 + place).mul_add(
                dense!($wide_factors, $narrow_factors, 1), dense!($wide_offsets, $narrow_offsets, 4 + place),
            );
            put!($before, $row * 4 + place, 1.0 / (1.0 + (-first).exp()) + 1e-6);
            put!($after, $row * 4 + place, 2.0 / (1.0 + (-second).exp()));
        }
        let mut value = product(number(8 + place), dense!($wide_factors, $narrow_factors, 2))
            + dense!($wide_offsets, $narrow_offsets, 8 + place);
        let (across, down) = (base + (place as u32 & 12), base + place as u32 % 4);
        let a = warp::shuffle_f32_sync(mask, value, across);
        let b = warp::shuffle_f32_sync(mask, value, across + 1);
        let c = warp::shuffle_f32_sync(mask, value, across + 2);
        let d = warp::shuffle_f32_sync(mask, value, across + 3);
        value = (value - a.max(b).max(c.max(d))).exp();
        value = value / line!(value, mask, across, 1) + 1e-6;
        value /= line!(value, mask, down, 4) + 1e-6;
        let mut round = 1u32;
        while round < 20 {
            value /= line!(value, mask, across, 1) + 1e-6;
            value /= line!(value, mask, down, 4) + 1e-6;
            round += 1;
        }
        put!($matrix, $row * 16 + place, value);
    }};
}

/// `dspark_mhc_project_sinkhorn_kernel` (ds41_dspark_body_opt.cuh:829), for weights as floats and as bf16: the products
/// of each row's streams with 24 rows of weights. Each of the 192 blocks has an eighth of one row of weights, and
/// writes its sums to `parts`. With up to 8 rows, the last block to arrive makes the mixing numbers of them all, and
/// otherwise `balance_draft_mixes` does.
macro_rules! project {
    ($name:ident, $four:ty, $load:ident, $floats:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                streams.len() == 5120 * scales.len(), parts.len() == 48 * scales.len(), arrived.len() == 1,
                192 <= grid.x,
            ))]
            pub fn $name(
                streams: &[u64], weights: &[$four], scales: &[f32], parts: &[Word<Quad>], arrived: &[DeviceAtomicU32],
                wide_factors: &[f32], narrow_factors: &[u16], wide_offsets: &[f32], narrow_offsets: &[u16],
                mut before: DisjointSlice<f32>, mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
            ) {
                static mut SUMS: SharedArray<f32, 32> = SharedArray::UNINIT;
                static mut WEIGHTS: SharedArray<$four, 640, 16> = SharedArray::UNINIT;
                static mut IS_LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let block = thread::blockIdx_x() as usize;
                let (number, part) = (block % 24, block / 24);
                let thread = thread::threadIdx_x() as usize;
                let rows = scales.len();
                let mine = part * 640 + thread;
                let first = number * 5120 + mine;
                let policy = evict_first();
                // Multiplies up to eight rows from `$base` on, and writes the sums.
                macro_rules! multiply {
                    ($base:expr, $count:expr, |$at:ident| $weight:expr) => {{
                        let (base, count): (usize, usize) = ($base, $count);
                        let mut sums = [0.0f32; 8];
                        each!(TURN in [0 1 2 3 4] {
                            let $at = TURN;
                            let [a, b, c, d] = $floats($weight);
                            each!(I in [0 1 2 3 4 5 6 7] {
                                if I < count {
                                    let [e, f, g, h] = four(streams[(base + I) * 5120 + mine + TURN * 128]);
                                    let sum = e.mul_add(a, f.mul_add(b, sums[I]));
                                    sums[I] = g.mul_add(c, h.mul_add(d, sum));
                                }
                            });
                        });
                        each!(I in [0 1 2 3 4 5 6 7] {
                            if I < count {
                                let sum = warp_sum_down!(sums[I]);
                                if thread % 32 == 0 {
                                    unsafe { SUMS[I * 4 + thread / 32] = sum };
                                }
                            }
                        });
                        thread::sync_threads();
                        if thread < count {
                            let at = thread * 4;
                            let sum = unsafe { (SUMS[at] + SUMS[at + 1]) + (SUMS[at + 2] + SUMS[at + 3]) };
                            parts[((base + thread) * 24 + number) * 2 + part / 4].set_part(part % 4, sum);
                        }
                    }};
                }
                if rows > 8 {
                    each!(TURN in [0 1 2 3 4] {
                        unsafe { WEIGHTS[TURN * 128 + thread] = $load(&weights[first + TURN * 128], policy) };
                    });
                    thread::sync_threads();
                    let mut base = 0usize;
                    while base < rows {
                        multiply!(base, (rows - base).min(8), |at| unsafe { WEIGHTS[at * 128 + thread] });
                        base += 8;
                        if base < rows {
                            thread::sync_threads();
                        }
                    }
                    return;
                }
                let load = |at: usize| $load(&weights[first + at * 128], policy);
                let loaded = [load(0), load(1), load(2), load(3), load(4)];
                multiply!(0, rows, |at| loaded[at]);
                threadfence();
                thread::sync_threads();
                if thread == 0 {
                    let is_last = arrived[0].fetch_add(1, AcqRel) + 1 == thread::gridDim_x();
                    if is_last {
                        arrived[0].store(0, Relaxed);
                    }
                    unsafe { IS_LAST[0] = is_last as u32 };
                }
                thread::sync_threads();
                let row = thread / 16;
                if unsafe { IS_LAST[0] } != 0 && row < rows {
                    balance!(row, thread, parts, scales, wide_factors, narrow_factors, wide_offsets, narrow_offsets
                        => before, after, matrix);
                }
            }
        }
    };
}

project!(project_streams_wide, Quad, load_16, floats);
project!(project_streams_narrow, u64, load_8, four);

#[cuda_module]
pub mod balance {
    use super::*;

    /// `dspark_sinkhorn_tiles_kernel` (ds41_dspark_body_opt.cuh:809): the mixing numbers of more than 8 rows, from the
    /// sums that `project_streams_wide` or `project_streams_narrow` left. Half a warp has a row.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        parts.len() == 48 * scales.len(), before.len() == 4 * scales.len(), after.len() == 4 * scales.len(),
        matrix.len() == 16 * scales.len(), scales.len() <= 8 * grid.x,
    ))]
    pub fn balance_draft_mixes(
        parts: &[Word<Quad>], scales: &[f32], wide_factors: &[f32], narrow_factors: &[u16], wide_offsets: &[f32],
        narrow_offsets: &[u16], mut before: DisjointSlice<f32>, mut after: DisjointSlice<f32>,
        mut matrix: DisjointSlice<f32>,
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 8 + thread / 16;
        if row < scales.len() {
            balance!(row, thread, parts, scales, wide_factors, narrow_factors, wide_offsets, narrow_offsets
                => before, after, matrix);
        }
    }
}

/// Reads 16 bytes that the network card wrote from memory, not from a cache.
#[inline(always)]
fn fresh(from: &Word<Quad>) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cv.v4.b32 {%0, %1, %2, %3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Word<Quad>, clobber("memory")
        );
    }
    Quad(a, b, c, d)
}

/// The sum of the ranks' four floats at `at`.
#[inline(always)]
fn sum_of_ranks(slab: &[Word<Quad>], parts: [usize; 4], at: usize) -> [f32; 4] {
    let a = floats(fresh(&slab[parts[0] + at]));
    let b = floats(fresh(&slab[parts[1] + at]));
    let c = floats(fresh(&slab[parts[2] + at]));
    let d = floats(fresh(&slab[parts[3] + at]));
    [
        (a[0] + b[0]) + (c[0] + d[0]), (a[1] + b[1]) + (c[1] + d[1]), (a[2] + b[2]) + (c[2] + d[2]),
        (a[3] + b[3]) + (c[3] + d[3]),
    ]
}

/// Eight floats, rounded to bf16.
#[inline(always)]
fn round(low: [f32; 4], high: [f32; 4]) -> [u32; 4] {
    [
        convert::cvt_bf16x2_f32(low[0], low[1]), convert::cvt_bf16x2_f32(low[2], low[3]),
        convert::cvt_bf16x2_f32(high[0], high[1]), convert::cvt_bf16x2_f32(high[2], high[3]),
    ]
}

/// Adds a layer's output to the streams, mixes the next layer's input from them, and norms it.
///
/// `matrix` and `after` have the row's mixing numbers for the streams and for the output, and `before` those for the
/// next input. If `length` isn't 0, the streams and these numbers have only the first row of each of `drafts` drafts of
/// that length, and after them one row for all the others. `out`, `scales`, `mixed`, and `codes` with `code_scales` are
/// empty if nobody needs them.
macro_rules! update {
    ($(#[$doc:meta])* $name:ident, ($($more:ident: [$type:ty]),*), $open:expr,
     |$parts:ident, $rows:ident, $at:ident| $output:expr) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                streams.len() == 640 * after.len(), before.len() == after.len(), matrix.len() == 4 * after.len(),
                codes.len() == 8 * code_scales.len(), normed.len() <= 1280 * grid.x,
            ))]
            pub fn $name(
                $($more: &[$type],)* streams: &[u128], after: &[f32], matrix: &[f32], before: &[f32], wide: &[f32],
                narrow: &[u64], mut out: DisjointSlice<u128>, mut scales: DisjointSlice<f32>,
                mut normed: DisjointSlice<u64>, mut codes: DisjointSlice<u32>, mut code_scales: DisjointSlice<u8>,
                mut mixed: DisjointSlice<u128>, drafts: u32, length: u32, epsilon: f32,
            ) {
                static mut MIXED: SharedArray<u64, 1280, 16> = SharedArray::UNINIT;
                static mut NUMBERS: SharedArray<f32, 24> = SharedArray::UNINIT;
                static mut SQUARES: SharedArray<f64, 8> = SharedArray::UNINIT;
                static mut MIXED_SQUARES: SharedArray<f64, 8> = SharedArray::UNINIT;
                static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let block = thread::blockIdx_x();
                let row = block as usize;
                let thread = thread::threadIdx_x() as usize;
                let source = if length == 0 {
                    row
                } else if block % length == 0 {
                    (block / length) as usize
                } else {
                    drafts as usize
                };
                let $rows = normed.len() / (HIDDEN / 4);
                let Some($parts) = $open else { return };
                if thread < 16 {
                    unsafe { NUMBERS[thread] = matrix[source * 16 + thread] };
                } else if thread < 20 {
                    unsafe { NUMBERS[thread] = after[source * 4 + thread - 16] };
                } else if thread < 24 {
                    unsafe { NUMBERS[thread] = before[source * 4 + thread - 20] };
                }
                thread::sync_threads();
                let number = |at: usize| unsafe { NUMBERS[at] };
                let column = |at: usize| [number(at), number(at + 4), number(at + 8), number(at + 12)];
                let columns = [column(0), column(1), column(2), column(3)];
                let of_output = [number(16), number(17), number(18), number(19)];
                let to_mix = [number(20), number(21), number(22), number(23)];
                let (mut squares, mut mixed_squares) = (NONE, NONE);
                each!(TURN in [0 1 2] {
                    let turn = TURN * 256 + thread;
                    if turn < EIGHTS {
                        let first = source * 4 * EIGHTS + turn;
                        let old = [
                            streams[first], streams[first + EIGHTS], streams[first + 2 * EIGHTS],
                            streams[first + 3 * EIGHTS],
                        ];
                        let $at = row * EIGHTS + turn;
                        let output: [u32; 4] = $output;
                        let (mut new, mut mix_of) = ([0u128; 4], 0u128);
                        each!(I in [0 1 2 3] {
                            let (a, b) = convert::cvt_f32x2_bf16x2((old[0] >> (I * 32)) as u32);
                            let (c, d) = convert::cvt_f32x2_bf16x2((old[1] >> (I * 32)) as u32);
                            let (e, f) = convert::cvt_f32x2_bf16x2((old[2] >> (I * 32)) as u32);
                            let (g, h) = convert::cvt_f32x2_bf16x2((old[3] >> (I * 32)) as u32);
                            let (x, y) = convert::cvt_f32x2_bf16x2(output[I]);
                            let (mut pairs, mut extreme) = ([(0.0f32, 0.0f32); 4], false);
                            each!(J in [0 1 2 3] {
                                let pair = convert::cvt_bf16x2_f32(
                                    of_output[J].mul_add(x, mix(columns[J], a, c, e, g)),
                                    of_output[J].mul_add(y, mix(columns[J], b, d, f, h)),
                                );
                                extreme |= is_extreme(pair);
                                pairs[J] = convert::cvt_f32x2_bf16x2(pair);
                                new[J] |= (pair as u128) << (I * 32);
                            });
                            if !scales.is_empty() {
                                if extreme {
                                    each!(J in [0 1 2 3] {
                                        squares.add_wide(pairs[J]);
                                    });
                                } else {
                                    each!(J in [0 1 2 3] {
                                        squares.add(pairs[J]);
                                    });
                                }
                            }
                            let pair = convert::cvt_bf16x2_f32(
                                mix(to_mix, pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0),
                                mix(to_mix, pairs[0].1, pairs[1].1, pairs[2].1, pairs[3].1),
                            );
                            mix_of |= (pair as u128) << (I * 32);
                            if is_extreme(pair) {
                                mixed_squares.add_wide(convert::cvt_f32x2_bf16x2(pair));
                            } else {
                                mixed_squares.add(convert::cvt_f32x2_bf16x2(pair));
                            }
                        });
                        if !out.is_empty() {
                            each!(J in [0 1 2 3] {
                                put!(out, (row * 4 + J) * EIGHTS + turn, new[J]);
                            });
                        }
                        unsafe {
                            MIXED[turn * 2] = mix_of as u64;
                            MIXED[turn * 2 + 1] = (mix_of >> 64) as u64;
                        }
                        if !mixed.is_empty() {
                            put!(mixed, row * EIGHTS + turn, mix_of);
                        }
                    }
                });
                let (all, squares) = (warp_total!(squares.total()), warp_total!(mixed_squares.total()));
                if thread % 32 == 0 {
                    unsafe {
                        SQUARES[thread / 32] = all;
                        MIXED_SQUARES[thread / 32] = squares;
                    }
                }
                thread::sync_threads();
                if thread == 0 && !scales.is_empty() {
                    let by = inverse_root!(SQUARES, (4 * HIDDEN), epsilon);
                    put!(scales, row, by);
                } else if thread == 32 {
                    let by = inverse_root!(MIXED_SQUARES, HIDDEN, epsilon);
                    unsafe { SCALE[0] = by };
                }
                thread::sync_threads();
                let by = unsafe { SCALE[0] };
                if codes.is_empty() {
                    let mut at = thread;
                    while at < HIDDEN / 4 {
                        let (low, high) = normed_four(unsafe { MIXED[at] }, wide, narrow, at, by);
                        put!(normed, row * (HIDDEN / 4) + at, low as u64 | (high as u64) << 32);
                        at += 256;
                    }
                } else {
                    norm_and_quantize!(MIXED, by, row, thread, wide, narrow => normed, codes, code_scales);
                }
            }
        }
    };
}

update! {
    /// `dspark_mhc_post_update_norm_quant_256t_kernel` (ds41_dspark_body_opt.cuh:1027), for an output that this rank
    /// has as floats.
    update_draft_streams, (output: [Quad]), Some(()), |_parts, _rows, at| {
        round(floats(output[at * 2]), floats(output[at * 2 + 1]))
    }
}

update! {
    /// `dspark_ring_fused_mhc_epilogue_256t_kernel` (ds41_dspark_fast_body.cuh:451) for floats: the output is the sum
    /// of what the four ranks have sent. After a fault of the ring it does nothing.
    update_streams_from_sums, (state: [State], slab: [Word<Quad>]), state[0].parts(slab, false), |parts, _rows, at| {
        round(sum_of_ranks(slab, parts, at * 2), sum_of_ranks(slab, parts, at * 2 + 1))
    }
}

update! {
    /// `dspark_ring_fused_mhc_epilogue_256t_kernel` (ds41_dspark_fast_body.cuh:451) for bf16: each rank has added up
    /// and sent a quarter of the output's elements. After a fault of the ring it does nothing.
    update_streams_from_quarters, (state: [State], slab: [Word<Quad>]), state[0].parts(slab, true),
    |parts, rows, at| {
        let quarter = rows * EIGHTS / 4;
        let (part, first) = if at >= 3 * quarter {
            (parts[3], 3 * quarter)
        } else if at >= 2 * quarter {
            (parts[2], 2 * quarter)
        } else if at >= quarter {
            (parts[1], quarter)
        } else {
            (parts[0], 0)
        };
        let it = fresh(&slab[part + at - first]);
        [it.0, it.1, it.2, it.3]
    }
}
