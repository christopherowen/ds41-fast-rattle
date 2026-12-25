//! The head's i8 codes in two planes of four bits. The high plane alone gives the first bounds, from half the bytes. A
//! code is 8 (2 high - 15) + (low - 8). None of this runs unless a switch asks for it.

use crate::bounds::*;
use crate::device::*;
use crate::int8::{Codes, Fused, Tables, sum_of_block};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::bf16x2::Bf16x2;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{Grid, put};

/// 16 bytes in a token's row of a plane, and words in a row of X.
const PLANE: usize = WIDTH / 32;
const WORDS: usize = WIDTH / 2;
const TOKENS: usize = 64;
const STEPS: usize = WIDTH / 128;

/// Two of the high codes in a byte as bf16: `hi4x2_byte_to_bf16x2` (ds41_cert_head_tc_cuda.cuh:107).
#[inline(always)]
fn pair_of_high(byte: u32) -> u32 {
    let x = 0x4300_4300 | (byte & 0x0F) << 1 | (byte & 0xF0) << 13;
    Bf16x2::from_bits(x).sub(Bf16x2::from_bits(0x430F_430F)).to_bits()
}

/// Two of the low codes in a byte as bf16: `u4x2_byte_to_bf16x2` (ds41_dspark_int8_head.cuh:165).
#[inline(always)]
fn pair_of_low(byte: u32) -> u32 {
    let x = 0x4300_4300 | (byte & 0x0F) | (byte & 0xF0) << 12;
    Bf16x2::from_bits(x).sub(Bf16x2::from_bits(0x4308_4308)).to_bits()
}

/// Two i8 codes of a byte of each plane as bf16.
#[inline(always)]
fn pair_of_both(high: u32, low: u32) -> u32 {
    let first = ((high & 0x0F) << 4 | (low & 0x0F)) ^ 0x80;
    let second = ((high & 0xF0) | (low >> 4 & 0x0F)) ^ 0x80;
    pair_of_i8(first | second << 8)
}

/// Puts 32 weights of a token in place, for which four threads have the 128 of a step.
macro_rules! put_plane {
    ($half:ident, $to:ident, $stage:ident, $words:expr) => {
        let thread = thread::threadIdx_x() as usize;
        let (row, part) = (thread / 4, thread % 4);
        if part / 2 == $half {
            each!(I in [0 1 2 3] {
                $to.set(($stage * TOKENS + row) * 8 + (part % 2 * 4 + I ^ row % 8), joined($words(I)));
            });
        }
    };
}

/// Loads a thread's 16 bytes of a plane for a step.
#[inline(always)]
fn load_plane(plane: &[u128], first: usize, tokens: usize, step: usize, policy: u64) -> [u32; 4] {
    let thread = thread::threadIdx_x() as usize;
    let token = first + thread / 4;
    if step < STEPS && token < tokens {
        load_16(&plane[token * PLANE + step * 4 + thread % 4], policy)
    } else {
        [0; 4]
    }
}

/// The high plane.
#[derive(Clone, Copy)]
struct High<'a>(&'a [u128]);

impl Codes for High<'_> {
    const LATE: bool = false;

    #[inline(always)]
    fn load(self, part: usize, first: usize, tokens: usize, step: usize, policy: u64) -> [u32; 4] {
        if part == 0 { load_plane(self.0, first, tokens, step, policy) } else { [0; 4] }
    }

    #[inline(always)]
    fn put(self, codes: &[[u32; 4]; 2], half: usize, to: Shared<u128>, stage: usize) {
        put_plane!(half, to, stage, |i: usize| {
            let it = codes[0][i];
            [pair_of_high(it), pair_of_high(it >> 8), pair_of_high(it >> 16), pair_of_high(it >> 24)]
        });
    }
}

/// Both planes.
#[derive(Clone, Copy)]
struct Both<'a>(&'a [u128], &'a [u128]);

impl Codes for Both<'_> {
    const LATE: bool = false;

    #[inline(always)]
    fn load(self, part: usize, first: usize, tokens: usize, step: usize, policy: u64) -> [u32; 4] {
        load_plane(if part == 0 { self.0 } else { self.1 }, first, tokens, step, policy)
    }

    #[inline(always)]
    fn put(self, codes: &[[u32; 4]; 2], half: usize, to: Shared<u128>, stage: usize) {
        put_plane!(half, to, stage, |i: usize| {
            let (high, low) = (codes[0][i], codes[1][i]);
            [
                pair_of_both(high, low), pair_of_both(high >> 8, low >> 8), pair_of_both(high >> 16, low >> 16),
                pair_of_both(high >> 24, low >> 24),
            ]
        });
    }
}

#[cuda_module]
pub mod scan_high {
    use super::*;

    /// `p17c_cert_split_hi4_m16_pass1_kernel` (ds41_cert_head_tc_cuda.cuh:1289): the scan of `scan_int8_16` with the
    /// high plane and its bounds. `dots` gets the sums for `keep_by_low`, as with `STORE_DOT_HI4`, unless it is empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 3)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 640 * norms.len(), high.len() == 160 * scales.len(), bounds.len() == scales.len(),
        most.len() == norms.len() * scales.len(), best.len() == norms.len(), found.len() == norms.len(),
        scales.len() <= 64 * grid.x,
    ))]
    pub fn scan_high(
        x: &[u128], high: &[u128], scales: &[f32], bounds: &[f32], norms: &[f32], seeds: &[u64], positions: &[u64],
        temperatures: &[f32], mut dots: DisjointSlice<f32>, mut most: DisjointSlice<f32>, best: &[DeviceAtomicU64],
        found: &[DeviceAtomicU64], first: u32,
    ) {
        static mut BOARD: SharedArray<u128, 1280, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, tokens) = (norms.len(), scales.len());
        let start = thread::blockIdx_x() as usize * TOKENS;
        if start >= tokens {
            return;
        }
        let fused = unsafe {
            Fused::<_, 16, 8, 2, 1, 256>::new(x, High(high), rows, 0, tokens, start, &raw mut BOARD[0])
        };
        let sums = fused.scan([fused.load(0, 0), [0; 4]]);
        let tables = Tables { scales, bounds, norms, seeds, positions, temperatures, first };
        fused.choose(&sums, tables, &mut most, Some(&mut dots), best, found);
    }
}

#[cuda_module]
pub mod multiply_planes {
    use super::*;

    /// `p17c_cert_split_wide_yhat_kernel` (ds41_cert_head_tc_cuda.cuh:1672): the logits by both planes. A block has 64
    /// tokens and 16 rows of X.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 640 * rows, high.len() == 160 * scales.len(), low.len() == 160 * scales.len(),
        logits.len() == rows * scales.len(), scales.len() <= 64 * grid.x, rows <= 16 * grid.y,
    ))]
    pub fn multiply_planes(
        x: &[u128], high: &[u128], low: &[u128], scales: &[f32], mut logits: DisjointSlice<f32, Grid>, rows: u32,
    ) {
        static mut BOARD: SharedArray<u128, 1280, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, tokens, thread) = (rows as usize, scales.len(), thread::threadIdx_x() as usize);
        let (top, first) = (thread::blockIdx_y() as usize * 16, thread::blockIdx_x() as usize * TOKENS);
        if top >= rows || first >= tokens {
            return;
        }
        let fused = unsafe {
            Fused::<_, 16, 8, 2, 1, 256>::new(x, Both(high, low), rows, top, tokens, first, &raw mut BOARD[0])
        };
        let [sums] = fused.scan([fused.load(0, 0), fused.load(1, 0)]);
        each!(E in [0 1] {
            let token = first + thread / 32 * 8 + thread % 4 * 2 + E;
            each!(H in [0 1] {
                let row = top + thread % 32 / 4 + 8 * H;
                if row < rows && token < tokens {
                    put!(logits, row * tokens + token, sums[2 * H + E] * scales[token]);
                }
            });
        });
    }
}

/// An i8 code as one of the high plane and one of the low plane: `split_nibble_encode_i8` (ds41_cert_head_tc.hpp:527).
#[inline(always)]
fn split(code: i32) -> [u32; 2] {
    let it = code as u32 & 0xFF ^ 0x80;
    [it >> 4, it & 15]
}

/// What a weight misses if only the high plane counts.
#[inline(always)]
fn missed_by(high: u32, value: f32, scale: f32) -> f64 {
    value as f64 - float::mul_rn_f32((8 * (2 * high as i32 - 15)) as f32, scale) as f64
}

/// The code of a weight. Without a scale it is 0, and one that is no number gets the least.
#[inline(always)]
fn code_of(value: f32, by: f32) -> i32 {
    (value * by).round_ties_even().max(-127.0).min(127.0) as i32
}

/// A bound of a token's logits by the norm of what its codes miss and that of its weights.
#[inline(always)]
fn bound_of(missed: f64, norm: f64) -> f32 {
    next_up_or_inf((norm.mul_add(6.5e-4, missed.sqrt() * 1.001) + 1e-35) as f32)
}

#[cuda_module]
pub mod pack_planes {
    use super::*;

    /// `p17c_cert_split_nibble_build_from_bf16_kernel` (ds41_cert_head_tc_cuda.cuh:1195): both planes of a token's bf16
    /// weights, their scale, and the bounds of its logits by the high plane and by both.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == 2 * (scales.len() * half), high.len() == scales.len() * half, low.len() == scales.len() * half,
        high_bounds.len() == scales.len(), bounds.len() == scales.len(), scales.len() <= grid.x,
    ))]
    pub fn pack_planes(
        weights: &[u16], mut high: DisjointSlice<u8>, mut low: DisjointSlice<u8>, mut scales: DisjointSlice<f32>,
        mut high_bounds: DisjointSlice<f32>, mut bounds: DisjointSlice<f32>, half: u32,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MORE: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (token, lane, half) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, half as usize);
        if token >= scales.len() {
            return;
        }
        let row = &weights[2 * token * half..2 * token * half + 2 * half];
        let (mut most, mut sum) = (0.0f32, 0.0f64);
        let mut at = lane;
        while at < 2 * half {
            let value = convert::bf16_to_f32(row[at]);
            most = most.max(value.abs());
            sum = (value as f64).mul_add(value as f64, sum);
            at += 256;
        }
        each!(OFF in [16 8 4 2 1] {
            most = most.max(warp::shuffle_xor_f32(most, OFF as u32));
        });
        if lane % 32 == 0 {
            unsafe { MOST[lane / 32] = most };
        }
        let sum = unsafe { sum_of_block!(SUMS, lane, sum) };
        each!(WARP in [0 1 2 3 4 5 6 7] {
            most = most.max(unsafe { MOST[WARP] });
        });
        let scale = if most > 0.0 { most / 127.0 } else { 0.0 };
        let by = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let (mut missed, mut missed_high) = (0.0f64, 0.0f64);
        let mut at = lane;
        while at < half {
            let values = [convert::bf16_to_f32(row[2 * at]), convert::bf16_to_f32(row[2 * at + 1])];
            let codes = [code_of(values[0], by), code_of(values[1], by)];
            let [a, b] = [split(codes[0]), split(codes[1])];
            put!(high, token * half + at, (a[0] | b[0] << 4) as u8);
            put!(low, token * half + at, (a[1] | b[1] << 4) as u8);
            let first = values[0] as f64 - float::mul_rn_f32(codes[0] as f32, scale) as f64;
            let second = values[1] as f64 - float::mul_rn_f32(codes[1] as f32, scale) as f64;
            missed += first.mul_add(first, second * second);
            let (first, second) = (missed_by(a[0], values[0], scale), missed_by(b[0], values[1], scale));
            missed_high += first.mul_add(first, second * second);
            at += 256;
        }
        thread::sync_threads();
        let missed = unsafe { sum_of_block!(SUMS, lane, missed) };
        let missed_high = unsafe { sum_of_block!(MORE, lane, missed_high) };
        if lane == 0 {
            let norm = sum.sqrt();
            put!(scales, token, scale);
            put!(bounds, token, bound_of(missed, norm));
            put!(high_bounds, token, bound_of(missed_high, norm));
        }
    }
}

#[cuda_module]
pub mod pack_high {
    use super::*;

    /// `p17c_cert_build_decoupled_hi4_from_bf16_kernel` (ds41_cert_head_tc_cuda.cuh:1889): the high plane for a head
    /// that has i8 codes already, by its weights, and the bounds of the logits by this plane.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == 2 * (scales.len() * half), high.len() == scales.len() * half, bounds.len() == scales.len(),
        scales.len() <= grid.x,
    ))]
    pub fn pack_high(
        weights: &[u16], scales: &[f32], mut high: DisjointSlice<u8>, mut bounds: DisjointSlice<f32>, half: u32,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MORE: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let (token, lane, half) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, half as usize);
        if token >= scales.len() {
            return;
        }
        let row = &weights[2 * token * half..2 * token * half + 2 * half];
        let scale = scales[token];
        let by = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let (mut sum, mut missed) = (0.0f64, 0.0f64);
        let mut at = lane;
        while at < half {
            let values = [convert::bf16_to_f32(row[2 * at]), convert::bf16_to_f32(row[2 * at + 1])];
            let (first, second) = (values[0] as f64, values[1] as f64);
            sum += first.mul_add(first, second * second);
            let [a, b] = [split(code_of(values[0], by))[0], split(code_of(values[1], by))[0]];
            put!(high, token * half + at, (a | b << 4) as u8);
            let (first, second) = (missed_by(a, values[0], scale), missed_by(b, values[1], scale));
            missed += first.mul_add(first, second * second);
            at += 256;
        }
        let sum = unsafe { sum_of_block!(SUMS, lane, sum) };
        let missed = unsafe { sum_of_block!(MORE, lane, missed) };
        if lane == 0 {
            put!(bounds, token, bound_of(missed, sum.sqrt()));
        }
    }
}

#[cuda_module]
pub mod pack_high_of_int8 {
    use super::*;

    /// `p17c_cert_build_decoupled_hi4_from_int8_kernel` (ds41_cert_head_tc_cuda.cuh:1946): the same from the codes, for
    /// a head without its bf16 weights. The bounds follow from those of the codes.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        codes.len() == 2 * (scales.len() * half), code_bounds.len() == scales.len(),
        high.len() == scales.len() * half, bounds.len() == scales.len(), scales.len() <= grid.x,
    ))]
    pub fn pack_high_of_int8(
        codes: &[i8], scales: &[f32], code_bounds: &[f32], mut high: DisjointSlice<u8>, mut bounds: DisjointSlice<f32>,
        half: u32,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MORE: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let (token, lane, half) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, half as usize);
        if token >= scales.len() {
            return;
        }
        let row = &codes[2 * token * half..2 * token * half + 2 * half];
        // Sums of small whole numbers, which are exact in any order.
        let (mut of_low, mut of_high) = (0.0f64, 0.0f64);
        let mut at = lane;
        while at < half {
            let [a, b] = [split(row[2 * at] as i32), split(row[2 * at + 1] as i32)];
            put!(high, token * half + at, (a[0] | b[0] << 4) as u8);
            let (first, second) = (a[1] as i32 - 8, b[1] as i32 - 8);
            of_low += (first * first + second * second) as f64;
            let (first, second) = (2 * a[0] as i32 - 15, 2 * b[0] as i32 - 15);
            of_high += (first * first + second * second) as f64;
            at += 256;
        }
        let of_low = unsafe { sum_of_block!(SUMS, lane, of_low) };
        let of_high = unsafe { sum_of_block!(MORE, lane, of_high) };
        if lane == 0 {
            let scale = scales[token] as f64;
            let bound = (scale * 1.001).mul_add(of_low.sqrt(), code_bounds[token] as f64);
            let bound = (scale * 3.5e-4).mul_add(of_high.sqrt() * 8.0, bound) + 1e-35;
            put!(bounds, token, next_up_or_inf(f32_above(bound)));
        }
    }
}

/// Checks the tokens of a list again with better bounds, and lists those that may still win. A warp takes a token at a
/// time, and its first lanes load 64 weights at once. A list that was too short makes the new one too short as well.
macro_rules! keep_by {
    ($($name:ident [$($table:ident)*] $bounds:ident $per:literal $lanes:literal $doc:literal
        |$loaded:ident, $sub:ident, $t:ident| $pair:expr, |$sum:ident, $at:ident, $token:ident| $logit:expr,
        $bound:expr;)*
    ) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == 2560 * norms.len(), codes.len() == $per * scales.len(), $bounds.len() == scales.len(),
                best.len() == norms.len(), masks.len() == ids.len(), kept.len() == ids.len(),
                kept_masks.len() == ids.len(), blocks <= grid.x,
            ))]
            pub fn $name(
                x: &[u32], codes: &[u32], $($table: &[f32],)* scales: &[f32], $bounds: &[f32], norms: &[f32],
                seeds: &[u64], positions: &[u64], temperatures: &[f32], best: &[u64], ids: &[u32], masks: &[u32],
                count: &[u32], mut kept: DisjointSlice<u32>, mut kept_masks: DisjointSlice<u32>,
                kept_count: &[DeviceAtomicU32], blocks: u32, first: u32,
            ) {
                static mut ROWS: SharedArray<Row, 16> = SharedArray::UNINIT;
                static mut LEAST: SharedArray<f32, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (block, blocks, rows) = (thread::blockIdx_x() as usize, blocks as usize, norms.len());
                let thread = thread::threadIdx_x() as usize;
                if block >= blocks {
                    return;
                }
                let count = count[0] as i32;
                if count <= 0 || count as usize > ids.len() {
                    if block == 0 && thread == 0 {
                        kept_count[0].store(ids.len() as u32 + 1, Relaxed);
                    }
                    return;
                }
                let of_rows = unsafe { Shared::new(&raw mut ROWS[0], 16) };
                let least = unsafe { Shared::new(&raw mut LEAST[0], 16) };
                if thread < rows {
                    of_rows.set(thread, Row::at(thread, seeds, positions, temperatures, norms[thread]));
                    least.set(thread, f32_below(of_ordered(best[thread])));
                }
                thread::sync_threads();
                let (lane, g, $t) = (thread % 32, thread % 32 / 4, thread % 4);
                let mut $at = block * 8 + thread / 32;
                while $at < count as usize {
                    let ($token, mask) = (ids[$at] as usize, masks[$at] & ((1u32 << rows) - 1));
                    let (low, high) = (mask >> g & 1 != 0, mask >> (g + 8) & 1 != 0);
                    let of_low: &[u32; WORDS] = line(x, if low { g * WORDS } else { 0 });
                    let of_high: &[u32; WORDS] = line(x, if high { (g + 8) * WORDS } else { 0 });
                    let of_token: &[u32; $per] = line(codes, $token * $per);
                    let mut sums = [0.0f32; 4];
                    let mut step = 0usize;
                    while step < WIDTH / 64 {
                        let $loaded = if lane < $lanes { of_token[step * $lanes + lane] } else { 0 };
                        each!($sub in [0 1 2 3] {
                            let k = (step * 4 + $sub) * 8 + $t;
                            let a = [
                                if low { of_low[k] } else { 0 }, if high { of_high[k] } else { 0 },
                                if low { of_low[k + 4] } else { 0 }, if high { of_high[k + 4] } else { 0 },
                            ];
                            let pair = $pair;
                            sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, if g == 0 { pair } else { [0; 2] }) };
                        });
                        step += 1;
                    }
                    let mut stay = 0u32;
                    if $t == 0 {
                        let (scale, bound) = (scales[$token], $bound);
                        let id = first.wrapping_add($token as u32);
                        each!(H in [0 1] {
                            if [low, high][H] {
                                let ($sum, row) = (sums[2 * H], g + 8 * H);
                                let $at = row * scales.len() + $token;
                                let _ = $at;
                                let logit = float::mul_rn_f32($logit, scale);
                                if of_rows.get(row).bounds::<true>(logit, bound, id).1 >= least.get(row) {
                                    stay |= 1 << row;
                                }
                            }
                        });
                    }
                    let stay = warp::redux_sync_or(u32::MAX, stay);
                    if lane == 0 && stay != 0 {
                        let place = kept_count[0].fetch_add(1, Relaxed) as usize;
                        if place < kept.len() {
                            put!(kept, place, $token as u32);
                            put!(kept_masks, place, stay);
                        }
                    }
                    $at += blocks * 8;
                }
            }
        }
    )*};
}
keep_by! {
    keep_by_low [dots high_bounds] bounds 640 8
        "`p17c_cert_split_lo4_refine_m16_kernel` (ds41_cert_head_tc_cuda.cuh:1519): adds the low plane to `dots`."
        |loaded, SUB, t| [
            pair_of_low(warp::shuffle(loaded, SUB as u32 * 2) >> (t * 8)),
            pair_of_low(warp::shuffle(loaded, SUB as u32 * 2 + 1) >> (t * 8)),
        ],
        |sum, at, token| dots[at].mul_add(8.0, sum),
        float::add_rp_f32(bounds[token], float::mul_rp_f32(3.5e-4, high_bounds[token]));
    keep_by_int8 [] bounds 1280 16
        "`p17c_cert_flat_i8_refine_m16_kernel` (ds41_cert_head_tc_cuda.cuh:1996): the same with i8 codes."
        |loaded, SUB, t| [
            pair_of_i8(warp::shuffle(loaded, (SUB * 4 + t / 2) as u32) >> (t % 2 * 16)),
            pair_of_i8(warp::shuffle(loaded, (SUB * 4 + 2 + t / 2) as u32) >> (t % 2 * 16)),
        ],
        |sum, at, token| sum,
        bounds[token];
}
