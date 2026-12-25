//! From the end of one half of a layer to the start of the next, for a prefill's rows: the update of a row's four
//! streams, their projection to the next mixing numbers, and the next input, mixed, normalized and quantized.
//!
//! The paths and lines are those of ds41-fast. The kernels are those of include/ds41_prefill_mhc_direct_ag.cuh with
//! `PIPE`: they load the next eight values of a row while they work on these. Without `PIPE` the C++ kernels
//! compute the same.
//!
//! A row's streams have 5120 bf16 values each. The weights that project them to 24 numbers are three bf16 terms each,
//! as `split_weights` makes them.

use crate::each;
use crate::prim::{
    copy4, evict_first, evict_last, fp8x4, inverse_pair, inverse_rms, largest_x2, load4, scale_for_fp8, store2, store4,
};
use crate::{place, take};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Quad, put};

/// Words of 16 bytes in a stream of a row.
const STREAM: usize = 640;
/// Rows of a block.
const TILE: usize = 16;
/// Added to weights and to sums, so that they aren't zero: `kHcEps`.
const LITTLE: f32 = 1e-6;
/// Eight values that are zero.
const ZERO: Quad = Quad(0, 0, 0, 0);

/// The two bf16 values of a word.
#[inline(always)]
fn two(word: u32) -> (f32, f32) {
    convert::cvt_f32x2_bf16x2(word)
}

/// The four words of eight values.
#[inline(always)]
fn words(it: Quad) -> [u32; 4] {
    [it.0, it.1, it.2, it.3]
}

/// Two floats as the sum of three pairs of bf16: `dev_mhc_split_pair3_f32` (include/ds41_prefill_mhc_opt.cuh:33).
#[inline(always)]
fn in_three(x: f32, y: f32) -> [u32; 3] {
    let high = convert::cvt_bf16x2_f32(x, y);
    let (a, b) = two(high);
    let (x, y) = (x - a, y - b);
    let middle = convert::cvt_bf16x2_f32(x, y);
    let (a, b) = two(middle);
    [high, middle, convert::cvt_bf16x2_f32(x - a, y - b)]
}

/// Eight new values of a stream: those of the four old ones by four weights, and the layer's output by a fifth. The
/// sums have the order and the fused steps that nvcc gives `dev_mhc_mix_pair` (include/ds41_prefill_mhc_opt.cuh:22).
#[inline(always)]
fn update(by: [f32; 5], streams: [[u32; 4]; 4], sub: [u32; 4]) -> [u32; 4] {
    let mut out = [0u32; 4];
    each!(K in [0 1 2 3] {
        let (a, b, c) = (two(streams[0][K]), two(streams[1][K]), two(streams[2][K]));
        let (d, e) = (two(streams[3][K]), two(sub[K]));
        let x = by[2].mul_add(c.0, by[0].mul_add(a.0, by[1] * b.0));
        let y = by[2].mul_add(c.1, by[0].mul_add(a.1, by[1] * b.1));
        let x = by[4].mul_add(e.0, by[3].mul_add(d.0, x));
        let y = by[4].mul_add(e.1, by[3].mul_add(d.1, y));
        out[K] = convert::cvt_bf16x2_f32(x, y);
    });
    out
}

/// Whether a value of the pair is so small or large that its square may not be exact in f32.
#[inline(always)]
fn far(pair: u32) -> bool {
    let (a, b) = (pair & 0x7FFF, pair >> 16 & 0x7FFF);
    (a != 0) & (a.wrapping_sub(0x2080) >= 0x3F00) | (b != 0) & (b.wrapping_sub(0x2080) >= 0x3F00)
}

/// A float as f64, by its bits. The few f64 units are left to the sums (ds41_prefill_mhc_direct_ag.cuh:182).
#[inline(always)]
fn widened(x: f32) -> f64 {
    let bits = x.to_bits();
    let size = bits & 0x7FFF_FFFF;
    if size.wrapping_sub(0x0080_0000) >= 0x7F00_0000 {
        if size == 0 { f64::from_bits((bits as u64) << 32) } else { x as f64 }
    } else {
        let high = bits & 0x8000_0000 | (size >> 3) + 0x3800_0000;
        f64::from_bits((high as u64) << 32 | (bits << 29) as u64)
    }
}

/// The sum of some squares: `high` and `low` together are exact, and `rest` has those that f32 may not hold.
#[derive(Clone, Copy)]
struct Squares {
    high: f32,
    low: f32,
    rest: f64,
}

impl Squares {
    const NONE: Squares = Squares { high: 0.0, low: 0.0, rest: 0.0 };

    /// Adds a number to `high`, and to `low` what that rounded off.
    #[inline(always)]
    fn and(self, x: f32) -> Self {
        let sum = self.high + x;
        let part = sum - self.high;
        Squares { high: sum, low: self.low + ((self.high - (sum - part)) + (x - part)), rest: self.rest }
    }

    /// Adds eight squares, in f32 unless one is `far`, and otherwise in f64.
    #[inline(always)]
    fn and_of(mut self, pairs: [u32; 4]) -> Self {
        if !(far(pairs[0]) | far(pairs[1]) | far(pairs[2]) | far(pairs[3])) {
            each!(K in [0 1 2 3] {
                let (x, y) = two(pairs[K]);
                self = self.and(x * x).and(y * y);
            });
        } else {
            each!(K in [0 1 2 3] {
                let (x, y) = two(pairs[K]);
                self.rest += x as f64 * x as f64 + y as f64 * y as f64;
            });
        }
        self
    }

    /// The sum in f64.
    #[inline(always)]
    fn total(self) -> f64 {
        let most = widened(self.high) + widened(self.low);
        if self.rest == 0.0 { most } else { most + self.rest }
    }
}

/// Mixes eight values of the four streams. Returns the mixed values, and the sums of squares of the streams and of
/// the mixed values.
#[inline(always)]
fn mix(streams: [[u32; 4]; 4], premix: [f32; 4]) -> ([u32; 4], f64, f64) {
    let mut mixed = [(0.0f32, 0.0f32); 4];
    let mut squares = Squares::NONE;
    each!(S in [0 1 2 3] {
        each!(K in [0 1 2 3] {
            let (a, b) = two(streams[S][K]);
            mixed[K] = (premix[S].mul_add(a, mixed[K].0), premix[S].mul_add(b, mixed[K].1));
        });
        squares = squares.and_of(streams[S]);
    });
    let mut values = [0u32; 4];
    each!(K in [0 1 2 3] {
        values[K] = convert::cvt_bf16x2_f32(mixed[K].0, mixed[K].1);
    });
    (values, squares.total(), Squares::NONE.and_of(values).total())
}

/// Eight values by the norm's weights and the row's scale.
#[inline(always)]
fn normed(values: Quad, norm: Quad, by: f32) -> [u32; 4] {
    let (values, norm) = (words(values), words(norm));
    let mut out = [0u32; 4];
    each!(K in [0 1 2 3] {
        let ((x, y), (a, b)) = (two(values[K]), two(norm[K]));
        out[K] = convert::cvt_bf16x2_f32(a * (x * by), b * (y * by));
    });
    out
}

/// Adds the products of 64 columns of each stream to a warp's sums, one for each term of the weights.
///
/// # Safety
/// `rows` and `by` are in shared memory, with 512 and 2304 words. All lanes of the warp call it together.
#[device]
unsafe fn multiply_streams(
    mut sums: [[f32; 4]; 3], rows: *const Quad, by: *const Quad, thread: usize,
) -> [[f32; 4]; 3] {
    let (eight, lane) = (thread / 32, thread % 32);
    #[unroll]
    for stream in 0..4usize {
        #[unroll]
        for half in 0..2usize {
            unsafe {
                let x = rows.add((stream * TILE + lane % 16) * 8) as *const u32;
                let x_low = ldmatrix_x4(x.add(((half * 4 + lane / 16) ^ lane % 8) * 4));
                let x_high = ldmatrix_x4(x.add(((half * 4 + 2 + lane / 16) ^ lane % 8) * 4));
                #[unroll]
                for term in 0..3usize {
                    let y = by.add(((stream * 3 + term) * 24 + eight * 8 + lane % 8) * 8) as *const u32;
                    let y = ldmatrix_x4(y.add(((half * 4 + lane / 8) ^ lane % 8) * 4));
                    sums[term] = mma_m16n8k16_f32_bf16(sums[term], x_low, [y[0], y[1]]);
                    sums[term] = mma_m16n8k16_f32_bf16(sums[term], x_high, [y[2], y[3]]);
                }
            }
        }
    }
    sums
}

/// Forty sums of 128 columns each, added up as all of the model's projections add them: in fours, as pairs of pairs.
#[derive(Clone, Copy)]
struct Tree {
    one: [f32; 4],
    pair: [f32; 4],
    all: [f32; 4],
}

impl Tree {
    const NONE: Tree = Tree { one: [0.0; 4], pair: [0.0; 4], all: [0.0; 4] };

    /// Puts sum `at` into the tree.
    #[inline(always)]
    fn and(mut self, at: usize, sums: [[f32; 4]; 3]) -> Self {
        each!(K in [0 1 2 3] {
            let sum = sums[0][K] + (sums[1][K] + sums[2][K]);
            if at % 2 == 0 {
                self.one[K] = sum;
            } else if at % 4 == 1 {
                self.pair[K] = self.one[K] + sum;
            } else {
                self.all[K] += self.pair[K] + (self.one[K] + sum);
            }
        });
        self
    }
}

/// The sum of a value over the four lanes `first`, `first + step` and so on of half a warp.
#[inline(always)]
fn line(half: u32, value: f32, first: u32, step: u32) -> f32 {
    warp::shuffle_f32_sync(half, value, first)
        + warp::shuffle_f32_sync(half, value, first + step)
        + warp::shuffle_f32_sync(half, value, first + 2 * step)
        + warp::shuffle_f32_sync(half, value, first + 3 * step)
}

/// Half a warp's 4 x 4 matrix, which twenty rounds of Sinkhorn make doubly stochastic, as `balance_mixes` does it in
/// kernels/core. `value` is the lane's element, before e is raised to it.
#[inline(always)]
fn balance(lane: u32, value: f32) -> f32 {
    let half = 0xFFFF << (lane & 16);
    let (across, down) = (lane & 28, lane & 19);
    let (a, b) = (warp::shuffle_f32_sync(half, value, across), warp::shuffle_f32_sync(half, value, across + 1));
    let (c, d) = (warp::shuffle_f32_sync(half, value, across + 2), warp::shuffle_f32_sync(half, value, across + 3));
    let value = (value - a.max(b).max(c.max(d))).exp();
    let mut value = value / line(half, value, across, 1) + LITTLE;
    value /= line(half, value, down, 4) + LITTLE;
    let mut round = 1u32;
    while round < 20 {
        value /= line(half, value, across, 1) + LITTLE;
        value /= line(half, value, down, 4) + LITTLE;
        round += 1;
    }
    value
}

/// An element of a slice, for the macros below, which also take it from a `DisjointSlice` with `take!`.
macro_rules! element {
    ($of:ident, $at:expr) => {
        $of[$at]
    };
}

/// Copies `$each` numbers of each row of a tile to shared memory. Rows past the end get zeros.
macro_rules! share {
    ($to:ident, $get:ident, $from:ident, $each:literal, $tile:ident, $rows:ident, $thread:ident) => {
        let mut at = $thread;
        while at < TILE * $each {
            let row = $tile * TILE + at / $each;
            let value = if row < $rows { $get!($from, row * $each + at % $each) } else { 0.0 };
            unsafe { $to[at] = value };
            at += 128;
        }
    };
}

/// For each new stream of a row, the weights of the four old ones and of the layer's output.
macro_rules! weights_of {
    ($mix:ident, $post:ident, $own:ident) => {{
        let mut by = [[0.0f32; 5]; 4];
        each!(TO in [0 1 2 3] {
            each!(FROM in [0 1 2 3] {
                by[TO][FROM] = unsafe { $mix[$own * 16 + FROM * 4 + TO] };
            });
            by[TO][4] = unsafe { $post[$own * 4 + TO] };
        });
        by
    }};
}

/// Stores a number in `$other`, or in `$to` if `$other` is empty.
macro_rules! put_either {
    ($to:ident, $other:ident, $at:expr, $value:expr) => {
        if $other.len() > 0 {
            put!($other, $at, $value);
        } else {
            put!($to, $at, $value);
        }
    };
}

/// The shared memory of a block: a tile's streams, 64 columns of the weights, and a few numbers of each row.
macro_rules! rooms {
    () => {
        static mut ROWS: SharedArray<Quad, { 4 * TILE * 8 }, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<Quad, 2304, 16> = SharedArray::UNINIT;
        static mut PREMIX: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, { TILE * 2 }> = SharedArray::UNINIT;
    };
}

/// Where a block keeps its mixed rows until they are normalized: in `scratch`, where each block has 16 rows, in 16
/// rows of `x` that it uses again and again, or where the normalized ones go.
#[derive(Clone, Copy, PartialEq)]
enum Kept {
    InScratch,
    InOnePlace,
    InPlace,
}

/// The place of 16 bytes of a mixed row.
macro_rules! mixed_at {
    ($scratch:ident, $x:ident, $kept:ident, $tile:ident, $own:ident, $at:expr) => {
        if $kept == Kept::InScratch {
            place!($scratch, (thread::blockIdx_x() as usize * TILE + $own) * STREAM + $at, 1)
        } else if $kept == Kept::InOnePlace {
            place!($x, (thread::blockIdx_x() as usize * TILE + $own) * STREAM + $at, 1)
        } else {
            place!($x, ($tile * TILE + $own) * STREAM + $at, 1)
        }
    };
}

/// The first pass over a tile's rows. Every eight threads have a row, of which a thread takes eight values at a time.
/// `$load` loads its values at word `$at` of row `$row`, and `$streams` makes the new streams from them. The pass
/// stores the mixed values, and leaves one over the root mean squares in `INVERSE`: first those of all four streams
/// of each row, then those of the mixed rows. It makes the row's next weights from the 24 numbers.
macro_rules! mix_and_project {
    (
        $rows:ident, $premix:ident, $weights:ident, $factors:ident, $offsets:ident, $epsilon:ident,
        $scratch:ident, $x:ident, $kept:ident,
        $before:ident, $after:ident, $next_after:ident, $matrix:ident, $next_matrix:ident;
        |$tile:ident, $thread:ident, $row:ident, $own:ident| $share:block $by:block
        |$weights_of:ident, $at:ident, $policy:ident| $load:block
        |$loaded:ident| $streams:block
    ) => {
        let (warp, lane) = ($thread / 32, $thread % 32);
        let ($policy, last) = (evict_first(), evict_last());
        let (to_rows, to_by) = ((&raw mut ROWS).cast::<Quad>(), (&raw mut BY).cast::<Quad>());
        let column = $thread % 8;
        let there = $row < $rows;
        share!(PREMIX, element, $premix, 4, $tile, $rows, $thread);
        $share
        thread::sync_threads();

        let premix =
            unsafe { [PREMIX[$own * 4], PREMIX[$own * 4 + 1], PREMIX[$own * 4 + 2], PREMIX[$own * 4 + 3]] };
        let $weights_of = $by;
        let mut sums = [[0.0f32; 4]; 3];
        let mut tree = Tree::NONE;
        let (mut all_squares, mut x_squares) = (0.0f64, 0.0f64);
        let mut ahead = [ZERO; 6];
        if there {
            let $at = column;
            ahead = $load;
        }
        let mut part = 0usize;
        while part < 80 {
            each!(STEP in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17] {
                let at = STEP * 128 + $thread;
                unsafe { copy4(to_by.add(at), &$weights[part * 2304 + at], last) };
            });
            unsafe { cp_async_commit_group() };
            let mut streams = [[0u32; 4]; 4];
            if there {
                let $loaded = ahead;
                if part + 1 < 80 {
                    let $at = (part + 1) * 8 + column;
                    ahead = $load;
                }
                let $at = part * 8 + column;
                streams = $streams;
                let (values, squares, x_square) = mix(streams, premix);
                all_squares += squares;
                x_squares += x_square;
                let to = mixed_at!($scratch, $x, $kept, $tile, $own, $at);
                unsafe { store4(to, Quad(values[0], values[1], values[2], values[3]), last) };
            }
            each!(S in [0 1 2 3] {
                let it = Quad(streams[S][0], streams[S][1], streams[S][2], streams[S][3]);
                unsafe { *to_rows.add((S * TILE + $own) * 8 + (column ^ $own % 8)) = it };
            });
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            if warp < 3 {
                sums = unsafe { multiply_streams(sums, to_rows, to_by, $thread) };
                if part % 2 == 1 {
                    tree = tree.and(part / 2, sums);
                    sums = [[0.0; 4]; 3];
                }
            }
            thread::sync_threads();
            part += 1;
        }

        each!(FAR in [4 2 1] {
            all_squares += warp::shuffle_xor_f64(all_squares, FAR as u32);
            x_squares += warp::shuffle_xor_f64(x_squares, FAR as u32);
        });
        if column == 0 {
            unsafe {
                INVERSE[$own] = inverse_rms(all_squares, 4 * 5120, $epsilon);
                INVERSE[TILE + $own] = inverse_rms(x_squares, 5120, $epsilon);
            }
        }
        thread::sync_threads();

        // The streams are done with, so the 24 numbers of each row take their place.
        let numbers = to_rows.cast::<f32>();
        if warp < 3 {
            each!(K in [0 1 2 3] {
                let place = lane / 4 + K / 2 * 8;
                let number = warp * 8 + lane % 4 * 2 + K % 2;
                unsafe { *numbers.add(place * 24 + number) = tree.all[K] * INVERSE[place] };
            });
        }
        thread::sync_threads();
        each!(SECOND in [0 1] {
            let place = SECOND * 8 + $thread / 16;
            let row = $tile * TILE + place;
            if row < $rows {
                let its = lane % 16;
                let number = |at: usize| unsafe { *numbers.add(place * 24 + at) };
                if its < 4 {
                    let first = number(its).mul_add($factors[0], $offsets[its]);
                    let second = number(4 + its).mul_add($factors[1], $offsets[4 + its]);
                    put!($before, row * 4 + its, 1.0 / (1.0 + (-first).exp()) + LITTLE);
                    put_either!($after, $next_after, row * 4 + its, 2.0 / (1.0 + (-second).exp()));
                }
                let value = number(8 + its).mul_add($factors[2], $offsets[8 + its]);
                put_either!($matrix, $next_matrix, row * 16 + its, balance(lane as u32, value));
            }
        });
        thread::sync_threads();
    };
}

/// The second pass over a tile's rows: normalizes the mixed values, stores them if `$keep`, and stores their e4m3
/// codes with a scale for each 32, in `$codes` and `$scales` and in the row's packet of `$stride` words.
macro_rules! norm_and_quantize {
    (
        $rows:ident, $norm:ident, $scratch:ident, $x:ident, $kept:ident, $keep:expr, $norm_last:literal, $codes:ident,
        $scales:ident, $packed:ident, $stride:ident, $tile:ident, $thread:ident, $row:ident, $own:ident
    ) => {
        let (policy, last) = (evict_first(), evict_last());
        let column = $thread % 8;
        let there = $row < $rows;
        let dies = $kept != Kept::InPlace;
        let by = unsafe { INVERSE[TILE + $own] };
        // The streams' room again: 64 codes and 160 scales for each row.
        let room = (&raw mut ROWS).cast::<Quad>();
        let its_codes = unsafe { room.add($own * 4) };
        let its_scales = unsafe { room.add(64 + $own * 10) }.cast::<u8>();
        let mut part = 0usize;
        while part < 80 {
            let at = part * 8 + column;
            let mut values = [0u32; 4];
            let mut most = 0.0f32;
            if there {
                let from = mixed_at!($scratch, $x, $kept, $tile, $own, at);
                let from = load4(unsafe { &*from }, if dies { last } else { policy });
                values = normed(from, $norm[at], by);
                let largest =
                    largest_x2(largest_x2(largest_x2(largest_x2(0, values[0]), values[1]), values[2]), values[3]);
                let (a, b) = two(largest);
                most = a.max(b);
                if $keep {
                    let it = Quad(values[0], values[1], values[2], values[3]);
                    let policy = if $norm_last { last } else { policy };
                    unsafe { store4(place!($x, $row * STREAM + at, 1), it, policy) };
                }
            }
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            if there {
                let scale = scale_for_fp8(most);
                let by = inverse_pair(scale);
                let it = [fp8x4(values[0], values[1], by), fp8x4(values[2], values[3], by)];
                unsafe { *its_codes.cast::<[u32; 2]>().add(column) = it };
                if column % 4 == 0 {
                    unsafe { *its_scales.add(part * 2 + column / 4) = scale as u8 };
                }
            }
            warp::sync_mask(u32::MAX);
            if dies && there && column == 0 {
                let line = mixed_at!($scratch, $x, $kept, $tile, $own, part * 8);
                if line as u64 % 128 == 0 {
                    unsafe { crate::experts::discard(line) };
                }
            }
            if there && column % 2 == 0 {
                let it = unsafe { *its_codes.add(column / 2) };
                let to = part * 4 + column / 2;
                if $codes.len() > 0 {
                    unsafe { store4(place!($codes, $row * 320 + to, 1), it, policy) };
                }
                if $packed.len() > 0 {
                    unsafe { store4(place!($packed, $row * $stride as usize + to, 1), it, policy) };
                }
            }
            // The next part's codes take the place of these, which all must have read by then.
            warp::sync_mask(u32::MAX);
            part += 1;
        }
        thread::sync_threads();
        let mut at = $thread;
        while at < TILE * 10 {
            let row = $tile * TILE + at / 10;
            if row < $rows {
                let it = unsafe { *room.add(64 + at) };
                if $scales.len() > 0 {
                    unsafe { store4(place!($scales, row * 10 + at % 10, 1), it, policy) };
                }
                if $packed.len() > 0 {
                    unsafe { store4(place!($packed, row * $stride as usize + 320 + at % 10, 1), it, policy) };
                }
            }
            at += 128;
        }
        thread::sync_threads();
    };
}

/// If nobody needs the normalized rows, a block uses 16 rows of `x` again and again. Only a grid that goes over the
/// tiles in turns has these for itself.
#[inline(always)]
fn kept_in(scratch: usize, rows: usize, keep_norm: u32) -> Kept {
    if scratch > 0 {
        Kept::InScratch
    } else if keep_norm == 0 && thread::gridDim_x() as usize * TILE <= rows {
        Kept::InOnePlace
    } else {
        Kept::InPlace
    }
}

#[cuda_module]
pub mod split {
    use super::*;

    /// `rt_mhc_presplit_hc_fn_f32_p21b_kernel` (include/ds41_prefill_mhc_direct_ag.cuh:145): the 24 columns of f32
    /// weights as sums of three bf16, in the order in which the kernels below copy them: for each 64 of a stream, for
    /// each stream, the three terms. The eight words of a column are turned by its number, which spares the tensor
    /// core's loads bank conflicts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == 122880, split.len() == 368640, 80 <= grid.x,
    ))]
    pub fn split_weights(weights: &[[f32; 4]], mut split: DisjointSlice<[f32; 2]>) {
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let last = evict_last();
        each!(STEP in [0 1 2 3 4 5] {
            let at = STEP * 256 + thread;
            let (number, stream, four) = (at / 64, at / 16 % 4, at % 16);
            let it = weights[(number * 4 + stream) * (2 * STREAM) + part * 16 + four];
            let (one, two) = (in_three(it[0], it[1]), in_three(it[2], it[3]));
            let to = (part * 2304 + (stream * 72 + number) * 8 + (four / 2 ^ number % 8)) * 2 + four % 2;
            each!(TERM in [0 1 2] {
                let pair = [f32::from_bits(one[TERM]), f32::from_bits(two[TERM])];
                unsafe { store2(place!(split, to + TERM * 384, 1), pair, last) };
            });
        });
    }
}

#[cuda_module]
pub mod start {
    use super::*;

    /// `rt_mhc_p21b_128t_kernel<2, false, false>` and `<2, false, true>` (include/ds41_prefill_mhc_direct_ag.cuh:278):
    /// the start of a layer. From the four streams of a row it makes the weights `before`, `after` and `matrix` for
    /// the first half's end, and the half's input, mixed by `premix` and normalized, as e4m3 codes with a scale for
    /// each 32. `x` gets the normalized rows only if `keep_norm` isn't 0. `scratch`, if any, has 16 rows for each
    /// block. The host passes the layer's three factors and 24 offsets in f32, which holds each of the C++ kernel's
    /// types exactly.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, premix.len() == 4 * rows, weights.len() == 184320, norm.len() == 640,
        factors.len() == 3, offsets.len() == 24, x.len() == 640 * rows,
    ))]
    pub fn start_layer(
        streams: &[Quad], premix: &[f32], weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad],
        mut before: DisjointSlice<f32>, mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
        mut scratch: DisjointSlice<Quad>, mut x: DisjointSlice<Quad>, mut codes: DisjointSlice<Quad>,
        mut scales: DisjointSlice<Quad>, mut packed: DisjointSlice<Quad>, stride: u32, rows: u32, epsilon: f32,
        keep_norm: u32,
    ) {
        rooms!();
        let _ = launch;
        let rows = rows as usize;
        let thread = thread::threadIdx_x() as usize;
        let kept = kept_in(scratch.len(), rows, keep_norm);
        let own = thread / 8;
        let mut tile = thread::blockIdx_x() as usize;
        while tile * TILE < rows {
            let row = tile * TILE + own;
            mix_and_project!(
                rows, premix, weights, factors, offsets, epsilon, scratch, x, kept,
                before, after, after, matrix, matrix;
                |tile, thread, row, own| {} {}
                |_by, at, policy| {
                    let from = row * (4 * STREAM) + at;
                    let mut it = [ZERO; 6];
                    each!(S in [0 1 2 3] {
                        it[S] = load4(&streams[from + S * STREAM], policy);
                    });
                    it
                }
                |it| { [words(it[0]), words(it[1]), words(it[2]), words(it[3])] }
            );
            norm_and_quantize!(
                rows, norm, scratch, x, kept, keep_norm != 0, false, codes, scales, packed, stride, tile, thread, row,
                own
            );
            tile += thread::gridDim_x() as usize;
        }
    }
}

/// The kernels that end a layer's first half and start its second one.
macro_rules! between {
    ($(#[doc = $doc:literal])* $name:ident, $norm_later:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                streams.len() == 2560 * rows, sub.len() == 640 * rows, after.len() == 4 * rows,
                matrix.len() == 16 * rows, premix.len() == 4 * rows, weights.len() == 184320, norm.len() == 640,
                factors.len() == 3, offsets.len() == 24, x.len() == 640 * rows,
            ))]
            pub fn $name(
                streams: &[Quad], sub: &[Quad], mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
                premix: &[f32], weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad],
                mut new_streams: DisjointSlice<Quad>, mut before: DisjointSlice<f32>,
                mut next_after: DisjointSlice<f32>, mut next_matrix: DisjointSlice<f32>,
                mut scratch: DisjointSlice<Quad>, mut x: DisjointSlice<Quad>, mut codes: DisjointSlice<Quad>,
                mut scales: DisjointSlice<Quad>, mut packed: DisjointSlice<Quad>, stride: u32,
                mut inverse: DisjointSlice<f32>, rows: u32, epsilon: f32,
            ) {
                rooms!();
                static mut MIX: SharedArray<f32, { TILE * 16 }> = SharedArray::UNINIT;
                static mut POST: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
                let _ = launch;
                let rows = rows as usize;
                let thread = thread::threadIdx_x() as usize;
                let kept = if $norm_later { Kept::InPlace } else { kept_in(scratch.len(), rows, 1) };
                let own = thread / 8;
                let mut tile = thread::blockIdx_x() as usize;
                while tile * TILE < rows {
                    let row = tile * TILE + own;
                    mix_and_project!(
                        rows, premix, weights, factors, offsets, epsilon, scratch, x, kept,
                        before, after, next_after, matrix, next_matrix;
                        |tile, thread, row, own| {
                            share!(MIX, take, matrix, 16, tile, rows, thread);
                            share!(POST, take, after, 4, tile, rows, thread);
                        }
                        { weights_of!(MIX, POST, own) }
                        |by, at, policy| {
                            let from = row * (4 * STREAM) + at;
                            let mut it = [ZERO; 6];
                            each!(S in [0 1 2 3] {
                                it[S] = load4(&streams[from + S * STREAM], policy);
                            });
                            it[4] = load4(&sub[row * STREAM + at], policy);
                            it
                        }
                        |it| {
                            let old = [words(it[0]), words(it[1]), words(it[2]), words(it[3])];
                            let mut new = [[0u32; 4]; 4];
                            each!(S in [0 1 2 3] {
                                new[S] = update(by[S], old, words(it[4]));
                                if new_streams.len() > 0 {
                                    let to = place!(new_streams, (row * 4 + S) * STREAM + at, 1);
                                    let it = Quad(new[S][0], new[S][1], new[S][2], new[S][3]);
                                    unsafe { store4(to, it, policy) };
                                }
                            });
                            new
                        }
                    );
                    if $norm_later {
                        if thread % 8 == 0 && row < rows {
                            let its = unsafe { INVERSE[TILE + own] };
                            put!(inverse, row, its);
                        }
                    } else {
                        norm_and_quantize!(
                            rows, norm, scratch, x, kept, true, true, codes, scales, packed, stride, tile, thread, row,
                            own
                        );
                    }
                    tile += thread::gridDim_x() as usize;
                }
            }
        }
    };
}

between!(
    /// `rt_mhc_p21b_128t_kernel<0, false, false>` and `<0, false, true>`
    /// (include/ds41_prefill_mhc_direct_ag.cuh:278): between a layer's halves. It updates the streams with the output
    /// `sub` of the first half by the weights `after` and `matrix`, and does the rest as `start_layer` does it, with
    /// the normalized rows in `x`. The new streams go to `new_streams` if it isn't empty; else the end of the layer
    /// computes them again. The next weights go to `next_after` and `next_matrix`, or replace the old ones if these
    /// are empty. The codes and scales go to `codes` and `scales`, to a packet of `stride` words for each row, or to
    /// both.
    between_halves, false
);
between!(
    /// `rt_mhc_p21b_128t_kernel<0, true, false>` and `<0, true, true>` (include/ds41_prefill_mhc_direct_ag.cuh:278):
    /// the same, but `x` gets the mixed rows as they are, and `inverse` one over their root mean squares. The
    /// router's kernel then normalizes them. `scratch` and what the codes would go to aren't used.
    between_halves_and_norm_later, true
);

#[cuda_module]
pub mod end {
    use super::*;

    /// `rt_mhc_p21b_128t_kernel<1, false, false>` and `<1, false, true>` (include/ds41_prefill_mhc_direct_ag.cuh:278):
    /// the end of a layer and the start of the next. It updates the streams in place, first with the output `sub` of
    /// the first half by `after` and `matrix`, then with the output `second` of the second half by `second_after` and
    /// `second_matrix`. The rest is as in `start_layer`. `second` has bands of `band` words of each row, each band with
    /// `band_rows` rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, sub.len() == 640 * rows, after.len() == 4 * rows, matrix.len() == 16 * rows,
        second_after.len() == 4 * rows, second_matrix.len() == 16 * rows, premix.len() == 4 * rows,
        weights.len() == 184320, norm.len() == 640, factors.len() == 3, offsets.len() == 24, x.len() == 640 * rows,
        band > 0,
    ))]
    pub fn end_layer(
        mut streams: DisjointSlice<Quad>, sub: &[Quad], mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
        second: &[Quad], second_after: &[f32], second_matrix: &[f32], band: u32, band_rows: u32, premix: &[f32],
        weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad], mut before: DisjointSlice<f32>,
        mut next_after: DisjointSlice<f32>, mut next_matrix: DisjointSlice<f32>, mut scratch: DisjointSlice<Quad>,
        mut x: DisjointSlice<Quad>, mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<Quad>,
        mut packed: DisjointSlice<Quad>, stride: u32, rows: u32, epsilon: f32, keep_norm: u32,
    ) {
        rooms!();
        static mut MIX: SharedArray<f32, { TILE * 16 }> = SharedArray::UNINIT;
        static mut POST: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
        static mut SECOND_MIX: SharedArray<f32, { TILE * 16 }> = SharedArray::UNINIT;
        static mut SECOND_POST: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
        let _ = launch;
        let rows = rows as usize;
        let band = band as usize;
        let thread = thread::threadIdx_x() as usize;
        let kept = kept_in(scratch.len(), rows, keep_norm);
        let own = thread / 8;
        let mut tile = thread::blockIdx_x() as usize;
        while tile * TILE < rows {
            let row = tile * TILE + own;
            mix_and_project!(
                rows, premix, weights, factors, offsets, epsilon, scratch, x, kept,
                before, after, next_after, matrix, next_matrix;
                |tile, thread, row, own| {
                    share!(MIX, take, matrix, 16, tile, rows, thread);
                    share!(SECOND_MIX, element, second_matrix, 16, tile, rows, thread);
                    share!(POST, take, after, 4, tile, rows, thread);
                    share!(SECOND_POST, element, second_after, 4, tile, rows, thread);
                }
                { (weights_of!(MIX, POST, own), weights_of!(SECOND_MIX, SECOND_POST, own)) }
                |by, at, policy| {
                    let from = row * (4 * STREAM) + at;
                    let mut it = [ZERO; 6];
                    each!(S in [0 1 2 3] {
                        it[S] = load4(unsafe { &*place!(streams, from + S * STREAM, 1) }, policy);
                    });
                    it[4] = load4(&sub[row * STREAM + at], policy);
                    // Two bands need no division.
                    let its = if band * 2 == STREAM { (at >= band) as usize } else { at / band };
                    let from = (its * band_rows as usize + row) * band + (at - its * band);
                    it[5] = load4(&second[from], policy);
                    it
                }
                |it| {
                    let old = [words(it[0]), words(it[1]), words(it[2]), words(it[3])];
                    let mut middle = [[0u32; 4]; 4];
                    each!(S in [0 1 2 3] {
                        middle[S] = update(by.0[S], old, words(it[4]));
                    });
                    let mut new = [[0u32; 4]; 4];
                    each!(S in [0 1 2 3] {
                        new[S] = update(by.1[S], middle, words(it[5]));
                        let to = place!(streams, (row * 4 + S) * STREAM + at, 1);
                        unsafe { store4(to, Quad(new[S][0], new[S][1], new[S][2], new[S][3]), policy) };
                    });
                    new
                }
            );
            norm_and_quantize!(
                rows, norm, scratch, x, kept, keep_norm != 0, false, codes, scales, packed, stride, tile, thread, row,
                own
            );
            tile += thread::gridDim_x() as usize;
        }
    }
}
