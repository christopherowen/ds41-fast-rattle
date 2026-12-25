//! EAGLE-3, a drafter of one layer that fits in the L2 cache: from a few hidden states of the last token it drafts
//! several tokens, one after another. Its weights are e2m1, four bits each, with a ue8m0 scale for 32 of the same row,
//! or f16, or int8 for the hidden states. The paths and lines are those of ds41-fast.
//!
//! `_1`, `_8` and `_16` at the end of a name say how many drafts a block takes, so that it loads its weights once for
//! all of them.

use crate::parts::{evict_last, floats, load_16, of_scale, product, product_f64, to_nearest};
use crate::picks::Noise;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicI32};
use cuda_device::wmma::mma_m16n8k16_f32_f16;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract, ptx_asm, thread,
    warp,
};
use ds41_common::{Grid, NOTHING, Quad, difference, put, take};

/// The longest row of the vocabulary's matrix, and the longest that the tensor cores take.
const RANK: usize = 256;
const SHORT_RANK: usize = 128;
/// How many tokens a block takes at a time.
const CHUNK: usize = 128;
/// The score of a token whose logit isn't a number, and that of no token.
const LOWEST: f64 = -1e300;
/// The least finite f32, by `ordered`.
const LEAST: i32 = 0x8080_0000u32 as i32;

/// The value of an f16.
#[inline(always)]
fn from_f16(bits: u16) -> f32 {
    convert::cvt_f32_f16x2_lo(bits as u32)
}

/// Two e2m1 codes as two f16.
#[inline(always)]
fn from_e2m1(codes: u8) -> u32 {
    let it: u32;
    unsafe {
        // ptxas only takes the codes from a register of 8 bits.
        ptx_asm!(
            "{ .reg .b8 low, high; mov.b16 {low, high}, %1; cvt.rn.f16x2.e2m1x2 %0, low; }",
            out("=r") it, in("h") codes as u16, options(register_only)
        );
    }
    it
}

/// The eight numbers of four bytes of codes.
#[inline(always)]
fn eight_weights(codes: u32) -> [f32; 8] {
    let pair = |shift: u32| convert::cvt_f32x2_f16x2(from_e2m1((codes >> shift) as u8));
    let (a, b, c, d) = (pair(0), pair(8), pair(16), pair(24));
    [a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1]
}

/// Four numbers of `from` that begin at `at`, a multiple of four.
#[inline(always)]
fn four(from: &[f32], at: usize) -> [f32; 4] {
    // SAFETY: the slice has them. All buffers begin at a multiple of 16 bytes, and the GPU traps an address that isn't
    // one.
    floats(unsafe { *(from[at..at + 4].as_ptr() as *const Quad) })
}

/// `dev_dot8_f32_predeq` (src/runtime/17_eagle3_kernels.cuh:22): eight numbers times eight weights.
#[inline(always)]
fn dot(from: &[f32], at: usize, w: &[f32; 8]) -> f32 {
    let ([a, b, c, d], [e, f, g, h]) = (four(from, at), four(from, at + 4));
    let sum = d.mul_add(w[3], a.mul_add(w[0], product(b, w[1])));
    let sum = e.mul_add(w[4], f.mul_add(w[5], c.mul_add(w[2], sum)));
    g.mul_add(w[6], h.mul_add(w[7], sum))
}

/// 32 numbers times 32 weights.
#[inline(always)]
fn dot_32(from: &[f32], at: usize, Quad(a, b, c, d): Quad) -> f32 {
    let sum = dot(from, at, &eight_weights(a)) + dot(from, at + 8, &eight_weights(b));
    (sum + dot(from, at + 16, &eight_weights(c))) + dot(from, at + 24, &eight_weights(d))
}

/// SiLU.
#[inline(always)]
fn swish(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Repeats a block for each of `$most` drafts, of which `$there` are there. The number is a constant, as with `each!`.
macro_rules! each_draft {
    (1, $k:ident < $there:expr, $body:block) => { each_draft!(@ [0], $k, $there, $body) };
    (8, $k:ident < $there:expr, $body:block) => { each_draft!(@ [0 1 2 3 4 5 6 7], $k, $there, $body) };
    (16, $k:ident < $there:expr, $body:block) => {
        each_draft!(@ [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], $k, $there, $body)
    };
    (@ $all:tt, $k:ident, $there:expr, $body:block) => { each!($k in $all { if $k < $there { $body } }) };
}

/// 10000 to the power of `x`, which is at least 0 and less than 1, with the rounding of nvcc's `powf`: 2 to the power
/// of `x` times the logarithm of 10000, whose digits are in two constants.
#[inline(always)]
fn power_of_10000(x: f32) -> f32 {
    const HIGH: f32 = f32::from_bits(0x4154_9A78);
    const LOW: f32 = f32::from_bits(0x3497_9800);
    let exponent = float::mul_rn_f32(HIGH, x);
    // SAFETY: it is less than 14.
    let whole = unsafe { to_nearest(exponent) };
    let rest = (exponent - whole as f32) + x.mul_add(LOW, x.mul_add(HIGH, -exponent));
    let sum = rest.mul_add(f32::from_bits(0x391F_CB8E), f32::from_bits(0x3AAF_85ED));
    let sum = sum.mul_add(rest, f32::from_bits(0x3C1D_9856));
    let sum = sum.mul_add(rest, f32::from_bits(0x3D63_57BB));
    let sum = sum.mul_add(rest, f32::from_bits(0x3E75_FDEC));
    let sum = sum.mul_add(rest, f32::from_bits(0x3F31_7218)).mul_add(rest, 1.0);
    sum * f32::from_bits((whole as u32 + 127) << 23)
}

/// The sum over a block of 256 threads, in thread 0. The others get a part of it.
macro_rules! sum_of_block {
    ($mine:expr) => {{
        static mut SUMS: SharedArray<f32, 256> = SharedArray::UNINIT;
        let (sum, thread) = ($mine, thread::threadIdx_x() as usize);
        unsafe { block_sum!(SUMS, sum, thread, warp::shuffle_down_f32, warp::shuffle_f32) }
    }};
}

/// Takes another score and token, if they are better: the greater score, and of the same ones the lower token.
#[inline(always)]
fn better(best: &mut (f64, i32), other: (f64, i32)) {
    if other.0 > best.0 || (other.0 == best.0 && other.1 < best.1) {
        *best = other;
    }
}

/// The best score and token of a block of `$warps` warps, in thread 0. The order in which they meet doesn't matter.
macro_rules! best_of_block {
    ($best:expr, $thread:ident, $warps:literal, $scores:ident, $ids:ident) => {{
        let mut best: (f64, i32) = $best;
        each!(K in [16 8 4 2 1] {
            let token = warp::shuffle_down(best.1 as u32, K as u32) as i32;
            let score = warp::shuffle_down_f64(best.0, K as u32);
            better(&mut best, (score, token));
        });
        if $thread % 32 == 0 {
            ($scores[$thread / 32], $ids[$thread / 32]) = best;
        }
        thread::sync_threads();
        let mut k = 1;
        while k < $warps && $thread == 0 {
            better(&mut best, ($scores[k], $ids[k]));
            k += 1;
        }
        best
    }};
}

/// Which row a warp takes, and the first of the drafts that its block takes. It leaves if they aren't there.
macro_rules! row_and_draft {
    ($rows:expr, $drafts:expr, $most:tt) => {{
        let first = thread::blockIdx_y() as usize * $most;
        let row = thread::blockIdx_x() as usize * 4 + thread::threadIdx_x() as usize / 32;
        if first >= $drafts || row >= $rows {
            return;
        }
        (row, first)
    }};
}

/// Gives lane 0 the sum over the warp for each draft that is there.
macro_rules! each_sum {
    ($sums:ident, $most:tt, $there:expr, |$k:ident, $sum:ident| $body:expr) => {{
        each_draft!($most, $k < $there, {
            let $sum = warp_sum_down!($sums[$k]);
            if thread::threadIdx_x() % 32 == 0 {
                $body;
            }
        });
    }};
}

/// Adds the products of a row of codes with the rows of `$from` to `$sums`. A lane takes 32 numbers at a time.
macro_rules! add_row {
    (
        $sums:ident, $codes:expr, $scales:expr, $row:expr, $from:ident, $width:expr, $first:expr, $most:tt,
        $there:expr
    ) => {{
        let policy = evict_last();
        let mut block = thread::threadIdx_x() as usize % 32;
        while block < $width / 32 {
            let codes = load_16(&$codes[$row * ($width / 32) + block], policy);
            let scale = of_scale($scales[$row * ($width / 32) + block] as u32);
            let mut dots = [0.0f32; $most];
            // Eight weights at a time, for all drafts.
            each!(PART in [0 1 2 3] {
                let weights = eight_weights([codes.0, codes.1, codes.2, codes.3][PART]);
                each_draft!($most, K < $there, {
                    let sum = dot($from, ($first + K) * $width + block * 32 + PART * 8, &weights);
                    dots[K] = if PART == 0 { sum } else { dots[K] + sum };
                });
            });
            each_draft!($most, K < $there, {
                $sums[K] = dots[K].mul_add(scale, $sums[K]);
            });
            block += 32;
        }
    }};
}

/// `rt_eag3_tap_down_silu_kernel<$most>` (src/runtime/17_eagle3_kernels.cuh:36): the hidden states of a token, in bf16,
/// times a matrix of int8 whose rows have an f16 scale each, and SiLU.
macro_rules! shrink {
    ($name:ident, $most:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                out.len() == slots.len() * scales.len(), weights.len() == width * scales.len(),
                scales.len() <= 4 * grid.x, slots.len() <= $most * grid.y,
            ))]
            pub fn $name(
                states: &[Quad], slots: &[i32], weights: &[Quad], scales: &[u16], mut out: DisjointSlice<f32, Grid>,
                width: u32,
            ) {
                let _ = launch;
                let (row, first) = row_and_draft!(scales.len(), slots.len(), $most);
                let there = (slots.len() - first).min($most);
                let width = width as usize;
                let mut from = [0usize; $most];
                each_draft!($most, K < $most, {
                    from[K] = if K < there { slots[first + K] as usize * (2 * width) } else { 0 };
                });
                let policy = evict_last();
                let mut sums = [0.0f32; $most];
                let mut at = thread::threadIdx_x() as usize % 32;
                while at < width {
                    let words = load_16(&weights[row * width + at], policy);
                    each!(PART in [0 1 2 3] {
                        let word = [words.0, words.1, words.2, words.3][PART];
                        let weight = |shift: u32| (word >> shift) as i8 as f32;
                        let (a, b, c, d) = (weight(0), weight(8), weight(16), weight(24));
                        each_draft!($most, K < there, {
                            let state = states[from[K] + 2 * at + PART / 2];
                            let (low, high) = if PART % 2 == 0 { (state.0, state.1) } else { (state.2, state.3) };
                            let (low, high) = (convert::cvt_f32x2_bf16x2(low), convert::cvt_f32x2_bf16x2(high));
                            let sum = b.mul_add(low.1, a.mul_add(low.0, sums[K]));
                            sums[K] = d.mul_add(high.1, c.mul_add(high.0, sum));
                        });
                    });
                    at += 32;
                }
                let scale = from_f16(scales[row]);
                each_sum!(sums, $most, there, |K, sum| {
                    put!(out, (first + K) * scales.len() + row, swish(sum * scale))
                });
            }
        }
    };
}
shrink!(shrink_1, 1);
shrink!(shrink_8, 8);
shrink!(shrink_16, 16);

/// `rt_eag3_fp16_gemv_kernel<$add, $most>` (src/runtime/17_eagle3_kernels.cuh:112): vectors times a matrix of f16. With
/// `add` the results are added to `out`.
macro_rules! multiply {
    ($name:ident, $most:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                vectors.len() == drafts * width, weights.len() == rows * width, out.len() == drafts * rows,
                rows <= 4 * grid.x, drafts <= $most * grid.y,
            ))]
            pub fn $name(
                vectors: &[f32], weights: &[u16], mut out: DisjointSlice<f32, Grid>, drafts: u32, rows: u32, width: u32,
                add: bool,
            ) {
                let _ = launch;
                let (rows, drafts, width) = (rows as usize, drafts as usize, width as usize);
                let (row, first) = row_and_draft!(rows, drafts, $most);
                let there = (drafts - first).min($most);
                let lane = thread::threadIdx_x() as usize % 32;
                let mut sums = [0.0f32; $most];
                if width % 8 == 0 {
                    let policy = evict_last();
                    let mut at = lane * 8;
                    while at < width {
                        let from = &weights[row * width + at..row * width + at + 8];
                        // SAFETY: as in `four`.
                        let words = load_16(unsafe { &*(from.as_ptr() as *const Quad) }, policy);
                        let (a, b) = (convert::cvt_f32x2_f16x2(words.0), convert::cvt_f32x2_f16x2(words.1));
                        let (c, d) = (convert::cvt_f32x2_f16x2(words.2), convert::cvt_f32x2_f16x2(words.3));
                        each_draft!($most, K < there, {
                            let from = (first + K) * width + at;
                            let (x, y) = (four(vectors, from), four(vectors, from + 4));
                            let sum = x[1].mul_add(a.1, x[0].mul_add(a.0, sums[K]));
                            let sum = x[3].mul_add(b.1, x[2].mul_add(b.0, sum));
                            let sum = y[1].mul_add(c.1, y[0].mul_add(c.0, sum));
                            sums[K] = y[3].mul_add(d.1, y[2].mul_add(d.0, sum));
                        });
                        at += 32 * 8;
                    }
                } else {
                    let mut at = lane;
                    while at < width {
                        let weight = from_f16(weights[row * width + at]);
                        each_draft!($most, K < there, {
                            sums[K] = vectors[(first + K) * width + at].mul_add(weight, sums[K]);
                        });
                        at += 32;
                    }
                }
                each_sum!(sums, $most, there, |K, sum| {
                    let to = (first + K) * rows + row;
                    put!(out, to, if add { take!(out, to) + sum } else { sum })
                });
            }
        }
    };
}
multiply!(multiply_1, 1);
multiply!(multiply_8, 8);
multiply!(multiply_16, 16);

/// `rt_eag3_mxfp4_qkv_kernel<$most>` (src/runtime/17_eagle3_kernels.cuh:346): the queries, the keys and the values of
/// some vectors. The rows of the three matrices are one after another.
macro_rules! project {
    ($name:ident, $most:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                vectors.len() == drafts * width, queries.len() == drafts * width, keys.len() == drafts * key_width,
                values.len() == drafts * key_width, 32 * query_codes.len() == width * width,
                32 * query_scales.len() == width * width, 32 * key_codes.len() == key_width * width,
                32 * key_scales.len() == key_width * width, 32 * value_codes.len() == key_width * width,
                32 * value_scales.len() == key_width * width, width + 2 * key_width <= 4 * grid.x,
                drafts <= $most * grid.y,
            ))]
            pub fn $name(
                vectors: &[f32], query_codes: &[Quad], query_scales: &[u8], key_codes: &[Quad], key_scales: &[u8],
                value_codes: &[Quad], value_scales: &[u8], mut queries: DisjointSlice<f32, Grid>,
                mut keys: DisjointSlice<f32, Grid>, mut values: DisjointSlice<f32, Grid>, drafts: u32, width: u32,
                key_width: u32,
            ) {
                let _ = launch;
                let (drafts, width, key_width) = (drafts as usize, width as usize, key_width as usize);
                let (row, first) = row_and_draft!(width + 2 * key_width, drafts, $most);
                let there = (drafts - first).min($most);
                let (which, row) = if row < width {
                    (0, row)
                } else if row < width + key_width {
                    (1, row - width)
                } else {
                    (2, row - width - key_width)
                };
                let (codes, scales) = match which {
                    0 => (query_codes, query_scales),
                    1 => (key_codes, key_scales),
                    _ => (value_codes, value_scales),
                };
                let mut sums = [0.0f32; $most];
                add_row!(sums, codes, scales, row, vectors, width, first, $most, there);
                each_sum!(sums, $most, there, |K, sum| {
                    let draft = first + K;
                    match which {
                        0 => put!(queries, draft * width + row, sum),
                        1 => put!(keys, draft * key_width + row, sum),
                        _ => put!(values, draft * key_width + row, sum),
                    }
                });
            }
        }
    };
}
project!(project_1, 1);
project!(project_8, 8);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_eag3_embed_add_state_kernel` (src/runtime/17_eagle3_kernels.cuh:183): each token's row of the vocabulary's
    /// matrix, times a matrix of f16, plus the drafter's state. The row is in `folded` if that isn't empty, in f16.
    /// A token that isn't in the vocabulary counts as the first.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        states.len() == tokens.len() * width, out.len() == tokens.len() * width, rank <= 256,
        32 * scales.len() == vocabulary * rank, 2 * codes.len() == vocabulary * rank,
        8 * weights.len() == width * rank, width <= 4 * grid.x, tokens.len() <= grid.y,
    ))]
    pub fn add_token(
        tokens: &[i32], codes: &[u8], scales: &[u8], folded: &[u16], weights: &[Quad], states: &[f32],
        mut out: DisjointSlice<f32, Grid>, vocabulary: u32, width: u32, rank: u32,
    ) {
        static mut ROW: SharedArray<f32, RANK, 16> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_y() as usize;
        if draft >= tokens.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + thread / 32;
        let (width, rank) = (width as usize, rank as usize);
        let token = if (tokens[draft] as u32) < vocabulary { tokens[draft] as usize } else { 0 };
        if !folded.is_empty() {
            let mut at = thread;
            while at < rank {
                unsafe { ROW[at] = from_f16(folded[token * rank + at]) };
                at += 128;
            }
        } else if thread < rank / 2 {
            let scale = of_scale(scales[token * (rank / 32) + thread / 16] as u32);
            let two = convert::cvt_f32x2_f16x2(from_e2m1(codes[token * (rank / 2) + thread]));
            unsafe {
                ROW[2 * thread] = two.0 * scale;
                ROW[2 * thread + 1] = two.1 * scale;
            }
        }
        thread::sync_threads();
        if row >= width {
            return;
        }
        let lane = thread % 32;
        let mut sum = 0.0f32;
        if lane < rank / 8 {
            let words = load_16(&weights[row * (rank / 8) + lane], evict_last());
            each!(K in [0 1 2 3] {
                let two = convert::cvt_f32x2_f16x2([words.0, words.1, words.2, words.3][K]);
                sum = unsafe { ROW[lane * 8 + 2 * K] }.mul_add(two.0, sum);
                sum = unsafe { ROW[lane * 8 + 2 * K + 1] }.mul_add(two.1, sum);
            });
        }
        let sum = warp_sum_down!(sum);
        if lane == 0 {
            let to = draft * width + row;
            put!(out, to, states[to] + sum);
        }
    }

    /// `rt_eag3_rmsnorm_f32_kernel` (src/runtime/17_eagle3_kernels.cuh:249): each row over its root mean square, times
    /// weights in f16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == drafts * weights.len(), out.len() == drafts * weights.len(), drafts <= grid.x,
    ))]
    pub fn norm(rows: &[f32], weights: &[u16], mut out: DisjointSlice<f32>, drafts: u32, epsilon: f32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= drafts as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let width = weights.len();
        let rows = &rows[row * width..(row + 1) * width];
        let mut squares = 0.0f32;
        let mut at = thread;
        while at < width {
            squares = rows[at].mul_add(rows[at], squares);
            at += 256;
        }
        let by = float::rsqrt_approx_f32(sum_of_block!(squares) / width as f32 + epsilon);
        let mut at = thread;
        while at < width {
            put!(out, row * width + at, rows[at] * by * from_f16(weights[at]));
            at += 256;
        }
    }

    /// `rt_eag3_mxfp4_gemv_kernel<true, 1>` (src/runtime/17_eagle3_kernels.cuh:283): a vector times a matrix, added to
    /// `from`, or to `out` if that is empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * width, out.len() == drafts * rows,
        32 * codes.len() == rows * width, 32 * scales.len() == rows * width, rows <= 4 * grid.x, drafts <= grid.y,
    ))]
    pub fn multiply_codes(
        vectors: &[f32], codes: &[Quad], scales: &[u8], from: &[f32], mut out: DisjointSlice<f32, Grid>, drafts: u32,
        rows: u32, width: u32,
    ) {
        let _ = launch;
        let (rows, drafts, width) = (rows as usize, drafts as usize, width as usize);
        let (row, first) = row_and_draft!(rows, drafts, 1);
        let mut sums = [0.0f32; 1];
        add_row!(sums, codes, scales, row, vectors, width, first, 1, 1);
        each_sum!(sums, 1, 1, |K, sum| {
            let to = (first + K) * rows + row;
            put!(out, to, if from.is_empty() { take!(out, to) } else { from[to] } + sum)
        });
    }

    /// `rt_eag3_mxfp4_swiglu_kernel<1>` (src/runtime/17_eagle3_kernels.cuh:514): SiLU of a vector times one matrix,
    /// times the vector times another matrix.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * width, out.len() == drafts * rows, 32 * gate_codes.len() == rows * width,
        32 * gate_scales.len() == rows * width, 32 * codes.len() == rows * width, 32 * scales.len() == rows * width,
        rows <= 4 * grid.x, drafts <= grid.y,
    ))]
    pub fn gate(
        vectors: &[f32], gate_codes: &[Quad], gate_scales: &[u8], codes: &[Quad], scales: &[u8],
        mut out: DisjointSlice<f32, Grid>, drafts: u32, rows: u32, width: u32,
    ) {
        let _ = launch;
        let (rows, drafts, width) = (rows as usize, drafts as usize, width as usize);
        let (row, first) = row_and_draft!(rows, drafts, 1);
        let policy = evict_last();
        let (mut gate, mut sum) = (0.0f32, 0.0f32);
        let mut block = thread::threadIdx_x() as usize % 32;
        while block < width / 32 {
            let place = row * (width / 32) + block;
            let (gate_weights, weights) = (load_16(&gate_codes[place], policy), load_16(&codes[place], policy));
            let from = first * width + block * 32;
            gate = dot_32(vectors, from, gate_weights).mul_add(of_scale(gate_scales[place] as u32), gate);
            sum = dot_32(vectors, from, weights).mul_add(of_scale(scales[place] as u32), sum);
            block += 32;
        }
        let (gate, sum) = (warp_sum_down!(gate), warp_sum_down!(sum));
        if thread::threadIdx_x() % 32 == 0 {
            put!(out, first * rows + row, swish(gate) * sum);
        }
    }

    /// `rt_eag3_rope_kv_gqa_attn_kernel` (src/runtime/17_eagle3_kernels.cuh:421): turns the queries and the keys of a
    /// step by their position, keeps its keys and values, and lets the queries attend to all steps so far. Several
    /// heads of queries share one of keys. A lane takes numbers `lane` and `half + lane` of a head.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 1, 1), requires = (
        queries.len() == drafts * heads * half * 2, keys.len() == drafts * key_heads * half * 2,
        values.len() == keys.len(), out.len() == queries.len(), kept_keys.len() == keys.len() * passes * most,
        kept_values.len() == kept_keys.len(), step < most, pass < passes, half <= 32, heads <= grid.x, drafts <= grid.y,
    ))]
    pub fn attend_to_steps(
        queries: &[f32], keys: &[f32], values: &[f32], mut kept_keys: DisjointSlice<f32, Grid>,
        mut kept_values: DisjointSlice<f32, Grid>, mut out: DisjointSlice<f32, Grid>, drafts: u32, heads: u32,
        key_heads: u32, half: u32, passes: u32, pass: u32, most: u32, step: u32,
    ) {
        let _ = launch;
        let (own, draft) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        let lane = thread::threadIdx_x() as usize;
        if draft >= drafts as usize || own >= heads as usize {
            return;
        }
        let (heads, key_heads, half) = (heads as usize, key_heads as usize, half as usize);
        let (head, share) = (2 * half, heads / key_heads);
        let key_width = key_heads * head;
        let there = lane < half;
        let by = float::rsqrt_approx_f32(head as f32);
        // Where the kept ones of this draft, this pass and this head begin.
        let start = (draft * passes as usize + pass as usize) * (most as usize * key_width) + own / share * head;
        let step = step as usize;

        let (mut query, mut key, mut value) = ((0.0f32, 0.0f32), (0.0f32, 0.0f32), (0.0f32, 0.0f32));
        if there {
            let turn = 1.0 / power_of_10000((2 * lane) as f32 / head as f32);
            let (sine, cosine) = crate::parts::sin_cos(step as f32 * turn);
            let turned = |x: f32, y: f32| (difference!(x, cosine, y, sine), y.mul_add(cosine, product(x, sine)));
            let from = (draft * heads + own) * head;
            query = turned(queries[from + lane], queries[from + half + lane]);
            let from = draft * key_width + own / share * head;
            key = turned(keys[from + lane], keys[from + half + lane]);
            value = (values[from + lane], values[from + half + lane]);
            if own % share == 0 {
                let to = start + step * key_width + lane;
                put!(kept_keys, to, key.0);
                put!(kept_keys, to + half, key.1);
                put!(kept_values, to, value.0);
                put!(kept_values, to + half, value.1);
            }
        }

        let (mut most, mut sum, mut results) = (-1e30f32, 0.0f32, (0.0f32, 0.0f32));
        let mut other = 0usize;
        while other <= step {
            let (mut its_key, mut its_value) = (key, value);
            if other < step && there {
                let from = start + other * key_width + lane;
                its_key = (take!(kept_keys, from), take!(kept_keys, from + half));
                its_value = (take!(kept_values, from), take!(kept_values, from + half));
            }
            let mut dot = if there { query.0.mul_add(its_key.0, product(query.1, its_key.1)) } else { 0.0 };
            dot += warp::shuffle_xor_f32(dot, 16);
            dot += warp::shuffle_xor_f32(dot, 8);
            dot += warp::shuffle_xor_f32(dot, 4);
            dot += warp::shuffle_xor_f32(dot, 2);
            dot += warp::shuffle_xor_f32(dot, 1);
            let logit = dot * by;
            let greatest = most.max(logit);
            let before = if other == 0 { 0.0 } else { (most - greatest).exp() };
            let now = (logit - greatest).exp();
            sum = sum.mul_add(before, now);
            results.0 = results.0.mul_add(before, product(now, its_value.0));
            results.1 = results.1.mul_add(before, product(now, its_value.1));
            most = greatest;
            other += 1;
        }
        if there {
            let one_over = 1.0 / sum;
            let to = (draft * heads + own) * head + lane;
            put!(out, to, results.0 * one_over);
            put!(out, to + half, results.1 * one_over);
        }
    }

    /// `rt_eag3_vocab_head_final_kernel` (src/runtime/17_eagle3_kernels.cuh:764): the best token of all parts, for the
    /// next step and in the draft.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        scores.len() == tokens.len() * parts, ids.len() == tokens.len() * parts, drafts.len() == tokens.len() * depth,
        step < depth, tokens.len() <= grid.x,
    ))]
    pub fn best_of_draft_parts(
        scores: &[f64], ids: &[i32], mut tokens: DisjointSlice<i32>, mut drafts: DisjointSlice<i32>, depth: u32,
        step: u32, parts: u32,
    ) {
        static mut SCORES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut IDS: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        if draft >= tokens.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let parts = parts as usize;
        let mut best = (LOWEST, 0i32);
        let mut at = thread;
        while at < parts {
            better(&mut best, (scores[draft * parts + at], ids[draft * parts + at]));
            at += 256;
        }
        let best = unsafe { best_of_block!(best, thread, 8, SCORES, IDS) };
        if thread == 0 {
            put!(tokens, draft, best.1);
            put!(drafts, draft * depth as usize + step as usize, best.1);
        }
    }

    /// `rt_eag3_confidence_step_kernel` (src/runtime/17_eagle3_kernels.cuh:808): how sure the drafter is of this
    /// step, by the second row of a matrix.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == drafts * width, out.len() == drafts * depth, step < depth, drafts <= grid.x,
    ))]
    pub fn confidence_of_step(
        rows: &[f32], weights: &[u16], mut out: DisjointSlice<f32>, drafts: u32, depth: u32, step: u32, width: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= drafts as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let width = width as usize;
        let (rows, weights) = (&rows[row * width..(row + 1) * width], &weights[width..2 * width]);
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < width {
            sum = rows[at].mul_add(from_f16(weights[at]), sum);
            at += 256;
        }
        let sum = sum_of_block!(sum);
        if thread == 0 {
            let sure = if sum.is_finite() { 1.0 / (1.0 + (-sum).exp()) } else { 0.5 };
            put!(out, row * depth as usize + step as usize, sure);
        }
    }
}

/// What a block that looks for tokens knows of a draft.
#[derive(Clone, Copy)]
struct Draft {
    /// Whether the token with the greatest logit is the best one.
    greedy: bool,
    /// One over the temperature.
    by: f64,
    noise: Noise,
}

impl Draft {
    #[inline(always)]
    fn new(temperature: f32, coupling: f64, seed: u64, position: u64) -> Draft {
        let greedy = !temperature.is_finite() || temperature <= 0.0 || coupling <= 0.0;
        let (by, short) = if greedy { (1.0, 1.0) } else { (1.0 / temperature as f64, 1.0 / temperature) };
        Draft { greedy, by, noise: Noise { by: short, seed, position } }
    }
}

/// An f32 as an integer in the same order, and back.
#[inline(always)]
fn ordered(bits: i32) -> i32 {
    if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }
}

/// About -ln(-ln(of / 2^24)), 0.05 off at most.
#[inline(always)]
fn about(of: u32) -> f32 {
    const LN_2: f32 = core::f32::consts::LN_2;
    -LN_2 * float::lg2_approx_f32(-LN_2 * float::lg2_approx_f32(of as f32 * (1.0 / 16_777_216.0)))
}

/// `dev_philox_gumbel_f64_update_warp_pruned` (src/runtime/04_prefill_wire_philox.cuh:298): takes a token if its logit
/// with noise is the best so far. All lanes of a warp call it, and those with a token have `there`.
///
/// Few tokens need the noise in f64. Fast logarithms bound each token's score, and one whose upper bound is below the
/// greatest lower bound so far can't win. The lanes share that bound, so which tokens are skipped depends on their
/// timing, but the best token of the block doesn't.
#[inline(always)]
fn consider(
    best: &mut (f64, i32), there: bool, draft: Draft, logit: f32, token: u32, coupling: f64, bound: &BlockAtomicI32,
) {
    let finite = logit.is_finite();
    if draft.greedy {
        if there {
            better(best, (if finite { logit as f64 } else { LOWEST }, token as i32));
        }
        return;
    }
    let bits = draft.noise.bits(token);
    let high = (bits >> 28) as u32;
    let (mut low, mut most) = (LEAST, f32::INFINITY);
    if there && finite && high < 0xFF_0000 {
        let term = product(logit, draft.noise.by);
        let above = product(coupling as f32, about(high + 1) + 0.05);
        most = term + above + 1e-4 * (term.abs() + above.abs()) + 0.05;
        if high > 0 {
            let below = product(coupling as f32, about(high) - 0.05);
            low = ordered((term + below - 1e-4 * (term.abs() + below.abs()) - 0.05).to_bits() as i32);
        }
    }
    let low = warp::redux_sync_max_i32(u32::MAX, low);
    let shared = bound.load(Relaxed);
    if thread::threadIdx_x() % 32 == 0 && low > shared {
        bound.fetch_max(low, Relaxed);
    }
    let least = f32::from_bits(ordered(low.max(shared)) as u32);
    if !there || most < least {
        return;
    }
    let value = if finite { logit as f64 } else { LOWEST };
    // The noise with the other sign.
    let log = (-((bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)).ln()).ln();
    let score = if coupling == 1.0 {
        value.mul_add(draft.by, -log)
    } else {
        product_f64(value, draft.by) - product_f64(coupling, log)
    };
    let before = *best;
    better(best, (score, token as i32));
    if best.0 != before.0 {
        let near = score as f32;
        let low = near - near.abs() * 2.4e-7;
        if low > least {
            bound.fetch_max(ordered(low.to_bits() as i32), Relaxed);
        }
    }
}

/// Fills what a block knows of its drafts, of which `$there` are there.
macro_rules! know {
    ($drafts:ident, $bounds:ident, $first:ident, $there:ident, $most:tt, $thread:ident, $coupling:ident,
     $step:ident, $seeds:ident, $positions:ident, $temperatures:ident) => {
        if $thread < $most {
            let k = $first + $thread;
            let there = $thread < $there;
            let temperature = if there && $temperatures.len() > 0 { $temperatures[k] } else { 0.0 };
            let seed = if there && $seeds.len() > 0 { $seeds[k] } else { 0 };
            let position = if there && $positions.len() > 0 { $positions[k] } else { 0 };
            unsafe {
                $drafts[$thread] = Draft::new(temperature, $coupling, seed, position.wrapping_add(1 + $step as u64));
                $bounds[$thread].store(LEAST, Relaxed);
            }
        }
    };
}

/// Copies the codes and the scales of `$here` tokens from `$from` on.
macro_rules! copy_chunk {
    ($to:ident, $scales_to:ident, $codes:ident, $scales:ident, $from:ident, $here:ident, $blocks:ident,
     $thread:ident) => {
        let policy = evict_last();
        let mut at = $thread;
        while at < $here * $blocks {
            unsafe {
                $to[at] = load_16(&$codes[$from * $blocks + at], policy);
                $scales_to[at] = $scales[$from * $blocks + at];
            }
            at += CHUNK;
        }
        thread::sync_threads();
    };
}

/// `rt_eag3_vocab_head_part_kernel<$most, 256>` (src/runtime/17_eagle3_kernels.cuh:595): the best token of a share of
/// the vocabulary, by the vector's products with the tokens' rows and a bias for each. Block `x` of `parts` takes 128
/// tokens, and then 128 more after those of the other blocks.
macro_rules! best_token {
    ($name:ident, $most:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                vectors.len() == drafts * rank, scores.len() == drafts * parts, ids.len() == drafts * parts,
                32 * codes.len() == bias.len() * rank, 32 * scales.len() == bias.len() * rank, rank <= 256,
                parts <= grid.x, drafts <= $most * grid.y,
            ))]
            pub fn $name(
                vectors: &[f32], codes: &[Quad], scales: &[u8], bias: &[u16], seeds: &[u64], positions: &[u64],
                temperatures: &[f32], mut scores: DisjointSlice<f64, Grid>, mut ids: DisjointSlice<i32, Grid>,
                coupling: f64, step: u32, drafts: u32, rank: u32, parts: u32,
            ) {
                static mut VECTORS: SharedArray<[f32; RANK], $most, 16> = SharedArray::UNINIT;
                static mut DRAFTS: SharedArray<Draft, $most> = SharedArray::UNINIT;
                static mut BOUNDS: SharedArray<BlockAtomicI32, $most> = SharedArray::UNINIT;
                static mut CODES: SharedArray<Quad, { CHUNK * RANK / 32 }, 16> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { CHUNK * RANK / 32 }> = SharedArray::UNINIT;
                static mut SCORES: SharedArray<f64, 4> = SharedArray::UNINIT;
                static mut IDS: SharedArray<i32, 4> = SharedArray::UNINIT;
                let _ = launch;
                let (part, first) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize * $most);
                let (drafts, rank, parts) = (drafts as usize, rank as usize, parts as usize);
                if first >= drafts || part >= parts {
                    return;
                }
                let there = (drafts - first).min($most);
                let thread = thread::threadIdx_x() as usize;
                let blocks = rank / 32;
                let mut k = 0;
                while k < there {
                    let mut at = thread;
                    while at < rank {
                        unsafe { VECTORS[k][at] = vectors[(first + k) * rank + at] };
                        at += CHUNK;
                    }
                    k += 1;
                }
                know!(DRAFTS, BOUNDS, first, there, $most, thread, coupling, step, seeds, positions, temperatures);
                thread::sync_threads();

                let mut best = [(LOWEST, 0i32); $most];
                let mut from = part * CHUNK;
                while from < bias.len() {
                    let here = (bias.len() - from).min(CHUNK);
                    copy_chunk!(CODES, SCALES, codes, scales, from, here, blocks, thread);
                    let token = from + thread;
                    let mut sums = [0.0f32; $most];
                    if thread < here {
                        sums = [from_f16(bias[token]); $most];
                        let mut block = 0;
                        while block < blocks {
                            let (words, scale) =
                                unsafe { (CODES[thread * blocks + block], SCALES[thread * blocks + block]) };
                            let mut dots = [0.0f32; $most];
                            each!(PART in [0 1 2 3] {
                                let weights = eight_weights([words.0, words.1, words.2, words.3][PART]);
                                each_draft!($most, K < there, {
                                    let sum = dot(unsafe { &VECTORS[K] }, block * 32 + PART * 8, &weights);
                                    dots[K] = if PART == 0 { sum } else { dots[K] + sum };
                                });
                            });
                            each_draft!($most, K < there, {
                                sums[K] = dots[K].mul_add(of_scale(scale as u32), sums[K]);
                            });
                            block += 1;
                        }
                    }
                    each_draft!($most, K < there, {
                        let (draft, bound) = unsafe { (DRAFTS[K], &BOUNDS[K]) };
                        consider(&mut best[K], thread < here, draft, sums[K], token as u32, coupling, bound);
                    });
                    thread::sync_threads();
                    from += parts * CHUNK;
                }
                each_draft!($most, K < there, {
                    let best = unsafe { best_of_block!(best[K], thread, 4, SCORES, IDS) };
                    if thread == 0 {
                        put!(scores, (first + K) * parts + part, best.0);
                        put!(ids, (first + K) * parts + part, best.1);
                    }
                    thread::sync_threads();
                });
            }
        }
    };
}
best_token!(best_token_1, 1);
best_token!(best_token_8, 8);

// The kernels below use the tensor cores for up to 16 drafts at once. A number is the sum of two f16, which has 22 of
// the 24 bits of an f32, and each has a product of its own.

/// 16 rows of up to `2 * WORDS` f16, two in a word.
type Rows<const WORDS: usize> = SharedArray<[u32; WORDS], 16, 16>;

/// Two numbers as the nearest f16, and what is missing, also as f16.
#[inline(always)]
fn split(a: f32, b: f32) -> (u32, u32) {
    let high = convert::cvt_f16x2_f32(a, b);
    let (x, y) = convert::cvt_f32x2_f16x2(high);
    (high, convert::cvt_f16x2_f32(a - x, b - y))
}

/// A lane's part of 32 columns of the 16 rows, which begin at word `at`: the high and the low halves of the first 16,
/// and those of the others.
///
/// # Safety
/// Nobody writes the rows.
#[inline(always)]
unsafe fn part_of_rows<const WORDS: usize>(
    high: *const Rows<WORDS>, low: *const Rows<WORDS>, lane: usize, at: usize,
) -> [[u32; 4]; 4] {
    let (row, at) = (lane / 4, at + lane % 4);
    let part = |from: *const Rows<WORDS>, at: usize| {
        // SAFETY: see above.
        let from = unsafe { &*from };
        [from[row][at], from[row + 8][at], from[row][at + 4], from[row + 8][at + 4]]
    };
    [part(high, at), part(low, at), part(high, at + 8), part(low, at + 8)]
}

/// The products of 32 columns of 16 rows with 32 codes of 8 rows. A lane gives the codes of row `lane / 4`.
///
/// # Safety
/// All lanes of a warp call it.
#[inline(always)]
unsafe fn products(rows: &[[u32; 4]; 4], codes: Quad, lane: usize) -> [f32; 4] {
    let two = |word: u32| from_e2m1((word >> (8 * (lane % 4))) as u8);
    let (first, second) = ([two(codes.0), two(codes.1)], [two(codes.2), two(codes.3)]);
    // SAFETY: see above.
    unsafe {
        let sums = mma_m16n8k16_f32_f16([0.0; 4], rows[0], first);
        let sums = mma_m16n8k16_f32_f16(sums, rows[1], first);
        let sums = mma_m16n8k16_f32_f16(sums, rows[2], second);
        mma_m16n8k16_f32_f16(sums, rows[3], second)
    }
}

/// The codes of 8 rows for a warp, 64 of each, and their scales.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Tile {
    codes: [[Quad; 2]; 8],
    scales: [[u8; 2]; 8],
}

/// Loads blocks `block` and `block + 1` of the 8 rows from `row` on. Those past `rows` or `blocks` are zeros.
///
/// # Safety
/// All lanes of a warp call it, and no other warp touches the tile.
#[inline(always)]
unsafe fn load_tile(
    to: *mut Tile, codes: &[Quad], scales: &[u8], row: usize, rows: usize, block: usize, blocks: usize, lane: usize,
) {
    let (k, part) = (lane % 16 / 2, lane % 2);
    let there = row + k < rows && block + part < blocks;
    let from = (row + k) * blocks + block + part;
    // SAFETY: each lane has a place of its own.
    unsafe {
        if lane < 16 {
            (*to).codes[k][part] = if there { load_16(&codes[from], evict_last()) } else { NOTHING };
        } else {
            (*to).scales[k][part] = if there { scales[from] } else { 127 };
        }
    }
}

/// Adds the products of part `part` of a tile with the rows to a lane's `sums`, which are of rows `lane / 4` and
/// `lane / 4 + 8` and of two columns each.
///
/// # Safety
/// All lanes of a warp call it, and nobody writes the tile.
#[inline(always)]
unsafe fn add_tile(sums: &mut [f32; 4], tile: *const Tile, rows: &[[u32; 4]; 4], part: usize, lane: usize) {
    // SAFETY: see above.
    let tile = unsafe { &*tile };
    let its = unsafe { products(rows, tile.codes[lane / 4][part], lane) };
    let column = 2 * (lane % 4);
    let (a, b) = (of_scale(tile.scales[column][part] as u32), of_scale(tile.scales[column + 1][part] as u32));
    *sums = [
        its[0].mul_add(a, sums[0]), its[1].mul_add(b, sums[1]), its[2].mul_add(a, sums[2]), its[3].mul_add(b, sums[3]),
    ];
}

/// Splits 64 columns, from `$from` on, of the 16 rows from `$first` on. Rows and columns that aren't there are zeros.
macro_rules! split_columns {
    ($high:ident, $low:ident, $vectors:ident, $first:ident, $drafts:ident, $width:ident, $from:expr, $thread:ident) => {
        let mut at = $thread;
        while at < 256 {
            let (row, column) = (at / 16, at % 16 * 4);
            let there = $first + row < $drafts && $from + column < $width;
            let [a, b, c, d] = if there { four($vectors, ($first + row) * $width + $from + column) } else { [0.0; 4] };
            let (one, other) = (split(a, b), split(c, d));
            unsafe {
                ($high[row][column / 2], $low[row][column / 2]) = one;
                ($high[row][column / 2 + 1], $low[row][column / 2 + 1]) = other;
            }
            at += 128;
        }
        thread::sync_threads();
    };
}

/// Runs a block with a row and a column for each of a lane's four sums.
macro_rules! each_place {
    ($first:ident, $lane:ident, $row:expr, |$k:ident, $draft:ident, $column:ident| $body:expr) => {
        each!($k in [0 1 2 3] {
            let ($draft, $column) = ($first + $lane / 4 + $k / 2 * 8, $row + 2 * ($lane % 4) + $k % 2);
            $body
        });
    };
}

#[cuda_module]
pub mod tiles {
    use super::*;

    /// `rt_eag3_mxfp4_tc_gemm_kernel<true>` (src/runtime/17_eagle3_kernels.cuh:839): `multiply_codes` for several
    /// drafts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * width, out.len() == drafts * rows,
        32 * codes.len() == rows * width, 32 * scales.len() == rows * width, rows <= 32 * grid.x, drafts <= 16 * grid.y,
    ))]
    pub fn multiply_codes_16(
        vectors: &[f32], codes: &[Quad], scales: &[u8], from: &[f32], mut out: DisjointSlice<f32, Grid>, drafts: u32,
        rows: u32, width: u32,
    ) {
        static mut HIGH: Rows<36> = SharedArray::UNINIT;
        static mut LOW: Rows<36> = SharedArray::UNINIT;
        static mut TILES: SharedArray<Tile, 4> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, drafts, width) = (rows as usize, drafts as usize, width as usize);
        let first = thread::blockIdx_y() as usize * 16;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let start = thread::blockIdx_x() as usize * 32;
        if first >= drafts || start >= rows {
            return;
        }
        let row = start + warp * 8;
        let blocks = width / 32;
        let mut sums = [0.0f32; 4];
        let mut block = 0;
        while block < blocks {
            split_columns!(HIGH, LOW, vectors, first, drafts, width, block * 32, thread);
            if row < rows {
                let tile = unsafe { &raw mut TILES[warp] };
                unsafe { load_tile(tile, codes, scales, row, rows, block, blocks, lane) };
                warp::sync_mask(u32::MAX);
                each!(PART in [0 1] {
                    if block + PART < blocks {
                        unsafe {
                            let part = part_of_rows(&raw const HIGH, &raw const LOW, lane, PART * 16);
                            add_tile(&mut sums, tile, &part, PART, lane);
                        }
                    }
                });
            }
            thread::sync_threads();
            block += 2;
        }
        each_place!(first, lane, row, |K, draft, column| {
            if draft < drafts && column < rows {
                let to = draft * rows + column;
                put!(out, to, if from.is_empty() { take!(out, to) } else { from[to] } + sums[K]);
            }
        });
    }

    /// `rt_eag3_mxfp4_tc_qkv_kernel` (src/runtime/17_eagle3_kernels.cuh:982): `project_8` for up to 16 drafts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * width, queries.len() == drafts * width, keys.len() == drafts * key_width,
        values.len() == drafts * key_width, 32 * query_codes.len() == width * width,
        32 * query_scales.len() == width * width, 32 * key_codes.len() == key_width * width,
        32 * key_scales.len() == key_width * width, 32 * value_codes.len() == key_width * width,
        32 * value_scales.len() == key_width * width, width + 2 * key_width <= 32 * grid.x, drafts <= 16 * grid.y,
    ))]
    pub fn project_qkv_16(
        vectors: &[f32], query_codes: &[Quad], query_scales: &[u8], key_codes: &[Quad], key_scales: &[u8],
        value_codes: &[Quad], value_scales: &[u8], mut queries: DisjointSlice<f32, Grid>,
        mut keys: DisjointSlice<f32, Grid>, mut values: DisjointSlice<f32, Grid>, drafts: u32, width: u32,
        key_width: u32,
    ) {
        static mut HIGH: Rows<36> = SharedArray::UNINIT;
        static mut LOW: Rows<36> = SharedArray::UNINIT;
        static mut TILES: SharedArray<Tile, 4> = SharedArray::UNINIT;
        let _ = launch;
        let (drafts, width, key_width) = (drafts as usize, width as usize, key_width as usize);
        let first = thread::blockIdx_y() as usize * 16;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let start = thread::blockIdx_x() as usize * 32;
        if first >= drafts || start >= width + 2 * key_width {
            return;
        }
        let row = start + warp * 8;
        let (which, row, rows, codes, scales) = if row < width {
            (0, row, width, query_codes, query_scales)
        } else if row < width + key_width {
            (1, row - width, key_width, key_codes, key_scales)
        } else {
            // A warp past the end has no row.
            (2, row - width - key_width, key_width, value_codes, value_scales)
        };
        let blocks = width / 32;
        let mut sums = [0.0f32; 4];
        let mut block = 0;
        while block < blocks {
            split_columns!(HIGH, LOW, vectors, first, drafts, width, block * 32, thread);
            if row < rows {
                let tile = unsafe { &raw mut TILES[warp] };
                unsafe { load_tile(tile, codes, scales, row, rows, block, blocks, lane) };
                warp::sync_mask(u32::MAX);
                each!(PART in [0 1] {
                    if block + PART < blocks {
                        unsafe {
                            let part = part_of_rows(&raw const HIGH, &raw const LOW, lane, PART * 16);
                            add_tile(&mut sums, tile, &part, PART, lane);
                        }
                    }
                });
            }
            thread::sync_threads();
            block += 2;
        }
        each_place!(first, lane, row, |K, draft, column| {
            if draft < drafts && column < rows {
                match which {
                    0 => put!(queries, draft * rows + column, sums[K]),
                    1 => put!(keys, draft * rows + column, sums[K]),
                    _ => put!(values, draft * rows + column, sums[K]),
                }
            }
        });
    }

    /// `rt_eag3_mxfp4_tc_swiglu_kernel` (src/runtime/17_eagle3_kernels.cuh:1132): `gate` for several drafts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * width, out.len() == drafts * rows, 32 * gate_codes.len() == rows * width,
        32 * gate_scales.len() == rows * width, 32 * codes.len() == rows * width, 32 * scales.len() == rows * width,
        rows <= 32 * grid.x, drafts <= 16 * grid.y,
    ))]
    pub fn gate_16(
        vectors: &[f32], gate_codes: &[Quad], gate_scales: &[u8], codes: &[Quad], scales: &[u8],
        mut out: DisjointSlice<f32, Grid>, drafts: u32, rows: u32, width: u32,
    ) {
        static mut HIGH: Rows<36> = SharedArray::UNINIT;
        static mut LOW: Rows<36> = SharedArray::UNINIT;
        static mut GATES: SharedArray<Tile, 4> = SharedArray::UNINIT;
        static mut TILES: SharedArray<Tile, 4> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, drafts, width) = (rows as usize, drafts as usize, width as usize);
        let first = thread::blockIdx_y() as usize * 16;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let start = thread::blockIdx_x() as usize * 32;
        if first >= drafts || start >= rows {
            return;
        }
        let row = start + warp * 8;
        let blocks = width / 32;
        let (mut gates, mut sums) = ([0.0f32; 4], [0.0f32; 4]);
        let mut block = 0;
        while block < blocks {
            split_columns!(HIGH, LOW, vectors, first, drafts, width, block * 32, thread);
            if row < rows {
                let (gate, tile) = unsafe { (&raw mut GATES[warp], &raw mut TILES[warp]) };
                unsafe {
                    load_tile(gate, gate_codes, gate_scales, row, rows, block, blocks, lane);
                    load_tile(tile, codes, scales, row, rows, block, blocks, lane);
                }
                warp::sync_mask(u32::MAX);
                each!(PART in [0 1] {
                    if block + PART < blocks {
                        unsafe {
                            let part = part_of_rows(&raw const HIGH, &raw const LOW, lane, PART * 16);
                            add_tile(&mut gates, gate, &part, PART, lane);
                            add_tile(&mut sums, tile, &part, PART, lane);
                        }
                    }
                });
            }
            thread::sync_threads();
            block += 2;
        }
        each_place!(first, lane, row, |K, draft, column| {
            if draft < drafts && column < rows {
                put!(out, draft * rows + column, swish(gates[K]) * sums[K]);
            }
        });
    }

    /// `rt_eag3_vocab_head_part_tc_kernel` (src/runtime/17_eagle3_kernels.cuh:1302): `best_token_8` for up to 16 drafts
    /// and a rank of 128 at most.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        vectors.len() == drafts * rank, scores.len() == drafts * parts, ids.len() == drafts * parts, rank <= 128,
        32 * codes.len() == bias.len() * rank, 32 * scales.len() == bias.len() * rank, parts <= grid.x,
        drafts <= 16 * grid.y,
    ))]
    pub fn best_token_16(
        vectors: &[f32], codes: &[Quad], scales: &[u8], bias: &[u16], seeds: &[u64], positions: &[u64],
        temperatures: &[f32], mut scores: DisjointSlice<f64, Grid>, mut ids: DisjointSlice<i32, Grid>, coupling: f64,
        step: u32, drafts: u32, rank: u32, parts: u32,
    ) {
        static mut HIGH: Rows<68> = SharedArray::UNINIT;
        static mut LOW: Rows<68> = SharedArray::UNINIT;
        static mut LOGITS: SharedArray<[f32; CHUNK], 16> = SharedArray::UNINIT;
        static mut DRAFTS: SharedArray<Draft, 16> = SharedArray::UNINIT;
        static mut BOUNDS: SharedArray<BlockAtomicI32, 16> = SharedArray::UNINIT;
        static mut CODES: SharedArray<Quad, { CHUNK * SHORT_RANK / 32 }, 16> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, { CHUNK * SHORT_RANK / 32 }> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f64, 4> = SharedArray::UNINIT;
        static mut IDS: SharedArray<i32, 4> = SharedArray::UNINIT;
        let _ = launch;
        let (part, first) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize * 16);
        let (drafts, rank, parts) = (drafts as usize, rank as usize, parts as usize);
        if first >= drafts || part >= parts {
            return;
        }
        let there = (drafts - first).min(16);
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let blocks = rank / 32;
        let mut k = 0;
        while k < 16 {
            if thread < rank / 2 {
                let from = (first + k) * rank + 2 * thread;
                let (a, b) = if k < there { (vectors[from], vectors[from + 1]) } else { (0.0, 0.0) };
                unsafe { (HIGH[k][thread], LOW[k][thread]) = split(a, b) };
            }
            k += 1;
        }
        know!(DRAFTS, BOUNDS, first, there, 16, thread, coupling, step, seeds, positions, temperatures);
        thread::sync_threads();

        let mut best = [(LOWEST, 0i32); 16];
        let mut from = part * CHUNK;
        while from < bias.len() {
            let here = (bias.len() - from).min(CHUNK);
            copy_chunk!(CODES, SCALES, codes, scales, from, here, blocks, thread);
            // A warp has 32 tokens, eight at a time.
            each!(TURN in [0 1 2 3] {
                let start = warp * 32 + TURN * 8;
                if start < here {
                    let row = start + lane / 4;
                    let column = start + 2 * (lane % 4);
                    let mut sums = [0.0f32; 4];
                    let mut block = 0;
                    while block < blocks {
                        let scale = |column: usize| {
                            let place = column * blocks + block;
                            if column < here { of_scale(unsafe { SCALES[place] } as u32) } else { 0.0 }
                        };
                        let codes = if row < here { unsafe { CODES[row * blocks + block] } } else { NOTHING };
                        let rows = unsafe { part_of_rows(&raw const HIGH, &raw const LOW, lane, block * 16) };
                        let its = unsafe { products(&rows, codes, lane) };
                        let (a, b) = (scale(column), scale(column + 1));
                        sums = [
                            its[0].mul_add(a, sums[0]), its[1].mul_add(b, sums[1]), its[2].mul_add(a, sums[2]),
                            its[3].mul_add(b, sums[3]),
                        ];
                        block += 1;
                    }
                    each!(K in [0 1 2 3] {
                        if column + K % 2 < here {
                            unsafe { LOGITS[lane / 4 + K / 2 * 8][column + K % 2] = sums[K] };
                        }
                    });
                }
            });
            thread::sync_threads();

            let token = from + thread;
            let more = if thread < here { from_f16(bias[token]) } else { 0.0 };
            each_draft!(16, K < there, {
                let (draft, bound) = unsafe { (DRAFTS[K], &BOUNDS[K]) };
                let logit = if thread < here { (unsafe { LOGITS[K][thread] }) + more } else { 0.0 };
                consider(&mut best[K], thread < here, draft, logit, token as u32, coupling, bound);
            });
            thread::sync_threads();
            from += parts * CHUNK;
        }
        each_draft!(16, K < there, {
            let best = unsafe { best_of_block!(best[K], thread, 4, SCORES, IDS) };
            if thread == 0 {
                put!(scores, (first + K) * parts + part, best.0);
                put!(ids, (first + K) * parts + part, best.1);
            }
            thread::sync_threads();
        });
    }
}
