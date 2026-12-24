//! The router in two passes. The first multiplies with weights of 8 bits, whose errors have a known bound, and keeps
//! the experts that may be among a row's best six. The second computes the scores of just these with the weights of
//! bf16. All paths and lines are those of include/ds41_router_l2_prefetch_cuda.cuh in ds41-fast.
//!
//! `codes` has the weights as integers, `scale` what a one is worth in each expert's column, and `error` how far the
//! sum of a row whose norm is 1 can be off. `bounds` has the least and the most that a score can be, each as an f16,
//! and shares its memory with the scores. `kept` has a bit for each expert of a row, and `chosen` the experts that any
//! row keeps.

use crate::beside::{last_to_arrive, write_gated};
use crate::linear::total;
use crate::router::{best_six, best_six_listed, either, weigh_six};
use crate::tools::*;
use crate::{each, list_few, twins, up_to};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32, DeviceAtomicU32, SystemAtomicU32};
use cuda_device::bf16x2::sub_bf16x2;
use cuda_device::prmt::prmt;
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, ptx_asm, thread, warp,
};
use ds41_common::{HIDDEN, put};

/// The least and the most of a score that nothing is known about: two f16 that are no numbers.
const UNSURE: u32 = 0x7E00_7E00;
/// The bits for all experts take this many words.
const WORDS: usize = EXPERTS / 32;
/// The columns that the shared expert's layers have on a rank.
const INNER: usize = 576;

/// The number after a positive one.
#[inline(always)]
fn next_up(value: f32) -> f32 {
    if value.is_finite() { f32::from_bits(value.to_bits() + 1) } else { value }
}

/// How far a sum can be off for a row whose norm is 1, given the norms of the weights' errors and of the weights:
/// `compute_cert_router_row_bound` (ds41_router_l2_prefetch.hpp:351).
#[inline(always)]
fn most_error(of_errors: f64, of_weights: f64) -> f32 {
    if !of_errors.is_finite() || !of_weights.is_finite() || of_errors < 0.0 || of_weights < 0.0 {
        return f32::INFINITY;
    }
    let exact = of_errors.mul_add(1.0 + 5.0e-4, of_weights * 2.0e-4) + 1.0e-35;
    let value = exact as f32;
    next_up(if value.is_finite() && (value as f64) < exact { next_up(value) } else { value })
}

/// The sum of the squares of eight numbers of bf16.
#[inline(always)]
fn squares_of(it: [u32; 4]) -> f32 {
    let (a, b) = convert::cvt_f32x2_bf16x2(it[0]);
    let (c, d) = convert::cvt_f32x2_bf16x2(it[1]);
    let (e, f) = convert::cvt_f32x2_bf16x2(it[2]);
    let (g, h) = convert::cvt_f32x2_bf16x2(it[3]);
    let sum = e.mul_add(e, f.mul_add(f, g.mul_add(g, h * h)));
    a.mul_add(a, b.mul_add(b, c.mul_add(c, d.mul_add(d, sum))))
}

/// The norm of a row, given the sum of its squares.
#[inline(always)]
fn norm(squares: f32) -> f32 {
    if squares.is_finite() { squares.sqrt() } else { f32::INFINITY }
}

/// Four integers of 8 bits times four numbers of bf16.
#[inline(always)]
fn four_products(codes: u32, x: [u32; 2]) -> f32 {
    let (a, b) = convert::cvt_f32x2_bf16x2(x[0]);
    let (c, d) = convert::cvt_f32x2_bf16x2(x[1]);
    let code = |at: u32| ((codes >> (at * 8)) as u8 as i8) as f32;
    code(0).mul_add(a, code(1).mul_add(b, code(2).mul_add(c, code(3) * d)))
}

/// Two integers of 8 bits as numbers of bf16, by bits: `i8x2_packed_to_bf16x2` (ds41_dspark_int8_head.cuh:151).
#[inline(always)]
fn pair_of_codes(codes: u32) -> u32 {
    let twice = prmt(codes, 0x4343, 0x5140);
    sub_bf16x2(twice & 0xFF7F_FF7F, twice & 0xFF80_FF80)
}

/// A score, given the sum of the products.
#[inline(always)]
fn score_of(sum: f32) -> f32 {
    (if sum > 20.0 { sum } else { sum.exp().ln_1p() }).sqrt()
}

/// The least and the most that a score with its bias can be, as two f16: `p20d_pack_bounds_f16` (:320).
#[inline(always)]
fn bounds_of(sum: f32, norm: f32, error: f32, bias: f32) -> u32 {
    if !norm.is_finite() || norm < 0.0 {
        return UNSURE;
    }
    let off = norm * error;
    if !sum.is_finite() || !off.is_finite() || !bias.is_finite() || off < 0.0 {
        return UNSURE;
    }
    let (least, most) = (score_of(sum - off), score_of(sum + off));
    if !least.is_finite() || !most.is_finite() {
        return UNSURE;
    }
    let margin = 1.0e-5 * (1.0 + most.abs() + bias.abs());
    let (least, most) = ((least + bias) - margin, (most + bias) + margin);
    if !least.is_finite() || !most.is_finite() {
        return UNSURE;
    }
    let (low, high): (u16, u16);
    unsafe {
        ptx_asm!("cvt.rm.f16.f32 %0, %1;", out("=h") low, in("f") least, options(register_only));
        ptx_asm!("cvt.rp.f16.f32 %0, %1;", out("=h") high, in("f") most, options(register_only));
    }
    if low & 0x7C00 == 0x7C00 || high & 0x7C00 == 0x7C00 { UNSURE } else { low as u32 | (high as u32) << 16 }
}

/// The sixth highest of a row's numbers. Each lane has 12 of the 384 experts, and the lower id of two equal ones is
/// first.
#[inline(always)]
fn sixth_highest(all: [f32; 12], lane: usize) -> f32 {
    let mut used = 0u32;
    let mut sixth = f32::NEG_INFINITY;
    each!(K in [0 1 2 3 4 5] {
        let (mut most, mut id) = (f32::NEG_INFINITY, 1u32 << 29);
        each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
            let other = (T * 32 + lane) as u32;
            if used >> T & 1 == 0 && (all[T] > most || (all[T] == most && other < id)) {
                (most, id) = (all[T], other);
            }
        });
        each!(FAR in [16 8 4 2 1] {
            let its_most = warp::shuffle_xor_f32(most, FAR as u32);
            let its_id = warp::shuffle_xor(id, FAR as u32);
            if its_most > most || (its_most == most && its_id < id) {
                (most, id) = (its_most, its_id);
            }
        });
        if id < EXPERTS as u32 && id as usize % 32 == lane {
            used |= 1 << (id / 32);
        }
        if K == PICKS - 1 {
            sixth = most;
        }
    });
    sixth
}

/// Keeps the experts of each row whose score can be as high as the sixth of the least scores, or all if a bound isn't
/// certain: `p20d_run_cert_filter_packed_last_cta` (:370). The last block of a grid does it, with four warps.
macro_rules! keep_experts {
    ($bounds:ident, $kept:ident, $chosen:ident, $choices:ident, $m:ident, $thread:ident) => {
        static mut ANY: SharedArray<BlockAtomicU32, WORDS> = SharedArray::UNINIT;
        let (warp, lane) = ($thread / 32, $thread % 32);
        if $thread < WORDS {
            unsafe { &ANY[$thread] }.store(0, Relaxed);
        }
        thread::sync_threads();
        let mut row = warp;
        while row < $m {
            let mut least = [0.0f32; 12];
            let mut most = [0.0f32; 12];
            let mut sure = true;
            each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                let at = row * EXPERTS + T * 32 + lane;
                assert!(at < $bounds.len());
                let it = word_cg(unsafe { $bounds.get_unchecked_mut(at) });
                if it & 0x7C00 == 0x7C00 || it >> 16 & 0x7C00 == 0x7C00 {
                    sure = false;
                } else {
                    (least[T], most[T]) = convert::cvt_f32x2_f16x2(it);
                }
            });
            let mut all = warp::any_sync(!0, !sure);
            let mut sixth = f32::NEG_INFINITY;
            if !all {
                sixth = sixth_highest(least, lane);
                all = !sixth.is_finite();
            }
            let mut mine = !0u32;
            if !all {
                let mut count = 0u32;
                each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                    let word = warp::ballot(most[T] >= sixth);
                    if lane == T {
                        mine = word;
                    }
                    count += word.count_ones();
                });
                if count < PICKS as u32 {
                    mine = !0;
                }
            }
            if lane < WORDS {
                put!($kept, row * WORDS + lane, mine);
                unsafe { &ANY[lane] }.fetch_or(mine, Relaxed);
            }
            row += 4;
        }
        thread::sync_threads();
        if warp == 0 {
            let word = if lane < WORDS { unsafe { &ANY[lane] }.load(Relaxed) } else { 0 };
            let mut upto = [word.count_ones()];
            up_to!(upto, lane, [1 2 4 8]);
            if lane == WORDS - 1 {
                put!($choices, 0, upto[0]);
            }
            if lane < WORDS {
                let mut to = (upto[0] - word.count_ones()) as usize;
                let mut rest = word;
                while rest != 0 {
                    put!($chosen, to, lane as u32 * 32 + rest.trailing_zeros());
                    to += 1;
                    rest &= rest - 1;
                }
            }
        }
        thread::sync_threads();
        fence::threadfence();
    };
}

/// Writes the bounds of up to `$most` rows' scores for the 8 experts of a block. The first `$warps` warps multiply, and
/// the others add up the squares of the rows meanwhile. `$step` times 16 numbers are in shared memory at a time, and
/// there is room for `$stages` steps.
macro_rules! bound_tile {
    (
        $most:literal rows, $step:literal x 16, $stages:literal stages [$($ahead:literal)*], $warps:literal warps,
        $slots:tt,
        $x:ident, $codes:ident, $scale:ident, $error:ident, $bias:ident, $bias_bf16:ident, $bounds:ident, $m:ident,
        $early:ident, $block:ident, $thread:ident, $X:ident, $W:ident
    ) => {{
        // Lengths in 16 bytes: a step of a row of `x`, and of a column of the weights.
        const WIDE: usize = $step * 2;
        const STEPS: usize = HIDDEN / 16 / $step;
        const REST: usize = 4 - $warps;
        static mut NORM: SharedArray<f32, $most> = SharedArray::UNINIT;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let (group, pair) = (lane / 4, lane % 4);
        let (first, last) = (evict_first(), evict_last());
        let mut at = $thread;
        while at < ($most - $m) * WIDE {
            let mut stage = 0usize;
            while stage < $stages {
                unsafe { *(&raw mut $X[((stage * $most + $m) * WIDE + at) * 4] as *mut u128) = 0 };
                stage += 1;
            }
            at += 128;
        }
        macro_rules! ask_w {
            ($at_step:expr) => {
                let mut at = $thread;
                while at < 8 * $step {
                    let (row, column) = (at / $step, at % $step);
                    let to = ($at_step % $stages * 8 + row) * $step + (column ^ row);
                    let from = &$codes[($block * 8 + row) * (HIDDEN / 16) + $at_step * $step + column];
                    unsafe { copy_16(&raw mut $W[to * 4], from, first) };
                    at += 128;
                }
            };
        }
        macro_rules! ask_x {
            ($at_step:expr) => {
                let mut at = $thread;
                while at < $m * WIDE {
                    let (row, column) = (at / WIDE, at % WIDE);
                    let to = ($at_step % $stages * $most + row) * WIDE + (column ^ (row % 8));
                    let from = &$x[row * (HIDDEN / 8) + $at_step * WIDE + column];
                    unsafe { copy_16(&raw mut $X[to * 4], from, last) };
                    at += 128;
                }
                unsafe { cp_async_commit_group() };
            };
        }
        $(ask_w!($ahead);)*
        unsafe { cp_async_commit_group() };
        wait_for_kernel($early);
        $(ask_x!($ahead);)*

        let mut sums = [0.0f32; 4];
        let mut squares = [0.0f32; ($most + REST - 1) / REST];
        let mut step = 0usize;
        while step < STEPS {
            let next = step + $stages - 1;
            if next < STEPS {
                ask_w!(next);
                ask_x!(next);
                unsafe { cp_async_wait_group($stages - 1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            let stage = step % $stages;
            if warp < $warps {
                let row = warp * 16 + if $most == 8 { lane % 8 } else { lane % 16 };
                let mut k = 0usize;
                while k < $step {
                    let from = (stage * $most + row) * WIDE + ((k * 2 + lane / 16) ^ (row % 8));
                    let of_w = (stage * 8 + group) * $step + (k ^ group);
                    unsafe {
                        let mut a = ldmatrix_x4(&raw const $X[from * 4]);
                        if $most == 8 {
                            (a[1], a[3]) = (0, 0);
                        }
                        let codes = &raw const $W[of_w * 4] as *const u16;
                        let b = [
                            pair_of_codes(*codes.add(pair) as u32),
                            pair_of_codes(*codes.add(4 + pair) as u32),
                        ];
                        sums = mma_m16n8k16_f32_bf16(sums, a, b);
                    }
                    k += 1;
                }
            } else {
                each!(I in $slots {
                    let row = warp - $warps + I * REST;
                    if row < $m {
                        let mut column = lane;
                        while column < WIDE {
                            let from = (stage * $most + row) * WIDE + (column ^ (row % 8));
                            squares[I] += squares_of(words(unsafe { *(&raw const $X[from * 4] as *const u128) }));
                            column += 32;
                        }
                    }
                });
            }
            thread::sync_threads();
            step += 1;
        }

        if warp >= $warps {
            each!(I in $slots {
                let row = warp - $warps + I * REST;
                if row < $m {
                    let sum = total(squares[I]);
                    if lane == 0 {
                        unsafe { NORM[row] = norm(sum) };
                    }
                }
            });
        }
        thread::sync_threads();
        if warp < $warps {
            let row = warp * 16 + group;
            let expert = $block * 8 + pair * 2;
            each!(K in [0 1] {
                let its = expert + K;
                let (scale, error, bias) = ($scale[its], $error[its], either($bias, $bias_bf16, its));
                if row < $m {
                    put!($bounds, row * EXPERTS + its, bounds_of(sums[K] * scale, NORM[row], error, bias));
                }
                if $most > 8 && row + 8 < $m {
                    let norm = unsafe { NORM[row + 8] };
                    put!($bounds, (row + 8) * EXPERTS + its, bounds_of(sums[2 + K] * scale, norm, error, bias));
                }
            });
        }
    }};
}

/// Counts a block that has written its part, and returns in all blocks but the last of `$all`.
macro_rules! only_the_last {
    ($arrived:expr, $all:expr, $thread:ident) => {
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        fence::threadfence();
        thread::sync_threads();
        if $thread == 0 {
            unsafe { LAST[0] = last_to_arrive(&$arrived, $all) as u32 };
        }
        thread::sync_threads();
        if unsafe { LAST[0] } == 0 {
            return;
        }
    };
}

#[cuda_module]
pub mod certified {
    use super::*;

    /// `p20d_build_cert_int8_router_kernel` (:143): the weights of an expert as integers up to 127, with their scale
    /// and the most that a sum can be off. An expert with a weight that is no number gets zeros and an infinite error.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        codes.len() == w.len(), scale.len() == experts, error.len() == experts, experts <= grid.x,
    ))]
    pub fn code_gate(
        w: &[u16], mut codes: DisjointSlice<i8>, mut scale: DisjointSlice<f32>, mut error: DisjointSlice<f32>,
        experts: u32, width: u32,
    ) {
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut ERRORS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut BAD: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        static mut NORM: SharedArray<f64, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (expert, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let (warp, lane) = (thread / 32, thread % 32);
        let width = width as usize;
        if expert >= experts as usize {
            return;
        }
        if thread == 0 {
            unsafe { &BAD[0] }.store(0, Relaxed);
        }
        thread::sync_threads();

        let (mut most, mut squares, mut bad) = (0.0f32, 0.0f64, false);
        let mut at = thread;
        while at < width {
            let value = convert::bf16_to_f32(w[expert * width + at]);
            if !value.is_finite() {
                bad = true;
            } else {
                if value.abs() > most {
                    most = value.abs();
                }
                squares = (value as f64).mul_add(value as f64, squares);
            }
            at += 256;
        }
        if bad {
            unsafe { &BAD[0] }.fetch_or(1, Relaxed);
        }
        each!(FAR in [16 8 4 2 1] {
            most = most.max(warp::shuffle_xor_f32(most, FAR as u32));
            squares += warp::shuffle_xor_f64(squares, FAR as u32);
        });
        if lane == 0 {
            unsafe {
                MOST[warp] = most;
                SQUARES[warp] = squares;
            }
        }
        thread::sync_threads();
        let bad = unsafe { &BAD[0] }.load(Relaxed) != 0;
        if thread == 0 {
            if bad {
                put!(scale, expert, 0.0);
                put!(error, expert, f32::INFINITY);
            } else {
                let (mut most, mut squares) = (0.0f32, 0.0f64);
                each!(K in [0 1 2 3 4 5 6 7] {
                    most = most.max(unsafe { MOST[K] });
                    squares += unsafe { SQUARES[K] };
                });
                let its = if most > 0.0 { most / 127.0 } else { 0.0 };
                unsafe {
                    SCALE[0] = its;
                    NORM[0] = squares.sqrt();
                }
                put!(scale, expert, its);
            }
        }
        thread::sync_threads();
        if bad {
            let mut at = thread;
            while at < width {
                put!(codes, expert * width + at, 0);
                at += 256;
            }
            return;
        }

        let its = unsafe { SCALE[0] };
        let per_one = if its > 0.0 { 1.0 / its as f64 } else { 0.0 };
        let mut errors = 0.0f64;
        let mut at = thread;
        while at < width {
            let value = convert::bf16_to_f32(w[expert * width + at]) as f64;
            let code = if its > 0.0 { ((value * per_one).round_ties_even() as i32).min(127).max(-127) } else { 0 };
            put!(codes, expert * width + at, code as i8);
            let off = value - code as f64 * its as f64;
            errors = off.mul_add(off, errors);
            at += 256;
        }
        each!(FAR in [16 8 4 2 1] {
            errors += warp::shuffle_xor_f64(errors, FAR as u32);
        });
        if lane == 0 {
            unsafe { ERRORS[warp] = errors };
        }
        thread::sync_threads();
        if thread == 0 {
            let mut errors = 0.0f64;
            each!(K in [0 1 2 3 4 5 6 7] {
                errors += unsafe { ERRORS[K] };
            });
            put!(error, expert, most_error(errors.sqrt(), NORM[0]));
        }
    }
}

/// `p20d_cert_router_screen_gemv_96cta_kernel` (:1204): the bounds for one row, with an expert for each warp of 96
/// blocks. The last block keeps the experts.
macro_rules! bound_row {
    ($(#[$attribute:meta])* $name:ident, early $early:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 640, codes.len() == 122880, scale.len() == 384, error.len() == 384, bounds.len() == 384,
                kept.len() == 12, chosen.len() == 384, choices.len() == 1, grid.x == 96,
            ))]
            pub fn $name(
                x: &[u128], codes: &[u128], scale: &[f32], error: &[f32], bias: &[f32], bias_bf16: &[u16],
                mut bounds: DisjointSlice<u32>, mut kept: DisjointSlice<u32>, mut chosen: DisjointSlice<u32>,
                mut choices: DisjointSlice<u32>, arrived: &[DeviceAtomicU32],
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let lane = thread % 32;
                let expert = thread::blockIdx_x() as usize * 4 + thread / 32;
                let policy = evict_first();
                wait_for_kernel(EARLY);
                let (mut sum, mut squares) = (0.0f32, 0.0f32);
                let mut at = lane;
                while at < HIDDEN / 16 {
                    let c = load_16(&codes[expert * (HIDDEN / 16) + at], policy);
                    let (a, b) = (words(x[at * 2]), words(x[at * 2 + 1]));
                    sum += (four_products(c[0], [a[0], a[1]]) + four_products(c[1], [a[2], a[3]]))
                        + (four_products(c[2], [b[0], b[1]]) + four_products(c[3], [b[2], b[3]]));
                    squares += squares_of(a) + squares_of(b);
                    at += 32;
                }
                let its_norm = norm(total(squares));
                let sum = total(sum);
                if lane == 0 {
                    let bias = either(bias, bias_bf16, expert);
                    put!(bounds, expert, bounds_of(sum * scale[expert], its_norm, error[expert], bias));
                }
                only_the_last!(arrived[0], 96, thread);
                let rows = 1usize;
                keep_experts!(bounds, kept, chosen, choices, rows, thread);
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(bound_row!(bound_row | bound_row_early));

/// `p20d_cert_router_screen_standalone_kernel` (:1311): the bounds for up to `$most` rows, 8 experts to each of 48
/// blocks. The last block keeps the experts.
macro_rules! bound_rows {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $most:literal rows, $step:literal x 16,
        $warps:literal warps, $slots:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 3)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $most, x.len() == 640 * m, codes.len() == 122880, scale.len() == 384, error.len() == 384,
                bounds.len() == 384 * m, kept.len() == 12 * m, chosen.len() == 384, choices.len() == 1, grid.x == 48,
            ))]
            pub fn $name(
                x: &[u128], codes: &[u128], scale: &[f32], error: &[f32], bias: &[f32], bias_bf16: &[u16],
                mut bounds: DisjointSlice<u32>, mut kept: DisjointSlice<u32>, mut chosen: DisjointSlice<u32>,
                mut choices: DisjointSlice<u32>, arrived: &[DeviceAtomicU32], m: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $most * $step * 8 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 8 * $step * 4 }, 16> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
                let m = m as usize;
                bound_tile!(
                    $most rows, $step x 16, 2 stages [0], $warps warps, $slots, x, codes, scale, error, bias, bias_bf16,
                    bounds, m, EARLY, block, thread, X, W
                );
                only_the_last!(arrived[0], 48, thread);
                keep_experts!(bounds, kept, chosen, choices, m, thread);
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(bound_rows!(bound_8_rows | bound_8_rows_early, 8 rows, 32 x 16, 1 warps, [0 1 2]));
twins!(bound_rows!(bound_16_rows | bound_16_rows_early, 16 rows, 32 x 16, 1 warps, [0 1 2 3 4 5]));
twins!(
    bound_rows!(bound_32_rows | bound_32_rows_early, 32 rows, 16 x 16, 2 warps, [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15])
);

/// `p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel` (:795): 48 blocks do what `bound_rows` does, and 144
/// more multiply for the first two layers of the shared expert, 8 columns to a block. `gate_up` has the two layers'
/// results, one after another. Who completes 32 columns of both makes the codes.
macro_rules! bound_and_gate {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $most:literal rows, $step:literal x 16,
        $stages:literal stages $ahead:tt, $slots:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $most, x.len() == 320 * m, x_scale.len() == 160 * m, w1.len() == 184320, s1.len() == 2880,
                w3.len() == 184320, s3.len() == 2880, gate_up.len() == 1152 * m, coded.len() == 576 * m,
                scales.len() == 18 * m, plain.len() == 640 * m, codes.len() == 122880, scale.len() == 384,
                error.len() == 384, bounds.len() == 384 * m, kept.len() == 12 * m, chosen.len() == 384,
                choices.len() == 1, grid.x == 192,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w1: &[u128], s1: &[u8], w3: &[u128], s3: &[u8],
                mut gate_up: DisjointSlice<f32>,
                gated: &[DeviceAtomicU32], mut coded: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, plain: &[u128],
                codes: &[u128], scale: &[f32], error: &[f32], bias: &[f32], bias_bf16: &[u16],
                mut bounds: DisjointSlice<u32>, mut kept: DisjointSlice<u32>, mut chosen: DisjointSlice<u32>,
                mut choices: DisjointSlice<u32>, arrived: &[DeviceAtomicU32], m: u32,
            ) {
                static mut X: SharedArray<u32, { $stages * $most * $step * 8 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { $stages * 8 * $step * 8 }, 16> = SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u8, { $stages * $most * $step }> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u8, { $stages * $step }> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
                let m = m as usize;
                if block < EXPERTS / 8 {
                    bound_tile!(
                        $most rows, $step x 16, $stages stages $ahead, 1 warps, $slots, plain, codes, scale, error,
                        bias,
                        bias_bf16, bounds, m, EARLY, block, thread, X, W
                    );
                    only_the_last!(arrived[0], 48, thread);
                    keep_experts!(bounds, kept, chosen, choices, m, thread);
                } else {
                    let up = block >= (EXPERTS + INNER) / 8;
                    let column = (block * 8 - EXPERTS) % INNER;
                    let (w, w_scale) = if up { (w3, s3) } else { (w1, s1) };
                    let sums = gate_tile!(
                        $most rows, $step blocks, $stages stages $ahead, x, x_scale, w, w_scale, column, m, EARLY,
                        thread, X,
                        W, X_SCALE, W_SCALE
                    );
                    if thread < 32 {
                        let row = thread / 4;
                        let to = (if up { m } else { 0 } + row) * INNER + column + thread % 4 * 2;
                        each!(K in [0 1] {
                            if row < m {
                                put!(gate_up, to + K, sums[K]);
                            }
                            if $most > 8 && row + 8 < m {
                                put!(gate_up, to + 8 * INNER + K, sums[2 + K]);
                            }
                        });
                    }
                    only_the_last!(gated[column / 32], 8, thread);
                    write_gated(&mut gate_up, &mut coded, &mut scales, m, column / 32, thread);
                }
                start_next_kernel(EARLY);
            }
        }
    };
}

/// Up to `$most` rows of codes times 8 columns, in the first warp. `$step` blocks of 32 numbers are in shared memory at
/// a time, and there is room for `$stages` steps.
macro_rules! gate_tile {
    (
        $most:literal rows, $step:literal blocks, $stages:literal stages [$($ahead:literal)*], $x:ident, $x_scale:ident,
        $w:ident, $w_scale:ident, $column:ident, $m:ident, $early:ident, $thread:ident, $X:ident, $W:ident,
        $X_SCALE:ident,
        $W_SCALE:ident
    ) => {{
        const WIDE: usize = $step * 2;
        const BLOCKS: usize = HIDDEN / 32;
        const STEPS: usize = BLOCKS / $step;
        let (first, last) = (evict_first(), evict_last());
        let mut at = $thread;
        while at < ($most - $m) * WIDE {
            let mut stage = 0usize;
            while stage < $stages {
                unsafe { *(&raw mut $X[((stage * $most + $m) * WIDE + at) * 4] as *mut u128) = 0 };
                if at < ($most - $m) * $step {
                    unsafe { $X_SCALE[(stage * $most + $m) * $step + at] = 127 };
                }
                stage += 1;
            }
            at += 128;
        }
        macro_rules! ask_w {
            ($at_step:expr) => {
                let mut at = $thread;
                while at < 8 * WIDE {
                    let (row, column) = (at / WIDE, at % WIDE);
                    let to = ($at_step % $stages * 8 + row) * WIDE + (column ^ row);
                    let from = &$w[($column + row) * (HIDDEN / 16) + $at_step * WIDE + column];
                    unsafe { copy_16(&raw mut $W[to * 4], from, first) };
                    at += 128;
                }
                if $thread < $step {
                    let its = $w_scale[$column / 32 * BLOCKS + $at_step * $step + $thread];
                    unsafe { $W_SCALE[$at_step % $stages * $step + $thread] = its };
                }
            };
        }
        macro_rules! ask_x {
            ($at_step:expr) => {
                let mut at = $thread;
                while at < $m * WIDE {
                    let (row, column) = (at / WIDE, at % WIDE);
                    let to = ($at_step % $stages * $most + row) * WIDE + (column ^ (row % 8));
                    let from = &$x[row * (HIDDEN / 16) + $at_step * WIDE + column];
                    unsafe { copy_16(&raw mut $X[to * 4], from, last) };
                    at += 128;
                }
                let mut at = $thread;
                while at < $m * $step {
                    let its = $x_scale[at / $step * BLOCKS + $at_step * $step + at % $step];
                    unsafe { $X_SCALE[$at_step % $stages * $most * $step + at] = its };
                    at += 128;
                }
                unsafe { cp_async_commit_group() };
            };
        }
        $(ask_w!($ahead);)*
        unsafe { cp_async_commit_group() };
        wait_for_kernel($early);
        $(ask_x!($ahead);)*

        let (group, t) = ($thread % 32 / 4, $thread % 4);
        let row = if $most == 8 { $thread % 8 } else { $thread % 16 };
        let of_scale = if $most > 8 && t % 2 == 1 { group + 8 } else { group };
        let mut sums = [0.0f32; 4];
        let mut step = 0usize;
        while step < STEPS {
            let next = step + $stages - 1;
            if next < STEPS {
                ask_w!(next);
                ask_x!(next);
                unsafe { cp_async_wait_group($stages - 1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            if $thread < 32 {
                let stage = step % $stages;
                let mut k = 0usize;
                while k < $step {
                    let from = (stage * $most + row) * WIDE + ((k * 2 + $thread / 16) ^ (row % 8));
                    let of_w = (stage * 8 + group) * WIDE;
                    unsafe {
                        let mut a = ldmatrix_x4(&raw const $X[from * 4]);
                        if $most == 8 {
                            (a[1], a[3]) = (0, 0);
                        }
                        let b = [
                            $W[(of_w + (k * 2 ^ group)) * 4 + t],
                            $W[(of_w + ((k * 2 + 1) ^ group)) * 4 + t],
                        ];
                        let scale_x = $X_SCALE[(stage * $most + of_scale) * $step + k] as u32;
                        sums = mma_codes(sums, a, b, scale_x, $W_SCALE[stage * $step + k] as u32);
                    }
                    k += 1;
                }
            }
            thread::sync_threads();
            step += 1;
        }
        sums
    }};
}
twins!(bound_and_gate!(bound_and_gate_16 | bound_and_gate_16_early, 16 rows, 8 x 16, 3 stages [0 1], [0 1 2 3 4 5]));
twins!(bound_and_gate!(bound_and_gate_8 | bound_and_gate_8_early, 8 rows, 16 x 16, 2 stages [0], [0 1 2]));

/// `p20d_cert_router_rescore_topk6_csr_kernel` (:1529): the scores of up to `$most` rows for the chosen experts, up to
/// 8 of them to a block of the 48. `$chunk` numbers are in shared memory at a time, in two stages. The last block to
/// finish picks the experts among those that a row keeps, and lists the pairs.
macro_rules! rescore {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $most:literal rows, $chunk:literal numbers,
        $warps:literal warps, $spread:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            // No grid in the contract: the number of experts to score is on the GPU. 48 blocks are always enough.
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                m <= $most, x.len() == 640 * m, gate.len() == 245760, kept.len() == 12 * m, chosen.len() == 384,
                choices.len() == 1, scores.len() == 384 * m, ids.len() == 6 * m, weights.len() == 6 * m,
                active.len() == 384, starts.len() == 385,
            ))]
            pub fn $name(
                x: &[u128], gate: &[u128], bias: &[f32], bias_bf16: &[u16], kept: &[u32], chosen: &[u32],
                choices: &[u32],
                mut scores: DisjointSlice<f32>, mut ids: DisjointSlice<u32>, mut weights: DisjointSlice<f32>,
                mut active: DisjointSlice<u32>, mut starts: DisjointSlice<u32>, mut rows: DisjointSlice<u32>,
                mut listed: DisjointSlice<f32>, mut places: DisjointSlice<u32>, mut slots: DisjointSlice<u8>,
                mut actives: DisjointSlice<u32>, work: &[DeviceAtomicU32], arrived: &[DeviceAtomicU32], m: u32,
                bad: &[SystemAtomicU32],
            ) {
                // Lengths in 16 bytes: a chunk, and its room, which has 16 bytes more so that rows don't share a bank.
                const WIDE: usize = $chunk / 8;
                const ROOM: usize = WIDE + 1;
                const STEPS: usize = HIDDEN / $chunk;
                static mut X: SharedArray<u32, { 2 * $most * ($chunk / 8 + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 8 * ($chunk / 8 + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut EXPERT: SharedArray<u32, 8> = SharedArray::UNINIT;
                static mut CHOICES: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut COUNT: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
                static mut OF: SharedArray<u16, { $most * PICKS }> = SharedArray::UNINIT;
                static mut WEIGHT: SharedArray<f32, { $most * PICKS }> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
                let (warp, lane) = (thread / 32, thread % 32);
                let m = m as usize;
                let (first, last) = (evict_first(), evict_last());
                wait_for_kernel(EARLY);
                if thread == 0 {
                    unsafe { CHOICES[0] = word_cg(&choices[0]) };
                }
                thread::sync_threads();
                let all = unsafe { CHOICES[0] } as usize;
                let share = if all == 0 {
                    1
                } else if all <= 8 {
                    all
                } else {
                    all.div_ceil(48).max(all.div_ceil($spread).min(8))
                };
                let blocks = if all > 0 { all.div_ceil(share) } else { 1 };
                if block >= blocks {
                    return;
                }
                let from = block * share;
                let mine = if from < all { share.min(all - from) } else { 0 };
                if mine > 0 {
                    let (group, pair) = (lane / 4, lane % 4);
                    let row = warp * 16 + group;
                    if thread < mine {
                        unsafe { EXPERT[thread] = word_cg(&chosen[from + thread]) };
                    }
                    thread::sync_threads();
                    macro_rules! ask {
                        ($at_step:expr) => {
                            let stage = $at_step % 2;
                            let mut at = thread;
                            while at < m * WIDE {
                                let (row, column) = (at / WIDE, at % WIDE);
                                let from = &x[row * (HIDDEN / 8) + $at_step * WIDE + column];
                                unsafe { copy_16(&raw mut X[((stage * $most + row) * ROOM + column) * 4], from, last) };
                                at += 256;
                            }
                            let mut at = thread;
                            while at < mine * WIDE {
                                let (row, column) = (at / WIDE, at % WIDE);
                                let its = unsafe { EXPERT[row] } as usize;
                                let from = &gate[its * (HIDDEN / 8) + $at_step * WIDE + column];
                                unsafe { copy_16(&raw mut W[((stage * 8 + row) * ROOM + column) * 4], from, first) };
                                at += 256;
                            }
                            unsafe { cp_async_commit_group() };
                        };
                    }
                    let mut sums = [0.0f32; 4];
                    ask!(0);
                    let mut step = 0usize;
                    while step < STEPS {
                        if step + 1 < STEPS {
                            ask!(step + 1);
                            unsafe { cp_async_wait_group(1) };
                        } else {
                            unsafe { cp_async_wait_all() };
                        }
                        thread::sync_threads();
                        if warp < $warps {
                            let stage = step % 2;
                            let mut k = 0usize;
                            while k < WIDE {
                                let at = k * 4 + pair;
                                let of_x = |row: usize, at: usize| {
                                    if row < m { unsafe { X[(stage * $most + row) * ROOM * 4 + at] } } else { 0 }
                                };
                                let of_w = |at: usize| {
                                    if group < mine { unsafe { W[(stage * 8 + group) * ROOM * 4 + at] } } else { 0 }
                                };
                                let mut a = [of_x(row, at), 0, of_x(row, at + 4), 0];
                                if $most > 8 {
                                    a[1] = of_x(row + 8, at);
                                    a[3] = of_x(row + 8, at + 4);
                                }
                                sums = unsafe { mma_m16n8k16_f32_bf16(sums, a, [of_w(at), of_w(at + 4)]) };
                                k += 2;
                            }
                        }
                        if step + 1 < STEPS {
                            thread::sync_threads();
                        }
                        step += 1;
                    }
                    if warp < $warps {
                        each!(K in [0 1] {
                            if pair * 2 + K < mine {
                                let its = unsafe { EXPERT[pair * 2 + K] } as usize;
                                if row < m {
                                    put!(scores, row * EXPERTS + its, score_of(sums[K]));
                                }
                                if $most > 8 && row + 8 < m {
                                    put!(scores, (row + 8) * EXPERTS + its, score_of(sums[2 + K]));
                                }
                            }
                        });
                    }
                    if blocks > 1 {
                        fence::threadfence();
                    }
                }
                thread::sync_threads();
                if thread == 0 {
                    let last = blocks == 1 || last_to_arrive(&arrived[1], blocks as u32);
                    if last && work.len() > 0 {
                        work[0].store(0, Relaxed);
                        work[1].store(0, Relaxed);
                    }
                    unsafe { LAST[0] = last as u32 };
                }
                thread::sync_threads();
                if unsafe { LAST[0] } == 0 {
                    return;
                }

                unsafe { &COUNT[thread] }.store(0, Relaxed);
                if thread < EXPERTS - 256 {
                    unsafe { &COUNT[thread + 256] }.store(0, Relaxed);
                }
                // Up to 32 chosen experts have a lane each. Else a lane looks after 12 experts.
                let few = all > 0 && all <= 32;
                static mut CHOSEN: SharedArray<u32, 32> = SharedArray::UNINIT;
                static mut BIAS: SharedArray<f32, 32> = SharedArray::UNINIT;
                if few && thread < 32 {
                    let its = if thread < all { word_cg(&chosen[thread]) } else { !0 };
                    unsafe {
                        CHOSEN[thread] = its;
                        BIAS[thread] = if thread < all { either(bias, bias_bf16, its as usize) } else { 0.0 };
                    }
                }
                thread::sync_threads();
                let mut biases = [0.0f32; 12];
                if !few {
                    each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                        biases[T] = either(bias, bias_bf16, T * 32 + lane);
                    });
                }
                let mut row = warp;
                while row < m {
                    let mut score = |expert: usize| {
                        assert!(row * EXPERTS + expert < scores.len());
                        load_past_l1(unsafe { scores.get_unchecked_mut(row * EXPERTS + expert) })
                    };
                    let (its_ids, its_scores) = if few {
                        let expert = unsafe { CHOSEN[lane] };
                        let (mut its, mut sum, mut id) = (0.0f32, -1e30f32, 1u32 << 29);
                        if expert < EXPERTS as u32 {
                            let bits = word_cg(&kept[row * WORDS + expert as usize / 32]);
                            if bits >> (expert % 32) & 1 != 0 {
                                its = score(expert as usize);
                                (sum, id) = (its + unsafe { BIAS[lane] }, expert);
                            }
                        }
                        best_six_listed(its, sum, id)
                    } else {
                        let mut all = [0.0f32; 12];
                        let mut sums = [f32::NEG_INFINITY; 12];
                        each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                            if word_cg(&kept[row * WORDS + T]) >> lane & 1 != 0 {
                                all[T] = score(T * 32 + lane);
                                sums[T] = all[T] + biases[T];
                            }
                        });
                        best_six(all, sums, lane)
                    };
                    if lane == 0 {
                        let (its_ids, its_weights) = weigh_six(its_ids, its_scores, row, bad);
                        each!(K in [0 1 2 3 4 5] {
                            let at = row * PICKS + K;
                            put!(ids, at, its_ids[K]);
                            put!(weights, at, its_weights[K]);
                            unsafe {
                                OF[at] = its_ids[K] as u16;
                                WEIGHT[at] = its_weights[K];
                                COUNT[its_ids[K] as usize].fetch_add(1, Relaxed);
                            }
                        });
                    }
                    row += 8;
                }
                thread::sync_threads();
                if $most == 1 {
                    // The six experts of a single row are in order already.
                    if thread < PICKS {
                        put!(active, thread, OF[thread] as u32);
                        put!(starts, thread, thread as u32);
                        put!(rows, thread, 0);
                        put!(listed, thread, WEIGHT[thread]);
                        put!(places, thread, thread as u32);
                        put!(slots, thread, thread as u8);
                    }
                    if thread == 0 {
                        put!(starts, PICKS, PICKS as u32);
                        put!(actives, 0, PICKS as u32);
                    }
                    let mut at = PICKS + thread;
                    while at < EXPERTS {
                        put!(active, at, 0);
                        put!(starts, at + 1, PICKS as u32);
                        at += 256;
                    }
                } else {
                    list_few!(COUNT, OF, WEIGHT, (m * PICKS), thread, active, starts, rows, listed, places, slots,
                        actives);
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(rescore!(rescore_row | rescore_row_early, 1 rows, 1024 numbers, 1 warps, 6));
twins!(rescore!(rescore_8_rows | rescore_8_rows_early, 8 rows, 512 numbers, 1 warps, 6));
twins!(rescore!(rescore_16_rows | rescore_16_rows_early, 16 rows, 256 numbers, 1 warps, 12));
twins!(rescore!(rescore_32_rows | rescore_32_rows_early, 32 rows, 256 numbers, 2 warps, 12));
