//! What runs beside the experts in a decode step: the shared expert, together with the router's scores, and prefetches
//! into the L2 cache.

use crate::each;
use crate::tools::*;
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::{ldmatrix_x2, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, barrier, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::{HIDDEN, inverse, put};

/// The largest scale of 1, for rows that aren't there.
const ONE: u8 = 127;
/// The columns that the shared expert's layers have on a rank.
const INNER: usize = 576;
/// 8 columns make a block: 48 of the router, then 72 for each of the two layers.
const ROUTER: usize = EXPERTS / 8;
const LAYER: usize = INNER / 8;

/// A gate's and the other layer's result as bf16, through the gated unit, as bf16 again.
#[inline(always)]
pub fn gated_unit(gate: f32, up: f32) -> f32 {
    let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
    let gate = round(gate).min(10.0);
    let up = round(up).min(10.0).max(-10.0);
    round(gate / (1.0 + (-gate).exp()) * up)
}

/// The most of the lanes' values.
#[inline(always)]
pub fn most_of_warp(value: f32) -> f32 {
    let mut most = value;
    each!(FAR in [16 8 4 2 1] {
        most = most.max(warp::shuffle_xor_f32_sync(u32::MAX, most, FAR as u32));
    });
    most
}

/// Notes that a block has finished its part of `all`. The last one gets true, and resets the counter.
#[inline(always)]
pub fn last_to_arrive(arrived: &DeviceAtomicU32, all: u32) -> bool {
    if arrived.fetch_add(1, AcqRel) + 1 != all {
        return false;
    }
    arrived.store(0, Relaxed);
    true
}

/// Eight rows times eight columns, with 512 bytes of a row at a time in shared memory. `$mode` is `floats` for bf16, and
/// `codes` for e4m3 with scales. A thread loads 32 bytes of each, and the first warp multiplies. There are two stages, so
/// that one barrier for each step is enough.
macro_rules! tile {
    ($mode:ident, $steps:literal, $x:ident, $w:expr, $first:expr, $scales:tt, $m:ident, $thread:ident, $early:ident) => {{
        const WIDE: usize = $steps * 32;
        const X: usize = 8 * 32 * 4;
        let (row, column) = ($thread / 16, $thread % 16);
        let turned = column * 2 ^ row;
        let mut sums = [0.0f32; 4];
        let from = row * WIDE + column * 2;
        let mut w = [words($w[$first + from]), words($w[$first + from + 1])];
        wait_for_kernel($early);
        let mut step = 0usize;
        while step < $steps {
            let stage = step % 2 * 2 * X;
            let x = if row < $m {
                [words($x[step * 32 + from]), words($x[step * 32 + from + 1])]
            } else {
                [[0; 4]; 2]
            };
            tile!(@scales $mode $scales, step, row, column, $m);
            each!(K in [0 1] {
                let to = stage + (row * 32 + (turned ^ K)) * 4;
                unsafe { *(&raw mut STAGE[to + X] as *mut u128) = whole(w[K]) };
            });
            if step + 1 < $steps {
                w = [words($w[$first + (step + 1) * 32 + from]), words($w[$first + (step + 1) * 32 + from + 1])];
            }
            each!(K in [0 1] {
                let to = stage + (row * 32 + (turned ^ K)) * 4;
                unsafe { *(&raw mut STAGE[to] as *mut u128) = whole(x[K]) };
            });
            thread::sync_threads();
            if $thread < 32 {
                each!(J in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                    let row = $thread % 8;
                    let at = stage + (row * 32 + ((2 * J + $thread / 8 % 2) ^ row)) * 4;
                    unsafe {
                        let [a, b] = ldmatrix_x2(&raw const STAGE[at]);
                        let w = ldmatrix_x2(&raw const STAGE[at + X]);
                        sums = tile!(@multiply $mode, sums, [a, 0, b, 0], w, step % 2, $thread / 4, J);
                    }
                });
            }
            step += 1;
        }
        (sums[0], sums[1])
    }};
    (@scales floats $scales:tt, $step:ident, $row:ident, $column:ident, $m:ident) => {};
    (@scales codes ($x_scale:ident, $w_scale:expr, $of_w:expr), $step:ident, $row:ident, $column:ident, $m:ident) => {
        let stage = $step % 2;
        let its = if $row < $m { $x_scale[$row * (HIDDEN / 32) + $step * 16 + $column] } else { ONE };
        unsafe { X_SCALE[stage * 128 + $row * 16 + $column] = its };
        if $row == 0 {
            unsafe { W_SCALE[stage * 16 + $column] = $w_scale[$of_w + $step * 16 + $column] };
        }
    };
    (@multiply floats, $sums:expr, $x:expr, $w:expr, $stage:expr, $row:expr, $j:ident) => {
        mma_m16n8k16_f32_bf16($sums, $x, $w)
    };
    (@multiply codes, $sums:expr, $x:expr, $w:expr, $stage:expr, $row:expr, $j:ident) => {
        mma_codes(
            $sums, $x, $w, X_SCALE[$stage * 128 + $row * 16 + $j] as u32, W_SCALE[$stage * 16 + $j] as u32,
        )
    };
}

/// 16 bytes of four words.
#[inline(always)]
fn whole(it: [u32; 4]) -> u128 {
    it[0] as u128 | (it[1] as u128) << 32 | (it[2] as u128) << 64 | (it[3] as u128) << 96
}

#[cuda_module]
mod beside {
    use super::*;

    /// `router_shared_ldg256` (ds41_decode_moe_opt.cuh:2313): the router's scores for up to eight rows, and the first two
    /// layers of the shared expert, whose product under the gate becomes e4m3 codes with a scale for 32 of them. `gate_up`
    /// has the two layers' results, one after another. Who completes 32 columns of both makes the codes.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 2 * x_scale.len(), w1.len() == 64 * s1.len(), w3.len() == 64 * s3.len(), codes.len() == 32 * scales.len(),
    ))]
    pub fn score_and_gate(
        x: &[u128], x_scale: &[u8], w1: &[u128], s1: &[u8], w3: &[u128], s3: &[u8], mut gate_up: DisjointSlice<f32>,
        arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, plain: &[u128],
        gate: &[u128], mut scores: DisjointSlice<f32>, m: u32, early: bool,
    ) {
        static mut STAGE: SharedArray<u32, 4096, 16> = SharedArray::UNINIT;
        static mut X_SCALE: SharedArray<u8, 256> = SharedArray::UNINIT;
        static mut W_SCALE: SharedArray<u8, 32> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let m = m as usize;
        let (row, pair) = (thread / 4, thread % 4 * 2);
        if block < ROUTER {
            let column = block * 8;
            let (a, b) = tile!(floats, 20, plain, gate, column * (HIDDEN / 8), (), m, thread, early);
            if row < m {
                let score = |sum: f32| (if sum > 20.0 { sum } else { sum.exp().ln_1p() }).sqrt();
                put!(scores, row * EXPERTS + column + pair, score(a));
                put!(scores, row * EXPERTS + column + pair + 1, score(b));
            }
        } else {
            let up = block >= ROUTER + LAYER;
            let column = (block - ROUTER - if up { LAYER } else { 0 }) * 8;
            let group = column / 32;
            let (w, s) = if up { (w3, s3) } else { (w1, s1) };
            let (a, b) =
                tile!(codes, 10, x, w, column * (HIDDEN / 16), (x_scale, s, group * (HIDDEN / 32)), m, thread, early);
            if row < m {
                let to = (if up { m } else { 0 } + row) * INNER + column + pair;
                put!(gate_up, to, a);
                put!(gate_up, to + 1, b);
            }
            thread::sync_threads();
            if thread == 0 {
                unsafe { LAST[0] = last_to_arrive(&arrived[group], 8) as u32 };
            }
            thread::sync_threads();
            if unsafe { LAST[0] } != 0 {
                let lane = thread % 32;
                let mut row = thread / 32;
                while row < m {
                    let at = row * INNER + group * 32 + lane;
                    assert!(m * INNER + at < gate_up.len());
                    let gate = load_past_l1(unsafe { gate_up.get_unchecked_mut(at) });
                    let up = load_past_l1(unsafe { gate_up.get_unchecked_mut(m * INNER + at) });
                    let value = gated_unit(gate, up);
                    let scale = scale_for(most_of_warp(value.abs()));
                    put!(codes, at, code(value * inverse(scale)) as u8);
                    if lane == 0 {
                        put!(scales, at / 32, scale as u8);
                    }
                    row += 4;
                }
            }
        }
        start_next_kernel(early);
    }

    /// `p20b_attn_window_l2pf_kernel` (ds41_router_l2_prefetch_cuda.cuh:67): asks for two arrays to come into the L2 cache,
    /// where they stay longer unless `normal`. `bulk` asks for 128 KiB at a time. Else it is a line, and a thread waits
    /// `pause` ns before the next.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1))]
    pub fn prefetch_two(a: &[u8], b: &[u8], pause: u32, bulk_a: bool, bulk_b: bool, normal: bool) {
        let _ = launch;
        prefetch(a, bulk_a, pause, normal);
        prefetch(b, bulk_b, pause, normal);
    }
}

/// The most that one bulk prefetch asks for.
const CHUNK: usize = 128 * 1024;

/// This thread's part of the prefetches of an array.
#[inline(always)]
fn prefetch(it: &[u8], bulk: bool, pause: u32, normal: bool) {
    let (block, blocks) = (thread::blockIdx_x() as usize, thread::gridDim_x() as usize);
    let thread = thread::threadIdx_x() as usize;
    let start = it.as_ptr() as usize;
    if it.len() == 0 {
        return;
    }
    if bulk {
        // Whole units of 16 bytes at addresses that are multiples of 16.
        let skip = start.wrapping_neg() % 16;
        if it.len() <= skip {
            return;
        }
        let bytes = (it.len() - skip) / 16 * 16;
        let mut at = (thread * blocks + block) * CHUNK;
        while at < bytes {
            let some = (bytes - at).min(CHUNK) as u32;
            let from = &it[skip + at] as *const u8 as u64;
            // SAFETY: the bytes are within the slice, and their address and number are multiples of 16.
            unsafe {
                if normal {
                    ptx_asm!("cp.async.bulk.prefetch.L2.global [%0], %1;", in("l") from, in("r") some, clobber("memory"));
                } else {
                    ptx_asm!("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;", in("l") from, in("r") some,
                        in("l") evict_last(), clobber("memory"));
                }
            }
            at += blocks * 128 * CHUNK;
        }
        return;
    }
    let mut at = (block * 128 + thread) * 128;
    let step = blocks * 128 * 128;
    // As many lines as cover the length, wherever the array begins.
    while at < it.len() {
        let line = &it[at] as *const u8 as u64;
        // SAFETY: the address is within the slice.
        unsafe {
            if normal {
                ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") line, clobber("memory"));
            } else {
                ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") line, clobber("memory"));
            }
        }
        at += step;
        if pause > 0 && at < it.len() {
            unsafe { barrier::nanosleep(pause) };
        }
    }
}
