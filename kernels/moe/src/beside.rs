//! What runs beside the experts in a decode step: the shared expert, together with the router's scores, and prefetches
//! into the L2 cache.

use crate::ring::{Control, State};
use crate::tools::*;
use crate::{each, twins};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::{ldmatrix_x2, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, barrier, cuda_module, debug, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, ptx_asm, thread, warp,
};
use ds41_common::{Grid, HIDDEN, inverse, put};

/// The largest scale of 1, for rows that aren't there.
const ONE: u8 = 127;
/// The columns that the shared expert's layers have on a TP4 rank.
const INNER: usize = 576;
/// 8 columns make a block: 48 of the router, then `inner / 8` for each of the two layers.
const ROUTER: usize = EXPERTS / 8;

/// Notes that a block has finished its part of `all`. The last one gets true, and resets the counter.
#[inline(always)]
pub fn last_to_arrive(arrived: &DeviceAtomicU32, all: u32) -> bool {
    if arrived.fetch_add(1, AcqRel) + 1 != all {
        return false;
    }
    arrived.store(0, Relaxed);
    true
}

/// Eight rows times eight columns, with 512 bytes of a row at a time in shared memory. `$mode` is `floats` for bf16,
/// and `codes` for e4m3 with scales. A thread loads 32 bytes of each, and the first warp multiplies. There are two
/// stages, so that one barrier for each step is enough.
macro_rules! tile {
    ($mode:ident, $steps:literal, $x:ident, $w:expr, $first:expr, $scales:tt, $m:ident, $thread:ident,
        $early:ident) => {{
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

/// Makes the codes of 32 columns of the shared expert's gated unit, with a warp for each row. `gate_up` has the gate of
/// `m` rows and then what it gates, and another block wrote it.
#[inline(always)]
pub fn write_gated_inner<const WIDTH: usize>(
    gate_up: &mut DisjointSlice<f32>, codes: &mut DisjointSlice<u8>, scales: &mut DisjointSlice<u8>, m: usize,
    group: usize, thread: usize,
) {
    let lane = thread % 32;
    let mut row = thread / 32;
    while row < m {
        let at = row * WIDTH + group * 32 + lane;
        assert!(m * WIDTH + at < gate_up.len());
        let gate = load_past_l1(unsafe { gate_up.get_unchecked_mut(at) });
        let up = load_past_l1(unsafe { gate_up.get_unchecked_mut(m * WIDTH + at) });
        let value = gated_unit(gate, up);
        let scale = scale_for(most_of_warp(value.abs()));
        put!(codes, at, code(value * inverse(scale)) as u8);
        if lane == 0 {
            put!(scales, at / 32, scale as u8);
        }
        row += 4;
    }
}

/// Same as `write_gated_inner`, for the TP4 shared-expert width (`INNER = 576`).
#[inline(always)]
pub fn write_gated(
    gate_up: &mut DisjointSlice<f32>, codes: &mut DisjointSlice<u8>, scales: &mut DisjointSlice<u8>, m: usize,
    group: usize, thread: usize,
) {
    write_gated_inner::<INNER>(gate_up, codes, scales, m, group, thread);
}

/// `router_shared_ldg256` (ds41_decode_moe_opt.cuh:2313): the router's scores for up to eight rows, and the first
/// two layers of the shared expert, whose product under the gate becomes e4m3 codes with a scale for 32 of them.
/// `gate_up` has the two layers' results, one after another. Who completes 32 columns of both makes the codes.
macro_rules! score_and_gate {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, inner $inner:literal, blocks $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), w1.len() == 64 * s1.len(), w3.len() == 64 * s3.len(),
                codes.len() == 32 * scales.len(), grid.x == $blocks,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w1: &[u128], s1: &[u8], w3: &[u128], s3: &[u8],
                mut gate_up: DisjointSlice<f32>,
                arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>,
                plain: &[u128],
                gate: &[u128], mut scores: DisjointSlice<f32>, m: u32,
            ) {
                static mut STAGE: SharedArray<u32, 4096, 16> = SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u8, 256> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u8, 32> = SharedArray::UNINIT;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                const WIDTH: usize = $inner;
                const LAYER: usize = WIDTH / 8;
                let _ = launch;
                let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
                let m = m as usize;
                let (row, pair) = (thread / 4, thread % 4 * 2);
                if block < ROUTER {
                    let column = block * 8;
                    let (a, b) = tile!(floats, 20, plain, gate, column * (HIDDEN / 8), (), m, thread, EARLY);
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
                        tile!(codes, 10, x, w, column * (HIDDEN / 16), (x_scale, s, group * (HIDDEN / 32)), m, thread,
                            EARLY);
                    if row < m {
                        let to = (if up { m } else { 0 } + row) * WIDTH + column + pair;
                        put!(gate_up, to, a);
                        put!(gate_up, to + 1, b);
                    }
                    thread::sync_threads();
                    if thread == 0 {
                        unsafe { LAST[0] = last_to_arrive(&arrived[group], 8) as u32 };
                    }
                    thread::sync_threads();
                    if unsafe { LAST[0] } != 0 {
                        write_gated_inner::<WIDTH>(&mut gate_up, &mut codes, &mut scales, m, group, thread);
                    }
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(score_and_gate!(score_and_gate | score_and_gate_early, inner 576, blocks 192));
twins!(score_and_gate!(score_and_gate_1152 | score_and_gate_1152_early, inner 1152, blocks 336));
const _: () = assert!(ROUTER + 2 * (576 / 8) == 192 && ROUTER + 2 * (1152 / 8) == 336);

#[cuda_module]
pub mod beside {
    use super::*;

    /// `p20b_attn_window_l2pf_kernel` (ds41_router_l2_prefetch_cuda.cuh:67): asks for two arrays to come into the L2
    /// cache, where they stay longer unless `normal`. `bulk` asks for 128 KiB at a time. Else it is a line, and a
    /// thread waits `pause` ns before the next.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    // Any grid: the blocks go round until all is asked for.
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
                    ptx_asm!("cp.async.bulk.prefetch.L2.global [%0], %1;", in("l") from, in("r") some,
                        clobber("memory"));
                } else {
                    ptx_asm!("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;", in("l") from,
                        in("r") some,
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

/// A word whose low 18 bits say which scales are one above the least, which is in the 8 bits above. With the highest
/// bit the other 31 are where the scales are, as `packed::Packed` reads them.
const PLACE: u32 = 1 << 31;

/// Where the prefetch of the weights for a wait stopped. The ring's `Cursor`, `PostCursor`
/// (include/ds41_l2pf_post.cuh:27).
#[repr(C, align(64))]
pub struct Cursor {
    turns: [u32; 7],
    unused: u32,
    arrival: u64,
}

/// The bytes that a warp asks for in a turn.
const PIECE: usize = 4096;

/// The turns that seven warps take for a span, with 4096 bytes for each warp. `pf_span_iters`
/// (include/ds41_l2pf_windows.hpp:243).
#[inline(always)]
fn turns_for(span: &[u8]) -> u32 {
    (span.len().div_ceil(128) as u64).div_ceil(224) as u32
}

/// The time in nanoseconds, as the warp's first lane sees it.
#[inline(always)]
fn time_of_warp() -> u64 {
    let now = debug::globaltimer();
    let (low, high) = (warp::shuffle(now as u32, 0), warp::shuffle((now >> 32) as u32, 0));
    low as u64 | (high as u64) << 32
}

#[cuda_module]
pub mod tables {
    use super::*;

    /// `build_w2_table` (include/ds41_decode_moe_lpt.cuh:3880): a word for each row of the last layers, which has the
    /// row's 18 scales if they are packed with a bit for each, and else says where they are. `rows` gets the address of
    /// each expert's words, or 0 for an expert without weights. A block has 256 rows of one expert.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == 384, words.len() == 384 * 5120, scales.len() == 384, offsets.len() == 384, 20 <= grid.x,
        384 <= grid.y,
    ))]
    pub fn table_of_scales(
        mut rows: DisjointSlice<u64, Grid>, mut words: DisjointSlice<u32, Grid>, scales: &[&[u8]], offsets: &[&[u32]],
    ) {
        let _ = launch;
        let expert = thread::blockIdx_y() as usize;
        let row = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        let of = offsets[expert];
        if row == 0 {
            let there = words.as_mut_ptr() as u64 + (expert * HIDDEN * 4) as u64;
            put!(rows, expert, if of.len() > 0 { there } else { 0 });
        }
        if of.len() == 0 || row >= HIDDEN {
            return;
        }
        let (bytes, at) = (scales[expert], of[row]);
        let mut word = 0;
        if bytes.len() > 0 && at < PLACE {
            word = PLACE | at;
            let at = at as usize;
            if bytes[at] == 1 {
                let least = bytes[at + 1] as u32;
                let more = bytes[at + 2] as u32 | (bytes[at + 3] as u32) << 8 | (bytes[at + 4] as u32 & 3) << 16;
                if least != 255 || more == 0 {
                    word = least << 18 | more;
                }
            }
        }
        put!(words, expert * HIDDEN + row, word);
    }

    /// `rt_lpt_poison_direct_mr_kernel` (include/ds41_decode_moe_lpt.cuh:3047): stops the ring after a launch failed
    /// halfway, unless it has stopped already. No later collective may go on from there.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1),
        requires = (control.len() <= 1, state.len() <= 1))]
    pub fn stop_ring(control: &[Control], state: &[State]) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        if state.len() > 0 {
            state[0].failed.set(1);
        }
        fence::threadfence_system();
        if control.len() > 0 {
            let _ = control[0].fault.compare_exchange(0, 2, Relaxed, Relaxed);
        }
    }

    /// `l2pf_post_kernel` (include/ds41_l2pf_post.cuh:62): goes on with the prefetch of two spans of weights where the
    /// wait for a collective stopped, for `budget` nanoseconds after the data came. A warp asks for 4096 bytes in a
    /// turn, and a turn takes `pace` nanoseconds.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (224, 1, 1), requires = (cursor.len() == 1))]
    pub fn go_on_fetching(first: &[u8], second: &[u8], cursor: &[Cursor], budget: u32, pace: u32) {
        let _ = launch;
        let (warp, lane) = (thread::threadIdx_x() as usize / 32, warp::lane_id());
        let until = cursor[0].arrival + budget as u64;
        let begin = cursor[0].turns[warp];
        let split = turns_for(first);
        let end = split + turns_for(second);
        let start = time_of_warp();
        let mut turn = begin;
        while turn < end {
            let mut now = time_of_warp();
            while now < start + (turn - begin) as u64 * pace as u64 {
                unsafe { barrier::nanosleep(32) };
                now = time_of_warp();
            }
            if now >= until {
                break;
            }
            if lane == 0 {
                let (span, before) = if turn < split { (first, 0) } else { (second, split) };
                let at = ((turn - before) as usize * 7 + warp) * PIECE;
                if at < span.len() {
                    let bytes = (span.len() - at).min(PIECE) as u32 / 16 * 16;
                    if bytes > 0 {
                        // SAFETY: the bytes are within the span, whose address is a multiple of 16.
                        unsafe {
                            ptx_asm!("cp.async.bulk.prefetch.L2.global [%0], %1;",
                                in("l") &span[at] as *const u8 as u64,
                                in("r") bytes, clobber("memory"));
                        }
                    }
                }
            }
            turn += 1;
        }
    }
}
