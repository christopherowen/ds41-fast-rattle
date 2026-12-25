//! The first two layers of the shared expert in a decode step, alone or together with the router's scores.
//!
//! The rows of the last hidden state times the weights of each layer, eight columns in a block, give a gate and what it
//! lets through. A counter for 32 columns finds the block that finishes them. It multiplies the two and writes e4m3
//! codes. Other blocks multiply the rows by the weights of the router, eight or four experts in each.
//!
//! The paths and lines are those of ds41-fast's include/ds41_decode_fused.cuh.

use crate::dense::*;
use ds41_ring::span::Sink;
use crate::tools::{
    add_down, evict_first, four_codes, inverse_pair, kernels, largest_of_warp, load_16, load_cg, place, scale_for,
    start_next_kernel, two, wait_if_early, words,
};
use crate::wire::last_of;
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::DeviceAtomicU32;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread,
};
use ds41_common::{Grid, put};

/// The experts that the router has scores for.
const EXPERTS: usize = 384;

/// The blocks of `shared_and_router` that multiply by the weights of the router.
const ROUTERS: usize = EXPERTS / 8;

/// What the router makes of a sum: the root of its softplus.
#[inline(always)]
fn score_of(sum: f32) -> f32 {
    (if sum > 20.0 { sum } else { sum.exp().ln_1p() }).sqrt()
}

/// A gate's and the other layer's result, through the gated unit, in bf16.
#[inline(always)]
fn gated(gate: f32, up: f32) -> u16 {
    let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
    let (gate, up) = (round(gate).min(10.0), round(up).min(10.0).max(-10.0));
    convert::f32_to_bf16_rne(gate / (1.0 + (-gate).exp()) * up)
}

/// The eight columns of the shared expert that a block has.
#[derive(Clone, Copy)]
struct Part {
    /// 0 for the gate, and 1 for the other layer.
    layer: usize,
    column: usize,
    /// The columns of a layer.
    inner: usize,
    rows: usize,
}

/// Writes a tile's sums to `sums`, which has the rows of the first layer and then those of the second. The last of the
/// eight blocks for 32 columns then takes both through the gated unit, and writes codes with a scale. Says if this
/// block was the last one.
///
/// # Safety
/// All threads of the block call it together, and `last` is in shared memory.
#[inline(always)]
unsafe fn gate(
    it: Part, tile: Option<[f32; 4]>, sums: &mut DisjointSlice<f32>, arrived: &[DeviceAtomicU32], codes: Sink<u8>,
    shifts: Sink<u8>, thread: usize, warps: usize, last: *mut u32,
) -> bool {
    let (warp, lane) = (thread / 32, thread % 32);
    if let Some(tile) = tile {
        let row = warp * 16 + lane / 4;
        let at = (it.layer * it.rows + row) * it.inner + it.column + lane % 4 * 2;
        if row < it.rows {
            *place!(sums, at) = tile[0];
            *place!(sums, at + 1) = tile[1];
        }
        if row + 8 < it.rows {
            *place!(sums, at + 8 * it.inner) = tile[2];
            *place!(sums, at + 8 * it.inner + 1) = tile[3];
        }
    }
    fence::threadfence();
    thread::sync_threads();
    if thread == 0 {
        unsafe { *last = last_of(&arrived[it.column / 32], 8) as u32 };
    }
    thread::sync_threads();
    if unsafe { *last } == 0 {
        return false;
    }
    let mut row = warp;
    while row < it.rows {
        let at = row * it.inner + it.column / 32 * 32 + lane;
        let (gate, up) = unsafe { (load_cg(place!(sums, at)), load_cg(place!(sums, at + it.rows * it.inner))) };
        let value = gated(gate, up);
        let scale = scale_for(largest_of_warp(convert::bf16_to_f32(value)));
        codes.put(at, four_codes(value as u32, 0, inverse_pair(scale)) as u8);
        if lane == 0 {
            shifts.put(at / 32, scale as u8);
        }
        row += warps;
    }
    true
}

/// What a block of the shared expert does. `$stop` runs if it wasn't the last for its 32 columns.
macro_rules! shared_part {
    (
        $tall:tt, $step:tt in $stages:tt, $rows:tt, $multiply:ident, $block:expr, $room:ident, $last:ident, $m:ident,
        $inner:ident, $k:ident, $thread:ident, $x:ident, $x_scale:ident, $gate:ident, $gate_scale:ident, $up:ident,
        $up_scale:ident, $sums:ident, $arrived:ident, $codes:ident, $shifts:ident
    ) => {{
        let block: usize = $block;
        let (m, k, inner) = ($m as usize, $k as usize, $inner as usize);
        let layer = (block >= inner / 8) as usize;
        let column = (block - layer * (inner / 8)) * 8;
        let (w, w_scale) = if layer != 0 { ($up, $up_scale) } else { ($gate, $gate_scale) };
        let from = From {
            x: $x, x_scale: $x_scale, first: 0, stride: k, rows: m, w, w_scale, first_w: column * k,
            first_w_scale: column / 32 * k, columns: k, k,
        };
        let sums =
            all_steps!(128, $tall x 1, $step in $stages, $rows, plain 1, $multiply, from, $room, $thread);
        let part = Part { layer, column, inner, rows: m };
        let tile = if $thread / 32 < $tall { Some(sums) } else { None };
        let (codes, shifts) = (Sink::of(&mut $codes), Sink::of(&mut $shifts));
        unsafe { gate(part, tile, &mut $sums, $arrived, codes, shifts, $thread, 4, $last) }
    }};
}

/// `rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, $step, $stages, *, $rows>` (:4826): the shared expert alone.
macro_rules! shared {
    (
        [$($how:tt)*] $early:literal, $name:ident, $bounds:tt, $tall:tt, $step:tt in $stages:tt, $rows:tt,
        $multiply:ident
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_shared_w1w3_swiglu_quant_144cta_p12_kernel` (:4826).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $bounds)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $rows, x.len() == 2 * k * m, x_scale.len() == k * m, sums.len() == 2 * inner * m,
                codes.len() == inner * m, 32 * shifts.len() == inner * m, inner <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], gates: &[u128], gates_scale: &[u8], ups: &[u128], ups_scale: &[u8],
                mut sums: DisjointSlice<f32>, arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8>,
                mut shifts: DisjointSlice<u8>, m: u32, inner: u32, k: u32,
            ) {
                const EARLY: bool = $early;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let block = thread::blockIdx_x() as usize;
                if block >= inner as usize / 8 * 2 {
                    wait_if_early(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let last = &raw mut LAST as *mut u32;
                let room = room!(1, $step in $stages, $rows, plain);
                if shared_part!(
                    $tall, $step in $stages, $rows, $multiply, block, room, last, m, inner, k, thread, x, x_scale,
                    gates, gates_scale, ups, ups_scale, sums, arrived, codes, shifts
                ) {
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
kernels!(shared: shared_8 / shared_8_early, 5, 1, 16 in 2, 8, plain_16);
kernels!(shared: shared_16 / shared_16_early, 4, 1, 16 in 2, 16, plain_16);
kernels!(shared: shared_32, 4, 2, 8 in 2, 32, plain_8);
kernels!(shared: shared_48, 3, 3, 8 in 2, 48, plain_8);

/// `rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<$rows, $step, $stages, *, false>` (:6639): the first 48 blocks
/// have the router's scores, as tiles of bf16, and those after them the shared expert.
macro_rules! shared_and_router {
    (
        [$($how:tt)*] $early:literal, $name:ident, $bounds:tt, $tall:tt, $step:tt in $stages:tt, $rows:tt,
        $multiply:ident, $multiply_floats:ident
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel` (:6639).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $bounds)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $rows, x.len() == 2 * k * m, x_scale.len() == k * m, sums.len() == 2 * inner * m,
                codes.len() == inner * m, 32 * shifts.len() == inner * m, floats.len() == 4 * k * m,
                router.len() == 1536 * k, scores.len() == 384 * m, inner + 192 <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], gates: &[u128], gates_scale: &[u8], ups: &[u128], ups_scale: &[u8],
                mut sums: DisjointSlice<f32>, arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8>,
                mut shifts: DisjointSlice<u8>, inner: u32, floats: &[u128], router: &[u128],
                mut scores: DisjointSlice<f32>, m: u32, k: u32,
            ) {
                const EARLY: bool = $early;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let block = thread::blockIdx_x() as usize;
                let thread = thread::threadIdx_x() as usize;
                if block >= ROUTERS + inner as usize / 8 * 2 {
                    wait_if_early(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let room = room!(1, $step in $stages, $rows, plain);
                if block >= ROUTERS {
                    let last = &raw mut LAST as *mut u32;
                    if shared_part!(
                        $tall, $step in $stages, $rows, $multiply, block - ROUTERS, room, last, m, inner, k, thread, x,
                        x_scale, gates, gates_scale, ups, ups_scale, sums, arrived, codes, shifts
                    ) {
                        start_next_kernel(EARLY);
                    }
                    return;
                }
                let (m, k) = (m as usize, 2 * k as usize);
                let none: &[u8] = &[];
                let from = From {
                    x: floats, x_scale: none, first: 0, stride: k, rows: m, w: router, w_scale: none,
                    first_w: block * 8 * k, first_w_scale: 0, columns: k, k,
                };
                let sums = all_steps!(
                    128, $tall x 1, $step in $stages, $rows, floats 1, $multiply_floats, from, room, thread
                );
                let (row, lane) = (thread / 32 * 16 + thread % 32 / 4, thread % 32);
                if thread / 32 < $tall {
                    let at = row * EXPERTS + block * 8 + lane % 4 * 2;
                    if row < m {
                        *place!(scores, at) = score_of(sums[0]);
                        *place!(scores, at + 1) = score_of(sums[1]);
                    }
                    if row + 8 < m {
                        *place!(scores, at + 8 * EXPERTS) = score_of(sums[2]);
                        *place!(scores, at + 8 * EXPERTS + 1) = score_of(sums[3]);
                    }
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
kernels!(shared_and_router: shared_and_router_8 / shared_and_router_8_early, 4, 1, 16 in 2, 8, plain_16, floats_of_16);
kernels!(shared_and_router: shared_and_router_16 / shared_and_router_16_early, 4, 1, 8 in 3, 16, plain_8, floats_of_8);
kernels!(shared_and_router: shared_and_router_32, 4, 2, 8 in 2, 32, plain_8, floats_of_8);
kernels!(shared_and_router: shared_and_router_48, 3, 3, 8 in 2, 48, plain_8, floats_of_8);

/// Adds the products of eight values in bf16 to a sum.
#[inline(always)]
fn add_eight(sum: f32, x: [u32; 4], w: [u32; 4]) -> f32 {
    let add = |sum: f32, x: u32, w: u32| {
        let ((a, b), (c, d)) = (two!(x, 0), two!(w, 0));
        a.mul_add(c, b.mul_add(d, sum))
    };
    add(add(add(add(sum, x[0], w[0]), x[1], w[1]), x[2], w[2]), x[3], w[3])
}

/// Makes a function that multiplies up to `$most` rows by the weights of one expert, if it is `there`, and writes the
/// scores. The warp loads `$ahead` times 256 columns of the weights before it waits for the kernel before, and stays
/// that far ahead. With `$exact` there are just `$most` rows.
macro_rules! score {
    ($name:ident, $most:literal, $exact:literal, $ahead:literal) => {
        #[device]
        #[inline(always)]
        pub fn $name(
            x: &[u128], w: &[u128], first: usize, there: bool, scores: Sink<f32>, experts: usize,
            expert: usize, lane: usize, m: usize, eights: usize, early: bool,
        ) {
            let policy = evict_first();
            let load = |at: usize| if there && at < eights { load_16(&w[first + at], policy) } else { [0; 4] };
            let mut next = [[0u32; 4]; $ahead];
            #[unroll]
            for i in 0..$ahead {
                next[i] = load(lane + 32 * i);
            }
            wait_if_early(early);
            if !there {
                return;
            }
            let mut sums = [0.0f32; $most];
            let mut at = lane;
            while at < eights {
                let now = next[0];
                #[unroll]
                for i in 1..$ahead {
                    next[i - 1] = next[i];
                }
                next[$ahead - 1] = load(at + 32 * $ahead);
                #[unroll]
                for row in 0..$most {
                    if $exact || row < m {
                        sums[row] = add_eight(sums[row], words(x[row * eights + at]), now);
                    }
                }
                at += 32;
            }
            #[unroll]
            for row in 0..$most {
                if $exact || row < m {
                    let sum = total(sums[row]);
                    if lane == 0 {
                        scores.put(row * experts + expert, score_of(sum));
                    }
                }
            }
        }
    };
}
score!(score_one, 1, true, 2);
score!(score_one_far_ahead, 1, true, 4);
score!(score_six, 6, true, 2);
score!(score_to_six, 6, false, 2);
score!(score_to_eight, 8, false, 2);
score!(score_to_sixteen, 16, false, 2);

/// The sum over a warp's lanes, in lane 0.
#[inline(always)]
fn total(mut sum: f32) -> f32 {
    add_down!(shuffle_down_f32, sum);
    sum
}

/// `rt_router_gemv_p12_kernel<$rows, *, 4, *>` (:2579): the router's scores for the experts of a rank. Each warp has
/// one.
macro_rules! router {
    ([$($how:tt)*] $early:literal, $name:ident, $bounds:tt, $most:tt, $exact:tt, $score:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_router_gemv_p12_kernel` (:2579).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $bounds)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                m <= $most, 8 * x.len() == m * k, scores.len() == m * experts, experts <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], w: &[u128], mut scores: DisjointSlice<f32, Grid>, m: u32, experts: u32, k: u32, first: u32,
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let (lane, warp) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
                let expert = thread::blockIdx_x() as usize * 4 + warp;
                let (experts, eights) = (experts as usize, k as usize / 8);
                let from = (first as usize + expert) * eights;
                assert!(!$exact || m == $most);
                let scores = Sink::of(&mut scores);
                $score(x, w, from, expert < experts, scores, experts, expert, lane, m as usize, eights, EARLY);
                start_next_kernel(EARLY);
            }
        }
    };
}
kernels!(router: router_6 / router_6_early, 8, 6, true, score_six);
kernels!(router: router_8 / router_8_early, 8, 8, false, score_to_eight);
kernels!(router: router_16 / router_16_early, 4, 16, false, score_to_sixteen);

/// `rt_rides_shared_w1w3_plus_router_kernel<$most, *, 8, *>` (:6351): the blocks of the shared expert come first, and
/// those after them have the router's scores for four experts each.
macro_rules! shared_then_router {
    ([$($how:tt)*] $early:literal, $name:ident, $most:tt, $exact:tt, $score:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_rides_shared_w1w3_plus_router_kernel` (:6351).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $most, x.len() == 2 * k * m, x_scale.len() == k * m, sums.len() == 2 * inner * m,
                codes.len() == inner * m, 32 * shifts.len() == inner * m, floats.len() == 4 * k * m,
                router.len() == 1536 * k, scores.len() == 384 * m, inner + 384 <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], gates: &[u128], gates_scale: &[u8], ups: &[u128], ups_scale: &[u8],
                mut sums: DisjointSlice<f32>, arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8>,
                mut shifts: DisjointSlice<u8>, inner: u32, floats: &[u128], router: &[u128],
                mut scores: DisjointSlice<f32>, m: u32, k: u32,
            ) {
                const EARLY: bool = $early;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let block = thread::blockIdx_x() as usize;
                let thread = thread::threadIdx_x() as usize;
                let shared = inner as usize / 8 * 2;
                assert!(!$exact || m == $most);
                if block >= shared {
                    let expert = (block - shared) * 4 + thread / 32;
                    let (m, eights) = (m as usize, 4 * k as usize);
                    let there = expert < EXPERTS;
                    let first = expert * eights;
                    let (scores, lane) = (Sink::of(&mut scores), thread % 32);
                    $score(floats, router, first, there, scores, EXPERTS, expert, lane, m, eights, EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let last = &raw mut LAST as *mut u32;
                let room = room!(1, 16 in 2, 8, plain);
                if shared_part!(
                    1, 16 in 2, 8, plain_16, block, room, last, m, inner, k, thread, x, x_scale, gates, gates_scale,
                    ups, ups_scale, sums, arrived, codes, shifts
                ) {
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
kernels!(shared_then_router: shared_then_router_1 / shared_then_router_1_early, 1, true, score_one);
kernels!(shared_then_router: shared_then_router_6 / shared_then_router_6_early, 6, true, score_six);
kernels!(shared_then_router: shared_then_router_to_6 / shared_then_router_to_6_early, 6, false, score_to_six);

/// Adds the products of 1024 columns, whose weights are in shared memory, to the sums of `$most` rows.
macro_rules! add_step {
    ($name:ident, $most:literal, $exact:literal) => {
        /// `from` is the first of the 128 words of 16 bytes in a row of `x`.
        ///
        /// # Safety
        /// The weights are in shared memory, and nobody writes to them.
        #[device]
        #[inline(always)]
        unsafe fn $name(
            mut sums: [f32; $most], x: &[u128], w: *const u128, from: usize, lane: usize, m: usize, eights: usize,
        ) -> [f32; $most] {
            #[unroll]
            for i in 0..4usize {
                let at = i * 32 + lane;
                let w = words(unsafe { *w.add(at) });
                #[unroll]
                for row in 0..$most {
                    if $exact || row < m {
                        sums[row] = add_eight(sums[row], words(x[row * eights + from + at]), w);
                    }
                }
            }
            sums
        }
    };
}
add_step!(add_step_six, 6, true);
add_step!(add_step_to_eight, 8, false);
add_step!(add_step_to_sixteen, 16, false);

/// `rt_idx_weights_proj_cpasync_p12_kernel<$most, $exact, *>` (:5009): `m` rows times a matrix whose rows a block each
/// has, times a factor. Four warps load 1024 columns at a time, and the first one adds up.
macro_rules! project_floats {
    ([$($how:tt)*] $early:literal, $name:ident, $most:tt, $exact:tt, $add:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_idx_weights_proj_cpasync_p12_kernel` (:5009).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                m <= $most, 8 * x.len() == m * k, 8 * w.len() == n * k, y.len() == m * n, n <= grid.x,
            ))]
            pub fn $name(
                x: &[u128], w: &[u128], mut y: DisjointSlice<f32>, m: u32, n: u32, k: u32, factor: f32,
            ) {
                const EARLY: bool = $early;
                static mut W: SharedArray<u128, 256, 16> = SharedArray::UNINIT;
                let _ = launch;
                let row_of_w = thread::blockIdx_x() as usize;
                if row_of_w >= n as usize {
                    wait_if_early(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (m, eights) = (m as usize, k as usize / 8);
                assert!(!$exact || m == $most);
                let to = &raw mut W as *mut u128;
                let first = row_of_w * eights;
                unsafe {
                    cp_async_cg_16(to.add(thread) as *mut u32, &raw const w[first + thread] as *const u32);
                    cp_async_commit_group();
                }
                wait_if_early(EARLY);
                let mut sums = [0.0f32; $most];
                let steps = eights / 128;
                let mut step = 0;
                while step < steps {
                    if step + 1 < steps {
                        let from = &raw const w[first + (step + 1) * 128 + thread];
                        unsafe {
                            cp_async_cg_16(to.add((step + 1) % 2 * 128 + thread) as *mut u32, from as *const u32);
                            cp_async_commit_group();
                            cp_async_wait_group(1);
                        }
                    } else {
                        unsafe { cp_async_wait_all() };
                    }
                    thread::sync_threads();
                    if warp == 0 {
                        sums = unsafe { $add(sums, x, to.add(step % 2 * 128), step * 128, lane, m, eights) };
                    }
                    step += 1;
                    if step < steps {
                        thread::sync_threads();
                    }
                }
                if warp == 0 {
                    #[unroll]
                    for row in 0..$most {
                        if $exact || row < m {
                            let sum = total(sums[row]);
                            if lane == 0 {
                                put!(y, row * n as usize + row_of_w, sum * factor);
                            }
                        }
                    }
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
kernels!(project_floats: project_floats_6 / project_floats_6_early, 6, true, add_step_six);
kernels!(project_floats: project_floats_8 / project_floats_8_early, 8, false, add_step_to_eight);
kernels!(project_floats: project_floats_16 / project_floats_16_early, 16, false, add_step_to_sixteen);
