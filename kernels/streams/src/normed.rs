//! What attention does with its first projections: 1280 numbers of a row for the queries, and 512 for its key and
//! value.
//!
//! The paths and lines are those of ds41-fast's include/ds41_decode_fused.cuh.

use ds41_ring::state::{Slab, State};
use ds41_ring::span::{Sink, Word};
use crate::tools::{
    either, four_codes, inverse_pair, kernels, largest, scale_for, sin_cos, start_next_kernel, turned_by_sine, two, value_of,
    wait_if_early,
};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, ptx_asm,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{Grid, Quad, inverse};

/// The 16 bytes of a thread, of which each rank made a quarter: 320 numbers of a row for the queries, and with
/// `second`, after those of all rows, 128 for the key and value. They are in `gathered`, or in the buffers of the
/// ring's last collective, or else where the results go.
#[inline(always)]
fn eight_of(
    gathered: &[Quad], state: &[State], slab: &[Word<u8>], own: Sink<Quad>, rows: usize, row: usize, thread: usize,
    second: bool,
) -> Quad {
    let each = if second { 16 } else { 40 };
    let rank = thread / each;
    let at = if second { rows * 40 } else { 0 } + row * each + thread % each;
    if gathered.len() > 0 {
        gathered[rank * rows * 56 + at]
    } else if state.len() > 0 {
        let state = &state[0];
        let slot = state.slot_of(state.seq.get());
        let from = state.part(slot, rank as u32, state.send[slot].get());
        Slab(slab).at(from).read().cast::<Quad>().fresh(at)
    } else {
        own.get(row * 4 * each + thread)
    }
}

/// The sum of the squares of eight numbers.
#[inline(always)]
fn squares(it: Quad) -> f32 {
    let add = |sum: f32, pair: u32| {
        let (x, y) = two!(pair, 0);
        x.mul_add(x, y.mul_add(y, sum))
    };
    add(add(add(add(0.0, it.0), it.1), it.2), it.3)
}

/// One over the root mean square of a row, from a sum of the squares for each warp, of which `count` numbers come from.
///
/// # Safety
/// All threads of the block call it together, and `sums` and `by` are in shared memory.
#[device]
#[inline(always)]
unsafe fn one_over_root(mut sum: f64, thread: usize, sums: *mut f64, by: *mut f32, count: f64, epsilon: f32) -> f32 {
    #[unroll]
    for step in 0..5u32 {
        sum += warp::shuffle_down_f64(sum, 16 >> step);
    }
    unsafe {
        if thread % 32 == 0 {
            *sums.add(thread / 32) = sum;
        }
        thread::sync_threads();
        if thread == 0 {
            let two = |k: usize| *sums.add(k) + *sums.add(k + 1);
            let all = if count == 512.0 { two(0) } else { two(0) + two(2) + two(4) + two(6) };
            *by = (1.0 / (all / count + epsilon as f64).sqrt()) as f32;
        }
        thread::sync_threads();
        *by
    }
}

/// A number through e4m3 and back.
#[inline(always)]
fn coarse(value: f32, scale: u32) -> f32 {
    let scaled = (value * inverse(scale)).min(448.0).max(-448.0);
    let code = convert::cvt_rn_satfinite_e4m3x2_f32(scaled, 0.0) as u16 & 255;
    convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(code)).0 * value_of(scale)
}

/// The same for a bf16, all in bf16: `fp8_e4m3_ue8m0_to_bf16` (include/ds41_cuda_primitives.cuh:288).
#[inline(always)]
fn coarse_bf16(value: u16, scale: u32) -> u16 {
    let it: u32;
    // No number is left of an infinite one's row but its sign.
    let known = if scale == 255 { 127 } else { scale };
    unsafe {
        ptx_asm!(
            "{ .reg .b32 it; .reg .b16 code, scale; mul.rn.bf16x2 it, %1, %2; min.bf16x2 it, it, %3; \
             cvt.rn.satfinite.e4m3x2.bf16x2 code, it; and.b16 code, code, 255; cvt.u16.u32 scale, %4; \
             cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, code, scale; }",
            out("=r") it, in("r") value as u32, in("r") inverse_pair(scale), in("r") 0x43E0_43E0u32,
            in("r") known << 8 | known, options(register_only)
        );
    }
    if scale == 255 { it as u16 & 0x8000 } else { it as u16 }
}

/// Two numbers by the norm's weights and the row's scale.
#[inline(always)]
fn weighed(x: u32, norm: u32, by: f32) -> u32 {
    let ((a, b), (c, d)) = (two!(x, 0), two!(norm, 0));
    convert::cvt_bf16x2_f32(c * (a * by), d * (b * by))
}

/// The largest magnitude in two pairs.
#[inline(always)]
fn most_of(a: u32, b: u32) -> f32 {
    let ((a, b), (c, d)) = (two!(a, 0), two!(b, 0));
    a.abs().max(b.abs()).max(c.abs().max(d.abs()))
}

/// `rt_fused_qkv_post_norms_pdl_p15i_kernel<*, registers>` (:4041), two blocks for each row. Both load what doesn't
/// change before they wait for the kernel before.
///
/// - The first has the key and value. It normalizes the 512 numbers, turns the last 64 by the row's position, and takes
///   them through e4m3 with a scale for 32 numbers.
/// - The second normalizes the 1280 numbers for the queries, and also writes e4m3 codes with a scale for 32 numbers.
///
/// With `registers`, a thread keeps the numbers for the queries, and otherwise they go through shared memory.
macro_rules! norm {
    ([$($how:tt)*] $early:literal, $name:ident, $registers:literal, $shared:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_fused_qkv_post_norms_pdl_p15i_kernel` (:4041).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 4)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                queries.len() == 160 * m, values.len() == 64 * m, query_norm.len() == 320, positions.len() == m,
                speeds.len() == 32, codes.len() == 160 * m, shifts.len() == 40 * m, 2 <= grid.x, m <= grid.y,
            ))]
            pub fn $name(
                gathered: &[Quad], state: &[State], slab: &[Word<u8>], mut queries: DisjointSlice<Quad, Grid>,
                mut values: DisjointSlice<Quad, Grid>, query_norm: &[u64], value_norm: &[f32], value_norm_bf16: &[u16],
                positions: &[i32], speeds: &[f32], mut codes: DisjointSlice<u64, Grid>,
                mut shifts: DisjointSlice<u8, Grid>, m: u32, epsilon: f32,
            ) {
                const EARLY: bool = $early;
                static mut X: SharedArray<Quad, $shared> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
                static mut BY: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, row) = (m as usize, thread::blockIdx_y() as usize);
                if row >= rows {
                    wait_if_early(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let x = &raw mut X as *mut Quad;
                let (sums, by) = (&raw mut SUMS as *mut f64, &raw mut BY as *mut f32);
                let failed = || gathered.len() == 0 && state.len() > 0 && state[0].failed.get() != 0;
                if thread::blockIdx_x() == 0 {
                    let values = Sink::of(&mut values);
                    let (a, b) = if $registers { (2 * thread, 2 * thread + 1) } else { (thread, 256 + thread) };
                    let norm = (either(value_norm, value_norm_bf16, a), either(value_norm, value_norm_bf16, b));
                    let turning = warp == if $registers { 7 } else { 0 };
                    let angle = if turning { sin_cos(positions[row] as f32 * speeds[lane]) } else { (0.0, 1.0) };
                    start_next_kernel(EARLY);
                    wait_if_early(EARLY);
                    if failed() {
                        return;
                    }
                    let mut sum = 0.0;
                    if thread < 64 {
                        let it = eight_of(gathered, state, slab, values, rows, row, thread, true);
                        unsafe { *x.add(thread) = it };
                        sum = squares(it) as f64;
                    }
                    let by = unsafe { one_over_root(sum, thread, sums, by, 512.0, epsilon) };
                    let x = x as *mut u16;
                    let normed = |at: usize, norm: f32| {
                        convert::f32_to_bf16_rne(norm * (convert::bf16_to_f32(unsafe { *x.add(at) }) * by))
                    };
                    let mut it = (normed(a, norm.0), normed(b, norm.1));
                    if $registers {
                        let mut it = (convert::bf16_to_f32(it.0), convert::bf16_to_f32(it.1));
                        if turning {
                            it = two!(turned_by_sine(it, angle), 0);
                        }
                        let scale = scale_for(largest!(it.0.abs().max(it.1.abs()), 8 4 2 1));
                        let pair = convert::cvt_bf16x2_f32(coarse(it.0, scale), coarse(it.1, scale));
                        values.cast::<u32>().put(row * 256 + thread, pair);
                        return;
                    }
                    unsafe {
                        *x.add(a) = it.0;
                        *x.add(b) = it.1;
                        thread::sync_threads();
                        if warp == 0 {
                            let at = (x as *mut u32).add(224 + lane);
                            *at = turned_by_sine(two!(*at, 0), angle);
                        }
                        thread::sync_threads();
                        it = (*x.add(a), *x.add(b));
                        let most = (convert::bf16_to_f32(it.0).abs(), convert::bf16_to_f32(it.1).abs());
                        *x.add(a) = coarse_bf16(it.0, scale_for(largest!(most.0, 16 8 4 2 1)));
                        *x.add(b) = coarse_bf16(it.1, scale_for(largest!(most.1, 16 8 4 2 1)));
                        thread::sync_threads();
                        if thread < 64 {
                            values.put(row * 64 + thread, *(x as *const Quad).add(thread));
                        }
                    }
                } else {
                    let (queries, codes) = (Sink::of(&mut queries), Sink::of(&mut codes));
                    let shifts = Sink::of(&mut shifts);
                    let first = if $registers { 2 * thread } else { thread };
                    let second = first + if $registers { 1 } else { 256 };
                    let norm = [
                        if first < 320 { query_norm[first] } else { 0 },
                        if second < 320 { query_norm[second] } else { 0 },
                    ];
                    start_next_kernel(EARLY);
                    wait_if_early(EARLY);
                    if failed() {
                        return;
                    }
                    let mut sum = 0.0;
                    let mut own = Quad(0, 0, 0, 0);
                    if thread < 160 {
                        own = eight_of(gathered, state, slab, queries, rows, row, thread, false);
                        if !$registers {
                            unsafe { *x.add(thread) = own };
                        }
                        sum = squares(own) as f64;
                    }
                    let by = unsafe { one_over_root(sum, thread, sums, by, 1280.0, epsilon) };
                    if $registers {
                        if thread < 160 {
                            let of = |k: usize| (norm[k / 2] >> 32 * (k % 2)) as u32;
                            let (a, b) = (weighed(own.0, of(0), by), weighed(own.1, of(1), by));
                            let (c, d) = (weighed(own.2, of(2), by), weighed(own.3, of(3), by));
                            queries.put(row * 160 + thread, Quad(a, b, c, d));
                            let scale = scale_for(largest!(most_of(a, b).max(most_of(c, d)), 1 2));
                            let by = inverse_pair(scale);
                            let (low, high) = (four_codes(a, b, by), four_codes(c, d, by));
                            codes.put(row * 160 + thread, low as u64 | (high as u64) << 32);
                            if thread % 4 == 0 {
                                shifts.put(row * 40 + thread / 4, scale as u8);
                            }
                        }
                        return;
                    }
                    let mut at = thread;
                    while at < 320 {
                        let it = unsafe { *(x as *const u64).add(at) };
                        let norm = if at < 256 { norm[0] } else { norm[1] };
                        let a = weighed(it as u32, norm as u32, by);
                        let b = weighed((it >> 32) as u32, (norm >> 32) as u32, by);
                        queries.cast::<u64>().put(row * 320 + at, a as u64 | (b as u64) << 32);
                        let scale = scale_for(largest!(most_of(a, b), 1 2 4));
                        codes.cast::<u32>().put(row * 320 + at, four_codes(a, b, inverse_pair(scale)));
                        if at % 8 == 0 {
                            shifts.put(row * 40 + at / 8, scale as u8);
                        }
                        at += 256;
                    }
                }
            }
        }
    };
}
kernels!(norm: norm_projections / norm_projections_early, true, 64);
kernels!(norm: norm_projections_shared / norm_projections_shared_early, false, 160);
