//! Root-mean-square norms, rotations by the position, and the rounding to e4m3 that follows them.
//!
//! The paths and lines are those of ds41-fast's src/runtime.

use crate::prim::{fp8x2, fp8x4, inverse_pair, largest, of_fp8x2, scale_for_fp8, sin_cos};
use crate::weight;
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, Quad, difference, put, take};

/// The rank of the queries' first matrix.
const RANK: usize = 1280;
const HIDDEN: usize = 5120;
/// A head's dimensions.
const DIM: usize = 512;
const SLOTS: usize = 64;

/// The squares of eight bf16 values, added to `$sum` in the order of the C++.
#[macro_export]
macro_rules! squares {
    ($values:expr) => {{
        let values: Quad = $values;
        let mut sum = 0.0f32;
        let (a, b) = convert::cvt_f32x2_bf16x2(values.0);
        sum = a.mul_add(a, b.mul_add(b, sum));
        let (a, b) = convert::cvt_f32x2_bf16x2(values.1);
        sum = a.mul_add(a, b.mul_add(b, sum));
        let (a, b) = convert::cvt_f32x2_bf16x2(values.2);
        sum = a.mul_add(a, b.mul_add(b, sum));
        let (a, b) = convert::cvt_f32x2_bf16x2(values.3);
        a.mul_add(a, b.mul_add(b, sum))
    }};
}

/// The sum over a warp, which its first lane gets.
#[inline(always)]
pub fn warp_sum(mut sum: f64) -> f64 {
    sum += warp::shuffle_down_f64(sum, 16);
    sum += warp::shuffle_down_f64(sum, 8);
    sum += warp::shuffle_down_f64(sum, 4);
    sum += warp::shuffle_down_f64(sum, 2);
    sum + warp::shuffle_down_f64(sum, 1)
}

/// One over the root mean square of `width` values.
#[inline(always)]
pub fn inverse_rms(sum: f64, width: usize, epsilon: f32) -> f32 {
    (1.0 / sum.mul_add(1.0 / width as f64, epsilon as f64).sqrt()) as f32
}

/// The largest magnitude among the eight lanes that share a scale. A NaN loses.
#[inline(always)]
fn largest_of_8(low: u32, high: u32) -> f32 {
    let (a, b) = convert::cvt_f32x2_bf16x2(low);
    let (c, d) = convert::cvt_f32x2_bf16x2(high);
    let mut most = (a.abs().max(c.abs())).max(b.abs().max(d.abs()));
    most = most.max(warp::shuffle_xor_f32(most, 1));
    most = most.max(warp::shuffle_xor_f32(most, 2));
    most.max(warp::shuffle_xor_f32(most, 4))
}

/// Where the kernel below puts a normed row: back, or nowhere.
macro_rules! back {
    (keep, $rows:ident, $at:expr, $low:expr, $high:expr) => {{
        let to = crate::place!($rows, $at / 2, 1) as *mut u64;
        unsafe { *to.add($at % 2) = $low as u64 | ($high as u64) << 32 };
    }};
    (drop, $rows:ident, $at:expr, $low:expr, $high:expr) => {};
}

/// `rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel` (06_norm_rope_quant.cuh:12) for rows of 1280, the only ones that
/// ds41-fast has: norms each row, and rounds it to e4m3 with a scale for each 32 values.
macro_rules! norm_to_fp8 {
    ($name:ident, [$($rows:tt)*], $($get:ident)?, $back:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == 160 * rows, codes.len() == 320 * rows, scales.len() == 40 * rows, rows <= grid.x,
            ))]
            #[allow(unused_mut)]
            pub fn $name(
                mut x: $($rows)*, wide: &[f32], narrow: &[u16], mut codes: DisjointSlice<u32>,
                mut scales: DisjointSlice<u8>, rows: u32, epsilon: f32,
            ) {
                static mut ROW: SharedArray<Quad, 160> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
                static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                if row >= rows as usize {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let mut sum = 0.0f64;
                if thread < 160 {
                    let values = norm_to_fp8!(@get $($get)? x, row * 160 + thread);
                    unsafe { ROW[thread] = values };
                    sum += squares!(values) as f64;
                }
                let sum = warp_sum(sum);
                if thread % 32 == 0 {
                    unsafe { SUMS[thread / 32] = sum };
                }
                thread::sync_threads();
                if thread == 0 {
                    unsafe {
                        let sum = (SUMS[0] + SUMS[1]) + (SUMS[2] + SUMS[3]) + (SUMS[4] + SUMS[5]) + (SUMS[6] + SUMS[7]);
                        SCALE[0] = inverse_rms(sum, RANK, epsilon);
                    }
                }
                thread::sync_threads();
                let by = unsafe { SCALE[0] };
                let (group, part) = (thread / 8, thread % 8);
                let mut block = group;
                while block < RANK / 32 {
                    let at = block * 8 + part;
                    let values = unsafe { ROW[at / 2] };
                    let (low, high) = if at % 2 == 0 { (values.0, values.1) } else { (values.2, values.3) };
                    let (a, b) = convert::cvt_f32x2_bf16x2(low);
                    let (c, d) = convert::cvt_f32x2_bf16x2(high);
                    let low = convert::cvt_bf16x2_f32(
                        weight!(wide, narrow, at * 4) * (a * by), weight!(wide, narrow, at * 4 + 1) * (b * by),
                    );
                    let high = convert::cvt_bf16x2_f32(
                        weight!(wide, narrow, at * 4 + 2) * (c * by), weight!(wide, narrow, at * 4 + 3) * (d * by),
                    );
                    back!($back, x, row * 320 + at, low, high);
                    let scale = scale_for_fp8(largest_of_8(low, high));
                    put!(codes, row * 320 + at, fp8x4(low, high, inverse_pair(scale)));
                    if part == 0 {
                        put!(scales, row * 40 + block, scale as u8);
                    }
                    block += 32;
                }
            }
        }
    };
    (@get take $x:ident, $at:expr) => { take!($x, $at) };
    (@get $x:ident, $at:expr) => { $x[$at] };
}
norm_to_fp8!(norm_and_fp8, [DisjointSlice<Quad>], take, keep);
norm_to_fp8!(norm_to_fp8, [&[Quad]], , drop);

/// `rt_kv_win_norm_rope_fp8qdq_kernel` (06_norm_rope_quant.cuh:125): norms the window's new keys and values, rotates
/// the last 64 dimensions by the position, and rounds to e4m3 and back, with a scale for each 32 values.
#[cuda_module]
pub mod norm_window {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 64 * rows, positions.len() == rows, speeds.len() == 32, rows <= grid.x,
    ))]
    pub fn norm_window(
        mut x: DisjointSlice<Quad>, wide: &[f32], narrow: &[u16], positions: &[i32], speeds: &[f32], rows: u32,
        epsilon: f32,
    ) {
        static mut ROW: SharedArray<u16, DIM, 16> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f64;
        if thread < 64 {
            let values = take!(x, row * 64 + thread);
            unsafe { *crate::cast!(ROW, Quad, 8, thread) = values };
            sum = squares!(values) as f64;
        }
        let sum = warp_sum(sum);
        if thread % 32 == 0 {
            unsafe { SUMS[thread / 32] = sum };
        }
        thread::sync_threads();
        let by = inverse_rms(unsafe { SUMS[0] + SUMS[1] }, DIM, epsilon);
        let mut half = 0usize;
        while half < 2 {
            let d = half * 256 + thread;
            let value = unsafe { convert::bf16_to_f32(ROW[d]) } * by;
                    unsafe { ROW[d] = convert::f32_to_bf16_rne(weight!(wide, narrow, d) * value) };
            half += 1;
        }
        thread::sync_threads();
        if thread < 32 {
            let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[thread]);
            let d = DIM - 64 + 2 * thread;
            unsafe {
                let (a, b) = (convert::bf16_to_f32(ROW[d]), convert::bf16_to_f32(ROW[d + 1]));
                ROW[d] = convert::f32_to_bf16_rne(difference!(a, cosine, b, sine));
                ROW[d + 1] = convert::f32_to_bf16_rne(a.mul_add(sine, b * cosine));
            }
        }
        thread::sync_threads();
        let mut half = 0usize;
        while half < 2 {
            let at = half * 256 + thread;
            let value = unsafe { ROW[at] };
            let scale = scale_for_fp8(largest(convert::bf16_to_f32(value)));
            let code = fp8x2(value as u32, inverse_pair(scale)) & 0xFF;
            unsafe { ROW[at] = of_fp8x2(code, scale) as u16 };
            half += 1;
        }
        thread::sync_threads();
        if thread < 64 {
            let values = unsafe { *crate::cast!(ROW, Quad, 8, thread) };
            put!(x, row * 64 + thread, values);
        }
    }
}

/// `rt_rmsnorm_bf16_inplace_kernel` (06_norm_rope_quant.cuh:212): norms rows of 512 or 5120. With `faults`, it also
/// tells the host about a row that has a NaN or an infinity: the slot's word becomes `mark[0]`, or `number` if `mark`
/// is empty, and its place in `first` the least such position. `slots` has the slot of each row, or is empty, and then
/// all rows are of `slot`. With `pairs`, only the rows at an odd position hold anything. The others are normed all the
/// same.
#[cuda_module]
pub mod norm_in_place {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == width * rows, rows <= grid.x,
    ))]
    pub fn norm_in_place(
        mut x: DisjointSlice<u16>, wide: &[f32], narrow: &[u16], rows: u32, width: u32, epsilon: f32,
        faults: &[SystemAtomicU32], slots: &[u32], slot: u32, pairs: &[i32], number: u32, first: &[SystemAtomicU32],
        positions: &[i32], mark: &[SystemAtomicU32],
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let width = width as usize;
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f64;
        let mut d = thread;
        while d < width {
            let value = convert::bf16_to_f32(take!(x, row * width + d)) as f64;
            sum = value.mul_add(value, sum);
            d += 256;
        }
        unsafe { SUMS[thread] = sum };
        thread::sync_threads();
        let mut half = 128usize;
        while half > 0 {
            if thread < half {
                unsafe { SUMS[thread] += SUMS[thread + half] };
            }
            thread::sync_threads();
            half /= 2;
        }
        let sum = unsafe { SUMS[0] };
        if faults.len() > 0 && thread == 0 && !sum.is_finite() && (pairs.len() == 0 || pairs[row] & 1 != 0) {
            let slot = if slots.len() > 0 { slots[row] } else { slot } as usize;
            if slot < SLOTS {
                if first.len() > 0 {
                    let position = if positions.len() > 0 { positions[row].max(0) as u32 } else { 0 };
                    first[slot].fetch_min(position, Relaxed);
                    fence::threadfence_system();
                }
                faults[slot].store(if mark.len() > 0 { mark[0].load(Relaxed) } else { number }, Relaxed);
            }
        }
        let by = inverse_rms(sum, width, epsilon);
        let mut d = thread;
        while d < width {
            let value = convert::bf16_to_f32(take!(x, row * width + d));
            put!(x, row * width + d, convert::f32_to_bf16_rne(weight!(wide, narrow, d) * (value * by)));
            d += 256;
        }
    }
}

/// `rt_rmsnorm_scale_and_quant_fp8_kernel` (06_norm_rope_quant.cuh:271): the end of a norm whose scale another kernel
/// worked out. The rows are of 5120, the only ones that ds41-fast has.
#[cuda_module]
pub mod scale_and_fp8 {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 1280 * by.len(), weights.len() == 1280, codes.len() == x.len(), scales.len() == 160 * by.len(),
        scales.len() <= 16 * grid.x,
    ))]
    pub fn scale_and_fp8(
        mut x: DisjointSlice<u64>, by: &[f32], weights: &[u64], mut codes: DisjointSlice<u32>,
        mut scales: DisjointSlice<u8>,
    ) {
        let _ = launch;
        let block = thread::blockIdx_x() as usize * 16 + thread::threadIdx_x() as usize / 8;
        let part = thread::threadIdx_x() as usize % 8;
        if block >= scales.len() {
            return;
        }
        let row = block / (HIDDEN / 32);
        let by = by[row];
        let at = block * 8 + part;
        let (values, weights) = (take!(x, at), weights[at - row * 1280]);
        let (a, b) = convert::cvt_f32x2_bf16x2(values as u32);
        let (c, d) = convert::cvt_f32x2_bf16x2((values >> 32) as u32);
        let (wa, wb) = convert::cvt_f32x2_bf16x2(weights as u32);
        let (wc, wd) = convert::cvt_f32x2_bf16x2((weights >> 32) as u32);
        let low = convert::cvt_bf16x2_f32(wa * (a * by), wb * (b * by));
        let high = convert::cvt_bf16x2_f32(wc * (c * by), wd * (d * by));
        put!(x, at, low as u64 | (high as u64) << 32);
        let scale = scale_for_fp8(largest_of_8(low, high));
        put!(codes, at, fp8x4(low, high, inverse_pair(scale)));
        if part == 0 {
            put!(scales, block, scale as u8);
        }
    }
}

/// `rt_rope_tail64_bf16_kernel` (06_norm_rope_quant.cuh:392): rotates the last 64 dimensions of each head by the
/// position, or back. A block has a warp for each of 8 heads, or one head.
macro_rules! rotate {
    ($name:ident, $heads:literal, $threads:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, $heads, 1), requires = (
                positions.len() == rows, speeds.len() == 32, heads <= $heads * grid.x, rows <= grid.y,
            ))]
            pub fn $name(
                mut x: DisjointSlice<u32, Grid>, positions: &[i32], speeds: &[f32], rows: u32, heads: u32, dim: u32,
                back: u32,
            ) {
                let _ = launch;
                let row = thread::blockIdx_y() as usize;
                let head = thread::blockIdx_x() as usize * $heads + thread::threadIdx_y() as usize;
                let pair = thread::threadIdx_x() as usize;
                if row >= rows as usize || head >= heads as usize {
                    return;
                }
                let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[pair]);
                let sine = if back != 0 { -sine } else { sine };
                let at = ((row * heads as usize + head + 1) * dim as usize - 64) / 2 + pair;
                let (a, b) = convert::cvt_f32x2_bf16x2(take!(x, at));
                put!(x, at, convert::cvt_bf16x2_f32(
                    cosine.mul_add(a, -(sine * b)), cosine.mul_add(b, sine * a),
                ));
            }
        }
    };
}
rotate!(rotate_8_heads, 8, 256);
rotate!(rotate_head, 1, 32);
