//! The steering vector (GLP): takes a direction out of the model's streams or of a layer's output.
//!
//! The paths and lines are those of ds41-fast. All of these run only when the engine is started with `--glp`.

use ds41_common::{HIDDEN, put, repeat, take};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};

/// Values of a row that a thread has.
const EACH: usize = HIDDEN / 256;

/// Adds up a block's sums in the order of `ds41_glp_block_reduce_f32`: each warp, and then the first warp the eight sums.
macro_rules! block_sum {
    ($sum:expr, $thread:ident) => {{
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let mut sum: f32 = $sum;
        warp_sum_down!(sum);
        if $thread % 32 == 0 {
            unsafe { SUMS[$thread / 32] = sum };
        }
        thread::sync_threads();
        if $thread < 32 {
            let mut total = if $thread < 8 { unsafe { SUMS[$thread] } } else { 0.0 };
            warp_sum_down!(total);
            if $thread == 0 {
                unsafe { SUMS[0] = total };
            }
        }
        thread::sync_threads();
        unsafe { SUMS[0] }
    }};
}
pub(crate) use block_sum;

/// Adds up a warp. The first lane has the total.
macro_rules! warp_sum_down {
    ($sum:ident) => {
        $sum += warp::shuffle_down_f32($sum, 16);
        $sum += warp::shuffle_down_f32($sum, 8);
        $sum += warp::shuffle_down_f32($sum, 4);
        $sum += warp::shuffle_down_f32($sum, 2);
        $sum += warp::shuffle_down_f32($sum, 1);
    };
}
pub(crate) use warp_sum_down;

/// A bf16 element in f32.
macro_rules! wide {
    ($bits:expr) => {
        convert::bf16_to_f32($bits)
    };
}

/// An f32 value in bf16.
macro_rules! narrow {
    ($value:expr) => {
        convert::f32_to_bf16_rne($value)
    };
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `ds41_glp_fold_cached` (kernels/ds41_glp.cu:315): takes the part of the four streams' mean along `direction`,
    /// times `alpha`, from each stream of a row. A thread keeps its 80 values.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (direction.len() == 5120))]
    pub fn fold(mut streams: DisjointSlice<u16>, direction: &[f32], alpha: f32) {
        let _ = launch;
        if alpha == 0.0 {
            return;
        }
        let row = thread::blockIdx_x() as usize * (4 * HIDDEN);
        let thread = thread::threadIdx_x() as usize;
        let mut values = [[0.0f32; EACH]; 4];
        let mut along = [0.0f32; EACH];
        let mut sum = 0.0f32;
        repeat!(20, STEP, {
            let at = STEP * 256 + thread;
            along[STEP] = direction[at];
            values[0][STEP] = wide!(take!(streams, row + at));
            values[1][STEP] = wide!(take!(streams, row + HIDDEN + at));
            values[2][STEP] = wide!(take!(streams, row + 2 * HIDDEN + at));
            values[3][STEP] = wide!(take!(streams, row + 3 * HIDDEN + at));
            let mean = 0.25 * (values[0][STEP] + values[1][STEP] + values[2][STEP] + values[3][STEP]);
            sum = mean.mul_add(along[STEP], sum);
        });
        let by = -alpha * block_sum!(sum, thread);
        if by == 0.0 {
            return;
        }
        repeat!(20, STEP, {
            let at = STEP * 256 + thread;
            put!(streams, row + at, narrow!(by.mul_add(along[STEP], values[0][STEP])));
            put!(streams, row + HIDDEN + at, narrow!(by.mul_add(along[STEP], values[1][STEP])));
            put!(streams, row + 2 * HIDDEN + at, narrow!(by.mul_add(along[STEP], values[2][STEP])));
            put!(streams, row + 3 * HIDDEN + at, narrow!(by.mul_add(along[STEP], values[3][STEP])));
        });
    }

    /// `ds41_glp_project_mhc4_mean_bf16_kernel` (kernels/ds41_glp.cu:465): the same for more than 256 rows. A thread loads
    /// its values twice instead of keeping them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (direction.len() == 5120))]
    pub fn fold_many(mut streams: DisjointSlice<u16>, direction: &[f32], alpha: f32) {
        let _ = launch;
        if alpha == 0.0 {
            return;
        }
        let row = thread::blockIdx_x() as usize * (4 * HIDDEN);
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < HIDDEN {
            let first = wide!(take!(streams, row + at)) + wide!(take!(streams, row + HIDDEN + at));
            let third = first + wide!(take!(streams, row + 2 * HIDDEN + at));
            let mean = 0.25 * (third + wide!(take!(streams, row + 3 * HIDDEN + at)));
            sum = mean.mul_add(direction[at], sum);
            at += 256;
        }
        let by = -alpha * block_sum!(sum, thread);
        if by == 0.0 {
            return;
        }
        let mut at = thread;
        while at < HIDDEN {
            let along = direction[at];
            let mut stream = 0usize;
            while stream < 4 {
                let place = row + stream * HIDDEN + at;
                put!(streams, place, narrow!(by.mul_add(along, wide!(take!(streams, place)))));
                stream += 1;
            }
            at += 256;
        }
    }

    /// `ds41_glp_project_rows_bf16_kernel` (kernels/ds41_glp.cu:365): takes the part along `direction`, times `alpha`,
    /// from rows of bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (direction.len() == 5120))]
    pub fn project_rows(mut rows: DisjointSlice<u16>, direction: &[f32], alpha: f32) {
        let _ = launch;
        if alpha == 0.0 {
            return;
        }
        let row = thread::blockIdx_x() as usize * HIDDEN;
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < HIDDEN {
            sum = wide!(take!(rows, row + at)).mul_add(direction[at], sum);
            at += 256;
        }
        let by = -alpha * block_sum!(sum, thread);
        if by == 0.0 {
            return;
        }
        let mut at = thread;
        while at < HIDDEN {
            put!(rows, row + at, narrow!(by.mul_add(direction[at], wide!(take!(rows, row + at)))));
            at += 256;
        }
    }

    /// `ds41_glp_oproj_cached` (kernels/ds41_glp.cu:344): the same for rows of f32, which it rounds to bf16 before
    /// and after. A thread keeps its 20 values.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (direction.len() == 5120))]
    pub fn project_wide_rows(mut rows: DisjointSlice<f32>, direction: &[f32], alpha: f32) {
        let _ = launch;
        if alpha == 0.0 {
            return;
        }
        let row = thread::blockIdx_x() as usize * HIDDEN;
        let thread = thread::threadIdx_x() as usize;
        let mut values = [0.0f32; EACH];
        let mut along = [0.0f32; EACH];
        let mut sum = 0.0f32;
        repeat!(20, STEP, {
            let at = STEP * 256 + thread;
            values[STEP] = wide!(narrow!(take!(rows, row + at)));
            along[STEP] = direction[at];
            sum = values[STEP].mul_add(along[STEP], sum);
        });
        let by = -alpha * block_sum!(sum, thread);
        repeat!(20, STEP, {
            let value = values[STEP];
            let value = if by == 0.0 { value } else { wide!(narrow!(by.mul_add(along[STEP], value))) };
            put!(rows, row + STEP * 256 + thread, value);
        });
    }

    /// `ds41_glp_project_rows_f32_bf16canon_kernel` (kernels/ds41_glp.cu:290): the same for more than 256 rows. A thread
    /// loads its values twice.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (direction.len() == 5120))]
    pub fn project_many_wide_rows(mut rows: DisjointSlice<f32>, direction: &[f32], alpha: f32) {
        let _ = launch;
        if alpha == 0.0 {
            return;
        }
        let row = thread::blockIdx_x() as usize * HIDDEN;
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < HIDDEN {
            sum = wide!(narrow!(take!(rows, row + at))).mul_add(direction[at], sum);
            at += 256;
        }
        let by = -alpha * block_sum!(sum, thread);
        let mut at = thread;
        while at < HIDDEN {
            let value = wide!(narrow!(take!(rows, row + at)));
            let value = if by == 0.0 { value } else { wide!(narrow!(by.mul_add(direction[at], value))) };
            put!(rows, row + at, value);
            at += 256;
        }
    }

    /// `rt_glp_rsqrt_part_kernel` (src/runtime/05b_glp_fused.cuh:187): a warp's part of the sum of squares of a row's four
    /// streams. A square of a bf16 value is exact in f64.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 1, 1), requires = (streams.len() == 320 * parts.len()))]
    pub fn squares(streams: &[u128], mut parts: DisjointSlice<f64>) {
        let _ = launch;
        let (part, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        if part >= 8 || row * 8 >= parts.len() {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let mut sum = 0.0f64;
        let mut at = part * 32 + lane;
        while at < 2560 {
            let word = streams[row * 2560 + at];
            let mut shift = 0u32;
            while shift < 128 {
                let (a, b) = convert::cvt_f32x2_bf16x2((word >> shift) as u32);
                sum += a as f64 * a as f64 + b as f64 * b as f64;
                shift += 32;
            }
            at += 256;
        }
        sum += warp::shuffle_down_f64(sum, 16);
        sum += warp::shuffle_down_f64(sum, 8);
        sum += warp::shuffle_down_f64(sum, 4);
        sum += warp::shuffle_down_f64(sum, 2);
        sum += warp::shuffle_down_f64(sum, 1);
        if lane == 0 {
            put!(parts, row * 8 + part, sum);
        }
    }
}
