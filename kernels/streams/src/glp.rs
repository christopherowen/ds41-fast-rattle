//! The steering vector (GLP): takes a direction out of the model's streams or of a layer's output.
//!
//! The paths and lines are those of ds41-fast. All of these run only when the engine is started with `--glp`.

use crate::tools::{add_down, floats, largest, mixed, narrow, scale_for, two, wide};
use ds41_common::{Grid, HIDDEN, inverse, put, take};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread,
};

/// Values of a row that a thread has.
const EACH: usize = HIDDEN / 256;

/// Adds up a block's sums in the order of `ds41_glp_block_reduce_f32`: each warp, and then the first warp the eight
/// sums.
macro_rules! block_sum {
    ($sum:expr, $thread:ident) => {{
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let mut sum: f32 = $sum;
        add_down!(shuffle_down_f32, sum);
        if $thread % 32 == 0 {
            unsafe { SUMS[$thread / 32] = sum };
        }
        thread::sync_threads();
        if $thread < 32 {
            let mut total = if $thread < 8 { unsafe { SUMS[$thread] } } else { 0.0 };
            add_down!(shuffle_down_f32, total);
            if $thread == 0 {
                unsafe { SUMS[0] = total };
            }
        }
        thread::sync_threads();
        unsafe { SUMS[0] }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_glp_fold_cached` (kernels/ds41_glp.cu:315): takes the part of the four streams' mean along `direction`,
    /// times `alpha`, from each stream of a row. A thread keeps its 80 values.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, streams.len() <= 20480 * grid.x,
    ))]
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
        #[unroll]
        for step in 0..EACH {
            let at = step * 256 + thread;
            along[step] = direction[at];
            values[0][step] = wide!(take!(streams, row + at));
            values[1][step] = wide!(take!(streams, row + HIDDEN + at));
            values[2][step] = wide!(take!(streams, row + 2 * HIDDEN + at));
            values[3][step] = wide!(take!(streams, row + 3 * HIDDEN + at));
            let mean = 0.25 * (values[0][step] + values[1][step] + values[2][step] + values[3][step]);
            sum = mean.mul_add(along[step], sum);
        }
        let by = -alpha * block_sum!(sum, thread);
        if by == 0.0 {
            return;
        }
        #[unroll]
        for step in 0..EACH {
            let at = step * 256 + thread;
            put!(streams, row + at, narrow!(by.mul_add(along[step], values[0][step])));
            put!(streams, row + HIDDEN + at, narrow!(by.mul_add(along[step], values[1][step])));
            put!(streams, row + 2 * HIDDEN + at, narrow!(by.mul_add(along[step], values[2][step])));
            put!(streams, row + 3 * HIDDEN + at, narrow!(by.mul_add(along[step], values[3][step])));
        }
    }

    /// `ds41_glp_project_mhc4_mean_bf16_kernel` (kernels/ds41_glp.cu:465): the same for more than 256 rows. A thread
    /// loads its values twice instead of keeping them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, streams.len() <= 20480 * grid.x,
    ))]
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
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, rows.len() <= 5120 * grid.x,
    ))]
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
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, rows.len() <= 5120 * grid.x,
    ))]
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
        #[unroll]
        for step in 0..EACH {
            let at = step * 256 + thread;
            values[step] = wide!(narrow!(take!(rows, row + at)));
            along[step] = direction[at];
            sum = values[step].mul_add(along[step], sum);
        }
        let by = -alpha * block_sum!(sum, thread);
        #[unroll]
        for step in 0..EACH {
            let value = values[step];
            let value = if by == 0.0 { value } else { wide!(narrow!(by.mul_add(along[step], value))) };
            put!(rows, row + step * 256 + thread, value);
        }
    }

    /// `ds41_glp_project_rows_f32_bf16canon_kernel` (kernels/ds41_glp.cu:290): the same for more than 256 rows. A
    /// thread loads its values twice.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, rows.len() <= 5120 * grid.x,
    ))]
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

    /// `rt_glp_rsqrt_part_kernel` (src/runtime/05b_glp_fused.cuh:187): a warp's part of the sum of squares of a row's
    /// four streams. A square of a bf16 value is exact in f64.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 1, 1), requires = (
        streams.len() == 320 * parts.len(), 8 <= grid.x, parts.len() <= 8 * grid.y,
    ))]
    pub fn squares(streams: &[u128], mut parts: DisjointSlice<f64, Grid>) {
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
        add_down!(shuffle_down_f64, sum);
        if lane == 0 {
            put!(parts, row * 8 + part, sum);
        }
    }

    /// `rt_glp_ffn_post_fold_premix_kernel` (src/runtime/05b_glp_fused.cuh:33): a row's new streams from the old ones
    /// and the experts' output, without their mean's part along `direction`; and from them the next layer's input:
    /// mixed by `premix`, normalized, and as e4m3 codes with a scale for each 32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, norm.len() == 5120, before.len() == 5120 * post.len(), sub.len() * 4 == before.len(),
        mix.len() == 4 * post.len(), premix.len() * 4 == post.len(), premix.len() <= grid.x,
    ))]
    pub fn update_fold_and_norm(
        before: &[u16], sub: &[f32], post: &[f32], mix: &[f32], mut streams: DisjointSlice<u128>, direction: &[f32],
        alpha: f32, premix: &[u128], norm: &[u16], mut out: DisjointSlice<u16>, mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>, epsilon: f32,
    ) {
        static mut MIXED: SharedArray<u128, 640> = SharedArray::UNINIT;
        static mut PARTS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= premix.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let mut weights = [0.0f32; EACH];
        let mut along = [0.0f32; EACH];
        #[unroll]
        for step in 0..EACH {
            weights[step] = wide!(norm[step * 256 + thread]);
        }
        #[unroll]
        for step in 0..EACH {
            along[step] = direction[step * 256 + thread];
        }

        let mut by = [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32); 4];
        #[unroll]
        for to in 0..4 {
            let at = row * 16 + to;
            by[to] = (mix[at], mix[at + 4], mix[at + 8], mix[at + 12], post[row * 4 + to]);
        }
        let mut values = [[0.0f32; EACH]; 4];
        #[unroll]
        for step in 0..EACH {
            let at = step * 256 + thread;
            let from = row * (4 * HIDDEN) + at;
            let (a, b) = (wide!(before[from]), wide!(before[from + HIDDEN]));
            let (c, d) = (wide!(before[from + 2 * HIDDEN]), wide!(before[from + 3 * HIDDEN]));
            let sub = wide!(narrow!(sub[row * HIDDEN + at]));
            #[unroll]
            for to in 0..4 {
                values[to][step] = wide!(narrow!(by[to].4.mul_add(sub, mixed!(by[to], a, b, c, d))));
            }
        }

        let mut scale = 0.0f32;
        if alpha != 0.0 {
            let mut sum = 0.0f32;
            #[unroll]
            for step in 0..EACH {
                let mean = 0.25 * (values[0][step] + values[1][step] + values[2][step] + values[3][step]);
                sum = mean.mul_add(along[step], sum);
            }
            scale = -alpha * block_sum!(sum, thread);
        }
        #[unroll]
        for step in 0..EACH {
            #[unroll]
            for to in 0..4 {
                let value = values[to][step];
                let value = if scale == 0.0 { value } else { scale.mul_add(along[step], value) };
                let at = row * (4 * HIDDEN) + to * HIDDEN + step * 256 + thread;
                assert!(at / 8 < streams.len());
                unsafe { *(streams.get_unchecked_mut(at / 8) as *mut u128 as *mut u16).add(at % 8) = narrow!(value) };
            }
        }
        thread::sync_threads();

        let by = floats!(premix[row]);
        let mut words = [(0u128, 0u128, 0u128, 0u128); 3];
        #[unroll]
        for step in 0..3 {
            let at = step * 256 + thread;
            if at < 640 {
                let from = row * 2560 + at;
                let (a, b) = (take!(streams, from), take!(streams, from + 640));
                words[step] = (a, b, take!(streams, from + 1280), take!(streams, from + 1920));
            }
        }
        let mut sum = 0.0f64;
        #[unroll]
        for step in 0..3 {
            let at = step * 256 + thread;
            if at < 640 {
                let mut mixed = 0u128;
                #[unroll]
                for part in 0..4 {
                    let shift = part as u32 * 32;
                    let (a, b) = (two!(words[step].0, shift), two!(words[step].1, shift));
                    let (c, d) = (two!(words[step].2, shift), two!(words[step].3, shift));
                    let pair = convert::cvt_bf16x2_f32(mixed!(by, a.0, b.0, c.0, d.0), mixed!(by, a.1, b.1, c.1, d.1));
                    let (x, y) = convert::cvt_f32x2_bf16x2(pair);
                    sum += x as f64 * x as f64 + y as f64 * y as f64;
                    mixed |= (pair as u128) << shift;
                }
                unsafe { MIXED[at] = mixed };
            }
        }
        add_down!(shuffle_down_f64, sum);
        if thread % 32 == 0 {
            unsafe { PARTS[thread / 32] = sum };
        }
        thread::sync_threads();
        if thread == 0 {
            unsafe {
                let sum = PARTS[0] + PARTS[1] + PARTS[2] + PARTS[3] + PARTS[4] + PARTS[5] + PARTS[6] + PARTS[7];
                INVERSE[0] = (1.0 / (sum / 5120.0 + epsilon as f64).sqrt()) as f32;
            }
        }
        thread::sync_threads();
        let scale_by = unsafe { INVERSE[0] };

        #[unroll]
        for step in 0..EACH {
            let at = step * 256 + thread;
            let value = unsafe { *(&raw const MIXED as *const u16).add(at) };
            let bits = narrow!(weights[step] * (wide!(value) * scale_by));
            put!(out, row * HIDDEN + at, bits);
            let value = wide!(bits);
            let scale = scale_for(largest!(value.abs(), 16 8 4 2 1));
            let scaled = (value * inverse(scale)).min(448.0).max(-448.0);
            put!(codes, row * HIDDEN + at, convert::cvt_rn_satfinite_e4m3x2_f32(scaled, scaled) as u8);
            if thread % 32 == 0 {
                put!(scales, row * 160 + step * 8 + thread / 32, scale as u8);
            }
        }
    }

    /// `rt_glp_pp_post_update_fold_kernel` (src/runtime/05b_glp_fused.cuh:271): a row's streams after both halves of a
    /// layer, attention and experts, without their mean's part along `direction`. The experts' output comes
    /// in bands of `tiles` times 256 columns with `stride` rows each. A whole one is a band of 20 tiles.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        direction.len() == 5120, attention.len() * 4 == streams.len(), attention.len() == 1280 * first_post.len(),
        first_mix.len() == 4 * first_post.len(), post.len() == first_post.len(), mix.len() == first_mix.len(),
        tiles >= 1, experts.len() >= attention.len(), post.len() <= 4 * grid.x,
    ))]
    pub fn update_twice_and_fold(
        mut streams: DisjointSlice<u16>, attention: &[u16], first_post: &[f32], first_mix: &[f32], experts: &[u16],
        post: &[f32], mix: &[f32], direction: &[f32], alpha: f32, tiles: u32, stride: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row * 4 >= post.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let mut first = [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32); 4];
        let mut second = first;
        #[unroll]
        for to in 0..4 {
            let at = row * 16 + to;
            let by = first_post[row * 4 + to];
            first[to] = (first_mix[at], first_mix[at + 4], first_mix[at + 8], first_mix[at + 12], by);
            second[to] = (mix[at], mix[at + 4], mix[at + 8], mix[at + 12], post[row * 4 + to]);
        }
        let tiles = tiles as usize;
        let mut values = [[0.0f32; EACH]; 4];
        let mut along = [0.0f32; EACH];
        let mut sum = 0.0f32;
        #[unroll]
        for step in 0..EACH {
            let from = row * (4 * HIDDEN) + step * 256 + thread;
            let (a, b) = (wide!(take!(streams, from)), wide!(take!(streams, from + HIDDEN)));
            let (c, d) = (wide!(take!(streams, from + 2 * HIDDEN)), wide!(take!(streams, from + 3 * HIDDEN)));
            let sub = wide!(attention[row * HIDDEN + step * 256 + thread]);
            let mut half = [0.0f32; 4];
            #[unroll]
            for to in 0..4 {
                half[to] = wide!(narrow!(first[to].4.mul_add(sub, mixed!(first[to], a, b, c, d))));
            }
            let at = ((step / tiles * stride as usize + row) * tiles + step % tiles) * 256 + thread;
            let sub = wide!(experts[at]);
            #[unroll]
            for to in 0..4 {
                let whole = mixed!(second[to], half[0], half[1], half[2], half[3]);
                values[to][step] = wide!(narrow!(second[to].4.mul_add(sub, whole)));
            }
            along[step] = direction[step * 256 + thread];
            let mean = 0.25 * (values[0][step] + values[1][step] + values[2][step] + values[3][step]);
            sum = mean.mul_add(along[step], sum);
        }
        let scale = if alpha != 0.0 { -alpha * block_sum!(sum, thread) } else { 0.0 };
        #[unroll]
        for step in 0..EACH {
            #[unroll]
            for to in 0..4 {
                let value = values[to][step];
                let value = if scale == 0.0 { value } else { scale.mul_add(along[step], value) };
                put!(streams, row * (4 * HIDDEN) + to * HIDDEN + step * 256 + thread, narrow!(value));
            }
        }
    }
}
