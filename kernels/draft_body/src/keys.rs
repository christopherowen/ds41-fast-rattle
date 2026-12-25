//! The drafter's keys, which are its values too: their norm, their rotation by position, and the rounding to e4m3.
//! And the model's last layers as the drafter's input. The paths and lines are those of ds41-fast.

use crate::parts::{e4m3x2, largest, of_scale, scale_for, sin_cos, through_e4m3};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{HIDDEN, difference, inverse, put};

/// The size of a head, and of a key.
const HEAD: usize = 512;
/// Positions in a slot's window.
const WINDOW: usize = 128;

/// Norms, rotates and rounds one key in a block of 256 threads. `$get` reads an element of it, and `$set` takes an
/// element of the result, 32 of which share a scale.
macro_rules! key {
    ($thread:ident, $position:expr, $wide:ident, $narrow:ident, $turns:ident, $epsilon:ident,
     |$from:ident| $get:expr, |$to:ident, $value:ident| $set:expr) => {{
        static mut KEY: SharedArray<u16, 512, 16> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f64, 256> = SharedArray::UNINIT;
        let $from = $thread;
        let a = convert::bf16_to_f32($get);
        let $from = $thread + 256;
        let b = convert::bf16_to_f32($get);
        let squares = (a as f64).mul_add(a as f64, b as f64 * b as f64);
        let sum = unsafe { block_sum!(SQUARES, squares, $thread, warp::shuffle_down_f64, warp::shuffle_f64) };
        let by = (1.0 / sum.mul_add(1.0 / HEAD as f64, $epsilon as f64).sqrt()) as f32;
        unsafe {
            KEY[$thread] = convert::f32_to_bf16_rne(a * by * dense!($wide, $narrow, $thread));
            KEY[$thread + 256] = convert::f32_to_bf16_rne(b * by * dense!($wide, $narrow, $thread + 256));
        }
        thread::sync_threads();
        if $thread < 32 {
            let (sine, cosine) = sin_cos($position as f32 * $turns[$thread]);
            let at = HEAD - 64 + 2 * $thread;
            let (x, y) = unsafe { (convert::bf16_to_f32(KEY[at]), convert::bf16_to_f32(KEY[at + 1])) };
            unsafe {
                KEY[at] = convert::f32_to_bf16_rne(difference!(x, cosine, y, sine));
                KEY[at + 1] = convert::f32_to_bf16_rne(x.mul_add(sine, y * cosine));
            }
        }
        thread::sync_threads();
        let mut pass = 0usize;
        while pass < 2 {
            let $to = pass * 256 + $thread;
            let value = convert::bf16_to_f32(unsafe { KEY[$to] });
            let scale = scale_for(largest(value));
            let $value = convert::f32_to_bf16_rne(through_e4m3(value, of_scale(scale), inverse(scale)));
            $set;
            pass += 1;
        }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_dspark_kv_norm_rope_qdq_scatter_kernel` (src/runtime/18_dspark_kernels.cuh:425) without a window: norms,
    /// rotates and rounds each key where it is. The norm's weights are `wide` or `narrow`, and the other is empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        keys.len() == 512 * positions.len(), positions.len() <= grid.x,
    ))]
    pub fn finish_draft_keys(
        mut keys: DisjointSlice<u16>, wide: &[f32], narrow: &[u16], positions: &[i32], turns: &[f32], epsilon: f32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if row >= positions.len() {
            return;
        }
        assert!((row + 1) * HEAD <= keys.len());
        key!(thread, positions[row], wide, narrow, turns, epsilon,
            |at| unsafe { *keys.get_unchecked_mut(row * HEAD + at) },
            |at, value| put!(keys, row * HEAD + at, value));
    }

    /// `rt_dspark_kv_norm_rope_qdq_scatter_kernel` (src/runtime/18_dspark_kernels.cuh:425) with a window, and
    /// `dspark_kv_norm_rope_qdq_scatter_pred_kernel` (include/ds41_dspark_fast_body.cuh:363): puts each key into the
    /// window of its slot, at the place of its position. A row without a slot has a negative one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        keys.len() == 512 * positions.len(), slots.len() == positions.len(), positions.len() <= grid.x,
    ))]
    pub fn keys_to_window(
        keys: &[u16], wide: &[f32], narrow: &[u16], positions: &[i32], turns: &[f32], slots: &[i32],
        mut windows: DisjointSlice<u16>, epsilon: f32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if row >= positions.len() || slots[row] < 0 {
            return;
        }
        let to = (slots[row] as usize * WINDOW + (positions[row] as usize & (WINDOW - 1))) * HEAD;
        key!(thread, positions[row], wide, narrow, turns, epsilon, |at| keys[row * HEAD + at],
            |at, value| put!(windows, to + at, value));
    }

    /// `dspark_dedup_kv_norm_rope_qdq_kernel` (include/ds41_dspark_body_opt.cuh:326): the keys of all rows of the
    /// drafts, from one row for each draft's first token and one for the noise that all other rows have.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        positions.len() == drafts * length, full.len() == 512 * positions.len(), positions.len() <= grid.x,
    ))]
    pub fn spread_keys(
        keys: &[u16], wide: &[f32], narrow: &[u16], positions: &[i32], turns: &[f32], mut full: DisjointSlice<u16>,
        drafts: u32, length: u32, epsilon: f32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x();
        let thread = thread::threadIdx_x() as usize;
        if row as usize >= positions.len() || length == 0 {
            return;
        }
        let from = if row % length == 0 { row / length } else { drafts } as usize;
        let row = row as usize;
        key!(thread, positions[row], wide, narrow, turns, epsilon, |at| keys[from * HEAD + at],
            |at, value| put!(full, row * HEAD + at, value));
    }

    /// `dspark_main_norm_quant_5120_kernel` (include/ds41_dspark_fast_body.cuh:289): the norm of a row, and its e4m3
    /// codes with a scale for each 32 of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == 32 * scales.len(), codes.len() == 8 * scales.len(), scales.len() <= 160 * grid.x,
    ))]
    pub fn norm_and_quantize(
        rows: &[u16], wide: &[f32], narrow: &[u16], mut codes: DisjointSlice<u32>, mut scales: DisjointSlice<u8>,
        epsilon: f32,
    ) {
        static mut ROW: SharedArray<u16, 5120, 16> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if row * (HIDDEN / 32) >= scales.len() {
            return;
        }
        let mut squares = 0.0f64;
        let mut turn = 0usize;
        while turn < HIDDEN / 256 {
            let at = turn * 256 + thread;
            let bits = rows[row * HIDDEN + at];
            unsafe { ROW[at] = bits };
            let value = convert::bf16_to_f32(bits) as f64;
            squares = value.mul_add(value, squares);
            turn += 1;
        }
        let sum = unsafe { block_sum!(SQUARES, squares, thread, warp::shuffle_down_f64, warp::shuffle_f64) };
        let by = (1.0 / (sum / HIDDEN as f64 + epsilon as f64).sqrt()) as f32;
        let mut turn = 0usize;
        while turn < HIDDEN / 256 {
            let at = turn * 256 + thread;
            let value = convert::bf16_to_f32(unsafe { ROW[at] }) * by;
            unsafe { ROW[at] = convert::f32_to_bf16_rne(value * dense!(wide, narrow, at)) };
            turn += 1;
        }
        thread::sync_threads();
        // Eight threads share a scale, and each has four values.
        let mut turn = 0usize;
        while turn < 5 {
            let group = turn * 32 + thread / 8;
            let word = group * 8 + thread % 8;
            let at = word * 4;
            let (a, b, c, d) = unsafe {
                (
                    convert::bf16_to_f32(ROW[at]), convert::bf16_to_f32(ROW[at + 1]),
                    convert::bf16_to_f32(ROW[at + 2]), convert::bf16_to_f32(ROW[at + 3]),
                )
            };
            let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
            most = most.max(warp::shuffle_xor_f32(most, 4));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            let scale = scale_for(most);
            let by = inverse(scale);
            put!(codes, row * (HIDDEN / 4) + word, e4m3x2(a, b, by) | e4m3x2(c, d, by) << 16);
            if thread % 8 == 0 {
                put!(scales, row * (HIDDEN / 32) + group, scale as u8);
            }
            turn += 1;
        }
    }
}
