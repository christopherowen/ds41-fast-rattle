//! Dense layers on the tensor cores. The paths and lines are those of ds41-fast's src/runtime.

use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::{DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, wmma};
use ds41_common::{Grid, put};

/// A sum as it goes to memory.
macro_rules! store {
    (plain, $value:expr) => {
        $value
    };
    (bf16, $value:expr) => {
        convert::f32_to_bf16_rne($value)
    };
}

/// Asks for 32 inner elements of some rows of `$from`, 8 at a time, or puts zeros for a row past the end.
macro_rules! ask {
    ($to:ident, $half:expr, $rows:expr, $passes:expr, $threads:expr, $thread:ident, $from:ident, $first:expr, $end:expr, $k:expr, $step:expr) => {
        let mut pass = 0usize;
        while pass < $passes {
            let at = pass * $threads + $thread;
            if at < 4 * $rows {
                let to = $half * (20 * $rows) + at / 4 * 20 + at % 4 * 4;
                let row = $first + at / 4;
                if row < $end {
                    unsafe { cp_async_cg_16(&raw mut $to[to], &$from[row * ($k / 2) + $step * 16 + at % 4 * 4]) };
                } else {
                    unsafe {
                        $to[to] = 0;
                        $to[to + 1] = 0;
                        $to[to + 2] = 0;
                        $to[to + 3] = 0;
                    }
                }
            }
            pass += 1;
        }
    };
}

/// `rt_linear_bf16_mma_smallm_kernel` (08_linear_bf16.cuh:32): up to 16 rows of `x` times columns `w`, 32 of the
/// inner elements at a time, and then times `scale` or, where there are any, the scale of the row. `X` and `W` have two
/// halves, and the kernel fills one while it multiplies the other.
macro_rules! small_batch {
    ($name:ident, $out:ty, $threads:literal, $columns:literal, $k:literal, $x_passes:literal, $w_passes:literal, $of:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                2 * x.len() == $k * m, 2 * w.len() == $k * n, y.len() == m * n,
            ))]
            pub fn $name(x: &[u32], w: &[u32], mut y: DisjointSlice<$out, Grid>, scales: &[f32], m: u32, n: u32, scale: f32) {
                static mut X: SharedArray<u32, 640, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 40 * $columns }, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let first_row = thread::blockIdx_y() as usize * 16;
                let first_column = thread::blockIdx_x() as usize * $columns;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let mut sums = [0.0f32; 4];
                ask!(X, 0, 16, $x_passes, $threads, thread, x, first_row, m, $k, 0);
                ask!(W, 0, $columns, $w_passes, $threads, thread, w, first_column, n, $k, 0);
                unsafe { cp_async_commit_group() };
                unsafe { cp_async_wait_all() };
                thread::sync_threads();
                let mut step = 0usize;
                while step < $k / 32 {
                    let next = step + 1;
                    if next < $k / 32 {
                        ask!(X, next % 2, 16, $x_passes, $threads, thread, x, first_row, m, $k, next);
                        ask!(W, next % 2, $columns, $w_passes, $threads, thread, w, first_column, n, $k, next);
                        unsafe { cp_async_commit_group() };
                    }
                    let a = step % 2 * 320 + g * 20 + t;
                    let b = step % 2 * (20 * $columns) + (warp * 8 + g) * 20 + t;
                    sums = unsafe { wmma::mma_m16n8k16_f32_bf16(
                        sums, [X[a], X[a + 160], X[a + 4], X[a + 164]], [W[b], W[b + 4]],
                    ) };
                    sums = unsafe { wmma::mma_m16n8k16_f32_bf16(
                        sums, [X[a + 8], X[a + 168], X[a + 12], X[a + 172]], [W[b + 8], W[b + 12]],
                    ) };
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                    step = next;
                }
                let column = first_column + warp * 8 + t * 2;
                let row = first_row + g;
                let by = if row < scales.len() { scales[row] } else { scale };
                if row < m && column < n {
                    put!(y, row * n + column, store!($of, sums[0] * by));
                }
                if row < m && column + 1 < n {
                    put!(y, row * n + column + 1, store!($of, sums[1] * by));
                }
                let row = row + 8;
                let by = if row < scales.len() { scales[row] } else { scale };
                if row < m && column < n {
                    put!(y, row * n + column, store!($of, sums[2] * by));
                }
                if row < m && column + 1 < n {
                    put!(y, row * n + column + 1, store!($of, sums[3] * by));
                }
            }
        }
    };
}
small_batch!(linear_small, f32, 256, 64, 5120, 1, 1, plain);
small_batch!(linear_small_bf16, u16, 256, 64, 5120, 1, 1, bf16);
small_batch!(linear_one_warp, f32, 32, 8, 20480, 2, 1, plain);
