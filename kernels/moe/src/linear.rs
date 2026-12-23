//! Dense layers with weights of bf16. The paths and lines are those of ds41-fast's src/runtime.
//!
//! All launches have rows of 5120. The kinds of result are
//! - `plain`: the sum times `scale`,
//! - `chance`: the root of the sum's softplus, which is the router's score,
//! - `index`: the sum rounded to bf16, over 64.

use crate::{ask, each};
use crate::tools::{evict_first, load_16, words};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{HIDDEN, put};

/// 16 bytes at a time in a row.
const ROW: usize = HIDDEN / 8;

macro_rules! result {
    (plain, $value:expr, $scale:ident) => {
        $value * $scale
    };
    (chance, $value:expr, $scale:ident) => {{
        let _ = $scale;
        let value: f32 = $value;
        (if value > 20.0 { value } else { value.exp().ln_1p() }).sqrt()
    }};
    (index, $value:expr, $scale:ident) => {{
        let _ = $scale;
        convert::bf16_to_f32(convert::f32_to_bf16_rne($value)) * (1.0 / 64.0)
    }};
}

/// A result as it goes to memory.
macro_rules! store {
    (f32, $value:expr) => {
        $value
    };
    (u16, $value:expr) => {
        convert::f32_to_bf16_rne($value)
    };
}

/// Asks for 64 bytes of some rows of `$from`, or puts zeros for a row past the end. The tile's first bytes are at
/// `$start`, and a row of `$from` has `$stride` times 16 bytes. A row takes 80 bytes of shared memory, so that the
/// lanes of a warp read from different banks.
#[macro_export]
macro_rules! ask {
    ($to:ident, $half:expr, $rows:expr, $threads:expr, $thread:ident, $from:ident[$start:expr; $stride:expr], $first:expr, $end:expr) => {
        let mut at = $thread;
        while at < 4 * $rows {
            let to = $half * (20 * $rows) + at / 4 * 20 + at % 4 * 4;
            unsafe {
                if $first + at / 4 < $end {
                    let from = &raw const $from[$start + at / 4 * $stride + at % 4] as *const u32;
                    cuda_device::async_copy::cp_async_cg_16(&raw mut $to[to], from);
                } else {
                    *(&raw mut $to[to] as *mut u128) = 0;
                }
            }
            at += $threads;
        }
    };
}

/// A block of one warp only has to wait for its own lanes.
macro_rules! meet {
    (32) => {
        warp::sync_mask(u32::MAX)
    };
    ($threads:literal) => {
        thread::sync_threads()
    };
}

/// Writes a lane's four sums of a tile of 16 rows and 8 columns.
macro_rules! keep {
    ($y:ident, $sums:expr, $row:expr, $column:expr, $m:ident, $n:ident, $scale:ident, $kind:ident, $out:tt) => {
        let (sums, row, column): ([f32; 4], usize, usize) = ($sums, $row, $column);
        if row < $m && column < $n {
            put!($y, row * $n + column, store!($out, result!($kind, sums[0], $scale)));
        }
        if row < $m && column + 1 < $n {
            put!($y, row * $n + column + 1, store!($out, result!($kind, sums[1], $scale)));
        }
        if row + 8 < $m && column < $n {
            put!($y, (row + 8) * $n + column, store!($out, result!($kind, sums[2], $scale)));
        }
        if row + 8 < $m && column + 1 < $n {
            put!($y, (row + 8) * $n + column + 1, store!($out, result!($kind, sums[3], $scale)));
        }
    };
}

/// `rt_linear_bf16_mma_smallm_kernel` (08_linear_bf16.cuh:32) and `rt_linear_bf16_mma_large_kernel` (:296): rows of `x`
/// times columns `w`, 32 of the inner elements at a time. A block has `$rows` x `$columns` of the result, and each of
/// its warps `$down` x `$across` tiles of 16 x 8. `X` and `W` have two halves, and the kernel fills one while it
/// multiplies the other.
macro_rules! multiply {
    ($name:ident, $kind:ident, $out:tt, $threads:tt, $rows:literal x $columns:literal, warps $wide:literal, $down:tt x $across:tt) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 640 * m, w.len() == 640 * n, y.len() == m * n,
            ))]
            pub fn $name(x: &[u128], w: &[u128], mut y: DisjointSlice<$out>, m: u32, n: u32, scale: f32) {
                static mut X: SharedArray<u32, { 40 * $rows }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 40 * $columns }, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first_column = thread::blockIdx_x() as usize * $columns;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let top = warp / $wide * ($rows / ($threads / 32 / $wide));
                let left = warp % $wide * ($columns / $wide);
                let mut sums = [[[0.0f32; 4]; multiply!(@count $across)]; multiply!(@count $down)];
                ask!(X, 0, $rows, $threads, thread, x[first_row * ROW; ROW], first_row, m);
                ask!(W, 0, $columns, $threads, thread, w[first_column * ROW; ROW], first_column, n);
                unsafe { cp_async_commit_group() };
                unsafe { cp_async_wait_all() };
                meet!($threads);
                let mut step = 0usize;
                while step < HIDDEN / 32 {
                    let next = step + 1;
                    if next < HIDDEN / 32 {
                        let at = first_row * ROW + next * 4;
                        ask!(X, next % 2, $rows, $threads, thread, x[at; ROW], first_row, m);
                        let at = first_column * ROW + next * 4;
                        ask!(W, next % 2, $columns, $threads, thread, w[at; ROW], first_column, n);
                        unsafe { cp_async_commit_group() };
                    }
                    each!(HALF in [0 1] {
                        let a = step % 2 * (20 * $rows) + (top + g) * 20 + t + HALF * 8;
                        let b = step % 2 * (20 * $columns) + (left + g) * 20 + t + HALF * 8;
                        let mut of_x = [[0u32; 4]; multiply!(@count $down)];
                        each!(I in $down {
                            let a = a + I * 320;
                            of_x[I] = unsafe { [X[a], X[a + 160], X[a + 4], X[a + 164]] };
                        });
                        each!(J in $across {
                            let b = b + J * 160;
                            let of_w = unsafe { [W[b], W[b + 4]] };
                            each!(I in $down {
                                sums[I][J] = unsafe { wmma::mma_m16n8k16_f32_bf16(sums[I][J], of_x[I], of_w) };
                            });
                        });
                    });
                    if next < HIDDEN / 32 {
                        unsafe { cp_async_wait_all() };
                        meet!($threads);
                    }
                    step = next;
                }
                each!(I in $down {
                    each!(J in $across {
                        keep!(y, sums[I][J], first_row + top + I * 16 + g, first_column + left + J * 8 + t * 2,
                            m, n, scale, $kind, $out);
                    });
                });
            }
        }
    };
    (@count [$($n:literal)*]) => {
        <[()]>::len(&[$(multiply!(@unit $n)),*])
    };
    (@unit $n:literal) => {
        ()
    };
}
multiply!(linear_small, plain, f32, 256, 16 x 64, warps 8, [0] x [0]);
multiply!(linear_small_bf16, plain, u16, 256, 16 x 64, warps 8, [0] x [0]);
multiply!(linear_small_chance, chance, f32, 256, 16 x 64, warps 8, [0] x [0]);
multiply!(linear_one_warp, plain, f32, 32, 16 x 8, warps 1, [0] x [0]);
multiply!(linear_one_warp_bf16, plain, u16, 32, 16 x 8, warps 1, [0] x [0]);
multiply!(linear_one_warp_chance, chance, f32, 32, 16 x 8, warps 1, [0] x [0]);
multiply!(linear_32x32, plain, f32, 256, 32 x 32, warps 4, [0] x [0]);
multiply!(linear_32x32_bf16, plain, u16, 256, 32 x 32, warps 4, [0] x [0]);
multiply!(linear_32x32_chance, chance, f32, 256, 32 x 32, warps 4, [0] x [0]);
multiply!(linear_32x32_index, index, f32, 256, 32 x 32, warps 4, [0] x [0]);
multiply!(linear_64x128, plain, f32, 256, 64 x 128, warps 2, [0] x [0 1 2 3 4 5 6 7]);
multiply!(linear_64x128_bf16, plain, u16, 256, 64 x 128, warps 2, [0] x [0 1 2 3 4 5 6 7]);
multiply!(linear_64x128_chance, chance, f32, 256, 64 x 128, warps 2, [0] x [0 1 2 3 4 5 6 7]);
multiply!(linear_128x128, plain, f32, 256, 128 x 128, warps 2, [0 1] x [0 1 2 3 4 5 6 7]);
multiply!(linear_128x128_bf16, plain, u16, 256, 128 x 128, warps 2, [0 1] x [0 1 2 3 4 5 6 7]);
multiply!(linear_128x128_chance, chance, f32, 256, 128 x 128, warps 2, [0 1] x [0 1 2 3 4 5 6 7]);

/// Adds the products of 8 pairs of bf16 numbers to a sum, in the order of the C++.
#[inline(always)]
pub fn add_eight(mut sum: f32, x: [u32; 4], w: [u32; 4]) -> f32 {
    let mut at = 0usize;
    while at < 4 {
        let (x0, x1) = convert::cvt_f32x2_bf16x2(x[at]);
        let (w0, w1) = convert::cvt_f32x2_bf16x2(w[at]);
        sum = x0.mul_add(w0, x1.mul_add(w1, sum));
        at += 1;
    }
    sum
}

/// Adds the sums of a warp, in the order of the C++. The first lane has the result.
#[inline(always)]
pub fn total(mut sum: f32) -> f32 {
    sum += warp::shuffle_down_f32(sum, 16);
    sum += warp::shuffle_down_f32(sum, 8);
    sum += warp::shuffle_down_f32(sum, 4);
    sum += warp::shuffle_down_f32(sum, 2);
    sum + warp::shuffle_down_f32(sum, 1)
}

/// `rt_linear_bf16_gemv_multi_kernel` (08_linear_bf16.cuh:541): up to `$most` rows of `x` times a column of `w` in each
/// warp, which reads the column once. The next 16 bytes of the column are on their way while a lane adds. The C++ has
/// variants for just 1 and 6 rows, where `$exact` saves the comparison.
macro_rules! column {
    ($name:ident, $kind:ident, $out:tt, $most:literal, $exact:literal, $rows:tt) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 640 * m, w.len() == 640 * n, y.len() == m * n,
            ))]
            pub fn $name(x: &[u128], w: &[u128], mut y: DisjointSlice<$out>, m: u32, n: u32, scale: f32) {
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let column = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if column >= n {
                    return;
                }
                let lane = thread::threadIdx_x() as usize;
                let policy = evict_first();
                let mut sums = [0.0f32; $most];
                let mut of_w = load_16(&w[column * ROW + lane], policy);
                let mut at = lane;
                while at < ROW {
                    let next = if at + 32 < ROW { load_16(&w[column * ROW + at + 32], policy) } else { [0; 4] };
                    each!(I in $rows {
                        if $exact || I < m {
                            sums[I] = add_eight(sums[I], words(x[I * ROW + at]), of_w);
                        }
                    });
                    of_w = next;
                    at += 32;
                }
                each!(I in $rows {
                    if $exact || I < m {
                        let sum = total(sums[I]);
                        if lane == 0 {
                            put!(y, I * n + column, store!($out, result!($kind, sum, scale)));
                        }
                    }
                });
            }
        }
    };
}
column!(linear_row, plain, f32, 1, true, [0]);
column!(linear_row_bf16, plain, u16, 1, true, [0]);
column!(linear_row_chance, chance, f32, 1, true, [0]);
column!(linear_4_rows, plain, f32, 4, false, [0 1 2 3]);
column!(linear_4_rows_bf16, plain, u16, 4, false, [0 1 2 3]);
column!(linear_4_rows_chance, chance, f32, 4, false, [0 1 2 3]);
column!(linear_6_rows, plain, f32, 6, true, [0 1 2 3 4 5]);
column!(linear_6_rows_bf16, plain, u16, 6, true, [0 1 2 3 4 5]);
column!(linear_6_rows_chance, chance, f32, 6, true, [0 1 2 3 4 5]);
column!(linear_8_rows, plain, f32, 8, false, [0 1 2 3 4 5 6 7]);
column!(linear_8_rows_bf16, plain, u16, 8, false, [0 1 2 3 4 5 6 7]);
column!(linear_8_rows_chance, chance, f32, 8, false, [0 1 2 3 4 5 6 7]);

/// `rt_linear_dense_kernel` (08_linear_bf16.cuh:453): a row of `x` times a column of `w` in each warp. It serves weights
/// of f32 in `w_f32`, or fewer than 8 columns of bf16 in `w`; the other slice is empty.
macro_rules! any {
    ($name:ident, $out:tt) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 640 * m, y.len() == m * n,
            ))]
            pub fn $name(x: &[u128], w: &[u128], w_f32: &[f32], mut y: DisjointSlice<$out>, m: u32, n: u32, scale: f32) {
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let row = thread::blockIdx_y() as usize;
                let column = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if row >= m || column >= n {
                    return;
                }
                let lane = thread::threadIdx_x() as usize;
                let mut sum = 0.0f32;
                if w.len() > 0 {
                    let mut at = lane;
                    while at < ROW {
                        sum = add_eight(sum, words(x[row * ROW + at]), words(w[column * ROW + at]));
                        at += 32;
                    }
                } else {
                    let mut at = lane;
                    while at < HIDDEN {
                        let of_x = (words(x[row * ROW + at / 8])[at % 8 / 2] >> (at % 2 * 16)) as u16;
                        sum = convert::bf16_to_f32(of_x).mul_add(w_f32[column * HIDDEN + at], sum);
                        at += 32;
                    }
                }
                let sum = total(sum) * scale;
                if lane == 0 {
                    put!(y, row * n + column, store!($out, sum));
                }
            }
        }
    };
}
any!(linear_any, f32);
any!(linear_any_bf16, u16);
