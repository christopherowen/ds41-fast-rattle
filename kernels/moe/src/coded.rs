//! Dense layers with e4m3 on both sides. 32 elements of a row share a ue8m0 scale, and 32 rows of the weights share
//! theirs. The paths and lines are those of ds41-fast's src/runtime.
//!
//! A row is counted in these blocks of 32. A launch may multiply several groups at once, which have a grid
//! of blocks each, one below the other: `x_group` blocks on in a row of `x`, `w_group` rows on in `w`, and `y_group`
//! elements on in a row of the result.
//! Every launch has a multiple of 32 columns and 64 inner elements, so the parts of the C++ for others are left out.

// A variant of a macro need not use all that the macro has.
#![allow(unused_mut, unused_variables)]

use crate::linear::total;
use crate::tools::{
    code, copy_16, evict_first, evict_last, load_16, mma_codes, of_codes, of_scale, scale_for, store_16, store_16_cg,
    tile_and_group, words,
};
use crate::{ask, each};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{Grid, inverse, put};

/// A result as it goes to memory.
macro_rules! store {
    (f32, $value:expr) => {
        $value
    };
    (u16, $value:expr) => {
        convert::f32_to_bf16_rne($value)
    };
}

/// Adds the products of 16 pairs of codes one after another.
#[inline(always)]
fn add_sixteen(mut sum: f32, x: [u32; 4], w: [u32; 4]) -> f32 {
    let mut at = 0usize;
    while at < 4 {
        let (x0, x1) = of_codes(x[at] as u16);
        let (w0, w1) = of_codes(w[at] as u16);
        let (x2, x3) = of_codes((x[at] >> 16) as u16);
        let (w2, w3) = of_codes((w[at] >> 16) as u16);
        sum = x3.mul_add(w3, x2.mul_add(w2, x1.mul_add(w1, x0.mul_add(w0, sum))));
        at += 1;
    }
    sum
}

/// The sum of the products of 16 pairs of codes, in the order of the C++'s kernel for several rows.
#[inline(always)]
fn dot_sixteen(x: [u32; 4], w: [u32; 4]) -> f32 {
    let mut sum = 0.0f32;
    let mut at = 0usize;
    while at < 4 {
        let (x0, x1) = of_codes(x[at] as u16);
        let (w0, w1) = of_codes(w[at] as u16);
        sum = x0.mul_add(w0, if at == 0 { x1 * w1 } else { x1.mul_add(w1, sum) });
        let (x2, x3) = of_codes((x[at] >> 16) as u16);
        let (w2, w3) = of_codes((w[at] >> 16) as u16);
        sum = x2.mul_add(w2, x3.mul_add(w3, sum));
        at += 1;
    }
    sum
}

/// `rt_linear_mxfp8_gemv_kernel` (07_linear_mxfp8.cuh:11): a row of `x` times a column of `w` in each warp, for sizes
/// that the other kernels do not take.
macro_rules! one {
    ($name:ident, $out:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(), y.len() == m * n,
                n <= 4 * grid.x, m <= grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8], mut y: DisjointSlice<$out, Grid>, m: u32,
                n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32,
            ) {
                let _ = launch;
                let (m, n, k) = (m as usize, n as usize, k as usize);
                let row = thread::blockIdx_y() as usize;
                let column = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if row >= m || column >= n {
                    return;
                }
                let lane = thread::threadIdx_x() as usize;
                let of_w = w_row as usize + column;
                let of_x = row * k;
                let scales = of_w / 32 * w_columns as usize + w_column as usize;
                let of_w = of_w * w_columns as usize + w_column as usize;
                let mut sum = 0.0f32;
                let mut at = lane;
                while at < k {
                    let scale = of_scale(x_scale[of_x + at] as u32) * of_scale(w_scale[scales + at] as u32);
                    let low = add_sixteen(0.0, words(x[(of_x + at) * 2]), words(w[(of_w + at) * 2]));
                    let all = add_sixteen(low, words(x[(of_x + at) * 2 + 1]), words(w[(of_w + at) * 2 + 1]));
                    sum = all.mul_add(scale, sum);
                    at += 32;
                }
                let sum = total(sum);
                if lane == 0 {
                    put!(y, row * n + column, store!($out, sum));
                }
            }
        }
    };
}
one!(coded_one, f32);
one!(coded_one_bf16, u16);

/// `rt_linear_mxfp8_gemv_multi_kernel` (07_linear_mxfp8.cuh:77): up to `$most` rows of `x` times a column of `w` in
/// each warp, which reads the column once.
macro_rules! column {
    ($name:ident, $out:tt, $most:literal, $rows:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            // No grid in the contract for the groups: each has one row of blocks, and only the launch says how many.
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(), n <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8], mut y: DisjointSlice<$out, Grid>, m: u32,
                n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32,
            ) {
                let _ = launch;
                let (m, n, k) = (m as usize, n as usize, k as usize);
                let group = thread::blockIdx_y() as usize;
                let column = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if column >= n {
                    return;
                }
                let lane = thread::threadIdx_x() as usize;
                let half = lane % 2;
                let of_x = group * x_group as usize;
                let of_w = w_row as usize + group * w_group as usize + column;
                let scales = of_w / 32 * w_columns as usize + w_column as usize;
                let of_w = of_w * w_columns as usize + w_column as usize;
                let policy = evict_first();
                let mut sums = [0.0f32; $most];
                let mut at = lane / 2;
                while at < k {
                    let column = load_16(&w[(of_w + at) * 2 + half], policy);
                    let scale = of_scale(w_scale[scales + at] as u32);
                    each!(I in $rows {
                        if I < m {
                            let at = of_x + I * x_stride as usize + at;
                            let row = words(x[at * 2 + half]);
                            sums[I] = dot_sixteen(row, column).mul_add(scale * of_scale(x_scale[at] as u32), sums[I]);
                        }
                    });
                    at += 16;
                }
                each!(I in $rows {
                    if I < m {
                        let sum = total(sums[I]);
                        if lane == 0 {
                            let at = I * y_stride as usize + group * y_group as usize + column;
                            put!(y, at, store!($out, sum));
                        }
                    }
                });
            }
        }
    };
}
column!(coded_row, f32, 1, [0]);
column!(coded_row_bf16, u16, 1, [0]);
column!(coded_4_rows, f32, 4, [0 1 2 3]);
column!(coded_4_rows_bf16, u16, 4, [0 1 2 3]);
column!(coded_8_rows, f32, 8, [0 1 2 3 4 5 6 7]);
column!(coded_8_rows_bf16, u16, 8, [0 1 2 3 4 5 6 7]);

/// Writes two neighbours of the result: as two numbers, or as one word with two of bf16.
macro_rules! pair {
    (f32, $y:ident, $at:expr, $a:expr, $b:expr) => {
        let at = $at;
        put!($y, at, $a);
        put!($y, at + 1, $b);
    };
    (u32, $y:ident, $at:expr, $a:expr, $b:expr) => {
        put!($y, $at / 2, convert::cvt_bf16x2_f32($a, $b))
    };
}

/// `rt_linear_mxfp8_mma_smallm_kernel` (07_linear_mxfp8.cuh:181): a tile of 16 rows and `$columns` columns, 64 of the
/// inner elements at a time. The shared memory has two halves, and the kernel fills one while it multiplies the other.
macro_rules! small {
    ($name:ident, $out:tt, $columns:literal, $across:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(), n <= $columns * grid.x, m <= 16 * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8], mut y: DisjointSlice<$out, Grid>, m: u32,
                n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32,
            ) {
                static mut X: SharedArray<u32, 640, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 40 * $columns }, 16> = SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u8, 64> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u8, { $columns / 8 }> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let (x_stride, w_columns) = (x_stride as usize, w_columns as usize);
                let (tile, group) = tile_and_group(m.div_ceil(16));
                let first_row = tile * 16;
                let first_column = thread::blockIdx_x() as usize * $columns;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let left = warp * ($columns / 4);
                let of_w = w_row as usize + group * w_group as usize;
                let x_first = first_row * x_stride + group * x_group as usize;
                let w_first = (of_w + first_column) * w_columns + w_column as usize;
                let mut sums = [[0.0f32; 4]; $columns / 32];
                macro_rules! fetch {
                    ($block:expr, $half:expr) => {
                        let (block, half): (usize, usize) = ($block, $half);
                        ask!(X, half, 16, 128, thread, x[(x_first + block) * 2; x_stride * 2], first_row, m);
                        ask!(W, half, $columns, 128, thread, w[(w_first + block) * 2; w_columns * 2], first_column, n);
                        if thread < 16 {
                            let (mut a, mut b) = (127, 127);
                            if first_row + thread < m {
                                let at = x_first + thread * x_stride + block;
                                (a, b) = (x_scale[at], x_scale[at + 1]);
                            }
                            unsafe {
                                X_SCALE[half * 32 + thread * 2] = a;
                                X_SCALE[half * 32 + thread * 2 + 1] = b;
                            }
                        }
                        if thread < $columns / 32 {
                            let (mut a, mut b) = (127, 127);
                            let column = first_column + thread * 32;
                            if column < n {
                                let at = (of_w + column) / 32 * w_columns + w_column as usize + block;
                                (a, b) = (w_scale[at], w_scale[at + 1]);
                            }
                            unsafe {
                                W_SCALE[half * ($columns / 16) + thread * 2] = a;
                                W_SCALE[half * ($columns / 16) + thread * 2 + 1] = b;
                            }
                        }
                        unsafe { cp_async_commit_group() };
                    };
                }
                let steps = k as usize / 2;
                if steps > 0 {
                    fetch!(0, 0);
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                }
                let mut step = 0usize;
                while step < steps {
                    let now = step % 2;
                    let next = step + 1;
                    if next < steps {
                        fetch!(next * 2, now ^ 1);
                    }
                    each!(K in [0 1] {
                        let a = now * 320 + g * 20 + t + K * 8;
                        let of_x = unsafe { [X[a], X[a + 160], X[a + 4], X[a + 164]] };
                        let row = if t % 2 == 1 { g + 8 } else { g };
                        let of_row = unsafe { X_SCALE[now * 32 + row * 2 + K] } as u32;
                        let of_column = unsafe { W_SCALE[now * ($columns / 16) + left / 32 * 2 + K] } as u32;
                        each!(J in $across {
                            let b = now * (20 * $columns) + (left + J * 8 + g) * 20 + t + K * 8;
                            let of_w = unsafe { [W[b], W[b + 4]] };
                            sums[J] = unsafe { mma_codes(sums[J], of_x, of_w, of_row, of_column) };
                        });
                    });
                    if next < steps {
                        unsafe { cp_async_wait_all() };
                        thread::sync_threads();
                    }
                    step = next;
                }
                each!(J in $across {
                    let column = first_column + left + J * 8 + t * 2;
                    if column < n {
                        let row = first_row + g;
                        let at = group * y_group as usize + column;
                        if row < m {
                            pair!($out, y, row * y_stride as usize + at, sums[J][0], sums[J][1]);
                        }
                        if row + 8 < m {
                            pair!($out, y, (row + 8) * y_stride as usize + at, sums[J][2], sums[J][3]);
                        }
                    }
                });
            }
        }
    };
}
small!(coded_16x32, f32, 32, [0]);
small!(coded_16x32_bf16, u32, 32, [0]);
small!(coded_16x64, f32, 64, [0 1]);
small!(coded_16x64_bf16, u32, 64, [0 1]);

/// How a copy to shared memory starts: with a policy where the tiles are large.
macro_rules! copy {
    (2, $to:expr, $from:expr, $policy:ident) => {
        cp_async_cg_16($to, $from as *const u128 as *const u32)
    };
    (3, $to:expr, $from:expr, $policy:ident) => {
        copy_16($to, $from, $policy)
    };
}

/// Asks for 64 bytes of some rows of `$from`, or puts zeros for a row past the end. The four parts of a row change
/// places from row to row, so that the lanes of a warp read from different banks.
macro_rules! ask_mixed {
    ($stages:tt, $to:ident, $base:expr, $rows:expr, $thread:ident, $from:ident[$start:expr; $stride:expr], $first:expr,
        $end:expr, $policy:ident) => {
        let mut at = $thread;
        while at < 4 * $rows {
            let row = at / 4;
            let to = $base + row * 16 + (at % 4 ^ row % 4) * 4;
            unsafe {
                if $first + row < $end {
                    copy!($stages, &raw mut $to[to], &$from[$start + row * $stride + at % 4], $policy);
                } else {
                    *(&raw mut $to[to] as *mut u128) = 0;
                }
            }
            at += 256;
        }
    };
}

/// Puts a tile's result into shared memory as bf16.
macro_rules! gather_bf16 {
    ($shared:ident, $sums:ident, $columns:literal, $down:tt x $across:tt,
        ($g:ident, $t:ident, $top:ident, $left:ident)) => {
        each!(I in $down {
            each!(J in $across {
                let at = ($top + I * 16 + $g) * ($columns / 2) + ($left + J * 8 + $t * 2) / 2;
                unsafe {
                    $shared[at] = convert::cvt_bf16x2_f32($sums[I][J][0], $sums[I][J][1]);
                    $shared[at + 4 * $columns] = convert::cvt_bf16x2_f32($sums[I][J][2], $sums[I][J][3]);
                }
            });
        });
        thread::sync_threads();
    };
}

/// An element of the result to write to. An index past the end stops the kernel.
macro_rules! slot {
    ($to:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at < $to.len());
        unsafe { $to.get_unchecked_mut(at) }
    }};
}

/// Writes a tile's result as bf16.
macro_rules! keep_bf16 {
    (
        $shared:ident, $sums:ident, $rows:literal x $columns:literal, $down:tt x $across:tt, $shape:ident,
        ($thread:ident, $warp:ident, $g:ident, $t:ident, $top:ident, $left:ident), ($y:ident), ()
    ) => {
        let (group, first_row, first_column, m, n, stride, y_group) = $shape;
        let policy = evict_first();
        gather_bf16!($shared, $sums, $columns, $down x $across, ($g, $t, $top, $left));
        let mut at = $thread;
        while at < $rows * ($columns / 8) {
            let row = first_row + at / ($columns / 8);
            let column = first_column + at % ($columns / 8) * 8;
            if row < m && column < n {
                let value = unsafe { *(&raw const $shared[at * 4] as *const u128) };
                let to = (row * stride + group * y_group + column) / 8;
                store_16(slot!($y, to), value, policy);
            }
            at += 256;
        }
    };
}

/// Writes a tile's result as f32. The shared memory only has room for half a tile at a time.
macro_rules! keep_f32 {
    (
        $shared:ident, $sums:ident, $rows:literal x $columns:literal, $down:tt x $across:tt, $shape:ident,
        ($thread:ident, $warp:ident, $g:ident, $t:ident, $top:ident, $left:ident), ($y:ident), ($last:ident)
    ) => {
        let (group, first_row, first_column, m, n, stride, y_group) = $shape;
        let policy = if $last { evict_last() } else { evict_first() };
        each!(HALF in [0 1] {
            if $warp / 4 == HALF {
                each!(I in $down {
                    each!(J in $across {
                        let row = $top % ($rows / 2) + I * 16 + $g;
                        let at = row * $columns + $left + J * 8 + $t * 2;
                        unsafe {
                            $shared[at] = $sums[I][J][0].to_bits();
                            $shared[at + 1] = $sums[I][J][1].to_bits();
                            $shared[at + 8 * $columns] = $sums[I][J][2].to_bits();
                            $shared[at + 8 * $columns + 1] = $sums[I][J][3].to_bits();
                        }
                    });
                });
            }
            thread::sync_threads();
            let mut at = $thread;
            while at < $rows / 2 * ($columns / 4) {
                let row = first_row + HALF * ($rows / 2) + at / ($columns / 4);
                let column = first_column + at % ($columns / 4) * 4;
                if row < m && column < n {
                    let value = unsafe { *(&raw const $shared[at * 4] as *const u128) };
                    store_16_cg(slot!($y, (row * stride + group * y_group + column) / 4), value, policy);
                }
                at += 256;
            }
            if HALF == 0 {
                thread::sync_threads();
            }
        });
    };
}

/// Writes a tile's result as e4m3 with a ue8m0 scale for 32 columns. 8 threads take 32 columns of a row.
macro_rules! keep_codes {
    (
        $shared:ident, $sums:ident, $rows:literal x $columns:literal, $down:tt x $across:tt, $shape:ident,
        ($thread:ident, $warp:ident, $g:ident, $t:ident, $top:ident, $left:ident), ($codes:ident, $scales:ident), ()
    ) => {
        let (group, first_row, first_column, m, n, stride, y_group) = $shape;
        gather_bf16!($shared, $sums, $columns, $down x $across, ($g, $t, $top, $left));
        let mut at = $thread / 8;
        while at < $rows * ($columns / 32) {
            let (row, part) = (at / ($columns / 32), at % ($columns / 32));
            let to = (first_row + row) * stride + group * y_group + first_column + part * 32;
            let inside = first_row + row < m && first_column + part * 32 < n;
            let mut four = [0.0f32; 4];
            if inside {
                let at = row * ($columns / 2) + part * 16 + $thread % 8 * 2;
                let (a, b) = convert::cvt_f32x2_bf16x2(unsafe { $shared[at] });
                let (c, d) = convert::cvt_f32x2_bf16x2(unsafe { $shared[at + 1] });
                four = [a, b, c, d];
            }
            let mut most = four[0].abs().max(four[1].abs()).max(four[2].abs().max(four[3].abs()));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 4));
            if inside {
                let scale = scale_for(most);
                let by = inverse(scale);
                let [a, b, c, d] = [code(four[0] * by), code(four[1] * by), code(four[2] * by), code(four[3] * by)];
                put!($codes, to / 4 + $thread % 8, a | b << 8 | c << 16 | d << 24);
                if $thread % 8 == 0 {
                    put!($scales, to / 32, scale as u8);
                }
            }
            at += 32;
        }
    };
}

/// `rt_linear_mxfp8_mma_tiled_kernel` (07_linear_mxfp8.cuh:701): a tile of `$rows` x `$columns`, 64 of the inner
/// elements at a time. The shared memory has room for `$stages` steps: the kernel multiplies one while the others
/// arrive. Then the tile's result takes the same memory, and `$keep` writes it out 16 bytes at a time.
macro_rules! tiled {
    (
        $name:ident, $rows:literal x $columns:literal, stages $stages:tt, $down:tt x $across:tt x $halves:tt,
        $keep:ident,
        ($($out:ident: $type:tt),*), ($($more:ident: $more_type:tt),*)
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(), n <= $columns * grid.x,
                m <= $rows * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8],
                $(mut $out: DisjointSlice<$type, Grid>,)* m: u32,
                n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32, $($more: $more_type),*
            ) {
                const W: usize = $stages * $rows * 16;
                static mut SHARED: SharedArray<u32, { $stages * ($rows + $columns) * 16 }, 16> = SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u16, { $stages * $rows }> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u16, { $stages * $columns / 32 }> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let (x_stride, w_columns) = (x_stride as usize, w_columns as usize);
                let tiles = m.div_ceil($rows);
                let (tile, group) = tile_and_group(tiles);

                // The blocks go down 8 rows of tiles before they go to the right.
                let across = thread::gridDim_x() as usize;
                let block = tile * across + thread::blockIdx_x() as usize;
                let band = block / (8 * across);
                let high = (tiles - band * 8).min(8);
                let rest = block - band * 8 * across;
                let first_row = (band * 8 + rest % high) * $rows;
                let first_column = rest / high * $columns;

                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let top = warp / 2 * ($rows / 4);
                let left = warp % 2 * ($columns / 2);
                let of_w = w_row as usize + group * w_group as usize;
                let x_first = first_row * x_stride + group * x_group as usize;
                let w_first = (of_w + first_column) * w_columns + w_column as usize;
                let policy = evict_last();
                let mut sums = [[[0.0f32; 4]; $columns / 16]; $rows / 64];
                macro_rules! fetch {
                    ($step:expr) => {
                        let (at, stage): (usize, usize) = ($step * 2, $step % $stages);
                        ask_mixed!($stages, SHARED, stage * ($rows * 16), $rows, thread,
                            x[(x_first + at) * 2; x_stride * 2], first_row, m, policy);
                        ask_mixed!($stages, SHARED, W + stage * ($columns * 16), $columns, thread,
                            w[(w_first + at) * 2; w_columns * 2], first_column, n, policy);
                        unsafe { cp_async_commit_group() };
                        if thread < $rows {
                            let mut both = 0x7F7F;
                            if first_row + thread < m {
                                let at = x_first + thread * x_stride + at;
                                both = x_scale[at] as u16 | (x_scale[at + 1] as u16) << 8;
                            }
                            unsafe { X_SCALE[stage * $rows + thread] = both };
                        }
                        if thread < $columns / 32 {
                            let mut both = 0x7F7F;
                            let column = first_column + thread * 32;
                            if column < n {
                                let at = (of_w + column) / 32 * w_columns + w_column as usize + at;
                                both = w_scale[at] as u16 | (w_scale[at + 1] as u16) << 8;
                            }
                            unsafe { W_SCALE[stage * ($columns / 32) + thread] = both };
                        }
                    };
                }
                let steps = k as usize / 2;
                if 0 < steps {
                    fetch!(0usize);
                }
                if $stages == 3 && 1 < steps {
                    fetch!(1usize);
                }
                let (x_lane, x_part) = (lane % 16, lane / 16);
                let (w_lane, w_part) = (lane / 16 * 8 + lane % 8, lane / 8 % 2);
                let mut step = 0usize;
                while step < steps {
                    let stage = step % $stages;
                    if step + ($stages - 1) < steps {
                        fetch!((step + ($stages - 1)));
                    }
                    unsafe {
                        if $stages == 3 && step + 2 < steps {
                            cp_async_wait_group(2);
                        } else if step + 1 < steps {
                            cp_async_wait_group(1);
                        } else {
                            cp_async_wait_all();
                        }
                    }
                    thread::sync_threads();
                    let mut of_rows = [0u32; $rows / 64];
                    each!(I in $down {
                        let row = top + I * 16 + if t % 2 == 1 { g + 8 } else { g };
                        of_rows[I] = unsafe { X_SCALE[stage * $rows + row] } as u32;
                    });
                    let at = stage * ($columns / 32) + left / 32;
                    let mut of_columns = [unsafe { W_SCALE[at] } as u32; 2];
                    if $columns == 128 {
                        of_columns[1] = unsafe { W_SCALE[at + $columns / 128] } as u32;
                    }
                    each!(K in [0 1] {
                        let mut of_x = [[0u32; 4]; $rows / 64];
                        each!(I in $down {
                            let row = top + I * 16 + x_lane;
                            let at = stage * ($rows * 16) + row * 16 + ((K * 2 + x_part) ^ row % 4) * 4;
                            of_x[I] = unsafe { wmma::ldmatrix_x4(&raw const SHARED[at]) };
                        });
                        // Two tiles of columns at a time, while the next two are on their way.
                        let row = left + w_lane;
                        let at = W + stage * ($columns * 16) + row * 16 + ((K * 2 + w_part) ^ row % 4) * 4;
                        let mut of_w = unsafe { wmma::ldmatrix_x4(&raw const SHARED[at]) };
                        each!(J in $halves {
                            let mut next = [0u32; 4];
                            if J + 1 < $columns / 32 {
                                next = unsafe { wmma::ldmatrix_x4(&raw const SHARED[at + (J + 1) * 256]) };
                            }
                            let of_column = of_columns[J / 2] >> (K * 8) & 0xFF;
                            each!(I in $down {
                                let of_row = of_rows[I] >> (K * 8) & 0xFF;
                                unsafe {
                                    let two = [of_w[0], of_w[1]];
                                    sums[I][J * 2] = mma_codes(sums[I][J * 2], of_x[I], two, of_row, of_column);
                                    let two = [of_w[2], of_w[3]];
                                    sums[I][J * 2 + 1] = mma_codes(sums[I][J * 2 + 1], of_x[I], two, of_row, of_column);
                                }
                            });
                            of_w = next;
                        });
                    });
                    thread::sync_threads();
                    step += 1;
                }
                let shape = (group, first_row, first_column, m, n, y_stride as usize, y_group as usize);
                $keep!(
                    SHARED, sums, $rows x $columns, $down x $across, shape, (thread, warp, g, t, top, left),
                    ($($out),*), ($($more),*)
                );
            }
        }
    };
}
tiled!(coded_64x64, 64 x 64, stages 2, [0] x [0 1 2 3] x [0 1], keep_f32, (y: u128), (last: bool));
tiled!(coded_64x64_bf16, 64 x 64, stages 2, [0] x [0 1 2 3] x [0 1], keep_bf16, (y: u128), ());
tiled!(coded_64x64_codes, 64 x 64, stages 2, [0] x [0 1 2 3] x [0 1], keep_codes,
    (codes: u32, scales: u8), ());
tiled!(coded_128x128, 128 x 128, stages 3, [0 1] x [0 1 2 3 4 5 6 7] x [0 1 2 3], keep_f32,
    (y: u128), (last: bool));
tiled!(coded_128x128_bf16, 128 x 128, stages 3, [0 1] x [0 1 2 3 4 5 6 7] x [0 1 2 3], keep_bf16,
    (y: u128), ());
tiled!(coded_128x128_codes, 128 x 128, stages 3, [0 1] x [0 1 2 3 4 5 6 7] x [0 1 2 3], keep_codes,
    (codes: u32, scales: u8), ());

/// `rt_linear_mxfp8_tc_decode_kernel` (07_linear_mxfp8.cuh:404): a tile of `$down` x 16 rows and up to 32 columns, for
/// up to 128 rows. A step takes `$step` blocks of the inner elements. The shared memory has two halves, and the kernel
/// fills one while it multiplies the other. The parts of a row change places from row to row, so that the lanes of a
/// warp read from different banks. With `two`, the blocks past the last column go on with a second layer.
macro_rules! decode {
    (
        $name:ident, $threads:literal threads, warps $down:literal x $across:literal at $blocks:literal,
        $step:literal $all:tt, $parts:literal $each:tt,
        $layers:ident, $keep:ident, ($($out:ident: $type:tt),*), ($($more:ident: $more_type:tt),*; $($count:ident),*)
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(),
                n $(+ $count)* <= $across * $parts * 8 * grid.x, m <= $down * 16 * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8],
                $(mut $out: DisjointSlice<$type, Grid>,)* m: u32,
                n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32, $($more: &$more_type,)* $($count: u32),*
            ) {
                const THREADS: usize = $threads;
                const _: () = assert!(THREADS == $down * $across * 32);
                const ROWS: usize = $down * 16;
                const COLUMNS: usize = $across * $parts * 8;
                const WIDE: usize = $step * 2;
                const W: usize = 2 * ROWS * WIDE * 4;
                const WORDS: usize = 2 * ($down * 16 + $across * $parts * 8) * $step * 8;
                static mut SHARED: SharedArray<u32, WORDS, 16> = SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u8, { 2 * $down * 16 * $step }> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u8, { 2 * $step }> = SharedArray::UNINIT;
                let _ = launch;
                let (m, mut n, k) = (m as usize, n as usize, k as usize);
                let (x_stride, w_columns, mut stride) = (x_stride as usize, w_columns as usize, y_stride as usize);
                let (tile, group) = tile_and_group(m.div_ceil(ROWS));
                let first_row = tile * ROWS;
                let mut first_column = thread::blockIdx_x() as usize * COLUMNS;
                decode!(@choose $layers, first_column, n, stride, w, w_scale, ($($out),*), ($($more),*; $($count),*));
                let rows = (m - first_row).min(ROWS);
                if first_column >= n {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let of_w = w_row as usize + group * w_group as usize + first_column;
                let x_first = first_row * x_stride + group * x_group as usize;
                let w_first = of_w * w_columns + w_column as usize;
                let scales = of_w / 32 * w_columns + w_column as usize;
                let (first, last) = (evict_first(), evict_last());

                // Rows past the end count as zeros.
                let mut at = thread;
                while at < (ROWS - rows) * WIDE {
                    let to = (rows * WIDE + at) * 4;
                    unsafe {
                        *(&raw mut SHARED[to] as *mut u128) = 0;
                        *(&raw mut SHARED[to + ROWS * WIDE * 4] as *mut u128) = 0;
                    }
                    at += THREADS;
                }
                let mut at = thread;
                while at < (ROWS - rows) * $step {
                    unsafe {
                        X_SCALE[rows * $step + at] = 127;
                        X_SCALE[(ROWS + rows) * $step + at] = 127;
                    }
                    at += THREADS;
                }

                macro_rules! ask_rows {
                    ($block:ident, $stage:ident, $some:expr) => {
                        let mut at = thread;
                        while at < rows * ($some * 2) {
                            let (row, part) = (at / ($some * 2), at % ($some * 2));
                            let to = (($stage * ROWS + row) * WIDE + (part ^ row % 8)) * 4;
                            let from = &x[(x_first + row * x_stride + $block) * 2 + part];
                            unsafe { copy_16(&raw mut SHARED[to], from, last) };
                            at += THREADS;
                        }
                    };
                }
                macro_rules! fetch_scales {
                    ($block:ident, $stage:ident, $some:expr) => {
                        let mut at = thread;
                        while at < rows * $some {
                            let (row, part) = (at / $some, at % $some);
                            let scale = x_scale[x_first + row * x_stride + $block + part];
                            unsafe { X_SCALE[($stage * ROWS + row) * $step + part] = scale };
                            at += THREADS;
                        }
                    };
                }
                macro_rules! fetch {
                    ($first:expr, $half:expr) => {
                        let (block, stage): (usize, usize) = ($first, $half);
                        let some = (k - block).min($step);
                        if some == $step {
                            ask_rows!(block, stage, $step);
                        } else {
                            ask_rows!(block, stage, some);
                        }
                        let part = thread % WIDE;
                        if part < some * 2 {
                            let mut column = thread / WIDE;
                            while column < COLUMNS {
                                let to = W + ((stage * COLUMNS + column) * WIDE + (part ^ column % 8)) * 4;
                                unsafe {
                                    if first_column + column < n {
                                        let from = &w[(w_first + column * w_columns + block) * 2 + part];
                                        copy_16(&raw mut SHARED[to], from, first);
                                    } else {
                                        *(&raw mut SHARED[to] as *mut u128) = 0;
                                    }
                                }
                                column += THREADS / WIDE;
                            }
                        }
                        unsafe { cp_async_commit_group() };
                        if some == $step {
                            fetch_scales!(block, stage, $step);
                        } else {
                            fetch_scales!(block, stage, some);
                        }
                        if thread < some {
                            unsafe { W_SCALE[stage * $step + thread] = w_scale[scales + block + thread] };
                        }
                    };
                }

                let mut sums = [[0.0f32; 4]; $parts];
                let row = warp / $across * 16 + lane % 16;
                let of_scale = warp / $across * 16 + if t % 2 == 1 { g + 8 } else { g };
                let left = warp % $across * ($parts * 8);
                macro_rules! multiply {
                    ($stage:ident, $block:expr) => {
                        let block: usize = $block;
                        let at = (($stage * ROWS + row) * WIDE + ((block * 2 + lane / 16) ^ row % 8)) * 4;
                        let of_x = unsafe { wmma::ldmatrix_x4(&raw const SHARED[at]) };
                        let of_row = unsafe { X_SCALE[($stage * ROWS + of_scale) * $step + block] } as u32;
                        let of_column = unsafe { W_SCALE[$stage * $step + block] } as u32;
                        each!(J in $each {
                            let column = left + J * 8 + g;
                            let at = W + ($stage * COLUMNS + column) * (WIDE * 4) + t;
                            let two = unsafe {
                                [SHARED[at + (block * 2 ^ column % 8) * 4],
                                    SHARED[at + ((block * 2 + 1) ^ column % 8) * 4]]
                            };
                            sums[J] = unsafe { mma_codes(sums[J], of_x, two, of_row, of_column) };
                        });
                    };
                }
                let steps = (k + $step - 1) / $step;
                if steps > 0 {
                    fetch!(0, 0);
                }
                let mut step = 0usize;
                while step < steps {
                    let stage = step % 2;
                    let some = (k - step * $step).min($step);
                    if step + 1 < steps {
                        fetch!((step + 1) * $step, stage ^ 1);
                        unsafe { cp_async_wait_group(1) };
                    } else {
                        unsafe { cp_async_wait_all() };
                    }
                    thread::sync_threads();
                    if some == $step {
                        each!(BLOCK in $all {
                            multiply!(stage, BLOCK);
                        });
                    } else {
                        let mut block = 0usize;
                        while block < some {
                            multiply!(stage, block);
                            block += 1;
                        }
                    }
                    if step + 1 < steps {
                        thread::sync_threads();
                    }
                    step += 1;
                }
                let at = (first_row, first_column + left, warp / $across * 16 + g, t, left, thread);
                $keep!(SHARED, sums, $each, at, (rows, m, n, stride, group * y_group as usize), COLUMNS, THREADS,
                    ($($out),*));
            }
        }
    };
    (@choose one, $first:ident, $n:ident, $stride:ident, $w:ident, $w_scale:ident, ($($out:ident),*), (;)) => {
        let (_, _, _) = (&mut $first, &mut $n, &mut $stride);
    };
    (
        @choose two, $first:ident, $n:ident, $stride:ident, $w:ident, $w_scale:ident, ($y:ident, $y2:ident),
        ($w2:ident, $w2_scale:ident; $n2:ident)
    ) => {
        let second = $first >= $n;
        if second {
            $first -= $n;
            $n = $n2 as usize;
            $stride = $n;
        }
        let ($w, $w_scale) = if second { ($w2, $w2_scale) } else { ($w, $w_scale) };
        let mut $y = if second { $y2 } else { $y };
    };
}

/// Writes a lane's sums of a decode tile.
macro_rules! decode_pairs {
    ($type:tt, $sums:ident, $each:tt, $at:ident, $shape:tt, $y:ident) => {
        let (first_row, first_column, row, t, _, _) = $at;
        let (_, m, n, stride, y_group) = $shape;
        each!(J in $each {
            let column = first_column + J * 8 + t * 2;
            if column < n {
                let row = first_row + row;
                if row < m {
                    pair!($type, $y, row * stride + y_group + column, $sums[J][0], $sums[J][1]);
                }
                if row + 8 < m {
                    pair!($type, $y, (row + 8) * stride + y_group + column, $sums[J][2], $sums[J][3]);
                }
            }
        });
    };
}
macro_rules! decode_f32 {
    ($s:ident, $sums:ident, $each:tt, $at:ident, $shape:tt, $c:ident, $t:ident, ($y:ident)) => {
        decode_pairs!(f32, $sums, $each, $at, $shape, $y);
    };
}
macro_rules! decode_bf16 {
    ($s:ident, $sums:ident, $each:tt, $at:ident, $shape:tt, $c:ident, $t:ident, ($y:ident $(, $y2:ident)?)) => {
        decode_pairs!(u32, $sums, $each, $at, $shape, $y);
    };
}

/// Writes a decode tile's result as e4m3 with a ue8m0 scale for its 32 columns. 8 threads take a row.
macro_rules! decode_codes {
    (
        $shared:ident, $sums:ident, $each:tt, $at:ident, $shape:tt, $columns:ident, $threads:ident,
        ($codes:ident, $scales:ident)
    ) => {
        let (first_row, first_column, row, t, left, thread) = $at;
        let (rows, _, _, stride, y_group) = $shape;
        thread::sync_threads();
        each!(J in $each {
            let at = row * ($columns / 2) + (left + J * 8 + t * 2) / 2;
            unsafe {
                $shared[at] = convert::cvt_bf16x2_f32($sums[J][0], $sums[J][1]);
                $shared[at + 4 * $columns] = convert::cvt_bf16x2_f32($sums[J][2], $sums[J][3]);
            }
        });
        thread::sync_threads();
        // The groups of 8 lanes may have different numbers of rows.
        let mask = 0xFFu32 << (thread as u32 & 24);
        let mut row = thread / 8;
        while row < rows {
            let at = row * ($columns / 2) + thread % 8 * 2;
            let (a, b) = convert::cvt_f32x2_bf16x2(unsafe { $shared[at] });
            let (c, d) = convert::cvt_f32x2_bf16x2(unsafe { $shared[at + 1] });
            let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
            most = most.max(warp::shuffle_xor_f32_sync(mask, most, 1));
            most = most.max(warp::shuffle_xor_f32_sync(mask, most, 2));
            most = most.max(warp::shuffle_xor_f32_sync(mask, most, 4));
            let scale = scale_for(most);
            let by = inverse(scale);
            let to = (first_row + row) * stride + y_group + first_column - left;
            put!($codes, to / 4 + thread % 8,
                code(a * by) | code(b * by) << 8 | code(c * by) << 16 | code(d * by) << 24);
            if thread % 8 == 0 {
                put!($scales, to / 32, scale as u8);
            }
            row += $threads / 8;
        }
    };
}
decode!(decode_16x16, 64 threads, warps 1 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_16x16_bf16, 64 threads, warps 1 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_16x32, 128 threads, warps 1 x 4 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_16x32_bf16, 128 threads, warps 1 x 4 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_16x32_codes, 128 threads, warps 1 x 4 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_codes,
    (codes: u32, scales: u8), (;));
decode!(decode_32x16, 128 threads, warps 2 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_32x16_bf16, 128 threads, warps 2 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_32x32, 256 threads, warps 2 x 4 at 3, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_32x32_bf16, 256 threads, warps 2 x 4 at 3, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_32x32_codes, 256 threads, warps 2 x 4 at 3, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_codes,
    (codes: u32, scales: u8), (;));
decode!(decode_64x16, 256 threads, warps 4 x 2 at 3, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_64x16_bf16, 256 threads, warps 4 x 2 at 3, 8 [0 1 2 3 4 5 6 7], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_64x32, 512 threads, warps 4 x 4 at 2, 4 [0 1 2 3], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_64x32_bf16, 512 threads, warps 4 x 4 at 2, 4 [0 1 2 3], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_64x32_codes, 512 threads, warps 4 x 4 at 2, 4 [0 1 2 3], 1 [0], one, decode_codes,
    (codes: u32, scales: u8), (;));
decode!(decode_96x16, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 1 [0], one, decode_f32, (y: f32), (;));
decode!(decode_96x16_bf16, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 1 [0], one, decode_bf16, (y: u32), (;));
decode!(decode_96x32, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 2 [0 1], one, decode_f32, (y: f32), (;));
decode!(decode_96x32_bf16, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 2 [0 1], one, decode_bf16, (y: u32), (;));
decode!(decode_96x32_codes, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 2 [0 1], one, decode_codes,
    (codes: u32, scales: u8), (;));
decode!(decode_16x16_two, 64 threads, warps 1 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], two, decode_bf16, (y: u32, y2: u32),
    (w2: [u128], w2_scale: [u8]; n2));
decode!(decode_32x16_two, 128 threads, warps 2 x 2 at 4, 8 [0 1 2 3 4 5 6 7], 1 [0], two, decode_bf16,
    (y: u32, y2: u32),
    (w2: [u128], w2_scale: [u8]; n2));
decode!(decode_64x32_two, 512 threads, warps 4 x 4 at 2, 4 [0 1 2 3], 1 [0], two, decode_bf16, (y: u32, y2: u32),
    (w2: [u128], w2_scale: [u8]; n2));
decode!(decode_96x32_two, 384 threads, warps 6 x 2 at 2, 4 [0 1 2 3], 2 [0 1], two, decode_bf16, (y: u32, y2: u32),
    (w2: [u128], w2_scale: [u8]; n2));
