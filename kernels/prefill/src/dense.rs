//! Dense layers of a prefill, whose blocks take 128 of the inner elements at a time and are small enough that two or
//! three of them share a processor.
//!
//! The paths are those of ds41-fast's include.

use crate::experts::gated;
use crate::prim::{
    NOTHING, copy4, evict_first, evict_last, four_scales, fp8_pair, fp8x4, inverse, inverse_pair,
    largest_of_32, mma_codes, scale_for_fp8, store4, store4_cg,
};
use crate::{cast, each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
    wmma,
};
use ds41_common::{Grid, Quad, put};

/// Scales of one.
const ONES: u32 = 0x7F7F_7F7F;

/// The group of a block, and its tile there. `high` rows of the grid's blocks do a group. Eight tiles one below the
/// other are done together, because they share their columns.
#[inline(always)]
fn tile_of_block(high: u32) -> (usize, (usize, usize)) {
    let wide = thread::gridDim_x() as usize;
    let block = (thread::blockIdx_y() % high) as usize * wide + thread::blockIdx_x() as usize;
    ((thread::blockIdx_y() / high) as usize, crate::mapped::tile_of(block, high as usize, wide, 8))
}

#[cuda_module]
pub mod scales {
    use super::*;

    /// `rt_prefill_swizzle_sfa_kernel` (ds41_prefill_opt.cuh:59), `rt_prefill_swizzle_sfb_blk32_kernel` (:92),
    /// `sb_swizzle_sfa_kernel` (ds41_prefill_superbatch.cuh:541) and `sb_swizzle_sfb_blk32_kernel` (:581): scales as
    /// cuBLASLt takes them, in tiles of 128 rows by 4 blocks. `rows` rows of `blocks` scales become `tiles` tiles for
    /// each 128 rows, and the rest is ones. Each row of `scales` counts for `each` rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        tiles > 0, each > 0, tiled.len() <= 256 * grid.x, tiled.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(tiled), disjoint_writes(tiled))]
    pub fn tile_scales(scales: &[u8], tiled: &mut [u32], rows: u32, blocks: u32, tiles: u32, each: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < tiled.len() {
            let tile = at as u32 / 128;
            let row = tile / tiles * 128 + at as u32 % 4 * 32 + at as u32 % 128 / 4;
            let mut four = ONES;
            if row < rows {
                let (from, block) = (row / each * blocks, tile % tiles * 4);
                #[unroll]
                for i in 0..4u32 {
                    if block + i < blocks {
                        let scale = scales[crate::unknown(from + block + i) as usize] as u32;
                        four = four & !(0xFF << (i * 8)) | scale << (i * 8);
                    }
                }
            }
            tiled[at] = four;
        }
    }
}

/// Fills the first `$wide` times 16 bytes of `$rows` rows of shared memory, which are 128 bytes apart. The order of a
/// row's parts differs from row to row. A row past the end gets zeros. A row of `$from` has `$stride` times 16 bytes.
macro_rules! fill {
    ($P:ident + $base:expr, $rows:literal x $wide:literal by $threads:literal, $thread:ident,
     $from:ident[$start:expr; $stride:expr], $first:expr, $end:expr, $policy:ident) => {
        let mut at = $thread;
        while at < $wide * $rows {
            let (row, part) = (at / $wide, at % $wide);
            unsafe {
                let to = cast!($P, Quad, 4, $base + row * 8 + (part ^ row % 8));
                if $first + row < $end {
                    copy4(to, &$from[$start + row * $stride + part], $policy);
                } else {
                    *to = NOTHING;
                }
            }
            at += $threads;
        }
    };
}

/// A lane's fragments of 16 rows and, in turns, of two times 8 columns, from what `fill` put.
macro_rules! fragment {
    (a, $P:ident + $base:expr, $row:expr, $part:expr, $lane:ident) => {{
        let row = $row + $lane % 16;
        unsafe { wmma::ldmatrix_x4(cast!($P, u32, 4, $base + row * 8 + (($part + $lane / 16) ^ row % 8))) }
    }};
    (b, $P:ident + $base:expr, $row:expr, $part:expr, $lane:ident) => {{
        let row = $row + $lane / 16 * 8 + $lane % 8;
        unsafe { wmma::ldmatrix_x4(cast!($P, u32, 4, $base + row * 8 + (($part + $lane / 8 % 2) ^ row % 8))) }
    }};
}

/// `rt_prefill_linear_mxfp8_64x128_k128_kernel` (ds41_prefill_opt.cuh:946): `m` rows of `x` times `n` columns `w`, both
/// e4m3 with a scale for each 32 values, and in `w` for each 32 columns too. A block has 64 x 128 of the result, and
/// each warp 32 x 32. Groups may lie side by side, and `high` rows of the grid's blocks do each. `k`, `w_column` and
/// the strides and steps from group to group of `x` and `w` count 64 elements, `n` and those of `y` count 32, and
/// `w_row` and `w_group` count one. The result is bf16, f32, or e4m3 with scales.
macro_rules! dense {
    ($name:ident, $kind:ident, [$($out:ident: $of:ty),*]) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            // One group along y: each has `high` rows of blocks, and only the launch says how many groups there are.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                high > 0, m <= 64 * high, high <= grid.y, n <= 4 * grid.x,
            ))]
            pub fn $name(
                x: &[Quad], x_scales: &[u16], w: &[Quad], w_scales: &[u16],
                $(mut $out: DisjointSlice<$of, Grid>,)* m: u32, n: u32, k: u32, w_row: u32, w_column: u32,
                w_stride: u32, x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, w_group: u32, keep: bool,
                high: u32,
            ) {
                // The two stages of x and of w, and then the result.
                static mut P: SharedArray<u32, 12288, 16> = SharedArray::UNINIT;
                static mut OF_X: SharedArray<u32, 128, 16> = SharedArray::UNINIT;
                static mut OF_W: SharedArray<u32, 8, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n, k) = (m as usize, n as usize * 32, k as usize * 64);
                let (x_stride, w_stride, y_stride) =
                    (x_stride as usize * 64, w_stride as usize * 64, y_stride as usize * 32);
                let (group, (down, across)) = tile_of_block(high);
                let (first_row, first_column) = (down * 64, across * 128);
                let x_from = group * x_group as usize * 64;
                let w_from = w_row as usize + group * w_group as usize;
                let w_column = w_column as usize * 64;
                let y_from = group * y_group as usize * 32;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (top, left) = (warp / 4 * 32, warp % 4 * 32);
                let (first, last) = (evict_first(), evict_last());

                // Asks for the step's elements, `$wide` times 16 of them.
                macro_rules! ask {
                    ($step:expr, $stage:expr, $wide:tt) => {
                        let (step, stage): (usize, usize) = ($step, $stage);
                        let at = (first_row * x_stride + x_from) / 16 + step * 8;
                        fill!(P + stage * 512, 64 x $wide by 256, thread, x[at; x_stride / 16], first_row, m, last);
                        let at = ((w_from + first_column) * w_stride + w_column) / 16 + step * 8;
                        fill!(P + 1024 + stage * 1024, 128 x $wide by 256, thread, w[at; w_stride / 16], first_column,
                            n, last);
                        unsafe { cp_async_commit_group() };
                        if thread < 64 {
                            let row = first_row + thread;
                            let at = (row * x_stride + x_from) / 64 + step * 2;
                            let its = if row < m { dense!(@scales $wide, x_scales, at) } else { ONES };
                            unsafe { OF_X[stage * 64 + thread] = its };
                        }
                        if thread >= 128 && thread < 132 {
                            let column = first_column + (thread - 128) * 32;
                            let at = ((w_from + column) / 32 * w_stride + w_column) / 64 + step * 2;
                            unsafe {
                                OF_W[stage * 4 + thread - 128] =
                                    if column < n { dense!(@scales $wide, w_scales, at) } else { ONES }
                            };
                        }
                    };
                }
                let mut sums = [[[0.0f32; 4]; 4]; 2];
                macro_rules! add {
                    ($stage:expr, $wide:tt, $blocks:tt) => {
                        let stage: usize = $stage;
                        let mut of_x = [0u32; 2];
                        each!(I in [0 1] {
                            of_x[I] = unsafe { OF_X[stage * 64 + top + I * 16 + g + t % 2 * 8] };
                        });
                        let of_w = unsafe { OF_W[stage * 4 + warp % 4] };
                        each!(BLOCK in $blocks {
                            let of_w = of_w >> (BLOCK * 8) & 0xFF;
                            let mut a = [[0u32; 4]; 2];
                            each!(I in [0 1] {
                                a[I] = fragment!(a, P + stage * 512, top + I * 16, BLOCK * 2, lane);
                            });
                            let b0 = fragment!(b, P + 1024 + stage * 1024, left, BLOCK * 2, lane);
                            let b1 = fragment!(b, P + 1024 + stage * 1024, left + 16, BLOCK * 2, lane);
                            let b = [[b0[0], b0[1]], [b0[2], b0[3]], [b1[0], b1[1]], [b1[2], b1[3]]];
                            each!(I in [0 1] {
                                let of_x = of_x[I] >> (BLOCK * 8) & 0xFF;
                                each!(J in [0 1 2 3] {
                                    sums[I][J] = unsafe { mma_codes(sums[I][J], a[I], b[J], of_x, of_w) };
                                });
                            });
                        });
                    };
                }
                let steps = k / 128;
                if steps > 0 {
                    ask!(0, 0, 8);
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                }
                let mut step = 0usize;
                while step < steps {
                    if step + 1 < steps {
                        ask!(step + 1, (step + 1) % 2, 8);
                    }
                    add!(step % 2, 8, [0 1 2 3]);
                    if step + 1 < steps {
                        unsafe { cp_async_wait_all() };
                        thread::sync_threads();
                    }
                    step += 1;
                }
                if k % 128 != 0 {
                    thread::sync_threads();
                    ask!(steps, 0, 4);
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                    add!(0, 4, [0 1]);
                }
                thread::sync_threads();
                dense!(@finish $kind, P, sums, top, left, g, t, thread, first_row, first_column, m, n, y_stride, y_from,
                    first, last, keep, $($out),*);
            }
        }
    };
    (@scales 8, $from:ident, $at:expr) => {
        four_scales($from, $at)
    };
    (@scales 4, $from:ident, $at:expr) => {
        $from[$at] as u32 | 0x7F7F_0000
    };
    // The lane's pairs of bf16 go to shared memory, rows of 128.
    (@gather $P:ident, $sums:ident, $top:ident, $left:ident, $g:ident, $t:ident) => {
        each!(I in [0 1] {
            each!(J in [0 1 2 3] {
                let at = ($top + I * 16 + $g) * 64 + ($left + J * 8) / 2 + $t;
                let [a, b, c, d] = $sums[I][J];
                unsafe {
                    $P[at] = convert::cvt_bf16x2_f32(a, b);
                    $P[at + 8 * 64] = convert::cvt_bf16x2_f32(c, d);
                }
            });
        });
        thread::sync_threads();
    };
    (@finish bf16, $P:ident, $sums:ident, $top:ident, $left:ident, $g:ident, $t:ident, $thread:ident, $row:ident,
     $column:ident, $m:ident, $n:ident, $stride:ident, $from:ident, $first:ident, $last:ident, $keep:ident,
     $y:ident) => {
        let _ = ($last, $keep);
        dense!(@gather $P, $sums, $top, $left, $g, $t);
        let mut at = $thread;
        while at < 1024 {
            let (row, column) = ($row + at / 16, $column + at % 16 * 8);
            if row < $m && column < $n {
                let to = place!($y, (row * $stride + $from + column) / 8, 1);
                unsafe { store4(to, *cast!($P, Quad, 4, at), $first) };
            }
            at += 256;
        }
    };
    (@finish codes, $P:ident, $sums:ident, $top:ident, $left:ident, $g:ident, $t:ident, $thread:ident, $row:ident,
     $column:ident, $m:ident, $n:ident, $stride:ident, $from:ident, $first:ident, $last:ident, $keep:ident,
     $y:ident, $scales:ident) => {
        let _ = ($first, $last, $keep);
        dense!(@gather $P, $sums, $top, $left, $g, $t);
        // Eight lanes do 32 values.
        let part = $thread % 8;
        let mut at = $thread / 8;
        while at < 256 {
            let (row, column) = ($row + at / 4, $column + at % 4 * 32);
            let pair = at / 4 * 64 + at % 4 * 16 + part * 2;
            let (low, high) = unsafe { ($P[pair], $P[pair + 1]) };
            let scale = scale_for_fp8(largest_of_32(low, high));
            if row < $m && column < $n {
                put!($y, (row * $stride + $from + column) / 4 + part, fp8x4(low, high, inverse_pair(scale)));
                if part == 0 {
                    put!($scales, (row * $stride + $from + column) / 32, scale as u8);
                }
            }
            at += 32;
        }
    };
    (@finish f32, $P:ident, $sums:ident, $top:ident, $left:ident, $g:ident, $t:ident, $thread:ident, $row:ident,
     $column:ident, $m:ident, $n:ident, $stride:ident, $from:ident, $first:ident, $last:ident, $keep:ident,
     $y:ident) => {
        each!(I in [0 1] {
            each!(J in [0 1 2 3] {
                // The parts of a row change places here too.
                let row = $top + I * 16 + $g;
                let column = $left + J * 8 + $t * 2;
                let at = row * 64 + (column / 4 ^ row % 8) * 2 + column % 4 / 2;
                let [a, b, c, d] = $sums[I][J];
                unsafe {
                    *cast!($P, [f32; 2], 2, at) = [a, b];
                    *cast!($P, [f32; 2], 2, at + 8 * 64) = [c, d];
                }
            });
        });
        thread::sync_threads();
        let policy = if $keep { $last } else { $first };
        let mut at = $thread;
        while at < 2048 {
            let (row, column) = ($row + at / 32, $column + at % 32 * 4);
            let value = unsafe { *cast!($P, Quad, 4, at / 32 * 32 + (at % 32 ^ at / 32 % 8)) };
            if row < $m && column < $n {
                unsafe { store4_cg(place!($y, (row * $stride + $from + column) / 4, 1), value, policy) };
            }
            at += 256;
        }
    };
}
dense!(dense_bf16, bf16, [y: Quad]);
dense!(dense_f32, f32, [y: Quad]);
dense!(dense_codes, codes, [y: u32, y_scales: u8]);

/// `rt_prefill_shared_w1w3_64x64_k128_kernel` (ds41_prefill_opt.cuh:1343): the first half of the expert that all rows
/// have, rounded to e4m3: the gate `silu(x * w1)` times `x * w3`, with a scale for each 32 values. `n` counts 64
/// columns, and `k` 128 elements. A block has 64 x 64 of the result, and each warp 16 x 32.
#[cuda_module]
pub mod shared {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        codes.len() == 4 * m * n, scales.len() == 2 * m * n, n <= grid.x, m <= 64 * grid.y,
    ))]
    pub fn shared_gate(
        x: &[Quad], x_scales: &[u32], w1: &[Quad], w1_scales: &[u32], w3: &[Quad], w3_scales: &[u32],
        mut codes: DisjointSlice<Quad, Grid>, mut scales: DisjointSlice<u8, Grid>, m: u32, n: u32, k: u32,
    ) {
        // The two stages of x, of w1 and of w3, and then the result.
        static mut P: SharedArray<u32, 12288, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u32, 128, 16> = SharedArray::UNINIT;
        static mut OF_W: SharedArray<u32, 8, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (m, n, k) = (m as usize, n as usize * 64, k as usize * 128);
        let (_, (down, across)) = tile_of_block(thread::gridDim_y());
        let (first_row, first_column) = (down * 64, across * 64);
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let (top, left) = (warp / 2 * 16, warp % 2 * 32);
        let (first, last) = (evict_first(), evict_last());
        macro_rules! ask {
            ($step:expr, $stage:expr) => {
                let (step, stage): (usize, usize) = ($step, $stage);
                let at = first_row * (k / 16) + step * 8;
                fill!(P + stage * 512, 64 x 8 by 256, thread, x[at; k / 16], first_row, m, last);
                let at = first_column * (k / 16) + step * 8;
                fill!(P + 1024 + stage * 512, 64 x 8 by 256, thread, w1[at; k / 16], first_column, n, last);
                fill!(P + 2048 + stage * 512, 64 x 8 by 256, thread, w3[at; k / 16], first_column, n, last);
                unsafe { cp_async_commit_group() };
                if thread < 64 {
                    let row = first_row + thread;
                    let its = if row < m { x_scales[row * (k / 128) + step] } else { ONES };
                    unsafe { OF_X[stage * 64 + thread] = its };
                }
                if thread >= 128 && thread < 130 {
                    let (part, column) = (thread - 128, first_column / 32 + thread - 128);
                    let at = column * (k / 128) + step;
                    let of_w = if column < n / 32 { (w1_scales[at], w3_scales[at]) } else { (ONES, ONES) };
                    unsafe { (OF_W[stage * 2 + part], OF_W[4 + stage * 2 + part]) = of_w };
                }
            };
        }
        let mut gates = [[0.0f32; 4]; 4];
        let mut values = [[0.0f32; 4]; 4];
        let steps = k / 128;
        if steps > 0 {
            ask!(0, 0);
            unsafe { cp_async_wait_all() };
            thread::sync_threads();
        }
        let mut step = 0usize;
        while step < steps {
            if step + 1 < steps {
                ask!(step + 1, (step + 1) % 2);
            }
            let stage = step % 2;
            let of_x = unsafe { OF_X[stage * 64 + top + g + t % 2 * 8] };
            let (of_w1, of_w3) = unsafe { (OF_W[stage * 2 + warp % 2], OF_W[4 + stage * 2 + warp % 2]) };
            each!(BLOCK in [0 1 2 3] {
                let of_x = of_x >> (BLOCK * 8) & 0xFF;
                let (of_w1, of_w3) = (of_w1 >> (BLOCK * 8) & 0xFF, of_w3 >> (BLOCK * 8) & 0xFF);
                let a = fragment!(a, P + stage * 512, top, BLOCK * 2, lane);
                each!(J in [0 1] {
                    let b1 = fragment!(b, P + 1024 + stage * 512, left + J * 16, BLOCK * 2, lane);
                    let b3 = fragment!(b, P + 2048 + stage * 512, left + J * 16, BLOCK * 2, lane);
                    unsafe {
                        gates[J * 2] = mma_codes(gates[J * 2], a, [b1[0], b1[1]], of_x, of_w1);
                        gates[J * 2 + 1] = mma_codes(gates[J * 2 + 1], a, [b1[2], b1[3]], of_x, of_w1);
                        values[J * 2] = mma_codes(values[J * 2], a, [b3[0], b3[1]], of_x, of_w3);
                        values[J * 2 + 1] = mma_codes(values[J * 2 + 1], a, [b3[2], b3[3]], of_x, of_w3);
                    }
                });
            });
            if step + 1 < steps {
                unsafe { cp_async_wait_all() };
                thread::sync_threads();
            }
            step += 1;
        }
        thread::sync_threads();
        each!(HALF in [0 1] {
            let row = top + g + HALF * 8;
            let mut h = [0.0f32; 8];
            let mut most = 0.0f32;
            each!(J in [0 1 2 3] {
                h[J * 2] = gated(gates[J][HALF * 2], values[J][HALF * 2]);
                h[J * 2 + 1] = gated(gates[J][HALF * 2 + 1], values[J][HALF * 2 + 1]);
                most = most.max(h[J * 2].abs().max(h[J * 2 + 1].abs()));
            });
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            let scale = scale_for_fp8(most);
            let by = inverse(scale);
            each!(J in [0 1 2 3] {
                let at = row * 32 + left / 2 + J * 4 + t;
                unsafe { (cast!(P, u16, 1, at / 2)).add(at % 2).write(fp8_pair(h[J * 2] * by, h[J * 2 + 1] * by)) };
            });
            if t == 0 && first_row + row < m {
                put!(scales, (first_row + row) * (n / 32) + (first_column + left) / 32, scale as u8);
            }
        });
        thread::sync_threads();
        let row = first_row + thread / 4;
        if row < m {
            let to = place!(codes, (row * n + first_column) / 16 + thread % 4, 1);
            unsafe { store4(to, *cast!(P, Quad, 4, thread), first) };
        }
    }
}

/// `rt_prefill_bf16_gemm_64x64_kernel` (ds41_prefill_opt.cuh:2497): rows of `x` times columns `w`, all bf16, for the
/// router and the compressor. A block has 64 x 64 of the result and takes 64 of the inner elements at a time. `n`
/// counts two columns, and `k` 64 elements. The result is the sum times `scale`, or its chance, the root of its
/// softplus.
macro_rules! narrow {
    ($name:ident, $kind:ident, $out:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 8 * m * k, w.len() == 16 * n * k, y.len() == m * n, n <= 32 * grid.x, m <= 64 * grid.y,
            ))]
            pub fn $name(x: &[Quad], w: &[Quad], mut y: DisjointSlice<$out, Grid>, m: u32, n: u32, k: u32, scale: f32) {
                static mut P: SharedArray<u32, 8192, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n, k) = (m as usize, n as usize * 2, k as usize * 64);
                let (first_row, first_column) =
                    (thread::blockIdx_y() as usize * 64, thread::blockIdx_x() as usize * 64);
                if first_row >= m || first_column >= n {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (top, left) = (warp / 2 * 32, warp % 2 * 32);
                let last = evict_last();
                macro_rules! ask {
                    ($step:expr, $stage:expr) => {
                        let (step, stage): (usize, usize) = ($step, $stage);
                        let at = first_row * (k / 8) + step * 8;
                        fill!(P + stage * 512, 64 x 8 by 128, thread, x[at; k / 8], first_row, m, last);
                        let at = first_column * (k / 8) + step * 8;
                        fill!(P + 1024 + stage * 512, 64 x 8 by 128, thread, w[at; k / 8], first_column, n, last);
                        unsafe { cp_async_commit_group() };
                    };
                }
                let mut sums = [[[0.0f32; 4]; 4]; 2];
                let steps = k / 64;
                if steps > 0 {
                    ask!(0, 0);
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                }
                let mut step = 0usize;
                while step < steps {
                    if step + 1 < steps {
                        ask!(step + 1, (step + 1) % 2);
                    }
                    let stage = step % 2;
                    each!(PART in [0 1 2 3] {
                        let mut a = [[0u32; 4]; 2];
                        each!(I in [0 1] {
                            a[I] = fragment!(a, P + stage * 512, top + I * 16, PART * 2, lane);
                        });
                        each!(J in [0 1] {
                            let b = fragment!(a, P + 1024 + stage * 512, left + J * 16, PART * 2, lane);
                            each!(I in [0 1] {
                                unsafe {
                                    sums[I][J * 2] = wmma::mma_m16n8k16_f32_bf16(sums[I][J * 2], a[I], [b[0], b[2]]);
                                    sums[I][J * 2 + 1] =
                                        wmma::mma_m16n8k16_f32_bf16(sums[I][J * 2 + 1], a[I], [b[1], b[3]]);
                                }
                            });
                        });
                    });
                    if step + 1 < steps {
                        unsafe { cp_async_wait_all() };
                        thread::sync_threads();
                    }
                    step += 1;
                }
                each!(I in [0 1] {
                    each!(J in [0 1 2 3] {
                        let column = first_column + left + J * 8 + t * 2;
                        each!(HALF in [0 1] {
                            let row = first_row + top + I * 16 + g + HALF * 8;
                            if row < m && column + 1 < n {
                                let low = narrow!(@result $kind, sums[I][J][HALF * 2], scale);
                                let high = narrow!(@result $kind, sums[I][J][HALF * 2 + 1], scale);
                                put!(y, (row * n + column) / 2, narrow!(@pair $out, low, high));
                            }
                        });
                    });
                });
            }
        }
    };
    (@result plain, $sum:expr, $scale:ident) => {
        $sum * $scale
    };
    (@result chance, $sum:expr, $scale:ident) => {{
        let _ = $scale;
        let sum: f32 = $sum;
        (if sum > 20.0 { sum } else { sum.exp().ln_1p() }).sqrt()
    }};
    (@pair u32, $low:ident, $high:ident) => {
        convert::cvt_bf16x2_f32($low, $high)
    };
    (@pair [f32; 2], $low:ident, $high:ident) => {
        [$low, $high]
    };
}
narrow!(narrow_bf16, plain, u32);
narrow!(narrow_f32, plain, [f32; 2]);
narrow!(narrow_chance, chance, [f32; 2]);
