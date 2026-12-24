//! Layers with weights of e4m3 whose results the same kernel works on: the first layer's queries, and the shared expert
//! for more than 16 rows. The lines are those of include/ds41_dspark_body_opt.cuh in ds41-fast.

use crate::parts::{Word, copy_16, e4m3x2, evict_first, evict_last, largest, scale_for, sin_cos};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract};
use cuda_device::{thread, threadfence};
use ds41_common::{Grid, Quad, inverse, put};

/// Up to `$rows` rows times `$columns` columns, all of them e4m3 codes with a ue8m0 scale for 32 of them. A step takes
/// `$step` of these blocks. The kernel copies the next step's while it multiplies this one's. It returns a lane's four
/// sums, of rows `row` and `row + 8` and of two columns, for the first `$busy` warps. `$down` rows of `$across` warps
/// have 16 rows and 8 columns each. Rows from `$count` on count as zeros. The statics have two halves, one a step.
macro_rules! products {
    (
        $x:ident, $w:ident, $x_scales:ident, $w_scales:ident, $threads:literal threads,
        $rows:literal x $columns:literal,
        $across:literal across, $busy:literal busy, $step:literal in $steps:tt, $thread:ident,
        rows $a:ident $a_scale:ident from $first_row:expr, $count:ident,
        columns $b:ident $b_scale:ident from $first_column:expr, $blocks:ident
    ) => {{
        // A step has as many times 16 bytes of a row.
        const WIDE: usize = 2 * $step;
        let (thread, count, blocks): (usize, usize, usize) = ($thread, $count, $blocks);
        let (first_row, first_column): (usize, usize) = ($first_row, $first_column);
        let (once, again) = (evict_first(), evict_last());
        let mut at = thread;
        while at < ($rows - count) * WIDE {
            let to = (count * WIDE + at) * 4;
            each!(HALF in [0 1] {
                each!(WORD in [0 1 2 3] {
                    unsafe { $x[HALF * ($rows * WIDE * 4) + to + WORD] = 0 };
                });
            });
            at += $threads;
        }
        let mut at = thread;
        while at < ($rows - count) * $step {
            each!(HALF in [0 1] {
                unsafe { $x_scales[HALF * ($rows * $step) + count * $step + at] = 127 };
            });
            at += $threads;
        }
        macro_rules! ask {
            ($number:expr) => {{
                let number: usize = $number;
                let half = number % 2;
                let mut at = thread;
                while at < $columns * WIDE {
                    let (column, part) = (at / WIDE, at % WIDE);
                    let from = &$b[(first_column + column) * (blocks * 2) + number * WIDE + part];
                    let to = (half * ($columns * WIDE) + column * WIDE + (part ^ column % 8)) * 4;
                    unsafe { copy_16(&raw mut $w[to], from, once) };
                    at += $threads;
                }
                let mut at = thread;
                while at < count * WIDE {
                    let (row, part) = (at / WIDE, at % WIDE);
                    let from = &$a[(first_row + row) * (blocks * 2) + number * WIDE + part];
                    let to = (half * ($rows * WIDE) + row * WIDE + (part ^ row % 8)) * 4;
                    unsafe { copy_16(&raw mut $x[to], from, again) };
                    at += $threads;
                }
                unsafe { cp_async_commit_group() };
                let mut at = thread;
                while at < count * $step {
                    let (row, part) = (at / $step, at % $step);
                    let scale = $a_scale[(first_row + row) * blocks + number * $step + part];
                    unsafe { $x_scales[half * ($rows * $step) + row * $step + part] = scale };
                    at += $threads;
                }
                if thread < $step {
                    let scale = $b_scale[first_column / 32 * blocks + number * $step + thread];
                    unsafe { $w_scales[half * $step + thread] = scale };
                }
            }};
        }
        let (warp, lane) = (thread / 32, thread % 32);
        let (group, t) = (lane / 4, lane % 4);
        let row = warp / $across * 16 + lane % 16;
        let of_scale = warp / $across * 16 + group + t % 2 * 8;
        let column = warp % $across * 8 + group;
        let steps = blocks / $step;
        let mut sums = [0.0f32; 4];
        if steps > 0 {
            ask!(0);
        }
        let mut number = 0usize;
        while number < steps {
            let half = number % 2;
            if number + 1 < steps {
                ask!(number + 1);
                unsafe { cp_async_wait_group(1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            if warp < $busy {
                each!(BLOCK in $steps {
                    let at = half * ($rows * WIDE) + row * WIDE + ((BLOCK * 2 + lane / 16) ^ row % 8);
                    let of_rows = unsafe { ldmatrix_x4(&raw const $x[at * 4]) };
                    let from = half * ($columns * WIDE) + column * WIDE;
                    let of_columns = unsafe {
                        [
                            $w[(from + (BLOCK * 2 ^ column % 8)) * 4 + t],
                            $w[(from + ((BLOCK * 2 + 1) ^ column % 8)) * 4 + t],
                        ]
                    };
                    let by_row = unsafe { $x_scales[half * ($rows * $step) + of_scale * $step + BLOCK] } as u32;
                    let by_column = unsafe { $w_scales[half * $step + BLOCK] } as u32;
                    sums = unsafe {
                        mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(sums, of_rows, of_columns, by_row, 0, 0, by_column, 0, 0)
                    };
                });
            }
            if number + 1 < steps {
                thread::sync_threads();
            }
            number += 1;
        }
        sums
    }};
}

/// `dspark_dedup_wq_b_rope_kernel<$rows / 16, 4, 8, 2>` (:402): the first layer's queries. All steps of a draft but its
/// first have the same token, so there is a row for each draft's first step, and one for all the others. The kernel
/// multiplies these, and turns the last 64 values of each query by each step's position.
///
/// `weights` begins with this rank's first row.
macro_rules! first_queries {
    ($name:ident, $rows:literal, $threads:literal threads, $busy:literal, $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                rows.len() == 2 * row_scales.len(), weights.len() == 64 * weight_scales.len(),
                queries.len() * 2 == positions.len() * width, width <= 32 * grid.x,
            ))]
            pub fn $name(
                rows: &[Quad], row_scales: &[u8], weights: &[Quad], weight_scales: &[u8], positions: &[i32],
                frequencies: &[f32], mut queries: DisjointSlice<u32>, drafts: u32, length: u32, width: u32, blocks: u32,
            ) {
                static mut ROWS: SharedArray<u32, { 2 * $rows * 64 }, 16> = SharedArray::UNINIT;
                static mut WEIGHTS: SharedArray<u32, { 2 * 32 * 64 }, 16> = SharedArray::UNINIT;
                static mut ROW_SCALES: SharedArray<u8, { 2 * $rows * 8 }> = SharedArray::UNINIT;
                static mut WEIGHT_SCALES: SharedArray<u8, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (drafts, length, width) = (drafts as usize, length as usize, width as usize);
                let (blocks, first) = (blocks as usize, thread::blockIdx_x() as usize * 32);
                let thread = thread::threadIdx_x() as usize;
                let count = (drafts + 1).min($rows);
                let sums = products!(
                    ROWS, WEIGHTS, ROW_SCALES, WEIGHT_SCALES, $threads threads, $rows x 32, 4 across, $busy busy,
                    8 in [0 1 2 3 4 5 6 7], thread, rows rows row_scales from 0, count,
                    columns weights weight_scales from first, blocks
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let row = warp / 4 * 16 + lane / 4;
                let column = first + warp % 4 * 8 + lane % 4 * 2;
                let place = column % 512;
                let turns = place >= 448;
                let by = if turns { frequencies[(place - 448) / 2] } else { 0.0 };
                let mut keep = |row: usize, a: f32, b: f32| {
                    let pair = convert::cvt_bf16x2_f32(a, b);
                    let (x, y) = convert::cvt_f32x2_bf16x2(pair);
                    let mut put_row = |to: usize| {
                        let mut pair = pair;
                        if turns {
                            let (sine, cosine) = sin_cos(positions[to] as f32 * by);
                            pair = convert::cvt_bf16x2_f32(
                                cosine.mul_add(x, -float::mul_rn_f32(sine, y)),
                                cosine.mul_add(y, float::mul_rn_f32(sine, x)),
                            );
                        }
                        put!(queries, (to * width + column) / 2, pair);
                    };
                    if row < drafts {
                        put_row(row * length);
                    } else if row == drafts {
                        let mut draft = 0usize;
                        while draft < drafts {
                            let mut step = 1usize;
                            while step < length {
                                put_row(draft * length + step);
                                step += 1;
                            }
                            draft += 1;
                        }
                    }
                };
                keep(row, sums[0], sums[1]);
                keep(row + 8, sums[2], sums[3]);
            }
        }
    };
}

first_queries!(first_queries_16, 16, 128 threads, 4, 4);
first_queries!(first_queries_32, 32, 256 threads, 8, 2);

#[cuda_module]
pub mod shared {
    use super::*;

    /// `dspark_shared_w1w3_swiglu_quant_m32_kernel<16, 2>` (:1275): the shared expert's first two layers, for more than
    /// 16 rows, and their product under the gate as e4m3 codes. A block has 32 rows, and eight columns of one of the
    /// two layers. The last of the eight blocks that have the same 32 columns makes the codes.
    ///
    /// `sums` has first the gate's results and then the other layer's. `arrived` counts for each 32 rows and 32
    /// columns.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        rows.len() == 320 * count, row_scales.len() == 160 * count, sums.len() == 2 * codes.len(),
        codes.len() == count * width, codes.len() == 32 * code_scales.len(),
        gate.len() == 320 * width, up.len() == 320 * width, width <= 4 * grid.x, count <= 32 * grid.y,
    ))]
    pub fn shared_expert(
        rows: &[Quad], row_scales: &[u8], gate: &[Quad], gate_scales: &[u8], up: &[Quad], up_scales: &[u8],
        sums: &[Word<f32>], arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8, Grid>,
        mut code_scales: DisjointSlice<u8, Grid>, count: u32, width: u32,
    ) {
        static mut ROWS: SharedArray<u32, { 2 * 32 * 128 }, 16> = SharedArray::UNINIT;
        static mut WEIGHTS: SharedArray<u32, { 2 * 8 * 128 }, 16> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u8, { 2 * 32 * 16 }> = SharedArray::UNINIT;
        static mut WEIGHT_SCALES: SharedArray<u8, 32> = SharedArray::UNINIT;
        static mut IS_LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (all, width, blocks) = (count as usize, width as usize, 160usize);
        let first_row = thread::blockIdx_y() as usize * 32;
        let block = thread::blockIdx_x() as usize;
        let is_up = block >= width / 8;
        let first = (if is_up { block - width / 8 } else { block }) * 8;
        let (weights, weight_scales) = if is_up { (up, up_scales) } else { (gate, gate_scales) };
        let count = all.saturating_sub(first_row).min(32);
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let of = products!(
            ROWS, WEIGHTS, ROW_SCALES, WEIGHT_SCALES, 128 threads, 32 x 8, 1 across, 2 busy,
            16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], thread, rows rows row_scales from first_row, count,
            columns weights weight_scales from first, blocks
        );
        if warp < 2 {
            let from = if is_up { all * width } else { 0 };
            let at = from + first + lane % 4 * 2;
            let row = warp * 16 + lane / 4;
            if row < count {
                sums[at + (first_row + row) * width].set(of[0]);
                sums[at + (first_row + row) * width + 1].set(of[1]);
            }
            if row + 8 < count {
                sums[at + (first_row + row + 8) * width].set(of[2]);
                sums[at + (first_row + row + 8) * width + 1].set(of[3]);
            }
        }
        threadfence();
        thread::sync_threads();
        if thread == 0 {
            let counter = &arrived[first_row / 32 * (width / 32) + first / 32];
            let is_last = counter.fetch_add(1, AcqRel) == 7;
            if is_last {
                counter.store(0, Relaxed);
            }
            unsafe { IS_LAST[0] = is_last as u32 };
        }
        thread::sync_threads();
        if unsafe { IS_LAST[0] } == 0 {
            return;
        }
        let column = first / 32 * 32 + lane;
        let mut row = warp;
        while row < count {
            let at = (first_row + row) * width + column;
            let through_bf16 = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
            let gate = through_bf16(sums[at].past_l1()).min(10.0);
            let up = through_bf16(sums[all * width + at].past_l1()).min(10.0).max(-10.0);
            let value = through_bf16(gate / (1.0 + (-gate).exp()) * up);
            let scale = scale_for(largest(value.abs()));
            put!(codes, at, e4m3x2(value, value, inverse(scale)) as u8);
            if lane == 0 {
                put!(code_scales, at / 32, scale as u8);
            }
            row += 4;
        }
    }
}
