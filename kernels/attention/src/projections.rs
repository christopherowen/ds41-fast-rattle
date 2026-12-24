//! Products of the prompt's rows with the matrices of attention and of the shared expert, and of the router with its
//! input. A block has 128 rows, or 64 of the router's, and goes through 64 columns at a time. While it multiplies some,
//! the next ones are on their way to shared memory, whose pieces of 16 bytes are swizzled so that the lanes that load a
//! matrix together don't hit the same bank.
//!
//! The paths and lines are those of ds41-fast's include/ds41_prefill_attn_opt.cuh. All widths are multiples of 32, and
//! those of a product's sums of 64, as in ds41-fast.

use crate::prim::{
    arrive, copy4, evict_first, evict_last, exp, fp8, fp8_of_block, inverse, load2_past_l1, log_one_more, pair,
    scale_for_fp8, sin_cos, store2_past_l1, store4, two,
};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::mul_rn_f32 as times;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{Grid, HIDDEN, NOTHING, Quad, put};

macro_rules! shared {
    ($name:ident) => {
        &raw mut $name as *mut _
    };
}

/// Scales of one for two blocks of 32, where there is no row.
const ONES: u16 = 0x7F7F;
/// A block multiplies 64 columns in one step. They are so many pieces of 16 bytes.
const PIECES: usize = 4;

/// Where a row's piece of 16 bytes is in a stage.
#[inline(always)]
fn swizzle(row: usize, piece: usize) -> usize {
    row * PIECES + (piece ^ row >> 1 & 3)
}

/// The rows of a matrix in e4m3, or a part of its rows and columns: 16 codes to a piece, and a scale for each 32 codes,
/// of which two make a word. `at` and `scales_at` are where the part starts.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    codes: &'a [Quad],
    scales: &'a [u16],
    at: usize,
    stride: usize,
    scales_at: usize,
    scales_stride: usize,
    /// Rows of the part. Those after them count as zeros.
    rows: usize,
}

impl Matrix<'_> {
    /// Starts to copy a piece of a row, or clears its place.
    #[inline(always)]
    fn copy(&self, to: *mut Quad, row: usize, piece: usize, policy: u64) {
        unsafe {
            if row < self.rows {
                copy4(to, &self.codes[self.at + row * self.stride + piece], policy);
            } else {
                *to = NOTHING;
            }
        }
    }

    /// The scales of a step's columns, for a row or for a block of 32 rows.
    #[inline(always)]
    fn scale(&self, there: bool, row: usize, step: usize) -> u16 {
        if there { self.scales[self.scales_at + row * self.scales_stride + step] } else { ONES }
    }
}

/// Goes through the steps with three stages of shared memory, of which two are being filled while the block multiplies
/// the third. `copy(stage, step)` starts to fill one, and `multiply(stage)` uses it.
#[inline(always)]
fn in_three_stages(steps: usize, mut copy: impl FnMut(usize, usize), mut multiply: impl FnMut(usize)) {
    if steps > 0 {
        copy(0, 0);
    }
    if steps > 1 {
        copy(1, 1);
        unsafe { cp_async_wait_group(1) };
    } else if steps == 1 {
        unsafe { cp_async_wait_group(0) };
    }
    thread::sync_threads();
    let wait = |more: bool| {
        if more {
            unsafe { cp_async_wait_group(1) };
        } else {
            unsafe { cp_async_wait_group(0) };
        }
        thread::sync_threads();
    };
    let mut step = 0;
    while step < steps {
        if step + 2 < steps {
            copy(2, step + 2);
        }
        multiply(0);
        if step + 1 < steps {
            wait(step + 2 < steps);
            if step + 3 < steps {
                copy(0, step + 3);
            }
            multiply(1);
            if step + 2 < steps {
                wait(step + 3 < steps);
                if step + 4 < steps {
                    copy(1, step + 4);
                }
                multiply(2);
                if step + 3 < steps {
                    wait(step + 4 < steps);
                }
            }
        }
        step += 3;
    }
    thread::sync_threads();
}

/// Adds 16 rows by eight columns of 32 products to a lane's sums. `HALF` says which of the two scales counts.
#[inline(always)]
fn multiply<const HALF: u16>(sum: &mut [f32; 4], a: [u32; 4], b: [u32; 2], of_a: u32, of_b: u32) {
    *sum = unsafe { wmma::mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(*sum, a, b, of_a, HALF, 0, of_b, HALF, 0) };
}

/// A lane's fragment of 16 rows of a left matrix, or of 16 columns of a right one, from `row` on.
#[inline(always)]
fn left<const N: usize>(from: *const [Quad; N], stage: usize, row: usize, half: usize, lane: usize) -> [u32; 4] {
    let row = row + (lane & 15);
    unsafe { wmma::ldmatrix_x4(&raw const (*from)[stage + swizzle(row, half * 2 + (lane >> 4))] as *const u32) }
}

#[inline(always)]
fn right<const N: usize>(from: *const [Quad; N], stage: usize, row: usize, half: usize, lane: usize) -> [u32; 4] {
    let row = row + (lane >> 4) * 8 + (lane & 7);
    unsafe { wmma::ldmatrix_x4(&raw const (*from)[stage + swizzle(row, half * 2 + (lane >> 3 & 1))] as *const u32) }
}

/// The first row and the first column of a block of 128 rows. Eight blocks that follow one another have the same
/// columns, so that a part of the right matrix is used by all of them while L2 has it.
#[inline(always)]
fn tile(columns: usize) -> (usize, usize) {
    let across = thread::gridDim_x() as usize;
    let block = thread::blockIdx_y() as usize * across + thread::blockIdx_x() as usize;
    tile_of(block, across, thread::gridDim_y() as usize, columns)
}

/// The same for a block of a product with `down` rows of `across` blocks each.
#[inline(always)]
fn tile_of(block: usize, across: usize, down: usize, columns: usize) -> (usize, usize) {
    let first = block / (8 * across) * 8;
    let rows = (down - first).min(8);
    let rest = block % (8 * across);
    ((first + rest % rows) * 128, rest / rows * columns)
}

/// A block's shared memory: three stages of 128 rows of both matrices, or the product as bf16, and the scales.
struct Tile {
    pieces: *mut [Quad; 3072],
    row_scales: *mut [u16; 384],
    column_scales: *mut [u16; 12],
}

/// Multiplies 128 rows of `a` from `row` on with 128 rows of `b` from `column` on, and leaves the product in shared
/// memory. Each warp has 64 by 32 of the sums.
#[inline(always)]
fn multiply_tile(tile: &Tile, a: Matrix, b: Matrix, row: usize, column: usize, steps: usize, for_a: u64, for_b: u64) {
    let thread = thread::threadIdx_x() as usize;
    let (warp, lane) = (thread >> 5 & 7, thread & 31);
    let (group, t) = (lane >> 2, lane & 3);
    let (first_row, first_column) = ((warp >> 2) * 64, (warp & 3) * 32);
    let (r, c) = (thread >> 2 & 63, thread & 3);
    let piece = |at: usize| unsafe { &raw mut (*tile.pieces)[at] };
    let mut sums = [[[0.0f32; 4]; 4]; 4];
    in_three_stages(
        steps,
        |stage, step| {
            let from = step * PIECES + c;
            let (left, right) = (stage * 512, 1536 + stage * 512);
            a.copy(piece(left + swizzle(r, c)), row + r, from, for_a);
            a.copy(piece(left + swizzle(r + 64, c)), row + r + 64, from, for_a);
            b.copy(piece(right + swizzle(r, c)), column + r, from, for_b);
            b.copy(piece(right + swizzle(r + 64, c)), column + r + 64, from, for_b);
            unsafe { cp_async_commit_group() };
            if thread < 128 {
                let scale = a.scale(row + thread < a.rows, row + thread, step);
                unsafe { (*tile.row_scales)[stage * 128 + thread] = scale };
            } else if thread < 132 {
                let block = thread - 128;
                let scale = b.scale(column + block * 32 < b.rows, column / 32 + block, step);
                unsafe { (*tile.column_scales)[stage * 4 + block] = scale };
            }
        },
        |stage| {
            let mut of_rows = [0u32; 4];
            each!(i in 4 {
                let at = stage * 128 + first_row + i * 16 + group + (t & 1) * 8;
                of_rows[i] = unsafe { (*tile.row_scales)[at] } as u32;
            });
            let of_columns = unsafe { (*tile.column_scales)[stage * 4 + (warp & 3)] } as u32;
            macro_rules! half {
                ($half:literal) => {
                    let one = right(tile.pieces, 1536 + stage * 512, first_column, $half, lane);
                    let two = right(tile.pieces, 1536 + stage * 512, first_column + 16, $half, lane);
                    let mut x = left(tile.pieces, stage * 512, first_row, $half, lane);
                    each!(i in 4 {
                        let mut next = [0; 4];
                        if i < 3 {
                            next = left(tile.pieces, stage * 512, first_row + (i + 1) * 16, $half, lane);
                        }
                        multiply::<$half>(&mut sums[i][0], x, [one[0], one[1]], of_rows[i], of_columns);
                        multiply::<$half>(&mut sums[i][1], x, [one[2], one[3]], of_rows[i], of_columns);
                        multiply::<$half>(&mut sums[i][2], x, [two[0], two[1]], of_rows[i], of_columns);
                        multiply::<$half>(&mut sums[i][3], x, [two[2], two[3]], of_rows[i], of_columns);
                        x = next;
                    });
                };
            }
            half!(0);
            half!(1);
        },
    );
    each!(i in 4 {
        let row = first_row + i * 16 + group;
        each!(j in 4 {
            let at = first_column / 2 + j * 4 + t;
            unsafe {
                *tile.word(row * 64 + at) = pair(sums[i][j][0], sums[i][j][1]);
                *tile.word((row + 8) * 64 + at) = pair(sums[i][j][2], sums[i][j][3]);
            }
        });
    });
    thread::sync_threads();
}

impl Tile {
    /// Two numbers of the product: 64 pairs to a row.
    #[inline(always)]
    fn word(&self, at: usize) -> *mut u32 {
        unsafe { (&raw mut (*self.pieces)[at / 4] as *mut u32).add(at % 4) }
    }

    /// Writes the product as bf16, 1024 bits at a time.
    #[inline(always)]
    fn write(
        &self, mut to: DisjointSlice<Quad, Grid>, row: usize, column: usize, rows: usize, columns: usize, policy: u64,
    ) {
        let thread = thread::threadIdx_x() as usize;
        each!(k in 8 {
            let u = thread + k * 256;
            let (r, c) = (row + u / 16, column + u % 16 * 8);
            if r < rows && c < columns {
                let to = place!(to, (r * columns + c) / 8, 1);
                unsafe { store4(to, (*self.pieces)[u], policy) };
            }
        });
    }
}

/// `rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, false, true, false>` (:214): the product of the rows with two
/// matrices, which give the first part of the queries, and the keys. The blocks after those of the first matrix have
/// the second one.
#[cuda_module]
pub mod project_twice {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == 4 * steps * rows, a_scales.len() == steps * rows, b.len() == 4 * steps * columns,
        d.len() == 4 * steps * more_columns, 8 * out.len() == rows * columns, 8 * more.len() == rows * more_columns,
        columns + more_columns <= 128 * grid.x, rows <= 128 * grid.y,
    ))]
    pub fn project_twice(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], out: DisjointSlice<Quad, Grid>, d: &[Quad],
        d_scales: &[u16], more: DisjointSlice<Quad, Grid>, rows: u32, columns: u32, more_columns: u32, steps: u32,
    ) {
        static mut PIECES: SharedArray<Quad, 3072> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 384> = SharedArray::UNINIT;
        static mut COLUMN_SCALES: SharedArray<u16, 12> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
        let (row, column) = tile(128);
        let second = column >= columns;
        let tile = Tile {
            pieces: shared!(PIECES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
        };
        let (first, keep) = (evict_first(), evict_last());
        let a = Matrix {
            codes: a, scales: a_scales, at: 0, stride: steps * 4, scales_at: 0, scales_stride: steps, rows,
        };
        let (codes, scales, width) =
            if second { (d, d_scales, more_columns as usize) } else { (b, b_scales, columns) };
        let column = if second { column - columns } else { column };
        let b = Matrix { codes, scales, rows: width, ..a };
        multiply_tile(&tile, a, b, row, column, steps, keep, keep);
        if second {
            tile.write(more, row, column, rows, width, first);
        } else {
            tile.write(out, row, column, rows, width, first);
        }
    }
}

/// `rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, true, false, false>`: the queries of 512 numbers for each head.
/// The last 64 of a head's are turned by the row's position.
#[cuda_module]
pub mod project_queries {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == 4 * steps * positions.len(), a_scales.len() == steps * positions.len(),
        8 * out.len() == columns * positions.len(), frequencies.len() == 32, columns <= 128 * grid.x,
        positions.len() <= 128 * grid.y,
    ))]
    pub fn project_queries(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], out: DisjointSlice<Quad, Grid>, positions: &[i32],
        frequencies: &[f32], columns: u32, steps: u32, first: u32,
    ) {
        static mut PIECES: SharedArray<Quad, 3072> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 384> = SharedArray::UNINIT;
        static mut COLUMN_SCALES: SharedArray<u16, 12> = SharedArray::UNINIT;
        let _ = launch;
        let (columns, steps, first) = (columns as usize, steps as usize, first as usize);
        let rows = positions.len();
        let (row, column) = tile(128);
        let tile = Tile {
            pieces: shared!(PIECES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
        };
        let (drop, keep) = (evict_first(), evict_last());
        let a = Matrix {
            codes: a, scales: a_scales, at: 0, stride: steps * 4, scales_at: 0, scales_stride: steps, rows,
        };
        let b = Matrix {
            codes: b, scales: b_scales, at: first * steps * 4, scales_at: first / 32 * steps, rows: columns, ..a
        };
        multiply_tile(&tile, a, b, row, column, steps, keep, keep);
        if column % 512 == 384 {
            let thread = thread::threadIdx_x() as usize;
            let frequency = frequencies[thread % 32];
            let mut r = thread / 32;
            while r < 128 {
                if row + r < rows {
                    let (sine, cosine) = sin_cos(positions[row + r] as f32 * frequency);
                    let word = tile.word(r * 64 + 32 + thread % 32);
                    let (x, y) = two(unsafe { *word });
                    let turned = (cosine.mul_add(x, -times(sine, y)), cosine.mul_add(y, times(sine, x)));
                    unsafe { *word = pair(turned.0, turned.1) };
                }
                r += 8;
            }
            thread::sync_threads();
        }
        tile.write(out, row, column, rows, columns, drop);
    }
}

/// What the kernels below that a launch runs for several groups of heads need to know: how many columns a group has in
/// the left matrix, in pieces of 16, how many of all groups together, and in the result; where its part of the right
/// matrix starts, and how many rows on that of the next group does. The grid has a row for each group, with all
/// blocks of its product, one row of them after the other.
macro_rules! project_groups {
    ($(#[$doc:meta])* $name:ident, $policy:ident) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                a.len() == a_steps * 4 * rows, a_scales.len() == a_steps * rows, 4 * codes.len() == rows * all_columns,
                32 * scales.len() == rows * all_columns, rows * columns <= 16384 * grid.x,
                all_columns <= group_columns * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], mut codes: DisjointSlice<u32, Grid>,
                mut scales: DisjointSlice<u8, Grid>, rows: u32, columns: u32, steps: u32, a_steps: u32, a_group: u32,
                all_columns: u32, group_columns: u32, first: u32, b_group: u32,
            ) {
                static mut PIECES: SharedArray<Quad, 3072> = SharedArray::UNINIT;
                static mut ROW_SCALES: SharedArray<u16, 384> = SharedArray::UNINIT;
                static mut COLUMN_SCALES: SharedArray<u16, 12> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
                let (across, group) = (columns.div_ceil(128), thread::blockIdx_y() as usize);
                let down = thread::gridDim_x() as usize / across;
                let (row, column) = tile_of(thread::blockIdx_x() as usize, across, down, 128);
                let first = first as usize + group * b_group as usize;
                let tile = Tile {
                    pieces: shared!(PIECES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
                };
                let a = Matrix {
                    codes: a, scales: a_scales, at: group * a_group as usize * 4, stride: a_steps as usize * 4,
                    scales_at: group * a_group as usize, scales_stride: a_steps as usize, rows,
                };
                let b = Matrix {
                    codes: b, scales: b_scales, at: first * steps * 4, stride: steps * 4, scales_at: first / 32 * steps,
                    scales_stride: steps, rows: columns,
                };
                multiply_tile(&tile, a, b, row, column, steps, $policy(), evict_last());
                let thread = thread::threadIdx_x() as usize;
                let (all, group) = (all_columns as usize, group * group_columns as usize);
                let (lane, unit) = (thread & 7, thread >> 3 & 31);
                each!(k in 16 {
                    let u = k * 32 + unit;
                    let (r, block) = (u >> 2, u & 3);
                    // A warp has one row, so that all of its lanes come here or none.
                    if row + r < rows {
                        let at = r * 64 + block * 16 + lane * 2;
                        let (low, high) = unsafe { (*tile.word(at), *tile.word(at + 1)) };
                        let (code, scale) = fp8_of_block(low, high);
                        let c = column + block * 32;
                        if c < columns {
                            put!(codes, ((row + r) * all + group + c) / 4 + lane, code);
                            if lane == 0 {
                                put!(scales, ((row + r) * all + group + c) / 32, scale as u8);
                            }
                        }
                    }
                });
            }
        }
    };
}

project_groups! {
    /// `rt_prefill_mxfp8_128x128_k64_s3_kernel<true, true, false, false, false>`: the product of each group of heads
    /// with its own matrix, as e4m3 with a scale for each 32 numbers. A step is 64 columns: `a_steps` make a row of the
    /// left matrix, of which a group starts `a_group` after the one before and has `steps`. Its rows in the right
    /// matrix start at `first`, and `b_group` on for each group. A row of the result has `all_columns`, and a group
    /// starts there `group_columns` after the one before.
    project_groups, evict_last
}
project_groups! {
    /// `rt_prefill_mxfp8_128x128_k64_s3_kernel<true, true, false, false, true>`: the same, but L2 may drop the left
    /// matrix first.
    project_groups_once, evict_first
}

/// The SwiGLU of two sums, which are rounded to bf16 first, as is the result.
#[inline(always)]
fn swiglu(gate: f32, up: f32) -> f32 {
    let gate = two(pair(gate, 0.0)).0.min(10.0);
    let up = two(pair(up, 0.0)).0.min(10.0).max(-10.0);
    let gate = gate / (1.0 + exp(-gate));
    two(pair(times(gate, up), 0.0)).0
}

/// `rt_prefill_shared_w1w3_128x64_k64_s3_kernel` (:587): the shared expert's first two matrices and the SwiGLU of their
/// products, as e4m3 with a scale for each 32 numbers. A block has 64 columns of both, and a warp 32 by 32 of the sums.
#[cuda_module]
pub mod project_shared {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        b.len() == 4 * steps * columns, d.len() == 4 * steps * columns, 32 * b_scales.len() == steps * columns,
        32 * d_scales.len() == steps * columns, 16 * codes.len() == rows * columns, 32 * scales.len() == rows * columns,
        columns <= 64 * grid.x, rows <= 128 * grid.y,
    ))]
    pub fn project_shared(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], d: &[Quad], d_scales: &[u16],
        mut codes: DisjointSlice<Quad, Grid>, mut scales: DisjointSlice<u8, Grid>, rows: u32, columns: u32, steps: u32,
        a_steps: u32, a_scale_steps: u32,
    ) {
        static mut STAGES: SharedArray<Quad, 3072> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 384> = SharedArray::UNINIT;
        static mut GATE_SCALES: SharedArray<u16, 6> = SharedArray::UNINIT;
        static mut UP_SCALES: SharedArray<u16, 6> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
        let (row, column) = tile(64);
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread >> 5 & 7, thread & 31);
        let (group, t) = (lane >> 2, lane & 3);
        let (first_row, first_column) = ((warp >> 1) * 32, (warp & 1) * 32);
        let (r, c) = (thread >> 2 & 63, thread & 3);
        let (drop, keep) = (evict_first(), evict_last());
        let a = Matrix {
            codes: a, scales: a_scales, at: 0, stride: a_steps as usize * 4, scales_at: 0,
            scales_stride: a_scale_steps as usize, rows,
        };
        let gate = Matrix { codes: b, scales: b_scales, stride: steps * 4, scales_stride: steps, rows: columns, ..a };
        let up = Matrix { codes: d, scales: d_scales, ..gate };
        let pieces: *mut [Quad; 3072] = shared!(STAGES);
        let mut gates = [[[0.0f32; 4]; 4]; 2];
        let mut ups = [[[0.0f32; 4]; 4]; 2];
        in_three_stages(
            steps,
            |stage, step| {
                let from = step * PIECES + c;
                let piece = |at: usize| unsafe { &raw mut (*pieces)[at] };
                a.copy(piece(stage * 512 + swizzle(r, c)), row + r, from, keep);
                a.copy(piece(stage * 512 + swizzle(r + 64, c)), row + r + 64, from, keep);
                gate.copy(piece(1536 + stage * 256 + swizzle(r, c)), column + r, from, keep);
                up.copy(piece(2304 + stage * 256 + swizzle(r, c)), column + r, from, keep);
                unsafe { cp_async_commit_group() };
                if thread < 128 {
                    unsafe { ROW_SCALES[stage * 128 + thread] = a.scale(row + thread < rows, row + thread, step) };
                } else if thread < 130 {
                    let block = column / 32 + thread - 128;
                    let there = block < columns / 32;
                    unsafe {
                        GATE_SCALES[stage * 2 + thread - 128] = gate.scale(there, block, step);
                        UP_SCALES[stage * 2 + thread - 128] = up.scale(there, block, step);
                    }
                }
            },
            |stage| {
                let mut of_rows = [0u32; 2];
                each!(i in 2 {
                    let at = stage * 128 + first_row + i * 16 + group + (t & 1) * 8;
                    of_rows[i] = unsafe { ROW_SCALES[at] } as u32;
                });
                let of_gate = unsafe { GATE_SCALES[stage * 2 + (warp & 1)] } as u32;
                let of_up = unsafe { UP_SCALES[stage * 2 + (warp & 1)] } as u32;
                macro_rules! half {
                    ($half:literal) => {
                        let one = left(pieces, stage * 512, first_row, $half, lane);
                        let other = left(pieces, stage * 512, first_row + 16, $half, lane);
                        let x = [one, other];
                        each!(j in 2 {
                            let at = first_column + j * 16;
                            let g = right(pieces, 1536 + stage * 256, at, $half, lane);
                            let u = right(pieces, 2304 + stage * 256, at, $half, lane);
                            each!(i in 2 {
                                multiply::<$half>(&mut gates[i][j * 2], x[i], [g[0], g[1]], of_rows[i], of_gate);
                                multiply::<$half>(&mut gates[i][j * 2 + 1], x[i], [g[2], g[3]], of_rows[i], of_gate);
                                multiply::<$half>(&mut ups[i][j * 2], x[i], [u[0], u[1]], of_rows[i], of_up);
                                multiply::<$half>(&mut ups[i][j * 2 + 1], x[i], [u[2], u[3]], of_rows[i], of_up);
                            });
                        });
                    };
                }
                half!(0);
                half!(1);
            },
        );
        each!(k in 4 {
            let (i, upper) = (k / 2, k % 2);
            let r = first_row + i * 16 + group + upper * 8;
            let mut values = [(0.0f32, 0.0f32); 4];
            let mut most = 0.0f32;
            each!(j in 4 {
                let (g, u) = (gates[i][j], ups[i][j]);
                values[j] = (swiglu(g[upper * 2], u[upper * 2]), swiglu(g[upper * 2 + 1], u[upper * 2 + 1]));
                most = most.max(values[j].0.abs().max(values[j].1.abs()));
            });
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            let scale = scale_for_fp8(most);
            let by = inverse(scale);
            each!(j in 4 {
                let code = |value: f32| fp8((value * by).min(448.0).max(-448.0));
                let at = r * 64 + first_column + j * 8 + t * 2;
                let to = unsafe { (&raw mut (*pieces)[at / 16] as *mut u16).add(at % 16 / 2) };
                unsafe { *to = (code(values[j].0) | code(values[j].1) << 8) as u16 };
            });
            if t == 0 && row + r < rows {
                put!(scales, ((row + r) * columns + column + first_column) / 32, scale as u8);
            }
        });
        thread::sync_threads();
        each!(k in 2 {
            let u = k * 256 + thread;
            if row + u / 4 < rows {
                let to = place!(codes, ((row + u / 4) * columns + column) / 16 + u % 4, 1);
                unsafe { store4(to, (*pieces)[u], drop) };
            }
        });
    }
}

/// The products of 64 rows of `a` in bf16, from `row` on, with 128 rows of `b`, from `column` on. Each warp has 32 by
/// 32 of them. There are two stages, and the next one is filled while the block multiplies the other. `ahead(step)`
/// runs with the copies of a step, and `ready(what it gave, place, row, step)` once the thread's copies have come, for
/// each piece of `a` that it copied. Pieces of 16 bytes of a row are swizzled by eight.
#[inline(always)]
fn multiply_wide(
    left: *mut [Quad; 1024], right: *mut [Quad; 2048], a: &[Quad], b: &[Quad], rows: usize, columns: usize,
    steps: usize,
    row: usize, column: usize, ahead: impl Fn(usize) -> Quad, mut ready: impl FnMut(Quad, *mut Quad, usize, usize),
) -> [[[f32; 4]; 4]; 2] {
    let thread = thread::threadIdx_x() as usize;
    let (warp, lane) = (thread >> 5 & 7, thread & 31);
    let (first_row, first_column) = ((warp >> 2) * 32, (warp & 3) * 32);
    let (r, c) = (thread >> 3 & 31, thread & 7);
    let (drop, keep) = (evict_first(), evict_last());
    let of_a = |stage: usize, r: usize, c: usize| unsafe { &raw mut (*left)[stage * 512 + r * 8 + (c ^ r & 7)] };
    let of_b = |stage: usize, r: usize, c: usize| unsafe { &raw mut (*right)[stage * 1024 + r * 8 + (c ^ r & 7)] };
    macro_rules! load {
        ($stage:expr, $step:expr) => {{
            let (stage, step): (usize, usize) = ($stage, $step);
            each!(k in 2 {
                let r = r + k * 32;
                unsafe {
                    if row + r < rows {
                        copy4(of_a(stage, r, c), &a[((row + r) * steps + step) * 8 + c], drop);
                    } else {
                        *of_a(stage, r, c) = NOTHING;
                    }
                }
            });
            each!(k in 4 {
                let r = r + k * 32;
                unsafe {
                    if column + r < columns {
                        copy4(of_b(stage, r, c), &b[((column + r) * steps + step) * 8 + c], keep);
                    } else {
                        *of_b(stage, r, c) = NOTHING;
                    }
                }
            });
            let given = ahead(step);
            unsafe { cp_async_commit_group() };
            given
        }};
    }
    macro_rules! wait {
        ($given:expr, $stage:expr, $step:expr) => {
            unsafe { cp_async_wait_group(0) };
            ready($given, of_a($stage, r, c), r, $step);
            ready($given, of_a($stage, r + 32, c), r + 32, $step);
            thread::sync_threads();
        };
    }
    let mut sums = [[[0.0f32; 4]; 4]; 2];
    if steps > 0 {
        let given = load!(0, 0);
        wait!(given, 0, 0);
    }
    let (mut stage, mut step) = (0, 0);
    while step < steps {
        let more = step + 1 < steps;
        let given = if more { load!(stage ^ 1, step + 1) } else { NOTHING };
        each!(k in 4 {
            let mut x = [[0u32; 4]; 2];
            each!(i in 2 {
                let from = of_a(stage, first_row + i * 16 + (lane & 15), k * 2 + (lane >> 4));
                x[i] = unsafe { wmma::ldmatrix_x4(from as *const u32) };
            });
            each!(j in 2 {
                let from = of_b(stage, first_column + j * 16 + (lane >> 3 & 1) * 8 + (lane & 7), k * 2 + (lane >> 4));
                let y = unsafe { wmma::ldmatrix_x4(from as *const u32) };
                each!(i in 2 {
                    unsafe {
                        sums[i][j * 2] = wmma::mma_m16n8k16_f32_bf16(sums[i][j * 2], x[i], [y[0], y[2]]);
                        sums[i][j * 2 + 1] = wmma::mma_m16n8k16_f32_bf16(sums[i][j * 2 + 1], x[i], [y[1], y[3]]);
                    }
                });
            });
        });
        if more {
            wait!(given, stage ^ 1, step + 1);
        }
        stage ^= 1;
        step += 1;
    }
    sums
}

/// Calls `to(place, one, two)` for each two sums of the lane that are in the result, with the place of the first
/// divided by two.
#[inline(always)]
fn each_two(
    sums: [[[f32; 4]; 4]; 2], row: usize, column: usize, rows: usize, columns: usize, mut to: impl FnMut(usize, f32,
    f32),
) {
    let thread = thread::threadIdx_x() as usize;
    let (warp, group, t) = (thread >> 5 & 7, thread >> 2 & 7, thread & 3);
    each!(i in 2 {
        let r = row + (warp >> 2) * 32 + i * 16 + group;
        each!(j in 4 {
            let c = column + (warp & 3) * 32 + j * 8 + t * 2;
            if r < rows && c + 1 < columns {
                to((r * columns + c) / 2, sums[i][j][0], sums[i][j][1]);
            }
            if r + 8 < rows && c + 1 < columns {
                to(((r + 8) * columns + c) / 2, sums[i][j][2], sums[i][j][3]);
            }
        });
    });
}

/// The square root of the softplus, which is how strongly the router wants an expert.
#[inline(always)]
fn strength(sum: f32) -> f32 {
    (if sum > 20.0 { sum } else { log_one_more(exp(sum)) }).sqrt()
}

macro_rules! project {
    ($(#[$doc:meta])* $name:ident($($by:ident)?) -> $out:ty, |$slice:ident, $at:ident, $a:ident, $b:ident, $drop:ident|
        $write:block) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                a.len() == 8 * steps * rows, b.len() == 8 * steps * columns, 2 * out.len() == rows * columns,
                columns <= 128 * grid.x, rows <= 64 * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], b: &[Quad], out: DisjointSlice<$out, Grid>, rows: u32, columns: u32, steps: u32,
                $($by: f32,)?
            ) {
                static mut LEFT: SharedArray<Quad, 1024> = SharedArray::UNINIT;
                static mut RIGHT: SharedArray<Quad, 2048> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
                let (row, column) = (thread::blockIdx_y() as usize * 64, thread::blockIdx_x() as usize * 128);
                if row >= rows || column >= columns {
                    return;
                }
                let sums = multiply_wide(
                    shared!(LEFT), shared!(RIGHT), a, b, rows, columns, steps, row, column, |_| NOTHING, |_, _, _,
                    _| (),
                );
                let $drop = evict_first();
                let mut $slice = out;
                each_two(sums, row, column, rows, columns, |$at, $a, $b| $write);
            }
        }
    };
}

project! {
    /// `rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, false>` (:900): the product of two matrices in bf16. The result
    /// is the square root of its softplus.
    project_scores() -> [u32; 2], |out, at, one, two, drop| {
        let to = place!(out, at, 1);
        unsafe { store2_past_l1(to, [strength(one).to_bits(), strength(two).to_bits()], drop) }
    }
}
project! {
    /// `rt_prefill_bf16_64x128_k64_opt_kernel<false, 0, false>`: the product, times a number.
    project_wide(by) -> [u32; 2], |out, at, one, two, drop| {
        let to = place!(out, at, 1);
        unsafe { store2_past_l1(to, [(one * by).to_bits(), (two * by).to_bits()], drop) }
    }
}
project! {
    /// `rt_prefill_bf16_64x128_k64_opt_kernel<true, 0, false>`: the product, times a number, in bf16.
    project_narrow(by) -> u32, |out, at, one, two, _drop| { put!(out, at, pair(one * by, two * by)) }
}

/// `rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, true>`: the router with the norm of its input, which mHC gives
/// before it's scaled, and the inverse of its size. Each of the three blocks that have the same rows writes a third of
/// them as e4m3 with a scale for each 32 numbers: codes and scales apart, and together, each if there is a place for
/// them.
#[cuda_module]
pub mod project_scores_of_norm {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == 640 * inverses.len(), b.len() == 640 * 384, out.len() == 192 * inverses.len(), weight.len() == 640,
        3 <= grid.x, inverses.len() <= 64 * grid.y,
    ))]
    pub fn project_scores_of_norm(
        a: &[Quad], b: &[Quad], mut out: DisjointSlice<[u32; 2], Grid>, weight: &[Quad], inverses: &[f32],
        mut codes: DisjointSlice<[u32; 2], Grid>, mut scales: DisjointSlice<u8, Grid>,
        mut together: DisjointSlice<[u32; 2], Grid>, stride: u32,
    ) {
        static mut LEFT: SharedArray<Quad, 1024> = SharedArray::UNINIT;
        static mut RIGHT: SharedArray<Quad, 2048> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, stride) = (inverses.len(), stride as usize);
        let (row, column) = (thread::blockIdx_y() as usize * 64, thread::blockIdx_x() as usize * 128);
        if row >= rows || column >= 384 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (r, c) = (row + (thread >> 3 & 31), thread & 7);
        let one = if r < rows { inverses[r] } else { 0.0 };
        let other = if r + 32 < rows { inverses[r + 32] } else { 0.0 };
        let sums = multiply_wide(
            shared!(LEFT), shared!(RIGHT), a, b, rows, 384, HIDDEN / 64, row, column,
            |step| weight[step * 8 + c],
            |weight, tile, r, step| {
                let second = r >= 32;
                let by = if second { other } else { one };
                let r = row + r;
                let (x, w) = (unsafe { *tile }, weight);
                let norm = |x: u32, w: u32| {
                    let (x, w) = (two(x), two(w));
                    pair(w.0 * (x.0 * by), w.1 * (x.1 * by))
                };
                let y = [norm(x.0, w.0), norm(x.1, w.1), norm(x.2, w.2), norm(x.3, w.3)];
                unsafe { *tile = Quad(y[0], y[1], y[2], y[3]) };
                if ((thread >> 5) + if second { 8 } else { 0 }) % 3 != column / 128 {
                    return;
                }
                let y = [two(y[0]), two(y[1]), two(y[2]), two(y[3])];
                let mut most = 0.0f32;
                each!(k in 4 { most = most.max(y[k].0.abs().max(y[k].1.abs())); });
                most = most.max(warp::shuffle_xor_f32(most, 1));
                most = most.max(warp::shuffle_xor_f32(most, 2));
                if r >= rows {
                    return;
                }
                let scale = scale_for_fp8(most);
                let by = inverse(scale);
                let code = |y: (f32, f32)| {
                    let within = |y: f32| (y * by).min(448.0).max(-448.0);
                    convert::cvt_rn_satfinite_e4m3x2_f32(within(y.0), within(y.1)) as u32
                };
                let all = [code(y[0]) | code(y[1]) << 16, code(y[2]) | code(y[3]) << 16];
                let at = step * 8 + c;
                if codes.len() > 0 {
                    put!(codes, r * (HIDDEN / 8) + at, all);
                }
                if together.len() > 0 {
                    put!(together, r * (stride / 8) + at, all);
                }
                if c & 3 == 0 {
                    let block = at / 4;
                    if scales.len() > 0 {
                        put!(scales, r * (HIDDEN / 32) + block, scale as u8);
                    }
                    if together.len() > 0 {
                        let to: *mut [u32; 2] = place!(together, r * (stride / 8) + (HIDDEN + block) / 8, 1);
                        unsafe { *(to as *mut u8).add((HIDDEN + block) % 8) = scale as u8 };
                    }
                }
            },
        );
        let drop = evict_first();
        each_two(sums, row, column, rows, 384, |at, one, two| {
            let to = place!(out, at, 1);
            unsafe { store2_past_l1(to, [strength(one).to_bits(), strength(two).to_bits()], drop) }
        });
    }
}

/// The shared memory of a block that has up to 128 rows and 32 columns: four stages of both matrices, or the product as
/// bf16, and the scales.
struct Narrow {
    pieces: *mut [Quad; 2560],
    row_scales: *mut [u16; 512],
    column_scales: *mut [u16; 8],
}

/// Multiplies all rows of `a`, up to 128, with 32 rows of the right matrix: 16 of `b` and 16 of `d`. Each warp has 16
/// rows of them. While the block multiplies with one stage, two more are complete or on their way, and the fourth is
/// asked for.
#[inline(always)]
fn multiply_narrow(room: &Narrow, a: Matrix, b: Matrix, d: Matrix, steps: usize) -> [[f32; 4]; 4] {
    let thread = thread::threadIdx_x() as usize;
    let (warp, lane) = (thread >> 5 & 7, thread & 31);
    let (group, t) = (lane >> 2, lane & 3);
    let first = warp * 16;
    let keep = evict_last();
    let (r, c) = (thread >> 2 & 63, thread & 3);
    let piece = |at: usize| unsafe { &raw mut (*room.pieces)[at] };
    // The rows after the last one that a warp multiplies with it are zeros in all stages.
    let end = a.rows.next_multiple_of(16).min(128);
    each!(stage in 4 {
        unsafe {
            if thread < (end - a.rows) * 4 {
                *piece(stage * 512 + (a.rows + r) * 4 + c) = NOTHING;
            }
            if thread < end - a.rows {
                (*room.row_scales)[stage * 128 + a.rows + thread] = ONES;
            }
        }
    });
    let copy = |stage: usize, step: usize| {
        let from = step * PIECES + c;
        unsafe {
            if r < a.rows {
                copy4(piece(stage * 512 + swizzle(r, c)), &a.codes[a.at + r * a.stride + from], keep);
            }
            if r + 64 < a.rows {
                copy4(piece(stage * 512 + swizzle(r + 64, c)), &a.codes[a.at + (r + 64) * a.stride + from], keep);
            }
            if r < 32 {
                let of = if r < 16 { b } else { d };
                copy4(piece(2048 + stage * 128 + swizzle(r, c)), &of.codes[of.at + (r & 15) * of.stride + from], keep);
            }
            cp_async_commit_group();
            if thread < a.rows {
                (*room.row_scales)[stage * 128 + thread] = a.scales[a.scales_at + thread * a.scales_stride + step];
            }
            if thread >= 254 {
                let of = if thread == 254 { b } else { d };
                (*room.column_scales)[stage * 2 + thread - 254] = of.scales[of.scales_at + step];
            }
        }
    };
    let wait = |next: usize| {
        unsafe {
            if next + 2 < steps {
                cp_async_wait_group(2);
            } else if next + 1 < steps {
                cp_async_wait_group(1);
            } else {
                cp_async_wait_group(0);
            }
        }
        thread::sync_threads();
    };
    let mut sums = [[0.0f32; 4]; 4];
    let mut run = |stage: usize, step: usize| {
        if step >= steps {
            return;
        }
        if step + 3 < steps {
            copy(stage + 3 & 3, step + 3);
        }
        if first < a.rows {
            let of_a = unsafe { (*room.row_scales)[stage * 128 + first + group + (t & 1) * 8] } as u32;
            let of_b = unsafe { (*room.column_scales)[stage * 2] } as u32;
            let of_d = unsafe { (*room.column_scales)[stage * 2 + 1] } as u32;
            macro_rules! half {
                ($half:literal) => {
                    let x = left(room.pieces, stage * 512, first, $half, lane);
                    let y = right(room.pieces, 2048 + stage * 128, 0, $half, lane);
                    let z = right(room.pieces, 2048 + stage * 128, 16, $half, lane);
                    multiply::<$half>(&mut sums[0], x, [y[0], y[1]], of_a, of_b);
                    multiply::<$half>(&mut sums[1], x, [y[2], y[3]], of_a, of_b);
                    multiply::<$half>(&mut sums[2], x, [z[0], z[1]], of_a, of_d);
                    multiply::<$half>(&mut sums[3], x, [z[2], z[3]], of_a, of_d);
                };
            }
            half!(0);
            half!(1);
        }
        wait(step + 1);
    };
    each!(stage in 3 {
        if stage < steps {
            copy(stage, stage);
        }
    });
    wait(0);
    let mut step = 0;
    while step < steps {
        run(0, step);
        run(1, step + 1);
        run(2, step + 2);
        run(3, step + 3);
        step += 4;
    }
    sums
}

impl Narrow {
    /// Two numbers of the product: 16 pairs to a row.
    #[inline(always)]
    fn word(&self, at: usize) -> *mut u32 {
        unsafe { (&raw mut (*self.pieces)[at / 4] as *mut u32).add(at % 4) }
    }

    /// Leaves the product in shared memory.
    #[inline(always)]
    fn keep(&self, sums: [[f32; 4]; 4], rows: usize) {
        let thread = thread::threadIdx_x() as usize;
        let (first, group, t) = ((thread >> 5 & 7) * 16, thread >> 2 & 7, thread & 3);
        if first < rows {
            each!(j in 4 {
                unsafe {
                    *self.word((first + group) * 16 + j * 4 + t) = pair(sums[j][0], sums[j][1]);
                    *self.word((first + group + 8) * 16 + j * 4 + t) = pair(sums[j][2], sums[j][3]);
                }
            });
        }
        thread::sync_threads();
    }
}

/// Turns a block of 32 columns to e4m3 with a scale for each row. `of(row, unit)` gives four of its numbers as bf16,
/// and `to(row, unit, codes, scale)` writes them.
#[inline(always)]
fn quantize(rows: usize, of: impl Fn(usize, usize) -> [u32; 2], mut to: impl FnMut(usize, usize, u32, u32)) {
    let thread = thread::threadIdx_x() as usize;
    let mut first = (thread >> 5) * 4;
    while first < rows {
        let (row, unit) = (first + (thread >> 3 & 3), thread & 7);
        let [low, high] = of(row, unit);
        let (code, scale) = fp8_of_block(low, high);
        if row < rows {
            to(row, unit, code, scale);
        }
        first += 32;
    }
}

/// `rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::Bf16>` (:1599): what `project_twice` does, for up to 128 rows.
#[cuda_module]
pub mod project_twice_narrow {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows <= 128, a.len() == 4 * steps * rows, a_scales.len() == steps * rows, b.len() == 4 * steps * columns,
        d.len() == 4 * steps * more_columns, 8 * out.len() == rows * columns, 8 * more.len() == rows * more_columns,
        columns + more_columns <= 32 * grid.x,
    ))]
    pub fn project_twice_narrow(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], mut out: DisjointSlice<Quad>, d: &[Quad],
        d_scales: &[u16], mut more: DisjointSlice<Quad>, rows: u32, columns: u32, more_columns: u32, steps: u32,
    ) {
        static mut STAGES: SharedArray<Quad, 2560> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 512> = SharedArray::UNINIT;
        static mut COLUMN_SCALES: SharedArray<u16, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
        let column = thread::blockIdx_x() as usize * 32;
        let second = column >= columns;
        let (codes, scales, width) = if second { (d, d_scales, more_columns as usize) } else { (b, b_scales, columns) };
        let column = if second { column - columns } else { column };
        let room = Narrow {
            pieces: shared!(STAGES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
        };
        let a = Matrix {
            codes: a, scales: a_scales, at: 0, stride: steps * 4, scales_at: 0, scales_stride: steps, rows,
        };
        let b = Matrix { codes, scales, at: column * steps * 4, scales_at: column / 32 * steps, ..a };
        let sums = multiply_narrow(&room, a, b, Matrix { at: b.at + 16 * steps * 4, ..b }, steps);
        room.keep(sums, rows);
        let drop = evict_first();
        let mut u = thread::threadIdx_x() as usize;
        while u < rows * 4 {
            let at = (u / 4 * width + column) / 8 + u % 4;
            let value = unsafe { STAGES[u] };
            let to = if second { place!(more, at, 1) } else { place!(out, at, 1) };
            unsafe { store4(to, value, drop) };
            u += 256;
        }
    }
}

/// `rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::Quant>`: what `project_groups` does, for up to 128 rows.
#[cuda_module]
pub mod project_groups_narrow {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        rows <= 128, a.len() == a_steps * 4 * rows, a_scales.len() == a_steps * rows,
        4 * codes.len() == rows * all_columns, 32 * scales.len() == rows * all_columns, group_columns <= 32 * grid.x,
        all_columns <= group_columns * grid.y,
    ))]
    pub fn project_groups_narrow(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], mut codes: DisjointSlice<u32, Grid>,
        mut scales: DisjointSlice<u8, Grid>, rows: u32, steps: u32, a_steps: u32, a_group: u32, all_columns: u32,
        group_columns: u32, first: u32, b_group: u32,
    ) {
        static mut STAGES: SharedArray<Quad, 2560> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 512> = SharedArray::UNINIT;
        static mut COLUMN_SCALES: SharedArray<u16, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, steps, all) = (rows as usize, steps as usize, all_columns as usize);
        let group = thread::blockIdx_y() as usize;
        let column = thread::blockIdx_x() as usize * 32;
        let row = first as usize + group * b_group as usize + column;
        let room = Narrow {
            pieces: shared!(STAGES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
        };
        let a = Matrix {
            codes: a, scales: a_scales, at: group * a_group as usize * 4, stride: a_steps as usize * 4,
            scales_at: group * a_group as usize, scales_stride: a_steps as usize, rows,
        };
        let b = Matrix {
            codes: b, scales: b_scales, at: row * steps * 4, stride: steps * 4, scales_at: row / 32 * steps, ..a
        };
        let sums = multiply_narrow(&room, a, b, Matrix { at: b.at + 16 * steps * 4, ..b }, steps);
        room.keep(sums, rows);
        let column = group * group_columns as usize + column;
        quantize(
            rows,
            |row, unit| unsafe { [*room.word(row * 16 + unit * 2), *room.word(row * 16 + unit * 2 + 1)] },
            |row, unit, code, scale| {
                put!(codes, (row * all + column) / 4 + unit, code);
                if unit == 0 {
                    put!(scales, (row * all + column) / 32, scale as u8);
                }
            },
        );
    }
}

/// `rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::SharedSwiglu>`: what `project_shared` does, for up to 128 rows. A
/// block has 16 columns of both matrices. It leaves its half of 32 columns in `pairs`, and counts itself in `arrivals`.
/// The one that comes second turns both to e4m3 and sets the count back to zero.
#[cuda_module]
pub mod project_shared_narrow {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows <= 128, b.len() == 4 * steps * columns, d.len() == 4 * steps * columns, 32 * arrivals.len() == columns,
        4 * codes.len() == rows * columns, 32 * scales.len() == rows * columns, 2 * pairs.len() == 128 * columns,
        columns <= 16 * grid.x,
    ))]
    pub fn project_shared_narrow(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], d: &[Quad], d_scales: &[u16],
        mut codes: DisjointSlice<u32>, mut scales: DisjointSlice<u8>, mut pairs: DisjointSlice<u32>,
        arrivals: &[DeviceAtomicU32], rows: u32, columns: u32, steps: u32, a_steps: u32, a_scale_steps: u32,
    ) {
        static mut STAGES: SharedArray<Quad, 2560> = SharedArray::UNINIT;
        static mut ROW_SCALES: SharedArray<u16, 512> = SharedArray::UNINIT;
        static mut COLUMN_SCALES: SharedArray<u16, 8> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, columns, steps) = (rows as usize, columns as usize, steps as usize);
        let column = thread::blockIdx_x() as usize * 16;
        let room = Narrow {
            pieces: shared!(STAGES), row_scales: shared!(ROW_SCALES), column_scales: shared!(COLUMN_SCALES),
        };
        let a = Matrix {
            codes: a, scales: a_scales, at: 0, stride: a_steps as usize * 4, scales_at: 0,
            scales_stride: a_scale_steps as usize, rows,
        };
        let block = column / 32;
        let b = Matrix {
            codes: b, scales: b_scales, at: column * steps * 4, stride: steps * 4, scales_at: block * steps, ..a
        };
        let sums = multiply_narrow(&room, a, b, Matrix { codes: d, scales: d_scales, ..b }, steps);
        let thread = thread::threadIdx_x() as usize;
        let (first, group, t) = ((thread >> 5 & 7) * 16, thread >> 2 & 7, thread & 3);
        if first < rows {
            each!(upper in 2 {
                let row = first + group + upper * 8;
                if row < rows {
                    each!(j in 2 {
                        let (gate, up) = (sums[j], sums[j + 2]);
                        let one = swiglu(gate[upper * 2], up[upper * 2]);
                        let two = swiglu(gate[upper * 2 + 1], up[upper * 2 + 1]);
                        put!(pairs, (row * columns + column) / 2 + j * 4 + t, pair(one, two));
                    });
                }
            });
        }
        // The barrier hands the block's half to its first thread, and the counter hands it to the last block.
        fence::threadfence();
        thread::sync_threads();
        if thread == 0 {
            let last = arrive(&arrivals[block]) + 1 == 2;
            if last {
                arrivals[block].store(0, Relaxed);
            }
            unsafe { LAST[0] = last as u32 };
        }
        thread::sync_threads();
        if unsafe { LAST[0] } == 0 {
            return;
        }
        let base: *mut u32 = place!(pairs, 0, 128 * columns / 2);
        quantize(
            rows,
            // The rows of a warp are below the next multiple of 32, and so below 128.
            |row, unit| unsafe {
                load2_past_l1(base.add((row * columns + block * 32) / 2 + unit * 2) as *const [u32; 2])
            },
            |row, unit, code, scale| {
                put!(codes, (row * columns + block * 32) / 4 + unit, code);
                if unit == 0 {
                    put!(scales, row * (columns / 32) + block, scale as u8);
                }
            },
        );
    }
}
