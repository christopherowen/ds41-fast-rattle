//! The dense layers of a decode step: e4m3 codes times e4m3 weights, for up to 64 rows in a block. 32 elements of a row
//! share a ue8m0 scale, and 32 rows of the weights share theirs.
//!
//! All kernels but `keys_*` stand for `rt_linear_mxfp8_tc_decode_p12_kernel` (include/ds41_decode_fused.cuh:4358) with
//! different template arguments. A block has a tile of rows and one of columns. It asks for a step of 6, 8 or 16 groups
//! of 32 inner elements while it multiplies the one before. In a wide kernel, the threads keep the next step of the
//! weights in registers instead. Every kernel may start before the one that makes `x` has ended: it asks for the first
//! weights, and then waits for that. In a launch that must not start early, the wait and its counterpart do nothing.
//!
//! The inner sizes `k`, `w_column`, `w_columns`, `x_stride` and `x_group` count groups of 32 elements. A launch may
//! multiply several groups of columns at once, one for each `blockIdx.z`: `x_group` further on in a row of `x`,
//! `w_group` rows on in `w`, and `y_group` elements on in a row of the result.

use crate::span::Sink;
use crate::tools::{
    copy_8, evict_first, largest, largest_of_eight, load_16, scale_for, scale_for_e2m1, sin_cos, start_next_kernel,
    to_e2m1, value_of, wait_for_kernel, whole,
};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::wmma::{ldmatrix_x2, ldmatrix_x4, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, thread,
};
use ds41_common::inverse;

/// Where word `word` of a row lies in shared memory. The words of a row change places from row to row, so that the lanes
/// of a warp read from different banks. With `halves`, those with even numbers come first in every 16.
#[inline(always)]
fn place(row: usize, word: usize, mask: usize, halves: bool) -> usize {
    let word = if halves { word & !15 | (word & 1) << 3 | word >> 1 & 7 } else { word };
    word ^ row & mask
}

/// The bits of a row's number that change the places of its words, for rows of `width` words.
#[inline(always)]
fn mask_of(width: usize) -> usize {
    if width % 8 == 0 { 7 } else { 3 }
}

/// Starts to copy `rows` rows with `words` words of 16 bytes each to a tile whose rows have `width`.
///
/// # Safety
/// Nobody touches the tile until the copies have arrived.
#[inline(always)]
unsafe fn ask(
    to: *mut u128, from: &[u128], first: usize, stride: usize, rows: usize, words: usize, width: usize, thread: usize,
    threads: usize,
) {
    let mut at = thread;
    while at < rows * words {
        let (row, word) = (at / words, at % words);
        let from = &from[first + row * stride + word];
        unsafe {
            let to = to.add(row * width + place(row, word, mask_of(width), false));
            cp_async_cg_16(to as *mut u32, from as *const u128 as *const u32);
        }
        at += threads;
    }
}

/// Puts zeros into the rows of a tile from `rows` on, which the output lacks, with a scale of one.
///
/// # Safety
/// Nobody else touches the tiles until the next barrier.
#[inline(always)]
unsafe fn pad(
    tiles: *mut u128, scales: *mut u8, rows: usize, tall: usize, step: usize, stages: usize, thread: usize,
    threads: usize,
) {
    let mut at = rows * step * 2 + thread;
    while at < tall * step * 2 {
        let mut stage = 0;
        while stage < stages {
            unsafe { *tiles.add(stage * tall * step * 2 + at) = 0 };
            stage += 1;
        }
        at += threads;
    }
    let mut at = rows * step + thread;
    while at < tall * step {
        let mut stage = 0;
        while stage < stages {
            unsafe { *scales.add(stage * tall * step + at) = 127 };
            stage += 1;
        }
        at += threads;
    }
}

/// Copies the scales of `rows` rows with `groups` groups each to a tile whose rows have `step`.
///
/// # Safety
/// Nobody else touches the tile until the next barrier.
#[inline(always)]
unsafe fn take_scales(
    to: *mut u8, from: &[u8], first: usize, stride: usize, rows: usize, groups: usize, step: usize, thread: usize,
    threads: usize,
) {
    let mut at = thread;
    while at < rows * groups {
        let (row, group) = (at / groups, at % groups);
        unsafe { *to.add(row * step + group) = from[first + row * stride + group] };
        at += threads;
    }
}

/// Starts to copy the scales of `rows` rows, eight at a time.
///
/// # Safety
/// Nobody touches the tile until the copies have arrived.
#[inline(always)]
unsafe fn ask_scales(
    to: *mut u8, from: &[u64], first: usize, stride: usize, rows: usize, step: usize, thread: usize,
) {
    let eights = step / 8;
    if thread < rows * eights {
        let from = &from[(first + thread / eights * stride) / 8 + thread % eights];
        unsafe { copy_8((to as *mut u64).add(thread), from) };
    }
}

/// Loads a thread's words of the next step of the weights, for `rows` of their rows: `count` pairs of two neighbours.
#[device]
#[inline(always)]
fn load_next(
    from: &[u128], first: usize, stride: usize, rows: usize, step: usize, count: usize, thread: usize, threads: usize,
) -> [[u32; 4]; 8] {
    let policy = evict_first();
    let mut next = [[0u32; 4]; 8];
    #[unroll]
    for i in 0..4usize {
        let pair = i * threads + thread;
        if i < count && pair < rows * step {
            let at = first + pair / step * stride + pair % step * 2;
            next[i * 2] = load_16(&from[at], policy);
            next[i * 2 + 1] = load_16(&from[at + 1], policy);
        }
    }
    next
}

/// Puts what `load_next` loaded into shared memory.
///
/// # Safety
/// Nobody else touches the tile until the next barrier.
#[device]
#[inline(always)]
unsafe fn share_next(
    to: *mut u128, next: [[u32; 4]; 8], rows: usize, step: usize, count: usize, thread: usize, threads: usize,
) {
    #[unroll]
    for i in 0..4usize {
        let pair = i * threads + thread;
        if i < count && pair < rows * step {
            let (row, word) = (pair / step, pair % step * 2);
            unsafe {
                *to.add(row * 2 * step + place(row, word, 7, true)) = whole(next[i * 2]);
                *to.add(row * 2 * step + place(row, word + 1, 7, true)) = whole(next[i * 2 + 1]);
            }
        }
    }
}

/// Makes functions that add the products of `$step` groups to a warp's sums.
macro_rules! multiply {
    ($step:literal, $plain:ident, $tall:ident $(, $short:ident)?) => {
        /// For tiles that both came by asynchronous copies. `row` is the lane's row of `x`, and `column` its column. A
        /// `short` tile has eight rows, whose lower half is zero.
        ///
        /// # Safety
        /// The tiles are in shared memory. All lanes of the warp call it together.
        #[device]
        #[inline(always)]
        unsafe fn $plain(
            mut sums: [f32; 4], x: *const u128, w: *const u128, x_scale: *const u8, w_scale: *const u8, warp_row: usize,
            column: usize, lane: usize, short: bool,
        ) -> [f32; 4] {
            let row = if short { lane % 8 } else { warp_row * 16 + lane % 16 };
            let of_scale = if short { lane / 4 } else { warp_row * 16 + lane / 4 + lane % 2 * 8 };
            #[unroll]
            for i in 0..$step {
                unsafe {
                    sums = products(
                        sums, x, w, *x_scale.add(of_scale * $step + i), *w_scale.add(i), row, column, lane, short, i,
                        2 * $step,
                    );
                }
            }
            sums
        }

        /// For a tile of 16 rows of `x` for each warp, and weights that the threads had in registers. The rows of `w` have
        /// `w_width` words, of which it takes those from `w_first` on.
        ///
        /// # Safety
        /// As above.
        #[device]
        #[inline(always)]
        unsafe fn $tall(
            mut sums: [f32; 4], x: *const u128, w: *const u128, x_scale: *const u8, w_scale: *const u8, warp_row: usize,
            across: usize, lane: usize, w_width: usize, w_first: usize,
        ) -> [f32; 4] {
            let (row, column) = (warp_row * 16 + lane % 16, across * 8 + lane % 8);
            let of_scale = warp_row * 16 + lane / 4 + lane % 2 * 8;
            #[unroll]
            for i in 0..$step {
                unsafe {
                    let x = ldmatrix_x4(x.add(row * (2 * $step) + place(row, i * 2 + lane / 16, 7, false)) as *const u32);
                    let at = place(column, i * 2 + lane / 8 % 2, 7, true) + w_first;
                    let w = ldmatrix_x2(w.add(column * w_width + at) as *const u32);
                    let (x_scale, w_scale) = (*x_scale.add(of_scale * $step + i), *w_scale.add(i));
                    sums = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(sums, x, w, x_scale as u32, 0, 0, w_scale as u32, 0, 0);
                }
            }
            sums
        }

        $(
            /// For a tile of eight rows. `halves` says how the weights lie.
            ///
            /// # Safety
            /// As above.
            #[device]
            #[inline(always)]
            unsafe fn $short(
                mut sums: [f32; 4], x: *const u128, w: *const u128, x_scale: *const u8, w_scale: *const u8,
                across: usize, lane: usize, halves: bool,
            ) -> [f32; 4] {
                let (row, column) = (lane % 8, across * 8 + lane % 8);
                #[unroll]
                for i in 0..$step {
                    unsafe {
                        let word = i * 2 + lane / 8 % 2;
                        let x = ldmatrix_x2(x.add(row * (2 * $step) + place(row, word, 7, false)) as *const u32);
                        let w = ldmatrix_x2(w.add(column * (2 * $step) + place(column, word, 7, halves)) as *const u32);
                        let (x_scale, w_scale) = (*x_scale.add(lane / 4 * $step + i), *w_scale.add(i));
                        sums = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                            sums, [x[0], 0, x[1], 0], w, x_scale as u32, 0, 0, w_scale as u32, 0, 0,
                        );
                    }
                }
                sums
            }
        )?
    };
}

/// Adds the products of group `i` of a step.
///
/// # Safety
/// As for the functions that call it.
#[inline(always)]
unsafe fn products(
    sums: [f32; 4], x: *const u128, w: *const u128, x_scale: u8, w_scale: u8, row: usize, column: usize, lane: usize,
    short: bool, i: usize, width: usize,
) -> [f32; 4] {
    let mask = mask_of(width);
    unsafe {
        let mut x = ldmatrix_x4(x.add(row * width + place(row, i * 2 + lane / 16, mask, false)) as *const u32);
        if short {
            (x[1], x[3]) = (0, 0);
        }
        let of = |word: usize| *(w.add(column * width + place(column, word, mask, false)) as *const u32).add(lane % 4);
        let w = [of(i * 2), of(i * 2 + 1)];
        mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(sums, x, w, x_scale as u32, 0, 0, w_scale as u32, 0, 0)
    }
}

/// Adds the products of the last step if it has fewer groups than the others.
///
/// # Safety
/// As above.
#[inline(always)]
unsafe fn rest(
    mut sums: [f32; 4], x: *const u128, w: *const u128, x_scale: *const u8, w_scale: *const u8, warp_row: usize,
    column: usize, lane: usize, short: bool, groups: usize, step: usize,
) -> [f32; 4] {
    let row = if short { lane % 8 } else { warp_row * 16 + lane % 16 };
    let of_scale = if short { lane / 4 } else { warp_row * 16 + lane / 4 + lane % 2 * 8 };
    let mut i = 0;
    while i < groups {
        unsafe {
            let (x_scale, w_scale) = (*x_scale.add(of_scale * step + i), *w_scale.add(i));
            sums = products(sums, x, w, x_scale, w_scale, row, column, lane, short, i, 2 * step);
        }
        i += 1;
    }
    sums
}

multiply!(6, plain_6, tall_6);
multiply!(8, plain_8, tall_8, short_8);
multiply!(16, plain_16, tall_16, short_16);

/// What a warp has when all is multiplied: sums for two times four rows and two columns in each lane.
#[derive(Clone, Copy)]
struct Tile {
    sums: [f32; 4],
    thread: usize,
    /// The first row and column of the block, and how many rows it has.
    first: usize,
    rows: usize,
    column: usize,
    /// The lane's first row and column within the block. Its other row is eight on.
    row: usize,
    across: usize,
    /// Where the block's group of columns starts in a row of the result, and the length of a row.
    group: usize,
    stride: usize,
}

/// Writes the sums.
#[inline(always)]
fn keep_floats(y: Sink<f32>, it: Tile) {
    let at = it.first * it.stride + it.group + it.column + it.across;
    if it.row < it.rows {
        y.put(at + it.row * it.stride, it.sums[0]);
        y.put(at + it.row * it.stride + 1, it.sums[1]);
    }
    if it.row + 8 < it.rows {
        y.put(at + (it.row + 8) * it.stride, it.sums[2]);
        y.put(at + (it.row + 8) * it.stride + 1, it.sums[3]);
    }
}

/// Two bf16 values turned by the angle of their row's position.
#[inline(always)]
fn turned(pair: u32, position: i32, speed: f32) -> u32 {
    let (sine, cosine) = sin_cos(position as f32 * speed);
    let (x, y) = convert::cvt_f32x2_bf16x2(pair);
    convert::cvt_bf16x2_f32(cosine.mul_add(x, -(sine * y)), cosine.mul_add(y, sine * x))
}

/// The lane's sums in bf16. The last 64 columns of each head of `head` columns are pairs, which turn with the position.
#[inline(always)]
fn turn(it: Tile, positions: &[i32], speeds: &[f32], head: u32) -> [u32; 2] {
    let mut pairs = [
        convert::cvt_bf16x2_f32(it.sums[0], it.sums[1]), convert::cvt_bf16x2_f32(it.sums[2], it.sums[3]),
    ];
    let head = head as usize;
    let column = it.column + it.across & head - 1;
    if column >= head - 64 {
        let speed = speeds[(column - (head - 64)) / 2];
        if it.row < it.rows {
            pairs[0] = turned(pairs[0], positions[it.first + it.row], speed);
        }
        if it.row + 8 < it.rows {
            pairs[1] = turned(pairs[1], positions[it.first + it.row + 8], speed);
        }
    }
    pairs
}

/// Writes bf16 values, of which the last of each head are turned.
#[inline(always)]
fn keep_turned(y: Sink<u32>, it: Tile, positions: &[i32], speeds: &[f32], head: u32) {
    let pairs = turn(it, positions, speeds, head);
    let at = it.first * it.stride + it.group + it.column + it.across;
    if it.row < it.rows {
        y.put((at + it.row * it.stride) / 2, pairs[0]);
    }
    if it.row + 8 < it.rows {
        y.put((at + (it.row + 8) * it.stride) / 2, pairs[1]);
    }
}

/// Puts the block's bf16 values into shared memory, where the first tile of `x` was.
///
/// # Safety
/// Nobody reads the tile any more after the next barrier. `wide` columns fit.
#[inline(always)]
unsafe fn share(to: *mut u128, it: Tile, pairs: [u32; 2], tall: usize, wide: usize) {
    thread::sync_threads();
    unsafe {
        let to = (to as *mut u32).add(it.row * (wide / 2) + it.across / 2);
        *to = pairs[0];
        if tall > 8 {
            *to.add(8 * (wide / 2)) = pairs[1];
        }
    }
    thread::sync_threads();
}

/// Rounds the block's values to e2m1, over a scale for 32 columns, and writes them in bf16. A warp takes a row at a time.
///
/// # Safety
/// `share` has put the values there.
#[inline(always)]
unsafe fn keep_coarse(y: Sink<u16>, it: Tile, values: *const u128, warps: usize) {
    let lane = it.thread % 32;
    let mut row = it.thread / 32;
    while row < it.rows {
        let value = convert::bf16_to_f32(unsafe { *(values as *const u16).add(row * 32 + lane) });
        let scale = scale_for_e2m1(largest!(value.abs(), 16 8 4 2 1));
        let value = to_e2m1(value * inverse(scale)) * value_of(scale);
        y.put((it.first + row) * it.stride + it.group + it.column + lane, convert::f32_to_bf16_rne(value));
        row += warps;
    }
}

/// Writes the e4m3 codes of the block's values with a scale for 32 columns. Eight lanes take a row at a time.
///
/// # Safety
/// `share` has put the values there.
#[inline(always)]
unsafe fn keep_coded(y: Sink<u32>, scales: Sink<u8>, it: Tile, values: *const u128, threads: usize) {
    let lane = it.thread % 8;
    let mask = 0xFFu32 << (it.thread % 32 & 24);
    let mut row = it.thread / 8;
    while row < it.rows {
        let four = unsafe { *(values as *const u64).add(row * 8 + lane) };
        let (a, b) = convert::cvt_f32x2_bf16x2(four as u32);
        let (c, d) = convert::cvt_f32x2_bf16x2((four >> 32) as u32);
        let scale = scale_for(largest_of_eight(mask, a.abs().max(b.abs()).max(c.abs().max(d.abs()))));
        let by = inverse(scale);
        let two = |x: f32, y: f32| {
            let (x, y) = ((x * by).min(448.0).max(-448.0), (y * by).min(448.0).max(-448.0));
            convert::cvt_rn_satfinite_e4m3x2_f32(y, x) as u32
        };
        let at = (it.first + row) * it.stride + it.group + it.column;
        y.put(at / 4 + lane, two(a, b) | two(c, d) << 16);
        if lane == 0 {
            scales.put(at / 32, scale as u8);
        }
        row += threads / 8;
    }
}

/// Makes a kernel: `$threads` threads with `$tall` times `$across` warps, `$rows` rows, `$stages` steps of `$step` groups
/// in shared memory, of which each has `$loads` words of the weights in a thread's registers if the kernel is `wide`.
/// The scales come as elements of `$scale`, for which there are `$x_len` words of 16 bytes in `x` and `$w_len` in `w`.
macro_rules! linear {
    (
        $(#[doc = $doc:literal])* $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt, $step:tt in $stages:tt,
        $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident,
        [$($out:tt)*], |$it:ident, $x_tiles:ident| $end:block
    ) => {
        #[cuda_module]
        mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $bounds)]
            #[launch_contract(domain = 3, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == $x_len * x_scale.len(), w.len() == $w_len * w_scale.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[$scale], w: &[u128], w_scale: &[$scale], $($out)*, m: u32, n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32,
            ) {
                static mut X: SharedArray<u128, { $stages * $rows * 2 * $step }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u128, { tiles!($load, $stages) * $across * 16 * $step }, 16> =
                    SharedArray::UNINIT;
                static mut X_SCALE: SharedArray<u8, { $stages * $rows * $step }, 8> = SharedArray::UNINIT;
                static mut W_SCALE: SharedArray<u8, { $stages * $step }, 8> = SharedArray::UNINIT;
                let _ = launch;
                let (to_x, to_w) = (&raw mut X as *mut u128, &raw mut W as *mut u128);
                let (to_x_scale, to_w_scale) = (&raw mut X_SCALE as *mut u8, &raw mut W_SCALE as *mut u8);
                let group = thread::blockIdx_z() as usize;
                let first = thread::blockIdx_y() as usize * $rows;
                let column = thread::blockIdx_x() as usize * ($across * 8);
                let rows = (m as usize).saturating_sub(first).min($rows);
                if rows == 0 || column >= n as usize {
                    wait_for_kernel();
                    start_next_kernel();
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (warp_row, across) = (warp / $across, warp % $across);
                let (k, x_stride, w_columns) = (k as usize, x_stride as usize, w_columns as usize);
                let from_x = first * x_stride + group * x_group as usize;
                let row_of_w = w_row as usize + group * w_group as usize + column;
                let from_w = row_of_w * w_columns + w_column as usize;
                let from_w_scale = row_of_w / 32 * w_columns + w_column as usize;
                unsafe { pad(to_x, to_x_scale, rows, $rows, $step, $stages, thread, $threads) };
                let mut next_w = [[0u32; 4]; 8];
                let mut sums = [0.0f32; 4];

                macro_rules! ask_w {
                    ($at:expr, $stage:expr) => {{
                        let (at, stage): (usize, usize) = ($at, $stage);
                        weights!($load, $loads, $step, $across, at, stage, k, thread, $threads, w, from_w, w_columns, to_w,
                            next_w, w_scale, from_w_scale, to_w_scale);
                    }};
                }
                macro_rules! ask_x {
                    ($at:expr, $stage:expr) => {{
                        let (at, stage): (usize, usize) = ($at, $stage);
                        unsafe {
                            let to = to_x.add(stage * $rows * 2 * $step);
                            let to_scale = to_x_scale.add(stage * $rows * $step);
                            inputs!($load, $step, at, k, rows, thread, $threads, x, from_x, x_stride, to, x_scale, to_scale);
                        }
                    }};
                }

                let steps = k.div_ceil($step);
                if steps > 0 {
                    ask_w!(0, 0);
                    if $stages == 3 && steps > 1 {
                        ask_w!($step, 1);
                    }
                    unsafe { cp_async_commit_group() };
                }
                wait_for_kernel();
                if steps > 0 {
                    ask_x!(0, 0);
                    unsafe { cp_async_commit_group() };
                    if $stages == 3 && steps > 1 {
                        ask_x!($step, 1);
                        unsafe { cp_async_commit_group() };
                    }
                }
                let mut step = 0usize;
                while step < steps {
                    share_weights!($load, $loads, $step, thread, $threads, $across, next_w, to_w);
                    let (now, next) = (step % $stages, step + $stages - 1);
                    if next < steps {
                        ask_w!(next * $step, next % $stages);
                        ask_x!(next * $step, next % $stages);
                        unsafe {
                            cp_async_commit_group();
                            if $stages == 3 { cp_async_wait_group(2) } else { cp_async_wait_group(1) };
                        }
                    } else {
                        unsafe { cp_async_wait_all() };
                    }
                    thread::sync_threads();
                    sums = unsafe {
                        let x = to_x.add(now * $rows * 2 * $step);
                        let x_scale = to_x_scale.add(now * $rows * $step);
                        let w_scale = to_w_scale.add(now * $step);
                        let left = k - step * $step;
                        multiplied!($load, $rows, $multiply, $step, $across, sums, x, to_w, now, x_scale, w_scale, warp_row,
                            across, lane, left)
                    };
                    step += 1;
                    if step < steps {
                        thread::sync_threads();
                    }
                }
                start_next_kernel();
                let $it = Tile {
                    sums, thread, first, rows, column, row: warp_row * 16 + lane / 4, across: across * 8 + lane % 4 * 2,
                    group: group * y_group as usize, stride: y_stride as usize,
                };
                let $x_tiles = to_x;
                $end
            }
        }
    };
}

/// Tiles of the weights in shared memory.
macro_rules! tiles {
    (wide, $stages:tt) => { 1 };
    ($load:tt, $stages:tt) => { $stages };
}

/// Asks for the weights of the step from group `$at` on.
macro_rules! weights {
    (
        plain, $loads:tt, $step:tt, $across:tt, $at:ident, $stage:ident, $k:ident, $thread:ident, $threads:tt, $w:ident,
        $from:ident, $columns:ident, $to:ident, $next:ident, $scale:ident, $from_scale:ident, $to_scale:ident
    ) => {
        let (tall, left) = ($across * 8, $k - $at);
        let first = ($from + $at) * 2;
        unsafe {
            let to = $to.add($stage * $across * 16 * $step);
            if left >= $step {
                ask(to, $w, first, $columns * 2, tall, 2 * $step, 2 * $step, $thread, $threads);
            } else {
                ask(to, $w, first, $columns * 2, tall, 2 * left, 2 * $step, $thread, $threads);
            }
            if $thread < left.min($step) {
                *$to_scale.add($stage * $step + $thread) = $scale[$from_scale + $at + $thread];
            }
        }
    };
    (
        deep, $loads:tt, $step:tt, $across:tt, $at:ident, $stage:ident, $k:ident, $thread:ident, $threads:tt, $w:ident,
        $from:ident, $columns:ident, $to:ident, $next:ident, $scale:ident, $from_scale:ident, $to_scale:ident
    ) => {
        unsafe {
            ask_scales($to_scale.add($stage * $step), $scale, $from_scale + $at, 0, 1, $step, $thread);
            let to = $to.add($stage * $across * 16 * $step);
            ask(to, $w, ($from + $at) * 2, $columns * 2, $across * 8, 2 * $step, 2 * $step, $thread, $threads);
        }
    };
    (
        wide, $loads:tt, $step:tt, $across:tt, $at:ident, $stage:ident, $k:ident, $thread:ident, $threads:tt, $w:ident,
        $from:ident, $columns:ident, $to:ident, $next:ident, $scale:ident, $from_scale:ident, $to_scale:ident
    ) => {
        unsafe { ask_scales($to_scale.add($stage * $step), $scale, $from_scale + $at, 0, 1, $step, $thread) };
        let first = ($from + $at) * 2;
        $next = load_next($w, first, $columns * 2, $across * 8, $step, $loads, $thread, $threads);
    };
}

/// Puts the weights that a thread has in registers into shared memory.
macro_rules! share_weights {
    (wide, $loads:tt, $step:tt, $thread:ident, $threads:tt, $across:tt, $next:ident, $to:ident) => {
        unsafe { share_next($to, $next, $across * 8, $step, $loads, $thread, $threads) };
    };
    ($load:tt, $loads:tt, $step:tt, $thread:ident, $threads:tt, $across:tt, $next:ident, $to:ident) => {
    };
}

/// Asks for the rows of `x` of the step from group `$at` on.
macro_rules! inputs {
    (
        plain, $step:tt, $at:ident, $k:ident, $rows:ident, $thread:ident, $threads:tt, $x:ident, $from:ident,
        $stride:ident, $to:ident, $scale:ident, $to_scale:ident
    ) => {
        let (left, first) = ($k - $at, $from + $at);
        if left >= $step {
            ask($to, $x, first * 2, $stride * 2, $rows, 2 * $step, 2 * $step, $thread, $threads);
            take_scales($to_scale, $scale, first, $stride, $rows, $step, $step, $thread, $threads);
        } else {
            ask($to, $x, first * 2, $stride * 2, $rows, 2 * left, 2 * $step, $thread, $threads);
            take_scales($to_scale, $scale, first, $stride, $rows, left, $step, $thread, $threads);
        }
    };
    (
        $load:tt, $step:tt, $at:ident, $k:ident, $rows:ident, $thread:ident, $threads:tt, $x:ident, $from:ident,
        $stride:ident, $to:ident, $scale:ident, $to_scale:ident
    ) => {
        ask_scales($to_scale, $scale, $from + $at, $stride, $rows, $step, $thread);
        ask($to, $x, ($from + $at) * 2, $stride * 2, $rows, 2 * $step, 2 * $step, $thread, $threads);
    };
}

/// The sums with the products of a step.
macro_rules! multiplied {
    (
        plain, $rows:tt, $multiply:ident, $step:tt, $across:tt, $sums:ident, $x:ident, $w:ident, $now:ident,
        $x_scale:ident, $w_scale:ident, $warp_row:ident, $of:ident, $lane:ident, $left:ident
    ) => {{
        let (w, column) = ($w.add($now * $across * 16 * $step), $of * 8 + $lane / 4);
        if $left >= $step {
            $multiply($sums, $x, w, $x_scale, $w_scale, $warp_row, column, $lane, $rows == 8)
        } else {
            rest($sums, $x, w, $x_scale, $w_scale, $warp_row, column, $lane, $rows == 8, $left, $step)
        }
    }};
    (
        deep, 8, $multiply:ident, $step:tt, $across:tt, $sums:ident, $x:ident, $w:ident, $now:ident,
        $x_scale:ident, $w_scale:ident, $warp_row:ident, $of:ident, $lane:ident, $left:ident
    ) => {
        $multiply($sums, $x, $w.add($now * $across * 16 * $step), $x_scale, $w_scale, $of, $lane, false)
    };
    (
        wide, 8, $multiply:ident, $step:tt, $across:tt, $sums:ident, $x:ident, $w:ident, $now:ident,
        $x_scale:ident, $w_scale:ident, $warp_row:ident, $of:ident, $lane:ident, $left:ident
    ) => {
        $multiply($sums, $x, $w, $x_scale, $w_scale, $of, $lane, true)
    };
    (
        wide, $rows:tt, $multiply:ident, $step:tt, $across:tt, $sums:ident, $x:ident, $w:ident, $now:ident,
        $x_scale:ident, $w_scale:ident, $warp_row:ident, $of:ident, $lane:ident, $left:ident
    ) => {
        $multiply($sums, $x, $w, $x_scale, $w_scale, $warp_row, $of, $lane, 2 * $step, 0)
    };
}

/// The kernels that write f32 sums, with 16 columns in a block.
macro_rules! floats {
    ($name:ident, $threads:tt / $bounds:tt, $tall:tt, $step:tt, $rows:tt, $multiply:ident) => {
        linear!(
            /// Writes the sums in f32.
            $name, $threads / $bounds, $tall x 2, $step in 2, $rows, plain 1 u8 2 64, $multiply, [mut y: DisjointSlice<f32>],
            |it, _tiles| { keep_floats(Sink::of(&mut y), it) }
        );
    };
}
floats!(floats_8_by_6, 64 / 4, 1, 6, 8, plain_6);
floats!(floats_16_by_6, 64 / 4, 1, 6, 16, plain_6);
floats!(floats_32_by_6, 128 / 4, 2, 6, 32, plain_6);
floats!(floats_64_by_6, 256 / 4, 4, 6, 64, plain_6);
floats!(floats_8_by_16, 64 / 3, 1, 16, 8, plain_16);
floats!(floats_16_by_16, 64 / 2, 1, 16, 16, plain_16);
floats!(floats_32_by_16, 128 / 2, 2, 16, 32, plain_16);
floats!(floats_64_by_8, 256 / 4, 4, 8, 64, plain_8);

/// The kernels that turn the last 64 of each head's `head` columns by the row's position, and write bf16. `speeds` has 32
/// angles for one position.
macro_rules! turned {
    (
        $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt, $step:tt in $stages:tt, $rows:tt,
        $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        linear!(
            /// Writes the values in bf16, those at the end of each head turned.
            $name, $threads / $bounds, $tall x $across, $step in $stages, $rows, $load $loads $scale $x_len $w_len, $multiply,
            [mut y: DisjointSlice<u32>, positions: &[i32], speeds: &[f32], head: u32],
            |it, _tiles| { keep_turned(Sink::of(&mut y), it, positions, speeds, head) }
        );
    };
}
turned!(turned_16, 128 / 4, 1 x 4, 8 in 2, 16, plain 1 u8 2 64, plain_8);
turned!(turned_32, 256 / 4, 2 x 4, 8 in 2, 32, plain 1 u8 2 64, plain_8);
turned!(turned_64, 256 / 4, 4 x 2, 8 in 2, 64, plain 1 u8 2 64, plain_8);
turned!(turned_8_in_three, 128 / 3, 1 x 4, 8 in 3, 8, plain 1 u8 2 64, plain_8);
turned!(turned_16_in_three, 128 / 2, 1 x 4, 8 in 3, 16, plain 1 u8 2 64, plain_8);
turned!(turned_8_deep, 128 / 3, 1 x 4, 8 in 3, 8, deep 1 u64 16 512, short_8);
turned!(turned_8_wide, 128 / 4, 1 x 4, 8 in 2, 8, wide 2 u64 16 512, short_8);
turned!(turned_16_wide, 128 / 4, 1 x 4, 8 in 2, 16, wide 2 u64 16 512, tall_8);
turned!(turned_32_wide, 256 / 4, 2 x 4, 8 in 2, 32, wide 1 u64 16 512, tall_8);
turned!(turned_48_wide, 192 / 3, 3 x 2, 8 in 2, 48, wide 1 u64 16 512, tall_8);
turned!(turned_64_wide, 256 / 3, 4 x 2, 8 in 2, 64, wide 1 u64 16 512, tall_8);

/// The kernels that do the same and then round 32 columns at a time to e2m1 codes over a scale.
macro_rules! coarse {
    ($name:ident, $threads:tt, $tall:tt, $rows:tt, $warps:tt) => {
        linear!(
            /// Writes what e2m1 codes would keep of the values, those at the end of each head turned.
            $name, $threads / 4, $tall x 4, 8 in 2, $rows, plain 1 u8 2 64, plain_8,
            [mut y: DisjointSlice<u16>, positions: &[i32], speeds: &[f32], head: u32],
            |it, tiles| {
                let pairs = turn(it, positions, speeds, head);
                unsafe {
                    share(tiles, it, pairs, $rows, 32);
                    keep_coarse(Sink::of(&mut y), it, tiles, $warps);
                }
            }
        );
    };
}
coarse!(coarse_8, 128, 1, 8, 4);
coarse!(coarse_16, 128, 1, 16, 4);
coarse!(coarse_32, 256, 2, 32, 8);

/// The kernels that write e4m3 codes, and a scale for 32 columns.
macro_rules! coded {
    (
        $name:ident, $threads:tt / $bounds:tt, $tall:tt, $step:tt in $stages:tt, $rows:tt,
        $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        linear!(
            /// Writes e4m3 codes of the values, over a scale for 32 columns.
            $name, $threads / $bounds, $tall x 4, $step in $stages, $rows, $load $loads $scale $x_len $w_len, $multiply,
            [mut y: DisjointSlice<u32>, mut y_scale: DisjointSlice<u8>],
            |it, tiles| {
                let pairs = [
                    convert::cvt_bf16x2_f32(it.sums[0], it.sums[1]), convert::cvt_bf16x2_f32(it.sums[2], it.sums[3]),
                ];
                unsafe {
                    share(tiles, it, pairs, $rows, 32);
                    keep_coded(Sink::of(&mut y), Sink::of(&mut y_scale), it, tiles, $threads);
                }
            }
        );
    };
}
coded!(coded_8, 128 / 3, 1, 16 in 2, 8, plain 1 u8 2 64, plain_16);
coded!(coded_16, 128 / 2, 1, 16 in 2, 16, plain 1 u8 2 64, plain_16);
coded!(coded_32, 256 / 4, 2, 8 in 2, 32, plain 1 u8 2 64, plain_8);
coded!(coded_48, 384 / 4, 3, 8 in 2, 48, plain 1 u8 2 64, plain_8);
coded!(coded_8_deep, 128 / 3, 1, 8 in 3, 8, deep 1 u64 16 512, short_8);
coded!(coded_8_wide, 128 / 3, 1, 16 in 2, 8, wide 4 u64 16 512, short_16);
coded!(coded_16_wide, 128 / 2, 1, 16 in 2, 16, wide 4 u64 16 512, tall_16);
coded!(coded_32_wide, 256 / 4, 2, 8 in 2, 32, wide 1 u64 16 512, tall_8);
coded!(coded_48_wide, 384 / 2, 3, 8 in 2, 48, wide 1 u64 16 512, tall_8);
coded!(coded_64_wide, 512 / 2, 4, 8 in 2, 64, wide 1 u64 16 512, tall_8);
