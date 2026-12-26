//! The dense layers of a decode step: e4m3 codes times e4m3 weights, for up to 64 rows in a block. 32 elements of a row
//! share a ue8m0 scale, and 32 rows of the weights share theirs.
//!
//! All kernels but `keys_*` stand for `rt_linear_mxfp8_tc_decode_p12_kernel` (include/ds41_decode_fused.cuh:4358) with
//! different template arguments. A block has a tile of rows and one of columns. It asks for a step of 6, 8 or 16 groups
//! of 32 inner elements while it multiplies the one before. In a wide kernel, the threads keep the next step of the
//! weights in registers instead. Every kernel may start before the one that makes `x` has ended: it asks for the first
//! weights, and then waits for that. With `early`, it also lets the next kernel start while it writes its results.
//!
//! The inner sizes `k`, `w_column`, `w_columns`, `x_stride` and `x_group` count groups of 32 elements. A launch may
//! multiply several groups of columns at once, one for each `blockIdx.z`: `x_group` further on in a row of `x`,
//! `w_group` rows on in `w`, and `y_group` elements on in a row of the result.

use ds41_ring::state::{Control, Send, Slab, State, op};
use ds41_ring::span::{Sink, Word};
use crate::tools::{
    copy_8, evict_first, largest, largest_of_eight, load_16, scale_for, scale_for_e2m1, kernels, sin_cos,
    start_next_kernel, to_e2m1, turned_by, value_of, wait_if_early, whole,
};
use crate::wire::{Waves, Wire, last_of, wait_for_shared_credit};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::wmma::{
    ldmatrix_x2, ldmatrix_x4, mma_m16n8k16_f32_bf16, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3,
};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread,
};
use ds41_common::{Grid, inverse};

/// Where word `word` of a row lies in shared memory. The words of a row change places from row to row, so that the
/// lanes of a warp read from different banks. With `halves`, those with even numbers come first in every 16.
#[inline(always)]
pub fn place(row: usize, word: usize, mask: usize, halves: bool) -> usize {
    let word = if halves { word & !15 | (word & 1) << 3 | word >> 1 & 7 } else { word };
    word ^ row & mask
}

/// The bits of a row's number that change the places of its words, for rows of `width` words.
#[inline(always)]
pub fn mask_of(width: usize) -> usize {
    if width % 8 == 0 { 7 } else { 3 }
}

/// Starts to copy `rows` rows with `words` words of 16 bytes each to a tile whose rows have `width`.
///
/// # Safety
/// Nobody touches the tile until the copies have arrived.
#[inline(always)]
pub unsafe fn ask(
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
pub unsafe fn pad(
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
pub unsafe fn take_scales(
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
pub unsafe fn ask_scales(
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
pub fn load_next(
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
pub unsafe fn share_next(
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
        pub unsafe fn $plain(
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

        /// For a tile of 16 rows of `x` for each warp, and weights that the threads had in registers. The rows of `w`
        /// have `w_width` words, of which it takes those from `w_first` on.
        ///
        /// # Safety
        /// As above.
        #[device]
        #[inline(always)]
        pub unsafe fn $tall(
            mut sums: [f32; 4], x: *const u128, w: *const u128, x_scale: *const u8, w_scale: *const u8, warp_row: usize,
            across: usize, lane: usize, w_width: usize, w_first: usize,
        ) -> [f32; 4] {
            let (row, column) = (warp_row * 16 + lane % 16, across * 8 + lane % 8);
            let of_scale = warp_row * 16 + lane / 4 + lane % 2 * 8;
            #[unroll]
            for i in 0..$step {
                unsafe {
                    let at = row * (2 * $step) + place(row, i * 2 + lane / 16, 7, false);
                    let x = ldmatrix_x4(x.add(at) as *const u32);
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
            pub unsafe fn $short(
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
pub unsafe fn products(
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
pub unsafe fn rest(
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

/// Makes a function that adds the products of `$step` groups of 16 columns of bf16 to a warp's sums, for eight columns.
macro_rules! multiply_floats {
    ($name:ident, $step:literal) => {
        /// `row` is the lane's row of `x`. A `short` tile has eight rows, whose lower half is zero.
        ///
        /// # Safety
        /// The tiles are in shared memory. All lanes of the warp call it together.
        #[device]
        #[inline(always)]
        pub unsafe fn $name(
            mut sums: [f32; 4], x: *const u128, w: *const u128, warp_row: usize, lane: usize, short: bool,
        ) -> [f32; 4] {
            let (row, column) = (if short { lane % 8 } else { warp_row * 16 + lane % 16 }, lane % 8);
            #[unroll]
            for i in 0..$step {
                unsafe {
                    let at = row * (2 * $step) + place(row, i * 2 + lane / 16, 7, false);
                    let mut x = ldmatrix_x4(x.add(at) as *const u32);
                    if short {
                        (x[1], x[3]) = (0, 0);
                    }
                    let at = column * (2 * $step) + place(column, i * 2 + lane / 8 % 2, 7, false);
                    sums = mma_m16n8k16_f32_bf16(sums, x, ldmatrix_x2(w.add(at) as *const u32));
                }
            }
            sums
        }
    };
}
multiply_floats!(floats_of_8, 8);
multiply_floats!(floats_of_16, 16);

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

/// The ring as a kernel's parameters have it.
macro_rules! wire {
    (
        $control:ident, $state:ident, $waves:ident, $slab:ident, $op:ident, $flags:ident, $whole:ident, $by_rank:ident,
        $rows_first:ident, $job:ident
    ) => {
        Wire {
            control: &$control[0], state: &$state[0], waves: &$waves[0], slab: Slab($slab), op: $op, flags: $flags,
            whole: $whole != 0, by_rank: $by_rank != 0, rows_first: $rows_first != 0, rows: $job.rows,
            width: $job.width,
        }
    };
}

/// Writes the sums into the ring's send buffer, and counts the block. Says if this thread lets the next kernel start:
/// all do in waves, and otherwise that which has signalled.
///
/// # Safety
/// All threads of the block call it together, and `free` is in shared memory.
#[inline(always)]
unsafe fn send_floats(wire: Wire, it: Tile, free: *mut u32) -> bool {
    let (row, column) = (it.first + it.row, it.group + it.column + it.across);
    let bits = |k: usize| it.sums[k].to_bits();
    if wire.whole {
        if it.thread < 32 {
            let next = wire.state.seq.get().wrapping_add(1);
            let ok = wait_for_shared_credit(wire.control, wire.state, next);
            if it.thread == 0 {
                unsafe { *free = ok as u32 };
            }
        }
        thread::sync_threads();
        if unsafe { *free } != 0 {
            let to = wire.next_buffer();
            if it.row < it.rows {
                to.store(row * it.stride + column, bits(0));
                to.store(row * it.stride + column + 1, bits(1));
            }
            if it.row + 8 < it.rows {
                to.store((row + 8) * it.stride + column, bits(2));
                to.store((row + 8) * it.stride + column + 1, bits(3));
            }
        }
        fence::threadfence();
        thread::sync_threads();
        return it.thread == 0 && wire.count();
    }
    if wire.state.failed.get() == 0 {
        let to = wire.buffer();
        if it.row < it.rows {
            let at = wire.place(row, column);
            to.put(at, bits(0));
            to.put(at + 1, bits(1));
        }
        if it.row + 8 < it.rows {
            let at = wire.place(row + 8, column);
            to.put(at, bits(2));
            to.put(at + 1, bits(3));
        }
        fence::threadfence_system();
        thread::sync_threads();
        if it.thread == 0 {
            wire.count_wave(it.column);
        }
    }
    true
}

/// Two bf16 values turned by the angle of their row's position.
#[inline(always)]
fn turned(pair: u32, position: i32, speed: f32) -> u32 {
    turned_by(convert::cvt_f32x2_bf16x2(pair), sin_cos(position as f32 * speed))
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

/// Rounds the block's values to e2m1, over a scale for 32 columns, and writes them in bf16. A warp takes a row at a
/// time.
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
            convert::cvt_rn_satfinite_e4m3x2_f32(x, y) as u32
        };
        let at = (it.first + row) * it.stride + it.group + it.column;
        y.put(at / 4 + lane, two(a, b) | two(c, d) << 16);
        if lane == 0 {
            scales.put(at / 32, scale as u8);
        }
        row += threads / 8;
    }
}

/// Where a block's part of the two matrices is, in groups of 32 columns, and how many groups and rows there are.
pub struct From<'a, S> {
    pub x: &'a [u128],
    pub x_scale: &'a [S],
    pub first: usize,
    pub stride: usize,
    pub rows: usize,
    pub w: &'a [u128],
    pub w_scale: &'a [S],
    pub first_w: usize,
    pub first_w_scale: usize,
    pub columns: usize,
    pub k: usize,
}

/// The block's shared memory: tiles for `$stages` steps of both matrices, and their scales.
#[derive(Clone, Copy)]
pub struct Room {
    pub x: *mut u128,
    pub w: *mut u128,
    pub x_scale: *mut u8,
    pub w_scale: *mut u8,
}

macro_rules! room {
    ($across:tt, $step:tt in $stages:tt, $rows:tt, $load:tt) => {{
        static mut X: SharedArray<u128, { $stages * $rows * 2 * $step }, 16> = SharedArray::UNINIT;
        static mut W: SharedArray<u128, { tiles!($load, $stages) * $across * 16 * $step }, 16> = SharedArray::UNINIT;
        static mut X_SCALE: SharedArray<u8, { $stages * $rows * $step }, 8> = SharedArray::UNINIT;
        static mut W_SCALE: SharedArray<u8, { $stages * $step }, 8> = SharedArray::UNINIT;
        Room {
            x: &raw mut X as *mut u128, w: &raw mut W as *mut u128, x_scale: &raw mut X_SCALE as *mut u8,
            w_scale: &raw mut W_SCALE as *mut u8,
        }
    }};
}
pub(crate) use room;

/// Multiplies all groups, `$step` at a time, and waits for the kernel before when the first weights are on their way.
/// Has the sums of the warp's tile, if it has one.
macro_rules! all_steps {
    (
        $threads:tt, $tall:tt x $across:tt, $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt, $multiply:ident,
        $from:ident, $room:ident, $thread:ident
    ) => {{
        let Room { x: to_x, w: to_w, x_scale: to_x_scale, w_scale: to_w_scale } = $room;
        let From { x, x_scale, first, stride, rows, w, w_scale, first_w, first_w_scale, columns, k } = $from;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let (warp_row, across) = (warp / $across, warp % $across);
        unsafe { pad(to_x, to_x_scale, rows, $rows, $step, $stages, $thread, $threads) };
        let mut next_w = [[0u32; 4]; 8];
        let mut sums = [0.0f32; 4];

        macro_rules! ask_w {
            ($at:expr, $stage:expr) => {{
                let (at, stage): (usize, usize) = ($at, $stage);
                weights!($load, $loads, $step, $across, at, stage, k, $thread, $threads, w, first_w, columns, to_w,
                    next_w, w_scale, first_w_scale, to_w_scale);
            }};
        }
        macro_rules! ask_x {
            ($at:expr, $stage:expr) => {{
                let (at, stage): (usize, usize) = ($at, $stage);
                unsafe {
                    let to = to_x.add(stage * $rows * 2 * $step);
                    let to_scale = to_x_scale.add(stage * $rows * $step);
                    inputs!($load, $step, at, k, rows, $thread, $threads, x, first, stride, to, x_scale, to_scale);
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
        wait_if_early(EARLY);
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
            share_weights!($load, $loads, $step, $thread, $threads, $across, next_w, to_w);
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
            if $threads == $tall * $across * 32 || warp < $tall * $across {
                sums = unsafe {
                    let x = to_x.add(now * $rows * 2 * $step);
                    let x_scale = to_x_scale.add(now * $rows * $step);
                    let w_scale = to_w_scale.add(now * $step);
                    let left = k - step * $step;
                    multiplied!($load, $rows, $multiply, $step, $across, sums, x, to_w, now, x_scale, w_scale,
                        warp_row, across, lane, left)
                };
            }
            step += 1;
            if step < steps {
                thread::sync_threads();
            }
        }
        sums
    }};
}
pub(crate) use all_steps;

/// Makes a kernel: `$threads` threads with `$tall` times `$across` warps, `$rows` rows, `$stages` steps of `$step`
/// groups in shared memory, of which each has `$loads` words of the weights in a thread's registers if the kernel is
/// `wide`. The scales come as elements of `$scale`, for which there are `$x_len` words of 16 bytes in `x` and `$w_len`
/// in `w`.
///
/// With `$rows_first`, the blocks' first index is that of the rows. If there are `groups` of rows and weights, their
/// blocks come one after another in the second index. `$idle` is what a block does that has nothing to multiply,
/// `$then` what one does after the last step, and `$end` what it does with the sums.
macro_rules! linear {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt,
        $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident,
        [$($out:tt)*], |$it:ident, $x_tiles:ident| $end:block
    ) => {
        linear!(
            [$($how)*] $early, $name, $threads / $bounds, $tall x $across, $step in $stages, $rows,
            $load $loads $scale $x_len $w_len, $multiply, [$($out)*], 0, |job| { start_next_kernel(job.early) },
            { start_next_kernel(job.early) }, |$it, $x_tiles| $end
        );
    };
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt,
        $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident,
        [$($out:tt)*], $rows_first:expr, |$job:ident| $idle:block, $then:block, |$it:ident, $x_tiles:ident| $end:block
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $bounds)]
            // Multiples of groups along y: each group has as many blocks as the others. The contract can't ask for that.
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == $x_len * x_scale.len(), w.len() == $w_len * w_scale.len(), 0 < groups,
                n * (1 - $rows_first) <= $across * 8 * grid.x, m * $rows_first <= $rows * grid.x,
                m * (1 - $rows_first) * groups <= $rows * grid.y, n * $rows_first * groups <= $across * 8 * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[$scale], w: &[u128], w_scale: &[$scale], $($out)*, m: u32, n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32, groups: u32,
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let (x_block, mut y_block) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
                let mut group = 0;
                if groups > 1 {
                    let each = (thread::gridDim_y() / groups) as usize;
                    (group, y_block) = (y_block / each, y_block % each);
                }
                let (down, over) = if $rows_first != 0 { (x_block, y_block) } else { (y_block, x_block) };
                let (first, column) = (down * $rows, over * ($across * 8));
                let rows = (m as usize).saturating_sub(first).min($rows);
                let there = column < n as usize;
                let $job = Job { rows: m as usize, column, there, width: y_stride as usize, early: EARLY };
                if rows == 0 || !there {
                    wait_if_early(EARLY);
                    $idle;
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp_row, across, lane) = (thread / 32 / $across, thread / 32 % $across, thread % 32);
                let (x_stride, w_columns) = (x_stride as usize, w_columns as usize);
                let row_of_w = w_row as usize + group * w_group as usize + column;
                let from = From {
                    x, x_scale, first: first * x_stride + group * x_group as usize, stride: x_stride, rows, w, w_scale,
                    first_w: row_of_w * w_columns + w_column as usize,
                    first_w_scale: row_of_w / 32 * w_columns + w_column as usize, columns: w_columns, k: k as usize,
                };
                let room = room!($across, $step in $stages, $rows, $load);
                let $x_tiles = room.x;
                let sums = all_steps!(
                    $threads, $tall x $across, $step in $stages, $rows, $load $loads, $multiply, from, room, thread
                );
                $then;
                let $it = Tile {
                    sums, thread, first, rows, column, row: warp_row * 16 + lane / 4, across: across * 8 + lane % 4 * 2,
                    group: group * y_group as usize, stride: y_stride as usize,
                };
                $end
            }
        }
    };
}

/// What the blocks of a launch have in common, and the block's first column, if it is `there`.
#[derive(Clone, Copy)]
struct Job {
    rows: usize,
    column: usize,
    there: bool,
    width: usize,
    early: bool,
}

/// Tiles of the weights in shared memory.
macro_rules! tiles {
    (wide, $stages:tt) => { 1 };
    ($load:tt, $stages:tt) => { $stages };
}
pub(crate) use tiles;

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
        floats, $loads:tt, $step:tt, $across:tt, $at:ident, $stage:ident, $k:ident, $thread:ident, $threads:tt,
        $w:ident, $from:ident, $columns:ident, $to:ident, $next:ident, $scale:ident, $from_scale:ident, $to_scale:ident
    ) => {
        unsafe {
            let to = $to.add($stage * $across * 16 * $step);
            ask(to, $w, ($from + $at) * 2, $columns * 2, $across * 8, 2 * $step, 2 * $step, $thread, $threads);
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
pub(crate) use weights;

/// Puts the weights that a thread has in registers into shared memory.
macro_rules! share_weights {
    (wide, $loads:tt, $step:tt, $thread:ident, $threads:tt, $across:tt, $next:ident, $to:ident) => {
        unsafe { share_next($to, $next, $across * 8, $step, $loads, $thread, $threads) };
    };
    ($load:tt, $loads:tt, $step:tt, $thread:ident, $threads:tt, $across:tt, $next:ident, $to:ident) => {
    };
}
pub(crate) use share_weights;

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
        floats, $step:tt, $at:ident, $k:ident, $rows:ident, $thread:ident, $threads:tt, $x:ident, $from:ident,
        $stride:ident, $to:ident, $scale:ident, $to_scale:ident
    ) => {
        ask($to, $x, ($from + $at) * 2, $stride * 2, $rows, 2 * $step, 2 * $step, $thread, $threads);
    };
    (
        $load:tt, $step:tt, $at:ident, $k:ident, $rows:ident, $thread:ident, $threads:tt, $x:ident, $from:ident,
        $stride:ident, $to:ident, $scale:ident, $to_scale:ident
    ) => {
        ask_scales($to_scale, $scale, $from + $at, $stride, $rows, $step, $thread);
        ask($to, $x, ($from + $at) * 2, $stride * 2, $rows, 2 * $step, 2 * $step, $thread, $threads);
    };
}
pub(crate) use inputs;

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
        floats, $rows:tt, $multiply:ident, $step:tt, $across:tt, $sums:ident, $x:ident, $w:ident, $now:ident,
        $x_scale:ident, $w_scale:ident, $warp_row:ident, $of:ident, $lane:ident, $left:ident
    ) => {
        $multiply($sums, $x, $w.add($now * $across * 16 * $step), $warp_row, $lane, $rows == 8)
    };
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
pub(crate) use multiplied;

/// The kernels that write f32 sums, with 16 columns in a block.
macro_rules! floats {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt, $step:tt, $rows:tt,
        $multiply:ident
    ) => {
        linear!(
            [
                /// Writes the sums in f32.
                $($how)*
            ] $early, $name, $threads / $bounds, $tall x 2, $step in 2, $rows, plain 1 u8 2 64, $multiply,
            [mut y: DisjointSlice<f32, Grid>],
            |it, _tiles| { keep_floats(Sink::of(&mut y), it) }
        );
    };
}
kernels!(floats: floats_8_by_6 / floats_8_by_6_early, 64 / 4, 1, 6, 8, plain_6);
kernels!(floats: floats_16_by_6 / floats_16_by_6_early, 64 / 4, 1, 6, 16, plain_6);
kernels!(floats: floats_32_by_6, 128 / 4, 2, 6, 32, plain_6);
kernels!(floats: floats_64_by_6, 256 / 4, 4, 6, 64, plain_6);
kernels!(floats: floats_8_by_16 / floats_8_by_16_early, 64 / 3, 1, 16, 8, plain_16);
kernels!(floats: floats_16_by_16 / floats_16_by_16_early, 64 / 2, 1, 16, 16, plain_16);
kernels!(floats: floats_32_by_16, 128 / 2, 2, 16, 32, plain_16);
kernels!(floats: floats_64_by_8, 256 / 4, 4, 8, 64, plain_8);

/// The kernels that write f32 sums right into the ring's send buffer, if it is free: with `whole` all at once, and
/// otherwise in four waves. The last block tells the CPU.
macro_rules! sent {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt,
        $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        linear!(
            [
                /// Writes the sums in f32 for the ring.
                $($how)*
            ] $early, $name, $threads / $bounds, $tall x $across, $step in $stages, $rows,
            $load $loads $scale $x_len $w_len, $multiply,
            [control: &[Control], state: &[State], waves: &[Waves], slab: &[Word<u8>], op: u32, flags: u32, whole: u32,
                by_rank: u32, rows_first: u32],
            rows_first,
            |job| {
                wire!(control, state, waves, slab, op, flags, whole, by_rank, rows_first, job)
                    .count_idle(job.column, job.there);
                start_next_kernel(job.early);
            },
            {},
            |it, _tiles| {
                static mut FREE: SharedArray<u32, 1> = SharedArray::UNINIT;
                let free = &raw mut FREE as *mut u32;
                let wire = wire!(control, state, waves, slab, op, flags, whole, by_rank, rows_first, job);
                if unsafe { send_floats(wire, it, free) } {
                    start_next_kernel(job.early);
                }
            }
        );
    };
}
kernels!(sent: sent_8 / sent_8_early, 64 / 3, 1 x 2, 16 in 2, 8, plain 1 u8 2 64, plain_16);
kernels!(sent: sent_8_wide / sent_8_wide_early, 128 / 4, 1 x 4, 8 in 2, 8, wide 2 u64 16 512, short_8);
kernels!(sent: sent_16 / sent_16_early, 64 / 2, 1 x 2, 16 in 2, 16, plain 1 u8 2 64, plain_16);
kernels!(sent: sent_32, 128 / 2, 2 x 2, 16 in 2, 32, plain 1 u8 2 64, plain_16);
kernels!(sent: sent_64, 256 / 4, 4 x 2, 8 in 2, 64, plain 1 u8 2 64, plain_8);

/// The kernels that turn the last 64 of each head's `head` columns by the row's position, and write bf16. `speeds` has
/// 32 angles for one position.
macro_rules! turned {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt x $across:tt,
        $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        linear!(
            [
                /// Writes the values in bf16, those at the end of each head turned.
                $($how)*
            ] $early, $name, $threads / $bounds, $tall x $across, $step in $stages, $rows,
            $load $loads $scale $x_len $w_len, $multiply,
            [mut y: DisjointSlice<u32, Grid>, positions: &[i32], speeds: &[f32], head: u32],
            |it, _tiles| { keep_turned(Sink::of(&mut y), it, positions, speeds, head) }
        );
    };
}
kernels!(turned: turned_16, 128 / 4, 1 x 4, 8 in 2, 16, plain 1 u8 2 64, plain_8);
kernels!(turned: turned_32 / turned_32_early, 256 / 4, 2 x 4, 8 in 2, 32, plain 1 u8 2 64, plain_8);
kernels!(turned: turned_64, 256 / 4, 4 x 2, 8 in 2, 64, plain 1 u8 2 64, plain_8);
kernels!(turned: turned_8_in_three / turned_8_in_three_early, 128 / 3, 1 x 4, 8 in 3, 8, plain 1 u8 2 64, plain_8);
kernels!(
    turned: turned_16_in_three / turned_16_in_three_early, 128 / 2, 1 x 4, 8 in 3, 16, plain 1 u8 2 64, plain_8
);
kernels!(turned: turned_8_deep / turned_8_deep_early, 128 / 3, 1 x 4, 8 in 3, 8, deep 1 u64 16 512, short_8);
kernels!(turned: turned_8_wide / turned_8_wide_early, 128 / 4, 1 x 4, 8 in 2, 8, wide 2 u64 16 512, short_8);
kernels!(turned: turned_16_wide / turned_16_wide_early, 128 / 4, 1 x 4, 8 in 2, 16, wide 2 u64 16 512, tall_8);
kernels!(turned: turned_32_wide / turned_32_wide_early, 256 / 4, 2 x 4, 8 in 2, 32, wide 1 u64 16 512, tall_8);
kernels!(turned: turned_48_wide / turned_48_wide_early, 192 / 3, 3 x 2, 8 in 2, 48, wide 1 u64 16 512, tall_8);
kernels!(turned: turned_64_wide / turned_64_wide_early, 256 / 3, 4 x 2, 8 in 2, 64, wide 1 u64 16 512, tall_8);

/// The kernels that do the same and then round 32 columns at a time to e2m1 codes over a scale.
macro_rules! coarse {
    ([$($how:tt)*] $early:literal, $name:ident, $threads:tt, $tall:tt, $rows:tt, $warps:tt) => {
        linear!(
            [
                /// Writes what e2m1 codes would keep of the values, those at the end of each head turned.
                $($how)*
            ] $early, $name, $threads / 4, $tall x 4, 8 in 2, $rows, plain 1 u8 2 64, plain_8,
            [mut y: DisjointSlice<u16, Grid>, positions: &[i32], speeds: &[f32], head: u32],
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
kernels!(coarse: coarse_8 / coarse_8_early, 128, 1, 8, 4);
kernels!(coarse: coarse_16 / coarse_16_early, 128, 1, 16, 4);
kernels!(coarse: coarse_32, 256, 2, 32, 8);

/// The kernels that write e4m3 codes, and a scale for 32 columns.
macro_rules! coded {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt, $step:tt in $stages:tt, $rows:tt,
        $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        linear!(
            [
                /// Writes e4m3 codes of the values, over a scale for 32 columns.
                $($how)*
            ] $early, $name, $threads / $bounds, $tall x 4, $step in $stages, $rows,
            $load $loads $scale $x_len $w_len, $multiply,
            [mut y: DisjointSlice<u32, Grid>, mut y_scale: DisjointSlice<u8, Grid>],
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
kernels!(coded: coded_8 / coded_8_early, 128 / 3, 1, 16 in 2, 8, plain 1 u8 2 64, plain_16);
kernels!(coded: coded_16 / coded_16_early, 128 / 2, 1, 16 in 2, 16, plain 1 u8 2 64, plain_16);
kernels!(coded: coded_32 / coded_32_early, 256 / 4, 2, 8 in 2, 32, plain 1 u8 2 64, plain_8);
kernels!(coded: coded_48, 384 / 4, 3, 8 in 2, 48, plain 1 u8 2 64, plain_8);
kernels!(coded: coded_8_deep / coded_8_deep_early, 128 / 3, 1, 8 in 3, 8, deep 1 u64 16 512, short_8);
kernels!(coded: coded_8_wide / coded_8_wide_early, 128 / 3, 1, 16 in 2, 8, wide 4 u64 16 512, short_16);
kernels!(coded: coded_16_wide / coded_16_wide_early, 128 / 2, 1, 16 in 2, 16, wide 4 u64 16 512, tall_16);
kernels!(coded: coded_32_wide / coded_32_wide_early, 256 / 4, 2, 8 in 2, 32, wide 1 u64 16 512, tall_8);
kernels!(coded: coded_48_wide / coded_48_wide_early, 384 / 2, 3, 8 in 2, 48, wide 1 u64 16 512, tall_8);
kernels!(coded: coded_64_wide / coded_64_wide_early, 512 / 2, 4, 8 in 2, 64, wide 1 u64 16 512, tall_8);

/// Multiplies all groups for weights that come 16 groups at a time, and rows that come eight at a time, so that three
/// blocks of up to 64 rows fit into the shared memory. The number of groups is a multiple of 16.
macro_rules! by_halves {
    ($threads:tt, $tall:tt, $rows:tt, $loads:tt, $from:ident, $thread:ident) => {{
        static mut X: SharedArray<u128, { 2 * $rows * 16 }, 16> = SharedArray::UNINIT;
        static mut W: SharedArray<u128, 256, 16> = SharedArray::UNINIT;
        static mut X_SCALE: SharedArray<u8, { 2 * $rows * 8 }, 8> = SharedArray::UNINIT;
        static mut W_SCALE: SharedArray<u8, 32, 8> = SharedArray::UNINIT;
        let (to_x, to_w) = (&raw mut X as *mut u128, &raw mut W as *mut u128);
        let (to_x_scale, to_w_scale) = (&raw mut X_SCALE as *mut u8, &raw mut W_SCALE as *mut u8);
        let From { x, x_scale, first, stride, rows, w, w_scale, first_w, first_w_scale, columns, k } = $from;
        let (warp, lane) = ($thread / 32, $thread % 32);
        unsafe { pad(to_x, to_x_scale, rows, $rows, 8, 2, $thread, $threads) };
        let mut next_w = [[0u32; 4]; 8];
        let mut sums = [0.0f32; 4];

        macro_rules! ask_w {
            ($at:expr, $stage:expr) => {{
                let (at, stage): (usize, usize) = ($at, $stage);
                weights!(wide, $loads, 16, 1, at, stage, k, $thread, $threads, w, first_w, columns, to_w, next_w,
                    w_scale, first_w_scale, to_w_scale);
            }};
        }
        macro_rules! ask_x {
            ($at:expr, $stage:expr) => {{
                let (at, stage): (usize, usize) = ($at, $stage);
                unsafe {
                    let (to, to_scale) = (to_x.add(stage * $rows * 16), to_x_scale.add(stage * $rows * 8));
                    inputs!(wide, 8, at, k, rows, $thread, $threads, x, first, stride, to, x_scale, to_scale);
                }
            }};
        }

        let steps = k / 8;
        ask_w!(0, 0);
        unsafe { cp_async_commit_group() };
        wait_if_early(EARLY);
        ask_x!(0, 0);
        unsafe { cp_async_commit_group() };
        let mut step = 0usize;
        while step < steps {
            let (half, whole) = (step % 2, step / 2);
            if half == 0 {
                share_weights!(wide, $loads, 16, $thread, $threads, 1, next_w, to_w);
                if step + 2 < steps {
                    ask_w!((whole + 1) * 16, (whole + 1) % 2);
                }
            }
            if step + 1 < steps {
                ask_x!((step + 1) * 8, 1 - half);
                unsafe {
                    cp_async_commit_group();
                    cp_async_wait_group(1);
                }
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            if warp < $tall {
                sums = unsafe {
                    let (x, x_scale) = (to_x.add(half * $rows * 16), to_x_scale.add(half * $rows * 8));
                    let w_scale = to_w_scale.add(whole % 2 * 16 + half * 8);
                    tall_8(sums, x, to_w, x_scale, w_scale, warp, 0, lane, 32, half * 16)
                };
            }
            step += 1;
            if step < steps {
                thread::sync_threads();
            }
        }
        sums
    }};
}

/// The way through the groups.
macro_rules! through {
    ($threads:tt, $tall:tt, 16 in 2, $rows:tt, halves $loads:tt, $multiply:ident, $from:ident, $thread:ident) => {
        by_halves!($threads, $tall, $rows, $loads, $from, $thread)
    };
    (
        $threads:tt, $tall:tt, $step:tt in $stages:tt, $rows:tt, $load:tt $loads:tt, $multiply:ident, $from:ident,
        $thread:ident
    ) => {
        {
            let room = room!(1, $step in $stages, $rows, $load);
            all_steps!($threads, $tall x 1, $step in $stages, $rows, $load $loads, $multiply, $from, room, $thread)
        }
    };
}

/// `rt_fused_qkv_shard_mxfp8_p12_kernel` (:736): multiplies rows by this rank's part of two matrices, that for the
/// queries, from which the first blocks take eight columns each, and that for the keys and values. The results are
/// bf16, first those for the queries of all rows. They go to `out`, or if there is a `state`, right into the ring's
/// send buffer. In that case the last block tells the CPU. It counts `extra` blocks of another kernel too, and with
/// them there are `count` numbers to send. `sent` then has the collective's number.
macro_rules! project {
    (
        [$($how:tt)*] $early:literal, $name:ident, $threads:tt / $bounds:tt, $tall:tt, $step:tt in $stages:tt,
        $rows:tt, $load:tt $loads:tt $scale:tt $x_len:tt $w_len:tt, $multiply:ident
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_fused_qkv_shard_mxfp8_p12_kernel` (:736).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $bounds)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == $x_len * x_scale.len(), queries.len() == $w_len * queries_scale.len(),
                values.len() == $w_len * values_scale.len(),
                for_queries + for_values <= 8 * grid.x, m <= $rows * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[$scale], queries: &[u128], queries_scale: &[$scale], values: &[u128],
                values_scale: &[$scale], mut out: DisjointSlice<u32, Grid>, control: &[Control], state: &[State],
                waves: &[Waves], slab: &[Word<u8>], flags: u32, extra: u32, count: u64,
                mut sent: DisjointSlice<u64, Grid>,
                m: u32, for_queries: u32, for_values: u32, k: u32, queries_row: u32, values_row: u32,
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let (all_rows, k) = (m as usize, k as usize);
                let (for_queries, for_values) = (for_queries as usize, for_values as usize);
                let first = thread::blockIdx_y() as usize * $rows;
                let column = thread::blockIdx_x() as usize * 8;
                let rows = all_rows.saturating_sub(first).min($rows);
                let thread = thread::threadIdx_x() as usize;
                let sending = state.len() > 0;
                let mut signal = || {
                    let all = thread::gridDim_x() * thread::gridDim_y() + extra;
                    let last = last_of(&waves[0].projected, all);
                    if last {
                        let own = (all_rows * (for_queries + for_values)) as u64;
                        let count = if count > 0 { count } else { own };
                        let order = Send { op: op::GATHER_BF16, flags, count, width: 2 };
                        let seq = state[0].signal(&control[0], &order, false, -1);
                        if sent.len() > 0 {
                            Sink::of(&mut sent).put(0, seq);
                        }
                    }
                    last
                };
                if rows == 0 || column >= for_queries + for_values {
                    wait_if_early(EARLY);
                    if sending {
                        thread::sync_threads();
                        if thread == 0 {
                            signal();
                        }
                    }
                    start_next_kernel(EARLY);
                    return;
                }
                let second = column >= for_queries;
                let (w, w_scale) = if second { (values, values_scale) } else { (queries, queries_scale) };
                let first_row = if second { values_row } else { queries_row } as usize;
                let (column, width) = if second { (column - for_queries, for_values) } else { (column, for_queries) };
                let from = From {
                    x, x_scale, first: first * k, stride: k, rows, w, w_scale, first_w: (first_row + column) * k,
                    first_w_scale: (first_row + column) / 32 * k, columns: k, k,
                };
                let sums =
                    through!($threads, $tall, $step in $stages, $rows, $load $loads, $multiply, from, thread);
                let (warp, lane) = (thread / 32, thread % 32);
                let put = |to: Sink<u32>, cached: bool| {
                    let row = warp * 16 + lane / 4;
                    let base = if second { all_rows * for_queries } else { 0 } + column + lane % 4 * 2;
                    let mut one = |row: usize, a: f32, b: f32| {
                        let (at, pair) = ((base + (first + row) * width) / 2, convert::cvt_bf16x2_f32(a, b));
                        if cached { to.put(at, pair) } else { to.store(at, pair) }
                    };
                    if warp < $tall && row < rows {
                        one(row, sums[0], sums[1]);
                    }
                    if warp < $tall && row + 8 < rows {
                        one(row + 8, sums[2], sums[3]);
                    }
                };
                if !sending {
                    put(Sink::of(&mut out), true);
                    start_next_kernel(EARLY);
                    return;
                }
                static mut FREE: SharedArray<u32, 1> = SharedArray::UNINIT;
                let state = &state[0];
                if thread < 32 {
                    let ok = wait_for_shared_credit(&control[0], state, state.seq.get().wrapping_add(1));
                    if thread == 0 {
                        unsafe { FREE[0] = ok as u32 };
                    }
                }
                thread::sync_threads();
                if unsafe { FREE[0] } != 0 && warp < $tall {
                    let slot = state.slot_of(state.seq.get().wrapping_add(1));
                    put(Slab(slab).at(state.send[slot].get()).cast(), false);
                }
                fence::threadfence();
                thread::sync_threads();
                if thread == 0 && signal() {
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
kernels!(project: project_queries_8 / project_queries_8_early, 256 / 4, 1, 16 in 2, 8, plain 1 u8 2 64, plain_16);
kernels!(
    project: project_queries_16 / project_queries_16_early, 256 / 4, 1, 16 in 2, 16, plain 1 u8 2 64, plain_16
);
kernels!(project: project_queries_32 / project_queries_32_early, 128 / 4, 2, 8 in 2, 32, plain 1 u8 2 64, plain_8);
kernels!(
    project: project_queries_8_deep / project_queries_8_deep_early, 128 / 2, 1, 16 in 3, 8, deep 1 u64 16 512, short_16
);
kernels!(
    project: project_queries_8_wide / project_queries_8_wide_early, 128 / 4, 1, 16 in 2, 8, wide 2 u64 16 512, short_16
);
kernels!(
    project: project_queries_16_wide / project_queries_16_wide_early, 128 / 4, 1, 16 in 2, 16, wide 2 u64 16 512,
    tall_16
);
kernels!(
    project: project_queries_32_wide / project_queries_32_wide_early, 128 / 4, 2, 16 in 2, 32, wide 2 u64 16 512,
    tall_16
);
kernels!(
    project: project_queries_48_wide / project_queries_48_wide_early, 128 / 4, 3, 16 in 2, 48, halves 2 u64 16 512,
    tall_8
);
kernels!(
    project: project_queries_64_wide / project_queries_64_wide_early, 128 / 4, 4, 16 in 2, 64, halves 2 u64 16 512,
    tall_8
);
