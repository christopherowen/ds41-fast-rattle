//! The projection of the four streams to a row's 24 mixing numbers, and the split of its weights into three bf16.
//!
//! The paths and lines are those of ds41-fast's src/runtime.

use crate::tools::{
    add_down, balance, comes_last, copy_16, evict_first, evict_last, four_lanes, in_three, load_16, load_floats_cg,
    load_four_parts, sync_any, two, whole,
};
use ds41_ring::state::{Control, Send, Slab, State};
use ds41_ring::span::{Sink, Span, Word};
use crate::wire::{Waves, last_of, wait_for_shared_credit};
use ds41_common::{Grid, put};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::DeviceAtomicU32;
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp,
};

/// The collective that gathers what all ranks have, `ALLGATHER_BF16_1HOP`.
const GATHER: u32 = 7;

/// Words of 16 bytes in a row's four streams.
const ROW: usize = 2560;

/// Four products of a word of bf16 with one of another, added to `$sum` in the C++'s order.
macro_rules! products {
    ($sum:expr, $x:expr, $y:expr, $k:ident) => {{
        let (a, b) = two!($x, $k as u32 * 32);
        let (c, d) = two!($y, $k as u32 * 32);
        $sum = a.mul_add(c, b.mul_add(d, $sum));
    }};
}

#[cuda_module]
pub mod small {
    use super::*;

    /// `rt_mhc_project_smallm_bf16_kernel` (05_embed_mhc.cuh:111): a block multiplies up to eight rows by one of the 24
    /// columns of bf16 weights, and by the row's scale.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scales.len(), weights.len() == 61440, mixes.len() == 24 * scales.len(), 24 <= grid.x,
        scales.len() <= 8 * grid.y,
    ))]
    pub fn project_few_rows(streams: &[u128], weights: &[u128], scales: &[f32], mut mixes: DisjointSlice<f32, Grid>) {
        static mut PARTS: SharedArray<f32, 64> = SharedArray::UNINIT;
        let _ = launch;
        let column = thread::blockIdx_x() as usize;
        let first = thread::blockIdx_y() as usize * 8;
        let rows = scales.len().saturating_sub(first).min(8);
        if column >= 24 || rows == 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let policy = if scales.len() > 8 { evict_last() } else { evict_first() };
        let mut sums = [0.0f32; 8];
        let mut at = thread;
        while at < ROW {
            let weight = whole(load_16(&weights[column * ROW + at], policy));
            #[unroll]
            for row in 0..8usize {
                if row < rows {
                    let word = streams[(first + row) * ROW + at];
                    #[unroll]
                    for k in 0..4u32 {
                        products!(sums[row], word, weight, k);
                    }
                }
            }
            at += 256;
        }
        #[unroll]
        for row in 0..8usize {
            if row < rows {
                let mut sum = sums[row];
                add_down!(shuffle_down_f32, sum);
                if thread % 32 == 0 {
                    unsafe { PARTS[row * 8 + thread / 32] = sum };
                }
            }
        }
        thread::sync_threads();
        if thread < rows {
            let at = thread * 8;
            let sum = unsafe {
                PARTS[at] + PARTS[at + 1] + PARTS[at + 2] + PARTS[at + 3] + PARTS[at + 4] + PARTS[at + 5]
                    + PARTS[at + 6] + PARTS[at + 7]
            };
            put!(mixes, (first + thread) * 24 + column, sum * scales[first + thread]);
        }
    }

    /// `rt_mhc_project_smallm_f32_kernel<8>` (05_embed_mhc.cuh:176): the same with weights of f32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 4)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 5120 * scales.len(), weights.len() == 122880, mixes.len() == 24 * scales.len(), 24 <= grid.x,
        scales.len() <= 8 * grid.y,
    ))]
    pub fn project_few_wide_rows(
        streams: &[u64], weights: &[u128], scales: &[f32], mut mixes: DisjointSlice<f32, Grid>,
    ) {
        static mut PARTS: SharedArray<f32, 64> = SharedArray::UNINIT;
        let _ = launch;
        let column = thread::blockIdx_x() as usize;
        let first = thread::blockIdx_y() as usize * 8;
        let rows = scales.len().saturating_sub(first).min(8);
        if column >= 24 || rows == 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let policy = if scales.len() > 8 { evict_last() } else { evict_first() };
        let mut sums = [0.0f32; 8];
        let mut at = thread;
        while at < 2 * ROW {
            let by = load_16(&weights[column * (2 * ROW) + at], policy);
            #[unroll]
            for row in 0..8usize {
                if row < rows {
                    sums[row] = add_two(sums[row], streams[(first + row) * (2 * ROW) + at], by);
                }
            }
            at += 256;
        }
        #[unroll]
        for row in 0..8usize {
            if row < rows {
                let mut sum = sums[row];
                add_down!(shuffle_down_f32, sum);
                if thread % 32 == 0 {
                    unsafe { PARTS[row * 8 + thread / 32] = sum };
                }
            }
        }
        thread::sync_threads();
        if thread < rows {
            let at = thread * 8;
            let sum = unsafe {
                ((PARTS[at] + PARTS[at + 1]) + (PARTS[at + 2] + PARTS[at + 3]))
                    + ((PARTS[at + 4] + PARTS[at + 5]) + (PARTS[at + 6] + PARTS[at + 7]))
            };
            put!(mixes, (first + thread) * 24 + column, sum * scales[first + thread]);
        }
    }

    /// `rt_split_pack_hc_fn_f32_kernel` (include/ds41_mhc_split40.cuh:329): the 24 columns of f32 weights as sums of
    /// three bf16, in the order in which `project_in_40` copies them: for each 64 of a stream, for each stream, the
    /// three terms. The eight words of a column are turned by its number, which spares the tensor core's loads bank
    /// conflicts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(192)]
    #[launch_contract(domain = 2, coordinates = u32, block = (192, 1, 1), requires = (
        weights.len() == 122880, split.len() == 184320, 80 <= grid.x, 4 <= grid.y,
    ))]
    pub fn split_mix_weights(weights: &[u128], mut split: DisjointSlice<u128, Grid>) {
        let _ = launch;
        let (part, stream) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        let thread = thread::threadIdx_x() as usize;
        if part >= 80 || stream >= 4 {
            return;
        }
        let from = thread / 8 * (2 * ROW) + stream * (ROW / 2) + part * 16 + thread % 8 * 2;
        let (a, b) = (crate::tools::floats!(weights[from]), crate::tools::floats!(weights[from + 1]));
        let (one, two) = (in_three(a.0, a.1), in_three(a.2, a.3));
        let (three, four) = (in_three(b.0, b.1), in_three(b.2, b.3));
        let to = (part * 4 + stream) * 576 + (thread ^ thread / 8 % 8);
        #[unroll]
        for term in 0..3usize {
            put!(split, to + term * 192, whole([one[term], two[term], three[term], four[term]]));
        }
    }
}

/// Two pairs of bf16 by four weights, added to `sum` in the C++'s order.
#[inline(always)]
fn add_two(sum: f32, pairs: u64, by: [u32; 4]) -> f32 {
    let (a, b) = two!(pairs, 0);
    let (c, d) = two!(pairs, 32);
    let sum = a.mul_add(f32::from_bits(by[0]), b.mul_add(f32::from_bits(by[1]), sum));
    c.mul_add(f32::from_bits(by[2]), d.mul_add(f32::from_bits(by[3]), sum))
}

/// `rt_mhc_project_smallm_f32_kernel` with eight parts for each number, for blocks of `$rows` rows and `$columns`
/// columns. `$exact` is for launches with exactly `$rows` rows.
macro_rules! project_in_8 {
    ($(#[doc = $doc:literal])* $name:ident, $rows:literal, $columns:literal, $blocks:literal, $exact:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Multiples of 8 along y: each group of rows has eight blocks. The contract can't ask for that.
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                streams.len() == 5120 * rows, weights.len() == 122880, parts.len() == 192 * rows, scales.len() == rows,
                24 <= $columns * grid.x, 8 <= grid.y, 8 * rows <= $rows * grid.y,
            ))]
            pub fn $name(
                streams: &[u64], weights: &[u128], scales: &[f32], mut parts: DisjointSlice<f32, Grid>, rows: u32,
                arrived: &[DeviceAtomicU32], factors: &[f32], offsets: &[f32], mut before: DisjointSlice<f32, Grid>,
                mut after: DisjointSlice<f32, Grid>, mut matrix: DisjointSlice<f32, Grid>,
            ) {
                static mut SUMS: SharedArray<f32, { $columns * $rows * 4 }> = SharedArray::UNINIT;
                let _ = launch;
                let rows = rows as usize;
                let first_column = thread::blockIdx_x() as usize * $columns;
                let (first, part) = (thread::blockIdx_y() as usize / 8 * $rows, thread::blockIdx_y() as usize % 8);
                let here = rows.saturating_sub(first).min($rows);
                if first_column >= 24 || here == 0 {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let from = part * 640 + thread;
                let policy = if rows > $rows { evict_last() } else { evict_first() };
                let mut sums = [[0.0f32; $rows]; $columns];

                // The weights of the next step are asked for before this step's work.
                let mut by = [[0u32; 4]; $columns];
                #[unroll]
                for column in 0..$columns as usize {
                    by[column] = load_16(&weights[(first_column + column) * (2 * ROW) + from], policy);
                }
                #[unroll]
                for step in 0..5usize {
                    let mut next = [[0u32; 4]; $columns];
                    if step < 4 {
                        #[unroll]
                        for column in 0..$columns as usize {
                            let at = (first_column + column) * (2 * ROW) + from + (step + 1) * 128;
                            next[column] = load_16(&weights[at], policy);
                        }
                    }
                    #[unroll]
                    for row in 0..$rows as usize {
                        if $exact || row < here {
                            let pairs = streams[(first + row) * (2 * ROW) + from + step * 128];
                            #[unroll]
                            for column in 0..$columns as usize {
                                sums[column][row] = add_two(sums[column][row], pairs, by[column]);
                            }
                        }
                    }
                    by = next;
                }

                #[unroll]
                for column in 0..$columns as usize {
                    #[unroll]
                    for row in 0..$rows as usize {
                        if row < here {
                            let mut sum = sums[column][row];
                            add_down!(shuffle_down_f32, sum);
                            if thread % 32 == 0 {
                                unsafe { SUMS[(column * $rows + row) * 4 + thread / 32] = sum };
                            }
                        }
                    }
                }
                thread::sync_threads();
                if thread < $columns * here {
                    let (column, row) = (thread / here, thread % here);
                    let at = (column * $rows + row) * 4;
                    let sum = unsafe { (SUMS[at] + SUMS[at + 1]) + (SUMS[at + 2] + SUMS[at + 3]) };
                    put!(parts, ((first + row) * 24 + first_column + column) * 8 + part, sum);
                }

                if arrived.len() > 0 && comes_last!(arrived, thread) && thread % 32 < 16 {
                    let mut row = thread / 32;
                    while row < rows {
                        balance!(
                            row, thread as u32 % 32, 0, scales[row], factors, offsets, before, after, matrix,
                            |at| {
                                let at = (row * 24 + at) * 8;
                                assert!(at + 8 <= parts.len());
                                unsafe {
                                    let from = parts.get_unchecked_mut(at) as *const f32;
                                    load_four_parts(from) + load_four_parts(from.add(4))
                                }
                            }
                        );
                        row += 4;
                    }
                }
            }
        }
    };
}

project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<1, 8, 1, true>` (05_embed_mhc.cuh:176): a block multiplies an eighth of the
    /// only row by an eighth of one of the 24 columns of f32 weights. With a counter in `arrived` the last block adds
    /// up the parts and makes the weights and the mixing matrix from them, as `balance_mixes` does.
    project_row_in_8, 1, 1, 4, true
);
project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<4, 8, 1, false>`: the same for up to four rows.
    project_4_in_8, 4, 1, 4, false
);
project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<6, 8, 1, true>`: the same for exactly six rows.
    project_6_in_8, 6, 1, 4, true
);
project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<8, 8, 1, false>`: the same for up to eight rows.
    project_8_in_8, 8, 1, 4, false
);
project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<16, 8, 1, false>`: the same for up to sixteen rows.
    project_16_in_8, 16, 1, 4, false
);
project_in_8!(
    /// `rt_mhc_project_smallm_f32_kernel<8, 8, 4, false>`: the same for any number of rows, with four columns to a
    /// block.
    project_many_in_8, 8, 4, 2, false
);

/// The sum of the forty parts of a number, of which the first is at `$at`.
macro_rules! sum_in_40 {
    ($parts:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at + 40 <= $parts.len());
        let mut sum = 0.0f32;
        let mut word = 0usize;
        while word < 10 {
            sum += unsafe { load_four_parts(($parts.get_unchecked_mut(at) as *const f32).add(word * 4)) };
            word += 1;
        }
        sum
    }};
}

/// A kernel whose blocks each multiply a fortieth of up to `16 * $tiles` rows by eight of the 24 columns of weights, as
/// tensor core tiles. `$threads` threads, at least 128, load. With `$floats` the weights are f32, which the block
/// splits into three bf16; otherwise they are split already. The second index of a block counts from `$from`, up to
/// `$places`. `$end` does the rest, with each lane's four sums of each of the three terms in `$sums`.
macro_rules! in_40 {
    ($(#[doc = $doc:literal])* $name:ident, $tiles:literal, $threads:literal, $blocks:literal, $ahead:literal,
        $floats:literal, $places:literal, from $from:expr, requires ($($requires:tt)*),
        ($streams:ident, $weights:ident, $rows:ident, $($arguments:tt)*),
        |$thread:ident, $tile:ident, $lane:ident, $eight:ident, $sums:ident| { $($end:tt)* }) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                $streams.len() == 2560 * $rows, $rows <= 16 * $tiles, $($requires)*, 3 <= grid.x, $places <= grid.y,
            ))]
            pub fn $name($streams: &[u128], $weights: &[u128], $rows: u32, $($arguments)*) {
                /// Two buffers of all rows, 64 values each. The eight words of a row are turned by its number.
                static mut ROWS: SharedArray<u128, { 2 * 16 * $tiles * 8 }, 16> = SharedArray::UNINIT;
                /// Two buffers of three terms for eight columns, 64 values each, turned in the same way.
                static mut BY: SharedArray<u128, { 2 * 3 * 8 * 8 }, 16> = SharedArray::UNINIT;
                const STEPS: usize = 8;
                let _ = launch;
                let $rows = $rows as usize;
                let ($eight, place) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
                if $eight >= 3 || place >= $places || $rows > 16 * $tiles {
                    return;
                }
                let part = $from as usize + place;
                let $thread = thread::threadIdx_x() as usize;
                let ($tile, $lane) = ($thread / 32, $thread % 32);
                let (first, last) = (evict_first(), evict_last());

                // Rows past the end count as zeros.
                let mut at = $thread + $rows * 8;
                while at < 16 * $tiles * 8 {
                    unsafe {
                        ROWS[at] = 0;
                        ROWS[16 * $tiles * 8 + at] = 0;
                    }
                    at += $threads;
                }

                let to_rows = |buffer: usize| unsafe { (&raw mut ROWS as *mut u128).add(buffer * (16 * $tiles * 8)) };
                let to_by = |buffer: usize| unsafe { (&raw mut BY as *mut u128).add(buffer * 192) };
                // A step has 64 columns of one stream. A block has two times 64 of each.
                let copy_rows = |step: usize| {
                    let mut at = $thread;
                    while at < $rows * 8 {
                        let (row, word) = (at / 8, at % 8);
                        let from = (row * 4 + step % 4) * 640 + (part * 2 + step / 4) * 8 + word;
                        let to = row * 8 + (word ^ row % 8);
                        unsafe { copy_16(to_rows(step % 2).add(to), &$streams[from], last) };
                        at += $threads;
                    }
                };
                let load_weights = |step: usize| {
                    let from = ($eight * 8 + $thread / 16) * (2 * ROW) + step % 4 * (ROW / 2);
                    load_floats_cg(&$weights[from + (part * 2 + step / 4) * 16 + $thread % 16], first)
                };
                let split = |by: [f32; 4], buffer: usize| {
                    let (row, word) = ($thread / 16, $thread % 16 / 2);
                    let (one, two) = (in_three(by[0], by[1]), in_three(by[2], by[3]));
                    #[unroll]
                    for term in 0..3usize {
                        let to = (term * 8 + row) * 8 + (word ^ row);
                        let pair = one[term] as u64 | (two[term] as u64) << 32;
                        unsafe { *(to_by(buffer).add(to) as *mut u64).add($thread % 2) = pair };
                    }
                };
                let copy_weights = |step: usize| {
                    let mut at = $thread;
                    while at < 192 {
                        let (term, row, word) = (at / 64, at / 8 % 8, at % 8);
                        let from = (part * 2 + step / 4) * 2304 + step % 4 * 576 + term * 192 + ($eight * 8 + row) * 8;
                        unsafe { copy_16(to_by(step % 2).add(at), &$weights[from + word], first) };
                        at += $threads;
                    }
                };

                let mut $sums = [[0.0f32; 4]; 3];
                let mut waiting = [[0.0f32; 4]; $ahead];
                if $floats {
                    copy_rows(0);
                    unsafe { cp_async_commit_group() };
                    if $thread < 128 {
                        #[unroll]
                        for step in 0..$ahead as usize {
                            waiting[step] = load_weights(step);
                        }
                        split(waiting[0], 0);
                    }
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                } else {
                    copy_weights(0);
                    copy_rows(0);
                    unsafe { cp_async_commit_group() };
                }
                #[unroll]
                for step in 0..STEPS {
                    let more = step + 1 < STEPS;
                    if more {
                        if !$floats {
                            copy_weights(step + 1);
                        }
                        copy_rows(step + 1);
                        unsafe { cp_async_commit_group() };
                        if $floats && step + $ahead < STEPS && $thread < 128 {
                            waiting[step % $ahead] = load_weights(step + $ahead);
                        }
                    }
                    if !$floats {
                        if more {
                            unsafe { cp_async_wait_group(1) };
                        } else {
                            unsafe { cp_async_wait_all() };
                        }
                        thread::sync_threads();
                    }
                    if $tile < $tiles {
                        let row = $tile * 16 + $lane % 16;
                        #[unroll]
                        for half in 0..2usize {
                            unsafe {
                                let x = to_rows(step % 2).add(row * 8) as *const u32;
                                let x_low = ldmatrix_x4(x.add(((half * 4 + $lane / 16) ^ $lane % 8) * 4));
                                let x_high = ldmatrix_x4(x.add(((half * 4 + 2 + $lane / 16) ^ $lane % 8) * 4));
                                #[unroll]
                                for term in 0..3usize {
                                    let by = to_by(step % 2).add((term * 8 + $lane % 8) * 8) as *const u32;
                                    let y = ldmatrix_x4(by.add(((half * 4 + $lane / 8) ^ $lane % 8) * 4));
                                    $sums[term] = mma_m16n8k16_f32_bf16($sums[term], x_low, [y[0], y[1]]);
                                    $sums[term] = mma_m16n8k16_f32_bf16($sums[term], x_high, [y[2], y[3]]);
                                }
                            }
                        }
                    }
                    if more {
                        if $floats {
                            if $thread < 128 {
                                split(waiting[(step + 1) % $ahead], (step + 1) % 2);
                            }
                            unsafe { cp_async_wait_all() };
                        }
                        thread::sync_threads();
                    }
                }
                $($end)*
            }
        }
    };
}

/// `rt_mhc_project_hilo_tc_split40_kernel`: writes a block's sums as its parts of eight numbers, and the last block
/// makes the weights and the mixing matrix from all parts. With `$paired` a warp of it balances two rows at once.
macro_rules! project_in_40 {
    ($(#[doc = $doc:literal])* $name:ident, $tiles:literal, $threads:literal, $blocks:literal, $ahead:literal,
        $floats:literal, $paired:literal) => {
        in_40!(
            $(#[doc = $doc])*
            $name, $tiles, $threads, $blocks, $ahead, $floats, 40, from 0, requires (parts.len() == 960 * rows),
            (
                streams, weights, rows, mut parts: DisjointSlice<f32, Grid>, arrived: &[DeviceAtomicU32],
                scales: &[f32], factors: &[f32], offsets: &[f32], mut before: DisjointSlice<f32, Grid>,
                mut after: DisjointSlice<f32, Grid>, mut matrix: DisjointSlice<f32, Grid>
            ),
            |thread, tile, lane, eight, sums| {
                if tile < $tiles {
                    let column = eight * 8 + lane % 4 * 2;
                    #[unroll]
                    for k in 0..4usize {
                        let row = tile * 16 + lane / 4 + k / 2 * 8;
                        if row < rows {
                            let sum = sums[0][k] + (sums[1][k] + sums[2][k]);
                            put!(parts, (row * 24 + column + k % 2) * 40 + thread::blockIdx_y() as usize, sum);
                        }
                    }
                }

                if arrived.len() > 0 && comes_last!(arrived, thread) && ($paired || lane < 16) {
                    let at_once = if $paired { 2 } else { 1 };
                    let mut row = tile * at_once + lane / 16;
                    while row < rows {
                        balance!(
                            row, lane as u32 % 16, lane as u32 & 16, scales[row], factors, offsets, before, after,
                            matrix,
                            |at| sum_in_40!(parts, (row * 24 + at) * 40)
                        );
                        row += at_once * ($threads / 32);
                    }
                }
            }
        );
    };
}

project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<1, true, false>` (include/ds41_mhc_split40.cuh:16): a block multiplies a
    /// fortieth of up to 16 rows by eight of the 24 columns of f32 weights, as tensor core tiles, with the weights as
    /// three bf16 terms. With a counter in `arrived` the last block adds up the parts and makes the weights and the
    /// mixing matrix from them, as `balance_mixes` does.
    project_16_in_40, 1, 128, 4, 4, true, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<2, true, false>`: the same for up to 32 rows.
    project_32_in_40, 2, 128, 4, 4, true, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<4, true, false>`: the same for up to 64 rows.
    project_64_in_40, 4, 128, 4, 2, true, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<6, true, false>`: the same for up to 96 rows.
    project_96_in_40, 6, 192, 2, 2, true, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<8, true, false>`: the same for up to 128 rows.
    project_128_in_40, 8, 256, 2, 2, true, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<1, true, true>`: as `project_16_in_40`, but a warp of the last block
    /// balances two rows.
    project_16_in_40_paired, 1, 128, 4, 4, true, true
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<1, false, false>`: as `project_16_in_40`, with weights that
    /// `split_mix_weights` split before.
    project_16_in_40_split, 1, 128, 4, 4, false, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<2, false, false>`: the same for up to 32 rows.
    project_32_in_40_split, 2, 128, 4, 4, false, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<4, false, false>`: the same for up to 64 rows.
    project_64_in_40_split, 4, 128, 4, 2, false, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<6, false, false>`: the same for up to 96 rows.
    project_96_in_40_split, 6, 192, 2, 2, false, false
);
project_in_40!(
    /// `rt_mhc_project_hilo_tc_split40_kernel<8, false, false>`: the same for up to 128 rows.
    project_128_in_40_split, 8, 256, 2, 2, false, false
);

#[cuda_module]
pub mod terms {
    use super::*;

    /// `rt_mhc_split40_terms_kernel` (include/ds41_mhc_behind_ar.hpp:547): as `project_16_in_40_paired` for up to eight
    /// rows, but the block loads all that it multiplies at once, and a warp has each of the three terms.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, weights.len() == 122880, parts.len() == 960 * rows, rows <= 8, arrived.len() == 1,
        scales.len() == rows, 3 <= grid.x, 40 <= grid.y,
    ))]
    pub fn project_8_in_40_by_terms(
        streams: &[u128], weights: &[u128], mut parts: DisjointSlice<f32, Grid>, rows: u32, arrived: &[DeviceAtomicU32],
        scales: &[f32], factors: &[f32], offsets: &[f32], mut before: DisjointSlice<f32, Grid>,
        mut after: DisjointSlice<f32, Grid>, mut matrix: DisjointSlice<f32, Grid>,
    ) {
        /// Eight steps of eight rows, and three terms of eight steps of eight columns, 64 values each. The eight words
        /// of a row are turned by its number.
        static mut ROWS: SharedArray<u128, 512, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<u128, 1536, 16> = SharedArray::UNINIT;
        /// The sums of the second and the third term.
        static mut SUMS: SharedArray<[f32; 2], 64> = SharedArray::UNINIT;
        let _ = launch;
        let rows = rows as usize;
        let (eight, part) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        if eight >= 3 || part >= 40 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (first, last) = (evict_first(), evict_last());
        let to_rows = &raw mut ROWS as *mut u128;
        let to_by = &raw mut BY as *mut u128;
        // The word where a step's columns start: 64 of one stream. A block has two times 64 of each.
        let start = |step: usize| step % 4 * 640 + (part * 2 + step / 4) * 8;
        #[unroll]
        for k in 0..4usize {
            let (step, row, word) = (2 * k + thread / 64, thread / 8 % 8, thread % 8);
            let to = unsafe { to_rows.add((step * 8 + row) * 8 + (word ^ row)) };
            if row < rows {
                unsafe { copy_16(to, &streams[row * ROW + start(step) + word], last) };
            } else {
                // Rows past the end count as zeros.
                unsafe { *to = 0 };
            }
        }
        unsafe { cp_async_commit_group() };
        let (row, word) = (thread / 16, thread % 16);
        let mut by = [[0.0f32; 4]; 8];
        #[unroll]
        for step in 0..8usize {
            by[step] = load_floats_cg(&weights[(eight * 8 + row) * (2 * ROW) + 2 * start(step) + word], first);
        }
        #[unroll]
        for step in 0..8usize {
            let (one, two) = (in_three(by[step][0], by[step][1]), in_three(by[step][2], by[step][3]));
            #[unroll]
            for term in 0..3usize {
                let to = ((term * 8 + step) * 8 + row) * 8 + (word / 2 ^ row);
                let pair = one[term] as u64 | (two[term] as u64) << 32;
                unsafe { *(to_by.add(to) as *mut u64).add(word % 2) = pair };
            }
        }
        unsafe { cp_async_wait_all() };
        thread::sync_threads();

        // The lower half of a tile's rows would be zeros.
        let mut sums = [0.0f32; 4];
        if warp < 3 {
            let row = lane % 8;
            #[unroll]
            for step in 0..8usize {
                #[unroll]
                for half in 0..2usize {
                    let word = (half * 4 + lane / 8) ^ row;
                    unsafe {
                        let x = ldmatrix_x4(to_rows.add((step * 8 + row) * 8 + word) as *const u32);
                        let y = ldmatrix_x4(to_by.add(((warp * 8 + step) * 8 + row) * 8 + word) as *const u32);
                        sums = mma_m16n8k16_f32_bf16(sums, [x[0], 0, x[1], 0], [y[0], y[1]]);
                        sums = mma_m16n8k16_f32_bf16(sums, [x[2], 0, x[3], 0], [y[2], y[3]]);
                    }
                }
            }
            if warp != 0 {
                unsafe { SUMS[(warp - 1) * 32 + lane] = [sums[0], sums[1]] };
            }
        }
        thread::sync_threads();
        let mut comes_last = false;
        if warp == 0 {
            let (row, column) = (lane / 4, eight * 8 + 2 * (lane % 4));
            if row < rows {
                let (two, three) = unsafe { (SUMS[lane], SUMS[32 + lane]) };
                let at = (row * 24 + column) * 40 + part;
                put!(parts, at, sums[0] + (two[0] + three[0]));
                put!(parts, at + 40, sums[1] + (two[1] + three[1]));
            }
            // The count releases what the warp has written.
            warp::sync_mask(u32::MAX);
            comes_last = lane == 0 && last_of(&arrived[0], thread::gridDim_x() * thread::gridDim_y());
        }
        let row = thread / 16;
        if sync_any(comes_last) && row < rows {
            balance!(
                row, lane as u32 % 16, lane as u32 & 16, scales[row], factors, offsets, before, after, matrix,
                |at| sum_in_40!(parts, (row * 24 + at) * 40)
            );
        }
    }
}

in_40!(
    /// `rt_mhc_shard_split30_dmr_kernel` (include/ds41_mhc_sharded.cuh:234): as `project_16_in_40_paired` for up to
    /// eight rows, but a rank has ten of the forty parts. The last block of three groups adds up the parts of its
    /// group, right into the ring's send buffer: from its float `begin` on, 24 numbers for each row and group. The
    /// kernel that writes the projections before them counts its blocks in the same counter. The last one of `all`
    /// signals the collective, and writes its sequence number to `told`.
    project_share, 1, 128, 4, 4, true, 10, from (rank as usize * 10),
    requires (parts.len() == 240 * rows, rows <= 8, rank < 4, groups.len() == 9, control.len() == 1, state.len() == 1,
        waves.len() == 1, told.len() == 1),
    (
        streams, weights, rows, mut parts: DisjointSlice<f32, Grid>, groups: &[DeviceAtomicU32], rank: u32,
        control: &[Control], state: &[State], waves: &[Waves], slab: &[Word<u8>], begin: u32, all: u32, count: u64,
        flags: u32, mut told: DisjointSlice<u64, Grid>
    ),
    |thread, tile, lane, eight, sums| {
        let place = thread::blockIdx_y() as usize;
        // Four, four and two parts are a group's, or two, four and four.
        let (group, start, parts_of_group) = match (rank % 2, place) {
            (0, 0..4) => (0, 0, 4),
            (0, 4..8) => (1, 4, 4),
            (0, _) => (2, 8, 2),
            (_, 0..2) => (0, 0, 2),
            (_, 2..6) => (1, 2, 4),
            _ => (2, 6, 4),
        };
        let (control, state, waves) = (&control[0], &state[0], &waves[0]);
        if tile == 0 {
            let (row, column) = (lane / 4, eight * 8 + lane % 4 * 2);
            let parts = Sink::of(&mut parts);
            if row < rows {
                #[unroll]
                for k in 0..2usize {
                    let sum = sums[0][k] + (sums[1][k] + sums[2][k]);
                    parts.cast::<u32>().store((row * 24 + column + k) * 10 + place, sum.to_bits());
                }
            }
            fence::threadfence();
            warp::sync_mask(u32::MAX);
            let last = lane == 0 && last_of(&groups[eight * 3 + group], parts_of_group);
            if warp::shuffle(last as u32, 0) != 0 {
                warp::sync_mask(u32::MAX);
                fence::threadfence();
                let next = state.seq.get().wrapping_add(1);
                if wait_for_shared_credit(control, state, next) {
                    // Lane 0 knows that the card is done with the buffer, and the others only by a shuffle.
                    warp::sync_mask(u32::MAX);
                    if row < rows {
                        let to = Slab(slab).at(state.send[state.slot_of(next)].get()).cast::<u32>();
                        let to = to.from(begin as usize + (row * 3 + group) * 24 + column);
                        let mut both = [0.0f32; 2];
                        #[unroll]
                        for k in 0..2usize {
                            let from = parts.read().from((row * 24 + column + k) * 10 + start);
                            both[k] = from.past(0) + from.past(1);
                            if parts_of_group == 4 {
                                both[k] += from.past(2) + from.past(3);
                            }
                        }
                        #[unroll]
                        for k in 0..2usize {
                            to.store(k, both[k].to_bits());
                        }
                    }
                    fence::threadfence_system();
                }
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 && last_of(&waves.projected, all) {
                let order = Send { op: GATHER, flags, count, width: 2 };
                put!(told, 0, state.signal(control, &order, false, -1));
            }
        }
    }
);

in_40!(
    /// `rt_mhc_shard3_tx_dmr_kernel<5>` (include/ds41_mhc_sharded.cuh:425): TP2 (`W = 2`) counterpart of
    /// `project_share` for up to eight rows. Each rank owns 20 of the 40 K-splits (`[0..20)` on rank 0, `[20..40)` on
    /// rank 1) = 5 whole groups of 4 splits with zero cut groups. The last block of each group reduces its 4 splits in
    /// exact `(s0 + s1) + (s2 + s3)` order directly into the ring's send buffer at f32 offset
    /// `begin + (row * 5 + group) * 24 + column`.
    project_share_tp2, 1, 128, 4, 4, true, 20, from (rank as usize * 20),
    requires (parts.len() == 480 * rows, rows <= 8, rank < 2, groups.len() == 15, control.len() == 1, state.len() == 1,
        waves.len() == 1, told.len() == 1),
    (
        streams, weights, rows, mut parts: DisjointSlice<f32, Grid>, groups: &[DeviceAtomicU32], rank: u32,
        control: &[Control], state: &[State], waves: &[Waves], slab: &[Word<u8>], begin: u32, all: u32, count: u64,
        flags: u32, mut told: DisjointSlice<u64, Grid>
    ),
    |thread, tile, lane, eight, sums| {
        let place = thread::blockIdx_y() as usize;
        let group = place / 4;
        let start = group * 4;
        let (control, state, waves) = (&control[0], &state[0], &waves[0]);
        if tile == 0 {
            let (row, column) = (lane / 4, eight * 8 + lane % 4 * 2);
            let parts = Sink::of(&mut parts);
            if row < rows {
                #[unroll]
                for k in 0..2usize {
                    let sum = sums[0][k] + (sums[1][k] + sums[2][k]);
                    parts.cast::<u32>().store((row * 24 + column + k) * 20 + place, sum.to_bits());
                }
            }
            fence::threadfence();
            warp::sync_mask(u32::MAX);
            let last = lane == 0 && last_of(&groups[eight * 5 + group], 4);
            if warp::shuffle(last as u32, 0) != 0 {
                warp::sync_mask(u32::MAX);
                fence::threadfence();
                let next = state.seq.get().wrapping_add(1);
                if wait_for_shared_credit(control, state, next) {
                    warp::sync_mask(u32::MAX);
                    if row < rows {
                        let to = Slab(slab).at(state.send[state.slot_of(next)].get()).cast::<u32>();
                        let to = to.from(begin as usize + (row * 5 + group) * 24 + column);
                        let mut both = [0.0f32; 2];
                        #[unroll]
                        for k in 0..2usize {
                            let from = parts.read().from((row * 24 + column + k) * 20 + start);
                            both[k] = (from.past(0) + from.past(1)) + (from.past(2) + from.past(3));
                        }
                        #[unroll]
                        for k in 0..2usize {
                            to.store(k, both[k].to_bits());
                        }
                    }
                    fence::threadfence_system();
                }
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 && last_of(&waves.projected, all) {
                let order = Send { op: GATHER, flags, count, width: 2 };
                put!(told, 0, state.signal(control, &order, false, -1));
            }
        }
    }
);

#[cuda_module]
pub mod shares {
    use super::*;

    /// `rt_mhc_shard_dmr_rx_sinkhorn_kernel` (include/ds41_mhc_sharded.cuh:317): takes what `project_share` sent on
    /// each of the four ranks in the collective `told`, adds it up in the order of the one kernel that does all forty
    /// parts, and makes the weights and the mixing matrix from it. A warp has two rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        state.len() == 1, told.len() == 1, scales.len() == rows,
    ))]
    pub fn balance_shares(
        state: &[State], slab: &[Word<u8>], told: &[u64], begin: u32, rows: u32, scales: &[f32], factors: &[f32],
        offsets: &[f32], mut before: DisjointSlice<f32>, mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
    ) {
        let _ = launch;
        let state = &state[0];
        if thread::blockIdx_x() != 0 || state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(told[0]);
        let own = state.send[slot].get();
        let of = |rank: u32| Slab(slab).at(state.part(slot, rank, own)).cast::<f32>().read().from(begin as usize);
        let (a, b, c, d) = (of(0), of(1), of(2), of(3));
        let thread = thread::threadIdx_x() as usize;
        let lane = thread as u32 % 32;
        let mut row = thread / 16;
        while row < rows as usize {
            balance!(
                row, lane % 16, lane & 16, scales[row], factors, offsets, before, after, matrix,
                |at| {
                    let three = |from: Span<f32>| {
                        let at = row * 72 + at;
                        (from.past(at), from.past(at + 24), from.past(at + 48))
                    };
                    let (a, b, c, d) = (three(a), three(b), three(c), three(d));
                    0.0 + a.0 + a.1 + (a.2 + b.0) + b.1 + b.2 + c.0 + c.1 + (c.2 + d.0) + d.1 + d.2
                }
            );
            row += 8;
        }
    }

    /// `rt_mhc_shard2_dmr_rx_sinkhorn_kernel` (include/ds41_mhc_sharded.cuh:373): TP2 (`W = 2`) counterpart of
    /// `balance_shares`. Reads 5 whole 4-split sums per rank from collective `told` at f32 offset `begin` via
    /// `state.part_world(..., 2)`, accumulates the 10 groups in exact ascending order (0-ULP bit-identical to
    /// `project_16_in_40_paired`), and runs 20-round Sinkhorn.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        state.len() == 1, told.len() == 1, scales.len() == rows,
    ))]
    pub fn balance_shares_tp2(
        state: &[State], slab: &[Word<u8>], told: &[u64], begin: u32, rows: u32, scales: &[f32], factors: &[f32],
        offsets: &[f32], mut before: DisjointSlice<f32>, mut after: DisjointSlice<f32>, mut matrix: DisjointSlice<f32>,
    ) {
        let _ = launch;
        let state = &state[0];
        if thread::blockIdx_x() != 0 || state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(told[0]);
        let own = state.send[slot].get();
        let of =
            |rank: u32| Slab(slab).at(state.part_world(slot, rank, own, 2)).cast::<f32>().read().from(begin as usize);
        let (a, b) = (of(0), of(1));
        let thread = thread::threadIdx_x() as usize;
        let lane = thread as u32 % 32;
        let mut row = thread / 16;
        while row < rows as usize {
            balance!(
                row, lane % 16, lane & 16, scales[row], factors, offsets, before, after, matrix,
                |at| {
                    let five = |from: Span<f32>| {
                        let base = row * 120 + at;
                        (
                            from.past(base),
                            from.past(base + 24),
                            from.past(base + 48),
                            from.past(base + 72),
                            from.past(base + 96),
                        )
                    };
                    let (a, b) = (five(a), five(b));
                    0.0 + a.0 + a.1 + a.2 + a.3 + a.4 + b.0 + b.1 + b.2 + b.3 + b.4
                }
            );
            row += 8;
        }
    }
}
