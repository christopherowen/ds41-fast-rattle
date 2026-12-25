//! The projection of the four streams to 24 mixing numbers by f32 weights, for blocks of 32 rows. Three warps in four
//! multiply 16 rows by eight of the weights' rows each, in one sum over all columns.
//!
//! The paths and lines are those of ds41-fast.

use crate::tools::{copy_16, evict_first, evict_last, in_three, load_16, two, words};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, device, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::put;

/// Words of 16 bytes in a stream of a row.
const STREAM: usize = 640;
/// Rows of a block.
const TILE: usize = 32;

/// Loads 64 columns of the weights in f32 from word `from` on, and splits them into three bf16 terms at `to`, which
/// each have 24 rows of nine words.
///
/// # Safety
/// `to` is in shared memory and has room for 648 words, which nobody else touches.
#[device]
#[inline(always)]
unsafe fn split(to: *mut u128, weights: &[u128], from: usize, thread: usize, policy: u64) {
    let mut at = thread;
    while at < 384 {
        let (number, four) = (at / 16, at % 16);
        let by = load_16(&weights[number * (8 * STREAM) + from + four], policy);
        let one = in_three(f32::from_bits(by[0]), f32::from_bits(by[1]));
        let two = in_three(f32::from_bits(by[2]), f32::from_bits(by[3]));
        #[unroll]
        for term in 0..3usize {
            let pair = one[term] as u64 | (two[term] as u64) << 32;
            unsafe { *(to.add((term * 24 + number) * 9) as *mut u64).add(four) = pair };
        }
        at += 256;
    }
}

/// Makes a function that adds the products of `$steps` times 16 columns to a warp's sums, for weights in `$terms`
/// terms. The rows have `$row` numbers of 32 bits in shared memory.
macro_rules! multiply {
    ($(#[doc = $doc:literal])* $name:ident, $steps:literal, $terms:literal, $row:literal) => {
        $(#[doc = $doc])*
        ///
        /// # Safety `rows` and `by` are in shared memory, with 32 rows, and 24 for each term. All lanes of the warp
        /// call it together.
        #[device]
        #[inline(always)]
        unsafe fn $name(mut sums: [f32; 4], rows: *const u128, by: *const u128, thread: usize) -> [f32; 4] {
            let (group, eight, lane) = (thread / 128, thread / 32 % 4, thread % 32);
            let (rows, by) = (rows as *const u32, by as *const u32);
            #[unroll]
            for step in 0..$steps {
                unsafe {
                    let x = rows.add((group * 16 + lane / 4) * $row + step * 8 + lane % 4);
                    let x = [*x, *x.add(8 * $row), *x.add(4), *x.add(8 * $row + 4)];
                    #[unroll]
                    for term in 0..$terms {
                        let y = by.add((term * 24 + eight * 8 + lane / 4) * $row + step * 8 + lane % 4);
                        sums = mma_m16n8k16_f32_bf16(sums, x, [*y, *y.add(4)]);
                    }
                }
            }
            sums
        }
    };
}

multiply!(
    /// Adds the products of 64 columns with weights in three terms.
    multiply_64, 4usize, 3usize, 36
);
multiply!(
    /// Adds the products of 32 columns with weights of bf16.
    multiply_32, 2usize, 1usize, 20
);

/// Adds the squares of eight values.
#[device]
#[inline(always)]
fn add_up(mut sum: f32, pairs: [u32; 4]) -> f32 {
    #[unroll]
    for k in 0..4usize {
        let (x, y) = two!(pairs[k], 0);
        sum = x.mul_add(x, y.mul_add(y, sum));
    }
    sum
}

/// One over the root mean square of `$count` values with this sum of squares.
macro_rules! inverse {
    ($squares:expr, $count:literal, $epsilon:ident) => {
        (1.0 / ($squares / $count + $epsilon as f64).sqrt()) as f32
    };
}

/// Stores a warp's sums over the rows' root mean squares.
macro_rules! keep_mixes {
    ($mixes:ident, $sums:ident, $inverse:ident, $first:ident, $rows:ident, $thread:ident) => {
        let (group, eight, lane) = ($thread / 128, $thread / 32 % 4, $thread % 32);
        if eight < 3 {
            for k in 0..4usize {
                let place = group * 16 + lane / 4 + k / 2 * 8;
                if $first + place < $rows {
                    let number = eight * 8 + lane % 4 * 2 + k % 2;
                    put!($mixes, ($first + place) * 24 + number, $sums[k] * $inverse[place]);
                }
            }
        }
    };
}

/// The body of a kernel. Each of `$parts` parts has `$words` words of a row, and `$load` starts to load part
/// `$part` to one of two buffers.
macro_rules! project_many {
    (
        $rows:ident, $mixes:ident, $epsilon:ident, $thread:ident, $first:ident; $parts:literal, $words:literal,
        $by:literal, $multiply:ident, |$part:ident, $to_rows:ident, $to_by:ident| $load:block
    ) => {
        static mut ROWS: SharedArray<u128, { 2 * TILE * ($words + 1) }, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<u128, { 2 * $by }, 16> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, TILE> = SharedArray::UNINIT;
        let rows = $rows as usize;
        let $thread = thread::threadIdx_x() as usize;
        let (group, eight, lane) = ($thread / 128, $thread / 32 % 4, $thread % 32);
        let $first = thread::blockIdx_x() as usize * TILE;
        let (rows_at, by_at) = (&raw mut ROWS as *mut u128, &raw mut BY as *mut u128);
        let mut sums = [0.0f32; 4];
        let mut squares = 0.0f64;
        {
            let ($part, $to_rows, $to_by) = (0usize, rows_at, by_at);
            $load
        }
        unsafe { cp_async_wait_all() };
        thread::sync_threads();
        let mut now = 0usize;
        while now < $parts {
            let (ours, by) = unsafe { (rows_at.add(now % 2 * TILE * ($words + 1)), by_at.add(now % 2 * $by)) };
            if now + 1 < $parts {
                let $part = now + 1;
                let ($to_rows, $to_by) =
                    unsafe { (rows_at.add($part % 2 * TILE * ($words + 1)), by_at.add($part % 2 * $by)) };
                $load
            }
            if eight < 3 {
                sums = unsafe { $multiply(sums, ours, by, $thread) };
            } else {
                let from = (group * 16 + lane / 2) * ($words + 1) + lane % 2 * ($words / 2);
                let mut some = 0.0f32;
                let mut k = 0usize;
                while k < $words / 2 {
                    some = add_up(some, words(unsafe { *ours.add(from + k) }));
                    k += 1;
                }
                squares += some as f64;
            }
            if now + 1 < $parts {
                unsafe { cp_async_wait_all() };
                thread::sync_threads();
            }
            now += 1;
        }
        if eight == 3 {
            squares += warp::shuffle_xor_f64(squares, 1);
            if lane % 2 == 0 {
                unsafe { INVERSE[group * 16 + lane / 2] = inverse!(squares, 20480.0, $epsilon) };
            }
        }
        thread::sync_threads();
        keep_mixes!($mixes, sums, INVERSE, $first, rows, $thread);
    };
}

#[cuda_module]
pub mod projections {
    use super::*;

    /// `rt_mhc_project_fused_large_f32_kernel` (src/runtime/05_embed_mhc.cuh:1334): from the four streams of a row its
    /// 24 mixing numbers, over the row's root mean square. The weights are f32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * rows, weights.len() == 122880, mixes.len() == 24 * rows,
        rows <= 32 * grid.x,
    ))]
    pub fn project_many_wide(
        streams: &[u128], weights: &[u128], mut mixes: DisjointSlice<f32>, rows: u32, epsilon: f32,
    ) {
        let _ = launch;
        let (policy, last) = (evict_first(), evict_last());
        project_many!(
            rows, mixes, epsilon, thread, first; 320, 8, 648, multiply_64, |part, to_rows, to_by| {
                let (own, column) = (thread / 8, thread % 8);
                let to = unsafe { to_rows.add(own * 9 + column) };
                if first + own < rows as usize {
                    unsafe { copy_16(to, &streams[(first + own) * 2560 + part * 8 + column], policy) };
                } else {
                    unsafe { *to = 0 };
                }
                unsafe { cp_async_commit_group() };
                unsafe { split(to_by, weights, part * 16, thread, last) };
            }
        );
    }

    /// `rt_mhc_project_fused_large_kernel` (src/runtime/05_embed_mhc.cuh:1495): the same with weights of bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * rows, weights.len() == 61440, mixes.len() == 24 * rows,
        rows <= 32 * grid.x,
    ))]
    pub fn project_many_rows(
        streams: &[u128], weights: &[u128], mut mixes: DisjointSlice<f32>, rows: u32, epsilon: f32,
    ) {
        let _ = launch;
        project_many!(
            rows, mixes, epsilon, thread, first; 640, 4, 120, multiply_32, |part, to_rows, to_by| {
                let (own, column) = (thread / 4, thread % 4);
                if own < TILE {
                    let to = unsafe { to_rows.add(own * 5 + column) };
                    if first + own < rows as usize {
                        let from = &streams[(first + own) * 2560 + part * 4 + column];
                        unsafe { cp_async_cg_16(to as *mut u32, from as *const u128 as *const u32) };
                    } else {
                        unsafe { *to = 0 };
                    }
                } else if own < TILE + 24 {
                    let to = unsafe { to_by.add((own - TILE) * 5 + column) };
                    let from = &weights[(own - TILE) * 2560 + part * 4 + column];
                    unsafe { cp_async_cg_16(to as *mut u32, from as *const u128 as *const u32) };
                }
                unsafe { cp_async_commit_group() };
            }
        );
    }
}
