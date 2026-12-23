//! The projection of the four streams to 24 mixing numbers by f32 weights, for blocks of 32 rows. Three warps in four
//! multiply 16 rows by eight of the weights' rows each, in one sum over all columns.
//!
//! The paths and lines are those of ds41-fast.

use crate::next::{element, old_streams, output, update, weights_of};
use crate::tools::{
    copy_16, evict_first, evict_last, in_three, load_16, load_floats_cg, mixed, place, store_16, two, whole, words,
};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::put;

/// Words of 16 bytes in a stream of a row.
const STREAM: usize = 640;
/// Rows of a block.
const TILE: usize = 32;

/// Loads 64 columns of the weights in f32 from word `from` on, and splits them into three bf16 terms at `to`, which each
/// have 24 rows of nine words.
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

/// Makes a function that adds the products of `$steps` times 16 columns to a warp's sums, for weights in `$terms` terms.
/// The rows have `$row` numbers of 32 bits in shared memory.
macro_rules! multiply {
    ($(#[doc = $doc:literal])* $name:ident, $steps:literal, $terms:literal, $row:literal) => {
        $(#[doc = $doc])*
        ///
        /// # Safety
        /// `rows` and `by` are in shared memory, with 32 rows, and 24 for each term. All lanes of the warp call it together.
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

/// Mixes eight values of the four streams. Returns the mixed values, and the sums of squares of the streams and of the
/// mixed values.
#[device]
#[inline(always)]
fn mix_tall(streams: [[u32; 4]; 4], premix: [f32; 4]) -> ([u32; 4], f32, f32) {
    let mut mix = [(0.0f32, 0.0f32); 4];
    let mut squares = 0.0f32;
    #[unroll]
    for stream in 0..4usize {
        squares = add_up(squares, streams[stream]);
        #[unroll]
        for k in 0..4usize {
            let (a, b) = two!(streams[stream][k], 0);
            mix[k] = (premix[stream].mul_add(a, mix[k].0), premix[stream].mul_add(b, mix[k].1));
        }
    }
    let mut values = [0u32; 4];
    #[unroll]
    for k in 0..4usize {
        values[k] = convert::cvt_bf16x2_f32(mix[k].0, mix[k].1);
    }
    (values, squares, add_up(0.0, values))
}

/// Copies `each` numbers of each row from row `first` on to shared memory. Rows past the end get zeros.
///
/// # Safety
/// `to` has room for the numbers of 32 rows.
#[inline(always)]
unsafe fn share(to: *mut f32, from: &[f32], first: usize, each: usize, thread: usize) {
    let mut at = thread;
    while at < TILE * each {
        let value = if first * each + at < from.len() { from[first * each + at] } else { 0.0 };
        unsafe { *to.add(at) = value };
        at += 256;
    }
}

/// Puts eight values of each stream of a row at `to` and 288 words apart.
///
/// # Safety
/// The four places are in shared memory and this thread's own.
#[device]
#[inline(always)]
unsafe fn put_tall(to: *mut u128, streams: [[u32; 4]; 4]) {
    #[unroll]
    for stream in 0..4usize {
        unsafe { *to.add(stream * TILE * 9) = whole(streams[stream]) };
    }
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
                    put!($mixes, ($first + place) * 24 + number, $sums[k] * unsafe { $inverse[place] });
                }
            }
        }
    };
}

/// The kernels that also mix the next input. `$start` runs at the start, and `$streams` makes the thread's new values of
/// the four streams of row `$row`, at word `$at` of each.
macro_rules! tall {
    (
        $rows:ident, $weights:ident, $premix:ident, $mixes:ident, $x:ident, $scales:ident, $epsilon:ident,
        $thread:ident, $policy:ident; |$first:ident| { $($start:tt)* } |$row:ident, $at:ident| $streams:block
    ) => {
        static mut ROWS: SharedArray<u128, { 4 * TILE * 9 }, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<u128, 648, 16> = SharedArray::UNINIT;
        static mut PREMIX: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, TILE> = SharedArray::UNINIT;
        let rows = $rows as usize;
        let $thread = thread::threadIdx_x() as usize;
        let ($policy, last) = (evict_first(), evict_last());
        let (to_rows, to_by) = (&raw mut ROWS as *mut u128, &raw mut BY as *mut u128);
        let (own, column) = ($thread / 8, $thread % 8);
        let $first = thread::blockIdx_x() as usize * TILE;
        let $row = $first + own;
        unsafe { share(&raw mut PREMIX as *mut f32, $premix, $first, 4, $thread) };
        $($start)*
        let premix = unsafe { [PREMIX[own * 4], PREMIX[own * 4 + 1], PREMIX[own * 4 + 2], PREMIX[own * 4 + 3]] };

        let mut sums = [0.0f32; 4];
        let mut all_squares = 0.0f64;
        let mut x_squares = 0.0f64;
        let mut part = 0usize;
        while part < 80 {
            let $at = part * 8 + column;
            let to = unsafe { to_rows.add(own * 9 + column) };
            if $row < rows {
                let streams: [[u32; 4]; 4] = $streams;
                let (values, squares, x_square) = mix_tall(streams, premix);
                unsafe { put_tall(to, streams) };
                all_squares += squares as f64;
                x_squares += x_square as f64;
                put!($x, $row * STREAM + $at, whole(values));
            } else {
                unsafe { put_tall(to, [[0; 4]; 4]) };
            }
            thread::sync_threads();
            let mut stream = 0usize;
            while stream < 4 {
                unsafe { split(to_by, $weights, stream * (2 * STREAM) + part * 16, $thread, last) };
                thread::sync_threads();
                if $thread / 32 % 4 < 3 {
                    sums = unsafe { multiply_64(sums, to_rows.add(stream * TILE * 9), to_by, $thread) };
                }
                thread::sync_threads();
                stream += 1;
            }
            part += 1;
        }

        all_squares += warp::shuffle_xor_f64(all_squares, 4);
        x_squares += warp::shuffle_xor_f64(x_squares, 4);
        all_squares += warp::shuffle_xor_f64(all_squares, 2);
        x_squares += warp::shuffle_xor_f64(x_squares, 2);
        all_squares += warp::shuffle_xor_f64(all_squares, 1);
        x_squares += warp::shuffle_xor_f64(x_squares, 1);
        if column == 0 {
            unsafe { INVERSE[own] = inverse!(all_squares, 20480.0, $epsilon) };
            if $row < rows {
                put!($scales, $row, inverse!(x_squares, 5120.0, $epsilon));
            }
        }
        thread::sync_threads();
        keep_mixes!($mixes, sums, INVERSE, $first, rows, $thread);
    };
}

#[cuda_module]
mod mixing {
    use super::*;

    /// `rt_mhc_project_and_pre_mix_fused_f32_kernel` (src/runtime/05_embed_mhc.cuh:1147): from the four streams of a row
    /// its 24 mixing numbers, and the layer's input `x`, mixed by `premix`, with one over its root mean square in
    /// `scales`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * rows, premix.len() == 4 * rows, weights.len() == 122880, mixes.len() == 24 * rows,
        x.len() == 640 * rows, scales.len() == rows,
    ))]
    pub fn project_and_mix(
        streams: &[u128], premix: &[f32], weights: &[u128], mut mixes: DisjointSlice<f32>, mut x: DisjointSlice<u128>,
        mut scales: DisjointSlice<f32>, rows: u32, epsilon: f32,
    ) {
        let _ = launch;
        tall!(
            rows, weights, premix, mixes, x, scales, epsilon, thread, policy;
            |_first| { thread::sync_threads(); }
            |row, at| { old_streams!(streams, row, at, policy, element) }
        );
    }
}

/// `rt_mhc_post_update_next_fused_f32_kernel`.
macro_rules! update_and_mix {
    ($(#[doc = $doc:literal])* $name:ident, $narrow:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                before.len() == 2560 * rows, post.len() == 4 * rows, matrix.len() == 16 * rows,
                premix.len() == 4 * rows, weights.len() == 122880, after.len() == 2560 * rows,
                mixes.len() == 24 * rows, x.len() == 640 * rows, scales.len() == rows,
            ))]
            pub fn $name(
                before: &[u128], sub: &[u128], post: &[f32], matrix: &[f32], premix: &[f32], weights: &[u128],
                mut after: DisjointSlice<u128>, mut mixes: DisjointSlice<f32>, mut x: DisjointSlice<u128>,
                mut scales: DisjointSlice<f32>, rows: u32, epsilon: f32,
            ) {
                static mut MIX: SharedArray<f32, { TILE * 16 }> = SharedArray::UNINIT;
                static mut POST: SharedArray<f32, { TILE * 4 }> = SharedArray::UNINIT;
                let _ = launch;
                tall!(
                    rows, weights, premix, mixes, x, scales, epsilon, thread, policy;
                    |first| {
                        let (to_mix, to_post) = (&raw mut MIX as *mut f32, &raw mut POST as *mut f32);
                        unsafe {
                            share(to_mix, matrix, first, 16, thread);
                            share(to_post, post, first, 4, thread);
                        }
                        thread::sync_threads();
                        let by = unsafe { weights_of(to_mix, to_post, thread / 8) };
                    }
                    |row, at| {
                        let old = old_streams!(before, row, at, policy, element);
                        let sub = output!($narrow, sub, row, at, policy);
                        let new = [update(by[0], old, sub), update(by[1], old, sub), update(by[2], old, sub),
                            update(by[3], old, sub)];
                        let to = row * (4 * STREAM) + at;
                        store_16(place!(after, to), new[0], policy);
                        store_16(place!(after, to + STREAM), new[1], policy);
                        store_16(place!(after, to + 2 * STREAM), new[2], policy);
                        store_16(place!(after, to + 3 * STREAM), new[3], policy);
                        new
                    }
                );
            }
        }
    };
}

update_and_mix!(
    /// `rt_mhc_post_update_next_fused_f32_kernel<false>` (src/runtime/05_embed_mhc.cuh:906): the four new streams of each
    /// row from the old ones and the layer's output in f32, and then what `project_and_mix` makes from them for the next
    /// half of a layer.
    update_wide_and_mix, false
);
update_and_mix!(
    /// `rt_mhc_post_update_next_fused_f32_kernel<true>`: the layer's output is in bf16.
    update_and_mix, true
);

/// The kernels that only project. Each of `$parts` parts has `$words` words of a row, and `$load` starts to load part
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
mod projections {
    use super::*;

    /// `rt_mhc_project_fused_large_f32_kernel` (src/runtime/05_embed_mhc.cuh:1334): from the four streams of a row its 24
    /// mixing numbers, over the row's root mean square. The weights are f32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * rows, weights.len() == 122880, mixes.len() == 24 * rows,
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
    ))]
    pub fn project_many(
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
