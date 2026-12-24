//! From the end of one half of a layer to the start of the next, for blocks of 16 rows or 32: the streams' update,
//! their projection to the next mixing numbers, and the next input, mixed, normalized and quantized.
//!
//! The paths and lines are those of ds41-fast.

use crate::tools::{
    copy_16, evict_first, evict_last, four_codes, in_three, inverse_pair, largest, load_16, load_floats_cg,
    mixed, place, scale_for, store_1, store_8, store_16, two, whole, words,
};
use ds41_common::{Grid, put};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all};
use cuda_device::bf16x2::{abs_bf16x2, max_bf16x2};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, thread, warp,
};

/// Words of 16 bytes in a stream of a row.
const STREAM: usize = 640;

/// Starts to load 64 columns of each stream's weights as three bf16 terms, or with `floats` loads them in f32 and
/// splits them. The words are at `to`, ordered by stream, term and one of 24 numbers, and turned by the number. All
/// `threads` of the block take part, 128 or 256.
///
/// # Safety
/// `to` has room for 2304 words. Nobody touches them until the copies have arrived.
#[device]
#[inline(always)]
unsafe fn load_weights(
    floats: bool, to: *mut u128, weights: &[u128], part: usize, thread: usize, threads: usize, policy: u64,
) {
    if floats {
        #[unroll]
        for step in 0..12usize {
            if step * threads < 1536 {
                let at = step * threads + thread;
                let (number, stream, four) = (at / 64, at / 16 % 4, at % 16);
                let by = load_floats_cg(&weights[(number * 4 + stream) * (2 * STREAM) + part * 16 + four], policy);
                let (one, two) = (in_three(by[0], by[1]), in_three(by[2], by[3]));
                let word = (stream * 72 + number) * 8 + (four / 2 ^ number % 8);
                #[unroll]
                for term in 0..3usize {
                    let pair = one[term] as u64 | (two[term] as u64) << 32;
                    unsafe { *(to.add(term * 192 + word) as *mut u64).add(four % 2) = pair };
                }
            }
        }
    } else {
        #[unroll]
        for step in 0..18usize {
            if step * threads < 2304 {
                let at = step * threads + thread;
                unsafe { copy_16(to.add(at), &weights[part * 2304 + at], policy) };
            }
        }
        unsafe { cp_async_commit_group() };
    }
}

/// Adds the products of 64 columns of each stream to a warp's sums, one for each term of the weights. The warp has the
/// sixteen rows from `first` on, of `tile` rows, and eight of the 24 numbers.
///
/// # Safety
/// `rows` and `by` are in shared memory, with `32 * tile` and 2304 words. All lanes of the warp call it together.
#[device]
#[inline(always)]
unsafe fn multiply(
    mut sums: [[f32; 4]; 3], rows: *const u128, by: *const u128, tile: usize, first: usize, eight: usize, lane: usize,
) -> [[f32; 4]; 3] {
    #[unroll]
    for stream in 0..4usize {
        #[unroll]
        for half in 0..2usize {
            unsafe {
                let x = rows.add((stream * tile + first + lane % 16) * 8) as *const u32;
                let x_low = ldmatrix_x4(x.add(((half * 4 + lane / 16) ^ lane % 8) * 4));
                let x_high = ldmatrix_x4(x.add(((half * 4 + 2 + lane / 16) ^ lane % 8) * 4));
                #[unroll]
                for term in 0..3usize {
                    let y = by.add(((stream * 3 + term) * 24 + eight * 8 + lane % 8) * 8) as *const u32;
                    let y = ldmatrix_x4(y.add(((half * 4 + lane / 8) ^ lane % 8) * 4));
                    sums[term] = mma_m16n8k16_f32_bf16(sums[term], x_low, [y[0], y[1]]);
                    sums[term] = mma_m16n8k16_f32_bf16(sums[term], x_high, [y[2], y[3]]);
                }
            }
        }
    }
    sums
}

/// Forty sums of 128 columns each, added up as the projection in 40 parts adds them: in fours, as pairs of pairs.
#[derive(Clone, Copy)]
struct Tree {
    one: [f32; 4],
    pair: [f32; 4],
    all: [f32; 4],
}

/// Puts sum `at` into the tree.
#[device]
#[inline(always)]
fn climb(mut tree: Tree, at: usize, sums: [[f32; 4]; 3]) -> Tree {
    #[unroll]
    for k in 0..4usize {
        let sum = sums[0][k] + (sums[1][k] + sums[2][k]);
        if at % 2 == 0 {
            tree.one[k] = sum;
        } else if at % 4 == 1 {
            tree.pair[k] = tree.one[k] + sum;
        } else {
            tree.all[k] += tree.pair[k] + (tree.one[k] + sum);
        }
    }
    tree
}

/// Eight new values of a stream: those of the four old ones by four weights, and the layer's output by a fifth. It is
/// `dev_mhc_mix_pair` (include/ds41_prefill_mhc_opt.cuh:22).
#[device]
#[inline(always)]
pub fn update(by: [f32; 5], streams: [[u32; 4]; 4], sub: [u32; 4]) -> [u32; 4] {
    let mut out = [0u32; 4];
    #[unroll]
    for k in 0..4usize {
        let (a, b, c) = (two!(streams[0][k], 0), two!(streams[1][k], 0), two!(streams[2][k], 0));
        let (d, e) = (two!(streams[3][k], 0), two!(sub[k], 0));
        let four = (by[0], by[1], by[2], by[3]);
        let x = by[4].mul_add(e.0, mixed!(four, a.0, b.0, c.0, d.0));
        out[k] = convert::cvt_bf16x2_f32(x, by[4].mul_add(e.1, mixed!(four, a.1, b.1, c.1, d.1)));
    }
    out
}

/// The sum of some squares: `high` and `low` together are exact, and `far` has those that f32 may not hold.
#[derive(Clone, Copy)]
struct Squares {
    high: f32,
    low: f32,
    far: f64,
}

const NONE: Squares = Squares { high: 0.0, low: 0.0, far: 0.0 };

/// Whether a value of the pair is so small or large that its square may not be exact in f32.
#[inline(always)]
fn far(pair: u32) -> bool {
    let (a, b) = (pair & 0x7FFF, pair >> 16 & 0x7FFF);
    (a != 0) & (a.wrapping_sub(0x2080) >= 0x3F00) | (b != 0) & (b.wrapping_sub(0x2080) >= 0x3F00)
}

/// Adds a number to `high`, and to `low` what that rounded off: `dev_twosum_f32` (include/ds41_prefill_mhc_opt.cuh:11).
#[inline(always)]
fn add_exactly(it: Squares, x: f32) -> Squares {
    let sum = it.high + x;
    let part = sum - it.high;
    Squares { high: sum, low: it.low + ((it.high - (sum - part)) + (x - part)), far: it.far }
}

/// Adds eight squares. With `exact` they go to f32 unless one is `far`, and otherwise to f64.
#[device]
#[inline(always)]
fn add_squares(exact: bool, mut to: Squares, pairs: [u32; 4]) -> Squares {
    if exact && !(far(pairs[0]) | far(pairs[1]) | far(pairs[2]) | far(pairs[3])) {
        #[unroll]
        for k in 0..4usize {
            let (x, y) = two!(pairs[k], 0);
            to = add_exactly(to, x * x);
            to = add_exactly(to, y * y);
        }
    } else {
        #[unroll]
        for k in 0..4usize {
            let (x, y) = two!(pairs[k], 0);
            to.far += x as f64 * x as f64 + y as f64 * y as f64;
        }
    }
    to
}

/// The sum in f64.
#[inline(always)]
fn squared(it: Squares) -> f64 {
    (it.high as f64 + it.low as f64) + it.far
}

/// Puts eight values of each stream of a row at `to`, `8 * tile` words apart.
///
/// # Safety
/// The four places are in shared memory and this thread's own.
#[device]
#[inline(always)]
unsafe fn put_rows(to: *mut u128, tile: usize, streams: [[u32; 4]; 4]) {
    #[unroll]
    for stream in 0..4usize {
        unsafe { *to.add(stream * tile * 8) = whole(streams[stream]) };
    }
}

/// Mixes eight values of the four streams. Returns the mixed values, and the sums of squares of the streams and of the
/// mixed values.
#[device]
#[inline(always)]
pub fn mix(exact: bool, streams: [[u32; 4]; 4], premix: [f32; 4]) -> ([u32; 4], f64, f64) {
    let mut mix = [(0.0f32, 0.0f32); 4];
    let mut squares = NONE;
    #[unroll]
    for stream in 0..4usize {
        squares = add_squares(exact, squares, streams[stream]);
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
    (values, squared(squares), squared(add_squares(exact, NONE, values)))
}

/// Copies `each` numbers of each of `tile` rows from row `first` on to shared memory. Rows past the end get zeros. A
/// row has eight threads.
///
/// # Safety
/// `to` has room for the numbers of `tile` rows.
#[inline(always)]
unsafe fn share(to: *mut f32, from: &[f32], tile: usize, first: usize, each: usize, thread: usize) {
    let mut at = thread;
    while at < tile * each {
        let value = if first * each + at < from.len() { from[first * each + at] } else { 0.0 };
        unsafe { *to.add(at) = value };
        at += tile * 8;
    }
}

/// For each new stream, the weights of the four old ones and of the layer's output.
///
/// # Safety
/// `mix` and `post` are what `share` filled.
#[device]
#[inline(always)]
pub unsafe fn weights_of(mix: *const f32, post: *const f32, row: usize) -> [[f32; 5]; 4] {
    let mut by = [[0.0f32; 5]; 4];
    #[unroll]
    for to in 0..4usize {
        #[unroll]
        for from in 0..4usize {
            by[to][from] = unsafe { *mix.add(row * 16 + from * 4 + to) };
        }
        by[to][4] = unsafe { *post.add(row * 4 + to) };
    }
    by
}

/// Eight values by the norm's weights and the row's scale.
#[device]
#[inline(always)]
pub fn normed(values: [u32; 4], norm: [u32; 4], by: f32) -> [u32; 4] {
    let mut out = [0u32; 4];
    #[unroll]
    for k in 0..4usize {
        let ((x, y), (a, b)) = (two!(values[k], 0), two!(norm[k], 0));
        out[k] = convert::cvt_bf16x2_f32(a * (x * by), b * (y * by));
    }
    out
}

/// The largest magnitude of eight values.
#[inline(always)]
pub fn most_of(values: [u32; 4]) -> f32 {
    let first = max_bf16x2(max_bf16x2(0, abs_bf16x2(values[0])), abs_bf16x2(values[1]));
    let (x, y) = two!(max_bf16x2(max_bf16x2(first, abs_bf16x2(values[2])), abs_bf16x2(values[3])), 0);
    x.max(y)
}

/// The kernels of this file, for blocks of `$tile` rows with eight threads each. `$first` is the first row of the tile,
/// `$row` is the row of a thread, which has eight values at word `$at` of each stream. `$start` runs at the start of a
/// tile, `$streams` makes the thread's new values of the four streams, and `$keep` stores the codes and the scale.
macro_rules! next {
    (
        $tile:expr, $floats:expr, $exact:expr, $rows:ident, $weights:ident, $premix:ident, $norm:ident, $mixes:ident,
        $x:ident, $keep_norm:ident, $epsilon:ident, $thread:ident, $policy:ident;
        |$first:ident| { $($start:tt)* } |$row:ident, $at:ident| $streams:block
        |$codes:ident, $scale:ident| $keep:block
    ) => {
        static mut ROWS: SharedArray<u128, { 4 * $tile * 8 }, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<u128, 2304, 16> = SharedArray::UNINIT;
        static mut PREMIX: SharedArray<f32, { $tile * 4 }> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, { $tile * 2 }> = SharedArray::UNINIT;
        let rows = $rows as usize;
        let $thread = thread::threadIdx_x() as usize;
        let lane = $thread % 32;
        // Three warps multiply each sixteen rows.
        let (above, eight) = if $tile == 16 { (0, $thread / 32) } else { ($thread / 96 * 16, $thread / 32 % 3) };
        let multiplies = $thread < $tile * 6;
        let ($policy, last) = (evict_first(), evict_last());
        let (to_rows, to_by) = (&raw mut ROWS as *mut u128, &raw mut BY as *mut u128);
        let own = $thread / 8;
        let column = $thread % 8;
        // A grid with fewer blocks than tiles goes over them in turns. If nobody needs the normalized rows, a block
        // then keeps its mixed rows in one place.
        let blocks = thread::gridDim_x() as usize;
        let reuse = $exact && $keep_norm == 0 && blocks * $tile <= rows;
        let mut tile = thread::blockIdx_x() as usize;
        while tile * $tile < rows {
            let $first = tile * $tile;
            let $row = $first + own;
            let there = $row < rows;
            let x_row = if reuse { thread::blockIdx_x() as usize * $tile + own } else { $row };
            unsafe { share(&raw mut PREMIX as *mut f32, $premix, $tile, $first, 4, $thread) };
            $($start)*
            let premix = unsafe {
                [PREMIX[own * 4], PREMIX[own * 4 + 1], PREMIX[own * 4 + 2], PREMIX[own * 4 + 3]]
            };

            let mut sums = [[0.0f32; 4]; 3];
            let mut tree = Tree { one: [0.0; 4], pair: [0.0; 4], all: [0.0; 4] };
            let mut all_squares = 0.0f64;
            let mut x_squares = 0.0f64;
            let mut part = 0usize;
            while part < 80 {
                unsafe { load_weights($floats, to_by, $weights, part, $thread, $tile * 8, last) };
                let $at = part * 8 + column;
                let to = unsafe { to_rows.add(own * 8 + (column ^ own % 8)) };
                if there {
                    let streams: [[u32; 4]; 4] = $streams;
                    let (values, squares, x_square) = mix($exact, streams, premix);
                    unsafe { put_rows(to, $tile, streams) };
                    all_squares += squares;
                    x_squares += x_square;
                    store_16(place!($x, x_row * STREAM + $at), values, last);
                } else {
                    unsafe { put_rows(to, $tile, [[0; 4]; 4]) };
                }
                if !$floats {
                    unsafe { cp_async_wait_all() };
                }
                thread::sync_threads();
                if multiplies {
                    sums = unsafe { multiply(sums, to_rows, to_by, $tile, above, eight, lane) };
                    if part % 2 == 1 {
                        tree = climb(tree, part / 2, sums);
                        sums = [[0.0; 4]; 3];
                    }
                }
                thread::sync_threads();
                part += 1;
            }

            all_squares += warp::shuffle_xor_f64(all_squares, 4);
            all_squares += warp::shuffle_xor_f64(all_squares, 2);
            all_squares += warp::shuffle_xor_f64(all_squares, 1);
            x_squares += warp::shuffle_xor_f64(x_squares, 4);
            x_squares += warp::shuffle_xor_f64(x_squares, 2);
            x_squares += warp::shuffle_xor_f64(x_squares, 1);
            if column == 0 {
                let epsilon = $epsilon as f64;
                unsafe {
                    INVERSE[own] = (1.0 / (all_squares / 20480.0 + epsilon).sqrt()) as f32;
                    INVERSE[$tile + own] = (1.0 / (x_squares / 5120.0 + epsilon).sqrt()) as f32;
                }
            }
            thread::sync_threads();

            if multiplies {
                for k in 0..4usize {
                    let place = above + lane / 4 + k / 2 * 8;
                    if $first + place < rows {
                        let number = eight * 8 + lane % 4 * 2 + k % 2;
                        put!($mixes, ($first + place) * 24 + number, tree.all[k] * INVERSE[place]);
                    }
                }
            }
            let by = unsafe { INVERSE[$tile + own] };
            let mut part = 0usize;
            while part < 80 {
                let $at = part * 8 + column;
                let mut values = [0u32; 4];
                let mut most = 0.0f32;
                if there {
                    let from = place!($x, x_row * STREAM + $at);
                    values = normed(load_16(from, if reuse { last } else { $policy }), words($norm[$at]), by);
                    most = most_of(values);
                    if $keep_norm != 0 {
                        let policy = if $tile == 16 { $policy } else { last };
                        store_16(place!($x, $row * STREAM + $at), values, policy);
                    }
                }
                let most = largest!(most, 1 2);
                if there {
                    let $scale = scale_for(most);
                    let by = inverse_pair($scale);
                    let $codes = [four_codes(values[0], values[1], by), four_codes(values[2], values[3], by)];
                    $keep
                }
                part += 1;
            }
            thread::sync_threads();
            tile += blocks;
        }
    };
}

/// The layer's output at word `$at` of a row: in bf16, or in f32 that it rounds.
macro_rules! output {
    ($narrow:expr, $sub:ident, $row:ident, $at:ident, $policy:ident) => {
        if $narrow {
            load_16(&$sub[$row * STREAM + $at], $policy)
        } else {
            let a = load_floats_cg(&$sub[($row * STREAM + $at) * 2], $policy);
            let b = load_floats_cg(&$sub[($row * STREAM + $at) * 2 + 1], $policy);
            [
                convert::cvt_bf16x2_f32(a[0], a[1]), convert::cvt_bf16x2_f32(a[2], a[3]),
                convert::cvt_bf16x2_f32(b[0], b[1]), convert::cvt_bf16x2_f32(b[2], b[3]),
            ]
        }
    };
}
pub(crate) use output;

/// The four old streams at word `$at` of a row.
macro_rules! old_streams {
    ($streams:ident, $row:ident, $at:ident, $policy:ident, $get:ident) => {{
        let from = $row * (4 * STREAM) + $at;
        let (a, b) = (load_16($get!($streams, from), $policy), load_16($get!($streams, from + STREAM), $policy));
        let c = load_16($get!($streams, from + 2 * STREAM), $policy);
        [a, b, c, load_16($get!($streams, from + 3 * STREAM), $policy)]
    }};
}
pub(crate) use old_streams;

/// An element of a slice.
macro_rules! element {
    ($of:ident, $at:expr) => {
        &$of[$at]
    };
}
pub(crate) use element;

/// Stores a thread's codes, and the scale of its 32 if it has the first of them.
macro_rules! keep_codes {
    ($codes:ident, $scales:ident, $row:ident, $at:ident, $it:ident, $scale:ident, $policy:ident) => {
        store_8(place!($codes, $row * STREAM + $at), $it, $policy);
        if $at % 4 == 0 {
            store_1(place!($scales, $row * 160 + $at / 4), $scale as u8, $policy);
        }
    };
}
pub(crate) use keep_codes;

/// `rt_mhc_project_and_pre_mix_fused_hilo_kernel`.
macro_rules! project_and_norm {
    ($(#[doc = $doc:literal])* $name:ident, $floats:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                streams.len() == 2560 * rows, premix.len() == 4 * rows, norm.len() == 640, mixes.len() == 24 * rows,
                x.len() == 640 * rows, codes.len() == 640 * rows, scales.len() == 160 * rows,
            ))]
            pub fn $name(
                streams: &[u128], premix: &[f32], weights: &[u128], norm: &[u128], mut mixes: DisjointSlice<f32>,
                mut x: DisjointSlice<u128>, mut codes: DisjointSlice<u64>, mut scales: DisjointSlice<u8>, rows: u32,
                epsilon: f32, keep_norm: u32,
            ) {
                let _ = launch;
                next!(
                    16, $floats, false, rows, weights, premix, norm, mixes, x, keep_norm, epsilon, thread, policy;
                    |_first| { thread::sync_threads(); }
                    |row, at| { old_streams!(streams, row, at, policy, element) }
                    |it, scale| { keep_codes!(codes, scales, row, at, it, scale, policy); }
                );
            }
        }
    };
}

project_and_norm!(
    /// `rt_mhc_project_and_pre_mix_fused_hilo_kernel<false>` (src/runtime/05_embed_mhc.cuh:650): from the four streams
    /// of a row its 24 mixing numbers, by weights that `split_mix_weights` split; and the layer's input, mixed by
    /// `premix` and normalized, as e4m3 codes with a scale for each 32. `x` keeps the mixed rows, or the normalized
    /// ones if `keep_norm` isn't 0.
    project_and_norm_split, false
);
project_and_norm!(
    /// `rt_mhc_project_and_pre_mix_fused_hilo_kernel<true>`: the same with weights of f32, which it splits itself.
    project_and_norm, true
);

/// `rt_mhc_post_update_next_fused_hilo_kernel`, and with `$exact` `rt_mhc_post_update_next_fused_p13e_kernel`, or
/// `rt_mhc_post_update_next_fused_mhc64_kernel` if a tile has 32 rows.
macro_rules! update_and_norm {
    ($(#[doc = $doc:literal])* $name:ident, $tile:literal, $threads:literal, $blocks:literal, $exact:literal,
        $narrow:literal, $floats:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                before.len() == 2560 * rows, post.len() == 4 * rows, mix.len() == 16 * rows, premix.len() == 4 * rows,
                norm.len() == 640, mixes.len() == 24 * rows, x.len() == 640 * rows,
            ))]
            pub fn $name(
                before: &[u128], sub: &[u128], post: &[f32], mix: &[f32], premix: &[f32], weights: &[u128],
                norm: &[u128], mut after: DisjointSlice<u128>, mut mixes: DisjointSlice<f32>,
                mut x: DisjointSlice<u128>, mut codes: DisjointSlice<u64>, mut scales: DisjointSlice<u8>,
                mut packed: DisjointSlice<u64>, rows: u32, epsilon: f32, keep_norm: u32,
            ) {
                static mut MIX: SharedArray<f32, { $tile * 16 }> = SharedArray::UNINIT;
                static mut POST: SharedArray<f32, { $tile * 4 }> = SharedArray::UNINIT;
                let _ = launch;
                next!(
                    $tile, $floats, $exact, rows, weights, premix, norm, mixes, x, keep_norm, epsilon, thread, policy;
                    |first| {
                        let (to_mix, to_post) = (&raw mut MIX as *mut f32, &raw mut POST as *mut f32);
                        unsafe {
                            share(to_mix, mix, $tile, first, 16, thread);
                            share(to_post, post, $tile, first, 4, thread);
                        }
                        thread::sync_threads();
                        let by = unsafe { weights_of(to_mix, to_post, thread / 8) };
                    }
                    |row, at| {
                        let old = old_streams!(before, row, at, policy, element);
                        let sub = output!($narrow, sub, row, at, policy);
                        let new = [update(by[0], old, sub), update(by[1], old, sub), update(by[2], old, sub),
                            update(by[3], old, sub)];
                        if after.len() > 0 {
                            let to = row * (4 * STREAM) + at;
                            store_16(place!(after, to), new[0], policy);
                            store_16(place!(after, to + STREAM), new[1], policy);
                            store_16(place!(after, to + 2 * STREAM), new[2], policy);
                            store_16(place!(after, to + 3 * STREAM), new[3], policy);
                        }
                        new
                    }
                    |it, scale| {
                        if codes.len() > 0 {
                            keep_codes!(codes, scales, row, at, it, scale, policy);
                        }
                        // The packed rows are the ones that the ranks exchange: codes, scales, and 48 bytes for the
                        // router.
                        if $exact && $tile == 16 && packed.len() > 0 {
                            store_8(place!(packed, row * 666 + at), it, policy);
                            if at % 4 == 0 {
                                let word = place!(packed, row * 666 + 640 + at / 32) as *mut u64 as *mut u8;
                                store_1(unsafe { &mut *word.add(at / 4 % 8) }, scale as u8, policy);
                            }
                        }
                    }
                );
            }
        }
    };
}

update_and_norm!(
    /// `rt_mhc_post_update_next_fused_hilo_kernel<false, false>` (src/runtime/05_embed_mhc.cuh:336): the four new
    /// streams of each row from the old ones and the layer's output in f32, and then what `project_and_norm_split`
    /// makes from them for the next half of a layer. `after` may be empty, and so may `codes` with `scales`. `packed`
    /// stays unused.
    update_wide_and_norm_split, 16, 128, 2, false, false, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_hilo_kernel<false, true>`: the same with weights of f32.
    update_wide_and_norm, 16, 128, 2, false, false, true
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_hilo_kernel<true, false>`: the layer's output is in bf16.
    update_and_norm_split, 16, 128, 2, false, true, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_hilo_kernel<true, true>`: the same with weights of f32.
    update_and_norm, 16, 128, 2, false, true, true
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_kernel<false, false>` (include/ds41_prefill_mhc_opt.cuh:105): as
    /// `update_wide_and_norm_split`, with most squares added up in pairs of f32, and for a grid of any size. `packed`
    /// may get the codes and scales too, in rows of 5328 bytes.
    update_wide_and_norm_split_exact, 16, 128, 2, true, false, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_kernel<false, true>`: the same with weights of f32.
    update_wide_and_norm_exact, 16, 128, 2, true, false, true
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_kernel<true, false>`: the layer's output is in bf16.
    update_and_norm_split_exact, 16, 128, 2, true, true, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_kernel<true, true>`: the same with weights of f32.
    update_and_norm_exact, 16, 128, 2, true, true, true
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_mhc64_kernel<false, false>` (include/ds41_prefill_mhc64.cuh:55): as
    /// `update_wide_and_norm_split_exact`, for blocks of 32 rows. `packed` stays unused.
    update_wide_and_norm_split_32, 32, 256, 1, true, false, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_mhc64_kernel<false, true>`: the same with weights of f32.
    update_wide_and_norm_32, 32, 256, 1, true, false, true
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_mhc64_kernel<true, false>`: the layer's output is in bf16.
    update_and_norm_split_32, 32, 256, 1, true, true, false
);
update_and_norm!(
    /// `rt_mhc_post_update_next_fused_mhc64_kernel<true, true>`: the same with weights of f32.
    update_and_norm_32, 32, 256, 1, true, true, true
);

/// The word of the experts' output for word `$at` of a row, if it comes in bands of `$band` words with `$stride` rows
/// each.
macro_rules! banded {
    ($at:expr, $row:expr, $band:ident, $stride:ident) => {{
        let (at, wide) = ($at, $band as usize);
        let band = if wide >= 320 { (at >= wide) as usize } else { at / wide };
        (band * $stride as usize + $row) * wide + (at - band * wide)
    }};
}

/// `rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel`.
macro_rules! update_twice_and_norm {
    ($(#[doc = $doc:literal])* $name:ident, $floats:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                streams.len() == 2560 * rows, attention.len() == 640 * rows, first_post.len() == 4 * rows,
                first_mix.len() == 16 * rows, post.len() == 4 * rows, mix.len() == 16 * rows, premix.len() == 4 * rows,
                norm.len() == 640, mixes.len() == 24 * rows, x.len() == 640 * rows, codes.len() == 640 * rows,
                scales.len() == 160 * rows, band >= 1, band <= 640,
            ))]
            pub fn $name(
                mut streams: DisjointSlice<u128>, attention: &[u128], first_post: &[f32], first_mix: &[f32],
                experts: &[u128], post: &[f32], mix: &[f32], premix: &[f32], weights: &[u128], norm: &[u128],
                mut mixes: DisjointSlice<f32>, mut x: DisjointSlice<u128>, mut codes: DisjointSlice<u64>,
                mut scales: DisjointSlice<u8>, rows: u32, epsilon: f32, keep_norm: u32, band: u32, stride: u32,
            ) {
                static mut MIX: SharedArray<f32, { 16 * 32 }> = SharedArray::UNINIT;
                static mut POST: SharedArray<f32, { 16 * 8 }> = SharedArray::UNINIT;
                let _ = launch;
                next!(
                    16, $floats, true, rows, weights, premix, norm, mixes, x, keep_norm, epsilon, thread, policy;
                    |first| {
                        let (to_mix, to_post) = (&raw mut MIX as *mut f32, &raw mut POST as *mut f32);
                        unsafe {
                            share(to_mix, first_mix, 16, first, 16, thread);
                            share(to_mix.add(16 * 16), mix, 16, first, 16, thread);
                            share(to_post, first_post, 16, first, 4, thread);
                            share(to_post.add(16 * 4), post, 16, first, 4, thread);
                        }
                        thread::sync_threads();
                        let one = unsafe { weights_of(to_mix, to_post, thread / 8) };
                        let two = unsafe { weights_of(to_mix.add(16 * 16), to_post.add(16 * 4), thread / 8) };
                    }
                    |row, at| {
                        let old = old_streams!(streams, row, at, policy, place);
                        let sub = load_16(&attention[row * STREAM + at], policy);
                        let half = [update(one[0], old, sub), update(one[1], old, sub), update(one[2], old, sub),
                            update(one[3], old, sub)];
                        let sub = load_16(&experts[banded!(at, row, band, stride)], policy);
                        let new = [update(two[0], half, sub), update(two[1], half, sub), update(two[2], half, sub),
                            update(two[3], half, sub)];
                        let to = row * (4 * STREAM) + at;
                        store_16(place!(streams, to), new[0], policy);
                        store_16(place!(streams, to + STREAM), new[1], policy);
                        store_16(place!(streams, to + 2 * STREAM), new[2], policy);
                        store_16(place!(streams, to + 3 * STREAM), new[3], policy);
                        new
                    }
                    |it, scale| { keep_codes!(codes, scales, row, at, it, scale, policy); }
                );
            }
        }
    };
}

update_twice_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<false>` (include/ds41_prefill_mhc_opt.cuh:494): the update
    /// of the streams after both halves of a layer, attention and experts, in one go; and then what
    /// `project_and_norm_split` makes from them for the next layer. The experts' output comes in bands of `band` words,
    /// with `stride` rows each. A whole one is a band of 640.
    update_twice_and_norm_split, false
);
update_twice_and_norm!(
    /// `rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true>`: the same with weights of f32.
    update_twice_and_norm, true
);

#[cuda_module]
pub mod plain {
    use super::*;

    /// `rt_mhc_post_update_skip_h4b_kernel` (include/ds41_prefill_mhc_opt.cuh:881): the update of the streams after
    /// both halves of a layer, attention and experts, in one go. The bands are those of `update_twice_and_norm`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 640 * post.len(), attention.len() == 160 * post.len(), first_post.len() == post.len(),
        first_mix.len() == 4 * post.len(), mix.len() == 4 * post.len(), band >= 1, band <= 640, 3 <= grid.x,
        post.len() <= 4 * grid.y,
    ))]
    pub fn update_twice(
        mut streams: DisjointSlice<u128, Grid>, attention: &[u128], first_post: &[f32], first_mix: &[f32],
        experts: &[u128], post: &[f32], mix: &[f32], band: u32, stride: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row * 4 >= post.len() || at >= STREAM {
            return;
        }
        let policy = evict_first();
        let old = old_streams!(streams, row, at, policy, place);
        let sub = load_16(&attention[row * STREAM + at], policy);
        let mut half = [[0u32; 4]; 4];
        #[unroll]
        for to in 0..4usize {
            let from = row * 16 + to;
            let by = [first_mix[from], first_mix[from + 4], first_mix[from + 8], first_mix[from + 12],
                first_post[row * 4 + to]];
            half[to] = update(by, old, sub);
        }
        let sub = load_16(&experts[banded!(at, row, band, stride)], policy);
        #[unroll]
        for to in 0..4usize {
            let from = row * 16 + to;
            let by = [mix[from], mix[from + 4], mix[from + 8], mix[from + 12], post[row * 4 + to]];
            store_16(place!(streams, (row * 4 + to) * STREAM + at), update(by, half, sub), policy);
        }
    }
}
