//! From the end of one half of a layer to the start of the next, for one row in a block or in a column of blocks: the
//! streams' update, and the next input, mixed, normalized and quantized. The projection of the streams is a kernel of
//! its own, in `project`.
//!
//! The paths and lines are those of ds41-fast.

use crate::next::{element, keep_codes, mix, most_of, normed, old_streams, output, update, weights_of};
use crate::tools::{
    evict_first, four_codes, inverse_pair, largest, load_16, load_floats_cg, mixed, place, scale_for, store_1, store_8,
    store_16, two, whole, words,
};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, grid, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::put;

/// Words of 16 bytes in a stream of a row.
const STREAM: usize = 640;

/// Waits for the kernel before this one, if this one may start while that one still runs.
macro_rules! wait {
    ($chained:literal) => {
        if $chained {
            unsafe { grid::dependency::wait() };
        }
    };
}

/// Lets the next kernel start, if it may start while this one still runs.
macro_rules! release {
    ($chained:literal) => {
        if $chained {
            unsafe { grid::dependency::trigger_dependents() };
        }
    };
}

/// The sum of the squares of a pair, which with `exact` are taken in f64.
#[inline(always)]
fn squares(exact: bool, (x, y): (f32, f32)) -> f64 {
    if exact { x as f64 * x as f64 + y as f64 * y as f64 } else { (x * x) as f64 + (y * y) as f64 }
}

/// Eight new values of each stream, the values that `premix` mixes from them, and the sums of squares of both.
#[device]
#[inline(always)]
fn step(
    exact: bool, by: [[f32; 5]; 4], premix: [f32; 4], old: [[u32; 4]; 4], sub: [u32; 4],
) -> ([[u32; 4]; 4], [u32; 4], f64, f64) {
    let new = [update(by[0], old, sub), update(by[1], old, sub), update(by[2], old, sub), update(by[3], old, sub)];
    let mut x = [0u32; 4];
    let (mut all_squares, mut x_squares) = (0.0f64, 0.0f64);
    let premix = (premix[0], premix[1], premix[2], premix[3]);
    #[unroll]
    for k in 0..4usize {
        let (a, b, c, d) = (two!(new[0][k], 0), two!(new[1][k], 0), two!(new[2][k], 0), two!(new[3][k], 0));
        all_squares += squares(exact, a);
        all_squares += squares(exact, b);
        all_squares += squares(exact, c);
        all_squares += squares(exact, d);
        x[k] = convert::cvt_bf16x2_f32(mixed!(premix, a.0, b.0, c.0, d.0), mixed!(premix, a.1, b.1, c.1, d.1));
        x_squares += squares(exact, two!(x[k], 0));
    }
    (new, x, all_squares, x_squares)
}

/// Four values by the norm's weights and the row's scale, and the largest magnitude of them.
#[inline(always)]
fn normed_four(x: u64, norm: u64, by: f32) -> ([u32; 2], f32) {
    let ((a, b), (c, d)) = (two!(x, 0), two!(x, 32));
    let ((e, f), (g, h)) = (two!(norm, 0), two!(norm, 32));
    let values = [convert::cvt_bf16x2_f32(e * (a * by), f * (b * by)), convert::cvt_bf16x2_f32(g * (c * by), h * (d * by))];
    let ((a, b), (c, d)) = (two!(values[0], 0), two!(values[1], 0));
    (values, a.abs().max(b.abs()).max(c.abs().max(d.abs())))
}

/// Two values of f32 in bf16.
#[inline(always)]
fn pair(x: u32, y: u32) -> u32 {
    convert::cvt_bf16x2_f32(f32::from_bits(x), f32::from_bits(y))
}

/// Eight values of f32 at word `at`, in bf16.
#[inline(always)]
fn narrowed(from: &[u128], at: usize) -> [u32; 4] {
    let (a, b) = (words(from[2 * at]), words(from[2 * at + 1]));
    [pair(a[0], a[1]), pair(a[2], a[3]), pair(b[0], b[1]), pair(b[2], b[3])]
}

/// Adds up two numbers over a warp. The first lane has the totals.
#[device]
#[inline(always)]
fn add_warp(mut a: f64, mut b: f64) -> (f64, f64) {
    #[unroll]
    for step in 0..5u32 {
        a += warp::shuffle_down_f64(a, 16 >> step);
        b += warp::shuffle_down_f64(b, 16 >> step);
    }
    (a, b)
}

/// The sum of eight numbers from `$at` on.
macro_rules! eight {
    ($of:ident, $at:expr) => {{
        let at = $at;
        $of[at] + $of[at + 1] + $of[at + 2] + $of[at + 3] + $of[at + 4] + $of[at + 5] + $of[at + 6] + $of[at + 7]
    }};
}

/// One over the root mean square of `$count` values with this sum of squares.
macro_rules! inverse {
    ($squares:expr, $count:literal, $epsilon:ident) => {
        (1.0 / ($squares / $count + $epsilon as f64).sqrt()) as f32
    };
}

/// The four old streams at word `$from`.
macro_rules! four_streams {
    ($of:ident, $from:ident) => {
        [words($of[$from]), words($of[$from + STREAM]), words($of[$from + 2 * STREAM]), words($of[$from + 3 * STREAM])]
    };
}

/// Stores the four new streams at word `$to`.
macro_rules! put_streams {
    ($after:ident, $to:ident, $new:ident) => {
        put!($after, $to, whole($new[0]));
        put!($after, $to + STREAM, whole($new[1]));
        put!($after, $to + 2 * STREAM, whole($new[2]));
        put!($after, $to + 3 * STREAM, whole($new[3]));
    };
}

/// Normalizes and quantizes the four values of a thread at `$at` in units of four, and stores them, their codes, and the
/// scale of the eight threads' 32 values.
macro_rules! keep_four {
    ($x:expr, $norm:expr, $by:expr, $row:ident, $at:ident, $to:ident, $codes:ident, $shifts:ident) => {
        let (values, most) = normed_four($x, $norm, $by);
        put!($to, $row * 1280 + $at, values[0] as u64 | (values[1] as u64) << 32);
        let scale = scale_for(largest!(most, 4 2 1));
        put!($codes, $row * 1280 + $at, four_codes(values[0], values[1], inverse_pair(scale)));
        if $at % 8 == 0 {
            put!($shifts, $row * 160 + $at / 8, scale as u8);
        }
    };
}

/// The kernels that do it all for a row in one block.
macro_rules! row_and_norm {
    ($(#[doc = $doc:literal])* $name:ident, $exact:literal, $chained:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                before.len() == 2560 * scales.len(), sub.len() == 1280 * scales.len(), post.len() == 4 * scales.len(),
                matrix.len() == 16 * scales.len(), premix.len() == 4 * scales.len(), norm.len() == 1280,
                after.len() == 2560 * scales.len(), x.len() == 1280 * scales.len(), codes.len() == 1280 * scales.len(),
                shifts.len() == 160 * scales.len(),
            ))]
            pub fn $name(
                before: &[u128], sub: &[u128], post: &[f32], matrix: &[f32], premix: &[f32], norm: &[u64],
                mut after: DisjointSlice<u128>, mut scales: DisjointSlice<f32>, mut x: DisjointSlice<u64>,
                mut codes: DisjointSlice<u32>, mut shifts: DisjointSlice<u8>, epsilon: f32,
            ) {
                static mut X: SharedArray<u128, STREAM, 16> = SharedArray::UNINIT;
                static mut BY: SharedArray<f32, 24> = SharedArray::UNINIT;
                static mut SQUARES: SharedArray<f64, 16> = SharedArray::UNINIT;
                static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                if row >= scales.len() {
                    wait!($chained);
                    release!($chained);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                if thread < 16 {
                    unsafe { BY[thread] = matrix[row * 16 + thread] };
                } else if thread < 20 {
                    unsafe { BY[thread] = post[row * 4 + thread - 16] };
                } else if thread < 24 {
                    unsafe { BY[thread] = premix[row * 4 + thread - 20] };
                }
                thread::sync_threads();
                wait!($chained);
                let from = &raw const BY as *const f32;
                let by = unsafe { weights_of(from, from.add(16), 0) };
                let premix = unsafe { [BY[20], BY[21], BY[22], BY[23]] };

                let (mut all_squares, mut x_squares) = (0.0f64, 0.0f64);
                let mut at = thread;
                while at < 768 {
                    let (mut all, mut mixed) = (0.0f64, 0.0f64);
                    if at < STREAM {
                        let from = row * (4 * STREAM) + at;
                        let old = four_streams!(before, from);
                        let (new, values, a, b) = step($exact, by, premix, old, narrowed(sub, row * STREAM + at));
                        put_streams!(after, from, new);
                        unsafe { X[at] = whole(values) };
                        (all, mixed) = (a, b);
                    }
                    (all, mixed) = add_warp(all, mixed);
                    if thread % 32 == 0 {
                        all_squares += all;
                        x_squares += mixed;
                    }
                    at += 256;
                }
                if thread % 32 == 0 {
                    unsafe {
                        SQUARES[thread / 32] = all_squares;
                        SQUARES[8 + thread / 32] = x_squares;
                    }
                }
                thread::sync_threads();
                if thread == 0 {
                    put!(scales, row, inverse!(unsafe { eight!(SQUARES, 0) }, 20480.0, epsilon));
                } else if thread == 32 {
                    unsafe { INVERSE[0] = inverse!(eight!(SQUARES, 8), 5120.0, epsilon) };
                }
                thread::sync_threads();

                let by = unsafe { INVERSE[0] };
                let mut at = thread;
                while at < 2 * STREAM {
                    let mine = unsafe { *(&raw const X as *const u64).add(at) };
                    keep_four!(mine, norm[at], by, row, at, x, codes, shifts);
                    at += 256;
                }
                release!($chained);
            }
        }
    };
}

row_and_norm!(
    /// `rt_mhc_post_update_rsqrt_premix_kernel<false>` (src/runtime/05_embed_mhc.cuh:2017): the four new streams of a row
    /// from the old ones and the layer's output in f32, one over their root mean square, and the next input: mixed,
    /// normalized, and as e4m3 codes with a scale for each 32.
    update_row_and_norm, true, false
);
row_and_norm!(
    /// `rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<false, false>` (include/ds41_decode_fused.cuh:2239): the same, with
    /// squares in f32.
    update_row_and_norm_short, false, false
);
row_and_norm!(
    /// `rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<false, true>`: the same for a launch that may start while the
    /// kernel before it runs, and lets the next one start.
    update_row_and_norm_chained, false, true
);

/// `rt_mhc_post_update_phase1_96t_p15i_kernel`.
macro_rules! update_part {
    ($(#[doc = $doc:literal])* $name:ident, $chained:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(96, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (96, 1, 1), requires = (
                before.len() == 640 * post.len(), sub.len() == 320 * post.len(), matrix.len() == 4 * post.len(),
                premix.len() == post.len(), after.len() == 640 * post.len(), x.len() == 160 * post.len(),
                all_squares.len() == 2 * post.len(), x_squares.len() == 2 * post.len(),
            ))]
            pub fn $name(
                before: &[u128], sub: &[u128], post: &[f32], matrix: &[f32], premix: &[f32],
                mut after: DisjointSlice<u128>, mut x: DisjointSlice<u128>, mut all_squares: DisjointSlice<f64>,
                mut x_squares: DisjointSlice<f64>,
            ) {
                static mut SQUARES: SharedArray<f64, 6> = SharedArray::UNINIT;
                let _ = launch;
                let (part, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
                if row * 4 >= post.len() || part >= 8 {
                    wait!($chained);
                    release!($chained);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (third, lane) = (thread / 32, thread % 32);
                let at = third * 256 + part * 32 + lane;
                let from = row * (4 * STREAM) + at;
                let mut by = [[0.0f32; 5]; 4];
                #[unroll]
                for to in 0..4usize {
                    let first = row * 16 + to;
                    by[to] = [matrix[first], matrix[first + 4], matrix[first + 8], matrix[first + 12],
                        post[row * 4 + to]];
                }
                let first = row * 4;
                let premix = [premix[first], premix[first + 1], premix[first + 2], premix[first + 3]];
                let old = if at < STREAM { four_streams!(before, from) } else { [[0u32; 4]; 4] };
                wait!($chained);
                let (mut all, mut mixed) = (0.0f64, 0.0f64);
                if at < STREAM {
                    let (new, values, a, b) = step(false, by, premix, old, narrowed(sub, row * STREAM + at));
                    put_streams!(after, from, new);
                    put!(x, row * STREAM + at, whole(values));
                    (all, mixed) = (a, b);
                }
                (all, mixed) = add_warp(all, mixed);
                if lane == 0 {
                    unsafe {
                        SQUARES[third] = all;
                        SQUARES[3 + third] = mixed;
                    }
                }
                thread::sync_threads();
                if thread == 0 {
                    unsafe {
                        put!(all_squares, row * 8 + part, (SQUARES[0] + SQUARES[1]) + SQUARES[2]);
                        put!(x_squares, row * 8 + part, (SQUARES[3] + SQUARES[4]) + SQUARES[5]);
                    }
                }
                release!($chained);
            }
        }
    };
}

update_part!(
    /// `rt_mhc_post_update_phase1_96t_p15i_kernel<false, false>` (include/ds41_decode_fused.cuh:1999): an eighth of what
    /// `update_row_and_norm` does before the norm. The sums of squares go to memory, eight for each row.
    update_part, false
);
update_part!(
    /// `rt_mhc_post_update_phase1_96t_p15i_kernel<false, true>`: the same for a launch that may start while the kernel
    /// before it runs, and lets the next one start. It loads the old streams before it waits.
    update_part_chained, true
);

/// `rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel`.
macro_rules! norm_part {
    ($(#[doc = $doc:literal])* $name:ident, $chained:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(160, 4)]
            #[launch_contract(domain = 2, coordinates = u32, block = (160, 1, 1), requires = (
                mixed.len() == 1280 * scales.len(), norm.len() == 1280, all_squares.len() == 8 * scales.len(),
                x_squares.len() == 8 * scales.len(), x.len() == 1280 * scales.len(),
                codes.len() == 1280 * scales.len(), shifts.len() == 160 * scales.len(),
            ))]
            pub fn $name(
                mixed: &[u64], norm: &[u64], all_squares: &[f64], x_squares: &[f64], mut scales: DisjointSlice<f32>,
                mut x: DisjointSlice<u64>, mut codes: DisjointSlice<u32>, mut shifts: DisjointSlice<u8>, epsilon: f32,
            ) {
                static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (part, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
                if row >= scales.len() || part >= 8 {
                    wait!($chained);
                    release!($chained);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let at = part * 160 + thread;
                let norm = norm[at];
                wait!($chained);
                if thread == 0 {
                    unsafe { INVERSE[0] = inverse!(eight!(x_squares, row * 8), 5120.0, epsilon) };
                    if part == 0 {
                        put!(scales, row, inverse!(eight!(all_squares, row * 8), 20480.0, epsilon));
                    }
                }
                thread::sync_threads();
                keep_four!(mixed[row * 1280 + at], norm, unsafe { INVERSE[0] }, row, at, x, codes, shifts);
                release!($chained);
            }
        }
    };
}

norm_part!(
    /// `rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<false>` (include/ds41_decode_fused.cuh:2138): an eighth of the rest,
    /// after `update_part`: the norm, the codes and their scales.
    norm_part, false
);
norm_part!(
    /// `rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<true>`: the same for a launch that may start while the kernel
    /// before it runs, and lets the next one start.
    norm_part_chained, true
);

/// `rt_mhc_prefill_premix_kernel`. `$start` runs at the start, and `$streams` makes the thread's new values of the four
/// streams of row `$row`, at word `$at` of each.
macro_rules! premix {
    (
        $exact:literal, $premix:ident, $norm:ident, $scales:ident, $x:ident, $codes:ident, $shifts:ident, $epsilon:ident,
        $keep_norm:ident; |$row:ident, $thread:ident, $policy:ident| { $($start:tt)* } |$at:ident| $streams:block
    ) => {
        static mut X: SharedArray<u128, STREAM, 16> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f64, { 2 * STREAM }> = SharedArray::UNINIT;
        static mut PREMIX: SharedArray<f32, 4> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let $row = thread::blockIdx_x() as usize;
        if $row >= $scales.len() {
            return;
        }
        let $thread = thread::threadIdx_x() as usize;
        let $policy = evict_first();
        if $thread < 4 {
            unsafe { PREMIX[$thread] = $premix[$row * 4 + $thread] };
        }
        $($start)*
        let premix = unsafe { [PREMIX[0], PREMIX[1], PREMIX[2], PREMIX[3]] };
        let mut $at = $thread;
        while $at < STREAM {
            let (values, all, mixed) = mix($exact, $streams, premix);
            unsafe {
                SQUARES[$at] = all;
                SQUARES[STREAM + $at] = mixed;
                X[$at] = whole(values);
            }
            $at += 256;
        }
        thread::sync_threads();
        if $thread < 16 {
            let first = $thread / 8 * STREAM + $thread % 8;
            let mut sum = 0.0f64;
            let mut part = 0usize;
            while part < 80 {
                sum += unsafe { SQUARES[first + part * 8] };
                part += 1;
            }
            sum += warp::shuffle_xor_f64_sync(0xFFFF, sum, 4);
            sum += warp::shuffle_xor_f64_sync(0xFFFF, sum, 2);
            sum += warp::shuffle_xor_f64_sync(0xFFFF, sum, 1);
            if $thread == 0 {
                put!($scales, $row, inverse!(sum, 20480.0, $epsilon));
            } else if $thread == 8 {
                unsafe { INVERSE[0] = inverse!(sum, 5120.0, $epsilon) };
            }
        }
        thread::sync_threads();
        let by = unsafe { INVERSE[0] };
        let mut at = $thread;
        while at < STREAM {
            let values = normed(words(unsafe { X[at] }), words($norm[at]), by);
            if $keep_norm != 0 {
                store_16(place!($x, $row * STREAM + at), values, $policy);
            }
            let scale = scale_for(largest!(most_of(values), 1 2));
            let by = inverse_pair(scale);
            let it = [four_codes(values[0], values[1], by), four_codes(values[2], values[3], by)];
            keep_codes!($codes, $shifts, $row, at, it, scale, $policy);
            at += 256;
        }
    };
}

#[cuda_module]
mod premixing {
    use super::*;

    /// `rt_mhc_prefill_premix_kernel<false>` (include/ds41_mhc_prefill_premix.cuh:45): the next input of a row from its
    /// four streams: mixed by `premix`, normalized, and as e4m3 codes with a scale for each 32. `scales` gets one over
    /// the root mean square of the streams, and `x` the normalized row if `keep_norm` isn't 0.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scales.len(), premix.len() == 4 * scales.len(), norm.len() == 640,
        x.len() == 640 * scales.len(), codes.len() == 640 * scales.len(), shifts.len() == 160 * scales.len(),
    ))]
    pub fn mix_and_norm(
        streams: &[u128], premix: &[f32], norm: &[u128], mut scales: DisjointSlice<f32>, mut x: DisjointSlice<u128>,
        mut codes: DisjointSlice<u64>, mut shifts: DisjointSlice<u8>, epsilon: f32, keep_norm: u32,
    ) {
        let _ = launch;
        premix!(
            false, premix, norm, scales, x, codes, shifts, epsilon, keep_norm;
            |row, thread, policy| { thread::sync_threads(); }
            |at| { old_streams!(streams, row, at, policy, element) }
        );
    }

    /// `rt_mhc_prefill_premix_kernel<true>`: the same after the update of the streams, from the old ones and the layer's
    /// output in f32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        before.len() == 2560 * scales.len(), sub.len() == 1280 * scales.len(), post.len() == 4 * scales.len(),
        matrix.len() == 16 * scales.len(), premix.len() == 4 * scales.len(), norm.len() == 640,
        after.len() == 2560 * scales.len(), x.len() == 640 * scales.len(), codes.len() == 640 * scales.len(),
        shifts.len() == 160 * scales.len(),
    ))]
    pub fn update_mix_and_norm(
        before: &[u128], sub: &[u128], post: &[f32], matrix: &[f32], premix: &[f32], norm: &[u128],
        mut after: DisjointSlice<u128>, mut scales: DisjointSlice<f32>, mut x: DisjointSlice<u128>,
        mut codes: DisjointSlice<u64>, mut shifts: DisjointSlice<u8>, epsilon: f32, keep_norm: u32,
    ) {
        static mut BY: SharedArray<f32, 20> = SharedArray::UNINIT;
        let _ = launch;
        premix!(
            true, premix, norm, scales, x, codes, shifts, epsilon, keep_norm;
            |row, thread, policy| {
                if thread < 16 {
                    unsafe { BY[thread] = matrix[row * 16 + thread] };
                } else if thread < 20 {
                    unsafe { BY[thread] = post[row * 4 + thread - 16] };
                }
                thread::sync_threads();
                let from = &raw const BY as *const f32;
                let by = unsafe { weights_of(from, from.add(16), 0) };
            }
            |at| {
                let old = old_streams!(before, row, at, policy, element);
                let sub = output!(false, sub, row, at, policy);
                let new = [update(by[0], old, sub), update(by[1], old, sub), update(by[2], old, sub),
                    update(by[3], old, sub)];
                let to = row * (4 * STREAM) + at;
                put_streams!(after, to, new);
                new
            }
        );
    }
}
