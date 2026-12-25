//! The step from the four hyper-connected streams to a layer's input: mix, normalize and quantize.
//!
//! The paths and lines are those of ds41-fast's src/runtime, at the commit in upstreams.json.

use crate::{Check, bf16, e4m3, float, join};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D, LaunchConfig2D};
use cuda_device::{
    SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
    thread, verify, warp,
};
use ds41_common::{let_the_next_kernel_start, wait_for_the_kernel_before};
use std::error::Error;
use std::sync::Arc;

const HIDDEN: usize = 5120;

/// Mixes two bf16 values of the four streams, adds their squares to `$sum`, and gives them as a word. A macro,
/// because the verifier models no call. The order and the fused steps are those that nvcc gives the C++.
macro_rules! mix {
    ($words:ident, $weights:ident, $shift:expr, $sum:ident) => {{
        let shift = $shift;
        let (a, b) = convert::cvt_f32x2_bf16x2(($words.0 >> shift) as u32);
        let (c, d) = convert::cvt_f32x2_bf16x2(($words.1 >> shift) as u32);
        let (e, f) = convert::cvt_f32x2_bf16x2(($words.2 >> shift) as u32);
        let (g, h) = convert::cvt_f32x2_bf16x2(($words.3 >> shift) as u32);
        let x = $weights.3.mul_add(g, $weights.2.mul_add(e, $weights.0.mul_add(a, $weights.1 * c)));
        let y = $weights.3.mul_add(h, $weights.2.mul_add(f, $weights.0.mul_add(b, $weights.1 * d)));
        let pair = convert::cvt_bf16x2_f32(x, y);
        let (x, y) = convert::cvt_f32x2_bf16x2(pair);
        $sum += x as f64 * x as f64 + y as f64 * y as f64;
        pair
    }};
}

/// The four weights of a row.
macro_rules! weights {
    ($bits:expr) => {{
        let bits = $bits;
        let (low, high) = (bits as u64, (bits >> 64) as u64);
        (
            f32::from_bits(low as u32),
            f32::from_bits((low >> 32) as u32),
            f32::from_bits(high as u32),
            f32::from_bits((high >> 32) as u32),
        )
    }};
}

/// Adds up the warp's sums in the order of the C++. The first lane gets the total.
macro_rules! warp_sum {
    ($sum:ident) => {
        $sum += warp::shuffle_down_f64($sum, 16);
        $sum += warp::shuffle_down_f64($sum, 8);
        $sum += warp::shuffle_down_f64($sum, 4);
        $sum += warp::shuffle_down_f64($sum, 2);
        $sum += warp::shuffle_down_f64($sum, 1);
    };
}

/// Two mixed values by the norm's weights and the row's scale.
macro_rules! normed {
    ($word:expr, $norm:expr, $scale_by:ident) => {{
        let (x, y) = convert::cvt_f32x2_bf16x2($word);
        let (a, b) = convert::cvt_f32x2_bf16x2($norm);
        convert::cvt_bf16x2_f32(a * (x * $scale_by), b * (y * $scale_by)) as u128
    }};
}

/// The new value of two places in one stream: four old streams by a column of the mixing matrix, and the layer's
/// output by its weight.
macro_rules! update {
    ($words:ident, $sub:ident, $shift:literal, $by:ident) => {{
        let (a, b) = convert::cvt_f32x2_bf16x2(($words.0 >> $shift) as u32);
        let (c, d) = convert::cvt_f32x2_bf16x2(($words.1 >> $shift) as u32);
        let (e, f) = convert::cvt_f32x2_bf16x2(($words.2 >> $shift) as u32);
        let (g, h) = convert::cvt_f32x2_bf16x2(($words.3 >> $shift) as u32);
        let (i, j) = convert::cvt_f32x2_bf16x2(($sub >> $shift) as u32);
        let x = $by.3.mul_add(g, $by.2.mul_add(e, $by.0.mul_add(a, $by.1 * c)));
        let y = $by.3.mul_add(h, $by.2.mul_add(f, $by.0.mul_add(b, $by.1 * d)));
        (convert::cvt_bf16x2_f32($by.4.mul_add(i, x), $by.4.mul_add(j, y)) as u128) << $shift
    }};
}

/// One over one plus e to the minus `$of`.
macro_rules! sigmoid {
    ($top:literal, $of:expr) => {
        $top / (1.0 + (-$of).exp())
    };
}

/// The sum of four numbers in a word, as pairs.
macro_rules! four {
    ($word:expr) => {{
        let (a, b, c, d) = weights!($word);
        (a + b) + (c + d)
    }};
}

/// One of a row's 24 mixing numbers: a plain one, or the sum of its parts by the row's `$by`. Each number of parts
/// has its own order of addition, as in the C++.
macro_rules! number {
    ($mixes:ident, $split:ident, $row:ident, $at:expr, $parts:ident, $by:ident) => {{
        let at = $at;
        if $parts == 0 {
            if $row < $mixes.len() / 24 { $mixes[$row * 24 + at] } else { 0.0 }
        } else if $parts == 8 {
            if $row < $split.len() / 48 {
                let first = $row * 48 + at * 2;
                (four!($split[first]) + four!($split[first + 1])) * $by
            } else {
                0.0
            }
        } else if $parts == 16 {
            if $row < $split.len() / 96 {
                let first = $row * 96 + at * 4;
                let (a, b) = (four!($split[first]), four!($split[first + 1]));
                let (c, d) = (four!($split[first + 2]), four!($split[first + 3]));
                ((a + b) + (c + d)) * $by
            } else {
                0.0
            }
        } else if $parts == 40 {
            let mut sum = 0.0f32;
            if $row < $split.len() / 240 {
                let mut word = 0usize;
                while word < 10 {
                    sum += four!($split[$row * 240 + at * 10 + word]);
                    word += 1;
                }
            }
            sum * $by
        } else if $row < $split.len() / 24 {
            four!($split[$row * 24 + at]) * $by
        } else {
            0.0
        }
    }};
}

/// Adds a small number to the sum of the four lanes `$first`, `$first + $step`, and so on.
macro_rules! line {
    ($value:ident, $first:expr, $step:literal) => {
        warp::shuffle_f32_sync(0xFFFF, $value, $first)
            + warp::shuffle_f32_sync(0xFFFF, $value, $first + $step)
            + warp::shuffle_f32_sync(0xFFFF, $value, $first + 2 * $step)
            + warp::shuffle_f32_sync(0xFFFF, $value, $first + 3 * $step)
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// One over a ue8m0 scale. 254 and 255 both give the least normal value, as in the C++.
    #[inline(always)]
    pub fn inverse(scale: u32) -> f32 {
        f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23)
    }

    /// The largest magnitude in the warp. A NaN counts as zero.
    #[inline(always)]
    pub fn largest(value: f32) -> f32 {
        let bits = value.to_bits() & 0x7FFF_FFFF;
        f32::from_bits(warp::redux_sync_max_u32(u32::MAX, if bits > 0x7F80_0000 { 0 } else { bits }))
    }

    /// The exponent of the least power of two that is not below `raw`, for a positive `raw`.
    ///
    /// The C++ has one instruction for it on this GPU, `cvt.rp.ue8m0x2.f32`, which gives the same for each scale that
    /// `mix_norm_quantize` makes. LLVM 21 can emit it, but cuda-oxide has no function for it.
    #[inline(always)]
    pub fn exponent(raw: f32) -> u32 {
        (raw.to_bits() + 0x7F_FFFF) >> 23
    }

    /// `rt_mhc_pre_mix_rmsnorm_kernel` (05_embed_mhc.cuh:1789) as the layers of a pass launch it, with a bf16 norm
    /// and the activations for the next multiplication: e4m3 codes, and a ue8m0 scale for each 32 of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * mix.len(), norm.len() == 5120, out.len() == 5120 * mix.len(),
        codes.len() == 5120 * mix.len(), scales.len() == 160 * mix.len(), mix.len() <= grid.x,
    ))]
    #[verify(
        no_oob_idx(streams, mix, norm, out, codes, scales, MIXED, SUMS, INVERSE),
        no_data_race(MIXED, SUMS, INVERSE),
        disjoint_writes(out, codes, scales),
        uniform_barriers,
    )]
    pub fn mix_norm_quantize(
        streams: &[u128], mix: &[u128], norm: &[u16], out: &mut [u16], codes: &mut [u8], scales: &mut [u8],
        epsilon: f32,
    ) {
        // The last 512 stay zero. Lean only sees that the array is written before it is read if each step writes.
        static mut MIXED: SharedArray<u32, 3072, 16> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= mix.len() {
            return;
        }
        // A square of a bf16 value is exact in f64, so contraction can't change the sum.
        let weights = weights!(mix[row]);
        let mut sum = 0.0f64;
        let mut step = 0usize;
        while step < 3 {
            let at = step * 256 + lane;
            let from = row * 2560 + at;
            // This is `at < 640`, which omega takes minutes over here.
            let inside = step * 2 + lane / 128 < 5;
            let words = if inside {
                (streams[from], streams[from + 640], streams[from + 1280], streams[from + 1920])
            } else {
                (0, 0, 0, 0)
            };
            let mut part = 0u32;
            while part < 4 {
                MIXED[at * 4 + part as usize] = if inside { mix!(words, weights, part * 32, sum) } else { 0 };
                part += 1;
            }
            step += 1;
        }
        warp_sum!(sum);
        if lane % 32 == 0 {
            SUMS[lane / 32] = sum;
        }
        thread::sync_threads();
        if lane == 0 {
            let total = SUMS[0] + SUMS[1] + SUMS[2] + SUMS[3] + SUMS[4] + SUMS[5] + SUMS[6] + SUMS[7];
            INVERSE[0] = (1.0 / (total / 5120.0 + epsilon as f64).sqrt()) as f32;
        }
        thread::sync_threads();
        let scale_by = INVERSE[0];
        let mut step = 0usize;
        while step < 20 {
            let at = step * 256 + lane;
            let value = convert::bf16_to_f32((MIXED[at / 2] >> (at % 2 * 16)) as u16);
            let bits = convert::f32_to_bf16_rne(convert::bf16_to_f32(norm[at]) * (value * scale_by));
            out[row * 5120 + at] = bits;
            let value = convert::bf16_to_f32(bits);
            let scale = exponent(largest(value).max(1e-4) * (1.0 / 448.0));
            let scaled = (value * inverse(scale)).min(448.0).max(-448.0);
            codes[row * 5120 + at] = convert::cvt_rn_satfinite_e4m3x2_f32(scaled, scaled) as u8;
            if lane % 32 == 0 {
                scales[row * 160 + step * 8 + lane / 32] = scale as u8;
            }
            step += 1;
        }
    }

    /// `rt_mhc_post_update_kernel` (05_embed_mhc.cuh:1932): the four new streams of each row, from the old ones and the
    /// layer's output. The output comes in bf16 as `narrow`, whole or in `bands` bands of all rows, or else in
    /// f32 as `wide`, which is rounded to bf16 first. The C++ loads with the L2 policy evict_first, and for more than
    /// 128 rows it also stores so. cuda-oxide has no such loads, and no result depends on them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * post.len(), out.len() == 2560 * post.len(), mix.len() == 4 * post.len(),
        bands >= 1, bands * band == 640, 3 <= grid.x, post.len() <= grid.y,
    ))]
    #[verify(no_oob_idx(streams, narrow, wide, post, mix, out), disjoint_writes(out))]
    pub fn update_streams(
        streams: &[u128], narrow: &[u128], wide: &[u128], post: &[u128], mix: &[u128], out: &mut [u128],
        bands: u32, band: u32,
    ) {
        let _ = (launch, bands);
        let row = thread::blockIdx_y() as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= post.len() || at >= 640 {
            return;
        }
        let from = row * 2560 + at;
        let words = (streams[from], streams[from + 640], streams[from + 1280], streams[from + 1920]);
        let place = (at / band as usize * post.len() + row) * band as usize + at % band as usize;
        let two = (row * 640 + at) * 2;
        let sub = if place < narrow.len() {
            narrow[place]
        } else if two + 1 < wide.len() {
            let (low, high) = (weights!(wide[two]), weights!(wide[two + 1]));
            convert::cvt_bf16x2_f32(low.0, low.1) as u128
                | (convert::cvt_bf16x2_f32(low.2, low.3) as u128) << 32
                | (convert::cvt_bf16x2_f32(high.0, high.1) as u128) << 64
                | (convert::cvt_bf16x2_f32(high.2, high.3) as u128) << 96
        } else {
            0
        };
        let (a, b, c, d, e) = (mix[row * 4], mix[row * 4 + 1], mix[row * 4 + 2], mix[row * 4 + 3], post[row]);
        let mut stream = 0usize;
        while stream < 4 {
            let shift = stream * 32;
            let by = (
                f32::from_bits((a >> shift) as u32),
                f32::from_bits((b >> shift) as u32),
                f32::from_bits((c >> shift) as u32),
                f32::from_bits((d >> shift) as u32),
                f32::from_bits((e >> shift) as u32),
            );
            out[(row * 4 + stream) * 640 + at] = update!(words, sub, 0, by)
                | update!(words, sub, 32, by)
                | update!(words, sub, 64, by)
                | update!(words, sub, 96, by);
            stream += 1;
        }
    }

    /// `rt_mhc_split_sinkhorn_kernel` (05_embed_mhc.cuh:1667): a row's 24 numbers become four weights before the layer,
    /// four after it, and the 4 x 4 mixing matrix, which twenty rounds of Sinkhorn make doubly stochastic. The numbers
    /// are in `mixes`, or in `split` as 4, 8, 16 or 40 parts each, to be scaled by `scales`. The host passes the
    /// layer's three factors and 24 offsets in f32, which holds each of the C++ kernel's types exactly.
    ///
    /// With numbers missing it would count 0.0 for each and mix every row alike. So with `parts` 0 a launch needs
    /// `mixes` for each row, and else that many parts in `split` and a scale for each row. Without parts, `scales` may
    /// be empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(16)]
    #[launch_contract(domain = 1, coordinates = u32, block = (16, 1, 1), requires = (
        factors.len() == 3, offsets.len() == 24, before.len() == after.len(), matrix.len() == 4 * after.len(),
        mixes.len() + 6 * parts * after.len() >= 6 * after.len(), 2 * split.len() == 3 * parts * after.len(),
        4 * parts * scales.len() == parts * after.len(), 4 * scales.len() * scales.len() == scales.len() * after.len(),
        after.len() <= 4 * grid.x,
    ))]
    #[verify(
        no_oob_idx(mixes, split, scales, factors, offsets, before, after, matrix),
        disjoint_writes(before, after, matrix),
        uniform_barriers,
    )]
    pub fn balance_mixes(
        mixes: &[f32], split: &[u128], scales: &[f32], factors: &[f32], offsets: &[f32],
        before: &mut [f32], after: &mut [f32], matrix: &mut [f32], parts: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x();
        let place = lane as usize;
        if row >= after.len() / 4 {
            return;
        }
        let by = if row < scales.len() { scales[row] } else { 1.0 };
        if place < 4 {
            let first = number!(mixes, split, row, place, parts, by).mul_add(factors[0], offsets[place]);
            let second = number!(mixes, split, row, 4 + place, parts, by).mul_add(factors[1], offsets[4 + place]);
            before[row * 4 + place] = sigmoid!(1.0f32, first) + 1e-6;
            after[row * 4 + place] = sigmoid!(2.0f32, second);
        }
        let mut value = number!(mixes, split, row, 8 + place, parts, by).mul_add(factors[2], offsets[8 + place]);
        let (across, down) = (lane & 12, lane & 3);
        let (a, b) = (warp::shuffle_f32_sync(0xFFFF, value, across), warp::shuffle_f32_sync(0xFFFF, value, across + 1));
        let (c, d) = (warp::shuffle_f32_sync(0xFFFF, value, across + 2), warp::shuffle_f32_sync(0xFFFF, value, across + 3));
        value = (value - a.max(b).max(c.max(d))).exp();
        value = value / (line!(value, across, 1)) + 1e-6;
        value /= line!(value, down, 4) + 1e-6;
        let mut round = 1u32;
        while round < 20 {
            value /= line!(value, across, 1) + 1e-6;
            value /= line!(value, down, 4) + 1e-6;
            round += 1;
        }
        matrix[row * 16 + place] = value;
    }
}

/// The mixed row, and one over its root mean square, in the kernel's order.
fn mixed(row: &[u16], weights: &[f32], epsilon: f32) -> (Vec<u16>, f32) {
    let value = |stream: usize, at: usize| float(row[stream * HIDDEN + at]);
    let mix = |at: usize| {
        let first = weights[0].mul_add(value(0, at), weights[1] * value(1, at));
        bf16(weights[3].mul_add(value(3, at), weights[2].mul_add(value(2, at), first)))
    };
    let mixed: Vec<u16> = (0..HIDDEN).map(mix).collect();
    let mut sums = [0.0f64; 256];
    for (at, pair) in mixed.chunks(2).enumerate() {
        sums[at / 4 % 256] += (float(pair[0]) as f64).powi(2) + (float(pair[1]) as f64).powi(2);
    }
    for warp in sums.chunks_mut(32) {
        for off in [16, 8, 4, 2, 1] {
            (0..off).for_each(|lane| warp[lane] += warp[lane + off]);
        }
    }
    let total = (1..8).fold(sums[0], |total, warp| total + sums[warp * 32]);
    (mixed, (1.0 / (total / 5120.0 + epsilon as f64).sqrt()) as f32)
}

/// The kernel that ends with the final norm, in a module of its own, with what it does first and last.
macro_rules! mix_and_norm {
    ($(#[$also:meta])* $name:ident, { $($before:tt)* }, { $($after:tt)* }) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$also])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                streams.len() == 2560 * mix.len(), out.len() == 640 * mix.len(), mix.len() <= grid.x,
            ))]
            #[verify(
                no_oob_idx(streams, mix, norm, out, before, MIXED, SUMS, INVERSE),
                no_data_race(MIXED, SUMS, INVERSE),
                disjoint_writes(out, before),
                uniform_barriers,
            )]
            pub fn $name(
                streams: &[u128], mix: &[u128], norm: &[u128], out: &mut [u128], before: &mut [u128], epsilon: f32,
            ) {
                // The last 512 stay zero. Lean only sees that the array is written before it is read if each step writes.
                static mut MIXED: SharedArray<u32, 3072, 16> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
                static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                $($before)*
                let row = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                if row >= mix.len() {
                    return;
                }
                // A square of a bf16 value is exact in f64, so contraction can't change the sum.
                let weights = weights!(mix[row]);
                let mut sum = 0.0f64;
                let mut step = 0usize;
                while step < 3 {
                    let at = step * 256 + lane;
                    let from = row * 2560 + at;
                    // This is `at < 640`, which omega takes minutes over here.
                    let inside = step * 2 + lane / 128 < 5;
                    let words = if inside {
                        (streams[from], streams[from + 640], streams[from + 1280], streams[from + 1920])
                    } else {
                        (0, 0, 0, 0)
                    };
                    let mut part = 0u32;
                    while part < 4 {
                        MIXED[at * 4 + part as usize] = if inside { mix!(words, weights, part * 32, sum) } else { 0 };
                        part += 1;
                    }
                    step += 1;
                }
                warp_sum!(sum);
                if lane % 32 == 0 {
                    SUMS[lane / 32] = sum;
                }
                thread::sync_threads();
                if lane == 0 {
                    let total = SUMS[0] + SUMS[1] + SUMS[2] + SUMS[3] + SUMS[4] + SUMS[5] + SUMS[6] + SUMS[7];
                    INVERSE[0] = (1.0 / (total / 5120.0 + epsilon as f64).sqrt()) as f32;
                }
                thread::sync_threads();
                let scale_by = INVERSE[0];
                let mut step = 0usize;
                while step < 3 {
                    let at = step * 256 + lane;
                    if at < 640 {
                        let words = (MIXED[at * 4], MIXED[at * 4 + 1], MIXED[at * 4 + 2], MIXED[at * 4 + 3]);
                        let mixed = words.0 as u128 | (words.1 as u128) << 32 | (words.2 as u128) << 64 | (words.3 as u128) << 96;
                        if row * 640 + at < before.len() {
                            before[row * 640 + at] = mixed;
                        }
                        out[row * 640 + at] = if at < norm.len() {
                            let norm = norm[at];
                            normed!(words.0, norm as u32, scale_by)
                                | normed!(words.1, (norm >> 32) as u32, scale_by) << 32
                                | normed!(words.2, (norm >> 64) as u32, scale_by) << 64
                                | normed!(words.3, (norm >> 96) as u32, scale_by) << 96
                        } else {
                            mixed
                        };
                    }
                    step += 1;
                }
                $($after)*
            }
        }
    };
}
mix_and_norm!(
    /// The same kernel as the final norm launches it: without codes, and with a copy of the mixed row in `before`
    /// unless that is empty. An empty `norm` stands for a null pointer, and then `out` gets the mixed row.
    mix_and_norm, {}, {});
mix_and_norm!(
    /// `mix_and_norm` for a launch while the kernel before still runs. It waits for that, and lets the next one start.
    #[programmatic_dependent_launch]
    mix_and_norm_early, { wait_for_the_kernel_before(); }, { let_the_next_kernel_start(); });

pub(crate) fn check(ctx: &Arc<CudaContext>, check: &mut Check) -> Result<(), Box<dyn Error>> {
    const ROWS: usize = 3;
    let stream = check.stream.clone();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;

    // Streams from 2^-31 to 2, a norm from 2^-7 to 2, and weights of both signs. The last row is all zeros.
    let ranged = |bits: Vec<u16>, low: u16, span: u16| -> Vec<u16> {
        bits.iter().map(|it| (it & 0x807F) | (low + (it >> 7 & 0xFF) % span) << 7).collect()
    };
    let mut streams = ranged(check.halves(ROWS * 4 * HIDDEN), 96, 32);
    streams[2 * 4 * HIDDEN..].fill(0);
    let mut norm = ranged(check.halves(HIDDEN), 120, 8);
    let mut weights: Vec<f32> = check.words(ROWS * 4).iter().map(|it| *it as i32 as f32 / i32::MAX as f32).collect();
    // Rounding to bf16 hides nearly every other order of a sum. So in parts of the second row two terms cancel, and
    // what remains is the error of the one product that is rounded: its sign, or a zero, shows the order.
    (weights[5], weights[7]) = (-weights[4], -weights[6]);
    for at in 0..3072 {
        let place = |stream: usize| (4 + stream) * HIDDEN + at;
        let (from, to, zeros) = [(0, 1, 2..4), (2, 3, 0..2), (3, 3, 0..3)][at / 1024].clone();
        streams[place(to)] = streams[place(from)];
        zeros.for_each(|stream| streams[place(stream)] = 0);
    }
    // The order of the norm's two products shows for a few pairs of values, and only with about one scale in sixteen.
    // So the first row's weight changes until a norm shows it.
    let mut shown = false;
    while !shown {
        weights[0] *= 0.99;
        let (row, scale_by) = mixed(&streams[..4 * HIDDEN], &weights[..4], 1e-6);
        for (norm, value) in norm.iter_mut().zip(row.into_iter().map(float)) {
            let shows = |&it: &u16| bf16(float(it) * (value * scale_by)) != bf16(float(it) * value * scale_by);
            if let Some(it) = (*norm & 0xFF80..=*norm | 0x7F).find(shows) {
                (*norm, shown) = (it, true);
            }
        }
    }
    let packed = |halves: &[u16]| -> Vec<u128> {
        halves.chunks(8).map(|it| it.iter().rev().fold(0, |all, &half| all << 16 | half as u128)).collect()
    };
    let mix: Vec<u128> = weights.chunks(4).map(|row| join(&row.iter().map(|it| it.to_bits()).collect::<Vec<_>>())).collect();
    let on_streams = check.give("mix.streams", &packed(&streams))?;
    let on_mix = check.give("mix.weights", &mix)?;
    let on_norm = check.give("mix.norm", &norm)?;

    let (mut before, mut normed, mut codes, mut scales) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (row, weights) in streams.chunks(4 * HIDDEN).zip(weights.chunks(4)) {
        let (mixed, scale_by) = mixed(row, weights, 1e-6);
        let out: Vec<u16> =
            mixed.iter().zip(&norm).map(|(&value, &norm)| bf16(float(norm) * (float(value) * scale_by))).collect();
        for group in out.chunks(32) {
            let most = group.iter().fold(0.0f32, |most, &bits| most.max(float(bits).abs()));
            let scale = kernels::exponent(most.max(1e-4) * (1.0 / 448.0));
            codes.extend(group.iter().map(|&it| e4m3((float(it) * kernels::inverse(scale)).min(448.0).max(-448.0))));
            scales.push(scale as u8);
        }
        before.extend(mixed);
        normed.extend(out);
    }

    let shape = LaunchConfig1D::new(ROWS as u32, 256, 0);
    let mut out = DeviceBuffer::<u16>::zeroed(&stream, ROWS * HIDDEN)?;
    let mut on_codes = DeviceBuffer::<u8>::zeroed(&stream, ROWS * HIDDEN)?;
    let mut on_scales = DeviceBuffer::<u8>::zeroed(&stream, ROWS * 160)?;
    let launch = module.prepare_mix_norm_quantize(shape)?;
    module.mix_norm_quantize(
        &stream, &launch, &on_streams, &on_mix, &on_norm, &mut out, &mut on_codes, &mut on_scales, 1e-6,
    )?;
    check.same("mix.out", &out, &normed)?;
    check.same("mix.codes", &on_codes, &codes)?;
    check.same("mix.scales", &on_scales, &scales)?;

    let wide_norm = DeviceBuffer::from_host(&stream, &packed(&norm))?;
    let none = DeviceBuffer::<u128>::zeroed(&stream, 0)?;
    // SAFETY: as above.
    let last = unsafe { mix_and_norm::load(ctx) }?;
    let launch = last.prepare_mix_and_norm(shape)?;
    let mut out = DeviceBuffer::<u128>::zeroed(&stream, ROWS * 640)?;
    let mut on_before = DeviceBuffer::<u128>::zeroed(&stream, ROWS * 640)?;
    last.mix_and_norm(&stream, &launch, &on_streams, &on_mix, &wide_norm, &mut out, &mut on_before, 1e-6)?;
    check.same("mix.final", &out, &packed(&normed))?;
    check.same("mix.before", &on_before, &packed(&before))?;
    let mut nowhere = DeviceBuffer::<u128>::zeroed(&stream, 0)?;
    last.mix_and_norm(&stream, &launch, &on_streams, &on_mix, &none, &mut out, &mut nowhere, 1e-6)?;
    check.same("mix.plain", &out, &packed(&before))?;

    // Three rows of streams, the layer's output in f32 and in two bands of bf16, and weights of both signs.
    let floats = |check: &mut Check, count: usize| -> Vec<f32> {
        check.words(count).iter().map(|it| *it as i32 as f32 / i32::MAX as f32).collect()
    };
    let quads = |values: &[f32]| -> Vec<u128> {
        values.chunks(4).map(|it| join(&it.iter().map(|it| it.to_bits()).collect::<Vec<_>>())).collect()
    };
    let (mut post, mut matrix, mut wide) =
        (floats(check, ROWS * 4), floats(check, ROWS * 16), floats(check, ROWS * HIDDEN));
    for stream in 0..4 {
        matrix[20 + stream] = -matrix[16 + stream];
        matrix[28 + stream] = -matrix[24 + stream];
        post[4 + stream] = matrix[24 + stream];
    }
    for at in 2048..3072 {
        wide[HIDDEN + at] = float(streams[7 * HIDDEN + at]);
    }
    let rounded: Vec<u16> = wide.iter().map(|&it| bf16(it)).collect();
    let mut banded = vec![0u16; ROWS * HIDDEN];
    for (at, &value) in rounded.iter().enumerate() {
        let (row, at) = (at / HIDDEN, at % HIDDEN);
        banded[(at / 2560 * ROWS + row) * 2560 + at % 2560] = value;
    }
    let mut expected = vec![0u16; ROWS * 4 * HIDDEN];
    for (to, value) in expected.iter_mut().enumerate() {
        let (row, stream, at) = (to / (4 * HIDDEN), to / HIDDEN % 4, to % HIDDEN);
        let of = |from: usize| (matrix[row * 16 + from * 4 + stream], float(streams[(row * 4 + from) * HIDDEN + at]));
        let first = of(0).0.mul_add(of(0).1, of(1).0 * of(1).1);
        let all = of(3).0.mul_add(of(3).1, of(2).0.mul_add(of(2).1, first));
        *value = bf16(post[row * 4 + stream].mul_add(float(rounded[row * HIDDEN + at]), all));
    }
    let on_post = check.give("update.post", &quads(&post))?;
    let on_matrix = check.give("update.matrix", &quads(&matrix))?;
    let on_wide = check.give("update.wide", &quads(&wide))?;
    let on_bands = check.give("update.bands", &packed(&banded))?;
    let shape = LaunchConfig2D::new((3, ROWS as u32), (256, 1), 0);
    for (name, narrow, wide, bands) in [("update.of_wide", &none, &on_wide, 1), ("update.of_bands", &on_bands, &none, 2)] {
        let mut out = DeviceBuffer::<u128>::zeroed(&stream, ROWS * 4 * 640)?;
        let launch = module.prepare_update_streams(shape)?;
        module.update_streams(
            &stream, &launch, &on_streams, narrow, wide, &on_post, &on_matrix, &mut out, bands, 640 / bands,
        )?;
        check.same(name, &out, &packed(&expected))?;
    }

    // Five rows of numbers, plain and in each number of parts.
    const FEW: usize = 5;
    let factors = floats(check, 3);
    let offsets = floats(check, 24);
    let scales: Vec<f32> = floats(check, FEW).iter().map(|it| it.abs() + 0.5).collect();
    let on_factors = check.give("balance.factors", &factors)?;
    let on_offsets = check.give("balance.offsets", &offsets)?;
    let on_scales = check.give("balance.scales", &scales)?;
    let nothing = DeviceBuffer::<f32>::zeroed(&stream, 0)?;
    for parts in [0, 4, 8, 16, 40] {
        let mut given = floats(check, FEW * 24 * parts.max(1));
        // Two numbers whose parts, or whose sums of four, give 0 if added in pairs and 1 if added in a row.
        for (number, step) in [(0, 1), (1, 4)] {
            if parts >= 4 * step {
                given[number * parts..][..4 * step].fill(0.0);
                for (part, value) in [3e7, 1.0, -3e7, 1.0].into_iter().enumerate() {
                    given[number * parts + part * step] = value;
                }
            }
        }
        let sum = |given: &[f32]| -> f32 {
            let mut fours = given.chunks(4).map(|it| (it[0] + it[1]) + (it[2] + it[3]));
            match parts {
                0 => given[0],
                40 => fours.fold(0.0, |sum, it| sum + it),
                16 => {
                    let mut next = || fours.next().unwrap_or_default();
                    let (a, b) = (next() + next(), next() + next());
                    a + b
                }
                _ => fours.reduce(|sum, it| sum + it).unwrap_or_default(),
            }
        };
        let (mut before, mut after, mut matrix) = (Vec::new(), Vec::new(), Vec::new());
        for (row, given) in given.chunks(24 * parts.max(1)).enumerate() {
            let by = if parts == 0 { 1.0 } else { scales[row] };
            let numbers: Vec<f32> = given.chunks(parts.max(1)).map(|it| sum(it) * by).collect();
            let of = |at: usize| numbers[at].mul_add(factors[(at / 4).min(2)], offsets[at]);
            before.extend((0..4).map(|at| 1.0 / (1.0 + (-of(at)).exp()) + 1e-6));
            after.extend((4..8).map(|at| 2.0 / (1.0 + (-of(at)).exp())));
            let mut four: Vec<f32> = (8..24).map(of).collect();
            for line in four.chunks_mut(4) {
                let most = line.iter().fold(f32::MIN, |most, it| most.max(*it));
                line.iter_mut().for_each(|it| *it = (*it - most).exp());
                let sum: f32 = line.iter().sum();
                line.iter_mut().for_each(|it| *it = *it / sum + 1e-6);
            }
            for half in 1..40 {
                let (line, step) = if half % 2 == 0 { (4, 1) } else { (1, 4) };
                for first in (0..4).map(|it| it * line) {
                    let sum = (0..4).fold(0.0, |sum, it| sum + four[first + it * step]) + 1e-6;
                    (0..4).for_each(|it| four[first + it * step] /= sum);
                }
            }
            matrix.extend(four);
        }
        let name = format!("balance.{parts}");
        let on_given = if parts == 0 { check.give(&name, &given)? } else { DeviceBuffer::<f32>::zeroed(&stream, 0)? };
        let on_split = if parts == 0 { DeviceBuffer::<u128>::zeroed(&stream, 0)? } else { check.give(&name, &quads(&given))? };
        let (mut on_before, mut on_after) =
            (DeviceBuffer::<f32>::zeroed(&stream, FEW * 4)?, DeviceBuffer::<f32>::zeroed(&stream, FEW * 4)?);
        let mut on_matrix = DeviceBuffer::<f32>::zeroed(&stream, FEW * 16)?;
        module.balance_mixes(
            &stream,
            &module.prepare_balance_mixes(LaunchConfig1D::new(FEW as u32, 16, 0))?,
            &on_given,
            &on_split,
            if parts == 0 { &nothing } else { &on_scales },
            &on_factors,
            &on_offsets,
            &mut on_before,
            &mut on_after,
            &mut on_matrix,
            parts as u32,
        )?;
        check.near(&format!("{name}.before"), &on_before, &before, 1e-6)?;
        check.near(&format!("{name}.after"), &on_after, &after, 1e-6)?;
        check.near(&format!("{name}.matrix"), &on_matrix, &matrix, 1e-5)?;
    }
    Ok(())
}

