//! Small kernels of the embedding, the quantizers and the MoE router.
//!
//! The paths and lines are those of ds41-fast's src/runtime, at the commit in upstreams.json.

use crate::{Check, bf16, e4m3, float, join, of_e4m3};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D, LaunchConfig2D};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32};
use cuda_device::{SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp};
use std::error::Error;
use std::sync::Arc;

const HIDDEN: usize = 5120;
const EXPERTS: usize = 384;
/// Blocks that share the router's pairs.
const PARTS: usize = 48;

/// The nearest e2m1 value, ties to even. A macro, because the verifier models no call.
macro_rules! e2m1 {
    ($scaled:expr) => {{
        let scaled = ($scaled).min(6.0).max(-6.0);
        let size = scaled.abs();
        let near = if size <= 0.25 {
            0.0
        } else if size < 0.75 {
            0.5
        } else if size <= 1.25 {
            1.0
        } else if size < 1.75 {
            1.5
        } else if size <= 2.5 {
            2.0
        } else if size < 3.5 {
            3.0
        } else if size <= 5.0 {
            4.0
        } else {
            6.0
        };
        if scaled < 0.0 { -near } else { near }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// One over a ue8m0 scale. 254 and 255 both give the least normal value, as in the C++.
    #[inline(always)]
    pub fn inverse(scale: u32) -> f32 {
        f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23)
    }

    #[inline(always)]
    pub fn of_scale(scale: u32) -> f32 {
        f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
    }

    /// The largest magnitude in the warp. A NaN counts as zero.
    #[inline(always)]
    pub fn largest(value: f32) -> f32 {
        let bits = value.to_bits() & 0x7FFF_FFFF;
        f32::from_bits(warp::redux_sync_max_u32(u32::MAX, if bits > 0x7F80_0000 { 0 } else { bits }))
    }

    /// The exponent of the least power of two that is not below `raw`, for a positive `raw`.
    #[inline(always)]
    pub fn exponent(raw: f32) -> u32 {
        (raw.to_bits() + 0x7F_FFFF) >> 23
    }

    /// `rt_embed_mhc_init_kernel` (05_embed_mhc.cuh:8) without its two optional counters. The table is `wide` or
    /// `narrow`, and the other is empty. The grid is 20 x 4 rows, a stream to a block, where the C++ writes the
    /// four streams from one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 20480 * tokens.len(), mix.len() == 4 * tokens.len(),
    ))]
    #[verify(no_oob_idx(tokens, wide, narrow, streams, mix), disjoint_writes(streams, mix))]
    pub fn embed_tokens(
        tokens: &[u32], wide: &[f32], narrow: &[u16], streams: &mut [u16], mix: &mut [f32], vocabulary: u32,
    ) {
        let _ = launch;
        let stream = thread::blockIdx_y() as usize;
        let row = stream / 4;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= tokens.len() || d >= HIDDEN {
            return;
        }
        if d == 0 {
            mix[stream] = if stream % 4 == 0 { 1.0 } else { 0.0 };
        }
        let token = tokens[row];
        let of = if token < vocabulary { token as usize } else { 0 } * HIDDEN + d;
        let value = if of < wide.len() {
            wide[of]
        } else if of < narrow.len() {
            convert::bf16_to_f32(narrow[of])
        } else {
            0.0
        };
        streams[stream * HIDDEN + d] = convert::f32_to_bf16_rne(value);
    }

    /// `rt_mhc_rsqrt_kernel` (05_embed_mhc.cuh:73): one over the root mean square of a row's four streams, summed in
    /// the order of the C++. A square of a bf16 value is exact in f64, so contraction can't change the sum.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scales.len(),
    ))]
    #[verify(no_oob_idx(streams, scales, SUMS), no_data_race(SUMS), disjoint_writes(scales), uniform_barriers)]
    pub fn inverse_rms(streams: &[u128], scales: &mut [f32], epsilon: f32) {
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= scales.len() {
            return;
        }
        let mut sum = 0.0f64;
        let mut step = 0usize;
        while step < 10 {
            let words = streams[row * 2560 + step * 256 + lane];
            let (a, b) = convert::cvt_f32x2_bf16x2(words as u32);
            sum += a as f64 * a as f64 + b as f64 * b as f64;
            let (a, b) = convert::cvt_f32x2_bf16x2((words >> 32) as u32);
            sum += a as f64 * a as f64 + b as f64 * b as f64;
            let (a, b) = convert::cvt_f32x2_bf16x2((words >> 64) as u32);
            sum += a as f64 * a as f64 + b as f64 * b as f64;
            let (a, b) = convert::cvt_f32x2_bf16x2((words >> 96) as u32);
            sum += a as f64 * a as f64 + b as f64 * b as f64;
            step += 1;
        }
        sum += warp::shuffle_down_f64(sum, 16);
        sum += warp::shuffle_down_f64(sum, 8);
        sum += warp::shuffle_down_f64(sum, 4);
        sum += warp::shuffle_down_f64(sum, 2);
        sum += warp::shuffle_down_f64(sum, 1);
        if lane % 32 == 0 {
            SUMS[lane / 32] = sum;
        }
        thread::sync_threads();
        if lane == 0 {
            let total = SUMS[0] + SUMS[1] + SUMS[2] + SUMS[3] + SUMS[4] + SUMS[5] + SUMS[6] + SUMS[7];
            scales[row] = (1.0 / (total / 20480.0 + epsilon as f64).sqrt()) as f32;
        }
    }

    /// `rt_glp_rsqrt_final_kernel` (05b_glp_fused.cuh): one over the root mean square of a row whose eight partial sums
    /// other kernels wrote.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (sums.len() == 8 * scales.len()))]
    #[verify(no_oob_idx(sums, scales), disjoint_writes(scales), writes_all_elems(scales))]
    pub fn last_scale(sums: &[f64], scales: &mut [f32], epsilon: f32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row < scales.len() {
            let at = row * 8;
            let total = sums[at] + sums[at + 1] + sums[at + 2] + sums[at + 3] + sums[at + 4] + sums[at + 5] + sums[at + 6] + sums[at + 7];
            scales[row] = (1.0 / (total / 20480.0 + epsilon as f64).sqrt()) as f32;
        }
    }

    /// `rt_mhc_project_kernel` (05_embed_mhc.cuh) for weights of f32: the 24 mixes of a row's four streams, over their
    /// root mean square. The C++ halves the 256 sums in shared memory until one is left, with a barrier for each step.
    /// Here each warp adds the sums of a lane in the same order, and shuffles do the rest. So one barrier is enough,
    /// and all rounding is the same. A product of a bf16 and an f32 value is exact in f64.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 20480 * rows, weights.len() == 491520, mixes.len() == 24 * rows,
    ))]
    #[verify(no_oob_idx(streams, weights, mixes, SQUARES), no_data_race(SQUARES), disjoint_writes(mixes), uniform_barriers)]
    pub fn project(streams: &[u16], weights: &[f32], mixes: &mut [f32], rows: u32, epsilon: f32) {
        static mut SQUARES: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let mut sum = 0.0f64;
        let mut step = 0usize;
        while step < 80 {
            let value = convert::bf16_to_f32(streams[row * 20480 + step * 256 + thread]) as f64;
            sum += value * value;
            step += 1;
        }
        SQUARES[thread] = sum;
        thread::sync_threads();
        let lane = thread % 32;
        let even = (SQUARES[lane] + SQUARES[128 + lane]) + (SQUARES[64 + lane] + SQUARES[192 + lane]);
        let odd = (SQUARES[32 + lane] + SQUARES[160 + lane]) + (SQUARES[96 + lane] + SQUARES[224 + lane]);
        let mut total = even + odd;
        total += warp::shuffle_down_f64(total, 16);
        total += warp::shuffle_down_f64(total, 8);
        total += warp::shuffle_down_f64(total, 4);
        total += warp::shuffle_down_f64(total, 2);
        total += warp::shuffle_down_f64(total, 1);
        let scale = (1.0 / (total / 20480.0 + epsilon as f64).sqrt()) as f32;
        let warp = thread / 32;
        let mut turn = 0usize;
        while turn < 3 {
            let mix = turn * 8 + warp;
            let mut dot = 0.0f64;
            let mut step = 0usize;
            while step < 640 {
                let at = step * 32 + lane;
                dot += convert::bf16_to_f32(streams[row * 20480 + at]) as f64 * weights[mix * 20480 + at] as f64;
                step += 1;
            }
            dot += warp::shuffle_down_f64(dot, 16);
            dot += warp::shuffle_down_f64(dot, 8);
            dot += warp::shuffle_down_f64(dot, 4);
            dot += warp::shuffle_down_f64(dot, 2);
            dot += warp::shuffle_down_f64(dot, 1);
            if lane == 0 {
                mixes[row * 24 + mix] = dot as f32 * scale;
            }
            turn += 1;
        }
    }

    /// `rt_vision_inject_mhc_kernel` (05_embed_mhc.cuh): the rows of an image go into all four streams. `sources` has
    /// for each row of the chunk which row of the image it gets, or a number past the last one. The C++ has the list the
    /// other way round, from the image's rows to the chunk's, and trusts it to name no row twice. Here no list can make two
    /// blocks write the same row. With `checked`, nothing is written unless `record` says that the image `number` has
    /// arrived whole. A kernel before this one on the same stream wrote it, so no fence is needed.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 20480 * sources.len(), record.len() == 4,
    ))]
    #[verify(no_oob_idx(sources, image, record, streams), disjoint_writes(streams))]
    pub fn place_image(
        sources: &[u32], image: &[u16], record: &[u32], streams: &mut [u16], checked: u32, number: u32,
    ) {
        let _ = launch;
        let stream = thread::blockIdx_y() as usize;
        let row = stream / 4;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= sources.len() || d >= HIDDEN {
            return;
        }
        let arrived = number != 0 && record[0] == number && record[1] == number && record[2] == 1;
        if checked != 0 && !arrived {
            return;
        }
        let of = sources[row] as usize * HIDDEN + d;
        if of < image.len() {
            streams[stream * HIDDEN + d] = image[of];
        }
    }

    /// `rt_act_quant_dequant_fp8_inplace_kernel` (06_norm_rope_quant.cuh:339).
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (values.len() == 32 * blocks))]
    #[verify(no_oob_idx(values), disjoint_writes(values), uniform_barriers)]
    pub fn round_to_fp8(values: &mut [u16], blocks: u32) {
        let _ = (launch, blocks);
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        let bits = if at < values.len() { values[at] } else { 0 };
        let value = convert::bf16_to_f32(bits);
        let scale = exponent(largest(value).max(1e-4) * (1.0 / 448.0));
        let scaled = (value * inverse(scale)).min(448.0).max(-448.0);
        let code = convert::cvt_rn_satfinite_e4m3x2_f32(scaled, scaled) as u16;
        let (value, _) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(code));
        let rounded = convert::f32_to_bf16_rne(value * of_scale(scale));
        if at < values.len() {
            values[at] = rounded;
        }
    }

    /// `rt_fp4_quant_dequant_ue8m0_inplace_kernel` (06_norm_rope_quant.cuh:368).
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (values.len() == 32 * blocks))]
    #[verify(no_oob_idx(values), disjoint_writes(values), uniform_barriers)]
    pub fn round_to_fp4(values: &mut [u16], blocks: u32) {
        let _ = (launch, blocks);
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        let bits = if at < values.len() { values[at] } else { 0 };
        let value = convert::bf16_to_f32(bits);
        let least = 6.0 * f32::from_bits(1 << 23);
        let scale = exponent(largest(value).max(least) * (1.0 / 6.0));
        let rounded = convert::f32_to_bf16_rne(e2m1!(value * inverse(scale)) * of_scale(scale));
        if at < values.len() {
            values[at] = rounded;
        }
    }

    /// `rt_tetris_pack_eids_kernel` (12_moe_router_csr.cuh:44).
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (experts.len() == packed.len()))]
    #[verify(no_oob_idx(experts, packed), disjoint_writes(packed), writes_all_elems(packed))]
    pub fn pack_expert_ids(experts: &[u32], packed: &mut [u16]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        if at < packed.len() {
            let expert = experts[at];
            packed[at] = if expert < EXPERTS as u32 { expert as u16 } else { u16::MAX };
        }
    }

    /// `rt_moe_pack_csr_hist_kernel` (12_moe_router_csr.cuh:931): 48 blocks, each counting the experts in its share
    /// of the pairs. The host passes the share, and `requires` holds it to the C++ kernel's quotient.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        counts.len() == 18432, 48 * share >= experts.len(), 48 * share < experts.len() + 48,
    ))]
    #[verify(no_oob_idx(experts, counts, LOCAL), no_data_race(LOCAL), disjoint_writes(counts), uniform_barriers)]
    pub fn count_experts(experts: &[u32], counts: &mut [u32], share: u32) {
        static mut LOCAL: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if part >= PARTS {
            return;
        }
        LOCAL[lane].store(0, Relaxed);
        if lane < 128 {
            LOCAL[256 + lane].store(0, Relaxed);
        }
        thread::sync_threads();
        let first = part * share as usize;
        let past = first + share as usize;
        let mut at = first + lane;
        let mut more = at < past;
        while more {
            if at < experts.len() {
                let expert = experts[at] as usize;
                if expert < EXPERTS {
                    LOCAL[expert].fetch_add(1, Relaxed);
                }
            }
            at += 256;
            more = at < past;
        }
        thread::sync_threads();
        let mut half = 0usize;
        while half < 2 {
            let expert = half * 256 + lane;
            if expert < EXPERTS {
                counts[part * EXPERTS + expert] = LOCAL[expert].load(Relaxed);
            }
            half += 1;
        }
    }

    /// `rt_moe_pack_csr_scan_kernel` (12_moe_router_csr.cuh:955): one block of a thread to an expert turns the counts
    /// into each part's first place, and lists the active experts and their tiles. The C++ trusts the tile
    /// lists to be long enough. This stops writing at their end.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        counts.len() == 18432, active.len() == 384, starts.len() == 385, actives.len() == 1,
        tile_first.len() == tile_expert.len(), tiles.len() == 1,
    ))]
    #[verify(
        no_oob_idx(counts, active, starts, actives, tile_expert, tile_first, tiles, TOTAL, BASE),
        no_data_race(TOTAL, BASE), uniform_barriers,
        disjoint_writes(counts, active, starts, actives, tile_expert, tile_first, tiles),
    )]
    pub fn place_experts(
        counts: &mut [u32], active: &mut [u32], starts: &mut [u32], actives: &mut [u32],
        tile_expert: &mut [u32], tile_first: &mut [u32], tiles: &mut [u32], tile: u32,
    ) {
        static mut TOTAL: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        static mut BASE: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        let _ = launch;
        let lane = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let mut total = 0u32;
        let mut part = 0usize;
        while part < PARTS {
            total = total.wrapping_add(counts[part * EXPERTS + lane]);
            part += 1;
        }
        TOTAL[lane] = total;
        thread::sync_threads();
        if lane == 0 {
            let mut found = 0usize;
            let mut start = 0u32;
            let mut expert = 0usize;
            starts[0] = 0;
            while expert < EXPERTS {
                let count = TOTAL[expert];
                BASE[expert] = start;
                if count > 0 && found < EXPERTS {
                    active[found] = expert as u32;
                    start = start.wrapping_add(count);
                    found += 1;
                    starts[found] = start;
                }
                expert += 1;
            }
            let mut rest = found;
            while rest < EXPERTS {
                active[rest] = 0;
                starts[rest + 1] = start;
                rest += 1;
            }
            actives[0] = found as u32;
            if tile > 0 && tile_expert.len() > 0 {
                let mut made = 0usize;
                let mut index = 0usize;
                while index < found && index < EXPERTS {
                    let count = starts[index + 1].wrapping_sub(starts[index]);
                    let mut first = 0u32;
                    while first < count {
                        if made < tile_expert.len() {
                            tile_expert[made] = index as u32;
                            tile_first[made] = first;
                        }
                        made += 1;
                        first = first.wrapping_add(tile);
                    }
                    index += 1;
                }
                tiles[0] = made as u32;
            }
        }
        thread::sync_threads();
        let mut next = BASE[lane];
        let mut part = 0usize;
        while part < PARTS {
            let count = counts[part * EXPERTS + lane];
            counts[part * EXPERTS + lane] = next;
            next = next.wrapping_add(count);
            part += 1;
        }
    }
}

/// The nearest e2m1 value of one from -6 to 6, and of two as near the one whose code is even.
fn e2m1(value: f32) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let size = value.abs();
    let mut best = 0;
    for code in 1..8 {
        let (old, new) = ((size - VALUES[best]).abs(), (size - VALUES[code]).abs());
        if new < old || (new == old && code % 2 == 0) {
            best = code;
        }
    }
    if value < 0.0 { -VALUES[best] } else { VALUES[best] }
}

/// Runs each kernel on random inputs, and compares its output with plain loops on the CPU.
pub(crate) fn check(ctx: &Arc<CudaContext>, check: &mut Check) -> Result<(), Box<dyn Error>> {
    let stream = ctx.default_stream();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;

    // Seven tokens of a vocabulary of 11. The two outside it become the first.
    let tokens = [3u32, 10, 11, 0, u32::MAX, 7, 3];
    let wide: Vec<f32> = check.words(11 * HIDDEN).iter().map(|bits| f32::from_bits(bits & 0xBFFF_FFFF)).collect();
    let narrow: Vec<u16> = check.halves(11 * HIDDEN).iter().map(|bits| bits & 0xBFFF).collect();
    let on_tokens = check.give("embed.tokens", &tokens)?;
    let on_wide = check.give("embed.wide", &wide)?;
    let on_narrow = check.give("embed.narrow", &narrow)?;
    let launch = module.prepare_embed_tokens(LaunchConfig2D::new((20, 28), (256, 1), 0))?;
    let rows: Vec<usize> = tokens.iter().map(|&token| if token < 11 { token as usize } else { 0 }).collect();
    for name in ["wide", "narrow"] {
        let mut streams = DeviceBuffer::<u16>::zeroed(&stream, 7 * 4 * HIDDEN)?;
        let mut mix = DeviceBuffer::<f32>::zeroed(&stream, 28)?;
        let (no_wide, no_narrow) = (DeviceBuffer::zeroed(&stream, 0)?, DeviceBuffer::zeroed(&stream, 0)?);
        let is_wide = name == "wide";
        let (from_wide, from_narrow) = if is_wide { (&on_wide, &no_narrow) } else { (&no_wide, &on_narrow) };
        module.embed_tokens(&stream, &launch, &on_tokens, from_wide, from_narrow, &mut streams, &mut mix, 11)?;
        let expected: Vec<u16> = (0..7 * 4 * HIDDEN)
            .map(|at| {
                let of = rows[at / (4 * HIDDEN)] * HIDDEN + at % HIDDEN;
                if is_wide { bf16(wide[of]) } else { narrow[of] }
            })
            .collect();
        check.same(&format!("embed.{name}.streams"), &streams, &expected)?;
        check.same(&format!("embed.{name}.mix"), &mix, &[1.0, 0.0, 0.0, 0.0].repeat(7))?;
    }

    // Values from 2^-63 to 2, and the sum in the kernel's order: lanes, then warps, then the block.
    let words: Vec<u32> = check.words(3 * 10240).iter().map(|bits| (bits & 0x9FFF_9FFF) + 0x2000_2000).collect();
    let quads: Vec<u128> = words.chunks(4).map(join).collect();
    let mut scales = DeviceBuffer::<f32>::zeroed(&stream, 3)?;
    let launch = module.prepare_inverse_rms(LaunchConfig1D::new(3, 256, 0))?;
    module.inverse_rms(&stream, &launch, &check.give("rms.streams", &quads)?, &mut scales, 1e-6)?;
    let square = |bits: u32| (float(bits as u16) as f64).powi(2) + (float((bits >> 16) as u16) as f64).powi(2);
    let expected: Vec<f32> = words
        .chunks(10240)
        .map(|row| {
            let mut sums = [0.0f64; 256];
            row.iter().enumerate().for_each(|(at, &bits)| sums[at / 4 % 256] += square(bits));
            for warp in sums.chunks_mut(32) {
                for off in [16, 8, 4, 2, 1] {
                    (0..off).for_each(|lane| warp[lane] += warp[lane + off]);
                }
            }
            let total = (1..8).fold(sums[0], |total, warp| total + sums[warp * 32]);
            (1.0 / (total / 20480.0 + 1e-6f32 as f64).sqrt()) as f32
        })
        .collect();
    check.same("rms.scales", &scales, &expected)?;

    // 300 rows of partial sums, so that the second block is not full.
    let sums: Vec<f64> = check.words(2400).iter().map(|&bits| bits as f64 / 65536.0).collect();
    let mut scales = DeviceBuffer::<f32>::zeroed(&stream, 300)?;
    let launch = module.prepare_last_scale(LaunchConfig1D::new(2, 256, 0))?;
    module.last_scale(&stream, &launch, &check.give("last.sums", &sums)?, &mut scales, 1e-6)?;
    let expected: Vec<f32> = sums
        .chunks(8)
        .map(|row| (1.0 / (row[1..].iter().fold(row[0], |total, sum| total + sum) / 20480.0 + 1e-6f32 as f64).sqrt()) as f32)
        .collect();
    check.same("last.scales", &scales, &expected)?;

    // Values as above, and weights from 2^-32 to 2. The reference halves the sums as the C++ does.
    let values: Vec<u16> = words[..20480].iter().map(|&bits| bits as u16).collect();
    let weights: Vec<f32> =
        check.words(24 * 20480).iter().map(|bits| f32::from_bits((bits & 0x8FFF_FFFF) + 0x3000_0000)).collect();
    let mut mixes = DeviceBuffer::<f32>::zeroed(&stream, 48)?;
    let launch = module.prepare_project(LaunchConfig1D::new(2, 256, 0))?;
    let (on_values, on_weights) = (check.give("project.streams", &[&values[..], &values[..]].concat())?, check.give("project.weights", &weights)?);
    module.project(&stream, &launch, &on_values, &on_weights, &mut mixes, 2, 1e-6)?;
    let halve = |sums: &mut [f64]| {
        let mut half = sums.len() / 2;
        while half > 0 {
            (0..half).for_each(|at| sums[at] += sums[at + half]);
            half /= 2;
        }
        sums[0]
    };
    let mut squares = [0.0f64; 256];
    values.iter().enumerate().for_each(|(at, &bits)| squares[at % 256] += (float(bits) as f64).powi(2));
    let scale = (1.0 / (halve(&mut squares) / 20480.0 + 1e-6f32 as f64).sqrt()) as f32;
    let expected: Vec<f32> = weights
        .chunks(20480)
        .map(|weights| {
            let mut dots = [0.0f64; 32];
            values.iter().zip(weights).enumerate().for_each(|(at, (&bits, &weight))| dots[at % 32] += float(bits) as f64 * weight as f64);
            halve(&mut dots) as f32 * scale
        })
        .collect();
    check.same("project.mixes", &mixes, &expected.repeat(2))?;

    // An image of three rows for a chunk of six, whose second and fifth row are text. Then a record of another image.
    let image = check.halves(3 * HIDDEN);
    let sources = [2u32, u32::MAX, 0, 1, 3, 2];
    let before = check.halves(6 * 4 * HIDDEN);
    let (on_image, on_sources) = (check.give("image.rows", &image)?, check.give("image.sources", &sources)?);
    let launch = module.prepare_place_image(LaunchConfig2D::new((20, 24), (256, 1), 0))?;
    for (name, record, checked) in [("any", [0u32, 0, 0, 0], 0), ("whole", [9, 9, 1, 0], 1), ("other", [9, 8, 1, 0], 1), ("failed", [9, 9, 2, 0], 1)] {
        let mut streams = check.give("image.before", &before)?;
        let on_record = check.give(&format!("image.{name}.record"), &record)?;
        module.place_image(&stream, &launch, &on_sources, &on_image, &on_record, &mut streams, checked, 9)?;
        let is_there = name == "any" || name == "whole";
        let expected: Vec<u16> = (0..before.len())
            .map(|at| {
                let source = sources[at / (4 * HIDDEN)] as usize;
                if is_there && source < 3 { image[source * HIDDEN + at % HIDDEN] } else { before[at] }
            })
            .collect();
        check.same(&format!("image.{name}.streams"), &streams, &expected)?;
    }

    // 37 groups of 32, so that the last block is not full, each with a range of its own.
    let mut values: Vec<u16> = check.halves(37 * 32);
    for (at, bits) in values.iter_mut().enumerate() {
        *bits = (*bits & 0x81FF) + ((at as u16 / 32 * 13 % 240) << 7) + 0x80;
    }
    values[5 * 32..6 * 32].fill(0x8000);
    values[7] = 0x8000;
    let mut fp8 = check.give("round.values", &values)?;
    let groups = |amax: f32, each: &dyn Fn(f32, u32) -> f32, least: f32| -> Vec<u16> {
        let group = |group: &[u16]| {
            let most = group.iter().fold(0.0f32, |most, &bits| most.max(float(bits).abs()));
            let scale = kernels::exponent(most.max(least) * (1.0 / amax));
            group.iter().map(|&bits| bf16(each(float(bits), scale))).collect::<Vec<u16>>()
        };
        values.chunks(32).flat_map(group).collect()
    };
    let shape = LaunchConfig1D::new(10, 128, 0);
    module.round_to_fp8(&stream, &module.prepare_round_to_fp8(shape)?, &mut fp8, 37)?;
    let to_fp8 = |value: f32, scale: u32| {
        of_e4m3(e4m3((value * kernels::inverse(scale)).min(448.0).max(-448.0))) * kernels::of_scale(scale)
    };
    check.same("round.fp8", &fp8, &groups(448.0, &to_fp8, 1e-4))?;
    let mut fp4 = DeviceBuffer::from_host(&stream, &values)?;
    module.round_to_fp4(&stream, &module.prepare_round_to_fp4(shape)?, &mut fp4, 37)?;
    let to_fp4 = |value: f32, scale: u32| {
        e2m1((value * kernels::inverse(scale)).min(6.0).max(-6.0)) * kernels::of_scale(scale)
    };
    check.same("round.fp4", &fp4, &groups(6.0, &to_fp4, 6.0 * f32::MIN_POSITIVE))?;

    // 5000 pairs, some of them for no expert, through the three steps from counts to tiles.
    let experts: Vec<u32> = check.words(5000).iter().map(|bits| (bits % 390).wrapping_sub(3)).collect();
    let on_experts = check.give("route.experts", &experts)?;
    let mut packed = DeviceBuffer::<u16>::zeroed(&stream, 5000)?;
    let launch = module.prepare_pack_expert_ids(LaunchConfig1D::new(40, 128, 0))?;
    module.pack_expert_ids(&stream, &launch, &on_experts, &mut packed)?;
    let expected: Vec<u16> = experts.iter().map(|&it| if it < 384 { it as u16 } else { u16::MAX }).collect();
    check.same("route.packed", &packed, &expected)?;

    let share = 5000usize.div_ceil(PARTS);
    let mut on_counts = DeviceBuffer::<u32>::zeroed(&stream, PARTS * EXPERTS)?;
    let launch = module.prepare_count_experts(LaunchConfig1D::new(PARTS as u32, 256, 0))?;
    module.count_experts(&stream, &launch, &on_experts, &mut on_counts, share as u32)?;
    let mut counts = vec![0u32; PARTS * EXPERTS];
    for (at, &expert) in experts.iter().enumerate().filter(|(_, expert)| **expert < 384) {
        counts[at / share * EXPERTS + expert as usize] += 1;
    }
    check.same("route.counts", &on_counts, &counts)?;

    let mut active = DeviceBuffer::<u32>::zeroed(&stream, EXPERTS)?;
    let mut starts = DeviceBuffer::<u32>::zeroed(&stream, EXPERTS + 1)?;
    let (mut actives, mut tiles) = (DeviceBuffer::<u32>::zeroed(&stream, 1)?, DeviceBuffer::<u32>::zeroed(&stream, 1)?);
    let mut tile_expert = DeviceBuffer::<u32>::zeroed(&stream, 2048)?;
    let mut tile_first = DeviceBuffer::<u32>::zeroed(&stream, 2048)?;
    module.place_experts(
        &stream,
        &module.prepare_place_experts(LaunchConfig1D::new(1, 384, 0))?,
        &mut on_counts,
        &mut active,
        &mut starts,
        &mut actives,
        &mut tile_expert,
        &mut tile_first,
        &mut tiles,
        5,
    )?;
    let (mut is_active, mut start_of, mut start) = (Vec::new(), vec![0u32], 0u32);
    let (mut expert_of, mut first_of) = (Vec::new(), Vec::new());
    for expert in 0..EXPERTS {
        let first = start;
        for part in 0..PARTS {
            let count = std::mem::replace(&mut counts[part * EXPERTS + expert], start);
            start += count;
        }
        if start > first {
            for tile in (0..start - first).step_by(5) {
                expert_of.push(is_active.len() as u32);
                first_of.push(tile);
            }
            is_active.push(expert as u32);
            start_of.push(start);
        }
    }
    let (found, made) = (is_active.len() as u32, expert_of.len() as u32);
    is_active.resize(EXPERTS, 0);
    start_of.resize(EXPERTS + 1, start);
    expert_of.resize(2048, 0);
    first_of.resize(2048, 0);
    check.same("route.places", &on_counts, &counts)?;
    check.same("route.active", &active, &is_active)?;
    check.same("route.starts", &starts, &start_of)?;
    check.same("route.actives", &actives, &[found])?;
    check.same("route.tile_expert", &tile_expert, &expert_of)?;
    check.same("route.tile_first", &tile_first, &first_of)?;
    check.same("route.tiles", &tiles, &[made])
}
