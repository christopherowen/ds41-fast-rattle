//! What the drafter does with its logits: their scales, the Markov head's part, the confidence, and the two best
//! tokens for a fork. The paths and lines are those of ds41-fast.

use crate::parts::product_f64;
use cuda_core::DeviceCopy;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, HIDDEN, put};

/// `DeviceProposalScales`: the scales of the head's two parts.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Scales {
    pub base: f32,
    pub markov: f32,
}

/// `DsparkTop8Out` (include/ds41_gumbel_top8_switch.hpp:800), of which a kernel here needs only the first two.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Choice {
    pub token: i32,
    pub fork_token: i32,
    pub others: [u32; 10],
}

/// `ForkLocalTop2` (src/runtime/18_dspark_kernels.cuh:1084): a rank's two best tokens by score and by logit.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Best {
    pub scores: [f64; 2],
    pub logits: [f64; 2],
    pub most: f64,
    pub sum: f64,
    pub tokens: [i32; 2],
    pub plain_tokens: [i32; 2],
}

/// Multiplies each logit by a scale. All threads of the grid take turns.
macro_rules! scale_all {
    ($logits:ident, $scale:expr) => {{
        let scale: f32 = $scale;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let stride = thread::gridDim_x() as usize * 256;
        while at < $logits.len() {
            unsafe { *$logits.get_unchecked_mut(at) *= scale };
            at += stride;
        }
    }};
}

/// Adds the product of the last token's embedding and a token's row of the Markov head to the token's logit. A warp has
/// one token.
macro_rules! add_markov {
    (
        $logits:ident, $tokens:ident, $embeddings:ident, $narrow_embeddings:ident, $rows:ident, $narrow_rows:ident,
        $depths:ident, $step:ident, $vocabulary:ident, $first:ident, $width:ident, $scales:expr
    ) => {{
        let draft = thread::blockIdx_y() as usize;
        let token = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
        let width = $width as usize;
        if draft >= $tokens.len() || token >= $vocabulary as usize || width == 0 {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let last = $tokens[draft];
        let row = ($first as usize + token) * width;
        let from = last as u32 as usize * width;
        let known = last >= 0 && from < $embeddings.len() + $narrow_embeddings.len();
        let mut sum = 0.0f32;
        if known && row < $rows.len() + $narrow_rows.len() {
            let mut at = lane;
            while at < width {
                let weight = dense!($embeddings, $narrow_embeddings, from + at);
                sum = weight.mul_add(dense!($rows, $narrow_rows, row + at), sum);
                at += 32;
            }
            sum = warp_sum_down!(sum);
        }
        if lane == 0 {
            let scales: Scales = $scales;
            let at = (draft * $depths as usize + $step as usize) * $vocabulary as usize + token;
            assert!(at < $logits.len());
            let logit = unsafe { $logits.get_unchecked_mut(at) };
            *logit = if scales.base == 1.0 && scales.markov == 1.0 {
                *logit + sum
            } else {
                logit.mul_add(scales.base, sum * scales.markov)
            };
        }
    }};
}

/// Puts a value and its token into the two best, if they belong there. A smaller token wins a tie.
#[inline(always)]
fn push(value: f64, token: i32, values: &mut [f64; 2], tokens: &mut [i32; 2]) {
    if tokens[0] < 0 || value > values[0] || (value == values[0] && token < tokens[0]) {
        *values = [value, values[0]];
        *tokens = [token, tokens[0]];
    } else if tokens[1] < 0 || value > values[1] || (value == values[1] && token < tokens[1]) {
        values[1] = value;
        tokens[1] = token;
    }
}

/// A token's Gumbel noise in f64: `philox_verify_gumbel_f64` (include/ds41_block_verify.hpp:280) for a draft.
#[inline(always)]
fn noise(seed: u64, position: u64, token: u32) -> f64 {
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    let (mut c0, mut c1, mut c2, mut c3) = (token, position as u32, (position >> 32) as u32, 0x4453_3431u32);
    let mut round = 0u32;
    while round < 10 {
        let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
        (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
        round += 1;
    }
    let bits = ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1);
    let uniform = (bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0);
    -(-uniform.ln()).ln()
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_scale_f32_inplace_kernel` (src/runtime/18_dspark_kernels.cuh:1016).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn scale_logits(mut logits: DisjointSlice<f32>, scale: f32) {
        let _ = launch;
        scale_all!(logits, scale);
    }

    /// `rt_scale_f32_inplace_devscale_kernel` (src/runtime/18_dspark_kernels.cuh:1025): the same with a scale in the
    /// GPU's memory. An empty `scales` counts as one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn scale_logits_by(mut logits: DisjointSlice<f32>, scales: &[Scales]) {
        let _ = launch;
        let scale = if scales.is_empty() { 1.0 } else { scales[0].base };
        if scale == 1.0 {
            return;
        }
        scale_all!(logits, scale);
    }

    /// `rt_dspark_markov_add_kernel` (src/runtime/18_dspark_kernels.cuh:975): the Markov head's part of the logits of
    /// one depth. `first` is this rank's first row of the head. Each table is either wide or narrow, and the other is
    /// empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        logits.len() == depths * vocabulary * tokens.len(), step < depths, vocabulary <= 4 * grid.x,
        tokens.len() <= grid.y,
    ))]
    pub fn add_markov(
        mut logits: DisjointSlice<f32, Grid>, tokens: &[i32], embeddings: &[f32], narrow_embeddings: &[u16],
        rows: &[f32], narrow_rows: &[u16], depths: u32, step: u32, vocabulary: u32, first: u32, width: u32, base: f32,
        markov: f32,
    ) {
        let _ = launch;
        add_markov!(
            logits, tokens, embeddings, narrow_embeddings, rows, narrow_rows, depths, step, vocabulary, first, width,
            Scales { base, markov }
        );
    }

    /// `rt_dspark_markov_add_devscale_kernel` (src/runtime/18_dspark_kernels.cuh:1039): the same with the scales in the
    /// GPU's memory. An empty `scales` counts as ones.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        logits.len() == depths * vocabulary * tokens.len(), step < depths, vocabulary <= 4 * grid.x,
        tokens.len() <= grid.y,
    ))]
    pub fn add_markov_by(
        mut logits: DisjointSlice<f32, Grid>, tokens: &[i32], embeddings: &[f32], narrow_embeddings: &[u16],
        rows: &[f32], narrow_rows: &[u16], depths: u32, step: u32, vocabulary: u32, first: u32, width: u32,
        scales: &[Scales],
    ) {
        let _ = launch;
        add_markov!(
            logits, tokens, embeddings, narrow_embeddings, rows, narrow_rows, depths, step, vocabulary, first, width,
            if scales.is_empty() { Scales { base: 1.0, markov: 1.0 } } else { scales[0] }
        );
    }

    /// `rt_dspark_confidence_step_kernel` (src/runtime/18_dspark_kernels.cuh:1360): how likely the target is to accept
    /// the next token, from the drafter's state and the last token's embedding. The projection has weights for the
    /// state and then for the embedding, if it is that long. If `length` is 0, all tokens follow the same state.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        out.len() == tokens.len(), states.len() >= 5120 * length * tokens.len(), 5120 * step < states.len(),
        tokens.len() <= grid.x,
    ))]
    pub fn confidence(
        states: &[u16], tokens: &[i32], embeddings: &[f32], narrow_embeddings: &[u16], projection: &[f32],
        narrow_projection: &[u16], mut out: DisjointSlice<f32>, length: u32, step: u32, width: u32,
    ) {
        static mut SUMS: SharedArray<f32, 256> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        if draft >= tokens.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let row = (draft * length as usize + step as usize) * HIDDEN;
        let weights = projection.len() + narrow_projection.len();
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < HIDDEN.min(weights) {
            sum = convert::bf16_to_f32(states[row + at]).mul_add(dense!(projection, narrow_projection, at), sum);
            at += 256;
        }
        let (width, last) = (width as usize, tokens[draft]);
        let from = last as u32 as usize * width;
        if weights >= HIDDEN + width && last >= 0 && from < embeddings.len() + narrow_embeddings.len() {
            let mut at = thread;
            while at < width {
                let weight = dense!(projection, narrow_projection, HIDDEN + at);
                sum = dense!(embeddings, narrow_embeddings, from + at).mul_add(weight, sum);
                at += 256;
            }
        }
        let sum = unsafe { block_sum!(SUMS, sum, thread, warp::shuffle_down_f32, warp::shuffle_f32) };
        if thread == 0 {
            put!(out, draft, if sum.is_finite() { 1.0 / (1.0 + (-sum).exp()) } else { 0.5 });
        }
    }

    /// `rt_dspark_seed_y_kernel` (src/runtime/18_dspark_kernels.cuh:1347): starts a second history of the draft from
    /// the fork's token, with the first one's settings.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1))]
    pub fn start_second(
        root: &[Choice], mut tokens: DisjointSlice<i32>, mut seeds: DisjointSlice<u64>,
        mut positions: DisjointSlice<u64>, mut temperatures: DisjointSlice<f32>, mut top_ps: DisjointSlice<f32>,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        macro_rules! copy {
            ($($of:ident)+) => { $(
                assert!($of.len() > 1);
                unsafe { *$of.get_unchecked_mut(1) = *$of.get_unchecked_mut(0) };
            )+ };
        }
        put!(tokens, 1, if root[0].fork_token >= 0 { root[0].fork_token } else { root[0].token });
        copy!(seeds positions temperatures top_ps);
    }

    /// `rt_dspark_local_top2_lse_kernel` (src/runtime/18_dspark_kernels.cuh:1246): this rank's two best tokens of each
    /// depth, once by the noisy score that the draft was drawn with and once by the scaled logit, and the sum of the
    /// exponentials that a softmax needs.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == vocabulary * out.len(), out.len() <= grid.x,
    ))]
    pub fn best_two(
        logits: &[f32], mut out: DisjointSlice<Best>, vocabulary: u32, first_token: u32, seed: u64, position: u64,
        temperature: f64, coupling: f64,
    ) {
        static mut SCORES: SharedArray<[f64; 2], 256> = SharedArray::UNINIT;
        static mut SCALED: SharedArray<[f64; 2], 256> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<[i32; 2], 256> = SharedArray::UNINIT;
        static mut PLAIN_TOKENS: SharedArray<[i32; 2], 256> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        const LOWEST: f64 = -1e300;
        let _ = launch;
        let step = thread::blockIdx_x() as usize;
        if step >= out.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let vocabulary = vocabulary as usize;
        let row = &logits[step * vocabulary..(step + 1) * vocabulary];
        let greedy = !temperature.is_finite() || temperature <= 0.0 || !coupling.is_finite() || coupling <= 0.0;
        let coupling = if coupling > 1.0 { 1.0 } else { coupling };
        let by = if greedy { 1.0 } else { 1.0 / temperature };
        let coupled_by = if greedy { 1.0 } else { 1.0 / (temperature * coupling) };

        let (mut scores, mut tokens) = ([LOWEST; 2], [-1i32; 2]);
        let (mut scaled, mut plain_tokens) = ([LOWEST; 2], [-1i32; 2]);
        let mut at = thread;
        while at < vocabulary {
            let token = first_token + at as u32;
            let there = row[at].is_finite();
            let logit = row[at] as f64;
            push(if there { logit * coupled_by } else { LOWEST }, token as i32, &mut scaled, &mut plain_tokens);
            let mut score = if there { logit } else { LOWEST };
            if !greedy {
                let base = if there { product_f64(logit, by) } else { LOWEST };
                let noise = noise(seed, position.wrapping_add(step as u64), token);
                score = base + product_f64(coupling, noise);
            }
            push(score, token as i32, &mut scores, &mut tokens);
            at += 256;
        }
        unsafe {
            SCORES[thread] = scores;
            SCALED[thread] = scaled;
            TOKENS[thread] = tokens;
            PLAIN_TOKENS[thread] = plain_tokens;
        }
        thread::sync_threads();
        let mut off = 128usize;
        while off > 0 {
            if thread < off {
                let from = thread + off;
                let mut other = 0usize;
                while other < 2 {
                    unsafe {
                        if TOKENS[from][other] >= 0 {
                            push(SCORES[from][other], TOKENS[from][other], &mut scores, &mut tokens);
                        }
                        if PLAIN_TOKENS[from][other] >= 0 {
                            push(SCALED[from][other], PLAIN_TOKENS[from][other], &mut scaled, &mut plain_tokens);
                        }
                    }
                    other += 1;
                }
                unsafe {
                    SCORES[thread] = scores;
                    SCALED[thread] = scaled;
                    TOKENS[thread] = tokens;
                    PLAIN_TOKENS[thread] = plain_tokens;
                }
            }
            thread::sync_threads();
            off >>= 1;
        }
        let most = unsafe { SCALED[0][0] };
        let mut sum = 0.0f64;
        if most.is_finite() && most > -1e299 {
            let mut at = thread;
            while at < vocabulary {
                if row[at].is_finite() {
                    let below = product_f64(row[at] as f64, coupled_by) - most;
                    if below > -745.0 {
                        sum += below.exp();
                    }
                }
                at += 256;
            }
        }
        let sum = unsafe { block_sum!(SUMS, sum, thread, warp::shuffle_down_f64, warp::shuffle_f64) };
        if thread == 0 {
            put!(out, step, Best { scores, logits: scaled, most, sum, tokens, plain_tokens });
        }
    }
}
