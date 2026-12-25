//! Small kernels around the drafter's loop: keys for the fast weights, the prior from a request's own text, the scales
//! of the head's two parts, and the bridge from the certified verify's records to those of the block verify. The paths
//! and lines are those of ds41-fast.

use crate::parts::product;
use cuda_core::DeviceCopy;
use cuda_device::{
    DisjointSlice, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{HIDDEN, put};

/// The longest draft.
const DEPTHS: usize = 8;
/// Tokens that the prior looks back.
const LOOK_BACK: usize = 5;

/// `DevicePbCertR1Slot` (include/ds41_pb_cert_bv.hpp:454): bounds for what the block verify needs of a draft.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Bounds {
    pub length: i32,
    pub valid: i32,
    pub log_z_p_low: [f64; 8],
    pub log_z_p_high: [f64; 8],
    pub log_z_q: [f64; 8],
    pub log_p_low: [f64; 8],
    pub log_p_high: [f64; 8],
    pub log_q: [f64; 8],
    pub weight_low: [f64; 9],
    pub weight_high: [f64; 9],
    pub log_weight_low: [f64; 9],
    pub log_weight_high: [f64; 9],
    pub uniform: [f64; 9],
}

/// `DevicePbCertBvResult` (include/ds41_pb_cert_bv.hpp:470).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Verdict {
    pub accepted: i32,
    pub token: i32,
    pub proposed: i32,
    pub certified: i32,
    pub uncertain_depth: i32,
    pub only_bonus_uncertain: i32,
    pub gumbel_uncertain: i32,
    pub fork_token: i32,
}

/// `DeviceBlockVerifyR1Slot` (include/ds41_block_verify.hpp:1053).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Sums {
    pub log_z_p: [f64; 8],
    pub log_z_q: [f64; 8],
    pub log_p: [f64; 8],
    pub log_q: [f64; 8],
    pub weight: [f64; 9],
    pub log_weight: [f64; 9],
    pub uniform: [f64; 9],
    pub length: i32,
    pub accepted: i32,
}

/// `DeviceBlockVerifyResult` (include/ds41_block_verify.hpp:1065).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Outcome {
    pub accepted: i32,
    pub token: i32,
    pub proposed: i32,
    pub needs_fallback: i32,
    pub fork_token: i32,
    pub padding: i32,
    pub weight: [f64; 9],
    pub log_weight: [f64; 9],
    pub residual: [f64; 9],
}

/// `SoftPriorHashEntry` (include/ds41_oco_sam_hfd.hpp:563): what followed some tokens. A hash of zero is an empty
/// place.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Follower {
    pub hash: u64,
    pub token: i32,
    pub boost: f32,
}

/// `DeviceSamSoftPriorTable` (include/ds41_oco_sam_hfd.hpp:574): what a slot's own text says about the next token.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Prior {
    pub active: u32,
    pub longest: u32,
    pub tokens: [i32; 5],
    pub count: i32,
    pub first_token: i32,
    pub first_boost: f32,
    pub padding: i32,
    pub chain_after: [i32; 8],
    pub chain_token: [i32; 8],
    pub chain_boost: [f32; 8],
    pub followers: [Follower; 128],
}

#[inline(always)]
fn split_mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ x >> 31
}

/// Plus or minus one, as `det_rademacher_sign` (include/ds41_hfd_fastweights.hpp:324) has it.
#[inline(always)]
fn sign(salt: u64, at: usize) -> f32 {
    if split_mix(salt ^ at as u64) & 1 != 0 { 1.0 } else { -1.0 }
}

/// Zero for an infinity or a NaN.
#[inline(always)]
fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// The mean of two bounds.
#[inline(always)]
fn middle(low: f64, high: f64) -> f64 {
    0.5 * (low + high)
}

/// Keys for a rank of 16 or 32. The first `$rank` lanes of the warp work, and `$mask` has their bits.
macro_rules! fast_keys {
    ($name:ident, $rank:literal, $mask:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// The sum of the squares in the lanes that work.
            #[inline(always)]
            fn squares(value: f32) -> f32 {
                let mut sum = product(value, value);
                let mut step = 1u32;
                while step < $rank {
                    sum += warp::shuffle_xor_f32_sync($mask, sum, step);
                    step <<= 1;
                }
                sum
            }

            /// A row times random signs, folded to `$rank` numbers, mixed by a Hadamard matrix and normed. The flag is
            /// false if nothing is left to norm.
            #[inline(always)]
            fn project(row: &[u16], salt: u64, lane: usize) -> (f32, bool) {
                let mut value = 0.0f32;
                let mut at = lane;
                while at < row.len() {
                    value = sign(salt, at).mul_add(finite(convert::bf16_to_f32(row[at])), value);
                    at += $rank;
                }
                let mut step = 1u32;
                while step < $rank {
                    let other = warp::shuffle_xor_f32_sync($mask, value, step);
                    value = if lane as u32 & step != 0 { other - value } else { value + other };
                    step <<= 1;
                }
                let value = finite(value);
                let sum = squares(value);
                if sum.is_finite() && sum > 1e-12 { (value * (1.0 / sum.sqrt()), true) } else { (0.0, false) }
            }

            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
                tokens.len() * $rank == step_keys.len(), embeddings.len() == width * embeddings_count,
                tokens.len() <= grid.x,
            ))]
            pub fn $name(
                tokens: &[i32], embeddings: &[u16], states: &[u16], mut step_keys: DisjointSlice<f32>,
                mut keys: DisjointSlice<f32>, embeddings_count: u32, width: u32, first: u32, depths: u32, step: u32,
            ) {
                let _ = launch;
                let draft = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                if draft >= tokens.len() || lane >= $rank {
                    return;
                }
                let token = tokens[draft];
                let row = draft * depths as usize + step as usize;
                let (markov, has_markov) = if width > 0 && token >= 0 && (token as u32) < embeddings_count {
                    let from = token as usize * width as usize;
                    project(&embeddings[from..from + width as usize], 0x9E37_79B9_7F4A_7C15, lane)
                } else {
                    (0.0, false)
                };
                let (state, has_state) = if states.is_empty() {
                    (0.0, false)
                } else {
                    project(&states[row * HIDDEN..(row + 1) * HIDDEN], 0xBF58_476D_1CE4_E5B9, lane)
                };
                let mut key = 0.0f32;
                let mut found = has_markov || has_state;
                if has_markov && has_state {
                    let both = 0.6f32.mul_add(markov, 0.4 * state);
                    let sum = squares(both);
                    found = sum.is_finite() && sum > 1e-12;
                    if found {
                        key = both * (1.0 / sum.sqrt());
                    }
                } else if has_markov {
                    key = markov;
                } else if has_state {
                    key = state;
                }
                if !found {
                    // Random signs that only depend on the token.
                    let salt = 0x94D0_49BB_1331_11EB ^ (token as u32 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                    key = sign(salt, lane) * (1.0 / ($rank as f32).sqrt());
                }
                put!(step_keys, draft * $rank + lane, key);
                let to = (first as usize * depths as usize + row) * $rank + lane;
                if to < keys.len() {
                    put!(keys, to, key);
                }
            }
        }
    };
}
fast_keys!(fast_keys_16, 16, 0xFFFF);
fast_keys!(fast_keys_32, 32, 0xFFFF_FFFF);

/// Lets later threads see `$value` in the look-back of a slot: at the end, after the oldest token left if it was full.
macro_rules! follow {
    ($tokens:ident, $count:ident, $value:expr) => {
        if $count < LOOK_BACK {
            $tokens[$count] = $value;
            $count += 1;
        } else {
            $tokens = [$tokens[1], $tokens[2], $tokens[3], $tokens[4], $value];
        }
    };
}

/// What the last `length` of the tokens hash to.
#[inline(always)]
fn hash_of(tokens: &[i32; 5], count: usize, length: usize) -> u64 {
    let mut hash = split_mix((length as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x5350_4632);
    let mut at = 0usize;
    while at < length {
        let token = tokens[count - length + at] as u32 as u64;
        let more = token.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(hash << 6).wrapping_add(hash >> 2);
        hash = split_mix(hash ^ more);
        at += 1;
    }
    if hash == 0 { 1 } else { hash }
}

/// The token that a slot's text suggests at a depth, and how much: `lookup_sam_soft_prior`
/// (include/ds41_oco_sam_hfd.hpp:656). The token is negative if there is none.
#[inline(always)]
fn suggested(prior: &Prior, tokens: &[i32; 5], count: usize, step: usize) -> (i32, f32) {
    let (mut token, mut boost) = (-1, 0.0f32);
    if prior.active == 0 {
        return (token, boost);
    }
    let mut length = (prior.longest as i32).min(LOOK_BACK as i32);
    while length >= 2 && token < 0 {
        if count >= length as usize {
            let hash = hash_of(tokens, count, length as usize);
            let mut tries = 0usize;
            while tries < 8 {
                let place = &prior.followers[(hash as usize + tries) & 127];
                if place.hash == 0 {
                    break;
                }
                if place.hash == hash && place.token >= 0 && place.boost > 0.0 {
                    (token, boost) = (place.token, place.boost);
                    break;
                }
                tries += 1;
            }
        }
        length -= 1;
    }
    if step == 0 && prior.first_token >= 0 && prior.first_boost > boost {
        (token, boost) = (prior.first_token, prior.first_boost);
    }
    if step < DEPTHS && count >= 1 {
        let after = prior.chain_after[step] == tokens[count - 1];
        if prior.chain_token[step] >= 0 && after && prior.chain_boost[step] > boost {
            (token, boost) = (prior.chain_token[step], prior.chain_boost[step]);
        }
    }
    if token >= 0 && boost > 0.0 {
        (token, if !boost.is_finite() { 0.0 } else if boost > 3.5 { 3.5 } else { boost })
    } else {
        (-1, 0.0)
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_gate_sep_nop_kernel` (src/runtime/02_env_flags.cuh:162): nothing. It only keeps two launches apart.
    #[kernel]
    #[launch_bounds(1)]
    // No grid in the contract: it does nothing.
    #[launch_contract(domain = 1, block = (1, 1, 1))]
    pub fn nothing() {}

    /// `rt_pbc_to_hfd_bv_bridge_kernel` (src/runtime/02_env_flags.cuh:343): gives the fast weights' update the records
    /// that it reads after a block verify, from the bounds that the certified verify has. They are the bounds' means.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        verdicts.len() == bounds.len(), sums.len() == bounds.len(), outcomes.len() == bounds.len(),
        bounds.len() <= grid.x,
    ))]
    pub fn bounds_to_sums(
        bounds: &[Bounds], verdicts: &[Verdict], mut sums: DisjointSlice<Sums>, mut outcomes: DisjointSlice<Outcome>,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if draft >= bounds.len() || lane >= 32 {
            return;
        }
        let from = &bounds[draft];
        let length = from.length.clamp(0, DEPTHS as i32);
        if lane == 0 {
            let verdict = &verdicts[draft];
            let sure = verdict.certified != 0 || verdict.only_bonus_uncertain != 0;
            put_in!(sums, draft, length, length);
            put_in!(outcomes, draft, accepted, if sure { verdict.accepted } else { 0 });
            put_in!(outcomes, draft, token, verdict.token);
            put_in!(outcomes, draft, proposed, if sure { verdict.proposed } else { 0 });
            put_in!(outcomes, draft, needs_fallback, !sure as i32);
            put_in!(outcomes, draft, fork_token, verdict.fork_token);
            put_in!(outcomes, draft, padding, 0);
        }
        let length = length as usize;
        if lane < length {
            put_in!(sums, draft, log_z_p[lane], middle(from.log_z_p_low[lane], from.log_z_p_high[lane]));
            put_in!(sums, draft, log_z_q[lane], from.log_z_q[lane]);
            put_in!(sums, draft, log_p[lane], middle(from.log_p_low[lane], from.log_p_high[lane]));
            put_in!(sums, draft, log_q[lane], from.log_q[lane]);
            let next = middle(from.weight_low[lane + 1], from.weight_high[lane + 1]);
            put_in!(outcomes, draft, residual[lane], if next >= 0.0 && next <= 1.0 { 1.0 - next } else { 0.5 });
        } else if lane < DEPTHS {
            put_in!(outcomes, draft, residual[lane], 0.0);
        }
        if lane <= length {
            let weight = middle(from.weight_low[lane], from.weight_high[lane]);
            let log_weight = middle(from.log_weight_low[lane], from.log_weight_high[lane]);
            put_in!(sums, draft, weight[lane], weight);
            put_in!(sums, draft, log_weight[lane], log_weight);
            put_in!(sums, draft, uniform[lane], from.uniform[lane]);
            put_in!(outcomes, draft, weight[lane], weight);
            put_in!(outcomes, draft, log_weight[lane], log_weight);
        } else if lane <= DEPTHS {
            put_in!(outcomes, draft, weight[lane], 0.0);
            put_in!(outcomes, draft, log_weight[lane], f64::NEG_INFINITY);
        }
    }

    /// `rt_p25b_sam_soft_prior_init_ctx_kernel` (src/runtime/02_env_flags.cuh:393): each draft looks back at the last
    /// tokens of its slot at first. ds41-fast makes the blocks as small as the batch, and here they have 256 threads.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        looks.len() == 5 * priors.len(), counts.len() == priors.len(), priors.len() <= 256 * grid.x,
    ))]
    pub fn start_looking_back(priors: &[Prior], mut looks: DisjointSlice<i32>, mut counts: DisjointSlice<i32>) {
        let _ = launch;
        let draft = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        if draft >= priors.len() {
            return;
        }
        let prior = &priors[draft];
        let count = prior.count.clamp(0, LOOK_BACK as i32);
        let mut at = 0usize;
        while at < LOOK_BACK {
            put!(looks, draft * LOOK_BACK + at, if (at as i32) < count { prior.tokens[at] } else { -1 });
            at += 1;
        }
        put!(counts, draft, count);
    }

    /// `rt_p25b_sam_soft_prior_apply_kernel` (src/runtime/02_env_flags.cuh:413): adds the last token to what a draft
    /// looks back at, and raises the logit of the token that followed these before. The boost is divided by the scale
    /// that the logits get later, which `scales` has if it isn't empty.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        looks.len() == 5 * priors.len(), counts.len() == priors.len(),
        logits.len() == depths * vocabulary * priors.len(), priors.len() <= 256 * grid.x,
    ))]
    pub fn raise_suggested(
        priors: &[Prior], mut looks: DisjointSlice<i32>, mut counts: DisjointSlice<i32>, tokens: &[i32],
        mut logits: DisjointSlice<f32>, scales: &[f32], scale: f32, depths: u32, step: u32, vocabulary: u32,
        first_token: u32,
    ) {
        let _ = launch;
        let draft = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        if draft >= priors.len() {
            return;
        }
        let first = draft * LOOK_BACK;
        assert!(first + LOOK_BACK <= looks.len() && draft < counts.len());
        let look = |at: usize| unsafe { *looks.as_mut_ptr().add(first + at) };
        let mut look = look;
        let mut seen = [look(0), look(1), look(2), look(3), look(4)];
        let mut count = (unsafe { *counts.get_unchecked_mut(draft) }).clamp(0, LOOK_BACK as i32) as usize;
        if step > 0 && !tokens.is_empty() && tokens[draft] >= 0 {
            follow!(seen, count, tokens[draft]);
            let mut at = 0usize;
            while at < LOOK_BACK {
                put!(looks, first + at, seen[at]);
                at += 1;
            }
            put!(counts, draft, count as i32);
        }
        let (token, boost) = suggested(&priors[draft], &seen, count, step as usize);
        if token < first_token as i32 || token >= (first_token + vocabulary) as i32 {
            return;
        }
        let by = if scales.is_empty() { scale } else { scales[draft] };
        let by = if !by.is_finite() || by.abs() < 1e-4 { 1.0 } else { by };
        let row = draft * depths as usize + step as usize;
        let at = row * vocabulary as usize + (token as u32 - first_token) as usize;
        assert!(at < logits.len());
        let logit = unsafe { logits.get_unchecked_mut(at) };
        if logit.is_finite() {
            *logit += boost / by;
        }
    }

    /// `rt_p25b_combine_scales_kernel` (src/runtime/02_env_flags.cuh:452): the scales of the head's two parts for each
    /// draft, times one over its slot's temperature. An empty input stands for the scalar, or for one.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        out_base.len() == out_markov.len(), out_base.len() <= 256 * grid.x,
    ))]
    #[verify(
        no_oob_idx(bases, markovs, inverse_temperatures, out_base, out_markov), disjoint_writes(out_base, out_markov),
    )]
    pub fn combine_scales(
        bases: &[f32], markovs: &[f32], inverse_temperatures: &[f32], base: f32, markov: f32, out_base: &mut [f32],
        out_markov: &mut [f32],
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        macro_rules! pick {
            ($from:ident, $or:expr) => {
                if draft < $from.len() && $from[draft].abs() < f32::INFINITY { $from[draft] } else { $or }
            };
        }
        if draft < out_base.len() {
            let by = pick!(inverse_temperatures, 1.0);
            out_base[draft] = pick!(bases, base) * by;
            out_markov[draft] = pick!(markovs, markov) * by;
        }
    }
}
