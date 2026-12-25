//! The fast weights: per slot, a bias for each token of this rank and a short row of weights that a key multiplies.
//! They learn from each verified block and add to the drafter's logits.
//!
//! The paths and lines are those of ds41-fast, at the commit in upstreams.json. A slot's biases are bf16, and so are
//! its weights, eight to a `u128`. What isn't finite counts as zero.

use crate::hint;
use crate::values::{finite, finite64};
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// The most rows of a block that a slot learns from.
const DEPTHS: usize = 8;

/// `DeviceBlockVerifyR1Slot` (include/ds41_block_verify.hpp:1053), what the verifier found for a slot.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Found {
    pub log_z_p: [f64; 8],
    pub log_z_q: [f64; 8],
    pub log_p_x: [f64; 8],
    pub log_q_x: [f64; 8],
    pub w: [f64; 9],
    pub log_w: [f64; 9],
    pub u_acc: [f64; 9],
    pub k_slot: i32,
    pub token_accept_depth: i32,
}

/// `DeviceBlockVerifyResult` (include/ds41_block_verify.hpp:1065), what it made of that.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Verdict {
    pub accepted: i32,
    pub token: i32,
    pub proposed: i32,
    pub needs_fallback: i32,
    pub fork_token: i32,
    pub pad: i32,
    pub w: [f64; 9],
    pub log_w: [f64; 9],
    pub residual_mass: [f64; 9],
}

/// `clamp_finite_f32`.
#[inline(always)]
pub fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if !finite(value) {
        0.0
    } else if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// `bf16_bits_to_f32_safe`.
#[inline(always)]
pub fn of_bf16(bits: u32) -> f32 {
    if bits & 0x7F80 == 0x7F80 { 0.0 } else { f32::from_bits(bits << 16) }
}

/// `f32_to_bf16_bits_finite`: the nearest, ties to even.
#[inline(always)]
pub fn to_bf16(value: f32) -> u32 {
    let bits = value.to_bits();
    if !finite(value) || value == 0.0 { 0 } else { bits.wrapping_add(0x7FFF + (bits >> 16 & 1)) >> 16 }
}

/// `hfd_prob_from_logit`: the probability of a logit under a temperature and a log sum, by steps that the CPU repeats
/// exactly.
#[inline(always)]
fn probability(logit: f32, inverse: f64, log_z: f64) -> f32 {
    if !finite(logit) || !finite64(inverse) || !(inverse > 0.0) || !finite64(log_z) {
        return 0.0;
    }
    let log = (logit as f64).mul_add(inverse, -log_z);
    if !finite64(log) || log <= -88.0 {
        return 0.0;
    }
    if log >= 0.0 {
        return 1.0;
    }
    let x = log as f32;
    if !finite(x) {
        return 0.0;
    }
    if x >= 0.0 {
        return 1.0;
    }
    if x <= f32::from_bits(0xC2AE_AC50) {
        return 0.0;
    }
    let n = x.mul_add(f32::from_bits(0x3FB8_AA3B), -0.5) as i32;
    if n < -126 {
        return 0.0;
    }
    let whole = n as f32;
    let r = whole.mul_add(f32::from_bits(0xBF31_7200), x);
    let r = whole.mul_add(f32::from_bits(0xB5BF_BE8E), r);
    let p = r.mul_add(f32::from_bits(0x3AB6_0B61), f32::from_bits(0x3C08_8889));
    let p = p.mul_add(r, f32::from_bits(0x3D2A_AAAB));
    let p = p.mul_add(r, f32::from_bits(0x3E2A_AAAB));
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r, 1.0);
    let p = p.mul_add(r, 1.0);
    let value = p * f32::from_bits(((n + 127) as u32) << 23);
    if value > 1.0 {
        1.0
    } else if value < 0.0 {
        0.0
    } else {
        value
    }
}

/// `compute_dopamine_surprise`: how much a row teaches. An accepted one teaches by how far the drafter was off, and the
/// refused one more.
#[inline(always)]
fn surprise(accepted: bool, log_p: f64, log_q: f64, mass: f64, low: f32, high: f32) -> f32 {
    let mass = if finite64(mass) && mass > 0.0 { if mass > 1.0 { 1.0 } else { mass } } else { 0.0 };
    let mut off = 2.0f64;
    if finite64(log_p) && finite64(log_q) {
        let d = log_p - log_q;
        off = if d < 0.0 { -d } else { d };
        if off > 4.0 {
            off = 4.0;
        }
    }
    let raw = if accepted {
        mass.mul_add(0.5, off.mul_add(0.45, 0.35))
    } else {
        off.mul_add(0.25, mass.mul_add(1.25, 1.15))
    };
    clamp(raw as f32, low, high)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_hfd_reset_slot_kernel` (include/ds41_hfd_fastweights_cuda.cuh:135): zeros for a slot's weights and biases.
    /// The grid has a thread for each sixteen bytes, where the C++ has 96 blocks that go around.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() <= 256 * grid.x, biases.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(weights, biases), disjoint_writes(weights, biases))]
    pub fn forget(weights: &mut [Quad], biases: &mut [Quad]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < weights.len() {
            weights[at] = NOTHING;
        }
        if at < biases.len() {
            biases[at] = NOTHING;
        }
    }

    /// `rt_hfd_prime_count_kernel` (include/ds41_hfd_fastweights_cuda.cuh:198): how often each of this rank's tokens is
    /// in the prompt. The first to count a token puts it on the list `touched`, whose length is `listed`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (touched.len() == counts.len()))]
    pub fn count_prompt(
        tokens: &[u32], counts: &[DeviceAtomicU32], mut touched: DisjointSlice<u32>, listed: &[DeviceAtomicU32],
        first: u32,
    ) {
        let _ = launch;
        let stride = thread::gridDim_x() as usize * 256;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < tokens.len() {
            let token = tokens[at].wrapping_sub(first) as usize;
            if token < counts.len() && counts[token].fetch_add(1, Relaxed) == 0 {
                let place = listed[0].fetch_add(1, Relaxed) as usize;
                if place < touched.len() {
                    put!(touched, place, token as u32);
                }
            }
            at += stride;
        }
    }

    /// `rt_hfd_prime_apply_kernel` (include/ds41_hfd_fastweights_cuda.cuh:226): lifts the biases of the tokens on the
    /// list by the logarithm of how much more often they came than they would by chance. Then it empties the list and
    /// the counts for the next prompt.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), requires = (
        counts.len() == biases.len(), touched.len() == biases.len(), listed.len() == 1,
    ))]
    pub fn lift_prompt(
        mut biases: DisjointSlice<u16>, mut counts: DisjointSlice<i32>, touched: &[u32], mut listed: DisjointSlice<i32>,
        tokens: u32, vocabulary: u32, scale: f32, low: f32, high: f32, most: f32,
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let n = (unsafe { *listed.get_unchecked_mut(0) }).max(0) as usize;
        let n = n.min(touched.len());
        let chance = tokens as i32 as f64 / vocabulary as i32 as f64 + 1.0;
        let mut at = thread;
        while at < n {
            let token = touched[at] as usize;
            assert!(token < counts.len() && token < biases.len());
            let count = unsafe { *counts.get_unchecked_mut(token) };
            put!(counts, token, 0);
            if count > 0 {
                let lift = scale as f64 * ((count as f64 + 1.0) / chance).ln();
                let old = of_bf16(unsafe { *biases.get_unchecked_mut(token) } as u32);
                let new = clamp(old + lift as f32, low, high);
                put!(biases, token, to_bf16(clamp(new, -most, most)) as u16);
            }
            at += 512;
        }
        thread::sync_threads();
        if thread == 0 {
            put!(listed, 0, 0);
        }
    }
}

/// `rt_hfd_add_logits_batched_kernel` (include/ds41_hfd_fastweights_cuda.cuh:1182): adds a slot's bias and the product
/// of its weights and the key to each logit of a draft. `PARTS` lanes share a token, each with eight weights.
/// `rt_hfd_update_from_bv_device_kernel` (:687): moves the weights and biases of a slot toward what the target model
/// said, by the difference of its probabilities and the drafter's in the rows that the verifier went through.
macro_rules! fast_weights {
    ($name:ident, $recall:ident, $learn:ident, $rank:literal, $parts:literal, $rows:literal, [$($part:literal)*]) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 4)]
            // Any grid: the blocks of a row go round until all is done.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                weights.len() == $parts * biases.len(), keys.len() == $rank * slots.len(), slots.len() <= grid.y,
            ))]
            pub fn $recall(
                weights: &[u128], biases: &[u16], slots: &[u32], keys: &[f32], mut logits: DisjointSlice<f32, Grid>,
                vocabulary: u32, depths: u32, depth: u32, most: f32,
            ) {
                static mut KEY: SharedArray<f32, $rank> = SharedArray::UNINIT;
                let _ = launch;
                let batch = thread::blockIdx_y() as usize;
                let vocabulary = vocabulary as usize;
                if batch >= slots.len() || slots[batch] as usize * vocabulary >= biases.len() {
                    return;
                }
                let slot = slots[batch] as usize * vocabulary;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (row, part) = (lane / $parts, lane % $parts);
                if thread < $rank {
                    unsafe { KEY[thread] = clamp(keys[batch * $rank + thread], -2.0, 2.0) };
                }
                thread::sync_threads();
                let keep = hint::evict_last();
                let out = (batch * depths as usize + depth as usize) * vocabulary;
                let most = if most > 3.0 { 3.0 } else if most < 0.0 { 0.0 } else { most };
                let mut first = thread::blockIdx_x() as usize * (8 * $rows);
                while first < vocabulary {
                    let token = first + warp * $rows + row;
                    let (mut sum, mut bias) = (0.0f32, 0.0f32);
                    if token < vocabulary {
                        let all = hint::load4(&weights[(slot + token) * $parts + part], keep);
                        let mut at = 0usize;
                        while at < 4 {
                            let key = unsafe { (KEY[part * 8 + 2 * at], KEY[part * 8 + 2 * at + 1]) };
                            sum = of_bf16(all[at] & 0xFFFF).mul_add(key.0, sum);
                            sum = of_bf16(all[at] >> 16).mul_add(key.1, sum);
                            at += 1;
                        }
                        if part == 0 {
                            bias = of_bf16(hint::load_u16(&biases[slot + token], keep));
                        }
                    }
                    sum += warp::shuffle_xor_f32(sum, 1);
                    if $parts == 4 {
                        sum += warp::shuffle_xor_f32(sum, 2);
                    }
                    if token < vocabulary && part == 0 {
                        assert!(out + token < logits.len());
                        let to = unsafe { logits.get_unchecked_mut(out + token) };
                        let old = *to;
                        if finite(old) {
                            *to = old + clamp(bias + sum, -most, most);
                        }
                    }
                    first += thread::gridDim_x() as usize * (8 * $rows);
                }
            }

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 4)]
            // Any grid: the blocks of a row go round until all is done.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                weights.len() == $parts * biases.len(), target_rows.len() == slots.len(),
                draft_rows.len() == slots.len(), target_heat.len() == slots.len(), draft_heat.len() == slots.len(),
                found.len() == slots.len(), verdicts.len() == slots.len(), slots.len() <= grid.y,
            ))]
            pub fn $learn(
                mut weights: DisjointSlice<u128, Grid>, mut biases: DisjointSlice<u16, Grid>, slots: &[u32],
                target_rows: &[i32], draft_rows: &[i32], target_heat: &[f64], draft_heat: &[f64], target: &[f32],
                draft: &[f32], found: &[Found], verdicts: &[Verdict], keys: &[f32], limits: &[i32], vocabulary: u32,
                by_bias: f32, by_weight: f32, keep_bias: f32, keep_weight: f32, most_bias: f32, most_weight: f32,
                low: f32, high: f32,
            ) {
                static mut HEAT: SharedArray<f64, 2> = SharedArray::UNINIT;
                static mut LOG_P: SharedArray<f64, DEPTHS> = SharedArray::UNINIT;
                static mut LOG_Q: SharedArray<f64, DEPTHS> = SharedArray::UNINIT;
                static mut BY_BIAS: SharedArray<f32, DEPTHS> = SharedArray::UNINIT;
                static mut BY_WEIGHT: SharedArray<f32, DEPTHS> = SharedArray::UNINIT;
                static mut USABLE: SharedArray<u32, DEPTHS> = SharedArray::UNINIT;
                static mut KEYS: SharedArray<f32, { DEPTHS * $rank }> = SharedArray::UNINIT;
                let _ = launch;
                let batch = thread::blockIdx_y() as usize;
                let vocabulary = vocabulary as usize;
                if batch >= slots.len() || slots[batch] as usize * vocabulary >= biases.len() {
                    return;
                }
                let slot = slots[batch] as usize * vocabulary;
                let mut proposed = verdicts[batch].proposed.max(0).min(DEPTHS as i32);
                if batch < limits.len() && limits[batch] < proposed {
                    proposed = limits[batch].max(0);
                }
                let accepted = verdicts[batch].accepted.max(0).min(proposed);
                let depths = if accepted < proposed { accepted + 1 } else { proposed } as usize;
                if depths == 0 {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (row, part) = (lane / $parts, lane % $parts);
                let (target_row, draft_row) = (target_rows[batch], draft_rows[batch]);
                if thread == 0 {
                    unsafe {
                        HEAT[0] = target_heat[batch];
                        HEAT[1] = draft_heat[batch];
                    }
                }
                thread::sync_threads();
                let (heat_p, heat_q) = unsafe { (HEAT[0], HEAT[1]) };
                if thread < depths {
                    let (log_p, log_q) = (found[batch].log_z_p[thread], found[batch].log_z_q[thread]);
                    let usable = target_row + thread as i32 >= 0
                        && draft_row + thread as i32 >= 0
                        && finite64(heat_p) && heat_p > 0.0
                        && finite64(heat_q) && heat_q > 0.0
                        && finite64(log_p) && finite64(log_q);
                    let gate = surprise(
                        (thread as i32) < accepted, found[batch].log_p_x[thread], found[batch].log_q_x[thread],
                        verdicts[batch].residual_mass[thread], low, high,
                    );
                    unsafe {
                        LOG_P[thread] = log_p;
                        LOG_Q[thread] = log_q;
                        USABLE[thread] = usable as u32;
                        BY_BIAS[thread] = by_bias * gate;
                        BY_WEIGHT[thread] = by_weight * gate;
                    }
                }
                if thread < depths * $rank {
                    let from = draft_row as usize * $rank + thread;
                    unsafe { KEYS[thread] = clamp(keys[from], -2.0, 2.0) };
                }
                thread::sync_threads();
                let mut any = false;
                let mut depth = 0usize;
                while depth < DEPTHS {
                    if depth < depths {
                        any |= unsafe { USABLE[depth] } != 0;
                    }
                    depth += 1;
                }
                if !any {
                    return;
                }
                let (keep, drop) = (hint::evict_last(), hint::evict_first());
                let mut first = thread::blockIdx_x() as usize * (8 * $rows);
                while first < vocabulary {
                    let token = first + warp * $rows + row;
                    let inside = token < vocabulary;
                    let mut step = [0.0f32; 8];
                    let mut bias_step = 0.0f32;
                    let mut start = 0usize;
                    while start < depths {
                        let mine = start + part;
                        let mut miss = 0.0f32;
                        if inside && mine < depths && unsafe { USABLE[mine] } != 0 {
                            let of = (target_row as usize + mine) * vocabulary + token;
                            let p = hint::load_f32(&target[of], drop);
                            let of = (draft_row as usize + mine) * vocabulary + token;
                            let q = hint::load_f32(&draft[of], drop);
                            let (log_p, log_q) = unsafe { (LOG_P[mine], LOG_Q[mine]) };
                            miss = probability(p, heat_p, log_p) - probability(q, heat_q, log_q);
                        }
                        $({
                            let depth = start + $part;
                            if depth < depths && unsafe { USABLE[depth] } != 0 {
                                let miss = warp::shuffle_f32(miss, (row * $parts + $part) as u32);
                                if inside {
                                    if part == 0 {
                                        bias_step = unsafe { BY_BIAS[depth] }.mul_add(miss, bias_step);
                                    }
                                    let by = unsafe { BY_WEIGHT[depth] } * miss;
                                    let mut at = 0usize;
                                    while at < 8 {
                                        let key = unsafe { KEYS[depth * $rank + part * 8 + at] };
                                        step[at] = by.mul_add(key, step[at]);
                                        at += 1;
                                    }
                                }
                            }
                        })*
                        start += $parts;
                    }
                    if inside {
                        let of = (slot + token) * $parts + part;
                        assert!(of < weights.len());
                        let old = hint::load4(unsafe { weights.get_unchecked_mut(of) }, keep);
                        let mut new = [0u32; 4];
                        let mut at = 0usize;
                        while at < 4 {
                            let low = keep_weight.mul_add(of_bf16(old[at] & 0xFFFF), step[2 * at]);
                            let high = keep_weight.mul_add(of_bf16(old[at] >> 16), step[2 * at + 1]);
                            new[at] = to_bf16(clamp(low, -most_weight, most_weight))
                                | to_bf16(clamp(high, -most_weight, most_weight)) << 16;
                            at += 1;
                        }
                        put!(weights, of, crate::join(new));
                        if part == 0 {
                            assert!(slot + token < biases.len());
                            let old = of_bf16(hint::load_u16(unsafe { biases.get_unchecked_mut(slot + token) }, keep));
                            let new = clamp(keep_bias.mul_add(old, bias_step), -most_bias, most_bias);
                            put!(biases, slot + token, to_bf16(new) as u16);
                        }
                    }
                    first += thread::gridDim_x() as usize * (8 * $rows);
                }
            }
        }
    };
}
fast_weights!(rank16, recall16, learn16, 16, 2, 16, [0 1]);
fast_weights!(rank32, recall32, learn32, 32, 4, 8, [0 1 2 3]);
