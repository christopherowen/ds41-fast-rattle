//! What is left of a drafter's step once the logits are there: the best token of each draft, over blocks and ranks.
//!
//! The paths and lines are those of include/ds41_dspark_int8_head.cuh of ds41-fast, at the commit in upstreams.json.
//! A choice (`DsparkStepOut`) is sixteen bytes: a score in f64, a token, and how sure the drafter is.

use crate::noise::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicI32, SystemAtomicU32};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify};
use ds41_common::put;

/// A choice's sixteen bytes.
macro_rules! choice {
    ($score:expr, $token:expr, $sure:expr) => {
        ($score).to_bits() as u128 | ($token as u32 as u128) << 64 | (($sure).to_bits() as u128) << 96
    };
}

macro_rules! set {
    ($to:ident, $at:expr, $value:expr) => {
        $to[$at] = $value
    };
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `dspark_argmax_final_pack_kernel` (:2588): the best of the `parts` blocks' tokens for each draft. The C++ halves
    /// the 64 candidates in shared memory, with a barrier for each step. Here each warp takes its best by shuffles.
    #[kernel(launch_context = launch)]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        scores.len() == drafts * parts, tokens.len() == drafts * parts, parts <= 64,
    ))]
    #[verify(
        no_oob_idx(scores, tokens, sure, out, previous, BEST, TOKENS), no_data_race(BEST, TOKENS),
        disjoint_writes(out, previous), uniform_barriers,
    )]
    pub fn best_of_blocks(
        scores: &[f64], tokens: &[i32], sure: &[f32], out: &mut [u128], previous: &mut [i32], drafts: u32, parts: u32,
        first: u32,
    ) {
        static mut BEST: SharedArray<f64, 2> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 2> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if draft >= drafts as usize {
            return;
        }
        let (mut best, mut chosen) = (-1e300f64, 1i32 << 30);
        if lane < parts as usize {
            best = scores[draft * parts as usize + lane];
            chosen = tokens[draft * parts as usize + lane];
        }
        best_of_warp!(best, chosen);
        if lane % 32 == 0 {
            BEST[lane / 32] = best;
            TOKENS[lane / 32] = chosen;
        }
        thread::sync_threads();
        if lane == 0 {
            let (other, token) = (BEST[1], TOKENS[1]);
            or_better!(best, chosen, other, token);
            let sure = if draft < sure.len() { sure[draft] } else { -1.0 };
            let to = first as usize + draft;
            if to < out.len() {
                out[to] = choice!(best, chosen, sure);
            }
            if draft < previous.len() {
                previous[draft] = chosen;
            }
        }
    }

    /// `dspark_reduce4_argmax_pack_kernel` (:2650): the best of the four ranks' choices for each draft, and how sure
    /// this rank's drafter is. A single draft also goes to the host's mailbox: its token, no second and no third one,
    /// and then, released to the whole system, the number of steps that are there.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (gathered.len() == 4 * drafts,))]
    #[verify(no_oob_idx(gathered, out, previous, mail, published), disjoint_writes(out, previous, mail))]
    pub fn best_of_ranks(
        gathered: &[u128], out: &mut [u128], previous: &mut [i32], mail: &mut [i32], published: &[SystemAtomicU32],
        drafts: u32, rank: u32, first: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let drafts = drafts as usize;
        if draft >= drafts {
            return;
        }
        let (one, two) = (gathered[draft], gathered[drafts + draft]);
        let (three, four) = (gathered[2 * drafts + draft], gathered[3 * drafts + draft]);
        let (mut best, mut chosen) = (f64::from_bits(one as u64), (one >> 64) as i32);
        or_better!(best, chosen, f64::from_bits(two as u64), (two >> 64) as i32);
        or_better!(best, chosen, f64::from_bits(three as u64), (three >> 64) as i32);
        or_better!(best, chosen, f64::from_bits(four as u64), (four >> 64) as i32);
        let mine = if rank == 1 {
            two
        } else if rank == 2 {
            three
        } else if rank == 3 {
            four
        } else {
            one
        };
        let to = first as usize + draft;
        if to < out.len() {
            out[to] = best.to_bits() as u128 | (chosen as u32 as u128) << 64 | mine >> 96 << 96;
        }
        if draft < previous.len() {
            previous[draft] = chosen;
        }
        if drafts == 1 && published.len() > 0 {
            crate::mail!(set, mail, published, first as usize, chosen);
        }
    }

    /// `dspark_local_argmax_strided_pack_kernel` (:2697): each draft's best token of this rank at depth `depth`, with
    /// Gumbel noise if it has a temperature.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        depth < depths,
    ))]
    pub fn best_of_rows(
        logits: &[f32], seeds: &[u64], positions: &[u64], temperatures: &[f32], sure: &[f32],
        mut out: DisjointSlice<u128>, mut previous: DisjointSlice<i32>, noise: f64, drafts: u32, depths: u32,
        depth: u32, vocabulary: u32, first_token: u32, first: u32,
    ) {
        static mut BOUND: SharedArray<BlockAtomicI32, 1> = SharedArray::UNINIT;
        static mut BEST: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if draft >= drafts as usize {
            return;
        }
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 0.0 };
        let greedy = !(temperature > 0.0 && temperature < f32::INFINITY) || noise <= 0.0;
        let by = if greedy { 1.0 } else { 1.0 / temperature as f64 };
        let seed = if draft < seeds.len() { seeds[draft] } else { 0 };
        let position = if draft < positions.len() { positions[draft] } else { 0 }.wrapping_add(depth as u64);
        if lane == 0 {
            unsafe { BOUND[0].store(LOWEST, Relaxed) };
        }
        thread::sync_threads();
        let bound = unsafe { &BOUND[0] };
        let row = (draft * depths as usize + depth as usize) * vocabulary as usize;
        let (mut best, mut chosen) = (-1e300f64, first_token as i32);
        let mut start = 0usize;
        while start < vocabulary as usize {
            let at = start + lane;
            if at < vocabulary as usize && row + at < logits.len() {
                let logit = logits[row + at];
                let token = first_token.wrapping_add(at as u32);
                if greedy {
                    let value = if logit.to_bits() & 0x7F80_0000 != 0x7F80_0000 { logit as f64 } else { -1e300 };
                    or_better!(best, chosen, value, token as i32);
                } else {
                    consider!(seed, position, token, logit, by, noise, bound, best, chosen);
                }
            }
            start += 256;
        }
        best_of_warp!(best, chosen);
        if lane % 32 == 0 {
            unsafe {
                BEST[lane / 32] = best;
                TOKENS[lane / 32] = chosen;
            }
        }
        thread::sync_threads();
        if lane == 0 {
            let mut other = 1usize;
            while other < 8 {
                let (one, token) = unsafe { (BEST[other], TOKENS[other]) };
                or_better!(best, chosen, one, token);
                other += 1;
            }
            let sure = if draft < sure.len() { sure[draft] } else { -1.0 };
            let to = first as usize + draft;
            if to < out.len() {
                put!(out, to, choice!(best, chosen, sure));
            }
            if draft < previous.len() {
                put!(previous, draft, chosen);
            }
        }
    }
}
