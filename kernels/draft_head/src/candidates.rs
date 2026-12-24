//! The best few tokens of a draft, with what the rest of them weigh. A rank keeps up to twelve of its tokens, sorted.
//! The sum of the others' exponentials is kept as a greatest exponent and a factor of it, so that no large sum is taken
//! from another.
//!
//! The paths and lines are those of include/ds41_gumbel_top8_switch.hpp of ds41-fast, at the commit in upstreams.json.

use crate::noise::random_bits;
use crate::values::finite;
use cuda_core::DeviceCopy;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, thread};
use ds41_common::{Grid, put};

/// `RankTop12LseCand` (:1472). Places that no token has are -inf and -1.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Candidates {
    pub values: [f32; 12],
    pub tokens: [i32; 12],
    pub rest: Rest,
}

/// What is left out: the logarithm of its sum, and that sum as `sum` times the exponential of `most`. `by` is what the
/// logits were multiplied with.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Rest {
    pub log: f32,
    pub most: f32,
    pub sum: f32,
    pub by: f32,
}

/// The value of a place without a token.
pub const NONE: f32 = f32::NEG_INFINITY;

impl Candidates {
    #[inline(always)]
    pub fn none(by: f32) -> Candidates {
        Candidates { values: [NONE; 12], tokens: [-1; 12], rest: Rest::none(by) }
    }

    /// The list as it goes out: only its first `count` tokens, and with the logarithm of the rest.
    #[inline(always)]
    fn finish(mut self, count: usize) -> Candidates {
        let mut k = 0;
        while k < 12 {
            if k >= count {
                (self.values[k], self.tokens[k]) = (NONE, -1);
            }
            k += 1;
        }
        self.rest.finish();
        self
    }
}

/// `gt8_effective_inv_t` (:1150): what a temperature multiplies the logits with.
#[inline(always)]
pub fn inverse(temperature: f32) -> f32 {
    if finite(temperature) && temperature > 0.0 { 1.0 / temperature } else { 1.0 }
}

/// `cand_better` (:515): the greater value wins, and of the same ones the lower token.
#[inline(always)]
pub fn better(value: f32, token: i32, other: f32, its: i32) -> bool {
    token >= 0 && (its < 0 || if value != other { value > other } else { token < its })
}

impl Rest {
    #[inline(always)]
    pub fn none(by: f32) -> Rest {
        Rest { log: NONE, most: NONE, sum: 0.0, by }
    }

    /// `lse_merge_scaled` (:1175): adds another sum. With a sum of one it is `lse_accum_scaled` (:1158), which adds one
    /// exponential.
    #[inline(always)]
    pub fn add(&mut self, most: f32, sum: f32) {
        if sum <= 0.0 || !finite(most) {
            return;
        }
        if self.sum <= 0.0 || !finite(self.most) {
            (self.most, self.sum) = (most, sum);
        } else if most > self.most {
            let by = self.most - most;
            self.sum = if by > -88.0 { self.sum * by.exp() } else { 0.0 } + sum;
            self.most = most;
        } else {
            let by = most - self.most;
            if by > -88.0 {
                self.sum = sum.mul_add(by.exp(), self.sum);
            }
        }
    }

    /// `lse_finalize_scaled` (:1195)
    #[inline(always)]
    pub fn finish(&mut self) {
        self.log = if self.sum <= 0.0 || !finite(self.most) { NONE } else { self.most + self.sum.ln() };
    }
}

/// `topk_lse_push_unique` (:1204): puts a token among the first `count` of a list, unless it is there already. What
/// falls out goes to the rest.
#[inline(always)]
pub fn push<const N: usize>(
    value: f32, token: i32, values: &mut [f32; N], tokens: &mut [i32; N], count: usize, rest: &mut Rest,
) {
    let mut at = 0;
    while at < count {
        if tokens[at] == token {
            return;
        }
        at += 1;
    }
    insert(value, token, values, tokens, count, rest);
}

/// The same for a token that can't be on the list, because a scan comes by each token only once.
#[inline(always)]
pub fn insert<const N: usize>(
    value: f32, token: i32, values: &mut [f32; N], tokens: &mut [i32; N], count: usize, rest: &mut Rest,
) {
    if token < 0 || !finite(value) {
        return;
    }
    let mut at = count - 1;
    let (last, its) = (values[at], tokens[at]);
    if !better(value, token, last, its) {
        rest.add(value * rest.by, 1.0);
        return;
    }
    if its >= 0 && finite(last) {
        rest.add(last * rest.by, 1.0);
    }
    while at > 0 && better(value, token, values[at - 1], tokens[at - 1]) {
        values[at] = values[at - 1];
        tokens[at] = tokens[at - 1];
        at -= 1;
    }
    values[at] = value;
    tokens[at] = token;
}

/// `topk_lse_merge` (:1233): joins list `from` to list `to`. Both have a draft's best `count` tokens.
#[inline(always)]
fn join<const N: usize>(lists: &mut SharedArray<Candidates, N>, to: usize, from: usize, count: usize) {
    let other = lists[from].rest;
    lists[to].rest.add(other.most, other.sum);
    let mut k = 0;
    while k < count {
        let (value, token) = (lists[from].values[k], lists[from].tokens[k]);
        let it = &mut lists[to];
        push(value, token, &mut it.values, &mut it.tokens, count, &mut it.rest);
        k += 1;
    }
}

/// `philox_ds41_gumbel_fast_f32` (:1706) and `hybrid_race_score_f32` (:1729): a token's logit with its noise, in f32.
#[inline(always)]
pub fn luck(value: f32, by: f32, seed: u64, position: u64, token: i32) -> f32 {
    const SMALL: f32 = 1.0 / 4_503_599_627_370_496.0;
    let bits = random_bits!(seed, position, token as u32);
    let log = if bits < 1 << 51 {
        -((bits as f32 + 0.5) * SMALL).ln()
    } else {
        -(-((((1u64 << 52) - 1 - bits) as f32 + 0.5) * SMALL)).ln_1p()
    };
    // The C++ asks for both roundings.
    float::add_rn_f32(float::mul_rn_f32(value, by), -log.ln())
}

/// How many of a list's tokens are there for their luck.
const LUCKY: usize = 4;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_asym_lse_final_pack_kernel` (include/ds41_dspark_int8_head.cuh:4709): joins what the `parts` blocks of
    /// `markov::several` found for each draft. The C++ has a kernel for each `count`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        found.len() == drafts * parts, parts >= 1, parts <= 64, count >= 1, count <= 12, drafts <= grid.x,
    ))]
    pub fn join_parts(
        found: &[Candidates], mut out: DisjointSlice<Candidates>, drafts: u32, parts: u32, first: u32, count: u32,
    ) {
        static mut LISTS: SharedArray<Candidates, 64> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let (parts, count) = (parts as usize, count as usize);
        if draft >= drafts as usize {
            return;
        }
        let by = found[draft * parts].rest.by;
        let mut it = Candidates::none(by);
        if thread < parts {
            it = found[draft * parts + thread];
            it.rest.by = by;
        }
        let lists = unsafe { &mut *(&raw mut LISTS) };
        lists[thread] = it;
        thread::sync_threads();
        let mut step = 32;
        while step > 0 {
            if thread < step {
                join(lists, thread, thread + step, count);
            }
            thread::sync_threads();
            step /= 2;
        }
        if thread == 0 {
            put!(out, first as usize + draft, lists[0].finish(count));
        }
    }

    /// `dspark_local_asym_lse_strided_pack_kernel` (include/ds41_dspark_int8_head.cuh:4761): the best `count` tokens of
    /// this rank for each draft at a depth, and what its other tokens weigh. Rows of blocks take the depths from
    /// `depth` on. With `clean`, and noise for the draft, it takes the best `clean` tokens and four more, which are the
    /// best with their noise. The C++ has a kernel for each `count` and `clean`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract for the depths: a row of blocks takes one, and only the launch says how many there are.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        count >= 1, count <= 12, clean <= 8, drafts <= grid.x,
    ))]
    pub fn best_of_rank(
        logits: &[f32], temperatures: &[f32], seeds: &[u64], positions: &[u64],
        mut out: DisjointSlice<Candidates, Grid>, drafts: u32, depths: u32, depth: u32, vocabulary: u32,
        first_token: u32, first: u32, count: u32, clean: u32,
    ) {
        static mut LISTS: SharedArray<Candidates, 256> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<[f32; LUCKY], 256> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let (drafts, vocabulary) = (drafts as usize, vocabulary as usize);
        if draft >= drafts {
            return;
        }
        let depth = (depth + thread::blockIdx_y()) as usize;
        let to = first as usize + thread::blockIdx_y() as usize * drafts + draft;
        let row = (draft * depths as usize + depth) * vocabulary;
        let logits = &logits[row..row + vocabulary];
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 0.0 };
        let (count, clean) = (count as usize, clean as usize);
        let lists = unsafe { &mut *(&raw mut LISTS) };
        let mut rest = Rest::none(inverse(temperature));
        lists[thread] = Candidates::none(rest.by);

        if clean == 0 || !(temperature > 0.0 && finite(temperature)) {
            let mut at = thread;
            while at < vocabulary {
                let it = &mut lists[thread];
                let token = first_token.wrapping_add(at as u32) as i32;
                insert(logits[at], token, &mut it.values, &mut it.tokens, count, &mut rest);
                at += 256;
            }
            lists[thread].rest = rest;
            thread::sync_threads();
            let mut step = 128;
            while step > 0 {
                if thread < step {
                    join(lists, thread, thread + step, count);
                }
                thread::sync_threads();
                step /= 2;
            }
            if thread == 0 {
                put!(out, to, lists[0].finish(count));
            }
            return;
        }

        let by = (1.0 / temperature as f64) as f32;
        let (seed, position) = (seeds[draft], positions[draft].wrapping_add(depth as u64));
        let mut ignored = Rest::none(0.0);
        let mut at = thread;
        while at < vocabulary {
            let it = &mut lists[thread];
            let token = first_token.wrapping_add(at as u32) as i32;
            insert(logits[at], token, &mut it.values, &mut it.tokens, clean, &mut ignored);
            at += 256;
        }
        let scores = unsafe { &mut SCORES[thread] };
        *scores = [NONE; LUCKY];
        let mut at = thread;
        while at < vocabulary {
            let (value, token) = (logits[at], first_token.wrapping_add(at as u32) as i32);
            at += 256;
            let it = &mut lists[thread];
            let mut taken = !finite(value);
            let mut k = 0;
            while k < clean {
                taken |= it.tokens[k] == token;
                k += 1;
            }
            if taken {
                continue;
            }
            let score = luck(value, by, seed, position, token);
            let mut place = LUCKY - 1;
            let (last, its) = (it.values[clean + place], it.tokens[clean + place]);
            if !better(score, token, scores[place], its) {
                rest.add(value * rest.by, 1.0);
                continue;
            }
            if its >= 0 && finite(last) {
                rest.add(last * rest.by, 1.0);
            }
            while place > 0 && better(score, token, scores[place - 1], it.tokens[clean + place - 1]) {
                scores[place] = scores[place - 1];
                it.values[clean + place] = it.values[clean + place - 1];
                it.tokens[clean + place] = it.tokens[clean + place - 1];
                place -= 1;
            }
            scores[place] = score;
            it.values[clean + place] = value;
            it.tokens[clean + place] = token;
        }
        lists[thread].rest = rest;
        thread::sync_threads();

        let mut step = 128;
        while step > 0 {
            if thread < step {
                let all = 2 * (clean + LUCKY);
                let (mut values, mut tokens, mut scores) = ([NONE; 24], [-1i32; 24], [NONE; 24]);
                let mut k = 0;
                while k < clean + LUCKY {
                    let (one, two) = (&lists[thread], &lists[thread + step]);
                    (values[k], tokens[k]) = (one.values[k], one.tokens[k]);
                    (values[clean + LUCKY + k], tokens[clean + LUCKY + k]) = (two.values[k], two.tokens[k]);
                    k += 1;
                }
                let other = lists[thread + step].rest;
                let mut it = Candidates::none(rest.by);
                it.rest = lists[thread].rest;
                it.rest.add(other.most, other.sum);
                // First the best by their values, and then by their scores.
                let mut place = 0;
                while place < clean + LUCKY {
                    let mut best = all;
                    let mut k = 0;
                    while k < all {
                        if place == clean {
                            let token = tokens[k];
                            scores[k] = if token < 0 { NONE } else { luck(values[k], by, seed, position, token) };
                        }
                        let rank = |k: usize| if place < clean { values[k] } else { scores[k] };
                        if tokens[k] >= 0 && (best == all || better(rank(k), tokens[k], rank(best), tokens[best])) {
                            best = k;
                        }
                        k += 1;
                    }
                    if best < all {
                        (it.values[place], it.tokens[place]) = (values[best], tokens[best]);
                        tokens[best] = -1;
                    }
                    place += 1;
                }
                let mut k = 0;
                while k < all {
                    if tokens[k] >= 0 && finite(values[k]) {
                        it.rest.add(values[k] * rest.by, 1.0);
                    }
                    k += 1;
                }
                lists[thread] = it;
            }
            thread::sync_threads();
            step /= 2;
        }
        if thread == 0 {
            put!(out, to, lists[0].finish(12));
        }
    }
}
