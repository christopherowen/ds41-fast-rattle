//! The choice of a draft's next token from the ranks' lists, with two others for a fork of the draft.
//!
//! Without a temperature the token is the one with the greatest logit. With one, each token on the lists has the noise
//! that the check of the draft will use too, and the choice is the token that the target model will take most likely: a
//! small network scores the tokens, or a rule compares the best one with the others.
//!
//! The paths and lines are those of include/ds41_gumbel_top8_switch.hpp of ds41-fast, at the commit in upstreams.json.

use crate::candidates::{Candidates, better, luck};
use crate::network;
use crate::noise::*;
use crate::values::{finite, finite64, less_times, share, times, times_less64};
use cuda_core::DeviceCopy;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// How many tokens take part, and how many the lists of four ranks have.
const TOKENS: usize = 16;
const POOL: usize = 48;
/// How many of the tokens are there for their logits, if the others are for their luck.
const CLEAN: usize = 12;
/// The network was made for this many depths. Later ones count as the last.
const DEPTHS: usize = 5;

/// `DsparkTop8Out` (:800)
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Choice {
    pub token: i32,
    pub second: i32,
    /// How sure the drafter is of itself, or -1.
    pub sure: f32,
    /// How probable the first two are, and the third.
    pub p: f32,
    pub second_p: f32,
    /// How far the best logit is above the second one.
    pub gap: f32,
    /// Whether it isn't the token with the greatest logit.
    pub switched: u8,
    pub count: u8,
    /// 1 if noise took part, and 2 if the network did.
    pub flags: u16,
    /// How far the first token's score is above the second's.
    pub score_gap: f32,
    pub third: i32,
    pub third_p: f32,
    pub zeros: [u32; 2],
}

/// `Top8SwitchParams` (:199): another token than the best one needs `slope * d + bias` more noise if its logit is `d`
/// lower, and `d` has to be below `most`.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Rule {
    pub slope: f64,
    pub bias: f64,
    pub most: f64,
}

/// `Top8SwitchConfig` (:205). `below` is the rule for a draft whose tokens are cut off at a probability.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Rules {
    pub below: Rule,
    pub whole: Rule,
    /// How far the drafter's logits are from the target model's.
    pub spread: f64,
    /// Whether the draft has the noise of the check, whether the network chooses, and whether some tokens are on the
    /// list for their luck.
    pub shares: bool,
    pub learned: bool,
    pub race: bool,
    /// Whether only the second token can take the place of the first. The kernel leaves the network to choose then.
    pub two: bool,
    pub rows: u8,
    pub prices: u64,
}

#[derive(Clone, Copy)]
struct Place {
    value: f32,
    token: i32,
}

impl Place {
    /// `cand_better` (:515)
    #[inline(always)]
    fn beats(self, other: Place) -> bool {
        better(self.value, self.token, other.value, other.token)
    }
}

/// The exponential, or zero if it is tiny.
#[inline(always)]
fn exp(value: f64) -> f64 {
    if value > -745.0 { value.exp() } else { 0.0 }
}

/// `b16_clamp` (include/ds41_top16_bayes_weights.hpp:315)
#[inline(always)]
fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// `b16_silu` (include/ds41_top16_bayes_weights.hpp:319)
#[inline(always)]
fn swish(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// What the lanes need to know of all tokens.
#[derive(Clone, Copy)]
struct Seen {
    count: usize,
    /// The logarithm of what the tokens left out weigh, as it is and as an f32.
    left_out: f64,
    rest: f32,
    /// How far that is above the best logit, and how far that is above the second one.
    rest_gap: f32,
    gap: f32,
    entropy: f32,
    sure: f32,
    /// The most noise, and the two best sums of a logit and its noise.
    noise: f32,
    best: f32,
    second: f32,
    best_at: usize,
}

const NOTHING: Seen = Seen {
    count: 0,
    left_out: f64::NEG_INFINITY,
    rest: 0.0,
    rest_gap: 0.0,
    gap: 0.0,
    entropy: 0.0,
    sure: 0.0,
    noise: 0.0,
    best: -1e30,
    second: -1e30,
    best_at: 0,
};

/// What one lane needs to join the lists.
struct Pool {
    places: [Place; POOL],
    used: [bool; POOL],
}

impl Pool {
    /// The best place that isn't used yet, or `POOL`.
    #[inline(always)]
    fn best(&self, count: usize) -> usize {
        let mut best = POOL;
        let mut i = 0;
        while i < count {
            if !self.used[i] && (best == POOL || self.places[i].beats(self.places[best])) {
                best = i;
            }
            i += 1;
        }
        best
    }
}

/// The logarithm of a sum of exponentials.
#[inline(always)]
fn log_of_sum(logs: &SharedArray<f64, POOL>, count: usize) -> f64 {
    let mut most = f64::NEG_INFINITY;
    let mut i = 0;
    while i < count {
        if finite64(logs[i]) && logs[i] > most {
            most = logs[i];
        }
        i += 1;
    }
    if !finite64(most) {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0;
    let mut i = 0;
    while i < count {
        if finite64(logs[i]) {
            sum += exp(logs[i] - most);
        }
        i += 1;
    }
    if sum > 0.0 && finite64(sum) { most + sum.ln() } else { f64::NEG_INFINITY }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_reduce_asym_top16_lse_pack_kernel` (include/ds41_dspark_int8_head.cuh:5007): chooses a token for each
    /// draft from the lists of up to four ranks. Lane 0 joins them. If the network is to choose, 16 lanes have a token
    /// each and one the case that it is none of them. The choice also goes to `previous`, if there is one, as the token
    /// before the next.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        ranks >= 1, ranks <= 4, lists.len() == ranks * drafts, drafts <= grid.x,
    ))]
    pub fn choose_from_lists(
        lists: &[Candidates], seeds: &[u64], positions: &[u64], temperatures: &[f32], most_likely: &[f32],
        sure: &[f32], mut out: DisjointSlice<Choice>, mut previous: DisjointSlice<i32>, rules: Rules, ranks: u32,
        drafts: u32, step: u32, first: u32,
    ) {
        static mut LISTED: SharedArray<Pool, 1> = SharedArray::UNINIT;
        static mut TAKEN: SharedArray<Place, TOKENS> = SharedArray::UNINIT;
        static mut LOGS: SharedArray<f64, POOL> = SharedArray::UNINIT;
        static mut SEEN: SharedArray<Seen, 1> = SharedArray::UNINIT;
        static mut NOISE: SharedArray<f64, TOKENS> = SharedArray::UNINIT;
        static mut WEIGHTS: SharedArray<f64, TOKENS> = SharedArray::UNINIT;
        // The tokens' logits times `by`, their noise, the sum of the two, and their probabilities without noise.
        static mut LOGITS: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SHORT_NOISE: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SHARES: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut ATTENTION: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut LAYER: SharedArray<[f32; 12], TOKENS> = SharedArray::UNINIT;
        static mut COMMON: SharedArray<f32, 12> = SharedArray::UNINIT;
        static mut RESULTS: SharedArray<f32, { TOKENS + 1 }> = SharedArray::UNINIT;

        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let (ranks, drafts) = (ranks as usize, drafts as usize);
        if draft >= drafts {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let sync = || warp::sync_mask(u32::MAX);

        let temperature = if temperatures.len() > 0 { temperatures[draft] } else { 0.0 };
        let sure = if sure.len() > 0 { sure[draft] } else { -1.0 };
        let warm = finite(temperature) && temperature > 0.0;
        let shares = rules.shares && warm;
        let by = if warm { 1.0 / temperature as f64 } else { 1.0 };
        let seed = if seeds.len() > 0 { seeds[draft] } else { 0 };
        let position = if positions.len() > 0 { positions[draft] } else { 0 }.wrapping_add(step as u64);

        // `gather_top16_lse_from_asym_ranks` (:1586) and `gather_hybrid_top16_lse_from_asym_ranks` (:1760): the best 16
        // different tokens of the lists, sorted, and what all others weigh. With `race` only twelve are the best ones.
        // The other four are the best with their noise.
        if lane == 0 {
            let pool = unsafe { &mut LISTED[0] };
            let taken = unsafe { &mut *(&raw mut TAKEN) };
            let logs = unsafe { &mut *(&raw mut LOGS) };
            let race = rules.race && shares;
            let room = if race { POOL } else { TOKENS };
            // What the tokens weigh that were on a list and aren't among the 16.
            let (mut most, mut sum) = (f64::NEG_INFINITY, 0.0f64);
            let mut many = 0;
            let mut at = 0;
            while at < ranks * 12 {
                let list = &lists[at / 12 * drafts + draft];
                let it = Place { value: list.values[at % 12], token: list.tokens[at % 12] };
                at += 1;
                if it.token < 0 || !finite(it.value) {
                    continue;
                }
                let mut same = 0;
                while same < many && pool.places[same].token != it.token {
                    same += 1;
                }
                if same < many {
                    if it.value > pool.places[same].value {
                        pool.places[same].value = it.value;
                    }
                } else if many < room {
                    pool.places[many] = it;
                    pool.used[many] = false;
                    many += 1;
                } else {
                    let mut worst = 0;
                    let mut i = 1;
                    while i < many {
                        if pool.places[worst].beats(pool.places[i]) {
                            worst = i;
                        }
                        i += 1;
                    }
                    let mut value = it.value;
                    if it.beats(pool.places[worst]) {
                        value = pool.places[worst].value;
                        pool.places[worst] = it;
                    }
                    let log = times(value as f64, by);
                    if finite64(log) {
                        if sum <= 0.0 || !finite64(most) {
                            (most, sum) = (log, 1.0);
                        } else if log > most {
                            let less = most - log;
                            sum = if less > -745.0 { sum.mul_add(less.exp(), 1.0) } else { 1.0 };
                            most = log;
                        } else {
                            sum += exp(log - most);
                        }
                    }
                }
            }
            let mut extra = if sum > 0.0 && finite64(most) { most + sum.ln() } else { f64::NEG_INFINITY };
            let mut count = 0;
            if many <= TOKENS {
                while count < many {
                    taken[count] = pool.places[count];
                    count += 1;
                }
            } else {
                while count < TOKENS {
                    if count == CLEAN {
                        let mut i = 0;
                        while i < many {
                            // From here on a token that isn't taken yet has its luck, and its logit is with the logs.
                            if !pool.used[i] {
                                let it = &mut pool.places[i];
                                logs[i] = it.value as f64;
                                it.value = luck(it.value, by as f32, seed, position, it.token);
                            }
                            i += 1;
                        }
                    }
                    let best = pool.best(many);
                    pool.used[best] = true;
                    let mut it = pool.places[best];
                    if count >= CLEAN {
                        it.value = logs[best] as f32;
                    }
                    taken[count] = it;
                    count += 1;
                }
                let mut i = 0;
                while i < many {
                    logs[i] = if pool.used[i] { f64::NEG_INFINITY } else { times(logs[i], by) };
                    i += 1;
                }
                extra = log_of_sum(logs, many);
            }

            let mut rank = 0;
            while rank < ranks {
                let rest = lists[rank * drafts + draft].rest;
                let mut log = f64::NEG_INFINITY;
                if finite(rest.log) {
                    log = rest.log as f64;
                    let its = if finite(rest.by) && rest.by > 0.0 { rest.by as f64 } else { 1.0 };
                    if finite64(by) && by > 0.0 && its != by && finite(rest.most) {
                        let most = rest.most as f64;
                        log = most.mul_add(by / its, log - most);
                    }
                }
                logs[rank] = log;
                rank += 1;
            }
            logs[ranks] = extra;
            let left_out = log_of_sum(logs, ranks + 1);

            let mut i = 1;
            while i < count {
                let it = taken[i];
                let mut at = i;
                while at > 0 && it.beats(taken[at - 1]) {
                    taken[at] = taken[at - 1];
                    at -= 1;
                }
                taken[at] = it;
                i += 1;
            }
            unsafe { SEEN[0] = Seen { count, left_out, ..NOTHING } };
        }
        sync();

        let Seen { count, left_out, .. } = unsafe { SEEN[0] };
        let token = |k: usize| unsafe { TAKEN[k % TOKENS] };
        let mut finish = |it: Choice| {
            put!(out, first as usize + draft, it);
            if previous.len() > 0 {
                put!(previous, draft, it.token);
            }
        };
        let noisy = shares && count > 1;

        // The weight of each token, and its noise.
        let mut most = if count > 0 { times(token(0).value as f64, by) } else { 0.0 };
        if finite64(left_out) && left_out > most {
            most = left_out;
        }
        if lane < TOKENS && count > 0 {
            let there = lane < count;
            let value = token(if there { lane } else { count - 1 }).value as f64;
            let log = times(value, by);
            let noise = if noisy && there {
                gumbel!(random_bits!(seed, position, token(lane).token as u32))
            } else {
                0.0
            };
            unsafe {
                WEIGHTS[lane] = if there { exp(times_less64(value, by, most)) } else { 0.0 };
                LOGITS[lane] = if there { log as f32 } else { log as f32 - 20.0 };
                NOISE[lane] = noise;
                SHORT_NOISE[lane] = noise as f32;
            }
        }
        sync();
        let score = |k: usize| unsafe { (TAKEN[k % TOKENS].value as f64).mul_add(by, NOISE[k % TOKENS]) };
        let id = |k: usize| if k < count { token(k).token } else { -1 };

        if !noisy {
            // `pick_top16_lse_from_cands` (:1915) without noise: the best tokens as they are.
            if lane == 0 {
                let mut sum = 0.0;
                let mut k = 0;
                while k < count {
                    sum += unsafe { WEIGHTS[k] };
                    k += 1;
                }
                if finite64(left_out) {
                    sum += exp(left_out - most);
                }
                let one_over = if sum > 0.0 && finite64(sum) { 1.0 / sum } else { 0.0 };
                let p = |k: usize| {
                    if k < count { share(unsafe { WEIGHTS[k % TOKENS] } * one_over) as f32 } else { 0.0 }
                };
                let gap = match count {
                    0 => 0.0,
                    1 => 1e6,
                    _ => token(0).value - token(1).value,
                };
                finish(Choice {
                    token: id(0),
                    second: id(1),
                    sure,
                    p: p(0),
                    second_p: p(1),
                    gap,
                    switched: 0,
                    count: count as u8,
                    flags: 0,
                    score_gap: gap,
                    third: id(2),
                    third_p: p(2),
                    zeros: [0; 2],
                });
            }
            return;
        }

        if !rules.learned {
            // The same function's rule: the token that is most above what the rule asks of it.
            if lane == 0 {
                let limit = if most_likely.len() > 0 { most_likely[draft] } else { 1.0 };
                let rule = if finite(limit) && limit > 0.0 && limit < 1.0 { rules.below } else { rules.whole };
                let noise = |k: usize| unsafe { NOISE[k % TOKENS] };
                let (mut margin, mut best) = (0.0f64, 0);
                let mut k = 1;
                while k < if rules.two { 2 } else { count } {
                    let lower = token(0).value as f64 - token(k).value as f64;
                    if lower < rule.most {
                        let its = (noise(k) - noise(0)) - times(rule.slope.mul_add(lower, rule.bias), by);
                        if its > margin || its == margin && its > 0.0 && token(k).token < token(best).token {
                            (margin, best) = (its, k);
                        }
                    }
                    k += 1;
                }
                // The two best scores of the others. `TOKENS` is none.
                let above = |k: usize, other: usize| {
                    other == TOKENS
                        || score(k) > score(other)
                        || score(k) == score(other) && token(k).token < token(other).token
                };
                let (mut second, mut third) = (TOKENS, TOKENS);
                let mut most = score(0);
                let mut k = 0;
                while k < count {
                    if score(k) > most {
                        most = score(k);
                    }
                    if k != best {
                        if above(k, second) {
                            (second, third) = (k, second);
                        } else if above(k, third) {
                            third = k;
                        }
                    }
                    k += 1;
                }
                let spread = if finite64(rules.spread) && rules.spread > 0.05 { rules.spread } else { 0.85 };
                let width = times(spread, by);
                let width = if width < 0.35 { 0.35 } else { width };
                let one_over = 1.0 / if width > 4.0 { 4.0 } else { width };
                let mut sum = 0.0;
                let mut k = 0;
                while k < count {
                    let weight = exp((score(k) - most) * one_over);
                    unsafe { WEIGHTS[k] = weight };
                    sum += weight;
                    k += 1;
                }
                let one_over = if sum > 0.0 && finite64(sum) { 1.0 / sum } else { 0.0 };
                // How probable it is that a token is chosen, and that none of those left out is above it.
                let p = |k: usize| {
                    if k >= count {
                        return 0.0;
                    }
                    let mut above = 1.0;
                    if finite64(left_out) {
                        let more = left_out - score(k);
                        if more > 50.0 {
                            above = 0.0;
                        } else if more > -745.0 {
                            let expected = more.exp();
                            above = if expected > 745.0 { 0.0 } else { (-expected).exp() };
                        }
                    }
                    share(unsafe { WEIGHTS[k % TOKENS] } * one_over * above) as f32
                };
                finish(Choice {
                    token: id(best),
                    second: id(second),
                    sure,
                    p: p(best),
                    second_p: p(second),
                    gap: token(0).value - token(1).value,
                    switched: (best != 0) as u8,
                    count: count as u8,
                    flags: 1,
                    score_gap: if second < TOKENS { (score(best) - score(second)) as f32 } else { 1e6 },
                    third: id(third),
                    third_p: p(third),
                    zeros: [0; 2],
                });
            }
            return;
        }

        // The network. Lane 0 first looks at all tokens, in their order.
        let depth = if (step as usize) < DEPTHS { step as usize } else { DEPTHS - 1 };
        let depth_input = depth as f32 * 0.25;
        if lane == 0 {
            let mut sum = 0.0;
            let mut k = 0;
            while k < count {
                sum += unsafe { WEIGHTS[k] };
                k += 1;
            }
            if finite64(left_out) {
                sum += exp(left_out - most);
            }
            let whole = if sum > 0.0 && finite64(sum) { most + sum.ln() } else { most } as f32;
            let (best, second) = unsafe { (LOGITS[0], LOGITS[1]) };
            let rest = if finite64(left_out) { left_out as f32 } else { best - 30.0 };
            let mut it = Seen {
                rest,
                rest_gap: clamp(rest - best, -20.0, 15.0),
                gap: clamp(best - second, 0.0, 15.0),
                noise: unsafe { SHORT_NOISE[0] },
                ..unsafe { SEEN[0] }
            };
            let (mut sum, mut entropy) = (0.0f32, 0.0f32);
            let mut k = 0;
            #[unroll]
            while k < TOKENS {
                let (logit, noise) = unsafe { (LOGITS[k], SHORT_NOISE[k]) };
                if noise > it.noise {
                    it.noise = noise;
                }
                let score = logit + noise;
                if score > it.best {
                    it.second = it.best;
                    (it.best, it.best_at) = (score, k);
                } else if score > it.second {
                    it.second = score;
                }
                let log = clamp(logit - whole, -25.0, 0.0);
                let share = log.exp();
                unsafe { (SUMS[k], SHARES[k]) = (score, share) };
                sum += share;
                entropy = less_times(entropy, share, log);
                k += 1;
            }
            let others = clamp(1.0 - clamp(sum, 0.0, 1.0), 1e-7, 1.0);
            let entropy = less_times(entropy, others, others.ln());
            it.entropy = clamp(entropy * 0.2, 0.0, 3.0);
            it.sure = if sure >= 0.0 { sure } else { unsafe { SHARES[0] } };
            unsafe { SEEN[0] = it };
        }
        sync();

        let it = unsafe { SEEN[0] };
        let mut layer = [0.0f32; 24];
        let (mut lower, mut noisier) = (0.0, 0.0);
        if lane < TOKENS {
            let (logit, first, noise, score) = unsafe { (LOGITS[lane], LOGITS[0], SHORT_NOISE[lane], SUMS[lane]) };
            lower = clamp(logit - first, -20.0, 0.0);
            noisier = clamp(noise - unsafe { SHORT_NOISE[0] }, -15.0, 15.0);
            let below = clamp(score - it.best, -20.0, 0.0);
            let rival = if lane == it.best_at { it.second } else { it.best };
            unsafe { ATTENTION[lane] = below.exp() };
            let input = [
                lower * 0.25,
                noisier * 0.25,
                clamp(noise - it.noise, -15.0, 0.0) * 0.25,
                below * 0.25,
                clamp(score - rival, -15.0, 15.0) * 0.25,
                clamp(score - it.rest, -15.0, 20.0) * 0.2,
                unsafe { SHARES[lane] },
                if lane == 0 { 1.0 } else { 0.0 },
                it.rest_gap * 0.2,
                it.gap * 0.25,
                depth_input,
                it.sure,
            ];
            let mut k = 0;
            #[unroll]
            while k < 24 {
                let mut sum = network::FIRST_BIAS[k];
                let mut c = 0;
                #[unroll]
                while c < 12 {
                    sum = network::FIRST[k][c].mul_add(input[c], sum);
                    c += 1;
                }
                layer[k] = swish(sum);
                if k < 12 {
                    unsafe { LAYER[lane][k] = layer[k] };
                }
                k += 1;
            }
        }
        sync();

        // Of twelve numbers for each token, six go on as their greatest and six as their mean.
        if lane < 12 {
            let mut sum = 0.0f32;
            let mut most = -1e30f32;
            let mut k = 0;
            #[unroll]
            while k < TOKENS {
                let its = unsafe { LAYER[k][lane] };
                most = if its > most { its } else { most };
                sum += unsafe { ATTENTION[k] };
                k += 1;
            }
            let by = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let mut mean = 0.0f32;
            let mut k = 0;
            #[unroll]
            while k < TOKENS {
                mean = unsafe { (ATTENTION[k] * by).mul_add(LAYER[k][lane], mean) };
                k += 1;
            }
            unsafe { COMMON[lane] = if lane < 6 { most } else { mean } };
        }
        sync();

        if lane < TOKENS {
            let mut score = network::SKIP_LOGIT[depth].mul_add(lower, network::LAST_BIAS);
            score = network::SKIP_NOISE[depth].mul_add(noisier, score);
            let mut k = 0;
            #[unroll]
            while k < 12 {
                let mut sum = network::SECOND_BIAS[k];
                let mut c = 0;
                #[unroll]
                while c < 36 {
                    let its = if c < 24 { layer[c % 24] } else { unsafe { COMMON[c % 12] } };
                    sum = network::SECOND[k][c].mul_add(its, sum);
                    c += 1;
                }
                score = network::LAST[k].mul_add(swish(sum), score);
                k += 1;
            }
            unsafe { RESULTS[lane] = score };
        } else if lane == TOKENS {
            let of_all = [
                clamp(it.rest - it.best, -20.0, 15.0) * 0.2,
                it.rest_gap * 0.2,
                it.gap * 0.25,
                it.entropy,
                depth_input,
                it.sure,
            ];
            let mut score = network::OTHER_LAST_BIAS;
            let mut k = 0;
            #[unroll]
            while k < 8 {
                let mut sum = network::OTHER_BIAS[k];
                let mut c = 0;
                #[unroll]
                while c < 18 {
                    let its = if c < 12 { unsafe { COMMON[c % 12] } } else { of_all[c % 6] };
                    sum = network::OTHER_FIRST[k][c].mul_add(its, sum);
                    c += 1;
                }
                score = network::OTHER_LAST[k].mul_add(swish(sum), score);
                k += 1;
            }
            unsafe { RESULTS[lane] = score };
        }
        sync();

        if lane == 0 {
            let mut most = unsafe { RESULTS[0] };
            let mut k = 1;
            #[unroll]
            while k <= TOKENS {
                let its = unsafe { RESULTS[k] };
                most = if its > most { its } else { most };
                k += 1;
            }
            let mut sum = 0.0f32;
            let mut k = 0;
            #[unroll]
            while k <= TOKENS {
                unsafe {
                    RESULTS[k] = (RESULTS[k] - most).exp();
                    sum += RESULTS[k];
                }
                k += 1;
            }
            let one_over = 1.0 / sum;
            // The three best ones. `TOKENS` is none.
            let (mut best, mut second, mut third) = (TOKENS, TOKENS, TOKENS);
            let (mut best_p, mut second_p, mut third_p) = (-1.0f32, -1.0f32, -1.0f32);
            let mut k = 0;
            while k < count {
                let its = unsafe { RESULTS[k] } * one_over;
                if its > best_p {
                    (third, second, best) = (second, best, k);
                    (third_p, second_p, best_p) = (second_p, best_p, its);
                } else if its > second_p {
                    (third, second) = (second, k);
                    (third_p, second_p) = (second_p, its);
                } else if its > third_p {
                    (third, third_p) = (k, its);
                }
                k += 1;
            }
            if best == TOKENS {
                best = 0;
                best_p = unsafe { RESULTS[0] } * one_over;
            }
            finish(Choice {
                token: id(best),
                second: id(second),
                sure,
                p: best_p,
                second_p: if second < TOKENS { second_p } else { 0.0 },
                gap: token(0).value - token(1).value,
                switched: (best != 0) as u8,
                count: count as u8,
                flags: 3,
                score_gap: if second < TOKENS { (score(best) - score(second)) as f32 } else { 1e6 },
                third: id(third),
                third_p: if third < TOKENS { third_p } else { 0.0 },
                zeros: [0; 2],
            });
        }
    }
}
