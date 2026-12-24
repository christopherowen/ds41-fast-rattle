//! The choice of a draft's next token from the ranks' lists, with two others for a fork of the draft.
//!
//! Without a temperature the token is the one with the greatest logit. With one, each token of the lists has the noise
//! that the check of the draft will use too, and the choice is the token that the target model will take most likely: a
//! small network scores the tokens, or a rule compares the best one with the others.
//!
//! The paths and lines are those of ds41-fast.

use crate::network;
use crate::parts::{Word, product_f64};
use crate::picks::*;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Release, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, fence, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::put;

/// How many tokens take part, and how many the lists of four ranks have.
const TOKENS: usize = 16;
const POOL: usize = 4 * PLACES;
/// How many tokens a mailbox has room for.
const MAIL: usize = 16 * 32;
/// The network was made for this many depths. Later ones count as the last.
const DEPTHS: usize = 5;
/// An exponential below that of this is zero.
const TINY: f64 = -745.0;
const ALL: u32 = u32::MAX;

/// `DsparkTop8Out` (include/ds41_gumbel_top8_switch.hpp:800)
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

const NOBODY: Choice = Choice {
    token: -1,
    second: -1,
    sure: 0.0,
    p: 0.0,
    second_p: 0.0,
    gap: 0.0,
    switched: 0,
    count: 0,
    flags: 0,
    score_gap: 0.0,
    third: -1,
    third_p: 0.0,
    zeros: [0; 2],
};

/// `DsparkStreamMailbox` (include/ds41_engram_draft_prefetch.hpp:179), from which the CPU reads the draft as it grows.
#[repr(C, align(64))]
pub struct Mailbox {
    pub generation: Word<u64>,
    pub drafts: Word<i32>,
    pub depths: Word<i32>,
    /// How many tokens there are.
    pub steps: SystemAtomicU32,
    pub space: [Word<u32>; 11],
    pub tokens: [Word<i32>; MAIL],
    pub seconds: [Word<i32>; MAIL],
    pub thirds: [Word<i32>; MAIL],
}

/// `DraftPublication` (include/ds41_dspark_fast_body.cuh:181), which a kernel writes before each draft.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Publication {
    /// A choice for each step.
    pub choices: *const Word<Choice>,
    /// The number of the draft, times 16, and how many steps it has.
    pub steps: *const u64,
    pub draft: u64,
}

// SAFETY: the kernel that writes it ends before this one starts.
unsafe impl Sync for Publication {}

/// `Top8SwitchParams` (include/ds41_gumbel_top8_switch.hpp:199): another token than the best one needs
/// `slope * d + bias` more noise if its logit is `d` lower, and `d` has to be below `limit`.
#[derive(Clone, Copy)]
struct Rule {
    slope: f64,
    bias: f64,
    limit: f64,
}

#[inline(always)]
fn finite_f64(value: f64) -> bool {
    value.abs() < f64::INFINITY
}

/// `bv_clamp01` (include/ds41_block_verify.hpp:80)
#[inline(always)]
fn probability(value: f64) -> f64 {
    if !finite_f64(value) || value < 0.0 {
        0.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

/// The exponential, or zero if it is tiny.
#[inline(always)]
fn exp_or_zero(value: f64) -> f64 {
    if value > TINY { value.exp() } else { 0.0 }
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

#[inline(always)]
fn from_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// `bitonic_sort_16_desc` (include/ds41_dspark_fast_body.cuh:950): sorts the picks of the first 16 lanes, the best one
/// first.
#[inline(always)]
fn sort(mut mine: Pick, lane: usize) -> Pick {
    const HALF: u32 = 0xFFFF;
    let mut size = 2;
    while size <= 16 {
        let up = size < 16 && lane & size != 0;
        let mut other = size / 2;
        while other > 0 {
            let its = Pick::new(
                warp::shuffle_xor_f32_sync(HALF, mine.value, other as u32),
                warp::shuffle_xor_sync(HALF, mine.token as u32, other as u32) as i32,
            );
            // Which of the two the lane keeps.
            let better = (lane & other != 0) == up;
            if its.beats(mine) == better {
                mine = its;
            }
            other /= 2;
        }
        size *= 2;
    }
    mine
}

/// A list's token `k`, if there is one.
#[inline(always)]
fn listed(list: &Found, k: usize) -> Pick {
    let (value, token) = (list.values[k], list.tokens[k]);
    if token >= 0 && finite(value) { Pick::new(value, token) } else { Pick::NONE }
}

/// The logarithm of a sum of exponentials, as the greatest exponent and a factor of its exponential.
struct Sum {
    most: f64,
    sum: f64,
}

impl Sum {
    #[inline(always)]
    fn add(&mut self, exponent: f64) {
        if !finite_f64(exponent) {
            return;
        }
        if self.sum <= 0.0 || !finite_f64(self.most) {
            (self.most, self.sum) = (exponent, 1.0);
        } else if exponent > self.most {
            let less = self.most - exponent;
            self.sum = if less > TINY { self.sum.mul_add(less.exp(), 1.0) } else { 1.0 };
            self.most = exponent;
        } else {
            let less = exponent - self.most;
            if less > TINY {
                self.sum += less.exp();
            }
        }
    }
}

/// Writes a choice for the CPU, if it is to see this draft.
#[inline(always)]
fn publish(it: &Choice, step: usize, mailbox: &[Mailbox], publication: &[Publication]) {
    if publication.len() > 0 {
        let to = &publication[0];
        // SAFETY: the kernel that wrote the pointers took them from a slot that has a choice for each step.
        unsafe {
            (*to.choices.add(step)).set(*it);
            ptx_asm!("st.release.sys.global.u64 [%0], %1;", in("l") to.steps, in("l") to.draft << 4 | (step + 1) as u64,
                clobber("memory"));
        }
    } else if mailbox.len() > 0 {
        let to = &mailbox[0];
        to.tokens[step].set(it.token);
        to.seconds[step].set(it.second);
        to.thirds[step].set(it.third);
        fence::threadfence_system();
        to.steps.store((step + 1) as u32, Release);
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_reduce_asym_top16_lse_pack_p17f_kernel` (include/ds41_dspark_fast_body.cuh:2151): chooses a token for
    /// each draft from the lists of four ranks, or of one. With `weights` it is the kernel with `B2`, in which those of
    /// an adapter take the place of the network at a temperature of one.
    ///
    /// `apart` is the place of the second draft's choice if there are two for one request, or -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        lists.len() == ranks * drafts, ranks >= 1, ranks <= 4, step < 512, drafts <= grid.x,
    ))]
    pub fn choose_drafts(
        lists: &[Found], seeds: &[u64], positions: &[u64], temperatures: &[f32], most_likely: &[f32], sure: &[f32],
        mut choices: DisjointSlice<Choice>, mut previous: DisjointSlice<i32>, mailbox: &[Mailbox],
        publication: &[Publication], weights: &[u16], context: &[f32], slope_below: f64, bias_below: f64,
        limit_below: f64, slope: f64, bias: f64, limit: f64, spread: f64, shares: bool, learned: bool, race: bool,
        two: bool, ranks: u32, drafts: u32, step: u32, first: u32, stride: u32, apart: i32,
    ) {
        static mut TAKEN: SharedArray<Place, TOKENS> = SharedArray::UNINIT;
        static mut LISTED: SharedArray<Pick, POOL> = SharedArray::UNINIT;
        static mut USED: SharedArray<bool, POOL> = SharedArray::UNINIT;
        static mut EXPONENTIALS: SharedArray<f64, POOL> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f64, TOKENS> = SharedArray::UNINIT;
        static mut NOISE: SharedArray<f64, TOKENS> = SharedArray::UNINIT;
        static mut RESTS: SharedArray<f64, 5> = SharedArray::UNINIT;
        static mut WEIGHTS: SharedArray<f64, { TOKENS + 1 }> = SharedArray::UNINIT;
        static mut WHOLE: SharedArray<f64, 1> = SharedArray::UNINIT;
        static mut COUNT: SharedArray<usize, 1> = SharedArray::UNINIT;
        // The tokens' logits times `by`, their noise, the sum of the two, and their probabilities without noise.
        static mut LOGITS: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SHORT_NOISE: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SHARES: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut SEEN: SharedArray<Seen, 1> = SharedArray::UNINIT;
        static mut ATTENTION: SharedArray<f32, TOKENS> = SharedArray::UNINIT;
        static mut ATTENTION_BY: SharedArray<f32, 1> = SharedArray::UNINIT;
        static mut LAYER: SharedArray<[f32; 12], TOKENS> = SharedArray::UNINIT;
        static mut GREATEST: SharedArray<f32, 6> = SharedArray::UNINIT;
        static mut MEAN: SharedArray<f32, 6> = SharedArray::UNINIT;
        static mut RESULTS: SharedArray<f32, { TOKENS + 1 }> = SharedArray::UNINIT;
        static mut CHANCES: SharedArray<f32, { TOKENS + 1 }> = SharedArray::UNINIT;

        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let (ranks, drafts, step) = (ranks as usize, drafts as usize, step as usize);
        if draft >= drafts {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        // The second of two drafts for one request has its place elsewhere, and the CPU doesn't see it.
        let place = if apart >= 0 && draft == 1 { apart as usize } else { first as usize + draft };
        let seen = draft == 0 && (drafts == 1 || apart >= 0);
        let sync = || warp::sync_mask(ALL);

        let temperature = if temperatures.len() > 0 { temperatures[draft] } else { 0.0 };
        let likely = if most_likely.len() > 0 { most_likely[draft] } else { 1.0 };
        let sure = if sure.len() > 0 { sure[draft] } else { -1.0 };
        let shares = shares && warm(temperature);
        let race = race && shares;
        let adapted = weights.len() > 0 && temperature == 1.0 && ranks == 4 && !race;
        let by = if warm(temperature) { 1.0 / temperature as f64 } else { 1.0 };
        let noise = Noise {
            by: by as f32,
            seed: if seeds.len() > 0 { seeds[draft] } else { 0 },
            position: if positions.len() > 0 { positions[draft] } else { 0 }.wrapping_add(step as u64),
        };
        let list = |rank: usize| &lists[rank * drafts + draft];

        // Four ranks have 12, 2, 1 and 1 tokens, and one rank has 12. Then each of 16 lanes takes one.
        let mut tidy = ranks == 4 || ranks == 1;
        if ranks == 4 {
            let (rank, k) = if lane < 10 { (1, 2 + lane) } else if lane < 21 { (2, lane - 9) } else { (3, lane - 20) };
            tidy = !warp::any_sync(ALL, listed(list(rank), k).token >= 0);
        }
        let mut count = 0;
        let mut done = false;
        // What isn't among the 16 tokens but was on a list. Only lane 0 knows it.
        let mut extra = f64::NEG_INFINITY;
        if tidy {
            let mut double = false;
            if lane < TOKENS {
                let (rank, k) = if ranks == 1 || lane < 12 {
                    (0, lane)
                } else if lane < 14 {
                    (1, lane - 12)
                } else {
                    (lane - 12, 0)
                };
                let mine = sort(if k < PLACES { listed(list(rank), k) } else { Pick::NONE }, lane);
                let same = warp::match_any_sync(0xFFFF, mine.token as u32);
                double = warp::any_sync(0xFFFF, mine.token >= 0 && same & (same - 1) != 0);
                count = warp::ballot_sync(0xFFFF, mine.token >= 0).count_ones();
                unsafe { TAKEN[lane] = Place { value: mine.value, token: mine.token } };
            }
            done = warp::shuffle(double as u32, 0) == 0;
            count = warp::shuffle(count, 0);
        } else if race && ranks == 4 {
            // All lists are full. The best 12 go on, and four of the others by a race.
            let at = |k: usize| if k < POOL { listed(list(k / PLACES), k % PLACES) } else { Pick::NONE };
            let mut mine = [at(lane), at(lane + 32)];
            unsafe {
                LISTED[lane] = mine[0];
                if lane < 16 {
                    LISTED[lane + 32] = mine[1];
                }
            }
            sync();
            let mut double = false;
            let mut k = 0;
            while k < POOL.min(lane + 32) {
                let its = unsafe { LISTED[k] }.token;
                double |= k < lane && mine[0].token >= 0 && its == mine[0].token;
                double |= mine[1].token >= 0 && its == mine[1].token;
                k += 1;
            }
            let double = warp::any_sync(ALL, double);
            let total = warp::ballot_sync(ALL, mine[0].token >= 0).count_ones()
                + warp::ballot_sync(ALL, mine[1].token >= 0).count_ones();
            if !double && total > 16 {
                each!(K in [0 1 2 3 4 5 6 7 8 9 10 11] {
                    let best = best(&mine).best_of_warp::<false>();
                    if lane == 0 {
                        unsafe { TAKEN[K] = Place { value: best.value, token: best.token } };
                    }
                    remove(&mut mine, best.token);
                });
                mine = [mine[0].race(noise), mine[1].race(noise)];
                // A tiny temperature makes some lucks infinite or not a number. Lane 0 takes care of those below.
                let odd = |it: Pick| it.token >= 0 && !finite(it.key);
                if !warp::any_sync(ALL, odd(mine[0]) || odd(mine[1])) {
                    each!(K in [12 13 14 15] {
                        let best = best(&mine).best_of_warp::<true>();
                        if lane == 0 {
                            unsafe { TAKEN[K] = Place { value: best.value, token: best.token } };
                        }
                        remove(&mut mine, best.token);
                    });
                    sync();
                    if lane < TOKENS {
                        let it = sort(unsafe { TAKEN[lane] }.pick(), lane);
                        unsafe { TAKEN[lane] = Place { value: it.value, token: it.token } };
                    }
                    let scaled = [product_f64(mine[0].value as f64, by), product_f64(mine[1].value as f64, by)];
                    let exponent = |k: usize| if mine[k].token >= 0 { scaled[k] } else { f64::NEG_INFINITY };
                    let (one, two) = (exponent(0), exponent(1));
                    let mut most = if one > two { one } else { two };
                    each!(OTHER in [16 8 4 2 1] {
                        let its = warp::shuffle_xor_f64(most, OTHER as u32);
                        most = if its > most { its } else { most };
                    });
                    if finite_f64(most) {
                        let of = |k: usize| {
                            let there = mine[k].token >= 0 && finite_f64(scaled[k]);
                            if there { exp_or_zero(scaled[k] - most) } else { 0.0 }
                        };
                        unsafe {
                            EXPONENTIALS[lane] = of(0);
                            if lane < 16 {
                                EXPONENTIALS[lane + 32] = of(1);
                            }
                        }
                        sync();
                        if lane == 0 {
                            let mut sum = 0.0;
                            let mut k = 0;
                            #[unroll]
                            while k < POOL {
                                sum += unsafe { EXPONENTIALS[k] };
                                k += 1;
                            }
                            if sum > 0.0 && finite_f64(sum) {
                                extra = most + sum.ln();
                            }
                        }
                    }
                    count = 16;
                    done = true;
                }
            }
        }

        if !done {
            // Any other lists: lane 0 takes one token after another.
            sync();
            if lane == 0 {
                let taken = unsafe { &mut *(&raw mut TAKEN) };
                let mut n = 0usize;
                if race {
                    let pool = unsafe { &mut *(&raw mut LISTED) };
                    let used = unsafe { &mut *(&raw mut USED) };
                    let mut m = 0usize;
                    let mut at = 0usize;
                    while at < ranks * PLACES {
                        let it = listed(list(at / PLACES), at % PLACES);
                        at += 1;
                        if it.token < 0 {
                            continue;
                        }
                        let mut i = 0;
                        while i < m && pool[i].token != it.token {
                            i += 1;
                        }
                        if i < m {
                            if it.value > pool[i].value {
                                pool[i] = it;
                            }
                        } else {
                            pool[m] = it;
                            used[m] = false;
                            m += 1;
                        }
                    }
                    // The best one that isn't used yet, or `POOL`.
                    macro_rules! next {
                        () => {{
                            let mut best = POOL;
                            let mut i = 0;
                            while i < m {
                                if !used[i] && (best == POOL || pool[i].beats(pool[best])) {
                                    best = i;
                                }
                                i += 1;
                            }
                            best
                        }};
                    }
                    if m <= TOKENS {
                        while n < m {
                            taken[n] = Place { value: pool[n].value, token: pool[n].token };
                            n += 1;
                        }
                    } else {
                        while n < TOKENS {
                            if n == PLACES {
                                let mut i = 0;
                                while i < m {
                                    if !used[i] {
                                        pool[i] = pool[i].race(noise);
                                    }
                                    i += 1;
                                }
                            }
                            let best = next!();
                            if best == POOL {
                                break;
                            }
                            used[best] = true;
                            taken[n] = Place { value: pool[best].value, token: pool[best].token };
                            n += 1;
                        }
                        let mut most = f64::NEG_INFINITY;
                        let mut i = 0;
                        while i < m {
                            let x = product_f64(pool[i].value as f64, by);
                            if !used[i] && finite_f64(x) && x > most {
                                most = x;
                            }
                            i += 1;
                        }
                        if finite_f64(most) {
                            let mut sum = 0.0;
                            let mut i = 0;
                            while i < m {
                                let x = product_f64(pool[i].value as f64, by);
                                if !used[i] && finite_f64(x) && x - most > TINY {
                                    sum += (x - most).exp();
                                }
                                i += 1;
                            }
                            if sum > 0.0 && finite_f64(sum) {
                                extra = most + sum.ln();
                            }
                        }
                    }
                } else {
                    let mut rest = Sum { most: f64::NEG_INFINITY, sum: 0.0 };
                    let mut at = 0usize;
                    while at < ranks * PLACES {
                        let it = listed(list(at / PLACES), at % PLACES);
                        at += 1;
                        if it.token < 0 {
                            continue;
                        }
                        let mut i = 0;
                        while i < n && taken[i].token != it.token {
                            i += 1;
                        }
                        let it = Place { value: it.value, token: it.token };
                        if i < n {
                            if it.value > taken[i].value {
                                taken[i].value = it.value;
                            }
                        } else if n < TOKENS {
                            taken[n] = it;
                            n += 1;
                        } else {
                            let mut worst = 0;
                            let mut i = 1;
                            while i < n {
                                if taken[worst].pick().beats(taken[i].pick()) {
                                    worst = i;
                                }
                                i += 1;
                            }
                            let mut out = it.value;
                            if it.pick().beats(taken[worst].pick()) {
                                out = taken[worst].value;
                                taken[worst] = it;
                            }
                            rest.add(product_f64(out as f64, by));
                        }
                    }
                    if rest.sum > 0.0 && finite_f64(rest.most) {
                        extra = rest.most + rest.sum.ln();
                    }
                }
                let mut i = 1;
                while i < n {
                    let it = taken[i];
                    let mut at = i;
                    while at > 0 && it.pick().beats(taken[at - 1].pick()) {
                        taken[at] = taken[at - 1];
                        at -= 1;
                    }
                    taken[at] = it;
                    i += 1;
                }
                unsafe { COUNT[0] = n };
            }
            sync();
            count = unsafe { COUNT[0] } as u32;
        }
        let count = count as usize;
        let token = |k: usize| unsafe { TAKEN[k % TOKENS] };
        let mut finish = |it: Choice| {
            put!(choices, place, it);
            if previous.len() > 0 {
                put!(previous, draft, it.token);
            }
            if seen {
                publish(&it, step, mailbox, publication);
            }
        };
        if count == 0 {
            if lane == 0 {
                finish(Choice { sure, ..NOBODY });
            }
            return;
        }

        // What the ranks left out, for this temperature.
        if lane < ranks {
            let rest = list(lane).rest;
            let mut log = f64::NEG_INFINITY;
            if finite(rest.log) {
                log = rest.log as f64;
                let its = if finite(rest.by) && rest.by > 0.0 { rest.by as f64 } else { 1.0 };
                if finite_f64(by) && by > 0.0 && its != by && finite(rest.most) {
                    let most = rest.most as f64;
                    log = most.mul_add(by / its, log - most);
                }
            }
            unsafe { RESTS[lane] = log };
        }
        if lane == 0 {
            unsafe { RESTS[ranks] = extra };
        }
        sync();
        let mut most = f64::NEG_INFINITY;
        each!(K in [0 1 2 3 4] {
            if K <= ranks {
                let rest = unsafe { RESTS[K] };
                if finite_f64(rest) && rest > most {
                    most = rest;
                }
            }
        });
        if lane <= ranks {
            let rest = unsafe { RESTS[lane] };
            let part = if finite_f64(most) && finite_f64(rest) { exp_or_zero(rest - most) } else { 0.0 };
            unsafe { WEIGHTS[lane] = part };
        }
        sync();
        if lane == 0 {
            let mut left_out = f64::NEG_INFINITY;
            if finite_f64(most) {
                let mut sum = 0.0;
                let mut k = 0;
                while k <= ranks {
                    sum += unsafe { WEIGHTS[k] };
                    k += 1;
                }
                if sum > 0.0 && finite_f64(sum) {
                    left_out = most + sum.ln();
                }
            }
            unsafe { WHOLE[0] = left_out };
        }
        sync();
        let left_out = unsafe { WHOLE[0] };

        // The weight of each token, and in the last place that of all others.
        let noisy = shares && count > 1;
        let mut most = product_f64(token(0).value as f64, by);
        if finite_f64(left_out) && left_out > most {
            most = left_out;
        }
        if lane < TOKENS {
            let last = lane >= count;
            let scaled = product_f64(token(if last { count - 1 } else { lane }).value as f64, by);
            unsafe { WEIGHTS[lane] = if last { 0.0 } else { exp_or_zero(scaled - most) } };
            if noisy {
                let its = if last { 0.0 } else { noise.exact(token(lane).token as u32) };
                unsafe {
                    NOISE[lane] = its;
                    SHORT_NOISE[lane] = its as f32;
                    LOGITS[lane] = if last { scaled as f32 - 20.0 } else { scaled as f32 };
                }
            }
        } else if lane == TOKENS {
            unsafe { WEIGHTS[lane] = if finite_f64(left_out) { exp_or_zero(left_out - most) } else { 0.0 } };
        }
        sync();

        if !noisy {
            if lane == 0 {
                let mut sum = 0.0;
                let mut k = 0;
                while k < count {
                    sum += unsafe { WEIGHTS[k] };
                    k += 1;
                }
                let sum = sum + unsafe { WEIGHTS[TOKENS] };
                let one_over = if sum > 0.0 && finite_f64(sum) { 1.0 / sum } else { 0.0 };
                let id = |k: usize| if count > k { token(k).token } else { -1 };
                let p = |k: usize| {
                    if count > k { probability(unsafe { WEIGHTS[k] } * one_over) as f32 } else { 0.0 }
                };
                let gap = if count > 1 { token(0).value - token(1).value } else { 1e6 };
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

        if !adapted && (!learned || two) {
            // The rule. With `two` only the second token can take the place of the best one.
            if lane == 0 {
                let mut k = 0;
                while k < count {
                    unsafe { SCORES[k] = (token(k).value as f64).mul_add(by, NOISE[k]) };
                    k += 1;
                }
                let score = |k: usize| unsafe { SCORES[k % TOKENS] };
                let rule = if finite(likely) && likely > 0.0 && likely < 1.0 {
                    Rule { slope: slope_below, bias: bias_below, limit: limit_below }
                } else {
                    Rule { slope, bias, limit }
                };
                let (mut margin, mut best) = (0.0f64, 0usize);
                let mut k = 1;
                while k < if two { 2 } else { count } {
                    let lower = token(0).value as f64 - token(k).value as f64;
                    if lower < rule.limit {
                        let more = unsafe { NOISE[k] - NOISE[0] };
                        let its = more - product_f64(rule.slope.mul_add(lower, rule.bias), by);
                        if its > margin || its == margin && its > 0.0 && token(k).token < token(best).token {
                            (margin, best) = (its, k);
                        }
                    }
                    k += 1;
                }
                // The two best scores of the others. `TOKENS` is none.
                let (mut second, mut third) = (TOKENS, TOKENS);
                let (mut second_score, mut third_score) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                let mut k = 0;
                while k < count {
                    let its = score(k);
                    if k != best {
                        if second == TOKENS
                            || its > second_score
                            || its == second_score && token(k).token < token(second).token
                        {
                            (third, third_score) = (second, second_score);
                            (second, second_score) = (k, its);
                        } else if third == TOKENS
                            || its > third_score
                            || its == third_score && token(k).token < token(third).token
                        {
                            (third, third_score) = (k, its);
                        }
                    }
                    k += 1;
                }
                let width = if finite_f64(spread) && spread > 0.05 { spread } else { 0.85 } * by;
                let width = if width < 0.35 { 0.35 } else { width };
                let one_over = 1.0 / if width > 4.0 { 4.0 } else { width };
                let mut most = score(0);
                let mut k = 1;
                while k < count {
                    most = if score(k) > most { score(k) } else { most };
                    k += 1;
                }
                let mut sum = 0.0;
                let mut k = 0;
                while k < count {
                    let weight = exp_or_zero((score(k) - most) * one_over);
                    unsafe { WEIGHTS[k] = weight };
                    sum += weight;
                    k += 1;
                }
                let one_over = if sum > 0.0 && finite_f64(sum) { 1.0 / sum } else { 0.0 };
                // How probable it is that a token is chosen, and that none of those left out is above it.
                let p = |k: usize| {
                    if k >= count {
                        return 0.0;
                    }
                    let mut above = 1.0;
                    if finite_f64(left_out) {
                        let more = left_out - score(k);
                        if more > 50.0 {
                            above = 0.0;
                        } else if more > TINY {
                            let expected = more.exp();
                            above = if expected > 745.0 { 0.0 } else { (-expected).exp() };
                        }
                    }
                    probability(unsafe { WEIGHTS[k] } * one_over * above) as f32
                };
                let id = |k: usize| if k < TOKENS { token(k).token } else { -1 };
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
                    score_gap: if second < TOKENS { (score(best) - second_score) as f32 } else { 1e6 },
                    third: id(third),
                    third_p: p(third),
                    zeros: [0; 2],
                });
            }
            return;
        }

        if lane == 0 {
            let mut sum = 0.0;
            let mut k = 0;
            while k < count {
                sum += unsafe { WEIGHTS[k] };
                k += 1;
            }
            let sum = sum + unsafe { WEIGHTS[TOKENS] };
            unsafe { WHOLE[0] = if sum > 0.0 && finite_f64(sum) { most + sum.ln() } else { most } };
        }
        sync();

        // The logarithm of a token's probability without noise.
        let whole = unsafe { WHOLE[0] } as f32;
        let log_share = |k: usize| {
            let logit = unsafe { LOGITS[k] };
            if finite(logit) && finite(whole) {
                clamp(logit - whole, -25.0, 0.0)
            } else if k == 0 {
                0.0
            } else {
                -25.0
            }
        };
        if lane < TOKENS {
            unsafe {
                let (logit, noise) = (LOGITS[lane], SHORT_NOISE[lane]);
                SHARES[lane] = log_share(lane).exp();
                SUMS[lane] = if finite(logit) { logit } else { -1e30 } + noise;
            }
        }
        sync();

        let depth = if step >= DEPTHS { DEPTHS - 1 } else { step };
        if lane == 0 {
            let (first, second) = unsafe { (LOGITS[0], LOGITS[1]) };
            let short = left_out as f32;
            let rest = if finite_f64(left_out) && finite(short) {
                short
            } else if finite(first) {
                first - 30.0
            } else {
                -30.0
            };
            let mut it = Seen {
                rest,
                rest_gap: if finite(first) && finite(rest) { clamp(rest - first, -20.0, 15.0) } else { -20.0 },
                gap: if finite(first) && finite(second) { clamp(first - second, 0.0, 15.0) } else { 15.0 },
                depth: depth as f32 * 0.25,
                entropy: 0.0,
                sure: 0.0,
                noise: unsafe { SHORT_NOISE[0] },
                best: -1e30,
                second: -1e30,
                best_at: 0,
            };
            let (mut sum, mut entropy) = (0.0f32, 0.0f32);
            let mut k = 0;
            #[unroll]
            while k < TOKENS {
                if !adapted {
                    let (noise, score) = unsafe { (SHORT_NOISE[k], SUMS[k]) };
                    it.noise = if noise > it.noise { noise } else { it.noise };
                    if score > it.best {
                        it.second = it.best;
                        (it.best, it.best_at) = (score, k);
                    } else if score > it.second {
                        it.second = score;
                    }
                }
                let share = unsafe { SHARES[k] };
                sum += share;
                entropy = (-share).mul_add(log_share(k), entropy);
                k += 1;
            }
            let others = clamp(1.0 - clamp(sum, 0.0, 1.0), 1e-7, 1.0);
            let entropy = (-others).mul_add(others.ln(), entropy);
            it.entropy = clamp(entropy * 0.2, 0.0, 3.0);
            it.sure = if sure >= 0.0 { sure } else { unsafe { SHARES[0] } };
            unsafe { SEEN[0] = it };
        }
        sync();
        let it = unsafe { SEEN[0] };

        if adapted {
            // `context_term` and `residual` (include/ds41_dspark_b2_adapter.hpp:106): what the adapter adds to a logit.
            if lane < 6 + 16 {
                let context = &context[(draft * stride as usize + step) * 16..][..16];
                let row = if lane < 6 { CONTEXT + lane * 16 } else { MIDDLE + (lane - 6) * 24 };
                let mut sum = if lane < 6 { 0.0 } else { from_bf16(weights[BIAS + lane - 6]) };
                let mut k = 0;
                #[unroll]
                while k < 16 {
                    sum = context[k].mul_add(from_bf16(weights[row + k]), sum);
                    k += 1;
                }
                unsafe {
                    if lane < 6 {
                        GREATEST[lane] = sum;
                    } else {
                        ATTENTION[lane - 6] = sum;
                    }
                }
            }
            sync();
            if lane < TOKENS {
                let (logit, first, second) = unsafe { (LOGITS[lane], LOGITS[0], LOGITS[1]) };
                let mut more = 0.0;
                if (token(lane).token as u32) < VOCABULARY as u32 {
                    let row = EMBEDDING + token(lane).token as usize * 6;
                    let mut score = 0.0f32;
                    each!(K in [0 1 2 3 4 5] {
                        score = unsafe { GREATEST[K] }.mul_add(from_bf16(weights[row + K]), score);
                    });
                    let features = [
                        (logit - first).max(-20.0) * 0.25,
                        unsafe { SHARES[lane] },
                        lane as f32 / 15.0,
                        (logit - if lane == 0 { second } else { first }).max(-15.0).min(15.0) * 0.25,
                        it.entropy,
                        (step as f32 * 0.25).min(1.0),
                        if lane == 0 { 1.0 } else { 0.0 },
                        (first - second).min(15.0) * 0.25,
                    ];
                    let mut m = 0;
                    #[unroll]
                    while m < 16 {
                        let mut sum = unsafe { ATTENTION[m] };
                        each!(K in [0 1 2 3 4 5 6 7] {
                            sum = features[K].mul_add(from_bf16(weights[MIDDLE + m * 24 + 16 + K]), sum);
                        });
                        score = from_bf16(weights[RESULT + m]).mul_add(sum.max(0.0), score);
                        m += 1;
                    }
                    more = crate::parts::tanh(score);
                }
                let score = (logit + more) + unsafe { SHORT_NOISE[lane] };
                unsafe { RESULTS[lane] = if lane < count { score } else { NONE } };
            } else if lane == TOKENS {
                unsafe { RESULTS[lane] = it.rest };
            }
        } else {
            let mut layer = [0.0f32; 24];
            let (mut lower, mut noisier) = (0.0, 0.0);
            if lane < TOKENS {
                let (logit, first, noise, score) = unsafe { (LOGITS[lane], LOGITS[0], SHORT_NOISE[lane], SUMS[lane]) };
                lower = if finite(logit) && finite(first) {
                    clamp(logit - first, -20.0, 0.0)
                } else if lane == 0 {
                    0.0
                } else {
                    -20.0
                };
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
                    it.depth,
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
            if lane < 6 {
                let mut most = -1e30f32;
                let mut k = 0;
                #[unroll]
                while k < TOKENS {
                    let its = unsafe { LAYER[k][lane] };
                    most = if its > most { its } else { most };
                    k += 1;
                }
                unsafe { GREATEST[lane] = most };
            } else if lane == 6 {
                let mut sum = 0.0f32;
                let mut k = 0;
                #[unroll]
                while k < TOKENS {
                    sum += unsafe { ATTENTION[k] };
                    k += 1;
                }
                unsafe { ATTENTION_BY[0] = if sum > 0.0 { 1.0 / sum } else { 0.0 } };
            }
            sync();
            if lane < 6 {
                let by = unsafe { ATTENTION_BY[0] };
                let mut mean = 0.0f32;
                let mut k = 0;
                #[unroll]
                while k < TOKENS {
                    mean = unsafe { (ATTENTION[k] * by).mul_add(LAYER[k][6 + lane], mean) };
                    k += 1;
                }
                unsafe { MEAN[lane] = mean };
            }
            sync();
            if lane <= TOKENS {
                let mut common = [0.0f32; 12];
                each!(K in [0 1 2 3 4 5] {
                    (common[K], common[6 + K]) = unsafe { (GREATEST[K], MEAN[K]) };
                });
                let mut score;
                if lane < TOKENS {
                    score = network::SKIP_LOGIT[depth].mul_add(lower, network::LAST_BIAS);
                    score = network::SKIP_NOISE[depth].mul_add(noisier, score);
                    let mut k = 0;
                    #[unroll]
                    while k < 12 {
                        let mut sum = network::SECOND_BIAS[k];
                        let mut c = 0;
                        #[unroll]
                        while c < 24 {
                            sum = network::SECOND[k][c].mul_add(layer[c], sum);
                            c += 1;
                        }
                        let mut c = 0;
                        #[unroll]
                        while c < 12 {
                            sum = network::SECOND[k][24 + c].mul_add(common[c], sum);
                            c += 1;
                        }
                        score = network::LAST[k].mul_add(swish(sum), score);
                        k += 1;
                    }
                } else {
                    let of_all = [
                        clamp(it.rest - it.best, -20.0, 15.0) * 0.2,
                        it.rest_gap * 0.2,
                        it.gap * 0.25,
                        it.entropy,
                        it.depth,
                        it.sure,
                    ];
                    score = network::OTHER_LAST_BIAS;
                    let mut k = 0;
                    #[unroll]
                    while k < 8 {
                        let mut sum = network::OTHER_BIAS[k];
                        let mut c = 0;
                        #[unroll]
                        while c < 12 {
                            sum = network::OTHER_FIRST[k][c].mul_add(common[c], sum);
                            c += 1;
                        }
                        let mut c = 0;
                        #[unroll]
                        while c < 6 {
                            sum = network::OTHER_FIRST[k][12 + c].mul_add(of_all[c], sum);
                            c += 1;
                        }
                        score = network::OTHER_LAST[k].mul_add(swish(sum), score);
                        k += 1;
                    }
                }
                unsafe { RESULTS[lane] = score };
            }
        }
        sync();

        let mut most = unsafe { RESULTS[0] };
        let mut k = 1;
        #[unroll]
        while k <= TOKENS {
            let its = unsafe { RESULTS[k] };
            most = if its > most { its } else { most };
            k += 1;
        }
        if lane <= TOKENS {
            unsafe { CHANCES[lane] = (RESULTS[lane] - most).exp() };
        }
        sync();
        if lane == 0 {
            let mut sum = 0.0f32;
            let mut k = 0;
            #[unroll]
            while k <= TOKENS {
                sum += unsafe { CHANCES[k] };
                k += 1;
            }
            let one_over = 1.0 / sum;
            let chance = |k: usize| unsafe { CHANCES[k % TOKENS] };
            // The three best ones. `TOKENS` is none.
            let mut at = [TOKENS; 3];
            let mut p = [-1.0f32; 3];
            let mut k = 0;
            while k < count {
                let its = chance(k) * one_over;
                if its > p[0] {
                    (p, at) = ([its, p[0], p[1]], [k, at[0], at[1]]);
                } else if its > p[1] {
                    (p, at) = ([p[0], its, p[1]], [at[0], k, at[1]]);
                } else if its > p[2] {
                    (p[2], at[2]) = (its, k);
                }
                k += 1;
            }
            let [best, second, third] = at;
            let best = if best == TOKENS { 0 } else { best };
            let id = |k: usize| if k < TOKENS { token(k).token } else { -1 };
            let p = |k: usize| if k < TOKENS { chance(k) * one_over } else { 0.0 };
            let score_gap = if second == TOKENS {
                1e6
            } else if adapted {
                unsafe { RESULTS[best % TOKENS] - RESULTS[second % TOKENS] }
            } else {
                let score = |k: usize| unsafe { (token(k).value as f64).mul_add(by, NOISE[k % TOKENS]) };
                (score(best) - score(second)) as f32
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
                flags: if adapted { 1 } else { 3 },
                score_gap,
                third: id(third),
                third_p: p(third),
                zeros: [0; 2],
            });
        }
    }
}

/// What the lanes need to know of all tokens.
#[derive(Clone, Copy)]
struct Seen {
    /// The logarithm of what the tokens left out weigh, and how far that is above the best logit.
    rest: f32,
    rest_gap: f32,
    /// How far the best logit is above the second one.
    gap: f32,
    depth: f32,
    entropy: f32,
    sure: f32,
    /// The most noise, and the two best sums of a logit and its noise.
    noise: f32,
    best: f32,
    second: f32,
    best_at: usize,
}

/// Where the parts of the adapter's weights begin (include/ds41_dspark_b2_adapter.hpp:29).
const VOCABULARY: usize = 129_280;
const EMBEDDING: usize = 16 * 5120;
const CONTEXT: usize = EMBEDDING + VOCABULARY * 6;
const MIDDLE: usize = CONTEXT + 6 * 16;
const BIAS: usize = MIDDLE + 16 * 24;
const RESULT: usize = BIAS + 16;
