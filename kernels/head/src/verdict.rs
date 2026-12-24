//! The verdict on drafted blocks from bounds: how many drafted tokens stay and which token comes next, if the bounds
//! of all ranks leave no doubt. A slot in doubt gets exact logits and is judged again by other kernels. The paths are
//! those of ds41-fast's include/ds41_pb_cert_bv_cuda.cuh.

use crate::chance::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// `DevicePbCertR1Slot`: a slot's bounds for each drafted token, those of the weights up to each depth, and the random
/// numbers that accept.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Weighed {
    depth: i32,
    valid: i32,
    log_z: [[f64; DEPTH]; 2],
    draft_log_z: [f64; DEPTH],
    log_p: [[f64; DEPTH]; 2],
    log_q: [f64; DEPTH],
    weights: [[f64; DEPTH + 1]; 2],
    log_weights: [[f64; DEPTH + 1]; 2],
    uniforms: [f64; DEPTH + 1],
}

/// Its numbers as f64, after the first word with the two integers, and where each table starts.
const WORDS: usize = 94;
const LOG_Z: usize = 1;
const DRAFT_LOG_Z: usize = 17;
const LOG_P: usize = 25;
const LOG_Q: usize = 41;
const WEIGHTS: usize = 49;
const LOG_WEIGHTS: usize = 67;
const UNIFORMS: usize = 85;
const _: () = assert!(size_of::<Weighed>() == 8 * WORDS && UNIFORMS + DEPTH + 1 == WORDS);

/// `DevicePbCertBvResult`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Verdict {
    accepted: i32,
    token: i32,
    proposed: i32,
    certain: i32,
    doubtful_depth: i32,
    /// 1 if only the token after a whole accepted block is in doubt, and 2 if only that of a sibling is.
    only_last: i32,
    draw_in_doubt: i32,
    sibling_token: i32,
}

#[inline(always)]
fn ranks_of(ranks: u32) -> usize {
    if (ranks as i32) < 1 { 1 } else if ranks > 4 { 4 } else { ranks as usize }
}

/// The weight after another token, which bounds of its chances give: its logarithm and itself.
#[inline(always)]
fn next_weight(log_weight: f64, log_p: f64, log_q: f64, guard: f64) -> [f64; 2] {
    if !finite_f64(log_weight) || !finite_f64(log_p) {
        return [f64::NEG_INFINITY, 0.0];
    }
    if finite_f64(log_q) {
        let next = log_weight + (log_p - log_q) + guard;
        if !(next >= 0.0) {
            return [next, clamp(next.exp())];
        }
    }
    [0.0, 1.0]
}

#[cuda_module]
pub mod weigh_interval {
    use super::*;

    /// `pb_cert_bv_merge_r1_kernel` (ds41_pb_cert_bv_cuda.cuh:2198): from the sums of all ranks, bounds for how likely
    /// the target finds a slot's drafted tokens, and the weight of the block up to each. A lane has a token, and from
    /// lane 16 on a random number. Without tokens of the suffix automaton `kinds` and what follows are empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        by.len() == drafts, draft_by.len() == drafts, positions.len() == seeds.len(), depths.len() == seeds.len(),
        starts.len() == seeds.len(), items.len() == seeds.len(), out.len() == 94 * seeds.len(), seeds.len() <= grid.x,
    ))]
    pub fn weigh_interval(
        sums: &[ShareBounds], draft_sums: &[Share], by: &[f64], draft_by: &[f64], seeds: &[u64], positions: &[u64],
        depths: &[i32], starts: &[i32], items: &[i32], mut out: DisjointSlice<f64>, mut log_weights: DisjointSlice<f64>,
        mut high_log_weights: DisjointSlice<f64>, mut log_z: DisjointSlice<f64>, mut high_log_z: DisjointSlice<f64>,
        mut draft_log_z: DisjointSlice<f64>, drafts: u32, ranks: u32, kinds: &[u8], named: &[i32], shares: &[f64],
        drafted: &[i32],
    ) {
        // For each token: the logarithm of the target's sum from below and above, that of its share, the same two of
        // the draft, and whether all of them are good.
        static mut TOKENS: SharedArray<[f64; 6], DEPTH> = SharedArray::UNINIT;
        static mut GOOD: SharedArray<u32, DEPTH> = SharedArray::UNINIT;
        // For each depth: the weight's bounds and those of its logarithm.
        static mut DEPTHS: SharedArray<[f64; 4], { DEPTH + 1 }> = SharedArray::UNINIT;
        static mut RANDOM: SharedArray<f64, { DEPTH + 1 }> = SharedArray::UNINIT;
        let _ = launch;
        let (slot, lane) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        if slot >= seeds.len() {
            return;
        }
        let depth = if depths[slot] < 0 { 0 } else if depths[slot] > 8 { DEPTH } else { depths[slot] as usize };
        let (ranks, stride) = (ranks_of(ranks), drafts as usize);
        if lane < depth {
            let at = starts[slot] as usize + lane;
            let p = merge_bounds(sums, at, stride, ranks, by[at]);
            let kind = if kinds.is_empty() { 0 } else { kinds[at] };
            let (draft_z, log_q, good) = if kind == POINT {
                let it = if drafted.is_empty() { -1 } else { drafted[at] };
                let named = if named.is_empty() { -1 } else { named[at] };
                (0.0, if it == named && named >= 0 { 0.0 } else { f64::NEG_INFINITY }, true)
            } else {
                let (draft_z, mut log_q, good) = merge_ranks(draft_sums, at, stride, ranks, draft_by[at]);
                if kind == MIXTURE && !drafted.is_empty() && !named.is_empty() && !shares.is_empty() {
                    log_q = mixed_by(log_q, shares[at], drafted[at], named[at]);
                }
                (draft_z, log_q, good)
            };
            unsafe {
                TOKENS[lane] = [p.log_z[0], p.log_z[1], p.log_p[0], p.log_p[1], draft_z, log_q];
                GOOD[lane] = (p.valid && good) as u32;
            }
        } else if lane >= 16 && lane <= 16 + depth {
            let i = lane - 16;
            let bits = random_bits(seeds[slot], positions[slot], i as u32, FOR_UNIFORM);
            unsafe { RANDOM[i] = uniform(bits) };
        }
        warp::sync_mask(u32::MAX);
        if lane == 0 {
            let mut good = 1u32;
            // The weights and their logarithms, from below and from above.
            let (mut low, mut high) = ([0.0f64, 1.0], [0.0f64, 1.0]);
            unsafe { DEPTHS[0] = [1.0, 1.0, 0.0, 0.0] };
            let mut i = 0usize;
            while i < depth {
                good &= unsafe { GOOD[i] };
                let [_, _, low_p, high_p, _, log_q] = unsafe { TOKENS[i] };
                low = next_weight(low[0], low_p, log_q, -OF_CHANCE);
                high = next_weight(high[0], high_p, log_q, OF_CHANCE);
                each!(E in [0 1] {
                    if low[E] > high[E] {
                        low[E] = high[E];
                    }
                });
                i += 1;
                unsafe { DEPTHS[i] = [low[1], high[1], low[0], high[0]] };
            }
            put!(out, slot * WORDS, f64::from_bits(depth as u64 | (good as u64) << 32));
        }
        warp::sync_mask(u32::MAX);
        if lane <= depth {
            let at = slot * WORDS + lane;
            let mut token = [0.0f64; 6];
            let mut weights = unsafe { DEPTHS[lane] };
            put!(out, at + WEIGHTS, weights[0]);
            put!(out, at + WEIGHTS + DEPTH + 1, weights[1]);
            put!(out, at + LOG_WEIGHTS, weights[2]);
            put!(out, at + LOG_WEIGHTS + DEPTH + 1, weights[3]);
            put!(out, at + UNIFORMS, RANDOM[lane]);
            if lane < depth {
                token = unsafe { TOKENS[lane] };
                put!(out, at + LOG_Z, token[0]);
                put!(out, at + LOG_Z + DEPTH, token[1]);
                put!(out, at + LOG_P, token[2]);
                put!(out, at + LOG_P + DEPTH, token[3]);
                put!(out, at + DRAFT_LOG_Z, token[4]);
                put!(out, at + LOG_Q, token[5]);
            } else {
                weights = [0.0; 4];
            }
            let item = items[slot] as usize + lane;
            put!(log_weights, item, weights[2]);
            put!(high_log_weights, item, weights[3]);
            put!(log_z, item, token[0]);
            put!(high_log_z, item, token[1]);
            put!(draft_log_z, item, token[4]);
        }
    }
}

/// `MergedIntervalCand`: a draw as all ranks know it together.
#[derive(Clone, Copy)]
struct Drawn {
    low_mass: f64,
    high_mass: f64,
    token: i32,
    /// Whether the token's score is surely the greatest, and whether every rank's numbers are good.
    certain: bool,
    valid: bool,
}

impl Drawn {
    const NOTHING: Self = Self { low_mass: 0.0, high_mass: 0.0, token: -1, certain: false, valid: false };

    /// `merge_interval_cand_shards` (ds41_pb_cert_bv.hpp:683)
    #[inline(always)]
    fn of(found: &[DrawBounds], at: usize, stride: usize, ranks: usize) -> Self {
        let mut all = DrawBounds::NOTHING;
        let (mut low, mut high) = (0.0f64, 0.0f64);
        let mut rank = 0usize;
        while rank < ranks {
            let one = &found[rank * stride + at];
            if one.valid == 0 {
                return Self::NOTHING;
            }
            low += one.low_mass;
            high += one.high_mass;
            all.join(one);
            rank += 1;
        }
        if ranks == 4 {
            let of = |rank: usize| &found[rank * stride + at];
            low = (of(0).low_mass + of(1).low_mass) + (of(2).low_mass + of(3).low_mass);
            high = (of(0).high_mass + of(1).high_mass) + (of(2).high_mass + of(3).high_mass);
        }
        let low_mass = if low > 0.0 { low * (1.0 - 1e-11) } else { 0.0 };
        let high_mass = if high > 0.0 { high.mul_add(1.0 + 1e-11, 1e-15) } else { 0.0 };
        // The greatest score that another token can have.
        let [first, second] = all.top_tokens;
        let other = if first < 0 {
            f64::NEG_INFINITY
        } else if first != all.best_token {
            all.tops[0]
        } else if second >= 0 {
            all.tops[1]
        } else {
            f64::NEG_INFINITY
        };
        let valid = finite_f64(low_mass) && finite_f64(high_mass);
        let certain = valid
            && all.best_token >= 0
            && finite_f64(all.best)
            && if finite_f64(other) { all.best > other + OF_CHANCE } else { other < 0.0 };
        Self { low_mass, high_mass, token: all.best_token, certain, valid }
    }

    #[inline(always)]
    fn is_certain(&self) -> bool {
        self.valid && self.certain && self.token >= 0
    }
}

/// Bounds of the chance to accept a block up to a depth below the last one, from the residual's mass and the weight.
#[inline(always)]
fn chance(mass: f64, log_weight: f64, guard: f64) -> f64 {
    let mass = if finite_f64(mass) && mass > 0.0 { mass } else { 0.0 };
    let left = if !finite_f64(log_weight) {
        1.0
    } else if log_weight >= 0.0 {
        0.0
    } else {
        clamp(-exp_less_one(log_weight))
    };
    let whole = mass + left;
    if mass > 0.0 && whole > 0.0 {
        let part = mass / whole;
        clamp((if part > 1.0 { 1.0 } else { part }) + guard)
    } else {
        0.0
    }
}

#[cuda_module]
pub mod certify {
    use super::*;

    /// `pb_cert_bv_merge_r2_certify_kernel` (ds41_pb_cert_bv_cuda.cuh:2319): how many drafted tokens of a slot stay and
    /// which one comes next, if the bounds are enough for that. If not, it marks the rows that need exact logits. A
    /// slot can have a sibling of a drafted token, whose own next token is drawn too. Without any, `fork_items` and
    /// what follows are empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        items.len() == slots.len(), out.len() == slots.len(), rows.len() == total, any.len() == 1,
        slots.len() <= grid.x,
    ))]
    pub fn certify(
        slots: &[Weighed], found: &[DrawBounds], items: &[i32], rows: &[i32], mut out: DisjointSlice<Verdict>,
        mut failed: DisjointSlice<u8>, any: &[DeviceAtomicU32], total: u32, ranks: u32, fork_items: &[i32],
        fork_depths: &[i32], fork_tokens: &[i32],
    ) {
        static mut DRAWN: SharedArray<Drawn, { DEPTH + 2 }> = SharedArray::UNINIT;
        let _ = launch;
        let (slot, lane) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        if slot >= slots.len() {
            return;
        }
        let it = &slots[slot];
        let depth = if it.depth < 0 { 0 } else if it.depth > 8 { DEPTH } else { it.depth as usize };
        let (item, ranks, stride) = (items[slot] as usize, ranks_of(ranks), total as usize);
        let of_fork = |of: &[i32]| if of.is_empty() { -1 } else { of[slot] };
        let fork_item = of_fork(fork_items);
        let has_fork = fork_item >= 0 && fork_item < total as i32;
        if lane <= depth {
            unsafe { DRAWN[lane] = Drawn::of(found, item + lane, stride, ranks) };
        } else if lane == depth + 1 {
            let of = if has_fork { Drawn::of(found, fork_item as usize, stride, ranks) } else { Drawn::NOTHING };
            unsafe { DRAWN[lane] = of };
        }
        warp::sync_mask(u32::MAX);
        if lane != 0 {
            return;
        }

        // The deepest drafted token that its random number accepts, if bounds can tell.
        let (mut accepted, mut doubtful) = (0usize, -1i32);
        if it.valid == 0 {
            doubtful = 0;
        } else {
            let mut i = depth;
            while i >= 1 {
                let (low, high) = if i == depth {
                    let [low, high] = [it.weights[0][i], it.weights[1][i]];
                    (
                        if finite_f64(low) { clamp(low + -OF_CHANCE) } else { 0.0 },
                        if finite_f64(high) { clamp(high + OF_CHANCE) } else { 1.0 },
                    )
                } else {
                    let drawn = unsafe { DRAWN[i] };
                    if !drawn.valid {
                        doubtful = i as i32;
                        break;
                    }
                    (
                        chance(drawn.low_mass, it.log_weights[0][i], -OF_CHANCE),
                        chance(drawn.high_mass, it.log_weights[1][i], OF_CHANCE),
                    )
                };
                if it.uniforms[i] <= low {
                    accepted = i;
                    break;
                }
                if !(it.uniforms[i] > high) {
                    doubtful = i as i32;
                    break;
                }
                i -= 1;
            }
        }

        let mut verdict = Verdict {
            accepted: accepted as i32,
            token: -1,
            proposed: depth as i32,
            certain: 0,
            doubtful_depth: doubtful,
            only_last: 0,
            draw_in_doubt: 0,
            sibling_token: -1,
        };
        let mut fork_in_doubt = false;
        if doubtful < 0 {
            let drawn = unsafe { DRAWN[accepted] };
            if drawn.is_certain() {
                verdict.token = drawn.token;
                verdict.certain = 1;
                if has_fork {
                    let sibling = unsafe { DRAWN[depth + 1] };
                    if sibling.is_certain() {
                        verdict.sibling_token = sibling.token;
                    } else if verdict.accepted == of_fork(fork_depths) && verdict.token == of_fork(fork_tokens) {
                        verdict.certain = 0;
                        verdict.only_last = 2;
                        verdict.draw_in_doubt = 1;
                        fork_in_doubt = true;
                    }
                }
            } else {
                verdict.doubtful_depth = accepted as i32;
                verdict.only_last = (accepted == depth) as i32;
                verdict.draw_in_doubt = 1;
            }
        }
        put!(out, slot, verdict);
        if verdict.certain != 0 {
            return;
        }
        any[0].swap(1, Relaxed);
        let mut mark = |item: usize| {
            if rows[item] >= 0 {
                put!(failed, rows[item] as usize, 1);
            }
        };
        if fork_in_doubt {
            mark(fork_item as usize);
        } else if verdict.only_last != 0 {
            mark(item + depth);
        } else {
            let mut i = 0usize;
            while i <= depth {
                mark(item + i);
                i += 1;
            }
            if has_fork {
                mark(fork_item as usize);
            }
        }
    }
}
