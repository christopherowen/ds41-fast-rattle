//! What a rank adds to the verification of drafted blocks, by logits of which most are only bounded: the sum of `exp`
//! over a row, and the draw of the token that comes after the accepted ones. A row's tokens are cut into parts, with a
//! block for each. Tokens with an exact logit get f64 arithmetic, the others f32 arithmetic with room for its error.
//! The paths are those of ds41-fast's include/ds41_pb_cert_bv_cuda.cuh.

use crate::blocks::*;
use crate::bounds::{finite, noise};
use crate::chance::*;
use crate::device::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU64};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::{Grid, put};

/// `exp` of less than this is less than `TINY`, which stands for it in sums from above.
const FAR: f32 = -24.0;
const TINY: f64 = 4e-11;
/// What f32 arithmetic can be off by, as a part of its numbers.
const ERROR: f32 = 1e-4;
/// How far below the block's best score a token has to be before it is skipped.
const MARGIN: f64 = 1e-6;

/// The logits of a row, with what bounds their error.
struct Logits<'a> {
    logits: &'a [f32],
    known: &'a [u32],
    missed: &'a [f32],
    weights: &'a [f32],
    rest_norm: f32,
    norm: f32,
}

impl Logits<'_> {
    /// Whether the token's logit is exact.
    #[inline(always)]
    fn is_exact(&self, token: usize) -> bool {
        self.known[token / 32] >> (token % 32) & 1 != 0
    }

    #[inline(always)]
    fn room(&self, token: usize) -> f32 {
        Room::of(self.missed[token], self.weights[token], self.rest_norm, self.norm).size()
    }
}

/// The logits of row `$row` of X.
macro_rules! logits_of {
    ($row:ident, $logits:ident, $known:ident, $missed:ident, $weights:ident, $rest_norms:ident, $norms:ident) => {{
        let tokens = $missed.len();
        let words = tokens.div_ceil(32);
        Logits {
            logits: &$logits[$row * tokens..$row * tokens + tokens],
            known: &$known[$row * words..$row * words + words],
            missed: $missed,
            weights: $weights,
            rest_norm: $rest_norms[$row],
            norm: $norms[$row],
        }
    }};
}

#[cuda_module]
pub mod sum_interval {
    use super::*;

    /// `pb_cert_interval_lse_part_kernel` (ds41_pb_cert_bv_cuda.cuh:1419): bounds of the sum of `exp` over a part of a
    /// row's logits, each less the greatest one. The first part also looks up the drafted token's logit.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == missed.len(), norms.len() == rest_norms.len(), logits.len() == norms.len() * missed.len(),
        drafted.len() == rows.len(), by.len() == rows.len(), out.len() == rows.len() * parts, parts > 0,
        parts <= grid.x, rows.len() <= grid.y,
    ))]
    pub fn sum_interval(
        logits: &[f32], known: &[u32], missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32],
        rows: &[i32], drafted: &[i32], by: &[f64], mut out: DisjointSlice<ShareBounds, Grid>, first: i32, parts: u32,
    ) {
        static mut MOST: SharedArray<[f32; 2], 8> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<[f64; 2], 8> = SharedArray::UNINIT;
        let _ = launch;
        let (part, item, parts) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize, parts as usize);
        if item >= rows.len() || part >= parts {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (row, by, tokens) = (rows[item] as usize, by[item], missed.len());
        let of = logits_of!(row, logits, known, missed, weights, rest_norms, norms);
        let usable = finite_f64(by) && by > 0.0;
        let chunk = (tokens + parts - 1) / parts;
        let start = part * chunk + thread;
        let end = if tokens < part * chunk + chunk { tokens } else { part * chunk + chunk };

        let (mut low, mut high) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        if usable {
            let mut token = start;
            while token < end {
                let logit = of.logits[token];
                if finite(logit) {
                    let room = if of.is_exact(token) { 0.0 } else { of.room(token) };
                    low = low.max(logit - room);
                    high = high.max(logit + room);
                }
                token += 256;
            }
        }
        each!(APART in [16 8 4 2 1] {
            low = low.max(warp::shuffle_xor_f32(low, APART as u32));
            high = high.max(warp::shuffle_xor_f32(high, APART as u32));
        });
        if thread % 32 == 0 {
            unsafe { MOST[thread / 32] = [low, high] };
        }
        thread::sync_threads();
        each!(W in [0 1 2 3 4 5 6 7] {
            let one = unsafe { MOST[W] };
            low = low.max(one[0]);
            high = high.max(one[1]);
        });

        let some = usable && finite(low) && finite(high);
        let low_most = if some { low as f64 * by } else { NONE };
        let high_most = if some { high as f64 * by } else { NONE };
        let (mut low_sum, mut high_sum) = (0.0f64, 0.0f64);
        if some {
            let (by_f32, low_f32, high_f32) = (by as f32, low_most as f32, high_most as f32);
            let mut tiny = 0u32;
            let mut token = start;
            while token < end {
                let logit = of.logits[token];
                if !finite(logit) {
                } else if of.is_exact(token) {
                    // ptxas fuses both differences of the original with the product. It does so here only if each has
                    // a product of its own in the same block, which LLVM would join if they were written alike.
                    let below_low = times_f64(logit as f64, by) - low_most;
                    if below_low > VANISHES {
                        low_sum += below_low.exp();
                    }
                    let below_high = times_f64(by, logit as f64) - high_most;
                    if below_high > VANISHES {
                        high_sum += below_high.exp();
                    }
                } else {
                    let room = of.room(token);
                    let pad = ((logit.abs() + room + 1.0) * ERROR).mul_add(by_f32, 1e-5);
                    let below_high = times(logit + room, by_f32) - high_f32 + pad;
                    if below_high < FAR {
                        tiny += 1;
                    } else {
                        high_sum = (exp_approx(below_high) as f64).mul_add(1.0005, high_sum);
                        let below_low = times(logit - room, by_f32) - low_f32 - pad;
                        if below_low > -80.0 {
                            low_sum = (exp_approx(below_low) as f64).mul_add(0.9995, low_sum);
                        }
                    }
                }
                token += 256;
            }
            if tiny > 0 {
                high_sum = (tiny as f64).mul_add(TINY, high_sum);
            }
        }
        each!(APART in [16 8 4 2 1] {
            low_sum += warp::shuffle_xor_f64(low_sum, APART as u32);
            high_sum += warp::shuffle_xor_f64(high_sum, APART as u32);
        });
        if thread % 32 == 0 {
            unsafe { SUMS[thread / 32] = [low_sum, high_sum] };
        }
        thread::sync_threads();
        if thread == 0 {
            let mut it = ShareBounds {
                low_most,
                low_sum: sum_of_8!(warp => unsafe { SUMS[warp][0] }),
                high_most,
                high_sum: sum_of_8!(warp => unsafe { SUMS[warp][1] }),
                logit: NONE,
                found: 0,
                exact: 0,
            };
            let token = drafted[item];
            if part == 0 && token >= first && token < first + tokens as i32 {
                let token = (token - first) as usize;
                let logit = of.logits[token];
                it.found = 1;
                it.exact = of.is_exact(token) as i32;
                it.logit = if finite(logit) { logit as f64 } else { f64::NEG_INFINITY };
            }
            put!(out, item * parts + part, it);
        }
    }
}

#[cuda_module]
pub mod join_sums {
    use super::*;

    /// `pb_cert_interval_lse_final_kernel` (ds41_pb_cert_bv_cuda.cuh:1580): joins the parts of each row, two by two.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        shares.len() == out.len() * parts, parts > 0, parts <= 16, out.len() <= grid.x,
    ))]
    pub fn join_sums(shares: &[ShareBounds], mut out: DisjointSlice<ShareBounds>, parts: u32) {
        let _ = launch;
        let (row, parts) = (thread::blockIdx_x() as usize, parts as usize);
        if row >= out.len() {
            return;
        }
        let shares = &shares[row * parts..row * parts + parts];
        let mut low = [(0.0f64, 0.0f64); PARTS];
        let mut high = [(0.0f64, 0.0f64); PARTS];
        let mut part = 0usize;
        while part < parts {
            low[part] = (shares[part].low_most, shares[part].low_sum);
            high[part] = (shares[part].high_most, shares[part].high_sum);
            part += 1;
        }
        let mut left = parts;
        while left > 1 {
            let half = left / 2;
            let mut at = 0usize;
            while at < half {
                low[at] = merge(low[2 * at], low[2 * at + 1]);
                high[at] = merge(high[2 * at], high[2 * at + 1]);
                at += 1;
            }
            if left % 2 == 1 {
                low[half] = low[left - 1];
                high[half] = high[left - 1];
            }
            left = left.div_ceil(2);
        }
        let it = ShareBounds {
            low_most: low[0].0,
            low_sum: low[0].1,
            high_most: high[0].0,
            high_sum: high[0].1,
            ..shares[0]
        };
        put!(out, row, it);
    }
}

/// The numbers of an item that a draw needs in f32.
#[derive(Clone, Copy)]
struct Near {
    by: f32,
    /// What goes to the scaled logit for the high end of the token's logarithm, and for the low one.
    high: f32,
    low: f32,
}

impl Near {
    /// How far the f32 logarithm can be off, for a logit's size and what goes to it.
    #[inline(always)]
    fn pad(size: f32, more: f32, by: f32) -> f32 {
        (by + 1.0).mul_add((more.abs() + size + 1.0) * ERROR, ERROR)
    }

    #[inline(always)]
    fn above(&self, logit: f32, room: f32) -> f32 {
        (logit + room).mul_add(self.by, self.high) + Self::pad(logit.abs() + room, self.high, self.by)
    }

    #[inline(always)]
    fn below(&self, logit: f32, room: f32) -> f32 {
        (logit - room).mul_add(self.by, self.low) - Self::pad(logit.abs() + room, self.low, self.by)
    }
}

/// Goes on with the next token if this one's score can't reach the block's best one: `$most` is the score without
/// noise or more. Gives the token's random bits.
macro_rules! draw_bits {
    ($next:lifetime, $most:expr, $bound:ident, $seed:ident, $position:ident, $id:ident, $domain:expr) => {{
        let most: f64 = $most;
        if most + MOST_NOISE < $bound + -MARGIN {
            continue $next;
        }
        let bits = random_bits($seed, $position, $id as u32, $domain);
        if noise_bound(bits) + most < $bound + -MARGIN {
            continue $next;
        }
        bits
    }};
}

/// Draws a token's noise and keeps its scores, by the bounds of its logarithm. `$low` is only there if `$has_low`.
macro_rules! draw {
    (
        $next:lifetime, $best:ident, $it:ident, $bound:ident, $has_low:expr, $low:expr, $high:expr, $seed:ident,
        $position:ident, $id:ident, $domain:expr
    ) => {{
        let high: f64 = $high;
        let noise = noise(draw_bits!($next, high, $bound, $seed, $position, $id, $domain));
        if $has_low {
            let score = $low + noise;
            if beats(score, $id, $it.best, $it.best_token) {
                $it.best = score;
                $it.best_token = $id;
                if score > $bound {
                    unsafe { $best[0].fetch_max(ordered_f64(score), Relaxed) };
                }
            }
        }
        $it.add_top(high + noise, $id);
    }};
}

#[cuda_module]
pub mod draw_interval {
    use super::*;

    /// `pb_cert_interval_res_gumbel_part_kernel` (ds41_pb_cert_bv_cuda.cuh:1655): draws a token from a part of a row by
    /// bounds of its scores, which are logarithms plus noise. An item without a drafted row draws from the target. The
    /// others draw from what the target has more of than the proposal, and add that up. The proposal is a token that
    /// the suffix automaton `named`, the draft, or a mixture of both. Without such tokens `kinds` and what follows are
    /// empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == missed.len(), norms.len() == rest_norms.len(), logits.len() == norms.len() * missed.len(),
        draft_rows.len() == rows.len(), by.len() == rows.len(), draft_by.len() == rows.len(),
        log_weights.len() == rows.len(), high_log_weights.len() == rows.len(), log_z.len() == rows.len(),
        high_log_z.len() == rows.len(), draft_log_z.len() == rows.len(), seeds.len() == rows.len(),
        positions.len() == rows.len(), out.len() == rows.len() * parts, parts > 0, parts <= grid.x,
        rows.len() <= grid.y,
    ))]
    pub fn draw_interval(
        logits: &[f32], known: &[u32], missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32],
        drafts: &[f32], rows: &[i32], draft_rows: &[i32], by: &[f64], draft_by: &[f64], log_weights: &[f64],
        high_log_weights: &[f64], log_z: &[f64], high_log_z: &[f64], draft_log_z: &[f64], seeds: &[u64],
        positions: &[u64], mut out: DisjointSlice<DrawBounds, Grid>, first: i32, parts: u32, domain: u32, kinds: &[u8],
        named: &[i32], shares: &[f64],
    ) {
        static mut BEST: SharedArray<BlockAtomicU64, 1> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<DrawBounds, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (part, item, parts) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize, parts as usize);
        if item >= rows.len() || part >= parts {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (row, tokens) = (rows[item] as usize, missed.len());
        let kind = if kinds.is_empty() { 0 } else { kinds[item] };
        let named = if named.is_empty() { -1 } else { named[item] };
        let share = if shares.is_empty() { 0.0 } else { shares[item] };
        let (by, seed, position) = (by[item], seeds[item], positions[item]);
        let of = logits_of!(row, logits, known, missed, weights, rest_norms, norms);
        let chunk = (tokens + parts - 1) / parts;
        let end = if tokens < part * chunk + chunk { tokens } else { part * chunk + chunk };
        let mut next = part * chunk + thread;
        if thread == 0 {
            unsafe { BEST[0].store(ordered_f64(f64::NEG_INFINITY), Relaxed) };
        }
        thread::sync_threads();

        let mut it = DrawBounds::NOTHING;
        let usable = finite_f64(by) && by > 0.0 && finite(of.rest_norm) && finite(of.norm);
        it.valid = usable as i32;
        let (low_weight, weight) = (log_weights[item], high_log_weights[item]);
        let (low_z, high_z) = (log_z[item], high_log_z[item]);
        let has_low = is_some(low_weight);
        let near = Near {
            by: by as f32,
            high: (weight - low_z) as f32,
            low: if has_low { (low_weight - high_z) as f32 } else { f32::NEG_INFINITY },
        };
        let mut tiny = 0u32;
        // The bounds of the logarithm of the token's weighted chance.
        let above = |logit: f32, room: f32| (logit as f64 + room as f64).mul_add(by, weight) - low_z + OF_CHANCE;
        let below =
            |logit: f32, room: f32| (logit as f64 - room as f64).mul_add(by, low_weight) - high_z + -OF_CHANCE;

        if kind == POINT {
            if !usable || !is_some(weight) || !finite_f64(low_z) || !finite_f64(high_z) {
                it.valid = 0;
                next = end;
            }
            'next: while next < end {
                let token = next;
                next += 256;
                let (id, logit) = (first + token as i32, of.logits[token]);
                if id == named {
                    continue;
                }
                if !finite(logit) {
                    it.valid = 0;
                    continue;
                }
                let exact = of.is_exact(token);
                let room = if exact { 0.0 } else { of.room(token) };
                let bound = of_ordered_f64(unsafe { BEST[0].load(Relaxed) });
                if !exact {
                    let high = near.above(logit, room);
                    if high < FAR {
                        tiny += 1;
                    } else {
                        it.high_mass = (exp_approx(high) as f64).mul_add(1.0005, it.high_mass);
                        if has_low {
                            let low = near.below(logit, room);
                            if low > -80.0 {
                                it.low_mass = (exp_approx(low) as f64).mul_add(0.9995, it.low_mass);
                            }
                        }
                    }
                    draw_bits!('next, high as f64, bound, seed, position, id, FOR_RESIDUAL);
                }
                let high = above(logit, room);
                if !is_some(high) {
                    continue;
                }
                if exact && high > VANISHES {
                    it.high_mass += high.exp();
                }
                let (mut low, mut has_score) = (NONE, false);
                if has_low {
                    low = below(logit, room);
                    if is_some(low) {
                        has_score = true;
                        if exact && low > VANISHES {
                            it.low_mass += low.exp();
                        }
                    }
                }
                draw!('next, BEST, it, bound, has_score, low, high, seed, position, id, FOR_RESIDUAL);
            }
        } else if draft_rows[item] < 0 {
            if !usable {
                next = end;
            }
            'next: while next < end {
                let token = next;
                next += 256;
                let (id, logit) = (first + token as i32, of.logits[token]);
                if !finite(logit) {
                    it.valid = 0;
                    continue;
                }
                let room = if of.is_exact(token) { 0.0 } else { of.room(token) };
                let bound = of_ordered_f64(unsafe { BEST[0].load(Relaxed) });
                let pad = (logit.abs() + room + 1.0) * ERROR * near.by;
                if ((logit + room).mul_add(near.by, pad) + 1e-5) as f64 + MOST_NOISE < bound + -MARGIN {
                    continue;
                }
                let (exact, room) = (logit as f64, room as f64);
                let (low, high) = (exact - room, times_f64(by, exact + room));
                draw!('next, BEST, it, bound, true, times_f64(by, low), high, seed, position, id, domain);
            }
        } else {
            let (draft_by, draft_z) = (draft_by[item], draft_log_z[item]);
            let mixture = kind == MIXTURE && named >= 0 && finite_f64(share) && share > 0.0 && share < 1.0;
            let log_less = if mixture { log_one_more(-share) } else { 0.0 };
            let log_share = if mixture { share.ln() } else { f64::NEG_INFINITY };
            let ready = usable
                && !drafts.is_empty()
                && finite_f64(draft_by)
                && draft_by > 0.0
                && is_some(weight)
                && finite_f64(low_z)
                && finite_f64(high_z)
                && finite_f64(draft_z);
            let draft: &[f32] = if ready {
                let row = draft_rows[item] as usize;
                &drafts[row * tokens..row * tokens + tokens]
            } else {
                it.valid = 0;
                next = end;
                &[]
            };
            let (draft_by_f32, to_draft) = (draft_by as f32, (log_less - draft_z) as f32);
            'next: while next < end {
                let token = next;
                next += 256;
                let (id, logit) = (first + token as i32, of.logits[token]);
                if !finite(logit) {
                    it.valid = 0;
                    continue;
                }
                let drafted = draft[token];
                let is_named = mixture && id == named;
                let exact = of.is_exact(token);
                let room = if exact { 0.0 } else { of.room(token) };
                // Half of the tokens go here: the draft surely has more of them.
                let high = near.above(logit, room);
                let has_draft = finite(drafted);
                let pad = if has_draft { Near::pad(drafted.abs(), to_draft, draft_by_f32) } else { 0.0 };
                let of_draft = drafted.mul_add(draft_by_f32, to_draft);
                let draft_low = if has_draft { of_draft - pad } else { f32::NEG_INFINITY };
                if !is_named && !(high > draft_low) {
                    continue;
                }
                let bound = of_ordered_f64(unsafe { BEST[0].load(Relaxed) });
                let by_f64 = exact || is_named;
                if !by_f64 {
                    if high < FAR {
                        tiny += 1;
                    } else {
                        let apart = draft_low - high;
                        let left =
                            if apart > -16.0 { exp_approx(apart).mul_add(-0.9995, 1.0).min(1.0) } else { 1.0 };
                        it.high_mass =
                            (exp_approx(high) as f64 * left as f64).mul_add(1.0005, it.high_mass);
                        if has_low {
                            let low = near.below(logit, room);
                            let draft_high = if has_draft { of_draft + pad } else { f32::NEG_INFINITY };
                            if low > draft_high && low > -80.0 {
                                let apart = draft_high - low;
                                let left = if apart > -16.0 {
                                    exp_approx(apart).mul_add(-1.0005, 1.0).max(0.0)
                                } else {
                                    1.0
                                };
                                it.low_mass =
                                    (exp_approx(low) as f64 * left as f64).mul_add(0.9995, it.low_mass);
                            }
                        }
                    }
                    draw_bits!('next, high as f64, bound, seed, position, id, FOR_RESIDUAL);
                }
                let high = above(logit, room);
                let mut log_q =
                    if has_draft { times_f64(drafted as f64, draft_by) - draft_z } else { f64::NEG_INFINITY };
                if mixture {
                    log_q = mixed(log_q, log_less, log_share, is_named);
                }
                let Some((mass, high)) = residual(high, log_q) else { continue };
                if by_f64 {
                    it.high_mass += mass;
                }
                let (mut low, mut has_score) = (NONE, false);
                if has_low {
                    if let Some((mass, log)) = residual(below(logit, room), log_q) {
                        low = log;
                        has_score = true;
                        if by_f64 {
                            it.low_mass += mass;
                        }
                    }
                }
                draw!('next, BEST, it, bound, has_score, low, high, seed, position, id, FOR_RESIDUAL);
            }
        }
        if tiny > 0 {
            it.high_mass = (tiny as f64).mul_add(TINY, it.high_mass);
        }

        each!(APART in [16 8 4 2 1] {
            it.join_lane(APART as u32);
        });
        if thread % 32 == 0 {
            unsafe { FOUND[thread / 32] = it };
        }
        thread::sync_threads();
        if thread == 0 {
            let mut all = DrawBounds::NOTHING;
            each!(W in [0 1 2 3 4 5 6 7] {
                all.join(unsafe { &FOUND[W] });
            });
            all.low_mass = sum_of_8!(warp => unsafe { FOUND[warp].low_mass });
            all.high_mass = sum_of_8!(warp => unsafe { FOUND[warp].high_mass });
            put!(out, item * parts + part, all.cleared());
        }
    }
}

#[cuda_module]
pub mod join_draws {
    use super::*;

    /// `pb_cert_interval_res_gumbel_final_kernel` (ds41_pb_cert_bv_cuda.cuh:2090): joins the parts of each item.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        found.len() == out.len() * parts, parts > 0, parts <= 16, out.len() <= grid.x,
    ))]
    pub fn join_draws(found: &[DrawBounds], mut out: DisjointSlice<DrawBounds>, parts: u32) {
        let _ = launch;
        let (item, parts) = (thread::blockIdx_x() as usize, parts as usize);
        if item >= out.len() {
            return;
        }
        let found = &found[item * parts..item * parts + parts];
        let (mut low, mut high) = ([0.0f64; PARTS], [0.0f64; PARTS]);
        let mut all = DrawBounds::NOTHING;
        let mut part = 0usize;
        while part < parts {
            low[part] = found[part].low_mass;
            high[part] = found[part].high_mass;
            all.join(&found[part]);
            part += 1;
        }
        all.low_mass = sum_by_pairs(&mut low, parts);
        all.high_mass = sum_by_pairs(&mut high, parts);
        put!(out, item, all.cleared());
    }
}
