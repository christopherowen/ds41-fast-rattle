//! The arithmetic of block verification with bounds instead of exact logits: every number is off by at most a guard
//! that goes to the safe side. The functions are those of ds41-fast's include/ds41_block_verify.hpp,
//! ds41_stochastic_sam.hpp and ds41_pb_cert_bv.hpp. All sums have a fixed order, so that all ranks get the same bits.

use crate::device::*;
use cuda_device::{float, warp};

/// Most parts that a rank's vocabulary is cut into, a block for each.
pub const PARTS: usize = 16;
/// Most drafted tokens.
pub const DEPTH: usize = 8;

/// Below this a logarithm counts as that of zero, which is written as `NONE`.
pub const LEAST: f64 = -1e290;
pub const NONE: f64 = -1e300;
/// `exp` of this or less is zero.
pub const VANISHES: f64 = -745.0;
/// No Gumbel noise from 52 random bits is above this.
pub const MOST_NOISE: f64 = 37.0;
/// What the rounding of a sum's logarithm and of a probability can be off by.
pub const OF_SUM: f64 = 1e-10;
pub const OF_CHANCE: f64 = 1e-11;

/// Which kind of proposal a token came from, where it wasn't the draft alone: a mixture of the draft and a token that
/// the suffix automaton names, or only that token.
pub const MIXTURE: u8 = 1;
pub const POINT: u8 = 2;

/// What the random bits are for.
pub const FOR_UNIFORM: u32 = 0x4256_5531;
pub const FOR_RESIDUAL: u32 = 0x4256_5231;

/// `ShardLogSumExpTok`: a sum of `exp(x - most)`, and the logit of the drafted token where this rank has it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Share {
    most: f64,
    sum: f64,
    logit: f64,
    found: i32,
    pad: i32,
}

/// `ShardIntervalLseTok`: the same as a `Share`, with a sum that is too low and one that is too high. `exact` says
/// whether the drafted token's logit is.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShareBounds {
    pub low_most: f64,
    pub low_sum: f64,
    pub high_most: f64,
    pub high_sum: f64,
    pub logit: f64,
    pub found: i32,
    pub exact: i32,
}

/// `ShardIntervalCand`: bounds of the residual's mass, the token whose score is surely the greatest, and the two whose
/// scores may be greatest. A token is -1 where there is none.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DrawBounds {
    pub low_mass: f64,
    pub high_mass: f64,
    pub best: f64,
    pub tops: [f64; 2],
    pub best_token: i32,
    pub top_tokens: [i32; 2],
    pub valid: i32,
    pub pad: i32,
}

#[inline(always)]
pub fn finite_f64(value: f64) -> bool {
    value.abs() < f64::INFINITY
}

/// A finite logarithm that isn't one of zero.
#[inline(always)]
pub fn is_some(log: f64) -> bool {
    finite_f64(log) && log > LEAST
}

/// `philox_verify_u64` (ds41_block_verify.hpp:235): 52 random bits by ten rounds of Philox4x32.
#[inline(always)]
pub fn random_bits(seed: u64, position: u64, id: u32, domain: u32) -> u64 {
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    let (mut c0, mut c1, mut c2, mut c3) = (id, position as u32, (position >> 32) as u32, domain);
    each!(ROUND in [0 1 2 3 4 5 6 7 8 9] {
        if ROUND > 0 {
            k0 = k0.wrapping_add(0x9E37_79B9);
            k1 = k1.wrapping_add(0xBB67_AE85);
        }
        let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
        (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
    });
    let _ = (c2, c3);
    ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1)
}

/// Random bits as a number between 0 and 1, and neither of them.
#[inline(always)]
pub fn uniform(bits: u64) -> f64 {
    (bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

/// A bound from above for the noise that bits give, from the 24 high ones.
#[inline(always)]
pub fn noise_bound(bits: u64) -> f64 {
    const LN_2: f32 = core::f32::consts::LN_2;
    let high = (bits >> 28) as u32;
    if high < 0xFF_0000 {
        let near = float::lg2_approx_f32((high + 1) as f32 * (1.0 / 16_777_216.0)) * -LN_2;
        (float::lg2_approx_f32(near) * -LN_2) as f64 + 0.1
    } else {
        MOST_NOISE
    }
}

/// `exp` of an f32 as `__expf` has it.
#[inline(always)]
pub fn exp_approx(x: f32) -> f32 {
    float::ex2_approx_f32(x * core::f32::consts::LOG2_E)
}

/// An f64's bits as an integer in the same order, and back.
#[inline(always)]
pub fn ordered_f64(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits >> 63 != 0 { !bits } else { bits ^ 1 << 63 }
}

#[inline(always)]
pub fn of_ordered_f64(bits: u64) -> f64 {
    f64::from_bits(if bits >> 63 != 0 { bits ^ 1 << 63 } else { !bits })
}

/// `expm1` for numbers up to 0, as CUDA computes it.
#[inline(always)]
pub fn exp_less_one(x: f64) -> f64 {
    if x <= -53.0 {
        return -1.0;
    }
    let high = ((x.to_bits() >> 32) as u32) << 1;
    let shifted = x.mul_add(f64::from_bits(0x3FF7_1547_652B_82FE), f64::from_bits(0x4338_0000_0000_0000));
    let turns = shifted + f64::from_bits(0xC338_0000_0000_0000);
    let rest = turns.mul_add(f64::from_bits(0xBFE6_2E42_FEFA_39EF), x);
    let rest = turns.mul_add(f64::from_bits(0xBC7A_BC9E_3B39_803F), rest);
    let small = high < 0x7FB3_E647;
    let r = if small { x } else { rest };
    let n = if small { 0 } else { shifted.to_bits() as u32 };
    let p = r.mul_add(f64::from_bits(0x3E21_F407_6ACD_15B6), f64::from_bits(0x3E5A_F86D_8EBD_13CD));
    let p = p.mul_add(r, f64::from_bits(0x3E92_7E50_92BA_033D));
    let p = p.mul_add(r, f64::from_bits(0x3EC7_1DDE_6C5F_9DA1));
    let p = p.mul_add(r, f64::from_bits(0x3EFA_01A0_18D0_34E6));
    let p = p.mul_add(r, f64::from_bits(0x3F2A_01A0_1B3B_6940));
    let p = p.mul_add(r, f64::from_bits(0x3F56_C16C_16C1_B5DD));
    let p = p.mul_add(r, f64::from_bits(0x3F81_1111_1110_F74D));
    let p = p.mul_add(r, f64::from_bits(0x3FA5_5555_5555_554D));
    let p = p.mul_add(r, f64::from_bits(0x3FC5_5555_5555_5557));
    let p = p.mul_add(r, 0.5);
    let p = (r * p).mul_add(r, r);
    let by = f64::from_bits(((n << 20).wrapping_add(0x3FF0_0000) as u64) << 32);
    if high == 0 { x } else { p.mul_add(by, by - 1.0) }
}

/// `log1p` as CUDA computes it.
#[inline(always)]
pub fn log_one_more(x: f64) -> f64 {
    let high = f32::from_bits((x.to_bits() >> 32) as u32);
    if high < f32::from_bits(0x3FE5_5555) && high > f32::from_bits(0xBFD9_9999) {
        let less = times_f64(x / (x + 2.0), -x); // ptxas leaves the product and the sum apart, as in the original
        let r = x + less;
        let s = r * r;
        let p = s.mul_add(f64::from_bits(0x3EB3_72FB_2FBE_14B5), f64::from_bits(0x3ED0_87FF_CEB2_DC44));
        let p = p.mul_add(s, f64::from_bits(0x3EF3_B9FF_890F_468C));
        let p = p.mul_add(s, f64::from_bits(0x3F17_457E_FD51_BAF8));
        let p = p.mul_add(s, f64::from_bits(0x3F3C_71C8_DE3C_E825));
        let p = p.mul_add(s, f64::from_bits(0x3F62_4924_8FA4_661F));
        let p = p.mul_add(s, f64::from_bits(0x3F89_9999_999D_70C4));
        let p = p.mul_add(s, f64::from_bits(0x3FB5_5555_5555_5462));
        x + (s * p).mul_add(r, less)
    } else {
        (x + 1.0).ln()
    }
}

/// `ssam_logaddexp` (ds41_stochastic_sam.hpp:70)
#[inline(always)]
pub fn log_of_sum(x: f64, y: f64) -> f64 {
    match (is_some(x), is_some(y)) {
        (false, false) => f64::NEG_INFINITY,
        (false, true) => y,
        (true, false) => x,
        (true, true) => {
            let (more, less) = if x >= y { (x, y) } else { (y, x) };
            let apart = less - more;
            if apart <= -40.0 { more } else { more + log_one_more(apart.exp()) }
        }
    }
}

/// A probability between 0 and 1, or zero for what isn't finite.
#[inline(always)]
pub fn clamp(value: f64) -> f64 {
    if !finite_f64(value) || value < 0.0 { 0.0 } else if value > 1.0 { 1.0 } else { value }
}

/// The logarithm of the mixture's chance of a token: `is_it` says whether the automaton named it.
#[inline(always)]
pub fn mixed(log_q: f64, log_less: f64, log_share: f64, is_it: bool) -> f64 {
    let of_draft = if is_some(log_q) { log_less + log_q } else { f64::NEG_INFINITY };
    if is_it { log_of_sum(of_draft, log_share) } else { of_draft }
}

/// `log_q_mix` (ds41_stochastic_sam.hpp:261): the same with the automaton's `share` instead of its logarithm.
#[inline(always)]
pub fn mixed_by(log_q: f64, share: f64, token: i32, named: i32) -> f64 {
    let share = clamp(share);
    if share <= 0.0 || named < 0 {
        log_q
    } else if share >= 1.0 {
        if token == named { 0.0 } else { f64::NEG_INFINITY }
    } else {
        let of_draft = if is_some(log_q) { log_one_more(-share) + log_q } else { f64::NEG_INFINITY };
        if token == named { log_of_sum(of_draft, share.ln()) } else { of_draft }
    }
}

/// `compute_log_residual_exact` (ds41_block_verify.hpp:720): `exp(a) - exp(b)` and its logarithm, if that is above 0.
#[inline(always)]
pub fn residual(a: f64, b: f64) -> Option<(f64, f64)> {
    if !is_some(a) || !(a > b) {
        return None;
    }
    let apart = b - a;
    let left = if b > LEAST && apart > -40.0 { -exp_less_one(apart) } else { 1.0 };
    if left > 0.0 { Some((if a > VANISHES { a.exp() * left } else { 0.0 }, a + left.ln())) } else { None }
}

/// `merge_logsumexp2` (ds41_block_verify.hpp:325)
#[inline(always)]
pub fn merge(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let has_a = a.1 > 0.0 && a.0 > LEAST;
    let has_b = b.1 > 0.0 && b.0 > LEAST;
    if !has_a && !has_b {
        (NONE, 0.0)
    } else if !has_a {
        b
    } else if !has_b {
        a
    } else {
        let (more, less) = if a.0 >= b.0 { (a, b) } else { (b, a) };
        (more.0, less.1.mul_add((less.0 - more.0).exp(), more.1))
    }
}

/// The merged sums of all ranks. Four go by pairs.
macro_rules! merge_all {
    ($ranks:expr, $rank:ident => $part:expr) => {{
        let part = |$rank: usize| $part;
        if $ranks == 4 {
            merge(merge(part(0), part(1)), merge(part(2), part(3)))
        } else {
            let mut sum = (NONE, 0.0);
            let mut rank = 0usize;
            while rank < $ranks {
                sum = merge(sum, part(rank));
                rank += 1;
            }
            sum
        }
    }};
}

/// `merge_logsumexp_shards` (ds41_block_verify.hpp:371): the logarithm of the sum over all ranks, and that of the
/// drafted token's share in it. The last value says whether the first is finite.
#[inline(always)]
pub fn merge_ranks(shares: &[Share], at: usize, stride: usize, ranks: usize, by: f64) -> (f64, f64, bool) {
    if !finite_f64(by) || by <= 0.0 {
        return (0.0, NONE, false);
    }
    let (most, sum) = merge_all!(ranks, rank => {
        let share = &shares[rank * stride + at];
        (share.most, share.sum)
    });
    if !(sum > 0.0) || !finite_f64(most) || !finite_f64(sum) {
        return (0.0, NONE, false);
    }
    let log_z = most + sum.ln();
    let mut logit = f64::NEG_INFINITY;
    let mut rank = 0;
    while rank < ranks {
        let share = &shares[rank * stride + at];
        if share.found != 0 {
            logit = share.logit;
            break;
        }
        rank += 1;
    }
    let valid = finite_f64(log_z);
    (log_z, if finite_f64(logit) && valid { times_f64(logit, by) - log_z } else { f64::NEG_INFINITY }, valid)
}

/// What the ranks know together of a drafted token: bounds of the sum's logarithm, and of the token's share in it.
#[derive(Clone, Copy)]
pub struct Known {
    pub log_z: [f64; 2],
    pub log_p: [f64; 2],
    pub valid: bool,
}

/// `merge_interval_lse_shards` (ds41_pb_cert_bv.hpp:542). A token without an exact logit gives nothing valid.
#[inline(always)]
pub fn merge_bounds(shares: &[ShareBounds], at: usize, stride: usize, ranks: usize, by: f64) -> Known {
    let mut it = Known { log_z: [0.0; 2], log_p: [NONE; 2], valid: false };
    if !finite_f64(by) || by <= 0.0 {
        return it;
    }
    let low = merge_all!(ranks, rank => {
        let share = &shares[rank * stride + at];
        (share.low_most, share.low_sum)
    });
    let high = merge_all!(ranks, rank => {
        let share = &shares[rank * stride + at];
        (share.high_most, share.high_sum)
    });
    if !(low.1 > 0.0)
        || !(high.1 > 0.0)
        || !finite_f64(low.0)
        || !finite_f64(low.1)
        || !finite_f64(high.0)
        || !finite_f64(high.1)
    {
        return it;
    }
    it.log_z = [low.0 + low.1.ln() - OF_SUM, high.0 + high.1.ln() + OF_SUM];
    if !finite_f64(it.log_z[0]) || !finite_f64(it.log_z[1]) || it.log_z[0] > it.log_z[1] {
        return it;
    }
    let (mut logit, mut exact) = (f64::NEG_INFINITY, false);
    let mut rank = 0;
    while rank < ranks {
        let share = &shares[rank * stride + at];
        if share.found != 0 {
            logit = share.logit;
            exact = share.exact != 0;
            break;
        }
        rank += 1;
    }
    if !exact || !finite_f64(logit) {
        return it;
    }
    let scaled = times_f64(logit, by);
    it.log_p = [scaled - it.log_z[1] - OF_CHANCE, scaled - it.log_z[0] + OF_CHANCE];
    it.valid = finite_f64(it.log_p[0]) && finite_f64(it.log_p[1]);
    it
}

/// Whether a token's score beats the best one. The least token wins between equals.
#[inline(always)]
pub fn beats(score: f64, token: i32, best: f64, chosen: i32) -> bool {
    chosen < 0 || score > best || (score == best && token < chosen)
}

impl DrawBounds {
    pub const NOTHING: Self = Self {
        low_mass: 0.0,
        high_mass: 0.0,
        best: NONE,
        tops: [NONE; 2],
        best_token: -1,
        top_tokens: [-1; 2],
        valid: 1,
        pad: 0,
    };

    /// `update_top2_ub` (ds41_pb_cert_bv.hpp:512): the two greatest scores of different tokens.
    #[inline(always)]
    pub fn add_top(&mut self, score: f64, token: i32) {
        if token < 0 {
            return;
        }
        let [first, second] = self.top_tokens;
        if token == first {
            if score > self.tops[0] {
                self.tops[0] = score;
            }
        } else if beats(score, token, self.tops[0], first) {
            self.tops = [score, self.tops[0]];
            self.top_tokens = [token, first];
        } else if token == second {
            if score > self.tops[1] {
                self.tops[1] = score;
            }
        } else if beats(score, token, self.tops[1], second) {
            self.tops[1] = score;
            self.top_tokens[1] = token;
        }
    }

    /// Takes over what another one found. The masses are for the caller, because their order matters.
    #[inline(always)]
    pub fn join(&mut self, other: &Self) {
        self.valid &= other.valid;
        if other.best_token >= 0 && beats(other.best, other.best_token, self.best, self.best_token) {
            self.best = other.best;
            self.best_token = other.best_token;
        }
        self.add_top(other.tops[0], other.top_tokens[0]);
        self.add_top(other.tops[1], other.top_tokens[1]);
    }

    /// The same with `NONE` for the score of a token that isn't there.
    #[inline(always)]
    pub fn cleared(mut self) -> Self {
        if self.best_token < 0 {
            self.best = NONE;
        }
        each!(I in [0 1] {
            if self.top_tokens[I] < 0 {
                self.tops[I] = NONE;
            }
        });
        self
    }

    /// The same of the lane whose number differs by `apart`, masses included.
    #[inline(always)]
    pub fn join_lane(&mut self, apart: u32) {
        let other = Self {
            low_mass: warp::shuffle_xor_f64(self.low_mass, apart),
            high_mass: warp::shuffle_xor_f64(self.high_mass, apart),
            best: warp::shuffle_xor_f64(self.best, apart),
            tops: [warp::shuffle_xor_f64(self.tops[0], apart), warp::shuffle_xor_f64(self.tops[1], apart)],
            best_token: warp::shuffle_xor(self.best_token as u32, apart) as i32,
            top_tokens: [
                warp::shuffle_xor(self.top_tokens[0] as u32, apart) as i32,
                warp::shuffle_xor(self.top_tokens[1] as u32, apart) as i32,
            ],
            valid: warp::shuffle_xor(self.valid as u32, apart) as i32,
            pad: 0,
        };
        self.low_mass += other.low_mass;
        self.high_mass += other.high_mass;
        self.join(&other);
    }
}

/// The sum of the first values, two by two.
#[inline(always)]
pub fn sum_by_pairs(values: &mut [f64; PARTS], count: usize) -> f64 {
    let mut left = count;
    while left > 1 {
        let half = left / 2;
        let mut at = 0;
        while at < half {
            values[at] = values[2 * at] + values[2 * at + 1];
            at += 1;
        }
        if left % 2 == 1 {
            values[half] = values[left - 1];
        }
        left = left.div_ceil(2);
    }
    values[0]
}

/// The sum of a value of each of the block's eight warps.
macro_rules! sum_of_8 {
    ($warp:ident => $value:expr) => {{
        let of = |$warp: usize| $value;
        ((of(0) + of(1)) + (of(2) + of(3))) + ((of(4) + of(5)) + (of(6) + of(7)))
    }};
}

pub(crate) use sum_of_8;
