//! Block verification: how many of a draft's tokens stay, and which token comes after them, drawn so that the output
//! has exactly the target's distribution. Every rank has a part of the vocabulary. A first round sums `exp` over the
//! logits of the target and of the draft. The second one draws from what the target has more of than the draft.
//!
//! The paths and lines are those of ds41-fast's include/ds41_block_verify_cuda.cuh, and the functions here are those of
//! ds41_block_verify.hpp, ds41_stochastic_sam.hpp and ds41_ot_fork_exact.hpp. All sums have a fixed order, so that all
//! ranks get the same bits.

use crate::place;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU64};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::{Grid, put};

/// Most parts that a rank's vocabulary is cut into, a block for each.
const PARTS: usize = 16;
/// Most drafted tokens.
const DEPTH: usize = 8;
/// Most tokens that a fork's siblings are drawn from.
const SUPPORT: usize = 32;

/// Below this a logarithm counts as that of zero, which is written as `NONE`.
const LEAST: f64 = -1e290;
const NONE: f64 = -1e300;
/// `exp` of this or less is zero.
const VANISHES: f64 = -745.0;
/// No Gumbel noise from 52 random bits is above this.
const MOST_NOISE: f64 = 37.0;

/// Which kind of proposal a token came from, where it wasn't the draft alone: a mixture of the draft and a token that
/// the suffix automaton names, or only that token.
const MIXTURE: u8 = 1;
const POINT: u8 = 2;

/// What the random bits are for.
const FOR_UNIFORM: u32 = 0x4256_5531;
const FOR_RESIDUAL: u32 = 0x4256_5231;
const FOR_OUTSIDE: u32 = 0x534F_5231;
const FOR_SIBLING: [u32; 2] = [0x534F_5531, 0x534F_5532];

/// `ShardLogSumExpTok`: a sum of `exp(x - most)`, and the logit of the drafted token where this rank has it.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Share {
    pub most: f64,
    pub sum: f64,
    pub logit: f64,
    pub found: i32,
    pub pad: i32,
}

/// `ShardResidualCand`: the mass of the residual, and its best token or -1.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Candidate {
    pub mass: f64,
    pub score: f64,
    pub token: i32,
    pub pad: i32,
}

/// `R2PiggybackPacket`: a candidate with the ten sums of `PropCalMomentsShard`, and the target's probability of the
/// automaton's token.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Packet {
    pub candidate: Candidate,
    pub moments: [f64; 10],
    pub probability: f64,
}

/// `DeviceBlockVerifyR1Slot`
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Weights {
    pub log_z_p: [f64; DEPTH],
    pub log_z_q: [f64; DEPTH],
    pub log_p: [f64; DEPTH],
    pub log_q: [f64; DEPTH],
    pub weight: [f64; DEPTH + 1],
    pub log_weight: [f64; DEPTH + 1],
    pub uniform: [f64; DEPTH + 1],
    pub depth: i32,
    pub token_depth: i32,
}

/// `DeviceBlockVerifyResult`
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Verdict {
    pub accepted: i32,
    pub token: i32,
    pub proposed: i32,
    pub needs_fallback: i32,
    pub sibling_token: i32,
    pub pad: i32,
    pub weight: [f64; DEPTH + 1],
    pub log_weight: [f64; DEPTH + 1],
    pub mass: [f64; DEPTH + 1],
}

/// `SparseForkSupport`: the tokens that a fork's siblings are drawn from, and how likely each one is.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Support {
    pub count: i32,
    pub depth: i32,
    pub primary: i32,
    pub siblings: i32,
    pub sibling: [i32; 2],
    pub place: [i32; 2],
    pub tokens: [i32; SUPPORT],
    pub chances: [[f64; SUPPORT]; 2],
}

/// `ShardSparseForkR2Payload`: the residual of each of those tokens, and the mass and the best of all others.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct ForkShare {
    pub inside: [f64; SUPPORT],
    pub outside: f64,
    pub score: f64,
    pub token: i32,
    pub valid: i32,
    pub pad: [i32; 2],
}

/// `SparseOtForkDecision`
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Decision {
    pub accepted: i32,
    pub sibling: i32,
    pub token: i32,
    pub sibling_token: i32,
    pub needs_fallback: i32,
    pub path: i32,
    pub chance: [f64; 2],
    pub uniform: [f64; 2],
    pub mass: [f64; 3],
}

/// The candidates that make up a `ForkShare`, which travels in their place.
const FORK_SHARE: usize = 12;

#[inline(always)]
fn finite(value: f64) -> bool {
    value.abs() < f64::INFINITY
}

#[inline(always)]
fn finite_f32(value: f32) -> bool {
    value.abs() < f32::INFINITY
}

/// A product that stays one instruction. The compiler fuses some with the sum they go into where nvcc doesn't.
#[inline(always)]
fn product(x: f64, y: f64) -> f64 {
    let it: f64;
    unsafe { ptx_asm!("mul.rn.f64 %0, %1, %2;", out("=d") it, in("d") x, in("d") y, options(register_only)) };
    it
}

/// `x * y - z` as nvcc leaves it to ptxas: a product and a difference, neither with a rounding mode, so that ptxas
/// fuses them in both kernels.
#[inline(always)]
fn product_less(x: f64, y: f64, z: f64) -> f64 {
    let it: f64;
    unsafe {
        ptx_asm!(
            "{ .reg .f64 one; mul.f64 one, %1, %2; sub.f64 %0, one, %3; }",
            out("=d") it, in("d") x, in("d") y, in("d") z, options(register_only),
        )
    };
    it
}

/// A finite logarithm that isn't one of zero.
#[inline(always)]
fn is_some(log: f64) -> bool {
    finite(log) && log > LEAST
}

/// `philox_verify_u64` (ds41_block_verify.hpp:235): 52 random bits by ten rounds of Philox4x32.
#[inline(always)]
fn random_bits(seed: u64, position: u64, id: u32, domain: u32) -> u64 {
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    let (mut c0, mut c1, mut c2, mut c3) = (id, position as u32, (position >> 32) as u32, domain);
    let mut round = 0u32;
    while round < 10 {
        let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
        (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
        round += 1;
    }
    ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1)
}

/// Random bits as a number between 0 and 1, and neither of them.
#[inline(always)]
fn uniform(bits: u64) -> f64 {
    (bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

#[inline(always)]
fn gumbel(bits: u64) -> f64 {
    -(-uniform(bits).ln()).ln()
}

/// A bound from above for the noise that bits give, from the 24 high ones.
#[inline(always)]
fn noise_bound(bits: u64) -> f64 {
    let high = (bits >> 28) as u32;
    if high < 0xFF_0000 {
        let near = (high + 1) as f32 * (1.0 / 16_777_216.0);
        (-(-near.ln()).ln()) as f64 + 0.1
    } else {
        MOST_NOISE
    }
}

/// An f64's bits as an integer in the same order, and back.
#[inline(always)]
fn ordered(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits >> 63 != 0 { !bits } else { bits ^ 1 << 63 }
}

#[inline(always)]
fn unordered(bits: u64) -> f64 {
    f64::from_bits(if bits >> 63 != 0 { bits ^ 1 << 63 } else { !bits })
}

/// `expm1` for numbers from -40 up to 0, as CUDA computes it.
#[inline(always)]
fn exp_less_one(x: f64) -> f64 {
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
fn log_one_more(x: f64) -> f64 {
    let high = f32::from_bits((x.to_bits() >> 32) as u32);
    if high < f32::from_bits(0x3FE5_5555) && high > f32::from_bits(0xBFD9_9999) {
        let less = product(x / (x + 2.0), -x);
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
fn log_of_sum(x: f64, y: f64) -> f64 {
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
fn clamp(value: f64) -> f64 {
    if !finite(value) || value < 0.0 { 0.0 } else if value > 1.0 { 1.0 } else { value }
}

/// The logarithm of the mixture's chance of a token: `is_it` says whether the automaton named it.
#[inline(always)]
fn mixed(log_q: f64, log_less: f64, log_share: f64, is_it: bool) -> f64 {
    let of_draft = if is_some(log_q) { log_less + log_q } else { f64::NEG_INFINITY };
    if is_it { log_of_sum(of_draft, log_share) } else { of_draft }
}

/// `1 - exp(b - a)`, or 0 where nothing is left. `a` is more than `b`.
#[inline(always)]
fn left_over(a: f64, b: f64) -> f64 {
    let apart = b - a;
    if b > LEAST && apart > -40.0 { -exp_less_one(apart) } else { 1.0 }
}

/// `merge_logsumexp2` (ds41_block_verify.hpp:325)
#[inline(always)]
fn merge(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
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

/// `merge_logsumexp_shards` (ds41_block_verify.hpp:371): the logarithm of the sum over all ranks, and that of the
/// drafted token's share in it.
#[inline(always)]
fn merge_ranks(shares: &[Share], at: usize, stride: usize, ranks: usize, by: f64) -> (f64, f64) {
    if !finite(by) || by <= 0.0 {
        return (0.0, NONE);
    }
    let part = |rank: usize| {
        let share = &shares[rank * stride + at];
        (share.most, share.sum)
    };
    let (most, sum) = if ranks == 4 {
        merge(merge(part(0), part(1)), merge(part(2), part(3)))
    } else {
        let mut sum = (NONE, 0.0);
        let mut rank = 0;
        while rank < ranks {
            sum = merge(sum, part(rank));
            rank += 1;
        }
        sum
    };
    if !(sum > 0.0) || !finite(most) || !finite(sum) {
        return (0.0, NONE);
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
    (log_z, if finite(logit) && finite(log_z) { product_less(logit, by, log_z) } else { f64::NEG_INFINITY })
}

/// Whether a token's score beats the best one. The least token wins between equals.
#[inline(always)]
fn beats(score: f64, token: i32, best: f64, chosen: i32) -> bool {
    chosen < 0 || score > best || (score == best && token < chosen)
}

/// `merge_residual_shards` (ds41_block_verify.hpp:471): the mass of all ranks, and the best token.
#[inline(always)]
fn merge_candidates(all: &[Candidate], at: usize, stride: usize, ranks: usize) -> (f64, i32) {
    let mut mass = 0.0;
    let (mut best, mut chosen) = (f64::NEG_INFINITY, -1i32);
    if ranks == 4 {
        mass = (all[at].mass + all[stride + at].mass) + (all[2 * stride + at].mass + all[3 * stride + at].mass);
    }
    let mut rank = 0;
    while rank < ranks {
        let one = &all[rank * stride + at];
        if ranks != 4 {
            mass += one.mass;
        }
        if one.token >= 0 && beats(one.score, one.token, best, chosen) {
            best = one.score;
            chosen = one.token;
        }
        rank += 1;
    }
    (mass, chosen)
}

/// The sum of the first values, two by two.
#[inline(always)]
fn sum_by_pairs(values: &mut [f64; PARTS], count: usize) -> f64 {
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

/// The sum over a warp's lanes, which all of them get.
#[inline(always)]
fn warp_total(mut sum: f64) -> f64 {
    sum += warp::shuffle_xor_f64(sum, 16);
    sum += warp::shuffle_xor_f64(sum, 8);
    sum += warp::shuffle_xor_f64(sum, 4);
    sum += warp::shuffle_xor_f64(sum, 2);
    sum + warp::shuffle_xor_f64(sum, 1)
}

/// The sum of eight values in shared memory from `$at` on.
macro_rules! sum_of_8 {
    ($of:ident, $at:expr) => {
        unsafe {
            (($of[$at] + $of[$at + 1]) + ($of[$at + 2] + $of[$at + 3]))
                + (($of[$at + 4] + $of[$at + 5]) + ($of[$at + 6] + $of[$at + 7]))
        }
    };
}

/// The best token of a warp's lanes, which all of them get.
macro_rules! best_of_warp {
    ($best:ident, $chosen:ident, $($apart:literal)*) => {
        $(
            let score = warp::shuffle_xor_f64($best, $apart);
        let token = warp::shuffle_xor($chosen as u32, $apart) as i32;
            if token >= 0 && beats(score, token, $best, $chosen) {
                $best = score;
                $chosen = token;
            }
        )*
    };
}

/// The best token of the block's eight warps, or `NONE` and -1.
macro_rules! best_of_block {
    ($scores:ident, $tokens:ident) => {{
        let (mut best, mut chosen) = (NONE, -1i32);
        let mut warp = 0usize;
        while warp < 8 {
            let (score, token) = unsafe { ($scores[warp], $tokens[warp]) };
            if token >= 0 && beats(score, token, best, chosen) {
                best = score;
                chosen = token;
            }
            warp += 1;
        }
        (best, chosen)
    }};
}

/// Draws a token's noise, and keeps the token if its score is the lane's best. `$bound` holds the best score of the
/// block so far. A token that can't reach it needs no exact noise, and changes nothing. `$most` is the score without
/// noise or more, and `$prune` says whether to look at the bound.
macro_rules! draw {
    (
        $bound:ident, $best:ident, $chosen:ident, $base:expr, $most:expr, $prune:expr, $seed:expr, $position:expr,
        $token:expr, $domain:expr
    ) => {{
        let bound = unordered(unsafe { $bound[0].load(Relaxed) });
        let prune: bool = $prune;
        if !(prune && $most + MOST_NOISE < bound) {
            let bits = random_bits($seed, $position, $token as u32, $domain);
            if !(prune && $most + noise_bound(bits) < bound) {
                let score = $base + gumbel(bits);
                if beats(score, $token, $best, $chosen) {
                    $best = score;
                    $chosen = $token;
                    if score > bound {
                        unsafe { $bound[0].fetch_max(ordered(score), Relaxed) };
                    }
                }
            }
        }
    }};
}

/// Four logits that one load fetches.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Four([f32; 4]);

/// Runs `$body` for each logit of a lane's share of a row from `$from` up to `$to`. Where the row starts at a multiple
/// of 16 bytes, a lane gets four logits that follow each other.
macro_rules! each_logit {
    ($logits:ident, $row:expr, $from:expr, $to:expr, $thread:expr, |$logit:ident| $body:block) => {{
        let (row, from, to, thread): (usize, usize, usize, usize) = ($row, $from, $to, $thread);
        assert!(row + to <= $logits.len());
        let start = unsafe { $logits.as_ptr().add(row) };
        let mut tail = from;
        if start as usize % 16 == 0 {
            let (first, last) = (from.div_ceil(4), to / 4);
            let mut at = from + thread;
            while at < to && at < first * 4 {
                let $logit = unsafe { *start.add(at) };
                $body
                at += 256;
            }
            let mut at = first + thread;
            while at < last {
                let four = unsafe { *(start as *const Four).add(at) }.0;
                { let $logit = four[0]; $body }
                { let $logit = four[1]; $body }
                { let $logit = four[2]; $body }
                { let $logit = four[3]; $body }
                at += 256;
            }
            tail = if last * 4 > from { last * 4 } else { from };
        }
        let mut at = tail + thread;
        while at < to {
            let $logit = unsafe { *start.add(at) };
            $body
            at += 256;
        }
    }};
}

/// `rt_sharded_logsumexp_and_tok_part_kernel` (:93): the sum of `exp` over a part of each row, and the logit of the
/// row's drafted token. The rows are the target's, and then as many of the draft's, if `draft` isn't empty. A row less
/// than zero is one of the automaton's, which has all the mass on one token.
#[cuda_module]
pub mod sum_part {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        tokens.len() == rows.len(), count <= grid.x, rows.len() + draft_rows.len() <= grid.y,
    ))]
    pub fn sum_part(
        logits: &[f32], draft: &[f32], rows: &[i32], draft_rows: &[i32], tokens: &[i32], by: &[f64], draft_by: &[f64],
        mut parts: DisjointSlice<Share, Grid>, width: u32, first: u32, count: u32,
    ) {
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let block_row = thread::blockIdx_y() as usize;
        let of_draft = draft.len() > 0 && block_row >= rows.len();
        let index = if of_draft { block_row - rows.len() } else { block_row };
        if index >= rows.len() || part >= count as usize {
            return;
        }
        let to = block_row * count as usize + part;
        let thread = thread::threadIdx_x() as usize;
        let logits = if of_draft { draft } else { logits };
        let row = if of_draft { draft_rows[index] } else { rows[index] };
        if row < 0 || logits.len() == 0 {
            if thread == 0 {
                let sum = if part == 0 { 1.0 } else { 0.0 };
                put!(parts, to, Share { most: 0.0, sum, logit: f64::NEG_INFINITY, found: 0, pad: 0 });
            }
            return;
        }
        let by = if of_draft { draft_by[index] } else { by[index] };
        let valid = finite(by) && by > 0.0;
        let width = width as usize;
        let row = row as usize * width;
        let chunk = width.div_ceil(count as usize);
        let from = part * chunk;
        let end = if from + chunk < width { from + chunk } else { width };

        let mut most = f32::NEG_INFINITY;
        if valid && from < end {
            each_logit!(logits, row, from, end, thread, |logit| {
                if finite_f32(logit) && logit > most {
                    most = logit;
                }
            });
        }
        most = most.max(warp::shuffle_xor_f32(most, 16));
        most = most.max(warp::shuffle_xor_f32(most, 8));
        most = most.max(warp::shuffle_xor_f32(most, 4));
        most = most.max(warp::shuffle_xor_f32(most, 2));
        most = most.max(warp::shuffle_xor_f32(most, 1));
        if thread % 32 == 0 {
            unsafe { MOST[thread / 32] = most };
        }
        thread::sync_threads();
        if thread < 32 {
            let mut most = if thread < 8 { unsafe { MOST[thread] } } else { f32::NEG_INFINITY };
            most = most.max(warp::shuffle_xor_f32(most, 4));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            if thread == 0 {
                unsafe { MOST[0] = most };
            }
        }
        thread::sync_threads();
        let most = unsafe { MOST[0] };
        let has_most = valid && finite_f32(most);
        let most = if has_most { most as f64 * by } else { NONE };

        let mut sum = 0.0f64;
        if has_most {
            each_logit!(logits, row, from, end, thread, |logit| {
                if finite_f32(logit) {
                    let below = product_less(logit as f64, by, most);
                    if below > VANISHES {
                        sum += below.exp();
                    }
                }
            });
        }
        let sum = warp_total(sum);
        if thread % 32 == 0 {
            unsafe { SUMS[thread / 32] = sum };
        }
        thread::sync_threads();
        if thread == 0 {
            let mut out = Share { most, sum: sum_of_8!(SUMS, 0), logit: NONE, found: 0, pad: 0 };
            let token = tokens[index].wrapping_sub(first as i32);
            if part == 0 && token >= 0 && (token as usize) < width {
                let logit = logits[row + token as usize];
                out.found = 1;
                out.logit = if finite_f32(logit) { logit as f64 } else { f64::NEG_INFINITY };
            }
            put!(parts, to, out);
        }
    }
}

/// `rt_sharded_logsumexp_and_tok_final_kernel` (:254): puts a row's parts together.
#[cuda_module]
pub mod sum_parts {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        count >= 1, count <= 16, rows.len() <= grid.x,
    ))]
    pub fn sum_parts(parts: &[Share], mut rows: DisjointSlice<Share>, count: u32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows.len() {
            return;
        }
        let count = count as usize;
        let first = row * count;
        let mut most = [0.0f64; PARTS];
        let mut sums = [0.0f64; PARTS];
        let mut part = 0;
        while part < count {
            most[part] = parts[first + part].most;
            sums[part] = parts[first + part].sum;
            part += 1;
        }
        let mut left = count;
        while left > 1 {
            let half = left / 2;
            let mut at = 0;
            while at < half {
                let both = merge((most[2 * at], sums[2 * at]), (most[2 * at + 1], sums[2 * at + 1]));
                most[at] = both.0;
                sums[at] = both.1;
                at += 1;
            }
            if left % 2 == 1 {
                most[half] = most[left - 1];
                sums[half] = sums[left - 1];
            }
            left = left.div_ceil(2);
        }
        let of_token = &parts[first];
        let out = Share { most: most[0], sum: sums[0], logit: of_token.logit, found: of_token.found, pad: 0 };
        put!(rows, row, out);
    }
}

/// `rt_sharded_residual_gumbel_argmax_part_kernel` (:307): draws from what the target has more of than the draft, in a
/// part of each row: `max(0, weight * p - q)`. Gives the mass of that, and its best token with noise. A row with no
/// draft (less than zero) draws from the target itself. `kinds`, `named` and `shares` say how the automaton took part
/// in the proposal, or are empty. If `moments` isn't empty, the kernel also sums the draft's two terms, `base` and
/// `markov`, over the target and the draft, and gives the target's probability of the automaton's token.
#[cuda_module]
pub mod draw_part {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        draft_rows.len() == rows.len(), count <= grid.x, rows.len() <= grid.y,
    ))]
    pub fn draw_part(
        logits: &[f32], draft: &[f32], rows: &[u32], draft_rows: &[i32], by: &[f64], draft_by: &[f64],
        log_weights: &[f64], log_z_p: &[f64], log_z_q: &[f64], seeds: &[u64], positions: &[u64],
        mut parts: DisjointSlice<Candidate, Grid>, width: u32, first: u32, count: u32, domain: u32, kinds: &[u8],
        named: &[i32], shares: &[f64], domains: &[u32], base: &[u16], markov: &[u16],
        mut moments: DisjointSlice<[f64; 10], Grid>, mut probabilities: DisjointSlice<f64, Grid>,
    ) {
        static mut BOUND: SharedArray<BlockAtomicU64, 1> = SharedArray::UNINIT;
        static mut MASS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 8> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 88> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let row = thread::blockIdx_y() as usize;
        if row >= rows.len() || part >= count as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let draft_row = draft_rows[row];
        let (kind, token, share) = if kinds.len() > 0 { (kinds[row], named[row], shares[row]) } else { (0, -1, 0.0) };
        let by = by[row];
        let (seed, position) = (seeds[row], positions[row]);
        let width = width as usize;
        let start = rows[row] as usize * width;
        let chunk = width.div_ceil(count as usize);
        let from = part * chunk;
        let end = if from + chunk < width { from + chunk } else { width };
        if thread == 0 {
            unsafe { BOUND[0].store(ordered(f64::NEG_INFINITY), Relaxed) };
        }
        thread::sync_threads();

        let collects = moments.len() > 0;
        let mut mass = 0.0f64;
        let (mut best, mut chosen) = (NONE, -1i32);
        let mut sums = [0.0f64; 10];
        let mut probability = 0.0f64;
        if kind == POINT {
            let (log_weight, log_z) = (log_weights[row], log_z_p[row]);
            if is_some(log_weight) && finite(by) && by > 0.0 && finite(log_z) {
                let mut at = from + thread;
                while at < end {
                    let id = first as i32 + at as i32;
                    let logit = if id == token { f32::INFINITY } else { logits[start + at] };
                    if finite_f32(logit) {
                        let a = by.mul_add(logit as f64, log_weight) - log_z;
                        if is_some(a) {
                            if a > VANISHES {
                                mass += a.exp();
                            }
                            draw!(BOUND, best, chosen, a, a, true, seed, position, id, FOR_RESIDUAL);
                        }
                    }
                    at += 256;
                }
            }
        } else if draft_row < 0 {
            let domain = if domains.len() > 0 { domains[row] } else { domain };
            let mut at = from + thread;
            while at < end {
                let logit = logits[start + at];
                let has = finite_f32(logit);
                let base = product(by, if has { logit as f64 } else { NONE });
                let id = first as i32 + at as i32;
                draw!(BOUND, best, chosen, base, base, has, seed, position, id, domain);
                at += 256;
            }
        } else {
            let draft_start = draft_row as usize * width;
            let (draft_by, log_weight) = (draft_by[row], log_weights[row]);
            let (log_z, draft_log_z) = (log_z_p[row], log_z_q[row]);
            let mixes = kind == MIXTURE && token >= 0 && finite(share) && share > 0.0 && share < 1.0;
            let log_less = if mixes { log_one_more(-share) } else { 0.0 };
            let log_share = if mixes { share.ln() } else { f64::NEG_INFINITY };
            let valid = draft.len() > 0
                && is_some(log_weight)
                && finite(by)
                && by > 0.0
                && finite(draft_by)
                && draft_by > 0.0
                && finite(log_z)
                && finite(draft_log_z);
            let mut at = if valid { from + thread } else { end };
            while at < end {
                let logit = logits[start + at];
                if !finite_f32(logit) {
                    at += 256;
                    continue;
                }
                let draft_logit = draft[draft_start + at];
                let log_p = product_less(logit as f64, by, log_z);
                let a = log_weight + log_p;
                let log_q = if finite_f32(draft_logit) {
                    product_less(draft_logit as f64, draft_by, draft_log_z)
                } else {
                    f64::NEG_INFINITY
                };
                let id = first as i32 + at as i32;
                let mut b = log_q;
                if mixes {
                    b = mixed(log_q, log_less, log_share, id == token);
                    if collects && id == token && finite(log_p) && log_p > VANISHES {
                        probability = log_p.exp();
                    }
                }
                let more = is_some(a) && a > b;
                if collects {
                    let of_base = convert::bf16_to_f32(base[draft_start + at]) as f64 * draft_by;
                    let of_markov = convert::bf16_to_f32(markov[draft_start + at]) as f64 * draft_by;
                    let p = if finite(log_p) && log_p > VANISHES { log_p.exp() } else { 0.0 };
                    let q = if finite(log_q) && log_q > VANISHES { log_q.exp() } else { 0.0 };
                    let (q_base, q_markov) = (product(q, of_base), product(q, of_markov));
                    sums[0] = p.mul_add(of_base, sums[0]);
                    sums[1] = p.mul_add(of_markov, sums[1]);
                    sums[2] += q_base;
                    sums[3] += q_markov;
                    sums[4] = q_base.mul_add(of_base, sums[4]);
                    sums[5] = q_base.mul_add(of_markov, sums[5]);
                    sums[6] = q_markov.mul_add(of_markov, sums[6]);
                    if more {
                        sums[7] += q;
                        sums[8] += q_base;
                        sums[9] += q_markov;
                    }
                }
                let left = if more { left_over(a, b) } else { 0.0 };
                if left > 0.0 {
                    if a > VANISHES {
                        mass = a.exp().mul_add(left, mass);
                    }
                    draw!(BOUND, best, chosen, a + left.ln(), a, true, seed, position, id, FOR_RESIDUAL);
                }
                at += 256;
            }
        }

        let mass = warp_total(mass);
        best_of_warp!(best, chosen, 16 8 4 2 1);
        if thread % 32 == 0 {
            unsafe {
                MASS[thread / 32] = mass;
                SCORES[thread / 32] = best;
                TOKENS[thread / 32] = chosen;
            }
        }
        thread::sync_threads();
        let to = row * count as usize + part;
        if thread == 0 {
            let (score, token) = best_of_block!(SCORES, TOKENS);
            let mass = sum_of_8!(MASS, 0);
            put!(parts, to, Candidate { mass, score, token, pad: 0 });
        }
        if collects {
            let mut which = 0usize;
            #[unroll]
            while which < 11 {
                let sum = warp_total(if which < 10 { sums[which] } else { probability });
                if thread % 32 == 0 {
                    unsafe { SUMS[which * 8 + thread / 32] = sum };
                }
                which += 1;
            }
            thread::sync_threads();
            if thread == 0 {
                let all = [
                    sum_of_8!(SUMS, 0), sum_of_8!(SUMS, 8), sum_of_8!(SUMS, 16), sum_of_8!(SUMS, 24),
                    sum_of_8!(SUMS, 32), sum_of_8!(SUMS, 40), sum_of_8!(SUMS, 48), sum_of_8!(SUMS, 56),
                    sum_of_8!(SUMS, 64), sum_of_8!(SUMS, 72),
                ];
                put!(moments, to, all);
                let rest = sum_of_8!(SUMS, 80);
                put!(probabilities, to, rest);
            }
        }
    }
}

/// `rt_sharded_residual_gumbel_argmax_final_kernel` (:662): puts a row's parts together, and with `moments` also the
/// packet that takes the sums to the other ranks.
#[cuda_module]
pub mod draw_parts {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        count >= 1, count <= 16, rows.len() <= grid.x,
    ))]
    pub fn draw_parts(
        parts: &[Candidate], mut rows: DisjointSlice<Candidate>, count: u32, moments: &[[f64; 10]],
        probabilities: &[f64], mut packets: DisjointSlice<Packet>,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows.len() {
            return;
        }
        let count = count as usize;
        let first = row * count;
        let mut values = [0.0f64; PARTS];
        let (mut score, mut token) = (NONE, -1i32);
        let mut part = 0;
        while part < count {
            let one = &parts[first + part];
            values[part] = one.mass;
            if one.token >= 0 && beats(one.score, one.token, score, token) {
                score = one.score;
                token = one.token;
            }
            part += 1;
        }
        let candidate = Candidate { mass: sum_by_pairs(&mut values, count), score, token, pad: 0 };
        put!(rows, row, candidate);
        if packets.len() > 0 {
            let mut packet = Packet { candidate, moments: [0.0; 10], probability: 0.0 };
            let mut which = 0;
            while which < 10 {
                let mut part = 0;
                while part < count {
                    values[part] = moments[first + part][which];
                    part += 1;
                }
                packet.moments[which] = sum_by_pairs(&mut values, count);
                which += 1;
            }
            let mut part = 0;
            while part < count {
                packet.probability += probabilities[first + part];
                part += 1;
            }
            put!(packets, row, packet);
        }
    }
}

/// `bv_unpack_r2_piggyback_kernel` (:748): takes the candidates of all ranks out of the packets, unless `candidates` is
/// empty, and sums the rest of them.
#[cuda_module]
pub mod unpack {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        ranks >= 1, ranks <= 4, probabilities.len() == moments.len(), moments.len() <= 64 * grid.x,
    ))]
    pub fn unpack(
        packets: &[Packet], mut candidates: DisjointSlice<Candidate>, mut moments: DisjointSlice<[f64; 10]>,
        mut probabilities: DisjointSlice<f64>, ranks: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 64 + thread::threadIdx_x() as usize;
        let rows = moments.len();
        if at >= rows {
            return;
        }
        let mut sums = [0.0f64; 10];
        let mut probability = 0.0f64;
        let mut rank = 0;
        while rank < ranks as usize {
            let packet = &packets[rank * rows + at];
            if candidates.len() > 0 {
                put!(candidates, rank * rows + at, packet.candidate);
            }
            let mut which = 0;
            #[unroll]
            while which < 10 {
                sums[which] += packet.moments[which];
                which += 1;
            }
            probability += packet.probability;
            rank += 1;
        }
        put!(moments, at, sums);
        put!(probabilities, at, probability);
    }
}

/// `bv_merge4_lse_compute_w_kernel` (:782): for each slot, the probabilities of its drafted tokens under the target and
/// the draft, from the sums of all ranks, and the weights of block verification. The three flat arrays get what the
/// second round needs. A slot is one warp: eight lanes for the target, eight for the draft, and nine for the uniforms.
#[cuda_module]
pub mod weigh {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        ranks >= 1, ranks <= 4, sums.len() == 2 * by.len() * ranks, slots.len() <= grid.x,
    ))]
    pub fn weigh(
        sums: &[Share], by: &[f64], draft_by: &[f64], seeds: &[u64], positions: &[u64], depths: &[i32],
        first_drafts: &[u32], first_items: &[u32], mut slots: DisjointSlice<Weights>,
        mut log_weights: DisjointSlice<f64>, mut log_z_p: DisjointSlice<f64>, mut log_z_q: DisjointSlice<f64>,
        ranks: u32, kinds: &[u8], named: &[i32], shares: &[f64], tokens: &[i32],
    ) {
        static mut P_SUMS: SharedArray<f64, DEPTH> = SharedArray::UNINIT;
        static mut Q_SUMS: SharedArray<f64, DEPTH> = SharedArray::UNINIT;
        static mut P: SharedArray<f64, DEPTH> = SharedArray::UNINIT;
        static mut Q: SharedArray<f64, DEPTH> = SharedArray::UNINIT;
        static mut WEIGHTS: SharedArray<f64, 9> = SharedArray::UNINIT;
        static mut LOGS: SharedArray<f64, 9> = SharedArray::UNINIT;
        static mut UNIFORMS: SharedArray<f64, 9> = SharedArray::UNINIT;
        let _ = launch;
        let slot = thread::blockIdx_x() as usize;
        if slot >= slots.len() {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let depth = depths[slot];
        let depth = if depth < 0 { 0 } else if depth as usize > DEPTH { DEPTH } else { depth as usize };
        let drafts = by.len();
        let (stride, ranks) = (2 * drafts, ranks as usize);
        let first = first_drafts[slot] as usize;
        if lane < depth {
            let at = first + lane;
            let (log_z, log_p) = merge_ranks(sums, at, stride, ranks, by[at]);
            unsafe {
                P_SUMS[lane] = log_z;
                P[lane] = log_p;
            }
        } else if lane >= 8 && lane < 8 + depth {
            let at = first + lane - 8;
            let (mut log_z, mut log_q) = (0.0, f64::NEG_INFINITY);
            let kind = if kinds.len() > 0 { kinds[at] } else { 0 };
            if kind == POINT {
                if tokens[at] == named[at] && named[at] >= 0 {
                    log_q = 0.0;
                }
            } else {
                (log_z, log_q) = merge_ranks(sums, drafts + at, stride, ranks, draft_by[at]);
                if kind == MIXTURE {
                    let share = clamp(shares[at]);
                    let is_it = tokens[at] == named[at];
                    if share > 0.0 && named[at] >= 0 {
                        log_q = if share >= 1.0 {
                            if is_it { 0.0 } else { f64::NEG_INFINITY }
                        } else {
                            mixed(log_q, log_one_more(-share), if is_it { share.ln() } else { 0.0 }, is_it)
                        };
                    }
                }
            }
            unsafe {
                Q_SUMS[lane - 8] = log_z;
                Q[lane - 8] = log_q;
            }
        } else if lane >= 16 && lane <= 16 + depth {
            let bits = random_bits(seeds[slot], positions[slot], lane as u32 - 16, FOR_UNIFORM);
            unsafe { UNIFORMS[lane - 16] = uniform(bits) };
        }
        warp::sync_mask(u32::MAX);
        let out: *mut Weights = place!(slots, slot, 1);
        if lane == 0 {
            let mut log = 0.0f64;
            unsafe {
                WEIGHTS[0] = 1.0;
                LOGS[0] = 0.0;
            }
            let mut at = 0;
            while at < depth {
                let (log_p, log_q) = unsafe { (P[at], Q[at]) };
                let mut weight = 0.0f64;
                if !finite(log) || !finite(log_p) {
                    log = f64::NEG_INFINITY;
                } else {
                    log += if finite(log_q) { log_p - log_q } else { f64::INFINITY };
                    if log >= 0.0 {
                        log = 0.0;
                        weight = 1.0;
                    } else {
                        weight = clamp(log.exp());
                    }
                }
                unsafe {
                    WEIGHTS[at + 1] = weight;
                    LOGS[at + 1] = log;
                }
                at += 1;
            }
            let mut kept = 0;
            while kept < depth {
                let (log_p, log_q) = unsafe { (P[kept], Q[kept]) };
                if !finite(log_p) {
                    break;
                }
                let chance = if finite(log_q) && log_p - log_q < 0.0 { (log_p - log_q).exp() } else { 1.0 };
                if !(unsafe { UNIFORMS[kept] } <= chance) {
                    break;
                }
                kept += 1;
            }
            unsafe {
                (*out).depth = depth as i32;
                (*out).token_depth = kept as i32;
            }
        }
        warp::sync_mask(u32::MAX);
        if lane < depth {
            unsafe {
                (*out).log_z_p[lane] = P_SUMS[lane];
                (*out).log_z_q[lane] = Q_SUMS[lane];
                (*out).log_p[lane] = P[lane];
                (*out).log_q[lane] = Q[lane];
            }
        }
        if lane <= depth {
            unsafe {
                (*out).weight[lane] = WEIGHTS[lane];
                (*out).log_weight[lane] = LOGS[lane];
                (*out).uniform[lane] = UNIFORMS[lane];
            }
            let (weight, p, q) =
                if lane < depth { unsafe { (LOGS[lane], P_SUMS[lane], Q_SUMS[lane]) } } else { (0.0, 0.0, 0.0) };
            let to = first_items[slot] as usize + lane;
            put!(log_weights, to, weight);
            put!(log_z_p, to, p);
            put!(log_z_q, to, q);
        }
    }
}

/// `bv_merge4_choose_depth_and_token_kernel` (:890): for each slot, how many drafted tokens stay, and the token after
/// them. `stride` is how many candidates each rank has. `siblings` has the item of a slot's fork, or -1.
#[cuda_module]
pub mod choose {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        ranks >= 1, ranks <= 4, slots.len() == results.len(), first_items.len() == results.len(),
        results.len() <= grid.x,
    ))]
    pub fn choose(
        slots: &[Weights], candidates: &[Candidate], first_items: &[u32], mut results: DisjointSlice<Verdict>,
        stride: u32, ranks: u32, siblings: &[i32],
    ) {
        static mut MASS: SharedArray<f64, 9> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 9> = SharedArray::UNINIT;
        static mut SIBLING: SharedArray<i32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let slot = thread::blockIdx_x() as usize;
        if slot >= slots.len() {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let of = &slots[slot];
        let depth = if of.depth < 0 { 0 } else if of.depth as usize > DEPTH { DEPTH } else { of.depth as usize };
        let sibling = if siblings.len() > 0 { siblings[slot] } else { -1 };
        if lane <= depth {
            let at = first_items[slot] as usize + lane;
            let (mass, token) = merge_candidates(candidates, at, stride as usize, ranks as usize);
            unsafe {
                MASS[lane] = if lane < depth { mass } else { 0.0 };
                TOKENS[lane] = token;
            }
        } else if lane == depth + 1 {
            let mut token = -1;
            if sibling >= 0 && (sibling as u32) < stride {
                token = merge_candidates(candidates, sibling as usize, stride as usize, ranks as usize).1;
            }
            unsafe { SIBLING[0] = token };
        }
        warp::sync_mask(u32::MAX);
        let out: *mut Verdict = place!(results, slot, 1);
        if lane == 0 {
            let mut kept = depth;
            while kept > 0 {
                let chance = if kept == depth {
                    clamp(of.weight[depth])
                } else {
                    let mass = unsafe { MASS[kept] };
                    let mass = if finite(mass) && mass > 0.0 { mass } else { 0.0 };
                    let log = of.log_weight[kept];
                    let rest = if !finite(log) {
                        1.0
                    } else if log >= 0.0 {
                        0.0
                    } else if log > -40.0 {
                        clamp(-exp_less_one(log))
                    } else {
                        1.0
                    };
                    let all = mass + rest;
                    if mass > 0.0 && all > 0.0 {
                        let ratio = mass / all;
                        if ratio > 1.0 { 1.0 } else { ratio }
                    } else {
                        0.0
                    }
                };
                if of.uniform[kept] <= chance {
                    break;
                }
                kept -= 1;
            }
            unsafe {
                let token = TOKENS[kept];
                (*out).accepted = kept as i32;
                (*out).token = token;
                (*out).proposed = depth as i32;
                (*out).needs_fallback = (token < 0) as i32;
                (*out).sibling_token = SIBLING[0];
                (*out).pad = 0;
            }
        }
        if lane <= DEPTH {
            let (weight, log, mass) = if lane <= depth {
                (of.weight[lane], of.log_weight[lane], unsafe { MASS[lane] })
            } else {
                (0.0, f64::NEG_INFINITY, 0.0)
            };
            unsafe {
                (*out).weight[lane] = weight;
                (*out).log_weight[lane] = log;
                (*out).mass[lane] = mass;
            }
        }
    }
}

/// `rt_sharded_sparse_fork_r2_part_kernel` (:1121): the residual of one row, as `draw_part` has it, but apart for the
/// tokens that the fork's siblings were drawn from. The weight and the two sums are the first elements of their slices.
#[cuda_module]
pub mod fork_part {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        log_weight.len() >= 1, log_z_p.len() >= 1, log_z_q.len() >= 1, support.len() >= 1, parts.len() <= grid.x,
    ))]
    pub fn fork_part(
        logits: &[f32], draft: &[f32], row: u32, draft_row: i32, by: f64, draft_by: f64, log_weight: &[f64],
        log_z_p: &[f64], log_z_q: &[f64], support: &[Support], seed: u64, position: u64, kind: u8, token: i32,
        share: f64, mut parts: DisjointSlice<ForkShare>, width: u32, first: u32,
    ) {
        static mut INSIDE_TOKENS: SharedArray<i32, SUPPORT> = SharedArray::UNINIT;
        static mut INSIDE: SharedArray<f64, SUPPORT> = SharedArray::UNINIT;
        static mut COUNT: SharedArray<i32, 1> = SharedArray::UNINIT;
        static mut BOUND: SharedArray<BlockAtomicU64, 1> = SharedArray::UNINIT;
        static mut MASS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let count = parts.len();
        if part >= count {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let support = &support[0];
        if thread == 0 {
            unsafe {
                COUNT[0] = if is_valid(support) { support.count } else { 0 };
                BOUND[0].store(ordered(f64::NEG_INFINITY), Relaxed);
            }
        }
        if thread < SUPPORT {
            unsafe {
                INSIDE_TOKENS[thread] = support.tokens[thread];
                INSIDE[thread] = 0.0;
            }
        }
        thread::sync_threads();
        let inside = unsafe { COUNT[0] } as usize;
        let (log_weight, log_z, draft_log_z) = (log_weight[0], log_z_p[0], log_z_q[0]);
        let width = width as usize;
        let start = row as usize * width;
        let has_draft = draft.len() > 0 && draft_row >= 0;
        let draft_start = if has_draft { draft_row as usize * width } else { 0 };
        let chunk = width.div_ceil(count);
        let from = part * chunk;
        let end = if from + chunk < width { from + chunk } else { width };
        let point = kind == POINT;
        let mixes = kind == MIXTURE && token >= 0 && finite(share) && share > 0.0 && share < 1.0;
        let log_less = if mixes { log_one_more(-share) } else { 0.0 };
        let log_share = if mixes { share.ln() } else { f64::NEG_INFINITY };
        let valid = inside > 0
            && (point || (has_draft && finite(draft_by) && draft_by > 0.0 && finite(draft_log_z)))
            && is_some(log_weight)
            && finite(by)
            && by > 0.0
            && finite(log_z);

        let mut mass = 0.0f64;
        let (mut best, mut chosen) = (NONE, -1i32);
        let mut at = if valid { from + thread } else { end };
        while at < end {
            let index = at;
            at += 256;
            let logit = logits[start + index];
            let id = first as i32 + index as i32;
            let a = by.mul_add(logit as f64, log_weight) - log_z;
            if !finite_f32(logit) || !is_some(a) || (point && id == token) {
                continue;
            }
            let (left, log) = if point {
                (if a > VANISHES { a.exp() } else { 0.0 }, a)
            } else {
                let logit = draft[draft_start + index];
                let mut b = if finite_f32(logit) {
                    product_less(logit as f64, draft_by, draft_log_z)
                } else {
                    f64::NEG_INFINITY
                };
                if mixes {
                    b = mixed(b, log_less, log_share, id == token);
                }
                let left = if a > b { left_over(a, b) } else { 0.0 };
                if !(left > 0.0) {
                    continue;
                }
                (if a > VANISHES { a.exp() * left } else { 0.0 }, a + left.ln())
            };
            let mut found = 0;
            while found < inside && unsafe { INSIDE_TOKENS[found] } != id {
                found += 1;
            }
            if found < inside {
                unsafe { INSIDE[found] = left };
                continue;
            }
            mass += left;
            draw!(BOUND, best, chosen, log, log, true, seed, position, id, FOR_OUTSIDE);
        }

        let mass = warp_total(mass);
        best_of_warp!(best, chosen, 16 8 4 2 1);
        if thread % 32 == 0 {
            unsafe {
                MASS[thread / 32] = mass;
                SCORES[thread / 32] = best;
                TOKENS[thread / 32] = chosen;
            }
        }
        thread::sync_threads();
        if thread == 0 {
            let (score, token) = best_of_block!(SCORES, TOKENS);
            let out: *mut ForkShare = place!(parts, part, 1);
            let mut at = 0;
            while at < SUPPORT {
                unsafe { (*out).inside[at] = if at < inside { INSIDE[at] } else { 0.0 } };
                at += 1;
            }
            let outside = sum_of_8!(MASS, 0);
            unsafe {
                (*out).outside = outside;
                (*out).score = score;
                (*out).token = token;
                (*out).valid = valid as i32;
                (*out).pad = [0; 2];
            }
        }
    }
}

/// `SparseForkSupport::valid` (ds41_ot_fork_exact.hpp:793)
#[inline(always)]
fn is_valid(support: &Support) -> bool {
    support.depth >= 0
        && support.count >= 1
        && support.count as usize <= SUPPORT
        && support.siblings >= 1
        && support.siblings <= 2
        && support.sibling[0] >= 0
        && support.place[0] >= 0
        && support.place[0] < support.count
        && support.chances[0][support.place[0] as usize] > 0.0
}

/// `rt_sharded_sparse_fork_r2_final_kernel` (:1310): puts the parts together. The result is as long as twelve
/// candidates, and goes to the other ranks behind them.
#[cuda_module]
pub mod fork_parts {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        parts.len() >= 1, parts.len() <= 16, inside <= 32,
    ))]
    pub fn fork_parts(parts: &[ForkShare], mut out: DisjointSlice<ForkShare>, inside: u32) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let count = parts.len();
        let mut masses = [0.0f64; PARTS];
        let (mut score, mut token) = (NONE, -1i32);
        let mut valid = 1;
        let mut part = 0;
        while part < count {
            let one = &parts[part];
            masses[part] = one.outside;
            valid &= (one.valid != 0) as i32;
            if one.token >= 0 && beats(one.score, one.token, score, token) {
                score = one.score;
                token = one.token;
            }
            part += 1;
        }
        let out: *mut ForkShare = place!(out, 0, 1);
        let mut at = 0;
        while at < SUPPORT {
            let mut sum = 0.0f64;
            let mut part = 0;
            while part < count && at < inside as usize {
                sum += parts[part].inside[at];
                part += 1;
            }
            unsafe { (*out).inside[at] = sum };
            at += 1;
        }
        unsafe {
            (*out).outside = sum_by_pairs(&mut masses, count);
            (*out).score = score;
            (*out).token = token;
            (*out).valid = valid;
            (*out).pad = [0; 2];
        }
    }
}

/// A positive number that is finite, or zero.
#[inline(always)]
fn mass_or_zero(value: f64) -> f64 {
    if value > 0.0 && finite(value) { value } else { 0.0 }
}

/// `bv_merge4_sparse_ot_fork_decision_kernel` (:1403) with `resolve_sparse_ot_fork_r2_f64`
/// (ds41_ot_fork_exact.hpp:1123): where the first drafted token was turned down at the fork's place, tries its siblings
/// one after the other, and draws from what is left if they are turned down too. The verdict and the support are the
/// first elements of their slices. `first_sibling` and `second_sibling` are the items of the siblings' own rows, or -1,
/// and `share` is where each rank's `ForkShare` starts among its candidates.
#[cuda_module]
pub mod resolve_fork {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        results.len() >= 1, support.len() >= 1, ranks >= 1, ranks <= 4,
    ))]
    pub fn resolve_fork(
        results: &[Verdict], candidates: &[Candidate], support: &[Support], mut out: DisjointSlice<Decision>, seed: u64,
        position: u64, first_sibling: i32, second_sibling: i32, share: u32, stride: u32, ranks: u32,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 || thread::threadIdx_x() != 0 {
            return;
        }
        let (stride, ranks) = (stride as usize, ranks as usize);
        let token_of = |item: i32| {
            if item >= 0 && (item as u32) < share {
                merge_candidates(candidates, item as usize, stride, ranks).1
            } else {
                -1
            }
        };
        let after = [token_of(first_sibling), token_of(second_sibling)];
        let support = &support[0];
        let (accepted, token) = (results[0].accepted, results[0].token);
        let mut decision = Decision {
            accepted,
            sibling: -1,
            token,
            sibling_token: -1,
            needs_fallback: (token < 0) as i32,
            path: 0,
            chance: [0.0; 2],
            uniform: [0.0; 2],
            mass: [0.0; 3],
        };
        let share_of = |rank: usize| {
            let at = rank * stride + share as usize;
            assert!(at + FORK_SHARE <= candidates.len());
            unsafe { &*(candidates.as_ptr().add(at) as *const ForkShare) }
        };
        let mut valid = is_valid(support) && accepted == support.depth && after[0] >= 0;
        let mut rank = 0;
        while rank < ranks {
            valid &= share_of(rank).valid != 0;
            rank += 1;
        }
        if valid {
            resolve(&mut decision, support, &after, seed, position.wrapping_add(accepted as u64), ranks, share_of);
        }
        put!(out, 0, decision);
    }
}

/// The part of `resolve_fork` for when there is a fork at the place. `share_of` gives a rank's share.
#[inline(always)]
fn resolve<'a>(
    decision: &mut Decision, support: &Support, after: &[i32; 2], seed: u64, position: u64, ranks: usize,
    share_of: impl Fn(usize) -> &'a ForkShare,
) {
    let inside = support.count as usize;
    let mut left = [0.0f64; SUPPORT];
    let mut mass_inside = 0.0f64;
    let mut at = 0;
    while at < inside {
        let mut sum = 0.0f64;
        if ranks == 4 {
            sum = (share_of(0).inside[at] + share_of(1).inside[at]) + (share_of(2).inside[at] + share_of(3).inside[at]);
        } else {
            let mut rank = 0;
            while rank < ranks {
                sum += share_of(rank).inside[at];
                rank += 1;
            }
        }
        left[at] = mass_or_zero(sum);
        mass_inside += left[at];
        at += 1;
    }
    let mut outside = 0.0f64;
    if ranks == 4 {
        outside = (share_of(0).outside + share_of(1).outside) + (share_of(2).outside + share_of(3).outside);
    }
    let (mut score, mut token) = (f64::NEG_INFINITY, -1i32);
    let mut rank = 0;
    while rank < ranks {
        let one = share_of(rank);
        if ranks != 4 {
            outside += one.outside;
        }
        if one.token >= 0 && beats(one.score, one.token, score, token) {
            score = one.score;
            token = one.token;
        }
        rank += 1;
    }
    let mut outside = mass_or_zero(outside);
    let has_outside = token >= 0 && finite(score);
    let mut mass = mass_inside + outside;
    decision.mass[0] = mass;
    if !(mass > 0.0) || !finite(mass) {
        if has_outside {
            decision.token = token;
            decision.needs_fallback = 0;
            decision.path = 4;
        } else {
            decision.path = 5;
        }
        return;
    }
    let mut scale = 0.0f64;
    let second = support.place[1];
    let stages = if support.siblings >= 2 && second >= 0 && second < support.count && after[1] >= 0 { 2 } else { 1 };
    let mut stage = 0;
    while stage < stages {
        let at = support.place[stage];
        if at < 0 || at >= support.count || !(mass > 0.0) || !finite(mass) {
            break;
        }
        let chances = &support.chances[stage];
        let chance = chances[at as usize];
        let accept = if chance > 0.0 { clamp(left[at as usize] / mass / chance) } else { 0.0 };
        let drawn = uniform(random_bits(seed, position, stage as u32, FOR_SIBLING[stage]));
        decision.chance[stage] = accept;
        decision.uniform[stage] = drawn;
        if drawn <= accept {
            decision.sibling = stage as i32;
            decision.token = support.sibling[stage];
            decision.sibling_token = after[stage];
            decision.needs_fallback = 0;
            decision.path = stage as i32 + 1;
            return;
        }
        let by = 1.0 / mass;
        mass_inside = 0.0;
        let mut at = 0;
        while at < inside {
            let rest = product_less(left[at], by, chances[at]);
            left[at] = if rest > 0.0 { rest } else { 0.0 };
            mass_inside += left[at];
            at += 1;
        }
        outside = product(outside, by);
        scale -= mass.ln();
        mass = mass_inside + outside;
        decision.mass[stage + 1] = mass;
        stage += 1;
    }
    let (mut best, mut chosen, mut path) = (f64::NEG_INFINITY, -1i32, 5);
    if has_outside {
        (best, chosen, path) = (score + scale, token, 4);
    }
    let mut at = 0;
    while at < inside {
        if left[at] > 0.0 {
            let id = support.tokens[at];
            let score = left[at].ln() + gumbel(random_bits(seed, position, id as u32, FOR_OUTSIDE));
            if beats(score, id, best, chosen) {
                (best, chosen, path) = (score, id, 3);
            }
        }
        at += 1;
    }
    decision.path = path;
    if chosen >= 0 {
        decision.token = chosen;
        decision.needs_fallback = 0;
    }
}
