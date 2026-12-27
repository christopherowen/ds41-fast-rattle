//! The kernels at the end of a pass: the checks of the head's logits, and the choice between the ranks.
//!
//! The paths and lines are those of ds41-fast's src/runtime, at d29e908 (v0.15.0).

use crate::Check;
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicI32, SystemAtomicU32};
use cuda_device::{SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, thread, verify, warp};
use std::error::Error;
use std::sync::Arc;

/// The 52 random bits of a token, by ten rounds of Philox4x32: `dev_philox_gumbel_f64_update_warp_pruned`
/// (04_prefill_wire_philox.cuh:298). A macro, because the verifier models no call.
macro_rules! random_bits {
    ($seed:expr, $position:expr, $token:expr) => {{
        let (mut k0, mut k1) = ($seed as u32, ($seed >> 32) as u32);
        let (mut c0, mut c1, mut c2, mut c3) = ($token, $position as u32, ($position >> 32) as u32, 0x4453_3431u32);
        let mut round = 0u32;
        while round < 10 {
            let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
            (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
            k0 = k0.wrapping_add(0x9E37_79B9);
            k1 = k1.wrapping_add(0xBB67_AE85);
            round += 1;
        }
        let _ = (c2, c3);
        ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1)
    }};
}

/// About -ln(-ln(of / 2^24)). `lg2.approx` is off by 2^-22 at most between 0.5 and 2, and by that much relatively
/// elsewhere, which is far below the 0.05 that the bounds allow for.
macro_rules! noise {
    ($of:expr) => {{
        const LN_2: f32 = std::f32::consts::LN_2;
        -LN_2 * float::lg2_approx_f32(-LN_2 * float::lg2_approx_f32(($of) as f32 * (1.0 / 16_777_216.0)))
    }};
}

/// The least finite f32, by `ordered`.
const LOWEST: i32 = 0x8080_0000u32 as i32;

/// An f32 as an integer in the same order, and back.
macro_rules! ordered {
    ($bits:expr) => {{
        let bits = $bits;
        if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }
    }};
}

/// Takes another rank's score and token, if they are better.
macro_rules! or_better {
    ($score:ident, $token:ident, $other:expr) => {
        let other = $other;
        let (score, token) = (f64::from_bits(other as u64), (other >> 64) as i32);
        if score > $score || (score == $score && token < $token) {
            $score = score;
            $token = token;
        }
    };
}

/// Takes the score and the token of the lane `$off` further, if they are better.
macro_rules! better {
    ($best:ident, $chosen:ident, $off:literal) => {
        let (score, token) = (warp::shuffle_down_f64($best, $off), warp::shuffle_down($chosen, $off));
        if score > $best || (score == $best && token < $chosen) {
            $best = score;
            $chosen = token;
        }
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_logits_nonfinite_kernel` (16_lm_head.cuh:180): 1 for a row that has a NaN or an infinity, else 0. With
    /// `keep` it is `rt_logits_fault_or_kernel` (:198), which leaves the row of a sound one as it is. The C++ votes
    /// in the block. Here each warp does, and then the first thread joins the eight results.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == faults.len() * width, faults.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(logits, faults, SEEN), no_data_race(SEEN), disjoint_writes(faults), uniform_barriers)]
    pub fn find_bad_logits(logits: &[f32], faults: &mut [u32], width: u32, keep: u32) {
        static mut SEEN: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= faults.len() {
            return;
        }
        let mut bad = 0u32;
        let mut at = lane;
        while at < width as usize {
            bad |= (logits[row * width as usize + at].to_bits() & 0x7F80_0000 == 0x7F80_0000) as u32;
            at += 256;
        }
        let bad = warp::redux_sync_or(u32::MAX, bad);
        if lane % 32 == 0 {
            SEEN[lane / 32] = bad;
        }
        thread::sync_threads();
        if lane == 0 {
            let bad = SEEN[0] | SEEN[1] | SEEN[2] | SEEN[3] | SEEN[4] | SEEN[5] | SEEN[6] | SEEN[7];
            if bad != 0 || keep == 0 {
                faults[row] = bad;
            }
        }
    }

    /// `rt_logits_fault_or_slot_kernel` (16_lm_head.cuh:217): 1 for each depth of `depths` whose row has a NaN or an
    /// infinity. The rows of the logits start at `source`, and those of the result at `target`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract: a block looks at the depth of its bit in `depths`, and only the launch says how many.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    #[verify(no_oob_idx(logits, faults, SEEN), no_data_race(SEEN), disjoint_writes(faults), uniform_barriers)]
    pub fn mark_bad_drafts(logits: &[f32], faults: &mut [u32], width: u32, source: u32, target: u32, depths: u32) {
        static mut SEEN: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let depth = thread::blockIdx_x();
        let lane = thread::threadIdx_x() as usize;
        if depth >= 32 || depths >> depth & 1 == 0 {
            return;
        }
        let start = (source as usize + depth as usize) * width as usize;
        let row = target as usize + depth as usize;
        let mut bad = 0u32;
        let mut at = lane;
        while at < width as usize {
            if start + at < logits.len() {
                bad |= (logits[start + at].to_bits() & 0x7F80_0000 == 0x7F80_0000) as u32;
            }
            at += 256;
        }
        let bad = warp::redux_sync_or(u32::MAX, bad);
        if lane % 32 == 0 {
            SEEN[lane / 32] = bad;
        }
        thread::sync_threads();
        if lane == 0 && row < faults.len() {
            let bad = SEEN[0] | SEEN[1] | SEEN[2] | SEEN[3] | SEEN[4] | SEEN[5] | SEEN[6] | SEEN[7];
            if bad != 0 {
                faults[row] = 1;
            }
        }
    }

    /// `rt_lm_head_reduce4_argmax_kernel` (16_lm_head.cuh:239): the best of the ranks' candidates for each row,
    /// each a score in the low half and a token above it. The top word of the result is zero.
    ///
    /// Generalized over `ranks = gathered.len() / out.len()` (`W in 1..=4`) in canonical rank order `0..ranks`
    /// so every rank produces identical bits (including NaN/Inf). Bit-identical to TP4 when `ranks == 4`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        out.len() <= gathered.len(), out.len() <= 32 * grid.x,
    ))]
    #[verify(no_oob_idx(gathered, out), disjoint_writes(out))]
    pub fn best_of_ranks(gathered: &[u128], out: &mut [u128]) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize * 32 + thread::threadIdx_x() as usize;
        let rows = out.len();
        if row >= rows {
            return;
        }
        let of = gathered[row];
        let (mut score, mut token) = (f64::from_bits(of as u64), (of >> 64) as i32);
        let mut at = rows + row;
        while at < gathered.len() {
            or_better!(score, token, gathered[at]);
            at += rows;
        }
        out[row] = score.to_bits() as u128 | (token as u32 as u128) << 64;
    }

    /// `rt_lm_head_local_argmax_kernel` (16_lm_head.cuh:8), both with and without the grammar's mask: each row's best
    /// token on this rank, by its logit or, with a temperature, by its logit with Gumbel noise. An empty slice
    /// stands for a null pointer. A row of `hidden`, the head's input, that has only zeros is a fault, as is one with a
    /// logit that is no number.
    ///
    /// Few tokens need the noise in f64. Fast logarithms bound each token's score, and one whose upper bound is below
    /// the greatest lower bound so far can't win. The lanes share that bound through an atomic, so which tokens are
    /// skipped depends on their timing, but the best token doesn't: each bound that a lane may read holds for the row.
    /// The C++ reads it without an atomic. For a row with a fault, whose score says so, the C++ and this kernel may
    /// give different tokens, since each lane gives the best of those that it did not skip.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == ids.len() * width, hidden.len() == 5120 * ids.len(), scores.len() == ids.len(),
        ids.len() <= grid.x,
    ))]
    #[verify(
        no_oob_idx(logits, hidden, seeds, positions, temperatures, limited, allowed, scores, ids, reported),
        no_oob_idx(BOUND, HEAT, SEEN, BEST, TOKENS), no_data_race(BOUND, HEAT, SEEN, BEST, TOKENS),
        disjoint_writes(scores, ids), uniform_barriers,
    )]
    pub fn choose_tokens(
        logits: &[f32], hidden: &[u16], seeds: &[u64], positions: &[u64], temperatures: &[f32], limited: &[u8],
        allowed: &[u32], scores: &mut [f64], ids: &mut [u32], reported: &[SystemAtomicU32], width: u32, first: u32,
        words: u32,
    ) {
        static mut BOUND: SharedArray<BlockAtomicI32, 1> = SharedArray::UNINIT;
        static mut HEAT: SharedArray<f32, 1> = SharedArray::UNINIT;
        static mut SEEN: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut BEST: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= ids.len() {
            return;
        }
        // Lean takes a value for the same in all lanes only if they load it from shared memory, and the vote below
        // needs that of the temperature.
        if lane == 0 {
            BOUND[0].store(LOWEST, Relaxed);
            HEAT[0] = if row < temperatures.len() { temperatures[row] } else { 0.0 };
        }
        let mut seen = 0u32;
        let mut step = 0usize;
        while step < 20 {
            seen |= hidden[row * 5120 + step * 256 + lane] as u32 & 0x7FFF;
            step += 1;
        }
        let seen = warp::redux_sync_or(u32::MAX, seen);
        if lane % 32 == 0 {
            SEEN[lane / 32] = seen;
        }
        thread::sync_threads();
        let seen = SEEN[0] | SEEN[1] | SEEN[2] | SEEN[3] | SEEN[4] | SEEN[5] | SEEN[6] | SEEN[7];
        let temperature = HEAT[0];
        let sampled = temperature > 0.0 && temperature < f32::INFINITY;
        let by = if sampled { 1.0 / temperature as f64 } else { 1.0 };
        let seed = if row < seeds.len() { seeds[row] } else { 0 };
        let position = if row < positions.len() { positions[row] } else { 0 };
        let masked = words > 0 && row < limited.len() && limited[row] != 0;

        let (mut best, mut chosen, mut bad) = (-1e300f64, first, seen == 0);
        let mut start = 0usize;
        while start < width as usize {
            let at = start + lane;
            let inside = at < width as usize;
            let logit = if inside { logits[row * width as usize + at] } else { 0.0 };
            let finite = logit.to_bits() & 0x7F80_0000 != 0x7F80_0000;
            bad |= !finite;
            let token = first.wrapping_add(at as u32);
            let mut open = inside;
            if masked {
                let word = row * words as usize + (token >> 5) as usize;
                open = inside && token >> 5 < words && word < allowed.len() && allowed[word] >> (token & 31) & 1 != 0;
            }
            let value = if finite { logit as f64 } else { -1e300 };
            if sampled {
                let bits = random_bits!(seed, position, token);
                let high = (bits >> 28) as u32;
                let (mut low, mut most) = (LOWEST, f32::INFINITY);
                if open && finite && high < 0xFF_0000 {
                    // In the original, ptxas fuses this with neither of the two sums it goes into.
                    let term = float::mul_rn_f32(logit, by as f32);
                    let above = noise!(high + 1) + 0.05;
                    most = term + above + 1e-4 * (term.abs() + above.abs()) + 0.05;
                    if high > 0 {
                        let below = noise!(high) - 0.05;
                        let least = term + below - 1e-4 * (term.abs() + below.abs()) - 0.05;
                        low = ordered!(least.to_bits() as i32);
                    }
                }
                let low = warp::redux_sync_max_i32(u32::MAX, low);
                let bound = BOUND[0].load(Relaxed);
                if lane % 32 == 0 && low > bound {
                    BOUND[0].fetch_max(low, Relaxed);
                }
                let bound = f32::from_bits(ordered!(if low > bound { low } else { bound }) as u32);
                if open && !(most < bound) {
                    let uniform = (bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0);
                    let score = value.mul_add(by, -(-uniform.ln()).ln());
                    if score > best || (score == best && token < chosen) {
                        best = score;
                        chosen = token;
                        let near = score as f32;
                        let least = near - near.abs() * 2.4e-7;
                        if least > bound {
                            BOUND[0].fetch_max(ordered!(least.to_bits() as i32), Relaxed);
                        }
                    }
                }
            } else if open && (value > best || (value == best && token < chosen)) {
                best = value;
                chosen = token;
            }
            start += 256;
        }
        if bad {
            best = f64::INFINITY;
        }
        better!(best, chosen, 16);
        better!(best, chosen, 8);
        better!(best, chosen, 4);
        better!(best, chosen, 2);
        better!(best, chosen, 1);
        if lane % 32 == 0 {
            BEST[lane / 32] = best;
            TOKENS[lane / 32] = chosen;
        }
        thread::sync_threads();
        if lane == 0 {
            let mut other = 1usize;
            while other < 8 {
                let (score, token) = (BEST[other], TOKENS[other]);
                if score > best || (score == best && token < chosen) {
                    best = score;
                    chosen = token;
                }
                other += 1;
            }
            scores[row] = best;
            ids[row] = chosen;
            // A rank whose tokens are all masked out has no score, which is no fault.
            if (best >= 1e300 || (best <= -1e299 && !masked)) && reported.len() > 0 {
                reported[0].store(row as u32 + 1, Relaxed);
            }
        }
    }
}

pub(crate) fn check(ctx: &Arc<CudaContext>, check: &mut Check) -> Result<(), Box<dyn Error>> {
    const WIDTH: usize = 1000;
    const ROWS: usize = 40;
    let stream = check.stream.clone();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;

    // Rows of finite values, and some with one that isn't, also in the part that no full block of lanes covers.
    let mut logits: Vec<f32> = check.words(ROWS * WIDTH).iter().map(|bits| f32::from_bits(bits & 0xBFFF_FFFF)).collect();
    for (row, at, value) in [(3, 0, f32::NAN), (4, 999, f32::INFINITY), (9, 500, f32::NEG_INFINITY), (33, 767, -f32::NAN)] {
        logits[row * WIDTH + at] = value;
    }
    logits[5 * WIDTH..6 * WIDTH].fill(f32::MAX);
    let bad: Vec<bool> = logits.chunks(WIDTH).map(|row| row.iter().any(|it| !it.is_finite())).collect();
    let on_logits = check.give("logits.in", &logits)?;
    let before: Vec<u32> = (0..ROWS as u32).map(|row| row % 7).collect();
    let on_before = check.give("logits.before", &before)?;
    drop(on_before);
    for (keep, name) in [(0, "logits.found"), (1, "logits.kept")] {
        let mut faults = DeviceBuffer::from_host(&stream, &before)?;
        let launch = module.prepare_find_bad_logits(LaunchConfig1D::new(ROWS as u32, 256, 0))?;
        module.find_bad_logits(&stream, &launch, &on_logits, &mut faults, WIDTH as u32, keep)?;
        let expected: Vec<u32> =
            bad.iter().zip(&before).map(|(&bad, &old)| if bad || keep == 0 { bad as u32 } else { old }).collect();
        check.same(name, &faults, &expected)?;
    }

    // Seven depths from row 2 on, without the fourth, into the rows from 11 on. Depths 1 and 2 are bad, and so is
    // depth 7, which is left out.
    let mut faults = DeviceBuffer::from_host(&stream, &before)?;
    let launch = module.prepare_mark_bad_drafts(LaunchConfig1D::new(8, 256, 0))?;
    module.mark_bad_drafts(&stream, &launch, &on_logits, &mut faults, WIDTH as u32, 2, 11, 0b0111_0111)?;
    let mut expected = before;
    for depth in [0, 1, 2, 4, 5, 6] {
        if bad[2 + depth] {
            expected[11 + depth] = 1;
        }
    }
    check.same("logits.drafts", &faults, &expected)?;

    // Scores from a few values, so that many are equal, and one NaN on the first rank.
    let mut gathered: Vec<u128> = check
        .words(4 * 50)
        .iter()
        .map(|bits| ((bits % 5) as f64 - 2.0).to_bits() as u128 | (bits >> 8 & 0xFFFF) as u128 * 0x1_0001 << 64)
        .collect();
    gathered[7] = f64::NAN.to_bits() as u128 | 9 << 64;
    let mut out = DeviceBuffer::<u128>::zeroed(&stream, 50)?;
    let launch = module.prepare_best_of_ranks(LaunchConfig1D::new(2, 32, 0))?;
    module.best_of_ranks(&stream, &launch, &check.give("ranks.in", &gathered)?, &mut out)?;
    let better = |one: u128, other: u128| {
        let key = |of: u128| (f64::from_bits(of as u64), std::cmp::Reverse((of >> 64) as i32));
        if key(other).partial_cmp(&key(one)) == Some(std::cmp::Ordering::Greater) { other } else { one }
    };
    let expected: Vec<u128> = (0..50)
        .map(|row| (1..4).fold(gathered[row], |best, rank| better(best, gathered[rank * 50 + row])) & (u128::MAX >> 32))
        .collect();
    check.same("ranks.out", &out, &expected)?;
    choose(check, &module)
}

/// Philox4x32 with ten rounds.
fn philox(mut key: [u32; 2], mut counter: [u32; 4]) -> [u32; 4] {
    for _ in 0..10 {
        let [p0, p1] = [0xD251_1F53u64 * counter[0] as u64, 0xCD9E_8D57u64 * counter[2] as u64];
        let high = |product: u64| (product >> 32) as u32;
        counter = [high(p1) ^ counter[1] ^ key[0], p1 as u32, high(p0) ^ counter[3] ^ key[1], p0 as u32];
        key = [key[0].wrapping_add(0x9E37_79B9), key[1].wrapping_add(0xBB67_AE85)];
    }
    counter
}

/// The sampler, on rows of each kind.
fn choose(check: &mut Check, module: &kernels::LoadedModule) -> Result<(), Box<dyn Error>> {
    const WIDTH: usize = 3000;
    const FIRST: usize = 3000;
    const WORDS: usize = 2 * WIDTH / 32 + 1;
    // The generator's published answers for a key and a counter of zeros, and of digits of pi.
    assert_eq!(philox([0; 2], [0; 4]), [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]);
    let digits = philox([0xA409_3822, 0x299F_31D0], [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344]);
    assert_eq!(digits, [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1]);

    let stream = check.stream.clone();
    // Rows 0 to 3 have no usable temperature, and the others do. Rows 3 and 7 are masked, and all of row 8 is.
    // Row 2 has a NaN, and the hidden state of row 5 only zeros of both signs.
    let temperatures = [0.0, f32::NAN, -1.0, f32::INFINITY, 1.0, 0.6, 1e-3, 1.5, 0.7, 30.0];
    let rows = temperatures.len();
    let mut logits: Vec<f32> = check.words(rows * WIDTH).iter().map(|it| (it % 4096) as f32 / 128.0 - 20.0).collect();
    logits[2 * WIDTH + 2999] = f32::NAN;
    let seeds = check.longs(rows);
    let positions: Vec<u64> = check.longs(rows).iter().enumerate().map(|(row, it)| it >> (row * 6)).collect();
    let limited: Vec<u8> = (0..rows).map(|row| [3, 7, 8].contains(&row) as u8).collect();
    let mut allowed = check.words(rows * WORDS);
    allowed[8 * WORDS..9 * WORDS].fill(0);
    let mut hidden = vec![0u16; rows * 5120];
    for row in 0..rows {
        hidden[row * 5120 + 517 * row] = 0x8000 | (row != 5) as u16;
    }

    let (mut scores, mut ids) = (DeviceBuffer::<f64>::zeroed(&stream, rows)?, DeviceBuffer::<u32>::zeroed(&stream, rows)?);
    let reported = DeviceBuffer::from_host(&stream, &[0u32])?.wrap_elem::<SystemAtomicU32>();
    module.choose_tokens(
        &stream,
        &module.prepare_choose_tokens(LaunchConfig1D::new(rows as u32, 256, 0))?,
        &check.give("choose.logits", &logits)?,
        &check.give("choose.hidden", &hidden)?,
        &check.give("choose.seeds", &seeds)?,
        &check.give("choose.positions", &positions)?,
        &check.give("choose.temperatures", &temperatures)?,
        &check.give("choose.limited", &limited)?,
        &check.give("choose.allowed", &allowed)?,
        &mut scores,
        &mut ids,
        &reported,
        WIDTH as u32,
        FIRST as u32,
        WORDS as u32,
    )?;

    let (mut best, mut tokens) = (Vec::new(), Vec::new());
    for (row, temperature) in temperatures.into_iter().enumerate() {
        let logits = &logits[row * WIDTH..][..WIDTH];
        let sampled = temperature.is_finite() && temperature > 0.0;
        let (mut score, mut token) = (-1e300, FIRST);
        for (at, &logit) in logits.iter().enumerate() {
            let id = FIRST + at;
            if limited[row] != 0 && allowed[row * WORDS + id / 32] >> (id % 32) & 1 == 0 {
                continue;
            }
            let mut value = logit as f64;
            if sampled {
                let key = [seeds[row] as u32, (seeds[row] >> 32) as u32];
                let counter = [id as u32, positions[row] as u32, (positions[row] >> 32) as u32, 0x4453_3431];
                let [high, low, ..] = philox(key, counter);
                let bits = (high as u64) << 20 & ((1 << 52) - 1) | (low & 0xF_FFFF) as u64;
                let uniform = (bits as f64 + 0.5) / (1u64 << 52) as f64;
                value = value.mul_add(1.0 / temperature as f64, -(-uniform.ln()).ln());
            }
            if value > score {
                (score, token) = (value, id);
            }
        }
        // The lane with the NaN says so with its own best token.
        if let Some(at) = logits.iter().position(|it| !it.is_finite()) {
            let of_lane = logits.iter().enumerate().skip(at % 256).step_by(256).filter(|(_, it)| it.is_finite());
            token = FIRST + of_lane.fold((0, f32::MIN), |best, (at, &it)| if it > best.1 { (at, it) } else { best }).0;
            score = f64::INFINITY;
        }
        if row == 5 {
            score = f64::INFINITY;
        }
        best.push(score);
        tokens.push(token as u32);
    }
    check.near("choose.scores", &scores, &best, 1e-13)?;
    check.same("choose.tokens", &ids, &tokens)?;
    let reported = reported.peel_elem::<u32>().to_host_vec(&stream)?;
    assert!([3, 6].contains(&reported[0]));
    Ok(())
}
