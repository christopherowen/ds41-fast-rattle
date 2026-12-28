//! What rank 0 says of a row for a request that lets only its likeliest tokens come. `draw_filtered` of
//! `include/ds41_sampler.hpp`, but for the choice itself. The engine makes that one: `pick` in `sieve/src/lib.rs`, and `Tells`
//! in `sieve/specs/Lib.antt` says what has to be so of the answer.

use crate::orders::{Best, Sample, Weighed, Weighing};
use std::cmp::Ordering;

/// How likely the best token is. All others are measured by it.
const WHOLE: f64 = (1_u64 << 45) as f64;
/// The bits of 1, and of the least `f32` that has all its digits.
const ONE: u32 = 1_065_353_216;
const LEAST: u32 = 8_388_608;

/// A token that may come. `RankedToken`.
#[derive(Clone, Copy)]
pub struct Token {
    logit: f32,
    id: u32,
    mass: u64,
}

/// First the one with the larger logit, and of equal ones the smaller. `ranks_ahead`.
fn in_order(one: &Token, other: &Token) -> Ordering {
    other.logit.total_cmp(&one.logit).then(one.id.cmp(&other.id))
}

/// The noise of a token at a position. `Philox4x32::gumbel_f64`.
fn noise(seed: u64, position: u32, token: u32) -> f64 {
    let mut key = [seed as u32, (seed >> 32) as u32];
    let mut of = [token, position, 0, 0x4453_3431];
    for _ in 0..10 {
        let (one, other) = (0xD251_1F53_u64 * u64::from(of[0]), 0xCD9E_8D57_u64 * u64::from(of[2]));
        of = [(other >> 32) as u32 ^ of[1] ^ key[0], other as u32, (one >> 32) as u32 ^ of[3] ^ key[1], one as u32];
        key = [key[0].wrapping_add(0x9E37_79B9), key[1].wrapping_add(0xBB67_AE85)];
    }
    let bits = u64::from(of[0]) << 20 ^ u64::from(of[1] & 0xF_FFFF);
    // Both are exact, and the result is neither 0 nor 1.
    let even = (bits as f64 + 0.5) * f64::EPSILON;
    -(-even.ln()).ln()
}

/// So much of `total` may stand ahead of a token that `top_p` keeps. `TokenFilter::border`.
fn border(top_p: u32, total: u64) -> u64 {
    if top_p >= ONE {
        return u64::MAX;
    }
    let (digits, parts) = if top_p < LEAST { (top_p, 149) } else { (LEAST + top_p % LEAST, 150 - top_p / LEAST) };
    if parts > 100 {
        return u64::from(digits != 0 && total != 0);
    }
    (u128::from(digits) * u128::from(total)).div_ceil(1 << parts) as u64
}

/// How much stands ahead of a token.
fn ahead(left: &[Token], of: &Token) -> u64 {
    left.iter().filter(|token| in_order(token, of).is_lt()).map(|token| token.mass).sum()
}

/// The token with the best score of those that are kept, and how much stands ahead of it. `TokenRace::winner`.
fn best(kept: &[Token], sample: &Sample, position: u32) -> Option<(f64, Token)> {
    let by = 1.0 / f64::from(f32::from_bits(sample.temperature));
    let scored = kept.iter().map(|token| {
        (f64::from(token.logit).mul_add(by, noise(sample.seed, position, token.id)), *token)
    });
    scored.reduce(|one, other| {
        if other.0 > one.0 || (other.0 == one.0 && other.1.id < one.1.id) { other } else { one }
    })
}

/// `logits` are those of all tokens in turn. `allowed` has a bit for each token that a grammar lets through. `left` is room
/// that is used again and again.
pub fn weigh<'a>(
    logits: impl IntoIterator<Item = &'a f32>, allowed: Option<&[u32]>, of: &Weighing, left: &mut Vec<Token>,
) -> Weighed {
    left.clear();
    for (id, &logit) in logits.into_iter().enumerate() {
        // That of a token which may not come counts too.
        if !logit.is_finite() {
            return Weighed { faulty: true, ..Weighed::default() };
        }
        if allowed.is_none_or(|allowed| allowed[id / 32] >> (id % 32) & 1 != 0) {
            // There is one 0 only, so that `total_cmp` compares as `<` does.
            left.push(Token { logit: logit + 0.0, id: id as u32, mass: 0 });
        }
    }
    let count = of.top_k as usize;
    if 0 < count && count < left.len() {
        left.select_nth_unstable_by(count, in_order);
        left.truncate(count);
    }
    let Some(first) = left.iter().copied().min_by(in_order) else { return Weighed::default() };
    let by = 1.0 / f64::from(f32::from_bits(of.again.sample.temperature));
    let least = match f32::from_bits(of.min_p) {
        some if some > 0.0 => f64::from(some).ln().min(0.0),
        _ => f64::NEG_INFINITY,
    };
    let mut total = 0;
    left.retain_mut(|token| {
        let chance = (f64::from(token.logit) - f64::from(first.logit)) * by;
        if chance < least {
            return false;
        }
        token.mass = (chance.exp() * WHOLE + 0.5) as u64;
        total += token.mass;
        true
    });
    let border = border(of.top_p, total);
    let own = of.own.and_then(|own| left.iter().find(|token| token.id == own)).map(|own| ahead(left, own));
    if own.is_some_and(|ahead| ahead < border) {
        return Weighed { faulty: false, total, own, best: None };
    }
    // Before a token stands less than the border, or it isn't kept.
    let mut next = u64::MAX;
    if of.top_p < ONE {
        // From a token of less than this on to the end stand so many of them at most that the border stands ahead of it. So it is
        // out, and only the few others are put in order. It isn't `<=`, since the last digit of `exp` need not follow the order.
        let small = (total - border) / left.len() as u64;
        left.retain(|token| token.mass >= small);
        left.sort_unstable_by(in_order);
        next = 0;
        let kept = left.iter().take_while(|token| {
            let stays = next < border;
            next += if stays { token.mass } else { 0 };
            stays
        });
        let kept = kept.count();
        left.truncate(kept);
    }
    let best = best(left, &of.again.sample, of.again.position);
    let best = best.map(|(_, token)| Best { token: token.id, ahead: ahead(left, &token), next });
    Weighed { faulty: false, total, own, best }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::Again;

    /// The next of some numbers that look random.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    /// What `sieve/specs/Lib.antt` says, word for word.
    fn by_definition(logits: &[f32], allowed: Option<&[u32]>, of: &Weighing) -> (Vec<usize>, Vec<u64>, u64, Option<usize>) {
        let (sample, count) = (of.again.sample, logits.len());
        let by = 1.0 / f64::from(f32::from_bits(sample.temperature));
        let may = |id: usize| allowed.is_none_or(|allowed| allowed[id / 32] >> (id % 32) & 1 == 1);
        let ahead = |one: usize, other: usize| {
            logits[one] > logits[other] || (logits[one] == logits[other] && one < other)
        };
        let first = (0..count).filter(|&id| may(id)).reduce(|one, other| if ahead(other, one) { other } else { one });
        let chance = |id: usize| (f64::from(logits[id]) - f64::from(logits[first.unwrap()])) * by;
        let mass = |id: usize| (chance(id).exp() * 35184372088832.0 + 0.5) as u64;
        let near = |id: usize| of.min_p == 0 || chance(id) >= f64::from(f32::from_bits(of.min_p)).ln().min(0.0);
        let place = |id: usize| (0..count).filter(|&other| may(other) && ahead(other, id)).count();
        let left: Vec<usize> = (0..count)
            .filter(|&id| may(id) && (of.top_k == 0 || place(id) < of.top_k as usize) && near(id))
            .collect();
        let before: Vec<u64> =
            left.iter().map(|&id| left.iter().filter(|&&other| ahead(other, id)).map(|&id| mass(id)).sum()).collect();
        let total = left.iter().map(|&id| mass(id)).sum();
        let score = |id: usize| f64::from(logits[id]).mul_add(by, noise(sample.seed, of.again.position, id as u32));
        let kept = left.iter().zip(&before).filter(|&(_, &before)| before < border(of.top_p, total)).map(|(&id, _)| id);
        let won = kept.reduce(|one, other| if score(other) > score(one) { other } else { one });
        (left, before, total, won)
    }

    #[test]
    fn a_row_gives_what_the_definition_names() {
        let (mut state, mut room) = (5, Vec::new());
        let (mut kept, mut others, mut none) = (0, 0, 0);
        for round in 0..20_000 {
            let mut below = |most: u64| next(&mut state) % most;
            let count = 1 + below(40) as usize;
            // Many are equal, and some rows have both zeros.
            let mut logits: Vec<f32> = (0..count).map(|_| (below(24) as f32 - 12.0) / 4.0).collect();
            logits.iter_mut().filter(|it| **it == 0.0).for_each(|it| if below(2) == 0 { *it = -0.0 });
            let mask = [below(1 << 31) as u32 | (below(2) as u32) << 31, below(1 << 31) as u32];
            let allowed = [None, Some(&mask[..]), Some(&[0; 2][..])][[0, 1, 0, 1, 1, 2][below(6) as usize]];
            let shares = [1.0_f32, 0.9, 0.5, 0.1, 1e-3, 1e-30, f32::from_bits(1), 0.999_999_94];
            let sample = Sample { seed: below(1 << 31) << 20, temperature: [0.6_f32, 1.0, 1e-3, 30.0][below(4) as usize].to_bits() };
            let of = Weighing {
                again: Again { row: None, slot: 0, position: below(1 << 20) as u32, sample },
                own: Some(below(count as u64) as u32).filter(|&own| {
                    allowed.is_none_or(|allowed| allowed[own as usize / 32] >> (own % 32) & 1 == 1)
                }),
                top_p: shares[below(8) as usize].to_bits(),
                top_k: [0, 0, 1, 2, 5, 39, 100][below(7) as usize],
                min_p: [0.0_f32, 0.0, 0.05, 0.5, 1.0][below(5) as usize].to_bits(),
            };
            let (left, before, total, won) = by_definition(&logits, allowed, &of);
            let said = weigh(&logits, allowed, &of, &mut room);
            let own = of.own.and_then(|own| left.iter().position(|&id| id == own as usize)).map(|at| before[at]);
            assert_eq!((said.faulty, said.total, said.own), (false, total, own), "{round}: {of:?}");
            let most = border(of.top_p, total);
            if own.is_some_and(|ahead| ahead < most) {
                kept += 1;
                continue;
            }
            let Some(best) = said.best else {
                assert!(left.is_empty());
                none += 1;
                continue;
            };
            others += 1;
            assert_eq!(Some(best.token as usize), won, "{round}: {of:?}");
            let at = left.iter().position(|&id| id == best.token as usize).unwrap();
            // All that `next` says no more about are out.
            assert!(best.ahead == before[at] && best.ahead < most && most <= best.next, "{round}: {of:?}");
            assert!(before.iter().all(|&before| before < most || best.next <= before), "{round}: {of:?}");
        }
        assert!(kept > 1000 && others > 1000 && none > 1000, "{kept}, {others} and {none}");
    }

    #[test]
    fn a_number_that_is_none_makes_the_row_faulty() {
        let again = Again { row: Some(3), slot: 1, position: 7, sample: Sample { seed: 1, temperature: ONE } };
        let of = Weighing { again, own: Some(0), top_p: 0.5_f32.to_bits(), top_k: 2, min_p: 0 };
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // The grammar refuses this one, which changes nothing.
            let said = weigh(&[1.0, 0.0, bad], Some(&[3]), &of, &mut Vec::new());
            assert_eq!(said, Weighed { faulty: true, ..Weighed::default() });
        }
    }

    #[test]
    fn the_noise_is_that_of_the_original() {
        // From `Philox4x32::uniform_open_f64`: it is never 0 or 1, so the noise is finite.
        for (seed, position, token) in [(0, 0, 0), (42, 7, 129_279), (u64::MAX, u32::MAX, 1)] {
            assert!(noise(seed, position, token).is_finite());
        }
        assert_eq!(border(ONE, 5), u64::MAX);
        assert_eq!((border(0.5_f32.to_bits(), 5), border(0.5_f32.to_bits(), 4), border(1, 1 << 60)), (3, 2, 1));
    }
}
