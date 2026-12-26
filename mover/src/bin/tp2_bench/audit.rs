//! Score raw C1 proposals against the final greedy transcript, outside timing.
//! Each row describes a decision at an actual step boundary. A different cutoff
//! would change later boundaries, so these observations cannot predict a new TPS.

use super::{DraftCut, Drafts};
use mover_exec::tree::StreamPriceCurve;

pub(super) struct Step {
    pub start: usize,
    pub drafts: Drafts,
    pub cut: DraftCut,
    pub kept: usize,
    pub checked: usize,
    pub accepted: usize,
    pub hot: u32,
    pub cold: u32,
    pub proxy_us: u64,
    pub draft_us: u64,
    pub step_us: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Score {
    raw: usize,
    matched: usize,
    alternate: usize,
    continuation: usize,
}

fn score(drafts: &Drafts, actual: &[u32]) -> Option<Score> {
    let raw = drafts.tokens.iter().take_while(|id| id.is_some()).count();
    // The controller reserves one target row for the correction or bonus.
    if actual.len() <= raw {
        return None;
    }
    let matched = drafts.tokens[..raw]
        .iter()
        .zip(actual)
        .take_while(|(id, token)| **id == Some(**token))
        .count();
    let alternate = if matched < raw {
        (0..2)
            .find(|rank| drafts.other.get(2 * matched + rank).and_then(|g| g.token) == Some(actual[matched]))
            .map_or(0, |rank| rank + 2)
    } else {
        0
    };
    // Twin continuations exist only behind the second candidate of the first
    // token. Reserve the same bonus row for every hypothetical extension.
    let continuation = if matched == 0 && alternate == 2 {
        drafts
            .after
            .iter()
            .take(2)
            .zip(&actual[1..actual.len() - 1])
            .take_while(|(g, token)| g.token == Some(**token))
            .count()
    } else {
        0
    };
    Some(Score {
        raw,
        matched,
        alternate,
        continuation,
    })
}

fn q16(bits: Option<u32>) -> i32 {
    match bits.map(f32::from_bits) {
        Some(q) if (0.0..=1.0).contains(&q) => (q * 65536.0).round() as i32,
        _ => -1,
    }
}

fn cut_fields(cut: &DraftCut) -> String {
    match cut {
        DraftCut::Disabled => "curve=disabled".into(),
        DraftCut::DeadRows => "curve=dead_rows".into(),
        DraftCut::InvalidConfidence => "curve=invalid_confidence".into(),
        DraftCut::Priced {
            world,
            curve,
            renewal_tps_x1000,
            p_cold_q16,
            calibrated_q16,
        } => {
            let curve = match curve {
                StreamPriceCurve::Legacy => "legacy",
                StreamPriceCurve::Tp2V019 => "tp2_v019",
            };
            let qs = calibrated_q16.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
            format!(
                "curve={curve} world={} renewal_tps_x1000={renewal_tps_x1000} p_cold_q16={p_cold_q16} calibrated_q16={qs}",
                *world as u8,
            )
        }
    }
}

impl Step {
    pub fn report(&self, name: &str, generated: &[u32]) {
        let Some(s) = generated.get(self.start..).and_then(|ids| score(&self.drafts, ids)) else {
            eprintln!("TP2_C1_AUDIT name={name} start={} invalid=short_transcript", self.start);
            return;
        };
        if self.kept > s.raw
            || self.kept > self.checked
            || self.accepted > self.checked
            || self.kept.min(self.accepted) != self.kept.min(s.matched)
        {
            eprintln!("TP2_C1_AUDIT name={name} start={} invalid=accepted_prefix", self.start);
            return;
        }
        let qs = |get: &dyn Fn(usize) -> Option<u32>| {
            (0..s.raw)
                .map(|i| q16(get(i)).to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let sure = qs(&|i| self.drafts.sure.get(i).copied());
        let seen = qs(&|i| self.drafts.seen.get(i).copied());
        let second = qs(&|i| {
            self.drafts
                .other
                .get(2 * i)
                .filter(|g| g.token.is_some())
                .map(|g| g.chance)
        });
        let cut = cut_fields(&self.cut);
        eprintln!(
            "TP2_C1_AUDIT name={name} start={} raw={} kept={} checked={} accepted={} matched={} alternate={} continuation={} hot={} cold={} proxy_us={} draft_us={} step_us={} sure={sure} seen={seen} second={second} {cut}",
            self.start,
            s.raw,
            self.kept,
            self.checked,
            self.accepted,
            s.matched,
            s.alternate,
            s.continuation,
            self.hot,
            self.cold,
            self.proxy_us,
            self.draft_us,
            self.step_us,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mover::orders::Guess;

    fn guess(token: u32) -> Guess {
        Guess {
            token: Some(token),
            chance: 0.25f32.to_bits(),
        }
    }

    #[test]
    fn price_fields_distinguish_disabled_and_invalid_from_priced_zero() {
        let cut = DraftCut::Priced {
            world: mover_exec::WorldSize::Two,
            curve: StreamPriceCurve::Tp2V019,
            renewal_tps_x1000: 42000,
            p_cold_q16: 6554,
            calibrated_q16: vec![10000; 3],
        };
        assert_eq!(
            cut_fields(&cut),
            "curve=tp2_v019 world=2 renewal_tps_x1000=42000 p_cold_q16=6554 calibrated_q16=10000,10000,10000"
        );
        assert_eq!(cut_fields(&DraftCut::Disabled), "curve=disabled");
        assert_eq!(cut_fields(&DraftCut::DeadRows), "curve=dead_rows");
        assert_eq!(cut_fields(&DraftCut::InvalidConfidence), "curve=invalid_confidence");
    }

    #[test]
    fn prefix_stops_at_the_first_rejection_even_if_later_tokens_match() {
        let d = Drafts {
            tokens: vec![Some(1), Some(2), Some(3), None],
            other: vec![guess(4), guess(5), guess(6), guess(7)],
            after: vec![guess(2), guess(3)],
            ..Default::default()
        };
        assert_eq!(
            score(&d, &[1, 7, 3, 9]),
            Some(Score {
                raw: 3,
                matched: 1,
                alternate: 3,
                continuation: 0
            })
        );
        assert_eq!(
            score(&d, &[1, 2, 3, 9]),
            Some(Score {
                raw: 3,
                matched: 3,
                alternate: 0,
                continuation: 0
            })
        );
        assert_eq!(
            score(&d, &[4, 2, 3, 9]),
            Some(Score {
                raw: 3,
                matched: 0,
                alternate: 2,
                continuation: 2
            })
        );
        assert_eq!(score(&d, &[1, 2, 3]), None);
    }

    #[test]
    fn twin_credit_excludes_the_bonus_and_confidence_uses_explicit_sentinels() {
        let d = Drafts {
            tokens: vec![Some(1)],
            other: vec![guess(4)],
            after: vec![guess(2), guess(3)],
            ..Default::default()
        };
        assert_eq!(score(&d, &[4, 2, 3]).unwrap().continuation, 1);
        assert_eq!(score(&d, &[4, 2]).unwrap().continuation, 0);
        assert_eq!(q16(None), -1);
        for x in [-1.0f32, f32::INFINITY, f32::NAN, 1.2] {
            assert_eq!(q16(Some(x.to_bits())), -1);
        }
        assert_eq!(q16(Some(0.25f32.to_bits())), 16384);
        assert_eq!(q16(Some(1.0f32.to_bits())), 65536);
    }
}
