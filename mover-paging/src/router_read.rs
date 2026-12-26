//! Optional TP2 read hints from applying a future layer's gate to the current
//! FFN input. A hint can schedule a read, never change a routing or cache entry.

use crate::{EXPERTS, LAYERS};
use std::sync::atomic::{AtomicU32, Ordering};

pub const MAX_ROWS: usize = 16;
const PICKS: usize = 6;
pub const STRIDE: usize = 1 + MAX_ROWS * PICKS;
pub const WORDS: usize = STRIDE * LAYERS;
// Place weights from the host policy in ds41_nvme_router_pred.hpp v0.19.
// One hit across several rows suffices. Aggregate before picking cold ids.
const VALUE: [u16; PICKS] = [464, 332, 232, 164, 106, 74];
const LIMIT: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Off,
    Next,
    TwoAhead,
    Observe,
}

impl Mode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw {
            Some("observe") => Self::Observe,
            Some("1") => Self::Next,
            Some("2") => Self::TwoAhead,
            _ => Self::Off,
        }
    }

    /// Match the reference layer exclusions. TwoAhead spends the same
    /// bandwidth on a single more distant gate, never on two gates at once.
    pub fn target(self, layer: usize) -> Option<usize> {
        if self == Self::Off || layer >= LAYERS || matches!(layer, 0 | 1 | 15 | 16) {
            return None;
        }
        let distance = if self == Self::TwoAhead { 2 } else { 1 };
        let target = layer + distance;
        (target < LAYERS && !(distance == 2 && matches!(layer + 1, 15 | 16))).then_some(target)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guess {
    pub target: usize,
    count: usize,
    ids: [u16; LIMIT],
}

impl Guess {
    pub fn ids(&self) -> &[u16] {
        &self.ids[..self.count]
    }
}

/// A single producer has a private record per source layer, followed by
/// either an ordered hit or a blocking miss. CPU consumption precedes the
/// next pass. Clearing the count also prevents reuse on image-only passes.
fn take(record: &[AtomicU32], target: usize, resident: impl Fn(usize, u16) -> bool) -> Option<Guess> {
    let rows = record[0].swap(0, Ordering::Acquire) as usize;
    if !(1..=MAX_ROWS).contains(&rows) {
        return None;
    }
    let mut values = [0u16; EXPERTS];
    for row in record[1..1 + rows * PICKS].chunks_exact(PICKS) {
        for (id, weight) in row.iter().zip(VALUE) {
            let eid = id.load(Ordering::Relaxed) as usize;
            if let Some(value) = values.get_mut(eid) {
                *value += weight;
            }
        }
    }
    let mut out = Guess {
        target,
        ..Guess::default()
    };
    for (eid, &v) in values.iter().enumerate() {
        if v == 0 || resident(target, eid as u16) {
            continue;
        }
        // Scan low ids first, inserting after ties.
        let at = out.ids().partition_point(|&other| values[other as usize] >= v);
        if at < LIMIT {
            out.count = (out.count + 1).min(LIMIT);
            out.ids.copy_within(at..out.count - 1, at + 1);
            out.ids[at] = eid as u16;
        }
    }
    Some(out)
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Accuracy {
    pub published: u64,
    pub scored: u64,
    pub cold: u64,
    pub candidates: u64,
    pub correct: u64,
}

pub struct Observer<'a> {
    mode: Mode,
    records: &'a [AtomicU32],
    previous: Option<usize>,
    pending: [Option<Guess>; 2],
    pub accuracy: Accuracy,
}

impl<'a> Observer<'a> {
    pub fn new(mode: Mode, records: &'a [AtomicU32]) -> Self {
        assert_eq!(records.len(), WORDS);
        Self {
            mode,
            records,
            previous: None,
            pending: [None; 2],
            accuracy: Accuracy::default(),
        }
    }

    /// Score against actual misses, including those served from speculative
    /// storage. A skipped layer or replay cannot train on another pass.
    pub fn visit(&mut self, layer: usize, cold: &[u32], resident: impl Fn(usize, u16) -> bool) -> Guess {
        if self.previous.is_some_and(|p| p + 1 != layer) {
            self.pending.fill(None);
        }
        self.previous = Some(layer);
        if let Some(guess) = self.pending[layer % 2].take().filter(|g| g.target == layer) {
            self.accuracy.scored += 1;
            self.accuracy.cold += cold.len() as u64;
            self.accuracy.candidates += guess.count as u64;
            self.accuracy.correct += guess.ids().iter().filter(|&&id| cold.contains(&u32::from(id))).count() as u64;
        }
        let Some(target) = self.mode.target(layer) else {
            return Guess::default();
        };
        let record = &self.records[layer * STRIDE..(layer + 1) * STRIDE];
        let Some(guess) = take(record, target, resident) else {
            return Guess::default();
        };
        self.pending[target % 2] = Some(guess);
        self.accuracy.published += 1;
        if self.mode == Mode::Observe {
            Guess::default()
        } else {
            guess
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> Vec<AtomicU32> {
        (0..WORDS).map(|_| AtomicU32::new(0)).collect()
    }

    fn publish(words: &[AtomicU32], layer: usize, rows: &[[u32; PICKS]]) {
        let record = &words[layer * STRIDE..(layer + 1) * STRIDE];
        for (dst, id) in record[1..].iter().zip(rows.iter().flatten()) {
            dst.store(*id, Ordering::Relaxed);
        }
        record[0].store(rows.len() as u32, Ordering::Release);
    }

    #[test]
    fn filters_residents_and_invalid_ids_then_ranks_across_rows() {
        let words = words();
        let rows = [[42, 4, 5, 7, 8, 99], [11, 4, 5, 6, 383, 999]];
        for rows in [rows, [rows[1], rows[0]]] {
            publish(&words, 2, &rows);
            let mut hints = Observer::new(Mode::Next, &words);
            // 4 wins twice in second place. 5 ties both 42 and 11.
            let g = hints.visit(2, &[], |l, e| l == 3 && e == 42);
            assert_eq!(g.target, 3);
            assert_eq!(g.ids(), [4, 5, 11]);
            assert!(hints.visit(2, &[], |_, _| false).ids().is_empty());
        }
    }

    #[test]
    fn observe_counts_opportunities_without_issuing_any() {
        let words = words();
        publish(&words, 4, &[[1, 2, 3, 4, 5, 6]]);
        let mut hints = Observer::new(Mode::Observe, &words);
        assert!(hints.visit(4, &[], |_, _| false).ids().is_empty());
        hints.visit(5, &[1, 3, 5, 8], |_, _| false);
        assert_eq!(
            hints.accuracy,
            Accuracy {
                published: 1,
                scored: 1,
                cold: 4,
                candidates: 3,
                correct: 2
            }
        );
    }

    #[test]
    fn two_consecutive_forecasts_score_once_and_skips_invalidate() {
        let words = words();
        let mut hints = Observer::new(Mode::TwoAhead, &words);
        for l in [2, 3, 4, 5, 2] {
            publish(&words, l, &[[l as u32, u32::MAX, 384, 385, 386, 387]]);
            let guess = hints.visit(l, &[(l - 2) as u32], |_, _| false);
            assert_eq!(guess.target, l + 2);
            assert_eq!(guess.ids(), [l as u16]);
        }
        hints.visit(4, &[2], |_, _| false);
        assert_eq!(hints.accuracy.correct, 2);
        assert_eq!(hints.accuracy.scored, 2);
        assert_eq!(hints.accuracy.published, 5);
    }

    #[test]
    fn boundaries_and_malformed_counts_do_not_create_candidates() {
        let words = words();
        let mut hints = Observer::new(Mode::Next, &words);
        for layer in 0..LAYERS {
            assert_eq!(
                Mode::Next.target(layer).is_some(),
                !matches!(layer, 0 | 1 | 15 | 16 | 39)
            );
            assert_eq!(
                Mode::TwoAhead.target(layer).is_some(),
                !matches!(layer, 0 | 1 | 14..=16 | 38 | 39)
            );
            assert!(Mode::Off.target(layer).is_none());
            words[layer * STRIDE].store(u32::MAX, Ordering::Release);
            assert!(hints.visit(layer, &[], |_, _| false).ids().is_empty());
        }
        publish(&words, 38, &[[383; PICKS]; MAX_ROWS]);
        assert_eq!(hints.visit(38, &[], |_, _| false).ids(), [383]);
        assert_eq!(hints.accuracy.published, 1);
    }
}
