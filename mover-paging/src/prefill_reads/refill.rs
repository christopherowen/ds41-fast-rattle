//! Aligned TP2 prefill reads. The worker keeps the original twelve-expert
//! depth but can submit another eight while the preceding reads finish.
use super::PrefillRoutes;
use crate::read_prefix::irq_padding;
use std::ops::Range;

pub const PLANE: usize = 5120 * 1152 / 2;
pub const MDTS: usize = 128 << 10;
pub const ALIGN: usize = 4096;
const DEPTH: usize = 12;
const STEP: usize = 8;
const COMMANDS: usize = 3 * PLANE.div_ceil(MDTS);

/// A speculative prefix is immutable once submitted. Only the exact suffix
/// may be split across the W1/W3 and W2 transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Planes {
    All,
    Up,
    Down,
}

impl Planes {
    pub const fn indices(self) -> Range<usize> {
        match self {
            Self::All => 0..3,
            Self::Up => 0..2,
            Self::Down => 2..3,
        }
    }

    pub fn padding(self, count: usize) -> usize {
        irq_padding(count * self.indices().len() * PLANE.div_ceil(MDTS))
    }

    pub fn sqes(self, count: usize, large: bool) -> usize {
        let chunks = if large { 1 } else { PLANE.div_ceil(MDTS) };
        count * self.indices().len() * chunks + self.padding(count)
    }
}

/// Avoid a second submission and callback on very small suffixes.
pub fn split_suffix(enabled: bool, before_exact: Option<usize>, count: usize) -> Option<usize> {
    before_exact.filter(|&prefix| enabled && count.saturating_sub(prefix) >= STEP)
}

/// Both large requests and individual MDTS stripes count the same device commands.
pub fn padding(count: usize) -> usize {
    Planes::All.padding(count)
}

fn per_expert(large: bool) -> usize {
    if large { 3 } else { COMMANDS }
}

pub fn sqes(count: usize, large: bool) -> usize {
    Planes::All.sqes(count, large)
}

/// Check an entire expert before putting any destination addresses on the SQ.
pub fn offsets(base: u64, w2: usize, file_bytes: u64) -> Option<[u64; 3]> {
    if !base.is_multiple_of(ALIGN as u64) || w2 < 2 * PLANE || !w2.is_multiple_of(ALIGN) {
        return None;
    }
    let down = base.checked_add(w2 as u64)?;
    (down.checked_add(PLANE as u64)? <= file_bytes).then_some([base, base + PLANE as u64, down])
}

#[derive(Debug, PartialEq)]
pub enum Action {
    Submit(Range<usize>),
    Reap(usize),
    Wait,
    Finish,
}

#[derive(Default)]
pub struct Window {
    pub issued: usize,
    pub before_exact: Option<usize>,
    pub pruned: usize,
    waited: bool,
}

impl Window {
    /// `pending` counts CQEs including padding. Completions can arrive in any
    /// order, so only the *submitted* boundary can make bank slots immutable.
    pub fn next(
        &mut self,
        cold: &mut Vec<u32>,
        routes: Option<&PrefillRoutes>,
        large: bool,
        pending: usize,
        cancelled: bool,
    ) -> Action {
        let finish = || {
            if pending == 0 {
                Action::Finish
            } else {
                Action::Reap(pending)
            }
        };
        if cancelled || self.issued == cold.len() {
            return finish();
        }
        let low = (DEPTH - STEP) * per_expert(large);
        if pending > low {
            return Action::Reap(pending - low);
        }
        let mut count = if pending == 0 { DEPTH } else { STEP };
        if let Some(r) = routes.filter(|_| self.before_exact.is_none()) {
            if let Some(skipped) = r.prune(cold, self.issued) {
                self.before_exact = Some(self.issued);
                self.pruned = skipped;
                if self.issued == cold.len() {
                    return finish();
                }
            } else if r.prefix == Some(self.issued) && !self.waited {
                if pending != 0 {
                    return Action::Reap(pending);
                }
                self.waited = true;
                return Action::Wait;
            } else {
                count = r.batch_size(self.issued, count);
            }
        }
        let start = self.issued;
        self.issued = (start + count).min(cold.len());
        Action::Submit(start..self.issued)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_suffix_reads_each_plane_once_at_both_stripe_sizes() {
        for n in [0, 1, 7, 8, 9, 11, 12, 13, 32, 96, 267, crate::EXPERTS] {
            for prefix in 0..=n {
                let split = split_suffix(true, Some(prefix), n);
                assert_eq!(split.is_some(), n - prefix >= STEP);
                assert_eq!(split_suffix(false, Some(prefix), n), None);
                assert_eq!(split_suffix(true, None, n), None);
                let end = split.unwrap_or(n);
                let mut seen = [[false; 3]; crate::EXPERTS];
                for (slots, planes) in [(0..end, Planes::All), (end..n, Planes::Up), (end..n, Planes::Down)] {
                    for slot in slots {
                        for plane in planes.indices() {
                            assert!(!std::mem::replace(&mut seen[slot][plane], true));
                        }
                    }
                }
                assert!(seen[..n].iter().all(|&s| s == [true; 3]));
            }
        }
        for planes in [Planes::All, Planes::Up, Planes::Down] {
            for count in 1..=DEPTH {
                assert_eq!(planes.sqes(count, false) % 8, 0);
                assert_eq!(
                    planes.sqes(count, true),
                    planes.indices().len() * count + planes.padding(count)
                );
                assert!(planes.sqes(count, false) <= 1024);
                assert!(planes.padding(count) < 8);
            }
            assert_eq!(planes.padding(STEP), 0);
        }
    }

    #[test]
    fn check_direct_io_geometry_before_submitting() {
        assert_eq!(PLANE, 2_949_120);
        for w2 in [6_098_944, 6_291_456] {
            // compact and raw TP2
            let base = 65536;
            let end = base + (w2 + PLANE) as u64;
            let expected = [base, base + PLANE as u64, base + w2 as u64];
            assert_eq!(offsets(base, w2, end), Some(expected));
            assert_eq!(offsets(base, w2, end - 1), None);
            assert_eq!(offsets(base + 1, w2, end + 1), None);
            assert_eq!(offsets(base, w2 - 1, end), None);
            assert_eq!(offsets(u64::MAX - 4095, w2, u64::MAX), None);
            for stripe in [MDTS, PLANE] {
                for start in expected {
                    let mut bytes = 0;
                    for off in (0..PLANE).step_by(stripe) {
                        let len = stripe.min(PLANE - off);
                        assert_eq!((start + off as u64) % ALIGN as u64, 0);
                        assert_eq!(len % ALIGN, 0);
                        bytes += len;
                    }
                    assert_eq!(bytes, PLANE);
                }
            }
        }
        assert!(offsets(0, PLANE, u64::MAX).is_none());
        assert_eq!(sqes(12, false), 832);
        assert_eq!(sqes(12, true), 40);
        assert_eq!(padding(8), 0);
    }

    #[test]
    fn window_refills_without_draining_across_both_stripe_sizes() {
        for large in [false, true] {
            for n in 0..=crate::EXPERTS {
                let mut cold: Vec<_> = (0..n as u32).rev().collect();
                let mut window = Window::default();
                let mut pending = 0;
                let mut submitted = 0;
                let mut drains = 0;
                loop {
                    match window.next(&mut cold, None, large, pending, false) {
                        Action::Submit(slots) => {
                            assert_eq!(slots.start, submitted);
                            assert_eq!(pending == 0, slots.start == 0);
                            let count = slots.len();
                            assert!(count > 0 && count <= 12);
                            submitted += count;
                            let commands = count * COMMANDS + padding(count);
                            assert_eq!(commands % 8, 0);
                            pending += sqes(count, large);
                            assert!(pending <= sqes(12, large));
                        }
                        Action::Reap(k) => {
                            assert!(k > 0);
                            pending -= k;
                            drains += usize::from(pending == 0);
                        }
                        Action::Wait => panic!("no sampled prefix"),
                        Action::Finish => break,
                    }
                }
                assert_eq!(submitted, n);
                assert_eq!(pending, 0);
                assert_eq!(drains, usize::from(n > 0));
            }
        }
    }

    #[test]
    fn prune_only_unsubmitted_slots_and_drain_before_parking_or_cancelling() {
        let active = (0..96).step_by(3).collect::<Vec<u32>>();
        for large in [false, true] {
            for prefix in 0..=96 {
                for publish_at in [0, 1, 3, 5, 10, usize::MAX] {
                    let mut cold: Vec<u32> = (0..96).collect();
                    let guesses = (0..prefix).rev().collect::<Vec<_>>();
                    let routes = PrefillRoutes::sampled(&mut cold, &guesses, 1);
                    let mut window = Window::default();
                    let mut issued = Vec::new();
                    let (mut pending, mut pads, mut waits) = (0, 0, 0);
                    let mut frozen = cold.len();
                    for step in 0..100 {
                        if step == publish_at {
                            frozen = issued.len();
                            routes.publish(&active);
                        }
                        let mut cancelled = cold.clone();
                        let mut stop = Window {
                            issued: issued.len(),
                            ..Window::default()
                        };
                        let action = stop.next(&mut cancelled, Some(&routes), large, pending, true);
                        assert_eq!(
                            action,
                            if pending == 0 {
                                Action::Finish
                            } else {
                                Action::Reap(pending)
                            }
                        );
                        assert_eq!(cancelled, cold);
                        match window.next(&mut cold, Some(&routes), large, pending, false) {
                            Action::Submit(slots) => {
                                assert_eq!(cold[..slots.start], issued);
                                if waits == 0 && step < publish_at {
                                    assert!(slots.end <= prefix as usize);
                                }
                                pending += sqes(slots.len(), large);
                                pads += padding(slots.len());
                                assert!(pending <= sqes(12, large) && pads <= 28);
                                issued.extend_from_slice(&cold[slots]);
                            }
                            Action::Reap(k) => {
                                pending -= k;
                                if pending == 0 {
                                    pads = 0;
                                }
                            }
                            Action::Wait => {
                                waits += 1;
                                assert_eq!(pending, 0);
                                assert_eq!(issued.len(), prefix as usize);
                                assert_eq!(waits, 1);
                            }
                            Action::Finish => break,
                        }
                    }
                    assert_eq!(pending, 0);
                    assert_eq!(issued, cold);
                    let expected = (0..96)
                        .filter(|&e| (e as usize) < frozen || active.contains(&e))
                        .collect::<Vec<_>>();
                    assert_eq!(issued, expected);
                    assert_eq!(issued.len() + window.pruned, 96);
                }
            }
        }
    }
}
