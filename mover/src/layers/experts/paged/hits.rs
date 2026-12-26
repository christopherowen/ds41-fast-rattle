//! Ordered all-hit updates for the TP2 doorbell. The GPU visits at most 40 layers per
//! decode. The host waits for all their updates before launching another pass, so the
//! producer can always publish without waiting for a CPU that might be in an SSD read.

use super::{DOORBELL_HIT_EXPERTS_WORD, DOORBELL_WORDS, EXPERTS, LAYERS, ReadPrefix};
use crate::{check, error::Result};
use std::sync::atomic::{AtomicU32, Ordering};

const CONSUMED: usize = DOORBELL_HIT_EXPERTS_WORD + 1;
const FIRST: usize = 2 * DOORBELL_WORDS;
const SLOTS: usize = 64;
const STRIDE: usize = EXPERTS + 2;
pub(super) const WORDS: usize = FIRST + SLOTS * STRIDE;

const _: () = {
    assert!(SLOTS.is_power_of_two() && SLOTS >= LAYERS);
    assert!(CONSUMED == 779 && CONSUMED < DOORBELL_WORDS);
    assert!(FIRST == 1600 && STRIDE == 386);
};

/// TP2 eviction observes each routed set exactly once. The compact mailbox
/// is a lossy SSD hint and must never be used to mutate TP2 residency.
pub(super) fn ordered(world: u8, setting: Option<&str>, needs_sequence: bool) -> bool {
    world == 2 && (needs_sequence || setting.map(str::trim) != Some("0"))
}

pub(super) fn updates_eviction(tp2: bool, words: usize) -> bool {
    !tp2 || words >= WORDS
}

/// Called after the previous GPU pass has finished, including when reclaiming loans.
pub(super) fn pending(words: &[AtomicU32]) -> bool {
    words.len() >= WORDS
        && words[7].load(Ordering::Acquire) != words[CONSUMED].load(Ordering::Acquire)
}

fn base(cursor: u32) -> usize {
    FIRST + (cursor as usize & (SLOTS - 1)) * STRIDE
}

/// No miss can have been skipped before a newer ordered hit. This is only
/// used to stop a speculative read, never to acknowledge or serve demand.
pub(super) fn reached(words: &[AtomicU32], layer: usize) -> bool {
    if words.len() < WORDS {
        return false;
    }
    let latest = words[7].load(Ordering::Acquire);
    latest != words[CONSUMED].load(Ordering::Relaxed)
        && (words[base(latest.wrapping_sub(1)) + EXPERTS].load(Ordering::Relaxed) as usize) >= layer
}

/// Proxy-local full-expert forecasts only. No timestamps or cross-thread updates.
/// read_bytes counts newly completed quanta, excluding resumed prefixes.
/// stale_tail_bytes counts only unsubmitted bytes *after* a partial read.
/// A skipped candidate may already be cached, so never charge it a full read.
#[derive(Default)]
pub(super) struct FullForecasts {
    pub read_bytes: u64,
    pub finished: u64,
    pub demand_yields: u64,
    pub stale_before: u64,
    pub stale_partial: u64,
    pub stale_before_copy: u64,
    pub stale_tail_bytes: u64,
}

impl FullForecasts {
    pub(super) fn skip_target(
        &mut self,
        words: &[AtomicU32],
        layer: usize,
        eid: u32,
        pending: &mut Option<ReadPrefix>,
    ) -> bool {
        if !reached(words, layer) {
            return false;
        }
        // A resumed target can expire before we even claim the buffer.
        ReadPrefix::take_matching(pending, layer, eid);
        self.stale_before += 1;
        true
    }

    /// Only called before a quantum or after the last one has drained.
    pub(super) fn stale(&mut self, words: &[AtomicU32], layer: usize, completed: usize, total: usize) -> bool {
        if !reached(words, layer) {
            return false;
        }
        debug_assert!(completed <= total);
        if completed == 0 {
            self.stale_before += 1;
        } else if completed == total {
            self.stale_before_copy += 1;
        } else {
            self.stale_partial += 1;
            self.stale_tail_bytes += (total - completed) as u64;
        }
        true
    }
}

/// `published` is an Acquire snapshot of word 7, taken after the request Acquire
/// when a miss is pending. A miss blocks the next layer until the proxy replies.
/// Consume through that snapshot before selecting any victims for the miss.
pub(super) fn drain(
    words: &[AtomicU32],
    last: &mut u32,
    published: u32,
    mut visit: impl FnMut(usize, &[u32]) -> Result<()>,
) -> Result<()> {
    check!(
        words.len() >= WORDS,
        "ordered hits need {WORDS} doorbell words"
    );
    let count = published.wrapping_sub(*last);
    check!(
        count as usize <= LAYERS,
        "ordered hit backlog {count} exceeds {LAYERS} layers"
    );
    let mut active = [0u32; EXPERTS];
    while *last != published {
        let start = base(*last);
        let layer = words[start + EXPERTS].load(Ordering::Relaxed) as usize;
        let n = words[start + EXPERTS + 1].load(Ordering::Relaxed) as usize;
        // New doorbells are zeroed. A legacy cubin increments word 7 but never fills
        // this slot. Reject the first such hit before touching the cache directory.
        check!(
            n > 0,
            "missing ordered hit at {last}, rebuild the MoE cubin for DS41_TP2_ORDERED_HITS"
        );
        check!(
            layer < LAYERS && n <= EXPERTS,
            "invalid ordered hit at {last}, layer={layer} n={n}"
        );
        for (dst, word) in active[..n].iter_mut().zip(&words[start..start + n]) {
            *dst = word.load(Ordering::Relaxed);
            check!(
                (*dst as usize) < EXPERTS,
                "invalid ordered expert {dst} at {last}"
            );
        }
        visit(layer, &active[..n])?;
        *last = last.wrapping_add(1);
        words[CONSUMED].store(*last, Ordering::Release);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

    fn mailbox(cursor: u32) -> Vec<AtomicU32> {
        let words: Vec<_> = (0..WORDS).map(|_| AtomicU32::new(0)).collect();
        words[7].store(cursor, Relaxed);
        words[CONSUMED].store(cursor, Relaxed);
        words
    }

    fn publish(words: &[AtomicU32], layer: usize, ids: &[u32]) {
        let start = base(words[7].load(Relaxed));
        for (dst, id) in words[start..].iter().zip(ids) {
            dst.store(*id, Relaxed);
        }
        words[start + EXPERTS].store(layer as u32, Relaxed);
        words[start + EXPERTS + 1].store(ids.len() as u32, Relaxed);
        words[7].fetch_add(1, Release);
    }

    #[test]
    fn newer_hit_cancels_only_its_preceding_guesses_even_at_wrap() {
        let mut last = u32::MAX;
        let words = mailbox(last);
        assert!(!reached(&words, 0));
        publish(&words, 12, &[1, 2]);
        assert!(reached(&words, 12));
        assert!(!reached(&words, 13));
        assert!(!reached(&words[..DOORBELL_WORDS], 12));
        publish(&words, 13, &[3]);
        assert!(reached(&words, 12));
        assert!(reached(&words, 13));
        assert!(!reached(&words, 14));
        drain(&words, &mut last, 1, |_, _| Ok(())).unwrap();
        assert!(!reached(&words, 0));
    }

    #[test]
    fn expired_target_invalidates_only_its_own_prefix() {
        let words = mailbox(u32::MAX);
        let mut stats = FullForecasts::default();
        let prefix = ReadPrefix {
            layer: 12,
            eid: 7,
            completed: 524_288,
        };
        let mut pending = Some(prefix);
        publish(&words, 12, &[4]);
        assert!(!stats.skip_target(&words, 13, 7, &mut pending));
        assert!(stats.skip_target(&words, 11, 7, &mut pending));
        assert!(stats.skip_target(&words, 12, 6, &mut pending));
        assert_eq!(pending, Some(prefix));
        assert!(stats.skip_target(&words, 12, 7, &mut pending));
        assert_eq!(pending, None);
        assert_eq!(stats.stale_before, 3);
        assert_eq!(stats.stale_tail_bytes, 0);
        assert_eq!(words[CONSUMED].load(Acquire), u32::MAX);
    }

    #[test]
    fn full_forecast_intercepts_only_published_hits_without_acking_demand() {
        let mut last = 0;
        let words = mailbox(last);
        let mut stats = FullForecasts::default();
        let quantum = 512 * 1024;
        let total = 3 * 2_949_120 + 4096;
        publish(&words, 8, &[9]);
        words[0].store(1, Release); // Demand at 9 after an ordered hit at 8.
        for completed in [0, quantum, total] {
            assert!(!stats.stale(&words, 9, completed, total));
            assert!(!stats.stale(&words[..FIRST], 8, completed, total));
            assert!(stats.stale(&words, 8, completed, total));
        }
        assert_eq!(
            (stats.stale_before, stats.stale_partial, stats.stale_before_copy),
            (1, 1, 1)
        );
        assert_eq!(stats.stale_tail_bytes, (total - quantum) as u64);
        assert_eq!(words[1].load(Acquire), 0);
        assert!(pending(&words));
        drain(&words, &mut last, 1, |layer, ids| {
            assert_eq!((layer, ids), (8, &[9][..]));
            Ok(())
        })
        .unwrap();
        assert!(!stats.stale(&words, 8, quantum, total));
    }

    #[test]
    fn all_layers_survive_a_delayed_reader_and_sequence_wrap() {
        let mut last = u32::MAX - 12;
        let words = mailbox(last);
        let ids: Vec<_> = (0..EXPERTS as u32).rev().collect();
        for _ in 0..4 {
            for layer in 0..LAYERS {
                publish(&words, layer, &ids[layer..]);
            }
            assert!(pending(&words));
            let mut next = 0;
            let published = words[7].load(Acquire);
            drain(&words, &mut last, published, |layer, got| {
                assert_eq!(layer, next);
                assert_eq!(got, &ids[layer..]);
                next += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(next, LAYERS);
            assert!(!pending(&words));
            drain(&words, &mut last, published, |_, _| panic!("repeated hit")).unwrap();
        }
    }

    #[test]
    fn only_lossless_tp2_history_trains_eviction() {
        for world in 1..=4 {
            for flag in [None, Some("0"), Some(" 0 "), Some("1")] {
                assert_eq!(ordered(world, flag, true), world == 2);
                assert_eq!(
                    ordered(world, flag, false),
                    world == 2 && flag.map(str::trim) != Some("0")
                );
            }
        }
        for len in [DOORBELL_WORDS, 2 * DOORBELL_WORDS, WORDS - 1] {
            assert!(!updates_eviction(true, len));
            assert!(updates_eviction(false, len));
        }
        assert!(updates_eviction(true, WORDS));
    }

    #[test]
    fn different_reader_schedules_observe_identical_tp2_routes() {
        // A legacy one-slot reader can see only the last of these three
        // publications. An ordered reader must retain all, even over wrap.
        let replay = |eager: bool| {
            let mut seen = Vec::new();
            let mut cursor = u32::MAX - 1;
            let words = mailbox(cursor);
            for layer in [5, 6, 7] {
                publish(&words, layer, &[layer as u32, 31]);
                if eager || layer == 7 {
                    drain(&words, &mut cursor, words[7].load(Acquire), |at, experts| {
                        seen.push((at, experts.to_vec()));
                        Ok(())
                    })
                    .unwrap();
                }
            }
            assert!(!pending(&words));
            seen
        };
        let expected = vec![(5, vec![5, 31]), (6, vec![6, 31]), (7, vec![7, 31])];
        assert_eq!(replay(true), expected);
        assert_eq!(replay(false), expected);
    }

    #[test]
    fn new_hits_after_snapshot_precede_the_next_miss() {
        let mut last = 0;
        let words = mailbox(last);
        let mut order = Vec::new();
        publish(&words, 0, &[7]);
        let snapshot = words[7].load(Acquire);
        publish(&words, 1, &[8]);
        publish(&words, 2, &[9]);
        drain(&words, &mut last, snapshot, |layer, _| {
            order.push(layer);
            Ok(())
        })
        .unwrap();
        assert_eq!(order, [0]);
        assert!(pending(&words));
        drain(&words, &mut last, words[7].load(Acquire), |layer, _| {
            order.push(layer);
            Ok(())
        })
        .unwrap();
        order.push(3); // The waiting miss can now choose a victim.
        assert_eq!(order, [0, 1, 2, 3]);
        assert!(!pending(&words));
    }

    #[test]
    fn legacy_windows_never_wait_and_a_stale_cubin_fails_closed() {
        let mut last = 0;
        let words = mailbox(last);
        words[7].store(1, Release);
        assert!(!pending(&words[..DOORBELL_WORDS]));
        assert!(!pending(&words[..FIRST]));
        assert!(pending(&words));
        let error = drain(&words, &mut last, 1, |_, _| panic!("legacy record")).unwrap_err();
        assert!(error.to_string().contains("rebuild"));
        assert_eq!(last, 0);
        assert!(pending(&words));
    }

    #[test]
    fn invalid_records_and_failed_updates_do_not_acknowledge() {
        let mut last = 0;
        let words = mailbox(last);
        publish(&words, 0, &[1]);
        assert!(drain(&words, &mut last, LAYERS as u32 + 1, |_, _| unreachable!()).is_err());
        assert!(
            drain(&words, &mut last, 1, |_, _| Err(crate::error::Error(
                "failed".into()
            )))
            .is_err()
        );
        for (idx, value) in [(0, EXPERTS), (EXPERTS, LAYERS), (EXPERTS + 1, EXPERTS + 1)] {
            let old = words[FIRST + idx].swap(value as u32, Relaxed);
            assert!(drain(&words, &mut last, 1, |_, _| unreachable!()).is_err());
            words[FIRST + idx].store(old, Relaxed);
        }
        assert_eq!(last, 0);
        assert!(pending(&words));
    }
}
