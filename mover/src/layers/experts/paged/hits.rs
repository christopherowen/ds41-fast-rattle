//! Ordered all-hit updates for the TP2 doorbell. The GPU visits at most 40 layers per
//! decode. The host waits for all their updates before launching another pass, so the
//! producer can always publish without waiting for a CPU that might be in an SSD read.

use super::{DOORBELL_HIT_EXPERTS_WORD, DOORBELL_WORDS, EXPERTS, LAYERS};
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
