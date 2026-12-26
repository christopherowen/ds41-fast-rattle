//! Routing is published once per background read, after the GPU returns its active expert list.
//! The worker owns the bank and may only compact the part it has not submitted yet.
use crate::{BITMAP_WORDS, EXPERTS};
use std::sync::OnceLock;

/// Short prompts and short CED tails must wait for routing before any SSD read.
pub const fn routed_only(tp2_prefill: bool, kept: usize) -> bool {
    tp2_prefill && kept < 512
}

/// Both passes through a paired encoder layer must see the same resident set.
/// Their union of cold IDs fits the same staging allocation as a full layer.
pub const fn stage_misses(tp2_prefill: bool, paired: bool, layer: usize, kept: usize) -> bool {
    routed_only(tp2_prefill, kept) || (tp2_prefill && paired && layer < crate::ENCODER_LAYERS)
}

/// CED only shrinks the retained rows. A shortened tail must not inherit the
/// speculation policy of the original 16K chunk.
pub fn speculative_layers(tp2_prefill: bool, kept: impl Iterator<Item = usize>) -> usize {
    kept.take_while(|&rows| !routed_only(tp2_prefill, rows))
        .count()
}

/// An all-hit TP2 layer can precede the first miss, especially with fully resident
/// early layers. Its bank is reusable, and the plan already excludes short tails.
pub const fn resume_after_hit(tp2_prefill: bool, staging_seen: bool, layer: usize) -> bool {
    tp2_prefill || staging_seen || layer == 0
}

/// The current replacement plan, not the speculative SSD list, identifies
/// which experts must wait for the upload. Keep the original CSR ordering.
pub fn promotion_split(
    tp2_prefill: bool,
    layer: usize,
    in_flight: Option<usize>,
    active: &[u32],
    promoted: impl Iterator<Item = u32>,
) -> Option<[bool; EXPERTS]> {
    if !tp2_prefill || in_flight != Some(layer) {
        return None;
    }
    let mut cold = [false; EXPERTS];
    let mut misses = 0;
    for eid in promoted {
        let entry = cold.get_mut(eid as usize)?;
        if *entry {
            return None;
        }
        *entry = true;
        misses += 1;
    }
    let mut routed_misses = 0;
    for &eid in active {
        routed_misses += usize::from(*cold.get(eid as usize)?);
    }
    (misses > 0 && misses < active.len() && misses == routed_misses).then_some(cold)
}

#[derive(Default)]
pub struct PrefillRoutes(OnceLock<[u64; BITMAP_WORDS]>);

impl PrefillRoutes {
    /// Invalid input leaves the original speculative plan intact.
    pub fn publish(&self, active: &[u32]) {
        let mut mask = [0; BITMAP_WORDS];
        for &eid in active {
            let e = eid as usize;
            if e >= EXPERTS {
                return;
            }
            mask[e / 64] |= 1 << (e % 64);
        }
        let _ = self.0.set(mask);
    }

    /// Returns None until the routes arrive. Once applied, no further compaction is necessary.
    pub fn prune(&self, cold: &mut Vec<u32>, done: usize) -> Option<usize> {
        let mask = self.0.get()?;
        let before = cold.len();
        let mut next = done;
        for i in done..before {
            let e = cold[i] as usize;
            if e >= EXPERTS || mask[e / 64] & (1 << (e % 64)) != 0 {
                cold[next] = cold[i];
                next += 1;
            }
        }
        cold.truncate(next);
        Some(before - next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_partial_layer_can_hit_before_later_streamed_misses() {
        for layer in 0..40 {
            assert!(resume_after_hit(true, false, layer));
            assert!(resume_after_hit(false, true, layer));
            assert_eq!(resume_after_hit(false, false, layer), layer == 0);
        }
    }

    #[test]
    fn only_matching_mixed_promotions_split_in_csr_order() {
        let active = [383, 9, 257, 63, 0];
        let split =
            |tp2, job, ids: &[u32]| promotion_split(tp2, 4, job, &active, ids.iter().copied());
        let cold = split(true, Some(4), &[0, 9]).unwrap();
        assert_eq!(
            active.map(|eid| cold[eid as usize]),
            [false, true, false, false, true]
        );
        assert!(split(false, Some(4), &[9]).is_none());
        for job in [None, Some(3), Some(5)] {
            assert!(split(true, job, &[9]).is_none());
        }
        for ids in [&[][..], &active, &[9, 9], &[384], &[63, 2]] {
            assert!(split(true, Some(4), ids).is_none());
        }
    }

    #[test]
    fn no_short_prompt_or_trimmed_tail_starts_a_speculative_read() {
        for n in [1, 32, 48, 49, 95, 96, 128, 152, 511, 512, 4096, 16384] {
            assert_eq!(
                speculative_layers(true, [n; 40].into_iter()),
                if n < 512 { 0 } else { 40 }
            );
            assert!(!routed_only(false, n));
        }
        let kept = [16384, 2414, 636, 509, 382, 255, 128, 1];
        assert_eq!(speculative_layers(true, kept.into_iter()), 3);
        assert_eq!(speculative_layers(false, kept.into_iter()), kept.len());
    }

    #[test]
    fn paired_layers_keep_residency_stable_even_if_each_chunk_fits() {
        for layer in 0..40 {
            assert_eq!(stage_misses(true, true, layer, 16384), layer < 20);
            assert!(!stage_misses(true, false, layer, 16384));
            assert!(!stage_misses(false, true, layer, 6));
            assert!(stage_misses(true, false, layer, 152));
        }
        // Each chunk fits 192 resident slots but the union has 192 distinct cold IDs.
        for cap in 192..=384 {
            let cold0 = (cap..384).step_by(2);
            let cold1 = (cap..384).filter(|e| e % 3 != 0);
            let mut slots = std::collections::BTreeSet::new();
            slots.extend(cold0);
            slots.extend(cold1);
            assert!(slots.len() <= 384 - cap);
        }
    }

    #[test]
    fn publication_at_every_boundary_preserves_bank_indices_and_exact_demand() {
        let plan: Vec<u32> = (0..EXPERTS as u32).rev().filter(|e| e % 3 != 1).collect();
        for active in [vec![], vec![0, 1, 63, 64, 64, 256, 383], (0..384).collect()] {
            for done in 0..=plan.len() {
                let routes = PrefillRoutes::default();
                let mut cold = plan.clone();
                assert_eq!(routes.prune(&mut cold, done), None);
                assert_eq!(cold, plan);
                routes.publish(&active);
                let pruned = routes.prune(&mut cold, done).unwrap();
                assert_eq!(pruned + cold.len(), plan.len());
                assert_eq!(cold[..done], plan[..done]);
                let needed: Vec<_> = plan[done..]
                    .iter()
                    .copied()
                    .filter(|e| active.contains(e))
                    .collect();
                assert_eq!(cold[done..], needed);
            }
        }
    }

    #[test]
    fn independent_jobs_and_bad_ids_never_drop_reads() {
        let first = PrefillRoutes::default();
        let second = PrefillRoutes::default();
        let mut cold = vec![0, 63, 64, 383];
        std::thread::scope(|s| {
            s.spawn(|| first.publish(&[64, 383]));
            s.spawn(|| second.publish(&[0, 384]));
        });
        assert_eq!(second.prune(&mut cold, 0), None);
        assert_eq!(first.prune(&mut cold, 1), Some(1));
        assert_eq!(cold, [0, 64, 383]);
    }
}
