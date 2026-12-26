//! Routing is published once per background read, after the GPU returns its active expert list.
//! The worker owns the bank and may only compact the part it has not submitted yet.
use crate::{BITMAP_WORDS, EXPERTS};
use std::sync::OnceLock;

/// Short prompts and short CED tails must wait for routing before any SSD read.
pub const fn routed_only(tp2_prefill: bool, kept: usize) -> bool {
    tp2_prefill && kept < 512
}

/// CED only shrinks the retained rows. A shortened tail must not inherit the
/// speculation policy of the original 16K chunk.
pub fn speculative_layers(tp2_prefill: bool, kept: impl Iterator<Item = usize>) -> usize {
    kept.take_while(|&rows| !routed_only(tp2_prefill, rows))
        .count()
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
