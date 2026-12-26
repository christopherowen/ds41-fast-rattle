//! Routing is published once per background read, after the GPU returns its active expert list.
//! The worker owns the bank and may only compact the part it has not submitted yet.
pub mod direct;
pub mod refill;
pub mod waves;

use crate::{BITMAP_WORDS, EXPERTS};
use std::ops::Range;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Short prompts and short CED tails must wait for routing before any SSD read.
pub const fn routed_only(tp2_prefill: bool, kept: usize) -> bool {
    tp2_prefill && kept < 512
}

/// Both passes through a paired encoder layer must see the same resident set.
/// Their union of cold IDs fits the same staging allocation as a full layer.
pub const fn stage_misses(tp2_prefill: bool, paired: bool, layer: usize, kept: usize) -> bool {
    routed_only(tp2_prefill, kept) || (tp2_prefill && paired && layer < crate::ENCODER_LAYERS)
}

/// The two encoder chunks run consecutively at each layer. Even an all-hit
/// chunk contributes to the victim counts when the other chunk has misses.
/// Keep this separate from the per-chunk CSR used by the GPU kernels.
#[derive(Default)]
pub struct PairedSeedCounts {
    first: Option<(usize, Vec<(u32, u32)>)>,
}

impl PairedSeedCounts {
    /// Both lists come from the validated active experts for this layer.
    /// Only the second visit returns the combined histogram.
    pub fn observe(&mut self, layer: usize, counts: &[(u32, u32)]) -> Option<Vec<(u32, u32)>> {
        let first = self.first.take();
        if layer >= crate::ENCODER_LAYERS {
            return None;
        }
        let Some((_, first)) = first.filter(|(l, _)| *l == layer) else {
            self.first = Some((layer, counts.to_vec()));
            return None;
        };
        let mut merged = [0u32; EXPERTS];
        for &(eid, count) in first.iter().chain(counts) {
            merged[eid as usize] = merged[eid as usize].saturating_add(count);
        }
        Some(
            merged
                .into_iter()
                .enumerate()
                .filter_map(|(eid, count)| (count > 0).then_some((eid as u32, count)))
                .collect(),
        )
    }
}

/// Only the upload and the physical slot map use this order. Keep CSR, seed
/// frequencies, replacement choices and statistics in the exact route order.
/// If both chunks share the layer, an unused prefix read can serve the second
/// chunk too, provided the staging allocation fits *all* possible misses.
pub fn staging_order(
    exact: &[u32],
    position: &[usize; EXPERTS],
    paired_capacity: Option<usize>,
    resident: impl Fn(u16) -> bool,
) -> Vec<u32> {
    let mut upload = exact.to_vec();
    if let Some(cap) = paired_capacity {
        let mut eligible = [false; EXPERTS];
        let mut possible = 0;
        for (i, flag) in eligible.iter_mut().enumerate() {
            *flag = !resident(i as u16);
            possible += usize::from(*flag);
        }
        if possible <= cap {
            for &eid in exact {
                eligible[eid as usize] = false;
            }
            for (i, &at) in position.iter().enumerate() {
                if at != usize::MAX && eligible[i] {
                    upload.push(i as u32);
                }
            }
        }
    }
    upload.sort_unstable_by_key(|&eid| position[eid as usize]);
    upload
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

pub const GUESS_ROWS: usize = 4096;

/// Four runs of 1024 rows spanning the input, including its beginning and end.
/// For smaller batches a single projection covers every row.
pub fn guess_slices(rows: usize) -> impl Iterator<Item = Range<usize>> {
    sampled_ranges(rows, GUESS_ROWS)
}

fn sampled_ranges(rows: usize, budget: usize) -> impl Iterator<Item = Range<usize>> {
    let runs = if rows <= budget { 1 } else { 4 };
    let width = rows.min(budget) / runs;
    (0..runs).map(move |i| {
        let first = (rows - width) * i / 3;
        first..first + width
    })
}

/// CED keeps a suffix of the current packed input. Sample only that suffix,
/// falling back to the whole input if the next layer is not shorter.
pub fn guess_retained(rows: usize, kept: usize) -> impl Iterator<Item = Range<usize>> {
    guess_retained_with_budget(rows, kept, GUESS_ROWS)
}

/// Spend extra router work on the retained suffix only. Full coverage uses
/// one projection. Larger prompts keep four disjoint runs. A partial run
/// rounds its width down so even a nonmultiple of four fits the host buffer.
pub fn guess_retained_with_budget(
    rows: usize,
    kept: usize,
    budget: usize,
) -> impl Iterator<Item = Range<usize>> {
    let start = rows.saturating_sub(kept);
    sampled_ranges(rows - start, budget)
        .filter(|range| !range.is_empty())
        .map(move |range| start + range.start..start + range.end)
}

#[derive(Default)]
pub struct PrefillRoutes {
    exact: OnceLock<[u64; BITMAP_WORDS]>,
    prefix: Option<usize>,
    released: Mutex<bool>,
    wake: Condvar,
}

impl PrefillRoutes {
    /// Put likely misses first. DS41_TP2_GUESS_ORDER=confidence prioritizes
    /// frequently sampled experts before exact routing can prune the queue.
    /// No ID is removed until the actual route is known, even for an empty guess.
    pub fn sampled(cold: &mut [u32], ids: &[u32], threshold: usize) -> Self {
        let order = std::env::var("DS41_TP2_GUESS_ORDER").ok();
        Self::sampled_with_order(cold, ids, threshold, order.as_deref())
    }

    fn sampled_with_order(
        cold: &mut [u32],
        ids: &[u32],
        threshold: usize,
        order: Option<&str>,
    ) -> Self {
        let mut counts = [0usize; EXPERTS];
        if threshold == 0 || cold.iter().any(|&e| e as usize >= EXPERTS) {
            return Self::default();
        }
        for &eid in ids {
            let Some(count) = counts.get_mut(eid as usize) else {
                return Self::default();
            };
            *count += 1;
        }
        if order.map(str::trim) == Some("confidence") {
            // Keep ties and the entire below-threshold suffix in expert ID order.
            cold.sort_unstable_by_key(|&e| {
                let hits = counts[e as usize];
                let priority = if hits >= threshold { hits } else { 0 };
                (std::cmp::Reverse(priority), e)
            });
        } else {
            cold.sort_by_key(|&e| counts[e as usize] < threshold);
        }
        let prefix = cold.partition_point(|&e| counts[e as usize] >= threshold);
        Self {
            prefix: Some(prefix),
            ..Self::default()
        }
    }

    /// Never submit across the speculative boundary. Once the worker passes
    /// the boundary (after routing or a timeout) regular submissions resume.
    pub fn batch_size(&self, done: usize, batch: usize) -> usize {
        match self.prefix {
            Some(n) if done < n => batch.min(n - done),
            _ => batch,
        }
    }

    /// Wait once at the predicted prefix. Report idle time separately from SSD
    /// service. A timeout permits the original full read if the host is delayed.
    pub fn wait_for_suffix(&self, done: usize, timeout: Duration) -> Duration {
        if self.prefix != Some(done) {
            return Duration::ZERO;
        }
        let start = Instant::now();
        let guard = self.released.lock().unwrap_or_else(|e| e.into_inner());
        let _wait = self
            .wake
            .wait_timeout_while(guard, timeout, |released| !*released)
            .unwrap_or_else(|e| e.into_inner());
        start.elapsed()
    }

    /// Release on publication or cancellation. Remember a signal sent before
    /// the worker reached the boundary, including when it guessed no experts.
    pub fn release(&self) {
        if self.prefix.is_some() {
            *self.released.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.wake.notify_one();
        }
    }

    /// Invalid input leaves the original speculative plan intact.
    pub fn publish(&self, active: &[u32]) {
        let mut mask = [0; BITMAP_WORDS];
        for &eid in active {
            let e = eid as usize;
            if e >= EXPERTS {
                self.release();
                return;
            }
            mask[e / 64] |= 1 << (e % 64);
        }
        let _ = self.exact.set(mask);
        self.release();
    }

    /// Of the reads already issued before the exact mask, how many were useful?
    /// Only for diagnostics. The mask never changes after publication.
    pub fn useful(&self, issued: &[u32]) -> Option<usize> {
        let mask = self.exact.get()?;
        Some(
            issued
                .iter()
                .filter(|&&eid| {
                    let e = eid as usize;
                    e < EXPERTS && mask[e / 64] & (1 << (e % 64)) != 0
                })
                .count(),
        )
    }

    /// Returns None until the routes arrive. Once applied, no further compaction is necessary.
    pub fn prune(&self, cold: &mut Vec<u32>, done: usize) -> Option<usize> {
        let mask = self.exact.get()?;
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
    fn paired_seed_protects_residents_in_either_all_hit_chunk() {
        let all_hit = [(1, 100), (9, 300)];
        let staged = [(9, 40), (383, 80)];
        let mut pair = PairedSeedCounts::default();
        for (first, second) in [(all_hit, staged), (staged, all_hit)] {
            assert_eq!(pair.observe(19, &first), None);
            assert_eq!(
                pair.observe(19, &second),
                Some(vec![(1, 100), (9, 340), (383, 80)])
            );
        }
    }

    #[test]
    fn paired_seed_never_combines_different_layers_or_passes() {
        let mut pair = PairedSeedCounts::default();
        assert_eq!(pair.observe(1, &[(3, 17)]), None);
        assert_eq!(pair.observe(2, &[(8, 4)]), None);
        assert_eq!(pair.observe(2, &[(3, 5)]), Some(vec![(3, 5), (8, 4)]));
        assert_eq!(pair.observe(19, &[(2, 1)]), None);
        assert_eq!(pair.observe(20, &[(2, 1)]), None);
        assert_eq!(pair.observe(20, &[(2, 1)]), None);
        assert_eq!(pair.observe(19, &[(2, 1)]), None);
        pair = PairedSeedCounts::default();
        assert_eq!(pair.observe(19, &[(2, 1)]), None);
        assert_eq!(pair.observe(19, &[(2, 1)]), Some(vec![(2, 2)]));
    }

    #[test]
    fn staged_dma_order_preserves_every_exact_id_and_excludes_residents() {
        let mut at = [usize::MAX; EXPERTS];
        for (index, id) in [7, 5, 4, 3, 2].into_iter().enumerate() {
            at[id] = index;
        }
        let routed = [2, 4, 7];
        let resident = |eid: u16| ![2, 4, 5, 7, 9].contains(&eid);
        assert_eq!(staging_order(&routed, &at, None, resident), [7, 4, 2]);
        // A slot for a future miss (9) must remain available on small pools.
        assert_eq!(staging_order(&routed, &at, Some(4), resident), [7, 4, 2]);
        assert_eq!(staging_order(&routed, &at, Some(5), resident), [7, 5, 4, 2]);
    }

    #[test]
    fn any_second_chunk_can_append_after_a_paired_bank() {
        for cold in 1..=EXPERTS {
            let mut at = [usize::MAX; EXPERTS];
            let mut routed = Vec::new();
            for i in (0..cold).rev() {
                if i % 3 != 0 {
                    routed.push(i as u32);
                }
                if i % 3 != 0 || i % 2 == 0 {
                    at[i] = (i * 17) % EXPERTS;
                }
            }
            let upload = staging_order(&routed, &at, Some(cold), |i| i as usize >= cold);
            assert!(upload.windows(2).all(|p| at[p[0] as usize] < at[p[1] as usize]));
            let mut used = [false; EXPERTS];
            for &id in &upload {
                assert!(!std::mem::replace(&mut used[id as usize], true));
            }
            assert!(routed.iter().all(|&id| used[id as usize]));
            let delta = used[..cold].iter().filter(|&&b| !b).count();
            assert_eq!(upload.len() + delta, cold);
            assert!(!used[cold..].iter().any(|&b| b));
        }
    }

    #[test]
    fn only_issued_routes_present_in_the_final_mask_count_as_useful() {
        let routes = PrefillRoutes::default();
        let issued = [0, 63, 64, 128, 383];
        assert_eq!(routes.useful(&issued), None);
        routes.publish(&[63, 128, 383]);
        assert_eq!(routes.useful(&issued[..3]), Some(1));
        assert_eq!(routes.useful(&issued), Some(3));
        assert_eq!(routes.useful(&[]), Some(0));
    }

    #[test]
    fn ced_router_never_samples_trimmed_prefix_rows() {
        assert_eq!(
            guess_retained(16_384, 2414).collect::<Vec<_>>(),
            [13970..16384]
        );
        for rows in [0usize, 512, 636, 2414, 4097, 16384] {
            for kept in 0..=rows + 1 {
                let mut end = rows.saturating_sub(kept);
                let mut total = 0;
                for range in guess_retained(rows, kept) {
                    assert!(end <= range.start && !range.is_empty());
                    end = range.end;
                    total += range.len();
                }
                assert_eq!(end, rows);
                assert_eq!(total, kept.min(rows).min(GUESS_ROWS));
            }
        }
    }

    #[test]
    fn wide_samples_fit_the_pinned_buffer_and_only_touch_retained_rows() {
        for budget in [4096, 8192, 8193, 16384] {
            for kept in [0, 511, 4096, 8201, 16384, 65536] {
                for rows in 0usize..=32768 {
                    let start = rows.saturating_sub(kept);
                    let mut end = start;
                    let mut sampled = 0;
                    for r in guess_retained_with_budget(rows, kept, budget) {
                        assert!(end <= r.start && r.start < r.end && r.end <= rows);
                        end = r.end;
                        sampled += r.len();
                    }
                    assert_eq!(end, rows);
                    assert!(sampled <= budget);
                    if rows - start <= budget {
                        assert_eq!(sampled, rows - start);
                    } else {
                        assert_eq!(sampled, budget / 4 * 4);
                    }
                }
            }
        }
    }

    #[test]
    fn router_sample_is_disjoint_bounded_and_spans_the_input() {
        for n in [512, 1023, 1024, 2048, 4095, 4096, 4097, 8192, 16384] {
            let runs: Vec<_> = guess_slices(n).collect();
            assert_eq!(runs[0].start, 0);
            assert_eq!(runs.last().unwrap().end, n);
            assert!(runs.windows(2).all(|w| w[0].end <= w[1].start));
            assert_eq!(
                runs.iter().map(Range::len).sum::<usize>(),
                n.min(GUESS_ROWS)
            );
        }
        assert_eq!(
            guess_slices(16384).collect::<Vec<_>>(),
            [0..1024, 5120..6144, 10240..11264, 15360..16384]
        );
    }

    #[test]
    fn guesses_only_change_submission_order_until_csr_arrives() {
        let plan = [0, 2, 17, 63, 64, 92, 200, 383];
        let ids = [17, 63, 17, 383, 200, 383, 63, 1];
        for threshold in 1..=3 {
            let mut cold = plan;
            let routes = PrefillRoutes::sampled_with_order(&mut cold, &ids, threshold, None);
            let prefix = routes.prefix.unwrap();
            assert_eq!(prefix, [4, 3, 0][threshold - 1]);
            assert!(cold[..prefix].is_sorted());
            assert!(cold[prefix..].is_sorted());
            for batch in [1, 2, 12, 32] {
                let mut done = 0;
                while done < prefix {
                    let n = routes.batch_size(done, batch);
                    assert!((1..=batch).contains(&n));
                    done += n;
                }
                assert_eq!(done, prefix);
            }
            // The exact route may arrive before, at, or after the boundary.
            for done in 0..=cold.len() {
                let mut reordered = plan.to_vec();
                let r = PrefillRoutes::sampled_with_order(&mut reordered, &ids, threshold, None);
                assert_eq!(r.prune(&mut reordered, done), None);
                r.publish(&[0, 63, 64, 92]);
                r.prune(&mut reordered, done).unwrap();
                assert_eq!(reordered[..done], cold[..done]);
                for e in plan {
                    let expected = cold[..done].contains(&e) || [0, 63, 64, 92].contains(&e);
                    assert_eq!(
                        reordered.iter().filter(|&&id| id == e).count(),
                        expected as usize
                    );
                }
            }
        }
    }

    #[test]
    fn confidence_prioritizes_only_the_predicted_prefix() {
        let ids = [63, 383, 64, 383, 120, 64, 63, 383, 17, 64, 383, 17];
        let plan = [0, 17, 63, 64, 87, 120, 383];
        for order in [None, Some(""), Some("unknown")] {
            let mut cold = plan;
            let routes = PrefillRoutes::sampled_with_order(&mut cold, &ids, 2, order);
            assert_eq!(routes.prefix, Some(4));
            assert_eq!(cold, [17, 63, 64, 383, 0, 87, 120]);
        }
        let mut cold = plan;
        cold.reverse();
        let order = Some("confidence");
        let routes = PrefillRoutes::sampled_with_order(&mut cold, &ids, 2, order);
        assert_eq!(routes.prefix, Some(4));
        assert_eq!(cold, [383, 64, 17, 63, 0, 87, 120]);
        assert_eq!(routes.batch_size(0, 2), 2);
        assert_eq!(routes.batch_size(3, 12), 1);
        assert_eq!(routes.batch_size(4, 12), 12);
        for (sample, threshold) in [(&ids[..], 0), (&[383, 384][..], 1)] {
            let mut cold = plan;
            let routes = PrefillRoutes::sampled_with_order(&mut cold, sample, threshold, order);
            assert_eq!(routes.prefix, None);
            assert_eq!(cold, plan);
        }
    }

    #[test]
    fn confidence_batches_preserve_filled_slots_and_all_exact_misses() {
        let plan: Vec<u32> = (0..EXPERTS as u32).filter(|e| e % 3 != 1).collect();
        let ids: Vec<u32> = plan
            .iter()
            .flat_map(|&e| (0..e % 7).map(move |_| e))
            .collect();
        let active: Vec<u32> = (0..EXPERTS as u32).rev().step_by(3).collect();
        for batch in [1, 12, 32] {
            // Simulate publication at each possible submission boundary, including
            // after a timeout has already allowed reads from the suffix.
            let mut issued = Vec::new();
            loop {
                let mut cold = plan.clone();
                let routes =
                    PrefillRoutes::sampled_with_order(&mut cold, &ids, 3, Some("confidence"));
                let mut bank = issued.clone();
                let publish_at = bank.len();
                let next = (publish_at + routes.batch_size(publish_at, batch)).min(cold.len());
                issued.extend_from_slice(&cold[publish_at..next]);
                routes.publish(&active);
                let skipped = routes.prune(&mut cold, publish_at).unwrap();
                assert_eq!(skipped + cold.len(), plan.len());
                assert_eq!(bank, cold[..publish_at]);
                for chunk in cold[publish_at..].chunks(batch) {
                    bank.extend_from_slice(chunk);
                }
                // Both staging and promotion resolve the bank by expert ID.
                let mut pos = [usize::MAX; EXPERTS];
                for (slot, &e) in cold.iter().enumerate() {
                    assert_eq!(pos[e as usize], usize::MAX);
                    pos[e as usize] = slot;
                }
                for &e in &plan {
                    let slot = pos[e as usize];
                    if active.contains(&e) {
                        assert_eq!(bank.get(slot), Some(&e));
                    } else {
                        assert!(slot < publish_at || slot == usize::MAX);
                    }
                }
                if publish_at == plan.len() {
                    break;
                }
                assert!(next > publish_at);
            }
        }
    }

    #[test]
    fn suffix_wait_releases_on_publish_cancel_or_timeout() {
        for publish in [false, true] {
            let mut plan = vec![2, 7];
            let routes = PrefillRoutes::sampled(&mut plan, &[0], 1);
            std::thread::scope(|s| {
                let waiting = s.spawn(|| routes.wait_for_suffix(0, Duration::from_secs(5)));
                if publish {
                    routes.publish(&[7]);
                } else {
                    routes.release();
                }
                assert!(waiting.join().unwrap() < Duration::from_secs(5));
            });
            assert_eq!(routes.prune(&mut plan, 0), publish.then_some(1));
        }

        let mut plan = vec![2, 7];
        let routes = PrefillRoutes::sampled(&mut plan, &[0], 1);
        routes.wait_for_suffix(0, Duration::ZERO);
        assert_eq!(routes.prune(&mut plan, 0), None);
        assert_eq!(routes.batch_size(0, 12), 12);
        assert_eq!(plan, [2, 7]);
        routes.publish(&[384]);
        assert!(*routes.released.lock().unwrap());
        assert_eq!(routes.prune(&mut plan, 0), None);
    }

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
