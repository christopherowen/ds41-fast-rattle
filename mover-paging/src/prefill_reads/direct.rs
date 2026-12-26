//! Host plans for reading a completed prefill bank in place.
use crate::EXPERTS;

/// Reject stale slots beyond the completed prefix, even if the allocation
/// is bigger. Unused guesses may be interleaved with exact expert reads.
/// The caller passes the exact IDs in physical order from staging_order.
pub fn exact_slots(
    positions: &[usize; EXPERTS],
    ids: &[u32],
    capacity: usize,
) -> Option<Vec<(u32, usize)>> {
    let done = positions.iter().filter(|&&at| at != usize::MAX).count();
    if ids.is_empty() || done > capacity || ids.len() > done {
        return None;
    }
    let mut seen = [false; EXPERTS];
    for &at in positions.iter().filter(|&&at| at != usize::MAX) {
        if at >= done || std::mem::replace(&mut seen[at], true) {
            return None;
        }
    }
    let mut slots = Vec::with_capacity(ids.len());
    for &id in ids {
        let &at = positions.get(id as usize)?;
        if at >= done || slots.last().is_some_and(|&(_, last)| last >= at) {
            return None;
        }
        slots.push((id, at));
    }
    Some(slots)
}

/// The seed planner and a bank that must recycle its storage before that
/// planner runs must agree on the same prefix. Pairs are (uses, expert).
pub fn retain_seeds(candidates: &mut Vec<(u32, u32)>, limit: usize) {
    candidates.sort_unstable_by_key(|&(uses, id)| (std::cmp::Reverse(uses), id));
    candidates.truncate(limit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_prefix_can_contain_unused_guesses() {
        for n in 1..=EXPERTS {
            let mut pos = [usize::MAX; EXPERTS];
            let mut ids = Vec::new();
            for slot in 0..n {
                let id = (slot * 73 + 13) % EXPERTS;
                pos[id] = slot;
                if slot % 3 == 0 {
                    ids.push(id as u32);
                }
            }
            let slots = exact_slots(&pos, &ids, EXPERTS).unwrap();
            assert!(
                slots
                    .iter()
                    .enumerate()
                    .all(|(i, &(e, s))| e == ids[i] && s == i * 3)
            );
            assert!(exact_slots(&pos, &ids, n - 1).is_none());
            ids.push(ids[0]);
            assert!(exact_slots(&pos, &ids, n).is_none());
        }
    }

    #[test]
    fn malformed_banks_are_rejected_before_publication() {
        let mut pos = [usize::MAX; EXPERTS];
        pos[5] = 1;
        assert!(exact_slots(&pos, &[5], EXPERTS).is_none());
        pos[4] = 1;
        assert!(exact_slots(&pos, &[5], EXPERTS).is_none());
        pos[4] = 0;
        for ids in [&[][..], &[5, 4], &[4, 4], &[3], &[384]] {
            assert!(exact_slots(&pos, ids, EXPERTS).is_none());
        }
    }

    #[test]
    fn waiting_for_repeat_can_only_drop_trailing_candidates() {
        let candidates: Vec<_> = (0..EXPERTS as u32)
            .rev()
            .map(|id| (1 + id % 7, id))
            .collect();
        for limit in 0..=EXPERTS {
            let mut all = candidates.clone();
            let mut repeated: Vec<_> = candidates.iter().copied().filter(|&(n, _)| n > 1).collect();
            retain_seeds(&mut all, limit);
            retain_seeds(&mut repeated, limit);
            assert!(all.starts_with(&repeated));
            assert!(
                all.windows(2)
                    .all(|p| p[0].0 > p[1].0 || p[0].0 == p[1].0 && p[0].1 < p[1].1)
            );
        }
    }
}
