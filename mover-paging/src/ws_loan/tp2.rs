//! Pure address arithmetic for TP2 loans. A slot contains three FP4 matrices.
//! Scales stay resident on the device and never enter these regions.

use super::{HEAD_ROWS, SLOT_ALIGN, slots_in, tail_of};

pub const PLANE: usize = 1152 * 5120 / 2;
const TRIPLE: u64 = 3 * PLANE as u64;

/// One physical allocation. Pack each independently, so even the last W2
/// lies within the same buffer as W1. Preserve the leading 640+16 rows.
pub fn tail_slots(base: u64, bytes: usize, row_bytes: usize) -> Option<Vec<[u64; 3]>> {
    if base == 0 || row_bytes == 0 || !bytes.is_multiple_of(row_bytes) {
        return None;
    }
    base.checked_add(bytes as u64)?;
    let rows = (bytes / row_bytes) as u64;
    let Some(tail) = tail_of(base, rows, row_bytes as u64, HEAD_ROWS) else {
        return Some(Vec::new());
    };
    let region = slots_in(tail.begin, tail.end, TRIPLE);
    let mut slots = Vec::new();
    slots.try_reserve_exact(region.slots as usize).ok()?;
    for slot in 0..u64::from(region.slots) {
        let w1 = region.first + slot * TRIPLE;
        let w3 = w1 + PLANE as u64;
        let w2 = w3 + PLANE as u64;
        debug_assert!(
            w1 >= tail.begin && w1.is_multiple_of(SLOT_ALIGN) && w2 + PLANE as u64 <= tail.end
        );
        slots.push([w1, w3, w2]);
    }
    Some(slots)
}

/// TP2's Rows::shared uses widely spaced regions even for a single token.
/// Keep the complete long-context score buffers, every decode/draft head,
/// both sides of the fused Q+KV write, and all three flash-decode splits.
/// Return no loans if this allocation uses a different pitch or shape.
pub fn shared_slots(base: u64, bytes: usize, rows: usize) -> Option<Vec<[u64; 3]>> {
    use super::{PAD_ROWS, Span, gaps};
    const ROW: u64 = 50944;
    const SCORES: u64 = 72 << 20;
    const KEEP: u64 = (HEAD_ROWS + PAD_ROWS) as u64;
    const SPLITS: u64 = 48 * 32 * 3 * (2048 + 8);
    let rows = rows as u64;
    if base == 0 || rows.checked_mul(ROW)?.checked_add(SCORES)? != bytes as u64 {
        return None;
    }
    base.checked_add(bytes as u64)?;
    if rows <= KEEP {
        return Some(Vec::new());
    }
    let head = |at, width| Span {
        begin: rows * at,
        end: rows * at + KEEP * width,
    };
    let keep = vec![
        head(0, 32768),     // Q / Engram / shared FFN
        head(16384, 32768), // draft results
        head(20480, 20480), // at most 48 * 6 routed expert contributions
        head(32768, 8192),  // joined heads, including draft BF16
        head(36864, 2560),  // queries
        Span {
            begin: rows * 39424 - KEEP * 2560,
            end: rows * 39424 + KEEP * 1024,
        },
        Span {
            begin: rows * 40448,
            end: rows * 40448 + SPLITS.max(KEEP * 8192),
        },
        head(42496, 2048), // entry weights
        head(44544, 1024), // pooled entries
        head(48640, 2176), // coded index queries
        head(50816, 128),  // index counts
    ];
    let mut slots = Vec::new();
    for gap in gaps(rows * ROW, keep) {
        let region = slots_in(base + gap.begin, base + gap.end, TRIPLE);
        slots.try_reserve_exact(region.slots as usize).ok()?;
        for i in 0..u64::from(region.slots) {
            let w1 = region.first + i * TRIPLE;
            slots.push([w1, w1 + PLANE as u64, w1 + 2 * PLANE as u64]);
        }
    }
    Some(slots)
}

/// Fold consecutive slots into runs so ordinary accesses (including graph
/// replays) can be checked without a per-slot scan. Reject any overlap,
/// out-of-allocation address or non-contiguous matrix triple.
pub fn loan_runs(
    base: u64,
    bytes: usize,
    slots: &[[u64; 3]],
) -> Option<Vec<std::ops::Range<usize>>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    let limit = base.checked_add(bytes as u64)?;
    for &[w1, w3, w2] in slots {
        let end = w1.checked_add(TRIPLE)?;
        if w1 < base
            || !w1.is_multiple_of(SLOT_ALIGN)
            || end > limit
            || w3 != w1 + PLANE as u64
            || w2 != w3 + PLANE as u64
        {
            return None;
        }
        let next = (w1 - base) as usize..(end - base) as usize;
        if let Some(last) = runs.last_mut() {
            if last.end > next.start {
                return None;
            }
            if last.end == next.start {
                last.end = next.end;
                continue;
            }
        }
        runs.push(next);
    }
    Some(runs)
}

pub fn outside_loans(runs: &[std::ops::Range<usize>], from: usize, end: usize) -> bool {
    runs.iter().all(|r| end <= r.start || from >= r.end)
}

/// A logical loan pool is [row tails, staging prefix]. The transient
/// overflow suffix always belongs to staging, in its own physical indices.
#[derive(Clone, Copy)]
pub struct LoanPlane<'a> {
    pub tails: &'a [[u64; 3]],
    pub plane: usize,
    pub staging_base: u64,
    pub staging_slots: usize,
}

impl LoanPlane<'_> {
    /// Both the promotion destination and the eventual keep-hot source must
    /// resolve with this function. Also supports other TP widths without tails.
    pub fn address(self, index: usize, bytes: usize) -> Option<u64> {
        if self.plane >= 3 || bytes == 0 || (!self.tails.is_empty() && bytes != PLANE) {
            return None;
        }
        let address = if let Some(triple) = self.tails.get(index) {
            triple[self.plane]
        } else {
            let slot = index - self.tails.len();
            if slot >= self.staging_slots || self.staging_base == 0 {
                return None;
            }
            self.staging_base
                .checked_add(slot.checked_mul(bytes)? as u64)?
        };
        address.checked_add(bytes as u64)?;
        (address != 0 && address.is_multiple_of(16)).then_some(address)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ws_loan::PAD_ROWS;

    #[test]
    fn sparse_tp2_arena_leaves_decode_draft_and_long_context_live() {
        for rows in [48usize, 656, 660, 1028, 4100, 8196, 16388, 32772] {
            let bytes = 50944 * rows + (72 << 20);
            for offset in (0..4096).step_by(16) {
                let base = 0x1000_0000_0000 + offset;
                let triples = shared_slots(base, bytes, rows).unwrap();
                let runs = loan_runs(base, bytes, &triples).unwrap();
                let allowed = |at, n| outside_loans(&runs, at, at + n);
                assert!(allowed(0, 192 * 32 * 512 * 2));
                assert!(allowed(16384 * rows, 192 * 32 * 512 * 2));
                assert!(allowed(20480 * rows, 48 * 6 * 5120 * 4));
                assert!(allowed(32768 * rows, 192 * 4096 * 2));
                assert!(allowed(36864 * rows, 192 * 1280 * 2));
                assert!(allowed(39424 * rows, 192 * 512 * 2));
                assert!(allowed(39424 * rows - 48 * 1280 * 2, 48 * (1280 + 512) * 2));
                assert!(allowed(40448 * rows, 48 * 32 * 3 * 2056));
                assert!(allowed(42496 * rows, 48 * 512 * 4));
                assert!(allowed(44544 * rows, 48 * 512 * 2));
                assert!(allowed(48640 * rows, 48 * 32 * 68));
                assert!(allowed(50816 * rows, 48 * 32 * 4));
                assert!(allowed(50944 * rows, 72 << 20));
                assert_eq!(
                    runs.iter().map(|r| r.len()).sum::<usize>(),
                    triples.len() * 3 * PLANE
                );
                for run in &runs {
                    assert!(!allowed(run.start - 1, 2));
                    assert!(!allowed(run.end - 1, 2));
                    assert!(!allowed(0, run.end + 1));
                    assert!(allowed(run.start - 1, 1));
                    assert!(allowed(run.end, 1));
                }
            }
        }
    }

    #[test]
    fn tp2_extra_slots_preserve_staging_and_preexisting_addresses() {
        for (rows, shared, extra) in [(4100, 11, 16), (8196, 31, 48), (16388, 79, 123)] {
            let mut triples = shared_slots(1 << 32, rows * 50944 + (72 << 20), rows).unwrap();
            assert_eq!(triples.len(), shared);
            let tail_widths = [
                (4, 10240),
                (4, 10240),
                (1, 6912),
                (1, 2304),
                (1, 1536),
                (1, 2048),
                (1, 8192),
                (4, 2048),
                (4, 8192),
            ];
            for (i, (div, pitch)) in tail_widths.into_iter().enumerate() {
                let base = (i as u64 + 2) << 32;
                let bytes = rows / div * pitch;
                let slots = tail_slots(base, bytes, pitch).unwrap();
                let runs = loan_runs(base, bytes, &slots).unwrap();
                assert!(outside_loans(
                    &runs,
                    0,
                    ((HEAD_ROWS + PAD_ROWS) as usize * pitch).min(bytes)
                ));
                triples.extend(slots);
            }
            assert_eq!(triples.len(), extra);
            for plane in 0..3 {
                let bank = LoanPlane {
                    tails: &triples,
                    plane,
                    staging_base: 1 << 40,
                    staging_slots: 9,
                };
                for (i, triple) in triples.iter().enumerate() {
                    assert_eq!(bank.address(i, PLANE), Some(triple[plane]));
                }
                assert_eq!(bank.address(extra, PLANE), Some(1 << 40));
                assert_eq!(bank.address(extra + 9, PLANE), None);
            }
        }
    }

    #[test]
    fn tp2_sparse_loan_rejects_stale_pitches_overlap_and_overflow() {
        let n = 8196;
        let bytes = n * 50944 + (72 << 20);
        for base in [0, u64::MAX - 4096] {
            assert!(shared_slots(base, bytes, n).is_none());
        }
        let base = 1 << 32;
        assert!(shared_slots(base, bytes + 1, n).is_none());
        assert!(shared_slots(base, bytes, n + 1).is_none());
        assert!(shared_slots(base, bytes, usize::MAX).is_none());
        let mut triples = shared_slots(base, bytes, n).unwrap();
        assert!(loan_runs(base, 4096, &triples).is_none());
        triples.swap(0, 1);
        assert!(loan_runs(base, bytes, &triples).is_none());
        triples[0] = triples[1];
        assert!(loan_runs(base, bytes, &triples).is_none());
        triples[0][2] -= 1;
        assert!(loan_runs(base, bytes, &triples[..1]).is_none());
    }

    #[test]
    fn five_allocations_are_disjoint_and_protected_at_every_page_offset() {
        let keep = (HEAD_ROWS + PAD_ROWS) as usize;
        for row_bytes in [40_960, 10_240, 20_480, 16_384] {
            for rows in [
                0,
                48,
                640,
                keep,
                keep + 1,
                1028,
                4096,
                4100,
                8196,
                16388,
                16396,
                32772,
            ] {
                for offset in (0..4096).step_by(16) {
                    let base = 0x1_0000_0000 + offset;
                    let end = base + (rows * row_bytes) as u64;
                    let mut frontier = base + (keep * row_bytes) as u64;
                    let slots = tail_slots(base, rows * row_bytes, row_bytes).unwrap();
                    assert_eq!(
                        slots.len() as u64,
                        end.saturating_sub(frontier.next_multiple_of(4096)) / TRIPLE
                    );
                    for addr in slots.iter().flatten() {
                        assert!(addr.is_multiple_of(4096) && *addr >= frontier);
                        frontier = addr + PLANE as u64;
                        assert!(frontier <= end);
                    }
                }
            }
        }
        for (rows, count) in [(4100, 46), (8196, 106), (16388, 227)] {
            let widths = [40960, 40960, 10240, 20480, 16384];
            let mut slots = Vec::new();
            for (i, width) in widths.into_iter().enumerate() {
                let size = (rows + if i == 1 { 8 } else { 0 }) * width;
                slots.extend(tail_slots((i as u64 + 1) << 32, size, width).unwrap());
            }
            assert_eq!(slots.len(), count);
        }
    }

    #[test]
    fn loan_and_transient_staging_are_disjoint_across_budget_changes() {
        let slots = tail_slots(1 << 32, 16388 * 40960, 40960).unwrap();
        for n in [0, 1, slots.len()] {
            for stage in 0..=192 {
                for suffix in [0, 128.min(stage)] {
                    for plane in 0..3 {
                        let base = (8 + plane as u64) << 32;
                        let bank = LoanPlane {
                            tails: &slots[..n],
                            plane,
                            staging_base: base,
                            staging_slots: stage - suffix,
                        };
                        for index in 0..n + stage - suffix {
                            let address = bank.address(index, PLANE).unwrap();
                            if index < n {
                                assert_eq!(address, slots[index][plane]);
                            } else {
                                assert_eq!(address, base + ((index - n) * PLANE) as u64);
                                assert!(
                                    address + PLANE as u64
                                        <= base + ((stage - suffix) * PLANE) as u64
                                );
                            }
                        }
                        assert!(bank.address(n + stage - suffix, PLANE).is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_addresses_and_mismatched_strides_fail_closed() {
        assert!(tail_slots(0, 0, 40960).is_none());
        assert!(tail_slots(u64::MAX - 4095, 4096, 4096).is_none());
        assert!(tail_slots(0x1000, 8193, 8192).is_none());
        let bank = LoanPlane {
            tails: &[[4096, 0, 1]],
            plane: 0,
            staging_base: u64::MAX - 15,
            staging_slots: 2,
        };
        assert!(bank.address(0, PLANE / 2).is_none());
        assert!(bank.address(1, PLANE).is_none());
        assert!(bank.address(2, PLANE).is_none());
        for plane in [1, 2, 3] {
            assert!(LoanPlane { plane, ..bank }.address(0, PLANE).is_none());
        }
    }
}
