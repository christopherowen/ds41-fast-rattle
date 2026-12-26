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
        debug_assert!(w1 >= tail.begin && w1.is_multiple_of(SLOT_ALIGN) && w2 + PLANE as u64 <= tail.end);
        slots.push([w1, w3, w2]);
    }
    Some(slots)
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
            self.staging_base.checked_add(slot.checked_mul(bytes)? as u64)?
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
    fn five_allocations_are_disjoint_and_protected_at_every_page_offset() {
        let keep = (HEAD_ROWS + PAD_ROWS) as usize;
        for row_bytes in [40_960, 10_240, 20_480, 16_384] {
            for rows in [0, 48, 640, keep, keep + 1, 1028, 4096, 4100, 8196, 16388, 16396, 32772] {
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
                                assert!(address + PLANE as u64 <= base + ((stage - suffix) * PLANE) as u64);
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
