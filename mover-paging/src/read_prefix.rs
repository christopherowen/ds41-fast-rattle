//! Interrupted expert reads in the proxy's registered buffers.
//! The byte layout is W1, W3, and the aligned covering read for W2, including its padding.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadPrefix {
    pub layer: usize,
    pub eid: u32,
    pub completed: usize,
}

impl ReadPrefix {
    /// A new prediction may overwrite the buffer. Demand for a different expert uses
    /// separate storage, leaving this prefix available for the next layer.
    pub fn take_matching(pending: &mut Option<Self>, layer: usize, eid: u32) -> usize {
        pending
            .take_if(|p| (p.layer, p.eid) == (layer, eid))
            .map_or(0, |p| p.completed)
    }

    pub fn next_target(&self, current: usize) -> Option<(usize, u32)> {
        (current < self.layer && self.layer - current <= 3).then_some((self.layer, self.eid))
    }
}

/// The optional W1/W3 lane partitions the eight registered demand slots.
/// The first four hold ordinary demand. A prefix in the last four stays in
/// place through its suffix read and DMA. Only the proxy touches the slots,
/// and a subsequent prediction starts after the demand stream has drained.
pub const UP_SLOTS: usize = 4;

#[derive(Default)]
pub struct UpSlots {
    valid: [Option<ReadPrefix>; UP_SLOTS],
    oldest: usize,
}

impl UpSlots {
    /// A hit consumes the matching key. No other demand in this batch can
    /// claim the same storage, even for duplicate expert IDs.
    pub fn take(&mut self, layer: usize, eid: u32) -> Option<(usize, usize)> {
        self.valid.iter_mut().enumerate().find_map(|(slot, p)| {
            let completed = ReadPrefix::take_matching(p, layer, eid);
            (completed > 0).then_some((UP_SLOTS + slot, completed))
        })
    }

    /// Invalidate the old key before writing anything, even on errors.
    pub fn start(&mut self, layer: usize, eid: u32) -> (usize, usize) {
        if let Some(hit) = self.take(layer, eid) {
            return hit;
        }
        let slot = (0..UP_SLOTS)
            .map(|i| (self.oldest + i) % UP_SLOTS)
            .find(|&i| self.valid[i].is_none())
            .unwrap_or(self.oldest);
        self.valid[slot] = None;
        self.oldest = (slot + 1) % UP_SLOTS;
        (UP_SLOTS + slot, 0)
    }

    /// Publish only after all reads for this prefix have completed and
    /// returned their full lengths. Unrelated demand cannot discard it.
    pub fn save(&mut self, physical: usize, prefix: ReadPrefix) {
        if prefix.completed > 0 {
            self.valid[physical - UP_SLOTS] = Some(prefix);
        }
    }
}

/// Offset of the first unread byte relative to this plane, including the case
/// where the entire plane has already completed and will receive no CQE.
pub fn plane_prefix_skip(completed: usize, start: usize, len: usize) -> usize {
    completed.saturating_sub(start).min(len)
}

/// A large registered read still yields only one CQE. The early W13
/// publisher polls during W2 completions, so retain its finer W2 cadence.
pub fn demand_read_bytes(large: bool, polling_w2: bool, remaining: usize, mdts: usize) -> usize {
    let limit = if large && !polling_w2 {
        0x7fff_f000
    } else {
        mdts
    };
    remaining.min(limit)
}

/// Approximate device commands, including every 128 KiB split of a large
/// request. The proxy drains outstanding lookahead before this batch.
pub fn irq_padding(commands: usize) -> usize {
    (8 - commands % 8) % 8
}

/// The completion tag always names the original (slot, plane). Only the
/// submission order changes, so W2 for the first miss need not delay W1/W3
/// for later misses when the GPU can consume the up projection separately.
pub fn demand_planes(slots: usize, early_w13: bool) -> impl Iterator<Item = (usize, usize)> {
    (0..slots * 3).map(move |index| {
        if !early_w13 {
            (index / 3, index % 3)
        } else if index < slots * 2 {
            (index / 2, index % 2)
        } else {
            (index - slots * 2, 2)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn up_slot_handoffs_are_disjoint_across_mixed_demand_and_interruption() {
        let mut up = UpSlots::default();
        for turn in 0..100 {
            for e in 0..4 {
                let (slot, old) = up.start(turn, e);
                assert!((4..8).contains(&slot));
                assert_eq!(old, 0);
                up.save(
                    slot,
                    ReadPrefix {
                        layer: turn,
                        eid: e,
                        completed: (e as usize + 1) * 4096,
                    },
                );
            }
            let mut seen = [false; 8];
            for e in [3, 0, 2, 1] {
                assert_eq!(up.take(turn + 1, e), None);
                let (slot, count) = up.take(turn, e).unwrap();
                assert!(slot >= 4 && !seen[slot]);
                seen[slot] = true;
                assert_eq!(count, (e as usize + 1) * 4096);
                assert_eq!(up.take(turn, e), None);
            }
        }
    }

    #[test]
    fn up_slot_replacement_and_aborted_reads_never_relabel_stale_bytes() {
        let mut up = UpSlots::default();
        for eid in 0..5 {
            let (slot, old) = up.start(19, eid);
            assert_eq!(old, 0);
            up.save(
                slot,
                ReadPrefix {
                    layer: 19,
                    eid,
                    completed: 4096,
                },
            );
        }
        assert!(up.take(19, 0).is_none());
        let (slot, old) = up.start(19, 4);
        assert_eq!(old, 4096);
        assert!(up.take(19, 4).is_none());
        up.save(
            slot,
            ReadPrefix {
                layer: 19,
                eid: 4,
                completed: 8192,
            },
        );
        assert_eq!(up.start(19, 4), (slot, 8192));
        // A failed read after start does not call save.
        assert_eq!(up.start(19, 4), (slot, 0));
    }

    #[test]
    fn larger_sqe_keeps_device_padding_and_every_suffix() {
        const MDTS: usize = 128 * 1024;
        const W: usize = 2_949_120;
        for extra in [0, 4096] {
            for prefix in (0..3 * W + extra).step_by(4096) {
                let plan = |large, early| {
                    let (mut sqes, mut commands, mut bytes) = (0, 0, 0);
                    for plane in 0..3 {
                        let size = W + if plane == 2 { extra } else { 0 };
                        let mut off = plane_prefix_skip(prefix, plane * W, size);
                        while off < size {
                            let n = demand_read_bytes(large, early && plane == 2, size - off, MDTS);
                            assert!(n != 0 && n.is_multiple_of(4096));
                            if early && plane == 2 {
                                assert!(n <= MDTS);
                            }
                            commands += n.div_ceil(MDTS);
                            sqes += 1;
                            bytes += n;
                            off += n;
                        }
                        assert_eq!(off, size);
                    }
                    assert_eq!(prefix + bytes, 3 * W + extra);
                    let pads = irq_padding(commands);
                    assert_eq!((commands + pads) % 8, 0);
                    (sqes + pads, commands, pads)
                };
                let old = plan(false, false);
                for early in [false, true] {
                    let new = plan(true, early);
                    assert_eq!((new.1, new.2), (old.1, old.2));
                    assert!(new.0 <= old.0);
                }
                if prefix == 0 {
                    assert_eq!(old, (72, 69, 3));
                    assert_eq!(plan(true, false), (6, 69, 3));
                }
            }
        }
    }

    #[test]
    fn early_up_reads_permute_the_same_planes_ahead_of_every_w2() {
        for n in 0..=8 {
            let ordinary: Vec<_> = demand_planes(n, false).collect();
            let mut early: Vec<_> = demand_planes(n, true).collect();
            assert_eq!(
                ordinary,
                (0..n)
                    .flat_map(|i| [(i, 0), (i, 1), (i, 2)])
                    .collect::<Vec<_>>()
            );
            assert!(early[..n * 2].iter().all(|&(_, plane)| plane < 2));
            assert!(early[n * 2..].iter().all(|&(_, plane)| plane == 2));
            early.sort_unstable();
            assert_eq!(ordinary, early);
        }
    }

    #[test]
    fn unrelated_demand_preserves_prefix_and_exact_demand_consumes_it_once() {
        let prefix = ReadPrefix {
            layer: 14,
            eid: 383,
            completed: 512 * 1024,
        };
        let mut pending = Some(prefix);
        for current in 0..40 {
            assert_eq!(
                prefix.next_target(current).is_some(),
                (11..14).contains(&current)
            );
        }
        assert_eq!(ReadPrefix::take_matching(&mut pending, 13, 383), 0);
        assert_eq!(ReadPrefix::take_matching(&mut pending, 14, 0), 0);
        assert_eq!(
            ReadPrefix::take_matching(&mut pending, 14, 383),
            prefix.completed
        );
        assert_eq!(ReadPrefix::take_matching(&mut pending, 14, 383), 0);
    }

    #[test]
    fn interruption_at_every_page_never_skips_a_missing_byte() {
        for w in [1152 * 2560, 2304 * 2560] {
            for w2 in [w, w + 4096] {
                let total = 2 * w + w2;
                for completed in (0..=total).step_by(4096) {
                    let mut next = completed;
                    for (start, len) in [(0, w), (w, w), (2 * w, w2)] {
                        let skip = plane_prefix_skip(completed, start, len);
                        assert_eq!(skip % 4096, 0);
                        assert!(skip <= len);
                        if skip < len {
                            assert_eq!(start + skip, next);
                            next += len - skip;
                        }
                    }
                    assert_eq!(next, total);
                }
            }
        }
    }

    #[test]
    fn resumed_lookahead_and_demand_reconstruct_misaligned_w2() {
        // Simulate a scale gap and a W2 plane starting inside a page.
        const W: usize = 5 * 4096;
        const GAP: usize = 4096 + 576;
        let file: Vec<u8> = (0..3 * W + 8192).map(|i| (i % 251) as u8).collect();
        let mut bank = vec![0; 3 * W + 4096];
        for completed in (0..bank.len()).step_by(4096) {
            bank.fill(0);
            for (disk, offset, len) in [(0, 0, 2 * W), (2 * W + 4096, 2 * W, W + 4096)] {
                let n = plane_prefix_skip(completed, offset, len);
                bank[offset..offset + n].copy_from_slice(&file[disk..disk + n]);
            }
            for (disk, offset, len) in [(0, 0, W), (W, W, W), (2 * W + 4096, 2 * W, W + 4096)] {
                let skip = plane_prefix_skip(completed, offset, len);
                bank[offset + skip..offset + len].copy_from_slice(&file[disk + skip..disk + len]);
            }
            assert_eq!(bank[..2 * W], file[..2 * W]);
            assert_eq!(
                bank[2 * W + 576..3 * W + 576],
                file[2 * W + GAP..3 * W + GAP]
            );
        }
    }
}
