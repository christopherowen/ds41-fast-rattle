//! Partition one routed layer into a speculative first bank and exact continuations.
//! Slot numbers increase across all banks. Only the final merged table is used by W2.
use crate::{ENCODER_LAYERS, EXPERTS};

/// The two banks together use 675 MiB at TP2. Each holds five 8-expert refills.
pub const BANK: usize = 40;

pub const fn eligible(tp2: bool, enabled: bool, layer: usize, rows: usize) -> bool {
    tp2 && enabled && layer < ENCODER_LAYERS && rows >= 4096
}

#[derive(Debug)]
pub struct Plan {
    /// Indices into the first bank, skipping unused speculative reads.
    pub first: Vec<usize>,
    /// The exact remaining reads, in CSR order.
    pub rest: Vec<u32>,
    /// All IDs in slot order. An unused guessed ID can only enter if a second
    /// chunk is expected and the entire nonresident set fits in staging.
    pub slots: Vec<u32>,
    pub mask: [bool; EXPERTS],
}

impl Plan {
    pub fn new(exact: &[u32], first_bank: &[u32], nonresident: &[u32], capacity: usize, paired: bool) -> Option<Self> {
        if exact.is_empty() || first_bank.len() > BANK || exact.len() > capacity {
            return None;
        }
        let mut cold = [false; EXPERTS];
        for &eid in nonresident {
            if std::mem::replace(cold.get_mut(eid as usize)?, true) {
                return None;
            }
        }
        let mut mask = [false; EXPERTS];
        for &eid in exact {
            if !*cold.get(eid as usize)? || std::mem::replace(&mut mask[eid as usize], true) {
                return None;
            }
        }
        let mut first = Vec::with_capacity(first_bank.len());
        let mut slots = Vec::with_capacity(nonresident.len());
        let mut read = [false; EXPERTS];
        for (i, &eid) in first_bank.iter().enumerate() {
            if !*cold.get(eid as usize)? || std::mem::replace(&mut read[eid as usize], true) {
                return None;
            }
            if mask[eid as usize] || (paired && nonresident.len() <= capacity) {
                first.push(i);
                slots.push(eid);
            }
        }
        let rest: Vec<_> = exact.iter().copied().filter(|&eid| !read[eid as usize]).collect();
        slots.extend_from_slice(&rest);
        (slots.len() <= capacity).then_some(Self {
            first,
            rest,
            slots,
            mask,
        })
    }

    pub fn task_mask(&self, ids: &[u32]) -> [bool; EXPERTS] {
        let mut active = [false; EXPERTS];
        for &eid in ids {
            active[eid as usize] = self.mask[eid as usize];
        }
        active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_never_compute_an_unused_guess_or_repeat_an_expert() {
        let all: Vec<_> = (0..EXPERTS as u32).map(|i| (i * 137 + 41) % EXPERTS as u32).collect();
        for count in [1, 7, 8, 39, 40, 41, 79, 80, 81, 147, 192, 384] {
            let cold = &all[..count];
            for n in 0..=count.min(BANK) {
                for stride in [1, 2, 3, 11, 47] {
                    let exact: Vec<_> = cold.iter().rev().step_by(stride).copied().collect();
                    for paired in [false, true] {
                        for cap in [count, exact.len()] {
                            let bank = &cold[..n];
                            let plan = Plan::new(&exact, bank, cold, cap, paired).unwrap();
                            let first = plan.first.len();
                            assert!(plan.slots.len() <= cap);
                            assert_eq!(
                                plan.first.iter().map(|&i| bank[i]).collect::<Vec<_>>(),
                                plan.slots[..first]
                            );
                            assert_eq!(plan.rest, plan.slots[first..]);
                            assert!(plan.rest.iter().all(|id| !bank.contains(id)));
                            let mut times = [0usize; EXPERTS];
                            let mut staged = [false; EXPERTS];
                            for ids in std::iter::once(&plan.slots[..first]).chain(plan.rest.chunks(BANK)) {
                                let mask = plan.task_mask(ids);
                                for &id in ids {
                                    assert!(!std::mem::replace(&mut staged[id as usize], true));
                                    times[id as usize] += usize::from(mask[id as usize]);
                                }
                            }
                            assert_eq!(times.iter().sum::<usize>(), exact.len());
                            assert!(exact.iter().all(|&id| times[id as usize] == 1));
                            if !paired || cap < count {
                                assert_eq!(plan.slots.len(), exact.len());
                            } else {
                                assert!(bank.iter().all(|&id| staged[id as usize]));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stale_or_duplicate_orders_fail_before_upload() {
        for (exact, first, cold, cap) in [
            (vec![1], vec![1], vec![], 1),
            (vec![1], vec![2], vec![1], 1),
            (vec![1], vec![1, 1], vec![1], 1),
            (vec![1, 1], vec![], vec![1], 2),
            (vec![1], vec![1], vec![1, 1], 2),
            (vec![1], vec![384], vec![1], 1),
            (vec![1, 2], vec![1], vec![1, 2], 1),
            (vec![1], (0..41).collect(), (0..41).collect(), 41),
        ] {
            assert!(Plan::new(&exact, &first, &cold, cap, true).is_none());
        }
    }

    #[test]
    fn small_and_trimmed_layers_preserve_the_single_read_path() {
        assert!(eligible(true, true, 19, 4096));
        assert!(!eligible(true, true, 19, 4095));
        assert!(!eligible(true, true, 20, 16_384));
        assert!(!eligible(true, false, 0, 16_384));
        assert!(!eligible(false, true, 0, 16_384));
    }
}
