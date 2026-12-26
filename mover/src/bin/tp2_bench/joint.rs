//! One per greedy TP2 request. Only the lead rank reads probabilities or
//! changes the renewal state. Both ranks apply the same neural launch cap.
use super::{Drafts, SpecMode};
use mover_exec::tree::TreeBranch;
use mover_exec::tree::joint::{Level, MAX_K, MAX_ROWS, Plan, Renewal};

pub(super) fn eligible(mode: SpecMode, fixed: bool, concurrency: usize, k: u32) -> bool {
    mode != SpecMode::Pld && !fixed && concurrency == 1 && k > 0
}

#[derive(Default)]
pub(super) struct Session {
    renewal: Renewal,
    pending: Option<Plan>,
}

impl Session {
    /// Only neural launch depth is capped. PLD, standalone SAM and fixed
    /// requests keep their original limits.
    pub(super) fn cap(limit: u32) -> u32 {
        limit.min(MAX_K as u32)
    }

    pub(super) fn cut(
        &mut self,
        drafts: &Drafts,
        cold: u32,
        pos: u32,
        max_rows: usize,
        tree: bool,
    ) -> (Vec<u32>, Option<TreeBranch>) {
        let rows = max_rows.min(MAX_ROWS);
        let mut primary: Vec<_> = drafts
            .tokens
            .iter()
            .take_while(|t| t.is_some())
            .flatten()
            .take(MAX_K.min(rows.saturating_sub(1)))
            .copied()
            .collect();
        let prob = |v: Option<&u32>| v.map_or(f32::NAN, |&bits| f32::from_bits(bits));
        let levels: [Level; MAX_K] = std::array::from_fn(|d| {
            let second = drafts.other.get(2 * d);
            Level {
                confidence: prob(drafts.sure.get(d)),
                p1: prob(drafts.seen.get(d)),
                p2: prob(second.map(|g| &g.chance)),
                sibling_ok: second.and_then(|g| g.token).is_some_and(|id| {
                    id < mover_exec::topology::VOCABULARY && primary.get(d).is_some_and(|&t| t != id)
                }),
            }
        });
        self.pending = self.renewal.plan(&levels[..primary.len()], cold, pos, rows, tree);
        let Some(plan) = self.pending else {
            return (primary, None);
        };
        primary.truncate(plan.k);
        let branch = plan.fork_at.map(|d| TreeBranch {
            fork_at: d,
            tokens: vec![drafts.other[2 * d].token.expect("validated neural sibling")],
        });
        (primary, branch)
    }

    pub(super) fn finish(&mut self, primary: usize, rows: usize, emitted: usize, terminal: bool) {
        if let Some(plan) = self.pending.take() {
            self.renewal
                .observe(plan, primary, rows - 1 - primary, emitted, terminal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mover::orders::Guess;
    use mover_exec::tree::{MultiForkTree, verify_multi_fork_greedy};

    fn draft() -> Drafts {
        let mut raw = Drafts {
            tokens: (10..15).map(Some).collect(),
            sure: vec![0.65f32.to_bits(); 5],
            seen: vec![0.51f32.to_bits(); 5],
            ..Drafts::default()
        };
        for depth in 0..5 {
            raw.other.push(Guess {
                token: Some(20 + depth),
                chance: 0.47f32.to_bits(),
            });
            raw.other.push(Guess {
                token: Some(30 + depth),
                chance: 0.02f32.to_bits(),
            });
        }
        raw
    }

    #[test]
    fn only_dynamic_neural_single_request_steps_are_eligible() {
        assert!(eligible(SpecMode::Dspark, false, 1, 8));
        assert!(eligible(SpecMode::Hybrid, false, 1, 1));
        assert!(!eligible(SpecMode::Pld, false, 1, 5));
        assert!(!eligible(SpecMode::Hybrid, true, 1, 5));
        assert!(!eligible(SpecMode::Hybrid, false, 2, 5));
        assert!(!eligible(SpecMode::Hybrid, false, 1, 0));
        assert_eq!(Session::cap(8), 5);
        assert_eq!(Session::cap(3), 3);
    }

    #[test]
    fn joint_prefers_second_token_and_emits_only_greedy_winners() {
        let mut s = Session::default();
        let mut raw = draft();
        raw.sure[0] = 0.97f32.to_bits();
        raw.seen[0] = 0.95f32.to_bits();
        raw.other[0].chance = 0.04f32.to_bits();
        let (primary, branch) = s.cut(&raw, 1311, 0, 8, true);
        assert_eq!(primary, [10, 11]);
        assert_eq!(
            branch,
            Some(TreeBranch {
                fork_at: 1,
                tokens: vec![21]
            })
        );
        let tree = MultiForkTree::new(primary, vec![branch.unwrap()], 8).unwrap();
        for (rows, tokens, fork) in [
            ([10, 11, 99, 40], vec![10, 11, 99], None),
            ([10, 21, 88, 40], vec![10, 21, 40], Some(0)),
            ([10, 31, 88, 40], vec![10, 31], None),
            ([42, 21, 88, 40], vec![42], None),
        ] {
            let outcome = verify_multi_fork_greedy(&tree, &rows.map(Some), None, 8);
            assert_eq!(outcome.tokens, tokens);
            assert_eq!(outcome.winning_branch, fork);
        }
    }

    #[test]
    fn no_fork_without_a_distinct_valid_sibling_and_room() {
        let mut s = Session::default();
        let mut raw = draft();
        assert_eq!(s.cut(&raw, 1311, 0, 8, false), (vec![10, 11], None));
        assert_eq!(s.cut(&raw, 1311, 0, 6, true), (vec![10, 11], None));
        // Rejecting a bad runner-up does not invalidate later depths.
        raw.other[0].token = None;
        assert_eq!(s.cut(&raw, 1311, 0, 8, true).1.unwrap().fork_at, 1);
        for second in raw.other.iter_mut().step_by(2).skip(1) {
            second.token = None;
        }
        for invalid in [None, Some(u32::MAX), Some(10)] {
            raw.other[0].token = invalid;
            assert_eq!(s.cut(&raw, 1311, 0, 8, true), (vec![10, 11], None));
        }
        raw.other.clear();
        assert_eq!(s.cut(&raw, 1311, 0, 8, true), (vec![10, 11, 12], None));
        raw.sure.clear();
        assert_eq!(s.cut(&raw, 1311, 0, 4, true), (vec![10, 11, 12], None));
        assert!(s.pending.is_none());
    }

    #[test]
    fn k0_updates_once_and_copies_do_not_change_the_joint_rate() {
        let mut s = Session::default();
        assert_eq!(s.cut(&draft(), 32768, 0, 8, true), (vec![], None));
        let initial = s.renewal.hurdle_tps();
        s.finish(0, 1, 1, false);
        let after = s.renewal.hurdle_tps();
        assert!(after < initial);
        s.finish(3, 4, 4, false);
        assert_eq!(s.renewal.hurdle_tps(), after);
    }
}
