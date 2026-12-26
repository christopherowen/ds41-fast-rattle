//! Quick's answer includes the token from prefill. The decode cap counts only
//! subsequent outputs, including the first EOS if the verifier emits one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    Fixed,
    Eos,
}

impl Policy {
    pub(super) fn for_case(enabled: bool, measured_prompt: bool) -> Self {
        if enabled && measured_prompt {
            Self::Eos
        } else {
            Self::Fixed
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Eos => "eos",
        }
    }

    pub(super) fn eos(self) -> Option<u32> {
        match self {
            Self::Fixed => None,
            Self::Eos => Some(1), // ds41-fast v0.19.0 front/src/main.rs EOS_TOKEN_ID
        }
    }

    pub(super) fn active(self, last: u32, emitted: usize, limit: usize) -> bool {
        emitted < limit && self.eos() != Some(last)
    }
}

#[cfg(test)]
mod tests {
    use super::Policy;
    use mover_exec::spec::verify_speculative_greedy;
    use mover_exec::tree::{MultiForkTree, TreeBranch, verify_multi_fork_greedy};

    #[test]
    fn k0_stops_at_prefill_or_first_decode_eos_and_respects_the_cap() {
        let generate = |policy: Policy, first, cap| {
            let mut output = vec![first];
            for tok in [9, 1, 4] {
                if !policy.active(*output.last().unwrap(), output.len() - 1, cap) {
                    break;
                }
                output.push(tok);
            }
            output
        };
        assert_eq!(generate(Policy::Eos, 1, 3), [1]);
        assert_eq!(generate(Policy::Eos, 2, 3), [2, 9, 1]);
        assert_eq!(generate(Policy::Eos, 2, 1), [2, 9]);
        assert_eq!(generate(Policy::Fixed, 1, 3), [1, 9, 1, 4]);
        assert_eq!(Policy::for_case(true, false).label(), "fixed"); // golden
        assert_eq!(Policy::for_case(true, true).label(), "eos");
        assert_eq!(Policy::for_case(false, true), Policy::Fixed);
    }

    #[test]
    fn speculative_eos_discards_the_suffix_even_on_a_draft_match() {
        let policy = Policy::for_case(true, true);
        for drafts in [[7, 1], [7, 9]] {
            let outcome = verify_speculative_greedy(&drafts, &[Some(7), Some(1), None], 2, policy.eos(), 3).unwrap();
            assert_eq!(outcome.emitted, [7, 1]);
            assert_eq!((outcome.accepted_drafts, outcome.kept_rows), (1, 2));
            assert!(!policy.active(outcome.emitted[1], 2, 3));
        }
        // A draft proposing EOS cannot stop a correction or a rejected suffix.
        let outcome = verify_speculative_greedy(&[1], &[Some(7), Some(1)], 1, policy.eos(), 3).unwrap();
        assert_eq!(outcome.emitted, [7]);
        assert!(policy.active(7, 1, 3));
    }

    #[test]
    fn branch_eos_uses_only_the_winning_prefix() {
        let tree = MultiForkTree::new(
            vec![2],
            vec![TreeBranch {
                fork_at: 0,
                tokens: vec![3, 1],
            }],
            4,
        )
        .unwrap();
        let outcome = verify_multi_fork_greedy(&tree, &[Some(3), None, Some(1), None], Policy::Eos.eos(), 4);
        assert_eq!(outcome.tokens, [3, 1]);
        assert_eq!((outcome.winning_branch, outcome.kept_branch_rows), (Some(0), 1));
    }
}
