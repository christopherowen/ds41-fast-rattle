//! Inspect the existing winner scores in a targeted greedy replay.
//! No extra GPU kernels or per-step peer transfers are needed.
use mover_exec::tree::{MultiForkTree, MultiForkVerifyOutcome};

use super::{Answer, Asked, Error, LAYERS, Mover, Obey, Order, Result, check};

/// One entry per decoded output. The first token comes from prefill and has
/// no entry here. Only a linear verify has its committed rows in prefix order.
#[derive(Default)]
pub(super) struct Scores {
    // Local RunScored winners before broadcast, in [token, score low, score high] order.
    rows: Vec<[u32; 3]>,
    layers: Vec<[u64; LAYERS + 1]>,
}

fn score(row: &[u32]) -> u64 {
    u64::from(row[1]) | (u64::from(row[2]) << 32)
}

/// Output i uses input i-1. Include the first differing winner, but never
/// compare a score or layer computed from differing input histories.
pub(super) fn common_inputs(spec: &[u32], k0: &[u32]) -> usize {
    let decoded = spec.len().min(k0.len()).saturating_sub(1);
    spec.iter().zip(k0).take(decoded).take_while(|(a, b)| a == b).count()
}

/// Both ranks see the same frames. Compare committed local winners across
/// ranks for each path independently, even beyond any spec vs K0 divergence.
pub(super) fn check_peers(name: &str, both: &[Vec<u32>], spec: &[u32], k0: &[u32]) -> Result<()> {
    check!(both.len() == 2, "expected both TP2 winner traces");
    let words = 2 + 3 * (spec.len() + k0.len());
    for (rank, frame) in both.iter().enumerate() {
        check!(
            frame.len() == words && frame[0] as usize == spec.len() && frame[1] as usize == k0.len(),
            "TP2_REPLAY_PEERS name={name} rank={rank} invalid winner trace lengths"
        );
    }
    let mut at = 2;
    for (path, expected) in [("spec", spec), ("k0", k0)] {
        for (i, &token) in expected.iter().enumerate() {
            let left = &both[0][at..at + 3];
            let right = &both[1][at..at + 3];
            check!(
                left == right && left[0] == token,
                "TP2_REPLAY_PEERS name={name} status=MISMATCH path={path} zero_based_token={i} broadcast={token} rank0_id={} rank1_id={} rank0_bits={:016x} rank1_bits={:016x}",
                left[0],
                right[0],
                score(left),
                score(right)
            );
            at += 3;
        }
    }
    Ok(())
}

impl Scores {
    pub(super) fn run(&mut self, mover: &mut Mover, trace: bool, asked: Vec<Asked>, work: Vec<u32>) -> Result<Answer> {
        if !trace {
            return mover.obey(Order::Run {
                as_many: false,
                as_shown: false,
                asked,
                work,
            });
        }
        let answer = mover.obey(Order::RunScored {
            as_many: false,
            as_shown: false,
            asked,
            work,
        })?;
        let Answer::Scored(words) = answer else {
            return Err(Error(format!("expected scored replay, got {answer:?}")));
        };
        let tokens = self.unpack(&words)?;
        self.layers.extend(mover.tp2_decode_digests(tokens.len())?);
        Ok(Answer::Tokens(tokens))
    }

    fn unpack(&mut self, words: &[u32]) -> Result<Vec<Option<u32>>> {
        check!(
            !words.is_empty() && words.len().is_multiple_of(3),
            "incomplete scored winners"
        );
        Ok(words
            .chunks_exact(3)
            .map(|row| {
                self.rows.push([row[0], row[1], row[2]]);
                (row[0] != u32::MAX).then_some(row[0])
            })
            .collect())
    }

    /// Verify rows are [anchor, primary..., branch 0..., branch 1..., ...].
    /// The primary row at the fork emits the sibling ID. Its *next* output
    /// comes from the first row of the winning branch. Compact rank-local
    /// scores in place before retain_committed drops the unused suffix.
    pub(super) fn align_tree(
        &mut self,
        base: usize,
        tree: &MultiForkTree,
        outcome: &MultiForkVerifyOutcome,
    ) -> Result<Vec<usize>> {
        check!(
            self.layers.is_empty() || self.layers.len() == self.rows.len(),
            "incomplete tree layer trace"
        );
        check!(
            self.rows.len().checked_sub(base) == Some(tree.total_rows()),
            "wrong tree score count"
        );
        let n = outcome.tokens.len();
        let kept = outcome.kept_branch_rows;
        let Some(b) = outcome.winning_branch else {
            check!(
                kept == 0 && (1..=1 + tree.primary.len()).contains(&n),
                "invalid primary score path"
            );
            return Ok((0..n).collect());
        };
        let branch = tree
            .branches
            .get(b)
            .ok_or_else(|| Error("unknown winning branch".into()))?;
        let prefix = branch.fork_at + 1;
        check!(
            (1..=branch.tokens.len()).contains(&kept) && n == prefix + kept,
            "invalid branch score path"
        );
        let offset = tree.branch_row_offset(b);
        // Both peers follow the broadcast path. Preserve any local ID or
        // score disagreement for the collective peer check after replay.
        self.rows
            .copy_within(base + offset..base + offset + kept, base + prefix);
        if !self.layers.is_empty() {
            self.layers
                .copy_within(base + offset..base + offset + kept, base + prefix);
        }
        Ok((0..prefix).chain(offset..offset + kept).collect())
    }

    pub(super) fn retain_committed(&mut self, emitted: usize) -> Result<()> {
        check!(emitted <= self.rows.len(), "missing committed winner scores");
        check!(
            self.layers.is_empty() || self.layers.len() == self.rows.len(),
            "incomplete decode probes"
        );
        self.rows.truncate(emitted);
        self.layers.truncate(emitted);
        Ok(())
    }

    /// Order::Run returns only the prefill ID. Pad its two unused score
    /// words so generated token i always has the same offset in each path.
    pub(super) fn peer_frame(&self, first: Option<u32>, k0: &Self, k0_first: Option<u32>) -> Vec<u32> {
        let mut frame = vec![(self.rows.len() + 1) as u32, (k0.rows.len() + 1) as u32];
        for (first, trace) in [(first, self), (k0_first, k0)] {
            frame.extend([first.unwrap_or(u32::MAX), 0, 0]);
            frame.extend_from_slice(trace.rows.as_flattened());
        }
        frame
    }

    fn first_layer_difference(&self, other: &Self, common: usize) -> Option<(usize, usize)> {
        self.layers
            .iter()
            .zip(&other.layers)
            .take(common)
            .enumerate()
            .find_map(|(row, (a, b))| a.iter().zip(b).position(|(x, y)| x != y).map(|place| (row + 1, place)))
    }

    pub(super) fn report_layers(
        &self,
        name: &str,
        rank: u32,
        other: &Self,
        decoded: (usize, usize),
        common: usize,
    ) -> Result<()> {
        check!(
            self.layers.len() == decoded.0 && other.layers.len() == decoded.1,
            "decode layer replay length mismatch"
        );
        check!(
            common <= decoded.0.min(decoded.1),
            "more common inputs than decoded rows"
        );
        if let Some((at, place)) = self.first_layer_difference(other, common) {
            let layer = if place == 0 {
                "embedding".to_owned()
            } else {
                (place - 1).to_string()
            };
            println!(
                "TP2_REPLAY_LAYERS name={name} rank={rank} first_difference={at} layer={layer} common_inputs={common} spec={:016x} k0={:016x}",
                self.layers[at - 1][place],
                other.layers[at - 1][place]
            );
        } else {
            println!("TP2_REPLAY_LAYERS name={name} rank={rank} first_difference=none common_inputs={common}");
        }
        Ok(())
    }

    fn first_difference(&self, other: &Self, common: usize) -> Option<usize> {
        // Return the zero-based output index used by tp2_quick_report.py.
        self.rows
            .iter()
            .zip(&other.rows)
            .take(common)
            .position(|(a, b)| score(a) != score(b))
            .map(|i| i + 1)
    }

    pub(super) fn report(&self, name: &str, other: &Self, decoded: (usize, usize), common: usize) -> Result<()> {
        check!(
            self.rows.len() == decoded.0 && other.rows.len() == decoded.1,
            "scored replay length mismatch"
        );
        check!(
            common <= decoded.0.min(decoded.1),
            "more common inputs than decoded rows"
        );
        if let Some(at) = self.first_difference(other, common) {
            let (a, b) = (score(&self.rows[at - 1]), score(&other.rows[at - 1]));
            println!(
                "TP2_REPLAY_SCORES name={name} first_difference={at} common_inputs={common} spec_bits={a:016x} k0_bits={b:016x} spec={} k0={}",
                f64::from_bits(a),
                f64::from_bits(b)
            );
        } else {
            println!(
                "TP2_REPLAY_SCORES name={name} first_difference=none common_inputs={common} spec_decoded={} k0_decoded={}",
                decoded.0, decoded.1
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree_case() -> MultiForkTree {
        use mover_exec::tree::TreeBranch;
        MultiForkTree::new(
            vec![10, 11, 12],
            vec![
                TreeBranch {
                    fork_at: 0,
                    tokens: vec![20, 21, 22],
                },
                TreeBranch {
                    fork_at: 2,
                    tokens: vec![30],
                },
            ],
            8,
        )
        .unwrap()
    }

    #[test]
    fn map_tree_scores_after_an_earlier_step_including_terminal_and_primary_paths() {
        use mover_exec::tree::verify_multi_fork_greedy;
        let tree = tree_case();
        // Rows 0..4 are the anchor and primary, 4..7 and 7..8 are the branches.
        for (ids, eos, left, wanted) in [
            ([20, 90, 91, 92, 21, 22, 23, 93], None, 10, vec![0, 4, 5, 6]),
            ([20, 90, 91, 92, 21, 22, 23, 93], Some(22), 10, vec![0, 4, 5]),
            ([20, 90, 91, 92, 21, 22, 23, 93], None, 2, vec![0, 4]),
            ([20, 90, 91, 92, 21, 22, 23, 93], Some(20), 10, vec![0]),
            ([10, 11, 30, 90, 91, 92, 93, 31], None, 10, vec![0, 1, 2, 7]),
            ([10, 11, 12, 13, 90, 91, 92, 93], None, 10, vec![0, 1, 2, 3]),
            ([10, 99, 12, 13, 90, 91, 92, 93], None, 10, vec![0, 1]),
        ] {
            let outcome = verify_multi_fork_greedy(&tree, &ids.map(Some), eos, left);
            let mut spec = Scores::default();
            spec.rows.push([5, 7, 9]);
            let original: Vec<_> = ids.iter().enumerate().map(|(i, &id)| [id, i as u32, !id]).collect();
            spec.rows.extend_from_slice(&original);
            spec.layers = (0..spec.rows.len()).map(|i| [i as u64; LAYERS + 1]).collect();
            assert_eq!(spec.align_tree(1, &tree, &outcome).unwrap(), wanted);
            spec.retain_committed(1 + outcome.tokens.len()).unwrap();
            assert_eq!(spec.rows[0], [5, 7, 9]);
            let expected: Vec<_> = wanted.iter().map(|&i| original[i]).collect();
            assert_eq!(spec.rows[1..], expected);
            assert_eq!(spec.layers[0], [0; LAYERS + 1]);
            for (i, &source) in wanted.iter().enumerate() {
                assert_eq!(spec.layers[1 + i], [1 + source as u64; LAYERS + 1]);
            }
            assert_eq!(outcome.tokens, expected.iter().map(|r| r[0]).collect::<Vec<_>>());
        }
    }

    #[test]
    fn remap_local_disagreements_before_collective_validation() {
        use mover_exec::tree::verify_multi_fork_greedy;
        let tree = tree_case();
        let ids = [10, 11, 30, 90, 91, 92, 93, 31];
        let mut outcome = verify_multi_fork_greedy(&tree, &ids.map(Some), None, 10);
        let frame = |row: usize, field: usize| {
            let mut spec = Scores::default();
            spec.rows.extend(ids.map(|id| [id, id + 1, id + 2]));
            spec.rows[row][field] ^= 1;
            spec.align_tree(0, &tree, &outcome).unwrap();
            spec.retain_committed(4).unwrap();
            spec.peer_frame(Some(5), &Scores::default(), Some(5))
        };
        let check = |peer| check_peers("tree", &[frame(3, 0), peer], &[5, 10, 11, 30, 31], &[5]);
        check(frame(6, 2)).unwrap(); // local differences on rejected rows are immaterial
        for field in 0..3 {
            assert!(
                check(frame(7, field))
                    .unwrap_err()
                    .0
                    .contains("path=spec zero_based_token=4")
            );
        }
        let mut spec = Scores::default();
        spec.rows = vec![[0; 3]; tree.total_rows()];
        assert!(spec.align_tree(1, &tree, &outcome).is_err());
        spec.layers.push([0; LAYERS + 1]);
        assert!(spec.align_tree(0, &tree, &outcome).is_err());
        spec.layers.clear();
        outcome.kept_branch_rows = 2;
        assert!(spec.align_tree(0, &tree, &outcome).is_err());
        outcome.winning_branch = Some(2);
        assert!(spec.align_tree(0, &tree, &outcome).is_err());
    }

    #[test]
    fn compare_committed_layers_in_token_order_after_a_cut() {
        let mut spec = Scores {
            rows: vec![[0; 3]; 6],
            layers: vec![[0; LAYERS + 1]; 6],
        };
        spec.layers[3][0] = 1;
        spec.retain_committed(3).unwrap();
        let mut k0 = Scores {
            rows: vec![[0; 3]; 3],
            layers: vec![[0; LAYERS + 1]; 3],
        };
        assert_eq!(spec.first_layer_difference(&k0, 3), None);
        k0.layers[2][0] = 2;
        assert_eq!(spec.first_layer_difference(&k0, 2), None);
        assert_eq!(spec.first_layer_difference(&k0, 3), Some((3, 0)));
        k0.layers[1][LAYERS] = 3;
        k0.layers[1][15] = 4;
        assert_eq!(spec.first_layer_difference(&k0, 2), Some((2, 15)));
        assert!(spec.report_layers("case", 1, &k0, (4, 3), 3).is_err());
        k0.layers.pop();
        spec.report_layers("case", 1, &k0, (3, 2), 2).unwrap();
        assert!(spec.report_layers("case", 1, &k0, (3, 2), 3).is_err());
        k0.layers.pop();
        assert!(k0.retain_committed(1).is_err());
    }

    #[test]
    fn rejected_rows_are_excluded_and_score_bits_survive() {
        let mut spec = Scores::default();
        let words = [1, 0, 0, 2, 3, 4, u32::MAX, 5, 6];
        assert_eq!(spec.unpack(&words).unwrap(), [Some(1), Some(2), None]);
        spec.retain_committed(2).unwrap();
        assert_eq!([score(&spec.rows[0]), score(&spec.rows[1])], [0, (4_u64 << 32) | 3]);
        let mut greedy = Scores::default();
        greedy.unpack(&words[..6]).unwrap();
        assert_eq!(spec.first_difference(&greedy, 2), None);
        spec.unpack(&[7, 1, 0]).unwrap();
        greedy.unpack(&[7, 2, 0]).unwrap();
        assert_eq!(spec.first_difference(&greedy, 3), Some(3));
        assert!(spec.retain_committed(4).is_err());
        assert!(spec.unpack(&words[..4]).is_err());
        assert!(spec.report("case", &greedy, (4, 3), 3).is_err());
        greedy.rows.pop();
        spec.report("case", &greedy, (3, 2), 2).unwrap();
    }

    #[test]
    fn compare_scores_only_while_previous_outputs_match() {
        let mut a = Scores::default();
        let mut b = Scores::default();
        a.unpack(&[2, 4, 0, 3, 5, 0]).unwrap();
        b.unpack(&[8, 4, 0, 7, 6, 0]).unwrap();
        let prefix = common_inputs(&[1, 2, 3], &[1, 8, 7]);
        assert_eq!(prefix, 1);
        assert_eq!(a.first_difference(&b, prefix), None);
        assert_eq!(a.first_difference(&b, 2), Some(2));
        assert_eq!(common_inputs(&[2], &[1, 3]), 0);
        assert_eq!(common_inputs(&[1, 2], &[1, 2, 3]), 1);
        assert_eq!(common_inputs(&[1, 2, 3], &[1, 2, 4]), 2);
        assert!(a.report("case", &b, (2, 2), 3).is_err());
    }

    #[test]
    fn peer_check_uses_local_committed_ids_and_both_score_words() {
        let mut spec = Scores::default();
        spec.unpack(&[5, 1, 2, 99, 7, 8]).unwrap();
        spec.retain_committed(1).unwrap();
        let mut k0 = Scores::default();
        k0.unpack(&[6, 3, 4, 7, 5, 6]).unwrap();
        let frame = spec.peer_frame(Some(4), &k0, Some(4));
        let check = |other| check_peers("test", &[frame.clone(), other], &[4, 5], &[4, 6, 7]);
        check(frame.clone()).unwrap();
        for (index, path, token) in [
            (2, "spec", 0),
            (5, "spec", 1),
            (6, "spec", 1),
            (7, "spec", 1),
            (8, "k0", 0),
            (11, "k0", 1),
            (16, "k0", 2),
        ] {
            let mut bad = frame.clone();
            bad[index] ^= 1;
            let error = check(bad).unwrap_err().0;
            assert!(error.contains(&format!("path={path} zero_based_token={token}")));
            assert!(error.contains("rank0_id=") && error.contains("rank1_id="));
            assert!(error.contains("rank0_bits=") && error.contains("rank1_bits="));
        }
        assert!(check(Vec::new()).is_err());
        let both = [frame.clone(), frame];
        assert!(check_peers("test", &both, &[4, 8], &[4, 6, 7]).is_err());
        assert!(check_peers("test", &both, &[4, 5, 1], &[4, 6]).is_err());
        let empty = Scores::default();
        let eos = empty.peer_frame(Some(1), &empty, Some(1));
        check_peers("test", &[eos.clone(), eos], &[1], &[1]).unwrap();
    }
}
