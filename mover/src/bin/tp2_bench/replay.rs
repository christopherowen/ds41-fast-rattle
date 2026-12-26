//! Inspect the existing greedy winner scores in a targeted linear replay.
//! No extra GPU kernels or per-step peer transfers are needed.
use super::{Answer, Asked, Error, LAYERS, Mover, Obey, Order, Result, check};

/// One entry per decoded output. The first token comes from prefill and has
/// no entry here. Only a linear verify has its committed rows in prefix order.
#[derive(Default)]
pub(super) struct Scores(Vec<u64>, Vec<[u64; LAYERS + 1]>);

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
        self.1.extend(mover.tp2_decode_digests(tokens.len())?);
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
                self.0.push(u64::from(row[1]) | (u64::from(row[2]) << 32));
                (row[0] != u32::MAX).then_some(row[0])
            })
            .collect())
    }

    pub(super) fn retain_committed(&mut self, emitted: usize) -> Result<()> {
        check!(emitted <= self.0.len(), "missing committed winner scores");
        check!(
            self.1.is_empty() || self.1.len() == self.0.len(),
            "incomplete decode probes"
        );
        self.0.truncate(emitted);
        self.1.truncate(emitted);
        Ok(())
    }

    fn first_layer_difference(&self, other: &Self, common: usize) -> Option<(usize, usize)> {
        self.1
            .iter()
            .zip(&other.1)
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
            self.1.len() == decoded.0 && other.1.len() == decoded.1,
            "decode layer replay length mismatch"
        );
        check!(common <= decoded.0.min(decoded.1), "more common inputs than decoded rows");
        if let Some((at, place)) = self.first_layer_difference(other, common) {
            let layer = if place == 0 {
                "embedding".to_owned()
            } else {
                (place - 1).to_string()
            };
            println!(
                "TP2_REPLAY_LAYERS name={name} rank={rank} first_difference={at} layer={layer} common_inputs={common} spec={:016x} k0={:016x}",
                self.1[at - 1][place],
                other.1[at - 1][place]
            );
        } else {
            println!("TP2_REPLAY_LAYERS name={name} rank={rank} first_difference=none common_inputs={common}");
        }
        Ok(())
    }

    fn first_difference(&self, other: &Self) -> Option<usize> {
        // Return the zero-based output index used by tp2_quick_report.py.
        self.0.iter().zip(&other.0).position(|(a, b)| a != b).map(|i| i + 1)
    }

    pub(super) fn report(&self, name: &str, other: &Self, decoded: (usize, usize)) -> Result<()> {
        check!(
            self.0.len() == decoded.0 && other.0.len() == decoded.1,
            "scored replay length mismatch"
        );
        if let Some(at) = self.first_difference(other) {
            let (a, b) = (self.0[at - 1], other.0[at - 1]);
            println!(
                "TP2_REPLAY_SCORES name={name} first_difference={at} spec_bits={a:016x} k0_bits={b:016x} spec={} k0={}",
                f64::from_bits(a),
                f64::from_bits(b)
            );
        } else if decoded.0 != decoded.1 {
            println!(
                "TP2_REPLAY_SCORES name={name} first_difference={} spec_decoded={} k0_decoded={}",
                decoded.0.min(decoded.1) + 1,
                decoded.0,
                decoded.1
            );
        } else {
            println!("TP2_REPLAY_SCORES name={name} first_difference=none decoded={}", decoded.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_committed_layers_in_token_order_after_a_cut() {
        let mut spec = Scores(vec![0; 6], vec![[0; LAYERS + 1]; 6]);
        spec.1[3][0] = 1;
        spec.retain_committed(3).unwrap();
        let mut k0 = Scores(vec![0; 3], vec![[0; LAYERS + 1]; 3]);
        assert_eq!(spec.first_layer_difference(&k0, 3), None);
        k0.1[2][0] = 2;
        assert_eq!(spec.first_layer_difference(&k0, 2), None);
        assert_eq!(spec.first_layer_difference(&k0, 3), Some((3, 0)));
        k0.1[1][LAYERS] = 3;
        k0.1[1][15] = 4;
        assert_eq!(spec.first_layer_difference(&k0, 2), Some((2, 15)));
        assert!(spec.report_layers("case", 1, &k0, (4, 3), 3).is_err());
        k0.1.pop();
        spec.report_layers("case", 1, &k0, (3, 2), 2).unwrap();
        assert!(spec.report_layers("case", 1, &k0, (3, 2), 3).is_err());
        k0.1.pop();
        assert!(k0.retain_committed(1).is_err());
    }

    #[test]
    fn rejected_rows_are_excluded_and_score_bits_survive() {
        let mut spec = Scores::default();
        let words = [1, 0, 0, 2, 3, 4, u32::MAX, 5, 6];
        assert_eq!(spec.unpack(&words).unwrap(), [Some(1), Some(2), None]);
        spec.retain_committed(2).unwrap();
        assert_eq!(spec.0, [0, (4_u64 << 32) | 3]);
        let mut greedy = Scores::default();
        greedy.unpack(&words[..6]).unwrap();
        assert_eq!(spec.first_difference(&greedy), None);
        spec.unpack(&[7, 1, 0]).unwrap();
        greedy.unpack(&[7, 2, 0]).unwrap();
        assert_eq!(spec.first_difference(&greedy), Some(3));
        assert!(spec.retain_committed(4).is_err());
        assert!(spec.unpack(&words[..4]).is_err());
        assert!(spec.report("case", &greedy, (4, 3)).is_err());
        greedy.0.pop();
        spec.report("case", &greedy, (3, 2)).unwrap();
    }
}
