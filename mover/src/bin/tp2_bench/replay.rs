//! Inspect the existing greedy winner scores in a targeted linear replay.
//! No extra GPU kernels or per-step peer transfers are needed.
use super::{Answer, Asked, Error, Mover, Obey, Order, Result, check};

/// One entry per decoded output. The first token comes from prefill and has
/// no entry here. Only a linear verify has its committed rows in prefix order.
#[derive(Default)]
pub(super) struct Scores(Vec<u64>);

impl Scores {
    pub(super) fn run(
        &mut self,
        mover: &mut Mover,
        trace: bool,
        asked: Vec<Asked>,
        work: Vec<u32>,
    ) -> Result<Answer> {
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
        Ok(Answer::Tokens(self.unpack(&words)?))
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
        self.0.truncate(emitted);
        Ok(())
    }

    fn first_difference(&self, other: &Self) -> Option<usize> {
        // Return the zero-based output index used by tp2_quick_report.py.
        self.0
            .iter()
            .zip(&other.0)
            .position(|(a, b)| a != b)
            .map(|i| i + 1)
    }

    pub(super) fn report(&self, name: &str, other: &Self, decoded: usize) -> Result<()> {
        check!(
            self.0.len() == decoded && other.0.len() == decoded,
            "scored replay length mismatch"
        );
        if let Some(at) = self.first_difference(other) {
            let (a, b) = (self.0[at - 1], other.0[at - 1]);
            println!(
                "TP2_REPLAY_SCORES name={name} first_difference={at} spec_bits={a:016x} k0_bits={b:016x} spec={} k0={}",
                f64::from_bits(a),
                f64::from_bits(b)
            );
        } else {
            println!("TP2_REPLAY_SCORES name={name} first_difference=none decoded={decoded}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(spec.report("case", &greedy, 4).is_err());
    }
}
