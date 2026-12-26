//! The single-stream T=0 schedule of knapcio/speedbench e95a638b.
//! Run the normal mover reset between requests. Unlike the serving stack
//! this benchmark has no prefix cache, HTTP transport or streaming clock.
use super::{EvalCase, step::input_fnv64};

const N: usize = 30;
const SENTINELS: usize = 2;
const PREAMBLE: usize = 6;
const QUICK_FNV: u64 = 0x7658_4d69_1c87_f690;
const WARMUP_FNV: u64 = 0x3248_3392_bbe6_7a0c;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    Standard,
    Preamble,
    Prime,
    Measure(usize),
    Sentinel(usize),
}

impl Role {
    pub(super) fn auxiliary(self) -> bool {
        matches!(self, Self::Preamble | Self::Prime | Self::Sentinel(_))
    }
}

type Input = (String, Vec<u32>);

pub(super) fn valid_inputs(prompts: &[Input], extra: &[Input]) -> bool {
    let digest = |rows: &[Input]| input_fnv64(rows.iter().map(|(name, ids)| (name.as_str(), ids)));
    prompts.len() == N && extra.len() == 4 && digest(prompts) == QUICK_FNV && digest(extra) == WARMUP_FNV
}

/// The last case is the existing fixed 65-ID regression gate. All other
/// limits include the first token produced by prefill. The counters and
/// geometry of a measured request stay identical to the unprimed suite.
pub(super) fn expand(cases: &[EvalCase], extra: &[Input]) -> Vec<EvalCase> {
    let mut out = Vec::with_capacity(PREAMBLE + 2 * (N + SENTINELS) + 1);
    let aux = |role, name: String, ids: &[u32], limit: usize| EvalCase {
        role,
        label: name,
        category: None,
        prompts: vec![ids.to_vec()],
        decode_steps: limit - 1,
        ..cases[0].clone()
    };
    // First tool-bearing case in the pinned ordered manifest is agentic-01.
    out.push(aux(Role::Preamble, "usage_probe".into(), &extra[0].1, 8));
    out.push(aux(Role::Preamble, "tools_probe".into(), &cases[0].prompts[0], 16));
    for (i, (name, ids)) in extra.iter().enumerate() {
        out.push(aux(Role::Preamble, name.clone(), ids, if i == 3 { 1 } else { 64 }));
    }
    for k in 0..N + SENTINELS {
        let i = k % N;
        let case = &cases[i];
        out.push(aux(Role::Prime, format!("prime_{k:02}"), &case.prompts[0], 1));
        if k < N {
            out.push(EvalCase { role: Role::Measure(i), ..case.clone() });
        } else {
            out.push(aux(Role::Sentinel(i), format!("sentinel_{i:02}"), &case.prompts[0], 160));
        }
    }
    out.push(cases[N].clone());
    out
}

/// A prime must reproduce the prefill token, and each sentinel must
/// reproduce its first full answer. Defer failure until both ranks have
/// completed the protocol so a bad answer doesn't strand the other rank.
#[derive(Default)]
pub(super) struct Check {
    pub primes: usize,
    pub measured: usize,
    pub sentinels: usize,
    preamble: usize,
    prime: Option<u32>,
    first: [Vec<u32>; SENTINELS],
    mismatch: bool,
}

impl Check {
    pub(super) fn observe(&mut self, role: Role, tokens: &[u32]) {
        match role {
            Role::Standard => (),
            Role::Preamble => self.preamble += 1,
            Role::Prime => {
                self.mismatch |= self.prime.is_some() || tokens.len() != 1;
                self.prime = tokens.first().copied();
                self.primes += 1;
            }
            Role::Measure(i) | Role::Sentinel(i) => {
                self.mismatch |= tokens.is_empty() || self.prime.take() != tokens.first().copied();
                if let Role::Measure(_) = role {
                    self.mismatch |= i != self.measured;
                    self.measured += 1;
                    if let Some(saved) = self.first.get_mut(i) {
                        saved.extend_from_slice(tokens);
                    }
                } else {
                    self.mismatch |= i != self.sentinels || self.first.get(i).is_none_or(|t| t != tokens);
                    self.sentinels += 1;
                }
            }
        }
    }

    pub(super) fn passed(&self) -> bool {
        !self.mismatch && self.prime.is_none() && self.preamble == PREAMBLE && self.measured == N
            && self.primes == N + SENTINELS && self.sentinels == SENTINELS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule() -> Vec<EvalCase> {
        let cases = (0..=N)
            .map(|i| EvalCase {
                role: Role::Standard, label: format!("case{i}"), category: (i < N).then(|| "code".into()),
                prompts: vec![vec![i as u32]], decode_steps: if i < N { 159 } else { 64 },
                spec_k: 8, fixed_k: false, verify_spec_vs_k0: i == N, verify_golden: false,
            })
            .collect::<Vec<_>>();
        let extra = (0..4).map(|i| (format!("warm{i}"), vec![100 + i])).collect::<Vec<_>>();
        assert!(!valid_inputs(&extra, &extra));
        expand(&cases, &extra)
    }

    #[test]
    fn only_thirty_requests_score_and_regression_gate_stays_last() {
        let runs = schedule();
        assert_eq!(runs.len(), 71);
        assert_eq!(runs.iter().filter(|r| r.category.is_some()).count(), 30);
        assert_eq!(runs[..6].iter().map(|r| r.decode_steps + 1).collect::<Vec<_>>(), [8, 16, 64, 64, 64, 1]);
        assert_eq!(runs[0].prompts, runs[2].prompts);
        assert_eq!(runs[1].prompts, runs[7].prompts);
        for (k, pair) in runs[6..70].chunks_exact(2).enumerate() {
            assert_eq!(pair[0].role, Role::Prime);
            assert_eq!(pair[0].decode_steps, 0);
            assert_eq!(pair[0].prompts, pair[1].prompts);
            assert_eq!(pair[1].prompts[0], [(k % 30) as u32]);
            assert_eq!(pair[1].decode_steps, 159);
            assert_eq!(pair[1].role.auxiliary(), k >= 30);
        }
        assert!(runs[70].verify_spec_vs_k0 && !runs[70].role.auxiliary());
        assert_eq!(runs[70].decode_steps, 64);
    }

    #[test]
    fn wrong_prime_or_late_sentinel_difference_invalidates_session() {
        for bad in [None, Some(6), Some(66), Some(69)] {
            let mut check = Check::default();
            for (i, case) in schedule().iter().enumerate() {
                let mut ids = vec![case.prompts[0][0]; case.decode_steps + 1];
                if Some(i) == bad {
                    *ids.last_mut().unwrap() += 1;
                }
                check.observe(case.role, &ids);
            }
            assert_eq!(check.passed(), bad.is_none());
        }
    }
}
