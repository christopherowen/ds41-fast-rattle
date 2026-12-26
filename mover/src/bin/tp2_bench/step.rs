//! A fixed-size rank-0 frame on the same TP2 host link used for Warm.
//! Only between completed mover orders. Never inside a CUDA graph.
use super::{Control, Instant, Mover, Result, check};

// Eight slots of (length + eight tokens) or one <=16-row tree with three
// branch headers. Verify has at most 48 rows plus four paging counters.
const WORDS: usize = 96;
const BYTES: usize = 8 + 4 * WORDS;

#[derive(Clone, Copy)]
#[repr(u32)]
pub(super) enum Phase {
    Draft = 1,
    Verify = 2,
    Replay = 3,
}

fn frame(phase: Phase, words: &[u32]) -> Result<[u8; BYTES]> {
    check!(
        words.len() <= WORDS,
        "step control frame too large: {}",
        words.len()
    );
    let mut out = [0; BYTES];
    out[..4].copy_from_slice(&(phase as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(words.len() as u32).to_le_bytes());
    for (dst, word) in out[8..].chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

fn unpack(phase: Phase, both: &[u8]) -> Result<Vec<u32>> {
    check!(
        both.len() == 2 * BYTES,
        "invalid TP2 control byte count {}",
        both.len()
    );
    let (leader, follower) = both.split_at(BYTES);
    let tag = (phase as u32).to_le_bytes();
    check!(
        leader[..4] == tag && follower[..4] == tag,
        "TP2 control phase mismatch"
    );
    check!(follower[4..8] == [0; 4], "unexpected TP2 follower payload");
    let n = u32::from_le_bytes(leader[4..8].try_into().unwrap()) as usize;
    check!(
        (1..=WORDS).contains(&n),
        "invalid TP2 control word count {n}"
    );
    Ok(leader[8..8 + n * 4]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

pub(super) struct StepControl {
    roce: bool,
    rank: u32,
    timed: bool,
    stats: [(usize, f64); 3],
}

impl StepControl {
    pub(super) fn connect(ctrl: &mut Control, args: &super::Args) -> Result<Self> {
        let (rank, world) = (args.rank, args.world_size);
        let roce = world == 2 && std::env::var("DS41_TP2_CONTROL_ROCE").as_deref() == Ok("1");
        if world == 2 {
            // Both peers select copy vs draft locally before the next
            // collective. A policy mismatch could strand one in Order::Draft.
            let strict_copy = std::env::var("DS41_TP2_C1_STRICT_COPY").as_deref() == Ok("1");
            let exact_sam = std::env::var("DS41_TP2_C1_EXACT_SAM").as_deref() == Ok("1");
            let replay = args
                .speedbench_replay
                .map_or(u32::MAX, |index| index as u32);
            let setting = [
                u32::from(roce),
                u32::from(strict_copy),
                u32::from(exact_sam),
                replay,
                args.spec_k,
                args.spec_mode as u32,
                u32::from(args.fixed_k),
                u32::from(args.no_corpus_sam),
                u32::from(args.no_sam_chain),
                u32::from(args.c1_tree),
                u32::from(args.no_early_stop_draft),
            ];
            let all = ctrl.allgather_words(rank, world, &setting)?;
            check!(
                all.iter().all(|s| *s == setting),
                "match TP2 control, strict copy, exact SAM, replay index, K, mode, fixed K, corpus/chain disables, tree and early-stop disable across ranks: {all:?}"
            );
            eprintln!(
                "TP2_STEP_CONFIG rank={rank} roce={roce} strict_copy={strict_copy} exact_sam={exact_sam} chain={} tree={} replay={:?}",
                !args.no_sam_chain, args.c1_tree, args.speedbench_replay
            );
        }
        let timed = world == 2 && std::env::var_os("DS41_TP2_DECODE_TIMING").is_some();
        Ok(Self {
            roce,
            rank,
            timed,
            stats: [(0, 0.0); 3],
        })
    }

    pub(super) fn broadcast(
        &mut self,
        ctrl: &mut Control,
        mover: &Mover,
        phase: Phase,
        words: &[u32],
    ) -> Result<Vec<u32>> {
        let start = self.timed.then(Instant::now);
        let values = if self.roce {
            let own = frame(phase, words)?;
            let both = mover.gather_tp2_control(&own)?;
            unpack(phase, &both)?
        } else if matches!(phase, Phase::Replay) {
            vec![ctrl.broadcast_u32(words.first().copied().unwrap_or(0))?]
        } else {
            ctrl.broadcast_words(words)?
        };
        if let Some(start) = start {
            let entry = &mut self.stats[phase as usize - 1];
            entry.0 += 1;
            entry.1 += start.elapsed().as_secs_f64() * 1e6;
        }
        Ok(values)
    }

    pub(super) fn report(&mut self, name: &str) {
        for (phase, (n, us)) in ["draft", "verify", "replay"].into_iter().zip(self.stats) {
            if n != 0 {
                let transport = if self.roce { "roce" } else { "tcp" };
                eprintln!(
                    "TP2_STEP_CONTROL rank={} name={name} transport={transport} phase={phase} n={n} mean_us={:.2}",
                    self.rank,
                    us / n as f64
                );
            }
        }
        self.stats = [(0, 0.0); 3];
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Proposal {
    Direct,
    Local,
    Corpus,
    Neural,
    Tree,
}

/// C=1 only. Use the verifier's accepted count. Emitted tokens can include
/// a bonus or correction that the proposer did not predict.
#[derive(Clone, Copy, Default)]
pub(super) struct Proposals {
    steps: usize,
    proposed: usize,
    accepted: usize,
    emitted: usize,
    rows: usize,
    zero: usize,
    ms: f64,
}

impl Proposals {
    pub(super) fn record(&mut self, rows: usize, accepted: usize, emitted: usize, ms: f64) {
        self.steps += 1;
        self.proposed += rows - 1;
        self.rows += rows;
        self.accepted += accepted;
        self.emitted += emitted;
        self.zero += usize::from(accepted == 0);
        self.ms += ms;
    }

    pub(super) fn report(case: &str, stats: &[Self; 5]) {
        for (source, s) in ["direct", "local", "corpus", "neural", "tree"]
            .into_iter()
            .zip(stats)
        {
            if s.steps > 0 {
                println!(
                    "TP2_PROPOSALS name={case} source={source} steps={} draft_rows={} accepted={} emitted={} zero={} rows_per_token={:.3} ms_per_token={:.3}",
                    s.steps,
                    s.proposed,
                    s.accepted,
                    s.emitted,
                    s.zero,
                    s.rows as f64 / s.emitted as f64,
                    s.ms / s.emitted as f64
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonus_and_correction_are_not_accepted_drafts() {
        let mut stats = Proposals::default();
        stats.record(6, 5, 6, 80.0);
        stats.record(4, 0, 1, 60.0);
        assert_eq!((stats.steps, stats.proposed, stats.accepted), (2, 8, 5));
        assert_eq!((stats.rows, stats.emitted, stats.zero), (10, 7, 1));
        assert_eq!(stats.ms / stats.emitted as f64, 20.0);
    }

    #[test]
    fn padded_frame_preserves_every_supported_length_and_sentinel() {
        for phase in [Phase::Draft, Phase::Verify, Phase::Replay] {
            let follower = frame(phase, &[]).unwrap();
            for n in 1..=WORDS {
                let mut words: Vec<_> = (0..n as u32).collect();
                words[n - 1] = u32::MAX;
                let both = [frame(phase, &words).unwrap(), follower].concat();
                assert_eq!(unpack(phase, &both).unwrap(), words);
            }
        }
    }

    #[test]
    fn bad_length_phase_or_ownership_stops_both_peers() {
        assert!(frame(Phase::Draft, &[0; WORDS + 1]).is_err());
        let leader = frame(Phase::Draft, &[4]).unwrap();
        let follower = frame(Phase::Draft, &[]).unwrap();
        let mut both = [leader, follower].concat();
        assert!(unpack(Phase::Draft, &both[1..]).is_err());
        assert!(unpack(Phase::Draft, &[follower, leader].concat()).is_err());
        assert!(unpack(Phase::Verify, &both).is_err());
        both[BYTES] = 2;
        assert!(unpack(Phase::Draft, &both).is_err());
        both[BYTES] = 1;
        both[4..8].fill(255);
        assert!(unpack(Phase::Draft, &both).is_err());
    }
}
