//! A fixed-size rank-0 frame on the same TP2 host link used for Warm.
//! Only between completed mover orders. Never inside a CUDA graph.
use super::{Control, EvalCase, Instant, Mover, Result, check, warmup_prompt_for_round};
use mover::drafter::{C1Policy, dspark_1ag_enabled, dspark_twins_enabled};
use mover_exec::tree::StreamPriceCurve;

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

/// Catch accidental skew between runs as well as peers. tp2_speedbench.py
/// uses the same u32 little-endian length prefixes and token IDs.
pub(super) fn input_fnv64<'a, T: AsRef<[u32]>>(prompts: impl IntoIterator<Item = (&'a str, T)>) -> u64 {
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |bytes: &[u8]| {
        for &byte in bytes {
            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for (label, tokens) in prompts {
        let tokens = tokens.as_ref();
        add(&(label.len() as u32).to_le_bytes());
        add(label.as_bytes());
        add(&(tokens.len() as u32).to_le_bytes());
        for token in tokens {
            add(&token.to_le_bytes());
        }
    }
    digest
}

// Two words per value preserve full seeds and lengths, and distinguish
// absent overrides from every possible u32 value.
fn settings_words(settings: &[(&str, u64)]) -> Vec<u32> {
    settings.iter().flat_map(|&(_, v)| [v as u32, (v >> 32) as u32]).collect()
}

fn agree(settings: &[(&str, u64)], peers: &[Vec<u32>]) -> Result<()> {
    check!(peers.len() == 2, "expected both TP2 startup frames");
    for (rank, words) in peers.iter().enumerate() {
        check!(words.len() == 2 * settings.len(), "invalid TP2 startup frame from rank {rank}");
        for (&(key, local), pair) in settings.iter().zip(words.chunks_exact(2)) {
            let peer = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            check!(local == peer, "TP2 startup mismatch for {key}: local={local} rank{rank}={peer}");
        }
    }
    Ok(())
}

pub(super) struct StepControl {
    roce: bool,
    pub(super) preclamp: bool,
    pub(super) joint: bool,
    pub(super) priced_tail: bool,
    pub(super) neural_depth: bool,
    pub(super) replay_layers: bool,
    rank: u32,
    timed: bool,
    stats: [(usize, f64); 3],
}

impl StepControl {
    pub(super) fn connect(ctrl: &mut Control, args: &super::Args, cases: &[EvalCase]) -> Result<Self> {
        let (rank, world) = (args.rank, args.world_size);
        let roce = world == 2 && std::env::var("DS41_TP2_CONTROL_ROCE").as_deref() == Ok("1");
        // Calibration runs on the common budget. Distinguish this two-exchange
        // handshake from the one-exchange preclamp before either peer loads.
        let calibrated = world == 2 && std::env::var_os("DS41_TP2_CAP_ORDER").is_some();
        let preclamp = calibrated || (world == 2 && std::env::var("DS41_TP2_PRECLAMP").as_deref() == Ok("1"));
        let priced_tail = world == 2 && std::env::var("DS41_TP2_C1_PRICED_TAIL").as_deref() == Ok("1");
        let neural_depth = world == 2 && std::env::var("DS41_TP2_C1_NEURAL_DEPTH").as_deref() == Ok("1");
        let replay_layers = world == 2 && std::env::var("DS41_TP2_REPLAY_LAYERS").as_deref() == Ok("1");
        let audit = std::env::var("DS41_TP2_C1_AUDIT").as_deref() == Ok("1");
        let eos_audit = args.speedbench_eos && audit;
        let mut joint = false;
        if world == 2 {
            // Both peers select copy vs draft locally before the next
            // collective. A policy mismatch could strand one in Order::Draft.
            let C1Policy { neural_max_k, strict_copy, exact_sam, curve, joint: requested } = C1Policy::from_env(world);
            joint = requested && !args.no_dead_rows && cases.iter().any(|case| {
                super::joint::eligible(args.spec_mode, case.fixed_k, case.prompts.len(), case.spec_k)
            });
            let joint_cap = if joint { super::joint::Session::cap(neural_max_k) } else { 0 };
            let stream_prices = curve.is_some();
            let prices_v019 = curve == Some(StreamPriceCurve::Tp2V019);
            let twins = dspark_twins_enabled();
            let one_ag = !twins && dspark_1ag_enabled();
            let g16_int8 = std::env::var("DS41_TP2_DSPARK_G16_INT8").as_deref() == Ok("1");
            let offload_embed = std::env::var("DS41_OFFLOAD_EMBED").as_deref() == Ok("1");
            let compact_scales = std::env::var("DS41_TP2_COMPACT_SCALES").as_deref() == Ok("1");
            // This switch selects GPU collectives for thresholds and winners or a host gather.
            let head_gpu_reduce = mover::passes::paged_decode::head_gpu_reduce_enabled();
            let shared_g16 = !matches!(
                std::env::var("DS41_DSPARK_HEAD_G16").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "no" | "NO")
            );
            // Preserve the public labeled-file ID. Otherwise use the actual
            // generated or file-supplied tokens in case and slot order.
            let digest = match args.speedbench_prompts.as_ref().filter(|_| args.speedbench_30 || args.prefill_suite) {
                Some(rows) => input_fnv64(rows.iter().map(|(name, tokens)| (name.as_str(), tokens))),
                None => input_fnv64(
                    cases.iter().flat_map(|case| case.prompts.iter().map(move |tokens| (case.label.as_str(), tokens))),
                ),
            };
            let session = args.speedbench_session.is_some();
            let warmup = match &args.speedbench_session {
                Some(extra) => input_fnv64(extra.iter().map(|(label, ids)| (label.as_str(), ids))),
                None => input_fnv64((0..args.warmup_rounds).map(|r| ("", warmup_prompt_for_round(args, r)))),
            };
            let settings = [
                ("roce", roce as u64),
                ("preclamp", preclamp as u64),
                ("cap_order", calibrated as u64),
                ("strict_copy", strict_copy as u64),
                ("exact_sam", exact_sam as u64),
                ("neural_max_k", neural_max_k as u64),
                ("stream_prices", stream_prices as u64),
                ("prices_v019", prices_v019 as u64),
                ("c1_joint", joint as u64),
                ("joint_cap", joint_cap as u64),
                ("joint_audit", (joint && audit) as u64),
                ("twins", twins as u64),
                ("one_ag", one_ag as u64),
                ("priced_tail", priced_tail as u64),
                ("neural_depth", neural_depth as u64),
                ("shared_g16", shared_g16 as u64),
                ("head_gpu_reduce", head_gpu_reduce as u64),
                ("g16_int8", g16_int8 as u64),
                ("offload_embed", offload_embed as u64),
                ("compact_scales", compact_scales as u64),
                ("replay_layers", replay_layers as u64),
                ("replay", args.speedbench_replay.map_or(u64::MAX, |i| i as u64)),
                ("spec_k", args.spec_k as u64),
                ("spec_mode", args.spec_mode as u64),
                ("fixed_k", args.fixed_k as u64),
                ("no_dead_rows", args.no_dead_rows as u64),
                ("dead_rows_p_cold", args.dead_rows_p_cold.map_or(u64::MAX, u64::from)),
                ("no_corpus_sam", args.no_corpus_sam as u64),
                ("no_sam_chain", args.no_sam_chain as u64),
                ("c1_tree", args.c1_tree as u64),
                ("no_early_stop_draft", args.no_early_stop_draft as u64),
                ("prefill_suite", args.prefill_suite as u64),
                ("speedbench_30", args.speedbench_30 as u64),
                ("speedbench_eos", args.speedbench_eos as u64),
                ("speedbench_session", session as u64),
                ("eos_audit", eos_audit as u64),
                ("eval_suite", args.eval_suite as u64),
                ("verify_spec_vs_k0", cases.iter().any(|case| case.verify_spec_vs_k0) as u64),
                ("verify_golden", args.verify_golden as u64),
                ("decode_steps", args.decode_steps as u64),
                ("warmup_steps", args.warmup_steps as u64),
                ("warmup_rounds", args.warmup_rounds as u64),
                ("warmup_decode_steps", args.warmup_decode_steps as u64),
                ("no_warm", args.no_warm as u64),
                ("no_engram", args.no_engram as u64),
                ("quad_rail", args.quad_rail as u64),
                ("concurrency", args.concurrency as u64),
                ("max_rows", args.max_rows as u64),
                ("pages", args.pages as u64),
                ("slab", args.slab as u64),
                ("checks", args.checks as u64),
                ("seed", args.seed),
                ("cases", cases.len() as u64),
                ("input_fnv64", digest),
                ("warmup_fnv64", warmup),
            ];
            let all = ctrl.allgather_words(rank, world, &settings_words(&settings))?;
            agree(&settings, &all)?;
            check!(
                !joint || !audit,
                "DS41_TP2_C1_AUDIT replays only linear cutoffs. Disable DS41_TP2_C1_JOINT when recording it."
            );
            check!(!g16_int8 || shared_g16, "DS41_TP2_DSPARK_G16_INT8 needs the shared G16 draft head");
            check!(
                !replay_layers || args.speedbench_replay.is_some(),
                "DS41_TP2_REPLAY_LAYERS needs --speedbench-replay"
            );
            eprintln!(
                "TP2_STEP_CONFIG rank={rank} roce={roce} strict_copy={strict_copy} exact_sam={exact_sam} priced_tail={priced_tail} neural_depth={neural_depth} head_gpu_reduce={head_gpu_reduce} offload_embed={offload_embed} compact_scales={compact_scales} preclamp={preclamp} cap_order={calibrated} chain={} tree={} replay={:?} speedbench_eos={} \
                 neural_max_k={neural_max_k} stream_prices={stream_prices} prices_v019={prices_v019} c1_joint={joint} joint_cap={joint_cap} twins={twins} one_ag={one_ag} \
                 shared_g16={shared_g16} g16_int8={g16_int8} dead_rows={} dead_rows_p_cold={:?} speedbench_session={session} warmup_fnv64={warmup:016x} input_fnv64={digest:016x}",
                !args.no_sam_chain, args.c1_tree, args.speedbench_replay, args.speedbench_eos,
                !args.no_dead_rows, args.dead_rows_p_cold
            );
        }
        check!(
            !eos_audit,
            "DS41_TP2_C1_AUDIT needs fixed-length decoding because it scores proposals after a cut. Omit --speedbench-eos."
        );
        let timed = world == 2 && std::env::var_os("DS41_TP2_DECODE_TIMING").is_some();
        Ok(Self {
            roce,
            preclamp,
            joint,
            priced_tail,
            neural_depth,
            replay_layers,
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

/// A confidence cut prices the entire linear verify prefix. Re-extending it with
/// a copy still costs a target row even when the proposal itself is free.
pub(super) fn may_chain(priced: bool, fixed: bool, active: u32, raw: usize, kept: usize) -> bool {
    kept > 0 && !(priced && active == 1 && !fixed && kept < raw)
}

/// PagedDecode stages the whole batch when any slot has a draft. Even slots
/// with just an anchor must then commit their one staged row to DSpark.
/// All-anchor passes have already seeded every window.
pub(super) fn linear_cut(batch_has_drafts: bool, slot: u32, from: u32, end: u32) -> Option<super::Cut> {
    batch_has_drafts.then_some(super::Cut {
        slot,
        length: end,
        rows: end - from,
    })
}

/// Only linear single-stream neural proposals. A tail can earn credit only
/// after every kept neural row matched the target. Exclude the bonus token.
#[derive(Default)]
pub(super) struct ChainStats {
    steps: usize,
    raw: usize,
    kept: usize,
    hits: usize,
    cuts: usize,
    extra: usize,
    extra_hits: usize,
    refill: usize,
    refill_hits: usize,
    same_first: usize,
}

impl ChainStats {
    pub(super) fn record(&mut self, raw: usize, kept: usize, proposed: usize, accepted: usize, same_first: bool) {
        debug_assert!(kept <= raw && kept <= proposed && accepted <= proposed);
        self.steps += 1;
        self.raw += raw;
        self.kept += kept;
        self.hits += accepted.min(kept);
        let extra = proposed - kept;
        let hits = accepted.saturating_sub(kept);
        self.extra += extra;
        self.extra_hits += hits;
        if kept < raw {
            self.cuts += 1;
            self.refill += extra;
            self.refill_hits += hits;
            self.same_first += usize::from(extra > 0 && same_first);
        }
    }

    pub(super) fn report(&self, case: &str) {
        if self.steps > 0 {
            println!(
                "TP2_CHAINS name={case} steps={} raw={} kept={} hits={} cuts={} extra={} extra_hits={} refill={} refill_hits={} same_first={}",
                self.steps,
                self.raw,
                self.kept,
                self.hits,
                self.cuts,
                self.extra,
                self.extra_hits,
                self.refill,
                self.refill_hits,
                self.same_first
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_peers_reject_skew_including_high_words_and_absent_overrides() {
        let settings = [
            ("preclamp", 1),
            ("neural_max_k", 5),
            ("seed", 42),
            ("dead_rows_p_cold", u64::MAX),
            ("c1_joint", 1),
            ("joint_cap", 5),
            ("joint_audit", 0),
        ];
        let own = settings_words(&settings);
        assert!(agree(&settings, &[own.clone(), own.clone()]).is_ok());
        for word in 0..own.len() {
            let mut other = own.clone();
            other[word] ^= 1;
            assert!(agree(&settings, &[own.clone(), other.clone()]).is_err());
            assert!(agree(&settings, &[other, own.clone()]).is_err());
        }
        assert!(agree(&settings, &[own.clone(), own[..4].to_vec()]).is_err());
        assert!(agree(&settings, &[own]).is_err());
    }

    #[test]
    fn prompt_id_matches_python_and_distinguishes_same_shape_inputs() {
        let mut inputs = [("code", &[0, 23][..]), ("prose", &[1, 129279, 5][..])];
        let expected = 0xbe69_a524_691b_fff6;
        assert_eq!(input_fnv64(inputs), expected);
        inputs[1].1 = &[2, 129279, 5];
        assert_ne!(input_fnv64(inputs), expected);
        inputs[1].1 = &[1, 129279, 5];
        inputs.swap(0, 1);
        assert_ne!(input_fnv64(inputs), expected);
    }

    #[test]
    fn mixed_decode_commits_the_anchor_of_each_non_speculative_slot_once() {
        for slots in 1..=8 {
            for drafted in 0..1u32 << slots {
                let cuts = (0..slots)
                    .filter_map(|i| {
                        let from = 123 + i;
                        let kept = if drafted & (1 << i) == 0 { 1 } else { 3 };
                        linear_cut(drafted != 0, i, from, from + kept)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(cuts.len(), if drafted == 0 { 0 } else { slots as usize });
                for (i, cut) in cuts.iter().enumerate() {
                    assert_eq!(cut.slot, i as u32);
                    assert_eq!(cut.rows, if drafted & (1 << i) == 0 { 1 } else { 3 });
                    assert_eq!(cut.length - cut.rows, 123 + cut.slot);
                }
            }
        }
    }

    #[test]
    fn pricing_caps_only_shortened_dynamic_single_stream_steps() {
        for raw in 0..=8 {
            for kept in 0..=raw {
                assert_eq!(may_chain(true, false, 1, raw, kept), kept != 0 && raw == kept);
                for (priced, fixed, active) in [(true, true, 1), (true, false, 2), (false, false, 1)] {
                    assert_eq!(may_chain(priced, fixed, active, raw, kept), kept != 0);
                }
            }
        }
    }

    #[test]
    fn tally_refill_credit_only_beyond_the_neural_prefix() {
        let mut s = ChainStats::default();
        s.record(5, 3, 7, 3, true);
        s.record(5, 4, 6, 5, false);
        s.record(5, 5, 7, 7, false);
        s.record(5, 2, 2, 0, false);
        assert_eq!((s.steps, s.raw, s.kept, s.hits, s.cuts), (4, 20, 14, 12, 3));
        assert_eq!((s.extra, s.extra_hits), (8, 3));
        assert_eq!((s.refill, s.refill_hits, s.same_first), (6, 1, 1));
    }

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
