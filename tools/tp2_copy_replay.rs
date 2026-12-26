//! Called by tp2_copy_replay.py, which supplies the live host controller.
use mover_exec::sam::{
    CorpusSam, SAM_CHAIN_MAX, SAM_MIN_MATCH_CHAIN, SAM_MIN_MATCH_STANDALONE, SpecMemory,
    SuffixAutomaton, sam_chain_budget,
};
use mover_exec::spec::{MAX_SPEC_K, verify_speculative_greedy};
use std::io::{self, BufRead};

include!("controller.rs");

struct Prior {
    corpus: CorpusSam,
    memory: SpecMemory,
}

fn record(
    policy: &str,
    pos: usize,
    prefix: usize,
    source: &str,
    matched: usize,
    tokens: &[u32],
    future: &[u32],
) {
    if tokens.is_empty() {
        return;
    }
    // Reserve a bonus/correction token as in tp2_bench. A chain is scored only
    // after reaching its first row, so its marginal yield is accepted, not +1.
    assert!(tokens.len() < future.len());
    let winners: Vec<_> = future[..=tokens.len()].iter().copied().map(Some).collect();
    let got = verify_speculative_greedy(tokens, &winners, tokens.len() as u32, None, future.len())
        .unwrap();
    assert_eq!(got.emitted, future[..got.emitted.len()]);
    assert_eq!(got.emitted.len(), got.accepted_drafts as usize + 1);
    println!(
        "{policy} {pos} {prefix} {source} {matched} {} {}",
        tokens
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
        got.accepted_drafts
    );
}

fn replay(prompt: &[u32], generated: &[u32], prior: &Prior, standalone_only: bool) {
    let mut ctrl = PldSpecController::new(2, 272, 288).unwrap();
    let mut exact = SuffixAutomaton::new();
    ctrl.append_tokens(prompt);
    exact.append_slice(prompt);
    for pos in 1..generated.len() - 1 {
        // Only committed history enters the request indices. Position 1
        // follows the initial token already emitted by prefill.
        ctrl.append_tokens(&generated[pos - 1..pos]);
        exact.append(generated[pos - 1]);
        let future = &generated[pos..];
        let cap = MAX_SPEC_K.min((future.len() - 1) as u32);
        let tail = ctrl.sam.tail_slice().to_vec();
        let mut skip = false;
        // Unknown preceding step outcomes. Evaluate the two possible PLD caps.
        for (policy, full, strict, exact_only) in [
            ("base5", false, false, false),
            ("base8", true, false, false),
            ("strict5", false, true, false),
            ("strict8", true, true, false),
            ("exact5", false, false, true),
            ("exact8", true, false, true),
        ] {
            if standalone_only && strict {
                continue;
            }
            ctrl.pld.observe_pld_outcome(1, u32::from(full));
            ctrl.c1_strict_copy = strict;
            ctrl.c1_exact_sam = exact_only;
            let room = cap.min(ctrl.pld.max_k());
            let local = ctrl.propose_pld(1, cap);
            if !local.is_empty() {
                let (matched, seq) =
                    exact.propose_standalone(SAM_MIN_MATCH_STANDALONE, room as usize);
                let (source, len) = if !strict && seq.len() >= 2 {
                    assert_eq!(local, seq);
                    ("exact", matched)
                } else if !strict
                    && !exact_only
                    && !ctrl.sam.propose_standalone(room as usize).is_empty()
                {
                    assert_eq!(local, ctrl.sam.propose_standalone(room as usize));
                    ("skeleton", 0)
                } else {
                    let p = ctrl.pld.propose(room);
                    assert_eq!(local, p.tokens);
                    ("pld", p.match_len as usize)
                };
                record(policy, pos, 0, source, len, &local, future);
                skip |= !strict && !exact_only;
                continue;
            }
            let corpus = ctrl.propose_corpus_skip(&prior.corpus, 1, cap);
            if !corpus.is_empty() {
                let p = prior.corpus.propose_skip_with_match(&tail, cap);
                record(
                    policy,
                    pos,
                    0,
                    "corpus",
                    p.match_len as usize,
                    &corpus,
                    future,
                );
                skip |= !strict && !exact_only;
                continue;
            }
            let mem = ctrl.propose_spec_memory_skip(&prior.memory, 1, cap);
            if !mem.is_empty() {
                let p = prior.memory.propose_skip_with_match(&tail, cap);
                record(policy, pos, 0, "memory", p.match_len as usize, &mem, future);
                skip |= !strict && !exact_only;
            }
        }
        // Audit mode uses future tokens only to score a finished standalone
        // proposal. Its chain costs come from the recorded verification rows.
        if standalone_only || skip {
            continue;
        }
        // Hypothetical *correct* neural prefixes. The suffix being scored is
        // never passed to the proposer. No cold throttling in this experiment.
        ctrl.c1_strict_copy = false;
        for (policy, exact_only) in [("chain", false), ("chain_exact", true)] {
            ctrl.c1_exact_sam = exact_only;
            for depth in 1..cap {
                let budget = sam_chain_budget(1, depth, SAM_CHAIN_MAX, cap, 0) as usize;
                let (prefix, suffix) = future.split_at(depth as usize);
                let local = ctrl.chain_sam_after_dspark(1, prefix, cap);
                if !local.is_empty() {
                    let query = [&tail[..], prefix].concat();
                    let (m, seq) = exact.extend_chain(&query, SAM_MIN_MATCH_CHAIN, budget);
                    let (source, matched) = if seq.len() >= 2 {
                        assert_eq!(local, seq);
                        ("exact", m)
                    } else {
                        assert!(!exact_only);
                        ("skeleton", 0)
                    };
                    record(policy, pos, prefix.len(), source, matched, &local, suffix);
                    continue;
                }
                let corpus = ctrl.chain_corpus_after_dspark(&prior.corpus, 1, prefix, cap);
                if !corpus.is_empty() {
                    record(policy, pos, prefix.len(), "corpus", 0, &corpus, suffix);
                } else {
                    let mem = ctrl.chain_spec_memory_after_dspark(&prior.memory, 1, prefix, cap);
                    record(policy, pos, prefix.len(), "memory", 0, &mem, suffix);
                }
            }
        }
    }
}

fn parse(s: &str) -> Vec<u32> {
    s.split(',').map(|word| word.parse().unwrap()).collect()
}

fn main() {
    let standalone_only = std::env::args().nth(1).as_deref() == Some("--standalone-only");
    let mut prior = Prior {
        corpus: CorpusSam::new(),
        memory: SpecMemory::new(),
    };
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let (a, b) = line.split_once('|').unwrap();
        let (prompt, generated) = (parse(a), parse(b));
        println!("@{i}");
        replay(&prompt, &generated, &prior, standalone_only);
        prior.corpus.append_turn_committed(&prompt);
        prior.corpus.append_committed(&generated);
        prior.memory.ingest_committed(&prompt);
        prior.memory.ingest_committed(&generated);
    }
}
