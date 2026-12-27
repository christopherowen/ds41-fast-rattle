//! Optional C=1 observation of normal decode, including steps before a replay
//! target. No extra device work or collectives. Print only after timing ends.

use super::{Proposal, Rows};
use mover::mover::MoverPagingSummary;
use std::fmt::Write;

const BASIS: u64 = 0xcbf2_9ce4_8422_2325;

fn mix(mut hash: u64, word: u32) -> u64 {
    for byte in word.to_le_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub(super) fn words(ids: &[u32]) -> u64 {
    ids.iter().copied().fold(BASIS, mix)
}

/// Include fork positions and delimiters, excluding rank-local page addresses.
pub(super) fn parts(parts: &[Rows]) -> u64 {
    let mut hash = BASIS;
    for part in parts {
        hash = mix(mix(hash, part.slot), part.from);
        for ids in [&part.tokens, &part.drafts] {
            hash = mix(hash, ids.len() as u32);
            hash = ids.iter().copied().fold(hash, mix);
        }
    }
    hash
}

pub(super) struct Step {
    pub timed: bool,
    pub end: usize,
    pub source: Proposal,
    pub proposed: usize,
    pub accepted: usize,
    pub rows: usize,
    pub prior_cold: u32,
    pub inputs: u64,
    pub winners: u64,
    pub stats: MoverPagingSummary,
}

fn render(rank: u32, name: &str, trace: &[Step], ids: &[u32]) -> String {
    let mut out = String::new();
    let mut start = 1;
    for (step, entry) in trace.iter().enumerate() {
        let Step {
            timed,
            end,
            source,
            proposed,
            accepted,
            rows,
            prior_cold,
            inputs,
            winners,
            stats,
        } = entry;
        writeln!(
            out,
            "TP2_STEP_TRACE rank={rank} name={name} step={step} timed={timed} start={start} end={end} \
             source={source:?} proposed={proposed} rows={rows} accepted={accepted} prior_cold_q16={prior_cold} \
             inputs={inputs:016x} winners={winners:016x} hot={} cold={} loan={} pf_hits={} resumed_bytes={} nvme_us={}",
            stats.hot_experts,
            stats.cold_experts,
            stats.loan_slots,
            stats.prefetch_hits,
            stats.resumed_bytes,
            stats.nvme_us,
        )
        .unwrap();
        start = *end;
    }
    // Include the prefill winner even if EOS supplied the entire answer.
    write!(
        out,
        "TP2_STEP_TRACE_END rank={rank} name={name} steps={} ids=",
        trace.len()
    )
    .unwrap();
    for (i, token) in ids.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        write!(out, "{token}").unwrap();
    }
    out.push('\n');
    out
}

pub(super) fn report(rank: u32, name: &str, trace: &[Step], ids: &[u32]) {
    eprint!("{}", render(rank, name, trace, ids));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguish_forks_and_draft_boundaries_but_ignore_physical_pages() {
        let row = |from, tokens: Vec<u32>, drafts: Vec<u32>, page| Rows {
            slot: 0,
            from,
            tokens,
            drafts,
            tables: std::array::from_fn(|_| vec![page]),
            same: [0; 4],
        };
        let first = parts(&[row(193, vec![1], vec![2, 3], 33)]);
        assert_eq!(first, parts(&[row(193, vec![1], vec![2, 3], 15)]));
        assert_ne!(first, parts(&[row(192, vec![1], vec![2, 3], 33)]));
        assert_ne!(first, parts(&[row(193, vec![1, 2], vec![3], 33)]));
        assert_ne!(words(&[4, 5]), words(&[5, 4]));
    }

    #[test]
    fn trace_spans_prefill_warmup_and_measured_outputs() {
        let step = |end, timed| Step {
            timed,
            end,
            source: Proposal::Neural,
            proposed: 5,
            accepted: end - 2,
            rows: 3,
            prior_cold: 287,
            inputs: 15,
            winners: 1,
            stats: MoverPagingSummary {
                hot_experts: 401,
                cold_experts: 12,
                prefetch_hits: 1,
                resumed_bytes: 524288,
                ..Default::default()
            },
        };
        let log = render(1, "example", &[step(2, false), step(4, true)], &[1, 2, 3, 4]);
        assert!(log.contains("step=0 timed=false start=1 end=2"));
        assert!(log.contains("step=1 timed=true start=2 end=4"));
        assert!(log.contains("hot=401 cold=12 loan=0 pf_hits=1 resumed_bytes=524288"));
        assert!(log.ends_with("steps=2 ids=1,2,3,4\n"));
        assert_eq!(
            render(0, "test", &[], &[7]),
            "TP2_STEP_TRACE_END rank=0 name=test steps=0 ids=7\n"
        );
    }
}
