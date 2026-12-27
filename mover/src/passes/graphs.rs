//! The graphs of decode passes. `DecodeGraphCache`.

use crate::device::{Graph, Stream};
use crate::error::Result;
use crate::pass::{Alike, Drafts};
use std::collections::HashMap;

/// How many graphs are kept. `kDefaultMaxEntries`.
const MOST: usize = 192;
/// How often a width that few passes have runs without a graph. `kNonCanonicalWarmupHits`.
const RARE: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The first layer in the graph.
    pub first: usize,
    pub alike: Alike,
    /// What the Engram makes in it.
    pub engram: u8,
    /// Whether it ends with the choice of the tokens, if it has the last layer.
    pub chooses: bool,
}

struct Kept {
    graph: Graph,
    used: u64,
}

#[derive(Default)]
pub struct Graphs {
    kept: HashMap<Key, Kept>,
    /// How often a rare one ran without a graph.
    seen: HashMap<Key, u32>,
    runs: u64,
    replays: u64,
    captures: u64,
    eager: u64,
}

/// Cross-track CUDA graph eligibility gate (`PARITY_PLAN.md` Section 5 & `tp_exec/src/lib.rt::is_graph_eligible`).
/// Allows graph capture across TP1–TP4 whenever collectives are zero-host-sync (TP1 identity or TP2/3/4 GPU-direct)
/// and expert paging is on the GPU-resident hit fast path or GPU-doorbell cold path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphGate {
    pub world_size: u8,
    pub gpu_direct: bool,
    pub collective_capturable: bool,
    pub all_resident_hit: bool,
    pub gpu_doorbell_cold: bool,
}

impl GraphGate {
    /// Default all-resident GPU-direct gate for TP4 (and TP3).
    pub const fn tp4_resident() -> Self {
        Self::for_world(4, true, true, false)
    }

    pub const fn for_world(
        world_size: u8,
        gpu_direct: bool,
        all_resident_hit: bool,
        gpu_doorbell_cold: bool,
    ) -> Self {
        Self {
            world_size,
            gpu_direct,
            collective_capturable: world_size == 1 || gpu_direct,
            all_resident_hit,
            gpu_doorbell_cold,
        }
    }

    /// Build a cross-track `GraphGate` directly from `tp-collective`'s `CollectiveCapabilities`
    /// and `tp-paging`'s `PagingGraphEligibility` (`PARITY_PLAN.md` Section 5).
    pub const fn from_contracts(
        collective: &mover_ring::topology::CollectiveCapabilities,
        paging: &crate::layers::experts::offload::PagingGraphEligibility,
    ) -> Self {
        Self {
            world_size: collective.world_size,
            gpu_direct: collective.gpu_direct,
            collective_capturable: collective.graph_capturable,
            all_resident_hit: paging.all_resident_hit,
            gpu_doorbell_cold: paging.gpu_doorbell_cold,
        }
    }

    /// True iff this decode segment can be captured and replayed without host `stream.finish()`.
    #[inline]
    pub const fn is_capturable(&self) -> bool {
        let valid_world = self.world_size >= 1 && self.world_size <= 4;
        let collective_ok = (self.world_size == 1 || self.gpu_direct) && self.collective_capturable;
        let paging_ok = self.all_resident_hit || self.gpu_doorbell_cold;
        valid_world && collective_ok && paging_ok
    }
}

impl Graphs {
    /// Number of captured decode graphs currently cached.
    pub fn len(&self) -> usize {
        self.kept.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    /// `(cached_entries, replays, captures, eager_runs)`.
    pub fn stats(&self) -> (usize, u64, u64, u64) {
        (self.kept.len(), self.replays, self.captures, self.eager)
    }

    /// Runs what `give` puts on a stream, and that is always the same for a key. If there is a graph of it, `give`
    /// isn't called. `exec_decode_segment`.
    ///
    /// What it changes of the mover's own state has to be as before when it ends, since a graph doesn't change that.
    pub fn run(&mut self, stream: &Stream, key: Key, give: impl FnOnce() -> Result<()>) -> Result<()> {
        self.run_gated(stream, key, GraphGate::tp4_resident(), give)
    }

    /// Unified TP1–TP4 graph runner gated on `GraphGate`.
    /// When a genuine non-capturable host expert miss occurs (`!gate.is_capturable()`), executes `give` eagerly
    /// without invalidating or evicting previously captured hot-hit graphs.
    pub fn run_gated(
        &mut self,
        stream: &Stream,
        key: Key,
        gate: GraphGate,
        give: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.runs += 1;
        if !gate.is_capturable() || crate::decode_timing::eager(stream) {
            self.eager += 1;
            return give();
        }
        if let Some(kept) = self.kept.get_mut(&key) {
            kept.used = self.runs;
            self.replays += 1;
            return stream.run(&kept.graph);
        }
        if !is_usual(&key) {
            let seen = self.seen.entry(key).or_default();
            if *seen < RARE {
                *seen += 1;
                self.eager += 1;
                return give();
            }
        }
        // If there is no graph, the original goes on without one on this rank alone. Here the mover stops.
        let graph = stream.capture(give)?;
        if self.kept.len() >= MOST {
            let oldest = self.kept.iter().min_by_key(|(key, kept)| (is_usual(key), kept.used)).map(|(key, _)| *key);
            oldest.map(|key| self.kept.remove(&key));
        }
        self.captures += 1;
        let kept = self.kept.entry(key).insert_entry(Kept { graph, used: self.runs });
        stream.run(&kept.get().graph)
    }
}

/// Whether many passes have such a width. `is_canonical_decode_bucket` and `hot_bucket`.
/// Every `C = 1..=8` speculative decode verify width (`1..=48` rows) and every `C = 1..=8` K=0 width (`1..=8` rows)
/// is canonical and captures on the 1st run without rare-width warmup delay.
pub const fn is_usual_width(rows: usize, has_drafts: bool) -> bool {
    match rows {
        ..=8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 40 | 48 | 56 | 64 | 80 | 96 | 128 | 160 | 192 => true,
        9..=48 => has_drafts,
        _ => false,
    }
}

fn is_usual(key: &Key) -> bool {
    is_usual_width(key.alike.rows, key.alike.drafts != Drafts::No)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c1_to_c8_up_to_48_verify_rows_are_canonical_hot_buckets() {
        for c in 1..=8usize {
            assert!(is_usual_width(c, false), "C={c} K=0 must be canonical");
            let max_k = if c <= 2 { 7 } else { 5 };
            for k in 1..=max_k {
                let rows = c * (k + 1);
                assert!(rows <= 48);
                assert!(is_usual_width(rows, true), "C={c} K={k} (rows={rows}) must be canonical");
            }
        }
        assert!(is_usual_width(48, false));
        assert!(is_usual_width(48, true));
    }
}
