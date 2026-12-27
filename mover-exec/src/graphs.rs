//! Unified TP1–TP4 CUDA graph capture & eligibility cache (`passes/graphs.rs`).
//!
//! Eliminates the TP1/TP2 `!recording()` graph blocker by gating graph capture
//! cleanly on the cross-track `CollectiveCapabilities` and
//! `PagingGraphEligibility` contracts:
//! - TP1 (local identity) and TP2/TP3/TP4 (GPU-direct ring) are graph-capturable.
//! - All-resident hits (`all_resident_hit`) and GPU-doorbell cold paths
//!   (`gpu_doorbell_cold`) are graph-capturable with ZERO host `stream.finish()`.
//! - Only a genuine non-capturable host miss falls back to eager execution,
//!   leaving previously captured hot-hit graphs intact in the cache.

use crate::topology::{CollectiveCapabilities, ENGRAM_LAYERS, PagingGraphEligibility, WorldSize};
use mover_common::error::Result;
use std::collections::HashMap;

/// Maximum cached CUDA graphs (`kDefaultMaxEntries` in `passes/graphs.rs`).
pub const MAX_GRAPH_ENTRIES: usize = 192;
/// Warmup runs before capturing a non-canonical decode width (`kNonCanonicalWarmupHits`).
pub const RARE_WARMUP_HITS: u32 = 2;
/// The three decode graph segments split at Engram layers 1 and 14.
pub const DECODE_SEGMENTS: [u32; 3] = [0, ENGRAM_LAYERS[0], ENGRAM_LAYERS[1]];

/// Whether a decode pass carries speculative drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftMode {
    No,
    Yes,
}

/// Shape signature that determines identical kernel launches inside a decode segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeShapeKey {
    pub world: WorldSize,
    pub first_layer: u32,
    pub rows: u32,
    pub short: bool,
    pub all_halved: bool,
    pub all_whole: bool,
    pub mixed: bool,
    pub some_far: bool,
    pub all_far: bool,
    pub drafts: DraftMode,
    pub engram_way: u8,
}

impl DecodeShapeKey {
    /// Whether this decode width is a canonical hot bucket (`is_canonical_decode_bucket`).
    pub const fn is_usual(&self) -> bool {
        match self.rows {
            0..=8
            | 12
            | 16
            | 20
            | 24
            | 28
            | 32
            | 36
            | 40
            | 48
            | 56
            | 64
            | 80
            | 96
            | 128
            | 160
            | 192 => true,
            9..=48 => matches!(self.drafts, DraftMode::Yes),
            _ => false,
        }
    }
}

/// Result of evaluating whether a decode segment can capture/replay a CUDA graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphGateOutcome {
    /// Eligible for capture and replay (zero host `stream.finish()` in hot loop).
    Capturable,
    /// Collective layer requires host sync (non-GPU-direct fallback).
    BlockedByCollective,
    /// Genuine non-capturable host expert miss; fall back to eager for this step only.
    EagerHostMiss,
    /// World size mismatch between collective and execution config (fail-closed).
    TopologyMismatch,
}

impl GraphGateOutcome {
    #[inline]
    pub const fn is_capturable(self) -> bool {
        matches!(self, Self::Capturable)
    }
}

/// Pure, deterministic CUDA graph eligibility gate matching `tp_exec/src/lib.rt::is_graph_eligible`.
pub const fn evaluate_graph_gate(
    world: WorldSize,
    collective: CollectiveCapabilities,
    paging: PagingGraphEligibility,
) -> GraphGateOutcome {
    if collective.world_size != world.as_u8() {
        return GraphGateOutcome::TopologyMismatch;
    }
    let collective_ok = match world {
        WorldSize::One => collective.graph_capturable,
        WorldSize::Two | WorldSize::Three | WorldSize::Four => {
            collective.gpu_direct && collective.graph_capturable
        }
    };
    if !collective_ok {
        return GraphGateOutcome::BlockedByCollective;
    }
    let paging_ok = (paging.all_resident_hit || paging.gpu_doorbell_cold) && paging.graph_capturable;
    if !paging_ok {
        return GraphGateOutcome::EagerHostMiss;
    }
    GraphGateOutcome::Capturable
}

/// Action taken by `DecodeGraphCache::execute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphAction {
    /// Replayed an existing captured graph (zero host sync).
    Replayed,
    /// Captured a new graph and replayed it.
    CapturedAndReplayed,
    /// Ran eagerly during non-canonical width warmup (`seen < RARE_WARMUP_HITS`).
    EagerWarmup,
    /// Ran eagerly because the gate reported a non-capturable condition (e.g., host miss).
    EagerBypass(GraphGateOutcome),
}

struct Entry<G> {
    graph: G,
    last_used: u64,
}

/// Portable CUDA graph cache generic over the backend graph handle `G`.
pub struct DecodeGraphCache<G> {
    kept: HashMap<DecodeShapeKey, Entry<G>>,
    seen: HashMap<DecodeShapeKey, u32>,
    runs: u64,
    capacity: usize,
    replays: u64,
    captures: u64,
    bypasses: u64,
}

impl<G> Default for DecodeGraphCache<G> {
    fn default() -> Self {
        Self::with_capacity(MAX_GRAPH_ENTRIES)
    }
}

impl<G> DecodeGraphCache<G> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            kept: HashMap::new(),
            seen: HashMap::new(),
            runs: 0,
            capacity: capacity.max(1),
            replays: 0,
            captures: 0,
            bypasses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.kept.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (self.replays, self.captures, self.bypasses)
    }

    /// Execute a decode segment across TP1–TP4 using the graph gate.
    ///
    /// - If `gate != Capturable`, runs `run_eager` without touching or evicting
    ///   existing captured graphs.
    /// - If `key` is cached, replays it immediately via `replay`.
    /// - If `key` is non-usual and seen fewer than `RARE_WARMUP_HITS` times, runs
    ///   `run_eager`.
    /// - Otherwise captures via `capture`, evicting the oldest non-usual (then
    ///   oldest usual) entry if at capacity, and replays via `replay`.
    pub fn execute(
        &mut self,
        key: DecodeShapeKey,
        gate: GraphGateOutcome,
        run_eager: impl FnOnce() -> Result<()>,
        capture: impl FnOnce() -> Result<G>,
        replay: impl FnOnce(&G) -> Result<()>,
    ) -> Result<GraphAction> {
        self.runs += 1;
        if !gate.is_capturable() {
            self.bypasses += 1;
            run_eager()?;
            return Ok(GraphAction::EagerBypass(gate));
        }
        if let Some(entry) = self.kept.get_mut(&key) {
            entry.last_used = self.runs;
            self.replays += 1;
            replay(&entry.graph)?;
            return Ok(GraphAction::Replayed);
        }
        if !key.is_usual() {
            let count = self.seen.entry(key).or_default();
            if *count < RARE_WARMUP_HITS {
                *count += 1;
                run_eager()?;
                return Ok(GraphAction::EagerWarmup);
            }
        }
        let graph = capture()?;
        if self.kept.len() >= self.capacity {
            if let Some(victim) = self
                .kept
                .iter()
                .min_by_key(|(k, e)| (k.is_usual(), e.last_used))
                .map(|(k, _)| *k)
            {
                self.kept.remove(&victim);
            }
        }
        self.captures += 1;
        replay(&graph)?;
        self.kept.insert(key, Entry { graph, last_used: self.runs });
        Ok(GraphAction::CapturedAndReplayed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key(world: WorldSize, rows: u32, first_layer: u32) -> DecodeShapeKey {
        DecodeShapeKey {
            world,
            first_layer,
            rows,
            short: false,
            all_halved: true,
            all_whole: true,
            mixed: false,
            some_far: false,
            all_far: false,
            drafts: DraftMode::No,
            engram_way: 0,
        }
    }

    #[test]
    fn all_four_topologies_capture_on_resident_hit_and_gpu_doorbell() {
        for world in WorldSize::ALL {
            let coll = CollectiveCapabilities::for_world(world);
            let resident = PagingGraphEligibility::new(true, false, false, world.min_layer_cap());
            let doorbell = PagingGraphEligibility::new(false, true, false, world.min_layer_cap());
            let host_miss = PagingGraphEligibility::new(false, false, false, world.min_layer_cap());

            assert_eq!(evaluate_graph_gate(world, coll, resident), GraphGateOutcome::Capturable);
            assert_eq!(evaluate_graph_gate(world, coll, doorbell), GraphGateOutcome::Capturable);
            assert_eq!(evaluate_graph_gate(world, coll, host_miss), GraphGateOutcome::EagerHostMiss);
        }
    }

    #[test]
    fn host_miss_bypasses_eagerly_without_evicting_hot_graphs() {
        let mut cache = DecodeGraphCache::<u32>::with_capacity(4);
        let key = sample_key(WorldSize::Two, 6, 0);
        let coll = CollectiveCapabilities::for_world(WorldSize::Two);
        let hot = PagingGraphEligibility::new(true, false, false, 192);
        let miss = PagingGraphEligibility::new(false, false, false, 192);

        let a1 = cache
            .execute(key, evaluate_graph_gate(WorldSize::Two, coll, hot), || Ok(()), || Ok(42), |g| {
                assert_eq!(*g, 42);
                Ok(())
            })
            .unwrap();
        assert_eq!(a1, GraphAction::CapturedAndReplayed);

        let mut eager_ran = false;
        let a2 = cache
            .execute(
                key,
                evaluate_graph_gate(WorldSize::Two, coll, miss),
                || {
                    eager_ran = true;
                    Ok(())
                },
                || unreachable!("must not capture on host miss"),
                |_| unreachable!("must not replay on host miss"),
            )
            .unwrap();
        assert_eq!(a2, GraphAction::EagerBypass(GraphGateOutcome::EagerHostMiss));
        assert!(eager_ran);
        assert_eq!(cache.len(), 1);

        // Next hot hit replays immediately without re-capturing.
        let a3 = cache
            .execute(
                key,
                evaluate_graph_gate(WorldSize::Two, coll, hot),
                || unreachable!(),
                || unreachable!(),
                |g| {
                    assert_eq!(*g, 42);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(a3, GraphAction::Replayed);
        assert_eq!(cache.stats(), (1, 1, 1));
    }

    #[test]
    fn rare_width_warms_up_twice_and_evicts_before_usual() {
        let mut cache = DecodeGraphCache::<u32>::with_capacity(2);
        let usual_a = sample_key(WorldSize::One, 6, 0);
        let usual_b = sample_key(WorldSize::One, 16, 0);
        let rare = sample_key(WorldSize::One, 17, 0);
        assert!(usual_a.is_usual() && !rare.is_usual());

        // Warm up rare twice -> EagerWarmup, third time captures.
        for _ in 0..RARE_WARMUP_HITS {
            let a = cache
                .execute(rare, GraphGateOutcome::Capturable, || Ok(()), || Ok(1), |_| Ok(()))
                .unwrap();
            assert_eq!(a, GraphAction::EagerWarmup);
        }
        assert_eq!(
            cache
                .execute(rare, GraphGateOutcome::Capturable, || Ok(()), || Ok(1), |_| Ok(()))
                .unwrap(),
            GraphAction::CapturedAndReplayed
        );
        assert_eq!(
            cache
                .execute(usual_a, GraphGateOutcome::Capturable, || Ok(()), || Ok(2), |_| Ok(()))
                .unwrap(),
            GraphAction::CapturedAndReplayed
        );
        // Inserting usual_b must evict `rare` (non-usual) rather than `usual_a`.
        assert_eq!(
            cache
                .execute(usual_b, GraphGateOutcome::Capturable, || Ok(()), || Ok(3), |_| Ok(()))
                .unwrap(),
            GraphAction::CapturedAndReplayed
        );
        assert_eq!(cache.len(), 2);
        assert!(cache.kept.contains_key(&usual_a));
        assert!(cache.kept.contains_key(&usual_b));
        assert!(!cache.kept.contains_key(&rare));
    }

    #[test]
    fn concurrent_c1_to_c8_up_to_48_verify_rows_capture_on_first_run() {
        let coll = CollectiveCapabilities::for_world(WorldSize::Two);
        let hot = PagingGraphEligibility::new(true, false, false, 192);
        let gate = evaluate_graph_gate(WorldSize::Two, coll, hot);
        assert_eq!(gate, GraphGateOutcome::Capturable);

        let mut cache = DecodeGraphCache::<u32>::default();
        // Every C=1..=8 speculative verify width (1..=48 rows) AND C=1..=8 K=0 (1..=8 rows)
        // must be a canonical hot bucket (`is_usual() == true`) and capture on the 1st run.
        for c in 1..=8u32 {
            // K=0 decode (rows = c)
            let k0 = sample_key(WorldSize::Two, c, 0);
            assert!(k0.is_usual(), "C={c} K=0 must be usual");
            // Speculative decode (rows = c * (k + 1) up to 48)
            let max_k = if c <= 2 { 7 } else { 5 };
            for k in 1..=max_k {
                let rows = c * (k + 1);
                assert!(rows <= 48);
                let mut key = sample_key(WorldSize::Two, rows, 0);
                key.drafts = DraftMode::Yes;
                assert!(key.is_usual(), "C={c} K={k} (rows={rows}) must be usual");
                let act = cache.execute(key, gate, || unreachable!(), || Ok(rows), |_| Ok(())).unwrap();
                assert!(matches!(act, GraphAction::CapturedAndReplayed | GraphAction::Replayed));
            }
        }
        // Full 8-stream × 6-row = 48-row shape across all 3 decode segments [0, 1, 14] replays cleanly.
        for first_layer in DECODE_SEGMENTS {
            let mut key = sample_key(WorldSize::Two, 48, first_layer);
            key.drafts = DraftMode::Yes;
            let a1 = cache.execute(key, gate, || unreachable!(), || Ok(48), |_| Ok(())).unwrap();
            let a2 = cache.execute(key, gate, || unreachable!(), || unreachable!(), |_| Ok(())).unwrap();
            assert!(matches!(a1, GraphAction::CapturedAndReplayed | GraphAction::Replayed));
            assert_eq!(a2, GraphAction::Replayed);
        }
    }
}
