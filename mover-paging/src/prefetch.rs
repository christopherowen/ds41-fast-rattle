//! Async promotion stream (`PROMO_STREAM` / `EARLY_PROMOTE`), cross-layer lookahead predictor
//! (`LOOKAHEAD_MAX` / `OFFLOAD_ROUTER_PRED`), and wave-based prefill streaming (`PREFILL_STREAM`).
//!
//! Mirrors `include/ds41_tp2_cross_layer_lookahead.hpp`, `include/ds41_tp2_prefill_stream.hpp`,
//! and `Tp2PromotionRecord` in `include/ds41_tp2_doorbell_abi.hpp`.

use crate::directory::{ExpertResidency, INVALID_EXPERT};
use crate::{BITMAP_WORDS, EXPERTS, LAYERS, WorldSize, err};
use mover_common::error::{Error, Result};
use std::collections::VecDeque;

/// Maximum history-based lookahead guesses per layer (`DS41_TP2_LOOKAHEAD_MAX`).
pub const LOOKAHEAD_MAX_EXPERTS: usize = 4;
/// Maximum next-layer router lookahead guesses per layer on TP1 (`DS41_OFFLOAD_ROUTER_PRED_K`).
pub const ROUTER_PRED_DEFAULT_K: usize = 5;
/// Maximum capacity of a single `LookaheadPlan` (doorbell hint width).
pub const LOOKAHEAD_PLAN_CAPACITY: usize = 6;
/// Minimum wave slots for `PrefillStream`.
pub const PREFILL_STREAM_MIN_SLOTS: usize = 4;

/// Resolves `DS41_TP2_LOOKAHEAD_MAX` (Mode A only; default 4 on TP2, 0 on TP1/TP3/TP4).
pub fn resolve_lookahead_max(raw: Option<&str>, is_mode_a: bool, world: WorldSize) -> usize {
    if !is_mode_a || !world.uses_nvme_offload() {
        return 0;
    }
    let fallback = if world == WorldSize::Two { LOOKAHEAD_MAX_EXPERTS } else { 0 };
    let Some(s) = raw else { return fallback };
    if s.is_empty() {
        return fallback;
    }
    match s.parse::<usize>() {
        Ok(v) => v.min(LOOKAHEAD_MAX_EXPERTS),
        Err(_) => fallback,
    }
}

/// Probation slots required for `max_guesses` per layer (double-buffered for L and L+1).
pub const fn probation_slots_for(max_guesses: usize) -> usize {
    2 * max_guesses
}

/// Next-layer edge table: up to 4 target experts per `(layer, src)` with 7-bit weight in 1/128.
#[derive(Clone, Debug)]
struct NextLayerEdges {
    // [LAYERS * EXPERTS * 4]
    edge: Vec<u16>,
}

impl NextLayerEdges {
    const PER_EXPERT: usize = 4;
    const EMPTY: u16 = 0xFFFF;
    const WEIGHT_SHIFT: u32 = 9;
    const WEIGHT_MAX: u32 = 127;
    const WEIGHT_NEW: u32 = 16; // 1/8
    const WEIGHT_WEAK: u32 = 13; // below 1/10

    fn new() -> Self {
        Self { edge: vec![Self::EMPTY; LAYERS * EXPERTS * Self::PER_EXPERT] }
    }

    fn clear(&mut self) {
        self.edge.fill(Self::EMPTY);
    }

    #[inline]
    fn pack(eid: u16, weight: u32) -> u16 {
        ((weight.min(Self::WEIGHT_MAX) << Self::WEIGHT_SHIFT) as u16) | (eid & 0x1FF)
    }

    #[inline]
    fn eid_of(e: u16) -> u16 {
        e & 0x1FF
    }

    #[inline]
    fn weight_of(e: u16) -> u32 {
        u32::from(e) >> Self::WEIGHT_SHIFT
    }

    #[inline]
    fn strength(e: u16) -> u32 {
        if e == Self::EMPTY { 0 } else { Self::weight_of(e) + 1 }
    }

    fn row_mut(&mut self, layer: usize, src: u16) -> &mut [u16] {
        let idx = (layer * EXPERTS + src as usize) * Self::PER_EXPERT;
        &mut self.edge[idx..idx + Self::PER_EXPERT]
    }

    fn row(&self, layer: usize, src: u16) -> &[u16] {
        let idx = (layer * EXPERTS + src as usize) * Self::PER_EXPERT;
        &self.edge[idx..idx + Self::PER_EXPERT]
    }

    fn learn(&mut self, layer: usize, src: u16, active: &[u64; BITMAP_WORDS], cold: &[u16]) {
        let row = self.row_mut(layer, src);
        for entry in row.iter_mut() {
            if *entry == Self::EMPTY {
                continue;
            }
            let e = Self::eid_of(*entry);
            let w = Self::weight_of(*entry);
            let used = ((active[(e as usize) >> 6] >> ((e as usize) & 63)) & 1) != 0;
            let next_w = if used {
                w + (Self::WEIGHT_MAX - w + 8) / 16
            } else {
                w - (w + 15) / 16
            };
            *entry = Self::pack(e, next_w);
        }
        for &c in cold {
            let mut weakest = 0usize;
            let mut known = false;
            for k in 0..Self::PER_EXPERT {
                if row[k] != Self::EMPTY && Self::eid_of(row[k]) == c {
                    known = true;
                    break;
                }
                if Self::strength(row[k]) < Self::strength(row[weakest]) {
                    weakest = k;
                }
            }
            if !known && Self::strength(row[weakest]) <= Self::WEIGHT_WEAK {
                row[weakest] = Self::pack(c, Self::WEIGHT_NEW);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookaheadPlan {
    pub layer: usize,
    pub count: usize,
    pub eids: [u16; LOOKAHEAD_PLAN_CAPACITY],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookaheadStats {
    pub guesses: u64,
    pub guesses_right: u64,
    pub planned: u64,
    pub planned_right: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Guess {
    eid: u16,
    confidence: u32,
    planned: bool,
}

/// Deterministic integer next-layer predictor (`Tp2NextLayerPredictor`).
/// Strictly read-only on `ExpertResidency`: predictions NEVER mutate residency, eviction, or computed weights.
#[derive(Clone, Debug)]
pub struct NextLayerPredictor {
    edges: NextLayerEdges,
    hit_rate: [u32; Self::CONFIDENCE_BINS],
    bin_samples: [u32; Self::CONFIDENCE_BINS],
    guesses: [Guess; LOOKAHEAD_MAX_EXPERTS],
    num_guesses: usize,
    prev: Vec<u16>,
    prev_layer: usize,
    stats: LookaheadStats,
}

impl Default for NextLayerPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl NextLayerPredictor {
    pub const CONFIDENCE_BINS: usize = 16;
    pub const ONE: u32 = 1 << 16;
    /// 6.25% hit-rate gate: break-even for `512 KiB` (`~80 us`) preemptible `DoorbellUring` reads
    /// (`0.08 ms` preemption tail / `1.35 ms` hit savings = `5.9%`), unlocking real `C=1` prefetch
    /// hits (`8-15%` sparse cold precision) while still rejecting noisy cold bins.
    pub const MIN_PRECISION: u32 = Self::ONE / 16;
    pub const INIT_HIT_RATE: u32 = Self::MIN_PRECISION / 2; // 3.125% prior (< MIN_PRECISION -> zero blind cold-start!)
    pub const WARMUP_SAMPLES: u32 = 16;
    pub const WARMUP_RATE_SHIFT: u32 = 3; // 1/8 fast EMA during first 16 observations/bin
    pub const RATE_SHIFT: u32 = 6; // 1/64 steady-state EMA

    pub fn new() -> Self {
        Self {
            edges: NextLayerEdges::new(),
            hit_rate: [Self::INIT_HIT_RATE; Self::CONFIDENCE_BINS],
            bin_samples: [0; Self::CONFIDENCE_BINS],
            guesses: [Guess::default(); LOOKAHEAD_MAX_EXPERTS],
            num_guesses: 0,
            prev: Vec::with_capacity(EXPERTS),
            prev_layer: LAYERS,
            stats: LookaheadStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.edges.clear();
        self.hit_rate = [Self::INIT_HIT_RATE; Self::CONFIDENCE_BINS];
        self.bin_samples = [0; Self::CONFIDENCE_BINS];
        self.num_guesses = 0;
        self.prev.clear();
        self.prev_layer = LAYERS;
        self.stats = LookaheadStats::default();
    }

    pub const fn stats(&self) -> LookaheadStats {
        self.stats
    }

    #[inline]
    fn bin_of(confidence: u32) -> usize {
        ((confidence / (Self::ONE / Self::CONFIDENCE_BINS as u32)) as usize).min(Self::CONFIDENCE_BINS - 1)
    }

    #[inline]
    fn effective_hit_rate(
        hit_rate: &[u32; Self::CONFIDENCE_BINS],
        samples: &[u32; Self::CONFIDENCE_BINS],
        bin: usize,
    ) -> u32 {
        if samples[bin] >= 2 {
            return hit_rate[bin];
        }
        let mut best = hit_rate[bin];
        for k in (0..bin).rev() {
            if samples[k] > 0 && hit_rate[k] > best {
                best = hit_rate[k];
            }
        }
        best
    }

    pub fn on_request(
        &mut self,
        layer: usize,
        active: &[u64; BITMAP_WORDS],
        cold: &[u16],
        residency: &ExpertResidency,
        max_experts: usize,
    ) -> LookaheadPlan {
        self.on_request_with(layer, active, cold, |l, e| residency.layer(l).is_resident(e), max_experts)
    }

    /// Residency-abstraction variant of `on_request` so live `PagedResident` / `OffloadState` can
    /// drive the exact verified `NextLayerPredictor` without duplicating residency state.
    pub fn on_request_with<F: Fn(usize, u16) -> bool>(
        &mut self,
        layer: usize,
        active: &[u64; BITMAP_WORDS],
        cold: &[u16],
        is_resident: F,
        max_experts: usize,
    ) -> LookaheadPlan {
        let mut plan = LookaheadPlan::default();
        if layer >= LAYERS {
            return plan;
        }
        if self.prev_layer + 1 == layer {
            self.score_guesses(cold);
            for i in 0..self.prev.len() {
                let src = self.prev[i];
                self.edges.learn(self.prev_layer, src, active, cold);
            }
        }
        self.num_guesses = 0;
        self.prev_layer = layer;
        self.prev.clear();
        for e in 0..EXPERTS as u16 {
            if ((active[(e as usize) >> 6] >> ((e as usize) & 63)) & 1) != 0 {
                self.prev.push(e);
            }
        }
        if layer + 1 >= LAYERS {
            return plan;
        }

        self.guess_next_layer_with(layer, &is_resident);
        plan.layer = layer + 1;
        let cap = max_experts.min(LOOKAHEAD_MAX_EXPERTS);
        for i in 0..self.num_guesses {
            let g = &mut self.guesses[i];
            let bin = Self::bin_of(g.confidence);
            let rate = Self::effective_hit_rate(&self.hit_rate, &self.bin_samples, bin);
            g.planned = plan.count < cap && rate >= Self::MIN_PRECISION;
            if g.planned {
                plan.eids[plan.count] = g.eid;
                plan.count += 1;
            }
        }
        plan
    }

    fn score_guesses(&mut self, cold: &[u16]) {
        for i in 0..self.num_guesses {
            let g = self.guesses[i];
            let right = cold.contains(&g.eid);
            let bin = Self::bin_of(g.confidence);
            let shift = if self.bin_samples[bin] < Self::WARMUP_SAMPLES {
                Self::WARMUP_RATE_SHIFT
            } else {
                Self::RATE_SHIFT
            };
            self.bin_samples[bin] = self.bin_samples[bin].saturating_add(1);
            let rate = &mut self.hit_rate[bin];
            if right {
                *rate += (Self::ONE - *rate) >> shift;
            } else {
                *rate -= *rate >> shift;
            }
            self.stats.guesses += 1;
            self.stats.guesses_right += u64::from(right);
            self.stats.planned += u64::from(g.planned);
            self.stats.planned_right += u64::from(g.planned && right);
        }
    }

    fn guess_next_layer_with<F: Fn(usize, u16) -> bool>(&mut self, layer: usize, is_resident: &F) {
        let mut miss = [Self::ONE; EXPERTS];
        for &src in &self.prev {
            for &entry in self.edges.row(layer, src) {
                if entry == NextLayerEdges::EMPTY {
                    continue;
                }
                let target = NextLayerEdges::eid_of(entry) as usize;
                let w = NextLayerEdges::weight_of(entry);
                miss[target] = ((u64::from(miss[target]) * u64::from(128 - w)) >> 7) as u32;
            }
        }
        for e in 0..EXPERTS as u16 {
            let confidence = Self::ONE - miss[e as usize];
            if confidence == 0 || is_resident(layer + 1, e) {
                continue;
            }
            let mut pos = self.num_guesses;
            while pos > 0 && self.guesses[pos - 1].confidence < confidence {
                pos -= 1;
            }
            if pos >= LOOKAHEAD_MAX_EXPERTS {
                continue;
            }
            self.num_guesses = (self.num_guesses + 1).min(LOOKAHEAD_MAX_EXPERTS);
            for k in (pos + 1..self.num_guesses).rev() {
                self.guesses[k] = self.guesses[k - 1];
            }
            self.guesses[pos] = Guess { eid: e, confidence, planned: false };
        }
    }
}

/// TP1 next-layer router lookahead planner (`DS41_OFFLOAD_ROUTER_PRED=1`, `K=5`, `W2=1`).
/// Selects up to `k` non-resident experts predicted by layer `L+1`'s router.
pub fn plan_router_lookahead(
    next_layer: usize,
    predicted_top_eids: &[u16],
    residency: &ExpertResidency,
    k: usize,
) -> LookaheadPlan {
    plan_router_lookahead_with(next_layer, predicted_top_eids, |l, e| residency.layer(l).is_resident(e), k)
}

pub fn plan_router_lookahead_with<F: Fn(usize, u16) -> bool>(
    next_layer: usize,
    predicted_top_eids: &[u16],
    is_resident: F,
    k: usize,
) -> LookaheadPlan {
    let mut plan = LookaheadPlan { layer: next_layer, count: 0, eids: [INVALID_EXPERT; LOOKAHEAD_PLAN_CAPACITY] };
    if next_layer >= LAYERS {
        return plan;
    }
    let limit = k.min(LOOKAHEAD_PLAN_CAPACITY);
    for &eid in predicted_top_eids {
        if plan.count >= limit {
            break;
        }
        if (eid as usize) >= EXPERTS || is_resident(next_layer, eid) {
            continue;
        }
        if plan.eids[..plan.count].contains(&eid) {
            continue;
        }
        plan.eids[plan.count] = eid;
        plan.count += 1;
    }
    plan
}

/// Combined 2-hop (`L -> L+1` AND `L -> L+2`) + speculative-draft/router-hint prefetcher.
///
/// Unlike C++ v0.19.0 (`ds41_tp2_cross_layer_lookahead.hpp`, which makes statistical lookahead
/// and router prediction mutually exclusive and only reads 1 layer ahead), `MultiHopPrefetcher`:
///   1. Fuses exact router/speculative hints for `L+1` with learned statistical `L -> L+1` edges.
///   2. Issues 2-hop `L -> L+2` prefetch hints when `L+1` slots remain, giving a ~0.85 ms
///      2-layer NVMe hide window so BOTH W13 (0.55 ms) and W2 (0.28 ms) complete before `L+2` runs.
///   3. Strictly pure-integer, deterministic lockstep across TP2 ranks, and strictly read-only
///      (`&ExpertResidency`) so predictions NEVER mutate residency, eviction, or computed weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiHopPlan {
    pub hop1: LookaheadPlan,
    pub hop2: LookaheadPlan,
    pub hop3: LookaheadPlan,
}

#[derive(Clone, Debug)]
pub struct MultiHopPrefetcher {
    hop1: NextLayerPredictor,
    edges_hop2: NextLayerEdges,
    hit_rate_hop2: [u32; NextLayerPredictor::CONFIDENCE_BINS],
    bin_samples_hop2: [u32; NextLayerPredictor::CONFIDENCE_BINS],
    edges_hop3: NextLayerEdges,
    hit_rate_hop3: [u32; NextLayerPredictor::CONFIDENCE_BINS],
    bin_samples_hop3: [u32; NextLayerPredictor::CONFIDENCE_BINS],
    /// 4-slot layer-indexed observation ring (`layer & 3`) so `L -> L+2` and `L -> L+3` edges still
    /// learn cleanly even when an intermediate all-hit doorbell mailbox hint is overwritten!
    obs_prev: [Vec<u16>; 4],
    obs_layer: [usize; 4],
    /// 2-slot parity ring (`target_layer & 1`) so L->L+2 guesses are never overwritten by L+1->L+3.
    guesses_hop2: [[Guess; LOOKAHEAD_MAX_EXPERTS]; 2],
    num_guesses_hop2: [usize; 2],
    guess_target_hop2: [usize; 2],
    stats_hop2: LookaheadStats,
    /// 3-slot parity ring (`target_layer % 3`) so L->L+3 guesses are never overwritten by L+1->L+4 or L+2->L+5.
    guesses_hop3: [[Guess; LOOKAHEAD_MAX_EXPERTS]; 3],
    num_guesses_hop3: [usize; 3],
    guess_target_hop3: [usize; 3],
    stats_hop3: LookaheadStats,
}

impl Default for MultiHopPrefetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiHopPrefetcher {
    pub fn new() -> Self {
        Self {
            hop1: NextLayerPredictor::new(),
            edges_hop2: NextLayerEdges::new(),
            hit_rate_hop2: [NextLayerPredictor::INIT_HIT_RATE; NextLayerPredictor::CONFIDENCE_BINS],
            bin_samples_hop2: [0; NextLayerPredictor::CONFIDENCE_BINS],
            edges_hop3: NextLayerEdges::new(),
            hit_rate_hop3: [NextLayerPredictor::INIT_HIT_RATE; NextLayerPredictor::CONFIDENCE_BINS],
            bin_samples_hop3: [0; NextLayerPredictor::CONFIDENCE_BINS],
            obs_prev: std::array::from_fn(|_| Vec::with_capacity(EXPERTS)),
            obs_layer: [LAYERS; 4],
            guesses_hop2: [[Guess::default(); LOOKAHEAD_MAX_EXPERTS]; 2],
            num_guesses_hop2: [0, 0],
            guess_target_hop2: [LAYERS, LAYERS],
            stats_hop2: LookaheadStats::default(),
            guesses_hop3: [[Guess::default(); LOOKAHEAD_MAX_EXPERTS]; 3],
            num_guesses_hop3: [0, 0, 0],
            guess_target_hop3: [LAYERS, LAYERS, LAYERS],
            stats_hop3: LookaheadStats::default(),
        }
    }

    pub const fn hop1_stats(&self) -> LookaheadStats {
        self.hop1.stats()
    }

    pub const fn hop2_stats(&self) -> LookaheadStats {
        self.stats_hop2
    }

    pub const fn hop3_stats(&self) -> LookaheadStats {
        self.stats_hop3
    }

    /// Processes served layer `layer` (`active`, `cold`) and optional exact router/draft hints
    /// for `layer + 1`, returning fused `hop1` (`L+1`) + `hop2` (`L+2`) + `hop3` (`L+3`) plans.
    pub fn on_request_fused(
        &mut self,
        layer: usize,
        active: &[u64; BITMAP_WORDS],
        cold: &[u16],
        router_hints_next: &[u16],
        residency: &ExpertResidency,
        max_total: usize,
    ) -> MultiHopPlan {
        self.on_request_fused_with(
            layer,
            active,
            cold,
            router_hints_next,
            |l, e| residency.layer(l).is_resident(e),
            max_total,
        )
    }

    /// Residency-abstraction variant of `on_request_fused` for live `PagedResident` / `DoorbellProxy`.
    pub fn on_request_fused_with<F: Fn(usize, u16) -> bool>(
        &mut self,
        layer: usize,
        active: &[u64; BITMAP_WORDS],
        cold: &[u16],
        router_hints_next: &[u16],
        is_resident: F,
        max_total: usize,
    ) -> MultiHopPlan {
        let mut out = MultiHopPlan::default();
        if layer >= LAYERS {
            return out;
        }
        let budget = max_total.min(LOOKAHEAD_PLAN_CAPACITY);
        let slot2 = layer & 1;
        let slot3 = layer % 3;

        // Score & learn 2-hop edges (`layer - 2 -> layer`), resilient to skipped `layer - 1` hints!
        if self.guess_target_hop2[slot2] == layer {
            for i in 0..self.num_guesses_hop2[slot2] {
                let g = self.guesses_hop2[slot2][i];
                let right = cold.contains(&g.eid);
                let bin = NextLayerPredictor::bin_of(g.confidence);
                let shift = if self.bin_samples_hop2[bin] < NextLayerPredictor::WARMUP_SAMPLES {
                    NextLayerPredictor::WARMUP_RATE_SHIFT
                } else {
                    NextLayerPredictor::RATE_SHIFT
                };
                self.bin_samples_hop2[bin] = self.bin_samples_hop2[bin].saturating_add(1);
                let rate = &mut self.hit_rate_hop2[bin];
                if right {
                    *rate += (NextLayerPredictor::ONE - *rate) >> shift;
                } else {
                    *rate -= *rate >> shift;
                }
                self.stats_hop2.guesses += 1;
                self.stats_hop2.guesses_right += u64::from(right);
                self.stats_hop2.planned += u64::from(g.planned);
                self.stats_hop2.planned_right += u64::from(g.planned && right);
            }
        }
        if layer >= 2 {
            let s2 = (layer - 2) & 3;
            if self.obs_layer[s2] == layer - 2 {
                for &src in &self.obs_prev[s2] {
                    self.edges_hop2.learn(layer - 2, src, active, cold);
                }
            }
        }

        // Score & learn 3-hop edges (`layer - 3 -> layer`), resilient to skipped `layer - 2`/`layer - 1`!
        if self.guess_target_hop3[slot3] == layer {
            for i in 0..self.num_guesses_hop3[slot3] {
                let g = self.guesses_hop3[slot3][i];
                let right = cold.contains(&g.eid);
                let bin = NextLayerPredictor::bin_of(g.confidence);
                let shift = if self.bin_samples_hop3[bin] < NextLayerPredictor::WARMUP_SAMPLES {
                    NextLayerPredictor::WARMUP_RATE_SHIFT
                } else {
                    NextLayerPredictor::RATE_SHIFT
                };
                self.bin_samples_hop3[bin] = self.bin_samples_hop3[bin].saturating_add(1);
                let rate = &mut self.hit_rate_hop3[bin];
                if right {
                    *rate += (NextLayerPredictor::ONE - *rate) >> shift;
                } else {
                    *rate -= *rate >> shift;
                }
                self.stats_hop3.guesses += 1;
                self.stats_hop3.guesses_right += u64::from(right);
                self.stats_hop3.planned += u64::from(g.planned);
                self.stats_hop3.planned_right += u64::from(g.planned && right);
            }
        }
        if layer >= 3 {
            let s3 = (layer - 3) & 3;
            if self.obs_layer[s3] == layer - 3 {
                for &src in &self.obs_prev[s3] {
                    self.edges_hop3.learn(layer - 3, src, active, cold);
                }
            }
        }

        // Record current layer in 4-slot layer-indexed observation ring.
        let obs_slot = layer & 3;
        self.obs_layer[obs_slot] = layer;
        self.obs_prev[obs_slot].clear();
        for e in 0..EXPERTS as u16 {
            if ((active[(e as usize) >> 6] >> ((e as usize) & 63)) & 1) != 0 {
                self.obs_prev[obs_slot].push(e);
            }
        }

        // Exact router / speculative-draft hints + 1-hop statistical edges for L+1.
        let mut hop1 = plan_router_lookahead_with(layer + 1, router_hints_next, &is_resident, budget);
        let stat_hop1 = self.hop1.on_request_with(layer, active, cold, &is_resident, budget);
        for &eid in &stat_hop1.eids[..stat_hop1.count] {
            if hop1.count >= budget {
                break;
            }
            if !hop1.eids[..hop1.count].contains(&eid) {
                hop1.eids[hop1.count] = eid;
                hop1.count += 1;
            }
        }
        out.hop1 = hop1;

        // Deep-runway 2-hop `L -> L+2` lookahead (~1.5 ms hide window): independent cap (`2.min(budget)`)
        // so statistical `hop1` NEVER starves `hop2`!
        let deep_cap = 2usize.min(budget).min(LOOKAHEAD_MAX_EXPERTS);
        self.num_guesses_hop2[slot2] = 0;
        self.guess_target_hop2[slot2] = LAYERS;
        if layer + 2 < LAYERS {
            let mut miss = [NextLayerPredictor::ONE; EXPERTS];
            for &src in &self.obs_prev[obs_slot] {
                for &entry in self.edges_hop2.row(layer, src) {
                    if entry == NextLayerEdges::EMPTY {
                        continue;
                    }
                    let target = NextLayerEdges::eid_of(entry) as usize;
                    let w = NextLayerEdges::weight_of(entry);
                    miss[target] = ((u64::from(miss[target]) * u64::from(128 - w)) >> 7) as u32;
                }
            }
            for e in 0..EXPERTS as u16 {
                let confidence = NextLayerPredictor::ONE - miss[e as usize];
                if confidence == 0 || is_resident(layer + 2, e) {
                    continue;
                }
                let mut pos = self.num_guesses_hop2[slot2];
                while pos > 0 && self.guesses_hop2[slot2][pos - 1].confidence < confidence {
                    pos -= 1;
                }
                if pos >= LOOKAHEAD_MAX_EXPERTS {
                    continue;
                }
                self.num_guesses_hop2[slot2] = (self.num_guesses_hop2[slot2] + 1).min(LOOKAHEAD_MAX_EXPERTS);
                for k in (pos + 1..self.num_guesses_hop2[slot2]).rev() {
                    self.guesses_hop2[slot2][k] = self.guesses_hop2[slot2][k - 1];
                }
                self.guesses_hop2[slot2][pos] = Guess { eid: e, confidence, planned: false };
            }
            self.guess_target_hop2[slot2] = layer + 2;
            out.hop2.layer = layer + 2;
            for i in 0..self.num_guesses_hop2[slot2] {
                let g = &mut self.guesses_hop2[slot2][i];
                let bin = NextLayerPredictor::bin_of(g.confidence);
                let rate = NextLayerPredictor::effective_hit_rate(&self.hit_rate_hop2, &self.bin_samples_hop2, bin);
                g.planned = out.hop2.count < deep_cap && rate >= NextLayerPredictor::MIN_PRECISION;
                if g.planned {
                    out.hop2.eids[out.hop2.count] = g.eid;
                    out.hop2.count += 1;
                }
            }
        }

        // Deep-runway 3-hop `L -> L+3` lookahead (~2.2 ms hide window): completes 100% before `L+3`
        // even when `L+1` and `L+2` are both all-hit!
        self.num_guesses_hop3[slot3] = 0;
        self.guess_target_hop3[slot3] = LAYERS;
        if layer + 3 < LAYERS {
            let mut miss = [NextLayerPredictor::ONE; EXPERTS];
            for &src in &self.obs_prev[obs_slot] {
                for &entry in self.edges_hop3.row(layer, src) {
                    if entry == NextLayerEdges::EMPTY {
                        continue;
                    }
                    let target = NextLayerEdges::eid_of(entry) as usize;
                    let w = NextLayerEdges::weight_of(entry);
                    miss[target] = ((u64::from(miss[target]) * u64::from(128 - w)) >> 7) as u32;
                }
            }
            for e in 0..EXPERTS as u16 {
                let confidence = NextLayerPredictor::ONE - miss[e as usize];
                if confidence == 0 || is_resident(layer + 3, e) {
                    continue;
                }
                let mut pos = self.num_guesses_hop3[slot3];
                while pos > 0 && self.guesses_hop3[slot3][pos - 1].confidence < confidence {
                    pos -= 1;
                }
                if pos >= LOOKAHEAD_MAX_EXPERTS {
                    continue;
                }
                self.num_guesses_hop3[slot3] = (self.num_guesses_hop3[slot3] + 1).min(LOOKAHEAD_MAX_EXPERTS);
                for k in (pos + 1..self.num_guesses_hop3[slot3]).rev() {
                    self.guesses_hop3[slot3][k] = self.guesses_hop3[slot3][k - 1];
                }
                self.guesses_hop3[slot3][pos] = Guess { eid: e, confidence, planned: false };
            }
            self.guess_target_hop3[slot3] = layer + 3;
            out.hop3.layer = layer + 3;
            for i in 0..self.num_guesses_hop3[slot3] {
                let g = &mut self.guesses_hop3[slot3][i];
                let bin = NextLayerPredictor::bin_of(g.confidence);
                let rate = NextLayerPredictor::effective_hit_rate(&self.hit_rate_hop3, &self.bin_samples_hop3, bin);
                g.planned = out.hop3.count < deep_cap && rate >= NextLayerPredictor::MIN_PRECISION;
                if g.planned {
                    out.hop3.eids[out.hop3.count] = g.eid;
                    out.hop3.count += 1;
                }
            }
        }
        out
    }
}

/// Async promotion stream (`DS41_TP2_PROMO_STREAM=1`, `DS41_TP2_EARLY_PROMOTE=1`).
///
/// Tracks in-flight D2D copies from cold staging into resident RAM slots, pinning destination slots
/// in [`ExpertResidency`] until `complete_through(epoch)` confirms the GPU stream finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromoOp {
    pub epoch: u64,
    pub layer: usize,
    pub expert_id: u16,
    pub staging_slot: u32,
    pub resident_slot: u32,
    pub w13_early_done: bool,
    pub w2_done: bool,
}

#[derive(Clone, Debug, Default)]
pub struct PromoStream {
    next_epoch: u64,
    completed_epoch: u64,
    early_promote: bool,
    in_flight: VecDeque<PromoOp>,
}

impl PromoStream {
    pub fn new(early_promote: bool) -> Self {
        Self { next_epoch: 0, completed_epoch: 0, early_promote, in_flight: VecDeque::new() }
    }

    pub const fn early_promote(&self) -> bool { self.early_promote }
    pub const fn completed_epoch(&self) -> u64 { self.completed_epoch }
    pub fn in_flight_count(&self) -> usize { self.in_flight.len() }

    /// Enqueues an async promotion copy and pins `resident_slot` in `residency` so it CANNOT be
    /// evicted or reclaimed by `WS_LOAN` while the copy is in flight.
    pub fn enqueue(
        &mut self,
        residency: &mut ExpertResidency,
        layer: usize,
        expert_id: u16,
        staging_slot: u32,
        resident_slot: u32,
    ) -> Result<u64> {
        if layer >= LAYERS || (expert_id as usize) >= EXPERTS {
            return Err(err("invalid promo op target"));
        }
        residency.layer_mut(layer).pin_slot_inflight(resident_slot)?;
        self.next_epoch = self.next_epoch.checked_add(1).ok_or_else(|| err("promo epoch overflow"))?;
        let epoch = self.next_epoch;
        self.in_flight.push_back(PromoOp {
            epoch,
            layer,
            expert_id,
            staging_slot,
            resident_slot,
            w13_early_done: false,
            w2_done: false,
        });
        Ok(epoch)
    }

    /// Marks Role-0 W13 early promotion complete while W2 is still streaming (`DS41_TP2_EARLY_PROMOTE=1`).
    pub fn mark_w13_done(&mut self, epoch: u64) {
        for op in &mut self.in_flight {
            if op.epoch <= epoch {
                op.w13_early_done = true;
            }
        }
    }

    /// Retires all promotions up to `epoch` and unpins their resident slots in `residency`.
    pub fn complete_through(&mut self, residency: &mut ExpertResidency, epoch: u64) -> Result<usize> {
        if epoch < self.completed_epoch || epoch > self.next_epoch {
            return Err(Error(format!(
                "invalid promo completion epoch {epoch} (completed={}, next={})",
                self.completed_epoch, self.next_epoch
            )));
        }
        let mut retired = 0usize;
        while let Some(front) = self.in_flight.front() {
            if front.epoch > epoch {
                break;
            }
            let op = self.in_flight.pop_front().unwrap();
            residency.layer_mut(op.layer).unpin_slot_inflight(op.resident_slot)?;
            retired += 1;
        }
        self.completed_epoch = epoch;
        Ok(retired)
    }
}

/// Wave sizing rule for `PrefillStream` (`StreamWaveRule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamWaveRule {
    pub full: usize,
    pub idle: usize,
}

impl Default for StreamWaveRule {
    fn default() -> Self {
        Self { full: 32, idle: 8 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotUse {
    Free,
    Reading,
    Ready,
    Computing,
}

const WAVE_HELD: u64 = u64::MAX;
const WAVE_RELEASED: u64 = u64::MAX - 1;

#[derive(Clone, Copy, Debug)]
struct StreamSlotState {
    use_state: SlotUse,
    drop: bool,
    guess: bool,
    layer: Option<usize>,
    eid: u16,
    wave: u64,
}

impl Default for StreamSlotState {
    fn default() -> Self {
        Self {
            use_state: SlotUse::Free,
            drop: false,
            guess: false,
            layer: None,
            eid: INVALID_EXPERT,
            wave: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefillStreamStats {
    pub read: u64,
    pub guessed: u64,
    pub guess_used: u64,
    pub dropped: u64,
    pub evicted: u64,
}

/// Deterministic host-testable state machine for `DS41_PREFILL_STREAM=1` (`PrefillStream`).
///
/// Strict invariants:
/// - A wave launches ONLY with experts whose reads have completed (`SlotUse::Ready`).
/// - Computing/Held slots are NEVER overwritten until `complete_waves_through(wave)` retires them.
/// - Any I/O fault latches `failed = true` fail-closed until explicit `reset()`.
#[derive(Clone, Debug)]
pub struct PrefillStream {
    slots: Vec<StreamSlotState>,
    queue: Vec<(usize, u16)>,
    next: usize,
    certain: usize,
    needed: Vec<u16>,
    layer: Option<usize>,
    launched: u64,
    done: u64,
    failed: bool,
    stats: PrefillStreamStats,
}

impl PrefillStream {
    pub fn new(slot_count: usize) -> Result<Self> {
        if slot_count < PREFILL_STREAM_MIN_SLOTS {
            return Err(Error(format!("prefill stream requires >= {PREFILL_STREAM_MIN_SLOTS} slots, got {slot_count}")));
        }
        Ok(Self {
            slots: vec![StreamSlotState::default(); slot_count],
            queue: Vec::new(),
            next: 0,
            certain: 0,
            needed: Vec::new(),
            layer: None,
            launched: 0,
            done: 0,
            failed: false,
            stats: PrefillStreamStats::default(),
        })
    }

    pub const fn is_failed(&self) -> bool { self.failed }
    pub fn slot_count(&self) -> usize { self.slots.len() }
    pub const fn stats(&self) -> PrefillStreamStats { self.stats }
    pub const fn next_wave_id(&self) -> u64 { self.launched + 1 }

    pub fn begin_layer(&mut self, layer: usize, needed: &[u16]) {
        self.layer = Some(layer);
        self.needed = needed.to_vec();
        for i in 0..self.slots.len() {
            let s = &mut self.slots[i];
            if s.use_state == SlotUse::Computing && s.wave != WAVE_HELD {
                s.layer = None;
            }
            if s.drop || !matches!(s.use_state, SlotUse::Reading | SlotUse::Ready) {
                continue;
            }
            let keep = s.layer == Some(layer) && needed.binary_search(&s.eid).is_ok();
            if keep && s.guess {
                self.stats.guess_used += 1;
            }
            s.guess = false;
            if !keep {
                self.stats.dropped += 1;
                self.drop_slot(i);
            }
        }
        self.queue.clear();
        self.next = 0;
        for &e in needed {
            if self.find(layer, e).is_none() {
                self.queue.push((layer, e));
            }
        }
        self.certain = self.queue.len();
    }

    pub fn guess(&mut self, layer: usize, eids: &[u16]) {
        for &e in eids {
            if self.find(layer, e).is_none() {
                self.queue.push((layer, e));
            }
        }
    }

    /// Dispatches the next queued read into an available slot (returns `(slot_idx, layer, eid)`).
    pub fn start_next_read(&mut self) -> Option<(usize, usize, u16)> {
        if self.failed {
            return None;
        }
        while self.next < self.queue.len() {
            let (l, e) = self.queue[self.next];
            if self.find(l, e).is_none() {
                break;
            }
            self.next += 1;
        }
        if self.next >= self.queue.len() {
            return None;
        }
        let certain = self.next < self.certain;
        let slot = self.take_slot(certain)?;
        let (l, e) = self.queue[self.next];
        self.next += 1;
        self.slots[slot] = StreamSlotState {
            use_state: SlotUse::Reading,
            drop: false,
            guess: !certain,
            layer: Some(l),
            eid: e,
            wave: 0,
        };
        if !certain {
            self.stats.guessed += 1;
        }
        Some((slot, l, e))
    }

    /// Completes an in-flight read on `slot`. On `ok == false`, latches `failed = true` fail-closed.
    pub fn complete_read(&mut self, slot: usize, ok: bool) -> Result<()> {
        let s = self.slots.get_mut(slot).ok_or_else(|| err("invalid stream slot"))?;
        if s.use_state != SlotUse::Reading {
            return Err(err("complete_read on non-reading slot"));
        }
        if !ok {
            self.failed = true;
        }
        if s.drop {
            *s = StreamSlotState::default();
        } else if ok {
            s.use_state = SlotUse::Ready;
            self.stats.read += 1;
        }
        Ok(())
    }

    /// Computes how many consecutive experts starting at `at` are ready to form the next wave.
    pub fn ready_wave_len(&self, at: usize, rule: StreamWaveRule) -> usize {
        if self.failed || at >= self.needed.len() {
            return 0;
        }
        let Some(layer) = self.layer else {
            return 0;
        };
        let mut n = 0usize;
        while at + n < self.needed.len() && self.is_ready(layer, self.needed[at + n]) {
            n += 1;
        }
        let idle = self.done == self.launched;
        let all = at + n == self.needed.len();
        if n > 0 && (all || n >= rule.full || (idle && n >= rule.idle)) {
            n.min(rule.full.max(1))
        } else {
            0
        }
    }

    /// Marks experts `needed[at..at + n]` as actively computing on wave `wave`, protecting them from reuse.
    pub fn launch_wave(&mut self, wave: u64, at: usize, n: usize, hold: &[u16]) -> Result<Vec<usize>> {
        if self.failed {
            return Err(err("cannot launch wave on failed PrefillStream"));
        }
        let layer = self.layer.ok_or_else(|| err("no active layer"))?;
        if at + n > self.needed.len() {
            return Err(err("wave range exceeds needed experts"));
        }
        let mut assigned_slots = Vec::with_capacity(n);
        for i in at..at + n {
            let eid = self.needed[i];
            let slot = self.find(layer, eid).ok_or_else(|| Error(format!("expert {eid} missing for wave {wave}")))?;
            if self.slots[slot].use_state != SlotUse::Ready {
                return Err(Error(format!("expert {eid} not ready for wave {wave}")));
            }
            assigned_slots.push(slot);
        }
        for &slot in &assigned_slots {
            let st = &mut self.slots[slot];
            st.use_state = SlotUse::Computing;
            st.wave = if hold.contains(&st.eid) { WAVE_HELD } else { wave };
        }
        for st in &mut self.slots {
            if st.use_state == SlotUse::Computing && st.wave == WAVE_RELEASED {
                st.wave = wave;
            }
        }
        self.launched = wave;
        Ok(assigned_slots)
    }

    pub fn release_hold(&mut self, layer: usize, eid: u16) {
        if let Some(slot) = self.find(layer, eid)
            && self.slots[slot].wave == WAVE_HELD
        {
            self.slots[slot].wave = WAVE_RELEASED;
        }
    }

    pub fn complete_waves_through(&mut self, wave: u64) {
        if wave <= self.done {
            return;
        }
        self.done = wave.min(self.launched);
        for st in &mut self.slots {
            if st.use_state == SlotUse::Computing && st.wave <= self.done {
                *st = StreamSlotState::default();
            }
        }
    }

    /// Returns true iff neither the drive nor the GPU is currently using any slot.
    pub fn is_drained(&self) -> bool {
        self.slots.iter().all(|s| s.use_state == SlotUse::Free)
    }

    pub fn reset(&mut self) -> Result<()> {
        if self.slots.iter().any(|s| s.use_state == SlotUse::Reading) {
            return Err(err("cannot reset PrefillStream with reads still in flight"));
        }
        self.queue.clear();
        self.needed.clear();
        self.next = 0;
        self.certain = 0;
        self.layer = None;
        self.done = self.launched;
        self.failed = false;
        self.slots.fill(StreamSlotState::default());
        Ok(())
    }

    fn drop_slot(&mut self, i: usize) {
        let s = &mut self.slots[i];
        if s.use_state == SlotUse::Reading {
            s.drop = true;
        } else {
            *s = StreamSlotState::default();
        }
    }

    fn find(&self, layer: usize, eid: u16) -> Option<usize> {
        self.slots.iter().position(|s| {
            s.use_state != SlotUse::Free && !s.drop && s.layer == Some(layer) && s.eid == eid
        })
    }

    fn is_ready(&self, layer: usize, eid: u16) -> bool {
        self.find(layer, eid).is_some_and(|i| self.slots[i].use_state == SlotUse::Ready)
    }

    fn free_count(&self) -> usize {
        self.slots.iter().filter(|s| s.use_state == SlotUse::Free).count()
    }

    fn slot_coming(&self) -> bool {
        self.slots.iter().any(|s| {
            (s.use_state == SlotUse::Computing && s.wave < WAVE_RELEASED)
                || (s.use_state == SlotUse::Reading && s.drop)
        })
    }

    fn take_slot(&mut self, certain: bool) -> Option<usize> {
        let spare = self.slots.len() / 10;
        if !certain && self.free_count() <= spare {
            return None;
        }
        if let Some(i) = self.slots.iter().position(|s| s.use_state == SlotUse::Free) {
            return Some(i);
        }
        if !certain || self.slot_coming() {
            return None;
        }
        // Evict furthest-needed Ready expert (never Computing, never Held, never Reading).
        let mut last: Option<usize> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.use_state != SlotUse::Ready {
                continue;
            }
            let replace = match last {
                None => true,
                Some(b_idx) => {
                    let b = &self.slots[b_idx];
                    let s_other = s.layer != self.layer;
                    let b_other = b.layer != self.layer;
                    (s_other, s.eid) > (b_other, b.eid)
                }
            };
            if replace {
                last = Some(i);
            }
        }
        let idx = last?;
        let s = self.slots[idx];
        let want = self.queue[self.next];
        if s.layer == self.layer {
            if s.eid < want.1 {
                return None;
            }
            let pos = self.queue[self.next..self.certain]
                .partition_point(|&(_, e)| e < s.eid);
            self.queue.insert(self.next + pos, (s.layer.unwrap(), s.eid));
            self.certain += 1;
        }
        self.stats.evicted += 1;
        self.slots[idx] = StreamSlotState::default();
        Some(idx)
    }
}
