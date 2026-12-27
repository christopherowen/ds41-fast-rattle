//! Lockstep deterministic TP1-TP4 expert residency directory, GPU-resident hit fast path,
//! `COLD_BESIDE` split slot table, 4-slot GPU<->CPU doorbell ring, `corouted-next` / `corouted` /
//! `lfu` / `lru` eviction, `PREFILL_SEED`, `IDLE_LOAD`, and `WS_LOAN` directory transitions.
//!
//! 100% pure integer arithmetic (zero floats, zero wall-clock inputs) matching
//! `include/ds41_tp2_expert_cache.hpp` and `include/ds41_tp2_doorbell_abi.hpp`.

use crate::budget::{CapProfile, MAX_LAYER_CAP, ResidencyAgreement, cap_profile_weights_ppm, compute_layer_caps_for_total_slots};
use crate::fnv;
use crate::ws_loan::{WsLoanOwner, WsLoanStep, claim_rows, split_loan};
use crate::{BITMAP_WORDS, EXPERTS, LAYERS, PagingGraphEligibility, PagingTelemetry, WorldSize, err};
use mover_common::error::{Error, Result};

pub const INVALID_EXPERT: u16 = 0xFFFF;
pub const NOT_RESIDENT: i32 = -1;
pub const DOORBELL_RING_SLOTS: usize = 4;
pub const DOORBELL_MAX_PROMOTIONS: usize = 100;

/// Pool backing mode (`PoolBackingMode`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolBackingMode {
    HybridCudaMallocHostNuma = 0,
    DirectHostNumaVmm = 1,
}

/// Eviction policy (`DS41_TP2_EVICTION`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionPolicy {
    Lru = 0,
    DecayingLfu = 1,
    CoRouted = 2,
    CoRoutedNext = 3,
}

impl EvictionPolicy {
    pub const fn default_for_world(world: WorldSize) -> Self {
        if world.uses_nvme_offload() { Self::CoRoutedNext } else { Self::DecayingLfu }
    }

    pub const fn is_co_routed(self) -> bool {
        matches!(self, Self::CoRouted | Self::CoRoutedNext)
    }

    pub fn parse(name: Option<&str>, world: WorldSize) -> Result<Self> {
        match name {
            None | Some("") => Ok(Self::default_for_world(world)),
            Some("lru") => Ok(Self::Lru),
            Some("lfu") => Ok(Self::DecayingLfu),
            Some("corouted") => Ok(Self::CoRouted),
            Some("corouted-next") => Ok(Self::CoRoutedNext),
            Some(other) => Err(Error(format!("unknown DS41_TP2_EVICTION '{other}'"))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::DecayingLfu => "lfu",
            Self::CoRouted => "corouted",
            Self::CoRoutedNext => "corouted-next",
        }
    }
}

/// Pure integer `log2(x)` in Q10 (`1 <= x < 2^24`), linear between powers of two.
/// Identical to IEEE-754 float bit-shift `(bits - 0x3F800000) >> 13` in `ds41_tp2_expert_cache.hpp`,
/// implemented with zero floating-point instructions!
#[inline]
pub const fn log2_q10(x: u32) -> i32 {
    if x == 0 {
        return 0;
    }
    let exp = 31 - x.leading_zeros();
    let frac = if exp >= 10 {
        (x >> (exp - 10)) & 0x3FF
    } else {
        (x << (10 - exp)) & 0x3FF
    };
    ((exp << 10) | frac) as i32
}

/// Pure-integer co-routing statistics (`CoRoutingStats` in `ds41_tp2_expert_cache.hpp`).
/// Supports both `CoRouted` (same + previous step) and `CoRoutedNext` (same + next step).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoRoutingStats {
    pairs: Vec<u16>, // [EXPERTS * EXPERTS]
    uses: [u32; EXPERTS],
    recent: [u32; EXPERTS],
    topic: [u32; EXPERTS],
    prev: [u64; BITMAP_WORDS],
    steps: u32,
    next: bool,
}

impl CoRoutingStats {
    pub const RECENT_UNIT: u32 = 1 << 12;
    pub const RECENT_LOSS: u32 = 85; // of 1024/step: hl ~ 8
    pub const TOPIC_UNIT: u32 = 1 << 16;
    pub const TOPIC_LOSS: u32 = 6; // of 1024/step: hl ~ 118
    pub const TOPIC_SHIFT: u32 = 8;
    pub const MAX_STEPS: u32 = 8192;
    pub const RATIO_UNIT: u32 = 16;
    pub const SMOOTHING: u32 = 256;
    pub const SMOOTHING_NEXT: u32 = 64;
    pub const USES_WEIGHT: i64 = 4;

    pub fn new(next: bool) -> Self {
        Self {
            pairs: vec![0u16; EXPERTS * EXPERTS],
            uses: [0; EXPERTS],
            recent: [0; EXPERTS],
            topic: [0; EXPERTS],
            prev: [0; BITMAP_WORDS],
            steps: 0,
            next,
        }
    }

    pub fn keep_scores(&self, active: &[u64; BITMAP_WORDS]) -> [i64; EXPERTS] {
        let smoothing = if self.next { Self::SMOOTHING_NEXT } else { Self::SMOOTHING };
        let mut lift = [0u32; EXPERTS];
        let mut context = [0i64; EXPERTS];
        for e in 0..EXPERTS {
            let num = (u64::from(self.steps) + 1) * u64::from(Self::RATIO_UNIT);
            let den = u64::from(self.uses[e]) + 1;
            lift[e] = (num / den).min(0xFFFF) as u32;
        }
        for (w, &word) in active.iter().enumerate() {
            let mut v = word;
            while v != 0 {
                let b = v.trailing_zeros() as usize;
                let f = (w << 6) | b;
                let row = &self.pairs[f * EXPERTS..(f + 1) * EXPERTS];
                for e in 0..EXPERTS {
                    let arg = u32::from(row[e]) * lift[e] + smoothing;
                    context[e] += i64::from(log2_q10(arg));
                }
                v &= v - 1;
            }
        }
        let mut out = [0i64; EXPERTS];
        for e in 0..EXPERTS {
            let u = self.recent[e] + (self.topic[e] >> Self::TOPIC_SHIFT) + 1;
            out[e] = Self::USES_WEIGHT * i64::from(log2_q10(u)) + context[e];
        }
        out
    }

    pub fn record_step(&mut self, active: &[u64; BITMAP_WORDS]) {
        let mut add = [0u16; EXPERTS];
        for e in 0..EXPERTS {
            let now = ((active[e >> 6] >> (e & 63)) & 1) as u32;
            let was = ((self.prev[e >> 6] >> (e & 63)) & 1) as u32;
            add[e] = if self.next { now as u16 } else { (now + was) as u16 };
            let r_loss = (u64::from(self.recent[e]) * u64::from(Self::RECENT_LOSS)) >> 10;
            let t_loss = (u64::from(self.topic[e]) * u64::from(Self::TOPIC_LOSS)) >> 10;
            self.recent[e] = self.recent[e] + now * Self::RECENT_UNIT - (r_loss as u32);
            self.topic[e] = self.topic[e] + now * Self::TOPIC_UNIT - (t_loss as u32);
            self.uses[e] += now;
        }
        self.add_to_rows(active, &add);
        if self.next {
            let prev = self.prev;
            self.add_to_rows(&prev, &add);
        }
        self.prev = *active;
        self.steps += 1;
        if self.steps >= Self::MAX_STEPS {
            for c in &mut self.pairs {
                *c >>= 1;
            }
            for u in &mut self.uses {
                *u = (*u + 1) >> 1;
            }
            self.steps >>= 1;
        }
    }

    fn add_to_rows(&mut self, rows: &[u64; BITMAP_WORDS], add: &[u16; EXPERTS]) {
        for (w, &word) in rows.iter().enumerate() {
            let mut v = word;
            while v != 0 {
                let b = v.trailing_zeros() as usize;
                let f = (w << 6) | b;
                let row = &mut self.pairs[f * EXPERTS..(f + 1) * EXPERTS];
                for e in 0..EXPERTS {
                    row[e] = row[e].saturating_add(add[e]);
                }
                v &= v - 1;
            }
        }
    }

    pub fn last_active(&self) -> &[u64; BITMAP_WORDS] {
        &self.prev
    }

    pub fn record_seed(&mut self, eid: u16) {
        if (eid as usize) < EXPERTS {
            self.recent[eid as usize] = self.recent[eid as usize].max(Self::RECENT_UNIT);
        }
    }

    pub fn verify_invariants(&self) -> bool {
        if self.steps >= Self::MAX_STEPS || self.pairs.len() != EXPERTS * EXPERTS {
            return false;
        }
        for f in 0..EXPERTS {
            let row = &self.pairs[f * EXPERTS..(f + 1) * EXPERTS];
            for e in 0..EXPERTS {
                if u32::from(row[e]) > 2 * self.uses[e] {
                    return false;
                }
            }
        }
        self.uses.iter().all(|&u| u <= self.steps + 1)
            && self.topic.iter().all(|&t| t < (1 << 24))
    }

    pub fn digest_into(&self, mut h: u64) -> u64 {
        h = fnv::mix_u32(h, self.steps);
        for &w in &self.prev {
            h = fnv::mix_u64(h, w);
        }
        for e in 0..EXPERTS {
            h = fnv::mix_u32(h, self.uses[e]);
            h = fnv::mix_u32(h, self.recent[e]);
            h = fnv::mix_u32(h, self.topic[e]);
        }
        for &c in &self.pairs {
            h = fnv::mix_u16(h, c);
        }
        h
    }
}

/// Prefill routing histogram for `DS41_TP2_PREFILL_SEED`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillRoutingHistogram {
    counts: Vec<[u32; EXPERTS]>,
    total_tokens: u64,
    next_slot: i32,
    next_pos: i32,
}

impl Default for PrefillRoutingHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefillRoutingHistogram {
    pub fn new() -> Self {
        Self {
            counts: vec![[0u32; EXPERTS]; LAYERS],
            total_tokens: 0,
            next_slot: -1,
            next_pos: -1,
        }
    }

    pub fn reset(&mut self) {
        for row in &mut self.counts {
            row.fill(0);
        }
        self.total_tokens = 0;
    }

    pub fn begin_chunk(&mut self, first_slot: i32, first_pos: i32, last_slot: i32, last_pos: i32, rows: u64) {
        if first_slot != self.next_slot || first_pos != self.next_pos {
            self.reset();
        }
        self.next_slot = last_slot;
        self.next_pos = last_pos + 1;
        self.total_tokens = self.total_tokens.saturating_add(rows);
    }

    pub fn record(&mut self, layer: usize, eid: u16, delta: u32) {
        if layer < LAYERS && (eid as usize) < EXPERTS && delta > 0 {
            self.counts[layer][eid as usize] = self.counts[layer][eid as usize].saturating_add(delta);
        }
    }

    pub fn record_batch(&mut self, layer: usize, eids: &[u16], delta: u32) {
        for &e in eids {
            self.record(layer, e, delta);
        }
    }

    pub fn count(&self, layer: usize, eid: u16) -> u32 {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            self.counts[layer][eid as usize]
        } else {
            0
        }
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }
}

/// Optional sweep wave constraints during prefill seeding so residents needed by later waves are protected.
pub struct PrefillSweepOrder<'a> {
    pub active: &'a [bool; EXPERTS],
    pub wave_of_eid: &'a [i16; EXPERTS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillAdmitEntry {
    pub layer: u32,
    pub expert_id: u16,
    pub victim_eid: i32,
    pub ram_slot: i32,
    pub prefill_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingAdmission {
    pub expert_id: u16,
    pub victim_eid: i32,
    pub ram_slot: i32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerReservation {
    pub layer: u32,
    pub generation: u64,
    pub active: bool,
    pub needs_scratch_subpass: bool,
    pub hot_eids: Vec<u16>,
    pub hot_slots: Vec<i32>,
    pub cold_eids: Vec<u16>,
    pub admissions: Vec<PendingAdmission>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictedLoanSlot {
    pub layer: u32,
    pub expert_id: i32,
    pub ram_slot: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanMove {
    pub layer: u32,
    pub expert_id: u16,
    pub from: i32,
    pub to: i32,
}

/// Fast-path dispatch decision for one routed MoE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastPathDecision {
    /// TP3/TP4 all-resident: zero paging indirection, zero host sync, CUDA graph capturable.
    AllResidentZeroOverhead,
    /// TP1/TP2 100% resident hit: device-side resident table satisfies every routed expert with
    /// ZERO host `stream.finish()`, 100% CUDA graph capturable.
    ResidentHitFastPath {
        hot_eids: Vec<u16>,
        hot_slots: Vec<i32>,
    },
    /// TP1/TP2 `COLD_BESIDE` split: GPU computes hot experts from resident table concurrently with
    /// async SSD/doorbell load of cold experts into transient staging slots (W13 before W2).
    ColdBesideSplit {
        reservation: LayerReservation,
        uses_gpu_doorbell: bool,
    },
    /// Wide batch exceeded `effective_cap` (`unique > cap`): fail-closed scratch sub-pass fallback.
    ScratchSubpassFallback {
        unique_experts: usize,
        effective_cap: u32,
    },
}

impl FastPathDecision {
    /// True iff NO host `stream.finish()` is required on this layer's decode path.
    pub const fn zero_host_sync(&self) -> bool {
        match self {
            Self::AllResidentZeroOverhead => true,
            Self::ResidentHitFastPath { .. } => true,
            Self::ColdBesideSplit { uses_gpu_doorbell, .. } => *uses_gpu_doorbell,
            Self::ScratchSubpassFallback { .. } => false,
        }
    }

    pub const fn graph_capturable(&self) -> bool {
        self.zero_host_sync()
    }
}

/// Clean split pointer/slot indirection table (`Tp2SplitSlotTable` in `ds41_tp2_doorbell_abi.hpp`).
///
/// Strict separation invariant:
/// - `hot_slot_ids[L][e]` holds persistent resident slot indices ONLY (never transient staging).
/// - `cold_staging_slots[L][e]` holds transient single-layer cold staging slots ONLY (cleared after Phase B).
/// - Every mapped entry identifies the canonical `(layer, eid)` shard that occupies it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitSlotTable {
    hot_slot_ids: Vec<[i32; EXPERTS]>,
    cold_staging_slots: Vec<[i32; EXPERTS]>,
}

impl Default for SplitSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SplitSlotTable {
    pub fn new() -> Self {
        Self {
            hot_slot_ids: vec![[NOT_RESIDENT; EXPERTS]; LAYERS],
            cold_staging_slots: vec![[NOT_RESIDENT; EXPERTS]; LAYERS],
        }
    }

    pub fn publish_hot(&mut self, layer: usize, eid: u16, slot_id: i32) {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            self.hot_slot_ids[layer][eid as usize] = slot_id;
        }
    }

    pub fn clear_hot(&mut self, layer: usize, eid: u16) {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            self.hot_slot_ids[layer][eid as usize] = NOT_RESIDENT;
        }
    }

    pub fn publish_cold_staging(&mut self, layer: usize, eid: u16, staging_slot: i32) {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            self.cold_staging_slots[layer][eid as usize] = staging_slot;
        }
    }

    pub fn clear_cold_staging(&mut self, layer: usize, eid: u16) {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            self.cold_staging_slots[layer][eid as usize] = NOT_RESIDENT;
        }
    }

    pub fn clear_layer_cold_staging(&mut self, layer: usize) {
        if layer < LAYERS {
            self.cold_staging_slots[layer].fill(NOT_RESIDENT);
        }
    }

    pub fn hot_slot(&self, layer: usize, eid: u16) -> Option<u32> {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            let s = self.hot_slot_ids[layer][eid as usize];
            if s >= 0 { Some(s as u32) } else { None }
        } else {
            None
        }
    }

    pub fn cold_staging_slot(&self, layer: usize, eid: u16) -> Option<u32> {
        if layer < LAYERS && (eid as usize) < EXPERTS {
            let s = self.cold_staging_slots[layer][eid as usize];
            if s >= 0 { Some(s as u32) } else { None }
        } else {
            None
        }
    }
}

/// 4-slot GPU<->CPU Doorbell ABI state machine (`Tp2DoorbellAbi` in `ds41_tp2_doorbell_abi.hpp`).
/// Enforces producer backpressure (`done_seq >= next_seq - 4`), two-phase W13->W2 wakeup, and
/// sticky fail-closed fault latching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellFault {
    None = 0,
    Timeout = 1,
    IoError = 2,
    Invalid = 3,
    OverCap = 4,
    Aborted = 5,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorbellSlot {
    pub step_id: u64,
    pub layer: u32,
    pub num_hot: u16,
    pub num_cold: u16,
    pub lru_only: bool,
    pub role_major_split: bool,
    pub early_promote: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoorbellRing {
    pub req_seq: u64,
    pub w13_done_seq: u64,
    pub done_seq: u64,
    pub promo_done_seq: u64,
    pub fault: DoorbellFault,
    pub slots: [DoorbellSlot; DOORBELL_RING_SLOTS],
}

impl Default for DoorbellRing {
    fn default() -> Self {
        Self::new()
    }
}

impl DoorbellRing {
    pub const fn new() -> Self {
        Self {
            req_seq: 0,
            w13_done_seq: 0,
            done_seq: 0,
            promo_done_seq: 0,
            fault: DoorbellFault::None,
            slots: [DoorbellSlot {
                step_id: 0,
                layer: 0,
                num_hot: 0,
                num_cold: 0,
                lru_only: false,
                role_major_split: false,
                early_promote: false,
            }; DOORBELL_RING_SLOTS],
        }
    }

    pub const fn is_faulted(&self) -> bool {
        !matches!(self.fault, DoorbellFault::None)
    }

    /// Producer backpressure guard: returns true iff slot `next_seq & 3` has been retired by CPU.
    pub const fn can_write_next(&self) -> bool {
        let next = self.req_seq + 1;
        if next <= DOORBELL_RING_SLOTS as u64 {
            true
        } else {
            self.done_seq >= next - DOORBELL_RING_SLOTS as u64
        }
    }

    pub fn submit(&mut self, slot: DoorbellSlot) -> Result<u64> {
        if self.is_faulted() {
            return Err(Error(format!("doorbell ring faulted: {:?}", self.fault)));
        }
        if !self.can_write_next() {
            return Err(err("doorbell ring full: backpressure required"));
        }
        let next = self.req_seq.checked_add(1).ok_or_else(|| err("doorbell seq overflow"))?;
        self.slots[(next as usize) & (DOORBELL_RING_SLOTS - 1)] = slot;
        self.req_seq = next;
        Ok(next)
    }

    pub fn complete_w13(&mut self, seq: u64) -> Result<()> {
        if seq > self.req_seq || seq < self.w13_done_seq {
            return Err(Error(format!("invalid w13_done_seq {seq} (req={})", self.req_seq)));
        }
        self.w13_done_seq = seq;
        Ok(())
    }

    pub fn complete_w2(&mut self, seq: u64) -> Result<()> {
        if seq > self.req_seq || seq < self.done_seq {
            return Err(Error(format!("invalid done_seq {seq} (req={})", self.req_seq)));
        }
        if seq > self.w13_done_seq {
            self.w13_done_seq = seq;
        }
        self.done_seq = seq;
        Ok(())
    }

    /// Sticky fault latch: preserves the first fault code.
    pub fn latch_fault(&mut self, fault: DoorbellFault) {
        if matches!(self.fault, DoorbellFault::None) && !matches!(fault, DoorbellFault::None) {
            self.fault = fault;
        }
    }
}

/// Per-layer lockstep expert directory (`Tp2LayerDirectory`).
#[derive(Clone, Debug)]
pub struct LayerDirectory {
    layer_idx: u32,
    base_cap: u32,
    loaned_cap: u32,
    lent_cap: u32,
    pin_count: u32,
    policy: EvictionPolicy,
    lfu_admit_score: u32,
    mru_protect_steps: u32,
    tick: u64,
    step_count: u64,
    generation: u64,
    has_pending: bool,
    slot_of: [i32; EXPERTS],
    eid_of_slot: [u16; EXPERTS],
    last_used: [u64; EXPERTS],
    last_step: [u64; EXPERTS],
    lfu_score: [u32; EXPERTS],
    /// In-flight stream / promotion pin reference counts per slot (`> 0` => cannot be evicted!).
    inflight_pins: [u32; EXPERTS],
    co_routing: Option<CoRoutingStats>,
    unsettled: [u64; BITMAP_WORDS],
    has_unsettled: bool,
}

impl LayerDirectory {
    pub const LFU_SCORE_UNIT: u32 = 256;
    pub const DEFAULT_LFU_ADMIT_SCORE: u32 = 384;
    pub const DEFAULT_MRU_PROTECT_STEPS: u32 = 4;
    pub const LFU_DECAY_INTERVAL: u64 = 4;
    pub const LFU_DECAY_NUM: u64 = 939;
    pub const LFU_DECAY_SHIFT: u32 = 10;
    pub const LFU_MAX_SCORE: u32 = 0xFFFF_FF00;

    pub fn new(
        layer_idx: u32,
        base_cap: u32,
        pin_count: u32,
        policy: EvictionPolicy,
    ) -> Self {
        let clamped_base = base_cap.min(EXPERTS as u32);
        let clamped_pin = pin_count.min(clamped_base);
        Self {
            layer_idx,
            base_cap: clamped_base,
            loaned_cap: 0,
            lent_cap: 0,
            pin_count: clamped_pin,
            policy,
            lfu_admit_score: Self::DEFAULT_LFU_ADMIT_SCORE,
            mru_protect_steps: Self::DEFAULT_MRU_PROTECT_STEPS,
            tick: 0,
            step_count: 0,
            generation: 0,
            has_pending: false,
            slot_of: [NOT_RESIDENT; EXPERTS],
            eid_of_slot: [INVALID_EXPERT; EXPERTS],
            last_used: [0; EXPERTS],
            last_step: [0; EXPERTS],
            lfu_score: [0; EXPERTS],
            inflight_pins: [0; EXPERTS],
            co_routing: policy.is_co_routed().then(|| CoRoutingStats::new(policy == EvictionPolicy::CoRoutedNext)),
            unsettled: [0; BITMAP_WORDS],
            has_unsettled: false,
        }
    }

    pub const fn layer_idx(&self) -> u32 { self.layer_idx }
    pub const fn base_cap(&self) -> u32 { self.base_cap }
    pub const fn loaned_cap(&self) -> u32 { self.loaned_cap }
    pub const fn lent_cap(&self) -> u32 { self.lent_cap }
    pub const fn effective_cap(&self) -> u32 { self.base_cap + self.loaned_cap }
    pub const fn pin_count(&self) -> u32 { self.pin_count }
    pub const fn policy(&self) -> EvictionPolicy { self.policy }
    pub const fn step_count(&self) -> u64 { self.step_count }
    pub const fn has_pending(&self) -> bool { self.has_pending }

    pub fn is_resident(&self, eid: u16) -> bool {
        (eid as usize) < EXPERTS && self.slot_of[eid as usize] != NOT_RESIDENT
    }

    pub fn slot_of(&self, eid: u16) -> i32 {
        if (eid as usize) < EXPERTS { self.slot_of[eid as usize] } else { NOT_RESIDENT }
    }

    pub fn eid_of_slot(&self, slot: u32) -> u16 {
        if (slot as usize) < EXPERTS { self.eid_of_slot[slot as usize] } else { INVALID_EXPERT }
    }

    pub fn resident_count(&self) -> u32 {
        (0..self.effective_cap() as usize)
            .filter(|&s| self.eid_of_slot[s] != INVALID_EXPERT)
            .count() as u32
    }

    pub fn is_slot_inflight_pinned(&self, slot: u32) -> bool {
        (slot as usize) < EXPERTS && self.inflight_pins[slot as usize] > 0
    }

    pub fn pin_slot_inflight(&mut self, slot: u32) -> Result<()> {
        if slot >= self.effective_cap() {
            return Err(Error(format!("pin_slot_inflight out of bounds: {slot} >= {}", self.effective_cap())));
        }
        let c = &mut self.inflight_pins[slot as usize];
        *c = c.checked_add(1).ok_or_else(|| err("inflight pin count overflow"))?;
        Ok(())
    }

    pub fn unpin_slot_inflight(&mut self, slot: u32) -> Result<()> {
        if (slot as usize) >= EXPERTS {
            return Err(Error(format!("unpin_slot_inflight out of bounds: {slot}")));
        }
        let c = &mut self.inflight_pins[slot as usize];
        *c = c.checked_sub(1).ok_or_else(|| Error(format!("unbalanced unpin on slot {slot}")))?;
        Ok(())
    }

    pub fn assign_initial(&mut self, slot: u32, eid: u16, initial_lfu_score: u32) -> Result<()> {
        if self.has_pending || slot >= self.effective_cap() || (eid as usize) >= EXPERTS {
            return Err(Error(format!("invalid initial assignment layer={} slot={slot} eid={eid}", self.layer_idx)));
        }
        if self.slot_of[eid as usize] != NOT_RESIDENT || self.eid_of_slot[slot as usize] != INVALID_EXPERT {
            return Err(Error(format!("duplicate initial assignment layer={} slot={slot} eid={eid}", self.layer_idx)));
        }
        self.tick += 1;
        self.slot_of[eid as usize] = slot as i32;
        self.eid_of_slot[slot as usize] = eid;
        self.last_used[slot as usize] = self.tick;
        self.last_step[slot as usize] = 0;
        self.lfu_score[slot as usize] = initial_lfu_score.min(Self::LFU_MAX_SCORE);
        Ok(())
    }

    /// Const classifier: NEVER mutates ticks, LFU scores, or residency.
    pub fn classify_bitmap_const(&self, bm: &[u64; BITMAP_WORDS]) -> (Vec<u16>, Vec<i32>, Vec<u16>) {
        let mut hot_eids = Vec::new();
        let mut hot_slots = Vec::new();
        let mut cold_eids = Vec::new();
        for (w, &word) in bm.iter().enumerate() {
            let mut v = word;
            while v != 0 {
                let b = v.trailing_zeros() as usize;
                let e = ((w << 6) | b) as u16;
                let sl = self.slot_of[e as usize];
                if sl != NOT_RESIDENT {
                    hot_eids.push(e);
                    hot_slots.push(sl);
                } else {
                    cold_eids.push(e);
                }
                v &= v - 1;
            }
        }
        (hot_eids, hot_slots, cold_eids)
    }

    pub fn bitmap_from_eids(eids: &[u16]) -> Result<[u64; BITMAP_WORDS]> {
        let mut bm = [0u64; BITMAP_WORDS];
        for &e in eids {
            if (e as usize) >= EXPERTS {
                return Err(Error(format!("expert id {e} out of range 0..{EXPERTS}")));
            }
            bm[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
        }
        Ok(bm)
    }

    /// Phase 1: deterministic classification & victim reservation WITHOUT mutating directory residency.
    /// Guarantees:
    /// - Hot experts in this batch are protected from eviction.
    /// - Static pinned slots `[0..pin_count)` and in-flight pinned slots (`inflight_pins[s] > 0`) are
    ///   NEVER chosen as victims.
    /// - If `unique > effective_cap`, fails closed with `needs_scratch_subpass = true`.
    pub fn reserve_decode_bitmap(&mut self, active_bm: &[u64; BITMAP_WORDS], admit_cold: bool) -> Result<LayerReservation> {
        if self.has_pending {
            return Err(Error(format!("layer {} already has pending reservation", self.layer_idx)));
        }
        self.settle_step();
        let (hot_eids, hot_slots, cold_eids) = self.classify_bitmap_const(active_bm);
        let total_unique = (hot_eids.len() + cold_eids.len()) as u32;
        let cap = self.effective_cap();

        if total_unique > cap {
            return Ok(LayerReservation {
                layer: self.layer_idx,
                generation: self.generation,
                active: false,
                needs_scratch_subpass: true,
                hot_eids,
                hot_slots,
                cold_eids,
                admissions: Vec::new(),
            });
        }

        let mut protected = [false; EXPERTS];
        for &sl in &hot_slots {
            if sl >= 0 && (sl as u32) < cap {
                protected[sl as usize] = true;
            }
        }
        // In-flight pinned slots are strictly non-evictable!
        for s in 0..cap as usize {
            if self.inflight_pins[s] > 0 {
                protected[s] = true;
            }
        }

        let mut admissions = Vec::with_capacity(cold_eids.len());
        if admit_cold && cap > self.pin_count {
            let mut claimed = [false; EXPERTS];
            let keep = match &self.co_routing {
                Some(cr) if !cold_eids.is_empty() => cr.keep_scores(active_bm),
                _ => [0i64; EXPERTS],
            };
            for &cold_eid in &cold_eids {
                let mut chosen = NOT_RESIDENT;
                let mut victim = -1i32;
                // 1. Prefer free base dynamic slots [pin_count .. base_cap)
                for s in self.pin_count..self.base_cap {
                    let su = s as usize;
                    if !claimed[su] && !protected[su] && self.eid_of_slot[su] == INVALID_EXPERT {
                        chosen = s as i32;
                        break;
                    }
                }
                // 2. Then free loaned slots [base_cap .. effective_cap)
                if chosen == NOT_RESIDENT {
                    for s in self.base_cap..cap {
                        let su = s as usize;
                        if !claimed[su] && !protected[su] && self.eid_of_slot[su] == INVALID_EXPERT {
                            chosen = s as i32;
                            break;
                        }
                    }
                }
                // 3. Deterministic eviction victim in [pin_count .. effective_cap)
                if chosen == NOT_RESIDENT {
                    chosen = self.pick_victim_slot_const(&protected, &claimed, &keep, true);
                    if chosen != NOT_RESIDENT {
                        let ve = self.eid_of_slot[chosen as usize];
                        victim = if ve != INVALID_EXPERT { i32::from(ve) } else { -1 };
                    }
                }
                if chosen != NOT_RESIDENT {
                    claimed[chosen as usize] = true;
                    admissions.push(PendingAdmission {
                        expert_id: cold_eid,
                        victim_eid: victim,
                        ram_slot: chosen,
                    });
                } else {
                    admissions.push(PendingAdmission {
                        expert_id: cold_eid,
                        victim_eid: -1,
                        ram_slot: NOT_RESIDENT,
                    });
                }
            }
        } else {
            for &cold_eid in &cold_eids {
                admissions.push(PendingAdmission {
                    expert_id: cold_eid,
                    victim_eid: -1,
                    ram_slot: NOT_RESIDENT,
                });
            }
        }

        self.generation += 1;
        self.has_pending = true;
        Ok(LayerReservation {
            layer: self.layer_idx,
            generation: self.generation,
            active: true,
            needs_scratch_subpass: false,
            hot_eids,
            hot_slots,
            cold_eids,
            admissions,
        })
    }

    pub fn reserve_decode_batch(&mut self, eids: &[u16], admit_cold: bool) -> Result<LayerReservation> {
        let bm = Self::bitmap_from_eids(eids)?;
        self.reserve_decode_bitmap(&bm, admit_cold)
    }

    /// Phase 2a: Commit a reserved decode batch atomically in deterministic ascending expert-ID order.
    pub fn commit_reservation(&mut self, res: &mut LayerReservation) -> Result<()> {
        if !self.has_pending || !res.active || res.layer != self.layer_idx || res.generation != self.generation {
            return Err(err("commit_reservation called with stale or inactive reservation"));
        }
        self.step_count += 1;
        let cap = self.effective_cap();

        if self.policy == EvictionPolicy::DecayingLfu && self.step_count.is_multiple_of(Self::LFU_DECAY_INTERVAL) {
            for s in self.pin_count..cap {
                let su = s as usize;
                if self.eid_of_slot[su] != INVALID_EXPERT {
                    self.lfu_score[su] = ((u64::from(self.lfu_score[su]) * Self::LFU_DECAY_NUM) >> Self::LFU_DECAY_SHIFT) as u32;
                }
            }
        }

        for &e in &res.hot_eids {
            let sl = self.slot_of[e as usize];
            if sl >= 0 && (sl as u32) < cap {
                let u = sl as usize;
                self.tick += 1;
                self.last_used[u] = self.tick;
                self.last_step[u] = self.step_count;
                if (u as u32) >= self.pin_count {
                    self.lfu_score[u] = self.lfu_score[u].saturating_add(Self::LFU_SCORE_UNIT).min(Self::LFU_MAX_SCORE);
                }
            }
        }

        let eff_admit_score = if res.admissions.is_empty() {
            self.lfu_admit_score
        } else {
            self.compute_effective_admit_score_const()
        };

        for adm in &res.admissions {
            if adm.ram_slot == NOT_RESIDENT {
                continue;
            }
            let s = adm.ram_slot as u32;
            if s >= cap || self.inflight_pins[s as usize] > 0 {
                return Err(Error(format!("cannot commit admission into out-of-range or pinned slot {s}")));
            }
            if adm.victim_eid >= 0 {
                let v = adm.victim_eid as usize;
                if v < EXPERTS && self.slot_of[v] == adm.ram_slot {
                    self.slot_of[v] = NOT_RESIDENT;
                }
            }
            self.tick += 1;
            self.slot_of[adm.expert_id as usize] = adm.ram_slot;
            self.eid_of_slot[s as usize] = adm.expert_id;
            self.last_used[s as usize] = self.tick;
            self.last_step[s as usize] = self.step_count;
            self.lfu_score[s as usize] = eff_admit_score;
        }

        if self.co_routing.is_some() {
            self.settle_step();
            for &e in &res.hot_eids {
                self.unsettled[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
            }
            for &e in &res.cold_eids {
                self.unsettled[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
            }
            self.has_unsettled = true;
        }

        res.active = false;
        self.has_pending = false;
        Ok(())
    }

    pub fn settle_step(&mut self) {
        if !self.has_unsettled {
            return;
        }
        if let Some(cr) = &mut self.co_routing {
            cr.record_step(&self.unsettled);
        }
        self.unsettled = [0; BITMAP_WORDS];
        self.has_unsettled = false;
    }

    /// Side-effect free abort (Mode A staging DMA failed before promotion).
    pub fn abort_reservation(&mut self, res: &mut LayerReservation) {
        if self.has_pending && res.active && res.layer == self.layer_idx && res.generation == self.generation {
            res.active = false;
            self.has_pending = false;
        }
    }

    /// Mode B abort when direct-to-VMM DMA already clobbered victim slots: invalidates clobbered victims.
    pub fn abort_reservation_invalidate_victims(&mut self, res: &mut LayerReservation) {
        if !self.has_pending || !res.active || res.layer != self.layer_idx || res.generation != self.generation {
            return;
        }
        let cap = self.effective_cap();
        for adm in &res.admissions {
            if adm.ram_slot == NOT_RESIDENT {
                continue;
            }
            let s = adm.ram_slot as u32;
            if s >= cap {
                continue;
            }
            let cur = self.eid_of_slot[s as usize];
            if cur != INVALID_EXPERT {
                self.slot_of[cur as usize] = NOT_RESIDENT;
                self.eid_of_slot[s as usize] = INVALID_EXPERT;
                self.last_used[s as usize] = 0;
                self.last_step[s as usize] = 0;
                self.lfu_score[s as usize] = 0;
            }
        }
        res.active = false;
        self.has_pending = false;
    }

    /// Expands capacity by `add_slots` empty loan slots `[old_eff .. old_eff + add_slots)`.
    pub fn expand_loan(&mut self, add_slots: u32) -> Result<()> {
        if self.has_pending || self.lent_cap != 0 || self.effective_cap() + add_slots > EXPERTS as u32 {
            return Err(err("cannot expand loan slots"));
        }
        let old_eff = self.effective_cap();
        for s in old_eff..(old_eff + add_slots) {
            let su = s as usize;
            self.eid_of_slot[su] = INVALID_EXPERT;
            self.last_used[su] = 0;
            self.last_step[su] = 0;
            self.lfu_score[su] = 0;
            self.inflight_pins[su] = 0;
        }
        self.loaned_cap += add_slots;
        Ok(())
    }

    /// Ends `WS_LOAN`, evicts coldest residents across `[pin_count..effective_cap)`, and moves
    /// surviving loan-slot experts into free base slots (`reclaim_loan_keep_hot`).
    /// Fails closed if any loan slot is still pinned in-flight or a reservation is pending.
    pub fn reclaim_loan_keep_hot(
        &mut self,
        moves: &mut Vec<LoanMove>,
        evicted: &mut Vec<EvictedLoanSlot>,
    ) -> Result<()> {
        if self.has_pending || self.lent_cap != 0 {
            return Err(err("cannot reclaim loan while pending or lent"));
        }
        if self.loaned_cap == 0 {
            return Ok(());
        }
        let cap = self.effective_cap();
        let new_cap = self.base_cap;
        // Fail closed if any loan slot is still pinned by an in-flight kernel/copy.
        for s in new_cap..cap {
            if self.inflight_pins[s as usize] > 0 {
                return Err(Error(format!("cannot reclaim loan slot {s} while pinned in-flight")));
            }
        }

        let mut residents = 0u32;
        for s in self.pin_count..cap {
            if self.eid_of_slot[s as usize] != INVALID_EXPERT {
                residents += 1;
            }
        }
        let mut protected = [false; EXPERTS];
        for s in 0..cap as usize {
            if self.inflight_pins[s] > 0 {
                protected[s] = true;
            }
        }
        let mut evict = [false; EXPERTS];
        let keep = if self.co_routing.is_some() {
            self.settle_step();
            self.co_routing.as_ref().unwrap().keep_scores(&[0; BITMAP_WORDS])
        } else {
            [0i64; EXPERTS]
        };

        let target_dynamic = new_cap - self.pin_count;
        for _ in target_dynamic..residents {
            let victim = self.pick_victim_slot_const(&protected, &evict, &keep, true);
            if victim == NOT_RESIDENT {
                return Err(err("insufficient unpinned victims to reclaim WS_LOAN"));
            }
            evict[victim as usize] = true;
        }

        for s in self.pin_count..cap {
            let su = s as usize;
            if !evict[su] {
                continue;
            }
            let eid = self.eid_of_slot[su];
            evicted.push(EvictedLoanSlot {
                layer: self.layer_idx,
                expert_id: i32::from(eid),
                ram_slot: s as i32,
            });
            self.slot_of[eid as usize] = NOT_RESIDENT;
            self.eid_of_slot[su] = INVALID_EXPERT;
            self.last_used[su] = 0;
            self.last_step[su] = 0;
            self.lfu_score[su] = 0;
        }

        let mut to = self.pin_count;
        for s in new_cap..cap {
            let su = s as usize;
            let eid = self.eid_of_slot[su];
            if eid == INVALID_EXPERT {
                continue;
            }
            while self.eid_of_slot[to as usize] != INVALID_EXPERT {
                to += 1;
            }
            moves.push(LoanMove {
                layer: self.layer_idx,
                expert_id: eid,
                from: s as i32,
                to: to as i32,
            });
            let tu = to as usize;
            self.slot_of[eid as usize] = to as i32;
            self.eid_of_slot[tu] = eid;
            self.last_used[tu] = self.last_used[su];
            self.last_step[tu] = self.last_step[su];
            self.lfu_score[tu] = self.lfu_score[su];
            self.eid_of_slot[su] = INVALID_EXPERT;
            self.last_used[su] = 0;
            self.last_step[su] = 0;
            self.lfu_score[su] = 0;
        }
        self.loaned_cap = 0;
        Ok(())
    }

    /// Plans `PREFILL_SEED` admissions (most-used cold prompt experts replace less-used residents).
    pub fn plan_post_prefill_admit(
        &self,
        hist: &PrefillRoutingHistogram,
        max_admit: u32,
        sweep: Option<&PrefillSweepOrder<'_>>,
    ) -> Vec<PrefillAdmitEntry> {
        let mut out = Vec::new();
        if self.has_pending || max_admit == 0 || self.effective_cap() <= self.pin_count {
            return out;
        }
        let mut cands: Vec<(u16, u32)> = Vec::new();
        for e in 0..EXPERTS as u16 {
            if self.slot_of[e as usize] != NOT_RESIDENT {
                continue;
            }
            if let Some(sw) = sweep
                && !sw.active[e as usize]
            {
                continue;
            }
            let c = hist.count(self.layer_idx as usize, e);
            if c > 0 {
                cands.push((e, c));
            }
        }
        if cands.is_empty() {
            return out;
        }
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = self.effective_cap();
        let mut claimed = [false; EXPERTS];
        let keep = self
            .settled_stats()
            .map(|st| st.keep_scores(&[0; BITMAP_WORDS]))
            .unwrap_or([0i64; EXPERTS]);

        for &(eid, count) in &cands {
            if out.len() as u32 >= max_admit {
                break;
            }
            let mut chosen = NOT_RESIDENT;
            let mut victim = -1i32;
            for s in self.pin_count..self.base_cap {
                let su = s as usize;
                if !claimed[su] && self.inflight_pins[su] == 0 && self.eid_of_slot[su] == INVALID_EXPERT {
                    chosen = s as i32;
                    break;
                }
            }
            if chosen == NOT_RESIDENT {
                for s in self.base_cap..cap {
                    let su = s as usize;
                    if !claimed[su] && self.inflight_pins[su] == 0 && self.eid_of_slot[su] == INVALID_EXPERT {
                        chosen = s as i32;
                        break;
                    }
                }
            }
            if chosen == NOT_RESIDENT {
                let mut protected = [false; EXPERTS];
                for s in self.pin_count..cap {
                    let su = s as usize;
                    if self.inflight_pins[su] > 0 {
                        protected[su] = true;
                        continue;
                    }
                    let r = self.eid_of_slot[su];
                    if r == INVALID_EXPERT {
                        continue;
                    }
                    let later_wave = sweep.is_some_and(|sw| {
                        sw.active[r as usize] && sw.wave_of_eid[r as usize] > sw.wave_of_eid[eid as usize]
                    });
                    protected[su] = hist.count(self.layer_idx as usize, r) >= count || later_wave;
                }
                chosen = self.pick_victim_slot_const(&protected, &claimed, &keep, false);
                if chosen == NOT_RESIDENT {
                    continue;
                }
                victim = i32::from(self.eid_of_slot[chosen as usize]);
            }
            claimed[chosen as usize] = true;
            out.push(PrefillAdmitEntry {
                layer: self.layer_idx,
                expert_id: eid,
                victim_eid: victim,
                ram_slot: chosen,
                prefill_count: count,
            });
        }
        out
    }

    pub fn apply_post_prefill_entry(&mut self, entry: &PrefillAdmitEntry, used: bool) -> Result<()> {
        if self.has_pending || entry.layer != self.layer_idx || (entry.expert_id as usize) >= EXPERTS {
            return Err(err("invalid post-prefill entry"));
        }
        let cap = self.effective_cap();
        if entry.ram_slot < self.pin_count as i32 || (entry.ram_slot as u32) >= cap {
            return Err(err("post-prefill slot out of bounds"));
        }
        let s = entry.ram_slot as usize;
        if self.inflight_pins[s] > 0 {
            return Err(err("post-prefill slot is pinned in-flight"));
        }
        if self.slot_of[entry.expert_id as usize] != NOT_RESIDENT {
            return Err(err("post-prefill expert already resident"));
        }
        let cur = self.eid_of_slot[s];
        if entry.victim_eid >= 0 {
            if cur != entry.victim_eid as u16 {
                return Err(err("post-prefill victim mismatch"));
            }
            self.slot_of[cur as usize] = NOT_RESIDENT;
        } else if cur != INVALID_EXPERT {
            return Err(err("post-prefill expected empty slot"));
        }
        self.settle_step();
        let eff_admit = self.compute_effective_admit_score_const();
        self.tick += 1;
        self.slot_of[entry.expert_id as usize] = entry.ram_slot;
        self.eid_of_slot[s] = entry.expert_id;
        self.last_used[s] = self.tick;
        self.last_step[s] = if !used { 0 } else { self.step_count.max(1) };
        self.lfu_score[s] = eff_admit;
        if used
            && let Some(cr) = &mut self.co_routing
        {
            cr.record_seed(entry.expert_id);
        }
        Ok(())
    }

    /// Idle-time preload planner (`DS41_TP2_IDLE_LOAD`, up to `max_admit` experts/layer).
    pub fn plan_idle_load(&self, value: &[u32; EXPERTS], worst: usize, max_admit: usize) -> Vec<PrefillAdmitEntry> {
        let mut out = Vec::new();
        let Some(stats) = self.settled_stats() else {
            return out;
        };
        if self.has_pending {
            return out;
        }
        let mut want: Vec<u16> = (0..EXPERTS as u16)
            .filter(|&e| self.slot_of[e as usize] == NOT_RESIDENT && value[e as usize] > 0)
            .collect();
        let mut free = Vec::new();
        let mut go = Vec::new();
        for s in self.pin_count..self.base_cap {
            let su = s as usize;
            if self.inflight_pins[su] > 0 {
                continue;
            }
            if self.eid_of_slot[su] == INVALID_EXPERT {
                free.push(s as i32);
            } else {
                go.push(s as i32);
            }
        }
        let keep = stats.keep_scores(stats.last_active());
        go.sort_by(|&a, &b| {
            let ea = self.eid_of_slot[a as usize];
            let eb = self.eid_of_slot[b as usize];
            keep[ea as usize].cmp(&keep[eb as usize]).then_with(|| ea.cmp(&eb))
        });
        if go.len() > worst {
            go.truncate(worst);
        }
        go.sort_by_key(|&s| value[self.eid_of_slot[s as usize] as usize]);
        want.sort_by(|&a, &b| value[b as usize].cmp(&value[a as usize]));

        let (mut f, mut g) = (0usize, 0usize);
        for &w in want.iter().take(max_admit) {
            if f < free.len() {
                out.push(PrefillAdmitEntry {
                    layer: self.layer_idx,
                    expert_id: w,
                    victim_eid: -1,
                    ram_slot: free[f],
                    prefill_count: 0,
                });
                f += 1;
            } else if g < go.len() {
                let victim = self.eid_of_slot[go[g] as usize];
                if value[victim as usize] < value[w as usize] {
                    out.push(PrefillAdmitEntry {
                        layer: self.layer_idx,
                        expert_id: w,
                        victim_eid: i32::from(victim),
                        ram_slot: go[g],
                        prefill_count: 0,
                    });
                    g += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        out
    }

    pub fn verify_invariants(&self) -> bool {
        let cap = self.effective_cap();
        if cap > EXPERTS as u32 || self.pin_count > self.base_cap {
            return false;
        }
        if let Some(cr) = &self.co_routing
            && !cr.verify_invariants()
        {
            return false;
        }
        let mut slot_occ = 0u32;
        for s in 0..cap as usize {
            let e = self.eid_of_slot[s];
            if e == INVALID_EXPERT {
                continue;
            }
            if (e as usize) >= EXPERTS || self.slot_of[e as usize] != s as i32 {
                return false;
            }
            slot_occ += 1;
        }
        for s in cap as usize..EXPERTS {
            if self.eid_of_slot[s] != INVALID_EXPERT || self.inflight_pins[s] != 0 {
                return false;
            }
        }
        let mut eid_occ = 0u32;
        for e in 0..EXPERTS {
            let sl = self.slot_of[e];
            if sl == NOT_RESIDENT {
                continue;
            }
            if sl < 0 || (sl as u32) >= cap || self.eid_of_slot[sl as usize] != e as u16 {
                return false;
            }
            eid_occ += 1;
        }
        slot_occ == eid_occ
    }

    pub fn state_digest(&self) -> u64 {
        let mut h = fnv::OFFSET;
        h = fnv::mix_u32(h, self.layer_idx);
        h = fnv::mix_u32(h, self.base_cap);
        h = fnv::mix_u32(h, self.loaned_cap);
        h = fnv::mix_u32(h, self.pin_count);
        h = fnv::mix_u8(h, self.policy as u8);
        h = fnv::mix_u64(h, self.tick);
        h = fnv::mix_u64(h, self.step_count);
        let cap = self.effective_cap();
        for s in 0..cap as usize {
            h = fnv::mix_u16(h, self.eid_of_slot[s]);
            h = fnv::mix_u64(h, self.last_used[s]);
            h = fnv::mix_u64(h, self.last_step[s]);
            h = fnv::mix_u32(h, self.lfu_score[s]);
        }
        if let Some(cr) = self.settled_stats() {
            h = cr.digest_into(h);
        }
        h
    }

    fn settled_stats(&self) -> Option<CoRoutingStats> {
        let mut st = self.co_routing.clone()?;
        if self.has_unsettled {
            st.record_step(&self.unsettled);
        }
        Some(st)
    }

    fn compute_effective_admit_score_const(&self) -> u32 {
        if self.policy != EvictionPolicy::DecayingLfu {
            return self.lfu_admit_score;
        }
        let cap = self.effective_cap();
        let mut scores: Vec<u32> = (self.pin_count..cap)
            .filter(|&s| self.eid_of_slot[s as usize] != INVALID_EXPERT)
            .map(|s| self.lfu_score[s as usize])
            .collect();
        if scores.is_empty() {
            return self.lfu_admit_score;
        }
        let mid = scores.len() / 2;
        scores.select_nth_unstable(mid);
        scores[mid].max(self.lfu_admit_score).min(Self::LFU_MAX_SCORE)
    }

    fn is_mru_probation_protected(&self, slot: usize) -> bool {
        self.policy != EvictionPolicy::Lru
            && self.mru_protect_steps > 0
            && self.last_step[slot] > 0
            && self.step_count < self.last_step[slot].saturating_add(u64::from(self.mru_protect_steps))
    }

    fn pick_victim_slot_const(
        &self,
        protected: &[bool; EXPERTS],
        claimed: &[bool; EXPERTS],
        keep: &[i64; EXPERTS],
        allow_probation: bool,
    ) -> i32 {
        let cap = self.effective_cap();
        let has_window = self.mru_protect_steps > 0
            && (self.policy == EvictionPolicy::DecayingLfu
                || (self.policy.is_co_routed() && !allow_probation));
        let passes = if allow_probation { 2 } else { 1 };
        for pass in 0..passes {
            let enforce_mru = pass == 0 && has_window;
            if pass == 1 && !has_window {
                break;
            }
            let mut best = NOT_RESIDENT;
            for s in self.pin_count..cap {
                let su = s as usize;
                if protected[su] || claimed[su] || self.inflight_pins[su] > 0 {
                    continue;
                }
                let ce = self.eid_of_slot[su];
                if ce == INVALID_EXPERT {
                    continue;
                }
                if enforce_mru && self.is_mru_probation_protected(su) {
                    continue;
                }
                if best == NOT_RESIDENT {
                    best = s as i32;
                    continue;
                }
                let bs = best as usize;
                let be = self.eid_of_slot[bs];
                let better = if self.policy.is_co_routed() && keep[ce as usize] != keep[be as usize] {
                    keep[ce as usize] < keep[be as usize]
                } else if self.policy == EvictionPolicy::DecayingLfu {
                    (self.lfu_score[su], self.last_used[su], ce, su)
                        < (self.lfu_score[bs], self.last_used[bs], be, bs)
                } else {
                    (self.last_used[su], ce, su) < (self.last_used[bs], be, bs)
                };
                if better {
                    best = s as i32;
                }
            }
            if best != NOT_RESIDENT {
                return best;
            }
        }
        NOT_RESIDENT
    }
}

/// Configuration for the unified TP1-TP4 40-layer residency controller.
#[derive(Clone, Debug)]
pub struct ResidencyConfig {
    pub world: WorldSize,
    pub total_slots: u32,
    pub cap_profile: CapProfile,
    pub eviction_policy: EvictionPolicy,
    pub backing_mode: PoolBackingMode,
    pub pin_count: u32,
    pub cold_beside: bool,
    pub gpu_doorbell: bool,
    pub ws_loan_enabled: bool,
    pub ws_loan_slots: u32,
    pub ws_loan_head_rows: u32,
    pub prefill_seed_enabled: bool,
    pub prefill_bank_slots: u32,
    pub staging_slots: u32,
    pub compact_slots: bool,
    pub boot_meta_digest: u64,
    pub order_digest: u64,
}

impl ResidencyConfig {
    pub fn default_for_world(world: WorldSize) -> Self {
        let total_slots = match world {
            WorldSize::One => 132 * LAYERS as u32,
            WorldSize::Two => 267 * LAYERS as u32,
            WorldSize::Three | WorldSize::Four => (EXPERTS * LAYERS) as u32,
        };
        let ws_loan_slots = match world {
            WorldSize::One => 215,
            WorldSize::Two => 389,
            WorldSize::Three | WorldSize::Four => 0,
        };
        Self {
            world,
            total_slots,
            cap_profile: CapProfile::default_for_world(world),
            eviction_policy: EvictionPolicy::default_for_world(world),
            backing_mode: PoolBackingMode::HybridCudaMallocHostNuma,
            pin_count: 0,
            cold_beside: world.uses_nvme_offload(),
            gpu_doorbell: world.uses_nvme_offload(),
            ws_loan_enabled: world.uses_nvme_offload(),
            ws_loan_slots,
            ws_loan_head_rows: crate::ws_loan::HEAD_ROWS,
            prefill_seed_enabled: world.uses_nvme_offload(),
            prefill_bank_slots: if world == WorldSize::Two { 48 } else { 8 },
            staging_slots: if world.uses_nvme_offload() { 24 } else { 0 },
            compact_slots: world.uses_nvme_offload(),
            boot_meta_digest: 0,
            order_digest: 0,
        }
    }
}

/// Unified TP1-TP4 40-layer residency controller combining:
/// - All-resident zero-overhead fast path (TP3/TP4)
/// - Lockstep deterministic 40-layer directory (TP1/TP2)
/// - Device-visible `SplitSlotTable` (GPU-resident hit fast path + `COLD_BESIDE` staging)
/// - 4-slot `DoorbellRing`
/// - `WsLoanOwner` with atomic borrow / reclaim before prefill workspace use
pub struct ExpertResidency {
    config: ResidencyConfig,
    layers: Vec<LayerDirectory>,
    split_table: SplitSlotTable,
    doorbell: DoorbellRing,
    ws_loan: WsLoanOwner,
    loan_split: [u32; LAYERS],
    base_caps: [u32; LAYERS],
    total_hits: u64,
    total_misses: u64,
    zero_sync_layers: u64,
}

impl ExpertResidency {
    pub fn new(config: ResidencyConfig) -> Result<Self> {
        let base_caps = if !config.world.uses_nvme_offload() {
            [EXPERTS as u32; LAYERS]
        } else {
            let weights = cap_profile_weights_ppm(config.cap_profile);
            compute_layer_caps_for_total_slots(
                config.total_slots,
                &weights,
                config.world.min_layer_cap(),
            )?
        };

        let loan_split = if config.world.uses_nvme_offload() && config.ws_loan_enabled && config.ws_loan_slots > 0 {
            let weights = cap_profile_weights_ppm(config.cap_profile);
            let target_total = config.total_slots.saturating_add(config.ws_loan_slots).min(crate::budget::MAX_TOTAL_SLOTS);
            let target = compute_layer_caps_for_total_slots(target_total, &weights, config.world.min_layer_cap())?;
            split_loan(&base_caps, &target, config.ws_loan_slots, MAX_LAYER_CAP)
        } else {
            [0u32; LAYERS]
        };

        let mut layers = Vec::with_capacity(LAYERS);
        let mut split_table = SplitSlotTable::new();
        for (l, &cap) in base_caps.iter().enumerate() {
            let mut dir = LayerDirectory::new(l as u32, cap, config.pin_count, config.eviction_policy);
            // Default deterministic boot seeding: expert IDs 0..cap (callers can re-seed with custom order).
            for s in 0..cap {
                let eid = s as u16;
                dir.assign_initial(s, eid, LayerDirectory::LFU_SCORE_UNIT)?;
                split_table.publish_hot(l, eid, s as i32);
            }
            layers.push(dir);
        }

        Ok(Self {
            ws_loan: WsLoanOwner::new(config.ws_loan_head_rows),
            config,
            layers,
            split_table,
            doorbell: DoorbellRing::new(),
            loan_split,
            base_caps,
            total_hits: 0,
            total_misses: 0,
            zero_sync_layers: 0,
        })
    }

    /// Re-initializes boot residency from a validated 40x384 hotlist order table (`DS41EXPB`).
    pub fn seed_from_order(&mut self, order: &[[u16; EXPERTS]; LAYERS]) -> Result<()> {
        if self.ws_loan.lent {
            return Err(err("cannot re-seed residency while WS_LOAN is active"));
        }
        self.split_table = SplitSlotTable::new();
        for l in 0..LAYERS {
            let mut seen = [false; EXPERTS];
            for &e in &order[l] {
                if (e as usize) >= EXPERTS || seen[e as usize] {
                    return Err(Error(format!("invalid hotlist order in layer {l}")));
                }
                seen[e as usize] = true;
            }
            let cap = self.base_caps[l];
            let mut dir = LayerDirectory::new(l as u32, cap, self.config.pin_count, self.config.eviction_policy);
            for s in 0..cap {
                let eid = order[l][s as usize];
                dir.assign_initial(s, eid, LayerDirectory::LFU_SCORE_UNIT)?;
                self.split_table.publish_hot(l, eid, s as i32);
            }
            self.layers[l] = dir;
        }
        Ok(())
    }

    pub const fn world(&self) -> WorldSize { self.config.world }
    pub const fn config(&self) -> &ResidencyConfig { &self.config }
    pub const fn base_caps(&self) -> &[u32; LAYERS] { &self.base_caps }
    pub const fn loan_split(&self) -> &[u32; LAYERS] { &self.loan_split }
    pub const fn is_loan_active(&self) -> bool { self.ws_loan.lent }
    pub const fn split_table(&self) -> &SplitSlotTable { &self.split_table }
    pub const fn doorbell(&self) -> &DoorbellRing { &self.doorbell }
    pub fn doorbell_mut(&mut self) -> &mut DoorbellRing { &mut self.doorbell }
    pub fn layer(&self, layer: usize) -> &LayerDirectory { &self.layers[layer] }
    pub fn layer_mut(&mut self, layer: usize) -> &mut LayerDirectory { &mut self.layers[layer] }
    pub const fn stats(&self) -> (u64, u64, u64) { (self.total_hits, self.total_misses, self.zero_sync_layers) }

    pub fn min_effective_cap(&self) -> u32 {
        self.layers.iter().map(LayerDirectory::effective_cap).min().unwrap_or(0)
    }

    /// Cross-track CUDA graph & workspace eligibility check for `tp-exec`.
    pub fn graph_eligibility(&self, all_resident_hit: bool) -> PagingGraphEligibility {
        if !self.config.world.uses_nvme_offload() {
            return PagingGraphEligibility::all_resident();
        }
        PagingGraphEligibility::new(
            all_resident_hit,
            self.config.gpu_doorbell && !self.doorbell.is_faulted(),
            self.ws_loan.lent,
            self.min_effective_cap(),
        )
    }

    /// Startup residency agreement for cross-rank TP2 validation.
    pub fn residency_agreement(&self) -> ResidencyAgreement {
        let slot_bytes = if self.config.compact_slots {
            self.config.world.compact_expert_slot_bytes()
        } else {
            self.config.world.raw_expert_slot_bytes()
        };
        let mut layer_cap = [0u16; LAYERS];
        let mut layer_pin = [0u16; LAYERS];
        let mut loan_split_u16 = [0u16; LAYERS];
        for l in 0..LAYERS {
            layer_cap[l] = self.base_caps[l] as u16;
            layer_pin[l] = self.layers[l].pin_count() as u16;
            loan_split_u16[l] = self.loan_split[l] as u16;
        }
        let min_cap = self.base_caps.iter().copied().min().unwrap_or(0);
        let max_cap = self.base_caps.iter().copied().max().unwrap_or(0);
        ResidencyAgreement {
            version: 2,
            world_size: self.config.world.as_u8(),
            num_layers: LAYERS as u32,
            num_experts: EXPERTS as u32,
            avg_cap: self.config.total_slots / LAYERS as u32,
            min_layer_cap: min_cap,
            max_layer_cap: max_cap,
            prefill_chunk_m: 16_384,
            slab_split_slots: self.config.world.raw_slab_layout().split_slots,
            staging_slots: self.config.staging_slots,
            overflow_slots: 0,
            prefill_bank_slots: self.config.prefill_bank_slots,
            expert_slot_bytes: slot_bytes,
            nonuniform_caps: self.config.world.uses_nvme_offload(),
            eviction_policy: self.config.eviction_policy as u8,
            backing_mode: self.config.backing_mode as u8,
            cap_profile: self.config.cap_profile as u8,
            boot_meta_digest: self.config.boot_meta_digest,
            order_digest: self.config.order_digest,
            layer_cap,
            layer_pin,
            loan_split: loan_split_u16,
        }
    }

    /// Strict WS_LOAN ownership transition before any forward pass (`rows`, `split`, `sliced`, `parked`).
    ///
    /// Guarantees:
    /// - If `claim_rows(rows, split, sliced) > head_rows`, ALL loaned slots are reclaimed BEFORE
    ///   returning (`!self.is_loan_active()`), hot experts migrate to base slots, and `split_table`
    ///   is updated atomically with zero dangling loan slot pointers.
    pub fn on_pass_begin(
        &mut self,
        rows: u32,
        split: bool,
        sliced: bool,
        parked: bool,
    ) -> Result<(WsLoanStep, Vec<LoanMove>, Vec<EvictedLoanSlot>)> {
        if !self.config.world.uses_nvme_offload() || !self.config.ws_loan_enabled || self.config.ws_loan_slots == 0 {
            return Ok((WsLoanStep::Keep, Vec::new(), Vec::new()));
        }
        let demand = claim_rows(rows, split, sliced);
        let step = self.ws_loan.next_pass(demand, parked);
        let mut moves = Vec::new();
        let mut evicted = Vec::new();
        match step {
            WsLoanStep::Keep => {}
            WsLoanStep::Lend => {
                for l in 0..LAYERS {
                    if self.loan_split[l] > 0 {
                        self.layers[l].expand_loan(self.loan_split[l])?;
                    }
                }
            }
            WsLoanStep::TakeBack => {
                for l in 0..LAYERS {
                    self.layers[l].reclaim_loan_keep_hot(&mut moves, &mut evicted)?;
                }
                // Update SplitSlotTable so zero pointers reference reclaimed loan slots.
                for ev in &evicted {
                    if ev.expert_id >= 0 {
                        self.split_table.clear_hot(ev.layer as usize, ev.expert_id as u16);
                    }
                }
                for mv in &moves {
                    self.split_table.publish_hot(mv.layer as usize, mv.expert_id, mv.to);
                }
            }
        }
        Ok((step, moves, evicted))
    }

    /// Evaluates one routed decode layer and chooses the optimal fast path:
    /// - TP3/TP4: `AllResidentZeroOverhead` (zero paging overhead)
    /// - TP1/TP2 all hits: `ResidentHitFastPath` (ZERO host `stream.finish()`, CUDA graph capturable!)
    /// - TP1/TP2 misses: `ColdBesideSplit` (hot experts compute from GPU-resident table beside async cold load)
    pub fn plan_decode_layer(
        &mut self,
        layer: usize,
        routed_eids: &[u16],
        admit_cold: bool,
    ) -> Result<(FastPathDecision, PagingTelemetry)> {
        if layer >= LAYERS {
            return Err(Error(format!("invalid layer {layer}")));
        }
        if !self.config.world.uses_nvme_offload() {
            let unique = Self::count_unique(routed_eids)?;
            self.total_hits += unique as u64;
            self.zero_sync_layers += 1;
            return Ok((
                FastPathDecision::AllResidentZeroOverhead,
                PagingTelemetry::from_counts(unique as u32, 0),
            ));
        }

        let bm = LayerDirectory::bitmap_from_eids(routed_eids)?;
        let (hot_eids, hot_slots, cold_eids) = self.layers[layer].classify_bitmap_const(&bm);
        let hits = hot_eids.len() as u32;
        let misses = cold_eids.len() as u32;
        let telemetry = PagingTelemetry::from_counts(hits, misses);

        if cold_eids.is_empty() {
            // 100% GPU-resident hit fast path: update lockstep directory state with ZERO host sync!
            let mut res = self.layers[layer].reserve_decode_bitmap(&bm, false)?;
            self.layers[layer].commit_reservation(&mut res)?;
            self.total_hits += u64::from(hits);
            self.zero_sync_layers += 1;
            return Ok((
                FastPathDecision::ResidentHitFastPath { hot_eids, hot_slots },
                telemetry,
            ));
        }

        let res = self.layers[layer].reserve_decode_bitmap(&bm, admit_cold)?;
        if res.needs_scratch_subpass {
            return Ok((
                FastPathDecision::ScratchSubpassFallback {
                    unique_experts: hot_eids.len() + cold_eids.len(),
                    effective_cap: self.layers[layer].effective_cap(),
                },
                telemetry,
            ));
        }

        self.total_hits += u64::from(hits);
        self.total_misses += u64::from(misses);
        let uses_gpu_doorbell = self.config.gpu_doorbell && !self.doorbell.is_faulted();
        if uses_gpu_doorbell {
            self.zero_sync_layers += 1;
        }
        Ok((
            FastPathDecision::ColdBesideSplit { reservation: res, uses_gpu_doorbell },
            telemetry,
        ))
    }

    /// Commits a `ColdBesideSplit` reservation once cold weights have landed, updating `SplitSlotTable`
    /// atomically so evicted victims are cleared and newly promoted experts are published.
    pub fn commit_decode_layer(&mut self, res: &mut LayerReservation) -> Result<()> {
        let layer = res.layer as usize;
        if layer >= LAYERS {
            return Err(Error(format!("invalid layer {layer}")));
        }
        self.layers[layer].commit_reservation(res)?;
        for adm in &res.admissions {
            if adm.ram_slot == NOT_RESIDENT {
                continue;
            }
            if adm.victim_eid >= 0 {
                self.split_table.clear_hot(layer, adm.victim_eid as u16);
            }
            self.split_table.publish_hot(layer, adm.expert_id, adm.ram_slot);
        }
        self.split_table.clear_layer_cold_staging(layer);
        Ok(())
    }

    /// Aborts a `ColdBesideSplit` reservation cleanly on I/O fault.
    pub fn abort_decode_layer(&mut self, res: &mut LayerReservation, victims_clobbered: bool) {
        let layer = res.layer as usize;
        if layer >= LAYERS {
            return;
        }
        if victims_clobbered {
            for adm in &res.admissions {
                if adm.ram_slot != NOT_RESIDENT {
                    let cur = self.layers[layer].eid_of_slot(adm.ram_slot as u32);
                    if cur != INVALID_EXPERT {
                        self.split_table.clear_hot(layer, cur);
                    }
                }
            }
            self.layers[layer].abort_reservation_invalidate_victims(res);
        } else {
            self.layers[layer].abort_reservation(res);
        }
        self.split_table.clear_layer_cold_staging(layer);
    }

    /// Applies `PREFILL_SEED` entries across all 40 layers and updates `SplitSlotTable`.
    pub fn apply_prefill_seed(&mut self, hist: &PrefillRoutingHistogram, max_admit_per_layer: u32) -> Result<Vec<PrefillAdmitEntry>> {
        if !self.config.world.uses_nvme_offload() || !self.config.prefill_seed_enabled {
            return Ok(Vec::new());
        }
        let mut applied = Vec::new();
        for l in 0..LAYERS {
            let plan = self.layers[l].plan_post_prefill_admit(hist, max_admit_per_layer, None);
            for entry in plan {
                self.layers[l].apply_post_prefill_entry(&entry, true)?;
                if entry.victim_eid >= 0 {
                    self.split_table.clear_hot(l, entry.victim_eid as u16);
                }
                self.split_table.publish_hot(l, entry.expert_id, entry.ram_slot);
                applied.push(entry);
            }
        }
        Ok(applied)
    }

    pub fn verify_all_invariants(&self) -> bool {
        for l in 0..LAYERS {
            if !self.layers[l].verify_invariants() {
                return false;
            }
            let cap = self.layers[l].effective_cap();
            for e in 0..EXPERTS as u16 {
                let dir_slot = self.layers[l].slot_of(e);
                let tab_slot = self.split_table.hot_slot(l, e).map(|s| s as i32).unwrap_or(NOT_RESIDENT);
                if dir_slot != tab_slot {
                    return false;
                }
                if dir_slot >= 0 && (dir_slot as u32) >= cap {
                    return false;
                }
            }
        }
        true
    }

    /// Global 64-bit FNV-1a digest of the entire 40-layer lockstep directory state.
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv::OFFSET;
        for l in 0..LAYERS {
            h = fnv::mix_u64(h, self.layers[l].state_digest());
        }
        h
    }

    fn count_unique(eids: &[u16]) -> Result<usize> {
        let bm = LayerDirectory::bitmap_from_eids(eids)?;
        Ok(bm.iter().map(|w| w.count_ones() as usize).sum())
    }
}
