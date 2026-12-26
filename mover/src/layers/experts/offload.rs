//! Unified TP1-TP4 GPU-resident hit fast path, `COLD_BESIDE` split dispatch metadata,
//! `WS_LOAN` workspace guard, and `PagingGraphEligibility` / `PagingTelemetry` contracts
//! for `mover/src/layers/experts/paged.rs`.
//!
//! Mirrors `mover-paging` (pure-Rust verified core) with exact interface parity so the
//! final integration merge wires `mover-paging` directly with zero breaking changes.

use crate::check;
use crate::error::{Error, Result};
use crate::model::{EXPERTS, LAYERS};
use mover_paging::BITMAP_WORDS;
use mover_paging::budget::{CapProfile, cap_profile_weights_ppm};
use mover_paging::directory::{CoRoutingStats, EvictionPolicy};

pub const TOP_K: usize = 6;
pub const WS_LOAN_HEAD_ROWS: u32 = 640;

/// Cross-track CUDA graph & workspace eligibility contract (`PARITY_PLAN.md` Section 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagingGraphEligibility {
    pub all_resident_hit: bool,
    pub gpu_doorbell_cold: bool,
    pub graph_capturable: bool,
    pub loan_active: bool,
    pub min_layer_cap: u32,
    pub max_single_pass_rows: u32,
}

impl PagingGraphEligibility {
    pub const fn new(
        all_resident_hit: bool,
        gpu_doorbell_cold: bool,
        loan_active: bool,
        min_layer_cap: u32,
    ) -> Self {
        Self {
            all_resident_hit,
            gpu_doorbell_cold,
            graph_capturable: all_resident_hit || gpu_doorbell_cold,
            loan_active,
            min_layer_cap,
            max_single_pass_rows: min_layer_cap / TOP_K as u32,
        }
    }
}

/// Deterministic integer telemetry (zero wall-clock inputs) for `tp-exec` `DYNAMIC_K`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagingTelemetry {
    pub layer_hits: u32,
    pub layer_misses: u32,
    pub p_cold_q16: u32,
}

impl PagingTelemetry {
    pub const fn from_counts(layer_hits: u32, layer_misses: u32) -> Self {
        let total = layer_hits as u64 + layer_misses as u64;
        let p_cold_q16 = if total == 0 { 0 } else { (((layer_misses as u64) << 16) / total) as u32 };
        Self { layer_hits, layer_misses, p_cold_q16 }
    }
}

/// Unified TP1-TP4 residency mode selected from `world_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyMode {
    /// TP1: 2304 inner columns, NVMe offload (18 MiB raw / 17.262 MiB compact, ~132/384 resident).
    Tp1Offload,
    /// TP2: 1152 inner columns, NVMe offload (9 MiB raw / 8.629 MiB compact, ~267/384 resident).
    Tp2Offload,
    /// TP3: 768 inner columns, all 384/384 resident (zero paging overhead).
    Tp3AllResident,
    /// TP4: 576 inner columns, all 384/384 resident (zero paging overhead).
    Tp4AllResident,
}

impl ResidencyMode {
    pub fn for_world_size(world_size: u8) -> Result<Self> {
        match world_size {
            1 => Ok(Self::Tp1Offload),
            2 => Ok(Self::Tp2Offload),
            3 => Ok(Self::Tp3AllResident),
            4 => Ok(Self::Tp4AllResident),
            _ => Err(Error(format!("unsupported world_size {world_size}; expected 1..=4"))),
        }
    }

    pub const fn world_size(self) -> u8 {
        match self {
            Self::Tp1Offload => 1,
            Self::Tp2Offload => 2,
            Self::Tp3AllResident => 3,
            Self::Tp4AllResident => 4,
        }
    }

    pub const fn inner_per_rank(self) -> usize {
        match self {
            Self::Tp1Offload => 2304,
            Self::Tp2Offload => 1152,
            Self::Tp3AllResident => 768,
            Self::Tp4AllResident => 576,
        }
    }

    pub const fn uses_nvme_offload(self) -> bool {
        matches!(self, Self::Tp1Offload | Self::Tp2Offload)
    }

    pub const fn min_layer_cap(self) -> u32 {
        match self {
            Self::Tp1Offload => 72,
            Self::Tp2Offload => 192,
            Self::Tp3AllResident | Self::Tp4AllResident => EXPERTS as u32,
        }
    }
}

/// One in-place LRU slot replacement in `resident_layers[layer]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotReplacement {
    pub slot: usize,
    pub old_eid: Option<u32>,
    pub new_eid: u32,
}

/// GPU-to-GPU move of a surviving hot expert out of a reclaimed `WS_LOAN` staging slot into a
/// freed base resident slot (`reclaim_ws_loan_keep_hot`, matching Knapcio `LoanMove`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanMove {
    pub layer: usize,
    pub eid: u32,
    /// Absolute slot index inside `staging` (`loan_offsets[layer] + (loan_slot - base_cap)`).
    pub from_staging_slot: usize,
    /// Destination slot index inside `resident_layers[layer]` (`0..base_cap`).
    pub to_base_slot: usize,
}

/// Decision for a layer's active experts in `PagedResident`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromotionPlan {
    /// Every active expert is already resident in `resident_layers[layer]` (ZERO copies, ZERO settle!).
    AllResidentHit(PagingTelemetry),
    /// Promote `replacements` in-place into `resident_layers[layer]` (evicting unpinned LRU victims,
    /// NEVER evicting any active expert in this batch), then run directly on `resident_layers[layer]`.
    PromoteInPlace {
        replacements: Vec<SlotReplacement>,
        telemetry: PagingTelemetry,
    },
    /// Active expert count exceeds `base_caps[layer]` (wide prefill): stage into transient `matrices`
    /// without disturbing `resident_layers[layer]`.
    StagingFallback(PagingTelemetry),
}

/// Number of distinct decode runs between prefills that used each expert.
/// A burst of repeated tokens counts once. Concurrent streams in a batch
/// share a run. With unordered doorbells only miss-bearing sets are seen.
struct DecodeSupport {
    counts: Vec<[u8; EXPERTS]>,
    seen: [[u64; BITMAP_WORDS]; LAYERS],
    prefill: bool,
    runs: u8,
}

impl DecodeSupport {
    fn new() -> Self {
        Self {
            counts: vec![[0; EXPERTS]; LAYERS],
            seen: [[0; BITMAP_WORDS]; LAYERS],
            prefill: true,
            runs: 0,
        }
    }

    fn begin(&mut self, prefill: bool) {
        if self.prefill && !prefill {
            self.seen.fill([0; BITMAP_WORDS]);
            // After each 128 runs, halve counts before incrementing.
            // At most 127 retained credits plus 128 new ones fit a byte.
            if self.runs == 128 {
                for row in &mut self.counts {
                    for n in row {
                        *n >>= 1;
                    }
                }
                self.runs = 0;
            }
            self.runs += 1;
        }
        self.prefill = prefill;
    }

    fn observe(&mut self, layer: usize, active: &[u64; BITMAP_WORDS]) {
        if self.prefill {
            return;
        }
        for (i, &word) in active.iter().enumerate() {
            let mut new = word & !self.seen[layer][i];
            self.seen[layer][i] |= word;
            while new != 0 {
                let eid = 64 * i + new.trailing_zeros() as usize;
                self.counts[layer][eid] += 1;
                new &= new - 1;
            }
        }
    }

    fn credit(&self, layer: usize, eid: usize) -> i64 {
        let n = u32::from(self.counts[layer][eid]);
        32 * i64::from(mover_paging::directory::log2_q10(1 + n))
    }
}

/// Device-side resident indirection state & `WS_LOAN` guard for `PagedResident`.
///
/// Weight-identity invariant: a `(layer, expert)` is marked present in `hot_slots` ONLY AFTER
/// its canonical shard has actually been materialized into GPU `resident_layers[layer]` via
/// [`OffloadState::record_gpu_loaded`] or [`OffloadState::commit_in_place_promotions`].
pub struct OffloadState {
    mode: ResidencyMode,
    /// A sorted pack lists the strongest boot choices first. This prior only
    /// resolves ties between still untouched slots in the agreed base prefix.
    ranked_boot: bool,
    /// Keep prompt histograms out of decode eviction, prediction and loan statistics.
    prefill_seed_only: bool,
    gpu_doorbell: bool,
    cold_beside: bool,
    loan_active: bool,
    ws_head_rows: u32,
    min_layer_cap: u32,
    /// Persistent resident slot map `[layer][expert] -> Option<u16>` (ONLY populated after GPU upload).
    hot_slots: Vec<[Option<u16>; EXPERTS]>,
    /// Reverse bijection `[layer][slot] -> Option<u32>` (expert currently occupying `slot`).
    slot_owner: Vec<[Option<u32>; EXPERTS]>,
    /// Deterministic monotonic LRU clock (zero wall-clock inputs -> 100% lockstep across TP2 ranks).
    step_clock: u64,
    /// Global timestamps of this layer's last four observed decode requests.
    seed_protected: [[u64; 4]; LAYERS],
    last_used: Vec<[u64; EXPERTS]>,
    /// Saturating access counts for LFU and the legacy TP1 policy.
    freq: Vec<[u32; EXPERTS]>,
    /// Observed cold misses per layer (pure-integer lockstep) driving adaptive `WS_LOAN` allocation.
    layer_misses: [u64; LAYERS],
    /// True iff `resident_layers[layer]` has had its resident shards materialized on GPU.
    layer_materialized: [bool; LAYERS],
    /// Per-layer base capacities `[0..40]`.
    base_caps: [u32; LAYERS],
    /// Per-layer active loaned capacities `[0..40]` (backed by `staging` GPU slots during decode).
    loaned_caps: [u32; LAYERS],
    /// Per-layer starting slot index inside `staging` for `WS_LOAN` (`sum(loaned_caps) <= staging_slots`).
    loan_offsets: [usize; LAYERS],
    /// Eviction policy (`corouted-next` default on TP1/TP2, matching knapcio v0.19.0).
    eviction_policy: EvictionPolicy,
    /// Per-layer pure-integer `corouted` / `corouted-next` co-routing statistics (`mover-paging`).
    corouting: Vec<CoRoutingStats>,
    support: Option<Box<DecodeSupport>>,
    /// In-flight pin counts `[layer][slot]` preventing eviction while a stream reads/promotes a slot.
    inflight_pins: Vec<[u32; EXPERTS]>,
}

/// Parses `DS41_TP2_EVICTION` (`corouted-next` default, `corouted`, `lfu`/`lru`).
pub(crate) fn parse_eviction_policy_env(world_size: u8) -> Result<EvictionPolicy> {
    let world = mover_paging::WorldSize::try_from(world_size)?;
    match std::env::var("DS41_TP2_EVICTION").ok().as_deref().map(str::trim) {
        None | Some("") => Ok(EvictionPolicy::default_for_world(world)),
        Some("lru") => Ok(EvictionPolicy::Lru),
        Some(other) => EvictionPolicy::parse(Some(other), world).map_err(|e| Error(e.0)),
    }
}

/// Parses `DS41_TP2_WS_LOAN` (default `true` on TP1/TP2, `false` if `"0"`/`"false"`).
pub(crate) fn ws_loan_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_WS_LOAN").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Parses `DS41_TP2_PREFILL_SEED` (default `true` on TP1/TP2, `false` if `"0"`/`"false"`).
pub(crate) fn prefill_seed_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_PREFILL_SEED").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Maximum hot cold experts seeded per layer from a prefill pass (`DS41_TP2_PREFILL_SEED_MAX`, default 32).
pub(crate) fn prefill_seed_max_env() -> usize {
    std::env::var("DS41_TP2_PREFILL_SEED_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.min(EXPERTS))
        .unwrap_or(32)
}

/// TP2 short prefill may seed from the routed bank only. A short CED tail of
/// a large chunk must not change the large-prompt residency policy.
pub(crate) fn short_seed_limit(rows: usize, kept: usize, enabled: bool, max_seed: usize) -> usize {
    if enabled && (128..512).contains(&rows) && (128..=rows).contains(&kept) {
        max_seed.min(16)
    } else {
        0
    }
}

/// A short prompt is already read into staging, but only routed experts with
/// repeated support are plausible seeds on prompts with fewer than 128 rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum ShortSeed {
    Off = 0,
    Legacy = 1,
    Repeat = 2,
}

impl ShortSeed {
    fn parse(value: Option<&str>) -> Self {
        match value {
            Some("1") => Self::Legacy,
            Some("repeat") => Self::Repeat,
            _ => Self::Off,
        }
    }

    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<ShortSeed> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| Self::parse(std::env::var("DS41_TP2_SHORT_SEED").ok().as_deref()))
    }

    pub(super) fn limit(self, rows: usize, kept: usize, max_seed: usize) -> usize {
        match self {
            Self::Repeat if (32..512).contains(&rows) && (32..=rows).contains(&kept) => max_seed.min(16),
            _ => short_seed_limit(rows, kept, self == Self::Legacy, max_seed),
        }
    }
}

/// Computes deterministic per-layer `WS_LOAN` slot distribution across `0..LAYERS` from `pool_slots`
/// idle staging GPU slots, weighted by `CapProfile::Routed`, respecting `base_caps[l] + loan[l] <= 384`.
pub fn plan_ws_loan_caps(base_caps: &[u32; LAYERS], pool_slots: usize) -> ([u32; LAYERS], [usize; LAYERS]) {
    plan_ws_loan_caps_adaptive(base_caps, pool_slots, &[0u64; LAYERS])
}

/// Adaptive miss-weighted `WS_LOAN` slot distribution (`base_caps[l] + loan[l] <= 384`,
/// `sum(loan) <= pool_slots` — exact conservation invariant from `paging/` AnTT!).
/// Blends static `CapProfile::Routed` weights 50/50 with observed per-layer cold miss shares once
/// misses accumulate so high-miss layers absorb the idle staging slots!
pub fn plan_ws_loan_caps_adaptive(
    base_caps: &[u32; LAYERS],
    pool_slots: usize,
    layer_misses: &[u64; LAYERS],
) -> ([u32; LAYERS], [usize; LAYERS]) {
    plan_loan(base_caps, pool_slots, layer_misses, true)
}

fn plan_loan(
    base_caps: &[u32; LAYERS],
    pool_slots: usize,
    layer_misses: &[u64; LAYERS],
    balanced: bool,
) -> ([u32; LAYERS], [usize; LAYERS]) {
    let mut loaned = [0u32; LAYERS];
    let mut offsets = [0usize; LAYERS];
    if pool_slots == 0 {
        return (loaned, offsets);
    }
    let static_w = cap_profile_weights_ppm(CapProfile::Routed);
    let total_misses: u128 = layer_misses.iter().copied().map(u128::from).sum();
    // The fitted weights are per-layer multipliers. Their sum is much larger
    // than 1M. Give the two distributions the same mass before blending them.
    let mass: u64 = if balanced { static_w.iter().sum() } else { 1_000_000 };
    let weights: [u64; LAYERS] = if total_misses == 0 {
        static_w
    } else {
        std::array::from_fn(|l| {
            let observed = (u128::from(layer_misses[l]) * u128::from(mass) / total_misses) as u64;
            (static_w[l] / 2 + observed / 2).max(1)
        })
    };
    let mut remaining = pool_slots as u32;
    let mut order: [usize; LAYERS] = std::array::from_fn(|l| l);
    order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
    // Water-fill proportionally to routed weights without exceeding 384/layer.
    while remaining > 0 {
        let mut sum_w: u128 = 0;
        for l in 0..LAYERS {
            if base_caps[l] + loaned[l] < EXPERTS as u32 {
                sum_w += u128::from(weights[l]);
            }
        }
        if sum_w == 0 {
            break;
        }
        let mut granted = 0u32;
        for l in 0..LAYERS {
            let room = (EXPERTS as u32).saturating_sub(base_caps[l] + loaned[l]);
            if room == 0 {
                continue;
            }
            let add = (((u128::from(remaining) * u128::from(weights[l])) / sum_w) as u32).min(room);
            loaned[l] += add;
            granted += add;
        }
        remaining -= granted;
        if remaining == 0 {
            break;
        }
        if granted == 0 {
            let mut any = false;
            for &l in &order {
                if remaining == 0 {
                    break;
                }
                if base_caps[l] + loaned[l] < EXPERTS as u32 {
                    loaned[l] += 1;
                    remaining -= 1;
                    any = true;
                }
            }
            if !any {
                break;
            }
        }
    }
    let mut cursor = 0usize;
    for l in 0..LAYERS {
        offsets[l] = cursor;
        cursor += loaned[l] as usize;
    }
    (loaned, offsets)
}

/// Opt-in debug flag (`DS41_DEBUG_SMALL_CAP=1`) allowing small resident caps (`>= 1`) for fast
/// 2-second E2E bringup/debug cycles while keeping the strict `mode.min_layer_cap()` default intact.
pub(crate) fn debug_small_cap_enabled() -> bool {
    matches!(
        std::env::var("DS41_DEBUG_SMALL_CAP").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

impl OffloadState {
    pub fn new(mode: ResidencyMode, base_caps: [u32; LAYERS], gpu_doorbell: bool, cold_beside: bool) -> Result<Self> {
        let min_cap = base_caps.iter().copied().min().unwrap_or(0);
        let floor = if debug_small_cap_enabled() { 1 } else { mode.min_layer_cap() };
        check!(min_cap >= floor, "layer cap {min_cap} below mode floor {floor}");
        check!(base_caps.iter().all(|&c| c <= EXPERTS as u32), "layer cap exceeds {EXPERTS}");
        let eviction_policy = parse_eviction_policy_env(mode.world_size())?;
        let corouting = (0..LAYERS)
            .map(|_| CoRoutingStats::new(eviction_policy == EvictionPolicy::CoRoutedNext))
            .collect();
        Ok(Self {
            mode,
            ranked_boot: false,
            prefill_seed_only: mode == ResidencyMode::Tp2Offload
                && std::env::var("DS41_TP2_PREFILL_SEED_ONLY").as_deref() == Ok("1"),
            gpu_doorbell: gpu_doorbell && mode.uses_nvme_offload(),
            cold_beside: cold_beside && mode.uses_nvme_offload(),
            loan_active: false,
            ws_head_rows: WS_LOAN_HEAD_ROWS,
            min_layer_cap: min_cap,
            hot_slots: vec![[None; EXPERTS]; LAYERS],
            slot_owner: vec![[None; EXPERTS]; LAYERS],
            step_clock: 0,
            seed_protected: [[0; 4]; LAYERS],
            last_used: vec![[0; EXPERTS]; LAYERS],
            freq: vec![[0; EXPERTS]; LAYERS],
            layer_misses: [0; LAYERS],
            layer_materialized: [false; LAYERS],
            base_caps,
            loaned_caps: [0; LAYERS],
            loan_offsets: [0; LAYERS],
            eviction_policy,
            corouting,
            support: (mode == ResidencyMode::Tp2Offload
                && eviction_policy == EvictionPolicy::CoRoutedNext
                && std::env::var("DS41_TP2_DECODE_SUPPORT").as_deref() == Ok("1"))
            .then(|| Box::new(DecodeSupport::new())),
            inflight_pins: vec![[0; EXPERTS]; LAYERS],
        })
    }

    pub const fn mode(&self) -> ResidencyMode { self.mode }
    pub const fn prefill_seed_only(&self) -> bool { self.prefill_seed_only }
    pub const fn gpu_doorbell(&self) -> bool { self.gpu_doorbell }
    pub const fn cold_beside(&self) -> bool { self.cold_beside }
    pub const fn is_loan_active(&self) -> bool { self.loan_active }
    pub const fn base_caps(&self) -> &[u32; LAYERS] { &self.base_caps }

    pub(super) fn set_ranked_boot(&mut self, ranked: bool) {
        self.ranked_boot = self.mode == ResidencyMode::Tp2Offload && ranked;
    }

    /// Apply only after clamping. Ranks exchange the complete loaded ID
    /// prefix in slot order, so neither the discarded suffix nor a local
    /// capacity difference can change a future victim. A quadratic taper
    /// gives the top slot 16 run credits, the median four and ranks
    /// below the third quartile zero. The support clock halves these every 128 runs.
    pub(super) fn seed_boot_support(&mut self) -> Result<bool> {
        let Some(support) = &mut self.support else {
            return Ok(false);
        };
        if !self.ranked_boot {
            return Ok(false);
        }
        check!(support.runs == 0, "cannot seed support after decode has started");
        for (layer, &cap) in self.base_caps.iter().enumerate() {
            for slot in 0..cap as usize {
                let eid = self.slot_owner[layer][slot]
                    .ok_or_else(|| Error(format!("empty boot slot {slot} in layer {layer}")))?;
                let n = EXPERTS - slot;
                support.counts[layer][eid as usize] = (16 * n * n / (EXPERTS * EXPERTS)) as u8;
            }
        }
        Ok(true)
    }

    pub(super) fn begin_support_pass(&mut self, prefill: bool) {
        if let Some(support) = &mut self.support {
            support.begin(prefill);
        }
    }

    /// Apply one victim order in decode, prefill seeding and loan reclaim.
    /// Co-routing already includes usage in its keep score. An extra LFU
    /// tier can preserve a stale expert ahead of a more recent one.
    fn victim_key(&self, layer: usize, slot: usize, eid: u32, keep: i64) -> (i64, u32, u64, usize, usize) {
        let used = self.last_used[layer][slot];
        let tp2 = self.mode == ResidencyMode::Tp2Offload;
        let tier = if !tp2 || self.eviction_policy == EvictionPolicy::DecayingLfu {
            (self.freq[layer][eid as usize] >> 1).min(16)
        } else {
            0
        };
        let tie = if self.ranked_boot && used == 0 && slot < self.base_caps[layer] as usize {
            EXPERTS - 1 - slot
        } else if tp2 && used != 0 {
            eid as usize
        } else {
            slot
        };
        let credit = self
            .support
            .as_ref()
            .map_or(0, |stats| stats.credit(layer, eid as usize));
        (keep + credit, tier, used, tie, slot)
    }

    /// Same initial slots can still diverge on the first seed or promotion.
    /// Use the loaded policy plus the effective seed limit, never local caps.
    pub(super) fn promotion_policy(&self, seed: bool, max_seed: usize) -> u16 {
        let limit = if seed { max_seed.min(EXPERTS) } else { 0 };
        self.eviction_policy as u16
            | (u16::from(self.prefill_seed_only) << 2)
            | (u16::from(seed) << 3)
            | ((limit as u16) << 4)
            | (u16::from(self.ranked_boot) << 13)
            // Reject mixed binaries before they disagree on a promotion.
            | (u16::from(self.mode == ResidencyMode::Tp2Offload) << 14)
            | (u16::from(self.support.is_some()) << 15)
    }

    /// Encode the agreed resident prefix in physical slot order. A pack may put a frequent
    /// expert at disk slot zero even if its numeric ID is well above the resident cap.
    pub(super) fn boot_bindings(&self) -> Result<(Vec<u8>, usize)> {
        let mut ids = Vec::with_capacity(2 * LAYERS * EXPERTS);
        let mut reordered = 0;
        for (layer, &cap) in self.base_caps.iter().enumerate() {
            for slot in 0..cap as usize {
                let eid = self.slot_owner[layer][slot]
                    .ok_or_else(|| Error(format!("empty boot slot {slot} in layer {layer}")))?;
                check!(
                    self.hot_slots[layer][eid as usize] == Some(slot as u16),
                    "inconsistent boot binding for expert {eid} in layer {layer}"
                );
                reordered += usize::from(eid as usize != slot);
                ids.extend_from_slice(&(eid as u16).to_le_bytes());
            }
        }
        Ok((ids, reordered))
    }
    pub const fn loaned_caps(&self) -> &[u32; LAYERS] { &self.loaned_caps }
    pub const fn loan_offsets(&self) -> &[usize; LAYERS] { &self.loan_offsets }
    pub const fn eviction_policy(&self) -> EvictionPolicy { self.eviction_policy }

    pub fn total_loaned_slots(&self) -> u32 {
        if self.loan_active { self.loaned_caps.iter().sum() } else { 0 }
    }

    pub fn is_resident(&self, layer: usize, eid: u16) -> bool {
        if layer >= LAYERS || (eid as usize) >= EXPERTS {
            return false;
        }
        !self.mode.uses_nvme_offload() || self.hot_slots[layer][eid as usize].is_some()
    }

    /// Activates `WS_LOAN` for decode passes, lending `pool_slots` idle staging GPU slots across
    /// layers adaptively weighted by `CapProfile::Routed` + observed `layer_misses`
    /// (`+384` free resident experts on TP2 -> ~11,121+/node!).
    pub fn activate_ws_loan(&mut self, pool_slots: usize) -> u32 {
        if !self.mode.uses_nvme_offload() || pool_slots == 0 || self.loan_active {
            return self.total_loaned_slots();
        }
        // Keep the existing placement until the normalized weights win a matched A/B.
        let balanced =
            self.mode == ResidencyMode::Tp2Offload && std::env::var("DS41_TP2_LOAN_BALANCE").as_deref() == Ok("1");
        let (loaned, offsets) = plan_loan(&self.base_caps, pool_slots, &self.layer_misses, balanced);
        let total: u32 = loaned.iter().sum();
        if total > 0 {
            self.loaned_caps = loaned;
            self.loan_offsets = offsets;
            self.loan_active = true;
        }
        total
    }

    fn advance_decode(&mut self, layer: usize) -> u64 {
        self.step_clock = self.step_clock.wrapping_add(1);
        if self.prefill_seed_only || (self.mode == ResidencyMode::Tp2Offload && ShortSeed::get() == ShortSeed::Repeat) {
            let window = &mut self.seed_protected[layer];
            window.rotate_right(1);
            window[0] = self.step_clock;
        }
        self.step_clock
    }

    /// Touches `last_used`, `freq`, and `corouting` on ALL-HIT decode layers (which represent
    /// ~70-80% of all layers!) so genuinely hot experts never stay at stale `last_used == 0`
    /// and `corouted-next` observes every co-routing transition.
    pub fn touch_all_hit(&mut self, layer: usize, active: &[u32]) {
        if layer >= LAYERS || !self.mode.uses_nvme_offload() {
            return;
        }
        let now = self.advance_decode(layer);
        let mut active_bitmap = [0u64; BITMAP_WORDS];
        let mut need_decay = false;
        for &eid in active {
            if (eid as usize) >= EXPERTS {
                continue;
            }
            active_bitmap[(eid as usize) >> 6] |= 1u64 << ((eid as usize) & 63);
            if let Some(slot) = self.hot_slots[layer][eid as usize] {
                self.last_used[layer][slot as usize] = now;
            }
            let f = &mut self.freq[layer][eid as usize];
            *f = f.saturating_add(1);
            if *f >= 4096 {
                need_decay = true;
            }
        }
        if need_decay {
            for f in &mut self.freq[layer] {
                *f >>= 1;
            }
        }
        if matches!(self.eviction_policy, EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext) {
            self.corouting[layer].record_step(&active_bitmap);
            if let Some(support) = &mut self.support {
                support.observe(layer, &active_bitmap);
            }
        }
    }

    /// Clamps logical resident capacities down to a cross-rank agreed `[u32; LAYERS]` vector
    /// (`agreed[l] = min_r(caps_r[l])`) so all ranks execute in exact lockstep even if live
    /// `/proc/meminfo` `MemAvailable` differed slightly across nodes at boot.
    /// Returns per-layer lists of evicted expert IDs so `MatrixSlots` clears their device pointers.
    pub fn lockstep_clamp_caps(&mut self, agreed: &[u32; LAYERS]) -> Result<Vec<Vec<u32>>> {
        check!(!self.loan_active, "cannot clamp base_caps while WS_LOAN is active");
        let floor = if debug_small_cap_enabled() { 1 } else { self.mode.min_layer_cap() };
        let mut evicted_per_layer = vec![Vec::new(); LAYERS];
        for l in 0..LAYERS {
            check!(
                agreed[l] >= floor && agreed[l] <= self.base_caps[l],
                "agreed cap {} at layer {l} outside [{floor}..={}]",
                agreed[l],
                self.base_caps[l]
            );
            for s in agreed[l] as usize..self.base_caps[l] as usize {
                check!(
                    self.inflight_pins[l][s] == 0,
                    "cannot clamp pinned slot {s} in layer {l}"
                );
            }
            for e in 0..EXPERTS {
                if let Some(slot) = self.hot_slots[l][e]
                    && u32::from(slot) >= agreed[l]
                {
                    self.hot_slots[l][e] = None;
                    self.slot_owner[l][slot as usize] = None;
                    self.last_used[l][slot as usize] = 0;
                    evicted_per_layer[l].push(e as u32);
                }
            }
            self.base_caps[l] = agreed[l];
        }
        self.min_layer_cap = self.base_caps.iter().copied().min().unwrap_or(0);
        Ok(evicted_per_layer)
    }

    /// Records that `(layer, eid)` was materialized into GPU resident slot `slot` of `resident_layers[layer]`.
    pub fn record_gpu_loaded(&mut self, layer: usize, eid: u32, slot: u16) -> Result<()> {
        check!(layer < LAYERS && (eid as usize) < EXPERTS, "out-of-range gpu load ({layer}, {eid})");
        let eff = self.base_caps[layer] + self.loaned_caps[layer];
        check!(u32::from(slot) < eff, "slot {slot} >= effective cap {eff} in layer {layer}");
        if let Some(prev_eid) = self.slot_owner[layer][slot as usize] {
            self.hot_slots[layer][prev_eid as usize] = None;
        }
        self.hot_slots[layer][eid as usize] = Some(slot);
        self.slot_owner[layer][slot as usize] = Some(eid);
        Ok(())
    }

    /// Deterministic lockstep LRU planner for in-place slot promotion in `resident_layers[layer]`.
    ///
    /// - Touches all resident active experts with the monotonic `step_clock` (zero wall-clock inputs).
    /// - Never evicts any active expert in `active` or any slot with `inflight_pins > 0`.
    /// - Breaks LRU ties canonically by ascending `slot` index so rank 0 and rank 1 agree bit-for-bit.
    /// - Does NOT mutate `hot_slots` / `slot_owner` until `commit_in_place_promotions` succeeds after GPU copy!
    pub fn plan_in_place_promotions(&mut self, layer: usize, active: &[u32]) -> Result<PromotionPlan> {
        check!(layer < LAYERS, "layer {layer} out of range");
        let mut hot_count = 0u32;
        let mut cold = Vec::new();
        let mut active_mask = [false; EXPERTS];
        let now = self.advance_decode(layer);
        let mut need_decay = false;
        for &eid in active {
            check!((eid as usize) < EXPERTS, "expert {eid} out of range");
            active_mask[eid as usize] = true;
            let f = &mut self.freq[layer][eid as usize];
            *f = f.saturating_add(1);
            if *f >= 4096 {
                need_decay = true;
            }
            if !self.mode.uses_nvme_offload() {
                hot_count += 1;
            } else if let Some(slot) = self.hot_slots[layer][eid as usize] {
                hot_count += 1;
                self.last_used[layer][slot as usize] = now;
            } else {
                cold.push(eid);
            }
        }
        if need_decay {
            for f in &mut self.freq[layer] {
                *f >>= 1;
            }
        }
        let tel = PagingTelemetry::from_counts(hot_count, cold.len() as u32);
        if cold.is_empty() && self.layer_materialized[layer] {
            return Ok(PromotionPlan::AllResidentHit(tel));
        }
        let cap = (self.base_caps[layer] + if self.loan_active { self.loaned_caps[layer] } else { 0 }) as usize;
        let mut active_bitmap = [0u64; BITMAP_WORDS];
        for &eid in active {
            active_bitmap[(eid as usize) >> 6] |= 1u64 << ((eid as usize) & 63);
        }
        if !self.layer_materialized[layer] || active.len() > cap {
            return Ok(PromotionPlan::StagingFallback(tel));
        }

        let use_corouted = matches!(self.eviction_policy, EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext);
        let keep_scores = if use_corouted {
            self.corouting[layer].keep_scores(&active_bitmap)
        } else {
            [0i64; EXPERTS]
        };

        // Empty places precede every occupied one, including unused loan slots.
        let mut candidates = Vec::with_capacity(cap);
        for slot in 0..cap {
            if self.inflight_pins[layer][slot] > 0 {
                continue;
            }
            let old = self.slot_owner[layer][slot];
            if old.is_some_and(|eid| active_mask[eid as usize]) {
                continue;
            }
            let key = old.map(|eid| self.victim_key(layer, slot, eid, keep_scores[eid as usize]));
            candidates.push((key, slot, old));
        }
        if candidates.len() < cold.len() {
            return Ok(PromotionPlan::StagingFallback(tel));
        }
        candidates.sort_unstable_by_key(|&(key, slot, _)| (key, slot));
        let replacements = cold
            .into_iter()
            .zip(candidates)
            .map(|(new_eid, (_, slot, old_eid))| SlotReplacement { slot, old_eid, new_eid })
            .collect();
        Ok(PromotionPlan::PromoteInPlace { replacements, telemetry: tel })
    }

    /// Atomically commits in-place slot promotions AFTER GPU `MatrixSlots::replace_slots` succeeds
    /// and updates `corouted-next` statistics for lockstep future evictions.
    pub fn commit_in_place_promotions(
        &mut self,
        layer: usize,
        active: &[u32],
        replacements: &[SlotReplacement],
    ) -> Result<()> {
        check!(layer < LAYERS, "layer {layer} out of range");
        let cap = (self.base_caps[layer] + if self.loan_active { self.loaned_caps[layer] } else { 0 }) as usize;
        let now = self.step_clock;
        if !replacements.is_empty() {
            self.layer_misses[layer] = self.layer_misses[layer].saturating_add(replacements.len() as u64);
        }
        for &SlotReplacement { slot, old_eid, new_eid } in replacements {
            check!(slot < cap && (new_eid as usize) < EXPERTS, "bad promotion ({slot}, {new_eid})");
            check!(self.slot_owner[layer][slot] == old_eid, "stale victim at slot {slot} in layer {layer}");
            if let Some(old) = old_eid {
                self.hot_slots[layer][old as usize] = None;
            }
            self.hot_slots[layer][new_eid as usize] = Some(slot as u16);
            self.slot_owner[layer][slot] = Some(new_eid);
            self.last_used[layer][slot] = now;
        }
        if matches!(self.eviction_policy, EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext) {
            let mut active_bitmap = [0u64; BITMAP_WORDS];
            for &eid in active {
                if (eid as usize) < EXPERTS {
                    active_bitmap[(eid as usize) >> 6] |= 1u64 << ((eid as usize) & 63);
                }
            }
            self.corouting[layer].record_step(&active_bitmap);
            if let Some(support) = &mut self.support {
                support.observe(layer, &active_bitmap);
            }
        }
        Ok(())
    }

    /// Deterministic lockstep `DS41_TP2_PREFILL_SEED=1` planner for wide prefill (`StagingFallback`).
    ///
    /// Given the prompt's `(eid, token_count)` histogram for `layer` (extracted directly from CSR
    /// `p.starts` with zero extra NVMe I/O), selects up to `max_seed` highest-frequency cold experts
    /// and pairs them with the lowest-frequency unpinned resident victims (never evicting any resident
    /// expert whose prompt token count >= the candidate's!). Pure integer + canonical tie-breaks so
    /// TP2 ranks stay 100% bit-exact lockstep.
    pub fn plan_prefill_seed(
        &mut self,
        layer: usize,
        active_counts: &[(u32, u32)],
        max_seed: usize,
    ) -> Result<Vec<SlotReplacement>> {
        self.plan_staged_seed(layer, active_counts, max_seed, false)
    }

    pub(super) fn plan_staged_seed(
        &mut self,
        layer: usize,
        active_counts: &[(u32, u32)],
        max_seed: usize,
        repeat: bool,
    ) -> Result<Vec<SlotReplacement>> {
        check!(layer < LAYERS, "layer {layer} out of range");
        if max_seed == 0 || !self.mode.uses_nvme_offload() || !self.layer_materialized[layer] {
            return Ok(Vec::new());
        }
        // A prompt can route all 384 experts together. Treating that as one decode
        // observation teaches spurious co-routes and skews the next workspace loan.
        if !self.prefill_seed_only {
            self.step_clock = self.step_clock.wrapping_add(1);
        }
        // Repeated short-prompt admissions never train the decode co-routing
        // graph, even if ordinary long prompts still record their histograms.
        let seed_only = self.prefill_seed_only || repeat;
        let now = self.step_clock;
        let cap = self.base_caps[layer] as usize;
        let mut counts = [0u32; EXPERTS];
        let mut cold_candidates: Vec<(u32, u32)> = Vec::new();
        let mut active_bitmap = [0u64; BITMAP_WORDS];
        let mut need_decay = false;
        for &(eid, cnt) in active_counts {
            check!((eid as usize) < EXPERTS, "prefill seed expert {eid} out of range");
            counts[eid as usize] = cnt;
            if !seed_only && cnt > 0 {
                active_bitmap[(eid as usize) >> 6] |= 1u64 << ((eid as usize) & 63);
                let f = &mut self.freq[layer][eid as usize];
                *f = f.saturating_add(cnt.min(64));
                if *f >= 4096 {
                    need_decay = true;
                }
            }
            if let Some(slot) = self.hot_slots[layer][eid as usize] {
                if !seed_only && cnt > 0 && (slot as usize) < cap {
                    self.last_used[layer][slot as usize] = now;
                }
            } else if cnt > u32::from(repeat) {
                cold_candidates.push((cnt, eid));
            }
        }
        if need_decay {
            for f in &mut self.freq[layer] {
                *f >>= 1;
            }
        }
        if !seed_only {
            if matches!(
                self.eviction_policy,
                EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext
            ) {
                self.corouting[layer].record_step(&active_bitmap);
            }
            self.layer_misses[layer] = self.layer_misses[layer].saturating_add(cold_candidates.len() as u64);
        }
        if cold_candidates.is_empty() {
            return Ok(Vec::new());
        }
        // Highest prompt token count first, canonical ascending eid tie-break.
        cold_candidates.sort_unstable_by(|&(c1, e1), &(c2, e2)| c2.cmp(&c1).then_with(|| e1.cmp(&e2)));
        cold_candidates.truncate(max_seed);

        // Require a strictly smaller prompt count, then use the decode victim order.
        let use_corouted = matches!(self.eviction_policy, EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext);
        let keep_scores = if use_corouted {
            self.corouting[layer].keep_scores(&[0u64; BITMAP_WORDS])
        } else {
            [0i64; EXPERTS]
        };
        let mut victims = Vec::with_capacity(cap);
        for slot in 0..cap {
            if self.inflight_pins[layer][slot] > 0 {
                continue;
            }
            let old = self.slot_owner[layer][slot];
            let count = old.map_or(0, |eid| counts[eid as usize]);
            let key = old.map(|eid| self.victim_key(layer, slot, eid, keep_scores[eid as usize]));
            victims.push((count, key, slot, old));
        }
        if (seed_only && use_corouted) || repeat {
            // The prompt gates admission. Rank eligible victims by decode value.
            victims.retain(|&(_, _, slot, _)| {
                let used = self.last_used[layer][slot];
                used == 0 || !self.seed_protected[layer].contains(&used)
            });
            let mut replacements = Vec::new();
            for (cold_cnt, new_eid) in cold_candidates {
                let best = victims.iter().enumerate()
                    .filter(|(_, v)| v.0 < cold_cnt)
                    .min_by_key(|(_, v)| (v.1, v.2))
                    .map(|(idx, _)| idx);
                // All subsequent candidates have equal or lower prompt counts.
                let Some(idx) = best else { break };
                let (_, _, slot, old_eid) = victims.swap_remove(idx);
                replacements.push(SlotReplacement { slot, old_eid, new_eid });
            }
            return Ok(replacements);
        }
        victims.sort_unstable_by_key(|&(cnt, key, slot, _)| (key.is_some(), cnt, key, slot));

        let mut replacements = Vec::new();
        for ((cold_cnt, new_eid), (vic_cnt, _, slot, old_eid)) in cold_candidates.into_iter().zip(victims) {
            if old_eid.is_some() && cold_cnt <= vic_cnt {
                break;
            }
            replacements.push(SlotReplacement { slot, old_eid, new_eid });
        }
        Ok(replacements)
    }

    /// Commits `plan_prefill_seed` promotions AFTER GPU `MatrixSlots::replace_slots` succeeds,
    /// recording each seeded expert in `corouting[layer]` so `corouted-next` retains prompt hot experts.
    pub fn commit_prefill_seed(&mut self, layer: usize, replacements: &[SlotReplacement]) -> Result<()> {
        check!(layer < LAYERS, "layer {layer} out of range");
        let cap = self.base_caps[layer] as usize;
        if self.prefill_seed_only && !replacements.is_empty() {
            self.step_clock = self.step_clock.wrapping_add(1);
        }
        let now = self.step_clock;
        for &SlotReplacement { slot, old_eid, new_eid } in replacements {
            check!(slot < cap && (new_eid as usize) < EXPERTS, "bad prefill seed ({slot}, {new_eid})");
            check!(self.slot_owner[layer][slot] == old_eid, "stale prefill seed victim at slot {slot} in layer {layer}");
            if let Some(old) = old_eid {
                self.hot_slots[layer][old as usize] = None;
            }
            self.hot_slots[layer][new_eid as usize] = Some(slot as u16);
            self.slot_owner[layer][slot] = Some(new_eid);
            self.last_used[layer][slot] = now;
            self.corouting[layer].record_seed(new_eid as u16);
        }
        Ok(())
    }

    /// Marks `layer` as having its GPU resident `MatrixSlots` materialized and ready for zero-sync hits.
    pub fn mark_layer_materialized(&mut self, layer: usize) -> Result<()> {
        check!(layer < LAYERS, "layer {layer} out of range");
        self.layer_materialized[layer] = true;
        Ok(())
    }

    pub fn is_layer_materialized(&self, layer: usize) -> bool {
        layer < LAYERS && self.layer_materialized[layer]
    }

    /// Checks whether every expert in `active` is materialized in GPU-resident memory for `layer`.
    pub fn is_all_resident_hit(&self, layer: usize, active: &[u32]) -> Result<bool> {
        check!(layer < LAYERS, "layer {layer} out of range");
        if !self.layer_materialized[layer] {
            return Ok(false);
        }
        for &eid in active {
            check!((eid as usize) < EXPERTS, "expert {eid} out of range");
            if self.hot_slots[layer][eid as usize].is_none() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Computes graph eligibility for CUDA graph capture/replay gating.
    pub fn graph_eligibility(&self, all_resident_hit: bool) -> PagingGraphEligibility {
        if !self.mode.uses_nvme_offload() {
            return PagingGraphEligibility::new(true, false, false, EXPERTS as u32);
        }
        PagingGraphEligibility::new(
            all_resident_hit,
            self.gpu_doorbell,
            self.loan_active,
            self.min_layer_cap,
        )
    }

    /// Reclaims ALL `WS_LOAN` slots strictly before any pass that may touch `staging` (`rows > 8` or
    /// `rows > ws_head_rows` or split/sliced prefill). Fails closed if any loan slot is pinned in-flight.
    /// Returns per-layer lists of evicted expert IDs so `MatrixSlots::clear_experts` resets them to `nowhere`.
    pub fn reclaim_ws_loan_for_pass(&mut self, rows: u32, split: bool, sliced: bool) -> Result<Vec<Vec<u32>>> {
        let mut evicted_per_layer = vec![Vec::new(); LAYERS];
        if !self.loan_active {
            return Ok(evicted_per_layer);
        }
        if !split && !sliced && rows <= self.ws_head_rows {
            return Ok(evicted_per_layer);
        }
        self.force_reclaim_ws_loan(&mut evicted_per_layer)?;
        Ok(evicted_per_layer)
    }

    /// Reclaims ALL `WS_LOAN` slots while **keeping the hottest experts** (`reclaim_loan_keep_hot`
    /// parity with Knapcio `ds41_tp2_expert_cache.hpp:1168`): evicts the `occupied - base_cap`
    /// coldest slots across `0..base_cap + loaned_cap` using `corouted-next` + frequency tier + LRU,
    /// and returns `(moves, evicted_per_layer)` so the caller copies surviving hot loaned experts
    /// into freed base slots via GPU-to-GPU `cuMemcpyDtoDAsync_v2` (ZERO hot domain experts lost
    /// across prompt transitions!). Fails closed if any slot in `0..eff` is pinned in-flight.
    pub fn reclaim_ws_loan_keep_hot(&mut self) -> Result<(Vec<LoanMove>, Vec<Vec<u32>>)> {
        let mut moves = Vec::new();
        let mut evicted_per_layer = vec![Vec::new(); LAYERS];
        if !self.loan_active {
            return Ok((moves, evicted_per_layer));
        }
        let use_corouted = matches!(self.eviction_policy, EvictionPolicy::CoRouted | EvictionPolicy::CoRoutedNext);
        for l in 0..LAYERS {
            let base = self.base_caps[l] as usize;
            let loan = self.loaned_caps[l] as usize;
            let eff = base + loan;
            for s in 0..eff {
                check!(
                    self.inflight_pins[l][s] == 0,
                    "cannot reclaim WS_LOAN in layer {l} while slot {s} is pinned in-flight"
                );
            }
            if loan == 0 {
                self.loan_offsets[l] = 0;
                continue;
            }
            let loan_offset = self.loan_offsets[l];
            let keep_scores = if use_corouted {
                self.corouting[l].keep_scores(&[0u64; BITMAP_WORDS])
            } else {
                [0i64; EXPERTS]
            };
            let mut occupied = Vec::with_capacity(eff);
            for s in 0..eff {
                if let Some(eid) = self.slot_owner[l][s] {
                    let key = self.victim_key(l, s, eid, keep_scores[eid as usize]);
                    occupied.push((key, s, eid));
                }
            }
            if occupied.len() > base {
                occupied.sort_unstable_by_key(|&(key, _, _)| key);
                let drop_n = occupied.len() - base;
                for &(_, s, eid) in &occupied[..drop_n] {
                    self.hot_slots[l][eid as usize] = None;
                    self.slot_owner[l][s] = None;
                    self.last_used[l][s] = 0;
                    evicted_per_layer[l].push(eid);
                }
            }
            let mut to = 0usize;
            for s in base..eff {
                let Some(eid) = self.slot_owner[l][s] else {
                    continue;
                };
                while to < base && self.slot_owner[l][to].is_some() {
                    to += 1;
                }
                check!(to < base, "reclaim_ws_loan_keep_hot internal slot conservation violation at layer {l}");
                let used = self.last_used[l][s];
                self.slot_owner[l][s] = None;
                self.last_used[l][s] = 0;
                self.slot_owner[l][to] = Some(eid);
                self.hot_slots[l][eid as usize] = Some(to as u16);
                self.last_used[l][to] = used;
                moves.push(LoanMove {
                    layer: l,
                    eid,
                    from_staging_slot: loan_offset + (s - base),
                    to_base_slot: to,
                });
                to += 1;
            }
            self.loaned_caps[l] = 0;
            self.loan_offsets[l] = 0;
        }
        self.loan_active = false;
        Ok((moves, evicted_per_layer))
    }

    /// Unconditionally reclaims all `WS_LOAN` slots (used before prefill or `StagingFallback`).
    pub fn force_reclaim_ws_loan(&mut self, evicted_per_layer: &mut [Vec<u32>]) -> Result<()> {
        if !self.loan_active {
            return Ok(());
        }
        for l in 0..LAYERS {
            let base = self.base_caps[l] as usize;
            let eff = base + self.loaned_caps[l] as usize;
            for s in base..eff {
                check!(
                    self.inflight_pins[l][s] == 0,
                    "cannot reclaim WS_LOAN slot {s} in layer {l} while pinned in-flight"
                );
            }
            for e in 0..EXPERTS {
                if let Some(slot) = self.hot_slots[l][e]
                    && (slot as usize) >= base
                {
                    self.hot_slots[l][e] = None;
                    self.slot_owner[l][slot as usize] = None;
                    self.last_used[l][slot as usize] = 0;
                    evicted_per_layer[l].push(e as u32);
                }
            }
            self.loaned_caps[l] = 0;
            self.loan_offsets[l] = 0;
        }
        self.loan_active = false;
        Ok(())
    }

    /// Classifies `active` into `(hot_eids, cold_eids)` and computes deterministic `PagingTelemetry`.
    pub fn classify_layer(&self, layer: usize, active: &[u32]) -> Result<(Vec<u32>, Vec<u32>, PagingTelemetry)> {
        check!(layer < LAYERS, "layer {layer} out of range");
        let mut hot = Vec::with_capacity(active.len());
        let mut cold = Vec::new();
        for &eid in active {
            check!((eid as usize) < EXPERTS, "expert {eid} out of range");
            if !self.mode.uses_nvme_offload() || self.hot_slots[layer][eid as usize].is_some() {
                hot.push(eid);
            } else {
                cold.push(eid);
            }
        }
        let tel = PagingTelemetry::from_counts(hot.len() as u32, cold.len() as u32);
        Ok((hot, cold, tel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_counts_decode_runs_not_rows_or_prefill_chunks() {
        let mut support = DecodeSupport::new();
        let all = [u64::MAX; BITMAP_WORDS];
        support.observe(1, &all);
        assert_eq!(support.credit(1, 0), 0);
        for run in 0..1024 {
            support.begin(true);
            support.observe(0, &all);
            support.begin(true);
            support.begin(false);
            for _ in 0..3 {
                support.begin(false);
                support.observe(1, &all);
            }
            assert_eq!(support.counts[0], [0; EXPERTS]);
            assert_eq!(support.counts[1][0], support.counts[1][EXPERTS - 1]);
            if run == 0 {
                assert_eq!(support.credit(1, 0), 32 * 1024);
            }
            if run == 128 {
                assert_eq!(support.counts[1][0], 65);
            }
        }
        assert_eq!(support.counts[1][0], 255);
    }

    #[test]
    fn support_is_negotiated_and_preserves_mandatory_admission_and_pins() {
        let mut state = boot_cache(false);
        state.support = None;
        let default = state.promotion_policy(true, 32);
        state.support = Some(Box::new(DecodeSupport::new()));
        assert_eq!(state.promotion_policy(true, 32) ^ default, 1 << 15);
        state.begin_support_pass(true);
        state.touch_all_hit(0, &[3]);
        state.begin_support_pass(false);
        state.touch_all_hit(0, &[2, 7]);
        let PromotionPlan::PromoteInPlace { replacements, .. } = state.plan_in_place_promotions(0, &[2, 300]).unwrap()
        else {
            panic!("missing promotion")
        };
        assert_ne!(replacements[0].old_eid, Some(2));
        state.commit_in_place_promotions(0, &[2, 300], &replacements).unwrap();
        assert!(state.is_resident(0, 300));
        let stats = state.support.as_ref().unwrap();
        assert_eq!([2, 3, 7, 300].map(|e| stats.counts[0][e]), [1, 0, 1, 1]);
        // At equal co-routing scores, a repeat beats a single run even when older.
        state.begin_support_pass(true);
        state.begin_support_pass(false);
        state.touch_all_hit(0, &[7]);
        state.touch_all_hit(0, &[8]);
        let slot = |e: usize| state.hot_slots[0][e].unwrap() as usize;
        assert!(state.victim_key(0, slot(7), 7, 0) > state.victim_key(0, slot(8), 8, 0));
    }

    fn boot_cache(ranked: bool) -> OffloadState {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [192; LAYERS], true, false).unwrap();
        state.eviction_policy = EvictionPolicy::CoRoutedNext;
        state.set_ranked_boot(ranked);
        for slot in 0..192 {
            // Deliberately permute the resident IDs. Rank belongs to the
            // disk slot, independent of the expert number and file offset.
            state.record_gpu_loaded(0, (slot * 73 + 13) % 192, slot as u16).unwrap();
        }
        state.mark_layer_materialized(0).unwrap();
        state
    }

    #[test]
    fn missing_one_layer_hit_changes_the_next_eviction() {
        // Two readers of a single overwriteable hint can observe different
        // histories even though the GPU executed identical routes.
        let victim = |saw_first: bool| {
            let mut state = boot_cache(false);
            for id in 0..192 {
                state.record_gpu_loaded(1, id, id as u16).unwrap();
            }
            state.mark_layer_materialized(1).unwrap();
            if saw_first {
                state.touch_all_hit(0, &[13, 14, 15, 16, 17, 18]);
            }
            state.touch_all_hit(1, &[31, 32, 33, 34, 35, 36]);
            let PromotionPlan::PromoteInPlace { replacements, .. } =
                state.plan_in_place_promotions(0, &[0, 1, 2, 3, 4, 300]).unwrap()
            else {
                panic!("missing promotion")
            };
            replacements[0].old_eid
        };
        assert_eq!(victim(false), Some(13));
        assert_ne!(victim(true), victim(false));
    }

    #[test]
    fn boot_prior_only_breaks_untouched_ties_and_skips_protected_slots() {
        let mut state = boot_cache(true);
        let hot = state.slot_owner[0][191].unwrap();
        state.inflight_pins[0][190] = 1;
        let active = [hot, 207, 208];
        let PromotionPlan::PromoteInPlace { replacements, .. } = state.plan_in_place_promotions(0, &active).unwrap()
        else {
            panic!("missing promotions")
        };
        assert_eq!(replacements.iter().map(|r| r.slot).collect::<Vec<_>>(), [189, 188]);
        state.commit_in_place_promotions(0, &active, &replacements).unwrap();
        assert_eq!(state.hot_slots[0][207], Some(189));
        assert!(state.last_used[0][189] != 0);

        let mut ordinary = boot_cache(false);
        let PromotionPlan::PromoteInPlace { replacements, .. } = ordinary.plan_in_place_promotions(0, &[300]).unwrap()
        else {
            panic!("missing promotion")
        };
        assert_eq!(replacements[0].slot, 0);
        assert_ne!(state.promotion_policy(true, 16), ordinary.promotion_policy(true, 16));
    }

    #[test]
    fn tp2_corouted_and_lru_consult_recency_before_stale_frequency() {
        let mut state = boot_cache(true);
        state.last_used[0].fill(20);
        let a = state.slot_owner[0][177].unwrap();
        let b = state.slot_owner[0][0].unwrap();
        state.last_used[0][177] = 5;
        state.freq[0][a as usize] = 4095;
        for policy in [
            EvictionPolicy::CoRoutedNext,
            EvictionPolicy::CoRouted,
            EvictionPolicy::Lru,
        ] {
            state.eviction_policy = policy;
            let PromotionPlan::PromoteInPlace { replacements, .. } = state.plan_in_place_promotions(0, &[333]).unwrap()
            else {
                panic!("missing promotion")
            };
            assert_eq!(replacements[0].old_eid, Some(a));
            assert!(state.victim_key(0, 177, a, 1) > state.victim_key(0, 0, b, 0));
        }
        state.eviction_policy = EvictionPolicy::DecayingLfu;
        assert!(state.victim_key(0, 177, a, 0) > state.victim_key(0, 0, b, 0));
    }

    #[test]
    fn ranked_seed_and_workspace_reclaim_use_the_same_cold_end() {
        for only in [false, true] {
            let mut state = boot_cache(true);
            state.prefill_seed_only = only;
            let seeds = state.plan_prefill_seed(0, &[(300, 10), (301, 20)], 2).unwrap();
            assert_eq!(seeds.iter().map(|r| r.slot).collect::<Vec<_>>(), [191, 190]);
        }
        let mut state = boot_cache(true);
        let cold = state.slot_owner[0][191].unwrap();
        assert!(state.activate_ws_loan(384) > 0);
        let PromotionPlan::PromoteInPlace { replacements, .. } = state.plan_in_place_promotions(0, &[301]).unwrap()
        else {
            panic!("missing loan slot")
        };
        assert_eq!(replacements[0].slot, 192);
        state.commit_in_place_promotions(0, &[301], &replacements).unwrap();
        let (_, evicted) = state.reclaim_ws_loan_keep_hot().unwrap();
        assert_eq!(evicted[0], [cold]);
        assert_eq!(state.hot_slots[0][301], Some(191));
    }

    #[test]
    fn warm_distinguishes_all_effective_eviction_and_seed_policies() {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [267; LAYERS], true, false).unwrap();
        let mut seen = std::collections::HashSet::new();
        for eviction in [
            EvictionPolicy::Lru,
            EvictionPolicy::DecayingLfu,
            EvictionPolicy::CoRouted,
            EvictionPolicy::CoRoutedNext,
        ] {
            state.eviction_policy = eviction;
            for only in [false, true] {
                state.prefill_seed_only = only;
                let disabled = state.promotion_policy(false, 0);
                assert!(seen.insert(disabled));
                assert_eq!(disabled, state.promotion_policy(false, EXPERTS));
                for limit in 0..=EXPERTS {
                    assert!(seen.insert(state.promotion_policy(true, limit)));
                }
            }
        }
    }

    #[test]
    fn normalized_loan_follows_misses_without_overlapping_the_overflow_tail() {
        let mut caps = [240; LAYERS];
        caps[0] = EXPERTS as u32;
        let mut misses = [0; LAYERS];
        assert_eq!(
            plan_ws_loan_caps_adaptive(&caps, 256, &misses),
            plan_ws_loan_caps(&caps, 256)
        );
        misses[8] = 7;
        misses[9] = 7;
        let normal = plan_ws_loan_caps_adaptive(&caps, 256, &misses);
        let legacy = plan_loan(&caps, 256, &misses, false);
        assert!(normal.0[8] + normal.0[9] >= 128);
        assert!(legacy.0[8] + legacy.0[9] < 32);
        misses[8] = u64::MAX;
        misses[9] = u64::MAX;
        assert_eq!(normal, plan_ws_loan_caps_adaptive(&caps, 256, &misses));
        for slots in [1, 64, 256, 384] {
            let (loan, offset) = plan_ws_loan_caps_adaptive(&caps, slots, &misses);
            let mut end = 0;
            for l in 0..LAYERS {
                assert_eq!(offset[l], end);
                assert!(loan[l] + caps[l] <= EXPERTS as u32);
                end += loan[l] as usize;
            }
            assert_eq!(end, slots);
        }
    }

    #[test]
    fn seed_count_gates_admission_but_decode_history_chooses_the_victim() {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [192; LAYERS], true, true).unwrap();
        state.prefill_seed_only = true;
        for eid in 0..192 {
            state.record_gpu_loaded(0, eid, eid as u16).unwrap();
        }
        state.mark_layer_materialized(0).unwrap();
        for _ in 0..12 {
            state.touch_all_hit(0, &[0]);
        }
        for eid in 1..=4 {
            state.touch_all_hit(0, &[eid]);
        }
        for _ in 0..40 {
            state.touch_all_hit(1, &[1]);
        }
        // Expert 0 has valuable history, 1..4 are recent, 5 is pinned,
        // 6 occurs once, 7..191 tie the cold demand and are ineligible.
        state.inflight_pins[0][5] = 1;
        let mut counts: Vec<_> = (7..192).map(|e| (e, 2)).collect();
        counts.extend([(6, 1), (192, 2), (193, 1), (194, 1)]);
        let seeds = state.plan_prefill_seed(0, &counts, 16).unwrap();
        assert_eq!(seeds.len(), 2);
        assert_eq!((seeds[0].slot, seeds[0].new_eid), (6, 192));
        assert_eq!((seeds[1].slot, seeds[1].new_eid), (0, 193));
        state.commit_prefill_seed(0, &seeds).unwrap();
    }

    #[test]
    fn short_seeds_require_opt_in_and_a_short_chunk_with_enough_retained_rows() {
        for rows in [128, 152, 256, 511] {
            assert_eq!(short_seed_limit(rows, rows, false, 32), 0);
            assert_eq!(short_seed_limit(rows, rows, true, 32), 16);
            assert_eq!(short_seed_limit(rows, rows, true, 5), 5);
            assert_eq!(short_seed_limit(rows, rows, true, 0), 0);
        }
        assert_eq!(short_seed_limit(256, 128, true, 32), 16);
        for (rows, kept) in [(127, 127), (256, 127), (512, 511), (16384, 256)] {
            assert_eq!(short_seed_limit(rows, kept, true, 32), 0);
        }
    }

    #[test]
    fn repeated_short_mode_has_its_own_wire_value_and_excludes_trimmed_long_prompts() {
        assert_eq!(ShortSeed::parse(None), ShortSeed::Off);
        assert_eq!(ShortSeed::parse(Some("1")), ShortSeed::Legacy);
        assert_eq!(ShortSeed::parse(Some("true")), ShortSeed::Off);
        assert_eq!(ShortSeed::parse(Some("repeat")), ShortSeed::Repeat);
        for (value, mode) in [ShortSeed::Off, ShortSeed::Legacy, ShortSeed::Repeat]
            .into_iter()
            .enumerate()
        {
            assert_eq!((mode as u32) << 6, (value as u32) * 64);
        }
        for rows in [32, 45, 124, 128, 152, 511] {
            assert_eq!(ShortSeed::Repeat.limit(rows, rows, 32), 16);
            assert_eq!(ShortSeed::Repeat.limit(rows, 32, 4), 4);
            assert_eq!(ShortSeed::Repeat.limit(rows, rows, 0), 0);
            assert_eq!(ShortSeed::Off.limit(rows, rows, 16), 0);
            assert_eq!(
                ShortSeed::Legacy.limit(rows, rows, 16),
                if rows >= 128 { 16 } else { 0 }
            );
        }
        for (rows, kept) in [(6, 6), (31, 31), (32, 33), (124, 31), (512, 55), (16384, 152)] {
            assert_eq!(ShortSeed::Repeat.limit(rows, kept, 32), 0);
        }
    }

    #[test]
    fn repeated_short_admissions_leave_decode_history_and_singletons_alone() {
        let mut state = boot_cache(false);
        state.prefill_seed_only = false;
        state.inflight_pins[0][0] = 1;
        state.last_used[0][1] = 9;
        state.seed_protected[0][0] = 9;
        state.step_clock = 9;
        let before = (state.freq[0], state.last_used[0], state.layer_misses);
        let mut expected = state.corouting[0].clone();
        // Only slots 0..3 have a smaller count than any eligible candidate.
        let mut counts: Vec<_> = state.slot_owner[0][4..192]
            .iter()
            .map(|eid| (eid.unwrap(), 3))
            .collect();
        counts.extend([(194, 1), (193, 3), (192, 2), (195, 0)]);
        let plan = state.plan_staged_seed(0, &counts, 16, true).unwrap();
        assert_eq!(
            plan.iter().map(|s| (s.slot, s.new_eid)).collect::<Vec<_>>(),
            [(2, 193), (3, 192)]
        );
        assert_eq!(before, (state.freq[0], state.last_used[0], state.layer_misses));
        assert_eq!(state.corouting[0], expected);
        assert!(!state.is_resident(0, 193));
        state.commit_prefill_seed(0, &plan).unwrap();
        for seed in plan {
            assert_eq!(state.hot_slots[0][seed.new_eid as usize], Some(seed.slot as u16));
            assert!(!state.is_resident(0, seed.old_eid.unwrap() as u16));
            expected.record_seed(seed.new_eid as u16);
        }
        assert!(!state.is_resident(0, 194));
        assert_eq!(state.corouting[0], expected);
        assert!(state.plan_staged_seed(0, &counts, 16, true).unwrap().is_empty());
    }

    #[test]
    fn short_seeds_admit_only_the_top_staged_experts_without_learning_demand_in_seed_only_mode() {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [192; LAYERS], true, true).unwrap();
        state.prefill_seed_only = true;
        for eid in 0..192 {
            state.record_gpu_loaded(0, eid, eid as u16).unwrap();
        }
        state.mark_layer_materialized(0).unwrap();
        state.inflight_pins[0][0] = 1;
        let before_freq = state.freq[0];
        let mut expected = state.corouting[0].clone();
        let counts: Vec<_> = (192..224).map(|eid| (eid, eid - 191)).collect();
        let limit = short_seed_limit(152, 152, true, 32);
        let seeds = state.plan_prefill_seed(0, &counts, limit).unwrap();
        assert_eq!(seeds.len(), 16);
        for (seed, eid) in seeds.iter().zip((208..224).rev()) {
            assert_eq!(seed.new_eid, eid);
            assert_ne!(seed.slot, 0);
            expected.record_seed(eid as u16);
        }
        state.commit_prefill_seed(0, &seeds).unwrap();
        assert_eq!(state.freq[0], before_freq);
        assert_eq!(state.layer_misses, [0; LAYERS]);
        assert_eq!(state.corouting[0], expected);
    }

    #[test]
    fn seed_only_preserves_decode_history_and_loan_weights_until_admission() {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [192; LAYERS], true, true).unwrap();
        state.prefill_seed_only = true;
        for eid in 0..192 {
            state.record_gpu_loaded(0, eid, eid as u16).unwrap();
        }
        state.mark_layer_materialized(0).unwrap();
        state.touch_all_hit(0, &[2, 5, 7]);
        let before = state.corouting[0].clone();
        let before_clock = state.step_clock;
        let before_used = state.last_used[0];
        let before_freq = state.freq[0];
        let mut counts: Vec<_> = (0..EXPERTS as u32).map(|e| (e, 32)).collect();
        counts[320].1 = 100;
        let seeds = state.plan_prefill_seed(0, &counts, 32).unwrap();
        assert_eq!(seeds.len(), 1);
        assert_eq!(seeds[0].new_eid, 320);
        assert_eq!(state.step_clock, before_clock);
        assert_eq!(state.last_used[0], before_used);
        assert_eq!(state.freq[0], before_freq);
        assert_eq!(state.layer_misses, [0; LAYERS]);
        assert_eq!(state.corouting[0], before);
        assert!(!state.is_resident(0, 320));

        state.commit_prefill_seed(0, &seeds).unwrap();
        assert!(state.is_resident(0, 320));
        assert_eq!(state.last_used[0][seeds[0].slot], before_clock + 1);
        let mut expected = before;
        expected.record_seed(320);
        assert_eq!(state.corouting[0], expected);
        state.activate_ws_loan(384);
        assert_eq!(state.loaned_caps, plan_ws_loan_caps(&[192; LAYERS], 384).0);

        // Real decode promotions still update demand counters and transition history.
        let active = [2, 321];
        let PromotionPlan::PromoteInPlace { replacements, .. } = state.plan_in_place_promotions(0, &active).unwrap()
        else {
            panic!("expected decode promotion")
        };
        state.commit_in_place_promotions(0, &active, &replacements).unwrap();
        assert_eq!(state.layer_misses[0], 1);
        assert_eq!(state.freq[0][321], 1);
        assert_eq!(state.freq[0][2], before_freq[2] + 1);
    }

    #[test]
    fn ranked_support_uses_only_the_clamped_permutation_and_ages() {
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, [384; LAYERS], false, false).unwrap();
        state.support = None;
        assert!(!state.seed_boot_support().unwrap());
        state.support = Some(Box::new(DecodeSupport::new()));
        assert!(!state.seed_boot_support().unwrap());
        state.set_ranked_boot(true);
        assert!(state.seed_boot_support().is_err());
        for layer in 0..LAYERS {
            for slot in 0..384 {
                state.record_gpu_loaded(layer, 383 - slot, slot as u16).unwrap();
            }
        }
        let mut caps = [384; LAYERS];
        caps[0] = 192;
        state.lockstep_clamp_caps(&caps).unwrap();
        let before = state.boot_bindings().unwrap();
        assert!(state.seed_boot_support().unwrap());
        assert_eq!(before, state.boot_bindings().unwrap());
        let counts = &state.support.as_ref().unwrap().counts;
        assert_eq!(counts[0][383], 16);
        assert_eq!(counts[0][191], 0);
        assert_eq!(counts[1][191], 4);
        assert_eq!(counts[1][0], 0);
        assert!(counts[1].windows(2).all(|p| p[0] <= p[1]));
        for _ in 0..129 {
            state.begin_support_pass(true);
            state.begin_support_pass(false);
        }
        assert_eq!(state.support.as_ref().unwrap().counts[1][383], 8);
        assert!(state.seed_boot_support().is_err());
    }

    #[test]
    fn boot_bindings_follow_the_pack_permutation_and_ignore_clamped_slots() {
        let mut caps = [192; LAYERS];
        caps[0] += 3;
        let mut state = OffloadState::new(ResidencyMode::Tp2Offload, caps, false, false).unwrap();
        assert!(state.boot_bindings().is_err());
        for (layer, &cap) in caps.iter().enumerate() {
            for slot in 0..cap {
                let eid = if layer == 0 { 383 - slot } else { slot };
                state.record_gpu_loaded(layer, eid, slot as u16).unwrap();
            }
        }
        let (before, changed) = state.boot_bindings().unwrap();
        assert_eq!(changed, 195);
        let evicted = state.lockstep_clamp_caps(&[192; LAYERS]).unwrap();
        assert_eq!(evicted[0], [189, 190, 191]);
        let (after, changed) = state.boot_bindings().unwrap();
        assert_eq!(changed, 192);
        assert_eq!(after.len(), 2 * 192 * LAYERS);
        assert_eq!(&after[..384], &before[..384]);
        assert_eq!(&after[384..], &before[390..]);
        assert_eq!(&after[..2], &383u16.to_le_bytes());
        assert!(state.is_resident(0, 383) && !state.is_resident(0, 191));
    }

    #[test]
    fn in_place_lru_promotion_is_lockstep_never_evicts_active_and_hits_on_reuse() {
        let mut caps = [192u32; LAYERS];
        caps[0] = 200;
        let mut r0 = OffloadState::new(ResidencyMode::Tp2Offload, caps, false, false).unwrap();
        let mut r1 = OffloadState::new(ResidencyMode::Tp2Offload, caps, false, false).unwrap();
        for l in 0..LAYERS {
            for s in 0..caps[l] {
                r0.record_gpu_loaded(l, s, s as u16).unwrap();
                r1.record_gpu_loaded(l, s, s as u16).unwrap();
            }
            r0.mark_layer_materialized(l).unwrap();
            r1.mark_layer_materialized(l).unwrap();
        }

        // Simulate rank 0 having 200 and rank 1 clamping to 192 -> evicted list returns 192..200.
        let mut agreed = caps;
        agreed[0] = 192;
        let evicted = r0.lockstep_clamp_caps(&agreed).unwrap();
        let _ = r1.lockstep_clamp_caps(&agreed).unwrap();
        assert_eq!(evicted[0], (192..200u32).collect::<Vec<_>>());

        // Step 1: 4 hot experts (0,1,2,3) + 2 cold experts (192, 350).
        let active = [0, 1, 2, 3, 192, 350];
        let p0 = r0.plan_in_place_promotions(0, &active).unwrap();
        let p1 = r1.plan_in_place_promotions(0, &active).unwrap();
        assert_eq!(p0, p1, "LRU promotion plan must be bit-identical across TP2 ranks");
        let PromotionPlan::PromoteInPlace { replacements, telemetry } = p0 else {
            panic!("expected PromoteInPlace");
        };
        assert_eq!((telemetry.layer_hits, telemetry.layer_misses), (4, 2));
        assert_eq!(replacements.len(), 2);
        for repl in &replacements {
            assert!(!active.contains(&repl.old_eid.unwrap()), "active expert must NEVER be evicted!");
            assert!(repl.slot < 192);
        }
        r0.commit_in_place_promotions(0, &active, &replacements).unwrap();
        r1.commit_in_place_promotions(0, &active, &replacements).unwrap();

        // Step 2: Same active experts -> 100% AllResidentHit (zero copies, zero NVMe!).
        let p0_next = r0.plan_in_place_promotions(0, &active).unwrap();
        assert!(matches!(
            p0_next,
            PromotionPlan::AllResidentHit(PagingTelemetry { layer_hits: 6, layer_misses: 0, p_cold_q16: 0 })
        ));

        // Step 3: Activate WS_LOAN (+384 staging slots) -> cold experts land in empty loan slots first,
        // then force_reclaim_ws_loan returns the exact loaned experts and clears them cleanly!
        let loaned = r0.activate_ws_loan(384);
        assert_eq!(loaned, 384);
        let cold_for_loan = [0, 1, 2, 3, 360, 361];
        let p_loan = r0.plan_in_place_promotions(0, &cold_for_loan).unwrap();
        let PromotionPlan::PromoteInPlace { replacements: loan_repls, .. } = p_loan else {
            panic!("expected loan promotion");
        };
        assert!(loan_repls.iter().all(|r| r.slot >= 192 && r.old_eid.is_none()), "empty WS_LOAN slots must be chosen before evicting base slots!");
        r0.commit_in_place_promotions(0, &cold_for_loan, &loan_repls).unwrap();
        let mut reclaimed = vec![Vec::new(); LAYERS];
        r0.force_reclaim_ws_loan(&mut reclaimed).unwrap();
        assert_eq!(reclaimed[0], vec![360, 361]);
        assert!(!r0.is_loan_active());
        assert!(!r0.is_resident(0, 360) && !r0.is_resident(0, 361));

        // Step 4: DS41_TP2_PREFILL_SEED promotes top prompt cold experts over unused resident slots,
        // never evicting hotter resident experts, identically across TP2 ranks.
        let mut hist = vec![(0u32, 50u32), (1, 40), (355, 25), (356, 12), (357, 1)];
        // Give resident 2..192 count=0 so 355, 356, 357 beat them cleanly.
        let s0 = r0.plan_prefill_seed(0, &hist, 2).unwrap();
        let s1 = r1.plan_prefill_seed(0, &hist, 2).unwrap();
        assert_eq!(s0, s1, "prefill seed must be lockstep deterministic across TP2 ranks");
        assert_eq!(s0.len(), 2);
        assert_eq!(s0[0].new_eid, 355);
        assert_eq!(s0[1].new_eid, 356);
        assert!(s0.iter().all(|r| r.old_eid != Some(0) && r.old_eid != Some(1)));
        r0.commit_prefill_seed(0, &s0).unwrap();
        assert!(r0.is_resident(0, 355) && r0.is_resident(0, 356));
        hist.clear();
    }

    #[test]
    fn reclaim_ws_loan_keep_hot_retains_hot_loaned_experts_in_lockstep() {
        let caps = [192u32; LAYERS];
        let mut r0 = OffloadState::new(ResidencyMode::Tp2Offload, caps, false, false).unwrap();
        let mut r1 = OffloadState::new(ResidencyMode::Tp2Offload, caps, false, false).unwrap();
        for l in 0..LAYERS {
            for s in 0..caps[l] {
                r0.record_gpu_loaded(l, s, s as u16).unwrap();
                r1.record_gpu_loaded(l, s, s as u16).unwrap();
            }
            r0.mark_layer_materialized(l).unwrap();
            r1.mark_layer_materialized(l).unwrap();
        }
        assert!(r0.activate_ws_loan(384) > 0);
        assert!(r1.activate_ws_loan(384) > 0);
        let hot_loaned = [250u32, 251, 252, 253];
        for r in [&mut r0, &mut r1] {
            let repls = match r.plan_in_place_promotions(0, &hot_loaned).unwrap() {
                PromotionPlan::PromoteInPlace { replacements, .. } => replacements,
                other => panic!("expected PromoteInPlace, got {other:?}"),
            };
            assert!(repls.iter().all(|x| x.slot >= 192));
            r.commit_in_place_promotions(0, &hot_loaned, &repls).unwrap();
            for _ in 0..4 {
                r.touch_all_hit(0, &hot_loaned);
            }
        }
        let (m0, e0) = r0.reclaim_ws_loan_keep_hot().unwrap();
        let (m1, e1) = r1.reclaim_ws_loan_keep_hot().unwrap();
        assert_eq!(m0, m1, "ranks must agree bit-for-bit on LoanMoves");
        assert_eq!(e0, e1, "ranks must agree bit-for-bit on evicted victims");
        assert!(!r0.is_loan_active());
        for &eid in &hot_loaned {
            assert!(r0.is_resident(0, eid as u16), "hot loaned expert {eid} must survive reclaim");
            assert!((r0.hot_slots[0][eid as usize].unwrap() as usize) < 192);
        }
        assert_eq!(m0.iter().filter(|m| m.layer == 0).count(), 4);
        assert_eq!(e0[0].len(), 4);
    }
}
