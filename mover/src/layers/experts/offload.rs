//! Unified TP1-TP4 GPU-resident hit fast path, `COLD_BESIDE` split dispatch metadata,
//! `WS_LOAN` workspace guard, and `PagingGraphEligibility` / `PagingTelemetry` contracts
//! for `mover/src/layers/experts/paged.rs`.
//!
//! Mirrors `mover-paging` (pure-Rust verified core) with exact interface parity so the
//! final integration merge wires `mover-paging` directly with zero breaking changes.

use crate::check;
use crate::error::{Error, Result};
use crate::model::{EXPERTS, LAYERS};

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

/// Device-side resident indirection state & `WS_LOAN` guard for `PagedResident`.
///
/// Weight-identity invariant: a `(layer, expert)` is marked present in `hot_slots` ONLY AFTER
/// its canonical shard has actually been materialized into GPU `resident_layers[layer]` via
/// [`OffloadState::record_gpu_loaded`].
pub struct OffloadState {
    mode: ResidencyMode,
    gpu_doorbell: bool,
    cold_beside: bool,
    loan_active: bool,
    ws_head_rows: u32,
    min_layer_cap: u32,
    /// Persistent resident slot map `[layer][expert] -> Option<u16>` (ONLY populated after GPU upload).
    hot_slots: Vec<[Option<u16>; EXPERTS]>,
    /// True iff `resident_layers[layer]` has had its resident shards materialized on GPU.
    layer_materialized: [bool; LAYERS],
    /// Per-layer base capacities `[0..40]`.
    base_caps: [u32; LAYERS],
    /// Per-layer active loaned capacities `[0..40]`.
    loaned_caps: [u32; LAYERS],
    /// In-flight pin counts `[layer][slot]` preventing eviction while a stream reads/promotes a slot.
    inflight_pins: Vec<[u32; EXPERTS]>,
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
        Ok(Self {
            mode,
            gpu_doorbell: gpu_doorbell && mode.uses_nvme_offload(),
            cold_beside: cold_beside && mode.uses_nvme_offload(),
            loan_active: false,
            ws_head_rows: WS_LOAN_HEAD_ROWS,
            min_layer_cap: min_cap,
            hot_slots: vec![[None; EXPERTS]; LAYERS],
            layer_materialized: [false; LAYERS],
            base_caps,
            loaned_caps: [0; LAYERS],
            inflight_pins: vec![[0; EXPERTS]; LAYERS],
        })
    }

    pub const fn mode(&self) -> ResidencyMode { self.mode }
    pub const fn gpu_doorbell(&self) -> bool { self.gpu_doorbell }
    pub const fn cold_beside(&self) -> bool { self.cold_beside }
    pub const fn is_loan_active(&self) -> bool { self.loan_active }
    pub const fn base_caps(&self) -> &[u32; LAYERS] { &self.base_caps }

    /// Clamps logical resident capacities down to a cross-rank agreed `[u32; LAYERS]` vector
    /// (`agreed[l] = min_r(caps_r[l])`) so all ranks execute in exact lockstep even if live
    /// `/proc/meminfo` `MemAvailable` differed slightly across nodes at boot.
    pub fn lockstep_clamp_caps(&mut self, agreed: &[u32; LAYERS]) -> Result<()> {
        check!(!self.loan_active, "cannot clamp base_caps while WS_LOAN is active");
        let floor = if debug_small_cap_enabled() { 1 } else { self.mode.min_layer_cap() };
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
                }
            }
            self.base_caps[l] = agreed[l];
        }
        self.min_layer_cap = self.base_caps.iter().copied().min().unwrap_or(0);
        Ok(())
    }

    /// Records that `(layer, eid)` was materialized into GPU resident slot `slot` of `resident_layers[layer]`.
    pub fn record_gpu_loaded(&mut self, layer: usize, eid: u32, slot: u16) -> Result<()> {
        check!(layer < LAYERS && (eid as usize) < EXPERTS, "out-of-range gpu load ({layer}, {eid})");
        let eff = self.base_caps[layer] + self.loaned_caps[layer];
        check!(u32::from(slot) < eff, "slot {slot} >= effective cap {eff} in layer {layer}");
        self.hot_slots[layer][eid as usize] = Some(slot);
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

    /// Reclaims ALL `WS_LOAN` slots strictly before any pass with `rows > ws_head_rows`
    /// (or split/sliced prefill). Fails closed if any loan slot is pinned in-flight.
    pub fn reclaim_ws_loan_for_pass(&mut self, rows: u32, split: bool, sliced: bool) -> Result<()> {
        if !self.loan_active {
            return Ok(());
        }
        if !split && !sliced && rows <= self.ws_head_rows {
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
                }
            }
            self.loaned_caps[l] = 0;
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
