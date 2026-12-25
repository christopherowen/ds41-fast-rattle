//! Routed experts with unified TP1-TP4 residency and GPU-resident hit fast path.
//!
//! - `PagedResident`: unified TP1/TP2/TP3/TP4 path supporting device-side resident indirection
//!   (ZERO host `stream.finish()` on all-hit layers or GPU-doorbell cold paths, 100% CUDA-graph
//!   capturable when `graph_eligibility().graph_capturable`), `COLD_BESIDE` split dispatch,
//!   `WS_LOAN` reclaim guards before prefill workspace use, and batched rows beyond `m <= 3`.
//! - `PagedShort`: legacy synchronous short-prompt helper preserved for compatibility.

use super::offload::{
    OffloadState, PagingGraphEligibility, PagingTelemetry, PromotionPlan, ResidencyMode, debug_small_cap_enabled,
};
use super::{CHOSEN, Experts, Form, HIDDEN, Halves, INNER, LEAST, On, PARTED, Parts, Rows, SCALED};
use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::experts::ExpertPool;
use crate::memory::{Buffer, MatrixSlots, Pinned};
use crate::model::{EXPERTS, LAYERS};
use crate::weights::{PagedExperts, Weights};
use mover_disk::rules::outside;
use mover_paging::budget::{
    CapProfile, MAX_TOTAL_SLOTS, approve_moe_budget, cap_profile_weights_ppm,
    compute_layer_caps_for_total_slots, mib_ceil,
};
use mover_paging::{ABS_MIN_FREE_RAM_MIB, WorldSize};
use std::path::Path;
use std::time::Instant;

/// Runtime headroom (MiB) reserved AFTER weights + staging for `Slots` (KV), `Rows`, `Attention`,
/// `Head`, `Engram`, and lazy cold-miss `ExpertPool` entries on unified-memory GB10.
const RUNTIME_RESERVE_MIB: u64 = 3072;

/// Parses Linux `/proc/meminfo` `MemAvailable:` in MiB (integer floor division by 1024).
pub(crate) fn parse_mem_available_mib(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Reads live `MemAvailable` (MiB) from `/proc/meminfo` on Linux.
fn read_mem_available_mib() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_mib(&raw)
}

/// Deterministic AnTT-backed per-layer residency capacity solver (`mover_paging::budget`).
///
/// Precedence:
/// 1. `DS41_TP2_RESIDENT_CAP=<N>` (numeric): uniform `[N; 40]` override.
/// 2. `DS41_TP2_AVG_CAP=<N>`: deterministic non-uniform profile (`routed` default) with `total = 40 * N`.
/// 3. Default / `DS41_TP2_RESIDENT_CAP=auto`: live `/proc/meminfo` `MemAvailable` via fail-closed
///    `approve_moe_budget` (respecting `ABS_MIN_FREE_RAM_MIB = 3072 MiB` + staging + runtime headroom)
///    and `compute_layer_caps_for_total_slots` with `CapProfile::Routed` (~260–268 avg/layer on 128 GiB GB10).
pub(crate) fn solve_caps_from_budget(
    world_size: u8,
    observed_avail_mib: Option<u64>,
    max_rows: usize,
    extra_reserve_mib: u64,
    cap_env: Option<&str>,
    avg_cap_env: Option<&str>,
    profile_env: Option<&str>,
    min_free_mib_env: Option<&str>,
) -> Result<([u32; LAYERS], CapProfile)> {
    let world = WorldSize::try_from(world_size)?;
    let mode = ResidencyMode::for_world_size(world_size)?;
    let profile = CapProfile::parse(profile_env, world)?;
    if !world.uses_nvme_offload() {
        return Ok(([EXPERTS as u32; LAYERS], profile));
    }

    let min_cap = if debug_small_cap_enabled() { 1 } else { world.min_layer_cap() };
    let weights_ppm = cap_profile_weights_ppm(profile);

    if let Some(raw) = cap_env.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        let cap: u32 = raw
            .parse()
            .map_err(|_| Error(format!("invalid DS41_TP2_RESIDENT_CAP={raw:?} (expected integer or 'auto')")))?;
        check!(
            (min_cap..=EXPERTS as u32).contains(&cap),
            "DS41_TP2_RESIDENT_CAP={cap} outside [{min_cap}..={EXPERTS}] for TP{world_size}"
        );
        return Ok(([cap; LAYERS], profile));
    }

    if let Some(raw) = avg_cap_env.map(str::trim).filter(|s| !s.is_empty()) {
        let avg: u32 = raw
            .parse()
            .map_err(|_| Error(format!("invalid DS41_TP2_AVG_CAP={raw:?}")))?;
        check!(
            (min_cap..=EXPERTS as u32).contains(&avg),
            "DS41_TP2_AVG_CAP={avg} outside [{min_cap}..={EXPERTS}] for TP{world_size}"
        );
        let caps = compute_layer_caps_for_total_slots(avg * LAYERS as u32, &weights_ppm, min_cap)?;
        return Ok((caps, profile));
    }

    let expert_slot_bytes = 3u64 * (HIDDEN * mode.inner_per_rank() / 2) as u64;
    let stage_slots = (max_rows.max(1) * CHOSEN).min(EXPERTS) as u64;
    let staging_mib = mib_ceil(stage_slots * expert_slot_bytes);
    let os_floor_mib = match min_free_mib_env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let v: u64 = raw
                .parse()
                .map_err(|_| Error(format!("invalid DS41_TP2_MIN_FREE_MIB={raw:?}")))?;
            v.max(ABS_MIN_FREE_RAM_MIB)
        }
        None => ABS_MIN_FREE_RAM_MIB,
    };
    let requested_floor_mib = os_floor_mib
        .saturating_add(staging_mib)
        .saturating_add(RUNTIME_RESERVE_MIB)
        .saturating_add(extra_reserve_mib);

    match observed_avail_mib {
        Some(avail_mib) => {
            let approval = approve_moe_budget(
                world,
                avail_mib,
                true,
                expert_slot_bytes,
                requested_floor_mib,
                0,
                MAX_TOTAL_SLOTS,
            );
            check!(
                approval.approved,
                "TP{world_size} auto budget rejected ({}): MemAvailable={avail_mib} MiB, \
                 required_floor={} MiB (os={os_floor_mib} + staging={staging_mib} + runtime={RUNTIME_RESERVE_MIB})",
                approval.reason,
                approval.effective_floor_mib
            );
            let caps =
                compute_layer_caps_for_total_slots(approval.approved_total_slots, &weights_ppm, min_cap)?;
            Ok((caps, profile))
        }
        None => {
            // Non-Linux fallback (e.g. macOS unit tests without /proc/meminfo).
            let fallback_avg = match world_size {
                1 => min_cap,
                2 => 208,
                _ => EXPERTS as u32,
            };
            let caps = compute_layer_caps_for_total_slots(fallback_avg * LAYERS as u32, &weights_ppm, min_cap)?;
            Ok((caps, profile))
        }
    }
}

/// Keep the scale tables and the pool from the same open rank pack together.
pub struct PagedShort {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

/// Per-pass paging telemetry accumulated across layers `0..LAYERS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassPagingStats {
    pub rows: u32,
    pub hit_layers: u32,
    pub promoted_layers: u32,
    pub staging_fallback_layers: u32,
    pub hot_experts: u32,
    pub cold_experts: u32,
    pub nvme_us: u64,
    pub gpu_put_us: u64,
}

/// Number of cold experts staged per plane in pinned host memory for zero-stall stream-ordered
/// `replace_slots_async` (covers 100% of single-token decode misses `k <= 6` with ~50 MiB total).
const PINNED_COLD_SLOTS: usize = CHOSEN;

pub(super) struct Paged {
    inner: usize,
    max_rows: usize,
    pool: ExpertPool,
    /// Per-layer persistent GPU-resident `MatrixSlots` (`resident_layers[layer]`), populated at load
    /// and updated in-place via LRU slot promotion so hot experts stay resident with ZERO staging copies.
    resident_layers: Vec<[MatrixSlots; 3]>,
    /// Separate transient staging `MatrixSlots` for wide-prefill fallback (`active.len() > cap`).
    matrices: [MatrixSlots; 3],
    /// Stream-ordered pinned host staging buffers for zero-`device.settle()` async slot replacement.
    cold_stage: Option<[Pinned<u8>; 3]>,
    addr_stage: Option<[Pinned<[u64; 2]>; 3]>,
    offload: Option<OffloadState>,
    pass_stats: PassPagingStats,
    pass_index: u64,
}

/// Unified TP1-TP4 resident/offloaded routed experts with GPU-resident hit fast path.
///
/// Eliminates the per-layer host `stream.finish()` barrier and `!recording()` CUDA-graph
/// blocker whenever all routed experts hit in GPU-resident slots (or use the GPU doorbell
/// cold-beside path), and enforces strict `WS_LOAN` reclamation before prefill workspace use.
pub struct PagedResident {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

impl PagedResident {
    /// Default per-layer GPU-resident expert capacities backed by `mover_paging::budget`
    /// (`routed` profile + live `/proc/meminfo` `MemAvailable` auto-budgeting, or explicit
    /// `DS41_TP2_RESIDENT_CAP=<N>` / `DS41_TP2_AVG_CAP=<N>` overrides; all 384 on TP3/TP4).
    pub fn default_caps(world_size: u8) -> Result<[u32; LAYERS]> {
        let cap_env = std::env::var("DS41_TP2_RESIDENT_CAP").ok();
        let avg_env = std::env::var("DS41_TP2_AVG_CAP").ok();
        let prof_env = std::env::var("DS41_TP2_CAP_PROFILE").ok();
        let floor_env = std::env::var("DS41_TP2_MIN_FREE_MIB").ok();
        let pre_weights_reserve_mib = match world_size {
            1 => 36_864,
            2 => 22_528,
            _ => 0,
        };
        let (caps, _) = solve_caps_from_budget(
            world_size,
            read_mem_available_mib(),
            EXPERTS,
            pre_weights_reserve_mib,
            cap_env.as_deref(),
            avg_env.as_deref(),
            prof_env.as_deref(),
            floor_env.as_deref(),
        )?;
        Ok(caps)
    }

    /// Loads `Weights` FIRST so `rank{r}.ds41` + decoded scales are already reflected in Linux
    /// `/proc/meminfo` `MemAvailable`, then solves the AnTT-proved `mover_paging::budget` per-layer
    /// `routed` capacity profile (~260–268 avg/layer on 128 GiB GB10) before allocating GPU slabs.
    pub fn load_auto(
        on: On<'_>,
        path: &Path,
        rank: usize,
        world_size: u8,
        max_rows: usize,
        gpu_doorbell: bool,
        cold_beside: bool,
    ) -> Result<Self> {
        let mode = ResidencyMode::for_world_size(world_size)?;
        check!(max_rows >= 1, "max_rows must be >= 1");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged_for_world(device, on.kernels, path, rank, world_size as usize)?;
        let cap_env = std::env::var("DS41_TP2_RESIDENT_CAP").ok();
        let avg_env = std::env::var("DS41_TP2_AVG_CAP").ok();
        let prof_env = std::env::var("DS41_TP2_CAP_PROFILE").ok();
        let floor_env = std::env::var("DS41_TP2_MIN_FREE_MIB").ok();
        let avail_post_weights = read_mem_available_mib();
        let (base_caps, profile) = solve_caps_from_budget(
            world_size,
            avail_post_weights,
            max_rows,
            0,
            cap_env.as_deref(),
            avg_env.as_deref(),
            prof_env.as_deref(),
            floor_env.as_deref(),
        )?;
        let total: u32 = base_caps.iter().sum();
        let min_c = base_caps.iter().copied().min().unwrap_or(0);
        let max_c = base_caps.iter().copied().max().unwrap_or(0);
        eprintln!(
            "[tp{world_size}_paging r{rank}] profile={} total_slots={total} avg={:.1} range={min_c}..={max_c} \
             post_weights_mem_avail_mib={:?}",
            profile.as_str(),
            f64::from(total) / LAYERS as f64,
            avail_post_weights
        );
        let offload = OffloadState::new(mode, base_caps, gpu_doorbell, cold_beside)?;
        let pool = ExpertPool::new(file, EXPERTS)?;
        let experts = Experts::new_paged_resident(device, pool, max_rows, mode.inner_per_rank(), offload)?;
        device.settle()?;
        Ok(Self { weights, experts })
    }

    pub fn load(
        on: On<'_>,
        path: &Path,
        rank: usize,
        world_size: u8,
        base_caps: [u32; LAYERS],
        max_rows: usize,
        gpu_doorbell: bool,
        cold_beside: bool,
    ) -> Result<Self> {
        let mode = ResidencyMode::for_world_size(world_size)?;
        let offload = OffloadState::new(mode, base_caps, gpu_doorbell, cold_beside)?;
        check!(max_rows >= 1, "max_rows must be >= 1");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged_for_world(device, on.kernels, path, rank, world_size as usize)?;
        // Keep the host cold-miss ExpertPool bounded to EXPERTS (384) and do NOT populate it during boot.
        let pool = ExpertPool::new(file, EXPERTS)?;
        let experts = Experts::new_paged_resident(device, pool, max_rows, mode.inner_per_rank(), offload)?;
        device.settle()?;
        Ok(Self { weights, experts })
    }

    pub fn weights(&self) -> &Weights<PagedExperts> {
        &self.weights
    }

    pub fn base_caps(&self) -> [u32; LAYERS] {
        self.experts.few.offload.as_ref().map_or([0; LAYERS], |o| *o.base_caps())
    }

    /// Clamps logical resident caps to cross-rank agreed `min(rank0, rank1, ...)` in `Order::Warm`
    /// and clears any clamped experts from `resident_layers` device pointer tables so subsequent
    /// in-place promotions maintain exact 1:1 bijection.
    pub fn agree_lockstep_caps(&mut self, device: &Device, agreed: &[u32; LAYERS]) -> Result<()> {
        if let Some(offload) = &mut self.experts.few.offload {
            let evicted = offload.lockstep_clamp_caps(agreed)?;
            let mut cleared_any = false;
            for (layer, eids) in evicted.iter().enumerate() {
                if !eids.is_empty() && layer < self.experts.few.resident_layers.len() {
                    for slots in &mut self.experts.few.resident_layers[layer] {
                        slots.clear_experts(device, eids)?;
                    }
                    cleared_any = true;
                }
            }
            if cleared_any {
                device.settle()?;
            }
        }
        Ok(())
    }

    pub fn world_size(&self) -> usize {
        self.experts.few.offload.as_ref().map_or(1, |o| o.mode().world_size() as usize)
    }

    /// True iff every layer has all 384 experts resident in GPU memory.
    pub fn all_resident(&self) -> bool {
        self.experts
            .few
            .offload
            .as_ref()
            .is_some_and(|o| o.base_caps().iter().all(|&c| c as usize >= EXPERTS))
    }

    pub fn graph_eligibility(&self, all_resident_hit: bool) -> PagingGraphEligibility {
        match &self.experts.few.offload {
            Some(offload) => offload.graph_eligibility(all_resident_hit),
            None => PagingGraphEligibility::new(false, false, false, 0),
        }
    }

    /// Strictly reclaims `WS_LOAN` slots before any prefill pass that writes beyond `WS_LOAN_HEAD_ROWS`
    /// and resets per-pass paging telemetry counters.
    pub fn before_pass(&mut self, rows: u32, split: bool, sliced: bool) -> Result<()> {
        if let Some(offload) = &mut self.experts.few.offload {
            offload.reclaim_ws_loan_for_pass(rows, split, sliced)?;
        }
        self.experts.few.pass_stats = PassPagingStats { rows, ..PassPagingStats::default() };
        self.experts.few.pass_index += 1;
        Ok(())
    }

    pub fn last_pass_stats(&self) -> PassPagingStats {
        self.experts.few.pass_stats
    }

    /// Runs one MoE layer on the GPU-resident hit fast path (ZERO host `stream.finish()`,
    /// CUDA-graph capturable when `all_resident_hit || gpu_doorbell_cold`), falling back to
    /// host staging only on genuine non-doorbell misses.
    pub fn run_layer(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
    ) -> Result<PagingTelemetry> {
        let elig = self.graph_eligibility(all_resident_hit);
        if on.stream.device().recording() {
            check!(
                elig.graph_capturable,
                "cannot record CUDA graph on non-resident host-sync paging fallback"
            );
        }
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        let weights = &layer.forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        self.experts.begin_short(on, weights, half, images, rows)?;
        let tel = self.experts.paged_with_fast_path(
            on,
            &weights.experts,
            half.layer,
            half.kept(),
            rows,
            all_resident_hit,
        )?;
        let mix = (half.form == Form::Many && half.is_parted()).then_some(&layer.forward_mix);
        rows.sum_and_share(on, mix, half.kept(), None)?;
        if half.layer + 1 == LAYERS && self.weights.rank == 0 && paging_stats_enabled() {
            let s = self.experts.few.pass_stats;
            let idx = self.experts.few.pass_index;
            let ws = self.world_size();
            eprintln!(
                "[tp{ws}_paging] pass#{idx} rows={} hit_layers={}/{LAYERS} promoted_layers={} \
                 fallback_layers={} hot_experts={} cold_experts={} nvme_ms={:.2} put_ms={:.2}",
                s.rows,
                s.hit_layers,
                s.promoted_layers,
                s.staging_fallback_layers,
                s.hot_experts,
                s.cold_experts,
                s.nvme_us as f64 / 1000.0,
                s.gpu_put_us as f64 / 1000.0,
            );
        }
        Ok(tel)
    }
}

fn paging_stats_enabled() -> bool {
    !matches!(
        std::env::var("DS41_TP2_PAGING_STATS").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

impl PagedShort {
    /// The host can retain more than a batch. Only one batch at a time goes to the device.
    pub fn load(on: On<'_>, path: &Path, rank: usize, capacity: usize) -> Result<Self> {
        check!(((LEAST - 1) * CHOSEN..=LAYERS * EXPERTS).contains(&capacity), "bad host capacity {capacity}");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged(device, on.kernels, path, rank)?;
        let pool = ExpertPool::new(file, capacity)?;
        let experts = Experts::new_paged(device, pool, LEAST - 1)?;
        device.settle()?;
        Ok(Self { weights, experts })
    }

    pub fn weights(&self) -> &Weights<PagedExperts> {
        &self.weights
    }

    pub fn world_size(&self) -> usize {
        self.experts.few.offload.as_ref().map_or(1, |o| o.mode().world_size() as usize)
    }

    /// True iff every layer has all 384 experts resident in GPU memory.
    pub fn all_resident(&self) -> bool {
        self.experts
            .few
            .offload
            .as_ref()
            .is_some_and(|o| o.base_caps().iter().all(|&c| c as usize >= EXPERTS))
    }

    /// Like `Experts::run` for one to three prompt rows, including the shared product and the rank sum.
    pub fn run(&mut self, on: On<'_>, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows) -> Result<()> {
        check!(!on.stream.device().recording(), "cannot page experts in a graph");
        check!(
            half.form == Form::Many && half.from <= half.first && half.first < half.end && half.kept() < LEAST,
            "paged experts need one to three prompt rows"
        );
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        let weights = &layer.forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        self.experts.begin_short(on, weights, half, images, rows)?;
        self.experts.paged(on, &weights.experts, half.layer, half.kept(), rows)?;
        rows.sum_and_share(on, half.is_parted().then_some(&layer.forward_mix), half.kept(), None)
    }
}

fn check_list(ids: &[u32], active: &[u32]) -> Result<()> {
    check!(
        !ids.is_empty() && ids.chunks(CHOSEN).all(|row| { row.len() == CHOSEN && row.windows(2).all(|w| w[0] < w[1]) }),
        "invalid expert choices"
    );
    check!(
        !active.is_empty()
            && active.len() <= ids.len()
            && active.windows(2).all(|w| w[0] < w[1])
            && active.iter().all(|&id| (id as usize) < EXPERTS)
            && outside(ids, active).is_empty()
            && outside(active, ids).is_empty(),
        "invalid active expert list"
    );
    Ok(())
}

impl Experts<Paged> {
    pub(super) fn new_paged(device: &Device, pool: ExpertPool, most: usize) -> Result<Self> {
        check!((1..LEAST).contains(&most), "invalid paged row capacity {most}");
        // down_tiles_16 is specialized to 576. Wider shards use down_steps_16.
        check!(INNER == 576, "paged short prompts need 576 inner columns");
        let slots = |name| MatrixSlots::new(device, name, most * CHOSEN, HIDDEN * INNER / 2, EXPERTS);
        Self::allocate(device, most, || {
            Ok(Paged {
                inner: INNER,
                max_rows: most,
                pool,
                resident_layers: Vec::new(),
                matrices: [slots("paged.w1")?, slots("paged.w3")?, slots("paged.w2")?],
                cold_stage: None,
                addr_stage: None,
                offload: None,
                pass_stats: PassPagingStats::default(),
                pass_index: 0,
            })
        })
    }

    /// Allocates per-layer resident GPU `MatrixSlots` (`resident_layers[0..LAYERS]`) sized to
    /// `offload.base_caps()[l]`, materializes every initial resident expert shard onto the GPU,
    /// and allocates a separate cold-miss staging table `matrices` so cold staging NEVER clobbers
    /// persistent resident slabs.
    pub(super) fn new_paged_resident(
        device: &Device,
        mut pool: ExpertPool,
        most: usize,
        inner: usize,
        mut offload: OffloadState,
    ) -> Result<Self> {
        check!(matches!(inner, 576 | 768 | 1152 | 2304), "unsupported TP inner width {inner}");
        let bytes = HIDDEN * inner / 2;
        let base_caps = *offload.base_caps();
        let mut resident_layers = Vec::with_capacity(LAYERS);
        for (layer, &cap) in base_caps.iter().enumerate() {
            let cap_usize = cap as usize;
            let mut layer_slots = [
                MatrixSlots::new(device, &format!("resident.l{layer}.w1"), cap_usize, bytes, EXPERTS)?,
                MatrixSlots::new(device, &format!("resident.l{layer}.w3"), cap_usize, bytes, EXPERTS)?,
                MatrixSlots::new(device, &format!("resident.l{layer}.w2"), cap_usize, bytes, EXPERTS)?,
            ];
            let initial_ids: Vec<u32> = (0..cap).collect();
            // Stream initial resident shards directly into GPU MatrixSlots in 32-expert chunks (<270 MiB peak,
            // 8 parallel O_DIRECT workers) via `begin_put` / `put_chunk` / `finish_put` so ALL `0..cap` experts
            // keep their aligned GPU slice pointers across chunks and saturate NVMe bandwidth during boot!
            let mut batches = [
                layer_slots[0].begin_put(),
                layer_slots[1].begin_put(),
                layer_slots[2].begin_put(),
            ];
            for (chunk_idx, chunk) in initial_ids.chunks(32).enumerate() {
                let slot_base = chunk_idx * 32;
                let batch = pool.read_uncached_many(layer, chunk)?;
                for (plane, (slots, put_batch)) in layer_slots.iter_mut().zip(batches.iter_mut()).enumerate() {
                    slots.put_chunk(
                        put_batch,
                        device,
                        chunk.iter().copied().enumerate().map(|(k, eid)| (slot_base + k, eid, batch[k][plane].as_slice())),
                    )?;
                }
            }
            for (slots, put_batch) in layer_slots.iter_mut().zip(batches) {
                slots.finish_put(put_batch, device)?;
            }
            for (slot_idx, &eid) in initial_ids.iter().enumerate() {
                offload.record_gpu_loaded(layer, eid, slot_idx as u16)?;
            }
            offload.mark_layer_materialized(layer)?;
            resident_layers.push(layer_slots);
        }
        device.settle()?;

        let stage_slots = (most * CHOSEN).min(EXPERTS);
        let staging = [
            MatrixSlots::new(device, "staging.w1", stage_slots, bytes, EXPERTS)?,
            MatrixSlots::new(device, "staging.w3", stage_slots, bytes, EXPERTS)?,
            MatrixSlots::new(device, "staging.w2", stage_slots, bytes, EXPERTS)?,
        ];
        let cold_stage = [
            device.pinned("h_cold_stage.w1", PINNED_COLD_SLOTS * bytes)?,
            device.pinned("h_cold_stage.w3", PINNED_COLD_SLOTS * bytes)?,
            device.pinned("h_cold_stage.w2", PINNED_COLD_SLOTS * bytes)?,
        ];
        let addr_stage = [
            device.pinned("h_addr_stage.w1", EXPERTS)?,
            device.pinned("h_addr_stage.w3", EXPERTS)?,
            device.pinned("h_addr_stage.w2", EXPERTS)?,
        ];
        Self::allocate_with_inner(device, most, inner, || {
            Ok(Paged {
                inner,
                max_rows: most,
                pool,
                resident_layers,
                matrices: staging,
                cold_stage: Some(cold_stage),
                addr_stage: Some(addr_stage),
                offload: Some(offload),
                pass_stats: PassPagingStats::default(),
                pass_index: 0,
            })
        })
    }

    /// Unified fast-path execution:
    /// - When `all_resident_hit` is true OR `is_all_resident_mode` (TP3/TP4): verifies fail-closed
    ///   that `resident_layers[layer]` is materialized on GPU, then binds `resident_layers[layer]`
    ///   directly with **ZERO host `stream.finish()`**, preserving weight identity and CUDA graph capture.
    /// - On host-managed cold misses: stages active experts into the separate transient `matrices`
    ///   staging buffer without clobbering `resident_layers[layer]`.
    pub(super) fn paged_with_fast_path(
        &mut self,
        on: On<'_>,
        experts: &PagedExperts,
        layer: usize,
        count: usize,
        rows: &mut Rows,
        all_resident_hit: bool,
    ) -> Result<PagingTelemetry> {
        let On { kernels, stream, .. } = on;
        let device = stream.device();
        check!((1..=self.few.max_rows).contains(&count), "invalid paged row count {count}");
        check!(layer < LAYERS, "invalid layer {layer}");
        let pairs = count * CHOSEN;
        let p = &mut self.pairs;

        // Only genuinely materialized all-resident hits (or all-resident TP3/TP4) skip host readback.
        // GPU-doorbell cold-miss split kernels require SM121a CUDA 13.5 cubins (toolchain-gated).
        let is_all_resident_mode = self.few.offload.as_ref().is_some_and(|o| !o.mode().uses_nvme_offload());
        let gpu_hit_fast_path = all_resident_hit || is_all_resident_mode;

        let (use_resident_layer, telemetry) = if gpu_hit_fast_path {
            let materialized = self.few.offload.as_ref().is_some_and(|o| o.is_layer_materialized(layer))
                && layer < self.few.resident_layers.len();
            check!(
                materialized,
                "fail-closed: layer {layer} resident GPU slabs are not materialized for all-hit fast path"
            );
            // ZERO host stream.finish(): per-layer resident table holds every routed expert.
            (true, PagingTelemetry::from_counts(pairs as u32, 0))
        } else {
            if device.recording() {
                return Err(Error::new(
                    "GPU-doorbell cold-miss split kernel during graph capture requires SM121a CUDA 13.5 cubin (toolchain-gated)",
                ));
            }
            stream.finish()?;
            let n = device.get_now(&p.actives, ..1)?[0] as usize;
            check!((1..=pairs).contains(&n), "invalid number of active experts {n}");
            let active = device.get_now(&p.active, ..n)?;
            check_list(&device.get_now(&p.ids, ..pairs)?, &active)?;
            let plan = match &mut self.few.offload {
                Some(offload) => offload.plan_in_place_promotions(layer, &active)?,
                None => PromotionPlan::StagingFallback(PagingTelemetry::from_counts(0, active.len() as u32)),
            };
            match plan {
                PromotionPlan::AllResidentHit(tel) => {
                    // All routed experts hit in layer's persistent resident table: ZERO copies, ZERO settle!
                    self.few.pass_stats.hit_layers += 1;
                    self.few.pass_stats.hot_experts += tel.layer_hits;
                    (true, tel)
                }
                PromotionPlan::PromoteInPlace { replacements, telemetry: tel } => {
                    // Read ONLY the `k` cold experts in parallel from NVMe (`O_DIRECT` + SHA-256),
                    // replace ONLY those `k` unpinned LRU victim slots in `resident_layers[layer]`,
                    // and leave all other `cap - k` resident experts untouched on GPU!
                    let cold_ids: Vec<u32> = replacements.iter().map(|r| r.new_eid).collect();
                    let t_nvme = Instant::now();
                    let cold_weights = self.few.pool.read_uncached_many(layer, &cold_ids)?;
                    let nvme_us = t_nvme.elapsed().as_micros() as u64;

                    let t_put = Instant::now();
                    let layer_slots = &mut self.few.resident_layers[layer];
                    if replacements.len() <= PINNED_COLD_SLOTS
                        && let (Some(cold_stage), Some(addr_stage)) =
                            (&mut self.few.cold_stage, &mut self.few.addr_stage)
                    {
                        // Stream-ordered async H2D upload directly on `stream` with ZERO `device.settle()`
                        // so `side.aux` (shared experts) overlaps 100% with the cold-expert copy!
                        for plane in 0..3 {
                            let repl_slices: Vec<(usize, Option<u32>, u32, &[u8])> = replacements
                                .iter()
                                .enumerate()
                                .map(|(k, r)| (r.slot, r.old_eid, r.new_eid, cold_weights[k][plane].as_slice()))
                                .collect();
                            layer_slots[plane].replace_slots_async(
                                stream,
                                &mut cold_stage[plane],
                                &mut addr_stage[plane],
                                &repl_slices,
                            )?;
                        }
                    } else {
                        for (plane, slots) in layer_slots.iter_mut().enumerate() {
                            let repl_slices: Vec<(usize, Option<u32>, u32, &[u8])> = replacements
                                .iter()
                                .enumerate()
                                .map(|(k, r)| (r.slot, r.old_eid, r.new_eid, cold_weights[k][plane].as_slice()))
                                .collect();
                            slots.replace_slots(device, &repl_slices)?;
                        }
                        device.settle()?;
                    }
                    let put_us = t_put.elapsed().as_micros() as u64;

                    if let Some(offload) = &mut self.few.offload {
                        offload.commit_in_place_promotions(layer, &replacements)?;
                    }
                    self.few.pass_stats.promoted_layers += 1;
                    self.few.pass_stats.hot_experts += tel.layer_hits;
                    self.few.pass_stats.cold_experts += tel.layer_misses;
                    self.few.pass_stats.nvme_us += nvme_us;
                    self.few.pass_stats.gpu_put_us += put_us;
                    (true, tel)
                }
                PromotionPlan::StagingFallback(tel) => {
                    // Wide prefill (`active.len() > cap`): stage active experts into transient `matrices`
                    // without disturbing `resident_layers[layer]`.
                    let t_nvme = Instant::now();
                    let batch = self.few.pool.read_uncached_many(layer, &active)?;
                    let nvme_us = t_nvme.elapsed().as_micros() as u64;
                    let t_put = Instant::now();
                    for (i, slots) in self.few.matrices.iter_mut().enumerate() {
                        slots.put(device, active.iter().copied().zip(batch.iter().map(|w| w[i].as_slice())))?;
                    }
                    device.settle()?;
                    let put_us = t_put.elapsed().as_micros() as u64;
                    self.few.pass_stats.staging_fallback_layers += 1;
                    self.few.pass_stats.hot_experts += tel.layer_hits;
                    self.few.pass_stats.cold_experts += tel.layer_misses;
                    self.few.pass_stats.nvme_us += nvme_us;
                    self.few.pass_stats.gpu_put_us += put_us;
                    (false, tel)
                }
            }
        };

        let inner = self.few.inner;
        let [w1, w3, w2] = if use_resident_layer {
            &self.few.resident_layers[layer]
        } else {
            &self.few.matrices
        };
        if count >= PARTED {
            stream.fill(&mut p.next, ..2, 0)?;
        }
        let program = &kernels.moe.up_tiles_16;
        let blocks = (pairs * (inner / 32)).min(192);
        program.up_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_up_tiles_16(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&p.rows, ..pairs)?,
            &*stream.read(&p.weights, ..pairs)?.of()?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*w1.read(stream)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*w3.read(stream)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut p.codes, ..pairs * inner)?,
            &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
            inner as u32,
            &*stream.read(&p.actives, ..)?,
            &*stream.write(&mut p.next, ..1)?.shared()?,
        )?;

        let parts = Parts::of(rows, count);
        let down_blocks = (pairs * (HIDDEN / 128)).min(192);
        if inner == 576 {
            let program = &kernels.moe.down_tiles_16;
            program.down_tiles_16(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else if inner == 1152 && count <= 16 {
            // Specialized TP2 fused persistent work-stealing W2: keeps all 1152 FP8 activations
            // resident in 28.3 KiB SMEM across all 4 output parts (128 cols) with vectorized u128 stores,
            // ZERO host readback, and 100% CUDA-graph compatibility.
            let program = &kernels.moe.down_tiles_16_1152;
            program.down_tiles_16_1152(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16_1152(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else if count <= 16 {
            // TP1 (2304) & TP3 (768) persistent work-stealing 16-block chunked W2 (17.7 KiB SMEM, 4 CTAs/SM).
            let program = &kernels.moe.down_tiles_16_chunked;
            program.down_tiles_16_chunked(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16_chunked(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                inner as u32,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else {
            // Batched TP1/TP2/TP3 (`count > 16`): 32-row persistent work-stealing chunked W2 (26.1 KiB SMEM, 3 CTAs/SM).
            let program = &kernels.moe.down_tiles_32_chunked;
            program.down_tiles_32_chunked(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_32_chunked(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                inner as u32,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        }

        stream.wait_for(&self.shared_made)?;
        let program = &kernels.moe.shared;
        program.add_experts(
            stream,
            &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
            &*stream.read(&rows.shared, parts.pairs)?.of()?,
            &*stream.read(&self.places, ..pairs)?,
            &*stream.read(&rows.shared, parts.shared)?.of()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            count as u32,
            pairs as u32,
        )?;
        Ok(telemetry)
    }

    /// The list kernel has cleared next[0..2]. Use the original expert numbers in all nine tables,
    /// and the original positions of the pairs for the ordered sum.
    pub(super) fn paged(
        &mut self, on: On<'_>, experts: &PagedExperts, layer: usize, count: usize, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let device = stream.device();
        check!((1..LEAST).contains(&count), "invalid paged row count {count}");
        let pairs = count * CHOSEN;
        let p = &mut self.pairs;
        stream.finish()?;
        let n = device.get_now(&p.actives, ..1)?[0] as usize;
        check!((1..=pairs).contains(&n), "invalid number of active experts {n}");
        let active = device.get_now(&p.active, ..n)?;
        check_list(&device.get_now(&p.ids, ..pairs)?, &active)?;
        let batch = self.few.pool.load(layer, &active)?;
        for (i, slots) in self.few.matrices.iter_mut().enumerate() {
            slots.put(device, active.iter().copied().zip(batch.iter().map(|w| w[i].as_slice())))?;
        }
        device.settle()?;

        let [w1, w3, w2] = &self.few.matrices;
        let program = &kernels.moe.up_tiles_16;
        let blocks = (pairs * (INNER / 32)).min(192);
        program.up_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_up_tiles_16(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&p.rows, ..pairs)?,
            &*stream.read(&p.weights, ..pairs)?.of()?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*w1.read(stream)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*w3.read(stream)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut p.codes, ..pairs * INNER)?,
            &mut *stream.write(&mut p.scales, ..pairs * INNER / SCALED)?,
            INNER as u32,
            &*stream.read(&p.actives, ..)?,
            &*stream.write(&mut p.next, ..1)?.shared()?,
        )?;

        let parts = Parts::of(rows, count);
        let program = &kernels.moe.down_tiles_16;
        let blocks = (pairs * (HIDDEN / 128)).min(192);
        program.down_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
            &*stream.read(&p.codes, ..pairs * INNER)?.of()?,
            &*stream.read(&p.scales, ..pairs * INNER / SCALED)?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*stream.read(&p.actives, ..)?,
            &*w2.read(stream)?,
            &*stream.places(&experts.w2.scales)?,
            &*stream.places(&experts.w2.rows)?,
            &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
            HIDDEN as u32,
            &*stream.write(&mut p.next, 1..2)?.shared()?,
        )?;

        stream.wait_for(&self.shared_made)?;
        let program = &kernels.moe.shared;
        program.add_experts(
            stream,
            &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
            &*stream.read(&rows.shared, parts.pairs)?.of()?,
            &*stream.read(&self.places, ..pairs)?,
            &*stream.read(&rows.shared, parts.shared)?.of()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            count as u32,
            pairs as u32,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_union_of_the_rows_can_be_loaded() {
        let ids = [0, 1, 2, 4, 5, 383, 0, 1, 2, 3, 4, 5];
        assert!(check_list(&ids, &[0, 1, 2, 3, 4, 5, 383]).is_ok());
        for active in [
            &[][..],
            &[0, 1, 2, 4, 5, 383],
            &[0, 1, 2, 3, 4, 5, 6, 383],
            &[0, 1, 2, 3, 4, 5, 5, 383],
            &[0, 1, 2, 4, 3, 5, 383],
            &[0, 1, 2, 3, 4, 5, 382],
        ] {
            assert!(check_list(&ids, active).is_err());
        }
        for row in [[0, 1, 2, 3, 4, 384], [0, 1, 2, 2, 3, 4], [0, 2, 1, 3, 4, 5]] {
            assert!(check_list(&row, &row).is_err());
        }
    }

    #[test]
    fn meminfo_parser_and_auto_routed_budget_target_gb10_parity() {
        let sample = "MemTotal:       128000000 kB\nMemFree:         90000000 kB\nMemAvailable:   102912000 kB\n";
        assert_eq!(parse_mem_available_mib(sample), Some(100_500));

        // 100,500 MiB available post-weights on 128 GiB GB10 -> ~268 avg/layer (~10,720 experts) with routed profile.
        let (caps, profile) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, None, None, None, None).unwrap();
        assert_eq!(profile, CapProfile::Routed);
        let total: u32 = caps.iter().sum();
        assert!((10_400..=11_000).contains(&total), "expected ~260..275 avg/layer, got total={total}");
        assert!(caps.iter().all(|&c| (192..=384).contains(&c)));
        assert!(caps[0] >= 360, "L0 hot layer should get high routed allocation, got {}", caps[0]);
        assert!(caps[0] > caps[9], "routed profile weights L0 above L9");

        // Explicit DS41_TP2_AVG_CAP=267 -> exact 10,680 slots with deterministic routed profile.
        let (avg_caps, _) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, Some("auto"), Some("267"), Some("routed"), None).unwrap();
        assert_eq!(avg_caps.iter().sum::<u32>(), 267 * LAYERS as u32);
        assert!(avg_caps.iter().all(|&c| (192..=384).contains(&c)));

        // Explicit numeric DS41_TP2_RESIDENT_CAP=192 -> uniform [192; 40].
        let (fixed_caps, _) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, Some("192"), None, None, None).unwrap();
        assert_eq!(fixed_caps, [192; LAYERS]);

        // Fail-closed OOM rejection when MemAvailable cannot satisfy 40*192 + floor.
        assert!(solve_caps_from_budget(2, Some(20_000), 4096, 0, None, None, None, None).is_err());

        // TP3/TP4 always all-resident (384/layer).
        let (tp4_caps, _) = solve_caps_from_budget(4, Some(50_000), 4096, 0, None, None, None, None).unwrap();
        assert_eq!(tp4_caps, [EXPERTS as u32; LAYERS]);
    }
}
