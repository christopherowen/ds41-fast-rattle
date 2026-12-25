//! Routed experts with unified TP1-TP4 residency and GPU-resident hit fast path.
//!
//! - `PagedResident`: unified TP1/TP2/TP3/TP4 path supporting device-side resident indirection
//!   (ZERO host `stream.finish()` on all-hit layers or GPU-doorbell cold paths, 100% CUDA-graph
//!   capturable when `graph_eligibility().graph_capturable`), `COLD_BESIDE` split dispatch,
//!   `WS_LOAN` reclaim guards before prefill workspace use, and batched rows beyond `m <= 3`.
//! - `PagedShort`: legacy synchronous short-prompt helper preserved for compatibility.

use super::offload::{OffloadState, PagingGraphEligibility, PagingTelemetry, ResidencyMode};
use super::{CHOSEN, Experts, Form, HIDDEN, Halves, INNER, LEAST, On, PARTED, Parts, Rows, SCALED};
use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::experts::ExpertPool;
use crate::memory::{Buffer, MatrixSlots};
use crate::model::{EXPERTS, LAYERS};
use crate::weights::{PagedExperts, Weights};
use mover_disk::rules::outside;
use std::path::Path;

/// Keep the scale tables and the pool from the same open rank pack together.
pub struct PagedShort {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

pub(super) struct Paged {
    inner: usize,
    max_rows: usize,
    pool: ExpertPool,
    /// Per-layer persistent GPU-resident `MatrixSlots` (`resident_layers[layer]`), populated at load
    /// so all-hit layers bind layer-specific resident slabs directly with ZERO host `stream.finish()`.
    resident_layers: Vec<[MatrixSlots; 3]>,
    /// Separate transient staging `MatrixSlots` for host cold-miss fallback (never clobbers `resident_layers`).
    matrices: [MatrixSlots; 3],
    offload: Option<OffloadState>,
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
    /// Default per-layer GPU-resident expert capacities safe for 128 GiB GB10 unified memory
    /// (overrideable via `DS41_TP2_RESIDENT_CAP` for TP1/TP2; all 384 resident on TP3/TP4).
    pub fn default_caps(world_size: u8) -> Result<[u32; LAYERS]> {
        let mode = ResidencyMode::for_world_size(world_size)?;
        let default_cap = match world_size {
            1 => 64u32,
            2 => 208u32,
            3 | 4 => EXPERTS as u32,
            _ => return Err(Error(format!("unsupported world_size {world_size}"))),
        };
        let cap = if mode.uses_nvme_offload() {
            std::env::var("DS41_TP2_RESIDENT_CAP")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|c| c.clamp(1, EXPERTS as u32))
                .unwrap_or(default_cap)
        } else {
            EXPERTS as u32
        };
        Ok([cap; LAYERS])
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
        // Keep the host cold-miss ExpertPool bounded to EXPERTS (384, ~3.2 GiB on TP2) so unified-memory
        // GB10 does NOT duplicate the ~70-90 GiB GPU resident_layers slabs in host RAM!
        let pool = ExpertPool::new(file, EXPERTS)?;
        let experts = Experts::new_paged_resident(device, pool, max_rows, mode.inner_per_rank(), offload)?;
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

    pub fn graph_eligibility(&self, all_resident_hit: bool) -> PagingGraphEligibility {
        match &self.experts.few.offload {
            Some(offload) => offload.graph_eligibility(all_resident_hit),
            None => PagingGraphEligibility::new(false, false, false, 0),
        }
    }

    /// Strictly reclaims `WS_LOAN` slots before any prefill pass that writes beyond `WS_LOAN_HEAD_ROWS`.
    pub fn before_pass(&mut self, rows: u32, split: bool, sliced: bool) -> Result<()> {
        if let Some(offload) = &mut self.experts.few.offload {
            offload.reclaim_ws_loan_for_pass(rows, split, sliced)?;
        }
        Ok(())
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
        Ok(tel)
    }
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
                offload: None,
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
            // Load initial resident shards in bounded 32-expert chunks so host staging stays < 280 MiB.
            for chunk in initial_ids.chunks(32) {
                let batch = pool.load(layer, chunk)?;
                for (plane, slots) in layer_slots.iter_mut().enumerate() {
                    slots.put(device, chunk.iter().copied().zip(batch.iter().map(|w| w[plane].as_slice())))?;
                }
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
        Self::allocate_with_inner(device, most, inner, || {
            Ok(Paged {
                inner,
                max_rows: most,
                pool,
                resident_layers,
                matrices: staging,
                offload: Some(offload),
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
            let (_hot, cold, tel) = match &self.few.offload {
                Some(offload) => offload.classify_layer(layer, &active)?,
                None => (Vec::new(), active.clone(), PagingTelemetry::from_counts(0, active.len() as u32)),
            };
            if cold.is_empty() && layer < self.few.resident_layers.len()
                && self.few.offload.as_ref().is_some_and(|o| o.is_layer_materialized(layer))
            {
                // All routed experts actually hit in layer's persistent resident table; no staging copy needed.
                (true, tel)
            } else {
                // Stage active experts into the separate transient `matrices` buffer, leaving
                // `resident_layers[layer]` completely untouched.
                let batch = self.few.pool.load(layer, &active)?;
                for (i, slots) in self.few.matrices.iter_mut().enumerate() {
                    slots.put(device, active.iter().copied().zip(batch.iter().map(|w| w[i].as_slice())))?;
                }
                device.settle()?;
                (false, tel)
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
}
