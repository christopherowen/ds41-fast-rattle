//! True GPU-Direct RDMA pairwise all-reduce and all-gather for TP2 (`world_size = 2`),
//! replacing the slow 3-sync, 4-RTT host-checked `pair/sum.rs`.
//!
//! Key guarantees:
//! - Deterministic canonical FP32 sum order: `rank0 + rank1` (identical bits on both ranks).
//! - ZERO host `stream.finish()` inside the 40-layer forward loop.
//! - Fully CUDA-graph capturable (device-side slot credit + doorbell + peer flag wait).
//! - Dispatches the `W = 2` (`PEERS = 1`, `lane < 2`) `kernels/ring` wait/reduce/gather kernels.
//! - Supports `DS41_TP2_COMBINE_TX=1`, decoupled W2 TX bands (slots 0..8), dual/quad-rail
//!   RSBAL splitting, and PDL (`EARLY_READER`) consumer overlap hooks.

use super::Cluster;
use super::ahead::Hints;
use super::launches::{Bytes, LOOKS, Parts, blocks, for_words, launch, most_blocks, parts_of};
use super::slots::Which;
use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::{Read, Write};
use crate::model::HIDDEN;
use crate::ring::{Meanwhile, Ring};
use ds41_common::Quad;
use ds41_ring::state::{EARLY_READER, op};
use mover_ring::rounds::{AREA, ONE_PHASE, TP2_RSAG_MIN_ELEMS};
use mover_ring::topology::WorldSize;
use std::cell::RefCell;
use std::sync::atomic::Ordering::{Relaxed, Release};

/// Active rank count for TP2.
const TP2_RANKS: usize = 2;
const TP2_RANKS_U32: u32 = 2;
const TP2_PEERS: usize = 1;
/// Max f32 elements per ring slot (`12 MiB / 4 = 3_145_728`).
const IN_A_SLOT: usize = AREA as usize / 4;
/// Max f32 elements per TP2 RS+AG chunk so `4 * (count - ((count / 2) & !63)) <= AREA / 2` for EVERY
/// `count <= TP2_RSAG_MAX_ELEMS` (including non-multiple-of-128 remainders like `3_145_696`).
const TP2_RSAG_MAX_ELEMS: usize = IN_A_SLOT - 128;
/// Max bytes per rank in one slot (`12 MiB`).
const BYTES_IN_A_SLOT: usize = AREA as usize;
/// 1-CTA fast-path cap for TP2 decode & speculative decode (`M <= 8` = `40_960` floats, `160 KiB`):
/// fuses wait + L2 weight prefetch + PDL EARLY_READER + cached-self canonical `r0+r1` into one CTA.
const SINGLE_CTA_MAX: usize = 40_960;
/// Max speculative decode rows supported by fused TP2 residual+RMSNorm (`1..=8` rows, `<= 40_960` floats).
const FUSED_NORM_MAX_ROWS: usize = 8;
/// 1-CTA fast-path caps for TP2 gathers.
const FEW_HALVES: usize = 20_480;
const FEW_BYTES: usize = 32 << 10;
const MANY_BYTES: usize = 64 << 10;

/// Optional TP2 GPU-direct overlap hooks (`COMBINE_TX`, `W2_DECOUPLED_TX`, `PDL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp2Hooks {
    /// MoE output kernel writes straight into the ring TX slot (`DS41_TP2_COMBINE_TX=1`).
    pub combine_tx: bool,
    /// Allow programmatic dependent launch (`EARLY_READER`) on decode wait kernels.
    pub pdl_overlap: bool,
    /// Decoupled W2 TX band overlap waves (`DS41_W2_DECOUPLED_TX=2`).
    pub decoupled_tx_waves: u8,
    /// Whether 2 cables (4 RoCE devices) are active for quad-rail splitting.
    pub quad_rail: bool,
}

impl Default for Tp2Hooks {
    fn default() -> Self {
        Self { combine_tx: true, pdl_overlap: true, decoupled_tx_waves: 2, quad_rail: false }
    }
}

/// Planned TP2 slot-chunk dispatch descriptor (pure host-side scheduling, zero `stream.finish()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp2ChunkPlan {
    pub offset: usize,
    pub count: usize,
    pub ring_op: u32,
    pub flags: u32,
    pub use_rsag_halves: bool,
    pub single_cta: bool,
}

fn byte_work(bytes: usize, apart: usize, parts: usize) -> usize {
    if (bytes | apart).is_multiple_of(16) { parts * bytes / 16 } else { parts * bytes }
}

impl Cluster {
    /// Stamps `Control.world = 2` on the host-mapped control block without any host `stream.finish()`.
    fn ensure_control_world_tp2(&self) {
        if self.slab.control().ranks.load(Relaxed) != TP2_RANKS_U32 {
            self.slab.control().ranks.store(TP2_RANKS_U32, Release);
        }
    }

    /// Computes the TP2 GPU-direct chunk schedule without launching any kernel or host sync.
    /// Supports arbitrary prefill lengths (`1..=8192+` rows) by chunking across 12 MiB ring slots.
    pub fn plan_tp2_allreduce(&self, all: usize, hooks: Tp2Hooks) -> Result<Vec<Tp2ChunkPlan>> {
        check!(self.topology.world == WorldSize::Tp2, "plan_tp2_allreduce called on {:?}", self.topology.world);
        check!(all > 0, "TP2 sum of 0 numbers");
        let mut flags = self.flags()?;
        if hooks.pdl_overlap && all <= 16 * HIDDEN {
            flags |= EARLY_READER;
        }
        let mut plans = Vec::new();
        for offset in (0..all).step_by(TP2_RSAG_MAX_ELEMS) {
            let count = TP2_RSAG_MAX_ELEMS.min(all - offset);
            let use_rsag_halves = (all as u64) >= TP2_RSAG_MIN_ELEMS && count >= 128;
            let ring_op = if use_rsag_halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
            plans.push(Tp2ChunkPlan {
                offset,
                count,
                ring_op,
                flags,
                use_rsag_halves,
                single_cta: count <= SINGLE_CTA_MAX,
            });
        }
        Ok(plans)
    }

    /// TP2 GPU-direct pairwise FP32 all-reduce (`rank0 + rank1`), zero host `stream.finish()`.
    ///
    /// Replaces legacy host-checked `pair/sum.rs` (3 `stream.finish()` + 4 host RTTs/layer).
    /// For multi-chunk prefills (`plans.len() > 1`, e.g. 1K–32K tokens), double-buffers chunk `i+1`'s
    /// TX staging ahead of chunk `i`'s wait+widen (`lag = 1`) across the 3 ring slots to saturate the
    /// 200G dual-rail RoCE cable with zero GPU turnaround gap.
    pub(super) fn add_up_tp2(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        meanwhile: Meanwhile<'_>,
        hooks: Tp2Hooks,
    ) -> Result<()> {
        let plans = self.plan_tp2_allreduce(values.len(), hooks)?;
        self.ensure_control_world_tp2();

        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        let total = values.len();
        let overlap = plans.len() > 1;
        let values = RefCell::new(values);
        let send_chunk = |plan: Tp2ChunkPlan| -> Result<()> {
            let mut v = values.borrow_mut();
            let mut part = v.part::<f32>(plan.offset..plan.offset + plan.count)?;
            if plan.count <= SINGLE_CTA_MAX {
                self.sends(on, plan.ring_op, plan.count, 4, None)?;
                let (Parts { control, state, slab }, own) = (self.parts()?, part.part::<u32>(..)?);
                if plan.count <= 10_240 {
                    launch!(self, on, 1 x 512, send_floats_512.prepare_send_floats_512,
                        send_floats_512(&control, &state, &slab, &own, plan.ring_op, plan.flags));
                } else {
                    launch!(self, on, 1 x 1024, send_floats_1024.prepare_send_floats_1024,
                        send_floats_1024(&control, &state, &slab, &own, plan.ring_op, plan.flags));
                }
            } else {
                self.send(
                    on,
                    Bytes::Floats(&*part.part::<u32>(..)?),
                    for_words(plan.count, 48),
                    plan.ring_op,
                    plan.flags,
                )?;
            }
            Ok(())
        };

        for (idx, &plan) in plans.iter().enumerate() {
            if idx == 0 || !overlap {
                send_chunk(plan)?;
            }
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }
            let next = overlap && idx + 1 < plans.len();
            if next {
                send_chunk(plans[idx + 1])?;
            }
            let lag = u64::from(next);
            let step_hints = if plan.offset + plan.count == total { hints.take() } else { None };
            {
                let mut v = values.borrow_mut();
                let mut part = v.part::<f32>(plan.offset..plan.offset + plan.count)?;
                self.launch_tp2_wait_and_reduce(on, &mut part, plan, lag, step_hints.unwrap_or_default())?;
            }
            self.takes(on, Which::Last(lag), false)?;
        }
        Ok(())
    }

    /// Launches the `W = 2` (`PEERS = 1`, `rank0 + rank1`) wait + reduce/widen kernel path for pre-staged data.
    pub(super) fn take_sum_tp2(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        halves: bool,
        hints: Hints,
    ) -> Result<()> {
        let count = values.len();
        check!(0 < count && count <= IN_A_SLOT, "TP2 sum of {count} numbers in one slot");
        self.ensure_control_world_tp2();
        let mut flags = self.flags()?;
        if self.tp2_hooks.pdl_overlap && count <= 16 * HIDDEN {
            flags |= EARLY_READER;
        }
        let plan = Tp2ChunkPlan {
            offset: 0,
            count,
            ring_op: if halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS },
            flags,
            use_rsag_halves: halves,
            single_cta: count <= SINGLE_CTA_MAX,
        };
        self.launch_tp2_wait_and_reduce(on, values, plan, 0, hints)
    }

    /// Fused TP2 decode/speculative-decode all-reduce + residual-add + RMSNorm (`W = 2`, `PEERS = 1`, `M = 1..=8`)
    /// with PDL early-launch: eliminates 2 kernel launches + 2 full-hidden global memory round-trips per collective
    /// site (80 sites/step). Dispatches 1-CTA `wait_and_add_residual_rmsnorm_tp2` for `M = 1` and `M`-CTA
    /// `wait_and_add_residual_rmsnorm_tp2_rows` (1 CTA per row, bit-exact 16-warp `f64` RMSNorm) for `M = 2..=8`.
    pub fn add_up_residual_rmsnorm_tp2(
        &self,
        on: &Stream,
        values: &Read<'_, f32>,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        check!(self.topology.world == WorldSize::Tp2, "add_up_residual_rmsnorm_tp2 called on {:?}", self.topology.world);
        let count = values.len();
        let rows = count / HIDDEN;
        check!(
            (1..=FUSED_NORM_MAX_ROWS).contains(&rows)
                && count.is_multiple_of(HIDDEN)
                && residual.len() == count
                && gamma.len() == HIDDEN
                && normed.len() == count,
            "TP2 fused residual+RMSNorm requires 1..={FUSED_NORM_MAX_ROWS} rows of HIDDEN={HIDDEN}, got values={count} residual={} gamma={} normed={}",
            residual.len(),
            gamma.len(),
            normed.len(),
        );
        self.ensure_control_world_tp2();
        let flags = self.flags()? | if self.tp2_hooks.pdl_overlap { EARLY_READER } else { 0 };
        self.sends(on, op::SUM_FLOATS, count, 4, None)?;
        {
            let (Parts { control, state, slab }, own) = (self.parts()?, values.part::<u32>(..)?);
            if count <= 10_240 {
                launch!(self, on, 1 x 512, send_floats_512.prepare_send_floats_512,
                    send_floats_512(&control, &state, &slab, &own, op::SUM_FLOATS, flags));
            } else {
                launch!(self, on, 1 x 1024, send_floats_1024.prepare_send_floats_1024,
                    send_floats_1024(&control, &state, &slab, &own, op::SUM_FLOATS, flags));
            }
        }
        if let Some(run) = meanwhile {
            run(on)?;
        }
        self.launch_tp2_residual_rmsnorm(on, rows, residual, gamma, normed, epsilon)?;
        self.takes(on, Which::Last(0), false)
    }

    /// Zero-copy direct-MR (`Sent::Placed { halves: false }`) variant of `add_up_residual_rmsnorm_tp2`:
    /// skips `send_floats_512`/`send_floats_1024` when the producing kernel (`wo_b` or `add_experts_direct`)
    /// already wrote its FP32 output into the ring TX slab and rang the doorbell (`M = 1..=8`).
    pub fn take_sum_residual_rmsnorm_tp2(
        &self,
        on: &Stream,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        check!(self.topology.world == WorldSize::Tp2, "take_sum_residual_rmsnorm_tp2 called on {:?}", self.topology.world);
        let count = residual.len();
        let rows = count / HIDDEN;
        check!(
            (1..=FUSED_NORM_MAX_ROWS).contains(&rows)
                && count.is_multiple_of(HIDDEN)
                && gamma.len() == HIDDEN
                && normed.len() == count,
            "TP2 placed fused residual+RMSNorm requires 1..={FUSED_NORM_MAX_ROWS} rows of HIDDEN={HIDDEN}, got residual={count} gamma={} normed={}",
            gamma.len(),
            normed.len(),
        );
        self.ensure_control_world_tp2();
        if let Some(run) = meanwhile {
            run(on)?;
        }
        self.launch_tp2_residual_rmsnorm(on, rows, residual, gamma, normed, epsilon)?;
        self.takes_placed(on, crate::ring::Sent::Placed { halves: false }, count, false)
    }

    /// Launches `wait_and_add_residual_rmsnorm_tp2` (`M == 1`) or `wait_and_add_residual_rmsnorm_tp2_rows` (`M = 2..=8`).
    fn launch_tp2_residual_rmsnorm(
        &self,
        on: &Stream,
        rows: usize,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
    ) -> Result<()> {
        let hints = self.ahead.take();
        let nothing = on.nothing::<u8>()?;
        let [first, second, _] =
            if hints.any() { parts_of(&hints, &nothing) } else { [&nothing, &nothing, &nothing] };
        let Parts { control, state, slab } = self.parts()?;
        if rows == 1 {
            launch!(
                self,
                on,
                1 x 512,
                wait_and_add_residual_rmsnorm_tp2.prepare_wait_and_add_residual_rmsnorm_tp2,
                wait_and_add_residual_rmsnorm_tp2(
                    &control,
                    &state,
                    &slab,
                    residual,
                    gamma,
                    normed,
                    first,
                    second,
                    epsilon,
                    LOOKS,
                )
            );
        } else {
            launch!(
                self,
                on,
                rows x 512,
                wait_and_add_residual_rmsnorm_tp2_rows.prepare_wait_and_add_residual_rmsnorm_tp2_rows,
                wait_and_add_residual_rmsnorm_tp2_rows(
                    &control,
                    &state,
                    &slab,
                    residual,
                    gamma,
                    normed,
                    first,
                    second,
                    epsilon,
                    LOOKS,
                )
            );
        }
        Ok(())
    }

    /// Launches the `W = 2` (`PEERS = 1`, `rank0 + rank1`) wait + reduce/widen kernel path.
    fn launch_tp2_wait_and_reduce(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        plan: Tp2ChunkPlan,
        lag: u64,
        hints: Hints,
    ) -> Result<()> {
        let count = values.len();
        check!(count == plan.count && count <= IN_A_SLOT, "TP2 chunk count mismatch");
        let Parts { control, state, slab } = self.parts()?;
        let mut out = values.part::<u32>(..)?;
        if plan.use_rsag_halves {
            if lag == 0 {
                self.wait_for_quarters(on, count, &hints)?;
            } else {
                launch!(self, on, 1 x 32, wait.prepare_wait_for_quarters,
                    wait_for_quarters(&control, &state, count as u64, lag, LOOKS));
            }
            let blocks = blocks(count.div_ceil(8), 48);
            launch!(self, on, blocks x 256, receive.prepare_widen_parts_world,
                widen_parts_world(&state, &slab, &mut out, lag, TP2_RANKS_U32));
        } else if plan.single_cta && lag == 0 {
            let nothing = on.nothing::<u8>()?;
            let [first, second, _] =
                if hints.any() { parts_of(&hints, &nothing) } else { [&nothing, &nothing, &nothing] };
            launch!(self, on, 1 x 512, receive.prepare_wait_and_add_floats,
                wait_and_add_floats(&control, &state, &slab, &mut out, first, second, LOOKS));
        } else {
            self.wait_for_bytes(on, 4 * count, lag, &hints)?;
            let blocks = blocks(count.div_ceil(4), 48);
            launch!(self, on, blocks x 256, receive.prepare_add_floats_of_ranks_world,
                add_floats_of_ranks_world(&state, &slab, &mut out, lag, TP2_RANKS_U32));
        }
        Ok(())
    }

    /// TP2 GPU-direct BF16 all-gather (`W = 2`, `PEERS = 1`), zero host `stream.finish()`.
    pub fn gather_halves_tp2(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        const MOST: usize = BYTES_IN_A_SLOT / 2;
        check!(self.topology.world == WorldSize::Tp2, "gather_halves_tp2 called on {:?}", self.topology.world);
        let (each, flags) = (own.len(), self.flags()?);
        check!(all.len() == TP2_RANKS * each, "TP2 halves of {each} numbers for {}", all.len());
        self.ensure_control_world_tp2();
        for from in (0..each).step_by(MOST) {
            let count = MOST.min(each - from);
            let part = own.part::<u16>(from..from + count)?;
            if count <= FEW_HALVES {
                self.sends(on, op::GATHER_BF16, count, 2, None)?;
                let Parts { control, state, slab } = self.parts()?;
                launch!(self, on, 1 x 512, send_bf16_512.prepare_send_bf16_512,
                    send_bf16_512(&control, &state, &slab, &part, op::GATHER_BF16, flags));
            } else {
                self.send(on, Bytes::Halves(&part), for_words(count.div_ceil(2), 48), op::GATHER_BF16, flags)?;
            }
            let mut out = all.part::<u16>(from..)?;
            let Parts { control, state, slab } = self.parts()?;
            let (n, apart) = (count as u64, each as u64);
            if count <= FEW_HALVES {
                launch!(self, on, 1 x 512, wait_and_gather_bf16_512.prepare_wait_and_gather_bf16_512,
                    wait_and_gather_bf16_512(&control, &state, &slab, &mut out, n, apart, 0, LOOKS));
            } else {
                self.wait_for_bytes(on, 2 * count, 0, &Hints::default())?;
                let work = if count.is_multiple_of(8) { TP2_RANKS * count / 8 } else { TP2_RANKS * count };
                let blocks = blocks(work, 48);
                launch!(self, on, blocks x 256, receive.prepare_gather_bf16_world,
                    gather_bf16_world(&state, &slab, &mut out, n, apart, TP2_RANKS_U32));
            }
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// TP2 GPU-direct byte all-gather (`W = 2`, `PEERS = 1`), zero host `stream.finish()`.
    pub fn gather_bytes_tp2(
        &self,
        on: &Stream,
        own: Option<&Read<'_, u8>>,
        all: &mut Write<'_, u8>,
    ) -> Result<()> {
        check!(self.topology.world == WorldSize::Tp2, "gather_bytes_tp2 called on {:?}", self.topology.world);
        let (each, flags) = (all.len() / TP2_RANKS, self.flags()?);
        check!(all.len().is_multiple_of(TP2_RANKS), "TP2 halves of {} bytes", all.len());
        check!(
            own.is_none_or(|own| own.len() == each),
            "{} bytes for TP2 halves of {each}",
            own.map_or(0, |own| own.len())
        );
        if each == 0 {
            return Ok(());
        }
        self.ensure_control_world_tp2();
        if each <= FEW_BYTES {
            let (n, first) = (each as u64, self.rank as usize * each);
            self.sends(on, op::GATHER_BYTES, each, 1, None)?;
            let Parts { control, state, slab } = self.parts()?;
            macro_rules! with_few {
                ($threads:literal, $send:ident, $prepare_send:ident, $take:ident, $prepare_take:ident) => {{
                    let mine = own.map_or_else(|| all.seen(first..first + each), |own| own.part(..))?;
                    launch!(self, on, 1 x $threads, $send.$prepare_send,
                        $send(&control, &state, &slab, &mine, op::GATHER_BYTES, flags));
                    drop(mine);
                    launch!(self, on, 1 x $threads, $take.$prepare_take,
                        $take(&control, &state, &slab, all, n, n, u32::from(own.is_none()), LOOKS));
                }};
            }
            match each {
                ..=512 => with_few!(
                    32,
                    send_bytes_32,
                    prepare_send_bytes_32,
                    wait_and_gather_bytes_32,
                    prepare_wait_and_gather_bytes_32
                ),
                ..=4096 => with_few!(
                    256,
                    send_bytes_256,
                    prepare_send_bytes_256,
                    wait_and_gather_bytes_256,
                    prepare_wait_and_gather_bytes_256
                ),
                _ => with_few!(
                    512,
                    send_bytes_512,
                    prepare_send_bytes_512,
                    wait_and_gather_bytes_512,
                    prepare_wait_and_gather_bytes_512
                ),
            }
            return self.takes(on, Which::Last(0), false);
        }

        let first = self.rank as usize * each;
        let start = own.map_or(all.cu_deviceptr() + first as u64, |own| own.cu_deviceptr());
        let aligned = each.is_multiple_of(16) && (start | all.cu_deviceptr()).is_multiple_of(16);
        let is_wide = |count: usize| aligned && count >= MANY_BYTES && count.is_multiple_of(16);
        let (most, pieces) = (most_blocks(on), each.div_ceil(BYTES_IN_A_SLOT));
        let count_of = |piece: usize| BYTES_IN_A_SLOT.min(each - piece * BYTES_IN_A_SLOT);
        let overlap = pieces > 1 && BYTES_IN_A_SLOT.min(each) > ONE_PHASE as usize;
        let all = RefCell::new(all);
        let send_piece = |piece: usize| -> Result<()> {
            let (from, count, all) = (piece * BYTES_IN_A_SLOT, count_of(piece), all.borrow());
            let mine = match own {
                Some(own) => own.part::<u8>(from..from + count)?,
                None => all.seen(first + from..first + from + count)?,
            };
            let blocks = blocks(byte_work(count, 0, 1), most);
            if is_wide(count) {
                self.send(on, Bytes::Wide(&*mine.of::<Quad>()?), blocks, op::GATHER_BYTES, flags)
            } else {
                self.send(on, Bytes::Bytes(&mine), blocks, op::GATHER_BYTES, flags)
            }
        };
        for piece in 0..pieces {
            if piece == 0 || !overlap {
                send_piece(piece)?;
            }
            let next = overlap && piece + 1 < pieces;
            if next {
                send_piece(piece + 1)?;
            }
            let (from, count, lag, peers_only) =
                (piece * BYTES_IN_A_SLOT, count_of(piece), u64::from(next), own.is_none());
            let wide = is_wide(count);
            self.wait_for_bytes(on, count, lag, &Hints::default())?;
            let Parts { state, slab, .. } = self.parts()?;
            let parts = if peers_only { TP2_PEERS } else { TP2_RANKS };
            let blocks = blocks(byte_work(count, each, parts), most);
            let [n, apart, at] = [count, each, from].map(|b| b as u64 / if wide { 16 } else { 1 });
            let mut all_mut = all.borrow_mut();
            let all_w: &mut Write<'_, u8> = &mut **all_mut;
            if wide {
                launch!(self, on, blocks x 256, receive.prepare_gather_bytes_wide_world,
                    gather_bytes_wide_world(
                        &state,
                        &slab,
                        &mut *all_w.part::<Quad>(..)?,
                        n,
                        apart,
                        at,
                        lag,
                        0,
                        parts as u32,
                        TP2_RANKS_U32,
                    ));
            } else {
                launch!(self, on, blocks x 256, receive.prepare_gather_bytes_world,
                    gather_bytes_world(
                        &state,
                        &slab,
                        all_w,
                        n,
                        apart,
                        at,
                        lag,
                        u32::from(peers_only),
                        TP2_RANKS_U32,
                    ));
            }
            drop(all_mut);
            self.takes(on, Which::Last(lag), false)?;
        }
        Ok(())
    }

    /// Explicit fail-closed guard for TP2 wave/cyclic kernels not yet implemented for `W = 2`.
    pub fn fail_unimplemented_tp2_wave(&self, op_name: &str) -> Result<()> {
        Err(Error::new(format!(
            "TP2 wave/cyclic kernel '{op_name}' is not yet implemented for W=2; refusing to dispatch 4-rank wave kernels (fail-closed)"
        )))
    }
}
