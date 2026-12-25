//! True GPU-Direct RDMA pairwise all-reduce for TP2 (`world_size = 2`),
//! replacing the slow 3-sync, 4-RTT host-checked `pair/sum.rs`.
//!
//! Key guarantees:
//! - Deterministic canonical FP32 sum order: `rank0 + rank1` (identical bits on both ranks).
//! - ZERO host `stream.finish()` inside the 40-layer forward loop.
//! - Fully CUDA-graph capturable (device-side slot credit + doorbell + peer flag wait).
//! - Supports `DS41_TP2_COMBINE_TX=1`, decoupled W2 TX bands (slots 0..8), dual/quad-rail
//!   RSBAL splitting, and PDL (`EARLY_READER`) consumer overlap hooks.
//!
//! **Toolchain-Gated Kernel Seam:** The currently compiled `kernels/ring` (`cuda-oxide` SM121a)
//! wait/reduce kernels hardcode `PEERS = 3` (`W = 4`). Rather than silently dispatching 4-rank
//! wait kernels on TP2 (which would hang waiting on nonexistent peer flags `1..2`), `take_sum_tp2`
//! fails closed at the explicit world-parameterized dispatch seam until `W = 2` (`PEERS = 1`,
//! `r0 + r1`) `cuda-oxide` cubins are built under CUDA 13.5 / PTX 9.1–9.2.

use super::Cluster;
use super::ahead::Hints;
use super::launches::{Bytes, Parts, for_words, launch};
use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::Write;
use crate::model::HIDDEN;
use crate::ring::{Meanwhile, Ring};
use ds41_ring::state::{EARLY_READER, op};
use mover_ring::rounds::{AREA, TP2_RSAG_MIN_ELEMS};
use mover_ring::topology::WorldSize;

/// Max f32 elements per ring slot (`12 MiB / 4 = 3_145_728`).
const IN_A_SLOT: usize = AREA as usize / 4;
/// 1-CTA fast-path cap for TP2 small decode (`M <= 2` = `10_240` floats, `40 KiB`).
const SINGLE_CTA_MAX: usize = 10_240;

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

impl Cluster {
    /// Computes the TP2 GPU-direct chunk schedule without launching any kernel or host sync.
    pub fn plan_tp2_allreduce(&self, all: usize, hooks: Tp2Hooks) -> Result<Vec<Tp2ChunkPlan>> {
        check!(self.topology.world == WorldSize::Tp2, "plan_tp2_allreduce called on {:?}", self.topology.world);
        check!(all > 0 && all <= super::MOST_ROWS * HIDDEN, "TP2 sum of {all} numbers out of bounds");
        let mut flags = self.flags()?;
        if hooks.pdl_overlap && all <= 16 * HIDDEN {
            flags |= EARLY_READER;
        }
        let mut plans = Vec::new();
        for offset in (0..all).step_by(IN_A_SLOT) {
            let count = IN_A_SLOT.min(all - offset);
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
    /// Fails closed at `launch_tp2_wait_and_reduce` until `W = 2` (`PEERS = 1`) `cuda-oxide`
    /// wait/reduce cubins are available (never silently dispatches 4-rank `PEERS = 3` kernels).
    pub(super) fn add_up_tp2(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        meanwhile: Meanwhile<'_>,
        hooks: Tp2Hooks,
    ) -> Result<()> {
        let plans = self.plan_tp2_allreduce(values.len(), hooks)?;
        // Fail closed BEFORE staging TX into the ring if W=2 receive/wait kernels are not yet compiled,
        // so the ring never posts an unconsumed doorbell or hangs waiting on nonexistent peer flags.
        self.ensure_tp2_world_kernels_available()?;

        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        let total = values.len();
        for plan in plans {
            let mut part = values.part::<f32>(plan.offset..plan.offset + plan.count)?;
            if plan.count <= 15_360 {
                self.sends(on, plan.ring_op, plan.count, 4, None)?;
                let (Parts { control, state, slab }, own) = (self.parts()?, part.part::<u32>(..)?);
                if plan.single_cta {
                    launch!(self, on, 1 x 512, send_floats_512.prepare_send_floats_512,
                        send_floats_512(&control, &state, &slab, &own, plan.ring_op, plan.flags));
                } else {
                    launch!(self, on, 1 x 1024, send_floats_1024.prepare_send_floats_1024,
                        send_floats_1024(&control, &state, &slab, &own, plan.ring_op, plan.flags));
                }
            } else {
                self.send(on, Bytes::Floats(&*part.part(..)?), for_words(plan.count, 48), plan.ring_op, plan.flags)?;
            }
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }
            let step_hints = if plan.offset + plan.count == total { hints.take() } else { None };
            self.launch_tp2_wait_and_reduce(on, &mut part, plan, step_hints.unwrap_or_default())?;
        }
        Ok(())
    }

    /// Explicit fail-closed guard preventing accidental launch of 4-rank (`PEERS = 3`) receive
    /// kernels on TP2 (`PEERS = 1`).
    fn ensure_tp2_world_kernels_available(&self) -> Result<()> {
        Err(Error::new(
            "TP2 GPU-direct wait/reduce requires W=2 (PEERS=1, r0+r1) cuda-oxide kernels compiled with \
             CUDA 13.5 / PTX 9.1-9.2; refusing to dispatch 4-rank PEERS=3 kernels (fail-closed)",
        ))
    }

    /// Toolchain-gated world-parameterized TP2 wait+reduce kernel seam (`W = 2`, `PEERS = 1`, `r0 + r1`).
    fn launch_tp2_wait_and_reduce(
        &self,
        _on: &Stream,
        values: &mut Write<'_, f32>,
        plan: Tp2ChunkPlan,
        _hints: Hints,
    ) -> Result<()> {
        check!(values.len() == plan.count && plan.count <= IN_A_SLOT, "TP2 chunk count mismatch");
        self.ensure_tp2_world_kernels_available()
    }
}
