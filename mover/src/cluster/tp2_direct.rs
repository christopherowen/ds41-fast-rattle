//! True GPU-Direct RDMA pairwise all-reduce for TP2 (`world_size = 2`),
//! replacing the slow 3-sync, 4-RTT host-checked `pair/sum.rs`.
//!
//! Key guarantees:
//! - Deterministic canonical FP32 sum order: `rank0 + rank1` (identical bits on both ranks).
//! - ZERO host `stream.finish()` inside the 40-layer forward loop.
//! - Fully CUDA-graph capturable (device-side slot credit + doorbell + peer flag wait).
//! - Supports `DS41_TP2_COMBINE_TX=1`, decoupled W2 TX bands (slots 0..8), dual/quad-rail
//!   RSBAL splitting, and PDL (`EARLY_READER`) consumer overlap hooks.

use super::Cluster;
use super::ahead::Hints;
use super::launches::{Bytes, LOOKS, Parts, blocks, for_words, launch, parts_of};
use super::slots::Which;
use crate::check;
use crate::device::Stream;
use crate::error::Result;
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

impl Cluster {
    /// TP2 GPU-direct pairwise FP32 all-reduce (`rank0 + rank1`), zero host `stream.finish()`.
    ///
    /// Replaces the legacy host-checked `pair/sum.rs` (3 `stream.finish()` + 4 host RTTs/layer)
    /// with device-polled Direct-MR RDMA writes into `peer = rank ^ 1` (area 0), preserving exact
    /// canonical `r0 + r1` evaluation and full CUDA graph capturability.
    pub(super) fn add_up_tp2(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        meanwhile: Meanwhile<'_>,
        hooks: Tp2Hooks,
    ) -> Result<()> {
        check!(self.topology.world == WorldSize::Tp2, "add_up_tp2 called on {:?}", self.topology.world);
        let all = values.len();
        check!(all > 0 && all <= super::MOST_ROWS * HIDDEN, "TP2 sum of {all} numbers out of bounds");

        let mut flags = self.flags()?;
        if hooks.pdl_overlap && all <= 16 * HIDDEN {
            flags |= EARLY_READER;
        }

        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        for from in (0..all).step_by(IN_A_SLOT) {
            let count = IN_A_SLOT.min(all - from);
            // TP2 RS+AG uses 64-element aligned halves above `TP2_RSAG_MIN_ELEMS` (8 rows = 40,960 floats).
            let halves = (all as u64) >= TP2_RSAG_MIN_ELEMS && count >= 128;
            let ring_op = if halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
            let mut part = values.part::<f32>(from..from + count)?;

            // Stage & ring doorbell on GPU — ZERO host `stream.finish()`!
            if count <= 15_360 {
                self.sends(on, ring_op, count, 4, None)?;
                let (Parts { control, state, slab }, own) = (self.parts()?, part.part::<u32>(..)?);
                if count <= SINGLE_CTA_MAX {
                    launch!(self, on, 1 x 512, send_floats_512.prepare_send_floats_512,
                        send_floats_512(&control, &state, &slab, &own, ring_op, flags));
                } else {
                    launch!(self, on, 1 x 1024, send_floats_1024.prepare_send_floats_1024,
                        send_floats_1024(&control, &state, &slab, &own, ring_op, flags));
                }
            } else {
                self.send(on, Bytes::Floats(&*part.part(..)?), for_words(count, 48), ring_op, flags)?;
            }

            // Optional overlapped GPU compute while peer RDMA write is in flight.
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }

            // Wait on peer 0's Direct-MR arrival flag(s) and compute deterministic `rank0 + rank1` on GPU.
            let step_hints = if from + count == all { hints.take() } else { None };
            self.take_sum_tp2(on, &mut part, halves, step_hints.unwrap_or_default())?;
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// Waits on peer 0's Direct-MR flag(s) and reduces `rank0 + rank1` (or unpacks BF16 halves) on GPU.
    fn take_sum_tp2(&self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, hints: Hints) -> Result<()> {
        let (count, Parts { control, state, slab }) = (values.len(), self.parts()?);
        check!(0 < count && count <= IN_A_SLOT, "TP2 sum of {count} numbers in one slot");
        let mut out = values.part::<u32>(..)?;
        if halves {
            self.wait_for_quarters(on, count, &hints)?;
            let nblocks = blocks(count.div_ceil(8), 48);
            launch!(self, on, nblocks x 256, receive.prepare_widen_quarters, widen_quarters(&state, &slab, &mut out));
        } else if count <= SINGLE_CTA_MAX {
            let nothing = on.nothing::<u8>()?;
            let [first, second, _] =
                if hints.any() { parts_of(&hints, &nothing) } else { [&nothing, &nothing, &nothing] };
            launch!(self, on, 1 x 512, receive.prepare_wait_and_add_floats,
                wait_and_add_floats(&control, &state, &slab, &mut out, first, second, LOOKS));
        } else {
            self.wait_for_bytes(on, 4 * count, 0, &hints)?;
            let nblocks = blocks(count.div_ceil(4), 48);
            launch!(self, on, nblocks x 256, receive.prepare_add_floats_of_ranks,
                add_floats_of_ranks(&state, &slab, &mut out));
        }
        Ok(())
    }
}
