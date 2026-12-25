//! Unified TP3 (`world_size = 3`) GPU-Direct ring collective dispatch:
//! switchless 3-node triangle ring (port 0 -> `(r+1)%3`, port 1 -> `(r+2)%3`) and
//! switched TP3 (`DS41_TP3_SWITCHED=1`).
//!
//! Key v0.19.0 TP3 invariants:
//! - Canonical FP32 sum order: `(rank0 + rank1) + rank2`.
//! - Asymmetric remote RX area addressing: rank `r` writes to peer `k`'s area `1 - k`.
//! - Strict RX credit (`rx_consumed_seq` -> `phase_ready_flag`) on every op.
//! - Uneven attention/vocab geometry (`24/24/16` heads, `43104/43104/43072` vocab rows).
//! - 64-element aligned thirds for 2-round RS+AG (`>= 81_920` attn / `>= 131_072` MoE floats).
//! - Equal-round prefill all-gather chunking (`<= 4 MiB` per round via `tp3_ag_chunk_bytes`).

use super::Cluster;
use super::launches::{Bytes, for_words};
use super::slots::Which;
use crate::check;
use crate::device::Stream;
use crate::error::Result;
use crate::memory::Write;
use crate::model::HIDDEN;
use crate::ring::{Meanwhile, Ring};
use ds41_ring::state::op;
use mover_ring::rounds::{
    AREA, TP3_DEFAULT_AG_CHUNK_BYTES, TP3_RSAG_MIN_ELEMS_ATTN, TP3_RSAG_MIN_ELEMS_MOE, tp3_ag_chunk_bytes,
};
use mover_ring::topology::{WorldSize, head_range, remote_peer_index, vocab_range};

const IN_A_SLOT: usize = AREA as usize / 4;

/// TP3-specific collective tuning flags (`docs/tp3.md`, v0.19.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp3Options {
    /// Switchless 3-cable triangle (`false`) vs single-port behind a switch (`DS41_TP3_SWITCHED=1`).
    pub switched: bool,
    /// Enable 2-wave MoE FP32 all-reduce for `17..=64` rows (`DS41_TP3_MOE_2WAVE_AR`).
    pub moe_2wave_ar: bool,
    /// Prefill all-gather max chunk cap in bytes (`DS41_TP3_AG_CHUNK_KB * 1024`, default 4 MiB).
    pub ag_chunk_bytes: u64,
}

impl Default for Tp3Options {
    fn default() -> Self {
        Self { switched: false, moe_2wave_ar: false, ag_chunk_bytes: TP3_DEFAULT_AG_CHUNK_BYTES }
    }
}

impl Cluster {
    /// Validates TP3 rank sharding bounds (`24/24/16` heads, `43104/43104/43072` vocab) and
    /// asymmetric remote RX mapping (`remote_area == 1 - k`).
    pub(super) fn validate_tp3_geometry(&self) -> Result<()> {
        check!(self.topology.world == WorldSize::Tp3, "expected TP3 topology");
        let h = head_range(self.rank, WorldSize::Tp3);
        let v = vocab_range(self.rank, WorldSize::Tp3);
        check!(!h.is_empty() && !v.is_empty(), "invalid TP3 sharding for rank {}", self.rank);
        for k in 0..2u32 {
            let remote = remote_peer_index(self.rank, k, WorldSize::Tp3);
            check!(remote == Some(1 - k), "TP3 asymmetric remote RX mapping violated for k={k}");
        }
        Ok(())
    }

    /// TP3 GPU-direct all-reduce (`(rank0 + rank1) + rank2`) with zero host `stream.finish()`.
    pub(super) fn add_up_tp3(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        meanwhile: Meanwhile<'_>,
        is_attn: bool,
    ) -> Result<()> {
        self.validate_tp3_geometry()?;
        let (all, flags) = (values.len(), self.flags()?);
        check!(all > 0 && all <= super::MOST_ROWS * HIDDEN, "TP3 sum of {all} numbers out of bounds");
        let min_rsag = if is_attn { TP3_RSAG_MIN_ELEMS_ATTN } else { TP3_RSAG_MIN_ELEMS_MOE };

        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        for from in (0..all).step_by(IN_A_SLOT) {
            let count = IN_A_SLOT.min(all - from);
            let halves = (all as u64) >= min_rsag && count >= 192;
            let ring_op = if halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
            let mut part = values.part::<f32>(from..from + count)?;
            self.send(on, Bytes::Floats(&*part.part(..)?), for_words(count, 48), ring_op, flags)?;
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }
            let step_hints = if from + count == all { hints.take() } else { None };
            self.take_sum(on, &mut part, halves, step_hints.unwrap_or_default())?;
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// Computes the equal-round chunk size for TP3 long prefill all-gathers (`DS41_TP3_AG_CHUNK_KB`).
    pub fn tp3_allgather_chunk(&self, each_bytes: usize, opts: Tp3Options) -> usize {
        tp3_ag_chunk_bytes(each_bytes as u64, opts.ag_chunk_bytes) as usize
    }
}
