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
//! - Dispatches the `W = 3` (`PEERS = 2`, `lane < 4`, `(r + 3 - me) % 3 - 1`) `kernels/ring` kernels.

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
use ds41_ring::state::op;
use mover_ring::rounds::{
    AREA, ONE_PHASE, TP3_DEFAULT_AG_CHUNK_BYTES, TP3_RSAG_MIN_ELEMS_ATTN, TP3_RSAG_MIN_ELEMS_MOE, tp3_ag_chunk_bytes,
};
use mover_ring::topology::{WorldSize, head_range, remote_peer_index, vocab_range};
use std::cell::RefCell;
use std::sync::atomic::Ordering::{Relaxed, Release};

const TP3_RANKS: usize = 3;
const TP3_RANKS_U32: u32 = 3;
const TP3_PEERS: usize = 2;
const IN_A_SLOT: usize = AREA as usize / 4;
const BYTES_IN_A_SLOT: usize = AREA as usize;
const SINGLE_CTA_MAX: usize = 10_240;
const FEW_HALVES: usize = 20_480;
const FEW_BYTES: usize = 32 << 10;
const MANY_BYTES: usize = 64 << 10;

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

/// Planned TP3 slot-chunk dispatch descriptor (pure scheduling, zero `stream.finish()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp3ChunkPlan {
    pub offset: usize,
    pub count: usize,
    pub ring_op: u32,
    pub flags: u32,
    pub use_rsag_thirds: bool,
}

fn byte_work(bytes: usize, apart: usize, parts: usize) -> usize {
    if (bytes | apart).is_multiple_of(16) { parts * bytes / 16 } else { parts * bytes }
}

impl Cluster {
    /// Stamps `Control.world = 3` on the host-mapped control block without any host `stream.finish()`.
    fn ensure_control_world_tp3(&self) {
        if self.slab.control().ranks.load(Relaxed) != TP3_RANKS_U32 {
            self.slab.control().ranks.store(TP3_RANKS_U32, Release);
        }
    }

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

    /// Computes the TP3 chunk schedule respecting the separate attention (`81_920`) vs MoE (`131_072`) thresholds.
    /// Supports arbitrary prefill widths (`1..=8192+` rows) by chunking across 12 MiB ring slots.
    pub fn plan_tp3_allreduce(&self, all: usize, is_attn: bool) -> Result<Vec<Tp3ChunkPlan>> {
        self.validate_tp3_geometry()?;
        check!(all > 0, "TP3 sum of 0 numbers");
        let flags = self.flags()?;
        let min_rsag = if is_attn { TP3_RSAG_MIN_ELEMS_ATTN } else { TP3_RSAG_MIN_ELEMS_MOE };
        let mut plans = Vec::new();
        for offset in (0..all).step_by(IN_A_SLOT) {
            let count = IN_A_SLOT.min(all - offset);
            let use_rsag_thirds = (all as u64) >= min_rsag && count >= 192;
            let ring_op = if use_rsag_thirds { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
            plans.push(Tp3ChunkPlan { offset, count, ring_op, flags, use_rsag_thirds });
        }
        Ok(plans)
    }

    /// TP3 GPU-direct all-reduce (`(rank0 + rank1) + rank2`) with zero host `stream.finish()`.
    pub(super) fn add_up_tp3(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        meanwhile: Meanwhile<'_>,
        is_attn: bool,
    ) -> Result<()> {
        let plans = self.plan_tp3_allreduce(values.len(), is_attn)?;
        self.ensure_control_world_tp3();

        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        let total = values.len();
        for plan in plans {
            let mut part = values.part::<f32>(plan.offset..plan.offset + plan.count)?;
            if plan.count <= 15_360 {
                self.sends(on, plan.ring_op, plan.count, 4, None)?;
                let (Parts { control, state, slab }, own) = (self.parts()?, part.part::<u32>(..)?);
                if plan.count <= SINGLE_CTA_MAX {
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
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }
            let step_hints = if plan.offset + plan.count == total { hints.take() } else { None };
            self.launch_tp3_wait_and_reduce(on, &mut part, plan, 0, step_hints.unwrap_or_default())?;
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// Launches the `W = 3` (`PEERS = 2`, `(rank0 + rank1) + rank2`) wait + reduce/widen path for pre-staged data.
    pub(super) fn take_sum_tp3(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        halves: bool,
        hints: Hints,
    ) -> Result<()> {
        let count = values.len();
        check!(0 < count && count <= IN_A_SLOT, "TP3 sum of {count} numbers in one slot");
        self.validate_tp3_geometry()?;
        self.ensure_control_world_tp3();
        let plan = Tp3ChunkPlan {
            offset: 0,
            count,
            ring_op: if halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS },
            flags: self.flags()?,
            use_rsag_thirds: halves,
        };
        self.launch_tp3_wait_and_reduce(on, values, plan, 0, hints)
    }

    /// Launches the `W = 3` (`PEERS = 2`, `(rank0 + rank1) + rank2`) wait + reduce/widen kernel path.
    fn launch_tp3_wait_and_reduce(
        &self,
        on: &Stream,
        values: &mut Write<'_, f32>,
        plan: Tp3ChunkPlan,
        lag: u64,
        hints: Hints,
    ) -> Result<()> {
        let count = values.len();
        check!(count == plan.count && count <= IN_A_SLOT, "TP3 chunk count mismatch");
        let Parts { control, state, slab } = self.parts()?;
        let mut out = values.part::<u32>(..)?;
        if plan.use_rsag_thirds {
            if lag == 0 {
                self.wait_for_quarters(on, count, &hints)?;
            } else {
                launch!(self, on, 1 x 32, wait.prepare_wait_for_quarters,
                    wait_for_quarters(&control, &state, count as u64, lag, LOOKS));
            }
            let blocks = blocks(count.div_ceil(8), 48);
            launch!(self, on, blocks x 256, receive.prepare_widen_parts_world,
                widen_parts_world(&state, &slab, &mut out, lag, TP3_RANKS_U32));
        } else if count <= SINGLE_CTA_MAX && lag == 0 {
            let nothing = on.nothing::<u8>()?;
            let [first, second, _] =
                if hints.any() { parts_of(&hints, &nothing) } else { [&nothing, &nothing, &nothing] };
            launch!(self, on, 1 x 512, receive.prepare_wait_and_add_floats,
                wait_and_add_floats(&control, &state, &slab, &mut out, first, second, LOOKS));
        } else {
            self.wait_for_bytes(on, 4 * count, lag, &hints)?;
            let blocks = blocks(count.div_ceil(4), 48);
            launch!(self, on, blocks x 256, receive.prepare_add_floats_of_ranks_world,
                add_floats_of_ranks_world(&state, &slab, &mut out, lag, TP3_RANKS_U32));
        }
        Ok(())
    }

    /// TP3 GPU-direct BF16 all-gather (`W = 3`, `PEERS = 2`), zero host `stream.finish()`.
    pub fn gather_halves_tp3(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        const MOST: usize = BYTES_IN_A_SLOT / 2;
        self.validate_tp3_geometry()?;
        let (each, flags) = (own.len(), self.flags()?);
        check!(all.len() == TP3_RANKS * each, "TP3 thirds of {each} numbers for {}", all.len());
        self.ensure_control_world_tp3();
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
                let work = if count.is_multiple_of(8) { TP3_RANKS * count / 8 } else { TP3_RANKS * count };
                let blocks = blocks(work, 48);
                launch!(self, on, blocks x 256, receive.prepare_gather_bf16_world,
                    gather_bf16_world(&state, &slab, &mut out, n, apart, TP3_RANKS_U32));
            }
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// TP3 GPU-direct byte all-gather (`W = 3`, `PEERS = 2`) using equal-round `tp3_ag_chunk_bytes` chunking.
    pub fn gather_bytes_tp3(
        &self,
        on: &Stream,
        own: Option<&Read<'_, u8>>,
        all: &mut Write<'_, u8>,
        opts: Tp3Options,
    ) -> Result<()> {
        self.validate_tp3_geometry()?;
        let (each, flags) = (all.len() / TP3_RANKS, self.flags()?);
        check!(all.len().is_multiple_of(TP3_RANKS), "TP3 thirds of {} bytes", all.len());
        check!(
            own.is_none_or(|own| own.len() == each),
            "{} bytes for TP3 thirds of {each}",
            own.map_or(0, |own| own.len())
        );
        if each == 0 {
            return Ok(());
        }
        self.ensure_control_world_tp3();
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

        let chunk = self.tp3_allgather_chunk(each, opts).clamp(1, BYTES_IN_A_SLOT);
        let first = self.rank as usize * each;
        let start = own.map_or(all.cu_deviceptr() + first as u64, |own| own.cu_deviceptr());
        let aligned = each.is_multiple_of(16) && (start | all.cu_deviceptr()).is_multiple_of(16);
        let is_wide = |count: usize| aligned && count >= MANY_BYTES && count.is_multiple_of(16);
        let (most, pieces) = (most_blocks(on), each.div_ceil(chunk));
        let count_of = |piece: usize| chunk.min(each - piece * chunk);
        let overlap = pieces > 1 && chunk.min(each) > ONE_PHASE as usize;
        let all = RefCell::new(all);
        let send_piece = |piece: usize| -> Result<()> {
            let (from, count, all) = (piece * chunk, count_of(piece), all.borrow());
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
            let (from, count, lag, peers_only) = (piece * chunk, count_of(piece), u64::from(next), own.is_none());
            let wide = is_wide(count);
            let [n, apart, at] = [count, each, from].map(|b| b as u64 / if wide { 16 } else { 1 });
            let mut all_mut = all.borrow_mut();
            let all_w: &mut Write<'_, u8> = &mut **all_mut;
            if wide && peers_only && count > ONE_PHASE as usize {
                let Parts { control, state, slab } = self.parts()?;
                let (blocks, mut out) = (blocks(count / 16, most), all_w.part::<Quad>(..)?);
                for peer in 0..TP3_PEERS as u32 {
                    launch!(self, on, 1 x 32, wait.prepare_wait_for_peer,
                        wait_for_peer(&control, &state, count as u64, peer, lag, LOOKS));
                    launch!(self, on, blocks x 256, receive.prepare_gather_bytes_wide_world,
                        gather_bytes_wide_world(
                            &state,
                            &slab,
                            &mut out,
                            n,
                            apart,
                            at,
                            lag,
                            peer,
                            peer + 1,
                            TP3_RANKS_U32,
                        ));
                }
            } else {
                self.wait_for_bytes(on, count, lag, &Hints::default())?;
                let Parts { state, slab, .. } = self.parts()?;
                let parts = if peers_only { TP3_PEERS } else { TP3_RANKS };
                let blocks = blocks(byte_work(count, each, parts), most);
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
                            TP3_RANKS_U32,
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
                            TP3_RANKS_U32,
                        ));
                }
            }
            drop(all_mut);
            self.takes(on, Which::Last(lag), false)?;
        }
        Ok(())
    }

    /// Computes the equal-round chunk size for TP3 long prefill all-gathers (`DS41_TP3_AG_CHUNK_KB`).
    pub fn tp3_allgather_chunk(&self, each_bytes: usize, opts: Tp3Options) -> usize {
        tp3_ag_chunk_bytes(each_bytes as u64, opts.ag_chunk_bytes) as usize
    }

    /// Explicit fail-closed guard for unimplemented TP3 wave/Q-tail paths (`moe_2wave_ar` / Q-tail broadcast).
    pub fn fail_unimplemented_tp3_wave(&self, op_name: &str) -> Result<()> {
        Err(Error::new(format!(
            "TP3 specialized kernel '{op_name}' is not yet implemented for W=3; refusing to dispatch 4-rank wave kernels (fail-closed)"
        )))
    }
}
