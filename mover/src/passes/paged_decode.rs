//! Fast TP1–TP4 decode (`Form::Few` + CUDA graphs + fused TP2 collective hooks) and
//! `INNER = 1152` batched prefill helpers for `PagedResident` (`Weights<PagedExperts>`).
//!
//! Designed strictly disjoint from `mover.rs`, `layers/experts/paged.rs`, and `ring.rs`:
//! - `PagedDecode::run_decode`: executes 3 CUDA-graph-capturable decode segments (`[0, 1, 14]`)
//!   using `Attention::run_few_for_world` (local Q+KV projection + sharded 32-head flash-decode +
//!   packed `wo_b` direct-MR ring send -> `take_sum_tp2`) and `PagedResident::run_layer`, gated via
//!   `Graphs::run_gated` on `GraphGate::from_contracts`.
//! - `try_fused_tp2_collective_norm`: dispatches `@tp-collective`'s single-CTA PDL
//!   `Ring::sum_and_norm_tp2` when `count == 1 && world_size == 2`, falling back cleanly (`Ok(false)`).
//! - `PagedPrefill1152`: wraps our compiled SM121a `kernels/prefill` `INNER = 1152` kernels
//!   (`down_32_by_64_1152`, `down_by_expert_1152`) for batched TP2 prefill (`m >= 32`).

use super::graphs::{GraphGate, Graphs, Key};
use super::head::{Head, Suspects};
use super::states;
use crate::check;
use crate::engram::Engram;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::attention::Attention;
use crate::layers::experts::PagedResident;
use crate::layers::mixes::Half;
use crate::layers::{EPSILON, Form, Rows, plan};
use crate::long::experts::{PICKED, Pairs, TILES};
use crate::memory::{Read, Table, Write};
use crate::model::{ENGRAM_LAYERS, EXPERTS, HIDDEN, LAYERS, SCALED};
use crate::pass::Pass;
use crate::slots::{Slots, UNSURE};
use crate::weights::Weights;
use crate::work::{Kind, Work};
use ds41_common::Quad;
use ds41_core::slots::Candidate;
use std::mem::take;

/// First layer of each CUDA-graph-capturable decode segment (`[0, 1, 14]`).
const FIRST: [usize; 3] = [0, ENGRAM_LAYERS[0], ENGRAM_LAYERS[1]];
/// Up to so many rows, final head kernels use PDL early launch.
const EARLY: usize = 16;
/// Maximum decode rows supported by `Attention::run_few_for_world` packed `wo_b`.
pub const MAX_FAST_DECODE_ROWS: usize = 48;
/// TP2 MoE inner width per rank (`2304 / 2`).
pub const TP2_INNER: usize = 1152;
/// Prefill tile width for `down_32_by_64_1152` and `down_by_expert_1152`.
const PREFILL_W2_TILE_COLS: usize = 64;

/// Stateful fast decode runner for `PagedLoaded` holding the CUDA graph cache across passes.
#[derive(Default)]
pub struct PagedDecode {
    graphs: Graphs,
}

impl PagedDecode {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true if a `Kind::Decode` pass can use the fast `Form::Few` + CUDA-graph path.
    pub fn supports(kind: Kind, rows: usize, from: usize, to: usize) -> bool {
        kind == Kind::Decode && (1..=MAX_FAST_DECODE_ROWS).contains(&rows) && from == 0 && to == LAYERS
    }

    /// Runs a full 40-layer `Kind::Decode` pass through the fast `Form::Few` path:
    /// - 3 CUDA-graph segments (`[0, 1, 14]`) gated by `GraphGate::from_contracts(ring, resident)`
    ///   (captures & replays with zero host sync when `all_resident_hit || gpu_doorbell_cold`;
    ///   executes eagerly without evicting captured hot graphs on host cold misses).
    /// - `Attention::run_few_for_world`: local fused `project_twice_narrow` Q+KV + sharded 32-head
    ///   `queries_few` / `attend_few` / `join` + packed `wo_b` direct-MR ring send -> `rows.sum`.
    /// - `PagedResident::run_layer`: in-place GPU-resident LRU MoE + TP2 all-reduce.
    /// - Canonical cross-rank winner selection via `head::best_by_host_for_world` (or local on TP1).
    #[allow(clippy::too_many_arguments)]
    pub fn run_decode(
        &mut self,
        on: On<'_>,
        resident: &mut PagedResident,
        slots: &mut Slots,
        pass: &mut Pass,
        rows: &mut Rows,
        attention: &mut Attention,
        engram: &mut Engram,
        head: &mut Head,
        work: &Work,
    ) -> Result<Vec<Candidate>> {
        let world_size = on.ring.world_size() as usize;
        let m = work.rows();
        check!((1..=crate::model::RANKS).contains(&world_size), "unsupported world_size {world_size}");
        check!((work.from, work.to) == (0, LAYERS as u32), "paged decode requires full 0..{LAYERS} layers");
        check!(
            (1..=MAX_FAST_DECODE_ROWS).contains(&m),
            "paged fast decode requires 1..={MAX_FAST_DECODE_ROWS} rows, got {m}"
        );
        check!(work.parts.iter().all(|part| part.len() <= UNSURE), "too many speculative rows for one slot");

        let all_resident_hit = resident.all_resident();
        resident.before_pass(m as u32, false, false)?;
        let paging_elig = resident.graph_eligibility(all_resident_hit);
        let gate = GraphGate::from_contracts(&on.ring.capabilities(), &paging_elig);

        let halves = plan::plan_for_world(world_size, Kind::Decode, m, None)?;
        let engram_active = engram.is_present();
        if engram_active {
            engram.begin(on, take(&mut slots.fours), Form::Few, None)?;
        } else {
            slots.fours.clear();
        }
        if world_size > 1 {
            on.ring.check()?;
        }

        let rank = resident.weights().rank;
        for (at, first) in FIRST.into_iter().enumerate() {
            if engram_active {
                engram.bring(on, first, resident.weights())?;
            }
            let end = FIRST.get(at + 1).copied().unwrap_or(LAYERS);
            let engram_way = if engram_active { engram.way(first) } else { 0 };
            let key = Key { first, alike: pass.alike()?.of_layers(first), engram: engram_way };
            self.graphs.run_gated(on.stream, key, gate, || {
                if first == 0 {
                    super::embed_into(on, resident.weights(), pass, rows, attention)?;
                }
                for half in &halves[first..end] {
                    states::keep_means(on, *half, 0, rank, rows, pass, slots)?;
                    {
                        let weights = resident.weights();
                        let layer = &weights.layers[half.layer];
                        if engram_active && layer.engram.is_some() {
                            engram.run(on, *half, weights, pass.images(), rows)?;
                        }
                        if half.starts {
                            rows.start_few(on, &layer.attention_mix, m)?;
                        }
                        let sent = attention.run_few_for_world(on, *half, weights, slots, pass, rows)?;
                        // `run_few_for_world` launched `rows.share_beside(..., Half::Attention, ...)` which
                        // calls `project(..., balances: true)` so the last block already Sinkhorn-balances
                        // into `shares`/`crossed`/`next_weighed` (matching `layers/mod.rs::run_few`);
                        // `rows.sum` waits on `mixed[Attention]` before `rows.go_on`.
                        rows.sum(on, Half::Attention, m, sent)?;
                        rows.go_on(on, &layer.forward_mix, m, true)?;
                        rows.share_beside(on, &layer.forward_mix, Half::Forward, false, m)?;
                    }
                    resident.run_layer(on, *half, pass.images(), rows, all_resident_hit)?;
                    on.stream.wait_for(&rows.mixed[Half::Forward as usize])?;
                    if half.goes_on {
                        let next = &resident.weights().layers[half.layer + 1];
                        rows.go_on(on, &next.attention_mix, m, true)?;
                    } else {
                        rows.update(on, 0, m)?;
                    }
                    rows.show(on, half, rank)?;
                }
                if end == LAYERS {
                    choose_paged_for_world(on, resident.weights(), slots, pass, rows, head, world_size)?;
                }
                on.side.end_aux()?;
                on.side.wait_for_aux(on.stream)?;
                if world_size > 1 {
                    on.ring.wait_for_reads(on.stream)?;
                }
                Ok(())
            })?;
        }

        head.send(on, m)?;
        on.stream.finish()?;
        if world_size > 1 {
            on.ring.check()?;
        }
        // Note: `engram.begin(..., Form::Few, None)` does not populate `engram.many` (`engram.rs:161-166`),
        // so `Form::Few` decode passes never call `engram.end()` (matching `passes/decode.rs`).
        let mut wanted = Vec::with_capacity(m);
        for part in &work.parts {
            for offset in 0..part.len() {
                wanted.push((part.slot as usize, part.from + offset as u32));
            }
        }
        super::by_host_for_world(on, resident.weights(), slots, head, &wanted, world_size)
    }
}

/// Attempts `@tp-collective`'s fused single-CTA TP2 PDL `wait_and_add_residual_rmsnorm_tp2`
/// (`Ring::sum_and_norm_tp2`) when `count == 1 && world_size == 2`.
/// Returns `Ok(true)` if the fused collective+residual+RMSNorm executed, or `Ok(false)` so the
/// caller falls back cleanly to unfused `ring.sum` + norm on `count > 1` or non-TP2 worlds.
pub fn try_fused_tp2_collective_norm(
    on: On<'_>,
    count: usize,
    values: &Read<'_, f32>,
    residual: &mut Write<'_, f32>,
    gamma: &Read<'_, u16>,
    normed: &mut Write<'_, u16>,
) -> Result<bool> {
    if count != 1 || on.ring.world_size() != 2 {
        return Ok(false);
    }
    on.ring.sum_and_norm_tp2(on.stream, values, residual, gamma, normed, EPSILON, None)
}

/// Final layer norm + G16 LM head selection + candidate packing for `PagedDecode`.
fn choose_paged_for_world<E>(
    on: On<'_>,
    weights: &Weights<E>,
    slots: &mut Slots,
    pass: &Pass,
    rows: &mut Rows,
    head: &mut Head,
    world_size: usize,
) -> Result<()> {
    let count = pass.rows();
    let early = count <= EARLY;
    states::keep_last(on, 0..count, rows, pass, slots, early)?;
    states::norm(on, &weights.norm, rows, 0..count, 0, early)?;
    rows.show_heads(on, 0..count)?;
    head.choose_for_world(on, weights, &rows.input, pass, &slots.faults, count, false, world_size)?;
    head.pack(on, pass, &slots.faults, count, Suspects::All, early)?;
    Ok(())
}

/// Batched TP2 (`INNER = 1152`) prefill MoE W2 kernel launchers wrapping our compiled SM121a
/// `kernels/prefill` `down_32_by_64_1152` and `down_by_expert_1152` modules.
pub struct PagedPrefill1152;

impl PagedPrefill1152 {
    /// Minimum batched prefill row count where tiled `1152` prefill W2 beats decode `down_tiles_16_1152`.
    pub const MIN_BATCHED_ROWS: usize = 32;

    /// Launches `kernels.prefill.down_32_by_64_1152` for batched TP2 prefill (`count >= 32`,
    /// `inner == 1152`) directly against `MatrixSlots` GPU slabs and writes accumulated FP32 outputs
    /// into `rows.output[..count * HIDDEN]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_32_by_64_1152(
        on: On<'_>,
        pairs: &mut Pairs,
        w2_weights: &Table<Quad>,
        w2_scales: &Table<u8>,
        w2_rows: &Table<u32>,
        count: usize,
        blocks: usize,
        rows: &mut Rows,
    ) -> Result<()> {
        check!(count >= Self::MIN_BATCHED_ROWS, "down_32_by_64_1152 expects count >= {}", Self::MIN_BATCHED_ROWS);
        let On { kernels, stream, .. } = on;
        let all = count * PICKED;
        // Build 32-row tile list and clear `pairs.next[0]` atomically on GPU.
        let list = &kernels.prefill.lists;
        list.list_tiles_in_order(
            stream,
            &*kernels.one(1, 384, |shape| list.prepare_list_tiles_in_order(shape))?,
            &*stream.read(&pairs.starts, ..EXPERTS)?,
            &*stream.read(&pairs.starts, 1..)?,
            &*stream.read(&pairs.actives, ..)?,
            &mut *stream.write(&mut pairs.tile_expert, ..)?,
            &mut *stream.write(&mut pairs.tile_first, ..)?,
            &mut *stream.write(&mut pairs.tiles, ..)?,
            &mut *stream.write(&mut pairs.next, ..32)?,
            32,
        )?;
        let shared_bytes = count * HIDDEN * size_of::<f32>();
        let scratch_start = rows.output.len() / HIDDEN * HIDDEN * size_of::<f32>();
        let program = &kernels.prefill.down_32_by_64_1152;
        let ([outside], [band]) =
            stream.parts(&mut rows.shared, [0..shared_bytes], [scratch_start..scratch_start + shared_bytes])?;
        program.down_32_by_64_1152(
            stream,
            &*kernels.one(blocks.max(1), 128, |shape| program.prepare_down_32_by_64_1152(shape))?,
            &*stream.read(&pairs.codes, ..all * TP2_INNER)?.of()?,
            &*stream.read(&pairs.scales, ..all * TP2_INNER / SCALED)?.of()?,
            &*stream.read(&pairs.rows, ..all)?,
            &*stream.read(&pairs.slots, ..all)?,
            &*stream.read(&pairs.starts, ..)?,
            &*stream.read(&pairs.active, ..)?,
            &*stream.read(&pairs.tile_expert, ..TILES)?,
            &*stream.read(&pairs.tile_first, ..TILES)?,
            &*stream.read(&pairs.tiles, ..)?,
            &*stream.places(w2_weights)?,
            &*stream.places(w2_scales)?,
            &*stream.places(w2_rows)?,
            &*outside.of()?,
            false,
            &mut *band.of()?,
            &*stream.write(&mut pairs.turns, ..count * (HIDDEN / PREFILL_W2_TILE_COLS))?.shared()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            &*stream.write(&mut pairs.next, ..1)?.shared()?,
            HIDDEN as u32,
            0,
            HIDDEN as u32,
            [count as u32, 0, 0, 0, 0],
            &*stream.nothing()?,
            0,
            &mut *stream.nothing_mut()?,
            count as u32,
            false,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &*stream.nothing()?,
        )?;
        Ok(())
    }

    /// Launches `kernels.prefill.down_by_expert_1152` (expert-major resident W2 with 96,848 B shared
    /// memory, `CHUNKS = 2` for `INNER = 1152`) directly against `MatrixSlots` GPU slabs.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_by_expert_1152(
        on: On<'_>,
        pairs: &mut Pairs,
        w2_weights: &Table<Quad>,
        w2_scales: &Table<u8>,
        w2_rows: &Table<u32>,
        count: usize,
        blocks: usize,
        rows: &mut Rows,
    ) -> Result<()> {
        check!(count >= Self::MIN_BATCHED_ROWS, "down_by_expert_1152 expects count >= {}", Self::MIN_BATCHED_ROWS);
        let On { kernels, stream, .. } = on;
        let all = count * PICKED;
        stream.fill(&mut pairs.next, ..1, 0)?;
        let shared_bytes = count * HIDDEN * size_of::<f32>();
        let scratch_start = rows.output.len() / HIDDEN * HIDDEN * size_of::<f32>();
        let tiles = (HIDDEN / PREFILL_W2_TILE_COLS) as u32;
        let program = &kernels.prefill.down_by_expert_1152;
        let ([outside], [band]) =
            stream.parts(&mut rows.shared, [0..shared_bytes], [scratch_start..scratch_start + shared_bytes])?;
        program.down_by_expert_1152(
            stream,
            &*kernels.one_sharing(blocks.max(1), 512, 96848, |shape| program.prepare_down_by_expert_1152(shape))?,
            &*stream.read(&pairs.codes, ..all * TP2_INNER)?.of()?,
            &*stream.read(&pairs.scales, ..all * TP2_INNER / SCALED)?.of()?,
            &*stream.read(&pairs.rows, ..all)?,
            &*stream.read(&pairs.slots, ..all)?,
            &*stream.read(&pairs.starts, ..)?,
            &*stream.nothing()?,
            &*stream.read(&pairs.active, ..)?,
            0,
            &*stream.places(w2_weights)?,
            &*stream.places(w2_scales)?,
            &*stream.places(w2_rows)?,
            &*outside.of()?,
            &mut *band.of()?,
            &*stream.write(&mut pairs.turns, ..count * (HIDDEN / PREFILL_W2_TILE_COLS))?.shared()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            &*stream.write(&mut pairs.next, ..1)?.shared()?,
            &*stream.nothing()?,
            0,
            [count as u32, 0, 0, 0, 0],
            0,
            &mut *stream.nothing_mut()?,
            0,
            tiles,
            HIDDEN as u32,
            0,
            false,
            false,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_decode_support_bounds() {
        assert!(PagedDecode::supports(Kind::Decode, 1, 0, LAYERS));
        assert!(PagedDecode::supports(Kind::Decode, 8, 0, LAYERS));
        assert!(PagedDecode::supports(Kind::Decode, MAX_FAST_DECODE_ROWS, 0, LAYERS));
        assert!(!PagedDecode::supports(Kind::Decode, 0, 0, LAYERS));
        assert!(!PagedDecode::supports(Kind::Decode, MAX_FAST_DECODE_ROWS + 1, 0, LAYERS));
        assert!(!PagedDecode::supports(Kind::PromptEnd, 1, 0, LAYERS));
        assert!(!PagedDecode::supports(Kind::Decode, 1, 0, LAYERS - 1));
    }
}
