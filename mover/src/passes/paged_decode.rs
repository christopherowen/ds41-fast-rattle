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

use super::draft_head::DraftHead;
use super::graphs::{GraphGate, Graphs, Key};
use super::head::{Head, Suspects, head_rows_for_world};
use super::states;
use crate::check;
use crate::device::{Device, Event};
use crate::drafter::{Drafter, PldSpecController};
use crate::engram::Engram;
use crate::error::Result;
use crate::kernels::{Kernels, On};
use crate::layers::ahead;
use crate::layers::attention::Attention;
use crate::layers::experts::{PagedResident, packed_sp};
use crate::layers::mixes::Half;
use crate::layers::plan::{self, Form, TRIMS};
use crate::layers::{EPSILON, Rows};
use crate::long::experts::{PICKED, Pairs, TILES};
use crate::memory::{Read, Table, Write};
use crate::model::{ENGRAM_LAYERS, EXPERTS, HIDDEN, LAYERS, SCALED, WINDOW};
use crate::orders::{Asked, Drafting, Sample};
use crate::pass::{Part, Pass};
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
/// Maximum concurrent decode slots targeted in the fast 48-row CUDA-graph regime (`C = 1..=8`).
pub const MAX_FAST_DECODE_SLOTS: usize = 8;
/// Maximum decode rows supported by `Attention::run_few_for_world` packed `wo_b` (`8 * 6 = 48`).
pub const MAX_FAST_DECODE_ROWS: usize = 48;
/// Primary and all sibling rows together for one C1 verification.
pub const MAX_C1_TREE_ROWS: usize = 16;
/// TP2 MoE inner width per rank (`2304 / 2`).
pub const TP2_INNER: usize = 1152;
/// Prefill tile width for `down_32_by_64_1152` and `down_by_expert_1152`.
const PREFILL_W2_TILE_COLS: usize = 64;

/// Stateful fast decode runner for `PagedLoaded` holding the CUDA graph cache across passes.
#[derive(Default)]
pub struct PagedDecode {
    graphs: Graphs,
    pub(crate) probe: Option<crate::digests::DecodeProbe>,
    /// Event recorded right after `head.send` so speculative `Drafter::stage_for_world` runs on GPU
    /// overlapped with host winner reduction & verification (matching TP4 `passes/decode.rs`).
    ended: Option<Event>,
}

impl PagedDecode {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true if a `Kind::Decode` pass can use the fast `Form::Few` + CUDA-graph path.
    pub fn supports(kind: Kind, rows: usize, from: usize, to: usize) -> bool {
        kind == Kind::Decode && (1..=MAX_FAST_DECODE_ROWS).contains(&rows) && from == 0 && to == LAYERS
    }

    /// Returns true if a concurrent multi-slot decode batch (`C = 1..=8` slots, up to `8 × 6 = 48`
    /// verify rows) fits cleanly inside the fast `Form::Few` + captured CUDA-graph regime.
    pub fn supports_batch(kind: Kind, active_slots: usize, rows: usize, from: usize, to: usize) -> bool {
        (1..=MAX_FAST_DECODE_SLOTS).contains(&active_slots) && rows >= active_slots && Self::supports(kind, rows, from, to)
    }

    /// Number of captured decode segment graphs currently cached.
    pub fn graph_cache_len(&self) -> usize {
        self.graphs.len()
    }

    /// `(cached_entries, replays, captures, eager_runs)` for decode CUDA graphs.
    pub fn graph_stats(&self) -> (usize, u64, u64, u64) {
        self.graphs.stats()
    }

    /// Runs a full 40-layer `Kind::Decode` pass through the fast `Form::Few` path without drafter overlap.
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
        self.run_decode_with_drafter(on, resident, slots, pass, rows, attention, engram, head, None, None, work)
    }

    /// Runs a full 40-layer `Kind::Decode` pass through the fast `Form::Few` path:
    /// - 3 CUDA-graph segments (`[0, 1, 14]`) gated by `GraphGate::from_contracts(ring, resident)`
    ///   (captures & replays with zero host sync when `all_resident_hit || gpu_doorbell_cold`;
    ///   executes eagerly without evicting captured hot graphs on host cold misses).
    /// - `Attention::run_few_for_world`: local fused `project_twice_narrow` Q+KV + sharded 32-head
    ///   `queries_few` / `attend_few` / `join` + packed `wo_b` direct-MR ring send -> `rows.sum`.
    /// - `PagedResident::run_layer`: in-place GPU-resident LRU MoE + TP2 all-reduce.
    /// - Overlaps `Drafter::stage_for_world` on GPU behind `head.send` + `gather_host` via `ended`
    ///   event (`device.reach(&ended)`, matching TP4 `passes/decode.rs`), eliminating ~1.5-2.5 ms/step
    ///   of serialized staging latency on every speculative decode step.
    /// - Canonical cross-rank winner selection via `head::best_by_host_for_world` (or local on TP1).
    #[allow(clippy::too_many_arguments)]
    pub fn run_decode_with_drafter(
        &mut self,
        on: On<'_>,
        resident: &mut PagedResident,
        slots: &mut Slots,
        pass: &mut Pass,
        rows: &mut Rows,
        attention: &mut Attention,
        engram: &mut Engram,
        head: &mut Head,
        drafter: Option<&mut Drafter>,
        device: Option<&Device>,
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
        resident.weights().embed.stage(on, pass.rows(), |ids| {
            ids.copy_from_slice(&pass.embedding_ids()?);
            Ok(())
        })?;
        resident.before_pass(m as u32, false, false)?;
        let paging_elig = resident.graph_eligibility(all_resident_hit);
        let gate = GraphGate::from_contracts(&on.ring.capabilities(), &paging_elig);

        let mut halves = plan::plan_for_world(world_size, Kind::Decode, m, None)?;
        let engram_active = engram.is_present();
        if engram_active {
            engram.begin(on, take(&mut slots.fours), Form::Few, None)?;
        } else {
            slots.fours.clear();
            // Without live Engram tables at layers 1 and 14, keep `goes_on = true` across 0->1 and
            // 13->14 so all 40 layers fuse into ONE single CUDA graph with 80/80 unbroken PDL!
            for &eng_layer in &ENGRAM_LAYERS {
                if eng_layer > 0 && eng_layer < halves.len() {
                    halves[eng_layer - 1].goes_on = true;
                    halves[eng_layer].starts = false;
                }
            }
        }
        if world_size > 1 {
            on.ring.check()?;
        }

        let rank = resident.weights().rank;
        let trace = crate::decode_timing::Trace::begin(on.kernels, on.stream, world_size == 2, 0)?;
        let captures = self.graphs.stats().2;
        let wait_l2pf = world_size > 1 && ring_wait_l2pf_enabled();
        let segments: &[(usize, usize)] = if engram_active {
            &[(FIRST[0], FIRST[1]), (FIRST[1], FIRST[2]), (FIRST[2], LAYERS)]
        } else {
            &[(0, LAYERS)]
        };
        for &(first, end) in segments {
            if engram_active {
                engram.bring(on, first, resident.weights())?;
                if first != 0 {
                    let label = if first == FIRST[1] { "engram_gap_l1" } else { "engram_gap_l14" };
                    crate::decode_timing::mark(on.kernels, on.stream, first, label)?;
                }
            }
            let (alike_key, engram_way) = if engram_active {
                (pass.alike()?.of_layers(first), engram.way(first))
            } else {
                // Single 40-layer unified graph: keep full un-masked `Alike` across all 40 layers
                // and distinct `engram = 2` so its key never aliases 3-segment Engram graphs.
                (pass.alike()?.clone(), 2)
            };
            let key = Key { first, alike: alike_key, engram: engram_way, chooses: end == LAYERS };
            self.graphs.run_gated(on.stream, key, gate, || {
                if first == 0 {
                    super::embed_into(on, resident.weights(), pass, rows, attention)?;
                    if let Some(probe) = &mut self.probe {
                        probe.save(on, 0, rows, m)?;
                    }
                    crate::decode_timing::mark(on.kernels, on.stream, 0, "embed")?;
                }
                for half in &halves[first..end] {
                    states::keep_means(on, *half, 0, rank, rows, pass, slots)?;
                    {
                        let weights = resident.weights();
                        let layer = &weights.layers[half.layer];
                        if engram_active && layer.engram.is_some() {
                            engram.run(on, *half, weights, pass.images(), rows)?;
                            let label = if half.layer == FIRST[1] { "engram_l1" } else { "engram_l14" };
                            crate::decode_timing::mark(on.kernels, on.stream, half.layer, label)?;
                        }
                        if half.starts {
                            rows.start_few(on, &layer.attention_mix, m)?;
                        }
                        let sent = attention.run_few_for_world(on, *half, weights, slots, pass, rows)?;
                        crate::decode_timing::mark(on.kernels, on.stream, half.layer, "attn")?;
                        // `run_few_for_world` placed `wo_b` directly into the RDMA TX slab (`Sent::Placed`) and
                        // launched `rows.share_beside(..., Half::Attention, ...)` recording `mixed[Attention]`.
                        // On multi-rank (`W in {2, 3, 4}`), arm L2 weight prefetch for `forward.gate + shared.w1`
                        // during the RoCE wait, then fuse wait + canonical rank sum + 4-stream mHC + RMSNorm +
                        // NVFP4 quantize via `rows.sum_and_go_on`, skipping 40 full-hidden HBM round-trips.
                        if world_size > 1 {
                            if wait_l2pf {
                                ahead::before_forward(on, layer, m)?;
                            }
                            rows.sum_and_go_on(on, &layer.forward_mix, Half::Attention, m, sent)?;
                        } else {
                            rows.sum(on, Half::Attention, m, sent)?;
                            rows.go_on(on, &layer.forward_mix, m, true)?;
                        }
                        rows.share_beside(on, &layer.forward_mix, Half::Forward, false, m)?;
                        crate::decode_timing::mark(on.kernels, on.stream, half.layer, "attn_mix")?;
                    }
                    if world_size > 1 && half.goes_on {
                        if let Some(sent) =
                            resident.run_layer_sent(on, *half, pass.images(), rows, all_resident_hit)?
                        {
                            let weights = resident.weights();
                            if wait_l2pf {
                                ahead::before_next_for_world(on, weights, half.layer + 1, m, engram_active)?;
                            }
                            let next = &weights.layers[half.layer + 1];
                            rows.sum_and_go_on(on, &next.attention_mix, Half::Forward, m, sent)?;
                        } else {
                            if wait_l2pf {
                                ahead::before_next_for_world(on, resident.weights(), half.layer + 1, m, engram_active)?;
                            }
                            rows.sum_and_share(on, None, m, None)?;
                            on.stream.wait_for(&rows.mixed[Half::Forward as usize])?;
                            let next = &resident.weights().layers[half.layer + 1];
                            rows.go_on(on, &next.attention_mix, m, true)?;
                        }
                    } else {
                        if wait_l2pf {
                            ahead::before_next_for_world(on, resident.weights(), half.layer + 1, m, engram_active)?;
                        }
                        resident.run_layer(on, *half, pass.images(), rows, all_resident_hit)?;
                        on.stream.wait_for(&rows.mixed[Half::Forward as usize])?;
                        if half.goes_on {
                            let next = &resident.weights().layers[half.layer + 1];
                            rows.go_on(on, &next.attention_mix, m, true)?;
                        } else {
                            rows.update(on, 0, m)?;
                        }
                    }
                    rows.show(on, half, rank)?;
                    if let Some(probe) = &mut self.probe {
                        probe.save(on, half.layer + 1, rows, m)?;
                    }
                    crate::decode_timing::mark(on.kernels, on.stream, half.layer, "moe_mix")?;
                }
                if end == LAYERS {
                    choose_paged_for_world(on, resident.weights(), slots, pass, rows, head, world_size)?;
                    crate::decode_timing::mark(on.kernels, on.stream, LAYERS, "lm_head")?;
                }
                on.side.end_aux()?;
                on.side.wait_for_aux(on.stream)?;
                if world_size > 1 {
                    on.ring.wait_for_reads(on.stream)?;
                }
                crate::decode_timing::mark(on.kernels, on.stream, end - 1, "join")?;
                Ok(())
            })?;
            let label = match first {
                0 => "segment_first",
                1 => "segment_l1",
                _ => "segment_l14",
            };
            crate::decode_timing::segment(on.stream, first, label)?;
        }

        let sure = work.parts.iter().all(|part| part.len() == 1);
        if sure && m <= WINDOW {
            if let Some(d) = drafter {
                d.seed_for_world(on, resident.weights(), slots, rows, attention, work)?;
            }
            head.send(on, m)?;
            crate::decode_timing::mark(on.kernels, on.stream, LAYERS, "send_seed")?;
            on.stream.finish()?;
        } else if !sure && m <= 64 {
            head.send(on, m)?;
            crate::decode_timing::mark(on.kernels, on.stream, LAYERS, "send_seed")?;
            if let Some(d) = drafter {
                if let Some(dev) = device {
                    if self.ended.is_none() {
                        self.ended = Some(dev.event("ev_paged_decode_ended")?);
                    }
                    let ended = self.ended.as_ref().unwrap();
                    on.stream.record(ended)?;
                    d.stage_for_world(on, resident.weights(), slots, pass, rows, attention, work)?;
                    dev.reach(ended)?;
                } else {
                    d.stage_for_world(on, resident.weights(), slots, pass, rows, attention, work)?;
                    on.stream.finish()?;
                }
            } else {
                on.stream.finish()?;
            }
        } else {
            head.send(on, m)?;
            crate::decode_timing::mark(on.kernels, on.stream, LAYERS, "send_seed")?;
            on.stream.finish()?;
        }
        if world_size > 1 {
            on.ring.check()?;
        }
        trace.report(rank, "verify", m, self.graphs.stats().2 - captures, Some(resident));
        // Note: `engram.begin(..., Form::Few, None)` does not populate `engram.many` (`engram.rs:161-166`),
        // so `Form::Few` decode passes never call `engram.end()` (matching `passes/decode.rs`).
        // When `head_gpu_reduce_enabled()` is on (default), `choose_paged_for_world` already ran GPU
        // `gather_for_world` + canonical `best_of_ranks` inside the captured CUDA graph, so `head.sent(m)`
        // already holds the exact global winners with zero synchronous TCP `gather_host` RTT.
        if world_size == 1 || head_gpu_reduce_enabled() {
            return head.sent(m);
        }
        let mut wanted = Vec::with_capacity(m);
        for part in &work.parts {
            for offset in 0..part.len() {
                wanted.push((part.slot as usize, part.from + offset as u32));
            }
        }
        super::by_host_for_world(on, resident.weights(), slots, head, &wanted, &[], world_size)
    }
}

/// Batched chunked prefill driver for `PagedResident` (`TP1`–`TP4`) with:
/// - `DS41_PREFILL_EVEN_ROWS` chunk splitting (`partition_prompt_chunks`, e.g. 24K -> 12K + 12K),
/// - `DS41_CED_TAIL_ROWS` automatic unread-tail trimming in layers `20..40`,
/// - `TRIMS` (layer 20) KV compression (including multi-chunk `halves.len() == TRIMS` guard),
/// - DSpark 128-row window seeding (`states::keep_means` + `Drafter::seed_prompts_for_world`)
///   so decode step 0 can immediately launch neural DSpark `K=1..5` + PLD `K=8` drafting!
pub struct PagedPrefill;

/// Only the collectives may include padding. Attention, Engram, routing, KV
/// and the draft seed must see exactly the caller's original rows. Above
/// 2048, Engram blocks already end on quarter boundaries on both ranks.
fn unaligned_sp_wire(
    enabled: bool, world: usize, count: usize, inline: Option<u32>, images: bool,
) -> Option<usize> {
    if !enabled || world != 2 || !(2049..=16_384).contains(&count) || count.is_multiple_of(4)
        || images || !inline.is_some_and(|start| start.is_multiple_of(2))
    {
        return None;
    }
    Some(2 * plan::sp_stride_for_world(2, count))
}

fn unaligned_sp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41_TP2_UNALIGNED_SP").as_deref() == Ok("1"))
}

/// All ranks must choose the same host exchanges and GPU collectives. Keep
/// this separate from the paging policy, which is checked after this frame.
#[derive(Clone, Copy)]
struct Tp2PrefillModes {
    attention: bool,
    full: bool,
    uneven: bool,
    ping_pong: bool,
    layer_major: bool,
    one_w2: bool,
    engram: bool,
    raw_wob_only: bool,
    engram_batch: bool,
    packed: bool,
}

impl Tp2PrefillModes {
    fn frame(self, limit: u32) -> [u8; 8] {
        let direct = self.one_w2 && (self.full || self.layer_major) && limit >= 12_288;
        let flags = u32::from(self.attention)
            | (u32::from(self.full) << 1)
            | (u32::from(self.full && self.uneven && limit > 2048) << 2)
            | (u32::from(self.full && self.ping_pong) << 3)
            | (u32::from(self.layer_major) << 4)
            | (u32::from(direct) << 5)
            | (u32::from(self.engram) << 6)
            | (u32::from(self.raw_wob_only) << 7)
            | (u32::from(self.engram && self.engram_batch) << 8)
            | (u32::from(self.packed && (self.full || self.layer_major) && limit >= packed_sp::MIN as u32) << 9);
        (u64::from(limit) | (u64::from(flags) << 32)).to_le_bytes()
    }
}

impl PagedPrefill {
    pub(crate) fn tp2_startup_frame(
        limit: u32,
        one_w2: bool,
        engram: bool,
        raw_wob_only: bool,
        engram_batch: bool,
    ) -> [u8; 8] {
        Tp2PrefillModes {
            attention: tp2_sp_prefill_enabled(),
            full: full_sp_prefill_enabled(),
            uneven: unaligned_sp_enabled(),
            ping_pong: tp2_pingpong_prefill_enabled(),
            layer_major: tp2_layer_major_prefill_enabled(),
            one_w2,
            engram,
            raw_wob_only,
            engram_batch,
            packed: packed_sp::enabled(),
        }
        .frame(limit)
    }

    /// Plans even-balanced prompt chunks (`DS41_PREFILL_EVEN_ROWS = 10_240` on TP2/TP3/TP4).
    pub fn plan_chunks(
        world_size: u8,
        total_tokens: u32,
        max_chunk: u32,
    ) -> Result<Vec<mover_exec::prefill::ChunkSpan>> {
        let even_rows = if world_size >= 2 { 10_240 } else { 0 };
        mover_exec::prefill::partition_prompt_chunks(total_tokens, max_chunk, even_rows)
            .map_err(|e| crate::error::Error(e.0))
    }

    /// Whether 2×16K `L0..L19` Layer-Major Prefill (`DS41_TP2_PREFILL_LAYER_MAJOR=1`) is opted in.
    pub fn layer_major_enabled() -> bool {
        tp2_layer_major_prefill_enabled()
    }

    /// Runs a contiguous 2-chunk TP2 prompt pair `(work0, asked0)` + `(work1, asked1)` in lockstep
    /// **Layer-Major** order across `L0..L19`:
    /// - **Zero extra `streams` / `weighed` VRAM (`0 MiB`):** Chunk 0 lives in this rank's `sp_own` half
    ///   of `rows.streams` (`320 MiB`) while Chunk 1 lives in the idle peer half `(1 - rank) * sp_own_len..`
    ///   (`320 MiB`), with `0` per-layer `streams` copies!
    /// - **Only `16.06 MiB` transient `found` + `chosen` backup** (`O(1)` pointer swap across layers `2..19`,
    ///   freed immediately at Layer 19 exit before `L20..L39` or decode).
    /// - **Strict 0-ULP causality:** For each layer `l ∈ 0..20`, Chunk 0 Attention writes `slots.ring[l]`
    ///   (SWA-128 tail) and `slots.entries` (`l ∈ {2, 8, 14}`) BEFORE Chunk 1 Attention reads them, and
    ///   Chunk 0 `MoE(l)` stages Layer `l` cold experts ONCE before Chunk 1 `MoE(l)` runs on the same layer.
    /// - At Layer 19 exit (`TRIMS = 20`), compresses Chunk 0 L20 KV, drops Chunk 0 (`after0 >= 2541`),
    ///   moves Chunk 1's `sp_own` into place (1× `320 MiB` D2D), and finishes Chunk 1 `L20..L39` + `head`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_layer_major_pair(
        device: &Device,
        on: On<'_>,
        resident: &mut PagedResident,
        slots: &mut Slots,
        pass0: &mut Pass,
        rows: &mut Rows,
        attention: &mut Attention,
        engram: &mut Engram,
        head: &mut Head,
        mut drafter: Option<&mut Drafter>,
        work0: &Work,
        asked0: &[Asked],
        work1: &Work,
        asked1: &[Asked],
        as_shown: bool,
    ) -> Result<Vec<Candidate>> {
        let world_size = on.ring.world_size() as usize;
        check!(world_size == 2, "run_prefill_layer_major_pair requires TP2 (got world_size={world_size})");
        let (kind0, kind1) = (work0.kind()?, work1.kind()?);
        check!(kind0 == Kind::Prompt, "layer-major Chunk 0 must be Kind::Prompt, got {kind0:?}");
        check!(matches!(kind1, Kind::Prompt | Kind::PromptEnd), "layer-major Chunk 1 invalid kind {kind1:?}");
        check!(work0.parts.len() == 1 && work1.parts.len() == 1, "layer-major requires single-prompt chunks");
        check!(asked0.len() == 1 && asked1.len() == 1, "layer-major requires 1 Asked per chunk");
        let (rows0, rows1) = (work0.rows(), work1.rows());
        check!(
            rows0 == rows1 && rows0.is_multiple_of(4),
            "layer-major requires equal chunks with even per-rank strides ({rows0} vs {rows1})"
        );
        check!(
            work0.parts[0].slot == work1.parts[0].slot
                && work0.parts[0].from + rows0 as u32 == work1.parts[0].from,
            "layer-major chunks must be contiguous on the same slot"
        );
        check!(
            (work0.from, work0.to) == (0, LAYERS as u32) && (work1.from, work1.to) == (0, LAYERS as u32),
            "layer-major requires full 0..{LAYERS} layers"
        );

        let after0 = (asked0[0].prompt as usize).saturating_sub(work0.parts[0].from as usize + rows0);
        let after1 = (asked1[0].prompt as usize).saturating_sub(work1.parts[0].from as usize + rows1);
        let halves0 = plan::plan_for_world(1, kind0, rows0, Some(after0))?;
        let halves1 = plan::plan_for_world(1, kind1, rows1, Some(after1))?;
        check!(halves0.len() == TRIMS, "layer-major Chunk 0 must drop cleanly at TRIMS ({TRIMS}), got {}", halves0.len());

        const P21B_SPLIT_U16: usize = 24 * 4 * HIDDEN * 3;
        let sp_own_len = rows0 / 2;
        check!(
            attention.can_run_sp_to_output(world_size, rows0, rows)
                && 2 * sp_own_len * HIDDEN + P21B_SPLIT_U16 <= rows.next.len(),
            "layer-major requires full-SP geometry for {rows0} rows"
        );

        if let Some(d) = drafter.as_deref_mut() {
            d.catch_up_for_world(on, resident.weights(), slots, rows, attention)?;
        }

        // Save KV pages, advance slot tables, and capture Engram 4-grams in order (Chunk 0 -> Chunk 1).
        // `slots.send(work0)` writes `tables_here[same0..len0]` and `slots.send(work1)` writes disjoint
        // `tables_here[same1..len1]` (`same1 == len0`), while `pass0` & `pass1` own distinct pinned buffers.
        let mut pass1 = Pass::new(device, rows1)?;
        slots.save(on, work0)?;
        slots.send(on.stream, work0)?;
        let fours0 = take(&mut slots.fours);
        pass0.send(on.stream, work0, asked0, slots, Vec::new(), as_shown)?;
        pass0.send_marks(on.stream)?;

        slots.save(on, work1)?;
        slots.send(on.stream, work1)?;
        let fours1 = take(&mut slots.fours);
        pass1.send(on.stream, work1, asked1, slots, Vec::new(), as_shown)?;
        pass1.send_marks(on.stream)?;

        let rank = resident.weights().rank;
        let sp_own = rank * sp_own_len..(rank + 1) * sp_own_len;
        let c1_stream_own = (1 - rank) * sp_own_len..(2 - rank) * sp_own_len;

        // Logical order of the two input slices is independent of which
        // physical output half belongs to each chunk on this rank.
        resident.weights().embed.stage(on, 2 * sp_own_len, |ids| {
            let a = pass0.embedding_ids()?;
            let b = pass1.embedding_ids()?;
            crate::embed::paired(ids, &a, &b, sp_own.clone());
            Ok(())
        })?;
        let engram_active = engram.is_present();
        if engram_active {
            let mut combined = Vec::with_capacity(fours0.len() + fours1.len());
            combined.extend(fours0);
            combined.extend(fours1);
            engram.begin(on, combined, Form::Two, Some(rows0))?;
        }

        let all_resident_hit = resident.all_resident();
        resident.before_prefill(rows0 as u32, &halves1, true)?;
        resident.prefill_mark(on, 0, "start");

        // Embed ONLY each chunk's `sp_own` rows directly into disjoint halves of `rows.streams`
        // (`0 MiB` extra `streams` VRAM, `0` copies!).
        {
            let weights = resident.weights();
            let source = weights.embed.source();
            let mut embed_slice = |pass: &Pass, offset: usize, stream_own: std::ops::Range<usize>| -> Result<()> {
                let program = &on.kernels.core.small;
                program.embed_tokens(
                    on.stream,
                    &*on.kernels.two([4 * HIDDEN / 256, sp_own.len()], [256, 1], |shape| {
                        program.prepare_embed_tokens(shape)
                    })?,
                    &*source.ids(on.stream, pass.read_rows(on.stream, Part::Tokens, sp_own.clone())?, offset)?,
                    &*on.stream.nothing()?,
                    &*source.table(on.stream)?,
                    &mut *on.stream.write(&mut rows.streams, stream_own.start * 4 * HIDDEN..stream_own.end * 4 * HIDDEN)?,
                    &mut *on.stream.write(&mut rows.weighed, stream_own.start * 4..stream_own.end * 4)?,
                    &mut *on.stream.write(&mut attention.chosen, sp_own.clone())?,
                    &mut *on.stream.write(&mut attention.candidates, sp_own.clone())?,
                    source.vocabulary(),
                )?;
                Ok(())
            };
            embed_slice(pass0, 0, sp_own.clone())?;
            embed_slice(&pass1, sp_own_len, c1_stream_own.clone())?;
        }

        let mut attn_c1 = attention.new_layer_major_state(device)?;
        let own_elems = sp_own_len * HIDDEN;
        let attended_range = 0..own_elems;
        let made_range = own_elems..2 * own_elems;
        let split_range = 2 * own_elems..2 * own_elems + P21B_SPLIT_U16;
        let attn_shares = 0..sp_own_len * 4;
        let ffn_shares = sp_own_len * 4..2 * sp_own_len * 4;
        let attn_crossed = 0..sp_own_len * 16;
        let ffn_crossed = sp_own_len * 16..2 * sp_own_len * 16;
        let c1_engram_delta = c1_stream_own.start as isize - (rows0 + sp_own.start) as isize;
        let top = halves1.last().filter(|half| half.layer + 1 == LAYERS);
        let tail = top.map_or(0, |half| half.rows().min(WINDOW));

        // Lockstep Layer-Major loop across `L0..L19`: Chunk 0 then Chunk 1 on each layer `l`.
        for l in 0..TRIMS {
            let (half0, half1) = (halves0[l], halves1[l]);
            for (is_c1, half, pass_cur, stream_own) in [
                (false, half0, &mut *pass0, sp_own.clone()),
                (true, half1, &mut pass1, c1_stream_own.clone()),
            ] {
                if is_c1 {
                    attention.swap_layer_major_state(&mut attn_c1);
                    states::keep_means(on, half, tail, rank, rows, pass_cur, slots)?;
                }
                // C1's streams live in the peer half, but its FFN input and
                // the outbound packet are always in this rank's logical half.
                let packet = packed_sp::Layout::select(
                    packed_sp::enabled(),
                    world_size,
                    rank,
                    l,
                    rows0,
                    half.alone && pass_cur.images().is_none(),
                    rows.shared.len(),
                );
                {
                    let weights = resident.weights();
                    let layer = &weights.layers[l];
                    if engram_active && layer.engram.is_some() {
                        if !is_c1 {
                            engram.add_with_stream_delta(on, l, weights, None, rows, 0..rows0, 0)?;
                        } else {
                            engram.add_with_stream_delta(
                                on,
                                l,
                                weights,
                                None,
                                rows,
                                rows0..rows0 + rows1,
                                c1_engram_delta,
                            )?;
                        }
                    }
                    let whole = layer.chooser.is_some() || layer.compressor.is_some();
                    p21b_split_mix(on, &layer.attention_mix, &mut rows.next, split_range.clone())?;
                    p21b_start_layer_at(
                        on,
                        &layer.attention_mix,
                        rows,
                        stream_own.clone(),
                        sp_own.clone(),
                        split_range.clone(),
                        attn_shares.clone(),
                        attn_crossed.clone(),
                        whole,
                    )?;
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run_sp_local_bf16(on, half, weights, slots, pass_cur, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                    p21b_split_mix(on, &layer.forward_mix, &mut rows.next, split_range.clone())?;
                    p21b_between_halves_at(
                        on,
                        &layer.forward_mix,
                        rows,
                        stream_own.clone(),
                        sp_own.clone(),
                        attended_range.clone(),
                        split_range.clone(),
                        attn_shares.clone(),
                        ffn_shares.clone(),
                        attn_crossed.clone(),
                        ffn_crossed.clone(),
                        packet,
                    )?;
                    if packet.is_none() {
                        gather_ffn_bf16(on, rows, rows0, rows0)?;
                    }
                }
                if !resident.run_layer_sp_packet(
                    on,
                    half,
                    pass_cur.images(),
                    rows,
                    all_resident_hit,
                    made_range.clone(),
                    false,
                    packet,
                )? {
                    let sums = on.stream.read(&rows.output, ..rows0 * HIDDEN)?;
                    let mut own_bf16 = on.stream.write(&mut rows.next, made_range.clone())?;
                    on.ring.sum_to_owners(on.stream, &sums, &mut own_bf16)?;
                }
                p21b_update_twice(
                    on,
                    rows,
                    stream_own,
                    attended_range.clone(),
                    made_range.clone(),
                    attn_shares.clone(),
                    ffn_shares.clone(),
                    attn_crossed.clone(),
                    ffn_crossed.clone(),
                )?;
                if is_c1 {
                    attention.swap_layer_major_state(&mut attn_c1);
                }
            }
        }

        // Layer 19 exit: compress Chunk 0 L20 KV (`attn_c1` stays alive until `on.stream.finish()` on return
        // so queued Layer 19 Chunk 1 Attention never sees freed `found`/`chosen` buffers!).
        {
            let weights = resident.weights();
            states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, sp_own.clone(), sp_own.start, false)?;
            on.ring.gather(on.stream, &mut on.stream.write(&mut rows.input, ..rows0 * HIDDEN)?.of()?)?;
            attention.compress(on, 0..rows0, Form::Many, weights, slots, pass0, rows)?;
        }

        // Move Chunk 1's `sp_own` from the peer half into `sp_own` ONCE (`320 MiB` D2D = `~1.1 ms`).
        {
            let ([src], [dst]) = on.stream.parts(
                &mut rows.streams,
                [c1_stream_own.start * 4 * HIDDEN..c1_stream_own.end * 4 * HIDDEN],
                [sp_own.start * 4 * HIDDEN..sp_own.end * 4 * HIDDEN],
            )?;
            on.stream.copy(dst, src)?;
            let ([w_src], [w_dst]) = on.stream.parts(
                &mut rows.weighed,
                [c1_stream_own.start * 4..c1_stream_own.end * 4],
                [sp_own.start * 4..sp_own.end * 4],
            )?;
            on.stream.copy(w_dst, w_src)?;
        }

        if halves1.len() == TRIMS {
            resident.finish_prefill_chunk(on)?;
            let weights = resident.weights();
            states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, sp_own.clone(), sp_own.start, false)?;
            on.ring.gather(on.stream, &mut on.stream.write(&mut rows.input, ..rows1 * HIDDEN)?.of()?)?;
            attention.compress(on, 0..rows1, Form::Many, weights, slots, &mut pass1, rows)?;
            on.side.join(on.stream)?;
            resident.prefill_mark(on, LAYERS, "finish");
            on.stream.finish()?;
            resident.report_prefill();
            on.ring.check()?;
            resident.check_packed_rows()?;
            if engram_active {
                engram.end()?;
            }
            return Ok(Vec::new());
        }

        // Chunk 1 continues into `L20..L39` CED tail: gather replicated `streams` + `weighed` once.
        on.ring.gather(on.stream, &mut on.stream.write(&mut rows.streams, ..rows1 * 4 * HIDDEN)?.of()?)?;
        on.ring.gather(on.stream, &mut on.stream.write(&mut rows.weighed, ..rows1 * 4)?.of()?)?;
        let sp_upper_ok = halves1.last().is_some_and(|h| h.from == 0 && h.first == 0 && h.kept() == h.rows());

        for half in &halves1[TRIMS..] {
            let before = halves1[half.layer - 1];
            if half.layer == TRIMS {
                let weights = resident.weights();
                let own = before.from..before.end;
                states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, own.clone(), own.start, false)?;
                attention.compress(on, own, Form::Many, weights, slots, &mut pass1, rows)?;
            }
            pass1.leave_out(on, before.from, half.from)?;
            states::keep_means(on, *half, tail, rank, rows, &mut pass1, slots)?;
            let (number, count, kept) = (half.layer, half.rows(), half.kept());
            let parted = half.is_parted();
            {
                let weights = resident.weights();
                let layer = &weights.layers[number];
                let use_sp_attn = tp2_sp_prefill_enabled()
                    && ((sp_upper_ok
                        && half.from == 0
                        && half.first == 0
                        && kept == count
                        && attention.can_run_sp_to_output(world_size, count, rows))
                        || attention.can_run_sp_ced_to_output(world_size, half, rows));
                let whole = layer.chooser.is_some() || (use_sp_attn && layer.compressor.is_some());
                if half.starts && parted {
                    rows.start(on, &layer.attention_mix, count, whole)?;
                } else if half.starts {
                    rows.start_wide(on, &layer.attention_mix, half.from, count, whole)?;
                }
                if rows.projected && kept > 0 {
                    rows.balance(on, &layer.attention_mix, half.first - half.from, 0, kept, false)?;
                } else if !parted && kept > 0 {
                    rows.share(on, &layer.attention_mix, count, kept)?;
                }
                if use_sp_attn {
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run_sp_to_output(on, *half, weights, slots, &mut pass1, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                } else {
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run(on, *half, weights, slots, &mut pass1, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                }
                if kept == 0 {
                    continue;
                }
                if parted {
                    rows.go_on(on, &layer.forward_mix, count, true)?;
                } else {
                    rows.go_on_wide(on, &layer.forward_mix, half.first, 0, kept, true)?;
                    rows.balance(on, &layer.forward_mix, 0, half.first, kept, false)?;
                }
            }
            resident.run_layer(on, *half, pass1.images(), rows, all_resident_hit)?;
            if !half.goes_on {
                rows.update(on, half.first, kept)?;
            } else {
                let next = &resident.weights().layers[number + 1];
                let next_half = halves1.get(number + 1);
                let next_sp = tp2_sp_prefill_enabled()
                    && ((sp_upper_ok
                        && half.from == 0
                        && half.first == 0
                        && kept == count
                        && attention.can_run_sp_to_output(world_size, count, rows))
                        || next_half.is_some_and(|nh| attention.can_run_sp_ced_to_output(world_size, nh, rows)));
                let whole_next = next.chooser.is_some() || (next_sp && next.compressor.is_some());
                if parted {
                    rows.go_on(on, &next.attention_mix, count, whole_next)?;
                } else {
                    rows.go_on_wide(on, &next.attention_mix, 0, half.first, kept, whole_next)?;
                }
            }
            rows.show(on, half, rank)?;
        }

        resident.finish_prefill_chunk(on)?;
        let last = halves1.last().filter(|half| half.layer + 1 == LAYERS && half.kept() > 0);
        if let Some(last) = last {
            states::keep_last(on, last.first..last.end, rows, &pass1, slots, false)?;
        }
        let chooses = last.is_some() && kind1 == Kind::PromptEnd;
        if tail > 0 {
            if let Some(d) = drafter.as_deref_mut() {
                d.seed_prompts_for_world(
                    on,
                    resident.weights(),
                    slots,
                    rows,
                    attention,
                    work1,
                    tail,
                    chooses && rows1 > 1,
                )?;
            }
        }
        if !chooses {
            on.side.join(on.stream)?;
            resident.prefill_mark(on, LAYERS, "finish");
            on.stream.finish()?;
            resident.report_prefill();
            on.ring.check()?;
            resident.check_packed_rows()?;
            if engram_active {
                engram.end()?;
            }
            return Ok(Vec::new());
        }

        let part = &work1.parts[0];
        states::norm(on, &resident.weights().norm, rows, rows1 - 1..rows1, 0, false)?;
        let position = part.from + part.len() as u32 - 1;
        let wanted = [(part.slot as usize, position)];
        let samples = [(position, asked1[0].sample)];
        rows.show_heads(on, rows1 - 1..rows1)?;
        pass1.send_samples(on.stream, &samples)?;
        head.choose_for_world(on, resident.weights(), &rows.input, &pass1, &slots.faults, 1, false, world_size)?;
        on.side.join(on.stream)?;
        head.pack(on, &pass1, &slots.faults, 1, Suspects::None, false)?;
        head.send(on, 1)?;
        resident.prefill_mark(on, LAYERS, "finish");
        on.stream.finish()?;
        resident.report_prefill();
        on.ring.check()?;
        resident.check_packed_rows()?;
        let winners = super::by_host_for_world(on, resident.weights(), slots, head, &wanted, &[], world_size)?;
        if engram_active {
            engram.end()?;
        }
        Ok(winners)
    }

    /// Runs a batched prefill chunk (`Kind::Prompt` or `Kind::PromptEnd`, `m = 1..=max_rows`)
    /// on `PagedResident`, keeping `Form::Many` + `cuBLASLt` + TMA `tiles::{queries_of,join_of}`
    /// (`m >= 512`), `CED_TAIL_ROWS` tail trimming, `TRIMS` KV compression, and optional DSpark
    /// window seeding.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill(
        on: On<'_>,
        resident: &mut PagedResident,
        slots: &mut Slots,
        pass: &mut Pass,
        rows: &mut Rows,
        attention: &mut Attention,
        engram: &mut Engram,
        head: &mut Head,
        mut drafter: Option<&mut Drafter>,
        work: &Work,
        asked: &[Asked],
    ) -> Result<Vec<Candidate>> {
        let world_size = on.ring.world_size() as usize;
        let kind = work.kind()?;
        check!(matches!(kind, Kind::Prompt | Kind::PromptEnd), "PagedPrefill requires Prompt/PromptEnd, got {kind:?}");
        check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
        let rows_count = work.rows();
        check!((work.from, work.to) == (0, LAYERS as u32), "paged prefill requires full 0..{LAYERS} layers");

        if let Some(d) = drafter.as_deref_mut() {
            d.catch_up_for_world(on, resident.weights(), slots, rows, attention)?;
        }

        let after = match (&work.parts[..], asked) {
            ([part], [asked]) => Some((asked.prompt as usize).saturating_sub(part.from as usize + part.len())),
            _ => None,
        };
        let halves = plan::plan_for_world(1, kind, rows_count, after)?;
        let all_resident_hit = resident.all_resident();
        resident.weights().embed.stage(on, pass.rows(), |ids| {
            ids.copy_from_slice(&pass.embedding_ids()?);
            Ok(())
        })?;
        // Let cold L1 reads run during WS_LOAN reclaim and first-touch of the
        // prefill banks, as in the paired encoder. Engram owns separate buffers.
        let early_engram = world_size == 2 && rows_count >= 512 && engram.is_present();
        if !early_engram {
            resident.before_prefill(rows_count as u32, &halves, false)?;
            resident.prefill_mark(on, 0, "start");
        }
        // True end-to-end `Form::Blocks` SP prefill on bottom 20 layers (`0..19`):
        // uses in-place `rt_mhc_p21b_128t_kernel` (`start_layer` / `between_halves` / `end_layer` /
        // `update_twice`) + 3-stage warp-specialized TMA `tiles::sum_kept`, reusing `rows.next` as
        // zero-extra-VRAM scratch (`attended` + `made` + `split_weights`), eliminating ALL `h4_b`
        // stream writes (`-26.8 GiB` HBM/16K), ALL `bf16_to_floats` widens (`-10 GiB` HBM/16K),
        // ALL post-`wo_b` `ring.gather`s, and Round-2 MoE AllGathers (`-49.1%` wire)!
        const P21B_SPLIT_U16: usize = 24 * 4 * HIDDEN * 3;
        let sp_stride = plan::sp_stride_for_world(world_size, rows_count);
        let aligned = sp_stride * world_size == rows_count;
        let padded = !aligned
            && unaligned_sp_wire(unaligned_sp_enabled(), world_size, rows_count, pass.inline, pass.images().is_some())
                .is_some_and(|wire| {
                    wire <= rows.scale.len()
                        && wire * HIDDEN <= rows.input.len().min(rows.output.len())
                        && wire * 4 * HIDDEN <= rows.streams.len()
                        && wire * 4 <= rows.weighed.len().min(rows.next_weighed.len()).min(rows.shares.len())
                        && wire * 16 <= rows.crossed.len()
                });
        let full_sp_chunk = full_sp_prefill_enabled()
            && world_size >= 2
            && (aligned || padded)
            && attention.can_run_sp_to_output(world_size, rows_count, rows)
            && 2 * sp_stride * HIDDEN + P21B_SPLIT_U16 <= rows.next.len();
        let wire_rows = if full_sp_chunk { sp_stride * world_size } else { rows_count };
        // 2-half Ping-Pong on bottom 20 layers (`L0..L19`, `DS41_TP2_PINGPONG_PREFILL=1` default ON):
        // splits each chunk into Batch 0 (`0..half_m`) and Batch 1 (`half_m..rows_count`) and runs
        // `ring.gather(rows.input)` + `ring.sum_to_owners` on `on.side.comm` overlapped with `on.stream`'s
        // Attention, `p21b`, `quantize_rows`, and next-layer Batch 0 — ZERO extra VRAM, ZERO new cubins!
        let use_ping_pong = full_sp_chunk
            && aligned
            && tp2_pingpong_prefill_enabled()
            && pass.inline.is_some()
            && pass.images().is_none()
            && rows_count >= 2 * world_size * 128
            && rows_count.is_multiple_of(2 * world_size)
            && (rows_count / 2) % 2 == 0
            && plan::sp_stride_for_world(world_size, rows_count / 2) == rows_count / (2 * world_size)
            && attention.can_run_sp_to_output(world_size, rows_count / 2, rows);
        let engram_active = engram.is_present();
        if engram_active {
            let (engram_form, engram_first) = if use_ping_pong {
                (Form::Two, Some(rows_count / 2))
            } else if full_sp_chunk {
                (Form::Blocks, None)
            } else {
                (Form::Many, None)
            };
            if full_sp_chunk && padded {
                engram.begin_unaligned_tp2(on, take(&mut slots.fours))?;
            } else {
                engram.begin(on, take(&mut slots.fours), engram_form, engram_first)?;
            }
            if early_engram {
                if let Err(error) = resident.before_prefill(rows_count as u32, &halves, false) {
                    engram.end()?;
                    return Err(error);
                }
                resident.prefill_mark(on, 0, "start");
            }
        } else {
            slots.fours.clear();
        }

        super::embed_into(on, resident.weights(), pass, rows, attention)?;
        pass.send_marks(on.stream)?;

        let rank = resident.weights().rank;
        let top = halves.last().filter(|half| half.layer + 1 == LAYERS);
        let tail = top.map_or(0, |half| half.rows().min(WINDOW));
        // Upper layers (`20..39`) can run `run_sp_to_output` both when un-trimmed (`sp_upper_ok`) AND
        // on TP2 CED-trimmed layers (`L20..L37`, `kept >= 256`) where `can_run_sp_ced_to_output` holds.
        let sp_upper_ok = halves.last().is_some_and(|h| h.from == 0 && h.first == 0 && h.kept() == h.rows());
        let sp_own = plan::own_for_world(world_size, Form::Blocks, rank, 0, rows_count);
        let sp_own_len = sp_own.len();
        let mut pp_open = false;

        for half in &halves {
            if let Some(before) = half.layer.checked_sub(1).map(|layer| halves[layer]) {
                if half.layer == TRIMS {
                    let weights = resident.weights();
                    let own = before.from..before.end;
                    states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, own.clone(), own.start, false)?;
                    attention.compress(on, own, Form::Many, weights, slots, pass, rows)?;
                }
                pass.leave_out(on, before.from, half.from)?;
            }

            states::keep_means(on, *half, tail, rank, rows, pass, slots)?;

            let (number, count, kept) = (half.layer, half.rows(), half.kept());
            let parted = half.is_parted();
            let use_full_sp = full_sp_chunk && number < TRIMS && half.from == 0 && half.first == 0 && kept == count;
            if use_full_sp && use_ping_pong {
                let half_m = count / 2;
                let b_own_len = half_m / world_size;
                let b_own_elems = b_own_len * HIDDEN;
                let b_rows = [0..half_m, half_m..count];
                let b_own = [
                    rank * b_own_len..(rank + 1) * b_own_len,
                    half_m + rank * b_own_len..half_m + (rank + 1) * b_own_len,
                ];
                let attended = [0..b_own_elems, b_own_elems..2 * b_own_elems];
                let made = [2 * b_own_elems..3 * b_own_elems, 3 * b_own_elems..4 * b_own_elems];
                let split_range = 4 * b_own_elems..4 * b_own_elems + P21B_SPLIT_U16;
                let attn_shares = [0..b_own_len * 4, b_own_len * 4..2 * b_own_len * 4];
                let ffn_shares = [2 * b_own_len * 4..3 * b_own_len * 4, 3 * b_own_len * 4..4 * b_own_len * 4];
                let attn_crossed = [0..b_own_len * 16, b_own_len * 16..2 * b_own_len * 16];
                let ffn_crossed = [2 * b_own_len * 16..3 * b_own_len * 16, 3 * b_own_len * 16..4 * b_own_len * 16];
                {
                    let weights = resident.weights();
                    let layer = &weights.layers[number];
                    if engram_active && layer.engram.is_some() {
                        check!(!pp_open, "engram layer {number} entered with open ping-pong streams");
                        for r in &b_rows {
                            engram.add(on, number, weights, None, rows, r.clone())?;
                        }
                    }
                    let whole = layer.chooser.is_some() || layer.compressor.is_some();
                    // Batch 0 (`0..half_m`) then Batch 1 (`half_m..count`):
                    // Batch 0's `ring.gather(rows.input[0..half_m])` overlaps Batch 1's Attention + `p21b`,
                    // and Batch 1's `ring.gather` overlaps Batch 0's `quantize_rows`!
                    for b in 0..2 {
                        if pp_open {
                            on.stream.wait_for(&rows.mixed[b])?;
                            p21b_split_mix(on, &layer.attention_mix, &mut rows.next, split_range.clone())?;
                            p21b_end_layer(
                                on,
                                &layer.attention_mix,
                                rows,
                                b_own[b].clone(),
                                attended[b].clone(),
                                made[b].clone(),
                                split_range.clone(),
                                attn_shares[b].clone(),
                                ffn_shares[b].clone(),
                                attn_crossed[b].clone(),
                                ffn_crossed[b].clone(),
                                whole,
                            )?;
                        } else if half.starts {
                            p21b_split_mix(on, &layer.attention_mix, &mut rows.next, split_range.clone())?;
                            p21b_start_layer(
                                on,
                                &layer.attention_mix,
                                rows,
                                b_own[b].clone(),
                                split_range.clone(),
                                attn_shares[b].clone(),
                                attn_crossed[b].clone(),
                                whole,
                            )?;
                        }
                        resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                        attention.run_sp_local_bf16_batch(
                            on,
                            *half,
                            b_rows[b].clone(),
                            b * b_own_len,
                            weights,
                            slots,
                            pass,
                            rows,
                        )?;
                        resident.prefill_mark(on, half.layer, "attention");
                        p21b_split_mix(on, &layer.forward_mix, &mut rows.next, split_range.clone())?;
                        p21b_between_halves(
                            on,
                            &layer.forward_mix,
                            rows,
                            b_own[b].clone(),
                            attended[b].clone(),
                            split_range.clone(),
                            attn_shares[b].clone(),
                            ffn_shares[b].clone(),
                            attn_crossed[b].clone(),
                            ffn_crossed[b].clone(),
                            None,
                        )?;
                        on.stream.record(&rows.fork)?;
                        on.side.comm.wait_for(&rows.fork)?;
                        let in_range = b_rows[b].start * HIDDEN..b_rows[b].end * HIDDEN;
                        on.ring.gather(&on.side.comm, &mut on.side.comm.write(&mut rows.input, in_range)?.of()?)?;
                        on.side.comm.record(&rows.mixed[b])?;
                    }
                    let program = &on.kernels.head.taps;
                    let batch_nums = half_m * HIDDEN;
                    for b in 0..2 {
                        on.stream.wait_for(&rows.mixed[b])?;
                        let in_range = b_rows[b].start * HIDDEN..b_rows[b].end * HIDDEN;
                        let sc_range = b_rows[b].start * (HIDDEN / SCALED)..b_rows[b].end * (HIDDEN / SCALED);
                        program.quantize_rows(
                            on.stream,
                            &*on.kernels.one(batch_nums / 512, 128, |shape| program.prepare_quantize_rows(shape))?,
                            &*on.stream.read(&rows.input, in_range.clone())?.of()?,
                            &mut *on.stream.write(&mut rows.codes, in_range)?.of()?,
                            &mut *on.stream.write(&mut rows.scales, sc_range)?,
                        )?;
                    }
                }
                let direct = resident.run_layer_sp(
                    on, *half, pass.images(), rows, all_resident_hit, made[0].start..made[1].end, true,
                )?;
                if direct {
                    for event in &rows.mixed {
                        on.stream.record(event)?;
                    }
                } else {
                    // Overlapped 2-half FP32->BF16 Reduce-Scatter on `side.comm`:
                    // Layer `L+1` Batch 0 starts immediately on `rows.mixed[0]` while `sum_to_owners(B1)` is in flight!
                    on.stream.record(&rows.fork)?;
                    on.side.comm.wait_for(&rows.fork)?;
                    for b in 0..2 {
                        let out_range = b_rows[b].start * HIDDEN..b_rows[b].end * HIDDEN;
                        let sums = on.side.comm.read(&rows.output, out_range)?;
                        let mut own_bf16 = on.side.comm.write(&mut rows.next, made[b].clone())?;
                        on.ring.sum_to_owners(&on.side.comm, &sums, &mut own_bf16)?;
                        on.side.comm.record(&rows.mixed[b])?;
                    }
                }
                if half.goes_on {
                    pp_open = true;
                } else {
                    for b in 0..2 {
                        on.stream.wait_for(&rows.mixed[b])?;
                        p21b_update_twice(
                            on,
                            rows,
                            b_own[b].clone(),
                            attended[b].clone(),
                            made[b].clone(),
                            attn_shares[b].clone(),
                            ffn_shares[b].clone(),
                            attn_crossed[b].clone(),
                            ffn_crossed[b].clone(),
                        )?;
                    }
                    pp_open = false;
                }
                if number + 1 == TRIMS && halves.len() > TRIMS {
                    for r in &b_rows {
                        on.ring.gather(
                            on.stream,
                            &mut on.stream.write(&mut rows.streams, r.start * 4 * HIDDEN..r.end * 4 * HIDDEN)?.of()?,
                        )?;
                        on.ring.gather(
                            on.stream,
                            &mut on.stream.write(&mut rows.weighed, r.start * 4..r.end * 4)?.of()?,
                        )?;
                    }
                }
                rows.show(on, half, rank)?;
                continue;
            }
            if use_full_sp {
                let packet = packed_sp::Layout::select(
                    packed_sp::enabled() && aligned,
                    world_size,
                    rank,
                    number,
                    count,
                    half.alone && pass.images().is_none(),
                    rows.shared.len(),
                );
                let own_elems = sp_own_len * HIDDEN;
                // Reserve a whole stride for the RS receive on both ranks.
                // The p21b kernels consume only the live prefix on the last rank.
                let stride_elems = sp_stride * HIDDEN;
                let attended_range = 0..own_elems;
                let made_range = stride_elems..stride_elems + own_elems;
                let split_range = 2 * stride_elems..2 * stride_elems + P21B_SPLIT_U16;
                let attn_shares = 0..sp_own_len * 4;
                let ffn_shares = sp_own_len * 4..2 * sp_own_len * 4;
                let attn_crossed = 0..sp_own_len * 16;
                let ffn_crossed = sp_own_len * 16..2 * sp_own_len * 16;
                {
                    let weights = resident.weights();
                    if engram_active && weights.layers[number].engram.is_some() {
                        engram.run(
                            on,
                            crate::layers::Halves { form: Form::Blocks, ..*half },
                            weights,
                            pass.images(),
                            rows,
                        )?;
                    }
                    let layer = &weights.layers[number];
                    let whole = layer.chooser.is_some() || layer.compressor.is_some();
                    if half.starts {
                        p21b_split_mix(on, &layer.attention_mix, &mut rows.next, split_range.clone())?;
                        p21b_start_layer(
                            on, &layer.attention_mix, rows, sp_own.clone(), split_range.clone(),
                            attn_shares.clone(), attn_crossed.clone(), whole,
                        )?;
                    }
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run_sp_local_bf16(on, *half, weights, slots, pass, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                    p21b_split_mix(on, &layer.forward_mix, &mut rows.next, split_range.clone())?;
                    p21b_between_halves(
                        on,
                        &layer.forward_mix,
                        rows,
                        sp_own.clone(),
                        attended_range.clone(),
                        split_range.clone(),
                        attn_shares.clone(),
                        ffn_shares.clone(),
                        attn_crossed.clone(),
                        ffn_crossed.clone(),
                        packet,
                    )?;
                    if packet.is_none() {
                        gather_ffn_bf16(on, rows, count, wire_rows)?;
                    }
                }
                let direct = if padded {
                    // Direct W2 splits at count/2, which would move a real
                    // token to the wrong rank even for an even count (4k+2).
                    let sent = resident.run_layer_sent(on, *half, pass.images(), rows, all_resident_hit)?;
                    check!(sent.is_none(), "unexpected direct send for uneven full-SP prefill");
                    on.stream.fill(&mut rows.output, count * HIDDEN..wire_rows * HIDDEN, 0)?;
                    false
                } else {
                    resident.run_layer_sp_packet(
                        on,
                        *half,
                        pass.images(),
                        rows,
                        all_resident_hit,
                        made_range.clone(),
                        false,
                        packet,
                    )?
                };
                if !direct {
                    let sums = on.stream.read(&rows.output, ..wire_rows * HIDDEN)?;
                    let mut own_bf16 = on.stream.write(&mut rows.next, stride_elems..2 * stride_elems)?;
                    on.ring.sum_to_owners(on.stream, &sums, &mut own_bf16)?;
                }
                if !half.goes_on {
                    p21b_update_twice(
                        on, rows, sp_own.clone(), attended_range, made_range, attn_shares, ffn_shares, attn_crossed,
                        ffn_crossed,
                    )?;
                } else {
                    let next = &resident.weights().layers[number + 1];
                    let whole_next = next.chooser.is_some() || next.compressor.is_some();
                    p21b_split_mix(on, &next.attention_mix, &mut rows.next, split_range.clone())?;
                    p21b_end_layer(
                        on, &next.attention_mix, rows, sp_own.clone(), attended_range, made_range, split_range,
                        attn_shares, ffn_shares, attn_crossed, ffn_crossed, whole_next,
                    )?;
                }
                // Transition from full-SP bottom layers (`0..19`) into CED/upper layers (`20..39`):
                // gather replicated `streams` + `weighed` once at layer 19 exit (skipped on non-final
                // chunks where `halves.len() == TRIMS` only needs `rows.input` for layer 20 compress!).
                if number + 1 == TRIMS && halves.len() > TRIMS {
                    if padded {
                        on.stream.fill(&mut rows.streams, count * 4 * HIDDEN..wire_rows * 4 * HIDDEN, 0)?;
                        on.stream.fill(&mut rows.weighed, count * 4..wire_rows * 4, 0)?;
                    }
                    on.ring.gather(on.stream, &mut on.stream.write(&mut rows.streams, ..wire_rows * 4 * HIDDEN)?.of()?)?;
                    on.ring.gather(on.stream, &mut on.stream.write(&mut rows.weighed, ..wire_rows * 4)?.of()?)?;
                }
                rows.show(on, half, rank)?;
                continue;
            }
            {
                let weights = resident.weights();
                if engram_active && weights.layers[number].engram.is_some() {
                    engram.run(on, *half, weights, pass.images(), rows)?;
                }
                let layer = &weights.layers[number];
                let use_sp_attn = tp2_sp_prefill_enabled()
                    && world_size >= 2
                    && ((number < TRIMS || sp_upper_ok)
                        && half.from == 0
                        && half.first == 0
                        && kept == count
                        && attention.can_run_sp_to_output(world_size, count, rows)
                        || attention.can_run_sp_ced_to_output(world_size, half, rows));
                let whole = layer.chooser.is_some() || (use_sp_attn && layer.compressor.is_some());
                if half.starts && parted {
                    rows.start(on, &layer.attention_mix, count, whole)?;
                } else if half.starts {
                    rows.start_wide(on, &layer.attention_mix, half.from, count, whole)?;
                }
                if rows.projected && kept > 0 {
                    rows.balance(on, &layer.attention_mix, half.first - half.from, 0, kept, false)?;
                } else if !parted && kept > 0 {
                    rows.share(on, &layer.attention_mix, count, kept)?;
                }
                if use_sp_attn {
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run_sp_to_output(on, *half, weights, slots, pass, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                } else {
                    resident.prefill_mark(on, half.layer, "mix_and_previous_sum");
                    attention.run(on, *half, weights, slots, pass, rows)?;
                    resident.prefill_mark(on, half.layer, "attention");
                }
                if kept == 0 {
                    continue;
                }
                if parted {
                    rows.go_on(on, &layer.forward_mix, count, true)?;
                } else {
                    rows.go_on_wide(on, &layer.forward_mix, half.first, 0, kept, true)?;
                    rows.balance(on, &layer.forward_mix, 0, half.first, kept, false)?;
                }
            }
            resident.run_layer(on, *half, pass.images(), rows, all_resident_hit)?;
            if !half.goes_on {
                rows.update(on, half.first, kept)?;
            } else {
                let next = &resident.weights().layers[number + 1];
                let next_half = halves.get(number + 1);
                let next_sp = tp2_sp_prefill_enabled()
                    && world_size >= 2
                    && (((number + 1 < TRIMS || sp_upper_ok)
                        && half.from == 0
                        && half.first == 0
                        && kept == count
                        && attention.can_run_sp_to_output(world_size, count, rows))
                        || next_half.is_some_and(|nh| attention.can_run_sp_ced_to_output(world_size, nh, rows)));
                let whole_next = next.chooser.is_some() || (next_sp && next.compressor.is_some());
                if parted {
                    rows.go_on(on, &next.attention_mix, count, whole_next)?;
                } else {
                    rows.go_on_wide(on, &next.attention_mix, 0, half.first, kept, whole_next)?;
                }
            }
            rows.show(on, half, rank)?;
        }

        resident.finish_prefill_chunk(on)?;
        if halves.len() == TRIMS {
            let weights = resident.weights();
            let before = halves[TRIMS - 1];
            let own = before.from..before.end;
            if use_ping_pong {
                // Non-final chunk (`halves.len() == TRIMS`) under 2-half Ping-Pong:
                // overlap Batch 0's BF16 `rows.input` gather on `side.comm` with Batch 1's `states::norm`
                // (keeping all `ring.gather` calls strictly serialized on `side.comm`!).
                let half_m = rows_count / 2;
                let b_own_len = half_m / world_size;
                let b0_own = rank * b_own_len..(rank + 1) * b_own_len;
                let b1_own = half_m + rank * b_own_len..half_m + (rank + 1) * b_own_len;
                states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, b0_own.clone(), b0_own.start, false)?;
                on.stream.record(&rows.fork)?;
                on.side.comm.wait_for(&rows.fork)?;
                on.ring.gather(&on.side.comm, &mut on.side.comm.write(&mut rows.input, ..half_m * HIDDEN)?.of()?)?;
                states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, b1_own.clone(), b1_own.start, false)?;
                on.stream.record(&rows.fork)?;
                on.side.comm.wait_for(&rows.fork)?;
                on.ring.gather(
                    &on.side.comm,
                    &mut on.side.comm.write(&mut rows.input, half_m * HIDDEN..rows_count * HIDDEN)?.of()?,
                )?;
                on.side.comm.record(&rows.mixed[1])?;
                on.stream.wait_for(&rows.mixed[1])?;
            } else if full_sp_chunk {
                // Non-final chunk (`halves.len() == TRIMS`): norm only this rank's `sp_own` rows and
                // gather compact BF16 `rows.input` (`83.9 MiB`/rank) instead of `671 MiB` `rows.streams`!
                states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, sp_own.clone(), sp_own.start, false)?;
                if padded {
                    on.stream.fill(&mut rows.input, rows_count * HIDDEN..wire_rows * HIDDEN, 0)?;
                }
                on.ring.gather(on.stream, &mut on.stream.write(&mut rows.input, ..wire_rows * HIDDEN)?.of()?)?;
            } else {
                states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, own.clone(), own.start, false)?;
            }
            attention.compress(on, own, Form::Many, weights, slots, pass, rows)?;
        }

        let last = halves.last().filter(|half| half.layer + 1 == LAYERS && half.kept() > 0);
        if let Some(last) = last {
            states::keep_last(on, last.first..last.end, rows, pass, slots, false)?;
        }
        let chooses = last.is_some() && kind == Kind::PromptEnd;
        if tail > 0 {
            if let Some(d) = drafter.as_deref_mut() {
                d.seed_prompts_for_world(
                    on,
                    resident.weights(),
                    slots,
                    rows,
                    attention,
                    work,
                    tail,
                    chooses && rows_count > 1,
                )?;
            }
        }
        if !chooses {
            on.side.join(on.stream)?;
            resident.prefill_mark(on, LAYERS, "finish");
            on.stream.finish()?;
            resident.report_prefill();
            if world_size > 1 {
                on.ring.check()?;
            }
            resident.check_packed_rows()?;
            if engram_active {
                engram.end()?;
            }
            return Ok(Vec::new());
        }

        let mut wanted = Vec::with_capacity(work.parts.len());
        let mut samples = Vec::with_capacity(work.parts.len());
        let mut end = 0usize;
        for (at, (part, asked)) in work.parts.iter().zip(asked).enumerate() {
            end += part.len();
            states::norm(on, &resident.weights().norm, rows, end - 1..end, at, false)?;
            let position = part.from + part.len() as u32 - 1;
            wanted.push((part.slot as usize, position));
            samples.push((position, asked.sample));
        }
        rows.show_heads(on, rows_count - wanted.len()..rows_count)?;
        pass.send_samples(on.stream, &samples)?;
        head.choose_for_world(on, resident.weights(), &rows.input, pass, &slots.faults, wanted.len(), false, world_size)?;
        on.side.join(on.stream)?;
        head.pack(on, pass, &slots.faults, wanted.len(), Suspects::None, false)?;
        head.send(on, wanted.len())?;
        resident.prefill_mark(on, LAYERS, "finish");
        on.stream.finish()?;
        resident.report_prefill();
        if world_size > 1 {
            on.ring.check()?;
        }
        resident.check_packed_rows()?;
        let winners = super::by_host_for_world(on, resident.weights(), slots, head, &wanted, &[], world_size)?;
        if engram_active {
            engram.end()?;
        }
        Ok(winners)
    }
}

/// Live hybrid neural DSpark (`K=1..5`, `*_1152` SM121a cubins) + Prompt-Lookup (`PLD`, `K=1..8`)
/// + AnTT-proved lossless verification runner for `PagedLoaded` (`TP1`–`TP4`).
pub struct PagedSpecRunner {
    pub decode: PagedDecode,
    pub drafter: Drafter,
    pub draft_head: DraftHead,
    pub controller: PldSpecController,
}

impl PagedSpecRunner {
    pub fn new<E>(
        device: &Device,
        kernels: &Kernels,
        on: On<'_>,
        weights: &Weights<E>,
        avg_resident_cap: u32,
        min_layer_cap: u32,
    ) -> Result<Self> {
        let head_rows = head_rows_for_world(weights.rank, weights.ranks)
            .ok_or_else(|| crate::error::Error::new("invalid head_rows for PagedSpecRunner"))?;
        let draft_head = DraftHead::with_rows(device, kernels, &weights.head, head_rows)?;
        let drafter = Drafter::new(device, on, weights)?;
        let controller = PldSpecController::new(weights.ranks as u8, avg_resident_cap, min_layer_cap)?;
        Ok(Self { decode: PagedDecode::new(), drafter, draft_head, controller })
    }

    /// Proposes speculative draft tokens for one slot:
    /// 1. Tries zero-GPU-cost `PLD` first when the context has an n-gram match (bounded by
    ///    `Slots::UNSURE - 1 = 8` for single-pass snapshot rollback, or `48 / active_reqs - 1` at `C >= 2`).
    /// 2. Otherwise runs full 3-layer neural `DSpark` using Candidate-90 batch-gated depth (`5 <-> 7`,
    ///    `MAX_LONG_REQUESTS = 2`: promotes to `7` only after 2 full accepts and `active_reqs <= 2`,
    ///    keeping `C = 3..=8` strictly `<= 5` so `8 × 6 = 48` rows stay inside captured CUDA graphs).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_for_slot<E>(
        &mut self,
        on: On<'_>,
        weights: &Weights<E>,
        slots: &mut Slots,
        rows: &mut Rows,
        attention: &Attention,
        engram: &mut Engram,
        slot: u32,
        position: u32,
        last_token: u32,
        sample: Sample,
        active_reqs: u32,
        remaining_room: u32,
    ) -> Result<Vec<u32>> {
        let slot_room = remaining_room.min((UNSURE - 1) as u32);
        let pld_drafts = self.controller.propose_pld(active_reqs, slot_room);
        if !pld_drafts.is_empty() {
            return Ok(pld_drafts);
        }
        let max_k = self
            .controller
            .choose_batch_gated_k(active_reqs, mover_exec::spec::LONG_DRAFT_DEPTH)
            .min(slot_room);
        if max_k == 0 {
            return Ok(Vec::new());
        }
        self.drafter.catch_up_for_world(on, weights, slots, rows, attention)?;
        let drafting = [Drafting { slot, token: last_token, position, depth: max_k, sample }];
        let out = self.drafter.draft_for_world(
            on,
            weights,
            slots,
            rows,
            attention,
            engram,
            &self.draft_head,
            max_k,
            &drafting,
        )?;
        Ok(self.controller.prune_dspark_drafts(&out, self.controller.p_cold_ewma_q16()))
    }

    /// Verifies proposed drafts against target winners (`m = drafts.len() + 1` from `PagedDecode::run_decode`)
    /// with 100% AnTT-proved `K=0` greedy equivalence, updates `DynamicKGovernor`/`PLD` state, and
    /// rolls back `drafter` window on any rejected suffix.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit(
        &mut self,
        slot: u32,
        pos_before: u32,
        drafts: &[u32],
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
    ) -> Result<mover_exec::spec::VerifyOutcome> {
        let outcome = self.controller.verify_linear_and_observe(drafts, target_winners, eos, max_left, telemetry)?;
        if (outcome.accepted_drafts as usize) < drafts.len() {
            self.drafter.forget_slot(slot, pos_before + outcome.kept_rows)?;
        }
        Ok(outcome)
    }
}

/// Enable L2 weight prefetching (`ahead::before_forward` / `ahead::before_next_for_world`) during
/// all 80 decode RoCE waits via `wait_for_peers_early_and_fetch` (`DS41_RING_WAIT_L2PF=0` opts out, default ON).
fn ring_wait_l2pf_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_RING_WAIT_L2PF").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Keep sequential ping-pong as the default until paired SP collectives are benchmarked.
fn tp2_layer_major_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("DS41_TP2_PREFILL_LAYER_MAJOR").ok().as_deref().map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

/// Enable 2-half Ping-Pong on bottom 20 full-SP prefill layers (`DS41_TP2_PINGPONG_PREFILL=0` opts out,
/// default ON), overlapping `ring.gather(rows.input)` and `ring.sum_to_owners` on `on.side.comm` behind
/// Attention, `p21b`, `quantize_rows`, and next-layer Batch 0.
fn tp2_pingpong_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_TP2_PINGPONG_PREFILL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Enable true end-to-end `Form::Blocks` SP prefill on bottom 20 layers (local `wo_b`, `m / W`-row
/// in-place `p21b` `mHC`, BF16 input gather, and 1-round `ring.sum_to_owners` MoE Reduce-Scatter), default ON
/// (`DS41_TP2_FULL_SP_PREFILL=0` opts out to the hybrid/replicated path).
fn full_sp_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_TP2_FULL_SP_PREFILL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Persistent grid size for `rt_mhc_p21b_128t_kernel` matching `mover/src/long/mixes.rs::blocks`.
fn p21b_blocks(rows: usize, whole: bool) -> usize {
    const AT_ONCE: usize = 16;
    let tiles = rows.div_ceil(AT_ONCE);
    let cap = if whole || rows < 3072 { 96 } else { 48 };
    tiles.div_ceil(tiles.div_ceil(cap))
}

/// Pre-splits `mix.function` (`f32`) into 3-bf16 terms inside `next[split_range]` (`2.95 MiB`).
fn p21b_split_mix(
    on: On<'_>, mix: &crate::weights::Mix, next: &mut crate::memory::Buffer<u16>, split_range: std::ops::Range<usize>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let program = &kernels.prefill.split_weights;
    program.split_weights(
        stream,
        &*kernels.one(80, 256, |shape| program.prepare_split_weights(shape))?,
        &*stream.read(&mix.function, ..)?.of()?,
        &mut *stream.write(next, split_range)?.of()?,
    )?;
    Ok(())
}

/// In-place `p21b` `start_layer` on `own` rows (zero `balance` kernel, zero `h4_b` write).
#[allow(clippy::too_many_arguments)]
fn p21b_start_layer(
    on: On<'_>, mix: &crate::weights::Mix, rows: &mut Rows, own: std::ops::Range<usize>,
    split_range: std::ops::Range<usize>, attn_shares: std::ops::Range<usize>, attn_crossed: std::ops::Range<usize>,
    whole: bool,
) -> Result<()> {
    p21b_start_layer_at(on, mix, rows, own.clone(), own, split_range, attn_shares, attn_crossed, whole)
}

/// Like `p21b_start_layer`, allowing `rows.streams`/`rows.weighed`/`rows.next_weighed` to reside in
/// `stream_own` while `rows.input`/`rows.codes`/`rows.scales` write to `pass_own` (zero-VRAM Layer-Major Chunk 1).
#[allow(clippy::too_many_arguments)]
fn p21b_start_layer_at(
    on: On<'_>, mix: &crate::weights::Mix, rows: &mut Rows, stream_own: std::ops::Range<usize>,
    pass_own: std::ops::Range<usize>, split_range: std::ops::Range<usize>, attn_shares: std::ops::Range<usize>,
    attn_crossed: std::ops::Range<usize>, whole: bool,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let count = pass_own.len();
    check!(stream_own.len() == count, "p21b_start_layer_at len mismatch: {} != {count}", stream_own.len());
    let blocks = p21b_blocks(count, whole);
    let scratch = 0..blocks * 16 * HIDDEN * size_of::<u16>();
    let program = &kernels.prefill.start_layer;
    program.start_layer(
        stream,
        &*kernels.one(blocks, 128, |shape| program.prepare_start_layer(shape))?,
        &*stream.read(&rows.streams, stream_own.start * 4 * HIDDEN..stream_own.end * 4 * HIDDEN)?.of()?,
        &*stream.read(&rows.weighed, stream_own.start * 4..stream_own.end * 4)?,
        &*stream.read(&rows.next, split_range)?.of()?,
        &*stream.read(&mix.scale, ..)?,
        &*stream.read(&mix.base, ..)?,
        &*stream.read(&mix.norm, ..)?.of()?,
        &mut *stream.write(&mut rows.next_weighed, stream_own.start * 4..stream_own.end * 4)?,
        &mut *stream.write(&mut rows.shares, attn_shares)?,
        &mut *stream.write(&mut rows.crossed, attn_crossed)?,
        &mut *stream.write(&mut rows.shared, scratch)?.of()?,
        &mut *stream.write(&mut rows.input, pass_own.start * HIDDEN..pass_own.end * HIDDEN)?.of()?,
        &mut *stream.write(&mut rows.codes, pass_own.start * HIDDEN..pass_own.end * HIDDEN)?.of()?,
        &mut *stream.write(&mut rows.scales, pass_own.start * (HIDDEN / SCALED)..pass_own.end * (HIDDEN / SCALED))?.of()?,
        &mut *stream.nothing_mut()?,
        0,
        count as u32,
        EPSILON,
        whole.into(),
    )?;
    Ok(())
}

/// The replicated BF16 FFN input remains the default, including the CED transition.
fn gather_ffn_bf16(on: On<'_>, rows: &mut Rows, count: usize, wire_rows: usize) -> Result<()> {
    if count < wire_rows {
        on.stream.fill(&mut rows.input, count * HIDDEN..wire_rows * HIDDEN, 0)?;
    }
    on.ring.gather(
        on.stream,
        &mut on.stream.write(&mut rows.input, ..wire_rows * HIDDEN)?.of()?,
    )?;
    let program = &on.kernels.head.taps;
    let numbers = count * HIDDEN;
    program.quantize_rows(
        on.stream,
        &*on.kernels
            .one(numbers / 512, 128, |shape| program.prepare_quantize_rows(shape))?,
        &*on.stream.read(&rows.input, ..numbers)?.of()?,
        &mut *on.stream.write(&mut rows.codes, ..numbers)?.of()?,
        &mut *on.stream.write(&mut rows.scales, ..numbers / SCALED)?,
    )?;
    Ok(())
}

/// In-place `p21b` `between_halves` reading BF16 `rows.next[attended]` directly (zero `h4_b` write,
/// zero `bf16_to_floats`, zero `balance`, writing normalized BF16 FFN input to `rows.input[own]`).
#[allow(clippy::too_many_arguments)]
fn p21b_between_halves(
    on: On<'_>, mix: &crate::weights::Mix, rows: &mut Rows, own: std::ops::Range<usize>,
    attended: std::ops::Range<usize>, split_range: std::ops::Range<usize>, attn_shares: std::ops::Range<usize>,
    ffn_shares: std::ops::Range<usize>, attn_crossed: std::ops::Range<usize>, ffn_crossed: std::ops::Range<usize>,
    packet: Option<packed_sp::Layout>,
) -> Result<()> {
    p21b_between_halves_at(
        on,
        mix,
        rows,
        own.clone(),
        own,
        attended,
        split_range,
        attn_shares,
        ffn_shares,
        attn_crossed,
        ffn_crossed,
        packet,
    )
}

/// Like `p21b_between_halves`, separating `stream_own` (`streams`/`weighed`/`next_weighed`) from `pass_own` (`input`).
#[allow(clippy::too_many_arguments)]
fn p21b_between_halves_at(
    on: On<'_>, mix: &crate::weights::Mix, rows: &mut Rows, stream_own: std::ops::Range<usize>,
    pass_own: std::ops::Range<usize>, attended: std::ops::Range<usize>, split_range: std::ops::Range<usize>,
    attn_shares: std::ops::Range<usize>, ffn_shares: std::ops::Range<usize>, attn_crossed: std::ops::Range<usize>,
    ffn_crossed: std::ops::Range<usize>,
    packet: Option<packed_sp::Layout>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let count = pass_own.len();
    check!(stream_own.len() == count, "p21b_between_halves_at len mismatch: {} != {count}", stream_own.len());
    let blocks = p21b_blocks(count, true);
    let scratch = 0..blocks * 16 * HIDDEN * size_of::<u16>();
    let ([], [mut shares, mut second_shares]) = stream.parts(&mut rows.shares, [], [attn_shares, ffn_shares])?;
    let ([], [mut crossed, mut second_crossed]) = stream.parts(&mut rows.crossed, [], [attn_crossed, ffn_crossed])?;
    let (mut scratch, mut packed, stride) = if let Some(layout) = packet {
        check!(pass_own == layout.rows(), "p21b packed rows do not match the SP owner");
        let ([], [work, bytes]) = stream.parts(&mut rows.shared, [], [scratch, layout.packet()])?;
        (work.of::<Quad>()?, bytes.of::<Quad>()?, packed_sp::QUADS as u32)
    } else {
        (
            stream.write(&mut rows.shared, scratch)?.of::<Quad>()?,
            stream.nothing_mut::<Quad>()?,
            0,
        )
    };
    let program = &kernels.prefill.between_halves;
    program.between_halves(
        stream,
        &*kernels.one(blocks, 128, |shape| program.prepare_between_halves(shape))?,
        &*stream.read(&rows.streams, stream_own.start * 4 * HIDDEN..stream_own.end * 4 * HIDDEN)?.of()?,
        &*stream.read(&rows.next, attended)?.of()?,
        &mut *shares,
        &mut *crossed,
        &*stream.read(&rows.next_weighed, stream_own.start * 4..stream_own.end * 4)?,
        &*stream.read(&rows.next, split_range)?.of()?,
        &*stream.read(&mix.scale, ..)?,
        &*stream.read(&mix.base, ..)?,
        &*stream.read(&mix.norm, ..)?.of()?,
        &mut *stream.nothing_mut()?,
        &mut *stream.write(&mut rows.weighed, stream_own.start * 4..stream_own.end * 4)?,
        &mut *second_shares,
        &mut *second_crossed,
        &mut *scratch,
        &mut *stream.write(&mut rows.input, pass_own.start * HIDDEN..pass_own.end * HIDDEN)?.of()?,
        &mut *stream.nothing_mut()?,
        &mut *stream.nothing_mut()?,
        &mut *packed,
        stride,
        &mut *stream.nothing_mut()?,
        count as u32,
        EPSILON,
    )?;
    Ok(())
}

/// In-place `p21b` `end_layer`: updates `rows.streams[own]` in place from BF16 `attended` + `made`
/// and produces next layer's `next_weighed`/`shares`/`crossed`/`input`/`codes`/`scales` in one pass!
#[allow(clippy::too_many_arguments)]
fn p21b_end_layer(
    on: On<'_>, mix: &crate::weights::Mix, rows: &mut Rows, own: std::ops::Range<usize>,
    attended: std::ops::Range<usize>, made: std::ops::Range<usize>, split_range: std::ops::Range<usize>,
    attn_shares: std::ops::Range<usize>, ffn_shares: std::ops::Range<usize>, attn_crossed: std::ops::Range<usize>,
    ffn_crossed: std::ops::Range<usize>, whole: bool,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let count = own.len();
    let blocks = p21b_blocks(count, whole);
    let scratch = 0..blocks * 16 * HIDDEN * size_of::<u16>();
    let ([second_shares], [mut shares]) = stream.parts(&mut rows.shares, [ffn_shares], [attn_shares])?;
    let ([second_crossed], [mut crossed]) = stream.parts(&mut rows.crossed, [ffn_crossed], [attn_crossed])?;
    let program = &kernels.prefill.end_layer;
    program.end_layer(
        stream,
        &*kernels.one(blocks, 128, |shape| program.prepare_end_layer(shape))?,
        &mut *stream.write(&mut rows.streams, own.start * 4 * HIDDEN..own.end * 4 * HIDDEN)?.of()?,
        &*stream.read(&rows.next, attended)?.of()?,
        &mut *shares,
        &mut *crossed,
        &*stream.read(&rows.next, made)?.of()?,
        &*second_shares,
        &*second_crossed,
        (HIDDEN / 8) as u32,
        count as u32,
        &*stream.read(&rows.weighed, own.start * 4..own.end * 4)?,
        &*stream.read(&rows.next, split_range)?.of()?,
        &*stream.read(&mix.scale, ..)?,
        &*stream.read(&mix.base, ..)?,
        &*stream.read(&mix.norm, ..)?.of()?,
        &mut *stream.write(&mut rows.next_weighed, own.start * 4..own.end * 4)?,
        &mut *stream.nothing_mut()?,
        &mut *stream.nothing_mut()?,
        &mut *stream.write(&mut rows.shared, scratch)?.of()?,
        &mut *stream.write(&mut rows.input, own.start * HIDDEN..own.end * HIDDEN)?.of()?,
        &mut *stream.write(&mut rows.codes, own.start * HIDDEN..own.end * HIDDEN)?.of()?,
        &mut *stream.write(&mut rows.scales, own.start * (HIDDEN / SCALED)..own.end * (HIDDEN / SCALED))?.of()?,
        &mut *stream.nothing_mut()?,
        0,
        count as u32,
        EPSILON,
        whole.into(),
    )?;
    Ok(())
}

/// In-place `update_twice` for full-SP layers where `!half.goes_on` (layers 0, 13, 19).
#[allow(clippy::too_many_arguments)]
fn p21b_update_twice(
    on: On<'_>, rows: &mut Rows, own: std::ops::Range<usize>, attended: std::ops::Range<usize>,
    made: std::ops::Range<usize>, attn_shares: std::ops::Range<usize>, ffn_shares: std::ops::Range<usize>,
    attn_crossed: std::ops::Range<usize>, ffn_crossed: std::ops::Range<usize>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let count = own.len();
    let program = &kernels.streams.next;
    program.update_twice(
        stream,
        &*kernels.two([3, count], [256, 1], |shape| program.prepare_update_twice(shape))?,
        &mut *stream.write(&mut rows.streams, own.start * 4 * HIDDEN..own.end * 4 * HIDDEN)?.of()?,
        &*stream.read(&rows.next, attended)?.of()?,
        &*stream.read(&rows.shares, attn_shares)?,
        &*stream.read(&rows.crossed, attn_crossed)?,
        &*stream.read(&rows.next, made)?.of()?,
        &*stream.read(&rows.shares, ffn_shares)?,
        &*stream.read(&rows.crossed, ffn_crossed)?,
        (HIDDEN / 8) as u32,
        count as u32,
    )?;
    Ok(())
}

/// Enable sequence-parallel (`Form::Blocks`) prefill attention + TMA `tiles::sum` `wo_b` on TP2/TP3/TP4
/// prefill layers (`m >= 2 * MAPPED`), default ON (`DS41_TP2_SP_PREFILL=0` opts out).
fn tp2_sp_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_TP2_SP_PREFILL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Attempts `@tp-collective`'s fused TP2 PDL `wait_and_add_residual_rmsnorm_tp2[_rows]`
/// (`Ring::sum_and_norm_tp2`) across `M = 1..=8` speculative decode rows when `world_size == 2`.
/// Returns `Ok(true)` if the fused collective+residual+RMSNorm executed, or `Ok(false)` so the
/// caller falls back cleanly to unfused `ring.sum` + norm on `count > 8` or non-TP2 worlds.
pub fn try_fused_tp2_collective_norm(
    on: On<'_>,
    count: usize,
    values: &Read<'_, f32>,
    residual: &mut Write<'_, f32>,
    gamma: &Read<'_, u16>,
    normed: &mut Write<'_, u16>,
) -> Result<bool> {
    if !(1..=8).contains(&count) || on.ring.world_size() != 2 {
        return Ok(false);
    }
    on.ring.sum_and_norm_tp2(on.stream, values, residual, gamma, normed, EPSILON, None)
}

/// Zero-copy direct-MR (`Sent::Placed { halves: false }`) variant of `try_fused_tp2_collective_norm`:
/// skips TX staging (`send_floats_*`) when the producing kernel already placed outputs in the ring TX slab.
pub fn try_fused_tp2_placed_collective_norm(
    on: On<'_>,
    count: usize,
    residual: &mut Write<'_, f32>,
    gamma: &Read<'_, u16>,
    normed: &mut Write<'_, u16>,
) -> Result<bool> {
    if !(1..=8).contains(&count) || on.ring.world_size() != 2 {
        return Ok(false);
    }
    on.ring.sum_placed_and_norm_tp2(on.stream, residual, gamma, normed, EPSILON, None)
}

/// Enable cross-rank G16 LM-head lower-bound sharing (`join_bounds_{16,64}`) + GPU
/// `gather_for_world` / `reduce_for_world` (`best_of_ranks`) inside the captured decode CUDA graph
/// across TP2/TP3/TP4, pruning losing-rank LM-head survivors and eliminating the per-step TCP
/// `gather_host` RTT (`DS41_HEAD_GPU_REDUCE=0` opts out, default ON).
pub fn head_gpu_reduce_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_HEAD_GPU_REDUCE").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Final layer norm + G16 LM head selection + candidate packing + GPU cross-rank reduction for `PagedDecode`.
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
    let gpu_reduce = world_size > 1 && head_gpu_reduce_enabled();
    states::keep_last(on, 0..count, rows, pass, slots, early)?;
    states::norm(on, &weights.norm, rows, 0..count, 0, early)?;
    rows.show_heads(on, 0..count)?;
    head.choose_for_world(on, weights, &rows.input, pass, &slots.faults, count, gpu_reduce, world_size)?;
    head.pack(on, pass, &slots.faults, count, Suspects::All, early)?;
    if gpu_reduce {
        head.gather_for_world(on, count, world_size)?;
        head.reduce_for_world(on, count, world_size)?;
    }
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

        // C = 1..=8 concurrent decode batches up to 48 verify rows (`8 * 6`) fit cleanly.
        for c in 1..=MAX_FAST_DECODE_SLOTS {
            let depth = mover_exec::spec::batch_gated_draft_depth(c as u32, 2, mover_exec::spec::LONG_DRAFT_DEPTH);
            let rows = c * (depth as usize + 1);
            assert!(PagedDecode::supports_batch(Kind::Decode, c, rows, 0, LAYERS));
            assert!(super::super::graphs::is_usual_width(rows, depth > 0));
        }
        assert!(!PagedDecode::supports_batch(Kind::Decode, 0, 1, 0, LAYERS));
        assert!(!PagedDecode::supports_batch(Kind::Decode, 9, 48, 0, LAYERS));
    }

    #[test]
    fn paged_prefill_even_rows_splits_24k_evenly_on_tp2() {
        let chunks = PagedPrefill::plan_chunks(2, 24_576, 16_384).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len, 12_288);
        assert_eq!(chunks[1].len, 12_288);
        assert!(chunks[1].is_last);
    }

    #[test]
    fn uneven_sp_is_opt_in_for_single_inline_text_only() {
        assert_eq!(unaligned_sp_wire(true, 2, 8209, Some(0), false), Some(8212));
        assert_eq!(unaligned_sp_wire(true, 2, 8211, Some(16384), false), Some(8212));
        assert_eq!(unaligned_sp_wire(true, 2, 16382, Some(0), false), Some(16384));
        assert_eq!(unaligned_sp_wire(false, 2, 8209, Some(0), false), None);
        assert_eq!(unaligned_sp_wire(true, 2, 8209, None, false), None);
        assert_eq!(unaligned_sp_wire(true, 2, 8209, Some(1), false), None);
        assert_eq!(unaligned_sp_wire(true, 2, 8209, Some(0), true), None);
        for world in [1, 3, 4] {
            assert_eq!(unaligned_sp_wire(true, world, 8209, Some(0), false), None);
        }
        for count in [0, 17, 1025, 2047, 8192, 16384, 16385] {
            assert_eq!(unaligned_sp_wire(true, 2, count, Some(0), false), None);
        }
    }

    #[test]
    fn tp2_prefill_frames_compare_only_active_collective_modes() {
        let modes = Tp2PrefillModes {
            attention: true,
            full: true,
            uneven: true,
            ping_pong: true,
            layer_major: true,
            one_w2: true,
            engram: true,
            raw_wob_only: true,
            engram_batch: true,
            packed: true,
        };
        let expected = modes.frame(16_384);
        assert_ne!(modes.frame(16_383), expected);
        for other in [
            Tp2PrefillModes { attention: false, ..modes },
            Tp2PrefillModes { packed: false, ..modes },
            Tp2PrefillModes { full: false, ..modes },
            Tp2PrefillModes { uneven: false, ..modes },
            Tp2PrefillModes { ping_pong: false, ..modes },
            Tp2PrefillModes { layer_major: false, ..modes },
            Tp2PrefillModes { one_w2: false, ..modes },
            Tp2PrefillModes { engram: false, ..modes },
            Tp2PrefillModes {
                engram_batch: false,
                ..modes
            },
            Tp2PrefillModes {
                raw_wob_only: false,
                ..modes
            },
        ] {
            assert_ne!(other.frame(16_384), expected);
        }
        let absent = Tp2PrefillModes { engram: false, ..modes };
        assert_eq!(
            absent.frame(2048),
            Tp2PrefillModes {
                engram_batch: false,
                ..absent
            }
            .frame(2048)
        );
        assert_ne!(
            modes.frame(2048),
            Tp2PrefillModes {
                engram_batch: false,
                ..modes
            }
            .frame(2048)
        );
        let no_full = Tp2PrefillModes { full: false, ..modes };
        let no_pair = Tp2PrefillModes { layer_major: false, ..no_full };
        assert_eq!(no_full.frame(16_384), Tp2PrefillModes { uneven: false, ping_pong: false, ..no_full }.frame(16_384));
        let unpacketized = Tp2PrefillModes { packed: false, ..modes };
        assert_eq!(modes.frame(1023), unpacketized.frame(1023));
        assert_eq!(
            no_pair.frame(16384),
            Tp2PrefillModes {
                packed: false,
                ..no_pair
            }
            .frame(16384)
        );
        assert_ne!(
            no_full.frame(16384),
            Tp2PrefillModes {
                packed: false,
                ..no_full
            }
            .frame(16384)
        );
        let serial = Tp2PrefillModes {
            ping_pong: false,
            layer_major: false,
            ..modes
        };
        assert_ne!(
            serial.frame(1024),
            Tp2PrefillModes {
                packed: false,
                ..serial
            }
            .frame(1024)
        );
        // Paired prefill uses direct W2 even if ordinary full-SP was disabled.
        assert_ne!(no_full.frame(16_384), Tp2PrefillModes { one_w2: false, ..no_full }.frame(16_384));
        assert_eq!(no_pair.frame(16_384), Tp2PrefillModes { one_w2: false, ..no_pair }.frame(16_384));
        assert_eq!(modes.frame(8192), Tp2PrefillModes { one_w2: false, ..modes }.frame(8192));
        assert_eq!(modes.frame(2048), Tp2PrefillModes { uneven: false, ..modes }.frame(2048));
    }

    #[test]
    fn uneven_sp_wire_is_contiguous_and_keeps_padding_out_of_p21b() {
        for count in 2049..=16_384 {
            let Some(wire) = unaligned_sp_wire(true, 2, count, Some(0), false) else {
                assert_eq!(count % 4, 0);
                continue;
            };
            let stride = wire / 2;
            assert_eq!(wire, count.next_multiple_of(4));
            let mut end = 0;
            for rank in 0..2 {
                let own = plan::own_for_world(2, Form::Blocks, rank, 0, count);
                assert_eq!(own.start, end);
                assert_eq!(own.start, rank * stride);
                assert!(own.end <= (rank + 1) * stride);
                assert!(own.start.is_multiple_of(2));
                for width in [2 * HIDDEN, 4 * HIDDEN, 8 * HIDDEN, 16] {
                    assert_eq!(own.start * width, rank * (wire * width / 2));
                    assert!((stride * width).is_multiple_of(16));
                    assert!(own.end * width <= count * width);
                }
                let attended = 0..own.len() * HIDDEN;
                let receive = stride * HIDDEN..2 * stride * HIDDEN;
                let made = receive.start..receive.start + own.len() * HIDDEN;
                assert!(attended.end <= receive.start && made.end <= receive.end);
                assert_eq!(receive.len() * 2, wire * HIDDEN);
                assert_eq!(made.len(), attended.len());
                end = own.end;
            }
            assert_eq!(end, count);
        }
    }

    #[test]
    fn uneven_sp_switches_to_exact_ced_tail_after_layer_19() {
        for count in [8209, 8211, 16382] {
            let wire = unaligned_sp_wire(true, 2, count, Some(0), false).unwrap();
            for after in [0, 17, 20, 23, 127, 128, 2540, 2541, 16384] {
                let kind = if after == 0 { Kind::PromptEnd } else { Kind::Prompt };
                let halves = plan::plan_for_world(1, kind, count, Some(after)).unwrap();
                assert!(halves[..TRIMS].iter().all(|h| h.kept() == count && h.kept() < wire));
                assert!(!halves[TRIMS - 1].goes_on);
                if after >= 2541 {
                    assert_eq!(halves.len(), TRIMS); // Gather just the normalized input for compression.
                } else {
                    assert_eq!(halves[TRIMS].rows(), 2541 - after);
                    assert_eq!(halves[TRIMS].end, count);
                    assert!(halves[TRIMS].starts); // Requires gathered streams and weights.
                }
                assert_eq!(halves.last().unwrap().kept() == 1, after == 0);
            }
        }
    }
}
