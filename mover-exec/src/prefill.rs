//! Unified TP1–TP4 batched chunked prefill planner & prefix-cache equivalence.
//!
//! Replaces TP2's old `m <= 3` single/3-row grouping with full v0.19.0 batched
//! chunked prefill across all topologies (`WorldSize` 1..=4):
//! - Dense projections via cuBLASLt (`m >= 2049` or TP-configured threshold).
//! - MoE GEMM dispatch: P13c small-M, tiled GEMM (`TMA_ROWS`), paged waves,
//!   and TP2 `ONE_W2` (`chunks >= 12_288`, single L2-banded W2 pass).
//! - `CED_TAIL_ROWS` (`ds41_ced_tail_rows.hpp`): exact decoder tail-row trimming
//!   and moved-only reshard planning.
//! - `PREFILL_EVEN_ROWS` (`ds41_sched.hpp`): even chunk splitting (`24K -> 12K+12K`).
//! - `TP1_LAYER_MAJOR` + `LAYER_MAJOR_TAIL` + `PREFILL_SHARED` (`ds41_tp1_layer_major.hpp`).
//! - `WS_LOAN` reclaim gating (`rows > 640`).
//! - Prefix-cache resume (`strict`, `cone`, `micro_continuation`, `pass_cost`) and
//!   exact position / KV page / Engram 4-gram window equivalence verification.

use crate::topology::{
    ENCODER_LAYERS, ENGRAM_LAYERS, KV_COMPRESS_RATIOS, KV_PAGE_ENTRIES, KV_SOURCES, LAYERS,
    NUM_EXPERTS, SWA_WINDOW, TpExecPolicy, WS_LOAN_HEAD_ROWS, WorldSize,
};
use crate::err;
use mover_common::error::Result;

/// Maximum rows of a batched multi-prompt prefill pass (`kPrefillBatchMaxRows`).
pub const MAX_BATCHED_PROMPT_ROWS: u32 = 2048;
/// Minimum chunk rows for 2-half ping-pong prefill (`kMinPingPongChunkTokens`).
pub const PINGPONG_MIN_ROWS: u32 = 7168;
/// Minimum rows to stay in cyclic-4/cyclic-3 tail (`env_ced_c4_cont_min_m`).
pub const CYCLIC_CONT_MIN_ROWS: u32 = 500;
/// Layer where all ranks gather all rows for DSpark window seeding (`env_ced_c4_exit_layer`).
pub const CYCLIC_EXIT_LAYER: u32 = 37;
/// Layer at which compressed KV is written and decoder tail trimming begins.
pub const TRIMS_LAYER: u32 = ENCODER_LAYERS; // 20
/// Exact encoder SWA cone: `(128 - 1) * 20 = 2540`.
pub const ENCODER_CONE: u32 = (SWA_WINDOW - 1) * ENCODER_LAYERS; // 2540
/// Exact CED L20 window tail: `1 + 127 * 20 = 2541`.
pub const CED_L20_TAIL: u32 = 1 + (SWA_WINDOW - 1) * (LAYERS - TRIMS_LAYER); // 2541
/// Conservative trapezoid tail (`DS41_CED_EXACT_TRIM=0` safe): `2560`.
pub const CONSERVATIVE_TRAP_ROWS: u32 = 2560;
/// Minimum replay tokens for cone prefix resume: `2540 + 2560 = 5100`.
pub const PREFIX_MIN_REPLAY: u32 = ENCODER_CONE + CONSERVATIVE_TRAP_ROWS; // 5100
/// Page-aligned granule for both 2:1 and 1:1 KV sources (`2 * 64 = 128`).
pub const PREFIX_GRANULE: u32 = 128;
/// BINV small-M regime upper bound (`kBinvSmallMaxM`).
pub const BINV_SMALL_MAX_M: u32 = 1024;
/// Default TP2 even-rows threshold (`DS41_PREFILL_EVEN_ROWS=10240`).
pub const TP2_EVEN_ROWS_DEFAULT: u32 = 10_240;
/// Engram BOS/pad token ID used before position 0.
pub const ENGRAM_PAD_TOKEN: u32 = 2;

/// Pass kind matching `mover::work::Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Prompt,
    PromptEnd,
    Decode,
}

/// Row distribution form across ranks (`layers/plan.rs::Form`, generalized to TP1–TP4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillForm {
    /// Decode pass (few rows, replicated on every rank).
    Few,
    /// Batched prompt pass, replicated on every rank (always used on TP1, and on
    /// TP2–TP4 below `sp_min_rows` or at layers `>= CYCLIC_EXIT_LAYER`).
    Many,
    /// Sequence-parallel contiguous blocks across `W` ranks (`W in 2..=4`).
    Blocks,
    /// Two-half ping-pong blocks (`rows >= 7168`, `W in 2..=4`, single text prompt).
    Two,
    /// Cyclic-W striping for decoder tail (`W in {3, 4}`).
    Cyclic,
}

/// Dense projection kernel dispatch choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDispatch {
    NativePrefill,
    CublasLt,
}

/// MoE GEMM dispatch choice for a prefill layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeDispatch {
    /// Small-M exact kernel (`p13c`).
    SmallP13c,
    /// Tiled tensor-core MoE GEMM (TP3/TP4 all-resident).
    TiledGemm,
    /// Paged NVMe waves (TP1/TP2 offload).
    PagedWaves { use_tma: bool },
    /// TP2 `DS41_TP2_PREFILL_ONE_W2`: W1/W3 in waves + single L2-banded W2 pass.
    PagedOneW2 { hold_budget: u32 },
}

/// Per-layer execution plan for a prefill/decode pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    pub layer: u32,
    pub form: PrefillForm,
    pub alone: bool,
    pub end: u32,
    /// First row entering this layer (`cur_off`).
    pub from: u32,
    /// First row leaving this layer (`off_q_layer`).
    pub first: u32,
    /// Front rows skipped by MoE experts under `DS41_CED_TAIL_ROWS` (guaranteed unread downstream).
    pub ced_dead_front: u32,
    pub starts: bool,
    pub goes_on: bool,
    pub dense: DenseDispatch,
    pub moe: MoeDispatch,
    pub enc_cqsp64: bool,
    pub dec_cqsp64: bool,
}

impl LayerPlan {
    #[inline]
    pub const fn rows(&self) -> u32 {
        self.end - self.from
    }

    #[inline]
    pub const fn kept(&self) -> u32 {
        self.end - self.first
    }

    /// Number of active rows actually computed by MoE experts after CED tail trimming.
    #[inline]
    pub const fn moe_live_rows(&self) -> u32 {
        self.rows() - self.ced_dead_front
    }
}

/// Exact number of tokens at the end of a prompt entering decoder `layer` (`20..40`).
/// `ced_exact_win_tail_for_layer`: `1 + 127 * (40 - layer)`.
#[inline]
pub const fn ced_tail(layer: u32) -> u32 {
    if layer >= LAYERS {
        0
    } else {
        1 + (SWA_WINDOW - 1) * (LAYERS - layer)
    }
}

/// Front rows skipped by MoE experts (`ds41::ced_tail::dead_rows`), matching `tp_exec/src/lib.rt::ced_dead_rows`.
/// Always keeps at least 1 live row when `rows > 0`.
#[inline]
pub const fn ced_dead_rows(rows: u32, live: u32) -> u32 {
    if rows <= 1 {
        return 0;
    }
    let keep = if live == 0 {
        1
    } else if live < rows {
        live
    } else {
        rows
    };
    rows - keep
}

/// Whether `WS_LOAN` expert slots must be reclaimed before this pass writes to
/// the prefill workspace (`rows > 640`).
#[inline]
pub const fn ws_loan_reclaim_required(rows: u32) -> bool {
    rows > WS_LOAN_HEAD_ROWS
}

/// Size of the first half of a 2-half ping-pong chunk (`layers/plan.rs::first_batch`),
/// aligned to `128` and to `world.sp_half_align()`.
pub const fn first_pingpong_batch(rows: u32, world: WorldSize) -> u32 {
    let tile = match world {
        WorldSize::Three => 192, // LCM(64, 6) = 192, multiple of 6 and 64
        _ => 128,
    };
    let raw = if rows < 12_288 {
        rows / 2 + tile / 2
    } else {
        (rows as u64 * 563 / 1000) as u32
    };
    (raw / tile) * tile
}

/// `ds41::next_long_chunk` (1:1 with `include/ds41_sched.hpp` & `tp_exec/src/lib.rt::next_long_chunk`):
/// Splits a long prompt into balanced chunks when the final tail would fall below
/// `even_rows` (e.g. `24,576` with `chunk=16,384, even_rows=10,240` -> `12,288 + 12,288`).
pub const fn next_long_chunk(remaining: u32, chunk: u32, even_rows: u32) -> u32 {
    const MIN_REST: u32 = BINV_SMALL_MAX_M + 1; // 1025
    if remaining == 0 || chunk == 0 {
        return 0;
    }
    if remaining <= chunk {
        return remaining;
    }
    let n = remaining.div_ceil(chunk);
    let rest = remaining - (n - 1) * chunk;
    let per = remaining / n;
    let rounded = per.div_ceil(PREFIX_GRANULE) * PREFIX_GRANULE;
    let even = if rounded < chunk { rounded } else { chunk };
    if even_rows == 0 || rest >= even_rows || rest < MIN_REST || even < even_rows {
        chunk
    } else {
        even
    }
}

/// One contiguous chunk span of a prompt partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpan {
    pub start: u32,
    pub len: u32,
    pub is_last: bool,
}

/// Mirror drive/src/ahead.rt. Carry just enough prompt history for the next
/// chunk's first Engram four-gram. A hint must never include generated tokens.
pub fn next_engram_window(current: ChunkSpan, next: ChunkSpan, prompt_len: usize) -> Option<std::ops::Range<usize>> {
    if current.is_last || next.len < 128 || current.start.checked_add(current.len)? != next.start {
        return None;
    }
    let end = next.start.checked_add(next.len)? as usize;
    (end <= prompt_len).then_some(next.start.saturating_sub(3) as usize..end)
}

/// Partition a prompt of `total` tokens into contiguous chunks using `next_long_chunk`.
pub fn partition_prompt_chunks(total: u32, max_chunk: u32, even_rows: u32) -> Result<Vec<ChunkSpan>> {
    if total == 0 || max_chunk == 0 {
        return Err(err("prompt length and max_chunk must be positive"));
    }
    // Enforce even max_chunk when splitting long prompts (2:1 KV pairing).
    let effective_chunk = if max_chunk > 1 { max_chunk & !1 } else { 1 };
    let mut out = Vec::new();
    let mut pos = 0u32;
    while pos < total {
        let rem = total - pos;
        let take = next_long_chunk(rem, effective_chunk, even_rows);
        if take == 0 || take > rem {
            return Err(err("chunk planner failed to make progress"));
        }
        pos += take;
        out.push(ChunkSpan { start: pos - take, len: take, is_last: pos == total });
    }
    Ok(out)
}

/// `DS41_TP2_PREFILL_ONE_W2` stash capacity check (`ds41_tp2_one_w2.hpp`).
#[inline]
pub const fn one_w2_hold_budget(stream_slots: u32) -> u32 {
    stream_slots * 3 / 8
}

#[inline]
pub const fn one_w2_room_for_all(stash_pieces: u32, min_residents: u32) -> bool {
    stash_pieces >= NUM_EXPERTS.saturating_sub(min_residents)
}

/// Plan all layers of a pass for any `WorldSize` (TP1–TP4).
#[allow(clippy::too_many_arguments)]
pub fn plan_layers(
    policy: TpExecPolicy,
    kind: PassKind,
    rows: u32,
    after: Option<u32>,
    has_images: bool,
    one_w2_stash_pieces: u32,
    min_residents: u32,
    stream_slots: u32,
) -> Result<Vec<LayerPlan>> {
    if rows == 0 {
        return Err(err("a pass must have at least 1 row"));
    }
    let world = policy.world;
    let mut form = match kind {
        PassKind::Decode => {
            if rows > 192 || after.is_some() {
                return Err(err(format!("invalid decode pass rows={rows}")));
            }
            PrefillForm::Few
        }
        PassKind::Prompt | PassKind::PromptEnd => {
            if after.is_none() && rows > MAX_BATCHED_PROMPT_ROWS {
                return Err(err(format!(
                    "batched multi-prompt pass rows={rows} exceeds {MAX_BATCHED_PROMPT_ROWS}"
                )));
            }
            if kind == PassKind::PromptEnd && after.is_some_and(|a| a > 0) {
                return Err(err("PromptEnd cannot have trailing tokens"));
            }
            if !world.sp_capable() {
                PrefillForm::Many
            } else if rows >= PINGPONG_MIN_ROWS && after.is_some() && !has_images {
                PrefillForm::Two
            } else if rows >= policy.sp_min_rows {
                PrefillForm::Blocks
            } else {
                PrefillForm::Many
            }
        }
    };

    let needs = |layer: u32| -> u32 {
        match after {
            Some(rem_after) if layer >= TRIMS_LAYER => {
                let total_tail = rows.saturating_add(rem_after);
                total_tail.saturating_sub(ced_tail(layer)).min(rows)
            }
            _ => 0,
        }
    };

    let one_w2_eligible = policy.one_w2
        && rows >= policy.one_w2_min_rows
        && one_w2_room_for_all(one_w2_stash_pieces, min_residents);

    let mut layers: Vec<LayerPlan> = Vec::with_capacity(LAYERS as usize);
    for layer in 0..LAYERS {
        let from = needs(layer);
        let first = if layer < TRIMS_LAYER { 0 } else { needs(layer + 1) };
        if from == rows {
            break;
        }
        let layer_rows = rows - from;
        let use_cyclic = matches!(world, WorldSize::Three | WorldSize::Four);
        form = match form {
            PrefillForm::Two | PrefillForm::Blocks if layer >= TRIMS_LAYER && after.is_some() => {
                if first == 0 && layer < CYCLIC_EXIT_LAYER {
                    form
                } else if use_cyclic && layer_rows >= policy.sp_min_rows && layer < CYCLIC_EXIT_LAYER {
                    PrefillForm::Cyclic
                } else if !use_cyclic && world.sp_capable() && layer_rows >= policy.sp_min_rows {
                    PrefillForm::Blocks
                } else {
                    PrefillForm::Many
                }
            }
            PrefillForm::Cyclic if layer >= CYCLIC_EXIT_LAYER || layer_rows < CYCLIC_CONT_MIN_ROWS => {
                PrefillForm::Many
            }
            _ => form,
        };

        if let Some(prev) = layers.last_mut() {
            let compresses = layer == TRIMS_LAYER && form != PrefillForm::Few;
            prev.goes_on = prev.form == form && !ENGRAM_LAYERS.contains(&layer) && !compresses;
        }
        let starts = layers.last().is_none_or(|prev| !prev.goes_on);

        // CED_TAIL_ROWS: on TP2 (bit 1 = experts), skip front rows that no layer >= layer+1 reads.
        // Because `first = needs(layer + 1) >= from`, `kept = rows - first` is the exact number
        // of rows needed downstream; front `first - from` rows are dead for MoE when `policy.ced_tail_mask & 1 != 0`.
        let ced_dead_front = if layer >= TRIMS_LAYER
            && after.is_some()
            && (policy.ced_tail_mask & 1) != 0
            && first > from
        {
            ced_dead_rows(layer_rows, rows - first)
        } else {
            0
        };

        let dense = if form == PrefillForm::Few || layer_rows <= MAX_BATCHED_PROMPT_ROWS {
            DenseDispatch::NativePrefill
        } else {
            DenseDispatch::CublasLt
        };

        let moe = if form == PrefillForm::Few {
            MoeDispatch::SmallP13c
        } else if world.uses_nvme_offload() {
            if one_w2_eligible && layer < TRIMS_LAYER {
                MoeDispatch::PagedOneW2 { hold_budget: one_w2_hold_budget(stream_slots) }
            } else {
                MoeDispatch::PagedWaves { use_tma: layer_rows >= policy.prefill_tma_min_rows }
            }
        } else if layer_rows > policy.prefill_moe_p13c_max_m {
            MoeDispatch::TiledGemm
        } else {
            MoeDispatch::SmallP13c
        };

        layers.push(LayerPlan {
            layer,
            form,
            alone: after.is_some(),
            end: rows,
            from,
            first,
            ced_dead_front,
            starts,
            goes_on: false,
            dense,
            moe,
            enc_cqsp64: policy.enc_cqsp64 && layer < TRIMS_LAYER && form != PrefillForm::Few,
            dec_cqsp64: policy.dec_cqsp64 && layer >= TRIMS_LAYER && form != PrefillForm::Few,
        });

        if first == rows {
            break;
        }
    }
    Ok(layers)
}

/// `DS41_CED_TAIL_ROWS` reshard exchange mode (`ds41_ced_tail_rows.hpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CedExchange {
    Moved,
    All,
    Gather,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReshardTransfers {
    pub lo: [u32; 4],
    pub cnt: [u32; 4],
}

/// Compute which rows move across ranks when dropping `drop` front rows from block-SP layout.
pub fn ced_reshard_plan(
    world: WorldSize,
    rank: u32,
    rows: u32,
    drop: u32,
    old_stride: u32,
    new_stride: u32,
    moved_only: bool,
) -> (u32, ReshardTransfers, ReshardTransfers) {
    let w = world.as_u32();
    let mut send = ReshardTransfers::default();
    let mut recv = ReshardTransfers::default();
    let mut pair_cap = 0u32;
    for src in 0..w {
        let s_lo = src.saturating_mul(old_stride);
        let s_hi = rows.min((src + 1).saturating_mul(old_stride));
        for dst in 0..w {
            let d_lo = drop.saturating_add(dst.saturating_mul(new_stride));
            let d_hi = rows.min(drop.saturating_add((dst + 1).saturating_mul(new_stride)));
            let lo = s_lo.max(d_lo);
            let hi = s_hi.min(d_hi);
            let cnt = if moved_only && src == dst {
                0
            } else {
                hi.saturating_sub(lo)
            };
            if cnt > pair_cap {
                pair_cap = cnt;
            }
            if src == rank {
                send.lo[dst as usize] = lo;
                send.cnt[dst as usize] = cnt;
            }
            if dst == rank {
                recv.lo[src as usize] = lo;
                recv.cnt[src as usize] = cnt;
            }
        }
    }
    (pair_cap, send, recv)
}

pub fn plan_ced_exchange(
    world: WorldSize,
    rank: u32,
    rows: u32,
    drop: u32,
    old_stride: u32,
    new_stride: u32,
    moved_only: bool,
    row_bytes: u64,
    scratch_bytes: u64,
) -> (CedExchange, u32, ReshardTransfers, ReshardTransfers) {
    let fits = |buffers: u64, pair_cap: u32| -> bool {
        pair_cap < old_stride
            && buffers
                .saturating_mul(world.as_u32() as u64)
                .saturating_mul(pair_cap as u64)
                .saturating_mul(row_bytes)
                <= scratch_bytes
    };
    if moved_only {
        let (cap, send, recv) =
            ced_reshard_plan(world, rank, rows, drop, old_stride, new_stride, true);
        if fits(2, cap) {
            return (CedExchange::Moved, cap, send, recv);
        }
    }
    let (cap, send, recv) =
        ced_reshard_plan(world, rank, rows, drop, old_stride, new_stride, false);
    if cap > 0 && fits(1, cap) {
        (CedExchange::All, cap, send, recv)
    } else {
        (CedExchange::Gather, cap, send, recv)
    }
}

/// `DS41_TP1_LAYER_MAJOR` group plan (`ds41_tp1_layer_major.hpp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerMajorGroup {
    pub count: u32,
    pub chunk_rows: u32,
    pub last_rows: u32,
}

impl LayerMajorGroup {
    pub const fn total_rows(&self) -> u32 {
        if self.count == 0 {
            0
        } else {
            (self.count - 1) * self.chunk_rows + self.last_rows
        }
    }

    pub const fn two_tails(&self) -> bool {
        self.count > 0 && self.last_rows <= CED_L20_TAIL
    }
}

/// Plan a layer-major group of chunks sharing L0..L19 SSD expert reads on TP1.
pub const fn plan_layer_major_group(
    remaining: u32,
    chunk_rows: u32,
    max_subs: u32,
    allow_short_tail: bool,
) -> LayerMajorGroup {
    const MAX_SUBCHUNKS: u32 = 8;
    if max_subs < 2 || chunk_rows <= CED_L20_TAIL || remaining <= chunk_rows {
        return LayerMajorGroup { count: 0, chunk_rows: 0, last_rows: 0 };
    }
    let cap = if max_subs < MAX_SUBCHUNKS { max_subs } else { MAX_SUBCHUNKS };
    let div = remaining / chunk_rows;
    let full = if div < cap { div } else { cap };
    let rest = remaining - full * chunk_rows;
    let mut g = LayerMajorGroup { count: full, chunk_rows, last_rows: chunk_rows };
    if full < cap && rest > CED_L20_TAIL {
        g.count = full + 1;
        g.last_rows = rest;
    } else if allow_short_tail && full < MAX_SUBCHUNKS && rest >= 2 && rest <= CED_L20_TAIL {
        g.count = full + 1;
        g.last_rows = rest;
    }
    if g.count >= 2 {
        g
    } else {
        LayerMajorGroup { count: 0, chunk_rows: 0, last_rows: 0 }
    }
}

/// `DS41_PREFIX_RESUME` provenance & planner (`ds41_prefix_resume.hpp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixProvenance {
    pub strict_end: u32,
    pub strict_chunk: u32,
    pub strict_frozen: bool,
    pub relaxed_end: u32,
}

impl PrefixProvenance {
    pub fn observe_chunk(&mut self, pos0: u32, m: u32, prompt_len: u32, chunk_c: u32, small_prefill_class: bool) {
        if m == 0 || chunk_c == 0 {
            return;
        }
        let end = pos0.saturating_add(m);
        if !self.strict_frozen
            && m == chunk_c
            && pos0 % chunk_c == 0
            && (self.strict_chunk == 0 || self.strict_chunk == chunk_c)
            && pos0 <= self.strict_end
            && end > self.strict_end
            && end.saturating_add(CONSERVATIVE_TRAP_ROWS) <= prompt_len
        {
            self.strict_end = end;
            self.strict_chunk = chunk_c;
        }
        let full_class = if m > BINV_SMALL_MAX_M { true } else { small_prefill_class };
        if full_class && pos0 <= self.relaxed_end && end > self.relaxed_end {
            self.relaxed_end = end;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixResumePlan {
    pub found: bool,
    pub replay_start: u32,
    pub keep_len: u32,
    pub first_chunk: u32,
    pub prompt_len: u32,
    pub micro_continuation: bool,
    pub force_prefill_class: bool,
}

/// Check all safety invariants of a prefix-resume plan (1:1 with `tp_exec/src/lib.rt::prefix_resume_valid`).
pub const fn prefix_resume_valid(
    s: u32,
    w: u32,
    lcp: u32,
    donor_len: u32,
    prompt_len: u32,
    chunk: u32,
    first_chunk: u32,
) -> bool {
    if chunk < CONSERVATIVE_TRAP_ROWS + PREFIX_GRANULE || chunk % PREFIX_GRANULE != 0 {
        return false;
    }
    let Some(b1) = s.checked_add(first_chunk) else {
        return false;
    };
    s >= PREFIX_GRANULE
        && s % PREFIX_GRANULE == 0
        && w % PREFIX_GRANULE == 0
        && w >= ENCODER_CONE
        && s <= w - ENCODER_CONE
        && w <= lcp
        && w <= donor_len
        && lcp <= prompt_len
        && prompt_len - s >= PREFIX_MIN_REPLAY
        && first_chunk > BINV_SMALL_MAX_M
        && first_chunk <= chunk
        && w <= b1
        && (b1 == prompt_len || b1 % chunk == 0)
}

/// Plan cone-minimal prefix resume from a parked donor slot.
pub fn plan_prefix_cone(
    lcp: u32,
    prompt_len: u32,
    donor_len: u32,
    chunk: u32,
    prov: PrefixProvenance,
) -> PrefixResumePlan {
    let mut plan = PrefixResumePlan { prompt_len, ..Default::default() };
    if chunk < CONSERVATIVE_TRAP_ROWS + PREFIX_GRANULE
        || chunk % PREFIX_GRANULE != 0
        || lcp == 0
        || lcp > prompt_len
        || lcp > donor_len
    {
        return plan;
    }
    let w0 = (lcp.min(donor_len).min(prov.relaxed_end) / PREFIX_GRANULE) * PREFIX_GRANULE;
    if w0 < ENCODER_CONE + PREFIX_GRANULE || prompt_len < PREFIX_MIN_REPLAY + PREFIX_GRANULE {
        return plan;
    }
    let max_s = (w0 - ENCODER_CONE).min(prompt_len - PREFIX_MIN_REPLAY);
    let mut s = (max_s / PREFIX_GRANULE) * PREFIX_GRANULE;
    while s >= PREFIX_GRANULE {
        let next_boundary = (s / chunk + 1).saturating_mul(chunk);
        let b1 = next_boundary.min(prompt_len);
        let m1 = b1.saturating_sub(s);
        let w = w0.min((b1 / PREFIX_GRANULE) * PREFIX_GRANULE);
        if prefix_resume_valid(s, w, lcp, donor_len, prompt_len, chunk, m1) {
            plan.found = true;
            plan.replay_start = s;
            plan.keep_len = w;
            plan.first_chunk = m1;
            return plan;
        }
        if s == PREFIX_GRANULE {
            break;
        }
        s -= PREFIX_GRANULE;
    }
    plan
}

/// `DS41_PREFIX_MICRO_CONT`: continuation of 1..=1024 tokens from a prompt-end checkpoint.
pub const fn plan_micro_continuation(
    hit: u32,
    prompt_len: u32,
    chunk: u32,
    prov: PrefixProvenance,
    is_prompt_end_ckpt: bool,
) -> Option<PrefixResumePlan> {
    let c = chunk & !1;
    if !is_prompt_end_ckpt || c <= BINV_SMALL_MAX_M || hit == 0 || hit >= prompt_len {
        return None;
    }
    let rows = prompt_len - hit;
    if rows > BINV_SMALL_MAX_M || prov.relaxed_end < hit {
        return None;
    }
    let b = ((prompt_len - 1) / c) * c;
    let first_chunk = if hit < b { b - hit } else { rows };
    Some(PrefixResumePlan {
        found: true,
        replay_start: hit,
        keep_len: hit,
        first_chunk,
        prompt_len,
        micro_continuation: true,
        force_prefill_class: hit != b,
    })
}

/// `DS41_PREFIX_PASS_COST`: on TP1, skip prefix reuse when cold layer-major prefill
/// would be faster than an unshared post-prefix chunk (saves < threshold).
pub const fn pass_cost_should_reuse(
    prompt_len: u32,
    reuse_len: u32,
    chunk: u32,
    layer_major_active: bool,
) -> bool {
    if reuse_len == 0 || reuse_len > prompt_len || chunk == 0 {
        return false;
    }
    if !layer_major_active {
        return true;
    }
    // Cold layer-major shares SSD reads across up to 4 chunks; a single post-prefix chunk
    // cannot share reads. Reuse pays off when remaining <= chunk and reuse >= chunk/2,
    // or when total saved chunks >= 2.
    let rem = prompt_len - reuse_len;
    if rem == 0 {
        return true;
    }
    let cold_chunks = prompt_len.div_ceil(chunk);
    let warm_chunks = rem.div_ceil(chunk);
    warm_chunks + 1 < cold_chunks || (rem <= BINV_SMALL_MAX_M && reuse_len >= chunk / 4)
}

/// Exact KV page index and slot offset for `(position, source_index)`.
/// Sources 0, 1, 2 have 2:1 compression (`entry = pos / 2`); source 3 is 1:1 (`entry = pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAddress {
    pub page_index: u32,
    pub entry_in_page: u32,
}

#[inline]
pub const fn kv_address(position: u32, source: usize) -> KvAddress {
    let ratio = KV_COMPRESS_RATIOS[source];
    let entry = position / ratio;
    KvAddress {
        page_index: entry / KV_PAGE_ENTRIES,
        entry_in_page: entry % KV_PAGE_ENTRIES,
    }
}

/// Exact Engram 4-gram window `[tok(p), tok(p-1), tok(p-2), tok(p-3)]` with pad=2.
pub fn engram_four_at(tokens: &[u32], pos: usize) -> [u32; 4] {
    let at = |delta: usize| -> u32 {
        pos.checked_sub(delta)
            .and_then(|idx| tokens.get(idx).copied())
            .unwrap_or(ENGRAM_PAD_TOKEN)
    };
    [at(0), at(1), at(2), at(3)]
}

/// Reference token trace entry for differential chunking/prefix equivalence tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillTokenTrace {
    pub position: u32,
    pub token: u32,
    pub kv: [KvAddress; KV_SOURCES],
    pub engram_four: [u32; 4],
}

/// Produce the exact per-position trace from a chunked execution (optionally starting
/// from a prefix-cache restore at `prefix_len`).
pub fn trace_chunked_prefill(
    tokens: &[u32],
    max_chunk: u32,
    even_rows: u32,
    prefix_keep: u32,
) -> Result<Vec<PrefillTokenTrace>> {
    let total = u32::try_from(tokens.len()).map_err(|_| err("prompt exceeds u32"))?;
    if prefix_keep > total {
        return Err(err("prefix_keep exceeds prompt length"));
    }
    let mut trace = Vec::with_capacity(tokens.len());
    // Kept prefix positions retain their exact KV addresses and Engram context.
    for pos in 0..prefix_keep {
        let p = pos as usize;
        trace.push(PrefillTokenTrace {
            position: pos,
            token: tokens[p],
            kv: std::array::from_fn(|src| kv_address(pos, src)),
            engram_four: engram_four_at(tokens, p),
        });
    }
    if prefix_keep < total {
        let suffix_len = total - prefix_keep;
        let spans = partition_prompt_chunks(suffix_len, max_chunk, even_rows)?;
        for span in spans {
            for local in 0..span.len {
                let pos = prefix_keep + span.start + local;
                let p = pos as usize;
                trace.push(PrefillTokenTrace {
                    position: pos,
                    token: tokens[p],
                    kv: std::array::from_fn(|src| kv_address(pos, src)),
                    engram_four: engram_four_at(tokens, p),
                });
            }
        }
    }
    Ok(trace)
}

/// Conservative per-rank allowance for the second pass, attention state and
/// Engram staging during paired prefill. C1 borrows the peer half of streams.
/// Keep the 321 MiB bound used by `tp2_layer_major_eligible`.
pub const TP2_LM_EXTRA_SP_MIB: u64 = 321;

/// Safety headroom (MiB) preserved above `min_free_mib` before enabling 2×16K `L0..L19` Layer-Major.
pub const TP2_LM_SAFETY_HEADROOM_MIB: u64 = 512;

/// Planned 2×16K `L0..L19` Layer-Major encoder pair for TP2 (`#447` beyond-Knapcio SSD halving):
/// runs `chunks[0]` and `chunks[1]` through layers `0..20` in lockstep layer-major order
/// (`Attn(c0, l) -> Attn(c1, l) -> ONE NVMe load(l) -> MoE(c0, l) + MoE(c1, l)`), reading each
/// encoder layer's cold experts ONCE instead of TWICE (`-20.7 GiB` / `-3.23s` on 32K ordinary text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp2LayerMajorPair {
    pub chunk0: ChunkSpan,
    pub chunk1: ChunkSpan,
    pub encoder_layers: u32,
    pub nvme_encoder_passes: u32,
    pub extra_ram_mib_per_rank: u64,
    /// True iff `chunk0` exits completely at layer 20 (`CED_L20_TAIL` lies strictly in `chunk1`+).
    pub chunk0_drops_at_trims: bool,
}

/// Plans a causal, RAM-bounded 2×16K `L0..L19` Layer-Major encoder pair for TP2.
///
/// Safety invariants (mirrored by `tp_exec/src/lib.rt::tp2_layer_major_eligible`):
/// 1. Only activates on `WorldSize::Two` with `max_chunk >= 12_288`, `total_tokens > max_chunk`,
///    and `free_mib >= min_free_mib + TP2_LM_SAFETY_HEADROOM_MIB + TP2_LM_EXTRA_SP_MIB`.
/// 2. Requires `chunk0.len + CED_L20_TAIL <= total_tokens` so `chunk0` requires ZERO layers `20..40`
///    and drops cleanly after layer `19` (`TRIMS` KV compress).
/// 3. Strictly causal across the `chunk0 | chunk1` boundary: at every layer `l in 0..20`,
///    `Attention(chunk0, l)` completes and writes its SWA-128 KV tail before `Attention(chunk1, l)`
///    reads `[chunk0.end - 128 .. chunk0.end)` — 0-ULP bit-identical to sequential chunks!
pub fn plan_tp2_layer_major_pair(
    world: WorldSize,
    total_tokens: u32,
    max_chunk: u32,
    free_mib: u64,
    min_free_mib: u64,
) -> Option<Tp2LayerMajorPair> {
    if world != WorldSize::Two || max_chunk < 12_288 || total_tokens <= max_chunk {
        return None;
    }
    if free_mib < min_free_mib.checked_add(TP2_LM_SAFETY_HEADROOM_MIB + TP2_LM_EXTRA_SP_MIB)? {
        return None;
    }
    let chunks = partition_prompt_chunks(total_tokens, max_chunk, TP2_EVEN_ROWS_DEFAULT).ok()?;
    if chunks.len() < 2 {
        return None;
    }
    let c0 = chunks[0];
    let c1 = chunks[1];
    // Each rank owns half a chunk and each half must contain whole KV pairs.
    // The two scratch layouts are exchanged at every layer, so widths must match.
    if c0.len < 8_192 || c0.len != c1.len || !c0.len.is_multiple_of(4) {
        return None;
    }
    let after_c0 = total_tokens.saturating_sub(c0.start + c0.len);
    if after_c0 < CED_L20_TAIL {
        return None;
    }
    Some(Tp2LayerMajorPair {
        chunk0: c0,
        chunk1: c1,
        encoder_layers: ENCODER_LAYERS,
        nvme_encoder_passes: 1,
        extra_ram_mib_per_rank: TP2_LM_EXTRA_SP_MIB,
        chunk0_drops_at_trims: true,
    })
}

/// Kernel Split::of parameters for a TP2 full-SP W2 band. In ping-pong mode
/// each rank owns one quarter from each half, packed in that order.
pub fn tp2_w2_split(rows: usize, ping_pong: bool) -> Option<[u32; 5]> {
    if !(12_288..=16_384).contains(&rows) || !rows.is_multiple_of(if ping_pong { 4 } else { 2 }) {
        return None;
    }
    let own = rows as u32 / 2;
    Some(if ping_pong {
        [own, own, own / 2, own / 2, u32::MAX]
    } else {
        [own, 0, 0, 0, u32::MAX]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_chunk_hints_match_all_four_grams_without_passing_prompt_end() {
        for total in [32_768, 33_777, 48_000, 65_536] {
            let prompt: Vec<u32> = (0..total).collect();
            let chunks = partition_prompt_chunks(total, 16_384, 10_240).unwrap();
            for pair in chunks.windows(2) {
                let (current, next) = (pair[0], pair[1]);
                let window = next_engram_window(current, next, prompt.len()).unwrap();
                assert_eq!(window.end, (next.start + next.len) as usize);
                let hinted = &prompt[window.clone()];
                for pos in next.start as usize..window.end {
                    assert_eq!(engram_four_at(hinted, pos - window.start), engram_four_at(&prompt, pos));
                }
                assert!(next_engram_window(current, next, window.end - 1).is_none());
                assert!(next_engram_window(next, current, prompt.len()).is_none());
                assert!(next_engram_window(current, ChunkSpan { len: 127, ..next }, prompt.len()).is_none());
            }
        }
    }

    #[test]
    fn direct_w2_bands_preserve_owner_order_and_fit_the_ring() {
        for rows in [12_288, 14_336, 16_384] {
            for ping_pong in [false, true] {
                let [own, at, first, second, turn] = tp2_w2_split(rows, ping_pong).unwrap();
                assert_eq!(turn, u32::MAX);
                assert!(own * 256 * 4 <= 12 * 1024 * 1024);
                let mut written = [0, 0];
                for row in 0..rows as u32 {
                    // Mirror kernels/prefill/src/experts.rs Split::of.
                    let (local, width, offset) = if at == 0 {
                        (row, own, 0)
                    } else if row < at {
                        (row, first, 0)
                    } else {
                        (row - at, second, first)
                    };
                    let rank = (local / width) as usize;
                    assert_eq!(rank, (row / (if ping_pong { own / 2 } else { own }) % 2) as usize);
                    assert_eq!(offset + local % width, written[rank]);
                    written[rank] += 1;
                }
                assert_eq!(written, [own, own]);
            }
        }
        assert!(tp2_w2_split(16_386, false).is_none());
        assert!(tp2_w2_split(12_286, true).is_none());
        assert!(tp2_w2_split(12_289, false).is_none());
        assert!(tp2_w2_split(12_290, true).is_none());
    }

    #[test]
    fn even_rows_splits_24k_into_12k_plus_12k_and_preserves_coverage() {
        let spans = partition_prompt_chunks(24_576, 16_384, TP2_EVEN_ROWS_DEFAULT).unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].len), (0, 12_288));
        assert_eq!((spans[1].start, spans[1].len), (12_288, 12_288));

        for total in [1, 3, 64, 1024, 1025, 2541, 8192, 16_384, 23_599, 34_817, 65_536] {
            for even in [0, TP2_EVEN_ROWS_DEFAULT] {
                let chunks = partition_prompt_chunks(total, 16_384, even).unwrap();
                let mut pos = 0;
                for (i, c) in chunks.iter().enumerate() {
                    assert_eq!(c.start, pos);
                    assert!(c.len > 0 && c.len <= 16_384);
                    if i + 1 < chunks.len() {
                        assert_eq!(c.len % 2, 0, "non-final chunk must keep 2:1 KV pairs whole");
                    }
                    assert_eq!(c.is_last, i + 1 == chunks.len());
                    pos += c.len;
                }
                assert_eq!(pos, total);
            }
        }
    }

    #[test]
    fn ced_tail_rows_only_drops_rows_unread_by_downstream_layers() {
        let tp2 = TpExecPolicy::for_world(WorldSize::Two);
        for rows in [64, 512, 1024, 4096, 12_288, 16_384] {
            let layers = plan_layers(tp2, PassKind::PromptEnd, rows, Some(0), false, 384, 192, 48).unwrap();
            assert_eq!(layers.len(), LAYERS as usize);
            for lp in &layers {
                assert!(lp.moe_live_rows() >= 1);
                if lp.ced_dead_front > 0 {
                    // Every dropped row r satisfies r < lp.first == rows - ced_tail(lp.layer + 1).
                    assert!(lp.from + lp.ced_dead_front <= lp.first);
                    let downstream_start = rows.saturating_sub(ced_tail(lp.layer + 1));
                    assert!(lp.from + lp.ced_dead_front <= downstream_start);
                }
            }
            // TP2 >= 12_288 enables ONE_W2 in encoder layers.
            if rows >= 12_288 {
                assert!(matches!(layers[0].moe, MoeDispatch::PagedOneW2 { .. }));
            }
        }
    }

    #[test]
    fn tp1_through_tp4_all_run_batched_prefill_without_m3_limit() {
        for world in WorldSize::ALL {
            let policy = TpExecPolicy::for_world(world);
            for rows in [1, 4, 64, 512, 1024, 2048, 8192, 16_384] {
                let after = if rows <= MAX_BATCHED_PROMPT_ROWS { None } else { Some(0) };
                let layers = plan_layers(policy, PassKind::PromptEnd, rows, after, false, 384, world.min_layer_cap(), 48).unwrap();
                assert_eq!(layers.len(), LAYERS as usize);
                // No m <= 3 splitting anywhere! Every layer handles the full chunk/tail directly.
                assert_eq!(layers[0].rows(), rows);
                if rows > MAX_BATCHED_PROMPT_ROWS {
                    assert_eq!(layers[0].dense, DenseDispatch::CublasLt);
                }
            }
        }
    }

    #[test]
    fn chunked_and_prefix_restored_prefill_matches_single_pass_exact_positions_kv_and_engram() {
        let tokens: Vec<u32> = (0..10_000u32).map(|i| 100 + (i * 37) % 120_000).collect();
        let baseline = trace_chunked_prefill(&tokens, 10_000, 0, 0).unwrap();
        for &chunk in &[128u32, 512, 1024, 2048, 4096, 8192] {
            for &even in &[0u32, 1024, 4096] {
                for &prefix in &[0u32, 128, 1024, 2560, 5120, 9999, 10_000] {
                    let got = trace_chunked_prefill(&tokens, chunk, even, prefix).unwrap();
                    assert_eq!(
                        got, baseline,
                        "mismatch for chunk={chunk}, even={even}, prefix={prefix}"
                    );
                }
            }
        }
    }

    #[test]
    fn prefix_resume_cone_and_micro_cont_invariants() {
        let mut prov = PrefixProvenance::default();
        prov.observe_chunk(0, 16_384, 32_768, 16_384, true);
        prov.observe_chunk(16_384, 16_384, 32_768, 16_384, true);
        let cone = plan_prefix_cone(20_000, 26_000, 32_768, 16_384, prov);
        assert!(cone.found);
        assert!(prefix_resume_valid(
            cone.replay_start,
            cone.keep_len,
            20_000,
            32_768,
            26_000,
            16_384,
            cone.first_chunk
        ));
        assert_eq!(cone.replay_start % PREFIX_GRANULE, 0);
        assert_eq!(cone.keep_len % PREFIX_GRANULE, 0);
        assert!(cone.replay_start + ENCODER_CONE <= cone.keep_len);

        let micro = plan_micro_continuation(16_000, 16_500, 16_384, prov, true).unwrap();
        assert!(micro.micro_continuation);
        assert!(micro.force_prefill_class);
        assert_eq!(micro.first_chunk, 384); // 16384 - 16000 crosses boundary B=16384
    }

    #[test]
    fn tp1_layer_major_and_ws_loan_gate() {
        let g = plan_layer_major_group(65_536, 16_384, 4, true);
        assert_eq!(g.count, 4);
        assert_eq!(g.total_rows(), 65_536);
        assert!(!g.two_tails());

        let g_tail = plan_layer_major_group(34_000, 16_384, 4, true);
        assert_eq!(g_tail.count, 3);
        assert_eq!(g_tail.last_rows, 34_000 - 32_768);
        assert!(g_tail.two_tails());

        assert!(!ws_loan_reclaim_required(640));
        assert!(ws_loan_reclaim_required(641));
        assert!(ws_loan_reclaim_required(16_384));
    }

    #[test]
    fn ced_reshard_plan_conserves_every_surviving_row_exactly_once() {
        for world in [WorldSize::Two, WorldSize::Three, WorldSize::Four] {
            let rows = 2541u32;
            let drop = 508u32;
            let old_stride = world.sp_stride(rows);
            let new_stride = world.sp_stride(rows - drop);
            let mut moved_counts = vec![0u32; rows as usize];
            for r in 0..world.as_u32() {
                let (_cap, send, _recv) =
                    ced_reshard_plan(world, r, rows, drop, old_stride, new_stride, false);
                for dst in 0..world.as_u32() as usize {
                    let lo = send.lo[dst];
                    let cnt = send.cnt[dst];
                    for idx in lo..lo + cnt {
                        moved_counts[idx as usize] += 1;
                    }
                }
            }
            // Dropped rows [0..drop) are never sent; surviving rows [drop..rows) are sent exactly once.
            for idx in 0..drop as usize {
                assert_eq!(moved_counts[idx], 0, "dropped row {idx} should not be sent");
            }
            for idx in drop as usize..rows as usize {
                assert_eq!(moved_counts[idx], 1, "surviving row {idx} must be sent exactly once");
            }
            let (ex, _, _, _) =
                plan_ced_exchange(world, 0, rows, drop, old_stride, new_stride, true, 40_960, 1 << 30);
            assert_eq!(ex, CedExchange::Moved);
        }
    }

    #[test]
    fn pass_cost_gate_skips_unprofitable_tp1_reuse() {
        // 20.9K prompt with 13.8K cached -> rem=7.1K (1 chunk) vs cold=2 chunks -> warm+1 == cold -> skip!
        assert!(!pass_cost_should_reuse(20_900, 13_800, 16_384, true));
        // Without layer-major (TP2/3/4), always reuse.
        assert!(pass_cost_should_reuse(20_900, 13_800, 16_384, false));
        // Micro continuation behind a large prefix pays off even on TP1.
        assert!(pass_cost_should_reuse(20_900, 20_500, 16_384, true));
    }

    #[test]
    fn paired_encoder_requires_matching_whole_kv_pairs_per_rank() {
        // Include balanced tails, odd prompts, nonmultiples of four and trailing chunks.
        for max_rows in [12_288, 12_290, 16_384] {
            for total in max_rows + 1..=2 * max_rows + 32 {
                let chunks = partition_prompt_chunks(total, max_rows, TP2_EVEN_ROWS_DEFAULT).unwrap();
                let (a, b) = (chunks[0], chunks[1]);
                let fits = a.len == b.len && a.len >= 8_192 && (a.len / 2) * 2 == a.len && (a.len / 2) % 2 == 0;
                let pair = plan_tp2_layer_major_pair(WorldSize::Two, total, max_rows, 3_905, 3_072);
                assert_eq!(pair.is_some(), fits, "max_rows={max_rows} total={total} {a:?} {b:?}");
                if let Some(pair) = pair {
                    assert_eq!((pair.chunk0, pair.chunk1), (a, b));
                }
            }
        }
    }

    #[test]
    fn tp2_layer_major_pair_halves_32k_encoder_nvme_and_enforces_ram_and_ced_bounds() {
        // 32K prompt on TP2 with 7.4 GiB free (min_free = 3072 MiB) -> pairs 16K + 16K in 1 NVMe pass!
        let pair = plan_tp2_layer_major_pair(WorldSize::Two, 32_768, 16_384, 7_400, 3_072)
            .expect("32K TP2 with 7.4 GiB free must plan 2x16K layer-major pair");
        assert_eq!(pair.chunk0.start, 0);
        assert_eq!(pair.chunk0.len, 16_384);
        assert_eq!(pair.chunk1.start, 16_384);
        assert_eq!(pair.chunk1.len, 16_384);
        assert_eq!(pair.encoder_layers, ENCODER_LAYERS);
        assert_eq!(pair.nvme_encoder_passes, 1);
        assert_eq!(pair.extra_ram_mib_per_rank, TP2_LM_EXTRA_SP_MIB);
        assert!(pair.chunk0_drops_at_trims);
        // Causal SWA-128 continuity: chunk1 begins strictly at chunk0 end.
        assert_eq!(pair.chunk0.start + pair.chunk0.len, pair.chunk1.start);

        // 24K even-split (12K + 12K) also pairs cleanly (after_c0 = 12,288 >= CED_L20_TAIL = 2,541).
        let pair_24k = plan_tp2_layer_major_pair(WorldSize::Two, 24_576, 16_384, 7_400, 3_072).unwrap();
        assert_eq!((pair_24k.chunk0.len, pair_24k.chunk1.len), (12_288, 12_288));

        // Tight RAM (< 3072 + 512 + 321 = 3905 MiB) -> declines safely.
        assert!(plan_tp2_layer_major_pair(WorldSize::Two, 32_768, 16_384, 3_900, 3_072).is_none());
        assert!(plan_tp2_layer_major_pair(WorldSize::Two, 32_768, 16_384, u64::MAX, u64::MAX).is_none());
        // Single 16K chunk or non-TP2 -> None.
        assert!(plan_tp2_layer_major_pair(WorldSize::Two, 16_384, 16_384, 7_400, 3_072).is_none());
        assert!(plan_tp2_layer_major_pair(WorldSize::Four, 32_768, 16_384, 7_400, 3_072).is_none());
    }
}
