//! Unified TP1–TP4 tensor-parallel sharding geometry, feature policy, and
//! cross-track interface contracts (`PARITY_PLAN.md` Section 5).
//!
//! Mirrors `include/ds41_tp_layout.hpp` and `include/ds41_tp_policy.hpp` in
//! `ds41-fast` v0.19.0.

use crate::err;
use mover_common::error::{Error, Result};
use std::ops::Range;

/// Model constants for DeepSeek-V4.1-Flash-1214.
pub const LAYERS: u32 = 40;
pub const ENCODER_LAYERS: u32 = 20;
pub const HIDDEN: u32 = 5120;
pub const NUM_HEADS: u32 = 64;
pub const O_GROUPS: u32 = 8;
pub const HEADS_PER_GROUP: u32 = 8;
pub const O_LORA_RANK: u32 = 1024;
pub const O_MID_DIM: u32 = O_GROUPS * O_LORA_RANK; // 8192
pub const NUM_EXPERTS: u32 = 384;
pub const TOP_K: u32 = 6;
pub const MOE_INTER_TOTAL: u32 = 2304;
pub const VOCABULARY: u32 = 129_280;
pub const SCALE_BLOCK: u32 = 32;
pub const ENGRAM_HASH_COLS: u32 = 24;
pub const ENGRAM_LAYERS: [u32; 2] = [1, 14];
pub const SWA_WINDOW: u32 = 128;
pub const KV_PAGE_ENTRIES: u32 = 64;
pub const KV_SOURCES: usize = 4;
pub const KV_COMPRESS_RATIOS: [u32; KV_SOURCES] = [2, 2, 2, 1];
pub const WS_LOAN_HEAD_ROWS: u32 = 640;

/// Valid tensor-parallel world sizes (`1..=4`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WorldSize {
    One = 1,
    Two = 2,
    Three = 3,
    Four = 4,
}

impl TryFrom<u8> for WorldSize {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::One),
            2 => Ok(Self::Two),
            3 => Ok(Self::Three),
            4 => Ok(Self::Four),
            _ => Err(err(format!("unsupported world_size {value}; expected 1..=4"))),
        }
    }
}

impl WorldSize {
    pub const ALL: [Self; 4] = [Self::One, Self::Two, Self::Three, Self::Four];

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Routed-expert intermediate width per rank (`INNER`).
    #[inline]
    pub const fn inner_per_rank(self) -> u32 {
        match self {
            Self::One => 2304,
            Self::Two => 1152,
            Self::Three => 768,
            Self::Four => 576,
        }
    }

    /// Whether NVMe expert offload is active (`TP1` and `TP2`).
    #[inline]
    pub const fn uses_nvme_offload(self) -> bool {
        matches!(self, Self::One | Self::Two)
    }

    /// Whether RDMA collectives are used (`TP2`, `TP3`, `TP4`).
    #[inline]
    pub const fn uses_rdma(self) -> bool {
        !matches!(self, Self::One)
    }

    /// Minimum resident experts per layer (`min_layer_cap`).
    #[inline]
    pub const fn min_layer_cap(self) -> u32 {
        match self {
            Self::One => 72,
            Self::Two => 192,
            Self::Three | Self::Four => NUM_EXPERTS,
        }
    }

    /// Default average resident experts per layer.
    #[inline]
    pub const fn default_avg_cap(self) -> u32 {
        match self {
            Self::One => 132,
            Self::Two => 267,
            Self::Three | Self::Four => NUM_EXPERTS,
        }
    }

    /// Maximum concurrent request slots (`16` on TP1/TP2, `64` on TP3/TP4).
    #[inline]
    pub const fn max_slots(self) -> u32 {
        match self {
            Self::One | Self::Two => 16,
            Self::Three | Self::Four => 64,
        }
    }

    /// Split `total` into `self` contiguous ranges on multiples of `block`.
    /// Spare blocks go to lowest ranks; tail < block goes to last rank.
    pub const fn split_blocks(self, total: u32, block: u32, rank: u32) -> Range<u32> {
        let w = self.as_u32();
        if rank >= w || total == 0 || block == 0 {
            return 0..0;
        }
        let blocks = total / block;
        let base = blocks / w;
        let spare = blocks % w;
        let lo = rank * base + if rank < spare { rank } else { spare };
        let hi = lo + base + if rank < spare { 1 } else { 0 };
        let start = lo * block;
        let end = if rank + 1 == w { total } else { hi * block };
        start..end
    }

    /// Vocabulary slice owned by `rank`.
    /// TP1: 129,280; TP2: 64,640; TP3: 43,104 / 43,104 / 43,072; TP4: 32,320.
    pub const fn vocab_range(self, rank: u32) -> Range<u32> {
        self.split_blocks(VOCABULARY, SCALE_BLOCK, rank)
    }

    /// Attention output-group slice owned by `rank`.
    pub const fn group_range(self, rank: u32) -> Range<u32> {
        self.split_blocks(O_GROUPS, 1, rank)
    }

    /// Attention head slice owned by `rank`.
    /// TP1: 64; TP2: 32; TP3: 24 / 24 / 16; TP4: 16.
    pub const fn head_range(self, rank: u32) -> Range<u32> {
        let g = self.group_range(rank);
        (g.start * HEADS_PER_GROUP)..(g.end * HEADS_PER_GROUP)
    }

    /// `wo_a` / `wo_b` mid-dim range owned by `rank`.
    pub const fn o_mid_range(self, rank: u32) -> Range<u32> {
        let g = self.group_range(rank);
        (g.start * O_LORA_RANK)..(g.end * O_LORA_RANK)
    }

    /// Engram hash columns owned by `rank`.
    pub const fn engram_cols(self) -> u32 {
        ENGRAM_HASH_COLS / self.as_u32()
    }

    /// Whether sequence-parallel prefill is supported (`W in 2..=4`).
    pub const fn sp_capable(self) -> bool {
        matches!(self, Self::Two | Self::Three | Self::Four)
    }

    /// Sequence-parallel per-rank row stride (`ds41::tp::sp_stride`).
    /// TP4: `ceil(rows / 4)`; TP2 & TP3: rounded up to even so 2:1 KV pairs never straddle ranks;
    /// TP1: `rows`.
    pub const fn sp_stride(self, rows: u32) -> u32 {
        if rows == 0 {
            return 0;
        }
        let w = self.as_u32();
        let s = rows.div_ceil(w);
        match self {
            Self::Two | Self::Three => (s + 1) & !1,
            Self::One | Self::Four => s,
        }
    }

    /// Sequence-parallel row slice owned by `rank` in a chunk of `rows`.
    pub const fn sp_rows(self, rows: u32, rank: u32) -> Range<u32> {
        if rank >= self.as_u32() || rows == 0 {
            return 0..0;
        }
        let s = self.sp_stride(rows);
        let lo = match rank.checked_mul(s) {
            Some(v) if v < rows => v,
            _ => rows,
        };
        let hi = match lo.checked_add(s) {
            Some(v) if v < rows => v,
            _ => rows,
        };
        lo..hi
    }

    /// Alignment of half A in a 2-half ping-pong chunk (`ds41::tp::sp_half_align`).
    pub const fn sp_half_align(self) -> u32 {
        match self {
            Self::Three => 6,
            Self::One | Self::Two | Self::Four => 4,
        }
    }

    /// Cyclic row owner for CED decoder tail (`W in 2..=4`).
    pub const fn cyclic_owner(self, row: u32) -> u32 {
        row % self.as_u32()
    }

    /// Cyclic local slot index of global `row` on its owner rank.
    pub const fn cyclic_slot(self, row: u32) -> u32 {
        row / self.as_u32()
    }

    /// First cyclic local slot of `rank` whose global row is `>= off`.
    pub const fn cyclic_first(self, off: u32, rank: u32) -> u32 {
        let w = self.as_u32();
        if off == 0 || rank >= w {
            return 0;
        }
        (off + w - 1 - rank) / w
    }
}

/// Cross-track Collective ↔ Exec capability contract (`PARITY_PLAN.md` Section 5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveCapabilities {
    pub world_size: u8,
    pub gpu_direct: bool,
    pub graph_capturable: bool,
    pub supports_pdl: bool,
    pub supports_combine_tx: bool,
    pub decoupled_tx_waves: u8,
}

impl CollectiveCapabilities {
    /// Default v0.19.0 capabilities for each topology.
    pub const fn for_world(world: WorldSize) -> Self {
        match world {
            WorldSize::One => Self {
                world_size: 1,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: false,
                decoupled_tx_waves: 0,
            },
            WorldSize::Two => Self {
                world_size: 2,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: true,
                decoupled_tx_waves: 2,
            },
            WorldSize::Three => Self {
                world_size: 3,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: false,
                decoupled_tx_waves: 2,
            },
            WorldSize::Four => Self {
                world_size: 4,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: false,
                decoupled_tx_waves: 2,
            },
        }
    }
}

/// Cross-track Paging ↔ Exec graph & workspace contract (`PARITY_PLAN.md` Section 5.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagingGraphEligibility {
    pub all_resident_hit: bool,
    pub gpu_doorbell_cold: bool,
    pub graph_capturable: bool,
    pub loan_active: bool,
    pub min_layer_cap: u32,
    pub max_single_pass_rows: u32,
}

impl PagingGraphEligibility {
    /// Construct a consistent eligibility snapshot.
    /// `graph_capturable == (all_resident_hit || gpu_doorbell_cold)`.
    pub const fn new(
        all_resident_hit: bool,
        gpu_doorbell_cold: bool,
        loan_active: bool,
        min_layer_cap: u32,
    ) -> Self {
        Self {
            all_resident_hit,
            gpu_doorbell_cold,
            graph_capturable: all_resident_hit || gpu_doorbell_cold,
            loan_active,
            min_layer_cap,
            max_single_pass_rows: min_layer_cap / TOP_K,
        }
    }

    /// All-resident fast path (TP3 / TP4, or 100% resident decode step on TP1/TP2).
    pub const fn all_resident(world: WorldSize) -> Self {
        let cap = world.min_layer_cap();
        Self::new(true, false, false, cap)
    }
}

/// Deterministic integer-only telemetry from `tp-paging` to `tp-exec` (`PARITY_PLAN.md` Section 5.3).
/// Never contains wall-clock latency so TP2 ranks stay 100% lockstep deterministic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagingTelemetry {
    pub layer_hits: u32,
    pub layer_misses: u32,
    /// Cold-miss ratio scaled by 65,536 (Q16 fixed-point, `0..=65536`).
    pub p_cold_q16: u32,
}

impl PagingTelemetry {
    pub const fn from_counts(hits: u32, misses: u32) -> Self {
        let total = hits as u64 + misses as u64;
        let p_cold_q16 = if total == 0 {
            0
        } else {
            ((misses as u64 * 65_536) / total) as u32
        };
        Self { layer_hits: hits, layer_misses: misses, p_cold_q16 }
    }
}

/// Unified v0.19.0 execution feature policy across TP1–TP4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpExecPolicy {
    pub world: WorldSize,
    /// `DS41_ENC_CQSP64`: encoder attention uses CQSP-64 across all ranks.
    pub enc_cqsp64: bool,
    /// `DS41_DEC_CQSP64`: decoder attention uses CQSP-64 (TP3/TP4).
    pub dec_cqsp64: bool,
    /// `DS41_TP2_PREFILL_ONE_W2`: single L2-banded W2 pass (TP2, chunks >= 12,288).
    pub one_w2: bool,
    /// Minimum chunk rows for `ONE_W2`.
    pub one_w2_min_rows: u32,
    /// `DS41_CED_TAIL_ROWS`: bitmask (1=experts, 2=guess, 4=reshard; 7 default on TP2).
    pub ced_tail_mask: u8,
    /// `DS41_PREFILL_EVEN_ROWS`: 10,240 on TP2, 0 otherwise.
    pub prefill_even_rows: u32,
    /// `DS41_TP1_LAYER_MAJOR` max subchunks (4 on TP1, 0 otherwise).
    pub layer_major_max_subchunks: u32,
    /// `DS41_TP1_LAYER_MAJOR_TAIL` (TP1 default on).
    pub layer_major_tail: bool,
    /// `DS41_PREFILL_SHARED`: waiting prompts sharing SSD reads (4 on TP1, 0 otherwise).
    pub prefill_shared_max_prompts: u32,
    /// `DS41_TP2_PREFILL_TMA_ROWS`: 768 on TP2, 4096 on TP1.
    pub prefill_tma_min_rows: u32,
    /// `DS41_PREFILL_MOE_P13C_MAX_M`: 384 on TP3, 768 on TP4.
    pub prefill_moe_p13c_max_m: u32,
    /// Minimum rows to switch into sequence-parallel prefill (`256` TP3, `640` TP2/TP4).
    pub sp_min_rows: u32,
    /// `DS41_DSPARK_HEAD_G16`: share 4-bit target LM head plane (default ON on TP1/TP2).
    pub dspark_head_g16: bool,
    /// `DS41_DSPARK_HEAD_BF16_REFINE`: refine directly from BF16 head (default ON on TP1/TP2).
    pub dspark_head_bf16_refine: bool,
    /// `DS41_C1_PLD_MAX_K`: 8 on TP2/TP3/TP4, 5 on TP1.
    pub c1_pld_max_k: u32,
    /// `DS41_TP2_C1_PLANNER_DEPTH`: allow C1 `T>0` neural drafts up to K=8 (TP2/TP3/TP4).
    pub c1_planner_depth_k8: bool,
    /// `DS41_TP2_DYNAMIC_K` + `DS41_TP2_KNAPSACK_K` (active when NVMe offload is on).
    pub dynamic_k_enabled: bool,
    /// `DS41_STREAM_PRICES` (active on TP1/TP2 for C=1 T=0).
    pub stream_prices: bool,
    /// `DS41_PREFIX_MICRO_CONT` (default ON across TP1–TP4).
    pub prefix_micro_cont: bool,
    /// `DS41_PREFIX_PASS_COST` (default ON on TP1).
    pub prefix_pass_cost: bool,
    /// `DS41_L20_CKPT` (TP3 and TP4 only).
    pub l20_ckpt: bool,
}

impl TpExecPolicy {
    pub const fn for_world(world: WorldSize) -> Self {
        match world {
            WorldSize::One => Self {
                world,
                enc_cqsp64: true,
                dec_cqsp64: false,
                one_w2: false,
                one_w2_min_rows: 0,
                ced_tail_mask: 0,
                prefill_even_rows: 0,
                layer_major_max_subchunks: 4,
                layer_major_tail: true,
                prefill_shared_max_prompts: 4,
                prefill_tma_min_rows: 4096,
                prefill_moe_p13c_max_m: 768,
                sp_min_rows: u32::MAX, // TP1 never splits rows across ranks
                dspark_head_g16: true,
                dspark_head_bf16_refine: true,
                c1_pld_max_k: 5,
                c1_planner_depth_k8: false,
                dynamic_k_enabled: true,
                stream_prices: true,
                prefix_micro_cont: true,
                prefix_pass_cost: true,
                l20_ckpt: false,
            },
            WorldSize::Two => Self {
                world,
                enc_cqsp64: true,
                dec_cqsp64: false,
                one_w2: true,
                one_w2_min_rows: 12_288,
                ced_tail_mask: 7,
                prefill_even_rows: 10_240,
                layer_major_max_subchunks: 0,
                layer_major_tail: false,
                prefill_shared_max_prompts: 0,
                prefill_tma_min_rows: 768,
                prefill_moe_p13c_max_m: 768,
                sp_min_rows: 640,
                dspark_head_g16: true,
                dspark_head_bf16_refine: true,
                c1_pld_max_k: 8,
                c1_planner_depth_k8: true,
                dynamic_k_enabled: true,
                stream_prices: true,
                prefix_micro_cont: true,
                prefix_pass_cost: false,
                l20_ckpt: false,
            },
            WorldSize::Three => Self {
                world,
                enc_cqsp64: true,
                dec_cqsp64: true,
                one_w2: false,
                one_w2_min_rows: 0,
                ced_tail_mask: 0, // TP3 uses cyclic-3 CED tail
                prefill_even_rows: 0,
                layer_major_max_subchunks: 0,
                layer_major_tail: false,
                prefill_shared_max_prompts: 0,
                prefill_tma_min_rows: 384,
                prefill_moe_p13c_max_m: 384,
                sp_min_rows: 256,
                dspark_head_g16: false,
                dspark_head_bf16_refine: false,
                c1_pld_max_k: 8,
                c1_planner_depth_k8: true,
                dynamic_k_enabled: false,
                stream_prices: false,
                prefix_micro_cont: true,
                prefix_pass_cost: false,
                l20_ckpt: true,
            },
            WorldSize::Four => Self {
                world,
                enc_cqsp64: true,
                dec_cqsp64: true,
                one_w2: false,
                one_w2_min_rows: 0,
                ced_tail_mask: 0, // TP4 uses cyclic-4 CED tail
                prefill_even_rows: 0,
                layer_major_max_subchunks: 0,
                layer_major_tail: false,
                prefill_shared_max_prompts: 0,
                prefill_tma_min_rows: 768,
                prefill_moe_p13c_max_m: 768,
                sp_min_rows: 640,
                dspark_head_g16: false,
                dspark_head_bf16_refine: false,
                c1_pld_max_k: 8,
                c1_planner_depth_k8: true,
                dynamic_k_enabled: false,
                stream_prices: false,
                prefix_micro_cont: true,
                prefix_pass_cost: false,
                l20_ckpt: true,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharding_geometry_matches_v019_tp1_through_tp4() {
        assert_eq!(WorldSize::One.inner_per_rank(), 2304);
        assert_eq!(WorldSize::Two.inner_per_rank(), 1152);
        assert_eq!(WorldSize::Three.inner_per_rank(), 768);
        assert_eq!(WorldSize::Four.inner_per_rank(), 576);

        // Vocab partitions cover 0..129_280 contiguously and align to 32.
        for w in WorldSize::ALL {
            let mut cursor = 0;
            for r in 0..w.as_u32() {
                let vr = w.vocab_range(r);
                assert_eq!(vr.start, cursor);
                assert_eq!(vr.len() as u32 % SCALE_BLOCK, 0);
                cursor = vr.end;
            }
            assert_eq!(cursor, VOCABULARY);
        }
        assert_eq!(WorldSize::Three.vocab_range(0), 0..43_104);
        assert_eq!(WorldSize::Three.vocab_range(1), 43_104..86_208);
        assert_eq!(WorldSize::Three.vocab_range(2), 86_208..129_280);

        // Attention heads partition 0..64 contiguously.
        assert_eq!(WorldSize::Three.head_range(0), 0..24);
        assert_eq!(WorldSize::Three.head_range(1), 24..48);
        assert_eq!(WorldSize::Three.head_range(2), 48..64);
        assert_eq!(WorldSize::Two.head_range(0), 0..32);
        assert_eq!(WorldSize::Two.head_range(1), 32..64);
        assert_eq!(WorldSize::One.head_range(0), 0..64);
    }

    #[test]
    fn sp_stride_preserves_even_pairs_on_tp2_and_tp3() {
        for m in 1..=256 {
            assert_eq!(WorldSize::Two.sp_stride(m) % 2, 0);
            assert_eq!(WorldSize::Three.sp_stride(m) % 2, 0);
            assert_eq!(WorldSize::Four.sp_stride(m), m.div_ceil(4));
            assert_eq!(WorldSize::One.sp_stride(m), m);
            for w in WorldSize::ALL {
                let covered: u32 = (0..w.as_u32()).map(|r| w.sp_rows(m, r).len() as u32).sum();
                assert_eq!(covered, m, "w={w:?}, m={m}");
            }
        }
        assert_eq!(WorldSize::Three.sp_stride(16_384), 5462);
        assert_eq!(WorldSize::Three.sp_rows(16_384, 2).len(), 5460);
    }
}
