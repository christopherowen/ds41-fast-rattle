//! Unified TP1-TP4 expert offload, residency directory, GPU-resident hit fast path,
//! workspace loaning (`WS_LOAN`), async promotion/lookahead/prefill-stream, and async Engram.
//!
//! All policy, eviction, capacity allocation, and residency decisions are strictly deterministic
//! pure integer functions (zero floating-point operations, zero wall-clock inputs) so TP2 ranks
//! stay bit-identical in lockstep with zero cross-rank RDMA traffic.

#![forbid(unsafe_code)]

pub mod boot;
pub mod budget;
pub mod cap_order;
pub mod directory;
pub mod engram_async;
pub mod prefetch;
pub mod prefill_reads;
pub mod read_prefix;
pub mod rebalance;
pub mod router_read;
pub mod ws_loan;

#[cfg(test)]
mod tests;

use mover_common::error::{Error, Result};
use std::ops::Range;

#[inline]
pub(crate) fn err(msg: impl Into<String>) -> Error {
    Error(msg.into())
}

/// Model geometry constants for DeepSeek-V4.1-Flash-1214.
pub const LAYERS: usize = 40;
pub const ENCODER_LAYERS: usize = 20;
pub const DECODER_LAYERS: usize = 20;
pub const EXPERTS: usize = 384;
pub const TOP_K: usize = 6;
pub const HIDDEN: usize = 5120;
pub const HEADS: usize = 64;
pub const HEAD_GROUPS: usize = 8;
pub const MOE_INTER_TOTAL: usize = 2304;
pub const VOCAB: usize = 129_280;
pub const SCALE_BLOCK: usize = 32;
pub const BITMAP_WORDS: usize = 6; // 6 * 64 = 384 exact
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];

/// Hard physical free RAM floor (`DS41_MIN_FREE_MIB >= 3072 MiB`).
pub const ABS_MIN_FREE_RAM_MIB: u64 = 3072;
/// Safety margin added above `DS41_MIN_FREE_MIB` for KV/Engram growth stops.
pub const SAFETY_MARGIN_MIB: u64 = 512;

/// Page / alignment / MDTS constants (`DS41EXPB`).
pub const PAGE_BYTES: u64 = 4096;
pub const TMA_ALIGN_BYTES: u64 = 65_536;
pub const MDTS_BYTES: u64 = 131_072; // 128 KiB GB10 max_hw_sectors_kb
pub const IRQ_MODULUS: u32 = 8;
pub const MAX_REGISTERED_BUF_BYTES: u64 = 1 << 30; // Linux 1 GiB IORING_REGISTER_BUFFERS cap
pub const VMM_HUGEPAGE_BYTES: u64 = 2 << 20; // 2 MiB VMM hugepage

/// Exact TP1 & TP2 Role-Major raw & compact expert slot strides (`ds41_tp2_experts_format.hpp`).
pub const TP1_RAW_SLOT_BYTES: u64 = 18 * 1024 * 1024; // 18.000 MiB (144 x 128 KiB)
pub const TP1_COMPACT_SLOT_BYTES: u64 = 18_100_224; // ~17.262 MiB
pub const TP2_RAW_SLOT_BYTES: u64 = 9 * 1024 * 1024; // 9.000 MiB (72 x 128 KiB)
pub const TP2_COMPACT_SLOT_BYTES: u64 = 9_048_064; // ~8.629 MiB

pub const TP1_W13_BLOCK_BYTES: u64 = 12 * 1024 * 1024;
pub const TP1_W2_BLOCK_BYTES: u64 = 6 * 1024 * 1024;
pub const TP2_W13_BLOCK_BYTES: u64 = 6 * 1024 * 1024;
pub const TP2_W2_BLOCK_BYTES: u64 = 3 * 1024 * 1024;

/// Unified tensor-parallel world size (`1..=4`) matching `PARITY_PLAN.md` Section 5.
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
            _ => Err(Error(format!("unsupported world_size {value}; expected 1..=4"))),
        }
    }
}

/// Deterministic block partitioning matching `split_blocks(total, align, rank, world)` in `ds41_tp_layout.hpp`.
pub fn split_blocks(total: usize, align: usize, rank: usize, world: WorldSize) -> Result<Range<usize>> {
    let w = world as usize;
    if align == 0 || !total.is_multiple_of(align) || rank >= w {
        return Err(Error(format!(
            "invalid split_blocks(total={total}, align={align}, rank={rank}, world={w})"
        )));
    }
    let blocks = total / align;
    let base = blocks / w;
    let extra = blocks % w;
    let start_blocks = rank * base + rank.min(extra);
    let count_blocks = base + usize::from(rank < extra);
    Ok((start_blocks * align)..((start_blocks + count_blocks) * align))
}

/// Sub-slab layout for Linux `IORING_REGISTER_BUFFERS` (strictly < 1 GiB per slab, 2 MiB aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSlabLayout {
    pub slot_bytes: u64,
    pub split_slots: u32,
    pub slabs_per_layer: u32,
}

impl ExpertSlabLayout {
    pub const fn for_slot_bytes(slot_bytes: u64) -> Self {
        if slot_bytes == 0 {
            return Self { slot_bytes: 0, split_slots: 0, slabs_per_layer: 0 };
        }
        // Largest count <= 384 whose byte span is strictly < 1 GiB and a multiple of 2 MiB.
        // At 9 MiB: 112 * 9 MiB = 1,008 MiB (< 1,024 MiB), 4 slabs cover 448 >= 384.
        // At 18 MiB: 56 * 18 MiB = 1,008 MiB (< 1,024 MiB), 7 slabs cover 392 >= 384.
        let mut s = ((MAX_REGISTERED_BUF_BYTES - 1) / slot_bytes) as u32;
        while s > 1 && !(s as u64 * slot_bytes).is_multiple_of(VMM_HUGEPAGE_BYTES) {
            s -= 1;
        }
        if s == 0 {
            s = 1;
        }
        let slabs = (EXPERTS as u32).div_ceil(s);
        Self { slot_bytes, split_slots: s, slabs_per_layer: slabs }
    }

    pub const fn sub_slab(self, slot: u32) -> u32 {
        slot / self.split_slots
    }

    pub const fn slot_in_slab(self, slot: u32) -> u32 {
        slot % self.split_slots
    }

    pub const fn offset_in_slab(self, slot: u32) -> u64 {
        self.slot_in_slab(slot) as u64 * self.slot_bytes
    }

    pub const fn direct_vmm_buf_index(self, layer: u32, slot: u32) -> u32 {
        layer * self.slabs_per_layer + self.sub_slab(slot)
    }
}

impl WorldSize {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// MoE intermediate dimension per rank (`INNER`).
    pub const fn inner_per_rank(self) -> usize {
        match self {
            Self::One => 2304,
            Self::Two => 1152,
            Self::Three => 768,
            Self::Four => 576,
        }
    }

    /// Whether NVMe expert offload is active (`true` for TP1/TP2; `false` for all-resident TP3/TP4).
    pub const fn uses_nvme_offload(self) -> bool {
        matches!(self, Self::One | Self::Two)
    }

    /// Minimum resident experts per layer guaranteed by the budget solver.
    pub const fn min_layer_cap(self) -> u32 {
        match self {
            Self::One => 72,
            Self::Two => 192,
            Self::Three | Self::Four => EXPERTS as u32,
        }
    }

    /// Vocab slice owned by `rank`.
    pub fn vocab_range(self, rank: usize) -> Result<Range<usize>> {
        split_blocks(VOCAB, SCALE_BLOCK, rank, self)
    }

    /// Attention head range owned by `rank`.
    pub fn head_range(self, rank: usize) -> Result<Range<usize>> {
        let groups = split_blocks(HEAD_GROUPS, 1, rank, self)?;
        Ok((groups.start * 8)..(groups.end * 8))
    }

    /// Raw Role-Major expert blob stride in bytes (0 for TP3/TP4 all-resident).
    pub const fn raw_expert_slot_bytes(self) -> u64 {
        match self {
            Self::One => TP1_RAW_SLOT_BYTES,
            Self::Two => TP2_RAW_SLOT_BYTES,
            Self::Three | Self::Four => 0,
        }
    }

    /// Compact packed-scale expert slot stride in bytes (0 for TP3/TP4 all-resident).
    pub const fn compact_expert_slot_bytes(self) -> u64 {
        match self {
            Self::One => TP1_COMPACT_SLOT_BYTES,
            Self::Two => TP2_COMPACT_SLOT_BYTES,
            Self::Three | Self::Four => 0,
        }
    }

    /// W13 and W2 block byte sizes for Role-Major pipelined reads.
    pub const fn role_major_block_bytes(self) -> (u64, u64) {
        match self {
            Self::One => (TP1_W13_BLOCK_BYTES, TP1_W2_BLOCK_BYTES),
            Self::Two => (TP2_W13_BLOCK_BYTES, TP2_W2_BLOCK_BYTES),
            Self::Three | Self::Four => (0, 0),
        }
    }

    /// VMM slab layout for raw `O_DIRECT` registered buffers.
    pub const fn raw_slab_layout(self) -> ExpertSlabLayout {
        ExpertSlabLayout::for_slot_bytes(self.raw_expert_slot_bytes())
    }

    /// Default Engram RAM cache ceiling in MiB per rank (`docs/one-and-two-sparks-details.md`).
    pub const fn default_engram_cache_mib(self) -> u64 {
        match self {
            Self::One | Self::Two => 384,
            Self::Three => 2048,
            Self::Four => 8192,
        }
    }
}

/// Cross-track Paging <-> Exec CUDA graph & workspace eligibility contract (`PARITY_PLAN.md` Section 5).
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
            max_single_pass_rows: min_layer_cap / TOP_K as u32,
        }
    }

    /// All-resident TP3/TP4 zero-overhead eligibility.
    pub const fn all_resident() -> Self {
        Self::new(true, false, false, EXPERTS as u32)
    }
}

/// Cross-track deterministic integer telemetry fed to `tp-exec`'s `DYNAMIC_K` / `DEAD_ROWS_TAU` governor.
/// Never contains wall-clock measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagingTelemetry {
    pub layer_hits: u32,
    pub layer_misses: u32,
    /// Fixed-point Q16 cold fraction (`0..=65536`), computed deterministically from hits & misses.
    pub p_cold_q16: u32,
}

impl PagingTelemetry {
    pub const fn from_counts(layer_hits: u32, layer_misses: u32) -> Self {
        let total = layer_hits as u64 + layer_misses as u64;
        let p_cold_q16 = if total == 0 {
            0
        } else {
            (((layer_misses as u64) << 16) / total) as u32
        };
        Self { layer_hits, layer_misses, p_cold_q16 }
    }
}

/// Pure integer FNV-1a 64-bit hash helpers matching `ds41_tp2_expert_cache.hpp`.
pub(crate) mod fnv {
    pub const OFFSET: u64 = 14_695_981_039_346_656_037;
    pub const PRIME: u64 = 1_099_511_628_211;

    #[inline]
    pub const fn mix_u8(mut h: u64, v: u8) -> u64 {
        h ^= v as u64;
        h.wrapping_mul(PRIME)
    }

    #[inline]
    pub const fn mix_u16(mut h: u64, v: u16) -> u64 {
        h = mix_u8(h, (v & 0xFF) as u8);
        h = mix_u8(h, (v >> 8) as u8);
        h
    }

    #[inline]
    pub const fn mix_u32(mut h: u64, v: u32) -> u64 {
        h = mix_u8(h, (v & 0xFF) as u8);
        h = mix_u8(h, ((v >> 8) & 0xFF) as u8);
        h = mix_u8(h, ((v >> 16) & 0xFF) as u8);
        h = mix_u8(h, ((v >> 24) & 0xFF) as u8);
        h
    }

    #[inline]
    pub const fn mix_u64(mut h: u64, v: u64) -> u64 {
        let mut i = 0;
        while i < 8 {
            h = mix_u8(h, ((v >> (8 * i)) & 0xFF) as u8);
            i += 1;
        }
        h
    }
}
