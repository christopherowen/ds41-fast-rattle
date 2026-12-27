//! Unified tensor-parallel topology, sharding geometry, peer routing, and collective capabilities
//! across TP1, TP2, TP3, and TP4 (`ds41-fast` v0.19.0 `include/ds41_tp_layout.hpp` and
//! `include/ds41_gpu_direct_ring.hpp`).
//!
//! Single source of truth for:
//! - `WorldSize` (`1..=4`) and `TransportMode`
//! - `CollectiveCapabilities` (cross-track contract shared with `tp-exec`)
//! - Per-rank sharding geometry (`head_range`, `inner_per_rank`, `vocab_range`, `sp_stride`, etc.)
//! - Peer routing & remote RX area mapping (symmetric for TP2/TP4, asymmetric `1 - k` for TP3)
//! - Canonical rank-ordered FP32 reduction and exact IEEE-754 RNE BF16 rounding

#![forbid(unsafe_code)]

use crate::error::{Error, Result};
use crate::layout::{Control, SLOTS, SUMMED};
use crate::rounds::{AREA, BOTH_CABLES, BOTH_RAILS, ONE_PHASE, ROOM};
use std::mem::size_of;

/// Model constants matching `ds41_config.h` / `ds41_tp_layout.hpp`.
pub const MAX_WORLD: usize = 4;
pub const SCALE_BLOCK: usize = 32;
pub const NUM_HEADS: usize = 64;
pub const O_GROUPS: usize = 8;
pub const HEADS_PER_GROUP: usize = NUM_HEADS / O_GROUPS; // 8
pub const HEAD_DIM: usize = 512;
pub const O_LORA_RANK: usize = 1024;
pub const HIDDEN_SIZE: usize = 5120;
pub const Q_LORA_RANK: usize = 1280;
pub const MOE_INTER_TOTAL: usize = 2304;
pub const VOCAB_SIZE: usize = 129_280;
pub const ENGRAM_WKV_ROWS: usize = 25_600;
pub const ENGRAM_HASH_COLS: usize = 24;
pub const PAGE_ALIGN: usize = 4096;

/// Minimum wire bytes for TP2 quad-rail (2-cable, 4-device) split: `kGpuDirectRingQuadRailMinBytes`.
pub const QUAD_RAIL_MIN_BYTES: u64 = 16_384;

/// Unified world size across TP1, TP2, TP3, and TP4.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorldSize {
    Tp1 = 1,
    Tp2 = 2,
    Tp3 = 3,
    Tp4 = 4,
}

impl WorldSize {
    pub const ALL: [Self; 4] = [Self::Tp1, Self::Tp2, Self::Tp3, Self::Tp4];

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Number of remote peers each rank communicates with (`world_size - 1`).
    pub const fn peers(self) -> usize {
        self as usize - 1
    }

    /// Whether this topology uses a GPU-Direct RDMA ring (`world_size in 2..=4`).
    pub const fn uses_ring(self) -> bool {
        !matches!(self, Self::Tp1)
    }

    /// Whether NVMe expert offload is active (`TP1` and `TP2`).
    pub const fn uses_nvme_offload(self) -> bool {
        matches!(self, Self::Tp1 | Self::Tp2)
    }

    /// Minimum per-layer resident expert capacity (`PARITY_PLAN.md` cross-track contract).
    pub const fn min_layer_cap(self) -> u32 {
        match self {
            Self::Tp1 => 72,
            Self::Tp2 => 192,
            Self::Tp3 | Self::Tp4 => 384,
        }
    }

    /// MoE intermediate width per rank (`INNER` = `2304 / world_size`).
    pub const fn inner_per_rank(self) -> usize {
        MOE_INTER_TOTAL / self.as_usize()
    }

    /// Whether `rank` is valid in `0..world_size`.
    pub const fn valid_rank(self, rank: u32) -> bool {
        (rank as usize) < self.as_usize()
    }

    /// Minimum element count for 2-round `RS_F32_AG_BF16` (`ring_rsag_floor`).
    /// TP2/TP3 align parts to 64 elements; TP4 aligns quarters to 4 elements.
    pub const fn rsag_floor_elems(self) -> u64 {
        match self {
            Self::Tp1 => u64::MAX,
            Self::Tp2 => 128,
            Self::Tp3 => 192,
            Self::Tp4 => 16,
        }
    }

    /// Default dual-rail RSBAL threshold in bytes (`ring_default_rsbal_min_bytes`).
    pub const fn default_rsbal_min_bytes(self, cables: bool) -> u64 {
        match self {
            Self::Tp1 => u64::MAX,
            Self::Tp2 => BOTH_CABLES,
            Self::Tp3 => if cables { BOTH_CABLES } else { BOTH_RAILS },
            Self::Tp4 => if cables { BOTH_CABLES } else { BOTH_RAILS },
        }
    }
}

impl TryFrom<u8> for WorldSize {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Tp1),
            2 => Ok(Self::Tp2),
            3 => Ok(Self::Tp3),
            4 => Ok(Self::Tp4),
            _ => Err(Error(format!("unsupported world_size {value}; expected 1..=4"))),
        }
    }
}

impl TryFrom<usize> for WorldSize {
    type Error = Error;

    fn try_from(value: usize) -> Result<Self> {
        u8::try_from(value)
            .map_err(|_| Error(format!("unsupported world_size {value}; expected 1..=4")))
            .and_then(Self::try_from)
    }
}

/// Physical interconnect topology for a `WorldSize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransportMode {
    /// TP1: zero-copy, zero-barrier local identity path (no RDMA, no proxy thread, no GPU sync).
    LocalIdentity,
    /// TP2: 1 or 2 direct 200G QSFP cables (2 or 4 RoCE devices) between rank 0 and rank 1.
    DirectPair { quad_rail: bool },
    /// TP3: built-in 3-node switchless triangle ring (port 0 -> next, port 1 -> prev, no sparknet).
    TriangleRing,
    /// TP3 behind a switch (`DS41_TP3_SWITCHED=1`).
    SwitchedTp3,
    /// TP4 behind a 200G RoCE switch.
    SwitchedTp4,
    /// TP4 switchless cable ring (`sparknet v0.8.0`).
    CableRing4,
}

impl TransportMode {
    pub const fn world(self) -> WorldSize {
        match self {
            Self::LocalIdentity => WorldSize::Tp1,
            Self::DirectPair { .. } => WorldSize::Tp2,
            Self::TriangleRing | Self::SwitchedTp3 => WorldSize::Tp3,
            Self::SwitchedTp4 | Self::CableRing4 => WorldSize::Tp4,
        }
    }

    pub const fn uses_cables(self) -> bool {
        matches!(self, Self::DirectPair { .. } | Self::TriangleRing | Self::CableRing4)
    }

    pub const fn is_ring4(self) -> bool {
        matches!(self, Self::CableRing4)
    }

    pub const fn num_rails(self) -> usize {
        match self {
            Self::LocalIdentity => 0,
            Self::DirectPair { quad_rail: true } => 4,
            Self::DirectPair { quad_rail: false }
            | Self::TriangleRing
            | Self::SwitchedTp3
            | Self::SwitchedTp4
            | Self::CableRing4 => 2,
        }
    }

    /// Cross-track collective capability summary (`PARITY_PLAN.md` Section 5 contract).
    pub const fn capabilities(self) -> CollectiveCapabilities {
        match self {
            Self::LocalIdentity => CollectiveCapabilities {
                world_size: 1,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: true,
                decoupled_tx_waves: 0,
            },
            Self::DirectPair { .. } => CollectiveCapabilities {
                world_size: 2,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: true,
                decoupled_tx_waves: 2,
            },
            Self::TriangleRing | Self::SwitchedTp3 => CollectiveCapabilities {
                world_size: 3,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: true,
                decoupled_tx_waves: 2,
            },
            Self::SwitchedTp4 | Self::CableRing4 => CollectiveCapabilities {
                world_size: 4,
                gpu_direct: true,
                graph_capturable: true,
                supports_pdl: true,
                supports_combine_tx: true,
                decoupled_tx_waves: 4,
            },
        }
    }
}

/// Cross-track collective <-> execution interface contract (`PARITY_PLAN.md` Section 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveCapabilities {
    pub world_size: u8,
    pub gpu_direct: bool,
    pub graph_capturable: bool,
    pub supports_pdl: bool,
    pub supports_combine_tx: bool,
    pub decoupled_tx_waves: u8,
}

/// Half-open sharded range `[first, last)` matching `ds41::tp::Range`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub first: usize,
    pub last: usize,
}

impl Range {
    pub const fn len(self) -> usize {
        self.last.saturating_sub(self.first)
    }

    pub const fn is_empty(self) -> bool {
        self.first >= self.last
    }
}

/// Splits `total` into `world` contiguous ranges whose boundaries are multiples of `block`.
/// Spare blocks go to the lowest ranks; any tail shorter than one block goes to the last rank.
/// Exact port of `ds41::tp::split_blocks`.
pub const fn split_blocks(total: usize, block: usize, rank: u32, world: WorldSize) -> Range {
    let w = world.as_usize();
    let r = rank as usize;
    if r >= w || total == 0 || block == 0 {
        return Range { first: 0, last: 0 };
    }
    let blocks = total / block;
    let base = blocks / w;
    let spare = blocks % w;
    let lo = r * base + if r < spare { r } else { spare };
    let hi = lo + base + if r < spare { 1 } else { 0 };
    Range { first: lo * block, last: if r + 1 == w { total } else { hi * block } }
}

pub const fn group_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(O_GROUPS, 1, rank, world)
}

pub const fn head_range(rank: u32, world: WorldSize) -> Range {
    let g = group_range(rank, world);
    Range { first: g.first * HEADS_PER_GROUP, last: g.last * HEADS_PER_GROUP }
}

pub const fn wq_b_rows(rank: u32, world: WorldSize) -> Range {
    let h = head_range(rank, world);
    Range { first: h.first * HEAD_DIM, last: h.last * HEAD_DIM }
}

pub const fn o_mid_range(rank: u32, world: WorldSize) -> Range {
    let g = group_range(rank, world);
    Range { first: g.first * O_LORA_RANK, last: g.last * O_LORA_RANK }
}

pub const fn moe_inter_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(MOE_INTER_TOTAL, SCALE_BLOCK, rank, world)
}

pub const fn vocab_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(VOCAB_SIZE, SCALE_BLOCK, rank, world)
}

pub const fn hidden_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(HIDDEN_SIZE, SCALE_BLOCK, rank, world)
}

pub const fn q_lora_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(Q_LORA_RANK, SCALE_BLOCK, rank, world)
}

pub const fn kv_latent_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(HEAD_DIM, SCALE_BLOCK, rank, world)
}

pub const fn engram_wkv_range(rank: u32, world: WorldSize) -> Range {
    split_blocks(ENGRAM_WKV_ROWS, SCALE_BLOCK, rank, world)
}

pub const fn vocab_owner(token: usize, world: WorldSize) -> Option<u32> {
    let mut r = 0u32;
    while (r as usize) < world.as_usize() {
        let v = vocab_range(r, world);
        if token >= v.first && token < v.last {
            return Some(r);
        }
        r += 1;
    }
    None
}

pub const fn engram_owner(hash_col: usize, world: WorldSize) -> Option<u32> {
    if hash_col >= ENGRAM_HASH_COLS {
        return None;
    }
    Some((hash_col % world.as_usize()) as u32)
}

/// Sequence-parallel prefill stride (`ds41::tp::sp_stride`):
/// TP4 keeps `(rows + 3) / 4`; TP2 and TP3 round up to an even stride so no 2:1 KV pair straddles ranks.
pub const fn sp_stride(rows: usize, world: WorldSize) -> usize {
    if rows == 0 {
        return 0;
    }
    let w = world.as_usize();
    let s = rows.div_ceil(w);
    match world {
        WorldSize::Tp2 | WorldSize::Tp3 => (s + 1) & !1,
        WorldSize::Tp1 | WorldSize::Tp4 => s,
    }
}

pub const fn sp_rows(rows: usize, rank: u32, world: WorldSize) -> Range {
    if !world.valid_rank(rank) || rows == 0 {
        return Range { first: 0, last: 0 };
    }
    let s = sp_stride(rows, world);
    let r = rank as usize;
    let lo = if r * s < rows { r * s } else { rows };
    let hi = if lo + s < rows { lo + s } else { rows };
    Range { first: lo, last: hi }
}

pub const fn sp_pad_rows(rows: usize, world: WorldSize) -> usize {
    sp_stride(rows, world) * world.as_usize()
}

pub const fn sp_alloc_rows(max_rows: usize, world: WorldSize) -> usize {
    ((max_rows + 3) & !3) + if matches!(world, WorldSize::Tp3) { 8 } else { 4 }
}

pub const fn sp_half_align(world: WorldSize) -> usize {
    match world {
        WorldSize::Tp3 => 6,
        _ => 4,
    }
}

// ============================================================================
// Peer Routing (TP1 / TP2 / TP3 / TP4)
// ============================================================================

/// The `k`-th remote peer of `self_rank` in `world` (`k in 0..world.peers()`).
/// - `TP1`: no peers (`None`)
/// - `TP2`: `k = 0 -> self ^ 1` (symmetric)
/// - `TP3`: `k = 0 -> (self + 1) % 3` (port 0), `k = 1 -> (self + 2) % 3` (port 1)
/// - `TP4`: `k in 0..3 -> self ^ (k + 1)` (1-factorization of K4, symmetric)
pub const fn peer_rank(self_rank: u32, k: u32, world: WorldSize) -> Option<u32> {
    if !world.valid_rank(self_rank) || (k as usize) >= world.peers() {
        return None;
    }
    match world {
        WorldSize::Tp1 => None,
        WorldSize::Tp2 => Some(self_rank ^ 1),
        WorldSize::Tp3 => Some((self_rank + 1 + k) % 3),
        WorldSize::Tp4 => Some(self_rank ^ (k + 1)),
    }
}

/// The local RX area index `k in 0..world.peers()` where `self_rank` receives from `peer`.
/// Returns `None` if `peer == self_rank` or either rank is out of range.
pub const fn peer_index(self_rank: u32, peer: u32, world: WorldSize) -> Option<u32> {
    if !world.valid_rank(self_rank) || !world.valid_rank(peer) || self_rank == peer {
        return None;
    }
    match world {
        WorldSize::Tp1 => None,
        WorldSize::Tp2 => Some(0),
        WorldSize::Tp3 => Some((peer + 3 - self_rank) % 3 - 1),
        WorldSize::Tp4 => Some((self_rank ^ peer) - 1),
    }
}

/// The remote RX area index on `peer = peer_rank(self_rank, k, world)` that belongs to `self_rank`.
///
/// CRITICAL for TP3: unlike TP2 and TP4 (which are involutions), TP3's cyclic neighbor numbering is
/// asymmetric — rank `r`'s `k = 0` peer (`(r + 1) % 3`) sees `r` at its `k = 1` (`prev`) area, and
/// vice versa (`remote_area == 1 - k`). Every RDMA_WRITE target offset and peer flag offset MUST use
/// `remote_peer_index`!
pub const fn remote_peer_index(self_rank: u32, k: u32, world: WorldSize) -> Option<u32> {
    let Some(peer) = peer_rank(self_rank, k, world) else {
        return None;
    };
    peer_index(peer, self_rank, world)
}

// ============================================================================
// Receive-Credit Policy & Slab Geometry
// ============================================================================

/// Whether `world` tracks `rx_consumed_seq` receive credit (`ring_uses_rx_credit`).
pub const fn uses_rx_credit(world: WorldSize) -> bool {
    matches!(world, WorldSize::Tp2 | WorldSize::Tp3)
}

/// Whether `op` is a bulk collective (`ring_op_is_bulk`).
pub const fn op_is_bulk(op: u32) -> bool {
    matches!(op, 4 | 6 | 8 | 9)
}

/// Root rank of a rooted collective (`BCAST_ROOT0 = 13 -> Some(0)`, `QTAIL_ROOT2 = 14 -> Some(2)`).
pub const fn op_root(op: u32) -> Option<u32> {
    match op {
        13 => Some(0),
        14 => Some(2),
        _ => None,
    }
}

/// Per-op receive-credit policy (`ring_uses_rx_credit_for_op`):
/// - `TP1`: no peers -> `false`
/// - `TP3`: every op waits for peer `phase_ready_flag` credit -> `true`
/// - `TP2`: small lockstep decode ops skip the `phase_ready_flag` RTT (matching TP4 latency);
///   bulk ops, rooted ops, and oversized ops (`> pairwise_min_bytes`) require explicit RX credit.
/// - `TP4`: bulk ops and rooted ops use phase credit; small lockstep decode ops do not.
pub const fn uses_rx_credit_for_op(world: WorldSize, op: u32, peer_bytes: u64, pairwise_min_bytes: u64) -> bool {
    match world {
        WorldSize::Tp1 => false,
        WorldSize::Tp3 => true,
        WorldSize::Tp2 => op_root(op).is_some() || op_is_bulk(op) || peer_bytes > pairwise_min_bytes,
        WorldSize::Tp4 => op_root(op).is_some() || (op_is_bulk(op) && peer_bytes > pairwise_min_bytes),
    }
}

const fn align_page(bytes: usize) -> usize {
    bytes.div_ceil(PAGE_ALIGN) * PAGE_ALIGN
}

/// Total contiguous ring slab bytes for `world` (`ds41::comm::ring_slab_bytes`):
/// - `TP1`: 0 bytes (no ring slab needed)
/// - `TP2`: ~153 MiB (1 peer RX buffer per slot)
/// - `TP3`: ~189 MiB (2 peer RX buffers per slot)
/// - `TP4`: ~225 MiB (3 peer RX buffers per slot, identical to `layout::SLAB`)
pub const fn ring_slab_bytes(world: WorldSize) -> usize {
    if !world.uses_ring() {
        return 0;
    }
    let ctrl = align_page(size_of::<Control>());
    let per_slot = align_page(ROOM as usize) + world.peers() * align_page(AREA as usize) + align_page(SUMMED);
    ctrl + SLOTS * per_slot
}

/// Outgoing TX area offset in a world-sized slab.
pub const fn slab_outgoing(world: WorldSize, slot: usize) -> usize {
    let ctrl = align_page(size_of::<Control>());
    let per_slot = align_page(ROOM as usize) + world.peers() * align_page(AREA as usize) + align_page(SUMMED);
    ctrl + slot * per_slot
}

/// Incoming RX area offset for peer index `area < world.peers()` in a world-sized slab.
pub const fn slab_incoming(world: WorldSize, slot: usize, area: usize) -> usize {
    slab_outgoing(world, slot) + align_page(ROOM as usize) + area * align_page(AREA as usize)
}

/// Auxiliary local-sum area offset in a world-sized slab.
pub const fn slab_sums(world: WorldSize, slot: usize) -> usize {
    slab_incoming(world, slot, world.peers())
}

// ============================================================================
// Canonical Rank-Ordered Reduction & Exact RNE BF16 Rounding
// ============================================================================

/// Exact IEEE-754 RNE conversion from FP32 to BF16 bits (`0x7FFF` for any NaN),
/// matching `float_to_bf16_rn` / CUDA `__float2bfloat16_rn` across all 2^32 bit patterns.
#[inline(always)]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7FFF;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1) >> 16) as u16
}

/// Canonical rank-ordered FP32 sum matching `ds41::tp::canonical_sum` identically:
/// - `TP1`: `r0`
/// - `TP2`: `r0 + r1`
/// - `TP3`: `(r0 + r1) + r2`
/// - `TP4`: `(r0 + r1) + (r2 + r3)`
#[inline(always)]
pub fn canonical_sum_f32(world: WorldSize, parts: &[f32]) -> f32 {
    debug_assert!(parts.len() >= world.as_usize());
    match world {
        WorldSize::Tp1 => parts[0],
        WorldSize::Tp2 => parts[0] + parts[1],
        WorldSize::Tp3 => (parts[0] + parts[1]) + parts[2],
        WorldSize::Tp4 => (parts[0] + parts[1]) + (parts[2] + parts[3]),
    }
}

/// Canonical rank-ordered FP32 sum rounded once to BF16 via RNE.
#[inline(always)]
pub fn canonical_sum_bf16(world: WorldSize, parts: &[f32]) -> u16 {
    f32_to_bf16_rne(canonical_sum_f32(world, parts))
}

/// Default pairwise-min-bytes threshold (`512 KiB`).
pub const DEFAULT_PAIRWISE_MIN_BYTES: u64 = ONE_PHASE;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{SLAB, incoming, outgoing, sums};

    #[test]
    fn tp1_to_tp4_sharding_matches_v019_static_asserts() {
        // TP1
        assert_eq!(head_range(0, WorldSize::Tp1), Range { first: 0, last: 64 });
        assert_eq!(moe_inter_range(0, WorldSize::Tp1), Range { first: 0, last: 2304 });
        assert_eq!(vocab_range(0, WorldSize::Tp1), Range { first: 0, last: 129_280 });
        assert_eq!(WorldSize::Tp1.inner_per_rank(), 2304);
        assert_eq!(WorldSize::Tp1.min_layer_cap(), 72);

        // TP2
        for r in 0..2 {
            assert_eq!(head_range(r, WorldSize::Tp2).len(), 32);
            assert_eq!(group_range(r, WorldSize::Tp2).len(), 4);
            assert_eq!(o_mid_range(r, WorldSize::Tp2).len(), 4096);
            assert_eq!(moe_inter_range(r, WorldSize::Tp2).len(), 1152);
            assert_eq!(vocab_range(r, WorldSize::Tp2).len(), 64_640);
            assert_eq!(q_lora_range(r, WorldSize::Tp2).len(), 640);
            assert_eq!(kv_latent_range(r, WorldSize::Tp2).len(), 256);
            assert_eq!(engram_wkv_range(r, WorldSize::Tp2).len(), 12_800);
        }
        assert_eq!(WorldSize::Tp2.min_layer_cap(), 192);

        // TP3 uneven heads (24/24/16) and vocab (43104/43104/43072)
        assert_eq!([0, 1, 2].map(|r| head_range(r, WorldSize::Tp3).len()), [24, 24, 16]);
        assert_eq!([0, 1, 2].map(|r| o_mid_range(r, WorldSize::Tp3).len()), [3072, 3072, 2048]);
        assert_eq!([0, 1, 2].map(|r| moe_inter_range(r, WorldSize::Tp3).len()), [768, 768, 768]);
        assert_eq!([0, 1, 2].map(|r| vocab_range(r, WorldSize::Tp3).len()), [43_104, 43_104, 43_072]);
        assert_eq!(vocab_range(2, WorldSize::Tp3).last, VOCAB_SIZE);
        assert_eq!(WorldSize::Tp3.min_layer_cap(), 384);

        // TP4 unchanged
        for r in 0..4 {
            assert_eq!(head_range(r, WorldSize::Tp4), Range { first: r as usize * 16, last: (r as usize + 1) * 16 });
            assert_eq!(moe_inter_range(r, WorldSize::Tp4).len(), 576);
            assert_eq!(vocab_range(r, WorldSize::Tp4).len(), 32_320);
        }
        assert_eq!(WorldSize::Tp4.min_layer_cap(), 384);
    }

    #[test]
    fn peer_routing_bijection_and_remote_area_for_all_worlds() {
        for world in WorldSize::ALL {
            for me in 0..world.as_u32() {
                let mut seen = vec![me];
                for k in 0..world.peers() as u32 {
                    let peer = peer_rank(me, k, world).unwrap();
                    assert_ne!(peer, me);
                    assert!(world.valid_rank(peer));
                    assert_eq!(peer_index(me, peer, world), Some(k));
                    let remote_k = remote_peer_index(me, k, world).unwrap();
                    assert_eq!(peer_rank(peer, remote_k, world), Some(me));
                    match world {
                        WorldSize::Tp2 | WorldSize::Tp4 => assert_eq!(remote_k, k),
                        WorldSize::Tp3 => assert_eq!(remote_k, 1 - k),
                        WorldSize::Tp1 => unreachable!(),
                    }
                    seen.push(peer);
                }
                seen.sort();
                assert_eq!(seen, (0..world.as_u32()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn tp4_slab_geometry_matches_legacy_layout_exactly() {
        assert_eq!(ring_slab_bytes(WorldSize::Tp1), 0);
        assert_eq!(ring_slab_bytes(WorldSize::Tp4), SLAB);
        assert!(ring_slab_bytes(WorldSize::Tp2) < ring_slab_bytes(WorldSize::Tp3));
        assert!(ring_slab_bytes(WorldSize::Tp3) < ring_slab_bytes(WorldSize::Tp4));
        for slot in 0..SLOTS {
            assert_eq!(slab_outgoing(WorldSize::Tp4, slot), outgoing(slot));
            assert_eq!(slab_sums(WorldSize::Tp4, slot), sums(slot));
            for area in 0..3 {
                assert_eq!(slab_incoming(WorldSize::Tp4, slot, area), incoming(slot, area));
            }
        }
    }

    #[test]
    fn sp_strides_match_v019_static_asserts() {
        assert_eq!(sp_stride(16_384, WorldSize::Tp3), 5462);
        assert_eq!(sp_rows(16_384, 2, WorldSize::Tp3).len(), 5460);
        assert_eq!(sp_stride(8_192, WorldSize::Tp3), 2732);
        assert_eq!(sp_rows(8_192, 2, WorldSize::Tp3).len(), 2728);
        assert_eq!(sp_stride(16_384, WorldSize::Tp2), 8192);
        assert_eq!(sp_rows(16_384, 1, WorldSize::Tp2).len(), 8192);
        assert_eq!(sp_stride(8_193, WorldSize::Tp2), 4098);
        assert_eq!(sp_rows(8_193, 1, WorldSize::Tp2).len(), 4095);
    }

    #[test]
    fn capabilities_contract_across_all_topologies() {
        for mode in [
            TransportMode::LocalIdentity,
            TransportMode::DirectPair { quad_rail: false },
            TransportMode::DirectPair { quad_rail: true },
            TransportMode::TriangleRing,
            TransportMode::SwitchedTp3,
            TransportMode::SwitchedTp4,
            TransportMode::CableRing4,
        ] {
            let cap = mode.capabilities();
            assert_eq!(cap.world_size, mode.world().as_u8());
            assert!(cap.gpu_direct && cap.graph_capturable && cap.supports_pdl && cap.supports_combine_tx);
        }
    }
}
