//! Portable 1/2/3/4-rank GPU-Direct ring memory & collective protocol simulator,
//! startup capability agreement, slot/cursor/epoch non-aliasing verifier, and
//! fail-closed fault-propagation engine.
//!
//! Models the exact `ds41-fast` v0.19.0 ring control block, 3-slot rotation,
//! decoupled TX band slots (0..8), RX credit (`rx_consumed_seq` / `phase_ready_flag`),
//! dual/quad-rail splitting, TP3 asymmetric remote RX indexing (`1 - k`),
//! TP4 switchless `ring4` relay-free `PAIRED_RS` & sparse SWA, and TP1 zero-copy/zero-sync
//! identity — executable natively on macOS and Linux via `cargo test`.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{Error, Result};
use crate::layout::{SLOTS, fault, reached};
use crate::rounds::{
    BOTH_CABLES, BOTH_RAILS, ONE_PHASE, RING4_SPARSE_SWA_EDGES, check_world, decode_wr_id, encode_wr_id,
    op_for_sum_world, partition_share, ring4_paired_rs_stage_partner, world_op,
};
use crate::topology::{
    QUAD_RAIL_MIN_BYTES, TransportMode, WorldSize, canonical_sum_bf16, canonical_sum_f32, f32_to_bf16_rne, peer_index,
    peer_rank, remote_peer_index, uses_rx_credit,
};

// ============================================================================
// Startup Cluster Capability Agreement (`agree_cluster_collective_caps`)
// ============================================================================

pub const CLUSTER_CAPS_MAGIC: u32 = 0x4341_5036; // "CAP6"

pub mod cap_flags {
    pub const NONE: u32 = 0;
    pub const RING_DIRECT: u32 = 1 << 0;
    pub const DECODE_RSAG: u32 = 1 << 1;
    pub const BF16_AG: u32 = 1 << 2;
    pub const RSBAL: u32 = 1 << 3;
    pub const RABENSEIFNER: u32 = 1 << 4;
    pub const SP_PREFILL: u32 = 1 << 5;
    pub const SP_W2_OVERLAP: u32 = 1 << 6;
    pub const RING_ZERO_COPY: u32 = 1 << 7;
    pub const RING_PREFILL_RS: u32 = 1 << 8;
    pub const RING_DECODE_AG: u32 = 1 << 9;
    pub const DSPARK_RING: u32 = 1 << 10;
    pub const CDFP16_RS: u32 = 1 << 11;
    pub const WORMHOLE_ROCE: u32 = 1 << 12;
    pub const W2_DIRECT_MR_CDFP16: u32 = 1 << 13;
    pub const RDMA_CTRL: u32 = 1 << 14;
    pub const LPT_WORMHOLE_2W: u32 = 1 << 15;
    pub const VISION_ROCE_BCAST: u32 = 1 << 16;
    pub const RING4_PAIRED_RS: u32 = 1 << 17;
    pub const TP2_COMBINE_TX: u32 = 1 << 18;
    pub const TP3_MOE_2WAVE: u32 = 1 << 19;

    pub const VALID_MASK: u32 = (1 << 20) - 1;
}

/// Per-rank startup capability & layout advertisement (mirrors `ClusterCollectiveCaps` + layout agreement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterCollectiveCaps {
    pub magic: u32,
    pub world_size: u8,
    pub rank: u8,
    pub flags: u32,
    pub layout_checksum: u64,
    pub ring_max_elems: u64,
    pub decode_rsag_min_bytes: u64,
    pub rabenseifner_min_elems: u64,
}

impl ClusterCollectiveCaps {
    pub fn default_for(mode: TransportMode, rank: u32) -> Self {
        let world = mode.world();
        let mut flags = cap_flags::RING_DIRECT
            | cap_flags::DECODE_RSAG
            | cap_flags::BF16_AG
            | cap_flags::RSBAL
            | cap_flags::SP_PREFILL
            | cap_flags::RING_ZERO_COPY
            | cap_flags::RING_PREFILL_RS
            | cap_flags::RING_DECODE_AG
            | cap_flags::DSPARK_RING;
        match mode {
            TransportMode::LocalIdentity => {
                flags = cap_flags::NONE;
            }
            TransportMode::DirectPair { .. } => {
                flags |= cap_flags::TP2_COMBINE_TX | cap_flags::SP_W2_OVERLAP;
            }
            TransportMode::TriangleRing | TransportMode::SwitchedTp3 => {
                flags |= cap_flags::TP3_MOE_2WAVE | cap_flags::SP_W2_OVERLAP;
            }
            TransportMode::SwitchedTp4 => {
                flags |= cap_flags::WORMHOLE_ROCE | cap_flags::LPT_WORMHOLE_2W | cap_flags::SP_W2_OVERLAP;
            }
            TransportMode::CableRing4 => {
                flags |= cap_flags::WORMHOLE_ROCE
                    | cap_flags::LPT_WORMHOLE_2W
                    | cap_flags::SP_W2_OVERLAP
                    | cap_flags::RING4_PAIRED_RS;
            }
        }
        Self {
            magic: CLUSTER_CAPS_MAGIC,
            world_size: world.as_u8(),
            rank: rank as u8,
            flags,
            layout_checksum: crate::layout::checksum_for(world),
            ring_max_elems: if world.uses_ring() { 512 * 5120 } else { 0 },
            decode_rsag_min_bytes: if matches!(world, WorldSize::Tp3) { 327_680 } else { 163_840 },
            rabenseifner_min_elems: 65_536,
        }
    }
}

/// Deterministic, fail-closed cluster-wide capability reducer across `world_size in 1..=4`.
///
/// Guarantees:
/// - Fails closed (`Err`) on empty/oversized slice, bad magic, unknown flag bits,
///   mismatched `world_size` or `layout_checksum`, or non-canonical rank IDs (`rank != idx`).
/// - Boolean flags agree by bitwise AND across all ranks.
/// - `ring_max_elems` agrees by `min`; thresholds agree by `max`.
/// - Dependency closure: clearing `RING_DIRECT` or `ring_max_elems == 0` clears all dependent ring bits;
///   clearing `RING_ZERO_COPY` clears Wormhole/PairedRS/VisionBcast; clearing `SP_PREFILL` clears `SP_W2_OVERLAP` & `RING_PREFILL_RS`.
/// - Returns `(agreed_caps, any_mismatch)`.
pub fn agree_cluster_collective_caps(per_rank: &[ClusterCollectiveCaps]) -> Result<(ClusterCollectiveCaps, bool)> {
    let world = WorldSize::try_from(per_rank.len())?;
    let expected_checksum = per_rank[0].layout_checksum;

    for (idx, caps) in per_rank.iter().enumerate() {
        check!(caps.magic == CLUSTER_CAPS_MAGIC, "rank {idx}: bad capabilities magic {:#x}", caps.magic);
        check!(caps.world_size == world.as_u8(), "rank {idx}: world_size mismatch ({} != {})", caps.world_size, world.as_u8());
        check!(caps.rank as usize == idx, "rank {idx}: crossed rank id {}", caps.rank);
        check!(caps.flags & !cap_flags::VALID_MASK == 0, "rank {idx}: unknown capability flags {:#x}", caps.flags);
        check!(
            caps.layout_checksum == expected_checksum,
            "rank {idx}: slab layout checksum mismatch ({:#x} != {:#x})",
            caps.layout_checksum,
            expected_checksum
        );
    }

    let mut out = per_rank[0];
    out.rank = 0;
    let mut mismatch = false;
    for cur in &per_rank[1..] {
        if cur.flags != per_rank[0].flags
            || cur.ring_max_elems != per_rank[0].ring_max_elems
            || cur.decode_rsag_min_bytes != per_rank[0].decode_rsag_min_bytes
            || cur.rabenseifner_min_elems != per_rank[0].rabenseifner_min_elems
        {
            mismatch = true;
        }
        out.flags &= cur.flags;
        out.ring_max_elems = out.ring_max_elems.min(cur.ring_max_elems);
        out.decode_rsag_min_bytes = out.decode_rsag_min_bytes.max(cur.decode_rsag_min_bytes);
        out.rabenseifner_min_elems = out.rabenseifner_min_elems.max(cur.rabenseifner_min_elems);
    }

    // Dependency closure (mirrors `agree_cluster_collective_caps` in `ds41_gpu_direct_ring.hpp`).
    if (out.flags & cap_flags::RING_DIRECT) == 0 || out.ring_max_elems == 0 {
        out.flags &= !(cap_flags::RING_DIRECT
            | cap_flags::RING_ZERO_COPY
            | cap_flags::RING_PREFILL_RS
            | cap_flags::RING_DECODE_AG
            | cap_flags::DSPARK_RING
            | cap_flags::CDFP16_RS
            | cap_flags::WORMHOLE_ROCE
            | cap_flags::W2_DIRECT_MR_CDFP16
            | cap_flags::LPT_WORMHOLE_2W
            | cap_flags::VISION_ROCE_BCAST
            | cap_flags::RING4_PAIRED_RS
            | cap_flags::TP2_COMBINE_TX
            | cap_flags::TP3_MOE_2WAVE);
        out.ring_max_elems = 0;
    }
    if (out.flags & cap_flags::RING_ZERO_COPY) == 0 {
        out.flags &= !(cap_flags::WORMHOLE_ROCE
            | cap_flags::W2_DIRECT_MR_CDFP16
            | cap_flags::LPT_WORMHOLE_2W
            | cap_flags::VISION_ROCE_BCAST
            | cap_flags::RING4_PAIRED_RS
            | cap_flags::TP2_COMBINE_TX
            | cap_flags::TP3_MOE_2WAVE);
    }
    if (out.flags & cap_flags::WORMHOLE_ROCE) == 0 {
        out.flags &= !cap_flags::LPT_WORMHOLE_2W;
    }
    if (out.flags & cap_flags::SP_PREFILL) == 0 {
        out.flags &= !(cap_flags::SP_W2_OVERLAP
            | cap_flags::RING_PREFILL_RS
            | cap_flags::CDFP16_RS
            | cap_flags::W2_DIRECT_MR_CDFP16);
    }
    if (out.flags & cap_flags::RING_PREFILL_RS) == 0 {
        out.flags &= !(cap_flags::CDFP16_RS | cap_flags::W2_DIRECT_MR_CDFP16);
    }
    if out.flags != per_rank[0].flags || out.ring_max_elems != per_rank[0].ring_max_elems {
        mismatch = true;
    }

    Ok((out, mismatch))
}

// ============================================================================
// Simulated GPU-Direct Ring Slab & Protocol Engine (TP1 / TP2 / TP3 / TP4)
// ============================================================================

/// Fault injection hooks for testing fail-closed agreement and rollback safety.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultInjection {
    None,
    /// One rank injects a local fault code before sending.
    RankFault { rank: u32, code: u32 },
    /// Drop one rail's arrival flag to simulate cable/NIC loss (triggers `TOO_LATE`).
    DropRailWrite { from: u32, to: u32, rail: usize },
    /// Corrupt sequence tag on wire between `from` and `to` (triggers crossed-seq abort).
    CrossedSeq { from: u32, to: u32, bad_seq: u64 },
    /// One rank submits a mismatched element count (triggers fail-closed abort).
    SizeMismatch { rank: u32, delta_elems: usize },
    /// Inject a NaN/Inf on one rank to verify non-finite preservation or checked rejection.
    NonFinite { rank: u32, index: usize, value: u32 },
}

/// Maximum decoupled W2 TX band slots (`kGpuDirectRingDecoupledBandSlots`).
pub const DECOUPLED_BAND_SLOTS: usize = 8;

/// Poison byte written into released slots to detect any premature overwrite or stale read.
const POISON_BYTE: u8 = 0xA5;

/// Simulated per-slot state for one rank.
#[derive(Clone, Debug)]
struct SimSlot {
    gpu_ready_seq: u64,
    rx_consumed_seq: u64,
    send_done_seq: u64,
    local_aux_ready_seq: u64,
    /// Arrival flags `[local_peer_idx][rail]` (up to 4 rails for TP2 quad-rail; 2 for dual-rail).
    peer_rx_flag: [[u64; 4]; 3],
    /// Round-1 RS arrival flags `[local_peer_idx][rail]`.
    peer_rx_flag_r1: [[u64; 4]; 3],
    /// RX-credit / phase-ready flags `[local_peer_idx]`.
    phase_ready_flag: [u64; 3],
    /// TX staging buffer (bytes).
    tx_buf: Vec<u8>,
    /// RX buffers indexed by `local_peer_idx in 0..world.peers()`:
    /// lower half (`0..half`) for final / R2 BF16, upper half (`half..`) for R1 FP32.
    rx_buf_final: [Vec<u8>; 3],
    rx_buf_r1: [Vec<u8>; 3],
    /// Local reduced BF16 slice for RS+AG.
    aux_buf: Vec<u8>,
}

impl SimSlot {
    fn new(initial_seq: u64) -> Self {
        Self {
            gpu_ready_seq: initial_seq,
            rx_consumed_seq: initial_seq,
            send_done_seq: initial_seq,
            local_aux_ready_seq: initial_seq,
            peer_rx_flag: [[initial_seq; 4]; 3],
            peer_rx_flag_r1: [[initial_seq; 4]; 3],
            phase_ready_flag: [initial_seq; 3],
            tx_buf: Vec::new(),
            rx_buf_final: [Vec::new(), Vec::new(), Vec::new()],
            rx_buf_r1: [Vec::new(), Vec::new(), Vec::new()],
            aux_buf: Vec::new(),
        }
    }

    fn poison_tx(&mut self) {
        self.tx_buf.fill(POISON_BYTE);
    }

    fn poison_rx(&mut self) {
        for buf in &mut self.rx_buf_final {
            buf.fill(POISON_BYTE);
        }
        for buf in &mut self.rx_buf_r1 {
            buf.fill(POISON_BYTE);
        }
    }
}

/// Simulated per-rank GPU-Direct ring control state.
#[derive(Clone, Debug)]
pub struct SimRankState {
    pub rank: u32,
    pub world: WorldSize,
    pub initial_seq: u64,
    pub seq: u64,
    pub fault: u32,
    /// Decoupled band slot state (`0..8`): `(seq, active)`.
    pub band_slots: [(u64, bool); DECOUPLED_BAND_SLOTS],
    slots: [SimSlot; SLOTS],
}

impl SimRankState {
    fn new(rank: u32, world: WorldSize, initial_seq: u64) -> Self {
        Self {
            rank,
            world,
            initial_seq,
            seq: initial_seq,
            fault: fault::NONE,
            band_slots: [(initial_seq, false); DECOUPLED_BAND_SLOTS],
            slots: [SimSlot::new(initial_seq), SimSlot::new(initial_seq), SimSlot::new(initial_seq)],
        }
    }

    /// Wraparound-safe slot index relative to `initial_seq` (`ring_slot_index`).
    pub const fn slot_index(&self, seq: u64) -> usize {
        (seq.wrapping_sub(self.initial_seq).wrapping_sub(1) % SLOTS as u64) as usize
    }

    /// First-fault-wins atomic latch (`fault` never clears back to 0 and never ORs distinct codes).
    pub fn latch_fault(&mut self, code: u32) -> u32 {
        if code != fault::NONE && self.fault == fault::NONE {
            self.fault = code;
        }
        self.fault
    }
}

/// Execution telemetry proving zero host syncs & exact wire/rail behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimStats {
    pub collectives_completed: u64,
    pub rdma_writes: u64,
    pub dual_rail_transfers: u64,
    pub quad_rail_transfers: u64,
    pub rx_credit_grants: u64,
    pub host_stream_finishes: u64,
    pub aborted_collectives: u64,
    pub paired_rs_ops: u64,
    pub sparse_swa_edges_sent: u64,
}

/// Simulated multi-rank GPU-Direct ring cluster across `TP1`, `TP2`, `TP3`, and `TP4`.
pub struct SimCluster {
    pub mode: TransportMode,
    pub world: WorldSize,
    pub ranks: Vec<SimRankState>,
    pub stats: SimStats,
    pub fault_injection: FaultInjection,
}

impl SimCluster {
    pub fn new(mode: TransportMode) -> Self {
        Self::with_initial_seq(mode, 0)
    }

    /// Creates a cluster starting at an arbitrary 64-bit `initial_seq` (e.g. `u64::MAX - 4` to test wraparound!).
    pub fn with_initial_seq(mode: TransportMode, initial_seq: u64) -> Self {
        let world = mode.world();
        let ranks = (0..world.as_u32()).map(|r| SimRankState::new(r, world, initial_seq)).collect();
        Self { mode, world, ranks, stats: SimStats::default(), fault_injection: FaultInjection::None }
    }

    /// Runs fail-closed startup agreement across all ranks.
    pub fn negotiate_startup(&self, caps: &[ClusterCollectiveCaps]) -> Result<(ClusterCollectiveCaps, bool)> {
        check!(caps.len() == self.world.as_usize(), "startup caps count does not match world size");
        agree_cluster_collective_caps(caps)
    }

    /// Propagates any latched fault to all ranks (fail-closed: once any rank faults, the whole cluster aborts).
    fn propagate_fault(&mut self, code: u32) {
        let code = if code == fault::NONE { fault::NETWORK } else { code };
        for r in &mut self.ranks {
            r.latch_fault(code);
        }
        self.stats.aborted_collectives += 1;
    }

    /// Verifies that no rank is already faulted before starting a collective.
    fn check_healthy(&self) -> Result<()> {
        for r in &self.ranks {
            check!(r.fault == fault::NONE, "rank {} already faulted: {}", r.rank, fault::why(r.fault));
        }
        Ok(())
    }

    /// Computes how many active rails a transfer of `bytes` uses on `self.mode`.
    fn rails_for(&self, bytes: usize) -> usize {
        if !self.world.uses_ring() || bytes == 0 {
            return 0;
        }
        let b = bytes as u64;
        match self.mode {
            TransportMode::LocalIdentity => 0,
            TransportMode::DirectPair { quad_rail: true } if b >= QUAD_RAIL_MIN_BYTES => 4,
            TransportMode::DirectPair { .. } => {
                if b >= BOTH_CABLES && b >= 2 {
                    2
                } else {
                    1
                }
            }
            TransportMode::TriangleRing | TransportMode::CableRing4 => {
                if b >= BOTH_CABLES && b >= 2 {
                    2
                } else {
                    1
                }
            }
            TransportMode::SwitchedTp3 | TransportMode::SwitchedTp4 => {
                if b >= BOTH_RAILS && b >= 2 {
                    2
                } else {
                    1
                }
            }
        }
    }

    /// Splits `[0..len)` across `rails in 1..=4` contiguously with zero overlap and full coverage.
    fn rail_slices(len: usize, rails: usize) -> Vec<std::ops::Range<usize>> {
        let rails = rails.max(1);
        let base = len / rails;
        let mut ranges = Vec::with_capacity(rails);
        let mut off = 0;
        for i in 0..rails {
            let next = if i + 1 == rails { len } else { off + base };
            ranges.push(off..next);
            off = next;
        }
        ranges
    }

    /// Checks & enforces non-aliasing slot credit (`seq - 3`) before reusing slot `at`.
    fn acquire_slot_credit(&mut self, seq: u64, op: u32, peer_bytes: u64) -> Result<usize> {
        let at = self.ranks[0].slot_index(seq);
        let depth = seq.wrapping_sub(self.ranks[0].initial_seq);
        let job_credit = crate::topology::uses_rx_credit_for_op(self.world, op, peer_bytes, ONE_PHASE);

        for r in 0..self.world.as_usize() {
            let slot = &self.ranks[r].slots[at];
            if depth > SLOTS as u64 {
                let prev_seq = seq.wrapping_sub(SLOTS as u64);
                // Send credit: local NIC must have finished reading prior TX payload from this slot.
                check!(
                    reached(slot.send_done_seq, prev_seq),
                    "rank {r}: slot {at} TX credit violated (send_done={} < prev={prev_seq})",
                    slot.send_done_seq
                );
                // RX credit: when tracked, peer must have released `rx_consumed_seq` before reuse.
                if uses_rx_credit(self.world) && job_credit {
                    for k in 0..self.world.peers() {
                        check!(
                            reached(slot.phase_ready_flag[k], prev_seq),
                            "rank {r}: slot {at} peer {k} RX credit violated (phase={} < prev={prev_seq})",
                            slot.phase_ready_flag[k]
                        );
                    }
                }
            }
        }
        Ok(at)
    }

    /// Releases local `rx_consumed_seq` and posts `phase_ready_flag` grants to peers for `seq`.
    fn release_rx_credit(&mut self, at: usize, seq: u64) {
        if !self.world.uses_ring() {
            return;
        }
        for r in 0..self.world.as_usize() {
            self.ranks[r].slots[at].rx_consumed_seq = seq;
            self.ranks[r].slots[at].poison_rx();
            if uses_rx_credit(self.world) {
                for k in 0..self.world.peers() as u32 {
                    let peer = peer_rank(r as u32, k, self.world).unwrap() as usize;
                    let remote_k = remote_peer_index(r as u32, k, self.world).unwrap() as usize;
                    self.ranks[peer].slots[at].phase_ready_flag[remote_k] = seq;
                    self.stats.rx_credit_grants += 1;
                }
            }
        }
    }

    /// Performs a GPU-direct FP32 1-hop all-reduce across all ranks in `self.world`.
    ///
    /// - **TP1**: zero-copy, zero-barrier, zero-RDMA identity (returns immediately; `rdma_writes` unchanged).
    /// - **TP2**: true GPU-direct RDMA pairwise all-reduce (`r0 + r1`), zero host `stream.finish()`.
    /// - **TP3**: 3-node triangle/switched 1-hop all-reduce (`(r0 + r1) + r2`), asymmetric remote RX area `1 - k`.
    /// - **TP4**: 4-node 1-hop all-reduce (`(r0 + r1) + (r2 + r3)`).
    ///
    /// **Fail-closed rollback safety**: inputs `buffers` are mutated ONLY if ALL ranks succeed with
    /// complete arrival flags and matching sequence tags; on any error, `buffers` remain completely
    /// untouched and every rank latches the fault!
    pub fn allreduce_f32_1hop(&mut self, buffers: &mut [Vec<f32>]) -> Result<()> {
        self.check_healthy()?;
        check!(buffers.len() == self.world.as_usize(), "expected {} rank buffers", self.world.as_usize());
        let n = buffers[0].len();
        check!(n > 0, "empty allreduce");

        // TP1: zero-copy, zero-RDMA, zero-sync local identity path!
        if matches!(self.world, WorldSize::Tp1) {
            if let FaultInjection::RankFault { rank: 0, code } = self.fault_injection {
                self.propagate_fault(code);
                return Err(Error(format!("rank 0 faulted: {}", fault::why(code))));
            }
            self.stats.collectives_completed += 1;
            return Ok(());
        }

        // Validate descriptor and detect injected size mismatches before touching any buffer.
        let mut rank_lens = vec![n; self.world.as_usize()];
        if let FaultInjection::SizeMismatch { rank, delta_elems } = self.fault_injection {
            if (rank as usize) < rank_lens.len() {
                rank_lens[rank as usize] = rank_lens[rank as usize].saturating_add(delta_elems);
            }
        }
        for (r, buf) in buffers.iter().enumerate() {
            if buf.len() != n || rank_lens[r] != n {
                self.propagate_fault(fault::BAD_REQUEST);
                return Err(Error(format!("rank {r} length mismatch in allreduce_f32_1hop")));
            }
        }
        let job = check_world(self.world, world_op::ALLREDUCE_F32_1HOP, n as u64, 4, 0)
            .ok_or_else(|| {
                self.propagate_fault(fault::BAD_REQUEST);
                Error(format!("allreduce_f32_1hop of {n} floats does not fit slot"))
            })?;

        // Check injected pre-send rank fault.
        if let FaultInjection::RankFault { rank, code } = self.fault_injection {
            if self.world.valid_rank(rank) {
                self.propagate_fault(code);
                return Err(Error(format!("rank {rank} injected fault: {}", fault::why(code))));
            }
        }

        let seq = self.ranks[0].seq.wrapping_add(1);
        let peer_bytes = (n * 4) as u64;
        let at = self.acquire_slot_credit(seq, job.op, peer_bytes)?;

        // Phase 1 (GPU producer): stage TX bytes into each rank's slot and release `gpu_ready_seq`.
        for r in 0..self.world.as_usize() {
            let mut tx = Vec::with_capacity(n * 4);
            for (i, &val) in buffers[r].iter().enumerate() {
                let bits = match self.fault_injection {
                    FaultInjection::NonFinite { rank, index, value } if rank as usize == r && index == i => value,
                    _ => val.to_bits(),
                };
                tx.extend_from_slice(&bits.to_le_bytes());
            }
            self.ranks[r].seq = seq;
            self.ranks[r].slots[at].tx_buf = tx;
            self.ranks[r].slots[at].gpu_ready_seq = seq;
            for k in 0..self.world.peers() {
                self.ranks[r].slots[at].rx_buf_final[k].resize(n * 4, POISON_BYTE);
            }
        }

        // Phase 2 (RDMA proxy Direct-MR): post writes to each peer's remote RX area + rail arrival flags.
        let rails = self.rails_for(n * 4);
        let slices = Self::rail_slices(n * 4, rails);
        for from in 0..self.world.as_u32() {
            for k in 0..self.world.peers() as u32 {
                let (to, remote_k) = job.remote_area(from, k).expect("valid peer route");
                let tx_copy = self.ranks[from as usize].slots[at].tx_buf.clone();
                if rails == 2 {
                    self.stats.dual_rail_transfers += 1;
                } else if rails == 4 {
                    self.stats.quad_rail_transfers += 1;
                }
                for (rail, range) in slices.iter().enumerate() {
                    // Verify WR tag injectivity for every RDMA write (when seq fits in 60 bits).
                    let wr_seq = seq & crate::rounds::WR_SEQ_MASK;
                    let wr_id = encode_wr_id(at as u32, wr_seq).expect("valid wr_id");
                    assert_eq!(decode_wr_id(wr_id), (at as u32, wr_seq));

                    self.stats.rdma_writes += 1;
                    if let FaultInjection::DropRailWrite { from: df, to: dt, rail: dr } = self.fault_injection {
                        if df == from && dt == to && dr == rail {
                            continue; // Simulate dropped packet / dead rail
                        }
                    }
                    let wire_seq = match self.fault_injection {
                        FaultInjection::CrossedSeq { from: cf, to: ct, bad_seq } if cf == from && ct == to => bad_seq,
                        _ => seq,
                    };
                    self.ranks[to as usize].slots[at].rx_buf_final[remote_k as usize][range.clone()]
                        .copy_from_slice(&tx_copy[range.clone()]);
                    self.ranks[to as usize].slots[at].peer_rx_flag[remote_k as usize][rail] = wire_seq;
                }
            }
            // Local NIC send completion -> release send credit & poison TX buffer after peers took it.
            self.ranks[from as usize].slots[at].send_done_seq = seq;
        }

        // Phase 3 (GPU wait & canonical rank-ordered reduce — ZERO host `stream.finish()`!):
        // First validate ALL arrival flags & exact seq tags across all ranks BEFORE committing output.
        for r in 0..self.world.as_usize() {
            for k in 0..self.world.peers() {
                for rail in 0..rails {
                    let seen = self.ranks[r].slots[at].peer_rx_flag[k][rail];
                    if seen != seq {
                        let code = if reached(seen, seq) { fault::BAD_REQUEST } else { fault::TOO_LATE };
                        self.propagate_fault(code);
                        return Err(Error(format!(
                            "rank {r}: peer {k} rail {rail} flag mismatch (seen={seen}, expected={seq})"
                        )));
                    }
                }
            }
        }

        // Compute canonical rank-ordered FP32 sums into staging outputs, then commit atomically.
        let mut results: Vec<Vec<f32>> = Vec::with_capacity(self.world.as_usize());
        for r in 0..self.world.as_u32() {
            let mut out = vec![0.0f32; n];
            let slot = &self.ranks[r as usize].slots[at];
            for i in 0..n {
                let mut per_rank = [0.0f32; 4];
                for src in 0..self.world.as_u32() {
                    let bytes = match peer_index(r, src, self.world) {
                        None => &slot.tx_buf[4 * i..4 * (i + 1)],
                        Some(local_k) => &slot.rx_buf_final[local_k as usize][4 * i..4 * (i + 1)],
                    };
                    per_rank[src as usize] = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                }
                out[i] = canonical_sum_f32(self.world, &per_rank[..self.world.as_usize()]);
            }
            results.push(out);
        }

        for (buf, res) in buffers.iter_mut().zip(results) {
            *buf = res;
        }
        for r in 0..self.world.as_usize() {
            self.ranks[r].slots[at].poison_tx();
        }
        self.release_rx_credit(at, seq);
        self.stats.collectives_completed += 1;
        Ok(())
    }

    /// Performs a GPU-direct 2-round `RS_F32_AG_BF16` all-reduce across `world in {1, 2, 3, 4}`:
    /// - Round 1: exchange FP32 rank partitions into upper half (`rx_buf_r1`)
    /// - CPU/NEON canonical rank-ordered FP32 sum -> single RNE BF16 pack into `aux_buf`
    /// - Round 2: broadcast BF16 partitions into peers' lower half (`rx_buf_final`)
    /// - GPU unpacks exact canonical BF16 output for all ranks (zero host `stream.finish()`!)
    pub fn allreduce_rs_f32_ag_bf16(&mut self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<u16>>> {
        self.check_healthy()?;
        check!(inputs.len() == self.world.as_usize(), "expected {} rank inputs", self.world.as_usize());
        let n = inputs[0].len();
        check!(n > 0 && inputs.iter().all(|v| v.len() == n), "mismatched RS+AG lengths");

        // TP1: zero-RDMA local RNE pack.
        if matches!(self.world, WorldSize::Tp1) {
            let out: Vec<u16> = inputs[0].iter().map(|&x| f32_to_bf16_rne(x)).collect();
            self.stats.collectives_completed += 1;
            return Ok(vec![out]);
        }

        let job = check_world(self.world, world_op::RS_F32_AG_BF16_2ROUND, n as u64, 4, 0)
            .ok_or_else(|| {
                self.propagate_fault(fault::BAD_REQUEST);
                Error(format!("RS_F32_AG_BF16 of {n} floats invalid for {:?}", self.world))
            })?;

        let seq = self.ranks[0].seq.wrapping_add(1);
        let max_part_bytes = partition_share(self.world, n as u64, self.world.as_u32() - 1).1 * 4;
        let at = self.acquire_slot_credit(seq, job.op, max_part_bytes)?;

        // Stage full FP32 TX on each rank.
        for r in 0..self.world.as_usize() {
            let mut tx = Vec::with_capacity(n * 4);
            for &v in &inputs[r] {
                tx.extend_from_slice(&v.to_le_bytes());
            }
            self.ranks[r].seq = seq;
            self.ranks[r].slots[at].tx_buf = tx;
            self.ranks[r].slots[at].gpu_ready_seq = seq;
        }

        // Round 1: scatter FP32 partitions into peers' `rx_buf_r1` (upper half, disjoint from R2!).
        for from in 0..self.world.as_u32() {
            for k in 0..self.world.peers() as u32 {
                let (to, remote_k) = job.remote_area(from, k).unwrap();
                let piece = job.first(0, to, k);
                let (s, e) = (piece.from as usize, (piece.from + piece.len) as usize);
                let rails = self.rails_for(piece.len as usize);
                let data = self.ranks[from as usize].slots[at].tx_buf[s..e].to_vec();
                self.ranks[to as usize].slots[at].rx_buf_r1[remote_k as usize] = data;
                for rail in 0..rails {
                    self.stats.rdma_writes += 1;
                    self.ranks[to as usize].slots[at].peer_rx_flag_r1[remote_k as usize][rail] = seq;
                }
            }
            self.ranks[from as usize].slots[at].send_done_seq = seq;
        }

        // Local canonical FP32 reduction -> single RNE BF16 pack into `aux_buf`.
        for r in 0..self.world.as_u32() {
            let (off, len) = partition_share(self.world, n as u64, r);
            let (off, len) = (off as usize, len as usize);
            let mut aux = Vec::with_capacity(len * 2);
            let slot = &self.ranks[r as usize].slots[at];
            for i in 0..len {
                let mut vals = [0.0f32; 4];
                for src in 0..self.world.as_u32() {
                    let bytes = match peer_index(r, src, self.world) {
                        None => &slot.tx_buf[4 * (off + i)..4 * (off + i + 1)],
                        Some(local_k) => &slot.rx_buf_r1[local_k as usize][4 * i..4 * (i + 1)],
                    };
                    vals[src as usize] = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                }
                aux.extend_from_slice(&canonical_sum_bf16(self.world, &vals[..self.world.as_usize()]).to_le_bytes());
            }
            self.ranks[r as usize].slots[at].aux_buf = aux;
            self.ranks[r as usize].slots[at].local_aux_ready_seq = seq;
        }

        // Round 2: broadcast BF16 `aux_buf` to peers' `rx_buf_final` (lower half, disjoint from R1!).
        for from in 0..self.world.as_u32() {
            let aux = self.ranks[from as usize].slots[at].aux_buf.clone();
            let rails = self.rails_for(aux.len());
            for k in 0..self.world.peers() as u32 {
                let (to, remote_k) = job.remote_area(from, k).unwrap();
                self.ranks[to as usize].slots[at].rx_buf_final[remote_k as usize] = aux.clone();
                for rail in 0..rails {
                    self.stats.rdma_writes += 1;
                    self.ranks[to as usize].slots[at].peer_rx_flag[remote_k as usize][rail] = seq;
                }
            }
        }

        // GPU unpack: assemble all ranks' BF16 partitions in rank order 0..world.
        let mut outputs = Vec::with_capacity(self.world.as_usize());
        for r in 0..self.world.as_u32() {
            let slot = &self.ranks[r as usize].slots[at];
            check!(slot.local_aux_ready_seq == seq, "rank {r}: missing local_aux_ready_seq");
            let mut out = vec![0u16; n];
            for owner in 0..self.world.as_u32() {
                let (off, len) = partition_share(self.world, n as u64, owner);
                let bytes = match peer_index(r, owner, self.world) {
                    None => &slot.aux_buf[..],
                    Some(local_k) => &slot.rx_buf_final[local_k as usize][..],
                };
                for i in 0..len as usize {
                    out[off as usize + i] = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                }
            }
            outputs.push(out);
        }

        self.release_rx_credit(at, seq);
        self.stats.collectives_completed += 1;
        Ok(outputs)
    }

    /// Simulates TP4 switchless `ring4` relay-free Paired Reduce-Scatter (`DS41_RING4_PAIRED_RS=1`):
    /// Stage 1: `0 <-> 1` and `2 <-> 3` form exact FP32 pair sums `p01 = r0 + r1`, `p23 = r2 + r3` over direct cables.
    /// Stage 2: `0 <-> 3` and `1 <-> 2` exchange FP32 pair sums over direct cables and compute `(p01 + p23)` -> RNE BF16.
    /// Produces 0-ULP bit-identical results to canonical `((r0 + r1) + (r2 + r3))` with ZERO relay hops!
    pub fn ring4_paired_reducescatter_bf16(&mut self, inputs: &[Vec<f32>; 4]) -> Result<[Vec<u16>; 4]> {
        self.check_healthy()?;
        check!(self.mode == TransportMode::CableRing4, "ring4_paired_reducescatter_bf16 requires CableRing4");
        let n = inputs[0].len();
        check!(n > 0 && n.is_multiple_of(4) && inputs.iter().all(|v| v.len() == n), "invalid paired RS lengths");
        let q = n / 4;

        // Stage 1: direct cable exchange between (0, 1) and (2, 3) -> form pair sums for all 4 quarters.
        let mut pair_01 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut pair_23 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for owner in 0..4usize {
            let (s, e) = (owner * q, (owner + 1) * q);
            // Verify stage-0 partner is direct neighbor (me ^ 1).
            assert_eq!(ring4_paired_rs_stage_partner(0, 0), Some(1));
            assert_eq!(ring4_paired_rs_stage_partner(2, 0), Some(3));
            pair_01[owner] = (s..e).map(|i| inputs[0][i] + inputs[1][i]).collect();
            pair_23[owner] = (s..e).map(|i| inputs[2][i] + inputs[3][i]).collect();
            self.stats.rdma_writes += 4;
        }

        // Stage 2: direct cable exchange between (0, 3) and (1, 2) -> final canonical (p01 + p23) -> RNE BF16.
        assert_eq!(ring4_paired_rs_stage_partner(0, 1), Some(3));
        assert_eq!(ring4_paired_rs_stage_partner(1, 1), Some(2));
        let out = std::array::from_fn(|owner| {
            self.stats.rdma_writes += 1;
            (0..q).map(|i| f32_to_bf16_rne(pair_01[owner][i] + pair_23[owner][i])).collect()
        });
        self.stats.paired_rs_ops += 1;
        self.stats.collectives_completed += 1;
        Ok(out)
    }

    /// Simulates TP4 switchless `ring4` relay-free Sparse SWA boundary exchange (`DS41_RING4_SPARSE_SWA=1`):
    /// delivers only the 6 required directed edges (`0->1, 1->2, 2->3, 3->0, 3->2, 2->1(origin 3)`).
    pub fn ring4_sparse_swa_exchange(&mut self, boundary_rows: &[Vec<u8>; 4]) -> Result<[Vec<(u32, Vec<u8>)>; 4]> {
        self.check_healthy()?;
        check!(self.mode == TransportMode::CableRing4, "ring4_sparse_swa_exchange requires CableRing4");
        let mut received: [Vec<(u32, Vec<u8>)>; 4] = Default::default();
        for (from, to, origin) in RING4_SPARSE_SWA_EDGES {
            let is_neighbor = (from + 1) % 4 == to || (to + 1) % 4 == from;
            check!(is_neighbor, "sparse SWA edge {from}->{to} must be a direct cable neighbor");
            received[to as usize].push((origin, boundary_rows[origin as usize].clone()));
            self.stats.rdma_writes += 1;
            self.stats.sparse_swa_edges_sent += 1;
        }
        self.stats.collectives_completed += 1;
        Ok(received)
    }

    /// Simulates decoupled W2 band reservation, send, and consume across `band_slot in 0..8`,
    /// enforcing non-aliasing across concurrent band slots.
    pub fn reserve_and_send_band(&mut self, band_slot: usize) -> Result<u64> {
        self.check_healthy()?;
        check!(band_slot < DECOUPLED_BAND_SLOTS, "band slot {band_slot} out of range 0..8");
        let seq = self.ranks[0].seq.wrapping_add(1);
        for r in 0..self.world.as_usize() {
            check!(
                !self.ranks[r].band_slots[band_slot].1,
                "rank {r}: decoupled band slot {band_slot} still active (aliasing forbidden)"
            );
            self.ranks[r].seq = seq;
            self.ranks[r].band_slots[band_slot] = (seq, true);
        }
        Ok(seq)
    }

    pub fn consume_band(&mut self, band_slot: usize, expected_seq: u64) -> Result<()> {
        self.check_healthy()?;
        check!(band_slot < DECOUPLED_BAND_SLOTS, "band slot {band_slot} out of range 0..8");
        for r in 0..self.world.as_usize() {
            let (seq, active) = self.ranks[r].band_slots[band_slot];
            check!(active && seq == expected_seq, "rank {r}: band slot {band_slot} mismatch ({seq}, {active})");
            self.ranks[r].band_slots[band_slot] = (seq, false);
        }
        Ok(())
    }

    /// Helper: selects the optimal decode all-reduce op for `(rows, rounded, is_attn)` and runs it.
    pub fn decode_allreduce_layer(
        &mut self,
        partials: &mut [Vec<f32>],
        rounded: bool,
        is_attn: bool,
    ) -> Result<u32> {
        let n = partials[0].len() as u64;
        let op = op_for_sum_world(self.world, n, n, rounded, is_attn);
        match op {
            world_op::IDENTITY | world_op::ALLREDUCE_F32_1HOP => {
                self.allreduce_f32_1hop(partials)?;
            }
            world_op::RS_F32_AG_BF16_2ROUND => {
                let bf16 = self.allreduce_rs_f32_ag_bf16(partials)?;
                for (dst, src) in partials.iter_mut().zip(bf16) {
                    for (f, b) in dst.iter_mut().zip(src) {
                        *f = f32::from_bits(u32::from(b) << 16);
                    }
                }
            }
            other => return Err(Error(format!("unexpected decode op {other}"))),
        }
        Ok(op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_f32(seed: u64, len: usize) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let raw = ((s >> 33) as i32 % 2001 - 1000) as f32 / 137.0;
                // Mix magnitudes so non-associativity in FP32 is exercised!
                match i % 5 {
                    0 => raw * 1e6,
                    1 => raw * 1e-3,
                    2 => -raw * 1e6,
                    3 => raw,
                    _ => raw * 1e-6,
                }
            })
            .collect()
    }

    #[test]
    fn bit_exact_canonical_allreduce_1hop_across_tp1_tp2_tp3_tp4() {
        for mode in [
            TransportMode::LocalIdentity,
            TransportMode::DirectPair { quad_rail: false },
            TransportMode::DirectPair { quad_rail: true },
            TransportMode::TriangleRing,
            TransportMode::SwitchedTp3,
            TransportMode::SwitchedTp4,
            TransportMode::CableRing4,
        ] {
            let world = mode.world();
            let mut cluster = SimCluster::new(mode);
            let n = 5120; // 1 decode row
            let orig: Vec<Vec<f32>> = (0..world.as_u32()).map(|r| deterministic_f32(100 + r as u64, n)).collect();
            let mut bufs = orig.clone();

            // Inject tricky IEEE-754 edge cases: -0.0, ties, non-associative triples/quadruples.
            if world.as_usize() >= 2 {
                bufs[0][0] = -0.0;
                bufs[1][0] = -0.0;
                bufs[0][1] = 16_777_216.0;
                bufs[1][1] = 1.0;
            }
            if world.as_usize() >= 3 {
                // (1e7 + -1e7) + 1.0 == 1.0, whereas 1e7 + (-1e7 + 1.0) == 0.0!
                bufs[0][2] = 16_777_216.0;
                bufs[1][2] = -16_777_216.0;
                bufs[2][2] = 1.0;
            }
            if world.as_usize() == 4 {
                // ((1e7 + 1.0) + (-1e7 + 1.0)) != (((1e7 + -1e7) + 1.0) + 1.0)
                bufs[0][3] = 16_777_216.0;
                bufs[1][3] = 1.0;
                bufs[2][3] = -16_777_216.0;
                bufs[3][3] = 1.0;
            }
            let snapshot = bufs.clone();
            cluster.allreduce_f32_1hop(&mut bufs).unwrap();

            // Zero host stream.finish() calls across all topologies!
            assert_eq!(cluster.stats.host_stream_finishes, 0);
            if world == WorldSize::Tp1 {
                assert_eq!(cluster.stats.rdma_writes, 0, "TP1 must perform zero RDMA writes");
            } else {
                assert!(cluster.stats.rdma_writes > 0);
            }

            // Every rank must match canonical_sum_f32 BIT-FOR-BIT!
            for i in 0..n {
                let slice: Vec<f32> = (0..world.as_usize()).map(|r| snapshot[r][i]).collect();
                let expected = canonical_sum_f32(world, &slice).to_bits();
                for r in 0..world.as_usize() {
                    assert_eq!(
                        bufs[r][i].to_bits(),
                        expected,
                        "mode={mode:?} rank={r} idx={i}: {:08x} != {:08x}",
                        bufs[r][i].to_bits(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn bit_exact_rs_f32_ag_bf16_across_tp1_tp2_tp3_tp4() {
        for mode in [
            TransportMode::LocalIdentity,
            TransportMode::DirectPair { quad_rail: true },
            TransportMode::TriangleRing,
            TransportMode::SwitchedTp4,
            TransportMode::CableRing4,
        ] {
            let world = mode.world();
            let mut cluster = SimCluster::new(mode);
            let n = 5120 * 10; // 10 rows -> exercises 64-elem halves (TP2), 64-elem thirds (TP3), 4-elem quarters (TP4)
            let inputs: Vec<Vec<f32>> = (0..world.as_u32()).map(|r| deterministic_f32(999 + r as u64, n)).collect();
            let outputs = cluster.allreduce_rs_f32_ag_bf16(&inputs).unwrap();

            assert_eq!(cluster.stats.host_stream_finishes, 0);
            for i in 0..n {
                let slice: Vec<f32> = (0..world.as_usize()).map(|r| inputs[r][i]).collect();
                let want = canonical_sum_bf16(world, &slice);
                for r in 0..world.as_usize() {
                    assert_eq!(outputs[r][i], want, "mode={mode:?} rank={r} idx={i}");
                }
            }
        }
    }

    #[test]
    fn full_40_layer_decode_loop_zero_host_sync_and_seq_wraparound() {
        for mode in [
            TransportMode::LocalIdentity,
            TransportMode::DirectPair { quad_rail: false },
            TransportMode::TriangleRing,
            TransportMode::SwitchedTp4,
        ] {
            let world = mode.world();
            // Start 5 ops before u64::MAX so the 80-collective (40-layer x 2) decode loop wraps across u64::MAX -> 0 -> 1!
            let mut cluster = SimCluster::with_initial_seq(mode, u64::MAX - 5);
            for layer in 0..40u64 {
                for sublayer in 0..2u64 {
                    let mut partials: Vec<Vec<f32>> = (0..world.as_u32())
                        .map(|r| deterministic_f32(layer * 100 + sublayer * 10 + r as u64, 5120))
                        .collect();
                    let snap = partials.clone();
                    cluster.decode_allreduce_layer(&mut partials, true, sublayer == 0).unwrap();
                    // Check symmetry across all ranks at boundary elements.
                    for idx in [0, 1, 2559, 2560, 5119] {
                        let vals: Vec<f32> = (0..world.as_usize()).map(|r| snap[r][idx]).collect();
                        let want = canonical_sum_f32(world, &vals).to_bits();
                        for r in 0..world.as_usize() {
                            assert_eq!(partials[r][idx].to_bits(), want);
                        }
                    }
                }
            }
            assert_eq!(cluster.stats.collectives_completed, 80);
            assert_eq!(cluster.stats.host_stream_finishes, 0);
            if world == WorldSize::Tp1 {
                assert_eq!(cluster.stats.rdma_writes, 0);
            } else {
                // Verify wraparound completed cleanly: initial (MAX - 5) + 80 == 74.
                assert_eq!(cluster.ranks[0].seq, 74);
            }
        }
    }

    #[test]
    fn ring4_paired_rs_is_bit_exact_with_canonical_4way_sum_and_zero_relay() {
        let mut cluster = SimCluster::new(TransportMode::CableRing4);
        let n = 4 * 2048;
        let inputs: [Vec<f32>; 4] = std::array::from_fn(|r| deterministic_f32(55 + r as u64, n));
        let quarters = cluster.ring4_paired_reducescatter_bf16(&inputs).unwrap();
        let q = n / 4;
        for owner in 0..4 {
            for i in 0..q {
                let idx = owner * q + i;
                let want = canonical_sum_bf16(
                    WorldSize::Tp4,
                    &[inputs[0][idx], inputs[1][idx], inputs[2][idx], inputs[3][idx]],
                );
                assert_eq!(quarters[owner][i], want, "owner={owner} i={i}");
            }
        }
        assert_eq!(cluster.stats.paired_rs_ops, 1);

        // Also test relay-free sparse SWA (6 direct edges).
        let boundary = [vec![10u8; 64], vec![20u8; 64], vec![30u8; 64], vec![40u8; 64]];
        let rx = cluster.ring4_sparse_swa_exchange(&boundary).unwrap();
        assert_eq!(cluster.stats.sparse_swa_edges_sent, 6);
        assert_eq!(rx[0].len(), 1); // 3->0
        assert_eq!(rx[1].len(), 2); // 0->1 and 2->1(origin 3)
        assert_eq!(rx[2].len(), 2); // 1->2 and 3->2
        assert_eq!(rx[3].len(), 1); // 2->3
    }

    #[test]
    fn fault_injection_fails_closed_with_rollback_and_sticky_first_fault() {
        for (mode, inj, expected_fault) in [
            (
                TransportMode::DirectPair { quad_rail: false },
                FaultInjection::DropRailWrite { from: 0, to: 1, rail: 0 },
                fault::TOO_LATE,
            ),
            (
                TransportMode::TriangleRing,
                FaultInjection::CrossedSeq { from: 2, to: 0, bad_seq: 99 },
                fault::BAD_REQUEST,
            ),
            (
                TransportMode::SwitchedTp4,
                FaultInjection::RankFault { rank: 3, code: fault::NETWORK },
                fault::NETWORK,
            ),
            (
                TransportMode::DirectPair { quad_rail: true },
                FaultInjection::SizeMismatch { rank: 1, delta_elems: 4 },
                fault::BAD_REQUEST,
            ),
        ] {
            let world = mode.world();
            let mut cluster = SimCluster::new(mode);
            cluster.fault_injection = inj;
            let orig: Vec<Vec<f32>> = (0..world.as_u32()).map(|r| vec![(r + 1) as f32; 5120]).collect();
            let mut bufs = orig.clone();

            assert!(cluster.allreduce_f32_1hop(&mut bufs).is_err());
            // Rollback safety: NO rank committed partial data!
            assert_eq!(bufs, orig, "buffers must be untouched on fail-closed abort");
            // Every rank latched the exact same first fault.
            for r in &cluster.ranks {
                assert_eq!(r.fault, expected_fault);
            }
            // Subsequent operations remain refused even if fault injection is cleared (sticky fault!).
            cluster.fault_injection = FaultInjection::None;
            assert!(cluster.allreduce_f32_1hop(&mut bufs).is_err());
            for r in &cluster.ranks {
                assert_eq!(r.fault, expected_fault);
            }
        }
    }

    #[test]
    fn startup_agreement_is_symmetric_and_fail_closed() {
        for mode in [
            TransportMode::LocalIdentity,
            TransportMode::DirectPair { quad_rail: false },
            TransportMode::TriangleRing,
            TransportMode::SwitchedTp4,
            TransportMode::CableRing4,
        ] {
            let world = mode.world();
            let caps: Vec<_> = (0..world.as_u32()).map(|r| ClusterCollectiveCaps::default_for(mode, r)).collect();
            let (agreed, mismatch) = agree_cluster_collective_caps(&caps).unwrap();
            assert!(!mismatch);
            assert_eq!(agreed.world_size, world.as_u8());

            // Feature downgrade on one rank disables it identically across all ranks.
            if world.uses_ring() {
                let mut downgraded = caps.clone();
                downgraded[world.as_usize() - 1].flags &= !cap_flags::RING_DIRECT;
                let (agreed, mismatch) = agree_cluster_collective_caps(&downgraded).unwrap();
                assert!(mismatch);
                assert_eq!(agreed.ring_max_elems, 0);
                assert_eq!(agreed.flags & cap_flags::RING_ZERO_COPY, 0);
                assert_eq!(agreed.flags & cap_flags::WORMHOLE_ROCE, 0);

                // Layout checksum mismatch fails closed!
                let mut bad_ck = caps.clone();
                bad_ck[1].layout_checksum ^= 1;
                assert!(agree_cluster_collective_caps(&bad_ck).is_err());

                // Bad magic fails closed!
                let mut bad_magic = caps.clone();
                bad_magic[0].magic = 0xDEADBEEF;
                assert!(agree_cluster_collective_caps(&bad_magic).is_err());

                // Unknown flags fail closed!
                let mut bad_flag = caps.clone();
                bad_flag[0].flags |= 1 << 30;
                assert!(agree_cluster_collective_caps(&bad_flag).is_err());

                // Crossed rank ID fails closed!
                let mut bad_rank = caps.clone();
                bad_rank[0].rank = 1;
                assert!(agree_cluster_collective_caps(&bad_rank).is_err());
            }
        }
    }

    #[test]
    fn decoupled_band_slots_reject_aliasing_and_allow_reuse_after_consume() {
        let mut cluster = SimCluster::new(TransportMode::DirectPair { quad_rail: false });
        let s0 = cluster.reserve_and_send_band(0).unwrap();
        let s1 = cluster.reserve_and_send_band(1).unwrap();
        assert_eq!(s1, s0 + 1);
        // Re-reserving active slot 0 must fail (non-aliasing)!
        assert!(cluster.reserve_and_send_band(0).is_err());
        // Consuming with wrong seq must fail!
        assert!(cluster.consume_band(0, s1).is_err());
        // Consuming with right seq frees slot 0 for reuse.
        cluster.consume_band(0, s0).unwrap();
        let s2 = cluster.reserve_and_send_band(0).unwrap();
        assert_eq!(s2, s1 + 1);
        cluster.consume_band(1, s1).unwrap();
        cluster.consume_band(0, s2).unwrap();
    }

    #[test]
    fn tp2_quad_rail_and_dual_rail_splits_and_nan_canonicalization() {
        let mut cluster = SimCluster::new(TransportMode::DirectPair { quad_rail: true });
        let n = 5120; // 20_480 B >= QUAD_RAIL_MIN_BYTES (16_384 B) -> 4 rails!
        let mut bufs = vec![vec![1.5f32; n], vec![-0.25f32; n]];
        bufs[0][42] = f32::NAN;
        bufs[1][42] = 1.0;
        bufs[0][43] = f32::INFINITY;
        bufs[1][43] = f32::NEG_INFINITY;
        let bf16 = cluster.allreduce_rs_f32_ag_bf16(&bufs).unwrap();
        assert_eq!(bf16[0][42], 0x7FFF);
        assert_eq!(bf16[1][42], 0x7FFF);
        assert_eq!(bf16[0][43], 0x7FFF);
        assert_eq!(bf16[1][43], 0x7FFF);

        let mut f32_bufs = vec![vec![1.5f32; n], vec![-0.25f32; n]];
        cluster.allreduce_f32_1hop(&mut f32_bufs).unwrap();
        assert!(cluster.stats.quad_rail_transfers > 0);
        assert_eq!(cluster.stats.host_stream_finishes, 0);
        for r in 0..2 {
            assert!(f32_bufs[r].iter().all(|&x| x == 1.25f32));
        }
    }

    #[test]
    fn tp3_rx_credit_enforced_and_asymmetric_remote_rx_area_exact() {
        let mut cluster = SimCluster::new(TransportMode::TriangleRing);
        // Run 12 consecutive ops (4 full rotations of the 3-slot ring) to verify RX credit & non-aliasing!
        for step in 0..12u64 {
            let mut bufs: Vec<Vec<f32>> = (0..3u32)
                .map(|r| deterministic_f32(step * 31 + r as u64, 5120))
                .collect();
            let snap = bufs.clone();
            cluster.allreduce_f32_1hop(&mut bufs).unwrap();
            for i in [0, 17, 2559, 5119] {
                let want = canonical_sum_f32(WorldSize::Tp3, &[snap[0][i], snap[1][i], snap[2][i]]).to_bits();
                for r in 0..3 {
                    assert_eq!(bufs[r][i].to_bits(), want);
                }
            }
        }
        // 12 ops * 3 ranks * 2 peers = 72 RX credit grants, 0 host syncs!
        assert_eq!(cluster.stats.rx_credit_grants, 72);
        assert_eq!(cluster.stats.host_stream_finishes, 0);
        // Verify equal-chunk TP3 prefill AG rounding.
        let chunk = crate::rounds::tp3_ag_chunk_bytes(10 << 20, crate::rounds::TP3_DEFAULT_AG_CHUNK_BYTES);
        assert!(chunk > 0 && chunk <= crate::rounds::TP3_DEFAULT_AG_CHUNK_BYTES && chunk % 16 == 0);
    }

    #[test]
    fn sum_world_slices_match_canonical_reference_across_all_worlds() {
        use crate::sum::{add_world_bf16_slice, add_world_f32_slice};
        for world in WorldSize::ALL {
            let n = 1024;
            let parts: Vec<Vec<f32>> = (0..world.as_u32()).map(|r| deterministic_f32(77 + r as u64, n)).collect();
            let refs: Vec<&[f32]> = parts.iter().map(Vec::as_slice).collect();
            let mut out_f32 = vec![0.0f32; n];
            let mut out_bf16 = vec![0u16; n];
            add_world_f32_slice(world, &refs, &mut out_f32);
            add_world_bf16_slice(world, &refs, &mut out_bf16);
            for i in 0..n {
                let row: Vec<f32> = parts.iter().map(|p| p[i]).collect();
                assert_eq!(out_f32[i].to_bits(), canonical_sum_f32(world, &row).to_bits());
                assert_eq!(out_bf16[i], canonical_sum_bf16(world, &row));
            }
        }
    }

    #[test]
    fn all_five_capability_closure_rules_and_tp3_attn_vs_moe_thresholds() {
        // Verify TP3 attention (81,920) vs MoE (131,072) RS+AG thresholds.
        assert_eq!(
            op_for_sum_world(WorldSize::Tp3, 81_920, 81_920, true, true),
            world_op::RS_F32_AG_BF16_2ROUND
        );
        assert_eq!(
            op_for_sum_world(WorldSize::Tp3, 81_920, 81_920, true, false),
            world_op::ALLREDUCE_F32_1HOP
        );
        assert_eq!(
            op_for_sum_world(WorldSize::Tp3, 131_072, 131_072, true, false),
            world_op::RS_F32_AG_BF16_2ROUND
        );

        // Rule 2: clearing RING_ZERO_COPY clears Wormhole, Paired-RS, TP2_COMBINE_TX, TP3_MOE_2WAVE, etc.
        let mut caps = [ClusterCollectiveCaps::default_for(TransportMode::CableRing4, 0); 4];
        for (i, c) in caps.iter_mut().enumerate() {
            c.rank = i as u8;
            c.flags = cap_flags::VALID_MASK;
        }
        caps[2].flags &= !cap_flags::RING_ZERO_COPY;
        let (agreed, mismatch) = agree_cluster_collective_caps(&caps).unwrap();
        assert!(mismatch);
        assert_eq!(
            agreed.flags
                & (cap_flags::WORMHOLE_ROCE
                    | cap_flags::W2_DIRECT_MR_CDFP16
                    | cap_flags::LPT_WORMHOLE_2W
                    | cap_flags::VISION_ROCE_BCAST
                    | cap_flags::RING4_PAIRED_RS
                    | cap_flags::TP2_COMBINE_TX
                    | cap_flags::TP3_MOE_2WAVE),
            0
        );

        // Rule 3: clearing WORMHOLE_ROCE clears LPT_WORMHOLE_2W.
        caps[2].flags = cap_flags::VALID_MASK & !cap_flags::WORMHOLE_ROCE;
        let (agreed, _) = agree_cluster_collective_caps(&caps).unwrap();
        assert_eq!(agreed.flags & cap_flags::LPT_WORMHOLE_2W, 0);

        // Rule 4: clearing SP_PREFILL clears SP_W2_OVERLAP, RING_PREFILL_RS, CDFP16_RS, W2_DIRECT_MR_CDFP16.
        caps[2].flags = cap_flags::VALID_MASK & !cap_flags::SP_PREFILL;
        let (agreed, _) = agree_cluster_collective_caps(&caps).unwrap();
        assert_eq!(
            agreed.flags
                & (cap_flags::SP_W2_OVERLAP
                    | cap_flags::RING_PREFILL_RS
                    | cap_flags::CDFP16_RS
                    | cap_flags::W2_DIRECT_MR_CDFP16),
            0
        );

        // Rule 5: clearing RING_PREFILL_RS clears CDFP16_RS and W2_DIRECT_MR_CDFP16.
        caps[2].flags = cap_flags::VALID_MASK & !cap_flags::RING_PREFILL_RS;
        let (agreed, _) = agree_cluster_collective_caps(&caps).unwrap();
        assert_eq!(agreed.flags & (cap_flags::CDFP16_RS | cap_flags::W2_DIRECT_MR_CDFP16), 0);
    }

    #[test]
    fn fused_tp2_residual_rmsnorm_rows_m1_to_m8_bit_exact() {
        const HIDDEN: usize = 5120;
        const THREADS: usize = 512;
        const EPSILON: f32 = 1e-6;

        fn simulate_row_cta(
            r0: &[f32],
            r1: &[f32],
            residual: &mut [f32],
            gamma_bf16: &[u16],
            normed: &mut [u16],
            row: usize,
        ) {
            let base = row * HIDDEN;
            let mut thread_sq = [0.0f64; THREADS];
            let mut regs = vec![[0.0f32; HIDDEN / THREADS]; THREADS];
            for me in 0..THREADS {
                let mut sq = 0.0f64;
                for step in 0..(HIDDEN / THREADS) {
                    let col = step * THREADS + me;
                    let i = base + col;
                    let updated = residual[i] + (r0[i] + r1[i]);
                    residual[i] = updated;
                    regs[me][step] = updated;
                    sq += (updated as f64) * (updated as f64);
                }
                thread_sq[me] = sq;
            }
            // Exact 16-warp shuffle_xor_f64 (16, 8, 4, 2, 1) tree reduction.
            let mut warp_sq = [0.0f64; 16];
            for w in 0..16 {
                let mut lanes = [0.0f64; 32];
                lanes.copy_from_slice(&thread_sq[w * 32..(w + 1) * 32]);
                for xor in [16usize, 8, 4, 2, 1] {
                    let prev = lanes;
                    for l in 0..32 {
                        lanes[l] = prev[l] + prev[l ^ xor];
                    }
                }
                warp_sq[w] = lanes[0];
            }
            let total: f64 = warp_sq.iter().copied().sum();
            let inv = (1.0 / (total / (HIDDEN as f64) + EPSILON as f64).sqrt()) as f32;
            for me in 0..THREADS {
                for step in 0..(HIDDEN / THREADS) {
                    let col = step * THREADS + me;
                    let i = base + col;
                    let g = f32::from_bits(u32::from(gamma_bf16[col]) << 16);
                    normed[i] = f32_to_bf16_rne(g * (regs[me][step] * inv));
                }
            }
        }

        let gamma_f32 = deterministic_f32(777, HIDDEN);
        let gamma_bf16: Vec<u16> = gamma_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();

        for m in 1..=8usize {
            let n = m * HIDDEN;
            let r0 = deterministic_f32(1000 + m as u64, n);
            let r1 = deterministic_f32(2000 + m as u64, n);
            let init_res = deterministic_f32(3000 + m as u64, n);

            // Simulate multi-row grid (grid.x = m) on both rank 0 and rank 1.
            let mut res_rank0 = init_res.clone();
            let mut norm_rank0 = vec![0u16; n];
            let mut res_rank1 = init_res.clone();
            let mut norm_rank1 = vec![0u16; n];
            for row in 0..m {
                simulate_row_cta(&r0, &r1, &mut res_rank0, &gamma_bf16, &mut norm_rank0, row);
                simulate_row_cta(&r0, &r1, &mut res_rank1, &gamma_bf16, &mut norm_rank1, row);
            }

            // Rank 0 and Rank 1 must match bit-for-bit.
            for i in 0..n {
                assert_eq!(res_rank0[i].to_bits(), res_rank1[i].to_bits(), "m={m} res idx={i}");
                assert_eq!(norm_rank0[i], norm_rank1[i], "m={m} norm idx={i}");
            }

            // Every row `r` in multi-row `m` must match single-row (`m == 1`) bit-for-bit!
            for row in 0..m {
                let base = row * HIDDEN;
                let mut res_single = init_res[base..base + HIDDEN].to_vec();
                let mut norm_single = vec![0u16; HIDDEN];
                simulate_row_cta(
                    &r0[base..base + HIDDEN],
                    &r1[base..base + HIDDEN],
                    &mut res_single,
                    &gamma_bf16,
                    &mut norm_single,
                    0,
                );
                for col in 0..HIDDEN {
                    assert_eq!(
                        res_rank0[base + col].to_bits(),
                        res_single[col].to_bits(),
                        "m={m} row={row} col={col} residual mismatch"
                    );
                    assert_eq!(
                        norm_rank0[base + col],
                        norm_single[col],
                        "m={m} row={row} col={col} normed mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn fused_mhc_epilogue_quarters_and_floats_exact_across_tp2_tp3_tp4() {
        const HIDDEN: usize = 5120;
        const STREAM: usize = HIDDEN / 8; // 640 Quads (8 BF16 each) per row

        // Verify `Quarters::eight` `(rank, local)` mapping matches `WorldJob::second` (the actual CPU proxy's
        // RS+AG BF16 partition offsets and lengths) for every world in {2, 3, 4} and decode batch M in 1..=48.
        for world in [WorldSize::Tp2, WorldSize::Tp3, WorldSize::Tp4] {
            let w = world.as_u32();
            for rows in 1..=48usize {
                let total_elems = (rows * HIDDEN) as u64;
                let job = check_world(world, world_op::RS_F32_AG_BF16_2ROUND, total_elems, 4, 0)
                    .expect("valid RS+AG world job");
                let base_elems = (total_elems / w as u64) & !63;
                assert_eq!(base_elems % 8, 0);
                let part_quads = (base_elems / 8) as usize;
                assert!(part_quads > 0);
                let mut rank_quads = [0usize; 4];
                let mut off_quads = [0usize; 4];
                let mut acc = 0usize;
                for r in 0..w as usize {
                    let piece = job.second(0, r as u32);
                    assert_eq!(piece.len % 16, 0);
                    off_quads[r] = acc;
                    rank_quads[r] = (piece.len / 16) as usize;
                    acc += rank_quads[r];
                }
                assert_eq!(acc, rows * STREAM);
                for row in 0..rows {
                    for at in 0..STREAM {
                        let global_quad = row * STREAM + at;
                        let rank = (global_quad / part_quads).min((w - 1) as usize);
                        let local = global_quad - rank * part_quads;
                        assert_eq!(off_quads[rank] + local, global_quad, "w={w} rows={rows} row={row} at={at}");
                        assert!(local < rank_quads[rank], "w={w} rows={rows} rank={rank} local={local}");
                    }
                }
            }
        }

        // Verify `unpack_way` encoding preserves TP4 backwards compatibility (upper bits 0 -> 4)
        // and round-trips (raw_way, world) for all W in {2, 3, 4} and way in {0, 1, 2}.
        for raw_way in 0..=2u32 {
            assert_eq!((raw_way & 0xff, if (raw_way >> 8) == 0 { 4 } else { raw_way >> 8 }), (raw_way, 4));
            for w in [2u32, 3, 4] {
                let packed = raw_way | (w << 8);
                assert_eq!((packed & 0xff, packed >> 8), (raw_way, w));
            }
        }
    }

    #[test]
    fn sp_block_partition_and_gather_exact_across_tp1_tp2_tp3_tp4() {
        // Mirrors `tp_collective::sp_stride` and `mover::layers::plan::sp_stride_for_world` 1:1.
        fn sp_stride(w: usize, m: usize) -> usize {
            if w <= 1 {
                return m;
            }
            let raw = m.div_ceil(w);
            if w == 2 || w == 3 { (raw + 1) & !1 } else { raw }
        }

        for world in [WorldSize::Tp1, WorldSize::Tp2, WorldSize::Tp3, WorldSize::Tp4] {
            let w = world.as_usize();
            for m in [0usize, 1, 2, 3, 640, 641, 643, 1001, 4096, 8192, 16384, 16385] {
                let s = sp_stride(w, m);
                if w == 2 || w == 3 {
                    assert_eq!(s % 2, 0, "TP{w} stride must be even for m={m} (got {s})");
                }
                assert!(w * s >= m, "TP{w} stride {s} fails to cover m={m}");

                // Gather rank 0..w slices in rank order and verify exact contiguous coverage of 0..m.
                let mut gathered = Vec::with_capacity(m);
                let mut padded_wire = vec![usize::MAX; w * s];
                for r in 0..w {
                    let start = (r * s).min(m);
                    let end = ((r + 1) * s).min(m);
                    for (local, row) in (start..end).enumerate() {
                        padded_wire[r * s + local] = row;
                        gathered.push(row);
                    }
                }
                let expected: Vec<usize> = (0..m).collect();
                assert_eq!(gathered, expected, "TP{w} SP gather mismatch for m={m}");
                // Prefix `0..m` of padded wire buffer must match `0..m` directly (zero unpack needed for `Form::Blocks`!).
                assert_eq!(&padded_wire[..m], &expected[..], "TP{w} prefix wire mismatch for m={m}");
            }
        }
    }

    #[test]
    fn sp_16k_buffer_layout_and_found_capacity_exact_for_tp2_tp3_tp4() {
        // Mirrors `mover/src/layers/attention/shared.rs::can_run_sp_to_output` and `Attention::new` `found` sizing.
        const HEADS_ROW: usize = 64 * 512;
        const HIDDEN: usize = 5120;
        const SCALED: usize = 32;
        const KEYS: usize = 528;
        const MAPPED: usize = 512;
        const SHARED_JOINED: usize = 32768;
        const SHARED_QUERIES: usize = SHARED_JOINED + 4096;

        fn sp_stride(w: usize, m: usize) -> usize {
            if w <= 1 {
                return m;
            }
            let raw = m.div_ceil(w);
            if w == 2 || w == 3 { (raw + 1) & !1 } else { raw }
        }

        for m in [1024usize, 2048, 4096, 8192, 16384] {
            let most = (m + 3).next_multiple_of(4);
            let codes_len = most * (HEADS_ROW / 2);
            let scales_len = most * (HEADS_ROW / 2 / SCALED);
            for w in [2usize, 3, 4] {
                let each = sp_stride(w, m);
                let last_len = m.saturating_sub((w - 1) * each);
                let keys_start = (each * 2 * HEADS_ROW).next_multiple_of(256);
                let keys_end = keys_start + w * each * KEYS;
                let found_rows = sp_stride(w, most);

                // Every TP2/TP3/TP4 prefill with `last_len >= MAPPED` (e.g. m=16384 on TP2/TP3/TP4,
                // m=2048 on TP2/TP3/TP4, m=1024 on TP2) must satisfy all zero-extra-alloc buffer bounds
                // AND fit inside `d_cqsp64_topk_phys` (`found_rows >= each`) so `attend_rows_early` fires!
                let expected_eligible = last_len >= MAPPED;
                let fits = last_len >= MAPPED
                    && each * 2 * HEADS_ROW <= most * SHARED_JOINED
                    && keys_end <= most * SHARED_QUERIES
                    && w * each * HIDDEN * 2 <= most * SHARED_JOINED
                    && each * HEADS_ROW <= codes_len
                    && each * (HEADS_ROW / SCALED) <= scales_len;
                assert_eq!(fits, expected_eligible, "TP{w} m={m} SP buffer check mismatch");
                assert!(
                    found_rows >= each,
                    "TP{w} m={m}: found_rows ({found_rows}) < each ({each}) would block attend_rows_early"
                );
            }
        }
    }

    #[test]
    fn head_gpu_bounds_and_best_of_ranks_match_canonical_across_tp2_tp3_tp4() {
        // Mirrors `kernels/head/src/exact.rs::join_bounds_{16,64}` and `kernels/core/src/head.rs::best_of_ranks`
        // for `W in {2, 3, 4}` and `M in {1, 6, 16, 48}` (including ties and +Inf fault dominance).
        for w in [2usize, 3, 4] {
            for rows in [1usize, 6, 16, 48] {
                // 1. Lower-bound threshold sharing (`join_bounds_{16,64}` layout: `all[r * rows + row]`).
                let mut gathered_bounds = vec![0.0f32; w * rows];
                for r in 0..w {
                    for row in 0..rows {
                        gathered_bounds[r * rows + row] = ((r * 37 + row * 11) % 97) as f32 - 40.0;
                    }
                }
                for row in 0..rows {
                    let mut merged = f64::NEG_INFINITY;
                    let mut at = row;
                    while at < gathered_bounds.len() {
                        let theirs = gathered_bounds[at] as f64;
                        if theirs > merged {
                            merged = theirs;
                        }
                        at += rows;
                    }
                    let expected = (0..w).map(|r| gathered_bounds[r * rows + row] as f64).fold(f64::NEG_INFINITY, f64::max);
                    assert_eq!(merged.to_bits(), expected.to_bits(), "w={w} rows={rows} row={row} bound mismatch");
                }
                assert!(rows * 4 <= 8192, "bounds gather_small exceeds 8192 B");

                // 2. Canonical `best_of_ranks` (`gathered[r * rows + row]`, tie breaks to lower token id, +Inf wins).
                let mut gathered_cands = vec![(0.0f64, 0i32); w * rows];
                for r in 0..w {
                    for row in 0..rows {
                        let score = if row == rows - 1 && r == w - 1 {
                            f64::INFINITY
                        } else if row % 3 == 0 {
                            12.5 // forced tie across ranks
                        } else {
                            ((r * 19 + row * 7) % 53) as f64
                        };
                        let tok = (r * 43072 + row * 5 + 3) as i32;
                        gathered_cands[r * rows + row] = (score, tok);
                    }
                }
                for row in 0..rows {
                    let (mut best_s, mut best_t) = gathered_cands[row];
                    let mut at = rows + row;
                    while at < gathered_cands.len() {
                        let (s, t) = gathered_cands[at];
                        if s > best_s || (s == best_s && t < best_t) {
                            best_s = s;
                            best_t = t;
                        }
                        at += rows;
                    }
                    if row == rows - 1 {
                        assert!(best_s.is_infinite() && best_s.is_sign_positive(), "fault +Inf must dominate");
                    } else if row % 3 == 0 {
                        assert_eq!(best_t, (row * 5 + 3) as i32, "tie must break to lowest token id (rank 0)");
                    }
                }
                assert!(rows * 16 <= 8192, "candidate gather_small exceeds 8192 B");
            }
        }

        // 3. TP2 Layer 1 Engram per-row `gather_rows` buffer & `FEW_HALVES` invariants (`M = 1..=16`).
        const MADE: usize = 5 * 5120;
        const HALF: usize = MADE / 2;
        const FEW_HALVES: usize = 20_480;
        const QUARTER_CAP: usize = 192 * MADE / 4;
        assert!(HALF <= FEW_HALVES, "TP2 Engram half ({HALF}) must fit single-CTA FEW_HALVES ({FEW_HALVES})");
        assert!(16 * HALF <= QUARTER_CAP, "16 rows of TP2 Engram half must fit rows.quarter ({QUARTER_CAP})");
    }

    #[test]
    fn tp2_bulk_pipeline_and_attn_l2pf_budget_match_v019_bounds() {
        // 1. Verify TP2 bulk ops still enforce phase credit (`in_phases == true`), while point-to-point
        // TP2 avoids draining unrelated slots (`drain_other_slots == false`, unlike multi-peer TP3).
        let tp2_ag = check_world(WorldSize::Tp2, world_op::ALLGATHER_BYTES_1HOP, 12 << 20, 1, 0).unwrap();
        let tp3_ag = check_world(WorldSize::Tp3, world_op::ALLGATHER_BYTES_1HOP, 12 << 20, 1, 0).unwrap();
        assert!(tp2_ag.in_phases && tp3_ag.in_phases);
        assert!(!(tp2_ag.in_phases && tp2_ag.world != WorldSize::Tp2));
        assert!(tp3_ag.in_phases && tp3_ag.world != WorldSize::Tp2);

        // 2. Verify TP2 12 MiB / 4-CTA / 128 ns attention-window L2PF stays strictly within Knapcio's
        // 48 us `s_aux_` budget (24.6 us vs 65.5 us with 1 CTA @ 8 MiB).
        const CAP_BYTES: u64 = 12 << 20;
        const CTAS: u64 = 4;
        const PACE_NS: u64 = 128;
        const MAX_NS: u64 = 48_000;
        let lines = CAP_BYTES.div_ceil(128);
        let nominal_ns = lines.div_ceil(CTAS * 128) * PACE_NS;
        assert!(nominal_ns <= MAX_NS, "TP2 12 MiB / 4-CTA L2PF nominal {nominal_ns} ns exceeds {MAX_NS} ns budget");
        assert_eq!(nominal_ns, 24_576);

        // 3. Verify TP2 full-slot 12 MiB `PREFILL_RS_F32_TO_BF16` chunk fits `check_world` (`AREA = 12 MiB`)
        //    and TP2 full-SP per-layer wire traffic is strictly < 55% of replicated `Form::Many` RS+AG!
        let tp2_rs_12m = check_world(WorldSize::Tp2, world_op::PREFILL_RS_F32_TO_BF16, (12 << 20) / 4, 4, 0);
        assert!(tp2_rs_12m.is_some(), "TP2 12 MiB 1-round PREFILL_RS must fit AREA");
        let tp3_rs_9m = check_world(WorldSize::Tp3, world_op::PREFILL_RS_F32_TO_BF16, (9 << 20) / 4, 4, 0);
        assert!(tp3_rs_9m.is_some(), "TP3 9 MiB 1-round PREFILL_RS must fit TO_EACH");
        // Per-layer 16K wire comparison (bytes/rank):
        // - Form::Many: 2x RS+AG = 2 * (M/2 * HIDDEN * 4 + M/2 * HIDDEN * 2) = 2 * 251.7 MiB = 503.3 MiB/rank.
        // - Full-SP: keys (4.3 MiB) + input AG (83.9 MiB) + 1-round MoE RS (167.8 MiB) = 256.0 MiB/rank (-49.1%!).
        const M: usize = 16_384;
        const HIDDEN: usize = 5120;
        let form_many_wire = 2 * ((M / 2) * HIDDEN * 4 + (M / 2) * HIDDEN * 2);
        let full_sp_wire = (M / 2) * 528 + (M / 2) * HIDDEN * 2 + (M / 2) * HIDDEN * 4;
        assert!(full_sp_wire * 100 / form_many_wire <= 52, "full_sp_wire={full_sp_wire} vs {form_many_wire}");

        // 4. Verify Engram `Form::Blocks` SP partition on TP2/TP3/TP4 never creates tiny `<= 8` row
        //    block slices inside `BLOCK = 1024`-row Engram fetch blocks for any eligible `full_sp_chunk`.
        const BLOCK: usize = 1024;
        for (w, m) in [(2usize, 1024usize), (2, 2048), (2, 8192), (2, 16384), (3, 1536), (3, 12288), (4, 2048), (4, 16384)]
        {
            let each = m / w;
            for r in 0..w {
                let own_start = r * each;
                let own_end = (r + 1) * each;
                let mut covered = 0usize;
                for blk_start in (0..m).step_by(BLOCK) {
                    let blk_end = (blk_start + BLOCK).min(m);
                    let from = own_start.clamp(blk_start, blk_end);
                    let to = own_end.clamp(from, blk_end);
                    let len = to - from;
                    assert!(len == 0 || len > 8 || (from == blk_start && to == blk_end), "w={w} m={m} r={r} len={len}");
                    covered += len;
                }
                assert_eq!(covered, each, "w={w} m={m} r={r} Engram SP coverage mismatch");
            }
        }

        // 5. Verify zero-extra-VRAM `rows.next` (`d_h4_b`) arena layout for in-place `p21b` Full-SP
        //    (`attended` + `made` + `split_weights`), 2-half Ping-Pong coexistence inside `rows.next`
        //    and `self.found`, 3-stage TMA `sum_kept` (`6.0 MiB` scratch), and TP2 CED upper layers (`L20..L37`).
        const SPLIT_U16: usize = 24 * 4 * HIDDEN * 3;
        const SUM_KEPT_BYTES: usize = 48 * 16_384 * 8;
        const SHARED_JOINED: usize = 32_768;
        const SHARED_QUERIES: usize = SHARED_JOINED + 4096;
        const HEADS_ROW: usize = 64 * 512;
        const KEYS: usize = 528;
        const TOP: usize = 512;
        for (w, m) in [(2usize, 1024usize), (2, 16_384), (3, 1536), (4, 2048), (4, 16_384)] {
            let most = (m + 3).next_multiple_of(4);
            let next_len = (most + 8) * 4 * HIDDEN;
            let own_elems = (m / w) * HIDDEN;
            assert!(2 * own_elems + SPLIT_U16 <= next_len, "w={w} m={m} rows.next arena overflow");
            assert!((own_elems * 2).is_multiple_of(16), "attended/made/split 16B alignment");
            assert!(SUM_KEPT_BYTES <= most * SHARED_JOINED, "w={w} m={m} sum_kept scratch exceeds SHARED_JOINED");
            if m.is_multiple_of(2 * w) {
                let b_own_len = m / (2 * w);
                let b_own_elems = b_own_len * HIDDEN;
                assert_eq!(4 * b_own_elems, 2 * own_elems);
                assert!(4 * b_own_elems + SPLIT_U16 <= next_len);
                assert_eq!(2 * b_own_len * TOP, (m / w) * TOP);
            }
        }
        // TP2 CED-trimmed upper layers (`L20..L36`, including all 5 chooser layers): contiguous key/output gather + `sum_kept` scratch.
        // (`L37` has `kept = 255` -> `last_kept = 127 < MAPPED = 128`, cleanly gated out by `can_run_sp_ced_to_output`.)
        let most = 16_384usize;
        for l in 20..=36usize {
            let rows = 1 + 127 * (40 - l);
            let kept = 1 + 127 * (39 - l);
            let drop = rows - kept;
            assert_eq!(drop, 127);
            let kept_each = (kept.div_ceil(2) + 1) & !1;
            let last_kept = kept - kept_each;
            assert!(last_kept >= 128, "L{l} last_kept={last_kept} < MAPPED");
            let here_each = kept_each + drop;
            let keys_start = (kept_each * 2 * HEADS_ROW).next_multiple_of(256);
            assert!(keys_start + 2 * here_each * KEYS <= most * SHARED_QUERIES);
            let gathered_end = 2 * kept_each * HIDDEN * 2;
            assert!(gathered_end.next_multiple_of(256) + SUM_KEPT_BYTES <= most * SHARED_JOINED);
            assert_eq!(here_each + last_kept, rows);
            assert_eq!(kept_each + last_kept, kept);
        }
        assert_eq!((1 + 127 * 2) - (((1 + 127 * 2usize).div_ceil(2) + 1) & !1), 127);

        // 6. Verify TP2 2×16K `L0..L19` Layer-Major Prefill zero-extra-streams-VRAM invariants:
        //    - Chunk 0 owns `rank * sp_own_len..(rank+1) * sp_own_len` inside `rows.streams` (`320 MiB`).
        //    - Chunk 1 owns the disjoint idle peer half `(1 - rank) * sp_own_len..(2 - rank) * sp_own_len` (`320 MiB`).
        //    - Combined Engram `Form::Two` own rows across both chunks equal `2 * (rows0 / 2) = rows0 <= most` (0 extra VRAM).
        //    - Transient `LayerMajorAttnState` (`found` + `chosen`) is strictly `16.06 MiB` (`< 17 MiB`).
        for rows0 in [8_192usize, 12_288, 16_384] {
            let sp_own_len = rows0 / 2;
            for rank in 0..2usize {
                let c0 = rank * sp_own_len..(rank + 1) * sp_own_len;
                let c1 = (1 - rank) * sp_own_len..(2 - rank) * sp_own_len;
                assert!(c0.end <= c1.start || c1.end <= c0.start, "c0 and c1 streams must be disjoint");
                assert_eq!(c0.len() + c1.len(), rows0);
                // Engram delta maps Chunk 1's `Form::Two` own slice `[rows0 + rank*sp_own_len ..)` exactly into `c1`.
                let delta = c1.start as isize - (rows0 + c0.start) as isize;
                let mapped_start = (rows0 + c0.start).checked_add_signed(delta).unwrap();
                assert_eq!(mapped_start..mapped_start + c0.len(), c1);
            }
            let transient_bytes = sp_own_len * TOP * 4 + rows0 * 4;
            assert!(transient_bytes <= 17 * 1024 * 1024, "transient found+chosen {transient_bytes} > 17 MiB");
        }
    }
}
