//! Unified TP1-TP4 async Engram prefetch & cache budget state machine (`engram::Early` parity).
//!
//! Replaces synchronous `raw.read` blocking in TP2 with overlapped async background prefetch of
//! Engram layers 1 & 14 (`DS41_ENGRAM_QUEUE_LOOKAHEAD=1`, `DS41_TP1_ENGRAM_IDLE=4`), while
//! respecting per-topology cache limits (`384 MiB` on TP1/TP2, `2048 MiB` on TP3, `8192 MiB` on TP4)
//! and the hard free-memory safety floor (`max(3072, min_free_mib + 512)`).

use crate::{ABS_MIN_FREE_RAM_MIB, ENGRAM_LAYERS, SAFETY_MARGIN_MIB, WorldSize, err};
use mover_common::error::{Error, Result};

/// Maximum decode rows eligible for early L14 Engram side-stream compute (`ew::kMaxRows = 16`).
pub const EARLY_MAX_ROWS: usize = 16;
/// Default idle-gap Engram readers on TP1 (`DS41_TP1_ENGRAM_IDLE=4`).
pub const TP1_ENGRAM_IDLE_READERS: u32 = 4;

/// Computes the safe Engram RAM cache ceiling in MiB for `world`, clamping down whenever
/// free RAM would dip below `max(3072, min_free_mib + 512)`.
pub fn engram_cache_budget_mib(
    world: WorldSize,
    requested_cap_mib: Option<u64>,
    observed_mem_avail_mib: u64,
    min_free_mib: u64,
) -> Result<u64> {
    let safety_floor = min_free_mib.saturating_add(SAFETY_MARGIN_MIB).max(ABS_MIN_FREE_RAM_MIB);
    if observed_mem_avail_mib < safety_floor {
        return Err(Error(format!(
            "observed MemAvailable {observed_mem_avail_mib} MiB below Engram safety floor {safety_floor} MiB"
        )));
    }
    let default_cap = world.default_engram_cache_mib();
    let target = requested_cap_mib.unwrap_or(default_cap).min(default_cap);
    let headroom = observed_mem_avail_mib - safety_floor;
    Ok(target.min(headroom))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramFetchState {
    Idle,
    PrefetchingL1,
    L1ReadyPrefetchingL14,
    L14Ready,
    Faulted,
}

/// Unified TP1-TP4 async Engram overlap state machine.
///
/// Guarantees:
/// - `begin_decode(rows)` kicks off async L1 prefetch before layer 0 completes (zero synchronous stall).
/// - When `rows <= EARLY_MAX_ROWS`, L14 fetch + projection overlap with layers `1..14` on `s_early`.
/// - On TP1 (`world == One`), L14 gather is a zero-copy local identity (no cross-rank host gather).
/// - On TP2/TP3/TP4, each rank computes `MADE / world` columns and exchanges only its own shard.
/// - Any read error latches `EngramFetchState::Faulted` fail-closed.
#[derive(Clone, Debug)]
pub struct AsyncEngramPlan {
    world: WorldSize,
    rank: usize,
    queue_lookahead: bool,
    tp1_idle_readers: u32,
    state: EngramFetchState,
    active_rows: usize,
    active_gen: u64,
    l1_ready_gen: u64,
    l14_ready_gen: u64,
}

impl AsyncEngramPlan {
    pub fn new(world: WorldSize, rank: usize, queue_lookahead: bool) -> Result<Self> {
        if rank >= world.as_usize() {
            return Err(Error(format!("rank {rank} >= world_size {}", world.as_usize())));
        }
        Ok(Self {
            world,
            rank,
            queue_lookahead,
            tp1_idle_readers: if world == WorldSize::One { TP1_ENGRAM_IDLE_READERS } else { 0 },
            state: EngramFetchState::Idle,
            active_rows: 0,
            active_gen: 0,
            l1_ready_gen: 0,
            l14_ready_gen: 0,
        })
    }

    pub const fn world(&self) -> WorldSize { self.world }
    pub const fn rank(&self) -> usize { self.rank }
    pub const fn queue_lookahead(&self) -> bool { self.queue_lookahead }
    pub const fn tp1_idle_readers(&self) -> u32 { self.tp1_idle_readers }
    pub const fn state(&self) -> EngramFetchState { self.state }
    pub const fn active_gen(&self) -> u64 { self.active_gen }

    /// Column slice `[start..end)` of Engram's `MADE = 5 * 5120 = 25_600` outputs owned by this rank.
    pub fn owned_output_columns(&self) -> Result<std::ops::Range<usize>> {
        const MADE: usize = 5 * crate::HIDDEN; // 25_600 (divisible by 1, 2, 4; align=32 for TP3)
        crate::split_blocks(MADE, crate::SCALE_BLOCK, self.rank, self.world)
    }

    /// True iff layer 14 will be precomputed early on `s_early` (`way(14) == 1`).
    pub const fn uses_early_l14(&self, layer: usize) -> bool {
        layer == ENGRAM_LAYERS[1] && self.active_rows > 0 && self.active_rows <= EARLY_MAX_ROWS
    }

    /// True iff this topology needs a cross-rank gather for Engram KV projection (`false` on TP1).
    pub const fn needs_cross_rank_gather(&self) -> bool {
        self.world.as_usize() > 1
    }

    /// Starts async L1 Engram prefetch ahead of decode layer 1.
    pub fn begin_decode(&mut self, rows: usize) -> Result<u64> {
        if self.state == EngramFetchState::Faulted {
            return Err(err("AsyncEngramPlan is faulted"));
        }
        if rows == 0 {
            return Err(err("AsyncEngramPlan::begin_decode requires rows > 0"));
        }
        self.active_gen = self.active_gen.checked_add(1).ok_or_else(|| err("engram gen overflow"))?;
        self.active_rows = rows;
        self.state = EngramFetchState::PrefetchingL1;
        Ok(self.active_gen)
    }

    /// Marks L1 rows landed and immediately overlaps L14 async prefetch for layers 1..14.
    pub fn complete_l1_and_start_l14(&mut self, generation: u64) -> Result<()> {
        if self.state != EngramFetchState::PrefetchingL1 || generation != self.active_gen {
            return Err(err("unexpected complete_l1_and_start_l14 transition"));
        }
        self.l1_ready_gen = generation;
        self.state = EngramFetchState::L1ReadyPrefetchingL14;
        Ok(())
    }

    /// Marks L14 rows landed (ready for layer 14 graph join without synchronous disk wait).
    pub fn complete_l14(&mut self, generation: u64) -> Result<()> {
        if self.state != EngramFetchState::L1ReadyPrefetchingL14 || generation != self.active_gen {
            return Err(err("unexpected complete_l14 transition"));
        }
        self.l14_ready_gen = generation;
        self.state = EngramFetchState::L14Ready;
        Ok(())
    }

    /// Checks whether `layer` can consume Engram rows inside a CUDA graph without host blocking.
    pub const fn is_ready_for_layer(&self, layer: usize) -> bool {
        if matches!(self.state, EngramFetchState::Faulted) || self.active_gen == 0 {
            return false;
        }
        if layer == ENGRAM_LAYERS[0] {
            self.l1_ready_gen == self.active_gen
        } else if layer == ENGRAM_LAYERS[1] {
            self.l14_ready_gen == self.active_gen
        } else {
            true
        }
    }

    /// Latches fault fail-closed on any Engram I/O or checksum failure.
    pub fn latch_fault(&mut self) {
        self.state = EngramFetchState::Faulted;
    }
}
