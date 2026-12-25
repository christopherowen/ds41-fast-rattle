//! Unified TP1..TP4 topology configuration for `Cluster`.

use crate::check;
use crate::error::Result;
use mover_ring::rounds::{op_for_sum_world, world_op};
use mover_ring::topology::{CollectiveCapabilities, TransportMode, WorldSize};

/// Runtime topology descriptor bound to a `Cluster`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldTopology {
    pub world: WorldSize,
    pub mode: TransportMode,
    pub rank: u32,
}

impl WorldTopology {
    pub fn new(mode: TransportMode, rank: u32) -> Result<Self> {
        let world = mode.world();
        check!(world.valid_rank(rank), "rank {rank} out of bounds for {world:?}");
        Ok(Self { world, mode, rank })
    }

    pub const fn capabilities(self) -> CollectiveCapabilities {
        self.mode.capabilities()
    }

    pub const fn select_sum_op(self, all_elems: usize, count_elems: usize, rounded: bool, is_attn: bool) -> u32 {
        op_for_sum_world(self.world, all_elems as u64, count_elems as u64, rounded, is_attn)
    }

    pub const fn uses_rsag(self, all_elems: usize, count_elems: usize, rounded: bool, is_attn: bool) -> bool {
        self.select_sum_op(all_elems, count_elems, rounded, is_attn) == world_op::RS_F32_AG_BF16_2ROUND
    }
}
