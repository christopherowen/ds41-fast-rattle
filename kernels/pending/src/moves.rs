//! For `mover/src/passes/moves.rs` and `mover/src/pass.rs`. They are in the crates `prefill` and `attention`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};

#[cuda_module]
pub mod cyclic {
    use super::*;

    /// `rt_cyclic4_pack_block_to_c4_h4_kernel` (ds41_prefill_cyclic4_ced.cuh:272): a rank has consecutive rows, from
    /// row `offset`, and packs those that each rank gets of them. Rank `r` gets `counts[r]` rows, and the first is its
    /// row `firsts[r]`. A block is one of the `capacity` rows of each rank, and does nothing past the count.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        capacity > 0, packed.len() == 10244 * capacity, streams.len() == 2560 * mix.len(),
    ))]
    pub fn deal_streams(
        streams: &[u128], mix: &[u128], packed: DisjointSlice<u128>, firsts: [u32; 4], counts: [u32; 4], offset: u32,
        capacity: u32,
    ) {
        let _ = (launch, streams, mix, packed, firsts, counts, offset, capacity);
        panic!();
    }

    /// `rt_cyclic4_unpack_block_to_c4_h4_kernel` (ds41_prefill_cyclic4_ced.cuh:302): places the rows that the ranks
    /// sent. This rank's rows start with its row `first`, and rank `r` sent the `counts[r]` from its row `firsts[r]`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 10244 * capacity, streams.len() == 2560 * mix.len(),
    ))]
    pub fn gather_streams(
        packed: &[u128], streams: DisjointSlice<u128>, mix: DisjointSlice<u128>, firsts: [u32; 4], counts: [u32; 4], first: u32,
        capacity: u32,
    ) {
        let _ = (launch, packed, streams, mix, firsts, counts, first, capacity);
        panic!();
    }

    /// `rt_cyclic4_pack_h4_pm_kernel` (ds41_prefill_cyclic4_ced.cuh:366): puts each row's mixes after its streams.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * mix.len(), packed.len() == 2561 * mix.len(),
    ))]
    pub fn pack_streams_and_mixes(streams: &[u128], mix: &[u128], packed: DisjointSlice<u128>) {
        let _ = (launch, streams, mix, packed);
        panic!();
    }

    /// `rt_cyclic4_unpack_h4_pm_kernel` (ds41_prefill_cyclic4_ced.cuh:386): all rows out of the ranks' `stride` packed
    /// rows each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 10244 * stride, streams.len() == 2560 * mix.len(),
    ))]
    pub fn unpack_streams_and_mixes(
        packed: &[u128], streams: DisjointSlice<u128>, mix: DisjointSlice<u128>, offset: u32, stride: u32,
    ) {
        let _ = (launch, packed, streams, mix, offset, stride);
        panic!();
    }
}

#[cuda_module]
pub mod move_rows {
    use super::*;

    /// `rt_rebase_batch_win_prev_kernel` (09_engram_csa2_kv.cuh:189): moves indexes back by the rows that were cut off
    /// before them, and makes those of such rows -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn move_rows(rows: DisjointSlice<i32>, by: i32) {
        let _ = (launch, rows, by);
        panic!();
    }
}
