//! Rows that the four ranks deal among themselves in turn: row `m` belongs to rank `m % 4`, and is its row `m / 4`. A
//! chunk starts at row `offset`, so a rank's first row in it is its `first(offset, rank)`-th.
//!
//! The C++ deals the 16-byte words of all rows to at most 96 blocks in turn, with a stride that only the launch knows.
//! Here a block has 256 words in a row, or a whole row of the model, so that Lean can tell the blocks apart. An index
//! into what another rank sent is checked, not proved.
//!
//! Four kernels are launched with at most 96 blocks here too, whatever the number of rows: `unpack_rows`,
//! `unpack_word_rows`, `pack_best` and `unpack_best`. They go round as the C++ does, until all is done. Lean doesn't
//! follow these. Without the round, the rows past the 96th block would keep what was there before.
//!
//! The paths are those of ds41-fast's include and src/runtime, at the commit in upstreams.json.

use crate::unknown;
use ds41_common::{NOTHING, Quad, are_experts, put};
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread, verify};

/// 16-byte words of a row of the four streams, and of one with its four mixes.
const STREAMS: usize = 2560;
const STREAMS_MIX: usize = 2561;
/// Those of a row of f32, and of one of bf16.
const WIDE: usize = 1280;
/// Those of a row's 512 best positions and their count.
const BEST: usize = 129;
/// Those of a query of the indexer and its weights.
const QUERY: usize = 136;
const QUERY_WEIGHTS: usize = 144;
/// Those of a row between the two halves of the attention's output: e4m3 values, and then scales.
const MIDDLE: usize = 132;
/// Those of a row of the MoE's input: e4m3 values, scales, and then 6 experts and 6 weights.
const ROUTED: usize = 333;
/// 16 scales of one.
const ONES: Quad = Quad(0x7F7F_7F7F, 0x7F7F_7F7F, 0x7F7F_7F7F, 0x7F7F_7F7F);
/// Candidate blocks of a row.
const CANDIDATES: usize = 2048;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// The first row of a rank that is not before row `offset`.
    #[inline(always)]
    pub fn first(offset: u32, rank: u32) -> u32 {
        (offset + 3 - rank) / 4
    }

    /// Which row of the chunk is the rank's `slot`-th.
    #[inline(always)]
    pub fn dealt(offset: u32, rank: u32, slot: u32) -> usize {
        unknown(((first(offset, rank) + slot) * 4 + rank).wrapping_sub(offset)) as usize
    }

    /// Where row `row` of the chunk is among the ranks' `stride` rows each.
    #[inline(always)]
    pub fn owner(offset: u32, row: u32, stride: u32) -> usize {
        let row = offset + row;
        let rank = row % 4;
        unknown(rank * stride + (row / 4).wrapping_sub(first(offset, rank))) as usize
    }

    /// `rt_cyclic4_extract_meta_kernel` (ds41_prefill_cyclic4_ced.cuh:225): the slots and positions of a rank's rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rank < 4, slots.len() == positions.len(), my_slots.len() == my_positions.len(), my_slots.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(my_slots, my_positions), disjoint_writes(my_slots, my_positions))]
    pub fn share_meta(
        slots: &[u32], positions: &[u32], my_slots: &mut [u32], my_positions: &mut [u32], offset: u32, rank: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < my_slots.len() {
            let row = dealt(offset, rank, at as u32);
            my_slots[at] = slots[row];
            my_positions[at] = positions[row];
        }
    }

    /// `rt_cyclic4_gather_cand_kernel` (ds41_prefill_cyclic4_ced.cuh:245): the candidate blocks of a rank's rows, and
    /// how many each has. The grid is 8 x rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        rank < 4, blocks.len() == 2048 * counts.len(), my_blocks.len() == 2048 * my_counts.len(), 8 <= grid.x,
        my_counts.len() <= grid.y,
    ))]
    #[verify(no_oob_idx(my_blocks, my_counts), disjoint_writes(my_blocks, my_counts))]
    pub fn share_candidates(
        blocks: &[u32], counts: &[u32], my_blocks: &mut [u32], my_counts: &mut [u32], offset: u32, rank: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= my_counts.len() || d >= CANDIDATES {
            return;
        }
        let from = dealt(offset, rank, row as u32);
        if d == 0 {
            my_counts[row] = counts[from];
        }
        my_blocks[row * CANDIDATES + d] = blocks[from * CANDIDATES + d];
    }

    /// `rt_cyclic4_pack_block_to_c4_h4_kernel` (ds41_prefill_cyclic4_ced.cuh:272): a rank has consecutive rows, from
    /// row `offset`, and packs those that each rank gets of them. Rank `r` gets `counts[r]` rows, and the first is its
    /// row `firsts[r]`. A block is one of the `capacity` rows of each rank, and does nothing past the count.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        capacity > 0, packed.len() == 10244 * capacity, streams.len() == 2560 * mix.len(), 4 * capacity <= grid.x,
        4 * capacity <= grid.x,
    ))]
    #[verify(no_oob_idx(packed), disjoint_writes(packed))]
    pub fn deal_streams(
        streams: &[u128], mix: &[u128], packed: &mut [u128], firsts: [u32; 4], counts: [u32; 4], offset: u32,
        capacity: u32,
    ) {
        let _ = launch;
        let block = thread::blockIdx_x();
        if block >= 4 * capacity {
            return;
        }
        let to = block / capacity;
        let row = block % capacity;
        if row >= counts[(to % 4) as usize] {
            return;
        }
        let from = ((firsts[(to % 4) as usize] + row) * 4 + to).wrapping_sub(offset) as usize;
        let mut turn = 0usize;
        while turn < 11 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            if d < STREAMS_MIX {
                packed[block as usize * STREAMS_MIX + d] =
                    if d < STREAMS { streams[from * STREAMS + d] } else { mix[from] };
            }
            turn += 1;
        }
    }

    /// `rt_cyclic4_unpack_block_to_c4_h4_kernel` (ds41_prefill_cyclic4_ced.cuh:302): places the rows that the ranks
    /// sent. This rank's rows start with its row `first`, and rank `r` sent the `counts[r]` from its row `firsts[r]`.
    /// The C++ goes over what came, and trusts the ranges not to overlap. Here each row looks for the rank that sent
    /// it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 10244 * capacity, streams.len() == 2560 * mix.len(), mix.len() <= grid.x, mix.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(streams, mix), disjoint_writes(streams, mix))]
    pub fn gather_streams(
        packed: &[u128], streams: &mut [u128], mix: &mut [u128], firsts: [u32; 4], counts: [u32; 4], first: u32,
        capacity: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= mix.len() {
            return;
        }
        let slot = first + row as u32;
        let mut from = usize::MAX;
        let mut rank = 0usize;
        while rank < 4 {
            let at = slot.wrapping_sub(firsts[rank]);
            if from == usize::MAX && slot >= firsts[rank] && at < counts[rank] {
                from = rank * capacity as usize + at as usize;
            }
            rank += 1;
        }
        if from == usize::MAX {
            return;
        }
        let mut turn = 0usize;
        while turn < 11 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            if d < STREAMS_MIX {
                let words = packed[from * STREAMS_MIX + d];
                if d < STREAMS {
                    streams[row * STREAMS + d] = words;
                } else {
                    mix[row] = words;
                }
            }
            turn += 1;
        }
    }

    /// `rt_cyclic4_gather_local_h4_pm_kernel` (ds41_prefill_cyclic4_ced.cuh:335): a rank's rows out of all of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rank < 4, streams.len() == 2560 * mix.len(), my_streams.len() == 2560 * my_mix.len(), my_mix.len() <= grid.x,
        my_mix.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(my_streams, my_mix), disjoint_writes(my_streams, my_mix))]
    pub fn share_streams(
        streams: &[u128], mix: &[u128], my_streams: &mut [u128], my_mix: &mut [u128], offset: u32, rank: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= my_mix.len() {
            return;
        }
        let from = dealt(offset, rank, row as u32);
        let mut turn = 0usize;
        while turn < 11 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            if d < STREAMS {
                my_streams[row * STREAMS + d] = streams[from * STREAMS + d];
            } else if d == STREAMS {
                my_mix[row] = mix[from];
            }
            turn += 1;
        }
    }

    /// `rt_cyclic4_pack_h4_pm_kernel` (ds41_prefill_cyclic4_ced.cuh:366): puts each row's mixes after its streams.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * mix.len(), packed.len() == 2561 * mix.len(), mix.len() <= grid.x, mix.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(streams, mix, packed), disjoint_writes(packed))]
    pub fn pack_streams_and_mixes(streams: &[u128], mix: &[u128], packed: &mut [u128]) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= mix.len() {
            return;
        }
        let mut turn = 0usize;
        while turn < 11 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            if d < STREAMS_MIX {
                packed[row * STREAMS_MIX + d] = if d < STREAMS { streams[row * STREAMS + d] } else { mix[row] };
            }
            turn += 1;
        }
    }

    /// `rt_cyclic4_unpack_h4_pm_kernel` (ds41_prefill_cyclic4_ced.cuh:386): all rows out of the ranks' `stride` packed
    /// rows each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 10244 * stride, streams.len() == 2560 * mix.len(), mix.len() <= grid.x, mix.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(streams, mix), disjoint_writes(streams, mix))]
    pub fn unpack_streams_and_mixes(packed: &[u128], streams: &mut [u128], mix: &mut [u128], offset: u32, stride: u32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= mix.len() {
            return;
        }
        let from = owner(offset, row as u32, stride) * STREAMS_MIX;
        let mut turn = 0usize;
        while turn < 11 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            if d < STREAMS_MIX {
                let words = packed[from + d];
                if d < STREAMS {
                    streams[row * STREAMS + d] = words;
                } else {
                    mix[row] = words;
                }
            }
            turn += 1;
        }
    }

    /// `rt_cyclic4_wo_a2a_pack_kernel` (ds41_prefill_cyclic4_ced.cuh:472): deals the rows between the two halves of the
    /// attention's output to the ranks. A row that no rank has gets zeros and scales of 0x7F.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        stride > 0, packed.len() == 528 * stride, codes.len() == 128 * rows, scales.len() == 4 * rows,
        packed.len() <= 256 * grid.x, packed.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(packed), disjoint_writes(packed))]
    pub fn deal_middle(codes: &[Quad], scales: &[Quad], packed: &mut [Quad], offset: u32, rows: u32, stride: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < packed.len() {
            let place = (at / MIDDLE) as u32;
            let d = at % MIDDLE;
            let row = dealt(offset, place / stride, place % stride);
            if row < rows as usize {
                packed[at] = if d < 128 { codes[row * 128 + d] } else { scales[row * 4 + (d - 128)] };
            } else {
                packed[at] = if d < 128 { NOTHING } else { ONES };
            }
        }
    }

    /// `rt_cyclic4_unpack_moe_ag_kernel` (ds41_prefill_cyclic4_ced.cuh:508): the MoE's input, its scales, and each
    /// row's 6 experts and their weights, out of the ranks' `stride` packed rows each.
    ///
    /// After a fault of the ring, old bytes can be here. The C++ copies them. Here a row whose experts can't be a row's
    /// gets the first six and weights of zero, so that no kernel waits for good, and `bad` gets its number plus one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 1332 * stride, codes.len() == 320 * rows, scales.len() == 10 * rows, experts.len() == 6 * rows,
        weights.len() == 6 * rows, bad.len() == 1, rows <= grid.x,
    ))]
    #[verify(no_oob_idx(codes, scales, experts, weights, bad), disjoint_writes(codes, scales, experts, weights))]
    pub fn unpack_routed(
        packed: &[u128], codes: &mut [u128], scales: &mut [u128], experts: &mut [u32], weights: &mut [u32],
        bad: &[SystemAtomicU32], offset: u32, rows: u32, stride: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let from = owner(offset, row as u32, stride) * ROUTED;
        let lane = thread::threadIdx_x() as usize;
        codes[row * 320 + lane] = packed[from + lane];
        if lane < 64 {
            codes[row * 320 + 256 + lane] = packed[from + 256 + lane];
        }
        if lane < 10 {
            scales[row * 10 + lane] = packed[from + 320 + lane];
        }
        if lane < 6 {
            let (first, last) = (packed[from + 330], packed[from + 331]);
            let fine = are_experts(
                first as u32, (first >> 32) as u32, (first >> 64) as u32, (first >> 96) as u32, last as u32,
                (last >> 32) as u32,
            );
            let expert = (packed[from + 330 + lane / 4] >> (lane % 4 * 32)) as u32;
            let weight = (packed[from + 330 + (lane + 6) / 4] >> ((lane + 6) % 4 * 32)) as u32;
            experts[row * 6 + lane] = if fine { expert } else { lane as u32 };
            weights[row * 6 + lane] = if fine { weight } else { 0 };
            if !fine && lane == 0 {
                bad[0].store(row as u32 + 1, Relaxed);
            }
        }
    }

    /// `rt_cyclic4_pack_f32_rows_kernel` (ds41_prefill_cyclic4_ced.cuh:553): deals rows of f32 to the ranks, and zeros
    /// where no row is left. A block is one of the `stride` rows of each rank.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        stride > 0, packed.len() == 5120 * stride, values.len() == 1280 * rows, 4 * stride <= grid.x,
        4 * stride <= grid.x,
    ))]
    #[verify(no_oob_idx(packed), disjoint_writes(packed))]
    pub fn deal_wide(values: &[u128], packed: &mut [u128], offset: u32, rows: u32, stride: u32) {
        let _ = launch;
        let block = thread::blockIdx_x();
        if block >= 4 * stride {
            return;
        }
        let row = dealt(offset, block / stride, block % stride);
        let mut turn = 0usize;
        while turn < 5 {
            let d = turn * 256 + thread::threadIdx_x() as usize;
            packed[block as usize * WIDE + d] = if row < rows as usize { values[row * WIDE + d] } else { 0 };
            turn += 1;
        }
    }

    /// `rt_cyclic4_unpack_bf16_rows_kernel` (ds41_prefill_cyclic4_ced.cuh:606): all rows, of `width` 16-byte words, out
    /// of the ranks' `stride` rows each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (width > 0))]
    pub fn unpack_rows(packed: &[u128], mut values: DisjointSlice<u128>, offset: u32, stride: u32, width: u32) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < values.len() {
            let row = at as u32 / width;
            put!(values, at, packed[owner(offset, row, stride) * width as usize + (at as u32 % width) as usize]);
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `rt_cyclic4_unpack_i32_rows_kernel` (ds41_prefill_cyclic4_ced.cuh:582): the same with rows of `width` words.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (width > 0))]
    pub fn unpack_word_rows(packed: &[u32], mut values: DisjointSlice<u32>, offset: u32, stride: u32, width: u32) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < values.len() {
            let row = at as u32 / width;
            put!(values, at, packed[owner(offset, row, stride) * width as usize + (at as u32 % width) as usize]);
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `rt_cyclic4_gather_qr_kernel` (ds41_prefill_cyclic4_ced.cuh:634): the compressed queries of a rank's rows, and
    /// their scales.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rank < 4, my_codes.len() == 80 * my_rows, my_scales.len() == 5 * my_rows, my_rows <= 2 * grid.x,
        my_rows <= 2 * grid.x,
    ))]
    #[verify(no_oob_idx(my_codes, my_scales), disjoint_writes(my_codes, my_scales))]
    pub fn share_queries(
        codes: &[u128], scales: &[u64], my_codes: &mut [u128], my_scales: &mut [u64], offset: u32, rank: u32,
        my_rows: u32,
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 2 + thread / 128;
        let d = thread % 128;
        if d >= 85 || row >= my_rows as usize {
            return;
        }
        let from = dealt(offset, rank, row as u32);
        if d < 80 {
            my_codes[row * 80 + d] = codes[from * 80 + d];
        } else {
            my_scales[row * 5 + d - 80] = scales[from * 5 + d - 80];
        }
    }

    /// `rt_cyclic4_pack_idx_topk_kernel` (ds41_prefill_cyclic4_ced.cuh:669) and `rt_p15q_idx_a2a_pack_topk_kernel`
    /// (04_prefill_wire_philox.cuh:184): puts each row's count after its 512 best positions, and 12 zero bytes.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        best.len() == 128 * counts.len(), packed.len() == 129 * counts.len(),
    ))]
    pub fn pack_best(best: &[u128], counts: &[u32], mut packed: DisjointSlice<u128>) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < packed.len() {
            let (row, d) = (at / BEST, at % BEST);
            put!(packed, at, if d < 128 { best[row * 128 + d] } else { counts[row] as u128 });
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `rt_cyclic4_unpack_idx_topk_kernel` (ds41_prefill_cyclic4_ced.cuh:694), and with an `offset` of zero
    /// `rt_p15q_idx_a2a_unpack_topk_kernel` and `rt_p15q_idx_ag_unperm_packed_topk_kernel`
    /// (04_prefill_wire_philox.cuh:205 and 232): all rows' best positions and their counts, out of the ranks' `stride`
    /// packed rows each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 516 * stride, best.len() == 128 * counts.len(),
    ))]
    pub fn unpack_best(
        packed: &[u128], mut best: DisjointSlice<u128>, mut counts: DisjointSlice<u32>, offset: u32, stride: u32,
    ) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < counts.len() * BEST {
            let (row, d) = (at / BEST, at % BEST);
            let it = packed[owner(offset, row as u32, stride) * BEST + d];
            if d < 128 {
                put!(best, row * 128 + d, it);
            } else {
                put!(counts, row, it as u32);
            }
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `rt_p15q_idx_a2a_pack_q_kernel` (04_prefill_wire_philox.cuh:136): deals the indexer's queries and their weights
    /// to the ranks, with `offset` zero. A place that no row has stays as it is.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        stride > 0, packed.len() == 576 * stride, queries.len() == 136 * rows, weights.len() == 8 * rows,
        packed.len() <= 256 * grid.x, packed.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(packed), disjoint_writes(packed))]
    pub fn deal_queries(queries: &[u128], weights: &[u128], packed: &mut [u128], rows: u32, stride: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < packed.len() {
            let place = (at / QUERY_WEIGHTS) as u32;
            let d = at % QUERY_WEIGHTS;
            let row = unknown(place % stride * 4 + place / stride) as usize;
            if row < rows as usize {
                packed[at] = if d < QUERY { queries[row * QUERY + d] } else { weights[row * 8 + d - QUERY] };
            }
        }
    }

    /// `rt_p15q_idx_a2a_unpack_q_kernel` (04_prefill_wire_philox.cuh:161): parts the queries from their weights.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() >= 144 * rows, queries.len() == 136 * rows, weights.len() == 8 * rows, rows <= grid.x,
        rows <= grid.x,
    ))]
    #[verify(no_oob_idx(packed, queries, weights), disjoint_writes(queries, weights))]
    pub fn unpack_queries(packed: &[u128], queries: &mut [u128], weights: &mut [u128], rows: u32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let d = thread::threadIdx_x() as usize;
        if row < rows as usize && d < QUERY_WEIGHTS {
            let words = packed[row * QUERY_WEIGHTS + d];
            if d < QUERY {
                queries[row * QUERY + d] = words;
            } else {
                weights[row * 8 + d - QUERY] = words;
            }
        }
    }
}
