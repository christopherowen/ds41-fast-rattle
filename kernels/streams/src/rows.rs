//! The copies of rows for the exchanges between ranks, and the prefetches into the L2 cache.
//!
//! The paths and lines are those of ds41-fast's src/runtime.

use crate::tools::floats;
use ds41_common::{Grid, NOTHING, Quad, are_experts, put};
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, verify,
};

/// Words of 16 bytes in a row of the layer's output: 128 with codes and 4 with scales.
const WIDE: usize = 132;
/// Words of 16 bytes in a row's four streams, with its mix.
const STREAMS: usize = 2561;

/// Asks the L2 cache for the line at `$from[$at]`, if there is one.
macro_rules! prefetch {
    ($from:ident, $at:expr) => {{
        let at: usize = $at;
        if at < $from.len() {
            unsafe { ptx_asm!("prefetch.global.L2 [%0];", in("l") &raw const $from[at], clobber("memory")) };
        }
    }};
}

// The C++ loops of the copies go on from the last block with the first thread, for grids that the host limits. Here the
// host launches as many blocks as there are words, so that a thread has one.
#[cuda_module]
pub mod copies {
    use super::*;

    /// `rt_sp_wo_a2a_pack_kernel` (03_device_mem_mma.cuh:69): puts a row's codes and scales side by side, and fills the
    /// rows after the last with zeros of scale 0x7F.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        codes.len() == 128 * rows, scales.len() == 4 * rows, packed.len() <= 256 * grid.x,
        packed.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(codes, scales, packed), disjoint_writes(packed))]
    pub fn pack_output(codes: &[Quad], scales: &[Quad], packed: &mut [Quad], rows: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at >= packed.len() {
            return;
        }
        let (row, column) = (at / WIDE, at % WIDE);
        packed[at] = if row < rows as usize {
            if column < 128 { codes[row * 128 + column] } else { scales[row * 4 + column - 128] }
        } else if column < 128 {
            NOTHING
        } else {
            Quad(0x7F7F_7F7F, 0x7F7F_7F7F, 0x7F7F_7F7F, 0x7F7F_7F7F)
        };
    }

    /// `rt_sp_wo_a2a_unpack_kernel` (03_device_mem_mma.cuh:96): takes the codes and the scales of `rows` rows from each
    /// of four ranks apart. A rank's part of `packed` has room for `stride` rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 528 * stride, codes.len() == 512 * rows, scales.len() == 16 * rows, 528 * rows <= 256 * grid.x,
        528 * rows <= 256 * grid.x,
    ))]
    pub fn unpack_output(
        packed: &[Quad], mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<Quad>, rows: u32, stride: u32,
    ) {
        let _ = launch;
        let rows = rows as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, column) = (at / WIDE, at % WIDE);
        if row >= 4 * rows {
            return;
        }
        let word = packed[(row / rows * stride as usize + row % rows) * WIDE + column];
        if column < 128 {
            put!(codes, row * 128 + column, word);
        } else {
            put!(scales, row * 4 + column - 128, word);
        }
    }

    /// `rt_sp_wo_a2a_reduce4_to_bf16_kernel` (03_device_mem_mma.cuh:124): the sum of four ranks' parts, in bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (parts.len() == 4 * sums.len()))]
    #[verify(no_oob_idx(parts, sums), disjoint_writes(sums), writes_all_elems(sums))]
    pub fn add_ranks(parts: &[u128], sums: &mut [u64]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < sums.len() {
            let a = floats!(parts[at]);
            let b = floats!(parts[sums.len() + at]);
            let c = floats!(parts[2 * sums.len() + at]);
            let d = floats!(parts[3 * sums.len() + at]);
            let low = convert::cvt_bf16x2_f32((a.0 + b.0) + (c.0 + d.0), (a.1 + b.1) + (c.1 + d.1));
            let high = convert::cvt_bf16x2_f32((a.2 + b.2) + (c.2 + d.2), (a.3 + b.3) + (c.3 + d.3));
            sums[at] = low as u64 | (high as u64) << 32;
        }
    }

    /// `rt_sp_pack_moe_ag_kernel` (03_device_mem_mma.cuh:236): puts a row's codes, scales, experts and their weights
    /// side by side, in `wide` words of 16 bytes. The words after the first 333 are zeros.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        codes.len() == 320 * rows, scales.len() == 10 * rows, experts.len() == 6 * rows, weights.len() == 6 * rows,
        packed.len() >= rows * wide, wide >= 333, rows * wide <= 256 * grid.x,
    ))]
    pub fn pack_activations(
        codes: &[Quad], scales: &[Quad], experts: &[u32], weights: &[u32], mut packed: DisjointSlice<Quad>, rows: u32,
        wide: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, column) = (at / wide as usize, at % wide as usize);
        if row >= rows as usize {
            return;
        }
        let first = row * 6;
        let word = if column < 320 {
            codes[row * 320 + column]
        } else if column < 330 {
            scales[row * 10 + column - 320]
        } else if column == 330 {
            Quad(experts[first], experts[first + 1], experts[first + 2], experts[first + 3])
        } else if column == 331 {
            Quad(experts[first + 4], experts[first + 5], weights[first], weights[first + 1])
        } else if column == 332 {
            Quad(weights[first + 2], weights[first + 3], weights[first + 4], weights[first + 5])
        } else {
            NOTHING
        };
        put!(packed, at, word);
    }

    /// `rt_sp_unpack_moe_ag_kernel` (03_device_mem_mma.cuh:277): takes such rows apart, but for those of rank `own`,
    /// which are in place. A rank has `stride` rows. `own` is over 3 if none is in place.
    ///
    /// After a fault of the ring, old bytes can be here. The C++ copies them. Here a row whose experts can't be a row's
    /// gets the first six and weights of zero, so that no kernel waits for good, and `bad` gets its number plus one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() >= rows * wide, codes.len() == 320 * rows, scales.len() == 10 * rows, experts.len() == 6 * rows,
        weights.len() == 6 * rows, bad.len() == 1, wide >= 333, stride >= 1, rows * wide <= 256 * grid.x,
    ))]
    pub fn unpack_activations(
        packed: &[Quad], mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<Quad>,
        mut experts: DisjointSlice<u32>, mut weights: DisjointSlice<u32>, bad: &[SystemAtomicU32], rows: u32, wide: u32,
        stride: u32, own: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, column) = (at / wide as usize, at % wide as usize);
        if row >= rows as usize || row as u32 / stride == own || column >= 333 {
            return;
        }
        let mut word = packed[at];
        if column < 320 {
            put!(codes, row * 320 + column, word);
            return;
        } else if column < 330 {
            put!(scales, row * 10 + column - 320, word);
            return;
        }
        let ids = at - column + 330;
        let (first, last) = (packed[ids], packed[ids + 1]);
        if !are_experts(first.0, first.1, first.2, first.3, last.0, last.1) {
            word = if column == 330 { Quad(0, 1, 2, 3) } else if column == 331 { Quad(4, 5, 0, 0) } else { NOTHING };
            if column == 330 {
                bad[0].store(row as u32 + 1, Relaxed);
            }
        }
        if column == 330 {
            put!(experts, row * 6, word.0);
            put!(experts, row * 6 + 1, word.1);
            put!(experts, row * 6 + 2, word.2);
            put!(experts, row * 6 + 3, word.3);
        } else if column == 331 {
            put!(experts, row * 6 + 4, word.0);
            put!(experts, row * 6 + 5, word.1);
            put!(weights, row * 6, word.2);
            put!(weights, row * 6 + 1, word.3);
        } else {
            put!(weights, row * 6 + 2, word.0);
            put!(weights, row * 6 + 3, word.1);
            put!(weights, row * 6 + 4, word.2);
            put!(weights, row * 6 + 5, word.3);
        }
    }

    /// `rt_sp_ced_pack_h4_ranges_kernel` (03_device_mem_mma.cuh:324): for each of four ranks, the streams and the mixes
    /// of `counts[rank]` rows from `firsts[rank]` on, side by side. A rank's part of `packed` has room for `room` rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * mixes.len(), packed.len() == 10244 * room, firsts.len() == 4, counts.len() == 4,
        2561 * room <= 256 * grid.x, 4 <= grid.y, 2561 * room <= 256 * grid.x, 4 <= grid.y,
    ))]
    pub fn pack_stream_rows(
        streams: &[Quad], mixes: &[Quad], mut packed: DisjointSlice<Quad, Grid>, firsts: &[u32], counts: &[u32],
        room: u32,
    ) {
        let _ = launch;
        let rank = thread::blockIdx_y() as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, column) = (at / STREAMS, at % STREAMS);
        if rank >= 4 || row >= counts[rank] as usize {
            return;
        }
        assert!(row < room as usize);
        let from = firsts[rank] as usize + row;
        put!(
            packed, rank * room as usize * STREAMS + at,
            if column < 2560 { streams[from * 2560 + column] } else { mixes[from] }
        );
    }

    /// `rt_sp_ced_unpack_h4_ranges_kernel` (03_device_mem_mma.cuh:350): puts such rows into place, but for those of
    /// rank `own`. Row `base` is the first of `streams`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * mixes.len(), packed.len() == 10244 * room, firsts.len() == 4, counts.len() == 4,
        2561 * room <= 256 * grid.x, 4 <= grid.y, 2561 * room <= 256 * grid.x, 4 <= grid.y,
    ))]
    pub fn unpack_stream_rows(
        packed: &[Quad], mut streams: DisjointSlice<Quad, Grid>, mut mixes: DisjointSlice<Quad, Grid>, firsts: &[u32],
        counts: &[u32], room: u32, base: u32, own: u32,
    ) {
        let _ = launch;
        let rank = thread::blockIdx_y() as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, column) = (at / STREAMS, at % STREAMS);
        if rank >= 4 || rank == own as usize || row >= counts[rank] as usize {
            return;
        }
        assert!(row < room as usize && firsts[rank] >= base);
        let to = (firsts[rank] - base) as usize + row;
        let word = packed[rank * room as usize * STREAMS + at];
        if column < 2560 {
            put!(streams, to * 2560 + column, word);
        } else {
            put!(mixes, to, word);
        }
    }
}

#[cuda_module]
pub mod prefetches {
    use super::*;

    /// `rt_l2_prefetch_paced_kernel` (03_device_mem_mma.cuh:387): one warp asks the L2 cache for 8 KiB at a time, with
    /// a pause of `pause` nanoseconds after each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (from.len() >= 1))]
    pub fn prefetch_slowly(from: &[u8], pause: u32) {
        let _ = launch;
        let first = thread::threadIdx_x() as usize * 128;
        let mut at = 0usize;
        while at < from.len() {
            prefetch!(from, at + first);
            prefetch!(from, at + first + 4096);
            if pause > 0 && at + 8192 < from.len() {
                unsafe { ptx_asm!("nanosleep.u32 %0;", in("r") pause, clobber("memory")) };
            }
            at += 8192;
        }
    }
}
