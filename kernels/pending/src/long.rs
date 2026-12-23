//! For `mover/src/long.rs`: the layers of a long prompt. They are in `kernels/prefill`, or it says where.
//!
//! The ports of `up_96`, `up_by_sm` and `down` take the experts' matrices as tables of slices and of descriptions, such
//! as `&[&[u8]]`, and `down` takes the ring's memory as plain elements. The mover has the addresses of the matrices as
//! numbers, and the network card uses the ring's memory at the same time. So these three have other types here, which
//! the ports still need.

use cuda_device::atomic::{DeviceAtomicU32, SystemAtomicU32};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::{Grid, Quad};

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_mhc_presplit_hc_fn_f32_p21b_kernel` (include/ds41_prefill_mhc_direct_ag.cuh:145): the weights of a mix as
    /// sums of three bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == 122880, split.len() == 368640,
    ))]
    pub fn split_weights(weights: &[[f32; 4]], split: DisjointSlice<[f32; 2]>) {
        let _ = (launch, weights, split);
        panic!();
    }

    /// `rt_mhc_p21b_128t_kernel<2, false, true>` (include/ds41_prefill_mhc_direct_ag.cuh:278): the start of a layer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, premix.len() == 4 * rows, weights.len() == 184320, norm.len() == 640,
        factors.len() == 3, offsets.len() == 24, x.len() == 640 * rows,
    ))]
    pub fn start_layer(
        streams: &[Quad], premix: &[f32], weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad],
        before: DisjointSlice<f32>, after: DisjointSlice<f32>, matrix: DisjointSlice<f32>,
        scratch: DisjointSlice<Quad>, x: DisjointSlice<Quad>, codes: DisjointSlice<Quad>,
        scales: DisjointSlice<Quad>, packed: DisjointSlice<Quad>, stride: u32, rows: u32, epsilon: f32, keep_norm: u32,
    ) {
        let _ = (launch, streams, premix, weights, factors, offsets, norm, before, after, matrix, scratch, x, codes);
        let _ = (scales, packed, stride, rows, epsilon, keep_norm);
        panic!();
    }

    /// `rt_mhc_p21b_128t_kernel<0, true, true>`: the end of the first half and the start of the second. The streams
    /// stay as they are, and `inverse` has the size of each row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, sub.len() == 640 * rows, after.len() == 4 * rows, matrix.len() == 16 * rows,
        premix.len() == 4 * rows, weights.len() == 184320, norm.len() == 640, factors.len() == 3, offsets.len() == 24,
        x.len() == 640 * rows,
    ))]
    pub fn between_halves_and_norm_later(
        streams: &[Quad], sub: &[Quad], after: DisjointSlice<f32>, matrix: DisjointSlice<f32>, premix: &[f32],
        weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad], new_streams: DisjointSlice<Quad>,
        before: DisjointSlice<f32>, next_after: DisjointSlice<f32>, next_matrix: DisjointSlice<f32>,
        scratch: DisjointSlice<Quad>, x: DisjointSlice<Quad>, codes: DisjointSlice<Quad>, scales: DisjointSlice<Quad>,
        packed: DisjointSlice<Quad>, stride: u32, inverse: DisjointSlice<f32>, rows: u32, epsilon: f32,
    ) {
        let _ = (launch, streams, sub, after, matrix, premix, weights, factors, offsets, norm, new_streams, before);
        let _ = (next_after, next_matrix, scratch, x, codes, scales, packed, stride, inverse, rows, epsilon);
        panic!();
    }

    /// `rt_mhc_p21b_128t_kernel<1, false, true>`: the end of a layer, whose two halves go into the streams in place,
    /// and the start of the next one. The output of the second half lies in bands of `band` words with `band_rows`
    /// rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 2560 * rows, sub.len() == 640 * rows, after.len() == 4 * rows, matrix.len() == 16 * rows,
        second_after.len() == 4 * rows, second_matrix.len() == 16 * rows, premix.len() == 4 * rows,
        weights.len() == 184320, norm.len() == 640, factors.len() == 3, offsets.len() == 24, x.len() == 640 * rows,
        band > 0,
    ))]
    pub fn end_layer(
        streams: DisjointSlice<Quad>, sub: &[Quad], after: DisjointSlice<f32>, matrix: DisjointSlice<f32>,
        second: &[Quad], second_after: &[f32], second_matrix: &[f32], band: u32, band_rows: u32, premix: &[f32],
        weights: &[Quad], factors: &[f32], offsets: &[f32], norm: &[Quad], before: DisjointSlice<f32>,
        next_after: DisjointSlice<f32>, next_matrix: DisjointSlice<f32>, scratch: DisjointSlice<Quad>,
        x: DisjointSlice<Quad>, codes: DisjointSlice<Quad>, scales: DisjointSlice<Quad>, packed: DisjointSlice<Quad>,
        stride: u32, rows: u32, epsilon: f32, keep_norm: u32,
    ) {
        let _ = (launch, streams, sub, after, matrix, second, second_after, second_matrix, band, band_rows, premix);
        let _ = (weights, factors, offsets, norm, before, next_after, next_matrix, scratch, x, codes, scales, packed);
        let _ = (stride, rows, epsilon, keep_norm);
        panic!();
    }

    /// `rt_tma_256t_wq_a_wkv_kernel<128, 64, 3, 2>` (include/ds41_prefill_tma.cuh): rows in fp8 times two matrices.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 50048)]
    pub fn mapped_two(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w_a: &TmaDescriptor,
        #[grid_constant] w_kv: &TmaDescriptor, x_scales: &[u16], a_scales: &[u16], kv_scales: &[u16],
        a: DisjointSlice<Quad, Grid>, kv: DisjointSlice<Quad, Grid>, m: u32, n_a: u32, n_kv: u32, k: u32,
    ) {
        let _ = (launch, x, w_a, w_kv, x_scales, a_scales, kv_scales, a, kv, m, n_a, n_kv, k);
        panic!();
    }

    /// `rt_tma_256t_wq_a_wkv_kernel<256, 128, 2, 1>`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 99456)]
    pub fn mapped_two_wide(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w_a: &TmaDescriptor,
        #[grid_constant] w_kv: &TmaDescriptor, x_scales: &[u16], a_scales: &[u16], kv_scales: &[u16],
        a: DisjointSlice<Quad, Grid>, kv: DisjointSlice<Quad, Grid>, m: u32, n_a: u32, n_kv: u32, k: u32,
    ) {
        let _ = (launch, x, w_a, w_kv, x_scales, a_scales, kv_scales, a, kv, m, n_a, n_kv, k);
        panic!();
    }

    /// `rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, true, false, true, true, true>` (include/ds41_prefill_tma.cuh):
    /// the queries of all heads, of which the last 64 of each 512 numbers are turned by the position.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 50048)]
    pub fn mapped_queries(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, w_row: u32, positions: &[i32], speeds: &[f32],
    ) {
        let _ = (launch, x, w, x_scales, w_scales, y, m, n, k, w_row, positions, speeds);
        panic!();
    }

    /// `rt_tma_256t_dense_kernel<128, 256, 128, 2, 1, true, true, false, false, false>`: a result in fp8. There are
    /// groups side by side, and `high` rows of the grid's blocks do each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(
        domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 99456, requires = (high > 0),
    )]
    pub fn mapped_codes(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        codes: DisjointSlice<u32, Grid>, scales: DisjointSlice<u8, Grid>, m: u32, n: u32, k: u32, w_row: u32,
        x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, w_group: u32, high: u32,
    ) {
        let _ = (launch, x, w, x_scales, w_scales, codes, scales, m, n, k, w_row, x_stride, x_group, y_stride);
        let _ = (y_group, w_group, high);
        panic!();
    }

    /// `rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel` (include/ds41_prefill_tma.cuh:1442): the sum of four products,
    /// as four ranks would add them up.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 66688)]
    pub fn mapped_sum(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, x_stride: u32, x_slice: u64, w_stride: u32,
        y_stride: u32,
    ) {
        let _ = (launch, x, w, x_scales, w_scales, y, m, n, k, x_stride, x_slice, w_stride, y_stride);
        panic!();
    }

    /// `rt_kv_win_norm_rope_mxfp8_emit_kernel` (include/ds41_prefill_attn_opt.cuh:998): norms the new keys, turns them
    /// by the position, and packs each with its scales.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 64 * rows, speeds.len() == 32, packed.len() == 33 * rows,
    ))]
    pub fn norm_and_pack(
        x: &[Quad], wide: &[f32], narrow: &[u16], positions: &[i32], speeds: &[f32], packed: DisjointSlice<Quad>,
        rows: u32, epsilon: f32,
    ) {
        let _ = (launch, x, wide, narrow, positions, speeds, packed, rows, epsilon);
        panic!();
    }

    /// `rt_swa_boundary_scatter_mxfp8_kernel` (include/ds41_prefill_attn_opt.cuh:1221): puts the last 128 keys of other
    /// ranks before the own ones, and those of the last rank at the end.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn place_edges(edges: &[u128], before: DisjointSlice<u128>, last: DisjointSlice<u128>, rank: u32) {
        let _ = (launch, edges, before, last, rank);
        panic!();
    }

    /// `rt_prefill_cqsp64_inv_rope_table_kernel` (include/ds41_prefill_attn_opt.cuh:1296): how the sums of values are
    /// turned back, written to where attention's output goes.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn turns(positions: &[i32], speeds: &[f32], table: DisjointSlice<u64>, copies: u32) {
        let _ = (launch, positions, speeds, table, copies);
        panic!();
    }

    /// `rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, false>` (include/ds41_prefill_attn_opt.cuh:2259): all
    /// heads of four rows a block. `coded` has the keys of this pass, `ring` older ones, and `entries` the compressed
    /// ones, of which `found` names those for each row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 100928, requires = (
        slots.len() == positions.len(), queries.len() == 4096 * positions.len(),
        codes.len() == 2048 * positions.len(), scales.len() == 64 * positions.len(), layer < layers,
    ))]
    pub fn attend_rows(
        queries: &[Quad], coded: &[[Quad; 33]], wide: &[Quad], ring: &[Quad], entries: &[[Quad; 18]], found: &[i32],
        counts: &[i32], slots: &[i32], positions: &[i32], wide_sinks: &[f32], narrow_sinks: &[u16], turn: bool,
        out: DisjointSlice<u32>, codes: DisjointSlice<Quad>, scales: DisjointSlice<Quad>, scale: f32, layer: u32,
        layers: u32, origin: i32,
    ) {
        let _ = (launch, queries, coded, wide, ring, entries, found, counts, slots, positions, wide_sinks);
        let _ = (narrow_sinks, turn, out, codes, scales, scale, layer, layers, origin);
        panic!();
    }

    /// The same with `<0, 1, false>`, for a layer without compressed keys.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 100928, requires = (
        slots.len() == positions.len(), queries.len() == 4096 * positions.len(),
        codes.len() == 2048 * positions.len(), scales.len() == 64 * positions.len(), layer < layers,
    ))]
    pub fn attend_window(
        queries: &[Quad], coded: &[[Quad; 33]], wide: &[Quad], ring: &[Quad], entries: &[[Quad; 18]], found: &[i32],
        counts: &[i32], slots: &[i32], positions: &[i32], wide_sinks: &[f32], narrow_sinks: &[u16], turn: bool,
        out: DisjointSlice<u32>, codes: DisjointSlice<Quad>, scales: DisjointSlice<Quad>, scale: f32, layer: u32,
        layers: u32, origin: i32,
    ) {
        let _ = (launch, queries, coded, wide, ring, entries, found, counts, slots, positions, wide_sinks);
        let _ = (narrow_sinks, turn, out, codes, scales, scale, layer, layers, origin);
        panic!();
    }

    /// `rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel` (include/ds41_prefill_attn_opt.cuh:1174): the last 128 keys
    /// go to the slot's window.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (packed.len() == 132 * rows))]
    pub fn commit_window(
        packed: &[u32], slots: &[i32], positions: &[i32], ring: DisjointSlice<Quad>, rows: u32, layer: u32,
        layers: u32,
    ) {
        let _ = (launch, packed, slots, positions, ring, rows, layer, layers);
        panic!();
    }

    /// `rt_prefill_p39e_router_packed_kernel` (include/ds41_prefill_fused.cuh:6): picks six experts for each row, and
    /// puts them with their weights into the row's packet too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        scores.len() == 384 * rows, ids.len() == 6 * rows, weights.len() == 6 * rows, packed.len() == 1344 * rows,
    ))]
    pub fn pick_and_pack_experts(
        scores: &[f32], bias: &[f32], bias_bf16: &[u16], ids: DisjointSlice<u32>, weights: DisjointSlice<f32>,
        rows: u32, packed: DisjointSlice<u32>, bad: &[SystemAtomicU32],
    ) {
        let _ = (launch, scores, bias, bias_bf16, ids, weights, rows, packed, bad);
        panic!();
    }

    /// `rt_moe_pack_csr_hist_ab_packed_kernel` (include/ds41_prefill_w1w3_warp_tma.cuh:237): how often the packets of
    /// two batches name each expert, in 48 parts.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        counts_a.len() == 18432, counts_b.len() == 18432,
    ))]
    pub fn count_two(
        a: &[u32], b: &[u32], counts_a: DisjointSlice<u32>, counts_b: DisjointSlice<u32>, pairs_a: u32, pairs_b: u32,
        row: u32, word: u32,
    ) {
        let _ = (launch, a, b, counts_a, counts_b, pairs_a, pairs_b, row, word);
        panic!();
    }

    /// `rt_moe_pack_csr_scan_ab_kernel<false, CsrWork96>` (include/ds41_prefill_csr_scan_ab.cuh:33): where the rows of
    /// each expert begin, those of the second batch after those of the first, and the work for the first product.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        counts_a.len() == 18432, counts_b.len() == 18432, active.len() == 384, starts.len() == 385,
        middles.len() == 385, tile_first.len() == tile_expert.len(), later_first.len() == later_expert.len(),
    ))]
    pub fn scan_two(
        counts_a: DisjointSlice<u32>, counts_b: DisjointSlice<u32>, active: DisjointSlice<u32>,
        starts: DisjointSlice<u32>, middles: DisjointSlice<u32>, actives: DisjointSlice<u32>,
        tile_expert: DisjointSlice<u32>, tile_first: DisjointSlice<u32>, tiles: DisjointSlice<u32>,
        later_expert: DisjointSlice<u32>, later_first: DisjointSlice<u32>, later: DisjointSlice<u32>,
        counters: DisjointSlice<u32>, items: DisjointSlice<[u32; 2]>, made: DisjointSlice<u32>, tile: u32,
        columns: u32, whole: bool, sized: bool, group: u32, mixed: bool,
    ) {
        let _ = (launch, counts_a, counts_b, active, starts, middles, actives, tile_expert, tile_first, tiles);
        let _ = (later_expert, later_first, later, counters, items, made, tile, columns, whole, sized, group, mixed);
        panic!();
    }

    /// `rt_moe_pack_csr_scatter_ab_packed_kernel` (include/ds41_prefill_w1w3_warp_tma.cuh:285): the rows of each
    /// expert, with their weights, and which of the row's six experts it is.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        at_a.len() == 18432, at_b.len() == 18432, weights.len() == tokens.len(), slots.len() == tokens.len(),
    ))]
    pub fn place_two(
        a: &[u32], weights_a: &[u32], b: &[u32], weights_b: &[u32], at_a: &[u32], at_b: &[u32],
        tokens: DisjointSlice<u32>, weights: DisjointSlice<u32>, slots: DisjointSlice<u8>, pairs_a: u32, first_a: u32,
        pairs_b: u32, first_b: u32, row: u32, word: u32, weight_word: u32,
    ) {
        let _ = (launch, a, weights_a, b, weights_b, at_a, at_b, tokens, weights, slots, pairs_a, first_a, pairs_b);
        let _ = (first_b, row, word, weight_word);
        panic!();
    }

    /// `rt_moe_build_tiles_seq_kernel` (src/runtime/04_prefill_wire_philox.cuh:101): the tiles of `tile` rows from
    /// `starts` to `ends` of each expert.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        starts.len() >= 384, ends.len() >= 384, tile_first.len() == tile_expert.len(),
    ))]
    pub fn list_tiles_in_order(
        starts: &[u32], ends: &[u32], actives: &[u32], tile_expert: DisjointSlice<u32>,
        tile_first: DisjointSlice<u32>, tiles: DisjointSlice<u32>, counters: DisjointSlice<u32>, tile: u32,
    ) {
        let _ = (launch, starts, ends, actives, tile_expert, tile_first, tiles, counters, tile);
        panic!();
    }

    /// `rt_prefill_moe_w1w3_p24d_384t_kernel<false, 96, false>` (include/ds41_prefill_w1w3_tiled.cuh): the experts'
    /// first two matrices and the gated product, for up to 96 rows of an expert at a time.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), dynamic_shared = 79616, requires = (
        x_stride > 0, count.len() == 1, shares.len() == rows.len(), w1.len() == w3.len(),
    ))]
    pub fn up_96(
        x: &[Quad], x_second: &[Quad], x_third: &[Quad], x_fourth: &[Quad], x_scales: &[Quad], x_ends: [u32; 3],
        x_stride: u32, rows: &[u32], shares: &[f32], starts: &[i32], active: &[u32], w1: &[[u64; 16]],
        w1_scales: &[u64], w1_offsets: &[u64], w3: &[[u64; 16]], w3_scales: &[u64], w3_offsets: &[u64], stacked: bool,
        codes: DisjointSlice<Quad>, scales: DisjointSlice<u8>, width: u32, tasks: &[[u32; 2]], count: &[u32],
    ) {
        let _ = (launch, x, x_second, x_third, x_fourth, x_scales, x_ends, x_stride, rows, shares, starts, active, w1);
        let _ = (w1_scales, w1_offsets, w3, w3_scales, w3_offsets, stacked, codes, scales, width, tasks, count);
        panic!();
    }

    /// `rt_prefill_moe_w1w3_p24d_ws_kernel<false, false, false>` (include/ds41_prefill_w1w3_tiled.cuh:700): the same
    /// with a quarter of the threads loading the tiles that the others multiply.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 90368, requires = (
        x_stride > 0, count.len() == 1, shares.len() == rows.len(), w1.len() == w3.len(),
    ))]
    pub fn up_96_fed(
        x: &[Quad], x_second: &[Quad], x_third: &[Quad], x_fourth: &[Quad], x_scales: &[Quad], x_ends: [u32; 3],
        x_stride: u32, rows: &[u32], shares: &[f32], starts: &[i32], active: &[u32], w1: &[[u64; 16]],
        w1_scales: &[u64], w1_offsets: &[u64], w3: &[[u64; 16]], w3_scales: &[u64], w3_offsets: &[u64], stacked: bool,
        codes: DisjointSlice<Quad>, scales: DisjointSlice<u8>, width: u32, tasks: &[[u32; 2]], count: &[u32],
    ) {
        let _ = (launch, x, x_second, x_third, x_fourth, x_scales, x_ends, x_stride, rows, shares, starts, active, w1);
        let _ = (w1_scales, w1_offsets, w3, w3_scales, w3_offsets, stacked, codes, scales, width, tasks, count);
        panic!();
    }

    /// `rt_prefill_moe_w1w3_pipe_kernel` (include/ds41_prefill_w1w3_pipe.cuh:176): the same with a block for each
    /// processor, which has the next tiles on their way while it multiplies.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 94720, requires = (
        x_stride > 0, count.len() == 1, next.len() == 1, shares.len() == rows.len(), w1_maps.len() == w3_maps.len(),
    ))]
    pub fn up_by_sm(
        w1_maps: &[[u64; 16]], w3_maps: &[[u64; 16]], x: &[Quad], x_second: &[Quad], x_third: &[Quad],
        x_fourth: &[Quad], x_ends: [u32; 3], x_stride: u32, rows: &[u32], shares: &[f32], starts: &[u32],
        active: &[u32], w1: &[u64], w3: &[u64], w1_scales: &[u64], w1_offsets: &[u64], w3_scales: &[u64],
        w3_offsets: &[u64], codes: DisjointSlice<Quad>, scales: DisjointSlice<u8>, tasks: &[[u32; 2]], count: &[u32],
        next: &[DeviceAtomicU32],
    ) {
        let _ = (launch, w1_maps, w3_maps, x, x_second, x_third, x_fourth, x_ends, x_stride, rows, shares, starts);
        let _ = (active, w1, w3, w1_scales, w1_offsets, w3_scales, w3_offsets, codes, scales, tasks, count, next);
        panic!();
    }

    /// `rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, ONE_FENCE, false>`
    /// (include/ds41_prefill_w2_l2reuse.cuh:65): the experts' last matrix, for some columns. A row's sum over its
    /// experts goes to `own`, or into the ring's memory for the rank that goes on with the row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 65536, requires = (
        rows.len() == slots.len(), tile_row.len() == tile_expert.len(), count.len() == 1, next.len() == 1,
        w.len() == w_scales.len(), tiles > 0, group > 0,
    ))]
    pub fn down(
        x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], ends: &[u32], active: &[u32],
        tile_expert: &[u32], tile_row: &[u32], count: &[u32], w: &[u64], w_scales: &[u64], w_offsets: &[u64],
        outside: &[Quad], outside_rows: u32, in_band: bool, band: DisjointSlice<Quad>, turns: &[DeviceAtomicU32],
        own: DisjointSlice<Quad>, in_place: bool, next: &[DeviceAtomicU32], first_tile: u32, tiles: u32, group: u32,
        width: u32, stride: u32, band_from: u32, first_row: u32, split: [u32; 5], reserved: &[SystemAtomicU32],
        which: u32, slab: &[SystemAtomicU32], send_from: u32, send_stride: u64, second_own: u64, two: bool,
        keep_weights: bool, early: bool, one_fence: bool, full_fence: bool, in_own: bool, drop_sums: bool,
        shared_x: &[Quad], shared_x_scales: &[u16], shared_w: &[Quad], shared_w_scales: &[u16], codes_bytes: u64,
        lost: DisjointSlice<[u32; 2]>, lost_more: DisjointSlice<u16>,
    ) {
        let _ = (launch, x, x_scales, rows, slots, starts, ends, active, tile_expert, tile_row, count, w, w_scales);
        let _ = (w_offsets, outside, outside_rows, in_band, band, turns, own, in_place, next, first_tile, tiles, group);
        let _ = (width, stride, band_from, first_row, split, reserved, which, slab, send_from, send_stride, second_own);
        let _ = (two, keep_weights, early, one_fence, full_fence, in_own, drop_sums, shared_x, shared_x_scales);
        let _ = (shared_w, shared_w_scales, codes_bytes, lost, lost_more);
        panic!();
    }

    /// `rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false>` (src/runtime/06_norm_rope_quant.cuh:12), in
    /// `kernels/attention`: norms rows of 1280 numbers, and rounds them to fp8.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 160 * rows, codes.len() == 320 * rows, scales.len() == 40 * rows,
    ))]
    pub fn norm_to_fp8(
        x: &[Quad], wide: &[f32], narrow: &[u16], codes: DisjointSlice<u32>, scales: DisjointSlice<u8>, rows: u32,
        epsilon: f32,
    ) {
        let _ = (launch, x, wide, narrow, codes, scales, rows, epsilon);
        panic!();
    }

    /// `rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, true>` (include/ds41_prefill_opt.cuh), in `kernels/attention`:
    /// how well each expert fits to a row. It also norms the row, and rounds it to fp8 for the row's packet.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == 640 * inverses.len(), b.len() == 640 * 384, out.len() == 192 * inverses.len(), weight.len() == 640,
    ))]
    pub fn project_scores_of_norm(
        a: &[Quad], b: &[Quad], out: DisjointSlice<[u32; 2], Grid>, weight: &[Quad], inverses: &[f32],
        codes: DisjointSlice<[u32; 2], Grid>, scales: DisjointSlice<u8, Grid>, together: DisjointSlice<[u32; 2], Grid>,
        stride: u32,
    ) {
        let _ = (launch, a, b, out, weight, inverses, codes, scales, together, stride);
        panic!();
    }

    /// `rt_prefill_shared_w1w3_128x64_k64_s3_kernel` (include/ds41_prefill_opt.cuh:587), in `kernels/attention`: the
    /// first two matrices of what all rows go through, and the gated product.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        b.len() == 4 * steps * columns, d.len() == 4 * steps * columns, 32 * b_scales.len() == steps * columns,
        32 * d_scales.len() == steps * columns, 16 * codes.len() == rows * columns, 32 * scales.len() == rows * columns,
    ))]
    pub fn project_shared(
        a: &[Quad], a_scales: &[u16], b: &[Quad], b_scales: &[u16], d: &[Quad], d_scales: &[u16],
        codes: DisjointSlice<Quad, Grid>, scales: DisjointSlice<u8, Grid>, rows: u32, columns: u32, steps: u32,
        a_steps: u32, a_scale_steps: u32,
    ) {
        let _ = (launch, a, a_scales, b, b_scales, d, d_scales, codes, scales, rows, columns, steps, a_steps);
        let _ = a_scale_steps;
        panic!();
    }

    /// `rt_mhc_post_update_skip_h4b_kernel` (include/ds41_prefill_mhc_opt.cuh:881), in `kernels/streams`: both halves
    /// of a layer go into the streams, in place. Those of the experts lie in bands of `band` words with `stride` rows.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 640 * post.len(), attention.len() == 160 * post.len(), first_post.len() == post.len(),
        first_mix.len() == 4 * post.len(), mix.len() == 4 * post.len(), band >= 1, band <= 640,
    ))]
    pub fn update_twice(
        streams: DisjointSlice<u128, Grid>, attention: &[u128], first_post: &[f32], first_mix: &[f32],
        experts: &[u128], post: &[f32], mix: &[f32], band: u32, stride: u32,
    ) {
        let _ = (launch, streams, attention, first_post, first_mix, experts, post, mix, band, stride);
        panic!();
    }

    /// `rt_prefill_rope_tail64_bf16_kernel` (include/ds41_prefill_opt.cuh:2865), in `kernels/prefill`: turns the last 64
    /// numbers of each head by the row's position.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 8, 1), requires = (speeds.len() == 32))]
    pub fn turn_heads(
        x: DisjointSlice<u32, Grid>, positions: &[i32], speeds: &[f32], rows: u32, heads: u32, dim: u32,
    ) {
        let _ = (launch, x, positions, speeds, rows, heads, dim);
        panic!();
    }

    /// `lctx_pack_iq_bf16_to_mxf4_kernel` (include/ds41_csa2_longctx.cuh), in `kernels/attention`: the index's queries
    /// as e2m1 codes with four scales for each head. The port has a type of its own for a row of `packed`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        values.len() == 512 * packed.len(),
    ))]
    pub fn pack_queries(values: &[Quad], packed: DisjointSlice<[Quad; 136]>, rounded: DisjointSlice<Quad>) {
        let _ = (launch, values, packed, rounded);
        panic!();
    }

    /// `lctx_scale_index_weights_kernel` (include/ds41_csa2_longctx.cuh:785), in `kernels/attention`: rounds how much
    /// each head counts to bf16, and divides it by 64.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn scale_weights(weights: DisjointSlice<f32>) {
        let _ = (launch, weights);
        panic!();
    }

    /// `lctx_resolve_topk_phys_rows_kernel` (include/ds41_csa2_longctx.cuh:687), in `kernels/attention`: where the
    /// entries that a row has chosen are in memory, or -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        source < 4, slots.len() == top_counts.len(), tops.len() == 512 * top_counts.len(), entries.len() == tops.len(),
    ))]
    pub fn find_entries(
        tops: &[i32], top_counts: &[i32], slots: &[i32], pages: &[i32], entries: DisjointSlice<i32>, source: u32,
        pages_per_slot: u32,
    ) {
        let _ = (launch, tops, top_counts, slots, pages, entries, source, pages_per_slot);
        panic!();
    }
}
