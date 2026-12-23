//! For `mover/src/engram.rs`.

use cuda_core::DeviceCopy;
use cuda_device::atomic::SystemAtomicU32;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::{Grid, Quad};

/// The heads of the rows of a matrix: `ew::PfSpan` (include/ds41_early_work.hpp:156), without its pointer.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Heads {
    pub rows: u32,
    /// How far apart the rows are, and how much of each is a head, in bytes.
    pub stride: u32,
    pub head: u32,
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_act_quant_mxfp8_bf16_kernel<false>` (include/ds41_tap_quant.cuh:6), in `kernels/head`: rows in fp8, with a
    /// scale for each 32 numbers.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == codes.len(), codes.len() == 8 * scales.len(),
    ))]
    pub fn quantize_rows(x: &[u64], codes: DisjointSlice<u32>, scales: DisjointSlice<u8>) {
        let _ = (launch, x, codes, scales);
        panic!();
    }

    /// `rt_engram_gather_quant_mxfp8_kernel` (include/ds41_engram_dedup.hpp:196), in `kernels/streams`: the same for
    /// the rows `which` of `x`, which have `groups` scales each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (codes.len() == 8 * scales.len()))]
    pub fn gather_coded(
        x: &[u64], which: &[u32], codes: DisjointSlice<u32>, scales: DisjointSlice<u8>, groups: u32,
    ) {
        let _ = (launch, x, which, codes, scales, groups);
        panic!();
    }

    /// `rt_engram_gate_add_fast_kernel<true>` (include/ds41_engram_gate.cuh), in `kernels/streams`: adds a row's Engram
    /// to its four streams, times a gate that comes from how well the two agree. `products` are those of the weights.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (streams.len() == 20480 * rows))]
    pub fn add_engram_by_products(
        streams: DisjointSlice<u16, Grid>, engram: &[u16], products: &[f32], rows: u32, epsilon: f32,
        sources: &[u32], images: &[u8],
    ) {
        let _ = (launch, streams, engram, products, rows, epsilon, sources, images);
        panic!();
    }

    /// `rt_engram_gate_add_prefill_kernel` (src/runtime/09_engram_csa2_kv.cuh:13), in `kernels/attention`: the same
    /// with the weights themselves. `sources` has which row of `engram` a row gets, or is empty. Rows with a mark in
    /// `images` get nothing.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (streams.len() == 2560 * rows))]
    pub fn add_engram(
        streams: DisjointSlice<Quad, Grid>, engram: &[Quad], query: &[Quad], key: &[Quad], rows: u32, epsilon: f32,
        sources: &[u32], images: &[u8],
    ) {
        let _ = (launch, streams, engram, query, key, rows, epsilon, sources, images);
        panic!();
    }

    /// `rt_early_l2_prefetch_kernel` (src/runtime/37_early_work.cuh:28), in `kernels/streams`: asks the L2 cache for
    /// the heads of the rows of up to three matrices, until the host's word has come to `mine`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (stop.len() == 1))]
    pub fn prefetch_early(
        first: &[u8], second: &[u8], third: &[u8], heads: [Heads; 3], stop: &[SystemAtomicU32], mine: u32,
    ) {
        let _ = (launch, first, second, third, heads, stop, mine);
        panic!();
    }
}
