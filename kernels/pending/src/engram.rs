//! For `mover/src/engram.rs`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::{Grid, Quad};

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

    /// `rt_engram_gate_add_prefill_kernel` (src/runtime/09_engram_csa2_kv.cuh:13), in `kernels/attention`: adds a
    /// row's Engram to its four streams, times a gate that comes from how well the two agree. `sources` has which row
    /// of `engram` a row gets, or is empty. Rows with a mark in `images` get nothing.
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
}
