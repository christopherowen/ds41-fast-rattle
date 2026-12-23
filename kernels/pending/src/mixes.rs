//! For `mover/src/layers/mixes.rs`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::Grid;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_mhc_project_smallm_bf16_kernel` (src/runtime/05_embed_mhc.cuh:111), which is `project_narrow` in
    /// `kernels/streams` when that is merged: a block multiplies up to eight rows by one of the 24 columns.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scales.len(), weights.len() == 61440, mixes.len() == 24 * scales.len(),
    ))]
    pub fn project_narrow(streams: &[u128], weights: &[u128], scales: &[f32], mixes: DisjointSlice<f32, Grid>) {
        let _ = (launch, streams, weights, scales, mixes);
        panic!();
    }
}
