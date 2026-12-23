//! For `mover/src/weights.rs`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `g16_build_kernel` (src/runtime/16b_lm_head_g16.cuh:562), which is `pack_head` in `kernels/head` when that is
    /// merged.
    #[kernel(launch_context = launch)]
    #[launch_bounds(160)]
    #[launch_contract(domain = 1, coordinates = u32, block = (160, 1, 1), requires = (
        weights.len() == 5120 * bounds.len(), coarse.len() == 1440 * bounds.len(), rest.len() == 1440 * bounds.len(),
        finer.len() == bounds.len(),
    ))]
    pub fn pack_head(
        weights: &[u16], coarse: DisjointSlice<u16>, rest: DisjointSlice<u16>, bounds: DisjointSlice<f32>,
        finer: DisjointSlice<f32>,
    ) {
        let _ = (launch, weights, coarse, rest, bounds, finer);
        panic!();
    }
}
