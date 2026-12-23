//! For `mover/src/engram.rs`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};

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
}
