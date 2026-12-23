//! For `mover/src/layers/mixes.rs`.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::Grid;

/// Makes the whole module: `cuda_module` doesn't see kernels that a macro inside of it makes.
macro_rules! projects {
    ($($name:ident $threads:literal),+) => {
        /// `rt_mhc_project_hilo_tc_split40_kernel<WARPS, true, false>` (include/ds41_mhc_split40.cuh:18), for up to 16
        /// rows for each of its `WARPS`. A block multiplies all rows by eight of the 24 columns, in one of the 40 parts
        /// of a row. C++ has the part in `blockIdx.z`. cuda-core can't launch what writes in three dimensions, so
        /// here it is in y.
        #[cuda_module]
        pub mod parts {
            use super::*;

            $(#[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                weights.len() == 122880, 8 * parts.len() == 3 * streams.len(),
            ))]
            pub fn $name(streams: &[u128], weights: &[u128], parts: DisjointSlice<f32, Grid>) {
                let _ = (launch, streams, weights, parts);
                panic!();
            })+
        }
    };
}
projects!(project_16 128, project_32 128, project_64 128, project_96 192, project_128 256);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_mhc_prefill_premix_kernel<false>` (include/ds41_mhc_prefill_premix.cuh:45): the input of a layer from the
    /// streams, in fp8 and if `whole` is 1 in bf16 too, and one over the root mean square of the streams.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scale.len(), weighed.len() == 4 * scale.len(), norm.len() == 640,
        input.len() == 640 * scale.len() * whole, codes.len() == 640 * scale.len(), scales.len() == 160 * scale.len(),
    ))]
    pub fn mix_and_quantize(
        streams: &[u128], weighed: &[f32], norm: &[u128], scale: DisjointSlice<f32>, input: DisjointSlice<u128>,
        codes: DisjointSlice<u64>, scales: DisjointSlice<u8>, epsilon: f32, whole: u32,
    ) {
        let _ = (launch, streams, weighed, norm, scale, input, codes, scales, epsilon, whole);
        panic!();
    }

    /// `rt_mhc_prefill_premix_kernel<true>`: the same from new streams, which it makes first from the old ones and the
    /// output of half a layer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * scale.len(), output.len() == 1280 * scale.len(), shares.len() == 4 * scale.len(),
        crossed.len() == 16 * scale.len(), weighed.len() == 4 * scale.len(), norm.len() == 640,
        next.len() == 2560 * scale.len(), input.len() == 640 * scale.len() * whole,
        codes.len() == 640 * scale.len(), scales.len() == 160 * scale.len(),
    ))]
    pub fn update_mix_quantize(
        streams: &[u128], output: &[u128], shares: &[f32], crossed: &[f32], weighed: &[f32], norm: &[u128],
        next: DisjointSlice<u128>, scale: DisjointSlice<f32>, input: DisjointSlice<u128>, codes: DisjointSlice<u64>,
        scales: DisjointSlice<u8>, epsilon: f32, whole: u32,
    ) {
        let _ = (launch, streams, output, shares, crossed, weighed, norm, next, scale, input, codes, scales);
        let _ = (epsilon, whole);
        panic!();
    }

    /// `rt_mhc_post_update_next_fused_p13e_kernel<false, true>` (include/ds41_prefill_mhc_opt.cuh:108): the same for up
    /// to 16 rows in each block, and it multiplies the new streams by `weights` too. That gives the 24 numbers from
    /// which the mixes after this half are made.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        streams.len() == 640 * shares.len(), output.len() == 320 * shares.len(), crossed.len() == 4 * shares.len(),
        weighed.len() == shares.len(), weights.len() == 122880, norm.len() == 640,
        next.len() == 640 * shares.len(), mixes.len() == 6 * shares.len(), input.len() == 160 * shares.len(),
        codes.len() == 160 * shares.len(), scales.len() == 40 * shares.len(),
    ))]
    pub fn update_mix_project(
        streams: &[u128], output: &[u128], shares: &[f32], crossed: &[f32], weighed: &[f32], weights: &[u128],
        norm: &[u128], next: DisjointSlice<u128>, mixes: DisjointSlice<f32>, input: DisjointSlice<u128>,
        codes: DisjointSlice<u64>, scales: DisjointSlice<u8>, epsilon: f32,
    ) {
        let _ = (launch, streams, output, shares, crossed, weighed, weights, norm, next, mixes, input, codes);
        let _ = (scales, epsilon);
        panic!();
    }
}
