//! Products of rows in fp8 with a matrix in fp8. They are in `kernels/moe/src/coded.rs`, which has a module for each,
//! with the same names.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::Grid;

/// Makes the whole module: `cuda_module` doesn't see kernels that a macro inside of it makes.
macro_rules! products {
    ($module:ident: $($name:ident $threads:literal $out:ty),+) => {
        /// `m` rows of `k` numbers times `n` columns of `w` from `w_row` on, whose rows have `w_columns` numbers. The
        /// name has how many rows and columns of the result a block makes.
        #[cuda_module]
        pub mod $module {
            use super::*;

            $(#[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), w.len() == 64 * w_scale.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w: &[u128], w_scale: &[u8], y: DisjointSlice<$out, Grid>, m: u32, n: u32,
                k: u32, w_row: u32, w_column: u32, w_columns: u32, x_stride: u32, x_group: u32, y_stride: u32,
                y_group: u32, w_group: u32,
            ) {
                let _ = (launch, x, x_scale, w, w_scale, y, m, n, k, w_row, w_column, w_columns, x_stride);
                let _ = (x_group, y_stride, y_group, w_group);
                panic!();
            })+
        }
    };
}
// `rt_linear_mxfp8_tc_decode_kernel` (src/runtime/07_linear_mxfp8.cuh:404), and `rt_linear_mxfp8_mma_tiled_kernel` for
// prompts.
products!(few: decode_16x32_bf16 128 u32, decode_32x32_bf16 256 u32, decode_64x32_bf16 512 u32,
          decode_96x32_bf16 384 u32);
products!(tiles: coded_64x64_bf16 256 u128, coded_128x128_bf16 256 u128);
