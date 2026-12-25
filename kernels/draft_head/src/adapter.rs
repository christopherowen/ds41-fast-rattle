//! The adapter that weighs a draft's candidates anew by the hidden state (include/ds41_dspark_b2_adapter.hpp of
//! ds41-fast, at the commit in upstreams.json).

use crate::values::of_bf16;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::{Grid, put};

/// Values of a hidden state, and of what the adapter makes of it.
const HIDDEN: usize = 5120;
const CONTEXT: usize = 16;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `project` (:234): the tanh of a hidden state times the adapter's sixteen rows. A block takes a row of the matrix
    /// and a hidden state.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        matrix.len() <= 5120 * grid.x, hidden.len() <= 5120 * grid.y,
    ))]
    pub fn context_of(matrix: &[u16], hidden: &[u16], mut out: DisjointSlice<f32, Grid>) {
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (column, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        let thread = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut at = thread;
        while at < HIDDEN {
            let weight = f32::from_bits((matrix[column * HIDDEN + at] as u32) << 16);
            sum = of_bf16(hidden[row * HIDDEN + at]).mul_add(weight, sum);
            at += 256;
        }
        let mut apart = 16;
        while apart > 0 {
            sum += warp::shuffle_down_f32(sum, apart);
            apart >>= 1;
        }
        if thread % 32 == 0 {
            unsafe { SUMS[thread / 32] = sum };
        }
        thread::sync_threads();
        if thread < 32 {
            let mut sum = if thread < 8 { unsafe { SUMS[thread] } } else { 0.0 };
            let mut apart = 4;
            while apart > 0 {
                sum += warp::shuffle_down_f32(sum, apart);
                apart >>= 1;
            }
            if thread == 0 {
                put!(out, row * CONTEXT + column, sum.tanh());
            }
        }
    }
}
