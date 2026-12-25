//! Copies of the rows that the drafter's last layer still needs. Values are copied as integers. The lines are those of
//! src/runtime/18_dspark_kernels.cuh in ds41-fast.

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread};
use ds41_common::{Grid, Quad, put};

/// Where row `row` of the first `kept` rows of each draft comes from. A draft has `length` rows.
#[inline(always)]
fn source(row: usize, kept: u32, length: u32) -> usize {
    let (draft, step) = (row as u32 / kept, row as u32 % kept);
    (draft * length + step) as usize
}

/// Copies one row of `$width` elements, which the threads of `$blocks` blocks take in turns.
macro_rules! copy_row {
    ($at:ident, $stride:ident, $from:ident, $source:ident, $to:ident, $row:ident, $width:expr) => {{
        let width: usize = $width;
        let mut at = $at;
        while at < width {
            put!($to, $row * width + at, $from[$source * width + at]);
            at += $stride;
        }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_dspark_compact_mtp2_h4_meta_kernel` (:704): the streams, their norms and the positions.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all of it is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        kept > 0, kept <= length, positions.len() == norms.len(), kept_streams.len() == 2560 * kept_norms.len(),
        kept_positions.len() == kept_norms.len(), streams.len() == 2560 * norms.len(), kept_norms.len() <= grid.y,
    ))]
    pub fn keep_streams(
        streams: &[Quad], norms: &[f32], positions: &[i32], mut kept_streams: DisjointSlice<Quad, Grid>,
        mut kept_norms: DisjointSlice<f32, Grid>, mut kept_positions: DisjointSlice<i32, Grid>, length: u32, kept: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        if row >= kept_norms.len() || kept == 0 {
            return;
        }
        let from = source(row, kept, length);
        let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        let stride = thread::gridDim_x() as usize * 256;
        if at == 0 {
            put!(kept_norms, row, norms[from]);
            put!(kept_positions, row, positions[from]);
        }
        copy_row!(at, stride, streams, from, kept_streams, row, 2560);
    }

    /// `rt_dspark_compact_mtp2_rows_bf16_kernel` (:733): rows of `width` times 16 bytes.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all of it is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        kept > 0, kept <= length, rows.len() == length * drafts * width, kept_rows.len() == kept * drafts * width,
        drafts * kept <= grid.y,
    ))]
    pub fn keep_rows(
        rows: &[Quad], mut kept_rows: DisjointSlice<Quad, Grid>, drafts: u32, length: u32, kept: u32, width: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        if row >= (drafts * kept) as usize || kept == 0 {
            return;
        }
        let from = source(row, kept, length);
        let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        let stride = thread::gridDim_x() as usize * 256;
        copy_row!(at, stride, rows, from, kept_rows, row, width as usize);
    }

    /// `rt_dspark_compact_mtp2_act_fp8_kernel` (:754): the codes of the states and their scales.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all of it is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        kept > 0, kept <= length, scales.len() == 160 * length * drafts, kept_scales.len() == 160 * kept * drafts,
        2 * codes.len() == 4 * scales.len(), 2 * kept_codes.len() == 4 * kept_scales.len(), drafts * kept <= grid.y,
    ))]
    pub fn keep_codes(
        codes: &[Quad], scales: &[u8], mut kept_codes: DisjointSlice<Quad, Grid>,
        mut kept_scales: DisjointSlice<u8, Grid>, drafts: u32, length: u32, kept: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        if row >= (drafts * kept) as usize || kept == 0 {
            return;
        }
        let from = source(row, kept, length);
        let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        let stride = thread::gridDim_x() as usize * 256;
        copy_row!(at, stride, codes, from, kept_codes, row, 320);
        copy_row!(at, stride, scales, from, kept_scales, row, 160);
    }

    /// `rt_dspark_gather_bk_hidden_kernel` (:958): the first `kept` rows of each draft from the draft `first` on, for
    /// the head.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        kept > 0, kept_rows.len() == 5120 * kept * drafts, rows.len() >= 5120 * length * (first + drafts), 20 <= grid.x,
        drafts * kept <= grid.y,
    ))]
    pub fn gather_rows(
        rows: &[u16], mut kept_rows: DisjointSlice<u16, Grid>, first: u32, drafts: u32, length: u32, kept: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        if row >= (drafts * kept) as usize || at >= 5120 || kept == 0 {
            return;
        }
        let from = source(row, kept, length) + (first * length) as usize;
        put!(kept_rows, row * 5120 + at, rows[from * 5120 + at]);
    }
}
