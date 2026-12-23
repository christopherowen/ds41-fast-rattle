//! Puts the ranks' parts of a gathered matrix next to each other. The lines are those of ds41-fast's
//! include/ds41_sharded_reads.cuh. Its launches give up to 48 blocks a chunk of 8 bf16 for each thread, and all widths are
//! multiples of 8, so these kernels have only its path for whole chunks.

use crate::span::{Sink, Span};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::Quad;

#[cuda_module]
mod kernels {
    use super::*;

    /// `rt_unpack_rowshard_bf16` (line 545): `gathered` has `rows` rows of `width` chunks from each rank in turn, and
    /// `out` gets rows with the four parts side by side.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        gathered.len() == 4 * rows * width, out.len() == 4 * rows * width,
    ))]
    pub fn join_rows(gathered: &[Quad], mut out: DisjointSlice<Quad>, rows: u32, width: u32) {
        let _ = launch;
        let (gathered, out) = (Span::of(gathered), Sink::of(&mut out));
        deal!(i in 0, (4 * rows * width) as usize => {
            let at = i as u32;
            let (row, rest) = (at / (4 * width), at % (4 * width));
            let (rank, column) = (rest / width, rest % width);
            out.put(i, gathered.get(((rank * rows + row) * width + column) as usize));
        });
    }

    /// `rt_unpack_qkv_ag_bf16` (line 468): each rank gathered `rows` rows of `q_width` chunks and then as many of
    /// `kv_width`. `q` and `kv` get rows with the four parts side by side.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        q.len() == 4 * rows * q_width, kv.len() == 4 * rows * kv_width, gathered.len() == q.len() + kv.len(),
    ))]
    pub fn join_q_and_kv(
        gathered: &[Quad], mut q: DisjointSlice<Quad>, mut kv: DisjointSlice<Quad>, rows: u32, q_width: u32, kv_width: u32,
    ) {
        let _ = launch;
        let (gathered, q, kv) = (Span::of(gathered), Sink::of(&mut q), Sink::of(&mut kv));
        let (q_part, kv_part) = (rows * q_width, rows * kv_width);
        let part = q_part + kv_part;
        deal!(i in 0, (4 * part) as usize => {
            let at = i as u32;
            if at < 4 * q_part {
                let (rank, rest) = (at / q_part, at % q_part);
                let (row, column) = (rest / q_width, rest % q_width);
                let it = gathered.get((rank * part + rest) as usize);
                q.put(((row * 4 + rank) * q_width + column) as usize, it);
            } else {
                let at = at - 4 * q_part;
                let (rank, rest) = (at / kv_part, at % kv_part);
                let (row, column) = (rest / kv_width, rest % kv_width);
                let it = gathered.get((rank * part + q_part + rest) as usize);
                kv.put(((row * 4 + rank) * kv_width + column) as usize, it);
            }
        });
    }
}
