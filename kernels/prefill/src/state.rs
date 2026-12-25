//! Kernels around the state of a chunk: sums that show whether a buffer changed, the rows of one rank, and lines of the
//! cache that nothing reads again.

use crate::unknown;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU64};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, verify};

/// A line of the L2 cache.
#[repr(C, align(128))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Line(pub [u8; 128]);

/// The hash of a word and its place that both sums add up.
#[inline(always)]
pub fn hash(place: u64, word: u32) -> u64 {
    let x = place.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ word as u64;
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_prefill_slice_sum_kernel` (src/runtime/27b_prefill_slice.cuh:17): adds the hashes of all words to `sum`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        sum.len() == 1, blocks == grid.x, blocks == grid.x,
    ))]
    #[verify(no_oob_idx(words, sum))]
    pub fn sum_words(words: &[u32], sum: &[DeviceAtomicU64], salt: u64, blocks: u32) {
        let _ = launch;
        let mut all = 0u64;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < words.len() {
            all = all.wrapping_add(hash((at as u64).wrapping_add(salt), words[at]));
            at += blocks as usize * 256;
        }
        sum[0].fetch_add(all, Relaxed);
    }

    /// `rt_prefill_slice_page_sum_kernel` (src/runtime/27b_prefill_slice.cuh:30): the same for the pages in `table`,
    /// each of `page` words of `pool`. A page that isn't there counts as ones.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        sum.len() == 1, blocks == grid.x, blocks == grid.x,
    ))]
    #[verify(no_oob_idx(sum))]
    pub fn sum_pages(pool: &[u32], table: &[i32], sum: &[DeviceAtomicU64], page: u32, salt: u64, blocks: u32) {
        let _ = launch;
        let mut all = 0u64;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < table.len() * page as usize {
            let its = table[at / page as usize];
            let word = if its < 0 { u32::MAX } else { pool[its as usize * page as usize + at % page as usize] };
            all = all.wrapping_add(hash((at as u64).wrapping_add(salt), word));
            at += blocks as usize * 256;
        }
        sum[0].fetch_add(all, Relaxed);
    }

    /// `p15o_idx_strided_gather_meta_kernel` (include/ds41_prefill_discard_stride.cuh:589): the positions and slots of
    /// the rows that a rank has, if the rows are dealt to `ranks` in turn. Either may be empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        my_positions.len() <= 256 * grid.x, my_slots.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(my_positions, my_slots), disjoint_writes(my_positions, my_slots))]
    pub fn take_positions(
        positions: &[u32], slots: &[u32], my_positions: &mut [u32], my_slots: &mut [u32], rank: u32, ranks: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let from = unknown((at as u32).wrapping_mul(ranks).wrapping_add(rank)) as usize;
        if at < my_positions.len() {
            my_positions[at] = positions[from];
        }
        if at < my_slots.len() {
            my_slots[at] = slots[from];
        }
    }

    /// `p15o_discard_l2_range_kernel` (include/ds41_prefill_discard_stride.cuh:133): says of whole lines that nothing
    /// reads them before they are written, so that the L2 cache needn't write them to memory. Their contents are
    /// undefined after it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        blocks == grid.x, blocks == grid.x,
    ))]
    pub fn drop_lines(mut lines: DisjointSlice<Line>, blocks: u32) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < lines.len() {
            let line = unsafe { lines.get_unchecked_mut(at) } as *mut Line as u64;
            unsafe { ptx_asm!("discard.global.L2 [%0], 128;", in("l") line, clobber("memory")) };
            at += blocks as usize * 256;
        }
    }
}
