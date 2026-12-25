//! What a draft with a fork needs before a verify pass: the fork's rows see the main draft's pages up to where the two
//! part. The lines are those of src/runtime/18_dspark_kernels.cuh in ds41-fast.

use cuda_core::DeviceCopy;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread};
use ds41_common::put;

/// `DecodeMetaForkPod`: which slots the forks have, and how far each follows the main draft.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Forks {
    pub count: i32,
    pub slot: i32,
    pub first: i32,
    pub slots: [i32; 4],
    pub shared: [i32; 4],
    pub others: [i32; 5],
}

/// Copies `$words` words of an entry from one page to another, if the pool has both.
macro_rules! copy_part {
    ($pool:ident, $page:expr, $from:ident, $to:ident, $lanes:expr, $lane:ident, $word:expr) => {
        if $lane < $lanes && $from < $pool.len() / $page && $to < $pool.len() / $page {
            let word: usize = $word;
            let value = unsafe { *$pool.get_unchecked_mut($from * $page + word) };
            put!($pool, $to * $page + word, value);
        }
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_fork_fix_pair_kernel` (:1097): the first row of a fork finds its other half in the main draft's row at the
    /// place where the two part.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        positions.len() == slots.len(), pairs.len() == slots.len(),
    ))]
    pub fn pair_forks(forks: &[Forks], slots: &[i32], positions: &[i32], mut pairs: DisjointSlice<i32>) {
        let _ = launch;
        let row = thread::threadIdx_x() as usize;
        if forks.is_empty() || thread::blockIdx_x() != 0 || row >= slots.len() || positions[row] & 1 != 1 {
            return;
        }
        let forks = &forks[0];
        let mut fork = 0usize;
        while fork < 4 && (fork as i32) < forks.count {
            if slots[row] == forks.slots[fork] && positions[row] == forks.first + forks.shared[fork] + 1 {
                put!(pairs, row, forks.shared[fork]);
                break;
            }
            fork += 1;
        }
    }

    /// `rt_fork_sync_prefix_comp_kv_kernel` (:1142): copies the compressed entries that a fork shares with the main
    /// draft to the fork's pages. A block has one entry. `tables` has the pages of each slot for each of the four
    /// sources, and an empty pool stands for a null pointer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract: a block has one entry after that of the forks, and only the launch says how many.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (ratio > 0, source < 4))]
    pub fn share_entries(
        forks: &[Forks], tables: &[i32], mut key: DisjointSlice<u32>, mut fp4: DisjointSlice<u32>,
        mut wide: DisjointSlice<u32>, mut index: DisjointSlice<u32>, source: u32, ratio: u32, pages: u32,
    ) {
        let _ = launch;
        if forks.is_empty() || ratio == 0 {
            return;
        }
        let forks = &forks[0];
        let lane = thread::threadIdx_x() as usize;
        let entry = (forks.first / ratio as i32 + thread::blockIdx_x() as i32) as u32;
        let (page, place) = (entry / 64, (entry % 64) as usize);
        if page >= pages {
            return;
        }
        let table = |slot: i32| ((slot as u32 * 4 + source) * pages + page) as usize;
        let mut fork = 0usize;
        while fork < 4 && (fork as i32) < forks.count {
            let end = (forks.first + forks.shared[fork] + 1) / ratio as i32;
            if (entry as i32) < end {
                let (from, to) = (tables[table(forks.slot)], tables[table(forks.slots[fork])]);
                if from >= 0 && to >= 0 && from != to {
                    let (from, to) = (from as usize, to as usize);
                    copy_part!(key, 16384, from, to, 256, lane, place * 256 + lane);
                    copy_part!(fp4, 4608, from, to, 72, lane, place * 72 + lane);
                    copy_part!(wide, 4096, from, to, 64, lane, place * 64 + lane);
                    let quad = if lane < 16 { place * 16 + lane } else { 1024 + place };
                    copy_part!(index, 1088, from, to, 17, lane, quad);
                }
            }
            fork += 1;
        }
    }
}
