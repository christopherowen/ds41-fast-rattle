//! Work that a step starts ahead of the one that needs it, and the notes of when a stage began.
//!
//! The paths and lines are those of ds41-fast.

use ds41_ring::state::prefetch;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, debug, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, put};

/// The rows of the draft's window that a step may have staged, the entries of a ring, and the words of an entry.
const STAGED: usize = 64;
const RING: usize = 128;
const WORDS: usize = 128;

/// Which staged rows the model has accepted, and where they go. `ew::CommitRows` (include/ds41_early_work.hpp:135).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Accepted {
    pub count: u32,
    pub row: [u32; STAGED],
    pub slot: [u32; STAGED],
    /// The row's position in its ring.
    pub at: [u32; STAGED],
}

#[cuda_module]
pub mod commit_staged {
    use super::*;

    /// `rt_dspark_commit_staged_kernel` (src/runtime/37_early_work.cuh:10): copies the accepted rows of the draft's
    /// three layers into the rings. The host names each entry of a ring once at most.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    // No grid in the contract for the rows: a field of `rows` says how many there are, and `requires` takes only numbers.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        staged.len() == 24576, 3 <= grid.y,
    ))]
    pub fn commit_staged(
        rows: Accepted, staged: &[u64], mut first: DisjointSlice<u64, Grid>, mut second: DisjointSlice<u64, Grid>,
        mut third: DisjointSlice<u64, Grid>,
    ) {
        let _ = launch;
        let (i, layer) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        if i >= rows.count as usize {
            return;
        }
        // An index that isn't known here would copy all of `rows` to the thread's own memory first.
        let (mut row, mut slot, mut at) = (0, 0, 0);
        #[unroll]
        for k in 0..STAGED {
            if k == i {
                (row, slot, at) = (rows.row[k] as usize, rows.slot[k] as usize, rows.at[k] as usize);
            }
        }
        let thread = thread::threadIdx_x() as usize;
        let value = staged[(layer * STAGED + row) * WORDS + thread];
        let to = (slot * RING + at) * WORDS + thread;
        match layer {
            0 => put!(first, to, value),
            1 => put!(second, to, value),
            _ => put!(third, to, value),
        }
    }
}

/// The heads of the rows of a matrix: `ew::PfSpan` (include/ds41_early_work.hpp:156).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Heads {
    pub rows: u32,
    /// How far apart the rows are, and how much of each is a head, in bytes.
    pub stride: u32,
    pub head: u32,
}

#[cuda_module]
pub mod prefetch_early {
    use super::*;

    /// `rt_early_l2_prefetch_kernel` (src/runtime/37_early_work.cuh:32): asks the L2 cache for the heads of the rows of
    /// up to three matrices. Meanwhile the first thread watches the host's word, and stops the others once that has
    /// come to `mine`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (stop.len() == 1))]
    pub fn prefetch_early(
        first: &[u8], second: &[u8], third: &[u8], heads: [Heads; 3], stop: &[SystemAtomicU32], mine: u32,
    ) {
        static mut STOPPED: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        static mut DONE: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        const ASKING: u32 = 256 - 32;
        let _ = launch;
        let thread = thread::threadIdx_x();
        let (stopped, done) = unsafe { (&STOPPED[0], &DONE[0]) };
        if thread == 0 {
            stopped.store(0, Relaxed);
            done.store(0, Relaxed);
        }
        thread::sync_threads();
        if thread < 32 {
            if thread == 0 {
                while done.fetch_add(0, Relaxed) < ASKING / 32 {
                    if stop[0].load(Relaxed).wrapping_sub(mine) as i32 >= 0 {
                        stopped.store(1, Relaxed);
                        break;
                    }
                }
            }
            return;
        }
        let mut which = 0;
        'all: while which < 3 {
            let (from, it) = (if which == 0 { first } else if which == 1 { second } else { third }, heads[which]);
            which += 1;
            if from.len() == 0 {
                continue;
            }
            let each = it.head.div_ceil(128);
            let mut line = thread - 32;
            while line < it.rows * each {
                if stopped.load(Relaxed) != 0 {
                    break 'all;
                }
                prefetch(&from[(line / each) as usize * it.stride as usize + (line % each) as usize * 128]);
                line += ASKING;
            }
        }
        warp::sync_mask(u32::MAX);
        if thread % 32 == 0 {
            done.fetch_add(1, Relaxed);
        }
    }
}

#[cuda_module]
pub mod stamp {
    use super::*;

    /// `stamp_kernel` (include/ds41_decode_stage_telemetry.hpp:11): notes the time in nanoseconds.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (time.len() == 1))]
    pub fn stamp(mut time: DisjointSlice<u64>) {
        let _ = launch;
        put!(time, 0, debug::globaltimer());
    }
}
