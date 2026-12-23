//! Kernels of one thread that note when something happened, or how it went.

use crate::span::Word;
use crate::state::{Control, State, op};
use cuda_device::atomic::AtomicOrdering::*;
use cuda_device::{DisjointSlice, cuda_module, debug, kernel, launch_bounds, launch_contract};
use ds41_common::put;

/// The marks of a layer that `mark_norm` writes, `Mark` (include/ds41_decode_ar_overlap.hpp:33), and how many there
/// are.
const DONE: usize = 1;
const NORM: usize = 2;
const POLL: usize = 18;
const MARKS: usize = 19;

/// How far the tokens of an image are that the first rank sends to the others, `VisionRxCompletion`
/// (include/ds41_vision_inject.hpp:244).
#[repr(C, align(16))]
pub struct Receipt {
    expected: Word<u32>,
    completed: Word<u32>,
    status: Word<u32>,
    unused: Word<u32>,
}

const PENDING: u32 = 0;
const FINE: u32 = 1;
const FAILED: u32 = 2;

impl Receipt {
    #[inline(always)]
    fn note(&self, expected: u32, completed: u32, status: u32) {
        self.expected.set(expected);
        self.completed.set(completed);
        self.status.set(status);
        self.unused.set(0);
    }
}

/// When the last wait began and ended, if it was for the last collective and waits note their times. And what it was.
#[inline(always)]
fn last_wait(state: &State) -> Option<(u64, u64, u32)> {
    let seq = state.wait_seq.get();
    if state.failed.get() != 0 || state.profile.get() == 0 || seq != state.seq.get() {
        return None;
    }
    Some((state.wait_begin.get(), state.wait_end.get(), state.op[state.slot_of(seq)].get()))
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `mark_kernel` (include/ds41_decode_ar_overlap.hpp:169): notes the time, and `flags` if there is a `path`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (stamp.len() == 1))]
    pub fn mark(mut stamp: DisjointSlice<u64>, mut path: DisjointSlice<u64>, flags: u32) {
        let _ = launch;
        put!(stamp, 0, debug::globaltimer());
        if path.len() > 0 {
            put!(path, 0, flags as u64);
        }
    }

    /// `qkv_norm_done_kernel` (include/ds41_decode_ar_overlap.hpp:175): notes the time in the marks of a layer, and
    /// when the wait for the gathered queries, keys and values began and ended.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        row.len() == 19, state.len() == 1,
    ))]
    pub fn mark_norm(mut row: DisjointSlice<u64>, state: &[State]) {
        let _ = launch;
        const { assert!(MARKS == 19) };
        put!(row, NORM, debug::globaltimer());
        let (begin, end) = match last_wait(&state[0]) {
            Some((begin, end, op::GATHER_BF16)) => (begin, end),
            _ => (0, 0),
        };
        put!(row, POLL, begin);
        put!(row, DONE, end);
    }

    /// `end_kernel` (include/ds41_decode_ar_overlap.hpp:185): notes the time, when the last wait began and ended, and
    /// what it was for.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        stamp.len() == 1, times.len() == 3, state.len() == 1,
    ))]
    pub fn mark_end(mut stamp: DisjointSlice<u64>, mut times: DisjointSlice<u64>, state: &[State]) {
        let _ = launch;
        put!(stamp, 0, debug::globaltimer());
        let (begin, end, op) = last_wait(&state[0]).unwrap_or((0, 0, 0));
        put!(times, 0, begin);
        put!(times, 1, end);
        put!(times, 2, op as u64);
    }

    /// `ds41_vision_rx_begin_kernel` (include/ds41_vision_roce_bcast.hpp:296): the tokens of image `expected` are on
    /// their way.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (receipt.len() == 1))]
    pub fn begin_image(receipt: &[Receipt], expected: u32) {
        let _ = launch;
        receipt[0].note(expected, 0, PENDING);
    }

    /// `ds41_vision_rx_commit_kernel` (include/ds41_vision_roce_bcast.hpp:310): the tokens of image `expected` are
    /// there, unless the ring failed.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        control.len() == 1, state.len() == 1, receipt.len() == 1,
    ))]
    pub fn end_image(control: &[Control], state: &[State], receipt: &[Receipt], expected: u32) {
        let _ = launch;
        let fine = expected != 0 && state[0].failed.get() == 0 && control[0].fault.load(Acquire) == 0;
        receipt[0].note(expected, if fine { expected } else { 0 }, if fine { FINE } else { FAILED });
    }
}
