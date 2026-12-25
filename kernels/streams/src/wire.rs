//! How results go right into the ring's send buffer, from where the network card takes them: all at once, or in waves
//! of 1280 columns, for each of which the last block rings. The control block and the GPU's state are those of the
//! ring's kernels, `kernels/ring/src/state.rs`.

use ds41_ring::state::{Control, Send, Slab, State, TOOK_TOO_LONG, reached, sleep};
use ds41_ring::span::{Sink, Word};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::{fence, thread, warp};
use ds41_common::HIDDEN;

/// The columns of a wave.
const WAVE: usize = HIDDEN / 4;

/// How often a wait for a free send buffer looks.
const SPINS: u32 = 20_000_000;

/// `WormholeSharedWaveSync` (include/ds41_wormhole_roce.hpp:400): counters for the waves of a decode step.
#[repr(C, align(64))]
pub struct Waves {
    others: [DeviceAtomicU32; 16],
    /// The blocks that have written what they have of a wave, of all waves, and of the first projections.
    pub done: [DeviceAtomicU32; 4],
    pub all_done: DeviceAtomicU32,
    pub projected: DeviceAtomicU32,
    more: [DeviceAtomicU32; 2],
}

const _: () = assert!(size_of::<Waves>() == 128 && core::mem::offset_of!(Waves, done) == 64);

/// Whether this comes last of `all`. The counter then starts again.
#[inline(always)]
pub fn last_of(count: &DeviceAtomicU32, all: u32) -> bool {
    let last = count.fetch_add(1, AcqRel) + 1 == all;
    if last {
        count.store(0, Relaxed);
    }
    last
}

/// The blocks of the launch.
#[inline(always)]
pub fn all_blocks() -> u32 {
    thread::gridDim_x() * thread::gridDim_y() * thread::gridDim_z()
}

/// A word of the state as an atomic one.
#[inline(always)]
fn atomic(word: &Word<u32>) -> &DeviceAtomicU32 {
    // SAFETY: both are a plain word in memory, which may change at any time.
    unsafe { &*(word as *const Word<u32>).cast() }
}

#[inline(always)]
fn atomic_long(word: &Word<u64>) -> &DeviceAtomicU64 {
    // SAFETY: as above.
    unsafe { &*(word as *const Word<u64>).cast() }
}

/// Waits until the card has read what the slot of `next` last sent, in the first warp of any block. One block asks the
/// control block, which is in the CPU's memory, and the others ask the state. Only lane 0 knows of it for sure, so that a
/// barrier must come before other lanes write.
/// `ds41_ring_wait_send_credit_multi_cta_warp_device` (include/ds41_gpu_direct_ring.hpp:2424).
#[inline(always)]
pub fn wait_for_shared_credit(control: &Control, state: &State, next: u64) -> bool {
    let (failed, credit) = (atomic(&state.failed), atomic_long(&state.credit_seq));
    let claim = atomic_long(&state.credit_claim);
    let lane = warp::lane_id();
    // 0: failed, 1: free, 2: this block asks, 3: another one does.
    let mut now = 0;
    if lane == 0 && failed.load(Acquire) == 0 {
        if reached(credit.load(Acquire), next) {
            now = (failed.load(Acquire) == 0) as u32;
        } else {
            now = 3;
            let mut seen = claim.load(Acquire);
            while !reached(seen, next) {
                match claim.compare_exchange(seen, next, Relaxed, Relaxed) {
                    Ok(_) => {
                        now = 2;
                        break;
                    }
                    Err(other) => seen = other,
                }
            }
        }
    }
    now = warp::shuffle(now, 0);
    if now < 2 {
        return now == 1;
    }
    if now == 2 {
        let ok = state.wait_for_credit(control, next, SPINS);
        if lane == 0 {
            if ok {
                credit.store(next, Release);
            } else {
                failed.store(1, Release);
            }
        }
        return ok;
    }
    let mut ok = 0;
    if lane == 0 {
        let (mut ns, mut turn, mut late) = (16, 0, false);
        while !reached(credit.load(Acquire), next) {
            if failed.load(Acquire) != 0 {
                break;
            }
            turn += 1;
            if turn >= SPINS {
                control.fail(TOOK_TOO_LONG);
                failed.store(1, Release);
                late = true;
                break;
            }
            sleep(ns);
            if ns < 256 {
                ns *= 2;
            }
        }
        ok = (!late && failed.load(Acquire) == 0) as u32;
    }
    warp::shuffle(ok, 0) != 0
}

/// Where results go, and what to ask of the ring. `WormholeEpilogueSink` (include/ds41_wormhole_roce.hpp:423).
#[derive(Clone, Copy)]
pub struct Wire<'a> {
    pub control: &'a Control,
    pub state: &'a State,
    pub waves: &'a Waves,
    pub slab: Slab<'a>,
    pub op: u32,
    pub flags: u32,
    /// All at once, and not in waves.
    pub whole: bool,
    /// Each wave has the columns of one rank after those of another.
    pub by_rank: bool,
    /// The blocks' first index is that of the rows.
    pub rows_first: bool,
    pub rows: usize,
    pub width: usize,
}

impl Wire<'_> {
    /// Where the results go if they go all at once: into the buffer of the next collective.
    #[inline(always)]
    pub fn next_buffer(&self) -> Sink<u32> {
        let slot = self.state.slot_of(self.state.seq.get().wrapping_add(1));
        self.slab.at(self.state.send[slot].get()).cast()
    }

    /// Where they go in waves: into the buffer of the collective that has begun.
    #[inline(always)]
    pub fn buffer(&self) -> Sink<u32> {
        self.slab.at(self.state.send[self.state.wave_slot.get() as usize].get()).cast()
    }

    /// Where an element goes in waves. `wormhole_tx_index_low_m` and `wormhole_tx_index_high_m`
    /// (include/ds41_wormhole_roce.hpp:243).
    #[inline(always)]
    pub fn place(&self, row: usize, column: usize) -> usize {
        let wide = if self.by_rank { WAVE / 4 } else { WAVE };
        (column / wide * self.rows + row) * wide + column % wide
    }

    /// One thread counts its block. The last one of all signals the collective of all the results. Says if it is that.
    #[inline(always)]
    pub fn count(&self) -> bool {
        let last = last_of(&self.waves.all_done, all_blocks());
        if last {
            let order = Send { op: self.op, flags: self.flags, count: self.rows as u64 * self.width as u64, width: 4 };
            self.state.signal(self.control, &order, false, -1);
        }
        last
    }

    /// One thread counts its block for the wave that has `column`. The last one rings for it.
    #[inline(always)]
    pub fn count_wave(&self, column: usize) {
        let (x, y) = (thread::gridDim_x(), thread::gridDim_y());
        let blocks = if self.rows_first { (y >> 2) * x } else { (x >> 2) * y };
        let wave = column / WAVE;
        if last_of(&self.waves.done[wave], blocks) {
            fence::threadfence_system();
            let slot = &self.control.slots[self.state.wave_slot.get() as usize];
            slot.wave_ready[wave].0.store(self.state.wave_seq.get(), Release);
        }
    }

    /// What a block does that has no rows, or whose columns from `column` on are not `there`.
    #[inline(always)]
    pub fn count_idle(&self, column: usize, there: bool) {
        if there || self.whole {
            thread::sync_threads();
            if thread::threadIdx_x() == 0 {
                if self.whole {
                    self.count();
                } else if self.state.failed.get() == 0 {
                    self.count_wave(column);
                }
            }
        }
    }
}
