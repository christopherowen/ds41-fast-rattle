//! How the experts' sums go right into the ring's send buffer, from where the network card takes them. The control
//! block and the GPU's state are those of the ring's kernels, `kernels/ring/src/state.rs`.
//!
//! `state` in this file is the GPU's state of the ring, and `counts` the counters of a decode step, of which these have
//! to do with the ring: [4] who is the first block, [5] whether the send buffer is free (1) or the ring has failed (2),
//! [7] whether the last layer has failed.

use crate::each;
use crate::ring::{Control, OUT_OF_BOUNDS, Send, Slab, State, TOOK_TOO_LONG, op, reached, sleep};
use crate::span::{Sink, Word};
use crate::tools::write_two;
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::{DisjointSlice, SpaceLayout, fence, thread, warp};
use ds41_common::{HIDDEN, Quad};

/// The results go to the output only, in one piece to the ring, or in two waves.
pub const LOCAL: u32 = 0;
pub const ONE: u32 = 1;
pub const TWO: u32 = 2;

/// How often a wait for the ring looks, and one for the first layers.
const SPINS: u32 = 20_000_000;

/// `WormholeSharedWaveSync` (ds41_wormhole_roce.hpp:400): counters for the waves of a step.
#[repr(C, align(64))]
pub struct Waves {
    /// How often the shared expert has finished a wave, and the blocks that have finished one now.
    pub shared_ready: [DeviceAtomicU32; 4],
    pub shared_blocks: [DeviceAtomicU32; 4],
    /// The tiles whose sums are complete, and which wave of the shared expert the last layer waits for.
    pub done: [DeviceAtomicU32; 4],
    pub shared_epoch: [DeviceAtomicU32; 4],
    /// The blocks of the attention's output that have finished a wave.
    pub output_done: [DeviceAtomicU32; 4],
    pub direct_done: DeviceAtomicU32,
    pub qkv_done: DeviceAtomicU32,
    /// The tiles whose sums are complete, if there are two waves.
    pub pair_done: [DeviceAtomicU32; 2],
}

const _: () = assert!(size_of::<Waves>() == 128 && core::mem::offset_of!(Waves, pair_done) == 88);

/// Where the sums go. `LptDirectMrSink` (ds41_decode_moe_lpt.cuh:447).
#[derive(Clone, Copy)]
pub struct Wire<'a> {
    pub mode: u32,
    pub control: &'a [Control],
    pub state: &'a [State],
    pub waves: &'a [Waves],
    pub slab: Slab<'a>,
    pub op: u32,
    pub flags: u32,
    pub rows: usize,
    /// The columns of the first of two waves.
    pub split: usize,
}

/// The send buffer that is free now, if there is one.
#[derive(Clone, Copy)]
pub struct Buffer {
    pub at: Option<Sink<Quad>>,
    pub slot: usize,
    pub seq: u64,
}

impl Buffer {
    /// None.
    pub const NONE: Self = Self { at: None, slot: 0, seq: 0 };
}

/// A word of the state as an atomic one.
#[inline(always)]
pub fn atomic(word: &Word<u32>) -> &DeviceAtomicU32 {
    // SAFETY: both are a plain word in memory, which may change at any time.
    unsafe { &*(word as *const Word<u32>).cast() }
}

#[inline(always)]
fn atomic_long(word: &Word<u64>) -> &DeviceAtomicU64 {
    // SAFETY: as above.
    unsafe { &*(word as *const Word<u64>).cast() }
}

/// Stops the ring, unless it has stopped for another reason.
#[inline(always)]
pub fn stop(control: &Control, why: u32) {
    fence::threadfence_system();
    let _ = control.fault.compare_exchange(0, why, Relaxed, Relaxed);
}

/// Waits, longer each time.
#[inline(always)]
pub fn pause(ns: &mut u32) {
    sleep(*ns);
    if *ns < 256 {
        *ns *= 2;
    }
}

/// Waits until the card has read what the slot of `next` last sent, in the first warp of any block. One block asks the
/// control block, which is in the CPU's memory, and the others ask the state. Only lane 0 knows of it for sure, so that a
/// barrier must come before other lanes write.
/// `ds41_ring_wait_send_credit_multi_cta_warp_device` (ds41_gpu_direct_ring.hpp:2424).
#[inline(always)]
fn wait_for_shared_credit(control: &Control, state: &State, next: u64) -> bool {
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
            pause(&mut ns);
        }
        ok = (!late && failed.load(Acquire) == 0) as u32;
    }
    warp::shuffle(ok, 0) != 0
}

impl Wire<'_> {
    /// The first block's first warp waits for a free send buffer, and says in `counts` if there is one. If the results
    /// go in two waves, it also tells the CPU to expect them. `begin_lpt_direct_mr` (ds41_decode_moe_lpt.cuh:2543).
    #[inline(always)]
    pub fn begin(&self, counts: &[DeviceAtomicU32], width: usize) {
        let (control, state) = (&self.control[0], &self.state[0]);
        let lane = warp::lane_id();
        let failed = state.failed.get() != 0;
        let next = state.seq.get().wrapping_add(1);
        if self.mode == ONE {
            let ok = !failed && wait_for_shared_credit(control, state, next);
            if lane == 0 {
                counts[5].store(if ok { 1 } else { 2 }, Release);
            }
            return;
        }
        let ok = !failed && state.wait_for_credit(control, next, SPINS);
        if lane != 0 {
            return;
        }
        if !ok {
            // Other lanes may still be reading a fault that was there before, so that one isn't noted again.
            if !failed {
                state.failed.set(1);
            }
            counts[5].store(2, Release);
            return;
        }
        let at = state.slot_of(next);
        let slot = &control.slots[at];
        let (rows, split) = (self.rows as u32, self.split as u32);
        slot.order.op.store(op::TWO_WAVES, Relaxed);
        slot.order.flags.store(self.flags, Relaxed);
        slot.order.count.store(rows as u64 * width as u64, Relaxed);
        slot.order.width.store(4, Relaxed);
        slot.order.extra.store(rows & 0xFFFF | split << 16, Relaxed);
        control.seq.store(next, Relaxed);
        state.seq.set(next);
        state.wave_seq.set(next);
        state.wave_slot.set(at as u32);
        state.wave_op.set(op::TWO_WAVES);
        state.wave_rows.set(rows);
        state.wave_split.set(split);
        state.op[at].set(op::TWO_WAVES);
        state.flags[at].set(self.flags);
        state.rows[at].set(rows);
        state.split[at].set(split);
        state.credit_seq.set(next);
        state.failed.set(0);
        fence::threadfence_system();
        slot.ready.0.store(next, Release);
        counts[5].store(1, Release);
    }

    /// The buffer that `begin` has found free.
    #[inline(always)]
    pub fn buffer(&self) -> Buffer {
        let state = &self.state[0];
        let (slot, seq) = if self.mode == ONE {
            let seq = state.seq.get().wrapping_add(1);
            (state.slot_of(seq), seq)
        } else {
            (state.wave_slot.get() as usize, state.wave_seq.get())
        };
        Buffer { at: Some(self.slab.at(state.send[slot].get()).cast()), slot, seq }
    }

    /// Rings for all results. `width` is that of a row.
    #[inline(always)]
    pub fn send(&self, width: usize) {
        let order = Send { op: self.op, flags: self.flags, count: self.rows as u64 * width as u64, width: 4 };
        self.state[0].signal(&self.control[0], &order, false, -1);
    }

    /// One thread notes `more` complete tiles of a wave, which has `all`. Who completes the wave rings for it. All
    /// threads' results have to be visible to other blocks before.
    #[inline(always)]
    pub fn complete(&self, buffer: Buffer, wave: usize, more: u32, all: u32) {
        let done = &self.waves[0].pair_done[wave];
        if done.fetch_add(more, AcqRel) + more == all {
            done.store(0, Relaxed);
            fence::threadfence_system();
            self.control[0].slots[buffer.slot].wave_ready[wave].0.store(buffer.seq, Release);
        }
    }

    /// One thread waits until a counter reaches `least`, and returns it. Returns 0 if the last layer or the ring fails
    /// meanwhile, or after `spins` looks, which stops the ring. A step without the ring has no control block.
    #[inline(always)]
    pub fn wait_for(&self, counts: &[DeviceAtomicU32], word: &DeviceAtomicU32, least: u32, spins: u32) -> u32 {
        let (mut ns, mut turn) = (16, 0u32);
        loop {
            let seen = word.load(Acquire);
            if seen >= least {
                return seen;
            }
            turn += 1;
            if turn % 1024 == 0 {
                let stopped = self.mode != LOCAL && self.control[0].faulted();
                if counts[7].load(Acquire) != 0 || stopped {
                    return 0;
                }
            }
            if turn >= spins {
                if self.mode != LOCAL {
                    stop(&self.control[0], TOOK_TOO_LONG);
                }
                return 0;
            }
            pause(&mut ns);
        }
    }

    /// Notes that the last layer has failed, for the blocks and for the next kernels.
    #[inline(always)]
    pub fn fail(&self, counts: &[DeviceAtomicU32]) {
        counts[7].fetch_or(1, Relaxed);
        if self.mode != LOCAL {
            atomic(&self.state[0].failed).fetch_or(1, Relaxed);
        }
    }

    /// Stops the ring because of a failure of the last layer: `nothing` if no expert had rows.
    #[inline(always)]
    pub fn stop(&self, nothing: bool) {
        atomic(&self.state[0].failed).fetch_or(1, Relaxed);
        if nothing {
            stop(&self.control[0], OUT_OF_BOUNDS);
        } else if !self.control[0].faulted() {
            stop(&self.control[0], TOOK_TOO_LONG);
        }
    }
}

/// Where an element of a row goes in a send buffer with two waves, of which each has four parts, one for each rank.
/// `ring_wormhole_2wave_tx_index` (ds41_gpu_direct_ring.hpp:179).
#[inline(always)]
pub fn place_in_waves(rows: usize, row: usize, column: usize, split: usize) -> usize {
    let (from, wide) = if column < split { (0, split) } else { (split, HIDDEN - split) };
    let quarter = wide / 4;
    let (part, rest) = ((column - from) / quarter, (column - from) % quarter);
    rows * from + (part * rows + row) * quarter + rest
}

/// The columns of one of four waves, and of a rank's part of it.
const WAVE: usize = HIDDEN / 4;
const QUARTER: usize = WAVE / 4;

/// Where an element of a row goes in a send buffer with four waves. With `quarters` a wave has a part for each rank.
#[inline(always)]
pub fn place_in_four(quarters: bool, rows: usize, row: usize, column: usize) -> usize {
    let wide = if quarters { QUARTER } else { WAVE };
    (column / wide * rows + row) * wide + column % wide
}

/// Where a decode step's last projection leaves its results: `WormholeEpilogueSink` (ds41_wormhole_roce.hpp:423).
/// Without `waves` they go to the output only. With the ring they go right into its send buffer. `direct` sends them in
/// one piece, and else each of four waves goes when all its blocks have finished. Without the ring the waves are only
/// counted.
#[derive(Clone, Copy)]
pub struct Out<'a> {
    control: &'a [Control],
    state: &'a [State],
    waves: &'a [Waves],
    slab: Slab<'a>,
    layout: u32,
    op: u32,
    flags: u32,
    direct: bool,
}

/// The layout in which a wave has a part for each rank.
const QUARTERS: u32 = 2;

impl<'a> Out<'a> {
    #[inline(always)]
    pub fn new(
        control: &'a [Control], state: &'a [State], waves: &'a [Waves], slab: &'a [Word<u8>], layout: u32, op: u32,
        flags: u32, direct: bool,
    ) -> Self {
        Self { control, state, waves, slab: Slab(slab), layout, op, flags, direct }
    }

    /// Whether blocks are counted.
    #[inline(always)]
    pub fn counts(&self) -> bool {
        !self.waves.is_empty()
    }

    #[inline(always)]
    fn has_ring(&self) -> bool {
        !self.control.is_empty() && !self.state.is_empty()
    }

    /// With `direct`, waits until the send buffer is free: `wait_direct_mr_1wave_credit_cta`. The first warp does so.
    #[inline(always)]
    pub fn wait(&self) {
        if self.direct && self.has_ring() {
            if thread::threadIdx_x() < 32 {
                let state = &self.state[0];
                wait_for_shared_credit(&self.control[0], state, state.seq.get().wrapping_add(1));
            }
            thread::sync_threads();
        }
    }

    /// Writes a lane's four results of rows `g` and `g` + 8: `store_tile16_wh`. `all` is the number of rows, and `skip`
    /// the group's first column.
    #[inline(always)]
    pub fn write<const EIGHT: bool, Space: SpaceLayout>(
        &self, y: &mut DisjointSlice<u32, Space>, bf16: bool, sums: [f32; 4], first_row: usize, rows: usize,
        all: usize, column: usize, stride: usize, skip: usize, g: usize,
    ) {
        let wired = !bf16 && self.has_ring() && self.counts();
        let mut send = None;
        if wired {
            let state = &self.state[0];
            if state.failed.get() != 0 {
                return;
            }
            let slot = if self.direct {
                state.slot_of(state.seq.get().wrapping_add(1))
            } else {
                state.wave_slot.get() as usize
            };
            send = Some(self.slab.at(state.send[slot].get()).cast::<u32>());
        }
        each!(K in [0 1] {
            if (K == 0 || !EIGHT) && g + 8 * K < rows {
                let (a, b) = (sums[2 * K], sums[2 * K + 1]);
                let row = first_row + g + 8 * K;
                let at = row * stride + skip + column;
                match send {
                    None => write_two(y, bf16, at, a, b),
                    Some(send) if self.direct => {
                        send.store(at, a.to_bits());
                        send.store(at + 1, b.to_bits());
                    }
                    Some(send) => {
                        let at = place_in_four(self.layout == QUARTERS, all, row, column);
                        send.put(at, a.to_bits());
                        send.put(at + 1, b.to_bits());
                    }
                }
            }
        });
    }

    /// Counts a finished block, whose columns begin at `column`. Who is the last sends the results, or their wave:
    /// `signal_wormhole_cta_done`.
    #[inline(always)]
    pub fn done(&self, column: usize, all: usize, stride: usize, thread: usize) {
        if !self.counts() || self.direct && !self.has_ring() {
            return;
        }
        let waves = &self.waves[0];
        if self.direct {
            fence::threadfence();
            thread::sync_threads();
            if thread == 0 {
                let blocks = thread::gridDim_x() * thread::gridDim_y();
                if waves.direct_done.fetch_add(1, AcqRel) + 1 == blocks {
                    waves.direct_done.store(0, Relaxed);
                    let count = all as u64 * stride as u64;
                    let order = Send { op: self.op, flags: self.flags, count, width: 4 };
                    self.state[0].signal(&self.control[0], &order, false, -1);
                }
            }
            return;
        }
        let wave = column / WAVE;
        let blocks = thread::gridDim_x() / 4 * thread::gridDim_y();
        if self.has_ring() {
            let state = &self.state[0];
            if state.failed.get() != 0 {
                return;
            }
            fence::threadfence_system();
            thread::sync_threads();
            if thread == 0 && waves.output_done[wave].fetch_add(1, AcqRel) + 1 == blocks {
                waves.output_done[wave].store(0, Relaxed);
                fence::threadfence_system();
                let slot = &self.control[0].slots[state.wave_slot.get() as usize];
                slot.wave_ready[wave].0.store(state.wave_seq.get(), Release);
            }
        } else {
            fence::threadfence();
            thread::sync_threads();
            if thread == 0 && waves.shared_blocks[wave].fetch_add(1, AcqRel) + 1 == blocks {
                waves.shared_blocks[wave].store(0, Relaxed);
                let ready = waves.shared_ready[wave].load(Relaxed) + 1;
                waves.shared_ready[wave].store(ready, Release);
            }
        }
    }
}
