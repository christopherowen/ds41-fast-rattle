//! What the ring's kernels know of each other: the control block, which the CPU and the network card read and write
//! too, and the GPU's own state. Both have the layout of ds41-fast's `GpuDirectRingControl` and `GpuRingDevState`
//! (include/ds41_gpu_direct_ring.hpp:784 and :871), because its host code fills them in.
//!
//! A collective takes one of three slots in turn, and has a sequence number. A kernel puts data into the slot's send
//! buffer and rings the slot's bell. The CPU has the network card write the data into the other ranks' memory, and
//! after it a flag there. Kernels wait for the flags, and then read the receive buffers. Before a slot is used again, a
//! kernel waits for its credit: that the card has read all that was sent from it before.

use crate::span::{Sink, Word};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32, SystemAtomicU32, SystemAtomicU64};
use cuda_device::{barrier, debug, fence, grid, ptx_asm, warp};
use ds41_common::{HIDDEN, Quad};

/// Slots, and other ranks.
pub const SLOTS: usize = 3;

/// The collectives, `GpuDirectRingOp`.
pub mod op {
    pub const SUM_FLOATS: u32 = 1;
    pub const SUM_BF16: u32 = 2;
    pub const SCATTER_THEN_GATHER: u32 = 3;
    pub const SWAP_BYTES: u32 = 4;
    pub const PREFILL_SCATTER: u32 = 6;
    pub const GATHER_BF16: u32 = 7;
    pub const GATHER_BYTES: u32 = 8;
    pub const SWAP_SOME_BYTES: u32 = 9;
    pub const FOUR_WAVES_SUM: u32 = 10;
    pub const FOUR_WAVES_SCATTER: u32 = 11;
    pub const TWO_WAVES: u32 = 12;
    pub const SEND_FROM_FIRST: u32 = 13;
}

/// Why the ring stopped, `kRingStatus*`.
pub const OUT_OF_BOUNDS: u32 = 2;
pub const TRANSPORT_FAILED: u32 = 3;
pub const TOOK_TOO_LONG: u32 = 5;

/// Flags of a collective, `kRingFlag*`.
pub const BALANCE: u32 = 1;
pub const BOTH_RAILS: u32 = 2;
/// The kernel that waits lets its dependents start. It is for this GPU only, so that a slot never has it.
pub const EARLY_READER: u32 = 1 << 31;

/// A sequence number on a cache line of its own.
#[repr(C, align(128))]
pub struct Flag(pub SystemAtomicU64);

/// How far the CPU is with a slot.
#[repr(C, align(128))]
pub struct Done {
    pub seq: SystemAtomicU64,
    pub status: SystemAtomicU32,
    pub rounds: SystemAtomicU32,
}

/// What the CPU shall do with a slot, and where its buffers are.
#[repr(C, align(128))]
pub struct Order {
    pub op: SystemAtomicU32,
    pub flags: SystemAtomicU32,
    pub count: SystemAtomicU64,
    pub width: SystemAtomicU32,
    pub extra: SystemAtomicU32,
    buffers: [SystemAtomicU64; 13],
}

#[repr(C, align(128))]
pub struct Slot {
    /// The bell: the GPU's data and `order` are there.
    pub ready: Flag,
    pub done: Done,
    pub order: Order,
    /// The card has read the send buffer.
    pub sent: Flag,
    /// This rank's own part of the second round is in the auxiliary buffer.
    pub aux_ready: Flag,
    /// The data of a peer is there, over the first rail and over the second. If there are two rounds, that of the last.
    pub arrived: [[Flag; 2]; SLOTS],
    /// That of the first of two rounds.
    pub first_arrived: [[Flag; 2]; SLOTS],
    pub phase_ready: [Flag; SLOTS],
    /// `ready`, `aux_ready`, `arrived` and `first_arrived` for collectives that go in up to four waves.
    pub wave_ready: [Flag; 4],
    pub wave_aux_ready: [Flag; 4],
    pub wave_arrived: [[[Flag; 2]; 4]; SLOTS],
    pub wave_first_arrived: [[[Flag; 2]; 4]; SLOTS],
}

/// The control block. All its words are atomic at system scope.
#[repr(C, align(128))]
pub struct Control {
    pub seq: SystemAtomicU64,
    pub first_seq: SystemAtomicU64,
    pub rank: SystemAtomicU32,
    pub world: SystemAtomicU32,
    pub slot_count: SystemAtomicU32,
    /// Why the ring stopped, or 0. It never becomes 0 again.
    pub fault: SystemAtomicU32,
    pub direct: SystemAtomicU32,
    pub balance: SystemAtomicU32,
    pub balance_from: SystemAtomicU64,
    pub slab_bytes: SystemAtomicU64,
    pub checksum: SystemAtomicU64,
    pub slots: [Slot; SLOTS],
}

/// A send buffer that a kernel will write to in place.
#[repr(C, align(64))]
pub struct Reservation {
    pub send: Word<u64>,
    pub rank: Word<u32>,
    pub slot: Word<u32>,
    pub ok: Word<u32>,
    pub unused: Word<u32>,
    pub seq: Word<u64>,
}

/// `direct` before a kernel has copied the settings from the control block.
const UNSET: u32 = u32::MAX;

/// The GPU's own state. The first lane of one kernel at a time writes it.
#[repr(C, align(64))]
pub struct State {
    /// The sequence number of the last collective that was signalled, and that before the first.
    pub seq: Word<u64>,
    pub first_seq: Word<u64>,
    pub rank: Word<u32>,
    /// Not 0 after a fault. Kernels then do nothing.
    pub failed: Word<u32>,
    /// The addresses of the slots' buffers.
    pub send: [Word<u64>; SLOTS],
    pub receive: [[Word<u64>; 3]; SLOTS],
    pub aux: [Word<u64>; SLOTS],
    pub balance_from: Word<u64>,
    pub receive_bytes: Word<u64>,
    /// Whether the card writes flags for the GPU. If not, only the CPU tells when a collective is done.
    pub direct: DeviceAtomicU32,
    pub balance: Word<u32>,
    pub op: [Word<u32>; SLOTS],
    pub flags: [Word<u32>; SLOTS],
    pub wave_seq: Word<u64>,
    pub wave_slot: Word<u32>,
    pub wave_op: Word<u32>,
    pub wave_rows: Word<u32>,
    pub rows: [Word<u32>; SLOTS],
    pub credit_seq: Word<u64>,
    pub credit_claim: Word<u64>,
    /// The columns in the first of two waves.
    pub wave_split: Word<u32>,
    pub split: [Word<u32>; SLOTS],
    pub reserved: [Reservation; SLOTS],
    /// Whether waits note their times.
    pub profile: Word<u32>,
    /// Whether waits for small sums read all flags in the lanes of one warp.
    pub compact: Word<u32>,
    pub wait_begin: Word<u64>,
    pub wait_end: Word<u64>,
    pub wait_seq: Word<u64>,
    /// For each band of a prefill: its sequence number, and if it was sent and received.
    pub band_seq: [Word<u64>; 8],
    pub band_sent: [Word<u32>; 8],
    pub band_received: [Word<u32>; 8],
}

const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(Slot, order) == 256 && offset_of!(Slot, sent) == 384 && offset_of!(Slot, arrived) == 640);
    assert!(offset_of!(Slot, first_arrived) == 1408 && offset_of!(Slot, phase_ready) == 2176);
    assert!(offset_of!(Slot, wave_arrived) == 3584 && offset_of!(Slot, wave_first_arrived) == 6656);
    assert!(size_of::<Slot>() == 9728 && offset_of!(Control, slots) == 128 && size_of::<Control>() == 29312);
    assert!(offset_of!(State, direct) == 160 && offset_of!(State, wave_seq) == 192);
    assert!(offset_of!(State, credit_seq) == 224);
    assert!(offset_of!(State, reserved) == 256 && offset_of!(State, wait_begin) == 456 && size_of::<State>() == 640);
};

/// The columns of the first of two waves if the ranks add up the second one themselves.
pub const STRIPE: u32 = 3840;

/// The bytes of the second wave that a peer sends as floats: a quarter of its columns, or all.
#[inline(always)]
pub fn second_wave_bytes(rows: u64, split: u32) -> u64 {
    let columns = (HIDDEN as u32 - split) as u64;
    rows * (if split == STRIPE { columns } else { columns / 4 }) * 4
}

/// How many of `count` elements are in the quarter of a rank. The quarters are multiples of 4, and the last gets the
/// rest.
#[inline(always)]
pub fn quarter_of(count: u64, rank: u32) -> u64 {
    let quarter = count / 4 & !3;
    if rank == 3 { count - 3 * quarter } else { quarter }
}

/// Normalizes a control-block `world` count into the active ring world size (`2`, `3`, or `4`).
/// Defaults to `4` when `world` is `0` (legacy unset control block) or `4`.
#[inline(always)]
pub fn world_ranks(world: u32) -> u32 {
    if world == 2 || world == 3 { world } else { 4 }
}

/// Number of peers for a ring of `world` ranks (`1` for TP2, `2` for TP3, `3` for TP4).
#[inline(always)]
pub fn world_peers(world: u32) -> u32 {
    world_ranks(world) - 1
}

/// The k-th other rank for a ring of `world` ranks (`k in 0..world_peers(world)`):
/// - `W = 2`: `rank ^ 1` (k = 0)
/// - `W = 3`: `(rank + 1 + k) % 3` (port 0 -> next, port 1 -> prev)
/// - `W = 4`: `rank ^ (k + 1)`
#[inline(always)]
pub fn peer_world(rank: u32, k: u32, world: u32) -> u32 {
    match world_ranks(world) {
        2 => rank ^ 1,
        3 => (rank + 1 + k) % 3,
        _ => peer(rank, k),
    }
}

/// Exact inverse of `peer_world(me, k, world)` for `src != me`: returns the RX peer slot `k`.
/// For `W = 3`, `(src + 3 - me) % 3 - 1` matches `mover-ring/src/topology.rs` and `tp_collective` 1:1.
#[inline(always)]
pub fn peer_index_world(me: u32, src: u32, world: u32) -> u32 {
    match world_ranks(world) {
        2 => 0,
        3 => (src + 3 - me) % 3 - 1,
        _ => (src ^ me) - 1,
    }
}

/// Base RS+AG partition size per rank (`64`-elem aligned for TP2/TP3, `4`-elem aligned for TP4).
#[inline(always)]
pub fn part_base_world(count: u64, world: u32) -> u64 {
    match world_ranks(world) {
        2 => (count / 2) & !63,
        3 => (count / 3) & !63,
        _ => count / 4 & !3,
    }
}

/// Starting element offset of `rank`'s RS+AG partition in `0..count`.
#[inline(always)]
pub fn part_offset_world(count: u64, rank: u32, world: u32) -> u64 {
    rank as u64 * part_base_world(count, world)
}

/// Number of elements in `rank`'s RS+AG partition of `count` elements across `world` ranks.
#[inline(always)]
pub fn part_len_world(count: u64, rank: u32, world: u32) -> u64 {
    let w = world_ranks(world);
    let base = part_base_world(count, w);
    if rank + 1 == w { count - (w - 1) as u64 * base } else { base }
}

/// Weights that the next kernels will read, two spans. Lanes with nothing to do while a warp waits ask for them, a
/// cache line each.
pub struct Hints {
    spans: [(*const u8, usize); 2],
    at: usize,
}

/// At most so many bytes of each of the hints are fetched.
pub const MOST: usize = 8 << 20;

/// Asks for a cache line to be brought to the second-level cache.
#[inline(always)]
pub fn prefetch(line: &u8) {
    ask(line)
}

/// Asks for the cache line at an address, which needn't be valid.
#[inline(always)]
fn ask(line: *const u8) {
    // SAFETY: it reads nothing.
    unsafe { ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") line) }
}

impl Hints {
    /// No weights.
    #[inline(always)]
    pub fn none() -> Self {
        Self { spans: [(core::ptr::null(), 0); 2], at: 0 }
    }

    /// At most `MOST` bytes of each span.
    #[inline(always)]
    pub fn of(first: &[u8], second: &[u8]) -> Self {
        Self { spans: [(first.as_ptr(), first.len().min(MOST)), (second.as_ptr(), second.len().min(MOST))], at: 0 }
    }

    /// Lanes 8 to 31 ask for the next 48 lines.
    #[inline(always)]
    fn some(&mut self, lane: u32) {
        let first = self.spans[0].1.div_ceil(128);
        let second = self.spans[1].1.div_ceil(128);
        if self.at >= first + second {
            return;
        }
        if lane >= 8 {
            let mut turn = 0;
            while turn < 2 {
                let line = self.at + 24 * turn + (lane - 8) as usize;
                if line < first {
                    ask(self.spans[0].0.wrapping_add(line * 128));
                } else if line < first + second {
                    ask(self.spans[1].0.wrapping_add((line - first) * 128));
                }
                turn += 1;
            }
        }
        self.at += 48;
    }
}

/// Whether a sequence number has got to another. They wrap around.
#[inline(always)]
pub fn reached(seen: u64, wanted: u64) -> bool {
    seen.wrapping_sub(wanted) as i64 >= 0
}

/// The k-th other rank.
#[inline(always)]
pub fn peer(rank: u32, k: u32) -> u32 {
    rank ^ (k + 1)
}

/// Sleeps for about so many nanoseconds.
#[inline(always)]
pub fn sleep(ns: u32) {
    // SAFETY: it only pauses the thread.
    unsafe { barrier::nanosleep(ns) }
}

impl Control {
    /// Why the ring stopped, or 0. What was written before it is there too.
    #[inline(always)]
    pub fn faulted(&self) -> bool {
        self.fault.load(Acquire) != 0
    }

    /// Stops the ring, unless it has stopped for another reason.
    #[inline(always)]
    pub fn fail(&self, why: u32) {
        let _ = self.fault.compare_exchange(0, why, Relaxed, Relaxed);
        fence::threadfence_system();
    }

    /// One thread waits until the CPU is done with a slot, for the collectives whose data come without flags for the
    /// GPU. Says if all went well. `ds41_ring_wait_done_device` (:2973).
    #[inline(always)]
    pub fn wait_for_cpu(&self, slot: &Slot, seq: u64, spins: u32) -> bool {
        let mut turn = 0;
        loop {
            if self.faulted() {
                return false;
            }
            if reached(slot.done.seq.load(Acquire), seq) {
                fence::threadfence_system();
                let status = slot.done.status.load(Relaxed);
                if status != 0 {
                    self.fail(status);
                    return false;
                }
                return !self.faulted();
            }
            turn += 1;
            if turn >= spins {
                self.fail(TOOK_TOO_LONG);
                return false;
            }
            sleep(64);
        }
    }

    /// The lanes of a warp each wait for the flag they were given, if any. Lane 7 gets none, and looks for a fault.
    /// Returns if all flags are there. The other lanes know of them by a vote, so that a barrier or the end of the
    /// kernel must come before anyone reads the data. `ds41_ring_wait_peer_flags_warp_device` (:3188).
    #[inline(always)]
    pub fn wait_for_flags(&self, mine: Option<&Flag>, seq: u64, spins: u32, mut hints: Hints) -> bool {
        let lane = warp::lane_id();
        let mut ready = mine.is_none();
        let mut turn = 0;
        loop {
            let mut faulted = false;
            match mine {
                Some(flag) if !ready => ready = reached(flag.0.load(Acquire), seq),
                _ => faulted = lane == 7 && turn % 16 == 0 && self.faulted(),
            }
            let waiting = warp::ballot_sync(u32::MAX, !ready || faulted);
            if waiting >> 7 & 1 != 0 {
                return false;
            }
            if waiting == 0 {
                return true;
            }
            hints.some(lane);
            turn += 1;
            if turn >= spins {
                if lane == 0 {
                    self.fail(TOOK_TOO_LONG);
                }
                warp::sync_mask(u32::MAX);
                return false;
            }
            sleep(if turn < 4096 {
                16
            } else if turn < 16384 {
                256
            } else {
                1024
            });
        }
    }
}

/// What a wait needs to know besides the flags.
pub struct Wait {
    pub seq: u64,
    pub spins: u32,
    /// Whether to note the time in the state, and to let the kernels start that read nothing before this one ends.
    pub decode: bool,
    pub hints: Hints,
}

impl State {
    /// Whether the card writes flags for the GPU when the data of a slot's collective of `count` elements arrive.
    /// `ds41_ring_slot_uses_direct_peer_flags_hbm` (:2307).
    #[inline(always)]
    pub fn has_flags(&self, slot: usize, count: u64) -> bool {
        self.has_flags_world(slot, count, 4)
    }

    /// World-parameterized `has_flags` for `world in {2, 3, 4}`.
    #[inline(always)]
    pub fn has_flags_world(&self, slot: usize, count: u64, world: u32) -> bool {
        let room = self.receive_bytes.get();
        let half = room / 2 & !127;
        let rows = self.rows[slot].get() as u64;
        if self.direct.load(Relaxed) == 0 {
            return false;
        }
        match self.op[slot].get() {
            op::SUM_FLOATS
            | op::SUM_BF16
            | op::SWAP_BYTES
            | op::PREFILL_SCATTER
            | op::GATHER_BF16
            | op::GATHER_BYTES
            | op::SWAP_SOME_BYTES
            | op::FOUR_WAVES_SUM
            | op::SEND_FROM_FIRST => true,
            op::FOUR_WAVES_SCATTER => rows != 0 && 4 * rows * 320 * 4 <= room - half && 4 * rows * 320 * 2 <= half,
            op::TWO_WAVES => {
                let split = self.split[slot].get();
                rows != 0
                    && matches!(split, 2560 | 4096 | STRIPE)
                    && half + rows * (split / 4) as u64 * 4 + second_wave_bytes(rows, split) <= room
                    && rows * 1280 * 2 <= half
            }
            op::SCATTER_THEN_GATHER => {
                let last = world_ranks(world) - 1;
                part_len_world(count, last, world) * 4 <= room / 2
            }
            _ => false,
        }
    }

    /// Whether so many bytes to each rank go over both rails, so that there are two flags for them.
    #[inline(always)]
    pub fn both_rails(&self, bytes: u64, slot: usize) -> bool {
        let flags = self.flags[slot].get();
        if flags & BOTH_RAILS != 0 {
            return bytes >= 2;
        }
        self.balance.get() != 0 && flags & BALANCE != 0 && bytes >= self.balance_from.get() && bytes >= 2
    }

    /// Whether so many bytes between two ranks go over the four rails of two cables, `balance` 2, so that there are
    /// four flags for them. `ring_use_quad_rail` (:841).
    #[inline(always)]
    pub fn quad_rails(&self, bytes: u64, slot: usize, world: u32) -> bool {
        world_ranks(world) == 2
            && self.balance.get() >= 2
            && self.flags[slot].get() & BALANCE != 0
            && bytes >= self.balance_from.get()
            && bytes >= 16384
    }

    /// The first warp of a block waits for a collective: for the flag that `flag` gives a lane, or for the CPU if the
    /// card writes none. Returns if the data are there, and otherwise notes the failure.
    #[inline(always)]
    pub fn wait<'a>(
        &self, control: &'a Control, slot: usize, flags: bool, it: Wait, flag: impl Fn(u32) -> Option<&'a Flag>,
    ) -> bool {
        let lane = warp::lane_id();
        let timed = it.decode && lane == 0 && self.profile.get() != 0;
        if timed {
            self.wait_begin.set(debug::globaltimer());
        }
        let ok = if flags {
            if it.decode && lane == 0 && self.flags[slot].get() & EARLY_READER != 0 {
                // SAFETY: the engine sets the flag only if the next kernel waits for the end of this one before it
                // reads anything that this one or the card writes.
                unsafe { grid::dependency::trigger_dependents() };
            }
            control.wait_for_flags(flag(lane), it.seq, it.spins, it.hints)
        } else {
            let done = lane == 0 && control.wait_for_cpu(&control.slots[slot], it.seq, it.spins);
            warp::any_sync(u32::MAX, done)
        };
        if timed && ok {
            self.wait_end.set(debug::globaltimer());
            self.wait_seq.set(it.seq);
        }
        if !ok && lane == 0 {
            self.failed.set(1);
        }
        ok
    }

    /// The slot of a collective.
    #[inline(always)]
    pub fn slot_of(&self, seq: u64) -> usize {
        (seq.wrapping_sub(self.first_seq.get()).wrapping_sub(1) % SLOTS as u64) as usize
    }

    /// The address of what a slot has from a rank: in a receive buffer, or for this rank at `own`.
    #[inline(always)]
    pub fn part(&self, slot: usize, rank: u32, own: u64) -> u64 {
        let me = self.rank.get();
        if rank == me { own } else { self.receive[slot][(rank ^ me) as usize - 1].get() }
    }

    /// World-parameterized `part` for `world in {2, 3, 4}`.
    #[inline(always)]
    pub fn part_world(&self, slot: usize, rank: u32, own: u64, world: u32) -> u64 {
        let me = self.rank.get();
        if rank == me { own } else { self.receive[slot][peer_index_world(me, rank, world) as usize].get() }
    }

    /// The fault word for a kernel in which several blocks may note a fault while others still look for one.
    #[inline(always)]
    fn fault(&self) -> &DeviceAtomicU32 {
        // SAFETY: a `Word` has the bytes of what is in it, and so has an atomic.
        unsafe { &*(&raw const self.failed).cast() }
    }

    /// Whether there is a fault, also if another block is just noting it.
    #[inline(always)]
    pub fn sees_fault(&self) -> bool {
        self.fault().load(Relaxed) != 0
    }

    /// Notes a fault, also if other blocks do so too.
    #[inline(always)]
    pub fn note_fault(&self) {
        self.fault().store(1, Relaxed);
    }

    /// Copies the settings from the control block, the first time.
    #[inline(always)]
    pub fn settle(&self, control: &Control) {
        if self.direct.load(Acquire) == UNSET {
            self.balance.set(control.balance.load(Relaxed));
            self.balance_from.set(control.balance_from.load(Relaxed));
            self.direct.store(control.direct.load(Relaxed), Release);
        }
    }

    /// `settle` for a kernel of several blocks. The first one copies the settings, and the others wait until it has.
    /// They can't read them while it writes.
    #[inline(always)]
    pub fn settle_once(&self, control: &Control, first: bool) {
        if first {
            self.settle(control);
        } else {
            while self.direct.load(Acquire) == UNSET {
                sleep(16);
            }
        }
    }

    /// The first warp of a block waits until the card has read what the slot of `next` last sent, and says if it has.
    /// The lanes share only a vote, so that a barrier must come before they write to the send buffer.
    /// `ds41_ring_wait_send_credit_warp_device` (:2316).
    #[inline(always)]
    pub fn wait_for_credit(&self, control: &Control, next: u64, spins: u32) -> bool {
        let lane = warp::lane_id();
        if lane == 0 {
            self.settle(control);
        }
        warp::sync_mask(u32::MAX);
        if self.direct.load(Relaxed) == 0 || next.wrapping_sub(self.first_seq.get()) <= SLOTS as u64 {
            return !warp::any_sync(u32::MAX, lane == 0 && control.faulted());
        }
        let slot = &control.slots[self.slot_of(next)];
        let wanted = next.wrapping_sub(SLOTS as u64);
        let mut turn = 0;
        loop {
            let ready = lane != 0 || reached(slot.sent.0.load(Acquire), wanted);
            let faulted = lane == 1 && turn % 16 == 0 && control.faulted();
            if warp::any_sync(u32::MAX, faulted) {
                return false;
            }
            if warp::all_sync(u32::MAX, ready) {
                return !warp::any_sync(u32::MAX, lane == 0 && control.faulted());
            }
            turn += 1;
            if turn >= spins {
                if lane == 0 {
                    control.fail(TOOK_TOO_LONG);
                }
                warp::sync_mask(u32::MAX);
                return false;
            }
            sleep(16);
        }
    }

    /// One thread takes the next sequence number, writes the slot's order and rings its bell, after all writes to the
    /// send buffer that a barrier or the end of a kernel puts before it. `reserved` is the reservation that must match,
    /// or negative. Returns the sequence number. `ds41_ring_signal_ready_device` (:2633).
    #[inline(always)]
    pub fn signal(&self, control: &Control, order: &Send, check: bool, reserved: i32) -> u64 {
        let last = self.seq.get();
        if self.failed.get() != 0 {
            return last;
        }
        if check && control.faulted() {
            self.failed.set(1);
            return last;
        }
        let seq = last.wrapping_add(1);
        let at = self.slot_of(seq);
        if reserved >= 0 {
            let it = &self.reserved[reserved as usize % SLOTS];
            if it.ok.get() != 1 || it.send.get() == 0 || it.seq.get() != seq || it.slot.get() != at as u32 {
                self.failed.set(1);
                control.fail(OUT_OF_BOUNDS);
                return last;
            }
        }
        self.seq.set(seq);
        self.op[at].set(order.op);
        self.flags[at].set(order.flags);
        control.seq.store(seq, Relaxed);
        let slot = &control.slots[at];
        slot.order.op.store(order.op, Relaxed);
        slot.order.flags.store(order.flags & !EARLY_READER, Relaxed);
        slot.order.count.store(order.count, Relaxed);
        slot.order.width.store(order.width, Relaxed);
        fence::threadfence_system();
        slot.ready.0.store(seq, Release);
        seq
    }
}

/// What to do with the next slot: a collective of `count` elements of `width` bytes.
pub struct Send {
    pub op: u32,
    pub flags: u32,
    pub count: u64,
    pub width: u32,
}

/// The memory of all send and receive buffers. The state has their addresses.
#[derive(Clone, Copy)]
pub struct Slab<'a>(pub &'a [Word<u8>]);

impl Slab<'_> {
    /// The memory from an address on, to the end of the slab. An address outside of it stops the kernel.
    #[inline(always)]
    pub fn at(self, address: u64) -> Sink<u8> {
        Sink::shared(self.0).from((address as usize).wrapping_sub(self.0.as_ptr() as usize))
    }
}

/// Whether two buffers can be copied 16 bytes at a time.
#[inline(always)]
pub fn aligned<A: Copy, B: Copy>(a: crate::span::Span<A>, b: Sink<B>) -> bool {
    a.aligned(align_of::<Quad>()) && b.aligned(align_of::<Quad>())
}
