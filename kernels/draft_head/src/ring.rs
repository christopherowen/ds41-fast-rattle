//! What the drafter's kernels know of the ring that joins the ranks: the control block, which the CPU and the network
//! card use too, and the GPU's own state. Both have the layout of ds41-fast's `GpuDirectRingControl` and
//! `GpuRingDevState` (include/ds41_gpu_direct_ring.hpp:784 and :871), because its host code fills them in.
//!
//! A collective takes one of three slots in turn. A kernel writes to the slot's send buffer, and rings the slot's bell
//! for the CPU to send it. Before that it waits for the slot's credit: that the card has read what was sent before.

use core::cell::UnsafeCell;
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32, DeviceAtomicU64, SystemAtomicU32, SystemAtomicU64};
use cuda_device::{barrier, fence, ptx_asm, warp};

/// A word that other blocks, the CPU or the network card write, though not while this block reads it. What makes sure
/// of that is a counter or the order of the kernels, which `tests/ptx` checks.
#[repr(transparent)]
pub struct Word<T>(UnsafeCell<T>);

// SAFETY: see above.
unsafe impl<T> Sync for Word<T> {}

impl<T: Copy> Word<T> {
    /// Reads it.
    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: nobody writes it meanwhile.
        unsafe { *self.0.get() }
    }

    /// Writes it.
    #[inline(always)]
    pub fn set(&self, value: T) {
        // SAFETY: nobody reads or writes it meanwhile.
        unsafe { *self.0.get() = value }
    }
}

impl Word<f32> {
    /// Reads it past the L1 cache, which may have what was there before.
    #[inline(always)]
    pub fn past_l1(&self) -> f32 {
        let it: f32;
        unsafe { ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") it, in("l") self.0.get(), clobber("memory")) };
        it
    }

    /// Writes it past the L1 cache.
    #[inline(always)]
    pub fn send(&self, value: f32) {
        unsafe { ptx_asm!("st.global.cg.f32 [%0], %1;", in("l") self.0.get(), in("f") value, clobber("memory")) };
    }
}

impl Word<u32> {
    /// Writes it past the L1 cache.
    #[inline(always)]
    pub fn send(&self, value: u32) {
        unsafe { ptx_asm!("st.global.cg.u32 [%0], %1;", in("l") self.0.get(), in("r") value, clobber("memory")) };
    }
}

/// Slots, and other ranks.
const SLOTS: usize = 3;
/// Why the ring stopped: something took too long.
const TOOK_TOO_LONG: u32 = 5;
/// The most turns of a wait.
const TURNS: u32 = 20_000_000;
/// `direct` before a kernel has copied the settings from the control block.
const UNSET: u32 = u32::MAX;

/// A sequence number on a cache line of its own.
#[repr(C, align(128))]
struct Flag(SystemAtomicU64);

/// What the CPU shall do with a slot.
#[repr(C, align(128))]
struct Order {
    op: SystemAtomicU32,
    flags: SystemAtomicU32,
    count: SystemAtomicU64,
    width: SystemAtomicU32,
    rest: [SystemAtomicU32; 27],
}

#[repr(C, align(128))]
struct Slot {
    /// The bell: the GPU's data and `order` are there.
    ready: Flag,
    done: Flag,
    order: Order,
    /// The card has read the send buffer.
    sent: Flag,
    rest: [Flag; 72],
}

/// The control block. All its words are atomic at system scope.
#[repr(C, align(128))]
pub struct Control {
    seq: SystemAtomicU64,
    first_seq: SystemAtomicU64,
    rank: SystemAtomicU32,
    world: SystemAtomicU32,
    slot_count: SystemAtomicU32,
    /// Why the ring stopped, or 0. It never becomes 0 again.
    fault: SystemAtomicU32,
    direct: SystemAtomicU32,
    balance: SystemAtomicU32,
    balance_from: SystemAtomicU64,
    slots: [Slot; SLOTS],
}

/// The GPU's own state.
#[repr(C, align(64))]
pub struct State {
    /// The sequence number of the last collective, and that before the first.
    seq: Word<u64>,
    first_seq: Word<u64>,
    rank: Word<u32>,
    /// Not 0 after a fault.
    failed: DeviceAtomicU32,
    /// The addresses of the buffers of the slots.
    send: [Word<u64>; SLOTS],
    receive: [[Word<u64>; 3]; SLOTS],
    aux: [Word<u64>; SLOTS],
    balance_from: Word<u64>,
    receive_bytes: Word<u64>,
    /// Whether the card writes flags for the GPU.
    direct: DeviceAtomicU32,
    balance: Word<u32>,
    op: [Word<u32>; SLOTS],
    flags: [Word<u32>; SLOTS],
    waves: [Word<u32>; 8],
    /// The last collective whose credit is there, and the last for which a block waits.
    credit: DeviceAtomicU64,
    claim: DeviceAtomicU64,
    rest: [Word<u32>; 100],
}

const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(Slot, order) == 256 && offset_of!(Slot, sent) == 384 && size_of::<Slot>() == 9728);
    assert!(offset_of!(Control, fault) == 28 && offset_of!(Control, slots) == 128 && size_of::<Control>() == 29312);
    assert!(offset_of!(State, aux) == 120 && offset_of!(State, direct) == 160 && offset_of!(State, op) == 168);
    assert!(offset_of!(State, credit) == 224 && size_of::<State>() == 640);
};

/// Whether a sequence number has got to another. They wrap around.
#[inline(always)]
fn reached(seen: u64, wanted: u64) -> bool {
    seen.wrapping_sub(wanted) as i64 >= 0
}

impl Control {
    #[inline(always)]
    fn faulted(&self) -> bool {
        self.fault.load(Acquire) != 0
    }

    /// Stops the ring.
    #[inline(always)]
    fn fail(&self, why: u32) {
        let _seen: u32;
        // SAFETY: the address is that of an atomic word. cuda-oxide's own `fetch_or` leaves out the `.sys`, and then
        // the CPU's writes to this word could be lost.
        unsafe {
            ptx_asm!("atom.global.sys.or.b32 %0, [%1], %2;", out("=r") _seen, in("l") &raw const self.fault,
                in("r") why, clobber("memory"));
        }
        fence::threadfence_system();
    }
}

impl State {
    /// The slot of a collective.
    #[inline(always)]
    fn slot_of(&self, seq: u64) -> usize {
        (seq.wrapping_sub(self.first_seq.get()).wrapping_sub(1) % SLOTS as u64) as usize
    }

    /// Where the send buffer of the next collective begins in `slab`, in elements.
    #[inline(always)]
    pub fn next_send<T>(&self, slab: &[Word<T>]) -> usize {
        let slot = self.slot_of(self.seq.get().wrapping_add(1));
        (self.send[slot].get().wrapping_sub(slab.as_ptr() as u64) / size_of::<T>() as u64) as usize
    }

    /// Copies the settings from the control block, the first time.
    #[inline(always)]
    fn settle(&self, control: &Control) {
        if self.direct.load(Acquire) == UNSET {
            self.balance.set(control.balance.load(Relaxed));
            self.balance_from.set(control.balance_from.load(Relaxed));
            self.direct.store(control.direct.load(Relaxed), Release);
        }
    }

    /// A warp waits until the card has read what the slot of `next` last sent, and says if it has.
    /// `ds41_ring_wait_send_credit_warp_device` (:2354).
    #[inline(always)]
    fn wait_for_card(&self, control: &Control, next: u64) -> bool {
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
            if turn >= TURNS {
                if lane == 0 {
                    control.fail(TOOK_TOO_LONG);
                }
                warp::sync_mask(u32::MAX);
                return false;
            }
            unsafe { barrier::nanosleep(16) };
        }
    }

    /// The first warp of each block waits for the next collective's credit, and says if it is there. One block asks the
    /// control block, which is not in the GPU's memory, and the others wait for that one.
    /// `ds41_ring_wait_send_credit_multi_cta_warp_device` (:2425).
    #[inline(always)]
    pub fn wait_for_credit(&self, control: &Control) -> bool {
        const FAILED: u32 = 0;
        const THERE: u32 = 1;
        const ASK: u32 = 2;
        const WAIT: u32 = 3;
        let next = self.seq.get().wrapping_add(1);
        let lane = warp::lane_id();
        let mut what = FAILED;
        if lane == 0 && self.failed.load(Acquire) == 0 {
            if reached(self.credit.load(Acquire), next) {
                // A block that failed says so before it lets others go on.
                what = if self.failed.load(Acquire) == 0 { THERE } else { FAILED };
            } else {
                what = WAIT;
                let mut claim = self.claim.load(Acquire);
                while next.wrapping_sub(claim) as i64 > 0 {
                    match self.claim.compare_exchange(claim, next, Relaxed, Relaxed) {
                        Ok(_) => {
                            what = ASK;
                            break;
                        }
                        Err(seen) => claim = seen,
                    }
                }
            }
        }
        let what = warp::shuffle_sync(u32::MAX, what, 0);
        if what == THERE {
            return true;
        }
        if what == FAILED {
            return false;
        }
        if what == ASK {
            let ok = self.wait_for_card(control, next);
            if lane == 0 {
                if ok {
                    self.credit.store(next, Release);
                } else {
                    self.failed.store(1, Release);
                }
            }
            return ok;
        }
        let mut ok = false;
        if lane == 0 {
            let (mut pause, mut turn) = (16u32, 0);
            loop {
                if reached(self.credit.load(Acquire), next) || self.failed.load(Acquire) != 0 {
                    ok = self.failed.load(Acquire) == 0;
                    break;
                }
                turn += 1;
                if turn >= TURNS {
                    control.fail(TOOK_TOO_LONG);
                    self.failed.store(1, Release);
                    break;
                }
                unsafe { barrier::nanosleep(pause) };
                pause = if pause < 256 { pause * 2 } else { pause };
            }
        }
        warp::shuffle_sync(u32::MAX, ok as u32, 0) != 0
    }

    /// One thread takes the next sequence number, writes the slot's order and rings its bell, after all writes to the
    /// send buffer that a fence puts before it. The collective has `count` numbers of `width` bytes.
    /// `ds41_ring_signal_ready_device` (:2640), which doesn't look at the control block's fault here.
    #[inline(always)]
    pub fn signal(&self, control: &Control, op: u32, flags: u32, count: u64, width: u32) {
        if self.failed.load(Relaxed) != 0 {
            return;
        }
        let seq = self.seq.get().wrapping_add(1);
        let at = self.slot_of(seq);
        self.seq.set(seq);
        self.op[at].set(op);
        self.flags[at].set(flags);
        control.seq.store(seq, Relaxed);
        let slot = &control.slots[at];
        slot.order.op.store(op, Relaxed);
        // The highest bit is for this GPU only.
        slot.order.flags.store(flags & !(1 << 31), Relaxed);
        slot.order.count.store(count, Relaxed);
        slot.order.width.store(width, Relaxed);
        fence::threadfence_system();
        slot.ready.0.store(seq, Release);
    }
}
