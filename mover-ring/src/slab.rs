//! The slab: what the kernels, the CPU and the network cards of all ranks share. `GpuDirectRingAllocator` in the C++.
//!
//! # Who may touch what, and when
//!
//! A slot goes around like this. Each arrow is a release on one side and an acquire on the other. `tests/litmus` tries
//! those that a kernel takes part in, on a model of the GPU and on the machine itself.
//!
//! | Flag | Raised by | Seen by | What it hands over | Test |
//! |---|---|---|---|---|
//! | `ready` | a kernel | the ring's thread | the request, and all that goes out if it has no waves | `09-doorbell` |
//! | `wave_ready` | a kernel's last thread | the ring's thread | the bytes of one wave | `03-last-rings-doorbell` |
//! | `came`, `wave_came` | the peer's card | a kernel | the bytes in that peer's area | `10-arrival-flag` |
//! | `part_came`, `wave_part_came` | the peer's card | that thread | what this rank adds up | none, it has no GPU |
//! | `phase` | the peer's card | the ring's thread | nothing but the turn | none: no GPU takes part |
//! | `summed`, `wave_summed` | the ring's thread | a kernel | this rank's sums | the shape of `08-send-credit` |
//! | `sent` | the ring's thread | a kernel | the bytes that went out, to be written again | `08-send-credit` |
//! | `done`, `fault` | the ring's thread | a kernel | why it stopped | the shape of `08-send-credit` |
//!
//! `08-send-credit` has a CPU that stores with release after a full barrier for devices, and a kernel that loads with
//! acquire and then uses plain memory. That is what `summed` and `done` do too, but no test names them.
//!
//! What a card raises is a write of 8 bytes on the same queue pair as the bytes before it. RDMA keeps the order of
//! writes on one pair, and none between two pairs. So each rail has flags of its own, and whoever waits looks at both.

use crate::error::{During, Error, Result};
use crate::late;
use crate::layout::{Control, PEERS, RANKS, SLAB, SLOTS, SUMMED, Slot, fault, incoming, outgoing, sums};
use crate::map::Map;
use crate::memory::{Memory, Pages, before_gpu_sees};
use crate::rounds::{AREA, BOTH_CABLES, BOTH_RAILS, ROOM};
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};

/// The slab of one rank.
pub struct Slab {
    memory: Box<dyn Memory>,
    /// What the CPU saw when it stopped the ring.
    trouble: OnceLock<String>,
    /// The cables, if there is no switch.
    map: OnceLock<Map>,
}

impl Slab {
    /// Lays the slab out in `memory`. A kernel sees the memory at `gpu_address`.
    ///
    /// `memory` starts at a page. Nobody else uses it yet, and later only as the table above says.
    pub fn new(memory: Box<dyn Memory>, gpu_address: u64, rank: u32) -> Result<Self> {
        let start = memory.start() as u64;
        crate::check!(memory.len() == SLAB, "the slab has {} bytes instead of {SLAB}", memory.len());
        crate::check!(
            start != 0 && start.is_multiple_of(4096) && gpu_address.is_multiple_of(4096),
            "the slab doesn't start at a page"
        );
        crate::check!((rank as usize) < RANKS, "there is no rank {rank}");
        // SAFETY: that many bytes are there. The atomics below are all fine if their bytes are 0.
        unsafe { memory.start().write_bytes(0, SLAB) };
        let slab = Self { memory, trouble: OnceLock::new(), map: OnceLock::new() };
        let control = slab.control();
        control.rank.store(rank, Relaxed);
        control.ranks.store(RANKS as u32, Relaxed);
        control.slots_count.store(SLOTS as u32, Relaxed);
        control.direct.store(1, Relaxed);
        control.both_rails.store(1, Relaxed);
        control.both_rails_from.store(BOTH_RAILS, Relaxed);
        control.bytes.store(SLAB as u64, Relaxed);
        control.checksum.store(crate::layout::checksum(), Relaxed);
        for (i, slot) in control.slots.iter().enumerate() {
            let areas = [outgoing(i), incoming(i, 0), incoming(i, 1), incoming(i, 2), sums(i)];
            for (area, offset) in areas.into_iter().enumerate() {
                slot.request.areas[area].store(start + offset as u64, Relaxed);
                slot.request.gpu_areas[area].store(gpu_address + offset as u64, Relaxed);
            }
            for (room, bytes) in slot.request.rooms.iter().zip([ROOM, AREA, SUMMED as u64]) {
                room.store(bytes, Relaxed);
            }
        }
        before_gpu_sees();
        Ok(slab)
    }

    /// A slab in ordinary memory, for tests without a GPU.
    pub fn ordinary(rank: u32) -> Result<Self> {
        let pages = Pages::new(SLAB, 0).during("no memory for the slab")?;
        let address = pages.start() as u64;
        Self::new(Box::new(pages), address, rank)
    }

    /// Lets shorter pieces use both rails, as a ring of cables does. No kernel may have used the slab yet: the first one
    /// takes this over.
    pub fn use_cables(&self, map: &Map) {
        let _ = self.map.set(map.clone());
        self.control().both_rails_from.store(BOTH_CABLES, Relaxed);
        before_gpu_sees();
    }

    pub fn control(&self) -> &Control {
        // SAFETY: `new` checked size and alignment, all fields are atomics, and any bytes are fine for them.
        unsafe { &*self.memory.start().cast::<Control>() }
    }

    pub fn slot(&self, slot: usize) -> &Slot {
        &self.control().slots[slot]
    }

    /// Where a flag lies in the slab. On all ranks it is the same place.
    pub fn offset(&self, flag: &AtomicU64) -> u64 {
        std::ptr::from_ref(flag) as u64 - self.memory.start() as u64
    }

    /// Stops the ring for good. The first reason stays.
    pub fn stop_for(&self, why: u32) {
        let _ = self.control().fault.compare_exchange(fault::NONE, why, AcqRel, Acquire);
    }

    /// Notes what happened, for whoever asks `is_well`. The first note stays.
    pub fn note(&self, what: String) {
        let _ = self.trouble.set(what);
    }

    /// Whom this rank waits for, as far as the flags say it.
    pub fn late(&self) -> Option<String> {
        late::in_slab(self, self.map.get())
    }

    /// Notes it. What is late may still come, so this can't wait long.
    pub fn note_late(&self) {
        if let Some(what) = self.late() {
            self.note(what);
        }
    }

    /// Fails if the ring has stopped, and says why: `check_ring_fault`.
    pub fn is_well(&self) -> Result<()> {
        if self.fault() == fault::TOO_LATE && self.trouble.get().is_none() {
            // A kernel gave up, and it can't say more.
            self.note_late();
        }
        let why = fault::why(self.fault());
        match (self.fault(), self.trouble.get()) {
            (fault::NONE, _) => Ok(()),
            (_, None) => Err(Error(format!("the ring has stopped: {why}"))),
            (_, Some(what)) => Err(Error(format!("the ring has stopped: {why}: {what}"))),
        }
    }

    /// Why the ring has stopped, or 0.
    pub fn fault(&self) -> u32 {
        self.control().fault.load(Acquire)
    }

    /// The start of `range`, which has to lie inside one area of a slot.
    fn place(&self, area: usize, room: usize, range: Range<usize>) -> *mut u8 {
        assert!(range.start <= range.end && range.end <= room, "outside of the slab's area");
        // SAFETY: areas lie inside the slab, and the range inside the area.
        unsafe { self.memory.start().add(area + range.start) }
    }

    /// Numbers that go out.
    pub fn outgoing(&self, slot: usize, range: Range<usize>) -> *mut u8 {
        self.place(outgoing(slot), ROOM as usize, range)
    }

    /// Numbers that came from a peer.
    pub fn incoming(&self, slot: usize, area: usize, range: Range<usize>) -> *mut u8 {
        assert!(area < PEERS);
        self.place(incoming(slot, area), AREA as usize, range)
    }

    /// This rank's sums.
    pub fn sums(&self, slot: usize, range: Range<usize>) -> *mut u8 {
        self.place(sums(slot), SUMMED, range)
    }
}

// SAFETY: this passes on what the inner memory promises.
unsafe impl Memory for Slab {
    fn start(&self) -> *mut u8 {
        self.memory.start()
    }

    fn len(&self) -> usize {
        self.memory.len()
    }
}

/// Raises a flag for a kernel.
pub fn raise(flag: &AtomicU64, seq: u64) {
    before_gpu_sees();
    flag.store(seq, Release);
}

/// Whether a flag has come up to an operation. If so, then all that was written before is there.
pub fn is_up(flag: &AtomicU64, seq: u64) -> bool {
    crate::layout::reached(flag.load(Acquire), seq)
}
