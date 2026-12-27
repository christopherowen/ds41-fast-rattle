//! How the slab is laid out: `GpuDirectRingControl` and `GpuDirectRingSlot` of `ds41_gpu_direct_ring.hpp`, and the
//! areas after them.
//!
//! The kernels, the network cards of all ranks and the CPU use it at once. So each field is an atomic, and each flag
//! has a cache line of its own. `tests/layout.cpp` prints every offset from the C++ header, and a test here compares
//! them.

use crate::rounds::{AREA, ROOM};
use crate::topology::{WorldSize, ring_slab_bytes};
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU32, AtomicU64};

pub const RANKS: usize = 4;
pub const PEERS: usize = 3;
pub const SLOTS: usize = 3;
/// Bytes of a slot's own area for the sums of this rank's share: `kRingSlotAuxBytes`.
pub const SUMMED: usize = 3 << 20;
const PAGE: usize = 4096;

/// A flag that says up to which operation something has happened. It has a cache line of its own.
#[repr(C, align(128))]
pub struct Flag(pub AtomicU64);

/// What the CPU says of an operation that failed. For the others nobody waits for this one.
#[repr(C, align(128))]
pub struct Done {
    pub seq: AtomicU64,
    pub status: AtomicU32,
    pub rounds: AtomicU32,
}

/// What a kernel asks for. It writes this before it raises `ready`.
#[repr(C, align(128))]
pub struct Request {
    pub op: AtomicU32,
    pub flags: AtomicU32,
    pub items: AtomicU64,
    pub width: AtomicU32,
    pub extra: AtomicU32,
    /// Where the areas are, for the CPU and then for the GPU: what goes out, what comes in from each peer, and the
    /// sums.
    pub areas: [AtomicU64; 5],
    pub gpu_areas: [AtomicU64; 5],
    pub rooms: [AtomicU64; 3],
}

/// One operation on its way. The names in the C++ stand behind each flag.
#[repr(C)]
pub struct Slot {
    /// `gpu_ready_seq`: a kernel raises it, the CPU waits for it.
    pub ready: Flag,
    /// `cpu_done_seq`
    pub done: Done,
    pub request: Request,
    /// `send_done_seq`: the CPU raises it once the card has read all that goes out. A kernel waits for it before it
    /// fills the slot.
    pub sent: Flag,
    /// `local_aux_ready_seq`: the CPU raises it once this rank's sums are there.
    pub summed: Flag,
    /// `peer_rx_flag`: the peer's card raises it after the bytes, one for each rail. Kernels wait for it.
    pub came: [[Flag; 2]; PEERS],
    /// `peer_rx_flag_r1`: the same for what the CPU sums.
    pub part_came: [[Flag; 2]; PEERS],
    /// `phase_ready_flag`: a peer's card raises it when that peer is ready for a phase.
    pub phase: [Flag; PEERS],
    /// `gpu_wave_ready_seq`
    pub wave_ready: [Flag; 4],
    /// `local_wave_aux_ready_seq`
    pub wave_summed: [Flag; 4],
    /// `peer_wave_rx_flag`
    pub wave_came: [[[Flag; 2]; 4]; PEERS],
    /// `peer_wave_rx_flag_r1`
    pub wave_part_came: [[[Flag; 2]; 4]; PEERS],
}

/// The start of the slab.
#[repr(C, align(128))]
pub struct Control {
    /// The last operation that a kernel began: `gpu_seq_counter`.
    pub begun: AtomicU64,
    pub first: AtomicU64,
    pub rank: AtomicU32,
    pub ranks: AtomicU32,
    pub slots_count: AtomicU32,
    /// Why the ring has stopped, or 0. It never goes back to 0.
    pub fault: AtomicU32,
    pub direct: AtomicU32,
    pub both_rails: AtomicU32,
    pub both_rails_from: AtomicU64,
    pub bytes: AtomicU64,
    pub checksum: AtomicU64,
    pub slots: [Slot; SLOTS],
}

/// Reasons for a fault, as the kernels know them: `kRingStatusInvalidBounds` and so on.
pub mod fault {
    pub const NONE: u32 = 0;
    pub const BAD_REQUEST: u32 = 2;
    pub const NETWORK: u32 = 3;
    pub const SHUTDOWN: u32 = 4;
    pub const TOO_LATE: u32 = 5;
    /// Only the CPU knows this one. For ds41-fast it is `TOO_LATE` too, and then each rank takes it for another's.
    pub const SILENT_GPU: u32 = 8;

    /// The same in words. The first reason stays.
    pub fn why(fault: u32) -> &'static str {
        match fault {
            NONE => "nothing is wrong",
            BAD_REQUEST => "a kernel asked for something that makes no sense",
            NETWORK => "the network failed",
            SHUTDOWN => "the ring's thread has ended",
            TOO_LATE => "another rank didn't send in time",
            SILENT_GPU => "this rank's own GPU didn't put its numbers in place in time",
            _ => "nobody knows this reason",
        }
    }
}

const fn pages(bytes: usize) -> usize {
    bytes.div_ceil(PAGE) * PAGE
}

const EACH_SLOT: usize = pages(ROOM as usize) + PEERS * pages(AREA as usize) + pages(SUMMED);

/// Bytes of the whole slab.
pub const SLAB: usize = pages(size_of::<Control>()) + SLOTS * EACH_SLOT;

/// Where what goes out of a slot starts.
pub const fn outgoing(slot: usize) -> usize {
    pages(size_of::<Control>()) + slot * EACH_SLOT
}

/// Where what comes in from a peer starts.
pub const fn incoming(slot: usize, area: usize) -> usize {
    outgoing(slot) + pages(ROOM as usize) + area * pages(AREA as usize)
}

/// Where this rank's sums start.
pub const fn sums(slot: usize) -> usize {
    incoming(slot, PEERS)
}

/// A number that differs if two ranks lay the slab out differently: `layout_checksum`.
pub fn checksum() -> u64 {
    let sizes = [
        size_of::<Control>(),
        size_of::<Slot>(),
        offset_of!(Slot, summed),
        offset_of!(Slot, came),
        offset_of!(Slot, part_came),
        offset_of!(Slot, phase),
        offset_of!(Slot, wave_ready),
        offset_of!(Slot, wave_summed),
        offset_of!(Slot, wave_came),
        offset_of!(Slot, wave_part_came),
        pages(ROOM as usize),
        pages(AREA as usize),
        pages(SUMMED),
        SLAB,
        ROOM as usize,
        AREA as usize,
        SUMMED,
        RANKS,
    ];
    checksum_of(14695981039346656037, &sizes.map(|size| size as u64))
}

/// World-aware layout checksum: identical to `checksum()` for TP4 (preserving wire compatibility),
/// and folds `world_size` + `ring_slab_bytes(world)` for TP1/TP2/TP3 so mismatched topologies
/// fail closed at startup agreement.
pub fn checksum_for(world: WorldSize) -> u64 {
    if matches!(world, WorldSize::Tp4) {
        return checksum();
    }
    let slab_bytes = ring_slab_bytes(world) as u64;
    checksum_of(checksum(), &[u64::from(world.as_u32()), slab_bytes])
}

/// Goes on with a checksum.
pub fn checksum_of(mut hash: u64, values: &[u64]) -> u64 {
    for byte in values.iter().flat_map(|value| value.to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
    }
    hash
}

/// The slot of an operation. Operations count from 1.
pub const fn slot_of(seq: u64) -> usize {
    (seq.wrapping_sub(1) % SLOTS as u64) as usize
}

/// Whether a flag has come up to an operation. It holds across the end of the numbers, as `ring_seq_reached` does.
pub const fn reached(seen: u64, seq: u64) -> bool {
    seen.wrapping_sub(seq) as i64 >= 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All offsets, in the order of `tests/layout.cpp`.
    fn offsets() -> Vec<usize> {
        let request = offset_of!(Slot, request);
        vec![
            size_of::<Control>(),
            size_of::<Slot>(),
            offset_of!(Control, begun),
            offset_of!(Control, first),
            offset_of!(Control, rank),
            offset_of!(Control, ranks),
            offset_of!(Control, slots_count),
            offset_of!(Control, fault),
            offset_of!(Control, direct),
            offset_of!(Control, both_rails),
            offset_of!(Control, both_rails_from),
            offset_of!(Control, bytes),
            offset_of!(Control, checksum),
            offset_of!(Control, slots),
            offset_of!(Slot, ready),
            offset_of!(Slot, done.seq),
            offset_of!(Slot, done.status),
            offset_of!(Slot, done.rounds),
            request + offset_of!(Request, op),
            request + offset_of!(Request, flags),
            request + offset_of!(Request, items),
            request + offset_of!(Request, width),
            request + offset_of!(Request, extra),
            request + offset_of!(Request, areas),
            request + offset_of!(Request, areas) + 8,
            request + offset_of!(Request, areas) + 32,
            request + offset_of!(Request, gpu_areas),
            request + offset_of!(Request, gpu_areas) + 8,
            request + offset_of!(Request, gpu_areas) + 32,
            request + offset_of!(Request, rooms),
            request + offset_of!(Request, rooms) + 8,
            request + offset_of!(Request, rooms) + 16,
            offset_of!(Slot, sent),
            offset_of!(Slot, summed),
            offset_of!(Slot, came),
            offset_of!(Slot, part_came),
            offset_of!(Slot, phase),
            offset_of!(Slot, wave_ready),
            offset_of!(Slot, wave_summed),
            offset_of!(Slot, wave_came),
            offset_of!(Slot, wave_part_came),
            SLAB,
            outgoing(0),
            outgoing(2),
            incoming(0, 0),
            incoming(1, 2),
            sums(0),
            sums(2),
        ]
    }

    /// `LAYOUT` is a file with what `tests/layout.cpp` prints.
    #[test]
    fn same_as_the_header() {
        let Ok(path) = std::env::var("LAYOUT") else { return eprintln!("no LAYOUT, so nothing is compared") };
        let text = std::fs::read_to_string(path).unwrap();
        let mut theirs: Vec<u64> = text.split_whitespace().map(|word| word.parse().unwrap()).collect();
        assert_eq!(theirs.pop(), Some(checksum()));
        assert_eq!(theirs, offsets().into_iter().map(|offset| offset as u64).collect::<Vec<_>>());
    }

    #[test]
    fn slots_go_around() {
        assert_eq!([1, 2, 3, 4].map(slot_of), [0, 1, 2, 0]);
        assert!(reached(5, 5) && reached(6, 5) && !reached(4, 5) && reached(1, u64::MAX));
    }
}
