//! A sum of the ranks' floats over the ring, where they send each other codes (see `codes`) and then, for the elements
//! whose sums aren't sure, the lost bits (see `lost`). Everything goes in parts of a send buffer, one for each other
//! rank, or comes in receive buffers. The lines are those of ds41-fast's include/ds41_cdfp16_ring_cuda.cuh.
//!
//! A part of codes has the codes of `count` elements, and behind them a byte for each 32, their largest exponent. A
//! part of lost bits has 16 bytes that say how long it is, the packed bits, and the far floats.

use crate::codes::{encode, exponent, largest_of, largest_of_lanes, sum_of_codes};
use crate::each;
use crate::lost::{WORDS, before_and_all};
use crate::prim::{evict_first, load4, store_codes, store4};
use crate::ring::{Control, OUT_OF_BOUNDS, Slab, State, peer};
use crate::span::{Loaded, Sink, Span, Word, first, pick, stride};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::{Grid, Quad, put};

/// Why the ring stopped, `kRingStatusTransportFailed`.
const BROKEN: u32 = 3;
/// How a part of lost bits begins, `kRingVarSliceMagic`.
const MAGIC: u32 = 0x5641_5231;
/// The bytes before the packed bits.
const HEAD: usize = 16;

impl Loaded for u64 {
    #[inline(always)]
    unsafe fn fresh(from: *const Self) -> Self {
        let (low, high): (u32, u32);
        unsafe {
            ptx_asm!("ld.global.cv.v2.b32 {%0, %1}, [%2];", out("=r") low, out("=r") high, in("l") from,
                clobber("memory"))
        }
        low as u64 | (high as u64) << 32
    }
}

/// The floats 16 bytes at a time, if they are aligned for it.
#[inline(always)]
fn quads(floats: &[u32]) -> Option<&[Quad]> {
    let aligned = floats.as_ptr() as usize % align_of::<Quad>() == 0;
    // SAFETY: both have the same bytes, and any bits are valid.
    if aligned { Some(unsafe { core::slice::from_raw_parts(floats.as_ptr().cast(), floats.len() / 4) }) } else { None }
}

/// The words of the packed bits of so many elements, and the bytes with what comes before the far floats.
#[inline(always)]
fn packed(count: u32) -> (usize, usize) {
    let words = (count as usize).div_ceil(32) * WORDS;
    (words, (words * 4).next_multiple_of(8))
}

/// Stops the ring.
#[inline(always)]
fn fail(control: &Control, state: &State, why: u32) {
    if first() == 0 {
        control.fail(why);
        state.failed.set(1);
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_cdfp16_encode_4q_ring_tx_kernel` (line 248): encodes `count` floats from `at` on of each rank's quarter.
    /// The grid has a row for each rank. This rank's own codes stay here, and the other ranks' go to the next slot's
    /// send buffer, `part_bytes` for each rank, with the largest exponents `codes_bytes` behind the codes. The kernel
    /// that packs the lost bits needs the exponents too, so that those of the other ranks also go to `sent_largest`,
    /// `apart` for each. If the count isn't a multiple of 32, `encode_last` does the rest.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, floats.len() == 4 * quarter, 4 <= grid.y,
    ))]
    pub fn encode_quarters(
        state: &[State], slab: &[Word<u8>], floats: &[u32], mut codes: DisjointSlice<[u32; 2], Grid>,
        mut largest: DisjointSlice<u8, Grid>, mut sent_largest: DisjointSlice<u8, Grid>, quarter: u64, at: u64,
        count: u64, codes_bytes: u64, part_bytes: u64, apart: u64,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 || count == 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_add(1));
        let (rank, to) = (state.rank.get(), thread::blockIdx_y());
        let is_own = rank == to;
        let k = (rank ^ to).wrapping_sub(1) as usize;
        let from = &floats[(to as u64 * quarter + at) as usize..];
        let from_quads = quads(from);
        let policy = evict_first();
        let lane = thread::threadIdx_x() as usize % 8;
        let mut group = first() / 8;
        while group < count as usize / 32 {
            let four = group * 8 + lane;
            let bits = if let Some(from) = from_quads {
                let it = load4(&from[four], policy);
                [it.0, it.1, it.2, it.3]
            } else {
                [from[four * 4], from[four * 4 + 1], from[four * 4 + 2], from[four * 4 + 3]]
            };
            let most = largest_of_lanes(largest_of(bits), 8);
            let one = |i: usize| encode(bits[i], most) as u32;
            let its = [one(0) | one(1) << 16, one(2) | one(3) << 16];
            if is_own {
                unsafe { store_codes(crate::place!(codes, four, 1), its, policy) };
                if lane == 0 {
                    put!(largest, group, most as u8);
                }
            } else {
                let part = Slab(slab).at(state.send[slot].get()).from(k * part_bytes as usize);
                part.cast::<u64>().store(four, its[0] as u64 | (its[1] as u64) << 32);
                if lane == 0 {
                    part.store(codes_bytes as usize + group, most as u8);
                    put!(sent_largest, k * apart as usize + group, most as u8);
                }
            }
            group += stride() / 8;
        }
    }

    /// `ds41_cdfp16_encode_4q_ring_tx_tail_kernel` (line 348): encodes what is left after the last whole group of 32. A
    /// block does that of a rank.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        state.len() == 1, floats.len() == 4 * quarter, 4 <= grid.x,
    ))]
    pub fn encode_last(
        state: &[State], slab: &[Word<u8>], floats: &[u32], mut codes: DisjointSlice<u16>,
        mut largest: DisjointSlice<u8>, mut sent_largest: DisjointSlice<u8>, quarter: u64, at: u64, count: u64,
        codes_bytes: u64, part_bytes: u64, apart: u64,
    ) {
        let _ = launch;
        let (state, count) = (&state[0], count as usize);
        if count % 32 == 0 || state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_add(1));
        let (rank, to) = (state.rank.get(), thread::blockIdx_x());
        let k = (rank ^ to).wrapping_sub(1) as usize;
        let (group, lane) = (count / 32, thread::threadIdx_x() as usize);
        let element = group * 32 + lane;
        let bits = if element < count { floats[(to as u64 * quarter + at) as usize + element] } else { 0 };
        let most = largest_of_lanes(exponent(bits), 32);
        let code = encode(bits, most);
        if rank == to {
            if lane == 0 {
                put!(largest, group, most as u8);
            }
            if element < count {
                put!(codes, element, code);
            }
        } else {
            let part = Slab(slab).at(state.send[slot].get()).from(k * part_bytes as usize);
            if lane == 0 {
                part.store(codes_bytes as usize + group, most as u8);
                put!(sent_largest, k * apart as usize + group, most as u8);
            }
            if element < count {
                part.cast::<u16>().store(element, code);
            }
        }
    }

    /// `ds41_cdfp16_certify_ring_rx_kernel` (line 436): the sums of the elements for which the codes are enough, right
    /// from the receive buffers. The others get a 0, and their bits are set in `unsure`. A block does up to 32 groups
    /// of 32 elements at a time. It has `room` entries of `kept` for the places and the codes of the unsure ones, in
    /// their order. `counts` gets how many it has, and `is_full` 1 if that was too many.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks share all groups among them.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn sum_codes(
        state: &[State], slab: &[Word<u8>], codes: &[u16], largest: &[u8], mut out: DisjointSlice<u16>,
        mut unsure: DisjointSlice<u32>, mut kept: DisjointSlice<Quad>, mut counts: DisjointSlice<u32>,
        mut is_full: DisjointSlice<u32>, count: u64, codes_bytes: u64, room: u64,
    ) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let (count, room) = (count as usize, room as usize);
        let slot = state.slot_of(state.seq.get());
        let rank = state.rank.get();
        let part = |of: u32| {
            if of == rank {
                (Span::of(codes).cast::<u8>(), Span::of(largest))
            } else {
                let its = Slab(slab).at(state.part(slot, of, 0)).read();
                (its, its.from(codes_bytes as usize))
            }
        };
        let parts = [part(0), part(1), part(2), part(3)];
        let policy = evict_first();
        let (thread, block) = (thread::threadIdx_x() as usize, thread::blockIdx_x() as usize);
        let lane = thread % 8;
        let groups = count.div_ceil(32);
        let each = groups.div_ceil(thread::gridDim_x() as usize);
        let end = (block * each + each).min(groups);
        let sums = Sink::of(&mut out);
        let (mut found, mut full) = (0u32, false);
        let mut tile = block * each;
        while tile < end {
            let group = tile + thread / 8;
            let element = (group * 8 + lane) * 4;
            let mut its = [[0u16; 4]; 4];
            let mut most = [0u8; 4];
            let mut mine = 0u32;
            if group < end {
                each!(R in [0 1 2 3] { most[R] = parts[R].1.fresh(group); });
                if element + 4 <= count {
                    each!(R in [0 1 2 3] {
                        let four = parts[R].0.cast::<u64>().fresh(element / 4);
                        its[R] = [four as u16, (four >> 16) as u16, (four >> 32) as u16, (four >> 48) as u16];
                    });
                    let mut four = [0u16; 4];
                    each!(I in [0 1 2 3] {
                        match sum_of_codes([its[0][I], its[1][I], its[2][I], its[3][I]], most) {
                            Some(sum) => four[I] = sum,
                            None => mine |= 1 << I,
                        }
                    });
                    if sums.aligned(8) {
                        let low = four[0] as u32 | (four[1] as u32) << 16;
                        let high = four[2] as u32 | (four[3] as u32) << 16;
                        // SAFETY: the place is in the buffer, and each thread has its own.
                        assert!(element + 4 <= sums.len());
                        unsafe { store_codes(out.as_mut_ptr().add(element).cast(), [low, high], policy) };
                    } else {
                        each!(I in [0 1 2 3] { sums.put(element + I, four[I]); });
                    }
                } else {
                    each!(I in [0 1 2 3] {
                        if element + I < count {
                            each!(R in [0 1 2 3] { its[R][I] = parts[R].0.cast::<u16>().fresh(element + I); });
                            let sum = sum_of_codes([its[0][I], its[1][I], its[2][I], its[3][I]], most);
                            sums.put(element + I, sum.unwrap_or(0));
                            if sum.is_none() {
                                mine |= 1 << I;
                            }
                        }
                    });
                }
            }
            let mut bits = mine << (lane * 4);
            each!(BY in [1 2 4] { bits |= warp::shuffle_xor(bits, BY as u32); });
            if group < end && lane == 0 {
                put!(unsure, group, bits);
            }
            let (before, all) = before_and_all(mine.count_ones(), (&raw mut SUMS).cast());
            if all > 0 {
                if !full && (found + all) as usize <= room {
                    let mut place = block * room + (found + before) as usize;
                    each!(I in [0 1 2 3] {
                        if mine >> I & 1 != 0 {
                            let of = |rank: usize| its[rank][I] as u32;
                            let entry = Quad(
                                (element + I) as u32, of(0) | of(1) << 16, of(2) | of(3) << 16,
                                u32::from_le_bytes(most),
                            );
                            unsafe { store4(crate::place!(kept, place, 1), entry, policy) };
                            place += 1;
                        }
                    });
                    let _ = place;
                } else {
                    full = true;
                }
                found += all;
            }
            thread::sync_threads();
            tile += 32;
        }
        if thread == 0 {
            put!(counts, block, found);
            put!(is_full, block, full as u32);
        }
    }

    /// `ds41_cdfp16_backup_r1_if_overflow_kernel` (line 619): if any block of `sum_codes` found too many unsure
    /// elements, copies what the other ranks sent to `saved`, `apart` 16 bytes for each. The receive buffers will be
    /// used again before the lost bits are there.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn save_codes(
        state: &[State], slab: &[Word<u8>], is_full: &[u32], mut saved: DisjointSlice<Quad>, part_bytes: u64,
        apart: u64,
    ) {
        static mut NEEDED: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let state = &state[0];
        let thread = thread::threadIdx_x() as usize;
        let needed: *mut u32 = (&raw mut NEEDED).cast();
        if thread < 32 {
            let (mut any, mut i) = (0, thread);
            while i < is_full.len() {
                any |= is_full[i];
                i += 32;
            }
            let which = warp::ballot_sync(u32::MAX, any != 0);
            if thread == 0 {
                unsafe { *needed = (state.failed.get() == 0 && which != 0) as u32 };
            }
        }
        thread::sync_threads();
        if unsafe { *needed } == 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get());
        let one = |k: usize| Slab(slab).at(state.receive[slot][k].get()).read().cast::<Quad>();
        let from = [one(0), one(1), one(2), one(2)];
        let each = part_bytes as usize / 16;
        let mut i = first();
        while i < 3 * each {
            let (k, at) = (i / each, i % each);
            put!(saved, k * apart as usize + at, pick(&from, k).fresh(at));
            i += stride();
        }
    }

    /// `ds41_cdfp16_stage_var_patch_tx_kernel` (line 683): puts the lost bits for each other rank, the grid's row, into
    /// the next slot's send buffer. A rank has `part_bytes` there. `counts` has how many elements each other rank
    /// isn't sure of, and `far_counts` how many of them are far, by rank.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1, counts.len() == 3, far_counts.len() == 4, 3 <= grid.y,
    ))]
    pub fn send_lost_bits(
        control: &[Control], state: &[State], slab: &[Word<u8>], counts: &[u32], far_counts: &[u32], packed0: &[u32],
        packed1: &[u32], packed2: &[u32], packed3: &[u32], far0: &[[u32; 2]], far1: &[[u32; 2]], far2: &[[u32; 2]],
        far3: &[[u32; 2]], part_bytes: u64,
    ) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if state.failed.get() != 0 {
            return;
        }
        let k = thread::blockIdx_y() as usize;
        let to = peer(state.rank.get(), k as u32) as usize;
        let (count, far_count) = (counts[k], far_counts[to]);
        let (words, bytes) = packed(count);
        let all = HEAD + bytes + far_count as usize * 8;
        if all > part_bytes as usize {
            fail(control, state, OUT_OF_BOUNDS);
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_add(1));
        let part = Slab(slab).at(state.send[slot].get()).from(k * part_bytes as usize);
        let its = part.from(HEAD).cast::<u32>();
        if first() == 0 {
            part.cast::<Quad>().store(0, Quad(MAGIC, all as u32, count, far_count));
            if bytes > words * 4 {
                its.store(words, 0);
            }
        }
        let from = Span::of(pick(&[packed0, packed1, packed2, packed3], to));
        its.copy(from, first(), words, stride());
        let from = pick(&[far0, far1, far2, far3], to);
        let far = part.from(HEAD + bytes).cast::<u64>();
        let mut i = first();
        while i < far_count as usize {
            let [element, bits] = from[i];
            far.store(i, element as u64 | (bits as u64) << 32);
            i += stride();
        }
    }

    /// `ds41_cdfp16_unpack_var_patch_rx_kernel` (line 752): copies the lost bits of each other rank, the grid's row,
    /// out of its receive buffer. Stops the ring if the buffer doesn't have those of `count` elements, or is too long.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1, count.len() == 1, 3 <= grid.y,
    ))]
    pub fn take_lost_bits(
        control: &[Control], state: &[State], slab: &[Word<u8>], count: &[u32],
        mut far_counts: DisjointSlice<u32, Grid>, mut packed0: DisjointSlice<u32, Grid>,
        mut packed1: DisjointSlice<u32, Grid>, mut packed2: DisjointSlice<u32, Grid>,
        mut packed3: DisjointSlice<u32, Grid>, mut far0: DisjointSlice<[u32; 2], Grid>,
        mut far1: DisjointSlice<[u32; 2], Grid>, mut far2: DisjointSlice<[u32; 2], Grid>,
        mut far3: DisjointSlice<[u32; 2], Grid>, most: u64, part_bytes: u64,
    ) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if state.failed.get() != 0 {
            return;
        }
        let k = thread::blockIdx_y() as usize;
        let slot = state.slot_of(state.seq.get());
        let part = Slab(slab).at(state.receive[slot][k].get()).read();
        let Quad(magic, all, its_count, far_count) = part.cast::<Quad>().fresh(0);
        let (words, bytes) = packed(its_count);
        let expected = HEAD + bytes + far_count as usize * 8;
        if magic != MAGIC || its_count != count[0] || far_count as u64 > most || all as usize != expected
            || all as u64 > part_bytes
        {
            fail(control, state, BROKEN);
            return;
        }
        let from = peer(state.rank.get(), k as u32) as usize;
        if first() == 0 {
            put!(far_counts, from, far_count);
        }
        let its = part.from(HEAD).cast::<u32>();
        let to = [Sink::of(&mut packed0), Sink::of(&mut packed1), Sink::of(&mut packed2), Sink::of(&mut packed3)];
        let to = pick(&to, from);
        let mut i = first();
        while i < words {
            to.put(i, its.fresh(i));
            i += stride();
        }
        let far = part.from(HEAD + bytes).cast::<u64>();
        let to = [Sink::of(&mut far0), Sink::of(&mut far1), Sink::of(&mut far2), Sink::of(&mut far3)];
        let to = pick(&to, from);
        let mut i = first();
        while i < far_count as usize {
            let it = far.fresh(i);
            to.put(i, [it as u32, (it >> 32) as u32]);
            i += stride();
        }
    }
}
