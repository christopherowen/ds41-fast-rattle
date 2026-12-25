//! What follows the codes of `codes`: the ranks list the elements whose sums aren't sure yet, send each other the bits
//! that those elements lost, and add them up exactly. The lines are those of ds41-fast's
//! include/ds41_cdfp16_rs_cuda.cuh.
//!
//! An element's 11 lost bits are packed, 32 elements to 11 words. If a code doesn't say a float's upper bits either,
//! the float is far: its rank sends all of it, with its place in the list.

use crate::codes::{self, sum, with_low};
use crate::each;
use crate::span::Sink;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{Grid, Quad, put};

/// The words of 32 elements' lost bits.
pub const WORDS: usize = 11;

/// The sum over the lanes up to this one. A macro, since Lean follows no calls to functions with loops.
macro_rules! sum_to_lane {
    ($own:expr) => {{
        let (lane, mut sum) = (thread::threadIdx_x() % 32, $own);
        each!(STEP in [0 1 2 3 4] {
            let more = warp::shuffle_up(sum, 1 << STEP);
            if lane >= 1 << STEP {
                sum += more;
            }
        });
        sum
    }};
}

/// The sum over a warp's lanes, for its first lane.
macro_rules! sum_of_lanes {
    ($own:expr) => {{
        let mut sum = $own;
        each!(STEP in [4 3 2 1 0] {
            sum += warp::shuffle_down(sum, 1 << STEP);
        });
        sum
    }};
}

/// What the threads of a block of 256 have before this one, and what all of them have. `sums` is in shared memory.
/// Before its next use, the block must pass a barrier.
#[inline(always)]
pub fn before_and_all(own: u32, sums: *mut u32) -> (u32, u32) {
    let thread = thread::threadIdx_x() as usize;
    let sum = sum_to_lane!(own);
    if thread % 32 == 31 {
        unsafe { *sums.add(thread / 32) = sum };
    }
    thread::sync_threads();
    let (mut before, mut all) = (sum - own, 0);
    each!(K in [0 1 2 3 4 5 6 7] {
        let its = unsafe { *sums.add(K) };
        if K < thread / 32 {
            before += its;
        }
        all += its;
    });
    (before, all)
}

/// How many bits are set in this block's share of `count` words, for the first thread.
#[inline(always)]
pub fn count(word: impl Fn(usize) -> u32, count: usize, blocks: usize, sums: *mut u32) -> u32 {
    let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let each = count.div_ceil(blocks);
    let end = (block * each + each).min(count);
    let (mut at, mut sum) = (block * each + thread, 0);
    while at < end {
        sum += word(at).count_ones();
        at += 256;
    }
    let sum = sum_of_lanes!(sum);
    if thread % 32 == 0 {
        unsafe { *sums.add(thread / 32) = sum };
    }
    thread::sync_threads();
    let mut all = 0;
    if thread == 0 {
        each!(K in [0 1 2 3 4 5 6 7] { all += unsafe { *sums.add(K) }; });
    }
    all
}

/// Lists the places of all bits that are set in this block's share of `count` words. `place` is where its part of the
/// list begins.
#[inline(always)]
pub fn list(
    word: impl Fn(usize) -> u32, count: usize, blocks: usize, mut place: u32, sums: *mut u32, to: Sink<u32>,
) {
    let (block, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let each = count.div_ceil(blocks);
    let end = (block * each + each).min(count);
    let mut first = block * each;
    while first < end {
        let at = first + thread;
        let mut bits = if at < end { word(at) } else { 0 };
        let (before, all) = before_and_all(bits.count_ones(), sums);
        let mut next = place + before;
        while bits != 0 {
            to.put(next as usize, (at as u32) << 5 | bits.trailing_zeros());
            next += 1;
            bits &= bits - 1;
        }
        place += all;
        thread::sync_threads();
        first += 256;
    }
}

/// Adds the lanes that have something to add to a list, and says where such a lane's is. All lanes must come here.
#[inline(always)]
fn append(length: &DeviceAtomicU32, mine: bool) -> Option<usize> {
    let which = warp::ballot_sync(u32::MAX, mine);
    if which == 0 {
        return None;
    }
    let lane = warp::lane_id();
    let first = if lane == 0 { length.fetch_add(which.count_ones(), Relaxed) } else { 0 };
    let first = warp::shuffle(first, 0);
    if mine { Some((first + (which & ((1 << lane) - 1)).count_ones()) as usize) } else { None }
}

/// The 11 lost bits of an element of a list. `unpack_low11_from_chunk` (include/ds41_cdfp16_rs.hpp:559).
#[inline(always)]
fn low_bits(words: &[u32], element: usize) -> u32 {
    let (group, bit) = (element / 32 * WORDS, element % 32 * WORDS);
    let (word, by) = (bit / 32, bit as u32 % 32);
    let mut bits = words[group + word] >> by;
    if by > 21 {
        bits |= words[group + word + 1] << (32 - by);
    }
    bits & 0x7FF
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `cdfp16_zero_u32_kernel` (line 344): begins a count.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (count.len() <= grid.x))]
    #[verify(no_oob_idx(count), disjoint_writes(count))]
    pub fn clear_count(count: &mut [u32]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize;
        if at < count.len() {
            count[at] = 0;
        }
    }

    /// `cdfp16_scan_cta_counts_kernel` (line 304): from what each of at most 256 blocks has, where its part begins, and
    /// how much there is in all. The C++ adds up the warps' sums with shuffles and one more barrier.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        counts.len() == places.len(), counts.len() <= 256, total.len() == 1,
    ))]
    #[verify(
        no_oob_idx(counts, places, total, SUMS), no_data_race(SUMS), disjoint_writes(places, total), uniform_barriers,
    )]
    pub fn place_blocks(counts: &[u32], places: &mut [u32], total: &mut [u32]) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let warp = thread / 32;
        let own = if thread < counts.len() { counts[thread] } else { 0 };
        let sum = sum_to_lane!(own);
        if thread % 32 == 31 {
            SUMS[warp] = sum;
        }
        thread::sync_threads();
        let mut before = sum - own;
        let mut all = 0u32;
        let mut k = 0usize;
        while k < 8 {
            let its = SUMS[k];
            if k < warp {
                before += its;
            }
            all += its;
            k += 1;
        }
        let at = thread::blockIdx_x() as usize * 256 + thread;
        if at < places.len() {
            places[at] = before;
        }
        if at < total.len() {
            total[at] = all;
        }
    }

    /// `cdfp16_bitmap_count_kernel` (line 389): how many bits are set in each block's share of the words. There are as
    /// many blocks as `counts`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (counts.len() <= grid.x))]
    #[verify(no_oob_idx(counts, SUMS), no_data_race(SUMS), disjoint_writes(counts), uniform_barriers)]
    pub fn count_bits(words: &[u32], counts: &mut [u32]) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let block = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if block >= counts.len() {
            return;
        }
        let each = words.len().div_ceil(counts.len());
        let end = (block * each + each).min(words.len());
        let mut at = block * each + thread;
        let mut sum = 0u32;
        while at < end {
            sum += words[at].count_ones();
            at += 256;
        }
        let sum = sum_of_lanes!(sum);
        if thread % 32 == 0 {
            SUMS[thread / 32] = sum;
        }
        thread::sync_threads();
        if thread == 0 {
            counts[block] = SUMS[0] + SUMS[1] + SUMS[2] + SUMS[3] + SUMS[4] + SUMS[5] + SUMS[6] + SUMS[7];
        }
    }

    /// `cdfp16_bitmap_compact_kernel` (line 422): lists the places of all bits that are set. A block does the share
    /// that it had in `count_bits`, and `places` says where its part of the list begins.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (places.len() <= grid.x))]
    pub fn list_bits(words: &[u32], places: &[u32], mut to: DisjointSlice<u32>) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let place = places[thread::blockIdx_x() as usize];
        list(|at| words[at], words.len(), places.len(), place, (&raw mut SUMS).cast(), Sink::of(&mut to));
    }

    /// `cdfp16_pack_patch_kernel` (line 505): packs the lost bits of the elements in `list`, a warp 32 of them, and
    /// lists those that are far. `far` gets such an element's place in `list`, and the float.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        count.len() == 1, far_count.len() == 1,
    ))]
    pub fn pack_lost_bits(
        floats: &[u32], largest: &[u8], list: &[u32], count: &[u32], mut packed: DisjointSlice<u32>,
        mut far: DisjointSlice<[u32; 2]>, far_count: &[DeviceAtomicU32],
    ) {
        static mut LOW: SharedArray<u32, 256> = SharedArray::UNINIT;
        let _ = launch;
        let (thread, count) = (thread::threadIdx_x() as usize, count[0] as usize);
        let lane = thread % 32;
        let low: *mut u32 = (&raw mut LOW).cast();
        let mut group = thread::blockIdx_x() as usize * 8 + thread / 32;
        while group < count.div_ceil(32) {
            let element = group * 32 + lane;
            let (mut bits, mut its, mut is_far) = (0, 0, false);
            if element < count {
                let at = list[element] as usize;
                bits = floats[at];
                if bits & 0x7FFF_FFFF != 0 {
                    let exponent = bits >> 23 & 0xFF;
                    let below = (largest[at / 32] as u32).wrapping_sub(exponent);
                    if exponent != 0 && exponent != 0xFF && below <= 6 {
                        its = bits & 0x7FF;
                    } else {
                        is_far = true;
                    }
                }
            }
            unsafe { *low.add(thread) = its };
            warp::sync_mask(u32::MAX);
            if lane < WORDS {
                let mut word = 0;
                each!(K in [0 1 2 3] {
                    // The first of these elements begins in the word or before it.
                    let of = lane * 32 / WORDS + K;
                    let by = (of * WORDS) as i32 - (lane * 32) as i32;
                    if of < 32 && by > -11 && by < 32 {
                        let its = unsafe { *low.add(thread - lane + of) };
                        word |= if by >= 0 { its << by } else { its >> -by };
                    }
                });
                put!(packed, group * WORDS + lane, word);
            }
            if let Some(place) = append(&far_count[0], is_far) {
                put!(far, place, [element as u32, bits]);
            }
            warp::sync_mask(u32::MAX);
            group += thread::gridDim_x() as usize * 8;
        }
    }

    /// `cdfp16_apply_patch_stashed_4r_kernel` (line 603): the sums of the elements that weren't sure, from the ranks'
    /// codes and lost bits. A block does those that a block of `sum_codes` found. That one kept their places and codes
    /// in its `room` entries of `kept`. If it had more than that, they come from `list` and the ranks' buffers. Where a
    /// float is far, `floats` gets those of all ranks, and the element's place in the list and in the sum are listed.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        far_count.len() == 1, counts.len() <= grid.x,
    ))]
    pub fn sum_unsure(
        kept: &[Quad], counts: &[u32], places: &[u32], is_full: &[u32], codes0: &[u16], largest0: &[u8],
        packed0: &[u32], codes1: &[u16], largest1: &[u8], packed1: &[u32], codes2: &[u16], largest2: &[u8],
        packed2: &[u32], codes3: &[u16], largest3: &[u8], packed3: &[u32], list: &[u32],
        mut floats: DisjointSlice<f32>, mut far: DisjointSlice<u32>, mut far_at: DisjointSlice<u32>,
        far_count: &[DeviceAtomicU32], mut out: DisjointSlice<u16>, room: u64,
    ) {
        let _ = launch;
        let block = thread::blockIdx_x() as usize;
        let count = counts[block] as usize;
        if count == 0 {
            return;
        }
        let (first, is_full, stride) = (places[block] as usize, is_full[block] != 0, floats.len() / 4);
        let mut nth = thread::threadIdx_x() as usize;
        while nth < count.next_multiple_of(32) {
            let (mut is_far, mut at) = (false, 0);
            let element = first + nth;
            if nth < count {
                let (codes, largest);
                if is_full {
                    at = list[element] as usize;
                    codes = [codes0[at], codes1[at], codes2[at], codes3[at]];
                    largest = [largest0[at / 32], largest1[at / 32], largest2[at / 32], largest3[at / 32]];
                } else {
                    let it = kept[block * room as usize + nth];
                    at = it.0 as usize;
                    codes = [it.1 as u16, (it.1 >> 16) as u16, it.2 as u16, (it.2 >> 16) as u16];
                    largest = it.3.to_le_bytes();
                }
                let one = |rank: usize, packed: &[u32]| with_low(codes[rank], largest[rank], low_bits(packed, element));
                let its = [one(0, packed0), one(1, packed1), one(2, packed2), one(3, packed3)];
                let of = |rank: usize| codes::is_far(codes[rank]);
                is_far = of(0) || of(1) || of(2) || of(3);
                if is_far {
                    each!(R in [0 1 2 3] { put!(floats, R * stride + element, its[R]); });
                } else {
                    put!(out, at, sum(its));
                }
            }
            if let Some(place) = append(&far_count[0], is_far) {
                put!(far, place, element as u32);
                put!(far_at, place, at as u32);
            }
            nth += 256;
        }
    }

    /// `cdfp16_scatter_esc32_4r_kernel` (line 680): puts the far floats of a rank, the grid's row, to those of all
    /// ranks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        far_count0.len() == 1, far_count1.len() == 1, far_count2.len() == 1, far_count3.len() == 1, count.len() == 1,
        4 <= grid.y,
    ))]
    pub fn put_far(
        far0: &[[u32; 2]], far_count0: &[u32], far1: &[[u32; 2]], far_count1: &[u32], far2: &[[u32; 2]],
        far_count2: &[u32], far3: &[[u32; 2]], far_count3: &[u32], count: &[u32], mut floats: DisjointSlice<u32, Grid>,
    ) {
        let _ = launch;
        let rank = thread::blockIdx_y() as usize;
        let (far, its) = match rank {
            0 => (far0, far_count0[0]),
            1 => (far1, far_count1[0]),
            2 => (far2, far_count2[0]),
            _ => (far3, far_count3[0]),
        };
        let (count, stride) = (count[0], floats.len() / 4);
        let mut i = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        while i < its {
            let [element, bits] = far[i as usize];
            if element < count {
                put!(floats, rank * stride + element as usize, bits);
            }
            i += thread::gridDim_x() * 256;
        }
    }

    /// `cdfp16_finalize_any_esc_reduce4_kernel` (line 705): the sums of the elements for which some rank's float was
    /// far.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (far_count.len() == 1))]
    pub fn sum_far(floats: &[f32], far: &[u32], far_at: &[u32], far_count: &[u32], mut out: DisjointSlice<u16>) {
        let _ = launch;
        let stride = floats.len() / 4;
        let mut i = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        while i < far_count[0] {
            let (element, at) = (far[i as usize] as usize, far_at[i as usize] as usize);
            let one = |rank: usize| floats[rank * stride + element];
            put!(out, at, sum([one(0), one(1), one(2), one(3)]));
            i += thread::gridDim_x() * 256;
        }
    }
}
