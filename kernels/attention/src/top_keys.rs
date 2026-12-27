//! The index picks 512 keys for each query. Its scorers leave a score for every key as a number whose order is that of
//! the scores, and a histogram of their upper bits. The kernels here pick the best keys from them, exactly, with ties
//! going to the lower place. One layer also picks 2048 blocks of eight keys, to which later layers keep.
//!
//! The paths and lines are those of ds41-fast's include/ds41_csa2_longctx.cuh, whose helpers in
//! ds41_longctx_radix_cand.hpp and ds41_longctx_decode.hpp are here too.

use crate::prim::{fp4x8, largest_x2, of_fp4x8, scale_for_fp4, sync_any};
use crate::{cast, place};
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, verify, warp,
};
use ds41_common::{Grid, Quad, inverse, let_the_next_kernel_start, put, take, wait_for_the_kernel_before};

/// Keys that a query gets.
pub const TOP: usize = 512;
/// Keys in a page, and the places of a page table for each slot.
pub const PAGE: usize = 64;
pub const SOURCES: usize = 4;
/// Bins of the histogram that the scorers leave, by a score's upper 11 bits, and of the next one, by 11 more.
pub const BINS: usize = 2048;
/// Most keys in the bin with the last of the best keys that are kept apart. With more of them the next histogram helps.
const TIES: usize = 4096;
/// The layer that picks blocks, how many it picks at most, and how many keys a block has.
pub const BLOCK_LAYER: i32 = 20;
pub const BLOCKS: usize = 2048;
const BLOCK: usize = 8;
/// Keys of all blocks. Shorter rows are searched as a whole.
pub const BLOCK_KEYS: usize = BLOCKS * BLOCK;
/// The scores of the blocks' keys are in two halves.
pub const HALF: usize = BLOCK_KEYS / 2;
/// Words of 32 of these keys.
pub const WORDS: usize = BLOCK_KEYS / 32;
/// An index has 32 heads of 128.
pub const HEADS: usize = 32;
/// The longest context.
const MOST_KEYS: usize = 1 << 20;
/// Keys that are scored first, so that whole pages can be left out later.
const SEEDS: i32 = 2048;

/// The index's queries for one row: for each head 128 e2m1 codes and four scales, a byte each.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Query {
    pub values: [[u32; 16]; HEADS],
    pub scales: [u32; HEADS],
}

/// Rows that are scored together: group `g` has rows `first[g]..first[g + 1]`.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Groups {
    pub count: u8,
    pub first: [u8; 33],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Pair(pub u32, pub u32);

/// A shared array as a pointer to a plain one, whose indexes are checked.
#[macro_export]
macro_rules! shared {
    ($name:ident) => {
        (&raw mut $name).cast()
    };
}

/// Calls `$step(k, j)` for the 45 steps of a bitonic sort of 512 elements.
macro_rules! sort_steps {
    ($step:ident) => {
        sort_steps!(@ $step 1: 0; 2: 1 0; 3: 2 1 0; 4: 3 2 1 0; 5: 4 3 2 1 0; 6: 5 4 3 2 1 0; 7: 6 5 4 3 2 1 0;
            8: 7 6 5 4 3 2 1 0; 9: 8 7 6 5 4 3 2 1 0;)
    };
    (@ $step:ident $($k:literal: $($j:literal)*;)*) => { $($($step($k, $j);)*)* };
}

/// Adds to a word of shared memory that other threads add to as well. Gives what it was.
#[inline(always)]
pub fn add<const N: usize>(words: *mut [u32; N], at: usize, by: u32) -> u32 {
    unsafe { (*(&raw mut (*words)[at] as *const BlockAtomicU32)).fetch_add(by, Relaxed) }
}

/// Sets bits of a word in shared memory.
#[inline(always)]
pub fn set_bits<const N: usize>(words: *mut [u32; N], at: usize, bits: u32) {
    unsafe { (*(&raw mut (*words)[at] as *const BlockAtomicU32)).fetch_or(bits, Relaxed) };
}

/// Adds to a word of a buffer that other blocks add to as well. Gives what it was.
#[macro_export]
macro_rules! add_global {
    ($to:ident, $at:expr, $by:expr) => {{
        let by: u32 = $by;
        let word: *mut u32 = $crate::place!($to, $at, 1);
        let word = word as *const cuda_device::atomic::DeviceAtomicU32;
        unsafe { (*word).fetch_add(by, cuda_device::atomic::AtomicOrdering::Relaxed) }
    }};
}

/// The entry of a page table, if the page has keys of a row with `keys` keys, or -1.
#[inline(always)]
pub fn entry_of(pages: &[i32], slot: i32, source: u32, pages_per_slot: u32, page: usize, keys: i32) -> i32 {
    if ((page * PAGE) as i32) < keys {
        pages[(slot as usize * SOURCES + source as usize) * pages_per_slot as usize + page]
    } else {
        -1
    }
}

/// How many keys a row has before its position.
#[inline(always)]
pub fn keys_before(position: i32, ratio: u32) -> i32 {
    (position + 1) / ratio as i32
}

/// Whether score `a` of place `at_a` comes before `b`. A place below zero is none.
#[inline(always)]
pub fn before<T: PartialOrd + Copy>(a: T, at_a: i32, b: T, at_b: i32) -> bool {
    if at_a < 0 {
        false
    } else if at_b < 0 {
        true
    } else {
        a > b || a == b && at_a < at_b
    }
}

/// The score whose number is `rank`.
#[inline(always)]
fn score_of(rank: u32) -> f32 {
    f32::from_bits(rank ^ if rank >> 31 != 0 { 1 << 31 } else { u32::MAX })
}

/// Where thread `thread` finds the lower element of its pair when pairs are `1 << j` apart.
#[inline(always)]
fn lower(thread: usize, j: u32) -> usize {
    (thread >> j << (j + 1)) + (thread & ((1 << j) - 1))
}

/// Calls `swap(a, b)` for the pairs of a thread in a list of `N`, `1 << j` apart. `THREADS` threads share the list.
#[inline(always)]
fn pairs<const N: usize, const THREADS: usize>(thread: usize, j: u32, active: bool, swap: impl Fn(usize, usize)) {
    let mut p = thread;
    if 2 * THREADS >= N {
        if active && p < N / 2 {
            swap(lower(p, j), lower(p, j) + (1 << j));
        }
        return;
    }
    while active && p < N / 2 {
        swap(lower(p, j), lower(p, j) + (1 << j));
        p += THREADS;
    }
}

/// The barrier after step `j` of stage `k`. One warp has all of the 64 elements around a pair that is up to 32 apart,
/// so only longer steps and the last one before them need the other warps.
#[inline(always)]
fn step_barrier(k: u32, j: u32) {
    if j >= 6 || j == 0 && k >= 6 {
        thread::sync_threads();
    } else {
        warp::sync_mask(u32::MAX);
    }
}

/// Sorts a list of up to 512 pairs of a score and a place, the best first. The block's threads all come here, and those
/// that share a list number `THREADS`, whole warps. Without `active` they only take part in the barriers.
#[inline(always)]
pub fn sort_best<const N: usize, const THREADS: usize>(
    scores: *mut [f32; N], places: *mut [i32; N], thread: usize, active: bool,
) {
    let step = |k: u32, j: u32| {
        if 1 << k > N {
            return;
        }
        pairs::<N, THREADS>(thread, j, active, |a, b| unsafe {
            let (score_a, score_b, at_a, at_b) = ((*scores)[a], (*scores)[b], (*places)[a], (*places)[b]);
            if (a & 1 << k == 0) != before(score_a, at_a, score_b, at_b) {
                (*scores)[a] = score_b;
                (*scores)[b] = score_a;
                (*places)[a] = at_b;
                (*places)[b] = at_a;
            }
        });
        step_barrier(k, j);
    };
    sort_steps!(step);
}

/// Sorts 512 places, the lowest first, as `sort_best` does.
#[inline(always)]
pub fn sort_places<const THREADS: usize>(places: *mut [i32; TOP], thread: usize, active: bool) {
    let step = |k: u32, j: u32| {
        pairs::<TOP, THREADS>(thread, j, active, |a, b| unsafe {
            let (at_a, at_b) = ((*places)[a], (*places)[b]);
            if if a & 1 << k == 0 { at_a > at_b } else { at_a < at_b } {
                (*places)[a] = at_b;
                (*places)[b] = at_a;
            }
        });
        step_barrier(k, j);
    };
    sort_steps!(step);
}

/// Takes the best 512 of a sorted list and another one of `N` into the first, sorted. Threads come as for `sort_best`.
#[inline(always)]
pub fn merge_best<const N: usize, const THREADS: usize>(
    scores: *mut [f32; TOP], places: *mut [i32; TOP], other_scores: *mut [f32; N], other_places: *mut [i32; N],
    thread: usize, active: bool,
) {
    let mut i = thread;
    while active && i < N {
        let (to, from) = (TOP - N + i, N - 1 - i);
        unsafe {
            if before((*other_scores)[from], (*other_places)[from], (*scores)[to], (*places)[to]) {
                (*scores)[to] = (*other_scores)[from];
                (*places)[to] = (*other_places)[from];
            }
        }
        i += THREADS;
    }
    thread::sync_threads();
    let step = |j: u32| {
        pairs::<TOP, THREADS>(thread, j, active, |a, b| unsafe {
            let (score_a, score_b, at_a, at_b) = ((*scores)[a], (*scores)[b], (*places)[a], (*places)[b]);
            if !before(score_a, at_a, score_b, at_b) {
                (*scores)[a] = score_b;
                (*scores)[b] = score_a;
                (*places)[a] = at_b;
                (*places)[b] = at_a;
            }
        });
        step_barrier(9, j);
    };
    step(8);
    step(7);
    step(6);
    step(5);
    step(4);
    step(3);
    step(2);
    step(1);
    step(0);
}

/// The sum of `x` over the threads before this one. 256 threads come here.
#[inline(always)]
fn sum_before(x: u32, totals: *mut [u32; 8]) -> u32 {
    let lane = thread::threadIdx_x() & 31;
    let warp = thread::threadIdx_x() >> 5;
    let mut sum = x;
    let mut d = 1;
    while d < 32 {
        let other = warp::shuffle_up(sum, d);
        if lane >= d {
            sum += other;
        }
        d *= 2;
    }
    if lane == 31 {
        unsafe { (*totals)[warp as usize] = sum };
    }
    thread::sync_threads();
    let mut base = if lane > 0 && lane < 8 { unsafe { (*totals)[lane as usize - 1] } } else { 0 };
    let mut d = 1;
    while d < 8 {
        let other = warp::shuffle_up(base, d);
        if lane >= d {
            base += other;
        }
        d *= 2;
    }
    sum - x + warp::shuffle(base, warp)
}

/// A search for the key that is `need`-th from the top, a digit at a time. `pivot` has the digits found so far.
#[derive(Clone, Copy)]
pub struct Search {
    pub pivot: u32,
    pub need: u32,
}

impl Search {
    /// Finds the next digit, of `BITS` bits at `shift`, in a histogram of those keys that agree with the pivot so far.
    #[inline(always)]
    pub fn digit<const BITS: u32>(
        self, counts: *mut [u32; BINS], totals: *mut [u32; 8], found: *mut [u32; 2], shift: u32,
    ) -> Search {
        let each = (1usize << BITS) / 256;
        let top = (1usize << BITS) - 1 - thread::threadIdx_x() as usize * each;
        let mut count = 0;
        let mut j = 0;
        while j < each {
            count += unsafe { (*counts)[top - j] };
            j += 1;
        }
        let mut above = sum_before(count, totals);
        if above < self.need && self.need <= above + count {
            let mut bin = top;
            unsafe {
                while self.need > above + (*counts)[bin] {
                    above += (*counts)[bin];
                    bin -= 1;
                }
                (*found)[0] = bin as u32;
                (*found)[1] = self.need - above;
            }
        }
        thread::sync_threads();
        let next = unsafe { Search { pivot: self.pivot | (*found)[0] << shift, need: (*found)[1] } };
        thread::sync_threads();
        next
    }

    /// Counts the `BITS` bits at `shift` of those keys that agree with the pivot above them, and finds that digit.
    #[inline(always)]
    fn refine<const BITS: u32>(
        self, counts: *mut [u32; BINS], totals: *mut [u32; 8], found: *mut [u32; 2], shift: u32, n: usize,
        key: &mut impl FnMut(usize) -> u32,
    ) -> Search {
        let thread = thread::threadIdx_x() as usize;
        let mut i = thread;
        while i < 1 << BITS {
            unsafe { (*counts)[i] = 0 };
            i += 256;
        }
        thread::sync_threads();
        let mut i = thread;
        while i < n {
            let k = key(i);
            if k != 0 && (k ^ self.pivot) >> shift >> BITS == 0 {
                add(counts, (k >> shift & ((1 << BITS) - 1)) as usize, 1);
            }
            i += 256;
        }
        thread::sync_threads();
        self.digit::<BITS>(counts, totals, found, shift)
    }
}

/// The bin of a histogram with the 512th key from the top, the keys above it and those in it. 256 threads come here.
#[inline(always)]
fn last_bin(mut count: impl FnMut(usize) -> u32, sums: *mut [u32; 8], found: *mut [u32; 3]) -> (u32, u32, u32) {
    let thread = thread::threadIdx_x() as usize;
    let (lane, warp) = (thread as u32 & 31, thread >> 5);
    let top = BINS - 1 - thread * 8;
    let s0 = count(top);
    let s1 = s0 + count(top - 1);
    let s2 = s1 + count(top - 2);
    let s3 = s2 + count(top - 3);
    let s4 = s3 + count(top - 4);
    let s5 = s4 + count(top - 5);
    let s6 = s5 + count(top - 6);
    let s7 = s6 + count(top - 7);
    let mut sum = s7;
    let mut d = 1;
    while d < 32 {
        let other = warp::shuffle_up(sum, d);
        if lane >= d {
            sum += other;
        }
        d *= 2;
    }
    if lane == 31 {
        unsafe { (*sums)[warp] = sum };
    }
    thread::sync_threads();
    if warp == 0 {
        let mut all = if lane < 8 { unsafe { (*sums)[lane as usize] } } else { 0 };
        let mut d = 1;
        while d < 8 {
            let other = warp::shuffle_up(all, d);
            if lane >= d {
                all += other;
            }
            d *= 2;
        }
        if lane < 8 {
            unsafe { (*sums)[lane as usize] = all };
        }
    }
    thread::sync_threads();
    let above = if warp > 0 { unsafe { (*sums)[warp - 1] } } else { 0 } + (sum - s7);
    if above < TOP as u32 && above + s7 >= TOP as u32 {
        let (k, before, count) = if above + s0 >= TOP as u32 {
            (0, 0, s0)
        } else if above + s1 >= TOP as u32 {
            (1, s0, s1 - s0)
        } else if above + s2 >= TOP as u32 {
            (2, s1, s2 - s1)
        } else if above + s3 >= TOP as u32 {
            (3, s2, s3 - s2)
        } else if above + s4 >= TOP as u32 {
            (4, s3, s4 - s3)
        } else if above + s5 >= TOP as u32 {
            (5, s4, s5 - s4)
        } else if above + s6 >= TOP as u32 {
            (6, s5, s6 - s5)
        } else {
            (7, s6, s7 - s6)
        };
        unsafe {
            (*found)[0] = (top - k) as u32;
            (*found)[1] = above + before;
            (*found)[2] = count;
        }
    }
    thread::sync_threads();
    unsafe { ((*found)[0], (*found)[1], (*found)[2]) }
}

/// The first key that a rank searches, and how many of the row's `keys` it does. The longest row has `most`.
#[inline(always)]
fn part_of(keys: i32, most: u32, rank: u32, ranks: u32) -> (i32, i32) {
    if ranks <= 1 {
        return (0, if keys > 0 { keys } else { 0 });
    }
    let pages = (((most + 63) >> 6) + ranks - 1) / ranks;
    let first = (rank * pages << 6) as i32;
    let end = ((rank + 1) * pages << 6) as i32;
    let end = if keys < end { keys } else { end };
    (first, if end > first { end - first } else { 0 })
}

macro_rules! find_entries {
    ($(#[$doc:meta])* $name:ident, [$(#[$pdl:meta])*] $starts:expr) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            $(#[$pdl])*
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                source < 4, slots.len() == top_counts.len(), tops.len() == 512 * top_counts.len(),
                entries.len() == tops.len(), top_counts.len() <= grid.x,
            ))]
            pub fn $name(
                tops: &[i32], top_counts: &[i32], slots: &[i32], pages: &[i32], mut entries: DisjointSlice<i32>,
                source: u32, pages_per_slot: u32,
            ) {
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                $starts;
                if row >= top_counts.len() {
                    return;
                }
                let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
                let count = top_counts[row];
                let mut i = thread::threadIdx_x() as usize;
                #[unroll]
                for _ in 0..2 {
                    let mut entry = -1;
                    if (i as i32) < count {
                        let key = tops[row * TOP + i];
                        if key >= 0 {
                            let page = pages[table + key as usize / PAGE];
                            if page >= 0 {
                                entry = page << 6 | key & 63;
                            }
                        }
                    }
                    put!(entries, row * TOP + i, entry);
                    i += 256;
                }
            }
        }
    };
}

find_entries! {
    /// `lctx_resolve_topk_phys_rows_kernel` (:687): the entry of the store for each key of a query, from the slot's
    /// page table, or -1. A row has `top_counts[row]` keys.
    find_entries, [] ()
}
find_entries! {
    /// `lctx_resolve_topk_phys_rows_pdl_kernel<true>` (:700): the same, started before the launch that writes the keys
    /// is done.
    find_entries_early, [#[programmatic_dependent_launch]] {
        let_the_next_kernel_start();
        wait_for_the_kernel_before();
    }
}

/// `lctx_scale_index_weights_kernel` (:785): rounds the index's weights to bf16 and divides them by 64, in place.
#[cuda_module]
pub mod scale_weights {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (weights.len() <= 256 * grid.x))]
    #[verify(no_oob_idx(weights), disjoint_writes(weights))]
    pub fn scale_weights(weights: &mut [f32]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < weights.len() {
            weights[at] = convert::bf16_to_f32(convert::f32_to_bf16_rne(weights[at])) * (1.0 / 64.0);
        }
    }
}

/// The number of a score, which has the order of the scores. Both NaNs count as -inf, and -0 as 0. No score has 0.
#[inline(always)]
pub fn rank_of(score: f32) -> u32 {
    let bits = score.to_bits();
    let bits = if bits & 0x7FFF_FFFF > 0x7F80_0000 { 0xFF80_0000 } else { bits };
    let bits = if bits << 1 == 0 { 0 } else { bits };
    bits ^ if bits >> 31 != 0 { u32::MAX } else { 1 << 31 }
}

/// `lctx_select_l20_blocks_kernel` (:850): the best 2048 blocks of eight keys of each row, in order, the last one
/// among them always. `parts` blocks of threads find the highest score of each block of keys, and a histogram of
/// these. The one that is done last picks from them. A row with fewer keys gets a count of zero, which means all.
/// `histogram` and `done` are zero before and after.
#[cuda_module]
pub mod choose_blocks {
    use super::*;

    /// Most words of 32 blocks. Each has a pair of bit masks. The keys of one bin are where they go later.
    const WORDS: usize = MOST_KEYS / BLOCK / 32;
    const LIVE: usize = 2 * WORDS;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, parts >= 1, counts.len() == positions.len(), chosen.len() == 2048 * positions.len(),
        parts <= grid.x, positions.len() <= grid.y,
    ))]
    pub fn choose_blocks(
        scores: &[u32], stride: u32, positions: &[i32], ratio: u32, mut chosen: DisjointSlice<i32, Grid>,
        mut counts: DisjointSlice<i32, Grid>, mut maxima: DisjointSlice<u32, Grid>,
        mut histogram: DisjointSlice<u32, Grid>, mut done: DisjointSlice<u32, Grid>, parts: u32,
    ) {
        static mut COUNTS: SharedArray<u32, BINS> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<u32, LIVE, 8> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 2> = SharedArray::UNINIT;
        static mut KEPT: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut LAST: SharedArray<bool, 1> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let row = thread::blockIdx_y() as usize;
        let thread = thread::threadIdx_x() as usize;
        let (lane, warp) = (thread & 31, thread >> 5);
        let keys = keys_before(positions[row], ratio);
        if keys < BLOCK_KEYS as i32 {
            if part == 0 && thread == 0 {
                put!(counts, row, 0);
            }
            return;
        }
        let last = (keys as usize - 1) / BLOCK;
        let n = last + 1;
        let (row_scores, row_maxima) = (row * stride as usize, row * (stride as usize / BLOCK));
        let histogram_of: *mut [u32; BINS] = shared!(COUNTS);
        let (totals, found): (*mut [u32; 8], *mut [u32; 2]) = (shared!(TOTALS), shared!(FOUND));
        let kept: *mut [u32; 1] = shared!(KEPT);
        let mut i = thread;
        while i < BINS {
            unsafe { COUNTS[i] = 0 };
            i += 256;
        }
        thread::sync_threads();
        // The highest score counts even if all of a block's are -inf. Then it is 0, so that there always are enough.
        let each = (n + parts as usize - 1) / parts as usize;
        let each = (each + 255) & !255;
        let end = if (part + 1) * each < n { (part + 1) * each } else { n };
        let mut block = part * each + thread;
        while block < end {
            let most = if block == last {
                u32::MAX
            } else {
                let none = rank_of(f32::NEG_INFINITY);
                let mut best = none;
                #[unroll]
                for j in 0..BLOCK {
                    let score = scores[row_scores + block * BLOCK + j];
                    best = if score > best { score } else { best };
                }
                if best == none { 0 } else { best }
            };
            put!(maxima, row_maxima + block, most);
            add(histogram_of, (most >> 21) as usize, 1);
            block += 256;
        }
        thread::sync_threads();
        let mut i = thread;
        while i < BINS {
            let count = unsafe { COUNTS[i] };
            if count != 0 {
                add_global!(histogram, row * BINS + i, count);
            }
            i += 256;
        }
        fence::threadfence();
        thread::sync_threads();
        if thread == 0 {
            let is_last = add_global!(done, row, 1) == parts - 1;
            unsafe { LAST[0] = is_last };
            if is_last {
                put!(done, row, 0);
            }
        }
        thread::sync_threads();
        if !unsafe { LAST[0] } {
            return;
        }
        fence::threadfence();

        let mut i = thread;
        while i < BINS {
            unsafe { COUNTS[i] = take!(histogram, row * BINS + i) };
            put!(histogram, row * BINS + i, 0);
            i += 256;
        }
        if thread == 0 {
            unsafe { KEPT[0] = 0 };
        }
        thread::sync_threads();
        let search = Search { pivot: 0, need: BLOCKS as u32 };
        let mut search = search.digit::<11>(histogram_of, totals, found, 21);
        // Keeps the maxima in that bin, in any order.
        let mut i = thread - lane;
        while i < n {
            let key = if i + lane < n { take!(maxima, row_maxima + i + lane) } else { 0 };
            let on = key != 0 && (key ^ search.pivot) >> 21 == 0;
            let mask = warp::ballot(on);
            if mask != 0 {
                let at = if lane == 0 { add(kept, 0, mask.count_ones()) } else { 0 };
                let at = warp::shuffle(at, 0) + (mask & ((1 << lane) - 1)).count_ones();
                if on && (at as usize) < LIVE {
                    unsafe { KEYS[at as usize] = key };
                }
            }
            i += 256;
        }
        thread::sync_threads();
        // A pivot of zero means that there are fewer blocks than 2048 above -inf.
        if search.pivot != 0 {
            let live = unsafe { KEPT[0] } as usize;
            let fits = live <= LIVE;
            let mut key = |i: usize| if fits { unsafe { KEYS[i] } } else { take!(maxima, row_maxima + i) };
            let n = if fits { live } else { n };
            search = search.refine::<11>(histogram_of, totals, found, 10, n, &mut key);
            search = search.refine::<10>(histogram_of, totals, found, 0, n, &mut key);
        }
        thread::sync_threads();

        // For each 32 blocks, which are above the pivot and which at it. The blocks before them are counted in pairs of
        // such words, those above in the lower 12 bits.
        let words = (n + 31) >> 5;
        let each = (words + 511) / 512;
        let mut word = warp;
        while word < each * 512 {
            let block = word * 32 + lane;
            let key = if block < n { take!(maxima, row_maxima + block) } else { 0 };
            let above = warp::ballot(key > search.pivot);
            let equal = warp::ballot(key != 0 && key == search.pivot);
            if lane == 0 {
                unsafe { *cast!(KEYS, Pair, 2, word) = Pair(above, equal) };
            }
            word += 8;
        }
        thread::sync_threads();
        let count = |pair: Pair, of: u32| (pair.0 & of).count_ones() | (pair.1 & of).count_ones() << 12;
        let mut sum = 0;
        let mut j = 0;
        while j < each {
            let at = thread * each + j;
            unsafe {
                COUNTS[at] = sum;
                sum += count(*cast!(KEYS, Pair, 2, 2 * at), u32::MAX);
                sum += count(*cast!(KEYS, Pair, 2, 2 * at + 1), u32::MAX);
            }
            j += 1;
        }
        let base = sum_before(sum, totals);
        if thread == 255 {
            let all = base + sum;
            let equal = all >> 12;
            put!(counts, row, ((all & 4095) + if equal < search.need { equal } else { search.need }) as i32);
        }
        let mut j = 0;
        while j < each {
            unsafe { COUNTS[thread * each + j] += base };
            j += 1;
        }
        thread::sync_threads();
        let bit = 1u32 << lane;
        let mut word = warp;
        while word < words {
            let pair = unsafe { *cast!(KEYS, Pair, 2, word) };
            if (pair.0 | pair.1) & bit != 0 {
                let mut before = unsafe { COUNTS[word >> 1] } + count(pair, bit - 1);
                if word & 1 != 0 {
                    before += count(unsafe { *cast!(KEYS, Pair, 2, word - 1) }, u32::MAX);
                }
                let equal = before >> 12;
                if pair.0 & bit != 0 || equal < search.need {
                    let at = (before & 4095) + if equal < search.need { equal } else { search.need };
                    put!(chosen, row * BLOCKS + at as usize, (word * 32 + lane) as i32);
                }
            }
            word += 8;
        }
    }
}

/// `lctx_radix_topk_filter_kernel` (:1440): gives the keys whose bin is above that of the 512th, in any order, and
/// their scores if `values` isn't empty. The keys in its bin go to `tie_ranks` and `tie_places` if these have room for
/// them. If not, the next 11 bits of their scores are counted in `finer`. `parts` blocks share a row. Rows of up to 512
/// keys are left alone. `taken` and `tied` count the keys of both kinds.
#[cuda_module]
pub mod filter_keys {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, ranks >= 1, rank < ranks, parts >= 1, tops.len() == 512 * positions.len(), parts <= grid.x,
        positions.len() <= grid.y,
    ))]
    pub fn filter_keys(
        scores: &[Quad], histogram: &[u32], positions: &[i32], mut tops: DisjointSlice<i32, Grid>,
        mut values: DisjointSlice<f32, Grid>, mut taken: DisjointSlice<u32, Grid>,
        mut tie_ranks: DisjointSlice<u32, Grid>, mut tie_places: DisjointSlice<i32, Grid>,
        mut tied: DisjointSlice<u32, Grid>, mut finer: DisjointSlice<u32, Grid>, most_keys: u32, ratio: u32,
        stride: u32, parts: u32, rank: u32, ranks: u32,
    ) {
        static mut COUNTS: SharedArray<u32, BINS> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 3> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let row = thread::blockIdx_y() as usize;
        if row >= positions.len() || part >= parts as usize {
            return;
        }
        let (first, keys) = part_of(keys_before(positions[row], ratio), most_keys, rank, ranks);
        if keys <= TOP as i32 {
            return;
        }
        let keys = keys as usize;
        let thread = thread::threadIdx_x() as usize;
        let lane = thread as u32 & 31;
        let (bin, _, ties) = last_bin(|i| histogram[row * BINS + i], shared!(SUMS), shared!(FOUND));
        let row_scores = row * (stride as usize / 4);
        let quads = keys >> 2;
        let each = (quads + parts as usize - 1) / parts as usize;
        let start = part * each;
        let end = if start + each < quads { start + each } else { quads };
        let room = ties as usize <= TIES;
        let counts: *mut [u32; BINS] = shared!(COUNTS);
        if !room {
            let mut i = thread;
            while i < BINS {
                unsafe { COUNTS[i] = 0 };
                i += 256;
            }
            thread::sync_threads();
        }
        let mut take = |score: u32, key: i32, is: bool| {
            let above = is && score >> 21 > bin;
            let equal = is && score >> 21 == bin;
            let mask = warp::ballot(above);
            if mask != 0 {
                let base = if lane == 0 { add_global!(taken, row, mask.count_ones()) } else { 0 };
                let base = warp::shuffle(base, 0);
                if above {
                    let at = (base + (mask & ((1 << lane) - 1)).count_ones()) as usize;
                    if at < TOP {
                        put!(tops, row * TOP + at, key);
                        if values.len() > 0 {
                            put!(values, row * TOP + at, score_of(score));
                        }
                    }
                }
            }
            if room {
                let mask = warp::ballot(equal);
                if mask != 0 {
                    let base = if lane == 0 { add_global!(tied, row, mask.count_ones()) } else { 0 };
                    let base = warp::shuffle(base, 0);
                    if equal {
                        let at = (base + (mask & ((1 << lane) - 1)).count_ones()) as usize;
                        if at < TIES {
                            put!(tie_ranks, row * TIES + at, score);
                            put!(tie_places, row * TIES + at, key);
                        }
                    }
                }
            } else if equal {
                add(counts, (score >> 10) as usize & (BINS - 1), 1);
            }
        };
        let rounded = if end > start { (end - start + 255) & !255 } else { 0 };
        let mut i = start + thread;
        while i < start + rounded {
            let is = i < end;
            let four = if is { scores[row_scores + i] } else { ds41_common::NOTHING };
            let key = first + (i << 2) as i32;
            take(four.0, key, is);
            take(four.1, key + 1, is);
            take(four.2, key + 2, is);
            take(four.3, key + 3, is);
            i += 256;
        }
        // The first part also has the last few keys, which don't fill four.
        if part == 0 && thread < 32 {
            let at = (quads << 2) + thread;
            let is = at < keys;
            let score = if is {
                let four = scores[row_scores + quads];
                if thread == 0 { four.0 } else if thread == 1 { four.1 } else { four.2 }
            } else {
                0
            };
            take(score, first + at as i32, is);
        }
        if !room {
            thread::sync_threads();
            let mut i = thread;
            while i < BINS {
                let count = unsafe { COUNTS[i] };
                if count != 0 {
                    add_global!(finer, row * BINS + i, count);
                }
                i += 256;
            }
        }
    }
}

/// What `finish` keeps in shared memory.
struct Room {
    ranks: *mut [u32; TIES],
    places: *mut [i32; TIES],
    top: *mut [i32; TOP],
    values: *mut [f32; TOP],
    sums: *mut [u32; 8],
    found: *mut [u32; 3],
    /// The digits found for the pivot and the keys above them, two of each. Then how many keys are in `top`.
    digits: *mut [u32; 5],
}

/// Picks the rest of a row's keys after `filter_keys`, and leaves the workspace as zeros again. Gives the keys that
/// this rank has. The result is in `room`, in any order, unless the row has no more than 512 keys: these it leaves
/// alone. `VALUES` is whether scores are wanted too.
#[inline(always)]
fn finish<const VALUES: bool>(
    scores: &[u32], histogram: &mut DisjointSlice<u32>, finer: &mut DisjointSlice<u32>, tie_ranks: &[u32],
    tie_places: &[i32], tied: &mut DisjointSlice<u32>, tops: &mut DisjointSlice<i32>,
    values: Option<&mut DisjointSlice<f32>>, row: usize, first: i32, keys: usize, room: &Room,
) {
    let thread = thread::threadIdx_x() as usize;
    let (bin, above, ties) = last_bin(|i| take!(histogram, row * BINS + i), room.sums, room.found);
    let above = above as usize;
    let mut i = thread;
    while i < above {
        unsafe { (*room.top)[i] = take!(tops, row * TOP + i) };
        i += 256;
    }
    if let Some(values) = values {
        let mut i = thread;
        while i < above {
            unsafe { (*room.values)[i] = take!(values, row * TOP + i) };
            i += 256;
        }
    }
    if ties as usize <= TIES {
        // Sorts the keys of the last bin.
        let count = take!(tied, row) as usize;
        let mut log = 6;
        while 1 << log < count && 1 << log < TIES {
            log += 1;
        }
        let mut i = thread;
        while i < 1 << log {
            let (rank, at) = if i < count { (tie_ranks[row * TIES + i], tie_places[row * TIES + i]) } else { (0, -1) };
            unsafe {
                (*room.ranks)[i] = rank;
                (*room.places)[i] = at;
            }
            i += 256;
        }
        thread::sync_threads();
        let mut k = 1;
        while k <= log {
            let mut j = k;
            while j > 0 {
                j -= 1;
                let mut i = thread;
                while i < 1 << (log - 1) {
                    let a = lower(i, j);
                    let b = a + (1 << j);
                    unsafe {
                        let (rank_a, rank_b) = ((*room.ranks)[a], (*room.ranks)[b]);
                        let (at_a, at_b) = ((*room.places)[a], (*room.places)[b]);
                        if (a & 1 << k == 0) != before(rank_a, at_a, rank_b, at_b) {
                            (*room.ranks)[a] = rank_b;
                            (*room.ranks)[b] = rank_a;
                            (*room.places)[a] = at_b;
                            (*room.places)[b] = at_a;
                        }
                    }
                    i += 256;
                }
                thread::sync_threads();
            }
            k += 1;
        }
        let mut i = thread;
        while i < TOP - above {
            unsafe {
                (*room.top)[above + i] = (*room.places)[i];
                if VALUES {
                    (*room.values)[above + i] = score_of((*room.ranks)[i]);
                }
            }
            i += 256;
        }
        thread::sync_threads();
        return;
    }

    // Too many keys are in the last bin. Finds the pivot's next 11 bits, and then its last 10.
    let digits = room.digits;
    if thread == 0 {
        let mut sum = above as u32;
        let mut b = BINS;
        let mut digit = 0;
        while b > 0 {
            b -= 1;
            let count = take!(finer, row * BINS + b);
            if sum + count >= TOP as u32 {
                digit = b as u32;
                break;
            }
            sum += count;
        }
        unsafe {
            (*digits)[0] = digit;
            (*digits)[1] = sum;
            (*digits)[4] = above as u32;
        }
    }
    let mut i = thread;
    while i < 1024 {
        unsafe { (*room.ranks)[i] = 0 };
        i += 256;
    }
    thread::sync_threads();
    let keep = move |score: u32, key: i32| {
        let at = add(digits, 4, 1) as usize;
        if at < TOP {
            unsafe {
                (*room.top)[at] = key;
                if VALUES {
                    (*room.values)[at] = score_of(score);
                }
            }
        }
    };
    let prefix = bin << 11 | unsafe { (*digits)[0] };
    let mut i = thread;
    while i < keys {
        let score = scores[i];
        if score >> 21 == bin {
            if score >> 10 > prefix {
                keep(score, first + i as i32);
            } else if score >> 10 == prefix {
                add(room.ranks, score as usize & 1023, 1);
            }
        }
        i += 256;
    }
    thread::sync_threads();
    if thread == 0 {
        unsafe {
            let mut sum = (*digits)[1];
            let mut b = 1024;
            let mut digit = 0;
            while b > 0 {
                b -= 1;
                let count = (*room.ranks)[b];
                if sum + count >= TOP as u32 {
                    digit = b as u32;
                    break;
                }
                sum += count;
            }
            (*digits)[2] = digit;
            (*digits)[3] = sum;
        }
    }
    thread::sync_threads();
    let (digit, above) = unsafe { ((*digits)[2], (*digits)[3]) };
    let pivot = prefix << 10 | digit;
    let need = TOP as u32 - above;
    // If all keys with the pivot's score are wanted, they are taken now. Else they are, below, by their places.
    let all = unsafe { (*room.ranks)[digit as usize] } == need;
    let mut i = thread;
    while i < keys {
        let score = scores[i];
        if score >> 10 == prefix && (score > pivot || all && score == pivot) {
            keep(score, first + i as i32);
        }
        i += 256;
    }
    thread::sync_threads();
    if thread == 0 {
        unsafe { (*digits)[4] = 0 };
    }
    thread::sync_threads();
    let (lane, warp) = (thread as u32 & 31, thread >> 5);
    let mut base = 0;
    while !all && base < keys {
        let seen = unsafe { (*digits)[4] };
        if seen >= need {
            break;
        }
        let at = base + thread;
        let is = at < keys && scores[at] == pivot;
        let mask = warp::ballot(is);
        if lane == 0 {
            unsafe { (*room.sums)[warp] = mask.count_ones() };
        }
        thread::sync_threads();
        let mut before = 0;
        let mut w = 0;
        while w < warp {
            before += unsafe { (*room.sums)[w] };
            w += 1;
        }
        if is {
            let rank = seen + before + (mask & ((1 << lane) - 1)).count_ones();
            if rank < need {
                unsafe {
                    (*room.top)[(above + rank) as usize] = first + at as i32;
                    if VALUES {
                        (*room.values)[(above + rank) as usize] = score_of(pivot);
                    }
                }
            }
        }
        thread::sync_threads();
        if thread == 0 {
            let mut sum = 0;
            let mut w = 0;
            while w < 8 {
                sum += unsafe { (*room.sums)[w] };
                w += 1;
            }
            unsafe { (*digits)[4] = seen + sum };
        }
        thread::sync_threads();
        base += 256;
    }
    let mut i = thread;
    while i < BINS {
        put!(finer, row * BINS + i, 0);
        i += 256;
    }
}

/// Makes the histogram and the counts of a row zero again.
#[inline(always)]
fn clear(
        histogram: &mut DisjointSlice<u32>, taken: &mut DisjointSlice<u32>, tied: &mut DisjointSlice<u32>, row: usize,
    ) {
    let thread = thread::threadIdx_x() as usize;
    let mut i = thread;
    while i < BINS {
        put!(histogram, row * BINS + i, 0);
        i += 256;
    }
    if thread == 0 {
        put!(taken, row, 0);
        put!(tied, row, 0);
    }
}

/// `lctx_radix_topk_finalize_kernel<512, false>` (:1568): the best 512 keys of each row after `filter_keys`, in order.
/// A row of up to 512 keys gets them all. A row of the layer that picks blocks gets a count of zero blocks if it is too
/// short for them. `block_counts` may be empty.
#[cuda_module]
pub mod finish_keys {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, tops.len() == 512 * positions.len(), top_counts.len() == positions.len(), positions.len() <= grid.x,
    ))]
    pub fn finish_keys(
        scores: &[u32], mut histogram: DisjointSlice<u32>, mut finer: DisjointSlice<u32>, tie_ranks: &[u32],
        tie_places: &[i32], mut taken: DisjointSlice<u32>, mut tied: DisjointSlice<u32>, positions: &[i32],
        mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>,
        layer: i32, ratio: u32, stride: u32,
    ) {
        static mut RANKS: SharedArray<u32, TIES> = SharedArray::UNINIT;
        static mut PLACES: SharedArray<i32, TIES> = SharedArray::UNINIT;
        static mut CHOSEN: SharedArray<i32, TOP> = SharedArray::UNINIT;
        static mut NO_VALUES: SharedArray<f32, TOP> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 3> = SharedArray::UNINIT;
        static mut DIGITS: SharedArray<u32, 5> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= positions.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let all = keys_before(positions[row], ratio);
        let keys = if all > 0 { all } else { 0 };
        if keys <= TOP as i32 {
            if thread == 0 {
                put!(top_counts, row, keys);
                if layer == BLOCK_LAYER && block_counts.len() > 0 {
                    put!(block_counts, row, 0);
                }
            }
            let mut i = thread;
            while (i as i32) < keys {
                put!(tops, row * TOP + i, i as i32);
                i += 256;
            }
            return;
        }
        let keys = keys as usize;
        let room = Room {
            ranks: shared!(RANKS), places: shared!(PLACES), top: shared!(CHOSEN), values: shared!(NO_VALUES),
            sums: shared!(SUMS), found: shared!(FOUND), digits: shared!(DIGITS),
        };
        let first = row * stride as usize;
        let row_scores = &scores[first..first + keys];
        finish::<false>(
            row_scores, &mut histogram, &mut finer, tie_ranks, tie_places, &mut tied, &mut tops,
            None, row, 0, keys, &room,
        );
        sort_places::<256>(room.top, thread, true);
        let (first, second) = unsafe { (CHOSEN[thread], CHOSEN[256 + thread]) };
        put!(tops, row * TOP + thread, first);
        put!(tops, row * TOP + 256 + thread, second);
        if thread == 0 {
            put!(top_counts, row, TOP as i32);
            if layer == BLOCK_LAYER && keys < BLOCK_KEYS && block_counts.len() > 0 {
                put!(block_counts, row, 0);
            }
        }
        clear(&mut histogram, &mut taken, &mut tied, row);
    }
}

/// `lctx_radix_topk_finalize_kernel<512, true>` (:1568): the best 512 keys of a rank's part of each row after
/// `filter_keys`, the best first, with their scores. Where there are fewer, -1 and -inf follow them.
#[cuda_module]
pub mod finish_part {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, ranks >= 1, rank < ranks, tops.len() == 512 * positions.len(), values.len() == tops.len(),
        positions.len() <= grid.x,
    ))]
    pub fn finish_part(
        scores: &[u32], mut histogram: DisjointSlice<u32>, mut finer: DisjointSlice<u32>, tie_ranks: &[u32],
        tie_places: &[i32], mut taken: DisjointSlice<u32>, mut tied: DisjointSlice<u32>, positions: &[i32],
        mut tops: DisjointSlice<i32>, mut values: DisjointSlice<f32>, most_keys: u32, ratio: u32, stride: u32,
        rank: u32, ranks: u32,
    ) {
        static mut RANKS: SharedArray<u32, TIES> = SharedArray::UNINIT;
        static mut PLACES: SharedArray<i32, TIES> = SharedArray::UNINIT;
        static mut CHOSEN: SharedArray<i32, TOP> = SharedArray::UNINIT;
        static mut VALUES: SharedArray<f32, TOP> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 3> = SharedArray::UNINIT;
        static mut DIGITS: SharedArray<u32, 5> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= positions.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (first, keys) = part_of(keys_before(positions[row], ratio), most_keys, rank, ranks);
        let keys = keys as usize;
        let start = row * stride as usize;
        let room = Room {
            ranks: shared!(RANKS), places: shared!(PLACES), top: shared!(CHOSEN), values: shared!(VALUES),
            sums: shared!(SUMS), found: shared!(FOUND), digits: shared!(DIGITS),
        };
        if keys <= TOP {
            #[unroll]
            for half in 0..2 {
                let i = half * 256 + thread;
                let (value, key) =
                    if i < keys { (score_of(scores[start + i]), first + i as i32) } else { (f32::NEG_INFINITY, -1) };
                unsafe {
                    VALUES[i] = value;
                    CHOSEN[i] = key;
                }
            }
            thread::sync_threads();
        } else {
            finish::<true>(
                &scores[start..start + keys], &mut histogram, &mut finer, tie_ranks, tie_places, &mut tied, &mut tops,
                Some(&mut values), row, first, keys, &room,
            );
        }
        sort_best::<TOP, 256>(room.values, room.top, thread, true);
        #[unroll]
        for half in 0..2 {
            let i = half * 256 + thread;
            let (value, key) = unsafe { (VALUES[i], CHOSEN[i]) };
            put!(values, row * TOP + i, value);
            put!(tops, row * TOP + i, key);
        }
        clear(&mut histogram, &mut taken, &mut tied, row);
    }
}

/// `lctx_csa2_tp4_merge_top512_kernel<true>` (:1880): the best 512 keys of each row from the sorted lists of all ranks,
/// in order. `values` and `places` have rank after rank. The rest is as in `finish_keys`.
#[cuda_module]
pub mod merge_ranks {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, ranks >= 1, tops.len() == 512 * positions.len(), top_counts.len() == positions.len(),
        values.len() == places.len(), positions.len() <= grid.x,
    ))]
    pub fn merge_ranks(
        values: &[f32], places: &[i32], positions: &[i32], mut tops: DisjointSlice<i32>,
        mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>, layer: i32, ratio: u32, ranks: u32,
    ) {
        static mut VALUES: SharedArray<f32, TOP> = SharedArray::UNINIT;
        static mut PLACES: SharedArray<i32, TOP> = SharedArray::UNINIT;
        static mut NEXT_VALUES: SharedArray<f32, TOP> = SharedArray::UNINIT;
        static mut NEXT_PLACES: SharedArray<i32, TOP> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= positions.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let keys = keys_before(positions[row], ratio);
        if keys <= TOP as i32 {
            if thread == 0 {
                put!(top_counts, row, keys);
                if layer == BLOCK_LAYER {
                    put!(block_counts, row, 0);
                }
            }
            let mut i = thread;
            while (i as i32) < keys {
                put!(tops, row * TOP + i, i as i32);
                i += 256;
            }
            return;
        }
        #[unroll]
        for half in 0..2 {
            let i = half * 256 + thread;
            unsafe {
                VALUES[i] = values[row * TOP + i];
                PLACES[i] = places[row * TOP + i];
            }
        }
        thread::sync_threads();
        let mut rank = 1;
        while rank < ranks as usize {
            let from = (rank * positions.len() + row) * TOP;
            #[unroll]
            for half in 0..2 {
                let i = half * 256 + thread;
                unsafe {
                    NEXT_VALUES[i] = values[from + i];
                    NEXT_PLACES[i] = places[from + i];
                }
            }
            thread::sync_threads();
            merge_best::<TOP, 256>(
                shared!(VALUES), shared!(PLACES), shared!(NEXT_VALUES), shared!(NEXT_PLACES), thread, true,
            );
            rank += 1;
        }
        sort_places::<256>(shared!(PLACES), thread, true);
        let (first, second) = unsafe { (PLACES[thread], PLACES[256 + thread]) };
        put!(tops, row * TOP + thread, first);
        put!(tops, row * TOP + 256 + thread, second);
        if thread == 0 {
            put!(top_counts, row, TOP as i32);
            if layer == BLOCK_LAYER && keys < BLOCK_KEYS as i32 && block_counts.len() > 0 {
                put!(block_counts, row, 0);
            }
        }
    }
}

/// How many keys the chosen blocks have for a row that has `keys`. Without blocks they are all there, up to the limit.
#[inline(always)]
pub fn candidates(blocks: i32, keys: i32) -> i32 {
    if blocks == 0 {
        if keys <= BLOCK_KEYS as i32 { keys } else { 0 }
    } else {
        (blocks - 1) * 8 + (keys - 1 & 7) + 1
    }
}

/// Gives the best 512 of a row's `n` keys to `keep`, with their places among these, in the order of the keys. A thread
/// has every 256th of their numbers. `search` has found the 512th from the top. `then` runs before the last barrier.
#[device]
pub fn keep_best<Then: FnOnce(), Keep: FnMut(usize, usize)>(
    keys: &[u32; BLOCK_KEYS / 256], n: usize, search: Search, totals: *mut [u32; 8], masks: *mut [Pair; WORDS],
    before: *mut [u32; WORDS], then: Then, mut keep: Keep,
) {
    let thread = thread::threadIdx_x() as usize;
    let (lane, warp) = (thread & 31, thread >> 5);
    // For each 32 keys, which are above the pivot and which at it. Then how many of both are before them, those at the
    // pivot in the upper half.
    #[unroll]
    for j in 0..BLOCK_KEYS / 256 {
        let above = warp::ballot(keys[j] > search.pivot);
        let equal = warp::ballot(keys[j] == search.pivot);
        if lane == 0 {
            unsafe { (*masks)[j * 8 + warp] = Pair(above, equal) };
        }
    }
    thread::sync_threads();
    let first = thread * (WORDS / 256);
    let mut sum = 0;
    #[unroll]
    for j in 0..WORDS / 256 {
        unsafe {
            let masks = (*masks)[first + j];
            (*before)[first + j] = sum;
            sum += masks.0.count_ones() | masks.1.count_ones() << 16;
        }
    }
    let base = sum_before(sum, totals);
    #[unroll]
    for j in 0..WORDS / 256 {
        unsafe { (*before)[first + j] += base };
    }
    then();
    thread::sync_threads();
    let bit = 1u32 << lane;
    let mut word = warp;
    while word * 32 < n {
        let masks = unsafe { (*masks)[word] };
        let before = unsafe { (*before)[word] }
            + ((masks.0 & (bit - 1)).count_ones() | (masks.1 & (bit - 1)).count_ones() << 16);
        let equal = before >> 16;
        if masks.0 & bit != 0 || masks.1 & bit != 0 && equal < search.need {
            let at = (before & 0xFFFF) + if equal < search.need { equal } else { search.need };
            keep(at as usize, word * 32 + lane);
        }
        word += 8;
    }
}

/// `lctx_cand_radix_kernel` (:4960): the best 512 keys of each row among those of its chosen blocks, in order. The
/// keys' scores are in `low` and, from 8192 on, in `high`. A row without blocks has its first keys there.
#[cuda_module]
pub mod choose_candidates {
    use super::*;

    /// Keys for each thread, and most keys that are kept apart.
    const EACH: usize = BLOCK_KEYS / 256;
    const LIVE: usize = 8192;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, counts.len() == positions.len(), low.len() == high.len(), tops.len() == 512 * positions.len(),
        top_counts.len() == positions.len(), positions.len() <= grid.x,
    ))]
    pub fn choose_candidates(
        low: &[u32], high: &[u32], blocks: &[i32], counts: &[i32], positions: &[i32], ratio: u32,
        mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>,
    ) {
        static mut COUNTS: SharedArray<u32, BINS> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<u32, LIVE> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 2> = SharedArray::UNINIT;
        static mut KEPT: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut MASKS: SharedArray<Pair, WORDS> = SharedArray::UNINIT;
        static mut BEFORE: SharedArray<u32, WORDS> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let n = candidates(counts[row], keys_before(positions[row], ratio));
        if thread == 0 {
            put!(top_counts, row, if n < TOP as i32 { n } else { TOP as i32 });
        }
        let n = if n > 0 { n as usize } else { 0 };
        let place = |i: usize| {
            if counts[row] != 0 { blocks[row * BLOCKS + (i >> 3)] * 8 + (i & 7) as i32 } else { i as i32 }
        };
        if n <= TOP {
            let mut i = thread;
            while i < n {
                put!(tops, row * TOP + i, place(i));
                i += 256;
            }
            return;
        }
        let score = |i: usize| if i < HALF { low[row * HALF + i] } else { high[row * HALF + i - HALF] };
        let mut keys = [0u32; EACH];
        #[unroll]
        for j in 0..EACH {
            let i = j * 256 + thread;
            keys[j] = if i >= n { 0 } else { score(i) };
        }
        let histogram: *mut [u32; BINS] = shared!(COUNTS);
        let (totals, found): (*mut [u32; 8], *mut [u32; 2]) = (shared!(TOTALS), shared!(FOUND));
        let mut i = thread;
        while i < BINS {
            unsafe { COUNTS[i] = 0 };
            i += 256;
        }
        thread::sync_threads();
        #[unroll]
        for j in 0..EACH {
            if keys[j] != 0 {
                add(histogram, (keys[j] >> 21) as usize, 1);
            }
        }
        thread::sync_threads();
        let search = Search { pivot: 0, need: TOP as u32 };
        let search = search.digit::<11>(histogram, totals, found, 21);
        // Keeps the keys of that bin, in any order. If they are too many, the search goes over all again.
        let on = |key: u32| key != 0 && (key ^ search.pivot) >> 21 == 0;
        let mut mine = 0;
        #[unroll]
        for j in 0..EACH {
            mine += on(keys[j]) as u32;
        }
        let mut at = sum_before(mine, totals) as usize;
        if thread == 255 {
            unsafe { KEPT[0] = at as u32 + mine };
        }
        #[unroll]
        for j in 0..EACH {
            if on(keys[j]) {
                if at < LIVE {
                    unsafe { KEYS[at] = keys[j] };
                }
                at += 1;
            }
        }
        thread::sync_threads();
        let live = unsafe { KEPT[0] } as usize;
        let fits = live <= LIVE;
        let mut key = |i: usize| if fits { unsafe { KEYS[i] } } else { score(i) };
        let count = if fits { live } else { n };
        let search = search.refine::<11>(histogram, totals, found, 10, count, &mut key);
        let search = search.refine::<10>(histogram, totals, found, 0, count, &mut key);

        keep_best(&keys, n, search, totals, shared!(MASKS), shared!(BEFORE), || (), |at, i| {
            put!(tops, row * TOP + at, place(i))
        });
    }
}

/// `lctx_decode_cutoffs_kernel<512>` (:5551): for each row, the scale that a page needs for one of its keys to come
/// among the best 512, after the first 2048 keys of a rank have been scored. Pages with lower scales can be left out.
/// Zero means that none can. A row that is scored alone, by `groups`, needs none and is left as it is.
#[cuda_module]
pub mod find_cutoffs {
    use super::*;

    /// A scale that is far from 1 or no number at all makes the bound useless. It counts as the highest one.
    fn sound(scale: u32) -> i32 {
        if scale >= 95 && scale <= 159 { scale as i32 } else { 255 }
    }

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, queries.len() == positions.len(), weights.len() == 32 * positions.len(), positions.len() <= grid.x,
    ))]
    pub fn find_cutoffs(
        histogram: &[u32], queries: &[Query], weights: &[f32], positions: &[i32], ratio: u32, first_key: i32,
        rank_keys: i32, mut cutoffs: DisjointSlice<i32>, groups: &[Groups],
    ) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 3> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if groups.len() > 0 {
            // A thread for each group looks for the row.
            let groups = &groups[0];
            let mut alone = false;
            if thread < groups.count as usize {
                let (first, end) = (groups.first[thread] as usize, groups.first[thread + 1] as usize);
                alone = first <= row && row < end && end - first <= 1;
            }
            if sync_any(alone) {
                return;
            }
        }
        if rank_keys <= SEEDS || keys_before(positions[row], ratio) - first_key <= SEEDS {
            if thread == 0 {
                put!(cutoffs, row, 0);
            }
            return;
        }
        let (bin, _, _) = last_bin(|i| histogram[row * BINS + i], shared!(SUMS), shared!(FOUND));
        if thread < HEADS {
            // The outer bins have the infinities, of either sign.
            let odd = warp::any(
                thread < 4 && (histogram[row * BINS + thread] != 0 || histogram[row * BINS + BINS - 1 - thread] != 0),
            );
            let least = if odd { 0 } else { bin << 21 };
            let four = queries[row].scales[thread];
            let mut scale = 0;
            #[unroll]
            for b in 0..4 {
                let s = sound(four >> (8 * b) & 255);
                scale = if s > scale { s } else { scale };
            }
            let exponent = (weights[row * HEADS + thread].to_bits() >> 23 & 255) as i32 - 126;
            let exponent = if exponent < -32 { -32 } else { exponent };
            let scale = warp::redux_sync_max_i32(u32::MAX, scale);
            let exponent = warp::redux_sync_max_i32(u32::MAX, exponent);
            if thread == 0 {
                // A score is at most 2 ** (18 + the exponents of the weight, of the query's scale and of the key's
                // scale), and rounding adds less than a factor of two.
                let cutoff = if least < 0x8080_0000 || least >= 0xFF80_0000 || scale == 255 || exponent > 32 {
                    0
                } else {
                    let limit = (least >> 23 & 255) as i32 - 127 - 19 - (scale - 127) - exponent + 127;
                    if limit < 0 { 0 } else if limit > 255 { 255 } else { limit }
                };
                put!(cutoffs, row, cutoff);
            }
        }
    }
}

/// 32 bf16 values as e2m1 codes, and the scale that they share.
#[inline(always)]
pub fn pack_group(four: [Quad; 4]) -> (Quad, u32) {
    let larger = |most: u32, it: Quad| {
        largest_x2(largest_x2(largest_x2(largest_x2(most, it.0), it.1), it.2), it.3)
    };
    let most = larger(larger(larger(larger(0, four[0]), four[1]), four[2]), four[3]);
    let (a, b) = convert::cvt_f32x2_bf16x2(most);
    let scale = scale_for_fp4(a.max(b));
    let by = inverse(scale);
    let codes = |it: Quad| {
        let ((a, b), (c, d)) = (convert::cvt_f32x2_bf16x2(it.0), convert::cvt_f32x2_bf16x2(it.1));
        let ((e, f), (g, h)) = (convert::cvt_f32x2_bf16x2(it.2), convert::cvt_f32x2_bf16x2(it.3));
        fp4x8([a * by, b * by, c * by, d * by, e * by, f * by, g * by, h * by])
    };
    (Quad(codes(four[0]), codes(four[1]), codes(four[2]), codes(four[3])), scale)
}

/// `lctx_pack_iq_bf16_to_mxf4_kernel` (:4360): packs the index's queries as e2m1 codes, with a scale for each 32 of
/// them. `rounded` gets the values that the codes stand for, if it isn't empty.
#[cuda_module]
pub mod pack_queries {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        values.len() == 512 * packed.len(), packed.len() <= grid.x,
    ))]
    pub fn pack_queries(values: &[Quad], mut packed: DisjointSlice<Query>, mut rounded: DisjointSlice<Quad>) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= packed.len() {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (head, part) = (thread >> 2, thread & 3);
        let from = (row * HEADS + head) * 16 + part * 4;
        let four = [values[from], values[from + 1], values[from + 2], values[from + 3]];
        let (codes, scale) = pack_group(four);
        let to: *mut Query = place!(packed, row, 1);
        unsafe {
            *((&raw mut (*to).values[head][part * 4]) as *mut Quad) = codes;
            *((&raw mut (*to).scales[head]) as *mut u8).add(part) = scale as u8;
        }
        if rounded.len() > 0 {
            #[unroll]
            for i in 0..4 {
                put!(rounded, from + i, of_fp4x8([codes.0, codes.1, codes.2, codes.3][i], scale));
            }
        }
    }
}
