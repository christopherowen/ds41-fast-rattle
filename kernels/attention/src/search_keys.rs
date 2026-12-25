//! Prompts have many rows of one slot at a time, whose keys are nearly the same. A block takes several rows, goes over
//! the pages of their keys once, and keeps the best 512 of each row on the way: a sorted list, and one of new keys that
//! were better than its last. When the new ones fill their list, the two are merged.
//!
//! The paths and lines are those of ds41-fast's include/ds41_csa2_longctx.cuh. In its `prefill_mxf4` kernel a warp can
//! add keys while others still read whether a list is full. Here all have read that before any adds more.

use crate::key_scores::{Index, KeyPage, Part, key_of_lane, place_of, score_16};
use crate::prim::{copy4, evict_last, sync_any};
use crate::each;
use crate::top_keys::{BLOCK_KEYS, BLOCK_LAYER, HEADS, PAGE, Query, TOP, add, before, keys_before, merge_best,
    sort_best, sort_places};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SpaceLayout, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{NOTHING, Quad, put};

/// A score and its key.
pub type Found = (f32, i32);
/// What is worse than any key.
pub const NONE: Found = (f32::NEG_INFINITY, -1);

/// The lists of some rows: the best keys so far, the best first, and up to `ROOM` new ones, whose number is in
/// `counts`.
#[repr(C)]
pub struct Lists<const ROWS: usize, const ROOM: usize> {
    scores: [[f32; TOP]; ROWS],
    places: [[i32; TOP]; ROWS],
    new_scores: [[f32; ROOM]; ROWS],
    new_places: [[i32; ROOM]; ROWS],
    counts: [u32; ROWS],
}

/// One row of `Lists`.
#[derive(Clone, Copy)]
pub struct Best<const ROOM: usize> {
    scores: *mut [f32; TOP],
    places: *mut [i32; TOP],
    new_scores: *mut [f32; ROOM],
    new_places: *mut [i32; ROOM],
    count: *mut [u32; 1],
}

impl<const ROWS: usize, const ROOM: usize> Lists<ROWS, ROOM> {
    #[inline(always)]
    pub fn row(lists: *mut Self, row: usize) -> Best<ROOM> {
        unsafe {
            Best {
                scores: &raw mut (*lists).scores[row],
                places: &raw mut (*lists).places[row],
                new_scores: &raw mut (*lists).new_scores[row],
                new_places: &raw mut (*lists).new_places[row],
                count: (&raw mut (*lists).counts[row]).cast(),
            }
        }
    }
}

impl<const ROWS: usize, const ROOM: usize> Lists<ROWS, ROOM> {
    /// Where the scores of the new keys are, for other uses before there are any.
    #[inline(always)]
    pub fn new_scores(lists: *mut Self) -> *mut [[f32; ROOM]; ROWS] {
        unsafe { &raw mut (*lists).new_scores }
    }
}

/// Adds a lane's `$n` keys, those of them that have `pass`, to a list. All lanes of the warp must come here. Gives how
/// many new keys there are then, in lane 0 if the warp has added any, and else 0.
macro_rules! offer_several {
    ($name:ident, $n:tt) => {
        #[inline(always)]
        pub fn $name(self, found: [Found; $n], pass: [bool; $n]) -> usize {
            let lane = warp::lane_id();
            let mut at = [0u32; $n];
            let mut n = 0;
            each!(k in $n {
                let mask = warp::ballot(pass[k]);
                at[k] = n + (mask & ((1 << lane) - 1)).count_ones();
                n += mask.count_ones();
            });
            let (mut first, mut count) = (0, 0);
            if lane == 0 && n > 0 {
                first = add(self.count, 0, n);
                count = first + n;
            }
            let first = warp::shuffle(first, 0);
            each!(k in $n {
                let at = (first + at[k]) as usize;
                if pass[k] && at < ROOM {
                    unsafe {
                        (*self.new_scores)[at] = found[k].0;
                        (*self.new_places)[at] = found[k].1;
                    }
                }
            });
            count as usize
        }
    };
}

impl<const ROOM: usize> Best<ROOM> {
    offer_several!(offer_2, 2);
    offer_several!(offer_4, 4);

    /// Adds a key of this thread alone. Gives how many new keys there are then.
    #[inline(always)]
    pub fn offer_alone(self, found: Found) -> usize {
        let at = add(self.count, 0, 1) as usize;
        if at < ROOM {
            unsafe {
                (*self.new_scores)[at] = found.0;
                (*self.new_places)[at] = found.1;
            }
        }
        at + 1
    }

    /// One of the best keys. The first is the best.
    #[inline(always)]
    pub fn at(self, i: usize) -> Found {
        unsafe { ((*self.scores)[i], (*self.places)[i]) }
    }

    /// Makes both lists empty. `THREADS` threads come here for a row, in this and the others.
    #[inline(always)]
    pub fn clear<const THREADS: usize>(self, thread: usize) {
        let mut i = thread;
        while i < TOP {
            unsafe {
                (*self.scores)[i] = NONE.0;
                (*self.places)[i] = NONE.1;
            }
            i += THREADS;
        }
        if thread == 0 {
            unsafe { (*self.count)[0] = 0 };
        }
    }

    /// How many new keys there are.
    #[inline(always)]
    pub fn count(self) -> usize {
        unsafe { (*self.count)[0] as usize }
    }

    /// Adds the keys of those lanes that have `pass`. No lane has it if none has `hit`. Gives how many new keys there
    /// are then, in lane 0 if it has added any, and else 0. All lanes must come here.
    #[inline(always)]
    pub fn offer(self, found: Found, hit: bool, pass: bool) -> usize {
        if !warp::any(hit) {
            return 0;
        }
        let lane = warp::lane_id();
        let mask = warp::ballot(pass);
        let n = mask.count_ones();
        let mut at = 0;
        let mut count = 0;
        if lane == 0 && n > 0 {
            at = add(self.count, 0, n);
            count = at + n;
        }
        let at = (warp::shuffle(at, 0) + (mask & ((1 << lane) - 1)).count_ones()) as usize;
        if pass && at < ROOM {
            unsafe {
                (*self.new_scores)[at] = found.0;
                (*self.new_places)[at] = found.1;
            }
        }
        count as usize
    }

    /// Merges the new keys into the best, and gives the last of these. The block's threads all come here. Those of a
    /// row that isn't `active` only take part in the barriers.
    #[inline(always)]
    pub fn merge<const THREADS: usize>(self, thread: usize, active: bool) -> Found {
        let count = self.count();
        let mut i = thread;
        while active && i < ROOM {
            if i >= count {
                unsafe {
                    (*self.new_scores)[i] = NONE.0;
                    (*self.new_places)[i] = NONE.1;
                }
            }
            i += THREADS;
        }
        thread::sync_threads();
        sort_best::<ROOM, THREADS>(self.new_scores, self.new_places, thread, active);
        merge_best::<ROOM, THREADS>(self.scores, self.places, self.new_scores, self.new_places, thread, active);
        let last = unsafe { ((*self.scores)[TOP - 1], (*self.places)[TOP - 1]) };
        if thread == 0 {
            unsafe { (*self.count)[0] = 0 };
        }
        thread::sync_threads();
        last
    }

    /// The last of the best keys.
    #[inline(always)]
    pub fn last(self) -> Found {
        self.at(TOP - 1)
    }

    /// Writes the keys of a row, the lowest first: the best ones, or all of them if it has no more than 512.
    #[inline(always)]
    pub fn finish<const THREADS: usize, Space: SpaceLayout>(
        self, tops: &mut DisjointSlice<i32, Space>, top_counts: &mut DisjointSlice<i32, Space>, row: usize,
        rows: usize, keys: i32, thread: usize,
    ) {
        let all = keys <= TOP as i32;
        sort_places::<THREADS>(self.places, thread, !all && row < rows);
        if row < rows {
            write_keys::<THREADS, _>(tops, top_counts, row, keys, thread, |i| unsafe { (*self.places)[i] });
        }
    }
}

/// Writes the keys of a row: `best(i)` for the 512 places, or all keys if there are no more than 512.
#[inline(always)]
pub fn write_keys<const THREADS: usize, Space: SpaceLayout>(
    tops: &mut DisjointSlice<i32, Space>, top_counts: &mut DisjointSlice<i32, Space>, row: usize, keys: i32,
    thread: usize, best: impl Fn(usize) -> i32,
) {
    let all = keys <= TOP as i32;
    let n = if all { keys } else { TOP as i32 };
    let mut i = thread;
    while (i as i32) < n {
        put!(tops, row * TOP + i, if all { i as i32 } else { best(i) });
        i += THREADS;
    }
    if thread == 0 {
        put!(top_counts, row, n);
    }
}

/// Starts to copy the page at `entry` of the store. 256 threads come here, each for a quarter of a key. Keys from
/// `live` on are zero, and so is all of a page that isn't there. The scales come like the keys if `LATER`, and else at
/// once.
#[inline(always)]
pub fn load_page<const N: usize, const M: usize, const LATER: bool>(
    values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, keys: &[KeyPage], entry: i32, live: i32,
    thread: usize, policy: u64,
) {
    let (key, piece) = (thread >> 2, thread & 3);
    unsafe {
        let to = &raw mut (*values)[place_of(buffer, key, piece)];
        if entry >= 0 && (key as i32) < live {
            copy4(to, &keys[entry as usize].values[key][piece], policy);
        } else {
            *to = NOTHING;
        }
        if thread < 16 {
            let to = (&raw mut (*scales)[buffer * 64 + thread * 4]) as *mut Quad;
            if entry >= 0 {
                let from = &*((&raw const keys[entry as usize].scales[thread * 4]) as *const Quad);
                if LATER {
                    copy4(to, from, policy);
                } else {
                    *to = *from;
                }
            } else {
                *to = NOTHING;
            }
        }
    }
}

/// Scores `STEPS` times sixteen keys of a page, from `first` on, and adds those that are better than the row's worst.
/// The page starts at key `base` of the row. Gives how many new keys the row has then, in some lane of the last warp
/// that has added any, and else less. All lanes of the warp must come here.
#[inline(always)]
pub fn score_page<const N: usize, const M: usize, const ROOM: usize, const STEPS: usize>(
    query: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, base: i32, first: usize, keys: i32,
    best: Best<ROOM>, worst: Found,
) -> usize {
    let has = warp::lane_id() >> 2 & 1 == 0;
    let mut most = 0;
    let mut step = 0;
    while step < STEPS {
        let from = first + step * 16;
        let score = score_16(query, values, scales, buffer, from);
        let key = base + (from + key_of_lane()) as i32;
        let pass = has && key < keys && before(score, key, worst.0, worst.1);
        let count = best.offer((score, key), has && score >= worst.0, pass);
        most = if count > most { count } else { most };
        step += 1;
    }
    most
}

/// The keys of rows `first..` as the block's first threads leave them in `lengths`, and the largest number of them.
#[inline(always)]
pub fn row_lengths<const ROWS: usize>(
    lengths: *mut [i32; ROWS], positions: &[i32], ratio: u32, first: usize, thread: usize,
) -> i32 {
    if thread < ROWS {
        let row = first + thread;
        unsafe { (*lengths)[thread] = if row < positions.len() { keys_before(positions[row], ratio) } else { 0 } };
    }
    thread::sync_threads();
    let mut longest = 0;
    let mut q = 0;
    while q < ROWS {
        let length = unsafe { (*lengths)[q] };
        longest = if length > longest { length } else { longest };
        q += 1;
    }
    longest
}

/// Shared memory for `search`.
#[repr(C)]
struct Room<const ROWS: usize, const ROOM: usize> {
    values: [Quad; 512],
    scales: [u32; 128],
    lists: Lists<ROWS, ROOM>,
    lengths: [i32; ROWS],
}

/// Finds the best keys of `ROWS` rows from `first` on. Each row has the same number of the eight warps, and these share
/// a page of 64 keys, `STEPS` times sixteen each.
#[inline(always)]
fn search<const ROWS: usize, const ROOM: usize, const STEPS: usize>(
    index: &Index, room: *mut Room<ROWS, ROOM>, tops: &mut DisjointSlice<i32>, top_counts: &mut DisjointSlice<i32>,
    block_counts: &mut DisjointSlice<i32>, layer: i32, first: usize,
) {
    let (values, scales, lists, lengths) = unsafe {
        (&raw mut (*room).values, &raw mut (*room).scales, &raw mut (*room).lists, &raw mut (*room).lengths)
    };
    let rows = index.positions.len();
    let thread = thread::threadIdx_x() as usize;
    let warp = thread >> 5;
    let (mine, sub) = (warp / (8 / ROWS), warp % (8 / ROWS));
    let longest = row_lengths(lengths, index.positions, index.ratio, first, thread);
    if layer == BLOCK_LAYER && thread < ROWS && first + thread < rows {
        // Longer rows of this layer have their blocks from elsewhere.
        if unsafe { (*lengths)[thread] } < BLOCK_KEYS as i32 {
            put!(block_counts, first + thread, 0);
        }
    }
    if longest <= TOP as i32 {
        let mut q = 0;
        while q < ROWS {
            if first + q < rows {
                write_keys::<256, _>(tops, top_counts, first + q, unsafe { (*lengths)[q] }, thread, |i| i as i32);
            }
            q += 1;
        }
        return;
    }
    let mut q = 0;
    while q < ROWS {
        Lists::row(lists, q).clear::<256>(thread);
        q += 1;
    }
    let row = first + mine;
    let keys = unsafe { (*lengths)[mine] };
    let active = row < rows && keys > TOP as i32;
    let query = if active {
        Part::load(&index.queries[row], &index.weights[row * HEADS..row * HEADS + HEADS])
    } else {
        Part::EMPTY
    };
    let best = Lists::row(lists, mine);
    let table = index.table(first);
    let pages = (longest as usize + PAGE - 1) / PAGE;
    let policy = evict_last();
    let load = |page: usize, buffer: usize| {
        let live = longest - (page * PAGE) as i32;
        let entry = index.pages[table + page];
        load_page::<512, 128, false>(values, scales, buffer, index.keys, entry, live, thread, policy);
        unsafe { cp_async_commit_group() };
    };
    let mut worst = NONE;
    let mut buffer = 0;
    load(0, 0);
    unsafe { cp_async_wait_group(0) };
    thread::sync_threads();
    let mut page = 0;
    while page < pages {
        let has_next = page + 1 < pages;
        if has_next {
            load(page + 1, buffer ^ 1);
        }
        let base = (page * PAGE) as i32;
        let mut count = 0;
        if active && base < keys {
            count = score_page::<512, 128, ROOM, STEPS>(
                &query, values, scales, buffer, base, sub * (PAGE * ROWS / 8), keys, best, worst,
            );
        }
        if has_next {
            unsafe { cp_async_wait_group(0) };
        }
        // Who was the last to add to a list knows whether another page fits. The counts can be read after the barrier.
        if sync_any(count > ROOM - PAGE) {
            let mut q = 0;
            while q < ROWS {
                let list = Lists::row(lists, q);
                if list.count() > ROOM - PAGE {
                    list.merge::<256>(thread, true);
                }
                q += 1;
            }
            worst = best.last();
            thread::sync_threads();
        }
        buffer ^= 1;
        page += 1;
    }
    let mut q = 0;
    while q < ROWS {
        if first + q < rows {
            let list = Lists::row(lists, q);
            let keys = unsafe { (*lengths)[q] };
            if keys > TOP as i32 && list.count() > 0 {
                list.merge::<256>(thread, true);
            }
            if keys > TOP as i32 {
                list.finish::<256, _>(tops, top_counts, first + q, rows, keys, thread);
            } else {
                write_keys::<256, _>(tops, top_counts, first + q, keys, thread, |i| i as i32);
            }
        }
        q += 1;
    }
}

macro_rules! searcher {
    ($(#[$doc:meta])* $name:ident, $rows:literal, $room:literal, $steps:literal, $bytes:literal) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            const _: () = assert!(size_of::<Room<$rows, $room>>() == $bytes);

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = $bytes, requires = (
                ratio >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
                weights.len() == 32 * positions.len(), top_counts.len() == positions.len(),
                positions.len() <= $rows * grid.x,
            ))]
            pub fn $name(
                queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
                mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>,
                layer: i32, source: u32, ratio: u32, pages_per_slot: u32,
            ) {
                let _ = launch;
                let first = thread::blockIdx_x() as usize * $rows;
                if first >= positions.len() {
                    return;
                }
                let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
                search::<$rows, $room, $steps>(
                    &index, DynamicSharedArray::<Room<$rows, $room>>::get(), &mut tops, &mut top_counts,
                    &mut block_counts, layer, first,
                );
            }
        }
    };
}

searcher!(
    /// `lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel` (:5966): the best keys of four rows, for one rank. Two warps
    /// share a row.
    search_4, 4, 512, 2, 41504
);
searcher!(
    /// `lctx_csa2_indexer_prefill_mxf4_kernel<1, 8>` (:5251): the best keys of eight rows, with a warp for each.
    search_8, 8, 128, 4, 49728
);

/// The order in which pages are read: every sixteenth, from the last one down, and then again from the next. The scores
/// often rise toward the end, and in plain order every key would then be a new one.
#[derive(Clone, Copy)]
struct Order {
    pages: i32,
    at: i32,
    start: i32,
}

impl Order {
    /// The next page, or -1 after the last.
    #[inline(always)]
    fn next(&mut self) -> i32 {
        if self.at >= self.pages {
            self.start += 1;
            if self.start >= 16 {
                return -1;
            }
            self.at = self.start;
            if self.at >= self.pages {
                return -1;
            }
        }
        let page = self.pages - 1 - self.at;
        self.at += 16;
        page
    }
}

/// Shared memory for `search_pairs`: four pages.
#[repr(C)]
struct PairRoom {
    values: [Quad; 1024],
    scales: [u32; 256],
    lists: Lists<8, 512>,
    lengths: [i32; 8],
}

/// `lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel` (:6412): the best keys of eight rows, which must be of one slot. Two
/// warps have a row. Two pages are scored while two more come, and all rows merge their lists at the same time.
#[cuda_module]
pub mod search_pairs {
    use super::*;

    const _: () = assert!(size_of::<PairRoom>() == 83008);

    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 83008, requires = (
        ratio >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), top_counts.len() == positions.len(), positions.len() <= 8 * grid.x,
    ))]
    pub fn search_pairs(
        queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
        mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>, source: u32, ratio: u32, pages_per_slot: u32,
    ) {
        let _ = launch;
        let rows = positions.len();
        let first = thread::blockIdx_x() as usize * 8;
        if first >= rows {
            return;
        }
        let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
        let room = DynamicSharedArray::<PairRoom>::get();
        let (values, scales, lists, lengths) = unsafe {
            (&raw mut (*room).values, &raw mut (*room).scales, &raw mut (*room).lists, &raw mut (*room).lengths)
        };
        let thread = thread::threadIdx_x() as usize;
        let (mine, member) = (thread >> 6, thread & 63);
        // Which half of a page's keys the warp scores, and which of two pages the thread loads.
        let (sub, half) = (thread >> 5 & 1, thread >> 8);
        let longest = row_lengths(lengths, positions, ratio, first, thread);
        let row = first + mine;
        let length = unsafe { (*lengths)[mine] };
        let active = row < rows && length > TOP as i32;
        let best = Lists::row(lists, mine);
        best.clear::<64>(member);
        if longest > TOP as i32 {
            let query = if active {
                Part::load(&queries[row], &weights[row * HEADS..row * HEADS + HEADS])
            } else {
                Part::EMPTY
            };
            let table = index.table(first);
            let policy = evict_last();
            let own = |two: (i32, i32)| if half == 1 { two.1 } else { two.0 };
            let entry_of = |page: i32| if page >= 0 { pages[table + page as usize] } else { -1 };
            let load = |stage: usize, page: i32, entry: i32| {
                let live = longest - (page << 6);
                load_page::<1024, 256, true>(
                    values, scales, stage * 2 + half, keys, entry, live, thread & 255, policy,
                );
                unsafe { cp_async_commit_group() };
            };
            let mut order = Order { pages: (longest + PAGE as i32 - 1) / PAGE as i32, at: 0, start: 0 };
            let mut worst = NONE;
            let mut now = (order.next(), order.next());
            let mut next = (order.next(), order.next());
            let mut next_entry = entry_of(own(next));
            let mut stage = 0;
            load(0, own(now), entry_of(own(now)));
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            loop {
                let has_next = next.0 >= 0;
                let mut later = (-1, -1);
                let mut later_entry = -1;
                if has_next {
                    load(stage ^ 1, own(next), next_entry);
                    // The entry of a page is read a step before the page.
                    later = (order.next(), order.next());
                    later_entry = entry_of(own(later));
                }
                let mut count = 0;
                if active {
                    let mut h = 0;
                    while h < 2 {
                        let page = if h == 1 { now.1 } else { now.0 };
                        if page >= 0 && page << 6 < length {
                            let n = score_page::<1024, 256, 512, 2>(
                                &query, values, scales, stage * 2 + h, page << 6, sub * 32, length, best, worst,
                            );
                            count = if n > count { n } else { count };
                        }
                        h += 1;
                    }
                }
                if has_next {
                    unsafe { cp_async_wait_group(0) };
                }
                // If one list is full, all rows merge what they have. The others would only wait.
                if sync_any(count > 512 - 2 * PAGE || !has_next) {
                    worst = best.merge::<64>(member, active && best.count() > 0);
                }
                if !has_next {
                    break;
                }
                now = next;
                next = later;
                next_entry = later_entry;
                stage ^= 1;
            }
        }
        best.finish::<64, _>(&mut tops, &mut top_counts, row, rows, length, member);
    }
}
