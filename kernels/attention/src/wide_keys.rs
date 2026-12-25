//! Searches with the queries in bf16, for rows whose keys the packed searches don't take: mixed slots, few rows, or a
//! store that still has its keys in bf16. The best 512 keys are kept as in `search_keys`.
//!
//! The paths and lines are those of ds41-fast's src/runtime/10_csa2_indexer.cuh. There a thread can read whether a list
//! is full while a faster warp already adds the keys of the next step. Here all have read that before any adds more.

use crate::key_scores::KeyPage;
use crate::prim::{copy4, evict_first, evict_last, load4, of_fp4x8, sync_any};
use crate::search_keys::{Found, Lists, NONE, row_lengths, write_keys};
use crate::top_keys::{
    BINS, BLOCK_KEYS, BLOCK_LAYER, BLOCKS, HEADS, PAGE, Pair, SOURCES, TOP, add, before, keys_before, rank_of,
};
use crate::{add_global, each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
    wmma,
};
use ds41_common::{Grid, NOTHING, Quad, put, take};

/// Pieces of 16 bytes in a key or in a head's query: 128 numbers.
const PIECES: usize = 16;
/// Keys in a block that layer 20 picks.
const BLOCK: usize = 8;

/// The queries of a row, and the keys of a page.
type Heads = [[Quad; PIECES]; HEADS];
type WidePage = [[Quad; PIECES]; PAGE];

/// Where a row's piece of 16 bytes is. The lanes that load a matrix together don't hit the same bank.
#[inline(always)]
fn swizzle(row: usize, piece: usize) -> usize {
    row * PIECES + (piece ^ row & 7)
}

/// The keys, in bf16 or packed. The other slice is empty.
#[derive(Clone, Copy)]
struct Store<'a> {
    wide: &'a [WidePage],
    packed: &'a [KeyPage],
}

impl Store<'_> {
    /// Puts eight numbers of a key of page `entry` in shared memory, or zeros if the entry is negative. A copy may
    /// still be on its way after this.
    #[inline(always)]
    fn load(&self, to: *mut Quad, entry: i32, key: usize, piece: usize, policy: u64) {
        unsafe {
            if entry < 0 {
                *to = NOTHING;
            } else if self.wide.len() > 0 {
                copy4(to, &self.wide[entry as usize][key][piece], policy);
            } else {
                let page = &self.packed[entry as usize];
                let codes = *((&raw const page.values[key][piece >> 2]) as *const u32).add(piece & 3);
                let scale = *((&raw const page.scales[key]) as *const u8).add(piece >> 2);
                *to = of_fp4x8(codes, scale as u32);
            }
        }
    }
}

/// A lane's part of a row's queries for the tensor cores, those of heads 0 to 15 and then 16 to 31, and the weights of
/// heads `g`, `g + 8`, `g + 16` and `g + 24`.
#[derive(Clone, Copy)]
struct Part {
    values: [[[u32; 4]; 8]; 2],
    weights: [f32; 4],
}

impl Part {
    /// Loads the queries that `queries` has in shared memory.
    #[inline(always)]
    fn load<const N: usize>(queries: *const [Quad; N], weights: *const [f32; HEADS]) -> Part {
        let lane = warp::lane_id() as usize;
        let mut part = Part { values: [[[0; 4]; 8]; 2], weights: [0.0; 4] };
        each!(k in 8 {
            each!(half in 2 {
                let from = swizzle(half * 16 + (lane & 15), k * 2 + (lane >> 4));
                part.values[half][k] = unsafe { wmma::ldmatrix_x4(&raw const (*queries)[from] as *const u32) };
            });
        });
        each!(k in 4 { part.weights[k] = unsafe { (*weights)[k * 8 + (lane >> 2)] }; });
        part
    }

    /// Adds the products with eight keys, for the 16 numbers `k`, to those of both halves of the heads.
    #[inline(always)]
    fn multiply(&self, sums: &mut [[f32; 4]; 2], k: usize, keys: [u32; 2]) {
        each!(half in 2 {
            sums[half] = unsafe { wmma::mma_m16n8k16_f32_bf16(sums[half], self.values[half][k], keys) };
        });
    }

    /// The scores of keys `2 * t` and `2 * t + 1` of the eight, where `t` is the lane modulo four: the weighted sum of
    /// all heads' products that are positive. All lanes of the warp must come here.
    #[inline(always)]
    fn scores(&self, sums: &[[f32; 4]; 2]) -> [f32; 2] {
        let w = &self.weights;
        let mut scores = [0.0f32; 2];
        each!(i in 2 {
            let (a, b) = (sums[0][i].max(0.0), sums[0][i + 2].max(0.0));
            let (c, d) = (sums[1][i].max(0.0), sums[1][i + 2].max(0.0));
            let mut score = a.mul_add(w[0], b * w[1]) + c.mul_add(w[2], d * w[3]);
            score += warp::shuffle_xor_f32(score, 16);
            score += warp::shuffle_xor_f32(score, 8);
            score += warp::shuffle_xor_f32(score, 4);
            scores[i] = score;
        });
        scores
    }
}

/// A lane's piece of the eight keys from `row` on, for the numbers from 32 times `k` on.
#[inline(always)]
fn keys_of<const N: usize>(tile: *const [Quad; N], from: usize, row: usize, k: usize) -> [u32; 4] {
    let lane = warp::lane_id() as usize;
    let at = from + swizzle(row + (lane & 7), k * 4 + (lane >> 3));
    unsafe { wmma::ldmatrix_x4(&raw const (*tile)[at] as *const u32) }
}

/// Starts to copy a row's queries to shared memory.
#[inline(always)]
fn copy_queries<const N: usize>(to: *mut [Quad; N], queries: &Heads, thread: usize) {
    let policy = evict_first();
    each!(k in 2 {
        let u = k * 256 + thread;
        let (head, piece) = (u / PIECES, u % PIECES);
        unsafe { copy4(&raw mut (*to)[swizzle(head, piece)], &queries[head][piece], policy) };
    });
    unsafe { cp_async_commit_group() };
}

/// Shared memory for `search_wide_4`. A row's queries pass through the place of the new keys.
#[repr(C, align(16))]
struct RoomFor4 {
    keys: [Quad; 1024],
    lists: Lists<4, TOP>,
    lengths: [i32; 4],
    weights: [[f32; HEADS]; 4],
}

const _: () = assert!(size_of::<RoomFor4>() == 49696);

/// `rt_csa2_indexer_q4_tc_kernel` (:153): the best keys of four rows of one slot. Two warps have the queries of a row
/// in registers, and share 32 keys at a time.
#[cuda_module]
pub mod search_wide_4 {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 49696, requires = (
        ratio >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), top_counts.len() == positions.len(), positions.len() <= 4 * grid.x,
    ))]
    pub fn search_wide_4(
        queries: &[Heads], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], wide: &[WidePage],
        packed: &[KeyPage], mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>,
        mut block_counts: DisjointSlice<i32>, layer: i32, source: u32, ratio: u32, pages_per_slot: u32,
    ) {
        let _ = launch;
        let rows = positions.len();
        let first = thread::blockIdx_x() as usize * 4;
        if first >= rows {
            return;
        }
        let room: *mut RoomFor4 = DynamicSharedArray::<RoomFor4>::get();
        let (tiles, lists, lengths) =
            unsafe { (&raw mut (*room).keys, &raw mut (*room).lists, &raw mut (*room).lengths) };
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread >> 5, thread & 31);
        let (mine, half) = (warp >> 1, warp & 1);
        let longest = row_lengths(lengths, positions, ratio, first, thread);
        let length = |q: usize| unsafe { (*lengths)[q] };
        if longest <= TOP as i32 {
            each!(q in 4 {
                if first + q < rows {
                    if thread == 0 && layer == BLOCK_LAYER {
                        put!(block_counts, first + q, 0);
                    }
                    write_keys::<256, _>(&mut tops, &mut top_counts, first + q, length(q), thread, |i| i as i32);
                }
            });
            return;
        }
        let mut part = Part { values: [[[0; 4]; 8]; 2], weights: [0.0; 4] };
        each!(q in 4 {
            if first + q < rows && length(q) > TOP as i32 {
                let there: *mut [Quad; 512] = Lists::new_scores(lists).cast();
                copy_queries(there, &queries[first + q], thread);
                let by = unsafe { &raw mut (*room).weights[q] };
                if thread < HEADS {
                    unsafe { (*by)[thread] = weights[(first + q) * HEADS + thread] };
                }
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                if mine == q {
                    part = Part::load(there, by);
                }
                thread::sync_threads();
            }
        });
        each!(q in 4 { Lists::row(lists, q).clear::<256>(thread); });
        let store = Store { wide, packed };
        let table = (slots[first] as usize * SOURCES + source as usize) * pages_per_slot as usize;
        let policy = evict_last();
        let load = |base: usize, stage: usize| {
            let entry = if (base as i32) < longest { pages[table + base / PAGE] } else { -1 };
            each!(k in 2 {
                let u = k * 256 + thread;
                let (key, piece) = (u / PIECES, u % PIECES);
                let to = unsafe { &raw mut (*tiles)[stage * 512 + swizzle(key, piece)] };
                let entry = if ((base + key) as i32) < longest { entry } else { -1 };
                store.load(to, entry, base % PAGE + key, piece, policy);
            });
            unsafe { cp_async_commit_group() };
        };
        let keys = length(mine);
        let active = first + mine < rows && keys > TOP as i32;
        let best = Lists::row(lists, mine);
        let mut worst = NONE;
        let mut stage = 0;
        load(0, 0);
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        let mut base = 0;
        while (base as i32) < longest {
            let more = ((base + 32) as i32) < longest;
            if more {
                load(base + 32, stage ^ 1);
            }
            let mut count = 0;
            if active && (base as i32) < keys {
                let from = stage * 512;
                let mut sums = [[[0.0f32; 4]; 2]; 2];
                let both = |k| [keys_of(tiles, from, half * 16, k), keys_of(tiles, from, half * 16 + 8, k)];
                let mut tiles_of = [[[0; 4]; 2]; 4];
                tiles_of[0] = both(0);
                each!(k in 4 {
                    if k < 3 {
                        tiles_of[k + 1] = both(k + 1);
                    }
                    let [low, high] = tiles_of[k];
                    part.multiply(&mut sums[0], k * 2, [low[0], low[1]]);
                    part.multiply(&mut sums[1], k * 2, [high[0], high[1]]);
                    part.multiply(&mut sums[0], k * 2 + 1, [low[2], low[3]]);
                    part.multiply(&mut sums[1], k * 2 + 1, [high[2], high[3]]);
                });
                let (low, high) = (part.scores(&sums[0]), part.scores(&sums[1]));
                let key = (base + half * 16 + (lane & 3) * 2) as i32;
                let found = [(low[0], key), (low[1], key + 1), (high[0], key + 8), (high[1], key + 9)];
                let mut pass = [false; 4];
                each!(k in 4 {
                    let (score, key) = found[k];
                    pass[k] = lane < 4 && key < keys && before(score, key, worst.0, worst.1);
                });
                count = best.offer_4(found, pass);
            }
            if more {
                unsafe { cp_async_wait_group(0) };
            }
            // Who was the last to add to a list knows whether 32 more fit. The counts can be read after the barrier.
            if sync_any(count >= TOP - 32) {
                each!(q in 4 {
                    let list = Lists::row(lists, q);
                    if list.count() >= TOP - 32 {
                        list.merge::<256>(thread, true);
                    }
                });
                worst = best.last();
                thread::sync_threads();
            }
            stage ^= 1;
            base += 32;
        }
        each!(q in 4 {
            if first + q < rows {
                let keys = length(q);
                let list = Lists::row(lists, q);
                if thread == 0 && layer == BLOCK_LAYER && keys < BLOCK_KEYS as i32 {
                    put!(block_counts, first + q, 0);
                }
                if keys <= TOP as i32 {
                    write_keys::<256, _>(&mut tops, &mut top_counts, first + q, keys, thread, |i| i as i32);
                } else {
                    if list.count() > 0 {
                        list.merge::<256>(thread, true);
                    }
                    list.finish::<256, _>(&mut tops, &mut top_counts, first + q, rows, keys, thread);
                }
            }
        });
    }
}

/// Shared memory for `search_wide`: the queries, two stages of 64 keys, which keys these are, and the lists.
#[repr(C, align(16))]
struct RoomFor1 {
    queries: [Quad; 512],
    keys: [Quad; 2048],
    weights: [f32; HEADS],
    places: [i32; 128],
    lists: Lists<1, TOP>,
}

const _: () = assert!(size_of::<RoomFor1>() == 49808);

/// `rt_csa2_indexer_tc_kernel` (:436): the best keys of one row, or of a part of its keys: every `splits`th 64. The
/// parts' lists are left for `join_wide`. Layers after 20 only look at the blocks of eight keys that layer 20 picked,
/// if the row is long. Each warp has eight of the 64 keys.
#[cuda_module]
pub mod search_wide {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 49808, requires = (
        ratio >= 1, source < 4, splits >= 1, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), top_counts.len() == positions.len(),
        blocks.len() == 2048 * positions.len(), block_counts.len() == positions.len(), splits <= grid.x,
        positions.len() <= grid.y,
    ))]
    pub fn search_wide(
        queries: &[Heads], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], wide: &[WidePage],
        packed: &[KeyPage], mut tops: DisjointSlice<i32, Grid>, mut top_counts: DisjointSlice<i32, Grid>,
        blocks: &[i32], mut block_counts: DisjointSlice<i32, Grid>, mut part_scores: DisjointSlice<f32, Grid>,
        mut part_keys: DisjointSlice<i32, Grid>, mut part_counts: DisjointSlice<i32, Grid>, layer: i32, source: u32,
        ratio: u32, pages_per_slot: u32, splits: u32,
    ) {
        let _ = launch;
        let (row, split) = (thread::blockIdx_y() as usize, thread::blockIdx_x() as usize);
        let (rows, splits) = (positions.len(), splits as usize);
        if row >= rows || split >= splits {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let keys = keys_before(positions[row], ratio);
        if keys <= TOP as i32 {
            if split == 0 {
                if thread == 0 && layer == BLOCK_LAYER {
                    put!(block_counts, row, 0);
                }
                write_keys::<256, _>(&mut tops, &mut top_counts, row, keys, thread, |i| i as i32);
            }
            return;
        }
        let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
        let picked =
            if layer > BLOCK_LAYER && keys >= BLOCK_KEYS as i32 { take!(block_counts, row).max(0) as usize } else { 0 };
        let from_blocks = picked > 0;
        let total = if from_blocks { picked * BLOCK } else { keys as usize };
        let room: *mut RoomFor1 = DynamicSharedArray::<RoomFor1>::get();
        let (query_tile, tiles, places, by, lists) = unsafe {
            (&raw mut (*room).queries, &raw mut (*room).keys, &raw mut (*room).places, &raw mut (*room).weights,
                &raw mut (*room).lists)
        };
        copy_queries(query_tile, &queries[row], thread);
        if thread < HEADS {
            unsafe { (*by)[thread] = weights[row * HEADS + thread] };
        }
        let best = Lists::row(lists, 0);
        best.clear::<256>(thread);
        let store = Store { wide, packed };
        let policy = evict_last();
        let load = |base: usize, stage: usize| {
            let piece_of = |u: usize| unsafe { &raw mut (*tiles)[stage * 1024 + swizzle(u / PIECES, u % PIECES)] };
            if !from_blocks {
                let entry = if base < total { pages[table + base / PAGE] } else { -1 };
                if thread < PAGE {
                    let place = if base + thread < total { (base + thread) as i32 } else { -1 };
                    unsafe { (*places)[stage * PAGE + thread] = place };
                }
                each!(k in 4 {
                    let u = k * 256 + thread;
                    let key = u / PIECES;
                    let entry = if base + key < total { entry } else { -1 };
                    store.load(piece_of(u), entry, key, u % PIECES, policy);
                });
            } else {
                each!(k in 4 {
                    let u = k * 256 + thread;
                    let at = base + u / PIECES;
                    let mut place = -1;
                    if at < total {
                        let key = blocks[row * BLOCKS + at / BLOCK] * BLOCK as i32 + (at % BLOCK) as i32;
                        if key < keys {
                            place = key;
                        }
                    }
                    if u % PIECES == 0 {
                        unsafe { (*places)[stage * PAGE + u / PIECES] = place };
                    }
                    if place >= 0 {
                        let entry = pages[table + place as usize / PAGE];
                        store.load(piece_of(u), entry, place as usize % PAGE, u % PIECES, policy);
                    } else {
                        unsafe { *piece_of(u) = NOTHING };
                    }
                });
            }
            unsafe { cp_async_commit_group() };
        };
        let stride = splits * PAGE;
        let mut base = split * PAGE;
        if base < total {
            load(base, 0);
        }
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        let (warp, lane) = (thread >> 5, thread & 31);
        let part = Part::load(query_tile, by);
        let mut worst = NONE;
        let mut stage = 0;
        while base < total {
            let more = base + stride < total;
            if more {
                load(base + stride, stage ^ 1);
            }
            let from = stage * 1024;
            let mut sums = [[0.0f32; 4]; 2];
            let mut others = [[0.0f32; 4]; 2];
            let mut tile = keys_of(tiles, from, warp * 8, 0);
            each!(k in 4 {
                let mut next = [0; 4];
                if k < 3 {
                    next = keys_of(tiles, from, warp * 8, k + 1);
                }
                part.multiply(&mut sums, k * 2, [tile[0], tile[1]]);
                part.multiply(&mut others, k * 2 + 1, [tile[2], tile[3]]);
                tile = next;
            });
            each!(half in 2 { each!(i in 4 { sums[half][i] += others[half][i]; }); });
            let mut found = [NONE; 2];
            let mut pass = [false; 2];
            let scores = part.scores(&sums);
            each!(k in 2 {
                let score = if scores[k].is_nan() { NONE.0 } else { scores[k] };
                let place = if lane < 4 { unsafe { (*places)[stage * PAGE + warp * 8 + lane * 2 + k] } } else { -1 };
                found[k] = (score, place);
                pass[k] = before(score, place, worst.0, worst.1);
            });
            let count = best.offer_2(found, pass);
            if more {
                unsafe { cp_async_wait_group(0) };
            }
            // Who was the last to add to the list knows whether 64 more fit.
            if sync_any(count >= TOP - PAGE) {
                worst = best.merge::<256>(thread, true);
            }
            stage ^= 1;
            base += stride;
        }
        if best.count() > 0 {
            best.merge::<256>(thread, true);
        }
        if splits == 1 {
            if thread == 0 && layer == BLOCK_LAYER && keys < BLOCK_KEYS as i32 {
                put!(block_counts, row, 0);
            }
            best.finish::<256, _>(&mut tops, &mut top_counts, row, rows, keys, thread);
            return;
        }
        let part = row * splits + split;
        each!(k in 2 {
            let i = k * 256 + thread;
            let (score, key) = best.at(i);
            put!(part_scores, part * TOP + i, score);
            put!(part_keys, part * TOP + i, key);
        });
        if thread == 0 {
            let (mut low, mut high) = (0, TOP);
            while low < high {
                let middle = (low + high) / 2;
                if best.at(middle).1 >= 0 {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            put!(part_counts, part, low as i32);
        }
    }
}

/// `rt_csa2_indexer_split_merge_kernel` (:705): the best keys of a row out of the lists that `search_wide` left for its
/// parts. Rows of up to 512 keys are done already.
#[cuda_module]
pub mod join_wide {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, top_counts.len() == positions.len(), part_counts.len() == splits * positions.len(),
        part_keys.len() == 512 * part_counts.len(), part_scores.len() == part_keys.len(), positions.len() <= grid.x,
    ))]
    pub fn join_wide(
        part_scores: &[f32], part_keys: &[i32], part_counts: &[i32], positions: &[i32], mut tops: DisjointSlice<i32>,
        mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>, layer: i32, ratio: u32, splits: u32,
    ) {
        static mut LISTS: SharedArray<Lists<1, TOP>, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (row, splits) = (thread::blockIdx_x() as usize, splits as usize);
        if row >= positions.len() {
            return;
        }
        let keys = keys_before(positions[row], ratio);
        if keys <= TOP as i32 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let best = Lists::<1, TOP>::row((&raw mut LISTS).cast(), 0);
        best.clear::<256>(thread);
        thread::sync_threads();
        let count_of = |split: usize| {
            if split < splits { part_counts[row * splits + split].max(0) as usize } else { 0 }
        };
        let mut split = 0;
        while split < splits && count_of(split) == 0 {
            split += 1;
        }
        let mut worst = NONE;
        let mut most = 0;
        while split < splits {
            let from = (row * splits + split) * TOP;
            let count = count_of(split);
            each!(k in 2 {
                let i = k * 256 + thread;
                if i < count {
                    let found: Found = (part_scores[from + i], part_keys[from + i]);
                    if before(found.0, found.1, worst.0, worst.1) {
                        most = best.offer_alone(found);
                    }
                }
            });
            split += 1;
            while split < splits && count_of(split) == 0 {
                split += 1;
            }
            // Who was the last to add to the list knows whether the next part fits.
            if sync_any(most + count_of(split) > TOP) {
                worst = best.merge::<256>(thread, true);
                most = 0;
            }
        }
        if best.count() > 0 {
            best.merge::<256>(thread, true);
        }
        if thread == 0 && layer == BLOCK_LAYER && keys < BLOCK_KEYS as i32 {
            put!(block_counts, row, 0);
        }
        best.finish::<256, _>(&mut tops, &mut top_counts, row, positions.len(), keys, thread);
    }
}

/// Shared memory for `score_wide`: two pages of keys, of which the first has the queries before, the histogram with 16
/// bits for each bin, and the weights.
#[repr(C, align(16))]
struct RoomForScores {
    keys: [Quad; 2048],
    counts: [u32; BINS / 2],
    weights: [f32; HEADS],
}

const _: () = assert!(size_of::<RoomForScores>() == 36992);

macro_rules! score_wide {
    ($(#[$doc:meta])* $name:ident, $packed:tt, [$($wide:ident: $wide_type:ty)?],
        [$($keys:ident: $keys_type:ty)?]) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 36992, requires = (
                ratio >= 1, source < 4, splits >= 1, queries.len() == positions.len(),
                slots.len() == positions.len(), weights.len() == 32 * positions.len(),
                top_counts.len() == positions.len(), histogram.len() == 2048 * positions.len(), splits <= grid.x,
                positions.len() <= grid.y,
            ))]
            pub fn $name(
                queries: &[Heads], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32],
                $($wide: &[$wide_type],)? $($keys: &[$keys_type],)? mut scores: DisjointSlice<u32, Grid>,
                mut histogram: DisjointSlice<u32, Grid>, mut tops: DisjointSlice<i32, Grid>,
                mut top_counts: DisjointSlice<i32, Grid>, mut block_counts: DisjointSlice<i32, Grid>, layer: i32,
                source: u32, ratio: u32, pages_per_slot: u32, splits: u32, stride: u32,
            ) {
                let _ = launch;
                let (row, split) = (thread::blockIdx_y() as usize, thread::blockIdx_x() as usize);
                let splits = splits as usize;
                if row >= positions.len() || split >= splits {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread >> 5, thread & 31);
                let keys = keys_before(positions[row], ratio);
                if keys <= TOP as i32 {
                    if split == 0 {
                        if thread == 0 && layer == BLOCK_LAYER {
                            put!(block_counts, row, 0);
                        }
                        write_keys::<256, _>(&mut tops, &mut top_counts, row, keys, thread, |i| i as i32);
                    }
                    return;
                }
                let all = (keys as usize + PAGE - 1) / PAGE;
                let share = (all + splits - 1) / splits;
                let mut page = split * share;
                let end = all.min(page + share);
                if page >= end {
                    return;
                }
                let room: *mut RoomForScores = DynamicSharedArray::<RoomForScores>::get();
                let (tiles, counts, by) =
                    unsafe { (&raw mut (*room).keys, &raw mut (*room).counts, &raw mut (*room).weights) };
                copy_queries(tiles, &queries[row], thread);
                if thread < HEADS {
                    unsafe { (*by)[thread] = weights[row * HEADS + thread] };
                }
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                let part = Part::load(tiles, by);
                thread::sync_threads();
                each!(k in 4 { unsafe { (*counts)[k * 256 + thread] = 0 }; });
                let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
                let policy = evict_last();
                let to = |stage: usize, key: usize, piece: usize| unsafe {
                    &raw mut (*tiles)[stage * 1024 + swizzle(key, piece)]
                };
                let load = |page: usize, stage: usize| {
                    let entry = pages[table + page];
                    let live = keys - (page * PAGE) as i32;
                    score_wide!(@load $packed, [$($wide)?], [$($keys)?], thread, entry, live, stage, to, policy);
                };
                let mut stage = 0;
                load(page, 0);
                if !$packed {
                    unsafe { cp_async_wait_group(0) };
                }
                thread::sync_threads();
                let count = |rank: u32| {
                    let bin = (rank >> 21) as usize;
                    add(counts, bin / 2, if bin & 1 != 0 { 1 << 16 } else { 1 });
                };
                while page < end {
                    let more = page + 1 < end;
                    if !$packed && more {
                        load(page + 1, stage ^ 1);
                    }
                    let from = stage * 1024;
                    let mut sums = [[0.0f32; 4]; 2];
                    let mut tile = keys_of(tiles, from, warp * 8, 0);
                    each!(k in 4 {
                        let mut next = [0; 4];
                        if k < 3 {
                            next = keys_of(tiles, from, warp * 8, k + 1);
                        }
                        part.multiply(&mut sums, k * 2, [tile[0], tile[1]]);
                        part.multiply(&mut sums, k * 2 + 1, [tile[2], tile[3]]);
                        tile = next;
                    });
                    let found = part.scores(&sums);
                    if lane < 4 {
                        let key = page * PAGE + warp * 8 + lane * 2;
                        let at = row * stride as usize + key;
                        let (even, odd) = (rank_of(found[0]), rank_of(found[1]));
                        if ((key + 1) as i32) < keys {
                            let to: *mut u32 = place!(scores, at, 2);
                            unsafe { *(to as *mut Pair) = Pair(even, odd) };
                            count(even);
                            count(odd);
                        } else if (key as i32) < keys {
                            put!(scores, at, even);
                            count(even);
                        }
                    }
                    if !$packed && more {
                        unsafe { cp_async_wait_group(0) };
                    }
                    thread::sync_threads();
                    if $packed && more {
                        load(page + 1, stage ^ 1);
                        thread::sync_threads();
                    }
                    stage ^= 1;
                    page += 1;
                }
                each!(k in 8 {
                    let bin = k * 256 + thread;
                    let both = unsafe { (*counts)[bin / 2] };
                    let n = if bin & 1 != 0 { both >> 16 } else { both & 0xFFFF };
                    if n != 0 {
                        add_global!(histogram, row * BINS + bin, n);
                    }
                });
            }
        }
    };
    (@load false, [$wide:ident], [], $thread:ident, $entry:ident, $live:ident, $stage:ident, $to:ident,
        $policy:ident) => {
        each!(k in 4 {
            let u = k * 256 + $thread;
            let (key, piece) = (u / PIECES, u % PIECES);
            unsafe {
                if $entry >= 0 && (key as i32) < $live {
                    copy4($to($stage, key, piece), &$wide[$entry as usize][key][piece], $policy);
                } else {
                    *$to($stage, key, piece) = NOTHING;
                }
            }
        });
        unsafe { cp_async_commit_group() };
    };
    (@load true, [], [$keys:ident], $thread:ident, $entry:ident, $live:ident, $stage:ident, $to:ident,
        $policy:ident) => {
        let (key, part) = ($thread >> 2, $thread & 3);
        let mut four = [NOTHING; 4];
        if $entry >= 0 && (key as i32) < $live {
            let page = &$keys[$entry as usize];
            let codes = load4(&page.values[key][part], $policy);
            let scale = unsafe { *((&raw const page.scales[key]) as *const u8).add(part) } as u32;
            four = [
                of_fp4x8(codes.0, scale), of_fp4x8(codes.1, scale), of_fp4x8(codes.2, scale),
                of_fp4x8(codes.3, scale),
            ];
        }
        each!(k in 4 { unsafe { *$to($stage, key, part * 4 + k) = four[k] }; });
    };
}

score_wide! {
    /// `lctx_csa2_indexer_mq_splitk_score_kernel<1, 512, false>` (include/ds41_csa2_longctx.cuh:984): the scores of all
    /// keys of a row, as numbers that sort like them, and how many have the same upper 11 bits. Some blocks share a
    /// row's pages. Each warp has eight of a page's 64 keys, and they are bf16.
    score_wide, false, [wide: WidePage], []
}
score_wide! {
    /// `lctx_csa2_indexer_mq_splitk_score_kernel<1, 512, true>`: the same for packed keys, which become bf16 on the
    /// way.
    score_wide_packed, true, [], [packed: KeyPage]
}
