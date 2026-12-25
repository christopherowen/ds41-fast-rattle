//! The index scores every key of a row for its query. A query has 32 heads of 128 dimensions, and a key has 128. The
//! score is the sum over the heads of the head's weight times its product with the key, or zero where that is negative.
//! Queries and keys are e2m1 codes with a scale for each 32 of them, which the tensor cores multiply as they are.
//!
//! The paths and lines are those of ds41-fast's include/ds41_csa2_longctx.cuh.

use crate::prim::{copy4, evict_last, multiply_fp4};
use crate::top_keys::{
    BINS, BLOCK_KEYS, BLOCK_LAYER, BLOCKS, Groups, HALF, HEADS, PAGE, Pair, Query, SOURCES, TOP, add, candidates,
    entry_of, keys_before, rank_of,
};
use crate::{add_global, place, shared};
use cuda_core::DeviceCopy;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, SharedArray, SpaceLayout, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// Pages that are scored first, so that whole pages can be left out later.
const SEED_PAGES: usize = 32;
/// The least scale that can be a cutoff.
const LEAST_SCALE: i32 = 95;

/// The keys of a page: for each 128 e2m1 codes, and their four scales, a byte each.
#[repr(C, align(128))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct KeyPage {
    pub values: [[Quad; 4]; PAGE],
    pub scales: [u32; PAGE],
}

/// Where the queries and the keys are.
#[derive(Clone, Copy)]
pub struct Index<'a> {
    pub queries: &'a [Query],
    pub weights: &'a [f32],
    pub slots: &'a [i32],
    pub positions: &'a [i32],
    pub pages: &'a [i32],
    pub keys: &'a [KeyPage],
    pub source: u32,
    pub ratio: u32,
    pub pages_per_slot: u32,
}

impl Index<'_> {
    /// Where the page table of a row's slot begins.
    #[inline(always)]
    pub fn table(&self, row: usize) -> usize {
        (self.slots[row] as usize * SOURCES + self.source as usize) * self.pages_per_slot as usize
    }
}

/// A lane's part of a query for the tensor cores. `values` and `scales` have those of heads 0 to 15 for the lower half
/// of the dimensions and the upper one, and then the same of heads 16 to 31. Its rows are heads `g` and `g + 8`.
#[derive(Clone, Copy)]
pub struct Part {
    values: [[u32; 4]; 4],
    scales: [u32; 4],
    pub weights: [f32; 4],
}

impl Part {
    pub const EMPTY: Part = Part { values: [[0; 4]; 4], scales: [0; 4], weights: [0.0; 4] };

    #[inline(always)]
    pub fn load(query: &Query, weights: &[f32]) -> Part {
        let lane = warp::lane_id() as usize;
        let (g, t) = (lane >> 2, lane & 3);
        let v = &query.values;
        let half = |head: usize, at: usize| {
            [v[head + g][at + t], v[head + 8 + g][at + t], v[head + g][at + 4 + t], v[head + 8 + g][at + 4 + t]]
        };
        let values = [half(0, 0), half(0, 8), half(16, 0), half(16, 8)];
        let odd = if t & 1 != 0 { 8 } else { 0 };
        let (low, high) = (query.scales[odd + g], query.scales[16 + odd + g]);
        Part {
            values,
            scales: [low, low >> 16, high, high >> 16],
            weights: [weights[g], weights[8 + g], weights[16 + g], weights[24 + g]],
        }
    }
}

/// Two pages in shared memory.
type Values = *mut [Quad; 512];
type Scales = *mut [u32; 128];

/// A key's place for its dimensions from `32 * part` on. The four go around with the key's number, so that the lanes of
/// a warp read from different banks.
#[inline(always)]
pub fn place_of(buffer: usize, key: usize, part: usize) -> usize {
    buffer * 256 + key * 4 + (part ^ (key >> 1 & 3))
}

/// A lane's part of a key, and the key's scales.
#[inline(always)]
fn key_part<const N: usize, const M: usize>(
    values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, key: usize,
) -> ([[u32; 2]; 2], u32) {
    let t = warp::lane_id() as usize & 3;
    let word = |part: usize| unsafe {
        let four = (&raw mut (*values)[place_of(buffer, key, part)]) as *mut [u32; 4];
        (*four)[t]
    };
    ([[word(0), word(1)], [word(2), word(3)]], unsafe { (*scales)[buffer * 64 + key] })
}

/// Sixteen heads by eight keys, added to `sum`, for one half of the dimensions.
#[inline(always)]
fn multiply(sum: [f32; 4], part: &Part, which: usize, key: [u32; 2], scale: u32) -> [f32; 4] {
    multiply_fp4(sum, part.values[which], key, part.scales[which], scale)
}

/// The weighted sum of the four heads that a lane has, for its two keys.
#[inline(always)]
fn weigh(part: &Part, low: [f32; 4], high: [f32; 4]) -> (f32, f32) {
    let w = &part.weights;
    let sum = |a: f32, b: f32, c: f32, d: f32| {
        a.max(0.0).mul_add(w[0], b.max(0.0) * w[1]) + c.max(0.0).mul_add(w[2], d.max(0.0) * w[3])
    };
    (sum(low[0], low[2], high[0], high[2]), sum(low[1], low[3], high[1], high[3]))
}

/// The scores of eight keys from `key` on, two in each of the four lowest lanes. All lanes must come here.
#[inline(always)]
pub fn score_8<const N: usize, const M: usize>(
    part: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, first: usize,
) -> (f32, f32) {
    let (key, scale) = key_part(values, scales, buffer, first + (warp::lane_id() as usize >> 2));
    let zero = [0.0; 4];
    let low = multiply(zero, part, 0, key[0], scale);
    let high = multiply(zero, part, 2, key[0], scale);
    let low = multiply(low, part, 1, key[1], scale >> 16);
    let high = multiply(high, part, 3, key[1], scale >> 16);
    let (mut even, mut odd) = weigh(part, low, high);
    even += warp::shuffle_xor_f32(even, 16);
    odd += warp::shuffle_xor_f32(odd, 16);
    even += warp::shuffle_xor_f32(even, 8);
    odd += warp::shuffle_xor_f32(odd, 8);
    even += warp::shuffle_xor_f32(even, 4);
    odd += warp::shuffle_xor_f32(odd, 4);
    (even, odd)
}

/// A lane's part of the products of all heads with sixteen keys from `first` on: heads 0 to 15 with the first eight
/// keys, heads 16 to 31 with these, and the same for the other eight. Each has two heads, `g` and `g + 8`, by two keys.
#[inline(always)]
pub fn products_16<const N: usize, const M: usize>(
    part: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, first: usize,
) -> [[f32; 4]; 4] {
    let g = warp::lane_id() as usize >> 2;
    let (key_a, scale_a) = key_part(values, scales, buffer, first + g);
    let (key_b, scale_b) = key_part(values, scales, buffer, first + 8 + g);
    let zero = [0.0; 4];
    let low_a = multiply(zero, part, 0, key_a[0], scale_a);
    let high_a = multiply(zero, part, 2, key_a[0], scale_a);
    let low_b = multiply(zero, part, 0, key_b[0], scale_b);
    let high_b = multiply(zero, part, 2, key_b[0], scale_b);
    let low_a = multiply(low_a, part, 1, key_a[1], scale_a >> 16);
    let high_a = multiply(high_a, part, 3, key_a[1], scale_a >> 16);
    let low_b = multiply(low_b, part, 1, key_b[1], scale_b >> 16);
    let high_b = multiply(high_b, part, 3, key_b[1], scale_b >> 16);
    [low_a, high_a, low_b, high_b]
}

/// The score of one of sixteen keys from `first` on, for a lane whose group `lane >> 2` is even. `key_of_lane` says
/// which one. The sum over the groups has the order of `score_8`, but each group only passes on what the next one
/// needs.
#[inline(always)]
pub fn score_16<const N: usize, const M: usize>(
    part: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, first: usize,
) -> f32 {
    let [low_a, high_a, low_b, high_b] = products_16(part, values, scales, buffer, first);
    let (a, b) = weigh(part, low_a, high_a);
    let (c, d) = weigh(part, low_b, high_b);
    scatter_16(a, b, c, d)
}

/// Adds up over the warp's eight groups what each has for its four keys `a` to `d`, for `score_16`.
#[inline(always)]
pub fn scatter_16(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let g = warp::lane_id() >> 2;
    let lower = g < 4;
    let (mine_0, mine_1, other_0, other_1) = if lower { (a, b, c, d) } else { (c, d, a, b) };
    let sum_0 = mine_0 + warp::shuffle_xor_f32(other_0, 16);
    let sum_1 = mine_1 + warp::shuffle_xor_f32(other_1, 16);
    let (mine, other) = if g & 2 == 0 { (sum_0, sum_1) } else { (sum_1, sum_0) };
    let sum = mine + warp::shuffle_xor_f32(other, 8);
    sum + warp::shuffle_xor_f32(sum, 4)
}

/// Which of the sixteen keys a lane has after `score_16`.
#[inline(always)]
pub fn key_of_lane() -> usize {
    let lane = warp::lane_id() as usize;
    let g = lane >> 2;
    (g & 4) << 1 | (lane & 3) << 1 | g >> 1 & 1
}

/// The largest of four scales. One that is far from 1 or no number at all counts as the highest.
#[inline(always)]
fn largest_scale(four: u32) -> i32 {
    let sound = |scale: u32| if scale >= LEAST_SCALE as u32 && scale <= 159 { scale as i32 } else { 255 };
    let most = |a: i32, b: i32| if b > a { b } else { a };
    most(most(sound(four & 255), sound(four >> 8 & 255)), most(sound(four >> 16 & 255), sound(four >> 24)))
}

/// `lctx_csa2_indexer_cand_mxf4_kernel<true>` (:5056): the scores of the keys in each row's chosen blocks, as numbers
/// in their order, for `choose_candidates`. A row without blocks has its first keys scored. `parts` blocks share a row,
/// each with every `parts`-th 64 keys. A row of up to 512 keys needs no scores.
#[cuda_module]
pub mod score_candidates {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        ratio >= 1, parts >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), counts.len() == positions.len(), low.len() == high.len(),
        parts <= grid.x, positions.len() <= grid.y,
    ))]
    pub fn score_candidates(
        queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
        blocks: &[i32], counts: &[i32], mut low: DisjointSlice<u32, Grid>, mut high: DisjointSlice<u32, Grid>,
        source: u32, ratio: u32, pages_per_slot: u32, parts: u32,
    ) {
        static mut VALUES: SharedArray<Quad, 512> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u32, 128> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let row = thread::blockIdx_y() as usize;
        if row >= positions.len() || part >= parts as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (lane, warp) = (thread & 31, thread >> 5);
        let all = keys_before(positions[row], ratio);
        let count = counts[row];
        let n = if count != 0 {
            count * 8
        } else if all <= BLOCK_KEYS as i32 {
            all + 7 & !7
        } else {
            0
        };
        if n <= 0 || candidates(count, all) <= TOP as i32 {
            return;
        }
        let n = n as usize;
        let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
        let query = Part::load(&queries[row], &weights[row * HEADS..row * HEADS + HEADS]);
        let policy = evict_last();
        let load = |first: usize, buffer: usize| {
            let (k, piece) = (thread >> 2, thread & 3);
            let at = first + k;
            let mut key = -1;
            if at < n {
                let to = if count != 0 {
                    (blocks[row * BLOCKS + (at >> 3)] << 3) + (at & 7) as i32
                } else {
                    at as i32
                };
                if to < all {
                    key = to;
                }
            }
            unsafe {
                let to = &raw mut VALUES[place_of(buffer, k, piece)];
                if key >= 0 {
                    let page = &keys[pages[table + key as usize / PAGE] as usize];
                    let of = key as usize % PAGE;
                    copy4(to, &page.values[of][piece], policy);
                    if piece == 0 {
                        SCALES[buffer * 64 + k] = page.scales[of];
                    }
                } else {
                    *to = NOTHING;
                    if piece == 0 {
                        SCALES[buffer * 64 + k] = 0;
                    }
                }
                cp_async_commit_group();
            }
        };
        let step = parts as usize * PAGE;
        let mut first = part * PAGE;
        if first < n {
            load(first, 0);
        }
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        let mut buffer = 0;
        while first < n {
            let next = first + step;
            if next < n {
                load(next, buffer ^ 1);
            }
            let (even, odd) = score_8::<512, 128>(&query, shared!(VALUES), shared!(SCALES), buffer, warp * 8);
            // The first four lanes have eight scores in order. In the last block some may be of no key, and nothing
            // reads these.
            let at = first + warp * 8 + (lane & 3) * 2;
            if lane < 4 && at < n {
                let to: *mut u32 = if at < HALF {
                    place!(low, row * HALF + at, 2)
                } else {
                    place!(high, row * HALF + at - HALF, 2)
                };
                unsafe { *(to as *mut Pair) = Pair(rank_of(even), rank_of(odd)) };
            }
            if next < n {
                unsafe { cp_async_wait_group(0) };
            }
            thread::sync_threads();
            buffer ^= 1;
            first = next;
        }
    }
}

/// What the scorers write.
pub struct Scored<'a, 's, 'h, 't, 'n, 'b, Space: SpaceLayout> {
    /// A number for each key's score, in the scores' order, `stride` for each row.
    pub scores: &'a mut DisjointSlice<'s, u32, Space>,
    /// How many keys of a row have each upper 11 bits of their numbers. Blocks add to them.
    pub histogram: &'a mut DisjointSlice<'h, u32, Space>,
    /// All keys, for a row of up to 512, how many these are, and a zero for the layer that picks blocks.
    pub tops: &'a mut DisjointSlice<'t, i32, Space>,
    pub top_counts: &'a mut DisjointSlice<'n, i32, Space>,
    pub block_counts: &'a mut DisjointSlice<'b, i32, Space>,
}

/// Which of the keys a block scores: those of part `part` of `parts` of the pages that rank `rank` has. `most_keys` is
/// the length of the longest row in the launch, for more than one rank.
#[derive(Clone, Copy)]
pub struct Range {
    pub layer: i32,
    pub stride: u32,
    pub part: usize,
    pub parts: usize,
    pub rank: usize,
    pub ranks: usize,
    pub most_keys: u32,
    /// Only the first pages, from which `find_cutoffs` learns which others matter.
    pub seeds: bool,
}

/// A page that is being scored: its number in the row, where it is in the store, the keys of the longest row that has
/// it, those rows as bits, and whether it can be left out.
#[derive(Clone, Copy)]
struct Page {
    page: usize,
    entry: i32,
    end: i32,
    rows: u32,
    skip: bool,
}

/// Scores rows `first..end` on a part of their pages. The rows are at most `WIDTH`, and `WORDS` is 1024 times that.
/// Each of them has as many warps as fit. Rows of different slots may share pages with `FORKS`. With `SCREEN` it scores
/// what comes after the seeds, except for pages whose scales are below the `cutoffs` of all of its rows: such keys get
/// a score of zero, which is no key's.
#[inline(always)]
pub fn score_rows<
    const WIDTH: usize, const WORDS: usize, const FORKS: bool, const SCREEN: bool, Space: SpaceLayout,
>(
    index: &Index, out: &mut Scored<Space>, range: Range, cutoffs: &[i32], first: usize, end: usize, values: Values,
    scales: Scales, counts: *mut [u32; WORDS], lengths: *mut [i32; WIDTH], skips: *mut [bool; 2],
) {
    let Scored { scores, histogram, tops, top_counts, block_counts } = out;
    let threads = if WIDTH == 6 { 192 } else { 256 };
    let warps = if WIDTH > 4 { 1 } else { 8 / WIDTH };
    let thread = thread::threadIdx_x() as usize;
    let (lane, warp) = (thread & 31, thread >> 5);
    let (mine, sub) = (warp / warps, warp % warps);
    if thread < WIDTH {
        let row = first + thread;
        unsafe { (*lengths)[thread] = if row < end { keys_before(index.positions[row], index.ratio) } else { 0 } };
    }
    thread::sync_threads();
    let mut longest = 0;
    let mut q = 0;
    while q < WIDTH {
        let length = unsafe { (*lengths)[q] };
        longest = if length > longest { length } else { longest };
        q += 1;
    }
    if range.ranks == 1 && longest <= TOP as i32 {
        if range.part == 0 && !SCREEN {
            let mut q = 0;
            while q < WIDTH {
                let row = first + q;
                if row < end {
                    let length = unsafe { (*lengths)[q] };
                    if thread == 0 {
                        put!(top_counts, row, length);
                        if range.layer == BLOCK_LAYER {
                            put!(block_counts, row, 0);
                        }
                    }
                    let mut i = thread;
                    while (i as i32) < length {
                        put!(tops, row * TOP + i, i as i32);
                        i += threads;
                    }
                }
                q += 1;
            }
        }
        return;
    }
    let least = |a: usize, b: usize| if a < b { a } else { b };
    let row_pages = (longest as usize + PAGE - 1) / PAGE;
    let all_pages =
        if range.ranks > 1 && range.most_keys > 0 { (range.most_keys as usize + PAGE - 1) / PAGE } else { row_pages };
    let each = (all_pages + range.ranks - 1) / range.ranks;
    let rank_first = range.rank * each;
    let rank_end = least(row_pages, least(all_pages, rank_first + each));
    let seed_end = least(rank_end, rank_first + SEED_PAGES);
    let scan_first = if SCREEN { seed_end } else { rank_first };
    let scan_end = if range.seeds { seed_end } else { rank_end };
    if scan_end <= scan_first {
        return;
    }
    let each = (scan_end - scan_first + range.parts - 1) / range.parts;
    let page_first = scan_first + range.part * each;
    let page_end = least(scan_end, page_first + each);
    if page_first >= page_end {
        return;
    }
    let first_key = rank_first * PAGE;

    let mut i = thread;
    while i < WORDS {
        unsafe { (*counts)[i] = 0 };
        i += threads;
    }
    let my_row = first + mine;
    let my_length = unsafe { (*lengths)[mine] };
    let active = my_row < end && if range.ranks > 1 { my_length > first_key as i32 } else { my_length > TOP as i32 };
    let query = if active {
        Part::load(&index.queries[my_row], &index.weights[my_row * HEADS..my_row * HEADS + HEADS])
    } else {
        Part::EMPTY
    };

    // Every warp goes through the same pages. A lane of it stands for a row. The rows usually share all pages. If they
    // don't, a page is scored for each group of rows that share it.
    let row = first + lane;
    let live = lane < WIDTH && row < end;
    let length = if live { unsafe { (*lengths)[lane] } } else { 0 };
    let first_slot = index.slots[first];
    let slot = if FORKS && live { index.slots[row] } else { first_slot };
    let mixed = FORKS && warp::any(slot != first_slot);
    let cutoff = if live && SCREEN { cutoffs[row] } else { 0 };
    let policy = evict_last();
    let mut at = page_first;
    let mut pending = 0;
    let mut entry = -1;
    let mut load = |buffer: usize| -> (Page, bool) {
        let mut page = Page { page: at, entry: -1, end: longest, rows: u32::MAX, skip: false };
        let of = |slot: i32, keys: i32| entry_of(index.pages, slot, index.source, index.pages_per_slot, at, keys);
        if mixed {
            if pending == 0 {
                pending = warp::ballot(((at * PAGE) as i32) < length);
                entry = of(slot, length);
            }
            page.entry = warp::shuffle(entry as u32, pending.trailing_zeros()) as i32;
            page.rows = pending & warp::ballot(entry == page.entry);
            page.end = warp::redux_sync_max_i32(u32::MAX, if page.rows >> lane & 1 != 0 { length } else { 0 });
            pending &= !page.rows;
        } else {
            page.entry = of(first_slot, longest);
        }
        if pending == 0 {
            at += 1;
        }
        let more = at < page_end;
        let mut limit = 0;
        if SCREEN {
            let member = live && page.rows >> lane & 1 != 0 && length > (page.page * PAGE) as i32;
            // A page that isn't full can't be left out.
            let mine = if length >= ((page.page + 1) * PAGE) as i32 { cutoff } else { 0 };
            limit = warp::redux_sync_min_i32(u32::MAX, if member { mine } else { 255 });
        }
        let screen = limit > LEAST_SCALE;
        if screen {
            if warp == 0 {
                let mut most = 0;
                let mut half = 0;
                while half < 2 {
                    let i = half * 32 + lane;
                    let four = if page.entry >= 0 { index.keys[page.entry as usize].scales[i] } else { 0 };
                    unsafe { (*scales)[buffer * 64 + i] = four };
                    let scale = largest_scale(four);
                    most = if scale > most { scale } else { most };
                    half += 1;
                }
                let most = warp::redux_sync_max_i32(u32::MAX, most);
                if lane == 0 {
                    unsafe { (*skips)[buffer] = most < limit };
                }
            }
            thread::sync_threads();
            page.skip = unsafe { (*skips)[buffer] };
            if page.skip {
                return (page, more);
            }
        }
        let mut i = thread;
        while i < 256 {
            let (key, piece) = (i >> 2, i & 3);
            unsafe {
                let to = &raw mut (*values)[place_of(buffer, key, piece)];
                if page.entry >= 0 && ((page.page * PAGE + key) as i32) < page.end {
                    copy4(to, &index.keys[page.entry as usize].values[key][piece], policy);
                } else {
                    *to = NOTHING;
                }
            }
            i += threads;
        }
        if !screen && thread < 16 {
            // Four scales at once.
            let four = if page.entry >= 0 {
                let from = &index.keys[page.entry as usize].scales;
                unsafe { *((&raw const from[thread * 4]) as *const Quad) }
            } else {
                NOTHING
            };
            unsafe { *((&raw mut (*scales)[buffer * 64 + thread * 4]) as *mut Quad) = four };
        }
        unsafe { cp_async_commit_group() };
        (page, more)
    };
    // The histogram has 16 bits for each bin.
    let count = |score: u32| {
        let bin = (score >> 21) as usize;
        add(counts, (mine * BINS + bin) / 2, if bin & 1 != 0 { 1 << 16 } else { 1 });
    };
    let my_scores = my_row * range.stride as usize;
    let mut buffer = 0;
    let (mut page, mut more) = load(buffer);
    unsafe { cp_async_wait_group(0) };
    thread::sync_threads();
    loop {
        let has_next = more;
        let mut next = page;
        if has_next {
            (next, more) = load(buffer ^ 1);
        }
        let base = page.page * PAGE;
        let scored = active && (base as i32) < my_length && page.rows >> mine & 1 != 0;
        if SCREEN && scored && page.skip {
            let mut i = sub * 32 + lane;
            while i < PAGE {
                put!(scores, my_scores + base - first_key + i, 0);
                i += warps * 32;
            }
        } else if scored && warps == 8 {
            let (even, odd) = score_8(&query, values, scales, buffer, sub * 8);
            if lane < 4 {
                let key = base + sub * 8 + lane * 2;
                let to = my_scores + key - first_key;
                let (even, odd) = (rank_of(even), rank_of(odd));
                if ((key + 1) as i32) < my_length {
                    let to: *mut u32 = place!(scores, to, 2);
                    unsafe { *(to as *mut Pair) = Pair(even, odd) };
                    count(even);
                    count(odd);
                } else if (key as i32) < my_length {
                    put!(scores, to, even);
                    count(even);
                }
            }
        } else if scored {
            let mut n = 0;
            while n < 4 / warps {
                let col = sub * (PAGE / warps) + n * 16;
                let score = score_16(&query, values, scales, buffer, col);
                if lane >> 2 & 1 == 0 {
                    let key = base + col + key_of_lane();
                    if (key as i32) < my_length {
                        let rank = rank_of(score);
                        put!(scores, my_scores + key - first_key, rank);
                        count(rank);
                    }
                }
                n += 1;
            }
        }
        if !has_next {
            break;
        }
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        page = next;
        buffer ^= 1;
    }
    thread::sync_threads();
    let mut q = 0;
    while q < WIDTH {
        let row = first + q;
        let length = unsafe { (*lengths)[q] };
        if row < end && if range.ranks > 1 { length > first_key as i32 } else { length > TOP as i32 } {
            let mut b = thread;
            while b < BINS {
                let two = unsafe { (*counts)[(q * BINS + b) / 2] };
                let count = if b & 1 != 0 { two >> 16 } else { two & 0xFFFF };
                if count != 0 {
                    add_global!(histogram, row * BINS + b, count);
                }
                b += threads;
            }
        }
        q += 1;
    }
}

/// `lctx_csa2_indexer_mq_mxf4_radix_score_kernel<WIDTH, 512, FORKS, SCREEN>` (:5884): scores all keys of `WIDTH` rows
/// at a time on a part of their pages. See `score_rows`, `Scored` and `Range`. Without `SCREEN` there are no `cutoffs`.
macro_rules! scorer {
    ($name:ident, $width:literal, $threads:literal, $least:literal, $forks:literal, $screen:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $least)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                ratio >= 1, parts >= 1, ranks >= 1, rank < ranks, source < 4, queries.len() == positions.len(),
                slots.len() == positions.len(), weights.len() == 32 * positions.len(), parts <= grid.x,
                positions.len() <= $width * grid.y,
            ))]
            pub fn $name(
                queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
                mut scores: DisjointSlice<u32, Grid>, mut histogram: DisjointSlice<u32, Grid>,
                mut tops: DisjointSlice<i32, Grid>, mut top_counts: DisjointSlice<i32, Grid>,
                mut block_counts: DisjointSlice<i32, Grid>, layer: i32, source: u32, ratio: u32, pages_per_slot: u32,
                parts: u32, stride: u32, rank: u32, ranks: u32, most_keys: u32, seeds: u32, cutoffs: &[i32],
            ) {
                static mut VALUES: SharedArray<Quad, 512> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u32, 128, 16> = SharedArray::UNINIT;
                static mut COUNTS: SharedArray<u32, { $width * 1024 }> = SharedArray::UNINIT;
                static mut LENGTHS: SharedArray<i32, $width> = SharedArray::UNINIT;
                static mut SKIPS: SharedArray<bool, 2> = SharedArray::UNINIT;
                let _ = launch;
                let part = thread::blockIdx_x() as usize;
                let first = thread::blockIdx_y() as usize * $width;
                if first >= positions.len() || part >= parts as usize {
                    return;
                }
                let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
                let mut out = Scored {
                    scores: &mut scores, histogram: &mut histogram, tops: &mut tops, top_counts: &mut top_counts,
                    block_counts: &mut block_counts,
                };
                let range = Range {
                    layer, stride, part, parts: parts as usize, rank: rank as usize, ranks: ranks as usize, most_keys,
                    seeds: seeds != 0,
                };
                score_rows::<$width, { $width * 1024 }, $forks, $screen, _>(
                    &index, &mut out, range, cutoffs, first, positions.len(), shared!(VALUES), shared!(SCALES),
                    shared!(COUNTS), shared!(LENGTHS), shared!(SKIPS),
                );
            }
        }
    };
}

scorer!(score_1, 1, 256, 2, false, false);
scorer!(score_1_screened, 1, 256, 2, false, true);
scorer!(score_2, 2, 256, 2, false, false);
scorer!(score_2_screened, 2, 256, 2, false, true);
scorer!(score_2_forks, 2, 256, 2, true, false);
scorer!(score_2_forks_screened, 2, 256, 2, true, true);
scorer!(score_4, 4, 256, 2, false, false);
scorer!(score_4_screened, 4, 256, 2, false, true);
scorer!(score_4_forks, 4, 256, 2, true, false);
scorer!(score_4_forks_screened, 4, 256, 2, true, true);
scorer!(score_6, 6, 192, 3, false, false);
scorer!(score_6_screened, 6, 192, 3, false, true);
scorer!(score_6_forks, 6, 192, 3, true, false);
scorer!(score_6_forks_screened, 6, 192, 3, true, true);
scorer!(score_8_rows, 8, 256, 2, false, false);
scorer!(score_8_rows_screened, 8, 256, 2, false, true);
scorer!(score_8_forks, 8, 256, 2, true, false);
scorer!(score_8_forks_screened, 8, 256, 2, true, true);

/// `lctx_csa2_indexer_grouped_radix_score_kernel<512, SCREEN>` (:5917): the same for groups of up to eight rows of one
/// slot, each at its own width. `budget` blocks are divided among the groups, so that each has from `least` to `most`
/// of them. A row alone takes no part in the seeds, and is then scored as a whole.
macro_rules! grouped_scorer {
    ($name:ident, $screen:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            // No grid in the contract: how many groups there are stands in `groups`, on the GPU.
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                ratio >= 1, least >= 1, most >= least, source < 4, queries.len() == positions.len(),
                slots.len() == positions.len(), weights.len() == 32 * positions.len(), groups.len() == 1,
            ))]
            pub fn $name(
                queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
                mut scores: DisjointSlice<u32>, mut histogram: DisjointSlice<u32>, mut tops: DisjointSlice<i32>,
                mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>, groups: &[Groups],
                budget: u32, least: u32, most: u32, layer: i32, source: u32, ratio: u32, pages_per_slot: u32,
                stride: u32, seeds: u32, cutoffs: &[i32],
            ) {
                static mut VALUES: SharedArray<Quad, 512> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u32, 128, 16> = SharedArray::UNINIT;
                static mut COUNTS: SharedArray<u32, 8192> = SharedArray::UNINIT;
                static mut LENGTHS: SharedArray<i32, 8> = SharedArray::UNINIT;
                static mut SKIPS: SharedArray<bool, 2> = SharedArray::UNINIT;
                let _ = launch;
                let count = groups[0].count as u32;
                if count == 0 {
                    return;
                }
                let parts = budget / count;
                let parts = if parts < least { least } else if parts > most { most } else { parts } as usize;
                let block = thread::blockIdx_x() as usize;
                let group = block / parts;
                if group >= count as usize {
                    return;
                }
                let first = groups[0].first[group] as usize;
                let end = groups[0].first[group + 1] as usize;
                if seeds != 0 && end - first <= 1 {
                    return;
                }
                let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
                let mut out = Scored {
                    scores: &mut scores, histogram: &mut histogram, tops: &mut tops, top_counts: &mut top_counts,
                    block_counts: &mut block_counts,
                };
                let range = Range {
                    layer, stride, part: block % parts, parts, rank: 0, ranks: 1, most_keys: 0, seeds: seeds != 0,
                };
                // Width by width, with as much of the shared memory as each needs.
                if end - first <= 1 {
                    score_rows::<1, 1024, false, false, _>(
                        &index, &mut out, range, cutoffs, first, end, shared!(VALUES), shared!(SCALES),
                        shared!(COUNTS), shared!(LENGTHS), shared!(SKIPS),
                    );
                } else if end - first <= 2 {
                    score_rows::<2, 2048, false, $screen, _>(
                        &index, &mut out, range, cutoffs, first, end, shared!(VALUES), shared!(SCALES),
                        shared!(COUNTS), shared!(LENGTHS), shared!(SKIPS),
                    );
                } else if end - first <= 4 {
                    score_rows::<4, 4096, false, $screen, _>(
                        &index, &mut out, range, cutoffs, first, end, shared!(VALUES), shared!(SCALES),
                        shared!(COUNTS), shared!(LENGTHS), shared!(SKIPS),
                    );
                } else {
                    score_rows::<8, 8192, false, $screen, _>(
                        &index, &mut out, range, cutoffs, first, end, shared!(VALUES), shared!(SCALES),
                        shared!(COUNTS), shared!(LENGTHS), shared!(SKIPS),
                    );
                }
            }
        }
    };
}

grouped_scorer!(score_groups, false);
grouped_scorer!(score_groups_screened, true);
