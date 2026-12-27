//! The search for the 512 old tokens of a decode step with up to eight rows, in three kernels where the others of the
//! index take up to nine. `ask` makes the queries, `score_*_early` score all keys, and `choose_keys` picks the best.
//! These two are for rows of up to 16384 keys, and they start while the kernel before them still ends.
//!
//! The kernels are those of ds41-fast's include/ds41_kv_search.cuh.

use crate::key_scores::{Index, KeyPage, Range, Scored, score_rows};
use crate::prim::{evict_first, load4, pair, sin_cos, two};
use crate::top_keys::{
    BINS, BLOCK_KEYS, BLOCK_LAYER, HEADS, PAGE, Pair, Query, SOURCES, Search, TOP, WORDS, add, keep_best, keys_before,
    pack_group,
};
use crate::{place, shared};
use cuda_device::async_copy::{
    cp_async_ca_8, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::float::mul_rn_f32 as times;
use cuda_device::wmma::{ldmatrix_x2, mma_m16n8k16_f32_bf16, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread,
};
use ds41_common::{NOTHING, Quad, let_the_next_kernel_start, put, take, wait_for_the_kernel_before};

/// Most rows of a launch.
const ROWS: usize = 8;
/// The blocks that weigh heads, eight each.
const HEAD_BLOCKS: usize = HEADS / 8;
/// Pieces of 16 bytes in a row of the model, which is in bf16, and in one of the query's 1280 inputs, in e4m3.
const WIDE_ROW: usize = 640;
const ROW: usize = 80;
/// Pieces of 16 bytes of a row that a block multiplies in one step.
const STEP: usize = 16;
/// Keys for each thread of `choose_keys`.
const EACH: usize = BLOCK_KEYS / 256;

/// Where a piece of a row of the weights lies in shared memory. Two neighbours are eight places apart, so that a thread
/// that has both stores them to different banks.
#[inline(always)]
fn apart(row: usize, piece: usize) -> usize {
    row * STEP + (((piece & 1) << 3 | piece >> 1) ^ row & 7)
}

/// `front_kernel` (:27): the index's queries of up to eight rows, and the weights of their heads. The first four blocks
/// weigh eight heads each. Each of the others makes 32 columns of the queries from the 1280 inputs in `x`, which have a
/// scale for each 32, turns those of a head's upper half by the row's position, and packs them as e2m1 codes, as
/// `pack_queries` does. `normed` has the rows of the model.
#[cuda_module]
pub mod ask {
    use super::*;

    /// Steps of shared memory that the blocks for the heads have at a time, and pieces of 16 bytes in one of a matrix.
    const STAGES: usize = 4;
    const TILE: usize = ROWS * STEP;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        grid.x == 132, positions.len() <= 8, x.len() == 80 * positions.len(), x_scales.len() == 5 * positions.len(),
        w.len() == 327680, w_scales.len() == 640, normed.len() == 640 * positions.len(), heads.len() == 20480,
        speeds.len() == 32, queries.len() == positions.len(), weights.len() == 32 * positions.len(),
    ))]
    pub fn ask(
        x: &[Quad], x_scales: &[u64], w: &[Quad], w_scales: &[u64], normed: &[Quad], heads: &[Quad], positions: &[i32],
        speeds: &[f32], mut queries: DisjointSlice<Query>, mut weights: DisjointSlice<f32>,
    ) {
        // For the heads: a tile of `normed` for each stage, and then those of `heads`. For the queries: two of `x`, and
        // one of `w` with 32 rows. In the end the block's columns of the queries, in bf16.
        static mut TILES: SharedArray<Quad, { STAGES * TILE * 2 }, 16> = SharedArray::UNINIT;
        static mut X_SCALES: SharedArray<u8, { 2 * ROWS * 8 }, 8> = SharedArray::UNINIT;
        static mut W_SCALES: SharedArray<u8, 16, 8> = SharedArray::UNINIT;
        let _ = launch;
        let rows = positions.len();
        let block = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let (lane, warp) = (thread & 31, thread >> 5);
        let (g, t) = (lane >> 2, lane & 3);
        let tiles = &raw mut TILES as *mut Quad;
        let mut sums = [0.0f32; 4];

        if block < HEAD_BLOCKS {
            const STEPS: usize = WIDE_ROW / STEP;
            let first_head = block * 8;
            let (row, piece) = (thread / STEP, thread % STEP);
            let at = row * STEP + (piece ^ row);
            if row >= rows {
                #[unroll]
                for stage in 0..STAGES {
                    unsafe { *tiles.add(stage * TILE + thread) = NOTHING };
                }
            }
            let ask_for = |step: usize| unsafe {
                let to = step % STAGES * TILE + at;
                let from = step * STEP + piece;
                if row < rows {
                    copy(tiles.add(to), &normed[row * WIDE_ROW + from]);
                }
                copy(tiles.add(STAGES * TILE + to), &heads[(first_head + row) * WIDE_ROW + from]);
                cp_async_commit_group();
            };
            #[unroll]
            for step in 0..STAGES - 1 {
                ask_for(step);
            }
            let mut step = 0;
            while step < STEPS {
                if step + STAGES - 1 < STEPS {
                    ask_for(step + STAGES - 1);
                    unsafe { cp_async_wait_group(3) };
                } else {
                    unsafe { cp_async_wait_all() };
                }
                thread::sync_threads();
                if warp == 0 {
                    let word = |matrix: usize, piece: usize| unsafe {
                        let at = matrix * STAGES * TILE + step % STAGES * TILE + g * STEP + (piece ^ g);
                        *(tiles.add(at) as *const u32).add(t)
                    };
                    #[unroll]
                    for i in 0..STEP / 2 {
                        let (a, b) = ([word(0, i * 2), 0, word(0, i * 2 + 1), 0], [word(1, i * 2), word(1, i * 2 + 1)]);
                        sums = unsafe { mma_m16n8k16_f32_bf16(sums, a, b) };
                    }
                }
                thread::sync_threads();
                step += 1;
            }
            let_the_next_kernel_start();
            if warp == 0 && g < rows {
                // As `scale_weights` does it.
                let scaled = |sum: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(sum)) * (1.0 / 64.0);
                let to = g * HEADS + first_head + t * 2;
                put!(weights, to, scaled(sums[0]));
                put!(weights, to + 1, scaled(sums[1]));
            }
            return;
        }

        const STEPS: usize = ROW / STEP;
        let block = block - HEAD_BLOCKS;
        let (x_by, w_by) = (&raw mut X_SCALES as *mut u8, &raw mut W_SCALES as *mut u8);
        let w_tile = unsafe { tiles.add(2 * TILE) };
        let mut u = thread;
        while u < (ROWS - rows) * STEP {
            let (row, piece) = (rows + u / STEP, u % STEP);
            #[unroll]
            for stage in 0..2 {
                unsafe {
                    *tiles.add(stage * TILE + row * STEP + piece) = NOTHING;
                    if piece & 1 == 0 {
                        *x_by.add((stage * ROWS + row) * 8 + piece / 2) = 127;
                    }
                }
            }
            u += 128;
        }
        // The threads have the next step of the weights in registers, two pairs of neighbours each, since they come
        // with a hint for L2.
        let policy = evict_first();
        let mut next = [NOTHING; 4];
        let ask_for = |step: usize, next: &mut [Quad; 4]| {
            let stage = step & 1;
            if thread == 0 {
                unsafe { copy_scales(w_by.add(stage * 8), &w_scales[block * 5 + step]) };
            }
            #[unroll]
            for i in 0..2 {
                let pair = i * 128 + thread;
                let from = (block * 32 + pair / 8) * ROW + step * STEP + pair % 8 * 2;
                next[i * 2] = load4(&w[from], policy);
                next[i * 2 + 1] = load4(&w[from + 1], policy);
            }
            if thread < rows {
                unsafe { copy_scales(x_by.add((stage * ROWS + thread) * 8), &x_scales[thread * 5 + step]) };
            }
            let (row, piece) = (thread / STEP, thread % STEP);
            if row < rows {
                let to = stage * TILE + row * STEP + (piece ^ row);
                unsafe { copy(tiles.add(to), &x[row * ROW + step * STEP + piece]) };
            }
            unsafe { cp_async_commit_group() };
        };
        ask_for(0, &mut next);
        let mut step = 0;
        while step < STEPS {
            #[unroll]
            for i in 0..2 {
                let pair = i * 128 + thread;
                let (row, piece) = (pair / 8, pair % 8 * 2);
                unsafe {
                    *w_tile.add(apart(row, piece)) = next[i * 2];
                    *w_tile.add(apart(row, piece + 1)) = next[i * 2 + 1];
                }
            }
            if step + 1 < STEPS {
                ask_for(step + 1, &mut next);
                unsafe { cp_async_wait_group(1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            let (row, column) = (lane & 7, warp * 8 + (lane & 7));
            let stage = step & 1;
            #[unroll]
            for i in 0..8 {
                let piece = i * 2 + (lane >> 3 & 1);
                unsafe {
                    let x = ldmatrix_x2(tiles.add(stage * TILE + row * STEP + (piece ^ row)) as *const u32);
                    let w = ldmatrix_x2(w_tile.add(apart(column, piece)) as *const u32);
                    let (x_by, w_by) = (*x_by.add((stage * ROWS + g) * 8 + i), *w_by.add(stage * 8 + i));
                    sums = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                        sums, [x[0], 0, x[1], 0], w, x_by as u32, 0, 0, w_by as u32, 0, 0,
                    );
                }
            }
            thread::sync_threads();
            step += 1;
        }
        let_the_next_kernel_start();
        let column = warp * 8 + t * 2;
        let dimension = (block & 3) * 32 + column;
        let mut value = pair(sums[0], sums[1]);
        if dimension >= 64 && g < rows {
            let (sine, cosine) = sin_cos(positions[g] as f32 * speeds[(dimension - 64) >> 1]);
            let (a, b) = two(value);
            value = pair(cosine.mul_add(a, -times(sine, b)), cosine.mul_add(b, times(sine, a)));
        }
        unsafe { *(tiles as *mut u32).add(g * 16 + column / 2) = value };
        thread::sync_threads();
        if thread < rows {
            let of = |i: usize| unsafe { *tiles.add(thread * 4 + i) };
            let (codes, scale) = pack_group([of(0), of(1), of(2), of(3)]);
            let (head, part) = (block >> 2, block & 3);
            let to: *mut Query = place!(queries, thread, 1);
            unsafe {
                *((&raw mut (*to).values[head][part * 4]) as *mut Quad) = codes;
                *((&raw mut (*to).scales[head]) as *mut u8).add(part) = scale as u8;
            }
        }
    }
}

/// Starts to copy 16 bytes to shared memory.
///
/// # Safety
/// Nobody touches the place in shared memory until the copy has arrived.
#[inline(always)]
unsafe fn copy(to: *mut Quad, from: &Quad) {
    unsafe { cp_async_cg_16(to as *mut u32, from as *const Quad as *const u32) };
}

/// Starts to copy eight scales to shared memory.
///
/// # Safety
/// As for `copy`.
#[inline(always)]
unsafe fn copy_scales(to: *mut u8, from: &u64) {
    unsafe { cp_async_ca_8(to as *mut u32, from as *const u64 as *const u32) };
}

/// `score_kernel<WIDTH>` (:154): scores all keys of up to `WIDTH` rows. It is `score_rows` for a launch that starts
/// early. All blocks share the pages. See `Scored` for what it writes.
macro_rules! early_scorer {
    ($name:ident, $width:literal, $threads:literal, $least:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[programmatic_dependent_launch]
            #[launch_bounds($threads, $least)]
            // Any grid: the blocks share all pages.
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                ratio >= 1, source < 4, positions.len() <= $width, queries.len() == positions.len(),
                slots.len() == positions.len(), weights.len() == 32 * positions.len(),
                tops.len() == 512 * positions.len(), top_counts.len() == positions.len(),
                block_counts.len() == positions.len(),
            ))]
            pub fn $name(
                queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
                mut scores: DisjointSlice<u32>, mut histogram: DisjointSlice<u32>, mut tops: DisjointSlice<i32>,
                mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>, layer: i32, source: u32,
                ratio: u32, pages_per_slot: u32, stride: u32,
            ) {
                static mut VALUES: SharedArray<Quad, 512> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u32, 128, 16> = SharedArray::UNINIT;
                static mut COUNTS: SharedArray<u32, { $width * 1024 }> = SharedArray::UNINIT;
                static mut LENGTHS: SharedArray<i32, $width> = SharedArray::UNINIT;
                static mut SKIPS: SharedArray<bool, 2> = SharedArray::UNINIT;
                let _ = launch;
                let_the_next_kernel_start();
                wait_for_the_kernel_before();
                let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
                let mut out = Scored {
                    scores: &mut scores, histogram: &mut histogram, tops: &mut tops, top_counts: &mut top_counts,
                    block_counts: &mut block_counts,
                };
                let range = Range {
                    layer, stride, part: thread::blockIdx_x() as usize, parts: thread::gridDim_x() as usize, rank: 0,
                    ranks: 1, most_keys: 0, seeds: false,
                };
                score_rows::<$width, { $width * 1024 }, { $width > 1 }, false, _>(
                    &index, &mut out, range, &[], 0, positions.len(), shared!(VALUES), shared!(SCALES), shared!(COUNTS),
                    shared!(LENGTHS), shared!(SKIPS),
                );
            }
        }
    };
}

early_scorer!(score_1_early, 1, 256, 2);
early_scorer!(score_2_early, 2, 256, 2);
early_scorer!(score_4_early, 4, 256, 2);
early_scorer!(score_6_early, 6, 192, 3);
early_scorer!(score_8_early, 8, 256, 2);

/// `Search::refine` for keys whose numbers a thread has in registers.
#[device]
fn refine<const BITS: u32>(
    search: Search, keys: &[u32; EACH], counts: *mut [u32; BINS], totals: *mut [u32; 8], found: *mut [u32; 2],
    shift: u32,
) -> Search {
    let mut bin = thread::threadIdx_x() as usize;
    while bin < 1 << BITS {
        unsafe { (*counts)[bin] = 0 };
        bin += 256;
    }
    thread::sync_threads();
    #[unroll]
    for j in 0..EACH {
        if keys[j] != 0 && (keys[j] ^ search.pivot) >> shift >> BITS == 0 {
            add(counts, (keys[j] >> shift & ((1 << BITS) - 1)) as usize, 1);
        }
    }
    thread::sync_threads();
    search.digit::<BITS>(counts, totals, found, shift)
}

/// `select_kernel` (:173): the best 512 keys of each row in order, the lower one of two with the same score, and the
/// entry of the store for each, as `find_entries` finds it. A row of fewer keys gets them all. The histogram of the
/// scores' upper bits, which `score_*_early` leaves, is zero again after it. In the layer that picks blocks, a row that
/// is too short for them gets a count of zero.
#[cuda_module]
pub mod choose_keys {
    use super::*;

    #[kernel(launch_context = launch)]
    #[programmatic_dependent_launch]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        grid.x == positions.len(), ratio >= 1, source < 4, slots.len() == positions.len(),
        tops.len() == 512 * positions.len(), entries.len() == tops.len(), top_counts.len() == positions.len(),
        block_counts.len() == positions.len(),
    ))]
    pub fn choose_keys(
        scores: &[u32], stride: u32, mut histogram: DisjointSlice<u32>, slots: &[i32], positions: &[i32], pages: &[i32],
        mut tops: DisjointSlice<i32>, mut top_counts: DisjointSlice<i32>, mut block_counts: DisjointSlice<i32>,
        mut entries: DisjointSlice<i32>, layer: i32, source: u32, ratio: u32, pages_per_slot: u32,
    ) {
        static mut COUNTS: SharedArray<u32, BINS> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u32, 2> = SharedArray::UNINIT;
        static mut MASKS: SharedArray<Pair, WORDS> = SharedArray::UNINIT;
        static mut BEFORE: SharedArray<u32, WORDS> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let n = keys_before(positions[row], ratio);
        let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
        wait_for_the_kernel_before();
        if thread == 0 {
            put!(top_counts, row, if n < TOP as i32 { n } else { TOP as i32 });
            if layer == BLOCK_LAYER && n < BLOCK_KEYS as i32 {
                put!(block_counts, row, 0);
            }
        }
        let entry = |key: usize| {
            let page = pages[table + key / PAGE];
            if page >= 0 { page << 6 | (key % PAGE) as i32 } else { -1 }
        };
        if n <= TOP as i32 {
            let_the_next_kernel_start();
            let mut i = thread;
            while i < TOP {
                if (i as i32) < n {
                    put!(tops, row * TOP + i, i as i32);
                }
                put!(entries, row * TOP + i, if (i as i32) < n { entry(i) } else { -1 });
                i += 256;
            }
            return;
        }
        let n = n as usize;
        // No score has the number 0.
        let mut keys = [0u32; EACH];
        #[unroll]
        for j in 0..EACH {
            let i = j * 256 + thread;
            keys[j] = if i < n { scores[row * stride as usize + i] } else { 0 };
        }
        let counts: *mut [u32; BINS] = shared!(COUNTS);
        let (totals, found): (*mut [u32; 8], *mut [u32; 2]) = (shared!(TOTALS), shared!(FOUND));
        #[unroll]
        for j in 0..BINS / 256 {
            let bin = j * 256 + thread;
            unsafe { COUNTS[bin] = take!(histogram, row * BINS + bin) };
            put!(histogram, row * BINS + bin, 0);
        }
        thread::sync_threads();
        let search = Search { pivot: 0, need: TOP as u32 }.digit::<11>(counts, totals, found, 21);
        let search = refine::<11>(search, &keys, counts, totals, found, 10);
        let search = refine::<10>(search, &keys, counts, totals, found, 0);
        keep_best(
            &keys, n, search, totals, shared!(MASKS), shared!(BEFORE), || let_the_next_kernel_start(), |at, key| {
                put!(tops, row * TOP + at, key as i32);
                put!(entries, row * TOP + at, entry(key));
            },
        );
    }
}
