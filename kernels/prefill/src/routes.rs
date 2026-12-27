//! The kernels that sort a chunk's routed pairs by expert, and cut the rows of each expert into tiles.
//!
//! A chunk has several parts, and the pairs of an expert keep the order of the parts. 48 blocks count the pairs of
//! each expert, one block turns the counts into places, and 48 blocks put the pairs there.

use crate::unknown;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{are_experts, put};

const EXPERTS: usize = 384;
const PARTS: usize = 48;
/// Experts of a token.
const PER_TOKEN: usize = 6;

/// `P24dWorkItem`: the first row of a tile and how many more tiles follow it, or all ones for all rows of the expert;
/// then the expert's place among the active ones, and the tile's place among the columns.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Work(pub u32, pub u16, pub u16);

/// `Ds41P16aWorkItem`: the same for one tile, in another order.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Tile(pub u16, pub u16, pub u32);

/// `ds41_expert_warp_sum` (include/ds41_prefill_expert_scan.cuh:12): the sum over the lanes up to this one.
#[inline(always)]
pub fn sum_to(count: u32, lane: usize) -> u32 {
    let mut sum = count;
    let mut by = 1u32;
    while by < 32 {
        let before = warp::shuffle_up_sync(u32::MAX, sum, by);
        if lane as u32 >= by {
            sum = sum.wrapping_add(before);
        }
        by <<= 1;
    }
    sum
}

/// `ds41_expert_prefix` (include/ds41_prefill_expert_scan.cuh:20): the sum over the threads before this one, and the
/// sum over all 384. It takes 12 words of shared memory that nothing else uses, from `$from`.
macro_rules! before {
    ($sums:ident, $from:expr, $thread:ident, $count:expr) => {{
        let count: u32 = $count;
        let from: usize = $from;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let sum = sum_to(count, lane);
        if lane == 31 {
            unsafe { $sums[from + warp] = sum };
        }
        thread::sync_threads();
        if warp == 0 {
            let all = sum_to(if lane < 12 { unsafe { $sums[from + lane] } } else { 0 }, lane);
            if lane < 12 {
                unsafe { $sums[from + lane] = all };
            }
        }
        thread::sync_threads();
        let warps = if warp > 0 { unsafe { $sums[from + warp - 1] } } else { 0 };
        (sum.wrapping_sub(count).wrapping_add(warps), unsafe { $sums[from + 11] })
    }};
}

/// `p37b::p13_rows` (include/ds41_prefill_w2_reuse_policy.hpp:46): up to how many rows an expert goes another way.
#[inline(always)]
pub fn few(cutoff: i32) -> u32 {
    if cutoff < 0 { 0 } else if cutoff < 16 { cutoff as u32 } else { 16 }
}

/// `p37b::tail_tile` (include/ds41_prefill_w2_reuse_policy.hpp:54): the size of the tile for an expert's last rows.
#[inline(always)]
pub fn last_tile(rows: u32, cutoff: i32) -> u32 {
    if rows <= few(cutoff) {
        return 0;
    }
    let last = (rows - 1) % 96 + 1;
    let small = if cutoff < 0 || cutoff > 32 { 32 } else { cutoff as u32 };
    if last <= small { 32 } else if last <= 64 { 64 } else { 96 }
}

/// `CsrWork96` (include/ds41_prefill_w1w3_tiled.cuh:555): the list of tiles of 96 rows and 192 columns, for each expert
/// one column of tiles after the other. All 384 threads take part, each with an expert.
///
/// - `$whole`: an item is all rows of an expert.
/// - `$sized`: last rows that fit into a tile of 32 or 64 go to one of two lists at the end of `$items`. A list has one
///   place for its length and one for each expert and column.
/// - `$group`: how many tiles an item may have.
/// - `$mixed`: `p43a`. A wave of 48 blocks mixes single-tile and multi-tile experts.
macro_rules! list_work {
    (
        $sums:ident, $thread:ident, $expert:expr, $rows:expr, $items:ident, $made:ident,
        $columns:ident, $whole:ident, $sized:ident, $cutoff:expr, $group:ident, $mixed:ident
    ) => {{
        let expert = $expert as u16;
        let mut rows: u32 = $rows;
        let room = $items.len();
        let columns = $columns as usize;
        if $sized {
            let size = if $mixed && rows > 96 { 96 } else { last_tile(rows, $cutoff) };
            let first = if rows > 0 { (rows - 1) / 96 * 96 } else { 0 };
            let mut half = 0usize;
            while half < 2 {
                let mine = size as usize == 32 * (half + 1);
                let (at, all) = before!($sums, half * 12, $thread, if mine { $columns } else { 0 });
                let list = room.wrapping_sub((half + 1) * (EXPERTS * columns + 1));
                if $thread == 0 {
                    assert!(list < room);
                    unsafe { $items.get_unchecked_mut(list).0 = all };
                }
                if mine {
                    let mut column = 0usize;
                    while column < columns {
                        put!($items, list.wrapping_add(1 + at as usize + column), Work(first, expert, column as u16));
                        column += 1;
                    }
                }
                half += 1;
            }
            if size != 96 {
                rows = first;
            }
        }
        if $mixed {
            // One block per 192-column panel: 16 M tiles per wave at TP4, 8 at TP2.
            let panels = if $columns == 6 { 6u32 } else { 3u32 };
            let per = 48 / panels;
            let tiles = (rows + 95) / 96;
            let (begin, all) = before!($sums, 24, $thread, if rows > 96 { tiles } else { ((rows > 0) as u32) << 16 });
            let (long, short) = (all & 0xffff, all >> 16);
            if $thread == 0 {
                let all = panels * (long + short);
                put!($made, 0, if all < room as u32 { all } else { room as u32 });
            }
            if rows > 0 {
                let share = (per * long + (long + short) / 2) / (long + short);
                let long_run = if share == 0 && long > 0 { 1 } else if share == per && short > 0 { per - 1 } else { share };
                let several = rows > 96;
                let run = if several { long_run } else { per - long_run };
                let other = if several { short } else { long };
                let mut index = if several { begin & 0xffff } else { begin >> 16 };
                let mut wave = index / run;
                let mut first = 0u32;
                while first < tiles {
                    let skipped = (wave + !several as u32) * (per - run);
                    let mut at = (panels * (index + if skipped < other { skipped } else { other })) as usize;
                    let past = first + (wave + 1) * run - index;
                    let past = if past < tiles { past } else { tiles };
                    let mut column = 0u16;
                    while column < panels as u16 {
                        let mut tile = first;
                        while tile < past && at < room {
                            put!($items, at, Work(96 * tile, expert, column));
                            at += 1;
                            tile += 1;
                        }
                        column += 1;
                    }
                    index += past - first;
                    first = past;
                    wave += 1;
                }
            }
        } else {
            let step = 96 * $group;
            let each = if rows == 0 { 0 } else if $whole { 1 } else { 1 + (rows - 1) / step };
            let (at, all) = before!($sums, 24, $thread, $columns * each);
            if $thread == 0 {
                put!($made, 0, if all < room as u32 { all } else { room as u32 });
            }
            let mut at = at as usize;
            let mut column = 0usize;
            while column < columns {
                let mut tile = 0u32;
                while tile < each && at < room {
                    let first = tile * step;
                    let left = (rows - 1 - first) / 96;
                    let more = if left < $group { left } else { $group - 1 };
                    put!($items, at, Work(if $whole { u32::MAX } else { first | more }, expert, column as u16));
                    at += 1;
                    tile += 1;
                }
                column += 1;
            }
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::{EXPERTS, Work, last_tile};

    // Exercise the actual device list builder with host prefix sums and stores.
    // An unwritten item or two writes to the same place must fail the test.
    fn mixed(counts: &[u32], columns: u32, room: usize) -> Vec<(u16, u32, u16)> {
        macro_rules! before {
            ($sums:ident, $base:expr, $thread:ident, $count:expr) => {
                ($sums[$thread], $sums[counts.len()])
            };
        }
        macro_rules! put {
            ($dst:ident, $i:expr, $value:expr) => {
                $dst[$i] = $value
            };
        }
        let mut sums = vec![0u32];
        for &rows in counts {
            let contribution = if rows > 96 { rows.div_ceil(96) } else { u32::from(rows != 0) << 16 };
            sums.push(sums.last().unwrap() + contribution);
        }
        let mut items = vec![Work(u32::MAX, u16::MAX, u16::MAX); room];
        let mut made = [u32::MAX];
        let (whole, sized, group, mixed) = (false, false, 1u32, true);
        for (thread, &rows) in counts.iter().enumerate() {
            list_work!(sums, thread, thread, rows, items, made, columns, whole, sized, -1, group, mixed);
        }
        assert!(made[0] as usize <= room);
        items.truncate(made[0] as usize);
        items.into_iter().map(|Work(row, expert, panel)| (expert, row, panel)).collect()
    }

    #[test]
    fn mixed_covers_each_expert_tile_and_panel_once() {
        let mut skew = [1u32; EXPERTS];
        skew[7] = 97;
        let mut wide = [256u32; EXPERTS]; // 16,384 rows, six picks per row
        wide[0] = 1;
        wide[1] += 255;
        for counts in [&[0][..], &[1, 0, 96], &[97, 192, 193], &[0, 1, 95, 96, 97, 16_384], &skew, &wide] {
            for panels in [3, 6] {
                let mut expected = Vec::new();
                for (expert, &rows) in counts.iter().enumerate() {
                    for row in (0..rows).step_by(96) {
                        for panel in 0..panels {
                            expected.push((expert as u16, row, panel as u16));
                        }
                    }
                }
                let mut actual = mixed(counts, panels, 24_576);
                for room in [0, 1, 47, 48, 49, expected.len().saturating_sub(1)] {
                    assert_eq!(mixed(counts, panels, room), &actual[..room.min(actual.len())]);
                }
                actual.sort_unstable();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn mixed_limits_weight_panel_runs_to_one_wave() {
        for panels in [3, 6] {
            let per = 48 / panels;
            let tasks = mixed(&[96 * 32], panels, 256);
            for (i, &(expert, row, panel)) in tasks.iter().enumerate() {
                let i = i as u32;
                assert_eq!((expert, row, panel), (0, 96 * ((i / 48) * per + i % per), (i % 48 / per) as u16));
            }
        }
    }
}

/// If the six experts at `$ids` of `$from` can be a token's.
macro_rules! are_fine {
    ($from:ident, $ids:expr) => {{
        let ids: usize = $ids;
        are_experts($from[ids], $from[ids + 1], $from[ids + 2], $from[ids + 3], $from[ids + 4], $from[ids + 5])
    }};
}

/// A kernel that counts the pairs of each expert, and one that puts them in their places, for some parts of a chunk.
/// They have no proof, since Lean takes over a minute for one part alone.
///
/// After a fault of the ring, a part can have old bytes. The C++ leaves out what is no expert, and then a kernel after
/// these waits for good for the token's missing pair. Here a token whose experts can't be a token's gets the first six
/// and weights of zero. The kernel that counts says so in `bad`, with the token's number in its part plus one.
macro_rules! sort_pairs {
    ($module:ident, $count:ident, $place:ident, $(
        ($from:ident, $weight:ident, $pairs:ident, $first:ident, $to:ident, $at:ident, $local:ident)
    ),+) => {
        #[cuda_module]
        pub mod $module {
            use super::*;

            /// `rt_moe_pack_csr_hist_ab_kernel` and `rt_moe_pack_csr_hist_ab_packed_kernel` for two parts, and
            /// `rt_moe_pack_csr_hist_ab4_packed_kernel` for four (include/ds41_prefill_w1w3_warp_tma.cuh:123, 237,
            /// 335): each block counts the experts in its share of the pairs of each part. The six experts of a token
            /// are at word `word` of its row of `row` words: 0 and 6 if there is nothing else.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                $($to.len() == 18432,)+ bad.len() == 1, 48 <= grid.x,
            ))]
            pub fn $count(
                $($from: &[u32],)+ $(mut $to: DisjointSlice<u32>,)+ bad: &[SystemAtomicU32], $($pairs: u32,)+ row: u32,
                word: u32,
            ) {
                $(static mut $local: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;)+
                let _ = launch;
                let part = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                if part >= PARTS {
                    return;
                }
                $(
                    unsafe { $local[lane].store(0, Relaxed) };
                    if lane < 128 {
                        unsafe { $local[256 + lane].store(0, Relaxed) };
                    }
                )+
                thread::sync_threads();
                $({
                    let share = $pairs.div_ceil(PARTS as u32);
                    let mut pair = part as u32 * share + lane as u32;
                    let past = (part as u32 * share + share).min($pairs);
                    while pair < past {
                        let (token, slot) = (pair as usize / PER_TOKEN, pair as usize % PER_TOKEN);
                        let ids = token * row as usize + word as usize;
                        let fine = are_fine!($from, ids);
                        if !fine && slot == 0 {
                            bad[0].store(token as u32 + 1, Relaxed);
                        }
                        let expert = if fine { $from[ids + slot] as usize } else { slot };
                        unsafe { $local[expert].fetch_add(1, Relaxed) };
                        pair += 256;
                    }
                })+
                thread::sync_threads();
                $(
                    put!($to, part * EXPERTS + lane, $local[lane].load(Relaxed));
                    if lane < 128 {
                        put!($to, part * EXPERTS + 256 + lane, $local[256 + lane].load(Relaxed));
                    }
                )+
            }

            /// `rt_moe_pack_csr_scatter_ab_kernel` and `rt_moe_pack_csr_scatter_ab_packed_kernel` for two parts, and
            /// `rt_moe_pack_csr_scatter_ab4_packed_kernel` for four (include/ds41_prefill_w1w3_warp_tma.cuh:165, 285,
            /// 387): writes the token, the weight and the slot of each pair to the next place of its expert and block.
            /// Tokens count from the start of the chunk. Every launch has a null `tok_to_pairs`, which is left out
            /// here.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                $($at.len() == 18432,)+ weights.len() == tokens.len(), slots.len() == tokens.len(), 48 <= grid.x,
            ))]
            pub fn $place(
                $($from: &[u32], $weight: &[u32],)+ $($at: &[u32],)+
                mut tokens: DisjointSlice<u32>, mut weights: DisjointSlice<u32>, mut slots: DisjointSlice<u8>,
                $($pairs: u32, $first: u32,)+ row: u32, word: u32, weight_word: u32,
            ) {
                $(static mut $local: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;)+
                let _ = launch;
                let part = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                if part >= PARTS {
                    return;
                }
                $(
                    unsafe { $local[lane].store($at[part * EXPERTS + lane], Relaxed) };
                    if lane < 128 {
                        unsafe { $local[256 + lane].store($at[part * EXPERTS + 256 + lane], Relaxed) };
                    }
                )+
                thread::sync_threads();
                $({
                    let share = $pairs.div_ceil(PARTS as u32);
                    let mut pair = part as u32 * share + lane as u32;
                    let past = part as u32 * share + share;
                    let past = if past < $pairs { past } else { $pairs };
                    while pair < past {
                        let token = pair / PER_TOKEN as u32;
                        let slot = pair % PER_TOKEN as u32;
                        let of = token as usize * row as usize + slot as usize;
                        let fine = are_fine!($from, of - slot as usize + word as usize);
                        let expert = if fine { $from[of + word as usize] as usize } else { slot as usize };
                        let to = unsafe { $local[expert].fetch_add(1, Relaxed) } as usize;
                        put!(tokens, to, $first + token);
                        put!(weights, to, if fine { $weight[of + weight_word as usize] } else { 0 });
                        put!(slots, to, slot as u8);
                        pair += 256;
                    }
                })+
            }
        }
    };
}
sort_pairs!(two, count_two, place_two,
    (from_a, weight_a, pairs_a, first_a, counts_a, at_a, A), (from_b, weight_b, pairs_b, first_b, counts_b, at_b, B));
sort_pairs!(four, count_four, place_four,
    (from_a, weight_a, pairs_a, first_a, counts_a, at_a, A), (from_b, weight_b, pairs_b, first_b, counts_b, at_b, B),
    (from_c, weight_c, pairs_c, first_c, counts_c, at_c, C), (from_d, weight_d, pairs_d, first_d, counts_d, at_d, D));

/// Reads an element of a `DisjointSlice`.
macro_rules! get {
    ($from:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at < $from.len());
        unsafe { *$from.get_unchecked_mut(at) }
    }};
}

/// Adds the counts of each part, lists the active experts and where their pairs start, and turns the counts into
/// places. `$then` runs in between, when `$place`, `$count` and `$sums` are known.
macro_rules! scan_parts {
    (
        $thread:ident, $sums:ident, $active:ident, $actives:ident, $counters:ident, $place:ident, $count:ident,
        [$(($counts:ident, $starts:ident, $total:ident, $next:ident)),+], $then:block
    ) => {
        if $thread < $counters.len() {
            put!($counters, $thread, 0);
        }
        $(let mut $total = 0u32;)+
        let mut part = 0usize;
        while part < PARTS {
            $($total += get!($counts, part * EXPERTS + $thread);)+
            part += 1;
        }
        let $count = 0 $(+ $total)+;
        let (start, all) = before!($sums, 36, $thread, $count);
        let ($place, found) = before!($sums, 48, $thread, ($count != 0) as u32);
        let next = start;
        $(let mut $next = next; let next = $next + $total;)+
        let _ = next;
        if $count != 0 {
            put!($active, $place as usize, $thread as u32);
            $(put!($starts, $place as usize, $next);)+
        }
        if $thread >= found as usize {
            put!($active, $thread, 0);
            $(put!($starts, $thread, all);)+
        }
        if $thread == 0 {
            $(put!($starts, EXPERTS, all);)+
            put!($actives, 0, found);
        }
        $then
        let mut part = 0usize;
        while part < PARTS {
            $(
                let count = get!($counts, part * EXPERTS + $thread);
                put!($counts, part * EXPERTS + $thread, $next);
                $next += count;
            )+
            part += 1;
        }
    };
}

/// Writes the tiles of an expert's rows, and returns nothing past the end of the list.
macro_rules! list_tiles {
    ($experts:ident, $firsts:ident, $at:expr, $tiles:expr, $expert:expr, $tile:expr) => {{
        let (at, tiles) = ($at as usize, $tiles as usize);
        let mut made = 0usize;
        while made < tiles && at + made < $experts.len() {
            put!($experts, at + made, $expert);
            put!($firsts, at + made, made as u32 * $tile);
            made += 1;
        }
    }};
}

#[cuda_module]
pub mod lists {
    use super::*;

    /// `rt_moe_pack_csr_scan_ab_kernel` (include/ds41_prefill_csr_scan_ab.cuh:33) for a chunk of two parts. One block
    /// with a thread for each expert. `starts` and `middles` say where the pairs of each active expert start in the two
    /// parts, and the counts become the places of each block's pairs. The slices that may be empty:
    ///
    /// - `counters`, which it sets to zero.
    /// - `tile_expert` and `tile_first`, the list of tiles of `tile` rows over both parts. If `later_expert` and
    ///   `later_first` aren't empty, there is a list for each part, with tiles of 128 rows: that is `SPLIT`.
    /// - `items`, the work for `list_work`: that is `CsrWork96`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        counts_a.len() == 18432, counts_b.len() == 18432, active.len() == 384, starts.len() == 385,
        middles.len() == 385, tile_first.len() == tile_expert.len(), later_first.len() == later_expert.len(),
    ))]
    pub fn scan_two(
        mut counts_a: DisjointSlice<u32>, mut counts_b: DisjointSlice<u32>, mut active: DisjointSlice<u32>,
        mut starts: DisjointSlice<u32>, mut middles: DisjointSlice<u32>, mut actives: DisjointSlice<u32>,
        mut tile_expert: DisjointSlice<u32>, mut tile_first: DisjointSlice<u32>, mut tiles: DisjointSlice<u32>,
        mut later_expert: DisjointSlice<u32>, mut later_first: DisjointSlice<u32>, mut later: DisjointSlice<u32>,
        mut counters: DisjointSlice<u32>, mut items: DisjointSlice<Work>, mut made: DisjointSlice<u32>,
        tile: u32, columns: u32, whole: bool, sized: bool, group: u32, mixed: bool,
    ) {
        static mut SUMS: SharedArray<u32, 72> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        scan_parts!(
            thread, SUMS, active, actives, counters, place, count,
            [(counts_a, starts, total_a, next_a), (counts_b, middles, total_b, next_b)],
            {
                if tile_expert.len() > 0 && later_expert.len() > 0 {
                    let (first, second) = ((total_a + 127) / 128, (total_b + 127) / 128);
                    let (at, all) = before!(SUMS, 60, thread, first + (second << 16));
                    list_tiles!(tile_expert, tile_first, at & 0xffff, first, place, 128);
                    list_tiles!(later_expert, later_first, at >> 16, second, place, 128);
                    if thread == 0 {
                        put!(tiles, 0, (all & 0xffff).min(tile_expert.len() as u32));
                        put!(later, 0, (all >> 16).min(later_expert.len() as u32));
                    }
                } else if tile_expert.len() > 0 {
                    let mine = (count + tile - 1) / tile;
                    let (at, all) = before!(SUMS, 60, thread, mine);
                    list_tiles!(tile_expert, tile_first, at, mine, place, tile);
                    if thread == 0 {
                        put!(tiles, 0, all.min(tile_expert.len() as u32));
                    }
                }
                if items.len() > 0 {
                    list_work!(
                        SUMS, thread, place, count, items, made, columns, whole, sized, -1, group, mixed
                    );
                }
            }
        );
    }

    /// `rt_moe_pack_csr_scan_ab4_kernel` (include/ds41_prefill_csr_scan_ab.cuh:129): `scan_two` for a chunk of four
    /// parts, without the tiles.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        counts_a.len() == 18432, counts_b.len() == 18432, counts_c.len() == 18432, counts_d.len() == 18432,
        active.len() == 384, starts_a.len() == 385, starts_b.len() == 385, starts_c.len() == 385, starts_d.len() == 385,
    ))]
    pub fn scan_four(
        mut counts_a: DisjointSlice<u32>, mut counts_b: DisjointSlice<u32>,
        mut counts_c: DisjointSlice<u32>, mut counts_d: DisjointSlice<u32>, mut active: DisjointSlice<u32>,
        mut starts_a: DisjointSlice<u32>, mut starts_b: DisjointSlice<u32>,
        mut starts_c: DisjointSlice<u32>, mut starts_d: DisjointSlice<u32>, mut actives: DisjointSlice<u32>,
        mut counters: DisjointSlice<u32>, mut items: DisjointSlice<Work>, mut made: DisjointSlice<u32>,
        columns: u32, whole: bool, sized: bool, group: u32, mixed: bool,
    ) {
        static mut SUMS: SharedArray<u32, 60> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        scan_parts!(
            thread, SUMS, active, actives, counters, place, count,
            [
                (counts_a, starts_a, total_a, next_a), (counts_b, starts_b, total_b, next_b),
                (counts_c, starts_c, total_c, next_c), (counts_d, starts_d, total_d, next_d)
            ],
            {
                list_work!(SUMS, thread, place, count, items, made, columns, whole, sized, -1, group, mixed);
            }
        );
    }

    /// `rt_p24d_build_work_96_kernel` (include/ds41_prefill_w1w3_tiled.cuh:605): `list_work` for experts whose pairs
    /// are sorted already. If `few_experts` isn't empty, it lists there the experts with up to `few(cutoff)` rows,
    /// which go another way, and sets the counter of that way to zero.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (starts.len() == 385,))]
    pub fn list_tiles_of_96(
        starts: &[u32], actives: &[u32], mut items: DisjointSlice<Work>, mut made: DisjointSlice<u32>,
        mut few_experts: DisjointSlice<u32>, mut few_made: DisjointSlice<u32>, mut counter: DisjointSlice<u32>,
        columns: u32, whole: bool, sized: bool, cutoff: i32, group: u32, mixed: bool,
    ) {
        static mut SUMS: SharedArray<u32, 48> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let rows = if (thread as u32) < actives[0] { starts[thread + 1] - starts[thread] } else { 0 };
        if few_experts.len() > 0 {
            let mine = rows > 0 && rows <= few(cutoff);
            let (at, all) = before!(SUMS, 36, thread, mine as u32);
            if mine {
                put!(few_experts, at as usize, thread as u32);
            }
            if thread == 0 {
                put!(few_made, 0, all);
                put!(counter, 0, 0);
            }
        }
        list_work!(SUMS, thread, thread, rows, items, made, columns, whole, sized, cutoff, group, mixed);
    }

    /// `rt_moe_build_tiles_seq_kernel` (src/runtime/04_prefill_wire_philox.cuh:101): the list of tiles of `tile` rows,
    /// for the rows from `starts` to `ends` of each active expert. `ends` is `starts` from its second element if the
    /// C++ has a null pointer. It sets `counters` to zero, which may be empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        starts.len() >= 384, ends.len() >= 384, tile_first.len() == tile_expert.len(),
    ))]
    pub fn list_tiles_in_order(
        starts: &[u32], ends: &[u32], actives: &[u32],
        mut tile_expert: DisjointSlice<u32>, mut tile_first: DisjointSlice<u32>, mut tiles: DisjointSlice<u32>,
        mut counters: DisjointSlice<u32>, tile: u32,
    ) {
        static mut SUMS: SharedArray<u32, 12> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        if thread < counters.len() {
            put!(counters, thread, 0);
        }
        let rows = if (thread as u32) < actives[0] { ends[thread] - starts[thread] } else { 0 };
        let mine = (rows + tile - 1) / tile;
        let (at, all) = before!(SUMS, 0, thread, mine);
        list_tiles!(tile_expert, tile_first, at, mine, thread as u32, tile);
        if thread == 0 {
            put!(tiles, 0, all.min(tile_expert.len() as u32));
        }
    }

    /// `rt_p16a_build_expert_work_kernel` (include/ds41_prefill_w1w3_warp_tma.cuh:75): the list of tiles of `tile`
    /// rows, for each expert one column of tiles after the other. One thread writes it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        made.len() == 1, actives.len() == 1,
    ))]
    #[verify(no_oob_idx(items, made, actives), disjoint_writes(items, made))]
    pub fn list_tiles_by_one(
        starts: &[u32], actives: &[u32], items: &mut [Tile], made: &mut [u32], tile: u32, columns: u32,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 || thread::threadIdx_x() != 0 {
            return;
        }
        let count = actives[0];
        let mut all = 0usize;
        let mut expert = 0u32;
        while expert < count {
            let rows = starts[unknown(expert + 1) as usize].wrapping_sub(starts[unknown(expert) as usize]);
            let mut column = 0u32;
            while column < columns {
                let mut first = 0u32;
                while first < rows {
                    if all < items.len() {
                        items[all] = Tile(expert as u16, column as u16, first);
                        all += 1;
                    }
                    first = first.wrapping_add(tile);
                }
                column += 1;
            }
            expert += 1;
        }
        made[0] = all as u32;
    }

    /// `p15o_zipf_interleave_tile_order_kernel` (include/ds41_prefill_discard_stride.cuh:278): the list of tiles with
    /// the experts of most rows first, dealt from both ends, so that tiles of large experts run beside those of small
    /// ones.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        starts.len() == 385, tile_first.len() == tile_expert.len(),
    ))]
    pub fn list_tiles_from_both_ends(
        starts: &[u32], actives: &[u32], mut tile_expert: DisjointSlice<u32>, mut tile_first: DisjointSlice<u32>,
        mut tiles: DisjointSlice<u32>, tile: u32,
    ) {
        static mut ROWS: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        static mut ORDER: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        static mut FIRST: SharedArray<u32, 385> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let count = (actives[0] as usize).min(EXPERTS);
        let rows = if thread < count { starts[thread + 1] - starts[thread] } else { 0 };
        unsafe { ROWS[thread] = rows };
        thread::sync_threads();
        if thread < count {
            let mut place = 0usize;
            let mut other = 0usize;
            while other < count {
                let its = unsafe { ROWS[other] };
                if its > rows || (its == rows && other < thread) {
                    place += 1;
                }
                other += 1;
            }
            unsafe { ORDER[place] = thread as u32 };
        }
        thread::sync_threads();
        let room = tile_expert.len() as u32;
        if thread == 0 {
            let mut all = 0u32;
            let mut place = 0usize;
            unsafe { FIRST[0] = 0 };
            while place < count {
                all += unsafe { ROWS[ORDER[place] as usize] }.div_ceil(tile);
                unsafe { FIRST[place + 1] = all };
                place += 1;
            }
            put!(tiles, 0, all.min(room));
        }
        thread::sync_threads();
        if thread < count {
            let all = unsafe { FIRST[count] }.min(room);
            let expert = unsafe { ORDER[thread] };
            let (first, past) = unsafe { (FIRST[thread], FIRST[thread + 1]) };
            let mut at = first;
            while at < past && at < all {
                let to = if at < all.div_ceil(2) { at * 2 } else { (all - 1 - at) * 2 + 1 };
                put!(tile_expert, to as usize, expert);
                put!(tile_first, to as usize, (at - first) * tile);
                at += 1;
            }
        }
    }
}
