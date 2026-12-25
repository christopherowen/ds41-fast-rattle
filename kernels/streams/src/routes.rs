//! Which six experts each row of a decode step goes to, and the lists of the pairs of a row and an expert.
//!
//! Pairs are listed by expert: `rows` and `listed` have the rows and weights of the experts' pairs one after another,
//! `active` has the experts that have any, and `starts` where each of these begins. `places` says where a row's pair
//! went, and `slots` which of the row's six it is.
//!
//! The paths and lines are those of ds41-fast's include/ds41_decode_fused.cuh.

use crate::shared::score_one_far_ahead;
use ds41_ring::span::Sink;
use crate::tools::{either, kernels, load_cg, place, start_next_kernel, wait_if_early};
use crate::wire::last_of;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32, DeviceAtomicU32, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, device, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{Grid, put};

/// The experts that a row chooses from, and how many it takes.
const EXPERTS: usize = 384;
const PICKS: usize = 6;

/// The id for a pick that found no expert.
const NONE: u32 = 1 << 29;

/// The lanes with a pick.
const PICKING: u32 = 0x3F;

/// An integer in the order of the sums, or 0 for one that is no number or not above -1e30.
#[inline(always)]
fn key_of(sum: f32) -> u32 {
    let bits = sum.to_bits();
    if !(sum >= -1e30) {
        0
    } else if sum == 0.0 {
        1 << 31
    } else if bits >> 31 != 0 {
        !bits
    } else {
        bits ^ 1 << 31
    }
}

/// Puts the larger of two keys first, or the one with the lower number if they are the same.
#[inline(always)]
fn in_order(a: (u32, u32), b: (u32, u32)) -> ((u32, u32), (u32, u32)) {
    if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { (b, a) } else { (a, b) }
}

/// Finds a row's best six by `sums`, the highest first and the lower id of two equal ones. Each lane has 12 of the 384
/// experts, and each of the first six gets an id. `router_select_top6` (:2755): both of its ways have the same result.
#[device]
#[inline(always)]
fn pick(sums: [f32; 12], lane: usize) -> u32 {
    let mut keys = [[0u32; 4]; 3];
    // The numbers of the sums that the keys come from, two bits for each.
    let mut from = [0u32; 3];
    #[unroll]
    for g in 0..3usize {
        let key = |j: usize| (key_of(sums[g * 4 + j]), j as u32);
        let (a, b) = in_order(key(0), key(1));
        let (c, d) = in_order(key(2), key(3));
        let (a, c) = in_order(a, c);
        let (b, d) = in_order(b, d);
        let (b, c) = in_order(b, c);
        keys[g] = [a.0, b.0, c.0, d.0];
        from[g] = a.1 | b.1 << 2 | c.1 << 4 | d.1 << 6;
    }
    let mut own = 0;
    #[unroll]
    for k in 0..PICKS {
        let (mut best, mut at) = (keys[0][0], from[0] & 3);
        if keys[1][0] > best {
            (best, at) = (keys[1][0], 4 + (from[1] & 3));
        }
        if keys[2][0] > best {
            (best, at) = (keys[2][0], 8 + (from[2] & 3));
        }
        let id = at * 32 + lane as u32;
        let most = warp::redux_sync_max_u32(u32::MAX, best);
        let won = warp::redux_sync_min_i32(u32::MAX, if best == most && best != 0 { id } else { NONE } as i32) as u32;
        #[unroll]
        for g in 0..3usize {
            if won == id && at as usize / 4 == g {
                keys[g] = [keys[g][1], keys[g][2], keys[g][3], 0];
                from[g] >>= 2;
            }
        }
        if lane == k {
            own = won;
        }
    }
    own
}

/// Gives the lanes of a row without six experts the lowest ids that it doesn't have. A row with too few experts, or
/// with a sum of scores that is no number, goes to `bad` as its number plus one, if there is one. Returns the id, and
/// if the row was such a one. `ds41::router_guard::repair_lanes` (include/ds41_router_guard.cuh:80).
#[device]
#[inline(always)]
fn repaired(id: u32, sum: f64, lane: usize, row: usize, bad: &[SystemAtomicU32]) -> (u32, bool) {
    let missing = warp::ballot_sync(PICKING, id >= EXPERTS as u32);
    if missing == 0 && sum < 1e300 {
        return (id, false);
    }
    let mut used = 0u32;
    #[unroll]
    for k in 0..PICKS {
        let other = warp::shuffle_sync(PICKING, id, k as u32);
        if other < 32 {
            used |= 1 << other;
        }
    }
    let mut id = id;
    if missing >> lane & 1 != 0 {
        let mut free = !used;
        let mut skip = (missing & (1 << lane) - 1).count_ones();
        while skip > 0 {
            free &= free - 1;
            skip -= 1;
        }
        id = free.trailing_zeros();
    }
    if lane == 0 && bad.len() > 0 {
        bad[0].store(row as u32 + 1, Relaxed);
    }
    (id, true)
}

/// What the threads of a block share: for each expert a bit for each row that has it, in words of 32 rows, and where
/// its pairs begin; for each pair the expert and the weight; and nine sums over the experts of a warp.
#[derive(Clone, Copy)]
struct Shared {
    masks: *const BlockAtomicU32,
    first: *mut u32,
    ids: *mut u16,
    weights: *mut f32,
    sums: *mut u32,
}

/// The lists.
#[derive(Clone, Copy)]
struct Lists {
    active: Sink<u32>,
    starts: Sink<u32>,
    rows: Sink<u32>,
    weights: Sink<f32>,
    places: Sink<u32>,
    slots: Sink<u8>,
    actives: Sink<u32>,
}

/// The rows that have an expert, up to 32 for each word, of which `words` are in use. With `row`, only those before it.
///
/// # Safety
/// The masks are complete.
#[device]
#[inline(always)]
unsafe fn rows_with(masks: *const BlockAtomicU32, words: usize, expert: usize, row: usize) -> u32 {
    let mut count = 0;
    #[unroll]
    for word in 0..6usize {
        if word < words {
            let mask = unsafe { &*masks.add(word * EXPERTS + expert) }.load(Relaxed);
            let before = if word < row / 32 {
                u32::MAX
            } else if word == row / 32 {
                (1 << row % 32) - 1
            } else {
                0
            };
            count += (mask & before).count_ones();
        }
    }
    count
}

/// Adds up two numbers over the lanes below and this one, for 32 or four lanes.
#[device]
#[inline(always)]
fn up_to(mut a: u32, mut b: u32, lane: usize, lanes: usize) -> (u32, u32) {
    #[unroll]
    for bit in 0..5usize {
        let far = 1 << bit;
        if far < lanes {
            let (x, y) = (warp::shuffle_up(a, far as u32), warp::shuffle_up(b, far as u32));
            if lane >= far {
                a += x;
                b += y;
            }
        }
    }
    (a, b)
}

/// Lists the pairs of `m` rows. `router_pack_csr_fast_o1<THREADS, words>` (:2180).
///
/// # Safety
/// All threads of the block call it together, after the masks, ids and weights are complete.
#[device]
#[inline(always)]
unsafe fn list(it: Shared, to: Lists, m: usize, words: usize, thread: usize, threads: usize) {
    let (warp, lane) = (thread / 32, thread % 32);
    let pairs = m * PICKS;
    let mut counts = [0u32; 3];
    let (mut some, mut all, mut upto_some, mut upto_all) = (0, 0, 0, 0);
    if thread < EXPERTS / 3 {
        #[unroll]
        for k in 0..3usize {
            counts[k] = unsafe { rows_with(it.masks, words, thread * 3 + k, words * 32) };
            some += (counts[k] > 0) as u32;
            all += counts[k];
        }
        (upto_some, upto_all) = up_to(some, all, lane, 32);
        if lane == 31 {
            unsafe {
                *it.sums.add(warp) = upto_some;
                *it.sums.add(4 + warp) = upto_all;
            }
        }
    }
    thread::sync_threads();
    if warp == 0 {
        let (mut a, mut b) = if lane < 4 { unsafe { (*it.sums.add(lane), *it.sums.add(4 + lane)) } } else { (0, 0) };
        (a, b) = up_to(a, b, lane, 4);
        if lane < 4 {
            unsafe {
                *it.sums.add(lane) = a;
                *it.sums.add(4 + lane) = b;
            }
        }
        if lane == 3 {
            unsafe { *it.sums.add(8) = a };
            to.starts.put(0, 0);
            to.actives.put(0, a);
        }
    }
    thread::sync_threads();
    let actives = unsafe { *it.sums.add(8) } as usize;
    if thread < EXPERTS / 3 {
        let (a, b) = if warp > 0 { unsafe { (*it.sums.add(warp - 1), *it.sums.add(3 + warp)) } } else { (0, 0) };
        let mut at = (a + upto_some - some) as usize;
        let mut pair = b + upto_all - all;
        #[unroll]
        for k in 0..3usize {
            if counts[k] > 0 {
                let expert = thread * 3 + k;
                to.active.put(at, expert as u32);
                to.starts.put(at + 1, pair + counts[k]);
                unsafe { *it.first.add(expert) = pair };
                at += 1;
                pair += counts[k];
            }
        }
    }
    let mut at = actives + thread;
    while at < EXPERTS {
        to.active.put(at, 0);
        to.starts.put(at + 1, pairs as u32);
        at += threads;
    }
    thread::sync_threads();
    let mut at = thread;
    while at < pairs {
        let (row, slot) = (at / PICKS, at % PICKS);
        let expert = unsafe { *it.ids.add(at) } as usize;
        let place = unsafe { *it.first.add(expert) + rows_with(it.masks, words, expert, row) } as usize;
        to.rows.put(place, row as u32);
        to.weights.put(place, unsafe { *it.weights.add(at) });
        to.places.put(at, place as u32);
        if to.slots.len() > 0 {
            to.slots.put(place, slot as u8);
        }
        at += threads;
    }
}

/// `rt_router_topk6_csr_pdl_p15i_kernel<*, threads, most, true, *>` (:2834): one block picks six experts for each of up
/// to `most` rows, a warp for a row, puts them in the order of their ids with weights that add up to 1.5, and lists the
/// pairs. It loads the bias before it waits for the kernel before it.
macro_rules! pick_and_list {
    ([$($how:tt)*] $early:literal, $name:ident, $threads:tt, $most:tt, $words:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_router_topk6_csr_pdl_p15i_kernel` (:2834).
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                m <= $most, scores.len() == 384 * m, ids.len() == 6 * m, weights.len() == 6 * m, active.len() == 384,
                starts.len() == 385, rows.len() == 6 * m, listed.len() == 6 * m, places.len() == 6 * m,
            ))]
            pub fn $name(
                scores: &[f32], bias: &[f32], bias_bf16: &[u16], mut ids: DisjointSlice<u32>,
                mut weights: DisjointSlice<f32>, mut active: DisjointSlice<u32>, mut starts: DisjointSlice<u32>,
                mut rows: DisjointSlice<u32>, mut listed: DisjointSlice<f32>, mut places: DisjointSlice<u32>,
                mut slots: DisjointSlice<u8>, mut actives: DisjointSlice<u32>, mut work: DisjointSlice<u32>, m: u32,
                mut tap: DisjointSlice<u16>, bad: &[SystemAtomicU32],
            ) {
                const EARLY: bool = $early;
                static mut MASKS: SharedArray<BlockAtomicU32, { $words * EXPERTS }> = SharedArray::UNINIT;
                static mut FIRST: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
                static mut IDS: SharedArray<u16, { $most * PICKS }> = SharedArray::UNINIT;
                static mut WEIGHTS: SharedArray<f32, { $most * PICKS }> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<u32, 9> = SharedArray::UNINIT;
                let _ = launch;
                if thread::blockIdx_x() != 0 {
                    return;
                }
                let shared = Shared {
                    masks: &raw const MASKS as *const BlockAtomicU32, first: &raw mut FIRST as *mut u32,
                    ids: &raw mut IDS as *mut u16, weights: &raw mut WEIGHTS as *mut f32,
                    sums: &raw mut SUMS as *mut u32,
                };
                let m = m as usize;
                let thread = thread::threadIdx_x() as usize;
                let lane = thread % 32;
                let mut at = thread;
                while at < $words * EXPERTS {
                    unsafe { &*shared.masks.add(at) }.store(0, Relaxed);
                    at += $threads;
                }
                if thread == 0 && work.len() > 0 {
                    let work = Sink::of(&mut work);
                    work.put(0, 0);
                    work.put(1, 0);
                }
                let mut by = [0.0f32; 12];
                if thread / 32 < m {
                    #[unroll]
                    for t in 0..12usize {
                        by[t] = either(bias, bias_bf16, t * 32 + lane);
                    }
                }
                thread::sync_threads();
                wait_if_early(EARLY);
                let (ids, weights, tap) = (Sink::of(&mut ids), Sink::of(&mut weights), Sink::of(&mut tap));
                let mut row = thread / 32;
                while row < m {
                    let mut sums = [0.0f32; 12];
                    #[unroll]
                    for t in 0..12usize {
                        sums[t] = scores[row * EXPERTS + t * 32 + lane] + by[t];
                    }
                    let id = pick(sums, lane);
                    let found = lane < PICKS && id < EXPERTS as u32;
                    let score = if found { scores[row * EXPERTS + id as usize] } else { 0.0 };
                    let mut sum = 1e-20f64;
                    #[unroll]
                    for k in 0..PICKS {
                        sum += warp::shuffle_f32(score, k as u32) as f64;
                    }
                    if lane < PICKS {
                        let (id, none) = repaired(id, sum, lane, row, bad);
                        let mut place = row * PICKS;
                        #[unroll]
                        for k in 0..PICKS {
                            let other = warp::shuffle_sync(PICKING, id, k as u32);
                            place += (other < id || (other == id && k < lane)) as usize;
                        }
                        let weight = if none { 0.0 } else { (score as f64 / sum * 1.5) as f32 };
                        ids.put(place, id);
                        weights.put(place, weight);
                        unsafe {
                            *shared.ids.add(place) = id as u16;
                            *shared.weights.add(place) = weight;
                        }
                        let valid = id < EXPERTS as u32;
                        if tap.len() > 0 {
                            tap.put(place, if valid { id as u16 } else { u16::MAX });
                        }
                        if valid {
                            let mask = unsafe { &*shared.masks.add(row / 32 * EXPERTS + id as usize) };
                            mask.fetch_or(1 << row % 32, Relaxed);
                        }
                    }
                    row += $threads / 32;
                }
                thread::sync_threads();
                let lists = Lists {
                    active: Sink::of(&mut active), starts: Sink::of(&mut starts), rows: Sink::of(&mut rows),
                    weights: Sink::of(&mut listed), places: Sink::of(&mut places), slots: Sink::of(&mut slots),
                    actives: Sink::of(&mut actives),
                };
                unsafe { list(shared, lists, m, $words, thread, $threads) };
                start_next_kernel(EARLY);
            }
        }
    };
}
kernels!(pick_and_list: pick_and_list_16 / pick_and_list_16_early, 256, 16, 1);
kernels!(pick_and_list: pick_and_list_64 / pick_and_list_64_early, 512, 64, 2);
kernels!(pick_and_list: pick_and_list_128, 512, 128, 4);
kernels!(pick_and_list: pick_and_list_192, 512, 192, 6);

/// Scores one row and routes it.
macro_rules! route_row {
    ([$($how:tt)*] $early:literal, $name:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// `rt_router_rides_96cta_fused_kernel<1, true, *>` (:6130): the scores of one row, four experts in a
            /// block. The last block then picks six and lists the pairs. Each has an expert of its own, so that the
            /// row's pairs in the order of the ids are the lists already. `work[26]` counts the blocks.
            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                8 * x.len() == k, scores.len() == 384, work.len() == 27, 96 <= grid.x,
            ))]
            pub fn $name(
                x: &[u128], w: &[u128], bias: &[f32], bias_bf16: &[u16], mut scores: DisjointSlice<f32, Grid>,
                mut ids: DisjointSlice<u32, Grid>, mut weights: DisjointSlice<f32, Grid>,
                mut active: DisjointSlice<u32, Grid>, mut starts: DisjointSlice<u32, Grid>,
                mut rows: DisjointSlice<u32, Grid>, mut listed: DisjointSlice<f32, Grid>,
                mut places: DisjointSlice<u32, Grid>, mut slots: DisjointSlice<u8, Grid>,
                mut actives: DisjointSlice<u32, Grid>, work: &[DeviceAtomicU32], k: u32, bad: &[SystemAtomicU32],
            ) {
                const EARLY: bool = $early;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (lane, warp) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
                let expert = thread::blockIdx_x() as usize * 4 + warp;
                let eights = k as usize / 8;
                let there = expert < EXPERTS;
                let to = Sink::of(&mut scores);
                score_one_far_ahead(x, w, expert * eights, there, to, EXPERTS, expert, lane, 1, eights, EARLY);
                fence::threadfence();
                thread::sync_threads();
                if warp == 0 && lane == 0 {
                    let last = last_of(&work[26], thread::gridDim_x());
                    if last {
                        work[0].store(0, Relaxed);
                        work[1].store(0, Relaxed);
                    }
                    unsafe { LAST[0] = last as u32 };
                }
                thread::sync_threads();
                if unsafe { LAST[0] } == 0 {
                    return;
                }
                if warp == 0 {
                    let mut sums = [0.0f32; 12];
                    #[unroll]
                    for t in 0..12usize {
                        let at = t * 32 + lane;
                        sums[t] = unsafe { load_cg(place!(scores, at)) } + either(bias, bias_bf16, at);
                    }
                    let id = pick(sums, lane);
                    let found = lane < PICKS && id < EXPERTS as u32;
                    let score = if found { unsafe { load_cg(place!(scores, id as usize)) } } else { 0.0 };
                    let mut sum = 1e-20f64;
                    #[unroll]
                    for k in 0..PICKS {
                        sum += warp::shuffle_f32(score, k as u32) as f64;
                    }
                    if lane < PICKS {
                        let (id, none) = repaired(id, sum, lane, 0, bad);
                        let mut place = 0;
                        #[unroll]
                        for k in 0..PICKS {
                            place += (warp::shuffle_sync(PICKING, id, k as u32) < id) as usize;
                        }
                        let weight = if none { 0.0 } else { (score as f64 / sum * 1.5) as f32 };
                        put!(ids, place, id);
                        put!(weights, place, weight);
                        put!(active, place, id);
                        put!(starts, place, place as u32);
                        put!(rows, place, 0);
                        put!(listed, place, weight);
                        put!(places, place, place as u32);
                        if slots.len() > 0 {
                            put!(slots, place, place as u8);
                        }
                    }
                    if lane == 0 {
                        put!(starts, PICKS, PICKS as u32);
                        put!(actives, 0, PICKS as u32);
                    }
                }
                thread::sync_threads();
                start_next_kernel(EARLY);
            }
        }
    };
}
kernels!(route_row: route_row_in_96 / route_row_in_96_early);
