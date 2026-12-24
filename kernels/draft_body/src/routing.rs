//! The drafter's router and the lists of its experts' rows, for any number of experts up to 384. The lines are those
//! of src/runtime/18_dspark_kernels.cuh in ds41-fast.

use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicI32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, put};

/// The most experts that a layer has.
const EXPERTS: usize = 384;
/// The most experts that a row takes.
const MOST: usize = 8;
/// What the routed experts' weights add up to.
const ROUTED: f64 = 1.5;

/// Puts valid IDs in place of the missing ones in a row's sorted choice, if some are missing or the scores aren't
/// finite: `router_guard::repair_sorted` (include/ds41_router_guard.cuh:53). True if there was something to repair.
#[inline(always)]
pub fn repair(chosen: &mut [i32], sum: f64, experts: i32) -> bool {
    let count = chosen.len();
    if chosen[count - 1] < experts && sum < 1e300 {
        return false;
    }
    let (mut used, mut valid) = (0u32, 0usize);
    let mut at = 0usize;
    while at < count {
        if chosen[at] < experts {
            valid += 1;
            if chosen[at] < 32 {
                used |= 1 << (chosen[at] as u32 & 31);
            }
        }
        at += 1;
    }
    while valid < count {
        let free = used.trailing_ones() as i32;
        used |= 1 << free;
        let mut to = valid;
        while to > 0 && chosen[to - 1] > free {
            chosen[to] = chosen[to - 1];
            to -= 1;
        }
        chosen[to] = free;
        valid += 1;
    }
    true
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_router_topk_generic_canonical_kernel` (:784): the experts of a row with the best scores plus bias, in the
    /// order of their IDs, and their weights. A row without enough finite scores gets some experts with weight zero.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        weights.len() == chosen.len(), chosen.len() == rows * count, scores.len() == rows * experts, count <= 8,
        experts <= 384, rows <= grid.x,
    ))]
    pub fn route(
        scores: &[f32], wide: &[f32], narrow: &[u16], mut chosen: DisjointSlice<i32>, mut weights: DisjointSlice<f32>,
        rows: u32, experts: u32, count: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        let (experts, count) = ((experts as usize).min(EXPERTS), (count as usize).min(MOST));
        if row >= rows as usize || count == 0 {
            return;
        }
        let tiles = experts.div_ceil(32);
        let (mut plain, mut biased) = ([0.0f32; EXPERTS / 32], [-1e30f32; EXPERTS / 32]);
        let mut tile = 0usize;
        while tile < tiles {
            let expert = tile * 32 + lane;
            if expert < experts {
                plain[tile] = scores[row * experts + expert];
                biased[tile] = plain[tile] + dense!(wide, narrow, expert);
            }
            tile += 1;
        }
        let mut used = 0u32;
        let (mut ids, mut picked) = ([0i32; MOST], [0.0f32; MOST]);
        let mut turn = 0usize;
        while turn < count {
            let (mut most, mut score, mut best) = (-1e30f32, 0.0f32, 1u32 << 29);
            let mut tile = 0usize;
            while tile < tiles {
                let expert = (tile * 32 + lane) as u32;
                if (expert as usize) < experts && used >> tile & 1 == 0 {
                    let value = biased[tile];
                    if value > most || (value == most && expert < best) {
                        (most, score, best) = (value, plain[tile], expert);
                    }
                }
                tile += 1;
            }
            let mut off = 16u32;
            while off > 0 {
                let (value, other) = (warp::shuffle_xor_f32(most, off), warp::shuffle_xor_f32(score, off));
                let expert = warp::shuffle_xor(best, off);
                if value > most || (value == most && expert < best) {
                    (most, score, best) = (value, other, expert);
                }
                off >>= 1;
            }
            if (best as usize) < experts && best as usize % 32 == lane {
                used |= 1 << (best / 32);
            }
            ids[turn] = best as i32;
            picked[turn] = score;
            turn += 1;
        }
        if lane != 0 {
            return;
        }
        let mut sum = 1e-20f64;
        let mut at = 0usize;
        while at < count {
            sum += picked[at] as f64;
            at += 1;
        }
        let mut first = 0usize;
        while first < count {
            let mut second = first + 1;
            while second < count {
                if ids[second] < ids[first] {
                    (ids[first], ids[second]) = (ids[second], ids[first]);
                    (picked[first], picked[second]) = (picked[second], picked[first]);
                }
                second += 1;
            }
            first += 1;
        }
        let repaired = repair(&mut ids[..count], sum, experts as i32);
        let mut at = 0usize;
        while at < count {
            let weight = if repaired { 0.0 } else { (picked[at] as f64 / sum * ROUTED) as f32 };
            put!(chosen, row * count + at, ids[at]);
            put!(weights, row * count + at, weight);
            at += 1;
        }
    }

    /// `rt_moe_pack_csr_generic_kernel` (:869): the rows of each expert. Pairs of a row and an expert are sorted by
    /// expert and then by row, and `pair_of` is where a pair went. `actives` lists the experts that have rows, and
    /// `starts` where theirs begin.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        starts.len() == actives.len() + 1, weights.len() == chosen.len(), rows.len() == chosen.len(),
        pair_weights.len() == chosen.len(), pair_of.len() == chosen.len(), active_count.len() == 1, count > 0,
    ))]
    pub fn list_rows(
        chosen: &[i32], weights: &[f32], mut actives: DisjointSlice<i32>, mut starts: DisjointSlice<i32>,
        mut rows: DisjointSlice<i32>, mut pair_weights: DisjointSlice<f32>, mut pair_of: DisjointSlice<i32>,
        mut active_count: DisjointSlice<i32>, count: u32,
    ) {
        static mut COUNTS: SharedArray<BlockAtomicI32, EXPERTS> = SharedArray::UNINIT;
        static mut FIRST: SharedArray<i32, EXPERTS> = SharedArray::UNINIT;
        let _ = launch;
        if thread::blockIdx_x() != 0 || count == 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let experts = actives.len().min(EXPERTS);
        let mut expert = thread;
        while expert < experts {
            unsafe {
                COUNTS[expert].store(0, Relaxed);
                FIRST[expert] = 0;
            }
            expert += 256;
        }
        thread::sync_threads();
        let mut pair = thread;
        while pair < chosen.len() {
            let expert = chosen[pair];
            if expert >= 0 && (expert as usize) < experts {
                unsafe { COUNTS[expert as usize].fetch_add(1, Relaxed) };
            }
            pair += 256;
        }
        thread::sync_threads();
        if thread == 0 {
            let (mut active, mut start) = (0usize, 0i32);
            put!(starts, 0, 0);
            let mut expert = 0usize;
            while expert < experts {
                let more = unsafe { COUNTS[expert].load(Relaxed) };
                if more > 0 {
                    put!(actives, active, expert as i32);
                    unsafe { FIRST[expert] = start };
                    start += more;
                    active += 1;
                    put!(starts, active, start);
                }
                expert += 1;
            }
            put!(active_count, 0, active as i32);
            while active < experts {
                put!(actives, active, 0);
                active += 1;
                put!(starts, active, start);
            }
        }
        thread::sync_threads();
        let mut expert = thread;
        while expert < experts {
            if unsafe { COUNTS[expert].load(Relaxed) } != 0 {
                let mut to = unsafe { FIRST[expert] } as usize;
                let mut pair = 0usize;
                while pair < chosen.len() {
                    if chosen[pair] == expert as i32 {
                        put!(rows, to, (pair as u32 / count) as i32);
                        put!(pair_weights, to, weights[pair]);
                        put!(pair_of, pair, to as i32);
                        to += 1;
                    }
                    pair += 1;
                }
            }
            expert += 256;
        }
    }

    /// `rt_moe_canonical_combine_generic_kernel` (:935): adds the results of a row's experts to the shared expert's, in
    /// the order of the experts' IDs. An empty `shared` counts as zero, and so does a negative pair.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        out.len() == 5120 * rows, pair_of.len() == rows * count, 20 <= grid.x, rows <= grid.y,
    ))]
    pub fn combine(
        results: &[f32], pair_of: &[i32], shared: &[f32], mut out: DisjointSlice<f32, Grid>, rows: u32, count: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        if row >= rows as usize || at >= 5120 {
            return;
        }
        let mut sum = if shared.is_empty() { 0.0 } else { shared[row * 5120 + at] };
        let mut turn = 0usize;
        while turn < count as usize {
            let pair = pair_of[row * count as usize + turn];
            if pair >= 0 {
                sum = float::add_rn_f32(sum, results[pair as usize * 5120 + at]);
            }
            turn += 1;
        }
        put!(out, row * 5120 + at, sum);
    }
}
