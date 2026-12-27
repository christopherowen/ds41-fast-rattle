//! Which experts a row goes to, and the lists of pairs for the experts. The paths and lines are those of ds41-fast's
//! src/runtime.
//!
//! A row and one of its six experts are a pair. Pairs are listed by expert: `rows` and `weights` have the pairs of the
//! experts one after another, `active` has the experts that have any, and `starts` where each of these begins. `places`
//! says where a row's pair went, and `slots` which of the row's six it is.
//!
//! The bias is of f32 in `bias` or of bf16 in `bias_bf16`. The other slice is empty.

use crate::each;
use crate::linear::{add_eight, total};
use crate::ring::{Control, TRANSPORT_FAILED};
use crate::tools::{EXPERTS, PICKS, evict_first, load_16, load_past_l1, words};
use cuda_device::atomic::{
    AtomicOrdering::{AcqRel, Acquire, Relaxed, Release},
    BlockAtomicU32, DeviceAtomicU32, SystemAtomicU32,
};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, HIDDEN, put};

/// The id for a pick that found no expert.
const NONE: u32 = 1 << 29;

/// An element of a table of f32 or bf16.
#[inline(always)]
pub fn either(wide: &[f32], narrow: &[u16], at: usize) -> f32 {
    if wide.len() > 0 { wide[at] } else { convert::bf16_to_f32(narrow[at]) }
}

/// A row's best six by `sums`, the highest first and the lower id of two equal ones, with their `scores`. Each lane has
/// 12 of the 384 experts, and all lanes get the result. Without a sum above -1e30 the id is `NONE`.
#[inline(always)]
pub fn best_six(scores: [f32; 12], sums: [f32; 12], lane: usize) -> ([u32; PICKS], [f32; PICKS]) {
    let mut ids = [0u32; PICKS];
    let mut kept = [0.0f32; PICKS];
    let mut used = 0u32;
    each!(K in [0 1 2 3 4 5] {
        let (mut most, mut score, mut id) = (-1e30f32, 0.0f32, NONE);
        each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
            let other = (T * 32 + lane) as u32;
            if used >> T & 1 == 0 && (sums[T] > most || (sums[T] == most && other < id)) {
                (most, score, id) = (sums[T], scores[T], other);
            }
        });
        each!(FAR in [16 8 4 2 1] {
            let its_most = warp::shuffle_xor_f32(most, FAR as u32);
            let its_score = warp::shuffle_xor_f32(score, FAR as u32);
            let its_id = warp::shuffle_xor(id, FAR as u32);
            if its_most > most || (its_most == most && its_id < id) {
                (most, score, id) = (its_most, its_score, its_id);
            }
        });
        if id < EXPERTS as u32 && id as usize % 32 == lane {
            used |= 1 << (id / 32);
        }
        ids[K] = id;
        kept[K] = score;
    });
    (ids, kept)
}

/// The same as `best_six` for a warp whose lanes have an expert each. A lane without one gives the sum -1e30 and the id
/// `NONE`.
#[inline(always)]
pub fn best_six_listed(mut score: f32, mut sum: f32, mut id: u32) -> ([u32; PICKS], [f32; PICKS]) {
    let mut ids = [0u32; PICKS];
    let mut kept = [0.0f32; PICKS];
    each!(K in [0 1 2 3 4 5] {
        let (mut most, mut its, mut best) = (sum, score, id);
        each!(FAR in [16 8 4 2 1] {
            let its_most = warp::shuffle_xor_f32(most, FAR as u32);
            let its_score = warp::shuffle_xor_f32(its, FAR as u32);
            let its_id = warp::shuffle_xor(best, FAR as u32);
            if its_most > most || (its_most == most && its_id < best) {
                (most, its, best) = (its_most, its_score, its_id);
            }
        });
        if id == best {
            (score, sum, id) = (0.0, -1e30, NONE);
        }
        ids[K] = best;
        kept[K] = its;
    });
    (ids, kept)
}

/// Gives a row without six experts the lowest ids that it doesn't have, in order (ds41_router_guard.cuh:53).
#[inline(always)]
fn repair(mut ids: [u32; PICKS]) -> [u32; PICKS] {
    let mut used = 0u32;
    let mut valid = 0usize;
    each!(K in [0 1 2 3 4 5] {
        if ids[K] < EXPERTS as u32 {
            valid += 1;
            if ids[K] < 32 {
                used |= 1 << ids[K];
            }
        }
    });
    while valid < PICKS {
        let id = (!used).trailing_zeros();
        used |= 1 << id;
        let mut at = valid;
        while at > 0 && ids[at - 1] > id {
            ids[at] = ids[at - 1];
            at -= 1;
        }
        ids[at] = id;
        valid += 1;
    }
    ids
}

/// Puts a row's picks in the order of their ids, with weights that add up to 1.5. A row with too few experts or with a
/// score that is no number gets weights of zero, and its number plus one goes to `bad`, if there is one.
#[inline(always)]
pub fn weigh_six(
    mut ids: [u32; PICKS], mut scores: [f32; PICKS], row: usize, bad: &[SystemAtomicU32],
) -> ([u32; PICKS], [f32; PICKS]) {
    let mut sum = 1e-20f64;
    each!(K in [0 1 2 3 4 5] {
        sum += scores[K] as f64;
    });
    each!(I in [0 1 2 3 4] {
        each!(J in [1 2 3 4 5] {
            if J > I && ids[J] < ids[I] {
                (ids[I], ids[J]) = (ids[J], ids[I]);
                (scores[I], scores[J]) = (scores[J], scores[I]);
            }
        });
    });
    let mut weights = [0.0f32; PICKS];
    if ids[PICKS - 1] < EXPERTS as u32 && sum < 1e300 {
        each!(K in [0 1 2 3 4 5] {
            weights[K] = (scores[K] as f64 / sum * 1.5) as f32;
        });
    } else {
        ids = repair(ids);
        if bad.len() > 0 {
            bad[0].store(row as u32 + 1, Relaxed);
        }
    }
    (ids, weights)
}

/// Adds up `N` numbers over the lanes below and this one. The strides must be powers of 2 up to half the lanes in use.
#[macro_export]
macro_rules! up_to {
    ($values:ident, $lane:ident, $strides:tt) => {
        each!(FAR in $strides {
            let mut below = $values;
            let mut at = 0usize;
            while at < below.len() {
                below[at] = warp::shuffle_up(below[at], FAR as u32);
                at += 1;
            }
            if $lane >= FAR {
                let mut at = 0usize;
                while at < below.len() {
                    $values[at] = $values[at].wrapping_add(below[at]);
                    at += 1;
                }
            }
        });
    };
}

/// The part of the kernels below that lists the pairs by expert, in a block with a thread for each expert.
/// `COUNT` has the pairs of each expert, `OF` the expert of each pair, and `$weight` is a pair's weight.
macro_rules! list_pairs {
    (
        $count:ident, $of:ident, $pairs:ident, $thread:ident, $tile:ident, |$at:ident| $weight:expr, $active:ident,
        $starts:ident, $rows:ident, $weights:ident, $places:ident, $slots:ident, $actives:ident, $tile_expert:ident,
        $tile_first:ident, $tiles:ident
    ) => {
        static mut SUMS: SharedArray<[u32; 3], 12> = SharedArray::UNINIT;
        static mut ALL: SharedArray<u32, 1> = SharedArray::UNINIT;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let tile = $tile as usize;

        // An expert's place in the lists is the sum over the experts before it: whether active, pairs, tiles.
        let count = unsafe { &$count[$thread] }.load(Relaxed);
        let some = count > 0;
        let own = [some as u32, count, if tile > 0 && some { (count + $tile - 1) / $tile } else { 0 }];
        let mut upto = own;
        up_to!(upto, lane, [1 2 4 8 16]);
        if lane == 31 {
            unsafe { SUMS[warp] = upto };
        }
        thread::sync_threads();
        if warp == 0 {
            let mut sums = if lane < 12 { unsafe { SUMS[lane] } } else { [0; 3] };
            up_to!(sums, lane, [1 2 4 8]);
            if lane < 12 {
                unsafe { SUMS[lane] = sums };
            }
            if lane == 11 {
                unsafe { ALL[0] = sums[0] };
                put!($starts, 0, 0);
                put!($actives, 0, sums[0]);
                if tile > 0 && $tiles.len() > 0 {
                    put!($tiles, 0, sums[2]);
                }
            }
        }
        thread::sync_threads();
        let before = if warp > 0 { unsafe { SUMS[warp - 1] } } else { [0; 3] };
        let index = (before[0] + upto[0] - own[0]) as usize;
        let first = (before[1] + upto[1] - own[1]) as usize;
        let first_tile = (before[2] + upto[2] - own[2]) as usize;
        if some {
            put!($active, index, $thread as u32);
            put!($starts, index + 1, first as u32 + count);
            if tile > 0 && $tile_expert.len() > 0 && $tile_first.len() > 0 {
                let mut at = 0usize;
                while at < own[2] as usize {
                    put!($tile_expert, first_tile + at, index as u32);
                    put!($tile_first, first_tile + at, (at * tile) as u32);
                    at += 1;
                }
            }
        }
        if $thread >= unsafe { ALL[0] } as usize {
            put!($active, $thread, 0);
            put!($starts, $thread + 1, $pairs as u32);
        }
        thread::sync_threads();
        if some {
            let mut to = first;
            let mut $at = 0usize;
            while $at < $pairs {
                if unsafe { $of[$at] } as usize == $thread {
                    put!($rows, to, ($at / PICKS) as u32);
                    put!($weights, to, $weight);
                    put!($places, $at, to as u32);
                    put!($slots, to, ($at % PICKS) as u8);
                    to += 1;
                }
                $at += 1;
            }
        }
    };
}

/// Lists the pairs by expert, in a block of 256 threads. `$count` has the pairs of each expert, `$of` the expert of
/// each pair, and `$weight` its weight.
#[macro_export]
macro_rules! list_few {
    (
        $count:ident, $of:ident, $weight:ident, $pairs:expr, $thread:ident, $active:ident, $starts:ident, $rows:ident,
        $listed:ident, $places:ident, $slots:ident, $actives:ident
    ) => {{
        static mut SUMS: SharedArray<[u32; 2], 4> = SharedArray::UNINIT;
        static mut ALL: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut FIRST: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let pairs = $pairs;

        // Each of 128 threads has three experts. Their places are the sums over the experts before.
        let mut counts = [0u32; 3];
        let mut own = [0u32; 2];
        let mut upto = [0u32; 2];
        if $thread < 128 {
            each!(K in [0 1 2] {
                counts[K] = unsafe { &$count[$thread * 3 + K] }.load(Relaxed);
                own[0] += (counts[K] > 0) as u32;
                own[1] += counts[K];
            });
            upto = own;
            up_to!(upto, lane, [1 2 4 8 16]);
            if lane == 31 {
                unsafe { SUMS[warp] = upto };
            }
        }
        thread::sync_threads();
        if warp == 0 {
            let mut sums = if lane < 4 { unsafe { SUMS[lane] } } else { [0; 2] };
            up_to!(sums, lane, [1 2]);
            if lane < 4 {
                unsafe { SUMS[lane] = sums };
            }
            if lane == 3 {
                unsafe { ALL[0] = sums[0] };
                put!($starts, 0, 0);
                put!($actives, 0, sums[0]);
            }
        }
        thread::sync_threads();
        if $thread < 128 {
            let before = if warp > 0 { unsafe { SUMS[warp - 1] } } else { [0; 2] };
            let mut index = (before[0] + upto[0] - own[0]) as usize;
            let mut first = before[1] + upto[1] - own[1];
            each!(K in [0 1 2] {
                if counts[K] > 0 {
                    let expert = $thread * 3 + K;
                    put!($active, index, expert as u32);
                    put!($starts, index + 1, first + counts[K]);
                    unsafe { FIRST[expert] = first };
                    index += 1;
                    first += counts[K];
                }
            });
        }
        let mut at = unsafe { ALL[0] } as usize + $thread;
        while at < EXPERTS {
            put!($active, at, 0);
            put!($starts, at + 1, pairs as u32);
            at += 256;
        }
        thread::sync_threads();
        let mut at = $thread;
        while at < pairs {
            let expert = unsafe { $of[at] };
            let mut to = unsafe { FIRST[expert as usize] } as usize;
            let mut before = 0usize;
            while before < at {
                to += (unsafe { $of[before] } == expert) as usize;
                before += 1;
            }
            put!($rows, to, (at / PICKS) as u32);
            put!($listed, to, $weight[at]);
            put!($places, at, to as u32);
            put!($slots, to, (at % PICKS) as u8);
            at += 256;
        }
    }};
}

/// Loads a row's scores of a lane's 12 experts, without and with the bias.
macro_rules! scores_of {
    ($bias:expr, $lane:ident, |$expert:ident| $score:expr) => {{
        let mut scores = [0.0f32; 12];
        let mut sums = [0.0f32; 12];
        let (wide, narrow): (&[f32], &[u16]) = $bias;
        each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
            let $expert = T * 32 + $lane;
            scores[T] = $score;
            sums[T] = scores[T] + either(wide, narrow, $expert);
        });
        (scores, sums)
    }};
}

#[cuda_module]
pub mod router {
    use super::*;

    /// `rt_router_scores_kernel` (12_moe_router_csr.cuh:6): the root of the softplus of each expert's sum of products,
    /// added as f64. It serves a gate that isn't of bf16 or has fewer than 8 experts. A block has 4 warps with an
    /// expert each. The gate is of f32 in `gate` or of bf16 in `gate_bf16`.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        scores.len() == m * experts, experts <= 4 * grid.x, m <= grid.y,
    ))]
    pub fn score_experts(
        x: &[u16], gate: &[f32], gate_bf16: &[u16], mut scores: DisjointSlice<f32, Grid>, m: u32, experts: u32,
        width: u32,
    ) {
        let _ = launch;
        let (m, experts, width) = (m as usize, experts as usize, width as usize);
        let row = thread::blockIdx_y() as usize;
        let expert = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
        if row >= m || expert >= experts {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let mut sum = 0.0f64;
        let mut at = lane;
        while at < width {
            let by = either(gate, gate_bf16, expert * width + at) as f64;
            sum += convert::bf16_to_f32(x[row * width + at]) as f64 * by;
            at += 32;
        }
        each!(FAR in [16 8 4 2 1] {
            sum += warp::shuffle_down_f64(sum, FAR as u32);
        });
        if lane == 0 {
            let value = if sum > 20.0 { sum } else { sum.exp().ln_1p() };
            put!(scores, row * experts + expert, value.sqrt() as f32);
        }
    }

    /// `rt_router_topk6_canonical_kernel` (12_moe_router_csr.cuh:59): a warp picks six experts for a row. With
    /// `packed`, it also puts them into the row's packet of `stride` words, after 5280 bytes. A row that `images` marks
    /// takes the bias for images; row `r` is at `image_first + r * image_step` there.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        scores.len() == 384 * m, ids.len() == 6 * m, weights.len() == 6 * m, m <= grid.x,
    ))]
    pub fn pick_experts(
        scores: &[f32], bias: &[f32], bias_bf16: &[u16], mut ids: DisjointSlice<u32>, mut weights: DisjointSlice<f32>,
        m: u32, mut packed: DisjointSlice<u32>, stride: u32, image_bias: &[f32], image_bias_bf16: &[u16],
        images: &[u8], image_first: u32, image_step: u32, bad: &[SystemAtomicU32],
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= m as usize {
            return;
        }
        let image = image_bias.len() + image_bias_bf16.len() > 0
            && images.len() > 0
            && images[image_first as usize + row * image_step as usize] != 0;
        let bias = if image { (image_bias, image_bias_bf16) } else { (bias, bias_bf16) };
        let (all, sums) = scores_of!(bias, lane, |expert| scores[row * EXPERTS + expert]);
        let (its_ids, its_scores) = best_six(all, sums, lane);
        if lane == 0 {
            let (its_ids, its_weights) = weigh_six(its_ids, its_scores, row, bad);
            each!(K in [0 1 2 3 4 5] {
                put!(ids, row * PICKS + K, its_ids[K]);
                put!(weights, row * PICKS + K, its_weights[K]);
            });
            if packed.len() > 0 {
                let to = row * stride as usize + (HIDDEN + HIDDEN / 32) / 4;
                each!(K in [0 1 2 3 4 5] {
                    put!(packed, to + K, its_ids[K]);
                    put!(packed, to + PICKS + K, its_weights[K].to_bits());
                });
            }
        }
    }

    /// `rt_router_topk6_pack_csr_fused_kernel` (12_moe_router_csr.cuh:167): one block with a thread for each expert
    /// picks the experts of up to 128 rows and lists the pairs. If `tile` isn't 0, it also lists the tiles of up to
    /// `tile` pairs, each with its place in `active` and its first pair.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        m <= 128, scores.len() == 384 * m, ids.len() == 6 * m, weights.len() == 6 * m, active.len() == 384,
        starts.len() == 385,
    ))]
    pub fn pick_and_list(
        scores: &[f32], bias: &[f32], bias_bf16: &[u16], m: u32, mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>, mut active: DisjointSlice<u32>, mut starts: DisjointSlice<u32>,
        mut rows: DisjointSlice<u32>, mut listed: DisjointSlice<f32>, mut places: DisjointSlice<u32>,
        mut slots: DisjointSlice<u8>, mut actives: DisjointSlice<u32>, tile: u32, mut tile_expert: DisjointSlice<u32>,
        mut tile_first: DisjointSlice<u32>, mut tiles: DisjointSlice<u32>, mut work: DisjointSlice<u32>,
        bad: &[SystemAtomicU32],
    ) {
        static mut COUNT: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
        static mut OF: SharedArray<u16, { 128 * PICKS }> = SharedArray::UNINIT;
        static mut WEIGHT: SharedArray<f32, { 128 * PICKS }> = SharedArray::UNINIT;
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let m = m as usize;
        let thread = thread::threadIdx_x() as usize;
        let lane = thread % 32;
        if thread == 0 && work.len() > 0 {
            put!(work, 0, 0);
            put!(work, 1, 0);
        }
        unsafe { &COUNT[thread] }.store(0, Relaxed);
        thread::sync_threads();
        let mut row = thread / 32;
        while row < m {
            let (all, sums) = scores_of!((bias, bias_bf16), lane, |expert| scores[row * EXPERTS + expert]);
            let (its_ids, its_scores) = best_six(all, sums, lane);
            if lane == 0 {
                let (its_ids, its_weights) = weigh_six(its_ids, its_scores, row, bad);
                each!(K in [0 1 2 3 4 5] {
                    let at = row * PICKS + K;
                    put!(ids, at, its_ids[K]);
                    put!(weights, at, its_weights[K]);
                    unsafe {
                        OF[at] = its_ids[K] as u16;
                        WEIGHT[at] = its_weights[K];
                        if its_ids[K] < EXPERTS as u32 {
                            COUNT[its_ids[K] as usize].fetch_add(1, Relaxed);
                        }
                    }
                });
            }
            row += 12;
        }
        thread::sync_threads();
        let pairs = m * PICKS;
        list_pairs!(
            COUNT,
            OF,
            pairs,
            thread,
            tile,
            |at| WEIGHT[at],
            active,
            starts,
            rows,
            listed,
            places,
            slots,
            actives,
            tile_expert,
            tile_first,
            tiles
        );
    }

    /// `rt_moe_pack_csr_kernel` (12_moe_router_csr.cuh:636): one block with a thread for each expert lists the pairs of
    /// up to 128 rows whose experts are picked already. The C++ has two more ways for more rows, but it launches
    /// `rt_moe_pack_csr_hist_kernel` and the two after it for these.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        m <= 128, ids.len() == 6 * m, weights.len() == 6 * m, active.len() == 384, starts.len() == 385,
    ))]
    pub fn list_pairs(
        ids: &[u32], weights: &[f32], m: u32, mut active: DisjointSlice<u32>, mut starts: DisjointSlice<u32>,
        mut rows: DisjointSlice<u32>, mut listed: DisjointSlice<f32>, mut places: DisjointSlice<u32>,
        mut slots: DisjointSlice<u8>, mut actives: DisjointSlice<u32>, tile: u32, mut tile_expert: DisjointSlice<u32>,
        mut tile_first: DisjointSlice<u32>, mut tiles: DisjointSlice<u32>, mut work: DisjointSlice<u32>,
    ) {
        static mut COUNT: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
        static mut OF: SharedArray<u16, { 128 * PICKS }> = SharedArray::UNINIT;
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        if thread == 0 && work.len() > 0 {
            put!(work, 0, 0);
            put!(work, 1, 0);
        }
        unsafe { &COUNT[thread] }.store(0, Relaxed);
        thread::sync_threads();
        let pairs = m as usize * PICKS;
        let mut at = thread;
        while at < pairs {
            unsafe {
                OF[at] = ids[at] as u16;
                if ids[at] < EXPERTS as u32 {
                    COUNT[ids[at] as usize].fetch_add(1, Relaxed);
                }
            }
            at += EXPERTS;
        }
        thread::sync_threads();
        list_pairs!(
            COUNT,
            OF,
            pairs,
            thread,
            tile,
            |at| weights[at],
            active,
            starts,
            rows,
            listed,
            places,
            slots,
            actives,
            tile_expert,
            tile_first,
            tiles
        );
    }

    /// `rt_moe_pack_csr_scatter_kernel` (12_moe_router_csr.cuh:1018): 48 blocks put their share of the pairs where
    /// `rt_moe_pack_csr_scan_kernel` said. Within a block, the pairs of an expert go in the order of their threads'
    /// additions, which isn't fixed; `places` has it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        first.len() == 18432, weights.len() == ids.len(), rows.len() == ids.len(), listed.len() == ids.len(),
        places.len() == ids.len(), slots.len() == ids.len(), 48 <= grid.x,
    ))]
    pub fn scatter_pairs(
        ids: &[u32], weights: &[f32], first: &[u32], mut rows: DisjointSlice<u32>, mut listed: DisjointSlice<f32>,
        mut places: DisjointSlice<u32>, mut slots: DisjointSlice<u8>,
    ) {
        static mut NEXT: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
        let _ = launch;
        let part = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        let mut expert = thread;
        while expert < EXPERTS {
            unsafe { &NEXT[expert] }.store(first[part * EXPERTS + expert], Relaxed);
            expert += 256;
        }
        thread::sync_threads();
        let pairs = ids.len();
        let share = (pairs + 47) / 48;
        let past = pairs.min(part * share + share);
        let mut at = part * share + thread;
        while at < past {
            let expert = ids[at] as usize;
            if expert < EXPERTS {
                let to = unsafe { &NEXT[expert] }.fetch_add(1, Relaxed) as usize;
                put!(rows, to, (at / PICKS) as u32);
                put!(listed, to, weights[at]);
                put!(places, at, to as u32);
                put!(slots, to, (at % PICKS) as u8);
            }
            at += 256;
        }
    }

    /// `rt_moe_split_sparse_dense_w1w3_kernel` (12_moe_router_csr.cuh:1055): one block with a thread for each expert
    /// lists the active experts with up to `few` pairs, and the tiles of `tile` pairs of the others.
    #[kernel(launch_context = launch)]
    #[launch_bounds(384)]
    #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), requires = (
        starts.len() == 385, actives.len() == 1, sparse.len() == 384, tile_first.len() == tile_expert.len(),
    ))]
    pub fn split_experts(
        starts: &[u32], actives: &[u32], few: u32, tile: u32, mut sparse: DisjointSlice<u32>,
        mut sparses: DisjointSlice<u32>, mut tile_expert: DisjointSlice<u32>, mut tile_first: DisjointSlice<u32>,
        mut tiles: DisjointSlice<u32>, mut work: DisjointSlice<u32>,
    ) {
        static mut SUMS: SharedArray<[u32; 2], 12> = SharedArray::UNINIT;
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        if thread == 0 && work.len() > 0 {
            put!(work, 0, 0);
        }
        let count = if thread < actives[0] as usize { starts[thread + 1] - starts[thread] } else { 0 };
        let own = [(count > 0 && count <= few) as u32, if count > few { (count + tile - 1) / tile } else { 0 }];
        let mut upto = own;
        up_to!(upto, lane, [1 2 4 8 16]);
        if lane == 31 {
            unsafe { SUMS[warp] = upto };
        }
        thread::sync_threads();
        if warp == 0 {
            let mut sums = if lane < 12 { unsafe { SUMS[lane] } } else { [0; 2] };
            up_to!(sums, lane, [1 2 4 8]);
            if lane < 12 {
                unsafe { SUMS[lane] = sums };
            }
        }
        thread::sync_threads();
        let before = if warp > 0 { unsafe { SUMS[warp - 1] } } else { [0; 2] };
        if own[0] > 0 {
            put!(sparse, (before[0] + upto[0] - 1) as usize, thread as u32);
        }
        let first = (before[1] + upto[1] - own[1]) as usize;
        let mut at = 0usize;
        while at < own[1] as usize {
            if first + at < tile_expert.len() {
                put!(tile_expert, first + at, thread as u32);
                put!(tile_first, first + at, at as u32 * tile);
            }
            at += 1;
        }
        if thread == EXPERTS - 1 {
            put!(sparses, 0, before[0] + upto[0]);
            put!(tiles, 0, (before[1] + upto[1]).min(tile_expert.len() as u32));
        }
    }
}

/// `rt_router_gemv_topk6_csr_fused_kernel` (12_moe_router_csr.cuh:363): the scores of up to `$most` rows, 8 experts to
/// a block. The last block to finish then picks the experts and lists the pairs. `work[26]` counts the blocks.
macro_rules! route {
    ($name:ident, $most:literal, $exact:literal, $rows:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 8, 1), requires = (
                x.len() == 640 * m, gate.len() == 245760, scores.len() == 384 * m, ids.len() == 6 * m,
                weights.len() == 6 * m, active.len() == 384, starts.len() == 385, 48 <= grid.x,
            ))]
            pub fn $name(
                x: &[u128], gate: &[u128], bias: &[f32], bias_bf16: &[u16], mut scores: DisjointSlice<f32, Grid>,
                mut ids: DisjointSlice<u32, Grid>, mut weights: DisjointSlice<f32, Grid>,
                mut active: DisjointSlice<u32, Grid>,
                mut starts: DisjointSlice<u32, Grid>, mut rows: DisjointSlice<u32, Grid>,
                mut listed: DisjointSlice<f32, Grid>,
                mut places: DisjointSlice<u32, Grid>, mut slots: DisjointSlice<u8, Grid>,
                mut actives: DisjointSlice<u32, Grid>,
                work: &[DeviceAtomicU32], m: u32, bad: &[SystemAtomicU32],
            ) {
                const ROW: usize = HIDDEN / 8;
                static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut COUNT: SharedArray<BlockAtomicU32, EXPERTS> = SharedArray::UNINIT;
                static mut OF: SharedArray<u16, { 8 * PICKS }> = SharedArray::UNINIT;
                static mut WEIGHT: SharedArray<f32, { 8 * PICKS }> = SharedArray::UNINIT;
                let _ = launch;
                let m = m as usize;
                let warp = thread::threadIdx_y() as usize;
                let lane = thread::threadIdx_x() as usize;
                let thread = warp * 32 + lane;
                let expert = thread::blockIdx_x() as usize * 8 + warp;
                if expert < EXPERTS {
                    let policy = evict_first();
                    let mut sums = [0.0f32; $most];
                    let mut of_gate = load_16(&gate[expert * ROW + lane], policy);
                    let mut at = lane;
                    while at < ROW {
                        let next = if at + 32 < ROW { load_16(&gate[expert * ROW + at + 32], policy) } else { [0; 4] };
                        each!(I in $rows {
                            if $exact || I < m {
                                sums[I] = add_eight(sums[I], words(x[I * ROW + at]), of_gate);
                            }
                        });
                        of_gate = next;
                        at += 32;
                    }
                    each!(I in $rows {
                        if $exact || I < m {
                            let sum = total(sums[I]);
                            if lane == 0 {
                                let value = if sum > 20.0 { sum } else { sum.exp().ln_1p() };
                                put!(scores, I * EXPERTS + expert, value.sqrt());
                            }
                        }
                    });
                }
                fence::threadfence();
                thread::sync_threads();
                if thread == 0 {
                    // In ds41-fast this was relaxed until v0.16.0, and then nothing promises that the last block sees all scores.
                    let last = work[26].fetch_add(1, AcqRel) + 1 == thread::gridDim_x();
                    if last {
                        work[26].store(0, Relaxed);
                        work[0].store(0, Relaxed);
                        work[1].store(0, Relaxed);
                    }
                    unsafe { LAST[0] = last as u32 };
                }
                thread::sync_threads();
                if unsafe { LAST[0] } == 0 {
                    return;
                }

                unsafe { &COUNT[thread] }.store(0, Relaxed);
                if thread < 128 {
                    unsafe { &COUNT[thread + 256] }.store(0, Relaxed);
                }
                thread::sync_threads();
                if warp < m {
                    let (all, sums) = scores_of!((bias, bias_bf16), lane, |expert| {
                        assert!(warp * EXPERTS + expert < scores.len());
                        load_past_l1(unsafe { scores.get_unchecked_mut(warp * EXPERTS + expert) })
                    });
                    let (its_ids, its_scores) = best_six(all, sums, lane);
                    if lane == 0 {
                        let (its_ids, its_weights) = weigh_six(its_ids, its_scores, warp, bad);
                        each!(K in [0 1 2 3 4 5] {
                            let at = warp * PICKS + K;
                            put!(ids, at, its_ids[K]);
                            put!(weights, at, its_weights[K]);
                            unsafe {
                                OF[at] = its_ids[K] as u16;
                                WEIGHT[at] = its_weights[K];
                                if its_ids[K] < EXPERTS as u32 {
                                    COUNT[its_ids[K] as usize].fetch_add(1, Relaxed);
                                }
                            }
                        });
                    }
                }
                thread::sync_threads();

                list_few!(COUNT, OF, WEIGHT, (m * PICKS), thread, active, starts, rows, listed, places, slots, actives);
            }
        }
    };
}
route!(route_one_row, 1, true, [0]);
route!(route_4_rows, 4, false, [0 1 2 3]);
route!(route_6_rows, 6, true, [0 1 2 3 4 5]);
route!(route_8_rows, 8, true, [0 1 2 3 4 5 6 7]);
route!(route_to_8_rows, 8, false, [0 1 2 3 4 5 6 7]);

// The ordered host drains after every decode pass, so up to 40 hits can be outstanding.
// Reserve both the primary and optional early-W13 windows before the 64-record ring.
// A power of two preserves the slot sequence across u32 wrap. The sole producer is
// the decode stream. All lanes read the cursor before the warp sync and publication.
#[inline(always)]
fn hit_eids_base(doorbell: &[SystemAtomicU32]) -> usize {
    const FIRST: usize = 1600;
    const SLOTS: usize = 64;
    const STRIDE: usize = EXPERTS + 2;
    if doorbell.len() >= FIRST + SLOTS * STRIDE {
        FIRST + (doorbell[7].load(Relaxed) as usize & (SLOTS - 1)) * STRIDE
    } else {
        8 + EXPERTS
    }
}

/// Why the CPU's answer doesn't count, `kTp2Fault*`. The CPU has 2 for a read that failed.
const TOOK_TOO_LONG: u32 = 1;
const BAD_REQUEST: u32 = 3;

/// Waits until the CPU has answered request `seq`, and returns the fault, or 0. At the end it looks for one that was
/// raised with the answer too. The CPU doesn't answer after a fault, so this looks for that on the way, which
/// `rt_tp2_wait_cold_kernel` must not. Here the CPU's copies have ended when it raises one.
#[inline(always)]
fn wait_for_answer(doorbell: &[SystemAtomicU32], seq: u32, spins: u32) -> u32 {
    let mut late = 0;
    let mut looks = 0;
    while doorbell[1].load(Acquire) != seq && doorbell[2].load(Acquire) == 0 {
        looks += 1;
        if looks >= spins {
            late = TOOK_TOO_LONG;
            break;
        }
    }
    fence::threadfence_system();
    let fault = doorbell[2].load(Acquire);
    if fault != 0 { fault } else { late }
}

/// After a fault nobody knows what is in the places of the experts that were to come. So this notes the fault for the
/// CPU, sets the number of experts to compute to 0, and stops the ring, so that no other rank adds up what it has.
/// `fail_closed` in `rt_tp2_wait_cold_kernel` (include/ds41_tp2_split_moe.cuh:1814).
#[inline(always)]
fn give_up(doorbell: &[SystemAtomicU32], count: &DeviceAtomicU32, control: &[Control], fault: u32) {
    doorbell[2].fetch_or(fault, AcqRel);
    count.store(0, Relaxed);
    if control.len() > 0 {
        control[0].fail(TRANSPORT_FAILED);
    }
    fence::threadfence_system();
}

/// 1-warp GPU-side resident hit/miss check + coherent doorbell wait (`DS41_TP2_GPU_DOORBELL`).
///
/// Doorbell layout (`&[SystemAtomicU32]`, at least 800 u32 words in host-mapped pinned memory, supporting
/// all `1..=384` active experts for `C = 1..=8` batched speculative decode up to `48` verify rows!):
/// - `0`: `req_seq` (GPU -> CPU monotonic request counter, Release)
/// - `1`: `done_seq` (CPU -> GPU completion counter, Acquire)
/// - `2`: `fault` (sticky non-zero fault code, Acquire/Release)
/// - `3`: `layer` (layer index 0..40)
/// - `4`: `n_active` (active expert count `1..=384`)
/// - `5`: `hit_count` (all-hit layer counter)
/// - `6`: `miss_count` (cold-miss layer counter)
/// - `7`: `hit_seq` (non-blocking lookahead hint sequence for all-hit layers, Release)
/// - `8..392`: `active_eids[0..384]` (miss request experts)
/// - `392..776`: `hint_eids[0..384]` (all-hit lookahead experts)
/// - `776`: `hint_layer`, `777`: `hint_n`
/// - `778`: total distinct active experts summed over all-hit layers, including graph replays
/// - `779`: host cursor when ordered hits are enabled
/// - `1600..` when present replaces the single hint with 64 records of 384 ids, layer and count
///
/// `count` says how many experts the kernels behind this compute. After a fault it becomes 0, see `give_up`.
#[cuda_module]
pub mod doorbell_wait_cold {
    use super::*;

    const MAX_DOORBELL_ACTIVE: usize = EXPERTS;
    const HINT_EIDS_BASE: usize = 8 + MAX_DOORBELL_ACTIVE;
    const HINT_LAYER_WORD: usize = HINT_EIDS_BASE + MAX_DOORBELL_ACTIVE;
    const HINT_N_WORD: usize = HINT_LAYER_WORD + 1;
    const HIT_EXPERTS_WORD: usize = HINT_N_WORD + 1;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        active.len() == 384, count.len() == 1, w1.len() == 384, doorbell.len() >= 800, spins >= 1,
    ))]
    pub fn doorbell_wait_cold(
        active: &[u32],
        count: &[DeviceAtomicU32],
        w1: &[&[u128]],
        doorbell: &[SystemAtomicU32],
        layer: u32,
        control: &[Control],
        spins: u32,
    ) {
        let _ = launch;
        let lane = thread::threadIdx_x() as usize;
        let n_raw = count[0].load(Relaxed) as usize;
        let n = if n_raw <= MAX_DOORBELL_ACTIVE { n_raw } else { MAX_DOORBELL_ACTIVE };
        let mut any_cold = n_raw == 0 || n_raw > MAX_DOORBELL_ACTIVE;
        let mut idx = lane;
        while idx < n {
            let eid = active[idx] as usize;
            if eid >= EXPERTS || w1[eid].is_empty() {
                any_cold = true;
            }
            idx += 32;
        }
        let cold_mask = warp::ballot(any_cold);

        if cold_mask == 0 {
            // 100% ALL-RESIDENT HIT: publish non-blocking lookahead hint and exit immediately
            // with ZERO host sync, ZERO `stream.finish()`, and 100% CUDA Graph compatibility!
            let base = hit_eids_base(doorbell);
            let mut k = lane;
            while k < n {
                doorbell[base + k].store(active[k], Relaxed);
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 {
                doorbell[base + EXPERTS].store(layer, Relaxed);
                doorbell[base + EXPERTS + 1].store(n as u32, Relaxed);
                doorbell[HIT_EXPERTS_WORD].fetch_add(n as u32, Relaxed);
                doorbell[5].fetch_add(1, Relaxed);
                fence::threadfence_system();
                doorbell[7].fetch_add(1, Release);
            }
            return;
        }

        // Cold miss: copy active_eids into doorbell, ring `req_seq`, and spin on `done_seq`.
        let mut k = lane;
        while k < n {
            doorbell[8 + k].store(active[k], Relaxed);
            k += 32;
        }
        warp::sync_mask(u32::MAX);
        if lane == 0 {
            let mut fault = doorbell[2].load(Acquire);
            if fault == 0 && (n_raw == 0 || n_raw > MAX_DOORBELL_ACTIVE) {
                fault = BAD_REQUEST;
            }
            if fault == 0 {
                doorbell[3].store(layer, Relaxed);
                doorbell[4].store(n as u32, Relaxed);
                doorbell[6].fetch_add(1, Relaxed);
                fence::threadfence_system();
                let next_seq = doorbell[0].load(Relaxed).wrapping_add(1);
                doorbell[0].store(next_seq, Release);
                fault = wait_for_answer(doorbell, next_seq, spins);
            }
            if fault != 0 {
                give_up(doorbell, &count[0], control, fault);
            }
        }
    }
}

/// Non-blocking 1-warp cold-beside doorbell ringer (`DS41_TP2_COLD_BESIDE=1`):
/// snapshots dense `hot_indices[0..hot_count]` & `cold_indices[0..cold_count]` + 384-bit
/// `cold_state[0..12]` bitmap + `cold_state[12] = cold_count`, `cold_state[13] = pending_seq`,
/// `cold_state[14] = hot_count`, zeroes `work[0..4]` for hot+cold W1/W3 & W2 passes, and
/// IMMEDIATELY rings `doorbell[0]` WITHOUT spinning so all hot GPU-resident experts compute
/// IN PARALLEL with CPU NVMe cold reads!
#[cuda_module]
pub mod doorbell_ring_cold {
    use super::*;

    const MAX_DOORBELL_ACTIVE: usize = EXPERTS;
    const HINT_EIDS_BASE: usize = 8 + MAX_DOORBELL_ACTIVE;
    const HINT_LAYER_WORD: usize = HINT_EIDS_BASE + MAX_DOORBELL_ACTIVE;
    const HINT_N_WORD: usize = HINT_LAYER_WORD + 1;
    const HIT_EXPERTS_WORD: usize = HINT_N_WORD + 1;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        active.len() == 384, actives.len() == 1, w1.len() == 384, doorbell.len() >= 800,
        cold_state.len() >= 16, work.len() >= 4, hot_indices.len() == 384, cold_indices.len() == 384,
    ))]
    pub fn doorbell_ring_cold_v2(
        active: &[u32],
        actives: &[u32],
        w1: &[&[u128]],
        doorbell: &[SystemAtomicU32],
        mut cold_state: DisjointSlice<u32>,
        mut work: DisjointSlice<u32>,
        mut ready: DisjointSlice<u32>,
        mut hot_indices: DisjointSlice<u32>,
        mut cold_indices: DisjointSlice<u32>,
        layer: u32,
    ) {
        let _ = launch;
        let lane = thread::threadIdx_x() as usize;
        if lane < 16 {
            put!(cold_state, lane, 0);
        }
        if lane < 4 {
            put!(work, lane, 0);
        }
        // Empty for the self-resetting kernel. Otherwise clear both 96-word ready
        // ranges even on an all-hit replay, before the doorbell's first early exit.
        let mut i = lane;
        while i < ready.len() {
            put!(ready, i, 0);
            i += 32;
        }
        warp::sync_mask(u32::MAX);

        let n_raw = actives[0] as usize;
        let n = if n_raw <= MAX_DOORBELL_ACTIVE { n_raw } else { MAX_DOORBELL_ACTIVE };
        let mut any_cold = n_raw == 0 || n_raw > MAX_DOORBELL_ACTIVE;
        let mut idx = lane;
        while idx < n {
            let eid = active[idx] as usize;
            if eid >= EXPERTS || w1[eid].is_empty() {
                any_cold = true;
            }
            idx += 32;
        }
        let cold_mask = warp::ballot(any_cold);

        if cold_mask == 0 {
            let base = hit_eids_base(doorbell);
            let mut k = lane;
            while k < n {
                doorbell[base + k].store(active[k], Relaxed);
                put!(hot_indices, k, k as u32);
                k += 32;
            }
            warp::sync_mask(u32::MAX);
            if lane == 0 {
                put!(cold_state, 14, n as u32);
                doorbell[base + EXPERTS].store(layer, Relaxed);
                doorbell[base + EXPERTS + 1].store(n as u32, Relaxed);
                doorbell[HIT_EXPERTS_WORD].fetch_add(n as u32, Relaxed);
                doorbell[5].fetch_add(1, Relaxed);
                fence::threadfence_system();
                doorbell[7].fetch_add(1, Release);
            }
            return;
        }

        // Copy active_eids into doorbell in parallel across all 32 lanes.
        let mut k = lane;
        while k < n {
            doorbell[8 + k].store(active[k], Relaxed);
            k += 32;
        }
        warp::sync_mask(u32::MAX);

        // Lane 0 builds dense `hot_indices` / `cold_indices` + 384-bit `cold_state[0..12]` bitmap,
        // stores `cold_count`, `hot_count` & `pending_seq`, and rings `doorbell[0]` NON-BLOCKING
        // so GPU immediately launches software-pipelined hot MoE kernels!
        if lane == 0 {
            if doorbell[2].load(Acquire) != 0 {
                return;
            }
            if n_raw == 0 || n_raw > MAX_DOORBELL_ACTIVE {
                doorbell[2].store(3, Release);
                return;
            }
            let mut bits = [0u32; 12];
            let mut cold_count = 0u32;
            let mut hot_count = 0u32;
            let mut i = 0usize;
            while i < n {
                let eid = active[i] as usize;
                if eid < EXPERTS && w1[eid].is_empty() {
                    bits[eid >> 5] |= 1u32 << (eid & 31);
                    put!(cold_indices, cold_count as usize, i as u32);
                    cold_count += 1;
                } else {
                    put!(hot_indices, hot_count as usize, i as u32);
                    hot_count += 1;
                }
                i += 1;
            }
            let mut w = 0usize;
            while w < 12 {
                put!(cold_state, w, bits[w]);
                w += 1;
            }
            put!(cold_state, 12, cold_count);
            put!(cold_state, 14, hot_count);
            doorbell[3].store(layer, Relaxed);
            doorbell[4].store(n as u32, Relaxed);
            doorbell[6].fetch_add(1, Relaxed);
            fence::threadfence_system();
            let next_seq = doorbell[0].load(Relaxed).wrapping_add(1);
            put!(cold_state, 13, next_seq);
            doorbell[0].store(next_seq, Release);
        }
    }
}

/// 1-warp wait completion partner for `doorbell_ring_cold`: exits immediately (`0.3 us`) on
/// all-hit layers (`cold_state[12] == 0`), or waits for `doorbell[1] == cold_state[13]` AFTER
/// all hot experts have already finished executing on GPU! After a fault `cold_state[12]` becomes 0, see `give_up`.
#[cuda_module]
pub mod doorbell_wait_done {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        doorbell.len() >= 800, cold_state.len() >= 16, spins >= 1,
    ))]
    pub fn doorbell_wait_done(
        doorbell: &[SystemAtomicU32], cold_state: &[DeviceAtomicU32], control: &[Control], spins: u32,
    ) {
        let _ = launch;
        if thread::threadIdx_x() != 0 {
            return;
        }
        let cold = &cold_state[12];
        // Without cold experts there is nothing to wait for, but a read for another layer may have failed.
        let fault = if cold.load(Relaxed) == 0 {
            doorbell[2].load(Acquire)
        } else {
            wait_for_answer(doorbell, cold_state[13].load(Relaxed), spins)
        };
        if fault != 0 {
            give_up(doorbell, cold, control, fault);
        }
    }
}
