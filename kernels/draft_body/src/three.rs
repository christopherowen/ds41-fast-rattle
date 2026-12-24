//! The drafter's router: the scores of its 128 experts, and the three that each row takes. The lines are those of
//! include/ds41_dspark_body_opt.cuh in ds41-fast.

use crate::parts::{copy_16, evict_first, evict_last};
use crate::routing::repair;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{Grid, HIDDEN, let_the_next_kernel_start, put, wait_for_the_kernel_before};

/// The experts of a layer, and how many a row takes.
const EXPERTS: usize = 128;
const TAKEN: usize = 3;
/// Pairs of bf16 values in a row.
const PAIRS: usize = HIDDEN / 2;

/// An expert's score from its product with the row.
#[inline(always)]
fn score(sum: f32) -> f32 {
    (if sum > 20.0 { sum } else { sum.exp().ln_1p() }).sqrt()
}

/// The order of a score, which isn't NaN, as an integer. Both zeros are the same, and an expert that isn't there comes
/// last.
#[inline(always)]
fn key(score: f32, expert: i32) -> i32 {
    let bits = score.to_bits();
    if expert < 0 {
        i32::MIN
    } else if bits << 1 == 0 {
        0
    } else {
        (if bits >> 31 != 0 { bits ^ 0x7FFF_FFFF } else { bits }) as i32
    }
}

/// Writes a lane's four scores of a tile of 16 rows and 8 experts.
macro_rules! put_scores {
    ($scores:ident, $sums:ident, $row:expr, $rows:expr, $first:expr, $experts:ident, $expert:expr) => {
        let (row, rows, first, expert): (usize, usize, usize, usize) = ($row, $rows, $first, $expert);
        if row < rows {
            put!($scores, (first + row) * $experts + expert, score($sums[0]));
            put!($scores, (first + row) * $experts + expert + 1, score($sums[1]));
        }
        if row + 8 < rows {
            put!($scores, (first + row + 8) * $experts + expert, score($sums[2]));
            put!($scores, (first + row + 8) * $experts + expert + 1, score($sums[3]));
        }
    };
}

/// `dspark_router_warp_kernel` (:1526): the scores of up to 16 rows. A warp has eight experts, and loads the bf16
/// pairs right as the tensor cores take them. Rows that aren't there count as the first one. With `$early`,
/// `dspark_router_warp_pdl_kernel<5120, true>` (:2141): it starts while the kernel before still runs, and lets the next
/// one start before it ends.
macro_rules! score_few {
    ($(#[$how:meta])? $name:ident, $early:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$how])?
            #[kernel(launch_context = launch)]
            #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
                states.len() == 2560 * rows, scores.len() == rows * experts, weights.len() == 2560 * experts,
                experts <= 8 * grid.x,
            ))]
            pub fn $name(
                states: &[u32], weights: &[u32], mut scores: DisjointSlice<f32>, rows: u32, experts: u32,
            ) {
                let _ = launch;
                if $early {
                    wait_for_the_kernel_before();
                }
                let (rows, experts) = (rows as usize, experts as usize);
                let lane = thread::threadIdx_x() as usize;
                let (group, t) = (lane / 4, lane % 4);
                let first = thread::blockIdx_x() as usize * 8;
                let of_row = |row: usize| &states[(if row < rows { row } else { 0 }) * PAIRS..][..PAIRS];
                let (low, high) = (of_row(group), of_row(group + 8));
                let weights = &weights[(first + group) * PAIRS..][..PAIRS];
                let mut sums = [0.0f32; 4];
                let mut step = 0usize;
                while step < PAIRS / 64 {
                    each!(PART in [0 1 2 3 4 5 6 7] {
                        let at = step * 64 + PART * 8 + t;
                        let states = [low[at], high[at], low[at + 4], high[at + 4]];
                        sums = unsafe { mma_m16n8k16_f32_bf16(sums, states, [weights[at], weights[at + 4]]) };
                    });
                    step += 1;
                }
                put_scores!(scores, sums, group, rows, 0, experts, first + t * 2);
                if $early {
                    let_the_next_kernel_start();
                }
            }
        }
    };
}
score_few!(score_few, false);
score_few!(#[programmatic_dependent_launch] score_few_early, true);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_router_bf16_tc_kernel<2>` (:1426): the scores of more than 16 rows. A block has 32 rows and eight
    /// experts. It fills one half of its shared memory while it multiplies the other. Two of its warps only copy.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        states.len() == 640 * rows, scores.len() == rows * experts, weights.len() == 640 * experts,
        experts <= 8 * grid.x, rows <= 32 * grid.y,
    ))]
    pub fn score_many(
        states: &[u128], weights: &[u128], mut scores: DisjointSlice<f32, Grid>, rows: u32, experts: u32,
    ) {
        static mut STATES: SharedArray<u32, { 2 * 32 * 36 }, 16> = SharedArray::UNINIT;
        static mut WEIGHTS: SharedArray<u32, { 2 * 8 * 36 }, 16> = SharedArray::UNINIT;
        const STEPS: usize = HIDDEN / 64;
        let _ = launch;
        let experts = experts as usize;
        let first_row = thread::blockIdx_y() as usize * 32;
        let first = thread::blockIdx_x() as usize * 8;
        let rows = (rows as usize).saturating_sub(first_row).min(32);
        let thread = thread::threadIdx_x() as usize;
        let (warp, group, t) = (thread / 32, thread % 32 / 4, thread % 4);
        let (once, again) = (evict_first(), evict_last());
        // Rows that aren't there are zeros.
        let mut at = rows * 8 + thread;
        while at < 32 * 8 {
            each!(HALF in [0 1] {
                each!(WORD in [0 1 2 3] {
                    unsafe { STATES[HALF * 1152 + at / 8 * 36 + at % 8 * 4 + WORD] = 0 };
                });
            });
            at += 128;
        }
        macro_rules! ask {
            ($step:expr) => {{
                let step: usize = $step;
                if thread < 64 {
                    let (row, part) = (thread / 8, thread % 8);
                    let from = &weights[(first + row) * (HIDDEN / 8) + step * 8 + part];
                    unsafe { copy_16(&raw mut WEIGHTS[step % 2 * 288 + row * 36 + part * 4], from, once) };
                }
                let mut at = thread;
                while at < rows * 8 {
                    let (row, part) = (at / 8, at % 8);
                    let from = &states[(first_row + row) * (HIDDEN / 8) + step * 8 + part];
                    unsafe { copy_16(&raw mut STATES[step % 2 * 1152 + row * 36 + part * 4], from, again) };
                    at += 128;
                }
                unsafe { cp_async_commit_group() };
            }};
        }
        ask!(0);
        let mut sums = [0.0f32; 4];
        let mut step = 0usize;
        while step < STEPS {
            if step + 1 < STEPS {
                ask!(step + 1);
                unsafe { cp_async_wait_group(1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            if warp < 2 {
                let a = step % 2 * 1152 + (warp * 16 + group) * 36 + t;
                let b = step % 2 * 288 + group * 36 + t;
                each!(PART in [0 1 2 3] {
                    let (a, b) = (a + PART * 8, b + PART * 8);
                    sums = unsafe {
                        let states = [STATES[a], STATES[a + 288], STATES[a + 4], STATES[a + 292]];
                        mma_m16n8k16_f32_bf16(sums, states, [WEIGHTS[b], WEIGHTS[b + 4]])
                    };
                });
            }
            if step + 1 < STEPS {
                thread::sync_threads();
            }
            step += 1;
        }
        if warp < 2 {
            put_scores!(scores, sums, warp * 16 + group, rows, first_row, experts, first + t * 2);
        }
    }
}

/// `dspark_router_topk3_csr_kernel` (:1555): the three experts of each row with the best scores plus bias, in the
/// order of their IDs, and their weights. Then the lists of the experts' rows, as `list_rows` makes them, and which
/// of a row's three each entry is. It also sets the two counters of the next kernels to zero.
///
/// For few rows it is `dspark_router_topk3_csr_pdl_kernel<$early, _>` (:2178). With `$early` it starts while the kernel
/// before still runs, and lets the next one start once that has ended.
macro_rules! route {
    (
        $(#[$how:meta])? $name:ident, $early:literal, up to $most:literal rows, words $words:tt,
        all but the last $below:tt
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$how])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 1)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                scores.len() == rows * experts, weights.len() == 3 * rows, listed.len() == 3 * rows, rows <= $most,
                pair_weights.len() == 3 * rows, pair_of.len() == 3 * rows, turns.len() == 3 * rows,
                chosen.len() == 3 * rows,
                actives.len() == experts, starts.len() == experts + 1, counters.len() == 2, active_count.len() == 1,
                experts <= 128,
            ))]
            pub fn $name(
                scores: &[f32], wide: &[f32], narrow: &[u16], mut chosen: DisjointSlice<i32>,
                mut weights: DisjointSlice<f32>,
                mut actives: DisjointSlice<i32>, mut starts: DisjointSlice<i32>, mut listed: DisjointSlice<i32>,
                mut pair_weights: DisjointSlice<f32>, mut pair_of: DisjointSlice<i32>, mut turns: DisjointSlice<u8>,
                mut active_count: DisjointSlice<i32>, mut counters: DisjointSlice<u32>, rows: u32, experts: u32,
            ) {
                static mut BIAS: SharedArray<f32, 128> = SharedArray::UNINIT;
                static mut CHOSEN: SharedArray<i32, { 3 * $most }> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, { 3 * $most }> = SharedArray::UNINIT;
                static mut MEMBERS: SharedArray<BlockAtomicU32, { ($most + 31) / 32 * 128 }> = SharedArray::UNINIT;
                static mut STARTS: SharedArray<u32, 128> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, experts) = (rows as usize, (experts as usize).min(EXPERTS));
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                if thread < experts {
                    unsafe { BIAS[thread] = dense!(wide, narrow, thread) };
                    each!(WORD in $words {
                        unsafe { MEMBERS[WORD * EXPERTS + thread].store(0, Relaxed) };
                    });
                }
                if $early {
                    wait_for_the_kernel_before();
                    let_the_next_kernel_start();
                }
                if thread < 2 {
                    put!(counters, thread, 0);
                }
                thread::sync_threads();
                let mut row = warp;
                while row < rows {
                    let (mut plain, mut biased) = ([0.0f32; 4], [-1e30f32; 4]);
                    each!(TILE in [0 1 2 3] {
                        let expert = TILE * 32 + lane;
                        if expert < experts {
                            plain[TILE] = scores[row * experts + expert];
                            biased[TILE] = plain[TILE] + unsafe { BIAS[expert] };
                        }
                    });
                    let (mut ids, mut of) = ([-1i32; TAKEN], [0.0f32; TAKEN]);
                    each!(TURN in [0 1 2] {
                        let (mut best, mut score, mut id) = (-1e30f32, 0.0f32, 1i32 << 29);
                        each!(TILE in [0 1 2 3] {
                            let expert = (TILE * 32 + lane) as i32;
                            let it = biased[TILE];
                            let is_taken = ids[0] == expert || ids[1] == expert || ids[2] == expert;
                            if (expert as usize) < experts && !is_taken && (it > best || (it == best && expert < id)) {
                                (best, score, id) = (it, plain[TILE], expert);
                            }
                        });
                        // A NaN never gets here. The first of the experts with the best score wins.
                        let mine = key(best, id);
                        let most = warp::redux_sync_max_i32(u32::MAX, mine);
                        let id = warp::redux_sync_min_i32(u32::MAX, if mine == most { id } else { i32::MAX });
                        of[TURN] = warp::shuffle_f32(score, id as u32 & 31);
                        ids[TURN] = id;
                    });
                    if lane == 0 {
                        let mut sum = 1e-20f64;
                        each!(I in [0 1 2] {
                            sum += of[I] as f64;
                        });
                        macro_rules! order {
                            ($a:literal, $b:literal) => {
                                if ids[$b] < ids[$a] {
                                    (ids[$a], ids[$b]) = (ids[$b], ids[$a]);
                                    (of[$a], of[$b]) = (of[$b], of[$a]);
                                }
                            };
                        }
                        order!(0, 1);
                        order!(0, 2);
                        order!(1, 2);
                        let is_whole = ids[2] < experts as i32 && sum < 1e300;
                        if !is_whole {
                            let mut repaired = ids;
                            repair(&mut repaired, sum, experts as i32);
                            ids = repaired;
                        }
                        each!(I in [0 1 2] {
                            let weight = if is_whole { (of[I] as f64 / sum * 1.5) as f32 } else { 0.0 };
                            unsafe {
                                CHOSEN[row * TAKEN + I] = ids[I];
                                SHARES[row * TAKEN + I] = weight;
                            }
                            put!(chosen, row * TAKEN + I, ids[I]);
                            put!(weights, row * TAKEN + I, weight);
                        });
                    }
                    row += 8;
                }
                thread::sync_threads();
                // A row takes an expert once at most, so a bit for each row gives an expert's count, and a row's place
                // in it.
                let pairs = rows * TAKEN;
                let mut at = thread;
                while at < pairs {
                    let (expert, row) = (unsafe { CHOSEN[at] } as usize, at / TAKEN);
                    if expert < experts {
                        unsafe { MEMBERS[row / 32 * EXPERTS + expert].fetch_or(1 << (row % 32), Relaxed) };
                    }
                    at += 256;
                }
                thread::sync_threads();
                // The first warp adds up the counts, and in the upper half of the word how many experts have rows.
                if warp == 0 {
                    let mut carry = 0u32;
                    if lane == 0 {
                        put!(starts, 0, 0);
                    }
                    let mut first = 0usize;
                    while first < experts {
                        let expert = first + lane;
                        let mut count = 0u32;
                        if expert < experts {
                            each!(WORD in $words {
                                count += unsafe { MEMBERS[WORD * EXPERTS + expert].load(Relaxed) }.count_ones();
                            });
                        }
                        let mut sum = count + (((count != 0) as u32) << 16);
                        each!(FAR in [1 2 4 8 16] {
                            let before = warp::shuffle_up(sum, FAR as u32);
                            if lane >= FAR {
                                sum += before;
                            }
                        });
                        sum += carry;
                        if count != 0 {
                            let (end, active) = (sum & 0xFFFF, (sum >> 16) as usize);
                            unsafe { STARTS[expert] = end - count };
                            put!(actives, active - 1, expert as i32);
                            put!(starts, active, end as i32);
                        }
                        carry = warp::shuffle_sync(u32::MAX, sum, 31);
                        first += 32;
                    }
                    let active = (carry >> 16) as usize;
                    if lane == 0 {
                        put!(active_count, 0, active as i32);
                    }
                    let mut at = active + lane;
                    while at < experts {
                        put!(actives, at, 0);
                        put!(starts, at + 1, (carry & 0xFFFF) as i32);
                        at += 32;
                    }
                }
                thread::sync_threads();
                let mut at = thread;
                while at < pairs {
                    let (expert, row) = (unsafe { CHOSEN[at] } as usize, at / TAKEN);
                    if expert < experts {
                        let mut to = unsafe { STARTS[expert] };
                        each!(WORD in $below {
                            if WORD < row / 32 {
                                to += unsafe { MEMBERS[WORD * EXPERTS + expert].load(Relaxed) }.count_ones();
                            }
                        });
                        let members = unsafe { MEMBERS[row / 32 * EXPERTS + expert].load(Relaxed) };
                        to += (members & ((1 << (row % 32)) - 1)).count_ones();
                        put!(listed, to as usize, row as i32);
                        put!(pair_weights, to as usize, SHARES[at]);
                        put!(pair_of, at, to as i32);
                        put!(turns, to as usize, (at % TAKEN) as u8);
                    }
                    at += 256;
                }
            }
        }
    };
}
route!(route_three, false, up to 256 rows, words [0 1 2 3 4 5 6 7], all but the last [0 1 2 3 4 5 6]);
route!(route_three_of_few, false, up to 16 rows, words [0], all but the last []);
route!(#[programmatic_dependent_launch] route_three_of_few_early, true, up to 16 rows, words [0], all but the last []);
