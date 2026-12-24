//! The exact logits that the verification of drafted blocks can't do without. Every row takes the tokens that may have
//! most of its probability by the bounds of `blocks`, up to a budget, and the drafted ones. The paths are those of
//! ds41-fast's include/ds41_pb_cert_bv_cuda.cuh.

use crate::blocks::*;
use crate::bounds::*;
use crate::device::*;
use crate::int8::{NO_ROW, exact_pair};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32, DeviceAtomicI32, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::put;

/// Most rows of X.
const ROWS: usize = 64;
/// Bins of the histogram. The last one has what is too unlikely to count.
const BINS: usize = 64;

#[cuda_module]
pub mod cut_rows {
    use super::*;

    /// `pb_cert_select_active_hist_kernel` (ds41_pb_cert_bv_cuda.cuh:1064): how likely a row's tokens have to be. It
    /// counts them by how far the greatest that their logit can be is below the row's greatest, in steps of a quarter
    /// of the temperature. A row takes all bins that fit into the budget, which are those from `cut` up, and of the
    /// next one, from `tie` up, as many as are `left`. With `fixed` it takes only whole bins, so that the choice
    /// doesn't depend on timing.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == cut.len() * missed.len(), weights.len() == missed.len(), rest_norms.len() == cut.len(),
        norms.len() == cut.len(), most.len() == cut.len(), by.len() == cut.len(), tie.len() == cut.len(),
        left.len() == cut.len(), cut.len() <= grid.x,
    ))]
    pub fn cut_rows(
        logits: &[f32], missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32], most: &[i32], by: &[f64],
        mut cut: DisjointSlice<f32>, mut tie: DisjointSlice<f32>, mut left: DisjointSlice<i32>, budget: i32, fixed: u32,
    ) {
        static mut COUNTS: SharedArray<BlockAtomicU32, BINS> = SharedArray::UNINIT;
        let _ = launch;
        let (row, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        if row >= cut.len() {
            return;
        }
        if thread < BINS {
            unsafe { COUNTS[thread].store(0, Relaxed) };
        }
        thread::sync_threads();
        let most = of_ordered_i32(most[row]);
        let (rest_norm, norm) = (rest_norms[row], norms[row]);
        let by = if by[row].abs() < f64::INFINITY && by[row] > 0.0 { by[row] as f32 } else { 1.0 };
        let step = 0.25 / by;
        let per_step = if step > 1e-6 { 1.0 / step } else { 4.0 };
        let reach = times(step, 63.0);
        let tokens = missed.len();
        if finite(most) {
            let mut token = thread;
            while token < tokens {
                let room = Room::of(missed[token], weights[token], rest_norm, norm);
                let below = most - room.above(logits[row * tokens + token]);
                if !(below >= reach) {
                    let bin = if below <= 0.0 { 0 } else { (below * per_step) as i32 };
                    let bin = if bin < 0 { 0 } else { bin };
                    if bin < 63 {
                        unsafe { COUNTS[bin as usize].fetch_add(1, Relaxed) };
                    }
                }
                token += 256;
            }
        }
        thread::sync_threads();
        if thread != 0 {
            return;
        }
        let (mut at_cut, mut at_tie, mut rest) = (f32::INFINITY, f32::INFINITY, 0i32);
        if finite(most) && budget > 0 {
            let (mut taken, mut bin) = (0u32, 0usize);
            while bin < 63 {
                let count = unsafe { COUNTS[bin].load(Relaxed) };
                if taken.wrapping_add(count) > budget as u32 {
                    break;
                }
                taken = taken.wrapping_add(count);
                bin += 1;
            }
            if bin >= 63 {
                at_cut = most - reach;
            } else if fixed != 0 {
                at_cut = most - times(if taken >= 32 { bin } else { bin + 1 } as u32 as f32, step);
            } else {
                if bin != 0 {
                    at_cut = most - times(bin as u32 as f32, step);
                }
                at_tie = most - times((bin + 1) as u32 as f32, step);
                rest = budget - taken as i32;
            }
        }
        put!(cut, row, at_cut);
        put!(tie, row, at_tie);
        put!(left, row, rest);
    }
}

#[cuda_module]
pub mod list_likely {
    use super::*;

    /// `pb_cert_mark_union_active_kernel` (ds41_pb_cert_bv_cuda.cuh:1161): lists the tokens that a row takes, with a
    /// bit for each such row. A row also takes the token drafted for it, and the one that the suffix automaton `named`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == cut.len() * missed.len(), weights.len() == missed.len(), rest_norms.len() == cut.len(),
        norms.len() == cut.len(), tie.len() == cut.len(), left.len() == cut.len(), taken.len() == cut.len(),
        drafted.len() == cut.len(), ids.len() == missed.len(), masks.len() == missed.len(), count.len() == 1,
        cut.len() <= 64, missed.len() <= 256 * grid.x,
    ))]
    pub fn list_likely(
        logits: &[f32], missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32], cut: &[f32], tie: &[f32],
        left: &[i32], taken: &[DeviceAtomicI32], drafted: &[i32], named: &[i32], mut ids: DisjointSlice<i32>,
        mut masks: DisjointSlice<u64>, count: &[DeviceAtomicU32], first: i32,
    ) {
        static mut OF_ROW: SharedArray<[f32; 4], ROWS> = SharedArray::UNINIT;
        static mut LEFT: SharedArray<i32, ROWS> = SharedArray::UNINIT;
        static mut DRAFTED: SharedArray<i32, ROWS> = SharedArray::UNINIT;
        static mut NAMED: SharedArray<i32, ROWS> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let token = thread::blockIdx_x() as usize * 256 + thread;
        let (rows, tokens) = (cut.len(), missed.len());
        if thread < rows {
            unsafe {
                OF_ROW[thread] = [rest_norms[thread], norms[thread], cut[thread], tie[thread]];
                LEFT[thread] = left[thread];
                DRAFTED[thread] = drafted[thread].wrapping_sub(first);
                NAMED[thread] = if named.is_empty() { -1 } else { named[thread].wrapping_sub(first) };
            }
        }
        thread::sync_threads();

        let mut mask = 0u64;
        if token < tokens {
            let (missed, weights) = (missed[token], weights[token]);
            let mut row = 0usize;
            while row < rows {
                let takes = if unsafe { DRAFTED[row] == token as i32 || NAMED[row] == token as i32 } {
                    true
                } else {
                    let [rest_norm, norm, cut, tie] = unsafe { OF_ROW[row] };
                    let high = Room::of(missed, weights, rest_norm, norm).above(logits[row * tokens + token]);
                    let left = unsafe { LEFT[row] };
                    high >= cut
                        || high >= tie
                            && left > 0
                            && taken[row].load(Relaxed) < left
                            && taken[row].fetch_add(1, Relaxed) < left
                };
                if takes {
                    mask |= 1u64 << row;
                }
                row += 1;
            }
        }
        let some = warp::ballot(mask != 0);
        if some != 0 {
            let lane = thread as u32 % 32;
            let leader = some.trailing_zeros();
            let mut start = 0;
            if lane == leader {
                start = count[0].fetch_add(some.count_ones(), Relaxed);
            }
            start = warp::shuffle(start, leader);
            if mask != 0 {
                let at = (start + (some & ((1u32 << lane) - 1)).count_ones()) as usize;
                put!(ids, at, token as i32);
                put!(masks, at, mask);
            }
        }
    }
}

#[cuda_module]
pub mod refine_likely {
    use super::*;

    /// `pb_cert_rescore_active_bf16_kernel` (ds41_pb_cert_bv_cuda.cuh:1249): the exact logits of the listed tokens, in
    /// place of those by the codes, with a bit in `known` for each. A warp has a token, and multiplies up to 16 of its
    /// rows at a time.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 4)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 2560 * rows, weights.len() == 640 * tokens, ids.len() == tokens, masks.len() == tokens,
        count.len() == 1, logits.len() == rows * tokens, known.len() == rows * words, rows <= 64,
        words * 32 >= tokens,
    ))]
    pub fn refine_likely(
        x: &[u32], weights: &[u128], ids: &[i32], masks: &[u64], count: &[i32], mut logits: DisjointSlice<f32>,
        known: &[DeviceAtomicU32], rows: u32, tokens: u32, words: u32,
    ) {
        static mut BOARD: SharedArray<u128, 256, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, tokens, words) = (rows as usize, tokens as usize, words as usize);
        let (warp, lane) = (thread::threadIdx_x() as usize / 32, thread::threadIdx_x() as usize % 32);
        let g = lane / 4;
        let board = unsafe { Shared::new((&raw mut BOARD[0]).add(warp * 32), 32) };
        let mut at = (thread::blockIdx_x() as usize * 8 + warp) as i32;
        while at < count[0] {
            let (token, mut mask) = (ids[at as usize], masks[at as usize]);
            at += thread::gridDim_x() as i32 * 8;
            if token < 0 || token as usize >= tokens {
                continue;
            }
            let token = token as usize;
            if rows < 64 {
                mask &= (1u64 << rows) - 1;
            }
            while mask != 0 {
                let mut mine = [NO_ROW; 2];
                each!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                    if mask != 0 && I % 8 == g {
                        mine[I / 8] = mask.trailing_zeros() as usize;
                    }
                    mask &= mask.wrapping_sub(1);
                });
                let sums = exact_pair::<1>(x, mine, weights, token, board);
                if lane % 4 == 0 {
                    each!(H in [0 1] {
                        if mine[H] != NO_ROW {
                            put!(logits, mine[H] * tokens + token, sums[2 * H]);
                            known[mine[H] * words + token / 32].fetch_or(1 << (token % 32), Relaxed);
                        }
                    });
                }
            }
        }
    }
}

#[cuda_module]
pub mod refine_failed {
    use super::*;

    /// `pb_cert_fallback_bf16_rows_kernel` (ds41_pb_cert_bv_cuda.cuh:2446): the exact logits of all tokens for the rows
    /// whose verdict was in doubt, or for all rows if `failed` is empty. With `any` it does nothing if that is 0. A
    /// block has eight tokens. All of its warps load, and the first one multiplies.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 640 * rows, weights.len() == 640 * tokens, logits.len() == rows * tokens, rows <= 64,
        tokens <= 8 * grid.x,
    ))]
    pub fn refine_failed(
        x: &[u128], weights: &[u128], failed: &[u8], any: &[i32], mut logits: DisjointSlice<f32>,
        known: &[DeviceAtomicU32], rows: u32, tokens: u32,
    ) {
        static mut LIST: SharedArray<u32, ROWS> = SharedArray::UNINIT;
        static mut COUNT: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut OF_TOKENS: SharedArray<u128, 256, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u128, 512, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (rows, tokens) = (rows as usize, tokens as usize);
        let first = thread::blockIdx_x() as usize * 8;
        if !any.is_empty() && any[0] == 0 || first >= tokens {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        if thread == 0 {
            let (mut row, mut count) = (0usize, 0usize);
            while row < rows {
                if failed.is_empty() || failed[row] != 0 {
                    unsafe { LIST[count] = row as u32 };
                    count += 1;
                }
                row += 1;
            }
            unsafe { COUNT[0] = count as u32 };
        }
        thread::sync_threads();
        let count = unsafe { COUNT[0] } as usize;
        let of_tokens = unsafe { Shared::new(&raw mut OF_TOKENS[0], 256) };
        let of_x = unsafe { Shared::new(&raw mut OF_X[0], 512) };
        let policy = evict_first();
        let words = tokens.div_ceil(32);
        let (lane, g, t) = (thread % 32, thread % 32 / 4, thread % 4);

        let mut start = 0usize;
        while start < count {
            // 128 columns of the tokens and of up to 16 rows. Neighbours change with the row, so that no two lanes
            // read the same bank.
            let load = |step: usize, stage: usize| {
                let (row, column) = (thread / 16, thread % 16);
                let token = first + row;
                let it = if token < tokens {
                    load_16(&weights[token * 640 + step * 16 + column], policy)
                } else {
                    [0; 4]
                };
                of_tokens.set((stage * 8 + row) * 16 + (column ^ row), joined(it));
                each!(HALF in [0 1] {
                    let at = start + HALF * 8 + row;
                    let it = if at < count {
                        x[unsafe { LIST[at] } as usize * 640 + step * 16 + column]
                    } else {
                        0
                    };
                    of_x.set((stage * 16 + HALF * 8 + row) * 16 + (column ^ row), it);
                });
            };
            let mut sums = [0.0f32; 4];
            load(0, 0);
            thread::sync_threads();
            let mut step = 0usize;
            while step < WIDTH / 128 {
                let stage = step % 2;
                if step + 1 < WIDTH / 128 {
                    load(step + 1, stage ^ 1);
                }
                if thread < 32 {
                    let tokens = unsafe { Shared::new(of_tokens.start() as *mut u32, 1024) };
                    let x = unsafe { Shared::new(of_x.start() as *mut u32, 2048) };
                    each!(K in [0 1 2 3 4 5 6 7] {
                        let (low, high) = (((2 * K) ^ g) * 4 + t, ((2 * K + 1) ^ g) * 4 + t);
                        let row = (stage * 16 + g) * 64;
                        let a = [x.get(row + low), x.get(row + 512 + low), x.get(row + high), x.get(row + 512 + high)];
                        let row = (stage * 8 + g) * 64;
                        let b = [tokens.get(row + low), tokens.get(row + high)];
                        sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                    });
                }
                thread::sync_threads();
                step += 1;
            }
            if thread < 32 {
                each!(H in [0 1] {
                    if start + 8 * H + g < count {
                        let row = unsafe { LIST[start + 8 * H + g] } as usize;
                        each!(E in [0 1] {
                            let token = first + lane % 4 * 2 + E;
                            if token < tokens {
                                put!(logits, row * tokens + token, sums[2 * H + E]);
                                if !known.is_empty() {
                                    known[row * words + token / 32].fetch_or(1 << (token % 32), Relaxed);
                                }
                            }
                        });
                    }
                });
            }
            start += 16;
        }
    }
}
