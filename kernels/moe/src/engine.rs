//! What ds41-fast's engine runs in one step of its health check: the norm in front of the experts, the experts' layers
//! from one slab of weights, and the sum over the experts of a token. Unless another file is named, the lines below are
//! of kernels/ds41_mxfp4_blackwell_mma.cu. An expert has two layers `w1` and `w3`, whose product under the gate goes to
//! a layer `w2`. The weights are e2m1 with a scale for 32 of them, those of all experts one after another. `starts`
//! says where the rows of each expert begin, and `active` which expert it is.

use crate::each;
use crate::experts::Place;
use crate::tools::*;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, HIDDEN, put};

/// The columns between an expert's layers on a rank.
const INNER: usize = 576;
/// Blocks of 32 inner elements of the first layers and of the last. A row of the weights has as many times 16 bytes.
const BLOCKS: usize = HIDDEN / 32;
const LAST: usize = INNER / 32;
/// Rows that a block takes at a time.
const TILE: usize = 16;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// Four of a row's scales, from number `k` on, a multiple of 4. `dev_read_4scales_hybrid_u32` (:103).
#[inline(always)]
fn four_of(bytes: &[u8], offsets: &[u32], row: usize, k: usize) -> u32 {
    let at = offsets[row] as usize;
    let mut four = 0;
    if bytes[at] == 1 {
        let least = bytes[at + 1] as u32;
        let more = bytes[at + 2 + k / 8] as u32 >> (k % 8);
        each!(Q in [0 1 2 3] { four |= (least + (more >> Q & 1)) << (Q * 8); });
    } else {
        each!(Q in [0 1 2 3] { four |= one_scale(bytes, offsets, row, k + Q, 0) << (Q * 8); });
    }
    four
}

/// A gate's and the other layer's result through the gated unit, without rounding.
#[inline(always)]
fn gate(gate: f32, up: f32) -> f32 {
    let gate = gate.min(10.0);
    gate / (1.0 + (-gate).exp()) * up.min(10.0).max(-10.0)
}

/// Puts the numbers at each two places in order.
macro_rules! exchange {
    ($its:ident: $($a:literal $b:literal),*) => {
        $(($its[$a], $its[$b]) = ($its[$a].min($its[$b]), $its[$a].max($its[$b]));)*
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_rmsnorm_bf16_kernel` (kernels/ds41_dense_fp8.cu:23): each row over its root mean square, times the norm's
    /// weights. The C++ halves the 256 sums of squares in shared memory until one is left, with a barrier for each
    /// step. Here each warp adds the sums of a lane in the same order, and shuffles do the rest. So one barrier is
    /// enough, and all rounding is the same.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 5120 * rows, out.len() == 5120 * rows, weights.len() == 5120, rows <= grid.x,
    ))]
    pub fn norm_rows(x: &[f32], weights: &[u16], mut out: DisjointSlice<f32>, rows: u32, epsilon: f32) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let mut sum = 0.0f64;
        let mut step = 0usize;
        while step < 20 {
            let it = x[row * 5120 + step * 256 + thread] as f64;
            sum += it * it;
            step += 1;
        }
        unsafe { SUMS[thread] = sum };
        thread::sync_threads();
        let lane = thread % 32;
        let of = |warp: usize| unsafe { SUMS[warp * 32 + lane] };
        let even = (of(0) + of(4)) + (of(2) + of(6));
        let odd = (of(1) + of(5)) + (of(3) + of(7));
        let mut total = even + odd;
        total += warp::shuffle_xor_f64(total, 16);
        total += warp::shuffle_xor_f64(total, 8);
        total += warp::shuffle_xor_f64(total, 4);
        total += warp::shuffle_xor_f64(total, 2);
        total += warp::shuffle_xor_f64(total, 1);
        let by = (1.0 / (total / 5120.0 + epsilon as f64).sqrt()) as f32;
        let mut step = 0usize;
        while step < 20 {
            let at = step * 256 + thread;
            put!(out, row * 5120 + at, x[row * 5120 + at] * by * convert::bf16_to_f32(weights[at]));
            step += 1;
        }
    }

    /// `ds41_moe_blackwell_mxfp8_fp4_w1w3_swiglu_kernel<1>` (:165): the first two layers and the gate, for 32 outputs
    /// of an expert. The codes `x` of 16 rows go to shared memory in steps of 128 inner elements, whose weights are
    /// loaded a step ahead.
    #[kernel(launch_context = launch)]
    // No grid in the contract for the experts: only the launch says how many places have one.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 8 * x_scales.len(), 18 <= grid.x,
    ))]
    pub fn up_from_slab(
        x: &[u128], x_scales: &[u32], rows: &[u32], starts: &[u32], active: &[u32], w1: &[u128], o1: &[u32], s1: &[u8],
        w3: &[u128], o3: &[u32], s3: &[u8], mut out: DisjointSlice<f32, Grid>,
    ) {
        static mut X: SharedArray<u128, { TILE * 8 }> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u32, TILE> = SharedArray::UNINIT;
        static mut ROWS: SharedArray<u32, TILE> = SharedArray::UNINIT;
        let _ = launch;
        let place = thread::blockIdx_y() as usize;
        let (from, count) = rows_of(starts, place);
        if count == 0 {
            return;
        }
        let Place { thread, warp, g, t, .. } = Place::here();
        let column = thread::blockIdx_x() as usize * 32 + warp * 8;
        let of = active[place] as usize * INNER + column + g;
        let policy = evict_first();
        let mut done = 0usize;
        while done < count {
            let some = (count - done).min(TILE);
            if thread < TILE {
                unsafe { ROWS[thread] = if thread < some { rows[from + done + thread] } else { u32::MAX } };
            }
            thread::sync_threads();
            let (mut gates, mut ups) = ([0.0f32; 4], [0.0f32; 4]);
            let part = |w: &[u128], offsets: &[u32], scales: &[u8], k: usize| {
                let its = load_16(&w[of * BLOCKS + k + t], policy);
                (its, if t == 0 { four_of(scales, offsets, of, k) } else { ONES })
            };
            let (mut now_1, mut now_3) = (part(w1, o1, s1, 0), part(w3, o3, s3, 0));
            let mut k = 0usize;
            while k < BLOCKS {
                let row = unsafe { ROWS[thread / 8] };
                let its = if row as i32 >= 0 { x[row as usize * (2 * BLOCKS) + k * 2 + thread % 8] } else { 0 };
                unsafe { X[thread] = its };
                if thread < TILE {
                    let row = unsafe { ROWS[thread] };
                    let its = if row as i32 >= 0 { x_scales[row as usize * (BLOCKS / 4) + k / 4] } else { ONES };
                    unsafe { SCALES[thread] = its };
                }
                thread::sync_threads();
                let mut next = (([0; 4], ONES), ([0; 4], ONES));
                if k + 4 < BLOCKS {
                    next = (part(w1, o1, s1, k + 4), part(w3, o3, s3, k + 4));
                }
                each!(Q in [0 1 2 3] {
                    let (of_1, of_3) = (eight_of(now_1.0, g, t, Q), eight_of(now_3.0, g, t, Q));
                    let word = |row: usize, half: usize| unsafe { word_of(&raw const X[row * 8 + Q * 2 + half], t) };
                    let its = [word(g, 0), word(g + 8, 0), word(g, 1), word(g + 8, 1)];
                    let of_x = unsafe { SCALES[if t % 2 == 1 { g + 8 } else { g }] } >> (Q * 8) & 0xFF;
                    unsafe {
                        gates = mma_mixed(gates, its, of_1, [of_x, now_1.1 >> (Q * 8) & 0xFF], 0);
                        ups = mma_mixed(ups, its, of_3, [of_x, now_3.1 >> (Q * 8) & 0xFF], 0);
                    }
                });
                (now_1, now_3) = next;
                thread::sync_threads();
                k += 4;
            }
            each!(H in [0 1] {
                let row = H * 8 + g;
                if row < some {
                    let to = (from + done + row) * INNER + column + t * 2;
                    put!(out, to, gate(gates[H * 2], ups[H * 2]));
                    put!(out, to + 1, gate(gates[H * 2 + 1], ups[H * 2 + 1]));
                }
            });
            done += TILE;
        }
    }

    /// `ds41_moe_blackwell_w2_smem_resident_kernel<1, 8, true>` (:359): the last layer times each row's share, for 256
    /// outputs of an expert in 8 turns. The codes of 16 rows are in shared memory for all turns.
    #[kernel(launch_context = launch)]
    // No grid in the contract for the experts: only the launch says how many places have one.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 2 * scales.len(), 20 <= grid.x,
    ))]
    pub fn down_from_slab(
        codes: &[u128], scales: &[u8], shares: &[f32], starts: &[u32], active: &[u32], w: &[u128], o: &[u32], s: &[u8],
        mut pairs: DisjointSlice<f32, Grid>,
    ) {
        static mut CODES: SharedArray<u128, { TILE * 2 * LAST }> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, { TILE * 20 }> = SharedArray::UNINIT;
        static mut SHARES: SharedArray<f32, TILE> = SharedArray::UNINIT;
        let _ = launch;
        let place = thread::blockIdx_y() as usize;
        let (from, count) = rows_of(starts, place);
        if count == 0 {
            return;
        }
        let Place { thread, warp, g, t, .. } = Place::here();
        let first_column = thread::blockIdx_x() as usize * 256 + warp * 8;
        let expert = active[place] as usize * HIDDEN;
        let policy = evict_first();
        let mut done = 0usize;
        while done < count {
            let some = (count - done).min(TILE);
            if thread < TILE {
                unsafe { SHARES[thread] = if thread < some { shares[from + done + thread] } else { 0.0 } };
            }
            let mut at = thread;
            while at < TILE * 2 * LAST {
                let inside = at / (2 * LAST) < some;
                unsafe { CODES[at] = if inside { codes[(from + done) * (2 * LAST) + at] } else { 0 } };
                at += 128;
            }
            let mut at = thread;
            while at < TILE * LAST {
                let (row, k) = (at / LAST, at % LAST);
                unsafe { SCALES[row * 20 + k] = if row < some { scales[(from + done) * LAST + at] } else { 127 } };
                at += 128;
            }
            thread::sync_threads();
            let mut turn = 0usize;
            while turn < 8 {
                let column = first_column + turn * 32;
                let of = expert + column + g;
                let mut sums = [0.0f32; 4];
                let mut now = (load_16(&w[of * LAST + t], policy), if t == 0 { four_of(s, o, of, 0) } else { ONES });
                each!(FOUR in [0 4 8 12 16] {
                    let mut next = ([0; 4], ONES);
                    if FOUR < 12 {
                        next.0 = load_16(&w[of * LAST + FOUR + 4 + t], policy);
                        if t == 0 {
                            next.1 = four_of(s, o, of, FOUR + 4);
                        }
                    } else if FOUR == 12 {
                        if t < 2 {
                            next.0 = load_16(&w[of * LAST + 16 + t], policy);
                        }
                        if t == 0 {
                            next.1 = one_scale(s, o, of, 16, 0) | one_scale(s, o, of, 17, 0) << 8;
                        }
                    }
                    each!(Q in [0 1 2 3] {
                        if FOUR + Q < LAST {
                            let two = eight_of(now.0, g, t, Q);
                            let word = |row: usize, half: usize| unsafe {
                                word_of(&raw const CODES[row * (2 * LAST) + (FOUR + Q) * 2 + half], t)
                            };
                            let its = [word(g, 0), word(g + 8, 0), word(g, 1), word(g + 8, 1)];
                            let of_x = unsafe { SCALES[if t % 2 == 1 { g + 8 } else { g } * 20 + FOUR + Q] } as u32;
                            sums = unsafe { mma_mixed(sums, its, two, [of_x, now.1 >> (Q * 8) & 0xFF], 0) };
                        }
                    });
                    now = next;
                });
                each!(H in [0 1] {
                    let row = H * 8 + g;
                    if row < some {
                        let share = unsafe { SHARES[row] };
                        let to = (from + done + row) * HIDDEN + column + t * 2;
                        put!(pairs, to, share * sums[H * 2]);
                        put!(pairs, to + 1, share * sums[H * 2 + 1]);
                    }
                });
                turn += 1;
            }
            thread::sync_threads();
            done += TILE;
        }
    }

    /// `ds41_moe_lockfree_gather_reduce_f32_kernel` (:586): the sum of the results of each token's six experts, by the
    /// number of the pair, of which there are `count`. A negative number stands for none. `rows` has how many tokens
    /// there are, if not all.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        pairs.len() == 5120 * count, places.len() == 6 * most, out.len() == 5120 * most, 20 <= grid.x, most <= grid.y,
    ))]
    pub fn sum_by_pair(
        pairs: &[f32], places: &[u32], mut out: DisjointSlice<f32, Grid>, most: u32, count: u32, rows: &[u32],
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let column = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= most as usize || column >= 5120 {
            return;
        }
        if rows.len() > 0 && row as i32 >= rows[0] as i32 {
            return;
        }
        let mut its = [0i32; PICKS];
        each!(K in [0 1 2 3 4 5] { its[K] = places[row * 6 + K] as i32; });
        // These exchanges sort any six numbers.
        exchange!(its: 0 5, 1 3, 2 4, 1 2, 3 4, 0 3, 2 5, 0 1, 2 3, 4 5, 1 2, 3 4);
        let mut sum = 0.0f32;
        each!(K in [0 1 2 3 4 5] {
            let its = its[K] as u32;
            if its < count {
                sum += pairs[its as usize * 5120 + column];
            }
        });
        put!(out, row * 5120 + column, sum);
    }
}
