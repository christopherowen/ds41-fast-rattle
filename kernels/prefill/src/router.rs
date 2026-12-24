//! Which six experts each row of a prefill goes to.

use crate::each;
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{DisjointSlice, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// Experts of a layer.
const EXPERTS: usize = 384;
/// Experts of a row.
const PICKS: usize = 6;
/// Words of a row's packet: 5120 codes, 160 scales, the experts, their weights, and 48 bytes that nobody uses.
const PACKET: usize = 1344;
/// Where the experts are in it.
const IDS: usize = 1320;
/// The id for a pick that found no expert.
const NONE: u32 = 1 << 29;

/// A key that orders sums as they are ordered themselves. A sum below -1e30 and one that is no number get zero, and
/// both zeros the same key: `router_key` (include/ds41_prefill_w2_staging.hpp:52).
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

#[cuda_module]
pub mod router {
    use super::*;

    /// `rt_prefill_p39e_router_packed_kernel` (include/ds41_prefill_fused.cuh:6): a warp picks six experts for a row,
    /// by the scores with a bias, and stores them in the order of their ids, with weights that add up to 1.5. They go
    /// to `ids` and `weights` and to the row's packet. A row with too few experts or a score that is no number gets
    /// the lowest ids that it doesn't have, and weights of zero. Its number plus one then goes to `bad`, if there is
    /// one. The bias is of f32 in `bias` or of bf16 in `bias_bf16`; the other slice is empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        scores.len() == 384 * rows, ids.len() == 6 * rows, weights.len() == 6 * rows, packed.len() == 1344 * rows,
        rows <= 4 * grid.x,
    ))]
    pub fn pick_and_pack_experts(
        scores: &[f32], bias: &[f32], bias_bf16: &[u16], mut ids: DisjointSlice<u32>, mut weights: DisjointSlice<f32>,
        rows: u32, mut packed: DisjointSlice<u32>, bad: &[SystemAtomicU32],
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + thread / 32;
        let lane = thread % 32;
        if row >= rows as usize {
            return;
        }
        let mut keys = [0u32; 12];
        let mut its = [0.0f32; 12];
        each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
            let expert = T * 32 + lane;
            its[T] = scores[row * EXPERTS + expert];
            let more = if bias.len() > 0 { bias[expert] } else { convert::bf16_to_f32(bias_bf16[expert]) };
            keys[T] = key_of(its[T] + more);
        });

        let (mut id, mut value, mut sum) = (NONE, 0.0f32, 1e-20f64);
        each!(K in [0 1 2 3 4 5] {
            let (mut best, mut best_id, mut score) = (0u32, NONE, 0.0f32);
            each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                // The ids of a lane go up, so the first of equal keys wins.
                if keys[T] > best {
                    (best, best_id, score) = (keys[T], (T * 32 + lane) as u32, its[T]);
                }
            });
            let peak = warp::redux_sync_max_u32(u32::MAX, best);
            let winner = warp::redux_sync_min_i32(u32::MAX, (if best == peak { best_id } else { NONE }) as i32) as u32;
            let score = warp::shuffle_f32(score, winner % 32);
            each!(T in [0 1 2 3 4 5 6 7 8 9 10 11] {
                if winner == (T * 32 + lane) as u32 {
                    keys[T] = 0;
                }
            });
            if lane == 0 {
                sum += score as f64;
            }
            if lane == K {
                (id, value) = (winner, score);
            }
        });
        let sum = warp::shuffle_f64(sum, 0);

        // Each of the first six lanes now has a pick.
        let missing = warp::ballot_sync(u32::MAX, lane < PICKS && id >= EXPERTS as u32);
        let good = missing == 0 && sum < 1e300;
        if !good {
            let mut used = 0u32;
            each!(K in [0 1 2 3 4 5] {
                let other = warp::shuffle(id, K as u32);
                if other < 32 {
                    used |= 1 << other;
                }
            });
            if missing >> lane & 1 != 0 {
                let mut free = !used;
                let mut before = (missing & (1 << lane) - 1).count_ones();
                while before > 0 {
                    free &= free - 1;
                    before -= 1;
                }
                id = free.trailing_zeros();
            }
            if lane == 0 && bad.len() > 0 {
                bad[0].store(row as u32 + 1, Relaxed);
            }
        }
        let mut place = 0usize;
        each!(K in [0 1 2 3 4 5] {
            let other = warp::shuffle(id, K as u32);
            place += (other < id || other == id && K < lane) as usize;
        });
        if lane < PICKS {
            let weight = if good { (value as f64 / sum * 1.5) as f32 } else { 0.0 };
            put!(ids, row * PICKS + place, id);
            put!(weights, row * PICKS + place, weight);
            put!(packed, row * PACKET + IDS + place, id);
            put!(packed, row * PACKET + IDS + PICKS + place, weight.to_bits());
        }
    }
}
