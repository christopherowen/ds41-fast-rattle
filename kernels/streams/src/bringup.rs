//! Small kernels of the step that ds41-fast runs without a model pack: the balance of a mixing matrix, the choice of
//! six experts, and the lists of the pairs of a row and an expert.
//!
//! The paths and lines are those of ds41-fast.

use ds41_common::put;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread};

/// The experts that a row chooses from, and how many it takes.
const EXPERTS: usize = 384;
const PICKS: usize = 6;

/// An expert with its score, and with the sum of that and its bias, by which it is chosen.
#[derive(Clone, Copy)]
struct Pick {
    sum: f32,
    score: f32,
    expert: i32,
}

#[cuda_module]
pub mod step {
    use super::*;

    /// `ds41_mhc_sinkhorn20_kernel` (kernels/ds41_mhc_norm.cu:16): turns a row's 4 x 4 logits into a matrix by a
    /// softmax of its rows, which twenty rounds make doubly stochastic. A block has a row, and a thread a number.
    #[kernel(launch_context = launch)]
    #[launch_bounds(16)]
    #[launch_contract(domain = 1, coordinates = u32, block = (16, 1, 1), requires = (
        matrix.len() == logits.len(), logits.len() <= 16 * grid.x,
    ))]
    pub fn balance_logits(logits: &[f32], mut matrix: DisjointSlice<f32>) {
        static mut SHARED: SharedArray<f32, 16> = SharedArray::UNINIT;
        let _ = launch;
        let place = thread::threadIdx_x() as usize;
        let at = thread::blockIdx_x() as usize * 16 + place;
        if at >= logits.len() || place >= 16 {
            return;
        }
        let (row, column) = (place / 4, place % 4);
        // The four numbers from `first` on that are `step` apart, over their sum.
        let share = |first: usize, step: usize| unsafe {
            let (a, b) = (SHARED[first], SHARED[first + step]);
            let (c, d) = (SHARED[first + 2 * step], SHARED[first + 3 * step]);
            let sum = a + b + c + d + 1e-6;
            SHARED[first] = a / sum;
            SHARED[first + step] = b / sum;
            SHARED[first + 2 * step] = c / sum;
            SHARED[first + 3 * step] = d / sum;
        };
        unsafe { SHARED[place] = logits[at] };
        thread::sync_threads();
        if column == 0 {
            unsafe {
                let first = row * 4;
                let (a, b, c, d) = (SHARED[first], SHARED[first + 1], SHARED[first + 2], SHARED[first + 3]);
                let most = a.max(b).max(c.max(d));
                let (a, b, c, d) = ((a - most).exp(), (b - most).exp(), (c - most).exp(), (d - most).exp());
                let sum = a + b + c + d;
                SHARED[first] = a / sum + 1e-6;
                SHARED[first + 1] = b / sum + 1e-6;
                SHARED[first + 2] = c / sum + 1e-6;
                SHARED[first + 3] = d / sum + 1e-6;
            }
        }
        thread::sync_threads();
        if row == 0 {
            share(column, 4);
        }
        thread::sync_threads();
        let mut round = 1u32;
        while round < 20 {
            if column == 0 {
                share(row * 4, 1);
            }
            thread::sync_threads();
            if row == 0 {
                share(column, 4);
            }
            thread::sync_threads();
            round += 1;
        }
        let value = unsafe { SHARED[place] };
        put!(matrix, at, value);
    }

    /// `ds41_canonical_router_topk6_kernel` (kernels/ds41_mhc_norm.cu:73): the six experts with the largest sums of
    /// score and bias, of equal ones the first, in the order of their numbers, and 1.5 times the share of each in the
    /// sum of the six scores. One thread of a block does a row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        bias.len() == 384, scores.len() == 64 * experts.len(), weights.len() == experts.len(),
        experts.len() <= 6 * grid.x,
    ))]
    pub fn choose_six(
        scores: &[f32], bias: &[f32], mut experts: DisjointSlice<i32>, mut weights: DisjointSlice<f32>,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row * PICKS + PICKS > experts.len() || thread::threadIdx_x() != 0 {
            return;
        }
        let mut best = [Pick { sum: -1e30, score: 0.0, expert: 1 << 29 }; PICKS];
        let mut expert = 0usize;
        while expert < EXPERTS {
            let score = scores[row * EXPERTS + expert];
            let mut next = Pick { sum: score + bias[expert], score, expert: expert as i32 };
            // From the first that it beats, each moves on by one.
            let mut moves = false;
            #[unroll]
            for k in 0..6usize {
                let it = best[k];
                moves |= next.sum > it.sum || (next.sum == it.sum && next.expert < it.expert);
                if moves {
                    best[k] = next;
                    next = it;
                }
            }
            expert += 1;
        }
        let mut sum = 0.0f64;
        #[unroll]
        for k in 0..6usize {
            sum += best[k].score as f64;
        }
        if sum <= 0.0 {
            sum = 1.0;
        }
        #[unroll]
        for i in 0..6usize {
            #[unroll]
            for j in 1..6usize {
                if j > i && best[j].expert < best[i].expert {
                    let it = best[i];
                    best[i] = best[j];
                    best[j] = it;
                }
            }
        }
        #[unroll]
        for k in 0..6usize {
            put!(experts, row * PICKS + k, best[k].expert);
            put!(weights, row * PICKS + k, (best[k].score as f64 / sum * 1.5) as f32);
        }
    }

    /// `ds41_device_pack_routed_pairs_devm_kernel` (kernels/ds41_layer_full.cu:451): one thread lists the pairs of the
    /// first `used` rows by expert. `active` gets the experts that have any, as places among `loaded` ones, `starts`
    /// where the pairs of each begin, `rows` and `listed` a pair's row and weight, and `places` where a row's pair
    /// went, or -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        used.len() == 1, weights.len() == experts.len(), rows.len() == experts.len(), listed.len() == experts.len(),
        places.len() == experts.len(), starts.len() == active.len() + 1,
    ))]
    pub fn list_pairs_of_six(
        experts: &[i32], weights: &[f32], used: &[i32], loaded: u32, mut active: DisjointSlice<i32>,
        mut starts: DisjointSlice<i32>, mut rows: DisjointSlice<i32>, mut listed: DisjointSlice<f32>,
        mut places: DisjointSlice<i32>,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 || thread::threadIdx_x() != 0 {
            return;
        }
        let pairs = (used[0].max(0) as usize * PICKS).min(experts.len());
        let mut counts = [0u32; EXPERTS];
        let mut at = 0usize;
        while at < pairs {
            let expert = experts[at] as u32 as usize;
            if expert < EXPERTS {
                counts[expert] += 1;
            }
            at += 1;
        }
        at = 0;
        while at < experts.len() {
            put!(places, at, -1);
            at += 1;
        }
        let (mut count, mut next) = (0usize, 0usize);
        put!(starts, 0, 0);
        let mut expert = 0usize;
        while expert < EXPERTS {
            if counts[expert] != 0 && count < active.len() {
                put!(active, count, if loaded > 0 { expert as u32 % loaded } else { expert as u32 } as i32);
                at = 0;
                while at < pairs {
                    if experts[at] == expert as i32 {
                        put!(rows, next, (at / PICKS) as i32);
                        put!(listed, next, weights[at]);
                        put!(places, at, next as i32);
                        next += 1;
                    }
                    at += 1;
                }
                count += 1;
                put!(starts, count, next as i32);
            }
            expert += 1;
        }
        while count < active.len() {
            put!(active, count, 0);
            count += 1;
            put!(starts, count, next as i32);
        }
    }
}
