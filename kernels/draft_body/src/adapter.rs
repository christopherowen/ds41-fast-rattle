//! The low-rank adapter that a launch may load for the drafter's head. It projects the drafter's states, runs a small
//! network for each draft and depth, and adds the result to the head's logits. The lines are those of
//! include/ds41_res16_adapter.hpp in ds41-fast.

use crate::parts::{self, tanh};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::{Grid, HIDDEN, Quad, put};

/// The width of a projected state.
const WIDTH: usize = 128;
/// The width of the network's middle.
const MIDDLE: usize = 64;
/// The width of the Markov head's embeddings.
const EMBED: usize = 256;
/// One over the last depth.
const PER_DEPTH: f32 = 1.0 / 7.0;

/// The eight numbers in 16 bytes of bf16.
#[inline(always)]
fn eight(word: u128) -> [f32; 8] {
    parts::eight(Quad(word as u32, (word >> 32) as u32, (word >> 64) as u32, (word >> 96) as u32))
}

/// `sum` with eight products added, one after another.
macro_rules! add_products {
    ($sum:expr, $a:expr, |$k:ident| $b:expr) => {{
        let a: [f32; 8] = $a;
        let mut sum: f32 = $sum;
        add_products!(@ sum, a, $k, $b, 0 1 2 3 4 5 6 7);
        sum
    }};
    (@ $sum:ident, $a:ident, $k:ident, $b:expr, $($at:literal)+) => {
        $({ let $k = $at; $sum = $a[$k].mul_add($b, $sum); })+
    };
}

/// The bf16 row of 16 numbers at `$at` of `$rows` times `$h`, added in pairs.
macro_rules! sixteen {
    ($low:expr, $high:expr, |$k:ident| $h:expr) => {{
        let (low, high): ([f32; 8], [f32; 8]) = ($low, $high);
        let pair = |row: &[f32; 8], k: usize, first: usize| {
            let $k = first + k;
            let x = $h;
            let $k = first + k + 1;
            let y = $h;
            row[k].mul_add(x, row[k + 1] * y)
        };
        ((pair(&low, 0, 0) + pair(&low, 2, 0)) + (pair(&low, 4, 0) + pair(&low, 6, 0)))
            + ((pair(&high, 0, 8) + pair(&high, 2, 8)) + (pair(&high, 4, 8) + pair(&high, 6, 8)))
    }};
}

pub(crate) use sixteen;

/// Loads 16 bytes that L2 should keep. A reference is aligned and inside of its slice, so the load is too.
#[inline(always)]
fn load_and_keep(from: &u128) -> u128 {
    let policy: u64;
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy);
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const u128 as u64, in("l") policy,
        );
    }
    a as u128 | (b as u128) << 32 | (c as u128) << 64 | (d as u128) << 96
}

/// The network's middle layer has this at its end.
#[inline(always)]
fn swish(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The first network for one row, in a block of 64 threads. The conditions are the depth and whatever `$more` adds.
macro_rules! first_network {
    (
        $thread:ident, $row:expr, $context_row:expr, $depth:expr, $context:ident, $first:ident, $conditions:ident,
        $first_bias:ident, $second:ident, $second_bias:ident, $strengths:ident, $out:ident, $strength:ident,
        |$sum:ident, $weights:ident| $more:expr
    ) => {{
        static mut CONTEXT: SharedArray<f32, 128> = SharedArray::UNINIT;
        static mut HIDDEN_LAYER: SharedArray<f32, 64> = SharedArray::UNINIT;
        let (row, depth): (usize, usize) = ($row, $depth);
        let by = $strengths[depth];
        if $thread == 0 {
            put!($strength, row, by);
        }
        if by == 0.0 {
            if $thread < 16 {
                put!($out, row * 16 + $thread, 0.0);
            }
            return;
        }
        let from = $context_row * WIDTH + $thread;
        unsafe {
            CONTEXT[$thread] = $context[from];
            CONTEXT[$thread + 64] = $context[from + 64];
        }
        thread::sync_threads();
        let place = depth * MIDDLE + $thread;
        let mut $sum = $first_bias[place];
        let mut at = 0usize;
        while at < WIDTH {
            let weight = convert::bf16_to_f32($first[$thread * WIDTH + at]);
            $sum = weight.mul_add(unsafe { CONTEXT[at] }, $sum);
            at += 1;
        }
        let $weights = place * 4;
        $sum = $conditions[$weights].mul_add(depth as f32 * PER_DEPTH, $sum);
        $more;
        unsafe { HIDDEN_LAYER[$thread] = swish($sum) };
        thread::sync_threads();
        if $thread < 16 {
            let place = depth * 16 + $thread;
            let mut sum = $second_bias[place];
            let mut at = 0usize;
            while at < MIDDLE {
                sum = convert::bf16_to_f32($second[place * MIDDLE + at]).mul_add(unsafe { HIDDEN_LAYER[at] }, sum);
                at += 1;
            }
            put!($out, row * 16 + $thread, sum);
        }
    }};
}

/// An element of an input that a launch may leave out, which counts as zero then.
macro_rules! or_zero {
    ($from:ident, $at:expr) => {
        if $from.is_empty() { 0.0 } else { $from[$at] }
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `res16_project_ctx_kernel` (:1672): the states times a matrix of 128 rows, plus a bias. A block takes one row of
    /// the matrix and up to eight states.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        weights.len() == 81920, bias.len() == 128, 5 * out.len() == states.len(), 128 <= grid.x,
        out.len() <= 1024 * grid.y,
    ))]
    pub fn project_states(states: &[u128], weights: &[u128], bias: &[f32], mut out: DisjointSlice<f32, Grid>) {
        static mut PARTS: SharedArray<f32, 32> = SharedArray::UNINIT;
        let _ = launch;
        let (lane, line) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let (column, first) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize * 8);
        let count = out.len() / WIDTH;
        if column >= WIDTH || first >= count {
            return;
        }
        let rows = (count - first).min(8);
        let mut sums = [0.0f32; 8];
        let mut at = line * 32 + lane;
        while at < HIDDEN / 8 {
            let weight = eight(weights[column * (HIDDEN / 8) + at]);
            macro_rules! each {
                ($($row:literal)+) => { $(
                    if $row < rows {
                        let state = eight(states[(first + $row) * (HIDDEN / 8) + at]);
                        sums[$row] = add_products!(sums[$row], weight, |k| state[k]);
                    }
                )+ };
            }
            each!(0 1 2 3 4 5 6 7);
            at += 128;
        }
        macro_rules! each {
            ($($row:literal)+) => { $(
                if $row < rows {
                    let sum = warp_sum_down!(sums[$row]);
                    if lane == 0 {
                        unsafe { PARTS[line * 8 + $row] = sum };
                    }
                }
            )+ };
        }
        each!(0 1 2 3 4 5 6 7);
        thread::sync_threads();
        if line == 0 && lane < rows {
            let sum = unsafe { (PARTS[lane] + PARTS[8 + lane]) + (PARTS[16 + lane] + PARTS[24 + lane]) };
            put!(out, (first + lane) * WIDTH + column, sum + bias[column]);
        }
    }

    /// `res16_mlp_step_kernel` (:1737): the first network for one depth of each draft.
    #[kernel(launch_context = launch)]
    #[launch_bounds(64, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        out.len() == 16 * strength.len(), context.len() == 128 * rows * strength.len(), first.len() == 8192,
        conditions.len() == 256 * strengths.len(), first_bias.len() == 64 * strengths.len(),
        second.len() == 1024 * strengths.len(), second_bias.len() == 16 * strengths.len(), strength.len() <= grid.x,
    ))]
    pub fn adapt_step(
        context: &[f32], first: &[u16], conditions: &[f32], first_bias: &[f32], second: &[u16], second_bias: &[f32],
        strengths: &[f32], confidence: &[f32], entropy: &[f32], agreement: &[f32], mut out: DisjointSlice<f32>,
        mut strength: DisjointSlice<f32>, rows: u32, step: u32, from: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let thread = thread::threadIdx_x() as usize;
        if draft >= strength.len() || thread >= MIDDLE || strengths.is_empty() {
            return;
        }
        let depth = (step as usize).min(strengths.len() - 1);
        first_network!(
            thread, draft, (draft * rows as usize + from as usize), depth, context, first, conditions, first_bias,
            second, second_bias, strengths, out, strength,
            |sum, at| {
                sum = conditions[at + 1].mul_add(or_zero!(confidence, draft), sum);
                sum = conditions[at + 2].mul_add(or_zero!(entropy, draft), sum);
                sum = conditions[at + 3].mul_add(or_zero!(agreement, draft), sum);
            }
        );
    }

    /// `res16_mlp_all_rows_kernel` (:1990): the first network for all rows at once, before the head. Only the depth is
    /// known then.
    #[kernel(launch_context = launch)]
    #[launch_bounds(64, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        out.len() == 16 * strength.len(), context.len() == 128 * strength.len(), first.len() == 8192,
        conditions.len() == 256 * strengths.len(), first_bias.len() == 64 * strengths.len(),
        second.len() == 1024 * strengths.len(), second_bias.len() == 16 * strengths.len(), strength.len() <= grid.x,
    ))]
    pub fn adapt_all(
        context: &[f32], first: &[u16], conditions: &[f32], first_bias: &[f32], second: &[u16], second_bias: &[f32],
        strengths: &[f32], mut out: DisjointSlice<f32>, mut strength: DisjointSlice<f32>, rows: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x();
        let thread = thread::threadIdx_x() as usize;
        if row as usize >= strength.len() || thread >= MIDDLE || strengths.is_empty() {
            return;
        }
        let depth = if rows > 0 { (row % rows) as usize } else { 0 };
        let depth = depth.min(strengths.len() - 1);
        first_network!(
            thread, (row as usize), row as usize, depth, context, first, conditions, first_bias, second, second_bias,
            strengths, out, strength, |sum, at| {}
        );
    }

    /// `res16_mlp_step_v2_kernel` (:1800): the second network for one depth of each draft, which also takes the last
    /// token and its own last result. It gives the scales of the head's two parts too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1024, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 32, 1), requires = (
        base_scale.len() == strength.len(), markov_scale.len() == strength.len(),
        out.len() == rank * strength.len(), last.len() == out.len(), context.len() == 128 * rows * strength.len(),
        first.len() == 1024, gate.len() == 2048, shift.len() == 2048, recurrent.len() == 64 * rank,
        conditions.len() == 256 * strengths.len(), first_bias.len() == 64 * strengths.len(),
        second.len() == 8 * rank * strengths.len(), second_bias.len() == rank * strengths.len(),
        base_scales.len() == 4 * strengths.len(), markov_scales.len() == 4 * strengths.len(), strength.len() <= grid.x,
    ))]
    pub fn adapt_gated(
        context: &[f32], tokens: &[i32], embeddings: &[u16], first: &[u128], gate: &[u128], shift: &[u128],
        recurrent: &[f32], conditions: &[f32], first_bias: &[f32], second: &[u128], second_bias: &[f32],
        strengths: &[f32], base_scales: &[f32], markov_scales: &[f32], confidence: &[f32], entropy: &[f32],
        agreement: &[f32], mut last: DisjointSlice<f32, Grid>, mut out: DisjointSlice<f32, Grid>,
        mut strength: DisjointSlice<f32, Grid>, mut base_scale: DisjointSlice<f32, Grid>,
        mut markov_scale: DisjointSlice<f32, Grid>, quarter: f32, half: f32, three_quarters: f32, rows: u32, step: u32,
        from: u32, rank: u32,
    ) {
        static mut CONTEXT: SharedArray<f32, 128> = SharedArray::UNINIT;
        static mut TOKEN: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut LAST: SharedArray<f32, 32> = SharedArray::UNINIT;
        static mut MIDDLE_LAYER: SharedArray<f32, 64> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let (lane, line) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let thread = line * 32 + lane;
        let rank = (rank as usize).min(32);
        if draft >= strength.len() || strengths.is_empty() {
            return;
        }
        let depth = (step as usize).min(strengths.len() - 1);
        let sure = if confidence.is_empty() { -1.0 } else { confidence[draft] };
        let by = strengths[depth];
        if thread == 0 {
            let part = if !sure.is_finite() || sure < 0.0 {
                1
            } else if sure < quarter {
                0
            } else if sure < half {
                1
            } else if sure < three_quarters {
                2
            } else {
                3
            };
            put!(strength, draft, by);
            put!(base_scale, draft, base_scales[depth * 4 + part]);
            put!(markov_scale, draft, markov_scales[depth * 4 + part]);
        }
        if by == 0.0 {
            if thread < rank {
                put!(out, draft * rank + thread, 0.0);
                put!(last, draft * rank + thread, 0.0);
            }
            return;
        }
        let token = if tokens.is_empty() { -1 } else { tokens[draft] };
        let known = token >= 0 && (token as usize) < embeddings.len() / EMBED;
        if thread < WIDTH {
            let at = (draft * rows as usize + from as usize) * WIDTH + thread;
            unsafe { CONTEXT[thread] = context[at] };
        }
        if thread < EMBED {
            let value =
                if known { convert::bf16_to_f32(embeddings[token as usize * EMBED + thread]) } else { 0.0 };
            unsafe { TOKEN[thread] = value };
        }
        if thread < rank {
            let at = draft * rank + thread;
            assert!(at < last.len());
            unsafe { LAST[thread] = if step > 0 { *last.get_unchecked_mut(at) } else { 0.0 } };
        }
        thread::sync_threads();

        // A warp takes two of the middle's 64 numbers.
        let mut turn = 0usize;
        while turn < 2 {
            let row = line + turn * 32;
            let first_at = lane * 8;
            let mut plain = 0.0f32;
            if lane < 16 {
                plain = add_products!(plain, eight(first[row * 16 + lane]), |k| unsafe { CONTEXT[first_at + k] });
            }
            let (mut gated, mut shifted) = (0.0f32, 0.0f32);
            if known {
                gated = add_products!(gated, eight(gate[row * 32 + lane]), |k| unsafe { TOKEN[first_at + k] });
                shifted = add_products!(shifted, eight(shift[row * 32 + lane]), |k| unsafe { TOKEN[first_at + k] });
            }
            let mut again = 0.0f32;
            if step > 0 && lane < rank {
                again = recurrent[row * rank + lane] * unsafe { LAST[lane] };
            }
            let gated = warp_sum_down!(gated);
            let shifted = warp_sum_down!(shifted);
            plain += warp::shuffle_down_f32(plain, 8);
            plain += warp::shuffle_down_f32(plain, 4);
            plain += warp::shuffle_down_f32(plain, 2);
            plain += warp::shuffle_down_f32(plain, 1);
            if step > 0 {
                let mut off = rank as u32 >> 1;
                while off > 0 {
                    again += warp::shuffle_down_f32(again, off);
                    off >>= 1;
                }
            }
            if lane == 0 {
                let place = depth * MIDDLE + row;
                let mut fixed = first_bias[place];
                fixed = conditions[place * 4].mul_add(depth as f32 * PER_DEPTH, fixed);
                fixed = conditions[place * 4 + 1].mul_add(if confidence.is_empty() { 0.0 } else { sure }, fixed);
                fixed = conditions[place * 4 + 2].mul_add(or_zero!(entropy, draft), fixed);
                fixed = conditions[place * 4 + 3].mul_add(or_zero!(agreement, draft), fixed);
                let sum = plain.mul_add(1.0 + gated, shifted + again + fixed);
                unsafe { MIDDLE_LAYER[row] = swish(sum) };
            }
            turn += 1;
        }
        thread::sync_threads();
        if line < rank {
            let place = depth * rank + line;
            let mut sum = 0.0f32;
            if lane < 8 {
                sum = add_products!(sum, eight(second[place * 8 + lane]), |k| unsafe { MIDDLE_LAYER[lane * 8 + k] });
            }
            sum += warp::shuffle_down_f32(sum, 4);
            sum += warp::shuffle_down_f32(sum, 2);
            sum += warp::shuffle_down_f32(sum, 1);
            if lane == 0 {
                sum += second_bias[place];
                put!(out, draft * rank + line, sum);
                put!(last, draft * rank + line, sum);
            }
        }
    }

    /// `res16_add_logits_inplace_kernel` (:2048): adds to each logit of one depth of each draft what the adapter gives
    /// for its token.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 4)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        results.len() == rank * strength.len(), 8 * tokens.len() == rank * vocabulary,
        logits.len() == depths * vocabulary * strength.len(), vocabulary <= 256 * grid.x, strength.len() <= grid.y,
    ))]
    pub fn add_adapter(
        tokens: &[u128], results: &[f32], strength: &[f32], mut logits: DisjointSlice<f32, Grid>, depths: u32,
        step: u32, vocabulary: u32, rank: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_y() as usize;
        let token = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
        if draft >= strength.len() || token >= vocabulary as usize {
            return;
        }
        let by = strength[draft];
        if by == 0.0 {
            return;
        }
        let at = (draft * depths as usize + step as usize) * vocabulary as usize + token;
        assert!(at < logits.len());
        let sum = if rank == 32 {
            let (from, row) = (draft * 32, token * 4);
            sixteen!(eight(tokens[row]), eight(tokens[row + 1]), |k| results[from + k])
                + sixteen!(eight(tokens[row + 2]), eight(tokens[row + 3]), |k| results[from + 16 + k])
        } else {
            let (from, row) = (draft * 16, token * 2);
            sixteen!(eight(load_and_keep(&tokens[row])), eight(load_and_keep(&tokens[row + 1])), |k| results[from + k])
        };
        unsafe {
            let logit = logits.get_unchecked_mut(at);
            *logit = by.mul_add(tanh(sum), *logit);
        }
    }
}
