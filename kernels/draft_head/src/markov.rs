//! The drafter's Markov head: the token before a draft changes the draft's logits by its row of one matrix times the
//! rows of another. These kernels take the best tokens of the sum at once. A block has a share of the vocabulary, and
//! each of its warps has 16 or 32 tokens at a time.
//!
//! The paths and lines are those of include/ds41_dspark_int8_head.cuh of ds41-fast, at the commit in upstreams.json.

use crate::candidates::{Candidates, NONE, Rest, better, insert, inverse, push};
use crate::hint;
use crate::noise::*;
use crate::values::{adapt, dot, finite, from_bf16, from_int8, to_bf16};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicI32, BlockAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// The value `k` of eight, for each of 32 lanes. A lane reads the eight without a conflict of banks.
type Lanes = [[f32; 32]; 8];

/// What the threads of a block need to know of a draft.
#[derive(Clone, Copy)]
struct Draft {
    /// Where its logits start, and those that the kernel writes.
    from: usize,
    to: usize,
    /// What multiplies the logits, and what the Markov head adds.
    base: f32,
    scale: f32,
    /// One over the temperature, or one.
    by: f64,
    greedy: bool,
    seed: u64,
    position: u64,
    /// What multiplies the adapter's part.
    adapt: f32,
}

#[inline(always)]
fn of_lane(values: &Lanes, lane: usize) -> [f32; 8] {
    let one = |k: usize| values[k][lane % 32];
    [one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7)]
}

// LLVM unrolls the loops of these three, whose counts are constants.

/// `warp_halving_reduce_to_smem` (:1828): adds up the warp's values of `M` drafts at once. Each step halves how many a
/// lane has. Draft `i` ends up in lane `i * 32 / M`.
#[inline(always)]
fn sum_of_warp<const M: usize>(mut values: [f32; M], lane: usize) -> f32 {
    let mut step = 0;
    while step < 5 {
        let half = M >> (step + 1);
        let other = 16 >> step;
        if half == 0 {
            values[0] += warp::shuffle_xor_f32(values[0], other);
        }
        let mut i = 0;
        while i < M / 2 {
            if i < half {
                let a = values[i] + warp::shuffle_xor_f32(values[i], other);
                let b = values[i + half] + warp::shuffle_xor_f32(values[i + half], other);
                values[i] = if lane as u32 & other != 0 { b } else { a };
            }
            i += 1;
        }
        step += 1;
    }
    values[0]
}

/// Adds the products of part `chunk`, 256 values of a row, to the `dots` of `ROWS` rows and `M` embeddings.
#[inline(always)]
fn add<const M: usize, const CHUNKS: usize, const INT8: bool, const ROWS: usize, const E: usize>(
    mut dots: [[f32; M]; ROWS], chunk: usize, head: &[u128], int8: &[u64], embeddings: &SharedArray<Lanes, E>,
    only: &[[f32; 8]; CHUNKS], lane: usize, row: usize, keep: u64,
) -> [[f32; M]; ROWS] {
    let mut values = [[0.0f32; 8]; ROWS];
    let mut r = 0;
    while r < ROWS {
        let from = (row + r) * (32 * CHUNKS) + chunk * 32 + lane;
        if INT8 {
            let [a, b] = hint::load2(&int8[from], keep);
            values[r] = from_int8(a, b);
        } else if from < head.len() {
            let [a, b, c, d] = hint::load4(&head[from], keep);
            values[r] = from_bf16(a, b, c, d);
        }
        r += 1;
    }
    let mut i = 0;
    while i < M {
        let embedding = if M == 1 { only[chunk] } else { of_lane(&embeddings[i * CHUNKS + chunk], lane) };
        let mut r = 0;
        while r < ROWS {
            dots[r][i] = dot(dots[r][i], embedding, values[r]);
            r += 1;
        }
        i += 1;
    }
    dots
}

/// `ROWS` rows of the matrix from `row` on, times the embeddings of `drafts` drafts. They go to place `at` and after it
/// of a draft's `sums`, which begin at `slot` for this warp. A row that the matrix doesn't have gives 0.
#[inline(always)]
fn multiply<
    const M: usize, const CHUNKS: usize, const INT8: bool, const ROWS: usize, const E: usize, const S: usize,
    const W: usize,
>(
    head: &[u128], int8: &[u64], scales: &[f32], embeddings: &SharedArray<Lanes, E>, only: &[[f32; 8]; CHUNKS],
    sums: &mut SharedArray<[f32; W], S>, lane: usize, drafts: usize, slot: usize, row: usize, at: usize, keep: u64,
) {
    let mut dots = [[0.0f32; M]; ROWS];
    dots = add::<M, CHUNKS, INT8, ROWS, E>(dots, 0, head, int8, embeddings, only, lane, row, keep);
    if CHUNKS == 2 {
        dots = add::<M, CHUNKS, INT8, ROWS, E>(dots, 1, head, int8, embeddings, only, lane, row, keep);
    }
    let mut r = 0;
    while r < ROWS {
        if INT8 || (row + r + 1) * (32 * CHUNKS) <= head.len() {
            let mut sum = sum_of_warp(dots[r], lane);
            if INT8 {
                sum *= hint::load_f32(&scales[row + r], keep);
            }
            if lane % (32 / M) == 0 && lane / (32 / M) < drafts {
                sums[slot + lane / (32 / M)][at + r] = sum;
            }
        } else if lane < drafts {
            sums[slot + lane][at + r] = 0.0;
        }
        r += 1;
    }
}

/// Loads the embedding of each draft's last token. A token that isn't in the matrix has zeros.
#[inline(always)]
fn load_embeddings<const M: usize, const CHUNKS: usize, const E: usize>(
    matrix: &[Quad], previous: &[i32], embeddings: &mut SharedArray<Lanes, E>, drafts: usize, thread: usize,
    threads: usize,
) {
    let mut at = thread;
    while at < M * CHUNKS * 32 {
        let (i, chunk, lane) = (at / (32 * CHUNKS), at / 32 % CHUNKS, at % 32);
        let mut value = NOTHING;
        if i < drafts {
            let token = previous[i];
            if token >= 0 && (token as usize) < matrix.len() / (32 * CHUNKS) {
                value = matrix[token as usize * (32 * CHUNKS) + chunk * 32 + lane];
            }
        }
        let value = from_bf16(value.0, value.1, value.2, value.3);
        let to = &mut embeddings[i * CHUNKS + chunk];
        to[0][lane] = value[0];
        to[1][lane] = value[1];
        to[2][lane] = value[2];
        to[3][lane] = value[3];
        to[4][lane] = value[4];
        to[5][lane] = value[5];
        to[6][lane] = value[6];
        to[7][lane] = value[7];
        at += threads;
    }
}

/// What a lane's logits are made of.
struct Mix<'a> {
    logits: &'a [f32],
    u: &'a [u128],
    /// Whether the scales are all one.
    plain: bool,
    /// Whether a draft of this block has the adapter's part.
    adapts: bool,
    keep: u64,
}

impl Mix<'_> {
    #[inline(always)]
    fn logit(&self, draft: &Draft, h: &[f32; 16], markov: f32, token: usize) -> f32 {
        let base = hint::load_f32(&self.logits[draft.from + token], self.keep);
        let sum = if self.plain { base + markov } else { base.mul_add(draft.base, markov * draft.scale) };
        if self.adapts { adapt(sum, self.u, h, draft.adapt, token) } else { sum }
    }
}

/// `dspark_markov_argmax_batched_part_kernel` (:1929): the best token of the block's share for each draft, with Gumbel
/// noise if the draft has a temperature. Then the block first gives noise to the two greatest logits of its first
/// tiles. Few tokens can beat the better of those, and the others need no noise.
macro_rules! best {
    (
        $name:ident, $m:literal, $warps:literal, $wide:literal, $chunks:literal, $int8:literal, $threads:literal
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 1)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                previous.len() == drafts, scores.len() == drafts * parts, tokens.len() == drafts * parts,
                depth < depths, base_depth < stride, parts <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $name(
                logits: &[f32], previous: &[i32], embedding: &[Quad], head: &[u128], int8: &[u64], int8_scales: &[f32],
                seeds: &[u64], positions: &[u64], temperatures: &[f32], base_scales: &[f32], scales: &[f32], u: &[u128],
                h: &[f32], by: &[f32], mut scores: DisjointSlice<f64, Grid>, mut tokens: DisjointSlice<i32, Grid>,
                mut mixed: DisjointSlice<f32, Grid>, mut added: DisjointSlice<u16, Grid>, noise: f64, base_scale: f32,
                scale: f32, drafts: u32, depths: u32, depth: u32, stride: u32, base_depth: u32, vocabulary: u32,
                first_token: u32, parts: u32,
            ) {
                static mut EMBEDDINGS: SharedArray<Lanes, { $m * $chunks }> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<[f32; $wide + 1], { $warps * $m }> = SharedArray::UNINIT;
                static mut BEST: SharedArray<f64, { $warps * $m }> = SharedArray::UNINIT;
                static mut TOKENS: SharedArray<i32, { $warps * $m }> = SharedArray::UNINIT;
                static mut DRAFTS: SharedArray<Draft, $m> = SharedArray::UNINIT;
                static mut H: SharedArray<[f32; 16], $m> = SharedArray::UNINIT;
                static mut BOUNDS: SharedArray<BlockAtomicI32, $m> = SharedArray::UNINIT;
                // Whether any draft samples, and whether any has the adapter.
                static mut ANY: SharedArray<BlockAtomicU32, 2> = SharedArray::UNINIT;
                let _ = launch;
                let part = thread::blockIdx_x() as usize;
                let first = thread::blockIdx_y() as usize * $m;
                let (all, parts, vocabulary) = (drafts as usize, parts as usize, vocabulary as usize);
                if first >= all || part >= parts {
                    return;
                }
                let drafts = if all - first < $m { all - first } else { $m };
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let slot = warp * $m;

                if thread == 0 {
                    unsafe {
                        ANY[0].store(0, Relaxed);
                        ANY[1].store(0, Relaxed);
                    }
                }
                thread::sync_threads();

                if thread < drafts {
                    let i = first + thread;
                    let temperature = if i < temperatures.len() { temperatures[i] } else { 0.0 };
                    let greedy = !(temperature > 0.0 && finite(temperature)) || noise <= 0.0;
                    let position = if i < positions.len() { positions[i] } else { 0 };
                    let draft = Draft {
                        from: (i * stride as usize + base_depth as usize) * vocabulary,
                        to: (i * depths as usize + depth as usize) * vocabulary,
                        base: if i < base_scales.len() { base_scales[i] } else { base_scale },
                        scale: if i < scales.len() { scales[i] } else { scale },
                        by: if greedy { 1.0 } else { 1.0 / temperature as f64 },
                        greedy,
                        seed: if i < seeds.len() { seeds[i] } else { 0 },
                        position: position.wrapping_add(depth as u64),
                        adapt: if i < by.len() { by[i] } else { 0.0 },
                    };
                    unsafe {
                        DRAFTS[thread] = draft;
                        BOUNDS[thread].store(LOWEST, Relaxed);
                        if !draft.greedy {
                            ANY[0].fetch_or(1, Relaxed);
                        }
                        if draft.adapt != 0.0 {
                            ANY[1].fetch_or(1, Relaxed);
                        }
                    }
                }
                let mut at = thread;
                while by.len() > 0 && at < drafts * 16 {
                    unsafe { H[at / 16][at % 16] = h[first * 16 + at] };
                    at += $threads;
                }
                if lane < drafts {
                    unsafe {
                        BEST[slot + lane] = -1e300;
                        TOKENS[slot + lane] = first_token as i32;
                    }
                }
                let embeddings = unsafe { &mut *(&raw mut EMBEDDINGS) };
                load_embeddings::<$m, $chunks, _>(
                    embedding, &previous[first..first + drafts], embeddings, drafts, thread, $threads,
                );
                thread::sync_threads();

                let embeddings = unsafe { &*(&raw const EMBEDDINGS) };
                let mut only = [[0.0f32; 8]; $chunks];
                let mut chunk = 0;
                #[unroll]
                while $m == 1 && chunk < $chunks {
                    only[chunk] = of_lane(&embeddings[chunk], lane);
                    chunk += 1;
                }
                let (samples, adapts) = unsafe { (ANY[0].load(Relaxed) != 0, ANY[1].load(Relaxed) != 0) };
                let mut only_h = [0.0f32; 16];
                if $m == 1 && adapts {
                    only_h = unsafe { H[0] };
                }
                let plain = base_scales.len() == 0 && scales.len() == 0 && base_scale == 1.0 && scale == 1.0;
                let mix = Mix { logits, u, plain, adapts, keep: hint::evict_first() };
                let keep = hint::evict_last();
                let tiles = vocabulary.div_ceil($wide);
                let last = (part + 1) * tiles / parts;
                // The two halves of a warp take a draft each if a tile has 16 tokens.
                let (half, place) = (lane / $wide, lane % $wide);
                let mask = if $wide == 32 { u32::MAX } else { 0xFFFFu32 << (16 * half) };

                /// The logit of draft `$i` and the lane's token, which also goes to the slices that want it.
                macro_rules! logit {
                    ($i:expr, $token:expr) => {{
                        let draft = unsafe { &DRAFTS[$i] };
                        let markov = unsafe { SUMS[slot + $i][place] };
                        let value = if $m == 1 {
                            mix.logit(draft, &only_h, markov, $token)
                        } else {
                            mix.logit(draft, unsafe { &H[$i] }, markov, $token)
                        };
                        if mixed.len() > 0 {
                            put!(mixed, draft.to + $token, value);
                        }
                        if added.len() > 0 {
                            put!(added, draft.to + $token, to_bf16(markov));
                        }
                        value
                    }};
                }

                let mut tile = part * tiles / parts + warp;
                let mut early = samples;
                while tile < last || early {
                    let start = tile * $wide;
                    let count = if tile >= last { 0 } else { (vocabulary - start).min($wide) };
                    let token = start + place;
                    let inside = place < count;
                    let its_token = first_token.wrapping_add(token as u32);

                    let sums = unsafe { &mut *(&raw mut SUMS) };
                    let mut at = 0;
                    while at + 1 < count {
                        multiply::<$m, $chunks, $int8, 2, _, _, _>(
                            head, int8, int8_scales, embeddings, &only, sums, lane, drafts, slot, start + at, at, keep,
                        );
                        at += 2;
                    }
                    if at < count {
                        multiply::<$m, $chunks, $int8, 1, _, _, _>(
                            head, int8, int8_scales, embeddings, &only, sums, lane, drafts, slot, start + at, at, keep,
                        );
                    }
                    warp::sync_mask(u32::MAX);

                    if early {
                        // The logits take the place of the sums, and the greatest one that of the best score.
                        let mut i = half;
                        while i < drafts && count > 0 {
                            let (mut most, mut chosen) = (-3.4e38f32, its_token);
                            if inside {
                                let value = logit!(i, token);
                                unsafe { SUMS[slot + i][place] = value };
                                if finite(value) {
                                    most = value;
                                }
                            }
                            let mut other = $wide / 2;
                            while other > 0 {
                                let value = warp::shuffle_xor_f32_sync(mask, most, other);
                                let its = warp::shuffle_xor_sync(mask, chosen, other);
                                if value > most {
                                    (most, chosen) = (value, its);
                                }
                                other /= 2;
                            }
                            if place == 0 {
                                unsafe {
                                    BEST[slot + i] = most as f64;
                                    TOKENS[slot + i] = chosen as i32;
                                }
                            }
                            i += 32 / $wide;
                        }
                        thread::sync_threads();
                        if thread < drafts && unsafe { !DRAFTS[thread].greedy } {
                            let draft = unsafe { &DRAFTS[thread] };
                            let (mut most, mut second) = (-1e300f64, -1e300f64);
                            let (mut one, mut two) = (first_token as i32, first_token as i32);
                            let mut other = 0;
                            while other < $warps {
                                let at = other * $m + thread;
                                let (value, its) = unsafe { (BEST[at], TOKENS[at]) };
                                if value > most {
                                    (second, two) = (most, one);
                                    (most, one) = (value, its);
                                } else if value > second {
                                    (second, two) = (value, its);
                                }
                                other += 1;
                            }
                            let score = |value: f64, token: i32| {
                                let bits = random_bits!(draft.seed, draft.position, token as u32);
                                noise.mul_add(gumbel!(bits), value * draft.by)
                            };
                            let mut bound = -1e300f64;
                            if most > -1e37 {
                                bound = bound.max(score(most, one));
                            }
                            if second > -1e37 && two != one {
                                bound = bound.max(score(second, two));
                            }
                            let bound = below!(bound);
                            if finite(bound) {
                                unsafe { BOUNDS[thread].store(ordered!(bound.to_bits() as i32), Relaxed) };
                            }
                        }
                        thread::sync_threads();
                        if lane < drafts {
                            unsafe {
                                BEST[slot + lane] = -1e300;
                                TOKENS[slot + lane] = first_token as i32;
                            }
                        }
                        warp::sync_mask(u32::MAX);
                    }

                    let mut i = half;
                    while i < drafts && count > 0 {
                        let (before, its) = unsafe { (BEST[slot + i], TOKENS[slot + i]) };
                        let (mut best, mut chosen) = (before, its);
                        if inside {
                            let value = if early { unsafe { SUMS[slot + i][place] } } else { logit!(i, token) };
                            let draft = unsafe { &DRAFTS[i] };
                            if draft.greedy {
                                let value = if finite(value) { value as f64 } else { -1e300 };
                                or_better!(best, chosen, value, its_token as i32);
                            } else {
                                let bound = unsafe { &BOUNDS[i] };
                                consider!(
                                    draft.seed, draft.position, its_token, value, draft.by, noise, bound, best, chosen
                                );
                            }
                        }
                        if warp::any_sync(mask, best > before || (best == before && chosen < its)) {
                            // All have read the best before the first lane changes it. A vote doesn't say so.
                            warp::sync_mask(mask);
                            let mut other = $wide / 2;
                            while other > 0 {
                                let score = warp::shuffle_xor_f64_sync(mask, best, other);
                                let its = warp::shuffle_xor_sync(mask, chosen as u32, other) as i32;
                                or_better!(best, chosen, score, its);
                                other /= 2;
                            }
                            if place == 0 {
                                unsafe {
                                    BEST[slot + i] = best;
                                    TOKENS[slot + i] = chosen;
                                }
                            }
                        }
                        i += 32 / $wide;
                    }
                    warp::sync_mask(u32::MAX);
                    early = false;
                    tile += $warps;
                }
                thread::sync_threads();

                if thread < drafts {
                    let (mut best, mut chosen) = unsafe { (BEST[thread], TOKENS[thread]) };
                    let mut other = 1;
                    while other < $warps {
                        let at = other * $m + thread;
                        let (score, its) = unsafe { (BEST[at], TOKENS[at]) };
                        or_better!(best, chosen, score, its);
                        other += 1;
                    }
                    put!(scores, (first + thread) * parts + part, best);
                    put!(tokens, (first + thread) * parts + part, chosen);
                }
            }
        }
    };
}
best!(top_token1, 1, 32, 32, 1, false, 1024);
best!(top_token1_int8, 1, 32, 32, 1, true, 1024);
best!(top_token1_wide, 1, 32, 32, 2, false, 1024);
best!(top_token1_wide_int8, 1, 32, 32, 2, true, 1024);
best!(top_token4, 4, 32, 32, 1, false, 1024);
best!(top_token4_int8, 4, 32, 32, 1, true, 1024);
best!(top_token4_wide, 4, 32, 32, 2, false, 1024);
best!(top_token4_wide_int8, 4, 32, 32, 2, true, 1024);
best!(top_token8, 8, 24, 32, 1, false, 768);
best!(top_token8_int8, 8, 24, 32, 1, true, 768);
best!(top_token8_wide, 8, 16, 32, 2, false, 512);
best!(top_token8_wide_int8, 8, 16, 32, 2, true, 512);
best!(top_token16, 16, 24, 16, 1, false, 768);
best!(top_token16_int8, 16, 24, 16, 1, true, 768);

/// `dspark_markov_asym_lse_clean_batched_part_kernel` (:4182): the best `count` tokens of the block's share for each
/// draft, without noise, and what the share's other tokens weigh. The C++ has a kernel for each count. Here `$most` is
/// how many there is room for.
macro_rules! several {
    (
        $name:ident, $most:literal, $m:literal, $warps:literal, $wide:literal, $chunks:literal, $int8:literal,
        $threads:literal
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 1)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                previous.len() == drafts, out.len() == drafts * parts, depth < depths, base_depth < stride, count >= 1,
                count <= $most, parts <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $name(
                logits: &[f32], previous: &[i32], embedding: &[Quad], head: &[u128], int8: &[u64], int8_scales: &[f32],
                temperatures: &[f32], base_scales: &[f32], u: &[u128], h: &[f32], by: &[f32],
                mut out: DisjointSlice<Candidates, Grid>, mut mixed: DisjointSlice<f32, Grid>, base_scale: f32,
                scale: f32, drafts: u32, depths: u32, depth: u32, stride: u32, base_depth: u32, vocabulary: u32,
                first_token: u32, parts: u32, count: u32,
            ) {
                static mut EMBEDDINGS: SharedArray<Lanes, { $m * $chunks }> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<[f32; $wide + 1], { $warps * $m }> = SharedArray::UNINIT;
                static mut VALUES: SharedArray<[f32; $most], { $warps * $m }> = SharedArray::UNINIT;
                static mut TOKENS: SharedArray<[i32; $most], { $warps * $m }> = SharedArray::UNINIT;
                static mut RESTS: SharedArray<Rest, { $warps * $m }> = SharedArray::UNINIT;
                static mut DRAFTS: SharedArray<Draft, $m> = SharedArray::UNINIT;
                static mut H: SharedArray<[f32; 16], $m> = SharedArray::UNINIT;
                // Whether any draft has the adapter.
                static mut ANY: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let part = thread::blockIdx_x() as usize;
                let first = thread::blockIdx_y() as usize * $m;
                let (all, parts, vocabulary) = (drafts as usize, parts as usize, vocabulary as usize);
                if first >= all || part >= parts {
                    return;
                }
                let drafts = if all - first < $m { all - first } else { $m };
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (slot, count) = (warp * $m, count as usize);

                if thread == 0 {
                    unsafe { ANY[0].store(0, Relaxed) };
                }
                thread::sync_threads();

                if thread < drafts {
                    let i = first + thread;
                    let draft = Draft {
                        from: (i * stride as usize + base_depth as usize) * vocabulary,
                        to: (i * depths as usize + depth as usize) * vocabulary,
                        base: if i < base_scales.len() { base_scales[i] } else { base_scale },
                        scale,
                        by: if i < temperatures.len() { inverse(temperatures[i]) as f64 } else { 1.0 },
                        greedy: true,
                        seed: 0,
                        position: 0,
                        adapt: if i < by.len() { by[i] } else { 0.0 },
                    };
                    unsafe { DRAFTS[thread] = draft };
                    if draft.adapt != 0.0 {
                        unsafe { ANY[0].fetch_or(1, Relaxed) };
                    }
                }
                let mut at = thread;
                while by.len() > 0 && at < drafts * 16 {
                    unsafe { H[at / 16][at % 16] = h[first * 16 + at] };
                    at += $threads;
                }
                let embeddings = unsafe { &mut *(&raw mut EMBEDDINGS) };
                load_embeddings::<$m, $chunks, _>(
                    embedding, &previous[first..first + drafts], embeddings, drafts, thread, $threads,
                );
                thread::sync_threads();

                let embeddings = unsafe { &*(&raw const EMBEDDINGS) };
                let mut only = [[0.0f32; 8]; $chunks];
                let mut chunk = 0;
                #[unroll]
                while $m == 1 && chunk < $chunks {
                    only[chunk] = of_lane(&embeddings[chunk], lane);
                    chunk += 1;
                }
                let adapts = unsafe { ANY[0].load(Relaxed) } != 0;
                let mut only_h = [0.0f32; 16];
                if $m == 1 && adapts {
                    only_h = unsafe { H[0] };
                }
                if lane < drafts {
                    unsafe {
                        VALUES[slot + lane] = [NONE; $most];
                        TOKENS[slot + lane] = [-1; $most];
                        RESTS[slot + lane] = Rest::none(DRAFTS[lane].by as f32);
                    }
                }
                let plain = base_scales.len() == 0 && base_scale == 1.0 && scale == 1.0;
                let mix = Mix { logits, u, plain, adapts, keep: hint::evict_first() };
                let keep = hint::evict_last();
                let tiles = vocabulary.div_ceil($wide);
                let last = (part + 1) * tiles / parts;
                // The two halves of a warp take a draft each if a tile has 16 tokens.
                let (half, place) = (lane / $wide, lane % $wide);
                let mask = if $wide == 32 { u32::MAX } else { 0xFFFFu32 << (16 * half) };

                let mut tile = part * tiles / parts + warp;
                while tile < last {
                    let start = tile * $wide;
                    let here = (vocabulary - start).min($wide);
                    let sums = unsafe { &mut *(&raw mut SUMS) };
                    let mut at = 0;
                    while at + 1 < here {
                        multiply::<$m, $chunks, $int8, 2, _, _, _>(
                            head, int8, int8_scales, embeddings, &only, sums, lane, drafts, slot, start + at, at, keep,
                        );
                        at += 2;
                    }
                    if at < here {
                        multiply::<$m, $chunks, $int8, 1, _, _, _>(
                            head, int8, int8_scales, embeddings, &only, sums, lane, drafts, slot, start + at, at, keep,
                        );
                    }
                    warp::sync_mask(u32::MAX);

                    let mut i = half;
                    while i < drafts {
                        let (mut value, mut token) = (NONE, -1);
                        if place < here {
                            let draft = unsafe { &DRAFTS[i] };
                            let markov = unsafe { SUMS[slot + i][place] };
                            let logit = if $m == 1 {
                                mix.logit(draft, &only_h, markov, start + place)
                            } else {
                                mix.logit(draft, unsafe { &H[i] }, markov, start + place)
                            };
                            if mixed.len() > 0 {
                                put!(mixed, draft.to + start + place, logit);
                            }
                            if finite(logit) {
                                (value, token) = (logit, first_token.wrapping_add((start + place) as u32) as i32);
                            }
                        }
                        // A token that isn't better than the last of the best ones goes to the rest.
                        let last = unsafe { (VALUES[slot + i][count - 1], TOKENS[slot + i][count - 1]) };
                        let beats = better(value, token, last.0, last.1);
                        let mut left = warp::ballot_sync(mask, beats) & mask;
                        let loses = token >= 0 && !beats;
                        let exponent = if loses { value * unsafe { RESTS[slot + i].by } } else { NONE };
                        // All have read the last of the best before the first lane changes them.
                        warp::sync_mask(mask);
                        let mut most = exponent;
                        let mut other = $wide / 2;
                        while other > 0 {
                            most = most.max(warp::shuffle_xor_f32_sync(mask, most, other));
                            other /= 2;
                        }
                        if finite(most) {
                            let less = exponent - most;
                            let mut sum = if loses && less > -88.0 { less.exp() } else { 0.0 };
                            let mut other = $wide / 2;
                            while other > 0 {
                                sum += warp::shuffle_xor_f32_sync(mask, sum, other);
                                other /= 2;
                            }
                            if place == 0 {
                                unsafe { RESTS[slot + i].add(most, sum) };
                            }
                        }
                        // The better ones go to the first lane in their order, and it sorts them in.
                        while left != 0 {
                            let from = left.trailing_zeros();
                            left &= left - 1;
                            let value = warp::shuffle_f32_sync(mask, value, from);
                            let token = warp::shuffle_sync(mask, token as u32, from) as i32;
                            if place == 0 {
                                unsafe {
                                    insert(
                                        value, token, &mut VALUES[slot + i], &mut TOKENS[slot + i], count,
                                        &mut RESTS[slot + i],
                                    );
                                }
                            }
                        }
                        i += 32 / $wide;
                    }
                    warp::sync_mask(u32::MAX);
                    tile += $warps;
                }
                thread::sync_threads();

                let mut step = 16;
                while step > 0 {
                    if warp < step && warp + step < $warps && lane < drafts {
                        let (to, from) = (slot + lane, slot + step * $m + lane);
                        unsafe {
                            let other = RESTS[from];
                            RESTS[to].add(other.most, other.sum);
                            let mut k = 0;
                            while k < count {
                                let (value, token) = (VALUES[from][k], TOKENS[from][k]);
                                push(value, token, &mut VALUES[to], &mut TOKENS[to], count, &mut RESTS[to]);
                                k += 1;
                            }
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if thread < drafts {
                    let mut it = Candidates::none(1.0);
                    it.rest = unsafe { RESTS[thread] };
                    it.rest.finish();
                    let mut k = 0;
                    #[unroll]
                    while k < $most {
                        it.values[k] = unsafe { VALUES[thread][k] };
                        it.tokens[k] = unsafe { TOKENS[thread][k] };
                        k += 1;
                    }
                    put!(out, (first + thread) * parts + part, it);
                }
            }
        }
    };
}
several!(many1, 12, 1, 32, 32, 1, false, 1024);
several!(many1_int8, 12, 1, 32, 32, 1, true, 1024);
several!(many1_wide, 12, 1, 32, 32, 2, false, 1024);
several!(many1_wide_int8, 12, 1, 32, 32, 2, true, 1024);
several!(many4, 12, 4, 32, 32, 1, false, 1024);
several!(many4_int8, 12, 4, 32, 32, 1, true, 1024);
several!(many4_wide, 12, 4, 24, 32, 2, false, 768);
several!(many4_wide_int8, 12, 4, 24, 32, 2, true, 768);
several!(many8, 12, 8, 16, 32, 1, false, 512);
several!(many8_int8, 12, 8, 16, 32, 1, true, 512);
several!(many16, 12, 16, 10, 16, 1, false, 320);
several!(many16_int8, 12, 16, 10, 16, 1, true, 320);
several!(few4_wide, 4, 4, 32, 32, 2, false, 1024);
several!(few4_wide_int8, 4, 4, 32, 32, 2, true, 1024);
several!(few8, 4, 8, 24, 32, 1, false, 768);
several!(few8_int8, 4, 8, 24, 32, 1, true, 768);
several!(few8_wide, 4, 8, 16, 32, 2, false, 512);
several!(few8_wide_int8, 4, 8, 16, 32, 2, true, 512);
several!(few16, 4, 16, 16, 16, 1, false, 512);
several!(few16_int8, 4, 16, 16, 16, 1, true, 512);
