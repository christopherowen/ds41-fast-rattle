//! The drafter's Markov head: the token before a draft changes the draft's logits by its row of one matrix times the
//! rows of another. These kernels take the best tokens of the sum at once, and what the other tokens weigh. A block has
//! a share of the vocabulary, and each of its warps has 16 or 32 tokens at a time.
//!
//! The paths and lines are those of ds41-fast.

use crate::adapter::sixteen;
use crate::parts::{eight, evict_first, evict_last, load_8, load_16, product, tanh};
use crate::picks::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::{Grid, Quad, put};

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
    by: f32,
    /// Whether noise chooses the last tokens of its list.
    races: bool,
    noise: Noise,
    /// What multiplies the adapter's part.
    adapt: f32,
}

/// Eight numbers of a row of int8.
#[inline(always)]
fn from_int8(it: u64) -> [f32; 8] {
    let one = |k: u32| (it >> (8 * k)) as i8 as f32;
    [one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7)]
}

/// Loads a number with a policy for the L2 cache.
#[inline(always)]
fn load_f32(from: &f32, policy: u64) -> f32 {
    let value: f32;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.f32 %0, [%1], %2;",
            out("=f") value, in("l") from as *const f32, in("l") policy, clobber("memory")
        );
    }
    value
}

/// Whether any thread of the block has `mine`. The threads pass a barrier.
#[inline(always)]
fn any_of_block(mine: bool) -> bool {
    let any: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred p, q; setp.ne.b32 p, %1, 0; barrier.cta.red.or.pred q, 0, p; selp.b32 %0, 1, 0, q; }",
            out("=r") any, in("r") mine as u32, clobber("memory")
        );
    }
    any != 0
}

// LLVM unrolls the loops of the functions below, whose counts are constants.

/// Adds eight products to a sum, from the first to the last.
#[inline(always)]
fn dot(sum: f32, a: [f32; 8], b: [f32; 8]) -> f32 {
    let sum = a[3].mul_add(b[3], a[2].mul_add(b[2], a[1].mul_add(b[1], a[0].mul_add(b[0], sum))));
    a[7].mul_add(b[7], a[6].mul_add(b[6], a[5].mul_add(b[5], a[4].mul_add(b[4], sum))))
}

#[inline(always)]
fn of_lane(values: &Lanes, lane: usize) -> [f32; 8] {
    let one = |k: usize| values[k][lane % 32];
    [one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7)]
}

/// `warp_halving_reduce_to_smem` (include/ds41_dspark_int8_head.cuh:1828): adds up the warp's values of `M` drafts at
/// once. Each step halves how many a lane has. Draft `i` ends up in lane `i * 32 / M`.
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

/// The head's matrix: bf16, or int8 with a scale for each row. A row of either has `256 * CHUNKS` numbers.
struct Head<'a> {
    wide: &'a [Quad],
    int8: &'a [u64],
    scales: &'a [f32],
    keep: u64,
}

impl Head<'_> {
    /// Adds the products of part `chunk`, 256 numbers of a row, to the `dots` of `ROWS` rows and `M` embeddings.
    ///
    /// # Safety
    /// Nobody writes `embeddings`.
    #[inline(always)]
    unsafe fn add<const M: usize, const CHUNKS: usize, const INT8: bool, const ROWS: usize, const E: usize>(
        &self, mut dots: [[f32; M]; ROWS], chunk: usize, embeddings: *const SharedArray<Lanes, E>,
        only: &[[f32; 8]; CHUNKS], lane: usize, row: usize,
    ) -> [[f32; M]; ROWS] {
        let mut values = [[0.0f32; 8]; ROWS];
        let mut r = 0;
        while r < ROWS {
            let from = (row + r) * (32 * CHUNKS) + chunk * 32 + lane;
            if INT8 {
                values[r] = from_int8(load_8(&self.int8[from], self.keep));
            } else if from < self.wide.len() {
                values[r] = eight(load_16(&self.wide[from], self.keep));
            }
            r += 1;
        }
        let mut i = 0;
        while i < M {
            let embedding =
                if M == 1 { only[chunk] } else { unsafe { of_lane(&(&*embeddings)[i * CHUNKS + chunk], lane) } };
            let mut r = 0;
            while r < ROWS {
                dots[r][i] = dot(dots[r][i], embedding, values[r]);
                r += 1;
            }
            i += 1;
        }
        dots
    }

    /// `ROWS` rows of the matrix from `row` on, times the embeddings of `drafts` drafts. They go to place `at` and
    /// after it of a draft's `sums`, which begin at `slot` for this warp. A row that isn't there gives 0.
    ///
    /// # Safety
    /// No other warp touches these `sums`, and nobody writes `embeddings`.
    #[inline(always)]
    unsafe fn multiply<
        const M: usize, const CHUNKS: usize, const INT8: bool, const ROWS: usize, const E: usize, const S: usize,
        const W: usize,
    >(
        &self, embeddings: *const SharedArray<Lanes, E>, only: &[[f32; 8]; CHUNKS],
        sums: *mut SharedArray<[f32; W], S>, lane: usize, drafts: usize, slot: usize, row: usize, at: usize,
    ) {
        let mut dots = [[0.0f32; M]; ROWS];
        unsafe {
            dots = self.add::<M, CHUNKS, INT8, ROWS, E>(dots, 0, embeddings, only, lane, row);
            if CHUNKS == 2 {
                dots = self.add::<M, CHUNKS, INT8, ROWS, E>(dots, 1, embeddings, only, lane, row);
            }
        }
        let mut r = 0;
        while r < ROWS {
            if INT8 || (row + r + 1) * (32 * CHUNKS) <= self.wide.len() {
                let mut sum = sum_of_warp(dots[r], lane);
                if INT8 {
                    sum *= load_f32(&self.scales[row + r], self.keep);
                }
                if lane % (32 / M) == 0 && lane / (32 / M) < drafts {
                    unsafe { (&mut *sums)[slot + lane / (32 / M)][at + r] = sum };
                }
            } else if lane < drafts {
                unsafe { (&mut *sums)[slot + lane][at + r] = 0.0 };
            }
            r += 1;
        }
    }
}

/// `dspark_markov_asym_p17f_part_kernel` (include/ds41_dspark_fast_body.cuh:976): the best tokens of the block's share
/// for each draft, and what the share's other tokens weigh. The C++ has a kernel for each `count`, `clean` and `race`.
///
/// The blocks of `best2` have two drafts that go on from the same logits.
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
                previous.len() == drafts, out.len() == drafts * parts, depth < depths, count >= 1, count <= 12,
                clean <= 12, race <= 12, clean + race <= 12, parts <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $name(
                logits: &[f32], previous: &[i32], embedding: &[Quad], head: &[Quad], int8: &[u64], int8_scales: &[f32],
                temperatures: &[f32], seeds: &[u64], positions: &[u64], base_scales: &[f32], scales: &[f32], u: &[Quad],
                h: &[f32], by: &[f32], mut out: DisjointSlice<Found, Grid>, mut mixed: DisjointSlice<f32, Grid>,
                base_scale: f32, scale: f32, drafts: u32, depths: u32, depth: u32, stride: u32, base_depth: u32,
                vocabulary: u32, first_token: u32, parts: u32, count: u32, clean: u32, race: u32,
            ) {
                static mut EMBEDDINGS: SharedArray<Lanes, { $m * $chunks }> = SharedArray::UNINIT;
                // What the head adds, and then the logits. One more number for each keeps the banks apart.
                static mut SUMS: SharedArray<[f32; $wide + 1], { $warps * $m }> = SharedArray::UNINIT;
                static mut LISTS: SharedArray<[Place; PLACES], $m> = SharedArray::UNINIT;
                static mut RESTS: SharedArray<Rest, $m> = SharedArray::UNINIT;
                static mut BESTS: SharedArray<Pick, $warps> = SharedArray::UNINIT;
                static mut WEIGHTS: SharedArray<f32, $warps> = SharedArray::UNINIT;
                static mut MOST: SharedArray<f32, 1> = SharedArray::UNINIT;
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
                let (count, clean, race) = (count as usize, clean as usize, race as usize);

                if thread == 0 {
                    unsafe { ANY[0].store(0, Relaxed) };
                }
                thread::sync_threads();

                if thread < drafts {
                    let i = first + thread;
                    // The two drafts of `best2` belong to one request.
                    let (row, request) = if $m == 2 { (0, 0) } else { (i * stride as usize, i) };
                    let temperature = if temperatures.len() > 0 { temperatures[i] } else { 0.0 };
                    let noise = Noise {
                        by: if warm(temperature) { (1.0 / temperature as f64) as f32 } else { 1.0 },
                        seed: if seeds.len() > 0 { seeds[i] } else { 0 },
                        position: if positions.len() > 0 { positions[i].wrapping_add(depth as u64) } else { 0 },
                    };
                    let draft = Draft {
                        from: (row + base_depth as usize) * vocabulary,
                        to: (i * depths as usize + depth as usize) * vocabulary,
                        base: if base_scales.len() > 0 { base_scales[request] } else { base_scale },
                        scale: if scales.len() > 0 { scales[request] } else { scale },
                        by: inverse(temperature),
                        races: race > 0 && seeds.len() > 0 && positions.len() > 0 && warm(temperature),
                        noise,
                        adapt: if by.len() > 0 { by[i] } else { 0.0 },
                    };
                    unsafe {
                        DRAFTS[thread] = draft;
                        LISTS[thread] = [Place::NONE; PLACES];
                        RESTS[thread] = Rest::none(draft.by);
                    }
                    if draft.adapt != 0.0 {
                        unsafe { ANY[0].fetch_or(1, Relaxed) };
                    }
                }
                let mut at = thread;
                while by.len() > 0 && at < drafts * 16 {
                    unsafe { H[at / 16][at % 16] = h[first * 16 + at] };
                    at += $threads;
                }
                // The embedding of each draft's last token. A token that isn't in the matrix has zeros.
                let mut at = thread;
                while at < $m * $chunks * 32 {
                    let (i, chunk) = (at / (32 * $chunks), at / 32 % $chunks);
                    let mut value = [0.0; 8];
                    if i < drafts {
                        let token = previous[first + i];
                        if token >= 0 && (token as usize) < embedding.len() / (32 * $chunks) {
                            value = eight(embedding[token as usize * (32 * $chunks) + chunk * 32 + lane]);
                        }
                    }
                    each!(K in [0 1 2 3 4 5 6 7] {
                        unsafe { EMBEDDINGS[i * $chunks + chunk][K][lane] = value[K] };
                    });
                    at += $threads;
                }
                thread::sync_threads();

                let mut only = [[0.0f32; 8]; $chunks];
                let mut chunk = 0;
                #[unroll]
                while $m == 1 && chunk < $chunks {
                    only[chunk] = unsafe { of_lane(&EMBEDDINGS[chunk], lane) };
                    chunk += 1;
                }
                let adapts = unsafe { ANY[0].load(Relaxed) } != 0;
                let mut only_h = [0.0f32; 16];
                if $m == 1 && adapts {
                    only_h = unsafe { H[0] };
                }
                let head = Head { wide: head, int8, scales: int8_scales, keep: evict_last() };
                let (keep, once) = (head.keep, evict_first());
                let plain = base_scales.len() == 0 && scales.len() == 0 && base_scale == 1.0 && scale == 1.0;
                // A token's logit for a draft, or -inf if it isn't a number.
                let mix = |i: usize, base: f32, token: usize, markov: f32| {
                    let draft = unsafe { DRAFTS[i] };
                    let mut sum =
                        if plain { base + markov } else { base.mul_add(draft.base, product(markov, draft.scale)) };
                    if adapts && draft.adapt != 0.0 {
                        let row = [load_16(&u[2 * token], keep), load_16(&u[2 * token + 1], keep)];
                        let part = if $m == 1 {
                            sixteen!(eight(row[0]), eight(row[1]), |k| only_h[k])
                        } else {
                            sixteen!(eight(row[0]), eight(row[1]), |k| unsafe { H[i][k] })
                        };
                        sum = draft.adapt.mul_add(tanh(part), sum);
                    }
                    sum
                };

                let tiles = vocabulary.div_ceil($wide);
                let start = part * tiles / parts;
                let last = (part + 1) * tiles / parts;
                let slot = warp * $m;
                let mut wave = start;
                while wave < last {
                    let tile = wave + warp;
                    let begin = tile * $wide;
                    // How many tokens this warp has.
                    let here = if tile < last { (vocabulary - begin).min($wide) } else { 0 };
                    let mut at = 0;
                    while at + 1 < here {
                        unsafe {
                            head.multiply::<$m, $chunks, $int8, 2, _, _, _>(
                                &raw const EMBEDDINGS, &only, &raw mut SUMS, lane, drafts, slot, begin + at, at,
                            );
                        }
                        at += 2;
                    }
                    if at < here {
                        unsafe {
                            head.multiply::<$m, $chunks, $int8, 1, _, _, _>(
                                &raw const EMBEDDINGS, &only, &raw mut SUMS, lane, drafts, slot, begin + at, at,
                            );
                        }
                    }
                    warp::sync_mask(u32::MAX);

                    // The two halves of a warp take a draft each if a tile has 16 tokens.
                    let (half, place) = (lane / $wide, lane % $wide);
                    let token = begin + place;
                    let mut shared = 0.0;
                    if $m == 2 && place < here {
                        shared = load_f32(&logits[unsafe { DRAFTS[0].from } + token], once);
                    }
                    let mut i = half;
                    while i < drafts {
                        let mut logit = NONE;
                        if place < here {
                            let draft = unsafe { DRAFTS[i] };
                            let base = if $m == 2 { shared } else { load_f32(&logits[draft.from + token], once) };
                            let sum = mix(i, base, token, unsafe { SUMS[slot + i][place] });
                            if mixed.len() > 0 {
                                put!(mixed, draft.to + token, sum);
                            }
                            if finite(sum) {
                                logit = sum;
                            }
                        }
                        unsafe { SUMS[slot + i][place] = logit };
                        i += 32 / $wide;
                    }

                    let again = wave > start;
                    if $wide == 32 {
                        // The block finds the best tokens of one draft after another. Each lane has a token of its own,
                        // and the first lanes have those that were on the list before.
                        let mut i = 0;
                        while i < drafts {
                            let draft = unsafe { DRAFTS[i] };
                            let list = unsafe { &raw mut LISTS[i] };
                            let places = if draft.races { clean + race } else { count };
                            let logit = unsafe { SUMS[slot + i][lane] };
                            let of_lane = if logit > NONE { first_token.wrapping_add(token as u32) as i32 } else { -1 };
                            let mut mine = [Pick::new(logit, of_lane), Pick::NONE];
                            if again && warp == 0 && lane < places {
                                mine[1] = unsafe { (*list)[lane] }.pick();
                            }
                            // Without a race the list stays if no token beats its last one.
                            let mut finds = true;
                            if again && !draft.races {
                                finds = any_of_block(mine[0].beats(unsafe { (*list)[count - 1] }.pick()));
                            }
                            if finds {
                                let mut k = 0;
                                while k < if draft.races { clean } else { count } {
                                    let to = unsafe { &raw mut (*list)[k] };
                                    unsafe { take::<false, _, _>(&mut mine, &raw mut BESTS, to, warp, lane) };
                                    k += 1;
                                }
                                if draft.races {
                                    mine = [mine[0].race(draft.noise), mine[1].race(draft.noise)];
                                    while k < places {
                                        let to = unsafe { &raw mut (*list)[k] };
                                        unsafe { take::<true, _, _>(&mut mine, &raw mut BESTS, to, warp, lane) };
                                        k += 1;
                                    }
                                }
                            }

                            // What is on no place now goes to the rest.
                            let counts = [mine[0].token >= 0, finds && mine[1].token >= 0];
                            let mine = [product(mine[0].value, draft.by), product(mine[1].value, draft.by)];
                            let a = if counts[0] { mine[0] } else { NONE };
                            let b = if counts[1] { mine[1] } else { NONE };
                            let most = most_of_warp(a.max(b));
                            if lane == 0 {
                                unsafe { WEIGHTS[warp] = most };
                            }
                            thread::sync_threads();
                            if warp == 0 {
                                let most = most_of_warp(if lane < $warps { unsafe { WEIGHTS[lane] } } else { NONE });
                                if lane == 0 {
                                    unsafe { MOST[0] = most };
                                }
                            }
                            thread::sync_threads();
                            let most = unsafe { MOST[0] };
                            if finite(most) {
                                let mut sum = 0.0;
                                each!(K in [0 1] {
                                    if counts[K] {
                                        let less = mine[K] - most;
                                        if less > -88.0 {
                                            sum += less.exp();
                                        }
                                    }
                                });
                                let sum = warp_sum_down!(sum);
                                if lane == 0 {
                                    unsafe { WEIGHTS[warp] = sum };
                                }
                                thread::sync_threads();
                                if warp == 0 {
                                    let sum = if lane < $warps { unsafe { WEIGHTS[lane] } } else { 0.0 };
                                    let sum = warp_sum_down!(sum);
                                    if lane == 0 {
                                        unsafe { RESTS[i].add(most, sum) };
                                    }
                                }
                                thread::sync_threads();
                            }
                            i += 1;
                        }
                    } else {
                        // Each warp finds the best tokens of one draft among those of all tiles.
                        thread::sync_threads();
                        if warp < drafts {
                            let draft = unsafe { DRAFTS[warp] };
                            let list = unsafe { &raw mut LISTS[warp] };
                            let places = if draft.races { clean + race } else { count };
                            let mut mine = [Pick::NONE; 9];
                            if again && lane < places {
                                mine[0] = unsafe { (*list)[lane] }.pick();
                            }
                            let least = unsafe { (*list)[count - 1] }.pick();
                            let mut beats = !again;
                            each!(K in [0 1 2 3 4 5 6 7] {
                                let (tile, place) = (K * 2 + half, lane % 16);
                                if wave + tile < last {
                                    let logit = unsafe { SUMS[tile * $m + warp][place] };
                                    if logit > NONE {
                                        let token = first_token.wrapping_add(((wave + tile) * 16 + place) as u32);
                                        mine[K + 1] = Pick::new(logit, token as i32);
                                        beats |= mine[K + 1].beats(least);
                                    }
                                }
                            });
                            // All lanes have read the list before the first one writes to it. The vote doesn't say so.
                            warp::sync_mask(u32::MAX);
                            let finds = draft.races || warp::any_sync(u32::MAX, beats);
                            if finds {
                                let mut k = 0;
                                while k < places {
                                    if draft.races && k == clean {
                                        each!(K in [0 1 2 3 4 5 6 7 8] {
                                            mine[K] = mine[K].race(draft.noise);
                                        });
                                    }
                                    let best = if draft.races && k >= clean {
                                        best(&mine).best_of_warp::<true>()
                                    } else {
                                        best(&mine).best_of_warp::<false>()
                                    };
                                    if lane == 0 {
                                        unsafe { (*list)[k] = Place { value: best.value, token: best.token } };
                                    }
                                    remove(&mut mine, best.token);
                                    k += 1;
                                }
                            }

                            // One product for the maximum and the difference, or ptxas fuses the latter. In the
                            // original it doesn't.
                            let mut scaled = [NONE; 9];
                            let mut most = NONE;
                            each!(K in [0 1 2 3 4 5 6 7 8] {
                                scaled[K] = product(mine[K].value, draft.by);
                                if mine[K].token >= 0 && (K > 0 || finds) {
                                    most = most.max(scaled[K]);
                                }
                            });
                            let most = most_of_warp(most);
                            if finite(most) {
                                let mut sum = 0.0;
                                each!(K in [0 1 2 3 4 5 6 7 8] {
                                    if mine[K].token >= 0 && (K > 0 || finds) {
                                        let less = scaled[K] - most;
                                        if less > -88.0 {
                                            sum += less.exp();
                                        }
                                    }
                                });
                                let sum = warp_sum_down!(sum);
                                if lane == 0 {
                                    unsafe { RESTS[warp].add(most, sum) };
                                }
                            }
                        }
                        if wave + $warps < last {
                            thread::sync_threads();
                        }
                    }
                    wave += $warps;
                }
                thread::sync_threads();

                if thread < drafts {
                    let mut it = Found { values: [NONE; PLACES], tokens: [-1; PLACES], rest: unsafe { RESTS[thread] } };
                    let places = if unsafe { DRAFTS[thread].races } { clean + race } else { count };
                    let mut k = 0;
                    #[unroll]
                    while k < PLACES {
                        if k < places {
                            let place = unsafe { LISTS[thread][k] };
                            (it.values[k], it.tokens[k]) = (place.value, place.token);
                        }
                        k += 1;
                    }
                    it.rest.finish();
                    put!(out, (first + thread) * parts + part, it);
                }
            }
        }
    };
}
best!(best1, 1, 32, 32, 1, false, 1024);
best!(best1_int8, 1, 32, 32, 1, true, 1024);
best!(best1_wide, 1, 32, 32, 2, false, 1024);
best!(best1_wide_int8, 1, 32, 32, 2, true, 1024);
best!(best2, 2, 32, 32, 1, false, 1024);
best!(best2_int8, 2, 32, 32, 1, true, 1024);
best!(best4, 4, 32, 32, 1, false, 1024);
best!(best4_int8, 4, 32, 32, 1, true, 1024);
best!(best4_wide, 4, 24, 32, 2, false, 768);
best!(best4_wide_int8, 4, 24, 32, 2, true, 768);
best!(best8, 8, 24, 32, 1, false, 768);
best!(best8_int8, 8, 24, 32, 1, true, 768);
best!(best8_wide, 8, 16, 32, 2, false, 512);
best!(best8_wide_int8, 8, 16, 32, 2, true, 512);
best!(best16, 16, 16, 16, 1, false, 512);
best!(best16_int8, 16, 16, 16, 1, true, 512);
