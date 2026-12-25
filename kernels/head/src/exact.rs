//! Exact logits, in the arithmetic of the dense head, for the few tokens that need them.

use crate::bounds::*;
use crate::device::*;
use crate::packed::{ROW, place_of_x};
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, verify, warp, wmma,
};
use ds41_common::put;

/// How many tokens a row starts with, and the score that stands for none.
const SEEDS: usize = 8;
const NONE: f64 = -1e300;

/// A score and its token.
type Scored = (f64, i32);

/// Of two equal scores the lower token wins.
#[inline(always)]
fn better(a: Scored, b: Scored) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// Shared memory for one scored token of each warp.
#[derive(Clone, Copy)]
struct Bests {
    scores: Shared<f64>,
    ids: Shared<i32>,
}

/// One turn of the search for the best of `count` tokens that is worse than `last`, by 256 threads: `next_best`
/// (16b_lm_head_g16.cuh:352). `$load` gives the token of a place.
macro_rules! next_best {
    ($count:expr, $last:expr, $bests:ident, |$at:ident| $load:expr) => {{
        let (count, last, thread) = ($count, $last, thread::threadIdx_x() as usize);
        let mut best: Scored = (NONE, i32::MAX);
        let mut $at = thread;
        while $at < count {
            let it: Scored = $load;
            if it.0 > NONE && better(last, it) && better(it, best) {
                best = it;
            }
            $at += 256;
        }
        each!(TURN in [16 8 4 2 1] {
            let other = (
                warp::shuffle_xor_f64(best.0, TURN as u32), warp::shuffle_xor(best.1 as u32, TURN as u32) as i32,
            );
            if better(other, best) {
                best = other;
            }
        });
        if thread % 32 == 0 {
            $bests.scores.set(thread / 32, best.0);
            $bests.ids.set(thread / 32, best.1);
        }
        thread::sync_threads();
        each!(WARP in [0 1 2 3 4 5 6 7] {
            let other = ($bests.scores.get(WARP), $bests.ids.get(WARP));
            if better(other, best) {
                best = other;
            }
        });
        thread::sync_threads();
        best
    }};
}

/// The shared memory of `exact_rows`: a part of eight rows of the head, a part of X as the MMA wants it, the eight
/// tokens, below zero for none, and what the kernels keep beside them.
#[derive(Clone, Copy)]
struct Board {
    head: Shared<u128>,
    x: Shared<u32>,
    ids: Shared<i32>,
    masks: Shared<u64>,
    scores: Shared<f64>,
    bests: Bests,
}

impl Board {
    /// `ExactSmem` (16b_lm_head_g16.cuh:339), in no more bytes than the C++ has.
    #[inline(always)]
    fn of(tiles: usize) -> Self {
        let steps = if tiles == 1 { 80 } else { 40 };
        let start = DynamicSharedArray::<u8, 16>::get_raw();
        let (x, rest) = (steps * 256, steps * 256 + steps * tiles * 512);
        unsafe {
            Self {
                head: Shared::new(start as *mut u128, steps * 16),
                x: Shared::new(start.add(x) as *mut u32, steps * tiles * 128),
                masks: Shared::new(start.add(rest) as *mut u64, 8),
                scores: Shared::new(start.add(rest + 64) as *mut f64, 8),
                bests: Bests {
                    scores: Shared::new(start.add(rest + 128) as *mut f64, 8),
                    ids: Shared::new(start.add(rest + 192) as *mut i32, 8),
                },
                ids: Shared::new(start.add(rest + 224) as *mut i32, 8),
            }
        }
    }

    /// Exact products of `rows` rows of X from `first` on and the board's eight tokens, by 256 threads: `exact_rows`
    /// (16b_lm_head_g16.cuh:378). Warp j of `TILES` takes the rows from 16 j on. Its steps go up the columns from zero
    /// as in the dense head, so the sums have the same bits. Every other thread only moves data: the head is one part
    /// ahead, and so is X if it has one tile. A lane gets rows g and g + 8 of its tile and tokens 2 t and 2 t + 1.
    #[inline(always)]
    fn exact_rows<const TILES: usize>(self, x: &[u128], first: usize, rows: usize, head: &[u128]) -> [f32; 4] {
        let steps = if TILES == 1 { 80 } else { 40 };
        let per_row = 2 * steps;
        let (parts, words_of_head) = (ROW / per_row, 8 * per_row);
        let turns = if TILES == 1 { 1 } else { (16 * TILES * per_row).div_ceil(1280) };
        let thread = thread::threadIdx_x() as usize;
        let policy = evict_first();
        let mut of_head = [[0u32; 4]; 5];
        let mut of_x = [0u128; 10];

        /// Loads a part of the eight tokens' rows, and of X from the place `$base` on.
        macro_rules! fetch {
            (head $part:expr) => {
                each!(Q in [0 1 2 3 4] {
                    let at = Q * 256 + thread;
                    if at < words_of_head {
                        let id = self.ids.get(at / per_row);
                        of_head[Q] = if id < 0 {
                            [0; 4]
                        } else {
                            load_16(&head[id as usize * ROW + $part * per_row + at % per_row], policy)
                        };
                    }
                });
            };
            (x $part:expr, $base:expr) => {
                each!(Q in [0 1 2 3 4 5 6 7 8 9] {
                    let at = ($base + Q) * 256 + thread;
                    if (Q < 5 || TILES == 1) && at / per_row < rows {
                        of_x[Q] = x[(first + at / per_row) * ROW + $part * per_row + at % per_row];
                    }
                });
            };
        }
        /// Puts what `fetch!` loaded where the MMA reads it.
        macro_rules! store {
            (head) => {
                each!(Q in [0 1 2 3 4] {
                    let at = Q * 256 + thread;
                    if at < words_of_head {
                        let [a, b, c, d] = of_head[Q];
                        let it = a as u128 | (b as u128) << 32 | (c as u128) << 64 | (d as u128) << 96;
                        self.head.set(at % per_row * 8 + at / per_row, it);
                    }
                });
            };
            (x $base:expr) => {
                each!(Q in [0 1 2 3 4 5 6 7 8 9] {
                    let at = ($base + Q) * 256 + thread;
                    let (row, k) = (at / per_row, at % per_row);
                    if (Q < 5 || TILES == 1) && row < rows {
                        let to = place_of_x(4, row % 16, k / 2 * TILES + row / 16, k % 2);
                        let [a, b, c, d] = words(of_x[Q]);
                        self.x.set(to, a);
                        self.x.set(to + 4, b);
                        self.x.set(to + 8, c);
                        self.x.set(to + 12, d);
                    }
                });
            };
        }

        fetch!(head 0);
        if TILES == 1 {
            fetch!(x 0, 0);
        }
        let mut sums = [0.0f32; 4];
        let mut part = 0usize;
        while part < parts {
            store!(head);
            if TILES == 1 {
                store!(x 0);
            }
            if part + 1 < parts {
                fetch!(head part + 1);
                if TILES == 1 {
                    fetch!(x part + 1, 0);
                }
            }
            if TILES > 1 {
                let mut turn = 0usize;
                while turn < turns {
                    fetch!(x part, turn * 5);
                    store!(x turn * 5);
                    turn += 1;
                }
            }
            thread::sync_threads();
            if thread < 32 * TILES {
                let (tile, lane) = (thread / 32, thread % 32);
                let of_head = unsafe { Shared::new(self.head.start() as *mut u32, steps * 64) };
                let mut step = 0usize;
                while step < steps {
                    let a = words(self.x.get_as(((step * TILES + tile) * 32 + lane) * 4));
                    let b = [of_head.get(step * 64 + lane), of_head.get(step * 64 + 32 + lane)];
                    sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                    step += 1;
                }
            }
            thread::sync_threads();
            part += 1;
        }
        sums
    }
}

#[cuda_module]
pub mod seed_rows {
    use super::*;

    /// `g16_seed_kernel` (16b_lm_head_g16.cuh:441): the exact scores of a row's eight best tokens of a scan. The one at
    /// `top`, counted from 1, is a lower bound for the row's score of that rank, and goes to the other ranks as an f32.
    /// With `top` 0 the bound is open. `all` gets the eight scores, if it isn't empty.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 61696, requires = (
        x.len() == 640 * norms.len(), found.len() == norms.len() * count, seeds.len() == norms.len(),
        positions.len() == norms.len(), temperatures.len() == norms.len(), best.len() == norms.len(),
        sent.len() == norms.len(), norms.len() <= grid.x,
    ))]
    pub fn seed_rows(
        x: &[u128], head: &[u128], norms: &[f32], seeds: &[u64], positions: &[u64], temperatures: &[f32], found: &[u64],
        mut best: DisjointSlice<u64>, mut sent: DisjointSlice<f32>, mut all: DisjointSlice<f64>, count: u32, top: u32,
        first: u32,
    ) {
        let _ = launch;
        let board = Board::of(1);
        begin!(chained);
        let (row, thread, count) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, count as usize);
        let bests = board.bests;
        let mut last: Scored = (f64::INFINITY, -1);
        let mut turn = 0usize;
        while turn < SEEDS {
            last = next_best!(count, last, bests, |at| {
                let key = found[row * count + at];
                if key == 0 { (NONE, i32::MAX) } else { ((key >> 32) as u32 as f64, key as i32) }
            });
            if thread == 0 {
                board.ids.set(turn, if last.0 > NONE { last.1 } else { -1 });
            }
            turn += 1;
        }
        thread::sync_threads();
        let logits = board.exact_rows::<1>(x, row, 1, head);
        if thread < 4 {
            let of = Row::of(seeds[row], positions[row], temperatures[row], norms[row]);
            each!(E in [0 1] {
                let id = board.ids.get(2 * thread + E);
                let id_of_all = first.wrapping_add(id as u32);
                let score = if id < 0 || !finite(logits[E]) { NONE } else { of.score(logits[E], id_of_all) };
                board.scores.set(2 * thread + E, score);
            });
        }
        thread::sync_threads();
        if thread == 0 {
            let scores = board.scores;
            let mut i = 1usize;
            while i < SEEDS {
                let mut j = i;
                while j > 0 && scores.get(j) > scores.get(j - 1) {
                    let score = scores.get(j);
                    scores.set(j, scores.get(j - 1));
                    scores.set(j - 1, score);
                    j -= 1;
                }
                i += 1;
            }
            let own = if top > 0 { scores.get(top as usize - 1) } else { NONE };
            put!(best, row, ordered(own));
            // `wire_threshold`: an f32 that is no more than the bound.
            let most = f32::MAX as f64;
            let least = if own > most { f32::MAX } else { f32_below(own) };
            put!(sent, row, if !(own >= -most) { f32::NEG_INFINITY } else { least });
            if all.len() > 0 {
                let mut i = 0usize;
                while i < SEEDS {
                    put!(all, row * SEEDS + i, scores.get(i));
                    i += 1;
                }
            }
        }
        end!(chained);
    }
}

/// Takes a rank's bound, if it is greater.
macro_rules! or_theirs {
    ($most:ident, $theirs:expr) => {
        let theirs = $theirs as f64;
        if theirs > $most {
            $most = theirs;
        }
    };
}

/// `g16_merge_kernel` (16b_lm_head_g16.cuh:487): raises each row's bound to the greatest that a rank sent. A row has a
/// thread.
macro_rules! join_bounds {
    ($($name:ident $threads:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[programmatic_dependent_launch]
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                gathered.len() == 4 * best.len(),
            ))]
            #[verify(no_oob_idx(gathered, best), disjoint_writes(best), uniform_barriers)]
            pub fn $name(gathered: &[f32], best: &mut [u64]) {
                let _ = launch;
                begin!(chained);
                let row = thread::threadIdx_x() as usize;
                if thread::blockIdx_x() == 0 && row < best.len() {
                    let own = best[row];
                    let mut most = f64::from_bits(if own >> 63 != 0 { own ^ 1 << 63 } else { !own });
                    or_theirs!(most, gathered[row]);
                    or_theirs!(most, gathered[best.len() + row]);
                    or_theirs!(most, gathered[2 * best.len() + row]);
                    or_theirs!(most, gathered[3 * best.len() + row]);
                    let bits = most.to_bits();
                    best[row] = if bits >> 63 != 0 { !bits } else { bits ^ 1 << 63 };
                }
                end!(chained);
            }
        }
    )*};
}
join_bounds! {
    join_bounds_16 16 "`g16_merge_kernel` (16b_lm_head_g16.cuh:487) for up to 16 rows."
    join_bounds_64 64 "`g16_merge_kernel` (16b_lm_head_g16.cuh:487) for up to 64 rows."
}

/// `g16_exact_kernel` (16b_lm_head_g16.cuh:498): the exact score of each token of a list for each row of X that needs
/// it. The scores of a token are together, with room for `$room` rows, and one that no row needs is -1e300.
macro_rules! score_list {
    ($($name:ident $tiles:literal $room:literal $mask:ty, $bytes:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[programmatic_dependent_launch]
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = $bytes, requires = (
                x.len() == 640 * norms.len(), seeds.len() == norms.len(), positions.len() == norms.len(),
                temperatures.len() == norms.len(), masks.len() == ids.len(),
            ))]
            pub fn $name(
                x: &[u128], head: &[u128], norms: &[f32], seeds: &[u64], positions: &[u64], temperatures: &[f32],
                ids: &[u32], masks: &[$mask], count: &[u32], mut scores: DisjointSlice<f64>, first: u32,
            ) {
                let _ = launch;
                let board = Board::of($tiles);
                begin!(chained);
                let (thread, rows, count) = (thread::threadIdx_x() as usize, norms.len(), count[0] as usize);
                let (g, t, tile) = (thread % 32 / 4, thread % 4, thread / 32);
                let mut start = thread::blockIdx_x() as usize * 8;
                while start < count {
                    if thread < 8 {
                        let inside = start + thread < count;
                        board.ids.set(thread, if inside { ids[start + thread] as i32 } else { -1 });
                        board.masks.set(thread, if inside { masks[start + thread] as u64 } else { 0 });
                    }
                    thread::sync_threads();
                    let logits = board.exact_rows::<$tiles>(x, 0, rows, head);
                    if thread < 32 * $tiles {
                        each!(H in [0 1] {
                            let m = tile * 16 + g + 8 * H;
                            if m < rows {
                                let row = Row::of(seeds[m], positions[m], temperatures[m], norms[m]);
                                each!(E in [0 1] {
                                    let column = 2 * t + E;
                                    let id = board.ids.get(column);
                                    if id >= 0 {
                                        let needs = board.masks.get(column) >> m & 1 != 0;
                                        let logit = logits[2 * H + E];
                                        let score =
                                            if needs { row.score(logit, first.wrapping_add(id as u32)) } else { NONE };
                                        put!(scores, (start + column) * $room + m, score);
                                    }
                                });
                            }
                        });
                    }
                    thread::sync_threads();
                    start += thread::gridDim_x() as usize * 8;
                }
                end!(chained);
            }
        }
    )*};
}
score_list! {
    score_list_16 1 16 u32, 61696 "`g16_exact_kernel<16>` (16b_lm_head_g16.cuh:498)."
    score_list_32 2 64 u64, 51456 "`g16_exact_kernel<32>` (16b_lm_head_g16.cuh:498)."
    score_list_48 3 64 u64, 71936 "`g16_exact_kernel<48>` (16b_lm_head_g16.cuh:498)."
    score_list_64 4 64 u64, 92416 "`g16_exact_kernel<64>` (16b_lm_head_g16.cuh:498)."
}

#[cuda_module]
pub mod best_of_list {
    use super::*;

    /// `g16_final_kernel` (16b_lm_head_g16.cuh:539): the `top` best tokens of a list for each row, `stride` places to a
    /// row. `room` is 16 for `g16_final_kernel<16>` and 64 for `<64>`. A row whose tokens all lost to those of other
    /// ranks gets -1e300, and one that breaks the certificate an infinity, which is reported if there is where to.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        out_ids.len() == out_scores.len(), top <= stride, norms.len() <= grid.x,
    ))]
    pub fn best_of_list(
        scores: &[f64], ids: &[u32], count: &[u32], norms: &[f32], mut out_scores: DisjointSlice<f64>,
        mut out_ids: DisjointSlice<i32>, reported: &[SystemAtomicU32], top: u32, stride: u32, room: u32, first: i32,
    ) {
        static mut SCORES: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut IDS: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        begin!(chained);
        let bests =
            unsafe { Bests { scores: Shared::new(&raw mut SCORES[0], 8), ids: Shared::new(&raw mut IDS[0], 8) } };
        let (row, count) = (thread::blockIdx_x() as usize, count[0] as usize);
        let norm_ok = norm_sound(norms[row]);
        let mut last: Scored = (f64::INFINITY, -1);
        let mut turn = 0usize;
        while turn < top as usize {
            last = next_best!(count, last, bests, |at| {
                (scores[at * room as usize + row], first.wrapping_add(ids[at] as i32))
            });
            if thread::threadIdx_x() == 0 {
                let none = !(last.0 > NONE);
                let ok = norm_ok && (none || (last.0 > -1e299 && last.0 < 1e300));
                put!(out_scores, row * stride as usize + turn, if ok { last.0 } else { f64::INFINITY });
                put!(out_ids, row * stride as usize + turn, if none { first } else { last.1 });
                if !ok && reported.len() > 0 {
                    reported[0].store(row as u32 + 1, Relaxed);
                }
            }
            turn += 1;
        }
        end!(chained);
    }
}
