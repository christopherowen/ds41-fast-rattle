//! The drafter's head by the target's 4-bit one, which `DS41_DSPARK_HEAD_G16` turns on: a scan of the first plane, the
//! tokens of each row that did best, and their logits by the exact i8 weights. These have seven bits and rare patches
//! for the eighth, see include/ds41_dspark_packed_head.hpp of ds41-fast.

use crate::bounds::finite;
use crate::device::*;
use crate::packed::{Coarse, ROW, Scan};
use cuda_device::atomic::{AtomicOrdering::Relaxed, BlockAtomicU32};
use cuda_device::bf16x2::Bf16x2;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
    thread, warp, wmma,
};
use ds41_common::{Grid, put};

/// The logits of the whole vocabulary by the first plane (supports any TP1–TP4 shard width).
macro_rules! scan_draft {
    ($($name:ident $rows:literal $tiles:literal $words:literal $parts:literal $bytes:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[kernel(launch_context = launch)]
            #[launch_bounds(512, 1)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(
                domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = $bytes,
                requires = (x.len() == 640 * rows, codes.len() * rows == 180 * logits.len())
            )]
            pub fn $name(x: &[u128], codes: &[u128], mut logits: DisjointSlice<f32>, rows: u32) {
                let _ = launch;
                let (lane, rows) = (thread::threadIdx_x() as usize % 32, rows as usize);
                let tokens = codes.len() / 180;
                if rows == 0 || tokens == 0 || tokens * rows != logits.len() {
                    return;
                }
                let mut scan = Scan::<_, $tiles, $words, $parts, 2, 512>::start(Coarse(codes), x, rows, tokens / 8);
                scan.begin();
                while let Some((tile, sums)) = scan.step() {
                    each!(H in [0 1 2 3 4 5 6 7] {
                        let row = lane / 4 + 8 * H;
                        if H < $rows / 8 && row < rows {
                            let token = tile * 8 + lane % 4 * 2;
                            put!(logits, row * tokens + token, sums[H / 2 % $tiles][H % 2 * 2]);
                            put!(logits, row * tokens + token + 1, sums[H / 2 % $tiles][H % 2 * 2 + 1]);
                        }
                    });
                }
                end!(chained);
            }
        }
    )*};
}
scan_draft! {
    scan_draft_8 8 1 2 1 81920 "`g16d_scan_kernel<8>` (16c_dspark_head_g16.cuh:21)."
    scan_draft_16 16 1 4 2 81920 "`g16d_scan_kernel<16>` (16c_dspark_head_g16.cuh:21)."
    scan_draft_32 32 2 4 5 65536 "`g16d_scan_wide_kernel<32>` (16c_dspark_head_g16.cuh:66)."
    scan_draft_48 48 3 4 5 98304 "`g16d_scan_wide_kernel<48>` (16c_dspark_head_g16.cuh:66)."
    scan_draft_64 64 4 4 10 65536 "`g16d_scan_wide_kernel<64>` (16c_dspark_head_g16.cuh:66)."
}

/// Pairs of bf16 values in a row of X.
const PAIRS: usize = ROW * 4;

/// Bins of scores, from the row's best one down.
const BINS: usize = 2048;

/// The bin of a score, `scale` of them to one.
#[inline(always)]
fn bin_of(logit: f32, high: f32, scale: f32) -> usize {
    let bin = (high - logit) * scale;
    if bin < (BINS - 1) as f32 { bin as i32 as usize } else { BINS - 1 }
}

/// Every finite logit of a row that falls to this thread, eight loads at a time.
macro_rules! each_logit {
    ($logits:ident, $base:ident, $tokens:ident, $thread:ident, |$token:ident, $logit:ident| $body:block) => {
        let mut from = $thread;
        while from < $tokens {
            let mut values = [f32::NAN; 8];
            each!(J in [0 1 2 3 4 5 6 7] {
                if from + J * 512 < $tokens {
                    values[J] = $logits[$base + from + J * 512];
                }
            });
            each!(J in [0 1 2 3 4 5 6 7] {
                let ($token, $logit) = (from + J * 512, values[J]);
                if finite($logit) $body
            });
            from += 8 * 512;
        }
    };
}

#[cuda_module]
pub mod choose_likely {
    use super::*;

    /// `g16d_select_kernel` (16c_dspark_head_g16.cuh:158): the tokens in the leading bins of a row's logits, as many
    /// bins as hold `most` tokens together, and then -1. The order depends on the threads.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), requires = (
        ids.len() == most * rows, rows <= grid.x,
    ))]
    pub fn choose_likely(logits: &[f32], mut ids: DisjointSlice<i32>, most: u32, rows: u32) {
        static mut COUNTS: SharedArray<BlockAtomicU32, BINS> = SharedArray::UNINIT;
        static mut HIGH: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut LOW: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut TAKEN: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        static mut CUT: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        begin!(chained);
        let (row, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let (lane, warp, most) = (thread % 32, thread / 32, most as usize);
        if row >= rows as usize {
            return;
        }
        let tokens = logits.len() / rows as usize;
        if tokens == 0 || tokens * rows as usize != logits.len() {
            return;
        }
        let base = row * tokens;
        each!(I in [0 1 2 3] {
            unsafe { COUNTS[thread + I * 512].store(0, Relaxed) };
        });
        if thread == 0 {
            unsafe { TAKEN[0].store(0, Relaxed) };
        }

        let (mut high, mut low) = (f32::NEG_INFINITY, f32::INFINITY);
        each_logit!(logits, base, tokens, thread, |_token, logit| {
            high = high.max(logit);
            low = low.min(logit);
        });
        each!(OFF in [16 8 4 2 1] {
            high = high.max(warp::shuffle_xor_f32(high, OFF as u32));
            low = low.min(warp::shuffle_xor_f32(low, OFF as u32));
        });
        if lane == 0 {
            unsafe {
                HIGH[warp] = high;
                LOW[warp] = low;
            }
        }
        thread::sync_threads();
        each!(W in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
            high = high.max(unsafe { HIGH[W] });
            low = low.min(unsafe { LOW[W] });
        });
        let span = high - low;
        let scale = if span > 0.0 && span <= f32::MAX { BINS as f32 / span } else { 0.0 };

        each_logit!(logits, base, tokens, thread, |_token, logit| {
            unsafe { COUNTS[bin_of(logit, high, scale)].fetch_add(1, Relaxed) };
        });
        thread::sync_threads();
        if warp == 0 {
            let (mut sum, mut cut, mut start) = (0u32, BINS as u32, 0usize);
            while start < BINS {
                let mut upto = unsafe { COUNTS[start + lane].load(Relaxed) };
                each!(OFF in [1 2 4 8 16] {
                    let below = warp::shuffle_up(upto, OFF as u32);
                    if lane >= OFF {
                        upto += below;
                    }
                });
                let over = warp::ballot(sum + upto > most as u32);
                if over != 0 {
                    cut = start as u32 + over.trailing_zeros();
                    break;
                }
                sum += warp::shuffle(upto, 31);
                start += 32;
            }
            if lane == 0 {
                unsafe { CUT[0] = cut };
            }
        }
        thread::sync_threads();

        let cut = unsafe { CUT[0] } as usize;
        each_logit!(logits, base, tokens, thread, |token, logit| {
            if bin_of(logit, high, scale) < cut {
                let place = unsafe { TAKEN[0].fetch_add(1, Relaxed) } as usize;
                assert!(place < most);
                put!(ids, row * most + place, token as i32);
            }
        });
        thread::sync_threads();
        let taken = unsafe { TAKEN[0].load(Relaxed) } as usize;
        let mut at = thread;
        while at < most {
            if at >= taken {
                put!(ids, row * most + at, -1);
            }
            at += 512;
        }
        end!(chained);
    }
}

/// The weights in seven bits. A token has ten tiles of 512, and a lane 16 weights of each: six bits of all in three
/// words of `low`, and the seventh bits in `seventh`. The eighth bit is the same as the seventh, but in the lanes that
/// the tile's mask has: those have a patch each, from the tile's offset on.
#[derive(Clone, Copy)]
struct Packed<'a> {
    tiles: &'a [[u32; 2]],
    low: &'a [u32],
    seventh: &'a [u16],
    patches: &'a [u16],
}

/// Gives each of four nibbles a byte: `spread`.
#[inline(always)]
fn spread(it: u32) -> u32 {
    let it = (it | it << 8) & 0x00FF_00FF;
    (it | it << 4) & 0x0F0F_0F0F
}

impl Packed<'_> {
    /// A lane's 16 weights of a tile as i8: `decode_lane<7>` (ds41_dspark_packed_head.hpp:177).
    #[inline(always)]
    fn weights(&self, tile: usize, mask: u32, offset: u32) -> [u32; 4] {
        let lane = thread::threadIdx_x() as usize % 32;
        let from: &[u32; 65] = line(self.low, tile * 96 + lane);
        let (a, b, c) = (from[0], from[32], from[64]);
        let d = (a & 0xC0C0_C0C0) >> 6 | (b & 0xC0C0_C0C0) >> 4 | (c & 0xC0C0_C0C0) >> 2;
        let plane = spread(self.seventh[tile * 32 + lane] as u32);
        let mut patch = 0;
        if mask >> lane & 1 != 0 {
            let before = (mask & ((1u32 << lane) - 1)).count_ones();
            patch = spread(self.patches[(offset + before) as usize] as u32);
        }
        let mut out = [a & 0x3F3F_3F3F, b & 0x3F3F_3F3F, c & 0x3F3F_3F3F, d];
        each!(I in [0 1 2 3] {
            let it = out[I] | plane << (6 - I) & 0x4040_4040;
            out[I] = (it | (it & 0x4040_4040) << 1) ^ (patch << (7 - I) & 0x8080_8080);
        });
        out
    }
}

#[cuda_module]
pub mod refine_few {
    use super::*;

    /// `g16d_refine_gemv_kernel` (16c_dspark_head_g16.cuh:219), for up to eight rows of X: the logits of a row's chosen
    /// tokens by their i8 weights, with the bits that the head without tensor cores would give. A warp has one token.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 6)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        x.len() == 640 * rows, tiles.len() == 10 * scales.len(), low.len() == 960 * scales.len(),
        seventh.len() == 320 * scales.len(), ids.len() == rows * most, logits.len() == scales.len() * rows,
        most <= 4 * grid.x, rows <= grid.y,
    ))]
    pub fn refine_few(
        x: &[u128], scales: &[f32], tiles: &[[u32; 2]], low: &[u32], seventh: &[u16], patches: &[u16], ids: &[i32],
        mut logits: DisjointSlice<f32, Grid>, most: u32, rows: u32,
    ) {
        let _ = launch;
        begin!(chained);
        let (lane, row) = (thread::threadIdx_x() as usize, thread::blockIdx_y() as usize);
        let place = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
        if row >= rows as usize || place >= most as usize {
            return;
        }
        let id = ids[row * most as usize + place];
        if id < 0 {
            return;
        }
        let id = id as usize;
        let packed = Packed { tiles, low, seventh, patches };
        let x: &[u128; ROW] = line(x, row * ROW);
        let [mask, offset] = packed.tiles[id * 10 + if lane < 10 { lane } else { 0 }];
        let mut sum = 0.0f32;
        let mut tile = 0usize;
        while tile < 10 {
            let (mask, offset) = (warp::shuffle(mask, tile as u32), warp::shuffle(offset, tile as u32));
            let weights = packed.weights(id * 10 + tile, mask, offset);
            each!(I in [0 1] {
                sum += dot_8(floats([weights[2 * I], weights[2 * I + 1]]), x[(tile * 32 + lane) * 2 + I]);
            });
            tile += 1;
        }
        each!(OFF in [16 8 4 2 1] {
            sum += warp::shuffle_down_f32(sum, OFF as u32);
        });
        if lane == 0 {
            put!(logits, row * scales.len() + id, sum * scales[id]);
        }
    }
}

#[cuda_module]
pub mod refine_many {
    use super::*;

    /// `g16d_refine_tc_kernel` (16c_dspark_head_g16.cuh:254), for more than eight rows of X: the same with the bits
    /// of the head with tensor cores. A block has a row and eight tokens. Its first warp multiplies, with the row of X
    /// as the first of 16 of which the others are zero.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 640 * rows, tiles.len() == 10 * scales.len(), low.len() == 960 * scales.len(),
        seventh.len() == 320 * scales.len(), ids.len() == rows * most, logits.len() == scales.len() * rows,
        most <= 8 * grid.x, rows <= grid.y,
    ))]
    pub fn refine_many(
        x: &[u128], scales: &[f32], tiles: &[[u32; 2]], low: &[u32], seventh: &[u16], patches: &[u16], ids: &[i32],
        mut logits: DisjointSlice<f32, Grid>, most: u32, rows: u32,
    ) {
        /// For 32 steps of 16 columns, the first and the second eight, and eight tokens.
        static mut BOARD: SharedArray<u128, 512, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u128, ROW, 16> = SharedArray::UNINIT;
        static mut CHOSEN: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        begin!(chained);
        let (row, thread) = (thread::blockIdx_y() as usize, thread::threadIdx_x() as usize);
        let (lane, warp) = (thread % 32, thread / 32);
        let first = thread::blockIdx_x() as usize * 8;
        if row >= rows as usize || first + 8 > most as usize {
            return;
        }
        let ids: &[i32; 8] = line(ids, row * most as usize + first);
        // The chosen tokens come first.
        if ids[0] < 0 {
            return;
        }
        let board = unsafe { Shared::new(&raw mut BOARD[0], 512) };
        let of_x = unsafe { Shared::new(&raw mut OF_X[0], ROW) };
        let id = ids[warp];
        if lane == 0 {
            unsafe { CHOSEN[warp] = id };
        }
        let mut at = thread;
        while at < ROW {
            of_x.set(at, x[row * ROW + at]);
            at += 256;
        }
        let packed = Packed { tiles, low, seventh, patches };
        let [mask, offset] = if id >= 0 && lane < 10 { packed.tiles[id as usize * 10 + lane] } else { [0; 2] };
        let load = Load { packed, id, mask, offset };
        let mut sums = [0.0f32; 4];
        let mut weights = load.tile(0);
        let x_words = unsafe { Shared::new(of_x.start() as *mut u32, PAIRS) };
        let words = unsafe { Shared::new(board.start() as *mut u32, 2048) };
        let mut tile = 0usize;
        while tile < 10 {
            let [low, high] = of_i8(weights);
            board.set(lane * 16 + warp, low);
            board.set(lane * 16 + 8 + warp, high);
            thread::sync_threads();
            if tile < 9 {
                weights = load.tile(tile + 1);
            }
            if warp == 0 {
                let mut step = 0usize;
                while step < 32 {
                    let at = (tile * 32 + step) * 8 + lane % 4;
                    let a = if lane < 4 { [x_words.get(at), 0, x_words.get(at + 4), 0] } else { [0; 4] };
                    let b = [words.get(step * 64 + lane), words.get(step * 64 + 32 + lane)];
                    sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                    step += 1;
                }
            }
            thread::sync_threads();
            tile += 1;
        }
        if thread < 4 {
            each!(E in [0 1] {
                let id = unsafe { CHOSEN[2 * thread + E] };
                if id >= 0 {
                    put!(logits, row * scales.len() + id as usize, sums[E] * scales[id as usize]);
                }
            });
        }
    }
}

#[cuda_module]
pub mod refine_bf16_few {
    use super::*;

    /// Exact BF16 shortlist refine (`DS41_DSPARK_HEAD_G16=1` + `DS41_DSPARK_HEAD_BF16_REFINE=1`):
    /// computes exact dot products directly against the target LM head `weights.head` for the
    /// `most` tokens chosen per row by `choose_likely`, eliminating the separate `Draft5` +
    /// `SevenBits` draft-head buffers (~502 MiB/rank saved on TP2, ~1004 MiB on TP1).
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 6)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        x.len() == 640 * rows, head.len() == 640 * tokens, ids.len() == rows * most,
        logits.len() == tokens * rows, most <= 4 * grid.x, rows <= grid.y,
    ))]
    pub fn refine_bf16_few(
        x: &[u128], head: &[u128], ids: &[i32], mut logits: DisjointSlice<f32, Grid>,
        most: u32, rows: u32, tokens: u32,
    ) {
        let _ = launch;
        begin!(chained);
        let (lane, row) = (thread::threadIdx_x() as usize, thread::blockIdx_y() as usize);
        let place = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
        let (rows_u, most_u, tokens_u) = (rows as usize, most as usize, tokens as usize);
        if row >= rows_u || place >= most_u {
            return;
        }
        let id = ids[row * most_u + place];
        if id < 0 || id as usize >= tokens_u {
            return;
        }
        let id = id as usize;
        let x_row: &[u128; ROW] = line(x, row * ROW);
        let w_row: &[u128; ROW] = line(head, id * ROW);
        let policy = evict_first();
        let mut sum = 0.0f32;
        let mut k = lane;
        while k < ROW {
            let xv = words(x_row[k]);
            let wv = load_16(&w_row[k], policy);
            each!(J in [0 1 2 3] {
                let (xa, xb) = Bf16x2::from_bits(xv[J]).to_f32_pair();
                let (wa, wb) = Bf16x2::from_bits(wv[J]).to_f32_pair();
                sum = wa.mul_add(xa, wb.mul_add(xb, sum));
            });
            k += 32;
        }
        each!(OFF in [16 8 4 2 1] {
            sum += warp::shuffle_down_f32(sum, OFF as u32);
        });
        if lane == 0 {
            put!(logits, row * tokens_u + id, sum);
        }
    }
}

/// A warp's token and what its first ten lanes know of the tiles. Without a token all weights are zero.
struct Load<'a> {
    packed: Packed<'a>,
    id: i32,
    mask: u32,
    offset: u32,
}

impl Load<'_> {
    #[inline(always)]
    fn tile(&self, tile: usize) -> [u32; 4] {
        let (mask, offset) = (warp::shuffle(self.mask, tile as u32), warp::shuffle(self.offset, tile as u32));
        if self.id < 0 { [0; 4] } else { self.packed.weights(self.id as usize * 10 + tile, mask, offset) }
    }
}

#[cuda_module]
pub mod refine_g16_int8 {
    use super::*;
    use crate::requant;

    /// v0.19.0 G16 refinement from head.weight. Each warp owns one shortlisted token.
    /// The shared head keeps no INT8 table, so recover the scale from exactly that BF16 row.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 640 * rows, head.len() == 640 * tokens, ids.len() == rows * most,
        logits.len() == tokens * rows, most <= 8 * grid.x, rows <= grid.y,
    ))]
    pub fn refine_g16_int8(
        x: &[u128],
        head: &[u128],
        ids: &[i32],
        mut logits: DisjointSlice<f32, Grid>,
        most: u32,
        rows: u32,
        tokens: u32,
    ) {
        static mut BOARD: SharedArray<u128, 512, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u128, ROW, 16> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<f32, 8> = SharedArray::UNINIT;
        let _ = launch;
        begin!(chained);
        let (row, thread) = (thread::blockIdx_y() as usize, thread::threadIdx_x() as usize);
        let (lane, warp) = (thread % 32, thread / 32);
        let (tokens, most) = (tokens as usize, most as usize);
        let first = thread::blockIdx_x() as usize * 8;
        if row >= rows as usize || first >= most {
            return;
        }
        let id_at = |i: usize| {
            if first + i < most {
                ids[row * most + first + i] as usize
            } else {
                tokens
            }
        };
        let id = id_at(warp);
        let mut high = 0;
        if id < tokens {
            let mut at = lane;
            while at < ROW {
                high = high.max(requant::largest(head[id * ROW + at]));
                at += 32;
            }
        }
        let scale = requant::row_scale(warp::redux_sync_max_u32(u32::MAX, high));
        let by = requant::inverse(scale);
        let fetch = |at: usize| {
            if id < tokens {
                requant::codes(head[id * ROW + at], by)
            } else {
                [0; 2]
            }
        };
        if rows <= 8 {
            // g16d_refine_gemv_kernel assigns each lane two adjacent groups of eight in every tile.
            if id >= tokens {
                return;
            }
            let mut sum = 0.0f32;
            let mut at = 2 * lane;
            while at < ROW {
                sum += dot_8(floats(fetch(at)), x[row * ROW + at]);
                sum += dot_8(floats(fetch(at + 1)), x[row * ROW + at + 1]);
                at += 64;
            }
            each!(OFF in [16 8 4 2 1] {
                sum += warp::shuffle_down_f32(sum, OFF as u32);
            });
            if lane == 0 {
                put!(logits, row * tokens + id, sum * scale);
            }
            return;
        }

        // g16d_refine_tc_kernel uses ascending K16 MMA steps for wider batches.
        // A padded token supplies zero weights and participates in every block barrier.
        if lane == 0 {
            unsafe { SCALES[warp] = scale };
        }
        let board = unsafe { Shared::new(&raw mut BOARD[0], 512) };
        let of_x = unsafe { Shared::new(&raw mut OF_X[0], ROW) };
        let mut at = thread;
        while at < ROW {
            of_x.set(at, x[row * ROW + at]);
            at += 256;
        }
        let x_words = unsafe { Shared::new(of_x.start() as *mut u32, PAIRS) };
        let words = unsafe { Shared::new(board.start() as *mut u32, 2048) };
        let mut sums = [0.0f32; 4];
        let mut tile = 0usize;
        while tile < 10 {
            let at = (tile * 32 + lane) * 2;
            let [a, b] = fetch(at);
            let [c, d] = fetch(at + 1);
            let [low, high] = of_i8([a, b, c, d]);
            board.set(lane * 16 + warp, low);
            board.set(lane * 16 + 8 + warp, high);
            thread::sync_threads();
            if warp == 0 {
                let mut step = 0usize;
                while step < 32 {
                    let at = (tile * 32 + step) * 8 + lane % 4;
                    let a = if lane < 4 {
                        [x_words.get(at), 0, x_words.get(at + 4), 0]
                    } else {
                        [0; 4]
                    };
                    let b = [words.get(step * 64 + lane), words.get(step * 64 + 32 + lane)];
                    sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                    step += 1;
                }
            }
            thread::sync_threads();
            tile += 1;
        }
        if thread < 4 {
            each!(E in [0 1] {
                let i = 2 * thread + E;
                let id = id_at(i);
                if id < tokens {
                    let scale = unsafe { SCALES[i] };
                    put!(logits, row * tokens + id, sums[E] * scale);
                }
            });
        }
    }
}
