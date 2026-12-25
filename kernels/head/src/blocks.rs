//! The head that `DS41_PB_CERT_BV` turns on, for the verification of drafted blocks. It keeps the 64 columns with the
//! greatest weights as bf16, and the other 5056 as i8 codes in blocks of 32 with a scale each. Here are its encoder,
//! the split of X, and the pass over all tokens. The paths are those of ds41-fast's include/ds41_pb_cert_bv_cuda.cuh.

use crate::bounds::*;
use crate::device::*;
use crate::int8::{Bytes, Codes, sum_of_block};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicI32};
use cuda_device::bf16x2::Bf16x2;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp,
    wmma,
};
use ds41_common::{Grid, put};

/// Columns that stay exact, and the others.
pub const EXACT: usize = 64;
pub const REST: usize = WIDTH - EXACT;
/// Blocks of 32 columns, and the bytes that a token's scales take.
pub const BLOCKS: usize = REST / 32;
pub const STRIDE: usize = 160;

/// The least f32 above a positive number, or one more: `round_up_f32` (ds41_pb_cert_bv.hpp:108).
#[inline(always)]
fn round_up(x: f64) -> f32 {
    let near = x as f32;
    if !(x.abs() < f64::INFINITY) {
        near
    } else if x <= 0.0 {
        0.0
    } else {
        next_up_or_inf(if (near as f64) < x { next_up_or_inf(near) } else { near })
    }
}

/// How far the logit of a token by its codes can be from the exact one.
#[derive(Clone, Copy)]
pub struct Room(f32);

impl Room {
    /// `compute_logit_eps_f32_up` (ds41_pb_cert_bv.hpp:142) but for its last factor: from the norms of what a token's
    /// codes miss, of its weights, of the row's other columns and of the whole row.
    #[inline(always)]
    pub fn of(missed: f32, weights: f32, rest: f32, whole: f32) -> Self {
        Self(missed.mul_add(rest, float::mul_rn_f32(float::mul_rn_f32(weights, 6.501e-4), whole)) + 1.001e-6)
    }

    #[inline(always)]
    pub fn above(self, logit: f32) -> f32 {
        self.0.mul_add(1.0001, logit)
    }

    #[inline(always)]
    pub fn size(self) -> f32 {
        times(self.0, 1.0001)
    }
}

/// An f32 as an integer in the same order, and back.
#[inline(always)]
pub fn ordered_i32(x: f32) -> i32 {
    let bits = x.to_bits() as i32;
    if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }
}

#[inline(always)]
pub fn of_ordered_i32(it: i32) -> f32 {
    f32::from_bits((if it >= 0 { it } else { it ^ 0x7FFF_FFFF }) as u32)
}

/// The greatest of a block's values, which all lanes get. `$most` has room for eight.
macro_rules! most_of_block {
    ($most:ident, $lane:ident, $value:expr) => {{
        let mut most = $value;
        each!(OFF in [16 8 4 2 1] {
            most = most.max(warp::shuffle_xor_f64(most, OFF as u32));
        });
        if $lane % 32 == 0 {
            $most[$lane / 32] = most;
        }
        thread::sync_threads();
        each!(W in [0 1 2 3 4 5 6 7] {
            most = most.max($most[W]);
        });
        most
    }};
}

#[cuda_module]
pub mod split_head {
    use super::*;

    /// `pb_cert_pack_kernel` (ds41_pb_cert_bv_cuda.cuh:226): splits and encodes a token's weights. The step of a block
    /// is the token's scale times a byte. It keeps the norm of what the codes miss, and that of all weights.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == 5120 * scales.len(), exact_at.len() == 64, rest_at.len() == 5056,
        exact.len() == 64 * scales.len(), codes.len() == 5056 * scales.len(), steps.len() == 160 * scales.len(),
        missed.len() == scales.len(), norms.len() == scales.len(), scales.len() <= grid.x,
    ))]
    pub fn split_head(
        weights: &[u16], exact_at: &[u32], rest_at: &[u32], mut exact: DisjointSlice<u16>, mut codes: DisjointSlice<i8>,
        mut steps: DisjointSlice<u8>, mut scales: DisjointSlice<f32>, mut missed: DisjointSlice<f32>,
        mut norms: DisjointSlice<f32>,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MOST: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (token, lane) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        if token >= scales.len() {
            return;
        }
        let weights: &[u16; WIDTH] = line(weights, token * WIDTH);
        let (mut sum, mut most) = (0.0f64, 0.0f64);
        if lane < EXACT {
            let bits = weights[exact_at[lane] as usize];
            put!(exact, token * EXACT + lane, bits);
            let value = convert::bf16_to_f32(bits) as f64;
            sum = value.mul_add(value, sum);
        }
        let mut at = lane;
        while at < REST {
            let value = convert::bf16_to_f32(weights[rest_at[at] as usize]) as f64;
            sum = value.mul_add(value, sum);
            most = most.max(value.abs());
            at += 256;
        }
        let sum = unsafe { sum_of_block!(SUMS, lane, sum) };
        let most = unsafe { most_of_block!(MOST, lane, most) };
        let scale = if most > 0.0 { (most / (127.0 * 255.0)) as f32 } else { 0.0 };
        let scale = if finite(scale) && scale > 0.0 { scale } else { 0.0 };

        let mut wrong = 0.0f64;
        if lane < STRIDE - BLOCKS {
            put!(steps, token * STRIDE + BLOCKS + lane, 0);
        }
        if lane < BLOCKS {
            let mut values = [0.0f64; 32];
            let mut most = 0.0f64;
            each!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31] {
                values[I] = convert::bf16_to_f32(weights[rest_at[lane * 32 + I] as usize]) as f64;
                most = most.max(values[I].abs());
            });
            let mut step = 0u8;
            if scale > 0.0 && most > 0.0 {
                let whole = (most / (127.0 * scale as f64)).ceil();
                step = if whole <= 1.0 { 1 } else if whole >= 255.0 { 255 } else { whole as u32 as u8 };
            }
            put!(steps, token * STRIDE + lane, step);
            let size = scale as f64 * step as f64;
            let by = if step > 0 && size > 0.0 { 1.0 / size } else { 0.0 };
            each!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31] {
                let code = if step > 0 {
                    (values[I] * by).min(127.0).max(-127.0).round_ties_even() as i32
                } else {
                    0
                };
                put!(codes, token * REST + lane * 32 + I, code as i8);
                // The product is exact, so that the result is the same whether ptxas fuses the two or not.
                let miss = values[I] - times_f64(scale as f64, (step as f32 * code as f32) as f64);
                wrong = miss.mul_add(miss, wrong);
            });
        }
        let wrong = unsafe { sum_of_block!(SUMS, lane, wrong) };
        if lane == 0 {
            put!(scales, token, scale);
            put!(missed, token, round_up(wrong.sqrt().mul_add(1.001, 1e-35)));
            put!(norms, token, round_up(sum.sqrt() * 1.0001));
        }
    }
}

#[cuda_module]
pub mod split_rows {
    use super::*;

    /// `pb_cert_prepare_x_kernel` (ds41_pb_cert_bv_cuda.cuh:366): splits the rows of X as the head is, with the norms
    /// of the other columns and of the whole row. It also clears what the next kernels collect.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 5120 * norms.len(), exact_at.len() == 64, rest_at.len() == 5056,
        exact.len() == 64 * norms.len(), rest.len() == 5056 * norms.len(), rest_norms.len() == norms.len(),
        most.len() == norms.len(), count.len() == 1, taken.len() == norms.len(), known.len() == norms.len() * words,
        norms.len() <= grid.x,
    ))]
    pub fn split_rows(
        x: &[u16], exact_at: &[u32], rest_at: &[u32], mut exact: DisjointSlice<u16>, mut rest: DisjointSlice<u16>,
        mut rest_norms: DisjointSlice<f32>, mut norms: DisjointSlice<f32>, mut most: DisjointSlice<i32>,
        mut count: DisjointSlice<i32>, mut taken: DisjointSlice<i32>, mut known: DisjointSlice<u32>, words: u32,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MORE: SharedArray<f64, 256> = SharedArray::UNINIT;
        let _ = launch;
        let (row, lane) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        if row >= norms.len() {
            return;
        }
        let x: &[u16; WIDTH] = line(x, row * WIDTH);
        let (mut of_exact, mut of_rest) = (0.0f64, 0.0f64);
        if lane < EXACT {
            let bits = x[exact_at[lane] as usize];
            put!(exact, row * EXACT + lane, bits);
            let value = convert::bf16_to_f32(bits) as f64;
            of_exact = value.mul_add(value, of_exact);
        }
        let mut at = lane;
        while at < REST {
            let bits = x[rest_at[at] as usize];
            put!(rest, row * REST + at, bits);
            let value = convert::bf16_to_f32(bits) as f64;
            of_rest = value.mul_add(value, of_rest);
            at += 256;
        }
        let mut at = lane;
        while at < words as usize {
            put!(known, row * words as usize + at, 0);
            at += 256;
        }
        let of_exact = unsafe { sum_of_block!(SUMS, lane, of_exact) };
        let of_rest = unsafe { sum_of_block!(MORE, lane, of_rest) };
        if lane == 0 {
            put!(rest_norms, row, round_up(of_rest.sqrt() * 1.0001));
            put!(norms, row, round_up((of_exact + of_rest).sqrt() * 1.0001));
            put!(most, row, ordered_i32(f32::NEG_INFINITY));
            put!(taken, row, 0);
            if row == 0 {
                put!(count, 0, 0);
            }
        }
    }
}

/// `pb_cert_base_gemv_kernel` (ds41_pb_cert_bv_cuda.cuh:467): the logits by the exact columns and the codes for up to
/// eight rows, and the greatest that a logit of each row can be. A warp has a token.
macro_rules! bound_few {
    ($($name:ident $rows:literal [$($m:literal)*] $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x_exact.len() == 32 * norms.len(), x_rest.len() == 632 * norms.len(),
                exact.len() == 32 * scales.len(), codes.len() == 316 * scales.len(), steps.len() == 160 * scales.len(),
                missed.len() == scales.len(), weights.len() == scales.len(), rest_norms.len() == norms.len(),
                logits.len() == norms.len() * scales.len(), most.len() == norms.len(), scales.len() <= 4 * grid.x,
            ))]
            pub fn $name(
                x_exact: &[u32], x_rest: &[u128], exact: &[u32], codes: &[u128], steps: &[u8], scales: &[f32],
                missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32],
                mut logits: DisjointSlice<f32, Grid>, most: &[DeviceAtomicI32],
            ) {
                static mut MOST: SharedArray<[f32; $rows], 4> = SharedArray::UNINIT;
                let _ = launch;
                let (lane, warp) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
                let (rows, tokens) = (norms.len(), scales.len());
                let token = thread::blockIdx_x() as usize * 4 + warp;
                let mut highest = [f32::NEG_INFINITY; $rows];
                if token < tokens {
                    let policy = evict_first();
                    let (mut by_exact, mut by_codes) = ([0.0f32; $rows], [0.0f32; $rows]);
                    let (a, b) = Bf16x2::from_bits(load_4(&exact[token * 32 + lane], policy)).to_f32_pair();
                    each!(M in [$($m)*] {
                        if M < rows {
                            let (c, d) = Bf16x2::from_bits(x_exact[M * 32 + lane]).to_f32_pair();
                            by_exact[M] = a.mul_add(c, b.mul_add(d, 0.0));
                        }
                    });
                    let codes: &[u128; REST / 16] = line(codes, token * (REST / 16));
                    let steps: &[u8; STRIDE] = line(steps, token * STRIDE);
                    let (mut it, mut step) = (load_16(&codes[lane], policy), steps[lane / 2]);
                    let mut at = lane;
                    while at < REST / 16 {
                        let (mut next, mut next_step) = ([0; 4], 0);
                        if at + 32 < REST / 16 {
                            next = load_16(&codes[at + 32], policy);
                            next_step = steps[(at + 32) / 2];
                        }
                        each!(H in [0 1] {
                            let mut eight = floats([it[2 * H], it[2 * H + 1]]);
                            each!(I in [0 1 2 3 4 5 6 7] {
                                eight[I] = float::mul_rn_f32(eight[I], step as f32);
                            });
                            each!(M in [$($m)*] {
                                if M < rows {
                                    by_codes[M] += dot_8(eight, x_rest[M * (REST / 8) + at * 2 + H]);
                                }
                            });
                        });
                        (it, step) = (next, next_step);
                        at += 32;
                    }
                    each!(M in [$($m)*] {
                        if M < rows {
                            each!(OFF in [16 8 4 2 1] {
                                by_exact[M] += warp::shuffle_down_f32(by_exact[M], OFF as u32);
                                by_codes[M] += warp::shuffle_down_f32(by_codes[M], OFF as u32);
                            });
                            if lane == 0 {
                                let logit = by_codes[M].mul_add(scales[token], by_exact[M]);
                                put!(logits, M * tokens + token, logit);
                                let room = Room::of(missed[token], weights[token], rest_norms[M], norms[M]);
                                highest[M] = if finite(logit) { room.above(logit) } else { f32::INFINITY };
                            }
                        }
                    });
                }
                if lane == 0 {
                    unsafe { MOST[warp] = highest };
                }
                thread::sync_threads();
                let row = warp * 32 + lane;
                if row < rows {
                    let mut it = unsafe { MOST[0][row] };
                    each!(W in [1 2 3] {
                        it = it.max(unsafe { MOST[W][row] });
                    });
                    if finite(it) {
                        most[row].fetch_max(ordered_i32(it), Relaxed);
                    }
                }
            }
        }
    )*};
}
bound_few! {
    bound_few_1 1 [0] "`pb_cert_base_gemv_kernel<1, true>` (ds41_pb_cert_bv_cuda.cuh:467)."
    bound_few_4 4 [0 1 2 3] "`pb_cert_base_gemv_kernel<4, false>` (ds41_pb_cert_bv_cuda.cuh:467)."
    bound_few_6 6 [0 1 2 3 4 5] "`pb_cert_base_gemv_kernel<6, true>` (ds41_pb_cert_bv_cuda.cuh:467)."
    bound_few_8 8 [0 1 2 3 4 5 6 7] "`pb_cert_base_gemv_kernel<8, false>` (ds41_pb_cert_bv_cuda.cuh:467)."
}

/// Tokens of a block of `bound_many`.
const TOKENS: usize = 64;

/// The products of 64 tokens and up to `ROWS` rows. The threads fill one half of shared memory while they multiply the
/// other. `ROWS` rows have `ROWS` / 16 warps, and the tokens `ACROSS` warps with `TILES` tiles of 8 each.
struct Pass<'a, const ROWS: usize, const ACROSS: usize, const TILES: usize, const THREADS: usize> {
    codes: Bytes<'a>,
    steps: &'a [u8],
    /// The rows of X.
    rows: usize,
    /// The tokens, and the first of the block's.
    tokens: usize,
    first: usize,
    of_x: Shared<u128>,
    of_tokens: Shared<u128>,
    of_steps: Shared<f32>,
    policy: u64,
}

impl<const ROWS: usize, const ACROSS: usize, const TILES: usize, const THREADS: usize>
    Pass<'_, ROWS, ACROSS, TILES, THREADS>
{
    /// Puts 64 columns of X in place, which has `width` times 8 of them. Neighbours in shared memory change with the
    /// row, so that a matrix load meets each bank once.
    #[inline(always)]
    fn put_x(&self, stage: usize, x: &[u128], width: usize, step: usize) {
        each!(TURN in [0 1] {
            let at = thread::threadIdx_x() as usize + TURN * THREADS;
            if TURN * THREADS < ROWS * 8 && at < ROWS * 8 {
                let (row, column) = (at / 8, at % 8);
                let it = if row < self.rows { x[row * width + step * 8 + column] } else { 0 };
                self.of_x.set((stage * ROWS + row) * 8 + (column ^ row % 8), it);
            }
        });
    }

    /// Puts the exact columns of the tokens in place.
    #[inline(always)]
    fn put_exact(&self, exact: &[u128]) {
        each!(TURN in [0 1] {
            let at = thread::threadIdx_x() as usize + TURN * THREADS;
            if at < TOKENS * 8 {
                let (row, column) = (at / 8, at % 8);
                let token = self.first + row;
                let it =
                    if token < self.tokens { load_16(&exact[token * 8 + column], self.policy) } else { [0; 4] };
                self.of_tokens.set(row * 8 + (column ^ row % 8), joined(it));
            }
        });
    }

    /// Loads 16 codes of 128 columns, of tokens 0 to 31 or 32 to 63.
    #[inline(always)]
    fn load(&self, part: usize, step: usize) -> [u32; 4] {
        let thread = thread::threadIdx_x() as usize;
        let (token, column) = (self.first + thread / 8 + 32 * part, step * 8 + thread % 8);
        if thread < 256 && token < self.tokens && column < REST / 16 {
            load_16(&self.codes.0[token * (REST / 16) + column], self.policy)
        } else {
            [0; 4]
        }
    }

    /// Puts 64 of the 128 columns in place, as bf16, and the bytes that scale each 32.
    #[inline(always)]
    fn put_codes(&self, stage: usize, codes: &[[u32; 4]; 2], step: usize, half: usize) {
        self.codes.put(codes, half, self.of_tokens, stage);
        let thread = thread::threadIdx_x() as usize;
        if thread < 256 && thread % 8 < 2 {
            each!(I in [0 1] {
                let row = thread / 8 + 32 * I;
                let (token, block) = (self.first + row, step * 4 + half * 2 + thread % 8);
                let it = if token < self.tokens { self.steps[token * STRIDE + block] as f32 } else { 0.0 };
                self.of_steps.set((stage * TOKENS + row) * 2 + thread % 8, it);
            });
        }
    }

    /// Adds the products of 16 columns, for one tile of tokens.
    #[inline(always)]
    fn multiply(&self, stage: usize, step: usize, tile: usize, a: [u32; 4], sums: [f32; 4]) -> [f32; 4] {
        let thread = thread::threadIdx_x() as usize;
        let (across, lane) = (thread / 32 % ACROSS * (TOKENS / ACROSS), thread % 32);
        let token = across + tile * 8 + lane % 8;
        let at = (stage * TOKENS + token) * 8 + (step * 2 + lane / 8 % 2 ^ token % 8);
        unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, wmma::ldmatrix_x2(self.of_tokens.matrix(at))) }
    }

    /// The warp's rows of X in 16 columns.
    #[inline(always)]
    fn rows_of_x(&self, stage: usize, step: usize) -> [u32; 4] {
        let lane = thread::threadIdx_x() as usize % 32;
        let row = Self::down() + lane % 16;
        unsafe { wmma::ldmatrix_x4(self.of_x.matrix((stage * ROWS + row) * 8 + (step * 2 + lane / 16 ^ row % 8))) }
    }

    /// The first row of the warp's.
    #[inline(always)]
    fn down() -> usize {
        thread::threadIdx_x() as usize / 32 / ACROSS * 16
    }

    /// Adds the products of 64 columns by the codes, each 32 times their scale.
    #[inline(always)]
    fn add(&self, stage: usize, sums: &mut [[f32; 4]; TILES]) {
        if Self::down() >= self.rows {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        each!(HALF in [0 1] {
            let a = [self.rows_of_x(stage, 2 * HALF), self.rows_of_x(stage, 2 * HALF + 1)];
            each!(I in [0 1 2 3] {
                if I < TILES {
                    let token = thread / 32 % ACROSS * (TOKENS / ACROSS) + I * 8 + thread % 4 * 2;
                    let mut by = [0.0f32; 2];
                    each!(E in [0 1] {
                        by[E] = self.of_steps.get((stage * TOKENS + token + E) * 2 + HALF);
                    });
                    let part = self.multiply(stage, 2 * HALF, I, a[0], [0.0; 4]);
                    let part = self.multiply(stage, 2 * HALF + 1, I, a[1], part);
                    each!(E in [0 1 2 3] {
                        sums[I][E] = part[E].mul_add(by[E % 2], sums[I][E]);
                    });
                }
            });
        });
    }

    /// The sums over the exact columns and over the others, which still lack the tokens' scales.
    #[inline(always)]
    fn run(&self, x_exact: &[u128], x_rest: &[u128], exact: &[u128]) -> [[[f32; 4]; TILES]; 2] {
        let mut by_exact = [[0.0f32; 4]; TILES];
        self.put_x(0, x_exact, EXACT / 8, 0);
        self.put_exact(exact);
        thread::sync_threads();
        if Self::down() < self.rows {
            each!(K in [0 1 2 3] {
                let a = self.rows_of_x(0, K);
                each!(I in [0 1 2 3] {
                    if I < TILES {
                        by_exact[I] = self.multiply(0, K, I, a, by_exact[I]);
                    }
                });
            });
        }
        thread::sync_threads();

        let mut by_codes = [[0.0f32; 4]; TILES];
        let mut codes = [self.load(0, 0), self.load(1, 0)];
        self.put_x(0, x_rest, REST / 8, 0);
        self.put_codes(0, &codes, 0, 0);
        thread::sync_threads();
        let mut step = 0usize;
        // The last 64 columns are half a step.
        while step < REST / 128 {
            let next = self.load(0, step + 1);
            self.put_x(1, x_rest, REST / 8, 2 * step + 1);
            self.put_codes(1, &codes, step, 1);
            self.add(0, &mut by_codes);
            thread::sync_threads();
            codes = [next, self.load(1, step + 1)];
            step += 1;
            self.put_x(0, x_rest, REST / 8, 2 * step);
            self.put_codes(0, &codes, step, 0);
            self.add(1, &mut by_codes);
            thread::sync_threads();
        }
        self.add(0, &mut by_codes);
        [by_exact, by_codes]
    }
}

/// `pb_cert_base_mma_kernel` (ds41_pb_cert_bv_cuda.cuh:625): the same as `bound_few` for more rows, with tensor cores.
/// A logit that is not finite doesn't count here for the greatest one.
macro_rules! bound_many {
    ($($name:ident $rows:literal $across:literal $tiles:literal $threads:literal $least:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $least)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                x_exact.len() == 8 * norms.len(), x_rest.len() == 632 * norms.len(),
                exact.len() == 8 * scales.len(), codes.len() == 316 * scales.len(), steps.len() == 160 * scales.len(),
                missed.len() == scales.len(), weights.len() == scales.len(), rest_norms.len() == norms.len(),
                logits.len() == norms.len() * scales.len(), most.len() == norms.len(), scales.len() <= 64 * grid.x,
            ))]
            pub fn $name(
                x_exact: &[u128], x_rest: &[u128], exact: &[u128], codes: &[u128], steps: &[u8], scales: &[f32],
                missed: &[f32], weights: &[f32], rest_norms: &[f32], norms: &[f32], mut logits: DisjointSlice<f32>,
                most: &[DeviceAtomicI32],
            ) {
                static mut OF_X: SharedArray<u128, { 2 * $rows * 8 }, 16> = SharedArray::UNINIT;
                static mut OF_TOKENS: SharedArray<u128, { 2 * TOKENS * 8 }, 16> = SharedArray::UNINIT;
                static mut OF_STEPS: SharedArray<f32, { 2 * TOKENS * 2 }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, tokens) = (norms.len(), scales.len());
                let first = thread::blockIdx_x() as usize * TOKENS;
                if first >= tokens {
                    return;
                }
                let pass = Pass::<$rows, $across, $tiles, $threads> {
                    codes: Bytes(codes),
                    steps,
                    rows,
                    tokens,
                    first,
                    of_x: unsafe { Shared::new(&raw mut OF_X[0], 2 * $rows * 8) },
                    of_tokens: unsafe { Shared::new(&raw mut OF_TOKENS[0], 2 * TOKENS * 8) },
                    of_steps: unsafe { Shared::new(&raw mut OF_STEPS[0], 2 * TOKENS * 2) },
                    policy: evict_first(),
                };
                let [by_exact, by_codes] = pass.run(x_exact, x_rest, exact);

                let thread = thread::threadIdx_x() as usize;
                let (warp, g, t) = (thread / 32, thread % 32 / 4, thread % 4);
                let down = warp / $across * 16;
                if down >= rows {
                    return;
                }
                let mut highest = [f32::NEG_INFINITY; 2];
                each!(I in [0 1 2 3] {
                    if I < $tiles {
                        each!(E in [0 1] {
                            let token = first + warp % $across * (TOKENS / $across) + I * 8 + t * 2 + E;
                            if token < tokens {
                                let (scale, missed, weights) = (scales[token], missed[token], weights[token]);
                                each!(H in [0 1] {
                                    let row = down + g + 8 * H;
                                    if row < rows {
                                        let logit = by_codes[I][2 * H + E].mul_add(scale, by_exact[I][2 * H + E]);
                                        put!(logits, row * tokens + token, logit);
                                        let room = Room::of(missed, weights, rest_norms[row], norms[row]);
                                        highest[H] = highest[H].max(room.above(logit));
                                    }
                                });
                            }
                        });
                    }
                });
                each!(H in [0 1] {
                    let mut it = highest[H];
                    it = it.max(warp::shuffle_xor_f32(it, 1));
                    it = it.max(warp::shuffle_xor_f32(it, 2));
                    let row = down + g + 8 * H;
                    if t == 0 && row < rows && finite(it) {
                        most[row].fetch_max(ordered_i32(it), Relaxed);
                    }
                });
            }
        }
    )*};
}
bound_many! {
    bound_many_16 16 8 1 256 3 "`pb_cert_base_mma_kernel<16, 64, 1, 8>` (ds41_pb_cert_bv_cuda.cuh:625)."
    bound_many_32 32 4 2 256 3 "`pb_cert_base_mma_kernel<32, 64, 2, 4>` (ds41_pb_cert_bv_cuda.cuh:625)."
    bound_many_48 48 4 2 384 2 "`pb_cert_base_mma_kernel<48, 64, 3, 4>` (ds41_pb_cert_bv_cuda.cuh:625)."
    bound_many_64 64 2 4 256 3 "`pb_cert_base_mma_kernel<64, 64, 4, 2>` (ds41_pb_cert_bv_cuda.cuh:625)."
}
