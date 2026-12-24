//! The head in i8 with a scale for each token: its scans, which bound each token's score, and the exact scores of the
//! tokens that are left.

use crate::bounds::*;
use crate::device::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU64};
use cuda_device::{
    DisjointSlice, SharedArray, SpaceLayout, convert, cuda_module, float, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp, wmma,
};
use ds41_common::{Grid, put};

/// 16 bytes in a row of X, and in a token's row of codes.
const ROW: usize = WIDTH / 8;
const CODES: usize = WIDTH / 16;
/// Tokens of a block, and steps of 128 columns.
const TOKENS: usize = 64;
const STEPS: usize = WIDTH / 128;

/// The sum over a block of 256 lanes in the order of the C++, whose block halves until one is left. The first lane gets
/// it. `$sums` has room for 256.
macro_rules! sum_of_block {
    ($sums:ident, $lane:ident, $sum:expr) => {{
        $sums[$lane] = $sum;
        thread::sync_threads();
        let first = $lane % 32;
        let even = ($sums[first] + $sums[first + 128]) + ($sums[first + 64] + $sums[first + 192]);
        let odd = ($sums[first + 32] + $sums[first + 160]) + ($sums[first + 96] + $sums[first + 224]);
        let mut sum = even + odd;
        sum += warp::shuffle_down_f64(sum, 16);
        sum += warp::shuffle_down_f64(sum, 8);
        sum += warp::shuffle_down_f64(sum, 4);
        sum += warp::shuffle_down_f64(sum, 2);
        sum += warp::shuffle_down_f64(sum, 1);
        sum
    }};
}

pub(crate) use sum_of_block;

#[cuda_module]
pub mod pack_int8 {
    use super::*;

    /// `rt_cert_int8_build_kernel` (16_lm_head.cuh:321): a token's bf16 weights in i8 with one scale, their norm, and
    /// the bound of a logit by the codes. A token with a weight that is not finite gets zeros and infinite bounds.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        weights.len() == scales.len() * width, codes.len() == scales.len() * width, norms.len() == scales.len(),
        bounds.len() == scales.len(), scales.len() <= grid.x,
    ))]
    pub fn pack_int8(
        weights: &[u16], mut codes: DisjointSlice<i8>, mut scales: DisjointSlice<f32>, mut norms: DisjointSlice<f32>,
        mut bounds: DisjointSlice<f32>, width: u32,
    ) {
        static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (token, lane, width) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, width as usize);
        if token >= scales.len() {
            return;
        }
        let row = &weights[token * width..token * width + width];
        // Infinity stands for a weight that is not finite.
        let (mut most, mut sum) = (0.0f32, 0.0f64);
        let mut at = lane;
        while at < width {
            let value = convert::bf16_to_f32(row[at]);
            if finite(value) {
                most = most.max(value.abs());
                sum = (value as f64).mul_add(value as f64, sum);
            } else {
                most = f32::INFINITY;
            }
            at += 256;
        }
        each!(OFF in [16 8 4 2 1] {
            most = most.max(warp::shuffle_xor_f32(most, OFF as u32));
        });
        if lane % 32 == 0 {
            unsafe { MOST[lane / 32] = most };
        }
        let sum = unsafe { sum_of_block!(SUMS, lane, sum) };
        each!(WARP in [0 1 2 3 4 5 6 7] {
            most = most.max(unsafe { MOST[WARP] });
        });
        let sound = finite(most);
        let scale = if sound && most > 0.0 { most / 127.0 } else { 0.0 };
        let by = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut missed = 0.0f64;
        let mut at = lane;
        while at < width {
            if sound {
                let value = convert::bf16_to_f32(row[at]);
                let code = (value * by).round_ties_even().max(-127.0).min(127.0) as i32;
                put!(codes, token * width + at, code as i8);
                let miss = value as f64 - float::mul_rn_f32(code as f32, scale) as f64;
                missed = miss.mul_add(miss, missed);
            } else {
                put!(codes, token * width + at, 0);
            }
            at += 256;
        }
        thread::sync_threads();
        let missed = unsafe { sum_of_block!(SUMS, lane, missed) };
        if lane == 0 {
            let norm = sum.sqrt();
            let bound = norm.mul_add(6.5e-4, missed.sqrt() * 1.001) + 1e-35;
            put!(scales, token, scale);
            put!(norms, token, if sound { next_up_or_inf(norm as f32) } else { f32::INFINITY });
            put!(bounds, token, if sound { next_up_or_inf(bound as f32) } else { f32::INFINITY });
        }
    }
}

/// How a scan gets its tokens' weights. A thread loads up to 32 bytes for a step of 128 columns, in two parts.
pub trait Codes: Copy {
    /// Whether the second part's load comes a barrier later than the first one's.
    const LATE: bool;
    /// Loads a part for a step. A token past the last one is zero.
    fn load(self, part: usize, first: usize, tokens: usize, step: usize, policy: u64) -> [u32; 4];
    /// Unpacks what is in the first or the second 64 columns to a stage of shared memory.
    fn put(self, codes: &[[u32; 4]; 2], half: usize, to: Shared<u128>, stage: usize);
}

/// i8 codes. Eight threads load a token's 128 columns, first of tokens 0 to 31 and then of tokens 32 to 63.
#[derive(Clone, Copy)]
pub struct Bytes<'a>(pub &'a [u128]);

impl Codes for Bytes<'_> {
    const LATE: bool = true;

    #[inline(always)]
    fn load(self, part: usize, first: usize, tokens: usize, step: usize, policy: u64) -> [u32; 4] {
        let thread = thread::threadIdx_x() as usize;
        let token = first + thread / 8 + 32 * part;
        if step < STEPS && thread < 256 && token < tokens {
            load_16(&self.0[token * CODES + step * 8 + thread % 8], policy)
        } else {
            [0; 4]
        }
    }

    #[inline(always)]
    fn put(self, codes: &[[u32; 4]; 2], half: usize, to: Shared<u128>, stage: usize) {
        let thread = thread::threadIdx_x() as usize;
        let column = thread % 8;
        if thread < 256 && column / 4 == half {
            each!(I in [0 1] {
                let row = thread / 8 + 32 * I;
                let [a, b] = of_i8(codes[I]);
                to.set((stage * TOKENS + row) * 8 + (column % 4 * 2 ^ row % 8), a);
                to.set((stage * TOKENS + row) * 8 + (column % 4 * 2 + 1 ^ row % 8), b);
            });
        }
    }
}

/// The scan of 64 tokens. X and the tokens' weights go to shared memory as bf16, 64 columns at a time, and with two
/// stages the threads fill one half while they multiply the other. `ROWS` rows of X have `ROWS` / 16 warps, and the
/// tokens `ACROSS` warps with `TILES` tiles of 8 each.
pub struct Fused<
    'a, C: Codes, const ROWS: usize, const ACROSS: usize, const STAGES: usize, const TILES: usize,
    const THREADS: usize,
> {
    pub x: &'a [u128],
    pub codes: C,
    /// The rows of X, and the first of the block's.
    pub rows: usize,
    pub top: usize,
    /// The tokens, and the first of the block's.
    pub tokens: usize,
    pub first: usize,
    pub of_x: Shared<u128>,
    pub of_codes: Shared<u128>,
    pub policy: u64,
}

impl<
    'a, C: Codes, const ROWS: usize, const ACROSS: usize, const STAGES: usize, const TILES: usize,
    const THREADS: usize,
> Fused<'a, C, ROWS, ACROSS, STAGES, TILES, THREADS> {
    /// # Safety
    /// `board` is where shared memory has room for `STAGES` times 8 `ROWS` + 512 elements.
    #[inline(always)]
    pub unsafe fn new(
        x: &'a [u128], codes: C, rows: usize, top: usize, tokens: usize, first: usize, board: *mut u128,
    ) -> Self {
        let (of_x, of_codes) = unsafe {
            let codes = board.add(STAGES * ROWS * 8);
            (Shared::new(board, STAGES * ROWS * 8), Shared::new(codes, STAGES * TOKENS * 8))
        };
        Self { x, codes, rows, top, tokens, first, of_x, of_codes, policy: evict_first() }
    }

    /// Puts columns 64 `step` to 64 `step` + 63 of X in place. Neighbours in shared memory change with the row, so that
    /// a matrix load meets each bank once.
    #[inline(always)]
    fn put_x(&self, stage: usize, step: usize) {
        each!(TURN in [0 1 2] {
            let at = thread::threadIdx_x() as usize + TURN * THREADS;
            if TURN * THREADS < ROWS * 8 && at < ROWS * 8 {
                let (row, column) = (at / 8, at % 8);
                let words =
                    if self.top + row < self.rows { self.x[(self.top + row) * ROW + step * 8 + column] } else { 0 };
                self.of_x.set((stage * ROWS + row) * 8 + (column ^ row % 8), words);
            }
        });
    }

    /// Loads a part of the tokens' weights for a step.
    #[inline(always)]
    pub fn load(&self, part: usize, step: usize) -> [u32; 4] {
        self.codes.load(part, self.first, self.tokens, step, self.policy)
    }

    /// Puts 64 of the 128 columns of the tokens in place.
    #[inline(always)]
    fn put_codes(&self, stage: usize, codes: &[[u32; 4]; 2], half: usize) {
        self.codes.put(codes, half, self.of_codes, stage);
    }

    /// Adds the products of 64 columns.
    #[inline(always)]
    fn multiply(&self, stage: usize, sums: &mut [[f32; 4]; TILES]) {
        let (warp, lane) = (thread::threadIdx_x() as usize / 32, thread::threadIdx_x() as usize % 32);
        let (down, across) = (warp / ACROSS * 16, warp % ACROSS * (TOKENS / ACROSS));
        if self.top + down >= self.rows {
            return;
        }
        let row = down + lane % 16;
        each!(K in [0 1 2 3] {
            let a = unsafe {
                wmma::ldmatrix_x4(self.of_x.matrix((stage * ROWS + row) * 8 + (K * 2 + lane / 16 ^ row % 8)))
            };
            each!(I in [0 1 2 3] {
                if I < TILES {
                    let token = across + I * 8 + lane % 8;
                    let at = (stage * TOKENS + token) * 8 + (K * 2 + lane / 8 % 2 ^ token % 8);
                    let b = unsafe { wmma::ldmatrix_x2(self.of_codes.matrix(at)) };
                    sums[I] = unsafe { wmma::mma_m16n8k16_f32_bf16(sums[I], a, b) };
                }
            });
        });
    }

    /// All columns, from the first codes on, which are loaded already.
    #[inline(always)]
    pub fn scan(&self, mut codes: [[u32; 4]; 2]) -> [[f32; 4]; TILES] {
        let mut sums = [[0.0f32; 4]; TILES];
        if STAGES == 2 {
            self.put_x(0, 0);
            self.put_codes(0, &codes, 0);
            thread::sync_threads();
        }
        let mut step = 0usize;
        while step < STEPS {
            if STAGES == 2 {
                let mut next = [self.load(0, step + 1), [0; 4]];
                if !C::LATE {
                    next[1] = self.load(1, step + 1);
                }
                self.put_x(1, step * 2 + 1);
                self.put_codes(1, &codes, 1);
                self.multiply(0, &mut sums);
                thread::sync_threads();
                if C::LATE {
                    next[1] = self.load(1, step + 1);
                }
                codes = next;
                if step + 1 < STEPS {
                    self.put_x(0, step * 2 + 2);
                    self.put_codes(0, &codes, 0);
                }
                self.multiply(1, &mut sums);
                thread::sync_threads();
            } else {
                self.put_x(0, step * 2);
                self.put_codes(0, &codes, 0);
                thread::sync_threads();
                let next = self.load(0, step + 1);
                self.multiply(0, &mut sums);
                thread::sync_threads();
                self.put_x(0, step * 2 + 1);
                self.put_codes(0, &codes, 1);
                thread::sync_threads();
                codes = [next, self.load(1, step + 1)];
                self.multiply(0, &mut sums);
                thread::sync_threads();
            }
            step += 1;
        }
        sums
    }

    /// The bounds of the tokens' scores: writes the greatest one that each can have, and raises the rows' lower bounds
    /// and tokens. With `dots` it keeps the sums and takes them for eight times as much, as those of codes without
    /// their low bits. The rows' data and their bests take the place of the last columns.
    #[inline(always)]
    pub fn choose<Space: SpaceLayout>(
        &self, sums: &[[f32; 4]; TILES], tables: Tables, most: &mut DisjointSlice<f32, Space>,
        mut dots: Option<&mut DisjointSlice<f32, Space>>, best: &[DeviceAtomicU64], found: &[DeviceAtomicU64],
    ) {
        let (thread, rows, tokens) = (thread::threadIdx_x() as usize, self.rows, self.tokens);
        let of_rows = unsafe { Shared::new(self.of_x.start() as *mut Row, ROWS) };
        let seen = unsafe { Shared::new(self.of_x.start().add(ROWS * 3) as *mut Seen, ACROSS * ROWS) };
        if thread < rows {
            of_rows.set(thread, tables.row(thread));
        }
        thread::sync_threads();
        let (warp, g, t) = (thread / 32, thread % 32 / 4, thread % 4);
        let (down, across) = (warp / ACROSS * 16, warp % ACROSS);
        let mut bests = [Seen::NOTHING; 2];
        each!(I in [0 1 2 3] {
            if I < TILES {
                each!(E in [0 1] {
                    let token = self.first + across * (TOKENS / ACROSS) + I * 8 + t * 2 + E;
                    if token < tokens {
                        let (scale, bound) = (tables.scales[token], tables.bounds[token]);
                        each!(H in [0 1] {
                            let row = down + g + 8 * H;
                            if row < rows {
                                let mut sum = sums[I][2 * H + E];
                                if let Some(dots) = &mut dots {
                                    if dots.len() > 0 {
                                        put!(dots, row * tokens + token, sum);
                                    }
                                    sum *= 8.0;
                                }
                                let logit = float::mul_rn_f32(sum, scale);
                                let id = tables.first.wrapping_add(token as u32);
                                let (low, high, middle) = of_rows.get(row).bounds::<false>(logit, bound, id);
                                put!(most, row * tokens + token, high);
                                bests[H].add(token, low, middle);
                            }
                        });
                    }
                });
            }
        });
        each!(H in [0 1] {
            bests[H].join_lane(2);
            bests[H].join_lane(1);
            if t == 0 {
                seen.set(across * ROWS + down + g + 8 * H, bests[H]);
            }
        });
        thread::sync_threads();
        if thread < rows {
            let mut it = seen.get(thread);
            each!(W in [1 2 3 4 5 6 7] {
                if W < ACROSS {
                    it.join(seen.get(W * ROWS + thread));
                }
            });
            it.raise(&best[thread], &found[thread]);
        }
    }
}

/// The tokens' scales and bounds, and how the rows choose.
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub scales: &'a [f32],
    pub bounds: &'a [f32],
    pub norms: &'a [f32],
    pub seeds: &'a [u64],
    pub positions: &'a [u64],
    pub temperatures: &'a [f32],
    pub first: u32,
}

impl Tables<'_> {
    #[inline(always)]
    pub fn row(&self, row: usize) -> Row {
        Row::at(row, self.seeds, self.positions, self.temperatures, self.norms[row])
    }
}

/// `p17c_cert_int8_m16_fused_pass1_kernel` and its relatives for more rows: the greatest score that each token can
/// have, for each row of X. It raises the row's lower bound of the best score, and its token to start with.
macro_rules! scan_int8 {
    ($($(#[$early:ident])? $name:ident $how:ident $rows:literal $across:literal $stages:literal $tiles:literal
        $threads:literal $least:literal $size:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $least)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 640 * norms.len(), codes.len() == 320 * scales.len(), bounds.len() == scales.len(),
                most.len() == norms.len() * scales.len(), best.len() == norms.len(), found.len() == norms.len(),
                scales.len() <= 64 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], codes: &[u128], scales: &[f32], bounds: &[f32], norms: &[f32], seeds: &[u64],
                positions: &[u64], temperatures: &[f32], mut most: DisjointSlice<f32>, best: &[DeviceAtomicU64],
                found: &[DeviceAtomicU64], first: u32,
            ) {
                static mut BOARD: SharedArray<u128, $size, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, tokens) = (norms.len(), scales.len());
                let start = thread::blockIdx_x() as usize * TOKENS;
                if start >= tokens {
                    begin!($how);
                    end!($how);
                    return;
                }
                let board = unsafe { &raw mut BOARD[0] };
                let fused = unsafe {
                    let codes = Bytes(codes);
                    Fused::<_, $rows, $across, $stages, $tiles, $threads>::new(x, codes, rows, 0, tokens, start, board)
                };
                let ahead = [fused.load(0, 0), fused.load(1, 0)];
                begin!($how);
                let sums = fused.scan(ahead);

                let tables = Tables { scales, bounds, norms, seeds, positions, temperatures, first };
                fused.choose(&sums, tables, &mut most, None, best, found);
                end!($how);
            }
        }
    )*};
}
scan_int8! {
    scan_int8_16 alone 16 8 2 1 256 3 1280
        "`p17c_cert_int8_m16_fused_pass1_kernel<false>` (ds41_cert_head_tc_cuda.cuh:143)."
    #[programmatic_dependent_launch]
    scan_int8_16_chained chained 16 8 2 1 256 3 1280
        "`p17c_cert_int8_m16_fused_pass1_kernel<true>` (ds41_cert_head_tc_cuda.cuh:143)."
    scan_int8_32 alone 32 4 2 2 256 3 1536 "`p17c_cert_int8_m32_fused_pass1_kernel` (ds41_cert_head_tc_cuda.cuh:397)."
    scan_int8_48 alone 48 4 2 2 384 2 1792
        "`p17c_cert_int8_wide_fused_pass1_kernel<48, 3, 4, 2>` (ds41_cert_head_tc_cuda.cuh:662)."
    scan_int8_64 alone 64 2 2 4 256 3 2048
        "`p17c_cert_int8_wide_fused_pass1_kernel<64, 4, 2, 2>` (ds41_cert_head_tc_cuda.cuh:662)."
    scan_int8_96 alone 96 2 1 4 384 2 1280
        "`p17c_cert_int8_wide_fused_pass1_kernel<96, 6, 2, 1>` (ds41_cert_head_tc_cuda.cuh:662)."
}

/// `p17c_cert_int8_bounds_from_yhat_kernel` (ds41_cert_head_tc_cuda.cuh:953): the same bounds for logits that another
/// kernel left in memory. A row of blocks does a row of X.
macro_rules! bound_logits {
    ($($(#[$early:ident])? $name:ident $how:ident $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                logits.len() == norms.len() * bounds.len(), most.len() == norms.len() * bounds.len(),
                best.len() == norms.len(), found.len() == norms.len(), norms.len() <= grid.y,
            ))]
            pub fn $name(
                logits: &[f32], bounds: &[f32], norms: &[f32], seeds: &[u64], positions: &[u64], temperatures: &[f32],
                mut most: DisjointSlice<f32, Grid>, best: &[DeviceAtomicU64], found: &[DeviceAtomicU64], first: u32,
            ) {
                static mut SEEN: SharedArray<Seen, 8> = SharedArray::UNINIT;
                let _ = launch;
                begin!($how);
                let (row, tokens) = (thread::blockIdx_y() as usize, bounds.len());
                let thread = thread::threadIdx_x() as usize;
                if row < norms.len() {
                    let of = Row::at(row, seeds, positions, temperatures, norms[row]);
                    let mut it = Seen::NOTHING;
                    let mut token = thread::blockIdx_x() as usize * 256 + thread;
                    while token < tokens {
                        let id = first.wrapping_add(token as u32);
                        let (low, high, middle) = of.bounds::<true>(logits[row * tokens + token], bounds[token], id);
                        put!(most, row * tokens + token, high);
                        it.add(token, low, middle);
                        token += thread::gridDim_x() as usize * 256;
                    }
                    each!(OFF in [16 8 4 2 1] {
                        it.join_lane(OFF as u32);
                    });
                    if thread % 32 == 0 {
                        unsafe { SEEN[thread / 32] = it };
                    }
                    thread::sync_threads();
                    if thread == 0 {
                        each!(W in [1 2 3 4 5 6 7] {
                            it.join(unsafe { SEEN[W] });
                        });
                        it.raise(&best[row], &found[row]);
                    }
                }
                end!($how);
            }
        }
    )*};
}
bound_logits! {
    bound_logits alone "`p17c_cert_int8_bounds_from_yhat_kernel<false>` (ds41_cert_head_tc_cuda.cuh:953)."
    #[programmatic_dependent_launch]
    bound_logits_chained chained "`p17c_cert_int8_bounds_from_yhat_kernel<true>` (ds41_cert_head_tc_cuda.cuh:953)."
}

/// No row of X.
pub const NO_ROW: usize = usize::MAX;

/// The exact logits of a token for two rows of X, as `p17c_mma_bf16_exact_row_mlp4` (ds41_cert_head_tc_cuda.cuh:1814)
/// has them: a warp loads 256 weights at a time, with `AHEAD` such loads on their way. Every four lanes have two rows
/// of their own, or `NO_ROW`. `board` has 512 bytes for the warp.
#[inline(always)]
pub fn exact_pair<const AHEAD: usize>(
    x: &[u32], rows: [usize; 2], weights: &[u128], token: usize, board: Shared<u128>,
) -> [f32; 4] {
    const WORDS: usize = WIDTH / 2;
    let lane = thread::threadIdx_x() as usize % 32;
    let (g, t) = (lane / 4, lane % 4);
    let (low, high) = (rows[0] != NO_ROW, rows[1] != NO_ROW);
    let of_low: &[u32; WORDS] = line(x, if low { rows[0] * WORDS } else { 0 });
    let of_high: &[u32; WORDS] = line(x, if high { rows[1] * WORDS } else { 0 });
    let weights: &[u128; ROW] = line(weights, token * ROW);
    let words = unsafe { Shared::new(board.start() as *mut u32, 128) };
    let policy = evict_first();
    let mut ahead = [[0u32; 4]; AHEAD];
    each!(I in [0 1 2 3] {
        if I < AHEAD {
            ahead[I] = load_16(&weights[I * 32 + lane], policy);
        }
    });
    let mut sums = [0.0f32; 4];
    let mut step = 0usize;
    while step < WIDTH / 256 {
        board.set(lane, joined(ahead[0]));
        warp::sync_mask(u32::MAX);
        let next =
            if step + AHEAD < WIDTH / 256 { load_16(&weights[(step + AHEAD) * 32 + lane], policy) } else { [0; 4] };
        each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
            let at = (step * 16 + K) * 8 + t;
            let a = [
                if low { of_low[at] } else { 0 }, if high { of_high[at] } else { 0 },
                if low { of_low[at + 4] } else { 0 }, if high { of_high[at + 4] } else { 0 },
            ];
            let b = if g == 0 { [words.get(K * 8 + t), words.get(K * 8 + 4 + t)] } else { [0; 2] };
            sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
        });
        warp::sync_mask(u32::MAX);
        each!(I in [1 2 3] {
            if I < AHEAD {
                ahead[I - 1] = ahead[I];
            }
        });
        ahead[AHEAD - 1] = next;
        step += 1;
    }
    sums
}

#[cuda_module]
pub mod raise_bounds {
    use super::*;

    /// `rt_cert_int8_seed_rescore_kernel` (16_lm_head.cuh:593): raises each row's lower bound to the exact score of the
    /// token that a scan found.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        x.len() == 2560 * found.len(), best.len() == found.len(), found.len() <= grid.x,
    ))]
    pub fn raise_bounds(
        x: &[u32], weights: &[u128], found: &[u64], seeds: &[u64], positions: &[u64], temperatures: &[f32],
        best: &[DeviceAtomicU64], first: u32,
    ) {
        static mut BOARD: SharedArray<u128, 32, 16> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= found.len() || found[row] == 0 {
            return;
        }
        let token = found[row] as u32 as usize;
        if token >= weights.len() / ROW {
            return;
        }
        let board = unsafe { Shared::new(&raw mut BOARD[0], 32) };
        let rows = [if thread::threadIdx_x() < 4 { row } else { NO_ROW }, NO_ROW];
        let logit = exact_pair::<4>(x, rows, weights, token, board)[0];
        if thread::threadIdx_x() == 0 && finite(logit) {
            let of = Row::at(row, seeds, positions, temperatures, 0.0);
            best[row].fetch_max(ordered(of.score(logit, first.wrapping_add(token as u32))), Relaxed);
        }
    }
}

/// The tokens of a warp: `staged` through shared memory for up to 16 rows, and else `direct` for each 16 rows in turn.
macro_rules! exact_loop {
    (staged, $words:literal, $thread:ident, $warp:ident, $block:ident, $parts:ident, $end:ident, $listed:ident,
        $rows:ident, $x:ident, $weights:ident, $ids:ident, $masks:ident, $first:ident, $take:ident) => {
        static mut BOARD: SharedArray<u128, 256, 16> = SharedArray::UNINIT;
        let board = unsafe { Shared::new((&raw mut BOARD[0]).add($warp * 32), 32) };
        let g = $thread % 32 / 4;
        let mut at = $block * 8 + $warp;
        while at < $end {
            let token = if $listed { $ids[at] as usize } else { at };
            let mask = if $listed { $masks[at] } else { u32::MAX } & ((1u32 << $rows) - 1);
            let of = |row: usize| if mask >> row & 1 != 0 { row } else { NO_ROW };
            let sums = exact_pair::<4>($x, [of(g), of(g + 8)], $weights, token, board);
            if $thread % 4 == 0 {
                let id = $first.wrapping_add(token as u32);
                if mask >> g & 1 != 0 {
                    $take(g, sums[0], id);
                }
                if mask >> (g + 8) & 1 != 0 {
                    $take(g + 8, sums[2], id);
                }
            }
            at += $parts * 8;
        }
    };
    (direct, $words:literal, $thread:ident, $warp:ident, $block:ident, $parts:ident, $end:ident, $listed:ident,
        $rows:ident, $x:ident, $weights:ident, $ids:ident, $masks:ident, $first:ident, $take:ident) => {
        const WORDS: usize = WIDTH / 2;
        let (g, t) = ($thread % 32 / 4, $thread % 4);
        let words = unsafe { core::slice::from_raw_parts($weights.as_ptr() as *const u32, $weights.len() * 4) };
        let mut at = $block * 8 + $warp;
        while at < $end {
            let token = if $listed { $ids[at] as usize } else { at };
            let weights: &[u32; WORDS] = line(words, token * WORDS);
            let id = $first.wrapping_add(token as u32);
            let mut start = 0usize;
            while start < $rows {
                let all = if $rows - start >= 16 { 0xFFFF } else { (1u32 << ($rows - start)) - 1 };
                let mask = if $listed { ($masks[at * $words + start / 64] >> (start % 64)) as u32 & all } else { all };
                if mask != 0 {
                    let (low, high) = (mask >> g & 1 != 0, mask >> (g + 8) & 1 != 0);
                    let of_low: &[u32; WORDS] = line($x, if low { (start + g) * WORDS } else { 0 });
                    let of_high: &[u32; WORDS] = line($x, if high { (start + g + 8) * WORDS } else { 0 });
                    let mut sums = [0.0f32; 4];
                    let mut step = 0usize;
                    while step < WIDTH / 16 {
                        let k = step * 8 + t;
                        let a = [
                            if low { of_low[k] } else { 0 }, if high { of_high[k] } else { 0 },
                            if low { of_low[k + 4] } else { 0 }, if high { of_high[k + 4] } else { 0 },
                        ];
                        let b = if g == 0 { [weights[k], weights[k + 4]] } else { [0; 2] };
                        sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                        step += 1;
                    }
                    if t == 0 && low {
                        $take(start + g, sums[0], id);
                    }
                    if t == 0 && high {
                        $take(start + g + 8, sums[2], id);
                    }
                }
                start += 16;
            }
            at += $parts * 8;
        }
    };
}
/// Exact scores of the tokens of a list, or of all if the list was too short or is empty, and the best for each row
/// that a block saw. Warps take the tokens in turns.
macro_rules! best_exact {
    ($($(#[$early:ident])? $name:ident $how:ident $kind:ident $rows:literal $mask:ty, $words:literal
        $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == 2560 * rows, masks.len() == $words * ids.len(), part_scores.len() == rows * parts,
                part_ids.len() == rows * parts, parts <= grid.x,
            ))]
            pub fn $name(
                x: &[u32], weights: &[u128], ids: &[u32], masks: &[$mask], count: &[u32], seeds: &[u64],
                positions: &[u64], temperatures: &[f32], mut part_scores: DisjointSlice<f64>,
                mut part_ids: DisjointSlice<u32>, rows: u32, parts: u32, first: u32,
            ) {
                static mut SCORES: SharedArray<f64, { 8 * $rows }> = SharedArray::UNINIT;
                static mut IDS: SharedArray<u32, { 8 * $rows }> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<Row, $rows> = SharedArray::UNINIT;
                let _ = launch;
                let (block, rows, parts) = (thread::blockIdx_x() as usize, rows as usize, parts as usize);
                if block >= parts {
                    begin!($how);
                    end!($how);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let scores = unsafe { Shared::new(&raw mut SCORES[0], 8 * $rows) };
                let chosen = unsafe { Shared::new(&raw mut IDS[0], 8 * $rows) };
                let of_rows = unsafe { Shared::new(&raw mut ROWS[0], $rows) };
                let mut row = lane;
                while row < rows {
                    scores.set(warp * $rows + row, -1e300);
                    chosen.set(warp * $rows + row, first);
                    row += 32;
                }
                if thread < rows {
                    of_rows.set(thread, Row::at(thread, seeds, positions, temperatures, 0.0));
                }
                // The rows' data never change while the kernels run, so that this part needs no wait.
                begin!($how);
                thread::sync_threads();

                let count = count[0] as i32;
                let listed = count > 0 && count as usize <= ids.len();
                let end = if listed { count as usize } else { weights.len() / ROW };
                let take = |row: usize, logit: f32, id: u32| {
                    let at = warp * $rows + row;
                    let score = of_rows.get(row).score(logit, id);
                    if !finite(logit)
                        || score > scores.get(at)
                        || (score == scores.get(at) && (id as i32) < chosen.get(at) as i32)
                    {
                        scores.set(at, score);
                        chosen.set(at, id);
                    }
                };
                exact_loop!(
                    $kind, $words, thread, warp, block, parts, end, listed, rows, x, weights, ids, masks, first, take
                );
                thread::sync_threads();
                if thread < rows {
                    let (mut best, mut id) = (scores.get(thread), chosen.get(thread));
                    each!(W in [1 2 3 4 5 6 7] {
                        let (score, other) = (scores.get(W * $rows + thread), chosen.get(W * $rows + thread));
                        if score > best || (score == best && (other as i32) < id as i32) {
                            best = score;
                            id = other;
                        }
                    });
                    put!(part_scores, thread * parts + block, best);
                    put!(part_ids, thread * parts + block, id);
                }
                end!($how);
            }
        }
    )*};
}

best_exact! {
    best_exact_16 alone staged 16 u32, 1 "`rt_cert_int8_rescore_part_kernel<false>` (16_lm_head.cuh:678)."
    #[programmatic_dependent_launch]
    best_exact_16_chained chained staged 16 u32, 1 "`rt_cert_int8_rescore_part_kernel<true>` (16_lm_head.cuh:678)."
    best_exact_64 alone direct 64 u64, 1 "`rt_cert_int8_rescore_part_wide_kernel` (16_lm_head.cuh:984)."
    best_exact_96 alone direct 96 u64, 2 "`rt_cert_int8_rescore_part_m96_kernel` (16_lm_head.cuh:1103)."
}
