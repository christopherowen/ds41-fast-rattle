//! The head in two planes of 4-bit codes, whose scans give each token's logit with a bound for its error.
//!
//! Sixteen weights share a scale, and a code is a sign and one of eight levels. The first plane has the weights and the
//! second one what the first leaves of them. See include/ds41_lmhead_g16.hpp of ds41-fast.

use crate::bounds::*;
use crate::device::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::bf16x2::Bf16x2;
use cuda_device::prmt::prmt;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp, wmma,
};
use ds41_common::put;

/// This rank's default TP4 token count (quarter shard; `scan_*` derive `bounds.len()` dynamically for TP1–TP4).
pub const TOKENS: usize = 32320;
/// 16 bytes in a row of X.
pub const ROW: usize = WIDTH / 8;
/// Steps of 256 columns in a row.
const STEPS: usize = WIDTH / 256;
/// 16 bytes in a tile of 8 tokens of the first plane, and in a token's row of the second.
const TILE: usize = 1440;
const REST: usize = 180;

/// The bf16 bits of the least scale, 2^-32.
const SCALE: u32 = 0x2F80;

/// Two bf16 values of a scale's code.
#[inline(always)]
fn scale_pair(code: u32) -> u32 {
    code * 0x0010_0010 + SCALE * 0x0001_0001
}

/// Eight weights as four pairs of bf16 values, without their scales: `unpack_word`.
#[inline(always)]
fn unpack(word: u32) -> [u32; 4] {
    let low = word & 0x7777_7777;
    let high = low >> 16;
    let (a, b) = (prmt(0xE0A0_4080, 0x9060_3010, low), prmt(0x4040_403F, 0x4141_4141, low));
    let (c, d) = (prmt(0xE0A0_4080, 0x9060_3010, high), prmt(0x4040_403F, 0x4141_4141, high));
    [
        prmt(a, b, 0x5140) | word << 12 & 0x8000_8000,
        prmt(a, b, 0x7362) | word << 8 & 0x8000_8000,
        prmt(c, d, 0x5140) | word << 4 & 0x8000_8000,
        prmt(c, d, 0x7362) | word & 0x8000_8000,
    ]
}

#[inline(always)]
fn times(a: u32, b: u32) -> u32 {
    Bf16x2::from_bits(a).mul(Bf16x2::from_bits(b)).to_bits()
}

/// Where an MMA reads the pair `half` of a row of X in shared memory: the first of the 4 lanes' places for `row` of 16
/// in one step of a tile. With 8 rows a lane has two words, and else four.
#[inline(always)]
pub fn place_of_x(words: usize, row: usize, step: usize, half: usize) -> usize {
    (step * 32 + row % 8 * 4) * words + half * (words / 2) + row / 8
}

/// A lane's part of 256 columns by 8 rows of the head: the scales and two times 128 columns of codes.
type Chunk = [[u32; 4]; 3];

/// A plane of codes, whose groups of 8 rows a warp takes one at a time.
pub trait Plane: Copy {
    /// Where the group's rows start for a lane's column of the product.
    fn open(self, group: usize, column: usize) -> usize;
    /// The scales and the two parts of the codes of a step.
    fn places(self, start: usize, step: usize, column: usize, t: usize) -> [usize; 3];
    fn codes(&self) -> &[u128];
}

/// The first plane, whose groups are 8 tokens in a row.
#[derive(Clone, Copy)]
pub struct Coarse<'a>(pub &'a [u128]);

impl Plane for Coarse<'_> {
    #[inline(always)]
    fn open(self, group: usize, _: usize) -> usize {
        group * TILE
    }
    #[inline(always)]
    fn places(self, start: usize, step: usize, column: usize, t: usize) -> [usize; 3] {
        let codes = start + step * 72 + 8 + column * 4 + t;
        [start + step * 72 + column, codes, codes + 32]
    }
    #[inline(always)]
    fn codes(&self) -> &[u128] {
        self.0
    }
}

/// The second plane, whose groups are 8 of the `count` tokens of a list.
#[derive(Clone, Copy)]
pub struct Rest<'a> {
    pub codes: &'a [u128],
    pub ids: &'a [u32],
    pub count: usize,
}

impl Plane for Rest<'_> {
    #[inline(always)]
    fn open(self, group: usize, column: usize) -> usize {
        let at = group * 8 + column;
        self.ids[if at < self.count { at } else { self.count - 1 }] as usize * REST
    }
    #[inline(always)]
    fn places(self, start: usize, step: usize, _: usize, t: usize) -> [usize; 3] {
        let codes = start + 20 + step * 8 + t;
        [start + step, codes, codes + 4]
    }
    #[inline(always)]
    fn codes(&self) -> &[u128] {
        self.codes
    }
}

/// The next chunk that a warp loads.
struct Next {
    group: usize,
    step: usize,
    start: usize,
}

impl Next {
    #[inline(always)]
    fn load<P: Plane>(&mut self, chunk: &mut Chunk, plane: P, groups: usize, stride: usize, lane: usize, policy: u64) {
        let (column, t) = (lane / 4, lane % 4);
        if self.group < groups {
            let [a, b, c] = plane.places(self.start, self.step, column, t);
            let codes = plane.codes();
            *chunk = [load_16(&codes[a], policy), load_16(&codes[b], policy), load_16(&codes[c], policy)];
        }
        self.step += 1;
        if self.step == STEPS {
            self.step = 0;
            self.group += stride;
            if self.group < groups {
                self.start = plane.open(self.group, column);
            }
        }
    }
}

/// Multiplies 16 rows of X for each tile by a chunk's 8 rows of the head, 16 columns at a time.
#[inline(always)]
fn multiply<const TILES: usize, const WORDS: usize>(
    chunk: &Chunk, x: Shared<u32>, at: usize, sums: &mut [[f32; 4]; TILES],
) {
    each!(W in [0 1 2 3 4 5 6 7] {
        let pairs = unpack(chunk[1 + W / 4][W % 4]);
        let scales = chunk[0][W / 2];
        each!(E in [0 1] {
            const STEP: usize = 2 * W + E;
            let scale = scale_pair(scales >> (8 * (STEP % 4)) & 0xFF);
            let b = [times(pairs[2 * E], scale), times(pairs[2 * E + 1], scale)];
            each!(J in [0 1 2 3] {
                if J < TILES {
                    let from = at + (STEP * TILES + J) * 32 * WORDS;
                    let a = if WORDS == 2 {
                        let pair: u64 = x.get_as(from);
                        [pair as u32, 0, (pair >> 32) as u32, 0]
                    } else {
                        words(x.get_as(from))
                    };
                    sums[J] = unsafe { wmma::mma_m16n8k16_f32_bf16(sums[J], a, b) };
                }
            });
        });
    });
}

/// A walk over a plane. Every warp takes its own groups of 8 rows of the head, with `DEPTH` chunks on their way. X is
/// in shared memory as the MMA wants it, one of `PARTS` of its columns at a time.
pub struct Scan<
    'a, P: Plane, const TILES: usize, const WORDS: usize, const PARTS: usize, const DEPTH: usize, const THREADS: usize,
> {
    plane: P,
    x: &'a [u128],
    rows: usize,
    groups: usize,
    shared: Shared<u32>,
    policy: u64,
    stride: usize,
    /// The group that this warp takes next, and that of the block's first warp.
    group: usize,
    first: usize,
    next: Next,
    ahead: [Chunk; DEPTH],
}

impl<'a, P: Plane, const TILES: usize, const WORDS: usize, const PARTS: usize, const DEPTH: usize, const THREADS: usize>
    Scan<'a, P, TILES, WORDS, PARTS, DEPTH, THREADS>
{
    /// Loads the first chunks. The weights never change, so that in a `chained` kernel this may go before the end of
    /// the last kernel. `begin` then has to follow.
    #[inline(always)]
    pub fn start(plane: P, x: &'a [u128], rows: usize, groups: usize) -> Self {
        let shared = unsafe {
            Shared::new(DynamicSharedArray::<u32, 16>::get(), STEPS / PARTS * 512 * TILES * WORDS)
        };
        let thread = thread::threadIdx_x() as usize;
        let (block, blocks) = (thread::blockIdx_x() as usize, thread::gridDim_x() as usize);
        let group = thread / 32 * blocks + block;
        let mut it = Self {
            plane, x, rows, groups, shared, policy: evict_first(), stride: THREADS / 32 * blocks, group, first: block,
            next: Next { group, step: 0, start: if group < groups { plane.open(group, thread % 32 / 4) } else { 0 } },
            ahead: [[[0; 4]; 3]; DEPTH],
        };
        each!(I in [0 1 2 3 4] {
            if I < DEPTH {
                it.next.load(&mut it.ahead[I], plane, groups, it.stride, thread % 32, it.policy);
            }
        });
        it
    }

    #[inline(always)]
    fn load_x(&self, part: usize) {
        let per_row = ROW / PARTS;
        let end = self.rows * per_row;
        let mut from = thread::threadIdx_x() as usize;
        while from < end {
            let mut values = [0u128; 4];
            each!(B in [0 1 2 3] {
                let at = from + B * THREADS;
                if at < end {
                    values[B] = self.x[at / per_row * ROW + part * per_row + at % per_row];
                }
            });
            each!(B in [0 1 2 3] {
                let at = from + B * THREADS;
                if at < end {
                    let (row, k) = (at / per_row, at % per_row);
                    let to = place_of_x(WORDS, row % 16, k / 2 * TILES + row / 16, k % 2);
                    let [a, b, c, d] = words(values[B]);
                    self.shared.set(to, a);
                    self.shared.set(to + WORDS, b);
                    self.shared.set(to + 2 * WORDS, c);
                    self.shared.set(to + 3 * WORDS, d);
                }
            });
            from += 4 * THREADS;
        }
    }

    /// Puts the first part of X in its place.
    #[inline(always)]
    pub fn begin(&self) {
        self.load_x(0);
        thread::sync_threads();
    }

    /// The warp's next group and the products of its rows. The warps of a block have to go on until each has no more,
    /// because they change the part of X together.
    #[inline(always)]
    pub fn step(&mut self) -> Option<(usize, [[f32; 4]; TILES])> {
        let lane = thread::threadIdx_x() as usize % 32;
        while self.first < self.groups {
            let group = self.group;
            let active = group < self.groups;
            if PARTS == 1 && !active {
                break;
            }
            let mut sums = [[0.0f32; 4]; TILES];
            let mut part = 0usize;
            while part < PARTS {
                if PARTS > 1 && (self.first >= self.stride || part > 0) {
                    thread::sync_threads();
                    self.load_x(part);
                    thread::sync_threads();
                }
                if active {
                    let mut chunk = 0usize;
                    while chunk < STEPS / PARTS {
                        each!(I in [0 1 2 3 4] {
                            if I < DEPTH {
                                let at = ((chunk + I) * 512 * TILES + lane) * WORDS;
                                multiply::<TILES, WORDS>(&self.ahead[I], self.shared, at, &mut sums);
                                let chunk = &mut self.ahead[I];
                                self.next.load(chunk, self.plane, self.groups, self.stride, lane, self.policy);
                            }
                        });
                        chunk += DEPTH;
                    }
                }
                part += 1;
            }
            self.first += self.stride;
            self.group += self.stride;
            if active {
                return Some((group, sums));
            }
        }
        None
    }
}

/// `g16_stage1_kernel` (16b_lm_head_g16.cuh:215): each token's logit by the first plane and the greatest score that it
/// can have, for each row of X, and the best token of each warp as a start for the exact ones.
macro_rules! scan_all {
    ($($name:ident $rows:literal $tiles:literal $words:literal $parts:literal $threads:literal $depth:literal
        $bytes:literal $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[programmatic_dependent_launch]
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 1)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(
                domain = 1, coordinates = u32, block = ($threads, 1, 1), dynamic_shared = $bytes,
                requires = (
                    x.len() == 640 * norms.len(), logits.len() == bounds.len() * norms.len(),
                    most.len() == bounds.len() * norms.len(), seeds.len() == norms.len(), positions.len() == norms.len(),
                    temperatures.len() == norms.len(),
                )
            )]
            pub fn $name(
                x: &[u128], codes: &[u128], bounds: &[f32], norms: &[f32], seeds: &[u64], positions: &[u64],
                temperatures: &[f32], mut logits: DisjointSlice<f32>, mut most: DisjointSlice<f32>,
                mut best: DisjointSlice<u64>, first: u32,
            ) {
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (g, t, rows, tokens) = (thread % 32 / 4, thread % 4, norms.len(), bounds.len());
                let mut found = [0u64; $rows / 8];
                let mut scan =
                    Scan::<_, $tiles, $words, $parts, $depth, $threads>::start(Coarse(codes), x, rows, tokens / 8);
                begin!(chained);
                scan.begin();
                while let Some((tile, sums)) = scan.step() {
                    each!(H in [0 1 2 3 4 5 6 7] {
                        let m = g + 8 * H;
                        if H < $rows / 8 && m < rows {
                            let row = Row::of(seeds[m], positions[m], temperatures[m], norms[m]);
                            each!(E in [0 1] {
                                let token = tile * 8 + 2 * t + E;
                                let logit = sums[H / 2 % $tiles][2 * (H % 2) + E];
                                let (_, high, between) = row.bounds::<true>(logit, bounds[token], first + token as u32);
                                put!(logits, m * tokens + token, logit);
                                put!(most, m * tokens + token, high);
                                let key = (ordered_f32(between) as u64) << 32 | token as u64;
                                if key > found[H % ($rows / 8)] {
                                    found[H % ($rows / 8)] = key;
                                }
                            });
                        }
                    });
                }
                let blocks = thread::gridDim_x() as usize;
                let warp = thread / 32 * blocks + thread::blockIdx_x() as usize;
                each!(H in [0 1 2 3 4 5 6 7] {
                    if H < $rows / 8 {
                        let mut it = found[H % ($rows / 8)];
                        it = it.max(warp::shuffle_xor_u64(it, 1));
                        it = it.max(warp::shuffle_xor_u64(it, 2));
                        if t == 0 && g + 8 * H < rows {
                            put!(best, (g + 8 * H) * ($threads / 32 * blocks) + warp, it);
                        }
                    }
                });
                end!(chained);
            }
        }
    )*};
}
scan_all! {
    scan_8_16w 8 1 2 1 512 2 81920 "`g16_stage1_kernel<8, 16, 2>` (16b_lm_head_g16.cuh:215)."
    scan_8_24w 8 1 2 1 768 2 81920 "`g16_stage1_kernel<8, 24, 2>` (16b_lm_head_g16.cuh:215)."
    scan_8_8w 8 1 2 1 256 5 81920 "`g16_stage1_kernel<8, 8, 5>` (16b_lm_head_g16.cuh:215)."
    scan_16_16w 16 1 4 2 512 2 81920 "`g16_stage1_kernel<16, 16, 2>` (16b_lm_head_g16.cuh:215)."
    scan_16_24w 16 1 4 2 768 2 81920 "`g16_stage1_kernel<16, 24, 2>` (16b_lm_head_g16.cuh:215)."
    scan_16_8w 16 1 4 2 256 5 81920 "`g16_stage1_kernel<16, 8, 5>` (16b_lm_head_g16.cuh:215)."
    scan_32 32 2 4 5 512 2 65536 "`g16_stage1_kernel<32, 16, 2>` (16b_lm_head_g16.cuh:215)."
    scan_48 48 3 4 10 512 2 49152 "`g16_stage1_kernel<48, 16, 2>` (16b_lm_head_g16.cuh:215)."
    scan_64 64 4 4 10 512 2 65536 "`g16_stage1_kernel<64, 16, 2>` (16b_lm_head_g16.cuh:215)."
}

/// The rows of X that still need a lane's two tokens: in one word for 16 rows, and else in two.
macro_rules! kept {
    (u32 none) => { 0u32 };
    (u64 none) => { [0u64; 2] };
    (u32 $kept:ident add $row:expr, $e:expr) => { $kept |= 1 << ($row + 16 * $e) };
    (u64 $kept:ident add $row:expr, $e:expr) => { $kept[$e] |= 1 << $row };
    (u32 $kept:ident join $off:literal) => { $kept |= warp::shuffle_xor($kept, $off) };
    (u64 $kept:ident join $off:literal) => {
        $kept[0] |= warp::shuffle_xor_u64($kept[0], $off);
        $kept[1] |= warp::shuffle_xor_u64($kept[1], $off);
    };
    (u32 $kept:ident of $e:expr) => { $kept >> (16 * $e) & 0xFFFF };
    (u64 $kept:ident of $e:expr) => { $kept[$e] };
}

/// `g16_stage2_kernel` (16b_lm_head_g16.cuh:269): adds the second plane to the logits of the tokens that the first one
/// leaves, and lists those that can still win. `count` has the number of the first list, and `kept_count` of this one.
macro_rules! scan_rests {
    ($($name:ident $rows:literal $tiles:literal $words:literal $parts:literal $mask:ident $bytes:literal
        $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[programmatic_dependent_launch]
            #[kernel(launch_context = launch)]
            #[launch_bounds(512, 1)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = $bytes, requires = (
                x.len() == 640 * norms.len(), logits.len() == bounds.len() * norms.len(), best.len() == norms.len(),
                seeds.len() == norms.len(), positions.len() == norms.len(), temperatures.len() == norms.len(),
            ))]
            pub fn $name(
                x: &[u128], codes: &[u128], bounds: &[f32], norms: &[f32], seeds: &[u64], positions: &[u64],
                temperatures: &[f32], logits: &[f32], best: &[u64], ids: &[u32], masks: &[$mask], count: &[u32],
                kept_count: &[DeviceAtomicU32], mut kept_ids: DisjointSlice<u32>, mut kept_masks: DisjointSlice<$mask>,
                mut finer: DisjointSlice<f32>, first: u32,
            ) {
                let _ = launch;
                begin!(chained);
                let lane = thread::threadIdx_x() as usize % 32;
                let (g, t, rows, tokens, count) = (lane / 4, lane % 4, norms.len(), bounds.len(), count[0] as usize);
                let rest = Rest { codes, ids, count };
                let mut scan = Scan::<_, $tiles, $words, $parts, 2, 512>::start(rest, x, rows, (count + 7) / 8);
                scan.begin();
                while let Some((group, sums)) = scan.step() {
                    let mut kept = kept!($mask none);
                    each!(H in [0 1 2 3 4 5 6 7] {
                        let m = g + 8 * H;
                        if H < $rows / 8 && m < rows {
                            let row = Row::of(seeds[m], positions[m], temperatures[m], norms[m]);
                            let bound = f32_below(of_ordered(best[m]));
                            each!(E in [0 1] {
                                let at = group * 8 + 2 * t + E;
                                if at < count && masks[at] >> m & 1 != 0 {
                                    let token = ids[at] as usize;
                                    let logit = logits[m * tokens + token] + sums[H / 2 % $tiles][2 * (H % 2) + E];
                                    let (_, high, _) = row.bounds::<true>(logit, bounds[token], first + token as u32);
                                    if high >= bound {
                                        kept!($mask kept add m, E);
                                    }
                                    if finer.len() > 0 {
                                        put!(finer, m * tokens + token, logit);
                                    }
                                }
                            });
                        }
                    });
                    kept!($mask kept join 4);
                    kept!($mask kept join 8);
                    kept!($mask kept join 16);
                    each!(E in [0 1] {
                        let mask = kept!($mask kept of E);
                        if g == 0 && mask != 0 {
                            let to = kept_count[0].fetch_add(1, Relaxed) as usize;
                            put!(kept_ids, to, ids[group * 8 + 2 * t + E]);
                            put!(kept_masks, to, mask);
                        }
                    });
                }
                end!(chained);
            }
        }
    )*};
}
scan_rests! {
    scan_rests_8 8 1 2 1 u32 81920 "`g16_stage2_kernel<8>` (16b_lm_head_g16.cuh:269)."
    scan_rests_16 16 1 4 2 u32 81920 "`g16_stage2_kernel<16>` (16b_lm_head_g16.cuh:269)."
    scan_rests_32 32 2 4 5 u64 65536 "`g16_stage2_kernel<32>` (16b_lm_head_g16.cuh:269)."
    scan_rests_48 48 3 4 10 u64 49152 "`g16_stage2_kernel<48>` (16b_lm_head_g16.cuh:269)."
    scan_rests_64 64 4 4 10 u64 65536 "`g16_stage2_kernel<64>` (16b_lm_head_g16.cuh:269)."
}

/// The level of a code.
#[inline(always)]
fn level(code: u32) -> f32 {
    (if code < 6 { 2 * code + 1 } else if code == 6 { 14 } else { 18 }) as f32
}

/// The code of the level nearest to a positive number.
#[inline(always)]
fn nearest(x: f32) -> u32 {
    (x > 2.0) as u32 + (x > 4.0) as u32 + (x > 6.0) as u32 + (x > 8.0) as u32 + (x > 10.0) as u32 + (x > 12.5) as u32
        + (x > 16.0) as u32
}

/// The 16 weights from `from` on in codes, with the best of nine scales: `encode_group`. It leaves in `weights` what
/// the codes miss, adds the codes to `words`, and gives the scale's code.
#[inline(always)]
fn encode(weights: &mut [f32; 32], from: usize, words: &mut [u32; 4]) -> u32 {
    let mut most = 0.0f32;
    let mut i = 0usize;
    while i < 16 {
        most = most.max(weights[from + i].abs());
        i += 1;
    }
    let need = (most * (1.0 / 18.0)).to_bits();
    let top = (need >> 20) as i32 - (SCALE >> 4) as i32 + (need & 0xF_FFFF != 0) as i32;
    let top = if top < 0 { 0 } else if top > 255 { 255 } else { top };
    let (mut best, mut least) = (top, f32::INFINITY);
    let mut code = top;
    while code >= 0 && code >= top - 8 {
        let scale = f32::from_bits(((code as u32) << 4) + SCALE << 16);
        let by = 1.0 / scale;
        let mut miss = 0.0f32;
        let mut i = 0usize;
        while i < 16 {
            // As one instruction: LLVM would fuse it with the difference, and nvcc doesn't.
            let x = float::mul_rn_f32(weights[from + i].abs(), by);
            let off = x - level(nearest(x));
            miss = off.mul_add(off, miss);
            i += 1;
        }
        miss *= scale * scale;
        if miss < least {
            least = miss;
            best = code;
        }
        code -= 1;
    }
    let scale = f32::from_bits(((best as u32) << 4) + SCALE << 16);
    let by = 1.0 / scale;
    let mut i = 0usize;
    while i < 16 {
        let weight = weights[from + i];
        let code = nearest(weight.abs() * by);
        let negative = weight < 0.0;
        let near = level(code) * scale;
        let (pair, e) = (2 * (from / 16) + i / 8, i % 2);
        words[i / 2 % 4] |= code << (4 * (2 * pair + e)) | (negative as u32) << (4 * pair + 3 + 16 * e);
        weights[from + i] = weight - if negative { -near } else { near };
        i += 1;
    }
    best as u32
}

#[cuda_module]
pub mod pack_head {
    use super::*;

    /// `g16_build_kernel` (16b_lm_head_g16.cuh:562): the two planes of a token's bf16 weights, and the bounds of the
    /// logits by the first and by both. A thread packs 32 columns, and writes the planes in halves of a word.
    #[kernel(launch_context = launch)]
    #[launch_bounds(160)]
    #[launch_contract(domain = 1, coordinates = u32, block = (160, 1, 1), requires = (
        weights.len() == 5120 * bounds.len(), coarse.len() == 1440 * bounds.len(), rest.len() == 1440 * bounds.len(),
        finer.len() == bounds.len(), bounds.len() <= grid.x,
    ))]
    pub fn pack_head(
        weights: &[u16], mut coarse: DisjointSlice<u16>, mut rest: DisjointSlice<u16>, mut bounds: DisjointSlice<f32>,
        mut finer: DisjointSlice<f32>,
    ) {
        static mut SUMS: SharedArray<f64, 480> = SharedArray::UNINIT;
        let _ = launch;
        let (token, part) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let (step, half, word, row) = (part / 8, part / 4 % 2, part % 4, token % 8);
        let mut left = [0.0f32; 32];
        let mut sums = [0.0f64; 3];
        let mut i = 0usize;
        while i < 32 {
            left[i] = convert::bf16_to_f32(weights[token * WIDTH + part * 32 + i]);
            sums[0] = (left[i] as f64).mul_add(left[i] as f64, sums[0]);
            i += 1;
        }
        let mut plane = 0usize;
        while plane < 2 {
            let mut codes = [0u32; 4];
            let scales = encode(&mut left, 0, &mut codes) | encode(&mut left, 16, &mut codes) << 8;
            let (scale_at, codes_at) = if plane == 0 {
                let start = token / 8 * (TILE * 8) + step * 576;
                (start + row * 8 + part % 8, start + 64 + half * 256 + row * 32 + word * 2)
            } else {
                let start = token * (REST * 8);
                (start + step * 8 + part % 8, start + 160 + (2 * step + half) * 32 + word * 2)
            };
            let mut t = 0usize;
            while t < 4 {
                if plane == 0 {
                    put!(coarse, codes_at + t * 8, codes[t] as u16);
                    put!(coarse, codes_at + t * 8 + 1, (codes[t] >> 16) as u16);
                } else {
                    put!(rest, codes_at + t * 8, codes[t] as u16);
                    put!(rest, codes_at + t * 8 + 1, (codes[t] >> 16) as u16);
                }
                t += 1;
            }
            if plane == 0 {
                put!(coarse, scale_at, scales as u16);
            } else {
                put!(rest, scale_at, scales as u16);
            }
            plane += 1;
            let mut i = 0usize;
            while i < 32 {
                sums[plane] = (left[i] as f64).mul_add(left[i] as f64, sums[plane]);
                i += 1;
            }
        }
        unsafe {
            SUMS[part * 3] = sums[0];
            SUMS[part * 3 + 1] = sums[1];
            SUMS[part * 3 + 2] = sums[2];
        }
        thread::sync_threads();
        if part == 0 {
            let mut other = 1usize;
            while other < 160 {
                unsafe {
                    sums[0] += SUMS[other * 3];
                    sums[1] += SUMS[other * 3 + 1];
                    sums[2] += SUMS[other * 3 + 2];
                }
                other += 1;
            }
            let (all, one, two) = (sums[0].sqrt(), sums[1].sqrt(), sums[2].sqrt());
            let sound = all.abs() < f64::INFINITY && one.abs() < f64::INFINITY && two.abs() < f64::INFINITY;
            let above = |x: f64| if sound { next_up_or_inf(f32_above(x + 1e-35)) } else { f32::INFINITY };
            put!(bounds, token, above(all.mul_add(6.5e-4, 1.001 * one)));
            put!(finer, token, above(two.mul_add(1.001, 6.5e-4 * (all + one))));
        }
    }
}
