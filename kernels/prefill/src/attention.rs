//! Attention over the last 128 tokens and up to 512 entries of the compressed store, for the rows that a rank has of a
//! prefill. A block goes through a row's keys 32 at a time: multiplies them with the queries, raises the largest score
//! so far, and adds the values, weighted, to registers. In the kernels for all 64 heads two warps share 16 of them,
//! and each has 256 of the 512 columns of the values.
//!
//! The rows of the window are in `coded`, or as bf16 in `wide`, where the first row has the position `origin`. Those
//! before it are in the ring. The last 64 numbers of a head's result may be turned back by the row's position. For all
//! heads at once `encode::turns` has written the sines and cosines where the codes will be, which overwrite them.
//!
//! The paths and lines are those of ds41-fast's include/ds41_prefill_cqsp64_enc.cuh, unless one is named.

use crate::prim::{
    copy4, evict_first, evict_last, fp8, fp8_pair, fp8x2, inverse, inverse_pair, largest_x2, load_codes, load1, load4,
    of_fp4_entry, of_scale, scale_for_fp8, scales_for_fp8, sin_cos, store4, times,
};
use crate::{each, place, weight};
use cuda_core::DeviceCopy;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::float::ex2_approx_ftz_f32 as exp2;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SpaceLayout, convert, cuda_module, kernel, launch_bounds, launch_contract,
    ptx_asm, thread, warp, wmma,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// The tokens that every row attends to, in a ring.
const WINDOW: usize = 128;
/// The compressed keys that a row can have, and the entries of a page of them.
const TOP: usize = 512;
const PAGE: i32 = 64;
/// The compressed stores of a slot.
const SOURCES: usize = 4;
/// All heads, and the pieces of 16 bytes in a head's query as bf16, or in a key.
const HEADS: usize = 64;
const PARTS: usize = 64;
const LOG2_E: f32 = 1.442_695_040_888_963_4;
const NONE: f32 = f32::NEG_INFINITY;

/// A compressed key: 512 e2m1 codes, and an e4m3 scale for each 16 of them.
#[derive(Clone, Copy, DeviceCopy)]
#[repr(C, align(16))]
pub struct Entry {
    codes: [[u32; 2]; 32],
    scales: [u8; 32],
}

/// A key of the window: 512 e4m3 codes, and a scale for each 32 of them.
#[derive(Clone, Copy, DeviceCopy)]
#[repr(C, align(16))]
pub struct Coded {
    codes: [Quad; 32],
    scales: [u8; 16],
}

const _: () = assert!(size_of::<Entry>() == 288 && size_of::<Coded>() == 528);

/// 32 keys in shared memory. A row's pieces are swapped by the row's number, so that a `ldmatrix` meets all banks.
type Tile = [Quad; 32 * PARTS];

#[inline(always)]
fn set_row(tile: *mut Tile, row: usize, lane: usize, values: [Quad; 2]) {
    unsafe {
        (*tile)[row * PARTS + (lane * 2 ^ row & 7)] = values[0];
        (*tile)[row * PARTS + (lane * 2 + 1 ^ row & 7)] = values[1];
    }
}

/// 16 codes of a key of the window as bf16.
#[inline(always)]
fn of_coded(codes: Quad, scale: u8) -> [Quad; 2] {
    let by = of_scale(scale as u32);
    let two = |codes: u32| {
        let (a, b) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(codes as u16));
        convert::cvt_bf16x2_f32(a * by, b * by)
    };
    [
        Quad(two(codes.0 & 0xFFFF), two(codes.0 >> 16), two(codes.1 & 0xFFFF), two(codes.1 >> 16)),
        Quad(two(codes.2 & 0xFFFF), two(codes.2 >> 16), two(codes.3 & 0xFFFF), two(codes.3 >> 16)),
    ]
}

/// A pair, rounded to bf16, turned back by an angle whose sine and cosine these are.
#[inline(always)]
fn turn_back(pair: (f32, f32), turn: [f32; 2]) -> (f32, f32) {
    let (x, y) = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(pair.0, pair.1));
    (turn[1].mul_add(x, times(turn[0], y)), turn[1].mul_add(y, -times(turn[0], x)))
}

/// Where the window of a row is.
struct Window<'a> {
    coded: &'a [Coded],
    wide: &'a [Quad],
    ring: &'a [Quad],
    /// The positions of the window's first token and of the pass's first row, and where the slot's ring starts.
    start: i32,
    origin: i32,
    ring_base: usize,
    count: i32,
}

/// The next compressed keys of a warp: a lane's codes and scale of each of its four, and which of them there are.
#[derive(Clone, Copy)]
struct Ahead {
    codes: [[u32; 2]; 4],
    scales: [u32; 4],
    there: u32,
}

const NO_KEYS: Ahead = Ahead { codes: [[0; 2]; 4], scales: [0; 4], there: 0 };

/// What a lane has of its head's row, and of the one eight heads on: the largest score yet, the sums of the weights
/// below it for the first and the last eight keys of the warp's sixteen, and the weighted sums of 64 numbers each.
struct Sums {
    most: [f32; 2],
    total: [[f32; 2]; 2],
    out: [[f32; 4]; 32],
}

/// A thread of a block for all 64 heads: 16 heads belong to two warps.
#[derive(Clone, Copy)]
struct Desk {
    most: *mut [f32; 128],
    weights: *mut [u32; 512],
    thread: usize,
    /// What a product is multiplied with to give the logarithm of a weight to the base of two.
    scale: f32,
}

impl Desk {
    #[inline(always)]
    fn warp(&self) -> usize {
        self.thread >> 5 & 7
    }

    #[inline(always)]
    fn lane(&self) -> usize {
        self.thread & 31
    }

    /// Which of the two warps this is.
    #[inline(always)]
    fn side(&self) -> usize {
        self.warp() & 1
    }

    /// The first of the two warps' heads, and the one of which the lane has the results.
    #[inline(always)]
    fn first(&self) -> usize {
        (self.warp() >> 1) * 16
    }

    #[inline(always)]
    fn head(&self) -> usize {
        self.first() + (self.lane() >> 2)
    }

    #[inline(always)]
    fn column(&self) -> usize {
        self.thread & 3
    }

    /// A barrier for the two warps.
    #[inline(always)]
    fn meet(&self) {
        let id = (self.warp() >> 1) as u32 + 1;
        unsafe { ptx_asm!("barrier.cta.sync %0, 64;", in("r") id, clobber("memory")) };
    }

    #[inline(always)]
    fn sums(&self, sinks: [f32; 2]) -> Sums {
        let one = if self.side() == 0 { 1.0 } else { 0.0 };
        Sums { most: sinks, total: [[one, 0.0]; 2], out: [[0.0; 4]; 32] }
    }

    /// Shows the other warp a number for each of the lane's two heads.
    #[inline(always)]
    fn show(&self, values: [f32; 2]) {
        if self.column() == 0 {
            unsafe {
                (*self.most)[self.head() * 2 + self.side()] = values[0];
                (*self.most)[(self.head() + 8) * 2 + self.side()] = values[1];
            }
        }
    }

    #[inline(always)]
    fn shown(&self, second: usize) -> [f32; 2] {
        let at = (self.head() + 8 * second) * 2;
        unsafe { [(*self.most)[at], (*self.most)[at + 1]] }
    }

    #[inline(always)]
    fn set_weights(&self, weights: [u32; 4]) {
        let (one, other) = (self.head() * 8 + self.column(), (self.head() + 8) * 8 + self.column());
        unsafe {
            (*self.weights)[one] = weights[0];
            (*self.weights)[other] = weights[1];
            (*self.weights)[one + 4] = weights[2];
            (*self.weights)[other + 4] = weights[3];
        }
    }

    /// Raises the heads' largest scores, and adds the weights of the warp's 16 keys to the sums. `products` are those
    /// with two of the first eight keys and with two of the last. The tile has `count` keys, and the warp those in
    /// `there`. Gives the weights, and leaves those of the first 16 keys in shared memory.
    #[inline(always)]
    fn weigh(&self, sums: &mut Sums, products: [[f32; 4]; 2], there: u32, count: i32) -> [u32; 4] {
        let first = self.column() as i32 * 2;
        let has = |key: i32| self.side() as i32 * 16 + first + key < count && there >> (first + key) & 1 != 0;
        let has = [has(0), has(1), has(8), has(9)];
        let score = |product: f32, has: bool| if has { product * self.scale } else { NONE };
        let [a, b] = products;
        let scores = [
            [score(a[0], has[0]), score(a[1], has[1]), score(b[0], has[2]), score(b[1], has[3])],
            [score(a[2], has[0]), score(a[3], has[1]), score(b[2], has[2]), score(b[3], has[3])],
        ];
        let largest = |of: [f32; 4]| {
            let mut most = of[0].max(of[1]).max(of[2].max(of[3]));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most.max(warp::shuffle_xor_f32(most, 2))
        };
        self.show([largest(scores[0]), largest(scores[1])]);
        self.meet();

        let mut weights = [0u32; 4];
        let mut worth = [0.0f32; 2];
        let mut rose = [false; 2];
        each!(H in [0 1] {
            let [one, other] = self.shown(H);
            let was = sums.most[H];
            let now = was.max(one.max(other));
            worth[H] = if was == NONE || now == NONE { 0.0 } else { exp2(was - now) };
            rose[H] = warp::any(now != was);
            sums.most[H] = now;
            let weight = |score: f32, has: bool| if has { exp2(score - now) } else { 0.0 };
            let its = scores[H];
            let its = [weight(its[0], has[0]), weight(its[1], has[1]), weight(its[2], has[2]), weight(its[3], has[3])];
            let sum = |a: f32, b: f32| {
                let mut sum = a + b;
                sum += warp::shuffle_xor_f32(sum, 1);
                sum + warp::shuffle_xor_f32(sum, 2)
            };
            sums.total[H][0] = sums.total[H][0].mul_add(worth[H], sum(its[0], its[1]));
            sums.total[H][1] = sums.total[H][1].mul_add(worth[H], sum(its[2], its[3]));
            weights[H] = convert::cvt_bf16x2_f32(its[0], its[1]);
            weights[H + 2] = convert::cvt_bf16x2_f32(its[2], its[3]);
        });
        if self.side() == 0 {
            self.set_weights(weights);
        }
        if rose[0] {
            each!(I in [0 1 2 3] { each!(J in [0 1 2 3 4 5 6 7] {
                sums.out[I * 8 + J][0] *= worth[0];
                sums.out[I * 8 + J][1] *= worth[0];
            }); });
        }
        if rose[1] {
            each!(I in [0 1 2 3] { each!(J in [0 1 2 3 4 5 6 7] {
                sums.out[I * 8 + J][2] *= worth[1];
                sums.out[I * 8 + J][3] *= worth[1];
            }); });
        }
        self.meet();
        weights
    }

    /// The weights of the first or of the last 16 keys. A warp has its own, and loads the other's. The second warp
    /// then puts its own where the first one's were.
    #[inline(always)]
    fn weights<const LAST: bool>(&self, own: [u32; 4]) -> [u32; 4] {
        if (self.side() == 1) == LAST {
            return own;
        }
        let lane = self.lane();
        let at = (self.first() + (lane & 15)) * 8 + (lane >> 4) * 4;
        let its = unsafe { wmma::ldmatrix_x4(&raw const (*self.weights)[at]) };
        if !LAST {
            // Other lanes may still read what this one overwrites.
            warp::sync_mask(u32::MAX);
            self.set_weights(own);
        }
        its
    }

    /// Adds the first or the last 16 values of a tile, weighted. Calls `between` 15 times on the way.
    #[inline(always)]
    fn add_values<const LAST: bool>(
        &self, sums: &mut Sums, tile: *mut Tile, weights: [u32; 4], mut between: impl FnMut(usize),
    ) {
        let row = self.lane() & 15;
        let value = |columns: usize| {
            let part = self.side() * 32 + columns * 2 + (self.lane() >> 4);
            let row = row + if LAST { 16 } else { 0 };
            unsafe { wmma::ldmatrix_x4_trans(&raw const (*tile)[row * PARTS + (part ^ row & 7)] as *const u32) }
        };
        let mut v = value(0);
        each!(J in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14] {
            let next = value(J + 1);
            unsafe {
                sums.out[J * 2] = wmma::mma_m16n8k16_f32_bf16(sums.out[J * 2], weights, [v[0], v[1]]);
                sums.out[J * 2 + 1] = wmma::mma_m16n8k16_f32_bf16(sums.out[J * 2 + 1], weights, [v[2], v[3]]);
            }
            between(J);
            v = next;
        });
        unsafe {
            sums.out[30] = wmma::mma_m16n8k16_f32_bf16(sums.out[30], weights, [v[0], v[1]]);
            sums.out[31] = wmma::mma_m16n8k16_f32_bf16(sums.out[31], weights, [v[2], v[3]]);
        }
    }

    /// One over the sum of each of the two heads' weights.
    #[inline(always)]
    fn shares(&self, sums: &Sums) -> [f32; 2] {
        self.meet();
        self.show([sums.total[0][0] + sums.total[0][1], sums.total[1][0] + sums.total[1][1]]);
        self.meet();
        let (one, two) = (self.shown(0), self.shown(1));
        [1.0 / (one[0] + one[1]).max(1e-20), 1.0 / (two[0] + two[1]).max(1e-20)]
    }

    /// Turns the last numbers back if there are `turns`, writes all as bf16 if `wide` isn't empty, and leaves e4m3
    /// codes with a scale for each 32 of them in shared memory if they are `asked` for. `scales` are those of the 16
    /// heads. `FLOATS` goes the way of the older epilogue, which differs for infinite sums only.
    #[inline(always)]
    fn write<const FLOATS: bool, Space: SpaceLayout>(
        &self, sums: &Sums, by: [f32; 2], turns: Option<*const [[f32; 2]; 32]>, wide: &mut DisjointSlice<u32, Space>,
        row: usize, asked: bool, codes: *mut [u16; HEADS * 256], scales: *mut [u8; 256],
    ) {
        let (t, side, head) = (self.column(), self.side(), self.head());
        each!(B in [0 1 2 3 4 5 6 7] {
            let mut values = [[0u32; 4]; 2];
            let mut most = [0u32; 2];
            let mut largest = [0.0f32; 2];
            each!(K in [0 1 2 3] {
                const J: usize = B * 4 + K;
                let sum = sums.out[J];
                let (mut x, mut y) = ((sum[0] * by[0], sum[1] * by[0]), (sum[2] * by[1], sum[3] * by[1]));
                if J >= 24 && side == 1 {
                    if let Some(turns) = turns {
                        let turn = unsafe { (*turns)[(J % 8) * 4 + t] };
                        x = turn_back(x, turn);
                        y = turn_back(y, turn);
                    }
                }
                values[0][K] = convert::cvt_bf16x2_f32(x.0, x.1);
                values[1][K] = convert::cvt_bf16x2_f32(y.0, y.1);
                each!(H in [0 1] {
                    if FLOATS {
                        let (a, b) = convert::cvt_f32x2_bf16x2(values[H][K]);
                        largest[H] = largest[H].max(a.abs().max(b.abs()));
                    } else {
                        most[H] = largest_x2(most[H], values[H][K]);
                    }
                });
            });
            if wide.len() > 0 {
                each!(H in [0 1] { each!(K in [0 1 2 3] {
                    let at = (row * HEADS + head + 8 * H) * 256 + side * 128 + (B * 4 + K) * 4 + t;
                    put!(wide, at, values[H][K]);
                }); });
            }
            if asked {
                each!(H in [0 1] {
                    if !FLOATS {
                        let (a, b) = convert::cvt_f32x2_bf16x2(most[H]);
                        largest[H] = a.max(b);
                    }
                    largest[H] = largest[H].max(warp::shuffle_xor_f32(largest[H], 1));
                    largest[H] = largest[H].max(warp::shuffle_xor_f32(largest[H], 2));
                });
                let both = if FLOATS {
                    plain_scale(largest[0]) | plain_scale(largest[1]) << 8
                } else {
                    scales_for_fp8(largest[0], largest[1])
                };
                each!(H in [0 1] {
                    let scale = both >> (8 * H) & 0xFF;
                    each!(K in [0 1 2 3] {
                        let two = if FLOATS {
                            let by = inverse(scale);
                            let (a, b) = convert::cvt_f32x2_bf16x2(values[H][K]);
                            let code = |x: f32| fp8((x * by).min(448.0).max(-448.0));
                            code(a) | code(b) << 8
                        } else {
                            fp8x2(values[H][K], inverse_pair(scale))
                        };
                        let at = (head + 8 * H) * 256 + side * 128 + (B * 4 + K) * 4 + t;
                        unsafe { (*codes)[at] = two as u16 };
                    });
                    if t == 0 {
                        unsafe { (*scales)[(head % 16 + 8 * H) * 16 + side * 8 + B] = scale as u8 };
                    }
                });
            }
        });
    }
}

/// `scale_for_fp8` without the instruction for it.
#[inline(always)]
fn plain_scale(most: f32) -> u32 {
    let bits = (most.max(1e-4) * (1.0 / 448.0)).to_bits();
    let exponent = bits >> 23 & 0xFF;
    let up = if bits & 0x7F_FFFF != 0 && exponent < 254 { exponent + 1 } else { exponent };
    if up == 0 { 1 } else { up }
}

/// Which of the warp's 16 keys there are. A warp that loads four of a tile's keys has said so in `masks`.
#[inline(always)]
fn sixteen(masks: *const [u32; 8], side: usize) -> u32 {
    let mask = |i: usize| unsafe { (*masks)[side * 4 + i] } & 15;
    mask(0) | mask(1) << 4 | mask(2) << 8 | mask(3) << 12
}

/// Puts a compressed key in a tile, or zeros if there is none.
#[inline(always)]
fn put_entry(desk: &Desk, tile: *mut Tile, ahead: &Ahead, r: usize) {
    let values = if ahead.there >> r & 1 != 0 {
        of_fp4_entry(ahead.codes[r], ahead.scales[r])
    } else {
        [NOTHING; 2]
    };
    set_row(tile, desk.warp() * 4 + r, desk.lane(), values);
}

/// The shared memory of a block that keeps the lower half of the queries in registers.
#[repr(C, align(16))]
pub struct HalfRoom {
    /// The keys at hand, and the next ones. The first has the lower half of the queries to begin with.
    keys: [Tile; 2],
    high: [Quad; HEADS * 32],
    most: [f32; 128],
    weights: [u32; 512],
    there: [[u32; 8]; 2],
}

const _: () = assert!(size_of::<HalfRoom>() == 100928);

/// Loads four of the window's keys from the `first` on, of which there are `count`.
#[inline(always)]
fn load_window(desk: &Desk, tile: *mut Tile, window: &Window, first: i32, count: i32) {
    let (own, lane) = (desk.warp() * 4, desk.lane());
    let row = window.start + first + own as i32 - window.origin;
    if window.wide.len() == 0 && own as i32 + 3 < count && row >= 0 {
        let mut its = [(NOTHING, 0u8); 4];
        each!(R in [0 1 2 3] {
            let key = &window.coded[row as usize + R];
            its[R] = (key.codes[lane], key.scales[lane >> 1]);
        });
        each!(R in [0 1 2 3] { set_row(tile, own + R, lane, of_coded(its[R].0, its[R].1)); });
        return;
    }
    each!(R in [0 1 2 3] {
        let row = row + R as i32;
        let values = if (own + R) as i32 >= count {
            [NOTHING; 2]
        } else if row >= 0 && window.wide.len() == 0 {
            let key = &window.coded[row as usize];
            of_coded(key.codes[lane], key.scales[lane >> 1])
        } else {
            let position = window.start + first + (own + R) as i32;
            let (rows, at) = if row >= 0 {
                (window.wide, row as usize)
            } else {
                (window.ring, window.ring_base + (position as usize & WINDOW - 1))
            };
            [rows[at * PARTS + lane * 2], rows[at * PARTS + lane * 2 + 1]]
        };
        set_row(tile, own + R, lane, values);
    });
}

/// The products of the queries with the warp's 16 keys, from half of the columns: with the first eight and the last
/// eight of the keys 0 to 15, and with those of the keys 16 to 31.
#[inline(always)]
fn half_products(desk: &Desk, room: *mut HalfRoom, tile: *mut Tile, low: &[[u32; 4]; 8]) -> [[f32; 4]; 4] {
    let (lane, side) = (desk.lane(), desk.side());
    let key = |last: usize, part: usize| {
        let row = last * 16 + (lane >> 4) * 8 + (lane & 7);
        unsafe {
            wmma::ldmatrix_x4(&raw const (*tile)[row * PARTS + (part + (lane >> 3 & 1) ^ row & 7)] as *const u32)
        }
    };
    let high = |part: usize| {
        let row = desk.first() + (lane & 15);
        unsafe {
            wmma::ldmatrix_x4(&raw const (*room).high[row * 32 + (part + (lane >> 4) ^ row & 7)] as *const u32)
        }
    };
    let mut sums = [[0.0f32; 4]; 4];
    let mut add = |at: usize, a: [u32; 4], b: [u32; 4]| unsafe {
        sums[at] = wmma::mma_m16n8k16_f32_bf16(sums[at], a, [b[0], b[1]]);
        sums[at + 1] = wmma::mma_m16n8k16_f32_bf16(sums[at + 1], a, [b[2], b[3]]);
    };
    let part = side * 2;
    let mut b = key(0, part);
    each!(K in [0 1 2 3 4 5 6 7] {
        let next = key(1, K * 4 + part);
        add(0, low[K], b);
        b = key(0, K * 4 + 4 + part);
        add(2, low[K], next);
    });
    let mut a = high(part);
    each!(K in [0 1 2 3 4 5 6] {
        let next = key(1, 32 + K * 4 + part);
        add(0, a, b);
        b = key(0, 36 + K * 4 + part);
        add(2, a, next);
        a = high(K * 4 + 4 + part);
    });
    let next = key(1, 60 + part);
    add(0, a, b);
    add(2, a, next);
    sums
}

/// The SMs of a GB10. A block's follower on its SM is probably that many blocks later.
const SMS: usize = 48;

/// Asks the L2 cache for `bytes` from an address on.
#[inline(always)]
fn ask_l2(from: &Quad, bytes: u32) {
    // SAFETY: a hint. It reads nothing that a program could see, and an address without memory does no harm.
    unsafe {
        ptx_asm!("cp.async.bulk.prefetch.L2.global [%0], %1;", in("l") from as *const Quad as u64, in("r") bytes,
            clobber("memory"));
    }
}

macro_rules! half_rows {
    (
        $(#[$doc:meta])* $name:ident, window only: $alone:literal, early: $early:literal
        $(, rows a block: $each:literal)?
    ) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 1)]
            // Any grid: the blocks share all rows among them. If each takes a fixed number, the contract asks for enough.
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 100928, requires = (
                slots.len() == positions.len(), queries.len() == 4096 * positions.len(),
                codes.len() == 2048 * positions.len(), scales.len() == 64 * positions.len(), layer < layers,
                $(positions.len() <= $each * grid.x,)?
            ))]
            pub fn $name(
                queries: &[Quad], coded: &[Coded], wide: &[Quad], ring: &[Quad], entries: &[Entry], found: &[i32],
                counts: &[i32], slots: &[i32], positions: &[i32], wide_sinks: &[f32], narrow_sinks: &[u16],
                turn: bool, mut out: DisjointSlice<u32>, mut codes: DisjointSlice<Quad>,
                mut scales: DisjointSlice<Quad>, scale: f32, layer: u32, layers: u32, origin: i32,
            ) {
                const ALONE: bool = $alone;
                const EARLY: bool = $early;
                const EACH: usize = 0 $(+ $each)?;
                /// The tile of `room` that has the first keys.
                const FIRST: usize = if EARLY { 1 } else { 0 };
                let _ = launch;
                let (block, rows) = (thread::blockIdx_x() as usize, positions.len());
                let (from, end) = if ALONE {
                    let blocks = thread::gridDim_x() as usize;
                    (block * rows / blocks, (block + 1) * rows / blocks)
                } else {
                    (block * EACH, rows.min(block * EACH + EACH))
                };
                if from >= end {
                    return;
                }
                let room = DynamicSharedArray::<HalfRoom, 128>::get();
                let thread = thread::threadIdx_x() as usize;
                let desk = unsafe {
                    Desk {
                        most: &raw mut (*room).most, weights: &raw mut (*room).weights, thread, scale: scale * LOG2_E,
                    }
                };
                let (warp, side, lane) = (desk.warp(), desk.side(), desk.lane());
                let drop = evict_first();
                let head = desk.head();
                let sinks = [
                    weight!(wide_sinks, narrow_sinks, head) * LOG2_E,
                    weight!(wide_sinks, narrow_sinks, head + 8) * LOG2_E,
                ];
                let tile = move |which: usize| unsafe { &raw mut (*room).keys[which & 1] };
                let mut row = from;
                while row < end {
                    if row > from {
                        thread::sync_threads();
                    }
                    each!(K in [0 1 2 3 4 5 6 7] {
                        let u = K * 256 + thread;
                        let (head, part) = (u >> 5, u & 31);
                        let at = (row * HEADS + head) * PARTS + part;
                        let to = head * 32 + (part ^ head & 7);
                        unsafe {
                            copy4(&raw mut (*room).keys[0][to], &queries[at], drop);
                            copy4(&raw mut (*room).high[to], &queries[at + 32], drop);
                        }
                    });
                    unsafe { cp_async_commit_group() };
                    // The queries that this SM needs next: the block's own, or those of the block that comes after it.
                    let next = if ALONE { row + 1 } else { row + SMS };
                    if EARLY && thread == 255 && next < if ALONE { end } else { rows } {
                        ask_l2(&queries[next * HEADS * PARTS], 65536);
                    }

                    let position = positions[row];
                    let start = if position >= WINDOW as i32 { position - WINDOW as i32 + 1 } else { 0 };
                    let window = Window {
                        coded, wide, ring, start, origin,
                        ring_base: (slots[row] as usize * layers as usize + layer as usize) * WINDOW,
                        count: if position < 0 { 0 } else { position - start + 1 },
                    };
                    let picked = if !ALONE && found.len() > 0 { counts[row] } else { 0 };
                    let window_tiles = window.count + 31 >> 5;
                    let tiles = window_tiles + (picked + 31 >> 5);
                    // The entry of a key that the lane looks up for its warp.
                    let look_up = |first: i32| {
                        let i = first + (warp * 4 + lane) as i32;
                        if first < picked && lane < 4 && i < picked {
                            load1(&found[row * TOP + i as usize], drop)
                        } else {
                            -1
                        }
                    };
                    let mut next = look_up(0);

                    let mut sums = desk.sums(sinks);
                    let mut ahead = NO_KEYS;
                    let mut look_ahead = |ahead: &mut Ahead, after: i32| {
                        let mut places = [0i32; 4];
                        each!(R in [0 1 2 3] { places[R] = warp::shuffle(next as u32, R as u32) as i32; });
                        ahead.there = 0;
                        each!(R in [0 1 2 3] {
                            if places[R] >= 0 {
                                let entry = &entries[places[R] as usize];
                                ahead.codes[R] = entry.codes[lane];
                                ahead.scales[R] = entry.scales[lane] as u32;
                                ahead.there |= 1 << R;
                            }
                        });
                        next = look_up(after);
                    };
                    let queries_at = tile(0);
                    let its_low = || {
                        unsafe { cp_async_wait_group(0) };
                        thread::sync_threads();
                        let mut low = [[0u32; 4]; 8];
                        each!(K in [0 1 2 3 4 5 6 7] {
                            let row = desk.first() + (lane & 15);
                            let part = K * 4 + side * 2 + (lane >> 4);
                            low[K] = unsafe {
                                wmma::ldmatrix_x4(&raw const (*queries_at)[row * 32 + (part ^ row & 7)] as *const u32)
                            };
                        });
                        low
                    };
                    let mut low = [[0u32; 4]; 8];
                    if !EARLY {
                        low = its_low();
                        thread::sync_threads();
                    }
                    if window_tiles > 0 {
                        load_window(&desk, tile(FIRST), &window, 0, window.count.min(32));
                    } else if !ALONE && tiles > 0 {
                        look_ahead(&mut ahead, 32);
                        if lane == 0 {
                            unsafe { (*room).there[FIRST][warp] = ahead.there };
                        }
                        each!(R in [0 1 2 3] { put_entry(&desk, tile(FIRST), &ahead, R); });
                    }
                    if EARLY {
                        low = its_low();
                        // Now the next keys can go there. In a tile a pair of warps writes only where its own queries were.
                        desk.meet();
                    } else {
                        thread::sync_threads();
                    }

                    let mut i = 0;
                    while i < tiles {
                        let now = (i as usize + FIRST) & 1;
                        let (at_hand, coming) = (tile(now), tile(now ^ 1));
                        let in_window = i < window_tiles;
                        let count = if in_window { window.count - i * 32 } else { picked - (i - window_tiles) * 32 };
                        let there = if in_window {
                            0xFFFF
                        } else {
                            sixteen(unsafe { &raw const (*room).there[now] }, side)
                        };
                        let more = i + 1 < tiles;
                        let more_entries = !ALONE && more && i + 1 >= window_tiles;
                        if more_entries {
                            look_ahead(&mut ahead, (i + 2 - window_tiles) * 32);
                            if lane == 0 {
                                unsafe { (*room).there[now ^ 1][warp] = ahead.there };
                            }
                        }

                        // Each warp has the products of half the columns with all 32 keys. The two swap what the
                        // other needs, in the room of the next keys.
                        let sums_of_half = half_products(&desk, room, at_hand, &low);
                        let exchange = |side: usize| desk.first() * 32 + side * 64 + lane;
                        let quad = |of: [f32; 4]| {
                            Quad(of[0].to_bits(), of[1].to_bits(), of[2].to_bits(), of[3].to_bits())
                        };
                        let (give, keep) = if side == 0 {
                            ([sums_of_half[2], sums_of_half[3]], [sums_of_half[0], sums_of_half[1]])
                        } else {
                            ([sums_of_half[0], sums_of_half[1]], [sums_of_half[2], sums_of_half[3]])
                        };
                        unsafe {
                            (*coming)[exchange(side)] = quad(give[0]);
                            (*coming)[exchange(side) + 32] = quad(give[1]);
                        }
                        desk.meet();
                        let add = |its: [f32; 4], other: Quad| {
                            [
                                its[0] + f32::from_bits(other.0), its[1] + f32::from_bits(other.1),
                                its[2] + f32::from_bits(other.2), its[3] + f32::from_bits(other.3),
                            ]
                        };
                        let products = unsafe {
                            [
                                add(keep[0], (*coming)[exchange(1 - side)]),
                                add(keep[1], (*coming)[exchange(1 - side) + 32]),
                            ]
                        };

                        let weights = desk.weigh(&mut sums, products, there, count.min(32));
                        let its = desk.weights::<false>(weights);
                        desk.add_values::<false>(&mut sums, at_hand, its, |j| {
                            if more_entries && j == 3 {
                                put_entry(&desk, coming, &ahead, 0);
                            }
                            if more_entries && j == 11 {
                                put_entry(&desk, coming, &ahead, 1);
                            }
                        });
                        desk.meet();
                        let its = desk.weights::<true>(weights);
                        desk.add_values::<true>(&mut sums, at_hand, its, |j| {
                            if more_entries && j == 3 {
                                put_entry(&desk, coming, &ahead, 2);
                            }
                            if more_entries && j == 11 {
                                put_entry(&desk, coming, &ahead, 3);
                            }
                        });
                        if more {
                            if i + 1 < window_tiles {
                                let first = (i + 1) * 32;
                                load_window(&desk, coming, &window, first, (window.count - first).min(32));
                            }
                            thread::sync_threads();
                        }
                        i += 1;
                    }

                    // The codes go to the room of the next keys, and the scales to that of the weights.
                    let by = desk.shares(&sums);
                    let own = row * HEADS + desk.first();
                    let turns = if turn { Some(place!(codes, own * 32, 16) as *const [[f32; 2]; 32]) } else { None };
                    let its_codes = tile(tiles as usize + FIRST);
                    let its_scales = unsafe { &raw mut (*room).weights[desk.first() * 8] };
                    desk.write::<ALONE, _>(&sums, by, turns, &mut out, row, true, its_codes.cast(), its_scales.cast());
                    desk.meet();
                    let u = thread & 63;
                    each!(K in [0 1 2 3 4 5 6 7] {
                        let at = K * 64 + u;
                        unsafe { store4(place!(codes, own * 32 + at, 1), (*its_codes)[desk.first() * 32 + at], drop) };
                    });
                    if u < 16 {
                        unsafe { store4(place!(scales, own + u, 1), *(its_scales as *const Quad).add(u), drop) };
                    }
                    row += 1;
                }
            }
        }
    };
}

half_rows! {
    /// `rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, *, false>` (v0.18.0, :2336): all heads of four rows a
    /// block. A tile of keys is loaded while the one before is worked on. If `found` is empty, there are no compressed
    /// keys.
    attend_rows, window only: false, early: false, rows a block: 4
}

half_rows! {
    /// The same with `<1, 1, *, true>`: a row a block, and the first tile of keys is loaded while the queries come.
    attend_rows_early, window only: false, early: true, rows a block: 1
}

half_rows! {
    /// The same with `<0, 1, *, true>`, for a layer without compressed keys: the blocks share all rows among them.
    attend_window, window only: true, early: true
}

/// The shared memory of a block that keeps all queries there. The results replace them.
#[repr(C, align(16))]
pub struct FullRoom {
    queries: [Quad; HEADS * PARTS],
    keys: Tile,
    most: [f32; 128],
    weights: [u32; 512],
    /// Where the window's 32 keys are, and in what.
    places: [u64; 32],
    there: [u32; 8],
    kinds: [u8; 32],
}

const _: () = assert!(size_of::<FullRoom>() == 101184);

/// The kinds of a key of the window: there is none, or it is in `coded`, in `wide` or in the ring.
const MISSING: u8 = 0;
const CODED: u8 = 1;
const WIDE: u8 = 2;
const RING: u8 = 4;

/// The products of the queries with the first and the last eight of the warp's 16 keys.
#[inline(always)]
fn full_products(desk: &Desk, room: *mut FullRoom) -> [[f32; 4]; 2] {
    let lane = desk.lane();
    let query = |part: usize| {
        let row = desk.first() + (lane & 15);
        unsafe {
            wmma::ldmatrix_x4(&raw const (*room).queries[row * PARTS + (part + (lane >> 4) ^ row & 7)] as *const u32)
        }
    };
    let key = |part: usize| {
        let row = desk.side() * 16 + (lane >> 4) * 8 + (lane & 7);
        unsafe {
            wmma::ldmatrix_x4(&raw const (*room).keys[row * PARTS + (part + (lane >> 3 & 1) ^ row & 7)] as *const u32)
        }
    };
    let mut sums = [[0.0f32; 4]; 4];
    let mut add = |at: usize, a: [u32; 4], b: [u32; 4]| unsafe {
        sums[at] = wmma::mma_m16n8k16_f32_bf16(sums[at], a, [b[0], b[1]]);
        sums[at + 1] = wmma::mma_m16n8k16_f32_bf16(sums[at + 1], a, [b[2], b[3]]);
    };
    let (mut a, mut b) = (query(0), key(0));
    each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14] {
        let (next_a, next_b) = (query(K * 4 + 2), key(K * 4 + 2));
        add(0, a, b);
        a = query(K * 4 + 4);
        b = key(K * 4 + 4);
        add(2, next_a, next_b);
    });
    let (next_a, next_b) = (query(62), key(62));
    add(0, a, b);
    add(2, next_a, next_b);
    let join = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    [join(sums[0], sums[2]), join(sums[1], sums[3])]
}

macro_rules! full_rows {
    ($(#[$doc:meta])* $name:ident, found: $found:literal) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 1)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 101184, requires = (
                slots.len() == positions.len(), queries.len() == 4096 * positions.len(), layer < layers,
                source < 4, rows_each >= 1, positions.len() <= rows_each * grid.x,
            ))]
            pub fn $name(
                queries: &[Quad], coded: &[Coded], wide: &[Quad], ring: &[Quad], before: &[i32], entries: &[Entry],
                pages: &[i32], tops: &[i32], counts: &[i32], slots: &[i32], positions: &[i32], wide_sinks: &[f32],
                narrow_sinks: &[u16], turn: bool, mut out: DisjointSlice<u32>, mut codes: DisjointSlice<Quad>,
                mut scales: DisjointSlice<Quad>, scale: f32, layer: u32, layers: u32, source: u32,
                pages_per_slot: u32, origin: i32, rows_each: u32,
            ) {
                const FOUND: bool = $found;
                let _ = launch;
                let from = thread::blockIdx_x() as usize * rows_each as usize;
                let end = positions.len().min(from + rows_each as usize);
                if from >= end {
                    return;
                }
                let room = DynamicSharedArray::<FullRoom, 128>::get();
                let thread = thread::threadIdx_x() as usize;
                let desk = unsafe {
                    Desk {
                        most: &raw mut (*room).most, weights: &raw mut (*room).weights, thread, scale: scale * LOG2_E,
                    }
                };
                let (warp, side, lane) = (desk.warp(), desk.side(), desk.lane());
                let (drop, keep) = (evict_first(), evict_last());
                let head = desk.head();
                let sinks = [
                    weight!(wide_sinks, narrow_sinks, head) * LOG2_E,
                    weight!(wide_sinks, narrow_sinks, head + 8) * LOG2_E,
                ];
                let tile = unsafe { &raw mut (*room).keys };
                let mut row = from;
                while row < end {
                    if row > from {
                        thread::sync_threads();
                    }
                    each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                        let u = K * 256 + thread;
                        let (head, part) = (u >> 6, u & 63);
                        let from = &queries[row * HEADS * PARTS + u];
                        unsafe { copy4(&raw mut (*room).queries[head * PARTS + (part ^ head & 7)], from, drop) };
                    });
                    unsafe { cp_async_commit_group() };

                    let mut sums = desk.sums(sinks);
                    let slot = slots[row] as usize;
                    let start = (positions[row] - WINDOW as i32 + 1).max(0);
                    let tokens = positions[row] - start + 1;
                    let picked = if tops.len() > 0 { counts[row] } else { 0 };
                    let ring_base = (slot * layers as usize + layer as usize) * WINDOW;
                    let table = (slot * SOURCES + source as usize) * pages_per_slot as usize;
                    let window_tiles = tokens + 31 >> 5;
                    let tiles = window_tiles + (picked + 31 >> 5);
                    // The key that the lane looks up for its warp, and its entry.
                    let look_up = |first: i32| {
                        let i = first + (warp * 4 + lane) as i32;
                        if first < picked && lane < 4 && i < picked {
                            load1(&tops[row * TOP + i as usize], drop)
                        } else {
                            -1
                        }
                    };
                    let entry_of = |key: i32| {
                        if FOUND || lane >= 4 || key < 0 {
                            return if FOUND { key } else { -1 };
                        }
                        let page = pages[table + (key / PAGE) as usize];
                        if page >= 0 { page * PAGE + (key & PAGE - 1) } else { -1 }
                    };
                    let load_entries = |place: i32| {
                        let mut ahead = NO_KEYS;
                        each!(R in [0 1 2 3] {
                            let place = warp::shuffle(place as u32, R as u32) as i32;
                            if place >= 0 {
                                let entry = &entries[place as usize];
                                ahead.codes[R] = load_codes(&entry.codes[lane], keep);
                                ahead.scales[R] = entry.scales[lane] as u32;
                                ahead.there |= 1 << R;
                            }
                        });
                        ahead
                    };
                    let load_window = move |first: i32, count: i32| {
                        if thread < 32 {
                            let mut place = (0, MISSING);
                            if (thread as i32) < count {
                                let i = first + thread as i32;
                                let at = if before.len() > 0 {
                                    load1(&before[row * WINDOW + i as usize], drop)
                                } else {
                                    start + i - origin
                                };
                                place = if at < 0 {
                                    (ring_base + ((start + i) as usize & WINDOW - 1), RING)
                                } else {
                                    (at as usize, if coded.len() > 0 { CODED } else { WIDE })
                                };
                            }
                            unsafe {
                                (*room).places[thread] = place.0 as u64;
                                (*room).kinds[thread] = place.1;
                            }
                        }
                        thread::sync_threads();
                        let own = warp * 4;
                        let place = |r: usize| unsafe { (*room).places[own + r] as usize };
                        let kind = |r: usize| unsafe { (*room).kinds[own + r] };
                        if kind(0) & kind(1) & kind(2) & kind(3) == CODED {
                            let mut its = [(NOTHING, 0u8); 4];
                            each!(R in [0 1 2 3] {
                                let key = &coded[place(R)];
                                its[R] = (load4(&key.codes[lane], keep), key.scales[lane >> 1]);
                            });
                            each!(R in [0 1 2 3] { set_row(tile, own + R, lane, of_coded(its[R].0, its[R].1)); });
                            return;
                        }
                        each!(R in [0 1 2 3] {
                            let values = match kind(R) {
                                MISSING => [NOTHING; 2],
                                CODED => {
                                    let key = &coded[place(R)];
                                    of_coded(load4(&key.codes[lane], keep), key.scales[lane >> 1])
                                }
                                other => {
                                    let rows = if other == WIDE { wide } else { ring };
                                    let at = place(R) * PARTS + lane * 2;
                                    [load4(&rows[at], keep), load4(&rows[at + 1], keep)]
                                }
                            };
                            set_row(tile, own + R, lane, values);
                        });
                    };

                    let mut next = look_up(0);
                    let mut ahead = NO_KEYS;
                    if window_tiles > 0 {
                        load_window(0, tokens.min(32));
                    } else if tiles > 0 {
                        ahead = load_entries(entry_of(next));
                        if lane == 0 {
                            unsafe { (*room).there[warp] = ahead.there };
                        }
                        next = look_up(32);
                        each!(R in [0 1 2 3] { put_entry(&desk, tile, &ahead, R); });
                    }
                    unsafe { cp_async_wait_group(0) };
                    thread::sync_threads();

                    let mut i = 0;
                    while i < tiles {
                        let in_window = i < window_tiles;
                        let first = if in_window { i * 32 } else { (i - window_tiles) * 32 };
                        let count = (if in_window { tokens } else { picked } - first).min(32);
                        if i > 0 {
                            if in_window {
                                load_window(first, count);
                            } else {
                                if lane == 0 {
                                    unsafe { (*room).there[warp] = ahead.there };
                                }
                                next = look_up(first + 32);
                                each!(R in [0 1 2 3] { put_entry(&desk, tile, &ahead, R); });
                            }
                            thread::sync_threads();
                        }
                        let there = if in_window { 0xFFFF } else { sixteen(unsafe { &raw const (*room).there }, side) };
                        // The next entries are on their way while the block works on this tile.
                        let more_entries = i + 1 >= window_tiles && i + 1 < tiles;
                        let place = if more_entries { entry_of(next) } else { -1 };
                        if FOUND && more_entries {
                            ahead = load_entries(place);
                        }
                        let products = full_products(&desk, room);
                        if !FOUND && more_entries {
                            ahead = load_entries(place);
                        }
                        let weights = desk.weigh(&mut sums, products, there, count);
                        let its = desk.weights::<false>(weights);
                        desk.add_values::<false>(&mut sums, tile, its, |_| {});
                        desk.meet();
                        let its = desk.weights::<true>(weights);
                        desk.add_values::<true>(&mut sums, tile, its, |_| {});
                        if i + 1 < tiles {
                            thread::sync_threads();
                        }
                        i += 1;
                    }

                    let by = desk.shares(&sums);
                    let asked = codes.len() > 0 && scales.len() > 0;
                    if asked {
                        thread::sync_threads();
                    }
                    let own = row * HEADS;
                    let turns = if turn { Some(place!(codes, own * 32, 16) as *const [[f32; 2]; 32]) } else { None };
                    let its_codes = unsafe { &raw mut (*room).queries };
                    let its_scales = unsafe { &raw mut (*room).queries[2048] };
                    let group = unsafe { &raw mut (*room).queries[2048 + desk.first()] };
                    desk.write::<false, _>(&sums, by, turns, &mut out, row, asked, its_codes.cast(), group.cast());
                    if asked {
                        thread::sync_threads();
                        each!(K in [0 1 2 3 4 5 6 7] {
                            let u = K * 256 + thread;
                            unsafe { store4(place!(codes, own * 32 + u, 1), (*its_codes)[u], drop) };
                        });
                        if thread < 64 {
                            unsafe { store4(place!(scales, own + thread, 1), *its_scales.add(thread), drop) };
                        }
                    }
                    row += 1;
                }
            }
        }
    };
}

full_rows! {
    /// `rt_prefill_csa2_flash_attn_cqsp64_kernel<*, *, true>` (:1312): all heads of `rows_each` rows a block. `tops`
    /// has the entries of a row's keys. If it is empty, there are no compressed keys. If `before` isn't, it says which
    /// row of this pass has a token of the window, or -1 for one in the ring.
    attend_full, found: true
}

full_rows! {
    /// The same with `<*, *, false>`: `tops` has the numbers of the keys, whose entries the page table gives.
    attend_full_by_page, found: false
}

/// The shared memory of a block for 16 heads.
#[repr(C, align(16))]
pub struct SmallRoom {
    /// The lower half of the queries' columns, then the upper. When the lower half is in registers, the largest scores
    /// and the places of the window's keys take its room.
    queries: [Quad; 16 * PARTS],
    keys: Tile,
    weights: [u32; 256],
}

const _: () = assert!(size_of::<SmallRoom>() == 50176);

/// `rt_p15k_csa2_flash_attn_opt_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:1017): 16 heads of a row. Each warp
/// has eight keys of a tile, and 128 columns of the values. `found` has the entries of the row's keys. If it is empty,
/// `tops` and the page table give them, and if that is empty too, there are no compressed keys.
#[cuda_module]
pub mod attend_sixteen {
    use super::*;

    const NOWHERE: u64 = u64::MAX;
    const IN_RING: u64 = 1 << 63;

    #[derive(Clone, Copy)]
    struct Eight {
        codes: [[u32; 2]; 8],
        scales: [u32; 8],
        there: u32,
    }

    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), dynamic_shared = 50176, requires = (
        slots.len() == positions.len(), queries.len() == 64 * heads * positions.len(), layer < layers, source < 4,
        heads <= 16 * grid.x, positions.len() <= grid.y,
    ))]
    pub fn attend_sixteen(
        queries: &[Quad], wide: &[Quad], ring: &[Quad], before: &[i32], entries: &[Entry], pages: &[i32], tops: &[i32],
        found: &[i32], counts: &[i32], slots: &[i32], positions: &[i32], wide_sinks: &[f32], narrow_sinks: &[u16],
        frequencies: &[f32], mut out: DisjointSlice<u32, Grid>, mut codes: DisjointSlice<Quad, Grid>,
        mut scales: DisjointSlice<Quad, Grid>, scale: f32, heads: u32, first_head: u32, layer: u32, layers: u32,
        source: u32, pages_per_slot: u32, origin: i32,
    ) {
        let _ = launch;
        let (row, heads) = (thread::blockIdx_y() as usize, heads as usize);
        let own = thread::blockIdx_x() as usize * 16;
        if row >= positions.len() || own >= heads {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread >> 5 & 3, thread & 31);
        let (group, t) = (lane >> 2, lane & 3);
        let (drop, keep) = (evict_first(), evict_last());
        let room = DynamicSharedArray::<SmallRoom, 128>::get();
        let tile = unsafe { &raw mut (*room).keys };
        let at_hand = tile.cast_const();
        let most: *mut [f32; 64] = unsafe { (&raw mut (*room).queries).cast() };
        let places: *mut [u64; 32] = unsafe { (&raw mut (*room).queries[16]).cast() };
        let head = row * heads + own;
        each!(K in [0 1 2 3 4 5 6 7] {
            let u = K * 128 + thread;
            let (row, part) = (u >> 6, u & 63);
            let to = (part >> 5) * 512 + row * 32 + (part & 31 ^ row & 7);
            unsafe { copy4(&raw mut (*room).queries[to], &queries[head * PARTS + u], drop) };
        });
        unsafe { cp_async_commit_group() };

        let scale = scale * LOG2_E;
        let sink = first_head as usize + own + group;
        let mut largest = [
            weight!(wide_sinks, narrow_sinks, sink) * LOG2_E, weight!(wide_sinks, narrow_sinks, sink + 8) * LOG2_E,
        ];
        let mut total = [if warp == 0 { 1.0f32 } else { 0.0 }; 2];
        let mut sums = [[0.0f32; 4]; 16];
        let (slot, position) = (slots[row] as usize, positions[row]);
        let start = (position - WINDOW as i32 + 1).max(0);
        let tokens = position - start + 1;
        let phys = found.len() > 0;
        let tops = if phys { found } else { tops };
        let picked = if tops.len() > 0 { counts[row] } else { 0 };
        let ring_base = (slot * layers as usize + layer as usize) * WINDOW;
        let table = (slot * SOURCES + source as usize) * pages_per_slot as usize;
        let look_up = |first: i32| {
            let i = first + (warp * 8 + lane) as i32;
            if first < picked && lane < 8 && i < picked { load1(&tops[row * TOP + i as usize], drop) } else { -1 }
        };
        let mut next = look_up(0);
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();

        let query = |part: usize| {
            let row = lane & 15;
            let at = (part >> 5) * 512 + row * 32 + ((part & 31) + (lane >> 4) ^ row & 7);
            unsafe { wmma::ldmatrix_x4(&raw const (*room).queries[at] as *const u32) }
        };
        let mut low = [[0u32; 4]; 16];
        each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] { low[K] = query(K * 2); });
        thread::sync_threads();

        let set_places = |first: i32| {
            if thread < 32 {
                let i = first + thread as i32;
                let place = if i < tokens {
                    let at = if before.len() > 0 {
                        load1(&before[row * WINDOW + i as usize], drop)
                    } else {
                        start + i - origin
                    };
                    if at >= 0 { at as u64 } else { IN_RING | (ring_base + ((start + i) as usize & WINDOW - 1)) as u64 }
                } else {
                    NOWHERE
                };
                unsafe { (*places)[thread] = place };
            }
        };
        if tokens > 0 {
            set_places(0);
        }
        thread::sync_threads();

        let key = move |part: usize| {
            let row = warp * 8 + (lane & 7);
            unsafe { wmma::ldmatrix_x4(&raw const (*tile)[row * PARTS + (part + (lane >> 3) ^ row & 7)] as *const u32) }
        };
        let mut ahead = Eight { codes: [[0; 2]; 8], scales: [0; 8], there: 0 };
        // Works on the `count` keys in shared memory, of which the warp has those in `there`. If there are `more`,
        // meanwhile loads the entries that come next.
        let mut attend = |ahead: &mut Eight, next: i32, count: i32, there: u32, more: bool| {
            let mut place = -1;
            if more && lane < 8 && next >= 0 {
                place = next;
                if !phys {
                    let page = pages[table + (next / PAGE) as usize];
                    place = if page >= 0 { page * PAGE + (next & PAGE - 1) } else { -1 };
                }
            }
            let mut one = [0.0f32; 4];
            let mut two = [0.0f32; 4];
            let mma = |sum: &mut [f32; 4], a: [u32; 4], b: [u32; 2]| {
                *sum = unsafe { wmma::mma_m16n8k16_f32_bf16(*sum, a, b) };
            };
            let mut b = key(0);
            each!(K in [0 1 2 3 4 5 6 7] {
                let next = key(K * 4 + 4);
                mma(&mut one, low[K * 2], [b[0], b[1]]);
                mma(&mut two, low[K * 2 + 1], [b[2], b[3]]);
                b = next;
            });
            let (mut a, mut c) = (query(32), query(34));
            each!(K in [0 1 2 3 4 5 6] {
                let next_b = key(K * 4 + 36);
                let next_a = query(K * 4 + 36);
                mma(&mut one, a, [b[0], b[1]]);
                let next_c = query(K * 4 + 38);
                mma(&mut two, c, [b[2], b[3]]);
                (a, b, c) = (next_a, next_b, next_c);
            });
            mma(&mut one, a, [b[0], b[1]]);
            mma(&mut two, c, [b[2], b[3]]);
            let products = [one[0] + two[0], one[1] + two[1], one[2] + two[2], one[3] + two[3]];

            if more {
                ahead.there = 0;
                each!(R in [0 1 2 3 4 5 6 7] {
                    let place = warp::shuffle(place as u32, R as u32) as i32;
                    if place >= 0 {
                        let entry = &entries[place as usize];
                        ahead.codes[R] = load_codes(&entry.codes[lane], keep);
                        ahead.scales[R] = entry.scales[lane] as u32;
                        ahead.there |= 1 << R;
                    } else {
                        ahead.codes[R] = [0; 2];
                        ahead.scales[R] = 0;
                    }
                });
            }

            let first = (warp * 8 + t * 2) as i32;
            let has = [
                first < count && there >> (t * 2) & 1 != 0, first + 1 < count && there >> (t * 2 + 1) & 1 != 0,
            ];
            let score = |product: f32, has: bool| if has { product * scale } else { NONE };
            let mut scores = [[0.0f32; 2]; 2];
            each!(H in [0 1] {
                scores[H] = [score(products[H * 2], has[0]), score(products[H * 2 + 1], has[1])];
                let mut its = scores[H][0].max(scores[H][1]);
                its = its.max(warp::shuffle_xor_f32(its, 1));
                its = its.max(warp::shuffle_xor_f32(its, 2));
                if t == 0 {
                    unsafe { (*most)[(group + 8 * H) * 4 + warp] = its };
                }
            });
            thread::sync_threads();
            let mut worth = [0.0f32; 2];
            let mut rose = [false; 2];
            each!(H in [0 1] {
                let its = |warp: usize| unsafe { (*most)[(group + 8 * H) * 4 + warp] };
                let was = largest[H];
                let now = was.max(its(0).max(its(1)).max(its(2).max(its(3))));
                worth[H] = if was == NONE || now == NONE { 0.0 } else { exp2(was - now) };
                rose[H] = warp::any(now != was);
                largest[H] = now;
                let weight = |score: f32, has: bool| if has { exp2(score - now) } else { 0.0 };
                let (a, b) = (weight(scores[H][0], has[0]), weight(scores[H][1], has[1]));
                let mut sum = a + b;
                sum += warp::shuffle_xor_f32(sum, 1);
                sum += warp::shuffle_xor_f32(sum, 2);
                total[H] = total[H].mul_add(worth[H], sum);
                unsafe { (*room).weights[(group + 8 * H) * 16 + warp * 4 + t] = convert::cvt_bf16x2_f32(a, b) };
            });
            if rose[0] {
                each!(J in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                    sums[J][0] *= worth[0];
                    sums[J][1] *= worth[0];
                });
            }
            if rose[1] {
                each!(J in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                    sums[J][2] *= worth[1];
                    sums[J][3] *= worth[1];
                });
            }
            thread::sync_threads();

            each!(LAST in [0 1] {
                let at = (lane & 15) * 16 + LAST * 8 + (lane >> 4) * 4;
                let weights = unsafe { wmma::ldmatrix_x4(&raw const (*room).weights[at]) };
                let value = |columns: usize| {
                    let row = LAST * 16 + (lane & 15);
                    let part = warp * 16 + columns * 2 + (lane >> 4);
                    unsafe {
                        wmma::ldmatrix_x4_trans(&raw const (*at_hand)[row * PARTS + (part ^ row & 7)] as *const u32)
                    }
                };
                let mut v = value(0);
                each!(J in [0 1 2 3 4 5 6] {
                    let next = value(J + 1);
                    mma(&mut sums[J * 2], weights, [v[0], v[1]]);
                    mma(&mut sums[J * 2 + 1], weights, [v[2], v[3]]);
                    v = next;
                });
                mma(&mut sums[14], weights, [v[0], v[1]]);
                mma(&mut sums[15], weights, [v[2], v[3]]);
            });
        };

        let mut i = 0;
        while i < tokens {
            if i > 0 {
                set_places(i);
                thread::sync_threads();
            }
            each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                let u = K * 128 + thread;
                let (key, part) = (u >> 6, u & 63);
                let place = unsafe { (*places)[key] };
                let to = unsafe { &raw mut (*tile)[key * PARTS + (part ^ key & 7)] };
                if place == NOWHERE {
                    unsafe { *to = NOTHING };
                } else {
                    let (rows, at) = if place & IN_RING != 0 { (ring, place ^ IN_RING) } else { (wide, place) };
                    unsafe { copy4(to, &rows[at as usize * PARTS + part], keep) };
                }
            });
            unsafe {
                cp_async_commit_group();
                cp_async_wait_group(0);
            }
            thread::sync_threads();
            attend(&mut ahead, next, (tokens - i).min(32), 0xFF, i + 32 >= tokens && picked > 0);
            thread::sync_threads();
            i += 32;
        }
        i = 0;
        while i < picked {
            let there = ahead.there;
            next = look_up(i + 32);
            each!(R in [0 1 2 3 4 5 6 7] {
                let values = if there >> R & 1 != 0 {
                    of_fp4_entry(ahead.codes[R], ahead.scales[R])
                } else {
                    [NOTHING; 2]
                };
                set_row(tile, warp * 8 + R, lane, values);
            });
            thread::sync_threads();
            attend(&mut ahead, next, (picked - i).min(32), there, i + 32 < picked);
            if i + 32 < picked {
                thread::sync_threads();
            }
            i += 32;
        }

        thread::sync_threads();
        if t == 0 {
            unsafe {
                (*most)[group * 4 + warp] = total[0];
                (*most)[(group + 8) * 4 + warp] = total[1];
            }
        }
        thread::sync_threads();
        let mut by = [0.0f32; 2];
        each!(H in [0 1] {
            let its = |warp: usize| unsafe { (*most)[(group + 8 * H) * 4 + warp] };
            by[H] = 1.0 / ((its(0) + its(1)) + (its(2) + its(3))).max(1e-20);
        });
        thread::sync_threads();

        // The results take the room of the queries' lower half.
        let its_codes: *mut [u16; 4096] = unsafe { (&raw mut (*room).queries).cast() };
        let its_scales: *mut [u8; 256] = unsafe { (&raw mut (*room).queries[512]).cast() };
        let turned = frequencies.len() > 0 && warp == 3;
        let mut turn = (0.0f32, 1.0f32);
        if turned {
            turn = sin_cos(position as f32 * frequencies[lane]);
        }
        let asked = codes.len() > 0 && scales.len() > 0;
        each!(B in [0 1 2 3] {
            let mut values = [[0u32; 4]; 2];
            let mut largest = [0.0f32; 2];
            each!(K in [0 1 2 3] {
                const J: usize = B * 4 + K;
                let sum = sums[J];
                let (mut x, mut y) = ((sum[0] * by[0], sum[1] * by[0]), (sum[2] * by[1], sum[3] * by[1]));
                if J >= 8 && turned {
                    let from = ((J % 8) * 4 + t) as u32;
                    let turn = [warp::shuffle_f32(turn.0, from), warp::shuffle_f32(turn.1, from)];
                    x = turn_back(x, turn);
                    y = turn_back(y, turn);
                }
                values[0][K] = convert::cvt_bf16x2_f32(x.0, x.1);
                values[1][K] = convert::cvt_bf16x2_f32(y.0, y.1);
                each!(H in [0 1] {
                    let (a, b) = convert::cvt_f32x2_bf16x2(values[H][K]);
                    largest[H] = largest[H].max(a.abs().max(b.abs()));
                });
            });
            each!(H in [0 1] {
                let column = warp * 64 + B * 16 + t;
                if out.len() > 0 {
                    each!(K in [0 1 2 3] {
                        put!(out, (head + group + 8 * H) * 256 + column + K * 4, values[H][K]);
                    });
                }
                if asked {
                    let mut most = largest[H];
                    most = most.max(warp::shuffle_xor_f32(most, 1));
                    most = most.max(warp::shuffle_xor_f32(most, 2));
                    let scale = scale_for_fp8(most);
                    let by = inverse(scale);
                    each!(K in [0 1 2 3] {
                        let (a, b) = convert::cvt_f32x2_bf16x2(values[H][K]);
                        let two = fp8_pair(a * by, b * by);
                        unsafe { (*its_codes)[(group + 8 * H) * 256 + column + K * 4] = two };
                    });
                    if t == 0 {
                        unsafe { (*its_scales)[(group + 8 * H) * 16 + warp * 4 + B] = scale as u8 };
                    }
                }
            });
        });
        if asked {
            thread::sync_threads();
            each!(K in [0 1 2 3] {
                let u = K * 128 + thread;
                unsafe { store4(place!(codes, head * 32 + u, 1), *(its_codes as *const Quad).add(u), drop) };
            });
            if thread < 16 {
                unsafe { store4(place!(scales, head + thread, 1), *(its_scales as *const Quad).add(thread), drop) };
            }
        }
    }
}
