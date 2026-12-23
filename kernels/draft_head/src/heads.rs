//! The drafter's head: rows of bf16 times the matrix that makes the logits, which is kept in fewer bits. One to eight
//! rows go through it a row of the matrix at a time, and more of them go to the tensor cores.
//!
//! The matrix comes in four forms. int8 has a scale for each row. The packed one of seven bits holds the same values,
//! and corrects those that need the eighth. The draft one of five bits is near them, and then the best four of each 256
//! tokens get their exact logits. int4 has another scale for each 32 values.
//!
//! The paths and lines are those of include/ds41_dspark_int8_head.cuh of ds41-fast, at the commit in upstreams.json.

use crate::hint;
use cuda_core::DeviceCopy;
use cuda_device::bf16x2::{mul_bf16x2, sub_bf16x2};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, prmt, thread, warp, wmma,
};
use ds41_common::{NOTHING, Quad, put};

/// `Tile` (include/ds41_dspark_packed_head.hpp:47), for 512 values of the packed matrix: which of the 32 lanes have a
/// value that seven bits don't hold, and where the corrections start.
#[repr(C, align(8))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Tile {
    pub mask: u32,
    pub offset: u32,
}

/// `Draft5Tile` (include/ds41_dspark_packed_head.hpp:96), 512 values of the draft matrix: 16 codes of four bits for
/// each lane, and its step, with one value that is exact and where that is.
#[repr(C, align(8))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Draft5 {
    pub codes: [[u32; 2]; 32],
    pub meta: [u16; 32],
}

/// The four bytes of a word as numbers with a sign.
#[inline(always)]
fn signed(word: u32) -> [f32; 4] {
    [word as i8 as f32, (word >> 8) as i8 as f32, (word >> 16) as i8 as f32, (word >> 24) as i8 as f32]
}

/// Eight values of the matrix, from two words of int8.
#[inline(always)]
fn from_int8(low: u32, high: u32) -> [f32; 8] {
    let ([a, b, c, d], [e, f, g, h]) = (signed(low), signed(high));
    [a, b, c, d, e, f, g, h]
}

/// Eight values of the matrix, from a word of codes for -8 to 7.
#[inline(always)]
fn from_int4(word: u32) -> [f32; 8] {
    let one = |at: u32| ((word >> (4 * at) & 15) as i32 - 8) as f32;
    [one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7)]
}

/// The sum of eight products, from the last to the first.
#[inline(always)]
fn dot(w: [f32; 8], x: Quad) -> f32 {
    let (a, b) = convert::cvt_f32x2_bf16x2(x.0);
    let (c, d) = convert::cvt_f32x2_bf16x2(x.1);
    let (e, f) = convert::cvt_f32x2_bf16x2(x.2);
    let (g, h) = convert::cvt_f32x2_bf16x2(x.3);
    let sum = w[5].mul_add(f, w[6].mul_add(g, w[7] * h));
    w[0].mul_add(a, w[1].mul_add(b, w[2].mul_add(c, w[3].mul_add(d, w[4].mul_add(e, sum)))))
}

/// `decode_draft5_lane` (include/ds41_dspark_packed_head.hpp:142): a lane's sixteen values as int8.
#[inline(always)]
fn decode5(tile: &Draft5, lane: usize) -> [u32; 4] {
    let [a, b] = tile.codes[lane];
    let meta = tile.meta[lane] as u32;
    let step = (meta & 15) + 1;
    let place = meta >> 4 & 15;
    let patch = (meta >> 8) << (8 * (place & 3));
    let bias = (128 - 8 * step).wrapping_mul(0x0101_0101);
    let expand = |codes: u32, word: u32| {
        ((codes & 0x0F0F_0F0F).wrapping_mul(step).wrapping_add(bias) ^ 0x8080_8080)
            | if place / 4 == word { patch } else { 0 }
    };
    [expand(a, 0), expand(b, 1), expand(a >> 4, 2), expand(b >> 4, 3)]
}

/// `spread`: gives each of four nibbles a byte.
#[inline(always)]
fn spread(x: u32) -> u32 {
    let x = (x | x << 8) & 0x00FF_00FF;
    (x | x << 4) & 0x0F0F_0F0F
}

/// `decode_lane<7>` (include/ds41_dspark_packed_head.hpp:177): a lane's sixteen values as int8. `low` has six bits of
/// each, `seventh` the next one, and the top one is the same as that but where the tile says so.
#[inline(always)]
fn decode7(tile: Tile, at: usize, low: &[u32], seventh: &[u16], patches: &[u16], lane: usize) -> [u32; 4] {
    let (a, b, c) = (low[at * 96 + lane], low[at * 96 + lane + 32], low[at * 96 + lane + 64]);
    let d = (a & 0xC0C0_C0C0) >> 6 | (b & 0xC0C0_C0C0) >> 4 | (c & 0xC0C0_C0C0) >> 2;
    let plane = spread(seventh[at * 32 + lane] as u32);
    let mut patch = 0;
    if tile.mask >> lane & 1 != 0 {
        let before = (tile.mask & ((1u32 << lane) - 1)).count_ones();
        patch = spread(patches[(tile.offset + before) as usize] as u32);
    }
    let restore = |low: u32, word: u32| {
        let a = low | plane << (6 - word) & 0x4040_4040;
        (a | (a & 0x4040_4040) << 1) ^ (patch << (7 - word) & 0x8080_8080)
    };
    [
        restore(a & 0x3F3F_3F3F, 0),
        restore(b & 0x3F3F_3F3F, 1),
        restore(c & 0x3F3F_3F3F, 2),
        restore(d, 3),
    ]
}

/// Adds a warp's values up in its first lane.
#[inline(always)]
fn sum_of_warp(value: f32) -> f32 {
    let value = value + warp::shuffle_down_f32(value, 16);
    let value = value + warp::shuffle_down_f32(value, 8);
    let value = value + warp::shuffle_down_f32(value, 4);
    let value = value + warp::shuffle_down_f32(value, 2);
    value + warp::shuffle_down_f32(value, 1)
}

/// What the rank-16 adapter adds to a logit (`res16_apply_u4_f32`, include/ds41_res16_adapter.hpp:1620): `by` times the
/// tanh of a row of `u` times a row of `h`.
#[inline(always)]
fn adapt(value: f32, u: &[u128], h: &[f32], by: &[f32], row: usize, column: usize) -> f32 {
    let by = by[row];
    if by == 0.0 {
        return value;
    }
    let keep = hint::evict_last();
    let (a, b) = (hint::load4(&u[2 * column], keep), hint::load4(&u[2 * column + 1], keep));
    let h = &h[row * 16..row * 16 + 16];
    let two = |word: u32, at: usize| {
        let (low, high) = convert::cvt_f32x2_bf16x2(word);
        low.mul_add(h[at], high * h[at + 1])
    };
    let first = (two(a[0], 0) + two(a[1], 2)) + (two(a[2], 4) + two(a[3], 6));
    let second = (two(b[0], 8) + two(b[1], 10)) + (two(b[2], 12) + two(b[3], 14));
    by.mul_add((first + second).tanh(), value)
}

/// Two int8 as bf16. 0x43 before the seven low bits of a byte is 128 more than those, and before the sign it is 128, or
/// 256 for a negative one.
#[inline(always)]
fn two_of_int8(bytes: u32) -> u32 {
    let both = prmt::prmt(bytes, 0x4343, 0x5140);
    sub_bf16x2(both & 0xFF7F_FF7F, both & 0xFF80_FF80)
}

/// Eight int8 as bf16.
#[inline(always)]
fn eight_of_int8(low: u32, high: u32) -> Quad {
    Quad(two_of_int8(low), two_of_int8(low >> 16), two_of_int8(high), two_of_int8(high >> 16))
}

/// Two codes of int4 as bf16, by the same means.
#[inline(always)]
fn two_of_int4(codes: u32) -> u32 {
    sub_bf16x2(0x4300_4300 | codes & 0x0F | (codes & 0xF0) << 12, 0x4308_4308)
}

/// Eight codes of int4 as bf16.
#[inline(always)]
fn eight_of_int4(word: u32) -> Quad {
    Quad(two_of_int4(word), two_of_int4(word >> 8), two_of_int4(word >> 16), two_of_int4(word >> 24))
}

/// How a build kernel reads a value of the int8 matrix: from bytes, or from two planes of nibbles. The high one has the
/// sign turned over.
macro_rules! value {
    (whole, $from:ident, $low:ident, $at:expr) => {
        $from[$at] as i8 as i32
    };
    (split, $from:ident, $low:ident, $at:expr) => {{
        let (at, shift) = ($at / 2, $at % 2 * 4);
        (($from[at] >> shift & 15) << 4 | $low[at] >> shift & 15) as i8 as i32 ^ -128
    }};
}

/// `dspark_int4_build_from_int8_kernel` (:358) and `dspark_int4_build_from_split_nibble_kernel` (:403): make the int4
/// matrix and the greatest value of each 32 from the int8 one. The C++ finds the greatest value by shuffles.
macro_rules! build_int4 {
    ($name:ident, $of:ident, $bytes:literal, $low:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                from.len() == $bytes * n, low.len() == $low * n, to.len() == 2560 * n, scales.len() == 160 * n,
            ))]
            pub fn $name(from: &[u8], low: &[u8], mut to: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, n: u32) {
                let _ = (launch, low);
                let row = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize % 32;
                if row >= n as usize {
                    return;
                }
                let mut group = thread::threadIdx_x() as usize / 32;
                while group < 160 {
                    let at = row * 5120 + group * 32 + lane;
                    let value: i32 = value!($of, from, low, at);
                    let most = warp::redux_sync_max_i32(u32::MAX, value.abs());
                    let mut code = 8;
                    if most > 0 {
                        let nearest = (value as f32 * (7.0 / most as f32)).round_ties_even() as i32;
                        code = (nearest.clamp(-7, 7) + 8) as u32;
                    }
                    let next = warp::shuffle_down(code, 1);
                    if lane % 2 == 0 {
                        put!(to, at / 2, (code | next << 4) as u8);
                    }
                    if lane == 0 {
                        put!(scales, row * 160 + group, most as u8);
                    }
                    group += 8;
                }
            }
        }
    };
}
build_int4!(build_int4, whole, 5120, 0);
build_int4!(build_int4_split, split, 2560, 2560);

/// `$m` rows of `x` times a row of the matrix for each warp. `$exact` is true if there are `$m` rows, and not fewer.
macro_rules! rows {
    // `dspark_int8_head_gemv_kernel<M, EXACT_M, 0>` (:1112), for int8. It may add the adapter's part.
    (int8, $name:ident, $m:literal, $exact:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                m <= $m, x.len() == 640 * m, w.len() == 320 * n, scales.len() == n, y.len() == m * n,
            ))]
            pub fn $name(
                x: &[Quad], w: &[u128], scales: &[f32], mut y: DisjointSlice<f32>, u: &[u128], h: &[f32], by: &[f32],
                m: u32, n: u32,
            ) {
                let _ = launch;
                let (lane, m, n) = (thread::threadIdx_x() as usize, m as usize, n as usize);
                let row = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if row >= n {
                    return;
                }
                let first = hint::evict_first();
                let mut sums = [0.0f32; $m];
                let mut next = hint::load4(&w[row * 320 + lane], first);
                let mut at = lane;
                while at < 320 {
                    let now = next;
                    if at + 32 < 320 {
                        next = hint::load4(&w[row * 320 + at + 32], first);
                    }
                    let (a, b) = (from_int8(now[0], now[1]), from_int8(now[2], now[3]));
                    let mut i = 0;
                    #[unroll]
                    while i < $m {
                        if $exact || i < m {
                            sums[i] += dot(a, x[i * 640 + 2 * at]);
                            sums[i] += dot(b, x[i * 640 + 2 * at + 1]);
                        }
                        i += 1;
                    }
                    at += 32;
                }
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if $exact || i < m {
                        let sum = sum_of_warp(sums[i]);
                        if lane == 0 {
                            let mut value = sum * scales[row];
                            if by.len() > 0 {
                                value = adapt(value, u, h, by, i, row);
                            }
                            put!(y, i * n + row, value);
                        }
                    }
                    i += 1;
                }
            }
        }
    };
    // `dspark_int8_head_gemv_kernel<M, true, 5>` (:1112), for the draft matrix.
    (draft, $name:ident, $m:literal, $exact:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 6)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 640 * $m, tiles.len() == 10 * n, scales.len() == n, y.len() == $m * n,
            ))]
            pub fn $name(x: &[Quad], tiles: &[Draft5], scales: &[f32], mut y: DisjointSlice<f32>, n: u32) {
                let _ = launch;
                let (lane, n) = (thread::threadIdx_x() as usize, n as usize);
                let row = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if row >= n {
                    return;
                }
                let mut sums = [0.0f32; $m];
                let mut tile = 0;
                #[unroll(2)]
                while tile < 10 {
                    let now = decode5(&tiles[row * 10 + tile], lane);
                    let (a, b) = (from_int8(now[0], now[1]), from_int8(now[2], now[3]));
                    let at = 2 * (tile * 32 + lane);
                    let mut i = 0;
                    #[unroll]
                    while i < $m {
                        sums[i] += dot(a, x[i * 640 + at]);
                        sums[i] += dot(b, x[i * 640 + at + 1]);
                        i += 1;
                    }
                    tile += 1;
                }
                let mut i = 0;
                #[unroll]
                while i < $m {
                    let sum = sum_of_warp(sums[i]);
                    if lane == 0 {
                        put!(y, i * n + row, sum * scales[row]);
                    }
                    i += 1;
                }
            }
        }
    };
    // `dspark_int8_head_gemv_kernel<M, true, 7>` (:1112), for the packed matrix.
    (packed, $name:ident, $m:literal, $exact:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 6)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                x.len() == 640 * $m, tiles.len() == 10 * n, scales.len() == n, y.len() == $m * n,
            ))]
            pub fn $name(
                x: &[Quad], tiles: &[Tile], low: &[u32], seventh: &[u16], patches: &[u16], scales: &[f32],
                mut y: DisjointSlice<f32>, n: u32,
            ) {
                let _ = launch;
                let (lane, n) = (thread::threadIdx_x() as usize, n as usize);
                let row = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if row >= n {
                    return;
                }
                // The first ten lanes load a tile's head each, and give it to the others when it is its turn.
                let mine = tiles[row * 10 + if lane < 10 { lane } else { 0 }];
                let mut sums = [0.0f32; $m];
                let mut tile = 0;
                #[unroll(2)]
                while tile < 10 {
                    let head = Tile {
                        mask: warp::shuffle(mine.mask, tile as u32),
                        offset: warp::shuffle(mine.offset, tile as u32),
                    };
                    let now = decode7(head, row * 10 + tile, low, seventh, patches, lane);
                    let (a, b) = (from_int8(now[0], now[1]), from_int8(now[2], now[3]));
                    let at = 2 * (tile * 32 + lane);
                    let mut i = 0;
                    #[unroll]
                    while i < $m {
                        sums[i] += dot(a, x[i * 640 + at]);
                        sums[i] += dot(b, x[i * 640 + at + 1]);
                        i += 1;
                    }
                    tile += 1;
                }
                let mut i = 0;
                #[unroll]
                while i < $m {
                    let sum = sum_of_warp(sums[i]);
                    if lane == 0 {
                        put!(y, i * n + row, sum * scales[row]);
                    }
                    i += 1;
                }
            }
        }
    };
}
rows!(draft, draft_rows1, 1, true);
rows!(draft, draft_rows2, 2, true);
rows!(draft, draft_rows3, 3, true);
rows!(draft, draft_rows4, 4, true);
rows!(draft, draft_rows5, 5, true);
rows!(draft, draft_rows6, 6, true);
rows!(draft, draft_rows7, 7, true);
rows!(draft, draft_rows8, 8, true);
rows!(packed, packed_rows1, 1, true);
rows!(packed, packed_rows2, 2, true);
rows!(packed, packed_rows3, 3, true);
rows!(packed, packed_rows4, 4, true);
rows!(packed, packed_rows5, 5, true);
rows!(packed, packed_rows6, 6, true);
rows!(packed, packed_rows7, 7, true);
rows!(packed, packed_rows8, 8, true);
rows!(int8, int8_rows1, 1, true);
rows!(int8, int8_rows4, 4, false);
rows!(int8, int8_rows5, 5, true);
rows!(int8, int8_rows6, 6, true);
rows!(int8, int8_rows7, 7, true);
rows!(int8, int8_rows8, 8, false);

#[cuda_module]
mod kernels {
    use super::*;

    /// `dspark_int8_head_gemv_kernel<1, true, 7, true>` (:1112): finds the best four of each 256 draft logits, and puts
    /// the exact ones in their place, from the packed matrix. A block has 256 tokens of a row of `x`, and a warp one of
    /// the four.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 6)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        x.len() == 640 * m, tiles.len() == 10 * n, scales.len() == n, y.len() == m * n,
    ))]
    pub fn refine_best(
        x: &[Quad], tiles: &[Tile], low: &[u32], seventh: &[u16], patches: &[u16], scales: &[f32],
        mut y: DisjointSlice<f32>, m: u32, n: u32,
    ) {
        static mut CHOSEN: SharedArray<i32, 4> = SharedArray::UNINIT;
        let _ = launch;
        let (lane, warp) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let (m, n) = (m as usize, n as usize);
        let of = thread::blockIdx_y() as usize;
        if of >= m {
            return;
        }
        let start = thread::blockIdx_x() as usize * 256;
        if warp == 0 {
            // `score_key`: a logit's bits as an integer in the same order, with one key for both zeros.
            let mut keys = [i32::MIN; 8];
            let mut j = 0;
            #[unroll]
            while j < 8 {
                let token = start + j * 32 + lane;
                if token < n {
                    assert!(of * n + token < y.len());
                    let bits = unsafe { *y.get_unchecked_mut(of * n + token) }.to_bits();
                    keys[j] = if bits << 1 == 0 {
                        0
                    } else if bits >> 31 != 0 {
                        (bits ^ 0x7FFF_FFFF) as i32
                    } else {
                        bits as i32
                    };
                }
                j += 1;
            }
            let mut place = 0;
            while place < 4 {
                let (mut best, mut token) = (i32::MIN, i32::MAX);
                let mut j = 0;
                #[unroll]
                while j < 8 {
                    if keys[j] > best {
                        best = keys[j];
                        token = (start + j * 32 + lane) as i32;
                    }
                    j += 1;
                }
                let most = warp::redux_sync_max_i32(u32::MAX, best);
                let chosen = warp::redux_sync_min_i32(u32::MAX, if best == most { token } else { i32::MAX });
                if lane == 0 {
                    unsafe { CHOSEN[place] = chosen };
                }
                let mut j = 0;
                #[unroll]
                while j < 8 {
                    if (start + j * 32 + lane) as i32 == chosen {
                        keys[j] = i32::MIN;
                    }
                    j += 1;
                }
                place += 1;
            }
        }
        thread::sync_threads();
        let row = unsafe { CHOSEN[warp] } as usize;
        if row >= n {
            return;
        }
        let mine = tiles[row * 10 + if lane < 10 { lane } else { 0 }];
        let mut sum = 0.0f32;
        let mut tile = 0;
        #[unroll(2)]
        while tile < 10 {
            let head = Tile {
                mask: warp::shuffle(mine.mask, tile as u32),
                offset: warp::shuffle(mine.offset, tile as u32),
            };
            let now = decode7(head, row * 10 + tile, low, seventh, patches, lane);
            let at = of * 640 + 2 * (tile * 32 + lane);
            sum += dot(from_int8(now[0], now[1]), x[at]);
            sum += dot(from_int8(now[2], now[3]), x[at + 1]);
            tile += 1;
        }
        let sum = sum_of_warp(sum);
        if lane == 0 {
            put!(y, of * n + row, sum * scales[row]);
        }
    }

    /// `dspark_int4_head_gemv_kernel<1, true>` (:453): a row of `x` times a row of the int4 matrix for each warp.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 8)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        x.len() == 640, w.len() == 160 * n, groups.len() == 160 * n, scales.len() == n, y.len() == n,
    ))]
    pub fn int4_rows1(
        x: &[Quad], w: &[u128], groups: &[u8], scales: &[f32], mut y: DisjointSlice<f32>, n: u32,
    ) {
        let _ = launch;
        let lane = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
        if row >= n as usize {
            return;
        }
        let first = hint::evict_first();
        let mut sum = 0.0f32;
        let mut next = hint::load4(&w[row * 160 + lane], first);
        let mut next_by = hint::load_u8(&groups[row * 160 + lane], first);
        let mut at = lane;
        while at < 160 {
            let (now, by) = (next, next_by);
            if at + 32 < 160 {
                next = hint::load4(&w[row * 160 + at + 32], first);
                next_by = hint::load_u8(&groups[row * 160 + at + 32], first);
            }
            let of_group = 0.0 + dot(from_int4(now[0]), x[4 * at]);
            let of_group = of_group + dot(from_int4(now[1]), x[4 * at + 1]);
            let of_group = of_group + dot(from_int4(now[2]), x[4 * at + 2]);
            let of_group = of_group + dot(from_int4(now[3]), x[4 * at + 3]);
            sum = (by as f32).mul_add(of_group, sum);
            at += 32;
        }
        let sum = sum_of_warp(sum);
        if lane == 0 {
            put!(y, row, sum * (scales[row] * (1.0 / 7.0)));
        }
    }

    /// `dspark_int4_head_mma_kernel` (:560): up to eight rows of `x` times 32 rows of the int4 matrix, 64 values of
    /// each at a time. `X` and `W` have two halves, and the kernel fills one while it multiplies the other. A group of
    /// 32 has its own sum, which then counts as many times as the group's greatest value says.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        m <= 8, x.len() == 640 * m, w.len() == 160 * n, groups.len() == 160 * n, scales.len() == n, y.len() == m * n,
    ))]
    pub fn int4_small(
        x: &[Quad], w: &[u128], groups: &[u8], scales: &[f32], mut y: DisjointSlice<f32>, m: u32, n: u32,
    ) {
        static mut X: SharedArray<Quad, 256, 16> = SharedArray::UNINIT;
        static mut W: SharedArray<Quad, 512, 16> = SharedArray::UNINIT;
        static mut BY: SharedArray<u8, 256, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (m, n) = (m as usize, n as usize);
        let first_column = thread::blockIdx_x() as usize * 32;
        if first_column >= n {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        // A thread has 32 values each of two rows of the matrix.
        let (upper, part) = (thread / 8, thread % 8);
        let lower = upper + 16;
        let first = hint::evict_first();
        if thread < 64 {
            unsafe {
                X[64 + thread] = NOTHING;
                X[192 + thread] = NOTHING;
            }
        }
        /// Loads the part of 256 values that starts at `$step` times that.
        macro_rules! load {
            ($row:ident, $step:expr) => {{
                let row = first_column + $row;
                if row < n {
                    let at = row * 160 + $step * 8 + part;
                    (hint::load4(&w[at], first), hint::load_u8(&groups[at], first))
                } else {
                    ([0; 4], 0)
                }
            }};
        }
        /// Fills half `$stage` with 64 values of each row: those of `x` from memory, and the matrix's from `$from`.
        macro_rules! fill {
            ($stage:expr, $k:expr, $side:expr, $from:ident) => {
                if thread < 64 {
                    let (row, c) = (thread / 8, thread % 8);
                    let value = if row < m { x[row * 640 + $k * 8 + c] } else { NOTHING };
                    unsafe { X[$stage * 128 + row * 8 + (c ^ row)] = value };
                }
                if part / 2 == $side {
                    fill!(row $stage, upper, $from[0].0);
                    fill!(row $stage, lower, $from[1].0);
                }
            };
            (row $stage:expr, $row:ident, $of:expr) => {
                let (to, turn, words) = ($stage * 256 + $row * 8, $row % 8, $of);
                let c = part % 2 * 4;
                unsafe {
                    W[to + (c ^ turn)] = eight_of_int4(words[0]);
                    W[to + (c + 1 ^ turn)] = eight_of_int4(words[1]);
                    W[to + (c + 2 ^ turn)] = eight_of_int4(words[2]);
                    W[to + (c + 3 ^ turn)] = eight_of_int4(words[3]);
                }
            };
        }
        macro_rules! set_scales {
            ($from:ident) => {
                unsafe {
                    BY[upper * 8 + part] = $from[0].1 as u8;
                    BY[lower * 8 + part] = $from[1].1 as u8;
                }
            };
        }
        let (g, t) = (lane / 4, lane % 4);
        let (mut left, mut right) = (0.0f32, 0.0f32);
        let mut now = [load!(upper, 0), load!(lower, 0)];
        set_scales!(now);
        fill!(0, 0, 0, now);
        thread::sync_threads();
        let mut step = 0;
        while step < 20 {
            let mut next = now;
            if step + 1 < 20 {
                next = [load!(upper, step + 1), load!(lower, step + 1)];
            }
            let mut side = 0;
            while side < 4 {
                let stage = side % 2;
                if side < 3 {
                    fill!(1 - stage, step * 4 + side + 1, side + 1, now);
                }
                let mut group = 0;
                #[unroll]
                while group < 2 {
                    let mut sums = [0.0f32; 4];
                    let mut k = 0;
                    #[unroll]
                    while k < 2 {
                        let c = group * 4 + k * 2;
                        let row = lane % 16;
                        let at = stage * 128 + row * 8 + (c + lane / 16 ^ row % 8);
                        let a = unsafe { wmma::ldmatrix_x4(&raw const X[at] as *const u32) };
                        let row = warp * 8 + lane % 8;
                        let at = stage * 256 + row * 8 + (c + lane / 8 % 2 ^ row % 8);
                        let b = unsafe { wmma::ldmatrix_x2(&raw const W[at] as *const u32) };
                        sums = unsafe { wmma::mma_m16n8k16_f32_bf16(sums, a, b) };
                        k += 1;
                    }
                    let by = (warp * 8 + t * 2) * 8 + side * 2 + group;
                    let (by_left, by_right) = unsafe { (BY[by] as f32, BY[by + 8] as f32) };
                    left = by_left.mul_add(sums[0], left);
                    right = by_right.mul_add(sums[1], right);
                    group += 1;
                }
                thread::sync_threads();
                side += 1;
            }
            if step + 1 < 20 {
                set_scales!(next);
                fill!(0, step * 4 + 4, 0, next);
                thread::sync_threads();
            }
            now = next;
            step += 1;
        }
        if g < m {
            let column = first_column + warp * 8 + t * 2;
            if column < n {
                put!(y, g * n + column, left * (scales[column] * (1.0 / 7.0)));
            }
            if column + 1 < n {
                put!(y, g * n + column + 1, right * (scales[column + 1] * (1.0 / 7.0)));
            }
        }
    }
}

/// `dspark_int8_head_mma_kernel` (:1251) and `dspark_int4_head_mma_batched_kernel` (:752): `$m_tile` rows of `x` times
/// `$n_tile` rows of the matrix, 64 values of each at a time. With two stages, `X` and `W` have two halves, and the
/// kernel fills one while it multiplies the other. The int4 ones get their group's scale as they go into `W`, and only
/// the int8 ones may add the adapter's part.
macro_rules! tiles {
    (
        $name:ident, $int4:literal, $m_tile:literal, $n_tile:literal, $m_warps:literal, $n_warps:literal,
        $stages:literal, $threads:literal, $blocks:literal
    ) => {
        #[cuda_module]
        mod $name {
            use super::*;

            /// How many tiles of 16 by 8 a warp has.
            const ROWS: usize = $m_tile / $m_warps / 16;
            const COLUMNS: usize = $n_tile / $n_warps / 8;
            /// How many threads load a row of the matrix, sixteen bytes each, and how many of those a row has.
            const PARTS: usize = if $int4 { 4 } else { 8 };
            const LINE: usize = if $int4 { 160 } else { 320 };
            /// Whether a thread loads two rows, which are 32 apart.
            const TWO: bool = !$int4 && $n_tile == 64;
            const LOADERS: usize = if $int4 { 4 * $n_tile } else { 256 };

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 640 * m, scales.len() == n, y.len() == m * n,
            ))]
            pub fn $name(
                x: &[Quad], w: &[u128], groups: &[u8], scales: &[f32], mut y: DisjointSlice<f32>, u: &[u128], h: &[f32],
                by: &[f32], m: u32, n: u32,
            ) {
                static mut X: SharedArray<Quad, { $stages * $m_tile * 8 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<Quad, { $stages * $n_tile * 8 }, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let first_row = thread::blockIdx_y() as usize * $m_tile;
                let first_column = thread::blockIdx_x() as usize * $n_tile;
                if first_row >= m || first_column >= n {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let warp_row = warp / $n_warps * (16 * ROWS);
                let row = first_row + warp_row;
                let warp_column = warp % $n_warps * (8 * COLUMNS);
                let first = hint::evict_first();
                let part = thread % PARTS;

                /// Loads the thread's part of the 128 values from `128 * $step` on, for each of its rows, and the
                /// group's scale.
                macro_rules! load {
                    ($step:expr) => {{
                        let mut it = ([[0u32; 4]; 2], 0u32);
                        let row = first_column + thread / PARTS;
                        if thread < LOADERS && row < n {
                            let at = row * LINE + $step * PARTS + part;
                            it.0[0] = hint::load4(&w[at], first);
                            if $int4 {
                                it.1 = hint::load_u8(&groups[at], first);
                            }
                        }
                        if TWO && row + 32 < n {
                            it.0[1] = hint::load4(&w[(row + 32) * LINE + $step * PARTS + part], first);
                        }
                        it
                    }};
                }
                /// Fills stage `$stage` with the 64 values from `64 * $k` on, for each row of `x`.
                macro_rules! fill_x {
                    ($stage:expr, $k:expr) => {
                        let mut at = thread;
                        while at < $m_tile * 8 {
                            let (row, c) = (at / 8, at % 8);
                            let from = first_row + row;
                            let value = if from < m { x[from * 640 + $k * 8 + c] } else { NOTHING };
                            unsafe { X[$stage * ($m_tile * 8) + row * 8 + (c ^ row % 8)] = value };
                            at += $threads;
                        }
                    };
                }
                /// Fills stage `$stage` with one half of the 128 values that the threads have of each row.
                macro_rules! fill_w {
                    ($stage:expr, $half:expr, $from:ident) => {
                        if thread < LOADERS && part / (PARTS / 2) == $half {
                            let row = thread / PARTS;
                            let c = part % (PARTS / 2) * (16 / PARTS);
                            if $int4 {
                                let scale = ($from.1 as f32).to_bits() >> 16;
                                let scale = scale | scale << 16;
                                let scaled = |word: u32| {
                                    let Quad(a, b, c, d) = eight_of_int4(word);
                                    Quad(
                                        mul_bf16x2(a, scale), mul_bf16x2(b, scale),
                                        mul_bf16x2(c, scale), mul_bf16x2(d, scale),
                                    )
                                };
                                let words = $from.0[0];
                                fill_w!(put $stage, row, c, scaled(words[0]));
                                fill_w!(put $stage, row, c + 1, scaled(words[1]));
                                fill_w!(put $stage, row, c + 2, scaled(words[2]));
                                fill_w!(put $stage, row, c + 3, scaled(words[3]));
                            } else {
                                let words = $from.0[0];
                                fill_w!(put $stage, row, c, eight_of_int8(words[0], words[1]));
                                fill_w!(put $stage, row, c + 1, eight_of_int8(words[2], words[3]));
                            }
                            if TWO {
                                let words = $from.0[1];
                                fill_w!(put $stage, row + 32, c, eight_of_int8(words[0], words[1]));
                                fill_w!(put $stage, row + 32, c + 1, eight_of_int8(words[2], words[3]));
                            }
                        }
                    };
                    (put $stage:expr, $row:expr, $c:expr, $value:expr) => {
                        let row = $row;
                        let value = $value;
                        unsafe { W[$stage * ($n_tile * 8) + row * 8 + ($c ^ row % 8)] = value };
                    };
                }

                let mut now = load!(0);
                let mut sums = [[[0.0f32; 4]; COLUMNS]; ROWS];
                if $stages == 2 {
                    fill_x!(0, 0);
                    fill_w!(0, 0, now);
                    thread::sync_threads();
                }
                let mut step = 0;
                while step < 40 {
                    let mut next = now;
                    let mut half = 0;
                    #[unroll]
                    while half < 2 {
                        let k = 2 * step + half;
                        if $stages == 1 {
                            fill_x!(0, k);
                            fill_w!(0, half, now);
                            thread::sync_threads();
                        }
                        if half == 0 && step + 1 < 40 {
                            next = load!(step + 1);
                        }
                        if $stages == 2 && half == 0 {
                            fill_x!(1, k + 1);
                            fill_w!(1, 1, now);
                        }
                        if $stages == 2 && half == 1 && step + 1 < 40 {
                            fill_x!(0, k + 1);
                            fill_w!(0, 0, next);
                        }
                        let stage = if $stages == 2 { half } else { 0 };
                        let mut part = 0;
                        #[unroll]
                        while part < 4 && row < m {
                            let mut a = [[0u32; 4]; ROWS];
                            let mut i = 0;
                            #[unroll]
                            while i < ROWS {
                                if row + 16 * i < m {
                                    let r = warp_row + 16 * i + lane % 16;
                                    let at = stage * ($m_tile * 8) + r * 8 + (part * 2 + lane / 16 ^ r % 8);
                                    a[i] = unsafe { wmma::ldmatrix_x4(&raw const X[at] as *const u32) };
                                }
                                i += 1;
                            }
                            let mut j = 0;
                            #[unroll]
                            while j < COLUMNS {
                                let r = warp_column + 8 * j + lane % 8;
                                let at = stage * ($n_tile * 8) + r * 8 + (part * 2 + lane / 8 % 2 ^ r % 8);
                                let b = unsafe { wmma::ldmatrix_x2(&raw const W[at] as *const u32) };
                                let mut i = 0;
                                #[unroll]
                                while i < ROWS {
                                    if row + 16 * i < m {
                                        sums[i][j] = unsafe { wmma::mma_m16n8k16_f32_bf16(sums[i][j], a[i], b) };
                                    }
                                    i += 1;
                                }
                                j += 1;
                            }
                            part += 1;
                        }
                        thread::sync_threads();
                        half += 1;
                    }
                    now = next;
                    step += 1;
                }

                let mut j = 0;
                #[unroll]
                while j < COLUMNS {
                    let column = first_column + warp_column + 8 * j + lane % 4 * 2;
                    let mut i = 0;
                    #[unroll]
                    while i < ROWS {
                        let mut side = 0;
                        #[unroll]
                        while side < 4 {
                            let (row, column) = (row + 16 * i + lane / 4 + side / 2 * 8, column + side % 2);
                            if row < m && column < n {
                                let scale = if $int4 { scales[column] * (1.0 / 7.0) } else { scales[column] };
                                let mut value = sums[i][j][side] * scale;
                                if !$int4 && by.len() > 0 {
                                    value = adapt(value, u, h, by, row, column);
                                }
                                put!(y, row * n + column, value);
                            }
                            side += 1;
                        }
                        i += 1;
                    }
                    j += 1;
                }
            }
        }
    };
}
tiles!(int8_tiles16, false, 16, 64, 1, 8, 2, 256, 3);
tiles!(int8_tiles32, false, 32, 64, 2, 4, 2, 256, 3);
tiles!(int8_tiles48, false, 48, 64, 3, 4, 2, 384, 2);
tiles!(int8_tiles64, false, 64, 64, 4, 2, 2, 256, 3);
tiles!(int8_tiles80, false, 80, 32, 5, 2, 2, 320, 3);
tiles!(int8_tiles96, false, 96, 64, 6, 2, 1, 384, 2);
tiles!(int8_tiles112, false, 112, 64, 7, 2, 1, 448, 2);
tiles!(int8_tiles128, false, 128, 64, 4, 2, 1, 256, 3);
tiles!(int4_tiles16, true, 16, 64, 1, 8, 2, 256, 3);
tiles!(int4_tiles32, true, 32, 64, 2, 4, 2, 256, 3);
tiles!(int4_tiles48, true, 48, 64, 3, 4, 2, 384, 2);
tiles!(int4_tiles64, true, 64, 64, 4, 2, 2, 256, 3);
tiles!(int4_tiles80, true, 80, 32, 5, 2, 2, 320, 3);
tiles!(int4_tiles96, true, 96, 64, 6, 2, 2, 384, 2);
tiles!(int4_tiles112, true, 112, 64, 7, 2, 2, 448, 2);
tiles!(int4_tiles128, true, 128, 64, 4, 2, 2, 256, 3);
