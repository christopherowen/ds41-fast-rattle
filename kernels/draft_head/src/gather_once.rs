//! The shortlist for a draft with Gumbel noise. Each rank lists its 64 best tokens for each depth, with their rows of
//! the Markov head. Then every rank scores all that were listed, so the ranks gather only once for all depths. A token
//! is chosen among the best sixteen, as without the shortlist.
//!
//! The paths and lines are those of include/ds41_dspark_gumbel_1ag.cuh of ds41-fast, at the commit in upstreams.json.
//! A listed token is `Listed` of shortlist.rs: a token, its logit, the scale of its row, and the row in int8.

use crate::candidates::{Candidates, NONE, Rest, inverse};
use crate::values::{dot, from_int8, of_bf16, times_less};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::{Grid, put};

/// Values of a row of the Markov head.
const WIDE: usize = 256;
/// Tokens that a rank lists for each depth, and that all four ranks list.
const EACH: usize = 64;
const ALL: usize = 4 * EACH;
/// Tiles of the rank's vocabulary, and the tokens of one.
const TILES: usize = 16;
const TILE: usize = 2048;
/// The bits of a key that hold a token.
const BITS: u32 = 17;

/// `key` (include/ds41_dspark_gumbel_1ag.hpp:43): a logit and a token as one number, so that the greater logit has the
/// greater number, and of the same logits the lower token. Zero is no token, and what a logit gets that isn't finite.
#[inline(always)]
fn key(value: f32, token: i32) -> u64 {
    let bits = value.to_bits();
    if bits & 0x7FFF_FFFF >= 0x7F80_0000 || token < 0 {
        return 0;
    }
    let bits = if bits << 1 == 0 { 0 } else { bits };
    let ordered = if bits >> 31 != 0 { !bits } else { bits ^ 0x8000_0000 };
    (ordered as u64) << BITS | ((1 << BITS) - 1 - token as u32) as u64
}

/// The token of a key, or -1.
#[inline(always)]
fn token_of(key: u64) -> i32 {
    if key == 0 { -1 } else { ((1 << BITS) - 1 - (key as u32 & ((1 << BITS) - 1))) as i32 }
}

/// The logit of a key.
#[inline(always)]
fn value_of(key: u64) -> f32 {
    let ordered = (key >> BITS) as u32;
    f32::from_bits(if ordered >> 31 != 0 { ordered ^ 0x8000_0000 } else { !ordered })
}

/// Sorts `$n` keys of the block's memory, the greatest first. A thread compares `$each` pairs in each step. The C++ has
/// a radix sort of CUB here. Keys that are the same can't be told apart, so any sort gives the same.
macro_rules! sort {
    ($keys:ident, $n:expr, $each:expr, $thread:ident) => {
        let mut run = 2;
        while run <= $n {
            let mut apart = run / 2;
            while apart > 0 {
                let mut i = 0;
                while i < $each {
                    let pair = i * 256 + $thread;
                    if pair < $n / 2 {
                        let low = (pair & !(apart - 1)) * 2 + (pair & (apart - 1));
                        unsafe {
                            let (a, b) = ($keys[low], $keys[low + apart]);
                            if (low & run == 0) == (a < b) {
                                $keys[low] = b;
                                $keys[low + apart] = a;
                            }
                        }
                    }
                    i += 1;
                }
                thread::sync_threads();
                apart /= 2;
            }
            run *= 2;
        }
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `select_tiles` (:12): the keys of the 64 best logits of a tile of the vocabulary, sorted.
    /// `best_of_tiles` reads those of all 16 tiles, so that one without tokens has to write its zeros too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        16 <= grid.x, vocabulary <= 2048 * grid.x, logits.len() <= vocabulary * grid.y,
    ))]
    pub fn best_of_tile(logits: &[f32], mut out: DisjointSlice<u64, Grid>, vocabulary: u32) {
        static mut KEYS: SharedArray<u64, TILE> = SharedArray::UNINIT;
        let _ = launch;
        let (tile, depth) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        let thread = thread::threadIdx_x() as usize;
        let vocabulary = vocabulary as usize;
        let mut i = 0;
        #[unroll]
        while i < TILE / 256 {
            let at = tile * TILE + thread + 256 * i;
            let it = if at < vocabulary { key(logits[depth * vocabulary + at], at as i32) } else { 0 };
            unsafe { KEYS[thread + 256 * i] = it };
            i += 1;
        }
        thread::sync_threads();
        sort!(KEYS, TILE, TILE / 512, thread);
        if thread < EACH {
            let it = unsafe { KEYS[thread] };
            put!(out, (depth * TILES + tile) * EACH + thread, it);
        }
    }

    /// `pack_rows` (:26): the 64 best of the tiles' tokens, each with its logit, its row of the Markov head and the
    /// row's scale. What it writes is a `Listed`, as sixteen bytes and the row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (out.len() <= 64 * grid.x))]
    pub fn best_of_tiles(
        keys: &[u64], head: &[u128], scales: &[f32], mut out: DisjointSlice<[u128; 17]>, first_token: u32,
    ) {
        static mut KEYS: SharedArray<u64, { TILES * EACH }> = SharedArray::UNINIT;
        let _ = launch;
        let (depth, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let mut i = 0;
        #[unroll]
        while i < TILES * EACH / 256 {
            unsafe { KEYS[thread + 256 * i] = keys[(depth * TILES * EACH) + thread + 256 * i] };
            i += 1;
        }
        thread::sync_threads();
        sort!(KEYS, TILES * EACH, TILES * EACH / 512, thread);
        let part = thread % 16;
        let mut i = thread / 16;
        while i < EACH {
            let key = unsafe { KEYS[i] };
            let token = token_of(key);
            let to = depth * EACH + i;
            assert!(to < out.len());
            let it = unsafe { &raw mut (*out.as_mut_ptr().add(to)) } as *mut u128;
            if part == 0 {
                let mut first = -1i32 as u32 as u128 | (NONE.to_bits() as u128) << 32;
                if token >= 0 {
                    let scale = scales[token as usize].to_bits() as u128;
                    let value = value_of(key).to_bits() as u128;
                    first = (first_token + token as u32) as u128 | value << 32 | scale << 64;
                }
                unsafe { *it = first };
            }
            let row = if token < 0 { 0 } else { head[token as usize * 16 + part] };
            unsafe { *it.add(1 + part) = row };
            i += 16;
        }
    }

    /// `score_rows` (:55): the keys of all ranks' listed tokens of a depth, now with what the Markov head adds to their
    /// logits after the last token. A warp takes a token.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (out.len() <= 8 * grid.x))]
    pub fn score_listed(
        listed: &[[u64; 34]], previous: &[i32], embedding: &[u16], mut out: DisjointSlice<u64>, depths: u32, depth: u32,
        base_scale: f32, scale: f32,
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (at, lane) = (thread::blockIdx_x() as usize * 8 + thread / 32, thread % 32);
        let it = &listed[(at / EACH * depths as usize + depth as usize) * EACH + at % EACH];
        let token = previous[0];
        let mut sum = 0.0f32;
        if token >= 0 && (token as usize) < embedding.len() / WIDE {
            let row = it[2 + lane];
            let from = token as usize * WIDE + lane * 8;
            let value = |k: usize| of_bf16(embedding[from + k]);
            let values = [value(0), value(1), value(2), value(3), value(4), value(5), value(6), value(7)];
            sum = dot(sum, values, from_int8(row as u32, (row >> 32) as u32));
            let mut by = 16;
            while by > 0 {
                sum += warp::shuffle_xor_f32(sum, by);
                by >>= 1;
            }
        }
        if lane == 0 {
            let logit = f32::from_bits((it[0] >> 32) as u32);
            let by_row = f32::from_bits(it[1] as u32);
            put!(out, at, key(logit.mul_add(base_scale, sum * by_row * scale), it[0] as i32));
        }
    }

    /// `pack_top16` (:78): sorts the keys of a depth and packs the best sixteen as if the four ranks had sent their
    /// best 12, 2, 1 and 1. The first list also says what the other keys weigh.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn pack_listed(keys: &[u64], temperatures: &[f32], mut out: DisjointSlice<Candidates>) {
        static mut KEYS: SharedArray<u64, ALL> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        unsafe { KEYS[thread] = keys[thread] };
        thread::sync_threads();
        sort!(KEYS, ALL, 1, thread);
        let (own, last) = unsafe { (KEYS[thread], KEYS[16]) };
        let by = inverse(temperatures[0]);
        let most = if last != 0 { value_of(last) * by } else { NONE };
        let mut sum = 0.0f32;
        if thread >= 16 && own != 0 {
            sum = times_less(value_of(own), by, most).exp();
        }
        let mut apart = 16;
        while apart > 0 {
            sum += warp::shuffle_down_f32(sum, apart);
            apart >>= 1;
        }
        if thread % 32 == 0 {
            unsafe { SUMS[thread / 32] = sum };
        }
        thread::sync_threads();
        if thread < 4 {
            let (first, count) = match thread {
                0 => (0, 12),
                1 => (12, 2),
                _ => (12 + thread, 1),
            };
            let mut it = Candidates { values: [f32::MIN; 12], tokens: [-1; 12], rest: Rest::none(by) };
            let mut i = 0;
            #[unroll]
            while i < 12 {
                if i < count {
                    let key = unsafe { KEYS[first + i] };
                    it.tokens[i] = token_of(key);
                    it.values[i] = if key != 0 { value_of(key) } else { NONE };
                }
                i += 1;
            }
            if thread == 0 {
                let mut total = 0.0f32;
                let mut i = 0;
                #[unroll]
                while i < 8 {
                    total += unsafe { SUMS[i] };
                    i += 1;
                }
                (it.rest.most, it.rest.sum) = (most, total);
            }
            it.rest.finish();
            put!(out, thread, it);
        }
    }
}
