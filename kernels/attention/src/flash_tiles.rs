//! Attention over the last 128 tokens and the 512 picked keys, as it was before the kernels of `flash`: the keys pass
//! through shared memory as bf16, 16 at a time, for 16 heads of one row. Where the number of heads isn't a multiple of
//! 16, each warp has a head to itself.
//!
//! The paths and lines are those of ds41-fast's src/runtime/11_csa2_flash_attn.cuh.

use crate::flash::{Entry, Keys, NOWHERE, RING, WINDOW, turn_back_joined};
use crate::prim::{exp, fp8, inverse, of_fp4, of_fp4_entry, of_fp8, pair, scale_for_fp8, sin_cos, two};
use crate::top_keys::SOURCES;
use crate::{each, weight};
use cuda_device::float::mul_rn_f32 as times;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// A row of a tile: 512 numbers in bf16, and eight more so that rows don't start in the same bank.
const ROW: usize = 65;
const NONE: f32 = f32::NEG_INFINITY;
/// Says that a key is in the compressed store. `RING` says that it is in the ring.
const STORE: u64 = 1 << 62;

type Tile = *mut [Quad; 16 * ROW];

/// Two numbers of a tile, or one.
#[inline(always)]
fn two_of(tile: Tile, row: usize, column: usize) -> u32 {
    unsafe { *((&raw const (*tile)[row * ROW + column / 8]) as *const u32).add(column % 8 / 2) }
}

#[inline(always)]
fn one_of(tile: Tile, row: usize, column: usize) -> u32 {
    unsafe { *((&raw const (*tile)[row * ROW + column / 8]) as *const u16).add(column % 8) as u32 }
}

/// Where a weight in bf16 is: 16 to a head. And two of them.
#[inline(always)]
fn weight_at(of: *mut [Quad; 32], head: usize, key: usize) -> *mut u16 {
    unsafe { ((&raw mut (*of)[head * 2 + key / 8]) as *mut u16).add(key % 8) }
}

#[inline(always)]
fn two_weights(of: *mut [Quad; 32], head: usize, key: usize) -> u32 {
    unsafe { *(weight_at(of, head, key) as *const u32) }
}

/// `rt_csa2_swa_flash_attn_tc_kernel` (:482): the attention of 16 heads of a row, or a part of it over every `splits`th
/// of its keys, which `join_tiles` puts together. Each warp has 64 of the 512 columns. The grid has
/// `heads / 16 * splits` blocks for each row, and those of the same heads follow one another.
#[cuda_module]
pub mod attend_in_tiles {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        splits >= 1, source <= 4, layer < layers, top_counts.len() == positions.len(),
        slots.len() == positions.len(), queries.len() == 64 * heads * positions.len(), heads * splits <= 16 * grid.x,
        positions.len() <= grid.y,
    ))]
    pub fn attend_in_tiles(
        queries: &[Quad], current: &[Quad], ring: &[Quad], before: &[i32], first: i32, entries: &[Entry], pages: &[i32],
        tops: &[i32], top_counts: &[i32], slots: &[i32], positions: &[i32], ring_slots: &[i32], wide: &[f32],
        narrow: &[u16], mut out: DisjointSlice<u32, Grid>, mut parts: DisjointSlice<u64, Grid>,
        mut shares: DisjointSlice<f32, Grid>, scale: f32, heads: u32, first_head: u32, layer: u32, layers: u32,
        source: u32, pages_per_slot: u32, splits: u32,
    ) {
        static mut QUERIES: SharedArray<Quad, 1040> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<Quad, 1040> = SharedArray::UNINIT;
        static mut DOTS: SharedArray<f32, 2048> = SharedArray::UNINIT;
        static mut HIGH: SharedArray<Quad, 32> = SharedArray::UNINIT;
        static mut LOW: SharedArray<Quad, 32> = SharedArray::UNINIT;
        static mut MOST: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut TOTAL: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut DECAY: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut PLACES: SharedArray<u64, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (block, row) = (thread::blockIdx_x(), thread::blockIdx_y() as usize);
        let (split, tile) = ((block % splits) as usize, (block / splits) as usize * 16);
        let (heads, splits) = (heads as usize, splits as usize);
        if row >= positions.len() || tile >= heads {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread >> 5, thread & 31);
        let (group, t) = (lane >> 2, lane & 3);
        let slot = slots[row] as usize;
        let position = positions[row];
        let start = (position - WINDOW as i32 + 1).max(0);
        let window = position - start + 1;
        let picked = if source < 4 { top_counts[row] } else { 0 };
        let all = window + picked;
        let share = (all + splits as i32 - 1) / splits as i32;
        let from = split as i32 * share;
        let end = all.min(from + share);
        let head = row * heads + tile;
        if thread < 16 {
            let first = split == 0;
            unsafe {
                MOST[thread] = if first { weight!(wide, narrow, first_head as usize + tile + thread) } else { NONE };
                TOTAL[thread] = if first { 1.0 } else { 0.0 };
            }
        }
        let (query_tile, key_tile): (Tile, Tile) = ((&raw mut QUERIES).cast(), (&raw mut KEYS).cast());
        each!(k in 4 {
            let u = k * 256 + thread;
            unsafe { (*query_tile)[(u >> 6) * ROW + (u & 63)] = queries[(head + (u >> 6)) * 64 + (u & 63)] };
        });
        thread::sync_threads();
        let ring_slot = if ring_slots.len() > 0 { ring_slots[slot] as usize } else { slot };
        let keys = Keys {
            current, ring, before, first, entries, found: &[], tops, pages, row,
            ring_base: (ring_slot * layers as usize + layer as usize) * WINDOW,
            table: (slot * SOURCES + source as usize) * pages_per_slot as usize, start, window, picked,
        };
        let (high, low): (*mut [Quad; 32], *mut [Quad; 32]) = ((&raw mut HIGH).cast(), (&raw mut LOW).cast());
        let own = warp * 64;
        let mut sums = [[0.0f32; 4]; 8];
        let mut base = from;
        while base < end {
            if thread < 16 {
                let i = base + thread as i32;
                let mut place = NOWHERE;
                if i < end {
                    if i < window {
                        place = keys.token(i);
                    } else {
                        let entry = keys.entry(i - window);
                        if entry >= 0 {
                            place = STORE | entry as u64;
                        }
                    }
                }
                unsafe { PLACES[thread] = place };
            }
            thread::sync_threads();
            each!(r in 2 {
                let key = warp * 2 + r;
                let place = unsafe { PLACES[key] };
                let (one, other) = if place == NOWHERE {
                    (NOTHING, NOTHING)
                } else if place & STORE != 0 {
                    let entry = &entries[(place ^ STORE) as usize];
                    of_fp4_entry(entry.codes[lane], entry.scales[lane] as u32)
                } else {
                    let (rows, at) = if place & RING != 0 { (ring, place ^ RING) } else { (current, place) };
                    let at = at as usize * 64 + lane * 2;
                    (rows[at], rows[at + 1])
                };
                unsafe {
                    (*key_tile)[key * ROW + lane * 2] = one;
                    (*key_tile)[key * ROW + lane * 2 + 1] = other;
                }
            });
            thread::sync_threads();

            // The products of 64 columns, for all heads and keys.
            let mut dots = [[0.0f32; 4]; 2];
            each!(k in 4 {
                let c = own + k * 16 + t * 2;
                let a = [
                    two_of(query_tile, group, c), two_of(query_tile, group + 8, c),
                    two_of(query_tile, group, c + 8), two_of(query_tile, group + 8, c + 8),
                ];
                each!(i in 2 {
                    let b = [two_of(key_tile, i * 8 + group, c), two_of(key_tile, i * 8 + group, c + 8)];
                    dots[i] = unsafe { wmma::mma_m16n8k16_f32_bf16(dots[i], a, b) };
                });
            });
            each!(i in 2 {
                let key = i * 8 + t * 2;
                let at = |head: usize, key: usize| warp * 256 + head * 16 + key;
                unsafe {
                    DOTS[at(group, key)] = dots[i][0];
                    DOTS[at(group, key + 1)] = dots[i][1];
                    DOTS[at(group + 8, key)] = dots[i][2];
                    DOTS[at(group + 8, key + 1)] = dots[i][3];
                }
            });
            thread::sync_threads();

            // Each thread has a head and a key, and a warp two heads.
            let (h, key) = (thread >> 4, thread & 15);
            let mut dot = unsafe { DOTS[thread] };
            each!(k in 7 { dot += unsafe { DOTS[(k + 1) * 256 + thread] }; });
            let there = unsafe { PLACES[key] } != NOWHERE;
            let score = times(dot, scale);
            let mut most = if there { score } else { NONE };
            most = most.max(warp::shuffle_xor_f32(most, 8));
            most = most.max(warp::shuffle_xor_f32(most, 4));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            let old = unsafe { MOST[h] };
            let most = old.max(most);
            let decay = if old == NONE || most == NONE { 0.0 } else { exp(old - most) };
            let weight = if there && most > NONE { exp(score - most) } else { 0.0 };
            let coarse = convert::f32_to_bf16_rne(weight);
            unsafe {
                *weight_at(high, h, key) = coarse;
                *weight_at(low, h, key) = convert::f32_to_bf16_rne(weight - convert::bf16_to_f32(coarse));
            }
            let mut total = weight;
            total += warp::shuffle_xor_f32(total, 8);
            total += warp::shuffle_xor_f32(total, 4);
            total += warp::shuffle_xor_f32(total, 2);
            total += warp::shuffle_xor_f32(total, 1);
            // All have read the old maximum before the first lane changes it. A shuffle doesn't say so.
            warp::sync_mask(u32::MAX);
            if key == 0 {
                unsafe {
                    TOTAL[h] = TOTAL[h].mul_add(decay, total);
                    MOST[h] = most;
                    DECAY[h] = decay;
                }
            }
            thread::sync_threads();

            // The values are the keys, times the weights and what these lost as bf16.
            let decays = unsafe { (DECAY[group], DECAY[group + 8]) };
            let weights = |of: *mut [Quad; 32]| {
                [
                    two_weights(of, group, t * 2), two_weights(of, group + 8, t * 2),
                    two_weights(of, group, t * 2 + 8), two_weights(of, group + 8, t * 2 + 8),
                ]
            };
            let (coarse, fine) = (weights(high), weights(low));
            each!(i in 8 {
                let sum = sums[i];
                let sum = [sum[0] * decays.0, sum[1] * decays.0, sum[2] * decays.1, sum[3] * decays.1];
                let c = own + i * 8 + group;
                let b = [
                    one_of(key_tile, t * 2, c) | one_of(key_tile, t * 2 + 1, c) << 16,
                    one_of(key_tile, t * 2 + 8, c) | one_of(key_tile, t * 2 + 9, c) << 16,
                ];
                sums[i] = unsafe {
                    let sum = wmma::mma_m16n8k16_f32_bf16(sum, coarse, b);
                    wmma::mma_m16n8k16_f32_bf16(sum, fine, b)
                };
            });
            thread::sync_threads();
            base += 16;
        }

        if splits == 1 {
            let by = unsafe { (1.0 / TOTAL[group], 1.0 / TOTAL[group + 8]) };
            each!(i in 8 {
                let at = warp * 32 + i * 4 + t;
                let sum = sums[i];
                put!(out, (head + group) * 256 + at, pair(sum[0] * by.0, sum[1] * by.0));
                put!(out, (head + group + 8) * 256 + at, pair(sum[2] * by.1, sum[3] * by.1));
            });
            return;
        }
        if thread < 16 {
            let at = ((head + thread) * splits + split) * 2;
            let (most, total) = unsafe { (MOST[thread], TOTAL[thread]) };
            put!(shares, at, most);
            put!(shares, at + 1, total);
        }
        each!(i in 8 {
            let at = warp * 32 + i * 4 + t;
            let sum = sums[i];
            let both = |a: f32, b: f32| a.to_bits() as u64 | (b.to_bits() as u64) << 32;
            put!(parts, ((head + group) * splits + split) * 256 + at, both(sum[0], sum[1]));
            put!(parts, ((head + group + 8) * splits + split) * 256 + at, both(sum[2], sum[3]));
        });
    }
}

/// `rt_csa2_flash_split_merge_kernel` (:780): puts the parts of a head's attention together, turns the last 64 numbers
/// back by the row's position, and writes all as e4m3 with a scale for each 32. A thread has two of the 512 numbers.
#[cuda_module]
pub mod join_tiles {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        splits >= 1, splits <= 16, shares.len() == 2 * splits * heads * positions.len(), frequencies.len() == 32,
        parts.len() == 128 * shares.len(), codes.len() == 256 * heads * positions.len(),
        scales.len() == 16 * heads * positions.len(), heads <= grid.x, positions.len() <= grid.y,
    ))]
    pub fn join_tiles(
        parts: &[[f32; 2]], shares: &[f32], positions: &[i32], frequencies: &[f32], mut codes: DisjointSlice<u16, Grid>,
        mut scales: DisjointSlice<u8, Grid>, heads: u32, splits: u32,
    ) {
        let _ = launch;
        let (heads, splits) = (heads as usize, splits as usize);
        let (row, head) = (thread::blockIdx_y() as usize, thread::blockIdx_x() as usize);
        if row >= positions.len() || head >= heads {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let to = row * heads + head;
        let from = to * splits;
        let mut most = NONE;
        let mut s = 0;
        while s < splits {
            most = most.max(shares[(from + s) * 2]);
            s += 1;
        }
        let mut weights = [0.0f32; 16];
        let mut total = 0.0f32;
        s = 0;
        while s < splits {
            let (its, sum) = (shares[(from + s) * 2], shares[(from + s) * 2 + 1]);
            let weight = if sum > 0.0 && its > NONE { exp(its - most) } else { 0.0 };
            weights[s] = weight;
            total = sum.mul_add(weight, total);
            s += 1;
        }
        let by = 1.0 / total;
        let mut sums = (0.0f32, 0.0f32);
        s = 0;
        while s < splits {
            let weight = weights[s];
            if weight > 0.0 {
                let it = parts[(from + s) * 256 + thread];
                sums = (it[0].mul_add(weight, sums.0), it[1].mul_add(weight, sums.1));
            }
            s += 1;
        }
        let mut both = pair(sums.0 * by, sums.1 * by);
        if thread >= 224 {
            let turn = sin_cos(positions[row] as f32 * frequencies[thread - 224]);
            let turned = turn_back_joined(two(both), turn);
            both = pair(turned.0, turned.1);
        }
        let (a, b) = two(both);
        let mut most = a.abs().max(b.abs());
        most = most.max(warp::shuffle_xor_f32(most, 1));
        most = most.max(warp::shuffle_xor_f32(most, 2));
        most = most.max(warp::shuffle_xor_f32(most, 4));
        most = most.max(warp::shuffle_xor_f32(most, 8));
        let scale = scale_for_fp8(most);
        let by = inverse(scale);
        let code = |value: f32| fp8((value * by).min(448.0).max(-448.0));
        put!(codes, to * 256 + thread, (code(a) | code(b) << 8) as u16);
        if thread & 15 == 0 {
            put!(scales, to * 16 + (thread >> 4), scale as u8);
        }
    }
}

/// `rt_csa2_swa_flash_attn_kernel` (:856): the attention of one head for each warp, which goes through the keys one by
/// one. The compressed keys are bf16 in `wide_entries`, or else in `entries`.
#[cuda_module]
pub mod attend_alone {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
        source <= 4, layer < layers, top_counts.len() == positions.len(), slots.len() == positions.len(),
        queries.len() == 512 * heads * positions.len(), out.len() == queries.len(), heads <= 4 * grid.x,
        positions.len() <= grid.y,
    ))]
    pub fn attend_alone(
        queries: &[u16], current: &[u16], ring: &[u16], before: &[i32], first: i32, wide_entries: &[u16],
        entries: &[Entry], pages: &[i32], tops: &[i32], top_counts: &[i32], slots: &[i32], positions: &[i32],
        ring_slots: &[i32], wide: &[f32], narrow: &[u16], mut out: DisjointSlice<u16, Grid>, scale: f32, heads: u32,
        first_head: u32, layer: u32, layers: u32, source: u32, pages_per_slot: u32,
    ) {
        let _ = launch;
        let (row, heads) = (thread::blockIdx_y() as usize, heads as usize);
        let head = (thread::blockIdx_x() * 4 + thread::threadIdx_y()) as usize;
        if row >= positions.len() || head >= heads {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let slot = slots[row] as usize;
        let start = (positions[row] - WINDOW as i32 + 1).max(0);
        let window = positions[row] - start + 1;
        let mut query = [0.0f32; 16];
        let mut sums = [0.0f32; 16];
        let from = (row * heads + head) * 512 + lane;
        each!(i in 16 { query[i] = convert::bf16_to_f32(queries[from + i * 32]); });
        let mut most = weight!(wide, narrow, first_head as usize + head);
        let mut total = 1.0f32;
        let mut attend = |key: [f32; 16]| {
            let mut dot = 0.0f32;
            each!(i in 16 { dot = query[i].mul_add(key[i], dot); });
            dot += warp::shuffle_xor_f32(dot, 16);
            dot += warp::shuffle_xor_f32(dot, 8);
            dot += warp::shuffle_xor_f32(dot, 4);
            dot += warp::shuffle_xor_f32(dot, 2);
            dot += warp::shuffle_xor_f32(dot, 1);
            let score = times(dot, scale);
            let new = most.max(score);
            let (decay, weight) = (exp(most - new), exp(score - new));
            total = total.mul_add(decay, weight);
            each!(i in 16 { sums[i] = sums[i].mul_add(decay, weight * key[i]); });
            most = new;
        };
        let ring_slot = if ring_slots.len() > 0 { ring_slots[slot] as usize } else { slot };
        let picked = if source < 4 { top_counts[row] } else { 0 };
        let keys = Keys {
            current: &[], ring: &[], before, first, entries, found: &[], tops, pages, row,
            ring_base: (ring_slot * layers as usize + layer as usize) * WINDOW,
            table: (slot * SOURCES + source as usize) * pages_per_slot as usize, start, window, picked,
        };
        let mut i = 0;
        while i < window + picked {
            let mut key = [0.0f32; 16];
            let mut there = true;
            if i < window {
                let place = keys.token(i);
                let (rows, at) = if place & RING != 0 { (ring, place ^ RING) } else { (current, place) };
                each!(k in 16 { key[k] = convert::bf16_to_f32(rows[at as usize * 512 + k * 32 + lane]); });
            } else {
                let entry = keys.entry(i - window);
                there = entry >= 0;
                if there && wide_entries.len() > 0 {
                    let at = entry as usize * 512 + lane;
                    each!(k in 16 { key[k] = convert::bf16_to_f32(wide_entries[at + k * 32]); });
                } else if there {
                    let entry = &entries[entry as usize];
                    each!(k in 16 {
                        let d = k * 32 + lane;
                        let code = entry.codes[d >> 4][d >> 3 & 1] >> ((d & 7) * 4) & 15;
                        let value = of_fp4(code) * of_fp8(entry.scales[d >> 4] as u32);
                        key[k] = convert::bf16_to_f32(convert::f32_to_bf16_rne(value));
                    });
                }
            }
            if there {
                attend(key);
            }
            i += 1;
        }
        let by = 1.0 / total;
        each!(i in 16 { put!(out, from + i * 32, convert::f32_to_bf16_rne(sums[i] * by)); });
    }
}
