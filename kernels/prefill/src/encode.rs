//! What a rank makes of its rows before it sends them, and what it does with those of the others: the window's keys and
//! values in e4m3, and the compressed ones, of which two rows make an entry of 356 bytes.
//!
//! The lines are those of ds41-fast's include/ds41_prefill_cqsp64_enc.cuh.

use crate::prim::{
    fp4x2, fp8, fp8x2, inverse_pair, inverse_rms, largest, of_fp4, of_fp8, of_scale, scale_for_fp4, scale_for_fp8,
    sin_cos, squares, warp_sum,
};
use crate::{unknown, weight};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{Quad, inverse, put};

/// A head's dimensions.
const DIM: usize = 512;
/// Those of the index's keys.
const KEY: usize = 128;
/// Rows of the sliding window.
const WINDOW: usize = 128;
/// 16-byte words of a row of the window: 512 e4m3 values and 16 scales.
const PACKED: usize = 33;
/// Bytes of a compressed entry: 512 e2m1 values with 32 e4m3 scales, and a key of 128 e2m1 values with 4 ue8m0 scales.
const ENTRY: usize = 356;
/// Bytes of its first part.
const VALUES: usize = 288;
/// Entries of a page.
const PAGE: usize = 64;

#[cuda_module]
pub mod rows {
    use super::*;

    /// `rt_prefill_csa2_local_pool_2to1_kernel` (:1978), `rt_prefill_csa2_local_pool_2to1_off_kernel` (:2809) and
    /// `rt_prefill_csa2_pool_straddle2_kernel` (:2938): the mean of two rows, weighted by the softmax of their scores.
    /// The rows of `values` are `step` apart from `first` on, those of `scores` `score_step` from `first_score` on, and
    /// `width` is 1 where a row has one score.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        pooled.len() <= 256 * grid.x, pooled.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(pooled), disjoint_writes(pooled))]
    pub fn pool_pairs(
        values: &[f32], scores: &[f32], pooled: &mut [u16], first: u32, step: u32, first_score: u32, score_step: u32,
        width: u32,
    ) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < pooled.len() {
            let (even, d) = (at as u32 / 512 * 2, at as u32 % 512);
            let (value, score) = (first + even * step, first_score + even * score_step);
            let column = if width == 1 { 0 } else { d };
            let v0 = values[unknown(value + d) as usize];
            let v1 = values[unknown(value + step + d) as usize];
            let s0 = scores[unknown(score + column) as usize];
            let s1 = scores[unknown(score + score_step + column) as usize];
            let most = s0.max(s1);
            let (e0, e1) = ((s0 - most).exp(), (s1 - most).exp());
            pooled[at] = convert::f32_to_bf16_rne(v0.mul_add(e0, v1 * e1) * (1.0 / (e0 + e1)));
        }
    }

    /// `rt_prefill_csa2_pack_raw_row_kernel` (:2833): puts a row and its scores after one another, or zeros if there is
    /// none.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (row.len() <= 256 * grid.x))]
    #[verify(no_oob_idx(row), disjoint_writes(row))]
    pub fn pack_row(values: &[f32], scores: &[f32], row: &mut [f32], from: i32, width: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < row.len() {
            row[at] = if from < 0 {
                0.0
            } else if at < DIM {
                values[unknown(from as u32 * 512 + at as u32) as usize]
            } else {
                scores[unknown(from as u32 * width + (at - DIM) as u32) as usize]
            };
        }
    }

    /// `rt_prefill_csa2_save_trailer_carry_kernel` (:2964): keeps the last row of an odd number, its scores and its
    /// position for the next chunk. The slices are the slot's part of the pools.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        values.len() <= 256 * grid.x, scores.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(values, scores, position), disjoint_writes(values, scores, position))]
    pub fn keep_row(row: &[f32], values: &mut [f32], scores: &mut [f32], position: &mut [i32], at_position: i32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < values.len() {
            values[at] = row[unknown(at as u32) as usize];
        }
        if at < scores.len() {
            scores[at] = row[unknown(at as u32 + 512) as usize];
        }
        if at < position.len() {
            position[at] = at_position;
        }
    }

    /// `rt_swa_boundary_scatter_mxfp8_kernel` (:1221): puts the rows that the other ranks sent where the attention
    /// looks for them, the 128 before this rank's own and the 128 last ones. `edges` has each rank's last 128. Either
    /// of the two may be empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        before.len() + last.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(before, last), disjoint_writes(before, last))]
    pub fn place_edges(edges: &[u128], before: &mut [u128], last: &mut [u128], rank: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        const EDGE: u32 = (WINDOW * PACKED) as u32;
        if at < before.len() {
            before[at] = edges[unknown(rank.wrapping_sub(1).wrapping_mul(EDGE).wrapping_add(at as u32)) as usize];
        } else if at - before.len() < last.len() {
            last[at - before.len()] = edges[unknown(3 * EDGE + (at - before.len()) as u32) as usize];
        }
    }
}

#[cuda_module]
pub mod encode {
    use super::*;

    /// `rt_prefill_cqsp64_inv_rope_table_kernel` (:1296): the sine and cosine that turn back the last 32 pairs of every
    /// row. The table lies in the attention's output, 64 heads of 512 bytes a row, at the start of the row's first head
    /// or of every 16th.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (positions.len() <= 8 * grid.x))]
    pub fn turns(positions: &[i32], speeds: &[f32], mut table: DisjointSlice<u64>, copies: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        let (row, pair) = (at / 32, at % 32);
        if row >= positions.len() {
            return;
        }
        let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[pair]);
        let turn = sine.to_bits() as u64 | (cosine.to_bits() as u64) << 32;
        let mut group = 0usize;
        while group < copies as usize {
            put!(table, (row * 64 + group * 16) * 64 + pair, turn);
            group += 1;
        }
    }

    /// `rt_kv_win_norm_rope_mxfp8_emit_kernel` (:998): norms the window's new keys and values, rotates the last 64
    /// dimensions by the position, and rounds to e4m3 with a scale for each 32 values. No launch has it write bf16 too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 64 * rows, speeds.len() == 32, packed.len() == 33 * rows, rows <= grid.x,
    ))]
    pub fn norm_and_pack(
        x: &[Quad], wide: &[f32], narrow: &[u16], positions: &[i32], speeds: &[f32], mut packed: DisjointSlice<Quad>,
        rows: u32, epsilon: f32,
    ) {
        static mut ROW: SharedArray<u16, DIM, 16> = SharedArray::UNINIT;
        static mut CODES: SharedArray<u8, { PACKED * 16 }, 16> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 2> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (group, lane) = (thread / 32, thread % 32);
        if thread < 64 {
            let values = x[row * 64 + thread];
            unsafe { *crate::cast!(ROW, Quad, 8, thread) = values };
            let sum = warp_sum(squares(values) as f64);
            if lane == 0 {
                unsafe { SUMS[group] = sum };
            }
        }
        let (weight0, weight1) = (weight!(wide, narrow, thread), weight!(wide, narrow, 256 + thread));
        thread::sync_threads();
        if thread == 0 {
            unsafe { SCALE[0] = inverse_rms(SUMS[0] + SUMS[1], DIM, epsilon) };
        }
        thread::sync_threads();
        unsafe {
            let by = SCALE[0];
            ROW[thread] = convert::f32_to_bf16_rne(weight0 * (convert::bf16_to_f32(ROW[thread]) * by));
            ROW[256 + thread] = convert::f32_to_bf16_rne(weight1 * (convert::bf16_to_f32(ROW[256 + thread]) * by));
        }
        thread::sync_threads();
        if thread < 32 {
            let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[thread]);
            let d = DIM - 64 + 2 * thread;
            unsafe {
                let (a, b) = (convert::bf16_to_f32(ROW[d]), convert::bf16_to_f32(ROW[d + 1]));
                ROW[d] = convert::f32_to_bf16_rne(a * cosine - b * sine);
                ROW[d + 1] = convert::f32_to_bf16_rne(a.mul_add(sine, b * cosine));
            }
        }
        thread::sync_threads();
        let mut half = 0usize;
        while half < 2 {
            let block = half * 8 + group;
            let at = block * 32 + lane;
            let value = unsafe { ROW[at] };
            let scale = scale_for_fp8(largest(convert::bf16_to_f32(value)));
            unsafe { CODES[at] = fp8x2(value as u32, inverse_pair(scale)) as u8 };
            if lane == 0 {
                unsafe { CODES[DIM + block] = scale as u8 };
            }
            half += 1;
        }
        thread::sync_threads();
        if thread < PACKED {
            let its = unsafe { *crate::cast!(CODES, Quad, 16, thread) };
            put!(packed, row * PACKED + thread, its);
        }
    }

    /// `rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel` (:1174): puts the last 128 rows of the window, or all if
    /// there are fewer, into the layer's ring of each slot, as bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        packed.len() == 132 * rows, 128 <= grid.x, 128 <= grid.x,
    ))]
    pub fn commit_window(
        packed: &[u32], slots: &[i32], positions: &[i32], mut ring: DisjointSlice<Quad>, rows: u32, layer: u32,
        layers: u32,
    ) {
        let _ = launch;
        let count = (rows as usize).min(WINDOW);
        if thread::blockIdx_x() as usize >= count {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let row = rows as usize - count + thread::blockIdx_x() as usize;
        let (slot, position) = (slots[row] as usize, positions[row] as usize);
        let scale = packed[row * 132 + 128 + lane / 8] >> (lane / 2 % 4 * 8) & 0xFF;
        let scale = of_scale(scale);
        let to = ((slot * layers as usize + layer as usize) * WINDOW + position % WINDOW) * 64 + lane * 2;
        let from = row * 132 + lane * 4;
        put!(ring, to, Quad(
            widen(packed[from], scale), widen(packed[from] >> 16, scale),
            widen(packed[from + 1], scale), widen(packed[from + 1] >> 16, scale),
        ));
        put!(ring, to + 1, Quad(
            widen(packed[from + 2], scale), widen(packed[from + 2] >> 16, scale),
            widen(packed[from + 3], scale), widen(packed[from + 3] >> 16, scale),
        ));
    }

    /// `rt_prefill_csa2_pack_356b_local_kernel` (:2005): makes entries of pooled rows, eight a block. An entry has the
    /// row in e2m1, and its key for the index: the row times a matrix, normed. The last 64 dimensions of both are
    /// rotated by the position of the entry's first row. An entry has `ratio` rows of the text.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        pooled.len() == 64 * count, matrix.len() == 8192, speeds.len() == 32, entries.len() == 356 * count,
        count <= 8 * grid.x,
    ))]
    pub fn pack_entries(
        pooled: &[Quad], matrix: &[Quad], wide: &[f32], narrow: &[u16], speeds: &[f32], mut entries: DisjointSlice<u8>,
        count: u32, first: i32, epsilon: f32, ratio: u32,
    ) {
        const ROWS: usize = 8;
        static mut ROW: SharedArray<f32, { ROWS * DIM }> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<f32, { ROWS * KEY }> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, KEY> = SharedArray::UNINIT;
        let _ = launch;
        let block = thread::blockIdx_x() as usize * ROWS;
        if block >= count as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let rows = ROWS.min(count as usize - block);
        if thread < 64 {
            let mut i = 0usize;
            #[unroll]
            while i < ROWS {
                if i < rows {
                    let v = pooled[(block + i) * 64 + thread];
                    let at = i * DIM + thread * 8;
                    unsafe {
                        (ROW[at], ROW[at + 1]) = convert::cvt_f32x2_bf16x2(v.0);
                        (ROW[at + 2], ROW[at + 3]) = convert::cvt_f32x2_bf16x2(v.1);
                        (ROW[at + 4], ROW[at + 5]) = convert::cvt_f32x2_bf16x2(v.2);
                        (ROW[at + 6], ROW[at + 7]) = convert::cvt_f32x2_bf16x2(v.3);
                    }
                }
                i += 1;
            }
        }
        thread::sync_threads();
        let mut sums = [0.0f32; ROWS];
        let mut k = 0usize;
        while k < DIM {
            let w = matrix[thread * 64 + k / 8];
            let (w0, w1) = convert::cvt_f32x2_bf16x2(w.0);
            let (w2, w3) = convert::cvt_f32x2_bf16x2(w.1);
            let (w4, w5) = convert::cvt_f32x2_bf16x2(w.2);
            let (w6, w7) = convert::cvt_f32x2_bf16x2(w.3);
            let mut i = 0usize;
            #[unroll]
            while i < ROWS {
                let at = i * DIM + k;
                let mut sum = sums[i];
                unsafe {
                    sum = ROW[at].mul_add(w0, ROW[at + 1].mul_add(w1, sum));
                    sum = ROW[at + 2].mul_add(w2, ROW[at + 3].mul_add(w3, sum));
                    sum = ROW[at + 4].mul_add(w4, ROW[at + 5].mul_add(w5, sum));
                    sum = ROW[at + 6].mul_add(w6, ROW[at + 7].mul_add(w7, sum));
                }
                sums[i] = sum;
                i += 1;
            }
            k += 8;
        }
        let weight = weight!(wide, narrow, thread);
        let mut i = 0usize;
        while i < rows {
            let value = convert::bf16_to_f32(convert::f32_to_bf16_rne(sums[i]));
            unsafe { SUMS[thread] = value as f64 * value as f64 };
            thread::sync_threads();
            let mut half = 64usize;
            while half > 0 {
                if thread < half {
                    unsafe { SUMS[thread] += SUMS[thread + half] };
                }
                thread::sync_threads();
                half /= 2;
            }
            let by = inverse_rms(unsafe { SUMS[0] }, KEY, epsilon);
            unsafe { KEYS[i * KEY + thread] = convert::bf16_to_f32(convert::f32_to_bf16_rne(weight * (value * by))) };
            thread::sync_threads();
            if thread < 32 {
                let position = first.wrapping_add((block + i) as i32).wrapping_mul(ratio as i32);
                let (sine, cosine) = sin_cos(position as f32 * speeds[thread]);
                unsafe {
                    let at = i * DIM + DIM - 64 + 2 * thread;
                    (ROW[at], ROW[at + 1]) = turned_by_cosine(ROW[at], ROW[at + 1], sine, cosine);
                    let at = i * KEY + KEY - 64 + 2 * thread;
                    (KEYS[at], KEYS[at + 1]) = turned(KEYS[at], KEYS[at + 1], sine, cosine);
                }
            }
            thread::sync_threads();
            let to = (block + i) * ENTRY;
            let mut pass = 0usize;
            #[unroll]
            while pass < 4 {
                let d = pass * 128 + thread;
                let value = unsafe { ROW[i * DIM + d] };
                let mut most = value.abs();
                most = most.max(warp::shuffle_xor_f32(most, 8));
                most = most.max(warp::shuffle_xor_f32(most, 4));
                most = most.max(warp::shuffle_xor_f32(most, 2));
                most = most.max(warp::shuffle_xor_f32(most, 1));
                let scale = fp8(most.max(6.0 / 512.0) * (1.0 / 6.0));
                let scaled = value / of_fp8(scale);
                let next = warp::shuffle_xor_f32(scaled, 1);
                if thread % 2 == 0 {
                    put!(entries, to + d / 2, fp4x2(scaled, next) as u8);
                }
                if thread % 16 == 0 {
                    put!(entries, to + 256 + d / 16, scale as u8);
                }
                pass += 1;
            }
            let value = unsafe { KEYS[i * KEY + thread] };
            let scale = scale_for_fp4(largest(value));
            let scaled = value * inverse(scale);
            let next = warp::shuffle_xor_f32(scaled, 1);
            if thread % 2 == 0 {
                put!(entries, to + VALUES + thread / 2, fp4x2(scaled, next) as u8);
            }
            if thread % 32 == 0 {
                put!(entries, to + VALUES + 64 + thread / 32, scale as u8);
            }
            i += 1;
        }
    }

    /// `rt_prefill_csa2_scatter_356b_to_pools_kernel` (:2159) and `rt_prefill_csa2_scatter_356b_any_m_kernel` (:2853):
    /// puts the entries of all ranks where the slot's pages say, both as they are and as bf16. Rank `r` has `counts[r]`
    /// entries from word `r * rank_words` on, and the first of them is the slot's `firsts[r]`-th. Any of the pools may
    /// be empty. A warp does one entry.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract: a rank's entries are a number of the array `counts`, which `requires` can't name.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn place_entries(
        entries: &[u32], pages: &[i32], mut values: DisjointSlice<u32>, mut codes: DisjointSlice<u8>,
        mut keys: DisjointSlice<u32>, mut packed: DisjointSlice<u8>, row: u32, rank_words: u32, counts: [u32; 4],
        firsts: [i32; 4],
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x();
        let lane = (thread % 32) as usize;
        let mut mine = thread::blockIdx_x() * 8 + thread / 32;
        let (rank, first);
        if mine < counts[0] {
            (rank, first) = (0, firsts[0]);
        } else if mine - counts[0] < counts[1] {
            mine -= counts[0];
            (rank, first) = (1, firsts[1]);
        } else if mine - counts[0] - counts[1] < counts[2] {
            mine -= counts[0] + counts[1];
            (rank, first) = (2, firsts[2]);
        } else if mine - counts[0] - counts[1] - counts[2] < counts[3] {
            mine -= counts[0] + counts[1] + counts[2];
            (rank, first) = (3, firsts[3]);
        } else {
            return;
        }
        let entry = first as usize + mine as usize;
        let page = pages[row as usize + entry / PAGE];
        if page < 0 {
            return;
        }
        let to = page as usize * PAGE + entry % PAGE;
        let from = rank * rank_words as usize + mine as usize * (ENTRY / 4);
        let (low, high) = (entries[from + lane * 2], entries[from + lane * 2 + 1]);
        let scale = entries[from + 64 + lane / 4] >> (lane % 4 * 8) & 0xFF;
        if codes.len() > 0 {
            let at = to * VALUES + lane * 8;
            assert!(at + 8 <= codes.len());
            // SAFETY: these eight bytes are in the slice, which starts where a pool does, and no other thread writes
            // them.
            unsafe { *(codes.get_unchecked_mut(at) as *mut u8 as *mut u64) = low as u64 | (high as u64) << 32 };
            put!(codes, to * VALUES + 256 + lane, scale as u8);
        }
        if values.len() > 0 {
            let by = of_fp8(scale);
            let mut i = 0usize;
            #[unroll]
            while i < 8 {
                let pair = (if i < 4 { low } else { high }) >> (i % 4 * 8);
                put!(values, to * (DIM / 2) + lane * 8 + i, narrow(pair, by));
                i += 1;
            }
        }
        let pairs = entries[from + VALUES / 4 + lane / 2] >> (lane % 2 * 16);
        let scale = entries[from + VALUES / 4 + 16] >> (lane / 8 * 8) & 0xFF;
        if packed.len() > 0 {
            let (page, key) = (page as usize * 68 * PAGE, entry % PAGE);
            put!(packed, page + key * 64 + lane * 2, pairs as u8);
            put!(packed, page + key * 64 + lane * 2 + 1, (pairs >> 8) as u8);
            if lane % 8 == 0 {
                put!(packed, page + 64 * PAGE + key * 4 + lane / 8, scale as u8);
            }
        }
        if keys.len() > 0 {
            let by = of_scale(scale);
            put!(keys, to * (KEY / 2) + lane * 2, narrow(pairs, by));
            put!(keys, to * (KEY / 2) + lane * 2 + 1, narrow(pairs >> 8, by));
        }
    }
}

/// Two e4m3 codes times a scale, as bf16.
#[inline(always)]
pub fn widen(codes: u32, scale: f32) -> u32 {
    let (a, b) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(codes as u16));
    convert::cvt_bf16x2_f32(a * scale, b * scale)
}

/// Two e2m1 codes times a scale, as bf16.
#[inline(always)]
fn narrow(codes: u32, scale: f32) -> u32 {
    convert::cvt_bf16x2_f32(of_fp4(codes) * scale, of_fp4(codes >> 4) * scale)
}

/// Two values turned by an angle, rounded to bf16.
#[inline(always)]
pub fn turned(a: f32, b: f32, sine: f32, cosine: f32) -> (f32, f32) {
    (
        convert::bf16_to_f32(convert::f32_to_bf16_rne(a * cosine - b * sine)),
        convert::bf16_to_f32(convert::f32_to_bf16_rne(a.mul_add(sine, b * cosine))),
    )
}

/// The same, but the product with the cosine is the one that isn't rounded before the second sum. The source of ds41-fast
/// leaves that open, and nvcc chooses for each place. The last bit of the sum depends on it.
#[inline(always)]
pub fn turned_by_cosine(a: f32, b: f32, sine: f32, cosine: f32) -> (f32, f32) {
    (
        convert::bf16_to_f32(convert::f32_to_bf16_rne(a * cosine - b * sine)),
        convert::bf16_to_f32(convert::f32_to_bf16_rne(b.mul_add(cosine, a * sine))),
    )
}
