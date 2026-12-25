//! What every rank gets of the others' rows before the attention: the queries, still e4m3 codes, and the window's keys
//! and values. A row of them is 1856 bytes long. And what stays of a chunk after it: rows of the window, and entries of
//! the compressed keys and values.

use crate::encode::{turned, turned_by_cosine, widen};
use crate::prim::{
    fp4, fp4x2, fp8, fp8x2, inverse_pair, inverse_rms, largest, of_fp4, of_fp8, of_fp8x2, of_scale, scale_for_fp4,
    scale_for_fp8, sin_cos, squares, warp_sum,
};
use crate::{cast, take, weight};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, Quad, inverse, put};

/// A head's dimensions.
const DIM: usize = 512;
/// Those of the index's keys.
const KEY: usize = 128;
/// Rows of the sliding window.
const WINDOW: usize = 128;
/// 16-byte words of a packed row: 1280 codes of the queries, their 40 scales, the window's 16, and its 512 codes.
const ROW: usize = 116;
/// Entries of a page.
const PAGE: usize = 64;
/// Bytes of an entry, and of a page of index keys.
const ENTRY: usize = 288;
const KEY_PAGE: usize = 4352;
/// The places in a chunk whose compressed keys and values are kept.
const SOURCES: usize = 4;

#[cuda_module]
pub mod window {
    use super::*;

    /// `rt_prefill_kv_win_ring_commit_contig_kernel` (include/ds41_prefill_opt.cuh:2621): puts the last 128 rows of the
    /// window, or all if there are fewer, into the layer's ring of each slot.
    #[kernel(launch_context = launch)]
    #[launch_bounds(64)]
    #[launch_contract(domain = 1, coordinates = u32, block = (64, 1, 1), requires = (
        rows.len() == 64 * count, 128 <= grid.x,
    ))]
    pub fn keep_window(
        rows: &[Quad], slots: &[i32], positions: &[i32], mut ring: DisjointSlice<Quad>, count: u32, layer: u32,
        layers: u32,
    ) {
        let _ = launch;
        let count = count as usize;
        let row = count.saturating_sub(WINDOW) + thread::blockIdx_x() as usize;
        if row >= count {
            return;
        }
        let part = thread::threadIdx_x() as usize;
        let (slot, position) = (slots[row] as usize, positions[row] as usize);
        let to = (slot * layers as usize + layer as usize) * WINDOW + position % WINDOW;
        put!(ring, to * 64 + part, rows[row * 64 + part]);
    }

    /// `rt_prefill_rope_tail64_bf16_kernel` (include/ds41_prefill_opt.cuh:2865): rotates the last 64 of `dim` values of
    /// every head by the row's position. A warp does a row. No launch turns them back.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (32, 8, 1), requires = (
        speeds.len() == 32, rows <= 8 * grid.x,
    ))]
    pub fn turn_heads(
        mut x: DisjointSlice<u32, Grid>, positions: &[i32], speeds: &[f32], rows: u32, heads: u32, dim: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize * 8 + thread::threadIdx_y() as usize;
        if row >= rows as usize {
            return;
        }
        let pair = thread::threadIdx_x() as usize;
        let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[pair]);
        let (heads, half) = (heads as usize, dim as usize / 2);
        let mut head = 0usize;
        while head < heads {
            let at = (row * heads + head + 1) * half - 32 + pair;
            let (a, b) = convert::cvt_f32x2_bf16x2(take!(x, at));
            put!(x, at, convert::cvt_bf16x2_f32(cosine.mul_add(a, -(sine * b)), cosine.mul_add(b, sine * a)));
            head += 1;
        }
    }

    /// `rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:1516): norms a rank's new
    /// keys and values of the window, rotates the last 64 dimensions by the position, and rounds them to e4m3, with a
    /// scale for each 32. They go into `x` again, and with the queries' codes into a packed row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        speeds.len() == 32, codes.len() >= 80 * rows, scales.len() >= 5 * rows, rows <= grid.x,
    ))]
    pub fn norm_and_pack_row(
        mut x: DisjointSlice<Quad>, wide: &[f32], narrow: &[u16], positions: &[i32], speeds: &[f32], codes: &[Quad],
        scales: &[u64], mut packed: DisjointSlice<Quad>, rows: u32, epsilon: f32,
    ) {
        static mut VALUES: SharedArray<u16, DIM, 16> = SharedArray::UNINIT;
        static mut CODES: SharedArray<u8, DIM, 16> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, 16, 16> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (group, lane) = (thread / 32, thread % 32);
        let mut sum = 0.0f64;
        if thread < 64 {
            let values = take!(x, row * 64 + thread);
            unsafe { *cast!(VALUES, Quad, 8, thread) = values };
            sum = squares(values) as f64;
        }
        let sum = warp_sum(sum);
        if lane == 0 {
            unsafe { SUMS[group] = sum };
        }
        thread::sync_threads();
        let by = inverse_rms(unsafe { SUMS[0] + SUMS[1] }, DIM, epsilon);
        let mut half = 0usize;
        #[unroll]
        while half < 2 {
            let d = half * 256 + thread;
            let weight = weight!(wide, narrow, d);
            unsafe { VALUES[d] = convert::f32_to_bf16_rne(weight * (convert::bf16_to_f32(VALUES[d]) * by)) };
            half += 1;
        }
        thread::sync_threads();
        if thread < 32 {
            let (sine, cosine) = sin_cos(positions[row] as f32 * speeds[thread]);
            let d = DIM - 64 + 2 * thread;
            unsafe {
                let (a, b) = (convert::bf16_to_f32(VALUES[d]), convert::bf16_to_f32(VALUES[d + 1]));
                VALUES[d] = convert::f32_to_bf16_rne(a * cosine - b * sine);
                VALUES[d + 1] = convert::f32_to_bf16_rne(a.mul_add(sine, b * cosine));
            }
        }
        thread::sync_threads();
        let mut half = 0usize;
        #[unroll]
        while half < 2 {
            let block = half * 8 + group;
            let at = block * 32 + lane;
            let value = unsafe { VALUES[at] };
            let scale = scale_for_fp8(largest(convert::bf16_to_f32(value)));
            let code = fp8x2(value as u32, inverse_pair(scale)) & 0xFF;
            unsafe { CODES[at] = code as u8 };
            if lane == 0 {
                unsafe { SCALES[block] = scale as u8 };
            }
            // The other ranks take the bits of a scale as an exponent, which matters for 0 and 255.
            let back = if scale == 0 || scale == 255 {
                convert::f32_to_bf16_rne(of_fp8(code) * f32::from_bits(scale << 23))
            } else {
                of_fp8x2(code, scale) as u16
            };
            unsafe { VALUES[at] = back };
            half += 1;
        }
        thread::sync_threads();
        if thread < 64 {
            let eight = unsafe { *cast!(VALUES, Quad, 8, thread) };
            put!(x, row * 64 + thread, eight);
        }
        let to = row * ROW + thread;
        if thread < 80 {
            put!(packed, to, codes[row * 80 + thread]);
        } else if thread < 83 {
            let from = row * 5 + (thread - 80) * 2;
            let low = scales[from];
            let high = if thread < 82 { scales[from + 1] } else { 0 };
            put!(packed, to, Quad(low as u32, (low >> 32) as u32, high as u32, (high >> 32) as u32));
        } else if thread == 83 {
            let its = unsafe { *cast!(SCALES, Quad, 16, 0) };
            put!(packed, to, its);
        } else if thread < ROW {
            let its = unsafe { *cast!(CODES, Quad, 16, thread - 84) };
            put!(packed, to, its);
        }
    }

    /// `rt_p15k_sp_unpack_qkv_ag_mxfp8_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:1643): unpacks the rows of all
    /// ranks but the own one, whose rows are there already. Each rank has `share` rows after one another.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (share >= 1, rows <= grid.x))]
    pub fn unpack_other_ranks(
        packed: &[Quad], mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<u64>, mut window: DisjointSlice<u64>,
        rows: u32, share: u32, rank: u32,
    ) {
        static mut SCALES: SharedArray<u8, 16, 16> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x();
        if row >= rows || row / share == rank {
            return;
        }
        let row = row as usize;
        let its = (&raw mut SCALES).cast();
        unpack(packed, &mut codes, &mut scales, &mut window, its, row, Some(row), row);
    }

    /// `rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:1721): the same for all ranks,
    /// if the rows are dealt to the four of them in turn. The queries have only the rows from `skipped` on.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (rows <= grid.x))]
    pub fn unpack_all_ranks(
        packed: &[Quad], mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<u64>, mut window: DisjointSlice<u64>,
        first: u32, rows: u32, skipped: u32, share: u32,
    ) {
        static mut SCALES: SharedArray<u8, 16, 16> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x();
        if row >= rows {
            return;
        }
        let from = (first.wrapping_add(row) % 4) as usize * share as usize + row as usize / 4;
        let queries = if row >= skipped { Some((row - skipped) as usize) } else { None };
        let its = (&raw mut SCALES).cast();
        unpack(packed, &mut codes, &mut scales, &mut window, its, from, queries, row as usize);
    }
}

/// Unpacks row `from`: its queries to a row of `codes` and `scales`, if any, and its keys and values to row `to` of the
/// window as bf16. `its` is shared memory for 16 scales.
#[inline(always)]
fn unpack(
    packed: &[Quad], codes: &mut DisjointSlice<Quad>, scales: &mut DisjointSlice<u64>, window: &mut DisjointSlice<u64>,
    its: *mut u8, from: usize, queries: Option<usize>, to: usize,
) {
    let thread = thread::threadIdx_x() as usize;
    let from = from * ROW;
    if thread == 0 {
        unsafe { *(its as *mut Quad) = packed[from + 83] };
    }
    if let Some(row) = queries {
        if thread < 80 {
            put!(codes, row * 80 + thread, packed[from + thread]);
        } else if thread < 83 {
            let four = packed[from + thread];
            let at = row * 5 + (thread - 80) * 2;
            put!(scales, at, four.0 as u64 | (four.1 as u64) << 32);
            if thread < 82 {
                put!(scales, at + 1, four.2 as u64 | (four.3 as u64) << 32);
            }
        }
    }
    thread::sync_threads();
    let four = packed[from + 84 + thread / 4];
    let four = [four.0, four.1, four.2, four.3][thread % 4];
    let scale = f32::from_bits((unsafe { *its.add(thread / 8) } as u32) << 23);
    let values = widen(four, scale) as u64 | (widen(four >> 16, scale) as u64) << 32;
    put!(window, to * 128 + thread, values);
}

/// `rt_prefill_csa2_write_compressed_pool_opt_kernel` with `PrefillIndexWriter` (include/ds41_prefill_opt.cuh:2645):
/// a slot's compressed entries and index keys into its pages, eight a block. A key is the entry times a matrix, normed.
/// Both have their last 64 dimensions rotated and are rounded to e2m1, the entry with an e4m3 scale for each 16 values,
/// and the key twice, with a ue8m0 scale for each 32. With `ratio` 2, only rows at odd positions have an entry. The two
/// bf16 copies are written where there are any.
///
/// Up to `ratio - 1` rows may be left over behind those of the last block. If the first row is the first one of a pair,
/// they are the first ones of an entry too, and it isn't written yet.
#[cuda_module]
pub mod write_eight_entries {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        latent.len() == 64 * rows, matrix.len() == 8192, slots.len() == rows, positions.len() == rows,
        speeds.len() == 32, source < 4, ratio >= 1, rows < ratio * (8 * grid.x + 1),
    ))]
    pub fn write_eight_entries(
        latent: &[Quad], matrix: &[Quad], wide: &[f32], narrow: &[u16], slots: &[u32], positions: &[i32], pages: &[i32],
        speeds: &[f32], mut entries_bf16: DisjointSlice<u16>, mut entries: DisjointSlice<u8>,
        mut keys_bf16: DisjointSlice<u16>, mut keys: DisjointSlice<u8>, rows: u32, source: u32, ratio: u32,
        pages_per_slot: u32, epsilon: f32,
    ) {
        const ROWS: usize = 8;
        static mut VALUES: SharedArray<f32, { ROWS * DIM }> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<f32, { ROWS * KEY }> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, KEY> = SharedArray::UNINIT;
        static mut FROM: SharedArray<i32, ROWS> = SharedArray::UNINIT;
        static mut TURN: SharedArray<i32, ROWS> = SharedArray::UNINIT;
        static mut TO: SharedArray<[i32; 2], ROWS> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let skipped = if ratio == 2 && positions[0] & 1 == 0 { 1 } else { 0 };
        if thread < ROWS {
            let row = skipped + (thread::blockIdx_x() as usize * ROWS + thread) * ratio as usize;
            let (mut from, mut turn, mut to) = (-1, 0, [-1, 0]);
            if row < rows as usize && !(ratio == 2 && positions[row] & 1 == 0) {
                let entry = positions[row] as u32 / ratio;
                let table = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize;
                to = [pages[table + entry as usize / PAGE], (entry % PAGE as u32) as i32];
                if to[0] >= 0 {
                    from = row as i32;
                    turn = (entry * ratio) as i32;
                }
            }
            unsafe {
                FROM[thread] = from;
                TURN[thread] = turn;
                TO[thread] = to;
            }
        }
        thread::sync_threads();
        let mut some = false;
        let mut i = 0usize;
        #[unroll]
        while i < ROWS {
            let from = unsafe { FROM[i] };
            if from >= 0 {
                some = true;
                if thread < 64 {
                    let v = latent[from as usize * 64 + thread];
                    let at = i * DIM + thread * 8;
                    unsafe {
                        (VALUES[at], VALUES[at + 1]) = convert::cvt_f32x2_bf16x2(v.0);
                        (VALUES[at + 2], VALUES[at + 3]) = convert::cvt_f32x2_bf16x2(v.1);
                        (VALUES[at + 4], VALUES[at + 5]) = convert::cvt_f32x2_bf16x2(v.2);
                        (VALUES[at + 6], VALUES[at + 7]) = convert::cvt_f32x2_bf16x2(v.3);
                    }
                }
            }
            i += 1;
        }
        if !some {
            return;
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
                    sum = VALUES[at].mul_add(w0, VALUES[at + 1].mul_add(w1, sum));
                    sum = VALUES[at + 2].mul_add(w2, VALUES[at + 3].mul_add(w3, sum));
                    sum = VALUES[at + 4].mul_add(w4, VALUES[at + 5].mul_add(w5, sum));
                    sum = VALUES[at + 6].mul_add(w6, VALUES[at + 7].mul_add(w7, sum));
                }
                sums[i] = sum;
                i += 1;
            }
            k += 8;
        }
        let weight = weight!(wide, narrow, thread);
        let mut i = 0usize;
        while i < ROWS {
            if unsafe { FROM[i] } < 0 {
                i += 1;
                continue;
            }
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
                let (sine, cosine) = sin_cos(unsafe { TURN[i] } as f32 * speeds[thread]);
                unsafe {
                    let at = i * DIM + DIM - 64 + 2 * thread;
                    (VALUES[at], VALUES[at + 1]) = turned_by_cosine(VALUES[at], VALUES[at + 1], sine, cosine);
                    let at = i * KEY + KEY - 64 + 2 * thread;
                    (KEYS[at], KEYS[at + 1]) = turned(KEYS[at], KEYS[at + 1], sine, cosine);
                }
            }
            thread::sync_threads();
            let [page, entry] = unsafe { TO[i] };
            let (page, entry) = (page as usize, entry as usize);
            let to = page * PAGE + entry;

            let value = unsafe { KEYS[i * KEY + thread] };
            let scale = scale_for_fp4(largest(value));
            let value = convert::f32_to_bf16_rne(of_fp4(fp4(value * inverse(scale))) * of_scale(scale));
            if keys_bf16.len() > 0 {
                put!(keys_bf16, to * KEY + thread, value);
            }
            let value = convert::bf16_to_f32(value);
            let scale = scale_for_fp4(largest(value));
            let scaled = value * inverse(scale);
            let next = warp::shuffle_xor_f32(scaled, 1);
            if thread % 2 == 0 {
                put!(keys, page * KEY_PAGE + entry * 64 + thread / 2, fp4x2(scaled, next) as u8);
            }
            if thread % 32 == 0 {
                put!(keys, page * KEY_PAGE + 4096 + entry * 4 + thread / 32, scale as u8);
            }

            let mut pass = 0usize;
            #[unroll]
            while pass < 4 {
                let d = pass * 128 + thread;
                let value = unsafe { VALUES[i * DIM + d] };
                let mut most = value.abs();
                most = most.max(warp::shuffle_xor_f32(most, 8));
                most = most.max(warp::shuffle_xor_f32(most, 4));
                most = most.max(warp::shuffle_xor_f32(most, 2));
                most = most.max(warp::shuffle_xor_f32(most, 1));
                let scale = fp8(most.max(6.0 / 512.0) * (1.0 / 6.0));
                let by = of_fp8(scale);
                let code = fp4(value / by);
                if entries_bf16.len() > 0 {
                    put!(entries_bf16, to * DIM + d, convert::f32_to_bf16_rne(of_fp4(code) * by));
                }
                if entries.len() > 0 {
                    let code = if code == 8 { 0 } else { code };
                    let next = warp::shuffle_xor(code, 1);
                    if thread % 2 == 0 {
                        put!(entries, to * ENTRY + d / 2, (code | next << 4) as u8);
                    }
                    if thread % 16 == 0 {
                        put!(entries, to * ENTRY + 256 + d / 16, scale as u8);
                    }
                }
                pass += 1;
            }
            i += 1;
        }
    }
}
