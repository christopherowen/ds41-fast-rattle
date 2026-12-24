//! What a layer leaves for later tokens: the window's ring, the 2:1 pooled entries with their carry, and the pages of
//! compressed entries and index keys. Also the Engram's gate, which adds to the four streams.
//!
//! The paths and lines are those of ds41-fast's src/runtime.

use crate::norms::inverse_rms;
use crate::prim::{
    evict_first, fp4, fp4x2, fp8, inverse, largest, load4, of_fp4, of_fp8, of_scale, scale_for_fp4, sin_cos, store4,
};
use crate::{cast, place};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{Grid, Quad, difference, put, take};

/// A head's dimensions, and those of an index key.
const DIM: usize = 512;
const KEY: usize = 128;
const WINDOW: usize = 128;
/// Entries of a page.
const PAGE: usize = 64;
/// Layers that write compressed entries, and those of them that pool two tokens to one.
const SOURCES: usize = 4;
const POOLED: usize = 3;
/// Bytes of a page of index keys: 64 bytes of e2m1 for each key, and then four scales for each.
const KEY_PAGE: usize = 4352;
/// Bytes of a compressed entry: 256 of e2m1, and 32 scales.
const ENTRY: usize = 288;

/// An f64 with the value of an f32, made without a conversion for normal numbers.
#[inline(always)]
fn widen(value: f32) -> f64 {
    let bits = value.to_bits();
    let size = bits & 0x7FFF_FFFF;
    if size.wrapping_sub(0x0080_0000) >= 0x7F00_0000 {
        return if size == 0 { f64::from_bits((bits as u64) << 32) } else { value as f64 };
    }
    let high = bits & 0x8000_0000 | ((size >> 3) + 0x3800_0000);
    f64::from_bits((high as u64) << 32 | (bits << 29) as u64)
}

/// Whether a value is zero, or from 2^-62 to 2^63, so that a product of two stays normal in f32.
#[inline(always)]
fn mild(value: f32) -> bool {
    let size = value.to_bits() & 0x7FFF_FFFF;
    size == 0 || size.wrapping_sub(0x2080_0000) < 0x3E80_0000
}

/// `rt_engram_gate_add_prefill_kernel` (09_engram_csa2_kv.cuh:13): adds a row's Engram value to one of its four
/// streams, times a gate that comes from how well the stream and the stream's key agree. `images` has a mark for each
/// row that an image fills, which the kernel skips, or is empty. `sources` has which row of the Engram a row gets, or
/// is empty. The weights have one row, or one for each stream.
#[cuda_module]
pub mod add_engram {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        streams.len() == 2560 * rows, 4 <= grid.x, rows <= grid.y,
    ))]
    pub fn add_engram(
        mut streams: DisjointSlice<Quad, Grid>, engram: &[Quad], query: &[Quad], key: &[Quad], rows: u32, epsilon: f32,
        sources: &[u32], images: &[u8],
    ) {
        static mut STREAM: SharedArray<u16, 5120, 16> = SharedArray::UNINIT;
        static mut KEYS: SharedArray<u16, 5120, 16> = SharedArray::UNINIT;
        static mut BY_STREAM: SharedArray<u16, 5120, 16> = SharedArray::UNINIT;
        static mut BY_KEY: SharedArray<u16, 5120, 16> = SharedArray::UNINIT;
        static mut A: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut B: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut AB: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut GATE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let stream = thread::blockIdx_x() as usize;
        let row = thread::blockIdx_y() as usize;
        if row >= rows as usize || stream >= 4 || (images.len() > 0 && images[row] != 0) {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let source = if sources.len() > 0 { sources[row] as usize } else { row };
        let policy = evict_first();
        let first = (row * 4 + stream) * 640;
        let first_query = if query.len() > 640 { stream * 640 } else { 0 };
        let first_key = if key.len() > 640 { stream * 640 } else { 0 };
        let mut turn = 0usize;
        #[unroll]
        while turn < 3 {
            let at = turn * 256 + thread;
            if at < 640 {
                let from: *mut Quad = place!(streams, first + at, 1);
                let values = load4(unsafe { &*from }, policy);
                unsafe { *cast!(STREAM, Quad, 8, at) = values };
                let values = load4(&engram[(source * 5 + stream) * 640 + at], policy);
                unsafe { *cast!(KEYS, Quad, 8, at) = values };
                unsafe { *cast!(BY_STREAM, Quad, 8, at) = query[first_query + at] };
                unsafe { *cast!(BY_KEY, Quad, 8, at) = key[first_key + at] };
            }
            turn += 1;
        }
        thread::sync_threads();
        let (mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0f64);
        let mut d = thread;
        while d < 5120 {
            let (a, b, by_a, by_b) = unsafe {
                (
                    convert::bf16_to_f32(STREAM[d]), convert::bf16_to_f32(KEYS[d]),
                    convert::bf16_to_f32(BY_STREAM[d]), convert::bf16_to_f32(BY_KEY[d]),
                )
            };
            let (wide_a, wide_b) = (widen(a), widen(b));
            aa = wide_a.mul_add(wide_a, aa);
            bb = wide_b.mul_add(wide_b, bb);
            ab = if mild(a) && mild(b) && mild(by_a) && mild(by_b) {
                widen(a * b).mul_add(widen(by_a * by_b), ab)
            } else {
                (wide_a * (widen(by_a) * widen(by_b))).mul_add(wide_b, ab)
            };
            d += 256;
        }
        unsafe {
            A[thread] = aa;
            B[thread] = bb;
            AB[thread] = ab;
        }
        thread::sync_threads();
        let mut half = 128usize;
        while half > 0 {
            if thread < half {
                unsafe {
                    A[thread] += A[thread + half];
                    B[thread] += B[thread + half];
                    AB[thread] += AB[thread + half];
                }
            }
            thread::sync_threads();
            half /= 2;
        }
        if thread == 0 {
            unsafe {
                let epsilon = epsilon as f64;
                let by = (1.0 / A[0].mul_add(1.0 / 5120.0, epsilon).sqrt())
                    * (1.0 / B[0].mul_add(1.0 / 5120.0, epsilon).sqrt());
                let agree = AB[0] * by / 5120.0f64.sqrt();
                let size = (agree as f32).abs().max(1e-6).sqrt();
                GATE[0] = 1.0 / (1.0 + (-(if agree < 0.0 { -size } else { size })).exp());
            }
        }
        thread::sync_threads();
        let gate = unsafe { GATE[0] };
        let mut turn = 0usize;
        #[unroll]
        while turn < 3 {
            let at = turn * 256 + thread;
            if at < 640 {
                let old = unsafe { *cast!(STREAM, Quad, 8, at) };
                let more = load4(&engram[(source * 5 + 4) * 640 + at], policy);
                let sum = Quad(
                    add_scaled(old.0, more.0, gate), add_scaled(old.1, more.1, gate), add_scaled(old.2, more.2, gate),
                    add_scaled(old.3, more.3, gate),
                );
                let to = place!(streams, first + at, 1);
                unsafe { store4(to, sum, policy) };
            }
            turn += 1;
        }
    }
}

/// `to + by * more` for two bf16 values.
#[inline(always)]
fn add_scaled(to: u32, more: u32, by: f32) -> u32 {
    let ((a, b), (c, d)) = (convert::cvt_f32x2_bf16x2(to), convert::cvt_f32x2_bf16x2(more));
    convert::cvt_bf16x2_f32(by.mul_add(c, a), by.mul_add(d, b))
}

/// `rt_kv_win_ring_commit_kernel` (09_engram_csa2_kv.cuh:146): each row's keys and values into the ring of the last 128
/// positions, which every slot has for every layer. Where several rows go to one place, the last one does. `ordered`
/// says that all rows are of one slot, at positions that follow each other.
#[cuda_module]
pub mod commit_bf16_window {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        values.len() == 512 * rows, slots.len() == rows, positions.len() == rows, layer < layers, 2 <= grid.x,
        rows <= grid.y,
    ))]
    pub fn commit_bf16_window(
        values: &[u16], slots: &[u32], positions: &[i32], mut ring: DisjointSlice<u16, Grid>, rows: u32, layer: u32,
        layers: u32, ordered: u32,
    ) {
        static mut LATER: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let rows = rows as usize;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows || d >= DIM {
            return;
        }
        let slot = slots[row];
        let position = positions[row];
        let next = row + WINDOW;
        if next < rows && slots[next] == slot && positions[next] == position + WINDOW as i32 {
            return;
        }
        let place = position as usize % WINDOW;
        if ordered == 0 && rows > WINDOW {
            if thread::threadIdx_x() == 0 {
                let mut later = 0u32;
                let mut other = row + 1;
                while other < rows {
                    if slots[other] == slot
                        && positions[other] as usize % WINDOW == place
                        && positions[other] >= position
                    {
                        later = 1;
                        break;
                    }
                    other += 1;
                }
                unsafe { LATER[0] = later };
            }
            thread::sync_threads();
            if unsafe { LATER[0] } != 0 {
                return;
            }
        }
        let to = ((slot as usize * layers as usize + layer as usize) * WINDOW + place) * DIM + d;
        put!(ring, to, values[row * DIM + d]);
    }
}

/// `rt_csa2_build_pairs_kernel` (09_engram_csa2_kv.cuh:202): for a token at an odd position, the row with the token
/// before it, or -1. For one at an even position, whether the token after it is missing, and so whether to carry it.
#[cuda_module]
pub mod pair_tokens {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        slots.len() == positions.len(), even.len() == positions.len(), carry.len() == positions.len(),
        positions.len() <= 256 * grid.x,
    ))]
    pub fn pair_tokens(slots: &[u32], positions: &[i32], mut even: DisjointSlice<i32>, mut carry: DisjointSlice<i32>) {
        let _ = launch;
        let rows = positions.len();
        let row = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows {
            return;
        }
        let slot = slots[row];
        let position = positions[row];
        let odd = position & 1 == 1;
        // The other token is mostly in the row next to this one.
        let wanted = if odd { position.wrapping_sub(1) } else { position.wrapping_add(1) };
        let near = if odd { row.wrapping_sub(1) } else { row + 1 };
        let mut found = -1i32;
        if near < rows && slots[near] == slot && positions[near] == wanted {
            found = near as i32;
        } else {
            let mut other = 0usize;
            while other < rows {
                if slots[other] == slot && positions[other] == wanted {
                    found = other as i32;
                    break;
                }
                other += 1;
            }
        }
        put!(even, row, if odd { found } else { -1 });
        put!(carry, row, if odd || found >= 0 { 0 } else { 1 });
    }
}

#[cuda_module]
pub mod move_rows {
    use super::*;

    /// `rt_rebase_batch_win_prev_kernel` (09_engram_csa2_kv.cuh:189): moves indexes back by the rows that were cut off
    /// before them, and makes those of such rows -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (rows.len() <= 256 * grid.x))]
    #[verify(no_oob_idx(rows), disjoint_writes(rows))]
    pub fn move_rows(rows: &mut [i32], by: i32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < rows.len() {
            let row = rows[at];
            rows[at] = if row >= by { row.wrapping_sub(by) } else { -1 };
        }
    }
}

/// `rt_csa2_pool_2to1_kernel` (09_engram_csa2_kv.cuh:244): the mean of two tokens' values, weighted by the softmax of
/// their scores. The first one is in the row that `even` names, or in the slot's carry, which is then used up. There
/// is a score for each dimension, or one for all.
#[cuda_module]
pub mod pool_with_carry {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        values.len() == 512 * rows, slots.len() == rows, positions.len() == rows, even.len() == rows,
        pooled.len() == 512 * rows, scores.len() == width * rows, 2 <= grid.x, rows <= grid.y,
    ))]
    pub fn pool_with_carry(
        values: &[f32], scores: &[f32], slots: &[u32], positions: &[i32], even: &[u32], carry: &[f32],
        carry_scores: &[f32], mut carried: DisjointSlice<i32, Grid>, mut pooled: DisjointSlice<u16, Grid>, rows: u32,
        source: u32, width: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows as usize || d >= DIM || positions[row] & 1 == 0 {
            return;
        }
        let first = even[row] as usize;
        let at = if width == 1 { 0 } else { d };
        let of_carry = slots[row] as usize * POOLED + source as usize;
        let paired = first < rows as usize;
        let (from, from_score) = if paired { (first * DIM + d, first * width as usize + at) } else { (0, 0) };
        let (kept, kept_score) = (of_carry * DIM + d, of_carry * DIM + at);
        let a = if paired { values[from] } else { carry[kept] };
        let score_a = if paired { scores[from_score] } else { carry_scores[kept_score] };
        let b = values[row * DIM + d];
        let score_b = scores[row * width as usize + at];
        let most = score_a.max(score_b);
        let of_a = (score_a - most).exp();
        let of_b = (score_b - most).exp();
        let mean = a.mul_add(of_a, b * of_b) * (1.0 / (of_a + of_b));
        put!(pooled, row * DIM + d, convert::f32_to_bf16_rne(mean));
        if d == 0 && !paired {
            put!(carried, of_carry, -1);
        }
    }
}

/// `rt_csa2_save_even_carry_kernel` (09_engram_csa2_kv.cuh:288): keeps a slot's last token, if it waits for the next
/// one.
#[cuda_module]
pub mod keep_even {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        values.len() == 512 * rows, slots.len() == rows, positions.len() == rows, keep.len() == rows,
        scores.len() == width * rows, 2 <= grid.x, rows <= grid.y,
    ))]
    pub fn keep_even(
        values: &[f32], scores: &[f32], slots: &[u32], positions: &[i32], keep: &[u32],
        mut carry: DisjointSlice<f32, Grid>, mut carry_scores: DisjointSlice<f32, Grid>,
        mut carried: DisjointSlice<i32, Grid>, rows: u32, source: u32, width: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows as usize || d >= DIM || keep[row] == 0 {
            return;
        }
        let to = slots[row] as usize * POOLED + source as usize;
        put!(carry, to * DIM + d, values[row * DIM + d]);
        if d < width as usize {
            put!(carry_scores, to * DIM + d, scores[row * width as usize + d]);
        }
        if d == 0 {
            put!(carried, to, positions[row]);
        }
    }
}

/// `rt_csa2_write_compressed_pool_kernel` (09_engram_csa2_kv.cuh:319): a row's compressed entry and its index key into
/// the slot's page. The key is the entry times a matrix, normed. Both have their last 64 dimensions rotated, and are
/// rounded to e2m1: the key with a ue8m0 scale for each 32 values, the entry with an e4m3 scale for each 16. With
/// `ratio` 2, only rows at odd positions have an entry. The two bf16 copies are written where there are any, and
/// `keep_minus` says whether an entry's -0 stays one.
#[cuda_module]
pub mod write_entries {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        latent.len() == 512 * rows, slots.len() == rows, positions.len() == rows, speeds.len() == 32,
        source < 4, ratio >= 1, rows <= grid.x,
    ))]
    pub fn write_entries(
        latent: &[u16], matrix_wide: &[f32], matrix: &[Quad], wide: &[f32], narrow: &[u16], slots: &[u32],
        positions: &[i32], pages: &[i32], speeds: &[f32], mut entries_bf16: DisjointSlice<u16>,
        mut entries: DisjointSlice<u8>, mut keys_bf16: DisjointSlice<u16>, rows: u32, source: u32, ratio: u32,
        pages_per_slot: u32, epsilon: f32, mut keys: DisjointSlice<u8>, keep_minus: u32,
    ) {
        static mut ENTRY_ROW: SharedArray<f32, DIM> = SharedArray::UNINIT;
        static mut KEY_ROW: SharedArray<f32, KEY> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, KEY> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        if row >= rows as usize {
            return;
        }
        let position = positions[row] as u32;
        if ratio == 2 && position & 1 == 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let entry = position / ratio;
        let turned_by = (entry * ratio) as f32;
        let page = (slots[row] as usize * SOURCES + source as usize) * pages_per_slot as usize + entry as usize / PAGE;
        let page = pages[page];
        if page < 0 {
            return;
        }
        let to = page as usize * PAGE + entry as usize % PAGE;
        unsafe {
            ENTRY_ROW[thread] = convert::bf16_to_f32(latent[row * DIM + thread]);
            ENTRY_ROW[256 + thread] = convert::bf16_to_f32(latent[row * DIM + 256 + thread]);
        }
        thread::sync_threads();
        if thread < KEY {
            let mut dot = 0.0f32;
            if matrix.len() > 0 {
                let mut k = 0usize;
                #[unroll(4)]
                while k < 64 {
                    let by = matrix[thread * 64 + k];
                    let ((a, b), (c, d)) = (convert::cvt_f32x2_bf16x2(by.0), convert::cvt_f32x2_bf16x2(by.1));
                    let ((e, f), (g, h)) = (convert::cvt_f32x2_bf16x2(by.2), convert::cvt_f32x2_bf16x2(by.3));
                    let at = k * 8;
                    unsafe {
                        dot = ENTRY_ROW[at].mul_add(a, ENTRY_ROW[at + 1].mul_add(b, dot));
                        dot = ENTRY_ROW[at + 2].mul_add(c, ENTRY_ROW[at + 3].mul_add(d, dot));
                        dot = ENTRY_ROW[at + 4].mul_add(e, ENTRY_ROW[at + 5].mul_add(f, dot));
                        dot = ENTRY_ROW[at + 6].mul_add(g, ENTRY_ROW[at + 7].mul_add(h, dot));
                    }
                    k += 1;
                }
            } else {
                let mut k = 0usize;
                #[unroll(4)]
                while k < DIM {
                    dot = unsafe { ENTRY_ROW[k] }.mul_add(matrix_wide[thread * DIM + k], dot);
                    k += 1;
                }
            }
            let value = convert::bf16_to_f32(convert::f32_to_bf16_rne(dot));
            unsafe {
                KEY_ROW[thread] = value;
                SUMS[thread] = value as f64 * value as f64;
            }
        }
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
        if thread < KEY {
            let weight = if thread < wide.len() { wide[thread] } else { convert::bf16_to_f32(narrow[thread]) };
            unsafe {
                KEY_ROW[thread] = convert::bf16_to_f32(convert::f32_to_bf16_rne(weight * (KEY_ROW[thread] * by)));
            }
        }
        thread::sync_threads();
        if thread < 32 {
            let (sine, cosine) = sin_cos(turned_by * speeds[thread]);
            unsafe {
                let at = DIM - 64 + 2 * thread;
                let (a, b) = (ENTRY_ROW[at], ENTRY_ROW[at + 1]);
                ENTRY_ROW[at] = convert::bf16_to_f32(convert::f32_to_bf16_rne(difference!(a, cosine, b, sine)));
                ENTRY_ROW[at + 1] = convert::bf16_to_f32(convert::f32_to_bf16_rne(b.mul_add(cosine, a * sine)));
                let at = KEY - 64 + 2 * thread;
                let (a, b) = (KEY_ROW[at], KEY_ROW[at + 1]);
                KEY_ROW[at] = convert::bf16_to_f32(convert::f32_to_bf16_rne(difference!(a, cosine, b, sine)));
                KEY_ROW[at + 1] = convert::bf16_to_f32(convert::f32_to_bf16_rne(a.mul_add(sine, b * cosine)));
            }
        }
        thread::sync_threads();
        if thread < KEY {
            let value = unsafe { KEY_ROW[thread] };
            let scale = scale_for_fp4(largest(value));
            let code = fp4(value * inverse(scale));
            if keys_bf16.len() > 0 {
                put!(keys_bf16, to * KEY + thread, convert::f32_to_bf16_rne(of_fp4(code) * of_scale(scale)));
            }
            if keys.len() > 0 {
                let next = warp::shuffle_xor(code, 1);
                let (first, entry) = (page as usize * KEY_PAGE, entry as usize % PAGE);
                if thread % 2 == 0 {
                    put!(keys, first + entry * 64 + thread / 2, (code | next << 4) as u8);
                }
                if thread % 32 == 0 {
                    put!(keys, first + 4096 + entry * 4 + thread / 32, scale as u8);
                }
            }
        }
        let mut half = 0usize;
        #[unroll]
        while half < 2 {
            let d = half * 256 + thread;
            let value = unsafe { ENTRY_ROW[d] };
            let mut most = value.abs();
            most = most.max(warp::shuffle_xor_f32(most, 8));
            most = most.max(warp::shuffle_xor_f32(most, 4));
            most = most.max(warp::shuffle_xor_f32(most, 2));
            most = most.max(warp::shuffle_xor_f32(most, 1));
            let scale = fp8(most.max(6.0 * (1.0 / 512.0)) * (1.0 / 6.0));
            let by = of_fp8(scale);
            let code = fp4(value / by);
            if entries_bf16.len() > 0 {
                put!(entries_bf16, to * DIM + d, convert::f32_to_bf16_rne(of_fp4(code) * by));
            }
            if entries.len() > 0 {
                let code = if code == 8 && keep_minus == 0 { 0 } else { code };
                let next = warp::shuffle_xor(code, 1);
                if thread % 2 == 0 {
                    put!(entries, to * ENTRY + d / 2, (code | next << 4) as u8);
                }
                if thread % 16 == 0 {
                    put!(entries, to * ENTRY + 256 + d / 16, scale as u8);
                }
            }
            half += 1;
        }
    }
}

/// `rt_repack_index_prefix_kernel` (09_engram_csa2_kv.cuh:542) with its `PrefillIndexWriter`: rounds the keys at the
/// start of a page once more, a block for each, so that they get the scale and the zeros that a longer append would
/// give them. The first element of `page` is the page.
#[cuda_module]
pub mod repack_keys {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    // No grid in the contract: a block packs one entry of the page, and only the launch says how many it has.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (page.len() >= 1))]
    pub fn repack_keys(page: &[i32], mut keys: DisjointSlice<u8>) {
        let _ = launch;
        let page = page[0];
        if page < 0 {
            return;
        }
        let entry = thread::blockIdx_x() as usize;
        let d = thread::threadIdx_x() as usize;
        assert!(entry < PAGE);
        let codes = page as usize * KEY_PAGE + entry * 64 + d / 2;
        let scales = page as usize * KEY_PAGE + 4096 + entry * 4 + d / 32;
        let code = take!(keys, codes) as u32 >> (d % 2 * 4) & 15;
        let value = convert::f32_to_bf16_rne(of_fp4(code) * of_scale(take!(keys, scales) as u32));
        warp::sync_mask(u32::MAX);
        let value = convert::bf16_to_f32(value);
        let scale = scale_for_fp4(largest(value));
        let scaled = value * inverse(scale);
        let next = warp::shuffle_xor_f32(scaled, 1);
        if d % 2 == 0 {
            put!(keys, codes, fp4x2(scaled, next) as u8);
        }
        if d % 32 == 0 {
            put!(keys, scales, scale as u8);
        }
    }
}
