//! The Engram: its rows as bf16, the codes for its projection, and the gate that adds it to the four streams.
//!
//! The paths and lines are those of ds41-fast.

use crate::tools::{either, largest, scale_for, two};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, kernel, launch_bounds, launch_contract, thread, verify,
    warp,
};
use ds41_common::{Grid, HIDDEN, inverse, put, take};

/// The columns of an Engram row: a key for each of the four streams, and the value.
const ENGRAM: usize = 5 * HIDDEN;

/// A row of weights for all streams, or one for each, in f32 or bf16: the other one of the two is empty.
#[derive(Clone, Copy)]
struct Weights<'a> {
    wide: &'a [f32],
    narrow: &'a [u16],
}

impl Weights<'_> {
    /// Where the weights of a stream begin.
    #[inline(always)]
    fn first(&self, stream: usize) -> usize {
        if self.wide.len() > HIDDEN || self.narrow.len() > HIDDEN { stream * HIDDEN } else { 0 }
    }

    #[inline(always)]
    fn at(&self, at: usize) -> f64 {
        either(self.wide, self.narrow, at) as f64
    }
}

/// Where a block's stream and the Engram row for it are.
#[derive(Clone, Copy)]
struct Places {
    stream: usize,
    /// Of the stream, its key, and the value.
    own: usize,
    key: usize,
    value: usize,
}

/// What a block has to do, unless its row is an image's or not there.
#[inline(always)]
fn places(rows: u32, sources: &[u32], images: &[u8]) -> Option<Places> {
    let (stream, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
    if row >= rows as usize || stream >= 4 || (images.len() > 0 && images[row] != 0) {
        return None;
    }
    let source = if sources.len() > 0 { sources[row] as usize } else { row };
    Some(Places {
        stream, own: (row * 4 + stream) * HIDDEN, key: source * ENGRAM + stream * HIDDEN,
        value: source * ENGRAM + 4 * HIDDEN,
    })
}

/// How far the value goes into the stream, from the squares of the stream and the key and their weighted product.
#[inline(always)]
fn gate_of(own: f64, key: f64, both: f64, epsilon: f32) -> f32 {
    let (n, epsilon) = (HIDDEN as f64, epsilon as f64);
    let by = (1.0 / (own / n + epsilon).sqrt()) * (1.0 / (key / n + epsilon).sqrt());
    let agree = both * by / n.sqrt();
    let size = (agree as f32).abs().max(1e-6).sqrt();
    1.0 / (1.0 + (-(if agree < 0.0 { -size } else { size })).exp())
}

/// Adds up the three sums of the block's threads in the order of a tree, and makes the gate of them.
///
/// # Safety
/// All threads of the block call it together, with 768 sums and a gate in shared memory. Each has written its three.
#[device]
#[inline(always)]
unsafe fn agree(sums: *const f64, gate: *mut f32, thread: usize, epsilon: f32) -> f32 {
    thread::sync_threads();
    if thread < 32 {
        let mut totals = [0.0f64; 3];
        #[unroll]
        for i in 0..3usize {
            let of = |k: usize| unsafe { *sums.add(i * 256 + k * 32 + thread) };
            totals[i] = ((of(0) + of(4)) + (of(2) + of(6))) + ((of(1) + of(5)) + (of(3) + of(7)));
        }
        #[unroll]
        for step in 0..5usize {
            let far = 16 >> step;
            #[unroll]
            for i in 0..3usize {
                let other = warp::shuffle_down_f64(totals[i], far as u32);
                if thread < far {
                    totals[i] += other;
                }
            }
        }
        if thread == 0 {
            unsafe { *gate = gate_of(totals[0], totals[1], totals[2], epsilon) };
        }
    }
    thread::sync_threads();
    unsafe { *gate }
}

/// Makes a kernel that adds a row's Engram value to one of its four streams, times a gate that comes from how well the
/// stream and the stream's key agree. `images` has a mark for each row that an image fills, which the kernel skips, or
/// is empty. `sources` has the Engram row of each row, or is empty. `$weight` is the weight of column `$at`.
macro_rules! gate {
    (
        $(#[doc = $doc:literal])* $name:ident, [$($weights:tt)*], |$it:ident, $at:ident| $weight:expr
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                streams.len() == 20480 * rows, 4 <= grid.x, rows <= grid.y,
            ))]
            pub fn $name(
                mut streams: DisjointSlice<u16, Grid>, engram: &[u16], $($weights)*, rows: u32, epsilon: f32,
                sources: &[u32], images: &[u8],
            ) {
                static mut SUMS: SharedArray<f64, 768> = SharedArray::UNINIT;
                static mut GATE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let Some($it) = places(rows, sources, images) else { return };
                let thread = thread::threadIdx_x() as usize;
                let (mut own, mut key, mut both) = (0.0f64, 0.0f64, 0.0f64);
                let mut $at = thread;
                while $at < HIDDEN {
                    let a = convert::bf16_to_f32(take!(streams, $it.own + $at)) as f64;
                    let b = convert::bf16_to_f32(engram[$it.key + $at]) as f64;
                    let weight: f64 = $weight;
                    own = a.mul_add(a, own);
                    key = b.mul_add(b, key);
                    both = (a * weight).mul_add(b, both);
                    $at += 256;
                }
                let sums = &raw mut SUMS as *mut f64;
                let gate = unsafe {
                    *sums.add(thread) = own;
                    *sums.add(256 + thread) = key;
                    *sums.add(512 + thread) = both;
                    agree(sums, &raw mut GATE as *mut f32, thread, epsilon)
                };
                let mut at = thread;
                while at < HIDDEN {
                    let old = convert::bf16_to_f32(take!(streams, $it.own + at));
                    let value = convert::bf16_to_f32(engram[$it.value + at]);
                    put!(streams, $it.own + at, convert::f32_to_bf16_rne(gate.mul_add(value, old)));
                    at += 256;
                }
            }
        }
    };
}
gate!(
    /// `rt_engram_gate_add_fast_kernel<false>` (include/ds41_engram_gate.cuh:87), and `rt_engram_gate_add_kernel` (:9),
    /// which adds up in the same order with more barriers.
    add_engram_rows, [query: &[f32], query_bf16: &[u16], key: &[f32], key_bf16: &[u16]],
    |it, at| {
        let query = Weights { wide: query, narrow: query_bf16 };
        let key = Weights { wide: key, narrow: key_bf16 };
        query.at(query.first(it.stream) + at) * key.at(key.first(it.stream) + at)
    }
);
gate!(
    /// `rt_engram_gate_add_fast_kernel<true>` (include/ds41_engram_gate.cuh:87), with the products of the weights.
    add_engram_rows_by_products, [products: &[f32]],
    |it, at| products[if products.len() > HIDDEN { it.stream * HIDDEN } else { 0 } + at] as f64
);

#[cuda_module]
pub mod multiply_weights {
    use super::*;

    /// `rt_engram_weight_product_kernel` (include/ds41_engram_gate.cuh:161): the products of the weights of the query
    /// and the key in f32. `inexact` counts those that f32 can't hold.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (inexact.len() == 1))]
    pub fn multiply_weights(
        query: &[f32], query_bf16: &[u16], key: &[f32], key_bf16: &[u16], mut products: DisjointSlice<f32>,
        inexact: &[DeviceAtomicU32],
    ) {
        let _ = launch;
        let query = Weights { wide: query, narrow: query_bf16 };
        let key = Weights { wide: key, narrow: key_bf16 };
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < products.len() {
            let (stream, column) = (at / HIDDEN, at % HIDDEN);
            let product = query.at(query.first(stream) + column) * key.at(key.first(stream) + column);
            let rounded = product as f32;
            put!(products, at, rounded);
            if rounded as f64 != product {
                inexact[0].fetch_add(1, Relaxed);
            }
            at += thread::gridDim_x() as usize * 256;
        }
    }
}

#[cuda_module]
pub mod gather_coded {
    use super::*;

    /// `rt_engram_gather_quant_mxfp8_kernel` (include/ds41_engram_dedup.hpp:196): the e4m3 codes of the rows `which` of
    /// `x`, with a scale for 32 columns. Eight threads take 32 columns.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 8 * scales.len(), scales.len() <= 16 * grid.x,
    ))]
    pub fn gather_coded(
        x: &[u64], which: &[u32], mut codes: DisjointSlice<u32>, mut scales: DisjointSlice<u8>, groups: u32,
    ) {
        let _ = launch;
        let (thread, groups) = (thread::threadIdx_x() as usize, groups as usize);
        let (at, lane) = (thread::blockIdx_x() as usize * 16 + thread / 8, thread % 8);
        if at >= scales.len() {
            return;
        }
        let (row, group) = (at / groups, at % groups);
        let four = x[(which[row] as usize * groups + group) * 8 + lane];
        let ((a, b), (c, d)) = (two!(four as u32, 0), two!((four >> 32) as u32, 0));
        let most = largest!(a.abs().max(b.abs()).max(c.abs().max(d.abs())), 1 2 4);
        let scale = scale_for(most);
        let by = inverse(scale);
        let code = |x: f32, y: f32| {
            let (x, y) = ((x * by).min(448.0).max(-448.0), (y * by).min(448.0).max(-448.0));
            convert::cvt_rn_satfinite_e4m3x2_f32(x, y) as u32
        };
        put!(codes, at * 8 + lane, code(a, b) | code(c, d) << 16);
        if lane == 0 {
            put!(scales, at, scale as u8);
        }
    }
}

#[cuda_module]
pub mod decode_rows {
    use super::*;

    /// `rt_engram_dequant_264b_to_bf16_kernel` (src/engine/07_engram_store.cuh:112): rows of 256 e4m3 codes with a
    /// scale for each 32, as bf16. Both slices must hold whole rows: their ratio alone also allows 33 bytes
    /// and 32 outputs, with no room for the scales.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == 264 * count, out.len() == 256 * count,
    ))]
    #[verify(no_oob_idx(rows, out), disjoint_writes(out), writes_all_elems(out))]
    pub fn decode_rows(rows: &[u8], out: &mut [u16], count: u32) {
        let _ = (launch, count);
        let (row, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let at = row * 256 + thread;
        if at < out.len() {
            let code = rows[row * 264 + thread] as u16;
            let scale = rows[row * 264 + 256 + thread / 32] as u32;
            let value = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(code)).0;
            // Bit 22 gives 2^-127 when the exponent is zero and a quiet NaN when it is 255.
            let special = ((scale == 0) | (scale == 255)) as u32;
            let by = f32::from_bits(scale << 23 | special << 22);
            out[at] = convert::f32_to_bf16_rne(value * by);
        }
    }
}
