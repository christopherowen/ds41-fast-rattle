//! What becomes of the drafter's weights when they are loaded.
//!
//! The paths and lines are those of include/ds41_dspark_diet_cuda.cuh of ds41-fast, at the commit in upstreams.json.

use crate::values::from_bf16;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// `encode_fp4_e2m1_nibble` (include/ds41_fp4_e2m1.hpp:28): the nearest e2m1 value, ties to even, as its four bits.
#[inline(always)]
fn e2m1(scaled: f32) -> u32 {
    let scaled = if scaled < -6.0 {
        -6.0
    } else if scaled > 6.0 {
        6.0
    } else {
        scaled
    };
    let size = if scaled < 0.0 { -scaled } else { scaled };
    let code = if size <= 0.25 {
        0
    } else if size < 0.75 {
        1
    } else if size <= 1.25 {
        2
    } else if size < 1.75 {
        3
    } else if size <= 2.5 {
        4
    } else if size < 3.5 {
        5
    } else if size <= 5.0 {
        6
    } else {
        7
    };
    if scaled < 0.0 { 8 | code } else { code }
}

/// What four bits of e2m1 stand for.
#[inline(always)]
fn of_e2m1(code: u32) -> f32 {
    let size = match code & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0f32,
    };
    if code & 8 != 0 { -size } else { size }
}

/// `fp8_e4m3fn_to_float_p20a` (include/ds41_dspark_diet.hpp:280). A NaN counts as zero.
#[inline(always)]
fn of_e4m3(byte: u32) -> f32 {
    let (exponent, rest) = (byte >> 3 & 15, byte & 7);
    if exponent == 15 && rest == 7 {
        return 0.0;
    }
    let size = if exponent == 0 {
        rest as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits((exponent + 120) << 23 | rest << 20)
    };
    if byte & 0x80 != 0 { -size } else { size }
}

/// `ue8m0_to_float_p20a` (include/ds41_dspark_diet.hpp:257).
#[inline(always)]
fn of_scale(scale: u32) -> f32 {
    f32::from_bits((if scale == 0 { 1 } else { scale }) << 23)
}

/// `ue8m0_to_inv_float_p20a` (include/ds41_dspark_diet.hpp:262): one over a scale.
#[inline(always)]
fn over_scale(scale: u32) -> f32 {
    f32::from_bits((if scale == 0 { 253 } else if scale >= 254 { 1 } else { 254 - scale }) << 23)
}

/// `ue8m0_from_amax_fp4_p20a` (include/ds41_dspark_diet.hpp:268): the least scale with which e2m1 reaches `most`.
#[inline(always)]
fn scale_for(most: f32) -> u32 {
    let least = 6.0 * f32::from_bits(1 << 23);
    let bits = ((if most > least { most } else { least }) * (1.0 / 6.0)).to_bits();
    let exponent = bits >> 23 & 0xFF;
    let up = bits & 0x007F_FFFF != 0 && exponent < 254;
    let exponent = if up { exponent + 1 } else { exponent };
    if exponent == 0 { 1 } else { exponent & 0xFF }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_quant_mk_head_bf16_to_i8_kernel` (:121): makes int8 of the rank's rows of the Markov head, each with a
    /// scale that takes its greatest magnitude to 127. A warp takes a row, of at most 512 values. A row that the
    /// matrix doesn't have becomes zero, as does its scale.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (vocabulary <= 4 * grid.x))]
    pub fn shorten_head(
        head: &[u128], mut out: DisjointSlice<u64>, mut scales: DisjointSlice<f32>, rows: u32, first: u32,
        vocabulary: u32, wide: u32,
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (row, lane) = (thread::blockIdx_x() as usize * 4 + thread / 32, thread % 32);
        if row >= vocabulary as usize {
            return;
        }
        let from = first as usize + row;
        let (there, eights) = (from < rows as usize, wide as usize / 8);
        let load = |at: usize| {
            let it = head[from * eights + at];
            from_bf16(it as u32, (it >> 32) as u32, (it >> 64) as u32, (it >> 96) as u32)
        };
        let mut most = 0.0f32;
        let mut at = lane;
        while at < eights {
            if there {
                let [a, b, c, d, e, f, g, h] = load(at);
                most = most.max(a.abs().max(b.abs()));
                most = most.max(c.abs().max(d.abs()));
                most = most.max(e.abs().max(f.abs()));
                most = most.max(g.abs().max(h.abs()));
            }
            at += 32;
        }
        let mut k = 0;
        #[unroll]
        while k < 5 {
            most = most.max(warp::shuffle_xor_f32(most, 16 >> k));
            k += 1;
        }
        let (scale, up) = if most > 0.0 { (most / 127.0, 127.0 / most) } else { (0.0, 0.0) };
        if lane == 0 {
            put!(scales, row, scale);
        }
        let near = |value: f32| ((value * up).round_ties_even() as i32).min(127).max(-127) as u8 as u32;
        let four = |a: f32, b: f32, c: f32, d: f32| near(a) | near(b) << 8 | near(c) << 16 | near(d) << 24;
        let mut at = lane;
        while at < eights {
            let mut eight = 0u64;
            if there && most > 0.0 {
                let [a, b, c, d, e, f, g, h] = load(at);
                eight = four(a, b, c, d) as u64 | (four(e, f, g, h) as u64) << 32;
            }
            put!(out, row * eights + at, eight);
            at += 32;
        }
    }

    /// `dspark_quant_fp8_to_mxfp4_kernel` (:59): makes e2m1 of an e4m3 matrix whose tiles of 32 by 32 have a scale
    /// each. In the result, 32 values of a row share one. Of the least scale that reaches all of them and the two
    /// below, it takes the one with the smallest sum of squared errors. A thread takes 32 values.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (rows * columns <= 8192 * grid.x))]
    pub fn shorten_bytes(
        from: &[u128], from_scales: &[u8], mut out: DisjointSlice<u128>, mut scales: DisjointSlice<u8>, rows: u32,
        columns: u32,
    ) {
        let _ = launch;
        let across = columns as usize / 32;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at >= rows as usize * across {
            return;
        }
        let (row, part) = (at / across, at % across);
        let by = of_scale(from_scales[row / 32 * across + part] as u32);
        let bytes = [from[2 * at], from[2 * at + 1]];
        let mut values = [0.0f32; 32];
        let mut most = 0.0f32;
        let mut i = 0;
        #[unroll]
        while i < 32 {
            values[i] = of_e4m3((bytes[i / 16] >> (8 * (i % 16))) as u32 & 0xFF) * by;
            let size = if values[i] < 0.0 { -values[i] } else { values[i] };
            if size > most {
                most = size;
            }
            i += 1;
        }
        let greatest = scale_for(most);
        let (mut best, mut least) = (greatest, 1e38f32);
        let below = if greatest > 2 { 2 } else if greatest > 1 { 1 } else { 0 };
        let mut down = 0;
        while down <= below {
            let scale = greatest - down;
            let (value_of, over) = (of_scale(scale), over_scale(scale));
            let mut error = 0.0f32;
            let mut i = 0;
            #[unroll]
            while i < 32 {
                let off = values[i] - of_e2m1(e2m1(values[i] * over)) * value_of;
                error = off.mul_add(off, error);
                i += 1;
            }
            if error < least {
                least = error;
                best = scale;
            }
            down += 1;
        }
        let over = over_scale(best);
        let mut packed = 0u128;
        let mut i = 0;
        #[unroll]
        while i < 32 {
            packed |= (e2m1(values[i] * over) as u128) << (4 * i);
            i += 1;
        }
        put!(out, at, packed);
        put!(scales, at, best as u8);
    }
}
