//! What several kernels of the drafter use. Most are macros, because Lean follows no call that is left in a kernel.

use cuda_device::{convert, float, warp};

/// An element of a dense tensor, which is either `$wide` or `$narrow`. The other one is empty.
macro_rules! dense {
    ($wide:ident, $narrow:ident, $at:expr) => {{
        let at: usize = $at;
        if $wide.is_empty() { convert::bf16_to_f32($narrow[at]) } else { $wide[at] }
    }};
}

/// The sum over a block of 256 threads, in every lane. It adds in the order of ds41-fast's loop, in which thread `t`
/// adds what thread `t + s` has, for `s` from 128 down to 1. That loop has nine barriers, and this has one.
macro_rules! block_sum {
    ($shared:ident, $mine:expr, $thread:ident, $down:path, $from:path) => {{
        $shared[$thread] = $mine;
        thread::sync_threads();
        let at = $thread % 32;
        let even = ($shared[at] + $shared[at + 128]) + ($shared[at + 64] + $shared[at + 192]);
        let odd = ($shared[at + 32] + $shared[at + 160]) + ($shared[at + 96] + $shared[at + 224]);
        warp_sum!(even + odd, $down, $from)
    }};
}

/// The sum over a warp, in lane 0. The other lanes get a part of it.
macro_rules! warp_sum_down {
    ($mine:expr) => {{
        let mut sum: f32 = $mine;
        sum += warp::shuffle_down_f32(sum, 16);
        sum += warp::shuffle_down_f32(sum, 8);
        sum += warp::shuffle_down_f32(sum, 4);
        sum += warp::shuffle_down_f32(sum, 2);
        sum += warp::shuffle_down_f32(sum, 1);
        sum
    }};
}

/// Writes a field of a struct in a `DisjointSlice`, or one element of a field, while others may write other fields.
macro_rules! put_in {
    ($to:ident, $at:expr, $field:ident $([$place:expr])?, $value:expr) => {{
        let at: usize = $at;
        assert!(at < $to.len());
        unsafe { core::ptr::addr_of_mut!((*$to.as_mut_ptr().add(at)).$field $([$place])?).write($value) }
    }};
}

/// The sum over a warp, in every lane: each half of the lanes adds what the other has, from 16 lanes away down to 1.
macro_rules! warp_sum {
    ($mine:expr, $down:path, $from:path) => {{
        let mut sum = $mine;
        sum += $down(sum, 16);
        sum += $down(sum, 8);
        sum += $down(sum, 4);
        sum += $down(sum, 2);
        sum += $down(sum, 1);
        $from(sum, 0)
    }};
}

/// The largest magnitude in the warp. A NaN counts as zero.
#[inline(always)]
pub fn largest(value: f32) -> f32 {
    let bits = value.to_bits() & 0x7FFF_FFFF;
    f32::from_bits(warp::redux_sync_max_u32(u32::MAX, if bits > 0x7F80_0000 { 0 } else { bits }))
}

/// The least ue8m0 scale that brings `amax` within e4m3's 448.
#[inline(always)]
pub fn scale_for(amax: f32) -> u32 {
    ((amax.max(1e-4) * (1.0 / 448.0)).to_bits() + 0x7F_FFFF) >> 23
}

/// The value of a ue8m0 scale.
#[inline(always)]
pub fn of_scale(scale: u32) -> f32 {
    f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
}

/// Two e4m3 codes, the first one in the low byte. `by` is one over the scale.
#[inline(always)]
pub fn e4m3x2(low: f32, high: f32, by: f32) -> u32 {
    let (low, high) = ((low * by).min(448.0).max(-448.0), (high * by).min(448.0).max(-448.0));
    convert::cvt_rn_satfinite_e4m3x2_f32(low, high) as u32
}

/// `value` as it is after its e4m3 code. `of` is the scale and `by` is one over it.
#[inline(always)]
pub fn through_e4m3(value: f32, of: f32, by: f32) -> f32 {
    let code = e4m3x2(value, value, by) as u16;
    convert::cvt_f32_f16x2_lo(convert::cvt_rn_f16x2_e4m3x2(code)) * of
}

/// The sine and the cosine, as `sincosf` gives them, without its table on the stack: `sincosf_exact_nostack`
/// (include/ds41_cuda_primitives.cuh:592).
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let size = bits & 0x7FFF_FFFF;
    let (r, q);
    if size < 0x47CE_4780 {
        let near = unsafe { to_nearest(x * f32::from_bits(0x3F22_F983)) };
        let turns = near as f32;
        let rest = turns.mul_add(f32::from_bits(0xBFC9_0FDA), x);
        let rest = turns.mul_add(f32::from_bits(0xB3A2_2168), rest);
        r = turns.mul_add(f32::from_bits(0xA7C2_34C5), rest);
        q = near;
    } else if size >= 0x7F80_0000 {
        r = x * 0.0;
        q = 0;
    } else {
        // The product of the significand with the words of 2 / pi that matter at this exponent.
        let exponent = bits >> 23 & 0xFF;
        let words = ((exponent & 224) - 128) >> 5;
        let shift = exponent & 31;
        let m = (bits << 8 | 0x8000_0000) as u64;
        let t = 1_011_060_801 * m;
        let t = 3_680_671_129 * m + (t >> 32);
        let w1 = t as u32;
        let t = 4_113_882_560 * m + (t >> 32);
        let w2 = t as u32;
        let t = 4_230_436_817 * m + (t >> 32);
        let w3 = t as u32;
        let t = 1_313_084_713 * m + (t >> 32);
        let w4 = t as u32;
        let t = 2_734_261_102 * m + (t >> 32);
        let (w5, w6) = (t as u32, (t >> 32) as u32);
        let (high, middle, low) = match words {
            0 => (w6, w5, w4),
            1 => (w5, w4, w3),
            2 => (w4, w3, w2),
            _ => (w3, w2, w1),
        };
        let wide = ((high as u64) << 32 | middle as u64) << shift;
        let high = (wide >> 32) as u32;
        let middle = ((((middle as u64) << 32 | low as u64) << shift) >> 32) as u32;
        let (f_high, f_low) = (high << 2 | middle >> 30, middle << 2);
        let turns = ((f_high >> 31) + (high >> 30)) as i32;
        q = if (bits as i32) < 0 { -turns } else { turns };
        let mask = (f_high as i32 >> 31) as u32;
        let rest = ((f_high ^ mask) as u64) << 32 | (f_low ^ mask) as u64;
        let rest = (rest as i64 as f64 * f64::from_bits(0x3BF9_21FB_5444_2D19)) as f32;
        r = if ((f_high ^ bits) as i32) < 0 { -rest } else { rest };
    }
    let r2 = r * r;
    let c = r2.mul_add(f32::from_bits(0x37CB_AC00), f32::from_bits(0xBAB6_07ED));
    let c = c.mul_add(r2, f32::from_bits(0x3D2A_AABB));
    let c = c.mul_add(r2, f32::from_bits(0xBEFF_FFFF));
    let c = c.mul_add(r2, 1.0);
    let r3 = r2.mul_add(r, 0.0);
    let s = r2.mul_add(f32::from_bits(0xB94D_4153), f32::from_bits(0x3C08_85E4));
    let s = s.mul_add(r2, f32::from_bits(0xBE2A_AAA8));
    let s = s.mul_add(r3, r);
    let (sine, cosine) = if q & 1 != 0 { (c, s) } else { (s, c) };
    let sine = if q & 2 != 0 { -sine } else { sine };
    let cosine = if q.wrapping_add(1) & 2 != 0 { -cosine } else { cosine };
    (sine, cosine)
}

/// The nearest integer, ties to even. `x` has to be in the range of an `i32`.
#[inline(always)]
pub unsafe fn to_nearest(x: f32) -> i32 {
    let near: i32;
    unsafe {
        cuda_device::ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") near, in("f") x, options(register_only));
    }
    near
}

/// The hyperbolic tangent, as libdevice's `tanhf` gives it.
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let size = x.abs();
    if size >= 0.6 {
        let power = float::ex2_approx_ftz_f32(size * f32::from_bits(0x4038_AA3B));
        let part = float::rcp_approx_ftz_f32(power + 1.0).mul_add(-2.0, 1.0);
        (if size >= f32::from_bits(0x4110_2CB4) { 1.0 } else { part }).copysign(x)
    } else {
        let square = x * x;
        let sum = square.mul_add(f32::from_bits(0x3C80_F082), f32::from_bits(0xBD56_3CAE));
        let sum = sum.mul_add(square, f32::from_bits(0x3E08_5941));
        let sum = sum.mul_add(square, f32::from_bits(0xBEAA_A9ED));
        sum.mul_add(square, 0.0).mul_add(x, x)
    }
}
