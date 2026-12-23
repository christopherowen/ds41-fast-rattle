//! The matrices' numbers as f32, and the adapter.

use crate::hint;
use cuda_device::{convert, ptx_asm, warp};

#[inline(always)]
pub fn finite(value: f32) -> bool {
    value.to_bits() & 0x7F80_0000 != 0x7F80_0000
}

#[inline(always)]
pub fn finite64(value: f64) -> bool {
    value.abs() < f64::INFINITY
}

/// The four bytes of a word as numbers with a sign.
#[inline(always)]
fn signed(word: u32) -> [f32; 4] {
    [word as i8 as f32, (word >> 8) as i8 as f32, (word >> 16) as i8 as f32, (word >> 24) as i8 as f32]
}

/// Eight int8 as f32.
#[inline(always)]
pub fn from_int8(low: u32, high: u32) -> [f32; 8] {
    let ([a, b, c, d], [e, f, g, h]) = (signed(low), signed(high));
    [a, b, c, d, e, f, g, h]
}

/// Eight bf16 as f32.
#[inline(always)]
pub fn from_bf16(a: u32, b: u32, c: u32, d: u32) -> [f32; 8] {
    let (a, b) = (convert::cvt_f32x2_bf16x2(a), convert::cvt_f32x2_bf16x2(b));
    let (c, d) = (convert::cvt_f32x2_bf16x2(c), convert::cvt_f32x2_bf16x2(d));
    [a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1]
}

/// One bf16 as f32.
#[inline(always)]
pub fn of_bf16(value: u16) -> f32 {
    convert::cvt_f32x2_bf16x2(value as u32).0
}

/// `__float2bfloat16`: the nearest bf16, ties to even. A NaN becomes 0x7FFF, as the instruction has it, and not what
/// `convert::f32_to_bf16_rne` makes of it.
#[inline(always)]
pub fn to_bf16(value: f32) -> u16 {
    let twice: u32;
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %1, %1;", out("=r") twice, in("f") value, options(register_only));
    }
    twice as u16
}

/// What the rank-16 adapter adds to a logit (`res16_apply_f32`, include/ds41_res16_adapter.hpp:1631): `by` times the
/// tanh of the token's row of `u` times `h`.
#[inline(always)]
pub fn adapt(value: f32, u: &[u128], h: &[f32; 16], by: f32, token: usize) -> f32 {
    if by == 0.0 {
        return value;
    }
    let keep = hint::evict_last();
    let (a, b) = (hint::load4(&u[2 * token], keep), hint::load4(&u[2 * token + 1], keep));
    let two = |word: u32, at: usize| {
        let (low, high) = convert::cvt_f32x2_bf16x2(word);
        low.mul_add(h[at], high * h[at + 1])
    };
    let first = (two(a[0], 0) + two(a[1], 2)) + (two(a[2], 4) + two(a[3], 6));
    let second = (two(b[0], 8) + two(b[1], 10)) + (two(b[2], 12) + two(b[3], 14));
    by.mul_add((first + second).tanh(), value)
}

/// A product that stays an instruction of its own. In `a * b - c` nvcc keeps the two steps apart, and Rust's compiler
/// makes one of them, which rounds differently.
#[inline(always)]
pub fn times(a: f64, b: f64) -> f64 {
    let product: f64;
    unsafe {
        ptx_asm!("mul.f64 %0, %1, %2;", out("=d") product, in("d") a, in("d") b, options(register_only));
    }
    product
}

/// `bv_clamp01` (include/ds41_block_verify.hpp:80).
#[inline(always)]
pub fn share(value: f64) -> f64 {
    if !finite64(value) || value < 0.0 {
        0.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

/// `a * b - c` as nvcc leaves it to ptxas: a product and a difference without a rounding mode, which ptxas may make one
/// instruction of. LLVM would do so itself.
#[inline(always)]
pub fn times_less(a: f32, b: f32, c: f32) -> f32 {
    let it: f32;
    unsafe {
        ptx_asm!(
            "{ .reg .f32 one; mul.f32 one, %1, %2; sub.f32 %0, one, %3; }",
            out("=f") it, in("f") a, in("f") b, in("f") c, options(register_only),
        )
    };
    it
}

/// `c - a * b` in the same way.
#[inline(always)]
pub fn less_times(c: f32, a: f32, b: f32) -> f32 {
    let it: f32;
    unsafe {
        ptx_asm!(
            "{ .reg .f32 one; mul.f32 one, %2, %3; sub.f32 %0, %1, one; }",
            out("=f") it, in("f") c, in("f") a, in("f") b, options(register_only),
        )
    };
    it
}

/// `times_less` with f64.
#[inline(always)]
pub fn times_less64(a: f64, b: f64, c: f64) -> f64 {
    let it: f64;
    unsafe {
        ptx_asm!(
            "{ .reg .f64 one; mul.f64 one, %1, %2; sub.f64 %0, one, %3; }",
            out("=d") it, in("d") a, in("d") b, in("d") c, options(register_only),
        )
    };
    it
}

/// `spread`: gives each of four nibbles a byte.
#[inline(always)]
pub fn spread(x: u32) -> u32 {
    let x = (x | x << 8) & 0x00FF_00FF;
    (x | x << 4) & 0x0F0F_0F0F
}

/// Adds a warp's values up in its first lane.
#[inline(always)]
pub fn sum_of_warp(value: f32) -> f32 {
    let value = value + warp::shuffle_down_f32(value, 16);
    let value = value + warp::shuffle_down_f32(value, 8);
    let value = value + warp::shuffle_down_f32(value, 4);
    let value = value + warp::shuffle_down_f32(value, 2);
    value + warp::shuffle_down_f32(value, 1)
}

/// Adds eight products to a sum, from the first to the last.
#[inline(always)]
pub fn dot(sum: f32, a: [f32; 8], b: [f32; 8]) -> f32 {
    let sum = a[3].mul_add(b[3], a[2].mul_add(b[2], a[1].mul_add(b[1], a[0].mul_add(b[0], sum))));
    a[7].mul_add(b[7], a[6].mul_add(b[6], a[5].mul_add(b[5], a[4].mul_add(b[4], sum))))
}
