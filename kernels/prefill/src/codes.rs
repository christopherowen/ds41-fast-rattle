//! The 16-bit codes in which the ranks send each other the parts of a sum, ds41-fast's CDFP16
//! (include/ds41_cdfp16_rs.hpp). They take about half as many bytes as the floats, and the sum still is the same.
//!
//! 32 neighbouring floats share a byte, their largest exponent. A code has the sign, how far the float's exponent is
//! below the largest one, and the upper bits of its mantissa: 12 if the exponent is at most 6 below, and 9 if it is at
//! most 13 below. A few codes stand for the other floats. So the receiver knows the least and the greatest float that a
//! code may stand for. It adds up the least ones, rounding down, and the greatest ones, rounding up. If both sums give
//! the same bf16 value, the lost bits don't matter. If not, the ranks send each other these floats' lost bits.

use crate::prim::store_codes_cg;
use cuda_device::{convert, ptx_asm, warp};
use ds41_common::Quad;

/// Neighbouring floats that share a largest exponent.
pub const GROUP: usize = 32;

/// What a code has for its lower 15 bits if it has no exponent: for a zero, for a float that is too small for the
/// largest exponent, and for one of which it says nothing.
pub const ZERO: u32 = 0x7E00;
pub const TINY: u32 = 0x7E01;
const OTHER: u32 = 0x7FFF;

/// The exponent of a float, or 0 if it is infinite or not a number.
#[inline(always)]
pub fn exponent(bits: u32) -> u32 {
    let its = bits >> 23 & 0xFF;
    if its == 0xFF { 0 } else { its }
}

/// The largest exponent of four floats.
#[inline(always)]
pub fn largest_of(bits: [u32; 4]) -> u32 {
    exponent(bits[0]).max(exponent(bits[1])).max(exponent(bits[2]).max(exponent(bits[3])))
}

/// The largest number of the lanes in this one's group of 8 or 32.
#[inline(always)]
pub fn largest_of_lanes(mut it: u32, lanes: u32) -> u32 {
    let mut by = 1;
    while by < lanes {
        it = it.max(warp::shuffle_xor(it, by));
        by *= 2;
    }
    it
}

/// The code of a float in a group whose largest exponent is `largest`. `encode_elem` (:287).
#[inline(always)]
pub fn encode(bits: u32, largest: u32) -> u16 {
    let (exponent, mantissa) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
    let below = largest.wrapping_sub(exponent);
    let its = if bits & 0x7FFF_FFFF == 0 {
        ZERO
    } else if exponent == 0xFF {
        OTHER
    } else if exponent == 0 {
        if largest >= 14 { TINY } else { OTHER }
    } else if below <= 6 {
        below << 12 | mantissa >> 11
    } else if below <= 13 {
        7 << 12 | (below - 7) << 9 | mantissa >> 14
    } else {
        TINY
    };
    (bits >> 31 << 15 | its) as u16
}

/// The least and the greatest float that a code may stand for, if it says something. `decode_interval` (:332).
#[inline(always)]
pub fn interval(code: u16, largest: u8) -> Option<[f32; 2]> {
    let (code, largest) = (code as u32, largest as u32);
    let its = code & 0x7FFF;
    let (below, kept, lost) = if its < 7 << 12 {
        (its >> 12, (its & 0xFFF) << 11, 0x7FF)
    } else {
        (7 + (its >> 9 & 7), (its & 0x1FF) << 14, 0x3FFF)
    };
    // Without the sign: the smaller and the larger one.
    let (small, large) = if its < ZERO {
        if largest == 0 || largest == 255 || below >= largest {
            return None;
        }
        let bits = (largest - below) << 23 | kept;
        (bits, bits | lost)
    } else if its == ZERO {
        (0, 0)
    } else if its == TINY && largest >= 14 && largest <= 254 {
        (0, (largest - 14) << 23 | 0x7F_FFFF)
    } else {
        return None;
    };
    Some(if code >> 15 == 0 {
        [f32::from_bits(small), f32::from_bits(large)]
    } else {
        [f32::from_bits(1 << 31 | large), f32::from_bits(1 << 31 | small)]
    })
}

/// A sum, rounded down.
#[inline(always)]
fn add_down(a: f32, b: f32) -> f32 {
    let sum: f32;
    unsafe { ptx_asm!("add.rm.f32 %0, %1, %2;", out("=f") sum, in("f") a, in("f") b) };
    sum
}

/// A sum, rounded up.
#[inline(always)]
fn add_up(a: f32, b: f32) -> f32 {
    let sum: f32;
    unsafe { ptx_asm!("add.rp.f32 %0, %1, %2;", out("=f") sum, in("f") a, in("f") b) };
    sum
}

/// The sum of the four ranks' floats as bf16, if it is the same wherever they are in their intervals.
#[inline(always)]
pub fn sure_sum(of: [[f32; 2]; 4]) -> Option<u16> {
    let low = add_down(add_down(of[0][0], of[1][0]), add_down(of[2][0], of[3][0]));
    let high = add_up(add_up(of[0][1], of[1][1]), add_up(of[2][1], of[3][1]));
    let finite = |it: f32| it.to_bits() & 0x7F80_0000 != 0x7F80_0000;
    if !finite(low) || !finite(high) {
        return None;
    }
    let (low, high) = (convert::f32_to_bf16_rne(low), convert::f32_to_bf16_rne(high));
    if low == high { Some(low) } else { None }
}

/// The same for the ranks' codes and largest exponents. `certify_elem4` (:523).
#[inline(always)]
pub fn sum_of_codes(codes: [u16; 4], largest: [u8; 4]) -> Option<u16> {
    let one = |rank: usize| interval(codes[rank], largest[rank]);
    let (Some(a), Some(b), Some(c), Some(d)) = (one(0), one(1), one(2), one(3)) else { return None };
    sure_sum([a, b, c, d])
}

/// The sum of the four ranks' floats as bf16.
#[inline(always)]
pub fn sum(of: [f32; 4]) -> u16 {
    convert::f32_to_bf16_rne((of[0] + of[1]) + (of[2] + of[3]))
}

/// Whether the lost bits of a float are more than the 11 that are sent of each. `needs_esc32_patch` (:406).
#[inline(always)]
pub fn is_far(code: u16) -> bool {
    let its = code as u32 & 0x7FFF;
    its >= 7 << 12 && its != ZERO
}

/// The float of a code that isn't far, from its 11 lost bits. `reconstruct_from_low11` (:414).
#[inline(always)]
pub fn with_low(code: u16, largest: u8, low: u32) -> f32 {
    let (code, largest) = (code as u32, largest as u32);
    let sign = code >> 15 << 31;
    let below = code >> 12 & 7;
    f32::from_bits(if below <= 6 {
        sign | largest.wrapping_sub(below) << 23 | (code & 0xFFF) << 11 | low & 0x7FF
    } else {
        sign
    })
}

/// The lost bits of a float: 15 bits, and 16 more if its code doesn't say its exponent. The upper bit of the first says
/// if there are more. `encode_tagged_res16` (:434).
#[inline(always)]
pub fn lost(bits: u32, code: u16) -> (u16, Option<u16>) {
    if code as u32 & 0x7FFF >= TINY {
        ((0x8000 | bits >> 16 & 0x7FFF) as u16, Some(bits as u16))
    } else {
        ((bits & 0x3FFF) as u16, None)
    }
}

/// Stores the codes of a lane's four floats and their lost bits. A group of eight lanes has 32 floats, and four groups
/// give each lane their largest exponents, a byte for each.
///
/// # Safety
/// `to` and `rest` must be places in global buffers that no other thread touches, and so must the four places from
/// `more` on.
#[inline(always)]
pub unsafe fn send_codes(floats: Quad, to: *mut [u32; 2], rest: *mut [u32; 2], more: *mut u16, policy: u64) -> u32 {
    let bits = [floats.0, floats.1, floats.2, floats.3];
    let largest = largest_of_lanes(largest_of(bits), 8);
    let (mut codes, mut lost_bits) = ([0u32; 2], [0u32; 2]);
    crate::each!(I in [0 1 2 3] {
        let code = encode(bits[I], largest);
        let (its, its_more) = lost(bits[I], code);
        codes[I / 2] |= (code as u32) << I % 2 * 16;
        lost_bits[I / 2] |= (its as u32) << I % 2 * 16;
        if let Some(its_more) = its_more {
            unsafe { *more.add(I) = its_more };
        }
    });
    unsafe {
        store_codes_cg(to, codes, policy);
        store_codes_cg(rest, lost_bits, policy);
    }
    let of = |group: u32| warp::shuffle(largest, group * 8) << group * 8;
    of(0) | of(1) | of(2) | of(3)
}

/// The float whose lost bits are `rest` and `more`. `reconstruct_exact_u32_tagged` (:449).
#[inline(always)]
pub fn with_rest(code: u16, largest: u8, rest: u16, more: u16) -> f32 {
    let (code, largest, rest) = (code as u32, largest as u32, rest as u32);
    let its = code & 0x7FFF;
    let bits = if rest & 0x8000 != 0 {
        (rest & 0x7FFF) << 16 | more as u32
    } else if its < 7 << 12 {
        largest.wrapping_sub(its >> 12) << 23 | (its & 0xFFF) << 11 | rest & 0x7FF
    } else if its < ZERO {
        largest.wrapping_sub(7 + (its >> 9 & 7)) << 23 | (its & 0x1FF) << 14 | rest & 0x3FFF
    } else {
        0
    };
    f32::from_bits(code >> 15 << 31 | bits)
}
