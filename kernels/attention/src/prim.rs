//! Conversions between the model's formats, and loads and stores that carry a hint for the L2 cache.
//!
//! The conversions are those of ds41-fast's include/ds41_cuda_primitives.cuh for PTX 9.2, instruction by instruction,
//! so that both give the same bits for every input. A scale is a ue8m0 byte, two to the power of `scale - 127`.

use cuda_device::atomic::{DeviceAtomicU32, SystemAtomicU32};
use cuda_device::{convert, float, ptx_asm, shared, warp};
use ds41_common::Quad;
pub use ds41_common::inverse;

/// The pointer to an element, or to several from it on, in shared memory that is declared in other words.
/// `$ratio` words make one element, and the index of the first one is checked. The array's length must be a multiple
/// of `$ratio`, so that the check holds for the last one too.
#[macro_export]
macro_rules! cast {
    ($of:ident, $ty:ty, $ratio:expr, $at:expr) => {
        (&raw mut $of[($at) * $ratio]) as *mut $ty
    };
}

/// Reads an element of a `DisjointSlice`, which a kernel does that changes a buffer in place. The index is checked.
#[macro_export]
macro_rules! take {
    ($from:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at < $from.len());
        unsafe { *$from.get_unchecked_mut(at) }
    }};
}

/// The address of `$count` elements of a `DisjointSlice` from one on. All of them are checked.
#[macro_export]
macro_rules! place {
    ($of:ident, $at:expr, $count:expr) => {{
        let at: usize = $at;
        assert!(at + $count <= $of.len());
        unsafe { $of.get_unchecked_mut(at) as *mut _ }
    }};
}

/// Element `$at` of numbers that are f32 in `$wide` or bf16 in `$narrow`. The other slice is empty.
#[macro_export]
macro_rules! weight {
    ($wide:ident, $narrow:ident, $at:expr) => {{
        let at: usize = $at;
        if at < $wide.len() { $wide[at] } else { cuda_device::convert::bf16_to_f32($narrow[at]) }
    }};
}

/// Does the body for each number below `$count`.
#[macro_export]
macro_rules! each {
    ($i:ident in 2 $body:block) => { $crate::each!(@ $i $body 0 1) };
    ($i:ident in 3 $body:block) => { $crate::each!(@ $i $body 0 1 2) };
    ($i:ident in 4 $body:block) => { $crate::each!(@ $i $body 0 1 2 3) };
    ($i:ident in 7 $body:block) => { $crate::each!(@ $i $body 0 1 2 3 4 5 6) };
    ($i:ident in 8 $body:block) => { $crate::each!(@ $i $body 0 1 2 3 4 5 6 7) };
    ($i:ident in 16 $body:block) => { $crate::each!(@ $i $body 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (@ $i:ident $body:block $($k:literal)*) => { $({ let $i: usize = $k; $body })* };
}

/// The value of a scale.
#[inline(always)]
pub fn of_scale(scale: u32) -> f32 {
    f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
}

/// One over a scale, twice, as bf16.
#[inline(always)]
pub fn inverse_pair(scale: u32) -> u32 {
    let exponent = if scale >= 254 { 1 } else { 254 - scale };
    exponent << 7 | exponent << 23
}

/// The least scale that isn't below `raw`.
#[inline(always)]
fn round_up(raw: f32) -> u32 {
    let scale: u16;
    unsafe { ptx_asm!("cvt.rp.ue8m0x2.f32 %0, %1, %1;", out("=h") scale, in("f") raw, options(register_only)) };
    scale as u32 & 0xFF
}

/// The scale that brings values up to `most` within e4m3's 448.
#[inline(always)]
pub fn scale_for_fp8(most: f32) -> u32 {
    round_up(most.max(1e-4) * (1.0 / 448.0))
}

/// The scale that brings values up to `most` within e2m1's 6.
#[inline(always)]
pub fn scale_for_fp4(most: f32) -> u32 {
    round_up(most.max(6.0 * f32::from_bits(1 << 23)) * (1.0 / 6.0))
}

/// Four bf16 values times the pair `by`, as e4m3 codes.
#[inline(always)]
pub fn fp8x4(low: u32, high: u32, by: u32) -> u32 {
    let codes: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .b32 y0, y1;
             .reg .b16 p0, p1;
             mul.rn.bf16x2 y0, %1, %3;
             mul.rn.bf16x2 y1, %2, %3;
             min.bf16x2 y0, y0, %4;
             min.bf16x2 y1, y1, %4;
             cvt.rn.satfinite.e4m3x2.bf16x2 p0, y0;
             cvt.rn.satfinite.e4m3x2.bf16x2 p1, y1;
             mov.b32 %0, {p0, p1};
             }",
            out("=r") codes, in("r") low, in("r") high, in("r") by, in("r") 0x43E0_43E0u32, options(register_only),
        )
    };
    codes
}

/// Two bf16 values times the pair `by`, as e4m3 codes.
#[inline(always)]
pub fn fp8x2(values: u32, by: u32) -> u32 {
    let codes: u16;
    unsafe {
        ptx_asm!(
            "{
             .reg .b32 y;
             mul.rn.bf16x2 y, %1, %2;
             min.bf16x2 y, y, %3;
             cvt.rn.satfinite.e4m3x2.bf16x2 %0, y;
             }",
            out("=h") codes, in("r") values, in("r") by, in("r") 0x43E0_43E0u32, options(register_only),
        )
    };
    codes as u32
}

/// Two e4m3 codes times a scale, as bf16.
#[inline(always)]
pub fn of_fp8x2(codes: u32, scale: u32) -> u32 {
    let by = if scale == 255 { 127 } else { scale };
    let mut values: u32;
    unsafe {
        ptx_asm!(
            "cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;",
            out("=r") values, in("h") codes as u16, in("h") (by | by << 8) as u16, options(register_only),
        )
    };
    if scale == 255 {
        unsafe { ptx_asm!("mul.rn.bf16x2 %0, %0, %1;", inout("+r") values, in("r") 0u32, options(register_only)) };
    }
    values
}

/// The e4m3 code of an f32 value.
#[inline(always)]
pub fn fp8(value: f32) -> u32 {
    convert::cvt_rn_satfinite_e4m3x2_f32(value, 0.0) as u32 & 0xFF
}

/// The value of an e4m3 code.
#[inline(always)]
pub fn of_fp8(code: u32) -> f32 {
    convert::cvt_f32_f16x2_lo(convert::cvt_rn_f16x2_e4m3x2(code as u16))
}

/// Two values as e2m1 codes, the first in the low four bits. A NaN gives 6, and -0 gives 0.
#[inline(always)]
pub fn fp4x2(low: f32, high: f32) -> u32 {
    let codes: u16;
    unsafe {
        ptx_asm!(
            "{
             .reg .b8 q;
             cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;
             mov.b16 %0, {q, 0};
             }",
            out("=h") codes, in("f") (low + 0.0).min(6.0), in("f") (high + 0.0).min(6.0), options(register_only),
        )
    };
    codes as u32 & 0xFF
}

/// The e2m1 code of a value. A NaN gives 6, and -0 gives 0.
#[inline(always)]
pub fn fp4(value: f32) -> u32 {
    let code: u16;
    unsafe {
        ptx_asm!(
            "{
             .reg .b8 q;
             cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;
             mov.b16 %0, {q, 0};
             }",
            out("=h") code, in("f") 0.0f32, in("f") (value + 0.0).min(6.0), options(register_only),
        )
    };
    code as u32 & 0xF
}

/// The value of an e2m1 code.
#[inline(always)]
pub fn of_fp4(code: u32) -> f32 {
    let values: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .b8 b0, b1;
             mov.b16 {b0, b1}, %1;
             cvt.rn.bf16x2.e2m1x2 %0, b0;
             }",
            out("=r") values, in("h") (code & 0xF) as u16, options(register_only),
        )
    };
    convert::cvt_f32_bf16x2_lo(values)
}

/// The largest magnitude in the warp. A NaN counts as zero. All lanes must come here.
#[inline(always)]
pub fn largest(value: f32) -> f32 {
    let bits = value.to_bits() & 0x7FFF_FFFF;
    f32::from_bits(warp::redux_sync_max_u32(u32::MAX, if bits > 0x7F80_0000 { 0 } else { bits }))
}

/// The sine and the cosine, as `sincosf_exact_nostack` has them: the bits of CUDA's `sincosf` without its stack.
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let size = bits & 0x7FFF_FFFF;
    let (r, q);
    if size < 0x47CE_4780 {
        let turns: i32;
        unsafe {
            ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") turns, in("f") x * f32::from_bits(0x3F22_F983),
                options(register_only))
        };
        q = turns;
        let turns = turns as f32;
        let rest = turns.mul_add(f32::from_bits(0xBFC9_0FDA), x);
        let rest = turns.mul_add(f32::from_bits(0xB3A2_2168), rest);
        r = turns.mul_add(f32::from_bits(0xA7C2_34C5), rest);
    } else if size >= 0x7F80_0000 {
        r = x * 0.0;
        q = 0;
    } else {
        // Two over pi has as many digits here as the largest number needs. The exponent picks three words of them.
        let exponent = bits >> 23 & 0xFF;
        let first = ((exponent & 224) - 128) >> 5;
        let shift = exponent & 31;
        let m = (bits << 8 | 0x8000_0000) as u64;
        let t = 1011060801u64 * m;
        let t = 3680671129u64 * m + (t >> 32);
        let w1 = t as u32;
        let t = 4113882560u64 * m + (t >> 32);
        let w2 = t as u32;
        let t = 4230436817u64 * m + (t >> 32);
        let w3 = t as u32;
        let t = 1313084713u64 * m + (t >> 32);
        let w4 = t as u32;
        let t = 2734261102u64 * m + (t >> 32);
        let (w5, w6) = (t as u32, (t >> 32) as u32);
        let (mut high, mut middle, low) = if first == 0 {
            (w6, w5, w4)
        } else if first == 1 {
            (w5, w4, w3)
        } else if first == 2 {
            (w4, w3, w2)
        } else {
            (w3, w2, w1)
        };
        if shift != 0 {
            high = high << shift | middle >> (32 - shift);
            middle = middle << shift | low >> (32 - shift);
        }
        let part = high << 2 | middle >> 30;
        let rest = middle << 2;
        let quarters = ((part >> 31) + (high >> 30)) as i32;
        q = if (bits as i32) < 0 { -quarters } else { quarters };
        let mask = ((part as i32) >> 31) as u32;
        let size = ((part ^ mask) as u64) << 32 | (rest ^ mask) as u64;
        let angle = (size as i64 as f64 * f64::from_bits(0x3BF9_21FB_5444_2D19)) as f32;
        r = if ((part ^ bits) as i32) < 0 { -angle } else { angle };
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
    (if q & 2 != 0 { -sine } else { sine }, if (q + 1) & 2 != 0 { -cosine } else { cosine })
}

/// A hint for `load4`, `store4` and `copy4`: L2 may drop the line first.
#[inline(always)]
pub fn evict_first() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// A hint for `load4`, `store4` and `copy4`: L2 should keep the line.
#[inline(always)]
pub fn evict_last() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Loads 16 bytes with a hint.
#[inline(always)]
pub fn load4(from: &Quad, policy: u64) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Quad as u64, in("l") policy,
        )
    };
    Quad(a, b, c, d)
}

/// Loads 8 bytes with a hint.
#[inline(always)]
pub fn load2(from: &[u32; 2], policy: u64) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;",
            out("=r") a, out("=r") b, in("l") from as *const [u32; 2] as u64, in("l") policy,
        )
    };
    [a, b]
}

/// Stores 16 bytes with a hint.
///
/// # Safety
/// `to` must be a place in a global buffer that no other thread touches.
#[inline(always)]
pub unsafe fn store4(to: *mut Quad, value: Quad, policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;",
            in("l") to as u64, in("r") value.0, in("r") value.1, in("r") value.2, in("r") value.3, in("l") policy,
            clobber("memory"),
        )
    };
}

/// Sixteen rows of 64 e2m1 codes by eight columns of them, added to `sum`. `a` and `b` are the lane's fragments, and
/// the lower half of `scale_a` and of `scale_b` has its scales for each 32 of the 64. The device library has this too,
/// but only for sm_120a. All lanes must come here.
#[inline(always)]
pub fn multiply_fp4(sum: [f32; 4], a: [u32; 4], b: [u32; 2], scale_a: u32, scale_b: u32) -> [f32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = sum;
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
             {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%12}, %11, {%12,%12};",
            inout("+f") c0, inout("+f") c1, inout("+f") c2, inout("+f") c3,
            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3], in("r") b[0], in("r") b[1],
            in("r") scale_a, in("r") scale_b, in("h") 0u16, options(register_only),
        )
    };
    [c0, c1, c2, c3]
}

/// Starts to copy 16 bytes to shared memory, with a hint. They are there after a wait for the group of copies.
///
/// # Safety
/// Nothing may touch the place in shared memory before that wait.
#[inline(always)]
pub unsafe fn copy4(to: *mut Quad, from: &Quad, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;",
            in("r") shared::cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const Quad as u64,
            in("l") policy, clobber("memory"),
        )
    };
}

/// Eight values as e2m1 codes, the first in the low four bits. A NaN gives 6, and -0 gives 0.
#[inline(always)]
pub fn fp4x8(v: [f32; 8]) -> u32 {
    let codes: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .b8 q0, q1, q2, q3;
             cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;
             cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;
             cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;
             cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;
             mov.b32 %0, {q0, q1, q2, q3};
             }",
            out("=r") codes,
            in("f") (v[0] + 0.0).min(6.0), in("f") (v[1] + 0.0).min(6.0),
            in("f") (v[2] + 0.0).min(6.0), in("f") (v[3] + 0.0).min(6.0),
            in("f") (v[4] + 0.0).min(6.0), in("f") (v[5] + 0.0).min(6.0),
            in("f") (v[6] + 0.0).min(6.0), in("f") (v[7] + 0.0).min(6.0),
            options(register_only),
        )
    };
    codes
}

/// Eight e2m1 codes times a scale, as bf16.
#[inline(always)]
pub fn of_fp4x8(codes: u32, scale: u32) -> Quad {
    let by = if scale == 255 { 0 } else if scale == 0 { 0x40 } else { scale << 7 };
    fp4x8_times(codes, by | by << 16)
}

/// A lane's 16 codes of a compressed key times their scale, which is an e4m3 code, as bf16.
#[inline(always)]
pub fn of_fp4_entry(codes: [u32; 2], scale: u32) -> (Quad, Quad) {
    let by: u32;
    unsafe { ptx_asm!("cvt.rn.bf16x2.e4m3x2 %0, %1;", out("=r") by, in("h") scale as u16, options(register_only)) };
    let by = by & 0xFFFF | by << 16;
    (fp4x8_times(codes[0], by), fp4x8_times(codes[1], by))
}

/// Eight e2m1 codes times a pair of bf16 values, as bf16.
#[inline(always)]
fn fp4x8_times(codes: u32, by: u32) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "{
             .reg .b8 b0, b1, b2, b3;
             .reg .b32 v0, v1, v2, v3;
             mov.b32 {b0, b1, b2, b3}, %4;
             cvt.rn.bf16x2.e2m1x2 v0, b0;
             cvt.rn.bf16x2.e2m1x2 v1, b1;
             cvt.rn.bf16x2.e2m1x2 v2, b2;
             cvt.rn.bf16x2.e2m1x2 v3, b3;
             mul.rn.bf16x2 v0, v0, %5;
             mul.rn.bf16x2 v1, v1, %5;
             mul.rn.bf16x2 v2, v2, %5;
             mul.rn.bf16x2 v3, v3, %5;
             mov.b32 %0, v0;
             mov.b32 %1, v1;
             mov.b32 %2, v2;
             mov.b32 %3, v3;
             }",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") codes, in("r") by,
            options(register_only),
        )
    };
    Quad(a, b, c, d)
}

/// The larger magnitude of each of two bf16 pairs. A NaN loses.
#[inline(always)]
pub fn largest_x2(a: u32, b: u32) -> u32 {
    let most: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .b32 y;
             abs.bf16x2 y, %2;
             max.bf16x2 %0, %1, y;
             }",
            out("=r") most, in("r") a, in("r") b, options(register_only),
        )
    };
    most
}

/// A barrier for the whole block. Gives whether `yes` holds in any of its threads.
#[inline(always)]
pub fn sync_any(yes: bool) -> bool {
    let any: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .pred p, q;
             setp.ne.b32 p, %1, 0;
             bar.red.or.pred q, 0, p;
             selp.b32 %0, 1, 0, q;
             }",
            out("=r") any, in("r") yes as u32, clobber("memory"),
        )
    };
    any != 0
}

/// Lowers a word to `value` if it is larger, in an order that the CPU sees too. The atomic of the device library loses
/// its scope in the compiler.
#[inline(always)]
pub fn min_for_all(word: &SystemAtomicU32, value: u32) {
    let _was: u32;
    unsafe {
        ptx_asm!(
            "atom.global.sys.min.u32 %0, [%1], %2;",
            out("=r") _was, in("l") word as *const SystemAtomicU32 as u64, in("r") value, clobber("memory"),
        )
    };
}

/// `exp`, as CUDA's `expf` computes it.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let (share, turns): (f32, f32);
    unsafe {
        ptx_asm!(
            "{
             .reg .f32 y;
             cvt.sat.f32.f32 y, %2;
             fma.rm.f32 y, y, 0f437C0000, 0f4B400001;
             mov.b32 %0, y;
             add.f32 %1, y, 0fCB40007F;
             }",
            out("=f") share, out("=f") turns, in("f") x.mul_add(f32::from_bits(0x3BBB_989D), 0.5),
            options(register_only),
        )
    };
    let rest = x.mul_add(f32::from_bits(0x32A5_7060), x.mul_add(f32::from_bits(0x3FB8_AA3B), -turns));
    float::ex2_approx_ftz_f32(rest) * f32::from_bits(share.to_bits() << 23)
}

/// `log1p`, as CUDA's `log1pf` computes it.
#[inline(always)]
pub fn log_one_more(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = float::add_rz_f32(x, 1.0).to_bits().wrapping_sub(0x3F40_0000) & 0xFF80_0000;
    let rest = f32::from_bits(0x4080_0000u32.wrapping_sub(exponent)).mul_add(0.25, -1.0)
        + f32::from_bits(bits.wrapping_sub(exponent));
    let turns = exponent as i32 as f32 * f32::from_bits(0x3400_0000);
    let y = rest.mul_add(f32::from_bits(0xBD39_BF78), f32::from_bits(0x3DD8_0012));
    let y = y.mul_add(rest, f32::from_bits(0xBE07_78E0));
    let y = y.mul_add(rest, f32::from_bits(0x3E14_6475));
    let y = y.mul_add(rest, f32::from_bits(0xBE2A_68DD));
    let y = y.mul_add(rest, f32::from_bits(0x3E4C_AF9E));
    let y = y.mul_add(rest, f32::from_bits(0xBE80_0042));
    let y = y.mul_add(rest, f32::from_bits(0x3EAA_AAE6));
    let y = y.mul_add(rest, f32::from_bits(0xBF00_0000));
    let y = (rest * y).mul_add(rest, rest);
    let y = turns.mul_add(f32::from_bits(0x3F31_7218), y);
    if bits < 0x7F80_0000 {
        return y;
    }
    let y = if bits as i32 > 0xBF80_0000u32 as i32 { x.mul_add(f32::INFINITY, f32::INFINITY) } else { y };
    if x == 0.0 { -0.0 } else { y }
}

/// A product that ptxas doesn't fuse with a sum.
#[inline(always)]
pub fn times(a: f32, b: f32) -> f32 {
    let it: f32;
    unsafe { ptx_asm!("mul.rn.f32 %0, %1, %2;", out("=f") it, in("f") a, in("f") b, options(register_only)) };
    it
}

/// Two numbers as bf16 in one word, the first in its lower half.
#[inline(always)]
pub fn pair(first: f32, second: f32) -> u32 {
    convert::cvt_bf16x2_f32(first, second)
}

/// The two numbers of such a word.
#[inline(always)]
pub fn two(pair: u32) -> (f32, f32) {
    convert::cvt_f32x2_bf16x2(pair)
}

/// The e4m3 codes of the four bf16 numbers of a lane, and the scale of the 32 that eight lanes have together. The first
/// of them is a multiple of eight, and all lanes of the warp must come here.
#[inline(always)]
pub fn fp8_of_block(low: u32, high: u32) -> (u32, u32) {
    let ((a, b), (c, d)) = (two(low), two(high));
    let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
    most = most.max(warp::shuffle_xor_f32(most, 1));
    most = most.max(warp::shuffle_xor_f32(most, 2));
    most = most.max(warp::shuffle_xor_f32(most, 4));
    let scale = scale_for_fp8(most);
    let by = inverse(scale);
    let code = |value: f32| fp8((value * by).min(448.0).max(-448.0));
    (code(a) | code(b) << 8 | code(c) << 16 | code(d) << 24, scale)
}

/// Stores 8 bytes past L1 with a hint.
///
/// # Safety
/// `to` must be a place in a global buffer that no other thread touches.
#[inline(always)]
pub unsafe fn store2_past_l1(to: *mut [u32; 2], value: [u32; 2], policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;",
            in("l") to as u64, in("r") value[0], in("r") value[1], in("l") policy, clobber("memory"),
        )
    };
}

/// Loads 8 bytes past L1, which may still hold them as they were before another block wrote them.
///
/// # Safety
/// `from` must be a place in a global buffer that nothing writes to at the same time.
#[inline(always)]
pub unsafe fn load2_past_l1(from: *const [u32; 2]) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.v2.u32 {%0,%1}, [%2];",
            out("=r") a, out("=r") b, in("l") from as u64, clobber("memory"),
        )
    };
    [a, b]
}

/// Counts one more arrival, and gives how many there were before. What a block wrote before it came is there for those
/// that come later. The atomic of the device library takes two fences for this.
#[inline(always)]
pub fn arrive(count: &DeviceAtomicU32) -> u32 {
    let before: u32;
    unsafe {
        ptx_asm!(
            "atom.global.add.acq_rel.gpu.u32 %0, [%1], 1;",
            out("=r") before, in("l") count as *const DeviceAtomicU32 as u64, clobber("memory"),
        )
    };
    before
}
