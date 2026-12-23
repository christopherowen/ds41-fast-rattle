//! What several kernels of the drafter use. Most are macros, because Lean follows no call that is left in a kernel.

use core::cell::UnsafeCell;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{convert, float, ptx_asm, warp};
use ds41_common::Quad;

/// Repeats a block for each number. The number is a constant, so that arrays which it indexes stay in registers.
macro_rules! each {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            #[allow(dead_code)]
            const $i: usize = $n;
            $body
        })*
    };
}

/// A word that other blocks, the CPU or the network card write, though not while this block reads it. What makes sure
/// of that is a counter or the order of the kernels, which `tests/ptx` checks.
#[repr(transparent)]
pub struct Word<T>(UnsafeCell<T>);

// SAFETY: see above.
unsafe impl<T> Sync for Word<T> {}

impl<T: Copy> Word<T> {
    /// Reads it.
    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: nobody writes it meanwhile.
        unsafe { *self.0.get() }
    }

    /// Writes it.
    #[inline(always)]
    pub fn set(&self, value: T) {
        // SAFETY: nobody reads or writes it meanwhile.
        unsafe { *self.0.get() = value }
    }
}

impl Word<f32> {
    /// Reads it past the L1 cache, which may have what was there before.
    #[inline(always)]
    pub fn past_l1(&self) -> f32 {
        let it: f32;
        unsafe { ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") it, in("l") self.0.get(), clobber("memory")) };
        it
    }
}

impl Word<u8> {
    /// Writes it with a policy for the L2 cache.
    #[inline(always)]
    pub fn set_by(&self, value: u32, policy: u64) {
        unsafe {
            ptx_asm!(
                "st.global.L2::cache_hint.u8 [%0], %1, %2;",
                in("l") self.0.get(), in("h") value as u16, in("l") policy, clobber("memory")
            );
        }
    }
}

impl Word<Quad> {
    /// Reads it past the L1 cache, which may have what was there before.
    #[inline(always)]
    pub fn past_l1(&self) -> Quad {
        let (a, b, c, d): (u32, u32, u32, u32);
        unsafe {
            ptx_asm!(
                "ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];",
                out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") self.0.get(), clobber("memory")
            );
        }
        Quad(a, b, c, d)
    }

    /// Reads it past the L1 cache, with a policy for the L2 cache.
    #[inline(always)]
    pub fn past_l1_by(&self, policy: u64) -> Quad {
        let (a, b, c, d): (u32, u32, u32, u32);
        unsafe {
            ptx_asm!(
                "ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
                out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") self.0.get(), in("l") policy,
                clobber("memory")
            );
        }
        Quad(a, b, c, d)
    }

    /// Writes it past the L1 cache, with a policy for the L2 cache.
    #[inline(always)]
    pub fn set_by(&self, it: [f32; 4], policy: u64) {
        unsafe {
            ptx_asm!(
                "st.global.cg.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;",
                in("l") self.0.get(), in("f") it[0], in("f") it[1], in("f") it[2], in("f") it[3], in("l") policy,
                clobber("memory")
            );
        }
    }

    /// Writes one of its four numbers, while others may write the others.
    #[inline(always)]
    pub fn set_part(&self, part: usize, value: f32) {
        // SAFETY: there are four.
        unsafe { (self.0.get() as *mut f32).add(part % 4).write(value) }
    }
}

/// A product that `ptxas` may still fuse with a sum that uses it, as nvcc leaves it. LLVM would fuse the two itself.
#[inline(always)]
pub fn product(a: f32, b: f32) -> f32 {
    let it: f32;
    unsafe { ptx_asm!("mul.f32 %0, %1, %2;", out("=f") it, in("f") a, in("f") b, options(register_only)) };
    it
}

/// The same for `f64`.
#[inline(always)]
pub fn product_f64(a: f64, b: f64) -> f64 {
    let it: f64;
    unsafe { ptx_asm!("mul.f64 %0, %1, %2;", out("=d") it, in("d") a, in("d") b, options(register_only)) };
    it
}

/// The four numbers of a `Quad`.
#[inline(always)]
pub fn floats(it: Quad) -> [f32; 4] {
    [f32::from_bits(it.0), f32::from_bits(it.1), f32::from_bits(it.2), f32::from_bits(it.3)]
}

/// The eight numbers of 16 bytes of bf16.
#[inline(always)]
pub fn eight(Quad(a, b, c, d): Quad) -> [f32; 8] {
    let (a, b) = (convert::cvt_f32x2_bf16x2(a), convert::cvt_f32x2_bf16x2(b));
    let (c, d) = (convert::cvt_f32x2_bf16x2(c), convert::cvt_f32x2_bf16x2(d));
    [a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1]
}

/// A policy for lines that the L2 cache may drop first, because they are read once.
#[inline(always)]
pub fn evict_first() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// A policy for lines that the L2 cache should keep.
#[inline(always)]
pub fn evict_last() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Loads 16 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn load_16(from: &Quad, policy: u64) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Quad, in("l") policy,
            clobber("memory")
        );
    }
    Quad(a, b, c, d)
}

/// Starts to copy 16 bytes to shared memory, with a policy for the L2 cache.
///
/// # Safety
/// Nobody touches the 16 bytes at `to` until the copy has arrived.
#[inline(always)]
pub unsafe fn copy_16<T>(to: *mut u32, from: &T, policy: u64) {
    const { assert!(size_of::<T>() == 16 && align_of::<T>() == 16) };
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;",
            in("r") cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const T, in("l") policy,
            clobber("memory")
        );
    }
}

/// Loads 8 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn load_8(from: &u64, policy: u64) -> u64 {
    let it: u64;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.u64 %0, [%1], %2;",
            out("=l") it, in("l") from as *const u64, in("l") policy, clobber("memory")
        );
    }
    it
}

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
