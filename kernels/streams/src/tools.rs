//! What the kernels of the streams share. They are macros, or functions without a branch that LLVM always inlines.

use cuda_device::ptx_asm;

/// The four floats of a word.
macro_rules! floats {
    ($bits:expr) => {{
        let bits = $bits;
        let (low, high) = (bits as u64, (bits >> 64) as u64);
        (
            f32::from_bits(low as u32),
            f32::from_bits((low >> 32) as u32),
            f32::from_bits(high as u32),
            f32::from_bits((high >> 32) as u32),
        )
    }};
}
pub(crate) use floats;

/// A bf16 element in f32.
macro_rules! wide {
    ($bits:expr) => {
        cuda_device::convert::bf16_to_f32($bits)
    };
}
pub(crate) use wide;

/// An f32 value in bf16.
macro_rules! narrow {
    ($value:expr) => {
        cuda_device::convert::f32_to_bf16_rne($value)
    };
}
pub(crate) use narrow;

/// The two bf16 values at `$shift` in a word.
macro_rules! two {
    ($word:expr, $shift:expr) => {
        cuda_device::convert::cvt_f32x2_bf16x2(($word >> $shift) as u32)
    };
}
pub(crate) use two;

/// Four numbers by four weights, added up in the order and with the fused steps that nvcc gives the C++.
macro_rules! mixed {
    ($by:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {
        $by.3.mul_add($d, $by.2.mul_add($c, $by.0.mul_add($a, $by.1 * $b)))
    };
}
pub(crate) use mixed;

/// Adds up a warp in the order of the C++'s `__shfl_down_sync` loop. The first lane has the total.
macro_rules! add_down {
    ($shuffle:ident, $sum:ident) => {
        $sum += cuda_device::warp::$shuffle($sum, 16);
        $sum += cuda_device::warp::$shuffle($sum, 8);
        $sum += cuda_device::warp::$shuffle($sum, 4);
        $sum += cuda_device::warp::$shuffle($sum, 2);
        $sum += cuda_device::warp::$shuffle($sum, 1);
    };
}
pub(crate) use add_down;

/// The largest of a value among the lanes that differ from this one in the bits `$bits`.
macro_rules! largest {
    ($value:expr, $($bit:literal)*) => {{
        let mut most: f32 = $value;
        $(most = most.max(cuda_device::warp::shuffle_xor_f32(most, $bit));)*
        most
    }};
}
pub(crate) use largest;

/// Loads a word with an L2 policy, after the check that a slice has.
macro_rules! load {
    ($from:expr, $at:expr, $policy:expr) => {{
        let at: usize = $at;
        assert!(at < $from.len());
        let (a, b, c, d): (u32, u32, u32, u32);
        unsafe {
            cuda_device::ptx_asm!(
                "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
                out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") $from.as_ptr().add(at), in("l") $policy,
            )
        };
        a as u128 | (b as u128) << 32 | (c as u128) << 64 | (d as u128) << 96
    }};
}
pub(crate) use load;

/// Stores a word with an L2 policy, after the check that `put!` has.
macro_rules! store {
    ($to:ident, $at:expr, $word:expr, $policy:expr) => {{
        let at: usize = $at;
        assert!(at < $to.len());
        let word: u128 = $word;
        unsafe {
            cuda_device::ptx_asm!(
                "st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;",
                in("l") $to.get_unchecked_mut(at) as *mut u128, in("r") word as u32, in("r") (word >> 32) as u32,
                in("r") (word >> 64) as u32, in("r") (word >> 96) as u32, in("l") $policy, clobber("memory"),
            )
        };
    }};
}
pub(crate) use store;

/// The L2 policy for lines that nothing reads again.
#[inline(always)]
pub fn evict_first() -> u64 {
    let policy: u64;
    unsafe {
        ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy, options(register_only))
    };
    policy
}

/// The L2 policy for lines that the next kernels read.
#[inline(always)]
pub fn evict_last() -> u64 {
    let policy: u64;
    unsafe {
        ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy, options(register_only))
    };
    policy
}

/// The ue8m0 scale with which values up to `most` fit into e4m3, as `dev_ue8m0_from_amax_fp8` rounds it up.
#[inline(always)]
pub fn scale_for(most: f32) -> u32 {
    let raw = most.max(1e-4) * (1.0 / 448.0);
    let scale: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .b16 it; cvt.rp.ue8m0x2.f32 it, %1, %1; cvt.u32.u16 %0, it; }",
            out("=r") scale, in("f") raw, options(register_only),
        )
    };
    scale & 255
}
