//! Loads that tell the L2 how long to keep what they read, as those of `ds41::prim` do.

use cuda_device::ptx_asm;

/// How long the L2 keeps a line: `FIRST` goes before others, and `LAST` after them.
#[inline(always)]
pub fn evict_first() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };
    policy
}

#[inline(always)]
pub fn evict_last() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Sixteen bytes. A reference is aligned and inside of its slice, so the load is too.
#[inline(always)]
pub fn load4(from: &u128, policy: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") from as *const u128 as u64, in("l") policy,
        )
    };
    [a, b, c, d]
}

#[inline(always)]
pub fn load2(from: &u64, policy: u64) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;",
            out("=r") a, out("=r") b, in("l") from as *const u64 as u64, in("l") policy,
        )
    };
    [a, b]
}

#[inline(always)]
pub fn load_f32(from: &f32, policy: u64) -> f32 {
    let value: f32;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.f32 %0, [%1], %2;",
            out("=f") value, in("l") from as *const f32 as u64, in("l") policy,
        )
    };
    value
}

#[inline(always)]
pub fn load_u16(from: &u16, policy: u64) -> u32 {
    let value: u32;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.u16 %0, [%1], %2;",
            out("=r") value, in("l") from as *const u16 as u64, in("l") policy,
        )
    };
    value
}

#[inline(always)]
pub fn load_u8(from: &u8, policy: u64) -> u32 {
    let value: u32;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.u8 %0, [%1], %2;",
            out("=r") value, in("l") from as *const u8 as u64, in("l") policy,
        )
    };
    value
}
