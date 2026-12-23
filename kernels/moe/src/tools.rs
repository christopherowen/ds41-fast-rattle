//! Instructions that cuda_device lacks, and loops that must not stay loops.

use cuda_device::atomic::DeviceAtomicU32;
use cuda_device::prmt::prmt;
use cuda_device::wmma::{mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{convert, ptx_asm};
use cuda_device::shared::cvta_generic_to_shared_u32;

/// The experts that a row chooses from, and how many it takes.
pub const EXPERTS: usize = 384;
pub const PICKS: usize = 6;

/// Repeats a block for each number. The number is a constant, so that arrays which it indexes stay in registers.
#[macro_export]
macro_rules! each {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            #[allow(dead_code)]
            const $i: usize = $n;
            $body
        })*
    };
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

/// Starts to copy 16 bytes to shared memory, with a policy for the L2 cache.
///
/// # Safety
/// As for `cp_async_cg_16`: nobody touches the 16 bytes at `to` until the copy has arrived.
#[inline(always)]
pub unsafe fn copy_16(to: *mut u32, from: &u128, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;",
            in("r") cvta_generic_to_shared_u32(to as *const u8),
            in("l") from as *const u128 as u64,
            in("l") policy,
            clobber("memory")
        );
    }
}

/// Loads 16 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn load_16(from: &u128, policy: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") from as *const u128 as u64,
            in("l") policy,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// The four words of 16 bytes.
#[inline(always)]
pub fn words(it: u128) -> [u32; 4] {
    [it as u32, (it >> 32) as u32, (it >> 64) as u32, (it >> 96) as u32]
}

/// Loads 16 bytes, keeping them out of the L1 cache, with a policy for the L2 cache.
#[inline(always)]
pub fn load_16_past_l1(from: &u128, policy: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") from as *const u128 as u64,
            in("l") policy,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Stores 16 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn store_16(to: &mut u128, value: u128, policy: u64) {
    let [a, b, c, d] = words(value);
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;",
            in("l") to as *mut u128 as u64,
            in("r") a, in("r") b, in("r") c, in("r") d,
            in("l") policy,
            clobber("memory")
        );
    }
}

/// Stores 16 bytes past the L1 cache, with a policy for the L2 cache.
#[inline(always)]
pub fn store_16_cg(to: &mut u128, value: u128, policy: u64) {
    let [a, b, c, d] = words(value);
    unsafe {
        ptx_asm!(
            "st.global.cg.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;",
            in("l") to as *mut u128 as u64,
            in("f") f32::from_bits(a), in("f") f32::from_bits(b), in("f") f32::from_bits(c), in("f") f32::from_bits(d),
            in("l") policy,
            clobber("memory")
        );
    }
}

/// The value of a ue8m0 scale. 255, which is no number, counts as zero.
#[inline(always)]
pub fn of_scale(scale: u32) -> f32 {
    f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
}

/// The values of two e4m3 codes.
#[inline(always)]
pub fn of_codes(codes: u16) -> (f32, f32) {
    convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(codes))
}

/// The least ue8m0 scale that brings `most` within e4m3's 448.
#[inline(always)]
pub fn scale_for(most: f32) -> u32 {
    let raw = most.max(1e-4) * (1.0 / 448.0);
    let scales: u16;
    unsafe {
        ptx_asm!("cvt.rp.ue8m0x2.f32 %0, %1, %2;", out("=h") scales, in("f") raw, in("f") raw, options(register_only));
    }
    scales as u32 & 0xFF
}

/// e4m3 of a scaled value.
#[inline(always)]
pub fn code(value: f32) -> u32 {
    let value = value.min(448.0).max(-448.0);
    convert::cvt_rn_satfinite_e4m3x2_f32(value, value) as u32 & 0xFF
}

/// Adds the products of a 16 x 8 tile, 32 of the inner elements, in e4m3 with their ue8m0 scales.
///
/// # Safety
/// All lanes of the warp have to call it together.
#[inline(always)]
pub unsafe fn mma_codes(sums: [f32; 4], a: [u32; 4], b: [u32; 2], scale_a: u32, scale_b: u32) -> [f32; 4] {
    unsafe { mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(sums, a, b, scale_a, 0, 0, scale_b, 0, 0) }
}

/// Loads a number that another block wrote, past the L1 cache.
#[inline(always)]
pub fn load_past_l1(from: &f32) -> f32 {
    let value: f32;
    unsafe {
        ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") value, in("l") from as *const f32 as u64, clobber("memory"))
    };
    value
}

/// Loads 16 bytes that another block wrote, past the L1 cache, with a policy for the L2 cache.
#[inline(always)]
pub fn load_16_cg(from: &u128, policy: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") from as *const u128 as u64,
            in("l") policy,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Loads four bytes that another block wrote, past the L1 cache.
#[inline(always)]
pub fn word_cg(from: &u32) -> u32 {
    let value: u32;
    unsafe {
        ptx_asm!("ld.global.cg.u32 %0, [%1];", out("=r") value, in("l") from as *const u32 as u64, clobber("memory"))
    };
    value
}

/// Loads two bytes that another block wrote, past the L1 cache.
#[inline(always)]
pub fn half_cg(from: &u16) -> u16 {
    let value: u16;
    unsafe {
        ptx_asm!("ld.global.cg.u16 %0, [%1];", out("=h") value, in("l") from as *const u16 as u64, clobber("memory"))
    };
    value
}

/// Stores a byte with a policy for the L2 cache.
#[inline(always)]
pub fn store_byte(to: &mut u8, value: u32, policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.u8 [%0], %1, %2;",
            in("l") to as *mut u8 as u64,
            in("h") value as u16,
            in("l") policy,
            clobber("memory")
        );
    }
}

/// Stores two floats past the L1 cache, with a policy for the L2 cache.
#[inline(always)]
pub fn store_pair_cg(to: &mut [f32; 2], a: f32, b: f32, policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.cg.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;",
            in("l") to as *mut [f32; 2] as u64,
            in("f") a, in("f") b,
            in("l") policy,
            clobber("memory")
        );
    }
}

/// Drops 128 bytes from the L2 cache without writing them to memory.
#[inline(always)]
pub fn discard(line: &mut [u128; 8]) {
    unsafe { ptx_asm!("discard.global.L2 [%0], 128;", in("l") line as *mut [u128; 8] as u64, clobber("memory")) };
}

/// Adds the products of a 16 x 8 tile, 32 of the inner elements, in e4m3 and e2m1. The scales have four blocks each, of
/// which `block` counts.
///
/// # Safety
/// All lanes of the warp have to call it together.
#[inline(always)]
pub unsafe fn mma_mixed(sums: [f32; 4], a: [u32; 4], b: [u32; 2], scales: [u32; 2], block: u16) -> [f32; 4] {
    unsafe { mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1(sums, a, b, scales[0], block, 0, scales[1], block, 0) }
}

/// Eight e2m1 codes of four bits, as the tensor cores take them: a byte each.
#[inline(always)]
pub fn spread(codes: u32) -> [u32; 2] {
    let (low, high) = ((codes & 0x0F0F_0F0F) << 2, (codes & 0xF0F0_F0F0) >> 2);
    [prmt(low, high, 0x5140), prmt(low, high, 0x7362)]
}

/// Waits for the kernel before, if that lets this one start early.
#[inline(always)]
pub fn wait_for_kernel(early: bool) {
    if early {
        unsafe { ptx_asm!("griddepcontrol.wait;", clobber("memory")) };
    }
}

/// Lets the next kernel start, once all blocks have come this far.
#[inline(always)]
pub fn start_next_kernel(early: bool) {
    if early {
        unsafe { ptx_asm!("griddepcontrol.launch_dependents;", clobber("memory")) };
    }
}

/// Adds one to a counter that other blocks read, once all that this thread knows of is visible to them. It doesn't wait
/// for that itself.
#[inline(always)]
pub fn count_later(it: &DeviceAtomicU32) {
    unsafe {
        ptx_asm!("red.async.release.gpu.global.add.u32 [%0], %1;", in("l") it as *const DeviceAtomicU32 as u64,
            in("r") 1u32, clobber("memory"));
    }
}
