//! Instructions that cuda_device lacks, and loops that must not stay loops.

use cuda_device::ptx_asm;
use cuda_device::shared::cvta_generic_to_shared_u32;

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
