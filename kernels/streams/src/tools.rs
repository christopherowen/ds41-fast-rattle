//! What the kernels of the streams share. They are macros, or functions without a branch that LLVM always inlines.

use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{convert, ptx_asm};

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

/// An element of a `DisjointSlice`, after the check that a slice has.
macro_rules! place {
    ($of:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at < $of.len());
        unsafe { $of.get_unchecked_mut(at) }
    }};
}
pub(crate) use place;

/// Whether this block comes last of the launch, by a counter that the last one sets back to zero. The last one sees what
/// the others wrote before, because each releases it with its count, and the last acquires it. The C++ counts with a
/// relaxed `atomicAdd` after the fence.
macro_rules! comes_last {
    ($arrived:ident, $thread:expr) => {{
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        cuda_device::fence::threadfence();
        thread::sync_threads();
        if $thread == 0 {
            let blocks = thread::gridDim_x() * thread::gridDim_y() * thread::gridDim_z();
            let last = $arrived[0].fetch_add(1, cuda_device::atomic::AtomicOrdering::AcqRel) + 1 == blocks;
            if last {
                $arrived[0].store(0, cuda_device::atomic::AtomicOrdering::Relaxed);
            }
            unsafe { LAST[0] = last as u32 };
        }
        thread::sync_threads();
        unsafe { LAST[0] != 0 }
    }};
}
pub(crate) use comes_last;

/// Adds up the values of four lanes of the half warp from lane `$half` on.
macro_rules! four_lanes {
    ($mask:ident, $value:ident, $first:expr, $step:literal) => {
        warp::shuffle_f32_sync($mask, $value, $first)
            + warp::shuffle_f32_sync($mask, $value, $first + $step)
            + warp::shuffle_f32_sync($mask, $value, $first + 2 * $step)
            + warp::shuffle_f32_sync($mask, $value, $first + 3 * $step)
    };
}
pub(crate) use four_lanes;

/// `dev_mhc_sinkhorn_from_loader` (include/ds41_mhc_sinkhorn.cuh:4): turns the 24 numbers of row `$row` into four weights
/// before the layer, four after it, and the 4 x 4 mixing matrix, which twenty rounds make doubly stochastic. Sixteen
/// lanes in a row do it, of which this is `$lane`; `$first` is the first of them. `$number` is number `$at`.
macro_rules! balance {
    ($row:expr, $lane:expr, $first:expr, $by:expr, $factors:ident, $offsets:ident, $before:ident, $after:ident,
        $matrix:ident, |$at:ident| $number:expr) => {{
        let row: usize = $row;
        let lane: u32 = $lane;
        let first: u32 = $first;
        let place = lane as usize;
        let mask = 0xFFFFu32 << first;
        let by: f32 = $by;
        if place < 4 {
            let $at = place;
            let one = ($number * by).mul_add($factors[0], $offsets[place]);
            let $at = 4 + place;
            let two = ($number * by).mul_add($factors[1], $offsets[4 + place]);
            put!($before, row * 4 + place, 1.0 / (1.0 + (-one).exp()) + 1e-6);
            put!($after, row * 4 + place, 2.0 / (1.0 + (-two).exp()));
        }
        let $at = 8 + place;
        let mut value: f32 = ($number * by).mul_add($factors[2], $offsets[8 + place]);
        let (across, down) = (first + (lane & 12), first + (lane & 3));
        let (a, b) = (warp::shuffle_f32_sync(mask, value, across), warp::shuffle_f32_sync(mask, value, across + 1));
        let (c, d) = (warp::shuffle_f32_sync(mask, value, across + 2), warp::shuffle_f32_sync(mask, value, across + 3));
        value = (value - a.max(b).max(c.max(d))).exp();
        value = value / four_lanes!(mask, value, across, 1) + 1e-6;
        value /= four_lanes!(mask, value, down, 4) + 1e-6;
        let mut round = 1u32;
        while round < 20 {
            value /= four_lanes!(mask, value, across, 1) + 1e-6;
            value /= four_lanes!(mask, value, down, 4) + 1e-6;
            round += 1;
        }
        put!($matrix, row * 16 + place, value);
    }};
}
pub(crate) use balance;

/// The four words of 16 bytes.
#[inline(always)]
pub fn words(it: u128) -> [u32; 4] {
    [it as u32, (it >> 32) as u32, (it >> 64) as u32, (it >> 96) as u32]
}

/// 16 bytes of four words.
#[inline(always)]
pub fn whole(it: [u32; 4]) -> u128 {
    it[0] as u128 | (it[1] as u128) << 32 | (it[2] as u128) << 64 | (it[3] as u128) << 96
}

/// Starts to copy 16 bytes to shared memory, with a policy for the L2 cache.
///
/// # Safety
/// As for `cp_async_cg_16`: nobody touches the 16 bytes at `to` until the copy has arrived.
#[inline(always)]
pub unsafe fn copy_16(to: *mut u128, from: &u128, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;",
            in("r") cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const u128 as u64, in("l") policy,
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
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const u128 as u64, in("l") policy,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Loads four floats past the L1 cache, with a policy for the L2 cache.
#[inline(always)]
pub fn load_floats_cg(from: &u128, policy: u64) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;",
            out("=f") a, out("=f") b, out("=f") c, out("=f") d, in("l") from as *const u128 as u64, in("l") policy,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Loads the sum of four floats that other blocks wrote, past the L1 cache.
///
/// # Safety
/// The four are in memory from `from` on, at a multiple of 16 bytes.
#[inline(always)]
pub unsafe fn load_four_parts(from: *const f32) -> f32 {
    let (a, b, c, d): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];",
            out("=f") a, out("=f") b, out("=f") c, out("=f") d, in("l") from as u64, clobber("memory")
        );
    }
    (a + b) + (c + d)
}

/// Stores 16 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn store_16(to: &mut u128, value: [u32; 4], policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;",
            in("l") to as *mut u128 as u64, in("r") value[0], in("r") value[1], in("r") value[2], in("r") value[3],
            in("l") policy, clobber("memory")
        );
    }
}

/// Stores 8 bytes with a policy for the L2 cache.
#[inline(always)]
pub fn store_8(to: &mut u64, value: [u32; 2], policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;",
            in("l") to as *mut u64 as u64, in("r") value[0], in("r") value[1], in("l") policy, clobber("memory")
        );
    }
}

/// Stores a byte with a policy for the L2 cache.
#[inline(always)]
pub fn store_1(to: &mut u8, value: u8, policy: u64) {
    unsafe {
        ptx_asm!(
            "st.global.L2::cache_hint.u8 [%0], %1, %2;",
            in("l") to as *mut u8 as u64, in("h") value as u16, in("l") policy, clobber("memory")
        );
    }
}

/// The e4m3 codes of four bf16 values over a ue8m0 scale, of which `by` has one over it as a pair: values past 448 become
/// 448, and NaN too.
#[inline(always)]
pub fn four_codes(low: u32, high: u32, by: u32) -> u32 {
    let codes: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .b32 low, high; .reg .b16 one, two; mul.rn.bf16x2 low, %1, %3; mul.rn.bf16x2 high, %2, %3; \
             min.bf16x2 low, low, %4; min.bf16x2 high, high, %4; cvt.rn.satfinite.e4m3x2.bf16x2 one, low; \
             cvt.rn.satfinite.e4m3x2.bf16x2 two, high; mov.b32 %0, {one, two}; }",
            out("=r") codes, in("r") low, in("r") high, in("r") by, in("r") 0x43E0_43E0u32, options(register_only)
        );
    }
    codes
}

/// One over a ue8m0 scale, as a pair of bf16 for `four_codes`.
#[inline(always)]
pub fn inverse_pair(scale: u32) -> u32 {
    let exponent = if scale >= 254 { 1 } else { 254 - scale };
    exponent << 7 | exponent << 23
}

/// Two floats as the sum of three pairs of bf16: `dev_mhc_split_pair3_f32` (include/ds41_prefill_mhc_opt.cuh:33).
#[inline(always)]
pub fn in_three(x: f32, y: f32) -> [u32; 3] {
    let high = convert::cvt_bf16x2_f32(x, y);
    let (a, b) = convert::cvt_f32x2_bf16x2(high);
    let (x, y) = (x - a, y - b);
    let middle = convert::cvt_bf16x2_f32(x, y);
    let (a, b) = convert::cvt_f32x2_bf16x2(middle);
    [high, middle, convert::cvt_bf16x2_f32(x - a, y - b)]
}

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
