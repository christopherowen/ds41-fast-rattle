//! What the kernels of the streams share. They are macros, or functions without a branch that LLVM always inlines.

use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{convert, ptx_asm, warp};
use ds41_common::{let_the_next_kernel_start, wait_for_the_kernel_before};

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
        // Some uses are in an `unsafe` block already.
        #[allow(unused_unsafe)]
        let it = unsafe { $of.get_unchecked_mut(at) };
        it
    }};
}
pub(crate) use place;

/// Whether this block comes last of the launch, by a counter that the last one sets back to zero. The last one sees
/// what the others wrote before, because each releases it with its count, and the last acquires it. The C++ counts with
/// a relaxed `atomicAdd` after the fence.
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

/// `dev_mhc_sinkhorn_from_loader` (include/ds41_mhc_sinkhorn.cuh:4): turns the 24 numbers of row `$row` into four
/// weights before the layer, four after it, and the 4 x 4 mixing matrix, which twenty rounds make doubly stochastic.
/// Sixteen lanes in a row do it, of which this is `$lane`; `$first` is the first of them. `$number` is number `$at`.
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

/// The e4m3 codes of four bf16 values over a ue8m0 scale, of which `by` has one over it as a pair: values past 448
/// become 448, and NaN too.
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

/// The largest absolute value in a warp. NaN counts as zero.
#[inline(always)]
pub fn largest_of_warp(value: f32) -> f32 {
    let bits = value.abs().to_bits();
    f32::from_bits(warp::redux_sync_max_u32(u32::MAX, if bits > 0x7F80_0000 { 0 } else { bits }))
}

/// Loads a float that another block has just written, past the L1 cache.
///
/// # Safety
/// The other block's store happened before.
#[inline(always)]
pub unsafe fn load_cg(from: *const f32) -> f32 {
    let it: f32;
    unsafe { ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") it, in("l") from as u64, clobber("memory")) };
    it
}

/// The largest of a value among eight neighbours of a warp, which are the lanes in `mask`.
#[inline(always)]
pub fn largest_of_eight(mask: u32, value: f32) -> f32 {
    let most = value.max(warp::shuffle_xor_f32_sync(mask, value, 1));
    let most = most.max(warp::shuffle_xor_f32_sync(mask, most, 2));
    most.max(warp::shuffle_xor_f32_sync(mask, most, 4))
}

/// The ue8m0 scale with which values up to `most` fit into e2m1, as `ue8m0_from_amax_fp4` rounds it up
/// (include/ds41_cuda_primitives.cuh:134).
#[inline(always)]
pub fn scale_for_e2m1(most: f32) -> u32 {
    let raw = most.max(6.0 * f32::from_bits(1 << 23)) * (1.0 / 6.0);
    let scale: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .b16 it; cvt.rp.ue8m0x2.f32 it, %1, %1; cvt.u32.u16 %0, it; }",
            out("=r") scale, in("f") raw, options(register_only),
        )
    };
    scale & 255
}

/// The nearest value of e2m1, as `quant_fp4_e2m1_scalar` picks it (include/ds41_decode_fused.cuh:412).
#[inline(always)]
pub fn to_e2m1(value: f32) -> f32 {
    let value = value.min(6.0).max(-6.0);
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let size = value.abs();
    let near = if size <= 0.25 {
        0.0
    } else if size < 0.75 {
        0.5
    } else if size <= 1.25 {
        1.0
    } else if size < 1.75 {
        1.5
    } else if size <= 2.5 {
        2.0
    } else if size < 3.5 {
        3.0
    } else if size <= 5.0 {
        4.0
    } else {
        6.0
    };
    sign * near
}

/// The value of a ue8m0 scale. 255, which is no number, counts as zero.
#[inline(always)]
pub fn value_of(scale: u32) -> f32 {
    f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
}

/// Starts to copy 8 bytes to shared memory, through the first-level cache.
///
/// # Safety
/// As for `cp_async_cg_16`: nobody touches the 8 bytes at `to` until the copy has arrived.
#[inline(always)]
pub unsafe fn copy_8(to: *mut u64, from: &u64) {
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 8;",
            in("r") cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const u64 as u64, clobber("memory")
        );
    }
}

/// An element of a table of f32 or bf16, of which the other one is empty.
#[inline(always)]
pub fn either(wide: &[f32], narrow: &[u16], at: usize) -> f32 {
    if wide.len() > 0 { wide[at] } else { convert::bf16_to_f32(narrow[at]) }
}

/// Makes a kernel with the macro `$make`, and with a second name another one that is launched while the kernel before
/// it still runs, as ds41-fast does with `USE_PDL`. The macro gets the attributes and whether the kernel is early.
macro_rules! kernels {
    ($make:ident: $(#[$doc:meta])* $name:ident / $early:ident $($rest:tt)*) => {
        $make!([$(#[$doc])*] false, $name $($rest)*);
        $make!([$(#[$doc])* #[programmatic_dependent_launch]] true, $early $($rest)*);
    };
    ($make:ident: $(#[$doc:meta])* $name:ident $($rest:tt)*) => {
        $make!([$(#[$doc])*] false, $name $($rest)*);
    };
}
pub(crate) use kernels;

/// Waits for the kernel before, if this one is launched `early`. What it touches until then doesn't depend on that.
#[inline(always)]
pub fn wait_if_early(early: bool) {
    if early {
        wait_for_the_kernel_before();
    }
}

/// Lets the next kernel start, once all blocks have come this far, if this one is launched `early` too.
#[inline(always)]
pub fn start_next_kernel(early: bool) {
    if early {
        let_the_next_kernel_start();
    }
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

/// Two values turned by an angle, of which the sine and the cosine are given, in bf16.
#[inline(always)]
pub fn turned_by((x, y): (f32, f32), (sine, cosine): (f32, f32)) -> u32 {
    convert::cvt_bf16x2_f32(cosine.mul_add(x, -(sine * y)), cosine.mul_add(y, sine * x))
}

/// The same, but the product with the sine is the one that isn't rounded before the second sum. The source of ds41-fast
/// leaves that open, and nvcc chooses for each kernel. The last bit of the sum depends on it.
#[inline(always)]
pub fn turned_by_sine((x, y): (f32, f32), (sine, cosine): (f32, f32)) -> u32 {
    convert::cvt_bf16x2_f32(cosine.mul_add(x, -(sine * y)), sine.mul_add(x, cosine * y))
}

/// A barrier that says if any thread of the block came with `yes`.
#[inline(always)]
pub fn sync_any(yes: bool) -> bool {
    let any: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred p, q; setp.ne.b32 p, %1, 0; bar.red.or.pred q, 0, p; selp.b32 %0, 1, 0, q; }",
            out("=r") any, in("r") yes as u32, clobber("memory")
        );
    }
    any != 0
}
