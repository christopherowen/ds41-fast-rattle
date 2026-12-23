//! Instructions that cuda_device lacks, and loops that must not stay loops.

use crate::experts::{by_ones, by_twos, four, wide};
use cuda_device::atomic::DeviceAtomicU32;
use cuda_device::prmt::prmt;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{DisjointSlice, SpaceLayout, convert, ptx_asm, thread, warp};
use ds41_common::{inverse, let_the_next_kernel_start, put, wait_for_the_kernel_before};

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
    f32::from_bits(if scale == 255 {
        0
    } else if scale == 0 {
        0x0040_0000
    } else {
        scale << 23
    })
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

/// Makes a kernel and its twin, which may start before the kernel before it has ended. One kernel can't do both, since
/// the attribute belongs to it. The original has a template for that.
#[macro_export]
macro_rules! twins {
    ($make:ident!($(#[$doc:meta])* $name:ident | $early:ident $($rest:tt)*)) => {
        $make!($(#[$doc])* $name, early false $($rest)*);
        $make!($(#[$doc])* #[programmatic_dependent_launch] $early, early true $($rest)*);
    };
}

/// The row of tiles and the group of a block. The groups are below each other in the grid, with `tiles` rows of tiles
/// each. The original's grid has a third dimension for them, but the host can't launch such a one here.
#[inline(always)]
pub fn tile_and_group(tiles: usize) -> (usize, usize) {
    let y = thread::blockIdx_y() as usize;
    (y % tiles, y / tiles)
}

/// Waits for the kernel before, if that lets this one start early.
#[inline(always)]
pub fn wait_for_kernel(early: bool) {
    if early {
        wait_for_the_kernel_before();
    }
}

/// Lets the next kernel start, once all blocks have come this far.
#[inline(always)]
pub fn start_next_kernel(early: bool) {
    if early {
        let_the_next_kernel_start();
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

/// The sine and cosine of an angle: `sincosf_exact_nostack` (ds41_cuda_primitives.cuh:645).
#[inline(always)]
pub fn sine_and_cosine(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let size = bits & 0x7FFF_FFFF;
    let (r, quarters) = if size < 0x47CE_4780 {
        // The nearest multiple of a quarter turn, which is subtracted in three parts.
        let quarters: i32;
        unsafe {
            ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") quarters, in("f") x * f32::from_bits(0x3F22_F983),
                options(register_only));
        }
        let turns = quarters as f32;
        let r = turns.mul_add(f32::from_bits(0xBFC9_0FDA), x);
        let r = turns.mul_add(f32::from_bits(0xB3A2_2168), r);
        (turns.mul_add(f32::from_bits(0xA7C2_34C5), r), quarters)
    } else if size >= 0x7F80_0000 {
        (x * 0.0, 0)
    } else {
        // Payne and Hanek's way: the bits of 2/pi that matter for this exponent, times the mantissa.
        let shift = bits >> 23 & 31;
        let m = (bits << 8 | 0x8000_0000) as u64;
        let step = |part: u32, before: u64| part as u64 * m + (before >> 32);
        let a = step(1011060801, 0);
        let b = step(3680671129, a);
        let c = step(4113882560, b);
        let d = step(4230436817, c);
        let e = step(1313084713, d);
        let f = step(2734261102, e);
        let (top, b, c, d, e, f) = ((f >> 32) as u32, b as u32, c as u32, d as u32, e as u32, f as u32);
        let (mut high, mut middle, low) = match ((bits >> 23 & 224) - 128) >> 5 {
            0 => (top, f, e),
            1 => (f, e, d),
            2 => (e, d, c),
            _ => (d, c, b),
        };
        if shift != 0 {
            high = high << shift | middle >> (32 - shift);
            middle = middle << shift | low >> (32 - shift);
        }
        let part = high << 2 | middle >> 30;
        let quarters = ((part >> 31) + (high >> 30)) as i32;
        let mask = (part as i32 >> 31) as u32;
        let rest = ((part ^ mask) as u64) << 32 | (middle << 2 ^ mask) as u64;
        let r = (rest as i64 as f64 * f64::from_bits(0x3BF9_21FB_5444_2D19)) as f32;
        (if ((part ^ bits) as i32) < 0 { -r } else { r }, if (bits as i32) < 0 { -quarters } else { quarters })
    };
    let square = r * r;
    let c = square.mul_add(f32::from_bits(0x37CB_AC00), f32::from_bits(0xBAB6_07ED));
    let c = c.mul_add(square, f32::from_bits(0x3D2A_AABB));
    let c = c.mul_add(square, f32::from_bits(0xBEFF_FFFF)).mul_add(square, 1.0);
    let cube = square.mul_add(r, 0.0);
    let s = square.mul_add(f32::from_bits(0xB94D_4153), f32::from_bits(0x3C08_85E4));
    let s = s.mul_add(square, f32::from_bits(0xBE2A_AAA8)).mul_add(cube, r);
    let (sine, cosine) = if quarters & 1 != 0 { (c, s) } else { (s, c) };
    (if quarters & 2 != 0 { -sine } else { sine }, if (quarters + 1) & 2 != 0 { -cosine } else { cosine })
}

macro_rules! passing {
    ($(#[$doc:meta])* $name:ident, $words:literal, $asm:literal, |$($part:ident),*| $all:expr) => {
        $(#[$doc])*
        #[inline(always)]
        pub fn $name(from: &[u32], at: usize, policy: u64) -> [u32; $words] {
            assert!(at + $words <= from.len());
            $(let $part: u32;)*
            // SAFETY: checked above.
            unsafe {
                ptx_asm!($asm, $(out("=r") $part,)* in("l") from.as_ptr().add(at) as u64, in("l") policy,
                    clobber("memory"));
            }
            $all
        }
    };
}
passing!(
    /// Loads words that aren't kept in the L1 cache, with a policy for the L2 cache: one, two or four.
    word_passing,
    1,
    "ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;",
    |a| [a]
);
passing!(
    /// See `word_passing`.
    two_passing,
    2,
    "ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;",
    |a, b| [a, b]
);
passing!(
    /// See `word_passing`.
    four_passing,
    4,
    "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
    |a, b, c, d| [a, b, c, d]
);

/// The low word of two after a shift to the right, by less than 32 bits.
#[inline(always)]
pub fn funnel(low: u32, high: u32, shift: u32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!("shf.r.wrap.b32 %0, %1, %2, %3;", out("=r") out, in("r") low, in("r") high, in("r") shift,
            options(register_only));
    }
    out
}

/// 16 bytes of four words.
#[inline(always)]
pub fn whole(it: [u32; 4]) -> u128 {
    it[0] as u128 | (it[1] as u128) << 32 | (it[2] as u128) << 64 | (it[3] as u128) << 96
}

/// Writes two results that follow each other, as bf16 or as f32. `y` has words of either.
#[inline(always)]
pub fn write_two<Space: SpaceLayout>(y: &mut DisjointSlice<u32, Space>, bf16: bool, at: usize, a: f32, b: f32) {
    if bf16 {
        put!(y, at / 2, convert::cvt_bf16x2_f32(a, b));
    } else {
        put!(y, at, a.to_bits());
        put!(y, at + 1, b.to_bits());
    }
}

/// The most of the lanes' values.
#[inline(always)]
pub fn most_of_warp(value: f32) -> f32 {
    let mut most = value;
    each!(FAR in [16 8 4 2 1] {
        most = most.max(warp::shuffle_xor_f32_sync(u32::MAX, most, FAR as u32));
    });
    most
}

/// A gate's and the other layer's result as bf16, through the gated unit, as bf16 again. A macro, so that Lean can
/// follow the kernels that use it.
#[macro_export]
macro_rules! gated_unit {
    ($gate:expr, $up:expr) => {{
        let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
        let gate = round($gate).min(10.0);
        let up = round($up).min(10.0).max(-10.0);
        round(gate / (1.0 + (-gate).exp()) * up)
    }};
}

/// The same as a function.
#[inline(always)]
pub fn gated_unit(gate: f32, up: f32) -> f32 {
    gated_unit!(gate, up)
}

/// Writes a row's 32 results as e4m3 codes with their scale, the first at `to`. All lanes of the warp have to call it
/// together.
#[inline(always)]
pub fn write_codes<Space: SpaceLayout>(
    codes: &mut DisjointSlice<u8, Space>, scales: &mut DisjointSlice<u8, Space>, to: usize, lane: usize, value: f32,
) {
    let scale = scale_for(most_of_warp(value.abs()));
    put!(codes, to + lane, code(value * inverse(scale)) as u8);
    if lane == 0 {
        put!(scales, to / 32, scale as u8);
    }
}

/// One of the `blocks` scales of a row: number `k`. Without `offsets` a row has a byte for each. Else it begins with
/// how it is packed: 1 for a least scale and a bit for each, 2 for a least scale and two bits for each, or plain bytes.
/// `dev_read_1scale_u8` (01_device_primitives.cuh:70).
#[inline(always)]
pub fn one_scale(bytes: &[u8], offsets: &[u32], row: usize, k: usize, blocks: usize) -> u32 {
    if offsets.len() == 0 {
        return bytes[row * blocks + k] as u32;
    }
    let at = offsets[row] as usize;
    let kind = bytes[at];
    if kind == 1 {
        (bytes[at + 1] as u32 + (bytes[at + 2 + k / 8] as u32 >> (k % 8) & 1)) & 0xFF
    } else if kind == 2 {
        (bytes[at + 1] as u32 + (bytes[at + 2 + k / 4] as u32 >> (k % 4 * 2) & 3)) & 0xFF
    } else {
        bytes[at + 1 + k] as u32
    }
}

/// Four of the `blocks` scales of a row from number `k` on, a multiple of 4. Those past the end are ones.
/// `dev_read_4scales_u32` (03_device_mem_mma.cuh:420).
#[inline(always)]
pub fn four_scales(bytes: &[u8], offsets: &[u32], row: usize, k: usize, blocks: usize) -> u32 {
    let have = blocks - k;
    let filled = |four: u32| {
        if have >= 4 {
            return four;
        }
        let its = (1 << (have * 8)) - 1;
        four & its | 0x7F7F_7F7F & !its
    };
    let mut at = row * blocks;
    if offsets.len() == 0 {
        if have >= 4 && (bytes.as_ptr() as usize + at + k) % 4 == 0 {
            return wide::<u32, 1>(bytes, at + k)[0];
        }
    } else {
        at = offsets[row] as usize;
        let kind = bytes[at];
        if kind == 1 {
            return filled(by_ones(bytes[at + 1] as u32 * 0x0101_0101, bytes[at + 2 + k / 8] as u32 >> (k % 8)));
        } else if kind == 2 {
            return filled(by_twos(bytes[at + 1] as u32 * 0x0101_0101, bytes[at + 2 + k / 4] as u32));
        }
        at += 1;
    }
    if have >= 4 {
        return four(bytes, at + k);
    }
    let mut its = 0x7F00_0000;
    each!(I in [0 1 2] { its |= (if I < have { bytes[at + k + I] as u32 } else { 127 }) << (I * 8); });
    its
}

/// The rows of an expert: where they begin and how many there are.
#[inline(always)]
pub fn rows_of(starts: &[u32], at: usize) -> (usize, usize) {
    let from = starts[at];
    (from as usize, (starts[at + 1] as i32 - from as i32).max(0) as usize)
}

/// Reads a word of shared memory from a lane's place in the 16 bytes at `from`.
///
/// # Safety
/// `from` has 16 bytes of shared memory, and `t` is less than 4.
#[inline(always)]
pub unsafe fn word_of(from: *const u128, t: usize) -> u32 {
    unsafe { *(from as *const u32).add(t) }
}

/// Eight codes of block `k` for a lane, from the lane of its group that has the block. `dev_extract_blk_for_lane`.
#[inline(always)]
pub fn eight_of(mine: [u32; 4], g: usize, t: usize, k: usize) -> [u32; 2] {
    let from = (g * 4 + k) as u32;
    let [a, b, c, d] = [
        warp::shuffle(mine[0], from),
        warp::shuffle(mine[1], from),
        warp::shuffle(mine[2], from),
        warp::shuffle(mine[3], from),
    ];
    let (low, high) = if t < 2 { (a, c) } else { (b, d) };
    spread(if t % 2 == 1 { low >> 16 | high >> 16 << 16 } else { low & 0xFFFF | high << 16 })
}
