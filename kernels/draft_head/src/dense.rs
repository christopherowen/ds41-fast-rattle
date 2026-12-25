//! The drafter's layers with weights of four bits: e2m1 codes, with a ue8m0 scale for 32 of a row's. Their inputs are
//! e4m3 codes, with a scale for 32 of a row's too. The tensor cores multiply these as they are.
//!
//! The lines are those of include/ds41_dspark_diet_cuda.cuh in ds41-fast, at the commit in upstreams.json.

use crate::ring::{Control, State, Word};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1};
use cuda_device::{DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract};
use cuda_device::{ptx_asm, thread, threadfence, warp};
use ds41_common::{Grid, Quad, inverse, put};

/// The ring's operation that gives each rank all ranks' bf16.
const GATHER_BF16: u32 = 7;

/// Repeats a block for each number. The number is a constant, so that arrays which it indexes stay in registers.
macro_rules! each {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            const $i: usize = $n;
            $body
        })*
    };
}

/// A policy for lines that the L2 cache may drop first, because they are read once.
#[inline(always)]
fn evict_first() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// A policy for lines that the L2 cache should keep.
#[inline(always)]
fn evict_last() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Starts to copy 16 bytes to shared memory, with a policy for the L2 cache.
///
/// # Safety
/// Nobody touches the 16 bytes at `to` until the copy has arrived.
#[inline(always)]
unsafe fn copy_16(to: *mut u32, from: &Quad, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;",
            in("r") cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const Quad, in("l") policy,
            clobber("memory")
        );
    }
}

/// Bytes of two words, picked by the digits of `which`.
#[inline(always)]
fn prmt(a: u32, b: u32, which: u32) -> u32 {
    let it: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") it, in("r") a, in("r") b, in("r") which, options(register_only))
    };
    it
}

/// Eight weights of four bits as bytes for the tensor cores: a group's two bytes from each half of the 16 at `from`.
/// `expand_8fp4_to_mxf8f6f4_b` (include/ds41_decode_moe_opt.cuh:153).
///
/// # Safety
/// `from` has 16 bytes of shared memory.
#[inline(always)]
unsafe fn eight(from: *const u32, t: usize) -> [u32; 2] {
    let from = from as *const u16;
    let it = unsafe { *from.add(t) as u32 | (*from.add(4 + t) as u32) << 16 };
    let (low, high) = ((it & 0x0F0F_0F0F) << 2, (it & 0xF0F0_F0F0) >> 2);
    [prmt(low, high, 0x5140), prmt(low, high, 0x7362)]
}

/// The largest magnitude among the lanes in `mask`. A NaN counts as zero.
#[inline(always)]
fn largest(value: f32, mask: u32) -> f32 {
    let bits = value.to_bits() & 0x7FFF_FFFF;
    f32::from_bits(warp::redux_sync_max_u32(mask, if bits > 0x7F80_0000 { 0 } else { bits }))
}

/// The least ue8m0 scale that brings `amax` within e4m3's 448.
#[inline(always)]
fn scale_for(amax: f32) -> u32 {
    ((amax.max(1e-4) * (1.0 / 448.0)).to_bits() + 0x7F_FFFF) >> 23
}

/// Two e4m3 codes, the first one in the low byte. `by` is one over the scale.
#[inline(always)]
fn e4m3x2(low: f32, high: f32, by: f32) -> u32 {
    let (low, high) = ((low * by).min(448.0).max(-448.0), (high * by).min(448.0).max(-448.0));
    convert::cvt_rn_satfinite_e4m3x2_f32(low, high) as u32
}

/// The sine and the cosine, as `sincosf` gives them, without its table on the stack: `sincosf_exact_nostack`
/// (include/ds41_cuda_primitives.cuh:645).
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
        ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") near, in("f") x, options(register_only));
    }
    near
}

/// Up to `$rows` rows times `$columns` columns, for `$blocks` blocks of 32 inner elements. A step takes `$step` of
/// these blocks, and the last one may take fewer. The kernel copies the next step's while it multiplies this one's. It
/// returns a lane's four sums, of rows `row` and `row + 8` and of two columns, for the first `$busy` warps. Each of
/// them has 16 rows and 8 columns, and `$across` of them are side by side. With `$rows` of 8, the other 8 rows are
/// zeros. Rows from `$count` on count as zeros too.
///
/// A row's codes begin at block `$first_a` of `$a` and are `$a_wide` blocks apart, and a column's at `$first_w` of
/// `$w_codes`, `$w_wide` blocks apart. The statics have two halves, one a step. `$turn` + 1 rows have the 16 bytes that
/// the tensor cores load at once at different places, so that they lie in different banks.
macro_rules! products {
    (
        $x:ident, $w:ident, $x_scales:ident, $w_scales:ident, $threads:literal threads,
        $rows:literal x $columns:literal, $across:literal across, $busy:expr => busy, $step:literal in $steps:tt,
        $turn:literal, $thread:ident, $blocks:ident,
        rows $a:ident $a_scales:ident from $first_a:expr, $a_wide:expr, $count:ident,
        columns $w_codes:ident $w_code_scales:ident from $first_w:expr, $w_wide:expr
    ) => {{
        let (thread, count, blocks): (usize, usize, usize) = ($thread, $count, $blocks);
        let (first_a, a_wide, first_w, w_wide): (usize, usize, usize, usize) = ($first_a, $a_wide, $first_w, $w_wide);
        let (once, again) = (evict_first(), evict_last());
        let mut at = thread;
        while at < ($rows - count) * (2 * $step) {
            let to = (count * (2 * $step) + at) * 4;
            each!(HALF in [0 1] {
                each!(WORD in [0 1 2 3] {
                    unsafe { $x[HALF * ($rows * 2 * $step * 4) + to + WORD] = 0 };
                });
            });
            at += $threads;
        }
        let mut at = thread;
        while at < ($rows - count) * $step {
            each!(HALF in [0 1] {
                unsafe { $x_scales[HALF * ($rows * $step) + count * $step + at] = 127 };
            });
            at += $threads;
        }
        // Copies `$part` blocks from block `$from` on to a half.
        macro_rules! copies {
            ($from:expr, $half:expr, $part:expr) => {{
                let (from, half): (usize, usize) = ($from, $half);
                let mut at = thread;
                while at < $columns * $part {
                    let (column, k) = (at / $part, at % $part);
                    let place = half * $columns + column;
                    let block = first_w + column * w_wide + from + k;
                    unsafe { copy_16(&raw mut $w[(place * ($step + 1) + k) * 4], &$w_codes[block], once) };
                    unsafe { $w_scales[place * $step + k] = $w_code_scales[block] };
                    at += $threads;
                }
                let mut at = thread;
                while at < count * (2 * $part) {
                    let (row, k) = (at / (2 * $part), at % (2 * $part));
                    let to = (half * $rows + row) * (2 * $step) + (k ^ (row & $turn));
                    let block = first_a + row * a_wide + from;
                    unsafe { copy_16(&raw mut $x[to * 4], &$a[block * 2 + k], again) };
                    at += $threads;
                }
                unsafe { cp_async_commit_group() };
                let mut at = thread;
                while at < count * $part {
                    let (row, k) = (at / $part, at % $part);
                    let scale = $a_scales[first_a + row * a_wide + from + k];
                    unsafe { $x_scales[(half * $rows + row) * $step + k] = scale };
                    at += $threads;
                }
            }};
        }
        macro_rules! ask {
            ($number:expr) => {{
                let number: usize = $number;
                let part = (blocks - number * $step).min($step);
                if part == $step {
                    copies!(number * $step, number % 2, $step)
                } else {
                    copies!(number * $step, number % 2, part)
                }
            }};
        }
        let (warp, lane) = (thread / 32, thread % 32);
        let (group, t) = (lane / 4, lane % 4);
        let few = $rows == 8;
        let row = if few { lane % 8 } else { warp / $across * 16 + lane % 16 };
        let of_scale = if few { group } else { warp / $across * 16 + group + t % 2 * 8 };
        let column = warp % $across * 8 + group;
        let steps = blocks.div_ceil($step);
        let mut sums = [0.0f32; 4];
        if steps > 0 {
            ask!(0);
        }
        let mut number = 0usize;
        while number < steps {
            let half = number % 2;
            if number + 1 < steps {
                ask!(number + 1);
                unsafe { cp_async_wait_group(1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            macro_rules! multiply {
                ($k:expr) => {{
                    let k: usize = $k;
                    let at = (half * $rows + row) * (2 * $step) + ((k * 2 + lane / 16) ^ (row & $turn));
                    let mut of_rows = unsafe { ldmatrix_x4(&raw const $x[at * 4]) };
                    if few {
                        of_rows = [of_rows[0], 0, of_rows[2], 0];
                    }
                    let place = half * $columns + column;
                    let of_columns = unsafe { eight(&raw const $w[(place * ($step + 1) + k) * 4], t) };
                    let by_row = unsafe { $x_scales[(half * $rows + of_scale) * $step + k] } as u32;
                    let by_column = unsafe { $w_scales[place * $step + k] } as u32;
                    sums = unsafe {
                        mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1(sums, of_rows, of_columns, by_row, 0, 0, by_column, 0, 0)
                    };
                }};
            }
            if warp < $busy {
                let part = (blocks - number * $step).min($step);
                if part == $step {
                    each!(K in $steps { multiply!(K) });
                } else {
                    let mut k = 0usize;
                    while k < part {
                        multiply!(k);
                        k += 1;
                    }
                }
            }
            if number + 1 < steps {
                thread::sync_threads();
            }
            number += 1;
        }
        sums
    }};
}

/// Where a block's sums go that the ring sends: the send buffer of its next collective, once the credit for it is
/// there. If that never comes, they go nowhere.
macro_rules! open_ring {
    ($control:ident, $state:ident, $slab:ident, $thread:ident) => {{
        static mut START: SharedArray<u64, 1> = SharedArray::UNINIT;
        if $thread < 32 {
            let ok = $state[0].wait_for_credit(&$control[0]);
            if $thread == 0 {
                unsafe { START[0] = if ok { $state[0].next_send($slab) as u64 } else { u64::MAX } };
            }
        }
        thread::sync_threads();
        unsafe { START[0] }
    }};
}

/// Counts the blocks that are done. The last of them has the CPU send the collective of `$count` numbers.
macro_rules! close_ring {
    (
        $control:ident, $state:ident, $arrived:ident, $op:expr, $flags:ident, $count:expr, $width:literal,
        $thread:ident
    ) => {{
        thread::sync_threads();
        let blocks = thread::gridDim_x() * thread::gridDim_y();
        if $thread == 0 && $arrived[0].fetch_add(1, AcqRel) + 1 == blocks {
            $arrived[0].store(0, Relaxed);
            $state[0].signal(&$control[0], $op, $flags, $count as u64, $width);
        }
    }};
}

/// `rt_linear_mxfp4_tc_decode_p20a_kernel<true, $rows / 16, 2, $step, 2, 0, 512, false, $rows>` (:217): a layer's
/// results as bf16, a block for `$rows` rows and 16 columns.
///
/// `w` begins at the first block of this rank's part, and its rows are `wide` blocks apart.
macro_rules! halves {
    ($name:ident, $rows:literal, $threads:literal threads, $step:literal in $steps:tt, $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), w.len() == w_scales.len(), columns <= 16 * grid.x,
                rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], w: &[Quad], w_scales: &[u8], mut out: DisjointSlice<u32, Grid>, rows: u32,
                columns: u32, blocks: u32, wide: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $rows * 2 * $step * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 16 * ($step + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * $step }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 16 * $step }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns) = (rows as usize, columns as usize);
                let (blocks, wide) = (blocks as usize, wide as usize);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first = thread::blockIdx_x() as usize * 16;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || first >= columns {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let sums = products!(
                    X, W, X_SCALES, W_SCALES, $threads threads, $rows x 16, 2 across, $threads / 32 => busy,
                    $step in $steps, 7, thread, blocks, rows a a_scales from first_row * blocks, blocks, count,
                    columns w w_scales from first * wide, wide
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let row = warp / 2 * 16 + lane / 4;
                let at = (first_row + row) * columns + first + warp % 2 * 8 + lane % 4 * 2;
                if row < count {
                    put!(out, at / 2, convert::cvt_bf16x2_f32(sums[0], sums[1]));
                }
                if $rows > 8 && row + 8 < count {
                    put!(out, (at + 8 * columns) / 2, convert::cvt_bf16x2_f32(sums[2], sums[3]));
                }
            }
        }
    };
}

halves!(dense8, 8, 64 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 4);
halves!(dense16, 16, 64 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 4);
halves!(dense32, 32, 128 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 2);
halves!(dense64, 64, 256 threads, 8 in [0 1 2 3 4 5 6 7], 2);

/// `rt_linear_mxfp4_tc_decode_p20a_kernel<false, $rows / 16, 2, $step, 2, 0, 512, false, $rows>` (:217): the same with
/// the results as they are. If there is a `control`, they go to the ring and not to `out`.
///
/// `slab` has the ring's send buffers, and `arrived` counts the blocks that are done.
macro_rules! sums {
    (
        $name:ident, $rows:literal, $threads:literal threads, $step:literal in $steps:tt, $turn:literal,
        $blocks:literal
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), w.len() == w_scales.len(), columns <= 16 * grid.x,
                rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], w: &[Quad], w_scales: &[u8], mut out: DisjointSlice<f32, Grid>,
                control: &[Control], state: &[State], slab: &[Word<f32>], arrived: &[DeviceAtomicU32], rows: u32,
                columns: u32, blocks: u32, wide: u32, op: u32, flags: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $rows * 2 * $step * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 16 * ($step + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * $step }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 16 * $step }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns) = (rows as usize, columns as usize);
                let (blocks, wide, ring) = (blocks as usize, wide as usize, control.len() > 0);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first = thread::blockIdx_x() as usize * 16;
                let thread = thread::threadIdx_x() as usize;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || first >= columns {
                    if ring {
                        close_ring!(control, state, arrived, op, flags, rows * columns, 4, thread);
                    }
                    return;
                }
                let sums = products!(
                    X, W, X_SCALES, W_SCALES, $threads threads, $rows x 16, 2 across, $threads / 32 => busy,
                    $step in $steps, $turn, thread, blocks, rows a a_scales from first_row * blocks, blocks, count,
                    columns w w_scales from first * wide, wide
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let row = warp / 2 * 16 + lane / 4;
                let at = (first_row + row) * columns + first + warp % 2 * 8 + lane % 4 * 2;
                if ring {
                    let start = open_ring!(control, state, slab, thread);
                    if start != u64::MAX {
                        let slab = &slab[start as usize..start as usize + rows * columns];
                        if row < count {
                            slab[at].send(sums[0]);
                            slab[at + 1].send(sums[1]);
                        }
                        if $rows > 8 && row + 8 < count {
                            slab[at + 8 * columns].send(sums[2]);
                            slab[at + 8 * columns + 1].send(sums[3]);
                        }
                    }
                    threadfence();
                    close_ring!(control, state, arrived, op, flags, rows * columns, 4, thread);
                    return;
                }
                if row < count {
                    put!(out, at, sums[0]);
                    put!(out, at + 1, sums[1]);
                }
                if $rows > 8 && row + 8 < count {
                    put!(out, at + 8 * columns, sums[2]);
                    put!(out, at + 8 * columns + 1, sums[3]);
                }
            }
        }
    };
}

sums!(dense_sums8, 8, 64 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 7, 4);
sums!(dense_sums16, 16, 64 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 7, 4);
sums!(dense_sums32, 32, 128 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 7, 2);
sums!(dense_sums64, 64, 256 threads, 8 in [0 1 2 3 4 5 6 7], 7, 2);
// For the shared expert's last layer, whose rows have a multiple of six blocks.
sums!(narrow_sums8, 8, 64 threads, 6 in [0 1 2 3 4 5], 3, 4);
sums!(narrow_sums16, 16, 64 threads, 6 in [0 1 2 3 4 5], 3, 4);
sums!(narrow_sums32, 32, 128 threads, 6 in [0 1 2 3 4 5], 3, 2);
sums!(narrow_sums64, 64, 256 threads, 6 in [0 1 2 3 4 5], 3, 2);

/// `rt_linear_mxfp4_tc_decode_p20a_kernel<true, $rows / 16, 4, 8, 2, 1, 512, false, $rows>` (:217): the queries of the
/// drafter's heads, as bf16, a block for `$rows` rows and 32 columns. The last 64 values of each query turn by the
/// row's position.
macro_rules! turned {
    ($name:ident, $rows:literal, $threads:literal threads) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), w.len() == w_scales.len(), columns <= 32 * grid.x,
                rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], w: &[Quad], w_scales: &[u8], positions: &[i32], frequencies: &[f32],
                mut out: DisjointSlice<u32, Grid>, rows: u32, columns: u32, blocks: u32, wide: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $rows * 2 * 8 * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 32 * 9 * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * 8 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 32 * 8 }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns) = (rows as usize, columns as usize);
                let (blocks, wide) = (blocks as usize, wide as usize);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first = thread::blockIdx_x() as usize * 32;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || first >= columns {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let sums = products!(
                    X, W, X_SCALES, W_SCALES, $threads threads, $rows x 32, 4 across, $threads / 32 => busy,
                    8 in [0 1 2 3 4 5 6 7], 7, thread, blocks, rows a a_scales from first_row * blocks, blocks, count,
                    columns w w_scales from first * wide, wide
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let row = warp / 4 * 16 + lane / 4;
                let column = first + warp % 4 * 8 + lane % 4 * 2;
                let place = column % 512;
                let turns = place >= 448;
                let by = if turns { frequencies[(place - 448) / 2] } else { 0.0 };
                let mut keep = |row: usize, a: f32, b: f32| {
                    if row >= count {
                        return;
                    }
                    let row = first_row + row;
                    let mut pair = convert::cvt_bf16x2_f32(a, b);
                    if turns {
                        let (sine, cosine) = sin_cos(positions[row] as f32 * by);
                        let (x, y) = convert::cvt_f32x2_bf16x2(pair);
                        pair = convert::cvt_bf16x2_f32(
                            cosine.mul_add(x, -float::mul_rn_f32(sine, y)),
                            cosine.mul_add(y, float::mul_rn_f32(sine, x)),
                        );
                    }
                    put!(out, (row * columns + column) / 2, pair);
                };
                keep(row, sums[0], sums[1]);
                if $rows > 8 {
                    keep(row + 8, sums[2], sums[3]);
                }
            }
        }
    };
}

turned!(turned8, 8, 128 threads);
turned!(turned16, 16, 128 threads);
turned!(turned32, 32, 256 threads);

/// `rt_linear_mxfp4_tc_decode_p20a_kernel<true, $rows / 16, 4, $step, 2, 3, 512, false, $rows>` (:217): the first half
/// of the attention's last layer, whose results leave as e4m3 codes. Each of the layer's groups takes `blocks` blocks
/// of a row and makes `columns` results. A block of threads has `$rows` rows and 32 columns of a group. The groups are
/// next to each other in the grid, where the C++ has its third dimension.
macro_rules! grouped {
    ($name:ident, $rows:literal, $threads:literal threads, $step:literal in $steps:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), w.len() == w_scales.len(), codes.len() == 8 * code_scales.len(),
                columns * groups <= 32 * grid.x, rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], w: &[Quad], w_scales: &[u8], mut codes: DisjointSlice<u32, Grid>,
                mut code_scales: DisjointSlice<u8, Grid>, rows: u32, columns: u32, blocks: u32, wide: u32, groups: u32,
            ) {
                // The codes of the rows, and then the results.
                static mut X: SharedArray<u32, { 2 * $rows * 2 * $step * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 32 * ($step + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * $step }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 32 * $step }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns, groups) = (rows as usize, columns as usize, groups as usize);
                let (block, tiles) = (thread::blockIdx_x() as usize, columns.div_ceil(32).max(1));
                let (blocks, wide) = (blocks as usize, wide as usize);
                let (group, tile) = (block / tiles, block % tiles);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first = tile * 32;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || group >= groups {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let sums = products!(
                    X, W, X_SCALES, W_SCALES, $threads threads, $rows x 32, 4 across, $threads / 32 => busy,
                    $step in $steps, 7, thread, blocks,
                    rows a a_scales from (first_row * groups + group) * blocks, groups * blocks, count,
                    columns w w_scales from (group * columns + first) * wide, wide
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let at = (warp / 4 * 16 + lane / 4) * 16 + warp % 4 * 4 + lane % 4;
                thread::sync_threads();
                unsafe { X[at] = convert::cvt_bf16x2_f32(sums[0], sums[1]) };
                if $rows > 8 {
                    unsafe { X[at + 8 * 16] = convert::cvt_bf16x2_f32(sums[2], sums[3]) };
                }
                thread::sync_threads();
                // Eight lanes make the codes of a row.
                let (place, among) = (lane % 8, 0xFFu32 << (lane / 8 * 8));
                let mut row = thread / 8;
                while row < count {
                    let (a, b) = convert::cvt_f32x2_bf16x2(unsafe { X[row * 16 + place * 2] });
                    let (c, d) = convert::cvt_f32x2_bf16x2(unsafe { X[row * 16 + place * 2 + 1] });
                    let most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
                    let scale = scale_for(largest(most, among));
                    let by = inverse(scale);
                    let to = ((first_row + row) * groups + group) * columns + first;
                    put!(codes, to / 4 + place, e4m3x2(a, b, by) | e4m3x2(c, d, by) << 16);
                    if place == 0 {
                        put!(code_scales, to / 32, scale as u8);
                    }
                    row += $threads / 8;
                }
            }
        }
    };
}

grouped!(grouped8, 8, 128 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);
grouped!(grouped16, 16, 128 threads, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);
grouped!(grouped32, 32, 256 threads, 8 in [0 1 2 3 4 5 6 7]);

/// `rt_fused_qkv_shard_mxfp4_p20a_kernel<$rows / 16, 4, $step, 2, $rows>` (:752): this rank's columns of the layer
/// before the queries, and then those of the keys and values, as bf16. A block of threads has `$rows` rows and eight
/// columns of one of the two layers. If there is a `control`, the results go to the ring and not to `out`.
///
/// The layers' weights begin with this rank's first row.
macro_rules! shared_rows {
    ($name:ident, $rows:literal, $busy:literal busy, $step:literal in $steps:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), q.len() == q_scales.len(), kv.len() == kv_scales.len(),
                q_columns + kv_columns <= 8 * grid.x, rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], q: &[Quad], q_scales: &[u8], kv: &[Quad], kv_scales: &[u8],
                mut out: DisjointSlice<u32, Grid>, control: &[Control], state: &[State], slab: &[Word<u32>],
                arrived: &[DeviceAtomicU32], rows: u32, q_columns: u32, kv_columns: u32, blocks: u32, flags: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $rows * 2 * $step * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 8 * ($step + 1) * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * $step }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 8 * $step }> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, blocks, ring) = (rows as usize, blocks as usize, control.len() > 0);
                let (q_columns, kv_columns) = (q_columns as usize, kv_columns as usize);
                let all = rows * (q_columns + kv_columns);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first = thread::blockIdx_x() as usize * 8;
                let thread = thread::threadIdx_x() as usize;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || first >= q_columns + kv_columns {
                    if ring {
                        close_ring!(control, state, arrived, GATHER_BF16, flags, all, 2, thread);
                    }
                    return;
                }
                let (w, w_scales, first, columns, start) = if first >= q_columns {
                    (kv, kv_scales, first - q_columns, kv_columns, rows * q_columns)
                } else {
                    (q, q_scales, first, q_columns, 0)
                };
                let sums = products!(
                    X, W, X_SCALES, W_SCALES, 128 threads, $rows x 8, 1 across, $busy => busy, $step in $steps, 7,
                    thread, blocks, rows a a_scales from first_row * blocks, blocks, count,
                    columns w w_scales from first * blocks, blocks
                );
                let (warp, lane) = (thread / 32, thread % 32);
                let row = warp * 16 + lane / 4;
                let column = first + lane % 4 * 2;
                let at = (start + (first_row + row) * columns + column) / 2;
                let has = |row: usize| warp < $busy && column + 1 < columns && row < count;
                let pairs = [convert::cvt_bf16x2_f32(sums[0], sums[1]), convert::cvt_bf16x2_f32(sums[2], sums[3])];
                if ring {
                    let place = open_ring!(control, state, slab, thread);
                    if place != u64::MAX {
                        let slab = &slab[place as usize..place as usize + all / 2];
                        if has(row) {
                            slab[at].send(pairs[0]);
                        }
                        if $rows > 8 && has(row + 8) {
                            slab[at + 4 * columns].send(pairs[1]);
                        }
                    }
                    threadfence();
                    close_ring!(control, state, arrived, GATHER_BF16, flags, all, 2, thread);
                    return;
                }
                if has(row) {
                    put!(out, at, pairs[0]);
                }
                if $rows > 8 && has(row + 8) {
                    put!(out, at + 4 * columns, pairs[1]);
                }
            }
        }
    };
}

shared_rows!(shared_rows8, 8, 1 busy, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);
shared_rows!(shared_rows16, 16, 1 busy, 16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]);
shared_rows!(shared_rows32, 32, 2 busy, 8 in [0 1 2 3 4 5 6 7]);

/// `dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel<$rows / 16, 16, $rows>` (:1017): the shared expert's first two
/// layers and their product under the gate, as e4m3 codes. A block has `$rows` rows, and eight columns of one of the
/// two layers. The last of the eight blocks that have the same 32 columns makes the codes.
///
/// `sums` has first the gate's results and then the other layer's. `arrived` counts for each `$rows` rows and 32
/// columns.
macro_rules! gated {
    ($name:ident, $rows:literal, $busy:literal busy) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                a.len() == 2 * a_scales.len(), gate.len() == gate_scales.len(), up.len() == up_scales.len(),
                sums.len() == 2 * codes.len(), codes.len() == 32 * code_scales.len(), columns <= 4 * grid.x,
                rows <= $rows * grid.y,
            ))]
            pub fn $name(
                a: &[Quad], a_scales: &[u8], gate: &[Quad], gate_scales: &[u8], up: &[Quad], up_scales: &[u8],
                sums: &[Word<f32>], arrived: &[DeviceAtomicU32], mut codes: DisjointSlice<u8, Grid>,
                mut code_scales: DisjointSlice<u8, Grid>, rows: u32, columns: u32, blocks: u32,
            ) {
                static mut X: SharedArray<u32, { 2 * $rows * 2 * 16 * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 2 * 8 * 17 * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * 16 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { 2 * 8 * 16 }> = SharedArray::UNINIT;
                static mut IS_LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (rows, columns, blocks) = (rows as usize, columns as usize, blocks as usize);
                let first_row = thread::blockIdx_y() as usize * $rows;
                let block = thread::blockIdx_x() as usize;
                let count = rows.saturating_sub(first_row).min($rows);
                if count == 0 || block >= columns / 8 * 2 {
                    return;
                }
                let is_up = block >= columns / 8;
                let first = (if is_up { block - columns / 8 } else { block }) * 8;
                let (w, w_scales) = if is_up { (up, up_scales) } else { (gate, gate_scales) };
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let of = products!(
                    X, W, X_SCALES, W_SCALES, 128 threads, $rows x 8, 1 across, $busy => busy,
                    16 in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], 7, thread, blocks,
                    rows a a_scales from first_row * blocks, blocks, count,
                    columns w w_scales from first * blocks, blocks
                );
                if warp < $busy {
                    let row = warp * 16 + lane / 4;
                    let at = (if is_up { rows } else { 0 } + first_row + row) * columns + first + lane % 4 * 2;
                    if row < count {
                        sums[at].set(of[0]);
                        sums[at + 1].set(of[1]);
                    }
                    if $rows > 8 && row + 8 < count {
                        sums[at + 8 * columns].set(of[2]);
                        sums[at + 8 * columns + 1].set(of[3]);
                    }
                }
                threadfence();
                thread::sync_threads();
                if thread == 0 {
                    let counter = &arrived[first_row / $rows * (columns / 32) + first / 32];
                    let is_last = counter.fetch_add(1, AcqRel) == 7;
                    if is_last {
                        counter.store(0, Relaxed);
                    }
                    unsafe { IS_LAST[0] = is_last as u32 };
                }
                thread::sync_threads();
                if unsafe { IS_LAST[0] } == 0 {
                    return;
                }
                let column = first / 32 * 32 + lane;
                let mut row = warp;
                while row < count {
                    let at = (first_row + row) * columns + column;
                    let through_bf16 = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
                    let gate = through_bf16(sums[at].past_l1()).min(10.0);
                    let up = through_bf16(sums[rows * columns + at].past_l1()).min(10.0).max(-10.0);
                    let value = through_bf16(gate / (1.0 + (-gate).exp()) * up);
                    let scale = scale_for(largest(value, u32::MAX));
                    put!(codes, at, e4m3x2(value, value, inverse(scale)) as u8);
                    if lane == 0 {
                        put!(code_scales, at / 32, scale as u8);
                    }
                    row += 4;
                }
            }
        }
    };
}

gated!(gated8, 8, 1 busy);
gated!(gated16, 16, 1 busy);
gated!(gated32, 32, 2 busy);
