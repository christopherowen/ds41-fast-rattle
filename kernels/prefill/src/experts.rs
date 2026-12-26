//! What the kernels of the experts share: where a row lies, how the scales of a weight are packed, and the gated unit.

use crate::prim::{scale_for_fp8, store1};
use cuda_device::barrier::{Barrier, mbarrier_try_wait_parity};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{convert, ptx_asm, shared, warp};
use ds41_common::{HIDDEN, Quad, inverse};

/// An array for each expert.
pub type Each<'a, T> = &'a [&'a [T]];

/// Rows have as many times 16 bytes of codes, and of scales.
pub const CODES: usize = HIDDEN / 16;
pub const SCALES: usize = HIDDEN / 32 / 16;
/// Blocks of 32 elements in a row.
pub const BLOCKS: usize = HIDDEN / 32;
/// Four scales of one.
pub const ONES: u32 = 0x7F7F_7F7F;
/// What a gate and a value are cut to.
pub const LIMIT: f32 = 10.0;

/// An expert's array, or an empty one if there are none.
#[inline(always)]
pub fn array_of<'a, T>(all: Each<'a, T>, expert: usize) -> &'a [T] {
    if all.len() > 0 { all[expert] } else { &[] }
}

/// Four bytes at any address.
#[inline(always)]
pub fn word_at(bytes: &[u8], at: usize) -> u32 {
    assert!(at + 4 <= bytes.len());
    // SAFETY: checked above.
    let byte = |i: usize| unsafe { *bytes.get_unchecked(at + i) } as u32;
    byte(0) | byte(1) << 8 | byte(2) << 16 | byte(3) << 24
}

/// Four scales, each `base` or one more, by the low four bits. `base` has the least scale in each byte.
#[inline(always)]
pub fn by_ones(base: u32, bits: u32) -> u32 {
    base.wrapping_add((bits & 15).wrapping_mul(0x0020_4081) & 0x0101_0101)
}

/// Four scales, each `base` and up to three more, by the low eight bits.
#[inline(always)]
pub fn by_twos(base: u32, bits: u32) -> u32 {
    let bits = bits & 0xFF;
    base.wrapping_add(bits.wrapping_mul(0x1001) & 0x0003_0003)
        .wrapping_add(bits.wrapping_mul(0x0004_0040) & 0x0300_0300)
}

/// One of four or five words, which stay in registers.
#[inline(always)]
pub fn pick4(of: [u32; 4], i: usize) -> u32 {
    if i == 0 { of[0] } else if i == 1 { of[1] } else if i == 2 { of[2] } else { of[3] }
}
#[inline(always)]
pub fn pick5(of: [u32; 5], i: usize) -> u32 {
    if i == 4 { of[4] } else { pick4([of[0], of[1], of[2], of[3]], i) }
}

/// How a row of scales is packed. Without offsets it has a byte for each. Else its first byte says it: 1 for a least
/// scale and a bit for each, 2 for a least scale and two bits for each, or plain bytes.
pub const PLAIN: u32 = 0;
pub const BY_ONES: u32 = 1;
pub const BY_TWOS: u32 = 2;
/// Plain bytes at an address that takes loads of 16.
pub const WIDE: u32 = 254;
/// There is no such row. Its scales are one.
pub const NONE: u32 = 255;

/// A row of scales for a column of weights, 160 for one of `w1` or `w3`. `at` is past the header, and all bytes from
/// there on are checked. `ScaleRowCompact` (ds41_prefill_w1w3_tiled.cuh:416).
#[derive(Clone, Copy)]
pub struct RowScales<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
    pub kind: u32,
    pub base: u32,
    pub words: [u32; 5],
}

impl<'a> RowScales<'a> {
    #[inline(always)]
    pub fn none() -> Self {
        Self { bytes: &[], at: 0, kind: NONE, base: 0, words: [0; 5] }
    }

    /// The row, with its bits loaded if there is one for each scale.
    #[inline(always)]
    pub fn row(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        let mut it = Self::find::<BLOCKS>(bytes, offsets, row);
        if it.kind == PLAIN && offsets.len() == 0 && (bytes.as_ptr() as usize + it.at) % 16 == 0 {
            it.kind = WIDE;
        }
        if it.kind == BY_ONES {
            crate::each!(K in [0 1 2 3 4] {
                it.words[K] = word_at(bytes, it.at + K * 4);
            });
        }
        it
    }

    /// The row of `BLOCKS` scales, with nothing loaded but its header.
    #[inline(always)]
    pub fn find<const BLOCKS: usize>(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        let mut it = Self { bytes, kind: PLAIN, ..Self::none() };
        let mut size = BLOCKS;
        if offsets.len() == 0 {
            it.at = row * BLOCKS;
        } else {
            let at = offsets[row] as usize;
            let kind = bytes[at] as u32;
            it.at = at + 1;
            if kind == BY_ONES || kind == BY_TWOS {
                it.kind = kind;
                it.base = bytes[at + 1] as u32 * 0x0101_0101;
                it.at = at + 2;
                size = (BLOCKS * kind as usize).div_ceil(8);
            }
        }
        assert!(it.at + size <= bytes.len());
        it
    }

    /// The four scales of step `step`. The steps come one after another, since every fourth may load for the next
    /// three.
    #[inline(always)]
    pub fn of_step(&mut self, step: usize) -> u32 {
        if self.kind == NONE {
            ONES
        } else if self.kind == BY_ONES {
            by_ones(self.base, pick5(self.words, step / 8) >> (step % 8 * 4))
        } else if self.kind == BY_TWOS {
            by_twos(self.base, self.bytes[self.at + step] as u32)
        } else if self.kind == WIDE {
            if step % 4 == 0 {
                assert!(self.at + step * 4 + 16 <= self.bytes.len());
                // SAFETY: checked above, and `row` has checked the address.
                let four = unsafe { *(self.bytes.as_ptr().add(self.at + step * 4) as *const [u32; 4]) };
                crate::each!(K in [0 1 2 3] {
                    self.words[K] = four[K];
                });
            }
            let [a, b, c, d, _] = self.words;
            pick4([a, b, c, d], step % 4)
        } else {
            word_at(self.bytes, self.at + step * 4)
        }
    }
}

/// A row of scales as it is kept in shared memory. `kind` has the least scale above the kind.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KeptScales {
    from: u64,
    kind: u32,
    words: [u32; 5],
}

impl RowScales<'_> {
    /// The row, which `row` or `find` has checked, for shared memory.
    #[inline(always)]
    pub fn kept(&self) -> KeptScales {
        let from = if self.kind == NONE { 0 } else { &raw const self.bytes[self.at] as u64 };
        KeptScales { from, kind: self.kind | (self.base & 0xFF) << 8, words: self.words }
    }
}

impl KeptScales {
    /// The four scales of step `step`.
    ///
    /// # Safety
    /// It is from `RowScales::kept`, and the row has as many steps.
    #[inline(always)]
    pub unsafe fn of_step(it: *const Self, step: usize) -> u32 {
        unsafe {
            let (kind, base) = ((*it).kind & 0xFF, ((*it).kind >> 8) * 0x0101_0101);
            if kind == BY_ONES {
                return by_ones(base, (*it).words[step / 8] >> (step % 8 * 4));
            }
            let from = (*it).from as *const u8;
            if kind == BY_TWOS {
                return by_twos(base, *from.add(step) as u32);
            }
            let from = from.add(step * 4);
            if from as usize % 4 == 0 {
                *(from as *const u32)
            } else {
                let [a, b, c, d] = [*from as u32, *from.add(1) as u32, *from.add(2) as u32, *from.add(3) as u32];
                a | b << 8 | c << 16 | d << 24
            }
        }
    }
}

/// The rows of a chunk's codes and scales, which lie in up to four buffers one after another. A row has its scales
/// behind its codes, or in `scales` if that isn't empty. `ends` has the first row of the second to fourth buffer, and
/// u32::MAX for one that isn't there. `stride` counts 16 bytes. It is `split_ag_row` (ds41_prefill_moe_tma.cuh:86) and
/// `AgSplit4::resolve` (ds41_prefill_paired_32k.hpp:372) in one.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub parts: [&'a [Quad]; 4],
    pub scales: &'a [Quad],
    pub ends: [u32; 3],
    pub stride: u32,
}

impl Rows<'_> {
    /// The addresses of a row's 320 quads of codes and of its 10 quads of scales. Both are checked.
    #[inline(always)]
    pub fn of(&self, row: u32) -> (u64, u64) {
        let [a, b, c] = self.ends;
        let (part, first) = if row < a {
            (self.parts[0], 0)
        } else if row < b {
            (self.parts[1], a)
        } else if row < c {
            (self.parts[2], b)
        } else {
            (self.parts[3], c)
        };
        let at = (row - first) as usize * self.stride as usize;
        let codes = &raw const part[at..at + CODES][0] as u64;
        let scales = if self.scales.len() > 0 {
            &raw const self.scales[row as usize * SCALES..row as usize * SCALES + SCALES][0]
        } else {
            &raw const part[at + CODES..at + CODES + SCALES][0]
        };
        (codes, scales as u64)
    }
}

/// The gate's silu times the value. Both are rounded to bf16 first, and so is the product.
#[inline(always)]
pub fn gated(gate: f32, value: f32) -> f32 {
    let gate = convert::bf16_to_f32(convert::f32_to_bf16_rne(gate)).min(LIMIT);
    let value = convert::bf16_to_f32(convert::f32_to_bf16_rne(value)).min(LIMIT).max(-LIMIT);
    convert::bf16_to_f32(convert::f32_to_bf16_rne(gate / (1.0 + (-gate).exp()) * value))
}

/// The expert's output: the gate's silu times the value, times the expert's share for the row. All are rounded to bf16.
/// `p18c_exact1214_swiglu_rw` (ds41_prefill_moe_tma.cuh:277).
#[inline(always)]
pub fn gated_share(gate: f32, value: f32, share: f32) -> f32 {
    let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
    let gate = round(gate).min(LIMIT);
    let value = round(value).min(LIMIT).max(-LIMIT);
    round(share * (gate / (1.0 + (-gate).exp()) * value))
}

/// Eight codes of four bits for a group's lane `t`: two bytes from each half of the 16 at `from`.
///
/// # Safety
/// `from` has 16 bytes of shared memory.
#[inline(always)]
pub unsafe fn eight(from: *const Quad, t: usize) -> [u32; 2] {
    let from = from as *const u16;
    crate::prim::spread(unsafe { *from.add(t) as u32 | (*from.add(4 + t) as u32) << 16 })
}

/// A lane's part of a row of 32 outputs, of which `largest` is the greatest magnitude: writes their codes to `to` in
/// shared memory, and with lane 0 of the group the scale. The four lanes of the group have to come together.
///
/// # Safety
/// Of the row's lanes, none touches these eight bytes from `to` on before they next meet, and nobody the scale.
#[inline(always)]
pub unsafe fn write_row(
    values: [f32; 8], largest: f32, here: bool, to: *mut u8, scale_to: *mut u8, t: usize, policy: u64,
) {
    let mut most = largest.max(warp::shuffle_xor_f32(largest, 1));
    most = most.max(warp::shuffle_xor_f32(most, 2));
    if here {
        let scale = scale_for_fp8(most);
        let by = inverse(scale);
        crate::each!(J in [0 1 2 3] {
            unsafe { *(to.add(J * 8 + t * 2) as *mut u16) = exact_pair(values[J * 2] * by, values[J * 2 + 1] * by) };
        });
        if t == 0 {
            unsafe { store1(scale_to, scale as u8, policy) };
        }
    }
}

/// Two values as e4m3 codes, the first in the low byte. A NaN stays one, unlike in `fp8_pair`.
#[inline(always)]
pub fn exact_pair(low: f32, high: f32) -> u16 {
    convert::cvt_rn_satfinite_e4m3x2_f32(low, high)
}

/// Asks for a box of a tensor. The barrier counts its bytes.
///
/// # Safety
/// `to` has room for the box in shared memory, and nothing touches it until the barrier's phase has ended.
#[inline(always)]
pub unsafe fn ask_box(to: *mut Quad, map: *const TmaDescriptor, column: u32, row: u32, bar: *mut Barrier, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint \
                [%0], [%1, {%2, %3}], [%4], %5;",
            in("r") shared::cvta_generic_to_shared_u32(to as *const u8), in("l") map as u64, in("r") column,
            in("r") row, in("r") shared::cvta_generic_to_shared_u32(bar as *const u8), in("l") policy,
            clobber("memory"),
        )
    };
}

const _: () = assert!(size_of::<TmaDescriptor>() == 128);

/// The host rewrites the 128-byte descriptors in place between expert waves.
/// Kernel launch orders those writes for generic loads but does not acquire
/// them for the tensor-map proxy (PTX ISA, API synchronization). Call on the
/// issuing thread, before even prefetching the descriptor.
#[inline(always)]
pub fn acquire_map(map: &TmaDescriptor) {
    unsafe {
        ptx_asm!(
            "fence.proxy.tensormap::generic.acquire.sys [%0], 128;",
            in("l") map as *const TmaDescriptor as u64, clobber("memory"),
        )
    };
}

/// Asks for the line of a tensor map.
#[inline(always)]
pub fn hint_map(map: &TmaDescriptor) {
    unsafe { ptx_asm!("prefetch.tensormap [%0];", in("l") map as *const TmaDescriptor as u64, clobber("memory")) };
}

/// Waits for a phase of a barrier in shared memory.
///
/// # Safety
/// The barrier has been set up.
#[inline(always)]
pub unsafe fn wait_for(bar: *const Barrier, phase: u32) {
    while !unsafe { mbarrier_try_wait_parity(bar, phase) } {}
}

/// The usual policy, written out.
#[inline(always)]
pub fn evict_normal() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Four elements past L1, with a hint for L2.
#[inline(always)]
pub fn load4_cg(from: &Quad, policy: u64) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Quad as u64, in("l") policy,
        )
    };
    Quad(a, b, c, d)
}

/// The same, but it doesn't go through L1.
#[inline(always)]
pub fn load4_past_l1(from: &Quad, policy: u64) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Quad as u64, in("l") policy,
        )
    };
    Quad(a, b, c, d)
}

/// Starts to copy 16 bytes, without a hint.
///
/// # Safety
/// `to` is in shared memory, and nothing touches it until the group of copies has been waited for.
#[inline(always)]
pub unsafe fn copy4_plain(to: *mut Quad, from: &Quad) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global [%0], [%1], 16;",
            in("r") shared::cvta_generic_to_shared_u32(to as *const u8), in("l") from as *const Quad as u64,
            clobber("memory"),
        )
    };
}

/// Stores two floats into shared memory at once.
///
/// # Safety
/// `to` is in shared memory and a multiple of 8, and no other thread touches it before the next barrier.
#[inline(always)]
pub unsafe fn keep2(to: *mut [f32; 2], a: f32, b: f32) {
    unsafe {
        ptx_asm!(
            "st.shared.v2.f32 [%0], {%1, %2};",
            in("r") shared::cvta_generic_to_shared_u32(to as *const u8), in("f") a, in("f") b, clobber("memory"),
        )
    };
}

/// Orders what the thread has read and written before for all threads of the GPU.
#[inline(always)]
pub fn fence_gpu() {
    unsafe { ptx_asm!("fence.acq_rel.gpu;", clobber("memory")) };
}

/// Drops a line of L2 without writing it to memory. Its contents are gone.
///
/// # Safety
/// `line` is a multiple of 128 in a global buffer, and all that is read from it later is written first.
#[inline(always)]
pub unsafe fn discard(line: *mut Quad) {
    unsafe { ptx_asm!("discard.global.L2 [%0], 128;", in("l") line as u64, clobber("memory")) };
}

/// Sums of four floats.
#[inline(always)]
pub fn add4(a: Quad, b: Quad) -> Quad {
    let add = |a: u32, b: u32| (f32::from_bits(a) + f32::from_bits(b)).to_bits();
    Quad(add(a.0, b.0), add(a.1, b.1), add(a.2, b.2), add(a.3, b.3))
}

/// The ring has as many reservations.
pub const SLOTS: usize = 3;

/// A send buffer that has been reserved, `GpuRingDirectTxSlot` (include/ds41_gpu_direct_ring.hpp:832).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Reservation {
    pub send: u64,
    pub rank: u32,
    slot: u32,
    pub ok: u32,
    unused: u32,
    seq: u64,
}

/// Which rank goes on with a row. Each has as many rows after one another, `rows`. If the chunk is two prompts, the
/// second begins at `second_at`, and they have `first` and `second` rows for each rank. Or, with `turn` at least 0, the
/// ranks take the rows by turns, the first row being number `turn`. `w2_direct_mr_map_token`
/// (include/ds41_prefill_w2_direct_mr_plan.hpp:335).
#[derive(Clone, Copy)]
pub struct Split {
    pub rows: u32,
    pub second_at: u32,
    pub first: u32,
    pub second: u32,
    pub turn: i32,
}

impl Split {
    /// From a kernel's argument, which has the last one as an unsigned number.
    #[inline(always)]
    pub fn new(it: [u32; 5]) -> Self {
        Self { rows: it[0], second_at: it[1], first: it[2], second: it[3], turn: it[4] as i32 }
    }

    /// The rank, and the row among its rows.
    #[inline(always)]
    pub fn of(self, row: u32) -> (u32, u32) {
        if self.turn >= 0 {
            let turn = self.turn as u32;
            let at = turn + row;
            let rank = at % 4;
            return (rank, at / 4 - (turn + 3 - rank) / 4);
        }
        let (mut at, mut rows, mut before) = (row, self.rows, 0);
        if self.second_at > 0 {
            rows = self.first;
            if row >= self.second_at {
                at = row - self.second_at;
                rows = self.second;
                before = self.first;
            }
        }
        let rank = (at >= rows) as u32 + (at >= 2 * rows) as u32 + (at >= 3 * rows) as u32;
        (rank, before + at - rank * rows)
    }
}

/// Blocks of 32 among the 576 inner elements that a rank has of the second layer.
pub const INNER: usize = 18;

/// The scales of a column of the weights for chunk `chunk` (`0..CHUNKS`, each chunk = 18 blocks of 32 = 576 inner).
/// `CHUNKS == 1` is TP4 (576), `CHUNKS == 2` is TP2 (1152). The last word has only two scales.
#[inline(always)]
pub fn of_column_chunk<const CHUNKS: usize>(bytes: &[u8], offsets: &[u32], column: usize, chunk: usize) -> [u32; 5] {
    let it = if CHUNKS == 1 {
        RowScales::find::<INNER>(bytes, offsets, column)
    } else {
        RowScales::find::<{ 2 * INNER }>(bytes, offsets, column)
    };
    let mut all = [ONES; 5];
    if it.kind == BY_ONES {
        let bits = if chunk == 0 {
            it.bytes[it.at] as u32 | (it.bytes[it.at + 1] as u32) << 8 | (it.bytes[it.at + 2] as u32) << 16
        } else {
            (it.bytes[it.at + 2] as u32 >> 2)
                | (it.bytes[it.at + 3] as u32) << 6
                | (it.bytes[it.at + 4] as u32) << 14
        };
        crate::each!(K in [0 1 2 3 4] {
            all[K] = by_ones(it.base, bits >> (K * 4));
        });
    } else if it.kind == BY_TWOS {
        if chunk == 0 {
            crate::each!(K in [0 1 2 3 4] {
                all[K] = by_twos(it.base, it.bytes[it.at + K] as u32);
            });
        } else {
            crate::each!(K in [0 1 2 3] {
                let packed = (it.bytes[it.at + 4 + K] as u32 >> 4)
                    | ((it.bytes[it.at + 5 + K] as u32 & 0xF) << 4);
                all[K] = by_twos(it.base, packed);
            });
            all[4] = by_twos(it.base, it.bytes[it.at + 8] as u32 >> 4);
        }
    } else {
        let base = it.at + chunk * INNER;
        crate::each!(K in [0 1 2 3] {
            all[K] = word_at(it.bytes, base + K * 4);
        });
        all[4] = it.bytes[base + 16] as u32 | (it.bytes[base + 17] as u32) << 8;
    }
    all[4] = all[4] & 0xFFFF | ONES << 16;
    all
}

/// The scales of a column of the weights. The last word has only two.
#[inline(always)]
pub fn of_column(bytes: &[u8], offsets: &[u32], column: usize) -> [u32; 5] {
    of_column_chunk::<1>(bytes, offsets, column, 0)
}

/// All 36 scales of a TP2 (`inner = 1152`) W2 column packed into 9 exact `u32` words (zero tail!).
#[inline(always)]
pub fn of_column_1152(bytes: &[u8], offsets: &[u32], column: usize) -> [u32; 9] {
    let it = RowScales::find::<{ 2 * INNER }>(bytes, offsets, column);
    let mut all = [ONES; 9];
    if it.kind == BY_ONES {
        let lo = word_at(it.bytes, it.at);
        let hi = it.bytes[it.at + 4] as u32;
        crate::each!(K in [0 1 2 3 4 5 6 7] {
            all[K] = by_ones(it.base, lo >> (K * 4));
        });
        all[8] = by_ones(it.base, hi);
    } else if it.kind == BY_TWOS {
        crate::each!(K in [0 1 2 3 4 5 6 7 8] {
            all[K] = by_twos(it.base, it.bytes[it.at + K] as u32);
        });
    } else {
        crate::each!(K in [0 1 2 3 4 5 6 7 8] {
            all[K] = word_at(it.bytes, it.at + K * 4);
        });
    }
    all
}

/// The scales of a row of the codes for chunk `chunk` (`0..CHUNKS`).
#[inline(always)]
pub fn of_row_chunk<const CHUNKS: usize>(scales: &[u16], row: usize, chunk: usize) -> [u32; 5] {
    let start = (row * CHUNKS + chunk) * (INNER / 2);
    let its = &scales[start..start + INNER / 2];
    let mut all = [0u32; 5];
    crate::each!(K in [0 1 2 3] {
        all[K] = its[K * 2] as u32 | (its[K * 2 + 1] as u32) << 16;
    });
    all[4] = its[8] as u32 | ONES << 16;
    all
}

/// The scales of a row of the codes.
#[inline(always)]
pub fn of_row(scales: &[u16], row: usize) -> [u32; 5] {
    of_row_chunk::<1>(scales, row, 0)
}

/// All 36 scales of a TP2 (`inner = 1152`) intermediate activation row packed into 9 exact `u32` words.
#[inline(always)]
pub fn of_row_1152(scales: &[u16], row: usize) -> [u32; 9] {
    let start = row * INNER;
    let its = &scales[start..start + INNER];
    let mut all = [0u32; 9];
    crate::each!(K in [0 1 2 3 4 5 6 7 8] {
        all[K] = its[K * 2] as u32 | (its[K * 2 + 1] as u32) << 16;
    });
    all
}

/// Loads 16 bytes past L1, without a hint.
#[inline(always)]
pub fn load4_cg_plain(from: &Quad) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const Quad as u64,
        )
    };
    Quad(a, b, c, d)
}

/// Stores 16 bytes past L1, without a hint.
///
/// # Safety
/// `to` is a place in a global buffer that no other thread touches.
#[inline(always)]
pub unsafe fn store4_cg_plain(to: *mut Quad, value: Quad) {
    unsafe {
        ptx_asm!(
            "st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};",
            in("l") to as u64, in("r") value.0, in("r") value.1, in("r") value.2, in("r") value.3, clobber("memory"),
        )
    };
}
