//! The experts of a decode step, as ds41-fast's include/ds41_decode_moe_lpt.cuh runs them. The lines below are of that
//! file. An expert has two layers `w1` and `w3`, whose product under the gate becomes e4m3 codes, and a layer `w2` that
//! multiplies these.
//!
//! A task is a tile of one expert: 32 outputs of the first two layers (`up`), or 64 of the last (`down`). The blocks
//! take the tasks one after another, those of the experts with the most rows first. The weights are e2m1, four bits
//! each, with a scale for 32 of them. `pairs` has the results of the last layer, by row and pick; whoever completes a
//! tile of a row's six adds them up.
//!
//! `counts` has: [0] the tasks of `up` taken after the first of each block, [1] those of `down`, [2] the experts whose
//! first layers are done, [3] the blocks that have finished, [4] and [5] as `wire` says, [6] the blocks of `up` that
//! have finished, [7] whether `down` has failed, [16..400] the finished parts of each expert's first layers, and
//! [400..784] the list of those done.
//!
//! The sums go to the output, or with a `wire` right into the ring's send buffer, `one` in one piece and `two` in two
//! waves.

// A variant of a macro need not use all that the macro has.
#![allow(dead_code, unused_labels, unused_mut, unused_variables)]

use crate::ring::{Control, Slab, State};
use crate::span::Word;
use crate::tools::*;
use crate::wire::{Buffer, LOCAL, ONE, TWO, Waves, Wire, pause, place_in_waves};
use crate::{each, twins};
use cuda_device::atomic::{AtomicOrdering::*, BlockAtomicU32, DeviceAtomicU32};
use cuda_device::wmma::{ldmatrix_x2, ldmatrix_x4};
use cuda_device::{
    DisjointSlice, SharedArray, barrier, convert, cuda_module, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{HIDDEN, Quad, inverse};

/// An array for each expert.
pub type Each<'a, T> = &'a [&'a [T]];

/// A row of the inputs has as many times 16 bytes, and a row of an expert's first layers half as many.
const X_ROW: usize = HIDDEN / 16;
const W_ROW: usize = HIDDEN / 32;
/// Where `counts` has the finished parts of the experts, and the list of those whose first layers are done.
const PARTS_DONE: usize = 16;
const READY: usize = 400;
/// 32 blocks of the inner elements make a step of the first layers.
const STEPS: usize = HIDDEN / 32 / 32;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// 16 bytes to store at once.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Four(pub [u32; 4]);

/// Where a thread stands: in its block, its warp, and there in its group of four.
#[derive(Clone, Copy)]
pub struct Place {
    pub thread: usize,
    pub warp: usize,
    pub lane: usize,
    pub g: usize,
    pub t: usize,
}

impl Place {
    /// This thread's.
    #[inline(always)]
    pub fn here() -> Self {
        let thread = thread::threadIdx_x() as usize;
        let lane = thread % 32;
        Self { thread, warp: thread / 32, lane, g: lane / 4, t: lane % 4 }
    }
}

/// A task: `count` pairs of an expert, which begin at `from`, and which part of its outputs. The expert is number `at`
/// of those that have rows.
#[derive(Clone, Copy)]
pub struct Tile {
    pub from: usize,
    pub count: usize,
    pub at: usize,
    pub expert: usize,
    pub part: usize,
}

/// What `up` reads.
#[derive(Clone, Copy)]
pub struct Up<'a> {
    pub x: &'a [u128],
    pub x_scale: &'a [u128],
    pub rows: &'a [u32],
    pub shares: &'a [f32],
    pub w1: Each<'a, u128>,
    pub s1: Each<'a, u8>,
    pub o1: Each<'a, u32>,
    pub w3: Each<'a, u128>,
    pub s3: Each<'a, u8>,
    pub o3: Each<'a, u32>,
    pub inner: usize,
}

/// What `down` reads.
#[derive(Clone, Copy)]
pub struct Down<'a> {
    pub codes: &'a [u128],
    pub scales: &'a [u8],
    pub rows: &'a [u32],
    pub slots: &'a [u8],
    pub w: Each<'a, u128>,
    pub s: Each<'a, u8>,
    pub o: Each<'a, u32>,
    pub described: bool,
    pub shared: &'a [u128],
    pub width: usize,
    /// The pair that `codes` and `scales` begin with.
    pub first: usize,
}

/// An expert's array, or an empty one if there are none.
#[inline(always)]
pub fn array_of<'a, T>(all: Each<'a, T>, expert: usize) -> &'a [T] {
    if all.len() > 0 { all[expert] } else { &[] }
}

/// Four bytes at any address.
#[inline(always)]
pub fn four(bytes: &[u8], at: usize) -> u32 {
    assert!(at + 4 <= bytes.len());
    // SAFETY: checked above.
    let byte = |i: usize| unsafe { *bytes.get_unchecked(at + i) } as u32;
    byte(0) | byte(1) << 8 | byte(2) << 16 | byte(3) << 24
}

/// `N` numbers of a wider type within bytes, which have to be aligned for it.
#[inline(always)]
pub fn wide<T, const N: usize>(bytes: &[u8], at: usize) -> &[T; N] {
    assert!(at + size_of::<[T; N]>() <= bytes.len() && (bytes.as_ptr() as usize + at) % align_of::<T>() == 0);
    // SAFETY: checked above.
    unsafe { &*(bytes.as_ptr().add(at) as *const [T; N]) }
}

/// Four scales, each `base` or one more, by the low four bits. `base` has the least scale in each byte.
#[inline(always)]
pub fn by_ones(base: u32, bits: u32) -> u32 {
    base.wrapping_add((bits & 15).wrapping_mul(0x0020_4081) & 0x0101_0101)
}

/// Four scales, each `base` and up to three more, by the low eight bits.
#[inline(always)]
pub fn by_twos(base: u32, bits: u32) -> u32 {
    base.wrapping_add((bits & 3) | (bits & 0x0C) << 6 | (bits & 0x30) << 12 | (bits & 0xC0) << 18)
}

/// A row of 160 scales for `w1` or `w3`. Without `offsets` it has a byte for each. Else it begins with how it is
/// packed: 1 for a least scale and a bit for each, 2 for a least scale and two bits for each, or plain bytes.
#[derive(Clone, Copy)]
pub struct Packed<'a> {
    bytes: &'a [u8],
    at: usize,
    kind: u32,
    base: u32,
    ones: [u32; 5],
    twos: [u32; 2],
}

const NONE: u32 = 254;
const PLAIN: u32 = 255;

impl<'a> Packed<'a> {
    /// For a thread without a row.
    #[inline(always)]
    pub fn none() -> Self {
        Self { bytes: &[], at: 0, kind: NONE, base: 0, ones: [0; 5], twos: [0; 2] }
    }

    /// A row, with what its first step needs.
    #[inline(always)]
    pub fn row(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        let mut it = Self { bytes, ..Self::none() };
        if offsets.len() == 0 {
            (it.at, it.kind) = (row * W_ROW, PLAIN);
            return it;
        }
        it.at = offsets[row] as usize;
        it.kind = bytes[it.at] as u32;
        if it.kind == 1 {
            it.base = bytes[it.at + 1] as u32 * 0x0101_0101;
            each!(K in [0 1 2 3 4] {
                it.ones[K] = four(bytes, it.at + 2 + K * 4);
            });
        } else if it.kind == 2 {
            it.base = bytes[it.at + 1] as u32 * 0x0101_0101;
            it.fetch(0);
        }
        it
    }

    /// A row of which nothing is loaded ahead: for `read`.
    #[inline(always)]
    pub fn begin(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        let mut it = Self { bytes, at: row * W_ROW, kind: PLAIN, ..Self::none() };
        if offsets.len() > 0 {
            it.at = offsets[row] as usize;
            it.kind = bytes[it.at] as u32;
            if it.kind == 1 || it.kind == 2 {
                it.base = bytes[it.at + 1] as u32 * 0x0101_0101;
            }
        }
        it
    }

    /// Four scales from number `k` on, a multiple of 4: `read_4sc_hoisted` (ds41_decode_moe_opt.cuh:205).
    #[inline(always)]
    pub fn read(&self, k: usize) -> u32 {
        if self.kind == PLAIN {
            if (self.bytes.as_ptr() as usize + self.at) % 4 == 0 {
                wide::<u32, 1>(self.bytes, self.at + k)[0]
            } else {
                four(self.bytes, self.at + k)
            }
        } else if self.kind == 1 {
            by_ones(self.base, self.bytes[self.at + 2 + k / 8] as u32 >> (k % 8))
        } else if self.kind == 2 {
            by_twos(self.base, self.bytes[self.at + 2 + k / 4] as u32)
        } else {
            four(self.bytes, self.at + 1 + k)
        }
    }

    /// Loads what a step needs, if the row has two bits for each.
    #[inline(always)]
    pub fn fetch(&mut self, step: usize) {
        if self.kind == 2 {
            self.twos = [four(self.bytes, self.at + 2 + step * 8), four(self.bytes, self.at + 6 + step * 8)];
        }
    }

    /// Four scales: number `q` of a step's eight.
    #[inline(always)]
    pub fn get(&self, step: usize, q: usize) -> u32 {
        let at = step * 32 + q * 4;
        if self.kind == NONE {
            ONES
        } else if self.kind == 1 {
            let mut bits = self.ones[4];
            each!(K in [0 1 2 3] {
                if step == K {
                    bits = self.ones[K];
                }
            });
            by_ones(self.base, bits >> (q * 4))
        } else if self.kind == 2 {
            by_twos(self.base, if q < 4 { self.twos[0] >> (q * 8) } else { self.twos[1] >> ((q - 4) * 8) })
        } else if self.kind == PLAIN {
            if (self.bytes.as_ptr() as usize + self.at) % 4 == 0 {
                wide::<u32, 1>(self.bytes, self.at + at)[0]
            } else {
                four(self.bytes, self.at + at)
            }
        } else {
            four(self.bytes, self.at + 1 + at)
        }
    }
}

/// The scales of a row of `w2`, 18 or 16 of them, filled up with ones. With `described` an offset may itself describe
/// the row: a least scale and 18 bits. `decode_row_scales_k_fast` (:672).
#[inline(always)]
pub fn row_scales<const COUNT: usize>(bytes: &[u8], offsets: &[u32], described: bool, row: usize) -> [u32; 5] {
    let rest =
        |at: usize| if COUNT == 18 { bytes[at] as u32 | (bytes[at + 1] as u32) << 8 | 0x7F7F_0000 } else { ONES };
    let plain =
        |at: usize| [four(bytes, at), four(bytes, at + 4), four(bytes, at + 8), four(bytes, at + 12), rest(at + 16)];
    if offsets.len() == 0 {
        let at = row * COUNT;
        let address = bytes.as_ptr() as usize + at;
        if address % 4 == 0 {
            let it = wide::<u32, 4>(bytes, at);
            let last = if COUNT == 18 { wide::<u16, 1>(bytes, at + 16)[0] as u32 | 0x7F7F_0000 } else { ONES };
            return [it[0], it[1], it[2], it[3], last];
        }
        if COUNT == 18 && address % 4 == 2 {
            return shifted(wide::<u16, 1>(bytes, at)[0], *wide::<u32, 4>(bytes, at + 2));
        }
        return plain(at);
    }
    let mut offset = offsets[row];
    if COUNT == 18 && described {
        if offset >> 31 == 0 {
            let base = (offset >> 18).wrapping_mul(0x0101_0101);
            return [
                by_ones(base, offset),
                by_ones(base, offset >> 4),
                by_ones(base, offset >> 8),
                by_ones(base, offset >> 12),
                0x7F7F_0000 | by_ones(base, offset >> 16 & 3) & 0xFFFF,
            ];
        }
        offset &= !(1 << 31);
    }
    let at = offset as usize;
    let kind = bytes[at];
    if kind == 1 {
        let least = bytes[at + 1] as u32;
        let base = least * 0x0101_0101;
        let (a, b) = (bytes[at + 2] as u32, bytes[at + 3] as u32);
        let mut last = ONES;
        if COUNT == 18 {
            let c = bytes[at + 4] as u32;
            last = (least + (c & 1)) | (least + (c >> 1 & 1)) << 8 | 0x7F7F_0000;
        }
        [by_ones(base, a), by_ones(base, a >> 4), by_ones(base, b), by_ones(base, b >> 4), last]
    } else if kind == 2 {
        let least = bytes[at + 1] as u32;
        let base = least * 0x0101_0101;
        let mut last = ONES;
        if COUNT == 18 {
            let c = bytes[at + 6] as u32;
            last = (least + (c & 3)) | (least + (c >> 2 & 3)) << 8 | 0x7F7F_0000;
        }
        [
            by_twos(base, bytes[at + 2] as u32),
            by_twos(base, bytes[at + 3] as u32),
            by_twos(base, bytes[at + 4] as u32),
            by_twos(base, bytes[at + 5] as u32),
            last,
        ]
    } else {
        plain(at + 1)
    }
}

/// 18 bytes from two and 16, as four words and what fills up the fifth.
#[inline(always)]
pub fn shifted(first: u16, rest: [u32; 4]) -> [u32; 5] {
    let [a, b, c, d] = rest;
    [first as u32 | a << 16, a >> 16 | b << 16, b >> 16 | c << 16, c >> 16 | d << 16, d >> 16 | 0x7F7F_0000]
}

/// The scales of a row of codes that another block wrote. Rows of 18 begin at an even address.
/// `load_act_scale_row_k` (:771).
#[inline(always)]
pub fn code_scales<const COUNT: usize>(bytes: &[u8], row: usize) -> [u32; 5] {
    let at = row * COUNT;
    if COUNT == 16 || (bytes.as_ptr() as usize + at) % 4 == 0 {
        let it = wide::<u32, 4>(bytes, at);
        let last = if COUNT == 18 { half_cg(&wide::<u16, 1>(bytes, at + 16)[0]) as u32 | 0x7F7F_0000 } else { ONES };
        [word_cg(&it[0]), word_cg(&it[1]), word_cg(&it[2]), word_cg(&it[3]), last]
    } else {
        let first = half_cg(&wide::<u16, 1>(bytes, at)[0]);
        let it = wide::<u32, 4>(bytes, at + 2);
        shifted(first, [word_cg(&it[0]), word_cg(&it[1]), word_cg(&it[2]), word_cg(&it[3])])
    }
}

/// Eight codes of four bits: a group's two bytes from each half of the 16 at `from`.
///
/// # Safety
/// `from` has 16 bytes of shared memory.
#[inline(always)]
pub unsafe fn eight(from: *const u32, t: usize) -> [u32; 2] {
    let from = from as *const u16;
    spread(unsafe { *from.add(t) as u32 | (*from.add(4 + t) as u32) << 16 })
}

/// The gate's and the other layer's results as bf16, through the gated unit, times the expert's share for the row.
/// `exact1214_swiglu_rw` (ds41_decode_moe_opt.cuh:187).
#[inline(always)]
pub fn gated(gate: f32, up: f32, share: f32) -> f32 {
    let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
    let gate = round(gate).min(10.0);
    let up = round(up).min(10.0).max(-10.0);
    round(share * (gate / (1.0 + (-gate).exp()) * up))
}

/// How many experts come before one with `rows` rows: by group, those with at least 8, 4 to 7, 2 or 3, and 1 row, and
/// in a group by number.
#[derive(Clone, Copy)]
pub struct Groups {
    eight: u32,
    four: u32,
    two: u32,
    any: u32,
}

impl Groups {
    /// Of the experts whose rows the lanes have.
    #[inline(always)]
    pub fn of(rows: i32) -> Self {
        Self {
            eight: warp::ballot(rows >= 8),
            four: warp::ballot(rows >= 4),
            two: warp::ballot(rows >= 2),
            any: warp::ballot(rows > 0),
        }
    }

    /// How many come before, of a group those in `earlier`.
    #[inline(always)]
    pub fn before(self, rows: i32, earlier: u32) -> u32 {
        let Self { eight, four, two, any } = self;
        let which = if rows >= 8 {
            eight & earlier
        } else if rows >= 4 {
            eight | four & earlier
        } else if rows >= 2 {
            four | two & earlier
        } else {
            two | any & earlier
        };
        which.count_ones()
    }
}

/// Puts up to 64 experts into `ORDER`. Returns how many have rows. `build_c1_lpt_order_counted` (:1033).
macro_rules! order_few {
    ($starts:ident, $active:ident, $thread:ident) => {{
        if $thread < 32 {
            let lane = $thread;
            let rows_of = |expert: usize| {
                if expert < $active { $starts[expert + 1].wrapping_sub($starts[expert]) as i32 } else { 0 }
            };
            let earlier = (1u32 << lane) - 1;
            let rows = rows_of(lane);
            let low = Groups::of(rows);
            let mut rank = low.before(rows, earlier);
            let mut live = low.any.count_ones();
            if $active > 32 {
                let more = rows_of(lane + 32);
                let high = Groups::of(more);
                rank += high.before(rows, 0);
                live += high.any.count_ones();
                let its = low.before(more, u32::MAX) + high.before(more, earlier);
                if more > 0 {
                    unsafe { ORDER[its as usize] = (lane + 32) as u16 };
                }
            }
            if rows > 0 {
                unsafe { ORDER[rank as usize] = lane as u16 };
            }
            if lane == 0 {
                unsafe { ROOM[0] = live };
            }
        }
        thread::sync_threads();
        unsafe { ROOM[0] }
    }};
}

/// Puts up to 384 experts into `ORDER`. Returns how many have rows. `build_lpt_order_smem_128t` (:886).
macro_rules! order_many {
    ($starts:ident, $active:ident, $thread:ident) => {{
        static mut LOW: SharedArray<u32, 4> = SharedArray::UNINIT;
        static mut HIGH: SharedArray<u32, 4> = SharedArray::UNINIT;
        let (warp, lane) = ($thread / 32, $thread % 32);
        let mut at = $thread;
        while at <= $active {
            unsafe { ROOM[at] = $starts[at] };
            at += 128;
        }
        thread::sync_threads();
        // Two of the four groups' counts in a word.
        let mut group = [4u32; 3];
        let (mut own_low, mut own_high) = (0u32, 0u32);
        each!(K in [0 1 2] {
            let expert = $thread * 3 + K;
            if expert < $active {
                let rows = unsafe { ROOM[expert + 1].wrapping_sub(ROOM[expert]) } as i32;
                if rows > 0 {
                    group[K] = if rows >= 8 { 0 } else if rows >= 4 { 1 } else if rows >= 2 { 2 } else { 3 };
                    if group[K] < 2 {
                        own_low += 1 << (group[K] * 16);
                    } else {
                        own_high += 1 << (group[K] * 16 - 32);
                    }
                }
            }
        });
        let (mut low, mut high) = (own_low, own_high);
        each!(FAR in [1 2 4 8 16] {
            let (l, h) = (warp::shuffle_up(low, FAR as u32), warp::shuffle_up(high, FAR as u32));
            if lane >= FAR {
                low += l;
                high += h;
            }
        });
        if lane == 31 {
            unsafe {
                LOW[warp] = low;
                HIGH[warp] = high;
            }
        }
        thread::sync_threads();
        let (mut low_before, mut high_before) = (0u32, 0u32);
        let (mut low_all, mut high_all) = (0u32, 0u32);
        each!(W in [0 1 2 3] {
            let (l, h) = unsafe { (LOW[W], HIGH[W]) };
            if W < warp {
                low_before += l;
                high_before += h;
            }
            low_all += l;
            high_all += h;
        });
        let first_two = (low_all & 0xFFFF) + (low_all >> 16);
        let mut next_low = low_before + low - own_low + (low_all << 16);
        let mut next_high =
            high_before + high - own_high + first_two + ((first_two + (high_all & 0xFFFF)) << 16);
        each!(K in [0 1 2] {
            if group[K] < 4 {
                let shift = group[K] % 2 * 16;
                let to = if group[K] < 2 { next_low >> shift } else { next_high >> shift } & 0xFFFF;
                if group[K] < 2 {
                    next_low += 1 << shift;
                } else {
                    next_high += 1 << shift;
                }
                unsafe { ORDER[to as usize] = ($thread * 3 + K) as u16 };
            }
        });
        thread::sync_threads();
        first_two + (high_all & 0xFFFF) + (high_all >> 16)
    }};
}

/// Runs one task of `up`: `run_w1w3_tile_hybrid` (:1154). A step has 32 blocks of the inner elements. `whole` takes
/// `$rows` rows at a time and first all of `w1`, then all of `w3`. `halves` is the same for 16 rows of which only half
/// a step fits. `turns` takes the two layers by turns, for up to eight rows.
macro_rules! up_tile {
    (
        $way:ident $rows:tt at $w_at:literal, $it:ident, $tile:ident, $codes:ident, $scales:ident, $place:ident,
        $first:ident, $last:ident, $begin:ident
    ) => {{
        let Place { thread, warp, lane, g, t } = $place;
        let Tile { from, count, expert, part, .. } = $tile;
        let (w1, w3) = ($it.w1[expert], $it.w3[expert]);
        let left = part * 32 + warp * 8;
        let mut held = [[0u32; 4]; 8];
        // The warp's eight rows of weights for a step. They are in registers until the step before is done.
        macro_rules! ask {
            ($w:ident, $step:expr, $policy:expr) => {
                let at = left * W_ROW + ($step) * 32 + lane;
                each!(R in [0 1 2 3 4 5 6 7] {
                    held[R] = load_16_past_l1(&$w[at + R * W_ROW], $policy);
                });
            };
        }
        macro_rules! keep {
            () => {
                each!(R in [0 1 2 3 4 5 6 7] {
                    let to = $w_at + ((warp * 8 + R) * 32 + (lane ^ R)) * 4;
                    unsafe { *(&raw mut ROOM[to] as *mut Four) = Four(held[R]) };
                });
            };
        }
        let policy = |done: usize| if done + $rows >= count { $first } else { $last };
        ask!(w1, 0, policy(0));
        let mut packed = Packed::none();
        if t == 0 {
            packed = Packed::row($it.s1[expert], array_of($it.o1, expert), left + g);
        } else if t == 1 {
            packed = Packed::row($it.s3[expert], array_of($it.o3, expert), left + g);
        }
        let mut done = 0usize;
        while done < count {
            let some = (count - done).min($rows);
            if done > 0 {
                ask!(w1, 0, policy(done));
                packed.fetch(0);
            }
            up_tile!(@rows $way $rows, $it, from + done, some, thread);
            // Loads a part of the inputs, of `$wide` times 16 bytes, and with the first part of a step its scales.
            macro_rules! load {
                ($step:expr, $half:expr, $wide:literal) => {
                    let mut at = thread;
                    while at < some * $wide {
                        let (row, k) = (at / $wide, at % $wide);
                        let x = &$it.x[unsafe { ROWS[row] } as usize * X_ROW + ($step) * 64 + $half * 32 + k];
                        unsafe { *(&raw mut ROOM[(row * $wide + (k ^ row % 8)) * 4] as *mut Four) = Four(words(*x)) };
                        at += 128;
                    }
                    if $half == 0 && thread < some {
                        let at = unsafe { ROWS[thread] } as usize * (X_ROW / 32) + ($step) * 2;
                        each!(K in [0 1] {
                            let scales = words($it.x_scale[at + K]);
                            each!(J in [0 1 2 3] {
                                unsafe { X_SCALES[thread * 8 + K * 4 + J] = scales[J] };
                            });
                        });
                    }
                };
            }
            // Adds a part of a step's products. `$of` is 0 for `w1` and 1 for `w3`.
            macro_rules! multiply {
                ($sums:ident, $of:literal, $step:expr, $half:expr, $wide:literal, $q:expr) => {
                    let q: usize = $half * 4 + $q;
                    let mine = if t == $of { packed.get($step, q) } else { ONES };
                    let of_w = warp::shuffle(mine, (g * 4 + $of) as u32);
                    let (row, of_x) = up_tile!(@row $way $rows, lane, g, t, some);
                    let of_x = unsafe { X_SCALES[of_x * 8 + q] };
                    each!(B in [0 1 2 3] {
                        let at = $w_at + ((warp * 8 + g) * 32 + ((q * 4 + B) ^ g)) * 4;
                        let two = unsafe { eight(&raw const ROOM[at], t) };
                        let k = ($q * 4 + B) * 2;
                        unsafe {
                            let x = up_tile!(@load $way, row * $wide, k, row % 8, lane);
                            $sums = mma_mixed($sums, x, two, [of_x, of_w], B as u16);
                        }
                    });
                };
            }
            let (mut gate, mut up) = ([0.0f32; 4], [0.0f32; 4]);
            up_tile!(@steps $way, gate, up, w1, w3, packed, t, policy(done), $begin);
            thread::sync_threads();

            let share = |row: usize| unsafe { SHARES[row] };
            let column = warp * 8 + t * 2;
            each!(HALF in [0 1] {
                if HALF * 8 < $rows && g + HALF * 8 < some {
                    let (row, share) = (g + HALF * 8, share(g + HALF * 8));
                    unsafe {
                        ROOM[row * 36 + column] = gated(gate[HALF * 2], up[HALF * 2], share).to_bits();
                        ROOM[row * 36 + column + 1] = gated(gate[HALF * 2 + 1], up[HALF * 2 + 1], share).to_bits();
                    }
                }
            });
            thread::sync_threads();

            // A warp writes 32 results of a row, as codes with a scale.
            let mut row = warp;
            while row < some {
                let value = f32::from_bits(unsafe { ROOM[row * 36 + lane] });
                let size = value.abs().to_bits();
                let most = warp::redux_sync_max_u32(u32::MAX, if size > 0x7F80_0000 { 0 } else { size });
                let scale = scale_for(f32::from_bits(most));
                let to = (from + done + row) * $it.inner + part * 32;
                assert!(to + 32 <= $codes.len() && to / 32 < $scales.len());
                store_byte(unsafe { $codes.get_unchecked_mut(to + lane) }, code(value * inverse(scale)), $last);
                if lane == 0 {
                    store_byte(unsafe { $scales.get_unchecked_mut(to / 32) }, scale, $last);
                }
                row += 4;
            }
            done += $rows;
            if done < count {
                thread::sync_threads();
            }
        }
    }};
    // Notes the inputs' rows. Rows past the end count as zeros.
    (@rows $way:ident $rows:tt, $it:ident, $from:expr, $some:ident, $thread:ident) => {
        if $thread < $rows && $thread < $some {
            unsafe {
                ROWS[$thread] = $it.rows[$from + $thread];
                SHARES[$thread] = $it.shares[$from + $thread];
            }
        }
        up_tile!(@pad $way $rows, $some, $thread);
        thread::sync_threads();
    };
    (@pad turns $rows:tt, $some:ident, $thread:ident) => {};
    (@pad whole $rows:tt, $some:ident, $thread:ident) => { up_tile!(@zeros $rows, 64, $some, $thread) };
    (@pad halves $rows:tt, $some:ident, $thread:ident) => { up_tile!(@zeros $rows, 32, $some, $thread) };
    (@zeros $rows:tt, $wide:literal, $some:ident, $thread:ident) => {
        let mut at = $some * $wide + $thread;
        while at < $rows * $wide {
            unsafe { *(&raw mut ROOM[at * 4] as *mut Four) = Four([0; 4]) };
            at += 128;
        }
        if $thread >= $some && $thread < $rows {
            each!(Q in [0 1 2 3 4 5 6 7] {
                unsafe { X_SCALES[$thread * 8 + Q] = ONES };
            });
        }
    };
    // A lane's row for the tensor cores, and the row whose scale it gives. With `turns` a row past the end is the
    // first.
    (@row turns $rows:tt, $lane:ident, $g:ident, $t:ident, $some:ident) => {
        (if $lane % 8 >= $some { 0 } else { $lane % 8 }, if $g >= $some { 0 } else { $g })
    };
    (@row $way:ident 8, $lane:ident, $g:ident, $t:ident, $some:ident) => {
        ($lane % 8, $g)
    };
    (@row $way:ident 16, $lane:ident, $g:ident, $t:ident, $some:ident) => {
        ($lane % 16, if $t % 2 == 1 { $g + 8 } else { $g })
    };
    (@load turns, $row:expr, $k:ident, $turn:expr, $lane:ident) => {{
        let [a, b] = ldmatrix_x2(&raw const ROOM[($row + (($k + $lane / 8 % 2) ^ $turn)) * 4]);
        [a, a, b, b]
    }};
    (@load $way:ident, $row:expr, $k:ident, $turn:expr, $lane:ident) => {
        ldmatrix_x4(&raw const ROOM[($row + (($k + $lane / 16) ^ $turn)) * 4])
    };
    (@steps turns, $gate:ident, $up:ident, $w1:ident, $w3:ident, $packed:ident, $t:ident, $policy:expr,
        $begin:ident) => {
        load!(0, 0, 64);
        keep!();
        thread::sync_threads();
        let mut step = 0usize;
        while step < STEPS {
            $begin(step);
            ask!($w3, step, $policy);
            let mut q = 0usize;
            while q < 8 {
                multiply!($gate, 0, step, 0, 64, q);
                q += 1;
            }
            warp::sync_mask(u32::MAX);
            keep!();
            warp::sync_mask(u32::MAX);
            if step + 1 < STEPS {
                if $t == 0 {
                    $packed.fetch(step + 1);
                }
                ask!($w1, step + 1, $policy);
            }
            let mut q = 0usize;
            while q < 8 {
                multiply!($up, 1, step, 0, 64, q);
                q += 1;
            }
            if step + 1 < STEPS {
                thread::sync_threads();
                if $t == 1 {
                    $packed.fetch(step + 1);
                }
                keep!();
                load!(step + 1, 0, 64);
                thread::sync_threads();
            }
            step += 1;
        }
    };
    (@steps $way:ident, $gate:ident, $up:ident, $w1:ident, $w3:ident, $packed:ident, $t:ident, $policy:expr,
        $begin:ident) => {
        up_tile!(@load_step $way, 0);
        keep!();
        thread::sync_threads();
        let mut step = 0usize;
        while step < STEPS {
            $begin(step);
            let more = step + 1 < STEPS;
            if more {
                ask!($w1, step + 1, $policy);
            } else {
                ask!($w3, 0, $policy);
            }
            up_tile!(@multiply_step $way, $gate, 0, step);
            thread::sync_threads();
            if more && $t == 0 {
                $packed.fetch(step + 1);
            }
            keep!();
            up_tile!(@load_step $way, if more { step + 1 } else { 0 });
            thread::sync_threads();
            step += 1;
        }
        let mut step = 0usize;
        while step < STEPS {
            let more = step + 1 < STEPS;
            if more {
                ask!($w3, step + 1, $policy);
            }
            up_tile!(@multiply_step $way, $up, 1, step);
            if more {
                thread::sync_threads();
                if $t == 1 {
                    $packed.fetch(step + 1);
                }
                keep!();
                up_tile!(@load_step $way, step + 1);
                thread::sync_threads();
            }
            step += 1;
        }
    };
    (@load_step whole, $step:expr) => { load!($step, 0, 64); };
    (@load_step halves, $step:expr) => { load!($step, 0, 32); };
    (@multiply_step whole, $sums:ident, $of:literal, $step:ident) => {
        let mut q = 0usize;
        while q < 8 {
            multiply!($sums, $of, $step, 0, 64, q);
            q += 1;
        }
    };
    (@multiply_step halves, $sums:ident, $of:literal, $step:ident) => {
        each!(Q in [0 1 2 3] {
            multiply!($sums, $of, $step, 0, 32, Q);
        });
        thread::sync_threads();
        load!($step, 1, 32);
        thread::sync_threads();
        each!(Q in [0 1 2 3] {
            multiply!($sums, $of, $step, 1, 32, Q);
        });
    };
}

/// The shared memory of the kernels here. `$most` rows at a time are the most that `down` takes, or 16.
macro_rules! rooms {
    ($words:literal words, $most:literal rows) => {
        static mut ROOM: SharedArray<u32, $words, 16> = SharedArray::UNINIT;
        static mut X_SCALES: SharedArray<u32, { if $most * 5 > 128 { $most * 5 } else { 128 } }> = SharedArray::UNINIT;
        static mut ORDER: SharedArray<u16, EXPERTS> = SharedArray::UNINIT;
        static mut ROWS: SharedArray<u32, $most> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
    };
}

/// One block prepares the ring for the results of `down`, if they go there. `begin_lpt_direct_mr` (:2543).
macro_rules! begin {
    ($wire:ident, $counts:ident, $thread:ident) => {
        if $wire.mode != LOCAL {
            if $thread == 0 {
                unsafe { TASK[0] = $counts[4].swap(1, Relaxed) };
            }
            thread::sync_threads();
            if unsafe { TASK[0] } == 0 {
                if $thread < 32 {
                    $wire.begin($counts, HIDDEN);
                }
                thread::sync_threads();
            }
        }
    };
}

/// `rt_moe_decode_w1w3_lpt_kernel` (:2706): the first two layers of all experts of a decode step. `mode` says how
/// the sums will go to the ring.
macro_rules! up {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, at least $blocks:literal, $words:literal words,
        $order:ident, |$count:ident| $small:expr,
        $ways:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: the blocks go round with their tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 32 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u128], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, inner: u32, count: &[u32],
                counts: &[DeviceAtomicU32], mode: u32, control: &[Control], ring: &[State],
                waves: &[Waves], slab: &[Word<u8>], op: u32, flags: u32, sent: u32, split: u32,
            ) {
                rooms!($words words, 16 rows);
                static mut SHARES: SharedArray<f32, 16> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (first, last) = (evict_first(), evict_last());
                wait_for_kernel(EARLY);
                let experts = count[0] as usize;
                if experts as i32 <= 0 {
                    start_next_kernel(EARLY);
                    return;
                }
                let place = Place::here();
                let thread = place.thread;
                let (sent, split) = (sent as usize, split as usize);
                let wire = Wire { mode, control, state: ring, waves, slab: Slab(slab), op, flags, rows: sent, split };
                begin!(wire, counts, thread);
                let _ = $order!(starts, experts, thread);
                let it = Up { x, x_scale, rows, shares, w1, s1, o1, w3, s3, o3, inner: inner as usize };
                let parts = it.inner / 32;
                let mut task = thread::blockIdx_x() as usize;
                while task < experts * parts {
                    let at = unsafe { ORDER[task / parts] } as usize;
                    let from = starts[at] as usize;
                    let count = starts[at + 1] as usize - from;
                    let tile = Tile { from, count, at, expert: active[at] as usize, part: task % parts };
                    let $count = count;
                    let mut nothing = |_: usize| {};
                    if $small {
                        up!(@small $ways, it, tile, codes, scales, place, first, last, nothing);
                    } else {
                        up!(@large $ways, it, tile, codes, scales, place, first, last, nothing);
                    }
                    thread::sync_threads();
                    if thread == 0 {
                        unsafe { TASK[0] = thread::gridDim_x() + counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    task = unsafe { TASK[0] } as usize;
                }
                start_next_kernel(EARLY);
            }
        }
    };
    (@small [$way:ident $rows:tt at $w:literal, $($rest:tt)*], $($args:tt)*) => {
        up_tile!($way $rows at $w, $($args)*)
    };
    (@large [$way:ident $rows:tt at $w:literal, none], $($args:tt)*) => {};
    (@large [$a:ident $b:tt at $c:tt, $way:ident $rows:tt at $w:literal], $($args:tt)*) => {
        up_tile!($way $rows at $w, $($args)*)
    };
}
twins!(
    up!(up_16 | up_16_early, at least 3, 6144 words, order_many, |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048])
);
twins!(up!(up_full | up_full_early, at least 2, 8192 words, order_many, |rows| true, [whole 16 at 4096, none]));
twins!(up!(up_8 | up_8_early, at least 3, 6144 words, order_few, |rows| true, [turns 8 at 2048, none]));
twins!(
    up!(up_mixed | up_mixed_early, at least 3, 6144 words, order_many, |rows| rows <= 8,
        [turns 8 at 2048, halves 16 at 2048])
);

/// `rt_moe_decode_w1w3_lpt_redasync_kernel` (:3077): the same for a `down_early` that runs at the same time. It counts
/// the finished parts of each expert, and lets the next kernel start in the third step of a block's first task.
macro_rules! up_early {
    ($name:ident, $order:ident, up to $most:literal, |$count:ident| $small:expr, $ways:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[programmatic_dependent_launch]
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 3)]
            // Any grid: the blocks go round with their tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 32 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u128], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, inner: u32, count: &[u32],
                counts: &[DeviceAtomicU32], mode: u32, control: &[Control], ring: &[State],
                waves: &[Waves], slab: &[Word<u8>], op: u32, flags: u32, sent: u32, split: u32,
            ) {
                rooms!(6144 words, 16 rows);
                static mut SHARES: SharedArray<f32, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (first, last) = (evict_first(), evict_last());
                wait_for_kernel(true);
                let place = Place::here();
                let thread = place.thread;
                let (sent, split) = (sent as usize, split as usize);
                let wire = Wire { mode, control, state: ring, waves, slab: Slab(slab), op, flags, rows: sent, split };
                begin!(wire, counts, thread);
                let experts = (count[0] as i32).max(0).min($most) as usize;
                let live = if experts > 0 { $order!(starts, experts, thread) as usize } else { 0 };
                let it = Up { x, x_scale, rows, shares, w1, s1, o1, w3, s3, o3, inner: inner as usize };
                let parts = it.inner / 32;
                let mut started = false;
                let mut task = thread::blockIdx_x() as usize;
                while task < live * parts {
                    let at = unsafe { ORDER[task / parts] } as usize;
                    let from = starts[at] as usize;
                    let count = starts[at + 1] as usize - from;
                    let tile = Tile { from, count, at, expert: active[at] as usize, part: task % parts };
                    let $count = count;
                    let mut start = |step: usize| {
                        if step == 2 && !started {
                            start_next_kernel(true);
                            started = true;
                        }
                    };
                    if $small {
                        up!(@small $ways, it, tile, codes, scales, place, first, last, start);
                    } else {
                        up!(@large $ways, it, tile, codes, scales, place, first, last, start);
                    }
                    thread::sync_threads();
                    if thread == 0 {
                        count_later(&counts[PARTS_DONE + at]);
                        unsafe { TASK[0] = thread::gridDim_x() + counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    task = unsafe { TASK[0] } as usize;
                }
                if !started {
                    start_next_kernel(true);
                }
                thread::sync_threads();
                if thread == 0 && counts[6].fetch_add(1, AcqRel) + 1 == thread::gridDim_x() {
                    counts[0].store(0, Relaxed);
                    if mode != LOCAL {
                        counts[4].store(0, Relaxed);
                    }
                    counts[6].store(0, Relaxed);
                }
            }
        }
    };
}
up_early!(up_early_8, order_few, up to 48, |rows| true, [turns 8 at 2048, none]);
up_early!(up_early, order_many, up to 384, |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048]);

/// Runs one task of `down`, 64 columns in two halves, for up to `$most` rows at a time: `run_w2_tile_lockfree` (:1744)
/// and, with `in_turn`, `run_w2_tile_inplace_ticket` (:2168). `$subs` are the groups of 16 rows. A row of the codes has
/// room for `$room` times 16 bytes in shared memory. With `few` there are at most eight rows, which are not filled up.
///
/// Without `in_turn` a pair's results go to `pairs`, and `arrived` counts a row's pairs for each task. Who brings the
/// last one adds the six up. With `in_turn` a pair adds its results to the row's sum itself, once `arrived` says that
/// those of the lower picks are in.
macro_rules! down_tile {
    (
        $way:ident $subs:tt, most $most:tt, inner $inner:literal, room $room:literal, $it:ident, $tile:ident,
        $place:ident, $first:ident, $last:ident, $arrived:ident, $pairs:ident, $sums:ident, $sent:ident,
        $ready:tt
    ) => {'tile: {
        const ROW: usize = $inner / 16;
        const BLOCKS: usize = $inner / 32;
        const TURN: usize = if $room == 36 { 3 } else { 7 };
        const W: usize = $most * $room * 4;
        const W_SCALES: usize = W + 32 * 19 * 4;
        let Place { thread, warp, lane, g, t } = $place;
        let Tile { from, count, expert, part, .. } = $tile;
        let few = down_tile!(@few $way);
        let w = $it.w[expert];
        let parts = $it.width / 64;
        let mut held = [[0u32; 4]; 5];
        // The weights of 32 columns. They are in registers until the half before is done.
        macro_rules! ask {
            ($half:expr, $policy:expr) => {
                each!(K in [0 1 2 3 4] {
                    let at = K * 128 + thread;
                    if at < 32 * BLOCKS {
                        held[K] = load_16_past_l1(&w[(part * 64 + $half * 32) * BLOCKS + at], $policy);
                    }
                });
            };
        }
        macro_rules! keep {
            () => {
                each!(K in [0 1 2 3 4] {
                    let at = K * 128 + thread;
                    if at < 32 * BLOCKS {
                        let to = W + (at / BLOCKS * 19 + at % BLOCKS) * 4;
                        unsafe { *(&raw mut ROOM[to] as *mut Four) = Four(held[K]) };
                    }
                });
            };
        }
        let mut done = 0usize;
        while done < count {
            let some = (count - done).min($most);
            let subs = (some + 15) / 16;
            let short = few || some <= 8;
            let policy = if done + $most >= count { $first } else { $last };
            ask!(0, policy);
            if done == 0 && thread < 64 {
                let its = row_scales::<BLOCKS>($it.s[expert], array_of($it.o, expert), $it.described,
                    part * 64 + thread);
                each!(K in [0 1 2 3 4] {
                    unsafe { ROOM[W_SCALES + thread * 5 + K] = its[K] };
                });
            }
            if thread == 0 {
                unsafe { *(&raw mut COMPLETE[0] as *mut u32) = 0 };
            }
            if thread < some {
                unsafe {
                    ROWS[thread] = $it.rows[from + done + thread];
                    SLOTS[thread] = $it.slots[from + done + thread];
                }
            }
            down_tile!(@ready $ready, $tile, BLOCKS, done, thread, 'tile);
            let mut at = thread;
            while at < some * ROW {
                let (row, k) = (at / ROW, at % ROW);
                let codes = load_16_cg(&$it.codes[(from + done + row - $it.first) * ROW + k], $last);
                unsafe { *(&raw mut ROOM[(row * $room + (k ^ row & TURN)) * 4] as *mut Four) = Four(codes) };
                at += 128;
            }
            // Rows past the end count as zeros.
            let end = if few { some } else if short { 8 } else { subs * 16 };
            let mut at = some * $room + thread;
            while at < end * $room {
                unsafe { *(&raw mut ROOM[at * 4] as *mut Four) = Four([0; 4]) };
                at += 128;
            }
            if thread < end {
                let row = from + done + thread - $it.first;
                let its = if thread < some { code_scales::<BLOCKS>($it.scales, row) } else { [ONES; 5] };
                each!(K in [0 1 2 3 4] {
                    unsafe { X_SCALES[thread * 5 + K] = its[K] };
                });
            }
            keep!();
            thread::sync_threads();

            let mut of_x = [[0u32; 5]; 2];
            each!(S in $subs {
                if S < subs {
                    let row = if few && g >= some {
                        0
                    } else if short {
                        g
                    } else {
                        S * 16 + if t % 2 == 1 { g + 8 } else { g }
                    };
                    each!(K in [0 1 2 3 4] {
                        of_x[S][K] = unsafe { X_SCALES[row * 5 + K] };
                    });
                }
            });
            let mut half = 0usize;
            while half < 2 {
                let left = part * 64 + half * 32;
                if half == 0 {
                    ask!(1, policy);
                }
                let mut sums = [[0.0f32; 4]; 2];
                let mut of_w = [0u32; 5];
                each!(K in [0 1 2 3 4] {
                    of_w[K] = unsafe { ROOM[W_SCALES + (half * 32 + warp * 8 + g) * 5 + K] };
                });
                each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17] {
                    if K < BLOCKS {
                        let two = unsafe { eight(&raw const ROOM[W + ((warp * 8 + g) * 19 + K) * 4], t) };
                        each!(S in $subs {
                            if S < subs {
                                let row = if short { lane % 8 } else { S * 16 + lane % 16 };
                                let row = if few && row >= some { 0 } else { row };
                                unsafe {
                                    let x = down_tile!(@load $way, row * $room, K * 2, row & TURN, lane);
                                    sums[S] = mma_mixed(sums[S], x, two, [of_x[S][K / 4], of_w[K / 4]], (K % 4) as u16);
                                }
                            }
                        });
                    }
                });
                down_tile!(
                    @keep $way $subs, $it, $place, some, short, left, half, parts, part, W, sums, $first, $last,
                    $arrived, $pairs, $sums, $sent
                );
                if half == 0 {
                    thread::sync_threads();
                    keep!();
                    thread::sync_threads();
                }
                half += 1;
            }
            thread::sync_threads();
            down_tile!(@finish $way, $it, thread, some, parts, part, $first, $last, $arrived, $pairs, $sums, $sent);
            done += $most;
            if done < count {
                thread::sync_threads();
            }
        }
    }};
    (@in_turn in_turn) => { true };
    (@in_turn $way:ident) => { false };
    (@few few) => { true };
    (@few $way:ident) => { false };
    (@load few, $row:expr, $k:expr, $turn:expr, $lane:ident) => {{
        let [a, b] = ldmatrix_x2(&raw const ROOM[($row + (($k + $lane / 8 % 2) ^ $turn)) * 4]);
        [a, a, b, b]
    }};
    (@load $way:ident, $row:expr, $k:expr, $turn:expr, $lane:ident) => {
        ldmatrix_x4(&raw const ROOM[($row + (($k + $lane / 16) ^ $turn)) * 4])
    };
    (@ready (), $tile:ident, $all:ident, $done:ident, $thread:ident, $out:lifetime) => {};
    // Waits for all parts of the expert's codes, unless the block has done so before.
    (@ready ($wire:ident, $counts:ident, $spins:ident, $seen:ident, $failed:ident), $tile:ident, $all:ident,
        $done:ident,
        $thread:ident, $out:lifetime) => {
        if $done == 0 && $tile.at != $seen {
            if $thread == 0 && $wire.wait_for($counts, &$counts[PARTS_DONE + $tile.at], $all as u32, $spins) == 0 {
                $wire.fail($counts);
                unsafe { *(&raw mut COMPLETE[0] as *mut u32) = u32::MAX };
            }
            thread::sync_threads();
            if unsafe { *(&raw const COMPLETE[0] as *const u32) } == u32::MAX {
                $failed = true;
                break $out;
            }
            $seen = $tile.at;
        }
    };

    // Each lane has two columns of its row.
    (
        @keep few $subs:tt, $it:ident, $place:ident, $some:ident, $short:ident, $left:ident, $half:ident, $parts:ident,
        $part:ident, $w_at:ident, $own:ident, $first:ident, $last:ident, $arrived:ident, $pairs:ident, $sums:ident,
        $sent:ident
    ) => {
        let Place { warp, g, t, .. } = $place;
        if g < $some {
            let pair = unsafe { ROWS[g] as usize * PICKS + SLOTS[g] as usize };
            let to = pair * $it.width + $left + warp * 8 + t * 2;
            assert!(to / 4 < $pairs.len());
            let four = unsafe { $pairs.get_unchecked_mut(to / 4) } as *mut u128 as *mut [f32; 2];
            store_pair_cg(unsafe { &mut *four.add(to % 4 / 2) }, $own[0][0], $own[0][1], $last);
        }
    };
    // Puts the rows together in shared memory, where the weights were, for a thread to take four columns.
    (
        @keep $way:ident $subs:tt, $it:ident, $place:ident, $some:ident, $short:ident, $left:ident, $half:ident,
        $parts:ident,
        $part:ident, $w_at:ident, $own:ident, $first:ident, $last:ident, $arrived:ident, $pairs:ident, $sums:ident,
        $sent:ident
    ) => {
        let Place { thread, warp, g, t, .. } = $place;
        down_tile!(@wait $way, thread, $some, $half, $parts, $part, $arrived);
        each!(S in $subs {
            if S * 16 < $some {
                thread::sync_threads();
                let at = $w_at + g * 36 + warp * 8 + t * 2;
                unsafe {
                    ROOM[at] = $own[S][0].to_bits();
                    ROOM[at + 1] = $own[S][1].to_bits();
                    if !$short {
                        ROOM[at + 8 * 36] = $own[S][2].to_bits();
                        ROOM[at + 8 * 36 + 1] = $own[S][3].to_bits();
                    }
                }
                thread::sync_threads();
                let row = S * 16 + thread / 8;
                if row < $some {
                    let four = unsafe { *(&raw const ROOM[$w_at + (thread / 8) * 36 + thread % 8 * 4] as *const Four) };
                    let (row, slot) = unsafe { (ROWS[row] as usize, SLOTS[row] as usize) };
                    let column = $left + thread % 8 * 4;
                    down_tile!(@give $way, $it, row, slot, column, four.0, $last, $pairs, $sums, $sent);
                }
            }
        });
    };
    (@wait pairs, $thread:ident, $some:ident, $half:ident, $parts:ident, $part:ident, $arrived:ident) => {};
    // `arrived` has the number of the pick whose turn it is.
    (@wait in_turn, $thread:ident, $some:ident, $half:ident, $parts:ident, $part:ident, $arrived:ident) => {
        if $half == 0 && $thread < $some {
            let (row, slot) = unsafe { (ROWS[$thread] as usize, SLOTS[$thread] as u32) };
            if slot > 0 {
                let turn = &$arrived[row * $parts + $part];
                let mut pause = 16u32;
                while turn.load(Acquire) != slot {
                    unsafe { barrier::nanosleep(pause) };
                    pause = if pause < 256 { pause * 2 } else { pause };
                }
            }
        }
    };
    (
        @give pairs, $it:ident, $row:ident, $slot:ident, $column:ident, $four:expr, $last:ident, $pairs:ident,
        $sums:ident,
        $sent:ident
    ) => {
        let to = (($row * PICKS + $slot) * $it.width + $column) / 4;
        assert!(to < $pairs.len());
        store_16_cg(unsafe { $pairs.get_unchecked_mut(to) }, whole($four), $last);
    };
    (
        @give in_turn, $it:ident, $row:ident, $slot:ident, $column:ident, $four:expr, $last:ident, $pairs:ident,
        $sums:ident,
        $sent:ident
    ) => {
        let to = ($row * $it.width + $column) / 4;
        assert!(to < $sums.len());
        let so_far = if $slot > 0 {
            load_16_cg(unsafe { $sums.get_unchecked_mut(to) }, $last)
        } else if $it.shared.len() > 0 {
            words($it.shared[to])
        } else {
            [0; 4]
        };
        let sum = add_four(so_far, $four);
        send!(@turn $sent, $slot == PICKS - 1, $row, $column, to, sum, $last, $sums);
    };
    (
        @finish in_turn, $it:ident, $thread:ident, $some:ident, $parts:ident, $part:ident, $first:ident, $last:ident,
        $arrived:ident, $pairs:ident, $sums:ident, $sent:ident
    ) => {
        send!(@count_turns $sent, $thread, $some);
        // Whose turn is next has to see the sums of all threads.
        if $thread < 32 {
            let more = $thread < $some && (unsafe { SLOTS[$thread] } as usize) < PICKS - 1;
            let more = warp::redux_sync_or(u32::MAX, more as u32);
            if $thread == 0 {
                unsafe { TASK[0] = more };
            }
        }
        thread::sync_threads();
        if unsafe { TASK[0] } != 0 {
            fence::threadfence();
        }
        if $thread < $some {
            let (row, slot) = unsafe { (ROWS[$thread] as usize, SLOTS[$thread] as u32) };
            let next = if slot + 1 < PICKS as u32 { slot + 1 } else { 0 };
            $arrived[row * $parts + $part].store(next, Release);
        }
    };
    (
        @finish $way:ident, $it:ident, $thread:ident, $some:ident, $parts:ident, $part:ident, $first:ident, $last:ident,
        $arrived:ident, $pairs:ident, $sums:ident, $sent:ident
    ) => {
        if $thread < $some {
            let row = unsafe { ROWS[$thread] };
            let arrived = &$arrived[row as usize * $parts + $part];
            if arrived.fetch_add(1, AcqRel) + 1 == PICKS as u32 {
                arrived.store(0, Relaxed);
                let at = unsafe { COMPLETE[0].fetch_add(1, Relaxed) };
                unsafe { DONE[at as usize] = row };
            }
        }
        thread::sync_threads();
        let complete = unsafe { *(&raw const COMPLETE[0] as *const u32) } as usize;
        if complete > 0 {
            let mut at = $thread;
            while at < complete * 16 {
                let row = unsafe { DONE[at / 16] } as usize;
                let column = $part * 64 + at % 16 * 4;
                let to = (row * $it.width + column) / 4;
                let mut sum = if $it.shared.len() > 0 { words($it.shared[to]) } else { [0; 4] };
                each!(P in [0 1 2 3 4 5] {
                    let from = ((row * PICKS + P) * $it.width + column) / 4;
                    assert!(from < $pairs.len());
                    sum = add_four(sum, load_16_cg(unsafe { $pairs.get_unchecked_mut(from) }, $first));
                });
                send!(@sum $sent, row, column, to, sum, $last, $sums);
                at += 128;
            }
            send!(@count $sent, $thread, complete);
            // Nobody reads these results again.
            if $pairs.as_mut_ptr() as usize % 128 == 0 && $it.width % 64 == 0 {
                thread::sync_threads();
                let mut at = $thread;
                while at < complete * PICKS * 2 {
                    let row = unsafe { DONE[at / (PICKS * 2)] } as usize;
                    let (pick, line) = (at % (PICKS * 2) / 2, at % 2);
                    let from = ((row * PICKS + pick) * $it.width + $part * 64 + line * 32) / 4;
                    assert!(from + 8 <= $pairs.len());
                    discard(unsafe { &mut *($pairs.as_mut_ptr().add(from) as *mut [u128; 8]) });
                    at += 128;
                }
            }
        }
    };
}

/// The sums of four floats and four.
#[inline(always)]
pub fn add_four(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let sum = |k: usize| (f32::from_bits(a[k]) + f32::from_bits(b[k])).to_bits();
    [sum(0), sum(1), sum(2), sum(3)]
}

/// Where the sums of a task go: with a ring to its send buffer, as rows or in two waves. `all` tiles are a wave.
#[derive(Clone, Copy)]
pub struct Sent<'a> {
    pub wire: &'a Wire<'a>,
    pub buffer: Buffer,
    pub wave: usize,
    pub all: u32,
}

/// Stores sums where they go, and counts them if they go in waves.
macro_rules! send {
    // All six results of a row are added up.
    (@sum $sent:ident, $row:ident, $column:ident, $to:ident, $sum:expr, $last:ident, $sums:ident) => {
        if $sent.wire.mode == LOCAL {
            assert!($to < $sums.len());
            store_16(unsafe { $sums.get_unchecked_mut($to) }, whole($sum), $last);
        } else if let Some(buffer) = $sent.buffer.at {
            let [a, b, c, d] = $sum;
            let to = if $sent.wire.mode == TWO {
                place_in_waves($sent.wire.rows, $row, $column, $sent.wire.split) / 4
            } else {
                $to
            };
            buffer.store(to, Quad(a, b, c, d));
        }
    };
    // One more result is added. The sum is complete if `done`, and else for the next one to add to.
    (@turn $sent:ident, $done:expr, $row:ident, $column:ident, $to:ident, $sum:expr, $last:ident, $sums:ident) => {
        if $done && $sent.wire.mode != LOCAL {
            send!(@sum $sent, $row, $column, $to, $sum, $last, $sums);
        } else {
            store_16_cg(unsafe { $sums.get_unchecked_mut($to) }, whole($sum), $last);
        }
    };
    // Notes the complete tiles of a wave.
    (@count $sent:ident, $thread:ident, $complete:ident) => {
        if $sent.wire.mode == TWO && $sent.buffer.at.is_some() {
            fence::threadfence();
            thread::sync_threads();
            if $thread == 0 {
                $sent.wire.complete($sent.buffer, $sent.wave, $complete as u32, $sent.all);
            }
        }
    };
    (@count_turns $sent:ident, $thread:ident, $some:ident) => {
        if $sent.wire.mode == TWO {
            if $thread < 32 {
                let last = $thread < $some && unsafe { SLOTS[$thread] } as usize == PICKS - 1;
                let complete = warp::ballot(last).count_ones();
                if $thread == 0 {
                    unsafe { *(&raw mut COMPLETE[0] as *mut u32) = complete };
                }
            }
            thread::sync_threads();
            let complete = unsafe { *(&raw const COMPLETE[0] as *const u32) };
            if complete > 0 {
                send!(@count $sent, $thread, complete);
            }
        }
    };
}

/// Which expert, of those in order, and which 64 columns a task of `down` has. If there are two waves, the first
/// `split` parts of all experts come first. `lpt_w2_task` (:570).
#[derive(Clone, Copy)]
pub struct Task {
    pub expert: usize,
    pub part: usize,
    pub wave: usize,
    pub wide: usize,
}

impl Task {
    #[inline(always)]
    pub fn of(task: usize, experts: usize, parts: usize, split: usize) -> Self {
        let second = split > 0 && task >= experts * split;
        let first = if second { split } else { 0 };
        let wide = if second {
            parts - split
        } else if split > 0 {
            split
        } else {
            parts
        };
        let task = task - experts * first;
        Self { expert: task / wide, part: first + task % wide, wave: second as usize, wide }
    }
}

/// Runs a task of `down` in one of two ways.
macro_rules! down_ways {
    (@small [$way:ident $subs:tt, $($rest:tt)*], $($args:tt)*) => { down_tile!($way $subs, $($args)*) };
    (@large [$way:ident $subs:tt, none], $($args:tt)*) => {};
    (@large [$a:ident $b:tt, $way:ident $subs:tt], $($args:tt)*) => { down_tile!($way $subs, $($args)*) };
}

/// The last block to finish resets the counters, and rings if all results go in one piece. `finish_lpt_grid` (:2613).
macro_rules! finish {
    ($wire:ident, $counts:ident, $thread:ident, $width:expr, |$k:ident| $more:expr) => {
        if $wire.mode == ONE {
            fence::threadfence();
        }
        thread::sync_threads();
        if $thread == 0 {
            unsafe { TASK[0] = ($counts[3].fetch_add(1, AcqRel) + 1 == thread::gridDim_x()) as u32 };
        }
        thread::sync_threads();
        let $k = unsafe { TASK[0] } != 0;
        if $k {
            $more;
            if $thread < 6 {
                $counts[$thread].store(0, Relaxed);
            }
            if $wire.mode == ONE {
                thread::sync_threads();
                if $thread == 0 {
                    $wire.send($width);
                }
            }
        }
    };
}

/// `rt_moe_decode_w2_lpt_kernel` (:2926): the last layer of all experts of a decode step, and the rows' sums with the
/// shared expert's results. The last block to finish resets the counters.
macro_rules! down {
    ($name:ident, at least $blocks:literal, $words:literal words, $order:ident, inner $inner:literal,
        room $room:literal,
        most $most:literal, |$count:ident| $small:expr, $ways:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), rows.len() == slots.len(), w.len() == s.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32],
                w: &[&[u128]], s: &[&[u8]], o: &[&[u32]], described: bool, rows: &[u32], slots: &[u8], shared: &[u128],
                mut pairs: DisjointSlice<u128>, mut sums: DisjointSlice<u128>, arrived: &[DeviceAtomicU32],
                counts: &[DeviceAtomicU32], width: u32, mode: u32, control: &[Control], ring: &[State],
                waves: &[Waves], slab: &[Word<u8>], op: u32, flags: u32, sent: u32, split: u32,
            ) {
                rooms!($words words, $most rows);
                static mut SLOTS: SharedArray<u8, $most> = SharedArray::UNINIT;
                static mut DONE: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut COMPLETE: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let experts = count[0] as usize;
                if experts as i32 <= 0 {
                    return;
                }
                let place = Place::here();
                let thread = place.thread;
                let _ = $order!(starts, experts, thread);
                let (sent, split) = (sent as usize, split as usize);
                let wire = Wire { mode, control, state: ring, waves, slab: Slab(slab), op, flags, rows: sent, split };
                let mut buffer = Buffer::NONE;
                if mode != LOCAL && counts[5].load(Relaxed) == 1 {
                    buffer = wire.buffer();
                }
                let (first, last) = (evict_first(), evict_last());
                let it = Down { codes, scales, first: 0, rows, slots, w, s, o, described, shared,
                    width: width as usize };
                let parts = it.width / 64;
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[1].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= experts * parts {
                        break;
                    }
                    let task = Task::of(task, experts, parts, if mode == TWO { split / 64 } else { 0 });
                    let at = down!(@expert $order, task.expert);
                    let from = starts[at] as usize;
                    let count = starts[at + 1] as usize - from;
                    let tile = Tile { from, count, at, expert: active[at] as usize, part: task.part };
                    let (wave, all) = (task.wave, (wire.rows * task.wide) as u32);
                    let sent = Sent { wire: &wire, buffer, wave, all };
                    let $count = count;
                    if $small {
                        down_ways!(@small $ways, most $most, inner $inner, room $room, it, tile, place, first, last,
                            arrived, pairs, sums, sent, ());
                    } else {
                        down_ways!(@large $ways, most $most, inner $inner, room $room, it, tile, place, first, last,
                            arrived, pairs, sums, sent, ());
                    }
                    thread::sync_threads();
                }
                finish!(wire, counts, thread, it.width, |done| ());
            }
        }
    };
    // The experts take turns by their number, else by how many rows they have.
    (@expert by_number, $at:expr) => { $at };
    (@expert $order:ident, $at:expr) => { unsafe { ORDER[$at] } as usize };
}

/// For `down!`: the experts stay in order.
macro_rules! by_number {
    ($starts:ident, $active:ident, $thread:ident) => {
        0
    };
}
down!(down_8, at least 3, 5312 words, order_few, inner 576, room 40, most 16, |rows| true, [few [0], none]);
down!(down_16,
    at least 3, 5312 words, order_many, inner 576, room 40, most 16, |rows| true, [pairs [0], none]);
down!(down_mixed,
    at least 3, 5312 words, order_many, inner 576, room 40, most 16, |rows| rows <= 8, [few [0], pairs [0]]);
down!(down_32,
    at least 3, 7360 words, order_many, inner 576, room 36, most 32, |rows| true, [pairs [0 1], none]);
down!(down_32_mixed,
    at least 3, 7360 words, order_many, inner 576, room 36, most 32, |rows| rows <= 8, [few [0], pairs [0 1]]);
down!(down_full,
    at least 2, 7872 words, order_many, inner 576, room 40, most 32, |rows| true, [pairs [0 1], none]);
down!(turns_16,
    at least 3, 5312 words, by_number, inner 576, room 40, most 16, |rows| true, [in_turn [0], none]);
down!(turns_32,
    at least 3, 7360 words, by_number, inner 576, room 36, most 32, |rows| true, [in_turn [0 1], none]);
down!(turns_full,
    at least 2, 7872 words, by_number, inner 576, room 40, most 32, |rows| true, [in_turn [0 1], none]);
down!(down_512,
    at least 3, 5312 words, order_many, inner 512, room 40, most 16, |rows| true, [pairs [0], none]);
down!(down_512_32,
    at least 3, 7360 words, order_many, inner 512, room 36, most 32, |rows| true, [pairs [0 1], none]);
down!(down_512_full,
    at least 2, 7872 words, order_many, inner 512, room 40, most 32, |rows| true, [pairs [0 1], none]);
down!(turns_512,
    at least 3, 5312 words, by_number, inner 512, room 40, most 16, |rows| true, [in_turn [0], none]);
down!(turns_512_32,
    at least 3, 7360 words, by_number, inner 512, room 36, most 32, |rows| true, [in_turn [0 1], none]);
down!(turns_512_full,
    at least 2, 7872 words, by_number, inner 512, room 40, most 32, |rows| true, [in_turn [0 1], none]);

/// `rt_moe_decode_w2_lpt_redasync_kernel` (:3168): the last layer, while `up_early` still runs. A block waits for an
/// expert until all parts of its first layers are done. After `spins` looks it gives up, and so do the other blocks.
/// Then the ring stops, or without it all sums become NaN.
macro_rules! down_early {
    ($name:ident, $words:literal words, $order:ident, up to $experts:literal, room $room:literal, most $most:literal,
        [$way:ident $subs:tt]) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 3)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), rows.len() == slots.len(), w.len() == s.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32],
                w: &[&[u128]], s: &[&[u8]], o: &[&[u32]], described: bool, rows: &[u32], slots: &[u8], shared: &[u128],
                mut pairs: DisjointSlice<u128>, mut sums: DisjointSlice<u128>, arrived: &[DeviceAtomicU32],
                counts: &[DeviceAtomicU32], width: u32, mode: u32, control: &[Control], ring: &[State],
                waves: &[Waves], slab: &[Word<u8>], op: u32, flags: u32, sent: u32, split: u32, spins: u32,
            ) {
                rooms!($words words, $most rows);
                static mut SLOTS: SharedArray<u8, $most> = SharedArray::UNINIT;
                static mut DONE: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut COMPLETE: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
                static mut FREE: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let place = Place::here();
                let thread = place.thread;
                let (sent, split) = (sent as usize, split as usize);
                let wire = Wire { mode, control, state: ring, waves, slab: Slab(slab), op, flags, rows: sent, split };
                let experts = (count[0] as i32).max(0).min($experts) as usize;
                let live = if experts > 0 { $order!(starts, experts, thread) as usize } else { 0 };

                // 1 if the send buffer is free, or without a ring if nothing has failed before.
                if thread == 0 {
                    let mut free = (counts[7].load(Acquire) == 0) as u32;
                    if mode != LOCAL {
                        if free != 0 {
                            free = wire.wait_for(counts, &counts[5], 1, spins);
                        }
                        if free != 1 {
                            wire.fail(counts);
                        }
                    }
                    unsafe { FREE[0] = free };
                }
                thread::sync_threads();
                let free = unsafe { FREE[0] } == 1;
                let mut failed = !free;
                let buffer = if mode != LOCAL && free { wire.buffer() } else { Buffer::NONE };
                if live == 0 {
                    if thread == 0 {
                        wire.fail(counts);
                    }
                    thread::sync_threads();
                    failed = true;
                }
                let (first, last) = (evict_first(), evict_last());
                let it = Down { codes, scales, first: 0, rows, slots, w, s, o, described, shared,
                    width: width as usize };
                let parts = it.width / 64;
                // The last expert that this block has waited for.
                let mut seen = usize::MAX;
                while !failed {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[1].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= live * parts {
                        break;
                    }
                    let task = Task::of(task, live, parts, if mode == TWO { split / 64 } else { 0 });
                    let at = unsafe { ORDER[task.expert] } as usize;
                    let from = starts[at] as usize;
                    let count = starts[at + 1] as usize - from;
                    let tile = Tile { from, count, at, expert: active[at] as usize, part: task.part };
                    let (wave, all) = (task.wave, (wire.rows * task.wide) as u32);
                    let sent = Sent { wire: &wire, buffer, wave, all };
                    down_tile!($way $subs, most $most, inner 576, room $room, it, tile, place, first, last,
                        arrived, pairs, sums, sent, (wire, counts, spins, seen, failed));
                    thread::sync_threads();
                }
                // A kernel that starts early has to wait for the one before at some point.
                wait_for_kernel(true);

                if mode == ONE {
                    fence::threadfence();
                }
                thread::sync_threads();
                if thread == 0 {
                    unsafe { TASK[0] = (counts[3].fetch_add(1, AcqRel) + 1 == thread::gridDim_x()) as u32 };
                }
                thread::sync_threads();
                if unsafe { TASK[0] } == 0 {
                    return;
                }
                if thread == 0 {
                    let mut bad = counts[7].load(Acquire) != 0;
                    if mode != LOCAL && !bad && control[0].faulted() {
                        bad = true;
                        counts[7].fetch_or(1, Relaxed);
                    }
                    unsafe { *(&raw mut COMPLETE[0] as *mut u32) = bad as u32 };
                }
                thread::sync_threads();
                let bad = unsafe { *(&raw const COMPLETE[0] as *const u32) } != 0;
                let mut at = thread;
                while at < experts {
                    counts[PARTS_DONE + at].store(0, Relaxed);
                    at += 128;
                }
                if bad {
                    // The next step must not find what this one has left.
                    let rows = sent.max(1);
                    let mut at = thread;
                    while at < rows * parts {
                        arrived[at].store(0, Relaxed);
                        at += 128;
                    }
                    let mut at = thread;
                    while mode == LOCAL && at < rows * it.width {
                        assert!(at / 4 < sums.len());
                        // SAFETY: checked above, and each thread has its own floats.
                        unsafe { *(sums.as_mut_ptr() as *mut u32).add(at) = 0x7FC0_0000 };
                        at += 128;
                    }
                }
                thread::sync_threads();
                if thread == 0 {
                    counts[1].store(0, Relaxed);
                    counts[3].store(0, Relaxed);
                    if !bad {
                        counts[7].store(0, Relaxed);
                    }
                    if mode != LOCAL {
                        counts[5].store(0, Relaxed);
                    }
                    if mode == TWO && bad {
                        waves[0].pair_done[0].store(0, Relaxed);
                        waves[0].pair_done[1].store(0, Relaxed);
                    }
                }
                if bad {
                    fence::threadfence();
                }
                if mode != LOCAL {
                    thread::sync_threads();
                    if thread == 0 {
                        if bad || live == 0 || !free {
                            wire.stop(live == 0);
                        } else if mode == ONE {
                            wire.send(it.width);
                        }
                    }
                }
            }
        }
    };
}
down_early!(down_early_8, 5312 words, order_few, up to 48, room 40, most 16, [few [0]]);
down_early!(down_early_16, 5312 words, order_many, up to 384, room 40, most 16, [pairs [0]]);
down_early!(down_early_32, 7360 words, order_many, up to 384, room 36, most 32, [pairs [0 1]]);

/// What a block does next: nothing more, a task of the first layers, or one of the last layer. Such a one is `STOLEN`
/// if the expert's codes are known to be there.
const OVER: u32 = 0;
const FIRST: u32 = 1;
const STOLEN: u32 = 2;
const LAST: u32 = 3;

/// `rt_moe_decode_lpt_fused_kernel` (:3518): all three layers of all experts of a decode step, in one kernel. A block
/// takes tasks of the first layers as long as there are any, and then those of the last one. The last `thieves` blocks
/// may take a task of the last layer before that, once `least` experts have their codes. `counts` lists these: with
/// `in_turn` each expert has its own place there, and else the next one.
macro_rules! both {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, at least $blocks:literal, $words:literal words,
        $order:ident, inner $inner:literal,
        room $room:literal,
        most $most:literal, |$count:ident| $small:expr, $ups:tt, [$way:ident $subs:tt]) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 32 * x_scale.len(), rows.len() == shares.len(), rows.len() == slots.len(),
                codes.len() == 32 * scales.len(), w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
                w2.len() == s2.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u128], rows: &[u32], shares: &[f32], slots: &[u8], starts: &[u32],
                active: &[u32],
                count: &[u32], w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                w2: &[&[u128]], s2: &[&[u8]], o2: &[&[u32]], described: bool, mut codes: DisjointSlice<u8>,
                mut scales: DisjointSlice<u8>, shared: &[u128], mut pairs: DisjointSlice<u128>,
                mut sums: DisjointSlice<u128>, arrived: &[DeviceAtomicU32], counts: &[DeviceAtomicU32], width: u32,
                least: u32, thieves: u32, mode: u32, control: &[Control], ring: &[State], waves: &[Waves],
                slab: &[Word<u8>], op: u32, flags: u32, sent: u32, split: u32,
            ) {
                rooms!($words words, $most rows);
                static mut SHARES: SharedArray<f32, 16> = SharedArray::UNINIT;
                static mut SLOTS: SharedArray<u8, $most> = SharedArray::UNINIT;
                static mut DONE: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut COMPLETE: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
                static mut KIND: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut FREE: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut EXPERT: SharedArray<u32, 1> = SharedArray::UNINIT;
                const IN_TURN: bool = down_tile!(@in_turn $way);
                const EARLY: bool = $early;
                let _ = launch;
                let (first, last) = (evict_first(), evict_last());
                wait_for_kernel(EARLY);
                let experts = count[0] as usize;
                if experts as i32 <= 0 {
                    start_next_kernel(EARLY);
                    return;
                }
                let place = Place::here();
                let thread = place.thread;
                let (rows_sent, split) = (sent as usize, split as usize);
                let wire = Wire { mode, control, state: ring, waves, slab: Slab(slab), op, flags, rows: rows_sent,
                    split };
                begin!(wire, counts, thread);
                let _ = $order!(starts, experts, thread);

                let it = Up { x, x_scale, rows, shares, w1, s1, o1, w3, s3, o3, inner: $inner };
                let up_parts = $inner / 32;
                let (width, split) = (width as usize, if mode == TWO { split / 64 } else { 0 });
                let parts = width / 64;
                let (up_tasks, tasks) = ((experts * up_parts) as u32, (experts * parts) as u32);
                let may_steal = thieves > 0 && least > 0 && thread::blockIdx_x() + thieves >= thread::gridDim_x();
                let least = least.min(experts as u32);
                let mut buffer = Buffer::NONE;
                let mut resolved = mode == LOCAL;
                let (mut begun, mut up_left) = (false, true);
                loop {
                    if thread == 0 {
                        let (mut kind, mut task, mut expert) = (OVER, 0u32, 0u32);
                        if up_left {
                            if begun && may_steal && counts[2].load(Acquire) >= least {
                                let mut next = counts[1].load(Acquire);
                                let mut tries = 0u32;
                                while tries < 4 && next < tasks {
                                    let slot = Task::of(next as usize, experts, parts, split).expert;
                                    let ready = counts[READY + slot].load(Acquire);
                                    if ready == 0 {
                                        break;
                                    }
                                    match counts[1].compare_exchange(next, next + 1, Relaxed, Relaxed) {
                                        Ok(_) => {
                                            (kind, task) = (STOLEN, next);
                                            expert = if IN_TURN { slot as u32 } else { ready - 1 };
                                            break;
                                        }
                                        Err(seen) => next = seen,
                                    }
                                    tries += 1;
                                }
                            }
                            if kind == OVER {
                                task = counts[0].fetch_add(1, Relaxed);
                                if task < up_tasks {
                                    kind = FIRST;
                                }
                            }
                        }
                        if kind == OVER {
                            task = counts[1].fetch_add(1, Relaxed);
                            if task < tasks {
                                kind = LAST;
                            }
                        }
                        unsafe {
                            KIND[0] = kind;
                            TASK[0] = task;
                            EXPERT[0] = expert;
                        }
                    }
                    thread::sync_threads();
                    let (kind, task) = unsafe { (KIND[0], TASK[0] as usize) };
                    begun = true;
                    if kind == OVER {
                        break;
                    }
                    if kind == FIRST {
                        let at = unsafe { ORDER[task / up_parts] } as usize;
                        let from = starts[at] as usize;
                        let count = starts[at + 1] as usize - from;
                        let tile = Tile { from, count, at, expert: active[at] as usize, part: task % up_parts };
                        let $count = count;
                        let mut nothing = |_: usize| {};
                        if $small {
                            up!(@small $ups, it, tile, codes, scales, place, first, last, nothing);
                        } else {
                            up!(@large $ups, it, tile, codes, scales, place, first, last, nothing);
                        }
                        thread::sync_threads();
                        if thread == 0 && counts[PARTS_DONE + at].fetch_add(1, AcqRel) + 1 == up_parts as u32 {
                            counts[PARTS_DONE + at].store(0, Relaxed);
                            if IN_TURN {
                                counts[READY + at].store(1, Release);
                                counts[2].fetch_add(1, Relaxed);
                            } else {
                                let slot = counts[2].fetch_add(1, Relaxed) as usize;
                                counts[READY + slot].store(at as u32 + 1, Release);
                            }
                        }
                        thread::sync_threads();
                        continue;
                    }
                    up_left = up_left && kind == STOLEN;
                    if !resolved {
                        if thread == 0 {
                            // Not in `KIND`, which the other threads may not have read yet.
                            unsafe { FREE[0] = wait_until_set(&counts[5]) };
                        }
                        thread::sync_threads();
                        if unsafe { FREE[0] } == 1 {
                            buffer = wire.buffer();
                        }
                        resolved = true;
                    }
                    let task = Task::of(task, experts, parts, split);
                    if kind == LAST {
                        if thread == 0 {
                            let ready = wait_until_set(&counts[READY + task.expert]);
                            unsafe { EXPERT[0] = if IN_TURN { task.expert as u32 } else { ready - 1 } };
                        }
                        thread::sync_threads();
                    }
                    let at = unsafe { EXPERT[0] } as usize;
                    let from = starts[at] as usize;
                    let count = starts[at + 1] as usize - from;
                    let tile = Tile { from, count, at, expert: active[at] as usize, part: task.part };
                    let all = (wire.rows * task.wide) as u32;
                    let sent = Sent { wire: &wire, buffer, wave: task.wave, all };
                    assert!((from + count) * $inner <= codes.len() && (from + count) * ($inner / 32) <= scales.len());
                    // SAFETY: the rows are there, and `counts` said that all of these codes have been written.
                    let (its_codes, its_scales) = unsafe {
                        let codes = codes.as_mut_ptr().add(from * $inner) as *const u128;
                        let scales = scales.as_mut_ptr().add(from * ($inner / 32)) as *const u8;
                        (
                            core::slice::from_raw_parts(codes, count * ($inner / 16)),
                            core::slice::from_raw_parts(scales, count * ($inner / 32)),
                        )
                    };
                    let it = Down {
                        codes: its_codes, scales: its_scales, first: from, rows, slots, w: w2, s: s2, o: o2, described,
                        shared, width,
                    };
                    down_tile!($way $subs, most $most, inner $inner, room $room, it, tile, place, first, last, arrived,
                        pairs, sums, sent, ());
                    thread::sync_threads();
                }
                let mut is_last = false;
                finish!(wire, counts, thread, width, |done| {
                    is_last = done;
                    let mut at = thread;
                    while at < experts {
                        counts[READY + at].store(0, Relaxed);
                        at += 128;
                    }
                });
                if mode == LOCAL || is_last {
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}

/// Waits until a number isn't 0 any more, and returns it.
#[inline(always)]
fn wait_until_set(it: &DeviceAtomicU32) -> u32 {
    let mut ns = 16u32;
    loop {
        let seen = it.load(Acquire);
        if seen != 0 {
            return seen;
        }
        pause(&mut ns);
    }
}
twins!(both!(both_16 | both_16_early, at least 3, 6144 words, order_many, inner 576, room 40, most 16,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [pairs [0]]));
twins!(both!(both_32 | both_32_early, at least 3, 7360 words, order_many, inner 576, room 36, most 32,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [pairs [0 1]]));
twins!(both!(both_full | both_full_early, at least 2, 8192 words, order_many, inner 576, room 40, most 32,
    |rows| true, [whole 16 at 4096, none], [pairs [0 1]]));
twins!(both!(both_16_in_turn | both_16_in_turn_early, at least 3, 6144 words, order_many, inner 576, room 40, most 16,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [in_turn [0]]));
twins!(both!(both_32_in_turn | both_32_in_turn_early, at least 3, 7360 words, order_many, inner 576, room 36, most 32,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [in_turn [0 1]]));
twins!(
    both!(both_full_in_turn | both_full_in_turn_early, at least 2, 8192 words, order_many, inner 576, room 40, most 32,
    |rows| true, [whole 16 at 4096, none], [in_turn [0 1]])
);
twins!(both!(both_8_down | both_8_down_early, at least 3, 6144 words, order_few, inner 576, room 40, most 16,
    |rows| true, [whole 8 at 2048, none], [few [0]]));
twins!(both!(both_8_up | both_8_up_early, at least 3, 6144 words, order_few, inner 576, room 40, most 16,
    |rows| true, [turns 8 at 2048, none], [pairs [0]]));
twins!(both!(both_8 | both_8_early, at least 3, 6144 words, order_few, inner 576, room 40, most 16,
    |rows| true, [turns 8 at 2048, none], [few [0]]));
twins!(both!(both_512_16 | both_512_16_early, at least 3, 6144 words, order_many, inner 512, room 40, most 16,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [pairs [0]]));
twins!(both!(both_512_32 | both_512_32_early, at least 3, 7360 words, order_many, inner 512, room 36, most 32,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [pairs [0 1]]));
twins!(both!(both_512_full | both_512_full_early, at least 2, 8192 words, order_many, inner 512, room 40, most 32,
    |rows| true, [whole 16 at 4096, none], [pairs [0 1]]));
twins!(
    both!(both_512_16_in_turn | both_512_16_in_turn_early, at least 3, 6144 words, order_many, inner 512, room 40,
        most 16,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [in_turn [0]])
);
twins!(
    both!(both_512_32_in_turn | both_512_32_in_turn_early, at least 3, 7360 words, order_many, inner 512, room 36,
        most 32,
    |rows| rows <= 8, [whole 8 at 2048, halves 16 at 2048], [in_turn [0 1]])
);
twins!(
    both!(both_512_full_in_turn | both_512_full_in_turn_early, at least 2, 8192 words, order_many, inner 512, room 40,
        most 32,
    |rows| true, [whole 16 at 4096, none], [in_turn [0 1]])
);
