//! The drafter's experts. The lines are those of include/ds41_dspark_body_opt.cuh in ds41-fast. Each row has three
//! experts, and one that all rows share. An expert has two layers whose product under the gate becomes e4m3 codes, and
//! a last layer that multiplies these. An expert's weights are e2m1, four bits each, with a scale for 32 of them, and
//! those of the shared expert are e4m3.
//!
//! `active` has the experts that some row chose. Those of the k-th are the pairs from `starts[k]` up to
//! `starts[k + 1]`, each with its row, and its slot: which of the row's three it is.

use crate::parts::{Word, e4m3x2, evict_first, evict_last, floats, largest, load_16, scale_for};
use crate::ring::{Control, State};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1, mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3};
use cuda_device::{
    SharedArray, barrier, convert, cuda_module, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
};
use cuda_device::{ptx_asm, thread, threadfence, warp};
use ds41_common::{HIDDEN, Quad, inverse, let_the_next_kernel_start, wait_for_the_kernel_before};

/// The experts' inner elements per 576-wide chunk, in times 16 bytes of codes and in blocks of 32.
const ROW: usize = 36;
const BLOCKS: usize = 18;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// An expert's array, or an empty one if there are none.
#[inline(always)]
fn array_of<'a, T>(all: &'a [&'a [T]], expert: usize) -> &'a [T] {
    if all.len() > 0 { all[expert] } else { &[] }
}

/// Four bytes at any address.
#[inline(always)]
fn four(bytes: &[u8], at: usize) -> u32 {
    assert!(at + 4 <= bytes.len());
    // SAFETY: checked above.
    let byte = |i: usize| unsafe { *bytes.get_unchecked(at + i) } as u32;
    byte(0) | byte(1) << 8 | byte(2) << 16 | byte(3) << 24
}

/// Four scales, each `least` or one more, by the low four bits.
#[inline(always)]
fn by_ones(least: u32, bits: u32) -> u32 {
    (least * 0x0101_0101).wrapping_add((bits & 15) * 0x0020_4081 & 0x0101_0101)
}

/// Four scales, each `least` and up to three more, by the low eight bits.
#[inline(always)]
fn by_twos(least: u32, bits: u32) -> u32 {
    (least * 0x0101_0101).wrapping_add((bits & 3) | (bits & 0x0C) << 6 | (bits & 0x30) << 12 | (bits & 0xC0) << 18)
}

/// 18 plain scales, filled up with ones.
#[inline(always)]
fn plain(bytes: &[u8], at: usize) -> [u32; 5] {
    let last = bytes[at + 16] as u32 | (bytes[at + 17] as u32) << 8 | 0x7F7F_0000;
    [four(bytes, at), four(bytes, at + 4), four(bytes, at + 8), four(bytes, at + 12), last]
}

/// The 18 scales of chunk `chunk` (`0..CHUNKS`) of a row of a last layer (`18 * CHUNKS` blocks), filled up with ones.
/// Without `offsets` they are plain. Else a row begins with how it is packed: 1 for a least scale and a bit for each,
/// 2 for a least scale and two bits for each, or plain.
/// `decode_row_scales_k<18>` (include/ds41_decode_moe_opt.cuh:247), generalized for `CHUNKS in {1, 2}` (576 / 1152).
#[inline(always)]
fn row_scales_chunk<const CHUNKS: usize>(bytes: &[u8], offsets: &[u32], row: usize, chunk: usize) -> [u32; 5] {
    if offsets.len() == 0 {
        return plain(bytes, (row * CHUNKS + chunk) * BLOCKS);
    }
    let at = offsets[row] as usize;
    let kind = bytes[at];
    let byte = |i: usize| bytes[at + i] as u32;
    if kind == 1 {
        let least = byte(1);
        let bits = if chunk == 0 {
            byte(2) | byte(3) << 8 | byte(4) << 16
        } else {
            (byte(4) >> 2) | byte(5) << 6 | byte(6) << 14
        };
        let last = by_ones(least, bits >> 16) & 0xFFFF | 0x7F7F_0000;
        [
            by_ones(least, bits),
            by_ones(least, bits >> 4),
            by_ones(least, bits >> 8),
            by_ones(least, bits >> 12),
            last,
        ]
    } else if kind == 2 {
        let least = byte(1);
        if chunk == 0 {
            let last = by_twos(least, byte(6)) & 0xFFFF | 0x7F7F_0000;
            [by_twos(least, byte(2)), by_twos(least, byte(3)), by_twos(least, byte(4)), by_twos(least, byte(5)), last]
        } else {
            let nibble_byte = |i: usize| (byte(i) >> 4) | ((byte(i + 1) & 0xF) << 4);
            let last = by_twos(least, byte(10) >> 4) & 0xFFFF | 0x7F7F_0000;
            [
                by_twos(least, nibble_byte(6)),
                by_twos(least, nibble_byte(7)),
                by_twos(least, nibble_byte(8)),
                by_twos(least, nibble_byte(9)),
                last,
            ]
        }
    } else {
        plain(bytes, at + 1 + chunk * BLOCKS)
    }
}

/// A row of a first layer's scales. Without `offsets` it has a byte for each, else it begins with how it is packed, as
/// above.
#[derive(Clone, Copy)]
struct Packed<'a> {
    bytes: &'a [u8],
    at: usize,
    kind: u32,
    least: u32,
}

const PLAIN: u32 = 255;

impl<'a> Packed<'a> {
    #[inline(always)]
    fn row(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        if offsets.len() == 0 {
            return Self { bytes, at: row * (HIDDEN / 32), kind: PLAIN, least: 0 };
        }
        let at = offsets[row] as usize;
        let kind = bytes[at] as u32;
        let least = if kind == 1 || kind == 2 { bytes[at + 1] as u32 } else { 0 };
        Self { bytes, at, kind, least }
    }

    /// Four scales, from the `first` on. `read_4sc_hoisted` (include/ds41_decode_moe_opt.cuh:206).
    #[inline(always)]
    fn get(&self, first: usize) -> u32 {
        let (bytes, at) = (self.bytes, self.at);
        if self.kind == PLAIN {
            if (bytes.as_ptr() as usize + at + first) % 4 == 0 {
                assert!(at + first + 4 <= bytes.len());
                // SAFETY: checked above.
                unsafe { *(bytes.as_ptr().add(at + first) as *const u32) }
            } else {
                four(bytes, at + first)
            }
        } else if self.kind == 1 {
            by_ones(self.least, bytes[at + 2 + first / 8] as u32 >> (first % 8))
        } else if self.kind == 2 {
            by_twos(self.least, bytes[at + 2 + first / 4] as u32)
        } else {
            four(bytes, at + 1 + first)
        }
    }
}

/// Eight weights of four bits as bytes for the tensor cores: a group's two bytes from each half of the 16 at `from`.
/// `expand_8fp4_to_mxf8f6f4_b` (include/ds41_decode_moe_opt.cuh:133).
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

/// The gate's and the other layer's results as bf16, through the gated unit, times the expert's share for the row.
/// `exact1214_swiglu_rw` (include/ds41_decode_moe_opt.cuh:190).
#[inline(always)]
fn gated(gate: f32, up: f32, share: f32) -> f32 {
    let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
    let gate = round(gate).min(10.0);
    let up = round(up).min(10.0).max(-10.0);
    round(share * (gate / (1.0 + (-gate).exp()) * up))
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

/// Adds the products of a block of e4m3 codes `a` and one of e2m1 codes `b`. Each has byte number `byte` of its scales.
/// `byte` has to be a constant.
///
/// # Safety
/// All lanes of the warp come here together.
#[inline(always)]
unsafe fn mixed(sums: [f32; 4], a: [u32; 4], b: [u32; 2], scales: [u32; 2], byte: u16) -> [f32; 4] {
    unsafe { mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1(sums, a, b, scales[0], byte, 0, scales[1], byte, 0) }
}

/// Puts 16 bytes in shared memory.
macro_rules! place_16 {
    ($to:ident[$at:expr], $it:expr) => {{
        let it: Quad = $it;
        // SAFETY: the array is aligned to 16 bytes, and no other thread touches these.
        unsafe { *(&raw mut $to[($at) * 4] as *mut Quad) = it }
    }};
}

/// Copies `$count` rows of one 576-wide chunk (`$chunk` of `$chunks`) of the experts' codes from row `$from` on,
/// and fills up with zeros to `$end`.
macro_rules! put_codes {
    ($x:ident, $codes:ident, $from:expr, $count:expr, $end:expr, $chunks:expr, $chunk:expr, $thread:ident) => {
        let mut at = $thread;
        while at < $end * ROW {
            let (row, k) = (at / ROW, at % ROW);
            let it = if row < $count {
                $codes[(($from + row) * $chunks + $chunk) * ROW + k]
            } else {
                Quad(0, 0, 0, 0)
            };
            place_16!($x[row * 40 + (k ^ row % 8)], it);
            at += 128;
        }
    };
}

/// Loads a thread's part of 32 rows of 288 bytes. The rows of `$w` are `$stride` times 16 bytes apart.
macro_rules! ask_weights {
    ($held:ident, $w:expr, $from:expr, $stride:expr, $policy:expr, $thread:ident) => {
        each!(K in [0 1 2 3 4] {
            let at = K * 128 + $thread;
            if at < 32 * BLOCKS {
                $held[K] = load_16(&$w[$from + at / BLOCKS * $stride + at % BLOCKS], $policy);
            }
        });
    };
}

/// Puts them in shared memory.
macro_rules! keep_weights {
    ($to:ident, $held:ident, $thread:ident) => {
        each!(K in [0 1 2 3 4] {
            let at = K * 128 + $thread;
            if at < 32 * BLOCKS {
                place_16!($to[at / BLOCKS * 19 + at % BLOCKS], $held[K]);
            }
        });
    };
}

/// Multiplies an expert's codes and the 32 rows of weights in `$w`. `$sums` has a lane's results for each 16 rows in
/// `$subs`: rows `g` and `g + 8` of the 16, and two columns. A row past the end takes the codes of row 0.
macro_rules! last_products {
    ($sums:ident, $subs:tt, $x:ident, $w:ident, $of_x:ident, $of_w:ident, $rows:ident, $thread:ident) => {
        let (warp, lane) = ($thread / 32, $thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17] {
            let two = unsafe { eight(&raw const $w[((warp * 8 + g) * 19 + K) * 4], t) };
            each!(S in $subs {
                if S * 16 < $rows {
                    let row = S * 16 + lane % 16;
                    let row = if row < $rows { row } else { 0 };
                    $sums[S] = unsafe {
                        let codes = ldmatrix_x4(&raw const $x[(row * 40 + ((K * 2 + lane / 16) ^ row % 8)) * 4]);
                        mixed($sums[S], codes, two, [$of_x[S][K / 4], $of_w[K / 4]], (K % 4) as u16)
                    };
                }
            });
        });
    };
}

/// The scales that a lane needs for `last_products`: those of its rows.
macro_rules! scales_of_rows {
    ($of_x:ident, $subs:tt, $scales:ident, $rows:ident, $thread:ident) => {
        each!(S in $subs {
            if S * 16 < $rows {
                let row = S * 16 + $thread % 32 / 4 + $thread % 2 * 8;
                let row = if row < $rows { row } else { 0 };
                each!(K in [0 1 2 3 4] {
                    $of_x[S][K] = unsafe { $scales[row * 5 + K] };
                });
            }
        });
    };
}

/// Where the last layers' sums go. With `none` that is `$sums`. With `ring` it is the send buffer of the ring's next
/// collective, once its credit is there. If that never comes, they go to `$sums` too. The last block to finish then has
/// the CPU send them.
macro_rules! wire {
    (@open none (), $sums:ident, $thread:ident) => { $sums };
    (
        @open ring ($control:ident $state:ident $slab:ident $arrived:ident $op:ident $flags:ident), $sums:ident,
        $thread:ident
    ) => {{
        static mut START: SharedArray<u64, 1> = SharedArray::UNINIT;
        if $thread < 32 {
            let ok = $state[0].wait_for_credit(&$control[0]);
            if $thread == 0 {
                unsafe { START[0] = if ok { $state[0].next_send($slab) as u64 } else { u64::MAX } };
            }
        }
        thread::sync_threads();
        let start = unsafe { START[0] };
        if start == u64::MAX { $sums } else { &$slab[start as usize..start as usize + $sums.len()] }
    }};
    (@close none (), $sums:ident, $thread:ident) => {};
    (
        @close ring ($control:ident $state:ident $slab:ident $arrived:ident $op:ident $flags:ident), $sums:ident,
        $thread:ident
    ) => {
        threadfence();
        thread::sync_threads();
        if $thread == 0 && $arrived[0].fetch_add(1, AcqRel) + 1 == thread::gridDim_x() {
            $arrived[0].store(0, Relaxed);
            $state[0].signal(&$control[0], $op, $flags, $sums.len() as u64 * 4);
        }
    };
}

/// `dspark_moe_w2_fused_combine_kernel<576 * $chunks, $rows / 16, 2, 3, $wire is ring>` (:1756): the experts' last
/// layer, and the sums of each row's three experts and the shared one. A task is 64 columns of one expert, and the
/// blocks take them one after another, by expert. The slots of a row add up in turns: slot k waits until `turns` has k
/// for the row and its 64 columns, and then lets the next one go on. The last sets it back to 0.
///
/// `shared` has the shared expert's results, or nothing. `counter` counts the tasks.
macro_rules! last_layers {
    (
        $name:ident, $most:literal rows $subs:tt, chunks $chunks:literal, at least $blocks:literal,
        $wire:ident ($($wired:ident: [$type:ty]),*) ($($number:ident),*)
    ) => {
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
                codes: &[Quad], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32], w: &[&[Quad]],
                s: &[&[u8]], o: &[&[u32]], rows: &[u32], slots: &[u8], shared: &[Quad], sums: &[Word<Quad>],
                turns: &[DeviceAtomicU32], counter: &[DeviceAtomicU32], width: u32,
                $($wired: &[$type],)* $($number: u32,)*
            ) {
                static mut X: SharedArray<u32, { $most * 40 * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u32, { $most * 5 }> = SharedArray::UNINIT;
                // The weights, and then the results of 16 rows.
                static mut ROOM: SharedArray<u32, { 32 * 19 * 4 }, 16> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, { 64 * 5 }> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut SLOTS: SharedArray<u8, $most> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                const CHUNKS: usize = $chunks;
                const STRIDE_B: usize = CHUNKS * BLOCKS;
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let out = wire!(@open $wire ($($wired)* $($number)*), sums, thread);
                let (width, parts) = (width as usize, width as usize / 64);
                let tasks = (count[0] as i32).max(0) as usize * parts;
                let (once, again) = (evict_first(), evict_last());
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counter[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= tasks {
                        break;
                    }
                    let (at, part) = (task / parts, task % parts);
                    let (mut from, end) = (starts[at] as usize, starts[at + 1] as usize);
                    let expert = active[at] as usize;
                    let weights = w[expert];
                    if CHUNKS == 1 && thread < 64 {
                        let its = row_scales_chunk::<CHUNKS>(s[expert], array_of(o, expert), part * 64 + thread, 0);
                        each!(K in [0 1 2 3 4] {
                            unsafe { W_SCALES[thread * 5 + K] = its[K] };
                        });
                    }
                    while from < end {
                        let some = (end - from).min($most);
                        let policy = if from + $most >= end { once } else { again };
                        if thread < some {
                            unsafe {
                                ROWS[thread] = rows[from + thread];
                                SLOTS[thread] = slots[from + thread];
                            }
                        }
                        let mut half = 0usize;
                        while half < 2 {
                            let mut its = [[0.0f32; 4]; 2];
                            let mut chunk = 0usize;
                            while chunk < CHUNKS {
                                if CHUNKS > 1 && thread < 32 {
                                    let ws = row_scales_chunk::<CHUNKS>(
                                        s[expert],
                                        array_of(o, expert),
                                        part * 64 + half * 32 + thread,
                                        chunk,
                                    );
                                    each!(K in [0 1 2 3 4] {
                                        unsafe { W_SCALES[(half * 32 + thread) * 5 + K] = ws[K] };
                                    });
                                }
                                if (CHUNKS > 1 || half == 0) && thread < some {
                                    let xs = plain(scales, ((from + thread) * CHUNKS + chunk) * BLOCKS);
                                    each!(K in [0 1 2 3 4] {
                                        unsafe { X_SCALES[thread * 5 + K] = xs[K] };
                                    });
                                }
                                if CHUNKS > 1 || half == 0 {
                                    put_codes!(X, codes, from, some, some, CHUNKS, chunk, thread);
                                }
                                let mut held = [Quad(0, 0, 0, 0); 5];
                                ask_weights!(
                                    held,
                                    weights,
                                    (part * 64 + half * 32) * STRIDE_B + chunk * BLOCKS,
                                    STRIDE_B,
                                    policy,
                                    thread
                                );
                                keep_weights!(ROOM, held, thread);
                                thread::sync_threads();
                                let mut of_x = [[0u32; 5]; 2];
                                scales_of_rows!(of_x, $subs, X_SCALES, some, thread);
                                let mut of_w = [0u32; 5];
                                each!(K in [0 1 2 3 4] {
                                    of_w[K] = unsafe { W_SCALES[(half * 32 + warp * 8 + g) * 5 + K] };
                                });
                                last_products!(its, $subs, X, ROOM, of_x, of_w, some, thread);
                                chunk += 1;
                                if chunk < CHUNKS {
                                    thread::sync_threads();
                                }
                            }
                            if half == 0 && thread < some {
                                let (row, slot) = unsafe { (ROWS[thread] as usize, SLOTS[thread] as u32) };
                                if slot > 0 {
                                    let turn = &turns[row * parts + part];
                                    let mut pause = 16u32;
                                    while turn.load(Acquire) != slot {
                                        unsafe { barrier::nanosleep(pause) };
                                        pause = if pause < 256 { pause * 2 } else { pause };
                                    }
                                }
                            }
                            each!(S in $subs {
                                if S * 16 < some {
                                    thread::sync_threads();
                                    let at = g * 36 + warp * 8 + t * 2;
                                    unsafe {
                                        ROOM[at] = its[S][0].to_bits();
                                        ROOM[at + 1] = its[S][1].to_bits();
                                        ROOM[at + 8 * 36] = its[S][2].to_bits();
                                        ROOM[at + 8 * 36 + 1] = its[S][3].to_bits();
                                    }
                                    thread::sync_threads();
                                    let row = S * 16 + thread / 8;
                                    if row < some {
                                        let at = thread / 8 * 36 + thread % 8 * 4;
                                        let it = floats(unsafe { *(&raw const ROOM[at] as *const Quad) });
                                        let (row, slot) = unsafe { (ROWS[row] as usize, SLOTS[row]) };
                                        let to = (row * width + part * 64 + half * 32) / 4 + thread % 8;
                                        let so_far = if slot > 0 {
                                            floats(out[to].past_l1_by(again))
                                        } else if shared.len() > 0 {
                                            floats(shared[to])
                                        } else {
                                            [0.0; 4]
                                        };
                                        let sum = |k: usize| so_far[k] + it[k];
                                        out[to].set_by([sum(0), sum(1), sum(2), sum(3)], again);
                                    }
                                }
                            });
                            if half == 0 {
                                thread::sync_threads();
                            }
                            half += 1;
                        }
                        // Whose turn is next has to see the sums of all threads.
                        thread::sync_threads();
                        threadfence();
                        if thread < some {
                            let (row, slot) = unsafe { (ROWS[thread] as usize, SLOTS[thread] as u32) };
                            turns[row * parts + part].store(if slot < 2 { slot + 1 } else { 0 }, Release);
                        }
                        from += $most;
                        if from < end {
                            thread::sync_threads();
                        }
                    }
                    thread::sync_threads();
                }
                wire!(@close $wire ($($wired)* $($number)*), sums, thread);
            }
        }
    };
}
last_layers!(last_layers_16, 16 rows [0], chunks 1, at least 4, none () ());
last_layers!(last_layers_32, 32 rows [0 1], chunks 1, at least 3, none () ());
last_layers!(
    last_layers_16_to_ring, 16 rows [0], chunks 1, at least 4,
    ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
);
last_layers!(
    last_layers_32_to_ring, 32 rows [0 1], chunks 1, at least 3,
    ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
);
last_layers!(last_layers_16_1152, 16 rows [0], chunks 2, at least 4, none () ());
last_layers!(last_layers_32_1152, 32 rows [0 1], chunks 2, at least 3, none () ());
last_layers!(
    last_layers_16_to_ring_1152, 16 rows [0], chunks 2, at least 4,
    ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
);
last_layers!(
    last_layers_32_to_ring_1152, 32 rows [0 1], chunks 2, at least 3,
    ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
);

/// Makes the codes of a row's results: a lane has one of 32 columns.
macro_rules! put_row {
    ($codes:ident[$at:expr], $scales:ident[$of:expr], $value:expr, $lane:ident, $policy:ident) => {
        let value: f32 = $value;
        let scale = scale_for(largest(value.abs()));
        $codes[$at].set_by(e4m3x2(value, value, inverse(scale)) & 255, $policy);
        if $lane == 0 {
            $scales[$of].set_by(scale, $policy);
        }
    };
}

/// `dspark_moe_w1w3_fused_pdl_kernel<$early, $most>` (:2346): the first two layers of the shared expert for all rows,
/// and then those of the experts, for up to `$most` rows. A task is 32 columns of one expert. A block's first task has
/// its own number, so that the first blocks have the shared expert's. With `$early` they load its weights while the
/// kernel before still runs.
///
/// `x` has the rows' codes. `shares` has each pair's weight. `counter` counts the tasks after the blocks' first.
macro_rules! first_layers {
    ($(#[$how:meta])? $name:ident, $early:literal, $most:literal rows, at least $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$how])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: the blocks go round with their tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 2 * x_scales.len(), shared_gate.len() == 320 * width, shared_up.len() == 320 * width,
                shared_codes.len() == 32 * shared_scales.len(), codes.len() == 32 * scales.len(),
                rows.len() == shares.len(), gate.len() == up.len(),
            ))]
            pub fn $name(
                x: &[Quad], x_scales: &[u8], shared_gate: &[Quad], shared_gate_scales: &[u8], shared_up: &[Quad],
                shared_up_scales: &[u8], shared_codes: &[Word<u8>], shared_scales: &[Word<u8>], rows: &[u32],
                shares: &[f32], starts: &[u32], active: &[u32], gate: &[&[Quad]], gate_scales: &[&[u8]],
                gate_offsets: &[&[u32]], up: &[&[Quad]], up_scales: &[&[u8]], up_offsets: &[&[u32]],
                codes: &[Word<u8>], scales: &[Word<u8>], count: u32, width: u32, active_count: &[u32],
                counter: &[DeviceAtomicU32],
            ) {
                // The rows' codes, and those of the weights, or the results.
                static mut ROOM: SharedArray<u32, { ($most * 32 + 2 * 32 * 16) * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u32, { $most * 4 }, 16> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, 16> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $most> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                /// Where the weights of a layer begin in `ROOM`, in times 16 bytes.
                const GATE: usize = $most * 32;
                const UP: usize = GATE + 32 * 16;
                const STRIDE: usize = HIDDEN / 32;
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (once, again) = (evict_first(), evict_last());
                let (count, width) = (count as usize, width as usize);
                let parts = width / 32;
                let block = thread::blockIdx_x() as usize;
                let column = warp * 8 + g;
                // A lane's row of codes, and that of its scales.
                let of_codes = if $most == 8 { lane % 8 } else { lane % 16 };
                let of_scale = if $most == 8 { g } else { g + t % 2 * 8 };

                // A step's weights: 256 bytes of 32 rows of both layers, whose rows are `$stride` times 16 bytes apart.
                macro_rules! load_weights {
                    ($a:expr, $b:expr, $first:expr, $stride:expr) => {
                        each!(I in [0 1 2 3] {
                            let row = warp * 8 + I * 2 + lane / 16;
                            let from = $first + row * $stride + lane % 16;
                            let to = row * 16 + (lane % 16 ^ row % 8);
                            place_16!(ROOM[GATE + to], load_16(&$a[from], once));
                            place_16!(ROOM[UP + to], load_16(&$b[from], once));
                        });
                    };
                }
                macro_rules! load_shared {
                    ($part:expr, $step:expr) => {
                        load_weights!(shared_gate, shared_up, $part * 32 * (HIDDEN / 16) + $step * 16, HIDDEN / 16);
                        if thread < 8 {
                            let at = $part * (HIDDEN / 32) + $step * 8 + thread;
                            unsafe {
                                W_SCALES[thread] = shared_gate_scales[at];
                                W_SCALES[8 + thread] = shared_up_scales[at];
                            }
                        }
                    };
                }
                macro_rules! codes_of {
                    ($k:expr) => {{
                        let at = of_codes * 32 + (($k * 2 + lane / 16) ^ of_codes % 8);
                        let [a, b, c, d] = unsafe { ldmatrix_x4(&raw const ROOM[at * 4]) };
                        if $most == 8 { [a, 0, c, 0] } else { [a, b, c, d] }
                    }};
                }
                // Makes the codes of `$some` rows. `$share` is the weight of a row.
                macro_rules! finish {
                    ($some:expr, $gate:ident, $up:ident, |$row:ident| $share:expr, $codes:ident, $scales:ident,
                     $from:expr,
                        $part:expr) => {
                        let at = warp * 8 + t * 2;
                        if g < $some {
                            let $row = g;
                            let share = $share;
                            unsafe {
                                ROOM[g * 36 + at] = gated($gate[0], $up[0], share).to_bits();
                                ROOM[g * 36 + at + 1] = gated($gate[1], $up[1], share).to_bits();
                            }
                        }
                        if $most > 8 && g + 8 < $some {
                            let $row = g + 8;
                            let share = $share;
                            unsafe {
                                ROOM[(g + 8) * 36 + at] = gated($gate[2], $up[2], share).to_bits();
                                ROOM[(g + 8) * 36 + at + 1] = gated($gate[3], $up[3], share).to_bits();
                            }
                        }
                        thread::sync_threads();
                        let mut row = warp;
                        while row < $some {
                            let value = f32::from_bits(unsafe { ROOM[row * 36 + lane] });
                            let to = $from + row;
                            let (code, scale) = (to * width + $part * 32 + lane, to * parts + $part);
                            put_row!($codes[code], $scales[scale], value, lane, again);
                            row += 4;
                        }
                        thread::sync_threads();
                    };
                }

                let mut ready = block < parts;
                if ready {
                    load_shared!(block, 0);
                }
                if $early {
                    wait_for_the_kernel_before();
                    let_the_next_kernel_start();
                }
                let experts = (active_count[0] as i32).max(0).min(128) as usize;
                let tasks = (1 + experts) * parts;
                let mut task = block;
                while task < tasks {
                    let (mut gates, mut ups) = ([0.0f32; 4], [0.0f32; 4]);
                    if task < parts {
                        let mut at = thread;
                        while at < ($most - count) * 16 {
                            place_16!(ROOM[(count + at / 16) * 32 + at % 16], Quad(0, 0, 0, 0));
                            at += 128;
                        }
                        let mut at = thread;
                        while at < ($most - count) * 2 {
                            unsafe { X_SCALES[(count + at / 2) * 4 + at % 2] = ONES };
                            at += 128;
                        }
                        let mut step = 0usize;
                        while step < HIDDEN / 32 / 8 {
                            let mut at = thread;
                            while at < count * 16 {
                                let (row, k) = (at / 16, at % 16);
                                place_16!(ROOM[row * 32 + (k ^ row % 8)], x[row * (HIDDEN / 16) + step * 16 + k]);
                                at += 128;
                            }
                            let mut at = thread;
                            while at < count * 8 {
                                let (row, k) = (at / 8, at % 8);
                                let scale = x_scales[row * (HIDDEN / 32) + step * 8 + k];
                                unsafe { *(&raw mut X_SCALES[row * 4] as *mut u8).add(k) = scale };
                                at += 128;
                            }
                            if !ready {
                                load_shared!(task, step);
                            }
                            ready = false;
                            thread::sync_threads();
                            each!(K in [0 1 2 3 4 5 6 7] {
                                let its = codes_of!(K);
                                unsafe {
                                    let scale = *(&raw const X_SCALES[of_scale * 4] as *const u8).add(K) as u32;
                                    let word = |layer: usize, half: usize| {
                                        let place = layer + column * 16 + ((K * 2 + half) ^ column % 8);
                                        *(&raw const ROOM[place * 4 + t])
                                    };
                                    gates = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                                        gates, its, [word(GATE, 0), word(GATE, 1)], scale, 0, 0, W_SCALES[K] as u32, 0,
                                        0,
                                    );
                                    ups = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                                        ups, its, [word(UP, 0), word(UP, 1)], scale, 0, 0, W_SCALES[8 + K] as u32, 0, 0,
                                    );
                                }
                            });
                            thread::sync_threads();
                            step += 1;
                        }
                        finish!(count, gates, ups, |_row| 1.0, shared_codes, shared_scales, 0, task);
                    } else {
                        let (at, part) = (task / parts - 1, task % parts);
                        let (from, end) = (starts[at] as usize, starts[at + 1] as usize);
                        let expert = active[at] as usize;
                        let some = (end - from).min($most);
                        let row = part * 32 + column;
                        let of_gate = Packed::row(gate_scales[expert], array_of(gate_offsets, expert), row);
                        let of_up = Packed::row(up_scales[expert], array_of(up_offsets, expert), row);
                        let (gate, up) = (gate[expert], up[expert]);
                        if thread < some {
                            unsafe {
                                ROWS[thread] = rows[from + thread];
                                SHARES[thread] = shares[from + thread];
                            }
                        }
                        let mut at = thread;
                        while at < ($most - some) * 32 {
                            place_16!(ROOM[some * 32 + at], Quad(0, 0, 0, 0));
                            at += 128;
                        }
                        if thread >= some && thread < $most {
                            place_16!(X_SCALES[thread], Quad(ONES, ONES, ONES, ONES));
                        }
                        thread::sync_threads();
                        let mut step = 0usize;
                        while step < HIDDEN / 32 / 16 {
                            let mut at = thread;
                            while at < some * 32 {
                                let (row, k) = (at / 32, at % 32);
                                let from = unsafe { ROWS[row] } as usize * (HIDDEN / 16) + step * 32 + k;
                                place_16!(ROOM[row * 32 + (k ^ row % 8)], x[from]);
                                at += 128;
                            }
                            if thread < some {
                                let from = unsafe { ROWS[thread] } as usize * (HIDDEN / 32) + step * 16;
                                each!(K in [0 1 2 3] {
                                    unsafe { X_SCALES[thread * 4 + K] = four(x_scales, from + K * 4) };
                                });
                            }
                            load_weights!(gate, up, part * 32 * STRIDE + step * 16, STRIDE);
                            let (mine_gate, mine_up) = (of_gate.get(step * 16 + t * 4), of_up.get(step * 16 + t * 4));
                            thread::sync_threads();
                            each!(Q in [0 1 2 3] {
                                let of_x = unsafe { X_SCALES[of_scale * 4 + Q] };
                                let of_gate = warp::shuffle_sync(u32::MAX, mine_gate, (g * 4 + Q) as u32);
                                let of_up = warp::shuffle_sync(u32::MAX, mine_up, (g * 4 + Q) as u32);
                                each!(B in [0 1 2 3] {
                                    let k = Q * 4 + B;
                                    let from = column * 16 + (k ^ column % 8);
                                    let its = codes_of!(k);
                                    unsafe {
                                        let two = eight(&raw const ROOM[(GATE + from) * 4], t);
                                        gates = mixed(gates, its, two, [of_x, of_gate], B as u16);
                                        let two = eight(&raw const ROOM[(UP + from) * 4], t);
                                        ups = mixed(ups, its, two, [of_x, of_up], B as u16);
                                    }
                                });
                            });
                            thread::sync_threads();
                            step += 1;
                        }
                        finish!(some, gates, ups, |row| unsafe { SHARES[row] }, codes, scales, from, part);
                    }
                    if thread == 0 {
                        unsafe { TASK[0] = thread::gridDim_x() + counter[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    task = unsafe { TASK[0] } as usize;
                }
            }
        }
    };
}
first_layers!(first_layers_8, false, 8 rows, at least 4);
first_layers!(first_layers_16, false, 16 rows, at least 3);
first_layers!(#[programmatic_dependent_launch] first_layers_8_early, true, 8 rows, at least 4);
first_layers!(#[programmatic_dependent_launch] first_layers_16_early, true, 16 rows, at least 3);

/// `dspark_moe_w2_compact_pdl_kernel<$early, $wire is ring, $most, 576 * $chunks>` (:2854): the last layers of the
/// shared expert and of all others, for up to `$most` rows and `CHUNKS` chunks of 576 inner elements (576 TP4 / 1152
/// TP2, 0-ULP accumulation), and the sums of each row's four. A block has 32 columns, and goes through the experts one
/// after another.
macro_rules! all_last_layers {
    (
        $(#[$how:meta])? $name:ident, $early:literal, $most:literal rows, chunks $chunks:literal, at least $blocks:literal,
        $wire:ident ($($wired:ident: [$type:ty]),*) ($($number:ident),*)
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$how])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), rows.len() == slots.len(), w.len() == s.len(),
                shared_codes.len() == 36 * $chunks * count, shared_scales.len() == 18 * $chunks * count,
                shared_w.len() == 64 * shared_w_scales.len(), sums.len() * 4 == count * width, width <= 32 * grid.x,
            ))]
            pub fn $name(
                codes: &[Quad], scales: &[u8], starts: &[u32], active: &[u32], active_count: &[u32], w: &[&[Quad]],
                s: &[&[u8]], o: &[&[u32]], rows: &[u32], slots: &[u8], shared_codes: &[Quad], shared_scales: &[u8],
                shared_w: &[Quad], shared_w_scales: &[u8], sums: &[Word<Quad>], count: u32, width: u32,
                $($wired: &[$type],)* $($number: u32,)*
            ) {
                static mut X: SharedArray<u32, { $most * 40 * 4 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<u32, { 32 * 19 * 4 }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u32, { $most * 5 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, { 32 * 5 }> = SharedArray::UNINIT;
                static mut SHARED_X_SCALES: SharedArray<u8, { $most * 18 }> = SharedArray::UNINIT;
                static mut SHARED_W_SCALES: SharedArray<u8, 18> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $most> = SharedArray::UNINIT;
                static mut SLOTS: SharedArray<u8, $most> = SharedArray::UNINIT;
                // For each row the results of the shared expert, and of its own three.
                static mut RESULTS: SharedArray<f32, { $most * 4 * 34 }, 16> = SharedArray::UNINIT;
                const CHUNKS: usize = $chunks;
                const STRIDE_R: usize = CHUNKS * ROW;
                const STRIDE_B: usize = CHUNKS * BLOCKS;
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (count, width) = (count as usize, width as usize);
                let block = thread::blockIdx_x() as usize;
                let first = block * 32;
                let once = evict_first();
                let here = warp * 8 + t * 2;
                let mut held = [Quad(0, 0, 0, 0); 5];
                if first < width {
                    let mut at = thread;
                    while at < count * 4 * 32 {
                        unsafe { RESULTS[at / 32 * 34 + at % 32] = 0.0 };
                        at += 128;
                    }
                    if thread < BLOCKS {
                        unsafe { SHARED_W_SCALES[thread] = shared_w_scales[block * STRIDE_B + thread] };
                    }
                    ask_weights!(held, shared_w, first * STRIDE_R, STRIDE_R, once, thread);
                    keep_weights!(W, held, thread);
                }
                if $early {
                    wait_for_the_kernel_before();
                }
                if first < width {
                    let mut its = [0.0f32; 4];
                    let of_codes = if $most == 8 { lane % 8 } else { lane % 16 };
                    let of_scale = if $most == 8 { g } else { g + t % 2 * 8 };
                    // Half of one 576-wide chunk of the shared expert's inner elements.
                    macro_rules! shared_products {
                        ($half:literal) => {
                            each!(K in [0 1 2 3 4 5 6 7 8] {
                                let k = $half * 9 + K;
                                let at = of_codes * 40 + ((k * 2 + lane / 16) ^ of_codes % 8);
                                let from = (warp * 8 + g) * 19 + K * 2;
                                unsafe {
                                    let [a, b, c, d] = ldmatrix_x4(&raw const X[at * 4]);
                                    let row = if $most == 8 { [a, 0, c, 0] } else { [a, b, c, d] };
                                    let two = [W[from * 4 + t], W[(from + 1) * 4 + t]];
                                    let (of_x, of_w) = (SHARED_X_SCALES[of_scale * BLOCKS + k], SHARED_W_SCALES[k]);
                                    its = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                                        its, row, two, of_x as u32, 0, 0, of_w as u32, 0, 0,
                                    );
                                }
                            });
                        };
                    }
                    let mut chunk = 0usize;
                    while chunk < CHUNKS {
                        if chunk > 0 {
                            if thread < BLOCKS {
                                unsafe {
                                    SHARED_W_SCALES[thread] =
                                        shared_w_scales[block * STRIDE_B + chunk * BLOCKS + thread]
                                };
                            }
                            ask_weights!(held, shared_w, first * STRIDE_R + chunk * ROW, STRIDE_R, once, thread);
                            keep_weights!(W, held, thread);
                        }
                        put_codes!(X, shared_codes, 0, count, $most, CHUNKS, chunk, thread);
                        let mut at = thread;
                        while at < $most * BLOCKS {
                            let (r, b) = (at / BLOCKS, at % BLOCKS);
                            unsafe {
                                SHARED_X_SCALES[at] = if r < count {
                                    shared_scales[(r * CHUNKS + chunk) * BLOCKS + b]
                                } else {
                                    127
                                };
                            }
                            at += 128;
                        }
                        thread::sync_threads();
                        ask_weights!(held, shared_w, first * STRIDE_R + chunk * ROW + BLOCKS, STRIDE_R, once, thread);
                        shared_products!(0);
                        thread::sync_threads();
                        keep_weights!(W, held, thread);
                        thread::sync_threads();
                        shared_products!(1);
                        chunk += 1;
                        if chunk < CHUNKS {
                            thread::sync_threads();
                        }
                    }
                    if g < count {
                        unsafe {
                            RESULTS[g * 4 * 34 + here] = its[0];
                            RESULTS[g * 4 * 34 + here + 1] = its[1];
                        }
                    }
                    if $most > 8 && g + 8 < count {
                        unsafe {
                            RESULTS[(g + 8) * 4 * 34 + here] = its[2];
                            RESULTS[(g + 8) * 4 * 34 + here + 1] = its[3];
                        }
                    }
                    thread::sync_threads();

                    let experts = (active_count[0] as i32).max(0).min(128) as usize;
                    let mut at = 0usize;
                    while at < experts {
                        let (from, end) = (starts[at] as usize, starts[at + 1] as usize);
                        let some = (end - from).min($most);
                        let expert = active[at] as usize;
                        if thread < some {
                            unsafe {
                                ROWS[thread] = rows[from + thread];
                                SLOTS[thread] = slots[from + thread];
                            }
                        }
                        let mut its = [[0.0f32; 4]; 1];
                        let mut chunk = 0usize;
                        while chunk < CHUNKS {
                            ask_weights!(
                                held,
                                w[expert],
                                first * STRIDE_B + chunk * BLOCKS,
                                STRIDE_B,
                                once,
                                thread
                            );
                            keep_weights!(W, held, thread);
                            if thread < 32 {
                                let ws = row_scales_chunk::<CHUNKS>(
                                    s[expert],
                                    array_of(o, expert),
                                    first + thread,
                                    chunk,
                                );
                                each!(K in [0 1 2 3 4] {
                                    unsafe { W_SCALES[thread * 5 + K] = ws[K] };
                                });
                            }
                            if thread < some {
                                let xs = plain(scales, ((from + thread) * CHUNKS + chunk) * BLOCKS);
                                each!(K in [0 1 2 3 4] {
                                    unsafe { X_SCALES[thread * 5 + K] = xs[K] };
                                });
                            }
                            put_codes!(X, codes, from, some, some, CHUNKS, chunk, thread);
                            thread::sync_threads();
                            let mut of_x = [[0u32; 5]; 1];
                            scales_of_rows!(of_x, [0], X_SCALES, some, thread);
                            let mut of_w = [0u32; 5];
                            each!(K in [0 1 2 3 4] {
                                of_w[K] = unsafe { W_SCALES[(warp * 8 + g) * 5 + K] };
                            });
                            last_products!(its, [0], X, W, of_x, of_w, some, thread);
                            chunk += 1;
                            if chunk < CHUNKS {
                                thread::sync_threads();
                            }
                        }
                        if g < some {
                            unsafe {
                                let to = (ROWS[g] as usize * 4 + SLOTS[g] as usize + 1) * 34 + here;
                                RESULTS[to] = its[0][0];
                                RESULTS[to + 1] = its[0][1];
                            }
                        }
                        if $most > 8 && g + 8 < some {
                            unsafe {
                                let to = (ROWS[g + 8] as usize * 4 + SLOTS[g + 8] as usize + 1) * 34 + here;
                                RESULTS[to] = its[0][2];
                                RESULTS[to + 1] = its[0][3];
                            }
                        }
                        at += 1;
                        if at < experts {
                            thread::sync_threads();
                        }
                    }
                }
                let out = wire!(@open $wire ($($wired)* $($number)*), sums, thread);
                thread::sync_threads();
                if first < width {
                    let mut at = thread;
                    while at < count * 32 {
                        let (row, column) = (at / 32, at % 32);
                        let of = |slot: usize| unsafe { RESULTS[(row * 4 + slot) * 34 + column] };
                        let sum = ((of(0) + of(1)) + of(2)) + of(3);
                        out[(row * width + first + column) / 4].set_part(column, sum);
                        at += 128;
                    }
                }
                wire!(@close $wire ($($wired)* $($number)*), sums, thread);
            }
        }
    };
}
/// Makes the kernels that write to `sums`, and those that write to the ring.
macro_rules! all_last_layers_both_ways {
    ($(#[$how:meta])? $early:literal, chunks $chunks:literal, $few:ident $many:ident $few_to_ring:ident $many_to_ring:ident) => {
        all_last_layers!($(#[$how])? $few, $early, 8 rows, chunks $chunks, at least 4, none () ());
        all_last_layers!($(#[$how])? $many, $early, 16 rows, chunks $chunks, at least 3, none () ());
        all_last_layers!(
            $(#[$how])? $few_to_ring, $early, 8 rows, chunks $chunks, at least 4,
            ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
        );
        all_last_layers!(
            $(#[$how])? $many_to_ring, $early, 16 rows, chunks $chunks, at least 3,
            ring (control: [Control], state: [State], slab: [Word<Quad>], arrived: [DeviceAtomicU32]) (op, flags)
        );
    };
}
all_last_layers_both_ways!(
    false, chunks 1, all_last_layers_8 all_last_layers_16 all_last_layers_8_to_ring all_last_layers_16_to_ring
);
all_last_layers_both_ways!(
    #[programmatic_dependent_launch]
    true, chunks 1, all_last_layers_8_early all_last_layers_16_early all_last_layers_8_to_ring_early
    all_last_layers_16_to_ring_early
);
all_last_layers_both_ways!(
    false, chunks 2, all_last_layers_8_1152 all_last_layers_16_1152 all_last_layers_8_to_ring_1152
    all_last_layers_16_to_ring_1152
);
all_last_layers_both_ways!(
    #[programmatic_dependent_launch]
    true, chunks 2, all_last_layers_8_early_1152 all_last_layers_16_early_1152 all_last_layers_8_to_ring_early_1152
    all_last_layers_16_to_ring_early_1152
);
