//! The experts of longer steps and of prefill, as ds41-fast's include/ds41_decode_moe_opt.cuh runs them, and the last
//! layer as include/ds41_wormhole_roce.cuh does. Lines without a file are of the first. See `experts` for what the
//! layers do. Here the experts stay in order, and a tile of the last layer adds its results to the row's sums when it
//! is its turn: `turns` has, for each row and 64 columns, the pick whose results come next.
//!
//! The weights of the next step are on their way while the tensor cores multiply. A warp loads eight rows of them, 512
//! or 256 bytes of each at once, so that the memory stays in its open rows.

use crate::experts::{Four, Packed, Place, add_four, array_of, eight, gated, row_scales};
use crate::ring::{Control, Slab, State};
use crate::span::{Sink, Word};
use crate::tools::*;
use crate::wire::{Waves, pause, place_in_four};
use crate::{each, twins};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, fence, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{HIDDEN, Quad, inverse};

/// A row of the inputs has as many times 16 bytes, and a row of the first layers half as many.
const X_ROW: usize = HIDDEN / 16;
const W_ROW: usize = HIDDEN / 32;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// The weights of a step for a warp's eight rows, of which a lane has `BURST` / 4 times 16 bytes.
#[inline(always)]
fn ask<const BURST: usize>(w: &[u128], left: usize, step: usize, lane: usize, policy: u64) -> [[u32; 4]; 8] {
    let mut held = [[0u32; 4]; 8];
    each!(R in [0 1 2 3 4 5 6 7] {
        if R * 4 < BURST {
            let row = left + R * (32 / BURST) + lane / BURST;
            held[R] = load_16_past_l1(&w[row * W_ROW + step * BURST + lane % BURST], policy);
        }
    });
    held
}

/// Puts them into shared memory, where row `r` is turned by `r` % 8 places.
///
/// # Safety
/// `to` has the shared memory of 32 rows, and no other thread uses it now.
#[inline(always)]
unsafe fn keep<const BURST: usize>(to: *mut Four, held: [[u32; 4]; 8], warp: usize, lane: usize) {
    each!(R in [0 1 2 3 4 5 6 7] {
        if R * 4 < BURST {
            let row = R * (32 / BURST) + lane / BURST;
            unsafe { *to.add((warp * 8 + row) * BURST + (lane % BURST ^ row)) = Four(held[R]) };
        }
    });
}

/// Loads a step of some rows of the inputs, `WIDE` times 16 bytes, and their scales.
///
/// # Safety
/// `to`, `scales` and `rows` are shared memory for all rows of a tile. No other thread writes there now.
#[inline(always)]
unsafe fn load_x<const WIDE: usize>(
    x: &[u128], x_scale: &[u128], to: *mut Four, scales: *mut u32, rows: *const u32, some: usize, step: usize,
    thread: usize,
) {
    let mut at = thread;
    while at < some * WIDE {
        let (row, k) = (at / WIDE, at % WIDE);
        let from = unsafe { *rows.add(row) } as usize * X_ROW + step * WIDE + k;
        unsafe { *to.add(row * WIDE + (k ^ row % 8)) = Four(words(x[from])) };
        at += 128;
    }
    if thread < some {
        let from = unsafe { *rows.add(thread) } as usize * (X_ROW / 32) + step * (WIDE / 32);
        each!(K in [0 1] {
            if K * 32 < WIDE {
                let its = words(x_scale[from + K]);
                each!(J in [0 1 2 3] {
                    unsafe { *scales.add(thread * (WIDE / 8) + K * 4 + J) = its[J] };
                });
            }
        });
    }
}

/// What the kernels of the first layers have in common. `$rows` rows at a time are in shared memory, and the tensor
/// cores take the groups of 16 in `$subs`. A step has `BURST` blocks of the inner elements.
macro_rules! first_parts {
    // Notes the rows of the inputs. Rows past the end, up to `$end`, count as zeros.
    (@rows $rows:literal, $its:ident, $shares:ident, $from:expr, $some:ident, $end:expr, $thread:ident,
        $room:ident) => {
        if $thread < $some {
            unsafe {
                ROWS[$thread] = $its[$from + $thread];
                SHARES[$thread] = $shares[$from + $thread];
            }
        }
        let mut at = $some * WIDE + $thread;
        while at < $end * WIDE {
            unsafe { *$room.add(at) = Four([0; 4]) };
            at += 128;
        }
        if $thread >= $some && $thread < $end {
            each!(Q in [0 1 2 3 4 5 6 7] {
                if Q < WIDE / 8 {
                    unsafe { X_SCALES[$thread * (WIDE / 8) + Q] = ONES };
                }
            });
        }
        thread::sync_threads();
    };
    // Adds the products of 32 x 4 inner elements to the sums. `$at` has the weights, and `$of_w` is their scales.
    (@multiply $rows:literal $subs:tt, $sums:ident, $q:expr, $of_w:expr, $at:expr, $room:ident, $some:ident,
        $place:ident) => {
        let (q, of_w) = ($q, $of_w);
        let Place { warp, lane, g, t, .. } = $place;
        let mut of_x = [0u32; 2];
        each!(S in $subs {
            if S == 0 || $some > 16 {
                let row = S * 16 + if $rows > 8 && t % 2 == 1 { g + 8 } else { g };
                of_x[S] = unsafe { X_SCALES[row * (WIDE / 8) + q] };
            }
        });
        each!(B in [0 1 2 3] {
            let k = q * 4 + B;
            let two = unsafe { eight($at.add((warp * 8 + g) * BURST + (k ^ g)) as *const u32, t) };
            each!(S in $subs {
                if S == 0 || $some > 16 {
                    let row = if $rows > 8 { lane % 16 } else { lane % 8 };
                    let from = (S * 16 + row) * WIDE + ((k * 2 + lane / 16) ^ row % 8);
                    unsafe {
                        let x = ldmatrix_x4($room.add(from) as *const u32);
                        $sums[S] = mma_mixed($sums[S], x, two, [of_x[S], of_w], B as u16);
                    }
                }
            });
        });
    };
    // The gated unit, and then a warp writes 32 results of a row, as codes with a scale.
    (@end $rows:literal, $gate:ident, $up:ident, $first_pair:expr, $some:ident, $inner:ident, $part:ident, $room:ident,
        $place:ident, $codes:ident, $scales:ident, $last:ident) => {
        let Place { warp, lane, g, t, .. } = $place;
        let results = $room as *mut f32;
        let column = warp * 8 + t * 2;
        each!(HALF in [0 1 2 3] {
            let row = g + HALF * 8;
            if HALF * 8 < $rows && row < $some {
                let share = unsafe { SHARES[row] };
                let (gate, up) = ($gate[HALF / 2], $up[HALF / 2]);
                unsafe {
                    *results.add(row * 36 + column) = gated(gate[HALF % 2 * 2], up[HALF % 2 * 2], share);
                    *results.add(row * 36 + column + 1) = gated(gate[HALF % 2 * 2 + 1], up[HALF % 2 * 2 + 1], share);
                }
            }
        });
        thread::sync_threads();
        let mut row = warp;
        while row < $some {
            let value = unsafe { *results.add(row * 36 + lane) };
            let scale = scale_for(most_of_warp(value.abs()));
            let to = ($first_pair + row) * $inner + $part * 32;
            assert!(to + 32 <= $codes.len() && to / 32 < $scales.len());
            store_byte(unsafe { $codes.get_unchecked_mut(to + lane) }, code(value * inverse(scale)), $last);
            if lane == 0 {
                store_byte(unsafe { $scales.get_unchecked_mut(to / 32) }, scale, $last);
            }
            row += 4;
        }
    };
    (@room fixed $rows:literal) => {{
        static mut ROOM: SharedArray<u128, { $rows * WIDE + 32 * BURST }> = SharedArray::UNINIT;
        unsafe { &raw mut ROOM[0] as *mut Four }
    }};
    (@room given $rows:literal) => {
        DynamicSharedArray::<u128, 16>::get() as *mut Four
    };
}

/// The first two layers of all experts, first all of `w1` and then all of `w3`. `taken` counts the tasks, a tile of 32
/// outputs each, that were taken after the first of each block. With `some_of` only the experts listed there have
/// tasks.
macro_rules! first {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, at least $blocks:literal, $rows:literal rows $subs:tt,
        $burst:literal blocks a step,
        $room:ident $bytes:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: the blocks go round with their tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), dynamic_shared = $bytes, requires = (
                x.len() == 32 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u128], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, inner: u32, count: &[u32],
                taken: &[DeviceAtomicU32], some_of: &[u32],
            ) {
                const BURST: usize = $burst;
                const WIDE: usize = 2 * BURST;
                const STEPS: usize = W_ROW / BURST;
                static mut X_SCALES: SharedArray<u32, { $rows * (WIDE / 8) }> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $rows> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (first, last) = (evict_first(), evict_last());
                wait_for_kernel(EARLY);
                let experts = count[0] as i32;
                if experts <= 0 {
                    start_next_kernel(EARLY);
                    return;
                }
                let place = Place::here();
                let Place { thread, warp, lane, g, t } = place;
                let inner = inner as usize;
                let parts = inner / 32;
                let room = first_parts!(@room $room $rows);
                let weights = unsafe { room.add($rows * WIDE) };
                let (x_scales, its_rows) = unsafe { (&raw mut X_SCALES[0], &raw const ROWS[0]) };
                let mut task = thread::blockIdx_x() as usize;
                while task < experts as usize * parts {
                    let part = task % parts;
                    let at = if some_of.len() > 0 { some_of[task / parts] as usize } else { task / parts };
                    let from = starts[at] as usize;
                    let count = (starts[at + 1] as usize).saturating_sub(from);
                    if count > 0 {
                        let expert = active[at] as usize;
                        let (w1, w3) = (w1[expert], w3[expert]);
                        let left = part * 32 + warp * 8;
                        let policy = |done: usize| if done + $rows >= count { first } else { last };
                        let mut held = ask::<BURST>(w1, left, 0, lane, policy(0));
                        // With 32 blocks a step, a lane has all scales of a row of one layer. Else it has four of both.
                        let mut its = Packed::none();
                        let (mut its_1, mut its_3) = (Packed::none(), Packed::none());
                        if BURST == 16 {
                            its_1 = Packed::begin(s1[expert], array_of(o1, expert), left + g);
                            its_3 = Packed::begin(s3[expert], array_of(o3, expert), left + g);
                        } else if t == 0 {
                            its = Packed::row(s1[expert], array_of(o1, expert), left + g);
                        } else if t == 1 {
                            its = Packed::row(s3[expert], array_of(o3, expert), left + g);
                        }
                        let mut done = 0usize;
                        while done < count {
                            let some = (count - done).min($rows);
                            let policy = policy(done);
                            if done > 0 {
                                held = ask::<BURST>(w1, left, 0, lane, policy);
                                its.fetch(0);
                            }
                            let end = if some > 16 { $rows } else { $rows.min(16) };
                            first_parts!(@rows $rows, rows, shares, from + done, some, end, thread, room);
                            let (mut gate, mut up) = ([[0.0f32; 4]; 2], [[0.0f32; 4]; 2]);
                            unsafe { load_x::<WIDE>(x, x_scale, room, x_scales, its_rows, some, 0, thread) };
                            let mut four = if BURST == 16 { its_1.read(t * 4) } else { 0 };
                            unsafe { keep::<BURST>(weights, held, warp, lane) };
                            thread::sync_threads();
                            macro_rules! multiply {
                                ($sums:ident, $of:literal, $step:expr) => {
                                    let mut q = 0usize;
                                    while q < BURST / 4 {
                                        let of_w = if BURST == 16 {
                                            warp::shuffle(four, (g * 4 + q) as u32)
                                        } else {
                                            let mine = if t == $of { its.get($step, q) } else { ONES };
                                            warp::shuffle(mine, (g * 4 + $of) as u32)
                                        };
                                        first_parts!(@multiply $rows $subs, $sums, q, of_w, weights, room, some, place);
                                        q += 1;
                                    }
                                };
                            }
                            let mut step = 0usize;
                            while step < STEPS {
                                let more = step + 1 < STEPS;
                                let mut next = 0;
                                if more {
                                    held = ask::<BURST>(w1, left, step + 1, lane, policy);
                                    if BURST == 16 {
                                        next = its_1.read((step + 1) * BURST + t * 4);
                                    }
                                } else {
                                    held = ask::<BURST>(w3, left, 0, lane, policy);
                                    if BURST == 16 {
                                        next = its_3.read(t * 4);
                                    }
                                }
                                multiply!(gate, 0, step);
                                four = next;
                                thread::sync_threads();
                                if more && t == 0 {
                                    its.fetch(step + 1);
                                }
                                let then = if more { step + 1 } else { 0 };
                                unsafe {
                                    keep::<BURST>(weights, held, warp, lane);
                                    load_x::<WIDE>(x, x_scale, room, x_scales, its_rows, some, then, thread);
                                }
                                thread::sync_threads();
                                step += 1;
                            }
                            let mut step = 0usize;
                            while step < STEPS {
                                let more = step + 1 < STEPS;
                                let mut next = 0;
                                if more {
                                    held = ask::<BURST>(w3, left, step + 1, lane, policy);
                                    if BURST == 16 {
                                        next = its_3.read((step + 1) * BURST + t * 4);
                                    }
                                }
                                multiply!(up, 1, step);
                                four = next;
                                if more {
                                    thread::sync_threads();
                                    if t == 1 {
                                        its.fetch(step + 1);
                                    }
                                    unsafe {
                                        keep::<BURST>(weights, held, warp, lane);
                                        load_x::<WIDE>(x, x_scale, room, x_scales, its_rows, some, step + 1, thread);
                                    }
                                    thread::sync_threads();
                                }
                                step += 1;
                            }
                            thread::sync_threads();
                            first_parts!(@end $rows, gate, up, from + done, some, inner, part, room, place, codes,
                                scales,
                                last);
                            done += $rows;
                            if done < count {
                                thread::sync_threads();
                            }
                        }
                    }
                    thread::sync_threads();
                    if thread == 0 {
                        unsafe { TASK[0] = thread::gridDim_x() + taken[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    task = unsafe { TASK[0] } as usize;
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(first!(
    /// `rt_moe_decode_w1w3_p13c_k32pp_kernel` (:904), up to 8 rows at a time.
    first_8 | first_8_early, at least 3, 8 rows [0], 32 blocks a step, fixed 0));
twins!(first!(
    /// `rt_moe_decode_w1w3_p13c_k32pp_kernel` (:904), up to 16 rows at a time.
    first_16 | first_16_early, at least 3, 16 rows [0], 32 blocks a step, fixed 0));
first!(
    /// `rt_moe_prefill_w1w3_p15m_m32_kernel` (:1228), up to 32 rows at a time, with 48 KiB of dynamic shared memory.
    first_32, early false, at least 2, 32 rows [0 1], 32 blocks a step, given 49152);
twins!(first!(
    /// `rt_moe_decode_w1w3_p15i_k16seq_kernel` (:583): the same with shorter steps, so that more blocks fit.
    first_16_short | first_16_short_early, at least 4, 16 rows [0], 16 blocks a step, fixed 0));

#[cuda_module]
pub mod burst {
    use super::*;

    /// `rt_moe_decode_w1w3_p13c_k16_m8_kernel` (:313): both layers together, up to 8 rows at a time. Without `taken` a
    /// block's tasks are as far apart as there are blocks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    // Any grid: the blocks go round with their tasks until there are none.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 32 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
        w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
    ))]
    pub fn first_8_both(
        x: &[u128], x_scale: &[u128], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32], w1: &[&[u128]],
        s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]], mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>, inner: u32, count: &[u32], taken: &[DeviceAtomicU32],
    ) {
        const BURST: usize = 16;
        const WIDE: usize = 2 * BURST;
        const STEPS: usize = W_ROW / BURST;
        static mut ROOM: SharedArray<u128, 1280> = SharedArray::UNINIT;
        static mut X_SCALES: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut ROWS: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SHARES: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let experts = count[0] as i32;
        if experts <= 0 {
            return;
        }
        let place = Place::here();
        let Place { thread, warp, lane, g, t } = place;
        let (first, last) = (evict_first(), evict_last());
        let inner = inner as usize;
        let parts = inner / 32;
        let room = unsafe { &raw mut ROOM[0] as *mut Four };
        let (weights_1, weights_3) = unsafe { (room.add(8 * WIDE), room.add(8 * WIDE + 32 * BURST)) };
        let (x_scales, its_rows) = unsafe { (&raw mut X_SCALES[0], &raw const ROWS[0]) };
        let mut next = thread::blockIdx_x() as usize;
        loop {
            let mut task = next;
            if taken.len() > 0 {
                if thread == 0 {
                    unsafe { TASK[0] = taken[0].fetch_add(1, Relaxed) };
                }
                thread::sync_threads();
                task = unsafe { TASK[0] } as usize;
            }
            if task >= experts as usize * parts {
                break;
            }
            next += thread::gridDim_x() as usize;
            let (at, part) = (task / parts, task % parts);
            let from = starts[at] as usize;
            let count = (starts[at + 1] as usize).saturating_sub(from);
            if count > 0 {
                let expert = active[at] as usize;
                let (w1, w3) = (w1[expert], w3[expert]);
                let left = part * 32 + warp * 8;
                let its_1 = Packed::begin(s1[expert], array_of(o1, expert), left + g);
                let its_3 = Packed::begin(s3[expert], array_of(o3, expert), left + g);
                let mut done = 0usize;
                while done < count {
                    let some = (count - done).min(8);
                    let policy = if done + 8 >= count { first } else { last };
                    first_parts!(@rows 8, rows, shares, from + done, some, 8, thread, room);
                    let (mut gate, mut up) = ([[0.0f32; 4]; 2], [[0.0f32; 4]; 2]);
                    let mut step = 0usize;
                    while step < STEPS {
                        unsafe { load_x::<WIDE>(x, x_scale, room, x_scales, its_rows, some, step, thread) };
                        each!(R in [0 1 2 3] {
                            let row = R * 2 + lane / 16;
                            let from = (left + row) * W_ROW + step * BURST + lane % 16;
                            let to = (warp * 8 + row) * BURST + (lane % 16 ^ row);
                            let (a, b) = (load_16(&w1[from], policy), load_16(&w3[from], policy));
                            unsafe {
                                *weights_1.add(to) = Four(a);
                                *weights_3.add(to) = Four(b);
                            }
                        });
                        let k = step * BURST + t * 4;
                        let (four_1, four_3) = (its_1.read(k), its_3.read(k));
                        thread::sync_threads();
                        let (mut of_1, mut of_3) = ([0u32; 4], [0u32; 4]);
                        each!(Q in [0 1 2 3] {
                            of_1[Q] = warp::shuffle(four_1, (g * 4 + Q) as u32);
                            of_3[Q] = warp::shuffle(four_3, (g * 4 + Q) as u32);
                        });
                        each!(Q in [0 1 2 3] {
                            first_parts!(@multiply 8 [0], gate, Q, of_1[Q], weights_1, room, some, place);
                            first_parts!(@multiply 8 [0], up, Q, of_3[Q], weights_3, room, some, place);
                        });
                        thread::sync_threads();
                        step += 1;
                    }
                    first_parts!(@end 8, gate, up, from + done, some, inner, part, room, place, codes, scales, last);
                    done += 8;
                    if done < count {
                        thread::sync_threads();
                    }
                }
            }
            thread::sync_threads();
        }
    }
}

/// The weights of 32 columns of the last layer, of which a row has `BLOCKS` times 16 bytes.
#[inline(always)]
fn ask_columns<const BLOCKS: usize>(w: &[u128], left: usize, thread: usize, policy: u64) -> [[u32; 4]; 5] {
    let mut held = [[0u32; 4]; 5];
    each!(K in [0 1 2 3 4] {
        let at = K * 128 + thread;
        if at < 32 * BLOCKS {
            held[K] = load_16_past_l1(&w[left * BLOCKS + at], policy);
        }
    });
    held
}

/// Puts them into shared memory.
///
/// # Safety
/// `to` has shared memory for 32 rows of `BLOCKS` + 1 times 16 bytes, and no other thread uses it now.
#[inline(always)]
unsafe fn keep_columns<const BLOCKS: usize>(to: *mut Four, held: [[u32; 4]; 5], thread: usize) {
    each!(K in [0 1 2 3 4] {
        let at = K * 128 + thread;
        if at < 32 * BLOCKS {
            unsafe { *to.add(at / BLOCKS * (BLOCKS + 1) + at % BLOCKS) = Four(held[K]) };
        }
    });
}

/// Waits until it is the turn of pick `slot`. `shift` and `mask` say where the word has that.
#[inline(always)]
fn wait_for_turn(turn: &DeviceAtomicU32, slot: u32, shift: u32, mask: u32) {
    let mut ns = 16;
    while turn.load(Acquire) >> shift & mask != slot {
        pause(&mut ns);
    }
}

/// `rt_moe_decode_w2_fast_p13c_kernel` (:1564), and with `$waves` `rt_moe_decode_w2_wormhole_p15o_kernel`
/// (ds41_wormhole_roce.cuh:345): the last layer of all experts, `$rows` rows at a time, and the rows' sums with the
/// shared expert's results. `taken` counts the tasks, a tile of 64 columns each.
///
/// With `$waves` the sixth result of a row completes the sum, which goes right into the ring's send buffer. The columns
/// go in four waves, one after another, and whoever completes the last tile of a wave rings for it. With `quarters` a
/// wave has a part for each rank. `all` is the number of rows. With `apart` the two halves of a tile have turns of
/// their own, four bits each, for so few rows that the picks of one meet: the original has a template for that.
///
/// The original can also wait for the shared expert's results by a flag. No launch has one, so that is left out here.
macro_rules! last {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, at least $blocks:literal, inner $inner:literal,
        room $room:literal, $rows:literal rows $subs:tt,
        waves $waves:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: the blocks go round with their tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), rows.len() == slots.len(), w.len() == s.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32],
                w: &[&[u128]], s: &[&[u8]], o: &[&[u32]], mut sums: DisjointSlice<u128>, width: u32,
                taken: &[DeviceAtomicU32], rows: &[u32], slots: &[u8], shared: &[u128], turns: &[DeviceAtomicU32],
                all: u32, control: &[Control], ring: &[State], waves: &[Waves], slab: &[Word<u8>],
                quarters: bool, apart: bool,
            ) {
                const ROW: usize = $inner / 16;
                const BLOCKS: usize = $inner / 32;
                static mut ROOM: SharedArray<u128, { $rows * $room + 32 * (BLOCKS + 1) }> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u32, { $rows * 5 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, 320> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SLOTS: SharedArray<u8, $rows> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut COMPLETE: SharedArray<u32, 1> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let experts = count[0] as i32;
                let (width, all) = (width as usize, all as usize);
                if experts <= 0 || $waves && (all == 0 || ring[0].failed.get() != 0) {
                    wait_for_kernel(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let (mut slot, mut seq, mut send) = (0, 0, None);
                if $waves {
                    let state = &ring[0];
                    (slot, seq) = (state.wave_slot.get() as usize, state.wave_seq.get());
                    let buffer: Sink<Quad> = Slab(slab).at(state.send[slot].get()).cast();
                    send = Some(buffer);
                }
                let place = Place::here();
                let Place { thread, warp, lane, g, t } = place;
                let (first, last) = (evict_first(), evict_last());
                let parts = width / 64;
                // The tasks of a wave come together, and an expert's of these.
                let wide = if $waves { HIDDEN / 4 / 64 } else { parts };
                let experts = experts as usize;
                let tasks = if $waves { 4 * wide * experts } else { parts * experts };
                let room = unsafe { &raw mut ROOM[0] as *mut Four };
                let weights = unsafe { room.add($rows * $room) };
                let mut waited = false;
                let mut started = $rows > 8;
                loop {
                    let mut task = thread::blockIdx_x() as usize;
                    if started {
                        if thread == 0 {
                            let more = if $rows > 8 { 0 } else { thread::gridDim_x() };
                            unsafe { TASK[0] = more + taken[0].fetch_add(1, Relaxed) };
                        }
                        thread::sync_threads();
                        task = unsafe { TASK[0] } as usize;
                    }
                    started = true;
                    if task >= tasks {
                        break;
                    }
                    let (wave, rest) = (task / (wide * experts), task % (wide * experts));
                    let (at, part) = (rest / wide, wave * wide + rest % wide);
                    let from = starts[at] as usize;
                    let count = (starts[at + 1] as usize).saturating_sub(from);
                    let expert = active[at] as usize;
                    if count > 0 {
                        if thread < 64 {
                            let its = row_scales::<BLOCKS>(s[expert], array_of(o, expert), false, part * 64 + thread);
                            each!(K in [0 1 2 3 4] {
                                unsafe { W_SCALES[thread * 5 + K] = its[K] };
                            });
                        }
                        let w = w[expert];
                        let mut done = 0usize;
                        while done < count {
                            let some = (count - done).min($rows);
                            let policy = if done + $rows >= count { first } else { last };
                            let from = from + done;
                            if thread < some {
                                unsafe {
                                    ROWS[thread] = rows[from + thread];
                                    SLOTS[thread] = slots[from + thread];
                                }
                            }
                            // The first weights are on their way before the wait.
                            let mut held = ask_columns::<BLOCKS>(w, part * 64, thread, policy);
                            if EARLY && !waited {
                                wait_for_kernel(true);
                                waited = true;
                            }
                            let mut at = thread;
                            while at < some * ROW {
                                let (row, k) = (at / ROW, at % ROW);
                                let its = words(codes[(from + row) * ROW + k]);
                                unsafe { *room.add(row * $room + (k ^ row % 8)) = Four(its) };
                                at += 128;
                            }
                            // Rows past the end count as zeros.
                            let end = if $rows == 8 { 8 } else { some.next_multiple_of(16) };
                            let mut at = some * $room + thread;
                            while at < end * $room {
                                unsafe { *room.add(at) = Four([0; 4]) };
                                at += 128;
                            }
                            if thread < end {
                                let its = if thread < some {
                                    row_scales::<BLOCKS>(scales, &[], false, from + thread)
                                } else {
                                    [ONES; 5]
                                };
                                each!(K in [0 1 2 3 4] {
                                    unsafe { X_SCALES[thread * 5 + K] = its[K] };
                                });
                            }
                            unsafe { keep_columns::<BLOCKS>(weights, held, thread) };
                            thread::sync_threads();
                            if $waves && thread < 32 {
                                let its = thread < some && unsafe { SLOTS[thread] } as usize == PICKS - 1;
                                let its = warp::ballot(its).count_ones();
                                if thread == 0 {
                                    unsafe { COMPLETE[0] = its };
                                }
                            }
                            let mut of_x = [[0u32; 5]; 2];
                            each!(S in $subs {
                                if S * 16 < some {
                                    let row = S * 16 + if $rows > 8 && t % 2 == 1 { g + 8 } else { g };
                                    each!(K in [0 1 2 3 4] {
                                        of_x[S][K] = unsafe { X_SCALES[row * 5 + K] };
                                    });
                                }
                            });
                            let mut half = 0usize;
                            while half < 2 {
                                if half == 0 {
                                    held = ask_columns::<BLOCKS>(w, part * 64 + 32, thread, policy);
                                }
                                let mut results = [[0.0f32; 4]; 2];
                                let mut of_w = [0u32; 5];
                                each!(K in [0 1 2 3 4] {
                                    of_w[K] = unsafe { W_SCALES[(half * 32 + warp * 8 + g) * 5 + K] };
                                });
                                each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17] {
                                    if K < BLOCKS {
                                        let from = (warp * 8 + g) * (BLOCKS + 1) + K;
                                        let two = unsafe { eight(weights.add(from) as *const u32, t) };
                                        each!(S in $subs {
                                            if S * 16 < some {
                                                let row = S * 16 + if $rows > 8 { lane % 16 } else { lane % 8 };
                                                let from = row * $room + ((K * 2 + lane / 16) ^ row % 8);
                                                let scales = [of_x[S][K / 4], of_w[K / 4]];
                                                unsafe {
                                                    let x = ldmatrix_x4(room.add(from) as *const u32);
                                                    results[S] = mma_mixed(results[S], x, two, scales, (K % 4) as u16);
                                                }
                                            }
                                        });
                                    }
                                });
                                let (shift, mask) = if $waves && apart { (half as u32 * 4, 15) } else { (0, u32::MAX) };
                                if (half == 0 || $waves && apart) && thread < some {
                                    let (row, pick) = unsafe { (ROWS[thread] as usize, SLOTS[thread] as u32) };
                                    if pick > 0 {
                                        wait_for_turn(&turns[row * parts + part], pick, shift, mask);
                                    }
                                }
                                each!(S in $subs {
                                    if S * 16 < some {
                                        thread::sync_threads();
                                        let to = weights as *mut f32;
                                        let at = g * 36 + warp * 8 + t * 2;
                                        unsafe {
                                            *to.add(at) = results[S][0];
                                            *to.add(at + 1) = results[S][1];
                                            if $rows > 8 {
                                                *to.add(at + 8 * 36) = results[S][2];
                                                *to.add(at + 8 * 36 + 1) = results[S][3];
                                            }
                                        }
                                        thread::sync_threads();
                                        let its = S * 16 + thread / 8;
                                        if its < some {
                                            let from = thread / 8 * 36 + thread % 8 * 4;
                                            let four = unsafe { *(weights as *const f32).add(from).cast::<Four>() };
                                            let (row, pick) = unsafe { (ROWS[its] as usize, SLOTS[its] as usize) };
                                            let column = part * 64 + half * 32 + thread % 8 * 4;
                                            let to = (row * width + column) / 4;
                                            assert!(to < sums.len());
                                            let sum = unsafe { sums.get_unchecked_mut(to) };
                                            let done = $waves && pick == PICKS - 1;
                                            let so_far = if pick > 0 {
                                                load_16_cg(sum, if done { first } else { last })
                                            } else if shared.len() > 0 {
                                                words(shared[to])
                                            } else {
                                                [0; 4]
                                            };
                                            let it = add_four(so_far, four.0);
                                            if !done {
                                                store_16_cg(sum, whole(it), last);
                                            } else if let Some(send) = send {
                                                let to = place_in_four(quarters, all, row, column);
                                                send.store(to / 4, Quad(it[0], it[1], it[2], it[3]));
                                            }
                                        }
                                    }
                                });
                                if $waves && apart {
                                    thread::sync_threads();
                                    fence::threadfence();
                                    if thread < some {
                                        let (row, pick) = unsafe { (ROWS[thread] as usize, SLOTS[thread] as usize) };
                                        let turn = &turns[row * parts + part];
                                        if pick < PICKS - 1 {
                                            turn.fetch_add(1 << shift, Release);
                                        } else {
                                            turn.fetch_and(!(15 << shift), Release);
                                        }
                                    }
                                }
                                if half == 0 {
                                    thread::sync_threads();
                                    unsafe { keep_columns::<BLOCKS>(weights, held, thread) };
                                    thread::sync_threads();
                                }
                                half += 1;
                            }
                            let complete = if $waves { unsafe { COMPLETE[0] } } else { 0 };
                            if complete > 0 {
                                // The network card has to see what each thread has written.
                                fence::threadfence_system();
                                thread::sync_threads();
                            } else if !($waves && apart) {
                                thread::sync_threads();
                                fence::threadfence();
                            }
                            if !($waves && apart) && thread < some {
                                let (row, pick) = unsafe { (ROWS[thread] as usize, SLOTS[thread] as usize) };
                                let next = if pick < PICKS - 1 { pick as u32 + 1 } else { 0 };
                                turns[row * parts + part].store(next, Release);
                            }
                            if complete > 0 && thread == 0 {
                                let tiles = &waves[0].done[wave];
                                if tiles.fetch_add(complete, AcqRel) + complete == (all * wide) as u32 {
                                    tiles.store(0, Relaxed);
                                    fence::threadfence_system();
                                    control[0].slots[slot].wave_ready[wave].0.store(seq, Release);
                                }
                            }
                            done += $rows;
                            if done < count {
                                thread::sync_threads();
                            }
                        }
                    }
                    thread::sync_threads();
                }
                if EARLY && !waited {
                    wait_for_kernel(true);
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(last!(last_8 | last_8_early, at least 4, inner 576, room 40, 8 rows [0], waves false));
twins!(last!(last_16 | last_16_early, at least 4, inner 576, room 40, 16 rows [0], waves false));
last!(last_32, early false, at least 3, inner 576, room 40, 32 rows [0 1], waves false);
twins!(last!(last_512_8 | last_512_8_early, at least 4, inner 512, room 32, 8 rows [0], waves false));
twins!(last!(last_512_16 | last_512_16_early, at least 4, inner 512, room 32, 16 rows [0], waves false));
last!(last_512_32, early false, at least 3, inner 512, room 32, 32 rows [0 1], waves false);
twins!(last!(last_8_waves | last_8_waves_early, at least 4, inner 576, room 40, 8 rows [0], waves true));
twins!(last!(last_16_waves | last_16_waves_early, at least 4, inner 576, room 40, 16 rows [0], waves true));
last!(last_32_waves, early false, at least 3, inner 576, room 40, 32 rows [0 1], waves true);
twins!(last!(last_512_8_waves | last_512_8_waves_early, at least 4, inner 512, room 32, 8 rows [0], waves true));
twins!(last!(last_512_16_waves | last_512_16_waves_early, at least 4, inner 512, room 32, 16 rows [0], waves true));
last!(last_512_32_waves, early false, at least 3, inner 512, room 32, 32 rows [0 1], waves true);
