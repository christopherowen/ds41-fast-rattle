//! The experts of a prefill step, as ds41-fast's src/runtime/14_moe_prefill.cuh runs them. The lines below are of that
//! file. An expert has two layers `w1` and `w3`, whose product under the gate becomes e4m3 codes, and a layer `w2` that
//! multiplies these. The weights are e2m1 with a scale for 32 of them. An earlier kernel has made a list of `tiles`
//! tiles, each with some rows of an expert: number `tile_experts` of the active ones, from row `tile_rows` on.

use crate::each;
use crate::experts::{Packed, Place, array_of, eight, four, gated, row_scales};
use crate::tools::*;
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, barrier, cuda_module, fence, kernel, launch_bounds,
    launch_contract, thread, warp,
};
use ds41_common::{Grid, HIDDEN, inverse};

/// Blocks of 32 inner elements of the first layers. A row of the weights has as many times 16 bytes.
const BLOCKS: usize = HIDDEN / 32;
/// The same for the last layer.
const CODED: usize = 18;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// `rt_moe_prefill_w1w3_a4_kernel` (:13): the first two layers for a tile of `$rows` rows and 96 outputs. A step takes
/// 128 of the inner elements. The kernel multiplies one step while the next one arrives. A warp has 32 of the outputs,
/// so that it finds their scale by itself. The caller gives 40960 bytes of shared memory for 64 rows, or 57344 for 128.
macro_rules! up_wide {
    ($name:ident, $rows:literal rows $subs:tt, $bytes:literal bytes) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(384, 1)]
            // No grid in the contract for the tiles: a kernel before counts them, and only the launch knows the most.
            #[launch_contract(domain = 2, coordinates = u32, block = (384, 1, 1), dynamic_shared = $bytes, requires = (
                x.len() == 8 * x_scale.len(), rows.len() == shares.len(), 2 * codes.len() == scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(), tile_experts.len() == tile_rows.len(),
                inner <= 96 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u32], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                tile_experts: &[u32], tile_rows: &[u32], tiles: &[u32], w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]],
                w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]], mut codes: DisjointSlice<u128, Grid>,
                mut scales: DisjointSlice<u8, Grid>, inner: u32,
            ) {
                const COLUMNS: usize = 96;
                const STEPS: usize = BLOCKS / 4;
                const W: usize = 2 * $rows * 8;
                const SECOND: usize = 2 * COLUMNS * 4;
                static mut X_SCALES: SharedArray<u32, { 2 * $rows }, 16> = SharedArray::UNINIT;
                static mut SCALES_1: SharedArray<u32, 192, 16> = SharedArray::UNINIT;
                static mut SCALES_3: SharedArray<u32, 192, 16> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $rows> = SharedArray::UNINIT;
                let _ = launch;
                let inner = inner as usize;
                let part = thread::blockIdx_x() as usize;
                let tile = thread::blockIdx_y() as usize;
                if tile as i32 >= tiles[0] as i32 {
                    return;
                }
                let expert = tile_experts[tile] as usize;
                let skipped = tile_rows[tile] as usize;
                let (from, end) = (starts[expert] as usize + skipped, starts[expert + 1] as usize);
                if from >= end {
                    return;
                }
                let some = (end - from).min($rows);
                let more = end - from > $rows;
                let expert = active[expert] as usize;
                let (w1, w3) = (w1[expert], w3[expert]);
                let room = DynamicSharedArray::<u128, 16>::get();
                let Place { thread, warp, lane, g, t } = Place::here();
                let (top, left) = (warp / 3 * ($rows / 4), warp % 3 * 32);
                let first_column = part * COLUMNS;
                let (first, last) = (evict_first(), evict_last());
                let of_x = if part + 1 < inner / COLUMNS { last } else { first };
                let (mut of_1, mut of_3) = (Packed::none(), Packed::none());
                if thread < COLUMNS {
                    of_1 = Packed::begin(s1[expert], array_of(o1, expert), first_column + thread);
                    of_3 = Packed::begin(s3[expert], array_of(o3, expert), first_column + thread);
                }
                if thread < $rows {
                    let (mut row, mut share) = (u32::MAX, 0.0);
                    if thread < some {
                        (row, share) = (rows[from + thread], shares[from + thread]);
                    }
                    unsafe {
                        ROWS[thread] = row;
                        SHARES[thread] = share;
                    }
                }
                thread::sync_threads();

                macro_rules! ask {
                    ($step:expr, $half:expr) => {
                        let (step, half): (usize, usize) = ($step, $half);
                        let mut at = thread;
                        while at < $rows * 8 {
                            let (row, k) = (at / 8, at % 8);
                            let to = unsafe { room.add((half * $rows + row) * 8 + (k ^ row % 8)) };
                            let row = unsafe { ROWS[row] };
                            if row != u32::MAX {
                                let from = &x[row as usize * (2 * BLOCKS) + step * 8 + k];
                                unsafe { copy_16(to as *mut u32, from, of_x) };
                            } else {
                                unsafe { *to = 0 };
                            }
                            at += 384;
                        }
                        // The first half of a line of the L2 cache stays there for the next step.
                        let (row, k) = (thread / 4, thread % 4);
                        let at = (first_column + row) * BLOCKS + step * 4 + k;
                        let (from_1, from_3) = (&w1[at], &w3[at]);
                        unsafe {
                            let to = room.add(W + (half * COLUMNS + row) * 4 + (k ^ row / 2 % 4));
                            if more || step % 2 == 1 {
                                let policy = if more { last } else { first };
                                copy_16(to as *mut u32, from_1, policy);
                                copy_16(to.add(SECOND) as *mut u32, from_3, policy);
                            } else {
                                cp_async_cg_16(to as *mut u32, from_1 as *const u128 as *const u32);
                                cp_async_cg_16(to.add(SECOND) as *mut u32, from_3 as *const u128 as *const u32);
                            }
                            cp_async_commit_group();
                        }
                        if thread < $rows {
                            let row = unsafe { ROWS[thread] };
                            let its = if row != u32::MAX { x_scale[row as usize * STEPS + step] } else { ONES };
                            unsafe { X_SCALES[half * $rows + thread] = its };
                        }
                        if thread < COLUMNS {
                            let (its_1, its_3) = (of_1.read(step * 4), of_3.read(step * 4));
                            unsafe {
                                SCALES_1[half * COLUMNS + thread] = its_1;
                                SCALES_3[half * COLUMNS + thread] = its_3;
                            }
                        }
                    };
                }
                let mut gate = [[[0.0f32; 4]; 4]; $rows / 64];
                let mut up = [[[0.0f32; 4]; 4]; $rows / 64];
                ask!(0, 0);
                unsafe { cp_async_wait_all() };
                thread::sync_threads();
                let mut step = 0usize;
                while step < STEPS {
                    let half = step % 2;
                    if step + 1 < STEPS {
                        ask!(step + 1, half ^ 1);
                    }
                    if top < some {
                        let mut of_rows = [0u32; $rows / 64];
                        each!(S in $subs {
                            let row = top + S * 16 + if t % 2 == 1 { g + 8 } else { g };
                            of_rows[S] = unsafe { X_SCALES[half * $rows + row] };
                        });
                        each!(K in [0 1 2 3] {
                            let mut its = [[0u32; 4]; $rows / 64];
                            each!(S in $subs {
                                let row = top + S * 16 + lane % 16;
                                let at = (half * $rows + row) * 8 + ((K * 2 + lane / 16) ^ row % 8);
                                its[S] = unsafe { ldmatrix_x4(room.add(at) as *const u32) };
                            });
                            each!(J in [0 1 2 3] {
                                let column = left + J * 8 + g;
                                let at = W + (half * COLUMNS + column) * 4 + (K ^ column / 2 % 4);
                                let column = half * COLUMNS + column;
                                unsafe {
                                    let two_1 = eight(room.add(at) as *const u32, t);
                                    let two_3 = eight(room.add(at + SECOND) as *const u32, t);
                                    let scale_1 = SCALES_1[column] >> (K * 8) & 0xFF;
                                    let scale_3 = SCALES_3[column] >> (K * 8) & 0xFF;
                                    each!(S in $subs {
                                        let of_row = of_rows[S] >> (K * 8) & 0xFF;
                                        gate[S][J] = mma_mixed(gate[S][J], its[S], two_1, [of_row, scale_1], 0);
                                        up[S][J] = mma_mixed(up[S][J], its[S], two_3, [of_row, scale_3], 0);
                                    });
                                }
                            });
                        });
                    }
                    if step + 1 < STEPS {
                        unsafe { cp_async_wait_all() };
                        thread::sync_threads();
                    }
                    step += 1;
                }
                thread::sync_threads();

                // A group of four lanes has the 32 results of a row.
                let results = room as *mut u16;
                if top < some {
                    each!(S in $subs {
                        each!(H in [0 1] {
                            let row = top + S * 16 + H * 8 + g;
                            let share = if row < some { unsafe { SHARES[row] } } else { 0.0 };
                            let mut values = [[0.0f32; 2]; 4];
                            let mut most = 0.0f32;
                            each!(J in [0 1 2 3] {
                                each!(E in [0 1] {
                                    values[J][E] = gated(gate[S][J][H * 2 + E], up[S][J][H * 2 + E], share);
                                    most = most.max(values[J][E].abs());
                                });
                            });
                            each!(FAR in [1 2] {
                                most = most.max(warp::shuffle_xor_f32_sync(u32::MAX, most, FAR as u32));
                            });
                            let scale = scale_for(most);
                            let by = inverse(scale);
                            if row < some {
                                each!(J in [0 1 2 3] {
                                    let two = code(values[J][0] * by) | code(values[J][1] * by) << 8;
                                    unsafe { *results.add(row * (COLUMNS / 2) + left / 2 + J * 4 + t) = two as u16 };
                                });
                                if t == 0 {
                                    let to = ((from + row) * inner + first_column + left) / 32;
                                    assert!(to < scales.len());
                                    store_byte(unsafe { scales.get_unchecked_mut(to) }, scale, first);
                                }
                            }
                        });
                    });
                }
                thread::sync_threads();
                let mut at = thread;
                while at < some * (COLUMNS / 16) {
                    let (row, k) = (at / (COLUMNS / 16), at % (COLUMNS / 16));
                    let to = ((from + row) * inner + first_column) / 16 + k;
                    assert!(to < codes.len());
                    store_16(unsafe { codes.get_unchecked_mut(to) }, unsafe { *room.add(at) }, first);
                    at += 384;
                }
            }
        }
    };
}
up_wide!(up_wide_64, 64 rows [0], 40960 bytes);
up_wide!(up_wide_128, 128 rows [0 1], 57344 bytes);

/// Two times four sums.
#[inline(always)]
fn added(a: [u32; 4], b: u128) -> u128 {
    let b = words(b);
    let mut sum = [0u32; 4];
    each!(E in [0 1 2 3] { sum[E] = (f32::from_bits(a[E]) + f32::from_bits(b[E])).to_bits(); });
    whole(sum)
}

/// `rt_moe_prefill_w2_c4_k128_kernel` (:691): the last layer for codes of 576 columns, and the sum over a row's six
/// experts. The blocks take tiles of `$rows` rows and 256 outputs from a counter, for `across` times 256 outputs from
/// tile `first_tile` on. `turns` says for a row and tile which of the six picks comes next, so that the sum has the
/// order of the experts. `band` has the sums until the last pick. It writes them to `y`, whose rows are `stride` apart
/// and begin at output `base`. The shared expert's results come first: from `shared`, or they are in `band` already.
/// The caller gives 49152 bytes of shared memory for 64 rows, or 65536 for 128.
macro_rules! down_wide {
    ($name:ident, $rows:literal rows $subs:tt, $turns:tt, $bytes:literal bytes) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(512, 1)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = $bytes, requires = (
                codes.len() == 2 * scales.len(), rows.len() == slots.len(), w.len() == s.len(),
                tile_experts.len() == tile_rows.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], rows: &[u32], slots: &[u8], starts: &[u32], active: &[u32],
                tile_experts: &[u32], tile_rows: &[u32], tiles: &[u32], w: &[&[u128]], s: &[&[u8]], o: &[&[u32]],
                shared: &[u128], mut band: DisjointSlice<u128>, turns: &[DeviceAtomicU32], mut y: DisjointSlice<u128>,
                counts: &[DeviceAtomicU32], width: u32, first_tile: u32, across: u32, stride: u32, base: u32,
                shared_in_band: bool,
            ) {
                const COLUMNS: usize = 256;
                const STEPS: usize = 5;
                const W: usize = 2 * $rows * 8;
                // The rows of results that shared memory has room for.
                const HELD: usize = $rows / 2;
                static mut X_SCALES: SharedArray<u32, { 2 * $rows }, 16> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, 512, 16> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SLOTS: SharedArray<u8, $rows> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (width, across) = (width as usize / 4, across as usize);
                let (stride, base) = (if stride as i32 > 0 { stride as usize / 4 } else { width }, base as usize);
                let tasks = (tiles[0] as i32).max(0) as usize * across;
                let room = DynamicSharedArray::<u128, 16>::get();
                let Place { thread, warp, lane, g, t } = Place::here();
                let (high, left) = (warp / 4, warp % 4 * 64);
                let top = high * ($rows / 4);
                let (first, last) = (evict_first(), evict_last());
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= tasks {
                        break;
                    }
                    let (tile, part) = (task / across, task % across);
                    let expert = tile_experts[tile] as usize;
                    let from = starts[expert] as usize + tile_rows[tile] as usize;
                    let some = (starts[expert + 1] as usize - from).min($rows);
                    let expert = active[expert] as usize;
                    let first_column = (first_tile as usize + part) * COLUMNS;
                    if thread < some {
                        let (row, slot) = (rows[from + thread], slots[from + thread]);
                        unsafe {
                            ROWS[thread] = row;
                            SLOTS[thread] = slot;
                        }
                    }
                    let w = w[expert];
                    let mut its_scales = [ONES; 5];
                    if thread < COLUMNS {
                        its_scales = row_scales::<CODED>(s[expert], array_of(o, expert), false, first_column + thread);
                    }
                    // The last step only has half as much.
                    macro_rules! ask {
                        ($step:expr, $half:expr) => {
                            let (step, half): (usize, usize) = ($step, $half);
                            let many = if step < 4 { 8 } else { 4 };
                            let mut at = thread;
                            while at < $rows * many {
                                let (row, k) = (at / many, at % many);
                                unsafe {
                                    let to = room.add((half * $rows + row) * 8 + (k ^ row % 8));
                                    if row < some {
                                        let its = &codes[(from + row) * (2 * CODED) + step * 8 + k];
                                        copy_16(to as *mut u32, its, first);
                                    } else {
                                        *to = 0;
                                    }
                                }
                                at += 512;
                            }
                            let many = many / 2;
                            let mut at = thread;
                            while at < COLUMNS * many {
                                let (row, k) = (at / many, at % many);
                                let its = &w[(first_column + row) * CODED + step * 4 + k];
                                unsafe {
                                    let to = room.add(W + (half * COLUMNS + row) * 4 + (k ^ row / 2 % 4));
                                    copy_16(to as *mut u32, its, first);
                                }
                                at += 512;
                            }
                            unsafe { cp_async_commit_group() };
                            if thread < $rows {
                                let mut its = ONES;
                                if thread < some {
                                    let at = (from + thread) * CODED + step * 4;
                                    its = if step < 4 {
                                        four(scales, at)
                                    } else {
                                        scales[at] as u32 | (scales[at + 1] as u32) << 8 | 0x7F7F_0000
                                    };
                                }
                                unsafe { X_SCALES[half * $rows + thread] = its };
                            }
                            if thread < COLUMNS {
                                let mut its = its_scales[4];
                                each!(Q in [0 1 2 3] {
                                    if step == Q {
                                        its = its_scales[Q];
                                    }
                                });
                                unsafe { W_SCALES[half * COLUMNS + thread] = its };
                            }
                        };
                    }
                    let mut sums = [[[0.0f32; 4]; 8]; $rows / 64];
                    ask!(0, 0);
                    unsafe { cp_async_wait_all() };
                    thread::sync_threads();
                    let mut step = 0usize;
                    while step < STEPS {
                        let half = step % 2;
                        if step + 1 < STEPS {
                            ask!(step + 1, half ^ 1);
                        }
                        if top < some {
                            let mut of_rows = [0u32; $rows / 64];
                            each!(S in $subs {
                                let row = top + S * 16 + if t % 2 == 1 { g + 8 } else { g };
                                of_rows[S] = unsafe { X_SCALES[half * $rows + row] };
                            });
                            let blocks = if step < 4 { 4 } else { 2 };
                            let mut k = 0usize;
                            while k < blocks {
                                let mut its = [[0u32; 4]; $rows / 64];
                                each!(S in $subs {
                                    let row = top + S * 16 + lane % 16;
                                    let at = (half * $rows + row) * 8 + ((k * 2 + lane / 16) ^ row % 8);
                                    its[S] = unsafe { ldmatrix_x4(room.add(at) as *const u32) };
                                });
                                each!(J in [0 1 2 3 4 5 6 7] {
                                    let column = left + J * 8 + g;
                                    let at = W + (half * COLUMNS + column) * 4 + (k ^ column / 2 % 4);
                                    unsafe {
                                        let two = eight(room.add(at) as *const u32, t);
                                        let of_column = W_SCALES[half * COLUMNS + column] >> (k * 8) & 0xFF;
                                        each!(S in $subs {
                                            let of_row = of_rows[S] >> (k * 8) & 0xFF;
                                            sums[S][J] = mma_mixed(sums[S][J], its[S], two, [of_row, of_column], 0);
                                        });
                                    }
                                });
                                k += 1;
                            }
                        }
                        if step + 1 < STEPS {
                            unsafe { cp_async_wait_all() };
                            thread::sync_threads();
                        }
                        step += 1;
                    }
                    thread::sync_threads();

                    let results = room as *mut f32;
                    let mut half = 0usize;
                    while half < 2 && half * HELD < some {
                        let before = half * HELD;
                        let held = (some - before).min(HELD);
                        if high / 2 == half {
                            each!(S in $subs {
                                each!(H in [0 1] {
                                    let row = high % 2 * ($rows / 4) + S * 16 + H * 8 + g;
                                    if row < held {
                                        each!(J in [0 1 2 3 4 5 6 7] {
                                            let to = row * COLUMNS + left + J * 8 + t * 2;
                                            unsafe {
                                                *results.add(to) = sums[S][J][H * 2];
                                                *results.add(to + 1) = sums[S][J][H * 2 + 1];
                                            }
                                        });
                                    }
                                });
                            });
                        }
                        thread::sync_threads();

                        // A warp adds whole rows of the tile to the sums, when it is their turn.
                        let mut open = false;
                        each!(R in $turns {
                            let row = warp + R * 16;
                            if row < held {
                                let (its_row, slot) =
                                    unsafe { (ROWS[before + row] as usize, SLOTS[before + row] as u32) };
                                let turn = &turns[its_row * across + part];
                                let (mut a, mut b) =
                                    unsafe { (*room.add(row * 64 + lane), *room.add(row * 64 + lane + 32)) };
                                if lane == 0 {
                                    while turn.load(Acquire) != slot {
                                        unsafe { barrier::nanosleep(256) };
                                    }
                                }
                                warp::sync_mask(u32::MAX);
                                let at = (its_row * across + part) * 64 + lane;
                                assert!(at + 32 < band.len());
                                if slot == 0 && !shared_in_band {
                                    if shared.len() > 0 {
                                        let from = its_row * width + first_column / 4 + lane;
                                        let more_a = load_16_cg(&shared[from], first);
                                        let more_b = load_16_cg(&shared[from + 32], first);
                                        (a, b) = (added(more_a, a), added(more_b, b));
                                    }
                                } else {
                                    let policy = if slot < 5 { last } else { first };
                                    let old_a = load_16_cg(unsafe { band.get_unchecked_mut(at) }, policy);
                                    let old_b = load_16_cg(unsafe { band.get_unchecked_mut(at + 32) }, policy);
                                    (a, b) = (added(old_a, a), added(old_b, b));
                                }
                                if slot < 5 {
                                    open = true;
                                    store_16_cg(unsafe { band.get_unchecked_mut(at) }, a, last);
                                    store_16_cg(unsafe { band.get_unchecked_mut(at + 32) }, b, last);
                                } else {
                                    let to = its_row * stride + (first_column - base) / 4 + lane;
                                    assert!(to + 32 < y.len());
                                    store_16_cg(unsafe { y.get_unchecked_mut(to) }, a, first);
                                    store_16_cg(unsafe { y.get_unchecked_mut(to + 32) }, b, first);
                                    if lane == 0 {
                                        turn.store(0, Relaxed);
                                    }
                                }
                            }
                        });
                        if open {
                            fence::threadfence();
                            warp::sync_mask(u32::MAX);
                            if lane == 0 {
                                each!(R in $turns {
                                    let row = warp + R * 16;
                                    if row < held {
                                        let (its_row, slot) =
                                            unsafe { (ROWS[before + row] as usize, SLOTS[before + row] as u32) };
                                        if slot < 5 {
                                            turns[its_row * across + part].store(slot + 1, Release);
                                        }
                                    }
                                });
                            }
                        }
                        thread::sync_threads();
                        half += 1;
                    }
                    thread::sync_threads();
                }
            }
        }
    };
}
down_wide!(down_wide_64, 64 rows [0], [0 1], 49152 bytes);
down_wide!(down_wide_128, 128 rows [0 1], [0 1 2 3], 65536 bytes);
