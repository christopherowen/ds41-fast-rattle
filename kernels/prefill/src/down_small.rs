//! The second half of the experts for chunks of some hundred rows, in which an expert has only a few: 32 rows times 64
//! columns, in blocks of 128 threads so that three of them fit on a processor. The sums are added up as in down.rs.
//!
//! The lines are those of ds41-fast's include/ds41_ced_w2_tiled.cuh.

use crate::experts::*;
use crate::prim::{evict_first, evict_last, load4, mma_codes, mma_mixed, store4_cg, sync_any};
use crate::{cast, each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::barrier::nanosleep;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use ds41_common::{NOTHING, Quad};

/// Rows that a block has in shared memory, and the columns of a task and of each of its two parts.
const ROWS: usize = 32;
const WIDE: usize = 64;
const PART: usize = 32;
/// 16 bytes of the 576 codes of a row and of the 288 bytes of a column's weights, and how far apart they are in shared
/// memory, so that the lanes read from different banks.
const CODES: usize = 36;
const CODES_APART: usize = 40;
const WEIGHTS: usize = 18;
const WEIGHTS_APART: usize = 19;
/// Outputs of a part, and how far apart its rows are.
const OUT_APART: usize = 36;
/// The shared expert's tile has as many rows and columns, and steps of 64 inner elements.
const SHARED: usize = 64;
const SHARED_STEPS: usize = 9;
const SHARED_APART: usize = 68;
/// Where the scales for that are in shared memory, behind its outputs.
const SHARED_SCALES: usize = SHARED * SHARED_APART;

macro_rules! down_32_by_64_kernel {
    ($name:ident, $chunks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            const CHUNKS: usize = $chunks;
            const ROW_CODES: usize = CHUNKS * CODES;
            const ROW_WEIGHTS: usize = CHUNKS * WEIGHTS;

            /// `rt_ced_w2_direct_mr_p24b_kernel` (:285), generalized over `CHUNKS` 576-wide inner chunks (`1` = TP4
            /// 576, `2` = TP2 1152, exact 0-ULP accumulation in identical shared memory).
            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                rows.len() == slots.len(), tile_row.len() == tile_expert.len(), count.len() == 1, next.len() == 1,
                w.len() == w_scales.len(), stride > 0, most > 0,
            ))]
            pub fn $name(
        x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], active: &[u32], tile_expert: &[u32],
        tile_row: &[u32], count: &[u32], w: &[&[Quad]], w_scales: &[&[u8]], w_offsets: &[&[u32]], outside: &[Quad],
        in_band: bool, mut band: DisjointSlice<Quad>, turns: &[DeviceAtomicU32], mut own: DisjointSlice<Quad>,
        next: &[DeviceAtomicU32], width: u32, band_from: u32, stride: u32, split: [u32; 5], reserved: &[Reservation],
        which: u32, mut slab: DisjointSlice<Quad>, most: u32, drop_sums: bool, shared_x: &[Quad],
        shared_x_scales: &[u16], shared_w: &[Quad], shared_w_scales: &[u16],
    ) {
        static mut P: SharedArray<u32, { ROWS * CODES_APART * 4 }, 16> = SharedArray::UNINIT;
        static mut W: SharedArray<u32, { PART * WEIGHTS_APART * 4 }, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u32, { ROWS * 5 }, 16> = SharedArray::UNINIT;
        static mut OF_W: SharedArray<u32, { WIDE * 5 }> = SharedArray::UNINIT;
        static mut ROW: SharedArray<u32, ROWS> = SharedArray::UNINIT;
        static mut SLOT: SharedArray<u8, ROWS> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 2> = SharedArray::UNINIT;
        static mut SEND: SharedArray<u64, 1> = SharedArray::UNINIT;

        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let (width, band_from, stride) = (width as usize, band_from as usize, stride as usize);
        let split = Split::new(split);
        let (first, last) = (evict_first(), evict_last());

        // Only what the reservation says. Whether the ring has failed is checked when the rows are sent.
        if thread == 0 {
            let (mut rank, mut send) = (0, 0);
            if reserved.len() > 0 {
                let it = &reserved[which as usize % SLOTS];
                rank = it.rank;
                send = if it.ok != 0 { it.send } else { 0 };
            }
            unsafe {
                TASK[1] = rank;
                SEND[0] = send;
            }
        }
        thread::sync_threads();

        let shared_rows = shared_x.len() / ROW_CODES;
        let fused = shared_rows > 0;
        let shared_tiles = (shared_rows + SHARED - 1) / SHARED;
        let tiles = stride / WIDE;
        let all = (shared_tiles + count[0] as usize) * tiles;
        loop {
            if thread == 0 {
                unsafe { TASK[0] = next[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            let task = unsafe { TASK[0] } as usize;
            if task >= all {
                break;
            }
            let nth = if tiles == 16 { task / 16 } else { task / tiles };
            let tile = task - nth * tiles;
            let first_column = band_from + tile * WIDE;

            if nth < shared_tiles {
                let from = nth * SHARED;
                let here = (shared_rows - from).min(SHARED);
                let x_from = &raw const shared_x[from * ROW_CODES..(from + here) * ROW_CODES][0];
                let w_from = &raw const shared_w[first_column * ROW_CODES..(first_column + WIDE) * ROW_CODES][0];
                let (top, left) = (warp / 2 * 32, warp % 2 * 32);
                let mut sums = [[[0.0f32; 4]; 4]; 2];
                let mut chunk = 0usize;
                while chunk < CHUNKS {
                    let c_off = chunk * CODES;
                    // The first 64 rows of a step are codes, and the others are columns of weights.
                    macro_rules! ask {
                        ($step:expr) => {
                            let step: usize = $step;
                            each!(I in [0 1 2 3] {
                                let (row, part) = (thread / 4 + I * 32, thread % 4);
                                // SAFETY: the rows from `x_from` and from `w_from` on are checked above.
                                unsafe {
                                    let to = cast!(P, Quad, 4, (step % 2 * 128 + row) * 4 + (part ^ row % 4));
                                    if I >= 2 {
                                        copy4_plain(to, &*w_from.add((row - 64) * ROW_CODES + c_off + step * 4 + part));
                                    } else if row < here {
                                        copy4_plain(to, &*x_from.add(row * ROW_CODES + c_off + step * 4 + part));
                                    } else {
                                        *to = NOTHING;
                                    }
                                }
                            });
                            unsafe { cp_async_commit_group() };
                        };
                    }
                    ask!(0);
                    if thread < SHARED + 2 {
                        let mut its = [ONES; 5];
                        if thread >= SHARED {
                            its = of_row_chunk::<CHUNKS>(shared_w_scales, first_column / 32 + thread - SHARED, chunk);
                        } else if thread < here {
                            its = of_row_chunk::<CHUNKS>(shared_x_scales, from + thread, chunk);
                        }
                        each!(K in [0 1 2 3 4] {
                            unsafe { P[SHARED_SCALES + thread * 5 + K] = its[K] };
                        });
                    }
                    let mut step = 0usize;
                    while step < SHARED_STEPS {
                        unsafe { cp_async_wait_group(0) };
                        thread::sync_threads();
                        if step + 1 < SHARED_STEPS {
                            ask!(step + 1);
                        }
                        let panel = step % 2 * 128;
                        each!(K in [0 1] {
                            let shift = step % 2 * 16 + K * 8;
                            let of_w =
                                unsafe { P[SHARED_SCALES + (SHARED + left / 32) * 5 + step / 2] } >> shift & 255;
                            let mut b = [[0u32; 2]; 4];
                            each!(J in [0 1] {
                                let row = SHARED + left + J * 16 + lane % 8 + lane / 16 * 8;
                                let its = unsafe {
                                    let quad = (panel + row) * 4 + ((K * 2 + lane / 8 % 2) ^ row % 4);
                                    wmma::ldmatrix_x4(cast!(P, u32, 1, quad * 4))
                                };
                                b[J * 2] = [its[0], its[1]];
                                b[J * 2 + 1] = [its[2], its[3]];
                            });
                            each!(I in [0 1] {
                                let row = top + I * 16 + lane % 16;
                                let of_x =
                                    unsafe { P[SHARED_SCALES + (top + I * 16 + g + t % 2 * 8) * 5 + step / 2] };
                                let of_x = of_x >> shift & 255;
                                let a = unsafe {
                                    let quad = (panel + row) * 4 + ((K * 2 + lane / 16) ^ row % 4);
                                    wmma::ldmatrix_x4(cast!(P, u32, 1, quad * 4))
                                };
                                each!(J in [0 1 2 3] {
                                    sums[I][J] = unsafe { mma_codes(sums[I][J], a, b[J], of_x, of_w) };
                                });
                            });
                        });
                        step += 1;
                    }
                    chunk += 1;
                    if chunk < CHUNKS {
                        thread::sync_threads();
                    }
                }
                thread::sync_threads();
                each!(I in [0 1] {
                    each!(J in [0 1 2 3] {
                        each!(H in [0 1] {
                            let at = (top + I * 16 + H * 8 + g) * SHARED_APART + left + J * 8 + t * 2;
                            unsafe { keep2(cast!(P, [f32; 2], 1, at), sums[I][J][H * 2], sums[I][J][H * 2 + 1]) };
                        });
                    });
                });
                thread::sync_threads();
                let part = thread % 16;
                let mut row = thread / 16;
                while row < here {
                    let to = place!(band, ((from + row) * stride + tile * WIDE) / 4 + part, 1);
                    unsafe { store4_cg(to, *cast!(P, Quad, 1, row * SHARED_APART + part * 4), last) };
                    row += 8;
                }
                fence::threadfence();
                thread::sync_threads();
                if thread < here {
                    turns[(from + thread) * tiles + tile].store(1, Release);
                }
                thread::sync_threads();
                continue;
            }

            let nth = nth - shared_tiles;
            let which_expert = tile_expert[nth] as usize;
            let from = tile_row[nth] as usize;
            let start = starts[which_expert] as usize;
            let its = starts[which_expert + 1] as usize - start;
            if from >= its {
                continue;
            }
            let expert = active[which_expert] as usize;
            let w_from = &raw const w[expert][first_column * ROW_WEIGHTS..(first_column + WIDE) * ROW_WEIGHTS][0];
            if CHUNKS == 1 && thread < WIDE {
                let its = of_column_chunk::<CHUNKS>(w_scales[expert], array_of(w_offsets, expert), first_column + thread, 0);
                each!(K in [0 1 2 3 4] {
                    unsafe { OF_W[thread * 5 + K] = its[K] };
                });
            }
            // The weights of 32 columns for one 576-wide chunk.
            macro_rules! load {
                ($to:ident, $part:expr, $chunk:expr) => {
                    each!(K in [0 1 2 3 4] {
                        let at = K * 128 + thread;
                        if at < PART * WEIGHTS {
                            let (col, b) = (at / WEIGHTS, at % WEIGHTS);
                            // SAFETY: the columns from `w_from` on are checked above.
                            $to[K] = load4_past_l1(
                                unsafe { &*w_from.add(($part * PART + col) * ROW_WEIGHTS + $chunk * WEIGHTS + b) },
                                first,
                            );
                        }
                    });
                };
            }
            macro_rules! keep {
                ($from:ident) => {
                    each!(K in [0 1 2 3 4] {
                        let at = K * 128 + thread;
                        if at < PART * WEIGHTS {
                            unsafe { *cast!(W, Quad, 4, at / WEIGHTS * WEIGHTS_APART + at % WEIGHTS) = $from[K] };
                        }
                    });
                };
            }
            let (mut w_first, mut w_second) = ([NOTHING; 5], [NOTHING; 5]);
            if CHUNKS == 1 {
                load!(w_first, 0, 0);
            }

            let end = its.min(from.saturating_add(most as usize));
            let mut begin = from;
            while begin < end {
                let here = (its - begin).min(ROWS);
                let from_pair = start + begin;
                if thread < ROWS {
                    let (mut row, mut slot) = (0, 0);
                    if thread < here {
                        row = rows[from_pair + thread];
                        slot = slots[from_pair + thread];
                    }
                    unsafe {
                        ROW[thread] = row;
                        SLOT[thread] = slot;
                    }
                }
                let live = (here + 15) / 16;
                let column = warp * 8 + g;
                let mut part = 0usize;
                while part < 2 {
                    if CHUNKS == 1 && part == 0 && begin == from {
                        load!(w_second, 1, 0);
                    }
                    let mut sums = [[0.0f32; 4]; 2];
                    let mut chunk = 0usize;
                    while chunk < CHUNKS {
                        if CHUNKS > 1 && thread < PART {
                            let ws = of_column_chunk::<CHUNKS>(
                                w_scales[expert],
                                array_of(w_offsets, expert),
                                first_column + part * PART + thread,
                                chunk,
                            );
                            each!(K in [0 1 2 3 4] {
                                unsafe { OF_W[(part * PART + thread) * 5 + K] = ws[K] };
                            });
                        }
                        if (CHUNKS > 1 || part == 0) && thread < ROWS {
                            let xs = if thread < here {
                                of_row_chunk::<CHUNKS>(x_scales, from_pair + thread, chunk)
                            } else {
                                [ONES; 5]
                            };
                            each!(K in [0 1 2 3 4] {
                                unsafe { OF_X[thread * 5 + K] = xs[K] };
                            });
                        }
                        if CHUNKS > 1 || part == 0 {
                            let mut at = thread;
                            while at < live * 16 * CODES {
                                let (row, p) = (at / CODES, at % CODES);
                                let its = if row < here {
                                    load4(&x[(from_pair + row) * ROW_CODES + chunk * CODES + p], last)
                                } else {
                                    NOTHING
                                };
                                unsafe { *cast!(P, Quad, 4, row * CODES_APART + (p ^ row % 8)) = its };
                                at += 128;
                            }
                        }
                        if CHUNKS == 1 {
                            if part == 0 {
                                keep!(w_first);
                            } else {
                                keep!(w_second);
                            }
                        } else {
                            let mut w_chunk = [NOTHING; 5];
                            load!(w_chunk, part, chunk);
                            keep!(w_chunk);
                        }
                        thread::sync_threads();
                        let mut of_x = [[0u32; 5]; 2];
                        each!(I in [0 1] {
                            if I < live {
                                each!(K in [0 1 2 3 4] {
                                    of_x[I][K] = unsafe { OF_X[(I * 16 + g + t % 2 * 8) * 5 + K] };
                                });
                            }
                        });
                        let mut of_w = [0u32; 5];
                        each!(K in [0 1 2 3 4] {
                            of_w[K] = unsafe { OF_W[(part * PART + column) * 5 + K] };
                        });
                        each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17] {
                            let b = unsafe { eight(cast!(W, Quad, 4, column * WEIGHTS_APART + K), t) };
                            each!(I in [0 1] {
                                if I < live {
                                    let row = I * 16 + lane % 16;
                                    unsafe {
                                        let from = cast!(P, u32, 4, row * CODES_APART + ((K * 2 + lane / 16) ^ row % 8));
                                        let a = wmma::ldmatrix_x4(from);
                                        sums[I] = mma_mixed(sums[I], a, b, [of_x[I][K / 4], of_w[K / 4]], (K % 4) as u16);
                                    }
                                }
                            });
                        });
                        chunk += 1;
                        if chunk < CHUNKS {
                            thread::sync_threads();
                        }
                    }
                    // Waits until it is the turn of each row.
                    if part == 0 && thread < here {
                        let (row, slot) = unsafe { (ROW[thread] as usize, SLOT[thread] as u32) };
                        let turn = slot + fused as u32;
                        if turn > 0 {
                            let its = &turns[row * tiles + tile];
                            let mut pause = 16u32;
                            while its.load(Acquire) != turn {
                                unsafe { nanosleep(pause) };
                                pause = if pause < 256 { pause * 2 } else { pause };
                            }
                        }
                    }
                    each!(I in [0 1] {
                        let some = here.saturating_sub(I * 16).min(16);
                        if some > 0 {
                            thread::sync_threads();
                            let at = g * OUT_APART + warp * 8 + t * 2;
                            unsafe {
                                keep2(cast!(W, [f32; 2], 1, at), sums[I][0], sums[I][1]);
                                keep2(cast!(W, [f32; 2], 1, at + 8 * OUT_APART), sums[I][2], sums[I][3]);
                            }
                            thread::sync_threads();
                            let (row, quad) = (thread / 8, thread % 8);
                            if row < some {
                                let mut value = unsafe { *cast!(W, Quad, 1, row * OUT_APART + quad * 4) };
                                let (row, slot) = unsafe { (ROW[I * 16 + row] as usize, SLOT[I * 16 + row] as u32) };
                                let to_column = tile * WIDE + part * PART;
                                let sum = place!(band, (row * stride + to_column) / 4 + quad, 1);
                                // The first pick is added to the output of the shared expert, or to zero.
                                let before = if slot > 0 || in_band || fused {
                                    load4_cg(unsafe { &*sum }, if slot % 5 == 0 { first } else { last })
                                } else if outside.len() > 0 {
                                    outside[(row * width + band_from + to_column) / 4 + quad]
                                } else {
                                    NOTHING
                                };
                                value = add4(before, value);
                                if slot < 5 {
                                    unsafe { store4_cg(sum, value, last) };
                                } else {
                                    // The row is complete. It goes to the rank that goes on with it.
                                    let (rank, row_there) = split.of(row as u32);
                                    let peer = rank ^ unsafe { TASK[1] };
                                    let at = (row_there as usize * stride + to_column) / 4 + quad;
                                    let send = unsafe { SEND[0] };
                                    if peer == 0 {
                                        let to = place!(own, at, 1);
                                        unsafe { store4_cg(to, value, first) };
                                    } else if send != 0 {
                                        // An address outside of the slab gives an index that is outside too.
                                        let begin = send.wrapping_sub(slab.as_mut_ptr() as u64) as usize / 16;
                                        let each_peer = split.rows as usize * stride / 4;
                                        let to = place!(slab, begin + (peer - 1) as usize * each_peer + at, 1);
                                        unsafe { store4_cg(to, value, first) };
                                    }
                                    if drop_sums {
                                        warp::sync_mask(255 << (lane / 8 * 8));
                                        if quad == 0 {
                                            unsafe { discard(sum) };
                                        }
                                    }
                                }
                            }
                        }
                    });
                    if part == 0 {
                        thread::sync_threads();
                    }
                    part += 1;
                }

                // Now it is the next pick's turn. After the last one the row's counter is 0 again.
                let mut slot = 5;
                if thread < here {
                    slot = unsafe { SLOT[thread] } as u32;
                }
                if sync_any(slot < 5) {
                    fence::threadfence();
                    thread::sync_threads();
                }
                if thread < here {
                    let row = unsafe { ROW[thread] } as usize;
                    turns[row * tiles + tile].store(if slot == 5 { 0 } else { slot + 1 + fused as u32 }, Release);
                }
                thread::sync_threads();
                begin += ROWS;
            }
        }
    }
        }
    };
}
down_32_by_64_kernel!(down_32_by_64, 1);
down_32_by_64_kernel!(down_32_by_64_1152, 2);
