//! The second half of the experts for a prefill: rows of an expert times 256 of its columns. A row of the prompt has
//! picked six experts, and their outputs are added up in the order of the picks, so that a sum doesn't depend on which
//! block is done first. The last one to add gives the sum to the rank that goes on with the row.
//!
//! ds41-fast has five generations of this kernel, which differ in where the outputs go and in the hints for the cache.
//! The lines are those of the last one, in its include/ds41_prefill_w2_l2reuse.cuh.

use crate::codes::send_codes;
use crate::experts::*;
use crate::prim::{copy4, evict_first, evict_last, mma_codes, mma_mixed, store_codes_cg, store4_cg};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::barrier::nanosleep;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, fence, kernel, launch_bounds, launch_contract, thread,
    warp, wmma,
};
use ds41_common::{NOTHING, Quad};

/// Columns of a tile, and 16 bytes of a 576-wide chunk of codes and weights.
const WIDE: usize = 256;
const CHUNK_CODES: usize = 36;
const CHUNK_WEIGHTS: usize = 18;
/// The shared expert has a byte for each weight, so that a column of it is as long as a row of its codes, and steps of
/// 64.
const SHARED_CODES: usize = 36;
const SHARED_STEPS: usize = 9;
const LAST_PICK: u32 = 5;

/// Shared memory for the codes and weights of two steps. The outputs take their place once the products are done.
#[repr(C, align(128))]
struct Room<const ROWS: usize> {
    x: [[[Quad; 8]; ROWS]; 2],
    w: [[[Quad; 4]; WIDE]; 2],
}

/// Where a quad of an output row lies in shared memory. The rows are turned against each other, so that the lanes of a
/// warp store to different banks. `out_vec` (include/ds41_prefill_w2_staging.hpp:15).
#[inline(always)]
fn turned(row: usize, part: usize) -> usize {
    row * (WIDE / 4) + (part ^ row % 4 * 2)
}

/// The row of number `at` in a table with `columns`, which mostly has one, two or four.
#[inline(always)]
fn row_of(at: usize, columns: usize) -> usize {
    if columns == 1 {
        at
    } else if columns == 2 {
        at / 2
    } else if columns == 4 {
        at / 4
    } else {
        at / columns
    }
}

/// Puts the warp's sums into shared memory, where the codes were.
macro_rules! keep {
    ($subs:tt, $sums:ident, $out:ident, $some:ident, $left:ident, $g:ident, $t:ident) => {
        each!(I in $subs {
            each!(H in [0 1] {
                let row = I * 16 + H * 8 + $g;
                if row < $some {
                    each!(J in [0 1 2 3] {
                        let column = $left + J * 8 + $t * 2;
                        unsafe {
                            let to = $out.add(turned(row, column / 4)) as *mut [f32; 2];
                            keep2(to.add(column % 4 / 2), $sums[I][J][H * 2], $sums[I][J][H * 2 + 1]);
                        }
                    });
                }
            });
        })
    };
}

macro_rules! down {
    (
        $(#[$doc:meta])* $name:ident, $rows:tt rows $subs:tt, $bytes:literal, $copies:ident copies,
        coded: $coded:literal, chunks: $chunks:literal
    ) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            const CHUNKS: usize = $chunks;
            const CODES: usize = CHUNK_CODES * CHUNKS;
            const WEIGHTS: usize = CHUNK_WEIGHTS * CHUNKS;
            const STEPS: usize = if CHUNKS == 1 { 5 } else { 9 };
            const FULL_STEPS: usize = if CHUNKS == 1 { 4 } else { 9 };
            const _: () = assert!(size_of::<Room<$rows>>() == $bytes);
            /// Rows of outputs that fit into shared memory at a time, those of eight warps.
            const PART: usize = $rows / 2;
            /// Whether the other ranks get codes instead of floats (see `codes`). `codes_bytes` behind the codes of a
            /// rank are the largest exponents. The lost bits stay here, for each of the three ranks after one another.
            const CODED: bool = $coded;

            #[kernel(launch_context = launch)]
            #[launch_bounds(512)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = $bytes, requires = (
                rows.len() == slots.len(), tile_row.len() == tile_expert.len(), count.len() == 1, next.len() == 1,
                w.len() == w_scales.len(), tiles > 0, group > 0,
                // Without `ends`, an expert ends where the next one starts, also the last one.
                starts.len() >= active.len(), starts.len() + ends.len() > active.len(),
                ends.len() * ends.len() == ends.len() * active.len(),
            ))]
            pub fn $name(
                x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], ends: &[u32], active: &[u32],
                tile_expert: &[u32], tile_row: &[u32], count: &[u32], w: &[&[Quad]], w_scales: &[&[u8]],
                w_offsets: &[&[u32]], outside: &[Quad], outside_rows: u32, in_band: bool, mut band: DisjointSlice<Quad>,
                turns: &[DeviceAtomicU32], mut own: DisjointSlice<Quad>, in_place: bool, next: &[DeviceAtomicU32],
                first_tile: u32, tiles: u32, group: u32, width: u32, stride: u32, band_from: u32, first_row: u32,
                split: [u32; 5], reserved: &[Reservation], which: u32, mut slab: DisjointSlice<Quad>, send_from: u32,
                send_stride: u64, second_own: u64, two: bool, keep_weights: bool, early: bool, one_fence: bool,
                full_fence: bool, in_own: bool,
                drop_sums: bool, shared_x: &[Quad], shared_x_scales: &[u16], shared_w: &[Quad], shared_w_scales: &[u16],
                codes_bytes: u64, mut lost: DisjointSlice<[u32; 2]>, mut lost_more: DisjointSlice<u16>,
            ) {
                static mut OF_X: SharedArray<u32, { STEPS * $rows }, 16> = SharedArray::UNINIT;
                static mut OF_W: SharedArray<u32, { STEPS * WIDE }, 16> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SLOT: SharedArray<u8, $rows> = SharedArray::UNINIT;
                static mut TILE: SharedArray<u32, 2> = SharedArray::UNINIT;
                static mut SEND: SharedArray<u64, 2> = SharedArray::UNINIT;

                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (half, top, left) = (warp / 8, warp / 8 * PART, warp % 8 * 32);
                let (tiles, group, stride) = (tiles as usize, group.min(tiles) as usize, stride as usize);
                let split = Split::new(split);
                let (first, last, normal) = (evict_first(), evict_last(), evict_normal());
                let room = DynamicSharedArray::<Room<$rows>, 128>::get();
                let out = room as *mut Quad;
                let (x_room, w_room) = unsafe { (&raw mut (*room).x, &raw mut (*room).w) };

                // Only what the reservation says. Whether the ring has failed is checked when the rows are sent.
                if thread == 0 {
                    let (mut rank, mut send, mut second) = (0, 0, 0);
                    if reserved.len() > 0 {
                        let it = &reserved[which as usize % SLOTS];
                        rank = it.rank;
                        send = if it.ok != 0 { it.send } else { 0 };
                        if two {
                            let other = &reserved[(which as usize % SLOTS + 1) % SLOTS];
                            second = if other.ok != 0 && send != 0 { other.send } else { 0 };
                            send = if second != 0 { send } else { 0 };
                        }
                    }
                    unsafe {
                        TILE[1] = rank;
                        SEND[0] = send;
                        SEND[1] = second;
                    }
                }
                thread::sync_threads();

                // The shared expert's tiles come before those of the others, if its rows are given.
                let shared_rows = if CHUNKS == 1 { shared_x.len() / SHARED_CODES } else { 0 };
                let shared_tiles = (shared_rows + $rows - 1) / $rows;
                let fused = shared_rows > 0;
                let turns_a_cycle = if fused { 7 } else { 6 };
                let in_group = (shared_tiles + count[0] as usize) * group;
                let all = (shared_tiles + count[0] as usize) * tiles;
                loop {
                    if thread == 0 {
                        unsafe { TILE[0] = next[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let tile = unsafe { TILE[0] } as usize;
                    if tile >= all {
                        break;
                    }
                    // A group of tiles that are side by side has the band at a time.
                    let cycle = if group == tiles { 0 } else { tile / in_group };
                    let rest = tile - cycle * in_group;
                    let before = cycle * group;
                    let some = group.min(tiles - before);
                    if CHUNKS == 1 && rest < shared_tiles * some {
                        let nth = row_of(rest, some);
                        let column = rest - nth * some;
                        let first_column = (first_tile as usize + before + column) * WIDE;
                        let from = nth * $rows;
                        let here = (shared_rows - from).min($rows);
                        let x_from = &raw const shared_x[from * SHARED_CODES..(from + here) * SHARED_CODES][0];
                        let w_from =
                            &raw const shared_w[first_column * SHARED_CODES..(first_column + WIDE) * SHARED_CODES][0];
                        let x_room = room as *mut [[[Quad; 4]; $rows]; 2];
                        let w_room = unsafe { x_room.add(1) } as *mut [[[Quad; 4]; WIDE]; 2];
                        macro_rules! ask {
                            ($step:expr) => {
                                let step: usize = $step;
                                let (row, part) = (thread / 4, thread % 4);
                                if row < here {
                                    // SAFETY: the rows from `x_from` on are checked above.
                                    unsafe {
                                        let from = &*x_from.add(row * SHARED_CODES + step * 4 + part);
                                        copy4(&raw mut (*x_room)[step % 2][row][part ^ row % 4], from, normal);
                                    }
                                }
                                each!(I in [0 1] {
                                    let row = row + I * 128;
                                    // SAFETY: the columns from `w_from` on are checked above.
                                    unsafe {
                                        let from = &*w_from.add(row * SHARED_CODES + step * 4 + part);
                                        copy4(&raw mut (*w_room)[step % 2][row][part ^ row % 4], from, normal);
                                    }
                                });
                                unsafe { cp_async_commit_group() };
                            };
                        }
                        ask!(0);
                        if thread < WIDE / 32 {
                            let its = of_row(shared_w_scales, first_column / 32 + thread);
                            each!(K in [0 1 2 3 4] {
                                unsafe { OF_W[K * WIDE + thread] = its[K] };
                            });
                        } else if thread >= WIDE && thread < WIDE + $rows {
                            let row = thread - WIDE;
                            let its = if row < here { of_row(shared_x_scales, from + row) } else { [ONES; 5] };
                            each!(K in [0 1 2 3 4] {
                                unsafe { OF_X[K * $rows + row] = its[K] };
                            });
                        }
                        let mut at = here * 4 + thread;
                        while at < (here + 15) / 16 * 16 * 4 {
                            unsafe {
                                (*x_room)[0][at / 4][at % 4] = NOTHING;
                                (*x_room)[1][at / 4][at % 4] = NOTHING;
                            }
                            at += 512;
                        }
                        let live = (here + 15).saturating_sub(top) / 16;
                        let mut sums = [[[0.0f32; 4]; 4]; 4];
                        unsafe { cp_async_wait_group(0) };
                        thread::sync_threads();
                        let mut step = 0usize;
                        while step < SHARED_STEPS {
                            if step + 1 < SHARED_STEPS {
                                ask!(step + 1);
                            }
                            if live > 0 {
                                let of_w = unsafe { OF_W[step / 2 * WIDE + left / 32] };
                                each!(K in [0 1] {
                                    let shift = step % 2 * 16 + K * 8;
                                    let of_w = of_w >> shift & 255;
                                    let mut b = [[0u32; 2]; 4];
                                    each!(J in [0 1] {
                                        let row = left + J * 16 + lane % 8 + lane / 16 * 8;
                                        let its = unsafe {
                                            let from =
                                                &raw const (*w_room)[step % 2][row][(K * 2 + lane / 8 % 2) ^ row % 4];
                                            wmma::ldmatrix_x4(from as *const u32)
                                        };
                                        b[J * 2] = [its[0], its[1]];
                                        b[J * 2 + 1] = [its[2], its[3]];
                                    });
                                    each!(I in $subs {
                                        if I < live {
                                            let row = top + I * 16 + lane % 16;
                                            let a = unsafe {
                                                let from =
                                                    &raw const (*x_room)[step % 2][row][(K * 2 + lane / 16) ^ row % 4];
                                                wmma::ldmatrix_x4(from as *const u32)
                                            };
                                            let of_x = unsafe { OF_X[step / 2 * $rows + top + I * 16 + g + t % 2 * 8] };
                                            let of_x = of_x >> shift & 255;
                                            each!(J in [0 1 2 3] {
                                                sums[I][J] = unsafe { mma_codes(sums[I][J], a, b[J], of_x, of_w) };
                                            });
                                        }
                                    });
                                });
                            }
                            if step + 1 < SHARED_STEPS {
                                unsafe { cp_async_wait_group(0) };
                            }
                            thread::sync_threads();
                            step += 1;
                        }
                        let turn = (cycle * 7) as u32;
                        let mut part = 0usize;
                        while part < 2 {
                            let some_rows = here.saturating_sub(part * PART).min(PART);
                            if some_rows == 0 {
                                break;
                            }
                            if half == part {
                                keep!($subs, sums, out, some_rows, left, g, t);
                            }
                            thread::sync_threads();
                            each!(I in $subs {
                                let at = warp + I * 16;
                                if at < some_rows {
                                    let row = from + part * PART + at;
                                    // The tile before has to be done with the row's part of the band.
                                    if turn != 0 {
                                        let its = &turns[row * group + column];
                                        while warp::shuffle((lane == 0 && its.load(Acquire) == turn) as u32, 0) == 0 {
                                            unsafe { nanosleep(32) };
                                        }
                                        warp::sync_mask(u32::MAX);
                                    }
                                    let to = place!(band, (row * group + column) * (WIDE / 4), 64);
                                    unsafe {
                                        store4_cg(to.add(lane), *out.add(turned(at, lane)), last);
                                        store4_cg(to.add(lane + 32), *out.add(turned(at, lane + 32)), last);
                                    }
                                }
                            });
                            if !one_fence {
                                fence_gpu();
                            }
                            warp::sync_mask(u32::MAX);
                            let at = warp + lane * 16;
                            if lane < 4 && at < some_rows {
                                turns[(from + part * PART + at) * group + column].store(turn + 1, Release);
                            }
                            thread::sync_threads();
                            part += 1;
                        }
                        continue;
                    }

                    let rest = rest - shared_tiles * some;
                    let nth = row_of(rest, some);
                    let column = rest - nth * some;
                    let at_tile = before + column;
                    let first_column = (first_tile as usize + at_tile) * WIDE;

                    let which_expert = tile_expert[nth] as usize;
                    let from = tile_row[nth] as usize;
                    let start = starts[which_expert] as usize;
                    let end = if ends.len() > 0 { ends[which_expert] } else { starts[which_expert + 1] } as usize;
                    let expert = active[which_expert] as usize;
                    let its = end - start;
                    let here = (its - from).min($rows);
                    let from_pair = start + from;
                    let x_from = &raw const x[from_pair * CODES..(from_pair + here) * CODES][0];
                    let w_from = &raw const w[expert][first_column * WEIGHTS..(first_column + WIDE) * WEIGHTS][0];
                    // What a later tile reads again stays in the cache.
                    #[allow(unused_variables)] // Some of the variants have no hints.
                    let w_policy = if keep_weights && from + $rows < its { normal } else { first };
                    #[allow(unused_variables)]
                    let x_policy = if column + 1 < some { normal } else { first };

                    // Starts to copy a step's codes and weights.
                    macro_rules! ask {
                        ($step:expr) => {
                            let step: usize = $step;
                            let stage = step % 2;
                            // Parts of a row of codes and of a column of weights, 16 bytes each.
                            let (in_row, in_column) = if step < FULL_STEPS { (8, 4) } else { (4, 2) };
                            each!(I in [0 1] {
                                let at = thread + I * 512;
                                let (row, part) = (at / in_row, at % in_row);
                                if row < here {
                                    // SAFETY: the rows from `x_from` on are checked above.
                                    unsafe {
                                        let from = &*x_from.add(row * CODES + step * 8 + part);
                                        let to = &raw mut (*x_room)[stage][row][part ^ row % 8];
                                        down!(@copy $copies, to, from, x_policy);
                                    }
                                }
                            });
                            each!(I in [0 1] {
                                let at = thread + I * 512;
                                let (row, part) = (at / in_column, at % in_column);
                                if row < WIDE {
                                    // SAFETY: the columns from `w_from` on are checked above.
                                    unsafe {
                                        let from = &*w_from.add(row * WEIGHTS + step * 4 + part);
                                        let to = &raw mut (*w_room)[stage][row][part ^ row / 2 % 4];
                                        down!(@copy $copies, to, from, w_policy);
                                    }
                                }
                            });
                            unsafe { cp_async_commit_group() };
                        };
                    }

                    // Rows that fill up the last 16 are zeros.
                    let mut at = here * 8 + thread;
                    while at < (here + 15) / 16 * 16 * 8 {
                        unsafe {
                            (*x_room)[0][at / 8][at % 8] = NOTHING;
                            (*x_room)[1][at / 8][at % 8] = NOTHING;
                        }
                        at += 512;
                    }
                    ask!(0);
                    if early {
                        ask!(1);
                    }
                    if thread < here {
                        unsafe {
                            ROWS[thread] = rows[from_pair + thread] - first_row;
                            SLOT[thread] = slots[from_pair + thread];
                        }
                    }
                    if thread < WIDE {
                        down!(@w_scales $chunks, w_scales, w_offsets, expert, first_column, thread);
                    } else if thread < WIDE + $rows {
                        let row = thread - WIDE;
                        down!(@x_scales $chunks, x_scales, from_pair, here, row, $rows);
                    }

                    // How many of the warp's fragments of 16 rows have any.
                    let live = (here + 15).saturating_sub(top) / 16;
                    let mut sums = [[[0.0f32; 4]; 4]; 4];
                    let mut of_x = [0u32; 4];
                    let mut of_w = [0u32; 4];
                    unsafe {
                        if early {
                            cp_async_wait_group(1);
                        } else {
                            cp_async_wait_group(0);
                        }
                    }
                    thread::sync_threads();
                    let mut step = 0usize;
                    while step < STEPS {
                        let stage = step % 2;
                        if step + 1 < STEPS && !(early && step == 0) {
                            ask!(step + 1);
                        }
                        if live > 0 {
                            each!(I in $subs {
                                of_x[I] = unsafe { OF_X[step * $rows + top + I * 16 + g + t % 2 * 8] };
                            });
                            each!(J in [0 1 2 3] {
                                of_w[J] = unsafe { OF_W[step * WIDE + left + J * 8 + g] };
                            });
                            each!(BLOCK in [0 1 2 3] {
                                if BLOCK < 2 || step < FULL_STEPS {
                                    let mut b = [[0u32; 2]; 4];
                                    each!(J in [0 1 2 3] {
                                        let column = left + J * 8 + g;
                                        b[J] = unsafe {
                                            eight(&raw const (*w_room)[stage][column][BLOCK ^ column / 2 % 4], t)
                                        };
                                    });
                                    each!(I in $subs {
                                        if I < live {
                                            let row = top + I * 16 + lane % 16;
                                            let a = unsafe {
                                                let from =
                                                    &raw const (*x_room)[stage][row][(BLOCK * 2 + lane / 16) ^ row % 8];
                                                wmma::ldmatrix_x4(from as *const u32)
                                            };
                                            each!(J in [0 1 2 3] {
                                                sums[I][J] = unsafe {
                                                    mma_mixed(sums[I][J], a, b[J], [of_x[I], of_w[J]], BLOCK as u16)
                                                };
                                            });
                                        }
                                    });
                                }
                            });
                        }
                        if step + 1 < STEPS {
                            unsafe { cp_async_wait_group(0) };
                        }
                        thread::sync_threads();
                        step += 1;
                    }

                    // Where the sums are while they aren't complete, and what says whose turn it is to add to one.
                    let to_column = first_column - band_from as usize;
                    let (mut sum_stride, mut sum_column) = (group * WIDE, column * WIDE);
                    let (mut turn_stride, mut turn_column) = (group, column);
                    let mut base = (cycle * turns_a_cycle) as u32 + fused as u32;
                    if in_place {
                        (sum_stride, sum_column) = (stride, to_column);
                        (turn_stride, turn_column) = (tiles, at_tile);
                        base = 0;
                    }
                    let final_cycle = in_place || at_tile + group >= tiles;

                    let mut part = 0usize;
                    while part < 2 {
                        let some_rows = here.saturating_sub(part * PART).min(PART);
                        if some_rows == 0 {
                            break;
                        }
                        if half == part {
                            keep!($subs, sums, out, some_rows, left, g, t);
                        }
                        thread::sync_threads();
                        let mut waiting = 0u32;
                        each!(I in $subs {
                            if warp + I * 16 < some_rows {
                                waiting |= 1 << I;
                            }
                        });
                        // Each of the first four lanes asks for the turn of one row.
                        let mut turn = 0u32;
                        let mut mine = &turns[0];
                        if lane < 4 && waiting >> lane & 1 != 0 {
                            let at = part * PART + warp + lane * 16;
                            let (row, slot) = unsafe { (ROWS[at] as usize, SLOT[at] as u32) };
                            mine = &turns[row * turn_stride + turn_column];
                            turn = base + slot;
                        }
                        let mut in_vain = 0u32;
                        while waiting != 0 {
                            let mut ready = false;
                            if lane < 4 && waiting >> lane & 1 != 0 {
                                ready = turn == 0 || mine.load(Acquire) == turn;
                            }
                            let ready = warp::ballot_sync(u32::MAX, ready) & 15;
                            if ready == 0 {
                                in_vain += 1;
                                if in_vain > 8 {
                                    unsafe { nanosleep(64) };
                                } else if in_vain > 2 {
                                    unsafe { nanosleep(32) };
                                }
                                continue;
                            }
                            // The ballot doesn't order memory. All lanes read what those four have waited for.
                            warp::sync_mask(u32::MAX);
                            in_vain = 0;
                            waiting &= !ready;
                            let mut release = 0u32;
                            each!(I in $subs {
                                if ready >> I & 1 != 0 {
                                    let at = warp + I * 16;
                                    let (row, slot) =
                                        unsafe { (ROWS[part * PART + at] as usize, SLOT[part * PART + at] as u32) };
                                    let mut a = unsafe { *out.add(turned(at, lane)) };
                                    let mut b = unsafe { *out.add(turned(at, lane + 32)) };
                                    let sum_at = (row * sum_stride + sum_column) / 4;
                                    let sum = if in_place { place!(own, sum_at, 64) } else { place!(band, sum_at, 64) };
                                    // The first pick is added to the output of the shared expert, if there is one.
                                    let begins = !fused && slot == 0;
                                    let from_outside =
                                        begins && outside.len() > 0 && (!in_band || row < outside_rows as usize);
                                    if from_outside || in_band || !begins {
                                        let (mut before, mut policy) = (sum as *const Quad, last);
                                        if from_outside {
                                            let at = (row * width as usize + first_column) / 4;
                                            before = &raw const outside[at..at + 64][0];
                                            policy = first;
                                        } else if begins && in_own {
                                            before = place!(own, (row * stride + to_column) / 4, 64);
                                            policy = first;
                                        } else if slot == LAST_PICK && final_cycle {
                                            policy = first;
                                        }
                                        // SAFETY: both have 64 parts, and it is the row's turn.
                                        unsafe {
                                            a = add4(load4_cg(&*before.add(lane), policy), a);
                                            b = add4(load4_cg(&*before.add(lane + 32), policy), b);
                                        }
                                    }
                                    if slot < LAST_PICK {
                                        release |= 1 << I;
                                        unsafe {
                                            store4_cg(sum.add(lane), a, last);
                                            store4_cg(sum.add(lane + 32), b, last);
                                        }
                                    } else {
                                        // The row is complete. It goes to the rank that goes on with it.
                                        let (mut split, mut row_there, mut prompt) = (split, row as u32, 0);
                                        if two {
                                            if row_there >= split.second_at {
                                                split.rows = split.second;
                                                row_there -= split.second_at;
                                                prompt = 1;
                                            }
                                            split.second_at = 0;
                                            split.turn = -1;
                                        }
                                        let (rank, row_there) = split.of(row_there);
                                        let peer = rank ^ unsafe { TILE[1] };
                                        let at = (row_there as usize * stride + to_column) / 4;
                                        if peer == 0 {
                                            let to = place!(own, at + prompt * second_own as usize, 64);
                                            unsafe {
                                                store4_cg(to.add(lane), a, first);
                                                store4_cg(to.add(lane + 32), b, first);
                                            }
                                        } else {
                                            let send = unsafe { SEND[prompt] };
                                            if send != 0 {
                                                let mut each_peer = split.rows as usize * stride / 4;
                                                if send_stride != 0 {
                                                    each_peer = send_stride as usize;
                                                }
                                                // An address outside of the slab gives an index that is outside too.
                                                let begin = send.wrapping_sub(slab.as_mut_ptr() as u64) as usize / 16;
                                                let begin =
                                                    begin + (peer - 1) as usize * each_peer + send_from as usize;
                                                if CODED {
                                                    let of_peer =
                                                        (peer - 1) as usize * split.rows as usize * stride / 4;
                                                    let to = place!(slab, begin + at / 2, 32) as *mut [u32; 2];
                                                    let lost = place!(lost, of_peer + at, 64);
                                                    let more = place!(lost_more, (of_peer + at) * 4, 256);
                                                    // 8 bytes for the 256 floats, so that each second is in the middle
                                                    // of 16.
                                                    let largest = begin + codes_bytes as usize / 16 + at / 128;
                                                    let largest = place!(slab, largest, 1) as *mut [u32; 2];
                                                    // SAFETY: the places are checked, and it is the row's turn.
                                                    unsafe {
                                                        let encode = |its: Quad, at: usize| {
                                                            let (lost, more) = (lost.add(at), more.add(at * 4));
                                                            send_codes(its, to.add(at), lost, more, first)
                                                        };
                                                        let of_both = [encode(a, lane), encode(b, lane + 32)];
                                                        if lane == 0 {
                                                            store_codes_cg(largest.add(at / 64 % 2), of_both, first);
                                                        }
                                                    }
                                                } else {
                                                    let to = place!(slab, begin + at, 64);
                                                    unsafe {
                                                        store4_cg(to.add(lane), a, first);
                                                        store4_cg(to.add(lane + 32), b, first);
                                                    }
                                                }
                                            }
                                        }
                                        if drop_sums && final_cycle && !in_place {
                                            warp::sync_mask(u32::MAX);
                                            if lane < 8 {
                                                unsafe { discard(sum.add(lane * 8)) };
                                            }
                                        }
                                        if !final_cycle {
                                            release |= 1 << I;
                                        } else if lane == 0 {
                                            turns[row * turn_stride + turn_column].store(0, Relaxed);
                                        }
                                    }
                                }
                            });
                            if release != 0 {
                                if full_fence {
                                    fence::threadfence();
                                } else if !one_fence {
                                    fence_gpu();
                                }
                                warp::sync_mask(u32::MAX);
                                if lane < 4 && release >> lane & 1 != 0 {
                                    mine.store(turn + 1, Release);
                                }
                            }
                        }
                        thread::sync_threads();
                        part += 1;
                    }
                }
            }
        }
    };
    (@copy hinted, $to:expr, $from:expr, $policy:expr) => { copy4($to, $from, $policy) };
    (@copy plain, $to:expr, $from:expr, $policy:expr) => { copy4_plain($to, $from) };
    (@w_scales 1, $w_scales:ident, $w_offsets:ident, $expert:ident, $first_column:ident, $thread:ident) => {
        let its = of_column($w_scales[$expert], array_of($w_offsets, $expert), $first_column + $thread);
        each!(K in [0 1 2 3 4] {
            unsafe { OF_W[K * WIDE + $thread] = its[K] };
        });
    };
    (@w_scales 2, $w_scales:ident, $w_offsets:ident, $expert:ident, $first_column:ident, $thread:ident) => {
        let its = of_column_1152($w_scales[$expert], array_of($w_offsets, $expert), $first_column + $thread);
        each!(K in [0 1 2 3 4 5 6 7 8] {
            unsafe { OF_W[K * WIDE + $thread] = its[K] };
        });
    };
    (@x_scales 1, $x_scales:ident, $from_pair:ident, $here:ident, $row:ident, $rows:tt) => {
        let its = if $row < $here { of_row($x_scales, $from_pair + $row) } else { [ONES; 5] };
        each!(K in [0 1 2 3 4] {
            unsafe { OF_X[K * $rows + $row] = its[K] };
        });
    };
    (@x_scales 2, $x_scales:ident, $from_pair:ident, $here:ident, $row:ident, $rows:tt) => {
        let its = if $row < $here { of_row_1152($x_scales, $from_pair + $row) } else { [ONES; 9] };
        each!(K in [0 1 2 3 4 5 6 7 8] {
            unsafe { OF_X[K * $rows + $row] = its[K] };
        });
    };
}

down!(
    /// `rt_prefill_moe_w2_p24a_kernel` (:65), up to 128 rows at a time. It is also the older
    /// `rt_prefill_moe_w2_p16b_kernel` (include/ds41_prefill_w2_direct_mr.cuh:42),
    /// `rt_prefill_moe_w2_p15l_ldmat_kernel` (include/ds41_prefill_ldmatrix_moe.cuh:961),
    /// `rt_prefill_moe_w2_p13e_kernel` (include/ds41_prefill_mhc_opt.cuh:1004) and `rt_prefill_moe_w2_c4_opt_kernel`
    /// (include/ds41_prefill_opt.cuh:2045). The last two add the sums up where the output goes (`in_place`).
    down, 128 rows [0 1 2 3], 65536, hinted copies, coded: false, chunks: 1
);
down!(
    /// `rt_prefill_moe_w2_p24a_kernel<..., I = 1152>`: TP2 (`inner = 1152`, 9 exact 128-element steps,
    /// 128 rows/tile, double-buffered `cp.async` for both `x` and `w`, L2-grouped `band` accumulation).
    /// Halves W2 weight DRAM reads vs 64-row `down_by_expert_1152` and eliminates per-tile weight stalls!
    down_1152, 128 rows [0 1 2 3], 65536, hinted copies, coded: false, chunks: 2
);
down!(
    /// `down` that sends the other ranks codes: `BandTx<true>` (include/ds41_prefill_w2_cdfp16_cuda.cuh:28) in the last
    /// generation, and `DIRECT_TX_MODE == 2` in the second.
    down_coded, 128 rows [0 1 2 3], 65536, hinted copies, coded: true, chunks: 1
);
down!(
    /// `down` for up to 64 rows at a time, so that half as many of a block's threads wait for a short tile.
    down_64, 64 rows [0 1], 49152, hinted copies, coded: false, chunks: 1
);
down!(
    /// `down_64` that sends the other ranks codes.
    down_64_coded, 64 rows [0 1], 49152, hinted copies, coded: true, chunks: 1
);
down!(
    /// `down` for a chunk of two prompts (`two`), whose rows go to two reservations. The copies have no hints, since
    /// those keep the GPU from doing two copies at once.
    down_two, 128 rows [0 1 2 3], 65536, plain copies, coded: false, chunks: 1
);
