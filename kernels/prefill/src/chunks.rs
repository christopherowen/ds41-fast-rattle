//! The second half of the experts for two chunks of a prompt at once, or with one block for all of an expert's rows.
//!
//! The rows of an expert's pairs are those of the first chunk and then those of the second. The paths and lines are
//! those of ds41-fast's include.

use crate::experts::*;
use crate::prim::{evict_first, mma_mixed, store4_cg};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::barrier::nanosleep;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
    wmma,
};
use ds41_common::{Grid, NOTHING, Quad, put};

/// 16 bytes of the 576 codes of a row, and of the 288 bytes of a column's weights.
const CODES: usize = 36;
const WEIGHTS: usize = 18;

#[cuda_module]
pub mod parts {
    use super::*;

    /// Rows and columns of a tile. Each warp has 64 rows and 32 columns.
    const TILE: usize = 128;

    /// The block's dynamic shared memory: all of its columns' weights, a row for each 32 inner elements, and two steps
    /// of the rows' codes. The outputs of 64 rows take the place of the codes.
    #[repr(C, align(16))]
    pub struct Room {
        weights: [Quad; TILE * WEIGHTS],
        codes: [Quad; 2 * TILE * 8],
    }

    /// `rt_dual_mb_w2_pairs` (ds41_prefill_w2_dual_mb.cuh:26): expert number x of the active ones for all its rows, and
    /// the 128 columns from `column` + 128 y on. The outputs of each of a row's six picks have a place of their own:
    /// for the rows of the first chunk in `first`, and for those of the second, which begin at pair `middles`, in
    /// `second`. These have the strides `first_stride` and `second_stride` from pick to pick.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract: only the launch says how many experts have rows, and how many columns there are.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 69632, requires = (
        rows.len() == slots.len(), w.len() == w_scales.len(),
    ))]
    pub fn two_chunks_to_parts(
        x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], middles: &[u32], active: &[u32],
        w: &[&[Quad]], w_scales: &[&[u8]], w_offsets: &[&[u32]], first_rows: u32, column: u32,
        mut first: DisjointSlice<Quad, Grid>, first_stride: u32, mut second: DisjointSlice<Quad, Grid>,
        second_stride: u32,
    ) {
        static mut OF_X: SharedArray<u32, { TILE * 5 }> = SharedArray::UNINIT;
        static mut OF_W: SharedArray<u32, { TILE * 5 }> = SharedArray::UNINIT;
        static mut PLACE: SharedArray<u32, TILE> = SharedArray::UNINIT;

        let _ = launch;
        let which = thread::blockIdx_x() as usize;
        let start = starts[which] as usize;
        let all = (starts[which + 1] as usize).saturating_sub(start);
        if all == 0 {
            return;
        }
        let expert = active[which] as usize;
        let of_first = middles[which] as usize - start;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let (top, left) = (warp / 4 * 64, warp % 4 * 32);
        let tile_column = thread::blockIdx_y() as usize * TILE;
        let first_column = column as usize + tile_column;
        let room = DynamicSharedArray::<Room, 128>::get();
        let (weights, codes) = unsafe {
            ((&raw mut (*room).weights).cast::<Quad>(), (&raw mut (*room).codes).cast::<Quad>())
        };
        let outputs = codes.cast::<f32>();

        let w_from = &raw const w[expert][first_column * WEIGHTS..(first_column + TILE) * WEIGHTS][0];
        each!(I in [0 1 2 3 4 5 6 7 8] {
            let at = I * 256 + thread;
            // SAFETY: the columns from `w_from` on are checked above.
            unsafe { copy4_plain(weights.add(at % WEIGHTS * TILE + at / WEIGHTS), &*w_from.add(at)) };
        });
        unsafe { cp_async_commit_group() };
        if thread < TILE {
            let its = of_column(w_scales[expert], array_of(w_offsets, expert), first_column + thread);
            each!(K in [0 1 2 3 4] {
                unsafe { OF_W[K * TILE + thread] = its[K] };
            });
        }

        let mut begin = 0usize;
        while begin < all {
            let here = (all - begin).min(TILE);
            let from_pair = start + begin;
            let x_from = &raw const x[from_pair * CODES..(from_pair + here) * CODES][0];
            macro_rules! ask {
                ($step:expr) => {
                    let step: usize = $step;
                    let part = thread % 8;
                    if step < 4 || part < 4 {
                        each!(I in [0 1 2 3] {
                            let row = I * 32 + thread / 8;
                            // SAFETY: the rows from `x_from` on are checked above.
                            unsafe {
                                let to = codes.add((step % 2 * TILE + row) * 8 + (part ^ row % 8));
                                if row < here {
                                    copy4_plain(to, &*x_from.add(row * CODES + step * 8 + part));
                                } else {
                                    *to = NOTHING;
                                }
                            }
                        });
                    }
                    unsafe { cp_async_commit_group() };
                };
            }
            ask!(0);
            if thread < TILE {
                let mut its = [ONES; 5];
                if thread < here {
                    let its_row = rows[from_pair + thread];
                    let in_chunk = if begin + thread >= of_first { its_row.wrapping_sub(first_rows) } else { its_row };
                    unsafe { PLACE[thread] = in_chunk.wrapping_mul(6).wrapping_add(slots[from_pair + thread] as u32) };
                    its = of_row(x_scales, from_pair + thread);
                }
                each!(K in [0 1 2 3 4] {
                    unsafe { OF_X[K * TILE + thread] = its[K] };
                });
            }

            let mut sums = [[[0.0f32; 4]; 4]; 4];
            let live = here.saturating_sub(top).div_ceil(16).min(4);
            let mut step = 0usize;
            while step < 5 {
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                if step < 4 {
                    ask!(step + 1);
                }
                if live > 0 {
                    let mut of_w = [0u32; 4];
                    each!(J in [0 1 2 3] {
                        of_w[J] = unsafe { OF_W[step * TILE + left + J * 8 + g] };
                    });
                    each!(K in [0 1 2 3] {
                        if K < 2 || step < 4 {
                            let mut b = [[0u32; 2]; 4];
                            each!(J in [0 1 2 3] {
                                b[J] = unsafe { eight(weights.add((step * 4 + K) * TILE + left + J * 8 + g), t) };
                            });
                            each!(I in [0 1 2 3] {
                                if I < live {
                                    let row = top + I * 16 + lane % 16;
                                    let part = (K * 2 + lane / 16) ^ row % 8;
                                    let from = unsafe { codes.add((step % 2 * TILE + row) * 8 + part) };
                                    let a = unsafe { wmma::ldmatrix_x4(from.cast()) };
                                    let of_x = unsafe { OF_X[step * TILE + top + I * 16 + g + t % 2 * 8] };
                                    each!(J in [0 1 2 3] {
                                        sums[I][J] = unsafe {
                                            mma_mixed(sums[I][J], a, b[J], [of_x, of_w[J]], K as u16)
                                        };
                                    });
                                }
                            });
                        }
                    });
                }
                step += 1;
            }

            // Sixty-four rows at a time.
            let mut half = 0usize;
            while half < here {
                thread::sync_threads();
                if top == half {
                    each!(I in [0 1 2 3] {
                        each!(J in [0 1 2 3] {
                            each!(H in [0 1] {
                                let row = I * 16 + H * 8 + g;
                                let to = row * TILE + ((left + J * 8 + t * 2) ^ row % 8 * 4);
                                unsafe { keep2(outputs.add(to).cast(), sums[I][J][H * 2], sums[I][J][H * 2 + 1]) };
                            });
                        });
                    });
                }
                thread::sync_threads();
                let mut row = warp;
                while row < (here - half).min(64) {
                    let value = unsafe { *codes.add(row * (TILE / 4) + (lane ^ row % 8)) };
                    let place = unsafe { PLACE[half + row] } as usize;
                    if begin + half + row >= of_first {
                        put!(second, (place * second_stride as usize + tile_column) / 4 + lane, value);
                    } else {
                        put!(first, (place * first_stride as usize + tile_column) / 4 + lane, value);
                    }
                    row += 8;
                }
                half += 64;
            }
            thread::sync_threads();
            begin += TILE;
        }
    }

    /// `rt_dual_mb_w2_reduce` (ds41_prefill_w2_dual_mb.cuh:175): adds the six picks of each row to the output of the
    /// shared expert, if there is one, in their order. `parts` has `columns` columns of each, which are those from
    /// `column` on in the send buffers and from `shared_column` on in `shared`. The sum goes to the rank that goes on
    /// with the row, whose number is `first_row` more in the buffers. Each rank has `each_peer` times 16 bytes there.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        reserved.len() == 3, columns > 3, rows * columns <= 1024 * grid.x,
    ))]
    pub fn sum_chunk_parts(
        parts: &[Quad], shared: &[Quad], rows: u32, columns: u32, column: u32, shared_column: u32, first_row: u32,
        mut own: DisjointSlice<Quad>, reserved: &[Reservation], which: u32, split: [u32; 5], stride: u32,
        each_peer: u32, mut slab: DisjointSlice<Quad>,
    ) {
        let _ = launch;
        let quads = columns as usize / 4;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at >= rows as usize * quads {
            return;
        }
        let (row, quad) = (at / quads, at % quads);
        let first = row * 6 * quads + quad;
        let mut sum = parts[first];
        if shared.len() > 0 {
            sum = add4(shared[row * (4 * 320) + shared_column as usize / 4 + quad], sum);
        }
        each!(SLOT in [1 2 3 4 5] {
            sum = add4(sum, parts[first + SLOT * quads]);
        });

        let (rank, row_there) = Split::new(split).of(first_row + row as u32);
        let it = &reserved[which as usize % SLOTS];
        if it.ok == 0 || it.send == 0 {
            return;
        }
        let to = (row_there as usize * stride as usize + column as usize) / 4 + quad;
        let peer = rank ^ it.rank;
        let policy = evict_first();
        if peer == 0 {
            unsafe { store4_cg(place!(own, to, 1), sum, policy) };
        } else {
            // An address outside of the slab gives an index that is outside too.
            let begin = it.send.wrapping_sub(slab.as_mut_ptr() as u64) as usize / 16;
            let to = place!(slab, begin + (peer - 1) as usize * each_peer as usize + to, 1);
            unsafe { store4_cg(to, sum, policy) };
        }
    }
}

macro_rules! down_by_expert_kernel {
    ($mod_name:ident, $fn_name:ident, $chunks:literal) => {
        #[cuda_module]
        pub mod $mod_name {
            use super::*;

            const CHUNKS: usize = $chunks;
            const ROW_CODES: usize = CHUNKS * CODES;
            const ROW_WEIGHTS: usize = CHUNKS * WEIGHTS;

            /// Rows and columns of a tile, and the columns of a warp.
            const ROWS: usize = 64;
            const WIDE: usize = 256;
            const PART: usize = 16;

            /// The block's dynamic shared memory. The outputs of 16 rows take the place of the codes.
            #[repr(C, align(16))]
            pub struct Room {
                weights: [Quad; WIDE * WEIGHTS],
                of_w: [[u32; WIDE]; 5],
                codes: [Quad; 2 * ROWS * 8],
                of_x: [[u32; ROWS]; 5],
                row: [u32; ROWS],
                slot: [u8; ROWS],
                task: u32,
            }

            const _: () = assert!(size_of::<Room>() == 96848);

            /// `resident` (ds41_prefill_w2_resw2.cuh:236), generalized over `CHUNKS` 576-wide inner chunks
            /// (`1` = TP4 576, `2` = TP2 1152, 0-ULP accumulation in identical 96,848 B shared memory).
            #[kernel(launch_context = launch)]
            #[launch_bounds(512, 1)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 96848, requires = (
                rows.len() == slots.len(), next.len() == 1, w.len() == w_scales.len(), tiles > 0,
                // Without `ends`, an expert ends where the next one starts, also the last one.
                starts.len() >= active.len(), starts.len() + ends.len() > active.len(),
                ends.len() * ends.len() == ends.len() * active.len(),
            ))]
            pub fn $fn_name(
                x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], ends: &[u32],
                active: &[u32], first_row: u32, w: &[&[Quad]], w_scales: &[&[u8]], w_offsets: &[&[u32]],
                outside: &[Quad], mut band: DisjointSlice<Quad>, turns: &[DeviceAtomicU32],
                mut own: DisjointSlice<Quad>, next: &[DeviceAtomicU32], reserved: &[Reservation], which: u32,
                split: [u32; 5], own_second: u64, mut slab: DisjointSlice<Quad>, first: u32, tiles: u32, stride: u32,
                band_from: u32, in_band: bool, drop_sums: bool,
            ) {
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (first, tiles, stride) = (first as usize, tiles as usize, stride as usize);
                let room = DynamicSharedArray::<Room, 128>::get();
                let (weights, codes) = unsafe {
                    ((&raw mut (*room).weights).cast::<Quad>(), (&raw mut (*room).codes).cast::<Quad>())
                };
                let outputs = codes.cast::<f32>();
                // The place of 16 bytes of outputs in a row.
                let turned = |row: usize, quad: usize| row * (WIDE / 4) + (quad ^ row % 4 * 2);
                loop {
                    if thread == 0 {
                        unsafe { (*room).task = next[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { (*room).task } as usize;
                    if task >= 384 * tiles {
                        return;
                    }
                    let (nth, tile) = (task / tiles, task % tiles);
                    let begin = starts[nth] as usize;
                    let end = if ends.len() > 0 { ends[nth] } else { starts[nth + 1] } as usize;
                    if begin >= end {
                        // Until all have read the task.
                        thread::sync_threads();
                        continue;
                    }
                    let expert = active[nth] as usize;
                    let first_column = (first + tile) * WIDE;
                    let w_from = &raw const w[expert][first_column * ROW_WEIGHTS..(first_column + WIDE) * ROW_WEIGHTS][0];
                    if CHUNKS == 1 {
                        each!(I in [0 1 2 3 4 5 6 7 8] {
                            let at = I * 512 + thread;
                            let (column, part) = (at / WEIGHTS, at % WEIGHTS);
                            // SAFETY: the columns from `w_from` on are checked above.
                            unsafe { copy4_plain(weights.add(column * WEIGHTS + (part ^ column / 4 % 2)), &*w_from.add(at)) };
                        });
                        unsafe { cp_async_commit_group() };
                        if thread < WIDE {
                            let its = of_column_chunk::<CHUNKS>(
                                w_scales[expert],
                                array_of(w_offsets, expert),
                                first_column + thread,
                                0,
                            );
                            each!(K in [0 1 2 3 4] {
                                unsafe { (*room).of_w[K][thread] = its[K] };
                            });
                        }
                    }

                    let mut from_pair = begin;
                    while from_pair < end {
                        let here = (end - from_pair).min(ROWS);
                        let x_from = &raw const x[from_pair * ROW_CODES..(from_pair + here) * ROW_CODES][0];
                        let (its_row, part) = (thread / 8, thread % 8);
                        let its_place = its_row * 8 + (part ^ its_row % 8);
                        if thread < ROWS && thread < here {
                            unsafe {
                                (*room).row[thread] = rows[from_pair + thread].wrapping_sub(first_row);
                                (*room).slot[thread] = slots[from_pair + thread];
                            }
                        }

                        let mut sums = [[[0.0f32; 4]; 2]; 4];
                        let column = warp * PART + g;
                        let mut chunk = 0usize;
                        while chunk < CHUNKS {
                            if CHUNKS > 1 {
                                each!(I in [0 1 2 3 4 5 6 7 8] {
                                    let at = I * 512 + thread;
                                    let (col, b) = (at / WEIGHTS, at % WEIGHTS);
                                    unsafe {
                                        copy4_plain(
                                            weights.add(col * WEIGHTS + (b ^ col / 4 % 2)),
                                            &*w_from.add(col * ROW_WEIGHTS + chunk * WEIGHTS + b),
                                        )
                                    };
                                });
                                if thread < WIDE {
                                    let its = of_column_chunk::<CHUNKS>(
                                        w_scales[expert],
                                        array_of(w_offsets, expert),
                                        first_column + thread,
                                        chunk,
                                    );
                                    each!(K in [0 1 2 3 4] {
                                        unsafe { (*room).of_w[K][thread] = its[K] };
                                    });
                                }
                            }
                            if its_row < here {
                                unsafe {
                                    copy4_plain(codes.add(its_place), &*x_from.add(its_row * ROW_CODES + chunk * CODES + part))
                                };
                            } else {
                                unsafe {
                                    *codes.add(its_place) = NOTHING;
                                    *codes.add(ROWS * 8 + its_place) = NOTHING;
                                }
                            }
                            unsafe { cp_async_commit_group() };
                            if thread < ROWS {
                                let its = if thread < here {
                                    of_row_chunk::<CHUNKS>(x_scales, from_pair + thread, chunk)
                                } else {
                                    [ONES; 5]
                                };
                                each!(K in [0 1 2 3 4] {
                                    unsafe { (*room).of_x[K][thread] = its[K] };
                                });
                            }

                            unsafe { cp_async_wait_group(0) };
                            thread::sync_threads();
                            let mut step = 0usize;
                            while step < 5 {
                                if step < 4 {
                                    if its_row < here && (step < 3 || part < 4) {
                                        let to = (step + 1) % 2 * (ROWS * 8) + its_place;
                                        unsafe {
                                            copy4_plain(
                                                codes.add(to),
                                                &*x_from.add(its_row * ROW_CODES + chunk * CODES + (step + 1) * 8 + part),
                                            );
                                        };
                                    }
                                    unsafe { cp_async_commit_group() };
                                }
                                let of_w = unsafe { [(*room).of_w[step][column], (*room).of_w[step][column + 8]] };
                                each!(K in [0 1 2 3] {
                                    if K < 2 || step < 4 {
                                        let mut b = [[0u32; 2]; 2];
                                        each!(J in [0 1] {
                                            let column = column + J * 8;
                                            let from = column * WEIGHTS + ((step * 4 + K) ^ column / 4 % 2);
                                            b[J] = unsafe { eight(weights.add(from), t) };
                                        });
                                        each!(I in [0 1 2 3] {
                                            if I * 16 < here {
                                                let row = I * 16 + lane % 16;
                                                let from =
                                                    step % 2 * (ROWS * 8) + row * 8 + ((K * 2 + lane / 16) ^ row % 8);
                                                let a = unsafe { wmma::ldmatrix_x4(codes.add(from).cast()) };
                                                let of_x = unsafe { (*room).of_x[step][I * 16 + g + t % 2 * 8] };
                                                each!(J in [0 1] {
                                                    sums[I][J] = unsafe {
                                                        mma_mixed(sums[I][J], a, b[J], [of_x, of_w[J]], K as u16)
                                                    };
                                                });
                                            }
                                        });
                                    }
                                });
                                if step < 4 {
                                    unsafe { cp_async_wait_group(0) };
                                    thread::sync_threads();
                                }
                                step += 1;
                            }
                            thread::sync_threads();
                            chunk += 1;
                        }

                // A warp gets the whole rows `warp`, `warp` + 16 and so on.
                let mut whole = [[NOTHING; 2]; 4];
                each!(I in [0 1 2 3] {
                    if I * 16 < here {
                        each!(J in [0 1] {
                            let column = warp * PART + J * 8 + t * 2;
                            each!(H in [0 1] {
                                let to = turned(g + H * 8, column / 4) * 4 + column % 4;
                                unsafe { keep2(outputs.add(to).cast(), sums[I][J][H * 2], sums[I][J][H * 2 + 1]) };
                            });
                        });
                        thread::sync_threads();
                        each!(J in [0 1] {
                            whole[I][J] = unsafe { *codes.add(turned(warp, lane + J * 32)) };
                        });
                        thread::sync_threads();
                    }
                });

                // Each of the first four lanes waits for the turn of a row, and the warp adds those whose turn it is.
                let mut pending = 0u32;
                each!(I in [0 1 2 3] {
                    if warp + I * 16 < here {
                        pending |= 1 << I;
                    }
                });
                while pending != 0 {
                    let mut ready = false;
                    if pending >> lane & 1 != 0 {
                        let place = warp + lane * 16;
                        let (row, slot) = unsafe { ((*room).row[place] as usize, (*room).slot[place] as u32) };
                        ready = slot == 0 || turns[row * tiles + tile].load(Acquire) == slot;
                    }
                    let now = warp::ballot_sync(u32::MAX, ready);
                    if now == 0 {
                        unsafe { nanosleep(32) };
                        continue;
                    }
                    warp::sync_mask(u32::MAX);
                    each!(I in [0 1 2 3] {
                        if now >> I & 1 != 0 {
                            let place = warp + I * 16;
                            let (row, slot) = unsafe { ((*room).row[place], (*room).slot[place]) };
                            let (at, mut value) = (row as usize * tiles + tile, whole[I]);
                            let sum = place!(band, at * (WIDE / 4), WIDE / 4);
                            // The first pick is added to the output of the shared expert, or to nothing.
                            each!(J in [0 1] {
                                if slot > 0 || in_band {
                                    let before = load4_cg_plain(unsafe { &*sum.add(lane + J * 32) });
                                    value[J] = add4(before, value[J]);
                                } else if outside.len() > 0 {
                                    let before = &outside[(row as usize * 5120 + first_column) / 4 + lane + J * 32];
                                    value[J] = add4(load4_cg_plain(before), value[J]);
                                }
                            });
                            if slot < 5 {
                                each!(J in [0 1] {
                                    unsafe { store4_cg_plain(sum.add(lane + J * 32), value[J]) };
                                });
                                fence_gpu();
                                warp::sync_mask(u32::MAX);
                                if lane == 0 {
                                    turns[at].store(slot as u32 + 1, Release);
                                }
                            } else {
                                // The row is complete. It goes to the rank that goes on with it.
                                let column = first_column - band_from as usize;
                                if reserved.len() == 0 {
                                    let to = place!(own, (row as usize * stride + column) / 4, WIDE / 4);
                                    each!(J in [0 1] {
                                        unsafe { store4_cg_plain(to.add(lane + J * 32), value[J]) };
                                    });
                                } else {
                                    let two = own_second != 0;
                                    let later = two && row >= split[1];
                                    let it = &reserved[(which as usize + later as usize) % SLOTS];
                                    let mut split = Split::new(split);
                                    let mut its_row = row;
                                    if two {
                                        if later {
                                            its_row = row - split.second_at;
                                            split.rows = split.second;
                                        }
                                        split.second_at = 0;
                                    }
                                    let (rank, row_there) = split.of(its_row);
                                    let peer = rank ^ it.rank;
                                    let to = (row_there as usize * stride + column) / 4;
                                    if peer == 0 {
                                        let more = if later { own_second as usize } else { 0 };
                                        let to = place!(own, more + to, WIDE / 4);
                                        each!(J in [0 1] {
                                            unsafe { store4_cg_plain(to.add(lane + J * 32), value[J]) };
                                        });
                                    } else if it.ok != 0 && it.send != 0 {
                                        // An address outside of the slab gives an index that is outside too.
                                        let begin = it.send.wrapping_sub(slab.as_mut_ptr() as u64) as usize / 16;
                                        let each_peer = split.rows as usize * stride / 4;
                                        let to = begin + (peer - 1) as usize * each_peer + to;
                                        let to = place!(slab, to, WIDE / 4);
                                        each!(J in [0 1] {
                                            unsafe { store4_cg_plain(to.add(lane + J * 32), value[J]) };
                                        });
                                    }
                                }
                                warp::sync_mask(u32::MAX);
                                if drop_sums && lane < 8 {
                                    unsafe { discard(sum.add(lane * 8)) };
                                }
                                if lane == 0 {
                                    turns[at].store(0, Relaxed);
                                }
                            }
                        }
                    });
                    pending &= !now;
                }
                thread::sync_threads();
                from_pair += ROWS;
            }
        }
    }
        }
    };
}
down_by_expert_kernel!(whole, down_by_expert, 1);
down_by_expert_kernel!(whole_1152, down_by_expert_1152, 2);
