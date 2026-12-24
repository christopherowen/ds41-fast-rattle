//! The second half of the experts for chunks of some hundred rows, without turns: each of a row's six picks has a place
//! of its own in `parts`, and `sum_parts` then adds up the six. A place has `width` columns, which are 256, 512 or
//! 1024 from column `first` of the expert's output on.
//!
//! The lines are those of ds41-fast's include/ds41_ced_w2_slotbuf.cuh.

use crate::experts::*;
use crate::prim::{copy4, evict_first, evict_last, mma_mixed, store4, store4_cg};
use crate::{cast, each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread,
    warp, wmma,
};
use ds41_common::{Grid, NOTHING, Quad};

/// 16 bytes of the 576 codes of a row, and of the 288 bytes of a column's weights.
const CODES: usize = 36;
const WEIGHTS: usize = 18;

/// The place of a pair's 16 bytes of outputs.
#[inline(always)]
fn place_of(row: u32, slot: u8, width: usize, column: usize) -> usize {
    ((row as usize * 6 + slot as usize) * width + column) / 4
}

#[cuda_module]
pub mod few {
    use super::*;

    /// Rows that a block has in shared memory, and the columns of a task and of each of its two parts.
    const ROWS: usize = 32;
    const WIDE: usize = 64;
    const PART: usize = 32;
    /// How far apart rows of codes, columns of weights and rows of outputs are in shared memory.
    const CODES_APART: usize = 40;
    const WEIGHTS_APART: usize = 19;
    const OUT_APART: usize = 36;

    /// `rt_ced_w2_sparse_slot_p18b_kernel<576, 2, 2>` (:114): the experts of `listed`, which have few rows. The blocks
    /// take tasks of 64 columns of an expert from `next`. The weights stay in registers until the block needs them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    // Any grid: a block takes tasks until there are none.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        rows.len() == slots.len(), count.len() == 1, next.len() == 1, w.len() == w_scales.len(), width > 0,
    ))]
    pub fn few_rows_to_parts(
        x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], active: &[u32], listed: &[u32],
        count: &[u32], w: &[&[Quad]], w_scales: &[&[u8]], w_offsets: &[&[u32]], mut parts: DisjointSlice<Quad>,
        next: &[DeviceAtomicU32], first: u32, width: u32,
    ) {
        static mut P: SharedArray<u32, { ROWS * CODES_APART * 4 }, 16> = SharedArray::UNINIT;
        static mut W: SharedArray<u32, { PART * WEIGHTS_APART * 4 }, 16> = SharedArray::UNINIT;
        static mut OF_X: SharedArray<u32, { ROWS * 5 }, 16> = SharedArray::UNINIT;
        static mut OF_W: SharedArray<u32, { WIDE * 5 }> = SharedArray::UNINIT;
        static mut ROW: SharedArray<u32, ROWS> = SharedArray::UNINIT;
        static mut SLOT: SharedArray<u8, ROWS> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;

        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let width = width as usize;
        let (soon, last) = (evict_first(), evict_last());
        let tiles = width / WIDE;
        let all = count[0] as usize * tiles;
        loop {
            if thread == 0 {
                unsafe { TASK[0] = next[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            let task = unsafe { TASK[0] } as usize;
            if task >= all {
                break;
            }
            let nth = task / tiles;
            let tile = task - nth * tiles;
            let which = listed[nth] as usize;
            let first_column = first as usize + tile * WIDE;
            let start = starts[which] as usize;
            let its = (starts[which + 1] as usize).saturating_sub(start);
            if its == 0 {
                continue;
            }
            let expert = active[which] as usize;
            let w_from = &raw const w[expert][first_column * WEIGHTS..(first_column + WIDE) * WEIGHTS][0];
            if thread < WIDE {
                let its = of_column(w_scales[expert], array_of(w_offsets, expert), first_column + thread);
                each!(K in [0 1 2 3 4] {
                    unsafe { OF_W[thread * 5 + K] = its[K] };
                });
            }
            // The weights of 32 columns.
            macro_rules! load {
                ($to:ident, $part:expr, $policy:ident) => {
                    each!(K in [0 1 2 3 4] {
                        let at = K * 128 + thread;
                        if at < PART * WEIGHTS {
                            // SAFETY: the columns from `w_from` on are checked above.
                            $to[K] = load4_past_l1(unsafe { &*w_from.add($part * PART * WEIGHTS + at) }, $policy);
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

            let mut begin = 0usize;
            while begin < its {
                let here = (its - begin).min(ROWS);
                let policy = if begin + ROWS >= its { soon } else { last };
                let mut loaded = [NOTHING; 5];
                load!(loaded, 0, policy);
                let from_pair = start + begin;
                if thread < here {
                    unsafe {
                        ROW[thread] = rows[from_pair + thread];
                        SLOT[thread] = slots[from_pair + thread];
                    }
                }
                // Rows that fill up the last 16 are zeros.
                let live = (here + 15) / 16;
                let mut at = thread;
                while at < live * 16 * CODES {
                    let (row, part) = (at / CODES, at % CODES);
                    let its = if row < here { x[from_pair * CODES + at] } else { NOTHING };
                    unsafe { *cast!(P, Quad, 4, row * CODES_APART + (part ^ row % 8)) = its };
                    at += 128;
                }
                if thread < live * 16 {
                    let its = if thread < here { of_row(x_scales, from_pair + thread) } else { [ONES; 5] };
                    each!(K in [0 1 2 3 4] {
                        unsafe { OF_X[thread * 5 + K] = its[K] };
                    });
                }
                keep!(loaded);
                thread::sync_threads();

                let mut of_x = [[0u32; 5]; 2];
                each!(I in [0 1] {
                    if I < live {
                        each!(K in [0 1 2 3 4] {
                            of_x[I][K] = unsafe { OF_X[(I * 16 + g + t % 2 * 8) * 5 + K] };
                        });
                    }
                });
                let column = warp * 8 + g;
                let mut part = 0usize;
                while part < 2 {
                    if part == 0 {
                        load!(loaded, 1, policy);
                    }
                    let mut of_w = [0u32; 5];
                    each!(K in [0 1 2 3 4] {
                        of_w[K] = unsafe { OF_W[(part * PART + column) * 5 + K] };
                    });
                    let mut sums = [[0.0f32; 4]; 2];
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
                                let value = unsafe { *cast!(W, Quad, 1, row * OUT_APART + quad * 4) };
                                let (row, slot) = unsafe { (ROW[I * 16 + row], SLOT[I * 16 + row]) };
                                let to = place_of(row, slot, width, tile * WIDE + part * PART) + quad;
                                unsafe { store4(place!(parts, to, 1), value, last) };
                            }
                        }
                    });
                    if part == 0 {
                        thread::sync_threads();
                        keep!(loaded);
                        thread::sync_threads();
                    }
                    part += 1;
                }
                begin += ROWS;
                if begin < its {
                    thread::sync_threads();
                }
            }
            thread::sync_threads();
        }
    }
}

#[cuda_module]
pub mod many {
    use super::*;

    /// Rows and columns of a tile. Each warp has 64 rows and 32 columns.
    const ROWS: usize = 128;
    const WIDE: usize = 256;
    /// Steps of 128 inner elements, of which the last has 64.
    const STEPS: usize = 5;

    /// The block's dynamic shared memory: two steps of the rows' codes and of the weights. The outputs of 16 rows take
    /// the place of the first.
    #[repr(C, align(16))]
    pub struct Room {
        codes: [Quad; 2 * ROWS * 8],
        weights: [Quad; 2 * WIDE * 4],
    }

    /// `rt_ced_w2_dense_slot_p18b_kernel<128, 256>` (:390): a tile of up to 128 rows of an expert that has more, from
    /// row `tile_row` of its rows on. Block x has columns from 256 x on.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    // No grid in the contract for the tiles: their number is on the GPU, in the only element of `count`.
    #[launch_contract(domain = 2, coordinates = u32, block = (512, 1, 1), dynamic_shared = 65536, requires = (
        rows.len() == slots.len(), tile_row.len() == tile_expert.len(), count.len() == 1, w.len() == w_scales.len(),
        width <= 256 * grid.x,
    ))]
    pub fn many_rows_to_parts(
        x: &[Quad], x_scales: &[u16], rows: &[u32], slots: &[u8], starts: &[u32], active: &[u32], tile_expert: &[u32],
        tile_row: &[u32], count: &[u32], w: &[&[Quad]], w_scales: &[&[u8]], w_offsets: &[&[u32]],
        mut parts: DisjointSlice<Quad, Grid>, first: u32, width: u32,
    ) {
        static mut OF_X: SharedArray<u32, { ROWS * 5 }, 16> = SharedArray::UNINIT;
        static mut OF_W: SharedArray<u32, { WIDE * 5 }, 16> = SharedArray::UNINIT;
        static mut ROW: SharedArray<u32, ROWS> = SharedArray::UNINIT;
        static mut SLOT: SharedArray<u8, ROWS> = SharedArray::UNINIT;

        let _ = launch;
        let nth = thread::blockIdx_y() as usize;
        let tile_column = thread::blockIdx_x() as usize * WIDE;
        let width = width as usize;
        if nth >= count[0] as usize || tile_column >= width {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let (top, left) = (warp / 8 * 64, warp % 8 * 32);
        let first_column = first as usize + tile_column;

        let which = tile_expert[nth] as usize;
        let from = tile_row[nth] as usize;
        let expert = active[which] as usize;
        let start = starts[which] as usize;
        let its = starts[which + 1] as usize - start;
        if from >= its {
            return;
        }
        let here = (its - from).min(ROWS);
        let from_pair = start + from;
        let last = evict_last();
        // More tiles of the same expert read the weights again.
        let policy = if from + ROWS < its { last } else { evict_first() };
        let x_from = &raw const x[from_pair * CODES..(from_pair + here) * CODES][0];
        let w_from = &raw const w[expert][first_column * WEIGHTS..(first_column + WIDE) * WEIGHTS][0];
        let room = DynamicSharedArray::<Room, 128>::get();
        let (codes, weights) = unsafe {
            ((&raw mut (*room).codes).cast::<Quad>(), (&raw mut (*room).weights).cast::<Quad>())
        };
        let outputs = codes.cast::<f32>();

        macro_rules! ask {
            ($step:expr) => {{
                let step: usize = $step;
                let stage = step % 2;
                // SAFETY: the rows from `x_from` and from `w_from` on are checked above, and the places are in the
                // stage's part of the room.
                let each_row = if step < 4 { 8 } else { 4 };
                let mut at = thread;
                while at < here * each_row {
                    let (row, part) = (at / each_row, at % each_row);
                    unsafe {
                        let to = codes.add((stage * ROWS + row) * 8 + (part ^ row % 8));
                        copy4(to, &*x_from.add(row * CODES + step * 8 + part), last);
                    }
                    at += 512;
                }
                let each_column = each_row / 2;
                let mut at = thread;
                while at < WIDE * each_column {
                    let (column, part) = (at / each_column, at % each_column);
                    unsafe {
                        let to = weights.add((stage * WIDE + column) * 4 + (part ^ column / 2 % 4));
                        copy4(to, &*w_from.add(column * WEIGHTS + step * 4 + part), policy);
                    }
                    at += 512;
                }
                unsafe { cp_async_commit_group() };
            }};
        }

        // Rows that fill up the last 16 are zeros.
        let mut at = here * 8 + thread;
        while at < here.next_multiple_of(16) * 8 {
            let to = at / 8 * 8 + (at % 8 ^ at / 8 % 8);
            unsafe {
                *codes.add(to) = NOTHING;
                *codes.add(ROWS * 8 + to) = NOTHING;
            }
            at += 512;
        }
        ask!(0);
        if thread < here {
            unsafe {
                ROW[thread] = rows[from_pair + thread];
                SLOT[thread] = slots[from_pair + thread];
            }
        }
        if thread < WIDE {
            let its = of_column(w_scales[expert], array_of(w_offsets, expert), first_column + thread);
            each!(K in [0 1 2 3 4] {
                unsafe { OF_W[K * WIDE + thread] = its[K] };
            });
        }
        if thread < ROWS {
            let its = if thread < here { of_row(x_scales, from_pair + thread) } else { [ONES; 5] };
            each!(K in [0 1 2 3 4] {
                unsafe { OF_X[K * ROWS + thread] = its[K] };
            });
        }

        let mut sums = [[[0.0f32; 4]; 4]; 4];
        let live = here.saturating_sub(top).div_ceil(16).min(4);
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        let mut step = 0usize;
        while step < STEPS {
            if step + 1 < STEPS {
                ask!(step + 1);
            }
            if live > 0 {
                let stage = step % 2;
                let mut of_w = [0u32; 4];
                each!(J in [0 1 2 3] {
                    of_w[J] = unsafe { OF_W[step * WIDE + left + J * 8 + g] };
                });
                each!(K in [0 1 2 3] {
                    if K < 2 || step < 4 {
                        let mut b = [[0u32; 2]; 4];
                        each!(J in [0 1 2 3] {
                            let column = left + J * 8 + g;
                            b[J] = unsafe { eight(weights.add((stage * WIDE + column) * 4 + (K ^ column / 2 % 4)), t) };
                        });
                        each!(I in [0 1 2 3] {
                            if I < live {
                                let row = top + I * 16 + lane % 16;
                                let part = (K * 2 + lane / 16) ^ row % 8;
                                let a = unsafe { wmma::ldmatrix_x4(codes.add((stage * ROWS + row) * 8 + part).cast()) };
                                let of_x = unsafe { OF_X[step * ROWS + top + I * 16 + g + t % 2 * 8] };
                                each!(J in [0 1 2 3] {
                                    sums[I][J] = unsafe { mma_mixed(sums[I][J], a, b[J], [of_x, of_w[J]], K as u16) };
                                });
                            }
                        });
                    }
                });
            }
            if step + 1 < STEPS {
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
            }
            step += 1;
        }
        thread::sync_threads();

        // Sixteen rows at a time.
        let mut sixteen = 0usize;
        while sixteen < 8 && sixteen * 16 < here {
            let some = (here - sixteen * 16).min(16);
            if warp / 8 == sixteen / 4 {
                each!(I in [0 1 2 3] {
                    if I == sixteen % 4 {
                        each!(J in [0 1 2 3] {
                            let column = left + J * 8 + t * 2;
                            each!(H in [0 1] {
                                let row = g + H * 8;
                                if row < some {
                                    let to = row * WIDE + (column / 4 ^ row % 8) * 4 + column % 4;
                                    unsafe { keep2(outputs.add(to).cast(), sums[I][J][H * 2], sums[I][J][H * 2 + 1]) };
                                }
                            });
                        });
                    }
                });
            }
            thread::sync_threads();
            let mut at = thread;
            while at < some * (WIDE / 4) {
                let (row, quad) = (at / (WIDE / 4), at % (WIDE / 4));
                let value = unsafe { *codes.add(row * (WIDE / 4) + (quad ^ row % 8)) };
                let (row, slot) = unsafe { (ROW[sixteen * 16 + row], SLOT[sixteen * 16 + row]) };
                unsafe { store4(place!(parts, place_of(row, slot, width, tile_column) + quad, 1), value, last) };
                at += 512;
            }
            thread::sync_threads();
            sixteen += 1;
        }
    }
}

/// `rt_ced_w2_slot6_combine_p18b_kernel` for places of `$width` columns, in blocks of `$threads` threads.
macro_rules! sum_parts {
    ($(#[doc = $doc:literal])* $name:ident, $width:literal, $threads:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[doc = $doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                failed.len() == 1, reserved.len() == 3, rows <= grid.x,
            ))]
            pub fn $name(
                mut parts: DisjointSlice<Quad>, shared: &[Quad], shared_stride: u32, shared_first: u32,
                mut own: DisjointSlice<Quad>, rows: u32, stride: u32, column: u32, split: [u32; 5],
                reserved: &[Reservation], which: u32, failed: &[u32], mut slab: DisjointSlice<Quad>, drop_parts: bool,
            ) {
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                if row >= rows as usize {
                    return;
                }
                let quad = thread::threadIdx_x() as usize;
                let soon = evict_first();
                let first = row * 6 * ($width / 4) + quad;
                let mut sum = load4_cg(unsafe { &*place!(parts, first, 1) }, soon);
                if shared.len() > 0 {
                    let from = (row * shared_stride as usize + shared_first as usize) / 4 + quad;
                    sum = add4(load4_cg(&shared[from], soon), sum);
                }
                each!(SLOT in [1 2 3 4 5] {
                    let part = place!(parts, first + SLOT * ($width / 4), 1);
                    sum = add4(sum, load4_cg(unsafe { &*part }, soon));
                });

                let split = Split::new(split);
                let (rank, row_there) = split.of(row as u32);
                let at = (row_there as usize * stride as usize + column as usize) / 4 + quad;
                let it = &reserved[which as usize % SLOTS];
                let peer = rank ^ it.rank;
                if peer == 0 {
                    unsafe { store4_cg(place!(own, at, 1), sum, soon) };
                } else if it.ok != 0 && it.send != 0 && failed[0] == 0 {
                    // An address outside of the slab gives an index that is outside too.
                    let begin = it.send.wrapping_sub(slab.as_mut_ptr() as u64) as usize / 16;
                    let each_peer = split.rows as usize * stride as usize / 4;
                    let to = place!(slab, begin + (peer - 1) as usize * each_peer + at, 1);
                    unsafe { store4_cg_plain(to, sum) };
                }

                if drop_parts {
                    warp::sync_mask(u32::MAX);
                    if quad % 8 == 0 {
                        each!(SLOT in [0 1 2 3 4 5] {
                            unsafe { discard(place!(parts, first + SLOT * ($width / 4), 8)) };
                        });
                    }
                }
            }
        }
    };
}

sum_parts!(
    /// `rt_ced_w2_slot6_combine_p18b_kernel<true, true>` and `<true, false>` (:659) for places of 256 columns: adds a
    /// row's six picks to the output of the shared expert, if there is one, in their order. The sum goes to the rank
    /// that goes on with the row, from column `column` on: to `own`, or to the reserved send buffer. If `drop_parts`,
    /// nobody reads the row's parts again, and their lines in L2 are dropped.
    sum_parts_256, 256, 64
);
sum_parts!(
    /// The same for places of 512 columns.
    sum_parts_512, 512, 128
);
sum_parts!(
    /// The same for places of 1024 columns.
    sum_parts_1024, 1024, 256
);
