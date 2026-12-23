//! The experts of a long prefill, whose weights the tensor-memory unit copies, as ds41-fast's
//! include/ds41_prefill_moe_tma.cuh runs them. The lines below are of that file. An expert has two layers `w1` and `w3`,
//! whose product under the gate becomes e4m3 codes, and a layer `w2` that multiplies these. The weights are e2m1 with a
//! scale for 32 of them. An earlier kernel has made a list of `tiles` tiles, each with some rows of an expert: number
//! `tile_experts` of the active ones, from row `tile_rows` on.

use crate::each;
use crate::experts::{Place, array_of, by_ones, by_twos, eight, four, gated, wide};
use crate::tools::*;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all};
use cuda_device::barrier::{
    Barrier, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx, mbarrier_init, mbarrier_try_wait_parity,
};
use cuda_device::tma::TmaDescriptor;
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, shared, thread,
    warp,
};
use ds41_common::{HIDDEN, inverse};

/// Blocks of 32 inner elements of the first layers.
const BLOCKS: usize = HIDDEN / 32;
/// Four scales of 1.
const ONES: u32 = 0x7F7F_7F7F;

/// Asks for a box of a tensor. The barrier counts its bytes. `tma_load_2d_hint` (include/ds41_prefill_tma.cuh).
///
/// # Safety
/// `to` has room for the box in shared memory, and nothing touches it until the barrier's phase has ended.
#[inline(always)]
unsafe fn ask_box(to: *mut u128, map: &TmaDescriptor, column: usize, row: usize, bar: *mut Barrier, policy: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;",
            in("r") shared::cvta_generic_to_shared_u32(to as *const u8), in("l") map as *const TmaDescriptor as u64,
            in("r") column as u32, in("r") row as u32,
            in("r") shared::cvta_generic_to_shared_u32(bar as *const u8), in("l") policy, clobber("memory"),
        )
    };
}

/// Asks for the line of a tensor map.
#[inline(always)]
fn hint_map(map: &TmaDescriptor) {
    unsafe { ptx_asm!("prefetch.tensormap [%0];", in("l") map as *const TmaDescriptor as u64, clobber("memory")) };
}

/// Waits for a phase of a barrier in shared memory.
///
/// # Safety
/// The barrier has been set up.
#[inline(always)]
unsafe fn wait_for(bar: *const Barrier, phase: u32) {
    while !unsafe { mbarrier_try_wait_parity(bar, phase) } {}
}

/// Stores two bytes with a policy for the L2 cache.
#[inline(always)]
fn store_half(to: &mut u16, value: u16, policy: u64) {
    unsafe {
        ptx_asm!("st.global.L2::cache_hint.u16 [%0], %1, %2;", in("l") to as *mut u16 as u64, in("h") value, in("l") policy,
            clobber("memory"));
    }
}

/// One of four words, which stay in registers.
#[inline(always)]
fn one_of(its: [u32; 4], k: usize) -> u32 {
    let mut one = its[3];
    each!(Q in [0 1 2] {
        if k == Q {
            one = its[Q];
        }
    });
    one
}

/// Some 16 bytes of `x` that follow each other, from number `at` on.
#[inline(always)]
fn some_of<const N: usize>(x: &[u128], at: usize) -> &[u128; N] {
    assert!(at + N <= x.len());
    // SAFETY: checked above.
    unsafe { &*(x.as_ptr().add(at) as *const [u128; N]) }
}

/// A row of 160 scales for `w1` or `w3`, read four at a time. Without `offsets` it has a byte for each. Else it begins with
/// how it is packed: 1 for a least scale and a bit for each, 2 for a least scale and two bits for each, or plain bytes.
struct Row<'a> {
    bytes: &'a [u8],
    at: usize,
    kind: u32,
    least: u32,
    ones: [u32; 5],
    ahead: [u32; 4],
}

impl<'a> Row<'a> {
    #[inline(always)]
    fn of(bytes: &'a [u8], offsets: &'a [u32], row: usize) -> Self {
        let mut it = Self { bytes, at: row * BLOCKS, kind: 0, least: 0, ones: [0; 5], ahead: [ONES; 4] };
        if offsets.len() > 0 {
            it.at = offsets[row] as usize;
            it.kind = bytes[it.at] as u32;
            if it.kind == 0 {
                it.at += 1;
            } else if it.kind == 1 {
                it.least = bytes[it.at + 1] as u32 * 0x0101_0101;
                each!(K in [0 1 2 3 4] { it.ones[K] = four(bytes, it.at + 2 + K * 4); });
            } else if it.kind == 2 {
                it.least = bytes[it.at + 1] as u32 * 0x0101_0101;
            }
        }
        it
    }

    /// The four scales of a step. Steps come in order.
    #[inline(always)]
    fn read(&mut self, step: usize) -> u32 {
        if self.kind == 0 {
            if (self.bytes.as_ptr() as usize + self.at) % 16 != 0 {
                return four(self.bytes, self.at + step * 4);
            }
            if step % 4 == 0 {
                self.ahead = words(wide::<u128, 1>(self.bytes, self.at + step * 4)[0]);
            }
            one_of(self.ahead, step % 4)
        } else if self.kind == 1 {
            let bits = if step / 8 == 4 { self.ones[4] } else { one_of([self.ones[0], self.ones[1], self.ones[2], self.ones[3]], step / 8) };
            by_ones(self.least, bits >> (step % 8 * 4))
        } else if self.kind == 2 {
            by_twos(self.least, self.bytes[self.at + 2 + step] as u32)
        } else {
            four(self.bytes, self.at + 1 + step * 4)
        }
    }
}

/// Shared memory of `up_mapped`: two halves for what a step needs, and what is known of the tile's rows.
/// `SmemMoeW1W3Tma64x96` (:301).
#[repr(C, align(128))]
struct Room {
    x: [[u128; 512]; 2],
    w1: [[u128; 384]; 2],
    w3: [[u128; 384]; 2],
    bars: [Barrier; 2],
    x_scales: [[u32; 64]; 2],
    scales_1: [[u32; 96]; 2],
    scales_3: [[u32; 96]; 2],
    rows: [u32; 64],
    shares: [f32; 64],
}

const _: () = assert!(size_of::<Room>() == 43648);

#[cuda_module]
mod up_mapped {
    use super::*;

    const ROWS: usize = 64;
    const COLUMNS: usize = 96;
    const STEPS: usize = BLOCKS / 4;
    /// The bytes of a step's weights: 96 columns of `w1` and of `w3`, 64 bytes each.
    const ASKED: u32 = 2 * 64 * COLUMNS as u32;

    /// `rt_prefill_moe_w1w3_tma_64x96_kernel` (:316): the first two layers for 64 rows of an expert and 96 outputs. A step
    /// takes 128 of the inner elements. The kernel multiplies one step while the next one arrives. With `halved` (its
    /// `TILE_SPLIT` 2) two blocks share a tile of 128 rows. Of the weights either each expert has a tensor map, or with
    /// `stacked` (`USE_GRID_CONST`) there is one for all, in which the expert's rows begin at its number times `inner`.
    ///
    /// The codes of `x` have their scales in `x_scale`, or, if there is a `stride` in bytes, after each row. Then the rows from
    /// number `split` on are in `x_second`, if there is one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(192, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (192, 1, 1), dynamic_shared = 43648, requires = (
        rows.len() == shares.len(), s1.len() == s3.len(), w1.len() == w3.len(), tile_experts.len() == tile_rows.len(),
        tiles.len() == 1, stride % 16 == 0, inner % 32 == 0,
    ))]
    pub fn up_mapped(
        x: &[u128], x_second: &[u128], x_scale: &[u128], split: u32, stride: u32, rows: &[u32], shares: &[f32],
        starts: &[u32], active: &[u32], tile_experts: &[u32], tile_rows: &[u32], tiles: &[u32], w1: &[TmaDescriptor],
        s1: &[&[u8]], o1: &[&[u32]], w3: &[TmaDescriptor], s3: &[&[u8]], o3: &[&[u32]], stacked: bool, halved: bool,
        mut codes: DisjointSlice<u16>, mut scales: DisjointSlice<u8>, inner: u32,
    ) {
        let _ = launch;
        let (inner, stride) = (inner as usize, stride as usize / 16);
        let block = thread::blockIdx_y() as usize;
        let (tile, skipped) = if halved { (block / 2, block % 2 * ROWS) } else { (block, 0) };
        if tile as i32 >= tiles[0] as i32 {
            return;
        }
        let first_column = thread::blockIdx_x() as usize * COLUMNS;
        if first_column >= inner {
            return;
        }
        let place = tile_experts[tile] as usize;
        let skipped = tile_rows[tile] as usize + skipped;
        let (from, end) = (starts[place] as usize + skipped, starts[place + 1] as usize);
        if from >= end {
            return;
        }
        let some = (end - from).min(ROWS);
        let expert = active[place] as usize;
        let Place { thread, warp, lane, g, t } = Place::here();
        let map = if stacked { 0 } else { expert };
        let (w1, w3) = (&w1[map], &w3[map]);
        let line = if stacked { expert * inner } else { 0 } + first_column;
        if !stacked && thread == 0 {
            hint_map(w1);
            hint_map(w3);
        }

        let room = DynamicSharedArray::<Room, 128>::get();
        // SAFETY: the parts are within the room. Between two barriers one thread writes to each place, or the unit does.
        let bar = |half: usize| unsafe { &raw mut (*room).bars[half] };
        if thread == 0 {
            unsafe {
                mbarrier_init(bar(0), 1);
                mbarrier_init(bar(1), 1);
            }
        }
        if thread < ROWS {
            let (mut row, mut share) = (u32::MAX, 0.0);
            if thread < some {
                (row, share) = (rows[from + thread], shares[from + thread]);
            }
            unsafe {
                (*room).rows[thread] = row;
                (*room).shares[thread] = share;
            }
        }
        // Half of the threads have the scales of a row of `w1`, the others of `w3`.
        let of_1 = thread < COLUMNS;
        let its_column = thread % COLUMNS;
        let mut of_w = if of_1 {
            Row::of(s1[expert], array_of(o1, expert), first_column + its_column)
        } else {
            Row::of(s3[expert], array_of(o3, expert), first_column + its_column)
        };
        thread::sync_threads();

        // Where a row of `x` is, and in which of the two parts.
        let find = |row: usize| {
            if stride == 0 {
                (x, row * (2 * BLOCKS))
            } else if x_second.len() > 0 && row >= split as usize {
                (x_second, (row - split as usize) * stride)
            } else {
                (x, row * stride)
            }
        };
        let mut lines: [Option<&[u128; 2 * BLOCKS]>; 3] = [None; 3];
        each!(N in [0 1 2] {
            let at = N * 192 + thread;
            if at < some * 8 {
                let (its, at) = find(unsafe { (*room).rows[at / 8] } as usize);
                lines[N] = Some(some_of(its, at));
            }
        });
        let mut of_x: Option<&[u128; BLOCKS / 16]> = None;
        if thread < some {
            let row = unsafe { (*room).rows[thread] } as usize;
            of_x = if stride == 0 {
                Some(some_of(x_scale, row * (BLOCKS / 16)))
            } else {
                let (its, at) = find(row);
                Some(some_of(its, at + 2 * BLOCKS))
            };
        }
        let mut x_ahead = [ONES; 4];
        let (first, last) = (evict_first(), evict_last());
        // The weights of an expert's last rows won't be read again.
        let policy = if end - from > ROWS { last } else { first };

        macro_rules! ask {
            ($step:expr, $half:literal) => {
                let step: usize = $step;
                unsafe {
                    if thread == 0 {
                        mbarrier_arrive_expect_tx(bar($half), 1, ASKED);
                        ask_box(&raw mut (*room).w1[$half] as *mut u128, w1, step * 64, line, bar($half), policy);
                        ask_box(&raw mut (*room).w3[$half] as *mut u128, w3, step * 64, line, bar($half), policy);
                    }
                    each!(N in [0 1 2] {
                        if let Some(its) = lines[N] {
                            let at = N * 192 + thread;
                            let (row, k) = (at / 8, at % 8);
                            let to = (&raw mut (*room).x[$half] as *mut u128).add(row * 8 + (k ^ row % 8));
                            copy_16(to as *mut u32, &its[step * 8 + k], last);
                        }
                    });
                    cp_async_commit_group();
                }
                if thread < ROWS {
                    if let Some(its) = of_x {
                        if step % 4 == 0 {
                            x_ahead = words(its[step / 4]);
                        }
                    }
                    unsafe { (*room).x_scales[$half][thread] = one_of(x_ahead, step % 4) };
                }
                let its = of_w.read(step);
                unsafe {
                    if of_1 {
                        (*room).scales_1[$half][its_column] = its;
                    } else {
                        (*room).scales_3[$half][its_column] = its;
                    }
                }
            };
        }

        let (top, left) = (warp / 3 * 32, warp % 3 * 32);
        // How many sixteens of the warp's rows there are.
        let subs = (some + 15).saturating_sub(top) / 16;
        let mut gate = [[[0.0f32; 4]; 4]; 2];
        let mut up = [[[0.0f32; 4]; 4]; 2];
        macro_rules! multiply {
            ($half:literal) => {
                if subs > 0 {
                    let mut of_rows = [0u32; 2];
                    each!(S in [0 1] {
                        let row = top + S * 16 + if t % 2 == 1 { g + 8 } else { g };
                        of_rows[S] = unsafe { (*room).x_scales[$half][row] };
                    });
                    let (mut of_1, mut of_3) = ([0u32; 4], [0u32; 4]);
                    each!(J in [0 1 2 3] {
                        let column = left + J * 8 + g;
                        of_1[J] = unsafe { (*room).scales_1[$half][column] };
                        of_3[J] = unsafe { (*room).scales_3[$half][column] };
                    });
                    each!(K in [0 1 2 3] {
                        let (mut two_1, mut two_3) = ([[0u32; 2]; 4], [[0u32; 2]; 4]);
                        each!(J in [0 1 2 3] {
                            let column = left + J * 8 + g;
                            let at = column * 4 + (K ^ column / 2 % 4);
                            unsafe {
                                two_1[J] = eight((&raw const (*room).w1[$half] as *const u128).add(at) as *const u32, t);
                                two_3[J] = eight((&raw const (*room).w3[$half] as *const u128).add(at) as *const u32, t);
                            }
                        });
                        each!(S in [0 1] {
                            if S < subs {
                                let row = top + S * 16 + lane % 16;
                                let at = row * 8 + ((K * 2 + lane / 16) ^ row % 8);
                                unsafe {
                                    let its = ldmatrix_x4((&raw const (*room).x[$half] as *const u128).add(at) as *const u32);
                                    each!(J in [0 1 2 3] {
                                        let k = K as u16;
                                        gate[S][J] = mma_mixed(gate[S][J], its, two_1[J], [of_rows[S], of_1[J]], k);
                                        up[S][J] = mma_mixed(up[S][J], its, two_3[J], [of_rows[S], of_3[J]], k);
                                    });
                                }
                            }
                        });
                    });
                }
            };
        }

        ask!(0, 0);
        unsafe {
            cp_async_wait_all();
            wait_for(bar(0), 0);
        }
        thread::sync_threads();
        let mut phase = 0u32;
        let mut step = 0usize;
        while step < STEPS {
            ask!(step + 1, 1);
            multiply!(0);
            unsafe {
                cp_async_wait_all();
                wait_for(bar(1), phase);
                fence_proxy_async_shared_cta();
            }
            thread::sync_threads();
            phase ^= 1;
            if step + 2 < STEPS {
                ask!(step + 2, 0);
            }
            multiply!(1);
            if step + 2 < STEPS {
                unsafe {
                    cp_async_wait_all();
                    wait_for(bar(0), phase);
                    fence_proxy_async_shared_cta();
                }
                thread::sync_threads();
            }
            step += 2;
        }

        // A group of four lanes has the 32 results of a row.
        each!(S in [0 1] {
            if S < subs {
                each!(H in [0 1] {
                    let row = top + S * 16 + H * 8 + g;
                    let share = if row < some { unsafe { (*room).shares[row] } } else { 0.0 };
                    let mut values = [[0.0f32; 2]; 4];
                    let mut most = 0.0f32;
                    each!(J in [0 1 2 3] {
                        each!(E in [0 1] { values[J][E] = gated(gate[S][J][H * 2 + E], up[S][J][H * 2 + E], share); });
                        most = most.max(values[J][0].abs().max(values[J][1].abs()));
                    });
                    each!(FAR in [1 2] { most = most.max(warp::shuffle_xor_f32_sync(u32::MAX, most, FAR as u32)); });
                    if row < some {
                        let scale = scale_for(most);
                        let by = inverse(scale);
                        let to = (from + row) * inner + first_column + left;
                        each!(J in [0 1 2 3] {
                            let two = convert::cvt_rn_satfinite_e4m3x2_f32(values[J][0] * by, values[J][1] * by);
                            let to = to / 2 + J * 4 + t;
                            assert!(to < codes.len());
                            store_half(unsafe { codes.get_unchecked_mut(to) }, two, first);
                        });
                        if t == 0 {
                            assert!(to / 32 < scales.len());
                            store_byte(unsafe { scales.get_unchecked_mut(to / 32) }, scale, first);
                        }
                    }
                });
            }
        });
    }
}
