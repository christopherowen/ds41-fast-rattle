//! The experts of a long prefill, whose weights the tensor-memory unit copies, as ds41-fast's
//! include/ds41_prefill_moe_tma.cuh runs them. The lines below are of that file. An expert has two layers `w1` and
//! `w3`, whose product under the gate becomes e4m3 codes, and a layer `w2` that multiplies these. The weights are e2m1
//! with a scale for 32 of them. An earlier kernel has made a list of `tiles` tiles, each with some rows of an expert:
//! number `tile_experts` of the active ones, from row `tile_rows` on.

use crate::each;
use crate::experts::{Place, add_four, array_of, by_ones, by_twos, eight, four, gated, row_scales, wide};
use crate::ring::State;
use crate::tools::*;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::barrier::{
    Barrier, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx, mbarrier_init, mbarrier_try_wait_parity,
    nanosleep,
};
use cuda_device::tma::TmaDescriptor;
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, ptx_asm,
    shared, thread, warp,
};
use ds41_common::{BOXES, Grid, HIDDEN, inverse};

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
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint
                [%0], [%1, {%2, %3}], [%4], %5;",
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
        ptx_asm!("st.global.L2::cache_hint.u16 [%0], %1, %2;", in("l") to as *mut u16 as u64, in("h") value,
            in("l") policy,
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

/// A row of 160 scales for `w1` or `w3`, read four at a time. Without `offsets` it has a byte for each. Else it begins
/// with how it is packed: 1 for a least scale and a bit for each, 2 for a least scale and two bits for each, or plain
/// bytes.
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
            let bits = if step / 8 == 4 {
                self.ones[4]
            } else {
                one_of([self.ones[0], self.ones[1], self.ones[2], self.ones[3]], step / 8)
            };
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
pub mod up_mapped {
    use super::*;

    const ROWS: usize = 64;
    const COLUMNS: usize = 96;
    const STEPS: usize = BLOCKS / 4;
    /// The bytes of a step's weights: 96 columns of `w1` and of `w3`, 64 bytes each.
    const ASKED: u32 = 2 * 64 * COLUMNS as u32;

    /// `rt_prefill_moe_w1w3_tma_64x96_kernel` (:316): the first two layers for 64 rows of an expert and 96 outputs. A
    /// step takes 128 of the inner elements. The kernel multiplies one step while the next one arrives. With `halved`
    /// (its `TILE_SPLIT` 2) two blocks share a tile of 128 rows. Of the weights either each expert has a tensor map, or
    /// with `stacked` (`USE_GRID_CONST`) there is one for all, in which the expert's rows begin at its number times
    /// `inner`.
    ///
    /// The codes of `x` have their scales in `x_scale`, or, if there is a `stride` in bytes, after each row. Then the
    /// rows from number `split` on are in `x_second`, if there is one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(192, 2)]
    // No grid in the contract for the tiles: a kernel before counts them, and only the launch knows the most.
    #[launch_contract(domain = 2, coordinates = u32, block = (192, 1, 1), dynamic_shared = 43648, requires = (
        rows.len() == shares.len(), s1.len() == s3.len(), w1.len() == w3.len(), tile_experts.len() == tile_rows.len(),
        tiles.len() == 1, inner <= 96 * grid.x,
    ))]
    pub fn up_mapped(
        x: &[u128], x_second: &[u128], x_scale: &[u128], split: u32, stride: u32, rows: &[u32], shares: &[f32],
        starts: &[u32], active: &[u32], tile_experts: &[u32], tile_rows: &[u32], tiles: &[u32], w1: &[TmaDescriptor],
        s1: &[&[u8]], o1: &[&[u32]], w3: &[TmaDescriptor], s3: &[&[u8]], o3: &[&[u32]], stacked: bool, halved: bool,
        mut codes: DisjointSlice<u16, Grid>, mut scales: DisjointSlice<u8, Grid>, inner: u32,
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

        let room = DynamicSharedArray::<Room, BOXES>::get();
        // SAFETY: the parts are within the room. Between two barriers one thread writes to each place, or the unit
        // does.
        let bars = unsafe { [&raw mut (*room).bars[0], &raw mut (*room).bars[1]] };
        if thread == 0 {
            unsafe {
                mbarrier_init(bars[0], 1);
                mbarrier_init(bars[1], 1);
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
                        mbarrier_arrive_expect_tx(bars[$half], 1, ASKED);
                        ask_box(&raw mut (*room).w1[$half] as *mut u128, w1, step * 64, line, bars[$half], policy);
                        ask_box(&raw mut (*room).w3[$half] as *mut u128, w3, step * 64, line, bars[$half], policy);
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
                                let (one, three) = (&raw const (*room).w1[$half], &raw const (*room).w3[$half]);
                                two_1[J] = eight((one as *const u128).add(at) as *const u32, t);
                                two_3[J] = eight((three as *const u128).add(at) as *const u32, t);
                            }
                        });
                        each!(S in [0 1] {
                            if S < subs {
                                let row = top + S * 16 + lane % 16;
                                let at = row * 8 + ((K * 2 + lane / 16) ^ row % 8);
                                unsafe {
                                    let x = &raw const (*room).x[$half] as *const u128;
                                    let its = ldmatrix_x4(x.add(at) as *const u32);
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
            wait_for(bars[0], 0);
        }
        thread::sync_threads();
        let mut phase = 0u32;
        let mut step = 0usize;
        while step < STEPS {
            ask!(step + 1, 1);
            multiply!(0);
            unsafe {
                cp_async_wait_all();
                wait_for(bars[1], phase);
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
                    wait_for(bars[0], phase);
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

/// Shared memory of `down_mapped`: two halves for what a step needs, where later the outputs are, and what is known of
/// the tile. `SmemMoeW2Tma128` (:694).
#[repr(C, align(128))]
struct DownRoom {
    stages: [[u128; X_PART + W_PART]; 2],
    of_w: [[u32; WIDE]; DOWN_STEPS],
    of_x: [[u32; MOST]; DOWN_STEPS],
    rows: [u32; MOST],
    slots: [u8; MOST],
    bars: [Barrier; 2],
    send: u64,
    rank: u32,
    tile: u32,
}

const _: () = assert!(size_of::<DownRoom>() == 73984);

/// Rows and columns of a tile of `down_mapped`. Eight warps have 64 of the rows.
const MOST: usize = 128;
const WIDE: usize = 256;
const HALF: usize = MOST / 2;
/// What the rows and the columns have of a step, in 16 bytes, and the steps of 128 elements. The last one has 64.
const X_PART: usize = MOST * 8;
const W_PART: usize = WIDE * 4;
const DOWN_STEPS: usize = 5;
const LAST_PICK: u32 = PICKS as u32 - 1;

/// How sums go to a peer: as rows of floats, as codes of 16 bits after a header for each peer, or as floats there.
const ROWS: u32 = 0;
const CODED: u32 = 2;
/// The bytes of such a header: `kP16lHeaderBytes`.
const HEADER: usize = 128;

/// Which rank goes on with a row. Each has as many rows after one another, `rows`. If the chunk is two prompts, the
/// second begins at `second_at`, and they have `first` and `second` rows for each rank. Or, with `turn` at least 0, the
/// ranks take the rows by turns, the first row being number `turn`. `w2_direct_mr_map_token`
/// (include/ds41_prefill_w2_direct_mr_plan.hpp:335).
#[derive(Clone, Copy)]
struct Split {
    rows: u32,
    second_at: u32,
    first: u32,
    second: u32,
    turn: i32,
}

impl Split {
    /// The rank, and the row among its rows.
    #[inline(always)]
    fn of(self, row: u32) -> (u32, u32) {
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

/// A float's exponent, or 0 if it is no number or infinite.
#[inline(always)]
fn exponent(bits: u32) -> u32 {
    let its = bits >> 23 & 0xFF;
    if its == 0xFF { 0 } else { its }
}

/// What a code of 16 bits says for a zero, for a float that is too small beside the others, and for one that it can't
/// show.
const ZERO: u32 = 0x7E00;
const TINY: u32 = 0x7E01;
const OTHER: u32 = 0x7FFF;

/// The code of a float in a group whose largest exponent is `largest`. `encode_elem` (include/ds41_cdfp16_rs.hpp:302).
#[inline(always)]
fn encode(bits: u32, largest: u32) -> u16 {
    let (exponent, mantissa) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
    let below = largest.wrapping_sub(exponent);
    let its = if bits & 0x7FFF_FFFF == 0 {
        ZERO
    } else if exponent == 0xFF {
        OTHER
    } else if exponent == 0 {
        if largest >= 14 { TINY } else { OTHER }
    } else if below <= 6 {
        below << 12 | mantissa >> 11
    } else if below <= 13 {
        7 << 12 | (below - 7) << 9 | mantissa >> 14
    } else {
        TINY
    };
    (bits >> 31 << 15 | its) as u16
}

/// The lost bits of a float: 15 bits, and 16 more if its code doesn't say its exponent. The upper bit of the first says
/// if there are more. `encode_tagged_res16` (include/ds41_cdfp16_rs.hpp:431).
#[inline(always)]
fn lost(bits: u32, code: u16) -> (u16, Option<u16>) {
    if code as u32 & 0x7FFF >= TINY {
        ((0x8000 | bits >> 16 & 0x7FFF) as u16, Some(bits as u16))
    } else {
        ((bits & 0x3FFF) as u16, None)
    }
}

/// Stores eight bytes past the L1 cache.
///
/// # Safety
/// `to` is a place in a global buffer that no other thread touches.
#[inline(always)]
unsafe fn store_8_cg(to: *mut [u32; 2], a: u32, b: u32) {
    unsafe {
        ptx_asm!("st.global.cg.v2.u32 [%0], {%1, %2};", in("l") to as u64, in("r") a, in("r") b, clobber("memory"));
    }
}

/// The same with a policy for the L2 cache.
///
/// # Safety
/// As for `store_8_cg`.
#[inline(always)]
unsafe fn store_8_hinted(to: *mut [u32; 2], a: u32, b: u32, policy: u64) {
    unsafe {
        ptx_asm!("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;", in("l") to as u64, in("r") a, in("r") b,
            in("l") policy, clobber("memory"));
    }
}

/// Stores 16 bytes past the L1 cache, without a hint.
///
/// # Safety
/// As for `store_8_cg`.
#[inline(always)]
unsafe fn store_16_plain(to: *mut u128, it: [u32; 4]) {
    unsafe {
        ptx_asm!("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};", in("l") to as u64, in("r") it[0], in("r") it[1],
            in("r") it[2], in("r") it[3], clobber("memory"));
    }
}

/// Where a part of 16 bytes of an output row lies in shared memory. The rows are turned against each other, so that the
/// lanes of a warp store to different banks.
#[inline(always)]
fn turned(row: usize, part: usize) -> usize {
    row * (WIDE / 4) + (part ^ row % 8)
}

/// `$count` elements of a `DisjointSlice` from number `$at` on, with the check that a slice has.
macro_rules! span_of {
    ($it:ident, $at:expr, $count:expr) => {{
        let at: usize = $at;
        assert!($count <= $it.len() && at <= $it.len() - $count);
        // SAFETY: checked above.
        unsafe { $it.as_mut_ptr().add(at) }
    }};
}

#[cuda_module]
pub mod down_mapped {
    use super::*;

    /// `rt_prefill_moe_w2_tma_128_kernel` (:712): the last layer of the experts, 128 rows and 256 columns at a time. A
    /// row has picked six experts, and their outputs are added up in the order of the picks in `band`, so that a sum
    /// doesn't depend on which block is done first: `turns` says whose turn it is. The last one to add gives the sum to
    /// the rank that goes on with the row: to `own`, or to the send buffer `which` of the `ring`.
    ///
    /// The first pick is added to the shared expert's results, which are in `outside` or `in_band` already. The band
    /// has room for `group` tiles side by side, if it isn't 0. Else it depends on the number of rows, which `estimate`
    /// gives if it isn't
    /// 0. `drop_sums` discards what nobody reads again. `stacked` is as for `up_mapped`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    // Any grid: a block takes tasks until there are none.
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 73984, requires = (
        x.len() == 1, x_short.len() == 1, rows.len() == slots.len(), tile_experts.len() == tile_rows.len(),
        tiles.len() == 1, across > 0,
        // Without `ends`, an expert ends where the next one starts, also the last one. Without an estimate, the last
        // start says how many pairs there are.
        starts.len() >= active.len(), starts.len() + ends.len() > active.len(),
        ends.len() * ends.len() == ends.len() * active.len(), starts.len() + estimate > active.len(),
    ))]
    pub fn down_mapped(
        x: &[TmaDescriptor], x_short: &[TmaDescriptor], x_scales: &[u8], rows: &[u32], slots: &[u8], starts: &[u32],
        ends: &[u32], active: &[u32], tile_experts: &[u32], tile_rows: &[u32], tiles: &[u32], w: &[TmaDescriptor],
        stacked: bool, s: &[&[u8]], o: &[&[u32]], outside: &[u128], outside_rows: u32, in_band: bool,
        mut band: DisjointSlice<u128>, turns: &[DeviceAtomicU32], mut own: DisjointSlice<u128>,
        next: &[DeviceAtomicU32], width: u32, first_tile: u32, across: u32, stride: u32, band_from: u32, group: u32,
        estimate: u32, first_row: u32, split: [u32; 5], ring: &[State], which: u32, mode: u32, peer_bytes: u64,
        exponents_from: u64, mut slab: DisjointSlice<u128>, mut rest: DisjointSlice<u16>, mut more: DisjointSlice<u16>,
        drop_sums: bool,
    ) {
        let _ = launch;
        let place = Place::here();
        let Place { thread, warp, lane, g, t } = place;
        let (half, top, left) = (warp / 8, warp / 8 * HALF, warp % 8 * 32);
        let (width, across, stride) = (width as usize, across as usize, stride as usize);
        let split =
            Split { rows: split[0], second_at: split[1], first: split[2], second: split[3], turn: split[4] as i32 };
        let (first, last) = (evict_first(), evict_last());
        let count = tiles[0] as usize;
        let rows_about = if estimate > 0 { estimate } else { (starts[EXPERTS] / PICKS as u32).max(1) };
        let group = if group > 0 {
            group
        } else if rows_about <= 2048 {
            5
        } else if rows_about <= 4096 {
            3
        } else if rows_about <= 8192 {
            2
        } else {
            1
        };
        let group = (group as usize).min(across);

        let room = DynamicSharedArray::<DownRoom, BOXES>::get();
        let out = room as *mut u128;
        // SAFETY: the parts are within the room. Between two barriers one thread writes to each place, or the unit
        // does.
        let bars = unsafe { [&raw mut (*room).bars[0], &raw mut (*room).bars[1]] };
        if thread == 0 {
            unsafe {
                mbarrier_init(bars[0], 1);
                mbarrier_init(bars[1], 1);
                (*room).send = 0;
                (*room).rank = 0;
            }
            if ring.len() > 0 {
                let it = &ring[0].reserved[which as usize % 3];
                let usable = it.ok.get() != 0 && (mode != ROWS || ring[0].failed.get() == 0);
                unsafe {
                    (*room).rank = it.rank.get();
                    (*room).send = if usable { it.send.get() } else { 0 };
                }
            }
        }
        thread::sync_threads();

        let mut phases = [0u32; 2];
        loop {
            if thread == 0 {
                unsafe { (*room).tile = next[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            let tile = unsafe { (*room).tile } as usize;
            if tile >= count * across {
                break;
            }
            // A group of tiles that are side by side has the band at a time.
            let cycle = tile / (count * group);
            let nth = tile - cycle * (count * group);
            let side_by_side = group.min(across - cycle * group);
            let (nth, column) = (nth / side_by_side, nth % side_by_side);
            let at_tile = cycle * group + column;
            let first_column = (first_tile as usize + at_tile) * WIDE;
            let which_expert = tile_experts[nth] as usize;
            let expert = active[which_expert] as usize;
            let start = starts[which_expert] as usize;
            let end = if ends.len() > 0 { ends[which_expert] } else { starts[which_expert + 1] } as usize;
            let from = start + tile_rows[nth] as usize;
            let here = (end - from).min(MOST);
            let short = here <= HALF;
            let x_map = if short { &x_short[0] } else { &x[0] };
            let w_map = &w[if stacked { 0 } else { expert }];
            let line = if stacked { expert * width } else { 0 } + first_column;
            if !stacked && thread == 0 {
                hint_map(w_map);
            }
            macro_rules! ask {
                ($step:expr) => {
                    if thread == 0 {
                        let step: usize = $step;
                        // SAFETY: a half has room for both boxes, and nobody touches it until the barrier says so.
                        unsafe {
                            let to = &raw mut (*room).stages[step % 2] as *mut u128;
                            let bytes = (if short { X_PART / 2 } else { X_PART } + W_PART) * 16;
                            mbarrier_arrive_expect_tx(bars[step % 2], 1, bytes as u32);
                            ask_box(to, x_map, step * 128, from, bars[step % 2], first);
                            ask_box(to.add(X_PART), w_map, step * 64, line, bars[step % 2], first);
                        }
                    }
                };
            }
            ask!(0);
            if thread < here {
                unsafe {
                    (*room).rows[thread] = rows[from + thread] - first_row;
                    (*room).slots[thread] = slots[from + thread];
                }
            }
            if thread < WIDE {
                let its = row_scales::<18>(s[expert], array_of(o, expert), false, first_column + thread);
                each!(K in [0 1 2 3 4] {
                    unsafe { (*room).of_w[K][thread] = its[K] };
                });
            } else if thread < WIDE + MOST {
                let row = thread - WIDE;
                let mut its = [ONES; DOWN_STEPS];
                if row < here {
                    let all = wide::<u16, 9>(x_scales, (from + row) * 18);
                    each!(K in [0 1 2 3 4] {
                        let high = if K < 4 { all[(K * 2 + 1) % 9] } else { 0x7F7F };
                        its[K] = all[K * 2] as u32 | (high as u32) << 16;
                    });
                }
                each!(K in [0 1 2 3 4] {
                    unsafe { (*room).of_x[K][row] = its[K] };
                });
            }

            // How many of the warp's four parts of 16 rows have any.
            let live = (here + 15).saturating_sub(top) / 16;
            let mut sums = [[[0.0f32; 4]; 4]; 4];
            unsafe { wait_for(bars[0], phases[0]) };
            phases[0] ^= 1;
            thread::sync_threads();
            each!(STEP in [0 1 2 3 4] {
                const STAGE: usize = STEP % 2;
                if STEP + 1 < DOWN_STEPS {
                    ask!(STEP + 1);
                }
                if live > 0 {
                    let mut of_w = [0u32; 4];
                    each!(J in [0 1 2 3] {
                        of_w[J] = unsafe { (*room).of_w[STEP][left + J * 8 + g] };
                    });
                    each!(BLOCK in [0 1 2 3] {
                        if BLOCK < 2 || STEP < 4 {
                            let mut b = [[0u32; 2]; 4];
                            each!(J in [0 1 2 3] {
                                let column = left + J * 8 + g;
                                let at = X_PART + column * 4 + (BLOCK ^ column / 2 % 4);
                                b[J] = unsafe { eight(&raw const (*room).stages[STAGE][at] as *const u32, t) };
                            });
                            each!(I in [0 1 2 3] {
                                if I < live {
                                    let row = top + I * 16 + lane % 16;
                                    let at = row * 8 + ((BLOCK * 2 + lane / 16) ^ row % 8);
                                    let a = unsafe { ldmatrix_x4(&raw const (*room).stages[STAGE][at] as *const u32) };
                                    let of_x = unsafe { (*room).of_x[STEP][top + I * 16 + g + t % 2 * 8] };
                                    each!(J in [0 1 2 3] {
                                        sums[I][J] =
                                            unsafe { mma_mixed(sums[I][J], a, b[J], [of_x, of_w[J]], BLOCK as u16) };
                                    });
                                }
                            });
                        }
                    });
                }
                if STEP + 1 < DOWN_STEPS {
                    unsafe { wait_for(bars[1 - STAGE], phases[1 - STAGE]) };
                    phases[1 - STAGE] ^= 1;
                    unsafe { fence_proxy_async_shared_cta() };
                }
                thread::sync_threads();
            });

            // Where the sums are while they aren't complete, and what says whose turn it is to add to one.
            let to_column = first_column - band_from as usize;
            let base = (cycle * PICKS) as u32;
            let final_cycle = at_tile + group >= across;
            let mut part = 0usize;
            while part < 2 {
                let some = here.saturating_sub(part * HALF).min(HALF);
                if some == 0 {
                    break;
                }
                if half == part {
                    each!(I in [0 1 2 3] {
                        each!(H in [0 1] {
                            let row = I * 16 + H * 8 + g;
                            if row < some {
                                each!(J in [0 1 2 3] {
                                    let column = left + J * 8 + t * 2;
                                    unsafe {
                                        let to = out.add(turned(row, column / 4)) as *mut [f32; 2];
                                        *to.add(column % 4 / 2) = [sums[I][J][H * 2], sums[I][J][H * 2 + 1]];
                                    }
                                });
                            }
                        });
                    });
                }
                thread::sync_threads();
                let mut waiting = 0u32;
                each!(I in [0 1 2 3] {
                    if warp + I * 16 < some {
                        waiting |= 1 << I;
                    }
                });
                let mut in_vain = 0u32;
                while waiting != 0 {
                    let mut release = 0u32;
                    let mut any = false;
                    each!(I in [0 1 2 3] {
                        if waiting >> I & 1 != 0 {
                            let at = warp + I * 16;
                            let (row, slot) = unsafe {
                                ((*room).rows[part * HALF + at] as usize, (*room).slots[part * HALF + at] as u32)
                            };
                            let turn = &turns[row * group + column];
                            let ready = (lane == 0 && turn.load(Acquire) == base + slot) as u32;
                            if warp::shuffle(ready, 0) != 0 {
                                warp::sync_mask(u32::MAX);
                                any = true;
                                waiting &= !(1 << I);
                                let mine = |part: usize| words(unsafe { *out.add(turned(at, part)) });
                                let (mut a, mut b) = (mine(lane), mine(lane + 32));
                                let sum = span_of!(band, (row * group + column) * (WIDE / 4), 64);
                                let from_outside =
                                    slot == 0 && outside.len() > 0 && (!in_band || row < outside_rows as usize);
                                if from_outside || in_band || slot > 0 {
                                    let (mut before, mut policy) = (sum as *const u128, last);
                                    if from_outside {
                                        let at = (row * width + first_column) / 4;
                                        before = &raw const outside[at..at + 64][0];
                                        policy = first;
                                    } else if slot == LAST_PICK && final_cycle {
                                        policy = first;
                                    }
                                    // SAFETY: both have 64 parts, and it is the row's turn.
                                    unsafe {
                                        a = add_four(load_16_cg(&*before.add(lane), policy), a);
                                        b = add_four(load_16_cg(&*before.add(lane + 32), policy), b);
                                    }
                                }
                                if slot < LAST_PICK {
                                    release |= 1 << I;
                                    unsafe {
                                        store_16_cg(&mut *sum.add(lane), whole(a), last);
                                        store_16_cg(&mut *sum.add(lane + 32), whole(b), last);
                                    }
                                } else {
                                    // The row is complete. It goes to the rank that goes on with it.
                                    let (rank, row_there) = split.of(row as u32);
                                    let (peer, send) = unsafe { (rank ^ (*room).rank, (*room).send) };
                                    let at = row_there as usize * stride + to_column;
                                    if peer == 0 {
                                        let to = span_of!(own, at / 4, 64);
                                        unsafe {
                                            store_16_cg(&mut *to.add(lane), whole(a), first);
                                            store_16_cg(&mut *to.add(lane + 32), whole(b), first);
                                        }
                                    } else if send != 0 {
                                        let peer = (peer - 1) as usize;
                                        // An address outside of the slab gives an index that is outside too.
                                        let begin = send.wrapping_sub(slab.as_mut_ptr() as u64) as usize;
                                        let of_peer = split.rows as usize * stride;
                                        let begin = if mode == ROWS {
                                            begin + peer * of_peer * 4
                                        } else {
                                            begin + peer * peer_bytes as usize + HEADER
                                        };
                                        if mode != CODED {
                                            let to = span_of!(slab, (begin + at * 4) / 16, 64);
                                            unsafe {
                                                store_16_plain(to.add(lane), a);
                                                store_16_plain(to.add(lane + 32), b);
                                            }
                                        } else {
                                            let codes = span_of!(slab, (begin + at * 2) / 16, 32) as *mut [u32; 2];
                                            let rest = span_of!(rest, peer * of_peer + at, 256) as *mut [u32; 2];
                                            let more = span_of!(more, peer * of_peer + at, 256);
                                            // Codes for 128 floats, 4 in each lane. Eight lanes share an exponent.
                                            let coded = |it: [u32; 4], lane: usize| {
                                                let mut largest = exponent(it[0])
                                                    .max(exponent(it[1]))
                                                    .max(exponent(it[2]).max(exponent(it[3])));
                                                each!(FAR in [1 2 4] {
                                                    largest = largest.max(warp::shuffle_xor(largest, FAR as u32));
                                                });
                                                let (mut code, mut low) = ([0u32; 4], [0u32; 4]);
                                                each!(K in [0 1 2 3] {
                                                    code[K] = encode(it[K], largest) as u32;
                                                });
                                                // SAFETY: the parts of 256 elements are there, and each lane has its
                                                // own.
                                                unsafe {
                                                    let (a, b) = (code[0] | code[1] << 16, code[2] | code[3] << 16);
                                                    store_8_cg(codes.add(lane), a, b);
                                                    each!(K in [0 1 2 3] {
                                                        let (its, beyond) = lost(it[K], code[K] as u16);
                                                        low[K] = its as u32;
                                                        if let Some(beyond) = beyond {
                                                            *more.add(lane * 4 + K) = beyond;
                                                        }
                                                    });
                                                    let (a, b) = (low[0] | low[1] << 16, low[2] | low[3] << 16);
                                                    store_8_hinted(rest.add(lane), a, b, first);
                                                }
                                                let all = |k: u32| warp::shuffle(largest, k * 8) << (k * 8);
                                                all(0) | all(1) | all(2) | all(3)
                                            };
                                            let (low, high) = (coded(a, lane), coded(b, lane + 32));
                                            let to = begin + exponents_from as usize + at / 32;
                                            let to_all = span_of!(slab, to / 16, 1) as *mut [u32; 2];
                                            if lane == 0 {
                                                unsafe { store_8_cg(to_all.add(to % 16 / 8), low, high) };
                                            }
                                        }
                                    }
                                    if drop_sums && final_cycle {
                                        warp::sync_mask(u32::MAX);
                                        if lane < 8 {
                                            unsafe { discard(&mut *(sum.add(lane * 8) as *mut [u128; 8])) };
                                        }
                                    }
                                    if !final_cycle {
                                        release |= 1 << I;
                                    } else if lane == 0 {
                                        turn.store(0, Relaxed);
                                    }
                                }
                            }
                        }
                    });
                    if release != 0 {
                        fence::threadfence();
                        warp::sync_mask(u32::MAX);
                        if lane == 0 {
                            each!(I in [0 1 2 3] {
                                if release >> I & 1 != 0 {
                                    let at = part * HALF + warp + I * 16;
                                    let (row, slot) = unsafe { ((*room).rows[at] as usize, (*room).slots[at] as u32) };
                                    turns[row * group + column].store(base + slot + 1, Release);
                                }
                            });
                        }
                    }
                    if any {
                        in_vain = 0;
                    } else {
                        in_vain += 1;
                        if in_vain > 8 {
                            unsafe { nanosleep(64) };
                        } else if in_vain > 2 {
                            unsafe { nanosleep(32) };
                        }
                    }
                }
                unsafe { fence_proxy_async_shared_cta() };
                thread::sync_threads();
                part += 1;
            }
        }
    }
}
