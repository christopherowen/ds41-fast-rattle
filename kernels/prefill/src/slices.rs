//! The attention's two last matrices, the threads copying the codes themselves. The second one's inner elements lie in
//! four slices, one for each rank: a block sums the product of each slice for itself, and then adds the four sums as
//! the ranks would. `mapped_output` has the same with the tensor-memory unit.

use crate::each;
use crate::experts::ONES;
use crate::mapped::{Few, Place, corner, corner_in_group, tile_of, turned};
use crate::prim::{
    copy4, evict_first, evict_last, fp8x2, inverse_pair, largest_x2, load2, mma_codes_of, scales_for_fp8, store2,
    store4,
};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, SpaceLayout, convert, cuda_module, kernel, launch_bounds,
    launch_contract, thread, warp, wmma,
};
use ds41_common::{Grid, NOTHING, Quad};

/// Columns of a tile. It has as many rows, or half of them.
const TILE: usize = 128;

/// The steps of 16 times `QUADS` inner elements that are in shared memory at once: `N` of them, for `ROWS` rows. `S`
/// has the scales of a step.
#[repr(C, align(16))]
pub struct Stages<const N: usize, const ROWS: usize, const QUADS: usize, S> {
    x: [[[Quad; QUADS]; ROWS]; N],
    w: [[[Quad; QUADS]; TILE]; N],
    of_x: [[S; ROWS]; N],
    of_w: [[S; 4]; N],
}

/// The shared memory of `sum_in_shared`.
#[repr(C, align(16))]
pub struct Whole {
    stages: Stages<2, 128, 4, u16>,
    kept: [[f32; 2]; TILE * TILE / 2],
}

const _: () = assert!(size_of::<Stages<3, 128, 4, u16>>() == 49952 && size_of::<Whole>() == 98832);
const _: () = assert!(size_of::<Stages<2, 64, 8, u32>>() == 49696);

/// A side of the product. Everything counts bytes: `first` is where the tile's codes begin and `stride` how far its
/// rows are apart, and `of_first` and `of_stride` say the same of the scales, of which the weights have one for 32
/// rows. `some` of the rows are there.
#[derive(Clone, Copy)]
struct Side<'a, S> {
    codes: &'a [Quad],
    scales: &'a [S],
    first: usize,
    stride: usize,
    of_first: usize,
    of_stride: usize,
    some: usize,
}

impl<S: Few> Side<'_, S> {
    /// Asks for 16 bytes of a row.
    #[inline(always)]
    unsafe fn ask(&self, to: *mut Quad, row: usize, part: usize, policy: u64) {
        if row < self.some {
            unsafe { copy4(to, &self.codes[(self.first + row * self.stride) / 16 + part], policy) };
        } else {
            unsafe { *to = NOTHING };
        }
    }

    /// The scales of a step.
    #[inline(always)]
    fn scale(&self, here: bool, nth: usize, step: usize) -> S {
        if here { self.scales[(self.of_first + nth * self.of_stride) / size_of::<S>() + step] } else { S::of(ONES) }
    }

    /// The same side with other inner elements, `codes` and `scales` bytes further on.
    #[inline(always)]
    fn after(self, codes: usize, scales: usize) -> Self {
        Self { first: self.first + codes, of_first: self.of_first + scales, ..self }
    }
}

/// The sums of a warp: `TALL` times 16 rows and 32 columns, in fragments of 16 x 8.
type Sums<const TALL: usize> = [[[f32; 4]; 4]; TALL];

/// Asks for a step.
#[inline(always)]
fn ask<const N: usize, const ROWS: usize, const QUADS: usize, S: Few>(
    room: *mut Stages<N, ROWS, QUADS, S>, x: &Side<S>, w: &Side<S>, thread: usize, step: usize, policy: u64,
) {
    let stage = step % N;
    each!(I in [0 1 2 3] {
        let (row, part) = ((thread + I * 256) / QUADS, thread % QUADS);
        let to = turned::<QUADS>(row, part);
        if I < ROWS * QUADS / 256 {
            unsafe { x.ask(&raw mut (*room).x[stage][row][to], row, step * QUADS + part, policy) };
        }
        if I < TILE * QUADS / 256 {
            unsafe { w.ask(&raw mut (*room).w[stage][row][to], row, step * QUADS + part, policy) };
        }
    });
    unsafe { cp_async_commit_group() };
    if thread < ROWS {
        unsafe { (*room).of_x[stage][thread] = x.scale(thread < x.some, thread, step) };
    } else if thread < ROWS + 4 {
        let nth = thread - ROWS;
        unsafe { (*room).of_w[stage][nth] = w.scale(nth * 32 < w.some, nth, step) };
    }
}

/// Adds the products of a step to a warp's sums.
#[inline(always)]
fn add<const N: usize, const ROWS: usize, const QUADS: usize, const TALL: usize, S: Few>(
    room: *const Stages<N, ROWS, QUADS, S>, stage: usize, at: Place, sums: &mut Sums<TALL>,
) {
    let Place { warp, lane, g, t, top, left, .. } = at;
    let mut of_x = [0u32; TALL];
    each!(I in [0 1 2 3] {
        if I < TALL {
            of_x[I] = unsafe { (*room).of_x[stage][top + I * 16 + g + t % 2 * 8] }.all();
        }
    });
    let of_w = unsafe { (*room).of_w[stage][warp % 4] }.all();
    each!(BLOCK in [0 1 2 3] {
        if BLOCK < QUADS / 2 {
            let mut b = [[0u32; 4]; 2];
            each!(J in [0 1] {
                let row = left + J * 16 + lane / 16 * 8 + lane % 8;
                let part = turned::<QUADS>(row, BLOCK * 2 + lane / 8 % 2);
                b[J] = unsafe { wmma::ldmatrix_x4(&raw const (*room).w[stage][row][part] as *const u32) };
            });
            let load = |i: usize| {
                let row = top + i * 16 + lane % 16;
                let part = turned::<QUADS>(row, BLOCK * 2 + lane / 16);
                unsafe { wmma::ldmatrix_x4(&raw const (*room).x[stage][row][part] as *const u32) }
            };
            let mut a = load(0);
            each!(I in [0 1 2 3] {
                if I < TALL {
                    let next = if I + 1 < TALL { load(I + 1) } else { a };
                    each!(J in [0 1 2 3] {
                        let its = b[J / 2];
                        let its = if J % 2 == 0 { [its[0], its[1]] } else { [its[2], its[3]] };
                        sums[I][J] = unsafe { mma_codes_of(sums[I][J], a, its, [of_x[I], of_w], BLOCK as u16) };
                    });
                    a = next;
                }
            });
            let _ = a;
        }
    });
}

/// The sums of a slice of so many steps. The steps after the one that is multiplied are on their way.
#[inline(always)]
fn product<const N: usize, const ROWS: usize, const QUADS: usize, const TALL: usize, S: Few>(
    room: *mut Stages<N, ROWS, QUADS, S>, x: Side<S>, w: Side<S>, at: Place, steps: usize, policy: u64,
) -> Sums<TALL> {
    let ask = |step: usize| {
        if step < steps {
            ask(room, &x, &w, at.thread, step, policy);
        }
    };
    // With three stages, the last step that was asked for isn't needed yet.
    let wait = |later: bool| {
        unsafe {
            if N == 3 && later { cp_async_wait_group(1) } else { cp_async_wait_group(0) };
        }
        thread::sync_threads();
    };
    let mut sums = [[[0.0f32; 4]; 4]; TALL];
    ask(0);
    if N == 3 {
        ask(1);
    }
    wait(steps > 1);
    let mut step = 0usize;
    while step < steps {
        ask(step + N - 1);
        add(room, step % N, at, &mut sums);
        if step + 1 < steps {
            wait(step + 2 < steps);
        }
        step += 1;
    }
    sums
}

/// Puts a warp's sums into shared memory as bf16.
#[inline(always)]
unsafe fn gather<const TALL: usize>(to: *mut u32, sums: &Sums<TALL>, at: Place) {
    each!(I in [0 1 2 3] {
        if I < TALL {
            each!(J in [0 1 2 3] {
                let place = (at.top + I * 16 + at.g) * (TILE / 2) + at.left / 2 + J * 4 + at.t;
                let [a, b, c, d] = sums[I][J];
                unsafe {
                    *to.add(place) = convert::cvt_bf16x2_f32(a, b);
                    *to.add(place + 8 * (TILE / 2)) = convert::cvt_bf16x2_f32(c, d);
                }
            });
        }
    });
}

/// Stores a tile of bf16 values. `corner` is its place in the result, which has `m` rows of `n`, `stride` apart.
#[inline(always)]
fn store<const TALL: usize, Space: SpaceLayout>(
    from: *const Quad, y: &mut DisjointSlice<Quad, Space>, thread: usize, corner: (usize, usize), m: usize, n: usize,
    stride: usize, policy: u64,
) {
    let mut at = thread;
    while at < TALL * 32 * 16 {
        let (row, column) = (corner.0 + at / 16, corner.1 + at % 16 * 8);
        if row < m && column + 7 < n {
            let to = crate::place!(y, (row * stride + column) / 8, 1);
            unsafe { store4(to, *from.add(at), policy) };
        }
        at += 256;
    }
}

/// The sides of a product with a tile at `corner`, whose first slice of four begins each row.
macro_rules! sides {
    ($corner:ident, $x:ident, $x_scales:ident, $w:ident, $w_scales:ident, $m:ident, $n:ident,
     $x_stride:ident, $of_x_stride:ident, $w_stride:ident) => {
        (
            Side {
                codes: $x, scales: $x_scales, first: $corner.0 * $x_stride as usize, stride: $x_stride as usize,
                of_first: $corner.0 * $of_x_stride as usize, of_stride: $of_x_stride as usize,
                some: ($m as usize).saturating_sub($corner.0),
            },
            Side {
                codes: $w, scales: $w_scales, first: $corner.1 * $w_stride as usize, stride: $w_stride as usize,
                of_first: $corner.1 / 32 * ($w_stride as usize / 32), of_stride: $w_stride as usize / 32,
                some: ($n as usize).saturating_sub($corner.1),
            },
        )
    };
}

/// `rt_prefill_wob_canon4_128x128_persist_2cta_kernel` (include/ds41_prefill_wob_canon4.cuh:144): the second matrix. A
/// slice has `k` elements, a multiple of 64. A block does one tile of 128 rows and columns after another. The sums of
/// the first three slices wait in `slab`, where each block has two times 128 x 128 of them. The strides count bytes,
/// those of the slices too, but `y_stride` counts values. `n` is a multiple of 8.
#[cuda_module]
pub mod sum_in_slab {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn sum_in_slab(
        x: &[Quad], x_scales: &[u16], w: &[Quad], w_scales: &[u16], mut y: DisjointSlice<Quad>,
        mut slab: DisjointSlice<[f32; 2]>, m: u32, n: u32, k: u32, x_stride: u32, x_slice: u64, of_x_stride: u32,
        of_x_slice: u64, w_stride: u32, y_stride: u32,
    ) {
        static mut ROOM: SharedArray<Stages<3, 128, 4, u16>, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (across, down, k) = ((n as usize).div_ceil(TILE), (m as usize).div_ceil(TILE), k as usize);
        let (block, blocks) = (thread::blockIdx_x() as usize, thread::gridDim_x() as usize);
        let keep = evict_last();
        let at = Place::new(32, 0);
        let room: *mut Stages<3, 128, 4, u16> = (&raw mut ROOM).cast();
        // The first of the warp's pairs that is the lane's. Its others follow every 32.
        let own = block * (TILE * TILE) + at.warp * 1024 + at.lane;
        assert!(own + 8192 + 31 * 32 < slab.len());
        let mut tile = block;
        while tile < across * down {
            let (row, column) = tile_of(tile, down, across, 8);
            let corner = (row * TILE, column * TILE);
            let (x, w) = sides!(corner, x, x_scales, w, w_scales, m, n, x_stride, of_x_stride, w_stride);
            let mut slice = 0usize;
            while slice < 4 {
                let its_x = x.after(slice * x_slice as usize, slice * of_x_slice as usize);
                let mut sums: Sums<4> = product(room, its_x, w.after(slice * k, slice * (k / 32)), at, k / 64, keep);
                // SAFETY: the last place is checked above, and each lane has its own.
                let mut kept = |half: usize, i: usize| unsafe {
                    &raw mut *slab.get_unchecked_mut(own + half * 8192 + i * 32)
                };
                if slice == 3 {
                    thread::sync_threads();
                    let drop = evict_first();
                    each!(I in [0 1 2 3] { each!(J in [0 1 2 3] { each!(H in [0 1] {
                        let i = (I * 4 + J) * 2 + H;
                        let (two, third) = unsafe { (load2(kept(0, i), drop), load2(kept(1, i), drop)) };
                        sums[I][J][H * 2] = two[0] + (third[0] + sums[I][J][H * 2]);
                        sums[I][J][H * 2 + 1] = two[1] + (third[1] + sums[I][J][H * 2 + 1]);
                    }); }); });
                    unsafe { gather(room as *mut u32, &sums, at) };
                    thread::sync_threads();
                    let (m, n, stride) = (m as usize, n as usize, y_stride as usize);
                    store::<4, _>(room as *const Quad, &mut y, at.thread, corner, m, n, stride, drop);
                } else {
                    each!(I in [0 1 2 3] { each!(J in [0 1 2 3] { each!(H in [0 1] {
                        let to = kept(slice / 2, (I * 4 + J) * 2 + H);
                        let mut two = [sums[I][J][H * 2], sums[I][J][H * 2 + 1]];
                        if slice == 1 {
                            let one = unsafe { load2(to, keep) };
                            two = [one[0] + two[0], one[1] + two[1]];
                        }
                        unsafe { store2(to, two, keep) };
                    }); }); });
                }
                thread::sync_threads();
                slice += 1;
            }
            tile += blocks;
        }
    }
}

/// `rt_prefill_wob_canon4_smem_128x128_kernel` (include/ds41_prefill_wob_canon4.cuh:446): the same with a tile a block.
/// The sum of the first two slices waits in shared memory, and the third in registers.
#[cuda_module]
pub mod sum_in_shared {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 98832, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn sum_in_shared(
        x: &[Quad], x_scales: &[u16], w: &[Quad], w_scales: &[u16], mut y: DisjointSlice<Quad, Grid>, m: u32, n: u32,
        k: u32, x_stride: u32, x_slice: u64, of_x_stride: u32, of_x_slice: u64, w_stride: u32, y_stride: u32,
    ) {
        let _ = launch;
        let corner = corner(TILE);
        let (x, w) = sides!(corner, x, x_scales, w, w_scales, m, n, x_stride, of_x_stride, w_stride);
        let (keep, k) = (evict_last(), k as usize);
        let at = Place::new(32, 0);
        let whole = DynamicSharedArray::<Whole, 128>::get();
        let room = unsafe { &raw mut (*whole).stages };
        let kept = unsafe { &raw mut (*whole).kept as *mut [f32; 2] };
        // The place of two of the warp's sums.
        let place = |i: usize, j: usize, half: usize| unsafe {
            kept.add((at.top + i * 16 + half * 8 + at.g) * 64 + at.left / 2 + j * 4 + at.t)
        };
        let slice = |nth: usize| -> Sums<4> {
            let its_x = x.after(nth * x_slice as usize, nth * of_x_slice as usize);
            let sums = product(room, its_x, w.after(nth * k, nth * (k / 32)), at, k / 64, keep);
            thread::sync_threads();
            sums
        };
        let its = slice(0);
        each!(I in [0 1 2 3] { each!(J in [0 1 2 3] { each!(H in [0 1] {
            unsafe { *place(I, J, H) = [its[I][J][H * 2], its[I][J][H * 2 + 1]] };
        }); }); });
        let its = slice(1);
        each!(I in [0 1 2 3] { each!(J in [0 1 2 3] { each!(H in [0 1] {
            unsafe {
                let one = *place(I, J, H);
                *place(I, J, H) = [one[0] + its[I][J][H * 2], one[1] + its[I][J][H * 2 + 1]];
            }
        }); }); });
        let third = slice(2);
        let mut sums = slice(3);
        each!(I in [0 1 2 3] { each!(J in [0 1 2 3] { each!(H in [0 1] {
            let two = unsafe { *place(I, J, H) };
            sums[I][J][H * 2] = two[0] + (third[I][J][H * 2] + sums[I][J][H * 2]);
            sums[I][J][H * 2 + 1] = two[1] + (third[I][J][H * 2 + 1] + sums[I][J][H * 2 + 1]);
        }); }); });
        thread::sync_threads();
        unsafe { gather(kept as *mut u32, &sums, at) };
        thread::sync_threads();
        let (m, n, stride) = (m as usize, n as usize, y_stride as usize);
        store::<4, _>(kept as *const Quad, &mut y, at.thread, corner, m, n, stride, evict_first());
    }
}

/// 16-byte words of a row that a rank sends another between the two matrices: 2048 codes and 64 scales.
const SENT: usize = 132;

/// `rt_p15k_wo_a_quant_sp_a2a_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:81): the first matrix, in groups of `n`
/// columns with `k` inner elements each. The result goes in e4m3, with a scale for each 32 values, right to where the
/// other ranks fetch it. There are `room_for` rows, and those from `m` on are zeros. `first` is -1 if the ranks have
/// rows after one another. If not, rank `(first + row) % 4` gets the row, and each rank has room for `share` of them.
/// `high` rows of the grid's blocks do each group.
#[cuda_module]
pub mod send_middle {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    // One group along y: each has `high` rows of blocks, and only the launch says how many groups there are.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        high > 0, n <= 128 * grid.x, room_for <= 128 * high, high <= grid.y,
    ))]
    pub fn send_middle(
        x: &[Quad], x_scales: &[u16], w: &[Quad], w_scales: &[u16], mut sent: DisjointSlice<Quad, Grid>, m: u32,
        room_for: u32, n: u32, k: u32, x_stride: u32, x_group: u32, w_row: u32, w_group: u32,
        first: i32, share: u32, high: u32,
    ) {
        static mut ROOM: SharedArray<Stages<3, 128, 4, u16>, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (group, corner) = corner_in_group(high, TILE);
        let at = Place::new(32, 0);
        let thread = at.thread;
        let (m, columns) = (m as usize, group * n as usize + corner.1);
        let drop = evict_first();
        let room: *mut Stages<3, 128, 4, u16> = (&raw mut ROOM).cast();
        let (codes, scales) = (room as *const Quad, unsafe { (room as *const u32).add(4096) });
        // Stores a row's 16 codes, and the first of its threads the four scales.
        let mut put = |nth: usize| {
            let (row, part) = (corner.0 + nth / 8, nth % 8);
            if row >= room_for as usize {
                return;
            }
            let to = if first >= 0 { (first as usize + row) % 4 * share as usize + row / 4 } else { row } * SENT;
            let there = row < m;
            let its = if there { unsafe { *codes.add(nth) } } else { NOTHING };
            unsafe { store4(crate::place!(sent, to + columns / 16 + part, 1), its, drop) };
            if part == 0 {
                let its = if there { unsafe { *scales.add(nth / 8) } } else { ONES };
                let to = crate::place!(sent, to + TILE + columns / 512, 1) as *mut u32;
                unsafe { *to.add(columns / 128 % 4) = its };
            }
        };
        if corner.0 >= m {
            let mut nth = thread;
            while nth < TILE * 8 {
                put(nth);
                nth += 256;
            }
            return;
        }
        let w_first = w_row as usize + group * w_group as usize;
        let of_x_stride = x_stride / 32;
        let (x, w) = sides!(corner, x, x_scales, w, w_scales, m, n, x_stride, of_x_stride, k);
        let x = x.after(group * x_group as usize, group * x_group as usize / 32);
        let (k, keep) = (k as usize, evict_last());
        let w = w.after(w_first * k, w_first / 32 * (k / 32));
        let sums: Sums<4> = product(room, x, w, at, k / 64, keep);
        thread::sync_threads();
        each!(I in [0 1 2 3] {
            // The lower half of a fragment has rows of its own.
            let mut its = [[0u32; 4]; 2];
            let mut most = [0.0f32; 2];
            each!(H in [0 1] {
                let mut two = 0u32;
                each!(J in [0 1 2 3] {
                    its[H][J] = convert::cvt_bf16x2_f32(sums[I][J][H * 2], sums[I][J][H * 2 + 1]);
                    two = largest_x2(two, its[H][J]);
                });
                let (a, b) = convert::cvt_f32x2_bf16x2(two);
                let of_lane = a.max(b);
                let of_two = of_lane.max(warp::shuffle_xor_f32(of_lane, 1));
                most[H] = of_two.max(warp::shuffle_xor_f32(of_two, 2));
            });
            let both = scales_for_fp8(most[0], most[1]);
            each!(H in [0 1] {
                let scale = both >> (H * 8) & 0xFF;
                let by = inverse_pair(scale);
                let row = at.top + I * 16 + H * 8 + at.g;
                each!(J in [0 1 2 3] {
                    let to = unsafe { (room as *mut u16).add(row * 64 + at.left / 2 + J * 4 + at.t) };
                    unsafe { *to = fp8x2(its[H][J], by) as u16 };
                });
                if at.t == 0 {
                    unsafe { *(scales as *mut u8).add(row * 4 + at.warp % 4) = scale as u8 };
                }
            });
        });
        thread::sync_threads();
        each!(I in [0 1 2 3] { put(I * 256 + thread); });
    }
}

/// `rt_p15k_wo_b_sp_a2a_64x128_k128_kernel` (include/ds41_prefill_sp_a2a_kernels.cuh:735): the second matrix for the
/// rows of a rank, as the four ranks sent them. Each has room for `share` rows. `group` tiles one below the other are
/// done together: 24 if there are many rows, and 16 if not. `n` is a multiple of 8.
#[cuda_module]
pub mod sum_of_ranks {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        group >= 1, n <= 128 * grid.x, m <= 64 * grid.y,
    ))]
    pub fn sum_of_ranks(
        sent: &[Quad], w: &[Quad], w_scales: &[u32], mut y: DisjointSlice<Quad, Grid>, m: u32, share: u32, n: u32,
        group: u32,
    ) {
        static mut ROOM: SharedArray<Stages<2, 64, 8, u32>, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (across, down) = (thread::gridDim_x() as usize, thread::gridDim_y() as usize);
        let block = thread::blockIdx_y() as usize * across + thread::blockIdx_x() as usize;
        let (row, column) = tile_of(block, down, across, group as usize);
        let corner = (row * 64, column * TILE);
        if corner.0 >= m as usize || corner.1 >= n as usize {
            return;
        }
        let at = Place::new(32, 0);
        let at = Place { top: at.warp / 4 * 32, ..at };
        let room: *mut Stages<2, 64, 8, u32> = (&raw mut ROOM).cast();
        // SAFETY: these are the same bytes.
        let scales = unsafe { core::slice::from_raw_parts(sent.as_ptr() as *const u32, sent.len() * 4) };
        const ROW: usize = SENT * 16;
        const W_ROW: usize = 8192;
        let (x, w) = sides!(corner, sent, scales, w, w_scales, m, n, ROW, ROW, W_ROW);
        let keep = evict_last();
        let slice = |rank: usize| -> Sums<2> {
            let codes = rank * share as usize * ROW;
            let sums = product(room, x.after(codes, codes + 2048), w.after(rank * 2048, rank * 64), at, 16, keep);
            thread::sync_threads();
            sums
        };
        let sum = |a: Sums<2>, b: Sums<2>| {
            let mut sums = a;
            each!(I in [0 1] { each!(J in [0 1 2 3] { each!(K in [0 1 2 3] {
                sums[I][J][K] = a[I][J][K] + b[I][J][K];
            }); }); });
            sums
        };
        let one = slice(0);
        let two = sum(one, slice(1));
        let third = slice(2);
        let sums = sum(two, sum(third, slice(3)));
        unsafe { gather(room as *mut u32, &sums, at) };
        thread::sync_threads();
        let (m, n) = (m as usize, n as usize);
        store::<2, _>(room as *const Quad, &mut y, at.thread, corner, m, n, n, evict_first());
    }
}
