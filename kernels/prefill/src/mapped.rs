//! Dense layers of a long prefill, whose tiles the tensor-memory unit copies. A block has 128 rows of the result, and
//! takes 64 or 128 of the inner elements at a time.
//!
//! The lines are those of ds41-fast's include/ds41_prefill_tma.cuh.

use crate::experts::{ONES, ask_box, gated, wait_for};
use crate::prim::{
    evict_first, evict_last, four_scales, fp8_pair, fp8x4, inverse, inverse_pair, largest_of_32, load2,
    mma_codes_of, scale_for_fp8, sin_cos, store2, store4, store4_cg,
};
use crate::{each, place};
use cuda_device::barrier::{
    Barrier, barrier_cta_sync_aligned, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
    mbarrier_init,
};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SpaceLayout, convert, cuda_module, kernel, launch_bounds, launch_contract,
    ptx_asm, shared, thread, warp, wmma,
};
use ds41_common::{Grid, Quad, put};

/// Rows of a block.
const ROWS: usize = 128;

/// How the scales of a step lie in shared memory: two or four blocks of 32 elements.
pub trait Few: Copy {
    fn of(scales: u32) -> Self;
    fn all(self) -> u32;
}
impl Few for u16 {
    #[inline(always)]
    fn of(scales: u32) -> Self {
        scales as u16
    }
    #[inline(always)]
    fn all(self) -> u32 {
        self as u32
    }
}
impl Few for u32 {
    #[inline(always)]
    fn of(scales: u32) -> Self {
        scales
    }
    #[inline(always)]
    fn all(self) -> u32 {
        self
    }
}

/// Shared memory of a block: `SmemTmaDense` (:459). The result takes the place of `x` and `w` once the products are
/// done. `WIDE` columns, 16 times `QUADS` inner elements, and `LINES` scales for the columns.
#[repr(C, align(128))]
struct Room<const WIDE: usize, const QUADS: usize, const STAGES: usize, const LINES: usize, const BARS: usize, S> {
    x: [[[Quad; QUADS]; ROWS]; STAGES],
    w: [[[Quad; QUADS]; WIDE]; STAGES],
    of_x: [[S; ROWS]; STAGES],
    of_w: [[S; LINES]; STAGES],
    bars: [Barrier; BARS],
}

/// Where a part of a row is in shared memory. The unit swizzles boxes so that a tensor core's lanes read from different
/// banks.
#[inline(always)]
pub fn turned<const QUADS: usize>(row: usize, part: usize) -> usize {
    if QUADS == 8 { part ^ row % 8 } else { part ^ row / 2 % 4 }
}

/// A thread's place in its block, whose warps have 64 rows each.
#[derive(Clone, Copy)]
pub struct Place {
    pub thread: usize,
    pub warp: usize,
    pub lane: usize,
    pub g: usize,
    pub t: usize,
    /// The first row and column of the warp, and how far the second half of its columns is from the first.
    pub top: usize,
    pub left: usize,
    pub apart: usize,
}

impl Place {
    #[inline(always)]
    pub fn new(columns: usize, apart: usize) -> Self {
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        Self { thread, warp, lane, g: lane / 4, t: lane % 4, top: warp / 4 * 64, left: warp % 4 * columns, apart }
    }
}

/// The tile of a block, first in the direction in which `group` tiles after one another are done together, because they
/// share what they read, and then in the other one.
#[inline(always)]
pub fn tile_of(block: usize, along: usize, across: usize, group: usize) -> (usize, usize) {
    let nth = block / (group * across);
    let first = nth * group;
    let some = (along - first).min(group);
    let rest = block - nth * (group * across);
    (first + rest % some, rest / some)
}

/// The first row and column of a block, the grid having the tiles of columns along x. Eight tiles one below the other
/// are done together.
#[inline(always)]
pub fn corner(wide: usize) -> (usize, usize) {
    corner_in_group(thread::gridDim_y(), wide).1
}

/// The same where groups lie side by side, and `high` rows of the grid's blocks do each. Returns the group first.
#[inline(always)]
pub fn corner_in_group(high: u32, wide: usize) -> (usize, (usize, usize)) {
    let across = thread::gridDim_x() as usize;
    let block = (thread::blockIdx_y() % high) as usize * across + thread::blockIdx_x() as usize;
    let (row, column) = tile_of(block, high as usize, across, 8);
    ((thread::blockIdx_y() / high) as usize, (row * ROWS, column * wide))
}

/// One of the sides of a product: 128 rows of `x`, or the columns of the weights, which lie in rows too.
#[derive(Clone, Copy)]
struct Side<'a> {
    map: &'a TmaDescriptor,
    /// Where the block's part begins.
    column: usize,
    row: usize,
    policy: u64,
    /// Its scales, two in an element. The block's first one is number `first`. `stride` later comes that of the next
    /// row, or of the next 32 columns, and `slice` later that of the next slice of the inner elements. `some` rows have
    /// any.
    scales: &'a [u16],
    first: usize,
    stride: usize,
    slice: usize,
    some: usize,
}

impl Side<'_> {
    #[inline(always)]
    fn scale<const QUADS: usize>(&self, row: usize, slice: usize, step: usize, whole: bool) -> u32 {
        if row >= self.some {
            return ONES;
        }
        let at = (self.first + row * self.stride + slice * self.slice) / 2 + step * (QUADS / 4);
        if QUADS == 8 && whole { four_scales(self.scales, at) } else { self.scales[at] as u32 | 0x7F7F_0000 }
    }
}

/// Makes a barrier wait for so many bytes too, without arriving at it.
#[inline(always)]
unsafe fn expect(bar: *mut Barrier, bytes: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;",
            in("r") shared::cvta_generic_to_shared_u32(bar as *const u8), in("r") bytes, clobber("memory"),
        )
    };
}

/// The product of a block, which goes on from slice to slice of the inner elements.
struct Product<
    'a, const WIDE: usize, const QUADS: usize, const STAGES: usize, const LINES: usize, const BARS: usize, S,
> {
    room: *mut Room<WIDE, QUADS, STAGES, LINES, BARS, S>,
    at: Place,
    x: Side<'a>,
    w: Side<'a>,
    /// Other weights for the second half of the columns.
    second: Option<Side<'a>>,
    slices: usize,
    /// Steps and blocks of 32 elements in a slice.
    steps: usize,
    blocks: usize,
    /// What will be asked for next, the stage that is added next, and the phases of the barriers.
    next: (usize, usize),
    stage: usize,
    phases: u32,
}

impl<'a, const WIDE: usize, const QUADS: usize, const STAGES: usize, const LINES: usize, const BARS: usize, S: Few>
    Product<'a, WIDE, QUADS, STAGES, LINES, BARS, S>
{
    /// Sets the barriers up and asks for the first steps. All threads of the block call it.
    #[inline(always)]
    fn new(
        room: *mut Room<WIDE, QUADS, STAGES, LINES, BARS, S>, at: Place, x: Side<'a>, w: Side<'a>,
        second: Option<Side<'a>>, slices: usize, k: usize,
    ) -> Self {
        let steps = (k + QUADS * 16 - 1) / (QUADS * 16);
        let mut it = Self { room, at, x, w, second, slices, steps, blocks: k / 32, next: (0, 0), stage: 0, phases: 0 };
        if steps == 0 {
            it.next = (slices, 0);
        }
        if at.thread == 0 {
            each!(I in [0 1 2] {
                if I < STAGES {
                    unsafe { mbarrier_init(it.bar(I), 1) };
                }
            });
        }
        thread::sync_threads();
        each!(I in [0 1] {
            if I + 1 < STAGES {
                it.ask(I);
            }
        });
        thread::sync_threads();
        it
    }

    #[inline(always)]
    fn bar(&self, stage: usize) -> *mut Barrier {
        unsafe { (&raw mut (*self.room).bars as *mut Barrier).add(stage) }
    }

    /// Asks for the next step, if there is one.
    #[inline(always)]
    fn ask(&mut self, stage: usize) {
        let (slice, step) = self.next;
        if slice >= self.slices {
            return;
        }
        let (room, thread, bar) = (self.room, self.at.thread, self.bar(stage));
        if thread == 0 {
            let at = (slice * self.steps + step) * (QUADS * 16);
            let (x, w) = (&self.x, &self.w);
            unsafe {
                mbarrier_arrive_expect_tx(bar, 1, ((ROWS + WIDE) * QUADS * 16) as u32);
                let to = &raw mut (*room).x[stage][0][0];
                ask_box(to, x.map, (x.column + at) as u32, x.row as u32, bar, x.policy);
                let to = &raw mut (*room).w[stage][0][0];
                ask_box(to, w.map, (w.column + at) as u32, w.row as u32, bar, w.policy);
                if let Some(w) = &self.second {
                    ask_box(to.add(WIDE / 2 * QUADS), w.map, (w.column + at) as u32, w.row as u32, bar, w.policy);
                }
            }
        }
        let whole = step * (QUADS / 2) + 4 <= self.blocks;
        if thread < ROWS {
            unsafe { (*room).of_x[stage][thread] = S::of(self.x.scale::<QUADS>(thread, slice, step, whole)) };
        }
        if thread < LINES {
            let scales = match &self.second {
                Some(w) if thread >= LINES / 2 => w.scale::<QUADS>(thread - LINES / 2, slice, step, whole),
                _ => self.w.scale::<QUADS>(thread, slice, step, whole),
            };
            unsafe { (*room).of_w[stage][thread] = S::of(scales) };
        }
        self.next = if step + 1 == self.steps { (slice + 1, 0) } else { (slice, step + 1) };
    }

    /// Multiplies a slice. Gives the warp's sums of 64 rows and of 8 times `LINES` columns, in fragments of 16 x 8.
    #[inline(always)]
    fn slice(&mut self) -> [[[f32; 4]; LINES]; 4] {
        let mut sums = [[[0.0f32; 4]; LINES]; 4];
        let mut step = 0usize;
        while step < self.steps {
            let stage = self.stage;
            self.ask(if stage == 0 { STAGES - 1 } else { stage - 1 });
            unsafe { wait_for(self.bar(stage), self.phases >> stage & 1) };
            self.phases ^= 1 << stage;
            unsafe { add(self.room, stage, self.at, step * (QUADS / 2) + 2 < self.blocks, &mut sums) };
            unsafe { fence_proxy_async_shared_cta() };
            thread::sync_threads();
            self.stage = if stage + 1 == STAGES { 0 } else { stage + 1 };
            step += 1;
        }
        sums
    }
}

/// Adds the products of a stage to a warp's sums. A step of 128 elements may have only the first 64, without `whole`.
#[inline(always)]
unsafe fn add<
    const WIDE: usize, const QUADS: usize, const STAGES: usize, const LINES: usize, const BARS: usize, S: Few,
>(
    room: *const Room<WIDE, QUADS, STAGES, LINES, BARS, S>, stage: usize, at: Place, whole: bool,
    sums: &mut [[[f32; 4]; LINES]; 4],
) {
    let Place { lane, g, t, top, left, apart, .. } = at;
    let mut of_x = [0u32; 4];
    each!(I in [0 1 2 3] {
        of_x[I] = unsafe { (*room).of_x[stage][top + I * 16 + g + t % 2 * 8] }.all();
    });
    let mut of_w = [0u32; 2];
    each!(I in [0 1] {
        if I * 4 < LINES {
            of_w[I] = unsafe { (*room).of_w[stage][(left + I * apart) / 32] }.all();
        }
    });
    macro_rules! load {
        (x, $block:ident, $i:expr) => {{
            let row = top + $i * 16 + lane % 16;
            let from = unsafe { &raw const (*room).x[stage][row][turned::<QUADS>(row, $block * 2 + lane / 16)] };
            unsafe { wmma::ldmatrix_x4(from as *const u32) }
        }};
        (w, $block:ident, $j:expr) => {{
            let row = left + $j % 2 * 16 + $j / 2 * apart + lane / 16 * 8 + lane % 8;
            let from = unsafe { &raw const (*room).w[stage][row][turned::<QUADS>(row, $block * 2 + lane / 8 % 2)] };
            let its = unsafe { wmma::ldmatrix_x4(from as *const u32) };
            [[its[0], its[1]], [its[2], its[3]]]
        }};
    }
    macro_rules! blocks {
        ($blocks:tt) => {
            each!(BLOCK in $blocks {
                if LINES == 8 {
                    let mut a = [[0u32; 4]; 4];
                    each!(I in [0 1 2 3] {
                        a[I] = load!(x, BLOCK, I);
                    });
                    each!(J in [0 1 2 3] {
                        let b = load!(w, BLOCK, J);
                        each!(I in [0 1 2 3] {
                            each!(H in [0 1] {
                                let to = &mut sums[I][J * 2 + H];
                                *to = unsafe { mma_codes_of(*to, a[I], b[H], [of_x[I], of_w[J / 2]], BLOCK as u16) };
                            });
                        });
                    });
                } else {
                    let b = [load!(w, BLOCK, 0), load!(w, BLOCK, 1)];
                    each!(I in [0 1 2 3] {
                        let a = load!(x, BLOCK, I);
                        each!(J in [0 1 2 3] {
                            let to = &mut sums[I][J];
                            *to = unsafe { mma_codes_of(*to, a, b[J / 2][J % 2], [of_x[I], of_w[0]], BLOCK as u16) };
                        });
                    });
                }
            });
        };
    }
    blocks!([0 1]);
    if QUADS == 8 && whole {
        blocks!([2 3]);
    }
}

/// Puts a warp's sums into shared memory as bf16, in rows of `WIDE`.
#[inline(always)]
unsafe fn gather<const WIDE: usize, const LINES: usize>(to: *mut u32, sums: &[[[f32; 4]; LINES]; 4], at: Place) {
    each!(I in [0 1 2 3] {
        each!(J in [0 1 2 3 4 5 6 7] {
            if J < LINES {
                let place = (at.top + I * 16 + at.g) * (WIDE / 2) + (at.left + J * 8) / 2 + at.t;
                let [a, b, c, d] = sums[I][J];
                unsafe {
                    *to.add(place) = convert::cvt_bf16x2_f32(a, b);
                    *to.add(place + 8 * (WIDE / 2)) = convert::cvt_bf16x2_f32(c, d);
                }
            }
        });
    });
}

/// Stores a block's bf16 values, eight at a time. `corner` is its place in the result, which has `m` rows of `n`.
#[inline(always)]
fn store<const WIDE: usize, Space: SpaceLayout>(
    from: *const Quad, y: &mut DisjointSlice<Quad, Space>, thread: usize, corner: (usize, usize), m: usize, n: usize,
    stride: usize, policy: u64,
) {
    let mut at = thread;
    while at < ROWS * WIDE / 8 {
        let (row, column) = (corner.0 + at / (WIDE / 8), corner.1 + at % (WIDE / 8) * 8);
        if row < m && column < n {
            let to = place!(y, (row * stride + column) / 8, 1);
            unsafe { store4(to, *from.add(at), policy) };
        }
        at += 256;
    }
}

const _: () = assert!(size_of::<Room<128, 4, 3, 4, 3, u16>>() == 50048);
const _: () = assert!(size_of::<Room<256, 8, 2, 8, 2, u32>>() == 99456);

/// `rt_tma_256t_dense_kernel` (:564) with its three sets of template arguments: `m` rows of `x`, each of `k` e4m3
/// codes, times `n` rows of weights. `k` is a multiple of 64 and `n` of 128. The strides count codes.
#[cuda_module]
pub mod mapped {
    use super::*;

    /// `<128, 128, 64, 3, 2, true, false, true, true, true>`: the queries in bf16. If there are positions, the last 64
    /// of each 512 values are turned by them. Four tiles side by side are done together. The weights begin at row
    /// `w_row`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 50048, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn mapped_queries(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, w_row: u32, positions: &[i32], speeds: &[f32],
    ) {
        let _ = launch;
        let (m, n, k, w_row) = (m as usize, n as usize, k as usize, w_row as usize);
        let (across, down) = (thread::gridDim_x() as usize, thread::gridDim_y() as usize);
        let block = thread::blockIdx_y() as usize * across + thread::blockIdx_x() as usize;
        let (column, row) = tile_of(block, across, down, 4);
        let (row, column) = (row * ROWS, column * 128);
        let (first, last) = (evict_first(), evict_last());
        let at = Place::new(32, 0);
        let room = DynamicSharedArray::<Room<128, 4, 3, 4, 3, u16>, 128>::get();
        let stride = k / 32;
        let x = Side {
            map: x, column: 0, row, policy: last, scales: x_scales, first: row * stride, stride, slice: 0,
            some: m.saturating_sub(row),
        };
        let w = Side {
            map: w, column: 0, row: w_row + column, policy: first, scales: w_scales,
            first: (w_row + column) / 32 * stride, stride, slice: 0, some: n.saturating_sub(column).div_ceil(32),
        };
        let sums = Product::new(room, at, x, w, None, 1, k).slice();
        let values = room as *mut u32;
        unsafe { gather::<128, 4>(values, &sums, at) };
        thread::sync_threads();
        if positions.len() > 0 && column % 512 == 384 {
            let speed = speeds[at.lane];
            let mut line = at.warp;
            while line < ROWS {
                if row + line < m {
                    let (sine, cosine) = sin_cos(positions[row + line] as f32 * speed);
                    let to = unsafe { values.add(line * 64 + 32 + at.lane) };
                    let (a, b) = convert::cvt_f32x2_bf16x2(unsafe { *to });
                    let turned =
                        convert::cvt_bf16x2_f32(cosine.mul_add(a, -(sine * b)), cosine.mul_add(b, sine * a));
                    unsafe { *to = turned };
                }
                line += 8;
            }
            thread::sync_threads();
        }
        store::<128, _>(room as *const Quad, &mut y, at.thread, (row, column), m, n, n, first);
    }

    /// `<128, 256, 128, 2, 1, true, true, false, false, false>`: a result in e4m3 with a scale for each 32 values.
    /// There are groups side by side, and `high` rows of the grid's blocks do each. `x_group`, `y_group` and `w_group`
    /// lead from one to the next.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    // One group along y: each has `high` rows of blocks, and only the launch says how many groups there are.
    #[launch_contract(
        domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 99456,
        requires = (high > 0, n <= 256 * grid.x, m <= 128 * high, high <= grid.y),
    )]
    pub fn mapped_codes(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut codes: DisjointSlice<u32, Grid>, mut scales: DisjointSlice<u8, Grid>, m: u32, n: u32, k: u32, w_row: u32,
        x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, w_group: u32, high: u32,
    ) {
        let _ = launch;
        let (m, n, k, y_stride) = (m as usize, n as usize, k as usize, y_stride as usize);
        let (group, (row, column)) = corner_in_group(high, 256);
        let (x_from, y_from) = (group * x_group as usize, group * y_group as usize);
        let w_row = w_row as usize + group * w_group as usize;
        let last = evict_last();
        let at = Place::new(64, 32);
        let room = DynamicSharedArray::<Room<256, 8, 2, 8, 2, u32>, 128>::get();
        let stride = x_stride as usize / 32;
        let x = Side {
            map: x, column: x_from, row, policy: last, scales: x_scales, first: row * stride + x_from / 32, stride,
            slice: 0, some: m.saturating_sub(row),
        };
        let w = Side {
            map: w, column: 0, row: w_row + column, policy: last, scales: w_scales,
            first: (w_row + column) / 32 * (k / 32), stride: k / 32, slice: 0,
            some: n.saturating_sub(column).div_ceil(32),
        };
        let sums = Product::new(room, at, x, w, None, 1, k).slice();
        let values = room as *mut u32;
        unsafe { gather::<256, 8>(values, &sums, at) };
        thread::sync_threads();
        // Eight lanes do 32 values.
        let part = at.thread % 8;
        let mut nth = at.thread / 8;
        while nth < ROWS * 8 {
            let (line, block) = (nth / 8, nth % 8);
            let (row, column) = (row + line, column + block * 32);
            if row < m && column < n {
                let from = unsafe { values.add(line * 128 + block * 16 + part * 2) };
                let (low, high) = unsafe { (*from, *from.add(1)) };
                let scale = scale_for_fp8(largest_of_32(low, high));
                put!(codes, (row * y_stride + y_from + column) / 4 + part, fp8x4(low, high, inverse_pair(scale)));
                if part == 0 {
                    put!(scales, row * (y_stride / 32) + (y_from + column) / 32, scale as u8);
                }
            }
            nth += 32;
        }
    }

    /// `<128, 128, 64, 3, 2, false, false, false, false, false>`: a result in f32, which stays in L2 if `keep` says so.
    /// The weights begin at row `w_row` and column `w_column`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 50048, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn mapped_floats(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, w_row: u32, w_column: u32, w_stride: u32,
        x_stride: u32, y_stride: u32, keep: bool,
    ) {
        let _ = launch;
        let (m, n, k, w_row, w_column) = (m as usize, n as usize, k as usize, w_row as usize, w_column as usize);
        let (row, column) = corner(128);
        let (first, last) = (evict_first(), evict_last());
        let at = Place::new(32, 0);
        let room = DynamicSharedArray::<Room<128, 4, 3, 4, 3, u16>, 128>::get();
        let stride = x_stride as usize / 32;
        let x = Side {
            map: x, column: 0, row, policy: last, scales: x_scales, first: row * stride, stride, slice: 0,
            some: m.saturating_sub(row),
        };
        let stride = w_stride as usize / 32;
        let w = Side {
            map: w, column: w_column, row: w_row + column, policy: last, scales: w_scales,
            first: (w_row + column) / 32 * stride + w_column / 32, stride, slice: 0,
            some: n.saturating_sub(column).div_ceil(32),
        };
        let sums = Product::new(room, at, x, w, None, 1, k).slice();
        // The result has room for only half of the rows, and the parts of a row change places here too.
        let values = room as *mut Quad;
        let policy = if keep { last } else { first };
        each!(HALF in [0 1] {
            if at.top == HALF * 64 {
                each!(I in [0 1 2 3] {
                    each!(J in [0 1 2 3] {
                        let (line, place) = (I * 16 + at.g, at.left + J * 8 + at.t * 2);
                        let to = unsafe { values.add(line * 32 + (place / 4 ^ line % 8)) as *mut [f32; 2] };
                        let [a, b, c, d] = sums[I][J];
                        unsafe {
                            *to.add(at.t % 2) = [a, b];
                            *to.add(at.t % 2 + 8 * 64) = [c, d];
                        }
                    });
                });
            }
            thread::sync_threads();
            let mut nth = at.thread;
            while nth < 64 * 32 {
                let (line, part) = (nth / 32, nth % 32);
                let (row, column) = (row + HALF * 64 + line, column + part * 4);
                let value = unsafe { *values.add(line * 32 + (part ^ line % 8)) };
                if row < m && column < n {
                    unsafe { store4_cg(place!(y, (row * y_stride as usize + column) / 4, 1), value, policy) };
                }
                nth += 256;
            }
            if HALF == 0 {
                thread::sync_threads();
            }
        });
    }
}

/// `rt_tma_256t_wq_a_wkv_kernel` (:1769) with its tiles of `$wide` columns: the first half of the queries and the
/// compressor of the keys, two layers that take the same `x`. Each has a multiple of `$wide` columns, and the tiles of
/// the second one come after those of the first. The results are bf16.
macro_rules! two {
    (
        $name:ident, $wide:literal, $quads:literal, $stages:literal, $lines:literal, $scale:ty, $bytes:literal,
        $least:literal
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, $least)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = $bytes, requires = (
                n_a + n_kv <= $wide * grid.x, m <= 128 * grid.y,
            ))]
            pub fn $name(
                #[grid_constant] x: &TmaDescriptor, #[grid_constant] w_a: &TmaDescriptor,
                #[grid_constant] w_kv: &TmaDescriptor, x_scales: &[u16], a_scales: &[u16], kv_scales: &[u16],
                mut a: DisjointSlice<Quad, Grid>, mut kv: DisjointSlice<Quad, Grid>, m: u32, n_a: u32, n_kv: u32,
                k: u32,
            ) {
                let _ = launch;
                let (m, n_a, n_kv, k) = (m as usize, n_a as usize, n_kv as usize, k as usize);
                let (row, mut column) = corner($wide);
                let is_kv = column >= n_a;
                let (mut w, mut n, mut scales) = (w_a, n_a, a_scales);
                if is_kv {
                    (w, n, scales) = (w_kv, n_kv, kv_scales);
                    column -= n_a;
                }
                let (first, last) = (evict_first(), evict_last());
                let at = Place::new($wide / 4, 32);
                let room = DynamicSharedArray::<Room<$wide, $quads, $stages, $lines, $stages, $scale>, 128>::get();
                let stride = k / 32;
                let x = Side {
                    map: x, column: 0, row, policy: last, scales: x_scales, first: row * stride, stride, slice: 0,
                    some: m.saturating_sub(row),
                };
                let w = Side {
                    map: w, column: 0, row: column, policy: last, scales, first: column / 32 * stride, stride, slice: 0,
                    some: n.saturating_sub(column).div_ceil(32),
                };
                let sums = Product::new(room, at, x, w, None, 1, k).slice();
                unsafe { gather::<$wide, $lines>(room as *mut u32, &sums, at) };
                thread::sync_threads();
                let values = room as *const Quad;
                if is_kv {
                    store::<$wide, _>(values, &mut kv, at.thread, (row, column), m, n, n, first);
                } else {
                    store::<$wide, _>(values, &mut a, at.thread, (row, column), m, n, n, first);
                }
            }
        }
    };
}
two!(mapped_two, 128, 4, 3, 4, u16, 50048, 2);
two!(mapped_two_wide, 256, 8, 2, 8, u32, 99456, 1);

const _: () = assert!(size_of::<Room<128, 8, 2, 4, 2, u32>>() == 66688);
const _: () = assert!(size_of::<Room<128, 4, 2, 4, 2, u16>>() == 33408);

/// Adds the sums of a slice to others.
#[inline(always)]
fn sum(a: &[[[f32; 4]; 4]; 4], b: &[[[f32; 4]; 4]; 4]) -> [[[f32; 4]; 4]; 4] {
    let mut its = [[[0.0f32; 4]; 4]; 4];
    each!(I in [0 1 2 3] {
        each!(J in [0 1 2 3] {
            each!(K in [0 1 2 3] {
                its[I][J][K] = a[I][J][K] + b[I][J][K];
            });
        });
    });
    its
}

/// The second half of the output layer. Its inner elements are four slices, one from each rank, whose sums are added as
/// ranks do it that have a slice each: (0 + 1) + (2 + 3). The scales of the slices of `x` lie `x_slice` apart, and
/// those of its rows `x_stride`. The strides of `w` and `y` count elements. The result is bf16.
#[cuda_module]
pub mod mapped_output {
    use super::*;

    /// `rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel` (:1442). The sums of the slices stay in registers. As many
    /// tiles one below the other are done together as make groups of the same size, at most ten. A slice has a multiple
    /// of 128 elements.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 66688, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn mapped_sum(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, x_stride: u32, x_slice: u64, w_stride: u32,
        y_stride: u32,
    ) {
        let _ = launch;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (across, down) = (thread::gridDim_x() as usize, thread::gridDim_y() as usize);
        let block = thread::blockIdx_y() as usize * across + thread::blockIdx_x() as usize;
        let group = down.div_ceil(down.div_ceil(10));
        let (row, column) = tile_of(block, down, across, group);
        let (row, column) = (row * ROWS, column * 128);
        let (first, last) = (evict_first(), evict_last());
        let at = Place::new(32, 0);
        let room = DynamicSharedArray::<Room<128, 8, 2, 4, 2, u32>, 128>::get();
        let (x, w) = sides(x, w, x_scales, w_scales, row, column, m, n, k, x_stride, x_slice, w_stride, first);
        let mut product = Product::new(room, at, Side { policy: last, ..x }, w, None, 4, k);
        let first_two = product.slice();
        let first_two = sum(&first_two, &product.slice());
        let third = product.slice();
        let sums = sum(&first_two, &sum(&third, &product.slice()));
        unsafe { gather::<128, 4>(room as *mut u32, &sums, at) };
        thread::sync_threads();
        store::<128, _>(room as *const Quad, &mut y, at.thread, (row, column), m, n, y_stride as usize, first);
    }

    /// `rt_tma_256t_wob_128x128_k64_s2_zerows_kernel` (:1196): the same for a slice of a multiple of 64 elements. The
    /// sum of the first two slices stays in shared memory, where the result goes too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 98944, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn mapped_sum_64(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut y: DisjointSlice<Quad, Grid>, m: u32, n: u32, k: u32, x_stride: u32, x_slice: u64, w_stride: u32,
        y_stride: u32,
    ) {
        let _ = launch;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let (row, column) = corner(128);
        let (first, last) = (evict_first(), evict_last());
        let at = Place::new(32, 0);
        let room = DynamicSharedArray::<[Quad; 98944 / 16], 128>::get() as *mut Room<128, 4, 2, 4, 2, u16>;
        let kept = unsafe { room.add(1) } as *mut [f32; 2];
        let (x, w) = sides(x, w, x_scales, w_scales, row, column, m, n, k, x_stride, x_slice, w_stride, last);
        let mut product = Product::new(room, at, x, w, None, 4, k);
        // Goes through the warp's pairs: two of its sums, and their place in rows of 128.
        macro_rules! pairs {
            (|$sum:ident, $to:ident| $do:expr, $sums:expr) => {
                each!(I in [0 1 2 3] {
                    each!(J in [0 1 2 3] {
                        each!(H in [0 1] {
                            let $sum = [$sums[I][J][H * 2], $sums[I][J][H * 2 + 1]];
                            let $to = unsafe {
                                kept.add((at.top + I * 16 + H * 8 + at.g) * 64 + at.left / 2 + J * 4 + at.t)
                            };
                            $do
                        });
                    });
                });
            };
        }
        let its = product.slice();
        pairs!(|two, to| unsafe { *to = two }, its);
        let its = product.slice();
        pairs!(|two, to| {
            let before = unsafe { *to };
            unsafe { *to = [before[0] + two[0], before[1] + two[1]] };
        }, its);
        let third = product.slice();
        let mut sums = sum(&third, &product.slice());
        each!(I in [0 1 2 3] {
            each!(J in [0 1 2 3] {
                each!(H in [0 1] {
                    let from = (at.top + I * 16 + H * 8 + at.g) * 64 + at.left / 2 + J * 4 + at.t;
                    let before = unsafe { *kept.add(from) };
                    sums[I][J][H * 2] = before[0] + sums[I][J][H * 2];
                    sums[I][J][H * 2 + 1] = before[1] + sums[I][J][H * 2 + 1];
                });
            });
        });
        thread::sync_threads();
        unsafe { gather::<128, 4>(kept as *mut u32, &sums, at) };
        thread::sync_threads();
        store::<128, _>(kept as *const Quad, &mut y, at.thread, (row, column), m, n, y_stride as usize, first);
    }

    /// The two sides of these products.
    #[inline(always)]
    fn sides<'a>(
        x: &'a TmaDescriptor, w: &'a TmaDescriptor, x_scales: &'a [u16], w_scales: &'a [u16], row: usize, column: usize,
        m: usize, n: usize, k: usize, x_stride: u32, x_slice: u64, w_stride: u32, policy: u64,
    ) -> (Side<'a>, Side<'a>) {
        let (stride, w_stride) = (x_stride as usize, w_stride as usize / 32);
        (
            Side {
                map: x, column: 0, row, policy, scales: x_scales, first: row * stride, stride, slice: x_slice as usize,
                some: m.saturating_sub(row),
            },
            Side {
                map: w, column: 0, row: column, policy, scales: w_scales, first: column / 32 * w_stride,
                stride: w_stride, slice: k / 32, some: n.saturating_sub(column).div_ceil(32),
            },
        )
    }

    const _: () = assert!(size_of::<Room<128, 8, 3, 4, 7, u32>>() == 99968);

    /// `rt_tma_ws_wob_128x128_k128_s3_6mb_kernel` (:937): the same as `mapped_sum`, with a warp more, which does
    /// nothing but ask for the steps, so that the other eight never wait for one another. A block does one tile after
    /// another. The sums of the first slices go to `kept`, in which each block has two times 128 x 128.
    #[kernel(launch_context = launch)]
    #[launch_bounds(288, 1)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (288, 1, 1), dynamic_shared = 99968)]
    pub fn mapped_sum_kept(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w: &TmaDescriptor, x_scales: &[u16], w_scales: &[u16],
        mut y: DisjointSlice<Quad>, mut kept: DisjointSlice<[f32; 2]>, m: u32, n: u32, k: u32, x_stride: u32,
        x_slice: u64, w_stride: u32, y_stride: u32,
    ) {
        let _ = launch;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let at = Place::new(32, 0);
        let room = DynamicSharedArray::<Room<128, 8, 3, 4, 7, u32>, 128>::get();
        // A stage has a barrier for when it is full and one for when it is empty. The last barrier says that a tile is
        // done.
        let bars = unsafe { &raw mut (*room).bars as *mut Barrier };
        let done = unsafe { bars.add(6) };
        if at.thread == 0 {
            unsafe {
                each!(I in [0 1 2] {
                    mbarrier_init(bars.add(I), 32);
                    mbarrier_init(bars.add(3 + I), 8);
                });
                mbarrier_init(done, 8);
            }
        }
        thread::sync_threads();
        let (across, down) = (n.div_ceil(128), m.div_ceil(ROWS));
        let (block, blocks) = (thread::blockIdx_x() as usize, thread::gridDim_x() as usize);
        let steps = k / 128;
        let (first, last) = (evict_first(), evict_last());
        let (mut stage, mut phase, mut done_phase) = (0usize, 0u32, 0u32);
        macro_rules! next_stage {
            () => {
                stage += 1;
                if stage == 3 {
                    stage = 0;
                    phase ^= 1;
                }
            };
        }
        let mut tile = block;
        if at.warp == 8 {
            while tile < across * down {
                if tile != block {
                    unsafe { wait_for(done, done_phase) };
                    done_phase ^= 1;
                }
                let (row, column) = tile_of(tile, down, across, 8);
                let (row, column) = (row * ROWS, column * 128);
                let (x, w) = sides(x, w, x_scales, w_scales, row, column, m, n, k, x_stride, x_slice, w_stride, last);
                let mut slice = 0usize;
                while slice < 4 {
                    let mut step = 0usize;
                    while step < steps {
                        let full = unsafe { bars.add(stage) };
                        unsafe { wait_for(bars.add(3 + stage), phase ^ 1) };
                        if at.lane == 0 {
                            let from = (slice * k + step * 128) as u32;
                            unsafe {
                                expect(full, 32768);
                                ask_box(&raw mut (*room).x[stage][0][0], x.map, from, row as u32, full, last);
                                ask_box(&raw mut (*room).w[stage][0][0], w.map, from, column as u32, full, last);
                            }
                        }
                        each!(I in [0 1 2 3] {
                            let line = I * 32 + at.lane;
                            unsafe { (*room).of_x[stage][line] = x.scale::<8>(line, slice, step, true) };
                        });
                        if at.lane < 4 {
                            unsafe { (*room).of_w[stage][at.lane] = w.scale::<8>(at.lane, slice, step, true) };
                        }
                        unsafe { mbarrier_arrive(full) };
                        next_stage!();
                        step += 1;
                    }
                    slice += 1;
                }
                tile += blocks;
            }
            return;
        }
        // The warp's pairs of sums, 32 lanes of each after one another.
        let mine = place!(kept, block * 16384 + at.warp * 1024, 1024) as *mut [f32; 2];
        let mine_later = place!(kept, block * 16384 + 8192 + at.warp * 1024, 1024) as *mut [f32; 2];
        while tile < across * down {
            let (row, column) = tile_of(tile, down, across, 8);
            let (row, column) = (row * ROWS, column * 128);
            let mut slice = 0usize;
            while slice < 4 {
                let mut sums = [[[0.0f32; 4]; 4]; 4];
                let mut step = 0usize;
                while step < steps {
                    unsafe {
                        wait_for(bars.add(stage), phase);
                        add(room, stage, at, true, &mut sums);
                        fence_proxy_async_shared_cta();
                        warp::sync_mask(u32::MAX);
                        if at.lane == 0 {
                            mbarrier_arrive(bars.add(3 + stage));
                        }
                    }
                    next_stage!();
                    step += 1;
                }
                if slice == 3 {
                    unsafe { barrier_cta_sync_aligned(1, 256) };
                }
                each!(I in [0 1 2 3] {
                    each!(J in [0 1 2 3] {
                        each!(H in [0 1] {
                            let its = [sums[I][J][H * 2], sums[I][J][H * 2 + 1]];
                            let nth = ((I * 4 + J) * 2 + H) * 32 + at.lane;
                            // SAFETY: a warp has 32 pairs for each lane, which are checked above.
                            unsafe {
                                let (to, later) = (mine.add(nth), mine_later.add(nth));
                                if slice == 0 {
                                    store2(to, its, last);
                                } else if slice == 1 {
                                    let before = load2(to, last);
                                    store2(to, [before[0] + its[0], before[1] + its[1]], last);
                                } else if slice == 2 {
                                    store2(later, its, last);
                                } else {
                                    let (a, b) = (load2(to, first), load2(later, first));
                                    let pair = convert::cvt_bf16x2_f32(a[0] + (b[0] + its[0]), a[1] + (b[1] + its[1]));
                                    let place = (at.top + I * 16 + H * 8 + at.g) * 64 + at.left / 2 + J * 4 + at.t;
                                    *(room as *mut u32).add(place) = pair;
                                }
                            }
                        });
                    });
                });
                slice += 1;
            }
            unsafe { barrier_cta_sync_aligned(1, 256) };
            store::<128, _>(room as *const Quad, &mut y, at.thread, (row, column), m, n, y_stride as usize, first);
            unsafe {
                fence_proxy_async_shared_cta();
                warp::sync_mask(u32::MAX);
                if at.lane == 0 {
                    mbarrier_arrive(done);
                }
            }
            tile += blocks;
        }
    }
}

/// `rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel` (:1604): the first half of the shared expert. `x` times two layers,
/// of which the first gates the second. The result is e4m3 with a scale for each 32 values. `n` and `k` are multiples
/// of 128.
#[cuda_module]
pub mod mapped_gate {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), dynamic_shared = 99456, requires = (
        n <= 128 * grid.x, m <= 128 * grid.y,
    ))]
    pub fn mapped_gate(
        #[grid_constant] x: &TmaDescriptor, #[grid_constant] w1: &TmaDescriptor, #[grid_constant] w3: &TmaDescriptor,
        x_scales: &[u16], w1_scales: &[u16], w3_scales: &[u16], mut codes: DisjointSlice<Quad, Grid>,
        mut scales: DisjointSlice<u8, Grid>, m: u32, n: u32, k: u32, x_stride: u32,
    ) {
        let _ = launch;
        let (m, n, k, x_stride) = (m as usize, n as usize, k as usize, x_stride as usize);
        let (row, column) = corner(128);
        let (first, last) = (evict_first(), evict_last());
        let at = Place::new(32, 128);
        let room = DynamicSharedArray::<Room<256, 8, 2, 8, 2, u32>, 128>::get();
        let x = Side {
            map: x, column: 0, row, policy: last, scales: x_scales, first: row * x_stride, stride: x_stride, slice: 0,
            some: m.saturating_sub(row),
        };
        let w1 = Side {
            map: w1, column: 0, row: column, policy: last, scales: w1_scales, first: column / 32 * (k / 32),
            stride: k / 32, slice: 0, some: n.saturating_sub(column) / 32,
        };
        let w3 = Side { map: w3, scales: w3_scales, ..w1 };
        let sums = Product::new(room, at, x, w1, Some(w3), 1, k).slice();
        let to = room as *mut u16;
        each!(I in [0 1 2 3] {
            each!(HALF in [0 1] {
                let line = at.top + I * 16 + HALF * 8 + at.g;
                let mut h = [0.0f32; 8];
                let mut most = 0.0f32;
                each!(J in [0 1 2 3] {
                    h[J * 2] = gated(sums[I][J][HALF * 2], sums[I][4 + J][HALF * 2]);
                    h[J * 2 + 1] = gated(sums[I][J][HALF * 2 + 1], sums[I][4 + J][HALF * 2 + 1]);
                    most = most.max(h[J * 2].abs().max(h[J * 2 + 1].abs()));
                });
                most = most.max(warp::shuffle_xor_f32(most, 1));
                most = most.max(warp::shuffle_xor_f32(most, 2));
                let scale = scale_for_fp8(most);
                let by = inverse(scale);
                each!(J in [0 1 2 3] {
                    unsafe {
                        *to.add(line * 64 + at.left / 2 + J * 4 + at.t) = fp8_pair(h[J * 2] * by, h[J * 2 + 1] * by);
                    };
                });
                if at.t == 0 && row + line < m && column + at.left < n {
                    put!(scales, (row + line) * (n / 32) + (column + at.left) / 32, scale as u8);
                }
            });
        });
        thread::sync_threads();
        each!(I in [0 1 2 3] {
            let nth = I * 256 + at.thread;
            let (row, column) = (row + nth / 8, column + nth % 8 * 16);
            if row < m && column < n {
                let to = place!(codes, (row * n + column) / 16, 1);
                unsafe { store4(to, *(room as *const Quad).add(nth), first) };
            }
        });
    }
}
