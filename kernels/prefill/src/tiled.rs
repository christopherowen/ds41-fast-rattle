//! The first half of the experts for the prompts of many tokens: 96 rows of an expert times 192 of its columns, with
//! the weights copied by the tensor-memory unit.
//!
//! The lines are those of ds41-fast's include/ds41_prefill_w1w3_tiled.cuh.

use crate::experts::*;
use crate::prim::{copy4, evict_first, evict_last, mma_mixed, store4};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::barrier::{
    Barrier, barrier_cta_sync_aligned, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
    mbarrier_init,
};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
    wmma,
};
use ds41_common::{BOXES, HIDDEN, Quad};

/// Rows that a task counts by, and columns of a block.
const TILE: i32 = 96;
const WIDE: usize = 192;
/// 128 of the inner elements make a step.
const STEPS: usize = HIDDEN / 128;
/// The bytes of a step's weights: 192 columns of `w1` and of `w3`, 64 bytes each.
const ASKED: u32 = 2 * 64 * WIDE as u32;

/// The tiles of rows that a block does, one after another. A task has where the first one starts, a multiple of 96, and
/// in its lowest two bits how many come after it, or -1 for all of the expert's. `P24dMTiles` (:117).
#[derive(Clone, Copy)]
struct Tiles {
    at: i32,
    rows: i32,
    first: i32,
    last: i32,
}

impl Tiles {
    #[inline(always)]
    fn of(task: i32, rows: i32) -> Self {
        let first = if task < 0 { 0 } else { task & !3 };
        Self { at: first, rows, first, last: if task < 0 { rows - 1 } else { first + (task & 3) * TILE } }
    }
    #[inline(always)]
    fn more(self) -> bool {
        self.at < self.last && self.rows - self.at > TILE
    }
    /// Whether the weights will be read again.
    #[inline(always)]
    fn keep(self) -> bool {
        if self.first == self.last { self.rows > TILE } else { self.more() }
    }
    #[inline(always)]
    fn advance(&mut self) {
        self.at = if self.more() { self.at + TILE } else { self.rows };
    }
}

/// A warp's sums for the gate and for the value: three fragments of 16 rows, by four of 8 columns.
type Sums = [[[[f32; 4]; 4]; 3]; 2];

/// A warp's place in its tile, whose warps have half of the rows and 32 columns each.
#[derive(Clone, Copy)]
struct Place {
    lane: usize,
    g: usize,
    t: usize,
    top: usize,
    left: usize,
    /// How many of the warp's fragments have any rows.
    live: usize,
}

impl Place {
    #[inline(always)]
    fn of(thread: usize, rows: usize, here: usize) -> Self {
        let (warp, lane) = (thread / 32, thread % 32);
        let top = warp / 6 * (rows / 2);
        let live = ((here + 15).saturating_sub(top) / 16).min(rows / 32);
        Self { lane, g: lane / 4, t: lane % 4, top, left: warp % 6 * 32, live }
    }
}

/// Adds the products of a step to a warp's sums. `ALL` says that all three fragments have rows.
///
/// # Safety
/// `x` and `w` have to be the step's parts of the shared memory, and nothing may write them meanwhile.
#[inline(always)]
unsafe fn add<const ALL: bool>(
    x: *const [Quad; 8], w: *const [[[Quad; 4]; WIDE]; 2], at: Place, of_x: [u32; 3], of_w: [[u32; 4]; 2],
    sums: &mut Sums,
) {
    let Place { lane, g, t, top, left, live } = at;
    each!(BLOCK in [0 1 2 3] {
        let mut a = [[0u32; 4]; 3];
        each!(I in [0 1 2] {
            if ALL || I == 0 || I == 1 && live >= 2 {
                let row = top + I * 16 + lane % 16;
                let from = unsafe { &raw const (*x.add(row))[(BLOCK * 2 + lane / 16) ^ row % 8] };
                a[I] = unsafe { wmma::ldmatrix_x4(from as *const u32) };
            }
        });
        each!(J in [0 1 2 3] {
            let column = left + J * 8 + g;
            each!(L in [0 1] {
                let b = unsafe { eight(&raw const (*w)[L][column][BLOCK ^ column / 2 % 4], t) };
                each!(I in [0 1 2] {
                    if ALL || I == 0 || I == 1 && live >= 2 {
                        let sum = &mut sums[L][I][J];
                        *sum = unsafe { mma_mixed(*sum, a[I], b, [of_x[I], of_w[L][J]], BLOCK as u16) };
                    }
                });
            });
        });
    });
}

/// Gates a warp's sums, rounds them to e4m3, and puts the codes in shared memory. Stores the scales, of which row 0 of
/// the tile has the warp's at `first`. The other `here` rows follow every `stride`.
///
/// # Safety
/// Nothing may use the shared memory at `out` meanwhile.
#[inline(always)]
unsafe fn finish(
    out: *mut [u8; WIDE], sums: &Sums, shares: *const f32, at: Place, here: usize, scales: &mut DisjointSlice<u8>,
    first: usize, stride: usize, policy: u64,
) {
    each!(I in [0 1 2] {
        if I < at.live {
            each!(HALF in [0 1] {
                let row = at.top + I * 16 + at.g + HALF * 8;
                let share = if row < here { unsafe { *shares.add(row) } } else { 0.0 };
                let mut values = [0.0f32; 8];
                let mut most = 0.0f32;
                each!(J in [0 1 2 3] {
                    each!(K in [0 1] {
                        let i = HALF * 2 + K;
                        values[J * 2 + K] = gated_share(sums[0][I][J][i], sums[1][I][J][i], share);
                    });
                    most = most.max(values[J * 2].abs().max(values[J * 2 + 1].abs()));
                });
                let to = if row < here { place!(scales, first + row * stride, 1) } else { core::ptr::null_mut() };
                let its = unsafe { (out.add(row) as *mut u8).add(at.left) };
                unsafe { write_row(values, most, row < here, its, to, at.t, policy) };
            });
        }
    });
}

/// Stores the codes of a tile, `columns` of each row, one of `threads` threads.
///
/// # Safety
/// `out` has to be the shared memory where `finish` put them.
#[inline(always)]
unsafe fn store(
    out: *const [u8; WIDE], codes: &mut DisjointSlice<Quad>, thread: usize, threads: usize, here: usize, columns: usize,
    first: usize, stride: usize, policy: u64,
) {
    let parts = columns / 16;
    let mut at = thread;
    while at < here * parts {
        let (row, part) = (at / parts, at % parts);
        let to = place!(codes, (first + row * stride) / 16 + part, 1);
        unsafe { store4(to, *(out.add(row) as *const Quad).add(part), policy) };
        at += threads;
    }
}

/// Shared memory of `up_*`: `Smem384` (:674). The outputs take the place of `x` once the products are done.
#[repr(C, align(128))]
struct Room<const ROWS: usize> {
    x: [[[Quad; 8]; ROWS]; 2],
    w: [[[[Quad; 4]; WIDE]; 2]; 2],
    bars: [Barrier; 2],
    of_x: [[u32; ROWS]; 2],
    of_w: [[[u32; WIDE]; 2]; 2],
    codes: [u64; ROWS],
    scales: [u64; ROWS],
    shares: [f32; ROWS],
}

/// `rt_prefill_moe_w1w3_p24d_384t_kernel` (:1083) with its `M_TILE` rows. An expert multiplies the rows that picked it,
/// e4m3 codes, by two layers of e2m1 weights, and writes the gated product in e4m3 with a scale for each 32 columns. A
/// block does one tile of rows, or several one after another, times 192 columns. A warp has half of the rows and 32
/// columns.
///
/// Of the weights either each expert has a tensor map, or with `stacked` there is one for all, in which the expert's
/// columns begin at its number times `width`. That and where the rows of `x` lie are template arguments of the
/// original.
macro_rules! up {
    ($name:ident, $rows:tt, $bytes:literal, $asks:tt, $subs:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            const _: () = assert!(size_of::<Room<$rows>>() == $bytes);

            #[kernel(launch_context = launch)]
            #[launch_bounds(384, 1)]
            // No grid in the contract: the number of tasks is on the GPU, in the only element of `count`.
            #[launch_contract(domain = 1, coordinates = u32, block = (384, 1, 1), dynamic_shared = $bytes, requires = (
                x_stride > 0, count.len() == 1, shares.len() == rows.len(), w1.len() == w3.len(),
            ))]
            pub fn $name(
                x: &[Quad], x_second: &[Quad], x_third: &[Quad], x_fourth: &[Quad], x_scales: &[Quad], x_ends: [u32; 3],
                x_stride: u32, rows: &[u32], shares: &[f32], starts: &[i32], active: &[u32], w1: &[TmaDescriptor],
                w1_scales: &[&[u8]], w1_offsets: &[&[u32]], w3: &[TmaDescriptor], w3_scales: &[&[u8]],
                w3_offsets: &[&[u32]], stacked: bool, mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<u8>,
                width: u32, tasks: &[[u32; 2]], count: &[u32],
            ) {
                let _ = launch;
                let block = thread::blockIdx_x() as usize;
                if block >= count[0] as usize {
                    return;
                }
                let [task, what] = tasks[block];
                let (nth, part, width) = ((what & 0xFFFF) as usize, (what >> 16) as usize, width as usize);
                let first_column = part * WIDE;
                if first_column >= width {
                    return;
                }
                let columns = (width - first_column).min(WIDE);
                let start = starts[nth];
                let its = starts[nth + 1] - start;
                let mut tiles = Tiles::of(task as i32, its);
                if tiles.first >= its {
                    return;
                }
                let expert = active[nth] as usize;
                let map = if stacked { 0 } else { expert };
                let (w1, w3) = (&w1[map], &w3[map]);
                let first_line = if stacked { expert * width + first_column } else { first_column } as u32;
                let thread = thread::threadIdx_x() as usize;
                if thread == 0 {
                    if !stacked {
                        acquire_map(w1);
                        acquire_map(w3);
                    }
                    hint_map(w1);
                    hint_map(w3);
                }
                let room = DynamicSharedArray::<Room<$rows>, BOXES>::get();
                let bars = unsafe { &raw mut (*room).bars as *mut Barrier };
                if thread == 0 {
                    unsafe {
                        mbarrier_init(bars, 1);
                        mbarrier_init(bars.add(1), 1);
                        fence_proxy_async_shared_cta();
                    }
                }
                let parts = [x, x_second, x_third, x_fourth];
                let input = Rows { parts, scales: x_scales, ends: x_ends, stride: x_stride };
                let (layer, column) = (thread / WIDE, thread % WIDE);
                let (first, last) = (evict_first(), evict_last());
                let x_policy = if first_column + WIDE < width { last } else { first };
                let mut phases = 0u32;
                while tiles.at < its {
                    let from = (start + tiles.at) as usize;
                    let here = (its - tiles.at).min($rows) as usize;
                    if thread < $rows {
                        let ((of_codes, of_scales), share) = if thread < here {
                            (input.of(rows[from + thread]), shares[from + thread])
                        } else {
                            ((0, 0), 0.0)
                        };
                        unsafe {
                            (*room).codes[thread] = of_codes;
                            (*room).scales[thread] = of_scales;
                            (*room).shares[thread] = share;
                        }
                    }
                    let mut its_scales = RowScales::none();
                    if first_column + column < width {
                        let row = first_column + column;
                        its_scales = if layer == 0 {
                            RowScales::row(w1_scales[expert], array_of(w1_offsets, expert), row)
                        } else {
                            RowScales::row(w3_scales[expert], array_of(w3_offsets, expert), row)
                        };
                    }
                    thread::sync_threads();

                    let mut of_codes = [0u64; 2];
                    each!(I in $asks {
                        if thread + I * 384 < here * 8 {
                            of_codes[I] = unsafe { (*room).codes[thread / 8 + I * 48] };
                        }
                    });
                    let of_scales = if thread < $rows { unsafe { (*room).scales[thread] } } else { 0 };
                    let mut four = [ONES; 4];
                    let w_policy = if tiles.keep() { last } else { first };

                    // Asks for the step's elements.
                    macro_rules! ask {
                        ($step:expr) => {
                            let step: usize = $step;
                            let stage = step % 2;
                            if thread == 0 {
                                unsafe {
                                    let bar = bars.add(stage);
                                    mbarrier_arrive_expect_tx(bar, 1, ASKED);
                                    let at = step as u32 * 64;
                                    let to = &raw mut (*room).w[stage];
                                    ask_box(&raw mut (*to)[0][0][0], w1, at, first_line, bar, w_policy);
                                    ask_box(&raw mut (*to)[0][96][0], w1, at, first_line + 96, bar, w_policy);
                                    ask_box(&raw mut (*to)[1][0][0], w3, at, first_line, bar, w_policy);
                                    ask_box(&raw mut (*to)[1][96][0], w3, at, first_line + 96, bar, w_policy);
                                }
                            }
                            each!(I in $asks {
                                if of_codes[I] != 0 {
                                    let (row, part) = (thread / 8 + I * 48, thread % 8);
                                    // SAFETY: `input` has checked the 320 parts of the row.
                                    unsafe {
                                        let from = &*(of_codes[I] as *const Quad).add(step * 8 + part);
                                        copy4(&raw mut (*room).x[stage][row][part ^ row % 8], from, x_policy);
                                    }
                                }
                            });
                            unsafe { cp_async_commit_group() };
                            if thread < $rows {
                                if of_scales != 0 && step % 4 == 0 {
                                    // SAFETY: `input` has checked the 10 parts of the row.
                                    let Quad(a, b, c, d) = unsafe { *(of_scales as *const Quad).add(step / 4) };
                                    four = [a, b, c, d];
                                }
                                unsafe { (*room).of_x[stage][thread] = pick4(four, step % 4) };
                            }
                            unsafe { (*room).of_w[stage][layer][column] = its_scales.of_step(step) };
                        };
                    }
                    macro_rules! wait {
                        ($step:expr) => {
                            let stage: usize = $step % 2;
                            unsafe {
                                cp_async_wait_group(0);
                                wait_for(bars.add(stage), phases >> stage & 1);
                            }
                            phases ^= 1 << stage;
                        };
                    }

                    let at = Place::of(thread, $rows, here);
                    let active = at.live > 0 && first_column + at.left < width;
                    let mut sums: Sums = [[[[0.0; 4]; 4]; 3]; 2];
                    let mut of_x = [0u32; 3];
                    let mut of_w = [[0u32; 4]; 2];

                    ask!(0);
                    wait!(0);
                    thread::sync_threads();
                    let mut step = 0usize;
                    while step < STEPS {
                        let (stage, more) = (step % 2, step + 1 < STEPS);
                        if more {
                            ask!(step + 1);
                        }
                        if active {
                            let Place { g, t, top, left, .. } = at;
                            each!(I in $subs {
                                of_x[I] = unsafe { (*room).of_x[stage][top + I * 16 + g + t % 2 * 8] };
                            });
                            each!(J in [0 1 2 3] {
                                each!(L in [0 1] {
                                    of_w[L][J] = unsafe { (*room).of_w[stage][L][left + J * 8 + g] };
                                });
                            });
                            let x = unsafe { &raw const (*room).x[stage] as *const [Quad; 8] };
                            let w = unsafe { &raw const (*room).w[stage] };
                            if $rows == 96 && at.live == 3 {
                                unsafe { add::<true>(x, w, at, of_x, of_w, &mut sums) };
                            } else {
                                unsafe { add::<false>(x, w, at, of_x, of_w, &mut sums) };
                            }
                        }
                        if more {
                            wait!(step + 1);
                            unsafe { fence_proxy_async_shared_cta() };
                            thread::sync_threads();
                        }
                        step += 1;
                    }

                    thread::sync_threads();
                    let out = room as *mut [u8; WIDE];
                    if active {
                        let line = width / 32;
                        let to = from * line + (first_column + at.left) / 32;
                        let shares = unsafe { &raw const (*room).shares as *const f32 };
                        unsafe { finish(out, &sums, shares, at, here, &mut scales, to, line, first) };
                    }
                    thread::sync_threads();
                    let to = from * width + first_column;
                    unsafe { store(out, &mut codes, thread, 384, here, columns, to, width, first) };
                    if tiles.more() {
                        unsafe { fence_proxy_async_shared_cta() };
                        thread::sync_threads();
                    }
                    tiles.advance();
                }
            }
        }
    };
}
up!(up_96, 96, 79616, [0 1], [0 1 2]);
up!(up_64, 64, 70528, [0 1], [0 1]);
up!(up_32, 32, 61440, [0], [0]);

/// Shared memory of `up_team`: `SmemW1W3P24dWs` (:636). The outputs take the place of `x` once the products are done.
#[repr(C, align(128))]
struct TeamRoom {
    x: [[[Quad; 8]; 96]; 2],
    w: [[[[Quad; 4]; WIDE]; 2]; 2],
    /// For each stage: whether its weights are there, whether its `x` is, and whether everyone is done with it.
    weights_full: [Barrier; 2],
    x_full: [Barrier; 2],
    empty: [Barrier; 2],
    of_x: [[u32; 96]; 2],
    codes: [u64; 96],
    scales: [u64; 96],
    shares: [f32; 96],
    /// The scales of every column of the weights, as `RowScales` finds them: the bits if there is one a scale, the
    /// address if not, and the kind and base.
    words: [[[u32; 5]; WIDE]; 2],
    lines: [[u64; WIDE]; 2],
    kinds: [[u32; WIDE]; 2],
    bases: [[u32; WIDE]; 2],
    /// The task, the expert's first row and how many it has, the first column and how many there are, and the expert.
    what: [u32; 6],
}

const _: () = assert!(size_of::<TeamRoom>() == 90368);

/// `rt_prefill_moe_w1w3_p24d_ws_kernel` (:700): the same as `up_96` with four warps more, which do nothing but ask for
/// the steps, so that the other twelve never wait for one another. With `prime` they ask for the first weights before
/// they look for the rows. That is a template argument of the original too.
#[cuda_module]
pub mod up_team {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    // No grid in the contract: the number of tasks is on the GPU, in the only element of `count`.
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 90368, requires = (
        x_stride > 0, count.len() == 1, shares.len() == rows.len(), w1.len() == w3.len(),
    ))]
    pub fn up_team(
        x: &[Quad], x_second: &[Quad], x_third: &[Quad], x_fourth: &[Quad], x_scales: &[Quad], x_ends: [u32; 3],
        x_stride: u32, rows: &[u32], shares: &[f32], starts: &[i32], active: &[u32], w1: &[TmaDescriptor],
        w1_scales: &[&[u8]], w1_offsets: &[&[u32]], w3: &[TmaDescriptor], w3_scales: &[&[u8]], w3_offsets: &[&[u32]],
        stacked: bool, mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<u8>, width: u32, tasks: &[[u32; 2]],
        count: &[u32], prime: bool,
    ) {
        let _ = launch;
        let block = thread::blockIdx_x() as usize;
        if block >= count[0] as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let width = width as usize;
        let room = DynamicSharedArray::<TeamRoom, BOXES>::get();
        let weights_full = unsafe { &raw mut (*room).weights_full as *mut Barrier };
        let x_full = unsafe { &raw mut (*room).x_full as *mut Barrier };
        let empty = unsafe { &raw mut (*room).empty as *mut Barrier };
        {
            let [task, what] = tasks[block];
            let (nth, first_column) = ((what & 0xFFFF) as usize, (what >> 16) as usize * WIDE);
            if first_column >= width {
                return;
            }
            let start = starts[nth];
            let its = starts[nth + 1] - start;
            if Tiles::of(task as i32, its).first >= its {
                return;
            }
            let expert = active[nth] as usize;
            // In up_team the first loader (thread 384) issues every tensor
            // copy. An acquire on the thread initializing the barriers would
            // leave the loader using the previous wave's map.
            if thread == if stacked { 0 } else { 384 } {
                let map = if stacked { 0 } else { expert };
                if !stacked {
                    acquire_map(&w1[map]);
                    acquire_map(&w3[map]);
                }
                hint_map(&w1[map]);
                hint_map(&w3[map]);
            }
            if thread == 0 {
                let columns = (width - first_column).min(WIDE);
                unsafe {
                    (*room).what = [task, start as u32, its as u32, first_column as u32, columns as u32, expert as u32];
                    each!(I in [0 1] {
                        mbarrier_init(weights_full.add(I), 1);
                        mbarrier_init(x_full.add(I), 128);
                        mbarrier_init(empty.add(I), 384);
                    });
                    fence_proxy_async_shared_cta();
                }
            }
            if thread < 2 * WIDE {
                let (layer, column) = (thread / WIDE, thread % WIDE);
                let row = first_column + column;
                let mut line = RowScales::none();
                if row < width {
                    line = if layer == 0 {
                        RowScales::find::<BLOCKS>(w1_scales[expert], array_of(w1_offsets, expert), row)
                    } else {
                        RowScales::find::<BLOCKS>(w3_scales[expert], array_of(w3_offsets, expert), row)
                    };
                    unsafe { (*room).lines[layer][column] = &raw const line.bytes[line.at] as u64 };
                    if line.kind == BY_ONES {
                        each!(K in [0 1 2 3 4] {
                            unsafe { (*room).words[layer][column][K] = word_at(line.bytes, line.at + K * 4) };
                        });
                    }
                }
                unsafe {
                    (*room).kinds[layer][column] = line.kind;
                    (*room).bases[layer][column] = line.base;
                }
            }
        }
        thread::sync_threads();

        // Once the codes are in shared memory, all sixteen warps store them. Nothing may ask for the next tile before.
        macro_rules! store {
            ($start:ident, $here:ident, $first_column:ident, $tiles:ident) => {
                unsafe { barrier_cta_sync_aligned(0, 512) };
                let columns = unsafe { (*room).what[4] } as usize;
                let to = ($start + $tiles.at as usize) * width + $first_column;
                unsafe { store(room as *const _, &mut codes, thread, 512, $here, columns, to, width, evict_first()) };
                if $tiles.more() {
                    unsafe {
                        fence_proxy_async_shared_cta();
                        barrier_cta_sync_aligned(0, 512);
                    }
                }
            };
        }

        if thread >= 384 {
            // SAFETY: the whole group of warps comes here.
            unsafe { thread::setmaxnreg_dec::<32>() };
            let [task, start, its, first_column, _, expert] = unsafe { (*room).what };
            let (its, start) = (its as i32, start as usize);
            let (first_column, expert) = (first_column as usize, expert as usize);
            let thread = thread - 384;
            let map = if stacked { 0 } else { expert };
            let (w1, w3) = (&w1[map], &w3[map]);
            let first_line = if stacked { expert * width + first_column } else { first_column } as u32;
            let x_policy = if first_column + WIDE < width { evict_last() } else { evict_first() };
            let mut phases = 0u32;
            let mut tiles = Tiles::of(task as i32, its);
            while tiles.at < its {
                let here = (its - tiles.at).min(96) as usize;
                let first_tile = tiles.at == tiles.first;
                let w_policy = if tiles.keep() { evict_last() } else { evict_first() };
                let ask = move |step: usize| {
                    if thread == 0 {
                        unsafe {
                            let bar = weights_full.add(step % 2);
                            mbarrier_arrive_expect_tx(bar, 1, ASKED);
                            let at = step as u32 * 64;
                            let to = &raw mut (*room).w[step % 2];
                            ask_box(&raw mut (*to)[0][0][0], w1, at, first_line, bar, w_policy);
                            ask_box(&raw mut (*to)[0][96][0], w1, at, first_line + 96, bar, w_policy);
                            ask_box(&raw mut (*to)[1][0][0], w3, at, first_line, bar, w_policy);
                            ask_box(&raw mut (*to)[1][96][0], w3, at, first_line + 96, bar, w_policy);
                        }
                    }
                };
                let prime = prime && first_tile;
                if prime {
                    ask(0);
                    ask(1);
                }
                if thread < 96 {
                    let (mut of_codes, mut of_scales, mut share) = (0, 0, 0.0);
                    if thread < here {
                        let row = start + tiles.at as usize + thread;
                        let parts = [x, x_second, x_third, x_fourth];
                        let input = Rows { parts, scales: x_scales, ends: x_ends, stride: x_stride };
                        (of_codes, of_scales) = input.of(rows[row]);
                        share = shares[row];
                    }
                    unsafe {
                        (*room).codes[thread] = of_codes;
                        (*room).scales[thread] = of_scales;
                        (*room).shares[thread] = share;
                    }
                }
                unsafe { barrier_cta_sync_aligned(1, 128) };
                let mut step = 0usize;
                while step < STEPS {
                    let stage = step % 2;
                    if step >= 2 || !first_tile {
                        unsafe { wait_for(empty.add(stage), phases >> stage & 1) };
                        phases ^= 1 << stage;
                    }
                    if !prime || step >= 2 {
                        ask(step);
                    }
                    each!(I in [0 1 2 3 4 5] {
                        let at = thread + I * 128;
                        if at < here * 8 {
                            let (row, part) = (at / 8, at % 8);
                            // SAFETY: `Rows` has checked the 320 parts of the row.
                            unsafe {
                                let from = &*((*room).codes[row] as *const Quad).add(step * 8 + part);
                                copy4(&raw mut (*room).x[stage][row][part ^ row % 8], from, x_policy);
                            }
                        }
                    });
                    unsafe { cp_async_commit_group() };
                    if thread < 96 {
                        // SAFETY: `Rows` has checked the 40 words of the row.
                        unsafe {
                            let from = (*room).scales[thread] as *const u32;
                            (*room).of_x[stage][thread] = if from.is_null() { ONES } else { *from.add(step) };
                        }
                    }
                    unsafe {
                        cp_async_wait_group(0);
                        mbarrier_arrive(x_full.add(stage));
                    }
                    step += 1;
                }
                unsafe { barrier_cta_sync_aligned(0, 512) };
                store!(start, here, first_column, tiles);
                tiles.advance();
            }
        } else {
            // SAFETY: the whole group of warps comes here.
            unsafe { thread::setmaxnreg_inc::<160>() };
            let [task, start, its, first_column, _, _] = unsafe { (*room).what };
            let (its, start, first_column) = (its as i32, start as usize, first_column as usize);
            let mut phases = 0u32;
            let mut tiles = Tiles::of(task as i32, its);
            while tiles.at < its {
                let here = (its - tiles.at).min(96) as usize;
                let at = Place::of(thread, 96, here);
                let Place { g, t, top, left, .. } = at;
                let active = at.live > 0 && first_column + left < width;
                let mut sums: Sums = [[[[0.0; 4]; 4]; 3]; 2];
                let mut step = 0usize;
                while step < STEPS {
                    let stage = step % 2;
                    unsafe {
                        wait_for(weights_full.add(stage), phases >> stage & 1);
                        wait_for(x_full.add(stage), phases >> stage & 1);
                    }
                    phases ^= 1 << stage;
                    if active {
                        let mut of_x = [0u32; 3];
                        each!(I in [0 1 2] {
                            of_x[I] = unsafe { (*room).of_x[stage][top + I * 16 + g + t % 2 * 8] };
                        });
                        // Each lane finds the scales of one column. The four lanes that need them have them from it.
                        let mut of_w = [[0u32; 4]; 2];
                        each!(L in [0 1] {
                            let its = unsafe { scales_of(room, L, left + t * 8 + g, step) };
                            each!(J in [0 1 2 3] { of_w[L][J] = warp::shuffle(its, (g * 4 + J) as u32); });
                        });
                        let x = unsafe { &raw const (*room).x[stage] as *const [Quad; 8] };
                        let w = unsafe { &raw const (*room).w[stage] };
                        if at.live == 3 {
                            unsafe { add::<true>(x, w, at, of_x, of_w, &mut sums) };
                        } else {
                            unsafe { add::<false>(x, w, at, of_x, of_w, &mut sums) };
                        }
                    }
                    unsafe {
                        fence_proxy_async_shared_cta();
                        mbarrier_arrive(empty.add(stage));
                    }
                    step += 1;
                }
                unsafe { barrier_cta_sync_aligned(0, 512) };
                if active {
                    let line = width / 32;
                    let to = (start + tiles.at as usize) * line + (first_column + left) / 32;
                    let shares = unsafe { &raw const (*room).shares as *const f32 };
                    let drop = evict_first();
                    unsafe { finish(room as *mut _, &sums, shares, at, here, &mut scales, to, line, drop) };
                }
                store!(start, here, first_column, tiles);
                tiles.advance();
            }
        }
    }

    /// The scales of a step for a column of layer `l`.
    #[inline(always)]
    unsafe fn scales_of(room: *const TeamRoom, l: usize, column: usize, step: usize) -> u32 {
        unsafe {
            let (kind, base) = ((*room).kinds[l][column], (*room).bases[l][column]);
            // SAFETY: `RowScales` has checked all bytes of the line.
            let line = (*room).lines[l][column] as *const u8;
            if kind == NONE {
                ONES
            } else if kind == BY_ONES {
                by_ones(base, (*room).words[l][column][step / 8] >> (step % 8 * 4))
            } else if kind == BY_TWOS {
                by_twos(base, *line.add(step) as u32)
            } else {
                let at = line.add(step * 4);
                let [a, b, c, d] = [*at as u32, *at.add(1) as u32, *at.add(2) as u32, *at.add(3) as u32];
                a | b << 8 | c << 16 | d << 24
            }
        }
    }
}
