//! The first half of the experts for the longest prompts. A block for each SM takes tiles of 96 rows times 192 columns
//! until none is left, and its warps never all wait for one another.
//!
//! The lines are those of ds41-fast's include/ds41_prefill_w1w3_pipe.cuh.

use crate::experts::*;
use crate::prim::{copy4, evict_first, evict_last, mma_mixed, store1, store4};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::barrier::{
    Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx, mbarrier_init,
};
use cuda_device::tma::TmaDescriptor;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, shared, thread,
    warp, wmma,
};
use ds41_common::{BOXES, HIDDEN, Quad, inverse};

/// A tile of an expert.
const TILE: usize = 96;
const WIDE: usize = 192;

/// Panels of an M tile divide its 96 row hints among them. A result >= TILE
/// means the lane has no hint (lanes 16..32 at width 1152).
#[inline(always)]
fn hint_row(width: usize, first_column: usize, lane: usize) -> usize {
    lane * (width / WIDE) + first_column / WIDE
}

/// A packet needs at least CODES + SCALES quads. At TP2 the shorter
/// stride CODES denotes one contiguous code plane and one scale plane.
#[inline(always)]
fn separate_scales(width: usize, ends: [u32; 3], stride: u32, lengths: [usize; 4]) -> bool {
    let [a, b, c] = ends;
    let [codes, second, third, scales] = lengths;
    width == 1152 && stride as usize == CODES && a == u32::MAX && b == u32::MAX && c == u32::MAX
        && second == 0 && third == 0 && codes > 0 && codes % CODES == 0 && scales == codes / 32
}

const _: () = assert!(CODES == 32 * SCALES && size_of::<Quad>() == 16);

/// `row` was checked by `Rows::of`. For separate planes each 32 bytes of
/// codes have one scale byte. No extra pointers need to live in shared memory.
#[inline(always)]
fn scale_address(separate: bool, row: u64, codes: u64, scales: u64) -> u64 {
    if separate { scales + ((row - codes) >> 5) } else { row + CODES as u64 * 16 }
}

/// 64 of the inner elements make a step, and eight steps a run, whose scales come together.
const STEPS: usize = HIDDEN / 64;
const RUN: usize = 8;
const RUNS: usize = STEPS / RUN;
/// As many steps, runs and tiles can be in shared memory at once.
const STAGES: usize = 4;
const AHEAD: usize = 4;
const JOBS: usize = 2;
/// Warps that ask for steps, and the threads that compute. One more warp looks for the tiles.
const LOADERS: u32 = 3;
const WORKERS: usize = 384;
/// The bytes of a step's weights: 192 columns of `w1` and of `w3`, 32 bytes each.
const ASKED: u32 = 2 * 32 * WIDE as u32;

/// What a tile's flags say: its weights are needed again, its rows are, and it is the first of its expert.
const KEEP_W: u32 = 1;
const KEEP_X: u32 = 2;
const FIRST: u32 = 4;
/// Instead of an expert: no tile is left.
const OVER: u32 = u32::MAX;

/// `PipeJob` (:118).
#[repr(C)]
struct Job {
    expert: u32,
    first_column: u32,
    first_pair: u32,
    rows: u32,
    flags: u32,
    /// Where the expert's packed scales are, for `w1` and `w3`.
    scales: [u64; 2],
}

/// The elements of a step.
#[repr(C)]
struct Stage {
    x: [[Quad; 4]; TILE],
    w: [[[Quad; 2]; WIDE]; 2],
}

/// The block's shared memory: `SmemW1W3Pipe` (:132).
#[repr(C, align(128))]
struct Room {
    stages: [Stage; STAGES],
    /// For each stage, tile and run: whether it is there, and whether everyone is done with it.
    full: [Barrier; STAGES],
    empty: [Barrier; STAGES],
    job_full: [Barrier; JOBS],
    job_empty: [Barrier; JOBS],
    run_full: [Barrier; AHEAD],
    run_empty: [Barrier; AHEAD],
    /// A run's scales of the rows, and those of the columns of `w1` and `w3`, two bits each.
    of_x: [[Quad; TILE]; AHEAD],
    bits: [[u32; 2 * WIDE]; AHEAD],
    /// A step's scales of the columns, two for `w1` and two for `w3`.
    of_w: [[u32; WIDE]; STAGES],
    /// How a column's scales are packed: where they begin, the kind from bit 20 on, and the least from bit 24 on.
    lines: [[u32; 2 * WIDE]; JOBS],
    /// Where the rows are, or 0 for one that isn't there.
    rows: [[u64; TILE]; JOBS],
    shares: [[f32; TILE]; JOBS],
    jobs: [Job; JOBS],
}

// A 32-byte swizzle repeats every 256 bytes. The two 96-row tensor boxes
// per plane must all start at phase zero, regardless of the pipeline stage.
const _: () = {
    assert!(size_of::<Room>() == 94720 && BOXES % 256 == 0);
    assert!(core::mem::offset_of!(Room, stages) % 256 == 0);
    assert!(size_of::<Stage>() % 256 == 0 && core::mem::offset_of!(Stage, w) % 256 == 0);
    assert!(WIDE == 2 * 96 && (96 * 2 * size_of::<Quad>()) % 256 == 0);
};

/// A warp's sums for the gate and for the value: three fragments of 16 rows, by four of 8 columns.
type Sums = [[[[f32; 4]; 4]; 3]; 2];

/// Asks for the line of L2 at `address`, and that it stays there.
#[inline(always)]
fn hint(address: u64) {
    unsafe { ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") address, clobber("memory")) };
}

/// Whether a phase of a barrier has ended, for a whole warp.
///
/// # Safety
/// The barrier has been set up, and all lanes of the warp come here.
#[inline(always)]
unsafe fn has_ended(bar: *const Barrier, phase: u32) -> bool {
    let ended: u32;
    unsafe {
        ptx_asm!(
            "{
             .reg .pred ended;
             mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 ended, [%1], %2;
             selp.u32 %0, 1, 0, ended;
             }",
            out("=r") ended, in("r") shared::cvta_generic_to_shared_u32(bar as *const u8), in("r") phase,
            clobber("memory"),
        )
    };
    warp::all_sync(u32::MAX, ended != 0)
}

/// Puts a zero before each of the low 16 bits, so that a scale has two.
#[inline(always)]
fn widen(bits: u32) -> u32 {
    let mut it = bits & 0xFFFF;
    it = (it | it << 8) & 0x00FF_00FF;
    it = (it | it << 4) & 0x0F0F_0F0F;
    it = (it | it << 2) & 0x3333_3333;
    (it | it << 1) & 0x5555_5555
}

/// The two scales of a step, from the column's line and its bits for the run.
#[inline(always)]
fn two_scales(line: u32, bits: u32, step: usize) -> u32 {
    let its = bits >> ((step % RUN) * 4);
    (line >> 24).wrapping_mul(0x0101).wrapping_add(its & 3 | (its & 0xC) << 6)
}

/// The same for a column whose scales aren't packed, which is rare.
///
/// # Safety
/// `scales` and `line` are of the same column, whose 160 bytes have been checked.
#[inline(never)]
unsafe fn two_plain_scales(scales: u64, line: u32, step: usize) -> u32 {
    unsafe {
        let from = (scales as *const u8).add((line & 0xF_FFFF) as usize + step * 2);
        *from as u32 | (*from.add(1) as u32) << 8
    }
}

/// Adds the products of a step to a warp's sums, for the first `LIVE` fragments of rows.
///
/// # Safety
/// The stage is full, and nothing writes it meanwhile.
#[inline(always)]
unsafe fn add<const LIVE: usize>(
    stage: *const Stage, lane: usize, top: usize, left: usize, of_x: [u32; 3], of_w: [[u32; 4]; 2], sums: &mut Sums,
) {
    let (g, t) = (lane / 4, lane % 4);
    each!(BLOCK in [0 1] {
        let mut a = [[0u32; 4]; 3];
        each!(I in [0 1 2] {
            if I < LIVE {
                let row = top + I * 16 + lane % 16;
                let from = unsafe { &raw const (*stage).x[row][(BLOCK * 2 + lane / 16) ^ row / 2 % 4] };
                a[I] = unsafe { wmma::ldmatrix_x4(from as *const u32) };
            }
        });
        each!(J in [0 1 2 3] {
            let column = left + J * 8 + g;
            each!(L in [0 1] {
                let b = unsafe { eight(&raw const (*stage).w[L][column][BLOCK ^ column / 4 % 2], t) };
                each!(I in [0 1 2] {
                    if I < LIVE {
                        let sum = &mut sums[L][I][J];
                        *sum = unsafe { mma_mixed(*sum, a[I], b, [of_x[I], of_w[L][J]], BLOCK as u16) };
                    }
                });
            });
        });
    });
}

macro_rules! up_by_sm_kernel {
    ($kernel:ident, $width:literal) => {
        #[cuda_module]
        pub mod $kernel {
            use super::*;

            const WIDTH: usize = $width;

            /// `rt_prefill_moe_w1w3_pipe_kernel` (:176): an expert multiplies the rows that picked it, e4m3 codes, by
            /// two layers of e2m1 weights, and writes the gated product in e4m3 with a scale for each 32 columns, as
            /// `up_team` does.
            ///
            /// Twelve warps compute. One looks for the next tile, its rows and their scales, and three ask for the
            /// steps, of which four can be in shared memory, also of the next tile. `tasks` has the tiles: the first
            /// row, and the expert's place in `active` with the number of the 192 columns above it. All blocks count
            /// in `next` who takes which.
            ///
            /// Normally each row is a packet (codes then scales). For width 1152 and a stride of 320 quads,
            /// pass exactly 320 quads per row in `x` and 10 quads per row in `x_fourth`, leave the middle two
            /// inputs empty and set every `x_ends` to u32::MAX. One task covers exactly one 96-row tile.
            #[kernel(launch_context = launch)]
            #[launch_bounds(512, 1)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 94720, requires = (
                x_stride > 0, count.len() == 1, next.len() == 1, shares.len() == rows.len(), w1_maps.len() == w3_maps.len(),
            ))]
            pub fn $kernel(
        w1_maps: &[TmaDescriptor], w3_maps: &[TmaDescriptor], x: &[Quad], x_second: &[Quad], x_third: &[Quad],
        x_fourth: &[Quad], x_ends: [u32; 3], x_stride: u32, rows: &[u32], shares: &[f32], starts: &[u32],
        active: &[u32], w1: &[&[u128]], w3: &[&[u128]], w1_scales: &[&[u8]], w1_offsets: &[&[u32]], w3_scales: &[&[u8]],
        w3_offsets: &[&[u32]], mut codes: DisjointSlice<Quad>, mut scales: DisjointSlice<u8>, tasks: &[[u32; 2]],
        count: &[u32], next: &[DeviceAtomicU32],
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let lane = thread % 32;
        let room = DynamicSharedArray::<Room, BOXES>::get();
        macro_rules! bar {
            ($name:ident, $i:expr) => {{
                #[allow(unused_unsafe)] // Most of its callers are in an `unsafe` block already.
                let bar = unsafe { (&raw mut (*room).$name as *mut Barrier).add($i) };
                bar
            }};
        }
        if thread == 0 {
            let users = WORKERS as u32 + 32 * LOADERS;
            unsafe {
                each!(I in [0 1 2 3] {
                    // The warp that asks, and the weights.
                    mbarrier_init(bar!(full, I), 33);
                    mbarrier_init(bar!(empty, I), WORKERS as u32);
                });
                each!(I in [0 1] {
                    mbarrier_init(bar!(job_full, I), 32);
                    mbarrier_init(bar!(job_empty, I), users);
                });
                each!(I in [0 1 2 3] {
                    mbarrier_init(bar!(run_full, I), 32);
                    mbarrier_init(bar!(run_empty, I), users);
                });
                fence_proxy_async_shared_cta();
            }
        }
        thread::sync_threads();

        if thread >= WORKERS {
            // SAFETY: the whole group of warps comes here, before they part.
            unsafe { thread::setmaxnreg_dec::<56>() };
        }
        if thread >= WORKERS + 32 * LOADERS as usize {
            // The warp that looks for the tiles.
            let separate = separate_scales(
                WIDTH, x_ends, x_stride, [x.len(), x_second.len(), x_third.len(), x_fourth.len()],
            );
            assert!(WIDTH != 1152 || separate || x_stride as usize >= CODES + SCALES);
            let mut run = 0u32;
            let mut nth = 0u32;
            loop {
                let slot = nth as usize % JOBS;
                if nth >= 2 {
                    unsafe { wait_for(bar!(job_empty, slot), (nth / 2 - 1) % 2) };
                }
                let job = unsafe { &raw mut (*room).jobs[slot] };
                if lane == 0 {
                    let mut expert = OVER;
                    let task = next[0].fetch_add(1, Relaxed);
                    if task < count[0] {
                        let [first, what] = tasks[task as usize];
                        let (first, active_nth) = (first & !3, (what & 0xFFFF) as usize);
                        let start = starts[active_nth];
                        let its = starts[active_nth + 1] - start;
                        let first_column = (what >> 16) * WIDE as u32;
                        let keep_w = if its > TILE as u32 { KEEP_W } else { 0 };
                        let keep_x = if first_column + (WIDE as u32) < WIDTH as u32 { KEEP_X } else { 0 };
                        expert = active[active_nth];
                        let its_scales = |all: &[&[u8]]| all[expert as usize].as_ptr() as u64;
                        unsafe {
                            (*job).first_column = first_column;
                            (*job).first_pair = start + first;
                            (*job).rows = (its - first).min(TILE as u32);
                            (*job).flags = keep_w | keep_x | if first == 0 { FIRST } else { 0 };
                            (*job).scales = [its_scales(w1_scales), its_scales(w3_scales)];
                        }
                        // Only the static TP4 tables can be prefetched by the scout.
                        // Each TP2 loader acquires the rewritten maps itself below.
                        if WIDTH != 1152 {
                            hint_map(&w1_maps[expert as usize]);
                            hint_map(&w3_maps[expert as usize]);
                        }
                    }
                    unsafe { (*job).expert = expert };
                }
                warp::sync_mask(u32::MAX);
                let (expert, first_column) = unsafe { ((*job).expert, (*job).first_column as usize) };
                if expert != OVER {
                    let expert = expert as usize;
                    let (first_pair, here) = unsafe { ((*job).first_pair as usize, (*job).rows as usize) };
                    let mut row = lane;
                    while row < TILE {
                        let (mut its, mut share) = (0, 0.0);
                        if row < here {
                            let parts = [x, x_second, x_third, if separate { &[] } else { x_fourth }];
                            let scales = if separate { x_fourth } else { &[] };
                            let input = Rows { parts, scales, ends: x_ends, stride: x_stride };
                            (its, _) = input.of(rows[first_pair + row]);
                            share = shares[first_pair + row];
                        }
                        unsafe {
                            (*room).shares[slot][row] = share;
                            (*room).rows[slot][row] = its;
                        }
                        row += 32;
                    }
                    let mut column = lane;
                    while column < 2 * WIDE {
                        let line = if column >= WIDE {
                            let row = first_column + column - WIDE;
                            RowScales::find::<BLOCKS>(w3_scales[expert], w3_offsets[expert], row)
                        } else {
                            RowScales::find::<BLOCKS>(w1_scales[expert], w1_offsets[expert], first_column + column)
                        };
                        let packed = line.at as u32 | line.kind << 20 | line.base << 24;
                        unsafe { (*room).lines[slot][column] = packed };
                        column += 32;
                    }
                }
                warp::sync_mask(u32::MAX);
                unsafe { mbarrier_arrive(bar!(job_full, slot)) };
                if expert == OVER {
                    return;
                }
                let policy = evict_first();
                let row = hint_row(WIDTH, first_column, lane);
                let hinted = if row < TILE { unsafe { (*room).rows[slot][row] } } else { 0 };
                let mut weights = [0u64; 2];
                let is_first = unsafe { (*job).flags } & FIRST != 0;
                if is_first {
                    // The words of 16 bytes of a column.
                    const LINE: usize = HIDDEN / 2 / 16;
                    let its = first_column * LINE..(first_column + WIDE) * LINE;
                    weights[0] = &raw const w1[expert as usize][its.clone()][lane * LINE] as u64;
                    weights[1] = &raw const w3[expert as usize][its][lane * LINE] as u64;
                }
                let mut part = 0usize;
                while part < RUNS {
                    let at = run as usize % AHEAD;
                    let turn = run / AHEAD as u32;
                    if turn > 0 {
                        unsafe { wait_for(bar!(run_empty, at), (turn - 1) % 2) };
                    }
                    if hinted != 0 {
                        each!(I in [0 1 2 3] {
                            hint(hinted + (part * 512 + I * 128) as u64);
                        });
                    }
                    if is_first {
                        let mut i = 0u64;
                        while i < 6 {
                            let more = i * 32 * (HIDDEN as u64 / 2) + part as u64 * 256;
                            hint(weights[0] + more);
                            hint(weights[0] + more + 128);
                            hint(weights[1] + more);
                            hint(weights[1] + more + 128);
                            i += 1;
                        }
                    }
                    each!(I in [0 1 2] {
                        let row = lane + I * 32;
                        // SAFETY: `Rows` checked all ten quads, in the packet or in the separate scale plane.
                        unsafe {
                            let its = (*room).rows[slot][row];
                            let to = &raw mut (*room).of_x[at][row];
                            if its != 0 {
                                let base = scale_address(separate, its, x.as_ptr() as u64, x_fourth.as_ptr() as u64);
                                copy4(to, &*(base as *const Quad).add(part), policy);
                            } else {
                                *to = Quad(ONES, ONES, ONES, ONES);
                            }
                        }
                    });
                    unsafe { cp_async_commit_group() };
                    let mut first = lane;
                    while first < 2 * WIDE {
                        let its = unsafe { (*job).scales[first / WIDE] };
                        let mut lines = [0u32; 6];
                        let mut words = [[0u32; 2]; 6];
                        // A run has 1 << kind bytes. The word that follows is read only if they reach it.
                        let place = |line: u32| its + ((line & 0xF_FFFF) + ((part as u32) << (line >> 20 & 3))) as u64;
                        each!(I in [0 1 2 3 4 5] {
                            let line = unsafe { (*room).lines[slot][first + I * 32] };
                            let from = place(line);
                            // SAFETY: `RowScales` has checked the bytes of the line. What else is in their words may be
                            // of someone else, but isn't used, and a word is never on two pages.
                            unsafe {
                                let word = (from & !3) as *const u32;
                                words[I][0] = *word;
                                words[I][1] = *word.add(((from as u32 & 3) + (1 << (line >> 20 & 3)) > 4) as usize);
                            }
                            lines[I] = line;
                        });
                        each!(I in [0 1 2 3 4 5] {
                            let line = lines[I];
                            let both = (words[I][1] as u64) << 32 | words[I][0] as u64;
                            let bits = (both >> ((place(line) as u32 & 3) * 8)) as u32;
                            let bits = if line >> 20 & 3 == BY_ONES { widen(bits) } else { bits };
                            unsafe { (*room).bits[at][first + I * 32] = bits };
                        });
                        first += WIDE;
                    }
                    unsafe {
                        cp_async_wait_group(0);
                        mbarrier_arrive(bar!(run_full, at));
                    }
                    part += 1;
                    run += 1;
                }
                nth += 1;
            }
        }
        if thread >= WORKERS {
            // The warps that ask for the steps. Each does every third, and counts them over all tiles: the next one to
            // ask for, and the first that it hasn't said is there.
            let (first, last) = (evict_first(), evict_last());
            let mine = (thread - WORKERS) as u32 / 32;
            let (mut asks, mut waits, mut nth) = (mine, mine, 0u32);
            let mut step = mine as usize;
            let mut run = u32::MAX;
            let (mut fresh, mut over) = (true, false);
            loop {
                let mut ask = false;
                if !over && asks - waits < 2 * LOADERS {
                    if fresh {
                        unsafe { wait_for(bar!(job_full, nth as usize % JOBS), nth / 2 % 2) };
                        fresh = false;
                        let expert = unsafe { (*room).jobs[nth as usize % JOBS].expert };
                        over = expert == OVER;
                        if WIDTH == 1152 && !over && lane == 0 {
                            // Every loader warp issues its own stream of tensor copies.
                            // Acquire once per job, even on a repeated expert number.
                            acquire_map(&w1_maps[expert as usize]);
                            acquire_map(&w3_maps[expert as usize]);
                        }
                    }
                    if !over {
                        let turn = asks / STAGES as u32;
                        let bar = bar!(empty, asks as usize % STAGES);
                        let phase = turn.wrapping_sub(1) % 2;
                        ask = turn == 0 || unsafe { has_ended(bar, phase) };
                        if !ask && asks == waits {
                            unsafe { wait_for(bar, phase) };
                            ask = true;
                        }
                    }
                }
                if ask {
                    let at = asks as usize % STAGES;
                    let stage = unsafe { &raw mut (*room).stages[at] };
                    let slot = nth as usize % JOBS;
                    let job = unsafe { &raw const (*room).jobs[slot] };
                    let (expert, flags) = unsafe { ((*job).expert as usize, (*job).flags) };
                    if lane == 0 {
                        let policy = if flags & KEEP_W != 0 { last } else { first };
                        let (w1, w3) = (&w1_maps[expert], &w3_maps[expert]);
                        let (column, row) = (step as u32 * 32, unsafe { (*job).first_column });
                        let bar = bar!(full, at);
                        unsafe {
                            mbarrier_arrive_expect_tx(bar, 1, ASKED);
                            ask_box(&raw mut (*stage).w[0][0][0], w1, column, row, bar, policy);
                            ask_box(&raw mut (*stage).w[0][96][0], w1, column, row + 96, bar, policy);
                            ask_box(&raw mut (*stage).w[1][0][0], w3, column, row, bar, policy);
                            ask_box(&raw mut (*stage).w[1][96][0], w3, column, row + 96, bar, policy);
                        }
                    }
                    let policy = if flags & KEEP_X != 0 { last } else { first };
                    let mut i = lane;
                    while i < TILE * 4 {
                        each!(I in [0 1 2 3] {
                            let (row, part) = ((i + I * 32) / 4, i % 4);
                            // SAFETY: `Rows` has checked the 320 quads of the row.
                            unsafe {
                                let its = (*room).rows[slot][row];
                                if its != 0 {
                                    let from = &*(its as *const Quad).add(step * 4 + part);
                                    copy4(&raw mut (*stage).x[row][part ^ row / 2 % 4], from, policy);
                                }
                            }
                        });
                        i += 128;
                    }
                    unsafe { cp_async_commit_group() };
                    // Each of the warps meets every run.
                    if asks / RUN as u32 != run {
                        if run != u32::MAX {
                            unsafe { mbarrier_arrive(bar!(run_empty, run as usize % AHEAD)) };
                        }
                        run = asks / RUN as u32;
                        unsafe { wait_for(bar!(run_full, run as usize % AHEAD), run / AHEAD as u32 % 2) };
                    }
                    let bits = unsafe { &raw const (*room).bits[run as usize % AHEAD] };
                    let mut column = lane;
                    while column < WIDE {
                        each!(I in [0 1] {
                            let column = column + I * 32;
                            unsafe {
                                let (one, three) = ((*room).lines[slot][column], (*room).lines[slot][WIDE + column]);
                                let mut of_one = two_scales(one, (*bits)[column], step);
                                let mut of_three = two_scales(three, (*bits)[WIDE + column], step);
                                if one >> 20 & 3 == PLAIN {
                                    of_one = two_plain_scales((*job).scales[0], one, step);
                                }
                                if three >> 20 & 3 == PLAIN {
                                    of_three = two_plain_scales((*job).scales[1], three, step);
                                }
                                (*room).of_w[at][column] = of_one | of_three << 16;
                            }
                        });
                        column += 64;
                    }
                    asks += LOADERS;
                    step += LOADERS as usize;
                    if step >= STEPS {
                        step -= STEPS;
                        nth += 1;
                        fresh = true;
                        unsafe { mbarrier_arrive(bar!(job_empty, slot)) };
                    }
                } else {
                    if asks == waits {
                        return;
                    }
                    unsafe {
                        if asks - waits == LOADERS {
                            cp_async_wait_group(0);
                        } else {
                            cp_async_wait_group(1);
                        }
                        mbarrier_arrive(bar!(full, waits as usize % STAGES));
                    }
                    waits += LOADERS;
                }
            }
        }

        // The warps that compute. Each has half of the rows and 32 columns.
        // SAFETY: the whole group of warps comes here.
        unsafe { thread::setmaxnreg_inc::<152>() };
        let (warp, g, t) = (thread / 32, lane / 4, lane % 4);
        let (top, left) = (warp / 6 * 48, warp % 6 * 32);
        let mut all = 0u32;
        let mut nth = 0u32;
        loop {
            let slot = nth as usize % JOBS;
            unsafe { wait_for(bar!(job_full, slot), nth / 2 % 2) };
            let job = unsafe { &raw const (*room).jobs[slot] };
            if unsafe { (*job).expert } == OVER {
                return;
            }
            let live = ((unsafe { (*job).rows } as usize + 15).saturating_sub(top) / 16).min(3);
            let mut sums: Sums = [[[[0.0; 4]; 4]; 3]; 2];
            let mut step = 0usize;
            while step < STEPS {
                let (at, run) = (all as usize % STAGES, all / RUN as u32);
                let of_run = run as usize % AHEAD;
                unsafe {
                    if step % RUN == 0 {
                        wait_for(bar!(run_full, of_run), run / AHEAD as u32 % 2);
                    }
                    wait_for(bar!(full, at), all / STAGES as u32 % 2);
                }
                if live > 0 {
                    let stage = unsafe { &raw const (*room).stages[at] };
                    let mut of_x = [0u32; 3];
                    each!(I in [0 1 2] {
                        let its = unsafe { &raw const (*room).of_x[of_run][top + I * 16 + g + t % 2 * 8] };
                        of_x[I] = unsafe { *(its as *const u16).add(step % RUN) } as u32;
                    });
                    let mut of_w = [[0u32; 4]; 2];
                    each!(J in [0 1 2 3] {
                        of_w[0][J] = unsafe { (*room).of_w[at][left + J * 8 + g] };
                        of_w[1][J] = of_w[0][J] >> 16;
                    });
                    unsafe {
                        if live == 3 {
                            add::<3>(stage, lane, top, left, of_x, of_w, &mut sums);
                        } else if live == 2 {
                            add::<2>(stage, lane, top, left, of_x, of_w, &mut sums);
                        } else {
                            add::<1>(stage, lane, top, left, of_x, of_w, &mut sums);
                        }
                    }
                }
                unsafe {
                    mbarrier_arrive(bar!(empty, at));
                    if step % RUN == RUN - 1 {
                        mbarrier_arrive(bar!(run_empty, of_run));
                    }
                }
                step += 1;
                all += 1;
            }

            // The outputs go from the registers to where they belong. The tile's place is free afterwards.
            let (here, first_pair, column) =
                unsafe { ((*job).rows as usize, (*job).first_pair as usize, (*job).first_column as usize + left) };
            let policy = evict_first();
            each!(I in [0 1 2] {
                if I < live {
                    let mut own = [0u32; 4];
                    each!(HALF in [0 1] {
                        let row = top + I * 16 + g + HALF * 8;
                        let share = if row < here { unsafe { (*room).shares[slot][row] } } else { 0.0 };
                        let mut values = [0.0f32; 8];
                        let mut most = 0.0f32;
                        each!(J in [0 1 2 3] {
                            each!(K in [0 1] {
                                let i = HALF * 2 + K;
                                values[J * 2 + K] = gated_share(sums[0][I][J][i], sums[1][I][J][i], share);
                            });
                            most = most.max(values[J * 2].abs().max(values[J * 2 + 1].abs()));
                        });
                        most = most.max(warp::shuffle_xor_f32(most, 1));
                        most = most.max(warp::shuffle_xor_f32(most, 2));
                        let scale = crate::prim::scale_for_fp8(most);
                        let by = inverse(scale);
                        each!(J in [0 1] {
                            let two = |i: usize| exact_pair(values[i] * by, values[i + 1] * by) as u32;
                            own[HALF * 2 + J] = two(J * 4) | two(J * 4 + 2) << 16;
                        });
                        if t == 0 && row < here {
                            let to = place!(scales, (first_pair + row) * (WIDTH / 32) + column / 32, 1);
                            unsafe { store1(to, scale as u8, policy) };
                        }
                    });
                    // Lane `t` of a group gets the 16 columns `t % 2` of the row `t / 2`, a quarter from each lane.
                    let mut from = [0u32; 4];
                    each!(X in [0 1 2 3] {
                        let its = pick4(own, t ^ X);
                        from[X] = if X > 0 { warp::shuffle_xor(its, X as u32) } else { its };
                    });
                    let [a, b, c, d] = [pick4(from, t), pick4(from, t ^ 1), pick4(from, t ^ 2), pick4(from, t ^ 3)];
                    let row = top + I * 16 + g + t / 2 * 8;
                    if row < here {
                        let low = |a: u32, b: u32| a & 0xFFFF | b << 16;
                        let high = |a: u32, b: u32| a >> 16 | b & 0xFFFF_0000;
                        let to = place!(codes, ((first_pair + row) * WIDTH + column) / 16 + t % 2, 1);
                        unsafe { store4(to, Quad(low(a, b), low(c, d), high(a, b), high(c, d)), policy) };
                    }
                }
            });
            unsafe { mbarrier_arrive(bar!(job_empty, slot)) };
            nth += 1;
        }
    }
        }
    };
}
up_by_sm_kernel!(up_by_sm, 576);
up_by_sm_kernel!(up_by_sm_1152, 1152);

#[cfg(test)]
mod tests {
    use super::{CODES, Quad, Rows, SCALES, TILE, WIDE, hint_row, scale_address, separate_scales};

    #[test]
    fn separate_requires_one_complete_tp2_input() {
        for width in [576, 1152] {
            for stride in 0..=336u32 {
                for flags in 0..32 {
                    let ends = [flags & 1, flags & 2, flags & 4].map(|bit| if bit != 0 { 1 } else { u32::MAX });
                    for codes in [0, CODES - 1, CODES, CODES + 1, 16384 * CODES] {
                        for scales in [0, SCALES - 1, SCALES, SCALES + 1, 16384 * SCALES] {
                            let lengths = [codes, flags & 8, flags & 16, scales];
                            let valid = width == 1152 && stride == 320 && flags == 0 &&
                                ((codes == 320 && scales == 10) || (codes == 16384 * 320 && scales == 16384 * 10));
                            assert_eq!(separate_scales(width, ends, stride, lengths), valid);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packet_and_separate_scale_addresses_cover_every_run() {
        let (codes, scales) = (0x120_0000_0100u64, 0x100_0000_0200u64);
        for row in 0..16_384 {
            for stride in [320, 330, 336] {
                let at = codes + 16 * row * stride;
                let base = scale_address(stride == 320, at, codes, scales);
                for run in 0..10 {
                    let expected = if stride == 320 { scales + row * 160 } else { at + 5120 };
                    assert_eq!(base + run * 16, expected + run * 16);
                }
            }
        }
    }

    #[test]
    fn scale_pointer_agrees_with_checked_row_lookup() {
        let zero = Quad(0, 0, 0, 0);
        let codes = [zero; 3 * CODES];
        let scales = [zero; 3 * SCALES];
        let packet = [zero; 336];
        let ends = [u32::MAX; 3];
        let split = Rows { parts: [&codes, &[], &[], &[]], scales: &scales, ends, stride: 320 };
        let packed = Rows { parts: [&packet; 4], scales: &[], ends: [1, 2, 3], stride: 336 };
        for (input, separate, count) in [(split, true, 3), (packed, false, 4)] {
            for r in 0..count {
                let (row, expected) = input.of(r);
                assert_eq!(scale_address(separate, row, codes.as_ptr() as u64, scales.as_ptr() as u64), expected);
            }
        }
    }

    #[test]
    fn panels_hint_every_input_row_once() {
        for width in [576, 1152] {
            let panels = width / WIDE;
            let mut seen = [0; TILE];
            for panel in 0..panels {
                for lane in 0..32 {
                    let row = hint_row(width, panel * WIDE, lane);
                    assert_eq!(row < TILE, lane < TILE / panels);
                    if row < TILE {
                        seen[row] += 1;
                        assert_eq!(row % panels, panel);
                    }
                }
            }
            assert_eq!(seen, [1; TILE]);
        }
    }
}
