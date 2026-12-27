//! The end of a collective in a decode step, together with all that the row needs before the next half of a layer: the
//! ranks' parts of a layer's output, added up, go straight into the four streams' update, and that into the next input,
//! mixed, normalized and quantized. `single` does the same from an output in memory.
//!
//! There are kernels with a block for each row, and with five or ten blocks, which meet in memory to add up the
//! squares. They come in forms for the ways in which the ranks send their parts. One more also waits for them, and has
//! one row.
//!
//! The lines are those of ds41-fast's include/ds41_pdl_fused_epilogue.cuh.

use ds41_ring::arrive::{fetch, wait_for_bytes, wait_for_wave};
use crate::next::{most_of, normed, weights_of};
use ds41_ring::state::{Control, Hints, STRIPE, Slab, State, Wait, part_base_world, sleep, world_ranks};
use crate::single::{STREAM, add_warp, four_streams, inverse, put_streams, step};
use ds41_ring::span::{Span, Word, pick};
use crate::tools::{
    four_codes, inverse_pair, kernels, largest, scale_for, start_next_kernel, wait_if_early, whole, words,
};
use crate::wire::last_of;
use cuda_device::atomic::{AtomicOrdering::*, BlockAtomicU32, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, ptx_asm,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{Grid, HIDDEN, Quad, put, wait_for_the_kernel_before};

/// Where the blocks of a row meet: `PdlEpilogueScratch` (:142).
#[repr(C, align(128))]
pub struct Meeting {
    /// The sums of squares of the streams and of the next input, one for each warp.
    all: [[Word<f64>; 20]; 96],
    mixed: [[Word<f64>; 20]; 96],
    /// One over the root mean square of the next input.
    inverse: [Word<f32>; 96],
    arrived: [DeviceAtomicU32; 96],
    /// How many times the blocks of the row have met.
    turn: [DeviceAtomicU32; 96],
}

const _: () = assert!(size_of::<Meeting>() == 31_872 && core::mem::offset_of!(Meeting, arrived) == 31_104);

/// What the ranks sent for some rows.
trait Arrived: Copy {
    /// Finds it by the ring's state, or nothing if the last collective was of another kind.
    fn find(state: &State, slab: &[Word<u8>], rows: usize, way: u32) -> Option<Self>;

    /// The eight numbers at word `at` of a row, in bf16.
    fn eight(self, row: usize, at: usize) -> [u32; 4];
}

/// Unpacks `(raw_way, world)` from `way` (`way | (world << 8)`, with `0` defaulting to `4` for TP4).
#[inline(always)]
fn unpack_way(way: u32) -> (u32, u32) {
    let raw = way & 0xff;
    let w = way >> 8;
    (raw, if w == 0 { 4 } else { world_ranks(w) })
}

/// The parts of the ranks in the last collective, with this rank's own from `own`.
#[inline(always)]
fn parts(state: &State, slab: &[Word<u8>], own: u64) -> [Span<Quad>; 4] {
    parts_world(state, slab, own, 4)
}

/// World-parameterized `parts` for `world in {2, 3, 4}`. Unused slots reuse rank 0's span.
#[inline(always)]
fn parts_world(state: &State, slab: &[Word<u8>], own: u64, world: u32) -> [Span<Quad>; 4] {
    let slot = state.slot_of(state.seq.get());
    let w = world_ranks(world);
    let one = |rank: u32| Slab(slab).at(state.part_world(slot, rank, own, w)).read().cast::<Quad>();
    let p0 = one(0);
    [p0, one(1), if w > 2 { one(2) } else { p0 }, if w > 3 { one(3) } else { p0 }]
}

/// Loads four floats from rank `r`: L1-cached `ld.global` for this GPU's own TX (`r == self_rank`),
/// and NIC-fresh `ld.global.cv` for remote peer RX buffers (`r != self_rank`).
#[inline(always)]
fn load_quad_rank(from: &[Span<Quad>; 4], r: usize, at: usize, self_rank: u32) -> Quad {
    if r as u32 == self_rank { from[r].get(at) } else { from[r].fresh(at) }
}

/// The sums of eight floats of each rank, always added in canonical rank order, from word `at` on:
/// `W=2`: `r0 + r1`, `W=3`: `(r0 + r1) + r2`, `W=4`: `(r0 + r1) + (r2 + r3)`.
#[inline(always)]
fn add_eight_world(from: &[Span<Quad>; 4], at: usize, world: u32, self_rank: u32) -> [u32; 4] {
    let w = world_ranks(world);
    let sum4 = |at: usize| match w {
        2 => {
            let (a, b) = (load_quad_rank(from, 0, at, self_rank), load_quad_rank(from, 1, at, self_rank));
            let one = |a: u32, b: u32| f32::from_bits(a) + f32::from_bits(b);
            (
                convert::cvt_bf16x2_f32(one(a.0, b.0), one(a.1, b.1)),
                convert::cvt_bf16x2_f32(one(a.2, b.2), one(a.3, b.3)),
            )
        }
        3 => {
            let (a, b, c) = (
                load_quad_rank(from, 0, at, self_rank),
                load_quad_rank(from, 1, at, self_rank),
                load_quad_rank(from, 2, at, self_rank),
            );
            let one = |a: u32, b: u32, c: u32| (f32::from_bits(a) + f32::from_bits(b)) + f32::from_bits(c);
            (
                convert::cvt_bf16x2_f32(one(a.0, b.0, c.0), one(a.1, b.1, c.1)),
                convert::cvt_bf16x2_f32(one(a.2, b.2, c.2), one(a.3, b.3, c.3)),
            )
        }
        _ => {
            let (a, b, c, d) = (
                load_quad_rank(from, 0, at, self_rank),
                load_quad_rank(from, 1, at, self_rank),
                load_quad_rank(from, 2, at, self_rank),
                load_quad_rank(from, 3, at, self_rank),
            );
            let one = |a: u32, b: u32, c: u32, d: u32| {
                (f32::from_bits(a) + f32::from_bits(b)) + (f32::from_bits(c) + f32::from_bits(d))
            };
            (
                convert::cvt_bf16x2_f32(one(a.0, b.0, c.0, d.0), one(a.1, b.1, c.1, d.1)),
                convert::cvt_bf16x2_f32(one(a.2, b.2, c.2, d.2), one(a.3, b.3, c.3, d.3)),
            )
        }
    };
    let (low, high) = (sum4(at), sum4(at + 1));
    [low.0, low.1, high.0, high.1]
}

/// The sums of eight floats of four ranks, always added in `(r0 + r1) + (r2 + r3)` order.
#[inline(always)]
fn add_eight(from: &[Span<Quad>; 4], at: usize) -> [u32; 4] {
    let four = |at: usize| {
        let (a, b, c, d) = (from[0].fresh(at), from[1].fresh(at), from[2].fresh(at), from[3].fresh(at));
        let one = |a: u32, b: u32, c: u32, d: u32| {
            (f32::from_bits(a) + f32::from_bits(b)) + (f32::from_bits(c) + f32::from_bits(d))
        };
        let (x, y) = (one(a.0, b.0, c.0, d.0), one(a.1, b.1, c.1, d.1));
        let (z, w) = (one(a.2, b.2, c.2, d.2), one(a.3, b.3, c.3, d.3));
        (convert::cvt_bf16x2_f32(x, y), convert::cvt_bf16x2_f32(z, w))
    };
    let (low, high) = (four(at), four(at + 1));
    [low.0, low.1, high.0, high.1]
}

/// Each rank's floats of all columns: row after row, or if `way` isn't 0, in four waves of 1280 columns.
#[derive(Clone, Copy)]
struct Floats {
    from: [Span<Quad>; 4],
    rows: usize,
    waves: bool,
    world: u32,
    self_rank: u32,
}

impl Arrived for Floats {
    #[inline(always)]
    fn find(state: &State, slab: &[Word<u8>], rows: usize, way: u32) -> Option<Self> {
        let (raw_way, world) = unpack_way(way);
        let own = state.send[state.slot_of(state.seq.get())].get();
        Some(Self {
            from: parts_world(state, slab, own, world),
            rows,
            waves: raw_way != 0,
            world,
            self_rank: state.rank.get(),
        })
    }

    #[inline(always)]
    fn eight(self, row: usize, at: usize) -> [u32; 4] {
        let first = if self.waves { (at / 160 * self.rows + row) * 160 + at % 160 } else { row * STREAM + at };
        add_eight_world(&self.from, 2 * first, self.world, self.self_rank)
    }
}

/// Sums in bf16, of which each rank made a part (halves for W=2, thirds for W=3, quarters for W=4).
/// By `way` it is a part of all rows one after another (0), a quarter of the columns of each of four waves (1),
/// or that of each of two waves (2).
#[derive(Clone, Copy)]
struct Quarters {
    from: [Span<Quad>; 4],
    rows: usize,
    way: u32,
    world: u32,
    part_quads: usize,
    /// The words of a row in the first of two waves.
    split: usize,
}

impl Arrived for Quarters {
    #[inline(always)]
    fn find(state: &State, slab: &[Word<u8>], rows: usize, way: u32) -> Option<Self> {
        let (raw_way, world) = unpack_way(way);
        let slot = state.slot_of(state.seq.get());
        let split = if raw_way == 2 { state.split[slot].get() as usize / 8 } else { STREAM };
        let part_quads = (part_base_world((rows * HIDDEN) as u64, world) / 8) as usize;
        Some(Self {
            from: parts_world(state, slab, state.aux[slot].get(), world),
            rows,
            way: raw_way,
            world,
            part_quads,
            split,
        })
    }

    #[inline(always)]
    fn eight(self, row: usize, at: usize) -> [u32; 4] {
        let (rank, at) = if self.way == 0 {
            let at = row * STREAM + at;
            let rank = (at / self.part_quads).min((self.world - 1) as usize);
            (rank, at - rank * self.part_quads)
        } else if self.way == 1 {
            let (wave, column) = (at / 160, at % 160);
            (column / 40, (wave * self.rows + row) * 40 + column % 40)
        } else {
            let second = at >= self.split;
            let (before, column) = if second { (self.rows * (self.split / 4), at - self.split) } else { (0, at) };
            let quarter = if second { STREAM - self.split } else { self.split } / 4;
            (column / quarter, before + row * quarter + column % quarter)
        };
        let it = pick(&self.from, rank).fresh(at);
        [it.0, it.1, it.2, it.3]
    }
}

/// Two waves: sums in bf16 for the first 3840 columns, as in `Quarters`, and each rank's floats for the others.
#[derive(Clone, Copy)]
struct Striped {
    first: Quarters,
    second: [Span<Quad>; 4],
}

impl Arrived for Striped {
    #[inline(always)]
    fn find(state: &State, slab: &[Word<u8>], rows: usize, _way: u32) -> Option<Self> {
        let slot = state.slot_of(state.seq.get());
        if state.split[slot].get() != STRIPE {
            return None;
        }
        let first = Quarters {
            from: parts(state, slab, state.aux[slot].get()),
            rows,
            way: 2,
            world: 4,
            part_quads: rows * (STREAM / 4),
            split: 480,
        };
        let own = state.send[slot].get() + rows as u64 * STRIPE as u64 * 4;
        let behind = (state.receive_bytes.get() / 2 & !127) + rows as u64 * (STRIPE as u64 / 4) * 4;
        let one = |rank: u32| {
            let at = if rank == state.rank.get() { own } else { state.part(slot, rank, 0) + behind };
            Slab(slab).at(at).read().cast::<Quad>()
        };
        Some(Self { first, second: [one(0), one(1), one(2), one(3)] })
    }

    #[inline(always)]
    fn eight(self, row: usize, at: usize) -> [u32; 4] {
        if at < 480 {
            return self.first.eight(row, at);
        }
        let (quarter, column) = ((at - 480) / 40, (at - 480) % 40);
        add_eight(&self.second, 2 * ((quarter * self.first.rows + row) * 40 + column))
    }
}

/// Loads a sum that another block has just written, past the L1 cache.
#[inline(always)]
fn past(from: &Word<f64>) -> f64 {
    let it: f64;
    // SAFETY: the word is there, and its block wrote it before it counted itself.
    unsafe { ptx_asm!("ld.global.cg.f64 %0, [%1];", out("=d") it, in("l") &raw const *from, clobber("memory")) };
    it
}

/// The sum of twenty numbers in the order in which a block of eight warps adds them, over three turns.
/// `sum_20_warps_canonical_cg` (:643).
macro_rules! twenty {
    ($of:expr) => {{
        let of = $of;
        let three = |k: usize| (past(&of[k]) + past(&of[k + 8])) + past(&of[k + 16]);
        let two = |k: usize| past(&of[k]) + past(&of[k + 8]);
        let (a, b, c, d) = (three(0), three(1), three(2), three(3));
        let (e, f, g, h) = (two(4), two(5), two(6), two(7));
        a + b + c + d + e + f + g + h
    }};
}

/// Normalizes and quantizes the eight values of a thread at word `$at` of a row, and stores them, if `$x` has room, and
/// their codes, with a scale for the 32 values of four threads.
macro_rules! keep_eight {
    ($values:expr, $norm:expr, $by:expr, $row:ident, $at:expr, $x:ident, $codes:ident, $shifts:ident) => {{
        let at: usize = $at;
        let values = normed($values, words($norm), $by);
        if $x.len() > 0 {
            put!($x, $row * STREAM + at, whole(values));
        }
        let scale = scale_for(largest!(most_of(values), 2 1));
        let by = inverse_pair(scale);
        let (low, high) = (four_codes(values[0], values[1], by), four_codes(values[2], values[3], by));
        put!($codes, $row * STREAM + at, low as u64 | (high as u64) << 32);
        if at % 4 == 0 {
            put!($shifts, $row * 160 + at / 4, scale as u8);
        }
    }};
}

/// Loads the row's mixing numbers into shared memory: 16 of the matrix, 4 for the layer's output, 4 for the next input.
macro_rules! share_numbers {
    ($by:ident, $row:ident, $thread:ident, $matrix:ident, $post:ident, $premix:ident) => {
        if $thread < 16 {
            unsafe { $by[$thread] = $matrix[$row * 16 + $thread] };
        } else if $thread < 20 {
            unsafe { $by[$thread] = $post[$row * 4 + $thread - 16] };
        } else if $thread < 24 {
            unsafe { $by[$thread] = $premix[$row * 4 + $thread - 20] };
        }
    };
}

/// All that a block of 256 threads does for its row, once the mixing numbers are in shared memory. `$sub` has the
/// layer's output at word `$at` of the row.
macro_rules! finish_row {
    (
        $row:ident, $thread:ident, $by:ident, $before:ident, $norm:ident, $after:ident, $scales:ident, $x:ident,
        $codes:ident, $shifts:ident, $epsilon:ident, $early:literal, |$at:ident| $sub:expr
    ) => {{
        static mut SQUARES: SharedArray<f64, 16> = SharedArray::UNINIT;
        static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let from = &raw const $by as *const f32;
        let by = unsafe { weights_of(from, from.add(16), 0) };
        let premix = unsafe { [$by[20], $by[21], $by[22], $by[23]] };
        let (mut one, mut two, mut three) = ([0u32; 4], [0u32; 4], [0u32; 4]);
        let (mut all, mut mixed) = (0.0f64, 0.0f64);
        let mut turn = 0;
        while turn < 3 {
            let $at = $thread + turn * 256;
            if $at < STREAM {
                let from = $row * (4 * STREAM) + $at;
                let old = four_streams!($before, from);
                let (new, values, a, b) = step(false, by, premix, old, $sub);
                all += a;
                mixed += b;
                put_streams!($after, from, new);
                if turn == 0 {
                    one = values;
                } else if turn == 1 {
                    two = values;
                } else {
                    three = values;
                }
            }
            turn += 1;
        }
        (all, mixed) = add_warp(all, mixed);
        if $thread % 32 == 0 {
            unsafe {
                SQUARES[$thread / 32] = all;
                SQUARES[8 + $thread / 32] = mixed;
            }
        }
        thread::sync_threads();
        if $thread == 0 {
            put!($scales, $row, inverse!(crate::single::eight!(SQUARES, 0), 20480.0, $epsilon));
        } else if $thread == 32 {
            unsafe { INVERSE[0] = inverse!(crate::single::eight!(SQUARES, 8), 5120.0, $epsilon) };
        }
        thread::sync_threads();
        start_next_kernel($early);
        let by = unsafe { INVERSE[0] };
        keep_eight!(one, $norm[$thread], by, $row, $thread, $x, $codes, $shifts);
        keep_eight!(two, $norm[$thread + 256], by, $row, $thread + 256, $x, $codes, $shifts);
        if $thread < STREAM - 512 {
            keep_eight!(three, $norm[$thread + 512], by, $row, $thread + 512, $x, $codes, $shifts);
        }
    }};
}

/// The kernels with a block for each row. ds41-fast takes them for more than 28 rows, and those never start early.
macro_rules! in_one {
    ($(#[$doc:meta])* $name:ident, $from:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                state.len() == 1, before.len() == 2560 * scales.len(), post.len() == 4 * scales.len(),
                matrix.len() == 16 * scales.len(), premix.len() == 4 * scales.len(), norm.len() == 640,
                after.len() == 2560 * scales.len(), codes.len() == 640 * scales.len(),
                shifts.len() == 160 * scales.len(), scales.len() <= grid.x,
            ))]
            pub fn $name(
                state: &[State], slab: &[Word<u8>], before: &[u128], post: &[f32], matrix: &[f32], premix: &[f32],
                norm: &[u128], mut after: DisjointSlice<u128>, mut scales: DisjointSlice<f32>,
                mut x: DisjointSlice<u128>, mut codes: DisjointSlice<u64>, mut shifts: DisjointSlice<u8>, way: u32,
                epsilon: f32,
            ) {
                static mut BY: SharedArray<f32, 24> = SharedArray::UNINIT;
                let _ = launch;
                let (row, rows) = (thread::blockIdx_x() as usize, scales.len());
                if row >= rows || state[0].failed.get() != 0 {
                    return;
                }
                let Some(from) = $from::find(&state[0], slab, rows, way) else { return };
                let thread = thread::threadIdx_x() as usize;
                share_numbers!(BY, row, thread, matrix, post, premix);
                thread::sync_threads();
                finish_row!(
                    row, thread, BY, before, norm, after, scales, x, codes, shifts, epsilon, false,
                    |at| from.eight(row, at)
                );
            }
        }
    };
}
in_one!(
    /// `ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel<false, *>` (:736): adds up the ranks' floats, which came in
    /// waves if `way` isn't 0.
    end_floats, Floats);
in_one!(
    /// `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel<false, *, *, false>` (:1075): takes the sums in bf16 that
    /// came in one piece, in four waves or in two, by `way`.
    end_quarters, Quarters);

/// The kernels with `$blocks` blocks for each row, in which a thread has eight columns. The last of them to come adds
/// up the squares, and the others wait for it.
macro_rules! in_blocks {
    ([$($how:tt)*] $early:literal, $name:ident, $from:ident, $threads:tt x $blocks:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $($how)*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 4)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                state.len() == 1, before.len() == 2560 * scales.len(), post.len() == 4 * scales.len(),
                matrix.len() == 16 * scales.len(), premix.len() == 4 * scales.len(), norm.len() == 640,
                after.len() == 2560 * scales.len(), codes.len() == 640 * scales.len(),
                shifts.len() == 160 * scales.len(), meeting.len() == 1, scales.len() <= 96, $blocks <= grid.x,
                scales.len() <= grid.y,
            ))]
            pub fn $name(
                state: &[State], slab: &[Word<u8>], before: &[u128], post: &[f32], matrix: &[f32], premix: &[f32],
                norm: &[u128], mut after: DisjointSlice<u128, Grid>, mut scales: DisjointSlice<f32, Grid>,
                mut x: DisjointSlice<u128, Grid>, mut codes: DisjointSlice<u64, Grid>,
                mut shifts: DisjointSlice<u8, Grid>, meeting: &[Meeting], way: u32, epsilon: f32,
            ) {
                const EARLY: bool = $early;
                static mut TURN: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut INVERSE: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (part, row, rows) =
                    (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize, scales.len());
                if part >= $blocks || row >= rows {
                    wait_if_early(EARLY);
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let at = part * $threads + thread;
                // The norm's weights never change, so that they needn't wait.
                let norm = norm[at];
                wait_if_early(EARLY);
                if state[0].failed.get() != 0 {
                    return;
                }
                let Some(from) = $from::find(&state[0], slab, rows, way) else { return };
                let meeting = &meeting[0];
                let turn = &meeting.turn[row];
                if thread == 0 {
                    unsafe { TURN[0] = turn.load(Acquire) };
                }
                let by = unsafe {
                    let (matrix, post) = (&matrix[row * 16..row * 16 + 16], &post[row * 4..row * 4 + 4]);
                    weights_of(matrix.as_ptr(), post.as_ptr(), 0)
                };
                let premix = [premix[row * 4], premix[row * 4 + 1], premix[row * 4 + 2], premix[row * 4 + 3]];
                let word = row * (4 * STREAM) + at;
                let old = four_streams!(before, word);
                let (new, values, all, mixed) = step(false, by, premix, old, from.eight(row, at));
                put_streams!(after, word, new);
                let (all, mixed) = add_warp(all, mixed);
                if thread % 32 == 0 {
                    meeting.all[row][at / 32].set(all);
                    meeting.mixed[row][at / 32].set(mixed);
                }
                thread::sync_threads();
                let mut last = false;
                if thread == 0 {
                    fence::threadfence();
                    let now = unsafe { TURN[0] };
                    last = last_of(&meeting.arrived[row], $blocks);
                    if last {
                        let by = inverse!(twenty!(&meeting.mixed[row]), 5120.0, epsilon);
                        meeting.inverse[row].set(by);
                        unsafe { INVERSE[0] = by };
                        turn.store(now.wrapping_add(1), Release);
                    } else {
                        while turn.load(Acquire) == now {
                            sleep(16);
                        }
                        unsafe { INVERSE[0] = crate::tools::load_cg(&raw const meeting.inverse[row] as *const f32) };
                    }
                }
                thread::sync_threads();
                start_next_kernel(EARLY);
                if last {
                    put!(scales, row, inverse!(twenty!(&meeting.all[row]), 20480.0, epsilon));
                }
                keep_eight!(values, norm, unsafe { INVERSE[0] }, row, at, x, codes, shifts);
            }
        }
    };
}
kernels!(
    in_blocks:
    /// `ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<*, 10, *>` (:889): `end_floats` for up to twelve rows.
    end_floats_in_10 / end_floats_in_10_early, Floats, 64 x 10);
kernels!(
    in_blocks:
    /// `ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<*, 5, *>` (:889): `end_floats` for 13 to 28 rows.
    end_floats_in_5 / end_floats_in_5_early, Floats, 128 x 5);
kernels!(
    in_blocks:
    /// `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<*, 10, *, *, false>` (:1239): `end_quarters` for up to
    /// twelve rows.
    end_quarters_in_10 / end_quarters_in_10_early, Quarters, 64 x 10);
kernels!(
    in_blocks:
    /// `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<*, 5, *, *, false>` (:1239): `end_quarters` for 13 to 28
    /// rows.
    end_quarters_in_5 / end_quarters_in_5_early, Quarters, 128 x 5);
kernels!(
    in_blocks:
    /// `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<*, 10, false, true, true>` (:1239): takes two waves,
    /// of which it adds up the second, for up to twelve rows.
    end_striped_in_10 / end_striped_in_10_early, Striped, 64 x 10);
kernels!(
    in_blocks:
    /// `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<*, 5, false, true, true>` (:1239): `end_striped_in_10`
    /// for 13 to 28 rows.
    end_striped_in_5 / end_striped_in_5_early, Striped, 128 x 5);

/// The first warp waits for the peers' floats of a row, and says if they are there. With `waves` they come in four
/// waves of 1280 columns, and it waits for the last one first.
#[inline(always)]
fn wait_for_row(control: &Control, state: &State, waves: bool, spins: u32) -> bool {
    if state.failed.get() != 0 {
        return false;
    }
    let count = HIDDEN as u64;
    if !waves {
        let wait = Wait { seq: 0, spins, decode: false, hints: Hints::none() };
        return wait_for_bytes(control, state, 4 * count, count, 0, wait);
    }
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle(control);
    }
    warp::sync_mask(u32::MAX);
    let seq = state.seq.get();
    let at = state.slot_of(seq);
    let slot = &control.slots[at];
    let ok = if state.has_flags(at, count) {
        let both = state.both_rails(count, at);
        let mut left = 4;
        while left > 0 && wait_for_wave(control, slot, left - 1, seq, both, false, spins) {
            left -= 1;
        }
        left == 0
    } else {
        warp::any_sync(u32::MAX, lane == 0 && control.wait_for_cpu(slot, seq, spins))
    };
    if !ok && lane == 0 {
        state.failed.set(1);
    }
    ok
}

/// The bytes of some words.
#[inline(always)]
fn bytes_of(words: &[u128]) -> &[u8] {
    // SAFETY: it is the same memory, and any bytes will do.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

#[cuda_module]
pub mod end_after_wait {
    use super::*;

    /// `ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, *>` (:1425): `end_floats` for one row, in a block that
    /// waits for the peers itself. Its other warps meanwhile ask for the streams and the norm's weights.
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1, before.len() == 2560, post.len() == 4, matrix.len() == 16,
        premix.len() == 4, norm.len() == 640, after.len() == 2560, scales.len() == 1, codes.len() == 640,
        shifts.len() == 160,
    ))]
    pub fn end_after_wait(
        control: &[Control], state: &[State], slab: &[Word<u8>], before: &[u128], post: &[f32], matrix: &[f32],
        premix: &[f32], norm: &[u128], mut after: DisjointSlice<u128>, mut scales: DisjointSlice<f32>,
        mut x: DisjointSlice<u128>, mut codes: DisjointSlice<u64>, mut shifts: DisjointSlice<u8>, epsilon: f32,
        waves: u32, spins: u32,
    ) {
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        static mut OK: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut BY: SharedArray<f32, 24> = SharedArray::UNINIT;
        let _ = launch;
        wait_for_the_kernel_before();
        let row = thread::blockIdx_x() as usize;
        if row != 0 {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let stop = unsafe { &STOP[0] };
        if thread == 0 {
            stop.store(0, Relaxed);
        }
        share_numbers!(BY, row, thread, matrix, post, premix);
        thread::sync_threads();
        if thread < 32 {
            let ok = wait_for_row(&control[0], &state[0], waves != 0, spins);
            if thread == 0 {
                unsafe { OK[0] = ok as u32 };
                stop.store(1, Release);
            }
        } else if !fetch(bytes_of(before), stop) {
            fetch(bytes_of(norm), stop);
        }
        thread::sync_threads();
        if unsafe { OK[0] } == 0 {
            return;
        }
        let world = world_ranks(control[0].world.load(Relaxed));
        let Some(from) = Floats::find(&state[0], slab, 1, world << 8) else { return };
        finish_row!(
            row, thread, BY, before, norm, after, scales, x, codes, shifts, epsilon, true, |at| from.eight(row, at)
        );
    }
}
