//! The kernels that read what the other ranks sent: sums of the four ranks' floats, and gathered rows. A kernel of
//! `wait` ran before them, or they wait themselves, in one block. The lines are those of ds41-fast's
//! include/ds41_gpu_direct_ring.hpp.
//!
//! The card has written the receive buffers since the last time that a kernel read them, so all loads from there go
//! past the caches. All sums are (rank 0 + rank 1) + (rank 2 + rank 3), so that every rank gets the same bytes.

use crate::arrive::{fetch, wait_for_bytes, wait_for_bytes_multiblock};
use crate::link::{add, narrow};
use crate::span::{Loaded, Sink, Span, Word, first, pick, stride};
use crate::state::{
    Control, Hints, Slab, State, Wait, part_len_world, part_offset_world, peer, peer_world, quarter_of, world_ranks,
};
use cuda_device::atomic::{AtomicOrdering::*, BlockAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, grid, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{HIDDEN, Quad};

/// The ranks' parts of a collective (slots `world..4` alias slot `0` when `world < 4`).
pub type Parts = [Span<u8>; 4];

/// What the ranks sent, with this rank's own part from elsewhere.
#[inline(always)]
fn parts(slab: &[Word<u8>], state: &State, slot: usize, own: Span<u8>) -> Parts {
    let one = |rank: u32| {
        if rank == state.rank.get() { own } else { Slab(slab).at(state.part(slot, rank, 0)).read() }
    };
    [one(0), one(1), one(2), one(3)]
}

/// World-parameterized `parts` for `world in {2, 3, 4}`. Unused slots reuse rank 0's span so they never
/// construct an out-of-bounds slab view.
#[inline(always)]
fn parts_world(slab: &[Word<u8>], state: &State, slot: usize, own: Span<u8>, world: u32) -> Parts {
    let w = world_ranks(world);
    let me = state.rank.get();
    let one = |rank: u32| {
        if rank == me { own } else { Slab(slab).at(state.part_world(slot, rank, 0, w)).read() }
    };
    let p0 = one(0);
    [p0, one(1), if w > 2 { one(2) } else { p0 }, if w > 3 { one(3) } else { p0 }]
}

/// Two pairs of bf16 as floats, by shifts.
#[inline(always)]
fn shift(a: u32, b: u32) -> Quad {
    Quad(a << 16, a & 0xFFFF_0000, b << 16, b & 0xFFFF_0000)
}

/// Whether all parts are at multiples of 16 bytes.
#[inline(always)]
fn whole(from: &Parts) -> bool {
    from[0].aligned(16) && from[1].aligned(16) && from[2].aligned(16) && from[3].aligned(16)
}

/// Whether the first `count` active parts (`1..=4`) are at multiples of 16 bytes.
#[inline(always)]
fn whole_n(from: &Parts, count: usize) -> bool {
    from[0].aligned(16)
        && (count < 2 || from[1].aligned(16))
        && (count < 3 || from[2].aligned(16))
        && (count < 4 || from[3].aligned(16))
}

/// The sums of four floats of each rank. With `PAIRS`, the third part has sums of two ranks, and the last isn't used.
#[inline(always)]
fn four_sums<const PAIRS: bool>(from: &[Span<Quad>; 4], i: usize) -> Quad {
    let (a, b, c) = (from[0].fresh(i), from[1].fresh(i), from[2].fresh(i));
    if PAIRS {
        return add(add(a, b), c);
    }
    let d = from[3].fresh(i);
    add(add(a, b), add(c, d))
}

/// Loads four floats from rank `r`: L1/L2 cached `ld.global` for this GPU's own TX buffer (`r == self_rank`,
/// read-only by the NIC), and `ld.global.cv` for NIC-written remote peer RX buffers (`r != self_rank`).
#[inline(always)]
fn load_quad_rank(from: &[Span<Quad>; 4], r: usize, i: usize, self_rank: u32) -> Quad {
    if r as u32 == self_rank { from[r].get(i) } else { from[r].fresh(i) }
}

/// Scalar counterpart of `load_quad_rank` (0-ULP identical to `fresh` on all ranks).
#[inline(always)]
fn load_f32_rank(from: &[Span<u32>; 4], r: usize, i: usize, self_rank: u32) -> f32 {
    f32::from_bits(if r as u32 == self_rank { from[r].get(i) } else { from[r].fresh(i) })
}

/// World-parameterized canonical FP32 vector sum:
/// - `W = 2`: `rank0 + rank1`
/// - `W = 3`: `(rank0 + rank1) + rank2`
/// - `W = 4`: `(rank0 + rank1) + (rank2 + rank3)`
#[inline(always)]
fn four_sums_world(from: &[Span<Quad>; 4], i: usize, world: u32, self_rank: u32) -> Quad {
    match world_ranks(world) {
        2 => add(load_quad_rank(from, 0, i, self_rank), load_quad_rank(from, 1, i, self_rank)),
        3 => add(
            add(load_quad_rank(from, 0, i, self_rank), load_quad_rank(from, 1, i, self_rank)),
            load_quad_rank(from, 2, i, self_rank),
        ),
        _ => add(
            add(load_quad_rank(from, 0, i, self_rank), load_quad_rank(from, 1, i, self_rank)),
            add(load_quad_rank(from, 2, i, self_rank), load_quad_rank(from, 3, i, self_rank)),
        ),
    }
}

/// The sum of a float of each rank, as `four_sums`.
#[inline(always)]
fn one_sum<const PAIRS: bool>(from: &[Span<u32>; 4], i: usize) -> f32 {
    let one = |k: usize| f32::from_bits(from[k].fresh(i));
    let (a, b, c) = (one(0), one(1), one(2));
    if PAIRS {
        return (a + b) + c;
    }
    let d = one(3);
    (a + b) + (c + d)
}

/// World-parameterized canonical FP32 scalar sum matching `four_sums_world` bit-for-bit.
#[inline(always)]
fn one_sum_world(from: &[Span<u32>; 4], i: usize, world: u32, self_rank: u32) -> f32 {
    match world_ranks(world) {
        2 => load_f32_rank(from, 0, i, self_rank) + load_f32_rank(from, 1, i, self_rank),
        3 => {
            (load_f32_rank(from, 0, i, self_rank) + load_f32_rank(from, 1, i, self_rank))
                + load_f32_rank(from, 2, i, self_rank)
        }
        _ => {
            (load_f32_rank(from, 0, i, self_rank) + load_f32_rank(from, 1, i, self_rank))
                + (load_f32_rank(from, 2, i, self_rank) + load_f32_rank(from, 3, i, self_rank))
        }
    }
}

/// The parts as elements of another size, for which they must be aligned.
#[inline(always)]
fn cast<T>(from: &Parts) -> [Span<T>; 4] {
    [from[0].cast(), from[1].cast(), from[2].cast(), from[3].cast()]
}

/// The sums of the ranks' floats. `ds41_ring_reduce4_f32_ordered_body` (:3891) without its other output.
#[inline(always)]
fn add_ranks(from: &Parts, out: Sink<u32>, first: usize, stride: usize) {
    let n = out.len();
    let mut i = first;
    if whole(from) && out.aligned(16) {
        let (from, to) = (cast(from), out.cast::<Quad>());
        while i < n / 4 {
            to.put(i, four_sums::<false>(&from, i));
            i += stride;
        }
        i = n / 4 * 4 + first;
    }
    let from = cast(from);
    while i < n {
        out.put(i, one_sum::<false>(&from, i).to_bits());
        i += stride;
    }
}

/// World-parameterized FP32 all-reduce reduction for `world in {2, 3, 4}`.
#[inline(always)]
fn add_ranks_world(from: &Parts, out: Sink<u32>, first: usize, stride: usize, world: u32, self_rank: u32) {
    let w = world_ranks(world);
    let n = out.len();
    let mut i = first;
    if whole_n(from, w as usize) && out.aligned(16) {
        let (from, to) = (cast(from), out.cast::<Quad>());
        while i < n / 4 {
            to.put(i, four_sums_world(&from, i, w, self_rank));
            i += stride;
        }
        i = n / 4 * 4 + first;
    }
    let from = cast(from);
    while i < n {
        out.put(i, one_sum_world(&from, i, w, self_rank).to_bits());
        i += stride;
    }
}

/// Where the sums of a rank's quarter go: one after another, or as `columns` of each row from `first` on. If there is a
/// second output, it has the rows from `split` on.
#[derive(Clone, Copy)]
pub struct Rows {
    pub stride: usize,
    pub columns: usize,
    pub first: usize,
    pub split: i32,
}

impl Rows {
    /// Writes `$each` numbers at a time.
    #[inline(always)]
    fn put<T: Copy>(self, i: usize, value: T, each: usize, a: Sink<T>, b: Sink<T>) {
        if self.stride == 0 || self.columns == 0 {
            a.put(i, value);
            return;
        }
        let columns = self.columns / each;
        let (row, column) = (i / columns, i % columns);
        let at = self.first / each + column;
        if b.len() > 0 && row as i32 >= self.split {
            b.put((row - self.split as usize) * (self.stride / each) + at, value);
        } else {
            a.put(row * (self.stride / each) + at, value);
        }
    }
}

/// The sums of the ranks' `count` floats, rounded to bf16. `PAIRS` is as in `four_sums`.
/// `ds41_ring_reduce_rs_f32_to_bf16_direct_body` (:3710).
#[inline(always)]
pub fn add_quarter<const PAIRS: bool>(from: &Parts, count: usize, a: Sink<u16>, b: Sink<u16>, rows: Rows) {
    let split = rows.stride > 0 && rows.columns > 0;
    if whole(from) && a.aligned(8) && b.aligned(8) && count % 4 == 0
        && (!split || (rows.columns | rows.first | rows.stride) % 4 == 0)
    {
        let (from, a, b) = (cast(from), a.cast::<u64>(), b.cast::<u64>());
        deal!(i in 0, count / 4 => { rows.put(i, narrow(four_sums::<PAIRS>(&from, i)), 4, a, b) });
    } else {
        let from = cast(from);
        deal!(i in 0, count => { rows.put(i, convert::f32_to_bf16_rne(one_sum::<PAIRS>(&from, i)), 1, a, b) });
    }
}

/// World-parameterized `add_quarter` for `world in {2, 3, 4}` (using cached self-TX loads).
#[inline(always)]
fn add_quarter_world(
    from: &Parts, count: usize, a: Sink<u16>, b: Sink<u16>, rows: Rows, world: u32, self_rank: u32,
) {
    let w = world_ranks(world);
    let split = rows.stride > 0 && rows.columns > 0;
    if whole_n(from, w as usize)
        && a.aligned(8)
        && b.aligned(8)
        && count % 4 == 0
        && (!split || (rows.columns | rows.first | rows.stride) % 4 == 0)
    {
        let (from, a, b) = (cast(from), a.cast::<u64>(), b.cast::<u64>());
        deal!(i in 0, count / 4 => { rows.put(i, narrow(four_sums_world(&from, i, w, self_rank)), 4, a, b) });
    } else {
        let from = cast(from);
        deal!(i in 0, count => { rows.put(i, convert::f32_to_bf16_rne(one_sum_world(&from, i, w, self_rank)), 1, a, b) });
    }
}

/// Copies `count` elements from each of the first `copies` of four parts to `out`. That of rank `r` goes to `r *
/// apart`. They go 16 bytes at a time where they can, and then byte by byte. bf16 go one by one if the last 16 bytes
/// aren't full.
#[inline(always)]
pub fn gather<T: Loaded>(
    from: &[Span<u8>; 4], ranks: &[u32; 4], copies: usize, out: Sink<T>, count: usize, apart: usize, first: usize,
    stride: usize,
) {
    let each = size_of::<Quad>() / size_of::<T>();
    let mut done = 0;
    if whole(from) && out.aligned(16) && apart % each == 0 && (each == 16 || count % each == 0) {
        let (n, to) = (count / each, out.cast::<Quad>());
        let mut i = first;
        while i < copies * n {
            let (k, at) = (i / n, i % n);
            to.put(pick(ranks, k) as usize * (apart / each) + at, pick(from, k).cast::<Quad>().fresh(at));
            i += stride;
        }
        done = n * each;
    }
    let n = count - done;
    let mut i = first;
    while i < copies * n {
        let (k, at) = (i / n, done + i % n);
        out.put(pick(ranks, k) as usize * apart + at, pick(from, k).cast::<T>().fresh(at));
        i += stride;
    }
}

/// World-parameterized `gather`: checks 16-byte alignment only across the active `0..copies` parts.
#[inline(always)]
pub fn gather_world<T: Loaded>(
    from: &[Span<u8>; 4], ranks: &[u32; 4], copies: usize, out: Sink<T>, count: usize, apart: usize, first: usize,
    stride: usize,
) {
    let each = size_of::<Quad>() / size_of::<T>();
    let mut done = 0;
    if whole_n(from, copies) && out.aligned(16) && apart % each == 0 && (each == 16 || count % each == 0) {
        let (n, to) = (count / each, out.cast::<Quad>());
        let mut i = first;
        while i < copies * n {
            let (k, at) = (i / n, i % n);
            to.put(pick(ranks, k) as usize * (apart / each) + at, pick(from, k).cast::<Quad>().fresh(at));
            i += stride;
        }
        done = n * each;
    }
    let n = count - done;
    let mut i = first;
    while i < copies * n {
        let (k, at) = (i / n, done + i % n);
        out.put(pick(ranks, k) as usize * apart + at, pick(from, k).cast::<T>().fresh(at));
        i += stride;
    }
}

/// The order in which parts are copied: the ranks', or that of the peers and then this rank.
#[inline(always)]
pub fn order(rank: u32, peers_only: bool) -> [u32; 4] {
    if peers_only { [peer(rank, 0), peer(rank, 1), peer(rank, 2), rank] } else { [0, 1, 2, 3] }
}

/// World-parameterized copy order for `world in {2, 3, 4}`.
#[inline(always)]
pub fn order_world(rank: u32, peers_only: bool, world: u32) -> [u32; 4] {
    match world_ranks(world) {
        2 => {
            if peers_only {
                [peer_world(rank, 0, 2), rank, 0, 0]
            } else {
                [0, 1, 0, 0]
            }
        }
        3 => {
            if peers_only {
                [peer_world(rank, 0, 3), peer_world(rank, 1, 3), rank, 0]
            } else {
                [0, 1, 2, 0]
            }
        }
        _ => order(rank, peers_only),
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ring_reduce_rs_f32_to_bf16_kernel` (line 3620): `from` has a quarter of `quarter` floats for each rank.
    /// Adds `count` from `at` on of this rank's to what the other ranks sent, and rounds them to bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, from.len() == 4 * quarter,
    ))]
    pub fn add_quarters(
        state: &[State], slab: &[Word<u8>], from: &[u32], mut out: DisjointSlice<u16>, quarter: u64, at: u64,
        count: u64, lag: u64,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let own = Span::of(from).from((state.rank.get() as u64 * quarter + at) as usize).cast();
        let from = parts(slab, state, slot, own);
        let (out, count) = (Sink::of(&mut out).from(at as usize), count as usize);
        if whole(&from) && out.aligned(16) && count % 4 == 0 {
            let (from, to) = (cast(&from), out.cast::<u64>());
            deal!(i in 0, count / 4 => { to.put(i, narrow(four_sums::<false>(&from, i))) });
        } else {
            let from = cast(&from);
            deal!(i in 0, count => { out.put(i, convert::f32_to_bf16_rne(one_sum::<false>(&from, i))) });
        }
    }

    /// World-parameterized `add_quarters` for `world in {2, 3, 4}`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn add_quarters_world(
        state: &[State], slab: &[Word<u8>], from: &[u32], mut out: DisjointSlice<u16>, part: u64, at: u64,
        count: u64, lag: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let w = world_ranks(world);
        let me = state.rank.get();
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let own = Span::of(from).from((me as u64 * part + at) as usize).cast();
        let from = parts_world(slab, state, slot, own, w);
        let (out, count) = (Sink::of(&mut out).from(at as usize), count as usize);
        if whole_n(&from, w as usize) && out.aligned(16) && count % 4 == 0 {
            let (from, to) = (cast(&from), out.cast::<u64>());
            deal!(i in 0, count / 4 => { to.put(i, narrow(four_sums_world(&from, i, w, me))) });
        } else {
            let from = cast(&from);
            deal!(i in 0, count => { out.put(i, convert::f32_to_bf16_rne(one_sum_world(&from, i, w, me))) });
        }
    }

    /// `ds41_ring_reduce_rs_f32_to_bf16_direct_kernel` (line 3813): adds this rank's quarter, `own`, to what the other
    /// ranks sent, and rounds the sums to bf16. They go to `out` one after another or, with a `row_stride`, as
    /// `columns` of each row from `column` on. If there is an `out_b`, it gets the rows from `split` on.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn add_quarter_to_rows(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        row_stride: u32, columns: u32, column: u32, split: i32, lag: u64,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
            let from = parts(slab, state, slot, Span::of(own).cast());
            let rows = Rows { stride: row_stride as usize, columns: columns as usize, first: column as usize, split };
            add_quarter::<false>(&from, own.len(), Sink::of(&mut out), Sink::of(&mut out_b), rows);
        }
    }

    /// World-parameterized `add_quarter_to_rows` for `world in {2, 3, 4}` (`DS41_W2_DECOUPLED_TX`).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn add_quarter_to_rows_world(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        row_stride: u32, columns: u32, column: u32, split: i32, lag: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let w = world_ranks(world);
            let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
            let from = parts_world(slab, state, slot, Span::of(own).cast(), w);
            let rows = Rows { stride: row_stride as usize, columns: columns as usize, first: column as usize, split };
            add_quarter_world(&from, own.len(), Sink::of(&mut out), Sink::of(&mut out_b), rows, w, state.rank.get());
        }
    }

    /// `ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel` (line 3862): `add_quarter_to_rows` for a band of a prefill
    /// that `wait_for_band` waited for.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1, band < 8))]
    pub fn add_quarter_to_rows_of_band(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        row_stride: u32, columns: u32, column: u32, split: i32, band: u32,
    ) {
        let _ = launch;
        let (state, band) = (&state[0], band as usize);
        if state.band_received[band].get() != 0 {
            let slot = state.slot_of(state.band_seq[band].get());
            let from = parts(slab, state, slot, Span::of(own).cast());
            let rows = Rows { stride: row_stride as usize, columns: columns as usize, first: column as usize, split };
            add_quarter::<false>(&from, own.len(), Sink::of(&mut out), Sink::of(&mut out_b), rows);
        }
    }

    /// World-parameterized `add_quarter_to_rows_of_band` for `world in {2, 3, 4}` (`DS41_W2_DECOUPLED_TX`).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, band < 8, 2 <= world, world <= 4,
    ))]
    pub fn add_quarter_to_rows_of_band_world(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        row_stride: u32, columns: u32, column: u32, split: i32, band: u32, world: u32,
    ) {
        let _ = launch;
        let (state, band) = (&state[0], band as usize);
        if state.band_received[band].get() != 0 {
            let w = world_ranks(world);
            let slot = state.slot_of(state.band_seq[band].get());
            let from = parts_world(slab, state, slot, Span::of(own).cast(), w);
            let rows = Rows { stride: row_stride as usize, columns: columns as usize, first: column as usize, split };
            add_quarter_world(&from, own.len(), Sink::of(&mut out), Sink::of(&mut out_b), rows, w, state.rank.get());
        }
    }

    /// `ds41_ring_reduce4_f32_vec_kernel` (line 4067): the sums of the floats that all ranks sent.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn add_floats_of_ranks(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u32>) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get());
            let own = Slab(slab).at(state.send[slot].get()).read();
            add_ranks(&parts(slab, state, slot, own), Sink::of(&mut out), first(), stride());
        }
    }

    /// World-parameterized `add_floats_of_ranks` for `world in {2, 3, 4}` (supports `lag` for 2-in-flight pipelining):
    /// `W=2`: `r0 + r1`, `W=3`: `(r0 + r1) + r2`, `W=4`: `(r0 + r1) + (r2 + r3)`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn add_floats_of_ranks_world(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u32>, lag: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
            let own = Slab(slab).at(state.send[slot].get()).read();
            add_ranks_world(
                &parts_world(slab, state, slot, own, world),
                Sink::of(&mut out),
                first(),
                stride(),
                world,
                state.rank.get(),
            );
        }
    }

    /// `ds41_ring_wait_and_reduce4_f32_1cta_kernel` (line 4107): `add_floats_of_ranks` in one block, which waits for
    /// the data itself. All warps but the first meanwhile ask for the weights `first` and `second`, if there are any.
    /// Reads `control.world` so TP2 (`r0 + r1`), TP3 (`(r0 + r1) + r2`), and TP4 (`(r0 + r1) + (r2 + r3)`) share it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_and_add_floats(
        control: &[Control], state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u32>, first: &[u8],
        second: &[u8], spins: u32,
    ) {
        static mut PARTS: SharedArray<u64, 4> = SharedArray::UNINIT;
        static mut WORLD: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x() as usize;
        let stop = unsafe { &STOP[0] };
        let fetches = first.len() + second.len() > 0;
        if fetches {
            if me == 0 {
                stop.store(0, Relaxed);
            }
            thread::sync_threads();
        }
        if me < 32 {
            let n = out.len() as u64;
            let wait = Wait { seq: 0, spins, decode: true, hints: Hints::none() };
            let ok = state.failed.get() == 0 && wait_for_bytes(control, state, 4 * n, n, 0, wait);
            if me == 0 {
                let slot = state.slot_of(state.seq.get());
                let world = world_ranks(control.world.load(Relaxed));
                let send = state.send[slot].get();
                let p0 = if ok { state.part_world(slot, 0, send, world) } else { 0 };
                let part = |rank: u32| {
                    if ok && rank < world { state.part_world(slot, rank, send, world) } else { p0 }
                };
                unsafe {
                    (PARTS[0], PARTS[1], PARTS[2], PARTS[3]) = (p0, part(1), part(2), part(3));
                    WORLD[0] = world | (state.rank.get() << 8);
                }
                if fetches {
                    stop.store(1, Release);
                }
            }
        } else if fetches && !fetch(first, stop) {
            fetch(second, stop);
        }
        thread::sync_threads();
        let (at, packed) = unsafe { ([PARTS[0], PARTS[1], PARTS[2], PARTS[3]], WORLD[0]) };
        let (world, self_rank) = (packed & 0xFF, packed >> 8);
        if at[0] != 0 {
            let one = |k: usize| Slab(slab).at(at[k]).read();
            add_ranks_world(&[one(0), one(1), one(2), one(3)], Sink::of(&mut out), me, 512, world, self_rank);
        }
    }

    /// `ds41_ring_unpack_bf16ag_vec_kernel` (line 4389): each rank has the sums of its quarter of the floats, as bf16.
    /// Turns all of them into floats. This rank's own are in the auxiliary buffer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn widen_quarters(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u32>) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get());
        let own = state.aux[slot].get();
        let (n, out) = (out.len(), Sink::of(&mut out));
        if n % HIDDEN == 0 && matches!(n / HIDDEN, 1..=8) && out.aligned(16) && stride() >= n / 8 {
            // A small sum: each thread has 8 numbers at most, of any quarter.
            let i = first();
            if i >= n / 8 {
                return;
            }
            let each = n / 32;
            let quarter = if i < 2 * each { (i >= each) as usize } else { 2 + (i >= 3 * each) as usize };
            let from = Slab(slab).at(state.part(slot, quarter as u32, own)).read();
            let at = i - quarter * each;
            if from.aligned(16) {
                let it = from.cast::<Quad>().fresh(at);
                let out = out.cast::<Quad>();
                out.put(2 * i, shift(it.0, it.1));
                out.put(2 * i + 1, shift(it.2, it.3));
            } else {
                let from = from.cast::<u16>();
                let mut k = 0;
                while k < 8 {
                    out.put(8 * i + k, (from.fresh(8 * at + k) as u32) << 16);
                    k += 1;
                }
            }
            return;
        }
        let mut rank = 0;
        while rank < 4 {
            let count = quarter_of(n as u64, rank) as usize;
            let out = out.from(rank as usize * quarter_of(n as u64, 0) as usize);
            let from = Slab(slab).at(state.part(slot, rank, own)).read();
            let mut done = 0;
            if count > 0 && from.aligned(16) && out.aligned(16) {
                let (from, to) = (from.cast::<Quad>(), out.cast::<Quad>());
                deal!(i in 0, count / 8 => {
                    let it = from.fresh(i);
                    to.put(2 * i, shift(it.0, it.1));
                    to.put(2 * i + 1, shift(it.2, it.3));
                });
                done = count / 8 * 8;
            }
            let from = from.cast::<u16>();
            deal!(i in done, count => { out.put(i, (from.fresh(i) as u32) << 16) });
            rank += 1;
        }
    }

    /// World-parameterized `widen_quarters` for `world in {2, 3, 4}` (supports `lag` for 2-in-flight pipelining):
    /// widens each rank's bf16 RS+AG partition (halves for W=2, thirds for W=3, quarters for W=4) into `out`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn widen_parts_world(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u32>, lag: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let w = world_ranks(world);
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let own = state.aux[slot].get();
        let (n, out) = (out.len(), Sink::of(&mut out));
        let mut rank = 0;
        while rank < w {
            let count = part_len_world(n as u64, rank, w) as usize;
            let out = out.from(part_offset_world(n as u64, rank, w) as usize);
            let from = Slab(slab).at(state.part_world(slot, rank, own, w)).read();
            let mut done = 0;
            if count > 0 && from.aligned(16) && out.aligned(16) {
                let (from, to) = (from.cast::<Quad>(), out.cast::<Quad>());
                deal!(i in 0, count / 8 => {
                    let it = from.fresh(i);
                    to.put(2 * i, shift(it.0, it.1));
                    to.put(2 * i + 1, shift(it.2, it.3));
                });
                done = count / 8 * 8;
            }
            let from = from.cast::<u16>();
            deal!(i in done, count => { out.put(i, (from.fresh(i) as u32) << 16) });
            rank += 1;
        }
    }

    /// `ds41_ring_unpack_allgather_bf16_vec_kernel` (line 4731) for one row: puts the ranks' `count` bf16 into `out`,
    /// each rank's `apart` from those before.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn gather_bf16(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u16>, count: u64, apart: u64) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get());
            let from = parts(slab, state, slot, Slab(slab).at(state.send[slot].get()).read());
            let out = Sink::of(&mut out);
            gather(&from, &order(0, false), 4, out, count as usize, apart as usize, first(), stride());
        }
    }

    /// World-parameterized `gather_bf16` for `world in {2, 3, 4}`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn gather_bf16_world(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u16>, count: u64, apart: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let w = world_ranks(world);
            let slot = state.slot_of(state.seq.get());
            let from = parts_world(slab, state, slot, Slab(slab).at(state.send[slot].get()).read(), w);
            let out = Sink::of(&mut out);
            gather_world(
                &from,
                &order_world(0, false, w),
                w as usize,
                out,
                count as usize,
                apart as usize,
                first(),
                stride(),
            );
        }
    }

    /// `ds41_ring_unpack_allgather_bytes_kernel` (line 5083): puts the ranks' `count` bytes into `out` from `at` on,
    /// each rank's `apart` from those before. With `peers_only`, this rank's own are there already.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn gather_bytes(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u8>, count: u64, apart: u64, at: u64, lag: u64,
        peers_only: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
            let ranks = order(state.rank.get(), peers_only != 0);
            let own = state.send[slot].get();
            let one = |k: usize| Slab(slab).at(state.part(slot, ranks[k], own)).read();
            let copies = if peers_only != 0 { 3 } else { 4 };
            let out = Sink::of(&mut out).from(at as usize);
            let from = [one(0), one(1), one(2), one(3)];
            gather(&from, &ranks, copies, out, count as usize, apart as usize, first(), stride());
        }
    }

    /// World-parameterized `gather_bytes` for `world in {2, 3, 4}`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn gather_bytes_world(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u8>, count: u64, apart: u64, at: u64, lag: u64,
        peers_only: u32, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let w = world_ranks(world);
            let peers_only = peers_only != 0;
            let copies = if peers_only { w - 1 } else { w } as usize;
            let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
            let ranks = order_world(state.rank.get(), peers_only, w);
            let own = state.send[slot].get();
            let p0 = Slab(slab).at(state.part_world(slot, ranks[0], own, w)).read();
            let one = |k: usize| {
                if k < copies { Slab(slab).at(state.part_world(slot, ranks[k], own, w)).read() } else { p0 }
            };
            let out = Sink::of(&mut out).from(at as usize);
            let from = [p0, one(1), one(2), one(3)];
            gather_world(&from, &ranks, copies, out, count as usize, apart as usize, first(), stride());
        }
    }

    /// `ds41_ring_unpack_allgather_bytes_wide_kernel` (line 4953): `gather_bytes` for whole groups of 16 bytes,
    /// `count`, `apart` and `at` of them, and for the peers from `from` to before `to`, where the fourth is this rank.
    /// Each thread moves eight groups at a time, so that many loads are under way at once.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1, to <= 4))]
    pub fn gather_bytes_wide(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<Quad>, count: u64, apart: u64, at: u64, lag: u64,
        from: u32, to: u32,
    ) {
        let _ = launch;
        let (state, out) = (&state[0], Sink::of(&mut out).from(at as usize));
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get();
        let mut k = from;
        while k < to {
            let rank = if k < 3 { peer(me, k) } else { me };
            let from = Slab(slab).at(state.part(slot, rank, state.send[slot].get())).read().cast::<Quad>();
            let out = out.from((rank as u64 * apart) as usize);
            copy_eight!(count as usize, i => from.fresh(i), it => out.put(i, it));
            k += 1;
        }
    }

    /// World-parameterized `gather_bytes_wide` for `world in {2, 3, 4}` (`from..to`, where `world - 1` is `me`).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, to <= world, 2 <= world, world <= 4,
    ))]
    pub fn gather_bytes_wide_world(
        state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<Quad>, count: u64, apart: u64, at: u64, lag: u64,
        from: u32, to: u32, world: u32,
    ) {
        let _ = launch;
        let (state, out) = (&state[0], Sink::of(&mut out).from(at as usize));
        if state.failed.get() != 0 {
            return;
        }
        let w = world_ranks(world);
        let peers = w - 1;
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get();
        let mut k = from;
        while k < to {
            let rank = if k < peers { peer_world(me, k, w) } else { me };
            let from = Slab(slab).at(state.part_world(slot, rank, state.send[slot].get(), w)).read().cast::<Quad>();
            let out = out.from((rank as u64 * apart) as usize);
            copy_eight!(count as usize, i => from.fresh(i), it => out.put(i, it));
            k += 1;
        }
    }

    /// `ds41_ring_unpack_bcast_root0_bytes_kernel` (line 5194): puts what the first rank sent into `out`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn take_from_first(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u8>) {
        let _ = launch;
        let state = &state[0];
        let rank = state.rank.get();
        if state.failed.get() != 0 || rank == 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get());
        let from = Slab(slab).at(state.part(slot, 0, 0)).read();
        let (n, out) = (out.len(), Sink::of(&mut out));
        let mut done = 0;
        if from.aligned(16) && out.aligned(16) {
            let (from, to) = (from.cast::<Quad>(), out.cast::<Quad>());
            deal!(i in 0, n / 16 => { to.put(i, from.fresh(i)) });
            done = n / 16 * 16;
        }
        deal!(i in done, n => { out.put(i, from.fresh(i)) });
    }

    /// World-parameterized `take_from_first` for `world in {2, 3, 4}`: copies what rank 0 sent into `out`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn take_from_first_world(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<u8>, world: u32) {
        let _ = launch;
        let state = &state[0];
        let rank = state.rank.get();
        if state.failed.get() != 0 || rank == 0 {
            return;
        }
        let w = world_ranks(world);
        let slot = state.slot_of(state.seq.get());
        let from = Slab(slab).at(state.part_world(slot, 0, 0, w)).read();
        let (n, out) = (out.len(), Sink::of(&mut out));
        let mut done = 0;
        if from.aligned(16) && out.aligned(16) {
            let (from, to) = (from.cast::<Quad>(), out.cast::<Quad>());
            deal!(i in 0, n / 16 => { to.put(i, from.fresh(i)) });
            done = n / 16 * 16;
        }
        deal!(i in done, n => { out.put(i, from.fresh(i)) });
    }
}

/// Waits for what the ranks gather, and puts their `count` elements into `out`, each rank's `apart` from those before,
/// in one block. With `peers_only`, this rank's own are there already.
macro_rules! wait_and_gather {
    ($(#[$doc:meta])* $name:ident, $of:ty, $threads:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                control.len() == 1, state.len() == 1,
            ))]
            pub fn $name(
                control: &[Control], state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<$of>, count: u64,
                apart: u64, peers_only: u32, spins: u32,
            ) {
                static mut PARTS: SharedArray<u64, 4> = SharedArray::UNINIT;
                static mut RANK: SharedArray<u32, 1> = SharedArray::UNINIT;
                static mut WORLD: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (control, state) = (&control[0], &state[0]);
                let me = thread::threadIdx_x() as usize;
                let peers_only = peers_only != 0;
                if me < 32 {
                    let bytes = size_of::<$of>() as u64 * count;
                    let wait = Wait { seq: 0, spins, decode: false, hints: Hints::none() };
                    let ok = state.failed.get() == 0 && wait_for_bytes(control, state, bytes, count, 0, wait);
                    if me == 0 {
                        let slot = state.slot_of(state.seq.get());
                        let rank = state.rank.get();
                        let world = world_ranks(control.world.load(Relaxed));
                        let copies = if peers_only { world - 1 } else { world } as usize;
                        let ranks = order_world(rank, peers_only, world);
                        let send = state.send[slot].get();
                        let p0 = if ok { state.part_world(slot, ranks[0], send, world) } else { 0 };
                        let part = |k: usize| {
                            if ok && k < copies { state.part_world(slot, ranks[k], send, world) } else { p0 }
                        };
                        unsafe {
                            (PARTS[0], PARTS[1], PARTS[2], PARTS[3]) = (p0, part(1), part(2), part(3));
                            RANK[0] = rank;
                            WORLD[0] = world;
                        }
                    }
                }
                thread::sync_threads();
                let (at, rank, world) = unsafe { ([PARTS[0], PARTS[1], PARTS[2], PARTS[3]], RANK[0], WORLD[0]) };
                if at[0] != 0 {
                    let one = |k: usize| Slab(slab).at(at[k]).read();
                    let from = [one(0), one(1), one(2), one(3)];
                    let copies = if peers_only { world - 1 } else { world } as usize;
                    let (out, ranks) = (Sink::of(&mut out), order_world(rank, peers_only, world));
                    gather_world(&from, &ranks, copies, out, count as usize, apart as usize, me, $threads);
                }
            }
        }
    };
}
wait_and_gather!(
    /// `ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel` (line 4768) for one row, always with this rank's own.
    wait_and_gather_bf16_512, u16, 512);
wait_and_gather!(
    /// `ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel` (line 5321).
    wait_and_gather_bytes_32, u8, 32);
wait_and_gather!(
    /// `ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel` (line 5321), for more than 512 bytes.
    wait_and_gather_bytes_256, u8, 256);
wait_and_gather!(
    /// `ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel` (line 5321), for more than 4096 bytes.
    wait_and_gather_bytes_512, u8, 512);

/// Fused single-CTA TP2 decode collective + residual-add + RMSNorm (`W = 2`, `PEERS = 1`) with PDL early-launch:
/// - Warp 0 polls peer arrival flags (`lane < 2` dual-rail or `lane < 4` quad-rail); Warps 1..15 prefetch L2 weights.
/// - Immediately after peer-arrival Acquire (`ok == true`), triggers PDL dependents so the next projection/GEMM
///   overlaps its prologue with this epilogue.
/// - Loads own TX via L1-cached `ld.global` and peer RX via `ld.global.cv`, sums canonical `rank0 + rank1`,
///   adds `residual` in FP32 (caching 10 elements/thread in registers for `HIDDEN = 5120`), computes canonical
///   16-warp `f64` sum-of-squares RMSNorm, and writes `normed` (BF16) with zero intermediate HBM round-trips.
#[cuda_module]
pub mod wait_and_add_residual_rmsnorm_tp2 {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), requires = (
        control.len() == 1,
        state.len() == 1,
        residual.len() == 5120,
        gamma.len() == 5120,
        normed.len() == 5120,
    ))]
    pub fn wait_and_add_residual_rmsnorm_tp2(
        control: &[Control], state: &[State], slab: &[Word<u8>], mut residual: DisjointSlice<f32>, gamma: &[u16],
        mut normed: DisjointSlice<u16>, first: &[u8], second: &[u8], epsilon: f32, spins: u32,
    ) {
        static mut PARTS: SharedArray<u64, 2> = SharedArray::UNINIT;
        static mut SELF_RANK: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut WARP_SQ: SharedArray<f64, 16> = SharedArray::UNINIT;
        static mut INV_RMS: SharedArray<f32, 1> = SharedArray::UNINIT;
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x() as usize;
        let stop = unsafe { &STOP[0] };
        let fetches = first.len() + second.len() > 0;
        if fetches {
            if me == 0 {
                stop.store(0, Relaxed);
            }
            thread::sync_threads();
        }
        if me < 32 {
            // SAFETY: it only waits, until the kernel before has ended and all it wrote can be seen.
            unsafe { grid::dependency::wait() };
            let wait = Wait { seq: 0, spins, decode: false, hints: Hints::none() };
            let ok = state.failed.get() == 0 && wait_for_bytes(control, state, 4 * HIDDEN as u64, HIDDEN as u64, 0, wait);
            if me == 0 {
                let slot = state.slot_of(state.seq.get());
                let send = state.send[slot].get();
                let p0 = if ok { state.part_world(slot, 0, send, 2) } else { 0 };
                let p1 = if ok { state.part_world(slot, 1, send, 2) } else { 0 };
                unsafe {
                    PARTS[0] = p0;
                    PARTS[1] = p1;
                    SELF_RANK[0] = state.rank.get();
                }
                if fetches {
                    stop.store(1, Release);
                }
                if ok {
                    // SAFETY: all peer arrival flags have reached `seq` with Acquire ordering; any dependent
                    // kernel executes `griddepcontrol.wait` before reading `residual` or `normed`.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        } else if fetches && !fetch(first, stop) {
            fetch(second, stop);
        }
        thread::sync_threads();
        // SAFETY: as above, for the threads that asked for the weights meanwhile.
        unsafe { grid::dependency::wait() };
        let (p0, p1, self_rank) = unsafe { (PARTS[0], PARTS[1], SELF_RANK[0]) };
        if p0 == 0 {
            return;
        }
        let r0 = Slab(slab).at(p0).read().cast::<u32>();
        let r1 = Slab(slab).at(p1).read().cast::<u32>();
        let res = Sink::of(&mut residual);
        let gam = Span::of(gamma);
        let out = Sink::of(&mut normed);

        let mut sq = 0.0f64;
        let mut reg = [0.0f32; HIDDEN / 512];
        let mut step = 0usize;
        while step < HIDDEN / 512 {
            let i = step * 512 + me;
            let a = f32::from_bits(if self_rank == 0 { r0.get(i) } else { r0.fresh(i) });
            let b = f32::from_bits(if self_rank == 1 { r1.get(i) } else { r1.fresh(i) });
            let updated = res.get(i) + (a + b);
            res.put(i, updated);
            reg[step] = updated;
            sq += (updated as f64) * (updated as f64);
            step += 1;
        }

        // Canonical warp reduction -> canonical 16-warp reduction (bit-identical across ranks 0 and 1).
        sq += warp::shuffle_xor_f64(sq, 16);
        sq += warp::shuffle_xor_f64(sq, 8);
        sq += warp::shuffle_xor_f64(sq, 4);
        sq += warp::shuffle_xor_f64(sq, 2);
        sq += warp::shuffle_xor_f64(sq, 1);
        if me % 32 == 0 {
            unsafe { WARP_SQ[me / 32] = sq };
        }
        thread::sync_threads();
        if me == 0 {
            let mut total = 0.0f64;
            let mut w = 0usize;
            while w < 16 {
                total += unsafe { WARP_SQ[w] };
                w += 1;
            }
            unsafe {
                INV_RMS[0] = (1.0 / (total / (HIDDEN as f64) + epsilon as f64).sqrt()) as f32;
            }
        }
        thread::sync_threads();
        let inv = unsafe { INV_RMS[0] };
        let mut step = 0usize;
        while step < HIDDEN / 512 {
            let i = step * 512 + me;
            let y = convert::bf16_to_f32(gam.get(i)) * (reg[step] * inv);
            out.put(i, convert::f32_to_bf16_rne(y));
            step += 1;
        }
    }
}

/// Multi-row (`grid.x = m` in `1..=8`) fused TP2 speculative-decode collective + residual-add + RMSNorm
/// (`W = 2`, `PEERS = 1`) with PDL early-launch:
/// - Each CTA `r = blockIdx_x` (`0..m`) waits on peer arrival flags via multi-CTA-safe `wait_for_bytes_multiblock`
///   (atomic fault check/record, dual-rail `lane < 2` or quad-rail `lane < 4`), with CTA 0 prefetching L2 hints.
/// - Immediately after peer-arrival Acquire (`ok == true`), each CTA calls `trigger_dependents()` for PDL overlap.
/// - CTA `r` reads row `r` (`row_base = r * 5120`) using L1-cached self-TX (`get`) + NIC-fresh peer-RX (`fresh`),
///   computes canonical `residual[r] + (rank0[r] + rank1[r])` (10 FP32 regs/thread), runs canonical 16-warp `f64`
///   sum-of-squares RMSNorm (bit-identical to single-row `wait_and_add_residual_rmsnorm_tp2`), and writes `normed[r]`.
#[cuda_module]
pub mod wait_and_add_residual_rmsnorm_tp2_rows {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(512)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), requires = (
        control.len() == 1,
        state.len() == 1,
        1 <= grid.x,
        grid.x <= 8,
        residual.len() == 5120 * grid.x,
        gamma.len() == 5120,
        normed.len() == 5120 * grid.x,
    ))]
    pub fn wait_and_add_residual_rmsnorm_tp2_rows(
        control: &[Control], state: &[State], slab: &[Word<u8>], mut residual: DisjointSlice<f32>, gamma: &[u16],
        mut normed: DisjointSlice<u16>, first: &[u8], second: &[u8], epsilon: f32, spins: u32,
    ) {
        static mut PARTS: SharedArray<u64, 2> = SharedArray::UNINIT;
        static mut SELF_RANK: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut WARP_SQ: SharedArray<f64, 16> = SharedArray::UNINIT;
        static mut INV_RMS: SharedArray<f32, 1> = SharedArray::UNINIT;
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let row = thread::blockIdx_x();
        let rows = thread::gridDim_x();
        let me = thread::threadIdx_x() as usize;
        let stop = unsafe { &STOP[0] };
        let fetches = row == 0 && first.len() + second.len() > 0;
        if fetches {
            if me == 0 {
                stop.store(0, Relaxed);
            }
            thread::sync_threads();
        }
        if me < 32 {
            // SAFETY: it only waits, until the kernel before has ended and all it wrote can be seen.
            unsafe { grid::dependency::wait() };
            let total_elems = (rows as u64) * (HIDDEN as u64);
            let ok = wait_for_bytes_multiblock(control, state, 4 * total_elems, total_elems, spins, row);
            if me == 0 {
                let slot = state.slot_of(state.seq.get());
                let send = state.send[slot].get();
                let p0 = if ok { state.part_world(slot, 0, send, 2) } else { 0 };
                let p1 = if ok { state.part_world(slot, 1, send, 2) } else { 0 };
                unsafe {
                    PARTS[0] = p0;
                    PARTS[1] = p1;
                    SELF_RANK[0] = state.rank.get();
                }
                if fetches {
                    stop.store(1, Release);
                }
                if ok {
                    // SAFETY: all peer arrival flags have reached `seq` with Acquire ordering; dependent
                    // kernels execute `griddepcontrol.wait` before reading `residual` or `normed`.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        } else if fetches && !fetch(first, stop) {
            fetch(second, stop);
        }
        thread::sync_threads();
        // SAFETY: as above, for the threads that asked for the weights meanwhile.
        unsafe { grid::dependency::wait() };
        let (p0, p1, self_rank) = unsafe { (PARTS[0], PARTS[1], SELF_RANK[0]) };
        if p0 == 0 {
            return;
        }
        let r0 = Slab(slab).at(p0).read().cast::<u32>();
        let r1 = Slab(slab).at(p1).read().cast::<u32>();
        let res = Sink::of(&mut residual);
        let gam = Span::of(gamma);
        let out = Sink::of(&mut normed);
        let row_base = (row as usize) * HIDDEN;

        let mut sq = 0.0f64;
        let mut reg = [0.0f32; HIDDEN / 512];
        let mut step = 0usize;
        while step < HIDDEN / 512 {
            let col = step * 512 + me;
            let i = row_base + col;
            let a = f32::from_bits(if self_rank == 0 { r0.get(i) } else { r0.fresh(i) });
            let b = f32::from_bits(if self_rank == 1 { r1.get(i) } else { r1.fresh(i) });
            let updated = res.get(i) + (a + b);
            res.put(i, updated);
            reg[step] = updated;
            sq += (updated as f64) * (updated as f64);
            step += 1;
        }

        // Canonical warp reduction -> canonical 16-warp reduction (bit-identical across ranks 0 and 1).
        sq += warp::shuffle_xor_f64(sq, 16);
        sq += warp::shuffle_xor_f64(sq, 8);
        sq += warp::shuffle_xor_f64(sq, 4);
        sq += warp::shuffle_xor_f64(sq, 2);
        sq += warp::shuffle_xor_f64(sq, 1);
        if me % 32 == 0 {
            unsafe { WARP_SQ[me / 32] = sq };
        }
        thread::sync_threads();
        if me == 0 {
            let mut total = 0.0f64;
            let mut w = 0usize;
            while w < 16 {
                total += unsafe { WARP_SQ[w] };
                w += 1;
            }
            unsafe {
                INV_RMS[0] = (1.0 / (total / (HIDDEN as f64) + epsilon as f64).sqrt()) as f32;
            }
        }
        thread::sync_threads();
        let inv = unsafe { INV_RMS[0] };
        let mut step = 0usize;
        while step < HIDDEN / 512 {
            let col = step * 512 + me;
            let i = row_base + col;
            let y = convert::bf16_to_f32(gam.get(col)) * (reg[step] * inv);
            out.put(i, convert::f32_to_bf16_rne(y));
            step += 1;
        }
    }
}
