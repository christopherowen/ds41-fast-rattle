//! Small sums go over the ring in waves, each with some of the columns, so that the network card starts with the first
//! while the GPU still computes the others. The kernels here read what `wait_for_four_waves` and `wait_for_two_waves`
//! waited for. The lines are those of ds41-fast's include/ds41_wormhole_roce.cuh.

use crate::link::{add, narrow, widen};
use crate::span::{Sink, Span, Word, pick};
use crate::state::{STRIPE, Slab, State, op};
use cuda_device::{
    DisjointSlice, cuda_module, grid, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
    thread,
};
use ds41_common::{Grid, HIDDEN, Quad};

/// The numbers before `$n` that this thread has among those of the wave's blocks.
macro_rules! deal_wave {
    ($i:ident in $n:expr => $body:block) => {{
        let threads = thread::blockDim_x() as usize;
        let mut $i = thread::blockIdx_x() as usize * threads + thread::threadIdx_x() as usize;
        while $i < $n {
            $body
            $i += thread::gridDim_x() as usize * threads;
        }
    }};
}

/// The parts of the ranks in a slot, with this rank's own from `own`.
#[inline(always)]
fn parts(slab: &[Word<u8>], state: &State, slot: usize, own: u64) -> [Span<Quad>; 4] {
    let one = |rank: u32| Slab(slab).at(state.part(slot, rank, own)).read().cast::<Quad>();
    [one(0), one(1), one(2), one(3)]
}

/// Four sums, always added in the same order.
#[inline(always)]
fn sums(from: &[Span<Quad>; 4], i: usize) -> Quad {
    let (a, b, c, d) = (from[0].fresh(i), from[1].fresh(i), from[2].fresh(i), from[3].fresh(i));
    add(add(a, b), add(c, d))
}

/// Puts eight bf16 into `out` as floats.
#[inline(always)]
fn put_eight(out: Sink<Quad>, i: usize, it: (u64, u64)) {
    out.put(2 * i, widen(it.0));
    out.put(2 * i + 1, widen(it.1));
}

/// The halves of 16 bytes.
#[inline(always)]
fn halves(it: Quad) -> (u64, u64) {
    (it.0 as u64 | (it.1 as u64) << 32, it.2 as u64 | (it.3 as u64) << 32)
}

#[inline(always)]
fn four_waves(state: &State, slab: &[Word<u8>], out: Sink<Quad>) {
    let slot = state.slot_of(state.seq.get());
    let (rows, wave) = (state.rows[slot].get() as i32, thread::blockIdx_y() as usize);
    if state.failed.get() != 0 || rows <= 0 || wave >= 4 {
        return;
    }
    let rows = rows as usize;
    match state.op[slot].get() {
        // Each rank sent its floats to all others. A wave has 1280 columns of each row.
        op::FOUR_WAVES_SUM => {
            const WIDTH: usize = HIDDEN / 4 / 4;
            let from = parts(slab, state, slot, state.send[slot].get());
            deal_wave!(i in rows * WIDTH => {
                let (row, column) = (i / WIDTH, i % WIDTH);
                out.put(row * (HIDDEN / 4) + wave * WIDTH + column, sums(&from, wave * rows * WIDTH + i));
            });
        }
        // Each rank added up a quarter of a wave's columns, and sent the sums as bf16.
        op::FOUR_WAVES_SCATTER => {
            const WIDTH: usize = HIDDEN / 4 / 8;
            const QUARTER: usize = WIDTH / 4;
            let from = parts(slab, state, slot, state.aux[slot].get());
            deal_wave!(i in rows * WIDTH => {
                let (row, column) = (i / WIDTH, i % WIDTH);
                let at = wave * rows * QUARTER + row * QUARTER + column % QUARTER;
                let it = pick(&from, column / QUARTER).fresh(at);
                put_eight(out, row * (HIDDEN / 8) + wave * WIDTH + column, halves(it));
            });
        }
        _ => {}
    }
}

#[inline(always)]
fn two_waves<const STRIPED: bool>(state: &State, slab: &[Word<u8>], out: Sink<Quad>) {
    let slot = state.slot_of(state.seq.get());
    let (rows, split) = (state.rows[slot].get() as i32, state.split[slot].get());
    let second = thread::blockIdx_y() == 1;
    let valid = matches!(split, 2560 | 4096 | STRIPE);
    if state.failed.get() != 0 || rows <= 0 || thread::blockIdx_y() >= 2 || !valid || STRIPED && split != STRIPE {
        return;
    }
    let (rows, split) = (rows as usize, split as usize);
    let columns = if second { HIDDEN - split } else { split };
    let (width, quarter) = (columns / 8, columns / 32);
    let first = if second { split / 8 } else { 0 };
    if STRIPED && second {
        // Each rank sent its floats of these columns to all others, behind those of the first wave.
        let room = state.receive_bytes.get();
        let own = state.send[slot].get() + (rows * split * 4) as u64;
        let behind = (room / 2 & !127) + rows as u64 * (split / 4) as u64 * 4;
        let one = |rank: u32| {
            let at = state.part(slot, rank, 0);
            let at = if rank == state.rank.get() { own } else { at + behind };
            Slab(slab).at(at).read().cast::<Quad>()
        };
        let from = [one(0), one(1), one(2), one(3)];
        deal_wave!(i in rows * width => {
            let (row, column) = (i / width, i % width);
            let at = 2 * ((column / quarter * rows + row) * quarter + column % quarter);
            let it = (narrow(sums(&from, at)), narrow(sums(&from, at + 1)));
            put_eight(out, row * (HIDDEN / 8) + first + column, it);
        });
    } else {
        let from = parts(slab, state, slot, state.aux[slot].get());
        let before = if second { rows * (split / 32) } else { 0 };
        deal_wave!(i in rows * width => {
            let (row, column) = (i / width, i % width);
            let it = pick(&from, column / quarter).fresh(before + row * quarter + column % quarter);
            put_eight(out, row * (HIDDEN / 8) + first + column, halves(it));
        });
    }
}

/// Puts the sums of a collective in waves into `out`. The blocks of a row of the grid have a wave.
macro_rules! take_waves {
    ($(#[$doc:meta])* $name:ident, $early:literal, $waves:literal, $take:expr) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                state.len() == 1, $waves <= grid.y,
            ))]
            pub fn $name(state: &[State], slab: &[Word<u8>], mut out: DisjointSlice<Quad, Grid>) {
                let _ = launch;
                if $early {
                    // SAFETY: it only waits.
                    unsafe { grid::dependency::wait() };
                }
                $take(&state[0], slab, Sink::of(&mut out));
                if $early {
                    // SAFETY: the next kernel waits for the end of this one before it reads what this one writes.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        }
    };
}
take_waves!(
    /// `ds41_ring_wormhole_unpack_reduce_kernel<false>` (line 1489).
    take_four_waves, false, 4, four_waves);
take_waves!(
    /// `ds41_ring_wormhole_unpack_reduce_kernel<true>` (line 1489).
    #[programmatic_dependent_launch]
    take_four_waves_early, true, 4, four_waves);
take_waves!(
    /// `ds41_ring_wormhole_2wave_unpack_kernel<false>` (line 1807).
    take_two_waves, false, 2, two_waves::<false>);
take_waves!(
    /// `ds41_ring_wormhole_2wave_unpack_kernel<true>` (line 1807).
    #[programmatic_dependent_launch]
    take_two_waves_early, true, 2, two_waves::<false>);
take_waves!(
    /// `ds41_ring_wormhole_2wave_unpack_kernel<false, true>` (line 1807): the ranks add up the second wave themselves.
    take_two_waves_and_add, false, 2, two_waves::<true>);
