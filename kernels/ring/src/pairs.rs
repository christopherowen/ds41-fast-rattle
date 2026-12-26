//! The sums of a prefill's scatter for a ring of cables, in which no rank sends anything to the opposite one. The lines
//! are those of ds41-fast's include/ds41_ring4_paired_rs.hpp.
//!
//! All sums are (rank 0 + rank 1) + (rank 2 + rank 3), and the two of each pair are neighbours. Each rank adds what its
//! pair has for its other neighbour, and sends only the sums there. So it gets three things: its partner's floats
//! for its own quarter, and its partner's floats for the other neighbour's quarter, both from the partner, and the sums
//! of the other pair for its own quarter from the other neighbour. The second goes to where otherwise that of the
//! opposite rank would be.
//!
//! Ranks add up in two parts, so that the card can send the first while they add the second. For each part
//! `wait_for_partner` waits until the partner's floats are there, and `add_partner` adds them. The next
//! `wait_for_partner` tells the CPU that these sums can go out. Then a kernel of `wait` waits for the rest, and
//! `add_pairs_to_rows` takes the place of `receive`'s `add_quarter_to_rows`.

use crate::link::add;
use crate::receive::{Rows, add_quarter};
use crate::span::{Sink, Span, Word};
use crate::state::{Control, Hints, Slab, State};
use cuda_device::atomic::AtomicOrdering::Release;
use cuda_device::{DisjointSlice, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::Quad;

/// The parts in which a rank adds up.
const PARTS: u32 = 2;

/// In the place of a band of a prefill: none, but the last collective of all.
pub const LAST: u32 = 8;

/// The number of a band's collective or, for `LAST`, of the last one but `lag`.
#[inline(always)]
fn number(state: &State, band: u32, lag: u64) -> u64 {
    if band != LAST { state.band_seq[band as usize].get() } else { state.seq.get().wrapping_sub(lag) }
}

/// Whether all went well up to here.
#[inline(always)]
fn is_well(state: &State, band: u32) -> bool {
    if band != LAST { state.band_received[band as usize].get() != 0 } else { state.failed.get() == 0 }
}

/// Where a part starts, and how many of the `quarter` floats it has. The first ends with a cache line.
#[inline(always)]
fn part_of(quarter: u64, part: u32) -> (usize, usize) {
    let half = quarter / 2 & !63;
    if part == 0 { (0, half as usize) } else { (half as usize, (quarter - half) as usize) }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ring4_paired_step_kernel` (line 154): tells the CPU that the sums of the part before `part` can go out, if
    /// there is one, and waits for the partner's floats for `part`, if there is one. A part has `quarter` floats at
    /// most. It is for a band of a prefill that `signal_band` sent or, if `band` is `LAST`, for the last collective.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1, part <= 2, band <= 8,
    ))]
    pub fn wait_for_partner(control: &[Control], state: &[State], quarter: u64, part: u32, band: u32, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() != 0 {
            return;
        }
        let lane = warp::lane_id();
        let mut goes_on = false;
        if lane == 0 {
            goes_on = if band != LAST && part == 0 {
                state.band_sent[band as usize].get() != 0
            } else {
                is_well(state, band)
            };
            if !goes_on && band != LAST {
                state.band_received[band as usize].set(0);
            }
        }
        if !warp::any_sync(u32::MAX, goes_on) {
            return;
        }
        let seq = number(state, band, 0);
        let at = state.slot_of(seq);
        let slot = &control.slots[at];
        if part > 0 && lane == 0 {
            fence::threadfence_system();
            slot.wave_ready[part as usize - 1].0.store(seq, Release);
        }
        if part >= PARTS {
            return;
        }
        let rails = if state.both_rails(4 * quarter, at) { 2 } else { 1 };
        let flags = if part == 0 { &slot.wave_arrived[1][0] } else { &slot.arrived[1] };
        let mine = if lane < rails { Some(&flags[lane as usize]) } else { None };
        let ok = control.wait_for_flags(mine, seq, spins, Hints::none());
        if lane == 0 {
            if band != LAST {
                state.band_received[band as usize].set(ok as u32);
            } else if !ok {
                state.failed.set(1);
            }
        }
    }

    /// `ds41_ring4_paired_partial_kernel` (line 213): adds the partner's floats for a part of the other neighbour's
    /// quarter to those in the send buffer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, part < 2, band <= 8,
    ))]
    pub fn add_partner(state: &[State], slab: &[Word<u8>], quarter: u64, part: u32, band: u32) {
        let _ = launch;
        let state = &state[0];
        if !is_well(state, band) {
            return;
        }
        let slot = state.slot_of(number(state, band, 0));
        let (start, count) = part_of(quarter, part);
        let own = Slab(slab).at(state.send[slot].get()).from(4 * (2 * quarter as usize + start));
        let partner = Slab(slab).at(state.receive[slot][1].get()).from(4 * start).read();
        if own.aligned(16) && partner.aligned(16) && count % 4 == 0 {
            let (own, partner) = (own.cast::<Quad>(), partner.cast::<Quad>());
            deal!(i in 0, count / 4 => { own.store(i, add(own.read().fresh(i), partner.fresh(i))) });
        } else {
            let (own, partner) = (own.cast::<u32>(), partner.cast::<u32>());
            deal!(i in 0, count => {
                let sum = f32::from_bits(own.read().fresh(i)) + f32::from_bits(partner.fresh(i));
                own.store(i, sum.to_bits())
            });
        }
    }

    /// `ds41_ring4_paired_reduce_kernel` (line 259): `receive`'s `add_quarter_to_rows`, with the partner's floats for
    /// this rank's quarter, and the sums of the other pair.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1, band <= 8))]
    pub fn add_pairs_to_rows(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        row_stride: u32, columns: u32, column: u32, split: i32, lag: u64, band: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if is_well(state, band) {
            let slot = state.slot_of(number(state, band, lag));
            let from = |k: usize| Slab(slab).at(state.receive[slot][k].get()).read();
            let from = [Span::of(own).cast(), from(0), from(2), from(2)];
            let rows = Rows { stride: row_stride as usize, columns: columns as usize, first: column as usize, split };
            add_quarter::<true>(&from, own.len(), Sink::of(&mut out), Sink::of(&mut out_b), rows);
        }
    }
}
