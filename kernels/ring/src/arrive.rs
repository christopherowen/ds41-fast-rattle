//! What the kernels that wait for a collective share: the wait itself, in the first warp of a block, and the hints of the
//! other warps. The lines are those of ds41-fast's include/ds41_gpu_direct_ring.hpp.

use crate::state::{Control, Flag, Hints, MOST, Slot, State, Wait, prefetch, world_peers, world_ranks};
use cuda_device::atomic::{
    AtomicOrdering::{Acquire, Relaxed},
    BlockAtomicU32,
};
use cuda_device::{thread, warp};

/// Whether the first warp has told the others to stop. Their first lane asks.
#[inline(always)]
pub fn stopped(stop: &BlockAtomicU32) -> bool {
    warp::any_sync(u32::MAX, warp::lane_id() == 0 && stop.load(Acquire) != 0)
}

/// The first line of 32 that a warp but the first asks for.
#[inline(always)]
pub fn first_line() -> usize {
    (thread::threadIdx_x() / 32 * 32) as usize - 32
}

/// The lines that all warps but the first ask for in a turn, 32 each.
#[inline(always)]
pub fn a_turn() -> usize {
    thread::blockDim_x() as usize - 32
}

/// All warps but the first ask for a span, line by line. Returns if they were told to stop.
/// `ds41_ring_wait_l2_prefetch_span_warps` (:3104).
#[inline(always)]
pub fn fetch(span: &[u8], stop: &BlockAtomicU32) -> bool {
    let lines = span.len().min(MOST).div_ceil(128);
    let (mut at, mut turn, lane) = (first_line(), 0, warp::lane_id() as usize);
    while at < lines {
        if turn % 2 == 0 && stopped(stop) {
            return true;
        }
        if at + lane < lines {
            prefetch(&span[(at + lane) * 128]);
        }
        at += a_turn();
        turn += 1;
    }
    false
}

/// The flag of a lane for the arrival of data from three peers: two lanes for each, one for each rail.
#[inline(always)]
pub fn arrival<'a>(slot: &'a Slot, lane: u32, both: impl Fn(u32) -> bool) -> Option<&'a Flag> {
    arrival_world(slot, lane, 4, false, both)
}

/// World-parameterized arrival flag selection for `world in {2, 3, 4}`:
/// - Standard: two lanes per active peer (`lane < 2 * (world - 1)`), one per rail.
/// - TP2 quad-rail (`world == 2 && quad`): four lanes (`lane < 4`) polling `arrived[0][0..1]` and `arrived[1][0..1]`
///   across both cables, strictly disjoint from `aux_ready` (lane 6) and `fault` (lane 7).
#[inline(always)]
pub fn arrival_world<'a>(
    slot: &'a Slot, lane: u32, world: u32, quad: bool, both: impl Fn(u32) -> bool,
) -> Option<&'a Flag> {
    if world_ranks(world) == 2 && quad {
        return if lane < 4 { Some(&slot.arrived[lane as usize / 2][lane as usize % 2]) } else { None };
    }
    let active = 2 * world_peers(world);
    if lane < active && (lane % 2 == 0 || both(lane / 2)) {
        Some(&slot.arrived[lane as usize / 2][lane as usize % 2])
    } else {
        None
    }
}

/// The first warp waits for `bytes` from each peer. `ds41_ring_wait_ready_1thread_kernel` (:3281) and
/// `ds41_ring_wait_peer_flags_1thread_kernel` (:3414).
#[inline(always)]
pub fn wait_for_bytes(control: &Control, state: &State, bytes: u64, count: u64, lag: u64, it: Wait) -> bool {
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle(control);
    }
    warp::sync_mask(u32::MAX);
    let world = world_ranks(control.world.load(Relaxed));
    let seq = state.seq.get().wrapping_sub(lag);
    let slot = state.slot_of(seq);
    let both = state.both_rails(bytes, slot);
    let quad = state.quad_rails(bytes, slot, world);
    let it = Wait { seq, ..it };
    state.wait(control, slot, state.has_flags_world(slot, count, world), it, |lane| {
        arrival_world(&control.slots[slot], lane, world, quad, |_| both)
    })
}

/// Multi-CTA-safe variant of `wait_for_bytes` (`lag == 0`, no non-atomic `State` writes):
/// every CTA polls peer arrival flags (or CPU completion) in warp 0 and records any fault via
/// atomic `state.note_fault()`, avoiding concurrent writes to `state.failed` or `state.direct`.
#[inline(always)]
pub fn wait_for_bytes_multiblock(
    control: &Control, state: &State, bytes: u64, count: u64, spins: u32, block_x: u32,
) -> bool {
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle_once(control, block_x == 0);
    }
    warp::sync_mask(u32::MAX);
    // Another block may just note a fault. So one lane looks for all, or some would go on and wait for others' votes.
    if warp::any_sync(u32::MAX, lane == 0 && state.sees_fault()) {
        return false;
    }
    let world = world_ranks(control.world.load(Relaxed));
    let seq = state.seq.get();
    let slot = state.slot_of(seq);
    let both = state.both_rails(bytes, slot);
    let quad = state.quad_rails(bytes, slot, world);
    let ok = if state.has_flags_world(slot, count, world) {
        control.wait_for_flags(
            arrival_world(&control.slots[slot], lane, world, quad, |_| both),
            seq,
            spins,
            Hints::none(),
        )
    } else {
        let done = lane == 0 && control.wait_for_cpu(&control.slots[slot], seq, spins);
        warp::any_sync(u32::MAX, done)
    };
    if !ok && lane == 0 {
        state.note_fault();
    }
    ok
}

/// The first warp waits for a wave of a collective. Lane 6 waits for this rank's own part, if `own`.
/// `ring_wh_wait_single_wave_warp` (include/ds41_wormhole_roce.cuh:1301).
#[inline(always)]
pub fn wait_for_wave(control: &Control, slot: &Slot, wave: usize, seq: u64, both: bool, own: bool, spins: u32) -> bool {
    let lane = warp::lane_id() as usize;
    let active = 2 * world_peers(control.world.load(Relaxed)) as usize;
    let mine = if lane < active && (lane % 2 == 0 || both) {
        Some(&slot.wave_arrived[lane / 2][wave][lane % 2])
    } else if lane == 6 && own {
        Some(&slot.wave_aux_ready[wave])
    } else {
        None
    };
    control.wait_for_flags(mine, seq, spins, Hints::none())
}
