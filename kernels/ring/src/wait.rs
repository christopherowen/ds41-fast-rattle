//! The kernels that wait until the data of a collective have arrived, in one block. The first warp waits. In blocks of
//! 256 threads the others meanwhile ask for weights that the next kernels will read, until the first tells them to
//! stop. The lines are those of ds41-fast's include/ds41_gpu_direct_ring.hpp and, where it says so, its
//! include/ds41_wormhole_roce.cuh.

use crate::span::Word;
use crate::state::{
    Control, Flag, Hints, MOST, STRIPE, Slot, State, Wait, op, peer, prefetch, quarter_of, second_wave_bytes,
};
use cuda_device::atomic::{AtomicOrdering::*, BlockAtomicU32};
use cuda_device::{
    SharedArray, cuda_module, debug, grid, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
    thread, warp,
};
use ds41_common::HIDDEN;

/// Where the prefetch of the weights for a wait stopped, so that the kernel after it can go on. `PostCursor`
/// (include/ds41_l2pf_post.cuh:27).
#[repr(C, align(64))]
pub struct Cursor {
    pub turns: [Word<u32>; 7],
    pub unused: Word<u32>,
    pub arrival: Word<u64>,
}

/// Whether the first warp has told the others to stop. Their first lane asks.
#[inline(always)]
fn stopped(stop: &BlockAtomicU32) -> bool {
    warp::any_sync(u32::MAX, warp::lane_id() == 0 && stop.load(Acquire) != 0)
}

/// The first line of 32 that a warp but the first asks for.
#[inline(always)]
fn first_line() -> usize {
    (thread::threadIdx_x() / 32 * 32) as usize - 32
}

/// The lines that all warps but the first ask for in a turn, 32 each.
#[inline(always)]
fn a_turn() -> usize {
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

/// The first bytes of some rows of weights.
#[derive(Clone, Copy)]
struct Heads<'a> {
    from: &'a [u8],
    rows: u32,
    stride: u32,
    bytes: u32,
}

/// Warps 1 to 7 ask for the heads of rows. `ds41_ring_wait_l2_prefetch_rows_warps` (:3158).
#[inline(always)]
fn fetch_heads(it: Heads, stop: &BlockAtomicU32) {
    if it.bytes == 0 {
        return;
    }
    let each = it.bytes.div_ceil(128) as usize;
    let lines = (it.rows as usize * each).min(MOST / 128);
    let (mut at, mut turn, lane) = (first_line(), 0, warp::lane_id() as usize);
    while at < lines {
        if turn % 2 == 0 && stopped(stop) {
            return;
        }
        let line = at + lane;
        if line < lines {
            let row = (line as u32 / each as u32) as usize;
            prefetch(&it.from[row * it.stride as usize + (line - row * each) * 128]);
        }
        at += a_turn();
        turn += 1;
    }
}

/// Warps 1 to 7 ask for two spans, the second after the first, and write down how many turns they made of the 4096
/// bytes that each asks for in one. `wait_prefetch_warps_with_cursor` (include/ds41_l2pf_post.cuh:41).
#[inline(always)]
fn fetch_and_note(first: &[u8], second: &[u8], stop: &BlockAtomicU32, cursor: &Cursor) {
    let turns = |span: &[u8]| (span.len().div_ceil(128) as u32).div_ceil(224);
    let (split, lane) = (turns(first), warp::lane_id() as usize);
    let end = split + turns(second);
    let mut turn = 0;
    while turn < end && !(turn % 2 == 0 && stopped(stop)) {
        let (span, before) = if turn < split { (first, 0) } else { (second, split) };
        let at = ((turn - before) as usize * 224 + first_line() + lane) * 128;
        if at < span.len() {
            prefetch(&span[at]);
        }
        turn += 1;
    }
    if lane == 0 {
        cursor.turns[thread::threadIdx_x() as usize / 32 - 1].set(turn);
    }
}

/// The flag of a lane for the arrival of data from three peers: two lanes for each, one for each rail.
#[inline(always)]
fn arrival<'a>(slot: &'a Slot, lane: u32, both: impl Fn(u32) -> bool) -> Option<&'a Flag> {
    if lane < 6 && (lane % 2 == 0 || both(lane / 2)) {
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
    let seq = state.seq.get().wrapping_sub(lag);
    let slot = state.slot_of(seq);
    let both = state.both_rails(bytes, slot);
    let it = Wait { seq, ..it };
    state.wait(control, slot, state.has_flags(slot, count), it, |lane| arrival(&control.slots[slot], lane, |_| both))
}

/// The first warp waits for the second round of a sum of `count` floats, in which each rank sends its quarter as bf16.
/// This rank's own comes from the CPU. `ds41_ring_wait_bf16ag_1thread_kernel` (:3515).
#[inline(always)]
fn wait_for_sum(control: &Control, state: &State, count: u64, lag: u64, it: Wait) -> bool {
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle(control);
    }
    warp::sync_mask(u32::MAX);
    let seq = state.seq.get().wrapping_sub(lag);
    let slot = state.slot_of(seq);
    let rank = state.rank.get();
    let both = |k: u32| state.both_rails(2 * quarter_of(count, peer(rank, k)), slot);
    let it = Wait { seq, ..it };
    state.wait(control, slot, state.has_flags(slot, count), it, |lane| {
        if lane == 6 { Some(&control.slots[slot].aux_ready) } else { arrival(&control.slots[slot], lane, both) }
    })
}

/// Whether one warp is enough for the wait and the hints: for a sum of up to 8 rows, if the engine asked for it.
/// `ring_p41a_compact` (:903).
#[inline(always)]
fn compact(state: &State, count: u64, lag: u64, op: u32) -> bool {
    lag == 0
        && count % HIDDEN as u64 == 0
        && matches!(count / HIDDEN as u64, 1..=8)
        && state.compact.get() != 0
        && state.direct.load(Relaxed) == 1
        && state.op[state.slot_of(state.seq.get())].get() == op
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ring_wait_ready_1thread_kernel` (line 3281): waits for `count` floats from each peer, those of the last
    /// collective or, with `lag`, of one before it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_floats(control: &[Control], state: &[State], count: u64, lag: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() == 0 && state.failed.get() == 0 {
            let wait = Wait { seq: 0, spins, decode: false, hints: Hints::none() };
            wait_for_bytes(control, state, 4 * count, count, lag, wait);
        }
    }

    /// `ds41_ring_wait_peer_flags_1thread_kernel` (line 3414) with 32 threads: waits for `bytes` from each peer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_peers(control: &[Control], state: &[State], bytes: u64, lag: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() == 0 && state.failed.get() == 0 {
            let wait = Wait { seq: 0, spins, decode: lag == 0, hints: Hints::none() };
            wait_for_bytes(control, state, bytes, bytes, lag, wait);
        }
    }

    /// `ds41_ring_wait_bf16ag_1thread_kernel` (line 3515) with 32 threads: waits for the parts of a sum of `count`
    /// floats.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_quarters(control: &[Control], state: &[State], count: u64, lag: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() == 0 && state.failed.get() == 0 {
            wait_for_sum(control, state, count, lag, Wait { seq: 0, spins, decode: lag == 0, hints: Hints::none() });
        }
    }

    /// `ds41_ring_wait_one_peer_kernel` (line 4978): waits for `bytes` from the peer `which`, so that they can be read
    /// before those of the others are there.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1, which < 3,
    ))]
    pub fn wait_for_peer(control: &[Control], state: &[State], bytes: u64, which: u32, lag: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() != 0 || state.failed.get() != 0 {
            return;
        }
        if thread::threadIdx_x() == 0 {
            state.settle(control);
        }
        warp::sync_mask(u32::MAX);
        let seq = state.seq.get().wrapping_sub(lag);
        let slot = state.slot_of(seq);
        let rails = if state.both_rails(bytes, slot) { 2 } else { 1 };
        let flags = &control.slots[slot].arrived[which as usize];
        let it = Wait { seq, spins, decode: false, hints: Hints::none() };
        state.wait(control, slot, state.has_flags(slot, bytes), it, |lane| {
            if lane < rails { Some(&flags[lane as usize]) } else { None }
        });
    }

    /// `ds41_ring_wait_ready_band_kernel` (line 3343): `wait_for_floats` for a band of a prefill that `signal_band`
    /// sent. It runs next to kernels that send other bands, and reads and writes only what belongs to its own.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1, band < 8,
    ))]
    pub fn wait_for_band(control: &[Control], state: &[State], count: u64, band: u32, spins: u32) {
        let _ = launch;
        let (control, state, band) = (&control[0], &state[0], band as usize);
        if thread::blockIdx_x() != 0 {
            return;
        }
        let lane = thread::threadIdx_x();
        let go = lane == 0 && state.band_sent[band].get() != 0 && !control.faulted();
        let mut ok = false;
        if warp::any_sync(u32::MAX, go) {
            let seq = state.band_seq[band].get();
            let slot = state.slot_of(seq);
            let both = state.both_rails(4 * count, slot);
            ok = if state.has_flags(slot, count) {
                control.wait_for_flags(arrival(&control.slots[slot], lane, |_| both), seq, spins, Hints::none())
            } else {
                warp::any_sync(u32::MAX, lane == 0 && control.wait_for_cpu(&control.slots[slot], seq, spins))
            };
        }
        if lane == 0 {
            state.band_received[band].set(ok as u32);
        }
    }

    /// `ds41_ring_wait_peer_flags_1thread_kernel` (line 3414) with 256 threads: `wait_for_peers` with weights to ask
    /// for meanwhile, `first`, then `second`, and then the first `head_bytes` of `head_rows` rows in `heads`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_peers_and_fetch(
        control: &[Control], state: &[State], first: &[u8], second: &[u8], heads: &[u8], bytes: u64, lag: u64,
        head_rows: u32, head_stride: u32, head_bytes: u32, spins: u32,
    ) {
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x();
        let alone = bytes % 4 == 0 && compact(state, bytes / 4, lag, op::SUM_FLOATS);
        if thread::blockIdx_x() != 0 || alone && me >= 32 {
            return;
        }
        let stop = unsafe { &STOP[0] };
        if !alone {
            if me == 0 {
                stop.store(0, Relaxed);
            }
            thread::sync_threads();
        }
        if me < 32 {
            if state.failed.get() == 0 {
                let hints = if alone { Hints::of(first, second) } else { Hints::none() };
                wait_for_bytes(control, state, bytes, bytes, lag, Wait { seq: 0, spins, decode: lag == 0, hints });
            }
            if !alone && me == 0 {
                stop.store(1, Release);
            }
        } else if !fetch(first, stop) && !fetch(second, stop) {
            fetch_heads(Heads { from: heads, rows: head_rows, stride: head_stride, bytes: head_bytes }, stop);
        }
        if !alone {
            thread::sync_threads();
        }
    }

    /// `ds41_ring_wait_bf16ag_1thread_kernel` (line 3515) with 256 threads: `wait_for_quarters` with weights to ask for
    /// meanwhile, as in `wait_for_peers_and_fetch`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_quarters_and_fetch(
        control: &[Control], state: &[State], first: &[u8], second: &[u8], heads: &[u8], count: u64, lag: u64,
        head_rows: u32, head_stride: u32, head_bytes: u32, spins: u32,
    ) {
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x();
        let alone = compact(state, count, lag, op::SCATTER_THEN_GATHER);
        if thread::blockIdx_x() != 0 || alone && me >= 32 {
            return;
        }
        let stop = unsafe { &STOP[0] };
        if !alone {
            if me == 0 {
                stop.store(0, Relaxed);
            }
            thread::sync_threads();
        }
        if me < 32 {
            if state.failed.get() == 0 {
                let hints = if alone { Hints::of(first, second) } else { Hints::none() };
                wait_for_sum(control, state, count, lag, Wait { seq: 0, spins, decode: lag == 0, hints });
            }
            if !alone && me == 0 {
                stop.store(1, Release);
            }
        } else if !fetch(first, stop) && !fetch(second, stop) {
            fetch_heads(Heads { from: heads, rows: head_rows, stride: head_stride, bytes: head_bytes }, stop);
        }
        if !alone {
            thread::sync_threads();
        }
    }
}

/// The first warp waits for a wave of a collective. Lane 6 waits for this rank's own part, if `own`.
/// `ring_wh_wait_single_wave_warp` (include/ds41_wormhole_roce.cuh:1301).
#[inline(always)]
fn wait_for_wave(control: &Control, slot: &Slot, wave: usize, seq: u64, both: bool, own: bool, spins: u32) -> bool {
    let lane = warp::lane_id() as usize;
    let mine = if lane < 6 && (lane % 2 == 0 || both) {
        Some(&slot.wave_arrived[lane / 2][wave][lane % 2])
    } else if lane == 6 && own {
        Some(&slot.wave_aux_ready[wave])
    } else {
        None
    };
    control.wait_for_flags(mine, seq, spins, Hints::none())
}

/// The first warp waits for all waves of a collective, the last one first, as the others are likely there before it.
#[inline(always)]
fn wait_for_waves(control: &Control, state: &State, two: bool, lag: u64, spins: u32) {
    if state.failed.get() != 0 {
        return;
    }
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle(control);
    }
    warp::sync_mask(u32::MAX);
    let seq = state.seq.get().wrapping_sub(lag);
    let at = state.slot_of(seq);
    let slot = &control.slots[at];
    let rows = state.rows[at].get() as u64;
    let ok = if !state.has_flags(at, rows * HIDDEN as u64) {
        warp::any_sync(u32::MAX, lane == 0 && control.wait_for_cpu(slot, seq, spins))
    } else if two {
        let split = state.split[at].get();
        let whole = split == STRIPE;
        let quarter = (HIDDEN as u32 - split) / 4;
        let bytes = if whole { second_wave_bytes(rows, split) } else { 2 * rows * quarter as u64 };
        wait_for_wave(control, slot, 1, seq, state.both_rails(bytes, at), !whole, spins)
            && wait_for_wave(control, slot, 0, seq, state.both_rails(rows * (split / 4) as u64 * 2, at), true, spins)
    } else {
        let scatter = state.op[at].get() == op::FOUR_WAVES_SCATTER;
        let both = state.both_rails(if scatter { rows * 320 * 2 } else { rows * 1280 * 4 }, at);
        let mut left = 4;
        while left > 0 && wait_for_wave(control, slot, left - 1, seq, both, scatter, spins) {
            left -= 1;
        }
        left == 0
    };
    if !ok && lane == 0 {
        state.failed.set(1);
    }
}

/// Waits for a collective that goes in four waves or two, with 32 threads. With `$early`, it lets the next kernel
/// start, and has started before the last one ended itself.
macro_rules! wait_for_waves {
    ($(#[$doc:meta])* $name:ident, $two:literal, $early:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(32)]
            #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
                control.len() == 1, state.len() == 1,
            ))]
            pub fn $name(control: &[Control], state: &[State], lag: u64, spins: u32) {
                let _ = launch;
                if thread::blockIdx_x() != 0 {
                    return;
                }
                if $early {
                    // SAFETY: it only waits.
                    unsafe { grid::dependency::wait() };
                }
                wait_for_waves(&control[0], &state[0], $two, lag, spins);
                if $early {
                    // SAFETY: the next kernel waits for the end of this one before it reads what this one or the card
                    // writes.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        }
    };
}
wait_for_waves!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1409).
    wait_for_four_waves, false, false);
wait_for_waves!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1409).
    #[programmatic_dependent_launch]
    wait_for_four_waves_early, false, true);
wait_for_waves!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1720).
    wait_for_two_waves, true, false);
wait_for_waves!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720).
    #[programmatic_dependent_launch]
    wait_for_two_waves_early, true, true);

/// `wait_for_waves` with 256 threads, of which seven warps ask for the weights `first` and `second` meanwhile. If there
/// is a `cursor`, they note in it how far they got, and the first warp when the data came.
macro_rules! wait_for_waves_and_fetch {
    ($(#[$doc:meta])* $name:ident, $two:literal, $early:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                control.len() == 1, state.len() == 1,
            ))]
            pub fn $name(
                control: &[Control], state: &[State], first: &[u8], second: &[u8], cursor: &[Cursor], lag: u64,
                spins: u32,
            ) {
                static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
                let _ = launch;
                if thread::blockIdx_x() != 0 {
                    return;
                }
                let me = thread::threadIdx_x();
                let stop = unsafe { &STOP[0] };
                if me == 0 {
                    stop.store(0, Relaxed);
                }
                thread::sync_threads();
                if $early {
                    // SAFETY: as above.
                    unsafe { grid::dependency::wait() };
                }
                if me < 32 {
                    wait_for_waves(&control[0], &state[0], $two, lag, spins);
                    if me == 0 {
                        stop.store(1, Release);
                        if cursor.len() > 0 {
                            cursor[0].arrival.set(debug::globaltimer());
                        }
                    }
                } else if cursor.len() > 0 {
                    fetch_and_note(first, second, stop, &cursor[0]);
                } else if !fetch(first, stop) {
                    fetch(second, stop);
                }
                thread::sync_threads();
                if $early {
                    // SAFETY: as above.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        }
    };
}
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1409).
    wait_for_four_waves_and_fetch, false, false);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1409).
    #[programmatic_dependent_launch]
    wait_for_four_waves_early_and_fetch, false, true);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1720).
    wait_for_two_waves_and_fetch, true, false);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720).
    #[programmatic_dependent_launch]
    wait_for_two_waves_early_and_fetch, true, true);
