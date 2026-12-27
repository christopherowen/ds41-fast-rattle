//! The kernels that wait until the data of a collective have arrived, in one block. The first warp waits. In blocks of
//! 256 threads the others meanwhile ask for weights that the next kernels will read, until the first tells them to
//! stop. The lines are those of ds41-fast's include/ds41_gpu_direct_ring.hpp and, where it says so, its
//! include/ds41_wormhole_roce.cuh.

use crate::arrive::{a_turn, arrival_world, fetch, first_line, stopped, wait_for_bytes, wait_for_wave};
use crate::span::Word;
use crate::state::{
    Control, Hints, MOST, STRIPE, State, Wait, op, part_len_world, peer_world, prefetch, second_wave_bytes,
    world_ranks,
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

/// The first warp waits for the second round of a sum of `count` floats, in which each rank sends its partition as
/// bf16 (halves for W=2, thirds for W=3, quarters for W=4). This rank's own comes from the CPU.
/// `ds41_ring_wait_bf16ag_1thread_kernel` (:3515).
#[inline(always)]
fn wait_for_sum(control: &Control, state: &State, count: u64, lag: u64, it: Wait) -> bool {
    let lane = warp::lane_id();
    if lane == 0 {
        state.settle(control);
    }
    warp::sync_mask(u32::MAX);
    let world = world_ranks(control.world.load(Relaxed));
    let seq = state.seq.get().wrapping_sub(lag);
    let slot = state.slot_of(seq);
    let rank = state.rank.get();
    let both = |k: u32| state.both_rails(2 * part_len_world(count, peer_world(rank, k, world), world), slot);
    let quad = state.quad_rails(2 * part_len_world(count, peer_world(rank, 0, world), world), slot, world);
    let it = Wait { seq, ..it };
    state.wait(control, slot, state.has_flags_world(slot, count, world), it, |lane| {
        if lane == 6 {
            Some(&control.slots[slot].aux_ready)
        } else {
            arrival_world(&control.slots[slot], lane, world, quad, both)
        }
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
        let world = world_ranks(control.world.load(Relaxed));
        let quad = which == 0 && state.quad_rails(bytes, slot, world);
        let rails = if quad { 4 } else if state.both_rails(bytes, slot) { 2 } else { 1 };
        let flags = &control.slots[slot].arrived;
        let it = Wait { seq, spins, decode: false, hints: Hints::none() };
        state.wait(control, slot, state.has_flags_world(slot, bytes, world), it, |lane| {
            // The rails of the second cable raise the flags that would be a second peer's.
            if lane < rails { Some(&flags[(which + lane / 2) as usize][lane as usize % 2]) } else { None }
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
            let world = world_ranks(control.world.load(Relaxed));
            let seq = state.band_seq[band].get();
            let slot = state.slot_of(seq);
            let both = state.both_rails(4 * count, slot);
            let quad = state.quad_rails(4 * count, slot, world);
            ok = if state.has_flags_world(slot, count, world) {
                control.wait_for_flags(
                    arrival_world(&control.slots[slot], lane, world, quad, |_| both),
                    seq,
                    spins,
                    Hints::none(),
                )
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
    let world = world_ranks(control.world.load(Relaxed));
    let seq = state.seq.get().wrapping_sub(lag);
    let at = state.slot_of(seq);
    let slot = &control.slots[at];
    let rows = state.rows[at].get() as u64;
    let ok = if !state.has_flags_world(at, rows * HIDDEN as u64, world) {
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

/// Waits for a collective that goes in four waves or two, with 32 threads. With `$early`, it has started before the last
/// kernel ended, and with `$then_early` it lets the next one start before it ends itself.
macro_rules! wait_for_waves {
    ($(#[$doc:meta])* $name:ident, $two:literal, $early:literal, $then_early:literal) => {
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
                if $then_early {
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
    wait_for_four_waves, false, false, false);
wait_for_waves!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1409).
    #[programmatic_dependent_launch]
    wait_for_four_waves_early, false, true, true);
wait_for_waves!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1720).
    wait_for_two_waves, true, false, false);
wait_for_waves!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720).
    #[programmatic_dependent_launch]
    wait_for_two_waves_early, true, true, true);
wait_for_waves!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720), as it is launched where
    /// something else than a kernel comes before it: it starts after that, and only the next kernel starts early.
    wait_for_two_waves_then_early, true, false, true);

/// `wait_for_waves` with 256 threads, of which seven warps ask for the weights `first` and `second` meanwhile. If there
/// is a `cursor`, they note in it how far they got, and the first warp when the data came.
macro_rules! wait_for_waves_and_fetch {
    ($(#[$doc:meta])* $name:ident, $two:literal, $early:literal, $then_early:literal) => {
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
                if $then_early {
                    // SAFETY: as above.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        }
    };
}
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1409).
    wait_for_four_waves_and_fetch, false, false, false);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_wait_waves_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1409).
    #[programmatic_dependent_launch]
    wait_for_four_waves_early_and_fetch, false, true, true);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<false>` (include/ds41_wormhole_roce.cuh:1720).
    wait_for_two_waves_and_fetch, true, false, false);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720).
    #[programmatic_dependent_launch]
    wait_for_two_waves_early_and_fetch, true, true, true);
wait_for_waves_and_fetch!(
    /// `ds41_ring_wormhole_2wave_wait_1warp_kernel<true>` (include/ds41_wormhole_roce.cuh:1720), as it is launched where
    /// something else than a kernel comes before it: it starts after that, and only the next kernel starts early.
    wait_for_two_waves_then_early_and_fetch, true, false, true);

/// PDL-enabled `wait_for_peers` (`lag == 0`): triggers dependent audited PDL consumer (`end_floats_in_10_early` /
/// `end_floats_in_5_early`) on entry so its CTAs schedule on SMs and preload immutable `norm` weights while warp 0
/// spins on RoCE peer arrival flags, waking in ~100 ns at `griddepcontrol.wait` when peer data arrives.
#[cuda_module]
pub mod wait_for_peers_early {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_peers_early(control: &[Control], state: &[State], bytes: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() == 0 && state.failed.get() == 0 {
            if thread::threadIdx_x() == 0 {
                // SAFETY: only launched by `Cluster::wait_for_rows` (`rows <= EARLY`) immediately before an
                // audited PDL consumer (`end_floats_in_{10,5}_early`) that executes `griddepcontrol.wait`
                // before reading ring state, slab, streams, or scratch.
                unsafe { grid::dependency::trigger_dependents() };
            }
            let wait = Wait { seq: 0, spins, decode: true, hints: Hints::none() };
            wait_for_bytes(control, state, bytes, bytes, 0, wait);
        }
    }
}

/// PDL-enabled `wait_for_quarters` (`lag == 0`) for `SCATTER_THEN_GATHER` RS+AG (`end_quarters_in_{10,5}_early`).
#[cuda_module]
pub mod wait_for_quarters_early {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_quarters_early(control: &[Control], state: &[State], count: u64, spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() == 0 && state.failed.get() == 0 {
            if thread::threadIdx_x() == 0 {
                // SAFETY: only launched by `Cluster::wait_for_rows` (`rows <= EARLY`) immediately before an
                // audited PDL consumer (`end_quarters_in_{10,5}_early`).
                unsafe { grid::dependency::trigger_dependents() };
            }
            wait_for_sum(control, state, count, 0, Wait { seq: 0, spins, decode: true, hints: Hints::none() });
        }
    }
}

/// PDL-enabled `wait_for_peers_and_fetch` (`lag == 0`): overlaps L2 hints prefetch AND dependent consumer launch
/// behind the RoCE peer-arrival wait.
#[cuda_module]
pub mod wait_for_peers_early_and_fetch {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_peers_early_and_fetch(
        control: &[Control], state: &[State], first: &[u8], second: &[u8], heads: &[u8], bytes: u64, head_rows: u32,
        head_stride: u32, head_bytes: u32, spins: u32,
    ) {
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x();
        let alone = bytes % 4 == 0 && compact(state, bytes / 4, 0, op::SUM_FLOATS);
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
                if me == 0 {
                    // SAFETY: only launched before audited PDL consumer `end_floats_in_{10,5}_early`.
                    unsafe { grid::dependency::trigger_dependents() };
                }
                let hints = if alone { Hints::of(first, second) } else { Hints::none() };
                wait_for_bytes(control, state, bytes, bytes, 0, Wait { seq: 0, spins, decode: true, hints });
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

/// PDL-enabled `wait_for_quarters_and_fetch` (`lag == 0`) for `SCATTER_THEN_GATHER` RS+AG.
#[cuda_module]
pub mod wait_for_quarters_early_and_fetch {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_quarters_early_and_fetch(
        control: &[Control], state: &[State], first: &[u8], second: &[u8], heads: &[u8], count: u64, head_rows: u32,
        head_stride: u32, head_bytes: u32, spins: u32,
    ) {
        static mut STOP: SharedArray<BlockAtomicU32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        let me = thread::threadIdx_x();
        let alone = compact(state, count, 0, op::SCATTER_THEN_GATHER);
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
                if me == 0 {
                    // SAFETY: only launched before audited PDL consumer `end_quarters_in_{10,5}_early`.
                    unsafe { grid::dependency::trigger_dependents() };
                }
                let hints = if alone { Hints::of(first, second) } else { Hints::none() };
                wait_for_sum(control, state, count, 0, Wait { seq: 0, spins, decode: true, hints });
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
