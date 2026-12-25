//! The kernels that put data into a slot's send buffer and ring its bell. The lines are those of ds41-fast's
//! include/ds41_gpu_direct_ring.hpp.

use crate::span::{Sink, Span, Stored, Word, first, stride};
use crate::state::{Control, SLOTS, Send, Slab, State, aligned, peer, peer_index_world, peer_world, world_ranks};
use cuda_device::atomic::AtomicOrdering::*;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, fence, grid, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp,
};
use ds41_common::{HIDDEN, NOTHING, Quad};

/// Copies elements, 16 bytes at a time if both buffers are aligned.
#[inline(always)]
fn stage<T: Stored>(from: Span<T>, to: Sink<u8>, first: usize, stride: usize) {
    let (n, each) = (from.len(), size_of::<Quad>() / size_of::<T>());
    let one = to.cast::<T>();
    if aligned(from, to) {
        to.cast::<Quad>().copy(from.cast(), first, n / each, stride);
        one.copy(from, n / each * each + first, n, stride);
    } else {
        one.copy(from, first, n, stride);
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ring_wait_send_credit_1thread_kernel` (line 2512): waits until the next slot's send buffer is free, and
    /// notes in the state if the ring has failed. The kernels that fill the buffer then needn't ask the control block.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn wait_for_credit(control: &[Control], state: &[State], spins: u32) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() != 0 || state.failed.get() != 0 {
            return;
        }
        let ok = state.wait_for_credit(control, state.seq.get().wrapping_add(1), spins);
        warp::sync_mask(u32::MAX);
        if thread::threadIdx_x() == 0 {
            state.failed.set(!ok as u32);
        }
    }

    /// `ds41_ring_reserve_tx_slot_kernel` (line 2552): waits for the credit of the slot that comes `ahead` after the
    /// last, and writes down where its send buffer is, so that a kernel can put its results right there. The buffer has
    /// a quarter of `quarter` floats for each other rank, and `own` is this rank's. For each rank in `short_ranks`, it
    /// clears `clear` floats of the quarter from `clear_from` on, which that rank has no rows for.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn reserve(
        control: &[Control], state: &[State], slab: &[Word<u8>], mut own: DisjointSlice<u32>, which: u32, quarter: u32,
        clear_from: u32, clear: u32, short_ranks: u32, ahead: u64, spins: u32,
    ) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() != 0 {
            return;
        }
        let lane = thread::threadIdx_x();
        let entry = &state.reserved[which as usize % SLOTS];
        let rank = state.rank.get();
        let failed = state.failed.get() != 0;
        warp::sync_mask(u32::MAX);
        if failed {
            if lane == 0 {
                entry.send.set(0);
                entry.rank.set(rank);
                entry.slot.set(0);
                entry.ok.set(0);
                entry.unused.set(0);
                entry.seq.set(0);
            }
            return;
        }
        let seq = state.seq.get().wrapping_add(if ahead > 0 { ahead } else { 1 });
        let slot = state.slot_of(seq);
        let ok = state.wait_for_credit(control, seq, spins);
        // The vote in there doesn't put the card's reads before this lane's writes. ds41-fast has no barrier here.
        warp::sync_mask(u32::MAX);
        let send = state.send[slot].get();
        if lane == 0 {
            state.failed.set(!ok as u32);
            entry.send.set(if ok { send } else { 0 });
            entry.rank.set(rank);
            entry.slot.set(slot as u32);
            entry.ok.set(ok as u32);
            entry.unused.set(0);
            entry.seq.set(seq);
        }
        if !ok || clear == 0 {
            return;
        }
        let w = world_ranks(control.world.load(Relaxed));
        let mut of = 0;
        while of < w {
            let mine = of == rank;
            if short_ranks >> of & 1 != 0 && !(mine && own.len() == 0) {
                let to = if mine {
                    Sink::of(&mut own).from(clear_from as usize)
                } else {
                    let before = peer_index_world(rank, of, w) as usize * quarter as usize;
                    Slab(slab).at(send).cast::<u32>().from(before + clear_from as usize)
                };
                let mut i = lane;
                if to.aligned(16) && clear % 4 == 0 {
                    while i < clear / 4 {
                        to.cast::<Quad>().store(i as usize, NOTHING);
                        i += 32;
                    }
                } else {
                    while i < clear {
                        to.store(i as usize, 0);
                        i += 32;
                    }
                }
            }
            of += 1;
        }
    }

    /// `ds41_ring_signal_ready_kernel` (line 2702): rings the bell of the next slot. `reserved` says which reservation
    /// it is for, or is negative.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn signal(control: &[Control], state: &[State], op: u32, count: u64, width: u32, flags: u32, reserved: i32) {
        let _ = launch;
        if thread::blockIdx_x() == 0 {
            state[0].signal(&control[0], &Send { op, flags, count, width }, reserved >= 0, reserved);
        }
    }

    /// `ds41_ring_signal_ready_decoupled_kernel` (line 2726): `signal` for a band of a prefill. It keeps the sequence
    /// number for the kernels that wait for the band, because other bands may be sent before them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (
        control.len() == 1, state.len() == 1, band < 8,
    ))]
    pub fn signal_band(
        control: &[Control], state: &[State], op: u32, count: u64, width: u32, flags: u32, reserved: i32, band: u32,
    ) {
        let _ = launch;
        let (control, state, band) = (&control[0], &state[0], band as usize);
        if thread::blockIdx_x() != 0 {
            return;
        }
        let seq = state.signal(control, &Send { op, flags, count, width }, true, reserved);
        let ok = state.failed.get() == 0;
        state.band_seq[band].set(if ok { seq } else { 0 });
        state.band_sent[band].set(ok as u32);
    }

    /// `ds41_ring_stage_prefill_rs_f32_kernel` (line 2911): `from` has a quarter of `quarter` floats for each rank.
    /// Copies `count` from `at` on out of each of the other ranks', one after the other, into the next slot's send
    /// buffer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, from.len() == 4 * quarter,
    ))]
    pub fn stage_quarters(from: &[u32], slab: &[Word<u8>], state: &[State], quarter: u32, at: u32, count: u32) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_add(1));
        let rank = state.rank.get();
        let (from, to) = (Span::of(from), Slab(slab).at(state.send[slot].get()));
        let start = |k: u32| (peer(rank, k) * quarter + at) as usize;
        if aligned(from, to) && (quarter | at | count) % 4 == 0 {
            let (from, to, count) = (from.cast::<Quad>(), to.cast::<Quad>(), count / 4);
            deal!(i in 0, 3 * count as usize => {
                let k = i as u32 / count;
                to.store(i, from.get(start(k) / 4 + (i as u32 - k * count) as usize));
            });
        } else {
            let to = to.cast::<u32>();
            deal!(i in 0, 3 * count as usize => {
                let k = i as u32 / count;
                to.store(i, from.get(start(k) + (i as u32 - k * count) as usize));
            });
        }
    }

    /// World-parameterized `stage_quarters` for `world in {2, 3, 4}`: copies `count` floats from `at` on
    /// out of each peer's partition (`world - 1` peers) into the next slot's send buffer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn stage_quarters_world(
        from: &[u32], slab: &[Word<u8>], state: &[State], part: u32, at: u32, count: u32, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let w = world_ranks(world);
        let peers = w - 1;
        let slot = state.slot_of(state.seq.get().wrapping_add(1));
        let rank = state.rank.get();
        let (from, to) = (Span::of(from), Slab(slab).at(state.send[slot].get()));
        let start = |k: u32| (peer_world(rank, k, w) * part + at) as usize;
        if aligned(from, to) && (part | at | count) % 4 == 0 {
            let (from, to, count) = (from.cast::<Quad>(), to.cast::<Quad>(), count / 4);
            deal!(i in 0, (peers * count) as usize => {
                let k = i as u32 / count;
                to.store(i, from.get(start(k) / 4 + (i as u32 - k * count) as usize));
            });
        } else {
            let to = to.cast::<u32>();
            deal!(i in 0, (peers * count) as usize => {
                let k = i as u32 / count;
                to.store(i, from.get(start(k) + (i as u32 - k * count) as usize));
            });
        }
    }
}

/// Copies elements into the next slot's send buffer.
macro_rules! stage {
    ($(#[$doc:meta])* $name:ident, $of:ty) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
            pub fn $name(from: &[$of], slab: &[Word<u8>], state: &[State]) {
                let _ = launch;
                let state = &state[0];
                if state.failed.get() == 0 {
                    let slot = state.slot_of(state.seq.get().wrapping_add(1));
                    stage(Span::of(from), Slab(slab).at(state.send[slot].get()), first(), stride());
                }
            }
        }
    };
}
stage!(
    /// `ds41_ring_stage_tx_f32_kernel` (line 2763).
    stage_floats, u32);
stage!(
    /// `ds41_ring_stage_tx_bf16_kernel` (line 4496).
    stage_bf16, u16);
stage!(
    /// `ds41_ring_stage_tx_bytes_kernel` (line 5029).
    stage_bytes, u8);

/// Waits for the credit, copies elements into the next slot's send buffer and rings its bell, in one block. The size of
/// the block is in the name.
macro_rules! send {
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
            pub fn $name(control: &[Control], state: &[State], slab: &[Word<u8>], from: &[$of], op: u32, flags: u32) {
                static mut SEND: SharedArray<u64, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (control, state) = (&control[0], &state[0]);
                let me = thread::threadIdx_x() as usize;
                if me < 32 {
                    let failed = state.failed.get() != 0;
                    warp::sync_mask(u32::MAX);
                    let next = state.seq.get().wrapping_add(1);
                    let ok = !failed && state.wait_for_credit(control, next, 20_000_000);
                    warp::sync_mask(u32::MAX);
                    if me == 0 {
                        if !failed {
                            state.failed.set(!ok as u32);
                        }
                        unsafe { SEND[0] = if ok { state.send[state.slot_of(next)].get() } else { 0 } };
                    }
                }
                thread::sync_threads();
                let send = unsafe { SEND[0] };
                if send == 0 {
                    return;
                }
                stage(Span::of(from), Slab(slab).at(send), me, $threads);
                thread::sync_threads();
                if me == 0 {
                    let width = size_of::<$of>() as u32;
                    state.signal(control, &Send { op, flags, count: from.len() as u64, width }, false, -1);
                }
            }
        }
    };
}
send!(
    /// `ds41_ring_stage_and_signal_f32_kernel` (line 2812).
    send_floats_512, u32, 512);
send!(
    /// `ds41_ring_stage_and_signal_f32_kernel` (line 2812).
    send_floats_1024, u32, 1024);
send!(
    /// `ds41_ring_stage_and_signal_bf16_kernel` (line 4547).
    send_bf16_512, u16, 512);
send!(
    /// `ds41_ring_stage_and_signal_bytes_1cta_kernel` (line 5252), which has only one `op`. There is at least one byte.
    send_bytes_32, u8, 32);
send!(
    /// `ds41_ring_stage_and_signal_bytes_1cta_kernel` (line 5252), for more than 512 bytes.
    send_bytes_256, u8, 256);
send!(
    /// `ds41_ring_stage_and_signal_bytes_1cta_kernel` (line 5252), for more than 4096 bytes.
    send_bytes_512, u8, 512);

#[cuda_module]
pub mod wide {
    use super::*;

    /// `ds41_ring_stage_tx_bytes_wide_kernel` (line 4940): `stage_bytes` for whole groups of 16 bytes. Each thread
    /// moves eight at a time, so that many loads are under way at once.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn stage_bytes_wide(from: &[Quad], slab: &[Word<u8>], state: &[State]) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() == 0 {
            let slot = state.slot_of(state.seq.get().wrapping_add(1));
            let (from, to) = (Span::of(from), Slab(slab).at(state.send[slot].get()).cast::<Quad>());
            copy_eight!(from.len(), i => from.past(i), it => to.store(i, it));
        }
    }
}

/// Waits for the credit, and rings the next slot's bell for a collective of `rows` rows that goes in four waves. Other
/// kernels then put the waves into the send buffer, and ring a bell for each. With `$early`, it lets the next kernel
/// start, and has started before the last one ended itself.
macro_rules! begin_waves {
    ($(#[$doc:meta])* $name:ident, $early:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(32)]
            #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
                control.len() == 1, state.len() == 1,
            ))]
            pub fn $name(control: &[Control], state: &[State], op: u32, rows: u32, flags: u32, spins: u32) {
                let _ = launch;
                if thread::blockIdx_x() != 0 {
                    return;
                }
                if $early {
                    // SAFETY: it only waits.
                    unsafe { grid::dependency::wait() };
                }
                begin(&control[0], &state[0], op, rows, flags, spins);
                if $early {
                    // SAFETY: the next kernel waits for the end of this one before it reads what this one writes.
                    unsafe { grid::dependency::trigger_dependents() };
                }
            }
        }
    };
}
begin_waves!(
    /// `ds41_ring_wormhole_begin_op_kernel<false>` (include/ds41_wormhole_roce.cuh:1355).
    begin_waves, false);
begin_waves!(
    /// `ds41_ring_wormhole_begin_op_kernel<true>` (include/ds41_wormhole_roce.cuh:1355).
    #[programmatic_dependent_launch]
    begin_waves_early, true);

#[inline(always)]
fn begin(control: &Control, state: &State, op: u32, rows: u32, flags: u32, spins: u32) {
    if state.failed.get() != 0 {
        return;
    }
    let seq = state.seq.get().wrapping_add(1);
    let ok = state.wait_for_credit(control, seq, spins);
    if thread::threadIdx_x() != 0 {
        return;
    }
    if !ok {
        state.failed.set(1);
        return;
    }
    let at = state.slot_of(seq);
    let slot = &control.slots[at];
    slot.order.op.store(op, Relaxed);
    slot.order.flags.store(flags, Relaxed);
    slot.order.count.store(rows as u64 * HIDDEN as u64, Relaxed);
    slot.order.width.store(4, Relaxed);
    slot.order.extra.store(rows, Relaxed);
    control.seq.store(seq, Relaxed);
    state.seq.set(seq);
    state.wave_seq.set(seq);
    state.wave_slot.set(at as u32);
    state.wave_op.set(op);
    state.wave_rows.set(rows);
    state.op[at].set(op);
    state.flags[at].set(flags);
    state.rows[at].set(rows);
    fence::threadfence_system();
    slot.ready.0.store(seq, Release);
}
