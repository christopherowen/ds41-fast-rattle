//! The kernels that copy and check a slot's state: the entries of its pages, its window, its 2:1 carry and
//! its last hidden state. Values are copied as integers, so that a NaN keeps its bits.
//!
//! The paths and lines are those of ds41-fast's src/runtime and include, at the commit in upstreams.json.

use crate::{Check, Quad, bf16, float, join, of_e4m3};
use cuda_core::{CudaContext, DeviceBuffer, DeviceCopy, LaunchConfig1D, LaunchConfig2D};
use cuda_device::atomic::{AtomicOrdering::Relaxed, SystemAtomicU32};
use cuda_device::{
    SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, programmatic_dependent_launch,
    thread, verify, warp,
};
use ds41_common::{let_the_next_kernel_start, wait_for_the_kernel_before};
use std::error::Error;
use std::sync::Arc;

const LAYERS: usize = 40;
const WINDOW: usize = 128;
const DIM: usize = 512;
const HIDDEN: usize = 5120;
/// Rows of the window that a snapshot keeps.
const SNAP: usize = 9;
/// Even positions that a verify pass records.
const EVEN: usize = 8;

/// `DistributedArgmaxCandidate`: a score's bits, a token and four zero bytes.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Candidate(pub u64, pub u32, pub u32);

/// The body of `pack_candidates`.
macro_rules! pack_candidates {
    ($scores:ident, $ids:ident, $out:ident, $fault:ident, $cleared:ident, $faults:ident, $fault_at:ident, $cleared_at:ident, $slots:ident, $positions:ident) => {{
        let row = thread::blockIdx_x() as usize * 32 + thread::threadIdx_x() as usize;
        if row < $out.len() {
            let mut bad = $fault.len() > 0 && $fault[0].load(Relaxed) > $cleared;
            if !bad && row < $slots.len() {
                let slot = $slots[row] as usize;
                if slot < $faults.len()
                    && slot < $cleared_at.len()
                    && $faults[slot].load(Relaxed) > $cleared_at[slot].load(Relaxed)
                {
                    let position = if row < $positions.len() { $positions[row] } else { u32::MAX };
                    bad = slot >= $fault_at.len()
                        || position > i32::MAX as u32
                        || $fault_at[slot].load(Relaxed) <= position;
                }
            }
            let score = if bad { 0x7FF0_0000_0000_0000 } else { $scores[row] };
            $out[row] = Candidate(score, $ids[row], 0);
        }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[inline(always)]
    pub fn of_scale(scale: u32) -> f32 {
        f32::from_bits(if scale == 255 { 0 } else if scale == 0 { 0x0040_0000 } else { scale << 23 })
    }

    /// `rt_fork_copy_single_comp_entry_kernel` (18_dspark_kernels.cuh:1167): copies one of the 64 entries of a
    /// page to the same place in another page. `table[from]` and `table[to]` name the pages, or are too large if there
    /// is none. The host works out these two places and the entry: were the entry a remainder taken here, Lean could
    /// not tell the two parts of an index page apart. An empty pool stands for a null pointer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        from < table.len(), to < table.len(), entry < 64,
    ))]
    #[verify(no_oob_idx(table, key, fp4, wide, index), disjoint_writes(key, fp4, wide, index))]
    pub fn copy_entry(
        table: &[u32], key: &mut [u32], fp4: &mut [u32], wide: &mut [u32], index: &mut [u32],
        from: u32, to: u32, entry: u32,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let (from, to) = (table[from as usize] as usize, table[to as usize] as usize);
        let entry = entry as usize;
        let lane = thread::threadIdx_x() as usize;
        if from < key.len() / 16384 && to < key.len() / 16384 {
            key[to * 16384 + entry * 256 + lane] = key[from * 16384 + entry * 256 + lane];
        }
        if lane < 72 && from < fp4.len() / 4608 && to < fp4.len() / 4608 {
            fp4[to * 4608 + entry * 72 + lane] = fp4[from * 4608 + entry * 72 + lane];
        }
        if lane < 64 && from < wide.len() / 4096 && to < wide.len() / 4096 {
            wide[to * 4096 + entry * 64 + lane] = wide[from * 4096 + entry * 64 + lane];
        }
        if lane < 17 && from < index.len() / 1088 && to < index.len() / 1088 {
            let word = if lane < 16 { entry * 16 + lane } else { 1024 + entry };
            index[to * 1088 + word] = index[from * 1088 + word];
        }
    }

    /// `rt_fork_commit_win_ring_kernel` (18_dspark_kernels.cuh:1182): copies the rows of `count` positions from one
    /// slot's window to another's. A block is a layer.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ring.len() >= 2621440 * from + 2621440, ring.len() >= 2621440 * to + 2621440, 40 <= grid.x,
    ))]
    #[verify(no_oob_idx(ring), disjoint_writes(ring))]
    pub fn commit_win_ring(ring: &mut [u16], from: u32, to: u32, position: u32, count: u32) {
        let _ = launch;
        let layer = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if layer >= LAYERS {
            return;
        }
        let source = from as usize * (LAYERS * WINDOW * DIM) + layer * (WINDOW * DIM);
        let target = to as usize * (LAYERS * WINDOW * DIM) + layer * (WINDOW * DIM);
        let mut row = 0u32;
        while row < count {
            let at = (position.wrapping_add(row) & 127) as usize * DIM;
            let mut half = 0usize;
            while half < 2 {
                let d = half * 256 + lane;
                ring[target + at + d] = ring[source + at + d];
                half += 1;
            }
            row += 1;
        }
    }

    /// `rt_kv_win_ring_snapshot_kernel` (18_dspark_kernels.cuh:172). A block is a row of a layer. The C++ gives
    /// such a row two blocks, in a grid of three dimensions, which the verifier does not take.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows <= 9, ring.len() >= 2621440 * slot + 2621440, saved.len() >= 184320 * slot + 184320, 40 * rows <= grid.x,
        40 * rows <= grid.x,
    ))]
    #[verify(no_oob_idx(ring, saved), disjoint_writes(saved))]
    pub fn snapshot_win_ring(ring: &[u16], saved: &mut [u16], slot: u32, base: u32, rows: u32) {
        let _ = launch;
        let block = thread::blockIdx_x();
        let row = block / LAYERS as u32;
        let layer = (block % LAYERS as u32) as usize;
        if row >= rows {
            return;
        }
        let at = (base.wrapping_add(row) & 127) as usize;
        let of = slot as usize * LAYERS + layer;
        let lane = thread::threadIdx_x() as usize;
        let mut half = 0usize;
        while half < 2 {
            let d = half * 256 + lane;
            saved[(of * SNAP + row as usize) * DIM + d] = ring[(of * WINDOW + at) * DIM + d];
            half += 1;
        }
    }

    /// `rt_kv_win_ring_restore_kernel` (18_dspark_kernels.cuh:261), with the blocks of `snapshot_win_ring`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        ring.len() >= 2621440 * slot + 2621440, saved.len() >= 184320 * slot + 184320, 40 * rows <= grid.x,
        40 * rows <= grid.x,
    ))]
    #[verify(no_oob_idx(ring, saved), disjoint_writes(ring))]
    pub fn restore_win_ring(saved: &[u16], ring: &mut [u16], slot: u32, base: u32, length: u32, rows: u32) {
        let _ = launch;
        let block = thread::blockIdx_x();
        let row = block / LAYERS as u32;
        let layer = (block % LAYERS as u32) as usize;
        if row >= rows || rows > SNAP as u32 {
            return;
        }
        let position = length.wrapping_add(row);
        let from = position.wrapping_sub(base);
        if from >= SNAP as u32 {
            return;
        }
        let at = (position & 127) as usize;
        let of = slot as usize * LAYERS + layer;
        let lane = thread::threadIdx_x() as usize;
        let mut half = 0usize;
        while half < 2 {
            let d = half * 256 + lane;
            ring[(of * WINDOW + at) * DIM + d] = saved[(of * SNAP + from as usize) * DIM + d];
            half += 1;
        }
    }

    /// `rt_kv_spec_snapshot_batch_kernel` (18_dspark_kernels.cuh:190). The grid is 41 x slots, and `rows` is over 9
    /// for a slot that takes no part. The C++ has a list of slots instead, but nothing tells Lean that no slot
    /// is in it twice. A block has a thread for each word of a snapshot, where the C++ loops over 256.
    #[kernel(launch_context = launch)]
    #[launch_bounds(576)]
    #[launch_contract(domain = 2, coordinates = u32, block = (576, 1, 1), requires = (
        bases.len() == slots, rows.len() == slots, base_of.len() == slots,
        ring.len() == 327680 * slots, saved.len() == 23040 * slots,
        key.len() == 384 * slots, score.len() == 384 * slots, at.len() == 3 * slots,
        saved_key.len() == 384 * slots, saved_score.len() == 384 * slots, saved_at.len() == 3 * slots,
        even_at.len() == 24 * slots, 41 <= grid.x, slots <= grid.y,
    ))]
    #[verify(
        no_oob_idx(bases, rows, ring, key, score, at, saved, saved_key, saved_score, saved_at, base_of, even_at),
        disjoint_writes(saved, saved_key, saved_score, saved_at, base_of, even_at),
    )]
    pub fn snapshot_slots(
        bases: &[u32], rows: &[u32],
        ring: &[Quad], key: &[Quad], score: &[Quad], at: &[u32],
        saved: &mut [Quad], saved_key: &mut [Quad], saved_score: &mut [Quad], saved_at: &mut [u32],
        base_of: &mut [u32], even_at: &mut [u32],
        slots: u32,
    ) {
        let _ = launch;
        let slot = thread::blockIdx_y() as usize;
        let part = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if slot >= slots as usize || part > LAYERS {
            return;
        }
        let base = bases[slot];
        let count = rows[slot];
        if count > 9 {
            return;
        }
        if part < LAYERS {
            let layer = slot * LAYERS + part;
            if lane < count as usize * 64 {
                let row = (base.wrapping_add(lane as u32 / 64) & 127) as usize;
                saved[layer * 576 + lane] = ring[layer * 8192 + row * 64 + lane % 64];
            }
        } else {
            if lane < 384 {
                saved_key[slot * 384 + lane] = key[slot * 384 + lane];
                saved_score[slot * 384 + lane] = score[slot * 384 + lane];
            }
            if lane < 3 {
                saved_at[slot * 3 + lane] = at[slot * 3 + lane];
            }
            if lane == 0 {
                base_of[slot] = base;
            }
            if lane < 24 {
                even_at[slot * 24 + lane] = u32::MAX;
            }
        }
    }

    /// `rt_kv_restore_carry_kernel` (18_dspark_kernels.cuh:360): the 2:1 carry of a slot cut to `length`, from the
    /// snapshot or from the even positions of the draft. Three blocks, one to a source.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        slot < slots,
        saved_key.len() == 1536 * slots, saved_score.len() == 1536 * slots, saved_at.len() == 3 * slots,
        even_key.len() == 12288 * slots, even_score.len() == 12288 * slots, even_at.len() == 24 * slots,
        key.len() == 1536 * slots, score.len() == 1536 * slots, at.len() == 3 * slots, 3 <= grid.x,
    ))]
    #[verify(
        no_oob_idx(saved_key, saved_score, saved_at, even_key, even_score, even_at, key, score, at, KEPT),
        no_data_race(KEPT), disjoint_writes(key, score, at), uniform_barriers,
    )]
    pub fn restore_carry(
        saved_key: &[u32], saved_score: &[u32], saved_at: &[u32],
        even_key: &[u32], even_score: &[u32], even_at: &[u32],
        key: &mut [u32], score: &mut [u32], at: &mut [u32],
        slots: u32, slot: u32, length: u32,
    ) {
        static mut KEPT: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = (launch, slots);
        let source = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if source >= 3 {
            return;
        }
        let row = slot as usize * 3 + source;
        let wanted = length.wrapping_sub(1);
        let wants = length & 1 == 1;
        // Only the thread that writes the position may read it: `disjoint_writes` covers reads too, and it
        // gives no credit for a barrier.
        if lane == 0 {
            KEPT[0] = (at[row] == wanted) as u32;
        }
        thread::sync_threads();
        let kept = wants && KEPT[0] != 0;
        let saved = wants && saved_at[row] == wanted;
        let mut even = 0usize;
        while even < EVEN && even_at[row * EVEN + even] != wanted {
            even += 1;
        }
        let found = wants && even < EVEN;
        if !kept && (saved || found) {
            let mut half = 0usize;
            while half < 2 {
                let d = half * 256 + lane;
                let (part, points) = if saved {
                    (saved_key[row * DIM + d], saved_score[row * DIM + d])
                } else {
                    let of = (row * EVEN + even % EVEN) * DIM + d;
                    (even_key[of], even_score[of])
                };
                key[row * DIM + d] = part;
                score[row * DIM + d] = points;
                half += 1;
            }
        }
        thread::sync_threads();
        if lane == 0 {
            at[row] = if kept || saved || found { wanted } else { u32::MAX };
        }
    }

    /// `rt_fork_commit_carry_from_spec_even_kernel` (18_dspark_kernels.cuh:1200). Three blocks, one to a source.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        from != to, from < slots, to < slots,
        even_key.len() == 12288 * slots, even_score.len() == 12288 * slots, even_at.len() == 24 * slots,
        key.len() == 1536 * slots, score.len() == 1536 * slots, at.len() == 3 * slots, 3 <= grid.x,
    ))]
    #[verify(
        no_oob_idx(even_key, even_score, even_at, key, score, at),
        disjoint_writes(key, score, at), uniform_barriers,
    )]
    pub fn commit_carry(
        even_key: &[u32], even_score: &[u32], even_at: &[u32],
        key: &mut [u32], score: &mut [u32], at: &mut [u32],
        slots: u32, from: u32, to: u32, wanted: u32,
    ) {
        let _ = (launch, slots);
        let source = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if source >= 3 {
            return;
        }
        let of = from as usize * 3 + source;
        let row = to as usize * 3 + source;
        let mut even = 0usize;
        while even < EVEN && even_at[of * EVEN + even] != wanted {
            even += 1;
        }
        let held = even < EVEN || at[of] == wanted;
        if held {
            let mut half = 0usize;
            while half < 2 {
                let d = half * 256 + lane;
                let (part, points) = if even < EVEN {
                    (even_key[(of * EVEN + even) * DIM + d], even_score[(of * EVEN + even) * DIM + d])
                } else {
                    (key[of * DIM + d], score[of * DIM + d])
                };
                key[row * DIM + d] = part;
                score[row * DIM + d] = points;
                half += 1;
            }
        }
        thread::sync_threads();
        if lane == 0 {
            at[row] = if held { wanted } else { u32::MAX };
        }
    }

    /// `rt_gather_slots_last_hidden_h4_kernel` (35_slot_state.cuh:918): each row's last hidden state into the first
    /// of its four streams, and zeros into the others.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        slots.len() == count, hidden.len() == 1280 * rows, streams.len() == 5120 * count,
        mix.len() == 4 * count, count <= grid.x,
    ))]
    #[verify(no_oob_idx(hidden, slots, streams, mix), disjoint_writes(streams, mix))]
    pub fn gather_hidden(hidden: &[u64], slots: &[u32], streams: &mut [u64], mix: &mut [f32], rows: u32, count: u32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= count as usize {
            return;
        }
        let slot = slots[row];
        if slot >= rows {
            return;
        }
        if lane < 4 {
            mix[row * 4 + lane] = if lane == 0 { 1.0 } else { 0.0 };
        }
        let mut stream = 0usize;
        while stream < 4 {
            let mut step = 0usize;
            while step < 5 {
                let d = step * 256 + lane;
                streams[row * 5120 + stream * 1280 + d] =
                    if stream == 0 { hidden[slot as usize * 1280 + d] } else { 0 };
                step += 1;
            }
            stream += 1;
        }
    }

    /// `rt_kv_win_mxfp8_dequant_to_bf16_kernel` (ds41_prefill_cqsp64_enc.cuh:1103), in the arithmetic that the C++
    /// has for compilers without PTX 9.2's scaled conversion. A NaN code may give another NaN than that one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        packed.len() == 33 * rows, values.len() == 64 * rows, rows <= 8 * grid.x,
    ))]
    #[verify(no_oob_idx(packed, values), disjoint_writes(values))]
    pub fn unpack_window(packed: &[u128], values: &mut [Quad], rows: u32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize * 8 + thread::threadIdx_x() as usize / 32;
        if row >= rows as usize {
            return;
        }
        let lane = thread::threadIdx_x() as usize % 32;
        let codes = packed[row * 33 + lane];
        let scales = packed[row * 33 + 32];
        let scale = of_scale((scales >> (lane / 2 * 8)) as u32 & 0xFF);
        let mut half = 0usize;
        while half < 2 {
            let codes = (codes >> (half * 64)) as u64;
            let (a, b) = (codes as u32, (codes >> 32) as u32);
            let (x0, x1) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(a as u16));
            let (x2, x3) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2((a >> 16) as u16));
            let (x4, x5) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2(b as u16));
            let (x6, x7) = convert::cvt_f32x2_f16x2(convert::cvt_rn_f16x2_e4m3x2((b >> 16) as u16));
            values[row * 64 + lane * 2 + half] = Quad(
                convert::cvt_bf16x2_f32(x0 * scale, x1 * scale),
                convert::cvt_bf16x2_f32(x2 * scale, x3 * scale),
                convert::cvt_bf16x2_f32(x4 * scale, x5 * scale),
                convert::cvt_bf16x2_f32(x6 * scale, x7 * scale),
            );
            half += 1;
        }
    }

    /// `rt_row_fault_kernel` (16_lm_head.cuh:158): 1 for a row that has a NaN or an infinity, or only zeros. The
    /// C++ votes in the block. Here each warp does, and then the first thread joins the eight results.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        hidden.len() == 5120 * faults.len(), faults.len() <= grid.x,
    ))]
    #[verify(no_oob_idx(hidden, faults, SEEN), no_data_race(SEEN), disjoint_writes(faults), uniform_barriers)]
    pub fn find_faults(hidden: &[u16], faults: &mut [u32]) {
        static mut SEEN: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= faults.len() {
            return;
        }
        let mut seen = 0u32;
        let mut step = 0usize;
        while step < 20 {
            let bits = hidden[row * HIDDEN + step * 256 + lane] as u32 & 0x7FFF;
            seen |= (bits >= 0x7F80) as u32 | ((bits != 0) as u32) << 1;
            step += 1;
        }
        let seen = warp::redux_sync_or(u32::MAX, seen);
        if lane % 32 == 0 {
            SEEN[lane / 32] = seen;
        }
        thread::sync_threads();
        if lane == 0 {
            let seen = SEEN[0] | SEEN[1] | SEEN[2] | SEEN[3] | SEEN[4] | SEEN[5] | SEEN[6] | SEEN[7];
            faults[row] = (seen != 2) as u32;
        }
    }

    /// `rt_lm_head_pack_arg_cands_kernel` (16_lm_head.cuh:123). An empty slice stands for a null
    /// pointer. The host and kernels on other streams use the words about faults at the same time.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        scores.len() == out.len(), ids.len() == out.len(), out.len() <= 32 * grid.x,
    ))]
    #[verify(no_oob_idx(scores, ids, fault, faults, fault_at, cleared_at, slots, positions, out), disjoint_writes(out))]
    pub fn pack_candidates(
        scores: &[u64], ids: &[u32], out: &mut [Candidate],
        fault: &[SystemAtomicU32], cleared: u32, faults: &[SystemAtomicU32], fault_at: &[SystemAtomicU32],
        cleared_at: &[SystemAtomicU32], slots: &[u32], positions: &[u32],
    ) {
        let _ = launch;
        pack_candidates!(scores, ids, out, fault, cleared, faults, fault_at, cleared_at, slots, positions);
    }

    /// `pack_candidates` for a launch while the kernel before still runs. It waits for that, and lets the next one start.
    #[kernel(launch_context = launch)]
    #[programmatic_dependent_launch]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        scores.len() == out.len(), ids.len() == out.len(), out.len() <= 32 * grid.x,
    ))]
    #[verify(
        no_oob_idx(scores, ids, fault, faults, fault_at, cleared_at, slots, positions, out),
        disjoint_writes(out),
        uniform_barriers,
    )]
    pub fn pack_candidates_early(
        scores: &[u64], ids: &[u32], out: &mut [Candidate],
        fault: &[SystemAtomicU32], cleared: u32, faults: &[SystemAtomicU32], fault_at: &[SystemAtomicU32],
        cleared_at: &[SystemAtomicU32], slots: &[u32], positions: &[u32],
    ) {
        let _ = launch;
        wait_for_the_kernel_before();
        pack_candidates!(scores, ids, out, fault, cleared, faults, fault_at, cleared_at, slots, positions);
        let_the_next_kernel_start();
    }
}

/// Runs each kernel on random state, and compares what it leaves in memory with plain loops on the CPU.
pub(crate) fn check(ctx: &Arc<CudaContext>, check: &mut Check) -> Result<(), Box<dyn Error>> {
    let stream = ctx.default_stream();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;
    let one = LaunchConfig1D::new(1, 256, 0);

    // Entry 37 of page 2 goes to page 0.
    let mut copy = |name: &str, page: usize, places: &[(usize, usize)]| -> Result<_, Box<dyn Error>> {
        let mut words = check.words(3 * page);
        let on_gpu = check.give(&format!("{name}.before"), &words)?;
        for &(at, count) in places {
            words.copy_within(2 * page + at..2 * page + at + count, at);
        }
        Ok((on_gpu, words))
    };
    let (mut fp4, fp4_after) = copy("entry.fp4", 4608, &[(37 * 72, 72)])?;
    let (mut index, index_after) = copy("entry.index", 1088, &[(37 * 16, 16), (1024 + 37, 1)])?;
    let (mut key, key_after) = copy("entry.key", 16384, &[(37 * 256, 256)])?;
    let (mut wide, wide_after) = copy("entry.wide", 4096, &[(37 * 64, 64)])?;
    // Only the second page of source 3 is there, for either slot.
    let mut table = [u32::MAX; 16];
    (table[7], table[15]) = (0, 2);
    let on_table = check.give("entry.table", &table)?;
    let launch = module.prepare_copy_entry(one)?;
    module.copy_entry(&stream, &launch, &on_table, &mut key, &mut fp4, &mut wide, &mut index, 15, 7, 37)?;
    check.same("entry.fp4", &fp4, &fp4_after)?;
    check.same("entry.index", &index, &index_after)?;
    check.same("entry.key", &key, &key_after)?;
    check.same("entry.wide", &wide, &wide_after)?;

    // Four rows of slot 1 go to slot 0, across the window's end. Then slot 1 keeps five rows, and three
    // of them come back over what the commit's source has become.
    const RING: usize = LAYERS * WINDOW * DIM;
    let mut ring = check.halves(2 * RING);
    let mut saved = check.halves(2 * LAYERS * SNAP * DIM);
    let mut on_ring = check.give("ring.before", &ring)?;
    let mut on_saved = check.give("ring.saved.before", &saved)?;
    let shape = LaunchConfig1D::new(LAYERS as u32, 256, 0);
    module.commit_win_ring(&stream, &module.prepare_commit_win_ring(shape)?, &mut on_ring, 1, 0, 4094, 4)?;
    for layer in 0..LAYERS {
        for row in [126, 127, 0, 1] {
            let at = (layer * WINDOW + row) * DIM;
            ring.copy_within(RING + at..RING + at + DIM, at);
        }
    }
    check.same("ring.commit", &on_ring, &ring)?;
    let shape = LaunchConfig1D::new(5 * LAYERS as u32, 256, 0);
    let launch = module.prepare_snapshot_win_ring(shape)?;
    module.snapshot_win_ring(&stream, &launch, &on_ring, &mut on_saved, 1, 125, 5)?;
    for layer in LAYERS..2 * LAYERS {
        for row in 0..5 {
            let (at, of) = ((layer * SNAP + row) * DIM, (layer * WINDOW + (125 + row) % WINDOW) * DIM);
            saved[at..at + DIM].copy_from_slice(&ring[of..of + DIM]);
        }
    }
    check.same("ring.saved", &on_saved, &saved)?;
    let mut ring = check.halves(2 * RING);
    let mut on_ring = check.give("ring.later", &ring)?;
    let shape = LaunchConfig1D::new(3 * LAYERS as u32, 256, 0);
    let launch = module.prepare_restore_win_ring(shape)?;
    module.restore_win_ring(&stream, &launch, &on_saved, &mut on_ring, 1, 125, 127, 3)?;
    for layer in LAYERS..2 * LAYERS {
        for row in 2..5 {
            let (at, of) = ((layer * WINDOW + (125 + row) % WINDOW) * DIM, (layer * SNAP + row) * DIM);
            ring[at..at + DIM].copy_from_slice(&saved[of..of + DIM]);
        }
    }
    check.same("ring.restored", &on_ring, &ring)?;

    // Slots 0 and 2 take a snapshot, and slot 1 none.
    const SLOTS: usize = 3;
    let (bases, rows) = ([125u32, 7, 300], [9u32, u32::MAX, 4]);
    let ring = check.quads(SLOTS * LAYERS * WINDOW * 64);
    let (key, score) = (check.quads(SLOTS * 384), check.quads(SLOTS * 384));
    let at = check.words(SLOTS * 3);
    let mut saved = check.quads(SLOTS * LAYERS * SNAP * 64);
    let (mut saved_key, mut saved_score) = (check.quads(SLOTS * 384), check.quads(SLOTS * 384));
    let mut saved_at = check.words(SLOTS * 3);
    let (mut base_of, mut even_at) = (check.words(SLOTS), check.words(SLOTS * 24));
    let mut on_saved = check.give("batch.saved.before", &saved)?;
    let mut on_saved_key = check.give("batch.key.before", &saved_key)?;
    let mut on_saved_score = check.give("batch.score.before", &saved_score)?;
    let mut on_saved_at = check.give("batch.at.before", &saved_at)?;
    let mut on_base_of = check.give("batch.base.before", &base_of)?;
    let mut on_even_at = check.give("batch.even.before", &even_at)?;
    module.snapshot_slots(
        &stream,
        &module.prepare_snapshot_slots(LaunchConfig2D::new((LAYERS as u32 + 1, SLOTS as u32), (576, 1), 0))?,
        &DeviceBuffer::from_host(&stream, &bases)?,
        &DeviceBuffer::from_host(&stream, &rows)?,
        &check.give("batch.ring", &ring)?,
        &check.give("batch.key.live", &key)?,
        &check.give("batch.score.live", &score)?,
        &check.give("batch.at.live", &at)?,
        &mut on_saved,
        &mut on_saved_key,
        &mut on_saved_score,
        &mut on_saved_at,
        &mut on_base_of,
        &mut on_even_at,
        SLOTS as u32,
    )?;
    for slot in [0, 2] {
        for layer in slot * LAYERS..(slot + 1) * LAYERS {
            for row in 0..rows[slot] as usize {
                let from = (bases[slot] as usize + row) % WINDOW;
                let (at, of) = ((layer * SNAP + row) * 64, (layer * WINDOW + from) * 64);
                saved[at..at + 64].copy_from_slice(&ring[of..of + 64]);
            }
        }
        saved_key[slot * 384..][..384].copy_from_slice(&key[slot * 384..][..384]);
        saved_score[slot * 384..][..384].copy_from_slice(&score[slot * 384..][..384]);
        saved_at[slot * 3..][..3].copy_from_slice(&at[slot * 3..][..3]);
        base_of[slot] = bases[slot];
        even_at[slot * 24..][..24].fill(u32::MAX);
    }
    check.same("batch.saved", &on_saved, &saved)?;
    check.same("batch.key", &on_saved_key, &saved_key)?;
    check.same("batch.score", &on_saved_score, &saved_score)?;
    check.same("batch.at", &on_saved_at, &saved_at)?;
    check.same("batch.base", &on_base_of, &base_of)?;
    check.same("batch.even", &on_even_at, &even_at)?;

    // Slot 1 has a source whose carry is still right, one to take from the snapshot and one from the sixth
    // even position. Slot 0 has none, and must lose its positions. Then slot 1's carries go to slot 0: from
    // the even positions, from the live carry, and not at all.
    const CARRY: usize = 3 * DIM;
    let (saved_key, saved_score) = (check.words(2 * CARRY), check.words(2 * CARRY));
    let (even_key, even_score) = (check.words(2 * CARRY * EVEN), check.words(2 * CARRY * EVEN));
    let (mut key, mut score) = (check.words(2 * CARRY), check.words(2 * CARRY));
    let saved_at = [2u32, 2, 2, 2, 8, 2];
    let mut at = [4u32, 4, 4, 8, 4, 4];
    let mut even_at = [u32::MAX; 6 * EVEN];
    even_at[5 * EVEN + 5] = 8;
    let on_saved_key = check.give("carry.saved_key", &saved_key)?;
    let on_saved_score = check.give("carry.saved_score", &saved_score)?;
    let on_saved_at = check.give("carry.saved_at", &saved_at)?;
    let on_even_key = check.give("carry.even_key", &even_key)?;
    let on_even_score = check.give("carry.even_score", &even_score)?;
    let on_even_at = check.give("carry.even_at", &even_at)?;
    let mut on_key = check.give("carry.key.before", &key)?;
    let mut on_score = check.give("carry.score.before", &score)?;
    let mut on_at = check.give("carry.at.before", &at)?;
    let three = LaunchConfig1D::new(3, 256, 0);
    for (slot, length) in [(1, 9), (0, 7)] {
        module.restore_carry(
            &stream,
            &module.prepare_restore_carry(three)?,
            &on_saved_key,
            &on_saved_score,
            &on_saved_at,
            &on_even_key,
            &on_even_score,
            &on_even_at,
            &mut on_key,
            &mut on_score,
            &mut on_at,
            2,
            slot,
            length,
        )?;
    }
    for (live, saved, even) in [(&mut key, &saved_key, &even_key), (&mut score, &saved_score, &even_score)] {
        live[4 * DIM..5 * DIM].copy_from_slice(&saved[4 * DIM..5 * DIM]);
        live[5 * DIM..6 * DIM].copy_from_slice(&even[(5 * EVEN + 5) * DIM..(5 * EVEN + 6) * DIM]);
    }
    at = [u32::MAX, u32::MAX, u32::MAX, 8, 8, 8];
    check.same("carry.key", &on_key, &key)?;
    check.same("carry.score", &on_score, &score)?;
    check.same("carry.at", &on_at, &at)?;
    let mut even_at = [u32::MAX; 6 * EVEN];
    even_at[3 * EVEN + 2] = 10;
    let live_at = [1u32, 1, 1, 4, 10, 4];
    let on_even_at = check.give("fork.even_at", &even_at)?;
    let mut on_at = check.give("fork.at.before", &live_at)?;
    module.commit_carry(
        &stream,
        &module.prepare_commit_carry(three)?,
        &on_even_key,
        &on_even_score,
        &on_even_at,
        &mut on_key,
        &mut on_score,
        &mut on_at,
        2,
        1,
        0,
        10,
    )?;
    for (live, even) in [(&mut key, &even_key), (&mut score, &even_score)] {
        live[..DIM].copy_from_slice(&even[(3 * EVEN + 2) * DIM..(3 * EVEN + 3) * DIM]);
        live.copy_within(4 * DIM..5 * DIM, DIM);
    }
    check.same("fork.key", &on_key, &key)?;
    check.same("fork.score", &on_score, &score)?;
    check.same("fork.at", &on_at, &[10, 10, u32::MAX, 4, 10, 4])?;

    // The third row's slot does not exist, and the row stays as it is.
    let slots = [2u32, 0, 7, 1];
    let hidden: Vec<u64> = check.longs(3 * HIDDEN / 4);
    let mut streams = check.longs(4 * HIDDEN);
    let mut mix = vec![9.0f32; 16];
    let mut on_streams = check.give("gather.streams.before", &streams)?;
    let mut on_mix = check.give("gather.mix.before", &mix)?;
    module.gather_hidden(
        &stream,
        &module.prepare_gather_hidden(LaunchConfig1D::new(4, 256, 0))?,
        &check.give("gather.hidden", &hidden)?,
        &check.give("gather.slots", &slots)?,
        &mut on_streams,
        &mut on_mix,
        3,
        4,
    )?;
    for (row, &slot) in slots.iter().enumerate().filter(|(_, slot)| **slot < 3) {
        streams[row * HIDDEN..(row + 1) * HIDDEN].fill(0);
        streams[row * HIDDEN..][..HIDDEN / 4].copy_from_slice(&hidden[slot as usize * HIDDEN / 4..][..HIDDEN / 4]);
        mix[row * 4..][..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    }
    check.same("gather.streams", &on_streams, &streams)?;
    check.same("gather.mix", &on_mix, &mix)?;

    // 13 rows of e4m3 under 208 scales, 0 and 255 among them. No code is a NaN, whose bits may differ.
    let mut flat = check.words(13 * 132);
    for (at, word) in flat.iter_mut().enumerate() {
        let bytes = word.to_le_bytes().map(|byte| if byte & 0x7F == 0x7F { byte & 0xF0 } else { byte });
        let scales = std::array::from_fn(|byte| (at / 132 * 16 + at % 4 * 4 + byte + 200) as u8);
        *word = u32::from_le_bytes(if at % 132 < 128 { bytes } else { scales });
    }
    let packed: Vec<u128> = flat.chunks(4).map(join).collect();
    let mut values = DeviceBuffer::<Quad>::zeroed(&stream, 13 * 64)?;
    let launch = module.prepare_unpack_window(LaunchConfig1D::new(2, 256, 0))?;
    module.unpack_window(&stream, &launch, &check.give("window.packed", &packed)?, &mut values, 13)?;
    let byte = |at: usize| (flat[at / 4] >> (at % 4 * 8)) as u8;
    let expected: Vec<u32> = (0..13 * 256)
        .map(|at| {
            let (row, pair) = (at / 256 * 528, at % 256 * 2);
            let scale = kernels::of_scale(byte(row + 512 + pair / 32) as u32);
            let half = |code: usize| bf16(of_e4m3(byte(row + code)) * scale) as u32;
            half(pair) | half(pair + 1) << 16
        })
        .collect();
    let expected: Vec<Quad> = expected.chunks(4).map(Quad::of).collect();
    check.same("window.values", &values, &expected)?;

    // Rows of plain values, zeros of both signs, an infinity, a NaN, and one value that is barely there.
    let mut rows: Vec<u16> = check.halves(6 * HIDDEN).iter().map(|bits| bits & 0xBFFF).collect();
    rows[HIDDEN..2 * HIDDEN].fill(0);
    rows[HIDDEN + 7] = 0x8000;
    rows[2 * HIDDEN + 5000] = 0xFF80;
    rows[3 * HIDDEN + 300] = 0x7FC1;
    rows[4 * HIDDEN..5 * HIDDEN].fill(0x8000);
    rows[4 * HIDDEN + 4999] = 1;
    let mut faults = DeviceBuffer::<u32>::zeroed(&stream, 6)?;
    let launch = module.prepare_find_faults(LaunchConfig1D::new(6, 256, 0))?;
    module.find_faults(&stream, &launch, &check.give("faults.rows", &rows)?, &mut faults)?;
    let expected: Vec<u32> = rows
        .chunks(HIDDEN)
        .map(|row| (row.iter().any(|it| !float(*it).is_finite()) || row.iter().all(|it| float(*it) == 0.0)) as u32)
        .collect();
    check.same("faults.out", &faults, &expected)?;

    // 70 rows over 64 slots, some with a fault that is newer than its clearing and at or before the position.
    let (scores, ids) = (check.longs(70), check.words(70));
    let small = |values: Vec<u32>, limit: u32| -> Vec<u32> { values.iter().map(|it| it % limit).collect() };
    let faults = small(check.words(64), 4);
    let cleared = small(check.words(64), 4);
    let fault_at = small(check.words(64), 50);
    let slots: Vec<u32> = small(check.words(70), 66).iter().map(|it| it.wrapping_sub(1)).collect();
    let positions: Vec<u32> = small(check.words(70), 50).iter().map(|it| it.wrapping_sub(5)).collect();
    let on_scores = check.give("pack.scores", &scores)?;
    let on_ids = check.give("pack.ids", &ids)?;
    let on_faults = check.give("pack.faults", &faults)?.wrap_elem();
    let on_fault_at = check.give("pack.fault_at", &fault_at)?.wrap_elem();
    let on_cleared = check.give("pack.cleared", &cleared)?.wrap_elem();
    let on_slots = check.give("pack.slots", &slots)?;
    let on_positions = check.give("pack.positions", &positions)?;
    let none = DeviceBuffer::<u32>::zeroed(&stream, 0)?;
    let no_word = DeviceBuffer::<u32>::zeroed(&stream, 0)?.wrap_elem();
    let launch = module.prepare_pack_candidates(LaunchConfig1D::new(3, 32, 0))?;
    let mut out = DeviceBuffer::<Candidate>::zeroed(&stream, 70)?;
    module.pack_candidates(
        &stream, &launch, &on_scores, &on_ids, &mut out, &no_word, 0, &on_faults, &on_fault_at, &on_cleared, &on_slots,
        &on_positions,
    )?;
    let packed = |bad: &dyn Fn(usize) -> bool| -> Vec<Candidate> {
        let score = |row: usize| if bad(row) { f64::INFINITY.to_bits() } else { scores[row] };
        (0..70).map(|row| Candidate(score(row), ids[row], 0)).collect()
    };
    let late = |row: usize| {
        let (slot, position) = (slots[row] as usize, positions[row] as i32);
        slot < 64 && faults[slot] > cleared[slot] && (position < 0 || fault_at[slot] <= position as u32)
    };
    check.same("pack.out", &out, &packed(&late))?;
    let fault = DeviceBuffer::from_host(&stream, &[5u32])?.wrap_elem();
    for (cleared, name) in [(4, "pack.all"), (5, "pack.none")] {
        module.pack_candidates(
            &stream, &launch, &on_scores, &on_ids, &mut out, &fault, cleared, &no_word, &no_word, &no_word, &none, &none,
        )?;
        check.same(name, &out, &packed(&|_| cleared == 4))?;
    }
    Ok(())
}
