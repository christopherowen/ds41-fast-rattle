//! What the drafter keeps of the model's passes: the means of some layers' streams, the last hidden state, and the
//! carry of the compressed keys. The paths and lines are those of ds41-fast's src/runtime.

use cuda_device::atomic::{AtomicOrdering::{Relaxed, Release}, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, ptx_asm, thread,
    verify, warp,
};
use ds41_common::{HIDDEN, let_the_next_kernel_start, put, wait_for_the_kernel_before};

/// Positions in a slot's window.
const WINDOW: usize = 128;
/// Most entries that the indexer picks for a row.
const PICKS: usize = 512;
/// The layer whose picks become the candidates of later ones.
const SOURCE_LAYER: u32 = 20;
/// The size of a head, and of a compressed key.
const HEAD: usize = 512;
/// Even positions that a pass of drafts can record for a slot.
const EVENS: usize = 8;

/// Writes a tap's value for a row to the batch's rows, to the last rows of a prompt, and to the row's slot.
macro_rules! keep {
    ($value:expr, $row:ident, $d:ident, $slots:ident, $batch:ident, $tail:ident, $kept:ident, $batch_rows:ident,
     $taps:ident, $tap:ident, $tail_from:ident) => {{
        let value: u16 = $value;
        let (taps, tap) = ($taps as usize, $tap as usize);
        if !$batch.is_empty() && $row < $batch_rows as usize {
            put!($batch, ($row * taps + tap) * HIDDEN + $d, value);
        }
        if !$tail.is_empty() && $row as i32 >= $tail_from {
            let row = ($row as i32 - $tail_from) as usize;
            if row < WINDOW {
                put!($tail, (row * taps + tap) * HIDDEN + $d, value);
            }
        }
        if !$kept.is_empty() && !$slots.is_empty() && $slots[$row] >= 0 {
            put!($kept, ($slots[$row] as usize * taps + tap) * HIDDEN + $d, value);
        }
    }};
}

/// Sets `$bad` if element `$d` of a row's key or scores is a NaN or an infinity.
macro_rules! look {
    ($bad:ident, $keys:ident, $scores:ident, $row:ident, $width:ident, $d:expr) => {
        $bad |= ($keys[$row * HEAD + $d].to_bits() & 0x7F80_0000 == 0x7F80_0000) as u32;
        if $d < $width as usize {
            let at = $row * $width as usize + $d;
            if at < $scores.len() {
                $bad |= ($scores[at].to_bits() & 0x7F80_0000 == 0x7F80_0000) as u32;
            }
        }
    };
}

/// Lowers a word that the CPU sees too to `value`, if that is less. cuda-oxide's own `fetch_min` leaves out the `.sys`.
#[inline(always)]
fn lower(word: &SystemAtomicU32, value: u32) {
    let _seen: u32;
    // SAFETY: the address is that of an atomic word.
    unsafe {
        ptx_asm!("atom.global.sys.min.u32 %0, [%1], %2;", out("=r") _seen, in("l") word as *const SystemAtomicU32,
            in("r") value, clobber("memory"));
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `rt_capture_mhc_mean_tap_kernel` (18_dspark_kernels.cuh:11): the mean of a row's four streams, for the batch
    /// (`batch`), for the last rows of a prompt (`tail`) and for the row's slot (`kept`). An empty slice gets nothing.
    /// With one tap and only `batch` it is `rt_sp_mhc_mean_tap_local_kernel` (:89).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (streams.len() == 20480 * rows))]
    pub fn mean_tap(
        streams: &[u16], slots: &[i32], mut batch: DisjointSlice<u16>, mut tail: DisjointSlice<u16>,
        mut kept: DisjointSlice<u16>, rows: u32, batch_rows: u32, taps: u32, tap: u32, tail_from: i32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows as usize || d >= HIDDEN {
            return;
        }
        let first = row * (4 * HIDDEN) + d;
        let sum = convert::bf16_to_f32(streams[first])
            + convert::bf16_to_f32(streams[first + HIDDEN])
            + convert::bf16_to_f32(streams[first + 2 * HIDDEN])
            + convert::bf16_to_f32(streams[first + 3 * HIDDEN]);
        let mean = convert::f32_to_bf16_rne(sum * 0.25);
        keep!(mean, row, d, slots, batch, tail, kept, batch_rows, taps, tap, tail_from);
    }

    /// `rt_sp_scatter_taps_kernel` (18_dspark_kernels.cuh:106): what `mean_tap` writes, from means that the ranks
    /// have gathered.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (means.len() == 5120 * rows))]
    pub fn place_taps(
        means: &[u16], slots: &[i32], mut batch: DisjointSlice<u16>, mut tail: DisjointSlice<u16>,
        mut kept: DisjointSlice<u16>, rows: u32, batch_rows: u32, taps: u32, tap: u32, tail_from: i32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows as usize || d >= HIDDEN {
            return;
        }
        keep!(means[row * HIDDEN + d], row, d, slots, batch, tail, kept, batch_rows, taps, tap, tail_from);
    }

    /// `rt_sp_stitch_nbands_bf16_kernel` (18_dspark_kernels.cuh:50): joins the bands of a row, eight values at a time.
    /// The bands come one after another, each with all rows. `width` is that of a band, in eights.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        bands.len() == 640 * rows, joined.len() == 640 * rows,
    ))]
    pub fn join_bands(bands: &[u128], mut joined: DisjointSlice<u128>, rows: u32, width: u32) {
        let _ = launch;
        let (rows, row) = (rows as usize, thread::blockIdx_y() as usize);
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        if row >= rows || at >= HIDDEN as u32 / 8 || width == 0 {
            return;
        }
        let band = at / width;
        let value = bands[(band as usize * rows + row) * width as usize + (at - band * width) as usize];
        put!(joined, row * (HIDDEN / 8) + at as usize, value);
    }

    /// `rt_csa2_indexer_fast_small_ctx_kernel` (18_dspark_kernels.cuh:68): picks all entries of a row that has no more
    /// than the indexer may pick. The layer that the candidates come from also has none of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        picks.len() == 512 * positions.len(), counts.len() == positions.len(),
    ))]
    #[verify(no_oob_idx(positions, picks, counts, candidates), disjoint_writes(picks, counts, candidates))]
    pub fn pick_all(
        positions: &[u32], picks: &mut [u32], counts: &mut [u32], candidates: &mut [u32], layer: u32, ratio: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= positions.len() || ratio == 0 {
            return;
        }
        let count = positions[row].wrapping_add(1) / ratio;
        if lane == 0 {
            counts[row] = count;
            if layer == SOURCE_LAYER && row < candidates.len() {
                candidates[row] = 0;
            }
        }
        if (lane as u32) < count {
            picks[row * PICKS + lane] = lane as u32;
        }
        if lane as u32 + 256 < count {
            picks[row * PICKS + 256 + lane] = lane as u32 + 256;
        }
    }

    /// `rt_csa2_record_spec_even_kernel` (18_dspark_kernels.cuh:281): keeps the compressed key and the scores of each
    /// row at an even position of a pass with drafts, so that the pass can be undone after any of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        keys.len() == 512 * rows, slots.len() == rows, positions.len() == rows, even_scores.len() == even_keys.len(),
        even_keys.len() == 512 * even_positions.len(),
    ))]
    pub fn record_evens(
        keys: &[f32], scores: &[f32], slots: &[u32], positions: &[i32], bases: &[i32],
        mut even_keys: DisjointSlice<f32>,
        mut even_scores: DisjointSlice<f32>, mut even_positions: DisjointSlice<i32>, rows: u32, source: u32, width: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows as usize || d >= HEAD {
            return;
        }
        let position = positions[row];
        if position & 1 != 0 {
            return;
        }
        let slot = slots[row] as usize;
        let base = bases[slot];
        if base < 0 || position < base {
            return;
        }
        let even = (position.wrapping_sub(base) >> 1) as usize;
        if even >= EVENS {
            return;
        }
        let place = (slot * 3 + source as usize) * EVENS + even;
        put!(even_keys, place * HEAD + d, keys[row * HEAD + d]);
        if d < width as usize {
            put!(even_scores, place * HEAD + d, scores[row * width as usize + d]);
        }
        if d == 0 {
            put!(even_positions, place, position);
        }
    }

    /// `rt_csa2_check_even_carry_kernel` (18_dspark_kernels.cuh:317): reports a NaN or an infinity in the compressed
    /// key or the scores of a row at an even position, which a later row will need. One at an odd position passes.
    /// `slots` or `positions` may be empty, and then `slot` and `position` hold for the row. The number of the pass is
    /// in `passes`, or else `pass`.
    ///
    /// Lean can't prove it, because `lower` needs an instruction that cuda-oxide doesn't have.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        keys.len() == 512 * rows,
    ))]
    pub fn check_carry(
        keys: &[f32], scores: &[f32], slots: &[u32], positions: &[i32], rows: u32, width: u32,
        faults: &[SystemAtomicU32], fault_at: &[SystemAtomicU32], passes: &[SystemAtomicU32], pass: u32, slot: u32,
        position: i32,
    ) {
        static mut SEEN: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= rows as usize || faults.len() == 0 {
            return;
        }
        let position = if row < positions.len() { positions[row] } else { position };
        let mut bad = 0u32;
        look!(bad, keys, scores, row, width, lane);
        look!(bad, keys, scores, row, width, lane + 256);
        let bad = warp::redux_sync_or(u32::MAX, if position & 1 == 0 { bad } else { 0 });
        if lane % 32 == 0 {
            unsafe { SEEN[lane / 32] = bad };
        }
        thread::sync_threads();
        // SAFETY: nobody writes it after the barrier.
        let seen = |warp: usize| unsafe { SEEN[warp] };
        if lane == 0 && seen(0) | seen(1) | seen(2) | seen(3) | seen(4) | seen(5) | seen(6) | seen(7) != 0 {
            let slot = if row < slots.len() { slots[row] } else { slot } as usize;
            if slot < faults.len() {
                if slot < fault_at.len() {
                    lower(&fault_at[slot], if position >= 0 { position as u32 } else { 0 });
                    fence::threadfence_system();
                }
                faults[slot].store(if passes.len() > 0 { passes[0].load(Relaxed) } else { pass }, Release);
            }
        }
    }
}

/// `rt_capture_last_hidden_kernel` (18_dspark_kernels.cuh:138): the mix of a row's four streams after the last layer,
/// for the batch and for the row's slot. With `$early` it starts while the kernel before it still runs, waits for it,
/// and lets the next one start before it ends.
macro_rules! last_hidden {
    ($name:ident, $early:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                streams.len() == 20480 * rows, mix.len() == 4 * rows,
            ))]
            pub fn $name(
                streams: &[u16], mix: &[f32], slots: &[i32], mut batch: DisjointSlice<u16>,
                mut kept: DisjointSlice<u16>, rows: u32, batch_rows: u32,
            ) {
                let _ = launch;
                if $early {
                    wait_for_the_kernel_before();
                }
                let row = thread::blockIdx_y() as usize;
                let d = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
                if row < rows as usize && d < HIDDEN {
                    let first = row * (4 * HIDDEN) + d;
                    let sum = mix[row * 4 + 1] * convert::bf16_to_f32(streams[first + HIDDEN]);
                    let sum = mix[row * 4].mul_add(convert::bf16_to_f32(streams[first]), sum);
                    let sum = mix[row * 4 + 2].mul_add(convert::bf16_to_f32(streams[first + 2 * HIDDEN]), sum);
                    let sum = mix[row * 4 + 3].mul_add(convert::bf16_to_f32(streams[first + 3 * HIDDEN]), sum);
                    let value = convert::f32_to_bf16_rne(sum);
                    if !batch.is_empty() && row < batch_rows as usize {
                        put!(batch, row * HIDDEN + d, value);
                    }
                    if !kept.is_empty() && !slots.is_empty() && slots[row] >= 0 {
                        put!(kept, slots[row] as usize * HIDDEN + d, value);
                    }
                }
                if $early {
                    let_the_next_kernel_start();
                }
            }
        }
    };
}
last_hidden!(last_hidden, false);
last_hidden!(last_hidden_early, true);
