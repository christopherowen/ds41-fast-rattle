//! What the drafter keeps of the model's layers, the activations of a dense layer in e4m3, and the mailbox of drafts.

use cuda_device::atomic::{AtomicOrdering::Relaxed, AtomicOrdering::Release, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, convert, cuda_module, fence, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use ds41_common::{Grid, inverse, put};

/// The e4m3 code of a value, after its division by the scale.
macro_rules! code {
    ($value:expr) => {{
        let value = ($value).min(448.0).max(-448.0);
        convert::cvt_rn_satfinite_e4m3x2_f32(value, value) as u32 & 0xFF
    }};
}

/// Four bf16 values of eight lanes that share 32: their e4m3 codes, and the ue8m0 scale of the 32.
macro_rules! quantize {
    ($words:expr) => {{
        let words = $words;
        let (a, b) = convert::cvt_f32x2_bf16x2(words as u32);
        let (c, d) = convert::cvt_f32x2_bf16x2((words >> 32) as u32);
        let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
        most = most.max(warp::shuffle_xor_f32(most, 1));
        most = most.max(warp::shuffle_xor_f32(most, 2));
        most = most.max(warp::shuffle_xor_f32(most, 4));
        let scale = ((most.max(1e-4) * (1.0 / 448.0)).to_bits() + 0x7F_FFFF) >> 23;
        let by = inverse(scale);
        (code!(a * by) | code!(b * by) << 8 | code!(c * by) << 16 | code!(d * by) << 24, scale as u8)
    }};
}

#[cuda_module]
pub mod taps {
    use super::*;

    /// `rt_act_quant_mxfp8_bf16_kernel<false>` (ds41_tap_quant.cuh:6): rows in e4m3, with a ue8m0 scale for each 32
    /// values.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == codes.len(), codes.len() == 8 * scales.len(),
    ))]
    #[verify(no_oob_idx(x, codes, scales), disjoint_writes(codes, scales), writes_all_elems(codes), uniform_barriers)]
    pub fn quantize_rows(x: &[u64], codes: &mut [u32], scales: &mut [u8]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        let (code, scale) = quantize!(if at < codes.len() { x[at] } else { 0 });
        if at < codes.len() {
            codes[at] = code;
            if at % 8 == 0 {
                scales[at / 8] = scale;
            }
        }
    }

    /// `rt_act_quant_mxfp8_bf16_kernel<true>` (ds41_tap_quant.cuh:6): the same for the chosen rows. `blocks` is the
    /// number of scales in a row. `writes_all_elems` takes Lean too long here, so the contract asks for the blocks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 8 * scales.len(), scales.len() == rows.len() * blocks, blocks > 0, codes.len() <= 128 * grid.x,
    ))]
    #[verify(no_oob_idx(x, rows, codes, scales), disjoint_writes(codes, scales), uniform_barriers)]
    pub fn quantize_chosen_rows(x: &[u64], rows: &[u32], codes: &mut [u32], scales: &mut [u8], blocks: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        let row = at / 8 / blocks as usize;
        let source = if row < rows.len() { rows[row] as usize } else { usize::MAX >> 32 };
        let from = source * (blocks as usize * 8) + (at - row * (blocks as usize * 8));
        let (code, scale) = quantize!(if from < x.len() { x[from] } else { 0 });
        if at < codes.len() {
            codes[at] = code;
            if at % 8 == 0 {
                scales[at / 8] = scale;
            }
        }
    }

    /// `rt_gather_slot_taps_kernel` (ds41_tap_quant.cuh:53): the taps of the chosen slots. `width` is the length of a
    /// slot's taps in 16 bytes, and a row of blocks copies one slot. Lean takes too long over a width that varies.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        out.len() == slots.len() * width, width <= 256 * grid.x, slots.len() <= grid.y,
    ))]
    pub fn gather_taps(taps: &[u128], slots: &[u32], mut out: DisjointSlice<u128, Grid>, width: u32) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row < slots.len() && at < width as usize {
            let (row, slot, width) = (row, slots[row] as usize, width as usize);
            put!(out, row * width + at, taps[slot * width + at]);
        }
    }

    /// `rt_dspark_publish_step_toks_host_kernel` (16_lm_head.cuh:261): a step's draft tokens for the host, and then the
    /// number of steps that it can read. A record has `words` words, the token at `token` and, in one of 12, two
    /// alternatives. The host may read them at any time. The C++ also allows null pointers.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        tokens.len() == others.len(), tokens.len() == thirds.len(), step * rows + rows <= tokens.len(),
    ))]
    pub fn publish_tokens(
        records: &[u32], tokens: &[SystemAtomicU32], others: &[SystemAtomicU32], thirds: &[SystemAtomicU32],
        published: &[SystemAtomicU32], words: u32, token: u32, first: u32, rows: u32, step: u32,
    ) {
        let _ = launch;
        if thread::blockIdx_x() != 0 || published.len() == 0 {
            return;
        }
        let (words, lane) = (words as usize, thread::threadIdx_x() as usize);
        let mut row = lane;
        while row < rows as usize {
            let record = (first as usize + row) * words;
            let at = step as usize * rows as usize + row;
            tokens[at].store(records[record + token as usize], Relaxed);
            others[at].store(if words == 12 { records[record + 1] } else { u32::MAX }, Relaxed);
            thirds[at].store(if words == 12 { records[record + 8] } else { u32::MAX }, Relaxed);
            row += 32;
        }
        thread::sync_threads();
        if lane == 0 {
            fence::threadfence_system();
            published[0].store(step + 1, Release);
        }
    }
}
