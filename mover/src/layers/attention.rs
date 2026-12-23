//! The first half of a layer: each row reads the last 128 tokens of its slot, and compressed entries that stand for
//! older ones. `src/runtime/25_attention.cuh`, and those parts of `23_cqsp_comm.cuh` and `24_engram_kv_write.cuh` that
//! it calls. Nothing of it is here yet.

use super::{Halves, Rows};
use crate::device::{Device, Stream};
use crate::error::Result;
use crate::kernels::On;
use crate::long::{TOP, plan::Batch, search::Queries};
use crate::memory::{Buffer, Fixed, Read};
use crate::model::{RANKS, SOURCES};
use crate::not_ported;
use crate::pass::Pass;
use crate::ring::Sent;
use crate::slots::Slots;
use crate::weights::{Layer, Weights};
use std::ops::Range;

/// What attention has on the GPU for itself, such as `d_q_local` and `d_comp_topk`.
pub struct Attention {
    /// How many entries each row has chosen, and among how many. They start at zero with the row's token.
    /// `d_comp_topk_n` and `d_cand_count`.
    pub chosen: Buffer<u32>,
    /// These entries, by their number in the slot. `d_comp_topk`.
    pub tops: Buffer<i32>,
    pub candidates: Buffer<u32>,
    /// Where these entries are in `Slots::entries`, for the own rows of a long prompt. A source finds them once for all
    /// layers up to the next one. `d_cqsp64_topk_phys`.
    pub found: Buffer<i32>,
    /// How fast the pairs of numbers at the end of a query turn with the position: 32 for the first two layers, and 32
    /// for all others. `d_rope_freqs`.
    pub speeds: Fixed<f32>,
}

const SPEEDS: usize = 32;

/// `build_rope_freqs`. The first layers turn as the model was made for, and the others as `yarn` does for sixteen times
/// the positions: slow pairs turn sixteen times slower, fast ones as before, and in between there is a ramp.
fn speeds() -> [f32; 2 * SPEEDS] {
    const LONGER: f64 = 16.0;
    let (width, base, made_for) = (2.0 * SPEEDS as f64, 160000f64, 65536.0);
    // The pair that turns so many times over as many positions as the model was made for.
    let pair = |turns: f64| width * (made_for / (turns * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
    let (low, high) = (pair(32.0).floor().max(0.0), pair(1.0).ceil().min(width - 1.0));
    std::array::from_fn(|i| {
        let at = (i % SPEEDS) as f64;
        if i < SPEEDS {
            return (1.0 / 10000f64.powf(2.0 * at / width)) as f32;
        }
        let speed = 1.0 / base.powf(2.0 * at / width);
        let fast = 1.0 - ((at - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
        (speed / LONGER * (1.0 - fast) + speed * fast) as f32
    })
}

impl Attention {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        Ok(Self {
            chosen: device.zeros("d_comp_topk_n", most)?,
            tops: device.zeros("d_comp_topk", most * TOP)?,
            candidates: device.zeros("d_cand_count", most)?,
            found: device.zeros("d_cqsp64_topk_phys", most / RANKS * TOP)?,
            speeds: device.fixed("d_rope_freqs", &speeds())?,
        })
    }

    /// The speeds of a layer.
    pub fn speeds_of(&self, on: &Stream, layer: usize) -> Result<Read<'_, f32>> {
        on.read(&self.speeds, if layer < SOURCES[0] { 0..SPEEDS } else { SPEEDS..2 * SPEEDS })
    }

    /// A source layer of a long prompt makes entries of a batch, whose rows are in `rows.input`. Each rank makes those of
    /// its own rows, and the ring takes them to the others on `side.comm`. `run_kv_source_write` of
    /// `24_engram_kv_write.cuh`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_batch(
        &mut self, _on: On<'_>, _layer: &Layer, _number: usize, _batch: &Batch, _slots: &mut Slots, _pass: &Pass,
        _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("the compressed entries of a long prompt")
    }

    /// Searches among all entries of a slot for some rows of the pass, whose queries are in `rows.shared`, and leaves
    /// the best 512 of each in `tops` and `chosen`. `launch_prefill_mxf4_full_indexer` of `23_cqsp_comm.cuh`.
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self, _on: On<'_>, _own: Range<usize>, _number: usize, _queries: &Queries, _slots: &Slots, _pass: &Pass,
        _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("the search among all entries of a slot")
    }

    /// Reads `rows.codes` with `rows.scales`, and leaves the sum over all ranks in `rows.output`.
    /// `run_attention_sublayer`.
    pub fn run(
        &mut self, _on: On<'_>, _half: Halves, _weights: &Weights, _slots: &mut Slots, _pass: &mut Pass,
        _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("attention")
    }

    /// Compresses the rows from `rows.start` to `rows.end` for all layers from `TRIMS` on, whatever these go on with.
    /// This rank has its own ones in `input`: all, or a block if they are in blocks. `run_kv_source_write` of layer 20.
    pub fn compress(
        &mut self, _on: On<'_>, _which: std::ops::Range<usize>, _form: super::Form, _weights: &Weights,
        _slots: &mut Slots, _pass: &mut Pass, _input: &mut Rows,
    ) -> Result<()> {
        not_ported!("the entries that all layers from 20 on read")
    }

    /// The same for a few rows of slots that write. The sum is still on its way: `Sent` says how, so that the kernel
    /// that waits for it can go on with the streams.
    pub fn run_few(
        &mut self, on: On<'_>, half: Halves, _weights: &Weights, _slots: &mut Slots, _pass: &mut Pass,
        _rows: &mut Rows,
    ) -> Result<Sent> {
        not_ported!("attention in decode passes")?;
        Sent::of(on.ring, half.rows(), false)
    }
}
