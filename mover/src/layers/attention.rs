//! The first half of a layer: each row reads the last 128 tokens of its slot, and compressed entries that stand for
//! older ones. `src/runtime/25_attention.cuh`, and those parts of `23_cqsp_comm.cuh` and `24_engram_kv_write.cuh` that
//! it calls. Nothing of it is here yet.

use super::{Halves, Rows};
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::not_ported;
use crate::pass::Pass;
use crate::ring::Sent;
use crate::slots::Slots;
use crate::weights::Weights;

/// What attention has on the GPU for itself, such as `d_q_local` and `d_comp_topk`.
pub struct Attention {
    /// How many entries each row has chosen, and among how many. They start at zero with the row's token.
    /// `d_comp_topk_n` and `d_cand_count`.
    pub chosen: Buffer<u32>,
    pub candidates: Buffer<u32>,
}

impl Attention {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        Ok(Self { chosen: device.zeros("d_comp_topk_n", most)?, candidates: device.zeros("d_cand_count", most)? })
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
