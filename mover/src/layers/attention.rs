//! The first half of a layer: each row reads the last 128 tokens of its slot, and compressed entries that stand for
//! older ones. `src/runtime/25_attention.cuh`, and those parts of `23_cqsp_comm.cuh` and `24_engram_kv_write.cuh` that
//! it calls. Nothing of it is here yet.

use super::{Halves, Rows};
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::not_ported;
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::Weights;

/// What attention has on the GPU for itself, such as `d_q_local` and `d_comp_topk`.
pub struct Attention {}

impl Attention {
    pub fn new(_device: &Device, _most: usize) -> Result<Self> {
        Ok(Self {})
    }

    /// Reads `rows.codes` with `rows.scales`, and leaves the sum over all ranks in `rows.output`.
    /// `run_attention_sublayer`.
    pub fn run(
        &mut self, _on: On<'_>, _half: Halves, _weights: &Weights, _slots: &mut Slots, _pass: &mut Pass,
        _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("attention")
    }
}
