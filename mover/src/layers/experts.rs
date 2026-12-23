//! The second half of a layer: a matrix product that is the same for all rows, and six experts for each row.
//! `src/runtime/26_moe.cuh`. Nothing of it is here yet.

use super::{Halves, Rows};
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::long::experts::Pairs;
use crate::not_ported;
use crate::pass::Pass;
use crate::ring::Sent;
use crate::weights::Weights;

/// What the experts have on the GPU for themselves, such as `d_moe_act_fp8` and `d_pair_slot`.
pub struct Experts {
    /// The sorted pairs of a prompt's rows and their experts.
    pub pairs: Pairs,
}

impl Experts {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        Ok(Self { pairs: Pairs::new(device, most)? })
    }

    /// Reads `rows.input` and `rows.codes`, and leaves the sum over all ranks in `rows.output`. `run_moe_sublayer`.
    pub fn run(
        &mut self, _on: On<'_>, _half: Halves, _weights: &Weights, _pass: &mut Pass, _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("the experts")
    }

    /// The same for a few rows of slots that write, as `Attention::run_few`.
    pub fn run_few(
        &mut self, on: On<'_>, half: Halves, _weights: &Weights, _pass: &mut Pass, _rows: &mut Rows,
    ) -> Result<Sent> {
        not_ported!("the experts in decode passes")?;
        Sent::of(on.ring, half.rows(), true)
    }
}
