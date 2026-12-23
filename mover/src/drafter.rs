//! The small model that guesses the next tokens of a slot. `src/runtime/30_dspark_window.cuh`, `31_dspark_body.cuh`,
//! `32_dspark_draft.cuh`, those parts of `33_verify.cuh` that it calls, and `stage_dspark_seed` of `37_early_work.cuh`.
//! Nothing of it is here yet.

use crate::device::Device;
use crate::error::Result;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Drafting};

pub struct Drafter {}

impl Drafter {
    pub fn new(_device: &Device, _most: usize) -> Result<Self> {
        Ok(Self {})
    }
}

/// `Order::Draft`. `draft_dspark_block`.
pub fn draft(_all: &mut Loaded, _count: u32, _slots: &[Drafting]) -> Result<Answer> {
    not_ported!("drafting")
}

/// Puts rows of the last pass into the windows of their slots: a slot, its first row in the pass, the position of that,
/// and how many rows. It may only note them, and do it before the next draft. `defer_dspark_window_from_batch`.
pub fn take_rows(_all: &mut Loaded, _rows: &[(u32, u32, u32, u32)]) -> Result<()> {
    not_ported!("the drafter's window")
}
