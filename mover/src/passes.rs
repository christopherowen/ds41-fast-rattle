//! A pass through all layers and the head. `forward_tokens` and what it calls: `src/runtime/27b_prefill_slice.cuh`,
//! `28_prefill_pingpong.cuh`, `29_decode_forward.cuh`, and `sample_from_slots_last_hidden_batch` of
//! `35_slot_state.cuh`. Only what comes before the layers is here yet.

use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Asked, Sampling};

/// What passes have on the GPU for themselves: what the head needs, and the graphs of decode passes.
pub struct Passes {}

impl Passes {
    pub fn new(_device: &Device, _most: usize) -> Result<Self> {
        Ok(Self {})
    }
}

/// `Order::Run`. `work` are the words that rank 0 wrote for all ranks.
pub fn run(all: &mut Loaded, _as_many: bool, asked: &[Asked], work: &[u32]) -> Result<Answer> {
    let work = all.tables.follow(work)?;
    all.slots.save(On { kernels: &all.kernels, stream: &all.stream, ring: &*all.ring }, &work)?;
    all.slots.send(&all.stream, &work)?;
    all.pass.send(&all.stream, &work, asked, all.slots.branched.as_ref())?;
    not_ported!("a pass through the layers")
}

/// `Order::Warm`. `prewarm_prefill_cluster_agreed`.
pub fn warm(_all: &mut Loaded) -> Result<Answer> {
    not_ported!("warming up")
}

/// `Order::Sample`. `sample_from_slots_last_hidden_batch`.
pub fn sample(_all: &mut Loaded, _slots: &[Sampling]) -> Result<Answer> {
    not_ported!("sampling from a slot's last row")
}
