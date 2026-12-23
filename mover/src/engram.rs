//! The rows that layers 1 and 14 look up by a token and those before it. They are on the disks of all ranks, and in a
//! cache. `run_engram_layer` of `src/runtime/24_engram_kv_write.cuh`, `run_engram_l14_early` of `37_early_work.cuh`,
//! and `ExternalEngramStore` behind `EngramRuntimeProvider`. Nothing of it is here yet.

use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Rows;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::Answer;
use crate::pass::Pass;
use crate::weights::Weights;

pub struct Engram {}

impl Engram {
    pub fn new(_device: &Device, _most: usize) -> Result<Self> {
        Ok(Self {})
    }

    /// Gets ready what a layer of a decode pass looks up, before the graph that begins with it. `engram_rows` in the
    /// trace, and what `forward_tokens` does around it.
    pub fn bring(&mut self, _on: On<'_>, _layer: usize, _weights: &Weights, _pass: &mut Pass) -> Result<()> {
        not_ported!("the Engram in decode passes")
    }

    /// How `run` adds it in the graph that begins with this layer. What `run` launches there may depend on nothing else
    /// but this and `Alike`.
    pub fn way(&self, _layer: usize) -> u8 {
        0
    }

    /// Adds what a layer looks up to the streams. `run_engram_layer`.
    pub fn run(
        &mut self, _on: On<'_>, _layer: usize, _weights: &Weights, _pass: &mut Pass, _rows: &mut Rows,
    ) -> Result<()> {
        not_ported!("the Engram")
    }
}

/// Starts to read what these tokens will look up.
pub fn ahead(_all: &mut Loaded, _slot: u32, _from: u32, _tokens: &[u32]) -> Result<Answer> {
    not_ported!("reading ahead for the Engram")?;
    Ok(Answer::Done)
}
