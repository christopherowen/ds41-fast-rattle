//! A pass through all layers and the head. `forward_tokens` and what it calls: `src/runtime/27b_prefill_slice.cuh`,
//! `29_decode_forward.cuh`, and `sample_from_slots_last_hidden_batch` of `35_slot_state.cuh`.

mod decode;
mod graphs;
mod prompt;

use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Layers;
use crate::model::{HIDDEN, VOCABULARY};
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Asked, Sampling};
use crate::pass::{Part, Pass};
use crate::weights::Weights;
use crate::work::Kind;
use graphs::Graphs;

/// What passes have on the GPU for themselves: what the head needs, and the graphs of decode passes.
pub struct Passes {
    graphs: Graphs,
}

impl Passes {
    pub fn new(_device: &Device, _most: usize) -> Result<Self> {
        Ok(Self { graphs: Graphs::default() })
    }
}

/// `Order::Run`. `work` are the words that rank 0 wrote for all ranks.
pub fn run(all: &mut Loaded, _as_many: bool, asked: &[Asked], work: &[u32]) -> Result<Answer> {
    let work = all.tables.follow(work)?;
    let on = all.gpu.on();
    all.slots.save(on, &work)?;
    all.slots.send(on.stream, &work)?;
    all.pass.send(on.stream, &work, asked, &all.slots)?;
    match work.kind()? {
        Kind::Decode => decode::run(all, &work),
        Kind::Prompt | Kind::PromptEnd => prompt::run(all, &work, asked),
    }
}

/// The four streams of each row, from its token. The counts of what the rows choose start at zero too.
fn embed(on: On<'_>, weights: &Weights, pass: &Pass, layers: &mut Layers) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (count, program) = (pass.rows(), &kernels.core.small);
    program.embed_tokens(
        stream,
        &*kernels.two([4 * HIDDEN / 256, count], [256, 1], |shape| program.prepare_embed_tokens(shape))?,
        &*pass.read(stream, Part::Tokens)?,
        &*stream.nothing()?,
        &*stream.read(&weights.embed, ..)?,
        &mut *stream.write(&mut layers.rows.streams, ..count * 4 * HIDDEN)?,
        &mut *stream.write(&mut layers.rows.weighed, ..count * 4)?,
        &mut *stream.write(&mut layers.attention.chosen, ..count)?,
        &mut *stream.write(&mut layers.attention.candidates, ..count)?,
        VOCABULARY as u32,
    )?;
    Ok(())
}

/// `Order::Warm`. `prewarm_prefill_cluster_agreed`.
pub fn warm(_all: &mut Loaded) -> Result<Answer> {
    not_ported!("warming up")?;
    Ok(Answer::Done)
}

/// `Order::Sample`. `sample_from_slots_last_hidden_batch`.
pub fn sample(_all: &mut Loaded, _slots: &[Sampling]) -> Result<Answer> {
    not_ported!("sampling from a slot's last row")?;
    Ok(Answer::Tokens(Vec::new()))
}
