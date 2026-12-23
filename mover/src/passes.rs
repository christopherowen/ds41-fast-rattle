//! A pass through all layers and the head. `forward_tokens` and what it calls: `src/runtime/27b_prefill_slice.cuh`,
//! `29_decode_forward.cuh`, and `sample_from_slots_last_hidden_batch` of `35_slot_state.cuh`.

mod decode;
mod graphs;
mod head;
mod moves;
mod prompt;
mod states;

use crate::check;
use crate::device::{Device, Event};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Layers;
use crate::memory::Pinned;
use crate::model::{HIDDEN, VOCABULARY};
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Asked, Sampling};
use crate::pass::{Part, Pass};
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{Kind, SLOTS};
use graphs::Graphs;
use head::{Head, Suspects};

/// What passes have on the GPU for themselves: what the head needs, and the graphs of decode passes.
pub struct Passes {
    graphs: Graphs,
    head: Head,
    /// When a pass with drafts has ended but for what the drafter gets of it. `ev_fwd_out`.
    ended: Event,
    /// For each slot the weights 1, 0, 0 and 0.
    first: Pinned<f32>,
}

impl Passes {
    pub fn new(device: &Device) -> Result<Self> {
        let mut first = device.pinned("h_first_stream", 4 * SLOTS)?;
        first.values_mut(..)?.iter_mut().step_by(4).for_each(|weight| *weight = 1.0);
        Ok(Self { graphs: Graphs::default(), head: Head::new(device)?, ended: device.event("ev_fwd_out")?, first })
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
///
/// Each slot's row goes into the first of four streams that are empty otherwise, and is weighed with 1, so that the
/// same norm runs as at the end of a pass.
pub fn sample(all: &mut Loaded, asked: &[Sampling]) -> Result<Answer> {
    let count = asked.len();
    check!(0 < count && count <= SLOTS, "a token for {count} slots");
    let Loaded { gpu, weights, slots, pass, layers, passes, .. } = &mut *all;
    let (on, stream, rows) = (gpu.on(), &gpu.stream, &mut layers.rows);
    stream.fill(&mut rows.streams, ..count * 4 * HIDDEN, 0)?;
    for (row, of) in asked.iter().enumerate() {
        let slot = of.slot as usize;
        let to = stream.write(&mut rows.streams, row * 4 * HIDDEN..(row * 4 + 1) * HIDDEN)?;
        stream.copy(to, stream.read(&slots.last, slot * HIDDEN..(slot + 1) * HIDDEN)?)?;
    }
    stream.put(&mut rows.weighed, 0, &passes.first, ..count * 4)?;
    pass.choose_only(count);
    let samples: Vec<_> = asked.iter().map(|of| (of.position, of.sample)).collect();
    let head = &mut passes.head;
    states::norm(on, &weights.norm, rows, 0..count, 0, false)?;
    pass.send_samples(stream, &samples)?;
    head.choose(on, weights, &rows.input, pass, &slots.faults, count, false)?;
    head.pack(on, pass, &slots.faults, count, Suspects::None, false)?;
    head.send(on, count)?;
    stream.finish()?;
    let asked: Vec<_> = asked.iter().map(|of| (of.slot as usize, of.position)).collect();
    Ok(Answer::Tokens(by_host(on, weights, slots, head, &asked)?))
}

/// The best tokens of all ranks for rows of slots, which this rank's candidates have come for. A slot whose entries are
/// bad at that position gets none.
fn by_host(
    on: On<'_>, weights: &Weights, slots: &Slots, head: &Head, asked: &[(usize, u32)],
) -> Result<Vec<Option<u32>>> {
    let mut own = head.sent(asked.len())?;
    for (candidate, &(slot, position)) in own.iter_mut().zip(asked) {
        if slots.faults.first(slot).is_some_and(|first| first <= position) {
            candidate.0 = f64::INFINITY.to_bits();
        }
    }
    let best = head::best_by_host(on.ring, weights.rank, &own)?;
    Ok(best.iter().map(head::token).collect())
}
