//! A pass through all layers and the head. `forward_tokens` and what it calls: `src/runtime/27b_prefill_slice.cuh`,
//! `29_decode_forward.cuh`, and `sample_from_slots_last_hidden_batch` of `35_slot_state.cuh`.

mod decode;
pub mod draft_head;
mod graphs;
mod head;
mod moves;
pub mod pause;
mod prompt;
mod states;

use crate::check;
use crate::device::{Device, Event};
use crate::drafter;
use crate::error::{Error, Result};
use crate::kernels::{Kernels, On};
use crate::layers::{Layers, ROUTED, ROUTES};
use crate::memory::Pinned;
use crate::model::{HIDDEN, RANKS, VOCABULARY};
use crate::mover::Loaded;
use crate::orders::{Answer, Asked, Sampling};
use crate::pass::{Part, Pass};
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{Kind, SLOTS};
use draft_head::DraftHead;
use graphs::Graphs;
use head::{Head, Suspects};
use pause::Paused;

/// What passes have on the GPU for themselves: what the head needs, and the graphs of decode passes.
pub struct Passes {
    graphs: Graphs,
    head: Head,
    /// The head for the drafter.
    pub draft_head: DraftHead,
    /// When a pass with drafts has ended but for what the drafter gets of it. `ev_fwd_out`.
    ended: Event,
    /// A chunk of a prompt that has stopped between two layers.
    paused: Option<Paused>,
    /// For each slot the weights 1, 0, 0 and 0.
    first: Pinned<f32>,
    /// `Rows::routes` of the last decode pass, which only rank 0 reads, and of how many rows. `h_tetris_eids`.
    routes: Pinned<u16>,
    routed: Option<usize>,
}

impl Passes {
    pub fn new(device: &Device, kernels: &Kernels, weights: &Weights) -> Result<Self> {
        let mut first = device.pinned("h_first_stream", 4 * SLOTS)?;
        first.values_mut(..)?.iter_mut().step_by(4).for_each(|weight| *weight = 1.0);
        let (graphs, head, ended) = (Graphs::default(), Head::new(device)?, device.event("ev_fwd_out")?);
        let draft_head = DraftHead::new(device, kernels, &weights.head)?;
        let mut routes = device.pinned("h_tetris_eids", ROUTED.len() * ROUTES * 6)?;
        routes.values_mut(..)?.fill(u16::MAX);
        Ok(Self { graphs, head, draft_head, ended, paused: None, first, routes, routed: None })
    }
}

/// `Order::Run`. `work` are the words that rank 0 wrote for all ranks.
///
/// `_as_many` changes nothing. ds41-fast can force the kernels for many rows onto up to 1,024 rows of one slot's text.
/// But with `DS41_BATCH_INVARIANT_EXACT`, which is on by default, those have them anyway: `class_chunk` in
/// `29_decode_forward.cuh:685`. Nothing else there reads `micro_forced_class`, but for a check that such a pass fits.
pub fn run(all: &mut Loaded, _as_many: bool, asked: &[Asked], work: &[u32]) -> Result<Answer> {
    let work = all.tables.follow(work)?;
    check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
    drafter::catch_up(all)?;
    pause::follow(all, &work)?;
    all.passes.routed = None;
    let on = all.gpu.on();
    all.slots.save(on, &work)?;
    all.slots.send(on.stream, &work)?;
    if work.from == 0 {
        all.pass.send(on.stream, &work, asked, &all.slots)?;
    }
    if let Some(digests) = &mut all.layers.rows.digests {
        digests.begin(&work)?;
    }
    match work.kind()? {
        Kind::Decode => decode::run(all, &work),
        Kind::Prompt | Kind::PromptEnd => prompt::run(all, &work, asked),
    }
}

/// The four streams of each row, from its token. The counts of what the rows choose start at zero too.
pub fn embed(on: On<'_>, weights: &Weights, pass: &Pass, layers: &mut Layers) -> Result<()> {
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
    layers.rows.show_embedded(on, count)
}

/// `Order::Experts`. `get_last_tetris_row_eids`, for all rows at once.
pub fn experts(all: &Loaded) -> Result<Answer> {
    let Some(rows) = all.passes.routed else {
        return Err(Error::new("the last pass has left no experts here"));
    };
    let ids = all.passes.routes.values(..)?;
    let mut words = Vec::with_capacity(rows * ROUTED.len() * 3);
    for row in 0..rows {
        for layer in 0..ROUTED.len() {
            let six = &ids[(layer * ROUTES + row) * 6..][..6];
            words.extend(six.chunks_exact(2).map(|two| u32::from(two[0]) | u32::from(two[1]) << 16));
        }
    }
    Ok(Answer::Experts(words))
}

/// `Order::Warm`: all ranks are ready, and will launch the same for the same work. `prewarm_prefill_cluster_agreed`.
///
/// Whatever a rank has found out about its own machine, and goes by when it launches, belongs into `own`.
pub fn warm(all: &mut Loaded) -> Result<Answer> {
    let Loaded { gpu, slots, pass, layers, engram, .. } = all;
    let own = [pass.most() as u64, slots.pages.count() as u64, slots.pages.slab() as u64, layers.rows.large.chosen()];
    let bytes: Vec<u8> = own.iter().flat_map(|number| number.to_le_bytes()).collect();
    let said = gpu.ring.gather_host(&bytes)?;
    check!(said.len() == RANKS * bytes.len(), "{} bytes from all ranks", said.len());
    for (rank, theirs) in said.chunks_exact(bytes.len()).enumerate() {
        check!(theirs == bytes, "rank {rank} has other room for rows and pages, or another cuBLASLt, than {own:?}");
    }
    engram.agree()?;
    gpu.stream.finish()?;
    gpu.ring.check()?;
    check!(gpu.ring.vote(true)?, "another rank isn't ready");
    Ok(Answer::Done)
}

/// `Order::Sample`. `sample_from_slots_last_hidden_batch`.
///
/// Each slot's row goes into the first of four streams that are empty otherwise, and is weighed with 1, so that the
/// same norm runs as at the end of a pass.
pub fn sample(all: &mut Loaded, asked: &[Sampling]) -> Result<Answer> {
    let count = asked.len();
    check!(0 < count && count <= SLOTS, "a token for {count} slots");
    pause::check_whole(all, asked.iter().map(|of| of.slot))?;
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
