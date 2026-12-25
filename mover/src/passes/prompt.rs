//! A pass over a chunk of a prompt, or over several short prompts. `forward_tokens` with `is_prefill_chunk`.

use super::head::{self, Suspects};
use super::pause::Paused;
use super::{moves, states};
use crate::drafter;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::plan::{self, TRIMS};
use crate::layers::{Form, Halves, Layers};
use crate::model::{LAYERS, WINDOW};
use crate::mover::Loaded;
use crate::orders::Asked;
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{Kind, Work};
use ds41_core::slots::Candidate;
use std::mem::take;
use std::ops::RangeInclusive;

/// With so many rows, the ranks compare their tokens on the GPU. That is quicker than on the host, and the first token
/// of a short prompt waits for nothing else. `ring_prompt`.
const COMPARED: RangeInclusive<usize> = 16..=128;

pub fn run(all: &mut Loaded, work: &Work, asked: &[Asked]) -> Result<Vec<Candidate>> {
    run_for_world(all, work, asked, crate::model::RANKS)
}

/// Unified TP1–TP4 batched chunked prefill pass (`m = 1..16384`).
/// Replaces TP2's `m <= 3` single/3-row grouping with full batched prefill, cuBLASLt/tiled MoE dispatch,
/// CED tail-row trimming, and unified head reduction across `world_size in 1..=4`.
pub fn run_for_world(all: &mut Loaded, work: &Work, asked: &[Asked], world_size: usize) -> Result<Vec<Candidate>> {
    let rows = work.rows();
    // How many tokens of a prompt that is alone come in later passes.
    let after = match (&work.parts[..], asked) {
        ([part], [asked]) => Some((asked.prompt as usize).saturating_sub(part.from as usize + part.len())),
        _ => None,
    };
    let mut halves = plan::plan_for_world(world_size, work.kind()?, rows, after)?;
    if all.pass.images().is_some() {
        plan::in_one_batch(&mut halves);
    }
    let Loaded { gpu, weights, slots, pass, layers, engram, pictures, .. } = &mut *all;
    let (on, rank) = (gpu.on(), weights.rank);
    let (from, to) = (work.from as usize, work.to as usize);
    if from == 0 {
        let first = (halves[0].form == Form::Two).then(|| plan::first_batch(rows));
        engram.begin(on, take(&mut slots.fours), halves[0].form, first)?;
        super::embed(on, weights, pass, layers)?;
        pass.send_marks(on.stream)?;
        pictures.show(on, pass, &mut layers.rows.streams)?;
    }
    let top = halves.last().filter(|half| half.layer + 1 == LAYERS);
    let tail = top.map_or(0, |half| half.rows().min(WINDOW));
    for half in halves.iter().filter(|half| (from..to).contains(&half.layer)) {
        if half.form == Form::Two {
            layers.run(on, *half, weights, slots, pass, engram)?;
            continue;
        }
        if let Some(before) = half.layer.checked_sub(1).map(|layer| halves[layer]) {
            if half.layer == TRIMS {
                compress_for_world(on, before, world_size, weights, slots, pass, layers)?;
            }
            moves::follow(on, before, *half, rank, &mut layers.rows, pass)?;
        }
        states::keep_means(on, *half, tail, rank, &mut layers.rows, pass, slots)?;
        layers.run(on, *half, weights, slots, pass, engram)?;
        layers.rows.show(on, half, rank)?;
    }
    // If no layer from 20 on has anything to do, the entries for later rows are still made.
    if (from..to).contains(&TRIMS) && halves.len() == TRIMS {
        compress_for_world(on, halves[TRIMS - 1], world_size, weights, slots, pass, layers)?;
    }
    if to < LAYERS {
        all.passes.paused = Some(Paused::stop(all, work, &halves)?);
        return Ok(Vec::new());
    }
    let last = halves.last().filter(|half| half.layer + 1 == LAYERS && half.kept() > 0);
    if let Some(last) = last {
        if last.form == Form::Blocks {
            moves::gather_blocks(on, rank, &mut layers.rows, 0..rows, last.first)?;
        }
        states::keep_last(on, last.first..last.end, &layers.rows, pass, slots, false)?;
    }
    let chooses = last.is_some() && work.kind()? == Kind::PromptEnd;
    // The drafter reads what has gone into the last layers.
    if tail > 0 {
        // After a pass of one row it does so at once, since ds41-fast has no `last_only_head` for that.
        drafter::seed_prompts(all, work, tail, chooses && work.rows() > 1)?;
    }
    let Loaded { gpu, weights, slots, pass, layers, engram, passes, .. } = &mut *all;
    let on = gpu.on();
    if !chooses {
        on.side.join(on.stream)?;
        on.stream.finish()?;
        if world_size > 1 {
            on.ring.check()?;
        }
        layers.long.check()?;
        engram.end()?;
        return Ok(Vec::new());
    }

    // A token for the last row of each part.
    let (head, mut end) = (&mut passes.head, 0);
    let mut wanted = Vec::with_capacity(work.parts.len());
    let mut samples = Vec::with_capacity(work.parts.len());
    for (at, (part, asked)) in work.parts.iter().zip(asked).enumerate() {
        end += part.len();
        states::norm(on, &weights.norm, &mut layers.rows, end - 1..end, at, false)?;
        let position = part.from + part.len() as u32 - 1;
        wanted.push((part.slot as usize, position));
        samples.push((position, asked.sample));
    }
    layers.rows.show_heads(on, rows - wanted.len()..rows)?;
    pass.send_samples(on.stream, &samples)?;
    head.choose_for_world(on, weights, &layers.rows.input, pass, &slots.faults, wanted.len(), false, world_size)?;
    on.side.join(on.stream)?;
    // 4-rank GPU gather/send_gathered (`RANKS == 4`) is only valid on TP4; TP1–TP3 route through `by_host_for_world`.
    let compared = world_size == crate::model::RANKS && wanted.len() == 1 && COMPARED.contains(&rows);
    let suspects = if compared { Suspects::One(wanted[0].0) } else { Suspects::None };
    head.pack(on, pass, &slots.faults, wanted.len(), suspects, false)?;
    if compared {
        head.gather(on, 1)?;
        head.send_gathered(on)?;
    } else {
        head.send(on, wanted.len())?;
    }
    on.stream.finish()?;
    if world_size > 1 {
        on.ring.check()?;
    }
    layers.long.check()?;
    let rows = if compared {
        let gathered = head.sent_gathered()?;
        vec![head::best_for_world(&gathered, weights.rank, world_size)?]
    } else {
        super::by_host_for_world(on, weights, slots, head, &wanted, world_size)?
    };
    engram.end()?;
    Ok(rows)
}

/// Makes the entries of all rows for the layers from 20 on, as the layer before has left the rows. They come from a
/// norm of their own in all forms, so that a prompt has the same ones whether it is alone in a pass or not.
fn compress_for_world(
    on: On<'_>, before: Halves, world_size: usize, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
    layers: &mut Layers,
) -> Result<()> {
    let split = if before.form == Form::Two { plan::first_batch(before.end) } else { before.end };
    for batch in [0..split, split..before.end] {
        if batch.is_empty() {
            continue;
        }
        let own = plan::own_for_world(world_size, before.form, weights.rank, batch.start, batch.end);
        if !own.is_empty() {
            let to = own.start;
            states::norm(on, &weights.layers[TRIMS].attention_mix.norm, &mut layers.rows, own, to, false)?;
        }
        layers.attention.compress(on, batch, before.form, weights, slots, pass, &mut layers.rows)?;
    }
    Ok(())
}
