//! The small model that guesses the next tokens of a slot. `src/runtime/30_dspark_window.cuh`, `31_dspark_body.cuh`,
//! `32_dspark_draft.cuh`, those parts of `33_verify.cuh` that it calls, and `stage_dspark_seed` of `37_early_work.cuh`.
//! Only the sums that mix its streams are here yet.

mod products;
mod window;

use crate::check;
use crate::device::{Device, Event};
use crate::error::Result;
use crate::model::{HIDDEN, WINDOW};
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Drafting};
use crate::ring::{DraftMixing, Then};
use crate::pass::Pass;
use crate::slots::{Slots, TAPPED};
use crate::work::{SLOTS, Work};
use std::mem::swap;
use window::{Row, Taps, Tools, Window};

pub struct Drafter {
    /// Between them another stream finds the mixes, while the ring brings the rows.
    mixes: [Event; 2],
    window: Window,
}

impl Drafter {
    pub fn new(device: &Device, _most: usize) -> Result<Self> {
        let mixes = [device.event("ev_dspark_mhc_start")?, device.event("ev_dspark_mhc_done")?];
        Ok(Self { mixes, window: Window::new(device)? })
    }
}

/// `Order::Draft`. `draft_dspark_block`.
pub fn draft(all: &mut Loaded, count: u32, slots: &[Drafting]) -> Result<Answer> {
    not_ported!("drafting")?;
    // `run_dspark_body`, of which only the ends of the halves are here.
    let (drafts, length) = (slots.len(), count as usize);
    let (stream, ring, rows) = (&all.gpu.stream, &*all.gpu.ring, &mut all.layers.rows);
    let [start, done] = &all.drafter.mixes;
    let layers = &all.weights.draft.layers;
    let mut mixes = layers.iter().flat_map(|layer| [&layer.attention_mix, &layer.forward_mix]).skip(1);
    let count = drafts * length;
    check!(0 < count && count * HIDDEN <= rows.input.len(), "{count} guesses");
    let graph = stream.capture(|| {
        let way = ring.way(count * HIDDEN)?;
        for number in 0..2 * layers.len() {
            let aux = &all.gpu.side.aux;
            stream.record(start)?;
            aux.wait_for(start)?;
            aux.record(done)?;
            ring.wait_for_draft(stream, count * HIDDEN, way)?;
            stream.wait_for(done)?;
            let Some(mix) = mixes.next() else {
                break;
            };
            let mixing = DraftMixing {
                streams: stream.read(&rows.streams, ..count * 4 * HIDDEN)?,
                shares: stream.read(&rows.shares, ..count * 4)?,
                crossed: stream.read(&rows.crossed, ..count * 16)?,
                weighed: stream.read(&rows.next_weighed, ..count * 4)?,
                norm: stream.read(&mix.norm, ..)?,
                input: stream.write(&mut rows.input, ..count * HIDDEN)?,
                then: Then::Half {
                    once: number == 0,
                    next: stream.write(&mut rows.next, ..count * 4 * HIDDEN)?,
                    scale: stream.write(&mut rows.scale, ..count)?,
                    codes: stream.write(&mut rows.codes, ..count * HIDDEN)?,
                    scales: stream.write(&mut rows.scales, ..count * HIDDEN / 32)?,
                },
                drafts,
                length,
            };
            ring.sum_and_mix_draft(stream, way, mixing)?;
            swap(&mut rows.streams, &mut rows.next);
            swap(&mut rows.weighed, &mut rows.next_weighed);
        }
        swap(&mut rows.streams, &mut rows.next);
        swap(&mut rows.weighed, &mut rows.next_weighed);
        all.gpu.side.join(stream)
    })?;
    stream.run(&graph)?;
    all.engram.early.read_layer_0(all.gpu.on(), &all.weights, all.weights.rank)?;
    Ok(Answer::Done)
}

/// What makes keys, and what has to go with it.
fn windows(all: &mut Loaded) -> Result<(&mut Window, Tools<'_>, &mut Slots, &Pass)> {
    let Loaded { gpu, weights, slots, pass, layers, drafter, .. } = all;
    let on = gpu.on();
    let speeds = layers.attention.speeds_of(on.stream, 0)?;
    Ok((&mut drafter.window, Tools { on, weights, speeds, rows: &mut layers.rows }, slots, pass))
}

/// The slot and the position of each row of a pass.
fn rows_of(work: &Work) -> impl Iterator<Item = Row> {
    work.parts.iter().flat_map(|part| (part.from..).take(part.len()).map(|position| Row { slot: part.slot, position }))
}

/// Puts the last rows of a pass into the windows of their slots, before anything waits for that pass.
/// `seed_dspark_window_from_taps_dev`.
pub fn seed(all: &mut Loaded, work: &Work) -> Result<()> {
    let (window, mut tools, slots, _) = windows(all)?;
    window.seed(&mut tools, slots, Taps::Pass(0), &rows_of(work).collect::<Vec<_>>())
}

/// The same for a pass with drafts, of which nobody knows yet how many stay. The rows are kept apart until then.
/// `stage_dspark_seed`.
pub fn stage(all: &mut Loaded, work: &Work) -> Result<()> {
    let (window, mut tools, slots, pass) = windows(all)?;
    window.stage(&mut tools, slots, pass)?;
    window.has_staged(rows_of(work).map(|row| row.position));
    Ok(())
}

/// The same for the last 128 rows of each prompt in a pass. If a prompt is alone, the last layers may have had fewer
/// than its rows in this pass: `kept` of them. If `later`, the pass has chosen tokens, which shouldn't wait for this.
/// Then it only notes the rows, and `catch_up` does it. `defer_dspark_window_from_batch`.
pub fn seed_prompts(all: &mut Loaded, work: &Work, kept: usize, later: bool) -> Result<()> {
    let rows = work.rows();
    check!(0 < kept && kept <= WINDOW.min(rows), "the last {kept} of {rows} rows");
    let (window, mut tools, slots, _) = windows(all)?;
    window.note_tail(rows_of(work).skip(rows - kept));
    // Those of the prompts that are longer than that, or end before. They were kept with the other rows of the pass, of
    // which there is room for so many.
    let mut first = 0;
    for part in &work.parts {
        let end = (first + part.len()).min(TAPPED);
        let start = first.max(end.saturating_sub(WINDOW));
        if start < end.min(rows - kept) {
            let row = |row: usize| (Row { slot: part.slot, position: part.from + (row - first) as u32 }, row as u32);
            window.note((start..end).map(row));
        }
        first += part.len();
    }
    if !later {
        window.catch_up(&mut tools, slots)?;
    }
    Ok(())
}

/// Does what `seed_prompts` and `take_rows` have put off. It comes before the next pass, as that has rows of its own,
/// and before `draft` and copies of a slot's state. `flush_pending_dspark_seed`.
pub fn catch_up(all: &mut Loaded) -> Result<()> {
    let (window, mut tools, slots, _) = windows(all)?;
    window.catch_up(&mut tools, slots)
}

/// The slot has no rows from `from` on any more. What is still to be done for those isn't done, and its window ends
/// there. `truncate_dspark_window_slot` and `reset_dspark_window_slot`.
pub fn forget(all: &mut Loaded, slot: u32, from: u32) -> Result<()> {
    check!((slot as usize) < SLOTS, "there is no slot {slot}");
    all.drafter.window.forget(slot, from);
    Ok(())
}

/// Puts rows of the last pass into the windows of their slots: a slot, its first row in the pass, the position of that,
/// and how many rows. It may only note them, and do it before the next draft. `defer_dspark_window_from_batch`.
pub fn take_rows(all: &mut Loaded, rows: &[(u32, u32, u32, u32)]) -> Result<()> {
    let Loaded { gpu, slots, drafter, .. } = all;
    check!(rows.iter().all(|&(slot, ..)| (slot as usize) < SLOTS), "there is no such slot");
    let rows = rows.iter().flat_map(|&(slot, first, from, count)| {
        (0..count).map(move |at| (Row { slot, position: from + at }, first + at))
    });
    drafter.window.take(gpu.on(), slots, rows)
}

/// A checkpoint of a slot has been made. `checkpoint_slot_state`.
pub fn keep(all: &mut Loaded, slot: u32, number: u32) {
    all.drafter.window.keep(&all.slots, slot, number);
}

/// A slot has the state of a checkpoint. `restore_slot_state`.
pub fn restore(all: &mut Loaded, slot: u32, number: u32) -> Result<()> {
    all.drafter.window.restore(&all.slots, slot, number)
}

/// Nobody needs the checkpoint any more.
pub fn forget_kept(all: &mut Loaded, number: u32) {
    all.drafter.window.forget_kept(number);
}
