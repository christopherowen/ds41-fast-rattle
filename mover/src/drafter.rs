//! The small model that guesses the next tokens of a slot. `src/runtime/30_dspark_window.cuh`, `31_dspark_body.cuh`,
//! `32_dspark_draft.cuh`, those parts of `33_verify.cuh` that it calls, and `stage_dspark_seed` of `37_early_work.cuh`.
//! Only the sums that mix its streams are here yet.

use crate::check;
use crate::device::{Device, Event};
use crate::error::Result;
use crate::model::HIDDEN;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Drafting};
use crate::ring::{DraftMixing, Then};
use crate::work::Work;
use std::mem::swap;

pub struct Drafter {
    /// Between them another stream finds the mixes, while the ring brings the rows.
    mixes: [Event; 2],
}

impl Drafter {
    pub fn new(device: &Device, _most: usize) -> Result<Self> {
        Ok(Self { mixes: [device.event("ev_dspark_mhc_start")?, device.event("ev_dspark_mhc_done")?] })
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

/// Puts the last rows of a pass into the windows of their slots, before anything waits for that pass.
/// `seed_dspark_window_from_taps_dev`.
pub fn seed(_all: &mut Loaded, _work: &Work) -> Result<()> {
    not_ported!("the drafter's window after a pass")
}

/// The same for a pass with drafts, of which nobody knows yet how many stay. The rows are kept apart until then.
/// `stage_dspark_seed`.
pub fn stage(_all: &mut Loaded, _work: &Work) -> Result<()> {
    not_ported!("the drafter's window after drafts")
}

/// The same for the last 128 rows of each prompt in a pass. If a prompt is alone, the last layers may have had fewer
/// than its rows in this pass: `kept` of them. If `later`, the pass has chosen tokens, which shouldn't wait for this.
/// Then it only notes the rows, and `catch_up` does it. `defer_dspark_window_from_batch`.
pub fn seed_prompts(_all: &mut Loaded, _work: &Work, _kept: usize, _later: bool) -> Result<()> {
    not_ported!("the drafter's window after prompts")
}

/// Does what `seed_prompts` and `take_rows` have put off. It comes before the next pass, as that has rows of its own,
/// and before `draft` and copies of a slot's state. `flush_pending_dspark_seed`.
///
/// As long as those two aren't ported, they stop the mover, and nothing is ever put off.
pub fn catch_up(_all: &mut Loaded) -> Result<()> {
    Ok(())
}

/// The slot has no rows from `from` on any more. What is still to be done for those isn't done, and its window ends
/// there. `truncate_dspark_window_slot` and `reset_dspark_window_slot`.
///
/// As long as nothing puts rows into a window, each window is empty.
pub fn forget(_all: &mut Loaded, _slot: u32, _from: u32) -> Result<()> {
    Ok(())
}

/// Puts rows of the last pass into the windows of their slots: a slot, its first row in the pass, the position of that,
/// and how many rows. It may only note them, and do it before the next draft. `defer_dspark_window_from_batch`.
pub fn take_rows(_all: &mut Loaded, _rows: &[(u32, u32, u32, u32)]) -> Result<()> {
    not_ported!("the drafter's window")
}
