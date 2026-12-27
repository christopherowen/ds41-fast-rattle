//! What the drafter remembers of each slot: a key for each of its last 128 rows and each of the drafter's layers. They
//! are made from what the model's last layers were given. `src/runtime/30_dspark_window.cuh`, `stage_dspark_seed` and
//! `commit_staged_seed` of `37_early_work.cuh`, and what `src/engine/10_step_common.cuh` does with them.
//!
//! The windows are in `Slots::drafter`, as a slot's checkpoint has them too. A row's keys are at the place of its
//! position in the window, so the rows of a slot can come in any order.

use super::products::{Coded, Sizes, coded, multiply, multiply_seed, multiply_wide};
use super::seed::SeedMain;
use crate::check;
use crate::device::{Device, Graph};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::{EPSILON, Rows};
use crate::memory::{Buffer, Pinned, Read, Write};
use crate::model::{DRAFT_LAYERS, HEAD_WIDTH, HIDDEN, RANKS, TAPS, WINDOW};
use crate::pass::{Part, Pass};
use crate::slots::Slots;
use crate::weights::{Fp8, Weights};
use crate::work::SLOTS;
use ds41_common::Quad;
use ds41_streams::early::Accepted;
use std::collections::HashMap;

/// The taps of a row: what three layers were given.
const TAP: usize = TAPS * HIDDEN;
/// The most rows with drafts whose keys are made before anybody knows which of them stay. `kStageRows`.
pub const STAGED: usize = 64;
/// How often the host can say which rows it means before it has to wait for the GPU: twice for each 128 rows that a
/// pass keeps, and some more.
const TURNS: usize = 40;

/// What a slot's window has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Known {
    /// `Slots::begun` when that was so.
    pub(super) begun: u64,
    /// The position after its last row, and how many rows it has up to there. `dspark_win_last_pos_` and
    /// `dspark_win_valid_count_`.
    pub end: u32,
    pub count: u32,
}

impl Known {
    /// The slot has started over, or has lost its last rows. `sync_dspark_slot_state` and
    /// `truncate_dspark_window_slot`.
    fn follow(&mut self, begun: u64, length: u32) {
        if self.begun != begun {
            *self = Self { begun, ..Self::default() };
        }
        self.count = self.count.saturating_sub(self.end.saturating_sub(length));
        self.end = if self.count == 0 { 0 } else { self.end.min(length) };
    }

    fn has(&self, position: u32) -> bool {
        self.end - self.count <= position && position < self.end
    }

    /// `record_dspark_win_pos`.
    fn put(&mut self, position: u32) {
        if self.has(position) {
            return;
        }
        let follows = self.count > 0 && position == self.end;
        self.count = if follows { (self.count + 1).min(WINDOW as u32) } else { 1 };
        self.end = position + 1;
    }
}

/// A row for the window of a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: u32,
    pub position: u32,
}

/// The parts of the mover that make keys.
pub struct Tools<'a, E = crate::weights::Experts> {
    pub on: On<'a>,
    pub weights: &'a Weights<E>,
    /// `d_rope_freqs`, of which the first half is for the drafter too.
    pub speeds: Read<'a, f32>,
    pub rows: &'a mut Rows,
}

pub struct Window {
    known: Vec<Known>,
    /// The same for the checkpoints.
    kept: HashMap<u32, Known>,
    /// The rows of `Slots::tail_taps` that aren't in the windows yet, or none where a slot has lost one.
    /// `pending_dspark_seed_slots_` and `pending_dspark_seed_pos_`.
    tail: Vec<Option<Row>>,
    /// The same for rows of the last pass, with their places in it. `pending_batch_win_slots_` and
    /// `pending_batch_seed_slots_`, and what goes with them.
    later: Vec<(Row, u32)>,
    /// The positions of the last pass's rows, if their keys are in `stage`.
    staged: Vec<u32>,
    /// What makes those keys, by how many rows there are.
    graphs: HashMap<usize, Graph>,
    /// Slots and positions, or the places of rows, in one of the `TURNS`.
    here: Pinned<u32>,
    turn: usize,
    /// `d_dspark_seed_slot`, `d_dspark_seed_pos` and `d_dspark_seed_row`.
    slots: Buffer<u32>,
    positions: Buffer<u32>,
    chosen: Buffer<u32>,
    /// Rows in fp8: first the taps, and then what one product has made of them. `d_dspark_seed_act_fp8` and
    /// `d_dspark_seed_act_sc`.
    codes: Buffer<u8>,
    scales: Buffer<u8>,
    /// `d_dspark_seed_x`.
    input: Buffer<u16>,
    /// The keys of a layer on their way to the windows, and those that wait there. `d_dspark_seed_kv` and
    /// `d_seed_stage`.
    keys: Buffer<u16>,
    stage: Buffer<u16>,
}

impl Window {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            known: vec![Known::default(); SLOTS],
            kept: HashMap::new(),
            tail: Vec::new(),
            later: Vec::new(),
            staged: Vec::new(),
            graphs: HashMap::new(),
            here: device.pinned("h_dspark_seed", TURNS * WINDOW)?,
            turn: 0,
            slots: device.zeros("d_dspark_seed_slot", WINDOW)?,
            positions: device.zeros("d_dspark_seed_pos", WINDOW)?,
            chosen: device.zeros("d_dspark_seed_row", WINDOW)?,
            codes: device.zeros("d_dspark_seed_act_fp8", WINDOW * TAP)?,
            scales: device.zeros("d_dspark_seed_act_sc", WINDOW * TAP / 32)?,
            input: device.zeros("d_dspark_seed_x", WINDOW * HIDDEN)?,
            keys: device.zeros("d_dspark_seed_kv", WINDOW * HEAD_WIDTH)?,
            stage: device.zeros("d_seed_stage", DRAFT_LAYERS * STAGED * HEAD_WIDTH)?,
        })
    }

    /// How a slot's window is now.
    pub fn known(&mut self, slots: &Slots, slot: u32) -> Known {
        let known = &mut self.known[slot as usize];
        known.follow(slots.begun(slot as usize), slots.length(slot as usize));
        *known
    }

    /// Notes that these are in the windows.
    fn put(&mut self, slots: &Slots, rows: &[Row]) {
        for row in rows {
            self.known(slots, row.slot);
            self.known[row.slot as usize].put(row.position);
        }
    }

    /// The slot has no rows from `from` on any more. `truncate_dspark_window_slot`.
    pub fn forget(&mut self, slot: u32, from: u32) {
        let lost = |row: &Row| row.slot == slot && row.position >= from;
        self.tail.iter_mut().for_each(|row| *row = row.filter(|row| !lost(row)));
        self.later.retain(|(row, _)| !lost(row));
        let known = &mut self.known[slot as usize];
        known.follow(known.begun, from);
    }

    /// A checkpoint of a slot has its window. `checkpoint_slot_state`.
    pub fn keep(&mut self, slots: &Slots, slot: u32, number: u32) {
        let known = self.known(slots, slot);
        self.kept.insert(number, known);
    }

    /// The slot has the window of a checkpoint. `restore_slot_state`.
    pub fn restore(&mut self, slots: &Slots, slot: u32, number: u32) -> Result<()> {
        let kept = self.kept.get(&number).ok_or_else(|| Error(format!("there is no checkpoint {number}")))?;
        self.known[slot as usize] = Known { begun: slots.begun(slot as usize), ..*kept };
        Ok(())
    }

    pub fn forget_kept(&mut self, number: u32) {
        self.kept.remove(&number);
    }

    /// Notes rows of `Slots::tail_taps`, the first of which is the first there.
    pub fn note_tail(&mut self, rows: impl Iterator<Item = Row>) {
        self.tail = rows.map(Some).collect();
    }

    /// Notes rows of the last pass with their places in it.
    pub fn note(&mut self, rows: impl Iterator<Item = (Row, u32)>) {
        self.later.extend(rows);
    }

    /// Does what was noted. After that the last pass isn't needed any more. `flush_pending_dspark_seed`.
    pub fn catch_up<E>(&mut self, tools: &mut Tools<'_, E>, slots: &mut Slots) -> Result<()> {
        self.staged.clear();
        let tail = std::mem::take(&mut self.tail);
        let mut start = 0;
        for run in tail.split(Option::is_none) {
            let rows: Vec<Row> = run.iter().flatten().copied().collect();
            if !rows.is_empty() {
                self.seed(tools, slots, Taps::Tail(start), &rows)?;
            }
            start += run.len() + 1;
        }
        let later = std::mem::take(&mut self.later);
        for some in later.chunks(WINDOW) {
            let (rows, places): (Vec<Row>, Vec<u32>) = some.iter().copied().unzip();
            let from = match places[..] {
                [first, ..] if places.iter().zip(first..).all(|(&place, next)| place == next) => {
                    Taps::Pass(first as usize)
                }
                _ => {
                    self.choose(tools.on, slots, &places)?;
                    Taps::Tail(0)
                }
            };
            self.seed(tools, slots, from, &rows)?;
        }
        Ok(())
    }

    /// Sends words of the host to one of the small buffers.
    fn send(on: On<'_>, here: &mut Pinned<u32>, turn: &mut usize, to: &mut Buffer<u32>, words: &[u32]) -> Result<()> {
        check!(words.len() <= WINDOW, "{} rows for the drafter's windows", words.len());
        let at = *turn * WINDOW..*turn * WINDOW + words.len();
        *turn = (*turn + 1) % TURNS;
        here.rewrite(on.stream, at.clone())?.copy_from_slice(words);
        on.stream.put(to, 0, here, at)
    }

    /// Puts the taps of some rows of the last pass side by side. The place is the one of a prompt's last rows, which
    /// have to be in the windows already.
    fn choose(&mut self, on: On<'_>, slots: &mut Slots, places: &[u32]) -> Result<()> {
        Self::send(on, &mut self.here, &mut self.turn, &mut self.chosen, places)?;
        let chosen = on.stream.read(&self.chosen, ..places.len())?;
        gather(on, on.stream.read(&slots.pass_taps, ..)?, chosen, &mut slots.tail_taps)
    }

    /// The same for the last rows of slots, whose windows don't have them.
    pub fn seed_last<E>(&mut self, tools: &mut Tools<'_, E>, slots: &mut Slots, rows: &[Row]) -> Result<()> {
        for rows in rows.chunks(WINDOW) {
            let of: Vec<u32> = rows.iter().map(|row| row.slot).collect();
            Self::send(tools.on, &mut self.here, &mut self.turn, &mut self.slots, &of)?;
            let chosen = tools.on.stream.read(&self.slots, ..of.len())?;
            gather(tools.on, tools.on.stream.read(&slots.taps, ..)?, chosen, &mut slots.tail_taps)?;
            self.seed(tools, slots, Taps::Tail(0), rows)?;
        }
        Ok(())
    }

    /// Makes the keys of up to 128 rows whose taps are side by side, and puts them into the windows.
    /// `seed_dspark_window_from_taps_dev`.
    pub fn seed<E>(&mut self, tools: &mut Tools<'_, E>, slots: &mut Slots, from: Taps, rows: &[Row]) -> Result<()> {
        let On { kernels, stream, .. } = tools.on;
        let count = rows.len();
        check!(0 < count && count <= WINDOW, "{count} rows for the drafter's windows");
        check!(rows.iter().all(|row| (row.slot as usize) < SLOTS), "there is no such slot");
        let words = |of: fn(&Row) -> u32| rows.iter().map(of).collect::<Vec<_>>();
        Self::send(tools.on, &mut self.here, &mut self.turn, &mut self.slots, &words(|row| row.slot))?;
        Self::send(tools.on, &mut self.here, &mut self.turn, &mut self.positions, &words(|row| row.position))?;
        self.project(tools, from.of(slots, tools.on, count)?, count)?;
        let program = &kernels.draft_body.keys;
        for (layer, windows) in tools.weights.draft.layers.iter().zip(&mut slots.drafter) {
            let to = stream.write(&mut self.keys, ..count * HEAD_WIDTH)?;
            make_keys(tools.on, &layer.attention.keys, count, &self.codes, &self.scales, to)?;
            program.keys_to_window(
                stream,
                &*kernels.one(count, 256, |shape| program.prepare_keys_to_window(shape))?,
                &*stream.read(&self.keys, ..count * HEAD_WIDTH)?,
                &*stream.nothing()?,
                &*stream.read(&layer.attention.key_norm, ..)?,
                &*stream.read(&self.positions, ..count)?.of()?,
                &tools.speeds,
                &*stream.read(&self.slots, ..count)?.of()?,
                &mut *stream.write(windows, ..)?,
                EPSILON,
            )?;
        }
        self.put(slots, rows);
        Ok(())
    }

    /// Makes the keys of a pass with drafts, whose rows nobody has cut yet. `stage_dspark_seed`.
    pub fn stage<E>(&mut self, tools: &mut Tools<'_, E>, slots: &Slots, pass: &Pass) -> Result<()> {
        let count = pass.rows();
        check!(0 < count && count <= STAGED, "{count} rows with drafts");
        if !self.graphs.contains_key(&count) {
            // If there is no graph, the original goes on without one on this rank alone. Here the mover stops.
            let stream = tools.on.stream;
            let graph = stream.capture(|| self.make_stage(tools, slots, pass, count))?;
            self.graphs.insert(count, graph);
        }
        tools.on.stream.run(&self.graphs[&count])
    }

    fn make_stage<E>(&mut self, tools: &mut Tools<'_, E>, slots: &Slots, pass: &Pass, count: usize) -> Result<()> {
        let On { kernels, stream, .. } = tools.on;
        self.project(tools, stream.read(&slots.pass_taps, ..count * TAP)?, count)?;
        let program = &kernels.draft_body.keys;
        for (number, layer) in tools.weights.draft.layers.iter().enumerate() {
            let start = number * STAGED * HEAD_WIDTH;
            let place = start..start + count * HEAD_WIDTH;
            let to = stream.write(&mut self.stage, place.clone())?;
            make_keys(tools.on, &layer.attention.keys, count, &self.codes, &self.scales, to)?;
            program.finish_draft_keys(
                stream,
                &*kernels.one(count, 256, |shape| program.prepare_finish_draft_keys(shape))?,
                &mut *stream.write(&mut self.stage, place)?,
                &*stream.nothing()?,
                &*stream.read(&layer.attention.key_norm, ..)?,
                &*pass.read(stream, Part::Positions)?.of()?,
                &tools.speeds,
                EPSILON,
            )?;
        }
        Ok(())
    }

    /// `stage` has run for this pass, whose rows have these positions.
    pub fn has_staged(&mut self, positions: impl Iterator<Item = u32>) {
        self.staged = positions.collect();
    }

    /// Whether the keys of these rows of the last pass wait in `stage`. `staged_seed_.covers`.
    fn covers(&self, rows: &[(Row, u32)]) -> bool {
        rows.len() <= self.staged.len()
            && rows.iter().all(|&(row, place)| self.staged.get(place as usize) == Some(&row.position))
    }

    /// Puts rows of the last pass into the windows, or notes them if nobody has made their keys.
    /// `commit_dspark_window_from_batch`.
    pub fn take(&mut self, on: On<'_>, slots: &mut Slots, rows: impl Iterator<Item = (Row, u32)>) -> Result<()> {
        let mut new = Vec::new();
        for (row, place) in rows {
            // A pass without drafts has put its rows there already.
            if !self.known(slots, row.slot).has(row.position) {
                new.push((row, place));
            }
        }
        if new.is_empty() {
            return Ok(());
        }
        if !self.covers(&new) {
            self.later.extend(new);
            return Ok(());
        }
        let On { kernels, stream, .. } = on;
        let mut accepted = Accepted { count: new.len() as u32, row: [0; 64], slot: [0; 64], at: [0; 64] };
        for (at, (row, place)) in new.iter().enumerate() {
            accepted.row[at] = *place;
            accepted.slot[at] = row.slot;
            accepted.at[at] = row.position % WINDOW as u32;
        }
        let [first, second, third] = &mut slots.drafter[..] else {
            return Err(Error::new("the drafter has three layers"));
        };
        let program = &kernels.streams.commit_staged;
        program.commit_staged(
            stream,
            &*kernels.two([new.len(), DRAFT_LAYERS], [128, 1], |shape| program.prepare_commit_staged(shape))?,
            accepted,
            &*stream.read(&self.stage, ..)?.of()?,
            &mut *stream.write(first, ..)?.of()?,
            &mut *stream.write(second, ..)?.of()?,
            &mut *stream.write(third, ..)?.of()?,
        )?;
        let rows: Vec<Row> = new.into_iter().map(|(row, _)| row).collect();
        self.put(slots, &rows);
        Ok(())
    }

    /// From taps to the input of the key projections. TP4 gathers quarters.
    /// TP2 can gather two halves or keep the full product local.
    /// `project_dspark_seed_main`.
    fn project<E>(&mut self, tools: &mut Tools<'_, E>, taps: Read<'_, u16>, count: usize) -> Result<()> {
        let On { kernels, stream, ring, .. } = tools.on;
        let (codes, scales) = (..count * TAP, ..count * TAP / 32);
        let program = &kernels.head.taps;
        program.quantize_rows(
            stream,
            // A thread takes four numbers.
            &*kernels.one(count * TAP / 512, 128, |shape| program.prepare_quantize_rows(shape))?,
            &*taps.of()?,
            &mut *stream.write(&mut self.codes, codes)?.of()?,
            &mut *stream.write(&mut self.scales, scales)?,
        )?;
        let x = Coded { codes: stream.read(&self.codes, codes)?, scales: stream.read(&self.scales, scales)? };
        if tools.weights.ranks == RANKS {
            let (each, rank) = (HIDDEN / RANKS, tools.weights.rank);
            let sizes = Sizes { row: rank * each, ..Sizes::whole(count, each, TAP) };
            let Rows { quarter, quarters, .. } = &mut *tools.rows;
            let to = stream.write(quarter, ..count * each)?;
            multiply(tools.on, x, &tools.weights.draft.states, sizes, to)?;
            let own = stream.read(quarter, ..count * each)?;
            if count == 1 {
                // The quarters of a single row are the row.
                ring.gather_rows(stream, &own, &mut stream.write(&mut self.input, ..HIDDEN)?)?;
            } else {
                ring.gather_rows(stream, &own, &mut stream.write(quarters, ..count * HIDDEN)?)?;
                let program = &kernels.ring.shards;
                // No more blocks than there are processors.
                let blocks = (count * HIDDEN * size_of::<u16>()).div_ceil(4096).min(48);
                program.join_rows(
                    stream,
                    &*kernels.one(blocks, 256, |shape| program.prepare_join_rows(shape))?,
                    &*stream.read(quarters, ..count * HIDDEN)?.of()?,
                    &mut *stream.write(&mut self.input, ..count * HIDDEN)?.of()?,
                    count as u32,
                    (each * size_of::<u16>() / size_of::<Quad>()) as u32,
                )?;
            }
        } else if let Some(plan) = SeedMain::get().plan(tools.weights.ranks, tools.weights.rank, count) {
            const _: () = assert!(HIDDEN == 5120 && TAPS == 3 && WINDOW == 128);
            const _: () = assert!(WINDOW * HIDDEN / 2 <= crate::layers::plan::FEW * crate::engram::MADE / RANKS);
            const _: () = assert!(WINDOW * HIDDEN * size_of::<u16>() / 2 <= mover_ring::rounds::AREA as usize);
            let sizes = Sizes { row: plan.first, ..Sizes::whole(count, plan.columns, TAP) };
            let len = count * HIDDEN;
            let states = &tools.weights.draft.states;
            if plan.columns == HIDDEN {
                multiply_seed(tools.on, x, states, sizes, stream.write(&mut self.input, ..len)?)?;
            } else {
                let Rows { quarter, quarters, .. } = &mut *tools.rows;
                let to = stream.write(quarter, ..len / 2)?;
                if plan.small {
                    multiply_seed(tools.on, x, states, sizes, to)?;
                } else {
                    multiply_wide(tools.on, x, states, sizes, to.of()?)?;
                }
                let own = stream.read(quarter, ..len / 2)?;
                if count == 1 {
                    ring.gather_rows(stream, &own, &mut stream.write(&mut self.input, ..len)?)?;
                } else {
                    ring.gather_rows(stream, &own, &mut stream.write(quarters, ..len)?)?;
                    // The gather is [rank, row, half]. Join before the
                    // unchanged whole-row normalization and quantization.
                    let program = &kernels.draft_body.taps;
                    program.join_bands(
                        stream,
                        &*kernels.two([3, count], [256, 1], |shape| program.prepare_join_bands(shape))?,
                        &*stream.read(quarters, ..len)?.of()?,
                        &mut *stream.write(&mut self.input, ..len)?.of()?,
                        count as u32,
                        (HIDDEN / 2 / 8) as u32,
                    )?;
                }
            }
        } else {
            let to = stream.write(&mut self.input, ..count * HIDDEN)?.of()?;
            multiply_wide(tools.on, x, &tools.weights.draft.states, Sizes::whole(count, HIDDEN, TAP), to)?;
        }
        let program = &kernels.draft_body.keys;
        program.norm_and_quantize(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_norm_and_quantize(shape))?,
            &*stream.read(&self.input, ..count * HIDDEN)?,
            &*stream.nothing()?,
            &*stream.read(&tools.weights.draft.states_norm, ..)?,
            &mut *stream.write(&mut self.codes, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, ..count * HIDDEN / 32)?,
            EPSILON,
        )?;
        Ok(())
    }
}

/// Where the taps of some rows are side by side.
#[derive(Clone, Copy, Debug)]
pub enum Taps {
    /// In `Slots::pass_taps` from this row on.
    Pass(usize),
    /// In `Slots::tail_taps` from this row on.
    Tail(usize),
}

impl Taps {
    fn of<'a>(self, slots: &'a Slots, on: On<'_>, count: usize) -> Result<Read<'a, u16>> {
        let (taps, first) = match self {
            Self::Pass(first) => (&slots.pass_taps, first),
            Self::Tail(first) => (&slots.tail_taps, first),
        };
        on.stream.read(taps, first * TAP..(first + count) * TAP)
    }
}

/// `rt_gather_slot_taps_kernel`.
fn gather(on: On<'_>, taps: Read<'_, u16>, chosen: Read<'_, u32>, to: &mut Buffer<u16>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (count, width) = (chosen.len(), TAP * size_of::<u16>() / size_of::<u128>());
    let program = &kernels.head.taps;
    program.gather_taps(
        stream,
        &*kernels.two([width.div_ceil(256), count], [256, 1], |shape| program.prepare_gather_taps(shape))?,
        &*taps.of()?,
        &*chosen,
        &mut *stream.write(to, ..count * TAP)?.of()?,
        width as u32,
    )?;
    Ok(())
}

/// The keys of a layer before their norm.
fn make_keys(
    on: On<'_>, table: &Fp8, count: usize, codes: &Buffer<u8>, scales: &Buffer<u8>, to: Write<'_, u16>,
) -> Result<()> {
    multiply(on, coded(on, codes, scales, count, HIDDEN)?, table, Sizes::whole(count, HEAD_WIDTH, HIDDEN), to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_grows_at_its_end() {
        let mut known = Known::default();
        known.follow(3, 1000);
        (100..110).for_each(|at| known.put(at));
        assert_eq!((known.end, known.count), (110, 10));
        assert!(known.has(100) && known.has(109) && !known.has(99) && !known.has(110));
        // A row that is there already changes nothing.
        known.put(104);
        assert_eq!((known.end, known.count), (110, 10));
        (110..400).for_each(|at| known.put(at));
        assert_eq!((known.end, known.count), (400, 128));
    }

    #[test]
    fn a_window_begins_anew_after_a_gap() {
        let mut known = Known::default();
        known.put(0);
        assert_eq!((known.end, known.count), (1, 1));
        known.put(7);
        assert_eq!((known.end, known.count), (8, 1));
        known.put(2);
        assert_eq!((known.end, known.count), (3, 1));
    }

    #[test]
    fn a_window_follows_its_slot() {
        let mut known = Known { begun: 1, end: 200, count: 128 };
        known.follow(1, 197);
        assert_eq!((known.end, known.count), (197, 125));
        known.follow(1, 500);
        assert_eq!((known.end, known.count), (197, 125));
        known.follow(1, 10);
        assert_eq!((known.end, known.count), (0, 0));
        let mut known = Known { begun: 1, end: 200, count: 128 };
        known.follow(2, 300);
        assert_eq!(known, Known { begun: 2, end: 0, count: 0 });
    }
}
