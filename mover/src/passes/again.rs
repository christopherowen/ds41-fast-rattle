//! Rows whose tokens rank 0 has looked at, and that say more about what they would give: `sample_rows_masked`,
//! `gather_row_logits` and what these two call in `src/runtime/35_slot_state.cuh`.
//!
//! A row is one of the last pass, or stands for the last token of a slot. Its state after the last layer is still there. It
//! is normed and goes through the head once more, in memory of its own, so that nothing else changes and the drafter still
//! finds all that the pass has left.

use super::weigh::{self, Token};
use super::{head, pause};
use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::EPSILON;
use crate::memory::{Buffer, Pinned};
use crate::model::{HIDDEN, VOCABULARY};
use crate::mover::Loaded;
use crate::orders::{self, Answer, MASK, MOST_AGAIN, Weighed, Weighing};
use crate::products;
use crate::slots::{Slots, TAPPED};
use crate::weights::Weights;
use crate::work::SLOTS;
use ds41_core::slots::Candidate;
use std::ops::Range;

/// Where the parts of `d_masked` are, in words. `MaskedDraw`. The host writes the first ones, up to the masks.
const SEEDS: usize = 0;
const POSITIONS: usize = SEEDS + 2 * MOST_AGAIN;
const TEMPERATURES: usize = POSITIONS + 2 * MOST_AGAIN;
/// How the four streams of a row are weighed.
const WEIGHED: usize = TEMPERATURES + MOST_AGAIN;
/// A byte for each row that has a mask.
const LIMITED: usize = WEIGHED + 4 * MOST_AGAIN;
const MASKS: usize = LIMITED + MOST_AGAIN / 4;
/// Behind these the host has the candidates.
const FOUND: usize = MASKS + MOST_AGAIN * MASK;
const STREAMS: usize = FOUND + 54;
const NORMED: usize = STREAMS + MOST_AGAIN * 4 * HIDDEN / 2;
const SCORES: usize = NORMED + MOST_AGAIN * HIDDEN / 2;
const TOKENS: usize = SCORES + 2 * MOST_AGAIN;
const WORDS: usize = TOKENS + 48;

pub struct Again {
    words: Buffer<u32>,
    here: Pinned<u32>,
    /// The logits of each row for this rank's part of the vocabulary, or those of all ranks, one rank after the other.
    /// `d_masked_logits` and `h_row_logits`. Only rank 0 reads them.
    logits: Buffer<f32>,
    logits_here: Option<Pinned<f32>>,
    left: Vec<Token>,
}

/// How many logits a rank has, and the place of its first one.
fn owned(rank: usize, world_size: usize) -> Result<(usize, usize)> {
    head::head_rows_for_world(rank, world_size)
        .zip(head::head_row_offset_for_world(rank, world_size))
        .ok_or_else(|| Error::new(format!("no tokens for rank {rank} of {world_size}")))
}

fn part(from: usize, each: usize, count: usize) -> Range<usize> {
    from..from + each * count
}

/// What the rows draw with. The first of the four streams counts alone, and each row has a mask. `stored_rows_ready`.
fn fill(here: &mut [u32], rows: &[orders::Again]) {
    for (at, of) in rows.iter().enumerate() {
        here[SEEDS + 2 * at] = of.sample.seed as u32;
        here[SEEDS + 2 * at + 1] = (of.sample.seed >> 32) as u32;
        here[POSITIONS + 2 * at] = of.position;
        here[TEMPERATURES + at] = of.sample.temperature;
        here[WEIGHED + 4 * at] = 1.0_f32.to_bits();
        here[LIMITED + at / 4] |= 1 << (8 * (at % 4));
    }
}

impl Again {
    pub fn new(device: &Device, rank: usize, world_size: usize) -> Result<Self> {
        let (most, _) = owned(0, world_size)?;
        let logits = MOST_AGAIN * most * world_size;
        Ok(Self {
            words: device.zeros("d_masked", WORDS)?,
            here: device.pinned("h_masked", FOUND + size_of::<[Candidate; MOST_AGAIN]>() / 4)?,
            logits: device.zeros("d_masked_logits", logits)?,
            logits_here: (rank == 0).then(|| device.pinned("h_row_logits", logits)).transpose()?,
            left: Vec::new(),
        })
    }

    /// Brings the rows and what they draw with to the GPU, and finds their logits for this rank's part of the vocabulary. They
    /// go to `at`. `queue_stored_rows`.
    fn show(
        &mut self, on: On<'_>, weights: &Weights, slots: &Slots, large: &mut products::Large, rows: &[orders::Again],
        masks: &[u32], at: Range<usize>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let count = rows.len();
        for (at, of) in rows.iter().enumerate() {
            let from = match of.row {
                Some(row) => stream.read(&slots.pass_last, part(row as usize * HIDDEN, HIDDEN, 1))?,
                None => stream.read(&slots.last, part(of.slot as usize * HIDDEN, HIDDEN, 1))?,
            };
            // The other three streams stay empty.
            let to = stream.write(&mut self.words, part(STREAMS + at * 2 * HIDDEN, HIDDEN / 2, 1))?;
            stream.copy(to.of()?, from)?;
        }
        let words = MASKS + masks.len();
        // What more rows have left behind these goes along, as in ds41-fast. Nobody reads it.
        let mut here = self.here.values_mut(..words)?;
        fill(&mut here, rows);
        here[MASKS..].copy_from_slice(masks);
        drop(here);
        stream.put(&mut self.words, 0, &self.here, ..words)?;

        let ([streams, weighed], [normed]) = stream.parts(
            &mut self.words, [part(STREAMS, 2 * HIDDEN, count), part(WEIGHED, 4, count)], [part(NORMED, HIDDEN / 2, count)],
        )?;
        let program = &kernels.core.mix_and_norm;
        program.mix_and_norm(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_mix_and_norm(shape))?,
            &*streams.of()?,
            &*weighed.of()?,
            &*stream.read(&weights.norm, ..)?.of()?,
            &mut *normed.of()?,
            &mut *stream.nothing_mut()?,
            EPSILON,
        )?;
        let normed = stream.read(&self.words, part(NORMED, HIDDEN / 2, count))?.of()?;
        products::plain_few(on, large, normed, &weights.head, stream.write(&mut self.logits, at)?)
    }
}

/// The rows are there, and none belongs to a slot in the middle of a chunk. `stored_rows_ready`.
fn check_rows<'a>(all: &Loaded, rows: impl Iterator<Item = &'a orders::Again> + Clone) -> Result<()> {
    for of in rows.clone() {
        check!((of.slot as usize) < SLOTS, "there is no slot {}", of.slot);
        check!(of.row.is_none_or(|row| (row as usize) < TAPPED), "the state after row {:?} isn't kept", of.row);
    }
    pause::check_whole(all, rows.filter(|of| of.row.is_none()).map(|of| of.slot))
}

/// `Order::Redraw`: each row's token among those that its mask allows. `sample_rows_masked`.
pub fn redraw(all: &mut Loaded, rows: &[orders::Again], masks: &[u32], world_size: usize) -> Result<Answer> {
    let count = rows.len();
    check!((1..=MOST_AGAIN).contains(&count) && masks.len() == count * MASK, "{count} rows draw again");
    check_rows(all, rows.iter())?;
    let Loaded { gpu, weights, slots, layers, passes, .. } = &mut *all;
    let (on, stream, again) = (gpu.on(), &gpu.stream, &mut passes.again);
    let (width, first) = owned(weights.rank, world_size)?;
    again.show(on, weights, slots, &mut layers.rows.large, rows, masks, 0..count * width)?;

    let program = &on.kernels.core.head;
    let ([hidden, seeds, positions, temperatures, limited, allowed], [scores, tokens]) = stream.parts(
        &mut again.words,
        [
            part(NORMED, HIDDEN / 2, count),
            part(SEEDS, 2, count),
            part(POSITIONS, 2, count),
            part(TEMPERATURES, 1, count),
            LIMITED..MASKS,
            part(MASKS, MASK, count),
        ],
        [part(SCORES, 2, count), part(TOKENS, 1, count)],
    )?;
    program.choose_tokens(
        stream,
        &*on.kernels.one(count, 256, |shape| program.prepare_choose_tokens(shape))?,
        &*stream.read(&again.logits, ..count * width)?,
        &*hidden.of()?,
        &*seeds.of()?,
        &*positions.of()?,
        &*temperatures.of()?,
        &*limited.bytes::<u8>(0..count)?,
        &*allowed,
        &mut *scores.of()?,
        &mut *tokens.of()?,
        &*slots.faults.head()?,
        width as u32,
        first as u32,
        MASK as u32,
    )?;
    let program = &on.kernels.core.slots;
    let found = FOUND..FOUND + count * size_of::<Candidate>() / 4;
    program.pack_candidates(
        stream,
        &*on.kernels.one(1, 32, |shape| program.prepare_pack_candidates(shape))?,
        &*stream.read(&again.words, part(SCORES, 2, count))?.of()?,
        &*stream.read(&again.words, part(TOKENS, 1, count))?.of()?,
        &mut *stream.write_here(&mut again.here, found.clone())?.of()?,
        &*stream.nothing()?,
        0,
        &*stream.nothing()?,
        &*stream.nothing()?,
        &*stream.nothing()?,
        &*stream.nothing()?,
        &*stream.nothing()?,
    )?;
    stream.finish()?;
    if world_size > 1 {
        check!(gpu.ring.vote(true)?, "another rank could not draw again");
    }
    let mut own: Vec<Candidate> = again.here.values(found)?
        .chunks_exact(4)
        .map(|of| Candidate(u64::from(of[0]) | u64::from(of[1]) << 32, of[2], of[3]))
        .collect();
    for (candidate, of) in own.iter_mut().zip(rows) {
        if slots.faults.first(of.slot as usize).is_some_and(|first| first <= of.position) {
            candidate.0 = f64::INFINITY.to_bits();
        }
    }
    Ok(super::tokens(&head::best_by_host_for_world(&*gpu.ring, weights.rank, world_size, &own)?))
}

/// `Order::Weigh`: what each row's logits say of its request's filter. Rank 0 gets them from all ranks, and the others say
/// nothing. `gather_row_logits`.
pub fn weigh(all: &mut Loaded, rows: &[Weighing], masks: &[u32], world_size: usize) -> Result<Answer> {
    let count = rows.len();
    check!((1..=MOST_AGAIN).contains(&count), "{count} rows are weighed");
    check!(masks.is_empty() || masks.len() == count * MASK, "{} words for the masks of {count} rows", masks.len());
    let these: Vec<_> = rows.iter().map(|of| of.again).collect();
    check_rows(all, these.iter())?;
    let Loaded { gpu, weights, slots, layers, passes, .. } = &mut *all;
    let (on, stream, again) = (gpu.on(), &gpu.stream, &mut passes.again);
    let (width, _) = owned(weights.rank, world_size)?;
    check!(width * world_size == VOCABULARY, "{world_size} ranks don't have equal parts of the tokens");
    let each = count * width;
    again.show(on, weights, slots, &mut layers.rows.large, &these, &[], part(weights.rank * each, each, 1))?;
    if world_size > 1 {
        stream.finish()?;
        check!(gpu.ring.vote(true)?, "another rank could not weigh");
        gpu.ring.gather(stream, &mut stream.write(&mut again.logits, ..world_size * each)?.of()?)?;
    }
    if let Some(here) = &mut again.logits_here {
        stream.get(here, 0, &again.logits, ..world_size * each)?;
    }
    stream.finish()?;
    if world_size > 1 {
        gpu.ring.check()?;
        check!(gpu.ring.vote(true)?, "another rank could not weigh");
    }
    let Some(here) = &again.logits_here else { return Ok(Answer::Weighed(vec![Weighed::default(); count])) };
    let logits = here.values(..world_size * each)?;
    let said = rows.iter().enumerate().map(|(at, of)| {
        let mut said = Weighed { faulty: true, ..Weighed::default() };
        if slots.faults.first(of.again.slot as usize).is_none_or(|first| first > of.again.position) {
            let logits = (0..world_size).flat_map(|rank| &logits[part(rank * each + at * width, width, 1)]);
            let allowed = (!masks.is_empty()).then(|| &masks[part(at * MASK, MASK, 1)]);
            said = weigh::weigh(logits, allowed, of, &mut again.left);
        }
        said
    });
    Ok(Answer::Weighed(said.collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::Sample;

    #[test]
    fn each_row_draws_with_its_own() {
        let row = |at: u32| {
            let sample = Sample { seed: u64::from(at) << 32 | 7, temperature: 30 + at };
            orders::Again { row: Some(at), slot: 40 + at, position: 1000 + at, sample }
        };
        let mut here = vec![0; MASKS];
        fill(&mut here, &[1, 2, 3, 4, 5].map(row));
        assert_eq!(here[SEEDS..SEEDS + 12], [7, 1, 7, 2, 7, 3, 7, 4, 7, 5, 0, 0]);
        assert_eq!(here[POSITIONS..POSITIONS + 12], [1001, 0, 1002, 0, 1003, 0, 1004, 0, 1005, 0, 0, 0]);
        assert_eq!(here[TEMPERATURES..WEIGHED], [31, 32, 33, 34, 35, 0, 0, 0]);
        let first = [1.0_f32.to_bits(), 0, 0, 0];
        assert_eq!(here[WEIGHED..WEIGHED + 24], [first, first, first, first, first, [0; 4]].concat());
        assert_eq!(here[LIMITED..], [0x0101_0101, 1]);
    }
}
