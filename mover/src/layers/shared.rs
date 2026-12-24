//! Layers whose rows the ranks share. Each has a block of a quarter of them, or every fourth row. The kernels around
//! the halves are those of a prompt in two batches: `long/mixes.rs`. The streams stay as they are until a layer ends,
//! and then get what both halves have made.

use super::experts::PACKED;
use super::experts::shared::{norms_later, packed};
use super::{Form, Halves, Layers, Rows};
use crate::check;
use crate::digests::dump::dump;
use crate::error::Result;
use crate::kernels::On;
pub use crate::long::mixes::Places;
use crate::long::plan::Batch;
use crate::model::{HIDDEN, RANKS, SCALED};
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::{Layer, Weights};
use std::ops::Range;

/// How many of the rows that come out of a layer a rank has. Some ranks may have one less, or the last one up to three.
pub fn each(half: &Halves) -> usize {
    half.kept().div_ceil(RANKS)
}

/// Where a rank has the rows of a layer from `first` on, which is `half.from` before attention, and `half.first` after
/// it.
///
/// A block is at the same place everywhere, as if this rank had all rows, but only the rank's own rows are in what
/// attention and the experts have made. Fourths have their own places in the streams, and start at the first one in
/// most other buffers. `Rows::shares` and `Rows::crossed` are in three parts then. The last one belongs to the experts,
/// and the layers take turns with the others, so that one can end while the next one starts.
pub fn places(rows: &Rows, half: &Halves, rank: usize, first: usize) -> Result<Places> {
    if half.form == Form::Blocks {
        check!(half.from == 0 && half.first == 0, "blocks of only some rows");
        return Ok(Places::from(&Batch::one(half.end, rank)?));
    }
    check!(half.form == Form::Fourths, "the ranks don't share the rows of layer {}", half.layer);
    let (all, own) = (half.own(rank, half.from), half.own(rank, first));
    let (count, before) = (own.len(), own.start - all.start);
    // `Rows::new` has added four rows.
    let part = (rows.scale.len() - 4) / 3;
    check!(0 < count && all.len() <= part, "{count} of {} rows, with room for {part}", all.len());
    let here = |part: usize, start: usize| part + start..part + start + count;
    let numbers = |each: usize| 0..count * each;
    Ok(Places {
        streams: own,
        weighed: here(0, before),
        attention: here(rows.turn * part, before),
        forward: here(2 * part, 0),
        made: 0..count,
        input: 0..count,
        codes: numbers(HIDDEN),
        scales: numbers(HIDDEN / SCALED),
    })
}

impl Layers {
    /// One layer.
    pub(super) fn run_shared(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
    ) -> Result<()> {
        let Self { rows, attention, experts, long } = self;
        let (layer, rank) = (&weights.layers[half.layer], weights.rank);
        // Compressed entries are made of rows in bf16, and searched with them.
        let whole = |layer: &Layer| layer.chooser.is_some() || layer.compressor.is_some();
        if half.starts {
            rows.turn = 0;
            let to = places(rows, &half, rank, half.from)?;
            long.split(on, &layer.attention_mix)?;
            long.start(on, rows, &layer.attention_mix, &to, whole(layer))?;
        }
        let of = |range: &Range<usize>, each: usize| range.start * each..range.end * each;
        let (stream, at) = (on.stream, places(rows, &half, rank, half.from)?);
        dump(stream, "in-codes", &*stream.read(&rows.codes, at.codes.clone())?)?;
        dump(stream, "in-scales", &*stream.read(&rows.scales, at.scales.clone())?)?;
        dump(stream, "in-streams", &*stream.read(&rows.streams, of(&at.streams, 4 * HIDDEN))?)?;
        dump(stream, "in-x", &*stream.read(&rows.input, of(&at.input, HIDDEN))?)?;
        dump(stream, "in-post", &*stream.read(&rows.shares, of(&at.attention, 4))?)?;
        dump(stream, "in-comb", &*stream.read(&rows.crossed, of(&at.attention, 16))?)?;
        attention.run(on, half, weights, slots, pass, rows)?;

        let at = places(rows, &half, rank, half.first)?;
        dump(stream, "attended", &*stream.read(&rows.attended, of(&at.made, HIDDEN))?)?;
        long.split(on, &layer.forward_mix)?;
        if norms_later(&half, &at) {
            long.halfway(on, rows, &layer.forward_mix, &at)?;
        } else {
            let packed: Range<usize> = packed(&half, rank, &at);
            long.halfway_and_pack(on, rows, &layer.forward_mix, &at, (packed, PACKED), half.form == Form::Blocks)?;
        }
        dump(stream, "mid-codes", &*stream.read(&rows.codes, at.codes.clone())?)?;
        dump(stream, "mid-scales", &*stream.read(&rows.scales, at.scales.clone())?)?;
        dump(stream, "mid-x", &*stream.read(&rows.input, of(&at.input, HIDDEN))?)?;
        dump(stream, "mid-post", &*stream.read(&rows.shares, of(&at.forward, 4))?)?;
        dump(stream, "mid-comb", &*stream.read(&rows.crossed, of(&at.forward, 16))?)?;
        experts.run_shared(on, half, weights, pass.images(), rows, long, &at)?;
        dump(stream, "made", &*stream.read(&rows.made, of(&at.made, HIDDEN))?)?;
        if !half.goes_on {
            return long.end(on, rows, &at);
        }
        let next = &weights.layers[half.layer + 1];
        rows.turn = 1 - rows.turn;
        // The rows that come out of this layer go into the next one.
        let to = places(rows, &Halves { from: half.first, ..half }, rank, half.first)?;
        long.split(on, &next.attention_mix)?;
        long.go_on(on, rows, &next.attention_mix, &at, &to, whole(next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::plan;
    use crate::work::Kind;

    #[test]
    fn some_ranks_have_one_row_less() {
        let layers = plan::plan(Kind::PromptEnd, 1000, Some(0)).unwrap();
        let half = layers[33];
        assert_eq!((half.form, half.from, half.first, each(&half)), (Form::Fourths, 110, 237, 191));
        let own: Vec<usize> = (0..RANKS).map(|rank| half.own(rank, half.first).len()).collect();
        assert_eq!(own, [190, 191, 191, 191]);
    }
}
