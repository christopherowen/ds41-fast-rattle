//! The four streams around each half of a layer, for rows that the ranks share. The kernels are others than those of
//! `layers/mixes.rs`: they find the mixes and the next input at once, and the streams stay where they are.

use super::{Batch, Long};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{EPSILON, Rows};
use crate::model::HIDDEN;
use crate::weights::Mix;
use std::ops::Range;

/// How many rows a block takes at once, and the most blocks that find room on the GPU beside each other.
const AT_ONCE: usize = 16;
const BLOCKS: usize = 96;
/// The bytes of each row before the memory of these blocks. A row's heads are as wide.
const BEFORE: usize = 16384;
/// Up to so many blocks if a kernel keeps no rows in bf16 and has as many to do as `MANY`: one for each processor.
const FEWER: usize = 48;
const MANY: usize = 3072;
/// What the kernels would step in a packet, in words, if they wrote one.
const STEP: u32 = super::PACKET as u32 / 16;

/// The elements of some rows that have `each` of them.
pub fn of(rows: &Range<usize>, each: usize) -> Range<usize> {
    rows.start * each..rows.end * each
}

/// So many blocks that each has as much to do, if they don't all run at the same time. `whole` says whether they keep
/// the rows in bf16. `mhc_p21b_grid`.
fn blocks(rows: usize, whole: bool) -> usize {
    let tiles = rows.div_ceil(AT_ONCE);
    tiles.div_ceil(tiles.div_ceil(if whole || rows < MANY { BLOCKS } else { FEWER }))
}

/// Memory in `Rows::shared` in which each block has its rows until their size is known. Before it, there is room for
/// what each row sends to the other ranks. `d_o_local`.
fn scratch(rows: &Rows, blocks: usize) -> Range<usize> {
    let start = rows.scale.len() * BEFORE;
    start..start + blocks * AT_ONCE * HIDDEN * size_of::<u16>()
}

/// Where a rank has what belongs to its rows around half a layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Places {
    /// The rows in the streams and in `Rows::weighed`.
    pub streams: Range<usize>,
    /// Those in `Rows::next_weighed`.
    pub weighed: Range<usize>,
    /// Those in `Rows::shares` and `Rows::crossed`, for the output of attention and for that of the experts.
    pub attention: Range<usize>,
    pub forward: Range<usize>,
    /// Those in `Rows::attended` and `Rows::made`.
    pub made: Range<usize>,
    /// Those in `Rows::input` and `Rows::scale`.
    pub input: Range<usize>,
    /// The numbers of the input in `Rows::codes`, and their scales in `Rows::scales`.
    pub codes: Range<usize>,
    pub scales: Range<usize>,
}

impl From<&Batch> for Places {
    fn from(batch: &Batch) -> Self {
        let own = || batch.own.clone();
        Self {
            streams: own(),
            weighed: own(),
            attention: own(),
            forward: batch.other(),
            made: batch.packed.clone(),
            input: own(),
            codes: batch.codes(HIDDEN),
            scales: batch.scales(HIDDEN),
        }
    }
}

impl Places {
    fn rows(&self) -> usize {
        self.streams.len()
    }
}

impl Long {
    /// Writes the weights of a mix as sums of three bf16, for the kernels below. They are in the way of those of the
    /// mix before. `rt_mhc_presplit_hc_fn_f32_p21b_kernel`.
    pub fn split(&mut self, on: On<'_>, mix: &Mix) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.prefill.split_weights;
        program.split_weights(
            stream,
            &*kernels.one(80, 256, |shape| program.prepare_split_weights(shape))?,
            &*stream.read(&mix.function, ..)?.of()?,
            &mut *stream.write(&mut self.split, ..)?,
        )?;
        Ok(())
    }

    /// Makes the input of a layer from the streams, in fp8, and if `whole`, in bf16 too. It also finds how the output
    /// of attention goes into the streams, and how these are weighed after that.
    pub fn start(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, to: &Places, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let blocks = blocks(to.rows(), whole);
        let scratch = scratch(rows, blocks);
        let program = &kernels.prefill.start_layer;
        program.start_layer(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_start_layer(shape))?,
            &*stream.read(&rows.streams, of(&to.streams, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.weighed, of(&to.streams, 4))?,
            &*stream.read(&self.split, ..)?.of()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut rows.next_weighed, of(&to.weighed, 4))?,
            &mut *stream.write(&mut rows.shares, of(&to.attention, 4))?,
            &mut *stream.write(&mut rows.crossed, of(&to.attention, 16))?,
            &mut *stream.write(&mut rows.shared, scratch)?.of()?,
            &mut *stream.write(&mut rows.input, of(&to.input, HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.codes, to.codes.clone())?.of()?,
            &mut *stream.write(&mut rows.scales, to.scales.clone())?.of()?,
            &mut *stream.nothing_mut()?,
            STEP,
            to.rows() as u32,
            EPSILON,
            whole.into(),
        )?;
        Ok(())
    }

    /// Puts the output of both halves of a layer, which are at `from`, into the streams, and does what `start` does for
    /// the next layer. The stream has to have waited for the output of the experts.
    pub fn go_on(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, from: &Places, to: &Places, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let count = from.rows();
        check!(to.input.len() == count, "{count} rows for a layer of {}", to.input.len());
        let blocks = blocks(count, whole);
        let scratch = scratch(rows, blocks);
        let program = &kernels.prefill.end_layer;
        // How attention's output goes into the streams is at another place for the next layer, or is overwritten.
        let apart = |each| if from.attention == to.attention { 0..0 } else { of(&to.attention, each) };
        let ([second_shares], [mut shares, mut next_shares]) =
            stream.parts(&mut rows.shares, [of(&from.forward, 4)], [of(&from.attention, 4), apart(4)])?;
        let ([second_crossed], [mut crossed, mut next_crossed]) =
            stream.parts(&mut rows.crossed, [of(&from.forward, 16)], [of(&from.attention, 16), apart(16)])?;
        program.end_layer(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_end_layer(shape))?,
            &mut *stream.write(&mut rows.streams, of(&from.streams, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.attended, of(&from.made, HIDDEN))?.of()?,
            &mut *shares,
            &mut *crossed,
            &*stream.read(&rows.made, of(&from.made, HIDDEN))?.of()?,
            &*second_shares,
            &*second_crossed,
            (HIDDEN / 8) as u32,
            count as u32,
            &*stream.read(&rows.weighed, of(&from.streams, 4))?,
            &*stream.read(&self.split, ..)?.of()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut rows.next_weighed, of(&to.weighed, 4))?,
            &mut *next_shares,
            &mut *next_crossed,
            &mut *stream.write(&mut rows.shared, scratch)?.of()?,
            &mut *stream.write(&mut rows.input, of(&to.input, HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.codes, to.codes.clone())?.of()?,
            &mut *stream.write(&mut rows.scales, to.scales.clone())?.of()?,
            &mut *stream.nothing_mut()?,
            STEP,
            count as u32,
            EPSILON,
            whole.into(),
        )?;
        Ok(())
    }

    /// Between the halves of a layer: the input of the experts, and how their output goes into the streams. These stay
    /// as they are, and `go_on` adds both halves to them. The kernel that finds the scores of the experts norms the
    /// input, and makes its codes.
    pub fn halfway(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, at: &Places) -> Result<()> {
        self.between(on, rows, mix, at, None)
    }

    /// The same, but with the input normed. Its codes go to `packed` in `Rows::shared`, where each row has so many
    /// bytes, and if `coded`, also to `Rows::codes`.
    pub fn halfway_and_pack(
        &self, on: On<'_>, rows: &mut Rows, mix: &Mix, at: &Places, packed: (Range<usize>, usize), coded: bool,
    ) -> Result<()> {
        self.between(on, rows, mix, at, Some((packed, coded)))
    }

    fn between(
        &self, on: On<'_>, rows: &mut Rows, mix: &Mix, at: &Places, packed: Option<((Range<usize>, usize), bool)>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let blocks = blocks(at.rows(), true);
        let scratch = scratch(rows, blocks);
        let ([], [mut shares, mut second_shares]) =
            stream.parts(&mut rows.shares, [], [of(&at.attention, 4), of(&at.forward, 4)])?;
        let ([], [mut crossed, mut second_crossed]) =
            stream.parts(&mut rows.crossed, [], [of(&at.attention, 16), of(&at.forward, 16)])?;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $scratch:expr, $codes:expr, $scales:expr, $packed:expr, $step:expr) => {{
                let program = &kernels.prefill.$name;
                program.$name(
                    stream,
                    &*kernels.one(blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.streams, of(&at.streams, 4 * HIDDEN))?.of()?,
                    &*stream.read(&rows.attended, of(&at.made, HIDDEN))?.of()?,
                    &mut *shares,
                    &mut *crossed,
                    &*stream.read(&rows.next_weighed, of(&at.weighed, 4))?,
                    &*stream.read(&self.split, ..)?.of()?,
                    &*stream.read(&mix.scale, ..)?,
                    &*stream.read(&mix.base, ..)?,
                    &*stream.read(&mix.norm, ..)?.of()?,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.write(&mut rows.weighed, of(&at.streams, 4))?,
                    &mut *second_shares,
                    &mut *second_crossed,
                    &mut *$scratch,
                    &mut *stream.write(&mut rows.input, of(&at.input, HIDDEN))?.of()?,
                    &mut *$codes,
                    &mut *$scales,
                    &mut *$packed,
                    $step,
                    &mut *stream.write(&mut rows.scale, at.input.clone())?,
                    at.rows() as u32,
                    EPSILON,
                )?
            }};
        }
        let Some(((packed, step), coded)) = packed else {
            launch!(
                between_halves_and_norm_later,
                prepare_between_halves_and_norm_later,
                stream.write(&mut rows.shared, scratch)?.of()?,
                stream.nothing_mut()?,
                stream.nothing_mut()?,
                stream.nothing_mut()?,
                STEP
            );
            return Ok(());
        };
        let ([], [packed, scratch]) = stream.parts(&mut rows.shared, [], [packed, scratch])?;
        let only = |range: &Range<usize>| if coded { range.clone() } else { 0..0 };
        launch!(
            between_halves,
            prepare_between_halves,
            scratch.of()?,
            stream.write(&mut rows.codes, only(&at.codes))?.of()?,
            stream.write(&mut rows.scales, only(&at.scales))?.of()?,
            packed.of()?,
            (step / 16) as u32
        );
        Ok(())
    }

    /// Puts the output of both halves of a layer into the streams, and no more: what comes next isn't a layer that goes
    /// on by itself. The stream has to have waited for the output of the experts.
    pub fn end(&self, on: On<'_>, rows: &mut Rows, at: &Places) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.streams.next;
        program.update_twice(
            stream,
            &*kernels.two([3, at.rows()], [256, 1], |shape| program.prepare_update_twice(shape))?,
            &mut *stream.write(&mut rows.streams, of(&at.streams, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.attended, of(&at.made, HIDDEN))?.of()?,
            &*stream.read(&rows.shares, of(&at.attention, 4))?,
            &*stream.read(&rows.crossed, of(&at.attention, 16))?,
            &*stream.read(&rows.made, of(&at.made, HIDDEN))?.of()?,
            &*stream.read(&rows.shares, of(&at.forward, 4))?,
            &*stream.read(&rows.crossed, of(&at.forward, 16))?,
            (HIDDEN / 8) as u32,
            at.rows() as u32,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_blocks_are_those_of_ds41_fast() {
        assert_eq!([896, 912, 1120, 1130, 1792, 2304].map(|rows| super::blocks(rows, false)), [56, 57, 70, 71, 56, 72]);
        assert_eq!([(3072, false), (3072, true)].map(|(rows, whole)| super::blocks(rows, whole)), [48, 96]);
    }
}
