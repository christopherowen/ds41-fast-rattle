//! The four streams of a batch's rows around each half of a layer. The kernels are others than those of
//! `layers/mixes.rs`: they find the mixes and the next input at once, and the streams stay where they are.

use super::{Batch, Long};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{EPSILON, Rows};
use crate::model::HIDDEN;
use crate::weights::Mix;
use std::ops::Range;

/// How many rows a block takes at once, and the most blocks that find room on the GPU beside each other.
const AT_ONCE: usize = 16;
const BLOCKS: usize = 96;
/// What the kernels would step in a packet, in words, if they wrote one.
const STEP: u32 = super::PACKET as u32 / 16;

/// The elements of some rows that have `each` of them.
pub fn of(rows: &Range<usize>, each: usize) -> Range<usize> {
    rows.start * each..rows.end * each
}

/// So many blocks that each has as much to do, if they don't all run at the same time. `p21b_grid_blocks`.
fn blocks(rows: usize) -> usize {
    let tiles = rows.div_ceil(AT_ONCE);
    tiles.div_ceil(tiles.div_ceil(BLOCKS))
}

/// A row in the memory that each block has for its rows until their size is known.
fn scratch(blocks: usize) -> Range<usize> {
    0..blocks * AT_ONCE * HIDDEN * size_of::<u16>()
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
    pub fn start(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, batch: &Batch, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, blocks) = (&batch.own, blocks(batch.own.len()));
        let program = &kernels.prefill.start_layer;
        program.start_layer(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_start_layer(shape))?,
            &*stream.read(&rows.streams, of(own, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.weighed, of(own, 4))?,
            &*stream.read(&self.split, ..)?.of()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut rows.next_weighed, of(own, 4))?,
            &mut *stream.write(&mut rows.shares, of(own, 4))?,
            &mut *stream.write(&mut rows.crossed, of(own, 16))?,
            &mut *stream.write(&mut rows.shared, scratch(blocks))?.of()?,
            &mut *stream.write(&mut rows.input, of(own, HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.codes, batch.codes(HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.scales, batch.scales(HIDDEN))?.of()?,
            &mut *stream.nothing_mut()?,
            STEP,
            own.len() as u32,
            EPSILON,
            whole.into(),
        )?;
        Ok(())
    }

    /// Puts the output of both halves of the layer before into the streams, and does what `start` does. The stream has
    /// to have waited for the output of the experts.
    pub fn go_on(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, batch: &Batch, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, other, blocks) = (&batch.own, &batch.other(), blocks(batch.own.len()));
        let program = &kernels.prefill.end_layer;
        let ([second_shares], [mut shares]) = stream.parts(&mut rows.shares, [of(other, 4)], [of(own, 4)])?;
        let ([second_crossed], [mut crossed]) = stream.parts(&mut rows.crossed, [of(other, 16)], [of(own, 16)])?;
        program.end_layer(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_end_layer(shape))?,
            &mut *stream.write(&mut rows.streams, of(own, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.attended, of(&batch.packed, HIDDEN))?.of()?,
            &mut *shares,
            &mut *crossed,
            &*stream.read(&rows.made, of(&batch.packed, HIDDEN))?.of()?,
            &*second_shares,
            &*second_crossed,
            (HIDDEN / 8) as u32,
            own.len() as u32,
            &*stream.read(&rows.weighed, of(own, 4))?,
            &*stream.read(&self.split, ..)?.of()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut rows.next_weighed, of(own, 4))?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut rows.shared, scratch(blocks))?.of()?,
            &mut *stream.write(&mut rows.input, of(own, HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.codes, batch.codes(HIDDEN))?.of()?,
            &mut *stream.write(&mut rows.scales, batch.scales(HIDDEN))?.of()?,
            &mut *stream.nothing_mut()?,
            STEP,
            own.len() as u32,
            EPSILON,
            whole.into(),
        )?;
        Ok(())
    }

    /// Between the halves of a layer: the input of the experts, which isn't normed yet, and how their output goes into
    /// the streams. These stay as they are, and `go_on` adds both halves to them.
    pub fn halfway(&self, on: On<'_>, rows: &mut Rows, mix: &Mix, batch: &Batch) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, other, blocks) = (&batch.own, &batch.other(), blocks(batch.own.len()));
        let program = &kernels.prefill.between_halves_and_norm_later;
        let ([], [mut shares, mut second_shares]) = stream.parts(&mut rows.shares, [], [of(own, 4), of(other, 4)])?;
        let ([], [mut crossed, mut second_crossed]) =
            stream.parts(&mut rows.crossed, [], [of(own, 16), of(other, 16)])?;
        program.between_halves_and_norm_later(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_between_halves_and_norm_later(shape))?,
            &*stream.read(&rows.streams, of(own, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.attended, of(&batch.packed, HIDDEN))?.of()?,
            &mut *shares,
            &mut *crossed,
            &*stream.read(&rows.next_weighed, of(own, 4))?,
            &*stream.read(&self.split, ..)?.of()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut rows.weighed, of(own, 4))?,
            &mut *second_shares,
            &mut *second_crossed,
            &mut *stream.write(&mut rows.shared, scratch(blocks))?.of()?,
            &mut *stream.write(&mut rows.input, of(own, HIDDEN))?.of()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            STEP,
            &mut *stream.write(&mut rows.scale, own.clone())?,
            own.len() as u32,
            EPSILON,
        )?;
        Ok(())
    }

    /// Puts the output of both halves of a layer into the streams, and no more: what comes next isn't a layer that goes
    /// on by itself. The stream has to have waited for the output of the experts.
    pub fn end(&self, on: On<'_>, rows: &mut Rows, batch: &Batch) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, other) = (&batch.own, &batch.other());
        let program = &kernels.streams.next;
        program.update_twice(
            stream,
            &*kernels.two([3, own.len()], [256, 1], |shape| program.prepare_update_twice(shape))?,
            &mut *stream.write(&mut rows.streams, of(own, 4 * HIDDEN))?.of()?,
            &*stream.read(&rows.attended, of(&batch.packed, HIDDEN))?.of()?,
            &*stream.read(&rows.shares, of(own, 4))?,
            &*stream.read(&rows.crossed, of(own, 16))?,
            &*stream.read(&rows.made, of(&batch.packed, HIDDEN))?.of()?,
            &*stream.read(&rows.shares, of(other, 4))?,
            &*stream.read(&rows.crossed, of(other, 16))?,
            (HIDDEN / 8) as u32,
            own.len() as u32,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_blocks_are_those_of_ds41_fast() {
        assert_eq!([896, 912, 1120, 1130, 1792, 2304].map(super::blocks), [56, 57, 70, 71, 56, 72]);
    }
}
