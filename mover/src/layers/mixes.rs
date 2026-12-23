//! The four streams of a row around each half of a layer, for a few rows.
//!
//! This is the example of how a phase is written: `tests/trace/compare.py` compares it with ds41-fast for a prompt of
//! 100 tokens, up to the last layer. `forward_single_layer_impl` launches these kernels.

use super::{EPSILON, Rows};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::model::HIDDEN;
use crate::weights::Mix;
use std::mem::swap;

impl Rows {
    /// Makes the input of half a layer from the streams of so many rows, and how its output goes back into them. In
    /// the last layer only the last rows have an output, `kept` of them.
    pub fn mix(&mut self, on: On<'_>, mix: &Mix, rows: usize, kept: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        check!(0 < kept && kept <= rows, "{kept} of {rows} rows go on");
        let program = &kernels.core.small;
        program.inverse_rms(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_inverse_rms(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scale, ..rows)?,
            EPSILON,
        )?;
        let program = &kernels.pending.mixes;
        program.project_narrow(
            stream,
            &*kernels.two([24, rows.div_ceil(8)], [256, 1], |shape| program.prepare_project_narrow(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&mix.function, ..)?.of()?,
            &*stream.read(&self.scale, ..rows)?,
            &mut *stream.write(&mut self.mixes, ..rows * 24)?,
        )?;
        let program = &kernels.core.mhc;
        program.balance_mixes(
            stream,
            &*kernels.one(kept, 16, |shape| program.prepare_balance_mixes(shape))?,
            &*stream.read(&self.mixes, (rows - kept) * 24..rows * 24)?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &mut *stream.write(&mut self.next_weighed, ..kept * 4)?,
            &mut *stream.write(&mut self.shares, ..kept * 4)?,
            &mut *stream.write(&mut self.crossed, ..kept * 16)?,
            4,
        )?;
        program.mix_norm_quantize(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_mix_norm_quantize(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.weighed, ..rows * 4)?.of()?,
            &*stream.read(&mix.norm, ..)?,
            &mut *stream.write(&mut self.input, ..rows * HIDDEN)?,
            &mut *stream.write(&mut self.codes, ..rows * HIDDEN)?,
            &mut *stream.write(&mut self.scales, ..rows * HIDDEN / 32)?,
            EPSILON,
        )?;
        Ok(())
    }

    /// Makes only the rows in bf16. The compressor of layer 20 needs them before the layer itself runs.
    pub fn norm(&mut self, on: On<'_>, mix: &Mix, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        program.mix_and_norm(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_mix_and_norm(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.weighed, ..rows * 4)?.of()?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.input, ..rows * HIDDEN)?.of()?,
            &mut *stream.nothing_mut()?,
            EPSILON,
        )?;
        Ok(())
    }

    /// Puts the output of half a layer, in bf16, into the streams.
    pub fn update(&mut self, on: On<'_>, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        program.update_streams(
            stream,
            &*kernels.two([3, rows], [256, 1], |shape| program.prepare_update_streams(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.output, ..rows * HIDDEN / 2)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.shares, ..rows * 4)?.of()?,
            &*stream.read(&self.crossed, ..rows * 16)?.of()?,
            &mut *stream.write(&mut self.next, ..rows * 4 * HIDDEN)?.of()?,
            1,
            640,
        )?;
        swap(&mut self.streams, &mut self.next);
        swap(&mut self.weighed, &mut self.next_weighed);
        Ok(())
    }
}
