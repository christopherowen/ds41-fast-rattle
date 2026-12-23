//! The four streams of a row around each half of a layer, for a few rows.
//!
//! This is the example of how a phase is written: `tests/trace/compare.py` compares it with ds41-fast for a prompt of
//! 100 tokens. `forward_single_layer_impl` launches these kernels.

use super::{EPSILON, Rows};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::model::HIDDEN;
use crate::ring::{Meanwhile, Mixing, Sent};
use crate::memory::Fixed;
use crate::weights::Mix;
use std::mem::swap;

/// For how many rows there is room in `Rows::parts`. `kMhcSplitScratchMaxM`.
pub const PARTED: usize = 128;

impl Rows {
    /// Makes the input of the first half of a layer from the streams: in fp8, and if `whole`, in bf16 too.
    pub fn start(&mut self, on: On<'_>, mix: &Mix, rows: usize, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.streams.premixing;
        program.mix_and_quantize(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_mix_and_quantize(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.weighed, ..rows * 4)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.scale, ..rows)?,
            &mut *if whole { stream.write(&mut self.input, ..rows * HIDDEN)?.of()? } else { stream.nothing_mut()? },
            &mut *stream.write(&mut self.codes, ..rows * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, ..rows * HIDDEN / 32)?,
            EPSILON,
            whole.into(),
        )?;
        Ok(())
    }

    /// `start` in decode passes, with a kernel for a few rows. `rt_mhc_pre_mix_rmsnorm_kernel` with codes.
    pub fn start_few(&mut self, on: On<'_>, mix: &Mix, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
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

    /// Finds how the output of half a layer goes into the streams, and how these are weighed after that. In the last
    /// layer of a prompt only the last rows have an output, `kept` of them.
    pub fn share(&mut self, on: On<'_>, mix: &Mix, rows: usize, kept: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        check!(0 < kept && kept <= rows && kept <= PARTED, "{kept} of {rows} rows go on");
        let programs = &kernels.streams;
        let streams = stream.read(&self.streams, (rows - kept) * 4 * HIDDEN..rows * 4 * HIDDEN)?.of()?;
        let function = stream.read(&mix.function, ..)?.of()?;
        let mut parts = stream.write(&mut self.parts, ..kept * 24 * 40)?;
        // A block takes eight of the 24 numbers and one of the 40 parts, for all rows.
        macro_rules! project {
            ($kernel:ident, $prepare:ident, $threads:literal) => {
                programs.$kernel.$kernel(
                    stream,
                    &*kernels.two([3, 40], [$threads, 1], |shape| programs.$kernel.$prepare(shape))?,
                    &*streams,
                    &*function,
                    kept as u32,
                    &mut *parts,
                    // The last block could balance the mixes too. `balance` does it here.
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                )?
            };
        }
        match kept {
            ..=16 => project!(project_16_in_40, prepare_project_16_in_40, 128),
            ..=32 => project!(project_32_in_40, prepare_project_32_in_40, 128),
            ..=64 => project!(project_64_in_40, prepare_project_64_in_40, 128),
            ..=96 => project!(project_96_in_40, prepare_project_96_in_40, 192),
            _ => project!(project_128_in_40, prepare_project_128_in_40, 256),
        };
        drop((streams, function, parts));
        self.balance(on, mix, rows - kept, kept, true)
    }

    /// Balances the mixes of `kept` rows. These are whole, or in 40 parts and not scaled yet. The scales are those of
    /// the rows from `first` on.
    fn balance(&mut self, on: On<'_>, mix: &Mix, first: usize, kept: usize, in_parts: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        let numbers = kept * 24;
        // Rows that go on without those before them start at 0. After the end of the last layer they are back.
        let to = if in_parts { 0 } else { first };
        program.balance_mixes(
            stream,
            &*kernels.one(kept, 16, |shape| program.prepare_balance_mixes(shape))?,
            &*if in_parts { stream.nothing()? } else { stream.read(&self.mixes, ..numbers)? },
            &*if in_parts { stream.read(&self.parts, ..numbers * 40)?.of()? } else { stream.nothing()? },
            &*if in_parts { stream.read(&self.scale, first..first + kept)? } else { stream.nothing()? },
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &mut *stream.write(&mut self.next_weighed, to * 4..(to + kept) * 4)?,
            &mut *stream.write(&mut self.shares, ..kept * 4)?,
            &mut *stream.write(&mut self.crossed, ..kept * 16)?,
            if in_parts { 40 } else { 4 },
        )?;
        Ok(())
    }

    /// Puts the output of half a layer into the streams, and makes the input of the next half from them. Its mix is the
    /// one given here.
    pub fn go_on(&mut self, on: On<'_>, mix: &Mix, rows: usize, whole: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.streams.premixing;
        program.update_mix_and_quantize(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_update_mix_and_quantize(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.output, ..rows * HIDDEN)?.of()?,
            &*stream.read(&self.shares, ..rows * 4)?,
            &*stream.read(&self.crossed, ..rows * 16)?,
            &*stream.read(&self.next_weighed, ..rows * 4)?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.next, ..rows * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.next_scale, ..rows)?,
            &mut *if whole { stream.write(&mut self.input, ..rows * HIDDEN)?.of()? } else { stream.nothing_mut()? },
            &mut *stream.write(&mut self.codes, ..rows * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, ..rows * HIDDEN / 32)?,
            EPSILON,
            whole.into(),
        )?;
        self.turn();
        Ok(())
    }

    /// `go_on` in the last layer of a prompt, where only the last rows have an output, `kept` of them. It finds the
    /// mixes for the end of the layer too. The new streams are those of these rows on their own.
    pub fn go_on_last(&mut self, on: On<'_>, mix: &Mix, rows: usize, kept: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        check!(0 < kept && kept <= rows && kept <= PARTED, "{kept} of {rows} rows go on");
        let program = &kernels.streams.update_wide_and_norm_exact;
        program.update_wide_and_norm_exact(
            stream,
            &*kernels.one(kept.div_ceil(16), 128, |shape| program.prepare_update_wide_and_norm_exact(shape))?,
            &*stream.read(&self.streams, (rows - kept) * 4 * HIDDEN..rows * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.output, ..kept * HIDDEN)?.of()?,
            &*stream.read(&self.shares, ..kept * 4)?,
            &*stream.read(&self.crossed, ..kept * 16)?,
            &*stream.read(&self.next_weighed, ..kept * 4)?,
            &*stream.read(&mix.function, ..)?.of()?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.next, ..kept * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.mixes, ..kept * 24)?,
            &mut *stream.write(&mut self.input, ..kept * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.codes, ..kept * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, ..kept * HIDDEN / 32)?,
            &mut *stream.nothing_mut()?,
            kept as u32,
            EPSILON,
            1,
        )?;
        self.turn();
        self.balance(on, mix, rows - kept, kept, false)
    }

    /// `go_on` for the sum of what a kernel has sent to all ranks, in the kernel that waits for it. Decode passes do
    /// this at the end of nearly every half of a layer.
    pub fn sum_and_go_on(
        &mut self, on: On<'_>, mix: &Mix, rows: usize, sent: Sent, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        let mixing = Mixing {
            streams: stream.read(&self.streams, ..rows * 4 * HIDDEN)?,
            shares: stream.read(&self.shares, ..rows * 4)?,
            crossed: stream.read(&self.crossed, ..rows * 16)?,
            weighed: stream.read(&self.next_weighed, ..rows * 4)?,
            norm: stream.read(&mix.norm, ..)?,
            next: stream.write(&mut self.next, ..rows * 4 * HIDDEN)?,
            scale: stream.write(&mut self.next_scale, ..rows)?,
            input: stream.write(&mut self.input, ..rows * HIDDEN)?,
            codes: stream.write(&mut self.codes, ..rows * HIDDEN)?,
            scales: stream.write(&mut self.scales, ..rows * HIDDEN / 32)?,
            scratch: stream.write(&mut self.scratch, ..)?,
        };
        ring.sum_and_mix(stream, sent, mixing, meanwhile)?;
        self.turn();
        Ok(())
    }

    /// Only the sum, into `output`. It ends the last layer of a graph.
    pub fn sum(&mut self, on: On<'_>, rows: usize, sent: Sent, meanwhile: Meanwhile<'_>) -> Result<()> {
        let On { stream, ring, .. } = on;
        let mut output = stream.write(&mut self.output, ..rows * HIDDEN)?;
        match sent {
            Sent::Placed { halves } => ring.sum_placed(stream, &mut output, halves, meanwhile),
            Sent::Waves { halves } => ring.sum_waves(stream, &mut output, halves, meanwhile),
            Sent::TwoWaves => ring.sum_two_waves(stream, &mut output, meanwhile),
        }
    }

    /// What was next is now. Each half of a layer ends so, whichever kernel mixes.
    pub fn turn(&mut self) {
        swap(&mut self.streams, &mut self.next);
        swap(&mut self.weighed, &mut self.next_weighed);
        swap(&mut self.scale, &mut self.next_scale);
    }

    /// Makes only the rows in bf16, from row `first` on. The compressor of layer 20 needs them before the layer itself
    /// runs, and the head after all layers.
    pub fn norm(&mut self, on: On<'_>, norm: &Fixed<u16>, first: usize, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mix_and_norm;
        program.mix_and_norm(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_mix_and_norm(shape))?,
            &*stream.read(&self.streams, first * 4 * HIDDEN..(first + rows) * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.weighed, first * 4..(first + rows) * 4)?.of()?,
            &*stream.read(norm, ..)?.of()?,
            &mut *stream.write(&mut self.input, ..rows * HIDDEN)?.of()?,
            &mut *stream.nothing_mut()?,
            EPSILON,
        )?;
        Ok(())
    }

    /// Puts the output of half a layer into the streams, and no more. The new ones are at the rows from `first` on.
    pub fn update(&mut self, on: On<'_>, first: usize, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        program.update_streams(
            stream,
            &*kernels.two([3, rows], [256, 1], |shape| program.prepare_update_streams(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.output, ..rows * HIDDEN)?.of()?,
            &*stream.read(&self.shares, ..rows * 4)?.of()?,
            &*stream.read(&self.crossed, ..rows * 16)?.of()?,
            &mut *stream.write(&mut self.next, first * 4 * HIDDEN..(first + rows) * 4 * HIDDEN)?.of()?,
            1,
            640,
        )?;
        self.turn();
        Ok(())
    }
}
