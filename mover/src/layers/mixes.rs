//! The four streams of a row around each half of a layer, where each rank has all rows.
//!
//! This is the example of how a phase is written: `tests/trace/compare.py` compares it with ds41-fast for a prompt of
//! 100 tokens. `forward_single_layer_impl` launches these kernels.

use super::{EPSILON, Rows};
use crate::check;
use crate::device::Stream;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Fixed;
use crate::model::HIDDEN;
use crate::ring::{Meanwhile, Mixing, Sent};
use crate::weights::Mix;
use std::mem::swap;
use std::ops::Range;

/// For how many rows there is room in `Rows::parts`. `kMhcSplitScratchMaxM`.
pub const PARTED: usize = 128;

/// The halves of a layer. In decode passes each finds its mixes beside itself, and has an event for that.
#[derive(Clone, Copy, Debug)]
pub enum Half {
    Attention,
    Forward,
}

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
        self.projected = false;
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
        check!(0 < kept && kept <= rows, "{kept} of {rows} rows go on");
        self.project(on, mix, rows - kept..rows, false)?;
        self.balance(on, mix, rows - kept, 0, kept, true)
    }

    /// The same in decode passes, for all rows. It runs beside the half itself, on `side.mhc`, and `sum_and_go_on` or
    /// `sum` wait for it. If the pass or a graph `starts` with this half, nobody has found the size of the rows yet.
    pub fn share_beside(&mut self, on: On<'_>, mix: &Mix, half: Half, starts: bool, rows: usize) -> Result<()> {
        let mhc = &on.side.mhc;
        on.stream.record(&self.fork)?;
        mhc.wait_for(&self.fork)?;
        if starts {
            self.measure(On { stream: mhc, ..on }, rows)?;
        }
        for first in (0..rows).step_by(PARTED) {
            self.project(On { stream: mhc, ..on }, mix, first..rows.min(first + PARTED), true)?;
        }
        mhc.record(&self.mixed[half as usize])
    }

    /// Finds one over the root mean square of each row's streams. Else the kernel that made the streams has done so.
    /// `rt_mhc_rsqrt_kernel`.
    pub(super) fn measure(&mut self, on: On<'_>, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.small;
        program.inverse_rms(
            stream,
            &*kernels.one(rows, 256, |shape| program.prepare_inverse_rms(shape))?,
            &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scale, ..rows)?,
            EPSILON,
        )?;
        Ok(())
    }

    /// Makes the 24 numbers of the mixes of up to `PARTED` rows, in 40 parts each. If `balances`, the last block does
    /// what `balance` does too. Passes of up to eight rows have a kernel that balances two of them at once.
    fn project(&mut self, on: On<'_>, mix: &Mix, rows: Range<usize>, balances: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (programs, count) = (&kernels.streams, rows.len());
        check!(count <= PARTED, "the mixes of {count} rows in parts");
        let of = |each: usize| rows.start * each..rows.end * each;
        // A block takes eight of the 24 numbers and one of the 40 parts, for all rows.
        macro_rules! project {
            ($kernel:ident, $prepare:ident, $threads:literal) => {{
                let program = &programs.$kernel;
                program.$kernel(
                    stream,
                    &*kernels.two([3, 40], [$threads, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&self.streams, of(4 * HIDDEN))?.of()?,
                    &*stream.read(&mix.function, ..)?.of()?,
                    count as u32,
                    &mut *stream.write(&mut self.parts, ..count * 24 * 40)?,
                    &*if balances { stream.write(&mut self.arrived, ..1)? } else { stream.nothing_mut()? }.shared()?,
                    &*if balances { stream.read(&self.scale, of(1))? } else { stream.nothing()? },
                    &*if balances { stream.read(&mix.scale, ..)? } else { stream.nothing()? },
                    &*if balances { stream.read(&mix.base, ..)? } else { stream.nothing()? },
                    &mut *if balances { stream.write(&mut self.next_weighed, of(4))? } else { stream.nothing_mut()? },
                    &mut *if balances { stream.write(&mut self.shares, of(4))? } else { stream.nothing_mut()? },
                    &mut *if balances { stream.write(&mut self.crossed, of(16))? } else { stream.nothing_mut()? },
                )?
            }};
        }
        match count {
            ..=8 if balances && rows.start == 0 => {
                project!(project_16_in_40_paired, prepare_project_16_in_40_paired, 128)
            }
            ..=16 => project!(project_16_in_40, prepare_project_16_in_40, 128),
            ..=32 => project!(project_32_in_40, prepare_project_32_in_40, 128),
            ..=64 => project!(project_64_in_40, prepare_project_64_in_40, 128),
            ..=96 => project!(project_96_in_40, prepare_project_96_in_40, 192),
            _ => project!(project_128_in_40, prepare_project_128_in_40, 256),
        }
        Ok(())
    }

    /// Balances the mixes of `kept` rows. These are whole, in `mixes` from row `from` on, or in 40 parts and not scaled
    /// yet, with the scales from row `from` on. The new weights go to the rows from `to` on: rows that go on without
    /// those before them start at 0, and after the end of the layer they are back.
    pub fn balance(
        &mut self, on: On<'_>, mix: &Mix, from: usize, to: usize, kept: usize, in_parts: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        program.balance_mixes(
            stream,
            &*kernels.one(kept, 16, |shape| program.prepare_balance_mixes(shape))?,
            &*if in_parts { stream.nothing()? } else { stream.read(&self.mixes, from * 24..(from + kept) * 24)? },
            &*if in_parts { stream.read(&self.parts, ..kept * 24 * 40)?.of()? } else { stream.nothing()? },
            &*if in_parts { stream.read(&self.scale, from..from + kept)? } else { stream.nothing()? },
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &mut *stream.write(&mut self.next_weighed, to * 4..(to + kept) * 4)?,
            &mut *stream.write(&mut self.shares, ..kept * 4)?,
            &mut *stream.write(&mut self.crossed, ..kept * 16)?,
            // At 0 the kernel reads the whole numbers. With any other count it takes 0.0 if there are no parts.
            if in_parts { 40 } else { 0 },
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
        self.projected = false;
        Ok(())
    }

    /// `start` for many rows, or if the first of them don't go on. It finds the numbers for the mixes of all rows too,
    /// which `balance` then needs. The rows are those from `first` on.
    pub fn start_wide(&mut self, on: On<'_>, mix: &Mix, first: usize, rows: usize, whole: bool) -> Result<()> {
        self.start_wide_into(on, mix, first, 0, rows, whole)
    }

    /// Sequence-parallel `start_wide` operating exclusively on `[at..at + rows]` across streams, input, codes, and scales.
    pub fn start_wide_at(&mut self, on: On<'_>, mix: &Mix, at: usize, rows: usize, whole: bool) -> Result<()> {
        self.start_wide_into(on, mix, at, at, rows, whole)
    }

    fn start_wide_into(
        &mut self, on: On<'_>, mix: &Mix, first: usize, out_at: usize, rows: usize, whole: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, end, out_end) = (&kernels.streams.project_and_norm, first + rows, out_at + rows);
        program.project_and_norm(
            stream,
            &*kernels.one(rows.div_ceil(16), 128, |shape| program.prepare_project_and_norm(shape))?,
            &*stream.read(&self.streams, first * 4 * HIDDEN..end * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.weighed, first * 4..end * 4)?,
            &*stream.read(&mix.function, ..)?.of()?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.mixes, ..rows * 24)?,
            &mut *stream.write(&mut self.input, out_at * HIDDEN..out_end * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.codes, out_at * HIDDEN..out_end * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, out_at * (HIDDEN / 32)..out_end * (HIDDEN / 32))?,
            rows as u32,
            EPSILON,
            whole.into(),
        )?;
        self.projected = true;
        Ok(())
    }

    /// `go_on` for as many rows as `start_wide`. The streams are at the rows from `from` on, and the new ones and their
    /// weights at those from `to` on. One of the two is 0: between the halves of a layer the rows that go on are on
    /// their own.
    pub fn go_on_wide(
        &mut self, on: On<'_>, mix: &Mix, from: usize, to: usize, rows: usize, whole: bool,
    ) -> Result<()> {
        self.go_on_wide_into(on, mix, from, to, 0, rows, whole)
    }

    /// Sequence-parallel `go_on_wide` operating exclusively on `[at..at + rows]` while reading local `output[..rows]`.
    pub fn go_on_wide_at(&mut self, on: On<'_>, mix: &Mix, at: usize, rows: usize, whole: bool) -> Result<()> {
        self.go_on_wide_into(on, mix, at, at, at, rows, whole)
    }

    #[allow(clippy::too_many_arguments)]
    fn go_on_wide_into(
        &mut self, on: On<'_>, mix: &Mix, from: usize, to: usize, out_at: usize, rows: usize, whole: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, out_end) = (&kernels.streams.update_wide_and_norm_exact, out_at + rows);
        program.update_wide_and_norm_exact(
            stream,
            &*kernels.one(rows.div_ceil(16), 128, |shape| program.prepare_update_wide_and_norm_exact(shape))?,
            &*stream.read(&self.streams, from * 4 * HIDDEN..(from + rows) * 4 * HIDDEN)?.of()?,
            &*stream.read(&self.output, ..rows * HIDDEN)?.of()?,
            &*stream.read(&self.shares, ..rows * 4)?,
            &*stream.read(&self.crossed, ..rows * 16)?,
            &*stream.read(&self.next_weighed, to * 4..(to + rows) * 4)?,
            &*stream.read(&mix.function, ..)?.of()?,
            &*stream.read(&mix.norm, ..)?.of()?,
            &mut *stream.write(&mut self.next, to * 4 * HIDDEN..(to + rows) * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.mixes, ..rows * 24)?,
            &mut *stream.write(&mut self.input, out_at * HIDDEN..out_end * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.codes, out_at * HIDDEN..out_end * HIDDEN)?.of()?,
            &mut *stream.write(&mut self.scales, out_at * (HIDDEN / 32)..out_end * (HIDDEN / 32))?,
            &mut *stream.nothing_mut()?,
            rows as u32,
            EPSILON,
            whole.into(),
        )?;
        self.turn();
        self.projected = true;
        Ok(())
    }

    /// `go_on` for the sum of what a kernel has sent to all ranks, in the kernel that waits for it. Decode passes do
    /// this at the end of nearly every half of a layer. `mix` is the one of the next half. How the output of this one,
    /// `half`, goes into the streams comes from another stream, and is recorded in `mixed`.
    pub fn sum_and_go_on(&mut self, on: On<'_>, mix: &Mix, half: Half, rows: usize, sent: Sent) -> Result<()> {
        let On { stream, ring, .. } = on;
        stream.wait_for(&self.mixed[half as usize])?;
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
        ring.sum_and_mix(stream, sent, mixing)?;
        self.turn();
        Ok(())
    }

    /// Only the sum, into `output`. It ends the last layer of a graph.
    pub fn sum(&mut self, on: On<'_>, half: Half, rows: usize, sent: Sent) -> Result<()> {
        let On { stream, ring, .. } = on;
        let mut mixed = |on: &Stream| on.wait_for(&self.mixed[half as usize]);
        sent.sum(ring, stream, &mut stream.write(&mut self.output, ..rows * HIDDEN)?, Some(&mut mixed))
    }

    /// The same for prompts, where the kernels may still have to send: then `sent` is None. With a `mix` for all rows,
    /// `share` runs while the numbers are on their way.
    pub fn sum_and_share(&mut self, on: On<'_>, mix: Option<&Mix>, rows: usize, sent: Option<Sent>) -> Result<()> {
        let On { stream, ring, .. } = on;
        let mut output = self.output.take();
        let mut share = |stream: &Stream| mix.map_or(Ok(()), |mix| self.share(On { stream, ..on }, mix, rows, rows));
        let done = stream.write(&mut output, ..rows * HIDDEN).and_then(|mut values| {
            let meanwhile: Meanwhile<'_> = if mix.is_some() { Some(&mut share) } else { None };
            match sent {
                Some(sent) => sent.sum(ring, stream, &mut values, meanwhile),
                None => ring.sum(stream, &mut values, meanwhile),
            }
        });
        self.output = output;
        done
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
        self.update_into(on, 0, first, rows)
    }

    /// Sequence-parallel `update` operating exclusively on `[at..at + rows]` while reading local `output[..rows]`.
    pub fn update_at(&mut self, on: On<'_>, at: usize, rows: usize) -> Result<()> {
        self.update_into(on, at, at, rows)
    }

    fn update_into(&mut self, on: On<'_>, from: usize, to: usize, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.mhc;
        program.update_streams(
            stream,
            &*kernels.two([3, rows], [256, 1], |shape| program.prepare_update_streams(shape))?,
            &*stream.read(&self.streams, from * 4 * HIDDEN..(from + rows) * 4 * HIDDEN)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.output, ..rows * HIDDEN)?.of()?,
            &*stream.read(&self.shares, ..rows * 4)?.of()?,
            &*stream.read(&self.crossed, ..rows * 16)?.of()?,
            &mut *stream.write(&mut self.next, to * 4 * HIDDEN..(to + rows) * 4 * HIDDEN)?.of()?,
            1,
            640,
        )?;
        self.turn();
        Ok(())
    }
}
