//! What is kept of a pass's rows: the state after the last layer, from which a token is chosen, and the means of the
//! streams before the last three layers, which the drafter reads. `rt_capture_last_hidden_kernel`,
//! `rt_capture_mhc_mean_tap_kernel` and what `29_decode_forward.cuh` does around them.
//!
//! The last row of each slot is kept with the slot. The rows of a pass are kept too, since some of them may be taken
//! back, and then an earlier one is the slot's last.

use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{EPSILON, Form, Halves, Rows, SHARED_OUTPUTS};
use crate::memory::Fixed;
use crate::model::{HIDDEN, LAYERS, RANKS, TAPS};
use crate::pass::{Part, Pass};
use crate::slots::{Slots, TAPPED};
use std::ops::Range;

/// Keeps the means of the rows that go into one of the last three layers. The last `tail` rows of a prompt's pass are
/// also kept by themselves: those of them that are among the prompt's last 128, for the drafter's windows. They are the
/// same ones in all three layers, though the earlier ones have more rows. `dspark_tail_target`.
pub fn keep_means(
    on: On<'_>, half: Halves, tail: usize, rank: usize, rows: &mut Rows, pass: &Pass, slots: &mut Slots,
) -> Result<()> {
    let Some(tap) = (half.layer + TAPS).checked_sub(LAYERS) else { return Ok(()) };
    let On { kernels, stream, ring, .. } = on;
    let (count, program) = (half.rows(), &kernels.draft_body.taps);
    let last = pass.read_rows(stream, Part::Last, half.from..half.end)?.of()?;
    let mut all = if half.from == 0 { stream.write(&mut slots.pass_taps, ..)? } else { stream.nothing_mut()? };
    let decodes = half.form == Form::Few;
    let mut end = if decodes { stream.nothing_mut()? } else { stream.write(&mut slots.tail_taps, ..)? };
    let end_from = if decodes { 0 } else { count.saturating_sub(tail) };
    let mut kept = stream.write(&mut slots.taps, ..)?;
    let blocks = [HIDDEN / 256, count];
    if half.form != Form::Blocks {
        check!(matches!(half.form, Form::Few | Form::Many), "the drafter's rows in {:?}", half.form);
        program.mean_tap(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.prepare_mean_tap(shape))?,
            &*stream.read(&rows.streams, half.from * 4 * HIDDEN..half.end * 4 * HIDDEN)?,
            &last,
            &mut all,
            &mut end,
            &mut kept,
            count as u32,
            TAPPED as u32,
            TAPS as u32,
            tap as u32,
            end_from as i32,
        )?;
        return Ok(());
    }
    // Each rank finds the means of its own block, and gets the others. They stand where attention had its outputs.
    let start = rows.scale.len() * SHARED_OUTPUTS;
    let own = half.own(rank, half.from);
    let each = count.div_ceil(RANKS);
    let place = |row: usize| start + (row - half.from) * HIDDEN * size_of::<u16>();
    if !own.is_empty() {
        program.mean_tap(
            stream,
            &*kernels.two([HIDDEN / 256, own.len()], [256, 1], |shape| program.prepare_mean_tap(shape))?,
            &*stream.read(&rows.streams, own.start * 4 * HIDDEN..own.end * 4 * HIDDEN)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut rows.shared, place(own.start)..place(own.end))?.of()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            own.len() as u32,
            own.len() as u32,
            1,
            0,
            0,
        )?;
    }
    let made = RANKS * each * HIDDEN * size_of::<u16>();
    ring.gather(stream, &mut stream.write(&mut rows.shared, start..start + made)?)?;
    program.place_taps(
        stream,
        &*kernels.two(blocks, [256, 1], |shape| program.prepare_place_taps(shape))?,
        &*stream.read(&rows.shared, start..start + count * HIDDEN * size_of::<u16>())?.of()?,
        &last,
        &mut all,
        &mut end,
        &mut kept,
        count as u32,
        TAPPED as u32,
        TAPS as u32,
        tap as u32,
        end_from as i32,
    )?;
    Ok(())
}

/// Joins the streams of rows as they are weighed, and norms them. They go to the places in `rows.input` from `to` on.
/// `rt_mhc_pre_mix_rmsnorm_kernel`.
pub fn norm(
    on: On<'_>, norm: &Fixed<u16>, rows: &mut Rows, from: Range<usize>, to: usize, early: bool,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let count = from.len();
    macro_rules! norm {
        ($kernel:ident $prepare:ident) => {
            kernels.core.$kernel.$kernel(
                stream,
                &*kernels.one(count, 256, |shape| kernels.core.$kernel.$prepare(shape))?,
                &*stream.read(&rows.streams, from.start * 4 * HIDDEN..from.end * 4 * HIDDEN)?.of()?,
                &*stream.read(&rows.weighed, from.start * 4..from.end * 4)?.of()?,
                &*stream.read(norm, ..)?.of()?,
                &mut *stream.write(&mut rows.input, to * HIDDEN..(to + count) * HIDDEN)?.of()?,
                &mut *stream.nothing_mut()?,
                EPSILON,
            )?
        };
    }
    if early {
        norm!(mix_and_norm_early prepare_mix_and_norm_early);
    } else {
        norm!(mix_and_norm prepare_mix_and_norm);
    }
    Ok(())
}

/// Keeps the state of rows after the last layer.
pub fn keep_last(
    on: On<'_>, which: Range<usize>, rows: &Rows, pass: &Pass, slots: &mut Slots, early: bool,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (count, room) = (which.len(), TAPPED.saturating_sub(which.start));
    let last = pass.read_rows(stream, Part::Last, which.clone())?.of()?;
    let mut all = match room {
        0 => stream.nothing_mut()?,
        _ => stream.write(&mut slots.pass_last, which.start * HIDDEN..)?,
    };
    let mut kept = stream.write(&mut slots.last, ..)?;
    macro_rules! keep {
        ($kernel:ident $prepare:ident) => {
            kernels.draft_body.$kernel.$kernel(
                stream,
                &*kernels.two([HIDDEN / 256, count], [256, 1], |shape| kernels.draft_body.$kernel.$prepare(shape))?,
                &*stream.read(&rows.streams, which.start * 4 * HIDDEN..which.end * 4 * HIDDEN)?,
                &*stream.read(&rows.weighed, which.start * 4..which.end * 4)?,
                &last,
                &mut all,
                &mut kept,
                count as u32,
                room as u32,
            )?
        };
    }
    if early {
        keep!(last_hidden_early prepare_last_hidden_early);
    } else {
        keep!(last_hidden prepare_last_hidden);
    }
    Ok(())
}
