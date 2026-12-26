//! Sums, in which all ranks end up with the same, and those that go on with the streams of the model.

use super::ahead::Hints;
use super::launches::{Bytes, LOOKS, LOOKS_FOR_ROOM, Parts, blocks, for_words, launch, parts_of};
use super::slots::{What, Which};
use super::{Cluster, MOST_ROWS, SCATTER_FROM};
use crate::check;
use crate::device::Stream;
use crate::error::Result;
use crate::layers::EPSILON;
use crate::memory::Write;
use crate::model::HIDDEN;
use crate::ring::{DraftMixing, Meanwhile, Mixing, Ring, Sent, Then};
use ds41_common::Quad;
use ds41_draft_body::parts::Word;
use ds41_draft_body::ring::State as DraftState;
use ds41_ring::state::op;
use ds41_ring::wait::Cursor;
use ds41_streams::ends::Meeting;
use mover_ring::rounds::AREA;

/// The most numbers of a sum in one slot: `ring_slot_max_elems_`.
const IN_A_SLOT: usize = AREA as usize / 4;
/// Up to so many rows a kernel starts before the last one has ended: `kPdlMaxM`.
const EARLY: usize = 16;

/// How a kernel that mixes finds what the ranks have sent: its argument `way`.
const PLACED: u32 = 0;
const FOUR_WAVES: u32 = 1;
const TWO_WAVES: u32 = 2;

/// Launches a kernel on a grid with a row of blocks for each wave.
macro_rules! take_waves {
    ($of:expr, $on:expr, [$blocks:expr, $waves:literal], $program:ident, $prepare:ident, $values:expr) => {{
        let Parts { state, slab, .. } = $of.parts()?;
        let (program, mut out) = (&$of.kernels.ring.$program, $values.part::<Quad>(..)?);
        let ready = $of.kernels.two([$blocks, $waves], [256, 1], |shape| program.$prepare(shape))?;
        program.$program($on, &*ready, &state, &slab, &mut out)?;
    }};
}

impl Sent {
    fn op(self) -> u32 {
        match self {
            Self::Placed { halves: true } => op::SCATTER_THEN_GATHER,
            Self::Placed { halves: false } => op::SUM_FLOATS,
            Self::Waves { halves: true } => op::FOUR_WAVES_SCATTER,
            Self::Waves { halves: false } => op::FOUR_WAVES_SUM,
            Self::TwoWaves => op::TWO_WAVES,
        }
    }
}

impl Cluster {
    /// The kernels that have just been launched take so many numbers that kernels of the layers have sent.
    pub(super) fn takes_placed(&self, on: &Stream, sent: Sent, values: usize, more: bool) -> Result<()> {
        self.takes(on, Which::Placed(What::new(sent.op(), values, 4)), more)
    }

    /// `ring_allreduce_f32`: this rank's numbers go out, and the sums take their place.
    pub(super) fn add_up(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        let (all, flags) = (values.len(), self.flags()?);
        check!(all <= MOST_ROWS * HIDDEN, "a sum of {all} numbers");
        let (mut meanwhile, mut hints) = (meanwhile, Some(self.ahead.take()));
        for from in (0..all).step_by(IN_A_SLOT) {
            let count = IN_A_SLOT.min(all - from);
            let halves = all >= SCATTER_FROM && count >= 16;
            let op = if halves { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
            let mut part = values.part::<f32>(from..from + count)?;
            if count <= 15360 {
                self.sends(on, op, count, 4, None)?;
                let (Parts { control, state, slab }, own) = (self.parts()?, part.part::<u32>(..)?);
                if count <= 10240 {
                    launch!(self, on, 1 x 512, send_floats_512.prepare_send_floats_512,
                        send_floats_512(&control, &state, &slab, &own, op, flags));
                } else {
                    launch!(self, on, 1 x 1024, send_floats_1024.prepare_send_floats_1024,
                        send_floats_1024(&control, &state, &slab, &own, op, flags));
                }
            } else {
                self.send(on, Bytes::Floats(&*part.part(..)?), for_words(count, 48), op, flags)?;
            }
            if let Some(run) = meanwhile.take() {
                run(on)?;
            }
            // The kernels after the last wait need what the hints name.
            let hints = if from + count == all { hints.take() } else { None };
            self.take_sum(on, &mut part, halves, hints.unwrap_or_default())?;
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// `ring_direct_mr_finish_allreduce_f32`: takes the sum of what the ranks have placed.
    pub(super) fn take_sum(&self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, hints: Hints) -> Result<()> {
        let (count, Parts { control, state, slab }) = (values.len(), self.parts()?);
        check!(0 < count && count <= IN_A_SLOT, "a sum of {count} numbers in one slot");
        let mut out = values.part::<u32>(..)?;
        if halves {
            self.wait_for_quarters(on, count, &hints)?;
            let blocks = blocks(count.div_ceil(8), 48);
            launch!(self, on, blocks x 256, receive.prepare_widen_quarters, widen_quarters(&state, &slab, &mut out));
        } else if count <= 10240 {
            let nothing = on.nothing::<u8>()?;
            let [first, second, _] =
                if hints.any() { parts_of(&hints, &nothing) } else { [&nothing, &nothing, &nothing] };
            launch!(self, on, 1 x 512, receive.prepare_wait_and_add_floats,
                wait_and_add_floats(&control, &state, &slab, &mut out, first, second, LOOKS));
        } else {
            self.wait_for_bytes(on, 4 * count, 0, &hints)?;
            let blocks = blocks(count.div_ceil(4), 48);
            launch!(self, on, blocks x 256, receive.prepare_add_floats_of_ranks,
                add_floats_of_ranks(&state, &slab, &mut out));
        }
        Ok(())
    }

    /// `ring_wormhole_begin_op`.
    pub(super) fn begin_four_waves(&self, on: &Stream, rows: usize, halves: bool, overlaps: bool) -> Result<()> {
        check!((1..=192).contains(&rows), "{rows} rows in four waves");
        let Parts { control, state, .. } = self.parts()?;
        let sent = Sent::Waves { halves };
        let (op, flags) = (sent.op(), self.flags()?);
        self.sends(on, op, rows * HIDDEN, 4, None)?;
        if overlaps {
            launch!(self, on, 1 x 32, begin_waves_early.prepare_begin_waves_early,
                begin_waves_early(&control, &state, op, rows as u32, flags, LOOKS_FOR_ROOM));
        } else {
            launch!(self, on, 1 x 32, begin_waves.prepare_begin_waves,
                begin_waves(&control, &state, op, rows as u32, flags, LOOKS_FOR_ROOM));
        }
        Ok(())
    }

    /// The first half of `launch_ring_wormhole_wait_and_unpack`.
    fn wait_for_four_waves(&self, on: &Stream, rows: usize, hints: &Hints) -> Result<()> {
        let (Parts { control, state, .. }, nothing) = (self.parts()?, on.nothing()?);
        let ([first, second, _], cursor) = (parts_of(hints, &nothing), on.nothing::<Cursor>()?);
        match (hints.any(), rows <= EARLY && !crate::decode_timing::detailed(on)) {
            (false, false) => launch!(self, on, 1 x 32, wait_for_four_waves.prepare_wait_for_four_waves,
                wait_for_four_waves(&control, &state, 0, LOOKS)),
            (false, true) => launch!(self, on, 1 x 32, wait_for_four_waves_early.prepare_wait_for_four_waves_early,
                wait_for_four_waves_early(&control, &state, 0, LOOKS)),
            (true, false) => {
                launch!(self, on, 1 x 256, wait_for_four_waves_and_fetch.prepare_wait_for_four_waves_and_fetch,
                wait_for_four_waves_and_fetch(&control, &state, first, second, &cursor, 0, LOOKS))
            }
            (true, true) => launch!(self, on, 1 x 256,
                wait_for_four_waves_early_and_fetch.prepare_wait_for_four_waves_early_and_fetch,
                wait_for_four_waves_early_and_fetch(&control, &state, first, second, &cursor, 0, LOOKS)),
        }
        Ok(())
    }

    /// `ring_wormhole_finish_allreduce_f32`.
    pub(super) fn take_four_waves(&self, on: &Stream, values: &mut Write<'_, f32>) -> Result<()> {
        let rows = rows_of(values)?;
        self.wait_for_four_waves(on, rows, &self.ahead.take())?;
        let blocks = match rows {
            ..=2 => 2,
            ..=8 => 4,
            ..=32 => 8,
            _ => 12,
        };
        if rows <= EARLY {
            take_waves!(self, on, [blocks, 4], take_four_waves_early, prepare_take_four_waves_early, values);
        } else {
            take_waves!(self, on, [blocks, 4], take_four_waves, prepare_take_four_waves, values);
        }
        Ok(())
    }

    /// The first half of `launch_ring_wormhole_2wave_wait_and_unpack`, and of
    /// `ring_wormhole_2wave_finish_fused_mhc_epilogue`. Another stream may have worked before it. So this never starts
    /// early, but it lets the next kernel do that if `then_early`.
    fn wait_for_two_waves(&self, on: &Stream, rows: usize, then_early: bool, hints: &Hints) -> Result<()> {
        // With fewer rows the experts place them, and `moe_redasync_on` has no work on another stream then.
        check!((9..=64).contains(&rows), "{rows} rows in two waves");
        let (Parts { control, state, .. }, nothing) = (self.parts()?, on.nothing()?);
        let [first, second, _] = parts_of(hints, &nothing);
        if rows > EARLY && hints.go_on() && self.ahead.has_place() {
            let noted = self.ahead.noting(on, hints, |first, second, cursor| {
                launch!(self, on, 1 x 256, wait_for_two_waves_and_fetch.prepare_wait_for_two_waves_and_fetch,
                    wait_for_two_waves_and_fetch(&control, &state, first, second, cursor, 0, LOOKS));
                Ok(())
            })?;
            return self.ahead.go_on(&self.kernels, on, noted, hints);
        }
        let cursor = on.nothing::<Cursor>()?;
        match (hints.any(), then_early) {
            (false, false) => launch!(self, on, 1 x 32, wait_for_two_waves.prepare_wait_for_two_waves,
                wait_for_two_waves(&control, &state, 0, LOOKS)),
            (false, true) => launch!(self, on, 1 x 32,
                wait_for_two_waves_then_early.prepare_wait_for_two_waves_then_early,
                wait_for_two_waves_then_early(&control, &state, 0, LOOKS)),
            (true, false) => {
                launch!(self, on, 1 x 256, wait_for_two_waves_and_fetch.prepare_wait_for_two_waves_and_fetch,
                wait_for_two_waves_and_fetch(&control, &state, first, second, &cursor, 0, LOOKS))
            }
            (true, true) => launch!(self, on, 1 x 256,
                wait_for_two_waves_then_early_and_fetch.prepare_wait_for_two_waves_then_early_and_fetch,
                wait_for_two_waves_then_early_and_fetch(&control, &state, first, second, &cursor, 0, LOOKS)),
        }
        Ok(())
    }

    /// `ring_wormhole_2wave_finish_allreduce_f32`.
    pub(super) fn take_two_waves(&self, on: &Stream, values: &mut Write<'_, f32>) -> Result<()> {
        let rows = rows_of(values)?;
        self.wait_for_two_waves(on, rows, false, &self.ahead.take())?;
        let blocks = match rows {
            ..=4 => 4,
            ..=12 => 8,
            ..=32 => 16,
            _ => 24,
        };
        take_waves!(self, on, [blocks, 2], take_two_waves, prepare_take_two_waves, values);
        Ok(())
    }

    /// Waits for rows that kernels have placed. `rows` says how they come.
    pub(super) fn wait_for_placed(&self, on: &Stream, values: usize, sent: Sent) -> Result<()> {
        let hints = self.ahead.take();
        check!(0 < values && values <= IN_A_SLOT, "a sum of {values} numbers in one slot");
        match sent {
            Sent::Placed { halves: true } => self.wait_for_quarters(on, values, &hints),
            _ => self.wait_for_bytes(on, 4 * values, 0, &hints),
        }
    }

    /// PDL-overlapping variant of `wait_for_placed` used strictly inside `wait_for_rows` when `rows <= EARLY`
    /// and the very next kernel in `mix` is an audited PDL consumer (`end_{floats,quarters}_in_{10,5}_early`).
    fn wait_for_placed_early(&self, on: &Stream, values: usize, sent: Sent) -> Result<()> {
        if !wait_pdl_enabled() || crate::decode_timing::detailed(on) {
            return self.wait_for_placed(on, values, sent);
        }
        let hints = self.ahead.take();
        check!(0 < values && values <= IN_A_SLOT, "a sum of {values} numbers in one slot");
        match sent {
            Sent::Placed { halves: true } => self.wait_for_quarters_early(on, values, &hints),
            _ => self.wait_for_bytes_early(on, 4 * values, &hints),
        }
    }

    /// Waits until `mix` can add up what the ranks have sent of so many rows.
    pub(super) fn wait_for_rows(&self, on: &Stream, rows: usize, sent: Sent) -> Result<()> {
        // A kernel for a single row waits by itself, if it has nothing to read ahead.
        let floats = matches!(sent, Sent::Placed { halves: false } | Sent::Waves { halves: false });
        self.waits.set(rows == 1 && floats && !self.ahead.has_any());
        if self.waits.get() {
            self.ahead.take();
            return Ok(());
        }
        match sent {
            Sent::Placed { .. } if rows <= EARLY => self.wait_for_placed_early(on, rows * HIDDEN, sent),
            Sent::Placed { .. } => self.wait_for_placed(on, rows * HIDDEN, sent),
            Sent::Waves { .. } => self.wait_for_four_waves(on, rows, &self.ahead.take()),
            Sent::TwoWaves => self.wait_for_two_waves(
                on, rows, rows <= EARLY && !crate::decode_timing::detailed(on), &self.ahead.take(),
            ),
        }
    }

    /// Adds up what the ranks have sent, and goes on with the streams. `launch_ring_reduce4_f32_fused_mhc_epilogue` and
    /// `launch_ring_unpack_bf16ag_fused_mhc_epilogue`.
    pub(super) fn mix(&self, on: &Stream, sent: Sent, it: Mixing<'_>) -> Result<()> {
        let (rows, Parts { control, state, slab }) = (it.scale.len(), self.parts()?);
        let (way, halves) = match sent {
            Sent::Placed { halves } => (PLACED, halves),
            Sent::Waves { halves } => (FOUR_WAVES, halves),
            Sent::TwoWaves => (TWO_WAVES, true),
        };
        let way_world = way | (self.topology.world.as_u32() << 8);
        let (streams, norm, codes) = (it.streams.of::<u128>()?, it.norm.of::<u128>()?, it.codes.of::<u64>()?);
        let (mut next, mut input, mut codes) = (it.next.of::<u128>()?, it.input.of::<u128>()?, codes);
        let (mut scale, mut scales) = (it.scale, it.scales);
        let (shares, crossed, weighed) = (&it.shares, &it.crossed, &it.weighed);
        let kernels = &self.kernels.streams;
        if self.waits.take() {
            let program = &kernels.end_after_wait;
            let ready = self.kernels.one(1, 256, |shape| program.prepare_end_after_wait(shape))?;
            program.end_after_wait(
                on,
                &*ready,
                &control,
                &state,
                &slab,
                &streams,
                shares,
                crossed,
                weighed,
                &norm,
                &mut next,
                &mut scale,
                &mut input,
                &mut codes,
                &mut scales,
                EPSILON,
                u32::from(way == FOUR_WAVES),
                LOOKS,
            )?;
            return Ok(());
        }
        let meeting = it.scratch.shared::<Meeting>()?;
        // A block for each row.
        macro_rules! one {
            ($program:ident, $prepare:ident) => {{
                let program = &kernels.$program;
                let ready = self.kernels.one(rows, 256, |shape| program.$prepare(shape))?;
                program.$program(
                    on,
                    &*ready,
                    &state,
                    &slab,
                    &streams,
                    shares,
                    crossed,
                    weighed,
                    &norm,
                    &mut next,
                    &mut scale,
                    &mut input,
                    &mut codes,
                    &mut scales,
                    way_world,
                    EPSILON,
                )?;
            }};
        }
        // Several blocks for each row, which meet in the scratch memory.
        macro_rules! several {
            ($blocks:literal x $threads:literal, $program:ident, $prepare:ident) => {{
                let program = &kernels.$program;
                let ready = self.kernels.two([$blocks, rows], [$threads, 1], |shape| program.$prepare(shape))?;
                program.$program(
                    on,
                    &*ready,
                    &state,
                    &slab,
                    &streams,
                    shares,
                    crossed,
                    weighed,
                    &norm,
                    &mut next,
                    &mut scale,
                    &mut input,
                    &mut codes,
                    &mut scales,
                    &meeting,
                    way_world,
                    EPSILON,
                )?;
            }};
        }
        match (halves, rows) {
            (true, ..=12) => several!(10 x 64, end_quarters_in_10_early, prepare_end_quarters_in_10_early),
            (true, ..=EARLY) => several!(5 x 128, end_quarters_in_5_early, prepare_end_quarters_in_5_early),
            (true, ..=28) => several!(5 x 128, end_quarters_in_5, prepare_end_quarters_in_5),
            (true, _) => one!(end_quarters, prepare_end_quarters),
            (false, ..=12) => several!(10 x 64, end_floats_in_10_early, prepare_end_floats_in_10_early),
            (false, ..=EARLY) => several!(5 x 128, end_floats_in_5_early, prepare_end_floats_in_5_early),
            (false, ..=28) => several!(5 x 128, end_floats_in_5, prepare_end_floats_in_5),
            (false, _) => one!(end_floats, prepare_end_floats),
        }
        Ok(())
    }

    /// `launch_dspark_ring_fused_mhc_epilogue`.
    pub(super) fn mix_draft(&self, on: &Stream, sent: Sent, it: DraftMixing<'_>) -> Result<()> {
        let (rows, kernels) = (it.drafts * it.length, &self.kernels.draft_body);
        let (state, slab) = (self.memory.state::<DraftState>()?, self.memory.slab::<Word<Quad>>()?);
        let (mut input, streams, wide) = (it.input.of::<u64>()?, it.streams.of::<u128>()?, on.nothing::<f32>()?);
        let narrow = it.norm.of::<u64>()?;
        let (once, mut next, mut scale, mut codes, mut scales, mut before) = match it.then {
            Then::Half { once, next, scale, codes, scales } => {
                (once, next.of::<u128>()?, scale, codes.of::<u32>()?, scales, on.nothing_mut::<u128>()?)
            }
            Then::Heads { before } => {
                let (next, scale, codes) = (on.nothing_mut()?, on.nothing_mut()?, on.nothing_mut()?);
                (false, next, scale, codes, on.nothing_mut()?, before.of::<u128>()?)
            }
        };
        // Without the length of a draft, each row has a source of its own.
        let length = if once { it.length as u32 } else { 0 };
        macro_rules! update {
            ($program:ident, $prepare:ident) => {{
                let program = &kernels.$program;
                let ready = self.kernels.one(rows, 256, |shape| program.$prepare(shape))?;
                program.$program(
                    on,
                    &*ready,
                    &state,
                    &slab,
                    &streams,
                    &it.shares,
                    &it.crossed,
                    &it.weighed,
                    &wide,
                    &narrow,
                    &mut next,
                    &mut scale,
                    &mut input,
                    &mut codes,
                    &mut scales,
                    &mut before,
                    it.drafts as u32,
                    length,
                    EPSILON,
                )?;
            }};
        }
        match sent {
            Sent::Placed { halves: true } => {
                update!(update_streams_from_quarters, prepare_update_streams_from_quarters)
            }
            _ => update!(update_streams_from_sums, prepare_update_streams_from_sums),
        }
        Ok(())
    }
}

fn rows_of(values: &Write<'_, f32>) -> Result<usize> {
    let count = values.len();
    check!(count > 0 && count.is_multiple_of(HIDDEN), "{count} numbers aren't rows");
    Ok(count / HIDDEN)
}

/// Enable PDL wait->mHC overlap (`wait_for_{peers,quarters}_early[_and_fetch]`), default ON (`DS41_RING_WAIT_PDL=0` opts out).
fn wait_pdl_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_RING_WAIT_PDL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}
