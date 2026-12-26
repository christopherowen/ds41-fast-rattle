//! Attention for a batch: each rank does all heads of its own rows. So it needs nothing of the others but the keys of
//! the 128 rows before its own, and later the rows go to the experts from where they are.

use super::mixes::of;
use super::{Batch, Long, ROW};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::attention::Attention;
use crate::layers::{EPSILON, Rows, SHARED_JOINED, SHARED_KEYS, SHARED_QUERIES};
use crate::model::{HEAD_WIDTH, HEADS, HIDDEN, LAYERS, SCALED, SOURCES, WINDOW};
use crate::pass::{Part, Pass};
use crate::slots::Slots;
use crate::tiles::{self, Matrix};
use crate::weights::Layer;

/// What a row's queries are made of, all of them, and what is halfway back to the row.
const QUERY: usize = 1280;
const HEADS_ROW: usize = HEADS * HEAD_WIDTH;
const JOINED: usize = 8192;
/// The keys of a window, in bytes, and in the 16 bytes that a thread copies.
const EDGE: usize = WINDOW * ROW;
/// What the scores are scaled by: one over the root of 512.
const SCORE: f32 = f32::from_bits(0x3d3504f3);

impl Long {
    /// The first half, from the rows in fp8: the numbers that the queries come from, in fp8 again, and the rows' own
    /// keys. The last of each rank's are on their way to the others when this returns.
    #[allow(clippy::too_many_arguments)]
    pub fn keys(
        &mut self, on: On<'_>, rows: &mut Rows, attention: &Attention, layer: &Layer, number: usize, batch: &Batch,
        pass: &Pass,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, m) = (&batch.own, batch.own.len());
        let most = rows.scale.len();
        let queries = most * SHARED_QUERIES + own.start * 2 * QUERY..most * SHARED_QUERIES + own.end * 2 * QUERY;
        let new = most * SHARED_KEYS + own.start * 2 * HEAD_WIDTH..most * SHARED_KEYS + own.end * 2 * HEAD_WIDTH;
        {
            let codes = stream.read(&rows.codes, batch.codes(HIDDEN))?;
            let x = Matrix::rows(codes, stream.read(&rows.scales, batch.scales(HIDDEN))?, HIDDEN)?;
            let ([], [to, to_keys]) = stream.parts(&mut rows.shared, [], [queries.clone(), new.clone()])?;
            tiles::two(on, &x, &layer.attention.down, &layer.attention.keys, to, to_keys)?;
        }
        let program = &kernels.attention.norm_to_fp8;
        program.norm_to_fp8(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_norm_to_fp8(shape))?,
            &*stream.read(&rows.shared, queries)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&layer.attention.query_norm, ..)?,
            &mut *stream.write(&mut rows.codes, batch.codes(QUERY))?.of()?,
            &mut *stream.write(&mut rows.scales, batch.scales(QUERY))?,
            m as u32,
            EPSILON,
        )?;
        let at = batch.at() * ROW;
        let keys = &mut self.keys[batch.which];
        let program = &kernels.prefill.encode;
        program.norm_and_pack(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_norm_and_pack(shape))?,
            &*stream.read(&rows.shared, new)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&layer.attention.key_norm, ..)?,
            &*pass.read_rows(stream, Part::Positions, own.clone())?.of()?,
            &*attention.speeds_of(stream, number)?,
            &mut *stream.write(keys, at..at + m * ROW)?.of()?,
            m as u32,
            EPSILON,
        )?;
        self.send_edges(on, batch)
    }

    /// Gathers the last 128 keys of each rank, and puts those of the rank before in front of the own ones. Those of the
    /// last rank go to their place too, since they are the ones that the slot keeps.
    fn send_edges(&mut self, on: On<'_>, batch: &Batch) -> Result<()> {
        let On { kernels, stream, side, ring } = on;
        let (stream_beside, which) = (&side.comm, batch.which);
        let (own, rows) = (batch.at() + batch.own.len(), batch.rows.len());
        check!(batch.own.len() >= WINDOW, "a block of {} rows has no whole window", batch.own.len());
        let keys = &mut self.keys[which];
        let edges = batch.stride * 4 * ROW..batch.stride * 4 * ROW + 4 * EDGE;
        stream.record(&self.ready[which])?;
        stream_beside.wait_for(&self.ready[which])?;
        let (last, mut all) = stream_beside.read_and_write(keys, own * ROW - EDGE..own * ROW, edges.clone())?;
        ring.gather_last_rows(stream_beside, &last, &mut all)?;
        drop((last, all));
        let before = if batch.rank > 0 { batch.at() * ROW - EDGE..batch.at() * ROW } else { 0..0 };
        let end = if batch.rank < 3 { rows * ROW - EDGE..rows * ROW } else { 0..0 };
        let blocks = ((before.len() + end.len()) / 16).div_ceil(256);
        let ([edges], [before, end]) = stream_beside.parts(keys, [edges], [before, end])?;
        let program = &kernels.prefill.encode_rows;
        program.place_edges(
            stream_beside,
            &*kernels.one(blocks, 256, |shape| program.prepare_place_edges(shape))?,
            &*edges.of()?,
            &mut *before.of()?,
            &mut *end.of()?,
            batch.rank as u32,
        )?;
        stream_beside.record(&self.arrived[which])
    }

    /// The second half: the queries, all heads, and the way back to a row, which ends in `rows.attended`. The slot gets
    /// the last 128 keys of the batch.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self, on: On<'_>, rows: &mut Rows, attention: &mut Attention, layer: &Layer, number: usize, batch: &Batch,
        slots: &mut Slots, pass: &mut Pass,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, m) = (batch.own.clone(), batch.own.len());
        stream.wait_for(&self.arrived[batch.which])?;
        {
            let codes = stream.read(&rows.codes, batch.codes(QUERY))?;
            let x = Matrix::rows(codes, stream.read(&rows.scales, batch.scales(QUERY))?, QUERY)?;
            let positions = pass.read_rows(stream, Part::Positions, own.clone())?.of()?;
            let to = stream.write(&mut rows.shared, ..m * 2 * HEADS_ROW)?;
            tiles::queries(on, &x, &layer.attention.up, to, &positions, &attention.speeds_of(stream, number)?)?;
        }
        if layer.compressor.is_some() {
            attention.compress_batch(on, layer, number, batch, slots, pass, rows)?;
        }
        if let Some(chooser) = &layer.chooser {
            attention.choose_batch(on, chooser, number, batch, slots, pass, rows)?;
        }
        let (codes, scales) = (batch.heads(), batch.heads().start / SCALED..batch.heads().end / SCALED);
        let program = &kernels.prefill.encode;
        program.turns(
            stream,
            &*kernels.one(m.div_ceil(8), 256, |shape| program.prepare_turns(shape))?,
            &*pass.read_rows(stream, Part::Positions, own.clone())?.of()?,
            &*attention.speeds_of(stream, number)?,
            &mut *stream.write(&mut rows.codes, codes.clone())?.of()?,
            4,
        )?;
        // The first layers have no compressed entries yet.
        let source = SOURCES.iter().rposition(|&source| source <= number);
        let entries = || match source {
            Some(_) => stream.read(&slots.entries, ..)?.of(),
            None => stream.nothing(),
        };
        let found = || match source {
            Some(_) => stream.read(&attention.found, of(&batch.packed, super::TOP))?.of(),
            None => stream.nothing(),
        };
        let first = pass.inline.ok_or_else(|| Error::new("a long prompt is all of its pass"))?;
        let first = first as usize + batch.rows.start;
        macro_rules! attend {
            ($launch:ident, $prepare:ident, $blocks:expr) => {{
                let program = &kernels.prefill.$launch;
                program.$launch(
                    stream,
                    &*kernels.one_sharing($blocks, 256, 100928, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.shared, ..m * 2 * HEADS_ROW)?.of()?,
                    &*stream.read(&self.keys[batch.which], ..batch.rows.len() * ROW)?.of()?,
                    &*stream.nothing()?,
                    &*stream.read(&slots.ring, ..)?.of()?,
                    &*entries()?,
                    &*found()?,
                    &*stream.read(&attention.chosen, own.clone())?.of()?,
                    &*pass.read_rows(stream, Part::Slots, own.clone())?.of()?,
                    &*pass.read_rows(stream, Part::Positions, own.clone())?.of()?,
                    &*stream.read(&layer.attention.sink, ..)?,
                    &*stream.nothing()?,
                    true,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.write(&mut rows.codes, codes)?.of()?,
                    &mut *stream.write(&mut rows.scales, scales)?.of()?,
                    SCORE,
                    number as u32,
                    LAYERS as u32,
                    first as i32,
                )?
            }};
        }
        match source {
            Some(_) => attend!(attend_rows_early, prepare_attend_rows_early, m),
            None => attend!(attend_window, prepare_attend_window, m.min(48)),
        };
        program.commit_window(
            stream,
            &*kernels.one(WINDOW, 32, |shape| program.prepare_commit_window(shape))?,
            &*stream.read(&self.keys[batch.which], ..batch.rows.len() * ROW)?.of()?,
            &*pass.read_rows(stream, Part::Slots, batch.rows.clone())?.of()?,
            &*pass.read_rows(stream, Part::Positions, batch.rows.clone())?.of()?,
            &mut *stream.write(&mut slots.ring, ..)?.of()?,
            batch.rows.len() as u32,
            number as u32,
            LAYERS as u32,
        )?;
        self.back(on, rows, layer, batch)
    }

    /// From the outputs of the heads to the row.
    fn back(&self, on: On<'_>, rows: &mut Rows, layer: &Layer, batch: &Batch) -> Result<()> {
        let (stream, m) = (on.stream, batch.own.len());
        let start = rows.scale.len() * SHARED_JOINED;
        let (codes, scales) = (start..start + m * JOINED, start + m * JOINED..start + m * (JOINED + JOINED / SCALED));
        {
            let heads = batch.heads();
            let x_scales = heads.start / SCALED..heads.end / SCALED;
            let x = Matrix::rows(stream.read(&rows.codes, heads)?, stream.read(&rows.scales, x_scales)?, HEADS_ROW)?;
            let ([], [to, to_scales]) = stream.parts(&mut rows.shared, [], [codes.clone(), scales.clone()])?;
            tiles::join(on, &x, &layer.attention.join, to, to_scales)?;
        }
        let x = Matrix::rows(stream.read(&rows.shared, codes)?, stream.read(&rows.shared, scales)?, JOINED)?;
        tiles::sum(on, &x, &layer.attention.out, stream.write(&mut rows.attended, of(&batch.packed, HIDDEN))?)
    }
}
