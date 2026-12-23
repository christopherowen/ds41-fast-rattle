//! The experts' last matrix, and what all rows go through, for some columns at a time. A kernel adds up what a row gets
//! of this rank's quarter of the inner numbers, right where the ring sends it from. The sums of the four ranks then go
//! to the one that has the row. Meanwhile the next columns are on their way. `launch_unified_w2_direct_mr` and
//! `launch_batch_w2_direct_mr`.

use super::experts::{PICKED, PROCESSORS, Pairs, TILES};
use super::mixes::of;
use super::plan::{Bands, Batch, TILE};
use super::{BANDS, Long};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Rows;
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS, SCALED};
use crate::ring::{Band, Columns};
use crate::weights::Layer;
use ds41_ring::state::SLOTS;
use std::ops::Range;

/// So many processors are left for the kernels of the ring, which add up one band while the next one is made.
/// `dmr_sm_res`.
const FOR_THE_RING: usize = 2;

/// One launch of the last matrix.
struct Down<'a> {
    bands: &'a Bands,
    band: usize,
    /// The rows of the pass that it is for.
    rows: Range<usize>,
    /// `None` for the pairs of both batches, or those of one of them.
    of: Option<usize>,
    /// How many pairs the pass has.
    pairs: usize,
    blocks: usize,
}

impl Bands {
    /// What `Ring::reserve_band` is told. Behind the rows of the last rank there may be some that nobody has.
    fn band(&self, at: usize) -> Band {
        let empties = self.missing * self.columns;
        let ranks = if empties > 0 { 1 << (RANKS - 1) } else { 0 };
        Band { at: at as u32, values: self.values(), empty: self.values() - empties, empties, ranks, ahead: 1 }
    }

    /// Where a band's own part is among the outputs of a pass, whose rows start at `first`.
    fn own(&self, first: usize, band: usize) -> Range<usize> {
        let start = first * HIDDEN + band * self.values();
        start..start + self.values()
    }

    fn columns(&self, band: usize, lag: u64) -> Columns {
        let split = self.split.map_or(0, |[_, first, _]| first);
        Columns { row: HIDDEN, count: self.columns, from: band * self.columns, split, lag }
    }
}

impl Long {
    /// Leaves the sums over all ranks in `rows.made`, for this rank's own rows. `added` says when.
    pub fn down(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, batches: &[Batch; 2],
    ) -> Result<()> {
        match Bands::of_both(batches) {
            Some(bands) => self.down_together(on, pairs, rows, layer, batches, &bands),
            None => self.down_apart(on, pairs, rows, layer, batches),
        }
    }

    /// Both batches in the same bands. The ring gets each as soon as there is room for it, and adds up the one before.
    fn down_together(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, batches: &[Batch; 2],
        bands: &Bands,
    ) -> Result<()> {
        let (stream, comm, ring) = (on.stream, &on.side.comm, on.ring);
        check!(bands.count <= BANDS, "{} bands", bands.count);
        let (to, end) = (..bands.rows * HIDDEN, batches[1].rows.end);
        let reserve = |rows: &mut Rows, band: usize| {
            ring.reserve_band(comm, bands.band(band), &mut comm.write(&mut rows.output, bands.own(0, band))?)?;
            comm.record(&self.free[band])
        };
        let add = |rows: &mut Rows, band: usize, lag: u64| {
            let own = comm.read(&rows.output, bands.own(0, band))?;
            let mut to = comm.write(&mut rows.made, to)?;
            ring.sum_band(comm, &own, bands.values(), &mut to, bands.columns(band, lag))
        };
        reserve(rows, 0)?;
        for band in 0..bands.count {
            stream.wait_for(&self.free[band])?;
            let blocks = if band == 0 { PROCESSORS } else { PROCESSORS - FOR_THE_RING };
            down(on, pairs, rows, layer, Down { bands, band, rows: 0..end, of: None, pairs: end * PICKED, blocks })?;
            stream.record(&self.made[band])?;
            comm.wait_for(&self.made[band])?;
            ring.send_band(comm, bands.values(), band as u32)?;
            if band + 1 < bands.count {
                reserve(rows, band + 1)?;
            }
            if band > 0 {
                add(rows, band - 1, 1)?;
            }
        }
        add(rows, bands.count - 1, 0)?;
        self.added.iter().try_for_each(|added| comm.record(added))
    }

    /// Each batch in bands of its own, so that the first one can go on with the next layer before the second is done.
    fn down_apart(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, batches: &[Batch; 2],
    ) -> Result<()> {
        let (stream, comm, ring) = (on.stream, &on.side.comm, on.ring);
        let all = batches.each_ref().map(Bands::of);
        let (last, count) = (all[0].count + all[1].count - 1, batches[1].rows.end * PICKED);
        let mut number = 0;
        for (batch, bands) in batches.iter().zip(&all) {
            list_tiles(on, pairs, batch.which)?;
            let to = batch.packed.start * HIDDEN..(batch.packed.start + bands.rows) * HIDDEN;
            for band in 0..bands.count {
                let (own, slot) = (bands.own(batch.rows.start, band), number % SLOTS);
                ring.reserve_band(stream, bands.band(0), &mut stream.write(&mut rows.output, own.clone())?)?;
                let blocks = if number == 0 { PROCESSORS } else { PROCESSORS - FOR_THE_RING };
                let one = Down { bands, band, rows: batch.rows.clone(), of: Some(batch.which), pairs: count, blocks };
                down(on, pairs, rows, layer, one)?;
                if number >= SLOTS {
                    stream.wait_for(&self.free[slot])?;
                }
                if number == last {
                    // The next layer's gathers need a slot too.
                    stream.wait_for(&self.free[(slot + 1) % SLOTS])?;
                }
                ring.send_band_in(stream, bands.values(), 0, slot)?;
                stream.record(&self.made[slot])?;
                comm.wait_for(&self.made[slot])?;
                let own = comm.read(&rows.output, own)?;
                let mut to = comm.write(&mut rows.made, to.clone())?;
                ring.sum_band_in(comm, &own, &mut to, bands.columns(band, 0), slot)?;
                comm.record(&self.free[slot])?;
                number += 1;
            }
            comm.record(&self.added[batch.which])?;
        }
        Ok(())
    }
}

/// Lists the tiles of the pairs of one batch. In the order of `Pairs::rows`, an expert's pairs of the first batch come
/// before those of the second. `rt_moe_build_tiles_seq_kernel`.
fn list_tiles(on: On<'_>, pairs: &mut Pairs, which: usize) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let program = &kernels.prefill.lists;
    let (starts, ends) = if which == 0 {
        (stream.read(&pairs.starts, ..EXPERTS)?, stream.read(&pairs.middles, ..EXPERTS)?)
    } else {
        (stream.read(&pairs.middles, ..EXPERTS)?, stream.read(&pairs.starts, 1..)?)
    };
    program.list_tiles_in_order(
        stream,
        &*kernels.one(1, 384, |shape| program.prepare_list_tiles_in_order(shape))?,
        &*starts,
        &*ends,
        &*stream.read(&pairs.actives, ..)?,
        &mut *stream.write(&mut pairs.tile_expert, ..)?,
        &mut *stream.write(&mut pairs.tile_first, ..)?,
        &mut *stream.write(&mut pairs.tiles, ..)?,
        &mut *stream.write(&mut pairs.next, ..32)?,
        128,
    )?;
    Ok(())
}

/// `rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, ONE_FENCE, false>`, whose outputs go into
/// what `Ring::reserve_band` has reserved, and those of the own rows into `rows.output`.
fn down(on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, one: Down<'_>) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let Down { bands, band, rows: which, of: batch, pairs: all, blocks } = one;
    let program = &kernels.prefill.down;
    let (forward, m) = (&layer.forward, which.len());
    let (starts, ends) = match batch {
        None => (stream.read(&pairs.starts, ..EXPERTS)?, stream.nothing()?),
        Some(0) => (stream.read(&pairs.starts, ..EXPERTS)?, stream.read(&pairs.middles, ..EXPERTS)?),
        Some(_) => (stream.read(&pairs.middles, ..EXPERTS)?, stream.read(&pairs.starts, 1..)?),
    };
    let split = bands.split.unwrap_or([0; 3]).map(|rows| rows as u32);
    // SAFETY: the kernel reads one of these, and writes to the slab only where that says. The caller has reserved it on a
    // stream that this one has waited for, and lets the ring send it after the kernel.
    let (reserved, mut slab) = unsafe { ring.memory()?.for_a_band() }?;
    program.down(
        stream,
        &*kernels.one_sharing(blocks, 512, 65536, |shape| program.prepare_down(shape))?,
        &*stream.read(&pairs.codes, ..all * INNER)?.of()?,
        &*stream.read(&pairs.scales, ..all * INNER / SCALED)?.of()?,
        &*stream.read(&pairs.rows, ..all)?,
        &*stream.read(&pairs.slots, ..all)?,
        &*starts,
        &*ends,
        &*stream.read(&pairs.active, ..)?,
        &*stream.read(&pairs.tile_expert, ..TILES)?,
        &*stream.read(&pairs.tile_first, ..TILES)?,
        &*stream.read(&pairs.tiles, ..)?,
        &*stream.places(&forward.experts.w2.weights)?,
        &*stream.places(&forward.experts.w2.scales)?,
        &*stream.places(&forward.experts.w2.rows)?,
        &*stream.nothing()?,
        0,
        false,
        // The sums of a row while they aren't complete, and how many of its experts are in them.
        &mut *stream.write(&mut rows.shared, ..m * bands.columns * size_of::<f32>())?.of()?,
        &*stream.write(&mut pairs.turns, ..m * bands.tiles)?.shared()?,
        &mut *stream.write(&mut rows.output, bands.own(which.start, band))?.of()?,
        false,
        &*stream.write(&mut pairs.next, band..band + 1)?.shared()?,
        (band * bands.tiles) as u32,
        bands.tiles as u32,
        bands.tiles as u32,
        HIDDEN as u32,
        bands.columns as u32,
        (band * bands.columns) as u32,
        which.start as u32,
        [bands.rows as u32, split[0], split[1], split[2], u32::MAX],
        &*reserved,
        if batch.is_some() { 0 } else { band as u32 },
        &mut *slab,
        0,
        0,
        0,
        false,
        false,
        false,
        batch.is_some(),
        false,
        false,
        true,
        &*stream.read(&pairs.shared_codes, of(&which, INNER))?.of()?,
        &*stream.read(&pairs.shared_scales, of(&which, INNER / SCALED))?.of()?,
        &*stream.read(&forward.shared.w2.weight, ..)?.of()?,
        &*stream.read(&forward.shared.w2.scale, ..)?.of()?,
        0,
        &mut *stream.nothing_mut()?,
        &mut *stream.nothing_mut()?,
    )?;
    const { assert!(TILE == 256) };
    Ok(())
}
