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
use crate::model::{EXPERTS, HIDDEN, INNER, SCALED};
use crate::ring::{Band, Columns};
use crate::weights::Layer;
use ds41_ring::state::SLOTS;
use std::ops::Range;

/// So many processors are left for the kernels of the ring, which add up one band while the next one is made.
/// `dmr_sm_res`.
const FOR_THE_RING: usize = 2;
/// Rows and columns of a tile of `down_by_turns`.
const SMALL: usize = 64;
/// A band of which a rank has no more bytes than this goes to all ranks at once, so that its sum can follow right away.
/// `w2_direct_mr_pairwise_min_bytes`.
const AT_ONCE: usize = 512 << 10;

/// The last matrix for one band.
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
    /// Whether the last reader of an expert's weights is the only one that lets go of them in the cache.
    keep_weights: bool,
}

impl Bands {
    /// What `Ring::reserve_band` is told. Behind the rows of some ranks there may be some that nobody has.
    fn band(&self, at: usize) -> Band {
        let (empties, ranks) = (self.missing * self.columns, self.short);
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

    /// Both batches in the same bands.
    fn down_together(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, batches: &[Batch; 2], bands: &Bands,
    ) -> Result<()> {
        let end = batches[1].rows.end;
        self.band_by_band(on, rows, bands, |rows, band, blocks| {
            let (of, pairs_of_all) = (None, end * PICKED);
            let one = Down { bands, band, rows: 0..end, of, pairs: pairs_of_all, blocks, keep_weights: true };
            down(on, pairs, rows, layer, one)
        })?;
        self.added.iter().try_for_each(|added| on.side.comm.record(added))
    }

    /// The same for rows that are in one batch, and waits for the sums. If the ranks take the rows by turns, `first` is
    /// the number of the first one. Then only a few hundred rows are left, and a kernel for smaller tiles runs.
    pub fn down_one(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, count: usize, bands: &Bands,
        first: Option<usize>,
    ) -> Result<()> {
        let (stream, comm) = (on.stream, &on.side.comm);
        match first {
            Some(first) => {
                list_tiles(on, pairs, None, SMALL)?;
                self.band_by_band(on, rows, bands, |rows, band, blocks| {
                    down_by_turns(on, pairs, rows, layer, bands, band, (first, count), 3 * blocks)
                })?;
            }
            None => {
                stream.fill(&mut pairs.next, ..32, 0)?;
                self.band_by_band(on, rows, bands, |rows, band, blocks| {
                    let (of, all) = (None, count * PICKED);
                    let one = Down { bands, band, rows: 0..count, of, pairs: all, blocks, keep_weights: false };
                    down(on, pairs, rows, layer, one)
                })?;
            }
        }
        comm.record(&self.summed)?;
        stream.wait_for(&self.summed)
    }

    /// Runs `down` for one band after the other, with the blocks that it may have. The ring gets each as soon as there
    /// is room for it, and adds up the one before, or the same one if it is small.
    fn band_by_band(
        &self, on: On<'_>, rows: &mut Rows, bands: &Bands, mut down: impl FnMut(&mut Rows, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let (stream, comm, ring) = (on.stream, &on.side.comm, on.ring);
        check!(bands.count <= BANDS, "{} bands", bands.count);
        let reserve = |rows: &mut Rows, band: usize| {
            ring.reserve_band(comm, bands.band(band), &mut comm.write(&mut rows.output, bands.own(0, band))?)?;
            comm.record(&self.free[band])
        };
        let add = |rows: &mut Rows, band: usize, lag: u64| {
            let own = comm.read(&rows.output, bands.own(0, band))?;
            let mut to = comm.write(&mut rows.made, ..bands.rows * HIDDEN)?;
            ring.sum_band(comm, &own, bands.values(), &mut to, bands.columns(band, lag))
        };
        let lags = bands.values() * size_of::<f32>() > AT_ONCE;
        reserve(rows, 0)?;
        for band in 0..bands.count {
            stream.wait_for(&self.free[band])?;
            down(rows, band, if band == 0 { PROCESSORS } else { PROCESSORS - FOR_THE_RING })?;
            stream.record(&self.made[band])?;
            comm.wait_for(&self.made[band])?;
            ring.send_band(comm, bands.values(), band as u32)?;
            if band + 1 < bands.count {
                reserve(rows, band + 1)?;
            }
            if !lags {
                add(rows, band, 0)?;
            } else if band > 0 {
                add(rows, band - 1, 1)?;
            }
        }
        if lags { add(rows, bands.count - 1, 0) } else { Ok(()) }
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
            list_tiles(on, pairs, Some(batch.which), 128)?;
            let to = batch.packed.start * HIDDEN..(batch.packed.start + bands.rows) * HIDDEN;
            for band in 0..bands.count {
                let (own, slot) = (bands.own(batch.rows.start, band), number % SLOTS);
                ring.reserve_band(stream, bands.band(0), &mut stream.write(&mut rows.output, own.clone())?)?;
                let blocks = if number == 0 { PROCESSORS } else { PROCESSORS - FOR_THE_RING };
                let (batch_rows, of) = (batch.rows.clone(), Some(batch.which));
                let one = Down { bands, band, rows: batch_rows, of, pairs: count, blocks, keep_weights: true };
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

/// Lists the tiles, of so many rows, of all pairs or of those of one batch. In the order of `Pairs::rows`, an expert's
/// pairs of the first batch come before those of the second. `rt_moe_build_tiles_seq_kernel`.
fn list_tiles(on: On<'_>, pairs: &mut Pairs, which: Option<usize>, tile: usize) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let program = &kernels.prefill.lists;
    let (starts, ends) = match which {
        None => (stream.read(&pairs.starts, ..EXPERTS)?, stream.read(&pairs.starts, 1..)?),
        Some(0) => (stream.read(&pairs.starts, ..EXPERTS)?, stream.read(&pairs.middles, ..EXPERTS)?),
        Some(_) => (stream.read(&pairs.middles, ..EXPERTS)?, stream.read(&pairs.starts, 1..)?),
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
        tile as u32,
    )?;
    Ok(())
}

/// `rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, ONE_FENCE, false>`, whose outputs go into
/// what `Ring::reserve_band` has reserved, and those of the own rows into `rows.output`.
fn down(on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, one: Down<'_>) -> Result<()> {
    let parts = one.bands.tiles / one.bands.made;
    (0..parts).try_for_each(|part| down_part(on, pairs, rows, layer, &one, (part, parts)))
}

/// A part of a band.
fn down_part(
    on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, one: &Down<'_>, (part, parts): (usize, usize),
) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let &Down { bands, band, rows: ref which, of: batch, pairs: all, blocks, keep_weights } = one;
    let launch = band * parts + part;
    let program = &kernels.prefill.down;
    let (forward, m) = (&layer.forward, which.len());
    let (starts, ends) = match batch {
        // An expert ends where the next one starts, so the last one needs the start after it.
        None => (stream.read(&pairs.starts, ..)?, stream.nothing()?),
        Some(0) => (stream.read(&pairs.starts, ..EXPERTS)?, stream.read(&pairs.middles, ..EXPERTS)?),
        Some(_) => (stream.read(&pairs.middles, ..EXPERTS)?, stream.read(&pairs.starts, 1..)?),
    };
    let split = bands.split.unwrap_or([0; 3]).map(|rows| rows as u32);
    // SAFETY: the kernel reads one of these, and writes to the slab only where that says. The caller has reserved it on
    // a stream that this one has waited for, and lets the ring send it after the kernel.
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
        &mut *stream.write(&mut rows.shared, ..m * bands.made * TILE * size_of::<f32>())?.of()?,
        &*stream.write(&mut pairs.turns, ..m * bands.made)?.shared()?,
        &mut *stream.write(&mut rows.output, bands.own(which.start, band))?.of()?,
        false,
        &*stream.write(&mut pairs.next, launch..launch + 1)?.shared()?,
        (launch * bands.made) as u32,
        bands.made as u32,
        bands.made as u32,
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
        keep_weights,
        false,
        batch.is_some(),
        false,
        false,
        true,
        &*stream.read(&pairs.shared_codes, of(which, INNER))?.of()?,
        &*stream.read(&pairs.shared_scales, of(which, INNER / SCALED))?.of()?,
        &*stream.read(&forward.shared.w2.weight, ..)?.of()?,
        &*stream.read(&forward.shared.w2.scale, ..)?.of()?,
        0,
        &mut *stream.nothing_mut()?,
        &mut *stream.nothing_mut()?,
    )?;
    const { assert!(TILE == 256) };
    Ok(())
}

/// The same for `count` rows that the ranks take by turns, starting with number `first`: tiles of 32 rows and 64
/// columns, two of which a block does one after the other. `rt_ced_w2_direct_mr_p24b_kernel<576, 2, 2, true, true,
/// true>`.
fn down_by_turns(
    on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, bands: &Bands, band: usize,
    (first, count): (usize, usize), blocks: usize,
) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let (program, all) = (&kernels.prefill.down_32_by_64, count * PICKED);
    let (experts, shared) = (&layer.forward.experts.w2, &layer.forward.shared.w2);
    // SAFETY: as in `down`.
    let (reserved, mut slab) = unsafe { ring.memory()?.for_a_band() }?;
    program.down_32_by_64(
        stream,
        &*kernels.one(blocks, 128, |shape| program.prepare_down_32_by_64(shape))?,
        &*stream.read(&pairs.codes, ..all * INNER)?.of()?,
        &*stream.read(&pairs.scales, ..all * INNER / SCALED)?.of()?,
        &*stream.read(&pairs.rows, ..all)?,
        &*stream.read(&pairs.slots, ..all)?,
        &*stream.read(&pairs.starts, ..)?,
        &*stream.read(&pairs.active, ..)?,
        &*stream.read(&pairs.tile_expert, ..)?,
        &*stream.read(&pairs.tile_first, ..)?,
        &*stream.read(&pairs.tiles, ..)?,
        &*stream.places(&experts.weights)?,
        &*stream.places(&experts.scales)?,
        &*stream.places(&experts.rows)?,
        &*stream.nothing()?,
        true,
        &mut *stream.write(&mut rows.shared, ..count * bands.columns * size_of::<f32>())?.of()?,
        &*stream.write(&mut pairs.turns, ..count * bands.columns / SMALL)?.shared()?,
        &mut *stream.write(&mut rows.output, bands.own(0, band))?.of()?,
        &*stream.write(&mut pairs.next, band..band + 1)?.shared()?,
        HIDDEN as u32,
        (band * bands.columns) as u32,
        bands.columns as u32,
        [bands.rows as u32, 0, 0, 0, first as u32],
        &*reserved,
        band as u32,
        &mut *slab,
        SMALL as u32,
        true,
        &*stream.read(&pairs.shared_codes, ..count * INNER)?.of()?,
        &*stream.read(&pairs.shared_scales, ..count * INNER / SCALED)?.of()?,
        &*stream.read(&shared.weight, ..)?.of()?,
        &*stream.read(&shared.scale, ..)?.of()?,
    )?;
    Ok(())
}
