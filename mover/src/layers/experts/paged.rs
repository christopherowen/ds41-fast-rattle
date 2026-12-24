//! Synchronous routed experts for short prompts. The list is made on the GPU, so the host
//! has to wait for it before reading weights. This path cannot be recorded in a graph.

use super::{CHOSEN, Experts, Form, HIDDEN, Halves, LEAST, On, Parts, Rows, SCALED};
use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::experts::ExpertPool;
use crate::memory::{Buffer, MatrixSlots};
use crate::model::{EXPERTS, LAYERS};
use crate::pack::{ExpertFile, Pack};
use crate::weights::{FeedForward, PagedExperts, Weights, paged_forward};
use mover_disk::rules::outside;
use std::path::Path;

/// Keep the scale tables and the pool from the same open rank pack together.
pub struct PagedShort {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

pub(super) struct Paged {
    tiled: bool,
    pool: ExpertPool,
    matrices: [MatrixSlots; 3],
}

/// One rank's part of one layer. The selected experts, shared weights and scales come from
/// the same pack. Unlike a whole model this can also read a two-rank pack.
pub struct PagedLayer {
    layer: usize,
    weights: FeedForward<PagedExperts>,
    experts: Experts<Paged>,
}

impl PagedLayer {
    /// Bind only this layer's feed-forward weights. Keep the layer for repeated passes.
    pub fn load(device: &Device, path: &Path, rank: usize, ranks: usize, layer: usize) -> Result<Self> {
        let file = ExpertFile::open(path, rank, ranks)?;
        let (inner, _) = file.short_shape()?;
        let (pack, file) = Pack::resident_from(device, file.for_layer(layer)?)?;
        let weights = paged_forward(&pack, layer, inner)?;
        let pool = ExpertPool::new(file, (LEAST - 1) * CHOSEN)?;
        let experts = Experts::new_paged(device, pool, LEAST - 1)?;
        device.settle()?;
        Ok(Self { layer, weights, experts })
    }

    /// For one to three text rows. Reads normalized input in bf16 and scaled fp8.
    /// The caller must exclude image rows and use the same checkpoint on every rank.
    /// Wait for the stream before reading this rank's partial sum in rows.output.
    /// The caller owns the collective and the mixes for the next half.
    pub fn run_local(&mut self, on: On<'_>, half: Halves, rows: &mut Rows) -> Result<()> {
        check!(half.layer == self.layer, "wrong layer for the bound experts");
        self.experts.local(on, half, &self.weights, None, rows)
    }
}

impl PagedShort {
    /// The host can retain more than a batch. Only one batch at a time goes to the device.
    pub fn load(on: On<'_>, path: &Path, rank: usize, capacity: usize) -> Result<Self> {
        check!(((LEAST - 1) * CHOSEN..=LAYERS * EXPERTS).contains(&capacity), "bad host capacity {capacity}");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged(device, on.kernels, path, rank)?;
        let pool = ExpertPool::new(file, capacity)?;
        let experts = Experts::new_paged(device, pool, LEAST - 1)?;
        device.settle()?;
        Ok(Self { weights, experts })
    }

    pub fn weights(&self) -> &Weights<PagedExperts> {
        &self.weights
    }

    /// Like `Experts::run` for one to three prompt rows, including the shared product and the rank sum.
    pub fn run(&mut self, on: On<'_>, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows) -> Result<()> {
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        self.experts.local(on, half, &layer.forward, images, rows)?;
        rows.sum_and_share(on, half.is_parted().then_some(&layer.forward_mix), half.kept(), None)
    }
}

fn check_list(ids: &[u32], active: &[u32]) -> Result<()> {
    check!(
        !ids.is_empty() && ids.chunks(CHOSEN).all(|row| { row.len() == CHOSEN && row.windows(2).all(|w| w[0] < w[1]) }),
        "invalid expert choices"
    );
    check!(
        !active.is_empty()
            && active.len() <= ids.len()
            && active.windows(2).all(|w| w[0] < w[1])
            && active.iter().all(|&id| (id as usize) < EXPERTS)
            && outside(ids, active).is_empty()
            && outside(active, ids).is_empty(),
        "invalid active expert list"
    );
    Ok(())
}

impl Experts<Paged> {
    pub(super) fn new_paged(device: &Device, pool: ExpertPool, most: usize) -> Result<Self> {
        check!((1..LEAST).contains(&most), "invalid paged row capacity {most}");
        let (inner, tiled) = pool.short_shape()?;
        let slots = |name| MatrixSlots::new(device, name, most * CHOSEN, HIDDEN * inner / 2, EXPERTS);
        Self::at_width(device, most, inner, || {
            Ok(Paged { tiled, pool, matrices: [slots("paged.w1")?, slots("paged.w3")?, slots("paged.w2")?] })
        })
    }

    fn local(
        &mut self, on: On<'_>, half: Halves, weights: &FeedForward<PagedExperts>, images: Option<&Buffer<u8>>,
        rows: &mut Rows,
    ) -> Result<()> {
        check!(!on.stream.device().recording(), "cannot page experts in a graph");
        check!(
            half.form == Form::Many && half.from <= half.first && half.first < half.end && half.kept() < LEAST,
            "paged experts need one to three prompt rows"
        );
        let images = images.filter(|_| weights.image_bias.is_some());
        self.begin_short(on, weights, half, images, rows)?;
        self.paged(on, &weights.experts, half.layer, half.kept(), rows)
    }

    /// The list kernel has cleared next[0..2]. Use the original expert numbers in all nine tables,
    /// and the original positions of the pairs for the ordered sum.
    pub(super) fn paged(
        &mut self, on: On<'_>, experts: &PagedExperts, layer: usize, count: usize, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let device = stream.device();
        check!((1..LEAST).contains(&count), "invalid paged row count {count}");
        let pairs = count * CHOSEN;
        let p = &mut self.pairs;
        stream.finish()?;
        let n = device.get_now(&p.actives, ..1)?[0] as usize;
        check!((1..=pairs).contains(&n), "invalid number of active experts {n}");
        let active = device.get_now(&p.active, ..n)?;
        check_list(&device.get_now(&p.ids, ..pairs)?, &active)?;
        let batch = self.few.pool.load(layer, &active)?;
        for (i, slots) in self.few.matrices.iter_mut().enumerate() {
            slots.put(device, active.iter().copied().zip(batch.iter().map(|w| w[i].as_slice())))?;
        }
        device.settle()?;

        let [w1, w3, w2] = &self.few.matrices;
        let program = &kernels.moe.up_tiles_16;
        let blocks = (pairs * (self.inner / 32)).min(192);
        program.up_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_up_tiles_16(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&p.rows, ..pairs)?,
            &*stream.read(&p.weights, ..pairs)?.of()?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*w1.read(stream)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*w3.read(stream)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut p.codes, ..pairs * self.inner)?,
            &mut *stream.write(&mut p.scales, ..pairs * self.inner / SCALED)?,
            self.inner as u32,
            &*stream.read(&p.actives, ..)?,
            &*stream.write(&mut p.next, ..1)?.shared()?,
        )?;

        let parts = Parts::of(rows, count);
        if self.few.tiled {
            let program = &kernels.moe.down_tiles_16;
            let blocks = (pairs * (HIDDEN / 128)).min(192);
            program.down_tiles_16(
                stream,
                &*kernels.one(blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
                &*stream.read(&p.codes, ..pairs * self.inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * self.inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else {
            // The 1152-column shard has 36 scales per row. Read them in groups of four
            // from the original table. Each grid row handles exactly one active expert.
            let program = &kernels.moe.down_steps_16;
            program.down_steps_16(
                stream,
                &*kernels.two([HIDDEN / 256, n], [128, 1], |shape| program.prepare_down_steps_16(shape))?,
                &*stream.read(&p.codes, ..pairs * self.inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * self.inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*w2.read(stream)?,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                self.inner as u32,
                HIDDEN as u32,
            )?;
        }

        stream.wait_for(&self.shared_made)?;
        let program = &kernels.moe.shared;
        program.add_experts(
            stream,
            &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
            &*stream.read(&rows.shared, parts.pairs)?.of()?,
            &*stream.read(&self.places, ..pairs)?,
            &*stream.read(&rows.shared, parts.shared)?.of()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            count as u32,
            pairs as u32,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_union_of_the_rows_can_be_loaded() {
        let ids = [0, 1, 2, 4, 5, 383, 0, 1, 2, 3, 4, 5];
        assert!(check_list(&ids, &[0, 1, 2, 3, 4, 5, 383]).is_ok());
        for active in [
            &[][..],
            &[0, 1, 2, 4, 5, 383],
            &[0, 1, 2, 3, 4, 5, 6, 383],
            &[0, 1, 2, 3, 4, 5, 5, 383],
            &[0, 1, 2, 4, 3, 5, 383],
            &[0, 1, 2, 3, 4, 5, 382],
        ] {
            assert!(check_list(&ids, active).is_err());
        }
        for row in [[0, 1, 2, 3, 4, 384], [0, 1, 2, 2, 3, 4], [0, 2, 1, 3, 4, 5]] {
            assert!(check_list(&row, &row).is_err());
        }
    }
}
