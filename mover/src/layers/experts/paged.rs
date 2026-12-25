//! Synchronous routed experts for short prompts. The list is made on the GPU, so the host
//! has to wait for it before reading weights. This path cannot be recorded in a graph.

use super::{CHOSEN, Experts, Form, HIDDEN, Halves, INNER, LEAST, On, Parts, Rows, SCALED};
use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::experts::ExpertPool;
use crate::memory::{Buffer, MatrixSlots};
use crate::model::{EXPERTS, LAYERS};
use crate::weights::{PagedExperts, Weights};
use mover_disk::rules::outside;
use std::path::Path;

/// Keep the scale tables and the pool from the same open rank pack together.
pub struct PagedShort {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

pub(super) struct Paged {
    pool: ExpertPool,
    matrices: [MatrixSlots; 3],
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
        check!(!on.stream.device().recording(), "cannot page experts in a graph");
        check!(
            half.form == Form::Many && half.from <= half.first && half.first < half.end && half.kept() < LEAST,
            "paged experts need one to three prompt rows"
        );
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        let weights = &layer.forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        self.experts.begin_short(on, weights, half, images, rows)?;
        self.experts.paged(on, &weights.experts, half.layer, half.kept(), rows)?;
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
        // down_tiles_16 is specialized to 576. Wider shards need down_steps_16.
        check!(INNER == 576, "paged short prompts need 576 inner columns");
        let slots = |name| MatrixSlots::new(device, name, most * CHOSEN, HIDDEN * INNER / 2, EXPERTS);
        Self::allocate(device, most, || {
            Ok(Paged { pool, matrices: [slots("paged.w1")?, slots("paged.w3")?, slots("paged.w2")?] })
        })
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
        let blocks = (pairs * (INNER / 32)).min(192);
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
            &mut *stream.write(&mut p.codes, ..pairs * INNER)?,
            &mut *stream.write(&mut p.scales, ..pairs * INNER / SCALED)?,
            INNER as u32,
            &*stream.read(&p.actives, ..)?,
            &*stream.write(&mut p.next, ..1)?.shared()?,
        )?;

        let parts = Parts::of(rows, count);
        let program = &kernels.moe.down_tiles_16;
        let blocks = (pairs * (HIDDEN / 128)).min(192);
        program.down_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
            &*stream.read(&p.codes, ..pairs * INNER)?.of()?,
            &*stream.read(&p.scales, ..pairs * INNER / SCALED)?,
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
