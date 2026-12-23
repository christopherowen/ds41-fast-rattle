//! Carries out the engine's orders. It decides nothing: which pages, slots and tokens to use is in the orders.
//!
//! An order whose phase isn't ported yet fails like anything else that goes wrong.

use crate::check;
use crate::device::{Device, Names, Stream};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::layers::Rows;
use crate::orders::{Answer, Order};
use crate::pack::Pack;
use crate::pipe::Obey;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::Tables;
use std::path::Path;

pub struct Mover {
    names: Option<Names>,
    loaded: Option<Loaded>,
}

/// All that is on the GPU. It is never taken down: when the process ends, the driver takes everything back.
#[allow(dead_code)]
struct Loaded {
    device: Device,
    /// Where most work goes. `stream_`.
    stream: Stream,
    kernels: Kernels,
    weights: Weights,
    slots: Slots,
    rows: Rows,
    /// The pages of each slot, as the last pass had them.
    tables: Tables,
}

impl Mover {
    pub fn new(names: Option<Names>) -> Self {
        Self { names, loaded: None }
    }

    /// `Ds41Tp4Runtime::init`, and before that the weights.
    fn load(&mut self, rank: u32, rows: u32, pages: u32, slab: u32, checks: bool, pack: &str) -> Result<Loaded> {
        let device = Device::new(self.names.clone())?;
        let kernels = Kernels::load(&device)?;
        let pack = Pack::load(&device, Path::new(pack), checks)?;
        check!(pack.rank == rank as usize, "the pack is for rank {}, and not for {rank}", pack.rank);
        let weights = Weights::bind(&pack, &kernels)?;
        let stream = device.stream("stream", 0, true)?;
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        let most = rows as usize;
        let rows = Rows::new(&device, most)?;
        device.settle()?;
        Ok(Loaded { device, stream, kernels, weights, slots, rows, tables: Tables::new(pages, most) })
    }
}

impl Obey for Mover {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        if let Order::Load { rank, rows, pages, slab, checks, pack } = &order {
            check!(self.loaded.is_none(), "it has loaded already");
            self.loaded = Some(self.load(*rank, *rows, *pages, *slab, *checks, pack)?);
            return Ok(Answer::Done);
        }
        let kind = order.kind();
        let Some(all) = &mut self.loaded else {
            check!(order == Order::Stop, "order {kind} comes before the one to load");
            return Ok(Answer::Done);
        };
        match order {
            Order::Map { slabs } => {
                let slabs: Vec<usize> = slabs.into_iter().map(|slab| slab as usize).collect();
                return Ok(if all.slots.pages.map(&slabs, &all.stream)? { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs } => {
                let slabs: Vec<usize> = slabs.into_iter().map(|slab| slab as usize).collect();
                all.stream.finish()?;
                all.slots.pages.unmap(&slabs)?;
            }
            Order::Keep { slot, length, number } => all.slots.keep(&all.stream, slot as usize, length, number)?,
            Order::Restore { slot, length, number } => all.slots.restore(&all.stream, slot as usize, length, number)?,
            Order::Forget { numbers } => numbers.into_iter().try_for_each(|number| all.slots.forget(number))?,
            Order::Run { asked, work, .. } => {
                let work = all.tables.follow(&work)?;
                check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
                return Err(Error::new("no pass is ported yet"));
            }
            Order::Stop => all.stream.finish()?,
            _ => return Err(Error::new(format!("order {kind} is not ported yet"))),
        }
        Ok(Answer::Done)
    }
}
