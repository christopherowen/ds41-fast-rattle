//! Carries out the engine's orders. It decides nothing: which pages, slots and tokens to use is in the orders.
//!
//! An order whose phase isn't ported yet fails like anything else that goes wrong.

use crate::branches;
use crate::check;
use crate::device::{Device, Names, Stream};
use crate::drafter::{self, Drafter};
use crate::engram::{self, Engram, store::Store};
use crate::error::Result;
use crate::kernels::Kernels;
use crate::layers::Layers;
use crate::orders::{Answer, Order};
use crate::pack::Pack;
use crate::pass::Pass;
use crate::passes::{self, Passes};
use crate::pipe::Obey;
use crate::ring::Ring;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::Tables;
use std::path::Path;
use std::rc::Rc;

pub struct Mover {
    names: Option<Names>,
    ring: Rc<dyn Ring>,
    store: Rc<dyn Store>,
    loaded: Option<Loaded>,
}

/// All that is on the GPU. It is never taken down: when the process ends, the driver takes everything back.
pub struct Loaded {
    pub device: Device,
    /// Where most work goes. `stream_`.
    pub stream: Stream,
    pub ring: Rc<dyn Ring>,
    pub kernels: Kernels,
    pub weights: Weights,
    pub slots: Slots,
    /// The pages of each slot, as the last pass had them.
    pub tables: Tables,
    pub pass: Pass,
    pub layers: Layers,
    pub engram: Engram,
    pub passes: Passes,
    pub drafter: Drafter,
}

impl Mover {
    pub fn new(names: Option<Names>, ring: Rc<dyn Ring>, store: Rc<dyn Store>) -> Self {
        Self { names, ring, store, loaded: None }
    }
}

impl Loaded {
    /// `Ds41Tp4Runtime::init`, and before that the weights.
    fn new(names: Option<Names>, ring: Rc<dyn Ring>, store: Rc<dyn Store>, order: Order) -> Result<Self> {
        let Order::Load { rank, rows, pages, slab, checks, pack } = order else {
            return Err(crate::error::Error::new(format!("order {} comes before the one to load", order.kind())));
        };
        let device = Device::new(names)?;
        let kernels = Kernels::load(&device)?;
        let pack = Pack::load(&device, Path::new(&pack), checks)?;
        check!(pack.rank == rank as usize, "the pack is for rank {}, and not for {rank}", pack.rank);
        let weights = Weights::bind(&pack, &kernels)?;
        let stream = device.stream("stream", 0, true)?;
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        let most = rows as usize;
        let pass = Pass::new(&device, most)?;
        let layers = Layers::new(&device, most)?;
        let engram = Engram::new(&device, most, rank as usize, store)?;
        let passes = Passes::new(&device, most)?;
        let drafter = Drafter::new(&device, most)?;
        device.settle()?;
        let tables = Tables::new(pages, most);
        Ok(Self { device, stream, ring, kernels, weights, slots, tables, pass, layers, engram, passes, drafter })
    }
}

impl Obey for Mover {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        let Some(all) = &mut self.loaded else {
            if order != Order::Stop {
                let (ring, store) = (Rc::clone(&self.ring), Rc::clone(&self.store));
                self.loaded = Some(Loaded::new(self.names.clone(), ring, store, order)?);
            }
            return Ok(Answer::Done);
        };
        let slabs = |slabs: Vec<u32>| slabs.into_iter().map(|slab| slab as usize).collect::<Vec<_>>();
        match order {
            Order::Load { .. } => return Err(crate::error::Error::new("it has loaded already")),
            Order::Map { slabs: new } => {
                return Ok(if all.slots.pages.map(&slabs(new), &all.stream)? { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs: old } => {
                all.stream.finish()?;
                all.slots.pages.unmap(&slabs(old))?;
            }
            Order::Warm => return passes::warm(all),
            Order::Run { as_many, asked, work } => return passes::run(all, as_many, &asked, &work),
            Order::Draft { count, slots } => return drafter::draft(all, count, &slots),
            Order::Cut { slots } => return branches::cut(all, &slots),
            Order::Branch { slot, base, branches } => return branches::branch(all, slot, base, branches),
            Order::Join { slot, winner, kept } => return branches::join(all, slot, winner, kept),
            Order::Keep { slot, length, number } => all.slots.keep(&all.stream, slot as usize, length, number)?,
            Order::Restore { slot, length, number } => all.slots.restore(&all.stream, slot as usize, length, number)?,
            Order::Forget { numbers } => numbers.into_iter().try_for_each(|number| all.slots.forget(number))?,
            Order::Reset { slots } => return branches::reset(all, &slots),
            Order::Replay { slot, from, kept } => return branches::replay(all, slot, from, kept),
            Order::Sample { slots } => return passes::sample(all, &slots),
            Order::Ahead { slot, from, tokens } => return engram::ahead(all, slot, from, &tokens),
            Order::Stop => all.stream.finish()?,
        }
        Ok(Answer::Done)
    }
}
