//! Carries out the engine's orders. It decides nothing: which pages, slots and tokens to use is in the orders.
//!
//! An order whose phase isn't ported yet fails like anything else that goes wrong.

use crate::branches;
use crate::cards;
use crate::check;
use crate::device::{Device, Names, Side, Stream};
use crate::drafter::{self, Drafter};
use crate::engram::{self, Engram, store::Store};
use crate::error::{Error, Result};
use crate::kernels::{Kernels, On};
use crate::layers::Layers;
use crate::orders::{Answer, Order};
use crate::pack::Pack;
use crate::pass::Pass;
use crate::passes::{self, Passes, pause};
use crate::pictures::{self, Pictures};
use crate::pipe::Obey;
use crate::ring::Ring;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::Tables;
use std::path::Path;
use std::rc::Rc;

/// Connects the ranks. That needs the GPU, whose memory the network card reads and writes, and it comes after the
/// weights are there. The numbers are that of this rank and the most rows of a pass. The Engram's store brings its rows
/// by way of the ring's memory.
pub type Connect = Box<dyn FnOnce(&Device, &Rc<Kernels>, u32, usize) -> Result<(Rc<dyn Ring>, Rc<dyn Store>)>>;

/// How many MiB the Engram's store leaves for slabs, if so many are still without memory: `kDefaultEngramReserveMiB`.
const FOR_SLABS: u64 = 4096;

/// It waits for the first order with what that needs, or has done it.
pub enum Mover {
    Waits(Option<(Option<Names>, Result<Connect>)>),
    Has(Box<Loaded>),
}

/// What all work on the GPU needs.
pub struct Gpu {
    pub device: Device,
    /// Where most work goes. `stream_`.
    pub stream: Stream,
    pub side: Side,
    pub ring: Rc<dyn Ring>,
    pub kernels: Rc<Kernels>,
}

/// All that is on the GPU. It is never taken down: when the process ends, the driver takes everything back.
pub struct Loaded {
    pub gpu: Gpu,
    pub weights: Weights,
    pub slots: Slots,
    /// The pages of each slot, as the last pass had them.
    pub tables: Tables,
    pub pass: Pass,
    pub layers: Layers,
    pub engram: Engram,
    pub passes: Passes,
    pub drafter: Drafter,
    pub pictures: Pictures,
}

impl Mover {
    /// If there is no way to connect, the answer to the first order says why, before the weights are read.
    pub fn new(names: Option<Names>, connect: Result<Connect>) -> Self {
        Self::Waits(Some((names, connect)))
    }
}

impl Gpu {
    pub fn on(&self) -> On<'_> {
        On { kernels: &self.kernels, stream: &self.stream, side: &self.side, ring: &*self.ring }
    }
}

impl Loaded {
    /// Active tensor-parallel world size (`1..=4`) reported by the connected ring/collective backend.
    pub fn world_size(&self) -> usize {
        self.gpu.ring.world_size() as usize
    }

    /// Cross-track CUDA graph eligibility gate combining `tp-collective` capabilities with
    /// `tp-paging` eligibility (`PARITY_PLAN.md` Section 5).
    pub fn graph_gate(&self, paging: &crate::layers::experts::offload::PagingGraphEligibility) -> passes::GraphGate {
        passes::GraphGate::from_contracts(&self.gpu.ring.capabilities(), paging)
    }

    /// `Ds41Tp4Runtime::init`, and before that the weights.
    fn new(names: Option<Names>, connect: Connect, order: Order) -> Result<Self> {
        let Order::Load { rank, rows, pages, slab, checks, pack } = order else {
            return Err(Error::new(format!("order {} comes before the one to load", order.kind())));
        };
        let device = Device::new(names)?;
        let kernels = Rc::new(Kernels::load(&device)?);
        let pack = Pack::load(&device, Path::new(&pack), checks)?;
        check!(pack.rank == rank as usize, "the pack is for rank {}, and not for {rank}", pack.rank);
        let most = rows as usize;
        let weights = Weights::bind(&pack, &kernels, most)?;
        let (ring, store) = connect(&device, &kernels, rank, most)?;
        let (stream, side) = (device.stream("stream", 0, true)?, Side::new(&device)?);
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        let pass = Pass::new(&device, most)?;
        let on = On { kernels: &kernels, stream: &stream, side: &side, ring: &*ring };
        let layers = Layers::new(&device, on, &weights, most)?;
        let engram = Engram::new(&device, most, rank as usize, Rc::clone(&store))?;
        let passes = Passes::new(&device, &kernels, &weights)?;
        let drafter = Drafter::new(&device, on, &weights)?;
        let pictures = Pictures::new(&device, &weights)?;
        device.settle()?;
        store.keep(slots.pages.unmapped().div_ceil(1 << 20).min(FOR_SLABS))?;
        let tables = Tables::new(pages, most);
        let gpu = Gpu { device, stream, side, ring, kernels };
        Ok(Self { gpu, weights, slots, tables, pass, layers, engram, passes, drafter, pictures })
    }
}

impl Obey for Mover {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        let all = match self {
            Self::Has(all) => all,
            Self::Waits(_) if order == Order::Stop => return Ok(Answer::Done),
            Self::Waits(with) => {
                let Some((names, connect)) = with.take() else {
                    return Err(Error::new("it could not load, and only once can it try"));
                };
                *self = Self::Has(Box::new(Loaded::new(names, connect?, order)?));
                return Ok(Answer::Done);
            }
        };
        if !matches!(order, Order::Map { .. } | Order::Unmap { .. } | Order::Experts | Order::Follow { .. }) {
            all.drafter.moves_on();
        }
        let stream = &all.gpu.stream;
        let slabs = |slabs: Vec<u32>| slabs.into_iter().map(|slab| slab as usize).collect::<Vec<_>>();
        match order {
            Order::Load { .. } => return Err(Error::new("it has loaded already")),
            Order::Map { slabs: new } => {
                return Ok(if all.slots.pages.map(&slabs(new), stream)? { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs: old } => {
                stream.finish()?;
                all.slots.pages.unmap(&slabs(old))?;
            }
            Order::Warm => return passes::warm_for_world(all, all.world_size()),
            Order::Run { as_shown, asked, work, .. } => {
                let world = all.world_size();
                let paging = crate::layers::experts::offload::PagingGraphEligibility::new(
                    true,
                    false,
                    false,
                    crate::model::min_layer_cap_for_world(world).unwrap_or(crate::model::EXPERTS as u32),
                );
                let gate = all.graph_gate(&paging);
                return passes::pass_for_world(all, as_shown, &asked, &work, false, world, gate);
            }
            Order::RunScored { as_shown, asked, work, .. } => {
                let world = all.world_size();
                let paging = crate::layers::experts::offload::PagingGraphEligibility::new(
                    true,
                    false,
                    false,
                    crate::model::min_layer_cap_for_world(world).unwrap_or(crate::model::EXPERTS as u32),
                );
                let gate = all.graph_gate(&paging);
                return passes::pass_for_world(all, as_shown, &asked, &work, true, world, gate);
            }
            Order::Draft { count, slots } => {
                pause::check_whole(all, slots.iter().map(|one| one.slot))?;
                all.pictures.check_none(slots.iter().map(|one| one.slot))?;
                drafter::catch_up(all)?;
                return drafter::draft(all, count, &slots);
            }
            Order::Follow { before, token, wanted } => return drafter::follow(all, before, token, wanted),
            Order::Cut { slots } => {
                all.pictures.forget(slots.iter().map(|cut| cut.slot));
                return branches::cut(all, &slots);
            }
            Order::Branch { slot, base, branches } => {
                all.pictures.check_none(branches.iter().map(|branch| branch.slot).chain([slot]))?;
                return branches::branch(all, slot, base, branches);
            }
            Order::Join { slot, winner, kept } => return branches::join(all, slot, winner, kept),
            Order::Keep { slot, length, number } => {
                pause::check_whole(all, [slot])?;
                drafter::catch_up(all)?;
                all.slots.keep(&all.gpu.stream, slot as usize, length, number)?;
                // Rows that came over the ring just now may be in it.
                all.gpu.ring.check()?;
                drafter::keep(all, slot, number);
            }
            Order::Restore { slot, length, number } => {
                pause::check_whole(all, [slot])?;
                drafter::catch_up(all)?;
                all.slots.restore(&all.gpu.stream, slot as usize, length, number)?;
                drafter::restore(all, slot, number)?;
                all.pictures.forget([slot]);
            }
            Order::Forget { numbers } => {
                numbers.iter().for_each(|&number| drafter::forget_kept(all, number));
                numbers.into_iter().try_for_each(|number| all.slots.forget(number))?
            }
            Order::Reset { slots } => {
                all.pictures.forget(slots.iter().copied());
                return branches::reset(all, &slots);
            }
            Order::Replay { slot, from, kept } => return branches::replay(all, slot, from, kept),
            Order::Sample { slots } => return passes::sample_for_world(all, &slots, all.world_size()),
            Order::Experts => return passes::experts(all),
            Order::Ahead { slot, from, tokens } => {
                pause::check_whole(all, [slot])?;
                return engram::ahead(all, slot, from, &tokens);
            }
            Order::Look { number, size, patches } => return pictures::look(all, number, size, &patches),
            Order::Place { slot, from, number } => pictures::place(all, slot, from, number)?,
            Order::Drop { numbers } => pictures::drop(all, &numbers)?,
            Order::Stop => {
                stream.finish()?;
                all.gpu.ring.close()?;
            }
        }
        Ok(Answer::Done)
    }

    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        match self {
            Self::Has(all) => all.gpu.ring.meet(order),
            Self::Waits(_) => Err(Error::new(format!("order {} comes before the one to load", order.kind()))),
        }
    }
}
