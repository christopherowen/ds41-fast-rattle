//! The ring of the four ranks: `ClusterMesh` in `06_cluster_mesh.cuh`, as far as the mover uses it.
//!
//! A kernel puts bytes into the slab and rings a bell. The thread of `mover-ring` lets the network cards write them
//! into the slabs of the other ranks, and kernels of `kernels/ring` wait for what comes from these. So all of this only
//! launches kernels, except for the few bytes that go from host to host.
//!
//! - `launches` has what most launches need, and the kernels that send and wait.
//! - `sums` has the sums, and `moves` the gathers, the swaps and the bands of long prompts.
//! - `pairs` has what is different in a ring of cables.
//! - `ahead` has what the kernels that wait read into the cache.
//! - `slots` sees that nothing is sent into a slot that another rank may still read.
//!
//! The memory is made with the weights. Then `meet` carries out the orders of `cards`, which connect the ranks. If
//! anything goes wrong, the ring stops, and each call from then on fails with the reason.

mod ahead;
mod launches;
mod moves;
mod pairs;
mod slots;
mod sums;
pub mod topology;
pub mod tp2_direct;
pub mod tp3_ring;

use crate::cards::{Answer, Order};
use crate::check;
use crate::device::{Device, Stream};
use crate::early::Early;
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::memory::{Read, Write};
use crate::model::{HIDDEN, RANKS};
use crate::ring::{
    Band, CollectiveCapabilities, Columns, DraftMixing, Meanwhile, Memory, Mixing, Ring, Sent, TransportMode, Way,
    WorldSize,
};
use crate::slab;
use ahead::Ahead;
use ds41_ring::state::{BALANCE, op};
use mover_ring::cables;
use mover_ring::cpu;
use mover_ring::hosts::Hosts;
use mover_ring::layout::fault;
use mover_ring::map::{self, Map, Speed};
use mover_ring::mesh::{Mesh, Opened, OpenedWorld};
use mover_ring::serve::Cpus;
use mover_ring::slab::Slab;
use slots::Watch;
use std::cell::{Cell, RefCell};
use std::mem::replace;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering::Acquire;
use std::time::Duration;
use topology::WorldTopology;
use tp2_direct::Tp2Hooks;
use tp3_ring::Tp3Options;

/// `kRingFlagInlineHint`, which only the CPU looks at.
const INLINE_HINT: u32 = 1 << 2;
/// The most numbers of a sum: `ring_max_elems_`.
const MOST_ROWS: usize = 1024;
/// From how many numbers on each rank adds up a part of them, and the parts are gathered: `decode_rsag_min_bytes_`.
const SCATTER_FROM: usize = 16384;

/// How far the ranks are.
enum Stage {
    Closed,
    Opened(Opened),
    /// Opened cards for unified world sizes (`TP2`, `TP3`, or `TP4`).
    OpenedWorld(OpenedWorld),
    /// The same if there is no switch.
    OpenedCables(cables::Opened),
    Running(Mesh),
    /// There are no other ranks: `alone`.
    Alone,
    /// It was closed, or could not be opened.
    Ended,
}

impl Stage {
    fn name(&self) -> &'static str {
        match self {
            Self::Closed => "isn't open yet",
            Self::Opened(_) | Self::OpenedWorld(_) | Self::OpenedCables(_) => "is open",
            Self::Running(_) => "runs",
            Self::Alone => "has no other ranks",
            Self::Ended => "has ended",
        }
    }
}

pub struct Cluster {
    rank: u32,
    topology: WorldTopology,
    tp2_hooks: Tp2Hooks,
    device: Device,
    kernels: Rc<Kernels>,
    memory: Memory,
    slab: Arc<Slab>,
    stage: RefCell<Stage>,
    ahead: Ahead,
    watch: Rc<Watch>,
    /// The kernel that adds up a single row waits by itself.
    waits: Cell<bool>,
    /// The number of the next order that goes over the network cards, if all ranks can send messages.
    order: Cell<Option<u32>>,
    /// Whether each rank has cables to its neighbours, and there is no switch.
    cables: Cell<bool>,
}

impl Cluster {
    /// Makes the memory for a 4-rank cluster (default TP4). Nothing can be sent before `meet` connects the ranks.
    pub fn new(device: &Device, kernels: &Rc<Kernels>, rank: u32) -> Result<Self> {
        Self::for_mode(device, kernels, TransportMode::SwitchedTp4, rank)
    }

    /// Makes the memory for any ring topology (`TP2`, `TP3`, or `TP4`).
    /// For `TP1`, use `crate::ring::LocalIdentity` directly (zero slab allocation, zero RDMA).
    pub fn for_mode(device: &Device, kernels: &Rc<Kernels>, mode: TransportMode, rank: u32) -> Result<Self> {
        let topology = WorldTopology::new(mode, rank)?;
        check!(topology.world.uses_ring(), "TP1 uses LocalIdentity without a Cluster ring slab");
        let (slab, open) = slab::slab(device, rank)?;
        let state = slab::state(device, &slab, rank)?;
        let mut tp2_hooks = Tp2Hooks::default();
        if let TransportMode::DirectPair { quad_rail } = mode {
            tp2_hooks.quad_rail = quad_rail;
        }
        Ok(Self {
            rank,
            topology,
            tp2_hooks,
            device: device.clone(),
            kernels: Rc::clone(kernels),
            memory: Memory::new(device, open, state)?,
            slab,
            stage: RefCell::new(Stage::Closed),
            ahead: Ahead::new(device)?,
            watch: Rc::new(Watch::for_world(topology.world)),
            waits: Cell::new(false),
            order: Cell::new(None),
            cables: Cell::new(false),
        })
    }

    /// For tests that do on the CPU what the experts' kernels do.
    pub fn slab(&self) -> &Slab {
        &self.slab
    }

    /// For `bin/bells`: this rank is by itself, and whoever has the slab answers its kernels in place of the others. What
    /// the CPUs of the ranks tell each other comes from this one four times.
    pub fn alone(&self) -> Arc<Slab> {
        *self.stage.borrow_mut() = Stage::Alone;
        Arc::clone(&self.slab)
    }

    /// The number of the next order over the network cards.
    fn next_order(&self) -> Result<u32> {
        self.order.get().ok_or_else(|| Error::new("not all ranks can send messages"))
    }

    fn is_alone(&self) -> bool {
        matches!(*self.stage.borrow(), Stage::Alone)
    }

    /// Stamps `Control.world` with this cluster's active world size (`2`, `3`, or `4`) without host sync.
    pub(super) fn ensure_control_world(&self) {
        let want = self.topology.world.as_u32();
        if self.slab.control().ranks.load(std::sync::atomic::Ordering::Relaxed) != want {
            self.slab.control().ranks.store(want, std::sync::atomic::Ordering::Release);
        }
    }

    /// Fails unless the ranks are connected and nothing went wrong. All launches begin with this.
    /// `ring_host_load_acquire_u32(&control->fault)`.
    fn goes(&self) -> Result<()> {
        match &*self.stage.borrow() {
            Stage::Running(mesh) => Ok(mesh.is_well()?),
            Stage::Alone => Ok(self.slab.is_well()?),
            stage => Err(Error::new(format!("the ring {}", stage.name()))),
        }
    }

    /// Does one thing that all ranks do. After an error in it they no longer agree on what comes next. So the ring
    /// stops, and kernels that wait end. `quiesce_and_poison_ring`.
    fn together<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.goes()?;
        work().inspect_err(|error| {
            self.slab.note(error.0.clone());
            self.slab.stop_for(fault::SHUTDOWN);
        })
    }

    /// Lets the CPUs of all ranks exchange something.
    pub(crate) fn hosts<T>(&self, work: impl FnOnce(&mut Hosts<'_>) -> mover_common::error::Result<T>) -> Result<T> {
        match &mut *self.stage.borrow_mut() {
            Stage::Running(mesh) => Ok(mesh.hosts(work)?),
            stage => Err(Error::new(format!("the ring {}", stage.name()))),
        }
    }

    /// Opens the devices at the cables, as the map at `path` has them.
    fn open_cables(&self, path: &Path) -> Result<cables::Opened> {
        let (map, text) = Map::load(path, self.rank)?;
        for wrong in map::warnings(&text) {
            eprintln!("[ds41_sparknet] rank={} WARNING: ring map: {wrong}", self.rank);
        }
        let speeds: Vec<_> = map.devices.iter().map(|it| Speed::of(Path::new(map::SYSTEM), &it.name())).collect();
        let (lines, slow) = map::describe(&map, &speeds);
        lines.iter().for_each(|line| eprintln!("[ds41_sparknet] rank={} {line}", self.rank));
        slow.iter().for_each(|line| eprintln!("[ds41_sparknet] rank={} WARNING: {line}", self.rank));
        Ok(cables::Opened::new(&map, Arc::clone(&self.slab))?)
    }

    /// `Order::Start`: the thread that serves the kernels, and a first word from and to each rank.
    fn start(
        &self, start: impl FnOnce(Option<Cpus>) -> mover_common::error::Result<Mesh>, messages: bool, step: Option<u32>,
    ) -> Result<Answer> {
        let cpus = step.map(|step| {
            let ring = cpu::for_ring(step as usize);
            // This looks at where the thread may run, so it comes before the thread stays anywhere.
            Cpus { ring, helpers: cpu::for_helpers(step as usize, ring) }
        });
        let mut mesh = start(cpus)?;
        if let Some(step) = step {
            cpu::stay_on(step as usize)?;
        }
        mesh.greet(messages)?;
        // Greeting took number 0.
        self.order.set(messages.then_some(1));
        *self.stage.borrow_mut() = Stage::Running(mesh);
        Ok(Answer::Started)
    }
}

impl Ring for Cluster {
    fn capabilities(&self) -> CollectiveCapabilities {
        self.topology.capabilities()
    }

    fn world_size(&self) -> u8 {
        self.topology.world.as_u8()
    }

    fn rank(&self) -> u32 {
        self.rank
    }

    fn meet(&self, order: Order) -> Result<Answer> {
        // After an error it has ended: nobody tries again.
        let before = self.stage.replace(Stage::Ended);
        let (next, answer) = match (before, order) {
            (Stage::Closed, Order::Open(cards)) => match self.topology.world {
                WorldSize::Tp4 => {
                    let opened = Opened::new(self.rank, &cards, Arc::clone(&self.slab))?;
                    let offer = Box::new(*opened.offer());
                    (Stage::Opened(opened), Answer::Opened(offer))
                }
                world => {
                    let cables = self.topology.mode.uses_cables();
                    let opened = OpenedWorld::new(world, self.rank, cables, &cards, Arc::clone(&self.slab))?;
                    let offer = Box::new(*opened.offer());
                    (Stage::OpenedWorld(opened), Answer::Opened(offer))
                }
            },
            (Stage::Closed, Order::OpenCables(path)) => {
                check!(
                    self.topology.world == WorldSize::Tp4,
                    "sparknet cable ring map is TP4-only; TP2/TP3 use Order::Open"
                );
                let opened = self.open_cables(&path)?;
                let offer = Box::new(*opened.offer());
                self.cables.set(true);
                (Stage::OpenedCables(opened), Answer::OpenedCables(offer))
            }
            (Stage::Opened(mut opened), Order::Connect(offers)) => {
                let four: &[_; RANKS] =
                    offers.as_ref().try_into().map_err(|_| Error::new("the TP4 ring needs four switch offers"))?;
                let messages = opened.connect(four)?.to_vec();
                (Stage::Opened(opened), Answer::Connected { messages })
            }
            (Stage::OpenedWorld(mut opened), Order::Connect(offers)) => {
                let messages = opened.connect(offers.as_ref())?;
                (Stage::OpenedWorld(opened), Answer::Connected { messages })
            }
            (Stage::OpenedCables(mut opened), Order::ConnectCables(offers)) => {
                let messages = opened.connect(&offers)?.to_vec();
                (Stage::OpenedCables(opened), Answer::Connected { messages })
            }
            (Stage::Opened(opened), Order::Start { messages, cpu }) => {
                return self.start(|cpus| opened.start(cpus), messages, cpu);
            }
            (Stage::OpenedWorld(opened), Order::Start { messages, cpu }) => {
                return self.start(|cpus| opened.start(cpus), messages, cpu);
            }
            (Stage::OpenedCables(opened), Order::Start { messages, cpu }) => {
                return self.start(|cpus| opened.start(cpus), messages, cpu);
            }
            (before, order) => {
                return Err(Error::new(format!(
                    "order {} doesn't come here: the ring {}",
                    order.kind(),
                    before.name()
                )));
            }
        };
        *self.stage.borrow_mut() = next;
        Ok(answer)
    }

    fn orders(&self) -> Option<Early> {
        let Stage::Running(mesh) = &*self.stage.borrow() else { return None };
        self.order.get().map(|_| Early { sends: self.rank == 0, most: mesh.longest_message() })
    }

    fn pass_on(&self, order: &[u8]) -> Result<()> {
        let seq = self.next_order()?;
        let Stage::Running(mesh) = &mut *self.stage.borrow_mut() else { return Err(Error::new("no ring runs")) };
        for rank in 1..RANKS as u32 {
            mesh.sent(rank, seq.wrapping_sub(1))?;
            // The engine gives an order only when all ranks have answered the one before.
            mesh.answered(rank)?;
            mesh.send(rank, order, seq)?;
        }
        self.order.set(Some(seq.wrapping_add(1)));
        Ok(())
    }

    fn all_passed_on(&self) {
        let (Some(seq), 0, Stage::Running(mesh)) = (self.order.get(), self.rank, &mut *self.stage.borrow_mut()) else {
            return;
        };
        for rank in 1..RANKS as u32 {
            // A rank that is gone takes nothing any more, and the others still get theirs.
            let _ = mesh.sent(rank, seq.wrapping_sub(1));
        }
    }

    fn hear(&self, order: &mut Vec<u8>) -> Result<bool> {
        let seq = self.next_order()?;
        let Stage::Running(mesh) = &mut *self.stage.borrow_mut() else { return Err(Error::new("no ring runs")) };
        let came = mesh.take(0, seq, order)?;
        if came {
            self.order.set(Some(seq.wrapping_add(1)));
        }
        Ok(came)
    }

    /// `drain_gpu_for_teardown`, and then what `ClusterMesh` does when it goes away.
    fn close(&self) -> Result<()> {
        // Even without other ranks, nothing may use the slab any more.
        slab::finish_all(&self.device)?;
        if let Stage::Running(mut mesh) = replace(&mut *self.stage.borrow_mut(), Stage::Ended) {
            mesh.is_well()?;
            mesh.drain()?;
            // A rank whose bytes haven't all been taken needs the others' queue pairs still. So they all say that
            // theirs have, before anybody goes.
            mesh.hosts(|hosts| hosts.small(&[1]))?;
            mesh.close();
        }
        Ok(())
    }

    fn memory(&self) -> Result<&Memory> {
        Ok(&self.memory)
    }

    fn way(&self, values: usize) -> Result<Way> {
        self.way_for(values, false)
    }

    fn way_for(&self, values: usize, is_attn: bool) -> Result<Way> {
        check!(0 < values && values <= MOST_ROWS * HIDDEN, "a sum of {values} numbers");
        let ring_op = match self.topology.world {
            WorldSize::Tp4 => {
                if values >= SCATTER_FROM {
                    op::SCATTER_THEN_GATHER
                } else {
                    op::SUM_FLOATS
                }
            }
            _ => self.topology.select_sum_op(values, values, true, is_attn),
        };
        Ok(Way { op: ring_op, flags: self.flags()? })
    }

    fn flags(&self) -> Result<u32> {
        Ok(BALANCE | INLINE_HINT)
    }

    fn sum(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => meanwhile.map_or(Ok(()), |run| run(on)),
            WorldSize::Tp2 => self.add_up_tp2(on, values, meanwhile, self.tp2_hooks),
            WorldSize::Tp3 => self.add_up_tp3(on, values, meanwhile, false),
            WorldSize::Tp4 => self.add_up(on, values, meanwhile),
        })
    }

    fn sum_and_norm_tp2(
        &self,
        on: &Stream,
        values: &Read<'_, f32>,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<bool> {
        let count = values.len();
        let rows = count / HIDDEN;
        if self.topology.world != WorldSize::Tp2
            || rows == 0
            || rows > 8
            || !count.is_multiple_of(HIDDEN)
            || residual.len() != count
            || gamma.len() != HIDDEN
            || normed.len() != count
        {
            return Ok(false);
        }
        self.together(|| self.add_up_residual_rmsnorm_tp2(on, values, residual, gamma, normed, epsilon, meanwhile))?;
        Ok(true)
    }

    fn sum_placed_and_norm_tp2(
        &self,
        on: &Stream,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<bool> {
        let count = residual.len();
        let rows = count / HIDDEN;
        if self.topology.world != WorldSize::Tp2
            || rows == 0
            || rows > 8
            || !count.is_multiple_of(HIDDEN)
            || gamma.len() != HIDDEN
            || normed.len() != count
        {
            return Ok(false);
        }
        self.together(|| self.take_sum_residual_rmsnorm_tp2(on, residual, gamma, normed, epsilon, meanwhile))?;
        Ok(true)
    }

    fn sum_placed(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        self.together(|| {
            meanwhile.map_or(Ok(()), |run| run(on))?;
            match self.topology.world {
                WorldSize::Tp1 => return Ok(()),
                WorldSize::Tp2 => self.take_sum_tp2(on, values, halves, self.ahead.take())?,
                WorldSize::Tp3 => self.take_sum_tp3(on, values, halves, self.ahead.take())?,
                WorldSize::Tp4 => self.take_sum(on, values, halves, self.ahead.take())?,
            }
            self.takes_placed(on, Sent::Placed { halves }, values.len(), false)
        })
    }

    fn sum_two_waves(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        self.together(|| {
            meanwhile.map_or(Ok(()), |run| run(on))?;
            self.take_two_waves(on, values)?;
            self.takes_placed(on, Sent::TwoWaves, values.len(), false)
        })
    }

    fn begin_waves(&self, on: &Stream, rows: usize, halves: bool, overlaps: bool) -> Result<()> {
        self.together(|| self.begin_four_waves(on, rows, halves, overlaps))
    }

    fn sum_waves(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        self.together(|| {
            meanwhile.map_or(Ok(()), |run| run(on))?;
            self.take_four_waves(on, values)?;
            self.takes_placed(on, Sent::Waves { halves }, values.len(), false)
        })
    }

    fn sum_and_mix(&self, on: &Stream, sent: Sent, rows: Mixing<'_>) -> Result<()> {
        self.together(|| {
            self.ensure_control_world();
            let count = rows.scale.len();
            crate::decode_timing::before_wait(&self.kernels, on)?;
            self.wait_for_rows(on, count, sent)?;
            // A fused single-row wait is inseparable from the following mix.
            if !self.waits.get() {
                crate::decode_timing::mark(&self.kernels, on, usize::MAX, "roce_wait")?;
            }
            self.mix(on, sent, rows)?;
            self.takes_placed(on, sent, count * HIDDEN, false)
        })
    }

    fn wait_for_draft(&self, on: &Stream, values: usize, way: Way) -> Result<()> {
        self.together(|| {
            self.wait_for_placed(on, values, Sent::placed(way))?;
            self.takes_placed(on, Sent::placed(way), values, true)
        })
    }

    fn sum_and_mix_draft(&self, on: &Stream, way: Way, rows: DraftMixing<'_>) -> Result<()> {
        self.together(|| {
            let values = rows.drafts * rows.length * HIDDEN;
            self.mix_draft(on, Sent::placed(way), rows)?;
            self.takes_placed(on, Sent::placed(way), values, false)
        })
    }

    fn gather_rows(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => Err(Error::new("TP1 uses LocalIdentity without Cluster::gather_rows")),
            WorldSize::Tp2 => self.gather_halves_tp2(on, own, all),
            WorldSize::Tp3 => self.gather_halves_tp3(on, own, all),
            WorldSize::Tp4 => self.gather_halves(on, own, all),
        })
    }

    fn gather(&self, on: &Stream, all: &mut Write<'_, u8>) -> Result<()> {
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => Err(Error::new("TP1 uses LocalIdentity without Cluster::gather")),
            WorldSize::Tp2 => self.gather_bytes_tp2(on, None, all),
            WorldSize::Tp3 => self.gather_bytes_tp3(on, None, all, Tp3Options::default()),
            WorldSize::Tp4 => self.gather_bytes(on, None, all, 0),
        })
    }

    fn gather_from(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => Err(Error::new("TP1 uses LocalIdentity without Cluster::gather_from")),
            WorldSize::Tp2 => self.gather_bytes_tp2(on, Some(own), all),
            WorldSize::Tp3 => self.gather_bytes_tp3(on, Some(own), all, Tp3Options::default()),
            WorldSize::Tp4 => self.gather_bytes(on, Some(own), all, 0),
        })
    }

    fn gather_last_rows(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => Err(Error::new("TP1 uses LocalIdentity without Cluster::gather_last_rows")),
            WorldSize::Tp2 => self.gather_bytes_tp2(on, Some(own), all),
            WorldSize::Tp3 => self.gather_bytes_tp3(on, Some(own), all, Tp3Options::default()),
            WorldSize::Tp4 => self.gather_bytes(on, Some(own), all, self.flags_of_last_rows()),
        })
    }

    fn gather_small(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        check!(own.len() <= 8192, "{} bytes are too many for this", own.len());
        self.together(|| match self.topology.world {
            WorldSize::Tp1 => Err(Error::new("TP1 uses LocalIdentity without Cluster::gather_small")),
            WorldSize::Tp2 => self.gather_bytes_tp2(on, Some(own), all),
            WorldSize::Tp3 => self.gather_bytes_tp3(on, Some(own), all, Tp3Options::default()),
            WorldSize::Tp4 => self.gather_bytes(on, Some(own), all, 0),
        })
    }

    fn wait_placed(&self, on: &Stream, quarter: usize, next: Option<&Read<'_, u8>>) -> Result<()> {
        self.together(|| self.wait_for_halves(on, quarter, next))
    }

    fn gather_placed(&self, on: &Stream, all: &mut Write<'_, u16>) -> Result<()> {
        self.together(|| self.take_halves(on, all))
    }

    fn swap(&self, on: &Stream, from: &Read<'_, u8>, to: &mut Write<'_, u8>) -> Result<()> {
        self.together(|| self.swap_bytes(on, from, to))
    }

    fn sum_to_owners(&self, on: &Stream, values: &Read<'_, f32>, own: &mut Write<'_, u16>) -> Result<()> {
        self.together(|| self.sum_quarters(on, values, own))
    }

    fn reserve_band(&self, on: &Stream, band: Band, own: &mut Write<'_, f32>) -> Result<()> {
        self.together(|| self.reserve(on, band, own))
    }

    fn send_band(&self, on: &Stream, values: usize, at: u32) -> Result<()> {
        self.together(|| self.send_reserved(on, values, at, None))
    }

    fn sum_band(
        &self, on: &Stream, own: &Read<'_, f32>, values: usize, to: &mut Write<'_, u16>, columns: Columns,
    ) -> Result<()> {
        self.together(|| self.take_band(on, own, values, to, columns, None))
    }

    fn send_band_in(&self, on: &Stream, values: usize, at: u32, slot: usize) -> Result<()> {
        self.together(|| self.send_reserved(on, values, at, Some(slot)))
    }

    fn sum_band_in(
        &self, on: &Stream, own: &Read<'_, f32>, to: &mut Write<'_, u16>, columns: Columns, slot: usize,
    ) -> Result<()> {
        self.together(|| self.take_band(on, own, own.len(), to, columns, Some(slot)))
    }

    fn read_ahead(&self, first: &Read<'_, u8>, second: Option<&Read<'_, u8>>) -> Result<()> {
        self.ahead.first(first, second)
    }

    fn read_ahead_too(&self, third: &Read<'_, u8>) -> Result<()> {
        self.ahead.third(third)
    }

    fn read_after(&self, nanoseconds: u32) -> Result<()> {
        self.ahead.after(nanoseconds);
        Ok(())
    }

    fn wait_for_reads(&self, on: &Stream) -> Result<()> {
        self.ahead.join(on)
    }

    fn gather_host(&self, own: &[u8]) -> Result<Vec<u8>> {
        if self.is_alone() {
            Ok(own.repeat(self.topology.world.as_usize()))
        } else {
            self.hosts(|hosts| hosts.small(own))
        }
    }

    fn wait_for_all(&self, within: Duration) -> Result<()> {
        if self.is_alone() { Ok(()) } else { self.hosts(|hosts| hosts.meet(within)) }
    }

    /// `vote_bool_all_ranks`. A rank whose ring has stopped doesn't answer, and then the others stop too.
    fn vote(&self, yes: bool) -> Result<bool> {
        let said = self.gather_host(&[if yes { 1 } else { 2 }])?;
        check!(said.iter().all(|one| [1, 2].contains(one)), "the ranks voted {said:?}");
        Ok(said.iter().all(|&one| one == 1))
    }

    /// Before the ranks are connected, nothing has come over the ring that could be wrong.
    fn check(&self) -> Result<()> {
        match &*self.stage.borrow() {
            // This also asks the threads that pass things on for other ranks.
            Stage::Running(mesh) => mesh.is_well()?,
            _ => self.slab.is_well()?,
        }
        self.watch.has_begun(self.device.order(), self.slab.control().begun.load(Acquire))
    }
}
