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
use crate::layers::attention::Attention;
use crate::layers::experts::PagedResident;
use crate::layers::plan::{self, Form, TRIMS};
use crate::layers::{Layers, Rows};
use crate::memory::Pinned;
use crate::model::{HIDDEN, LAYERS, VOCABULARY};
use crate::orders::{Answer, Asked, Order, Sampling};
use crate::pack::{ExpbFile, Pack};
use crate::pass::{Part, Pass};
use crate::passes::head::{self, Head, Suspects};
use crate::passes::paged_decode::PagedDecode;
use crate::passes::{self, Passes, pause, states};
use crate::pictures::{self, Pictures};
use crate::pipe::Obey;
use crate::products::Large;
use crate::ring::Ring;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{Kind, SLOTS, Tables};
use ds41_core::slots::Candidate;
use std::mem::take;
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
    Paged(Box<PagedLoaded>),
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
    #[allow(clippy::too_many_arguments)]
    fn new_connected(
        device: Device, kernels: Rc<Kernels>, ring: Rc<dyn Ring>, store: Rc<dyn Store>, rank: u32, rows: u32,
        pages: u32, slab: u32, checks: bool, pack: &str,
    ) -> Result<Self> {
        let pack = Pack::load(&device, Path::new(pack), checks)?;
        check!(pack.rank == rank as usize, "the pack is for rank {}, and not for {rank}", pack.rank);
        let most = rows as usize;
        let weights = Weights::bind(&pack, &kernels, most)?;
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

/// Unified TP1/TP2 (and external `DS41EXPB`) paged runtime wired directly into `Mover`.
pub struct PagedLoaded {
    pub gpu: Gpu,
    pub resident: PagedResident,
    pub slots: Slots,
    pub tables: Tables,
    pub pass: Pass,
    pub rows: Rows,
    pub attention: Attention,
    pub engram: Engram,
    pub head: Head,
    decode: PagedDecode,
    first: Pinned<f32>,
}

impl PagedLoaded {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device, kernels: Rc<Kernels>, ring: Rc<dyn Ring>, store: Rc<dyn Store>, rank: u32, rows: u32,
        pages: u32, slab: u32, pack: &str,
    ) -> Result<Self> {
        let world_size = ring.world_size();
        let most = rows as usize;
        let (stream, side) = (device.stream("stream", 0, true)?, Side::new(&device)?);
        let on = On { kernels: &kernels, stream: &stream, side: &side, ring: &*ring };
        let gpu_doorbell = std::env::var("DS41_TP2_GPU_DOORBELL").ok().as_deref() != Some("0");
        let resident = PagedResident::load_auto(on, Path::new(pack), rank as usize, world_size, most, gpu_doorbell, false)?;
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        let pass = Pass::new(&device, most)?;
        let mut layer_rows = Rows::new(&device, on, resident.weights(), most)?;
        device.settle()?;
        Large::warm(on, resident.weights(), &mut layer_rows)?;
        let attention = Attention::new(&device, on, resident.weights(), most)?;
        let engram = Engram::new_for_world(&device, most, rank as usize, world_size as usize, Rc::clone(&store))?;
        let head = Head::new_for_world(&device, rank as usize, world_size as usize)?;
        let mut first = device.pinned("h_first_stream", 4 * SLOTS)?;
        first.values_mut(..)?.iter_mut().step_by(4).for_each(|weight| *weight = 1.0);
        device.settle()?;
        store.keep(slots.pages.unmapped().div_ceil(1 << 20).min(FOR_SLABS))?;
        let tables = Tables::new(pages, most);
        let gpu = Gpu { device, stream, side, ring, kernels };
        Ok(Self {
            gpu,
            resident,
            slots,
            tables,
            pass,
            rows: layer_rows,
            attention,
            engram,
            head,
            decode: PagedDecode::new(),
            first,
        })
    }

    fn world_size(&self) -> usize {
        self.gpu.ring.world_size() as usize
    }

    fn warm(&mut self) -> Result<Answer> {
        let world_size = self.world_size();
        if world_size > 1 {
            let own = [
                self.pass.most() as u64,
                self.slots.pages.count() as u64,
                self.slots.pages.slab() as u64,
                self.rows.large.chosen(),
            ];
            let bytes: Vec<u8> = own.iter().flat_map(|number| number.to_le_bytes()).collect();
            let said = self.gpu.ring.gather_host(&bytes)?;
            check!(said.len() == world_size * bytes.len(), "{} bytes from all ranks", said.len());
            for (rank, theirs) in said.chunks_exact(bytes.len()).enumerate() {
                check!(
                    theirs == bytes,
                    "rank {rank} has other room for rows and pages, or another cuBLASLt, than {own:?}"
                );
            }
            // Exchange per-layer resident capacities across ranks and clamp to exact element-wise
            // min(rank0_caps, rank1_caps, ...) so all ranks execute with identical lockstep residency.
            let local_caps = self.resident.base_caps();
            let cap_bytes: Vec<u8> = local_caps.iter().flat_map(|c| c.to_le_bytes()).collect();
            let all_caps = self.gpu.ring.gather_host(&cap_bytes)?;
            check!(all_caps.len() == world_size * cap_bytes.len(), "{} bytes of residency caps", all_caps.len());
            let mut agreed = local_caps;
            for theirs in all_caps.chunks_exact(cap_bytes.len()) {
                for (l, chunk) in theirs.chunks_exact(4).enumerate() {
                    let c = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    agreed[l] = agreed[l].min(c);
                }
            }
            if agreed != local_caps {
                self.resident.agree_lockstep_caps(&self.gpu.device, &agreed)?;
            }
            let agreed_total: u32 = agreed.iter().sum();
            let digest = agreed
                .iter()
                .fold(0xCBF2_9CE4_8422_2325u64, |h, &c| (h ^ u64::from(c)).wrapping_mul(0x100_0000_01B3));
            eprintln!(
                "[tp{world_size}_paging r{}] lockstep residency agreed: total_slots={agreed_total} avg={:.1} digest={digest:#018x}",
                self.resident.weights().rank,
                f64::from(agreed_total) / LAYERS as f64
            );
            self.engram.agree()?;
        }
        self.gpu.stream.finish()?;
        if world_size > 1 {
            self.gpu.ring.check()?;
            check!(self.gpu.ring.vote(true)?, "another rank isn't ready");
        }
        Ok(Answer::Done)
    }

    fn run_pass(&mut self, as_shown: bool, asked: &[Asked], work: &[u32], scores: bool) -> Result<Answer> {
        let world_size = self.world_size();
        let work = self.tables.follow(work)?;
        check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
        let kind = work.kind()?;
        let rows_count = work.rows();
        let (from, to) = (work.from as usize, work.to as usize);
        check!((from, to) == (0, LAYERS), "paged pass requires full 0..{LAYERS} layers, got {from}..{to}");

        let all_resident_hit = self.resident.all_resident();
        self.resident.before_pass(rows_count as u32, false, false)?;

        let Self { gpu, resident, slots, pass, rows, attention, engram, head, decode, .. } = self;
        let on = gpu.on();
        slots.save(on, &work)?;
        slots.send(on.stream, &work)?;
        pass.send(on.stream, &work, asked, slots, Vec::new(), as_shown)?;

        if PagedDecode::supports(kind, rows_count, from, to) {
            let chosen = decode.run_decode(on, resident, slots, pass, rows, attention, engram, head, &work)?;
            return reply_paged(&chosen, scores);
        }

        let after = match (kind, &work.parts[..], asked) {
            (Kind::Prompt | Kind::PromptEnd, [part], [asked]) => {
                Some((asked.prompt as usize).saturating_sub(part.from as usize + part.len()))
            }
            _ => None,
        };
        // Route paged TP1/TP2 passes through unified `Form::Many` so attention and MoE both reduce via
        // `rows.sum_and_share` (`ring.sum` / TP2 direct pair all-reduce) with zero 4-rank `sum_and_mix` assumptions.
        let plan_kind = if kind == Kind::Decode { Kind::PromptEnd } else { kind };
        let halves = plan::plan_for_world(1, plan_kind, rows_count, after)?;

        let engram_active = engram.is_present();
        if engram_active {
            engram.begin(on, take(&mut slots.fours), Form::Many, None)?;
        } else {
            slots.fours.clear();
        }

        embed_paged(on, &resident.weights().embed, pass, rows, attention)?;
        pass.send_marks(on.stream)?;

        for half in &halves {
            if let Some(before) = half.layer.checked_sub(1).map(|layer| halves[layer]) {
                if half.layer == TRIMS {
                    let weights = resident.weights();
                    let own = before.from..before.end;
                    states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, own.clone(), own.start, false)?;
                    attention.compress(on, own, Form::Many, weights, slots, pass, rows)?;
                }
                pass.leave_out(on, before.from, half.from)?;
            }

            let (number, count, kept) = (half.layer, half.rows(), half.kept());
            let parted = half.is_parted();
            {
                let weights = resident.weights();
                if engram_active && weights.layers[number].engram.is_some() {
                    engram.run(on, *half, weights, pass.images(), rows)?;
                }
                let layer = &weights.layers[number];
                let whole = layer.chooser.is_some();
                if half.starts && parted {
                    rows.start(on, &layer.attention_mix, count, whole)?;
                } else if half.starts {
                    rows.start_wide(on, &layer.attention_mix, half.from, count, whole)?;
                }
                if rows.projected && kept > 0 {
                    rows.balance(on, &layer.attention_mix, half.first - half.from, 0, kept, false)?;
                } else if !parted && kept > 0 {
                    rows.share(on, &layer.attention_mix, count, kept)?;
                }
                attention.run(on, *half, weights, slots, pass, rows)?;
                if kept == 0 {
                    continue;
                }
                if parted {
                    rows.go_on(on, &layer.forward_mix, count, true)?;
                } else {
                    rows.go_on_wide(on, &layer.forward_mix, half.first, 0, kept, true)?;
                    rows.balance(on, &layer.forward_mix, 0, half.first, kept, false)?;
                }
            }
            resident.run_layer(on, *half, pass.images(), rows, all_resident_hit)?;
            if !half.goes_on {
                rows.update(on, half.first, kept)?;
            } else {
                let next = &resident.weights().layers[number + 1];
                let whole_next = next.chooser.is_some();
                if parted {
                    rows.go_on(on, &next.attention_mix, count, whole_next)?;
                } else {
                    rows.go_on_wide(on, &next.attention_mix, 0, half.first, kept, whole_next)?;
                }
            }
        }
        // Mirror `passes/prompt.rs`: if multi-chunk prefill stops at layer 20 (`halves.len() == TRIMS`),
        // still compress all rows for layer 20's KV source before exiting.
        if halves.len() == TRIMS {
            let before = halves[TRIMS - 1];
            let weights = resident.weights();
            let own = before.from..before.end;
            states::norm(on, &weights.layers[TRIMS].attention_mix.norm, rows, own.clone(), own.start, false)?;
            attention.compress(on, own, Form::Many, weights, slots, pass, rows)?;
        }

        let last = halves.last().filter(|half| half.layer + 1 == LAYERS && half.kept() > 0);
        if let Some(last) = last {
            states::keep_last(on, last.first..last.end, rows, pass, slots, false)?;
        }
        let chooses = last.is_some() && (kind == Kind::PromptEnd || kind == Kind::Decode);
        if !chooses {
            on.side.join(on.stream)?;
            on.stream.finish()?;
            if world_size > 1 {
                on.ring.check()?;
            }
            if engram_active {
                engram.end()?;
            }
            return Ok(Answer::Tokens(Vec::new()));
        }

        let mut wanted = Vec::new();
        if kind == Kind::Decode {
            states::norm(on, &resident.weights().norm, rows, 0..rows_count, 0, false)?;
            for part in &work.parts {
                for off in 0..part.len() {
                    wanted.push((part.slot as usize, part.from + off as u32));
                }
            }
        } else {
            let mut end = 0usize;
            let mut samples = Vec::with_capacity(work.parts.len());
            for (at, (part, asked)) in work.parts.iter().zip(asked).enumerate() {
                end += part.len();
                states::norm(on, &resident.weights().norm, rows, end - 1..end, at, false)?;
                let position = part.from + part.len() as u32 - 1;
                wanted.push((part.slot as usize, position));
                samples.push((position, asked.sample));
            }
            pass.send_samples(on.stream, &samples)?;
        }

        head.choose_for_world(
            on,
            resident.weights(),
            &rows.input,
            pass,
            &slots.faults,
            wanted.len(),
            false,
            world_size,
        )?;
        on.side.join(on.stream)?;
        head.pack(on, pass, &slots.faults, wanted.len(), Suspects::None, false)?;
        head.send(on, wanted.len())?;
        on.stream.finish()?;
        if world_size > 1 {
            on.ring.check()?;
        }
        let mut own = head.sent(wanted.len())?;
        check!(own.len() == wanted.len(), "wrong number of candidates");
        for (candidate, &(slot, position)) in own.iter_mut().zip(&wanted) {
            if slots.faults.first(slot).is_some_and(|first| first <= position) {
                candidate.0 = f64::INFINITY.to_bits();
            }
        }
        let chosen = head::best_by_host_for_world(on.ring, resident.weights().rank, world_size, &own)?;
        if engram_active {
            engram.end()?;
        }
        reply_paged(&chosen, scores)
    }

    fn sample(&mut self, asked: &[Sampling]) -> Result<Answer> {
        let world_size = self.world_size();
        let count = asked.len();
        check!(0 < count && count <= SLOTS, "a token for {count} slots");
        let Self { gpu, resident, slots, pass, rows, head, first, .. } = self;
        let (on, stream) = (gpu.on(), &gpu.stream);
        stream.fill(&mut rows.streams, ..count * 4 * HIDDEN, 0)?;
        for (row, of) in asked.iter().enumerate() {
            let slot = of.slot as usize;
            let to = stream.write(&mut rows.streams, row * 4 * HIDDEN..(row * 4 + 1) * HIDDEN)?;
            stream.copy(to, stream.read(&slots.last, slot * HIDDEN..(slot + 1) * HIDDEN)?)?;
        }
        stream.put(&mut rows.weighed, 0, first, ..count * 4)?;
        pass.choose_only(count);
        let samples: Vec<_> = asked.iter().map(|of| (of.position, of.sample)).collect();
        states::norm(on, &resident.weights().norm, rows, 0..count, 0, false)?;
        pass.send_samples(stream, &samples)?;
        head.choose_for_world(on, resident.weights(), &rows.input, pass, &slots.faults, count, false, world_size)?;
        head.pack(on, pass, &slots.faults, count, Suspects::None, false)?;
        head.send(on, count)?;
        stream.finish()?;
        let wanted: Vec<_> = asked.iter().map(|of| (of.slot as usize, of.position)).collect();
        let mut own = head.sent(count)?;
        for (candidate, &(slot, position)) in own.iter_mut().zip(&wanted) {
            if slots.faults.first(slot).is_some_and(|first| first <= position) {
                candidate.0 = f64::INFINITY.to_bits();
            }
        }
        let chosen = head::best_by_host_for_world(on.ring, resident.weights().rank, world_size, &own)?;
        reply_paged(&chosen, false)
    }

    fn obey(&mut self, order: Order) -> Result<Answer> {
        let slabs = |slabs: Vec<u32>| slabs.into_iter().map(|slab| slab as usize).collect::<Vec<_>>();
        match order {
            Order::Load { .. } => return Err(Error::new("it has loaded already")),
            Order::Map { slabs: new } => {
                let mapped = self.slots.pages.map(&slabs(new), &self.gpu.stream)?;
                return Ok(if mapped { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs: old } => {
                self.gpu.stream.finish()?;
                self.slots.pages.unmap(&slabs(old))?;
            }
            Order::Warm => return self.warm(),
            Order::Run { as_shown, asked, work, .. } => return self.run_pass(as_shown, &asked, &work, false),
            Order::RunScored { as_shown, asked, work, .. } => return self.run_pass(as_shown, &asked, &work, true),
            Order::Sample { slots } => return self.sample(&slots),
            Order::Ahead { slot, from, tokens } => {
                let fours = self.slots.learn(slot as usize, from, &tokens)?;
                if self.engram.is_present() && !fours.is_empty() {
                    self.engram.ahead_fours(&fours)?;
                }
            }
            Order::Stop => {
                self.gpu.stream.finish()?;
                self.gpu.ring.close()?;
            }
            other => {
                return Err(Error::new(format!("order {} is not supported on paged TP1/TP2 runtime", other.kind())));
            }
        }
        Ok(Answer::Done)
    }
}

fn embed_paged(
    on: On<'_>, embed: &crate::memory::Fixed<u16>, pass: &Pass, rows: &mut Rows, attention: &mut Attention,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (count, program) = (pass.rows(), &kernels.core.small);
    program.embed_tokens(
        stream,
        &*kernels.two([4 * HIDDEN / 256, count], [256, 1], |shape| program.prepare_embed_tokens(shape))?,
        &*pass.read(stream, Part::Tokens)?,
        &*stream.nothing()?,
        &*stream.read(embed, ..)?,
        &mut *stream.write(&mut rows.streams, ..count * 4 * HIDDEN)?,
        &mut *stream.write(&mut rows.weighed, ..count * 4)?,
        &mut *stream.write(&mut attention.chosen, ..count)?,
        &mut *stream.write(&mut attention.candidates, ..count)?,
        VOCABULARY as u32,
    )?;
    rows.show_embedded(on, count)
}

fn reply_paged(rows: &[Candidate], scores: bool) -> Result<Answer> {
    if !scores {
        return Ok(Answer::Tokens(rows.iter().map(head::token).collect()));
    }
    check!(rows.len() <= crate::pass::FEW, "too many winners");
    let mut words = Vec::with_capacity(3 * rows.len());
    for row in rows {
        let token = match head::token(row) {
            Some(id) if (id as usize) < VOCABULARY => id,
            Some(id) => return Err(Error::new(format!("invalid token {id}"))),
            None => u32::MAX,
        };
        words.extend([token, row.0 as u32, (row.0 >> 32) as u32]);
    }
    Ok(Answer::Scored(words))
}

fn load_mover(names: Option<Names>, connect: Connect, order: Order) -> Result<Mover> {
    let Order::Load { rank, rows, pages, slab, checks, pack } = order else {
        return Err(Error::new(format!("order {} comes before the one to load", order.kind())));
    };
    let device = Device::new(names)?;
    let kernels = Rc::new(Kernels::load(&device)?);
    let most = rows as usize;
    let (ring, store) = connect(&device, &kernels, rank, most)?;
    let world_size = ring.world_size();
    let has_external = ExpbFile::discover(Path::new(&pack), rank as usize).is_some();
    if world_size <= 2 || has_external {
        let paged = PagedLoaded::new(device, kernels, ring, store, rank, rows, pages, slab, &pack)?;
        Ok(Mover::Paged(Box::new(paged)))
    } else {
        let loaded = Loaded::new_connected(device, kernels, ring, store, rank, rows, pages, slab, checks, &pack)?;
        Ok(Mover::Has(Box::new(loaded)))
    }
}

impl Obey for Mover {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        let all = match self {
            Self::Has(all) => all,
            Self::Paged(paged) => return paged.obey(order),
            Self::Waits(_) if order == Order::Stop => return Ok(Answer::Done),
            Self::Waits(with) => {
                let Some((names, connect)) = with.take() else {
                    return Err(Error::new("it could not load, and only once can it try"));
                };
                *self = load_mover(names, connect?, order)?;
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
            Self::Paged(paged) => paged.gpu.ring.meet(order),
            Self::Waits(_) => Err(Error::new(format!("order {} comes before the one to load", order.kind()))),
        }
    }
}
