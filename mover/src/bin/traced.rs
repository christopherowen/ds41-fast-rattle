//! Runs parts of the mover with the stand-ins of `tests/trace` in place of the GPU, and writes what it asked of CUDA:
//! `traced PACK OUT`. `tests/trace/compare.py` compares that with what ds41-fast asks for the same work.

use cuda_core::DeviceBuffer;
use ds41_ring::state::{BALANCE, op};
use mover::check;
use mover::device::{Device, Event, Named, Stream};
use mover::engram::fours::{Four, IMAGE};
use mover::engram::{Engram, store::Store};
use mover::error::{Error, Result};
use mover::kernels::{Kernels, On};
use mover::layers::{self, Form, plan::plan};
use mover::memory::{Buffer, Read, Write};
use mover::model::{ENGRAM_LAYERS, HIDDEN, LAYERS, PAGE, RANKS};
use mover::orders::{Asked, Branch, Cut, Sample};
use mover::pack::Pack;
use mover::pass::Pass;
use mover::ring::{DraftMixing, Meanwhile, Memory, Mixing, Ring, Sent, Then, Way};
use mover::slots::Slots;
use mover::weights::Weights;
use mover::work::{Copied, Kind, Rows, Work};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::{swap, take};
use std::path::Path;
use std::rc::Rc;

/// The other three ranks, as `hooks.hpp` has them: a call leaves its name and what it was given.
struct Told {
    recorder: Recorder,
    memory: Memory,
}

enum Given {
    At(u64),
    Number(u64),
}
use Given::{At, Number};

impl Told {
    fn new(recorder: Recorder, device: &Device) -> Result<Self> {
        let made = |name| -> Result<_> {
            let bytes = device.zeros::<u8>(name, 1 << 16)?;
            device.settle()?;
            bytes.open()
        };
        Ok(Self { recorder, memory: Memory::new(device, made("ring_control")?, made("ring_state")?)? })
    }

    fn tell(&self, on: Option<&Stream>, name: &str, given: &[Given]) -> Result<()> {
        let addresses: Vec<*const c_void> =
            given.iter().map(|each| if let At(at) = each { *at as *const c_void } else { std::ptr::null() }).collect();
        let numbers: Vec<u64> = given.iter().map(|each| if let Number(number) = each { *number } else { 0 }).collect();
        let (name, on) = (text(&format!("ring {name}")), on.map_or(0, Stream::address));
        // SAFETY: both lists have as many elements as it says, and the recorder copies what it reads.
        unsafe {
            let (on, count) = (on as *const c_void, given.len() as i32);
            (self.recorder.call)(on, name.as_ptr(), addresses.as_ptr(), numbers.as_ptr(), count)
        };
        Ok(())
    }
}

impl Ring for Told {
    fn memory(&self) -> Result<&Memory> {
        Ok(&self.memory)
    }

    fn way(&self, values: usize) -> Result<Way> {
        check!(0 < values && values <= 1024 * HIDDEN, "a sum of {values} numbers");
        let op = if values >= 16384 { op::SCATTER_THEN_GATHER } else { op::SUM_FLOATS };
        Ok(Way { op, flags: self.flags()? })
    }

    fn flags(&self) -> Result<u32> {
        // And `kRingFlagInlineHint`, which only the CPU looks at.
        Ok(BALANCE | 1 << 2)
    }

    fn gather_rows(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        let given = [At(own.cu_deviceptr()), At(all.cu_deviceptr()), Number(own.len() as u64)];
        self.tell(Some(on), "gather_bf16", &given)
    }

    fn gather_host(&self, own: &[u8]) -> Result<Vec<u8>> {
        self.tell(None, "gather_host", &[Number(own.len() as u64)])?;
        Ok(own.repeat(RANKS))
    }

    fn sum(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        self.tell(Some(on), "sum_bf16", &[At(values.cu_deviceptr()), Number(values.len() as u64)])?;
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn begin_waves(&self, on: &Stream, rows: usize, halves: bool, overlaps: bool) -> Result<()> {
        self.tell(Some(on), "wave_begin", &[Number(rows as u64), Number(halves.into()), Number(overlaps.into())])
    }

    fn sum_waves(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        let rows = values.len() / HIDDEN;
        self.tell(Some(on), "wave_sum", &[At(values.cu_deviceptr()), Number(rows as u64), Number(halves.into())])?;
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn sum_and_mix(&self, on: &Stream, sent: Sent, rows: Mixing<'_>, meanwhile: Meanwhile<'_>) -> Result<()> {
        let mut said = vec![
            At(rows.streams.cu_deviceptr()), At(rows.shares.cu_deviceptr()), At(rows.crossed.cu_deviceptr()),
            At(rows.weighed.cu_deviceptr()), At(rows.norm.cu_deviceptr()), At(rows.next.cu_deviceptr()),
            At(rows.scale.cu_deviceptr()), At(rows.input.cu_deviceptr()), At(rows.codes.cu_deviceptr()),
            At(rows.scales.cu_deviceptr()), At(rows.scratch.cu_deviceptr()),
            Number(rows.scale.len() as u64), Number(HIDDEN as u64),
        ];
        let name = match sent {
            Sent::Placed { halves } => { said.push(Number(halves.into())); "placed_sum_mix" }
            Sent::Waves { halves } => { said.push(Number(halves.into())); "wave_sum_mix" }
            Sent::TwoWaves => "two_waves_sum_mix",
        };
        self.tell(Some(on), name, &said)?;
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn wait_for_draft(&self, on: &Stream, _values: usize, _way: Way) -> Result<()> {
        self.tell(Some(on), "sum_mix_draft_wait", &[])
    }

    fn sum_and_mix_draft(&self, on: &Stream, way: Way, rows: DraftMixing<'_>) -> Result<()> {
        let address = |bytes: &DeviceBuffer<u16>| At(bytes.cu_deviceptr());
        let mut said = vec![
            address(&rows.streams), At(rows.shares.cu_deviceptr()), At(rows.crossed.cu_deviceptr()),
            At(rows.weighed.cu_deviceptr()), address(&rows.norm), Number(1),
        ];
        let (once, heads) = match &rows.then {
            Then::Half { once, next, scale, codes, scales } => {
                said.extend([address(next), At(scale.cu_deviceptr()), address(&rows.input)]);
                said.extend([At(codes.cu_deviceptr()), At(scales.cu_deviceptr()), Number(0)]);
                (*once, false)
            }
            Then::Heads { before } => {
                said.extend([Number(0), Number(0), address(&rows.input), Number(0), Number(0), address(before)]);
                (false, true)
            }
        };
        let halves = matches!(Sent::placed(way), Sent::Placed { halves: true });
        said.extend([rows.drafts * rows.length, rows.drafts, rows.length, HIDDEN].map(|number| Number(number as u64)));
        said.extend([once, !heads, heads, true, halves].map(|yes| Number(yes.into())));
        self.tell(Some(on), "sum_mix_draft", &said)
    }
}

impl Store for Told {
    fn ahead(&self, fours: &[Four]) -> Result<()> {
        self.tell(None, "engram_ahead", &[Number(fours.len() as u64)])
    }

    fn begin(&self, fours: &[Four], first: Option<usize>, beside: bool) -> Result<()> {
        let (rows, first) = (fours.len() as u64, first.map(|first| first as u64));
        self.tell(None, "engram_start", &[Number(rows), Number(first.is_some().into()), Number(first.unwrap_or(0))])?;
        self.tell(None, "engram_arm", &[Number(beside.into()), Number(1), Number(1)])
    }

    fn fetch(&self, on: &Stream, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()> {
        let given = [Number(layer as u64), Number(fours.len() as u64), At(to.cu_deviceptr())];
        self.tell(Some(on), "engram_rows", &given)
    }

    fn end(&self) -> Result<()> {
        self.tell(None, "engram_finish", &[])
    }
}

/// How many tokens the drafter guesses at once.
const DRAFTED: usize = 5;

/// As the driver of `original.cu` samples.
const ASKED: Asked = Asked {
    prompt: 0,
    sample: Sample { seed: 42, temperature: 0.6_f32.to_bits(), top_p: 0.95_f32.to_bits(), top_k: 0 },
};

/// The token at a position, as in `original.cu`.
fn token(at: u32) -> u32 {
    1000 + at % 5000
}

/// Gives out pages, as the engine would.
#[derive(Default)]
struct Pages {
    tables: BTreeMap<u32, [Vec<u32>; 4]>,
    /// Pages that came back. The lowest one goes first.
    free: BTreeSet<u32>,
    next: u32,
}

impl Pages {
    /// Rows of slots: which slot, from which position on, and how many.
    fn work(&mut self, kind: Kind, rows: &[(u32, usize, usize)]) -> Work {
        let mut parts: Vec<Rows> = Vec::new();
        for &(slot, from, count) in rows {
            let tokens: Vec<u32> = (from as u32..(from + count) as u32).map(token).collect();
            let same = self.tables.entry(slot).or_default().each_ref().map(|table| table.len() as u32);
            parts.push(Rows { slot, from: from as u32, tokens, drafts: Vec::new(), tables: Default::default(), same });
        }
        for source in 0..4 {
            // For prompts ds41-fast has the slots in a map. The last one comes first there, and those that were in it
            // when it grew are in order again.
            let grown = if kind == Kind::Decode { rows.len() } else if rows.len() > 13 { 13 } else { 0 };
            for &(slot, from, count) in rows[grown..].iter().rev().chain(&rows[..grown]) {
                self.reach(slot, source, entries(source, from + count));
            }
        }
        for part in &mut parts {
            part.tables = self.tables[&part.slot].clone();
        }
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: LAYERS as u32, parts }
    }

    /// The same, where all but the first token of each slot are drafts.
    fn drafts(&mut self, rows: &[(u32, usize, usize)]) -> Work {
        let mut work = self.work(Kind::Decode, rows);
        work.parts.iter_mut().for_each(|part| part.drafts = part.tokens.split_off(1));
        work
    }

    fn reach(&mut self, slot: u32, source: usize, entries: usize) {
        let table = &mut self.tables.entry(slot).or_default()[source];
        while table.len() < entries.div_ceil(PAGE) {
            table.push(self.free.pop_first().unwrap_or_else(|| {
                self.next += 1;
                self.next - 1
            }));
        }
    }

    /// Takes back the pages after a length. The tables on the GPU stay.
    fn cut(&mut self, slot: u32, length: usize) {
        for source in 0..4 {
            let table = &mut self.tables.entry(slot).or_default()[source];
            let gone = table.split_off(table.len().min(entries(source, length).div_ceil(PAGE)));
            let held = |page: &u32| self.tables.values().flatten().flatten().any(|other| other == page);
            let gone: Vec<u32> = gone.into_iter().filter(|page| !held(page)).collect();
            self.free.extend(gone);
        }
    }

    /// Gives branches the full pages of the slot that they come from, and a copy of the one that isn't.
    fn branch(&mut self, slot: u32, base: usize, branches: &[Branch]) -> Vec<Copied> {
        let mut copies = Vec::new();
        for one in branches {
            for source in 0..4 {
                let full = entries(source, base) / PAGE;
                let from = self.tables[&slot][source].clone();
                self.tables.entry(one.slot).or_default()[source] = from[..full].to_vec();
                self.reach(one.slot, source, entries(source, base + (one.depth + 1 + one.length) as usize));
                if let (Some(&from), Some(&to)) = (from.get(full), self.tables[&one.slot][source].get(full)) {
                    copies.push(Copied { from, to });
                }
            }
        }
        copies
    }
}

/// How many entries of a source so many tokens have.
fn entries(source: usize, tokens: usize) -> usize {
    if source == 3 { tokens } else { tokens / 2 }
}

/// How branches end: one of them wins and keeps so many of its rows, or the slot keeps so many of its own.
enum Ends {
    With(u32, u32),
    Without(u32),
}

/// All that is ported of the layers for a few rows, and the norm in front of the head. `Layers::run` has them in this
/// order too.
fn mix_layers(
    on: On<'_>, weights: &Weights, engram: &mut Engram, rows: &mut layers::Rows, length: usize,
) -> Result<()> {
    let (stream, numbers) = (on.stream, ..length * HIDDEN);
    for half in plan(Kind::PromptEnd, length, Some(0))? {
        let (number, layer) = (half.layer, &weights.layers[half.layer]);
        if half.is_compressed() {
            rows.norm(on, &layer.attention_mix.norm, 0, length)?;
        }
        if layer.engram.is_some() {
            engram.run(on, half, weights, None, rows)?;
        }
        if half.starts {
            rows.start(on, &layer.attention_mix, length, layer.chooser.is_some())?;
        }
        let Some(next) = weights.layers.get(number + 1) else {
            // Only the last row goes on from here.
            rows.share(on, &layer.attention_mix, length, 1)?;
            on.ring.sum(stream, &mut stream.write(&mut rows.output, ..HIDDEN)?, None)?;
            rows.go_on_last(on, &layer.forward_mix, length, 1)?;
            on.ring.sum(stream, &mut stream.write(&mut rows.output, ..HIDDEN)?, None)?;
            rows.update(on, length - 1, 1)?;
            return rows.norm(on, &weights.norm, length - 1, 1);
        };
        on.ring.sum(stream, &mut stream.write(&mut rows.output, numbers)?, None)?;
        rows.share(on, &layer.attention_mix, length, length)?;
        rows.go_on(on, &layer.forward_mix, length, true)?;
        on.ring.begin_waves(stream, length, true, false)?;
        on.ring.sum_waves(stream, &mut stream.write(&mut rows.output, numbers)?, true, None)?;
        rows.share(on, &layer.forward_mix, length, length)?;
        if half.goes_on {
            rows.go_on(on, &next.attention_mix, length, next.chooser.is_some())?;
        } else {
            rows.update(on, 0, length)?;
        }
    }
    Ok(())
}

/// What the Engram does in a prompt's pass, or in a piece of one. More rows need the product of cuBLASLt.
fn look_up(
    on: On<'_>, weights: &Weights, engram: &mut Engram, rows: &mut layers::Rows, slots: &mut Slots, work: &Work,
    images: Option<&Buffer<u8>>,
) -> Result<()> {
    let halves = plan(work.kind()?, work.rows(), (work.parts.len() == 1).then_some(0))?;
    if work.from == 0 {
        engram.begin(on, take(&mut slots.fours), halves[0].form, None)?;
    }
    for layer in ENGRAM_LAYERS.into_iter().filter(|&layer| (work.from..work.to).contains(&(layer as u32))) {
        engram.run(on, halves[layer], weights, images, rows)?;
    }
    Ok(())
}

/// The Engram of a decode pass, and its sums that mix the streams too, in the graphs that it is cut into. An Engram
/// adds to the streams before its layer, so the end of the layer before is another kernel. If not `whole`, this is only
/// the Engram, and there are no graphs.
fn mix_decode(
    on: On<'_>, weights: &Weights, engram: &mut Engram, rows: &mut layers::Rows, slots: &mut Slots, whole: bool,
) -> Result<()> {
    let count = slots.fours.len();
    let (sent, halves) = (Sent::Placed { halves: count > 1 }, plan(Kind::Decode, count, None)?);
    engram.begin(on, take(&mut slots.fours), Form::Few, None)?;
    for part in [0..1, 1..14, 14..LAYERS] {
        engram.bring(on, part.start, weights)?;
        if !whole {
            if part.start > 0 {
                engram.run(on, halves[part.start], weights, None, rows)?;
            }
            continue;
        }
        let graph = on.stream.capture(|| {
            if part.start > 0 {
                engram.run(on, halves[part.start], weights, None, rows)?;
            }
            for number in part.clone() {
                rows.sum_and_go_on(on, &weights.layers[number].forward_mix, count, sent, None)?;
                if number + 1 < part.end {
                    rows.sum_and_go_on(on, &weights.layers[number + 1].attention_mix, count, sent, None)?;
                }
            }
            // The last sum of a graph isn't mixed by this kernel, but the streams change places all the same.
            rows.turn();
            Ok(())
        })?;
        on.stream.run(&graph)?;
    }
    Ok(())
}

/// The sums of the drafter that mix its streams, but for the last one, in a graph with the stream that finds the mixes
/// meanwhile. Whoever ports the drafter takes this out.
fn mix_drafts(
    on: On<'_>, aux: &Stream, [start, done]: [&Event; 2], weights: &Weights, rows: &mut layers::Rows, drafts: usize,
) -> Result<()> {
    let (On { stream, ring, .. }, count) = (on, drafts * DRAFTED);
    let layers = &weights.draft.layers;
    let mut mixes = layers.iter().flat_map(|layer| [&layer.attention_mix, &layer.forward_mix]).skip(1);
    let graph = stream.capture(|| {
        let way = ring.way(count * HIDDEN)?;
        for number in 0..2 * layers.len() {
            stream.record(start)?;
            aux.wait_for(start)?;
            aux.record(done)?;
            ring.wait_for_draft(stream, count * HIDDEN, way)?;
            stream.wait_for(done)?;
            let Some(mix) = mixes.next() else {
                break;
            };
            let mixing = DraftMixing {
                streams: stream.read(&rows.streams, ..count * 4 * HIDDEN)?,
                shares: stream.read(&rows.shares, ..count * 4)?,
                crossed: stream.read(&rows.crossed, ..count * 16)?,
                weighed: stream.read(&rows.next_weighed, ..count * 4)?,
                norm: stream.read(&mix.norm, ..)?,
                input: stream.write(&mut rows.input, ..count * HIDDEN)?,
                then: Then::Half {
                    once: number == 0,
                    next: stream.write(&mut rows.next, ..count * 4 * HIDDEN)?,
                    scale: stream.write(&mut rows.scale, ..count)?,
                    codes: stream.write(&mut rows.codes, ..count * HIDDEN)?,
                    scales: stream.write(&mut rows.scales, ..count * HIDDEN / 32)?,
                },
                drafts,
                length: DRAFTED,
            };
            ring.sum_and_mix_draft(stream, way, mixing)?;
            swap(&mut rows.streams, &mut rows.next);
            swap(&mut rows.weighed, &mut rows.next_weighed);
        }
        swap(&mut rows.streams, &mut rows.next);
        swap(&mut rows.weighed, &mut rows.next_weighed);
        Ok(())
    })?;
    stream.run(&graph)
}

/// What the stand-in for the driver has beside the driver's own functions: `tests/trace/recorder.hpp`.
#[derive(Clone, Copy)]
struct Recorder {
    phase: unsafe extern "C" fn(*const c_char),
    name: unsafe extern "C" fn(*const c_void, *const c_char),
    name_stream: unsafe extern "C" fn(*const c_void, *const c_char),
    name_event: unsafe extern "C" fn(*const c_void, *const c_char),
    call: Call,
    write: unsafe extern "C" fn(*const c_char),
}

type Call = unsafe extern "C" fn(*const c_void, *const c_char, *const *const c_void, *const u64, i32);

impl Recorder {
    fn find() -> Result<Self> {
        // SAFETY: loading the driver runs nothing but its own start.
        let driver = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW) };
        check!(!driver.is_null(), "there is no libcuda.so.1");
        let find = |name: &CStr| {
            // SAFETY: the library is open, and stays so.
            let found = unsafe { libc::dlsym(driver, name.as_ptr()) };
            check!(!found.is_null(), "this is a real driver, and not the stand-in of tests/trace");
            Ok(found)
        };
        // SAFETY: `recorder.hpp` declares these functions with these arguments.
        unsafe {
            Ok(Self {
                phase: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char)>(find(c"trace_phase")?),
                name: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name")?,
                ),
                name_stream: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name_stream")?,
                ),
                name_event: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_name_event")?,
                ),
                call: std::mem::transmute::<*mut c_void, Call>(find(c"trace_call")?),
                write: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char)>(find(c"trace_write")?),
            })
        }
    }

    fn phase(self, name: &str) {
        let name = text(name);
        // SAFETY: the text lives until the call has ended, and the recorder keeps a copy.
        unsafe { (self.phase)(name.as_ptr()) };
    }

    fn named(self, what: Named, name: &str) {
        // The first tensor has the same address, and the recorder keeps the first name that it hears.
        if name == "pack" {
            return;
        }
        // The recorder keeps the address of the name.
        let name = text(name).into_raw();
        // SAFETY: the recorder looks the address up and doesn't follow it. The name is never freed.
        unsafe {
            match what {
                Named::Bytes(at) => (self.name)(at as *const c_void, name),
                Named::Stream(at) => (self.name_stream)(at as *const c_void, name),
                Named::Event(at) => (self.name_event)(at as *const c_void, name),
            }
        }
    }

    fn write(self, path: &str) {
        let path = text(path);
        // SAFETY: the text lives until the call has ended.
        unsafe { (self.write)(path.as_ptr()) };
    }
}

fn text(text: &str) -> CString {
    CString::new(text).expect("names have no zeros")
}

fn run(recorder: Recorder, pack: &str) -> Result<()> {
    let device = Device::new(Some(Rc::new(move |what, name| recorder.named(what, name))))?;
    let kernels = Kernels::load(&device)?;
    recorder.phase("load");
    let pack = Pack::load(&device, Path::new(pack), false)?;
    let weights = Weights::bind(&pack, &kernels)?;

    recorder.phase("start");
    let stream = device.stream("stream", 0, true)?;
    // As many pages as `kv_pool_layout` gives for 20,971,520 tokens and 64 slots.
    let mut slots = Slots::new(&device, 819_456, 2048)?;
    check!(slots.pages.map(&[0, 1, 2, 3], &stream)?, "no memory for the first slabs");
    let mut pass = Pass::new(&device, 16384)?;
    let mut streams = layers::Rows::new(&device, 16384)?;
    let out = device.event("ev_fwd_out")?;
    let aux = device.stream("s_aux", -5, false)?;
    let (mixing, mixed) = (device.event("ev_dspark_mhc_start")?, device.event("ev_dspark_mhc_done")?);
    let ring = Rc::new(Told::new(recorder, &device)?);
    let mut engram = Engram::new(&device, 16384, pack.rank, ring.clone())?;
    device.settle()?;

    let on = On { kernels: &kernels, stream: &stream, ring: &*ring };
    let mut pages = Pages::default();
    // Of the longer prompts only what they do to their slots is here.
    for (slot, length) in [(0, 12), (1, 100), (2, 600), (3, 1000), (4, 1500), (5, 2000), (6, 5000), (7, 9000),
        (8, 16384), (9, 40000)]
    {
        recorder.phase(&format!("prefill_{length}"));
        slots.reset(&stream, slot as usize)?;
        for from in (0..length).step_by(16384) {
            let count = (length - from).min(16384);
            let work = pages.work(Kind::PromptEnd, &[(slot, from, count)]);
            slots.send(&stream, &work)?;
            if length <= 1500 {
                pass.send(&stream, &work, &[ASKED], None)?;
                if length == 100 {
                    engram.begin(on, take(&mut slots.fours), Form::Many, None)?;
                    mix_layers(on, &weights, &mut engram, &mut streams, length)?;
                }
            }
            if length != 100 && length <= 2000 {
                look_up(on, &weights, &mut engram, &mut streams, &mut slots, &work, None)?;
            }
            if length <= 1500 {
                pass.send_samples(&stream, &[(length as u32 - 1, ASKED.sample)])?;
            }
            stream.finish()?;
            if length <= 2000 {
                engram.end()?;
            }
        }
    }
    recorder.phase("prefill_3x300");
    (10..13).try_for_each(|slot| slots.reset(&stream, slot))?;
    let work = pages.work(Kind::PromptEnd, &[(10, 0, 300), (11, 0, 300), (12, 0, 300)]);
    slots.send(&stream, &work)?;
    pass.send(&stream, &work, &[ASKED; 3], None)?;
    look_up(on, &weights, &mut engram, &mut streams, &mut slots, &work, None)?;
    pass.send_samples(&stream, &[(299, ASKED.sample); 3])?;
    stream.finish()?;
    engram.end()?;
    recorder.phase("prefill_24x64");
    for slot in 10..34 {
        slots.reset(&stream, slot)?;
        pages.cut(slot as u32, 0);
    }
    let work = pages.work(Kind::PromptEnd, &(10..34).map(|slot| (slot, 0, 64)).collect::<Vec<_>>());
    slots.send(&stream, &work)?;
    look_up(on, &weights, &mut engram, &mut streams, &mut slots, &work, None)?;
    stream.finish()?;
    engram.end()?;
    recorder.phase("prefill_sliced");
    slots.reset(&stream, 9)?;
    pages.cut(9, 0);
    let mut work = pages.work(Kind::PromptEnd, &[(9, 0, 9000)]);
    for (from, to) in [(0, 5), (5, 12), (12, 40)] {
        (work.from, work.to) = (from, to);
        slots.send(&stream, &work)?;
        work.parts[0].same = work.parts[0].tables.each_ref().map(|table| table.len() as u32);
        stream.finish()?;
    }

    for again in ["", "_again"] {
        for (name, kept, rows) in [
            ("decode_1", 1, &[(0, 1)][..]),
            ("decode_4", 1, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            ("draft_1", 0, &[(9, 1)]),
            ("verify_1", 3, &[(9, 6)]),
            ("draft_4", 0, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            ("verify_4", 6, &[(0, 6), (1, 6), (2, 6), (3, 6)]),
            ("draft_1_deep", 0, &[(9, 1)]),
            ("verify_1_deep", 8, &[(9, 8)]),
        ] {
            recorder.phase(&format!("{name}{again}"));
            let whole = again.is_empty() && !name.ends_with("deep");
            if name.starts_with("draft") {
                if whole {
                    mix_drafts(on, &aux, [&mixing, &mixed], &weights, &mut streams, rows.len())?;
                }
                engram.early.read_layer_0(on, &weights, pack.rank)?;
                device.settle()?;
                continue;
            }
            let from = |slot: u32| slots.length(slot as usize) as usize;
            let rows: Vec<_> = rows.iter().map(|&(slot, count)| (slot, from(slot), count)).collect();
            let work = pages.drafts(&rows);
            slots.save(on, &work)?;
            slots.send(&stream, &work)?;
            if whole {
                pass.send(&stream, &work, &vec![ASKED; rows.len()], None)?;
            }
            let is_decode = name.starts_with("decode");
            mix_decode(on, &weights, &mut engram, &mut streams, &mut slots, whole && is_decode)?;
            if is_decode {
                stream.finish()?;
                continue;
            }
            stream.record(&out)?;
            device.reach(&out)?;
            for (slot, from, _) in rows {
                let length = from + kept;
                slots.cut(on, &Cut { slot, length: length as u32, rows: kept as u32 })?;
                pages.cut(slot, length);
            }
        }
    }
    let wide = [2, 3, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192];
    let wide = wide.map(|count| (format!("decode_{count}_rows"), count));
    let drafts = [2, 8, 16, 32].map(|count| (format!("draft_{count}"), 0));
    let more = ["greedy", "logits", "grammar"].map(|name| (format!("decode_{name}"), 6));
    for (name, count) in wide.into_iter().chain(drafts).chain(more) {
        recorder.phase(&name);
        if count == 0 {
            engram.early.read_layer_0(on, &weights, pack.rank)?;
            device.settle()?;
            continue;
        }
        let of = |slot: usize| (slot as u32, slots.length(slot) as usize, (count - slot * 6).min(6));
        let work = pages.work(Kind::Decode, &(0..count.div_ceil(6)).map(of).collect::<Vec<_>>());
        slots.send(&stream, &work)?;
        // A pass with grammars goes by way of the kernels for prompts there, and here like the others.
        if name != "decode_grammar" {
            mix_decode(on, &weights, &mut engram, &mut streams, &mut slots, false)?;
        }
        if count > 64 || name == "decode_grammar" {
            stream.finish()?;
        } else {
            stream.record(&out)?;
            device.reach(&out)?;
        }
    }

    // Six rows of slot 9, and branches in slots 40 and 41 after so many drafts, with so many tokens.
    type Parts<'a> = (&'a mut Slots, &'a mut Pages, &'a mut Pass, &'a mut Engram, &'a mut layers::Rows);
    let branch = |(slots, pages, pass, engram, streams): Parts<'_>, given: &[(u32, u32)], ends| -> Result<()> {
        let base = slots.length(9);
        let branches: Vec<_> =
            (40..).zip(given).map(|(slot, &(depth, length))| Branch { slot, depth, length }).collect();
        let copies = pages.branch(9, base as usize, &branches);
        let mut rows = vec![(9, base as usize, 6)];
        rows.extend(branches.iter().map(|one| (one.slot, (base + one.depth + 1) as usize, one.length as usize)));
        let mut work = pages.drafts(&rows);
        work.copies = copies;
        work.parts[1..].iter_mut().for_each(|part| part.same = [0; 4]);
        slots.split(&stream, 9, base, branches.clone())?;
        slots.save(on, &work)?;
        slots.send(&stream, &work)?;
        pass.send(&stream, &work, &vec![ASKED; rows.len()], slots.branched.as_ref())?;
        mix_decode(on, &weights, engram, streams, slots, false)?;
        stream.record(&out)?;
        device.reach(&out)?;
        match ends {
            Ends::With(slot, kept) => {
                slots.join(on, 9, Some(slot), kept)?;
            }
            Ends::Without(rows) => {
                slots.join(on, 9, None, 0)?;
                slots.cut(on, &Cut { slot: 9, length: base + rows, rows })?;
            }
        }
        pages.cut(9, slots.length(9) as usize);
        branches.iter().for_each(|one| pages.cut(one.slot, 0));
        Ok(())
    };
    recorder.phase("fork");
    let parts = (&mut slots, &mut pages, &mut pass, &mut engram, &mut streams);
    branch(parts, &[(1, 1), (2, 1)], Ends::With(40, 1))?;

    recorder.phase("checkpoint");
    let length = slots.length(9);
    slots.keep(&stream, 9, length, 1)?;
    recorder.phase("restore");
    slots.restore(&stream, 9, length, 1)?;

    // A request that shares 4,096 tokens with slot 9. Its pages come with its first pass.
    recorder.phase("resume");
    slots.reset(&stream, 8)?;
    pages.cut(8, 0);
    for source in 0..4 {
        let shared = entries(source, 4096) / PAGE;
        pages.tables.get_mut(&8).expect("it has run")[source] = pages.tables[&9][source][..shared].to_vec();
    }
    slots.replay(&stream, 8, 4096 - 256, 4096)?;
    let mut work = pages.work(Kind::PromptEnd, &[(8, 4096 - 256, 256 + 40)]);
    work.parts[0].same = [0; 4];
    slots.learn(8, 4096 - 256 - 3, &(4096 - 256 - 3..4096).map(token).collect::<Vec<_>>())?;
    slots.send(&stream, &work)?;
    look_up(on, &weights, &mut engram, &mut streams, &mut slots, &work, None)?;
    for source in 0..4 {
        slots.hide(&stream, source)?;
        slots.show(&stream, source)?;
    }
    stream.finish()?;
    engram.end()?;
    recorder.phase("image");
    slots.reset(&stream, 7)?;
    pages.cut(7, 0);
    let mut work = pages.work(Kind::PromptEnd, &[(7, 0, 1200)]);
    work.parts[0].tokens[100..500].fill(IMAGE);
    slots.send(&stream, &work)?;
    let marks = device.zeros("d_vis_row_mask", 1200)?;
    device.settle()?;
    look_up(on, &weights, &mut engram, &mut streams, &mut slots, &work, Some(&marks))?;
    stream.finish()?;
    engram.end()?;

    for (name, branches, ends) in [
        ("fork_deep", [(1, 3), (2, 1)].as_slice(), Ends::With(40, 2)),
        ("fork_whole", &[(0, 3), (4, 1)], Ends::With(40, 3)),
        ("fork_second", &[(1, 1), (3, 1)], Ends::With(41, 1)),
        ("fork_nothing", &[(2, 2)], Ends::Without(2)),
    ] {
        recorder.phase(name);
        branch((&mut slots, &mut pages, &mut pass, &mut engram, &mut streams), branches, ends)?;
    }
    recorder.phase("end");
    stream.finish()
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let done = match arguments.as_slice() {
        [pack, out] => Recorder::find().and_then(|recorder| {
            let done = run(recorder, pack);
            recorder.write(out);
            done
        }),
        _ => Err(Error::new("traced PACK OUT")),
    };
    if let Err(error) = done {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
