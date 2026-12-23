//! Runs parts of the mover with the stand-ins of `tests/trace` in place of the GPU, and writes what it asked of CUDA:
//! `traced PACK OUT`. `tests/trace/compare.py` compares that with what ds41-fast asks for the same work.

use cuda_core::DeviceBuffer;
use ds41_ring::state::{BALANCE, op};
use mover::check;
use mover::device::{Device, Event, Named, Stream};
use mover::error::{Error, Result};
use mover::kernels::{Kernels, On};
use mover::layers::{self, plan::plan};
use mover::memory::Write;
use mover::model::{HIDDEN, LAYERS, PAGE};
use mover::orders::{Asked, Branch, Sample};
use mover::pack::Pack;
use mover::pass::{Branched, Pass};
use mover::ring::{DraftMixing, Meanwhile, Memory, Mixing, Ring, Sent, Then, Way};
use mover::slots::Slots;
use mover::weights::Weights;
use mover::work::{Kind, Rows, Work};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::swap;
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
            (self.recorder.call)(on as *const c_void, name.as_ptr(), addresses.as_ptr(), numbers.as_ptr(), given.len() as i32)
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

/// How many tokens the drafter guesses at once.
const DRAFTED: usize = 5;

/// As the driver of `original.cu` samples.
const ASKED: Asked = Asked {
    prompt: 0,
    sample: Sample { seed: 42, temperature: 0.6_f32.to_bits(), top_p: 0.95_f32.to_bits(), top_k: 0 },
};

/// Gives out pages, as the engine would.
#[derive(Default)]
struct Pages {
    tables: BTreeMap<u32, [Vec<u32>; 4]>,
    next: u32,
}

impl Pages {
    /// Rows of slots: which slot, from which position on, and how many. The tokens are those of `original.cu`.
    fn work(&mut self, kind: Kind, rows: &[(u32, usize, usize)]) -> Work {
        let mut parts: Vec<Rows> = Vec::new();
        for &(slot, from, count) in rows {
            let mut tokens: Vec<u32> = (from..from + count).map(|at| 1000 + at as u32 % 5000).collect();
            let drafts = if kind == Kind::Decode { tokens.split_off(1) } else { Vec::new() };
            let same = self.tables.entry(slot).or_default().each_ref().map(|table| table.len() as u32);
            parts.push(Rows { slot, from: from as u32, tokens, drafts, tables: Default::default(), same });
        }
        for source in 0..4 {
            for &(slot, from, count) in rows.iter().rev() {
                let entries = if source == 3 { from + count } else { (from + count).div_ceil(2) };
                let table = &mut self.tables.get_mut(&slot).expect("it was made above")[source];
                while table.len() < entries.div_ceil(PAGE) {
                    table.push(self.next);
                    self.next += 1;
                }
            }
        }
        for part in &mut parts {
            part.tables = self.tables[&part.slot].clone();
        }
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: LAYERS as u32, parts }
    }
}

/// All that is ported of the layers for a few rows, and the norm in front of the head. `Layers::run` has them in this
/// order too.
fn mix_layers(on: On<'_>, weights: &Weights, rows: &mut layers::Rows, length: usize) -> Result<()> {
    let (stream, numbers) = (on.stream, ..length * HIDDEN);
    for half in plan(Kind::PromptEnd, length, Some(0))? {
        let (number, layer) = (half.layer, &weights.layers[half.layer]);
        if half.is_compressed() {
            rows.norm(on, &layer.attention_mix.norm, 0, length)?;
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

/// The sums of a decode pass that mix the streams too, in the graphs that it is cut into. An Engram adds to the streams
/// before its layer, so the end of the layer before is another kernel.
fn mix_decode(on: On<'_>, weights: &Weights, rows: &mut layers::Rows, count: usize) -> Result<()> {
    let sent = Sent::Placed { halves: count > 1 };
    for part in [0..1, 1..14, 14..LAYERS] {
        let graph = on.stream.capture(|| {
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
    let ring = Told::new(recorder, &device)?;
    device.settle()?;

    let on = On { kernels: &kernels, stream: &stream, ring: &ring };
    let mut pages = Pages::default();
    for (slot, length) in [(0, 12), (1, 100), (2, 600), (3, 1000), (4, 1500)] {
        recorder.phase(&format!("prefill_{length}"));
        let work = pages.work(Kind::PromptEnd, &[(slot, 0, length)]);
        slots.send(&stream, &work)?;
        pass.send(&stream, &work, &[ASKED], None)?;
        if length == 100 {
            mix_layers(on, &weights, &mut streams, length)?;
        }
        pass.send_samples(&stream, &[(length as u32 - 1, ASKED.sample)])?;
        stream.finish()?;
    }
    // These phases of `original.cu` aren't here, but they take pages.
    for (slot, from, count) in
        [(5, 0, 2000), (6, 0, 5000), (7, 0, 9000), (8, 0, 16384), (9, 0, 16384), (9, 16384, 16384), (9, 32768, 7232)]
    {
        pages.work(Kind::Prompt, &[(slot, from, count)]);
    }
    recorder.phase("prefill_3x300");
    let work = pages.work(Kind::PromptEnd, &[(10, 0, 300), (11, 0, 300), (12, 0, 300)]);
    slots.send(&stream, &work)?;
    pass.send(&stream, &work, &[ASKED; 3], None)?;
    pass.send_samples(&stream, &[(299, ASKED.sample); 3])?;
    stream.finish()?;

    let branches = vec![Branch { slot: 40, depth: 1, length: 1 }, Branch { slot: 41, depth: 2, length: 1 }];
    let branched = Branched { slot: 9, base: 9058, branches };
    for (name, rows) in [
        ("decode_1", &[(0, 12, 1)][..]),
        ("decode_4", &[(0, 13, 1), (1, 100, 1), (2, 600, 1), (3, 1000, 1)]),
        ("verify_1", &[(9, 9000, 6)]),
        ("verify_4", &[(0, 14, 6), (1, 101, 6), (2, 601, 6), (3, 1001, 6)]),
        ("fork", &[(9, 9058, 6), (40, 9060, 1), (41, 9061, 1)]),
    ] {
        let count = rows.len();
        recorder.phase(name);
        let work = pages.work(Kind::Decode, rows);
        pass.send(&stream, &work, &vec![ASKED; rows.len()], (name == "fork").then_some(&branched))?;
        if name.starts_with("decode") {
            mix_decode(on, &weights, &mut streams, count)?;
            stream.finish()?;
            recorder.phase(&name.replace("decode", "draft"));
            mix_drafts(on, &aux, [&mixing, &mixed], &weights, &mut streams, count)?;
            device.settle()?;
        } else {
            stream.record(&out)?;
            device.reach(&out)?;
        }
    }

    recorder.phase("checkpoint");
    slots.keep(&stream, 9, 100, 1)?;
    recorder.phase("restore");
    slots.restore(&stream, 9, 100, 1)?;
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
