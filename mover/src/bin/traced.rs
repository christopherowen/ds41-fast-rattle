//! Runs parts of the mover with the stand-ins of `tests/trace` in place of the GPU, and writes what it asked of CUDA:
//! `traced PACK OUT`. `tests/trace/compare.py` compares that with what ds41-fast asks for the same work. `DS41_RANK`
//! says which rank this is, as for ds41-fast.
//!
//! With `TRACE_DIGESTS` it also copies the rows after each layer, as the program `digests` does. With
//! `TRACE_PROMPTS=4,48` it only runs prompts of these lengths, as `first.py ask` of `tests/digests` sends them.
//!
//! With a folder in `TRACE_RING`, it has the real ring. Then four of these run at the same time, one for each rank.
//! With a map in `DS41_SPARKNET_MAP` that is a ring of cables.
//!
//! With `STAGE_RUN RUNS SEED` after these it compares the mover with `stage` instead: see `parts/stage.rs`.

use cuda_core::DeviceBuffer;
use ds41_ring::state::{BALANCE, op};
use mover::cards;
use mover::check;
use mover::cluster::Cluster;
use mover::device::{Device, Named, Stream};
use mover::digests::Shows;
use mover::engram::fours::{Four, IMAGE};
use mover::engram::store::Store;
use mover::error::{Error, Result, leave_out_what_is_missing};
use mover::kernels::{Kernels, On};
use mover::kinds::LEAST_FREE;
use mover::memory::{Read, Write};
use mover::model::{HIDDEN, LAYERS, PAGE, RANKS};
use mover::mover::{Connect, Mover};
use mover::orders::{Answer, Asked, Branch, Cut, Drafting, MASK, Order, Sample, Sampling};
use mover::pictures::{PATCH, Size};
use mover::pipe::Obey;
use mover::ring::{Band, Columns, DraftMixing, Meanwhile, Memory, Mixing, Ring, Sent, Then, Way};
use mover::work::{Copied, Kind, Rows, Tables, Work};
use mover_ring::link::Cards;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

#[path = "parts/stage.rs"]
mod stage;

/// The other three ranks, as `hooks.hpp` has them: a call leaves its name and what it was given.
struct Told {
    recorder: Recorder,
    rank: u32,
    memory: Memory,
}

#[derive(Clone, Copy)]
enum Given {
    At(u64),
    Number(u64),
}
use Given::{At, Number};

impl Told {
    fn new(recorder: Recorder, rank: u32, device: &Device) -> Result<Self> {
        let made = |name| -> Result<_> {
            let bytes = device.zeros::<u8>(name, 1 << 16)?;
            device.settle()?;
            bytes.open()
        };
        Ok(Self { recorder, rank, memory: Memory::new(device, made("ring_control")?, made("ring_state")?)? })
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

    /// Runs what is for meanwhile, after a line that says that a sum is on its way. The next one stands for the kernels
    /// that wait for it.
    fn until_taken(&self, on: &Stream, meanwhile: Meanwhile<'_>) -> Result<()> {
        let Some(run) = meanwhile else { return Ok(()) };
        run(on)?;
        self.tell(Some(on), "sum_end", &[])
    }
}

/// Where the rows of the second of two chunks go, or 0 for a chunk alone.
fn second_chunk(to: &Write<'_, u16>, columns: Columns) -> Given {
    match columns.split * columns.row {
        0 => Number(0),
        numbers => At(to.cu_deviceptr() + 2 * numbers as u64),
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
        self.until_taken(on, meanwhile)
    }

    fn sum_placed(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        let said = [At(values.cu_deviceptr()), Number(values.len() as u64), Number(halves.into())];
        self.tell(Some(on), "placed_sum", &said)?;
        self.until_taken(on, meanwhile)
    }

    fn sum_two_waves(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        let rows = values.len() / HIDDEN;
        self.tell(Some(on), "two_waves_sum", &[At(values.cu_deviceptr()), Number(rows as u64)])?;
        self.until_taken(on, meanwhile)
    }

    fn begin_waves(&self, on: &Stream, rows: usize, halves: bool, overlaps: bool) -> Result<()> {
        self.tell(Some(on), "wave_begin", &[Number(rows as u64), Number(halves.into()), Number(overlaps.into())])
    }

    fn sum_waves(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        let rows = values.len() / HIDDEN;
        self.tell(Some(on), "wave_sum", &[At(values.cu_deviceptr()), Number(rows as u64), Number(halves.into())])?;
        self.until_taken(on, meanwhile)
    }

    fn sum_and_mix(&self, on: &Stream, sent: Sent, rows: Mixing<'_>) -> Result<()> {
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
        self.tell(Some(on), name, &said)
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

    fn gather_rows(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        check!(all.len() == 4 * own.len(), "quarters of {} numbers for {}", own.len(), all.len());
        let said = [At(own.cu_deviceptr()), At(all.cu_deviceptr()), Number(own.len() as u64)];
        self.tell(Some(on), "gather_bf16", &said)
    }

    fn gather(&self, on: &Stream, all: &mut Write<'_, u8>) -> Result<()> {
        check!(all.len().is_multiple_of(4), "quarters of {} bytes", all.len());
        let (at, each) = (all.cu_deviceptr(), all.len() as u64 / 4);
        self.tell(Some(on), "gather", &[At(at + self.rank as u64 * each), At(at), Number(each)])
    }

    fn gather_from(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        check!(all.len() == 4 * own.len(), "quarters of {} bytes for {}", own.len(), all.len());
        let said = [At(own.cu_deviceptr()), At(all.cu_deviceptr()), Number(own.len() as u64)];
        self.tell(Some(on), "gather", &said)
    }

    fn sum_to_owners(&self, on: &Stream, values: &Read<'_, f32>, own: &mut Write<'_, u16>) -> Result<()> {
        let said = [At(values.cu_deviceptr()), At(own.cu_deviceptr()), Number(values.len() as u64)];
        self.tell(Some(on), "sum_scatter", &said)
    }

    fn reserve_band(&self, on: &Stream, band: Band, own: &mut Write<'_, f32>) -> Result<()> {
        check!(own.len() == band.values, "{} own values of a band of {}", own.len(), band.values);
        let [at, ranks] = [band.at, band.ranks].map(|number| Number(number.into()));
        let [values, empty, empties] = [band.values, band.empty, band.empties].map(|number| Number(number as u64));
        let said = [at, values, empty, empties, At(own.cu_deviceptr()), ranks, Number(band.ahead)];
        self.tell(Some(on), "w2_reserve", &said)
    }

    fn send_band(&self, on: &Stream, values: usize, at: u32) -> Result<()> {
        self.tell(Some(on), "w2_send", &[Number(values as u64), Number(at.into())])
    }

    fn sum_band(
        &self, on: &Stream, own: &Read<'_, f32>, values: usize, to: &mut Write<'_, u16>, columns: Columns,
    ) -> Result<()> {
        check!(own.len() == values, "{} own values of a band of {values}", own.len());
        let mut said = vec![At(own.cu_deviceptr()), At(to.cu_deviceptr()), second_chunk(to, columns)];
        let numbers = [values, columns.row, columns.count, columns.from, columns.split, columns.lag as usize];
        said.extend(numbers.map(|number| Number(number as u64)));
        self.tell(Some(on), "w2_sum", &said)
    }

    fn send_band_in(&self, on: &Stream, values: usize, at: u32, slot: usize) -> Result<()> {
        self.tell(Some(on), "w2_send_band", &[Number(values as u64), Number(at.into()), Number(slot as u64)])
    }

    fn sum_band_in(
        &self, on: &Stream, own: &Read<'_, f32>, to: &mut Write<'_, u16>, columns: Columns, slot: usize,
    ) -> Result<()> {
        let mut said = vec![At(own.cu_deviceptr()), At(to.cu_deviceptr()), second_chunk(to, columns)];
        let numbers = [own.len(), columns.row, columns.count, columns.from, columns.split, slot];
        said.extend(numbers.map(|number| Number(number as u64)));
        self.tell(Some(on), "w2_sum_band", &said)
    }

    fn gather_small(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        check!(own.len() <= 8192 && all.len() == 4 * own.len(), "{} bytes for {}", own.len(), all.len());
        let said = [At(own.cu_deviceptr()), At(all.cu_deviceptr()), Number(own.len() as u64)];
        self.tell(Some(on), "gather_small", &said)
    }

    fn wait_placed(&self, on: &Stream, quarter: usize, next: Option<&Read<'_, u8>>) -> Result<()> {
        let (at, bytes) = next.map_or((0, 0), |next| (next.cu_deviceptr(), next.len()));
        self.tell(Some(on), "placed_gather_wait", &[Number(quarter as u64), At(at), Number(bytes as u64)])
    }

    fn gather_placed(&self, on: &Stream, all: &mut Write<'_, u16>) -> Result<()> {
        let said = [At(all.cu_deviceptr()), Number(all.len() as u64 / 4)];
        self.tell(Some(on), "placed_gather", &said)
    }

    fn swap(&self, on: &Stream, from: &Read<'_, u8>, to: &mut Write<'_, u8>) -> Result<()> {
        check!(from.len() == to.len() && from.len().is_multiple_of(4), "{} bytes for {}", from.len(), to.len());
        let said = [At(from.cu_deviceptr()), At(to.cu_deviceptr()), Number(from.len() as u64 / 4)];
        self.tell(Some(on), "swap", &said)
    }

    fn read_ahead(&self, first: &Read<'_, u8>, second: Option<&Read<'_, u8>>) -> Result<()> {
        let (at, bytes) = second.map_or((0, 0), |second| (second.cu_deviceptr(), second.len()));
        let said = [At(first.cu_deviceptr()), Number(first.len() as u64), At(at), Number(bytes as u64)];
        self.tell(None, "prefetch_next", &said)
    }

    fn read_ahead_too(&self, third: &Read<'_, u8>) -> Result<()> {
        let bytes = Number(third.len() as u64);
        self.tell(None, "prefetch_next_third", &[At(third.cu_deviceptr()), Number(1), bytes, bytes])
    }

    fn read_after(&self, nanoseconds: u32) -> Result<()> {
        self.tell(None, "prefetch_after", &[Number(nanoseconds.into())])
    }

    fn wait_for_reads(&self, on: &Stream) -> Result<()> {
        self.tell(Some(on), "prefetch_after_join", &[])
    }

    fn gather_host(&self, own: &[u8]) -> Result<Vec<u8>> {
        self.tell(None, "gather_host", &[Number(own.len() as u64)])?;
        Ok(own.repeat(4))
    }

    fn wait_for_all(&self, _: Duration) -> Result<()> {
        self.tell(None, "wait_for_all", &[])
    }

    fn vote(&self, yes: bool) -> Result<bool> {
        self.tell(None, "vote", &[Number(yes.into())])?;
        Ok(yes)
    }

    fn check(&self) -> Result<()> {
        self.tell(None, "check", &[])
    }
}

impl Store for Told {
    /// It keeps nothing. The driver of the original doesn't make its store either.
    fn keep(&self, _: u64) -> Result<()> {
        Ok(())
    }

    /// Nor does it compare tables.
    fn agree(&self) -> Result<()> {
        Ok(())
    }

    fn ahead(&self, fours: &[Four]) -> Result<()> {
        self.tell(None, "engram_ahead", &[Number(fours.len() as u64)])
    }

    fn begin(&self, fours: &[Four], first: Option<usize>, beside: bool) -> Result<()> {
        let (rows, first) = (fours.len() as u64, first.map(|first| first as u64));
        self.tell(None, "engram_start", &[Number(rows), Number(first.is_some().into()), Number(first.unwrap_or(0))])?;
        self.tell(None, "engram_arm", &[Number(beside.into()), Number(1), Number(1)])
    }

    fn fetch(&self, on: On<'_>, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()> {
        let given = [Number(layer as u64), Number(fours.len() as u64), At(to.cu_deviceptr())];
        self.tell(Some(on.stream), "engram_rows", &given)
    }

    fn end(&self) -> Result<()> {
        self.tell(None, "engram_finish", &[])
    }
}

/// As the driver of `original.cu` samples.
const SAMPLE: Sample = Sample { seed: 42, temperature: 0.6_f32.to_bits(), top_p: 0.95_f32.to_bits(), top_k: 0 };
const GREEDY: Sample = Sample { seed: 0, temperature: 0, top_p: 0, top_k: 0 };
/// As many pages as `kv_pool_layout` gives for 20,971,520 tokens and 64 slots, and those of a slab.
const PAGES: u32 = 819_456;
const SLAB: u32 = 2048;
/// The most rows of a pass.
const ROWS: usize = 16384;

/// The token at a position, as in `original.cu`.
fn token(at: u32) -> u32 {
    1000 + at % 5000
}

/// The engine, for the work that `original.cu` does. It gives the mover real orders, gives out the pages, and knows how
/// long each slot is.
struct Engine {
    recorder: Recorder,
    mover: Box<dyn Obey>,
    tables: BTreeMap<u32, [Vec<u32>; 4]>,
    /// The tables that each slot had in its last pass, as all ranks know them.
    known: Tables,
    /// Pages that came back. The lowest one goes first.
    free: BTreeSet<u32>,
    next: u32,
    lengths: BTreeMap<u32, usize>,
    /// Where the text of a slot has the token 129264, as if the model had written it: slots and positions.
    written: BTreeSet<(u32, u32)>,
    /// Whether the rows that get a token have masks now, and whether some of them have none.
    masked: bool,
    but_some: bool,
    /// Whether an order that leaves the masks as they are comes between them and the pass.
    between: bool,
}

/// How branches end: one of them wins and keeps so many of its rows, or the slot keeps so many of its own.
enum Ends {
    With(u32, u32),
    Without(u32),
}

impl Engine {
    fn new(recorder: Recorder, mover: Box<dyn Obey>) -> Self {
        let (tables, free, lengths, written) = Default::default();
        let known = Tables::new(PAGES, ROWS);
        Self { recorder, mover, tables, known, free, next: 0, lengths, written, masked: false, but_some: false, between: false }
    }

    /// The token of a slot at a position.
    fn token(&self, slot: u32, at: u32) -> u32 {
        if self.written.contains(&(slot, at)) { IMAGE } else { token(at) }
    }

    /// From now on these slots have the token 129264 at these positions.
    fn wrote(&mut self, slots: &[u32], positions: &[u32]) {
        self.written = slots.iter().flat_map(|&slot| positions.iter().map(move |&at| (slot, at))).collect();
    }

    fn phase(&self, name: &str) {
        self.recorder.phase(name);
    }

    fn order(&mut self, order: Order) -> Result<Answer> {
        let answer = self.mover.obey(order)?;
        check!(answer != Answer::Full, "no memory");
        Ok(answer)
    }

    /// An order that has to be refused with these words before it starts any work. Another error isn't the refusal, and
    /// ends the program.
    fn refused(&mut self, order: Order, why: &str) -> Result<()> {
        match self.order(order) {
            Err(error) if error.to_string().contains(why) => Ok(()),
            Err(error) => Err(error),
            Ok(answer) => Err(Error::new(format!("{answer:?}, and it had to be refused: {why}"))),
        }
    }

    fn length(&self, slot: u32) -> usize {
        self.lengths.get(&slot).copied().unwrap_or(0)
    }

    /// Rows of slots: which slot, from which position on, and how many.
    fn work(&mut self, kind: Kind, rows: &[(u32, usize, usize)]) -> Work {
        // For prompts ds41-fast has the slots in a `std::unordered_map`. The last one comes first there, but right
        // before one with the same hash. Those that were in it when it grew are in order again.
        let (grown, hashes) = match rows.len() {
            count if kind == Kind::Decode => (count, 1),
            0..=13 => (0, 13),
            _ => (13, 29),
        };
        let mut order: Vec<_> = rows[..grown].to_vec();
        for (after, &row) in rows[grown..].iter().enumerate() {
            let same = order[..after].iter().position(|other| other.0 % hashes == row.0 % hashes);
            order.insert(same.unwrap_or(0), row);
        }
        for source in 0..4 {
            for &(slot, from, count) in &order {
                self.reach(slot, source, entries(source, from + count));
            }
        }
        let parts = rows.iter().map(|&(slot, from, count)| Rows {
            slot,
            from: from as u32,
            tokens: (from as u32..(from + count) as u32).map(|at| self.token(slot, at)).collect(),
            drafts: Vec::new(),
            tables: self.tables[&slot].clone(),
            same: [0; 4],
        });
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: LAYERS as u32, parts: parts.collect() }
    }

    /// The same, where all but the first token of each slot are drafts.
    fn drafts(&mut self, rows: &[(u32, usize, usize)]) -> Work {
        let mut work = self.work(Kind::Decode, rows);
        work.parts.iter_mut().for_each(|part| part.drafts = part.tokens.split_off(1));
        work
    }

    /// A pass. `prompt` is how long the whole prompt of each part is, or 0.
    fn run(&mut self, work: &Work, prompt: usize, sample: Sample) -> Result<Answer> {
        self.run_as(work, prompt, sample, false)
    }

    fn run_as(&mut self, work: &Work, prompt: usize, sample: Sample, as_shown: bool) -> Result<Answer> {
        let words = self.known.write(work);
        self.known.follow(&words)?;
        self.mask(match work.kind()? {
            Kind::Decode => work.rows(),
            Kind::PromptEnd if work.to as usize == LAYERS => work.parts.len(),
            Kind::Prompt | Kind::PromptEnd => 0,
        })?;
        for part in &work.parts {
            self.lengths.insert(part.slot, part.from as usize + part.len());
        }
        let asked = vec![Asked { prompt: prompt as u32, sample }; work.parts.len()];
        let answer = self.order(Order::Run { as_many: false, as_shown, asked, work: words })?;
        Ok(answer)
    }

    /// Masks for the next pass or choice, in which so many rows get a token. As in `original.cu`, but that has all zeros
    /// for the rows without one.
    fn mask(&mut self, rows: usize) -> Result<()> {
        if !self.masked || rows == 0 {
            return Ok(());
        }
        let rows: Vec<u32> = (0..rows as u32).filter(|row| !self.but_some || row % 3 != 1).collect();
        let of = |&row: &u32| (0..MASK as u32).map(move |at| (row * MASK as u32 + at).wrapping_mul(2_654_435_761));
        let words = rows.iter().flat_map(of).collect();
        self.order(Order::Mask { rows, words })?;
        if self.between {
            self.order(Order::Experts)?;
        }
        Ok(())
    }

    fn reset(&mut self, slots: &[u32]) -> Result<()> {
        for &slot in slots {
            self.order(Order::Reset { slots: vec![slot] })?;
            self.go_back(slot, 0);
        }
        Ok(())
    }

    /// A whole prompt, in chunks.
    fn prompt(&mut self, slot: u32, length: usize) -> Result<()> {
        self.chunks(slot, length, ROWS)
    }

    /// A prompt in chunks of so many rows.
    fn chunks(&mut self, slot: u32, length: usize, most: usize) -> Result<()> {
        self.reset(&[slot])?;
        for from in (0..length).step_by(most) {
            let count = (length - from).min(most);
            let kind = if from + count == length { Kind::PromptEnd } else { Kind::Prompt };
            let work = self.work(kind, &[(slot, from, count)]);
            self.run(&work, length, SAMPLE)?;
        }
        Ok(())
    }

    /// One chunk of a prompt that has `after` more tokens behind it. It may run as if it had a picture.
    fn chunk(&mut self, slot: u32, rows: usize, after: usize, as_shown: bool) -> Result<()> {
        self.reset(&[slot])?;
        let work = self.work(if after == 0 { Kind::PromptEnd } else { Kind::Prompt }, &[(slot, 0, rows)]);
        self.run_as(&work, rows + after, SAMPLE, as_shown)?;
        Ok(())
    }

    /// A prompt in chunks of `most` rows, with a picture from `first` on.
    fn picture(&mut self, slot: u32, rows: usize, first: usize, size: Size, most: usize) -> Result<()> {
        self.reset(&[slot])?;
        let patches = (0..size.patches() * PATCH).map(|at| ((at % 1000) as f32).to_bits()).collect();
        self.order(Order::Look { number: 1, size, patches })?;
        self.order(Order::Place { slot, from: first as u32, number: 1 })?;
        for from in (0..rows).step_by(most) {
            let count = (rows - from).min(most);
            let kind = if from + count == rows { Kind::PromptEnd } else { Kind::Prompt };
            let mut work = self.work(kind, &[(slot, from, count)]);
            for (at, token) in (from..).zip(&mut work.parts[0].tokens) {
                if (first..first + size.rows()).contains(&at) {
                    *token = IMAGE;
                }
            }
            self.run(&work, rows, SAMPLE)?;
        }
        self.order(Order::Drop { numbers: vec![1] })?;
        Ok(())
    }

    /// One rank has no memory for a picture. Then all say so, none keeps it, and the next one finds nothing in its way.
    fn picture_without_memory(&mut self, rank: u32, size: Size) -> Result<()> {
        let look = || Order::Look { number: 1, size, patches: vec![0; size.patches() * PATCH] };
        if rank == 2 {
            self.recorder.fail_next("cuMemAlloc_v2");
        }
        let answer = self.mover.obey(look())?;
        check!(answer == Answer::Full, "{answer:?}, and rank 2 has no memory for a picture");
        self.order(look())?;
        self.order(Order::Drop { numbers: vec![1] })?;
        Ok(())
    }

    /// What `first.py ask` of `tests/digests` sends: prompts of these lengths, each one twice, and each time with the
    /// token that comes after it.
    fn ask(&mut self, lengths: &str) -> Result<()> {
        for (slot, text) in (0..).zip(lengths.split(',').flat_map(|text| [text; 2])) {
            let length: usize = text.parse().map_err(|_| Error::new("TRACE_PROMPTS=LENGTH,LENGTH..."))?;
            let again = if slot % 2 == 1 { "_again" } else { "" };
            self.phase(&format!("prefill_{length}{again}"));
            self.reset(&[slot])?;
            let mut work = self.work(Kind::PromptEnd, &[(slot, 0, length)]);
            let mut value = length as u64;
            for token in &mut work.parts[0].tokens {
                value = (value * 1103515245 + 12345) % (1 << 31);
                *token = 1000 + ((value >> 8) % 100000) as u32;
            }
            let next = match self.run(&work, length, SAMPLE)? {
                Answer::Tokens(tokens) => tokens.last().copied().flatten().unwrap_or(0),
                _ => 0,
            };
            self.phase(&format!("decode_after_{length}{again}"));
            let mut work = self.work(Kind::Decode, &[(slot, length, 1)]);
            work.parts[0].tokens = vec![next];
            self.run(&work, 0, SAMPLE)?;
        }
        Ok(())
    }

    /// A request that shares 4,096 tokens with another slot. Its pages come with its first pass.
    fn resume(&mut self, slot: u32, of: u32) -> Result<()> {
        self.reset(&[slot])?;
        let shared = self.tables[&of].clone();
        for (source, (table, pages)) in self.tables.entry(slot).or_default().iter_mut().zip(shared).enumerate() {
            *table = pages[..entries(source, 4096) / PAGE].to_vec();
        }
        self.order(Order::Replay { slot, from: 4096 - 256, kept: 4096 })?;
        // The Engram needs the last ones before the rows that run.
        let tokens = (4096 - 256 - 3..4096).map(|at| self.token(slot, at)).collect();
        self.order(Order::Ahead { slot, from: 4096 - 256 - 3, tokens })?;
        let work = self.work(Kind::PromptEnd, &[(slot, 4096 - 256, 256 + 40)]);
        self.run(&work, 4096 + 40, SAMPLE)?;
        Ok(())
    }

    /// Several short prompts in one pass.
    fn prompts(&mut self, slots: &[u32], length: usize) -> Result<()> {
        self.reset(slots)?;
        let work = self.work(Kind::PromptEnd, &slots.iter().map(|&slot| (slot, 0, length)).collect::<Vec<_>>());
        self.run(&work, length, SAMPLE)?;
        Ok(())
    }

    /// A long prompt stops between two layers, and its request is cancelled before it has ended. In ds41-fast the pass
    /// itself fails then, so there is nothing to compare, but that each order is taken or refused.
    fn given_up(&mut self) -> Result<()> {
        self.phase("given_up");
        self.reset(&[9])?;
        let mut work = self.work(Kind::Prompt, &[(9, 0, 9000)]);
        (work.from, work.to) = (0, 5);
        self.run(&work, ROWS, SAMPLE)?;
        // Another slot goes on, and is cut, and the chunk isn't touched.
        let other = self.length(8);
        let beside = self.work(Kind::Decode, &[(8, other, 1)]);
        self.run(&beside, 0, SAMPLE)?;
        // Only rank 0 reads them, and all ranks answer.
        let experts = self.order(Order::Experts)?;
        check!(matches!(&experts, Answer::Experts(of) if of.len() == 12), "{experts:?} for the experts of one row");
        self.order(Order::Cut { slots: vec![Cut { slot: 8, length: other as u32 + 1, rows: 1 }] })?;
        (work.from, work.to) = (5, 12);
        self.run(&work, ROWS, SAMPLE)?;
        self.order(Order::Cut { slots: vec![Cut { slot: 9, length: 0, rows: 0 }] })?;
        self.go_back(9, 0);
        self.prompt(3, 1000)?;
        (work.from, work.to) = (12, 40);
        // Another error isn't the refusal, and has to end the program.
        match self.run(&work, ROWS, SAMPLE) {
            Err(error) if error.to_string().contains("no pass has stopped before layer 12") => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(Error::new("a chunk goes on that was given up")),
        }
    }

    /// Masks for a row that gets no token. Each order after one is refused, and `masked.py` looks that nothing has run.
    fn mask_too_far(&mut self) -> Result<()> {
        self.prompts(&[10], 100)?;
        self.phase("masks_too_far");
        let position = self.length(10);
        // Only the last pass of a prompt gives a token, and only if it runs all layers.
        for (kind, slot, from, count, to, row) in [
            (Kind::Prompt, 9, 0, 300, LAYERS, 0),
            (Kind::PromptEnd, 11, 0, 300, 5, 0),
            (Kind::PromptEnd, 12, 0, 300, LAYERS, 1),
            (Kind::Decode, 10, position, 1, LAYERS, 1),
        ] {
            let mut work = self.work(kind, &[(slot, from, count)]);
            work.to = to as u32;
            let words = self.known.write(&work);
            self.known.follow(&words)?;
            self.order(Order::Mask { rows: vec![row], words: vec![u32::MAX; MASK] })?;
            let asked = vec![Asked { prompt: (from + count) as u32, sample: SAMPLE }];
            let run = Order::Run { as_many: false, as_shown: false, asked, work: words };
            self.refused(run, &format!("a mask for row {row}, and only {row} rows get a token"))?;
        }
        self.order(Order::Mask { rows: vec![0, 1], words: vec![u32::MAX; 2 * MASK] })?;
        let slots = vec![Sampling { slot: 10, position: position as u32 - 1, sample: SAMPLE }];
        self.refused(Order::Sample { slots }, "a mask for row 1, and only 1 rows get a token")
    }

    /// A pass over so many rows, up to six for each slot.
    fn wide(&mut self, count: usize, sample: Sample) -> Result<()> {
        let of = |slot: usize| (slot as u32, self.length(slot as u32), (count - slot * 6).min(6));
        let rows: Vec<_> = (0..count.div_ceil(6)).map(of).collect();
        let work = self.work(Kind::Decode, &rows);
        self.run(&work, 0, sample)?;
        Ok(())
    }

    /// The drafter guesses so many tokens for each of the slots.
    fn draft(&mut self, slots: &[u32], count: u32) -> Result<()> {
        self.draft_uneven(slots, count, &vec![count; slots.len()])
    }

    /// The same if some slots have asked for fewer.
    fn draft_uneven(&mut self, slots: &[u32], count: u32, own: &[u32]) -> Result<()> {
        let of = |(&slot, &depth): (&u32, &u32)| Drafting {
            slot, token: 1000, position: self.length(slot) as u32, depth, sample: SAMPLE,
        };
        let slots = slots.iter().zip(own).map(of).collect();
        self.order(Order::Draft { count, slots })?;
        Ok(())
    }

    /// Checks so many drafts for each slot, and so many of these stay.
    fn verify(&mut self, slots: &[u32], drafts: usize, kept: usize) -> Result<()> {
        let rows: Vec<_> = slots.iter().map(|&slot| (slot, self.length(slot), drafts + 1)).collect();
        let work = self.drafts(&rows);
        self.run(&work, 0, SAMPLE)?;
        let cut = |&(slot, from, _): &(u32, usize, usize)| Cut {
            slot, length: (from + kept + 1) as u32, rows: kept as u32 + 1,
        };
        self.order(Order::Cut { slots: rows.iter().map(cut).collect() })?;
        rows.into_iter().for_each(|(slot, from, _)| self.go_back(slot, from + kept + 1));
        Ok(())
    }

    /// Six rows of slot 9, and branches in slots 40 and 41 after so many drafts, with so many tokens.
    fn branch(&mut self, given: &[(u32, u32)], ends: Ends) -> Result<()> {
        let base = self.length(9);
        let branches: Vec<_> =
            (40..).zip(given).map(|(slot, &(depth, length))| Branch { slot, depth, length }).collect();
        let mut copies = Vec::new();
        let mut rows = vec![(9, base, 6)];
        for one in &branches {
            // It has the full pages of the slot, and a copy of the one that isn't.
            for source in 0..4 {
                let full = entries(source, base) / PAGE;
                let from = self.tables[&9][source].clone();
                self.tables.entry(one.slot).or_default()[source] = from[..full].to_vec();
                self.reach(one.slot, source, entries(source, base + (one.depth + 1 + one.length) as usize));
                if let (Some(&from), Some(&to)) = (from.get(full), self.tables[&one.slot][source].get(full)) {
                    copies.push(Copied { from, to });
                }
            }
            rows.push((one.slot, base + one.depth as usize + 1, one.length as usize));
        }
        let mut work = self.drafts(&rows);
        work.copies = copies;
        self.order(Order::Branch { slot: 9, base: base as u32, branches: branches.clone() })?;
        self.run(&work, 0, SAMPLE)?;
        let length = match ends {
            Ends::With(slot, kept) => {
                self.order(Order::Join { slot: 9, winner: Some(slot), kept })?;
                base + (given[slot as usize - 40].0 + 1 + kept) as usize
            }
            Ends::Without(rows) => {
                self.order(Order::Join { slot: 9, winner: None, kept: 0 })?;
                let length = base as u32 + rows;
                self.order(Order::Cut { slots: vec![Cut { slot: 9, length, rows }] })?;
                length as usize
            }
        };
        self.go_back(9, length);
        branches.iter().for_each(|one| self.go_back(one.slot, 0));
        Ok(())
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

    /// A slot has only so many tokens left. Its pages after these are free, unless another slot has them too.
    fn go_back(&mut self, slot: u32, length: usize) {
        self.lengths.insert(slot, length);
        for source in 0..4 {
            let table = &mut self.tables.entry(slot).or_default()[source];
            let gone = table.split_off(table.len().min(entries(source, length).div_ceil(PAGE)));
            let held = |page: &u32| self.tables.values().flatten().flatten().any(|other| other == page);
            let gone: Vec<u32> = gone.into_iter().filter(|page| !held(page)).collect();
            self.free.extend(gone);
        }
    }
}

/// How many entries of a source so many tokens have.
fn entries(source: usize, tokens: usize) -> usize {
    if source == 3 { tokens } else { tokens / 2 }
}

/// What the stand-in for the driver has beside the driver's own functions: `tests/trace/recorder.hpp`.
#[derive(Clone, Copy)]
struct Recorder {
    phase: unsafe extern "C" fn(*const c_char),
    name: unsafe extern "C" fn(*const c_void, *const c_char),
    name_stream: unsafe extern "C" fn(*const c_void, *const c_char),
    name_event: unsafe extern "C" fn(*const c_void, *const c_char),
    fail_next: unsafe extern "C" fn(*const c_char),
    line: unsafe extern "C" fn(*const c_void, *const c_char),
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
                fail_next: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char)>(
                    find(c"trace_fail_next")?,
                ),
                line: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, *const c_char)>(
                    find(c"trace_line")?,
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

    /// The next call of this name fails as if there were no memory.
    fn fail_next(self, call: &str) {
        let call = text(call);
        // SAFETY: the text lives until the call has ended, and the recorder keeps a copy.
        unsafe { (self.fail_next)(call.as_ptr()) };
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

    fn line(self, line: &str) {
        let line = text(line);
        // SAFETY: the text lives until the call has ended, and there is no stream.
        unsafe { (self.line)(std::ptr::null(), line.as_ptr()) };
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

/// The real ring, connected with those of three other processes like this one.
fn real(device: &Device, kernels: &Rc<Kernels>, rank: u32, folder: &Path) -> Result<Cluster> {
    let ring = Cluster::new(device, kernels, rank)?;
    let names = ["rocep1s0f0", "roceP2p1s0f0"].map(String::from);
    let map = std::env::var_os("DS41_SPARKNET_MAP").filter(|map| !map.is_empty());
    let open = map.map_or(cards::Order::Open(Cards { gid: 3, names }), |map| cards::Order::OpenCables(map.into()));
    let own = ring.meet(open)?;
    check!(matches!(own, cards::Answer::Opened(_) | cards::Answer::OpenedCables(_)), "the ring has no addresses");
    let told = through(folder, rank, "offer", &own.words())?;
    ring.meet(cards::Order::read(34, &told)?)?;
    // The engine lets nobody start before all are connected. A card gives up soon if the other end isn't there.
    through(folder, rank, "connected", &[])?;
    ring.meet(cards::Order::Start { messages: true, cpu: None })?;
    Ok(ring)
}

/// Exchanges words with three other processes like this one, by files. It returns those of all ranks, in their order.
fn through(folder: &Path, rank: u32, what: &str, own: &[u32]) -> Result<Vec<u32>> {
    let failed = |error: std::io::Error| Error::new(format!("{}: {error}", folder.display()));
    let bytes: Vec<u8> = own.iter().flat_map(|word| word.to_le_bytes()).collect();
    let (whole, part) = (|rank| folder.join(format!("{what}.{rank}")), folder.join(format!("{what}.{rank}.part")));
    std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, whole(rank))).map_err(failed)?;
    let (mut all, start) = (Vec::new(), Instant::now());
    for rank in 0..4 {
        while !whole(rank).exists() {
            check!(start.elapsed().as_secs() < 300, "rank {rank} says nothing");
            std::thread::sleep(Duration::from_millis(5));
        }
        let bytes = std::fs::read(whole(rank)).map_err(failed)?;
        all.extend(bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))));
    }
    Ok(all)
}

fn run(recorder: Recorder, pack: &str) -> Result<()> {
    leave_out_what_is_missing();
    let names = Rc::new(move |what, name: &str| recorder.named(what, name));
    let folder = std::env::var("TRACE_RING").ok().filter(|folder| !folder.is_empty()).map(PathBuf::from);
    let rank = std::env::var("DS41_RANK").ok().and_then(|rank| rank.parse().ok()).unwrap_or(0);
    let others = folder.clone();
    let has_others = others.is_some();
    let connect = Box::new(
        move |device: &Device, kernels: &Rc<Kernels>, rank: u32, _: usize| -> Result<(Rc<dyn Ring>, Rc<dyn Store>)> {
            recorder.phase("start");
            let told = Rc::new(Told::new(recorder, rank, device)?);
            match folder {
                Some(folder) => Ok((Rc::new(real(device, kernels, rank, &folder)?), told)),
                None => Ok((told.clone(), told)),
            }
        },
    );
    let mover = Mover::new(Some(names), Ok(Connect { world: RANKS as u8, keep: Some(LEAST_FREE), now: connect }));
    let shows = std::env::var("TRACE_DIGESTS").is_ok_and(|text| !text.is_empty());
    let mover: Box<dyn Obey> = if shows { Box::new(Shows(mover)) } else { Box::new(mover) };
    let mut all = Engine::new(recorder, mover);
    all.phase("load");
    all.order(Order::Load { rank, rows: ROWS as u32, pages: PAGES, slab: SLAB, checks: false, pack: pack.into() })?;
    all.order(Order::Map { slabs: (0..8).collect() })?;
    if let Some(folder) = others {
        // The engine gives no further order before all ranks have loaded. The CPUs exchange something in the next one,
        // and no rank waits longer than 10 s for another one there.
        through(&folder, rank, "loaded", &[])?;
    }
    all.phase("warm");
    all.order(Order::Warm)?;

    if std::env::var_os("MORE").is_some_and(|more| !more.is_empty()) {
        return more(&mut all);
    }

    if let Ok(lengths) = std::env::var("TRACE_PROMPTS") {
        all.ask(&lengths)?;
        all.phase("stop");
        all.order(Order::Stop)?;
        return Ok(());
    }
    for (slot, length) in (0..).zip([12, 100, 600, 1000, 1500, 2000, 5000, 9000, 16384, 40000]) {
        all.phase(&format!("prefill_{length}"));
        all.prompt(slot, length)?;
    }
    all.phase("prefill_3x300");
    all.prompts(&[10, 11, 12], 300)?;
    all.phase("prefill_24x64");
    all.prompts(&(10..34).collect::<Vec<_>>(), 64)?;
    all.phase("prefill_sliced");
    all.reset(&[9])?;
    let mut work = all.work(Kind::PromptEnd, &[(9, 0, 9000)]);
    for (from, to) in [(0, 5), (5, 12), (12, 40)] {
        (work.from, work.to) = (from, to);
        all.run(&work, 9000, SAMPLE)?;
        if to < LAYERS as u32 {
            // ds41-fast asks here whether something else is to run, and `original.cu` says so in the trace.
            all.recorder.line(&format!("yield {to}"));
        }
    }

    for again in ["", "_again"] {
        let named = |name| format!("{name}{again}");
        all.phase(&named("decode_1"));
        let rows = [(0, all.length(0), 1)];
        let work = all.work(Kind::Decode, &rows);
        all.run(&work, 0, SAMPLE)?;
        all.phase(&named("decode_4"));
        let rows = [0, 1, 2, 3].map(|slot| (slot, all.length(slot), 1));
        let work = all.work(Kind::Decode, &rows);
        all.run(&work, 0, SAMPLE)?;
        all.phase(&named("draft_1"));
        all.draft(&[9], 5)?;
        all.phase(&named("verify_1"));
        all.verify(&[9], 5, 2)?;
        all.phase(&named("draft_4"));
        all.draft(&[0, 1, 2, 3], 5)?;
        all.phase(&named("verify_4"));
        all.verify(&[0, 1, 2, 3], 5, 5)?;
        all.phase(&named("draft_1_deep"));
        all.draft(&[9], 7)?;
        all.phase(&named("verify_1_deep"));
        all.verify(&[9], 7, 7)?;
    }
    for count in [2, 3, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192] {
        all.phase(&format!("decode_{count}_rows"));
        all.wide(count, SAMPLE)?;
    }
    for count in [2, 8, 16, 32] {
        all.phase(&format!("draft_{count}"));
        all.draft(&(0..count).collect::<Vec<_>>(), 5)?;
    }
    all.phase("decode_greedy");
    all.wide(6, GREEDY)?;
    // Here ds41-fast also keeps the logits. There is no order for that yet.
    all.phase("decode_logits");
    all.wide(6, SAMPLE)?;

    all.phase("fork");
    all.branch(&[(1, 1), (2, 1)], Ends::With(40, 1))?;
    let length = all.length(9) as u32;
    all.phase("checkpoint");
    all.order(Order::Keep { slot: 9, length, number: 1 })?;
    all.phase("restore");
    all.order(Order::Restore { slot: 9, length, number: 1 })?;
    all.phase("sample");
    all.order(Order::Sample { slots: vec![Sampling { slot: 9, position: length - 1, sample: SAMPLE }] })?;

    all.phase("resume");
    all.resume(8, 9)?;
    all.phase("image");
    let size = |high, wide| Size { high, wide };
    all.picture(7, 1200, 100, size(5, 592), ROWS)?;

    for (name, branches, ends) in [
        ("fork_deep", [(1, 3), (2, 1)].as_slice(), Ends::With(40, 2)),
        ("fork_whole", &[(0, 3), (4, 1)], Ends::With(40, 3)),
        ("fork_second", &[(1, 1), (3, 1)], Ends::With(41, 1)),
        ("fork_nothing", &[(2, 2)], Ends::Without(2)),
    ] {
        all.phase(name);
        all.branch(branches, ends)?;
    }
    all.phase("prefill_3000");
    all.prompt(50, 3000)?;
    all.phase("prefill_13001");
    all.prompt(51, 13001)?;
    // The largest one, one with many lines, and one of two.
    for (rows, size) in [(9000, size(3, 3063)), (13001, size(41, 215)), (16383, size(6, 1530))] {
        all.phase(&format!("image_{rows}"));
        all.picture(52, rows, rows / 4, size, ROWS)?;
    }
    // A chunk ends in the middle of the picture.
    all.phase("image_cut");
    all.picture(52, 3000, 1500, size(3, 3063), 2000)?;
    // Only with the real ring do the ranks hear from each other. The original has no such phase.
    if has_others {
        all.phase("image_without_memory");
        all.picture_without_memory(rank, size(5, 592))?;
    }
    // The model has written the token of an image itself, and this isn't an image, but text like any other: in a short
    // prompt and a long one, at the end of a chunk and the start of the next, in passes that decode, among drafts, in
    // rows that run again for a request that shares them, and in the three before these.
    all.phase("prefill_100_written");
    all.wrote(&[52], &[0, 40, 41, 99]);
    all.prompt(52, 100)?;
    all.phase("prefill_1200_written");
    all.wrote(&[52], &[7, 600, 601, 602, 1198]);
    all.prompt(52, 1200)?;
    all.phase("prefill_2x301_written");
    all.wrote(&[52], &[150, 299, 301]);
    all.chunks(52, 602, 301)?;
    all.phase("prefill_4200_written");
    // 4200 is for the first pass that decodes. The last two are among the drafts, which are the rows from 4203 to 4207.
    all.wrote(&[52, 53], &[3838, 3900, 4095, 4096, 4200, 4203, 4205]);
    all.prompt(52, 4200)?;
    for name in ["decode_written", "decode_after_written"] {
        all.phase(name);
        let work = all.work(Kind::Decode, &[(52, all.length(52), 1)]);
        all.run(&work, 0, SAMPLE)?;
    }
    all.phase("verify_written");
    all.verify(&[52], 5, 3)?;
    all.phase("resume_written");
    all.resume(53, 52)?;
    all.wrote(&[], &[]);
    for count in [301, 1001, 5001, 9001] {
        all.phase(&format!("prefill_2x{count}"));
        all.chunks(51, 2 * count, count)?;
    }
    all.phase("prefill_301_and_50");
    all.chunks(51, 351, 301)?;
    all.phase("prefill_36100");
    all.chunks(51, 36100, 9000)?;
    for slots in [&[51][..], &[0, 51, 1], &[51, 0, 1, 2, 3, 9, 4, 5]] {
        all.phase(&format!("decode_far_of_{}", slots.len()));
        let rows: Vec<_> = slots.iter().map(|&slot| (slot, all.length(slot), 1)).collect();
        let work = all.work(Kind::Decode, &rows);
        all.run(&work, 0, SAMPLE)?;
    }
    for (name, slots, depth, kept) in [
        ("verify_far", &[51][..], 5, 2),
        ("verify_far_deep", &[51], 7, 2),
        ("verify_most", &[9], 15, 4),
        ("verify_most_far", &[51, 9], 15, 9),
        ("verify_least", &[9], 1, 0),
    ] {
        all.phase(name);
        all.verify(slots, depth, kept)?;
    }
    for depth in 1..=5 {
        all.phase(&format!("draft_1_of_{depth}"));
        all.draft(&[9], depth)?;
    }
    all.phase("draft_follow");
    all.order(Order::Follow { before: 0, token: 2000, wanted: 2 })?;
    all.phase("draft_follow_one");
    all.order(Order::Follow { before: 2, token: 2001, wanted: 1 })?;
    // The last draft has five guesses.
    all.refused(Order::Follow { before: 4, token: 2002, wanted: 1 }, "1 guesses after place 4 of 5")?;
    // `more_slots` in ds41-fast's trace. It is compared as `prefill_24x64`.
    all.phase("filled");
    let follow = Order::Follow { before: 0, token: 2000, wanted: 1 };
    all.reset(&[34])?;
    all.refused(follow.clone(), "the last order wasn't a draft for one slot")?;
    all.prompts(&(34..58).collect::<Vec<_>>(), 64)?;
    for (count, depth) in [
        (2, 3), (4, 3), (8, 3), (16, 3), (32, 3), (4, 7), (3, 7), (7, 3), (6, 5),
        (8, 1), (12, 2), (12, 5), (20, 4), (24, 7), (32, 6), (44, 2), (56, 3),
    ] {
        all.phase(&format!("draft_{count}_of_{depth}"));
        all.draft(&(0..count).collect::<Vec<_>>(), depth)?;
        all.refused(follow.clone(), "the last order wasn't a draft for one slot")?;
    }
    all.phase("draft_uneven");
    all.draft_uneven(&[0, 1, 2, 3], 7, &[7, 3, 6, 5])?;
    // One row for each slot. All of them need rows first. Those passes are compared as `prefill_24x64`.
    for slots in [(0..9).collect::<Vec<_>>(), (34..49).collect(), [49].into_iter().chain(52..64).collect()] {
        all.phase("filled_too");
        all.prompts(&slots, 64)?;
    }
    for count in [2, 8, 9, 16, 17, 32, 33, 48, 49, 64] {
        all.phase(&format!("decode_{count}_slots"));
        let rows: Vec<_> = (0..count).map(|slot| (slot, all.length(slot), 1)).collect();
        let work = all.work(Kind::Decode, &rows);
        all.run(&work, 0, SAMPLE)?;
    }
    for length in [
        1, 2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 128, 129, 159, 160, 192, 193, 256, 257, 512, 513, 639,
        640, 641,
    ] {
        all.phase(&format!("prefill_{length}"));
        all.prompt(52, length)?;
    }
    all.phase("map");
    all.order(Order::Map { slabs: vec![8] })?;
    all.phase("unmap");
    all.order(Order::Unmap { slabs: vec![8] })?;
    // Answers that are held to a schema. `masked.py` compares each of these passes with the one before it.
    for count in [6, 17, 40, 129, 192] {
        for (name, masked) in [("unmasked", false), ("masked", true)] {
            all.phase(&format!("{name}_{count}_rows"));
            all.masked = masked;
            all.wide(count, SAMPLE)?;
        }
    }
    for (name, masked) in [("unmasked", false), ("masked", true)] {
        all.phase(&format!("{name}_verify"));
        all.masked = masked;
        all.verify(&[9], 5, 2)?;
    }
    all.phase("masked_greedy");
    all.between = true;
    all.wide(6, GREEDY)?;
    all.between = false;
    for length in [1, 100, 2000] {
        all.phase(&format!("masked_prefill_{length}"));
        all.prompt(52, length)?;
    }
    all.phase("masked_prefill_2x301");
    all.chunks(51, 602, 301)?;
    all.phase("masked_sample");
    let position = all.length(9) as u32 - 1;
    all.mask(1)?;
    all.order(Order::Sample { slots: vec![Sampling { slot: 9, position, sample: SAMPLE }] })?;
    all.but_some = true;
    all.phase("masked_some_of_6");
    all.wide(6, SAMPLE)?;
    all.phase("masked_prefill_3x300");
    all.prompts(&[10, 11, 12], 300)?;
    (all.masked, all.but_some) = (false, false);
    // ds41-fast drafts these 224 rows at once, and here they are two batches. So there is nothing to compare,
    // and it comes last.
    all.phase("draft_in_two");
    all.draft(&(0..32).collect::<Vec<_>>(), 7)?;
    all.given_up()?;
    all.mask_too_far()?;
    all.phase("stop");
    all.order(Order::Stop)?;
    Ok(())
}

/// Passes of many more sizes than ds41-fast has in its trace. With MORE=1 they come instead of the others, and
/// `slots.py` looks for places where a slot of the ring is written to too early.
fn more(all: &mut Engine) -> Result<()> {
    const SIZES: [usize; 22] = [
        1, 4, 9, 40, 64, 100, 192, 300, 640, 1000, 1024, 1025, 2048, 4096, 5001, 7167, 7168, 8192, 8193, 9001, 12289,
        16384,
    ];
    for rows in SIZES {
        // The upper layers of a chunk only run if few enough tokens come after it.
        for after in [0, 1, 100, 640, 2500, 5000] {
            for (name, as_shown) in [("picture", true), ("chunk", false)] {
                all.phase(&format!("{name}_{rows}_and_{after}"));
                all.chunk(63, rows, after, as_shown)?;
            }
        }
    }
    for rows in (2..200).step_by(3).chain((200..1100).step_by(61)).chain((1100..ROWS).step_by(487)) {
        all.phase(&format!("prompt_{rows}"));
        all.chunk(63, rows, 0, false)?;
    }
    for (count, length) in [
        (2, 1), (2, 3), (3, 5), (5, 13), (2, 100), (5, 130), (2, 319), (2, 320), (7, 64), (12, 170), (32, 64),
        (2, 1024),
    ] {
        all.phase(&format!("prompts_{count}_of_{length}"));
        all.prompts(&(0..count).collect::<Vec<_>>(), length)?;
    }
    for (first, last) in [(0, 32), (32, 63)] {
        all.phase("filled");
        all.prompts(&(first..last).collect::<Vec<_>>(), 64)?;
    }
    for rows in 1..=192 {
        all.phase(&format!("decode_{rows}"));
        all.wide(rows, SAMPLE)?;
    }
    for depth in 1..=7 {
        for count in [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 63] {
            all.phase(&format!("draft_{count}_of_{depth}"));
            all.draft(&(0..count).collect::<Vec<_>>(), depth)?;
            if count as usize * (depth as usize + 1) <= 192 {
                all.phase(&format!("verify_{count}_of_{depth}"));
                all.verify(&(0..count).collect::<Vec<_>>(), depth as usize, depth as usize / 2)?;
            }
        }
    }
    // Chunks of which the last layers keep a few rows only.
    for kept in [1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17] {
        for rows in [300, 1000] {
            all.phase(&format!("kept_{kept}_of_{rows}"));
            all.chunk(63, rows, 128 - kept, false)?;
        }
    }
    // Several rows of one slot, which read more and more entries, and drafts right after rows that no window has yet.
    for length in [500, 3000, 20000, 40000] {
        all.phase(&format!("long_{length}"));
        all.prompt(62, length)?;
        all.phase(&format!("draft_after_{length}"));
        all.draft(&[62], 5)?;
        // `slots::UNSURE` is the most that a pass takes of one slot.
        for rows in 1..=16 {
            all.phase(&format!("rows_{rows}_after_{length}"));
            let work = all.work(Kind::Decode, &[(62, all.length(62), rows)]);
            all.run(&work, 0, SAMPLE)?;
            all.phase(&format!("draft_after_{rows}_after_{length}"));
            all.draft(&[62], 5)?;
        }
    }
    all.phase("stop");
    all.order(Order::Stop)?;
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let done = match arguments.as_slice() {
        [pack, out] => Recorder::find().and_then(|recorder| {
            let done = run(recorder, pack);
            recorder.write(out);
            done
        }),
        [pack, out, program, runs, seed] => match (runs.parse(), seed.parse()) {
            (Ok(runs), Ok(seed)) => {
                Recorder::find().and_then(|recorder| stage::run(recorder, pack, out, program, runs, seed))
            }
            _ => Err(Error::new("RUNS and SEED are numbers")),
        },
        _ => Err(Error::new("traced PACK OUT [STAGE_RUN RUNS SEED]")),
    };
    if let Err(error) = done {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
