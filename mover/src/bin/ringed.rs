//! A mover for tests, whose order `Warm` uses the ring in every way that the mover does. All ranks do that at the same
//! time, and compare what they get with plain arithmetic on what all have sent. All other orders are carried out as
//! usual. `tests/trace/four.py` starts four of these.
//!
//! With the argument `bare` it loads no weights, which takes the longest by far. It has the ring then and nothing else.
//!
//! The numbers are small and whole, so that sums are exact in all formats.

use cuda_core::{IntoResult, sys};
use ds41_ring::state::{State, op};
use mover::cards;
use mover::check;
use mover::cluster::Cluster;
use mover::device::{Device, Stream};
use mover::early::LATEST;
use mover::engram::store;
use mover::error::{During, Error, Result};
use mover::kernels::Kernels;
use mover::kinds::LEAST_FREE;
use mover::memory::{Buffer, Fixed};
use mover::model::HIDDEN;
use mover::mover::{Connect, Mover};
use mover::orders::{Answer, Order};
use mover::pipe::{self, Obey};
use mover::ring::{Band, Columns, Ring, Way};
use mover_ring::layout::{RANKS, slot_of};
use mover_ring::rounds;
use std::cell::{Cell, RefCell};
use std::mem::offset_of;
use std::rc::Rc;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The stand-in for the driver leaves bigger copies out.
const AT_ONCE: usize = 1 << 20;

/// Launches a kernel of the ring, as the experts' kernels are.
macro_rules! launch {
    (
        $kernels:expr, $on:expr, $blocks:literal x $threads:literal, $ring:ident.$program:ident.$prepare:ident,
        $kernel:ident($($given:expr),+ $(,)?)
    ) => {{
        let program = &$ring.$program;
        let ready = $kernels.one($blocks, $threads, |shape| program.$prepare(shape))?;
        program.$kernel($on, &*ready, $($given),+)?;
    }};
}

/// What a rank sends in place `i` of the exchange `turn`.
fn number(turn: usize, rank: usize, i: usize) -> i32 {
    ((i * 31 + i / HIDDEN * 7 + rank * 17 + turn * 5) % 61) as i32 - 30
}

/// The same as a byte.
fn byte(turn: usize, rank: usize, i: usize) -> u8 {
    number(turn, rank, i) as u8 ^ (i >> 8) as u8
}

fn sum(turn: usize, i: usize) -> i32 {
    (0..RANKS).map(|rank| number(turn, rank, i)).sum()
}

/// What `rank` has in place `i` of the part of a band that rank `of` adds up.
fn in_band(turn: usize, rank: usize, of: usize, i: usize) -> i32 {
    let columns = HIDDEN / RANKS;
    number(turn, rank, i / columns * HIDDEN + of * columns + i % columns)
}

/// Whether a rank has the row of this place. The last row of rank 3 has nothing in it.
fn has_row(rank: usize, i: usize, rows: usize) -> bool {
    rank != 3 || i < (rows - 1) * (HIDDEN / RANKS)
}

/// A bf16 of a whole number that fits.
fn half(number: i32) -> u16 {
    ((number as f32).to_bits() >> 16) as u16
}

struct Exam {
    rank: usize,
    device: Device,
    kernels: Rc<Kernels>,
    ring: Rc<Cluster>,
    /// The main stream, and one that works beside it.
    main: Stream,
    beside: Stream,
    /// Weights to read ahead.
    weights: Fixed<u8>,
    /// How many exchanges came with some of them.
    hints: Cell<usize>,
    turn: usize,
    /// The rows of each band, and how it goes.
    bands: Vec<(usize, How)>,
}

/// How the exam sends a band.
#[derive(Clone, Copy)]
enum How {
    /// Its sum follows right away.
    Alone,
    /// This slot keeps its number, and another operation comes before its sum. If the band goes in pairs, that operation
    /// comes after the sum: the ring's thread is only done with such a band when the kernels have added for the partner.
    Slot(usize),
    /// It is so many bands, and each goes out before the one in front of it is added up.
    Many(usize),
}

/// EXAM=PART leaves all other parts out. EXAM=error has only `after_an_error`, which no other run has.
/// EXAM=bands:600+7,600*3,4 takes these bands: one of 600 rows in slot 7, three of 600 rows that overlap, and one of
/// 4 rows. EXAM=late:2+11000 has only a meeting to which rank 2 comes 11,000 ms late.
fn wanted() -> Result<(String, Vec<(usize, How)>)> {
    let all = std::env::var("EXAM").unwrap_or_default();
    let (part, bands) = all.split_once(':').unwrap_or((&all, "4,64,600,100+3,600*4,128+0,600+7,103+2"));
    let number = |text: &str| text.parse().map_err(|_| Error(format!("EXAM={all}: {text} is no number")));
    let one = |band: &str| {
        Ok(if let Some((rows, slot)) = band.split_once('+') {
            (number(rows)?, How::Slot(number(slot)?))
        } else if let Some((rows, count)) = band.split_once('*') {
            (number(rows)?, How::Many(number(count)?))
        } else {
            (number(band)?, How::Alone)
        })
    };
    Ok((part.into(), bands.split(',').map(one).collect::<Result<_>>()?))
}

impl Exam {
    fn new(device: &Device, kernels: &Rc<Kernels>, ring: &Rc<Cluster>, rank: u32) -> Result<Self> {
        let weights = device.zeros("weights", 20 << 20)?;
        device.settle()?;
        Ok(Self {
            rank: rank as usize,
            device: device.clone(),
            kernels: Rc::clone(kernels),
            ring: Rc::clone(ring),
            main: device.stream("stream", 0, true)?,
            beside: device.stream("beside", 0, true)?,
            weights: weights.fix()?,
            hints: Cell::new(0),
            turn: 0,
            bands: wanted()?.1,
        })
    }

    /// A buffer with these values.
    fn put<T: mover::memory::Plain>(&self, values: &[T]) -> Result<Buffer<T>> {
        let mut buffer = self.device.zeros("numbers", values.len())?;
        self.device.settle()?;
        for (at, some) in values.chunks(AT_ONCE / size_of::<T>()).enumerate() {
            self.device.put_now(&mut buffer, at * (AT_ONCE / size_of::<T>()), some)?;
        }
        Ok(buffer)
    }

    /// Fails unless the kernels leave `expected` there, and says how many places are wrong.
    fn same<T: mover::memory::Plain + PartialEq + std::fmt::Debug>(
        &self, what: &str, buffer: &Buffer<T>, expected: impl Fn(usize) -> T,
    ) -> Result<()> {
        self.same_where(what, buffer, |_| true, expected)
    }

    /// The same for some places only.
    fn same_where<T: mover::memory::Plain + PartialEq + std::fmt::Debug>(
        &self, what: &str, buffer: &Buffer<T>, counts: impl Fn(usize) -> bool, expected: impl Fn(usize) -> T,
    ) -> Result<()> {
        self.main.finish()?;
        self.beside.finish()?;
        self.ring.check()?;
        let (mut wrong, mut first, mut last) = (0, None, 0);
        for from in (0..buffer.len()).step_by(AT_ONCE / size_of::<T>()) {
            let to = buffer.len().min(from + AT_ONCE / size_of::<T>());
            for (i, got) in (from..).zip(self.device.get_now(buffer, from..to)?) {
                if counts(i) && got != expected(i) {
                    (wrong, last) = (wrong + 1, i);
                    first.get_or_insert((i, got));
                }
            }
        }
        let Some((i, got)) = first else { return Ok(()) };
        Err(Error(format!(
            "{what}: {got:?} instead of {:?} in place {i}. {wrong} places are wrong, up to {last}",
            expected(i)
        )))
    }

    fn numbers(&self, count: usize) -> Vec<f32> {
        (0..count).map(|i| number(self.turn, self.rank, i) as f32).collect()
    }

    fn bytes(&self, rank: usize, count: usize) -> Vec<u8> {
        (0..count).map(|i| byte(self.turn, rank, i)).collect()
    }

    /// Lets the next wait read weights ahead. Which ones doesn't matter to any result. So `four.py` counts the kernels
    /// that got some.
    fn hint(&self, how: usize) -> Result<()> {
        self.hints.set(self.hints.get() + usize::from(how % 4 != 0));
        let all = self.main.read(&self.weights, ..)?;
        match how % 4 {
            0 => return Ok(()),
            1 => self.ring.read_ahead(&all.part(..100_000)?, None)?,
            2 => {
                self.ring.read_ahead(&all.part(4096..9 << 20)?, Some(&all.part((9 << 20)..(10 << 20) + 7)?))?;
                self.ring.read_ahead_too(&all.part((11 << 20)..(11 << 20) + 5000)?)?;
            }
            _ => {
                self.ring.read_ahead(&all.part(..65536)?, Some(&all.part((12 << 20)..(13 << 20))?))?;
                self.ring.read_after(2000)?;
            }
        }
        Ok(())
    }

    /// What the experts' kernels do for a sum that isn't in waves: they put their rows where they go out from.
    fn place(&self, own: &Buffer<f32>, way: Way) -> Result<()> {
        let (ring, on, memory) = (&self.kernels.ring, &self.main, self.ring.memory()?);
        let (control, state, slab) = (memory.control()?, memory.state()?, memory.slab()?);
        let own = on.read(own, ..)?.of::<u32>()?;
        launch!(self.kernels, on, 1 x 32, ring.send.prepare_wait_for_credit,
            wait_for_credit(&control, &state, 20_000_000));
        launch!(self.kernels, on, 8 x 256, ring.stage_floats.prepare_stage_floats,
            stage_floats(&own, &slab, &state));
        launch!(self.kernels, on, 1 x 1, ring.send.prepare_signal,
            signal(&control, &state, way.op, own.len() as u64, 4, way.flags, -1));
        Ok(())
    }

    fn sums(&mut self) -> Result<()> {
        // Around each number at which another kernel takes over, and one that needs two slots.
        for count in [1, 5120, 10240, 10241, 15360, 15364, 16383, 16384, 51200, 200_000, 3_145_728 + 40_000] {
            self.turn += 1;
            self.hint(self.turn)?;
            let mut values = self.put(&self.numbers(count))?;
            let mut runs = 0;
            let mut meanwhile = |_: &Stream| {
                runs += 1;
                Ok(())
            };
            self.ring.sum(&self.main, &mut self.main.write(&mut values, ..)?, Some(&mut meanwhile))?;
            check!(runs == 1, "what runs meanwhile ran {runs} times");
            self.ring.wait_for_reads(&self.main)?;
            self.same("a sum", &values, |i| sum(self.turn, i) as f32)?;
        }
        for rows in [1, 2, 3, 4, 11, 100] {
            self.turn += 1;
            self.hint(self.turn)?;
            let own = self.put(&self.numbers(rows * HIDDEN))?;
            let mut values = self.put(&vec![0f32; rows * HIDDEN])?;
            let way = self.ring.way(values.len())?;
            self.place(&own, way)?;
            let halves = way.op == op::SCATTER_THEN_GATHER;
            self.ring.sum_placed(&self.main, &mut self.main.write(&mut values, ..)?, halves, None)?;
            self.same("a sum of placed rows", &values, |i| sum(self.turn, i) as f32)?;
        }
        Ok(())
    }

    /// Sums in waves. The experts' kernels write a wave as soon as they have it. Here the CPU does, in any order.
    fn waves(&mut self) -> Result<()> {
        for (rows, halves, waves) in
            [(1, false, 4), (3, true, 4), (8, false, 4), (16, true, 4), (17, true, 4), (40, false, 4)]
                .into_iter()
                .chain([9, 12, 13, 16, 17, 33, 64].map(|rows| (rows, true, 2)))
        {
            self.turn += 1;
            self.hint(self.turn)?;
            let on = &self.main;
            if waves == 4 {
                self.ring.begin_waves(on, rows, halves, rows % 2 == 0)?;
            } else {
                let memory = self.ring.memory()?;
                let (control, state, ring) = (memory.control()?, memory.state()?, &self.kernels.ring);
                launch!(self.kernels, on, 1 x 32, ring.begin_waves.prepare_begin_waves,
                    begin_waves(&control, &state, op::TWO_WAVES, rows as u32, self.ring.flags()?, 20_000_000));
            }
            on.finish()?;
            self.play_experts(rows, halves, waves)?;
            let mut values = self.put(&vec![0f32; rows * HIDDEN])?;
            let mut to = on.write(&mut values, ..)?;
            if waves == 4 {
                self.ring.sum_waves(on, &mut to, halves, None)?;
            } else {
                self.ring.sum_two_waves(on, &mut to, None)?;
            }
            drop(to);
            self.ring.wait_for_reads(on)?;
            self.same("a sum in waves", &values, |i| sum(self.turn, i) as f32)?;
        }
        Ok(())
    }

    fn play_experts(&self, rows: usize, halves: bool, waves: usize) -> Result<()> {
        let slab = self.ring.slab();
        let seq = slab.control().begun.load(Acquire);
        let at = slot_of(seq);
        if waves == 2 {
            // The columns of the first wave, which only the GPU knows.
            let place =
                self.ring.memory()?.state::<State>()?.cu_deviceptr() + (offset_of!(State, split) + 4 * at) as u64;
            let split = (HIDDEN / 2) as u32;
            // SAFETY: the stream has ended, and the word is in the state.
            unsafe { sys::cuMemcpyHtoD_v2(place, (&raw const split).cast(), 4) }.result().during("set the columns")?;
        }
        let (width, parts) = (HIDDEN / waves, if halves { RANKS } else { 1 });
        for wave in (0..waves).map(|wave| (wave + self.rank) % waves) {
            // Quarter by quarter if each rank adds one up, and else row by row.
            let numbers = (0..parts).flat_map(|part| (0..rows * width / parts).map(move |i| (part, i)));
            let bytes: Vec<u8> = numbers
                .flat_map(|(part, i)| {
                    let each = width / parts;
                    let column = wave * width + part * each + i % each;
                    (number(self.turn, self.rank, i / each * HIDDEN + column) as f32).to_le_bytes()
                })
                .collect();
            let to = slab.outgoing(at, wave * bytes.len()..(wave + 1) * bytes.len());
            // SAFETY: `outgoing` checked the range. The kernel before has waited for the slot, and its bell is silent.
            unsafe { to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
            slab.slot(at).wave_ready[wave].0.store(seq, Release);
        }
        Ok(())
    }

    fn gathers(&mut self) -> Result<()> {
        for each in [16, 20480, 20488, 40001, 6_291_456 + 4096] {
            self.turn += 1;
            let value = |rank: usize, i: usize| half(number(self.turn, rank, i));
            let own = self.put(&(0..each).map(|i| value(self.rank, i)).collect::<Vec<_>>())?;
            let mut all = self.put(&vec![0u16; RANKS * each])?;
            let on = &self.main;
            self.ring.gather_rows(on, &on.read(&own, ..)?, &mut on.write(&mut all, ..)?)?;
            self.same("gathered rows", &all, |i| value(i / each, i % each))?;
        }
        // The lengths at which another kernel takes over, with and without pieces of 16 bytes, and more than a slot.
        let slot = 12 << 20;
        for (i, each) in [1, 512, 513, 4096, 32768, 32769, 65536, 524_288, 524_304, 700_001, slot + 65536, slot + 77]
            .into_iter()
            .enumerate()
        {
            self.turn += 1;
            let on = if i % 3 == 2 { &self.beside } else { &self.main };
            let mut all = vec![0; RANKS * each];
            all[self.rank * each..][..each].copy_from_slice(&self.bytes(self.rank, each));
            let mut all = self.put(&all)?;
            self.ring.gather(on, &mut on.write(&mut all, ..)?)?;
            self.same("gathered bytes", &all, |i| byte(self.turn, i / each, i % each))?;
        }
        for each in [1, 100, 512, 4096, 7168, 40_000, slot + 65536] {
            self.turn += 1;
            let own = self.put(&self.bytes(self.rank, each))?;
            let mut all = self.put(&vec![0u8; RANKS * each])?;
            let on = &self.main;
            let (from, mut to) = (on.read(&own, ..)?, on.write(&mut all, ..)?);
            if each <= 8192 {
                self.ring.gather_small(on, &from, &mut to)?;
            } else {
                self.ring.gather_from(on, &from, &mut to)?;
            }
            drop((from, to));
            self.same("bytes gathered from elsewhere", &all, |i| byte(self.turn, i / each, i % each))?;
        }
        // The last rows of each rank, which only some of the others read. The first are as many as those of a prompt.
        for each in [128 * 528, 40_000, 600_000] {
            self.turn += 1;
            let own = self.put(&self.bytes(self.rank, each))?;
            let mut all = self.put(&vec![0u8; RANKS * each])?;
            let on = &self.beside;
            self.ring.gather_last_rows(on, &on.read(&own, ..)?, &mut on.write(&mut all, ..)?)?;
            let is_read = |i: usize| rounds::reads(self.rank as u32, (i / each) as u32) || i / each == self.rank;
            self.same_where("the last rows", &all, is_read, |i| byte(self.turn, i / each, i % each))?;
        }
        Ok(())
    }

    /// A gather whose rows a kernel has put where they go out from.
    fn placed_gathers(&mut self) -> Result<()> {
        for each in [2560, 20480, 50000] {
            self.turn += 1;
            let value = |rank: usize, i: usize| half(number(self.turn, rank, i));
            let own = self.put(&(0..each).map(|i| value(self.rank, i)).collect::<Vec<_>>())?;
            let mut all = self.put(&vec![0u16; RANKS * each])?;
            let (on, ring, memory) = (&self.main, &self.kernels.ring, self.ring.memory()?);
            let (control, state, slab) = (memory.control()?, memory.state()?, memory.slab()?);
            launch!(self.kernels, on, 1 x 32, ring.send.prepare_wait_for_credit,
                wait_for_credit(&control, &state, 20_000_000));
            launch!(self.kernels, on, 4 x 256, ring.stage_bf16.prepare_stage_bf16,
                stage_bf16(&*on.read(&own, ..)?, &slab, &state));
            launch!(self.kernels, on, 1 x 1, ring.send.prepare_signal,
                signal(&control, &state, op::GATHER_BF16, each as u64, 2, self.ring.flags()?, -1));
            let all_weights = on.read(&self.weights, ..100_000)?;
            let ahead = (each != 20480).then_some(&all_weights);
            self.hints.set(self.hints.get() + usize::from(ahead.is_some()));
            self.ring.wait_placed(on, each, ahead)?;
            self.ring.gather_placed(on, &mut on.write(&mut all, ..)?)?;
            self.same("gathered rows that were placed", &all, |i| value(i / each, i % each))?;
        }
        Ok(())
    }

    fn swaps(&mut self) -> Result<()> {
        for (i, each) in [16, 1000, 70_001, 600_000, (9 << 20) + 4096, (9 << 20) + 5].into_iter().enumerate() {
            self.turn += 1;
            let on = if i % 2 == 1 { &self.beside } else { &self.main };
            let from = self.put(&self.bytes(self.rank, RANKS * each))?;
            let mut to = self.put(&vec![0u8; RANKS * each])?;
            self.ring.swap(on, &on.read(&from, ..)?, &mut on.write(&mut to, ..)?)?;
            self.same("swapped bytes", &to, |i| byte(self.turn, i / each, self.rank * each + i % each))?;
        }
        Ok(())
    }

    /// Sums of which each rank gets a quarter.
    fn quarters(&mut self) -> Result<()> {
        for (i, each) in [4, 1000, 70_001, 819_200, (9 << 18) + 4].into_iter().enumerate() {
            self.turn += 1;
            let on = if i % 2 == 1 { &self.beside } else { &self.main };
            let from = self.put(&self.numbers(RANKS * each))?;
            let mut to = self.put(&vec![0u16; each])?;
            self.ring.sum_to_owners(on, &on.read(&from, ..)?, &mut on.write(&mut to, ..)?)?;
            self.same("a quarter of the sums", &to, |i| half(sum(self.turn, self.rank * each + i)))?;
        }
        Ok(())
    }

    /// The bands of a long prompt: kernels put what each other rank adds up right where it goes out from, and this
    /// rank's quarter beside it.
    fn bands(&mut self) -> Result<()> {
        for (rows, how) in self.bands.clone() {
            // Each rank adds up a quarter of the columns of all rows, in a band that starts with column 0.
            let values = rows * HIDDEN / RANKS;
            let columns = |lag: u64| Columns { row: HIDDEN / RANKS, count: HIDDEN / RANKS, from: 0, split: 0, lag };
            let mut sums = Vec::new();
            let count = if let How::Many(count) = how { count } else { 1 };
            for i in 0..count {
                self.turn += 1;
                let on = &self.beside;
                sums.push((self.turn, self.reserved(self.turn, rows)?, self.put(&vec![0u16; values])?));
                if let How::Slot(slot) = how {
                    self.ring.send_band_in(on, values, 1, slot)?;
                    let few = self.put(&self.bytes(self.rank, 100))?;
                    let mut all = self.put(&[0u8; RANKS * 100])?;
                    let mut gather = || self.ring.gather_small(on, &on.read(&few, ..)?, &mut on.write(&mut all, ..)?);
                    let is_in_pairs = self.ring.is_in_pairs(values);
                    if !is_in_pairs {
                        gather()?;
                    }
                    let (_, own, to) = &mut sums[i];
                    self.ring.sum_band_in(on, &on.read(own, ..)?, &mut on.write(to, ..)?, columns(0), slot)?;
                    if is_in_pairs {
                        gather()?;
                    }
                    self.same("bytes gathered beside a band", &all, |i| byte(self.turn, i / 100, i % 100))?;
                    continue;
                }
                self.ring.send_band(on, values, 1)?;
                let last = i + 1 == count;
                for (at, lag) in [(i > 0).then(|| (i - 1, 1)), last.then_some((i, 0))].into_iter().flatten() {
                    let (_, own, to) = &mut sums[at];
                    self.ring.sum_band(on, &on.read(own, ..)?, values, &mut on.write(to, ..)?, columns(lag))?;
                }
            }
            for (turn, _, to) in &sums {
                self.same(&format!("a band in exchange {turn}"), to, |i| {
                    let sum = (0..RANKS).map(|rank| in_band(*turn, rank, self.rank, i)).sum();
                    half(if has_row(self.rank, i, rows) { sum } else { 0 })
                })?;
            }
        }
        Ok(())
    }

    /// Fills a band for the other ranks right in the slab, and returns this rank's own part.
    fn reserved(&self, turn: usize, rows: usize) -> Result<Buffer<f32>> {
        let (on, me, columns) = (&self.beside, self.rank, HIDDEN / RANKS);
        let values = rows * columns;
        let mut own = self.put(&vec![7f32; values])?;
        let band = Band { at: 1, values, empty: values - columns, empties: columns, ranks: 1 << 3, ahead: 0 };
        self.ring.reserve_band(on, band, &mut on.write(&mut own, ..)?)?;
        on.finish()?;
        let slab = self.ring.slab();
        let at = slot_of(slab.control().begun.load(Acquire) + 1);
        for of in (0..RANKS).filter(|&of| of != me) {
            let start = ((me ^ of) - 1) * values * 4;
            let to = slab.outgoing(at, start..start + 4 * values).cast::<f32>();
            for i in (0..values).filter(|&i| has_row(of, i, rows)) {
                // SAFETY: `outgoing` checked the range. The kernel before has waited for the slot, and its bell is
                // silent.
                unsafe { to.add(i).write(in_band(turn, me, of, i) as f32) };
            }
        }
        let has = if me == 3 { values - columns } else { values };
        let mine: Vec<f32> = (0..has).map(|i| in_band(turn, me, me, i) as f32).collect();
        self.device.put_now(&mut own, 0, &mine)?;
        Ok(own)
    }

    /// What goes from CPU to CPU.
    fn hosts(&mut self) -> Result<()> {
        for each in [1, 8, 1000, 70_000] {
            self.turn += 1;
            let all = self.ring.gather_host(&self.bytes(self.rank, each))?;
            let fits =
                all.len() == RANKS * each && (0..).zip(&all).all(|(i, &it)| it == byte(self.turn, i / each, i % each));
            check!(fits, "wrong bytes from the CPUs, {each} of each");
        }
        check!(self.ring.vote(true)?, "all voted yes, and the result is no");
        check!(!self.ring.vote(self.rank != 2)?, "rank 2 voted no, and the result is yes");
        (0..RANKS).try_for_each(|rank| self.late(rank, Duration::from_millis(200)))
    }

    /// All ranks meet, and one comes later. Nobody may go on before the last one is there. They tell each other the time
    /// of day, for this computer has one for all, and the other clock may go slower here.
    fn late(&mut self, late: usize, after: Duration) -> Result<()> {
        let now = || SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_micros() as u64);
        if late == self.rank {
            std::thread::sleep(after);
        }
        let came = now();
        self.ring.wait_for_all(LATEST)?;
        let mine: Vec<u8> = [came, now()].into_iter().flat_map(u64::to_le_bytes).collect();
        let all = self.ring.gather_host(&mine)?;
        let times: Vec<u64> = all.as_chunks().0.iter().map(|&time| u64::from_le_bytes(time)).collect();
        let last = times.iter().step_by(2).max();
        check!(times.iter().skip(1).step_by(2).min() >= last, "a rank didn't wait for rank {late}: {times:?}");
        Ok(())
    }

    /// After an error in an exchange the ranks no longer agree on what comes next, so nothing may begin any more. This
    /// ends with the reason that the next exchange gives.
    fn after_an_error(&mut self) -> Result<()> {
        let mut values = self.put(&self.numbers(HIDDEN))?;
        let mut fails = |_: &Stream| Err(Error::new("what runs meanwhile failed"));
        let first = self.ring.sum_two_waves(&self.main, &mut self.main.write(&mut values, ..)?, Some(&mut fails));
        check!(first.is_err(), "a sum went on although what runs meanwhile failed");
        self.ring.sum(&self.main, &mut self.main.write(&mut values, ..)?, None)?;
        Err(Error::new("an exchange began after an error"))
    }

    fn all(&mut self) -> Result<()> {
        // More than three slots, with everything between everything else.
        let parts: [(&str, fn(&mut Self) -> Result<()>); 8] = [
            ("sums", Self::sums),
            ("sums in waves", Self::waves),
            ("gathers", Self::gathers),
            ("gathers of placed rows", Self::placed_gathers),
            ("swaps", Self::swaps),
            ("quarters of sums", Self::quarters),
            ("bands", Self::bands),
            ("what goes from CPU to CPU", Self::hosts),
        ];
        let (some, given) = wanted()?;
        if some == "error" {
            return self.after_an_error();
        }
        if some == "late" {
            return given.iter().try_for_each(|(rank, how)| match how {
                How::Slot(ms) => self.late(*rank, Duration::from_millis(*ms as u64)),
                _ => Err(Error::new("EXAM=late:RANK+MS")),
            });
        }
        for (name, part) in parts.iter().chain(&parts).filter(|(name, _)| name.starts_with(&some)) {
            part(self)?;
            eprintln!("rank {}: {name}, up to exchange {}", self.rank, self.turn);
        }
        eprintln!("rank {}: {} exchanges, {} with hints, all as computed", self.rank, self.turn, self.hints.get());
        Ok(())
    }
}

type Shared = Rc<RefCell<Option<Exam>>>;

struct Examined {
    mover: Mover,
    exam: Shared,
}

impl Obey for Examined {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        match &mut *self.exam.borrow_mut() {
            Some(exam) if order == Order::Warm => exam.all().map(|()| Answer::Done),
            _ => self.mover.obey(order),
        }
    }

    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        self.mover.meet(order)
    }

    fn ring(&self) -> Option<&dyn Ring> {
        self.mover.ring()
    }
}

/// A mover with a ring and no weights.
struct Bare(Option<Exam>);

impl Obey for Bare {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        match (&mut self.0, order) {
            (this @ None, Order::Load { rank, .. }) => {
                let device = Device::new(None)?;
                let kernels = Rc::new(Kernels::load(&device)?);
                let ring = Rc::new(Cluster::new(&device, &kernels, rank)?);
                *this = Some(Exam::new(&device, &kernels, &ring, rank)?);
            }
            (Some(exam), Order::Warm) => exam.all()?,
            (Some(exam), Order::Stop) => {
                exam.main.finish()?;
                exam.ring.close()?;
            }
            (_, order) => return Err(Error::new(format!("order {} needs weights", order.kind()))),
        }
        Ok(Answer::Done)
    }

    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        match &self.0 {
            Some(exam) => exam.ring.meet(order),
            None => Err(Error::new(format!("order {} comes before the one to load", order.kind()))),
        }
    }

    fn ring(&self) -> Option<&dyn Ring> {
        self.0.as_ref().map(|exam| &*exam.ring as &dyn Ring)
    }
}

fn serve() -> Result<()> {
    let (mut orders, mut answers) = (pipe::orders()?, pipe::answers()?);
    if std::env::args().nth(1).is_some_and(|how| how == "bare") {
        return pipe::serve(&mut orders, &mut answers, &mut Bare(None));
    }
    let exam = Shared::default();
    let connect: Connect = {
        let exam = Rc::clone(&exam);
        let now = Box::new(move |device: &Device, kernels: &Rc<Kernels>, rank: u32, _: usize| {
            let ring = Rc::new(Cluster::new(device, kernels, rank)?);
            *exam.borrow_mut() = Some(Exam::new(device, kernels, &ring, rank)?);
            Ok((ring as Rc<dyn Ring>, Rc::new(store::Missing) as Rc<dyn store::Store>))
        });
        Connect { world: RANKS as u8, keep: Some(LEAST_FREE), now }
    };
    pipe::serve(&mut orders, &mut answers, &mut Examined { mover: Mover::new(None, Ok(connect)), exam })
}

fn main() {
    if let Err(error) = serve() {
        eprintln!("ringed: {error}");
        std::process::exit(1);
    }
    std::process::exit(0);
}
