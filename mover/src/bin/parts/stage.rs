//! Random orders for the mover, and for `stage` and `shown` of the engine: `traced PACK OUT STAGE_RUN RUNS SEED`.
//!
//! STAGE_RUN is what bazel builds from `tests/stage_run`: it says of each order whether `Stage` takes it, and what the
//! mover has by then. Orders come one after the other, most of them such as the engine gives, and some with a mistake.
//!
//! - What `Stage` takes, the mover has to take.
//! - What `Stage` refuses, a copy of this process gives to its mover. If that takes it, one of `reasons` has to hold.
//!   The comments of `stage/src/lib.rt` have the same reasons at greater length.
//!
//! Each run is a copy of this process too, so that the weights are only loaded once.

use super::{Recorder, SAMPLE, GREEDY, Told, entries};
use mover::check;
use mover::device::Device;
use mover::engram::fours::{BEFORE, IMAGE};
use mover::engram::store::Store;
use mover::error::{Error, Result};
use mover::kernels::Kernels;
use mover::kinds::LEAST_FREE;
use mover::model::{LAYERS, PAGE, RANKS};
use mover::mover::{Connect, Mover};
use mover::orders::{Again, Answer, Asked, Branch, Cut, Drafting, MASK, MOST_AGAIN, Order, Sampling, Weighing};
use mover::pictures::{PATCH, Size};
use mover::pipe::{self, Obey};
use mover::ring::Ring;
use mover::work::{Copied, Kind, LONGEST, Rows, Tables, Work};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::rc::Rc;

const ROWS: u32 = 8192;
const PAGES: u32 = 40_000;
const SLAB: u32 = 2048;
/// The slabs that have memory from the start. Pages come from these.
const MAPPED: u32 = 8;
/// So few slots that they often meet.
const SLOTS: u32 = 10;
/// How many orders a run has, and how many runs go on at the same time.
const ORDERS: usize = 80;
const BESIDE: usize = 4;

/// The token at a position. Some are the one that stands for a row of an image, which the model can write too.
fn token(at: u32) -> u32 {
    if at % 11 == 3 { IMAGE } else { super::token(at) }
}

/// The first orders of each run. The mover gets them only once. `Stage` gets them as rank 0, where the engine has it.
fn first(rank: u32, pack: &str) -> [Order; 2] {
    let load = Order::Load { rank, rows: ROWS, pages: PAGES, slab: SLAB, checks: false, pack: pack.into() };
    [load, Order::Map { slabs: (0..MAPPED).collect() }]
}

/// `xorshift64*`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, end: u32) -> u32 {
        (self.next() >> 32) as u32 % end.max(1)
    }

    fn one_in(&mut self, count: u32) -> bool {
        self.below(count) == 0
    }

    fn pick<T: Clone>(&mut self, from: &[T]) -> Option<T> {
        from.get(self.below(from.len() as u32) as usize).cloned()
    }

    fn number(&mut self, from: &[u32]) -> u32 {
        self.pick(from).unwrap_or(0)
    }
}

/// `Known` of `stage`.
#[derive(Clone, Debug, Default)]
struct Slot {
    length: u32,
    from: u32,
    rows: u32,
    unsure: bool,
    last: u32,
    whole: u32,
    kept: u32,
    window: bool,
    end: bool,
}

/// What `Stage` and `Shown` say that the mover has: `tell` and `tell_shown` of `tests/stage_run`.
#[derive(Clone, Debug, Default)]
struct Seen {
    slots: Vec<Slot>,
    mapped: Vec<u32>,
    /// The number and the length of each checkpoint.
    points: Vec<(u32, u32)>,
    /// The chunk that has stopped: its slot, first position, rows, layer, kind and prompt.
    half: Option<[u32; 6]>,
    forked: Option<Forked>,
    /// For how many rows `Experts` may ask, and for how many drafts `Follow`.
    routed: u32,
    drafted: u32,
    /// How many rows of the last pass may draw again.
    again: u32,
    /// The number and the rows of each picture.
    pictures: Vec<(u32, u32)>,
    places: Vec<Place>,
}

/// Where a picture is in the text of a slot.
#[derive(Clone, Copy, Debug)]
struct Place {
    slot: u32,
    from: u32,
    end: u32,
    number: u32,
}

#[derive(Clone, Debug, Default)]
struct Forked {
    slot: u32,
    base: u32,
    ran: bool,
    branches: Vec<Branch>,
}

impl Seen {
    fn read(words: &[u32]) -> Result<Self> {
        let mut at = 0;
        let mut take = |count: usize| -> Result<&[u32]> {
            at += count;
            words.get(at - count..at).ok_or_else(|| Error::new("`stage_run` says too little"))
        };
        let mut slots = Vec::new();
        for _ in 0..64 {
            let of = take(10)?;
            let [length, from, rows, last, whole, kept] = [0, 1, 2, 4, 5, 6].map(|which| of[which]);
            let [unsure, window, end] = [3, 7, 8].map(|which| of[which] == 1);
            slots.push(Slot { length, from, rows, unsure, last, whole, kept, window, end });
        }
        let mut list = || -> Result<Vec<u32>> {
            let count = take(1)?[0];
            Ok(take(count as usize)?.to_vec())
        };
        let (mapped, points, half, forked) = (list()?, list()?, list()?, list()?);
        let branch = |of: &[u32]| Branch { slot: of[0], depth: of[1], length: of[2] };
        let forked = match forked.as_slice() {
            [slot, base, ran, rest @ ..] => {
                let branches = rest.chunks_exact(3).map(branch).collect();
                Some(Forked { slot: *slot, base: *base, ran: *ran == 1, branches })
            }
            _ => None,
        };
        let points = points.chunks_exact(2).map(|of| (of[0], of[1])).collect();
        let [routed, drafted, again] = [take(1)?[0], take(1)?[0], take(1)?[0]];
        let mut list = || -> Result<Vec<u32>> {
            let count = take(1)?[0];
            Ok(take(count as usize)?.to_vec())
        };
        let pictures = list()?.chunks_exact(2).map(|of| (of[0], of[1])).collect();
        let place = |of: &[u32]| Place { slot: of[0], from: of[1], end: of[2], number: of[3] };
        let places = list()?.chunks_exact(4).map(place).collect();
        Ok(Self { slots, mapped, points, half: half.try_into().ok(), forked, routed, drafted, again, pictures, places })
    }

    fn places(&self, slot: u32) -> impl Iterator<Item = &Place> {
        self.places.iter().filter(move |place| place.slot == slot)
    }

    /// The token at a position of a slot's text.
    fn token(&self, slot: u32, at: u32) -> u32 {
        if self.places(slot).any(|place| (place.from..place.end).contains(&at)) { IMAGE } else { token(at) }
    }

    fn slot(&self, slot: u32) -> Slot {
        self.slots.get(slot as usize).cloned().unwrap_or_default()
    }

    fn is_half(&self, slot: u32) -> bool {
        self.half.is_some_and(|half| half[0] == slot)
    }

    fn is_branch(&self, slot: u32) -> bool {
        self.forked.as_ref().is_some_and(|forked| forked.branches.iter().any(|one| one.slot == slot))
    }

    fn in_fork(&self, slot: u32) -> bool {
        self.is_branch(slot) || self.forked.as_ref().is_some_and(|forked| forked.slot == slot)
    }

    fn is_whole(&self, slot: u32) -> bool {
        !self.slot(slot).unsure && !self.is_half(slot) && !self.in_fork(slot)
    }

    /// Whether the window has all rows before the next one, in the upper layers too.
    fn has_all(&self, slot: u32) -> bool {
        let known = self.slot(slot);
        known.window && known.whole <= known.length
    }
}

/// `tests/stage_run`.
struct Stage {
    child: Child,
    to: ChildStdin,
    from: ChildStdout,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Said {
    Refused,
    Taken,
    /// `orders` or `share` has no such message.
    NoMessage,
}

impl Stage {
    fn start(program: &str) -> Result<Self> {
        let failed = |error| Error::new(format!("{program}: {error}"));
        let mut child =
            Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(failed)?;
        let pipes = child.stdin.take().zip(child.stdout.take());
        let (to, from) = pipes.ok_or_else(|| Error::new("no pipes"))?;
        Ok(Self { child, to, from })
    }

    fn ask(&mut self, order: &Order) -> Result<(Said, Seen)> {
        let ended = |error| Error::new(format!("`stage_run` has ended: {error}"));
        pipe::write(&mut self.to, order.kind(), &order.words())?;
        self.to.flush().map_err(ended)?;
        let mut size = [0; 4];
        self.from.read_exact(&mut size).map_err(ended)?;
        let mut bytes = vec![0; 4 * u32::from_le_bytes(size) as usize];
        self.from.read_exact(&mut bytes).map_err(ended)?;
        let word = |of: &[u8]| u32::from_le_bytes([of[0], of[1], of[2], of[3]]);
        let words: Vec<u32> = bytes.chunks_exact(4).map(word).collect();
        let said = match words.first() {
            Some(0) => Said::Refused,
            Some(1) => Said::Taken,
            _ => Said::NoMessage,
        };
        Ok((said, if words.len() > 1 { Seen::read(&words[1..])? } else { Seen::default() }))
    }

    fn end(self) -> Result<()> {
        let Self { mut child, to, from } = self;
        drop((to, from));
        child.wait().map(|_| ()).map_err(|error| Error::new(error.to_string()))
    }
}

/// An order, and for a pass what its words mean.
#[derive(Clone, Debug)]
struct Given {
    order: Order,
    work: Option<(Work, Vec<Asked>)>,
}

impl From<Order> for Given {
    fn from(order: Order) -> Self {
        Self { order, work: None }
    }
}

struct Run<'a> {
    random: Random,
    stage: Stage,
    mover: &'a mut Mover,
    seen: Seen,
    /// The tables of each slot's last pass, as all ranks know them.
    known: Tables,
    tables: BTreeMap<u32, [Vec<u32>; 4]>,
    /// The chunk that has stopped.
    half: Option<(Work, Vec<Asked>)>,
    next: u32,
    /// How often each thing came.
    counts: BTreeMap<String, u64>,
    orders: Vec<String>,
}

impl Run<'_> {
    // ## Orders as the engine gives them, or nearly

    fn slot(&mut self, fits: impl Fn(&Seen, u32) -> bool) -> u32 {
        let all: Vec<u32> = (0..SLOTS).filter(|&slot| fits(&self.seen, slot)).collect();
        if self.random.one_in(12) || all.is_empty() { self.random.below(SLOTS) } else { self.random.number(&all) }
    }

    /// Different slots.
    fn slots(&mut self, most: u32, fits: impl Fn(&Seen, u32) -> bool) -> Vec<u32> {
        let count = 1 + self.random.below(most);
        let all: BTreeSet<u32> = (0..count).map(|_| self.slot(&fits)).collect();
        all.into_iter().collect()
    }

    /// Makes a table long enough, with pages that no slot has.
    fn reach(&mut self, table: &mut Vec<u32>, entries: usize) {
        let used: BTreeSet<u32> = self.tables.values().flatten().flatten().chain(&*table).copied().collect();
        while table.len() < entries.div_ceil(PAGE) {
            loop {
                self.next = (self.next + 1) % (MAPPED * SLAB);
                if !used.contains(&self.next) {
                    break;
                }
            }
            table.push(self.next);
        }
    }

    fn part(&mut self, slot: u32, count: u32, drafts: u32) -> Rows {
        let known = self.seen.slot(slot);
        let (from, end) = (known.length, known.length + count + drafts);
        let mut reach = if from < known.kept { end.max(known.kept) } else { end };
        if let Some(forked) = self.seen.forked.as_ref().filter(|forked| forked.slot == slot) {
            for one in &forked.branches {
                reach = reach.max(forked.base + one.depth + 1 + one.length);
            }
        }
        let mut tables = self.tables.get(&slot).cloned().unwrap_or_default();
        for (source, table) in tables.iter_mut().enumerate() {
            self.reach(table, entries(source, reach as usize));
        }
        self.tables.insert(slot, tables.clone());
        let tokens = |range: std::ops::Range<u32>| range.map(|at| self.seen.token(slot, at)).collect::<Vec<_>>();
        Rows { slot, from, tokens: tokens(from..from + count), drafts: tokens(from + count..end), tables, same: [0; 4] }
    }

    fn pass(&mut self, work: Work, asked: Vec<Asked>) -> Given {
        let shows = |part: &Rows| {
            let end = part.from.saturating_add(part.len() as u32);
            self.seen.places(part.slot).any(|place| place.from < end && part.from < place.end)
        };
        let may = work.kind != Kind::Decode as u32 && !work.parts.iter().any(shows);
        let as_shown = self.random.one_in(if may { 4 } else { 30 });
        let words = if work.parts.iter().all(|part| part.slot < 64) { self.known.write(&work) } else { Vec::new() };
        let order = Order::Run { as_many: false, as_shown, asked: asked.clone(), work: words };
        Given { order, work: Some((work, asked)) }
    }

    fn whole(kind: Kind, parts: Vec<Rows>) -> Work {
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: LAYERS as u32, parts }
    }

    fn prompts(&mut self) -> Given {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.slot(slot).window;
        let shown: Vec<u32> = self.seen.places.iter().map(|place| place.slot).collect();
        let slots = match self.random.below(6) {
            0..2 => self.slots(5, fits),
            2..4 if !shown.is_empty() => vec![self.random.number(&shown)],
            _ => vec![self.slot(fits)],
        };
        let alone = slots.len() == 1;
        let (mut parts, mut asked, mut ends) = (Vec::new(), Vec::new(), false);
        for slot in slots {
            let many = [1, 3, 40, 128, 256, 639, 640, 1000, 3000, 8192];
            let sizes: &[u32] = if alone { &many } else { &[1, 9, 64, 300, 500] };
            let count = match self.random.below(4) {
                0 => 1 + self.random.below(if alone { 2100 } else { 200 }),
                // One more than some blocks have.
                1 if alone => 1 + 16 * self.random.below(512),
                _ => self.random.number(sizes),
            };
            let known = self.seen.slot(slot);
            let end = known.length + count;
            let prompt = if self.random.one_in(2) { end } else { end + 1 + self.random.below(3000) };
            let prompt = if self.random.one_in(10) { prompt } else { prompt.max(known.whole) };
            ends |= prompt <= end;
            parts.push(self.part(slot, count, 0));
            asked.push(Asked { prompt, sample: SAMPLE });
        }
        let mut work = Self::whole(if ends { Kind::PromptEnd } else { Kind::Prompt }, parts);
        if alone && work.rows() >= 640 && self.random.one_in(2) {
            work.to = self.random.number(&[2, 3, 5, 8, 12, 13, 15, 16, 19, 20]);
        }
        self.pass(work, asked)
    }

    /// The rest of the chunk that has stopped, or the next layers of it.
    fn rest(&mut self) -> Given {
        let Some((mut work, asked)) = self.half.clone() else { return Order::Warm.into() };
        work.from = work.to;
        let later: Vec<u32> = [5, 12, 16, 20].into_iter().filter(|&to| to > work.from).collect();
        let stops = self.random.one_in(3);
        work.to = if stops { self.random.pick(&later) } else { None }.unwrap_or(LAYERS as u32);
        self.pass(work, asked)
    }

    fn decode(&mut self) -> Given {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).length > 0;
        let slots = if self.random.one_in(2) { self.slots(SLOTS, fits) } else { vec![self.slot(fits)] };
        let mut parts = Vec::new();
        for slot in slots {
            let tokens = if self.random.one_in(5) { 1 + self.random.below(8) } else { 1 };
            let drafts = if self.random.one_in(2) { self.random.below(17 - tokens) } else { 0 };
            parts.push(self.part(slot, tokens, drafts));
        }
        let asked = vec![Asked { prompt: 0, sample: if self.random.one_in(2) { SAMPLE } else { GREEDY } }; parts.len()];
        self.pass(Self::whole(Kind::Decode, parts), asked)
    }

    fn cut(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.slot(slot).unsure;
        let slots = self.slots(4, fits).into_iter().map(|slot| {
            let known = self.seen.slot(slot);
            let rows = match self.random.below(5) {
                _ if known.rows == 0 && !self.random.one_in(8) => 0,
                0 => 0,
                1 => known.rows,
                _ => 1 + self.random.below(known.rows),
            };
            let length = if known.rows > 0 && rows > 0 {
                known.from + rows
            } else {
                self.random.pick(&[known.from, known.length, known.length / 2, 0]).unwrap_or(0)
            };
            Cut { slot, length, rows }
        });
        Order::Cut { slots: slots.collect() }
    }

    fn draft(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).end;
        let count = 1 + self.random.below(8);
        let slots = self.slots(4, fits).into_iter().map(|slot| {
            let position = self.seen.slot(slot).length;
            Drafting { slot, token: token(position), position, depth: 1 + self.random.below(count), sample: SAMPLE }
        });
        Order::Draft { count, slots: slots.collect() }
    }

    fn choose(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).end;
        let slots = self.slots(4, fits).into_iter().map(|slot| {
            Sampling { slot, position: self.seen.slot(slot).length.saturating_sub(1), sample: SAMPLE }
        });
        Order::Sample { slots: slots.collect() }
    }

    /// Rows of the last pass that draw again or are weighed, and last tokens of slots.
    fn again(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).end;
        let count = 1 + self.random.below(MOST_AGAIN as u32) as usize;
        let mut rows = Vec::new();
        for _ in 0..count {
            let slot = self.slot(fits);
            let position = self.seen.slot(slot).length.saturating_sub(1);
            let one_too_far = u32::from(self.random.one_in(30));
            let ends = self.seen.again == 0 || self.random.one_in(4);
            let row = (!ends).then(|| self.random.below(self.seen.again + one_too_far));
            rows.push(Again { row, slot, position, sample: SAMPLE });
        }
        let weighs = self.random.one_in(2);
        let words = if weighs && self.random.one_in(2) { 0 } else { count * MASK };
        let masks = (0..words).map(|_| self.random.next() as u32).collect();
        if !weighs {
            return Order::Redraw { rows, masks };
        }
        let own = if self.random.one_in(4) { None } else { Some(self.random.below(129_280)) };
        let of = |again| Weighing { again, own, top_p: 0.9_f32.to_bits(), top_k: 40, min_p: 0.05_f32.to_bits() };
        Order::Weigh { rows: rows.into_iter().map(of).collect(), masks }
    }

    fn branch(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).length > 0;
        let slot = self.slot(fits);
        let others = self.slots(4, move |seen, other| other != slot && !seen.is_half(other));
        let mut most = 3;
        let branches = others.into_iter().map(|slot| {
            let length = 1 + self.random.below(most);
            most = 1;
            Branch { slot, depth: self.random.below(8), length }
        });
        Order::Branch { slot, base: self.seen.slot(slot).length, branches: branches.collect() }
    }

    /// The pass of all branches, with the drafts before them.
    fn branches_run(&mut self) -> Given {
        let Some(forked) = self.seen.forked.clone() else { return Order::Warm.into() };
        let deepest = forked.branches.iter().map(|one| one.depth).max().unwrap_or(0);
        let more = if self.random.one_in(3) { 1 } else { 0 };
        let mut parts = vec![self.part(forked.slot, 1, (deepest + more).min(8))];
        let mut copies = Vec::new();
        for one in &forked.branches {
            // It has the full pages of the slot, and a copy of the one that isn't.
            let own = &parts[0].tables;
            let mut tables: [Vec<u32>; 4] = std::array::from_fn(|source| {
                let full = entries(source, forked.base as usize) / PAGE;
                own[source][..full.min(own[source].len())].to_vec()
            });
            let own = own.clone();
            for (source, table) in tables.iter_mut().enumerate() {
                let full = table.len();
                self.reach(table, entries(source, (forked.base + one.depth + 1 + one.length) as usize));
                if let (Some(&from), Some(&to)) = (own[source].get(full), table.get(full)) {
                    copies.push(Copied { from, to });
                }
            }
            self.tables.insert(one.slot, tables);
            let drafts = if self.random.one_in(2) { one.length - 1 } else { 0 };
            parts.push(self.part(one.slot, one.length - drafts, drafts));
        }
        let asked = vec![Asked { prompt: 0, sample: SAMPLE }; parts.len()];
        let mut work = Self::whole(Kind::Decode, parts);
        work.copies = copies;
        self.pass(work, asked)
    }

    fn join(&mut self) -> Order {
        let Some(forked) = self.seen.forked.clone() else {
            return Order::Join { slot: self.random.below(SLOTS), winner: None, kept: 0 };
        };
        match self.random.pick(&forked.branches) {
            Some(one) if !self.random.one_in(3) => {
                Order::Join { slot: forked.slot, winner: Some(one.slot), kept: 1 + self.random.below(one.length) }
            }
            _ => Order::Join { slot: forked.slot, winner: None, kept: 0 },
        }
    }

    fn keep(&mut self) -> Order {
        let fits = |seen: &Seen, slot| seen.is_whole(slot) && seen.has_all(slot) && seen.slot(slot).length > 0;
        let slot = self.slot(fits);
        Order::Keep { slot, length: self.seen.slot(slot).length.max(1), number: self.random.below(20) }
    }

    fn restore(&mut self) -> Order {
        let points = self.seen.points.clone();
        let (number, length) = self.random.pick(&points).unwrap_or((3, 7));
        Order::Restore { slot: self.slot(Seen::is_whole), length, number }
    }

    fn replay(&mut self) -> Order {
        let slot = self.slot(|seen, slot| seen.is_whole(slot) && seen.slot(slot).length == 0);
        let from = 128 * (1 + self.random.below(6));
        Order::Replay { slot, from, kept: from + 128 * (1 + self.random.below(8)) }
    }

    fn ahead(&mut self) -> Order {
        let slot = self.slot(|seen, slot| seen.is_whole(slot) && seen.slot(slot).last < 3);
        let from = self.seen.slot(slot).length;
        let from = from.saturating_sub(self.random.number(&[0, 3, 3, 3, 20]));
        Order::Ahead { slot, from, tokens: (from..from + 3 + self.random.below(300)).map(token).collect() }
    }

    fn look(&mut self) -> Order {
        let numbers: Vec<u32> = self.seen.pictures.iter().map(|&(number, _)| number).collect();
        let free = (0..).find(|number| !numbers.contains(number)).unwrap_or(0);
        let number = if self.random.one_in(10) { self.random.number(&numbers) } else { free };
        // One line of patches has the most rows for them.
        let [high, wide] = if self.random.one_in(4) {
            [1, self.random.number(&[1500, 3063, 3064, 3066, 3067, 3073])]
        } else {
            [1 + self.random.below(12), 1 + self.random.below(12)]
        };
        let patches = (0..high as usize * wide as usize * PATCH).map(|at| (at as f32).to_bits()).collect();
        Order::Look { number, size: Size { high, wide }, patches }
    }

    fn place(&mut self) -> Order {
        let pictures = self.seen.pictures.clone();
        let (number, rows) = self.random.pick(&pictures).unwrap_or((2, 6));
        // Often one after the other in the same slot, so that some have more than they may.
        let slot = if self.random.one_in(2) { self.slot(Seen::is_whole) } else { self.random.below(2) };
        let after = self.seen.places(slot).last().map_or(self.seen.slot(slot).length, |place| place.end);
        let near = [after, after, after + 1, after + 40, after + 700, after.saturating_sub(1), after.saturating_sub(rows)];
        let far = [LONGEST - rows, LONGEST - rows + 1];
        let from = if self.random.one_in(30) { self.random.number(&far) } else { self.random.number(&near) };
        Order::Place { slot, from, number }
    }

    fn discard(&mut self) -> Order {
        let numbers: Vec<u32> = self.seen.pictures.iter().map(|&(number, _)| number).collect();
        let free = |number: &u32| !self.seen.places.iter().any(|place| place.number == *number);
        let free: Vec<u32> = numbers.iter().copied().filter(free).collect();
        let from = if self.random.one_in(4) { &numbers } else { &free };
        let count = 1 + self.random.below(2);
        let all: BTreeSet<u32> = (0..count).map(|_| self.random.number(from)).collect();
        Order::Drop { numbers: all.into_iter().collect() }
    }

    fn slabs(&mut self) -> Order {
        let all = PAGES.div_ceil(SLAB);
        let slab = self.random.number(&[0, 3, 4, 5, all - 1]);
        let is_there = self.seen.mapped.contains(&slab);
        if is_there != self.random.one_in(6) {
            Order::Unmap { slabs: vec![slab] }
        } else {
            Order::Map { slabs: vec![slab] }
        }
    }

    fn some_order(&mut self) -> Given {
        if let Some(forked) = &self.seen.forked && self.random.below(8) > 0 {
            return if forked.ran { self.join().into() } else { self.branches_run() };
        }
        // What is taken away comes back soon, since most pages are there.
        if let Some(slab) = (0..MAPPED).find(|slab| !self.seen.mapped.contains(slab)) && self.random.one_in(2) {
            return Order::Map { slabs: vec![slab] }.into();
        }
        if self.seen.again > 0 && self.random.one_in(4) {
            return self.again().into();
        }
        if self.seen.routed > 0 && self.random.one_in(8) {
            return Order::Experts.into();
        }
        if self.seen.drafted > 1 && self.random.one_in(2) {
            let before = self.random.below(self.seen.drafted - 1);
            let wanted = 1 + self.random.below((self.seen.drafted - 1 - before).min(2));
            return Order::Follow { before, token: token(self.random.below(99)), wanted }.into();
        }
        if self.half.is_some() && self.random.one_in(4) {
            return self.rest();
        }
        if self.seen.slots.iter().any(|slot| slot.unsure) && self.random.one_in(2) {
            return self.cut().into();
        }
        if self.random.one_in(4) {
            return match self.random.below(8) {
                _ if self.seen.pictures.is_empty() => self.look(),
                0..2 => self.look(),
                2..7 => self.place(),
                _ => self.discard(),
            }
            .into();
        }
        match self.random.below(40) {
            0..12 => self.prompts(),
            12..18 => self.decode(),
            18 => self.cut().into(),
            19..22 => self.draft().into(),
            22..25 => self.branch().into(),
            25..27 => self.keep().into(),
            27..29 => self.restore().into(),
            29 => Order::Reset { slots: self.slots(3, |_, _| true) }.into(),
            30..32 => self.replay().into(),
            32..35 => self.ahead().into(),
            35 => if self.random.one_in(2) { self.choose().into() } else { self.again().into() },
            36..38 => self.slabs().into(),
            38 => {
                let points: Vec<u32> = self.seen.points.iter().map(|&(number, _)| number).collect();
                Order::Forget { numbers: self.random.pick(&points).into_iter().collect() }.into()
            }
            _ => if self.random.one_in(2) { Order::Warm.into() } else { self.join().into() },
        }
    }

    // ## Mistakes

    fn mistake(&mut self, given: Given) -> Given {
        let Some((mut work, mut asked)) = given.work else {
            let mut words = given.order.words();
            let count = words.len() as u32;
            if count > 0 {
                let at = self.random.below(count.min(12)) as usize;
                let other = self.random.below(200);
                words[at] = self.random.number(&[words[at].wrapping_add(1), words[at].wrapping_sub(1), 0, other]);
            }
            return Order::read(given.order.kind(), &words).unwrap_or(given.order).into();
        };
        let which = self.random.below(work.parts.len() as u32) as usize;
        let source = self.random.below(4) as usize;
        let place = self.random.next() as usize;
        match (self.random.below(18), &mut work.parts[which]) {
            (0, part) => part.from = part.from.wrapping_add(self.random.number(&[1, u32::MAX, 128])),
            (1..4, part) => {
                part.tables[source].pop();
            }
            (4, part) => part.tables[source].extend([MAPPED * SLAB - 1]),
            (5, part) => {
                let count = part.tables[source].len().max(1);
                let page = self.random.number(&[(MAPPED + 1) * SLAB, PAGES - 1, PAGES, u32::MAX]);
                if let Some(one) = part.tables[source].get_mut(place % count) {
                    *one = page;
                }
            }
            (6, part) => {
                let count = part.tokens.len();
                part.tokens[place % count] = self.random.number(&[IMAGE, IMAGE, 129_279, 129_280]);
            }
            (7, part) => part.drafts.extend(vec![5; 1 + place % 16]),
            (8, part) => part.tokens.push(7),
            (9, part) => {
                part.tokens.pop();
            }
            (10, _) => asked[which].prompt = self.random.number(&[0, 1, 100, 5000, 1 << 20]),
            (11, _) => work.kind = self.random.below(4),
            (12, _) => work.to = self.random.below(42),
            (13, _) => work.from = self.random.below(41),
            (14, part) => {
                let again = part.clone();
                work.parts.push(again);
                asked.push(asked[which]);
            }
            (15, part) => part.slot = self.random.number(&[0, 1, 5, 63, 64]),
            (16, _) => {
                let page = self.random.below((MAPPED + 1) * SLAB);
                let to = self.random.number(&[page, 1, PAGES]);
                work.copies.push(Copied { from: page, to });
            }
            _ => {
                asked.pop();
            }
        }
        self.pass(work, asked)
    }

    // ## What only `Stage` refuses

    /// Why `Stage` refuses an order that the mover takes. The names are for the table that `run` prints.
    fn reasons(&self, given: &Given) -> Vec<&'static str> {
        let seen = &self.seen;
        let mut all = Vec::new();
        let mut add = |holds: bool, reason| if holds { all.push(reason) };
        let branches = "slots with branches: `Join` comes first, or it finds other rows than it needs";
        let state = "a slot whose drafts are open, or whose window or last state lacks rows";
        match (&given.order, &given.work) {
            (Order::Cut { slots }, _) => {
                add(slots.iter().any(|cut| seen.in_fork(cut.slot)), branches);
                let kept = |cut: &Cut| cut.length == 0 && seen.slot(cut.slot).kept > 0;
                add(slots.iter().any(kept), "a slot with entries of another one is cut to nothing: `Reset` does that");
            }
            (Order::Reset { slots }, _) => add(slots.iter().any(|&slot| seen.in_fork(slot)), branches),
            (Order::Keep { slot, .. }, _) => {
                add(seen.in_fork(*slot), branches);
                add(seen.slot(*slot).unsure || !seen.has_all(*slot), state);
            }
            (Order::Branch { slot, .. }, _) => add(seen.slot(*slot).unsure || !seen.has_all(*slot), state),
            (Order::Restore { slot, .. } | Order::Replay { slot, .. }, _) => {
                add(seen.in_fork(*slot), branches);
                add(seen.slot(*slot).unsure, state);
            }
            (Order::Ahead { slot, .. }, _) => {
                add(seen.in_fork(*slot), branches);
                add(seen.slot(*slot).unsure, state);
                add(seen.slot(*slot).last > 0, "tokens that have run and are remembered: only the mover knows them");
            }
            (Order::Draft { slots, .. }, _) => {
                let lacks = |slot| seen.slot(slot).unsure || !seen.has_all(slot) || !seen.slot(slot).end;
                add(slots.iter().any(|one| seen.in_fork(one.slot)), branches);
                add(slots.iter().any(|one| lacks(one.slot)), state);
                add(slots.iter().any(|one| one.position != seen.slot(one.slot).length), "drafts after another row");
                add(slots.iter().any(|one| one.depth == 0 || one.position == 0), "no drafts, or no row before them");
            }
            (Order::Sample { slots }, _) => {
                let lacks = |slot| seen.slot(slot).unsure || !seen.has_all(slot) || !seen.slot(slot).end;
                add(slots.iter().any(|one| seen.in_fork(one.slot)), branches);
                add(slots.iter().any(|one| lacks(one.slot)), state);
                let next = |one: &Sampling| one.position + 1 == seen.slot(one.slot).length;
                add(!slots.iter().all(next), "a token after another row");
            }
            (Order::Redraw { .. } | Order::Weigh { .. }, _) => {
                let rows: Vec<Again> = match &given.order {
                    Order::Redraw { rows, .. } => rows.clone(),
                    Order::Weigh { rows, .. } => rows.iter().map(|of| of.again).collect(),
                    _ => Vec::new(),
                };
                let lacks = |slot| seen.slot(slot).unsure || !seen.has_all(slot) || !seen.slot(slot).end;
                let ends = || rows.iter().filter(|one| one.row.is_none());
                add(rows.iter().any(|one| one.row.is_some_and(|row| row >= seen.again)), "a row that the last pass didn't have");
                add(ends().any(|one| seen.in_fork(one.slot)), branches);
                add(ends().any(|one| lacks(one.slot)), state);
                add(ends().any(|one| one.position + 1 != seen.slot(one.slot).length), "a token after another row");
            }
            (Order::Run { as_shown, .. }, Some((work, asked))) => {
                let decodes = work.kind == Kind::Decode as u32;
                add(work.to < LAYERS as u32, "a chunk that stops where the engine never stops one");
                add(seen.forked.is_some(), "a pass beside branches that isn't theirs");
                let guesses = work.parts.iter().any(|part| !part.drafts.is_empty());
                add(!decodes && guesses, "drafts in a pass of prompts, which the engine never sends");
                let of = || work.parts.iter().zip(asked);
                let short = |part: &Rows| {
                    let known = seen.slot(part.slot);
                    let end = part.from + part.len() as u32;
                    let end = if part.from < known.kept { end.max(known.kept) } else { end };
                    let mut tables = part.tables.iter().enumerate();
                    tables.any(|(source, table)| table.len() * PAGE < entries(source, end as usize))
                };
                let holds = |part: &Rows| {
                    part.tables.iter().flatten().all(|page| seen.mapped.contains(&(page / SLAB)))
                };
                add(of().any(|(part, _)| short(part)), "a table without a page for each entry");
                add(of().any(|(part, _)| !holds(part)), "a page without memory");
                let left = |(part, asked): (&Rows, &Asked)| {
                    let known = seen.slot(part.slot);
                    known.whole > known.length && (decodes || asked.prompt < known.whole)
                };
                add(of().any(left), "rows are left out above that this prompt needs");
                add(of().any(|(part, _)| !seen.slot(part.slot).window), state);
                let alone = |part: &Rows| {
                    seen.slot(part.slot).last < part.from.min(BEFORE as u32) && part.tokens.first() == Some(&IMAGE)
                };
                add(of().any(|(part, _)| alone(part)), "a first token that looks up nothing before it, as 129264 does");
                let other = self.half.as_ref().is_some_and(|(_, old)| work.from > 0 && *old != *asked);
                add(other, "a chunk that goes on as part of another prompt");
                let end = |(part, asked): (&Rows, &Asked)| part.from + part.len() as u32 >= asked.prompt;
                add(!decodes && of().len() == 1 && !of().all(end), "the last chunk of a prompt that goes on after it");
                add(asked.len() != work.parts.len(), "a question for each part");
                let shows = |part: &Rows| {
                    let end = part.from.saturating_add(part.len() as u32);
                    seen.places(part.slot).any(|place| place.from < end && part.from < place.end)
                };
                let again = *as_shown && work.from > 0 && work.parts.iter().any(shows);
                add(again, "the rest of a chunk runs as its first layers did, whatever `as_shown` says");
            }
            _ => {}
        }
        all
    }

    // ## Both sides

    fn count(&mut self, what: String) {
        *self.counts.entry(what).or_default() += 1;
    }

    fn step(&mut self) -> Result<()> {
        let mut given = self.some_order();
        let wrong = self.random.one_in(4);
        if wrong {
            given = self.mistake(given);
        }
        let name = format!("{:?}", given.order);
        let name = name.split([' ', '{']).next().unwrap_or("").to_string();
        let short = match &given.work {
            Some((work, asked)) => {
                let part = |part: &Rows| {
                    let pages = part.tables.each_ref().map(Vec::len);
                    format!("{}@{}+{}+{} {pages:?}", part.slot, part.from, part.tokens.len(), part.drafts.len())
                };
                let parts: Vec<_> = work.parts.iter().map(part).collect();
                let prompts: Vec<_> = asked.iter().map(|one| one.prompt).collect();
                format!("Run kind {} layers {}..{} of {prompts:?}: {parts:?}", work.kind, work.from, work.to)
            }
            None => format!("{:.200}", format!("{:?}", given.order).replace(&format!(", sample: {SAMPLE:?}"), "")),
        };
        let (said, seen) = self.stage.ask(&given.order)?;
        self.orders.push(format!("{said:?} {short}"));
        match said {
            Said::NoMessage => self.count(format!("no message: {name}")),
            Said::Taken => {
                let order = Order::read(given.order.kind(), &given.order.words());
                match order.and_then(|order| self.mover.obey(order)) {
                    Ok(Answer::Full | Answer::Failed(_)) => return Err(Error::new("the mover has no memory")),
                    Ok(_) => self.count(format!("both take it: {name}")),
                    Err(error) => return Err(Error::new(format!("only `Stage` takes the last one: {error}"))),
                }
                self.taken(&given)?;
                self.seen = seen;
                if self.seen.half.is_none() {
                    self.half = None;
                }
            }
            Said::Refused => {
                let (mover, order) = (&mut *self.mover, Order::read(given.order.kind(), &given.order.words()));
                let taken = apart(|| order.and_then(|order| mover.obey(order)).is_ok())?;
                match (taken, self.reasons(&given).first()) {
                    (None, _) => self.count(format!("the mover panics: {name}")),
                    (Some(false), _) if wrong => self.count(format!("both refuse a mistake: {name}")),
                    (Some(false), _) => self.count(format!("both refuse it: {name}")),
                    (Some(true), Some(reason)) => self.count(format!("only the mover takes it: {name}: {reason}")),
                    (Some(true), None) => return Err(Error::new("only the mover takes the last one, and why?")),
                }
            }
        }
        Ok(())
    }

    fn taken(&mut self, given: &Given) -> Result<()> {
        if let (Order::Run { work: words, .. }, Some((work, asked))) = (&given.order, &given.work) {
            let kind = if work.kind == Kind::Decode as u32 { "that decodes" } else { "of a prompt" };
            if work.parts.iter().any(|part| part.tokens.contains(&IMAGE)) {
                self.count(format!("both take a pass {kind} with {IMAGE}"));
            }
            let shows = |part: &Rows| {
                let end = part.from + part.len() as u32;
                self.seen.places(part.slot).any(|place| place.from < end && part.from < place.end)
            };
            if work.parts.iter().any(shows) {
                self.count(format!("both take a pass {kind} with a picture"));
            }
            if matches!(given.order, Order::Run { as_shown: true, .. }) {
                self.count(format!("both take a pass {kind} that runs as if it had one"));
            }
            if work.parts.iter().any(|part| part.drafts.contains(&IMAGE)) {
                self.count(format!("both take a pass {kind} with {IMAGE} as a draft"));
            }
            self.known.follow(words)?;
            for part in &work.parts {
                self.tables.insert(part.slot, part.tables.clone());
            }
            if work.to < LAYERS as u32 {
                self.half = Some((work.clone(), asked.clone()));
            }
        }
        match &given.order {
            Order::Reset { slots } => slots.iter().for_each(|slot| drop(self.tables.remove(slot))),
            Order::Join { .. } => {
                let branches = self.seen.forked.take().map_or(Vec::new(), |forked| forked.branches);
                branches.iter().for_each(|one| drop(self.tables.remove(&one.slot)));
            }
            _ => {}
        }
        Ok(())
    }
}

/// What a copy of this process says, or nothing if it panics.
fn apart(run: impl FnOnce() -> bool) -> Result<Option<bool>> {
    let done = copied(|| match catch_unwind(AssertUnwindSafe(run)) {
        Ok(taken) => taken.into(),
        Err(_) => 2,
    })?;
    let mut status = 0;
    // SAFETY: it writes only to `status`.
    let ended = unsafe { libc::waitpid(done, &mut status, 0) };
    check!(ended == done, "a copy of this process is lost");
    Ok(match (libc::WIFEXITED(status), libc::WEXITSTATUS(status)) {
        (true, 0) => Some(false),
        (true, 1) => Some(true),
        _ => None,
    })
}

/// Runs something in a copy of this process, which ends with that number.
fn copied(run: impl FnOnce() -> i32) -> Result<libc::pid_t> {
    // SAFETY: there is only this thread. Those that read the weights have ended, and the stand-ins have none.
    match unsafe { libc::fork() } {
        0 => {
            let status = run();
            // SAFETY: it ends the copy at once. What this process has open isn't touched.
            unsafe { libc::_exit(status) }
        }
        child => {
            check!(child > 0, "no copy of this process");
            Ok(child)
        }
    }
}

fn one(mover: &mut Mover, program: &str, seed: u64) -> Result<(BTreeMap<String, u64>, Vec<String>, Result<()>)> {
    let mut stage = Stage::start(program)?;
    let mut seen = Seen::default();
    for order in first(0, "pack") {
        let (said, next) = stage.ask(&order)?;
        check!(said == Said::Taken, "`Stage` doesn't take {order:?}");
        seen = next;
    }
    let random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut run = Run {
        random, stage, mover, seen, known: Tables::new(PAGES, ROWS as usize), tables: BTreeMap::new(), half: None,
        next: 0, counts: BTreeMap::new(), orders: Vec::new(),
    };
    let done = (0..ORDERS).try_for_each(|_| run.step());
    let Run { stage, counts, orders, .. } = run;
    stage.end()?;
    Ok((counts, orders, done))
}

/// All runs. It fails if one of them does.
pub fn run(recorder: Recorder, pack: &str, out: &str, program: &str, runs: u64, seed: u64) -> Result<()> {
    let rank = std::env::var("DS41_RANK").ok().and_then(|rank| rank.parse().ok()).unwrap_or(0);
    let connect = Box::new(
        move |device: &Device, _: &Rc<Kernels>, rank: u32, _: usize| -> Result<(Rc<dyn Ring>, Rc<dyn Store>)> {
            let told = Rc::new(Told::new(recorder, rank, device)?);
            Ok((told.clone(), told))
        },
    );
    let mut mover = Mover::new(None, Ok(Connect { world: RANKS as u8, keep: Some(LEAST_FREE), now: connect }));
    for order in first(rank, pack) {
        check!(mover.obey(order)? == Answer::Done, "no memory");
    }
    let failed = |error: std::io::Error| Error::new(format!("{out}: {error}"));
    let path = |which: u64| format!("{out}.{which}");
    let mut left = 0;
    let wait = |left: &mut usize| -> Result<()> {
        let mut status = 0;
        // SAFETY: it writes only to `status`.
        check!(unsafe { libc::waitpid(-1, &mut status, 0) } > 0, "a run is lost");
        *left -= 1;
        Ok(())
    };
    for which in seed..seed + runs {
        if left == BESIDE {
            wait(&mut left)?;
        }
        copied(|| {
            let mut text = String::new();
            match one(&mut mover, program, which) {
                Ok((counts, orders, done)) => {
                    counts.iter().for_each(|(what, count)| text += &format!("{count} {what}\n"));
                    if let Err(error) = done {
                        let last = &orders[orders.len().saturating_sub(20)..];
                        text += &format!("BAD run {which}: {error}. The last orders:\n  {}\n", last.join("\n  "));
                    }
                }
                Err(error) => text += &format!("BAD run {which}: {error}\n"),
            }
            i32::from(std::fs::write(path(which), text).is_err())
        })?;
        left += 1;
    }
    while left > 0 {
        wait(&mut left)?;
    }
    let (mut counts, mut bad) = (BTreeMap::<String, u64>::new(), 0);
    for which in seed..seed + runs {
        let text = std::fs::read_to_string(path(which));
        let text = text.unwrap_or_else(|_| format!("BAD run {which} has said nothing\n"));
        std::fs::remove_file(path(which)).map_err(failed)?;
        for line in text.lines() {
            match line.split_once(' ') {
                Some((count, what)) if count.parse::<u64>().is_ok() => {
                    *counts.entry(what.into()).or_default() += count.parse::<u64>().unwrap_or(0);
                }
                _ => {
                    bad += u32::from(line.starts_with("BAD"));
                    if bad <= 5 {
                        println!("{line}");
                    }
                }
            }
        }
    }
    counts.iter().for_each(|(what, count)| println!("{count:8} {what}"));
    println!("{runs} runs, {} orders, {bad} bad", counts.values().sum::<u64>());
    check!(bad == 0, "{bad} runs are bad");
    Ok(())
}
