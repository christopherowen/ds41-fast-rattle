//! A thread in place of the other three ranks. It waits for each bell that a kernel rings, looks at what the kernel has
//! left in the ring's memory, and answers so that the kernels that wait go on.
//!
//! The answers are always the same. The sums of all ranks are 0, as if one of the others had this rank's numbers with
//! the other sign. So the streams keep their direction, and each layer gets the same rows. In a gather or a swap, the
//! others send what this rank sends.
//!
//! If the ranks share the rows, a sum goes to the rank that has the row, and the numbers for its own rows never leave a
//! rank. But all rows are of the same token then, so what this rank sends for a row of another one is the same.
//!
//! What is wrong with a bell:
//! - It doesn't come. Then the thread stops the ring, so that all kernels that wait end.
//! - It comes too early. The memory is full of `EMPTY` before each send. So a number that isn't there yet shows, if the
//!   CPU gets to it before the kernel does.
//! - Something still changes after it. The bytes stay for two more sends, and until then they have to be as they were
//!   at the bell.

use crate::NEAR;
use mover::model::RANKS;
use mover_common::memory::before_gpu_sees;
use mover_ring::layout::{Flag, PEERS, SLOTS, Slot, fault, slot_of};
use mover_ring::rounds::{Job, Piece, ROOM, check, partner};
use mover_ring::slab::{Slab, is_up, raise};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// What no kernel sends as a float, nor as two bf16: a NaN.
const EMPTY: u32 = 0xFFAD_BE11;

/// A send that has to come.
#[derive(Clone, Debug, PartialEq)]
pub struct Due {
    /// The kernels that send.
    pub kernels: String,
    pub layer: usize,
    pub rows: usize,
    /// What they ask for: the kind of the operation, and how many items.
    pub op: u32,
    pub items: u64,
    /// The columns of the rows that this has, if it has rows.
    pub what: What,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum What {
    /// A quarter of the rows' queries, and then one of their keys.
    Queries,
    /// What attention makes of rows, from this one on.
    Attended(usize),
    /// What the experts make of them.
    Made(usize),
    /// Something of the drafter. Only its bells count.
    Drafted,
}

/// A send that came.
pub struct Came {
    /// If it was known before.
    pub due: Option<Due>,
    pub op: u32,
    /// The bytes as they were at the bell, if it was known. Those that the kernel doesn't send are 0.
    pub bytes: Vec<u8>,
}

/// How many rows of a prompt each rank has.
pub struct Dealt(pub [usize; RANKS]);

/// The bytes of a row in the gathers of layers that deal the rows by turns: keys, queries with keys, the entries that a
/// row has chosen, and what the experts get.
const GATHERED: [usize; 4] = [528, 1856, 2064, 5328];
/// And in the swaps, in which each rank gives the others what its heads have made of their rows.
const SWAPPED: usize = 2112;

/// The first thing that was wrong in this pass, for whoever ends a pass that hangs.
pub static NOTED: Mutex<Option<String>> = Mutex::new(None);

/// What is asked of the thread.
enum Ask {
    /// These sends have to come in this order. Unless it is `only` these, others may come between them. `pass` is a
    /// name for messages.
    Expect { due: Vec<Due>, dealt: Vec<Dealt>, only: bool, pass: String },
    /// The pass has ended. All that came, or what is wrong.
    Settle,
}

pub struct Others {
    ask: Sender<Ask>,
    said: Receiver<Result<Vec<Came>, String>>,
    slab: Arc<Slab>,
    thread: Option<JoinHandle<()>>,
}

impl Others {
    /// Starts the thread. It waits for a bell for `patience`. With `numbers` it looks whether all of them are there.
    pub fn start(slab: Arc<Slab>, me: u32, patience: Duration, numbers: bool) -> Result<Self, String> {
        let (ask, asked) = channel();
        let (say, said) = channel();
        for at in 0..SLOTS {
            fill(slab.outgoing(at, 0..ROOM as usize), ROOM as usize);
        }
        before_gpu_sees();
        let mut worker = Worker {
            slab: Arc::clone(&slab),
            me,
            patience,
            numbers,
            held: [const { None }; SLOTS],
            due: VecDeque::new(),
            dealt: Vec::new(),
            only: true,
            pass: String::new(),
            came: Vec::new(),
            last: None,
            runs: false,
            since: Instant::now(),
            wrong: None,
        };
        let thread = std::thread::Builder::new().name("others".into()).spawn(move || worker.run(&asked, &say));
        let thread = Some(thread.map_err(|error| format!("can't start a thread: {error}"))?);
        Ok(Self { ask, said, slab, thread })
    }

    /// Says which sends the next kernels have to make, and whether they make `only` these. `dealt` has the rows of the
    /// ranks in the layers in which some have one less than others.
    pub fn expect(&self, due: Vec<Due>, dealt: Vec<Dealt>, only: bool, pass: &str) {
        // If the thread has ended, `settle` says so.
        let _ = self.ask.send(Ask::Expect { due, dealt, only, pass: pass.into() });
    }

    /// After all kernels have ended. What came, or the first thing that was wrong.
    pub fn settle(&self) -> Result<Vec<Came>, String> {
        let _ = self.ask.send(Ask::Settle);
        self.said.recv().unwrap_or_else(|_| Err("the thread for the other ranks has ended".into()))
    }
}

impl Drop for Others {
    fn drop(&mut self) {
        // Whatever still waits for the ring ends.
        self.slab.stop_for(fault::SHUTDOWN);
        let (ask, _) = channel();
        drop(std::mem::replace(&mut self.ask, ask));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Bytes that went out, and stay until the slot is free again.
struct Held {
    seq: u64,
    name: String,
    parts: Vec<(Range<usize>, Vec<u8>)>,
}

struct Worker {
    slab: Arc<Slab>,
    me: u32,
    patience: Duration,
    numbers: bool,
    held: [Option<Held>; SLOTS],
    due: VecDeque<Due>,
    dealt: Vec<Dealt>,
    only: bool,
    pass: String,
    came: Vec<Came>,
    last: Option<String>,
    /// Whether a pass runs, and since when nothing has come.
    runs: bool,
    since: Instant,
    /// The first thing that was wrong.
    wrong: Option<String>,
}

impl Worker {
    fn run(&mut self, asked: &Receiver<Ask>, say: &Sender<Result<Vec<Came>, String>>) {
        let (mut seq, mut looks) = (1u64, 0u32);
        let slab = Arc::clone(&self.slab);
        loop {
            if self.is_fine() && is_up(&slab.slot(slot_of(seq)).ready.0, seq) {
                if let Err(what) = self.serve(seq) {
                    self.stop(what);
                }
                seq += 1;
                continue;
            }
            looks = looks.wrapping_add(1);
            if !looks.is_multiple_of(64) {
                std::hint::spin_loop();
                continue;
            }
            // Between two passes there is nothing to look for.
            let ask = if self.runs {
                asked.try_recv().map_err(|error| error == TryRecvError::Disconnected)
            } else {
                asked.recv_timeout(Duration::from_millis(50)).map_err(|error| error == RecvTimeoutError::Disconnected)
            };
            match ask {
                Ok(Ask::Expect { due, dealt, only, pass }) => {
                    *NOTED.lock().unwrap_or_else(|error| error.into_inner()) = None;
                    (self.due, self.dealt, self.only, self.pass, self.last) = (due.into(), dealt, only, pass, None);
                    (self.runs, self.since) = (true, Instant::now());
                }
                Ok(Ask::Settle) => {
                    // The kernels have ended, so all bells that are to come have come.
                    while self.is_fine() && is_up(&slab.slot(slot_of(seq)).ready.0, seq) {
                        if let Err(what) = self.serve(seq) {
                            self.stop(what);
                        }
                        seq += 1;
                    }
                    self.runs = false;
                    let _ = say.send(self.settle(seq));
                }
                Err(true) => return,
                Err(false) => {}
            }
            if self.runs && self.is_fine() {
                self.late();
            }
        }
    }

    /// The last send of this pass.
    fn last(&self) -> &str {
        self.last.as_deref().unwrap_or("the start")
    }

    fn is_fine(&self) -> bool {
        self.slab.fault() == fault::NONE
    }

    /// Notes what is wrong, and stops the ring. Kernels that wait for it see that and end.
    fn stop(&mut self, what: String) {
        self.slab.note(what.clone());
        NOTED.lock().unwrap_or_else(|error| error.into_inner()).get_or_insert_with(|| what.clone());
        self.wrong.get_or_insert(what);
        self.slab.stop_for(fault::TOO_LATE);
    }

    /// Whose bell has to be the next one.
    fn next(&self) -> String {
        let after = format!("something after {}", self.last());
        match self.due.front().map(name) {
            Some(next) if self.only => next,
            Some(next) => format!("{next}, or {after}"),
            None => after,
        }
    }

    /// Whether the next bell is overdue.
    fn late(&mut self) {
        if self.since.elapsed() > self.patience && !(self.only && self.due.is_empty()) {
            let (next, patience) = (self.next(), self.patience.as_secs_f32());
            self.stop(format!("{next}: no bell for {patience:.1} s, neither `ready` nor a wave"));
        }
    }

    fn settle(&mut self, seq: u64) -> Result<Vec<Came>, String> {
        // Those that are still held are the last ones, in this order.
        for seq in seq.saturating_sub(SLOTS as u64)..seq {
            if let Err(what) = self.free(seq) {
                self.stop(what);
            }
        }
        let came = std::mem::take(&mut self.came);
        if let Some(what) = self.wrong.take() {
            return Err(what);
        }
        if !self.is_fine() {
            let (next, fault) = (self.next(), self.slab.fault());
            return Err(format!("{next}: no bell, and a kernel that waits has given up, with fault {fault}"));
        }
        if let Some(next) = self.due.front() {
            return Err(format!("{}: no bell, and all kernels have ended", name(next)));
        }
        Ok(came)
    }

    /// Looks at the bytes of a send for the last time, and gives its slot back.
    fn free(&mut self, seq: u64) -> Result<(), String> {
        let at = slot_of(seq);
        let Some(held) = self.held[at].take_if(|held| held.seq == seq) else { return Ok(()) };
        for (range, bytes) in &held.parts {
            let now = self.outgoing(at, range);
            if let Some(changed) = now.iter().zip(bytes).position(|(now, then)| now != then) {
                let count = now.iter().zip(bytes).filter(|(now, then)| now != then).count();
                let first = range.start + changed;
                return Err(format!("{}: {count} bytes changed after the bell, the first at {first}", held.name));
            }
            fill(self.slab.outgoing(at, range.clone()), range.len());
        }
        raise(&self.slab.slot(at).sent.0, seq);
        Ok(())
    }

    /// Bytes of a slot that go out, as they are now.
    fn outgoing(&self, at: usize, range: &Range<usize>) -> Vec<u8> {
        let mut bytes = vec![0; range.len()];
        // SAFETY: `outgoing` has checked the range. A kernel that writes there now is what this looks for: then some
        // bytes are old and some new, and any are fine for `u8`.
        unsafe { bytes.as_mut_ptr().copy_from(self.slab.outgoing(at, range.clone()), range.len()) };
        bytes
    }

    /// One operation, whose `ready` is up.
    fn serve(&mut self, seq: u64) -> Result<(), String> {
        // A send that waits for room needs the slot of the third one before it. What takes the bytes of that one ran on
        // the same stream before the send after it.
        if let Some(before) = seq.checked_sub(2) {
            self.free(before)?;
        }
        let (slab, at) = (Arc::clone(&self.slab), slot_of(seq));
        let slot = slab.slot(at);
        let request = &slot.request;
        let (op, items) = (request.op.load(Relaxed), request.items.load(Relaxed));
        let (width, extra) = (request.width.load(Relaxed), request.extra.load(Relaxed));
        let asked = format!("operation {op} with {items} items of {width} bytes and {extra}");
        let due = match self.due.front() {
            Some(next) if self.only || next.what == What::Drafted || (op, items) == (next.op, next.items) => {
                self.due.pop_front()
            }
            _ if self.only => return Err(format!("{}: {asked} comes, and nothing should", self.pass)),
            _ => None,
        };
        let name = due.as_ref().map_or_else(|| format!("{}: {asked}, after {}", self.pass, self.last()), name);
        if let Some(due) = &due && due.what != What::Drafted && (op, items) != (due.op, due.items) {
            return Err(format!("{name}: it asks for {asked}, and not for operation {} with {}", due.op, due.items));
        }
        self.last = Some(if due.is_some() { name.clone() } else { asked.clone() });
        let job = check(op, items, width, extra).ok_or_else(|| format!("{name}: {asked} makes no sense"))?;
        let waves = job.waves() as usize;
        let (mut rung, mut since) = ([false; 4], Instant::now());
        let mut held = Held { seq, name, parts: Vec::new() };
        while rung[..waves].contains(&false) {
            for wave in 0..waves {
                if !rung[wave] && (waves == 1 || is_up(&slot.wave_ready[wave].0, seq)) {
                    self.wave(slot, at, &job, wave, op, &mut held)?;
                    (rung[wave], since) = (true, Instant::now());
                }
            }
            if since.elapsed() > self.patience || !self.is_fine() {
                let list = |rang: bool| {
                    let which: Vec<_> = (0..waves).filter(|&wave| rung[wave] == rang).map(|w| w.to_string()).collect();
                    if which.is_empty() { "none".into() } else { which.join(", ") }
                };
                let why = if self.is_fine() { "" } else { ", and the kernel has stopped the ring" };
                return Err(format!(
                    "{}: no bell for wave {} of {waves} in {:.1} s{why}. `ready` came, and the bells of waves: {}",
                    held.name, list(false), since.elapsed().as_secs_f32(), list(true),
                ));
            }
            std::hint::spin_loop();
        }
        let end = held.parts.iter().map(|(range, _)| range.end).max().unwrap_or(0);
        let mut bytes = vec![0; if due.is_some() { end } else { 0 }];
        if due.is_some() {
            held.parts.iter().for_each(|(range, part)| bytes[range.clone()].copy_from_slice(part));
        }
        self.came.push(Came { due, op, bytes });
        self.held[at] = Some(held);
        self.since = Instant::now();
        Ok(())
    }

    /// The bell of a wave, or of all: takes what is there, answers for the others, and raises their flags.
    fn wave(&self, slot: &Slot, at: usize, job: &Job, wave: usize, op: u32, held: &mut Held) -> Result<(), String> {
        let number = wave as u32;
        let mut pieces: Vec<Range<usize>> = Vec::new();
        let mut add = |piece: Piece| {
            let range = piece.from as usize..(piece.from + piece.len) as usize;
            if !range.is_empty() && !pieces.contains(&range) {
                pieces.push(range);
            }
        };
        (0..PEERS as u32).for_each(|area| add(job.first(number, partner(self.me, area), area)));
        if job.has_sum() {
            add(job.first(number, self.me, 0));
        }
        let first = held.parts.len();
        held.parts.extend(pieces.into_iter().map(|range| (range.clone(), self.outgoing(at, &range))));
        // Bytes may be anything, but no number is `EMPTY`.
        if self.numbers && op != 8 && op != 4 {
            for (range, bytes) in &held.parts[first..] {
                let empty = |word: &[u8]| word == EMPTY.to_le_bytes();
                let count = bytes.chunks_exact(4).filter(|word| empty(word)).count();
                if let Some(from) = bytes.chunks_exact(4).position(|word| empty(word)) {
                    return Err(format!(
                        "{}: wave {wave} rang too early, or misses numbers: nothing is written at {count} of {} \
                         places, the first at byte {}",
                        held.name, bytes.len() / 4, range.start + 4 * from,
                    ));
                }
            }
        }
        let zeros = |to: *mut u8, len: u64| {
            // SAFETY: whoever gave `to` has checked that many bytes. The kernels read them after the flags below, and
            // are done with what was there before, since they have sent three operations later.
            unsafe { to.write_bytes(0, len as usize) }
        };
        if job.has_sum() {
            let own = job.second(number, self.me);
            zeros(self.slab.sums(at, span(own.from, own.len)), own.len);
        }
        for area in 0..PEERS {
            let peer = partner(self.me, area as u32);
            let piece = if job.has_sum() {
                job.second(number, peer)
            } else {
                // What it sends is what this rank sends to it.
                job.first(number, peer, area as u32)
            };
            let to = self.slab.incoming(at, area, span(piece.at, piece.len));
            if job.has_sum() || (matches!(op, 1 | 6 | 10) && area > 0) {
                zeros(to, piece.len);
                continue;
            }
            let mut from = self.outgoing(at, &span(piece.from, piece.len));
            match op {
                4 => self.repeat_last_row(&mut from, &[SWAPPED], peer),
                6 => repeat_first_row(&mut from),
                8 => self.repeat_last_row(&mut from, &GATHERED, self.me),
                _ => {}
            }
            // SAFETY: as for the zeros, and the bytes are in a list of their own.
            unsafe { to.copy_from_nonoverlapping(from.as_ptr(), from.len()) };
            if matches!(op, 1 | 6 | 10) {
                // The first of the others has the same numbers with the other sign.
                // SAFETY: these are the floats that were just written, and they start at a multiple of their size.
                let floats = unsafe { std::slice::from_raw_parts_mut(to.cast::<f32>(), from.len() / 4) };
                floats.iter_mut().for_each(|value| *value = -*value);
            }
        }
        let one = job.waves() == 1;
        let seq = held.seq;
        if job.has_sum() {
            raise(if one { &slot.summed.0 } else { &slot.wave_summed[wave].0 }, seq);
        }
        for area in 0..PEERS {
            let flags: &[Flag; 2] = if one { &slot.came[area] } else { &slot.wave_came[area][wave] };
            flags.iter().for_each(|flag| raise(&flag.0, seq));
        }
        Ok(())
    }
}

impl Worker {
    /// If `whose` rows in these bytes are one less than others have, the last one there is one that nobody has written.
    /// This makes it the one before. All rows are of the same token.
    fn repeat_last_row(&self, bytes: &mut [u8], widths: &[usize], whose: u32) {
        let short = |Dealt(rows): &Dealt| {
            let most = rows.iter().copied().max()?;
            let is_its = bytes.len().is_multiple_of(most) && widths.contains(&(bytes.len() / most));
            (is_its && rows[whose as usize] + 1 == most && most > 1).then_some(bytes.len() / most)
        };
        if let Some(width) = self.dealt.iter().find_map(short) {
            let end = bytes.len();
            bytes.copy_within(end - 2 * width..end - width, end - width);
        }
    }
}

/// Makes all rows of a band of floats the first one, if all but the last one are like it. The other rank may have a row
/// less than this one, and then zeros are sent for that. How many columns a band has isn't said, but the rows show it.
fn repeat_first_row(band: &mut [u8]) {
    const STEP: usize = 64 * size_of::<f32>();
    let float = |at: usize| f32::from_le_bytes(band[at..at + 4].try_into().expect("four bytes"));
    let is_like = |row: usize| (row..band.len() - row).step_by(4).all(|at| (float(at) - float(at - row)).abs() <= NEAR);
    let row = (STEP..=band.len() / 3).step_by(STEP).find(|&row| band.len().is_multiple_of(row) && is_like(row));
    if let Some(row) = row {
        let (first, others) = band.split_at_mut(row);
        others.chunks_exact_mut(row).for_each(|other| other.copy_from_slice(first));
    }
}

fn span(from: u64, len: u64) -> Range<usize> {
    from as usize..(from + len) as usize
}

fn name(due: &Due) -> String {
    let whose = if due.what == What::Drafted { " of the drafter" } else { "" };
    format!("{}, {} rows, layer {}{whose}", due.kernels, due.rows, due.layer)
}

/// Fills `len` bytes, which start at a multiple of 4 or not, with `EMPTY` as it stands at multiples of 4.
fn fill(to: *mut u8, len: usize) {
    let pattern = EMPTY.to_le_bytes();
    for at in 0..len {
        // SAFETY: the slab has checked the range. No kernel uses it now: its slot isn't free yet.
        unsafe { to.add(at).write(pattern[(to as usize + at) % 4]) };
    }
}

