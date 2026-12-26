//! One rank of the ring on the CPU: `ring_rank RANK PORT SEED SCRIPT`.
//!
//! All four run on this computer, against the stand-in for libibverbs. With their addresses in `DS41_PEERS` they run on
//! four, with real cards. That tries the network before the engine starts, without a GPU: see `tests/try_ring.txt`.
//!
//! It does what `tests/trace/verbs/original.cpp` does with ds41-fast's ring, so ranks of both kinds can form one ring.
//! Only what a GPU does is written here: fill a slot, raise the flag, wait for the others' flags, and read. Each result
//! is compared with plain arithmetic on what all ranks sent, which anybody can compute.

mod cables;
mod net;
mod sockets;

use mover_ring::error::Result;
use mover_ring::hosts::{Candidate, ENTRY, ROW};
use mover_ring::layout::{Flag, fault, reached, slot_of};
use mover_ring::mesh::Mesh;
use mover_ring::rounds::{self, LAST_ROWS, ONE_PHASE, Piece, Route, both_rails, reads, route};
use mover_ring::slab::{Slab, is_up};
use sockets::Addresses;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Display;
use std::net::Ipv4Addr;
use std::path::Path;
use std::process::exit;
use std::sync::atomic::Ordering::{Relaxed, Release};
use std::time::{Duration, Instant};

const BAD_CALL: i32 = 2;
const STOPPED: i32 = 3;
const WRONG: i32 = 5;

/// Why a rank stops: what its process returns.
struct Stopped(i32);

thread_local! {
    /// For whoever has to find out why a rank stopped.
    static DOING: RefCell<String> = RefCell::new("the start".into());
}

fn doing(what: String) {
    DOING.replace(what);
}

/// What everybody knows everybody sends: a number for each rank, operation and place.
#[derive(Clone, Copy)]
struct Known {
    me: u64,
    seed: u64,
}

impl Known {
    fn mix(&self, op: u64, rank: u64, at: u64) -> u64 {
        let z = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(op.wrapping_mul(0xD1B5_4A32_D192_ED03))
            .wrapping_add(rank.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7))
            .wrapping_add(at.wrapping_mul(0xA076_1D64_78BD_642F));
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Mostly numbers of like size, so that the order of a sum matters. Now and then nothing, a huge one, or no number.
    fn real(&self, op: u64, rank: u64, at: u64) -> f32 {
        let z = self.mix(op, rank, at);
        f32::from_bits(match z >> 52 {
            0 => 0,
            1 => 0x7F00_0000 | (z as u32 & 0x8000_0000),
            2 => 0x7F80_0000,
            _ => (z as u32 & 0x807F_FFFF) | ((118 + (z >> 40) % 12) as u32) << 23,
        })
    }

    fn rounded(&self, op: u64, at: u64) -> u16 {
        rounded((self.real(op, 0, at) + self.real(op, 1, at)) + (self.real(op, 2, at) + self.real(op, 3, at)))
    }

    fn byte(&self, op: u64, rank: u64, at: u64) -> u8 {
        (self.mix(op, rank, at / 8) >> (8 * (at % 8))) as u8
    }

    fn bytes(&self, op: u64, rank: u64, count: u64) -> Vec<u8> {
        (0..count).map(|at| self.byte(op, rank, at)).collect()
    }

    fn stop(&self, why: &str, code: i32) -> ! {
        println!("rank {} stops: {why} ({})", self.me, DOING.with_borrow(String::clone));
        // This ends all that the rank has begun, as an error in the mover does.
        std::panic::resume_unwind(Box::new(Stopped(code)))
    }

    fn need<T>(&self, result: Result<T>) -> T {
        result.unwrap_or_else(|error| self.stop(&error.0, STOPPED))
    }

    fn same(&self, got: &[u8], expected: impl Iterator<Item = u8>, what: &str) {
        if !got.iter().copied().eq(expected) {
            self.stop(what, WRONG);
        }
    }
}

fn rounded(sum: f32) -> u16 {
    let bits = sum.to_bits();
    if sum.is_nan() { 0x7FFF } else { ((u64::from(bits) + 0x7FFF + u64::from(bits >> 16 & 1)) >> 16) as u16 }
}

struct Pending {
    number: u64,
    seq: u64,
    op: u32,
    count: u64,
    width: u64,
    flags: u32,
}

/// What the kernels do.
struct Gpu<'a> {
    known: Known,
    slab: &'a Slab,
    /// Whether each rank has cables to its neighbours only.
    cables: bool,
    pending: VecDeque<Pending>,
    /// Slots that the kernels are done with: the operation, and how many bytes went out and were added up.
    spent: RefCell<Vec<(u64, usize, usize)>>,
    order: u64,
    /// From the script's line `silent RANK` on, the last wave of each operation of this rank never gets ready.
    silent: bool,
}

impl Gpu<'_> {
    fn until(&self, what: &str, ready: impl Fn() -> bool) {
        let start = Instant::now();
        while !ready() {
            self.known.need(self.slab.is_well());
            if start.elapsed() > Duration::from_secs(20) {
                // A kernel that has waited too long raises the fault too.
                self.slab.stop_for(fault::TOO_LATE);
                let why = self.slab.is_well().err().map_or_else(String::new, |error| error.0);
                self.known.stop(&format!("{what}: {why}"), STOPPED);
            }
            self.spoil();
            std::thread::yield_now();
        }
    }

    /// Once a slot's writes have ended, the next kernels may fill it. So whatever is there must not matter any more.
    fn spoil(&self) {
        self.spent.borrow_mut().retain(|&(seq, out, sums)| {
            let at = slot_of(seq);
            if !is_up(&self.slab.slot(at).sent.0, seq) {
                return true;
            }
            // SAFETY: the slab checked the ranges. The slot's credit is up and its next flag isn't, so nobody else uses
            // them.
            unsafe {
                self.slab.outgoing(at, 0..out).write_bytes(0xEE, out);
                self.slab.sums(at, 0..sums).write_bytes(0xEE, sums);
            }
            false
        });
    }

    /// Fills a part of what goes out.
    fn fill(&self, slot: usize, start: u64, bytes: impl ExactSizeIterator<Item = u8>) {
        let to = self.slab.outgoing(slot, start as usize..start as usize + bytes.len());
        for (i, byte) in bytes.enumerate() {
            // SAFETY: `outgoing` checked the range. The slot's credit is up and its flag isn't, so nobody else uses it.
            unsafe { to.add(i).write(byte) };
        }
    }

    fn fill_reals(&self, slot: usize, start: u64, number: u64, from: u64, count: u64) {
        let reals: Vec<u8> =
            (from..from + count).flat_map(|at| self.known.real(number, self.known.me, at).to_ne_bytes()).collect();
        self.fill(slot, start, reals.into_iter());
    }

    fn begin(&mut self, number: u64, op: u32, count: u64, width: u64, extra: u32, flags: u32) {
        let (me, control) = (self.known.me, self.slab.control());
        let seq = control.begun.load(Relaxed) + 1;
        let at = slot_of(seq);
        let slot = self.slab.slot(at);
        doing(format!("begins line {number}, operation {seq}"));
        if seq > 3 {
            self.until("no place", || is_up(&slot.sent.0, seq - 3));
            self.spoil();
        }
        control.begun.store(seq, Release);
        slot.request.op.store(op, Relaxed);
        slot.request.flags.store(flags, Relaxed);
        slot.request.items.store(count, Relaxed);
        slot.request.width.store(width as u32, Relaxed);
        slot.request.extra.store(extra, Relaxed);
        match op {
            1 | 3 => self.fill_reals(at, 0, number, 0, count),
            4 => self.fill(at, 0, self.known.bytes(number, me, 4 * count * width).into_iter()),
            6 => (0..3).for_each(|k| self.fill_reals(at, 4 * k * count, number, (me ^ (k + 1)) * count, count)),
            7 => self.fill(at, 0, self.known.bytes(number, me, 2 * count).into_iter()),
            8 => self.fill(at, 0, self.known.bytes(number, me, count).into_iter()),
            _ => {}
        }
        slot.ready.0.store(seq, Release);
        if self.in_pairs(op, count, flags) {
            self.add_pairs(seq, count, flags);
        }
        if op >= 10 {
            let waves = if op == 12 { 2 } else { 4 };
            let mut order = [0, 1, 2, 3];
            for i in (1..waves).rev() {
                self.order = self.order.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                order.swap(i, (self.order >> 33) as usize % (i + 1));
            }
            let each = count / waves as u64;
            for wave in &order[..waves - usize::from(self.silent)] {
                self.fill_reals(at, 4 * *wave as u64 * each, number, *wave as u64 * each, each);
                slot.wave_ready[*wave].0.store(seq, Release);
            }
        }
        self.pending.push_back(Pending { number, seq, op, count, width, flags });
    }

    fn in_pairs(&self, op: u32, count: u64, flags: u32) -> bool {
        let len = 4 * count;
        op == 6 && route(op, flags, len, len > ONE_PHASE, self.cables) == Route::InPairs
    }

    /// Adds what the partner has for its opposite rank to this rank's numbers for the same one, which go out then.
    fn add_pairs(&self, seq: u64, count: u64, flags: u32) {
        let (me, at) = (self.known.me, slot_of(seq));
        let slot = self.slab.slot(at);
        let both = both_rails(flags, 4 * count, self.cables);
        for (second, raised) in [(false, &slot.wave_came[1][0]), (true, &slot.came[1])] {
            self.until("no numbers from the partner", || {
                is_up(&raised[0].0, seq) && (!both || is_up(&raised[1].0, seq))
            });
            let Piece { from, at: there, len } = rounds::part(Piece { from: 8 * count, at: 0, len: 4 * count }, second);
            let range = |start: u64| start as usize..(start + len) as usize;
            let own = self.slab.outgoing(at, range(from)).cast::<f32>();
            let its = self.slab.incoming(at, 1, range(there)).cast::<f32>();
            for i in 0..len as usize / 4 {
                // SAFETY: the slab checked both ranges. The flags say that the partner's numbers are there. Nobody reads
                // this rank's before their flag is up.
                unsafe {
                    let (own, its) = (own.add(i), its.add(i).read());
                    own.write(if me % 2 == 0 { own.read() + its } else { its + own.read() });
                }
            }
            if !(self.silent && second) {
                slot.wave_ready[usize::from(second)].0.store(seq, Release);
            }
        }
    }

    fn finish(&mut self) {
        let Some(Pending { number, seq, op, count, width, flags }) = self.pending.pop_front() else { return };
        let (known, me, at) = (self.known, self.known.me, slot_of(seq));
        doing(format!("waits for line {number}, operation {seq}"));
        let slot = self.slab.slot(at);
        let waves = match op {
            0..10 => 1,
            12 => 2,
            _ => 4,
        };
        let (quarter, each) = (count / 16 * 4, count / waves);
        let sums = op == 3 || op >= 11;
        let in_pairs = self.in_pairs(op, count, flags);
        for wave in 0..waves {
            if sums {
                let flag = if op == 3 { &slot.summed } else { &slot.wave_summed[wave as usize] };
                self.until("no sums", || is_up(&flag.0, seq));
            }
            for from in 0..4 {
                let bytes = match op {
                    1 | 6 => 4 * count,
                    3 => 2 * if from == 3 { count - 3 * quarter } else { quarter },
                    4 => count * width,
                    7 => 2 * count,
                    8 => count,
                    10 => 4 * each,
                    _ => each / 2,
                };
                let start = if op < 10 { 0 } else { (wave * bytes) as usize };
                let range = start..start + bytes as usize;
                let place = if from == me {
                    if !sums {
                        continue;
                    }
                    self.slab.sums(at, range)
                } else {
                    let area = (from ^ me) as usize - 1;
                    let raised: &[Flag; 2] =
                        if op < 10 { &slot.came[area] } else { &slot.wave_came[area][wave as usize] };
                    let both = flags & 1 != 0 && bytes >= self.slab.control().both_rails_from.load(Relaxed);
                    self.until("nothing came", || is_up(&raised[0].0, seq) && (!both || is_up(&raised[1].0, seq)));
                    self.slab.incoming(at, area, range)
                };
                if op == 8 && self.cables && flags & LAST_ROWS != 0 && !reads(me as u32, from as u32) {
                    continue;
                }
                // SAFETY: the slab checked the range. The flags say that all bytes are there, and nobody writes to them
                // again before this rank has asked for three more operations.
                let got = unsafe { std::slice::from_raw_parts(place, bytes as usize) };
                let reals = |first: u64| {
                    (first..first + bytes / 4).flat_map(move |i| known.real(number, from, i).to_ne_bytes())
                };
                match op {
                    _ if sums => {
                        let first = if op == 3 { from * quarter } else { wave * each + from * each / 4 };
                        let sums = (first..first + bytes / 2).flat_map(|i| known.rounded(number, i).to_ne_bytes());
                        known.same(got, sums, "wrong sums");
                    }
                    1 => known.same(got, reals(0), "wrong numbers"),
                    // The partner's numbers for the opposite rank, which went into a sum.
                    6 if in_pairs && from == me ^ 2 => {}
                    6 if in_pairs && from == me ^ 3 => {
                        self.until("nothing came", || {
                            let raised = &slot.came[0];
                            let both = both_rails(flags, bytes, self.cables);
                            is_up(&raised[0].0, seq) && (!both || is_up(&raised[1].0, seq))
                        });
                        let number_at = |area: usize, i: usize| {
                            let place = self.slab.incoming(at, area, 4 * i..4 * i + 4).cast::<f32>();
                            // SAFETY: as above. The partner's numbers are there too.
                            unsafe { place.read() }
                        };
                        let sum = |i: u64| {
                            let (own, its) = (known.real(number, me, me * count + i), number_at(0, i as usize));
                            let pair = if me % 2 == 0 { own + its } else { its + own };
                            let other = number_at(2, i as usize);
                            rounded(if me < 2 { pair + other } else { other + pair })
                        };
                        if (0..count).any(|i| sum(i) != known.rounded(number, me * count + i)) {
                            known.stop("wrong sums in pairs", WRONG);
                        }
                    }
                    6 => known.same(got, reals(me * count), "wrong numbers"),
                    10 => known.same(got, reals(wave * each), "wrong numbers"),
                    4 => known.same(
                        got,
                        (me * bytes..(me + 1) * bytes).map(|i| known.byte(number, from, i)),
                        "wrong bytes",
                    ),
                    _ => known.same(got, (0..bytes).map(|i| known.byte(number, from, i)), "wrong bytes"),
                }
            }
        }
        if self.silent {
            // A stream would stand still here too, until the ring stops.
            self.until("nobody missed its own numbers", || false);
        }
        if self.slab.fault() != 0 {
            known.stop("fault", STOPPED);
        }
        let out = match op {
            4 => 4 * count * width,
            6 => 12 * count,
            7 => 2 * count,
            8 => count,
            _ => 4 * count,
        };
        let added = match op {
            3 => 2 * if me == 3 { count - 3 * quarter } else { quarter },
            11.. => count / 2,
            _ => 0,
        };
        self.spent.borrow_mut().push((seq, out as usize, added as usize));
        self.spoil();
    }
}

/// An exchange between the CPUs.
fn hosts(known: Known, mesh: &mut Mesh, number: u64, what: &str, n: [u64; 2]) {
    let me = known.me;
    match what {
        "gather" | "scatter" => {
            // Each block of 64 numbers belongs to one rank. All others have nothing there.
            let value = |i: u64| (known.mix(number, 5, i) as u16).to_ne_bytes();
            let mine = |i: u64| if known.mix(number, 9, i / 64) % 4 == me { value(i) } else { [0; 2] };
            let mut all: Vec<u8> = (0..n[0]).flat_map(mine).collect();
            let range = if what == "gather" { 0..n[0] } else { me * (n[0] / 4)..(me + 1) * (n[0] / 4) };
            known.need(
                mesh.hosts(|hosts| if what == "gather" { hosts.gather(&mut all) } else { hosts.scatter(&mut all) }),
            );
            known.same(&all[2 * range.start as usize..2 * range.end as usize], range.flat_map(value), "wrong gather");
        }
        "sparse" => {
            let count = |from: u64, to: u64| {
                if known.mix(number, from, to).is_multiple_of(5) {
                    0
                } else {
                    known.mix(number, from, to + 4) % (n[0] + 1)
                }
            };
            let entries =
                |from: u64, to: u64| known.bytes(number.wrapping_add(to << 32), from, ENTRY as u64 * count(from, to));
            let out = std::array::from_fn(|to| if to as u64 == me { Vec::new() } else { entries(me, to as u64) });
            let mut got: [Vec<u8>; 4] = Default::default();
            known.need(mesh.hosts(|hosts| {
                hosts.sparse(&out, n[0], |rank, some| {
                    got[rank as usize].extend_from_slice(some);
                    Ok(())
                })
            }));
            for from in (0..4).filter(|from| *from != me) {
                known.same(&got[from as usize], entries(from, me).into_iter(), "wrong sparse entries");
            }
        }
        "compact" => {
            let row = |i: u64| (0..ROW as u64).map(move |b| known.byte(number, 5, ROW as u64 * i + b));
            let mine = (0..n[0]).filter(|i| known.mix(number, 9, *i) % n[1] == me);
            let mine: Vec<u8> = mine.flat_map(|i| (i as u32).to_le_bytes().into_iter().chain(row(i))).collect();
            let mut all = vec![0; ROW * n[0] as usize];
            known.need(mesh.hosts(|hosts| hosts.compact(&mine, &mut all)));
            known.same(&all, (0..n[0]).flat_map(row), "wrong rows");
        }
        "best" => {
            let candidate = |rank: u64, i: u64| Candidate {
                score: (known.mix(number, rank, i) % 3) as f64,
                token: (rank * 1000 + known.mix(number, rank + 4, i) % 1000) as i32,
            };
            let mut best: Vec<Candidate> = (0..n[0]).map(|i| candidate(me, i)).collect();
            known.need(mesh.hosts(|hosts| hosts.best(&mut best)));
            for (i, found) in (0..).zip(&best) {
                let all = [0, 1, 2, 3].map(|rank| candidate(rank, i));
                let top = all.into_iter().reduce(|a, b| if (b.score, -b.token) > (a.score, -a.token) { b } else { a });
                if top != Some(*found) {
                    known.stop("wrong best", WRONG);
                }
            }
        }
        "small" => {
            let mine = known.bytes(number, me, n[0]);
            let all = known.need(mesh.hosts(|hosts| hosts.small(&mine)));
            known.same(&all, (0..4).flat_map(|rank| known.bytes(number, rank, n[0])), "wrong small bytes");
        }
        "message" => {
            // Rank 0 tells the others something over the queue pair for messages.
            let (text, seq) = (known.bytes(number, 0, n[0]), n[1] as u32);
            let slab = mesh.slab().clone();
            if me == 0 {
                for rank in 1..4 {
                    // Nobody answers here, but a barrier follows long before the window is full.
                    known.need(mesh.answered(rank));
                    known.need(mesh.send(rank, &text, seq));
                }
                for rank in 1..4 {
                    known.need(mesh.sent(rank, seq));
                }
            } else {
                let (mut got, start) = (Vec::new(), Instant::now());
                while !known.need(mesh.take(0, seq, &mut got)) {
                    if slab.fault() != 0 {
                        known.stop(&format!("fault {}", slab.fault()), STOPPED);
                    }
                    if start.elapsed() > Duration::from_secs(20) {
                        known.stop("no message came", STOPPED);
                    }
                    std::thread::yield_now();
                }
                known.same(&got, text.into_iter(), "a wrong message");
            }
        }
        _ => known.stop("unknown line", BAD_CALL),
    }
}

fn main() {
    let Err(why) = std::panic::catch_unwind(run) else { return };
    exit(why.downcast_ref::<Stopped>().map_or(101, |stopped| stopped.0))
}

/// The four addresses, separated by commas. As the engine uses the port of each, only PORT and those behind it are used.
fn addresses(peers: &str) -> Option<[Ipv4Addr; 4]> {
    let ranks = peers.split(',').map(|peer| peer.split(':').next().unwrap_or("").trim().parse().ok());
    ranks.collect::<Option<Vec<_>>>()?.try_into().ok()
}

/// On a Spark a file that wasn't copied is a likely mistake, so it says which one.
fn refuse(why: impl Display) -> ! {
    eprintln!("ring_rank: {why}\nusage: ring_rank RANK PORT SEED SCRIPT");
    exit(BAD_CALL)
}

fn run() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [me, port, seed, script] = &arguments[..] else { refuse("it takes four arguments") };
    let (Ok(me @ 0..4), Ok(port), Ok(seed)) = (me.parse::<u32>(), port.parse(), seed.parse()) else {
        refuse("RANK is 0 to 3, and PORT and SEED are numbers")
    };
    let script = std::fs::read_to_string(script).unwrap_or_else(|error| refuse(format_args!("{script}: {error}")));
    let known = Known { me: u64::from(me), seed };
    let ranks = std::env::var("DS41_PEERS").map_or(Some([Ipv4Addr::LOCALHOST; 4]), |peers| addresses(&peers));
    let Some(ranks) = ranks else { known.stop("DS41_PEERS has to be four addresses like 10.0.0.1:29610", BAD_CALL) };
    let addresses = Addresses { ranks, port };
    let slab = known.need(Slab::ordinary(me));
    // As in the original, a map says that there is no switch, and an empty name is none.
    let map = std::env::var_os("DS41_SPARKNET_MAP").filter(|map| !map.is_empty());
    let cables = map.is_some();
    let connected = match map {
        Some(map) => cables::connect(me, &addresses, 43, slab, Path::new(&map)),
        None => sockets::connect(me, &addresses, 43, slab),
    };
    let (mut mesh, sockets) = known.need(connected);
    let slab = mesh.slab().clone();
    let mut gpu = Gpu {
        known,
        slab: &slab,
        cables,
        pending: VecDeque::new(),
        spent: RefCell::default(),
        order: seed,
        silent: false,
    };
    let mut number = 0;
    for line in script.lines() {
        let mut words = line.split_whitespace();
        let what = words.next().unwrap_or("");
        let mut n = [0u64; 6];
        for (value, word) in n.iter_mut().zip(words) {
            *value = word.parse().unwrap_or_else(|_| known.stop("a bad line", BAD_CALL));
        }
        number += 1;
        // So many operations may still be open: their results are read later.
        let open = match what {
            "gpu" => n[5],
            "nap" => n[2],
            _ => 0,
        };
        while gpu.pending.len() as u64 > open {
            gpu.finish();
        }
        doing(format!("line {number}"));
        if what == "silent" {
            gpu.silent = n[0] == u64::from(me);
        } else if what == "nap" {
            // Rank n[0] does nothing for so many milliseconds, or all of them if that is 4.
            if n[0] == u64::from(me) || n[0] == 4 {
                std::thread::sleep(Duration::from_millis(n[1]));
            }
        } else if what == "gpu" {
            gpu.begin(number, n[0] as u32, n[1], n[2], n[3] as u32, n[4] as u32);
        } else {
            hosts(known, &mut mesh, number, what, [n[0], n[1]]);
        }
    }
    while !gpu.pending.is_empty() {
        gpu.finish();
    }
    known.need(mesh.hosts(|hosts| hosts.small(&1u64.to_le_bytes())));
    known.need(mesh.drain());
    if let Some(late) = slab.late() {
        known.stop(&format!("all has come, but it is said to be late: {late}"), WRONG);
    }
    known.need(sockets.meet(Instant::now() + Duration::from_secs(20)));
    let counts = mesh.counts();
    assert!(reached(counts.operations, slab.control().begun.load(Relaxed)));
    drop(mesh.close());
    println!("rank {me}: {number} lines, {} operations, {} writes, all as computed", counts.operations, counts.writes);
}
