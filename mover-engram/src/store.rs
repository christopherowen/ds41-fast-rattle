//! Brings the rows that a pass needs: `ExternalEngramStore` of `src/engine/07_engram_store.cuh`.
//!
//! Each layer has a thread that reads this rank's rows. The mover's own thread hands them their work, waits for the
//! rows of a pass, and exchanges them with the other ranks. So whatever all ranks do together is done by one thread, in
//! the order of the calls.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Error, Result};
use crate::files::{Hash, LAYERS, Table, name};
use crate::layer::{Entries, Layer, Lists};
use crate::rules::{
    Cache, FEW, Fetch, HEADS, Pass, Passes, Place, RANKS, Turn, budget, budget_for_world, find, share_range, turn,
};
use mover_disk::keep_awake::KeepAwake;
use mover_ring::cpu::stay_on;
use mover_ring::hosts::{ENTRY, Hosts, ROW};
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Advisory only. Separate rank processes each read a local SSD. Count concurrent
/// prefill bank reads, never the time they spend parked waiting for router IDs.
static BANK_READS: AtomicUsize = AtomicUsize::new(0);
static BANK_LAYER: AtomicUsize = AtomicUsize::new(usize::MAX);

pub fn idle_lookahead(ranks: u32) -> bool {
    ranks == 2 && std::env::var("DS41_ENGRAM_LOOKAHEAD").as_deref() == Ok("idle")
}

fn pace_l14(ranks: u32) -> bool {
    ranks == 2 && std::env::var("DS41_TP2_ENGRAM_PACE").as_deref() == Ok("1")
}

/// Tracking demand traffic does not request any speculative Engram work.
pub fn track_bank_reads(ranks: u32) -> bool {
    idle_lookahead(ranks) || pace_l14(ranks)
}

#[must_use]
pub struct BankRead(());

impl BankRead {
    pub fn begin() -> Self {
        Self::begin_at(usize::MAX)
    }

    pub fn begin_at(layer: usize) -> Self {
        BANK_LAYER.store(layer, Ordering::Relaxed);
        BANK_READS.fetch_add(1, Ordering::Release);
        Self(())
    }
}

impl Drop for BankRead {
    fn drop(&mut self) {
        BANK_READS.fetch_sub(1, Ordering::Relaxed);
    }
}

fn defer_bulk(idle_only: bool, next: Turn) -> bool {
    idle_only && next == Turn::Later && BANK_READS.load(Ordering::Relaxed) != 0
}

// Match may_wait_for_experts in ds41_engram_read_rings.hpp. Give each of
// layers 1..12 a twelfth of the runs. A late ticket must catch up immediately.
fn may_yield(done: usize, total: usize, layer: usize) -> bool {
    layer <= 12 && done * 12 >= total * layer
}

// Budget per ticket, not per slab. A stalled bank cannot hold the worker for
// another interval every time the 16 MiB slab is refilled.
const PACE_BUDGET: Duration = Duration::from_millis(300);

fn yield_to_bank(parked: &mut Duration, should_wait: impl Fn() -> bool) {
    if *parked >= PACE_BUDGET || !should_wait() {
        return;
    }
    let start = Instant::now();
    let left = PACE_BUDGET - *parked;
    while start.elapsed() < left && should_wait() {
        std::thread::sleep(Duration::from_micros(50));
    }
    *parked += start.elapsed();
}

/// A token and the three before it, the nearest one first.
pub type Four = [u32; 4];

/// Bytes of the rows of a token.
pub const TOKEN: usize = HEADS * ROW;
/// The CPUs of the two threads: `DS41_ENGRAM_PF_PIN`.
const CPUS: [usize; 2] = [7, 8];
/// For how many tokens rows are read ahead before the thread looks whether a pass needs it. That is about 1,200 rows of
/// this rank's disk.
const SLICE: usize = 192;
/// How many calls of `ahead` may wait, short ones and long ones. If there are more, the disk can't keep up, and the
/// oldest is left out: its rows are read when a pass fetches them.
const WAITING: [usize; 2] = [16, 4];
/// How long nothing may be read while a pass waits. The disk has 15 s for each batch, and a failed one is read again.
const PATIENCE: Duration = Duration::from_secs(40);

/// Where rows go that the GPU then copies: one place for each layer and kind of pass. The rows stay there until the
/// next pass of that kind.
pub trait Staging {
    /// Lets `fill` write the first `len` bytes of a place, once the GPU has read what was there.
    fn write(&mut self, late: bool, prompt: bool, len: usize, fill: Fill<'_>) -> Result<()>;
}

pub type Fill<'a> = &'a mut dyn FnMut(&mut [u8]) -> Result<()>;

/// Where the rows are that a fetch has brought.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// Whether they are in the place for prompts.
    pub prompt: bool,
    /// Which tokens of the block have their rows there: all, or those that this rank works on.
    pub tokens: Range<usize>,
    /// How many tokens have their rows before them in that place.
    pub from: usize,
}

/// A prompt's pass.
struct Prompt {
    fours: Vec<Four>,
    pass: Pass,
    layers: [Share; 2],
}

/// What a layer's exchange brings.
#[derive(Default)]
struct Share {
    ticket: u64,
    /// The numbers of the rows that come from each rank, in order. Empty if every rank gets all rows.
    expected: [Vec<u32>; 4],
    /// The most rows that one rank sends to another.
    most: u64,
}

/// Tokens whose rows are needed later, and how many of them have theirs.
struct Later {
    fours: Arc<[Four]>,
    read: usize,
}

/// Successful work, counted once per ticket (or per ahead slice), not per GPU copy block.
#[derive(Default)]
struct Totals {
    calls: u64,
    lookups: u64,
    misses: u64,
    worker: Duration,
    wait: Duration,
    stage: Duration,
}

impl Totals {
    fn add(&mut self, (lookups, misses): (usize, usize), worker: Duration) {
        self.calls += 1;
        self.lookups += lookups as u64;
        self.misses += misses as u64;
        self.worker += worker;
    }

    fn report(&self, out: &mut impl std::io::Write, rank: u32, layer: u32, kind: &str) {
        if self.calls > 0 {
            let ms = |time: Duration| time.as_secs_f64() * 1000.0;
            let _ = writeln!(
                out,
                "[engram_timing] rank={rank} layer={layer} kind={kind} calls={} lookups={} unique_misses={} \
                 worker_ms={:.3} wait_ms={:.3} stage_exchange_ms={:.3}",
                self.calls,
                self.lookups,
                self.misses,
                ms(self.worker),
                ms(self.wait),
                ms(self.stage)
            );
        }
    }
}

/// Only a prompt with admissions needs a second immutable reader. Default,
/// decode and fully cached paths still transfer the original vectors directly.
enum Delivery {
    Owned(Entries),
    Shared(Arc<Entries>),
}

impl std::ops::Deref for Delivery {
    type Target = Entries;

    fn deref(&self) -> &Entries {
        match self {
            Self::Owned(entries) => entries,
            Self::Shared(entries) => entries,
        }
    }
}

struct Loaded {
    entries: Delivery,
    rows: (usize, usize),
    worker: Duration,
}

/// What a thread has to do, and what it has done.
#[derive(Default)]
struct Work {
    ended: bool,
    /// How many rows it is to keep from now on, and whether there was memory for them.
    room: Option<usize>,
    kept: Option<Result<()>>,
    passes: VecDeque<(u64, Lists, bool)>,
    /// The ticket being read, if any.
    busy: Option<u64>,
    /// Rows that are needed later: those of a few tokens, which come first, and those of many.
    ahead: [VecDeque<Later>; 2],
    done: Vec<(u64, Result<Loaded>)>,
    demand: [Totals; 2],
    /// One prompt exchange per layer. Decode can interleave without changing this sample.
    prompt_sample: Option<(u64, Totals)>,
    prefetched: Totals,
    /// A pass whose rows nobody waits for any more, though they may be read now.
    unwanted: Option<u64>,
    /// Why rows couldn't be read ahead.
    failed: Option<Error>,
    /// Memory for the next pass.
    spare: Vec<Entries>,
}

impl Work {
    fn cancel(&mut self, ticket: u64) {
        self.passes.retain(|(waiting, _, _)| *waiting != ticket);
        if let Some(at) = self.done.iter().position(|(done, _)| *done == ticket) {
            if let Ok(loaded) = self.done.swap_remove(at).1 {
                self.recycle(loaded.entries);
            }
        } else if self.busy == Some(ticket) {
            self.unwanted = Some(ticket);
        }
    }

    // The exchange and the layer worker can finish in either order. Only
    // the last owner may return the allocation to the writable spare list.
    fn recycle(&mut self, delivery: Delivery) {
        match delivery {
            Delivery::Owned(entries) => self.spare.push(entries),
            Delivery::Shared(entries) => self.spare.extend(Arc::into_inner(entries)),
        }
    }
}

#[derive(Default)]
struct State {
    stops: bool,
    /// Ahead reads only populate the row cache. With no slots, demand must read again.
    can_prefetch: bool,
    /// How often the disk has answered.
    beats: u64,
    layers: [Work; 2],
}

/// What the threads share. All of it is behind one lock, so whoever has the lock sees all that others wrote before they
/// gave it back, and that is all the order that the rows need. The tests in `tests/litmus` are about GPUs, and none of
/// them has such a hand-over: this one rests on `Mutex` alone.
#[derive(Default)]
struct Shared {
    idle_only: bool,
    pace_l14: bool,
    /// The prompt ticket whose L14 consumer has arrived, if enabled. Ticket
    /// numbers are unique within the store. Decode and hints never arm this.
    foreground: bool,
    consumer: AtomicU64,
    defer_commit: bool,
    /// Only this L14 prompt ticket may yield. Cleared when its consumer arrives.
    paced_ticket: AtomicU64,
    timing: bool,
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    /// Nobody stops halfway through a change, so the state is good even if a thread has panicked.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn consumer_arrived(&self, late: bool, prompt: bool, ticket: u64) {
        if late && prompt && (self.foreground || self.timing) {
            self.consumer.store(ticket, Ordering::Release);
        }
    }

    fn waiting(&self, late: usize, ticket: u64) -> bool {
        late == 1 && (self.foreground || self.timing) && self.consumer.load(Ordering::Acquire) == ticket
    }

    /// `prefetch_worker_loop`
    fn run(&self, late: usize, layer: &mut Layer, me: u32, locate: impl Fn(&[Four]) -> Result<Vec<Place>>) {
        let beat = || self.lock().beats += 1;
        let mut scratch = Entries::default();
        let mut state = self.lock();
        while !state.stops {
            if let Some(room) = state.layers[late].room.take() {
                drop(state);
                let kept = layer.keep(room);
                state = self.lock();
                state.layers[late].kept = Some(kept);
                self.changed.notify_all();
                continue;
            }
            let other = &state.layers[1 - late];
            let other_busy = other.busy.is_some() || !other.passes.is_empty();
            let own = &mut state.layers[late];
            let next = turn(late == 1, other_busy, own.passes.len(), own.ahead[0].len(), own.ahead[1].len());
            if defer_bulk(self.idle_only, next) {
                // A pass, draft hint or shutdown wakes us immediately. The bank
                // thread needs no lock or notification on its critical path.
                state = self.changed.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(PoisonError::into_inner).0;
                continue;
            }
            match next {
                Turn::Wait => state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner),
                Turn::Pass => {
                    let Some((ticket, lists, defer)) = own.passes.pop_front() else { continue };
                    let mut entries = own.spare.pop().unwrap_or_default();
                    own.busy = Some(ticket);
                    drop(state);
                    let start = self.timing.then(Instant::now);
                    let mut parked = Duration::ZERO;
                    let paced = late == 1 && self.pace_l14 && self.paced_ticket.load(Ordering::Acquire) == ticket;
                    let trace = self.timing && lists.iter().map(Vec::len).sum::<usize>() >= 4096;
                    let mut tail = None;
                    let mut total_runs = 0;
                    let gate = |done, total| {
                        total_runs = total;
                        if paced {
                            yield_to_bank(&mut parked, || {
                                self.paced_ticket.load(Ordering::Acquire) == ticket
                                    && BANK_READS.load(Ordering::Acquire) != 0
                                    && may_yield(done, total, BANK_LAYER.load(Ordering::Relaxed))
                            });
                        }
                        let waiting = self.waiting(late, ticket);
                        if waiting && self.timing && tail.is_none() {
                            tail = Some((done, total, Instant::now()));
                        }
                        waiting && self.foreground
                    };
                    let mut pending = None;
                    let last = std::cell::Cell::new(None);
                    let progress = || {
                        if trace && late == 1 {
                            last.set(Some(Instant::now()));
                        }
                        beat();
                    };
                    let read = layer
                        .prepare(&lists, &mut entries, progress, gate, defer)
                        .map(|(rows, admission)| {
                            let entries = if let Some(admission) = admission {
                                let entries = Arc::new(entries);
                                pending = Some((admission, entries.clone()));
                                Delivery::Shared(entries)
                            } else {
                                Delivery::Owned(entries)
                            };
                            Loaded {
                                entries,
                                rows,
                                worker: start.map_or(Duration::ZERO, |start| start.elapsed()),
                            }
                        });
                    if trace && late == 1 {
                        // From first slab submitted after wait(), excluding an
                        // already in-flight slab. Post-I/O includes scatter and
                        // any synchronous admission. Emit this on both A/B arms.
                        let (remaining, tail_us) = tail.map_or((0, 0), |(done, total, since)| {
                            (
                                total - done,
                                last.get().map_or(0, |t| t.saturating_duration_since(since).as_micros()),
                            )
                        });
                        let post_us = last.get().map_or(0, |t| t.elapsed().as_micros());
                        eprintln!(
                            "TP2_ENGRAM_TAIL rank={me} layer=14 ticket={ticket} boost={} remaining_runs={remaining} \
                             total_runs={total_runs} tail_io_us={tail_us} post_io_us={post_us}",
                            self.foreground,
                        );
                    }
                    if paced && self.timing {
                        eprintln!("TP2_ENGRAM_PACE rank={me} layer=14 ticket={ticket} parked_us={}", parked.as_micros());
                    }
                    state = self.lock();
                    let own = &mut state.layers[late];
                    own.busy = None;
                    if own.unwanted.take_if(|unwanted| *unwanted == ticket).is_none() {
                        own.done.push((ticket, read));
                    } else if let Ok(loaded) = read {
                        own.recycle(loaded.entries);
                    }
                    self.changed.notify_all();
                    // Publish first, including permission for L14 to start.
                    // This thread remains the sole cache owner. Even an
                    // abandoned completed ticket has the original LRU effect.
                    if let Some((admission, entries)) = pending {
                        drop(state);
                        let start = self.timing.then(Instant::now);
                        layer.commit(admission, &entries);
                        if let Some(start) = start {
                            eprintln!(
                                "TP2_ENGRAM_COMMIT rank={me} layer={} ticket={ticket} commit_us={}",
                                LAYERS[late],
                                start.elapsed().as_micros(),
                            );
                        }
                        state = self.lock();
                        state.layers[late].recycle(Delivery::Shared(entries));
                    }
                }
                next @ (Turn::Ahead | Turn::Later) => {
                    let queue = &mut own.ahead[usize::from(next == Turn::Later)];
                    let Some(Later { fours, read }) = queue.pop_front() else { continue };
                    let end = fours.len().min(read + SLICE);
                    if end < fours.len() {
                        queue.push_front(Later { fours: fours.clone(), read: end });
                    }
                    drop(state);
                    let start = self.timing.then(Instant::now);
                    let read = locate(&fours[read..end]).and_then(|places| {
                        let own = places.into_iter().filter(|place| place.owner == me);
                        let lists = [own.map(|place| (0, place.local)).collect(), vec![], vec![], vec![]];
                        layer.fetch_counted(&lists, &mut scratch, beat)
                    });
                    let elapsed = start.map(|start| start.elapsed());
                    state = self.lock();
                    match (read, elapsed) {
                        (Ok(rows), Some(time)) => state.layers[late].prefetched.add(rows, time),
                        (Err(error), _) => {
                            state.layers[late].failed.get_or_insert(error);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Who has the rows of these tokens, and where: 24 for each, in the order of their numbers.
fn places(hash: &Hash, table: &Table, late: bool, fours: &[Four]) -> Result<Vec<Place>> {
    let mut found = Vec::with_capacity(fours.len() * HEADS);
    for four in fours {
        for row in hash.rows(late, four)? {
            found.push(find(&table.pieces, row).ok_or_else(|| Error(format!("no rank has row {row}")))?);
        }
    }
    Ok(found)
}

/// Says that a thread has ended, however that came about.
struct Ends<'a>(&'a Shared, usize);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.lock().layers[self.1].ended = true;
        self.0.changed.notify_all();
    }
}

pub struct Store {
    me: u32,
    ranks: u32,
    hash: Arc<Hash>,
    tables: [Arc<Table>; 2],
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    passes: Passes,
    prompt: Option<Prompt>,
    tickets: u64,
    /// When the last fetch began, and when this rank had its own rows for it.
    asked: SystemTime,
    had: Option<SystemTime>,
    _awake: KeepAwake,
}

/// Seconds since 1970. The computers' clocks are close enough to compare those of different ranks.
fn seconds(time: SystemTime) -> f64 {
    time.duration_since(UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64())
}

/// The tokens of a rank in a pass that is shared out: its share of each half.
fn quarters_for_world(pass: &Pass, rank: u32, ranks: u32) -> [Range<usize>; 2] {
    [0..pass.first, pass.first..pass.tokens].map(|half| {
        let own = share_range(half, rank, ranks);
        own.start as usize..own.end as usize
    })
}

fn len(range: &Range<usize>) -> usize {
    range.end - range.start
}

/// Which of this rank's rows go to whom, and which ones come: `sent` for all that this rank has a part in, at once, and
/// `map_tok` in `prepare_local_rows_sparse_a2a`. If every rank needs all rows, then the first list has them.
fn split(places: &[Place], pass: &Pass, me: u32, ranks: u32) -> (Lists, Share) {
    let (mut lists, mut share, mut counts) = (Lists::default(), Share::default(), [[0u64; 4]; 4]);
    for (token, places) in (0..).zip(places.chunks(HEADS)) {
        let to = if pass.whole { 0 } else { pass.asker_for_world(token, ranks) };
        for (number, place) in (token * HEADS as u32..).zip(places) {
            counts[place.owner as usize][to as usize] += 1;
            if place.owner == me {
                lists[to as usize].push((number, place.local));
            }
            if to == me && !pass.whole {
                share.expected[place.owner as usize].push(number);
            }
        }
    }
    share.most = counts.into_iter().flatten().max().unwrap_or(0);
    (lists, share)
}

fn parse_available_mib(text: &str) -> Result<u64> {
    let line = text.lines().find_map(|line| line.strip_prefix("MemAvailable:"));
    let kib = line.and_then(|rest| rest.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
    kib.map(|kib| kib / 1024).ok_or_else(|| Error("the system doesn't say what memory is left".into()))
}

/// Linux MemAvailable at the instant of the call, rounded down to whole MiB.
pub fn available_mib() -> Result<u64> {
    parse_available_mib(&std::fs::read_to_string("/proc/meminfo").during("/proc/meminfo")?)
}

/// The optional cache target in MiB, shared by startup reservation and allocation.
pub fn cache_override_mib() -> Option<u64> {
    std::env::var("DS41_ENGRAM_CACHE_MIB").ok().and_then(|v| v.trim().parse().ok())
}

/// How large both tables may be together after reserving `later` MiB.
pub fn cache_mib(later: u64) -> Result<u64> {
    Ok(budget(available_mib()?, later))
}

/// World-aware Engram cache budget, honoring `DS41_ENGRAM_CACHE_MIB` within available memory.
pub fn cache_mib_for_world(later: u64, ranks: u32) -> Result<u64> {
    Ok(budget_for_world(available_mib()?, later, ranks, cache_override_mib()))
}

impl Store {
    pub fn ranks(&self) -> u32 {
        self.ranks
    }
    /// Opens the files and starts the threads. No row stays in memory before `keep`.
    pub fn open(hash: &Path, folder: &Path, me: u32) -> Result<Self> {
        Self::open_for_world(hash, folder, me, RANKS)
    }

    /// World-parameterized `Store::open` across `ranks in 1..=4` (supports TP2/TP3/TP4 sharded Engram files).
    pub fn open_for_world(hash: &Path, folder: &Path, me: u32, ranks: u32) -> Result<Self> {
        check!((1..=RANKS).contains(&ranks) && me < ranks, "there is no rank {me} for {ranks} ranks");
        let hash = Arc::new(Hash::open(hash)?);
        let table = |late| Table::open_for_world(folder, late, me, ranks, hash.keys(late)).map(Arc::new);
        let tables = [table(false)?, table(true)?];
        let awake = KeepAwake::start(&tables[0].path)?;
        let timing = ranks == 2 && std::env::var("DS41_TP2_ENGRAM_TIMING").as_deref() == Ok("1");
        let shared = Arc::new(Shared {
            timing,
            idle_only: idle_lookahead(ranks),
            pace_l14: pace_l14(ranks),
            foreground: ranks == 2 && std::env::var("DS41_TP2_ENGRAM_FOREGROUND").as_deref() == Ok("1"),
            defer_commit: ranks == 2 && std::env::var("DS41_ENGRAM_DEFER_COMMIT").as_deref() == Ok("1"),
            ..Shared::default()
        });
        let mut store = Self {
            me,
            ranks,
            hash,
            tables,
            shared,
            threads: Vec::new(),
            passes: Passes::default(),
            prompt: None,
            tickets: 0,
            asked: UNIX_EPOCH,
            had: None,
            _awake: awake,
        };
        // Each thread makes its own memory, both at the same time.
        let (says, hears) = std::sync::mpsc::channel();
        for late in [0, 1] {
            let (shared, table, says) = (store.shared.clone(), store.tables[late].clone(), says.clone());
            let hash = store.hash.clone();
            let work = move || {
                let _ends = Ends(&shared, late);
                // Another CPU does as well, only slower.
                let _ = stay_on(CPUS[late]);
                let sectors = ranks == 2 && std::env::var("DS41_TP2_ENGRAM_SECTORS").as_deref() == Ok("1");
                let layer = Layer::open_for_worker(table.clone(), me, late == 0, sectors, shared.foreground);
                let (layer, said) = layer.map_or_else(|error| (None, Err(error)), |layer| (Some(layer), Ok(())));
                let _ = says.send(said);
                if let Some(mut layer) = layer {
                    shared.run(late, &mut layer, me, |fours| places(&hash, &table, late == 1, fours));
                }
            };
            let thread = std::thread::Builder::new().name(format!("engram-{}", LAYERS[late])).spawn(work);
            store.threads.push(thread.map_err(|error| Error(format!("no thread for the Engram: {error}")))?);
        }
        drop(says);
        for _ in 0..2 {
            hears.recv().map_err(|_| Error("a thread of the Engram ended at its start".into()))??;
        }
        Ok(store)
    }

    /// From now on both layers together keep as many rows in memory as go into `mib` MiB with their index:
    /// `init_hot_cache` and `max_capacity_for_budget`. It returns when they have that memory. This comes once, before
    /// the first pass.
    pub fn keep(&self, mib: u64) -> Result<()> {
        let rows = mib.checked_mul(1 << 20).map(|bytes| bytes / 2 / (ROW + Cache::EACH) as u64);
        let room = rows.and_then(|rows| usize::try_from(rows).ok());
        let room = room.ok_or_else(|| Error(format!("a cache of {mib} MiB is too large")))?;
        let mut state = self.shared.lock();
        state.layers.iter_mut().for_each(|work| work.room = Some(room));
        self.shared.changed.notify_all();
        for (late, layer) in LAYERS.iter().enumerate() {
            while state.layers[late].kept.is_none() {
                check!(!state.layers[late].ended, "the thread that reads layer {layer}'s rows has ended");
                state = self.shared.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
            state.layers[late].kept.take().unwrap_or(Ok(()))?;
        }
        state.can_prefetch = room > 0;
        Ok(())
    }

    /// All ranks do this once, before anything else. It fails if they would find rows in different ways, or if two of
    /// them have the same file. A file without a header doesn't say whose it is, so nobody notices if two ranks have
    /// each other's.
    pub fn agree(&self, hosts: &mut Hosts<'_>) -> Result<()> {
        let [early, late] = &self.tables;
        let mine = [self.hash.sum, early.sum(), late.sum(), early.mark, late.mark].concat();
        let all = hosts.small(&mine)?;
        let all: Vec<&[[u8; 32]]> = all.chunks(mine.len()).map(|theirs| theirs.as_chunks().0).collect();
        let mut marks = Vec::new();
        for (rank, theirs) in (0..).zip(&all) {
            let own = all[self.me as usize];
            check!(theirs[0] == own[0], "rank {rank} has another file of the Engram's hash than rank {}", self.me);
            for late in [false, true] {
                let (at, name) = (usize::from(late), name(late, rank));
                let same = theirs[1 + at] == own[1 + at];
                check!(same, "{name} shares out the rows in another way than the file of rank {}", self.me);
                let mark = theirs[3 + at];
                if let Some((_, other)) = marks.iter().find(|(known, _)| *known == mark) {
                    return Err(Error(format!("{name} is the same file as {other}, but each has rows of its own")));
                }
                if mark != [0; 32] {
                    marks.push((mark, name));
                }
            }
        }
        Ok(())
    }

    /// Who has the rows of these tokens, and where: 24 for each, in the order of their numbers.
    fn places(&self, late: bool, fours: &[Four]) -> Result<Vec<Place>> {
        places(&self.hash, &self.tables[usize::from(late)], late, fours)
    }

    /// Has this rank's rows for these tokens read into memory, if they aren't there. It returns at once. If they can't
    /// be read, the next fetch fails.
    pub fn ahead(&self, fours: &[Four]) -> Result<()> {
        if fours.is_empty() {
            return Ok(());
        }
        let queue = usize::from(fours.len() > FEW as usize);
        let mut state = self.shared.lock();
        if !state.can_prefetch {
            return Ok(());
        }
        let fours: Arc<[Four]> = fours.into();
        // L14 already has the first 13 layers to hide its prompt read.
        let count = if self.shared.idle_only && queue == 1 { 1 } else { 2 };
        for work in &mut state.layers[..count] {
            work.ahead[queue].push_back(Later { fours: fours.clone(), read: 0 });
            if work.ahead[queue].len() > WAITING[queue] {
                work.ahead[queue].pop_front();
            }
        }
        self.shared.changed.notify_all();
        Ok(())
    }

    /// Lets a thread read rows for a pass. The ticket is for `wait`.
    fn read(&mut self, late: bool, lists: Lists, prompt_tokens: Option<u32>) -> u64 {
        self.tickets += 1;
        if late && prompt_tokens.is_some_and(|n| n >= 512) && self.shared.pace_l14 {
            self.shared.paced_ticket.store(self.tickets, Ordering::Release);
        }
        let defer = prompt_tokens.is_some() && self.shared.defer_commit;
        self.shared.lock().layers[usize::from(late)]
            .passes
            .push_back((self.tickets, lists, defer));
        self.shared.changed.notify_all();
        self.tickets
    }

    fn wait(&self, late: bool, ticket: u64, prompt: bool) -> Result<Delivery> {
        // Also let a queued decode through if it arrives during a prompt.
        if late && self.shared.pace_l14 {
            self.shared.paced_ticket.store(0, Ordering::Release);
        }
        self.shared.consumer_arrived(late, prompt, ticket);
        let start = self.shared.timing.then(Instant::now);
        let mut state = self.shared.lock();
        let (mut beats, mut since) = (state.beats, Instant::now());
        loop {
            for (work, layer) in state.layers.iter().zip(LAYERS) {
                check!(!work.ended, "the thread that reads layer {layer}'s rows has ended");
            }
            let own = &mut state.layers[usize::from(late)];
            if let Some(error) = &own.failed {
                return Err(Error(format!("rows couldn't be read ahead: {error}")));
            }
            if let Some(at) = own.done.iter().position(|(done, _)| *done == ticket) {
                let loaded = own.done.swap_remove(at).1?;
                if let Some(start) = start {
                    let totals = &mut own.demand[usize::from(prompt)];
                    let wait = start.elapsed();
                    totals.wait += wait;
                    totals.add(loaded.rows, loaded.worker);
                    if prompt {
                        let mut sample = Totals { wait, ..Totals::default() };
                        sample.add(loaded.rows, loaded.worker);
                        own.prompt_sample = Some((ticket, sample));
                    }
                }
                return Ok(loaded.entries);
            }
            if state.beats != beats {
                (beats, since) = (state.beats, Instant::now());
            }
            let left = PATIENCE.checked_sub(since.elapsed());
            let left = left.ok_or_else(|| Error(format!("the disk brought nothing for {PATIENCE:?}")))?;
            state = self.shared.changed.wait_timeout(state, left).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Gives the memory of a pass back.
    fn reuse(&self, late: bool, entries: Delivery, prompt: bool, stage: Option<Instant>) {
        let elapsed = stage.map(|start| start.elapsed());
        let mut state = self.shared.lock();
        let own = &mut state.layers[usize::from(late)];
        if let Some(time) = elapsed {
            own.demand[usize::from(prompt)].stage += time;
        }
        own.recycle(entries);
        if prompt && let Some((ticket, mut sample)) = own.prompt_sample.take() {
            drop(state);
            sample.stage = elapsed.unwrap_or_default();
            sample.report(
                &mut std::io::stderr().lock(),
                self.me,
                LAYERS[usize::from(late)],
                &format!("chunk ticket={ticket}"),
            );
        }
    }

    /// A prompt's pass begins: both layers' rows are read from now on. `first` tokens are in the first half, if there
    /// are two. If `shared`, each rank gets the rows of its quarter of each half, and else those of all tokens.
    pub fn begin(&mut self, fours: &[Four], first: Option<usize>, shared: bool) -> Result<()> {
        let tokens = u32::try_from(fours.len()).ok().filter(|&tokens| 0 < tokens && tokens <= u32::MAX / HEADS as u32);
        let tokens = tokens.ok_or_else(|| Error(format!("a prompt's pass of {} tokens", fours.len())))?;
        let first = first.map_or(Some(tokens), |first| u32::try_from(first).ok());
        let first = first.filter(|&first| 0 < first && first <= tokens);
        let first = first.ok_or_else(|| Error("the first half has no tokens, or too many".into()))?;
        let pass = Pass { tokens, first, whole: !shared };
        if self.shared.idle_only {
            // Demand supersedes any unissued slices for this chunk.
            self.shared.lock().layers[0].ahead[1].retain(|job| job.fours.as_ref() != fours);
        }
        // Validate both tables before issuing a ticket. Start L1 before building
        // L14's per-peer lists so the worker can already resolve its misses.
        let places = [self.places(false, fours)?, self.places(true, fours)?];
        check!(self.passes.begin(tokens), "a prompt's pass begins, and the last one hasn't ended");
        let layers = [false, true].map(|late| {
            let (lists, share) = split(&places[usize::from(late)], &pass, self.me, self.ranks);
            Share {
                ticket: self.read(late, lists, Some(tokens)),
                ..share
            }
        });
        self.prompt = Some(Prompt { fours: fours.to_vec(), pass, layers });
        Ok(())
    }

    /// Brings the rows that a layer needs for these tokens: a prompt's next block, or the rows of a decode pass, which
    /// may come between a prompt's two layers.
    ///
    /// An error says when this rank asked and when it had its own rows. All ranks stop if one does, so together they
    /// say who was late, and whether that was because of its disk.
    pub fn fetch(&mut self, hosts: &mut Hosts<'_>, late: bool, fours: &[Four], to: &mut dyn Staging) -> Result<Found> {
        (self.asked, self.had) = (SystemTime::now(), None);
        self.bring(hosts, late, fours, to).map_err(|error| {
            let had = self.had.map_or("never".into(), |had| format!("at {:.3}", seconds(had)));
            Error(format!(
                "{error} (layer {} for {} tokens: asked at {:.3}, had this rank's rows {had}, gave up at {:.3})",
                LAYERS[usize::from(late)],
                fours.len(),
                seconds(self.asked),
                seconds(SystemTime::now()),
            ))
        })
    }

    /// When the last fetch began, and when this rank had its own rows for it.
    pub fn times(&self) -> (SystemTime, Option<SystemTime>) {
        (self.asked, self.had)
    }

    fn bring(&mut self, hosts: &mut Hosts<'_>, late: bool, fours: &[Four], to: &mut dyn Staging) -> Result<Found> {
        let block = |at: u32| at as usize..at as usize + fours.len();
        // A decode pass has no more than 192 tokens, and a prompt's first block has as few only if every rank gets all
        // rows. So if a decode pass looks like the prompt's next block, it gets the right rows all the same, and then
        // the block does so in the way of a decode pass.
        let next = self.prompt.as_ref().zip(self.passes.at(late));
        let next = next.is_some_and(|(prompt, at)| prompt.fours.get(block(at)) == Some(fours));
        let count = u32::try_from(fours.len()).unwrap_or(u32::MAX);
        let from = match self.passes.fetch(late, count, next) {
            Fetch::Few => return self.fetch_few(hosts, late, fours, to),
            Fetch::Wrong => return Err(Error(format!("nobody has begun a pass with these {count} tokens"))),
            Fetch::Exchange => {
                self.exchange(hosts, late, to)?;
                0
            }
            Fetch::Copy { from } => from,
        };
        let prompt = self.prompt.as_ref().ok_or_else(|| Error("the prompt's pass is gone".into()))?;
        let block = block(from);
        if prompt.pass.whole {
            return Ok(Found { prompt: true, tokens: 0..fours.len(), from: block.start });
        }
        let quarters = quarters_for_world(&prompt.pass, self.me, self.ranks);
        let [one, two] =
            quarters.clone().map(|own| own.start.clamp(block.start, block.end)..own.end.clamp(block.start, block.end));
        check!(len(&one) == 0 || len(&two) == 0, "a block with tokens of both halves");
        let (own, quarter, before) =
            if len(&one) > 0 { (one, &quarters[0], 0) } else { (two, &quarters[1], len(&quarters[0])) };
        if own.is_empty() {
            return Ok(Found { prompt: true, tokens: 0..0, from: 0 });
        }
        let from = before + own.start - quarter.start;
        Ok(Found { prompt: true, tokens: own.start - block.start..own.end - block.start, from })
    }

    /// `run_decode_compact_gather`
    fn fetch_few(&mut self, hosts: &mut Hosts<'_>, late: bool, fours: &[Four], to: &mut dyn Staging) -> Result<Found> {
        let tokens = fours.len() as u32;
        let (lists, _) =
            split(&self.places(late, fours)?, &Pass { tokens, first: tokens, whole: true }, self.me, self.ranks);
        let ticket = self.read(late, lists, None);
        let entries = self.wait(late, ticket, false)?;
        self.had = Some(SystemTime::now());
        let stage = self.shared.timing.then(Instant::now);
        to.write(late, false, fours.len() * TOKEN, &mut |to| hosts.compact(&entries[0], to))?;
        self.reuse(late, entries, false, stage);
        Ok(Found { prompt: false, tokens: 0..fours.len(), from: 0 })
    }

    /// Exchanges the rows of a prompt's pass: `run_decode_compact_gather`, or `exchange_engram_sparse_a2a_268b` and
    /// `finish_sparse_a2a`.
    fn exchange(&mut self, hosts: &mut Hosts<'_>, late: bool, to: &mut dyn Staging) -> Result<()> {
        let prompt = self.prompt.as_ref().ok_or_else(|| Error("no prompt's pass has begun".into()))?;
        let share = &prompt.layers[usize::from(late)];
        let entries = self.wait(late, share.ticket, true)?;
        self.had = Some(SystemTime::now());
        let stage = self.shared.timing.then(Instant::now);
        if prompt.pass.whole {
            let len = prompt.fours.len() * TOKEN;
            to.write(late, true, len, &mut |to| hosts.compact(&entries[0], to))?;
        } else {
            let own = quarters_for_world(&prompt.pass, self.me, self.ranks);
            let own_len = (len(&own[0]) + len(&own[1])) * TOKEN;
            let trace = self.shared.timing && self.ranks == 2 && prompt.pass.tokens >= 512;
            to.write(late, true, own_len, &mut |to| {
                let entered = trace.then(Instant::now);
                let mut left = share.expected.each_ref().map(|numbers| numbers.iter());
                let mut take = |rank: u32, entries: &[u8]| {
                    for entry in entries.as_chunks::<ENTRY>().0 {
                        let (number, row) = entry.split_first_chunk().expect("an entry is longer than its number");
                        let number = u32::from_le_bytes(*number);
                        let next = left[rank as usize].next();
                        check!(next == Some(&number), "rank {rank} sends row {number} instead of {next:?}");
                        let (token, head) = (number as usize / HEADS, number as usize % HEADS);
                        let at = if own[0].contains(&token) {
                            token - own[0].start
                        } else {
                            len(&own[0]) + token - own[1].start
                        };
                        let at = at * TOKEN + head * ROW;
                        to[at..at + ROW].copy_from_slice(row);
                    }
                    Ok(())
                };
                take(self.me, &entries[self.me as usize])?;
                let local = trace.then(Instant::now);
                hosts.sparse(&entries, share.most, take)?;
                if let (Some(start), Some(entered), Some(local)) = (stage, entered, local) {
                    // Peer time includes skew before count exchange and
                    // validating/scattering the remote entries.
                    eprintln!(
                        "TP2_ENGRAM_STAGE rank={} layer={} ticket={} rewrite_us={} local_us={} peer_us={}",
                        self.me,
                        LAYERS[usize::from(late)],
                        share.ticket,
                        (entered - start).as_micros(),
                        (local - entered).as_micros(),
                        local.elapsed().as_micros(),
                    );
                }
                for (rank, left) in left.iter().enumerate() {
                    check!(left.len() == 0, "rank {rank} hasn't sent {} rows", left.len());
                }
                Ok(())
            })?;
        }
        self.reuse(late, entries, true, stage);
        Ok(())
    }

    /// The prompt's pass has ended, or nobody wants the rest of it.
    pub fn end(&mut self) -> Result<()> {
        if self.shared.pace_l14 {
            self.shared.paced_ticket.store(0, Ordering::Release);
        }
        check!(self.passes.end(), "a prompt's pass ends that hasn't begun");
        let Some(prompt) = self.prompt.take() else { return Ok(()) };
        let mut state = self.shared.lock();
        for (work, Share { ticket, .. }) in state.layers.iter_mut().zip(prompt.layers) {
            work.cancel(ticket);
        }
        Ok(())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.shared.paced_ticket.store(0, Ordering::Release);
        self.shared.lock().stops = true;
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            // It has said why, if it has panicked.
            let _ = thread.join();
        }
        if self.shared.timing {
            let mut out = std::io::stderr().lock();
            for (work, layer) in self.shared.lock().layers.iter().zip(LAYERS) {
                work.demand[0].report(&mut out, self.me, layer, "few");
                work.demand[1].report(&mut out, self.me, layer, "prompt");
                work.prefetched.report(&mut out, self.me, layer, "ahead");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::sent;

    #[test]
    fn cancelling_a_later_prompt_preserves_the_active_cancellation() {
        let mut work = Work {
            busy: Some(1),
            ..Work::default()
        };
        work.passes.push_back((2, Default::default(), true));
        work.cancel(1);
        work.cancel(2);
        assert_eq!(work.unwanted, Some(1));
        assert!(work.passes.is_empty());
        let entries = Arc::new(Entries::default());
        let loaded = Loaded {
            entries: Delivery::Shared(entries.clone()),
            rows: (0, 0),
            worker: Duration::ZERO,
        };
        work.done.push((3, Ok(loaded)));
        work.cancel(3);
        assert!(work.done.is_empty() && work.spare.is_empty());
        work.recycle(Delivery::Shared(entries));
        assert_eq!(work.spare.len(), 1);
    }

    #[test]
    fn last_reader_recycles_exactly_once() {
        for host_first in [true, false] {
            let mut work = Work::default();
            let mut entries = Entries::default();
            entries[1].resize(ENTRY, 17);
            let ptr = entries[1].as_ptr();
            let host = Arc::new(entries);
            let worker = Arc::clone(&host);
            let (first, last) = if host_first { (host, worker) } else { (worker, host) };
            work.recycle(Delivery::Shared(first));
            assert!(work.spare.is_empty());
            assert_eq!(last[1], [17; ENTRY]);
            work.recycle(Delivery::Shared(last));
            assert_eq!(work.spare.len(), 1);
            assert_eq!(work.spare[0][1].as_ptr(), ptr);
        }
    }

    #[test]
    fn deferred_worker_commits_before_next_ticket_and_propagates_read_errors() {
        for late in [0, 1] {
            for cancel in [false, true] {
                let shared = Shared::default();
                let mut layer = crate::layer::test_layer("worker", 3);
                let lists = [vec![(0, 0), (1, 14)], vec![], vec![], vec![(2, 29), (3, 0)]];
                {
                    let mut state = shared.lock();
                    let work = &mut state.layers[late];
                    work.unwanted = cancel.then_some(1);
                    work.passes.push_back((1, lists.clone(), true));
                    work.passes
                        .push_back((2, [vec![(0, 30)], vec![], vec![], vec![]], true));
                    work.passes.push_back((3, lists, false));
                }
                std::thread::scope(|scope| {
                    scope.spawn(|| shared.run(late, &mut layer, 0, |_| unreachable!()));
                    let count = if cancel { 2 } else { 3 };
                    let (mut state, _) = shared.changed.wait_timeout_while(
                        shared.lock(),
                        Duration::from_secs(5),
                        |s| s.layers[late].done.len() < count,
                    ).unwrap();
                    state.stops = true;
                    shared.changed.notify_all();
                    assert_eq!(state.layers[late].done.len(), count);
                });
                let mut done = std::mem::take(&mut shared.lock().layers[late].done).into_iter();
                if !cancel {
                    let (ticket, result) = done.next().unwrap();
                    let loaded = result.unwrap();
                    assert_eq!((ticket, loaded.rows), (1, (4, 3)));
                    assert!(matches!(loaded.entries, Delivery::Shared(_)));
                    assert_eq!(loaded.entries[3][4..ENTRY], [30; ROW]);
                }
                let (ticket, err) = done.next().unwrap();
                assert_eq!(ticket, 2);
                assert!(err.is_err());
                let (ticket, result) = done.next().unwrap();
                let loaded = result.unwrap();
                assert_eq!((ticket, loaded.rows), (3, (4, 0)));
                assert!(matches!(loaded.entries, Delivery::Owned(_)));
                assert_eq!(loaded.entries[0][4..ENTRY], [1; ROW]);
                assert_eq!(loaded.entries[3][ENTRY + 4..], [1; ROW]);
            }
        }
    }

    #[test]
    fn only_the_late_prompt_consumer_boosts_its_own_ticket() {
        let off = Shared::default();
        off.consumer_arrived(true, true, 7);
        assert!(!off.waiting(1, 7));
        let shared = Shared {
            foreground: true,
            ..Shared::default()
        };
        shared.consumer_arrived(false, true, 1);
        shared.consumer_arrived(true, false, 2);
        assert!(!shared.waiting(1, 1) && !shared.waiting(1, 2));
        shared.consumer_arrived(true, true, 3);
        assert!(shared.waiting(1, 3));
        assert!(!shared.waiting(0, 3) && !shared.waiting(1, 4));
        shared.consumer_arrived(true, true, 4);
        assert!(shared.waiting(1, 4) && !shared.waiting(1, 3));
    }

    #[test]
    fn l14_only_yields_while_ahead_of_its_share() {
        for total in [1, 11, 12, 13, 196_608, 393_216] {
            for layer in 0..=12 {
                let enough = (total * layer + 11) / 12;
                if enough > 0 {
                    assert!(!may_yield(enough - 1, total, layer));
                }
                assert!(may_yield(enough, total, layer));
            }
            for layer in [13, 14, 39, usize::MAX] {
                assert!(!may_yield(total, total, layer));
            }
        }
    }

    #[test]
    fn l14_wait_budget_is_shared_across_loads_and_consumer_can_stop_it() {
        let mut parked = PACE_BUDGET - Duration::from_micros(100);
        yield_to_bank(&mut parked, || true);
        assert!(parked >= PACE_BUDGET);
        yield_to_bank(&mut parked, || panic!("stalled bank was polled again"));

        let ticket = AtomicU64::new(1);
        let mut parked = Duration::ZERO;
        yield_to_bank(&mut parked, || ticket.swap(0, Ordering::AcqRel) == 1);
        assert_eq!(ticket.load(Ordering::Acquire), 0);
        let before = parked;
        yield_to_bank(&mut parked, || ticket.load(Ordering::Acquire) == 1);
        assert_eq!(parked, before);
    }

    #[test]
    fn only_speculative_bulk_yields_until_the_last_bank_read_finishes() {
        let first = BankRead::begin();
        let second = BankRead::begin_at(8);
        assert_eq!(BANK_LAYER.load(Ordering::Relaxed), 8);
        assert!(!defer_bulk(false, Turn::Later));
        for next in [Turn::Pass, Turn::Ahead, Turn::Wait] {
            assert!(!defer_bulk(true, next));
        }
        assert!(defer_bulk(true, Turn::Later));
        drop(first);
        assert!(defer_bulk(true, Turn::Later));
        drop(second);
        assert!(!defer_bulk(true, Turn::Later));
    }

    #[test]
    fn timing_skips_unused_paths_and_separates_worker_and_foreground_time() {
        let mut totals = Totals::default();
        let mut out = Vec::new();
        totals.report(&mut out, 0, 1, "ahead");
        assert!(out.is_empty());
        totals.add((120, 28), Duration::from_millis(3));
        totals.add((50, 0), Duration::from_micros(250));
        totals.wait = Duration::from_micros(350);
        totals.stage = Duration::from_millis(1);
        totals.report(&mut out, 1, 14, "prompt");
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "[engram_timing] rank=1 layer=14 kind=prompt calls=2 lookups=170 unique_misses=28 \
             worker_ms=3.250 wait_ms=0.350 stage_exchange_ms=1.000\n"
        );
    }

    #[test]
    fn meminfo_uses_available_kib_and_rounds_down() {
        let text = "MemFree: 123 kB\nMemAvailable:    3071 kB\nCached: 500 kB\n";
        assert_eq!(parse_available_mib(text), Ok(2));
        assert_eq!(parse_available_mib("MemAvailable: 0 kB"), Ok(0));
        for invalid in ["MemFree: 3072 kB", "MemAvailable: abc kB", "MemAvailable: 3 MB", "MemAvailable: 3"] {
            assert!(parse_available_mib(invalid).is_err());
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_system_says_what_memory_is_left() {
        let all = cache_mib(0).unwrap();
        assert!(all <= 24_576 && cache_mib(1 << 40) == Ok(0));
    }

    #[test]
    fn a_split_pass_is_what_the_rules_say() {
        for (tokens, first, whole) in [(1, 1, true), (640, 640, false), (700, 128, false), (191, 191, true)] {
            let pass = Pass { tokens, first, whole };
            let mut number = 1u64;
            let places: Vec<Place> = (0..tokens as usize * HEADS)
                .map(|_| {
                    number = number.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    Place { owner: (number >> 62) as u32, local: number >> 40 }
                })
                .collect();
            let owners: Vec<u32> = places.iter().map(|place| place.owner).collect();
            let mut most = 0;
            for me in 0..RANKS {
                let (lists, share) = split(&places, &pass, me, RANKS);
                for other in 0..RANKS {
                    let (out, come) = (sent(&owners, &pass, me, other), sent(&owners, &pass, other, me));
                    most = most.max(out.len() as u64);
                    let list = &lists[if whole { 0 } else { other as usize }];
                    assert!(list.iter().map(|(number, _)| *number).eq(out.iter().copied()));
                    assert!(
                        list.iter()
                            .all(|(number, local)| places[*number as usize] == Place { owner: me, local: *local })
                    );
                    assert_eq!(share.expected[other as usize], if whole { vec![] } else { come });
                }
            }
            assert_eq!(split(&places, &pass, 0, RANKS).1.most, most);
        }
    }

    #[test]
    fn tp2_whole_split_covers_every_row_across_two_ranks() {
        let tokens = 6u32;
        let pass = Pass { tokens, first: tokens, whole: true };
        let pieces = crate::rules::laid((0..2).zip(crate::rules::split_rows(crate::files::ROWS[0], 2))).unwrap();
        let mut places = Vec::with_capacity(tokens as usize * HEADS);
        for i in 0..(tokens as usize * HEADS) {
            let row = (i as u64 * 2_654_435_761) % crate::files::ROWS[0];
            places.push(find(&pieces, row).unwrap());
        }
        let (l0, _) = split(&places, &pass, 0, 2);
        let (l1, _) = split(&places, &pass, 1, 2);
        assert_eq!(l0[0].len() + l1[0].len(), tokens as usize * HEADS);
        assert!(l0[0].len() > 0 && l1[0].len() > 0);
    }
}
