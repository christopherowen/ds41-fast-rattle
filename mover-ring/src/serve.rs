//! The thread that posts for the GPU: `GpuDirectRingProxy` of `gpu_direct_ring.cpp`, for four ranks behind a switch or
//! in a ring of cables.
//!
//! A kernel fills a slot and raises `ready`. This thread sees it, writes the pieces into the other ranks' slabs, adds
//! this rank's share up if there is a sum, and raises `sent` when the cards have read everything. The kernels on the
//! other side see the flags that the cards raise, so nobody tells them anything else.
//!
//! What goes where is up to `rounds`. This file only keeps the order: nothing goes out before its flag is up, and no
//! slot is given back before all its writes have ended.

use crate::error::{Error, Result};
use crate::layout::{Flag, PEERS, SLOTS, Slot, fault, reached, slot_of};
use crate::link::{Direct, PATIENCE, Patience};
use crate::rounds::{
    Job, Piece, Route, Way, WorldJob, around, both_rails, check, check_world, gives, halves, in_pairs, part, partner, passed_on,
    passes_on, rail_passed_on, reads, route, source, turn,
};
use crate::slab::{Slab, is_up, raise};
use crate::sparknet::Writer;
use crate::sum::{SHARED_OUT, Sum, Summer};
use crate::topology::{WorldSize, peer_index};
use crate::{cpu, layout};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the thread looks for work without a pause: `kGpuDirectRingEngineIdleSpinNs`.
const SPIN: Duration = Duration::from_millis(50);
/// How long an operation may be incomplete before it says what is missing. That is before `PATIENCE` ends on a rank that
/// is ahead already, which would blame this one.
const WATCH: Duration = Duration::from_secs(3);
/// How long it sleeps then, and once nothing has come for two seconds.
const NAP: Duration = Duration::from_micros(50);
const LONG_NAP: Duration = Duration::from_millis(1);
const LONG_IDLE: Duration = Duration::from_secs(2);
/// How long it waits for the last writes at the end.
const LAST_WRITES: Duration = Duration::from_millis(200);

/// Which CPUs the thread and its helpers use.
#[derive(Clone, Copy, Debug)]
pub struct Cpus {
    pub ring: usize,
    pub helpers: Option<[usize; 3]>,
}

/// What others may see of the thread.
#[derive(Default)]
struct Seen {
    stop: AtomicBool,
    /// The last operation that this is done with, and the writes that haven't ended.
    last: AtomicU64,
    pending: AtomicU32,
    operations: AtomicU64,
    writes: AtomicU64,
    asleep: Mutex<()>,
    wake: Condvar,
}

/// How much has been done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub operations: u64,
    pub writes: u64,
}

/// What this rank writes into the others' slabs with.
pub enum Wires {
    /// Both rails to rank `me ^ 1`, `me ^ 2` and `me ^ 3`, through a switch.
    Switch(Box<[[Direct; 2]; PEERS]>),
    /// Both rails to `world.peers()` peers (`1` for TP2, `2` for TP3, `3` for TP4).
    World(WorldSize, Vec<[Direct; 2]>),
    /// Cables to the rank before and the one after.
    Cables(Writer),
}

/// The running thread.
pub struct Server {
    slab: Arc<Slab>,
    seen: Arc<Seen>,
    thread: Option<JoinHandle<Wires>>,
}

impl Server {
    /// Starts the thread for TP4. Without `cpus` it runs anywhere.
    pub fn start(me: u32, slab: Arc<Slab>, wires: Wires, cpus: Option<Cpus>) -> Result<Self> {
        Self::start_world(WorldSize::Tp4, me, slab, wires, cpus)
    }

    /// Starts the thread for any ring world (`TP2`, `TP3`, or `TP4`).
    pub fn start_world(
        world: WorldSize,
        me: u32,
        slab: Arc<Slab>,
        wires: Wires,
        cpus: Option<Cpus>,
    ) -> Result<Self> {
        crate::check!(world.uses_ring() && world.valid_rank(me), "invalid ring rank {me} for {world:?}");
        if let Wires::World(w, ref links) = wires {
            crate::check!(w == world && links.len() == world.peers(), "world wires mismatch for {world:?}");
        }
        // Keep `Control.ranks` (`Control.world` in kernels/ring) and optional `DS41_RING_RSBAL_MIN_BYTES`
        // in sync before any kernel starts so CPU proxy and GPU kernels agree 1:1 on dual-rail splits.
        slab.control().ranks.store(world.as_u32(), Release);
        if world != WorldSize::Tp4
            && let Some(bytes) = std::env::var("DS41_RING_RSBAL_MIN_BYTES").ok().and_then(|s| s.parse::<u64>().ok())
            && bytes >= 2
        {
            slab.control().both_rails_from.store(bytes, Release);
        }
        let both_rails_on = slab.control().both_rails.load(Relaxed) != 0;
        let both_rails_from = slab.control().both_rails_from.load(Relaxed);
        // The helpers start first, so that they don't take this thread's CPU and priority over.
        let summer = match cpus {
            Some(Cpus { helpers: None, .. }) => Summer::alone(),
            _ => Summer::with_helpers(cpus.and_then(|cpus| cpus.helpers)),
        };
        let seen = Arc::new(Seen::default());
        let (its_slab, its_seen) = (slab.clone(), seen.clone());
        let run = move || {
            let mut summer = summer;
            if let Some(cpus) = cpus {
                match cpu::stay_on(cpus.ring) {
                    Ok(()) => cpu::go_first(),
                    // On a CPU that it shares, waiting for helpers may take longer than their help saves.
                    Err(_) => summer = Summer::alone(),
                }
            }
            let mut worker = Worker {
                world,
                me,
                slab: its_slab,
                cables: matches!(wires, Wires::Cables(_)),
                both_rails_on,
                both_rails_from,
                wires,
                seen: its_seen,
                summer,
                sends: [Sends { seq: 0, pending: 0, posting: false }; SLOTS],
                pending: [[0; 2]; PEERS],
                total: 0,
                last_in_phases: None,
            };
            worker.run();
            worker.wires
        };
        let thread = std::thread::Builder::new().name("ring".into()).spawn(run);
        let thread = thread.map_err(|error| Error(format!("can't start the ring's thread: {error}")))?;
        Ok(Self { slab, seen, thread: Some(thread) })
    }

    /// Waits until all operations that the kernels have begun are done and all their writes have ended:
    /// `wait_direct_sends_drained`.
    pub fn drain(&self) -> Result<()> {
        let begun = self.slab.control().begun.load(Acquire);
        let mut patience = Patience::new(PATIENCE);
        loop {
            // The last one may have ended because it failed, so whether all is well comes after this.
            let ended = reached(self.seen.last.load(Acquire), begun) && self.seen.pending.load(Acquire) == 0;
            self.slab.is_well()?;
            if ended {
                return Ok(());
            }
            if !patience.lasts() {
                let why = self.slab.late().unwrap_or_else(|| {
                    format!("{} writes to other ranks haven't ended", self.seen.pending.load(Acquire))
                });
                return Err(Error(format!("the ring didn't finish in time: {why}")));
            }
            crate::check!(
                self.thread.as_ref().is_some_and(|thread| !thread.is_finished()),
                "the ring's thread has ended"
            );
            cpu::pause();
        }
    }

    pub fn counts(&self) -> Counts {
        Counts { operations: self.seen.operations.load(Acquire), writes: self.seen.writes.load(Acquire) }
    }

    /// Ends the thread and gives the connections back, unless it died.
    pub fn stop(mut self) -> Option<Wires> {
        self.end()
    }

    fn end(&mut self) -> Option<Wires> {
        self.seen.stop.store(true, Release);
        drop(self.seen.asleep.lock());
        self.seen.wake.notify_all();
        let wires = self.thread.take()?.join().ok();
        if wires.is_none() {
            self.slab.stop_for(fault::SHUTDOWN);
        }
        wires
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.end();
    }
}

/// The writes of a slot that haven't ended.
#[derive(Clone, Copy)]
struct Sends {
    seq: u64,
    pending: u32,
    /// More of them are to come.
    posting: bool,
}

/// Why an operation ended early, as a kernel hears it.
type Step<T = ()> = std::result::Result<T, u32>;

/// How far a wave has come.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// The kernel still computes it.
    Waiting,
    /// This rank's share comes in from the others. What came over each rail may be added up already.
    Adding([bool; 2]),
    Done,
}

/// What this rank has passed on of a wave, this way and back, and which halves of the opposite rank's bytes are there.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Passing {
    on: [bool; 2],
    there: [bool; 2],
}

impl Passing {
    const DONE: Self = Self { on: [true; 2], there: [true; 2] };
}

struct Worker {
    world: WorldSize,
    me: u32,
    slab: Arc<Slab>,
    wires: Wires,
    cables: bool,
    both_rails_on: bool,
    both_rails_from: u64,
    seen: Arc<Seen>,
    summer: Summer,
    sends: [Sends; SLOTS],
    /// Writes to each peer over each rail that haven't ended.
    pending: [[u32; 2]; PEERS],
    total: u32,
    /// The last operation in phases, and whether its pieces used both rails.
    last_in_phases: Option<(u64, bool)>,
}

/// `thread_main` does it like this too: the slot in the high bits, the operation in the others.
const SEQ_BITS: u32 = 60;

impl Worker {
    fn run(&mut self) {
        let (mut seq, mut looks, mut active, mut said) = (1u64, 0u32, Instant::now(), false);
        let slab = self.slab.clone();
        while !self.seen.stop.load(Acquire) {
            let at = slot_of(seq);
            let slot = slab.slot(at);
            // The kernel's flag comes first. Asking the cards takes longer.
            if is_up(&slot.ready.0, seq) {
                let ended = match slab.fault() {
                    fault::NONE => self.serve(slot, at, seq),
                    why => Err(why),
                };
                if let Err(why) = ended {
                    if why == fault::TOO_LATE {
                        slab.note_late();
                    }
                    // `sent` stays down: a card may still read what goes out. Kernels that wait see the fault.
                    slot.done.status.store(why, Relaxed);
                    slab.stop_for(why);
                    raise(&slot.done.seq, seq);
                }
                self.seen.operations.fetch_add(1, Release);
                self.seen.last.store(seq, Release);
                (seq, looks, active, said) = (seq.wrapping_add(1), 0, Instant::now(), false);
                continue;
            }
            looks = looks.wrapping_add(1);
            if !said && looks % 256 == 0 && active.elapsed() >= WATCH {
                // This thread is done, but a kernel may still wait, and it can't say for what.
                said = true;
                if let Some(late) = slab.late() {
                    eprintln!("rank {}: {late}", self.me);
                }
            }
            if self.total > 0 {
                if self.sends[at].pending > 0 || looks % 4 == 0 {
                    // A failure raises the fault, and nobody asks again.
                    let _ = self.reap_all();
                }
            } else if looks % 256 == 0 && active.elapsed() >= SPIN {
                let nap = if active.elapsed() >= LONG_IDLE { LONG_NAP } else { NAP };
                let guard = self.seen.asleep.lock().unwrap_or_else(|error| error.into_inner());
                if !self.seen.stop.load(Acquire) {
                    drop(self.seen.wake.wait_timeout(guard, nap));
                }
                continue;
            }
            cpu::pause();
        }
        let end = Instant::now() + LAST_WRITES;
        while self.total > 0 && Instant::now() < end && self.reap_all().is_ok() {
            cpu::pause();
        }
    }

    /// Number of active peers (`1` for TP2, `2` for TP3, `3` for TP4).
    #[inline]
    fn peers(&self) -> usize {
        self.world.peers()
    }

    /// Dual-rail predicate matching `kernels/ring/src/state.rs::State::both_rails` 1:1.
    #[inline]
    fn uses_both_rails_world(&self, flags: u32, bytes: u64) -> bool {
        crate::rounds::both_rails_world(flags, bytes, self.both_rails_on, self.both_rails_from)
    }

    /// One operation: `dispatch_slot`.
    fn serve(&mut self, slot: &Slot, at: usize, seq: u64) -> Step {
        let request = &slot.request;
        let (op, flags) = (request.op.load(Relaxed), request.flags.load(Relaxed));
        if self.world != WorldSize::Tp4 {
            return self.serve_world(
                slot,
                at,
                seq,
                op,
                flags,
                request.items.load(Relaxed),
                request.width.load(Relaxed),
                request.extra.load(Relaxed),
            );
        }
        let job = check(op, request.items.load(Relaxed), request.width.load(Relaxed), request.extra.load(Relaxed));
        let job = job.ok_or(fault::BAD_REQUEST)?;
        let whole = job.first(0, self.me, 0);
        let route = route(op, flags, whole.len, job.in_phases, self.cables);
        // The kernel waits for `sent` before it fills a slot again, so nothing of the slot should be on its way. If the
        // ranks have the wires to themselves in turns, then nothing of the other slots may be either.
        let alone = matches!(route, Route::Around | Route::InPairs | Route::Straight(Way::Phases | Way::TwoPhases));
        self.wait(|it, looks| {
            it.reap_now_and_then(looks)?;
            Ok(it.sends[at].pending == 0 && !(alone && (it.total > 0 || it.last_still_comes(seq))))
        })?;
        self.sends[at] = Sends { seq, pending: 0, posting: true };
        let ended = match route {
            Route::Around => self.around(slot, at, seq, whole),
            Route::InPairs => self.in_pairs(slot, at, seq, &job, flags),
            Route::ToReaders => self.to_readers(slot, at, seq, whole, flags),
            Route::PassedOn => self.at_once(slot, at, seq, op, &job, flags, Way::FarFirst),
            Route::Straight(Way::Phases) => self.in_phases(slot, at, seq, &job, flags),
            Route::Straight(Way::TwoPhases) => self.in_two_phases(slot, at, seq, &job, flags),
            Route::Straight(way) => self.at_once(slot, at, seq, op, &job, flags, way),
        };
        self.sends[at].posting = false;
        ended?;
        self.reap_all()?;
        self.give_back(at);
        Ok(())
    }

    /// World-parameterized operation dispatch for TP2 (`peers = 1`) and TP3 (`peers = 2`):
    /// handles 1-round collectives (`SUM_FLOATS`, `GATHER_BF16`, `GATHER_BYTES`, `SWAP_BYTES`,
    /// `PREFILL_SCATTER`, `SEND_FROM_FIRST`), 2-round RS+AG (`SCATTER_THEN_GATHER`) with canonical
    /// CPU reduction, asymmetric TP3 remote RX areas (`1 - k`), and phase-paced bulk transfers.
    #[allow(clippy::too_many_arguments)]
    fn serve_world(
        &mut self,
        slot: &Slot,
        at: usize,
        seq: u64,
        op: u32,
        flags: u32,
        items: u64,
        width: u32,
        extra: u32,
    ) -> Step {
        let job = check_world(self.world, op, items, width, extra).ok_or(fault::BAD_REQUEST)?;
        // On TP2 (single peer, point-to-point direct cable), incast from other slots is impossible:
        // waiting only for `sends[at].pending == 0` preserves slot-reuse safety (with `run_world`'s
        // `phase` barrier enforcing remote RX credit) while allowing full `lag = 1` pipelining on
        // bulk collectives (`ALLGATHER_BYTES_1HOP`, `PREFILL_RS_F32_TO_BF16`, `ALLTOALL_FP8_1HOP`).
        let drain_other_slots = job.in_phases && self.world != WorldSize::Tp2;
        self.wait(|it, looks| {
            it.reap_now_and_then(looks)?;
            Ok(it.sends[at].pending == 0 && !(drain_other_slots && it.total > 0))
        })?;
        self.sends[at] = Sends { seq, pending: 0, posting: true };
        let ended = self.run_world(slot, at, seq, &job, flags);
        self.sends[at].posting = false;
        ended?;
        self.reap_all()?;
        self.give_back(at);
        Ok(())
    }

    fn run_world(&mut self, slot: &Slot, at: usize, seq: u64, job: &WorldJob, flags: u32) -> Step {
        let (me, peers) = (self.me, self.peers() as u32);
        if job.in_phases || job.needs_rx_credit {
            // All say that they have begun, and so are done with what was in this slot: `ring_uses_rx_credit_for_op`.
            for local_area in 0..peers {
                let (_, remote_area) = job.remote_area(me, local_area).ok_or(fault::BAD_REQUEST)?;
                self.post_flag(at, seq, local_area, &slot.phase[remote_area as usize])?;
            }
            self.wait(|it, looks| {
                let ready = (0..peers as usize).all(|area| is_up(&slot.phase[area].0, seq));
                if !ready && looks % 4 == 0 {
                    it.reap_all()?;
                }
                Ok(ready)
            })?;
        }

        // Round 1: post each peer's piece into its remote RX area (`remote_area == 1 - k` for TP3, `0` for TP2).
        if job.rank_sends(me) {
            for local_area in 0..peers {
                let (to, remote_area) = job.remote_area(me, local_area).ok_or(fault::BAD_REQUEST)?;
                let piece = job.first(0, to, local_area);
                let came = if job.has_sum() { &slot.part_came } else { &slot.came };
                let raised = came[remote_area as usize].each_ref();
                let both = self.uses_both_rails_world(flags, piece.len);
                self.split(at, seq, local_area, placed(layout::outgoing(at), at, remote_area, piece), raised, both)?;
            }
        }

        if job.has_sum() {
            // Wait for Round 1 FP32 shares from all active peers.
            // On dual-rail medium shares (`count < SHARED_OUT`, cache-line-aligned halves), overlap Rail 0's
            // canonical CPU reduction while Rail 1 is still in flight (matching TP4 `Worker::add`).
            let share = job.first(0, me, 0);
            let both = self.uses_both_rails_world(flags, share.len);
            let count = (share.len / 4) as usize;
            let apart = both && (share.len / 2).is_multiple_of(128) && count < SHARED_OUT;
            let mut added = [false; 2];
            self.wait(|it, looks| {
                let mut moved = false;
                let has = |rail: usize| (0..peers as usize).all(|area| is_up(&slot.part_came[area][rail].0, seq));
                let ranges = if apart { [(0, count / 2), (count / 2, count)] } else { [(0, count), (0, 0)] };
                for rail in 0..2 {
                    let is_there = if apart { has(rail) } else { has(0) && (!both || has(1)) };
                    if added[rail] || !is_there {
                        continue;
                    }
                    let (from, to) = ranges[rail];
                    if from < to {
                        it.add_world_range(at, job, from, to);
                    }
                    added[rail] = true;
                    moved = true;
                }
                if !moved {
                    it.reap_now_and_then(looks)?;
                }
                Ok(added == [true; 2])
            })?;
            raise(&slot.summed.0, seq);
            // Round 2: broadcast this rank's BF16 partition to all peers.
            let piece = job.second(0, me);
            let both_r2 = self.uses_both_rails_world(flags, piece.len);
            for local_area in 0..peers {
                let (_, remote_area) = job.remote_area(me, local_area).ok_or(fault::BAD_REQUEST)?;
                self.split(
                    at,
                    seq,
                    local_area,
                    placed(layout::sums(at), at, remote_area, piece),
                    slot.came[remote_area as usize].each_ref(),
                    both_r2,
                )?;
            }
        }
        Ok(())
    }

    /// Canonical CPU FP32 -> BF16 reduction of `[from, to)` for `world in {Tp2, Tp3}` RS+AG Round 1.
    fn add_world_range(&mut self, at: usize, job: &WorldJob, from: usize, to: usize) {
        let (me, w) = (self.me, self.world.as_u32());
        let share = job.first(0, me, 0);
        let sums = job.second(0, me).from as usize;
        let numbers = |start: u64| start as usize + 4 * from..start as usize + 4 * to;
        let ptr_of = |rank: u32| -> *const f32 {
            if rank == me {
                self.slab.outgoing(at, numbers(share.from)).cast_const().cast()
            } else {
                let area = peer_index(me, rank, self.world).expect("valid peer index") as usize;
                self.slab.incoming(at, area, numbers(share.at)).cast_const().cast()
            }
        };
        let p0 = ptr_of(0);
        let sum = Sum {
            parts: std::array::from_fn(|r| if (r as u32) < w { ptr_of(r as u32) } else { p0 }),
            to: self.slab.sums(at, sums + 2 * from..sums + 2 * to).cast(),
            count: to - from,
        };
        // SAFETY: `outgoing`, `incoming`, and `sums` checked the byte ranges; all Round-1 peer flags
        // were acquired before calling `add_world_range`; `summed` is raised only after all ranges finish.
        unsafe { self.summer.add_world(self.world, &sum) };
    }

    /// Whether the last piece of the phases before is missing. The sender of the first phase could meet it at the
    /// switch, or in a cable.
    fn last_still_comes(&self, seq: u64) -> bool {
        let (_, area) = turn(self.me, PEERS as u32 - 1, if self.cables { Way::TwoPhases } else { Way::Phases });
        self.last_in_phases.is_some_and(|(last, both)| {
            seq.wrapping_sub(last) < SLOTS as u64
                && !came(self.slab.slot(slot_of(last)).came[area as usize].each_ref(), last, both)
        })
    }

    /// Everybody sends to everybody, and adds up what has to be: the `run_*` functions without `pairwise` in their
    /// names. In a ring of cables, what everybody gets may go to the neighbours only, and this rank then passes a half of
    /// each neighbour's on to the other one.
    #[allow(clippy::too_many_arguments)]
    fn at_once(&mut self, slot: &Slot, at: usize, seq: u64, op: u32, job: &Job, flags: u32, way: Way) -> Step {
        let waves = job.waves() as usize;
        let mut state = [Wave::Done; 4];
        state[..waves].fill(Wave::Waiting);
        let one = waves == 1;
        // With `way`, the opposite rank comes first.
        let everybodys = if job.has_sum() { job.second(0, self.me) } else { job.first(0, self.me, 0) };
        let first = u32::from(passes_on(op, everybodys.len, self.cables));
        let mut passing = [Passing::DONE; 4];
        if first == 1 {
            passing[..waves].fill(Passing::default());
        }
        while state != [Wave::Done; 4] || passing != [Passing::DONE; 4] {
            // Each turn of this loop finishes something, so each one has the whole patience.
            let waited = self.wait(|it, looks| {
                let mut moved = false;
                for wave in 0..waves {
                    if state[wave] == Wave::Waiting && (one || is_up(&slot.wave_ready[wave].0, seq)) {
                        for step in if job.has_sum() { 0 } else { first }..PEERS as u32 {
                            let (to, area) = turn(it.me, step, way);
                            let raised = match (job.has_sum(), one) {
                                (true, true) => &slot.part_came[area as usize],
                                (true, false) => &slot.wave_part_came[area as usize][wave],
                                (false, _) => arrival(slot, area, wave, one),
                            };
                            let piece = job.first(wave as u32, to, area);
                            it.post(at, seq, area, placed(layout::outgoing(at), at, area, piece), raised, flags)?;
                        }
                        state[wave] = if job.has_sum() { Wave::Adding([false; 2]) } else { Wave::Done };
                        moved = true;
                    }
                    if let Wave::Adding(added) = &mut state[wave]
                        && it.add(slot, at, seq, job, wave, flags, added)
                    {
                        raise(if one { &slot.summed.0 } else { &slot.wave_summed[wave].0 }, seq);
                        for step in first..PEERS as u32 {
                            let (_, area) = turn(it.me, step, way);
                            let piece = job.second(wave as u32, it.me);
                            it.post(
                                at,
                                seq,
                                area,
                                placed(layout::sums(at), at, area, piece),
                                arrival(slot, area, wave, one),
                                flags,
                            )?;
                        }
                        state[wave] = Wave::Done;
                        moved = true;
                    }
                    if passing[wave] != Passing::DONE {
                        moved |= it.pass_on(slot, at, seq, job, wave, flags, &mut passing[wave])?;
                    }
                }
                if !moved {
                    it.reap_now_and_then(looks)?;
                }
                Ok(moved)
            });
            // A kernel of this rank says when a wave is in its place. The others can't know that it didn't.
            let silent = !one && (0..waves).any(|wave| state[wave] == Wave::Waiting);
            waited.map_err(|why| if why == fault::TOO_LATE && silent { fault::SILENT_GPU } else { why })?;
        }
        Ok(())
    }

    /// Passes on what has come of a wave from one neighbour and is for the other one, and tells the kernels once the
    /// opposite rank's bytes are all there. Says whether it did anything. `ring4_add_gather`
    ///
    /// Those bytes come in two halves over both cables, to where they would lie if they came straight. The neighbours
    /// raise flags for them that no kernel looks at, because a half may come before the other one.
    #[allow(clippy::too_many_arguments)]
    fn pass_on(
        &mut self,
        slot: &Slot,
        at: usize,
        seq: u64,
        job: &Job,
        wave: usize,
        flags: u32,
        passing: &mut Passing,
    ) -> Step<bool> {
        let (me, waves) = (self.me, job.waves());
        let (nth, one) = (wave as u32, waves == 1);
        let whole = if job.has_sum() { job.second(nth, me) } else { job.first(nth, me, 0) };
        let both = both_rails(flags, whole.len, self.cables);
        // Each rail has brought one half, if both are in use.
        let (half, other) = halves(whole, true);
        let halves = [half, other.unwrap_or(half)];
        let mut moved = false;
        for back in 0..2 {
            let (_, there, here) = passed_on(me, back == 1);
            let has_come = &arrival(slot, here, wave, one)[if both { back } else { 0 }];
            if passing.on[back] || !is_up(&has_come.0, seq) {
                continue;
            }
            // It lies here where it will lie there.
            let half = Piece { from: halves[back].at, ..halves[back] };
            let piece = placed(layout::incoming(at, here as usize), at, there, half);
            let to = [(me + 1) % 4, (me + 3) % 4][back];
            let (next, raised) = ((to ^ me) - 1, flags_passed_on(slot, waves, wave, back));
            match rail_passed_on(waves, nth, back == 1, both) {
                None => self.split(at, seq, next, piece, raised, true)?,
                Some(rail) => self.write(at, seq, next, rail as usize, Some(piece), raised[0])?,
            }
            (passing.on[back], moved) = (true, true);
        }
        let has_come = |back: usize| {
            let two = rail_passed_on(waves, nth, back == 1, both).is_none();
            came(flags_passed_on(slot, waves, wave, back), seq, two)
        };
        // The area of rank `me ^ 2`.
        let far = arrival(slot, 1, wave, one);
        if both {
            for back in 0..2 {
                if !passing.there[back] && has_come(back) {
                    raise(&far[back].0, seq);
                    (passing.there[back], moved) = (true, true);
                }
            }
        } else if passing.there != [true; 2] && has_come(0) && has_come(1) {
            raise(&far[0].0, seq);
            (passing.there, moved) = ([true; 2], true);
        }
        Ok(moved)
    }

    /// Adds up what has come of this rank's share, and says whether that was the last of it. `receive_and_reduce_rsag`
    ///
    /// Each rail brings one half of every peer's part. If the halves end at a cache line, then the first one is added
    /// up while the second one still comes. Long shares wait for both, because the helpers do them in one go.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        slot: &Slot,
        at: usize,
        seq: u64,
        job: &Job,
        wave: usize,
        flags: u32,
        added: &mut [bool; 2],
    ) -> bool {
        let (me, one) = (self.me, job.waves() == 1);
        let share = job.first(wave as u32, me, 0);
        let both = both_rails(flags, share.len, self.cables);
        let has = |rail: usize| {
            let flag =
                |area: usize| if one { &slot.part_came[area][rail] } else { &slot.wave_part_came[area][wave][rail] };
            (0..PEERS).all(|area| is_up(&flag(area).0, seq))
        };
        let (count, sums) = ((share.len / 4) as usize, job.second(wave as u32, me).from as usize);
        let apart = both && (share.len / 2).is_multiple_of(128) && count < SHARED_OUT;
        let parts = if apart { [(0, count / 2), (count / 2, count)] } else { [(0, count), (0, 0)] };
        for rail in 0..2 {
            let is_there = if apart { has(rail) } else { has(0) && (!both || has(1)) };
            if added[rail] || !is_there {
                continue;
            }
            let (from, to) = parts[rail];
            let numbers = |start: u64| start as usize + 4 * from..start as usize + 4 * to;
            let sum = Sum {
                parts: std::array::from_fn(|rank| match source(me, rank as u32) {
                    Some(area) => self.slab.incoming(at, area as usize, numbers(share.at)).cast_const().cast(),
                    None => self.slab.outgoing(at, numbers(share.from)).cast_const().cast(),
                }),
                to: self.slab.sums(at, sums + 2 * from..sums + 2 * to).cast(),
                count: to - from,
            };
            // SAFETY: `outgoing`, `incoming` and `sums` checked the ranges, and all offsets are multiples of the
            // numbers' size. The kernel wrote its part before the flag of the slot or wave, and doesn't write again
            // before `sent`. The peers' cards wrote theirs before the flags that `has` saw, and write again three
            // operations later, after this one has ended. The sums belong to this thread until `summed` is up, and then
            // nobody writes to them.
            unsafe { self.summer.add(&sum) };
            added[rail] = true;
        }
        *added == [true; 2]
    }

    /// One partner after the other: `run_direct_pairwise_3phase`. A phase starts when both partners are done with the
    /// one before, so that never two ranks send to a third one at once.
    fn in_phases(&mut self, slot: &Slot, at: usize, seq: u64, job: &Job, flags: u32) -> Step {
        let me = self.me;
        self.post_flag(at, seq, 0, &slot.phase[0])?;
        self.wait(|it, looks| {
            let ready = is_up(&slot.phase[0].0, seq);
            if !ready && looks % 4 == 0 {
                it.reap(0)?;
            }
            Ok(ready)
        })?;
        let mut both = false;
        for step in 0..PEERS as u32 {
            let (to, area) = turn(me, step, Way::Phases);
            let piece = job.first(0, to, area);
            both = both_rails(flags, piece.len, self.cables);
            self.post(at, seq, area, placed(layout::outgoing(at), at, area, piece), &slot.came[area as usize], flags)?;
            let next = step as usize + 1;
            if next == PEERS {
                break;
            }
            let mut told = false;
            self.wait(|it, looks| {
                let has_come = came(slot.came[area as usize].each_ref(), seq, both);
                if has_come && !told {
                    it.post_flag(at, seq, next as u32, &slot.phase[next])?;
                    told = true;
                }
                if has_come || looks % 4 == 0 {
                    it.reap(area as usize)?;
                }
                Ok(has_come && it.pending[area as usize] == [0; 2] && is_up(&slot.phase[next].0, seq))
            })?;
        }
        self.last_in_phases = Some((seq, both));
        Ok(())
    }

    /// Tells both neighbours in a ring of cables that this rank is ready, and waits for them. They hear it in the flags
    /// of the first phase and the last one. `areas` has the neighbours in this order.
    fn meet(&mut self, slot: &Slot, at: usize, seq: u64, areas: [u32; 2]) -> Step {
        self.post_flag(at, seq, areas[0], &slot.phase[0])?;
        self.post_flag(at, seq, areas[1], &slot.phase[2])?;
        self.wait_for_flags(areas, [&slot.phase[0], &slot.phase[2]], seq)
    }

    /// Waits for a flag of each neighbour, whose areas these are.
    fn wait_for_flags(&mut self, areas: [u32; 2], ready: [&Flag; 2], seq: u64) -> Step {
        self.wait(|it, looks| {
            let ready = ready.iter().all(|flag| is_up(&flag.0, seq));
            if !ready && looks % 4 == 0 {
                it.reap(areas[0] as usize)?;
                it.reap(areas[1] as usize)?;
            }
            Ok(ready)
        })
    }

    /// The same for a ring of cables: `run_direct_pairwise_3phase_var` with `is_ring4_`. Both neighbours come first, as
    /// each has a cable of its own. What is for the opposite rank takes both cables, half of it each way, and waits
    /// until they are free.
    ///
    /// Once both neighbours' pieces are there, all four ranks have begun this operation: either neighbour first had to
    /// hear from both of its own, and one of these is the opposite rank.
    fn in_two_phases(&mut self, slot: &Slot, at: usize, seq: u64, job: &Job, flags: u32) -> Step {
        let me = self.me;
        let near = [0, 1].map(|step| turn(me, step, Way::TwoPhases).1);
        self.meet(slot, at, seq, near)?;
        let mut both = false;
        for step in 0..PEERS as u32 {
            let (to, area) = turn(me, step, Way::TwoPhases);
            if step == 2 {
                self.wait(|it, looks| {
                    let has_come = near.iter().all(|area| came(slot.came[*area as usize].each_ref(), seq, both));
                    if has_come || looks % 4 == 0 {
                        it.reap(near[0] as usize)?;
                        it.reap(near[1] as usize)?;
                    }
                    Ok(has_come && near.iter().all(|area| it.pending[*area as usize] == [0; 2]))
                })?;
            }
            let piece = job.first(0, to, area);
            both = both_rails(flags, piece.len, true);
            self.post(at, seq, area, placed(layout::outgoing(at), at, area, piece), &slot.came[area as usize], flags)?;
        }
        self.last_in_phases = Some((seq, both));
        Ok(())
    }

    /// Everybody's bytes for everybody, around a ring of cables: `run_direct_ring4_allgather`. One half goes this way
    /// and the other one back, and each rank passes on what comes. So nothing goes through the memory of a CPU.
    fn around(&mut self, slot: &Slot, at: usize, seq: u64, whole: Piece) -> Step {
        let me = self.me;
        let (one, two) = halves(whole, true);
        let parts = [one, two.unwrap_or(one)];
        // The ranks after this one and before it, and their areas.
        let ways = [false, true];
        let next = ways.map(|back| around(me, 0, back).0);
        let areas = next.map(|rank| (rank ^ me) - 1);
        self.meet(slot, at, seq, areas)?;
        let pass = |it: &mut Self, step: u32, back: usize| {
            let (_, there, here) = around(me, step, ways[back]);
            let from = here.map_or(layout::outgoing(at), |area| layout::incoming(at, area as usize));
            let piece = placed(from, at, there, parts[back]);
            it.split(at, seq, areas[back], piece, slot.wave_came[there as usize][back].each_ref(), true)
        };
        pass(self, 0, 0)?;
        pass(self, 0, 1)?;
        let mut steps = [0; 2];
        while steps != [3; 2] {
            self.wait(|it, looks| {
                let mut moved = false;
                for back in 0..2 {
                    // What comes in this step is what the rank on the other side passes on in it.
                    let (step, sender) = (steps[back], next[1 - back]);
                    if step == 3 {
                        continue;
                    }
                    let (_, area, _) = around(sender, step, ways[back]);
                    if !came(slot.wave_came[area as usize][back].each_ref(), seq, true) {
                        continue;
                    }
                    if step < 2 {
                        pass(it, step + 1, back)?;
                    }
                    raise(&slot.came[area as usize][back].0, seq);
                    steps[back] += 1;
                    moved = true;
                }
                if !moved {
                    it.reap_now_and_then(looks)?;
                }
                Ok(moved)
            })?;
        }
        self.last_in_phases = Some((seq, true));
        Ok(())
    }

    /// A sum for which nothing goes to the opposite rank of a ring of cables: `run_ring4_paired_rs`. The partner gets the
    /// numbers for itself and for its opposite rank. The kernels add the latter to what this rank has for the same one,
    /// and that goes to the other neighbour. So each rank gets one number and one sum instead of three numbers.
    ///
    /// Once this has posted everything, all four ranks have begun this operation: the partner's numbers only went out
    /// when the opposite rank had told it so.
    fn in_pairs(&mut self, slot: &Slot, at: usize, seq: u64, job: &Job, flags: u32) -> Step {
        let me = self.me;
        // The partner, and the other neighbour. They hear that this rank is ready in the flags of their areas.
        let near = [0, 2];
        let both = both_rails(flags, job.first(0, me, 0).len, self.cables);
        for area in near {
            self.post_flag(at, seq, area, &slot.phase[area as usize])?;
        }
        self.wait_for_flags(near, near.map(|area| &slot.phase[area as usize]), seq)?;
        let send = |it: &mut Self, area: u32, second: Option<bool>| {
            let whole = job.first(0, partner(me, area), area);
            let piece = second.map_or(whole, |second| part(whole, second));
            // The last part raises the flags of the whole piece.
            let area = area as usize;
            let raised = if second == Some(false) { &slot.wave_came[area][0] } else { &slot.came[area] }.each_ref();
            let next = (in_pairs(me, area as u32) ^ me) - 1;
            let piece = placed(layout::outgoing(at), at, area as u32, piece);
            it.split(at, seq, next, piece, raised, both)
        };
        // What the partner needs for its sums goes first.
        send(self, 1, Some(false))?;
        send(self, 1, Some(true))?;
        send(self, 0, None)?;
        for second in [false, true] {
            let waited = self.wait(|it, looks| {
                it.reap_now_and_then(looks)?;
                Ok(is_up(&slot.wave_ready[usize::from(second)].0, seq))
            });
            // A kernel says so once it has added up what the partner sent, and nobody else knows which one is late.
            let flags = if second { &slot.came[1] } else { &slot.wave_came[1][0] };
            let silent = came(flags.each_ref(), seq, both);
            waited.map_err(|why| if why == fault::TOO_LATE && silent { fault::SILENT_GPU } else { why })?;
            send(self, 2, Some(second))?;
        }
        self.last_in_phases = Some((seq, both));
        Ok(())
    }

    /// The last rows of each rank for those ranks of a ring of cables that read them: `run_ring4_swa_boundary`. All other
    /// areas keep what is in them.
    ///
    /// If everybody gets everything, then a rank knows at the end that all others have begun this operation, and later
    /// ones write into a slot because of that. Here a rank tells both neighbours when it begins, and nothing goes to one
    /// of them before it has. Once it has heard from both, it tells the next rank so. That one then knows of its opposite
    /// rank too, and only then raises the flags of the areas that nobody fills.
    fn to_readers(&mut self, slot: &Slot, at: usize, seq: u64, whole: Piece, flags: u32) -> Step {
        let me = self.me;
        let both = both_rails(flags, whole.len, self.cables);
        let (one, two) = halves(whole, both);
        let parts = [Some(one), two];
        // The rank after this one, and the one before, with the flags that they raise.
        let near = [(me + 1) % 4, (me + 3) % 4];
        let areas = near.map(|rank| (rank ^ me) - 1);
        let (ready, all_ready) = ([&slot.phase[2], &slot.phase[0]], &slot.phase[1]);
        self.post_flag(at, seq, areas[0], &slot.phase[0])?;
        self.post_flag(at, seq, areas[1], &slot.phase[2])?;
        let (mut told, mut raised, mut sent) = (false, false, [[[false; 2]; 4]; 2]);
        for (which, to) in near.into_iter().enumerate() {
            for from in 0..4u32 {
                sent[which][from as usize] = parts.map(|part| part.is_none() || !gives(me, to, from));
            }
        }
        while !(told && raised && sent == [[[true; 2]; 4]; 2]) {
            self.wait(|it, looks| {
                let mut moved = false;
                let begun = ready.map(|flag| is_up(&flag.0, seq));
                if !told && begun == [true; 2] {
                    it.post_flag(at, seq, areas[0], all_ready)?;
                    (told, moved) = (true, true);
                }
                for (which, to) in near.into_iter().enumerate().filter(|(which, _)| begun[*which]) {
                    for (from, rail) in (0..4u32).flat_map(|from| [(from, 0), (from, 1)]) {
                        let here = source(me, from);
                        let is_here = here.is_none_or(|area| is_up(&slot.came[area as usize][rail].0, seq));
                        let Some(piece) = parts[rail].filter(|_| !sent[which][from as usize][rail] && is_here) else {
                            continue;
                        };
                        let start = here.map_or(layout::outgoing(at), |area| layout::incoming(at, area as usize));
                        let there = (to ^ from) - 1;
                        let piece = placed(start, at, there, piece);
                        it.write(at, seq, areas[which], rail, Some(piece), &slot.came[there as usize][rail])?;
                        (sent[which][from as usize][rail], moved) = (true, true);
                    }
                }
                if !raised && begun[0] && is_up(&all_ready.0, seq) {
                    for from in (0..4).filter(|from| *from != me && !reads(me, *from)) {
                        slot.came[((from ^ me) - 1) as usize].iter().for_each(|flag| raise(&flag.0, seq));
                    }
                    (raised, moved) = (true, true);
                }
                if !moved {
                    it.reap_now_and_then(looks)?;
                }
                Ok(moved)
            })?;
        }
        Ok(())
    }

    /// Looks until `look` says yes. It gets the count of its calls. Whatever stops the ring ends this too.
    fn wait(&mut self, mut look: impl FnMut(&mut Self, u32) -> Step<bool>) -> Step {
        let mut looks = 0u32;
        let mut patience = None;
        while !look(self, looks)? {
            match self.slab.fault() {
                fault::NONE => {}
                why => return Err(why),
            }
            if self.seen.stop.load(Acquire) {
                return Err(fault::SHUTDOWN);
            }
            if !patience.get_or_insert_with(|| Patience::new(PATIENCE)).lasts() {
                return Err(fault::TOO_LATE);
            }
            looks = looks.wrapping_add(1);
            cpu::pause();
        }
        Ok(())
    }

    /// Posts a piece for the peer of an area, on one rail or both, each with a flag after it: `post_direct_peer_split`.
    fn post(&mut self, at: usize, seq: u64, area: u32, piece: Piece, raised: &[Flag; 2], flags: u32) -> Step {
        self.split(at, seq, area, piece, raised.each_ref(), both_rails(flags, piece.len, self.cables))
    }

    fn split(&mut self, at: usize, seq: u64, area: u32, piece: Piece, raised: [&Flag; 2], both: bool) -> Step {
        let (first, second) = halves(piece, both);
        self.write(at, seq, area, 0, Some(first), raised[0])?;
        match second {
            Some(second) => self.write(at, seq, area, 1, Some(second), raised[1]),
            None => Ok(()),
        }
    }

    /// Raises a flag at the peer of an area: `post_direct_phase_ack`.
    fn post_flag(&mut self, at: usize, seq: u64, area: u32, raised: &Flag) -> Step {
        self.write(at, seq, area, 0, None, raised)
    }

    fn write(&mut self, at: usize, seq: u64, area: u32, rail: usize, piece: Option<Piece>, raised: &Flag) -> Step {
        let name = (at as u64) << SEQ_BITS | seq & ((1 << SEQ_BITS) - 1);
        let (area, flag) = (area as usize, self.slab.offset(&raised.0));
        let written = match &mut self.wires {
            Wires::Switch(links) => links[area][rail].write(piece, flag, seq, name),
            Wires::World(_, links) => links[area][rail].write(piece, flag, seq, name),
            Wires::Cables(cables) => cables.write(partner(self.me, area as u32), rail, piece, flag, seq, name),
        };
        written.map_err(|error| self.say(&error))?;
        self.pending[area][rail] += 1;
        self.sends[at].pending += 1;
        self.total += 1;
        self.seen.writes.fetch_add(1, Relaxed);
        self.seen.pending.store(self.total, Release);
        Ok(())
    }

    fn say(&self, error: &Error) -> u32 {
        eprintln!("rank {}: {error}", self.me);
        self.slab.note(error.0.clone());
        fault::NETWORK
    }

    /// Takes what has ended with one peer: `reap_peer_send_cqes`.
    fn reap(&mut self, area: usize) -> Step {
        for rail in 0..2 {
            if self.pending[area][rail] == 0 {
                continue;
            }
            let mut names = [0; 16];
            let written = match &mut self.wires {
                Wires::Switch(links) => links[area][rail].written(&mut names),
                Wires::World(_, links) => links[area][rail].written(&mut names),
                Wires::Cables(cables) => cables.written(partner(self.me, area as u32), rail, &mut names),
            };
            let count = written.map_err(|error| self.say(&error))?;
            for name in &names[..count] {
                let at = (name >> SEQ_BITS) as usize;
                let known = at < SLOTS
                    && self.sends[at].pending > 0
                    && self.pending[area][rail] > 0
                    && (self.sends[at].seq ^ name) << (64 - SEQ_BITS) == 0;
                if !known {
                    return Err(self.say(&Error("an unknown write ended".into())));
                }
                self.pending[area][rail] -= 1;
                self.sends[at].pending -= 1;
                self.total -= 1;
                self.give_back(at);
            }
        }
        self.seen.pending.store(self.total, Release);
        Ok(())
    }

    /// Takes what has ended with all peers. A failure stops the ring.
    fn reap_all(&mut self) -> Step {
        for area in 0..self.peers() {
            if let Err(why) = self.reap(area) {
                self.slab.stop_for(why);
                return Err(why);
            }
        }
        Ok(())
    }

    /// Asks one peer's queues every fourth time, so that what else is waited for is seen soon.
    fn reap_now_and_then(&mut self, looks: u32) -> Step {
        let peers = self.peers();
        if self.total > 0 && looks.is_multiple_of(4) { self.reap((looks / 4) as usize % peers) } else { Ok(()) }
    }

    /// Lets the kernels fill the slot again if all its writes have ended.
    fn give_back(&self, at: usize) {
        let sends = &self.sends[at];
        if !sends.posting && sends.pending == 0 && self.slab.fault() == fault::NONE {
            raise(&self.slab.slot(at).sent.0, sends.seq);
        }
    }
}

/// Whether a peer's piece is there, over each rail that it takes.
fn came(flags: [&Flag; 2], seq: u64, both: bool) -> bool {
    is_up(&flags[0].0, seq) && (!both || is_up(&flags[1].0, seq))
}

/// The flags for what the kernels wait for.
fn arrival(slot: &Slot, area: u32, wave: usize, one: bool) -> &[Flag; 2] {
    if one { &slot.came[area as usize] } else { &slot.wave_came[area as usize][wave] }
}

/// The flags for the halves of the opposite rank's bytes that a neighbour passes on: the first half, or `back`, the
/// second one. No kernel looks at them. Four waves use up all flags of waves, and have only one of these for each half.
fn flags_passed_on(slot: &Slot, waves: u32, wave: usize, back: usize) -> [&Flag; 2] {
    match (waves, wave) {
        (4, 3) => [&slot.part_came[0][back]; 2],
        (4, _) => [&slot.came[wave][back]; 2],
        _ => slot.wave_came[wave][2 + back].each_ref(),
    }
}

/// A piece with places in the slab instead of places in its areas. All slabs are alike, and a rank's area for its
/// partner has the same number as the partner's for it.
fn placed(outgoing: usize, slot: usize, area: u32, piece: Piece) -> Piece {
    Piece {
        from: outgoing as u64 + piece.from,
        at: layout::incoming(slot, area as usize) as u64 + piece.at,
        len: piece.len,
    }
}

#[cfg(test)]
mod tests {
    use crate::rounds::{Way, around, partner, turn};

    #[test]
    fn both_sides_mean_the_same_area() {
        for me in 0..4 {
            for step in 0..3 {
                for way in [Way::Turns, Way::FarFirst, Way::Phases, Way::TwoPhases] {
                    let (to, area) = turn(me, step, way);
                    assert_eq!((partner(me, area), partner(to, area)), (to, me));
                }
            }
        }
    }

    /// Whatever a rank passes on is what came one step before, and it ends up in the area of the rank whose it is.
    #[test]
    fn everything_goes_around() {
        for (me, back) in (0..4).flat_map(|me| [(me, false), (me, true)]) {
            let (mut whose, mut rank) = (vec![me], me);
            for step in 0..3 {
                let (to, there, here) = around(rank, step, back);
                assert_eq!(here.map_or(rank, |area| partner(rank, area)), me);
                assert_eq!(partner(to, there), me);
                whose.push(to);
                rank = to;
            }
            whose.sort();
            assert_eq!(whose, [0, 1, 2, 3]);
        }
    }
}
