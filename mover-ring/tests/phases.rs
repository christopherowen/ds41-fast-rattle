//! Check in which order a rank of a ring of cables posts its writes, in the operations in which that matters. Its
//! outgoing writes complete before anything has come from a neighbour. Completions alone cannot establish that another
//! rank has begun this operation, or that its bytes are here.
//!
//! Compile the real worker with a scripted writer. What comes from others and from the GPU is a list of events, and the
//! next one happens only when the worker has looked and found nothing to do. No network, GPU or scheduling delays are
//! involved.

use mover_ring::{check, error, layout, rounds, slab, sum, topology};
use serve::{Server, Wires};
use slab::{Slab, is_up, raise};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicUsize};

// There is no switch here.
#[allow(dead_code)]
#[path = "../src/serve.rs"]
mod serve;

const SEQ: u64 = 1;

type Event = fn(&layout::Slot);

mod link {
    pub use mover_ring::link::{Direct, Patience};

    /// Less than it really is, since some tests wait for its end.
    pub const PATIENCE: std::time::Duration = std::time::Duration::from_secs(2);
}

mod cpu {
    pub use mover_ring::cpu::{go_first, stay_on};
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    use super::{Arc, Event, Relaxed, SEQ, Slab, Watched, layout};

    // Only the worker's polls bring the next event. The test thread also calls pause while draining, but it has none.
    thread_local! {
        static NEXT: RefCell<Option<(Arc<Slab>, VecDeque<Event>)>> = const { RefCell::new(None) };
        static HAPPENED: Cell<usize> = const { Cell::new(0) };
        static WATCHED: RefCell<Option<Arc<Watched>>> = const { RefCell::new(None) };
    }

    pub fn watch(watched: &Arc<Watched>) {
        WATCHED.set(Some(watched.clone()));
    }

    pub fn schedule(slab: Arc<Slab>, events: &[Event]) {
        NEXT.set(Some((slab, events.iter().copied().collect())));
    }

    /// How many events there have been.
    pub fn happened() -> usize {
        HAPPENED.get()
    }

    pub fn pause() {
        NEXT.with_borrow_mut(|next| {
            if let Some((slab, events)) = next
                && let Some(event) = events.pop_front()
            {
                event(slab.slot(layout::slot_of(SEQ)));
                HAPPENED.set(HAPPENED.get() + 1);
            }
        });
        WATCHED.with_borrow(|watched| watched.iter().for_each(|watched| _ = watched.paused.fetch_add(1, Relaxed)));
        mover_ring::cpu::pause();
    }
}

/// What a test knows of two operations in a row, while they run.
#[derive(Default)]
struct Watched {
    /// How many writes each operation has had, by its number.
    writes: [AtomicUsize; 3],
    /// The cards say of no write that it has ended.
    slow: AtomicBool,
    /// How often the worker has found nothing to do, since its first write.
    paused: AtomicUsize,
}

mod sparknet {
    use super::{Arc, Event, Relaxed, SEQ, Slab, Watched, cpu, error::Result, rounds::Piece};

    pub struct Writer {
        slab: Arc<Slab>,
        pending: [[Vec<u64>; 2]; 4],
        finished: usize,
        /// So many writes are acknowledged before the first event.
        first: usize,
        events: Vec<Event>,
        /// To whom, whether it is more than a flag, and after how many events.
        pub posts: Vec<(u32, bool, usize)>,
        /// The rail of each.
        pub rails: Vec<usize>,
        watched: Option<Arc<Watched>>,
    }

    impl Writer {
        pub fn new(slab: Arc<Slab>, first: usize, events: Vec<Event>) -> Self {
            let (posts, rails) = (Vec::new(), Vec::new());
            Self { slab, first, events, pending: Default::default(), finished: 0, posts, rails, watched: None }
        }

        pub fn watched(slab: Arc<Slab>, watched: Arc<Watched>) -> Self {
            Self { watched: Some(watched), ..Self::new(slab, usize::MAX, Vec::new()) }
        }

        pub fn write(&mut self, to: u32, rail: usize, piece: Option<Piece>, _: u64, seq: u64, name: u64) -> Result<()> {
            if let Some(watched) = &self.watched {
                cpu::watch(watched);
                watched.writes[seq as usize].fetch_add(1, Relaxed);
            } else {
                assert_eq!(seq, SEQ);
            }
            self.posts.push((to, piece.is_some(), cpu::happened()));
            self.rails.push(rail);
            self.pending[to as usize][rail].push(name);
            Ok(())
        }

        pub fn written(&mut self, to: u32, rail: usize, names: &mut [u64; 16]) -> Result<usize> {
            if let Some(watched) = &self.watched
                && watched.slow.load(Relaxed)
            {
                return Ok(0);
            }
            let completed = &mut self.pending[to as usize][rail];
            let count = completed.len();
            names[..count].copy_from_slice(completed);
            completed.clear();
            if (self.finished..self.finished + count).contains(&(self.first - 1)) {
                cpu::schedule(self.slab.clone(), &self.events);
            }
            self.finished += count;
            Ok(count)
        }
    }
}

/// Whom rank `me` writes to, whether it is more than a flag, and after how many events.
type Posts = Vec<(u32, bool, usize)>;
/// The kind of an operation, its numbers and their width, and its flags.
type Asked = (u32, u64, u32, u32);

/// What a kernel writes to begin operation `seq`.
fn begin(slab: &Slab, seq: u64, (op, items, width, flags): Asked) {
    let slot = slab.slot(layout::slot_of(seq));
    slot.request.op.store(op, Relaxed);
    slot.request.items.store(items, Relaxed);
    slot.request.width.store(width, Relaxed);
    slot.request.flags.store(flags, Relaxed);
    raise(&slab.control().begun, seq);
    raise(&slot.ready.0, seq);
}

/// What rank `me` posts for this operation, on which rails, and what goes wrong.
fn runs(me: u32, asked: Asked, first: usize, events: &[Event]) -> (Posts, Vec<usize>, u32) {
    let slab = Arc::new(Slab::ordinary(me).unwrap());
    let slot = slab.slot(layout::slot_of(SEQ));
    begin(&slab, SEQ, asked);

    let wires = Wires::Cables(sparknet::Writer::new(slab.clone(), first, events.to_vec()));
    let server = Server::start(me, slab.clone(), wires, None).unwrap();
    // `drain` has the same patience as the worker, and might give up first.
    while slab.fault() == layout::fault::NONE && !is_up(&slot.sent.0, SEQ) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ends = server.drain();
    let Some(Wires::Cables(writer)) = server.stop() else { panic!("cable worker did not return") };
    assert_eq!(ends.is_ok(), slab.fault() == layout::fault::NONE);
    assert_eq!(ends.is_ok(), is_up(&slot.sent.0, SEQ));
    (writer.posts, writer.rails, slab.fault())
}

/// The same for an operation that ends well, with one rail for each piece.
fn posts(me: u32, asked: Asked, first: usize, events: &[Event]) -> Posts {
    let (posts, rails, fault) = runs(me, asked, first, events);
    assert_eq!(fault, layout::fault::NONE, "{}", layout::fault::why(fault));
    assert!(rails.iter().all(|rail| *rail == 0));
    posts
}

fn up(flag: &layout::Flag) {
    raise(&flag.0, SEQ);
}

#[test]
fn two_neighbours_must_arrive_before_the_opposite_write() {
    // An exchange of FP32 pieces in phases. Both neighbours are ready, but their pieces come only once the writes of
    // both flags and both pieces are acknowledged.
    let ready: Event = |slot| [0, 2].into_iter().for_each(|area| up(&slot.phase[area]));
    let came: [Event; 2] = [|slot| up(&slot.came[0][0]), |slot| up(&slot.came[2][0])];
    for came in [came, [came[1], came[0]]] {
        let seen = posts(0, (4, rounds::ONE_PHASE / 4 + 1, 4, 0), 2, &[ready, came[0], came[1]]);
        assert_eq!(seen, [(1, false, 0), (3, false, 0), (1, true, 1), (3, true, 1), (2, true, 3)]);
    }
}

#[test]
fn sums_in_pairs_wait_for_both_neighbours_and_for_the_kernels() {
    let ready: [Event; 2] = [|slot| up(&slot.phase[0]), |slot| up(&slot.phase[2])];
    for ready in [ready, [ready[1], ready[0]]] {
        let seen = posts(
            0,
            (6, 600_000, 4, 0),
            2,
            &[
                ready[0],
                ready[1],
                // The partner's numbers for the other neighbour, in two parts. They are no sums yet.
                |slot| up(&slot.wave_came[1][0][0]),
                |slot| up(&slot.came[1][0]),
                |slot| up(&slot.wave_ready[0]),
                |slot| up(&slot.wave_ready[1]),
                |slot| [&slot.came[0][0], &slot.wave_came[2][0][0], &slot.came[2][0]].into_iter().for_each(up),
            ],
        );
        let numbers = [(1, true, 2); 3];
        assert_eq!(seen, [&[(1, false, 0), (3, false, 0)][..], &numbers, &[(3, true, 5), (3, true, 6)]].concat());
    }
}

#[test]
fn sums_in_pairs_that_never_come_are_only_late_on_this_rank_if_the_partner_sent() {
    use layout::fault::{SILENT_GPU, TOO_LATE};
    let ready: Event = |slot| [0, 2].into_iter().for_each(|area| up(&slot.phase[area]));
    let first: Event = |slot| up(&slot.wave_came[1][0][0]);
    let second: Event = |slot| up(&slot.came[1][0]);
    let sums: Event = |slot| up(&slot.wave_ready[0]);
    // What happens, how much goes to the partner and to the other neighbour, and who is late then.
    let ends: [(&[Event], usize, usize, u32); 4] = [
        (&[ready], 3, 0, TOO_LATE),
        (&[ready, first, second], 3, 0, SILENT_GPU),
        (&[ready, first, sums], 3, 1, TOO_LATE),
        (&[ready, first, sums, second], 3, 1, SILENT_GPU),
    ];
    std::thread::scope(|scope| {
        for (events, partner, other, late) in ends {
            scope.spawn(move || {
                let (posts, _, fault) = runs(0, (6, 600_000, 4, 0), 2, events);
                let given = |to| posts.iter().filter(|post| post.0 == to && post.1).count();
                assert_eq!((given(1), given(3), fault), (partner, other, late), "after {} events", events.len());
            });
        }
    });
}

/// Begins two operations of rank 0. Of the first one all has come that `comes` says, and the second one needs the wires
/// for itself. It may not begin while the writes of the first are on their way, if `slow`, nor before `last` has come.
fn second_waits(first: Asked, comes: Event, slow: bool, last: Event) {
    // In pairs, around, and in phases.
    for second in [(6, 600_000, 4, 0), (8, 200_000, 1, 1), (4, rounds::ONE_PHASE / 4 + 1, 4, 0)] {
        let slab = Arc::new(Slab::ordinary(0).unwrap());
        let watched = Arc::new(Watched { slow: slow.into(), ..Default::default() });
        comes(slab.slot(layout::slot_of(SEQ)));
        begin(&slab, SEQ, first);
        begin(&slab, SEQ + 1, second);
        let wires = Wires::Cables(sparknet::Writer::watched(slab.clone(), watched.clone()));
        let server = Server::start(0, slab.clone(), wires, None).unwrap();
        let until = |what: &dyn Fn() -> bool| {
            while !what() {
                assert_eq!(slab.fault(), layout::fault::NONE);
                std::thread::yield_now();
            }
        };
        until(&|| server.counts().operations == 1);
        // If it doesn't wait for that, then it writes before it waits for anything else.
        let before = watched.paused.load(Relaxed);
        until(&|| watched.paused.load(Relaxed) > before + 1000);
        assert!(watched.writes[1].load(Relaxed) > 0);
        assert_eq!(watched.writes[2].load(Relaxed), 0, "{second:?} didn't wait");
        watched.slow.store(false, Relaxed);
        last(slab.slot(layout::slot_of(SEQ)));
        until(&|| watched.writes[2].load(Relaxed) > 0);
        server.stop();
    }
}

#[test]
fn who_needs_the_wires_alone_waits_for_the_writes_before() {
    second_waits((8, 100, 1, 0), |_| {}, true, |_| {});
}

#[test]
fn who_needs_the_wires_alone_waits_for_the_last_piece_of_the_phases_before() {
    // The opposite rank's piece comes last.
    let comes: Event =
        |slot| [&slot.phase[0], &slot.phase[2], &slot.came[0][0], &slot.came[2][0]].into_iter().for_each(up);
    second_waits((4, rounds::ONE_PHASE / 4 + 1, 4, 0), comes, false, |slot| up(&slot.came[1][0]));
}

#[test]
fn last_rows_go_to_those_who_are_ready() {
    // Rank 2 gives its own rows to rank 3, and passes those of rank 3 on to rank 1. It doesn't read those of rank 0.
    fn nobody_fills_it(slot: &layout::Slot) {
        assert!(!is_up(&slot.came[1][0].0, SEQ), "rank 2 can't know yet that rank 0 has begun");
    }
    let seen = posts(
        2,
        (8, 50_000, 1, rounds::LAST_ROWS),
        2,
        &[
            |slot| up(&slot.phase[2]),
            |slot| up(&slot.came[0][0]),
            |slot| up(&slot.phase[0]),
            nobody_fills_it,
            |slot| up(&slot.came[2][0]),
            nobody_fills_it,
            |slot| up(&slot.phase[1]),
        ],
    );
    assert_eq!(seen, [(3, false, 0), (1, false, 0), (3, true, 1), (3, false, 3), (1, true, 3)]);
}

#[test]
fn each_half_of_the_last_rows_is_passed_on_once_it_is_here() {
    // Rank 2 has the rows of rank 3 in two halves, and the one on the first rail comes first.
    let events: [Event; 5] = [
        |slot| [0, 2].into_iter().for_each(|area| up(&slot.phase[area])),
        |slot| up(&slot.came[0][0]),
        |_| {},
        |slot| up(&slot.came[0][1]),
        |slot| up(&slot.phase[1]),
    ];
    for swapped in [false, true] {
        let mut events = events;
        if swapped {
            events.swap(1, 3);
        }
        let (posts, rails, fault) = runs(2, (8, 50_000, 1, rounds::LAST_ROWS | 1), 2, &events);
        assert_eq!(fault, layout::fault::NONE);
        let passed_on = posts.iter().zip(rails).filter(|((to, more, _), _)| *to == 1 && *more);
        let passed_on: Vec<_> = passed_on.map(|((_, _, after), rail)| (rail, *after)).collect();
        assert_eq!(passed_on, if swapped { [(1, 2), (0, 4)] } else { [(0, 2), (1, 4)] });
    }
}
