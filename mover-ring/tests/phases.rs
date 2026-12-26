//! Check in which order a rank of a ring of cables posts its writes, in the operations in which that matters. Its
//! outgoing writes complete before anything has come from a neighbour. Completions alone cannot establish that another
//! rank has begun this operation, or that its bytes are here.
//!
//! Compile the real worker with a scripted writer. What comes from others and from the GPU is a list of events, and the
//! next one happens only when the worker has looked and found nothing to do. No network, GPU or scheduling delays are
//! involved.

use mover_ring::{check, error, layout, link, rounds, slab, sum};
use serve::{Server, Wires};
use slab::{Slab, is_up, raise};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

#[path = "../src/serve.rs"]
mod serve;

const SEQ: u64 = 1;

type Event = fn(&layout::Slot);

mod cpu {
    pub use mover_ring::cpu::{go_first, stay_on};
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    use super::{Arc, Event, SEQ, Slab, layout};

    // Only the worker's polls bring the next event. The test thread also calls pause while draining, but it has none.
    thread_local! {
        static NEXT: RefCell<Option<(Arc<Slab>, VecDeque<Event>)>> = const { RefCell::new(None) };
        static HAPPENED: Cell<usize> = const { Cell::new(0) };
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
        mover_ring::cpu::pause();
    }
}

mod sparknet {
    use super::{Arc, Event, SEQ, Slab, cpu, error::Result, rounds::Piece};

    pub struct Writer {
        slab: Arc<Slab>,
        pending: [Vec<u64>; 4],
        finished: usize,
        /// So many writes are acknowledged before the first event.
        first: usize,
        events: Vec<Event>,
        /// To whom, whether it is more than a flag, and after how many events.
        pub posts: Vec<(u32, bool, usize)>,
    }

    impl Writer {
        pub fn new(slab: Arc<Slab>, first: usize, events: Vec<Event>) -> Self {
            Self { slab, first, events, pending: Default::default(), finished: 0, posts: Vec::new() }
        }

        pub fn write(&mut self, to: u32, rail: usize, piece: Option<Piece>, _: u64, seq: u64, name: u64) -> Result<()> {
            assert_eq!((rail, seq), (0, SEQ));
            self.posts.push((to, piece.is_some(), cpu::happened()));
            self.pending[to as usize].push(name);
            Ok(())
        }

        pub fn written(&mut self, to: u32, rail: usize, names: &mut [u64; 16]) -> Result<usize> {
            assert_eq!(rail, 0);
            let completed = &mut self.pending[to as usize];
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

/// What rank `me` posts for this operation, with one rail for each piece.
fn posts(
    me: u32,
    (op, items, width, flags): (u32, u64, u32, u32),
    first: usize,
    events: &[Event],
) -> Vec<(u32, bool, usize)> {
    let slab = Arc::new(Slab::ordinary(me).unwrap());
    let slot = slab.slot(layout::slot_of(SEQ));
    slot.request.op.store(op, Relaxed);
    slot.request.items.store(items, Relaxed);
    slot.request.width.store(width, Relaxed);
    slot.request.flags.store(flags, Relaxed);
    raise(&slab.control().begun, SEQ);
    raise(&slot.ready.0, SEQ);

    let wires = Wires::Cables(sparknet::Writer::new(slab.clone(), first, events.to_vec()));
    let server = Server::start(me, slab.clone(), wires, None).unwrap();
    server.drain().unwrap();
    let Some(Wires::Cables(writer)) = server.stop() else { panic!("cable worker did not return") };
    slab.is_well().unwrap();
    assert!(is_up(&slot.sent.0, SEQ));
    writer.posts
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
