//! Check rank zero's posting order on a ring of cables. Its outgoing writes
//! complete before either neighbour has sent a piece back. Completions alone
//! cannot establish that rank two has begun this operation.
//!
//! Compile the real worker with a scripted writer and a delivery hook that advances
//! on unsuccessful polls. No network, GPU or scheduling delays are involved.

use mover_ring::{check, error, layout, link, rounds, slab, sum, topology};
use serve::{Server, Wires};
use slab::{Slab, is_up, raise};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

#[path = "../src/serve.rs"]
mod serve;

const SEQ: u64 = 1;
const NEAR: [usize; 2] = [0, 2]; // incoming areas for ranks 1 and 3

mod cpu {
    pub use mover_ring::cpu::{go_first, stay_on};
    use std::cell::Cell;

    use super::{Arc, NEAR, SEQ, Slab, layout, raise};

    // Only the worker's polls advance its arrivals. The test thread also
    // calls pause while draining, but it has no pending arrivals.
    thread_local! {
        static NEXT: Cell<Option<(Arc<Slab>, usize, bool)>> = const { Cell::new(None) };
    }

    pub fn schedule(slab: Arc<Slab>, reverse: bool) {
        NEXT.set(Some((slab, 0, reverse)));
    }

    pub fn pause() {
        if let Some((slab, i, reverse)) = NEXT.take() {
            let slot = slab.slot(layout::slot_of(SEQ));
            raise(&slot.came[NEAR[if reverse { 1 - i } else { i }]][0].0, SEQ);
            if i + 1 < NEAR.len() {
                NEXT.set(Some((slab, i + 1, reverse)));
            }
        }
        mover_ring::cpu::pause();
    }
}

mod sparknet {
    use super::{Arc, NEAR, SEQ, Slab, cpu, error::Result, is_up, layout, rounds::Piece};

    pub struct Writer {
        slab: Arc<Slab>,
        pending: [Vec<u64>; 4],
        finished: usize,
        reverse: bool,
        pub posts: Vec<(u32, bool)>,
        pub at_opposite: Vec<[bool; 2]>,
    }

    impl Writer {
        pub fn new(slab: Arc<Slab>, reverse: bool) -> Self {
            Self { slab, reverse, pending: Default::default(), finished: 0, posts: Vec::new(), at_opposite: Vec::new() }
        }

        pub fn write(&mut self, to: u32, rail: usize, piece: Option<Piece>, _: u64, seq: u64, name: u64) -> Result<()> {
            assert_eq!((rail, seq), (0, SEQ));
            self.posts.push((to, piece.is_some()));
            if to == 2 {
                // Snapshot the flags at the write. They may change before
                // the thread stops, even when the write was too early.
                let slot = self.slab.slot(layout::slot_of(seq));
                self.at_opposite.push(NEAR.map(|area| is_up(&slot.came[area][0].0, seq)));
            }
            self.pending[to as usize].push(name);
            Ok(())
        }

        pub fn written(&mut self, to: u32, rail: usize, names: &mut [u64; 16]) -> Result<usize> {
            assert_eq!(rail, 0);
            let completed = &mut self.pending[to as usize];
            let count = completed.len();
            names[..count].copy_from_slice(completed);
            completed.clear();
            self.finished += count;
            // Two readiness flags and two neighbouring pieces are all
            // acknowledged. Deliver neither incoming piece until we wait.
            if self.finished == 4 && count != 0 {
                cpu::schedule(self.slab.clone(), self.reverse);
            }
            Ok(count)
        }
    }
}

fn arrivals_at_opposite(reverse: bool) -> [bool; 2] {
    let slab = Arc::new(Slab::ordinary(0).unwrap());
    let slot = slab.slot(layout::slot_of(SEQ));
    // A phased exchange of FP32 pieces, one rail each. Both neighbours
    // have announced readiness, but their incoming data is still absent.
    slot.request.op.store(6, Relaxed);
    slot.request.items.store(rounds::ONE_PHASE / 4 + 1, Relaxed);
    slot.request.width.store(4, Relaxed);
    slot.request.flags.store(0, Relaxed);
    for area in NEAR {
        raise(&slot.phase[area].0, SEQ);
        assert!(!is_up(&slot.came[area][0].0, SEQ));
    }
    raise(&slab.control().begun, SEQ);
    raise(&slot.ready.0, SEQ);

    let wires = Wires::Cables(sparknet::Writer::new(slab.clone(), reverse));
    let server = Server::start(0, slab.clone(), wires, None).unwrap();
    server.drain().unwrap();
    let Some(Wires::Cables(writer)) = server.stop() else { panic!("cable worker did not return") };
    slab.is_well().unwrap();
    assert!(is_up(&slot.sent.0, SEQ));
    assert_eq!(writer.posts, [(1, false), (3, false), (1, true), (3, true), (2, true)]);
    assert_eq!(writer.at_opposite.len(), 1);
    writer.at_opposite[0]
}

#[test]
fn two_neighbours_must_arrive_before_the_opposite_write() {
    let seen = [false, true].map(arrivals_at_opposite);
    assert_eq!(seen, [[true, true]; 2], "opposite write before both neighbours arrived");
}
