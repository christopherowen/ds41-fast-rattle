//! Who may write into a slot, checked before a kernel is launched.
//!
//! The ring has three slots for what arrives, so an operation lands where the third one before it was. Nobody tells a
//! rank when the others have taken what they got. So this has to follow from the order of the launches:
//!
//! > Before a rank sends operation s + 3, it has waited for something that each other rank sent after it was done with s.
//!
//! All ranks launch the same in the same order. So what this rank has done before it sends an operation, each other one
//! has done before it sends the same one. That makes the rule a question about this rank's own streams, and
//! `order::Order` knows what they have waited for. An operation may come if one of these is so:
//!
//! - It goes in phases, and this rank is done with the slot. Both sides first say that they have begun it.
//! - There is an operation between the two that was sent after the old one was taken, and all others have begun it before
//!   this one goes out. That is so if it was taken itself. It is also so if it goes in phases or adds something up: the
//!   ring's thread takes one operation after the other, and is done with such a one only when all have begun it.
//!
//! A graph runs on one stream. So its operations are looked at once while it is recorded, on the streams that they are
//! given to, and then in each run, on the stream that runs it.
//!
//! The kernels count the operations themselves. `Slots` counts along, and `has_begun` compares the two.

use crate::device::Stream;
use crate::error::{Error, Result};
use crate::order::Order;
use ds41_ring::state::op;
use mover_ring::rounds;
use mover_ring::topology::WorldSize;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;

const SLOTS: u64 = mover_ring::layout::SLOTS as u64;
/// `kGpuDirectRingDecoupledBandSlots`: the places where the state keeps the numbers of bands.
pub const BANDS: usize = 8;

/// An operation, as the kernel that sends it says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct What {
    pub op: u32,
    pub count: usize,
    pub width: u32,
}

impl What {
    pub fn new(op: u32, count: usize, width: u32) -> Self {
        Self { op, count, width }
    }

    fn job(self, world: WorldSize) -> Option<rounds::WorldJob> {
        rounds::check_world(world, self.op, self.count as u64, self.width, 0)
    }

    /// Whether both sides first say that they have begun (phases or explicit RX credit).
    fn in_phases(self, world: WorldSize) -> bool {
        self.job(world).is_some_and(|job| job.in_phases || job.needs_rx_credit)
    }

    /// Whether the ring's thread is done with it only when all ranks have begun it. Else it sends the next one at once.
    fn needs_all(self, world: WorldSize) -> bool {
        self.job(world).is_some_and(|job| job.in_phases || job.needs_rx_credit || job.has_sum())
    }

    /// Whether the kernels that take it read this rank's own part where it went out from.
    fn is_read_at_home(self) -> bool {
        !matches!(self.op, op::SWAP_BYTES | op::PREFILL_SCATTER)
    }
}

impl fmt::Display for What {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.op {
            op::GATHER_BF16 | op::GATHER_BYTES => "a gather",
            op::SWAP_BYTES => "a swap",
            op::PREFILL_SCATTER => "a band",
            _ => "a sum",
        };
        write!(to, "{name} of {} x {} bytes", self.count, self.width)
    }
}

/// The newest work of a stream at some time: its number, and how much it had been given.
type Mark = (usize, u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Taken {
    No,
    /// It was waited for on this stream, and later kernels there read it without saying so.
    On(usize),
    By(Mark),
}

#[derive(Clone)]
struct Sent {
    number: u64,
    what: What,
    sent: Mark,
    taken: Taken,
    /// The operations that were taken for certain before this one was sent.
    after: Vec<u64>,
}

/// Which operation a kernel takes.
#[derive(Clone, Copy, Debug)]
pub enum Which {
    /// The last one, or so many before it.
    Last(u64),
    /// The one whose number is in this place for bands.
    Band(usize),
    /// One that a kernel of the layers has sent, or is sending in waves. It doesn't say so itself, so it counts as sent
    /// when it is waited for.
    Placed(What),
}

/// A place for the number of a band, and who has read that.
#[derive(Clone, Default)]
struct Place {
    number: u64,
    readers: Vec<Mark>,
}

#[derive(Clone)]
pub struct Slots {
    world: WorldSize,
    /// The number of the last operation.
    last: u64,
    /// The last operations, not more than there are slots.
    sent: VecDeque<Sent>,
    /// Who has read the number of the last operation since it was sent.
    readers: Vec<Mark>,
    places: [Place; BANDS],
}

impl Default for Slots {
    fn default() -> Self {
        Self::for_world(WorldSize::Tp4)
    }
}

impl Slots {
    pub fn for_world(world: WorldSize) -> Self {
        Self {
            world,
            last: 0,
            sent: VecDeque::new(),
            readers: Vec::new(),
            places: std::array::from_fn(|_| Place::default()),
        }
    }

    fn find(&self, number: u64) -> Option<&Sent> {
        self.sent.iter().find(|sent| sent.number == number)
    }

    /// Counts new work of a stream, which has to come after the last operation was sent: it asks the state for its
    /// number.
    fn reads_number(&self, order: &Order, stream: usize) -> Result<Mark> {
        let mark = (stream, order.next(stream));
        if let Some(last) = self.sent.back() {
            crate::check!(
                order.has_ended(stream, last.sent),
                "{} asks for the number of the last operation on the ring, and hasn't waited until operation {}, {}, \
                 was sent",
                order.name(stream),
                last.number,
                last.what
            );
        }
        Ok(mark)
    }

    fn is_taken(sent: &Sent, order: &Order, stream: usize) -> bool {
        match sent.taken {
            Taken::No => false,
            Taken::On(other) => order.is_behind(stream, other),
            Taken::By(mark) => order.has_ended(stream, mark),
        }
    }

    /// A kernel on this stream is about to send an operation. This comes before anything is launched for it. With a
    /// place, that keeps its number.
    pub fn sends(&mut self, order: &Order, stream: usize, what: What, place: Option<usize>) -> Result<()> {
        let sent = self.reads_number(order, stream)?;
        let (number, name) = (self.last + 1, order.name(stream));
        let place = place.map(|at| self.place(at)).transpose()?;
        let readers = self.readers.iter().chain(place.iter().flat_map(|&at| &self.places[at].readers));
        for &reader in readers {
            crate::check!(
                order.has_ended(stream, reader),
                "{name} sends operation {number}, {what}, on the ring, and hasn't waited for {}, which still asks for \
                 the number of an earlier one",
                order.name(reader.0)
            );
        }
        let after = self.sent.iter().filter(|old| Self::is_taken(old, order, stream));
        let after: Vec<u64> = after.map(|old| old.number).collect();
        if let Some(old) = number.checked_sub(SLOTS).and_then(|old| self.find(old)) {
            crate::check!(
                after.contains(&old.number),
                "operation {number} on the ring, {what}, would come into the slot of operation {}, {}, and {name} \
                 hasn't waited until that was taken",
                old.number,
                old.what
            );
            let between = |it: &Sent| {
                it.after.contains(&old.number) && (after.contains(&it.number) || it.what.needs_all(self.world))
            };
            crate::check!(
                what.in_phases(self.world) || self.sent.iter().any(between),
                "operation {number} on the ring, {what}, would come into the slot of operation {}, {}, which another \
                 rank may still read: {name} has waited for nothing that was sent after that was taken",
                old.number,
                old.what
            );
        }
        if self.sent.len() == SLOTS as usize {
            self.sent.pop_front();
        }
        self.sent.push_back(Sent { number, what, sent, taken: Taken::No, after });
        self.last = number;
        self.readers.clear();
        if let Some(at) = place {
            self.places[at] = Place { number, readers: Vec::new() };
        }
        Ok(())
    }

    /// Kernels are about to put something into the slot of the next operation, or of one so many after that.
    pub fn fills(&mut self, order: &Order, stream: usize, ahead: u64) -> Result<()> {
        let reader = self.reads_number(order, stream)?;
        let old = (self.last + 1).checked_add(ahead).and_then(|number| self.find(number.checked_sub(SLOTS)?));
        if let Some(old) = old.filter(|old| old.what.is_read_at_home()) {
            crate::check!(
                Self::is_taken(old, order, stream),
                "{} fills the slot of operation {} on the ring, {}, which this rank may still read there",
                order.name(stream),
                old.number,
                old.what
            );
        }
        self.readers.push(reader);
        Ok(())
    }

    /// The kernels that take an operation have been launched on this stream. If `more` come that don't say so, they are
    /// on this stream too.
    pub fn takes(&mut self, order: &Order, stream: usize, which: Which, more: bool) -> Result<()> {
        let number = match which {
            Which::Last(lag) => self.last.checked_sub(lag).filter(|&number| number > 0),
            Which::Band(place) => Some(self.places[self.place(place)?].number),
            Which::Placed(what) => {
                let is_it = |last: &Sent| {
                    let goes_on = match last.taken {
                        Taken::No => true,
                        Taken::On(_) => !more,
                        Taken::By(_) => false,
                    };
                    goes_on && last.what == what
                };
                if !self.sent.back().is_some_and(is_it) {
                    self.sends(order, stream, what, None)?;
                }
                Some(self.last)
            }
        };
        let mark = if let Which::Band(place) = which {
            let mark = (stream, order.next(stream));
            self.places[place].readers.push(mark);
            mark
        } else {
            let mark = self.reads_number(order, stream)?;
            self.readers.push(mark);
            mark
        };
        let name = order.name(stream);
        let sent = number.and_then(|number| self.sent.iter_mut().find(|sent| sent.number == number));
        let sent = sent.ok_or_else(|| {
            Error::new(format!(
                "{name} takes {which:?} on the ring, and that isn't in a slot: the last is {}",
                self.last
            ))
        })?;
        crate::check!(
            order.has_ended(stream, sent.sent),
            "{name} takes operation {} on the ring, {}, and hasn't waited until it was sent",
            sent.number,
            sent.what
        );
        sent.taken = if more { Taken::On(stream) } else { Taken::By(mark) };
        Ok(())
    }

    /// `count` is how many operations the kernels have begun, if the host has waited for all of them. It stays 0 if a
    /// stand-in for the GPU runs no kernels. On a GPU the first wait fails then.
    pub fn has_begun(&self, order: &Order, count: u64) -> Result<()> {
        let all_ended = self.sent.back().is_none_or(|last| order.host_knows(last.sent));
        crate::check!(
            !all_ended || count == 0 || count == self.last,
            "the kernels have begun {count} operations on the ring, and {} were expected",
            self.last
        );
        Ok(())
    }

    fn place(&self, at: usize) -> Result<usize> {
        crate::check!(at < BANDS, "there is no place {at} for the number of a band");
        Ok(at)
    }
}

/// The same, of the ring. What is only recorded into a graph doesn't come to the ring, so the count goes back after it.
#[derive(Default)]
pub struct Watch {
    now: RefCell<Slots>,
    /// The number of the graph that is being recorded, and what was there before it.
    before: RefCell<Option<(u64, Slots)>>,
}

impl Watch {
    pub fn for_world(world: WorldSize) -> Self {
        Self { now: RefCell::new(Slots::for_world(world)), before: RefCell::new(None) }
    }

    fn turn_to(&self, recording: Option<u64>) {
        let mut before = self.before.borrow_mut();
        if before.as_ref().map(|(number, _)| *number) != recording {
            if let Some((_, slots)) = before.take() {
                self.now.replace(slots);
            }
            *before = recording.map(|number| (number, self.now.borrow().clone()));
        }
    }

    /// Notes something about this stream.
    pub fn note(&self, on: &Stream, what: impl Fn(&mut Slots, &Order, usize) -> Result<()>) -> Result<()> {
        self.turn_to(on.recording());
        what(&mut self.now.borrow_mut(), on.device().order(), on.id())
    }

    /// `Slots::has_begun`, for the host, which doesn't ask in the middle of a graph.
    pub fn has_begun(&self, order: &Order, count: u64) -> Result<()> {
        self.turn_to(None);
        self.now.borrow().has_begun(order, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::order::Moment;

    /// 600 rows and 4 rows of a band, and 100 bytes, for each rank.
    const LARGE: What = What { op: op::PREFILL_SCATTER, count: 600 * 1280, width: 4 };
    const SMALL: What = What { op: op::PREFILL_SCATTER, count: 4 * 1280, width: 4 };
    const FEW: What = What { op: op::GATHER_BYTES, count: 100, width: 1 };
    /// The ranks add this up on their CPUs, and it doesn't go in phases.
    const SUM: What = What { op: op::SCATTER_THEN_GATHER, count: 1024, width: 4 };
    const PLACED: What = What { op: op::GATHER_BF16, count: 800, width: 2 };

    struct Try {
        order: Order,
        slots: Slots,
        main: usize,
        comm: usize,
    }

    impl Try {
        fn new() -> Self {
            let order = Order::default();
            let (main, comm) = (order.stream("main", true), order.stream("comm", false));
            Self { order, slots: Slots::default(), main, comm }
        }

        fn send(&mut self, stream: usize, what: What) -> Result<()> {
            self.slots.sends(&self.order, stream, what, None)
        }

        fn send_in(&mut self, stream: usize, what: What, place: usize) -> Result<()> {
            self.slots.sends(&self.order, stream, what, Some(place))
        }

        fn take(&mut self, stream: usize, which: Which) -> Result<()> {
            self.slots.takes(&self.order, stream, which, false)
        }

        /// The first stream waits for all that the other was given.
        fn wait(&self, stream: usize, other: usize) {
            let moment = self.order.moment(other);
            self.order.wait(stream, &moment);
        }
    }

    fn says<T>(got: Result<T>, what: &str) {
        let error = got.err().expect("this has to be refused");
        assert!(error.0.contains(what), "{}", error.0);
    }

    #[test]
    fn one_stream_may_send_and_take_in_turns() {
        let mut it = Try::new();
        for what in [LARGE, SMALL, FEW, SMALL, LARGE, FEW, FEW, FEW, SMALL] {
            it.send(it.main, what).unwrap();
            it.take(it.main, Which::Last(0)).unwrap();
        }
        it.slots.has_begun(&it.order, 8).unwrap();
        it.order.finished(it.main);
        it.slots.has_begun(&it.order, 9).unwrap();
        says(it.slots.has_begun(&it.order, 8), "begun 8 operations on the ring, and 9 were expected");
    }

    /// What the exam did until 24 December: a band, 100 bytes, a small band and 100 bytes, and only then the first sum.
    #[test]
    fn a_small_operation_may_not_follow_a_late_sum() {
        let mut it = Try::new();
        it.send(it.main, LARGE).unwrap();
        it.send(it.main, FEW).unwrap();
        it.take(it.main, Which::Last(0)).unwrap();
        it.take(it.main, Which::Last(1)).unwrap();
        it.send(it.main, SMALL).unwrap();
        // This rank is done with the band. But nothing was sent since that another rank could have waited for.
        says(
            it.send(it.main, FEW),
            "operation 4 on the ring, a gather of 100 x 1 bytes, would come into the slot of \
                                     operation 1, a band of 768000 x 4 bytes, which another rank may still read",
        );
        // Once the small band is there, the others were done with the large one.
        it.take(it.main, Which::Last(0)).unwrap();
        it.send(it.main, FEW).unwrap();
    }

    /// In phases, each side says that it has begun, so it is enough that each is done with its own slot.
    #[test]
    fn a_large_operation_may_follow_a_late_sum() {
        let mut it = Try::new();
        it.send(it.main, LARGE).unwrap();
        for _ in 0..5 {
            it.send(it.main, LARGE).unwrap();
            it.take(it.main, Which::Last(1)).unwrap();
        }
        // Nobody took the last one, but a small one goes out only when all have begun that, and after the last but one.
        it.send(it.main, SMALL).unwrap();
        says(it.send(it.main, FEW), "would come into the slot of operation 5");
    }

    /// A gather in two pieces, twice: the last piece is small, and goes out before the large one is taken.
    #[test]
    fn a_small_operation_may_follow_a_large_one_that_came_after_the_sum() {
        for (large, may) in [(LARGE, true), (SUM, true), (SMALL, false)] {
            let mut it = Try::new();
            it.send(it.main, large).unwrap();
            it.send(it.main, FEW).unwrap();
            it.take(it.main, Which::Last(1)).unwrap();
            it.take(it.main, Which::Last(0)).unwrap();
            it.send(it.main, large).unwrap();
            assert_eq!(it.send(it.main, FEW).is_ok(), may, "{large}");
        }
    }

    #[test]
    fn nothing_comes_into_a_slot_that_was_not_taken() {
        let mut it = Try::new();
        for _ in 0..3 {
            it.send(it.main, LARGE).unwrap();
        }
        says(it.send(it.main, LARGE), "main hasn't waited until that was taken");
        // It is taken now, but on another stream, for which this one has to wait.
        it.wait(it.comm, it.main);
        it.take(it.comm, Which::Last(2)).unwrap();
        says(
            it.send(it.main, LARGE),
            "main sends operation 4, a band of 768000 x 4 bytes, on the ring, and hasn't \
                                       waited for comm",
        );
        it.wait(it.main, it.comm);
        it.send(it.main, LARGE).unwrap();
        says(it.take(it.main, Which::Last(3)), "isn't in a slot");
    }

    /// `down_apart`: one stream sends the bands, and another one adds them up.
    #[test]
    fn bands_of_two_streams() {
        let mut it = Try::new();
        let mut taken = Vec::new();
        for i in 0..6 {
            if i >= 3 {
                let before: Moment = taken.remove(0);
                it.order.wait(it.main, &before);
            }
            it.slots.fills(&it.order, it.main, 0).unwrap();
            it.send_in(it.main, LARGE, i % 3).unwrap();
            it.wait(it.comm, it.main);
            it.take(it.comm, Which::Band(i % 3)).unwrap();
            taken.push(it.order.moment(it.comm));
        }
        says(it.send_in(it.main, LARGE, 0), "main sends operation 7");
        it.order.wait(it.main, &taken[0]);
        says(it.send_in(it.main, SMALL, 0), "which another rank may still read");
        it.send_in(it.main, LARGE, 0).unwrap();
        says(it.take(it.comm, Which::Band(0)), "hasn't waited until it was sent");
        says(it.take(it.comm, Which::Band(8)), "no place 8");
    }

    #[test]
    fn tp2_immediate_w2_reservation_checks_the_next_slot() {
        let mut it = Try::new();
        it.slots = Slots::for_world(WorldSize::Tp2);
        it.send(it.main, FEW).unwrap();
        for _ in 0..2 {
            it.send(it.main, LARGE).unwrap();
            it.take(it.main, Which::Last(0)).unwrap();
        }
        // The next send reuses the gather's slot. Looking one farther ahead misses the live reader.
        it.slots.fills(&it.order, it.main, 1).unwrap();
        says(it.slots.fills(&it.order, it.main, 0), "main fills the slot of operation 1");
        it.wait(it.comm, it.main);
        it.take(it.comm, Which::Last(2)).unwrap();
        it.wait(it.main, it.comm);
        it.slots.fills(&it.order, it.main, 0).unwrap();
    }

    #[test]
    fn tp2_w2_twenty_bands_then_a_small_collective() {
        for rows in [12_288, 16_384] {
            let mut it = Try::new();
            it.slots = Slots::for_world(WorldSize::Tp2);
            let band = What::new(op::PREFILL_SCATTER, rows / 2 * 256, 4);
            assert!(band.in_phases(WorldSize::Tp2));
            let mut taken = Vec::new();
            for i in 0..20 {
                if i >= 3 {
                    it.order.wait(it.main, &taken[i - 3]);
                }
                it.slots.fills(&it.order, it.main, 0).unwrap();
                if i == 19 {
                    it.order.wait(it.main, &taken[i - 2]);
                }
                it.send_in(it.main, band, i % 3).unwrap();
                it.wait(it.comm, it.main);
                it.take(it.comm, Which::Band(i % 3)).unwrap();
                taken.push(it.order.moment(it.comm));
            }
            it.wait(it.main, it.comm);
            it.send(it.main, SMALL).unwrap();
        }
    }

    /// Kernels of the layers send these. Some of them also take them.
    #[test]
    fn placed_rows_count_when_somebody_waits_for_them() {
        let mut it = Try::new();
        for number in 1..=4 {
            it.slots.takes(&it.order, it.main, Which::Placed(PLACED), true).unwrap();
            assert_eq!(it.slots.last, 2 * number - 1);
            it.slots.takes(&it.order, it.main, Which::Placed(PLACED), false).unwrap();
            assert_eq!(it.slots.last, 2 * number - 1);
            it.slots.takes(&it.order, it.main, Which::Placed(FEW), false).unwrap();
            assert_eq!(it.slots.last, 2 * number);
        }
        // Whoever takes this doesn't say so, and may still be at it.
        it.slots.takes(&it.order, it.main, Which::Placed(PLACED), true).unwrap();
        it.wait(it.comm, it.main);
        it.order.next(it.main);
        for _ in 0..2 {
            it.send(it.comm, FEW).unwrap();
            it.take(it.comm, Which::Last(0)).unwrap();
        }
        says(it.send(it.comm, LARGE), "comm hasn't waited until that was taken");
        says(it.slots.fills(&it.order, it.comm, 0), "comm fills the slot of operation 9");
        it.wait(it.comm, it.main);
        says(it.send(it.comm, FEW), "may still read");
        it.send(it.comm, LARGE).unwrap();
    }

    #[test]
    fn a_reservation_waits_for_what_is_read_at_home() {
        let mut it = Try::new();
        it.send(it.main, FEW).unwrap();
        it.wait(it.comm, it.main);
        it.take(it.comm, Which::Last(0)).unwrap();
        it.wait(it.main, it.comm);
        it.send(it.main, LARGE).unwrap();
        it.take(it.main, Which::Last(0)).unwrap();
        it.slots.fills(&it.order, it.main, 1).unwrap();
        // The number of the last one is known there, but who takes the first one is on neither.
        let mut it = Try::new();
        it.send(it.main, FEW).unwrap();
        says(it.slots.fills(&it.order, it.comm, 2), "comm asks for the number of the last operation");
        says(it.slots.fills(&it.order, it.main, 2), "main fills the slot of operation 1");
    }
}
