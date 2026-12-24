//! What is known to have ended before what.
//!
//! Work on one stream runs in the order in which it was given. Work on two streams runs in any order, unless one of
//! them waits for an event of the other. `Order` follows that: for each stream it keeps how far each other one is known
//! to be, and the same for the host. Each buffer has a `Log` of the work that uses it. Before new work touches a
//! buffer, the log says whether all that it could disturb is known to have ended, and if not, the mover stops.
//!
//! So a missing wait is an error on the first try, also with the stand-ins that have no GPU, and not a wrong number on
//! some day. The original has no such check.

use crate::error::Result;
use std::cell::{Cell, RefCell};
use std::ops::Range;

/// How much of each stream's work is known to have ended, by the stream's number.
pub type Moment = Vec<u64>;

/// The number of the default stream, on which the copies run that the host waits for.
pub const DEFAULT: usize = 0;

struct Line {
    name: &'static str,
    /// What had ended when the newest work here starts. The stream's own entry counts all that it was given.
    known: Moment,
    /// Whether the stream and the default one wait for each other, as they do for a stream made without
    /// `CU_STREAM_NON_BLOCKING`.
    tied: bool,
}

#[derive(Default)]
struct State {
    lines: Vec<Line>,
    host: Moment,
}

pub struct Order(RefCell<State>);

fn learn(known: &mut Moment, other: &Moment) {
    if known.len() < other.len() {
        known.resize(other.len(), 0);
    }
    for (mine, theirs) in known.iter_mut().zip(other) {
        *mine = (*mine).max(*theirs);
    }
}

fn knows(known: &Moment, stream: usize, count: u64) -> bool {
    known.get(stream).is_some_and(|&ended| ended >= count)
}

impl Default for Order {
    fn default() -> Self {
        let order = Self(RefCell::default());
        order.stream("default", false);
        order
    }
}

impl Order {
    /// A new stream's number.
    pub fn stream(&self, name: &'static str, tied: bool) -> usize {
        let mut state = self.0.borrow_mut();
        let known = state.host.clone();
        state.lines.push(Line { name, known, tied });
        state.lines.len() - 1
    }

    /// Counts new work on a stream. It starts after all that the host knows of.
    pub fn next(&self, stream: usize) -> u64 {
        let state = &mut *self.0.borrow_mut();
        let mut known = std::mem::take(&mut state.lines[stream].known);
        learn(&mut known, &state.host);
        if stream == DEFAULT {
            state.lines.iter().filter(|line| line.tied).for_each(|line| learn(&mut known, &line.known));
        } else if state.lines[stream].tied {
            learn(&mut known, &state.lines[DEFAULT].known);
        }
        if known.len() <= stream {
            known.resize(stream + 1, 0);
        }
        known[stream] += 1;
        let count = known[stream];
        state.lines[stream].known = known;
        count
    }

    /// What will have ended when an event that is recorded now happens.
    pub fn moment(&self, stream: usize) -> Moment {
        self.next(stream);
        self.0.borrow().lines[stream].known.clone()
    }

    /// The stream waits for an event.
    pub fn wait(&self, stream: usize, moment: &Moment) {
        self.next(stream);
        learn(&mut self.0.borrow_mut().lines[stream].known, moment);
    }

    /// Whether a stream has waited for all that another one was given.
    pub fn is_behind(&self, stream: usize, other: usize) -> bool {
        let state = self.0.borrow();
        // A stream that was given nothing yet has no count.
        let [known, given] = [stream, other].map(|line| state.lines[line].known.get(other).copied().unwrap_or(0));
        known >= given
    }

    /// Whether this work of some stream has ended for certain when the newest work of this one starts.
    pub fn has_ended(&self, stream: usize, (other, count): (usize, u64)) -> bool {
        knows(&self.0.borrow().lines[stream].known, other, count)
    }

    /// The same for what the host does next.
    pub fn host_knows(&self, (other, count): (usize, u64)) -> bool {
        knows(&self.0.borrow().host, other, count)
    }

    pub fn name(&self, stream: usize) -> &'static str {
        self.0.borrow().lines[stream].name
    }

    /// Fails if a stream hasn't waited for all that the others were given.
    pub fn has_waited(&self, stream: usize, others: &[usize]) -> Result<()> {
        for &other in others {
            let [name, its] = [stream, other].map(|line| self.0.borrow().lines[line].name);
            crate::check!(self.is_behind(stream, other), "{name} ends a graph without waiting for {its}");
        }
        Ok(())
    }

    /// The host has waited for an event.
    pub fn reached(&self, moment: &Moment) {
        learn(&mut self.0.borrow_mut().host, moment);
    }

    /// The host has waited for all that a stream was given.
    pub fn finished(&self, stream: usize) {
        let state = &mut *self.0.borrow_mut();
        learn(&mut state.host, &state.lines[stream].known);
    }
}

/// One use of a part of a buffer. The host's own uses aren't here, since they end before it does anything else.
struct Use {
    bytes: Range<usize>,
    stream: usize,
    count: u64,
    writes: bool,
}

/// The work that uses a buffer and that the host hasn't waited for yet, and what the host has in its own hands.
#[derive(Default)]
pub struct Log {
    uses: RefCell<Vec<Use>>,
    /// How many parts the host reads now, or -1 if it writes one.
    host: Cell<isize>,
}

/// The host has a part of a buffer in its hands until this goes away.
pub struct Held<'a> {
    host: &'a Cell<isize>,
    writes: bool,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.host.set(if self.writes { 0 } else { self.host.get() - 1 });
    }
}

impl Log {
    /// Notes that the newest work of a stream uses these bytes. It fails if other work may still be at them.
    pub fn used_by(&self, order: &Order, stream: usize, name: &str, bytes: Range<usize>, writes: bool) -> Result<()> {
        let host = self.host.get();
        crate::check!(host == 0 || (host > 0 && !writes), "the host still has `{name}` in its hands");
        let count = order.next(stream);
        let state = order.0.borrow();
        let known = &state.lines[stream].known;
        let mut uses = self.uses.borrow_mut();
        uses.retain(|old| !knows(&state.host, old.stream, old.count));
        for old in uses.iter().filter(|old| (writes || old.writes) && overlap(&old.bytes, &bytes)) {
            crate::check!(
                knows(known, old.stream, old.count),
                "`{name}` is {} on {} while {} on {} may still run: nothing waits for it",
                if writes { "written" } else { "read" }, state.lines[stream].name,
                if old.writes { "writing it" } else { "reading it" }, state.lines[old.stream].name
            );
        }
        // Whoever has to wait for one of these will wait for the new one too, which comes after them.
        uses.retain(|old| {
            let inside = bytes.start <= old.bytes.start && old.bytes.end <= bytes.end;
            !(inside && (writes || !old.writes) && knows(known, old.stream, old.count))
        });
        uses.push(Use { bytes, stream, count, writes });
        Ok(())
    }

    /// The host takes these bytes to read or to write them. It fails if work on the GPU may still be at them.
    pub fn used_by_host(&self, order: &Order, name: &str, bytes: Range<usize>, writes: bool) -> Result<Held<'_>> {
        let state = order.0.borrow();
        let mut uses = self.uses.borrow_mut();
        uses.retain(|old| !knows(&state.host, old.stream, old.count));
        for old in uses.iter().filter(|old| (writes || old.writes) && overlap(&old.bytes, &bytes)) {
            crate::check!(
                false,
                "the host {} `{name}` while {} on {} may still run: nothing waited for it",
                if writes { "writes" } else { "reads" }, if old.writes { "writing it" } else { "reading it" },
                state.lines[old.stream].name
            );
        }
        let host = self.host.get();
        crate::check!(host == 0 || (host > 0 && !writes), "the host has `{name}` in its hands already");
        self.host.set(if writes { -1 } else { host + 1 });
        Ok(Held { host: &self.host, writes })
    }

    /// Whether nothing on the GPU can still be at these bytes.
    pub fn is_idle_at(&self, order: &Order, bytes: &Range<usize>) -> bool {
        let state = order.0.borrow();
        let uses = self.uses.borrow();
        uses.iter().all(|old| !overlap(&old.bytes, bytes) || knows(&state.host, old.stream, old.count))
    }

    /// Whether nothing on the GPU can still be at the buffer.
    pub fn is_idle(&self, order: &Order) -> bool {
        let state = order.0.borrow();
        self.uses.borrow().iter().all(|old| knows(&state.host, old.stream, old.count))
    }
}

fn overlap(one: &Range<usize>, other: &Range<usize>) -> bool {
    one.start < other.end && other.start < one.end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_has_to_wait_for_what_another_one_writes() {
        let (order, log) = (Order::default(), Log::default());
        let (main, aux) = (order.stream("main", true), order.stream("aux", false));
        log.used_by(&order, main, "x", 0..8, true).unwrap();
        log.used_by(&order, aux, "x", 8..16, false).unwrap();
        let wrong = log.used_by(&order, aux, "x", 0..8, false).unwrap_err();
        assert_eq!(wrong.0, "`x` is read on aux while writing it on main may still run: nothing waits for it");
        let event = order.moment(main);
        order.wait(aux, &event);
        log.used_by(&order, aux, "x", 0..8, false).unwrap();
        // The event says nothing about what comes after it.
        log.used_by(&order, main, "x", 0..4, false).unwrap();
        log.used_by(&order, main, "y", 0..4, true).unwrap_err();
    }

    #[test]
    fn a_stream_knows_whether_it_has_waited_for_others() {
        let order = Order::default();
        let (main, aux) = (order.stream("main", true), order.stream("aux", false));
        order.has_waited(main, &[main, aux]).unwrap();
        let started = order.moment(main);
        order.wait(aux, &started);
        let done = order.moment(aux);
        assert_eq!(order.has_waited(main, &[main, aux]).unwrap_err().0, "main ends a graph without waiting for aux");
        order.wait(main, &done);
        order.has_waited(main, &[main, aux]).unwrap();
        order.next(aux);
        order.has_waited(main, &[main, aux]).unwrap_err();
    }

    #[test]
    fn two_streams_may_read_at_once() {
        let (order, log) = (Order::default(), Log::default());
        let (main, aux) = (order.stream("main", true), order.stream("aux", false));
        log.used_by(&order, main, "x", 0..8, false).unwrap();
        log.used_by(&order, aux, "x", 0..8, false).unwrap();
        // Waiting for one of the readers isn't enough.
        let event = order.moment(main);
        order.wait(aux, &event);
        log.used_by(&order, main, "x", 0..8, true).unwrap_err();
        log.used_by(&order, aux, "x", 0..8, true).unwrap();
    }

    #[test]
    fn the_host_reads_only_what_has_arrived() {
        let (order, log) = (Order::default(), Log::default());
        let main = order.stream("main", true);
        log.used_by(&order, main, "h", 0..8, true).unwrap();
        assert!(log.used_by_host(&order, "h", 0..8, false).is_err());
        assert!(!log.is_idle(&order));
        order.finished(main);
        let held = log.used_by_host(&order, "h", 0..8, true).unwrap();
        assert!(log.used_by_host(&order, "h", 0..8, false).is_err());
        log.used_by(&order, main, "h", 0..8, false).unwrap_err();
        drop(held);
        assert!(log.is_idle(&order));
        // What the GPU only reads, the host may read too, but not change.
        log.used_by(&order, main, "h", 0..8, false).unwrap();
        let held = log.used_by_host(&order, "h", 0..8, false).unwrap();
        log.used_by(&order, main, "h", 0..8, false).unwrap();
        log.used_by(&order, main, "h", 0..8, true).unwrap_err();
        drop(held);
        assert!(log.used_by_host(&order, "h", 0..8, true).is_err());
    }

    #[test]
    fn waiting_for_one_stream_covers_what_it_waited_for() {
        let (order, log) = (Order::default(), Log::default());
        let (main, aux) = (order.stream("main", true), order.stream("aux", false));
        log.used_by(&order, aux, "x", 0..8, true).unwrap();
        let event = order.moment(aux);
        order.wait(main, &event);
        order.finished(main);
        assert!(log.used_by_host(&order, "x", 0..8, false).is_ok());
    }

    #[test]
    fn the_default_stream_and_a_tied_one_wait_for_each_other() {
        let (order, log) = (Order::default(), Log::default());
        let (main, aux) = (order.stream("main", true), order.stream("aux", false));
        log.used_by(&order, main, "x", 0..8, true).unwrap();
        log.used_by(&order, DEFAULT, "x", 0..8, true).unwrap();
        log.used_by(&order, main, "x", 0..8, true).unwrap();
        log.used_by(&order, aux, "x", 0..8, true).unwrap_err();
    }
}
