//! How orders and answers go through the two pipes to the engine.
//!
//! Orders 33 to 35 connect the ranks and have words of their own (`cards`). All others are in `orders`.
//!
//! A message is two words, its kind and how many words follow, and then these. The mover answers each order before it
//! reads the next one. An order may also come over the network cards (`early`). If anything goes wrong, it says so in a
//! last answer and ends: what the GPU has may be wrong then, and only the engine can decide what to do about that.

use crate::cards;
use crate::check;
use crate::early::{self, Early};
use crate::error::{During, Error, Result};
use crate::orders::{Answer, Order};
use crate::ring::Ring;
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};

/// More than any order has. The largest is a pass of 16384 rows, with all pages of 64 slots.
const MOST_WORDS: u32 = 1 << 24;

/// The next message, or nothing if the pipe ends before it.
pub fn read(from: &mut impl Read) -> Result<Option<(u32, Vec<u32>)>> {
    let mut head = [0; 8];
    let mut have = 0;
    while have < head.len() {
        match from.read(&mut head[have..]) {
            Ok(0) if have == 0 => return Ok(None),
            Ok(0) => return Err(Error::new("the pipe ends in the middle of a message")),
            Ok(more) => have += more,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error).during("read from the pipe"),
        }
    }
    let [kind, count] = [0, 4].map(|at| u32::from_le_bytes(head[at..at + 4].try_into().expect("these are four bytes")));
    check!(count <= MOST_WORDS, "a message of {count} words");
    let mut bytes = vec![0; count as usize * 4];
    from.read_exact(&mut bytes).during("read a message from the pipe")?;
    let words = bytes.chunks_exact(4).map(|four| u32::from_le_bytes(four.try_into().expect("these are four bytes")));
    Ok(Some((kind, words.collect())))
}

pub fn write(to: &mut impl Write, kind: u32, words: &[u32]) -> Result<()> {
    to.write_all(&message(kind, words)?).and_then(|()| to.flush()).during("write to the pipe")
}

/// The bytes of a message.
fn message(kind: u32, words: &[u32]) -> Result<Vec<u8>> {
    let count = u32::try_from(words.len()).ok().filter(|&count| count <= MOST_WORDS);
    let count = count.ok_or_else(|| Error::new(format!("a message of {} words", words.len())))?;
    Ok([kind, count].iter().chain(words).flat_map(|word| word.to_le_bytes()).collect())
}

/// Where orders come from.
pub trait Source: Read {
    /// Whether there is something to read, or nobody is there any more who could write.
    fn has_more(&self) -> Result<bool>;
}

impl Source for File {
    fn has_more(&self) -> Result<bool> {
        let mut asked = libc::pollfd { fd: self.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: it is one descriptor, which lives as long as the call.
        let found = unsafe { libc::poll(&mut asked, 1, 0) };
        // A signal is no reason to end: whoever asks will ask again.
        Ok(found > 0)
    }
}

/// The pipe for orders, which is the standard input. It has no buffer here, or `has_more` wouldn't see what is in that.
pub fn orders() -> Result<File> {
    // SAFETY: this only copies a descriptor, and the copy belongs to nobody else.
    let orders = unsafe {
        let orders = libc::fcntl(libc::STDIN_FILENO, libc::F_DUPFD_CLOEXEC, 3);
        if orders < 0 {
            return Err(std::io::Error::last_os_error()).during("take the pipe for orders");
        }
        File::from_raw_fd(orders)
    };
    Ok(orders)
}

/// The pipe for answers, which is the standard output. Whatever a library prints there goes to the errors from now on.
pub fn answers() -> Result<File> {
    // SAFETY: these only copy descriptors, and `answers` belongs to nobody else.
    let answers = unsafe {
        let answers = libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3);
        if answers < 0 || libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) < 0 {
            return Err(std::io::Error::last_os_error()).during("take the pipe for answers");
        }
        File::from_raw_fd(answers)
    };
    Ok(answers)
}

/// Whoever carries out orders.
pub trait Obey {
    fn obey(&mut self, order: Order) -> Result<Answer>;

    /// Carries out an order, or a row of them, one after the other. Then the answer is that to the last one.
    fn obey_all(&mut self, order: Order) -> Result<Answer> {
        let Order::Row { orders } = order else { return self.obey(order) };
        let mut answer = Answer::Done;
        for order in orders {
            check!(answer == Answer::Done, "the answer to an order in a row would be lost");
            answer = self.obey(order)?;
        }
        Ok(answer)
    }

    /// Carries out an order that connects the ranks.
    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        Err(Error::new(format!("order {} is for a ring", order.kind())))
    }

    /// What brings orders over the network cards, if anything does.
    fn ring(&self) -> Option<&dyn Ring> {
        None
    }
}

/// Carries out orders until the last one, or until something goes wrong.
pub fn serve(from: &mut impl Source, to: &mut impl Write, mover: &mut impl Obey) -> Result<()> {
    let mut counts = Counts::default();
    loop {
        let done = next(from, mover, &mut counts);
        let told = match &done {
            Ok((kind, words, _)) => write(to, *kind, words),
            Err(error) => {
                let failed = Answer::Failed(error.to_string());
                write(to, failed.kind(), &failed.words())
            }
        };
        // The others wait for their copies of an order, also if this rank can't carry it out. Else they would only say
        // that it didn't come, and not what is wrong with it.
        if let (Err(_), Some(ring)) = (&done, mover.ring()) {
            ring.all_passed_on();
        }
        // The first of the two is why it ends.
        let (_, _, last) = done?;
        told?;
        if last {
            if counts.both > 0 {
                let Counts { both, first } = counts;
                eprintln!("mover: {both} orders went over the network cards too, and {first} of them came there first");
            }
            return Ok(());
        }
    }
}

/// How many orders came over the network cards too, and how many of these before the engine's copy.
#[derive(Default)]
struct Counts {
    both: u64,
    first: u64,
}

/// The engine's next order.
fn from_engine(from: &mut impl Read) -> Result<(u32, Vec<u32>)> {
    read(from)?.ok_or_else(|| Error::new("the engine is gone"))
}

/// What came over the network cards, which is one message and nothing else.
fn from_cards(mut order: &[u8]) -> Result<(u32, Vec<u32>)> {
    let message = read(&mut order)?;
    let whole = message.filter(|_| order.is_empty());
    whole.ok_or_else(|| Error::new("the network cards brought more or less than an order"))
}

/// The kind and the words of the answer to the next order, and whether that was the last one.
fn next(from: &mut impl Source, mover: &mut impl Obey, counts: &mut Counts) -> Result<(u32, Vec<u32>, bool)> {
    let way = mover.ring().and_then(|ring| ring.orders());
    let mut heard = Vec::new();
    if let (Some(ring), Some(Early { sends: false, .. })) = (mover.ring(), way) {
        if early::is_first(from, ring, &mut heard)? {
            let done = carry_out(&heard, way, mover);
            // The engine only expects an answer to an order that it gave, also if the answer is an error.
            let given = from_engine(from);
            let (message, answer) = done?;
            check_same(&message, &given?)?;
            counts.both += 1;
            counts.first += 1;
            return Ok((answer.kind(), answer.words(), false));
        }
    }
    let given = from_engine(from)?;
    let (kind, words) = &given;
    if cards::is_one(*kind) {
        let answer = mover.meet(cards::Order::read(*kind, words)?)?;
        return Ok((answer.kind(), answer.words(), false));
    }
    let order = Order::read(*kind, words)?;
    if let Some(ring) = mover.ring().filter(|_| early::is_for_all(&order)) {
        if let Some(way) = way.filter(|way| way.has(&order, words.len())) {
            if way.sends {
                ring.pass_on(&message(*kind, words)?)?;
            } else {
                early::wait(ring, &mut heard)?;
                check_same(&from_cards(&heard)?, &given)?;
            }
            counts.both += 1;
        } else {
            ring.wait_for_all(early::LATEST)?;
        }
    }
    let last = order == Order::Stop;
    let answer = mover.obey_all(order)?;
    Ok((answer.kind(), answer.words(), last))
}

/// Carries out an order that came over the network cards before the engine gave it.
fn carry_out(heard: &[u8], way: Option<Early>, mover: &mut impl Obey) -> Result<((u32, Vec<u32>), Answer)> {
    let message = from_cards(heard)?;
    let order = Order::read(message.0, &message.1)?;
    check!(way.is_some_and(|way| way.has(&order, message.1.len())), "order {} came over the network cards", message.0);
    Ok((message, mover.obey_all(order)?))
}

fn check_same(heard: &(u32, Vec<u32>), given: &(u32, Vec<u32>)) -> Result<()> {
    let (one, other) = (heard.0, given.0);
    check!(heard == given, "order {one} came over the network cards, and the engine gave another one, {other}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::time::Duration;

    /// Each of them alone. What happens with a row has its own test.
    fn one_of_each() -> Vec<Order> {
        let all = crate::orders::tests::one_of_each();
        all.into_iter().filter(|order| !matches!(order, Order::Row { .. })).collect()
    }

    /// Keeps what it is told, and fails at one order.
    #[derive(Default)]
    struct Fake {
        got: Vec<Order>,
        fails_at: Option<usize>,
    }

    impl Obey for Fake {
        fn obey(&mut self, order: Order) -> Result<Answer> {
            self.got.push(order);
            check!(self.fails_at != Some(self.got.len()), "the GPU is broken");
            Ok(if self.got.last() == Some(&Order::Experts) { Answer::Experts(vec![0; 12]) } else { Answer::Done })
        }
    }

    impl Source for &[u8] {
        fn has_more(&self) -> Result<bool> {
            Ok(true)
        }
    }

    /// Gives a byte at a time.
    struct Slowly<'a>(&'a [u8]);

    impl Source for Slowly<'_> {
        fn has_more(&self) -> Result<bool> {
            Ok(true)
        }
    }

    impl Read for Slowly<'_> {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let most = to.len().min(1);
            self.0.read(&mut to[..most])
        }
    }

    fn all() -> Vec<u8> {
        let mut bytes = Vec::new();
        for order in one_of_each() {
            write(&mut bytes, order.kind(), &order.words()).unwrap();
        }
        bytes
    }

    fn answers(mut bytes: &[u8]) -> Vec<Answer> {
        let mut answers = Vec::new();
        while let Some((kind, words)) = read(&mut bytes).unwrap() {
            answers.push(Answer::read(kind, &words).unwrap());
        }
        answers
    }

    /// What `Fake` says to these.
    fn each_answer(orders: &[Order]) -> Vec<Answer> {
        orders
            .iter()
            .map(|order| if *order == Order::Experts { Answer::Experts(vec![0; 12]) } else { Answer::Done })
            .collect()
    }

    #[test]
    fn each_order_gets_an_answer() {
        let (mut said, mut mover) = (Vec::new(), Fake::default());
        assert_eq!(serve(&mut Slowly(&all()), &mut said, &mut mover), Ok(()));
        assert_eq!(mover.got, one_of_each());
        assert_eq!(answers(&said), each_answer(&one_of_each()));
    }

    #[test]
    fn a_row_is_carried_out_in_turn_and_gets_the_last_answer() {
        let alone = [Order::Forget { numbers: vec![1] }, Order::Reset { slots: vec![2] }, Order::Experts];
        let row = Order::Row { orders: alone.to_vec() };
        let (mut words, mut said, mut mover) = (Vec::new(), Vec::new(), Fake::default());
        write(&mut words, row.kind(), &row.words()).unwrap();
        write(&mut words, 17, &[]).unwrap();
        assert_eq!(serve(&mut &words[..], &mut said, &mut mover), Ok(()));
        assert_eq!(mover.got, [&alone[..], &[Order::Stop]].concat());
        assert_eq!(answers(&said), [Answer::Experts(vec![0; 12]), Answer::Done]);
        // Nothing after an order that fails is carried out.
        for fails_at in 1..=alone.len() {
            let (mut said, mut mover) = (Vec::new(), Fake { fails_at: Some(fails_at), ..Fake::default() });
            assert!(serve(&mut &words[..], &mut said, &mut mover).is_err());
            assert_eq!(mover.got, alone[..fails_at]);
            assert_eq!(answers(&said), [Answer::Failed("the GPU is broken".into())]);
        }
        // Over the network cards it goes in one piece, and is the same there.
        let coming = vec![(0, bytes(&[row.clone()]).concat())];
        for (sends, coming, sent) in [(true, vec![], 1), (false, coming, 0)] {
            let (done, got, said, passed_on, _) =
                with_cards(&[row.clone(), Order::Stop], coming, sends, false, 0, None);
            assert_eq!((done, got.len(), passed_on.len()), (Ok(()), 4, sent));
            assert_eq!(said, [Answer::Experts(vec![0; 12]), Answer::Done]);
        }
        // An answer that isn't `Done` would be lost.
        let lost = Order::Row { orders: vec![Order::Experts, Order::Forget { numbers: vec![] }] };
        assert!(Fake::default().obey_all(lost).is_err());
    }

    #[test]
    fn it_stops_at_the_first_failure_and_says_why() {
        let (mut said, mut mover) = (Vec::new(), Fake { fails_at: Some(3), ..Fake::default() });
        assert!(serve(&mut &all()[..], &mut said, &mut mover).is_err());
        assert_eq!(mover.got.len(), 3);
        assert_eq!(answers(&said), [Answer::Done, Answer::Done, Answer::Failed("the GPU is broken".into())]);
    }

    #[test]
    fn an_order_that_ends_early_or_is_unknown_does_nothing() {
        let all = all();
        for end in [0, 1, 7, 8, 30] {
            let (mut said, mut mover) = (Vec::new(), Fake::default());
            assert!(serve(&mut &all[..end], &mut said, &mut mover).is_err());
            assert!(mover.got.is_empty());
            assert!(matches!(answers(&said)[..], [Answer::Failed(_)]));
        }
        for (kind, words) in [(99, vec![]), (4, vec![0]), (13, vec![1, 64])] {
            let (mut bytes, mut said, mut mover) = (Vec::new(), Vec::new(), Fake::default());
            write(&mut bytes, kind, &words).unwrap();
            assert!(serve(&mut &bytes[..], &mut said, &mut mover).is_err());
            assert!(mover.got.is_empty());
            assert!(matches!(answers(&said)[..], [Answer::Failed(_)]));
        }
        let long = [4u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat();
        assert!(read(&mut &long[..]).is_err());
    }

    /// Network cards that note what they are asked to send, and bring what is in `coming`: how many orders have to be
    /// answered before, and the message.
    struct Cards {
        early: Early,
        sent: RefCell<Vec<Vec<u8>>>,
        coming: RefCell<VecDeque<(usize, Vec<u8>)>>,
        /// So often they have nothing, before each order.
        late: usize,
        looks: Cell<usize>,
        /// What happens, in its order.
        log: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Ring for Cards {
        fn orders(&self) -> Option<Early> {
            Some(self.early)
        }

        fn pass_on(&self, order: &[u8]) -> Result<()> {
            self.log.borrow_mut().push("sent");
            self.sent.borrow_mut().push(order.to_vec());
            Ok(())
        }

        fn all_passed_on(&self) {
            self.log.borrow_mut().push("gone out");
        }

        fn wait_for_all(&self, within: Duration) -> Result<()> {
            assert_eq!(within, early::LATEST);
            self.log.borrow_mut().push("met");
            Ok(())
        }

        fn hear(&self, order: &mut Vec<u8>) -> Result<bool> {
            let answered = self.log.borrow().iter().filter(|&&what| what == "answered").count();
            if self.coming.borrow().front().is_none_or(|&(before, _)| answered < before) {
                return Ok(false);
            }
            self.looks.set(self.looks.get() + 1);
            if self.looks.get() <= self.late {
                return Ok(false);
            }
            self.looks.set(0);
            self.log.borrow_mut().push("heard");
            *order = self.coming.borrow_mut().pop_front().expect("it isn't empty").1;
            Ok(true)
        }
    }

    struct WithCards {
        fake: Fake,
        cards: Cards,
    }

    impl Obey for WithCards {
        fn obey(&mut self, order: Order) -> Result<Answer> {
            self.cards.log.borrow_mut().push("obeyed");
            self.fake.obey(order)
        }

        fn ring(&self) -> Option<&dyn Ring> {
            Some(&self.cards)
        }
    }

    /// The engine's pipe, of which `there` says when it has something. `left` is what is still to come of an order.
    struct Engine<'a> {
        orders: &'a [u8],
        left: usize,
        there: bool,
        log: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Read for Engine<'_> {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            if let (0, Some(&[a, b, c, d])) = (self.left, self.orders.get(4..8)) {
                self.log.borrow_mut().push("read");
                self.left = 8 + 4 * u32::from_le_bytes([a, b, c, d]) as usize;
            }
            let got = self.orders.read(to)?;
            self.left -= got;
            Ok(got)
        }
    }

    impl Source for Engine<'_> {
        fn has_more(&self) -> Result<bool> {
            Ok(self.there)
        }
    }

    struct Answers(Vec<u8>, Rc<RefCell<Vec<&'static str>>>);

    impl Write for Answers {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.1.borrow_mut().push("answered");
            self.0.write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    const MOST: usize = 4080;

    fn bytes(orders: &[Order]) -> Vec<Vec<u8>> {
        orders.iter().map(|order| message(order.kind(), &order.words()).unwrap()).collect()
    }

    /// Whether the test's cards are to carry it. This says it again, word by word, and doesn't ask `Early`.
    fn goes(order: &Order) -> bool {
        ![1, 2, 3, 17].contains(&order.kind()) && 8 + 4 * order.words().len() <= MOST
    }

    /// What a mover does with the engine's orders and with what the cards bring: its result, the orders it carried out,
    /// its answers, what it sent, and what happened.
    #[allow(clippy::type_complexity)]
    fn with_cards(
        engine: &[Order],
        coming: Vec<(usize, Vec<u8>)>,
        sends: bool,
        there: bool,
        late: usize,
        fails_at: Option<usize>,
    ) -> (Result<()>, Vec<Order>, Vec<Answer>, Vec<Vec<u8>>, Vec<&'static str>) {
        let log = Rc::new(RefCell::new(Vec::new()));
        let cards = Cards {
            early: Early { sends, most: MOST },
            sent: RefCell::default(),
            coming: RefCell::new(coming.into()),
            late,
            looks: Cell::new(0),
            log: log.clone(),
        };
        let mut mover = WithCards { fake: Fake { fails_at, ..Fake::default() }, cards };
        let mut said = Answers(Vec::new(), log.clone());
        let orders = bytes(engine).concat();
        let mut from = Engine { orders: &orders, left: 0, there, log: log.clone() };
        let done = serve(&mut from, &mut said, &mut mover);
        let log = log.borrow().clone();
        (done, mover.fake.got, answers(&said.0), mover.cards.sent.into_inner(), log)
    }

    #[test]
    fn rank_0_sends_each_order_on_that_all_get_and_that_fits() {
        let mut orders = one_of_each();
        orders.insert(4, Order::Ahead { slot: 0, from: 0, tokens: vec![5; 2000] });
        let (done, got, said, sent, log) = with_cards(&orders, vec![], true, true, 0, None);
        assert_eq!((done, &got), (Ok(()), &orders));
        assert_eq!(said, each_answer(&orders));
        let due: Vec<Order> = orders.iter().filter(|order| goes(order)).cloned().collect();
        assert!(due.len() > 15 && due.len() < orders.len());
        assert_eq!(sent, bytes(&due));
        // The others can begin before rank 0 does.
        assert!(log.windows(2).all(|two| two[0] != "sent" || two[1] == "obeyed"));
        assert!(!log.contains(&"gone out"));
        // The ranks meet right before an order that only goes over TCP, if all have it. Nothing else makes them meet.
        let long = |order: &&Order| ![1, 2, 3, 17].contains(&order.kind()) && !goes(order);
        assert_eq!(log.iter().filter(|&&what| what == "met").count(), orders.iter().filter(long).count());
        assert!(log.contains(&"met"));
        assert!(log.windows(2).all(|two| two[0] != "met" || two[1] == "obeyed"));
    }

    #[test]
    fn all_ranks_meet_before_an_order_that_is_too_long_for_a_message() {
        let long = Order::Ahead { slot: 0, from: 0, tokens: vec![5; 2000] };
        assert!(!goes(&long));
        for sends in [true, false] {
            let (done, got, _, sent, log) = with_cards(&[long.clone()], vec![], sends, true, 0, None);
            // The pipe ends without `Stop`.
            assert_eq!((done.is_err(), got.len(), sent.len()), (true, 1, 0));
            assert_eq!(log[..4], ["read", "met", "obeyed", "answered"]);
        }
    }

    #[test]
    fn rank_0_ends_only_after_its_last_order_has_gone_out() {
        let (done, _, said, _, log) = with_cards(&[Order::Warm, Order::Stop], vec![], true, true, 0, Some(1));
        assert_eq!(done, Err(Error::new("the GPU is broken")));
        assert_eq!(said, [Answer::Failed("the GPU is broken".into())]);
        // Its own engine hears of it first, as a rank that is gone would take seconds.
        assert_eq!(log, ["read", "sent", "obeyed", "answered", "gone out"]);
    }

    #[test]
    fn the_first_copy_is_carried_out_and_the_other_one_is_there_before_the_answer() {
        let orders = one_of_each();
        let coming: Vec<_> = bytes(&orders).into_iter().enumerate().filter(|&(at, _)| goes(&orders[at])).collect();
        for (there, late) in [(false, 0), (false, 40), (true, 0), (true, 40), (true, 100), (true, 1000)] {
            let (done, got, said, sent, log) = with_cards(&orders, coming.clone(), false, there, late, None);
            assert_eq!((done, &got), (Ok(()), &orders));
            assert_eq!(said, each_answer(&orders));
            assert!(sent.is_empty());
            let (mut reads, mut hears, mut obeyed, mut firsts) = (0, 0, 0, 0);
            for what in log {
                match what {
                    "read" => reads += 1,
                    "heard" => hears += 1,
                    "obeyed" => {
                        firsts += usize::from(reads == obeyed);
                        obeyed += 1;
                    }
                    "met" => assert!(reads == obeyed + 1 && !goes(&orders[obeyed])),
                    _ => {
                        assert_eq!((reads, obeyed), (obeyed, reads));
                        assert_eq!(hears, orders[..obeyed].iter().filter(|order| goes(order)).count());
                    }
                }
            }
            // The cards were looked at 64 times before the pipe was.
            assert_eq!(firsts, if there && late > 64 { 0 } else { coming.len() });
        }
    }

    #[test]
    fn two_copies_that_differ_end_it() {
        let orders = [Order::Warm, Order::Reset { slots: vec![3] }, Order::Stop];
        let other = Order::Reset { slots: vec![4] };
        for (there, late, carried_out) in [(false, 0, 2), (true, 100, 1)] {
            let two = [other.clone(), Order::Warm];
            for wrong in [bytes(&two[..1]).concat(), bytes(&two).concat(), vec![4, 0, 0]] {
                let coming = vec![(0, bytes(&orders[..1]).concat()), (1, wrong)];
                let (done, got, said, _, _) = with_cards(&orders, coming, false, there, late, None);
                assert!(done.is_err());
                assert!(got.len() <= carried_out);
                assert!(matches!(said[..], [Answer::Done, Answer::Failed(_)]), "{said:?}");
            }
        }
        // Nothing that the engine may keep to itself comes over the cards.
        let map = [Order::Map { slabs: vec![1] }];
        let (done, got, ..) = with_cards(&map, vec![(0, bytes(&map).concat())], false, false, 0, None);
        assert!(done.is_err() && got.is_empty());
    }

    #[test]
    fn an_early_order_is_only_answered_if_the_engine_gives_it_too() {
        let early = vec![(0, bytes(&[Order::Warm]).concat())];
        let (done, got, said, _, _) = with_cards(&[], early, false, false, 0, None);
        assert_eq!((done.is_err(), got.len()), (true, 1));
        assert!(matches!(said[..], [Answer::Failed(_)]));
        // If it fails, that is the reason, and it is said after the engine's order.
        let orders = [Order::Warm, Order::Stop];
        let first = vec![(0, bytes(&orders[..1]).concat())];
        let (done, _, said, _, log) = with_cards(&orders, first, false, false, 0, Some(1));
        assert_eq!(done, Err(Error::new("the GPU is broken")));
        assert_eq!(said, [Answer::Failed("the GPU is broken".into())]);
        assert_eq!(log, ["heard", "obeyed", "read", "answered", "gone out"]);
    }
}
