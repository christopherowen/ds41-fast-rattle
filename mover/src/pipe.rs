//! How orders and answers go through the two pipes to the engine.
//!
//! Orders 33 to 35 connect the ranks and have words of their own (`cards`). All others are in `orders`.
//!
//! A message is two words, its kind and how many words follow, and then these. The mover answers each order before it
//! reads the next one. If anything goes wrong, it says so in a last answer and ends: what the GPU has may be wrong
//! then, and only the engine can decide what to do about that.

use crate::cards;
use crate::check;
use crate::error::{During, Error, Result};
use crate::orders::{Answer, Order};
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::FromRawFd;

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
    let count = u32::try_from(words.len()).ok().filter(|&count| count <= MOST_WORDS);
    let count = count.ok_or_else(|| Error::new(format!("a message of {} words", words.len())))?;
    let bytes: Vec<u8> = [kind, count].iter().chain(words).flat_map(|word| word.to_le_bytes()).collect();
    to.write_all(&bytes).and_then(|()| to.flush()).during("write to the pipe")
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

    /// Carries out an order that connects the ranks.
    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        Err(Error::new(format!("order {} is for a ring", order.kind())))
    }
}

/// Carries out orders until the last one, or until something goes wrong.
pub fn serve(from: &mut impl Read, to: &mut impl Write, mover: &mut impl Obey) -> Result<()> {
    loop {
        let done = next(from, mover);
        let told = match &done {
            Ok((kind, words, _)) => write(to, *kind, words),
            Err(error) => {
                let failed = Answer::Failed(error.to_string());
                write(to, failed.kind(), &failed.words())
            }
        };
        // The first of the two is why it ends.
        let (_, _, last) = done?;
        told?;
        if last {
            return Ok(());
        }
    }
}

/// The kind and the words of the answer to the next order, and whether that was the last one.
fn next(from: &mut impl Read, mover: &mut impl Obey) -> Result<(u32, Vec<u32>, bool)> {
    let (kind, words) = read(from)?.ok_or_else(|| Error::new("the engine is gone"))?;
    if cards::is_one(kind) {
        let answer = mover.meet(cards::Order::read(kind, &words)?)?;
        return Ok((answer.kind(), answer.words(), false));
    }
    let order = Order::read(kind, &words)?;
    let last = order == Order::Stop;
    let answer = mover.obey(order)?;
    Ok((answer.kind(), answer.words(), last))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::tests::one_of_each;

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
            Ok(Answer::Done)
        }
    }

    /// Gives a byte at a time.
    struct Slowly<'a>(&'a [u8]);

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

    #[test]
    fn each_order_gets_an_answer() {
        let (mut said, mut mover) = (Vec::new(), Fake::default());
        assert_eq!(serve(&mut Slowly(&all()), &mut said, &mut mover), Ok(()));
        assert_eq!(mover.got, one_of_each());
        assert_eq!(answers(&said), vec![Answer::Done; one_of_each().len()]);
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
}
