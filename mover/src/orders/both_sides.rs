//! Compares both sides of the pipes: `orders.rs` here, and `orders` of the engine, which is in Rattle.
//!
//! `tests/orders_run` is the engine's side as a program. ORDERS_RUN is the path of what bazel builds from it:
//!
//!     bazel build //tests/orders_run && ORDERS_RUN=$PWD/bazel-bin/tests/orders_run/orders_run \
//!         sh -c 'cd mover && RUSTC_BOOTSTRAP=1 cargo test --lib both_sides -- --ignored'

use super::{
    Again, Answer, Asked, Best, Branch, Cut, Drafting, Drafts, Guess, MASK, Order, Sample, Sampling, Weighed, Weighing,
};
use crate::pictures::{PATCH, Size};
use crate::pipe;
use std::io::{Read, Write};
use std::process::{Command, Stdio};

const VOCABULARY: u32 = 129_280;
const LONGEST: u32 = 1 << 20;

/// `xorshift64*`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, end: u32) -> u32 {
        (self.next() >> 32) as u32 % end
    }

    fn one_in(&mut self, count: u32) -> bool {
        self.below(count) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u32) as usize]
    }

    /// A number up to `end`, and often one of its ends. Now and then it is past it.
    fn up_to(&mut self, end: u32) -> u32 {
        match self.below(40) {
            0 => end.wrapping_add(1),
            1 => u32::MAX,
            2..8 => 0,
            8..14 => end,
            _ => self.below(end.max(1)),
        }
    }

    /// The same from 1 on, where 0 is a mistake.
    fn from_1_to(&mut self, end: u32) -> u32 {
        if self.one_in(40) { 0 } else { self.up_to(end).max(1) }
    }

    /// The bits of a float from 0 to 1, or of another one.
    fn float(&mut self) -> u32 {
        let odd = [-0.0, 1.0, 0.0, 1.5, f32::MAX, f32::INFINITY, f32::NAN, -1.0, f32::MIN_POSITIVE, 1.0 + f32::EPSILON];
        if self.one_in(6) { self.pick(&odd).to_bits() } else { (self.below(1000) as f32 / 1000.0).to_bits() }
    }

    fn sample(&mut self) -> Sample {
        let seed = if self.one_in(4) { self.next() } else { self.next() >> 40 };
        Sample { seed, temperature: self.float() }
    }

    fn maybe(&mut self, end: u32) -> Option<u32> {
        if self.one_in(4) { None } else { Some(self.up_to(end)).filter(|&one| one != u32::MAX) }
    }

    fn again(&mut self) -> Again {
        Again { row: self.maybe(2047), slot: self.up_to(63), position: self.up_to(LONGEST - 1), sample: self.sample() }
    }

    fn weighing(&mut self) -> Weighing {
        let (again, own) = (self.again(), self.maybe(VOCABULARY - 1));
        Weighing { again, own, top_p: self.float(), top_k: self.up_to(VOCABULARY), min_p: self.float() }
    }

    /// For so many rows, and mostly few words, since they are many. `without` says whether there may be none.
    fn masks(&mut self, rows: usize, without: bool) -> Vec<u32> {
        let count = if without && !self.one_in(8) { 0 } else { MASK * rows };
        let mut masks = vec![u32::MAX; count];
        if self.one_in(9) {
            masks.push(0);
        }
        masks
    }

    /// Different slots, but for a mistake now and then.
    fn slots(&mut self) -> Vec<u32> {
        let count = self.pick(&[1, 1, 2, 3, 5, 64]);
        let first = self.below(64);
        let mut slots: Vec<u32> = (0..count).map(|number| (first + number * 5) % 64).collect();
        match self.below(40) {
            0 => slots[0] = 64,
            1 => slots.push(first),
            2 => slots.clear(),
            _ => {}
        }
        slots
    }

    fn list(&mut self, end: u32) -> Vec<u32> {
        let count = self.pick(&[0, 1, 2, 7, 40]);
        (0..count).map(|_| if self.one_in(200) { end } else { self.below(end) }).collect()
    }

    fn order(&mut self) -> Order {
        let which = self.below(27);
        self.one(which)
    }

    /// One that may be in the middle of a row.
    fn quiet(&mut self) -> Order {
        let which = self.pick(&[6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 21]);
        self.one(which)
    }

    fn one(&mut self, which: u32) -> Order {
        match which {
            0 => Order::Load {
                rank: self.up_to(3),
                rows: self.pick(&[8192, 16384, 16384, 0]),
                pages: self.up_to(1000),
                slab: self.up_to(64),
                checks: self.one_in(2),
                pack: self.pick(&["", "a", "/m", "/ab", "/abc", "/data/rank0.ds41", "/a b/\u{1}", "/päck", "a\0b"]).into(),
            },
            1 => Order::Map { slabs: self.rising() },
            2 => Order::Unmap { slabs: self.rising() },
            3 => Order::Warm,
            4 => Order::Run {
                as_many: self.one_in(2),
                as_shown: self.one_in(2),
                asked: (0..self.below(5)).map(|_| Asked { prompt: self.up_to(LONGEST), sample: self.sample() }).collect(),
                work: self.list(u32::MAX),
            },
            5 => {
                let count = self.from_1_to(8);
                let slots = self.slots();
                let drafting = |slot| Drafting {
                    slot,
                    token: self.up_to(VOCABULARY - 1),
                    position: self.from_1_to(LONGEST - 1),
                    depth: self.from_1_to(count),
                    sample: self.sample(),
                };
                Order::Draft { count, slots: slots.into_iter().map(drafting).collect() }
            }
            6 => {
                let slots = self.slots();
                let cut = |slot| {
                    let length = self.up_to(LONGEST);
                    Cut { slot, length, rows: self.up_to(length.min(9)) }
                };
                Order::Cut { slots: slots.into_iter().map(cut).collect() }
            }
            7 => {
                let mut slots = self.slots();
                let slot = if slots.len() > 1 { slots.remove(0) } else { self.below(64) };
                let branch = |slot| Branch { slot, depth: self.up_to(8), length: self.up_to(LONGEST) };
                let branches = slots.into_iter().map(branch).collect();
                Order::Branch { slot, base: self.up_to(LONGEST - 1), branches }
            }
            8 => {
                let winner = if self.one_in(3) { None } else { Some(self.up_to(63)).filter(|&slot| slot != u32::MAX) };
                Order::Join { slot: self.up_to(63), winner, kept: self.up_to(8) }
            }
            9 => Order::Keep { slot: self.up_to(63), length: self.up_to(LONGEST), number: self.up_to(1000) },
            10 => Order::Restore { slot: self.up_to(63), length: self.up_to(LONGEST), number: self.up_to(1000) },
            11 => Order::Forget { numbers: self.list(u32::MAX) },
            12 => Order::Reset { slots: self.slots() },
            13 => {
                let kept = self.up_to(LONGEST);
                Order::Replay { slot: self.up_to(63), from: self.up_to(kept), kept }
            }
            14 => {
                let slots = self.slots();
                let one = |slot| Sampling { slot, position: self.up_to(LONGEST - 1), sample: self.sample() };
                Order::Sample { slots: slots.into_iter().map(one).collect() }
            }
            15 => {
                let tokens = self.list(VOCABULARY);
                let last = LONGEST - tokens.len() as u32;
                Order::Ahead { slot: self.up_to(63), from: self.up_to(last), tokens }
            }
            16 => {
                let wanted = self.up_to(2);
                Order::Follow { before: self.up_to(7), token: self.up_to(VOCABULARY - 1), wanted }
            }
            17 => Order::Experts,
            18 => Order::RunScored {
                as_many: self.one_in(2),
                as_shown: self.one_in(2),
                asked: (0..self.below(5)).map(|_| Asked { prompt: self.up_to(LONGEST), sample: self.sample() }).collect(),
                work: self.list(u32::MAX),
            },
            19 => self.look(),
            20 => Order::Place { slot: self.up_to(63), from: self.up_to(LONGEST - 1), number: self.next() as u32 },
            21 => Order::Drop { numbers: self.slots() },
            22 => {
                let count = self.pick(&[2, 2, 3, 5, 9, 1, 0]);
                let mut orders: Vec<Order> = (0..count).map(|_| self.quiet()).collect();
                if self.one_in(2) {
                    orders.pop();
                    // Mostly one that may be the last, but any that isn't a row itself now and then.
                    let few = [4, 5, 14, 16, 17, 18, 24];
                    let which = if self.one_in(8) { self.below(22) } else { self.pick(&few) };
                    orders.push(self.one(which));
                }
                if self.one_in(20) {
                    let at = self.below(orders.len().max(1) as u32) as usize;
                    let which = self.below(22);
                    orders.insert(at, self.one(which));
                }
                Order::Row { orders }
            }
            23 => {
                let count = self.pick(&[1, 1, 1, 2, 8, 0, 9]);
                let rows: Vec<_> = (0..count).map(|_| self.again()).collect();
                Order::Redraw { masks: self.masks(rows.len(), false), rows }
            }
            24 => {
                let count = self.pick(&[1, 1, 2, 3, 8, 0, 9]);
                let rows: Vec<_> = (0..count).map(|_| self.weighing()).collect();
                Order::Weigh { masks: self.masks(rows.len(), true), rows }
            }
            _ => Order::Stop,
        }
    }

    /// Mostly tiny pictures, since a patch has 588 numbers, and now and then one of about the largest size.
    fn look(&mut self) -> Order {
        let sides = [(1, 1), (1, 1), (1, 1), (2, 1), (1, 2), (0, 1), (1, 0)];
        let long = [(1, 3063), (3, 3063), (1, 3064), (3064, 1), (1533, 1), (1534, 1), (1, 3072), (1, 3073), (300, 6)];
        let (high, wide) = if self.one_in(400) { self.pick(&long) } else { self.pick(&sides) };
        let count = high as usize * wide as usize * PATCH;
        let mut patches = vec![0; count];
        for at in 0..count.min(4 * PATCH) {
            patches[at] = (self.below(2001) as f32 / 1000.0 - 1.0).to_bits();
        }
        let odd = [-0.0, f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, f32::MIN_POSITIVE];
        if count > 0 && self.one_in(3) {
            let at = self.below(count as u32) as usize;
            patches[at] = self.pick(&odd).to_bits();
        }
        if self.one_in(20) {
            patches.push(0);
        }
        Order::Look { number: self.next() as u32, size: Size { high, wide }, patches }
    }

    /// Two experts in each word, and twelve words for a row. A few are wrong, and so are a few lengths.
    fn experts(&mut self) -> Vec<u32> {
        let count = self.pick(&[12, 12, 24, 120, 768, 0, 7, 780]);
        let wrong = self.one_in(6);
        let mut half = || match self.below(if wrong { 200 } else { 20 }) {
            0..2 => 65_535,
            199 => 384,
            _ => self.below(384),
        };
        (0..count).map(|_| half() | half() << 16).collect()
    }

    fn guesses(&mut self) -> Vec<Guess> {
        let tokens = self.maybe_tokens();
        tokens.into_iter().map(|token| Guess { token, chance: self.float() }).collect()
    }

    fn maybe_tokens(&mut self) -> Vec<Option<u32>> {
        let tokens = self.list(VOCABULARY).into_iter();
        tokens.map(|token| if token % 9 == 0 { None } else { Some(token) }).collect()
    }

    /// A chance, or any number.
    fn wide(&mut self) -> u64 {
        let any = self.next();
        self.pick(&[0, 1, 1 << 45, u64::MAX, any, any >> 19])
    }

    fn weighed(&mut self) -> Weighed {
        let best = Best { token: self.up_to(VOCABULARY - 1), ahead: self.wide(), next: self.wide() };
        Weighed {
            faulty: self.one_in(4),
            total: self.wide(),
            own: Some(self.wide()).filter(|_| !self.one_in(3)),
            best: Some(best).filter(|_| !self.one_in(4)),
        }
    }

    fn rising(&mut self) -> Vec<u32> {
        let mut slabs = self.list(1000);
        if !self.one_in(8) {
            slabs.sort_unstable();
        }
        if !self.one_in(8) {
            slabs.dedup();
        }
        slabs
    }

    fn answer(&mut self) -> Answer {
        match self.below(9) {
            0 => Answer::Done,
            1 => Answer::Full,
            2 => Answer::Tokens(self.maybe_tokens()),
            3 | 4 => Answer::Drafts(Drafts {
                tokens: self.maybe_tokens(),
                sure: self.list(u32::MAX),
                seen: self.list(u32::MAX),
                other: self.guesses(),
                after: self.guesses(),
            }),
            5 => Answer::Experts(self.experts()),
            7 => Answer::Weighed((0..self.below(10)).map(|_| self.weighed()).collect()),
            6 => {
                let count = self.pick(&[0, 1, 2, 8, 192, 193]);
                let mut rows = Vec::new();
                for _ in 0..count {
                    let token = self.below(VOCABULARY);
                    let row = self.pick(&[
                        [token, 0, 0],
                        [token, 0, 0x8000_0000],
                        [u32::MAX, 0, 0x7ff0_0000],
                        [u32::MAX, 1, 0x7ff8_0000],
                        [u32::MAX, 0x8800_759c, 0xfe37_e43c],
                    ]);
                    rows.extend(row);
                }
                Answer::Scored(rows)
            }
            _ => Answer::Failed(self.pick(&["", "a", "no", "GPU", "gone", "Spark", "the GPU is \u{fffd} broken", "zu heiß"]).into()),
        }
    }

    /// Other words that are much like these.
    fn change(&mut self, words: &mut Vec<u32>) {
        let at = self.below(words.len() as u32 + 1) as usize;
        match self.below(4) {
            0 => words.truncate(at),
            1 => words.push(self.pick(&[0, 0, 1, u32::MAX])),
            _ if at < words.len() => {
                let near = [words[at].wrapping_add(1), words[at].wrapping_sub(1), words[at] ^ 1 << self.below(32)];
                words[at] = if self.one_in(2) { self.pick(&near) } else { self.pick(&[0, 1, 2, 64, 1 << 20, 1 << 24, u32::MAX]) };
            }
            _ => {}
        }
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// What the engine's side says to all questions.
fn ask(questions: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let program = std::env::var("ORDERS_RUN").expect("ORDERS_RUN is the path of tests/orders_run");
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut input = Vec::new();
    for (kind, question) in questions {
        input.extend(bytes(&[*kind, question.len() as u32]));
        input.extend(question);
    }
    let mut to = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || to.write_all(&input).unwrap());
    let mut said = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut said).unwrap();
    writer.join().unwrap();
    assert!(child.wait().unwrap().success());
    said
}

fn word(said: &mut &[u8]) -> u32 {
    let (four, rest) = said.split_at(4);
    *said = rest;
    u32::from_le_bytes(four.try_into().unwrap())
}

fn list(said: &mut &[u8]) -> Vec<u32> {
    (0..word(said)).map(|_| word(said)).collect()
}

fn maybe_token(said: &mut &[u8]) -> Option<u32> {
    Some(word(said)).filter(|&token| token != u32::MAX)
}

fn maybe_tokens(said: &mut &[u8]) -> Vec<Option<u32>> {
    (0..word(said)).map(|_| maybe_token(said)).collect()
}

fn wide(said: &mut &[u8]) -> u64 {
    u64::from(word(said)) | u64::from(word(said)) << 32
}

/// The program says for each of the two whether it is there, and then only what is.
fn weighed(said: &mut &[u8]) -> Weighed {
    let (faulty, total) = (word(said) == 1, wide(said));
    let own = (word(said) == 1).then(|| wide(said));
    let best = (word(said) == 1).then(|| Best { token: word(said), ahead: wide(said), next: wide(said) });
    Weighed { faulty, total, own, best }
}

/// The program says how many there are, and not how many words they have.
fn guesses(said: &mut &[u8]) -> Vec<Guess> {
    (0..word(said)).map(|_| Guess { token: maybe_token(said), chance: word(said) }).collect()
}

/// The kinds of orders, and where each has its counts. The first place is for all others.
const KINDS: usize = 27;

fn place(kind: u32) -> usize {
    match kind {
        1..=17 => kind as usize,
        32 => 18,
        56 => 19,
        48 => 20,
        40..=42 => kind as usize - 19,
        57 => 24,
        50 | 51 => kind as usize - 25,
        _ => 0,
    }
}

#[test]
#[ignore = "needs ORDERS_RUN"]
fn both_sides_know_the_same_orders() {
    let mut random = Random(41);
    let mut messages = Vec::new();
    for number in 0..200_000 {
        let order = random.order();
        let mut words = vec![order.kind()];
        words.push(order.words().len() as u32);
        words.extend(order.words());
        if number % 2 == 1 {
            random.change(&mut words);
        }
        messages.push(words);
    }
    let said = ask(&messages.iter().map(|words| (0, bytes(words))).collect::<Vec<_>>());
    let (mut said, mut taken, mut refused) = (&said[..], [0; KINDS], [0; KINDS]);
    for words in &messages {
        let there = list(&mut said);
        // The mover reads a head and as many words as it says, so a message with another number of words is none.
        let whole = words.len() >= 2 && words[1] as usize == words.len() - 2;
        let here = if whole { Order::read(words[0], &words[2..]).ok() } else { None };
        // The engine only gives names in ASCII.
        let here = here.filter(|order| !matches!(order, Order::Load { pack, .. } if !pack.is_ascii()));
        let kind = words.first().map_or(0, |&kind| place(kind));
        match here {
            Some(_) => {
                assert_eq!(&there, words, "the engine doesn't write an order that the mover takes");
                taken[kind] += 1;
            }
            None => {
                assert!(there.is_empty(), "the engine writes what the mover refuses: {words:?}");
                refused[kind] += 1;
            }
        }
    }
    assert!(said.is_empty());
    println!("taken, for each kind: {:?}\nrefused: {:?}", &taken[1..], &refused[1..]);
    assert!(taken[1..].iter().all(|&count| count > 1000), "too few orders that both take");
    let some = |kind: usize| refused[kind] > 100;
    assert!((1..KINDS).all(some), "too few orders that both refuse");
}

#[test]
#[ignore = "needs ORDERS_RUN"]
fn both_sides_know_the_same_answers() {
    let mut random = Random(4100);
    let mut streams = Vec::new();
    for number in 0..200_000 {
        let answer = random.answer();
        let mut came = Vec::new();
        pipe::write(&mut came, answer.kind(), &answer.words()).unwrap();
        match number % 4 {
            1 => came.truncate(random.below(came.len() as u32 + 1) as usize),
            2 => came.extend((0..random.below(9)).map(|_| random.next() as u8)),
            3 => {
                let mut words = vec![answer.kind(), answer.words().len() as u32];
                words.extend(answer.words());
                random.change(&mut words);
                came = bytes(&words);
            }
            _ => {}
        }
        streams.push(came);
    }
    let said = ask(&streams.iter().map(|came| (1, came.clone())).collect::<Vec<_>>());
    let (mut said, mut seen) = (&said[..], [0; 3]);
    for came in &streams {
        let head = |at: usize| u32::from_le_bytes(came[at..at + 4].try_into().unwrap());
        let result = word(&mut said);
        seen[result as usize] += 1;
        let needed = if came.len() < 8 { 8 } else { 8 + 4 * head(4) as usize };
        if came.len() < 8 || head(4) <= 1 << 24 && came.len() < needed {
            assert_eq!((result, word(&mut said) as usize), (1, needed));
            continue;
        }
        let here = pipe::read(&mut &came[..]).ok().flatten().and_then(|(kind, words)| Answer::read(kind, &words).ok());
        // The engine knows how many tokens and experts there are.
        let known = match &here {
            Some(Answer::Tokens(tokens)) => tokens.iter().flatten().all(|&token| token < VOCABULARY),
            Some(Answer::Drafts(drafts)) => {
                let others = drafts.other.iter().chain(&drafts.after).map(|guess| guess.token);
                drafts.tokens.iter().copied().chain(others).flatten().all(|token| token < VOCABULARY)
            }
            Some(Answer::Experts(experts)) => {
                let one = |half: u32| half < 384 || half == 65_535;
                let count = experts.len();
                let whole = (12..=768).contains(&count) && count % 12 == 0;
                whole && experts.iter().all(|word| one(word % 65_536) && one(word >> 16))
            }
            Some(Answer::Weighed(rows)) => {
                rows.iter().filter_map(|row| row.best).all(|best| best.token < VOCABULARY)
            }
            _ => true,
        };
        if result == 0 {
            assert!(here.is_none() || !known, "the engine refuses {here:?}");
            continue;
        }
        assert_eq!((result, word(&mut said) as usize), (2, needed));
        let suits = word(&mut said);
        let there = match word(&mut said) {
            1 => Answer::Done,
            2 => Answer::Full,
            3 => Answer::Tokens(maybe_tokens(&mut said)),
            48 => Answer::Scored(list(&mut said)),
            4 => Answer::Drafts(Drafts {
                tokens: maybe_tokens(&mut said),
                sure: list(&mut said),
                seen: list(&mut said),
                other: guesses(&mut said),
                after: guesses(&mut said),
            }),
            // The program gives each expert a word.
            32 => {
                let half = |of: Option<u32>| of.unwrap_or(65_535);
                let experts = maybe_tokens(&mut said);
                Answer::Experts(experts.chunks(2).map(|two| half(two[0]) | half(two[1]) << 16).collect())
            }
            51 => Answer::Weighed((0..word(&mut said)).map(|_| weighed(&mut said)).collect()),
            _ => {
                let count = word(&mut said) as usize;
                let (text, rest) = said.split_at(count);
                said = rest;
                match String::from_utf8(text.to_vec()) {
                    Ok(text) => Answer::Failed(text),
                    // Any text is a reason for the engine, and the mover only writes what is right.
                    Err(_) => {
                        assert_eq!(here, None);
                        continue;
                    }
                }
            }
        };
        assert_eq!(suits == 1, matches!(there, Answer::Done | Answer::Failed(_)));
        assert!(known);
        assert_eq!(Some(there), here);
    }
    assert!(said.is_empty());
    println!("wrong, too short, whole: {seen:?}");
    assert!(seen.iter().all(|&count| count > 10_000));
}
