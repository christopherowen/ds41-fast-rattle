//! Compares both sides of the pipes: `cards.rs` here, and the package `cards` of the engine, which is in Rattle.
//!
//! `tests/cards_run` is the engine's side as a program. CARDS_RUN is the path of what bazel builds from it:
//!
//!     bazel build //tests/cards_run && CARDS_RUN=$PWD/bazel-bin/tests/cards_run/cards_run \
//!         sh -c 'cd mover && RUSTC_BOOTSTRAP=1 cargo test --lib cards::both_sides -- --ignored'

use super::tests::{some_cables, some_offer};
use super::{Answer, Order};
use crate::words::put_text;
use mover_ring::layout::RANKS;
use mover_ring::link::Cards;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const TURNS: usize = 20_000;

struct Engine {
    run: Child,
    to: ChildStdin,
    from: ChildStdout,
}

impl Engine {
    fn new() -> Self {
        let program = std::env::var("CARDS_RUN").expect("CARDS_RUN has the path of the engine's side");
        let mut run =
            Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the engine's side");
        let (to, from) = (run.stdin.take().expect("a pipe"), run.stdout.take().expect("a pipe"));
        Self { run, to, from }
    }

    fn ask(&mut self, kind: u32, body: &[u8]) {
        let head = [kind, body.len() as u32].map(u32::to_le_bytes).concat();
        self.to.write_all(&[&head, body].concat()).expect("it reads");
    }

    fn word(&mut self) -> u32 {
        let mut word = [0; 4];
        self.from.read_exact(&mut word).expect("it answers");
        u32::from_le_bytes(word)
    }

    fn list(&mut self) -> Vec<u32> {
        (0..self.word()).map(|_| self.word()).collect()
    }

    fn open(&mut self, index: u32, names: &[Vec<u8>; 2]) -> Vec<u32> {
        let head = [index, names[0].len() as u32, names[1].len() as u32].map(u32::to_le_bytes).concat();
        self.ask(0, &[head, names.concat()].concat());
        self.list()
    }

    fn open_cables(&mut self, map: &[u8]) -> Vec<u32> {
        self.ask(5, map);
        self.list()
    }

    /// Lets a new meeting begin.
    fn meet(&mut self, cpu: Option<u32>, cables: bool) {
        self.ask(2, &bytes(&[cpu.unwrap_or(u32::MAX), u32::from(cables)]));
    }

    fn tell(&mut self, answer: &[u32]) -> Vec<u32> {
        self.ask(3, &bytes(answer));
        self.list()
    }

    /// What all ranks do after they heard this, if it is an order.
    fn hear(&mut self, all: &[u32]) -> Option<Vec<u32>> {
        self.ask(4, &bytes(all));
        match self.word() {
            1 => Some(self.list()),
            2 => {
                self.word();
                None
            }
            _ => {
                for _ in 0..2 * self.word() {
                    self.word();
                }
                None
            }
        }
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// `xorshift64*`.
fn next(state: &mut u64) -> usize {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as usize
}

/// A message with its first two words, as `pipe` writes an answer.
fn message(kind: u32, words: &[u32]) -> Vec<u32> {
    [&[kind, words.len() as u32], words].concat()
}

#[test]
#[ignore = "needs the program of tests/cards_run"]
fn both_sides_say_the_same() {
    let (mut engine, mut random) = (Engine::new(), 88_172_645_463_325_252);
    let (mut fine, mut refused) = (0, 0);
    let marks = b"abzAZ019-._";
    for _ in 0..TURNS {
        let mut name = || -> Vec<u8> {
            let length = [1, 1, 2, 9, 63, 64, 0][next(&mut random) % 7];
            let odd = next(&mut random) % 8 == 0;
            let any = [b'/', b'@', b'[', b'`', b'{', b':', b',', b' ', 0, 200];
            let mut name: Vec<u8> = (0..length).map(|_| marks[next(&mut random) % marks.len()]).collect();
            if odd && length > 0 {
                name[next(&mut random) % length] = any[next(&mut random) % any.len()];
            }
            name
        };
        let names = [name(), name()];
        let index = next(&mut random) as u32 % 256;
        let said = engine.open(index, &names);
        let texts = names.clone().map(String::from_utf8);
        let mut words = vec![index];
        if let [Ok(one), Ok(two)] = &texts {
            [one, two].into_iter().for_each(|text| put_text(&mut words, text));
            assert_eq!(Order::read(33, &words).is_ok(), !said.is_empty(), "{names:?}");
        }
        if said.is_empty() {
            refused += 1;
            continue;
        }
        fine += 1;
        assert_eq!(said, message(33, &words));
        let names = texts.map(|name| name.expect("these are letters"));
        assert_eq!(Order::read(33, &said[2..]), Ok(Order::Open(Cards { gid: index as u8, names })));
    }
    println!("{fine} orders to open cards were the same, and {refused} were refused by both");
    assert!(fine > 1000 && refused > 1000);

    let (mut fine, mut refused) = (0, 0);
    for _ in 0..TURNS / 4 {
        let length = [0, 1, 2, 3, 4, 30, 255, 4094, 4095, 4096, 5000][next(&mut random) % 11];
        let mut path: Vec<u8> = (0..length).map(|_| b"/abZ09. -_{"[next(&mut random) % 11]).collect();
        if next(&mut random) % 8 == 0 && length > 0 {
            path[next(&mut random) % length] = 0;
        }
        let path = String::from_utf8(path).expect("these are letters");
        let (order, said) = (Order::OpenCables((&path).into()), engine.open_cables(path.as_bytes()));
        assert_eq!(Order::read(36, &order.words()).is_ok(), !said.is_empty(), "{path:?}");
        if said.is_empty() {
            refused += 1;
        } else {
            fine += 1;
            assert_eq!(said, message(36, &order.words()));
        }
    }
    println!("{fine} orders to open cables were the same, and {refused} were refused by both");
    assert!(fine > 1000 && refused > 1000);

    for turn in 0..1000 {
        let (cpu, cables) = ([None, Some(5), Some(0)][turn % 3], turn % 2 == 1);
        engine.meet(cpu, cables);
        // Each rank's offer has other words, but for the sizes. These have to be the same.
        let offers: [_; RANKS] = std::array::from_fn(|rank| {
            let (mut offer, _) = some_offer(rank as u32);
            offer.sizes = some_offer(0).0.sizes;
            offer
        });
        let with_cables: [_; RANKS] = std::array::from_fn(|rank| {
            let (mut offer, _) = some_cables(rank as u32);
            offer.sizes = offers[0].sizes;
            offer
        });
        let mut told = Vec::new();
        for (offer, with_cables) in offers.iter().zip(&with_cables) {
            let answers = [Answer::Opened(Box::new(*offer)), Answer::OpenedCables(Box::new(*with_cables))];
            // An offer of the other kind is a failure.
            let mut said = answers.map(|answer| engine.tell(&message(answer.kind(), &answer.words())));
            assert_eq!((said[0][0], said[1][0]), if cables { (2, 1) } else { (1, 2) });
            told.append(&mut said[usize::from(cables)]);
        }
        let order = engine.hear(&told).expect("these fit together");
        let connect =
            if cables { Order::ConnectCables(Box::new(with_cables)) } else { Order::Connect(Box::new(offers)) };
        assert_eq!(Order::read(order[0], &order[2..]), Ok(connect));
        let missing = (next(&mut random) % 6, next(&mut random) % 4);
        let mut told = Vec::new();
        for rank in 0..RANKS {
            let messages = std::array::from_fn(|to| to != rank && (rank, to) != missing);
            let answer = Answer::Connected { messages };
            told.extend(engine.tell(&message(answer.kind(), &answer.words())));
        }
        let order = engine.hear(&told).expect("they all are connected");
        let messages = missing.0 >= RANKS || missing.0 == missing.1;
        assert_eq!(Order::read(order[0], &order[2..]), Ok(Order::Start { messages, cpu }));
        let started = engine.tell(&message(Answer::Started.kind(), &Answer::Started.words()));
        assert_eq!(started, [1]);
        assert_eq!(engine.hear(&started.repeat(RANKS)), None);
        // The mover's own words for a failure count as one in each step.
        engine.meet(Some(5), cables);
        let failed = crate::orders::Answer::Failed("no cards".into());
        let failed = message(failed.kind(), &failed.words());
        assert_eq!(engine.tell(&failed), [vec![2], vec![0; if cables { 207 } else { 105 }]].concat());
    }
    drop(engine.to);
    assert!(engine.run.wait().expect("it ends").success());
}
