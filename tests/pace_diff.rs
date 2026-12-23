// Compares `pace` with the code that it replaces, by way of the program `pace_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json. In an empty folder:
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/pace_diff.rs $DS41/front/src > pace_diff.rs
//   rustc --edition 2021 -O pace_diff.rs && ./pace_diff COUNT SEED ./pace_run
//
// The original's code runs as it is, with a clock and channels that stand still until the play goes on. After each
// event every handler takes what it gets without waiting. So the original gives all tokens out at once too when the
// last long prompt has its first token. In the server a handler only sees that when its next token is due or comes.
#![allow(dead_code, unused_variables, clippy::all)]
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

mod ffi {
    #[derive(Copy, Clone, Default, Debug)]
    pub struct Ds41StepToken {
        pub request_id: u64,
        pub token_id: i32,
        pub is_finished: u8,
        pub finish_reason: u8,
    }
}

const FINISH_REASON_FAULT: u8 = 4;
type StepResult = Result<StepBatch, i32>;

struct StepBatch(Vec<ffi::Ds41StepToken>);
impl StepBatch {
    fn from_slice(tokens: &[ffi::Ds41StepToken]) -> Self {
        Self(tokens.to_vec())
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn iter(&self) -> std::slice::Iter<'_, ffi::Ds41StepToken> {
        self.0.iter()
    }
}

// ## A clock that the play sets, and channels in which nothing comes while a handler waits

thread_local!(static CLOCK: Cell<u64> = Cell::new(1_000_000));

#[derive(Copy, Clone)]
struct Instant(u64);
impl Instant {
    fn now() -> Self {
        Self(CLOCK.get())
    }
    fn elapsed(&self) -> Duration {
        Duration::from_micros(CLOCK.get() - self.0)
    }
    fn saturating_duration_since(&self, other: Self) -> Duration {
        Duration::from_micros(self.0.saturating_sub(other.0))
    }
}
impl std::ops::Add<Duration> for Instant {
    type Output = Self;
    fn add(self, more: Duration) -> Self {
        Self(self.0 + more.as_micros() as u64)
    }
}
impl std::ops::Sub<Duration> for Instant {
    type Output = Self;
    fn sub(self, less: Duration) -> Self {
        Self(self.0 - less.as_micros() as u64)
    }
}

enum RecvTimeoutError {
    Timeout,
    Disconnected,
}
enum TryRecvError {
    Empty,
    Disconnected,
}
#[derive(Clone, Default)]
struct Receiver<T>(Rc<RefCell<(VecDeque<T>, bool)>>);
impl<T> Receiver<T> {
    fn try_recv(&self) -> Result<T, TryRecvError> {
        let mut channel = self.0.borrow_mut();
        let closed = channel.1;
        channel.0.pop_front().ok_or(if closed { TryRecvError::Disconnected } else { TryRecvError::Empty })
    }
    fn recv_timeout(&self, _: Duration) -> Result<T, RecvTimeoutError> {
        self.try_recv().map_err(|error| match error {
            TryRecvError::Empty => RecvTimeoutError::Timeout,
            TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
        })
    }
}

// ## The original

//@ pace.rs | const SPREAD_US
//@ pace.rs | const MIN_INTERVAL_US
//@ pace.rs | const MAX_HELD
//@ pace.rs | const HIDDEN_GAP_US
//@ pace.rs | pub struct Hub
//@ pace.rs | impl Hub
#[derive(Default)]
//@ pace.rs | pub struct Reserve
//@ pace.rs | impl Reserve
//@ pace.rs | struct Tracked
//@ pace.rs | pub struct Ledger
//@ pace.rs | impl Ledger
//@ pace.rs | pub struct Pacer
//@ pace.rs | impl Pacer

// ## The plays

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len() as u64) as usize]
    }
}

const SETTINGS: [&str; 24] = [
    "0", "1", "", " ", "\t1\n", "-1", "+1", "0x1", "0X10", "0x", "01", "08", "++1", "0x+1", "yes", "1 1",
    "9223372036854775808", "-9223372036854775809", "00", "-0", "0b1", "\x0b1\x0c", "2", "1.0",
];

fn setting(random: &mut Random, numbers: bool) -> Option<Vec<u8>> {
    match random.below(8) {
        0 | 1 if !numbers => None,
        0 => None,
        1 => {
            let letters = b"0123456789abcdefxX+- \t\xff\xc3";
            Some((0..random.below(5)).map(|_| letters[random.below(24) as usize]).collect())
        }
        2 | 3 => Some(random.pick(&SETTINGS).into()),
        4 if numbers => Some(format!("{:#x}", random.below(1 << 22)).into()),
        5 if numbers => Some(format!(" 0{:o}", random.below(1 << 22)).into()),
        _ if numbers => Some(format!("{}", random.below(3000)).into()),
        _ => Some(b"1".to_vec()),
    }
}

struct Client {
    pacer: Pacer,
    channel: Receiver<StepResult>,
    over: bool,
}

type Reserves = Vec<(u64, u32)>;

/// What every handler gives its client now, without waiting.
fn hear(clients: &mut Vec<(u64, Client)>, faults: &mut Vec<String>) -> Reserves {
    let mut sent = Vec::new();
    clients.retain_mut(|(id, client)| loop {
        match client.pacer.recv_timeout(&client.channel, Duration::ZERO) {
            Ok(Ok(batch)) => {
                let ends = batch.iter().any(|token| token.is_finished != 0);
                let marker = batch.iter().any(|token| matches!(token.finish_reason, 3 | FINISH_REASON_FAULT));
                if marker && batch.len() > 1 {
                    faults.push(format!("{id} gets a marker with tokens"));
                }
                if !marker {
                    sent.extend(batch.iter().map(|token| (*id, token.token_id as u32)));
                }
                if ends {
                    return false;
                }
            }
            Ok(Err(_)) => return false,
            Err(_) => {
                if client.over {
                    faults.push(format!("{id} never hears that it is over"));
                }
                return !client.over;
            }
        }
    });
    sent
}

struct Reply<'a>(&'a [u8]);
impl Reply<'_> {
    fn word(&mut self) -> u32 {
        let (word, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_le_bytes(word.try_into().unwrap())
    }
    fn time(&mut self) -> Option<u64> {
        (self.word() == 1).then(|| self.word() as u64 + ((self.word() as u64) << 32))
    }
}

/// What the original does at one event.
enum Seen {
    Begins(bool),
    Step { sent: Reserves, next: Option<u64>, slack: Option<i64> },
}

struct Play {
    rule: (bool, u64, usize),
    seen: Vec<Seen>,
    faults: Vec<String>,
}

fn play(random: &mut Random, input: &mut Vec<u8>) -> Play {
    let settings: Vec<_> = (0..5).map(|at| setting(random, at > 2)).collect();
    let mut put = |word: u32| input.extend(word.to_le_bytes());
    for setting in &settings {
        put(setting.as_ref().map_or(0, |text| text.len() as u32 + 1));
        setting.iter().flatten().for_each(|&byte| put(byte as u32));
    }
    let os = |at: usize| settings[at].clone().map(std::os::unix::ffi::OsStringExt::from_vec);
    let on = Hub::resolve_enabled_os(|name| {
        os(match name {
            "DS41_STREAM_PACE" => 0,
            "DS41_PREFILL_SLICE" => 1,
            "DS41_PREFILL_SLICE_ADAPTIVE" => 2,
            _ => panic!(),
        })
    });
    let gap = Hub::resolve_env_i64(&mut |_| os(3), "", 250, 60, 5_000) as u64;
    let long = Hub::resolve_env_i64(&mut |_| os(4), "", 2048, 1025, 1 << 20) as usize;
    CLOCK.set(1_000_000);
    let hub = Hub::new(on, gap, long);
    let mut ledger = Ledger::new(Arc::clone(&hub));
    let mut clients: Vec<(u64, Client)> = Vec::new();
    let (mut seen, mut faults, mut events, mut count, mut token) = (Vec::new(), Vec::new(), Vec::new(), 0, 0);
    let burst = [3, 12, 90, 300][random.below(4) as usize];
    for _ in 0..random.below(60) {
        count += 1;
        if random.below(6) == 0 || clients.is_empty() {
            let (id, streams) = (random.below(8), random.below(5) > 0);
            let rows = if random.below(3) == 0 { long as u64 - 2 + random.below(4) } else { random.below(2000) };
            events.extend([0, id as u32, streams as u32, rows as u32]);
            let new = clients.iter().all(|one| one.0 != id);
            if new {
                let reserve = Arc::new(Reserve::default());
                ledger.admitted(id, Arc::clone(&reserve), rows as usize);
                let pacer = Pacer::new(Arc::clone(&hub), reserve);
                if streams {
                    pacer.set_streaming();
                }
                clients.push((id, Client { pacer, channel: Receiver(Default::default()), over: false }));
            }
            seen.push(Seen::Begins(new));
            continue;
        }
        // The next token goes out at this time, if nothing else comes.
        let due = |clients: &Vec<(u64, Client)>| {
            clients.iter().filter(|one| !one.1.pacer.fifo.is_empty()).map(|(_, one)| {
                one.pacer.reserve.last_release_us.load(Ordering::Acquire) + hub.interval_us(one.pacer.fifo.len() as u32)
            }).min()
        };
        let mut news = Vec::new();
        match (due(&clients), random.below(8)) {
            (Some(time), 0..=3) => CLOCK.set(time + 999_999 + random.below(20) / 19 * random.below(400_000)),
            (Some(time), 4) => CLOCK.set((time + 999_998).max(CLOCK.get())),
            (_, kind) => {
                let most = [1, 2_000, 60_000, 900_000][random.below(4) as usize];
                CLOCK.set(CLOCK.get() + random.below(most));
                for _ in 0..random.below(4) {
                    let id = random.below(8);
                    let tokens: Vec<u32> = (0..random.below(burst)).map(|_| { token += 1; token }).collect();
                    let over = random.below(12) == 0;
                    if clients.iter().any(|one| one.0 == id && one.1.over) {
                        continue;
                    }
                    let client = clients.iter_mut().find(|one| one.0 == id);
                    if let Some((_, client)) = client {
                        let make = |&token_id: &u32| ffi::Ds41StepToken {
                            request_id: id, token_id: token_id as i32, ..Default::default()
                        };
                        let mut batch: Vec<_> = tokens.iter().map(make).collect();
                        let how = random.below(5);
                        if over && how == 0 {
                            if let Some(last) = batch.last_mut() {
                                (last.is_finished, last.finish_reason) = (1, 1);
                            }
                        }
                        // The driver counts the tokens before it sends them, also in several batches.
                        while !batch.is_empty() {
                            let rest = batch.split_off(random.below(batch.len() as u64) as usize + 1);
                            ledger.committed(id, batch.len());
                            client.channel.0.borrow_mut().0.push_back(Ok(StepBatch(batch)));
                            batch = rest;
                        }
                        if over {
                            let mut channel = client.channel.0.borrow_mut();
                            match how {
                                1 | 2 => channel.0.push_back(Ok(StepBatch(vec![ffi::Ds41StepToken {
                                    request_id: id, token_id: 0, is_finished: 1, finish_reason: 2 + how as u8,
                                }]))),
                                3 => channel.0.push_back(Err(-3)),
                                _ => {}
                            }
                            channel.1 = true;
                            client.over = true;
                        }
                    }
                    news.push((id, tokens, over));
                }
            }
        }
        ledger.retain(|id| clients.iter().any(|one| one.0 == id && !one.1.over));
        let now = hub.now_us();
        events.extend([1, now as u32, (now >> 32) as u32, news.len() as u32]);
        for (id, tokens, over) in news {
            events.extend([id as u32, tokens.len() as u32]);
            events.extend(tokens);
            events.push(over as u32);
        }
        let sent = hear(&mut clients, &mut faults);
        seen.push(Seen::Step { sent, next: due(&clients), slack: ledger.slack_us() });
    }
    put(count);
    events.into_iter().for_each(put);
    Play { rule: (on, gap, long), seen, faults }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let mut input = Vec::new();
    let plays: Vec<_> = (0..count).map(|_| play(&mut random, &mut input)).collect();
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut reply = Reply(&output.stdout);
    let (mut bad, mut steps, mut tokens, mut held, mut slacks) = (0, 0u64, 0u64, 0u64, 0u64);
    for (at, play) in plays.iter().enumerate() {
        let mut faults = play.faults.clone();
        let rule = (reply.word() == 1, reply.word() as u64, reply.word() as usize);
        if rule != play.rule {
            faults.push(format!("{rule:?} for {:?}", play.rule));
        }
        for (turn, seen) in play.seen.iter().enumerate() {
            match seen {
                Seen::Begins(new) => {
                    if (reply.word() == 1) != *new {
                        faults.push(format!("{turn}: takes a request or not"));
                    }
                }
                Seen::Step { sent, next, slack } => {
                    let mut ours: Reserves = (0..reply.word()).map(|_| (reply.word() as u64, reply.word())).collect();
                    let mut theirs = sent.clone();
                    // Only the order of each request's own tokens counts.
                    ours.sort_by_key(|one| one.0);
                    theirs.sort_by_key(|one| one.0);
                    if ours != theirs {
                        faults.push(format!("{turn}: {ours:?} for {theirs:?}"));
                    }
                    let (our_next, our_slack) = (reply.time(), (reply.word() == 1).then(|| reply.word() as i64));
                    if (our_next, our_slack) != (*next, *slack) {
                        faults.push(format!(
                            "{turn}: next {our_next:?} for {next:?}, slack {our_slack:?} for {slack:?}"
                        ));
                    }
                    steps += 1;
                    tokens += sent.len() as u64;
                    held += next.is_some() as u64;
                    slacks += slack.is_some() as u64;
                }
            }
        }
        if !faults.is_empty() {
            bad += 1;
            if bad < 4 {
                faults.truncate(4);
                println!("play {at}, {:?}:\n  {}", play.rule, faults.join("\n  "));
            }
        }
    }
    assert!(reply.0.is_empty());
    println!(
        "{count} plays with {steps} steps: {bad} differ. {tokens} tokens, {held} steps after which some were held, \
         {slacks} with a slack"
    );
}
