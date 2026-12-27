// Compares `replies` with the code that it replaces, by way of the program `replies_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json. In an empty folder:
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/replies_diff.rs $DS41/front/src > replies_diff.rs
//   rustc --edition 2021 -O replies_diff.rs && ./replies_diff COUNT SEED ./replies_run
//
// The original's code runs as it is, with a clock that the play sets. Its items are trees of JSON, and those of the
// port are texts, so `size_of` here gives the sizes that the port counts beside the texts.
#![allow(dead_code, unused_variables, clippy::all)]
use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

// ## What the original's code uses

enum JsonVal {
    Null,
    Bool(bool),
    Num(NumText),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

//@ main.rs | enum NumText
//@ main.rs | impl NumText

fn size_of<T>() -> usize {
    if std::any::type_name::<T>().ends_with("Segment") { 64 } else { 24 }
}

thread_local!(static CLOCK: Cell<u64> = Cell::new(1_000_000));

#[derive(Copy, Clone)]
struct Instant(u64);
impl Instant {
    fn now() -> Self {
        Self(CLOCK.get())
    }
    fn saturating_duration_since(&self, other: Self) -> Duration {
        Duration::from_micros(self.0.saturating_sub(other.0))
    }
}

// What it says about memory. A play can make it say that there is little left.
thread_local!(static LITTLE: Cell<bool> = Cell::new(false));
mod vision_cache {
    pub fn mem_available() -> Option<u64> {
        Some(if super::LITTLE.get() { 0 } else { 2 })
    }
    pub fn min_free_bytes() -> u64 {
        1
    }
}

// What waiting requests hold: the port counts that elsewhere.
struct VisionHostReservation;
fn count_kept(_: usize) -> VisionHostReservation {
    VisionHostReservation
}

// ## The original

#[derive(Clone, Copy, Debug)]
//@ response_store.rs | pub struct StoreLimits
//@ response_store.rs | struct Segment
//@ response_store.rs | impl Segment
//@ response_store.rs | impl Drop for Segment
#[derive(Clone, Default)]
//@ response_store.rs | pub struct History
//@ response_store.rs | impl History
//@ response_store.rs | pub fn heap_bytes
//@ response_store.rs | struct Entry
#[derive(Default)]
//@ response_store.rs | struct Inner
//@ response_store.rs | impl Inner
//@ response_store.rs | pub struct ResponseStore
//@ response_store.rs | impl ResponseStore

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
}

/// A text that the program makes from two numbers.
#[derive(Copy, Clone)]
struct Text(u32, u32);
impl Text {
    fn bytes(self) -> Vec<u8> {
        (0..self.0).rev().map(|at| (self.1.wrapping_add(at) % 127) as u8).collect()
    }
    fn string(self) -> String {
        String::from_utf8(self.bytes()).unwrap()
    }
}

fn put_text(output: &mut Vec<u32>, text: &[u8]) {
    let digest = text.iter().fold(7u32, |sum, &byte| sum.wrapping_mul(31).wrapping_add(byte as u32));
    output.extend([text.len() as u32, digest]);
}

/// Adds a play to the input, and gives what the original says after each event.
fn play(random: &mut Random, input: &mut Vec<u32>) -> Vec<Vec<u32>> {
    let most = [0, 1, 2, 5, 40, 1000][random.below(6) as usize];
    let mib = if random.below(20) == 0 { 0 } else { 1 + random.below(2) as u32 };
    let idle = [0, 1, 30][random.below(3) as usize];
    let store = ResponseStore::new(StoreLimits {
        max_responses: most as usize,
        max_bytes: (mib as usize) << 20,
        ttl: (idle > 0).then(|| Duration::from_secs(idle as u64)),
    });
    let long = random.below(8) == 0;
    let count = random.below(if long { 900 } else { 120 }) as u32;
    input.extend([most, mib, idle, count]);
    let mut seen = vec![vec![store.enabled() as u32]];
    let mut requests: [Option<History>; 4] = Default::default();
    CLOCK.set(1_000_000);
    let names = 1 + random.below(if long { 120 } else { 12 });
    let large = random.below(3) == 0;
    for _ in 0..count {
        let mut out = Vec::new();
        let longest = [1, 100_000, 3_000_000][random.below(3) as usize];
        CLOCK.set(CLOCK.get() + random.below(longest));
        let (what, which) = ([0, 1, 1, 2, 3, 3, 3, 3, 4, 5, 6, 7][random.below(12) as usize], random.below(4));
        let now = CLOCK.get();
        // Names of the same length, and some that begin with another one.
        let id = Text(3 + (random.below(8) == 0) as u32, 97 + random.below(names) as u32);
        input.extend([what, which as u32, now as u32, (now >> 32) as u32, id.0, id.1]);
        let (name, request) = (id.string(), &mut requests[which as usize]);
        match what {
            0 => *request = Some(History::default()),
            1 => {
                let history = store.history(&name);
                out.push(history.is_some() as u32);
                if history.is_some() {
                    *request = history;
                }
            }
            2 => *request = None,
            3 => {
                let longest = if large { 400_000 } else { 60 };
                let text = |random: &mut Random| Text(random.below(longest) as u32, random.below(1000) as u32);
                let body = text(random);
                let items: Vec<Text> = (0..random.below(4)).map(|_| text(random)).collect();
                LITTLE.set(random.below(3) == 0);
                input.extend([LITTLE.get() as u32, body.0, body.1, items.len() as u32]);
                input.extend(items.iter().flat_map(|item| [item.0, item.1]));
                match request.take() {
                    None => out.push(2),
                    Some(history) => {
                        let full = history.append(items.iter().map(|item| JsonVal::Str(item.string())).collect());
                        let fits = store.fits(&full, body.0 as usize);
                        out.extend([fits as u32; 2]);
                        store.insert(&name, Arc::from(body.string().as_str()), full);
                    }
                }
            }
            4 => {
                let body = store.get(&name);
                out.push(body.is_some() as u32);
                put_text(&mut out, body.as_deref().unwrap_or("").as_bytes());
            }
            5 => out.push(store.delete(&name) as u32),
            6 => store.sweep(),
            _ => {
                let items = request.as_ref().map(History::items).unwrap_or_default();
                out.push(items.len() as u32);
                for item in items {
                    let JsonVal::Str(text) = item else { panic!() };
                    put_text(&mut out, text.as_bytes());
                }
            }
        }
        let inner = store.lock();
        out.extend([inner.entries.len() as u32, inner.bytes as u32, (inner.bytes >> 32) as u32]);
        drop(inner);
        seen.push(out);
    }
    seen
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let mut input = Vec::new();
    let plays: Vec<_> = (0..count).map(|_| play(&mut random, &mut input)).collect();
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let bytes: Vec<u8> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
    let writer = std::thread::spawn(move || stdin.write_all(&bytes).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut reply = output.stdout.chunks(4).map(|word| u32::from_le_bytes(word.try_into().unwrap()));
    let (mut bad, mut events, mut most, mut bytes) = (0, 0u64, 0, 0u64);
    for (at, seen) in plays.iter().enumerate() {
        for (turn, theirs) in seen.iter().enumerate() {
            let ours: Vec<u32> = reply.by_ref().take(theirs.len()).collect();
            if ours != *theirs {
                bad += 1;
                if bad < 4 {
                    println!("play {at}, event {turn}: {ours:?} for {theirs:?}");
                }
            }
            events += 1;
            if turn > 0 {
                most = most.max(theirs[theirs.len() - 3]);
                bytes = bytes.max(theirs[theirs.len() - 2] as u64);
            }
        }
    }
    assert!(reply.next().is_none());
    println!("{count} plays with {events} events: {bad} differ. At most {most} replies and {bytes} bytes at once");
}
