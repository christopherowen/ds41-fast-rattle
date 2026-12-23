// Compares `gauges` with the code that it replaces, by way of the program `gauges_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json. In an empty folder:
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/gauges_diff.rs $DS41/front/src > gauges_diff.rs
//   rustc --edition 2021 -O gauges_diff.rs && ./gauges_diff COUNT SEED ./gauges_run
//
// The original divides with doubles. Where the port's fraction is another one, it has to be the nearest, by whole
// numbers of 128 bits. Those are counted apart.
#![allow(dead_code, unused_variables, clippy::all)]
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

// ## The original

mod ffi {
    #[derive(Copy, Clone, Default, Debug)]
    //@ ffi.rs | pub struct Ds41Metrics
    #[derive(Copy, Clone, Default, Debug)]
    //@ ffi.rs | pub struct Ds41PrefixStats
}

//@ main.rs | static NUMERICAL_FAULTS
// The bounds, and behind them `RequestOutcome`.
//@ main.rs | const LATENCY_BUCKET_BOUNDS_SECS
#[derive(Clone, Copy, Default)]
//@ main.rs | struct LatencyHistogramSnapshot
//@ main.rs | impl LatencyHistogramSnapshot
#[derive(Clone, Copy, Default)]
//@ main.rs | struct FrontendMetricsSnapshot
#[derive(Default)]
//@ main.rs | struct FrontendMetrics {
//@ main.rs | impl FrontendMetrics {
#[derive(Copy, Clone, Default)]
//@ main.rs | struct EngineLimits
//@ main.rs | fn format_prometheus_with_limits
//@ main.rs | fn format_prefix_prometheus
//@ main.rs | fn append_histogram_prometheus
//@ main.rs | fn format_frontend_prometheus

/// The cache with only what its lines need.
struct FeatureCache {
    inner: Mutex<Inner>,
    counters: Counters,
}
struct Inner {
    bytes: u64,
    entries: std::collections::HashMap<u64, Entry>,
}
struct Entry {
    features: Option<()>,
}
#[derive(Default)]
//@ vision_cache.rs | pub struct Counters
impl FeatureCache {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap()
    }
    //@ vision_cache.rs | impl FeatureCache | pub fn prometheus
}

// ## The pages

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

/// A number of any size, but mostly a small one.
fn number(random: &mut Random) -> u64 {
    match random.below(12) {
        0 => 0,
        1 => u64::MAX - random.below(3),
        2 => random.next(),
        3 => 10u64.pow(random.below(20) as u32) - random.below(2),
        4 => 1 << random.below(64),
        n => random.below([10, 1000, 100_000, 1 << 30][n as usize % 4]),
    }
}

/// Nanoseconds: around a bound, or any.
fn time(random: &mut Random) -> u64 {
    let bound = [50, 100, 250, 500, 1000, 2000, 5000, 10_000, 20_000, 30_000, 60_000, 120_000, 300_000];
    match random.below(4) {
        0 => bound[random.below(13) as usize] * 1_000_000 + random.below(3) - 1,
        1 => bound[random.below(13) as usize] * 1_000_000 + random.below(2_000_000) - 1_000_000,
        2 => random.below(1 << 50),
        _ => random.below(1 << 32),
    }
}

/// Adds a page to the input, and gives the original's text and the parts of its two fractions.
fn page(random: &mut Random, input: &mut Vec<Piece>) -> (String, [(u64, u64); 2]) {
    let mut n = |input: &mut Vec<Piece>| {
        let n = number(random);
        input.push(Two(n));
        n
    };
    let (steps, drafts, accepted, emitted) = (n(input), n(input), n(input), n(input));
    let (slot_steps, sam, hits, misses) = (n(input), n(input), n(input), n(input));
    let (active, slots, queued, used) = (n(input), n(input), n(input), n(input));
    let (pool, faults) = (n(input), n(input));
    let engine = ffi::Ds41Metrics {
        steps_total: steps,
        draft_tokens_total: drafts,
        accepted_tokens_total: accepted,
        sam_accepted_total: sam,
        prefix_cache_hits: hits,
        prefix_cache_misses: misses,
        active_slots: active as u32,
        kv_used_tokens: used as u32,
        emitted_tokens_total: emitted,
        spec_slot_steps_total: slot_steps,
    };
    NUMERICAL_FAULTS.store(faults, Ordering::Relaxed);
    let limits = EngineLimits { queue_depth: queued, max_slots: slots as u32, kv_pool_tokens: pool as u32 };
    let mut text = format_prometheus_with_limits(&engine, limits);
    let word = |input: &mut Vec<Piece>, word: u64| input.push(One(word as u32));
    let there = random.below(4) > 0;
    word(input, there as u64);
    if there {
        let all: Vec<u64> = (0..13).map(|_| number(random)).collect();
        input.extend(all.iter().map(|&n| Two(n)));
        text += &format_prefix_prometheus(&ffi::Ds41PrefixStats {
            exact_hits: all[0],
            ckpt_hits: all[1],
            resume_hits: all[2],
            misses: all[3],
            reused_tokens_total: all[4],
            prefilled_tokens_total: all[5],
            cancel_parks: all[6],
            cancel_parks_resume_only: all[7],
            shared_adoptions: all[8],
            gate_redirects: 7,
            gate_not_prompt_end: all[9],
            gate_provenance: all[10],
            gate_small_continuation: all[11],
            gate_cold_final_chunk: all[12],
        });
    }
    let there = random.below(4) > 0;
    word(input, there as u64);
    if there {
        let all: Vec<u64> = (0..6).map(|_| number(random)).collect();
        let images = random.below(40);
        input.extend(all.iter().map(|&n| Two(n)));
        input.push(Two(images));
        let entries = (0..images + 3).map(|at| (at, Entry { features: (at < images).then_some(()) })).collect();
        let counters = Counters::default();
        let places = [
            &counters.skipped,
            &counters.cached,
            &counters.encoded,
            &counters.late_decodes,
            &counters.evicted,
        ];
        for (place, &value) in places.iter().zip(&all) {
            place.store(value, Ordering::Relaxed);
        }
        let cache = FeatureCache { inner: Mutex::new(Inner { bytes: all[5], entries }), counters };
        text += &cache.prometheus();
    }
    let there = random.below(4) > 0;
    word(input, there as u64);
    if there {
        let metrics = FrontendMetrics::default();
        let count = random.below(60);
        word(input, count);
        for _ in 0..count {
            let what = random.below(5);
            word(input, what);
            let value = if what == 0 { number(random) } else { time(random) };
            input.push(Two(value));
            match what {
                0 => metrics.record_admitted(value),
                1 => metrics.record_ttft(Duration::from_nanos(value)),
                2 => metrics.record_completed(RequestOutcome::Ok, Duration::from_nanos(value)),
                3 => metrics.record_completed(RequestOutcome::Cancelled, Duration::from_nanos(value)),
                _ => metrics.record_completed(RequestOutcome::Error, Duration::from_nanos(value)),
            }
        }
        text += &format_frontend_prometheus(&metrics.snapshot());
    }
    (text, [(accepted, slot_steps), (emitted, steps)])
}
/// A piece of the input: one word, or a number of two.
enum Piece {
    One(u32),
    Two(u64),
}
use Piece::*;

/// `part / all` in millionths, rounded to the nearest, and a half to the even one.
fn nearest(part: u64, all: u64) -> String {
    if all == 0 {
        return "0.000000".into();
    }
    let (part, all) = (part as u128 * 1_000_000, all as u128);
    let (down, left) = (part / all, part % all);
    let value = down + (2 * left > all || (2 * left == all && down % 2 == 1)) as u128;
    format!("{}.{:06}", value / 1_000_000, value % 1_000_000)
}

/// The lines of the two fractions, each with its nearest number.
fn exact(text: &str, parts: [(u64, u64); 2]) -> String {
    let names = ["ds41_avg_accepted_drafts_per_step ", "ds41_avg_emitted_tokens_per_step "];
    let line = |line: &str| match names.iter().position(|name| line.starts_with(name)) {
        Some(at) => format!("{}{}\n", names[at], nearest(parts[at].0, parts[at].1)),
        None => format!("{line}\n"),
    };
    text.lines().map(line).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let mut input = Vec::new();
    let pages: Vec<_> = (0..count).map(|_| page(&mut random, &mut input)).collect();
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut bytes: Vec<u8> = Vec::new();
    for item in input {
        match item {
            One(word) => bytes.extend(word.to_le_bytes()),
            Two(number) => bytes.extend(number.to_le_bytes()),
        }
    }
    let writer = std::thread::spawn(move || stdin.write_all(&bytes).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut left = &output.stdout[..];
    let (mut bad, mut nearer, mut lines) = (0, 0, 0);
    for (at, (theirs, parts)) in pages.iter().enumerate() {
        let (size, rest) = left.split_first_chunk().unwrap();
        let (ours, rest) = rest.split_at(u32::from_le_bytes(*size) as usize);
        (left, lines) = (rest, lines + theirs.lines().count());
        if ours == theirs.as_bytes() {
            continue;
        }
        if ours == exact(theirs, *parts).as_bytes() {
            nearer += 1;
            continue;
        }
        bad += 1;
        if bad < 4 {
            let ours = String::from_utf8_lossy(ours);
            let pair = ours.lines().zip(theirs.lines()).find(|(ours, theirs)| ours != theirs);
            println!("page {at}: {pair:?}, {} bytes for {}", ours.len(), theirs.len());
        }
    }
    assert!(left.is_empty());
    println!("{count} pages with {lines} lines: {bad} differ, and {nearer} have a nearer fraction");
}
