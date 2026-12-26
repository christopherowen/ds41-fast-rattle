// Compares `gauges` with the code that it replaces, by way of the program `gauges_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json. In an empty folder:
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/gauges_diff.rs $DS41/front/src > gauges_diff.rs
//   rustc --edition 2021 -O gauges_diff.rs && ./gauges_diff COUNT SEED ./gauges_run
//
// Each page goes through the original's own lines for the route `/metrics`. The whole answers have to be the same.
#![allow(dead_code, unused_variables, clippy::all)]
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// What the route asks for.
struct Backend {
    metrics: ffi::Ds41Metrics,
    limits: EngineLimits,
    prefixes: ffi::Ds41PrefixStats,
    front: FrontendMetrics,
}
impl Backend {
    fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
        self.metrics
    }
    fn queue_depth(&self) -> u64 {
        self.limits.queue_depth
    }
    fn max_slots(&self) -> u32 {
        self.limits.max_slots
    }
    fn kv_pool_tokens(&self) -> u32 {
        self.limits.kv_pool_tokens
    }
    fn prefix_stats_snapshot(&self) -> Option<ffi::Ds41PrefixStats> {
        Some(self.prefixes)
    }
    fn frontend_metrics_snapshot(&self) -> Option<FrontendMetricsSnapshot> {
        Some(self.front.snapshot())
    }
}

fn metrics_route(backend: &Backend) -> String {
    {
        //@ main.rs | fn handle_http_with_backend | let mut body = format_prometheus_with_limits( | ("POST", "/v1/chat/completions")
}

/// The cache with only what its lines need.
struct FeatureCache {
    active: AtomicBool,
    inner: Mutex<Inner>,
    counters: Counters,
}
mod vision_cache {
    pub static PRESENT: std::sync::Mutex<Option<&'static super::FeatureCache>> = std::sync::Mutex::new(None);
    pub fn global() -> &'static super::FeatureCache {
        PRESENT.lock().unwrap().unwrap()
    }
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
    //@ vision_cache.rs | impl FeatureCache | pub fn is_active | pub fn verify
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

/// What is divided and by how much: any numbers, or ones whose quotient is in the middle of two with six digits.
fn pair(random: &mut Random) -> (u64, u64) {
    if random.below(3) > 0 {
        return (number(random), number(random));
    }
    let by = random.below(40);
    ((2 * (random.next() >> (24 + random.below(39))) + 1) << by.min(23), 128 << by.min(23))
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

/// Adds a page to the input, and gives the original's answer.
fn page(random: &mut Random, input: &mut Vec<Piece>) -> String {
    let ((accepted, slot_steps), (emitted, steps), drafts) = (pair(random), pair(random), number(random));
    input.extend([steps, drafts, accepted, emitted, slot_steps].map(Two));
    let mut n = |input: &mut Vec<Piece>| {
        let n = number(random);
        input.push(Two(n));
        n
    };
    let (sam, hits, misses) = (n(input), n(input), n(input));
    let (active, slots, queued, used) = (n(input), n(input), n(input), n(input));
    let (pool, faults) = (n(input), n(input));
    let metrics = ffi::Ds41Metrics {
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
    let all: Vec<u64> = (0..13).map(|_| n(input)).collect();
    // The original takes the four reasons from all refusals.
    let four = all[9..].iter().fold(0u64, |sum, &one| sum.wrapping_add(one));
    let others = number(random).min(u64::MAX - four);
    input.push(Two(others));
    let prefixes = ffi::Ds41PrefixStats {
        exact_hits: all[0],
        ckpt_hits: all[1],
        resume_hits: all[2],
        misses: all[3],
        reused_tokens_total: all[4],
        prefilled_tokens_total: all[5],
        cancel_parks: all[6],
        cancel_parks_resume_only: all[7],
        shared_adoptions: all[8],
        gate_redirects: four + others,
        gate_not_prompt_end: all[9],
        gate_provenance: all[10],
        gate_small_continuation: all[11],
        gate_cold_final_chunk: all[12],
    };
    let word = |input: &mut Vec<Piece>, word: u64| input.push(One(word as u32));
    // Without vision the cache has its numbers, too, but they aren't on the page.
    let sees = random.below(2) > 0;
    word(input, sees as u64);
    let all: Vec<u64> = (0..6).map(|_| number(random)).collect();
    let images = random.below(40);
    if sees {
        input.extend(all.iter().map(|&n| Two(n)));
        input.push(Two(images));
    }
    let entries = (0..images + 3).map(|at| (at, Entry { features: (at < images).then_some(()) })).collect();
    let counters = Counters::default();
    let places = [&counters.skipped, &counters.cached, &counters.encoded, &counters.late_decodes, &counters.evicted];
    for (place, &value) in places.iter().zip(&all) {
        place.store(value, Ordering::Relaxed);
    }
    let inner = Mutex::new(Inner { bytes: all[5], entries });
    // One for each page stays in memory.
    let cache = FeatureCache { active: AtomicBool::new(sees), inner, counters };
    let cache: &'static FeatureCache = Box::leak(Box::new(cache));
    *vision_cache::PRESENT.lock().unwrap() = Some(cache);
    let front = FrontendMetrics::default();
    let count = random.below(60);
    word(input, count);
    for _ in 0..count {
        let what = random.below(5);
        word(input, what);
        let value = if what == 0 { number(random) } else { time(random) };
        input.push(Two(value));
        match what {
            0 => front.record_admitted(value),
            1 => front.record_ttft(Duration::from_nanos(value)),
            2 => front.record_completed(RequestOutcome::Ok, Duration::from_nanos(value)),
            3 => front.record_completed(RequestOutcome::Cancelled, Duration::from_nanos(value)),
            _ => front.record_completed(RequestOutcome::Error, Duration::from_nanos(value)),
        }
    }
    metrics_route(&Backend { metrics, limits, prefixes, front })
}
/// A piece of the input: one word, or a number of two.
enum Piece {
    One(u32),
    Two(u64),
}
use Piece::*;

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
    let (mut bad, mut lines) = (0, 0);
    for (at, theirs) in pages.iter().enumerate() {
        let (size, rest) = left.split_first_chunk().unwrap();
        let (ours, rest) = rest.split_at(u32::from_le_bytes(*size) as usize);
        (left, lines) = (rest, lines + theirs.lines().count());
        if ours == theirs.as_bytes() {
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
    println!("{count} pages with {lines} lines: {bad} differ");
    std::process::exit((bad > 0) as i32);
}
