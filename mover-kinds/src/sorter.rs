//! `PageSorter` of `include/ds41_page_sort.hpp`: which pages are fast together. The kernel `read_sets` reads sets of
//! pages and tells how long each took. Pages of one kind arrive at about 258 GB/s and a mix at 234, and that is all
//! there is to go by.
//!
//! 1. 32 pages beside 64 others, in all pairs. If there are two kinds, the table of times has two rows of signs.
//! 2. Every page beside one of kind 1, in random order. The times have two humps.
//! 3. Pages that aren't certain are read again beside others, until each was fast twice or the time is up. Something
//!    else that uses the memory only makes a test slower, so a fast one is nearly a proof, and a slow one only a hint.
//! 4. Sets of 128 pages of one kind have to be faster than mixed ones.
//!
//! If random sets are as fast as sets of one kind, there is nothing to sort, and all pages are kind 1.
//!
//! A wrong answer costs speed and nothing else. So this has no proofs. `sort_table` hears the times that ds41-fast's
//! class heard in `tests/sort_diff.cpp`, and has to ask for the same sets and find the same kinds, to the last bit.

/// The answer for a page of which the kind isn't known. The kinds are 1 and 2.
pub const UNKNOWN: u8 = 0;
/// `kMinPages`: fewer aren't worth it.
pub const LEAST_PAGES: usize = 1024;
/// `kPassTests`: the most sets that one launch reads.
pub const SETS: usize = 4096;
/// `kSetPages`: the pages of a set that shows how fast the memory reads.
pub const SET: usize = 128;

const ROWS: usize = 32;
const COLUMNS: usize = 64;
/// `kMinRefs`: of a kind. 8 pairs of pages are 32 MiB, more than the L2 holds.
const LEAST_KNOWN: usize = 8;
const ROUNDS: usize = 12;
/// Of the rounds, with the mixed set as the slowest one.
const LEAST_ROUNDS: usize = 10;
/// Milliseconds of the limit that are kept for the last step.
const CHECK_MS: f64 = 80.0;
const MOST_PASSES: usize = 24;
/// How far apart the humps are, in standard deviations.
const LEAST_APART: f64 = 1.8;
/// A test that is further away from the median was disturbed. The kinds make 3 %.
const USABLE: f64 = 0.12;
/// GB/s of random sets. One kind reads at 254 to 259, with 7 % of the other kind at 248, and a mix at 235.
const ONE_KIND: f64 = 248.0;
/// One kind against a mix. 1.10 was measured.
const LEAST_GAIN: f64 = 1.03;
/// A page that is this certain and was fast `FAST_READS` times isn't read again.
const SURE: f64 = 0.9998;
const FAST_READS: u8 = 2;
/// The logarithm of the odds of a test that counts as fast.
const FAST_ODDS: f64 = 2.0;
/// Below this a page stays unknown.
const ACCEPT: f64 = 0.95;
/// Pages of each kind that are certain, and are read again with every later pass.
const CONTROLS: usize = 128;
/// Reads are under way when the counter passes a border, so a test leaks into so many on both sides.
const LEAK: usize = 2;
const TERMS: usize = 2 + 2 * LEAK;

/// The GPU, and the clock.
pub trait Gauge {
    /// Reads the pages of each set together, `per_set` for each, and says how many microseconds each set took. Nothing
    /// if a call failed.
    fn measure(&mut self, pages: &[u32], per_set: usize) -> Option<Vec<f32>>;
    /// Milliseconds since the start.
    fn elapsed(&mut self) -> f64;
}

/// What came out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// How many pages are unknown, of kind 1 and of kind 2.
    pub pages: [usize; 3],
    /// How far apart the two humps of the first pass were, in standard deviations.
    pub humps: f64,
    /// Microseconds of two pages of one kind, and of two different ones.
    pub us: [f64; 2],
    /// Sets of kind 1, of kind 2, and mixed.
    pub gbps: [f64; 3],
    /// The share of the known kinds that is probably wrong.
    pub wrong: f64,
    pub ms: f64,
    pub tests: usize,
    /// Tests after the first pass.
    pub again: usize,
    /// Practically all pages are of one kind.
    pub one_kind: bool,
    /// Why there are no kinds. Empty if there are.
    pub why: &'static str,
}

impl Report {
    /// `print_line`: a line for the log.
    pub fn line(&self, is_sorted: bool) -> String {
        let count: usize = self.pages.iter().sum();
        let seconds = self.ms * 1e-3;
        let ([unknown, one, two], [equal, other], gbps) = (self.pages, self.us, self.gbps);
        if is_sorted && self.one_kind {
            return format!(
                "{count} pages of 2 MiB looked at in {seconds:.2} s: practically one kind, nothing to sort | \
                 random sets {:.0} GB/s",
                gbps[0]
            );
        }
        let speeds = format!("one kind {:.0} and {:.0} GB/s, mixed {:.0}", gbps[0], gbps[1], gbps[2]);
        let humps = format!("humps {:.1} sd apart ({equal:.2} and {other:.2} us)", self.humps);
        if !is_sorted {
            let why = self.why;
            return format!("{count} pages of 2 MiB not sorted after {seconds:.2} s: {why} | {humps} | {speeds}");
        }
        let wrong = 100.0 * self.wrong;
        format!(
            "{count} pages of 2 MiB sorted in {seconds:.2} s: {one} of kind 1, {two} of kind 2, {unknown} unknown, \
             about {wrong:.1} % wrong | {humps} | {speeds}"
        )
    }
}

/// Finds the kind of each of `count` pages, and stops when `limit_ms` are nearly over. `seed` makes the order in which
/// pages are read another one each time. Nothing if the kinds can't be told, and the report says why.
pub fn sort_pages(gauge: &mut dyn Gauge, count: usize, limit_ms: f64, seed: u64) -> (Option<Vec<u8>>, Report) {
    let mut sorter = Sorter {
        gauge,
        count,
        limit: limit_ms - CHECK_MS,
        has_failed: false,
        random: Random::new(seed),
        next_known: [0; 2],
        middle: 0.0,
        known: [Vec::new(), Vec::new()],
        report: Report::default(),
    };
    let kinds = match sorter.sort() {
        Ok(kinds) => Some(kinds),
        Err(why) => {
            sorter.report.why = why;
            let is_one = !sorter.has_failed && sorter.gauge.elapsed() < sorter.limit + CHECK_MS && sorter.is_one_kind();
            is_one.then(|| vec![1; count])
        }
    };
    let mut report = sorter.report;
    match &kinds {
        Some(kinds) => kinds.iter().for_each(|kind| report.pages[usize::from(*kind)] += 1),
        None => report.pages[0] = count,
    }
    report.ms = gauge.elapsed();
    (kinds, report)
}

/// Numbers that look random.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Random {
        Random(0x9E37_79B9_7F4A_7C15_u64.wrapping_add(seed.wrapping_mul(2)))
    }

    /// One below `below`, which is less than 2^31.
    pub fn next(&mut self, below: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (((self.0 >> 33) * below as u64) >> 31) as usize
    }

    /// Puts all of them in another order.
    pub fn shuffle<T>(&mut self, all: &mut [T]) {
        for i in (1..all.len()).rev() {
            let other = self.next(i + 1);
            all.swap(i, other);
        }
    }
}

/// `TwoHumps`: two normal distributions of one width. About 7 % of the fast tests lie anywhere above their hump, as
/// something else used the memory for a moment, and few of the slow ones lie below theirs. What is outside of `low` to
/// `high` took far longer, says nothing and doesn't count.
#[derive(Clone, Copy)]
struct Humps {
    mean: [f64; 2],
    sd: f64,
    /// The share of the first hump.
    share: f64,
    low: f64,
    high: f64,
}

const TAIL: [f64; 2] = [0.10, 0.003];

impl Humps {
    fn is_usable(&self, x: f64) -> bool {
        x >= self.low && x <= self.high
    }

    fn apart(&self) -> f64 {
        (self.mean[1] - self.mean[0]) / self.sd
    }

    fn hump(&self, k: usize, x: f64) -> f64 {
        let a = (x - self.mean[k]) / self.sd;
        (1.0 - TAIL[k]) * 0.398942 / self.sd * (-0.5 * a * a).exp()
    }

    fn tail(&self, k: usize) -> f64 {
        TAIL[k] / (self.high - self.low)
    }

    /// The logarithm of fast against slow. Slower than the slow hump is never a sign of a fast pair.
    fn log_odds(&self, x: f64) -> f64 {
        if !self.is_usable(x) {
            return 0.0;
        }
        let x = if self.mean[1] < x { self.mean[1] } else { x };
        ((self.hump(0, x) + self.tail(0)) / (self.hump(1, x) + self.tail(1))).ln()
    }
}

/// The one that would be at `at` if they were in order.
fn in_order(values: &mut [f32], at: usize) -> f64 {
    f64::from(*values.select_nth_unstable_by(at, f32::total_cmp).1)
}

fn median(values: &[f32]) -> f64 {
    in_order(&mut values.to_vec(), values.len() / 2)
}

/// `undisturbed`: the times, with NaN for those that are too far from the median.
fn undisturbed(mut us: Vec<f32>) -> Vec<f32> {
    if us.is_empty() {
        return us;
    }
    let middle = median(&us) as f32;
    for time in &mut us {
        let is_near = (*time - middle).abs() < USABLE as f32 * middle;
        if !is_near {
            *time = f32::NAN;
        }
    }
    us
}

/// `fit_two_humps`.
fn fit_two_humps(x: &[f32]) -> Humps {
    let mut h = Humps { mean: [0.0; 2], sd: 1.0, share: 0.5, low: -1e30, high: 1e30 };
    let mut there: Vec<f32> = x.iter().copied().filter(|time| time.is_finite()).collect();
    if there.len() < 8 {
        return h;
    }
    let last = (there.len() - 1) as f64;
    h.mean = [0.10, 0.90].map(|share| in_order(&mut there, (share * last) as usize));
    let wide = h.mean[1] - h.mean[0];
    h.low = h.mean[0] - 0.8 * wide;
    h.high = h.mean[1] + 0.8 * wide;
    h.sd = 1e-6_f64.max(0.25 * wide);
    for _ in 0..60 {
        let (mut w, mut fast, mut n, mut m, mut v) = ([0.0; 2], 0.0, 0.0, [0.0; 2], 0.0);
        for time in x {
            let y = f64::from(*time);
            if !h.is_usable(y) {
                continue;
            }
            let (g0, t0) = (h.share * h.hump(0, y), h.share * h.tail(0));
            let (g1, t1) = ((1.0 - h.share) * h.hump(1, y), (1.0 - h.share) * h.tail(1));
            let all = g0 + t0 + g1 + t1;
            let (p0, p1) = (g0 / all, g1 / all);
            w[0] += p0;
            w[1] += p1;
            fast += (g0 + t0) / all;
            n += 1.0;
            m[0] += p0 * y;
            m[1] += p1 * y;
            v += p0 * (y - h.mean[0]) * (y - h.mean[0]) + p1 * (y - h.mean[1]) * (y - h.mean[1]);
        }
        let has_both = w[0] > 0.0 && w[1] > 0.0;
        if !has_both {
            break;
        }
        let next = Humps {
            mean: [m[0] / w[0], m[1] / w[1]],
            sd: 1e-6_f64.max((v / (w[0] + w[1])).sqrt()),
            share: (fast / n).clamp(0.001, 0.999),
            ..h
        };
        let moved = (next.mean[0] - h.mean[0]).abs() + (next.mean[1] - h.mean[1]).abs();
        h = next;
        if moved < 1e-5 {
            break;
        }
    }
    if h.mean[0] > h.mean[1] {
        h.mean.swap(0, 1);
        h.share = 1.0 - h.share;
    }
    h
}

/// Least squares: a time is a constant, and what its own kind and the kinds of its neighbours add. `terms` has these
/// for each time that counts.
fn fit_leak(time: &[f64], is_good: &[bool], terms: impl Fn(usize) -> [f64; TERMS]) -> [f64; TERMS] {
    let mut a = [[0.0; TERMS + 1]; TERMS];
    for i in (0..time.len()).filter(|i| is_good[*i]) {
        let v = terms(i);
        for p in 0..TERMS {
            for q in 0..TERMS {
                a[p][q] += v[p] * v[q];
            }
            a[p][TERMS] += v[p] * time[i];
        }
    }
    for (p, row) in a.iter_mut().enumerate() {
        // Few tests: rather no leak than a wild one.
        row[p] += 1e-3 * time.len() as f64 + 1e-9;
    }
    for p in 0..TERMS {
        let row = a[p];
        for q in (0..TERMS).filter(|q| *q != p) {
            let f = a[q][p] / row[p];
            for k in p..=TERMS {
                a[q][k] -= f * row[k];
            }
        }
    }
    std::array::from_fn(|p| a[p][TERMS] / a[p][p])
}

/// A page that is read beside a known one.
#[derive(Clone, Copy)]
struct Test {
    page: u32,
    /// The kind of the known one, 0 or 1.
    with: usize,
    /// Whether the page's own kind is certain, and whether it has to be slow then.
    control: Option<bool>,
    /// The logarithm of fast against slow, from the passes before.
    prior: f64,
}

/// What is known of a page: the logarithm of kind 1 against kind 2, and how often it was fast beside each kind.
#[derive(Clone, Copy, Default)]
struct Belief {
    odds: f64,
    fast: [u8; 2],
}

impl Belief {
    /// The kind that it probably is, 0 or 1.
    fn kind(&self) -> usize {
        usize::from(self.odds < 0.0)
    }

    fn is_certain(&self) -> bool {
        self.odds.abs() >= (SURE / (1.0 - SURE)).ln() && self.fast[self.kind()] >= FAST_READS
    }
}

/// The sign of odds for kind 1, of a test beside a page of this kind.
fn sign(with: usize) -> f64 {
    if with == 1 { -1.0 } else { 1.0 }
}

const FAILED: &str = "a kernel failed";

struct Sorter<'g> {
    gauge: &'g mut dyn Gauge,
    count: usize,
    limit: f64,
    has_failed: bool,
    random: Random,
    next_known: [usize; 2],
    /// Microseconds of a median test of the last pass.
    middle: f64,
    known: [Vec<u32>; 2],
    report: Report,
}

impl Sorter<'_> {
    fn read(&mut self, pages: &[u32], per_set: usize) -> Result<Vec<f32>, &'static str> {
        let sets = pages.len() / per_set;
        self.report.tests += sets;
        let us = self.gauge.measure(pages, per_set).filter(|us| us.len() == sets);
        self.has_failed = us.is_none();
        us.ok_or(FAILED)
    }

    fn is_over(&mut self) -> bool {
        self.gauge.elapsed() >= self.limit
    }

    /// `find_references`: some pages of each kind, from a table of pairs.
    fn find_known(&mut self) -> Result<(), &'static str> {
        let mut page: Vec<u32> = Vec::new();
        while page.len() < ROWS + COLUMNS {
            let one = self.random.next(self.count) as u32;
            if !page.contains(&one) {
                page.push(one);
            }
        }
        // A page comes back after 32 tests at the earliest. By then it has left the L2.
        let places: Vec<(usize, usize)> =
            (0..ROWS * COLUMNS).map(|k| (k % ROWS, (k + k / COLUMNS) % COLUMNS)).collect();
        let list: Vec<u32> = places.iter().flat_map(|(a, b)| [page[*a], page[ROWS + b]]).collect();
        let us = self.read(&list, 2)?;
        let middle = median(&us);
        // A disturbed test counts as a mean one.
        let mut m = [[0.0; COLUMNS]; ROWS];
        for ((a, b), time) in places.iter().zip(&us) {
            let q = f64::from(*time) / middle - 1.0;
            m[*a][*b] = if q.abs() < USABLE { q } else { 0.0 };
        }
        // Without the means of rows and columns, the table is signs of the rows times signs of the columns, and noise.
        for _ in 0..2 {
            for row in &mut m {
                let mut mean = 0.0;
                row.iter().for_each(|q| mean += q / COLUMNS as f64);
                row.iter_mut().for_each(|q| *q -= mean);
            }
            for b in 0..COLUMNS {
                let mut mean = 0.0;
                m.iter().for_each(|row| mean += row[b] / ROWS as f64);
                m.iter_mut().for_each(|row| row[b] -= mean);
            }
        }
        let (mut best, mut u, mut v) = (0.0, [0.0; ROWS], [0.0; COLUMNS]);
        for start in 0..4 {
            let (mut x, mut y) = ([0.0; ROWS], m[start]);
            let mut norm = 0.0;
            for _ in 0..40 {
                norm = 0.0;
                for (row, x) in m.iter().zip(&mut x) {
                    let mut q = 0.0;
                    row.iter().zip(&y).for_each(|(m, y)| q += m * y);
                    *x = q;
                    norm += q * q;
                }
                if norm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    break;
                }
                x.iter_mut().for_each(|q| *q /= f64::sqrt(norm));
                norm = 0.0;
                for (b, y) in y.iter_mut().enumerate() {
                    let mut q = 0.0;
                    m.iter().zip(&x).for_each(|(row, x)| q += row[b] * x);
                    *y = q;
                    norm += q * q;
                }
                if norm.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    break;
                }
                y.iter_mut().for_each(|q| *q /= f64::sqrt(norm));
            }
            if norm > best {
                (best, u, v) = (norm, x, y);
            }
        }
        let mut all = 0.0;
        m.iter().flatten().for_each(|q| all += q * q);
        let (strength, rest) = (f64::sqrt(best), 0.0_f64.max(all - best));
        let noise = (rest / (ROWS * COLUMNS) as f64).sqrt();
        // The strongest part of a table of noise alone is noise * (sqrt(rows) + sqrt(columns)).
        let is_clear = strength > 2.0 * noise * ((ROWS as f64).sqrt() + (COLUMNS as f64).sqrt());
        if !is_clear {
            return Err("all pages look alike");
        }
        // The border of each side is halfway between its ends. Equal signs of both sides are a slow pair.
        let split = |x: &[f64]| {
            let low = x.iter().copied().fold(f64::INFINITY, f64::min);
            0.5 * (low + x.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        };
        let (cu, cv) = (split(&u), split(&v));
        let rows = u.iter().map(|q| usize::from(q <= &cu));
        let side: Vec<usize> = rows.chain(v.iter().map(|q| usize::from(q > &cv))).collect();
        self.known = [0, 1].map(|kind| (0..page.len()).filter(|i| side[*i] == kind).map(|i| page[i]).collect());
        if self.known.iter().any(|pages| pages.len() < LEAST_KNOWN) {
            return Err("too few pages of one kind");
        }
        let (mut sum, mut count) = ([0.0; 2], [0_i32; 2]);
        for ((a, b), time) in places.iter().zip(&us) {
            let time = f64::from(*time);
            if (time / middle - 1.0).abs() < USABLE {
                let is_other = usize::from(side[*a] != side[ROWS + b]);
                sum[is_other] += time;
                count[is_other] += 1;
            }
        }
        self.report.us = [0, 1].map(|i| if count[i] > 0 { sum[i] / f64::from(count[i]) } else { 0.0 });
        let is_faster = self.report.us[0] < self.report.us[1];
        if is_faster { Ok(()) } else { Err("equal pages are not faster together") }
    }

    /// `pass`: reads the tests until the time is up, each beside a known page. The times that come back are without
    /// drift, without the share of the known page, and without what leaks in from the tests before and after. A
    /// disturbed test has NaN.
    fn pass(&mut self, todo: &[Test]) -> Result<Vec<f32>, &'static str> {
        let known = self.known.iter().map(Vec::len).sum::<usize>();
        let (mut raw, mut used): (Vec<f32>, Vec<usize>) = (Vec::new(), Vec::new());
        while raw.len() < todo.len() && !self.is_over() {
            let part = &todo[raw.len()..todo.len().min(raw.len() + SETS)];
            let mut list = Vec::with_capacity(2 * part.len());
            for test in part {
                let mut next = || {
                    let k = self.next_known[test.with] % self.known[test.with].len();
                    self.next_known[test.with] += 1;
                    k
                };
                let first = next();
                let k = if self.known[test.with][first] == test.page { next() } else { first };
                used.push(k + if test.with == 1 { self.known[0].len() } else { 0 });
                list.extend([test.page, self.known[test.with][k]]);
            }
            let us = self.read(&list, 2)?;
            raw.extend(us);
            // All alike: the rest isn't read.
            let is_first = self.report.humps == 0.0 && raw.len() == part.len();
            if is_first && fit_two_humps(&undisturbed(raw.clone())).apart() < 0.6 * LEAST_APART {
                break;
            }
        }
        let done = raw.len();
        if done == 0 {
            return Ok(raw);
        }
        // Each round knows the kinds better, and with them what leaks. What is left has drift, by clock and heat, and
        // the share of the known page. These are means and not medians: the median of two humps jumps from one to the
        // other.
        self.middle = median(&raw);
        let middle = self.middle;
        let y: Vec<f64> = raw.iter().map(|time| f64::from(*time) - middle).collect();
        let is_good: Vec<bool> = y.iter().map(|y| y.abs() < USABLE * middle).collect();
        let (mut slow, mut explained, mut per_known) = (vec![0.0; done], vec![0.0; done], vec![0.0; known]);
        let mut x = raw;
        for round in 0..6 {
            if round >= 2 && self.is_over() {
                break;
            }
            if done >= 32 * known {
                let mut count = vec![0_i32; known];
                per_known.fill(0.0);
                for i in (0..done).filter(|i| is_good[*i]) {
                    per_known[used[i]] += y[i] - explained[i];
                    count[used[i]] += 1;
                }
                let mut mean = 0.0;
                for (q, count) in per_known.iter_mut().zip(&count) {
                    *q /= f64::from(*count) + 8.0;
                    mean += *q / known as f64;
                }
                per_known.iter_mut().for_each(|q| *q -= mean);
            }
            let (mut sum, mut goods) = (vec![0.0; done + 1], vec![0_i32; done + 1]);
            for i in 0..done {
                sum[i + 1] = sum[i] + if is_good[i] { y[i] - explained[i] - per_known[used[i]] } else { 0.0 };
                goods[i + 1] = goods[i] + i32::from(is_good[i]);
            }
            let flat: Vec<f64> = (0..done)
                .map(|i| {
                    let (a, b) = (i.saturating_sub(512), done.min(i + 513));
                    y[i] - per_known[used[i]] - (sum[b] - sum[a]) / f64::from(1.max(goods[b] - goods[a]))
                })
                .collect();
            // The kind of a test before or after, +1 for a slow pair, and 0 if it isn't known or was in another launch.
            let side = |i: usize, k: Option<usize>| match k {
                Some(k) if k < done && k / SETS == i / SETS => slow[k],
                _ => 0.0,
            };
            let terms = |i: usize| -> [f64; TERMS] {
                std::array::from_fn(|term| match term {
                    0 => 1.0,
                    1 => side(i, Some(i)),
                    _ if term % 2 == 0 => side(i, i.checked_sub(term / 2)),
                    _ => side(i, Some(i + term / 2)),
                })
            };
            let leak = if round > 0 { fit_leak(&flat, &is_good, terms) } else { [0.0; TERMS] };
            let leaks = |v: &[f64; TERMS], l: usize| leak[2 * l] * v[2 * l] + leak[2 * l + 1] * v[2 * l + 1];
            for i in 0..done {
                let v = terms(i);
                let q = (1..=LEAK).fold(flat[i], |q, l| q - leaks(&v, l));
                x[i] = if is_good[i] { q as f32 } else { f32::NAN };
            }
            let h = fit_two_humps(&x);
            if h.apart() < 1.2 {
                break;
            }
            let next: Vec<f64> =
                (0..done).map(|i| -(0.5 * (h.log_odds(f64::from(x[i])) + todo[i].prior)).tanh()).collect();
            slow = next;
            // What the kinds explain. The rest is drift and the known page.
            for (i, explained) in explained.iter_mut().enumerate() {
                let side = |k: Option<usize>| match k {
                    Some(k) if k < done && k / SETS == i / SETS => slow[k],
                    _ => 0.0,
                };
                let own = 0.5 * (h.mean[0] + h.mean[1]) + 0.5 * (h.mean[1] - h.mean[0]) * side(Some(i));
                *explained = (1..=LEAK)
                    .fold(own, |q, l| q + (leak[2 * l] * side(i.checked_sub(l)) + leak[2 * l + 1] * side(Some(i + l))));
            }
        }
        Ok(x)
    }

    fn sort(&mut self) -> Result<Vec<u8>, &'static str> {
        if self.count < LEAST_PAGES {
            return Err("too few pages");
        }
        if self.is_over() {
            return Err("no time left");
        }
        let mut found = self.find_known();
        if found.is_err() && !self.has_failed && !self.is_over() {
            // Once more with other pages. The first ones may have been read at a bad moment.
            found = self.find_known();
        }
        found?;
        if self.known[0].len() < self.known[1].len() {
            self.known.swap(0, 1);
        }
        let mut pages = vec![Belief::default(); self.count];
        let mut todo: Vec<u32> = (0..self.count as u32).collect();
        // Passes in a row that taught nothing.
        let mut lost = 0;
        for turn in 0..MOST_PASSES {
            if lost >= 3 || todo.is_empty() || self.is_over() {
                break;
            }
            let mut list = self.tests(&pages, &todo, turn);
            self.random.shuffle(&mut list);
            let x = self.pass(&list)?;
            if x.is_empty() {
                break;
            }
            let h = fit_two_humps(&x);
            if turn == 0 {
                self.report.humps = h.apart();
                self.report.us = h.mean.map(|mean| self.middle + mean);
                let has_two = h.apart() >= LEAST_APART;
                if !has_two {
                    return Err("no two humps");
                }
            } else {
                self.report.again += x.len();
                if !is_as_expected(&h, &list, &x) {
                    lost += 1;
                    continue;
                }
                lost = 0;
            }
            for (test, x) in list.iter().zip(&x) {
                let x = f64::from(*x);
                if test.control.is_some() || !h.is_usable(x) {
                    continue;
                }
                let (page, q) = (&mut pages[test.page as usize], h.log_odds(x));
                page.odds += sign(test.with) * q;
                if q >= FAST_ODDS {
                    page.fast[test.with] = page.fast[test.with].saturating_add(1);
                }
            }
            todo.retain(|page| !pages[*page as usize].is_certain());
        }
        if 2 * pages.iter().filter(|page| page.is_certain()).count() < self.count {
            return Err("too few pages are certain");
        }
        let accept = (ACCEPT / (1.0 - ACCEPT)).ln();
        let (mut wrong, mut known) = (0.0, 0_u32);
        let mut kinds = Vec::with_capacity(self.count);
        for page in &pages {
            let odds = page.odds.abs();
            if odds < accept || page.fast[page.kind()] == 0 {
                kinds.push(UNKNOWN);
                continue;
            }
            kinds.push(if page.odds > 0.0 { 1 } else { 2 });
            wrong += 1.0 / (1.0 + odds.exp());
            known += 1;
        }
        self.report.wrong = if known > 0 { wrong / f64::from(known) } else { 0.0 };
        if self.gauge.elapsed() >= self.limit + CHECK_MS {
            return Err("no time left for the proof");
        }
        self.check(&kinds)?;
        Ok(kinds)
    }

    /// The tests of a pass. From the second on it has controls: pages of which the kind is certain, so that there are
    /// both humps even if all others are fast by now, and a disturbed pass is noticed.
    fn tests(&mut self, pages: &[Belief], todo: &[u32], turn: usize) -> Vec<Test> {
        let mut list: Vec<Test> = Vec::new();
        for page in todo {
            let its = &pages[*page as usize];
            let with = if turn > 0 { its.kind() } else { 0 };
            list.push(Test { page: *page, with, control: None, prior: sign(with) * its.odds });
        }
        if turn == 0 {
            return list;
        }
        let mut sample: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for (page, its) in pages.iter().enumerate().filter(|(_, its)| its.is_certain()) {
            sample[its.kind()].push(page as u32);
        }
        for (sample, known) in sample.iter_mut().zip(&self.known) {
            if sample.len() < CONTROLS {
                sample.clone_from(known);
            }
        }
        let sure = (SURE / (1.0 - SURE)).ln();
        for is_slow in [false, true] {
            for i in 0..CONTROLS + if is_slow { todo.len() / 8 } else { 0 } {
                let kind = i % 2;
                let page = sample[kind][self.random.next(sample[kind].len())];
                let with = if is_slow { 1 - kind } else { kind };
                list.push(Test { page, with, control: Some(is_slow), prior: if is_slow { -sure } else { sure } });
            }
        }
        list
    }

    /// `one_kind`: whether random sets of all pages read as fast as pages of one kind do.
    fn is_one_kind(&mut self) -> bool {
        if self.count < LEAST_PAGES {
            return false;
        }
        // One page of each 128th part, so that none is twice in a set.
        let mut list = Vec::with_capacity(ROUNDS * SET);
        for i in 0..ROUNDS * SET {
            let k = i % SET;
            let (from, to) = (k * self.count / SET, (k + 1) * self.count / SET);
            list.push((from + self.random.next(to - from)) as u32);
        }
        let Ok(us) = self.read(&list, SET) else {
            return false;
        };
        // The whole launch and not a median. A warp that was held up misses borders, and makes single sets look
        // shorter.
        let mut all = 0.0;
        us.iter().for_each(|time| all += f64::from(*time));
        let gbps = set_bytes() * ROUNDS as f64 / 1e-9_f64.max(all) * 1e-3;
        let is_one = gbps >= ONE_KIND;
        if is_one {
            let report = &mut self.report;
            (report.one_kind, report.why, report.wrong, report.gbps) = (true, "", 0.0, [gbps, 0.0, 0.0]);
        }
        is_one
    }

    /// `check`: rounds of three sets of 128 pages, of kind 1, of kind 2, and mixed. The mixed one comes first, second
    /// and third equally often, in random order, so that a disturbance can't follow it. It has to be the slowest of its
    /// round nearly always, and by 3 % in the median. If all pages are alike, the first alone holds once in 1,800
    /// times.
    fn check(&mut self, kinds: &[u8]) -> Result<(), &'static str> {
        let of =
            [1, 2].map(|kind| (0..self.count).filter(|i| kinds[*i] == kind).map(|i| i as u32).collect::<Vec<u32>>());
        let (most, least) = (of[0].len().max(of[1].len()), of[0].len().min(of[1].len()));
        // A quarter of a set is enough for the mixed ones: 25 % of the other kind already cost most of the speed. A
        // kind with less than a whole set has none of its own.
        if least < SET / 4 || most < SET {
            return Err("too few pages of one kind");
        }
        let minor = usize::from(of[0].len() >= of[1].len());
        let few = of[minor].len().min(SET / 2);
        let pure = [usize::from(of[0].len() < SET), usize::from(of[1].len() >= SET)];
        let mut of = of;
        for pages in &mut of {
            self.random.shuffle(pages);
        }
        let mut place: Vec<usize> = (0..ROUNDS).map(|round| round % 3).collect();
        self.random.shuffle(&mut place);
        let (mut at, mut list, mut sorts) = ([0; 2], Vec::new(), Vec::new());
        for place in place {
            // The number 2 is the mixed set.
            let mut order = [0, 1, 2];
            if self.random.next(2) == 1 {
                order.swap(0, 1);
            }
            order.rotate_left(2 - place);
            for sort in order {
                sorts.push(sort);
                for k in 0..SET {
                    let is_minor = (k + 1) * few / SET > k * few / SET;
                    let kind = if sort < 2 {
                        pure[sort]
                    } else if is_minor {
                        minor
                    } else {
                        1 - minor
                    };
                    list.push(of[kind][at[kind] % of[kind].len()]);
                    at[kind] += 1;
                }
            }
        }
        let us = self.read(&list, SET)?;
        let (mut time, mut gain): ([Vec<f64>; 3], Vec<f64>) = Default::default();
        for (us, sorts) in us.chunks(3).zip(sorts.chunks(3)) {
            let mut t = [0.0; 3];
            for (us, sort) in us.iter().zip(sorts) {
                t[*sort] = f64::from(*us);
            }
            time.iter_mut().zip(t).for_each(|(all, one)| all.push(one));
            gain.push(t[2] / 1e-9_f64.max(t[0].max(t[1])));
        }
        let slowest = gain.iter().filter(|gain| **gain > 1.0).count();
        let middle = |mut all: Vec<f64>| *all.select_nth_unstable_by(ROUNDS / 2, f64::total_cmp).1;
        self.report.gbps = time.map(|time| set_bytes() / 1e-9_f64.max(middle(time)) * 1e-3);
        let is_faster = slowest >= LEAST_ROUNDS && middle(gain) >= LEAST_GAIN;
        if is_faster { Ok(()) } else { Err("sets of one kind are not faster") }
    }
}

fn set_bytes() -> f64 {
    (SET as u64 * crate::rules::PAGE) as f64
}

/// Whether the controls of a pass did what their kinds say, and the humps are far enough apart.
fn is_as_expected(h: &Humps, list: &[Test], x: &[f32]) -> bool {
    let (mut seen, mut right) = ([0_i32; 2], [0_i32; 2]);
    for (test, x) in list.iter().zip(x) {
        let (Some(is_slow), x) = (test.control, f64::from(*x)) else {
            continue;
        };
        if h.is_usable(x) {
            seen[usize::from(is_slow)] += 1;
            right[usize::from(is_slow)] += i32::from((h.log_odds(x) < 0.0) == is_slow);
        }
    }
    // Humps that overlap are right less often.
    let slow_share = 0.95_f64.min(0.55 + 0.1 * h.apart());
    h.apart() >= LEAST_APART
        && seen[0] > 0
        && seen[1] > 0
        && f64::from(right[0]) >= 0.7 * f64::from(seen[0])
        && f64::from(right[1]) >= slow_share * f64::from(seen[1])
}
