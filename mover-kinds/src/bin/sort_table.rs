//! Sorts pages for `tests/sort_diff.cpp`, which says what the clock showed and how long each set of pages took.
//!
//! The words have four bytes, the lowest first. A long number, and a `f64`, has its low half first. The input is 0, how
//! many pages there are, a `f64` limit and a long seed, then 1 and a `f64` for each look at the clock, and 2, a count
//! and the times for each launch, where a count of 0 is one that failed, and 3 at the end. The output is, for each
//! launch, the pages of a set, how many sets, and the pages. Then come 0, whether there are kinds, the kinds, and the
//! report.

#![forbid(unsafe_code)]

use mover_kinds::sorter::{Gauge, sort_pages};
use std::io::{Read as _, Write as _};

struct Heard {
    words: std::vec::IntoIter<u32>,
    asked: Vec<u32>,
    is_lost: bool,
}

impl Heard {
    fn next(&mut self) -> u32 {
        self.words.next().unwrap_or(0)
    }

    fn long(&mut self) -> u64 {
        u64::from(self.next()) | u64::from(self.next()) << 32
    }

    /// Whether this comes next. If it doesn't, the other program did something else here.
    fn is_next(&mut self, wanted: u32) -> bool {
        self.is_lost = self.is_lost || self.next() != wanted;
        !self.is_lost
    }
}

impl Gauge for Heard {
    fn measure(&mut self, pages: &[u32], per_set: usize) -> Option<Vec<f32>> {
        self.asked.extend([per_set as u32, (pages.len() / per_set) as u32]);
        self.asked.extend(pages);
        if !self.is_next(2) {
            return None;
        }
        let count = self.next();
        (count > 0).then(|| (0..count).map(|_| f32::from_bits(self.next())).collect())
    }

    fn elapsed(&mut self) -> f64 {
        if self.is_next(1) { f64::from_bits(self.long()) } else { f64::INFINITY }
    }
}

fn main() -> std::io::Result<()> {
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    let words: Vec<u32> = input.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let mut heard = Heard { words: words.into_iter(), asked: Vec::new(), is_lost: false };
    let _ = heard.is_next(0);
    let (count, limit, seed) = (heard.next(), f64::from_bits(heard.long()), heard.long());
    let (kinds, report) = sort_pages(&mut heard, count as usize, limit, seed);
    let is_same = heard.is_next(3) && heard.words.len() == 0;
    let mut output = heard.asked;
    output.extend([0, u32::from(kinds.is_some())]);
    output.extend(kinds.iter().flatten().map(|kind| u32::from(*kind)));
    output.extend(report.pages.map(|pages| pages as u32));
    let speeds = [report.humps].into_iter().chain(report.us).chain(report.gbps).chain([report.wrong, report.ms]);
    for x in speeds {
        output.extend([x.to_bits() as u32, (x.to_bits() >> 32) as u32]);
    }
    output.extend([report.tests as u32, report.again as u32, u32::from(report.one_kind)]);
    let line = report.line(kinds.is_some());
    output.push(line.len() as u32);
    output.extend(line.bytes().map(u32::from));
    std::io::stdout().write_all(&output.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
    if is_same { Ok(()) } else { Err(std::io::Error::other("the other program did something else")) }
}
