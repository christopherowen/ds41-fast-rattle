//! `log_speed` of `src/ds41_page_kinds.cu`: how fast a long piece of memory is read. It is only for the log, where one
//! sees whether the sorting has done any good.

use crate::rules::PAGE;
use crate::sorter::{Gauge, Random, SET};

/// The middle one of so many random sets counts.
const TRIES: usize = 9;
/// The least pages of a part, and the most parts.
const LEAST: u64 = 256;
const PARTS: u64 = 24;

/// In GB/s: random pages of one part read together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speed {
    pub mean: f64,
    pub slowest: f64,
    pub fastest: f64,
    pub parts: usize,
}

/// The whole pages of each part of `bytes` bytes from the address `start` on, counted from the first whole one.
fn parts(start: u64, bytes: u64) -> Vec<std::ops::Range<u64>> {
    let part = LEAST.max(bytes / PAGE / PARTS);
    let is_whole = start.is_multiple_of(PAGE);
    let pages = |at: u64| at * part..(at + 1) * part - u64::from(!is_whole);
    (0..bytes / (part * PAGE)).map(pages).collect()
}

/// Reads parts of a piece of memory. The gauge counts its pages from the first whole one on. Nothing if a call failed,
/// or if there is less than one part.
pub fn speed(gauge: &mut dyn Gauge, start: u64, bytes: u64) -> Option<Speed> {
    let (mut random, mut sets) = (Random::new(1), Vec::new());
    let parts = parts(start, bytes);
    for part in &parts {
        let mut pages: Vec<u32> = part.clone().map(|page| page as u32).collect();
        for _ in 0..TRIES {
            random.shuffle(&mut pages);
            sets.extend_from_slice(&pages[..SET]);
        }
    }
    if parts.is_empty() {
        return None;
    }
    let mut times = gauge.measure(&sets, SET)?;
    if times.len() != parts.len() * TRIES || !times.iter().all(|time| *time > 0.0) {
        return None;
    }
    let of = |times: &mut [f32]| {
        times.sort_by(f32::total_cmp);
        (SET as u64 * PAGE) as f64 / f64::from(times[TRIES / 2]) * 1e-3
    };
    let speeds: Vec<f64> = times.as_chunks_mut::<TRIES>().0.iter_mut().map(|times| of(times)).collect();
    Some(Speed {
        mean: speeds.iter().sum::<f64>() / speeds.len() as f64,
        slowest: speeds.iter().copied().fold(f64::INFINITY, f64::min),
        fastest: speeds.iter().copied().fold(0.0, f64::max),
        parts: parts.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pages below the first number are read at 250 GB/s, and the others at 200. Of nine reads the four from
    /// the fourth on are disturbed.
    struct Made(u32, usize);

    impl Gauge for Made {
        fn measure(&mut self, pages: &[u32], per_set: usize) -> Option<Vec<f32>> {
            let bytes = (per_set as u64 * PAGE) as f32;
            let time = |set: &[u32]| {
                self.1 += 1;
                let speed = if set.iter().all(|page| *page < self.0) { 250.0 } else { 200.0 };
                bytes / speed * 1e-3 * if (4..8).contains(&(self.1 % 9)) { 3.0 } else { 1.0 }
            };
            Some(pages.chunks_exact(per_set).map(time).collect())
        }

        fn elapsed(&mut self) -> f64 {
            0.0
        }
    }

    #[test]
    fn the_parts_are_whole_pages_inside() {
        let all = [(0, 0), (0, 600), (5, 600), (3 * PAGE, 90_000), (3 * PAGE + 9, 90_000), (1, 50_000)];
        for (start, bytes) in all.map(|(start, pages)| (start, pages * PAGE + 7)) {
            let first = start.next_multiple_of(PAGE);
            let parts = parts(start, bytes);
            assert!(parts.len() <= 25);
            for (at, part) in parts.iter().enumerate() {
                assert!(part.end - part.start >= LEAST - 1);
                assert!(first + part.end * PAGE <= start + bytes);
                assert!(at == 0 || parts[at - 1].end <= part.start);
            }
        }
    }

    #[test]
    fn the_middle_one_counts() {
        let near = |a: f64, b: f64| (a - b).abs() < 0.01;
        let speed = speed(&mut Made(256, 0), 0, 512 * PAGE).unwrap();
        assert!(near(speed.fastest, 250.0) && near(speed.slowest, 200.0) && near(speed.mean, 225.0), "{speed:?}");
        assert_eq!(speed.parts, 2);
        assert_eq!(super::speed(&mut Made(0, 0), 0, 255 * PAGE), None);
    }
}
