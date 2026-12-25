//! Answers the questions of `tests/engram_diff.cpp` with `mover_engram::rules`, as `tests/engram_run` does with the
//! Rattle package. That program says what the words mean.

#![forbid(unsafe_code)]

use mover_engram::rules::*;
use std::io::{Read as _, Write as _};

struct Words(std::vec::IntoIter<u32>);

impl Words {
    fn next(&mut self) -> u32 {
        self.0.next().unwrap_or(0)
    }

    fn long(&mut self) -> u64 {
        u64::from(self.next()) | u64::from(self.next()) << 32
    }

    fn many<T>(&mut self, one: impl Fn(&mut Self) -> T) -> Vec<T> {
        let count = self.next();
        (0..count).map(|_| one(self)).collect()
    }
}

struct Answers(Vec<u8>);

impl Answers {
    fn put(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }

    fn long(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn places(&mut self, all: &[usize]) {
        self.put(all.len() as u32);
        all.iter().for_each(|&each| self.put(each as u32));
    }
}

fn main() -> std::io::Result<()> {
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    let words: Vec<u32> = input.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let (mut words, mut out) = (Words(words.into_iter()), Answers(Vec::new()));
    while words.0.len() > 0 {
        answer(&mut words, &mut out);
    }
    std::io::stdout().write_all(&out.0)
}

fn answer(words: &mut Words, out: &mut Answers) {
    match words.next() {
        0 => {
            let names = words.many(Words::next);
            out.put(are_names(&names, words.next()).into());
            let factors = std::array::from_fn(|_| words.long());
            let sizes = std::array::from_fn(|_| words.next());
            let keys = Keys { factors, sizes, starts: std::array::from_fn(|_| words.next()) };
            let fine = are_fine(&keys, words.long());
            out.put(fine.into());
            for four in words.many(|words| std::array::from_fn(|_| words.next())) {
                match fine.then(|| rows(&keys, &names, &four)) {
                    Some(Some(found)) => {
                        out.put(1);
                        found.into_iter().for_each(|row| out.long(row));
                    }
                    Some(None) => out.put(0),
                    None => {}
                }
            }
        }
        1 => {
            let owners = words.many(Words::next);
            let pieces: Vec<_> = owners.into_iter().map(|owner| (owner, words.long())).collect();
            let start = words.next().into();
            let asked = words.many(Words::long);
            let Some(pieces) = laid(pieces) else {
                return out.put(0);
            };
            out.put(1);
            for has in (0..RANKS).map(|rank| held(&pieces, rank)) {
                out.long(has);
                out.long(size(start, has));
            }
            for row in asked {
                let Some(place) = find(&pieces, row) else {
                    out.put(0);
                    continue;
                };
                out.put(1);
                out.put(place.owner);
                out.long(place.local);
                out.long(at(start, place.local));
            }
        }
        2 => quarters(words.long()).into_iter().for_each(|rows| out.long(rows)),
        3 => {
            let found = once(&words.many(Words::long));
            out.put(found.rows.len() as u32);
            found.rows.into_iter().for_each(|row| out.long(row));
            out.places(&found.which);
        }
        4 => {
            let pages = words.many(Words::long);
            if !is_ordered(&pages) {
                return out.put(0);
            }
            let found = runs(&pages);
            out.put(1);
            out.put(found.len() as u32);
            for run in found {
                out.long(run.page);
                out.long(run.pages);
            }
        }
        5 => {
            let mut cache = Cache::new(words.next() as usize).expect("small caches have room");
            for asked in words.many(|words| words.many(Words::long)) {
                let slots = cache.look(&asked);
                out.put(slots.len() as u32);
                slots.iter().for_each(|slot| out.put(slot.map_or(0, |slot| slot as u32 + 1)));
                let missing: Vec<u64> =
                    asked.iter().zip(&slots).filter(|(_, slot)| slot.is_none()).map(|(&row, _)| row).collect();
                let missing = once(&missing).rows;
                if missing.len() <= cache.room() {
                    out.places(&cache.keep(&missing));
                }
            }
        }
        6 => {
            let pass = Pass { tokens: words.next(), first: words.next(), whole: words.next() != 0 };
            let owners = words.many(Words::next);
            for (from, to) in (0..RANKS).flat_map(|from| (0..RANKS).map(move |to| (from, to))) {
                let found = sent(&owners, &pass, from, to);
                out.put(found.len() as u32);
                found.into_iter().for_each(|index| out.put(index));
            }
        }
        7 => {
            let mut passes = Passes::default();
            for _ in 0..words.next() {
                match words.next() {
                    0 => out.put(passes.begin(words.next()).into()),
                    1 => match passes.fetch(words.next() != 0, words.next(), words.next() != 0) {
                        Fetch::Exchange => out.put(0),
                        Fetch::Copy { from } => {
                            out.put(1);
                            out.put(from);
                        }
                        Fetch::Few => out.put(2),
                        Fetch::Wrong => out.put(3),
                    },
                    _ => out.put(passes.end().into()),
                }
            }
        }
        8 => {
            let (late, busy) = (words.next() != 0, words.next() != 0);
            let [passes, ahead, later] = std::array::from_fn(|_| words.next() as usize);
            out.put(match turn(late, busy, passes, ahead, later) {
                Turn::Pass => 0,
                Turn::Ahead => 1,
                Turn::Wait => 2,
                Turn::Later => 3,
            });
        }
        9 => out.put(drafts(words.next(), words.next())),
        _ => out.long(budget(words.long(), words.long())),
    }
}
