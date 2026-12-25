//! Answers the questions of `tests/reads_diff.cpp` with `mover_disk::rules`, as `tests/reads_run` does with the Rattle
//! package. That program says what the words mean.

#![forbid(unsafe_code)]

use mover_disk::rules::{
    Answer, Batch, Heard, Read, covering, evictions, expert_scales, fillers_for, outside, place, scale_row, short_tiles,
    split,
};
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

fn main() -> std::io::Result<()> {
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    let words: Vec<u32> =
        input.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
    let (mut words, mut output) = (Words(words.into_iter()), Vec::<u32>::new());
    while words.0.len() > 0 {
        match words.next() {
            0 => {
                let (most, room) = (words.next(), words.long());
                let reads = words.many(|words| Read { from: words.long(), to: words.long(), len: words.next() });
                match split(&reads, most, room) {
                    None => output.push(0),
                    Some(pieces) => {
                        output.extend([1, pieces.len() as u32]);
                        for Read { from, to, len } in pieces {
                            output.extend([from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32, len]);
                        }
                    }
                }
            }
            1 => output.push(fillers_for(words.next(), words.next())),
            3 => match covering(words.long(), words.next(), words.long()) {
                None => output.push(0),
                Some((first, len)) => {
                    output.extend([1, first as u32, (first >> 32) as u32, len as u32, (len >> 32) as u32]);
                }
            },
            4 => {
                let size = scale_row(words.next(), words.next(), words.long()).unwrap_or(0);
                output.extend([size as u32, (size >> 32) as u32]);
            }
            5 => {
                let all = words.many(Words::next);
                let keep = words.many(Words::next);
                let found = outside(&all, &keep);
                output.push(found.len() as u32);
                output.extend(found);
            }
            6 => match evictions(words.next(), words.next(), words.next(), words.next()) {
                None => output.push(0),
                Some(n) => output.extend([1, n]),
            },
            7 => match place(words.long(), words.long(), words.long()) {
                None => output.push(0),
                Some((begin, after)) => {
                    output.extend([1, begin as u32, (begin >> 32) as u32, after as u32, (after >> 32) as u32]);
                }
            },
            8 => {
                let experts = words.next();
                let kinds = words.many(Words::next);
                output.push(match expert_scales(&kinds, experts) {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                });
            }
            9 => output.push(match short_tiles(words.next(), words.next()) {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            }),
            _ => {
                let (first, fillers) = (words.long(), words.next());
                let pieces = words.many(|words| Read { from: 0, to: 0, len: words.next() });
                let mut batch = Batch::new(&pieces, first, fillers);
                for answer in words.many(|words| Answer { name: words.long(), got: words.next() }) {
                    output.push(match batch.hear(answer) {
                        Heard::Whole => 0,
                        Heard::Broken => 1,
                        Heard::Filler => 2,
                        Heard::Unknown => 3,
                    });
                }
                output.extend([u32::from(batch.is_over()), u32::from(batch.is_good())]);
            }
        }
    }
    std::io::stdout().write_all(&output.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
}
