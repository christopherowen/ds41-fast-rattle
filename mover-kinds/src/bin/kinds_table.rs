//! Answers the questions of `tests/kinds_diff.cpp` with `mover_kinds::rules`, as `tests/kinds_run` does with the Rattle
//! package. That program says what the words mean.

#![forbid(unsafe_code)]

use mover_kinds::rules::{Span, border_of, cut_up, is_enough, layers_of, reader_of, share, to_sort};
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
    let words: Vec<u32> = input.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let (mut words, mut output) = (Words(words.into_iter()), Vec::<u32>::new());
    while words.0.len() > 0 {
        match words.next() {
            0 => {
                let bytes = words.long();
                let spans = words.many(|words| Span { from: words.long(), len: words.long(), layer: words.next() });
                let layers = layers_of(bytes, &spans);
                output.push(layers.len() as u32);
                output.extend(layers);
            }
            1 => {
                let kinds = words.many(|words| words.next() as u8);
                let layers = words.many(Words::next);
                let shared = share(&kinds, &layers);
                output.extend([shared.border, u32::from(shared.draft)]);
                let number = |page: &Option<usize>| page.map_or(0, |page| page as u32 + 1);
                output.extend(shared.own.iter().chain(&shared.back).map(number));
                output.push(shared.left.len() as u32);
                output.extend(shared.left.iter().map(|page| *page as u32));
                let pieces = cut_up(&layers);
                output.push(pieces.len() as u32);
                output.extend(pieces.iter().flat_map(|piece| [piece.at as u32, piece.len as u32, piece.layer]));
            }
            2 => {
                let layers = words.many(Words::next);
                output.push(to_sort(&layers, words.next(), words.next()) as u32);
            }
            3 => output.push(u32::from(is_enough(words.next(), words.next(), words.next(), words.next()))),
            5 => {
                let section = words.next();
                output.push(reader_of(&words.many(|words| words.next() as u8), section));
            }
            _ => {
                let layers = words.many(Words::next);
                output.push(border_of(&layers, words.next() as usize, words.next() as usize));
            }
        }
    }
    std::io::stdout().write_all(&output.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
}
