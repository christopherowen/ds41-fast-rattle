//! Answers the questions of `tests/rounds_diff.cpp` with `mover_ring::rounds`, as `tests/rounds_run` does with the
//! Rattle package.

#![forbid(unsafe_code)]

use mover_ring::rounds::{
    Piece, both_rails, check, chunk, halves, hop, may_overlap, op_for_sum, quarter_sent, source, turn,
};
use std::io::{Read, Write};

struct Input {
    words: std::vec::IntoIter<u32>,
}

impl Input {
    fn next(&mut self) -> u32 {
        self.words.next().unwrap_or(0)
    }

    fn long(&mut self) -> u64 {
        u64::from(self.next()) | u64::from(self.next()) << 32
    }
}

fn put_step(output: &mut Vec<u32>, (to, area): (u32, u32), piece: Piece, flags: u32) {
    output.extend([to, area]);
    let (one, two) = halves(piece, both_rails(flags, piece.len));
    for piece in [one, two.unwrap_or(Piece { from: 0, at: 0, len: 0 })] {
        output.extend([piece.from, piece.at, piece.len].map(|value| value as u32));
    }
}

fn plan(input: &mut Input, output: &mut Vec<u32>) {
    let (op, items, width, extra, flags) = (input.next(), input.long(), input.next(), input.next(), input.next());
    let Some(job) = check(op, items, width, extra) else { return output.push(0) };
    output.extend([1, job.waves(), u32::from(job.in_phases), u32::from(job.has_sum())]);
    for me in 0..4 {
        for wave in 0..job.waves() {
            for step in 0..3 {
                let (to, area) = turn(me, step, job.in_phases);
                put_step(output, (to, area), job.first(wave, to, area), flags);
            }
            for step in 0..if job.has_sum() { 3 } else { 0 } {
                put_step(output, turn(me, step, job.in_phases), job.second(wave, me), flags);
            }
        }
    }
}

fn main() -> std::io::Result<()> {
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes)?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    let (mut input, mut output) = (Input { words: words.into_iter() }, Vec::new());
    let long = |output: &mut Vec<u32>, value: u64| output.extend([value as u32, (value >> 32) as u32]);
    while let Some(kind) = input.words.next() {
        match kind {
            0 => plan(&mut input, &mut output),
            1 => output.push({
                let (all, count) = (input.long(), input.long());
                op_for_sum(all, count, input.next() != 0)
            }),
            2 => match chunk(input.long(), input.long(), input.long()) {
                Some((from, len)) => {
                    output.push(1);
                    long(&mut output, from);
                    long(&mut output, len);
                }
                None => output.push(0),
            },
            3 => output.push(u32::from(may_overlap(input.long()))),
            4 => {
                let me = input.next();
                output.extend([hop(me, 0), hop(me, 1), quarter_sent(me, 0), quarter_sent(me, 1), quarter_sent(me, 2)]);
            }
            _ => output.push(source(input.next(), input.next()).unwrap_or(3)),
        }
    }
    std::io::stdout().write_all(&output.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())
}
