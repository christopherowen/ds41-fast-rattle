//! Answers the questions of `tests/rounds_diff.cpp` with `mover_ring::rounds`, as `tests/rounds_run` does with the
//! Rattle package.

#![forbid(unsafe_code)]

use mover_ring::rounds::{
    Piece, around, both_rails, check, chunk, goes_around, halves, hop, host_block, host_steps, may_overlap, op_for_sum,
    quarter_sent, source, turn, way,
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

fn put_step(output: &mut Vec<u32>, (to, area): (u32, u32), piece: Piece, both: bool) {
    output.extend([to, area]);
    let (one, two) = halves(piece, both);
    for piece in [one, two.unwrap_or(Piece { from: 0, at: 0, len: 0 })] {
        output.extend([piece.from, piece.at, piece.len].map(|value| value as u32));
    }
}

fn plan(input: &mut Input, output: &mut Vec<u32>) {
    let (op, items, width, extra, flags) = (input.next(), input.long(), input.next(), input.next(), input.next());
    let cables = input.next() != 0;
    let Some(job) = check(op, items, width, extra) else { return output.push(0) };
    let way = way(op, job.in_phases, cables);
    let both = |piece: Piece| both_rails(flags, piece.len, cables);
    let circles = goes_around(op, job.in_phases, cables, both(job.first(0, 0, 0)));
    output.extend([1, job.waves(), u32::from(job.in_phases), u32::from(job.has_sum()), u32::from(circles)]);
    if circles {
        let (one, two) = halves(job.first(0, 0, 0), true);
        for me in 0..4 {
            for (back, piece) in [(false, Some(one)), (true, two)] {
                for step in 0..3 {
                    let ((to, area, here), Piece { from, at, len }) = (around(me, step, back), piece.unwrap());
                    let here = here.map_or(0, |area| area + 1);
                    output.extend([to, area, here, from as u32, at as u32, len as u32]);
                }
            }
        }
        return;
    }
    for me in 0..4 {
        for wave in 0..job.waves() {
            for step in 0..3 {
                let (to, area) = turn(me, step, way);
                let piece = job.first(wave, to, area);
                put_step(output, (to, area), piece, both(piece));
            }
            for step in 0..if job.has_sum() { 3 } else { 0 } {
                let piece = job.second(wave, me);
                put_step(output, turn(me, step, way), piece, both(piece));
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
            6 => {
                let (ranks, me) = (input.next(), input.next());
                let steps = host_steps(ranks, me);
                output.push(steps);
                for step in 0..steps {
                    let (from, to, count) = host_block(me, step);
                    output.extend([hop(me, step), from, to, count]);
                }
            }
            _ => output.push(source(input.next(), input.next()).unwrap_or(3)),
        }
    }
    std::io::stdout().write_all(&output.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())
}
