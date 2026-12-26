//! Answers the questions of `tests/rounds_diff.cpp` with `mover_ring::rounds`, as `tests/rounds_run` does with the
//! Rattle package.

#![forbid(unsafe_code)]

use mover_ring::rounds::{
    Job, Piece, Route, Way, around, both_rails, check, chunk, gives, halves, hop, host_block, host_steps, in_pairs,
    may_overlap, op_for_sum, part, partner, passed_on, passes_on, quarter_sent, rail_passed_on, route, source, turn,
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

const NOTHING: Piece = Piece { from: 0, at: 0, len: 0 };

fn put_pieces(output: &mut Vec<u32>, pieces: [Piece; 2]) {
    for piece in pieces {
        output.extend([piece.from, piece.at, piece.len].map(|value| value as u32));
    }
}

fn put_split(output: &mut Vec<u32>, piece: Piece, both: bool) {
    let (one, two) = halves(piece, both);
    put_pieces(output, [one, two.unwrap_or(NOTHING)]);
}

fn put_step(output: &mut Vec<u32>, (to, area): (u32, u32), piece: Piece, both: bool) {
    output.extend([to, area]);
    put_split(output, piece, both);
}

/// What `me` passes on of a wave whose pieces are like this one.
fn put_passed_on(output: &mut Vec<u32>, me: u32, waves: u32, wave: u32, piece: Piece, both: bool) {
    let (one, two) = halves(piece, true);
    for (back, half) in [(false, one), (true, two.unwrap_or(one))] {
        let (to, there, here) = passed_on(me, back);
        output.extend([to, there, here + 1]);
        // What it passes on lies where it will lie.
        let half = Piece { from: half.at, ..half };
        match rail_passed_on(waves, wave, back, both) {
            None => put_split(output, half, true),
            Some(0) => put_pieces(output, [half, NOTHING]),
            Some(_) => put_pieces(output, [NOTHING, half]),
        }
    }
}

fn put_pairs(output: &mut Vec<u32>, job: &Job, both: bool) {
    for me in 0..4 {
        for (area, which) in [(1, Some(false)), (1, Some(true)), (0, None), (2, Some(false)), (2, Some(true))] {
            let whole = job.first(0, partner(me, area), area);
            let to = in_pairs(me, area);
            output.extend([to, area, u32::from(which != Some(false))]);
            put_split(output, which.map_or(whole, |second| part(whole, second)), both);
        }
    }
}

fn put_readers(output: &mut Vec<u32>, whole: Piece, both: bool) {
    for me in 0..4 {
        for to in [(me + 1) % 4, (me + 3) % 4] {
            for from in 0..4 {
                output.push(u32::from(gives(me, to, from)));
                if gives(me, to, from) {
                    output.extend([(to ^ from) - 1, source(me, from).map_or(0, |area| area + 1)]);
                    put_split(output, whole, both);
                }
            }
        }
    }
}

fn plan(input: &mut Input, output: &mut Vec<u32>) {
    let (op, items, width, extra, flags) = (input.next(), input.long(), input.next(), input.next(), input.next());
    let cables = input.next() != 0;
    let Some(job) = check(op, items, width, extra) else { return output.push(0) };
    let both = |piece: Piece| both_rails(flags, piece.len, cables);
    let whole = job.first(0, 0, 0);
    let gathered = |wave, to, area| if job.has_sum() { job.second(wave, to) } else { job.first(wave, to, area) };
    let route = route(op, flags, whole.len, job.in_phases, cables);
    let passes = passes_on(op, gathered(0, 0, 0).len, cables);
    output.extend([1, job.waves(), u32::from(job.in_phases), u32::from(job.has_sum())]);
    output.push(match route {
        Route::Straight(_) => {
            if passes {
                2
            } else {
                0
            }
        }
        Route::Around => 1,
        Route::PassedOn => 2,
        Route::InPairs => 3,
        Route::ToReaders => 4,
    });
    let way = match route {
        Route::InPairs => return put_pairs(output, &job, both(whole)),
        Route::ToReaders => return put_readers(output, whole, both(whole)),
        Route::Straight(way) => way,
        Route::Around | Route::PassedOn => Way::FarFirst,
    };
    if route == Route::Around {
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
            for step in 0..if job.has_sum() { 3 } else { 0 } {
                let (to, area) = turn(me, step, way);
                let piece = job.first(wave, to, area);
                put_step(output, (to, area), piece, both(piece));
            }
            // The opposite rank comes first, but gets nothing from here if its neighbours pass it on.
            for step in u32::from(passes)..3 {
                let (to, area) = turn(me, step, way);
                let piece = if job.has_sum() { job.second(wave, me) } else { job.first(wave, to, area) };
                put_step(output, (to, area), piece, both(piece));
            }
            if passes {
                let piece = gathered(wave, me, 0);
                put_passed_on(output, me, job.waves(), wave, piece, both(piece));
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
