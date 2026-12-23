//! Between two layers of a prompt: leaves out the first rows if the layers above don't need them, and moves the others
//! to where the next layer wants them. The struct `CedRowView` of `src/runtime/29_decode_forward.cuh`, and
//! `exit_sp_gather_h4`, `exit_cyclic4_sp_gather_h4`, `ced_enter_cyclic4_sp_h4` and `ced_crop_sp_h4` there.

use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::plan::{self, Form, Halves};
use crate::layers::Rows;
use crate::memory::{Buffer, Plain};
use crate::model::{HIDDEN, RANKS};
use crate::pass::Pass;
use std::ops::Range;

/// The numbers of a row in the four streams, and the bytes of these with the four weights of the row after them.
const STREAMS: usize = 4 * HIDDEN;
const PACKED: usize = STREAMS * size_of::<u16>() + 4 * size_of::<f32>();

/// Makes the rows ready for a layer that follows on `before`.
pub fn follow(on: On<'_>, before: Halves, next: Halves, rank: usize, rows: &mut Rows, pass: &mut Pass) -> Result<()> {
    let first = next.from;
    // Of two batches, only the last one has rows that are still needed.
    let blocks = match before.form {
        Form::Two if next.form != Form::Two => plan::first_batch(before.end)..before.end,
        _ => before.from..before.end,
    };
    check!(blocks.start <= first && first < next.end, "rows {first}..{} of {blocks:?}", next.end);
    match (before.form, next.form) {
        (from, to) if from == to => pass.leave_out(on, before.from, first),
        (Form::Two | Form::Blocks, Form::Fourths) => {
            deal(on, rank, rows, blocks, first)?;
            pass.leave_out(on, before.from, first)?;
            let own = plan::own(Form::Fourths, rank, first, next.end);
            copy_back(on, rows, own)
        }
        (Form::Two | Form::Blocks, Form::Many) => {
            gather_blocks(on, rank, rows, blocks, first)?;
            pass.leave_out(on, before.from, first)
        }
        (Form::Fourths, Form::Many) => {
            pass.leave_out(on, before.from, first)?;
            gather_fourths(on, rank, rows, first, next.end)
        }
        (from, to) => Err(crate::error::Error::new(format!("rows go from {from:?} to {to:?}"))),
    }
}

/// Which rows a rank gets from each other one, when they go from blocks to fourths. `BlockToCyclic4Plan`.
#[derive(Debug, PartialEq, Eq)]
struct Deal {
    /// For each rank the first of its rows that this one sends it, and how many. `Fourths` says how they are counted.
    sent: [[u32; RANKS]; 2],
    /// The same for what each rank sends to this one.
    got: [[u32; RANKS]; 2],
    /// The most rows that go from one rank to another.
    most: usize,
}

impl Deal {
    /// The ranks have a block of `rows` each, and those from `first` on are dealt.
    fn new(rank: usize, rows: Range<usize>, first: usize) -> Self {
        // The rows from `from` to `to`, as the places that a rank has for its own.
        let pair = |from: usize, to: usize| {
            let block = plan::own(Form::Blocks, from, rows.start, rows.end);
            let own = plan::own(Form::Fourths, to, block.start.max(first), block.end.max(first));
            if own.is_empty() { [0, 0] } else { [own.start as u32, own.len() as u32] }
        };
        let turn = |pairs: [[u32; 2]; RANKS]| [pairs.map(|pair| pair[0]), pairs.map(|pair| pair[1])];
        let all = (0..RANKS * RANKS).map(|at| pair(at / RANKS, at % RANKS)[1]);
        Self {
            sent: turn(std::array::from_fn(|to| pair(rank, to))),
            got: turn(std::array::from_fn(|from| pair(from, rank))),
            most: all.max().unwrap_or(0) as usize,
        }
    }
}

/// From blocks to fourths, which are in `next` and `next_weighed` then.
fn deal(on: On<'_>, rank: usize, rows: &mut Rows, blocks: Range<usize>, first: usize) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let program = &kernels.prefill.cyclic;
    let of = Deal::new(rank, blocks.clone(), first);
    let block = plan::own(Form::Blocks, rank, blocks.start, blocks.end);
    let own = plan::own(Form::Fourths, rank, first, blocks.end);
    check!(!block.is_empty() && !own.is_empty(), "too few rows to share: {first}..{}", blocks.end);
    let packed = ..RANKS * of.most * PACKED / size_of::<u16>();
    program.deal_streams(
        stream,
        &*kernels.one(RANKS * of.most, 256, |shape| program.prepare_deal_streams(shape))?,
        &*stream.read(&rows.streams, block.start * STREAMS..block.end * STREAMS)?.of()?,
        &*stream.read(&rows.weighed, block.start * 4..block.end * 4)?.of()?,
        &mut *stream.write(&mut rows.next, packed)?.of()?,
        of.sent[0],
        of.sent[1],
        block.start as u32,
        of.most as u32,
    )?;
    let sent = stream.read(&rows.next, packed)?.of()?;
    ring.swap(stream, &sent, &mut stream.write(&mut rows.streams, packed)?.of()?)?;
    drop(sent);
    program.gather_streams(
        stream,
        &*kernels.one(own.len(), 256, |shape| program.prepare_gather_streams(shape))?,
        &*stream.read(&rows.streams, packed)?.of()?,
        &mut *stream.write(&mut rows.next, ..own.len() * STREAMS)?.of()?,
        &mut *stream.write(&mut rows.next_weighed, ..own.len() * 4)?.of()?,
        of.got[0],
        of.got[1],
        own.start as u32,
        of.most as u32,
    )?;
    Ok(())
}

/// Copies this rank's fourths to their places.
fn copy_back(on: On<'_>, rows: &mut Rows, own: Range<usize>) -> Result<()> {
    let stream = on.stream;
    let to = stream.write(&mut rows.streams, own.start * STREAMS..own.end * STREAMS)?;
    stream.copy(to, stream.read(&rows.next, ..own.len() * STREAMS)?)?;
    let to = stream.write(&mut rows.weighed, own.start * 4..own.end * 4)?;
    stream.copy(to, stream.read(&rows.next_weighed, ..own.len() * 4)?)
}

/// From fourths to all rows on each rank.
fn gather_fourths(on: On<'_>, rank: usize, rows: &mut Rows, first: usize, end: usize) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let program = &kernels.prefill.cyclic;
    let (own, count) = (plan::own(Form::Fourths, rank, first, end), end - first);
    check!(!own.is_empty(), "too few rows are shared: {first}..{end}");
    let (each, words) = (count.div_ceil(RANKS), PACKED / size_of::<u16>());
    program.pack_streams_and_mixes(
        stream,
        &*kernels.one(own.len(), 256, |shape| program.prepare_pack_streams_and_mixes(shape))?,
        &*stream.read(&rows.streams, own.start * STREAMS..own.end * STREAMS)?.of()?,
        &*stream.read(&rows.weighed, own.start * 4..own.end * 4)?.of()?,
        &mut *stream.write(&mut rows.next, rank * each * words..(rank * each + own.len()) * words)?.of()?,
    )?;
    let packed = ..RANKS * each * words;
    ring.gather(stream, &mut stream.write(&mut rows.next, packed)?.of()?)?;
    program.unpack_streams_and_mixes(
        stream,
        &*kernels.one(count, 256, |shape| program.prepare_unpack_streams_and_mixes(shape))?,
        &*stream.read(&rows.next, packed)?.of()?,
        &mut *stream.write(&mut rows.streams, first * STREAMS..end * STREAMS)?.of()?,
        &mut *stream.write(&mut rows.weighed, first * 4..end * 4)?.of()?,
        first as u32,
        each as u32,
    )?;
    Ok(())
}

/// From blocks of `blocks` to the rows from `first` on, on each rank.
pub fn gather_blocks(on: On<'_>, rank: usize, rows: &mut Rows, blocks: Range<usize>, first: usize) -> Result<()> {
    gather_parts(on, rank, &mut rows.streams, &mut rows.next, STREAMS, &blocks, first)?;
    gather_parts(on, rank, &mut rows.weighed, &mut rows.next_weighed, 4, &blocks, first)
}

/// The same for the `width` numbers that `all` has for each row.
fn gather_parts<T: Plain>(
    on: On<'_>, rank: usize, all: &mut Buffer<T>, space: &mut Buffer<T>, width: usize, blocks: &Range<usize>,
    first: usize,
) -> Result<()> {
    let On { stream, ring, .. } = on;
    let each = (blocks.end - blocks.start).div_ceil(RANKS);
    let needed = |rank: usize| {
        let block = plan::own(Form::Blocks, rank, blocks.start, blocks.end);
        block.start.max(first)..block.end.max(first)
    };
    let most = (0..RANKS).map(|rank| needed(rank).len()).max().unwrap_or(0);
    if most == each {
        let end = blocks.start + RANKS * each;
        return ring.gather(stream, &mut stream.write(all, blocks.start * width..end * width)?.of()?);
    }
    // Only a few rows of the last ranks are left. The original packs both kinds of numbers for this, and sends them at
    // once. That is quicker by the time of one gather of a few bytes, and is rare.
    let numbers = |rows: Range<usize>| rows.start * width..rows.end * width;
    let place = |rank: usize, len: usize| numbers(rank * most..rank * most + len);
    let own = needed(rank);
    if !own.is_empty() {
        let to = stream.write(space, place(rank, own.len()))?;
        stream.copy(to, stream.read(all, numbers(own))?)?;
    }
    ring.gather(stream, &mut stream.write(space, ..RANKS * most * width)?.of()?)?;
    for other in (0..RANKS).filter(|&other| other != rank) {
        let rows = needed(other);
        if !rows.is_empty() {
            let from = stream.read(space, place(other, rows.len()))?;
            stream.copy(stream.write(all, numbers(rows))?, from)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_dealt_as_in_the_trace() {
        // Rank 0 of prompts with 1000, 1500, 5000, 9000 and 16384 tokens.
        for (rows, first, sent, got, most) in [
            (0..1000, 0, [[0; 4], [63, 63, 62, 62]], [[0, 63, 125, 188], [63, 62, 63, 62]], 63),
            (0..1500, 0, [[0; 4], [94, 94, 94, 93]], [[0, 94, 188, 282], [94, 94, 94, 93]], 94),
            (0..5000, 2459, [[0; 4]; 2], [[0, 615, 625, 938], [0, 10, 313, 312]], 313),
            (4480..9000, 6459, [[0; 4]; 2], [[0, 1615, 1685, 1968], [0, 70, 283, 282]], 283),
            (9216..16384, 13843, [[0; 4]; 2], [[0, 0, 3461, 3648], [0, 0, 187, 448]], 448),
        ] {
            assert_eq!(Deal::new(0, rows, first), Deal { sent, got, most });
        }
    }

    #[test]
    fn every_row_is_dealt_once() {
        for (rows, first) in [(0..1000, 0), (0..701, 60), (4480..9001, 6459), (3584..7171, 4630)] {
            let deals: Vec<_> = (0..RANKS).map(|rank| Deal::new(rank, rows.clone(), first)).collect();
            for to in 0..RANKS {
                let mut at = plan::own(Form::Fourths, to, first, rows.end).start as u32;
                for from in 0..RANKS {
                    let (start, count) = (deals[to].got[0][from], deals[to].got[1][from]);
                    assert_eq!((start, count), (deals[from].sent[0][to], deals[from].sent[1][to]));
                    assert!(count as usize <= deals[to].most);
                    if count > 0 {
                        assert_eq!(start, at);
                        at += count;
                    }
                }
                assert_eq!(at as usize, plan::own(Form::Fourths, to, first, rows.end).end);
            }
        }
    }
}
