//! A long chunk of a prompt may stop between two layers, so that slots that write get their next tokens, and go on
//! later. `src/runtime/27b_prefill_slice.cuh`.
//!
//! The passes in between use the same buffers, but only their first rows. So what the chunk still needs of these is
//! kept elsewhere meanwhile, and all else stays where it is. The chunk then goes on with the launches that would have
//! come without the pause.
//!
//! There is one such chunk at most, and only decode passes of other slots run beside it. A `Cut` or a `Reset` of its
//! slot gives it up, as when its request is cancelled. Then the next prompt may begin. `stage` keeps the engine to
//! that.
//!
//! Its rows on the GPU, `Part`, stay without a copy, since decode passes have a block of their own for that.

use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::attention::Holds;
use crate::layers::plan::{self, TRIMS};
use crate::layers::{Form, Halves, Layers};
use crate::long::TOP;
use crate::memory::{Buffer, Plain};
use crate::model::{HIDDEN, RANKS};
use crate::mover::Loaded;
use crate::pass::Stopped;
use crate::work::{Kind, Rows, Work};
use std::ops::Range;

/// The passes in between write up to so many rows of a buffer. `kForeignRows`.
const OTHERS: usize = 640;
/// Where the kept rows go: into the next streams, from this row on. These have nothing in them between two layers of a
/// chunk whose rows the ranks share. `kReservedRows`.
const KEPT: usize = 2048;
/// Decode passes and the drafter have so many codes and scales for a row, since they put the heads' outputs there too.
const CODES: usize = 8192;
const SCALES: usize = CODES / 32;
/// What is kept of each buffer begins at such a byte.
const ALIGNED: usize = 256;

/// A chunk that has stopped, and what it has to find again.
pub struct Paused {
    chunk: Chunk,
    /// The last layer that ran, and whether that has made the input of the next one.
    before: Halves,
    made: bool,
    pass: Stopped,
    /// Which rows had their entries in `Attention::found`.
    holds: Option<Holds>,
    /// Which buffer has the streams. They change places in each layer.
    streams: String,
}

impl Paused {
    /// The chunk stops before layer `work.to`. `prefill_slice_point`, up to `prefill_slice_yield_`.
    pub fn stop(all: &mut Loaded, work: &Work, halves: &[Halves]) -> Result<Self> {
        let Loaded { gpu, weights, pass, layers, .. } = &mut *all;
        let (on, to) = (gpu.on(), work.to as usize);
        let before = to.checked_sub(1).and_then(|last| halves.get(last)).copied();
        let before = before.ok_or_else(|| Error(format!("there is nothing between layers {to} and {}", to + 1)))?;
        check!(
            matches!(before.form, Form::Blocks | Form::Two) && before.from == 0 && before.first == 0,
            "a pass can't stop before layer {to}, after rows in {:?} from {} on", before.form, before.first
        );
        let made = halves.get(to).is_some_and(|next| !next.starts);
        let (chunk, streams) = (Chunk::new(work)?, name(layers).into());
        let holds = layers.attention.take_holds();
        let paused = Self { chunk, before, made, pass: pass.stop()?, holds, streams };
        on.side.join_all(on.stream)?;
        paused.copy(on, weights.rank, layers, false)?;
        on.stream.finish()?;
        on.ring.check()?;
        layers.long.check()?;
        Ok(paused)
    }

    /// It goes on. The rest of `prefill_slice_point`.
    pub fn go_on(self, all: &mut Loaded) -> Result<()> {
        let Loaded { gpu, weights, pass, layers, .. } = &mut *all;
        let on = gpu.on();
        check!(name(layers) == self.streams, "the streams have changed places while a pass was stopped");
        for stream in [on.stream, &on.side.comm, &on.side.aux, &on.side.mhc] {
            stream.finish()?;
        }
        on.ring.check()?;
        layers.long.check()?;
        pass.go_on(self.pass.clone());
        layers.attention.put_holds(self.holds.clone());
        self.copy(on, weights.rank, layers, true)
    }

    /// Copies what is needed of the first rows to their place behind them, or back.
    fn copy(&self, on: On<'_>, rank: usize, layers: &mut Layers, back: bool) -> Result<()> {
        let (rows, attention) = (&mut layers.rows, &mut layers.attention);
        let (all, two) = (0..self.before.end, self.before.form == Form::Two);
        let split = if two { plan::first_batch(all.end) } else { all.end };
        let own = [0..split, split..all.end].map(|batch| plan::own(self.before.form, rank, batch.start, batch.end));
        // Of two batches the lower layers leave more, since a layer only ends together with the next one.
        let (open, made) = (two && (self.chunk.0.to as usize) < TRIMS, self.made && !two);
        let of = if two { all.clone() } else { own[0].clone() };
        let mut keep = Keep { stream: on.stream, place: &mut rows.next, next: KEPT * 4 * HIDDEN * 2, back };
        for own in own {
            keep.rows(&mut rows.streams, own, 4 * HIDDEN)?;
        }
        keep.rows(&mut rows.weighed, of.clone(), 4)?;
        if made {
            keep.rows(&mut rows.input, of.clone(), HIDDEN)?;
            keep.part(&mut rows.codes, of.start * HIDDEN..of.end * HIDDEN, CODES)?;
            keep.part(&mut rows.scales, of.start * HIDDEN / 32..of.end * HIDDEN / 32, SCALES)?;
        }
        if made || open {
            keep.rows(&mut rows.next_weighed, of.clone(), 4)?;
            keep.rows(&mut rows.mixes, of.clone(), 24)?;
            keep.rows(&mut rows.shares, of.clone(), 4)?;
            keep.rows(&mut rows.crossed, of.clone(), 16)?;
            keep.rows(&mut rows.scale, of, 1)?;
        }
        // Which old entries each row reads. Some layers go by what one before them has chosen.
        keep.rows(&mut attention.candidates, all.clone(), 1)?;
        keep.rows(&mut attention.chosen, all.clone(), 1)?;
        // Where these are, for the own rows. Decode passes of more rows than `Form::Few` has use the buffer too.
        let own = (all.end.div_ceil(RANKS) + 1).min(attention.found.len() / TOP);
        keep.rows(&mut attention.tops, all, TOP)?;
        keep.rows(&mut attention.found, 0..own, TOP)
    }
}

/// The work of a pass that has stopped before layer `to`.
pub struct Chunk(Work);

impl Chunk {
    fn new(work: &Work) -> Result<Self> {
        check!(work.parts.len() == 1, "a pass of {} parts stops before layer {}", work.parts.len(), work.to);
        Ok(Self(work.clone()))
    }

    fn slot(&self) -> u32 {
        self.0.parts[0].slot
    }

    /// Whether this work is the rest of it.
    fn goes_on(&self, work: &Work) -> bool {
        // A message leaves out what its reader knows of the tables, and says how much that is.
        let all = |part: &Rows| Rows { same: [0; 4], ..part.clone() };
        let parts = work.parts.iter().map(all).eq(self.0.parts.iter().map(all));
        parts && (work.from, work.kind) == (self.0.to, self.0.kind)
    }

    /// Whether slots may be used for anything but this chunk.
    pub fn leaves(&self, slots: impl IntoIterator<Item = u32>) -> Result<()> {
        let slot = self.slot();
        check!(slots.into_iter().all(|other| other != slot), "the chunk of slot {slot} has stopped, and hasn't ended");
        Ok(())
    }
}

/// Whether a pass may run now: the rest of the chunk that has stopped, if there is one, or a decode pass of other
/// slots. Says whether it is the rest.
fn is_rest(stopped: Option<&Chunk>, work: &Work) -> Result<bool> {
    let Some(chunk) = stopped else {
        check!(work.from == 0, "no pass has stopped before layer {}", work.from);
        return Ok(false);
    };
    if work.from > 0 {
        check!(chunk.goes_on(work), "layer {} on, of another pass than slot {}'s, which has stopped before layer {}",
            work.from, chunk.slot(), chunk.0.to);
        return Ok(true);
    }
    check!(work.kind()? == Kind::Decode, "a prompt begins, and slot {}'s has stopped, and hasn't ended", chunk.slot());
    chunk.leaves(work.parts.iter().map(|part| part.slot))?;
    Ok(false)
}

/// Whether these slots have a chunk that has stopped. Then it is over.
fn is_over(stopped: Option<&Chunk>, slots: impl IntoIterator<Item = u32>) -> bool {
    stopped.is_some_and(|chunk| chunk.leaves(slots).is_err())
}

/// `Order::Run` comes, for a new pass or for the rest of the chunk that has stopped.
pub fn follow(all: &mut Loaded, work: &Work) -> Result<()> {
    if is_rest(all.passes.paused.as_ref().map(|paused| &paused.chunk), work)?
        && let Some(paused) = all.passes.paused.take()
    {
        paused.go_on(all)?;
    }
    Ok(())
}

/// These slots go back or start over. If one of them has a chunk that has stopped, that is given up: what was kept of
/// it is nothing any more, and the Engram brings no more rows for it.
pub fn give_up(all: &mut Loaded, slots: impl IntoIterator<Item = u32>) -> Result<()> {
    if is_over(all.passes.paused.as_ref().map(|paused| &paused.chunk), slots) {
        all.passes.paused = None;
        all.layers.long.give_up();
        all.engram.end()?;
    }
    Ok(())
}

/// These slots are used for something else than a pass.
pub fn check_whole(all: &Loaded, slots: impl IntoIterator<Item = u32>) -> Result<()> {
    all.passes.paused.as_ref().map_or(Ok(()), |paused| paused.chunk.leaves(slots))
}

fn name(layers: &Layers) -> &str {
    layers.rows.streams.name()
}

struct Keep<'a> {
    stream: &'a Stream,
    place: &'a mut Buffer<u16>,
    /// The first byte there that is free.
    next: usize,
    back: bool,
}

impl Keep<'_> {
    /// The rows of a buffer with `width` numbers for each.
    fn rows<T: Plain>(&mut self, of: &mut Buffer<T>, rows: Range<usize>, width: usize) -> Result<()> {
        self.part(of, rows.start * width..rows.end * width, width)
    }

    /// The numbers `part` of a buffer in which others write `width` for each of their rows.
    fn part<T: Plain>(&mut self, of: &mut Buffer<T>, part: Range<usize>, width: usize) -> Result<()> {
        let part = part.start..part.end.min(OTHERS * width);
        if part.is_empty() {
            return Ok(());
        }
        let place = self.next..self.next + part.len() * size_of::<T>();
        self.next = place.end.next_multiple_of(ALIGNED);
        check!(place.end.is_multiple_of(2), "half a number of `{}` is kept", of.name());
        let place = place.start / 2..place.end / 2;
        if self.back {
            self.stream.copy(self.stream.write(of, part)?, self.stream.read(self.place, place)?.of()?)
        } else {
            self.stream.copy(self.stream.write(self.place, place)?.of()?, self.stream.read(of, part)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LAYERS;

    fn work(kind: Kind, slots: &[u32], layers: Range<u32>) -> Work {
        let part = |&slot| Rows { slot, from: 256, tokens: vec![7; 9000], ..Rows::default() };
        let (from, to) = (layers.start, layers.end);
        Work { copies: Vec::new(), kind: kind as u32, from, to, parts: slots.iter().map(part).collect() }
    }

    const ALL: Range<u32> = 0..LAYERS as u32;

    #[test]
    fn a_chunk_that_has_stopped_goes_on() {
        let chunk = Chunk::new(&work(Kind::Prompt, &[9], 0..5)).unwrap();
        let mut rest = work(Kind::Prompt, &[9], 5..40);
        // The message about the rest leaves out all pages, since the slot has them.
        rest.parts[0].same = [3; 4];
        assert!(is_rest(Some(&chunk), &rest).unwrap());
        assert!(!is_rest(Some(&chunk), &work(Kind::Decode, &[1, 2], ALL)).unwrap());
        for other in [
            work(Kind::Prompt, &[9], 6..40),
            work(Kind::PromptEnd, &[9], 5..40),
            work(Kind::Prompt, &[8], 5..40),
            work(Kind::Prompt, &[9, 8], 5..40),
            work(Kind::Prompt, &[8], ALL),
            work(Kind::Decode, &[1, 9], ALL),
        ] {
            assert!(is_rest(Some(&chunk), &other).is_err(), "{:?} from {}", other.kind(), other.from);
        }
        let mut other = work(Kind::Prompt, &[9], 5..40);
        other.parts[0].tables[1] = vec![4];
        assert!(is_rest(Some(&chunk), &other).is_err());
        assert!(chunk.leaves([1, 8]).is_ok() && chunk.leaves([1, 9]).is_err());
        assert!(Chunk::new(&work(Kind::Prompt, &[9, 8], 0..5)).is_err());
    }

    #[test]
    fn a_cut_gives_up_the_chunk_of_its_slot() {
        let chunk = Chunk::new(&work(Kind::Prompt, &[9], 0..5)).unwrap();
        let (rest, new) = (work(Kind::Prompt, &[9], 5..40), work(Kind::PromptEnd, &[3], ALL));
        // Cuts of other slots change nothing.
        assert!(!is_over(Some(&chunk), [1, 2]));
        assert!(is_rest(Some(&chunk), &rest).unwrap() && is_rest(Some(&chunk), &new).is_err());
        // One of its own does: another prompt may begin, in any slot, and the rest never comes.
        assert!(is_over(Some(&chunk), [1, 9]));
        assert!(!is_rest(None, &new).unwrap() && !is_rest(None, &work(Kind::Prompt, &[9], 0..5)).unwrap());
        assert!(is_rest(None, &rest).is_err());
        assert!(!is_over(None, [9]));
    }
}
