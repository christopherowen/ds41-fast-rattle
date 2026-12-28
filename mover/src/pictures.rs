//! Pictures. Rank 0 runs the image model, all ranks keep the rows that come out of it, and a pass puts them into the
//! streams of the tokens that stand for a picture. `encode_span_from_host_patches`, `include/ds41_vision_inject.hpp`,
//! and the parts of `src/runtime/29_decode_forward.cuh` about them.
//!
//! The engine says which picture is where in the text of a slot. `docs/engine.md` has the limits, and what is refused.

pub mod encoder;

use crate::check;
use crate::device::{Device, Stream};
use crate::engram::fours::IMAGE;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::{Buffer, Fixed, Write};
use crate::model::{HIDDEN, RANKS};
use crate::mover::Loaded;
use crate::orders::Answer;
use crate::pass::Pass;
use crate::passes::pause;
use crate::weights::Weights;
use crate::work::{Kind, LONGEST, SLOTS, Work};
use encoder::{Encoder, PARTS};
use std::collections::BTreeMap;
use std::ops::Range;

/// The numbers of a patch: 14 x 14 points of three colours.
pub const PATCH: usize = 588;
/// So many patches in a row, and so many rows of them, become one tile. `kVisionDownsampleRatio`.
pub const TILE: usize = 3;
/// `kVisionMaxVitDim` and `kVisionMaxTokens`.
const LONGEST_SIDE: u32 = 3072;
pub const MOST_ROWS: usize = 1024;
/// The most tiles of a picture that has so many rows, which is then one line of them, and their patches.
pub const MOST_TILES: usize = MOST_ROWS - 3;
pub const MOST_PATCHES: usize = MOST_TILES * TILE * TILE;
/// Of the places of a slot that haven't run: what a prompt may have. `kVisionMaxImagesPerReq` and
/// `kVisionMaxTokensPerReq`.
const MOST_PLACES: usize = 128;
const MOST_PLACED: u32 = 26_214;

/// How many rows and columns of patches a picture has. `VisionGrid1214`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub high: u32,
    pub wide: u32,
}

impl Size {
    pub fn check(self) -> Result<()> {
        let sides = [self.high, self.wide];
        check!(sides.iter().all(|side| (1..=LONGEST_SIDE).contains(side)), "a picture of {sides:?} patches");
        check!(self.rows() <= MOST_ROWS, "a picture of {sides:?} patches takes {} rows", self.rows());
        Ok(())
    }

    pub fn patches(self) -> usize {
        self.high as usize * self.wide as usize
    }

    /// The rows and columns of tiles. Those at the edges may have fewer patches.
    pub fn tiles(self) -> [usize; 2] {
        [self.high, self.wide].map(|side| (side as usize).div_ceil(TILE))
    }

    /// The rows of the prompt: one to begin, for each line its tiles and one that ends it, and one to end.
    pub fn rows(self) -> usize {
        let [high, wide] = self.tiles();
        high * (wide + 1) + 2
    }
}

/// Where a picture is in the text of a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    from: u32,
    end: u32,
    number: u32,
}

/// Rows of a pass that show a picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub rows: Range<usize>,
    number: u32,
    /// The row of the picture that the first of them gets.
    first: usize,
}

/// The places of each slot that haven't run whole, in their order.
struct Places(Vec<Vec<Place>>);

impl Places {
    /// `length` is how many tokens the slot has.
    fn add(&mut self, slot: u32, length: u32, from: u32, number: u32, rows: usize) -> Result<()> {
        let (places, rows) = (&mut self.0[slot as usize], rows as u32);
        let place = Place { from, end: from.saturating_add(rows), number };
        check!(place.end <= LONGEST, "picture {number} of slot {slot} ends at {}, past the longest text", place.end);
        check!(place.end > length, "slot {slot} has {length} tokens, and picture {number} ends at {}", place.end);
        let after = places.last().map_or(0, |last| last.end);
        check!(after <= from, "slot {slot} has a picture up to {after}, and gets one at {from}");
        let placed: u32 = places.iter().map(|place| place.end - place.from).sum();
        let fits = places.len() < MOST_PLACES && placed + rows <= MOST_PLACED;
        check!(fits, "slot {slot} has {} pictures of {placed} rows, and gets {rows} more", places.len());
        places.push(place);
        Ok(())
    }

    /// The rows of a pass that show pictures. `build_vision_inject_plan`.
    fn shown(&self, work: &Work) -> Result<Vec<Shown>> {
        let writes = work.kind()? == Kind::Decode;
        let mut shown = Vec::new();
        for part in &work.parts {
            let places = self.0.get(part.slot as usize).map_or(&[][..], |places| places);
            check!(!writes || places.is_empty(), "slot {} writes, and has a picture that hasn't run", part.slot);
            for place in places {
                let (from, end) = (place.from.max(part.from), place.end.min(part.from + part.len() as u32));
                if from >= end {
                    continue;
                }
                check!(work.parts.len() == 1, "a picture in a pass for {} slots", work.parts.len());
                let rows = (from - part.from) as usize..(end - part.from) as usize;
                let stands = part.tokens.get(rows.clone()).is_some_and(|all| all.iter().all(|&token| token == IMAGE));
                check!(stands, "slot {} has text from {from} to {end}, where picture {} is", part.slot, place.number);
                shown.push(Shown { rows, number: place.number, first: (from - place.from) as usize });
            }
        }
        Ok(shown)
    }

    /// The slot has so many tokens now.
    fn ran(&mut self, slot: u32, length: u32) {
        if let Some(places) = self.0.get_mut(slot as usize) {
            places.retain(|place| place.end > length);
        }
    }
}

struct Picture {
    rows: usize,
    numbers: Buffer<u16>,
}

pub struct Pictures {
    /// Only where the weights of the image model are.
    encoder: Option<Encoder>,
    kept: BTreeMap<u32, Picture>,
    places: Places,
    /// 0, 1, 2 and so on, for rows that follow each other in the picture too. `d_vis_embed_idx_`.
    counted: Fixed<u32>,
}

impl Pictures {
    pub fn new(device: &Device, weights: &Weights) -> Result<Self> {
        let encoder = weights.images.as_ref().map(|_| Encoder::new(device)).transpose()?;
        let counted = device.fixed("d_vis_embed_idx", &(0..MOST_ROWS as u32).collect::<Vec<_>>())?;
        Ok(Self { encoder, kept: BTreeMap::new(), places: Places(vec![Vec::new(); SLOTS]), counted })
    }

    /// The rows of a pass that show pictures.
    pub fn shown(&self, work: &Work) -> Result<Vec<Shown>> {
        self.places.shown(work)
    }

    /// These slots go back or start over, so nobody knows any more what comes after their tokens.
    pub fn forget(&mut self, slots: impl IntoIterator<Item = u32>) {
        slots.into_iter().for_each(|slot| self.places.ran(slot, u32::MAX));
    }

    /// These slots go on in a way that no picture can.
    pub fn check_none(&self, slots: impl IntoIterator<Item = u32>) -> Result<()> {
        let has_some = |slot: &u32| self.places.0.get(*slot as usize).is_some_and(|places| !places.is_empty());
        let slot = slots.into_iter().find(has_some);
        check!(slot.is_none(), "slot {} has a picture that hasn't run", slot.unwrap_or(0));
        Ok(())
    }

    /// The pass has run through all layers.
    pub fn ran(&mut self, work: &Work) {
        work.parts.iter().for_each(|part| self.places.ran(part.slot, part.from + part.len() as u32));
    }

    /// Puts the pictures into all four streams of their rows, over what the token has there.
    /// `launch_vision_inject_mhc`.
    pub fn show(&self, on: On<'_>, pass: &Pass, streams: &mut Buffer<u16>) -> Result<()> {
        const ROW: usize = 4 * HIDDEN;
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.small;
        for Shown { rows, number, first } in pass.shown() {
            let count = rows.len();
            let picture = self.kept.get(number).ok_or_else(|| Error(format!("there is no picture {number}")))?;
            program.place_image(
                stream,
                &*kernels.two([ROW / 4 / 256, 4 * count], [256, 1], |shape| program.prepare_place_image(shape))?,
                &*stream.read(&self.counted, *first..first + count)?,
                &*stream.read(&picture.numbers, ..picture.rows * HIDDEN)?,
                // Nobody has to say that the picture has arrived: `look` has waited for it.
                &*stream.read(&self.counted, ..4)?,
                &mut *stream.write(streams, rows.start * ROW..rows.end * ROW)?,
                0,
                0,
            )?;
        }
        Ok(())
    }
}

/// `Order::Look`.
pub fn look(all: &mut Loaded, number: u32, size: Size, patches: &[u32]) -> Result<Answer> {
    let Loaded { gpu, weights, pictures, .. } = all;
    let (on, stream, rows) = (gpu.on(), &gpu.stream, size.rows());
    check!(!pictures.kept.contains_key(&number), "there is a picture {number} already");
    check!(weights.rank != 0 || weights.images.is_some(), "the pack has no image model");
    let room = |name| gpu.device.unwritten_if_it_fits::<u16>(name, rows * HIDDEN);
    let (own, sent) = (room(format!("d_vis_embeds_{number}"))?, room("d_vis_quarters".into())?);
    let fits = on.ring.vote(own.is_some() && sent.is_some())?;
    let (Some(mut own), Some(mut sent), true) = (own, sent, fits) else { return Ok(Answer::Full) };
    for part in 0..PARTS {
        if let (Some(encoder), Some(model)) = (&mut pictures.encoder, &weights.images) {
            encoder.run(on, model, size, patches, part, &mut own)?;
            stream.finish()?;
        }
        // The ranks wait only some seconds for each other, so rank 0 says more than once that it is still there.
        check!(on.ring.vote(true)?, "another rank can't go on with picture {number}");
    }
    share(on, stream, &mut own, &mut sent)?;
    stream.finish()?;
    on.ring.check()?;
    pictures.kept.insert(number, Picture { rows, numbers: own });
    Ok(Answer::Done)
}

/// All ranks get the rows that rank 0 has. First each rank gets a quarter of them from it, and then all quarters go to
/// all, so no cable carries more than its share. The original has an operation of the ring for this, `BroadcastSpan`,
/// that is off by default. By default it sends the rows from host to host.
fn share(on: On<'_>, stream: &Stream, rows: &mut Buffer<u16>, quarters: &mut Buffer<u16>) -> Result<()> {
    on.ring.swap(stream, &stream.read(rows, ..)?.of()?, &mut stream.write(quarters, ..)?.of()?)?;
    let from_first = ..rows.len() / RANKS;
    let mut all: Write<'_, u8> = stream.write(rows, ..)?.of()?;
    on.ring.gather_from(stream, &stream.read(quarters, from_first)?.of()?, &mut all)
}

/// `Order::Place`.
pub fn place(all: &mut Loaded, slot: u32, from: u32, number: u32) -> Result<()> {
    pause::check_whole(all, [slot])?;
    let Loaded { slots, pictures, .. } = all;
    slots.is_whole(slot as usize)?;
    let rows = pictures.kept.get(&number).map(|picture| picture.rows);
    let rows = rows.ok_or_else(|| Error(format!("there is no picture {number} for slot {slot}")))?;
    pictures.places.add(slot, slots.length(slot as usize), from, number, rows)
}

/// `Order::Drop`.
pub fn drop(all: &mut Loaded, numbers: &[u32]) -> Result<()> {
    let Loaded { gpu, pictures, .. } = all;
    // The last pass may have read them.
    gpu.stream.finish()?;
    for number in numbers {
        let slot = pictures.places.0.iter().position(|places| places.iter().any(|place| place.number == *number));
        check!(slot.is_none(), "picture {number} goes, and slot {} still has it", slot.unwrap_or(0));
        check!(pictures.kept.remove(number).is_some(), "there is no picture {number}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LAYERS;
    use crate::work::Rows;

    fn chunk(kind: Kind, slot: u32, from: u32, tokens: &[u32]) -> Work {
        let part = Rows {
            slot, from, tokens: tokens.to_vec(), drafts: vec![], tables: Default::default(), same: [0; 4],
        };
        Work { copies: vec![], kind: kind as u32, from: 0, to: LAYERS as u32, parts: vec![part] }
    }

    fn some() -> Places {
        Places(vec![Vec::new(); SLOTS])
    }

    #[test]
    fn a_picture_has_as_many_rows_as_its_tiles_say() {
        let size = |high, wide| Size { high, wide };
        assert_eq!((size(1, 1).tiles(), size(1, 1).rows()), ([1, 1], 4));
        assert_eq!((size(4, 9).tiles(), size(4, 9).rows()), ([2, 3], 10));
        assert!(size(3, MOST_PATCHES as u32 / 3).check().is_ok());
        assert!(size(3, MOST_PATCHES as u32 / 3 + 1).check().is_err());
        assert!(size(LONGEST_SIDE, 1).check().is_err(), "1024 lines of a tile and its end are 2050 rows");
        assert!(size(0, 1).check().is_err() && size(1, 0).check().is_err() && size(1, u32::MAX).check().is_err());
        // No picture that may come has more tiles or patches than the encoder has room for.
        for high in 1..=LONGEST_SIDE.div_ceil(3) as usize {
            let wide = (MOST_ROWS - 2) / high;
            if let Some(wide) = wide.checked_sub(1).filter(|&wide| wide > 0) {
                assert!(high * wide <= MOST_TILES);
            }
        }
    }

    #[test]
    fn a_pass_shows_the_rows_that_it_has() {
        let mut places = some();
        places.add(5, 0, 10, 7, 4).unwrap();
        places.add(5, 0, 14, 8, 6).unwrap();
        let text = |from: u32, end: u32| -> Vec<u32> {
            (from..end).map(|at| if (10..20).contains(&at) { IMAGE } else { 3 }).collect()
        };
        let shown = |from, end| places.shown(&chunk(Kind::Prompt, 5, from, &text(from, end)));
        let rows = |rows, number, first| Shown { rows, number, first };
        assert_eq!(shown(0, 30), Ok(vec![rows(10..14, 7, 0), rows(14..20, 8, 0)]));
        assert_eq!(shown(12, 15), Ok(vec![rows(0..2, 7, 2), rows(2..3, 8, 0)]));
        assert_eq!(shown(16, 18), Ok(vec![rows(0..2, 8, 2)]));
        assert_eq!((shown(0, 10), shown(20, 21)), (Ok(vec![]), Ok(vec![])));
        // Text where a picture is, and a slot that writes with one.
        let wrong = places.shown(&chunk(Kind::Prompt, 5, 9, &[3, IMAGE, IMAGE, 3]));
        assert!(wrong.is_err_and(|error| error.0.contains("text from 10 to 13")));
        assert!(places.shown(&chunk(Kind::Decode, 5, 20, &[3])).is_err());
        assert_eq!(places.shown(&chunk(Kind::Decode, 4, 20, &[3])), Ok(vec![]));
        // Two slots, of which one has a picture in the pass, and then not.
        let mut two = chunk(Kind::Prompt, 5, 0, &text(0, 11));
        two.parts.push(chunk(Kind::Prompt, 6, 0, &[1, 2]).parts.remove(0));
        assert!(places.shown(&two).is_err());
        two.parts[0].tokens.pop();
        assert_eq!(places.shown(&two), Ok(vec![]));
    }

    #[test]
    fn a_place_is_forgotten_when_all_of_it_has_run() {
        let mut places = some();
        places.add(0, 12, 10, 7, 4).unwrap();
        places.add(0, 12, 20, 7, 4).unwrap();
        places.ran(0, 13);
        assert_eq!(places.0[0].len(), 2);
        places.ran(0, 14);
        assert_eq!(places.0[0], [Place { from: 20, end: 24, number: 7 }]);
        places.ran(0, u32::MAX);
        assert!(places.0[0].is_empty());
    }

    #[test]
    fn a_place_that_makes_no_sense_is_refused() {
        let mut places = some();
        assert!(places.add(0, 14, 10, 7, 4).is_err(), "all of it is before the slot's end");
        assert!(places.add(0, 0, LONGEST - 3, 7, 4).is_err(), "it ends past the longest text");
        places.add(0, 0, LONGEST - 4, 7, 4).unwrap();
        assert!(places.add(0, 0, 10, 7, 4).is_err(), "it comes before the last one");
        for at in 0..MOST_PLACED / 1024 {
            places.add(1, 0, at * 1024, 7, 1024).unwrap();
        }
        let last = MOST_PLACED / 1024 * 1024;
        places.add(1, 0, last, 7, (MOST_PLACED - last) as usize).unwrap();
        assert!(places.add(1, 0, MOST_PLACED, 7, 4).is_err(), "too many rows");
        for at in 0..MOST_PLACES as u32 {
            places.add(2, 0, at * 4, 7, 4).unwrap();
        }
        assert!(places.add(2, 0, 4 * MOST_PLACES as u32, 7, 4).is_err(), "too many places");
    }
}
