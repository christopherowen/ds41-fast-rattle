//! Pictures in prompts. Rank 0 makes a picture's rows out of its patches, all ranks get them over the ring and keep them
//! on their GPUs, and a pass that has these rows puts them where the ones of its tokens were.
//!
//! In ds41-fast rank 0 keeps the rows in the memory of its host, and sends those that a chunk needs to the hosts of the
//! others: `src/engine/14_c_api.cuh`, `12_step_tp4.cuh` and `src/runtime/29_decode_forward.cuh`.

mod model;

use crate::check;
use crate::device::{Device, Stream};
use crate::engram::fours::IMAGE;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::{Buffer, Pinned};
use crate::model::{HIDDEN, RANKS};
use crate::mover::Loaded;
use crate::orders::Answer;
use crate::pack::Pack;
use crate::pass::Pass;
use crate::passes::pause;
use crate::ring::Ring;
use crate::work::{Kind, LONGEST, SLOTS, Work};
use model::Model;
use std::collections::BTreeMap;
use std::ops::Range;

/// The numbers of a patch: 14 x 14 points in three colors. `kVisionPatchDim`.
pub const PATCH: usize = 588;
/// A row of the prompt is for so many patches in each direction. `kVisionDownsampleRatio`.
const JOINED: usize = 3;
/// The most rows of the prompt for a picture. `kVisionMaxTokens`.
pub const ROWS: usize = 1024;
/// The most rows or columns of patches. `kVisionMaxVitDim`.
const SIDE: u32 = 3072;
/// How many pictures of a slot may still have rows to run, and how many rows these have together.
/// `kVisionMaxImagesPerReq` and `kVisionMaxTokensPerReq`.
const PLACES: usize = 16;
const PLACED: usize = 4096;

/// How many rows and columns of patches a picture has. `VisionGrid1214`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sides {
    pub high: u32,
    pub wide: u32,
}

impl Sides {
    /// Fails if a picture can't be so large. `valid`.
    pub fn check(self) -> Result<()> {
        let Self { high, wide } = self;
        check!((1..=SIDE).contains(&high) && (1..=SIDE).contains(&wide), "a picture of {high} x {wide} patches");
        check!(self.rows() <= ROWS, "a picture of {high} x {wide} patches fills {} rows", self.rows());
        Ok(())
    }

    pub fn patches(self) -> usize {
        self.high as usize * self.wide as usize
    }

    /// The same for squares of 3 x 3 patches, where those at the right and at the lower edge may have fewer.
    fn squares(self) -> [usize; 2] {
        [self.high, self.wide].map(|side| (side as usize).div_ceil(JOINED))
    }

    /// The rows of the prompt: a start, for each line its squares and a newline, and an end. `num_image_tokens`.
    pub fn rows(self) -> usize {
        let [high, wide] = self.squares();
        high * (wide + 1) + 2
    }
}

/// Where a picture's rows are in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Place {
    number: u32,
    at: Range<usize>,
}

/// Rows of a pass that a picture fills, and which one of the picture's comes first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filled {
    number: u32,
    pub rows: Range<usize>,
    first: usize,
}

/// The places of all slots, in the order of their positions.
struct Places(Vec<Vec<Place>>);

pub struct Pictures {
    /// Only on rank 0.
    model: Option<Model>,
    all: BTreeMap<u32, Buffer<u16>>,
    places: Places,
    /// For each row of a pass which one of the picture's it gets. `d_vis_embed_idx`.
    sources: Buffer<u32>,
    sources_here: Pinned<u32>,
    /// Where the rows of a picture are on their way to the others.
    parts: Buffer<u16>,
    /// What says whether an image has come by RDMA in ds41-fast. The kernel wants it, and doesn't read it.
    record: Buffer<u32>,
}

impl Pictures {
    /// `most` is how many rows a pass can have. `reserve_max_workspace`, and `vision_encoder.init_from_pack`.
    pub fn new(device: &Device, pack: &Pack, most: usize) -> Result<Self> {
        Ok(Self {
            model: (pack.rank == 0).then(|| Model::new(device, pack)).transpose()?,
            all: BTreeMap::new(),
            places: Places(vec![Vec::new(); SLOTS]),
            sources: device.zeros("d_vis_embed_idx", most)?,
            sources_here: device.pinned("h_vis_embed_idx", most)?,
            parts: device.zeros("d_vis_parts", ROWS * HIDDEN)?,
            record: device.zeros("d_vis_record", 4)?,
        })
    }

    /// Fails if one of these slots has a place.
    pub fn check_none(&self, slots: impl IntoIterator<Item = u32>) -> Result<()> {
        self.places.check_none(slots)
    }

    /// The places of a slot are over.
    pub fn forget(&mut self, slot: u32) {
        if let Some(places) = self.places.0.get_mut(slot as usize) {
            places.clear();
        }
    }

    /// Which rows of a pass pictures fill.
    pub fn find(&self, work: &Work) -> Result<Vec<Filled>> {
        self.places.find(work)
    }

    /// A pass has ended. So those places are over whose last rows were in it.
    pub fn ran(&mut self, work: &Work) {
        self.places.ran(work);
    }

    /// Puts the rows of pictures into all four streams, and tells the GPU which rows these are. It comes right after the
    /// rows of the tokens. `rt_vision_inject_mhc_kernel` and the copies before it.
    pub fn put(&mut self, on: On<'_>, filled: &[Filled], pass: &mut Pass, streams: &mut Buffer<u16>) -> Result<()> {
        let On { kernels, stream, .. } = on;
        pass.send_images(stream, filled.iter().map(|one| one.rows.clone()))?;
        for Filled { number, rows, first } in filled {
            let picture = self.all.get(number).ok_or_else(|| Error::new(format!("there is no picture {number}")))?;
            let mut here = self.sources_here.rewrite(stream, rows.clone())?;
            here.iter_mut().zip(*first as u32..).for_each(|(to, source)| *to = source);
            drop(here);
            stream.put(&mut self.sources, rows.start, &self.sources_here, rows.clone())?;
            let program = &kernels.core.small;
            let blocks = [HIDDEN / 256, 4 * rows.len()];
            program.place_image(
                stream,
                &*kernels.two(blocks, [256, 1], |shape| program.prepare_place_image(shape))?,
                &*stream.read(&self.sources, rows.clone())?,
                &*stream.read(picture, ..)?,
                &*stream.read(&self.record, ..)?,
                &mut *stream.write(streams, rows.start * 4 * HIDDEN..rows.end * 4 * HIDDEN)?,
                0,
                0,
            )?;
        }
        Ok(())
    }
}

/// `Order::Look`. Rank 0's part of it is `encode_span_from_host_patches`.
pub fn look(all: &mut Loaded, number: u32, sides: Sides, patches: &[u32]) -> Result<Answer> {
    let Loaded { gpu, pictures, .. } = all;
    check!(!pictures.all.contains_key(&number), "there is a picture {number} already");
    let on = gpu.on();
    let rows = gpu.device.zeros_if_there_is_room("d_vis_embeds", sides.rows() * HIDDEN)?;
    if !on.ring.vote(rows.is_some())? {
        // Memory only goes back when nothing can be at it any more, and the zeros may still be on their way.
        gpu.device.settle()?;
        return Ok(Answer::Full);
    }
    let mut rows = rows.ok_or_else(|| Error::new("all ranks have memory for a picture, and this one has none"))?;
    if let Some(model) = &mut pictures.model {
        model.look(on, sides, patches, &mut rows)?;
    }
    spread(on.ring, on.stream, &mut rows, &mut pictures.parts)?;
    on.stream.finish()?;
    on.ring.check()?;
    pictures.all.insert(number, rows);
    Ok(Answer::Done)
}

/// Brings rank 0's rows to all ranks: first a quarter to each of them, and then all quarters from each to all. So no
/// rank sends more than another one, and the ring needs nothing for it that it doesn't have.
pub fn spread(ring: &dyn Ring, stream: &Stream, rows: &mut Buffer<u16>, parts: &mut Buffer<u16>) -> Result<()> {
    let all = rows.len();
    check!(all.is_multiple_of(RANKS) && all <= parts.len(), "{all} numbers go to all ranks by way of {}", parts.len());
    ring.swap(stream, &stream.read(rows, ..)?.of()?, &mut stream.write(parts, ..all)?.of()?)?;
    // The first quarter is what came from rank 0.
    ring.gather_from(stream, &stream.read(parts, ..all / RANKS)?.of()?, &mut stream.write(rows, ..)?.of()?)
}

/// `Order::Place`.
pub fn place(all: &mut Loaded, slot: u32, at: u32, number: u32) -> Result<Answer> {
    pause::check_whole(all, [slot])?;
    all.slots.is_whole(slot as usize)?;
    let rows = all.pictures.all.get(&number).map(|rows| rows.len() / HIDDEN);
    let rows = rows.ok_or_else(|| Error::new(format!("there is no picture {number}")))?;
    let length = all.slots.length(slot as usize) as usize;
    all.pictures.places.add(slot, length, Place { number, at: at as usize..at as usize + rows })?;
    Ok(Answer::Done)
}

/// `Order::Drop`.
pub fn drop_some(all: &mut Loaded, numbers: &[u32]) -> Result<Answer> {
    all.gpu.stream.finish()?;
    for number in numbers {
        let slot = all.pictures.places.slot_with(*number);
        check!(slot.is_none(), "slot {} still has a place for picture {number}", slot.unwrap_or(0));
        let old = all.pictures.all.remove(number);
        check!(old.is_some(), "there is no picture {number}");
    }
    Ok(Answer::Done)
}

impl Places {
    fn slot_with(&self, number: u32) -> Option<usize> {
        self.0.iter().position(|places| places.iter().any(|place| place.number == number))
    }

    fn check_none(&self, slots: impl IntoIterator<Item = u32>) -> Result<()> {
        for slot in slots {
            let none = self.0.get(slot as usize).is_none_or(Vec::is_empty);
            check!(none, "slot {slot} has a picture whose rows haven't all run");
        }
        Ok(())
    }

    /// A slot with `length` tokens gets a place after those that it has.
    fn add(&mut self, slot: u32, length: usize, place: Place) -> Result<()> {
        let places = self.0.get_mut(slot as usize).ok_or_else(|| Error::new(format!("there is no slot {slot}")))?;
        let Place { number, at } = &place;
        check!(at.end <= LONGEST as usize, "picture {number} at {at:?} is past the end");
        check!(at.end > length, "picture {number} at {at:?}, and slot {slot} has {length} tokens already");
        let last = places.last().map_or(0, |last| last.at.end);
        check!(at.start >= last, "picture {number} at {at:?}, and slot {slot} has one up to {last}");
        let rows = places.iter().chain([&place]).map(|place| place.at.len()).sum::<usize>();
        check!(places.len() < PLACES && rows <= PLACED, "slot {slot} gets picture {number}, and has {} with it, of {rows} rows",
            places.len() + 1);
        places.push(place);
        Ok(())
    }

    fn find(&self, work: &Work) -> Result<Vec<Filled>> {
        if work.kind()? == Kind::Decode {
            self.check_none(work.parts.iter().map(|part| part.slot))?;
            return Ok(Vec::new());
        }
        let (mut filled, mut row) = (Vec::new(), 0);
        for part in &work.parts {
            let all = part.from as usize..part.from as usize + part.len();
            for Place { number, at } in self.0.get(part.slot as usize).into_iter().flatten() {
                let (start, end) = (at.start.max(all.start), at.end.min(all.end));
                if start >= end {
                    continue;
                }
                let own = start - all.start..end - all.start;
                check!(
                    part.tokens.get(own.clone()).is_some_and(|tokens| tokens.iter().all(|&token| token == IMAGE)),
                    "slot {} has other tokens at {start}..{end}, where picture {number} is", part.slot
                );
                filled.push(Filled { number: *number, rows: row + own.start..row + own.end, first: start - at.start });
            }
            row += part.len();
        }
        Ok(filled)
    }

    fn ran(&mut self, work: &Work) {
        for part in &work.parts {
            if let Some(places) = self.0.get_mut(part.slot as usize) {
                places.retain(|place| place.at.end > part.from as usize + part.len());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::Rows;

    fn sides(high: u32, wide: u32) -> Sides {
        Sides { high, wide }
    }

    #[test]
    fn a_picture_has_so_many_rows() {
        assert_eq!(sides(1, 1).rows(), 4);
        assert_eq!(sides(5, 593).rows(), 400);
        assert_eq!((sides(3, 3063).rows(), sides(3, 3063).patches()), (1024, 9189));
        assert!(sides(3, 3063).check().is_ok() && sides(1, 3064).check().is_err());
        assert!(sides(3064, 1).check().is_err() && sides(1533, 3).check().is_ok() && sides(1534, 3).check().is_err());
        assert!(sides(0, 1).check().is_err() && sides(1, 0).check().is_err());
        assert!(sides(u32::MAX, u32::MAX).check().is_err());
    }

    fn place(number: u32, at: Range<usize>) -> Place {
        Place { number, at }
    }

    fn none() -> Places {
        Places(vec![Vec::new(); SLOTS])
    }

    /// A prompt's part whose tokens are images where `images` says.
    fn part(slot: u32, from: u32, len: usize, images: &[Range<usize>]) -> Rows {
        let mut tokens = vec![7; len];
        images.iter().for_each(|images| tokens[images.clone()].fill(IMAGE));
        Rows { slot, from, tokens, ..Rows::default() }
    }

    fn work(kind: Kind, parts: Vec<Rows>) -> Work {
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: 40, parts }
    }

    #[test]
    fn a_place_comes_after_the_others_and_has_rows_to_run() {
        let mut places = none();
        places.add(3, 0, place(1, 10..20)).unwrap();
        assert!(places.add(3, 0, place(2, 19..30)).is_err());
        places.add(3, 0, place(2, 20..30)).unwrap();
        assert!(places.add(3, 40, place(2, 30..40)).is_err());
        places.add(3, 39, place(2, 30..40)).unwrap();
        let end = LONGEST as usize;
        assert!(places.add(4, 0, place(1, end - 9..end + 1)).is_err());
        places.add(4, 0, place(1, end - 10..end)).unwrap();
        assert!(places.add(64, 0, place(1, 0..10)).is_err());
        assert_eq!((places.slot_with(2), places.slot_with(5)), (Some(3), None));
        assert!(places.check_none([1, 2]).is_ok() && places.check_none([1, 4]).is_err());
    }

    #[test]
    fn a_slot_has_only_so_many_places_and_rows() {
        let mut places = none();
        (0..16).for_each(|i| places.add(0, 0, place(1, i * 10..i * 10 + 10)).unwrap());
        assert!(places.add(0, 0, place(1, 160..170)).is_err());
        (0..4).for_each(|i| places.add(1, 0, place(1, i * 1024..(i + 1) * 1024)).unwrap());
        assert!(places.add(1, 0, place(1, 4096..4100)).is_err());
        // As soon as one of them has run, there is room for the next.
        places.ran(&work(Kind::Prompt, vec![part(1, 0, 1024, &[0..1024])]));
        places.add(1, 1024, place(1, 4096..5120)).unwrap();
    }

    #[test]
    fn a_pass_has_the_rows_of_its_pictures() {
        let mut places = none();
        places.add(5, 0, place(8, 90..120)).unwrap();
        places.add(5, 0, place(9, 130..140)).unwrap();
        places.add(6, 0, place(8, 0..30)).unwrap();
        // Two parts. The first one begins within a picture, and ends within the next one.
        let parts = vec![part(5, 100, 35, &[0..20, 30..35]), part(6, 0, 40, &[0..30])];
        let filled = |number, rows, first| Filled { number, rows, first };
        let expected = [filled(8, 0..20, 10), filled(9, 30..35, 0), filled(8, 35..65, 0)];
        let work_ = work(Kind::PromptEnd, parts);
        assert_eq!(places.find(&work_).unwrap(), expected);
        places.ran(&work_);
        assert_eq!(places.0[5], [place(9, 130..140)]);
        assert!(places.0[6].is_empty());
        let rest = work(Kind::PromptEnd, vec![part(5, 135, 100, &[0..5])]);
        assert_eq!(places.find(&rest).unwrap(), [filled(9, 0..5, 5)]);
        // Images that have no place are text.
        assert_eq!(places.find(&work(Kind::Prompt, vec![part(7, 0, 50, &[3..9])])).unwrap(), []);
    }

    #[test]
    fn other_passes_are_refused() {
        let mut places = none();
        places.add(5, 0, place(8, 90..120)).unwrap();
        let find = |kind, part| places.find(&work(kind, vec![part]));
        assert!(find(Kind::Prompt, part(5, 0, 200, &[90..120])).is_ok());
        assert!(find(Kind::Prompt, part(5, 0, 200, &[90..119])).is_err());
        assert!(find(Kind::Prompt, part(5, 0, 90, &[])).is_ok_and(|filled| filled.is_empty()));
        assert!(find(Kind::Decode, part(5, 0, 1, &[])).is_err());
        assert!(find(Kind::Decode, part(6, 0, 1, &[0..1])).is_ok());
    }
}
