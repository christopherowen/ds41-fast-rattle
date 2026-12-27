//! What the GPU has to know of the rows of a pass: which token of which slot each one is, where the earlier rows of its
//! window are, and how its next token is sampled. `forward_tokens` writes this down before any layer runs.
//!
//! It is one block, so that a pass of few rows needs a single copy, and each part of it stays at its address, as the
//! graphs of decode passes ask. Passes of more rows have a block of their own, with the same parts further apart.

use crate::check;
use crate::device::{Device, Stream};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::{Buffer, Pinned, Read, Write};
use crate::model::{ENGRAM_LAYERS, WINDOW};
use crate::orders::{Asked, Branch, Sample};
use crate::pictures::Shown;
use crate::slots::Slots;
use crate::work::{Kind, SLOTS, Work};
use ds41_attention::top_keys::Groups;
use std::ops::Range;

/// The most rows with a single copy, and in a graph. `kDecodeGraphMaxM`.
pub const FEW: usize = 192;
/// The most branches of a slot. `TreeBudget::max_forks`.
pub const BRANCHES: usize = 4;
/// The search for old tokens takes this many rows at a time, in groups of up to 8 neighbours of a slot.
/// `LctxQueryGroups`.
const TILE: usize = 16;
const GROUP: usize = 8;
const GROUP_BYTES: usize = 34;

/// Slots that try other tokens, from `Order::Branch` until `Order::Join`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Branched {
    pub slot: u32,
    /// How many tokens they have in common, before the drafts.
    pub base: u32,
    pub branches: Vec<Branch>,
}

/// A part of the block. `DecodeMetaSlab` has the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The slot, the position and the token of each row.
    Slots,
    Positions,
    Tokens,
    /// The slot, if this is its last row, or -1.
    Last,
    /// The row with the first token of a row's pair, or -1. In prompts the GPU finds that out itself.
    First,
    /// Whether the row is the first token of a pair whose second one is not in this pass.
    Waits,
    /// `Branched` as `ForkMetaDev` has it.
    Branches,
    /// Two words for each row, two words, and a float. The original sends 64 bits for a position.
    Seeds,
    SampledAt,
    Temperatures,
    /// `LctxQueryGroups` for each 16 rows.
    Groups,
    /// For each row the rows of its window that are in this pass, or -1: the oldest first. `d_batch_win_prev`.
    Window,
}

impl Part {
    /// The words of `rows` rows in a block for up to `most`.
    fn words(self, most: usize, rows: usize) -> Range<usize> {
        let groups = (most / TILE * GROUP_BYTES).div_ceil(4).next_multiple_of(16);
        let (start, len) = match self {
            Self::Slots => (0, rows),
            Self::Positions => (most, rows),
            Self::Tokens => (2 * most, rows),
            Self::Last => (3 * most, rows),
            Self::First => (4 * most, rows),
            Self::Waits => (5 * most, rows),
            Self::Branches => (6 * most, 16),
            Self::Seeds => (6 * most + 16, 2 * rows),
            Self::SampledAt => (8 * most + 16, 2 * rows),
            Self::Temperatures => (10 * most + 16, rows),
            Self::Groups => (11 * most + 16, groups),
            // Before it are 16 words of 0. The original has them since v0.19.0, for the offload to disk: `cold_shield`.
            Self::Window => (11 * most + 32 + groups, rows * WINDOW),
        };
        start..start + len
    }
}

/// What the launches of a decode pass depend on, beside the numbers that are on the GPU. A graph runs again for every
/// pass that is alike in this, so nothing else may decide what a layer launches. `DecodeGraphKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Alike {
    pub rows: usize,
    /// Whether all rows are at one of the first 32 positions. `short_ctx`.
    pub short: bool,
    /// Whether a row can use all entries of the sources that have one for two tokens, and of the other one. Then nobody
    /// has to choose. `short_idx_skip`.
    pub all_halved: bool,
    pub all_whole: bool,
    /// Whether up to eight rows are of several slots, and some have to choose. `mixed_slots`.
    pub mixed: bool,
    /// Whether some rows are at position 16384 or later, and whether all are. `kernel_flags`.
    pub some_far: bool,
    pub all_far: bool,
    pub drafts: Drafts,
}

/// Whether rows may have to be taken back. `has_spec_snapshot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Drafts {
    No,
    Yes,
    Branches,
}

/// A row uses up to so many entries of a source.
const CHOSEN: u32 = 512;
const FAR: u32 = 16384;

impl Alike {
    fn new(work: &Work, drafts: Drafts) -> Self {
        let rows = work.rows();
        let last = work.parts.iter().map(|part| part.from + part.len() as u32 - 1).max().unwrap_or(0);
        let first = work.parts.iter().map(|part| part.from).min().unwrap_or(0);
        let (all_halved, all_whole) = (last.div_ceil(2) <= CHOSEN, last < CHOSEN);
        Self {
            rows,
            short: last < 32,
            all_halved,
            all_whole,
            mixed: rows <= GROUP && work.parts.len() > 1 && !(all_halved && all_whole),
            some_far: last >= FAR,
            all_far: first >= FAR,
            drafts,
        }
    }

    /// The same for the layers of one graph, which begins with this one. The first layer reads no entries, and only
    /// those from 20 on read the whole source. `make_decode_graph_segment_key`.
    pub fn of_layers(mut self, first: usize) -> Self {
        if first < ENGRAM_LAYERS[1] {
            self.all_whole = false;
            self.mixed &= first > 0 && !self.all_halved;
        }
        if first == 0 {
            self.all_halved = false;
        }
        self
    }
}

struct Block {
    most: usize,
    memory: Buffer<u32>,
    here: Pinned<u32>,
}

pub struct Pass {
    few: Block,
    many: Block,
    /// The samples of a prompt on their way, since the copy of its block may not have ended. `h_fwd_seeds` and others.
    samples: [Pinned<u32>; 3],
    rows: usize,
    /// Whether the rows are in `few`.
    is_few: bool,
    alike: Option<Alike>,
    /// The first position, if the kernels find the rows of a window themselves. `inline_win_p0_`.
    pub inline: Option<u32>,
    /// Whose rows these are, in their order.
    texts: Vec<Text>,
    /// A mark for each row that an image fills, and whether the pass has any. `d_vis_row_mask`.
    images: Buffer<u8>,
    images_here: Pinned<u8>,
    has_images: bool,
    /// Which rows these are, until they have their pictures.
    shown: Vec<Shown>,
}

/// Rows of a pass that follow each other in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    pub slot: usize,
    /// The position of the first one.
    pub from: usize,
    pub rows: Range<usize>,
}

/// What is known here of a prompt's pass that has stopped between two layers. The rest is on the GPU, and stays there
/// while passes run that have their rows in `few`.
#[derive(Clone)]
pub struct Stopped {
    rows: usize,
    inline: Option<u32>,
    texts: Vec<Text>,
    has_images: bool,
}

impl Block {
    fn new(device: &Device, name: &str, most: usize) -> Result<Self> {
        let words = Part::Window.words(most, most).end;
        let here = device.pinned(name.replacen("d_", "h_", 1), words)?;
        Ok(Self { most, memory: device.zeros(name, words)?, here })
    }
}

impl Pass {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        let many = Block::new(device, "d_pass", (most + 3).next_multiple_of(16).max(FEW))?;
        let samples = |name, part| device.pinned(name, size_of_sample(part) * SLOTS);
        let samples = [
            samples("h_fwd_seeds", Part::Seeds)?,
            samples("h_fwd_spos", Part::SampledAt)?,
            samples("h_fwd_temps", Part::Temperatures)?,
        ];
        Ok(Self {
            few: Block::new(device, "d_dec_meta_slab", FEW)?,
            many,
            samples,
            rows: 0,
            is_few: true,
            alike: None,
            inline: None,
            texts: Vec::new(),
            images: device.zeros("d_vis_row_mask", most)?,
            images_here: device.pinned("h_vis_row_mask", most)?,
            has_images: false,
            shown: Vec::new(),
        })
    }

    /// How many rows a pass can have.
    pub fn most(&self) -> usize {
        self.many.most
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whose rows some rows of the pass are, in their order.
    pub fn texts(&self, rows: Range<usize>) -> Vec<Text> {
        let part = |text: &Text| {
            let (start, end) = (text.rows.start.max(rows.start), text.rows.end.min(rows.end));
            let from = text.from + start.saturating_sub(text.rows.start);
            (start < end).then_some(Text { slot: text.slot, from, rows: start..end })
        };
        self.texts.iter().filter_map(part).collect()
    }

    /// The rows that show pictures. The token doesn't say that: the model can write it like any other, and then it is
    /// text.
    pub fn shown(&self) -> &[Shown] {
        &self.shown
    }

    /// The marks of the rows that images fill, if the pass runs like one that has some.
    pub fn images(&self) -> Option<&Buffer<u8>> {
        self.has_images.then_some(&self.images)
    }

    /// Sends these marks. `d_vis_row_mask_`.
    pub fn send_marks(&mut self, stream: &Stream) -> Result<()> {
        if !self.has_images {
            return Ok(());
        }
        let mut here = self.images_here.rewrite(stream, ..self.rows)?;
        here.fill(0);
        self.shown.iter().for_each(|shown| here[shown.rows.clone()].fill(1));
        drop(here);
        stream.put(&mut self.images, 0, &self.images_here, 0..self.rows)
    }

    /// What the kernels of a decode pass are chosen by.
    pub fn alike(&self) -> Result<Alike> {
        self.alike.ok_or_else(|| Error::new("this isn't a decode pass"))
    }

    fn block(&self) -> &Block {
        if self.is_few { &self.few } else { &self.many }
    }

    /// Exactly the unmodified IDs sent to Part::Tokens for this pass.
    pub(crate) fn embedding_ids(&self) -> Result<crate::memory::Values<'_, u32>> {
        let block = self.block();
        block.here.values(Part::Tokens.words(block.most, self.rows))
    }

    pub fn read(&self, stream: &Stream, part: Part) -> Result<Read<'_, u32>> {
        let block = self.block();
        stream.read(&block.memory, part.words(block.most, self.rows))
    }

    /// What a part has for some of the rows.
    pub fn read_rows(&self, stream: &Stream, part: Part, rows: Range<usize>) -> Result<Read<'_, u32>> {
        let block = self.block();
        check!(rows.start <= rows.end && rows.end <= self.rows, "rows {rows:?} of {}", self.rows);
        let start = part.words(block.most, 0).start;
        let words = |rows| start + part.words(block.most, rows).len();
        stream.read(&block.memory, words(rows.start)..words(rows.end))
    }

    /// How 16 rows of a decode pass are in groups of a slot.
    pub fn groups(&self, stream: &Stream, tile: usize) -> Result<Read<'_, Groups>> {
        self.read(stream, Part::Groups)?.bytes(tile * GROUP_BYTES..(tile + 1) * GROUP_BYTES)
    }

    /// Several parts for a kernel that finds something out about some rows of the pass, and writes it to the front of
    /// other parts. All of these have one word for a row.
    pub fn parts<const R: usize, const W: usize>(
        &mut self, stream: &Stream, reads: [Part; R], rows: Range<usize>, writes: [Part; W],
    ) -> Result<([Read<'_, u32>; R], [Write<'_, u32>; W])> {
        check!(rows.start <= rows.end && rows.end <= self.rows, "rows {rows:?} of {}", self.rows);
        let block = if self.is_few { &mut self.few } else { &mut self.many };
        let start = |part: Part| part.words(block.most, 0).start;
        let reads = reads.map(|part| start(part) + rows.start..start(part) + rows.end);
        let writes = writes.map(|part| start(part)..start(part) + rows.len());
        stream.parts(&mut block.memory, reads, writes)
    }

    /// Sends what is known of a pass before it runs. The last pass must have ended, since its values go away here.
    /// `as_shown` is whether it runs as if a picture were in it, though none is.
    pub fn send(
        &mut self, stream: &Stream, work: &Work, asked: &[Asked], slots: &Slots, shown: Vec<Shown>, as_shown: bool,
    ) -> Result<()> {
        let branched = slots.branched.as_ref();
        let decodes = work.kind()? == Kind::Decode;
        let rows = work.rows();
        check!(0 < rows && rows <= self.many.most, "a pass of {rows} rows");
        check!(!decodes || rows <= FEW, "{rows} rows with drafts");
        let few = rows <= FEW;
        let inline = !few && !decodes && branched.is_none() && work.parts.len() == 1 && rows > 1024;
        (self.rows, self.is_few) = (rows, few);
        check!(!(as_shown && !shown.is_empty()), "a pass that shows a picture, and runs as if it did");
        (self.has_images, self.shown) = (as_shown || !shown.is_empty(), shown);
        check!(!(decodes && self.has_images), "an image in a decode pass");
        self.alike = decodes.then(|| Alike::new(work, slots.drafts()));
        self.inline = inline.then(|| work.parts[0].from);
        self.texts = texts(work);

        let block = if few { &mut self.few } else { &mut self.many };
        let most = block.most;
        let words = |part: Part| part.words(most, rows);
        let end = if inline { words(Part::Window).start } else { words(Part::Window).end };
        let mut to = block.here.values_mut(..end)?;
        to[..words(Part::Window).start].fill(0);
        fill_rows(&mut to, work, words);
        fill_branches(&mut to[words(Part::Branches)], branched)?;
        if !inline {
            fill_window(&mut to[words(Part::Window)], work, branched);
        }
        if decodes {
            fill_pairs(&mut to, work, branched, words);
            let of = work.parts.iter().zip(asked).flat_map(|(part, asked)| std::iter::repeat_n(asked, part.len()));
            let at = to[words(Part::Positions)].to_vec();
            fill_samples(&mut to, of.zip(at).map(|(asked, at)| (at, asked.sample)), words);
            if rows > 8 {
                fill_groups(&mut to[words(Part::Groups)], work);
            }
        }
        drop(to);
        let mut put = |words: Range<usize>| stream.put(&mut block.memory, words.start, &block.here, words);
        if few {
            return put(0..end);
        }
        for part in [Part::Slots, Part::Positions, Part::Tokens] {
            put(words(part))?;
        }
        if !inline {
            put(words(Part::Window))?;
        }
        if branched.is_some() {
            put(words(Part::Branches))?;
        }
        put(words(Part::Last))
    }

    /// Leaves out the first rows, those from `from` to `to`, for all layers that follow. The numbers of rows in
    /// `Window` count from the first one that is left. `CedRowView::advance_meta_and_win`.
    pub fn leave_out(&mut self, on: On<'_>, from: usize, to: usize) -> Result<()> {
        check!(from <= to && to < self.rows, "rows {from}..{to} of {} go", self.rows);
        if from == to {
            return Ok(());
        }
        if let Some(first) = &mut self.inline {
            *first += (to - from) as u32;
            return Ok(());
        }
        let On { kernels, stream, .. } = on;
        let block = if self.is_few { &mut self.few } else { &mut self.many };
        let words = Part::Window.words(block.most, self.rows);
        let program = &kernels.attention.move_rows;
        program.move_rows(
            stream,
            &*kernels.one(((self.rows - to) * WINDOW).div_ceil(256), 256, |shape| program.prepare_move_rows(shape))?,
            &mut *stream.write(&mut block.memory, words.start + to * WINDOW..words.end)?.of()?,
            (to - from) as i32,
        )?;
        Ok(())
    }

    pub fn stop(&self) -> Result<Stopped> {
        check!(!self.is_few && self.alike.is_none(), "a pass of {} rows stops", self.rows);
        let texts = self.texts.clone();
        Ok(Stopped { rows: self.rows, inline: self.inline, texts, has_images: self.has_images })
    }

    pub fn go_on(&mut self, Stopped { rows, inline, texts, has_images }: Stopped) {
        (self.rows, self.is_few, self.has_images, self.alike, self.inline) = (rows, false, has_images, None, inline);
        self.texts = texts;
    }

    /// Forgets the last pass, for so many rows that only choose a token from what their slots have.
    pub fn choose_only(&mut self, rows: usize) {
        (self.rows, self.is_few, self.has_images, self.alike, self.inline) = (rows, false, false, None, None);
        self.texts.clear();
    }

    /// Sends how to sample the rows that a prompt's pass was asked for, one for each part: a position and a sample. A
    /// decode pass has them already.
    pub fn send_samples(&mut self, stream: &Stream, samples: &[(u32, Sample)]) -> Result<()> {
        check!(samples.len() <= SLOTS.min(self.rows), "{} samples for {} rows", samples.len(), self.rows);
        for (part, here) in SAMPLED.into_iter().zip(&mut self.samples) {
            let block = if self.is_few { &mut self.few } else { &mut self.many };
            let words = part.words(block.most, samples.len());
            let mut to = here.values_mut(..words.len())?;
            for (words, (at, sample)) in to.chunks_exact_mut(size_of_sample(part)).zip(samples) {
                write_sample(part, words, *at, sample);
            }
            drop(to);
            stream.put(&mut block.memory, words.start, here, ..words.len())?;
        }
        Ok(())
    }
}

const NONE: u32 = u32::MAX;

fn texts(work: &Work) -> Vec<Text> {
    let mut end = 0;
    let text = |part: &crate::work::Rows| {
        end += part.len();
        Text { slot: part.slot as usize, from: part.from as usize, rows: end - part.len()..end }
    };
    work.parts.iter().map(text).collect()
}

/// The first three parts, and `fill_tap_dst`.
fn fill_rows(to: &mut [u32], work: &Work, words: impl Fn(Part) -> Range<usize>) {
    to[words(Part::Last)].fill(NONE);
    let mut row = 0;
    for part in &work.parts {
        for (position, &token) in (part.from..).zip(part.tokens.iter().chain(&part.drafts)) {
            to[words(Part::Slots).start + row] = part.slot;
            to[words(Part::Positions).start + row] = position;
            to[words(Part::Tokens).start + row] = token;
            row += 1;
        }
        to[words(Part::Last).start + row - 1] = part.slot;
    }
}

/// `DecodeMetaForkPod`.
fn fill_branches(to: &mut [u32], branched: Option<&Branched>) -> Result<()> {
    let Some(all) = branched else { return Ok(()) };
    check!(all.branches.len() <= BRANCHES, "{} branches", all.branches.len());
    to[..3].copy_from_slice(&[all.branches.len() as u32, all.slot, all.base]);
    to[3..3 + 2 * BRANCHES].fill(NONE);
    for (at, branch) in all.branches.iter().enumerate() {
        to[3 + at] = branch.slot;
        to[3 + BRANCHES + at] = branch.depth;
    }
    Ok(())
}

/// The row of a slot's position, if it is in this pass.
fn row_of(work: &Work, slot: u32, position: u32) -> Option<usize> {
    let at = work.parts.iter().position(|part| part.slot == slot)?;
    let first: usize = work.parts[..at].iter().map(|part| part.len()).sum();
    let offset = position.checked_sub(work.parts[at].from)? as usize;
    (offset < work.parts[at].len()).then_some(first + offset)
}

fn branch_of(branched: Option<&Branched>, slot: u32) -> Option<(&Branched, &Branch)> {
    branched.and_then(|all| all.branches.iter().find(|branch| branch.slot == slot).map(|branch| (all, branch)))
}

/// `fill_win_prev_small` and `fill_swa_win_prev_flat`. A branch also sees the drafts that it follows, in the rows of
/// the slot that it comes from.
fn fill_window(to: &mut [u32], work: &Work, branched: Option<&Branched>) {
    to.fill(NONE);
    let mut first = 0;
    for part in &work.parts {
        for (offset, position) in (0..part.len()).zip(part.from..) {
            let oldest = position.saturating_sub(WINDOW as u32 - 1);
            let window = &mut to[(first + offset) * WINDOW..][..WINDOW];
            for seen in oldest.max(part.from)..=position {
                window[(seen - oldest) as usize] = (first + (seen - part.from) as usize) as u32;
            }
            if let Some((all, branch)) = branch_of(branched, part.slot) {
                for seen in oldest.max(all.base)..position.min(all.base + branch.depth + 1) {
                    if let Some(row) = row_of(work, all.slot, seen) {
                        window[(seen - oldest) as usize] = row as u32;
                    }
                }
            }
        }
        first += part.len();
    }
}

/// `fill_comp_pairs`.
fn fill_pairs(to: &mut [u32], work: &Work, branched: Option<&Branched>, words: impl Fn(Part) -> Range<usize>) {
    let (first_of, waits) = (words(Part::First).start, words(Part::Waits).start);
    let mut row = 0;
    for part in &work.parts {
        for (offset, position) in (0..part.len()).zip(part.from..) {
            to[first_of + row] = NONE;
            to[waits + row] = u32::from(position % 2 == 0);
            if position % 2 == 1 {
                if offset > 0 {
                    to[first_of + row] = row as u32 - 1;
                    to[waits + row - 1] = 0;
                } else if let Some((all, branch)) = branch_of(branched, part.slot)
                    && position == all.base + branch.depth + 1
                    && let Some(first) = row_of(work, all.slot, position - 1)
                {
                    // The slot itself may go on another way, so its row still waits.
                    to[first_of + row] = first as u32;
                }
            }
            row += 1;
        }
    }
}

const SAMPLED: [Part; 3] = [Part::Seeds, Part::SampledAt, Part::Temperatures];

fn size_of_sample(part: Part) -> usize {
    if part == Part::Temperatures { 1 } else { 2 }
}

fn write_sample(part: Part, to: &mut [u32], position: u32, sample: &Sample) {
    match part {
        Part::Seeds => to.copy_from_slice(&[sample.seed as u32, (sample.seed >> 32) as u32]),
        Part::SampledAt => to.copy_from_slice(&[position, 0]),
        _ => to.copy_from_slice(&[sample.temperature]),
    }
}

fn fill_samples(
    to: &mut [u32], samples: impl Iterator<Item = (u32, Sample)>, words: impl Fn(Part) -> Range<usize>,
) {
    for (row, (position, sample)) in samples.enumerate() {
        for part in SAMPLED {
            let size = size_of_sample(part);
            write_sample(part, &mut to[words(part).start + row * size..][..size], position, &sample);
        }
    }
}

/// `pack_lctx_query_groups`. For each tile a count and the first row of each group, in bytes, and then the end.
fn fill_groups(to: &mut [u32], work: &Work) {
    let slots: Vec<u32> = work.parts.iter().flat_map(|part| std::iter::repeat_n(part.slot, part.len())).collect();
    let mut bytes = Vec::with_capacity(to.len() * 4);
    for tile in slots.chunks(TILE) {
        let mut firsts = Vec::new();
        for (row, slot) in tile.iter().enumerate() {
            let start = firsts.last().map_or(0, |&first| first as usize);
            if row == 0 || tile[row - 1] != *slot || row - start == GROUP {
                firsts.push(row as u8);
            }
        }
        let end = bytes.len() + GROUP_BYTES;
        bytes.push(firsts.len() as u8);
        bytes.extend(firsts);
        bytes.push(tile.len() as u8);
        bytes.resize(end, 0);
    }
    bytes.resize(to.len() * 4, 0);
    for (word, four) in to.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([four[0], four[1], four[2], four[3]]);
    }
}
