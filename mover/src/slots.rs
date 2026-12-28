//! What each slot has on the GPU: its last rows, the page tables of its compressed entries, and the pages themselves.
//! `Ds41KvPool::init`, `checkpoint_slot_state` and `restore_slot_state`. What changes a slot beside its passes is in
//! `branches.rs`.
//!
//! The engine decides which page goes where. Here is only the memory, and how far each slot has come.

use crate::check;
use crate::device::{Device, Stream};
use crate::engram::fours::{self, BEFORE, Four};
use crate::error::{During, Error, Result};
use crate::faults::Faults;
use crate::layers::attention::Certified;
use crate::memory::{Buffer, Pinned};
use crate::model::{DRAFT_LAYERS, HEAD_WIDTH, HIDDEN, LAYERS, PAGE, SOURCES, TAPS, WINDOW};
use crate::orders::Branch;
use crate::pages::{PATIENCE, Pages};
use crate::pass::{Branched, Drafts};
use crate::work::{Kind, LONGEST, Rows, SLOTS, Work};
use std::collections::BTreeMap;
use std::ops::Range;

/// A compressed entry: 512 numbers in fp4 with their scales, and its key in the index. `kKvEntryBytes` and
/// `PackedIndexPage`.
const ENTRY_BYTES: usize = 288;
const KEY_BYTES: usize = 68;
/// Sources with an entry for each two tokens. The first of a pair waits in `carry`.
pub const HALVED: usize = SOURCES.len() - 1;
/// How many rows can be taken back, the first of which is no draft. `kMaxSpecSnapRing` and `kMaxSpecEvenSlots`.
pub const UNSURE: usize = 16;
pub const UNSURE_PAIRS: usize = UNSURE / 2;
/// The most drafts from a drafter, or after which a branch can begin. `kMaxSpecK`.
pub const DRAFTED: usize = 8;
/// The entries of a table: the pages of the longest text. `max_pages_per_slot_`.
pub const TABLE: usize = LONGEST as usize / PAGE;
/// The most rows of a pass whose states after the last layer are kept. `dspark_max_tap_rows_`.
pub const TAPPED: usize = 2048;

/// The elements that a slot has in `ring`, in a row of `carry`, in `taps`, and in each of `drafter`.
pub const RING: usize = LAYERS * WINDOW * HEAD_WIDTH;
pub const CARRY: usize = HALVED * HEAD_WIDTH;
pub const TAP: usize = TAPS * HIDDEN;
const DRAFTER: usize = WINDOW * HEAD_WIDTH;

pub struct Slots {
    pub pages: Pages,
    /// `d_comp_kv_fp4_pool` and `d_idx_k_packed_pool`.
    pub entries: Buffer<u8>,
    pub keys: Buffer<u8>,
    /// `d_page_tables`: four for each slot. -1 where there is no page.
    pub tables: Buffer<i32>,
    pub(crate) tables_here: Pinned<i32>,
    /// The last 128 tokens in each layer, at their position modulo 128. `d_win_ring`.
    pub ring: Buffer<u16>,
    /// The first token of a pair, how it is weighed, and its position or -1. `d_carry_ckv`, `d_carry_cscore` and
    /// `d_carry_pos`.
    pub carry: Buffer<f32>,
    pub carry_weight: Buffer<f32>,
    pub carry_at: Buffer<i32>,
    pub unsure: Unsure,
    /// Which slot's `ring` a slot reads. `d_slot_swa_src`.
    pub reads: Buffer<i32>,
    /// What is in `reads` while no slot has branches, and what is in it while one has.
    pub(crate) reads_itself: Pinned<i32>,
    pub(crate) reads_other: Pinned<i32>,
    /// The row after the last layer, and those that the drafter reads. `d_slot_last_hidden` and `d_slot_taps`.
    pub last: Buffer<u16>,
    pub taps: Buffer<u16>,
    /// The same of each row of the last pass, for up to `TAPPED`. `d_batch_last_hidden` and `d_batch_taps`.
    pub pass_last: Buffer<u16>,
    pub pass_taps: Buffer<u16>,
    /// The last 128 of a prompt's pass for the drafter. `d_dspark_seed_taps`.
    pub tail_taps: Buffer<u16>,
    /// The last 128 tokens in each layer of the drafter. `d_dspark_win_kv`.
    pub drafter: Vec<Buffer<u16>>,
    /// What kernels said about the slots' entries.
    pub faults: Faults,
    /// Of which entries attention knows bounds that still hold.
    pub certified: Certified,
    /// The branches of a slot, while there are any.
    pub branched: Option<Branched>,
    pub(crate) known: Vec<Known>,
    /// The slots of the last pass, in its order.
    pub(crate) ran: Vec<usize>,
    /// What the rows of the pass look up in the Engram, for whoever runs it.
    pub fours: Vec<Four>,
    kept: BTreeMap<u32, Kept>,
    /// Checkpoints that are forgotten. Their memory is used again.
    free: Vec<Kept>,
}

/// What rows of drafts write over, until it is known which of them stay. `d_snap_*` and `d_spec_even_*`.
pub struct Unsure {
    pub ring: Buffer<u16>,
    pub carry: Buffer<f32>,
    pub carry_weight: Buffer<f32>,
    pub carry_at: Buffer<i32>,
    pub base: Buffer<i32>,
    pub(crate) base_here: Pinned<i32>,
    /// For a pass with drafts of several slots: where the drafts of each slot start, and then how many rows it has, or
    /// more than `UNSURE` if it isn't in the pass.
    pub(crate) starts: Buffer<u32>,
    pub(crate) starts_here: Pinned<u32>,
    pub pairs: Buffer<f32>,
    pub pairs_weight: Buffer<f32>,
    pub pairs_at: Buffer<i32>,
}

/// How far a slot has come.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Known {
    /// How many tokens it has. `slot_seq_len_`.
    pub length: u32,
    /// How often it started over. `slot_reset_epoch_`.
    pub begun: u64,
    /// The rows of its last pass: the row of the first one in that pass, its position, and how many there were.
    pub row: usize,
    pub from: u32,
    pub rows: usize,
    /// The positions of the rows that `Unsure` can take back. `slot_snap_base_pos_` and `slot_snap_k_`.
    pub unsure: Option<Range<u32>>,
    /// The positions that run again while another slot reads their entries, so nothing may write these. `rr_`.
    pub again: Option<Range<u32>>,
    /// How many pages each of its tables had in its last pass.
    pub pages: [usize; SOURCES.len()],
    /// The last of its tokens, up to `REMEMBERED`, or fewer if nobody has said what they are. The Engram needs those
    /// before a pass.
    pub last: Vec<u32>,
}

/// So many tokens are known after drafts are taken back too.
const REMEMBERED: usize = 32;
const _: () = assert!(REMEMBERED >= UNSURE + BEFORE);

impl Known {
    /// It gets more tokens, or its text ends with these.
    fn add(&mut self, tokens: &[u32]) {
        self.last.extend(&tokens[tokens.len().saturating_sub(REMEMBERED)..]);
        self.last.drain(..self.last.len().saturating_sub(REMEMBERED));
    }

    /// It loses its last tokens.
    pub fn lose(&mut self, count: u32) {
        self.last.truncate(self.last.len().saturating_sub(count as usize));
    }

    /// `Slots::learn`.
    fn learn(&mut self, from: u32, tokens: &[u32]) -> Result<Vec<Four>> {
        check!(from <= LONGEST && tokens.len() as u32 <= LONGEST - from, "they are longer than the longest text");
        let (length, first) = (self.length, self.length - self.last.len() as u32);
        // What is known right before them.
        let before = if (first..=length).contains(&from) { &self.last[..(from - first) as usize] } else { &[] };
        let ran = (length.saturating_sub(from) as usize).min(tokens.len());
        let fours = fours::fours(from, before, tokens).into_iter().skip(ran).flatten().collect();
        let old = &tokens[..ran];
        if from + ran as u32 == length {
            let both = ran.min(self.last.len());
            check!(old[ran - both..] == self.last[self.last.len() - both..], "it has others before {length}");
            if ran > both {
                self.last.clear();
                self.add(old);
            }
        }
        Ok(fours)
    }
}

/// A checkpoint: what a slot has beside its pages. `SlotStateCheckpoint`.
struct Kept {
    length: u32,
    last: Vec<u32>,
    /// The slot's parts of `ring`, `last`, `taps` and `drafter`.
    rows: Pinned<u16>,
    /// Those of `carry` and `carry_weight`.
    carry: Pinned<f32>,
    carry_at: Pinned<i32>,
}

impl Slots {
    /// Whether any slot has rows that may be taken back. `has_active_fork` and `has_any_spec_snapshot`.
    pub fn drafts(&self) -> Drafts {
        match self.branched {
            Some(_) => Drafts::Branches,
            None if self.known.iter().any(|slot| slot.unsure.is_some()) => Drafts::Yes,
            None => Drafts::No,
        }
    }

    /// `pages` come and go by `slab` at a time. None of them is there yet.
    pub fn new(device: &Device, pages: usize, slab: usize) -> Result<Self> {
        let mut all = Pages::new(device, pages, slab, PATIENCE)?;
        let entries = all.reserve("d_comp_kv_fp4_pool", PAGE * ENTRY_BYTES)?;
        let keys = all.reserve("d_idx_k_packed_pool", PAGE * KEY_BYTES)?;
        let none = |name: &str, len: usize| -> Result<Buffer<i32>> {
            let mut buffer = device.unwritten(name, len)?;
            device.fill_now(&mut buffer, .., 0xFF)?;
            Ok(buffer)
        };
        let ring = device.zeros("d_win_ring", SLOTS * RING)?;
        let tables = none("d_page_tables", SLOTS * SOURCES.len() * TABLE)?;
        let tables_here = device.pinned("h_page_tables", SLOTS * SOURCES.len() * TABLE)?;
        let carry = device.zeros("d_carry_ckv", SLOTS * CARRY)?;
        let carry_weight = device.zeros("d_carry_cscore", SLOTS * CARRY)?;
        let carry_at = none("d_carry_pos", SLOTS * HALVED)?;
        let mut unsure = Unsure {
            ring: device.zeros("d_snap_win_ring", SLOTS * LAYERS * UNSURE * HEAD_WIDTH)?,
            carry: device.zeros("d_snap_carry_ckv", SLOTS * CARRY)?,
            carry_weight: device.zeros("d_snap_carry_cscore", SLOTS * CARRY)?,
            carry_at: none("d_snap_carry_pos", SLOTS * HALVED)?,
            base: none("d_slot_snap_base", SLOTS)?,
            base_here: device.pinned("h_slot_snap_base", SLOTS)?,
            starts: device.zeros("d_snap_starts", 2 * SLOTS)?,
            starts_here: device.pinned("h_snap_starts", 2 * SLOTS)?,
            pairs: device.zeros("d_spec_even_ckv", SLOTS * UNSURE_PAIRS * CARRY)?,
            pairs_weight: device.zeros("d_spec_even_cscore", SLOTS * UNSURE_PAIRS * CARRY)?,
            pairs_at: device.unwritten("d_spec_even_pos", SLOTS * UNSURE_PAIRS * HALVED)?,
        };
        device.fill_now(&mut unsure.pairs_at, .., 0xFF)?;
        let mut reads = device.unwritten("d_slot_swa_src", SLOTS)?;
        let mut reads_itself = device.pinned("h_slot_swa_src", SLOTS)?;
        reads_itself.values_mut(..)?.iter_mut().zip(0..).for_each(|(from, slot)| *from = slot);
        device.put_now(&mut reads, 0, &reads_itself.values(..)?)?;
        let taps = device.zeros("d_slot_taps", SLOTS * TAP)?;
        let pass_taps = device.zeros("d_batch_taps", TAPPED * TAP)?;
        let last = device.zeros("d_slot_last_hidden", SLOTS * HIDDEN)?;
        let pass_last = device.zeros("d_batch_last_hidden", TAPPED * HIDDEN)?;
        let window = |layer| device.zeros(format!("d_dspark_win_kv[{layer}]"), SLOTS * DRAFTER);
        let drafter = (0..DRAFT_LAYERS).map(window).collect::<Result<_>>()?;
        device.settle()?;
        Ok(Self {
            pages: all,
            entries,
            keys,
            tables,
            tables_here,
            ring,
            carry,
            carry_weight,
            carry_at,
            unsure,
            reads,
            reads_itself,
            reads_other: device.pinned("h_slot_swa_src_forks", SLOTS)?,
            last,
            taps,
            pass_last,
            pass_taps,
            tail_taps: device.zeros("d_dspark_seed_taps", WINDOW * TAP)?,
            drafter,
            faults: Faults::new(device)?,
            certified: Certified::default(),
            branched: None,
            known: vec![Known::default(); SLOTS],
            ran: Vec::new(),
            fours: Vec::new(),
            kept: BTreeMap::new(),
            free: Vec::new(),
        })
    }

    /// How many tokens a slot has, with those of the pass that runs now.
    pub fn length(&self, slot: usize) -> u32 {
        self.known[slot].length
    }

    /// How often a slot started over. Whoever keeps something about a slot can tell by this whether it still holds.
    pub fn begun(&self, slot: usize) -> u64 {
        self.known[slot].begun
    }

    /// Makes the pages ready that a pass writes: copies those that another slot goes on reading, and then sends the
    /// new entries of the tables. The last pass must have ended. `cow_shared_tail_pages_` and
    /// `ensure_compressed_capacity`. From here on the slots have the rows of this pass, or if it stops between two
    /// layers, from the piece on that ends it.
    pub fn send(&mut self, stream: &Stream, work: &Work) -> Result<()> {
        self.faults.begin();
        if work.from == 0 {
            self.fours = self.looked_up(work)?;
        }
        self.ran.clear();
        // This pass writes over the rows of the one before it, so none of those can stay or go any more. ds41-fast
        // doesn't look at that: it always cuts right after a pass with drafts.
        self.known.iter_mut().for_each(|known| known.rows = 0);
        let decodes = work.kind()? == Kind::Decode;
        let mut row = 0;
        for part in &work.parts {
            let rows = part.from..part.from + part.len() as u32;
            let drafts = !part.drafts.is_empty() && self.branch(part.slot).is_none();
            let (slot, known) = (part.slot as usize, &mut self.known[part.slot as usize]);
            check!(part.from == known.length, "slot {slot} has {} tokens, and goes on at {}", known.length, part.from);
            self.certified.write(slot, part.from as usize);
            // `save` has to come before this, and `cut` or `join` after each pass with drafts.
            check!(
                known.unsure == drafts.then_some(rows),
                "slot {slot} can take back {:?}, and has {} drafts from {} on",
                known.unsure, part.drafts.len(), part.from
            );
            // The rows of prompts all stay, and `seed_prompts` gives them to the drafter.
            let rows = if decodes && work.to as usize == LAYERS { part.len() } else { 0 };
            (known.row, known.from, known.rows) = (row, part.from, rows);
            known.pages = part.tables.each_ref().map(Vec::len);
            known.again = known.again.take().filter(|again| part.from < again.end);
            if work.to as usize == LAYERS {
                known.length += part.len() as u32;
                known.add(&[&part.tokens[..], &part.drafts].concat());
            }
            row += part.len();
            self.ran.push(slot);
        }
        for copy in &work.copies {
            for page in [copy.from, copy.to] {
                check!(self.pages.has(page as usize), "page {page} is copied, and has no memory");
            }
            for (memory, bytes) in [(&mut self.entries, PAGE * ENTRY_BYTES), (&mut self.keys, PAGE * KEY_BYTES)] {
                let page = |page: u32| page as usize * bytes..(page as usize + 1) * bytes;
                let (from, to) = stream.read_and_write(memory, page(copy.from), page(copy.to))?;
                stream.copy(to, from)?;
            }
        }
        for source in 0..SOURCES.len() {
            for part in &work.parts {
                let (table, same) = (&part.tables[source], part.same[source] as usize);
                check!(table.len() <= TABLE, "a table of {} pages", table.len());
                let start = (part.slot as usize * SOURCES.len() + source) * TABLE;
                let new = start + same..start + table.len();
                for (to, &page) in self.tables_here.values_mut(new.clone())?.iter_mut().zip(&table[same..]) {
                    check!(self.pages.has(page as usize), "slot {} gets page {page}, which has no memory", part.slot);
                    *to = page as i32;
                }
                stream.put(&mut self.tables, new.start, &self.tables_here, new)?;
            }
        }
        Ok(())
    }

    /// What each row of a pass looks up. `snapshot_toks4`, which takes tokens that it doesn't know for missing ones.
    fn looked_up(&mut self, work: &Work) -> Result<Vec<Four>> {
        let tokens = |part: &Rows| [&part.tokens[..], &part.drafts].concat();
        let mut fours = Vec::with_capacity(work.rows());
        for part in &work.parts {
            check!((part.slot as usize) < SLOTS, "there is no slot {}", part.slot);
            if let (Some(all), Some(one)) = (&self.branched, self.branch(part.slot)) {
                // The tokens before a branch run in the same pass, unless it goes on.
                let whole = work.parts.iter().find(|part| part.slot == all.slot).map(tokens).unwrap_or_default();
                let (mut last, depth) = (self.known[all.slot as usize].last.clone(), one.depth as usize);
                last.extend(whole.get(..=depth).unwrap_or_default());
                let own = &mut self.known[part.slot as usize].last;
                if own.is_empty() {
                    *own = last;
                }
            }
            let before = &self.known[part.slot as usize].last;
            let found: Option<Vec<Four>> = fours::fours(part.from, before, &tokens(part)).into_iter().collect();
            fours.extend(found.ok_or_else(|| {
                Error(format!("slot {} goes on at {}, and nobody has said after which tokens", part.slot, part.from))
            })?);
        }
        Ok(fours)
    }

    /// Tokens of a slot from `from` on, some of which may have run already. Returns what those look up that haven't, as
    /// far as the tokens before them are known.
    pub fn learn(&mut self, slot: usize, from: u32, tokens: &[u32]) -> Result<Vec<Four>> {
        check!(slot < SLOTS, "there is no slot {slot}");
        self.known[slot].learn(from, tokens).during(format_args!("tokens of slot {slot}"))
    }

    /// Copies what a slot has beside its pages into the host's memory, and waits for it. `checkpoint_slot_state`.
    pub fn keep(&mut self, stream: &Stream, slot: usize, length: u32, number: u32) -> Result<()> {
        check!(slot < SLOTS, "there is no slot {slot}");
        let known = &self.known[slot];
        check!(length == known.length, "slot {slot} has {} tokens, and is kept with {length}", known.length);
        check!(!self.kept.contains_key(&number), "there is a checkpoint {number} already");
        let mut to = match self.free.pop() {
            Some(old) => old,
            None => Kept::new(stream.device())?,
        };
        (to.length, to.last) = (length, known.last.clone());
        let (mut at, from) = (0, &mut *self);
        stream.get(&mut to.rows, at, &from.ring, slot * RING..(slot + 1) * RING)?;
        at += RING;
        stream.get(&mut to.carry, 0, &from.carry, slot * CARRY..(slot + 1) * CARRY)?;
        stream.get(&mut to.carry, CARRY, &from.carry_weight, slot * CARRY..(slot + 1) * CARRY)?;
        stream.get(&mut to.carry_at, 0, &from.carry_at, slot * HALVED..(slot + 1) * HALVED)?;
        stream.get(&mut to.rows, at, &from.last, slot * HIDDEN..(slot + 1) * HIDDEN)?;
        at += HIDDEN;
        stream.get(&mut to.rows, at, &from.taps, slot * TAP..(slot + 1) * TAP)?;
        at += TAP;
        for window in &from.drafter {
            stream.get(&mut to.rows, at, window, slot * DRAFTER..(slot + 1) * DRAFTER)?;
            at += DRAFTER;
        }
        stream.finish().during("keep a slot")?;
        // Only now it has all bytes.
        self.kept.insert(number, to);
        Ok(())
    }

    /// Copies a checkpoint into a slot, and waits for it. `restore_slot_state`.
    pub fn restore(&mut self, stream: &Stream, slot: usize, length: u32, number: u32) -> Result<()> {
        check!(slot < SLOTS, "there is no slot {slot}");
        self.is_whole(slot)?;
        let from = self.kept.get(&number).ok_or_else(|| Error::new(format!("there is no checkpoint {number}")))?;
        check!(from.length == length, "checkpoint {number} is after {} tokens, and not after {length}", from.length);
        let begun = self.known[slot].begun + 1;
        self.known[slot] = Known { length, begun, last: from.last.clone(), ..Known::default() };
        let mut at = 0;
        let mut next = |len: usize| {
            at += len;
            at - len..at
        };
        stream.put(&mut self.ring, slot * RING, &from.rows, next(RING))?;
        stream.put(&mut self.carry, slot * CARRY, &from.carry, ..CARRY)?;
        stream.put(&mut self.carry_weight, slot * CARRY, &from.carry, CARRY..)?;
        stream.put(&mut self.carry_at, slot * HALVED, &from.carry_at, ..)?;
        stream.put(&mut self.last, slot * HIDDEN, &from.rows, next(HIDDEN))?;
        stream.put(&mut self.taps, slot * TAP, &from.rows, next(TAP))?;
        for window in &mut self.drafter {
            stream.put(window, slot * DRAFTER, &from.rows, next(DRAFTER))?;
        }
        stream.finish().during("restore a slot")
    }

    /// Fails while a slot has drafts of which nobody has said whether they stay, or takes part in branches.
    pub(crate) fn is_whole(&self, slot: usize) -> Result<()> {
        check!(slot < SLOTS, "there is no slot {slot}");
        check!(self.known[slot].unsure.is_none(), "nobody has said which drafts of slot {slot} stay");
        let has_some = self.branched.as_ref().is_some_and(|all| all.slot as usize == slot);
        check!(!has_some && self.branch(slot as u32).is_none(), "slot {slot} has branches, or is one");
        Ok(())
    }

    /// The branch that has this slot.
    pub(crate) fn branch(&self, slot: u32) -> Option<&Branch> {
        self.branched.as_ref()?.branches.iter().find(|branch| branch.slot == slot)
    }

    pub fn forget(&mut self, number: u32) -> Result<()> {
        let old = self.kept.remove(&number);
        self.free.push(old.ok_or_else(|| Error::new(format!("there is no checkpoint {number}")))?);
        Ok(())
    }
}

impl Kept {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            length: 0,
            last: Vec::new(),
            rows: device.pinned("checkpoint_rows", RING + HIDDEN + TAP + DRAFT_LAYERS * DRAFTER)?,
            carry: device.pinned("checkpoint_carry", 2 * CARRY)?,
            carry_at: device.pinned("checkpoint_carry_at", HALVED)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_remembers_its_last_tokens() {
        let mut slot = Known::default();
        slot.add(&(0..40).collect::<Vec<_>>());
        assert_eq!(slot.last, (8..40).collect::<Vec<_>>());
        slot.add(&[40, 41]);
        assert_eq!(slot.last, (10..42).collect::<Vec<_>>());
        slot.lose(8);
        assert_eq!(slot.last, (10..34).collect::<Vec<_>>());
        slot.lose(100);
        assert_eq!(slot.last, []);
    }

    #[test]
    fn a_slot_learns_what_is_before_its_next_token() {
        let known = |length, last: &[u32]| Known { length, last: last.to_vec(), ..Known::default() };
        // A new one starts with its first tokens, and knows no more by that.
        let mut slot = known(0, &[]);
        assert_eq!(slot.learn(0, &[7, 8]).unwrap(), [[7, 2, 2, 2], [8, 7, 2, 2]]);
        assert_eq!(slot.last, []);
        // One that got its pages from another has to hear at least three.
        let mut slot = known(256, &[]);
        assert_eq!(slot.learn(256, &[7, 8, 9, 10]).unwrap(), [[10, 9, 8, 7]]);
        assert_eq!(slot.last, []);
        assert_eq!(slot.learn(253, &[4, 5, 6, 7, 8]).unwrap(), [[7, 6, 5, 4], [8, 7, 6, 5]]);
        assert_eq!(slot.last, [4, 5, 6]);
        // It knows these now.
        assert_eq!(slot.learn(256, &[7]).unwrap(), [[7, 6, 5, 4]]);
        assert_eq!(slot.learn(255, &[6, 7]).unwrap(), [[7, 6, 5, 4]]);
        assert!(slot.learn(255, &[5, 7]).is_err());
        // More of what it knows, and tokens far behind and far ahead.
        assert_eq!(slot.learn(251, &[2, 3, 4, 5, 6]).unwrap(), [[0; 4]; 0]);
        assert_eq!(slot.last, [2, 3, 4, 5, 6]);
        assert_eq!(slot.learn(100, &[1, 1, 1]).unwrap(), [[0; 4]; 0]);
        assert_eq!(slot.learn(300, &[1, 1, 1, 9]).unwrap(), [[9, 1, 1, 1]]);
        assert_eq!(slot.last, [2, 3, 4, 5, 6]);
        assert!(slot.learn(LONGEST - 1, &[1, 1]).is_err());
        assert!(slot.learn(u32::MAX, &[1]).is_err());
    }
}
