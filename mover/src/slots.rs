//! What each slot has on the GPU: its last rows, the page tables of its compressed entries, and the pages themselves.
//! `Ds41KvPool::init`, `checkpoint_slot_state` and `restore_slot_state`.
//!
//! The engine decides which page goes where. Here is only the memory.

use crate::check;
use crate::device::{Device, Stream};
use crate::error::{During, Error, Result};
use crate::memory::{Buffer, Pinned};
use crate::model::{DRAFT_LAYERS, HEAD_WIDTH, HIDDEN, LAYERS, PAGE, SOURCES, TAPS, WINDOW};
use crate::pages::Pages;
use crate::pass::Branched;
use crate::work::{LONGEST, SLOTS, Work};
use std::collections::BTreeMap;

/// A compressed entry: 512 numbers in fp4 with their scales, and its key in the index. `kKvEntryBytes` and
/// `PackedIndexPage`.
const ENTRY_BYTES: usize = 288;
const KEY_BYTES: usize = 68;
/// Sources with an entry for each two tokens. The first of a pair waits in `carry`.
const HALVED: usize = SOURCES.len() - 1;
/// How many rows of drafts can be taken back. `kMaxSpecSnapRing` and `kMaxSpecEvenSlots`.
const UNSURE: usize = 9;
const UNSURE_PAIRS: usize = 8;
/// The entries of a table: the pages of the longest text. `max_pages_per_slot_`.
const TABLE: usize = LONGEST as usize / PAGE;

/// The elements that a slot has in `ring`, in a row of `carry`, in `taps`, and in each of `drafter`.
const RING: usize = LAYERS * WINDOW * HEAD_WIDTH;
const CARRY: usize = HALVED * HEAD_WIDTH;
const TAP: usize = TAPS * HIDDEN;
const DRAFTER: usize = WINDOW * HEAD_WIDTH;

pub struct Slots {
    pub pages: Pages,
    /// `d_comp_kv_fp4_pool` and `d_idx_k_packed_pool`.
    pub entries: Buffer<u8>,
    pub keys: Buffer<u8>,
    /// `d_page_tables`: four for each slot. -1 where there is no page.
    pub tables: Buffer<i32>,
    tables_here: Pinned<i32>,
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
    /// The row after the last layer, and those that the drafter reads. `d_slot_last_hidden` and `d_slot_taps`.
    pub last: Buffer<u16>,
    pub taps: Buffer<u16>,
    /// The last 128 tokens in each layer of the drafter. `d_dspark_win_kv`.
    pub drafter: Vec<Buffer<u16>>,
    /// The branches of a slot, while there are any.
    pub branched: Option<Branched>,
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
    pub pairs: Buffer<f32>,
    pub pairs_weight: Buffer<f32>,
    pub pairs_at: Buffer<i32>,
}

/// A checkpoint: what a slot has beside its pages. `SlotStateCheckpoint`.
struct Kept {
    length: u32,
    /// The slot's parts of `ring`, `last`, `taps` and `drafter`.
    rows: Pinned<u16>,
    /// Those of `carry` and `carry_weight`.
    carry: Pinned<f32>,
    carry_at: Pinned<i32>,
}

impl Slots {
    /// `pages` come and go by `slab` at a time. None of them is there yet.
    pub fn new(device: &Device, pages: usize, slab: usize) -> Result<Self> {
        let mut all = Pages::new(device, pages, slab)?;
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
            pairs: device.zeros("d_spec_even_ckv", SLOTS * UNSURE_PAIRS * CARRY)?,
            pairs_weight: device.zeros("d_spec_even_cscore", SLOTS * UNSURE_PAIRS * CARRY)?,
            pairs_at: device.unwritten("d_spec_even_pos", SLOTS * UNSURE_PAIRS * HALVED)?,
        };
        device.fill_now(&mut unsure.pairs_at, .., 0xFF)?;
        let mut reads = device.unwritten("d_slot_swa_src", SLOTS)?;
        device.put_now(&mut reads, 0, &std::array::from_fn::<i32, SLOTS, _>(|slot| slot as i32))?;
        let taps = device.zeros("d_slot_taps", SLOTS * TAP)?;
        let last = device.zeros("d_slot_last_hidden", SLOTS * HIDDEN)?;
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
            last,
            taps,
            drafter,
            branched: None,
            kept: BTreeMap::new(),
            free: Vec::new(),
        })
    }

    /// Makes the pages ready that a pass writes: copies those that another slot goes on reading, and then sends the
    /// new entries of the tables. The last pass must have ended. `cow_shared_tail_pages_` and
    /// `ensure_compressed_capacity`.
    pub fn send(&mut self, stream: &Stream, work: &Work) -> Result<()> {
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

    /// Copies what a slot has beside its pages into the host's memory, and waits for it. `checkpoint_slot_state`.
    pub fn keep(&mut self, stream: &Stream, slot: usize, length: u32, number: u32) -> Result<()> {
        check!(slot < SLOTS, "there is no slot {slot}");
        check!(!self.kept.contains_key(&number), "there is a checkpoint {number} already");
        let mut to = match self.free.pop() {
            Some(old) => old,
            None => Kept::new(stream.device())?,
        };
        to.length = length;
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
        let from = self.kept.get(&number).ok_or_else(|| Error::new(format!("there is no checkpoint {number}")))?;
        check!(from.length == length, "checkpoint {number} is after {} tokens, and not after {length}", from.length);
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
            rows: device.pinned("checkpoint_rows", RING + HIDDEN + TAP + DRAFT_LAYERS * DRAFTER)?,
            carry: device.pinned("checkpoint_carry", 2 * CARRY)?,
            carry_at: device.pinned("checkpoint_carry_at", HALVED)?,
        })
    }
}
