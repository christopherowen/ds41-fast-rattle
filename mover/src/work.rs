//! The work of a pass, as rank 0 tells it to all ranks. `share/src/lib.rt` has the same message, and its proofs.
//!
//! The words are `kind, from, to`, the counts of copies and parts, then two for each copy, and then the parts. A part
//! has `slot, from`, its tokens, its drafts, and four tables. A table is how many entries of the last one stay, and a
//! list of those that come after them. So the reader has to know the tables that each slot had in its last pass.

use crate::check;
use crate::error::Result;
use crate::model::{LAYERS, VOCABULARY};
use crate::words::{Reader, count, put_list};

/// Requests that run at the same time. `kMaxSlots`.
pub const SLOTS: usize = 64;
/// The most tokens of one slot.
pub const LONGEST: u32 = 1 << 20;

/// What a pass is for. `Work::kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Chunks of prompts that go on. Nothing comes out. `skip_lm_head`.
    Prompt = 0,
    /// The last chunks of prompts, or those of which some are the last. A token for each part. `lm_head_last_row_only`
    /// and `lm_head_slice_tails_only`.
    PromptEnd = 1,
    /// Tokens and drafts of slots that write. A token for each row.
    Decode = 2,
}

/// What one slot runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub slot: u32,
    /// How many tokens the slot has already.
    pub from: u32,
    pub tokens: Vec<u32>,
    /// Drafts that nobody has checked.
    pub drafts: Vec<u32>,
    /// The pages of the slot's four tables, one for each source of compressed entries.
    pub tables: [Vec<u32>; 4],
    /// How many pages at the front of each table were there in the slot's last pass too.
    pub same: [u32; 4],
}

impl Rows {
    pub fn len(&self) -> usize {
        self.tokens.len() + self.drafts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copied {
    pub from: u32,
    pub to: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    /// The pages to copy before anything runs, in this order.
    pub copies: Vec<Copied>,
    pub kind: u32,
    /// The first layer that runs.
    pub from: u32,
    /// The layer before which it stops.
    pub to: u32,
    pub parts: Vec<Rows>,
}

impl Work {
    pub fn kind(&self) -> Result<Kind> {
        for kind in [Kind::Prompt, Kind::PromptEnd, Kind::Decode] {
            if kind as u32 == self.kind {
                return Ok(kind);
            }
        }
        Err(crate::error::Error::new(format!("there are no passes of kind {}", self.kind)))
    }

    pub fn rows(&self) -> usize {
        self.parts.iter().map(Rows::len).sum()
    }

    /// Whether a rank can run this with so many pages, and at most `most` rows.
    fn check(&self, pages: u32, most: usize) -> Result<()> {
        self.kind()?;
        check!(self.from < self.to && self.to as usize <= LAYERS, "a pass from layer {} to {}", self.from, self.to);
        let rows = self.rows();
        check!(!self.parts.is_empty() && rows <= most, "a pass of {} parts with {rows} rows", self.parts.len());
        for copy in &self.copies {
            let (from, to) = (copy.from, copy.to);
            check!(from < pages && to < pages && from != to, "a copy of page {from} to {to}");
        }
        let mut seen = [false; SLOTS];
        for part in &self.parts {
            let slot = part.slot;
            check!((slot as usize) < SLOTS && !std::mem::replace(&mut seen[slot as usize], true), "slot {slot} twice");
            check!(!part.tokens.is_empty(), "slot {slot} has nothing to run");
            check!(part.from as usize + part.len() <= LONGEST as usize, "slot {slot} gets too long");
            check!(
                part.tokens.iter().chain(&part.drafts).all(|&token| (token as usize) < VOCABULARY),
                "slot {slot} has a token that isn't one"
            );
            let mut all = part.tables.iter().flatten();
            check!(all.all(|&page| page < pages), "slot {slot} has a page that isn't one");
        }
        Ok(())
    }
}

/// The page tables of each slot, as they were in its last pass.
pub struct Tables {
    lists: Vec<[Vec<u32>; 4]>,
    /// How many pages there are.
    pages: u32,
    /// The most rows of a pass.
    most: usize,
}

impl Tables {
    pub fn new(pages: u32, most: usize) -> Self {
        Self { lists: vec![Default::default(); SLOTS], pages, most }
    }

    pub fn of(&self, slot: usize) -> &[Vec<u32>; 4] {
        &self.lists[slot]
    }

    /// The work that a message has. It fails if no rank 0 with these tables writes such a message, or if there is no
    /// such work. Afterwards these are the tables of this pass.
    pub fn follow(&mut self, words: &[u32]) -> Result<Work> {
        let work = self.read(words);
        check!(
            work.parts.iter().all(|part| (part.slot as usize) < SLOTS) && self.write(&work) == words,
            "a message about a pass that nobody writes"
        );
        work.check(self.pages, self.most)?;
        for part in &work.parts {
            self.lists[part.slot as usize] = part.tables.clone();
        }
        Ok(work)
    }

    /// The message that has this work. The mover needs it only to check what it read.
    pub fn write(&self, work: &Work) -> Vec<u32> {
        let mut to = vec![work.kind, work.from, work.to, count(work.copies.len()), count(work.parts.len())];
        to.extend(work.copies.iter().flat_map(|copy| [copy.from, copy.to]));
        for part in &work.parts {
            to.extend([part.slot, part.from]);
            put_list(&mut to, &part.tokens);
            put_list(&mut to, &part.drafts);
            for (old, new) in self.lists[part.slot as usize].iter().zip(&part.tables) {
                let same = old.iter().zip(new).take_while(|(old, new)| old == new).count();
                to.push(count(same));
                put_list(&mut to, &new[same..]);
            }
        }
        to
    }

    fn read(&self, words: &[u32]) -> Work {
        let mut from = Reader::new(words);
        let [kind, first, last, copies, parts] = from.words();
        let copies = (0..copies.min(count(words.len()))).map(|_| Copied { from: from.word(), to: from.word() });
        let copies = copies.collect();
        let parts = (0..parts.min(count(words.len()))).map(|_| {
            let [slot, start] = from.words();
            let (tokens, drafts) = (from.list(), from.list());
            let old = self.lists.get(slot as usize);
            let mut same = [0; 4];
            let tables = std::array::from_fn(|source| {
                same[source] = from.word();
                let old = old.map_or(&[][..], |old| &old[source]);
                let mut table = old[..old.len().min(same[source] as usize)].to_vec();
                table.extend(from.list());
                table
            });
            Rows { slot, from: start, tokens, drafts, tables, same }
        });
        Work { copies, kind, from: first, to: last, parts: parts.collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some() -> Work {
        let part = |slot, from, tokens: &[u32], drafts: &[u32], pages: &[u32]| Rows {
            slot,
            from,
            tokens: tokens.to_vec(),
            drafts: drafts.to_vec(),
            tables: std::array::from_fn(|source| pages[source..].to_vec()),
            same: [0; 4],
        };
        Work {
            copies: vec![Copied { from: 3, to: 4 }],
            kind: Kind::Decode as u32,
            from: 0,
            to: 40,
            parts: vec![part(5, 100, &[7], &[8, 9], &[1, 2, 3, 4, 5]), part(63, 0, &[1, 2], &[], &[6, 7, 8, 9])],
        }
    }

    #[test]
    fn a_message_has_the_work_and_only_new_pages() {
        let (leader, mut other) = (Tables::new(10, 192), Tables::new(10, 192));
        let mut work = some();
        let first = leader.write(&work);
        assert_eq!(other.follow(&first), Ok(work.clone()));
        work.parts.truncate(1);
        work.parts[0].tables[0] = vec![1, 2, 9];
        let second = other.write(&work);
        assert_eq!(second, [2, 0, 40, 1, 1, 3, 4, 5, 100, 1, 7, 2, 8, 9, 2, 1, 9, 4, 0, 3, 0, 2, 0]);
        work.parts[0].same = [2, 4, 3, 2];
        assert_eq!(other.follow(&second), Ok(work));
        assert_eq!(other.of(5)[0], [1, 2, 9]);
    }

    #[test]
    fn any_other_words_are_refused() {
        let words = Tables::new(10, 192).write(&some());
        let accepts = |words: &[u32]| Tables::new(10, 192).follow(words).is_ok();
        assert!(accepts(&words));
        for end in 0..words.len() {
            assert!(!accepts(&words[..end]), "only {end} words");
        }
        let mut longer = words.clone();
        longer.push(0);
        assert!(!accepts(&longer));
        // Another word is another message or none, and it never makes the reader fail in another way.
        for at in 0..words.len() {
            for value in [0, 1, 2, 63, 64, 1 << 20, u32::MAX] {
                let mut other = words.clone();
                other[at] = value;
                let mut tables = Tables::new(10, 192);
                if let Ok(work) = tables.follow(&other) {
                    assert_eq!(Tables::new(10, 192).write(&work), other);
                }
            }
        }
    }

    #[test]
    fn work_that_nobody_can_run_is_refused() {
        let refused = |change: fn(&mut Work)| {
            let mut work = some();
            change(&mut work);
            let mut tables = Tables::new(10, 192);
            let words = tables.write(&work);
            tables.follow(&words).is_err() && tables.of(5)[0].is_empty()
        };
        assert!(!refused(|_| ()));
        assert!(refused(|work| work.kind = 3));
        assert!(refused(|work| work.to = 41));
        assert!(refused(|work| work.from = 40));
        assert!(refused(|work| work.parts.clear()));
        assert!(refused(|work| work.parts[1].slot = 5));
        assert!(refused(|work| work.parts[0].tokens.clear()));
        assert!(refused(|work| work.parts[0].tokens[0] = 129280));
        assert!(refused(|work| work.parts[0].drafts = vec![0; 192]));
        assert!(refused(|work| work.parts[0].from = 1 << 20));
        assert!(refused(|work| work.parts[0].tables[3][0] = 10));
        assert!(refused(|work| work.copies[0].to = 10));
        assert!(refused(|work| work.copies[0].to = 3));
    }
}
