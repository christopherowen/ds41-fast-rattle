//! How slots start over, go back, and split. `reset_slot`, `truncate_slot`, `prepare_fork_slots`, `finish_fork_slots`,
//! the snapshots and the resumes of `src/runtime/21_kv_pool.cuh`, and `arm_prefix_resume` of `35_slot_state.cuh`.
//!
//! Which pages a slot has comes with the next pass, so nothing here has to share or clear tables, and pages are only
//! copied in `Slots::send`.

use crate::check;
use crate::device::Stream;
use crate::drafter;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::{HEAD_WIDTH, HIDDEN, LAYERS, PAGE, SOURCES, halves};
use crate::mover::Loaded;
use crate::orders::{Answer, Branch, Cut};
use crate::pass::{BRANCHES, Branched};
use crate::passes::pause;
use crate::slots::{CARRY, DRAFTED, HALVED, Known, RING, Slots, TABLE, TAP, TAPPED, UNSURE, UNSURE_PAIRS};
use crate::work::{LONGEST, SLOTS, Work};
use std::ops::Range;

/// The most tokens of the first branch. The others have one. `kMaxForkLen`.
pub const BRANCH: u32 = 3;
/// Only whole pages of all sources are read from another slot.
const SHARED: u32 = 2 * PAGE as u32;

/// Rows of the last pass that stay: their slot, the first one, the position of that, and how many.
pub type Stays = (u32, u32, u32, u32);

/// `Order::Cut`. `exec_worker_truncate_locked`.
pub fn cut(all: &mut Loaded, slots: &[Cut]) -> Result<Answer> {
    pause::give_up(all, slots.iter().map(|cut| cut.slot))?;
    slots.iter().try_for_each(|cut| drafter::forget(all, cut.slot, cut.length))?;
    let on = all.gpu.on();
    let stay = slots.iter().map(|cut| all.slots.cut(on, cut)).collect::<Result<Vec<_>>>()?;
    let stay: Vec<Stays> = stay.into_iter().filter(|&(.., count)| count > 0).collect();
    if !stay.is_empty() {
        drafter::take_rows(all, &stay)?;
    }
    Ok(Answer::Done)
}

/// `Order::Branch`. `exec_prepare_fork_locked`.
pub fn branch(all: &mut Loaded, slot: u32, base: u32, branches: Vec<Branch>) -> Result<Answer> {
    pause::check_whole(all, branches.iter().map(|branch| branch.slot).chain([slot]))?;
    all.slots.split(&all.gpu.stream, slot, base, branches)?;
    Ok(Answer::Done)
}

/// `Order::Join`. `exec_finish_fork_locked`.
pub fn join(all: &mut Loaded, slot: u32, winner: Option<u32>, kept: u32) -> Result<Answer> {
    let on = all.gpu.on();
    if let Some(stay) = all.slots.join(on, slot, winner, kept)? {
        drafter::take_rows(all, &stay)?;
    }
    Ok(Answer::Done)
}

/// `Order::Reset`. `reset_slot` and `reset_dspark_window_slot`.
pub fn reset(all: &mut Loaded, slots: &[u32]) -> Result<Answer> {
    pause::give_up(all, slots.iter().copied())?;
    slots.iter().try_for_each(|&slot| drafter::forget(all, slot, 0))?;
    slots.iter().try_for_each(|&slot| all.slots.reset(&all.gpu.stream, slot as usize))?;
    Ok(Answer::Done)
}

/// `Order::Replay`. `arm_prefix_resume`.
pub fn replay(all: &mut Loaded, slot: u32, from: u32, kept: u32) -> Result<Answer> {
    pause::check_whole(all, [slot])?;
    all.slots.replay(&all.gpu.stream, slot as usize, from, kept)?;
    Ok(Answer::Done)
}

/// Copies a slot's part of a buffer to another one's.
fn copy_part<T: crate::memory::Plain>(
    stream: &Stream, buffer: &mut Buffer<T>, size: usize, from: usize, to: usize,
) -> Result<()> {
    let (from, to) = stream.read_and_write(buffer, from * size..(from + 1) * size, to * size..(to + 1) * size)?;
    stream.copy(to, from)
}

impl Slots {
    /// Keeps what the drafts of a pass write over. It comes before `send`. A branch has nothing to go back to.
    /// `snapshot_slot_for_spec` and `snapshot_slots_for_spec_batch`.
    pub fn save(&mut self, on: On<'_>, work: &Work) -> Result<()> {
        let mut saved = Vec::new();
        for part in &work.parts {
            if part.drafts.is_empty() || self.branch(part.slot).is_some() {
                continue;
            }
            let (slot, rows) = (part.slot as usize, part.len());
            check!(slot < SLOTS, "there is no slot {slot}");
            check!(rows <= UNSURE, "slot {slot} has {rows} rows with drafts, and {UNSURE} can be taken back");
            let known = &mut self.known[slot];
            check!(known.unsure.is_none(), "nobody has said which of the last drafts of slot {slot} stay");
            known.unsure = Some(part.from..part.from + rows as u32);
            saved.push((slot, part.from, rows));
        }
        match saved[..] {
            [] => Ok(()),
            [(slot, from, rows)] => self.save_one(on, slot, from, rows),
            _ => self.save_some(on, &saved),
        }
    }

    fn save_one(&mut self, on: On<'_>, slot: usize, from: u32, rows: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.slots;
        program.snapshot_win_ring(
            stream,
            &*kernels.one(LAYERS * rows, 256, |shape| program.prepare_snapshot_win_ring(shape))?,
            &*stream.read(&self.ring, ..)?,
            &mut *stream.write(&mut self.unsure.ring, ..)?,
            slot as u32,
            from,
            rows as u32,
        )?;
        let unsure = &mut self.unsure;
        let (carry, at) = (slot * CARRY..(slot + 1) * CARRY, slot * HALVED..(slot + 1) * HALVED);
        stream.copy(stream.write(&mut unsure.carry, carry.clone())?, stream.read(&self.carry, carry.clone())?)?;
        stream.copy(stream.write(&mut unsure.carry_weight, carry.clone())?, stream.read(&self.carry_weight, carry)?)?;
        stream.copy(stream.write(&mut unsure.carry_at, at.clone())?, stream.read(&self.carry_at, at)?)?;
        self.note_pairs(stream, slot, from)
    }

    /// From `from` on the passes write down the first tokens of pairs. `rt_csa2_record_spec_even_kernel` does that.
    fn note_pairs(&mut self, stream: &Stream, slot: usize, from: u32) -> Result<()> {
        let unsure = &mut self.unsure;
        unsure.base_here.rewrite(stream, slot..slot + 1)?[0] = from as i32;
        stream.put(&mut unsure.base, slot, &unsure.base_here, slot..slot + 1)?;
        stream.fill(&mut unsure.pairs_at, pairs_of(slot), 0xFF)
    }

    /// The same for several slots, in one launch. It has blocks for all slots up to the last one that takes part.
    fn save_some(&mut self, on: On<'_>, saved: &[(usize, u32, usize)]) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let slots = saved.iter().map(|&(slot, ..)| slot + 1).max().unwrap_or(0);
        let unsure = &mut self.unsure;
        let mut starts = unsure.starts_here.rewrite(stream, ..2 * slots)?;
        starts.fill(u32::MAX);
        for &(slot, from, rows) in saved {
            (starts[slot], starts[slots + slot]) = (from, rows as u32);
        }
        drop(starts);
        stream.put(&mut unsure.starts, 0, &unsure.starts_here, ..2 * slots)?;
        let program = &kernels.core.slots;
        program.snapshot_slots(
            stream,
            &*kernels.two([LAYERS + 1, slots], [1024, 1], |shape| program.prepare_snapshot_slots(shape))?,
            &*stream.read(&unsure.starts, ..slots)?,
            &*stream.read(&unsure.starts, slots..2 * slots)?,
            &*stream.read(&self.ring, ..slots * RING)?.of()?,
            &*stream.read(&self.carry, ..slots * CARRY)?.of()?,
            &*stream.read(&self.carry_weight, ..slots * CARRY)?.of()?,
            &*stream.read(&self.carry_at, ..slots * HALVED)?.of()?,
            &mut *stream.write(&mut unsure.ring, ..slots * LAYERS * UNSURE * HEAD_WIDTH)?.of()?,
            &mut *stream.write(&mut unsure.carry, ..slots * CARRY)?.of()?,
            &mut *stream.write(&mut unsure.carry_weight, ..slots * CARRY)?.of()?,
            &mut *stream.write(&mut unsure.carry_at, ..slots * HALVED)?.of()?,
            &mut *stream.write(&mut unsure.base, ..slots)?.of()?,
            &mut *stream.write(&mut unsure.pairs_at, ..slots * HALVED * UNSURE_PAIRS)?.of()?,
            slots as u32,
        )?;
        Ok(())
    }

    /// Ends the check of a slot's drafts: some of its rows in the last pass stay, and those after them go.
    /// `commit_slot_tap_from_batch` and `truncate_slot`.
    pub fn cut(&mut self, on: On<'_>, cut: &Cut) -> Result<Stays> {
        let slot = cut.slot as usize;
        check!(slot < SLOTS, "there is no slot {slot}");
        let known = &self.known[slot];
        let (row, from, rows) = (known.row, known.from, cut.rows as usize);
        check!(rows <= known.rows, "{rows} rows of slot {slot} stay, and its last pass had {}", known.rows);
        check!(
            rows == 0 || from + cut.rows == cut.length,
            "slot {slot} goes back to {}, and {rows} rows stay from {from} on", cut.length
        );
        // Without drafts the last row stays, or none, and the pass itself keeps the state after the last row of a slot.
        check!(
            known.unsure.is_some() || rows == 0 || rows == known.rows,
            "{rows} rows of slot {slot} stay, and it had {} and no drafts", known.rows
        );
        if rows > 0 && known.unsure.is_some() {
            self.take_last(on.stream, slot, row + rows - 1)?;
        }
        self.go_back(on, slot, cut.length)?;
        self.faults.go_back(slot, cut.length);
        self.known[slot].rows = 0;
        Ok((cut.slot, row as u32, from, cut.rows))
    }

    /// The state after a row of the last pass becomes a slot's.
    fn take_last(&mut self, stream: &Stream, slot: usize, row: usize) -> Result<()> {
        check!(row < TAPPED, "the state after row {row} isn't kept");
        let part = |at: usize, size: usize| at * size..(at + 1) * size;
        stream.copy(
            stream.write(&mut self.taps, part(slot, TAP))?, stream.read(&self.pass_taps, part(row, TAP))?,
        )?;
        stream.copy(
            stream.write(&mut self.last, part(slot, HIDDEN))?, stream.read(&self.pass_last, part(row, HIDDEN))?,
        )
    }

    /// Takes back a slot's rows from `length` on. `truncate_slot`.
    fn go_back(&mut self, on: On<'_>, slot: usize, length: u32) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let known = &mut self.known[slot];
        check!(length <= known.length, "slot {slot} goes back to {length}, and has {} tokens", known.length);
        let (old, unsure) = (std::mem::replace(&mut known.length, length), known.unsure.take());
        known.lose(old - length);
        let program = &kernels.core.slots;
        if length < old {
            if let Some(saved) = unsure.as_ref().filter(|saved| saved.contains(&length)) {
                let rows = saved.end.min(old) - length;
                program.restore_win_ring(
                    stream,
                    &*kernels.one(LAYERS * rows as usize, 256, |shape| program.prepare_restore_win_ring(shape))?,
                    &*stream.read(&self.unsure.ring, ..)?,
                    &mut *stream.write(&mut self.ring, ..)?,
                    slot as u32,
                    saved.start,
                    length,
                    rows,
                )?;
            }
            // Without a first token at `length - 1` that it knows of, the slot has none.
            program.restore_carry(
                stream,
                &*kernels.one(HALVED, 256, |shape| program.prepare_restore_carry(shape))?,
                &*stream.read(&self.unsure.carry, ..)?.of()?,
                &*stream.read(&self.unsure.carry_weight, ..)?.of()?,
                &*stream.read(&self.unsure.carry_at, ..)?.of()?,
                &*stream.read(&self.unsure.pairs, ..)?.of()?,
                &*stream.read(&self.unsure.pairs_weight, ..)?.of()?,
                &*stream.read(&self.unsure.pairs_at, ..)?.of()?,
                &mut *stream.write(&mut self.carry, ..)?.of()?,
                &mut *stream.write(&mut self.carry_weight, ..)?.of()?,
                &mut *stream.write(&mut self.carry_at, ..)?.of()?,
                SLOTS as u32,
                slot as u32,
                length,
            )?;
        }
        if unsure.is_some() {
            stream.fill(&mut self.unsure.base, slot..slot + 1, 0xFF)?;
        }
        Ok(())
    }

    /// Gives slots the state of another one after so many of the drafts that come next. They read its window as it was
    /// before these, and the drafts from its rows in the pass. `prepare_fork_slots`.
    pub fn split(&mut self, stream: &Stream, slot: u32, base: u32, branches: Vec<Branch>) -> Result<()> {
        check!(self.branched.is_none(), "slot {slot} gets branches, and there are some already");
        check!((slot as usize) < SLOTS, "there is no slot {slot}");
        let length = self.known[slot as usize].length;
        check!(base == length, "slot {slot} gets branches at {base}, and has {length} tokens");
        check!((1..=BRANCHES).contains(&branches.len()), "slot {slot} gets {} branches", branches.len());
        for (at, one) in branches.iter().enumerate() {
            let taken = one.slot == slot || branches[..at].iter().any(|other| other.slot == one.slot);
            check!((one.slot as usize) < SLOTS && !taken, "a branch of slot {slot} gets slot {}", one.slot);
            let longest = if at == 0 { BRANCH } else { 1 };
            check!(
                one.depth < DRAFTED as u32 && (1..=longest).contains(&one.length)
                    && base < LONGEST - DRAFTED as u32 - BRANCH,
                "a branch of slot {slot} at {base} after {} drafts, with {} tokens", one.depth, one.length
            );
        }
        for one in &branches {
            // A slot that was to run a text again, and was cut to nothing before that, still has the positions to do so.
            // `stage` refuses that cut, so the engine can't leave one like that. ds41-fast looks only at the length.
            let known = &self.known[one.slot as usize];
            if known.length > 0 || known.again.is_some() {
                self.reset(stream, one.slot as usize)?;
            }
        }
        for one in &branches {
            let (to, from) = (one.slot as usize, base + one.depth + 1);
            self.copy_carry(stream, slot as usize, to)?;
            if one.length > 1 {
                // Only some of its tokens may stay, and the last one of these may be the first of a pair.
                self.note_pairs(stream, to, from)?;
            }
            self.known[to].length = from;
        }
        let mut reads = self.reads_other.rewrite(stream, ..)?;
        reads.copy_from_slice(&self.reads_itself.values(..)?);
        branches.iter().for_each(|one| reads[one.slot as usize] = slot as i32);
        drop(reads);
        stream.put(&mut self.reads, 0, &self.reads_other, ..)?;
        self.branched = Some(Branched { slot, base, branches });
        Ok(())
    }

    fn copy_carry(&mut self, stream: &Stream, from: usize, to: usize) -> Result<()> {
        copy_part(stream, &mut self.carry, CARRY, from, to)?;
        copy_part(stream, &mut self.carry_weight, CARRY, from, to)?;
        copy_part(stream, &mut self.carry_at, HALVED, from, to)
    }

    /// Ends the branches. The first `kept` tokens of the winner become the slot's own, after the drafts before them.
    /// Without a winner the slot stays as it is, and `cut` has to follow. `finish_fork_slots`.
    pub fn join(&mut self, on: On<'_>, slot: u32, winner: Option<u32>, kept: u32) -> Result<Option<[Stays; 2]>> {
        let stream = on.stream;
        let all = self.branched.take().filter(|all| all.slot == slot);
        let all = all.ok_or_else(|| Error::new(format!("slot {slot} has no branches")))?;
        let to = slot as usize;
        let mut stays = None;
        if let Some(winner) = winner {
            let one = all.branches.iter().find(|one| one.slot == winner);
            let one = one.ok_or_else(|| Error::new(format!("slot {winner} is no branch of slot {slot}")))?;
            let (from, own) = (all.base + one.depth + 1, &self.known[winner as usize]);
            check!(
                (1..=one.length).contains(&kept) && own.from == from && kept as usize <= own.rows,
                "{kept} tokens of slot {winner} stay from {from} on, and its last pass had {} from {}",
                own.rows, own.from
            );
            let (row, first) = (own.row as u32, &self.known[to]);
            let before = one.depth + 1;
            check!(first.from == all.base && before as usize <= first.rows, "slot {slot} has no row before {from}");
            stays = Some([(slot, first.row as u32, all.base, before), (slot, row, from, kept)]);
            self.go_back(on, to, from)?;
            self.faults.go_back(to, from);
            self.take_branch(on, one, to, from..from + kept)?;
        }
        for one in all.branches.iter().rev() {
            let old = one.slot as usize;
            stream.fill(&mut self.carry_at, old * HALVED..(old + 1) * HALVED, 0xFF)?;
            if one.length > 1 {
                stream.fill(&mut self.unsure.base, old..old + 1, 0xFF)?;
            }
            self.known[old] = Known { begun: self.known[old].begun + 1, ..Known::default() };
            self.faults.forget(old);
        }
        stream.put(&mut self.reads, 0, &self.reads_itself, ..)?;
        if let Some([_, (_, row, _, count)]) = stays {
            self.take_last(stream, to, (row + count) as usize - 1)?;
            self.known[to].rows = 0;
        }
        Ok(stays)
    }

    /// Copies the rows of a branch at these positions into the slot that it comes from.
    fn take_branch(&mut self, on: On<'_>, one: &Branch, to: usize, rows: Range<u32>) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.slots;
        let (from, count) = (one.slot as usize, rows.end - rows.start);
        program.commit_win_ring(
            stream,
            &*kernels.one(LAYERS, 256, |shape| program.prepare_commit_win_ring(shape))?,
            &mut *stream.write(&mut self.ring, ..)?,
            from as u32,
            to as u32,
            rows.start,
            count,
        )?;
        for (source, layer) in SOURCES.into_iter().enumerate() {
            let tokens = if halves(layer) { 2 } else { 1 };
            for entry in (rows.start / tokens) as usize..(rows.end / tokens) as usize {
                let page = entry / PAGE;
                // The engine gives the slot this page before the pass, though its own rows may not reach it.
                for slot in [from, to] {
                    let pages = self.known[slot].pages[source];
                    check!(page < pages, "a branch has an entry in page {page}, and slot {slot} has {pages} pages");
                }
                let table = |slot: usize| ((slot * SOURCES.len() + source) * TABLE + page) as u32;
                program.copy_entry(
                    stream,
                    &*kernels.one(1, 256, |shape| program.prepare_copy_entry(shape))?,
                    &*stream.read(&self.tables, ..)?.of()?,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.write(&mut self.entries, ..)?.of()?,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.write(&mut self.keys, ..)?.of()?,
                    table(from),
                    table(to),
                    (entry % PAGE) as u32,
                )?;
            }
        }
        if rows.end % 2 == 0 {
            stream.fill(&mut self.carry_at, to * HALVED..(to + 1) * HALVED, 0xFF)?;
        } else if count == one.length {
            self.copy_carry(stream, from, to)?;
        } else {
            program.commit_carry(
                stream,
                &*kernels.one(HALVED, 256, |shape| program.prepare_commit_carry(shape))?,
                &*stream.read(&self.unsure.pairs, ..)?.of()?,
                &*stream.read(&self.unsure.pairs_weight, ..)?.of()?,
                &*stream.read(&self.unsure.pairs_at, ..)?.of()?,
                &mut *stream.write(&mut self.carry, ..)?.of()?,
                &mut *stream.write(&mut self.carry_weight, ..)?.of()?,
                &mut *stream.write(&mut self.carry_at, ..)?.of()?,
                SLOTS as u32,
                from as u32,
                to as u32,
                rows.end - 1,
            )?;
        }
        // It has all tokens before its own ones too.
        let mut own = self.known[from].clone();
        own.lose(own.length - rows.end);
        (self.known[to].length, self.known[to].last) = (rows.end, own.last);
        Ok(())
    }

    /// A slot starts over. Its window and its tables stay as they are, since nobody reads them past a slot's length.
    /// `reset_slot`.
    pub fn reset(&mut self, stream: &Stream, slot: usize) -> Result<()> {
        check!(slot < SLOTS, "there is no slot {slot}");
        let branches = self.branched.as_ref().is_some_and(|all| all.slot as usize == slot);
        check!(!branches && self.branch(slot as u32).is_none(), "slot {slot} starts over, and still has a branch");
        self.known[slot] = Known { begun: self.known[slot].begun + 1, ..Known::default() };
        self.faults.forget(slot);
        let at = slot * HALVED..(slot + 1) * HALVED;
        stream.fill(&mut self.carry_at, at.clone(), 0xFF)?;
        stream.fill(&mut self.unsure.carry_at, at, 0xFF)?;
        stream.fill(&mut self.unsure.base, slot..slot + 1, 0xFF)?;
        stream.fill(&mut self.unsure.pairs_at, pairs_of(slot), 0xFF)
    }

    /// A slot that has started over gets the pages of the first `kept` tokens from another one, with its next pass. The
    /// tokens from `from` on run again, so that its window is as if all had. Their entries are there already, and the
    /// other slot may be reading them: see `hide`. Before its next pass somebody has to say in `learn` which tokens are
    /// before `from`. `arm_prefix_resume` and `arm_resume_redirect`.
    pub fn replay(&mut self, stream: &Stream, slot: usize, from: u32, kept: u32) -> Result<()> {
        self.is_whole(slot)?;
        let length = self.known[slot].length;
        check!(length == 0, "slot {slot} has {length} tokens, and gets those of another one");
        check!(
            0 < from && from < kept && kept < LONGEST && from.is_multiple_of(SHARED) && kept.is_multiple_of(SHARED),
            "slot {slot} runs again from {from} on, and has the entries up to {kept}"
        );
        // Whoever reads the window before it is full again finds zeros, and not another text.
        stream.fill(&mut self.ring, slot * RING..(slot + 1) * RING, 0)?;
        stream.fill(&mut self.carry, slot * CARRY..(slot + 1) * CARRY, 0)?;
        stream.fill(&mut self.carry_weight, slot * CARRY..(slot + 1) * CARRY, 0)?;
        stream.fill(&mut self.carry_at, slot * HALVED..(slot + 1) * HALVED, 0xFF)?;
        let known = &mut self.known[slot];
        (known.length, known.again) = (from, Some(from..kept));
        Ok(())
    }

    /// Before the entries of a source are written: takes the pages that another slot reads out of the tables of this
    /// pass. The kernel that writes entries leaves out rows without a page. `apply_resume_redirect`.
    pub fn hide(&mut self, stream: &Stream, source: usize) -> Result<()> {
        for pages in self.pages_of_others(source)? {
            stream.fill(&mut self.tables, pages, 0xFF)?;
        }
        Ok(())
    }

    /// Afterwards: puts them back, for those that read entries.
    pub fn show(&mut self, stream: &Stream, source: usize) -> Result<()> {
        for pages in self.pages_of_others(source)? {
            stream.put(&mut self.tables, pages.start, &self.tables_here, pages)?;
        }
        Ok(())
    }

    /// Where the tables of a source have pages that a slot of this pass runs again.
    fn pages_of_others(&self, source: usize) -> Result<Vec<Range<usize>>> {
        check!(source < SOURCES.len(), "there is no source {source}");
        let page = PAGE as u32 * if halves(SOURCES[source]) { 2 } else { 1 };
        let mut found = Vec::new();
        for &slot in &self.ran {
            let Some(again) = &self.known[slot].again else { continue };
            let (first, end) = ((again.start / page) as usize, (again.end / page) as usize);
            let pages = self.known[slot].pages[source];
            check!(end <= pages, "slot {slot} has the entries up to {}, and only {pages} pages", again.end);
            let start = (slot * SOURCES.len() + source) * TABLE;
            found.push(start + first..start + end);
        }
        Ok(found)
    }
}

/// The elements of `pairs_at` that a slot has.
fn pairs_of(slot: usize) -> Range<usize> {
    slot * HALVED * UNSURE_PAIRS..(slot + 1) * HALVED * UNSURE_PAIRS
}
