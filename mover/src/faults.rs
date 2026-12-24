//! What kernels say when they meet numbers that aren't any. A slot whose entries have one is bad from there on, and a
//! token that comes after it doesn't count. `FaultSink` of `include/ds41_router_guard.cuh`, and what
//! `src/runtime/29_decode_forward.cuh` does with it.
//!
//! Kernels write a pass's number, so that a slot which starts over has nothing to do with what was said before. They
//! only ever add something, on any stream, and graphs do too. The host reads the words after it has waited for a pass.

use crate::device::Device;
use crate::error::Result;
use crate::memory::{Read, Words};
use crate::work::SLOTS;
use cuda_device::atomic::SystemAtomicU32;
use std::ops::Range;
use std::sync::atomic::Ordering::{Acquire, Release};

/// For each slot the last pass that wrote a bad entry, the first position of one, and the last pass that doesn't count
/// any more. `slot_fault`, `slot_fault_pos` and `slot_cleared`.
const BAD: Range<usize> = 0..SLOTS;
const FROM: Range<usize> = SLOTS..2 * SLOTS;
const GOOD: Range<usize> = 2 * SLOTS..3 * SLOTS;
/// The number of the pass that runs, `current_fault_seq`. After it comes a row of the head whose scores were bad, and
/// one that couldn't choose six experts, each counted from 1. `head_row` and `router_row`.
const PASS: usize = 3 * SLOTS;
const HEAD: usize = PASS + 1;
const CHOICE: usize = PASS + 2;

pub struct Faults {
    words: Words,
    pass: u32,
    /// What was printed about each slot.
    told: [u32; SLOTS],
}

/// The words for kernels.
pub struct Told<'a> {
    pub bad: Read<'a, SystemAtomicU32>,
    pub from: Read<'a, SystemAtomicU32>,
    pub good: Read<'a, SystemAtomicU32>,
    pub pass: Read<'a, SystemAtomicU32>,
}

impl Faults {
    pub fn new(device: &Device) -> Result<Self> {
        let words = device.words("h_fault_sink", 3 * SLOTS + 3)?;
        words[FROM].iter().for_each(|word| word.store(u32::MAX, Release));
        Ok(Self { words, pass: 1, told: [0; SLOTS] })
    }

    pub fn read(&self) -> Result<Told<'_>> {
        let part = |range| self.words.read(range);
        Ok(Told { bad: part(BAD)?, from: part(FROM)?, good: part(GOOD)?, pass: part(PASS..PASS + 1)? })
    }

    /// The number of the pass that runs, for kernels that don't read it. `fault_seq_`.
    pub fn pass(&self) -> u32 {
        self.pass
    }

    /// The word of one slot, and the last pass that doesn't count for it.
    pub fn of(&self, slot: usize) -> Result<(Read<'_, SystemAtomicU32>, u32)> {
        Ok((self.words.read(BAD.start + slot..BAD.start + slot + 1)?, self.words[GOOD][slot].load(Acquire)))
    }

    /// Where the head says which row was bad, and where the choice of experts does.
    pub fn head(&self) -> Result<Read<'_, SystemAtomicU32>> {
        self.words.read(HEAD..HEAD + 1)
    }

    pub fn choice(&self) -> Result<Read<'_, SystemAtomicU32>> {
        self.words.read(CHOICE..CHOICE + 1)
    }

    /// A pass begins.
    pub fn begin(&mut self) {
        self.tell();
        self.pass += 1;
        self.words[PASS].store(self.pass, Release);
    }

    /// The first position of a slot from which on its entries are bad. `slot_state_faulted_at`.
    pub fn first(&self, slot: usize) -> Option<u32> {
        let of = |words: Range<usize>| self.words[words][slot].load(Acquire);
        (of(BAD) > of(GOOD)).then(|| of(FROM))
    }

    /// A slot starts over. `clear_slot_state_fault`.
    pub fn forget(&mut self, slot: usize) {
        self.tell();
        self.words[GOOD][slot].store(self.pass, Release);
        self.words[FROM][slot].store(u32::MAX, Release);
    }

    /// A slot has only so many tokens left. If all bad ones are gone, it is good again. `clear_rolled_back_slot_fault`.
    pub fn go_back(&mut self, slot: usize, length: u32) {
        if self.first(slot).is_some_and(|first| first >= length) {
            self.forget(slot);
        }
    }

    /// Prints what is new. The rest of a pass that still runs comes next time. `log_new_faults`.
    fn tell(&mut self) {
        for (slot, told) in self.told.iter_mut().enumerate() {
            let pass = self.words[BAD][slot].load(Acquire);
            if pass != std::mem::replace(told, pass) {
                eprintln!("mover: pass {pass} wrote entries of slot {slot} that have a NaN or an infinity");
            }
        }
        for (word, what) in [(HEAD, "has scores that aren't numbers"), (CHOICE, "has fewer than six experts")] {
            if let Some(row) = self.words[word].swap(0, Acquire).checked_sub(1) {
                eprintln!("mover: row {row} of a pass {what}");
            }
        }
    }
}
