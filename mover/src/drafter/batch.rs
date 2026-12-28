//! What the CPU tells the GPU of a batch of drafts, and the words from which it can read them as they grow.
//! `src/runtime/32_dspark_draft.cuh:236`, and `DsparkCoalescedMetaSlab` of `include/ds41_dspark_fast_body.cuh`.

use super::window::Known;
use crate::check;
use crate::device::{Device, Stream};
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Buffer, Pinned, Words};
use crate::model::{VOCABULARY, WINDOW};
use crate::orders::Drafting;
use ds41_draft_body::setup;
use std::sync::atomic::Ordering;

/// The drafter makes at least so many guesses at once, even if fewer are asked for. `dspark_blk_effective_`.
pub const LEAST: usize = 5;
/// Or so many, if there are `MANY` slots and none asks for more. `kUnifyC16ShortBlk` and `kC16ShortBlkMinBatch`.
const SHORT: usize = 3;
const MANY: usize = 8;
/// And no slot may ask for more. `kMaxSpecK`.
pub const DEEPEST: usize = 16;
/// The rows that a batch of drafts can have. `kMaxVerifyRows`.
pub const ROWS: usize = 192;
/// The most slots in a batch.
const DRAFTS: usize = 64;
/// The token of a guess that isn't there yet. `kNoiseToken`.
const NOISE: i32 = 128799;
/// Where the words of the mailbox are: its number, which has two, the slots, the guesses for each, how many of them are
/// there, and the tokens, the second ones and the third ones.
const STEPS: usize = 4;
const TOKENS: usize = 16;
pub const MAIL: usize = 512;
/// The most slots whose tokens the mailbox has room for. `kMaxDraftBatch`.
const MAILED: usize = MAIL / DEEPEST;

const _: () = {
    use ds41_draft_body::choice::Mailbox;
    use std::mem::offset_of;
    assert!(offset_of!(Mailbox, steps) == 4 * STEPS && offset_of!(Mailbox, tokens) == 4 * TOKENS);
    assert!(size_of::<Mailbox>() == 4 * (TOKENS + 3 * MAIL));
};

/// How many slots have drafts, and how many guesses each needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub drafts: usize,
    pub depth: usize,
}

impl Shape {
    /// The guesses that the body makes for each slot. `resolve_dspark_body_blk`.
    pub fn length(self) -> usize {
        if self.drafts >= MANY && self.depth <= SHORT { SHORT } else { self.depth.max(LEAST) }
    }

    pub fn rows(self) -> usize {
        self.drafts * self.length()
    }

    /// The rows before the first layer: all guesses have the same token but for the first one of each slot.
    pub fn once(self) -> usize {
        self.drafts + 1
    }

    /// How many tokens after the second choice for the first guess are drafted as well. `ingraph_ycont`.
    pub fn after(self) -> usize {
        if self.drafts == 1 { (self.depth - 1).min(2) } else { 0 }
    }

    /// Same as `after`, returning `0` in linear-only mode (`allow_twins == false`) so single-stream
    /// linear drafting skips unused twin Markov scans (`best2_int8`) and halved `gather_small` payloads.
    pub fn after_for(self, allow_twins: bool) -> usize {
        if allow_twins { self.after() } else { 0 }
    }

    /// Whether the CPU can read each token as soon as it is there. `stream_mb_publish`.
    pub fn is_mailed(self) -> bool {
        self.drafts <= MAILED
    }
}

/// The batch on the GPU, one array for each of its fields.
pub struct Batch {
    /// `h_dspark_meta_slab` and `d_dspark_meta_slab`.
    here: Pinned<setup::Batch>,
    there: Buffer<setup::Batch>,
    /// Of each slot: which one, the place of its first row in its window, and `pack_window`. `d_dspark_slot_ids`,
    /// `d_dspark_win_start` and `d_dspark_win_count`.
    pub slots: Buffer<i32>,
    pub firsts: Buffer<i32>,
    pub spans: Buffer<i32>,
    /// Of each guess: the token before it, if anybody knows it, and its position. The body doesn't need the tokens,
    /// which are in `tokens_once` too. `d_token_ids`, `d_positions` and `d_dspark_dedup_ids`.
    tokens: Buffer<i32>,
    pub positions: Buffer<i32>,
    pub tokens_once: Buffer<i32>,
    /// How each slot chooses its tokens. With one slot there are two places, for the second choice too.
    /// `d_sample_seeds`, `d_sample_pos`, `d_sample_temps` and `d_sample_top_ps`.
    pub seeds: Buffer<u64>,
    pub steps: Buffer<u64>,
    pub temperatures: Buffer<f32>,
    pub most_likely: Buffer<f32>,
    /// The last token of each slot, and then of its draft. `d_dspark_prev_toks`.
    pub last_tokens: Buffer<i32>,
    /// `h_dspark_prev`.
    first: Pinned<i32>,
    /// `h_dspark_stream_mb`.
    pub mail: Words,
    number: u64,
}

impl Batch {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            here: device.pinned("h_dspark_meta_slab", 1)?,
            there: device.zeros("d_dspark_meta_slab", 1)?,
            slots: device.zeros("d_dspark_slot_ids", DRAFTS)?,
            firsts: device.zeros("d_dspark_win_start", DRAFTS)?,
            spans: device.zeros("d_dspark_win_count", DRAFTS)?,
            tokens: device.zeros("d_token_ids", ROWS)?,
            positions: device.zeros("d_positions", ROWS)?,
            tokens_once: device.zeros("d_dspark_dedup_ids", DRAFTS + 1)?,
            seeds: device.zeros("d_sample_seeds", DRAFTS)?,
            steps: device.zeros("d_sample_pos", DRAFTS)?,
            temperatures: device.zeros("d_sample_temps", DRAFTS)?,
            most_likely: device.zeros("d_sample_top_ps", DRAFTS)?,
            last_tokens: device.zeros("d_dspark_prev_toks", DRAFTS)?,
            first: device.pinned("h_dspark_prev", DRAFTS)?,
            mail: device.words("h_dspark_stream_mb", TOKENS + 3 * MAIL)?,
            number: 0,
        })
    }

    /// Writes down what the slots draft. The GPU has it after `send`.
    pub fn fill(&mut self, on: &Stream, shape: Shape, slots: &[(Drafting, Known)]) -> Result<()> {
        check!(slots.len() == shape.drafts, "{} slots for a batch of {}", slots.len(), shape.drafts);
        write(&mut self.here.rewrite(on, ..)?[0], shape, slots)?;
        if !shape.is_mailed() {
            return Ok(());
        }
        // `arm_host`. Whoever reads the mailbox looks at the steps last.
        self.number += 1;
        let words = [self.number as u32, (self.number >> 32) as u32, shape.drafts as u32, shape.depth as u32];
        for (to, word) in self.mail.iter().zip(words) {
            to.store(word, Ordering::Relaxed);
        }
        self.mail[STEPS].store(0, Ordering::Release);
        Ok(())
    }

    /// Mirror tokens_once exactly, including the one shared noise token.
    pub(super) fn embedding_ids(&self, ids: &mut [u32]) -> Result<()> {
        let here = self.here.values(..)?;
        check!(ids.len() <= here[0].tokens_once.len(), "missing draft embedding IDs");
        for (out, &token) in ids.iter_mut().zip(&here[0].tokens_once) {
            *out = token as u32;
        }
        Ok(())
    }

    /// Puts another token in front of the guesses of the first slot.
    pub fn begin_with(&mut self, on: &Stream, token: u32) -> Result<()> {
        self.first.rewrite(on, ..1)?[0] = token as i32;
        on.put(&mut self.last_tokens, 0, &self.first, ..1)
    }

    /// Copies the batch to the GPU, and takes it apart there. `dspark_unpack_meta_slab_kernel`.
    pub fn send(&mut self, on: On<'_>, shape: Shape) -> Result<()> {
        let On { kernels, stream, .. } = on;
        stream.put(&mut self.there, 0, &self.here, ..)?;
        let (drafts, rows) = (shape.drafts, shape.rows());
        let program = &kernels.draft_body.setup;
        program.unpack_batch(
            stream,
            &*kernels.one(1, 256, |shape| program.prepare_unpack_batch(shape))?,
            &*stream.read(&self.there, ..)?,
            &mut *stream.write(&mut self.slots, ..drafts)?,
            &mut *stream.write(&mut self.firsts, ..drafts)?,
            &mut *stream.write(&mut self.spans, ..drafts)?,
            &mut *stream.write(&mut self.tokens, ..rows)?,
            &mut *stream.write(&mut self.positions, ..rows)?,
            &mut *stream.write(&mut self.tokens_once, ..shape.once())?,
            &mut *stream.write(&mut self.seeds, ..drafts)?,
            &mut *stream.write(&mut self.temperatures, ..drafts)?,
            &mut *stream.write(&mut self.steps, ..drafts)?,
            &mut *stream.write(&mut self.most_likely, ..drafts)?,
            &mut *stream.write(&mut self.last_tokens, ..drafts)?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
        )?;
        Ok(())
    }

    /// Where the kernels put the tokens for the CPU, the second ones, the third ones, and how many steps there are.
    pub fn parts_of_mail(&self) -> [std::ops::Range<usize>; 4] {
        let [first, second, third] = [0, 1, 2].map(|part| TOKENS + part * MAIL..TOKENS + (part + 1) * MAIL);
        [first, second, third, STEPS..STEPS + 1]
    }
}

/// `draft_dspark_block`, up to the copy to the GPU.
fn write(to: &mut setup::Batch, shape: Shape, slots: &[(Drafting, Known)]) -> Result<()> {
    let (depth, length) = (shape.depth, shape.length());
    for (at, (slot, known)) in slots.iter().enumerate() {
        let position = slot.position;
        check!((slot.token as usize) < VOCABULARY, "there is no token {}", slot.token);
        check!(0 < position && position <= i32::MAX as u32 - length as u32, "a draft at position {position}");
        check!(1 <= slot.depth && slot.depth as usize <= depth, "{} drafts of {depth}", slot.depth);
        // The window has to end where the draft begins, or it has nothing but the row before. If it has all rows that
        // it can have, their order doesn't matter.
        let all = position.min(WINDOW as u32);
        let count = known.count.clamp(1, all);
        let own = if shape.drafts > 1 && depth > LEAST { slot.depth as usize } else { 0 };
        to.slots[at] = slot.slot as i32;
        to.firsts[at] = if count == all { 0 } else { ((position - count) % WINDOW as u32) as i32 };
        to.counts[at] = pack_window(count as usize, length, own);
        to.last_tokens[at] = slot.token as i32;
        to.tokens_once[at] = slot.token as i32;
        to.seeds[at] = slot.sample.seed;
        to.steps[at] = position as u64;
        to.temperatures[at] = f32::from_bits(slot.sample.temperature);
        // Rank 0 looks at a request's `top_p`, and the drafter knows of none.
        to.most_likely[at] = 1.0;
        for guess in 0..length {
            to.tokens[at * length + guess] = if guess == 0 { slot.token as i32 } else { NOISE };
            to.positions[at * length + guess] = position as i32 + guess as i32;
        }
    }
    to.tokens_once[slots.len()] = NOISE;
    Ok(())
}

/// How many rows of its window a slot sees, how many of its guesses, if not all, and whether the first five don't see
/// the later ones, so that they are the same for any depth. `pack_dspark_window`.
fn pack_window(count: usize, length: usize, own: usize) -> i32 {
    let extent = own.max(LEAST);
    let some = if own > 0 && extent < length { extent << 8 } else { 0 };
    (count | some | if length > LEAST { 1 << 16 } else { 0 }) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::Sample;

    fn batch() -> Box<setup::Batch> {
        Box::new(setup::Batch {
            slots: [-7; 64],
            firsts: [-7; 64],
            counts: [-7; 64],
            tokens: [-7; 256],
            positions: [-7; 256],
            tokens_once: [-7; 65],
            last_tokens: [-7; 64],
            temperatures: [0.0; 64],
            most_likely: [0.0; 64],
            gap: 0,
            seeds: [0; 64],
            steps: [0; 64],
            commit_rows: [0; 128],
            commit_slots: [0; 128],
            commit_positions: [0; 128],
            rest: [0; 14],
        })
    }

    fn drafting(slot: u32, token: u32, position: u32, depth: u32) -> Drafting {
        let sample = Sample { seed: 1 << 40, temperature: 0.5f32.to_bits() };
        Drafting { slot, token, position, depth, sample }
    }

    fn known(end: u32, count: u32) -> Known {
        Known { end, count, ..Known::default() }
    }

    #[test]
    fn the_mailbox_has_room_for_32_slots() {
        assert_eq!(MAILED, 32);
        assert!(Shape { drafts: 32, depth: 7 }.is_mailed());
        assert!(!Shape { drafts: 33, depth: 1 }.is_mailed());
    }

    #[test]
    fn a_batch_has_a_row_for_each_guess() {
        let (mut it, shape) = (batch(), Shape { drafts: 2, depth: 3 });
        let slots = [(drafting(9, 11, 300, 3), known(300, 20)), (drafting(4, 12, 40, 1), known(40, 40))];
        write(&mut it, shape, &slots).unwrap();
        assert_eq!((shape.length(), shape.rows(), shape.once(), shape.after()), (5, 10, 3, 0));
        assert_eq!(it.slots[..3], [9, 4, -7]);
        assert_eq!(it.firsts[..3], [280 % 128, 0, -7]);
        assert_eq!(it.counts[..3], [20, 40, -7]);
        assert_eq!(it.tokens_once[..4], [11, 12, NOISE, -7]);
        assert_eq!(it.last_tokens[..3], [11, 12, -7]);
        assert_eq!(it.tokens[..11], [11, NOISE, NOISE, NOISE, NOISE, 12, NOISE, NOISE, NOISE, NOISE, -7]);
        assert_eq!(it.positions[..11], [300, 301, 302, 303, 304, 40, 41, 42, 43, 44, -7]);
        assert_eq!((it.steps[..2].to_vec(), it.seeds[1]), (vec![300, 40], 1 << 40));
        assert_eq!((it.temperatures[1], it.most_likely[1]), (0.5, 1.0));
    }

    #[test]
    fn many_slots_with_few_guesses_have_short_blocks() {
        let length = |drafts, depth| Shape { drafts, depth }.length();
        assert_eq!([length(7, 3), length(8, 1), length(8, 3), length(64, 3), length(8, 4)], [5, 3, 3, 3, 5]);
        assert_eq!([length(1, 7), length(32, 7)], [7, 7]);
        assert!(Shape { drafts: DRAFTS, depth: SHORT }.rows() <= ROWS);
    }

    #[test]
    fn a_window_may_be_full_or_almost_empty() {
        let (mut it, shape) = (batch(), Shape { drafts: 1, depth: 7 });
        let cases = [(300, 128, 0, 128), (300, 0, 299 % 128, 1), (1, 1, 0, 1), (90, 127, 0, 90)];
        for (position, count, first, seen) in cases {
            write(&mut it, shape, &[(drafting(0, 1, position, 7), known(position, count))]).unwrap();
            assert_eq!((it.firsts[0], it.counts[0]), (first, seen | 1 << 16), "{count} rows before {position}");
        }
        for (token, position, depth) in [(VOCABULARY as u32, 9, 7), (1, 0, 7), (1, 9, 8), (1, 9, 0)] {
            let wrong = drafting(0, token, position, depth);
            assert!(write(&mut it, shape, &[(wrong, known(9, 9))]).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn a_slot_with_fewer_guesses_sees_no_more() {
        assert_eq!(pack_window(100, 5, 0), 100);
        assert_eq!(pack_window(100, 7, 0), 100 | 1 << 16);
        assert_eq!(pack_window(100, 7, 7), 100 | 1 << 16);
        assert_eq!(pack_window(100, 7, 6), 100 | 6 << 8 | 1 << 16);
        assert_eq!(pack_window(100, 7, 2), 100 | 5 << 8 | 1 << 16);
    }

    #[test]
    fn one_slot_drafts_after_its_second_choice() {
        let after = |drafts, depth| Shape { drafts, depth }.after();
        assert_eq!([after(1, 1), after(1, 2), after(1, 3), after(1, 7), after(2, 7)], [0, 1, 2, 2, 0]);
    }
}
