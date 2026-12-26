//! The launches that several operations have in common: a kernel that puts bytes into the slab and rings the bell, and
//! one that waits for those of the other ranks.

use super::Cluster;
use super::ahead::Hints;
use super::slots::{What, Which};
use crate::device::Stream;
use crate::error::Result;
use crate::memory::Read;
use cuda_core::DeviceBuffer;
use ds41_common::Quad;
use ds41_ring::span::Word;
use ds41_ring::state::{Control, State};
use std::rc::Rc;

/// How often a kernel looks for bytes of another rank before it gives up, and for its turn to send.
pub const LOOKS: u32 = 40_000_000;
pub const LOOKS_FOR_ROOM: u32 = 20_000_000;

/// A launch of blocks in a row, `launch!(self, on, BLOCKS x THREADS, PROGRAM.prepare_NAME, NAME(ARGUMENTS))`.
macro_rules! launch {
    (
        $of:expr, $on:expr, $blocks:tt x $threads:tt, $program:ident.$prepare:ident,
        $kernel:ident($($given:expr),+ $(,)?)
    ) => {{
        let program = &$of.kernels.ring.$program;
        let ready = $of.kernels.one($blocks, $threads, |shape| program.$prepare(shape))?;
        program.$kernel($on, &*ready, $($given),+)?;
    }};
}
pub(super) use launch;

/// The slab and the state, for a launch.
pub struct Parts<'a> {
    pub control: Read<'a, Control>,
    pub state: Read<'a, State>,
    pub slab: Read<'a, Word<u8>>,
}

/// Blocks of 256 threads for so many pieces of work, and not more than `most`.
pub fn blocks(work: usize, most: usize) -> usize {
    work.div_ceil(256).clamp(1, most)
}

/// Blocks of 256 threads that move four numbers of 32 bits at a time: `ar_grid_blocks`.
pub fn for_words(words: usize, most: usize) -> usize {
    blocks(words.div_ceil(4), most)
}

/// The most blocks of a kernel that moves many bytes. Beside the main stream, others need the GPU too.
/// `w2_comm_blocks_`.
pub fn most_blocks(on: &Stream) -> usize {
    if is_main(on) { 48 } else { 8 }
}

pub fn is_main(on: &Stream) -> bool {
    on.name() == "stream"
}

/// What goes into the slab, and how it is cut for the threads.
pub enum Bytes<'a> {
    Floats(&'a DeviceBuffer<u32>),
    Halves(&'a DeviceBuffer<u16>),
    Bytes(&'a DeviceBuffer<u8>),
    /// Many bytes that lie well for it.
    Wide(&'a DeviceBuffer<Quad>),
}

impl Bytes<'_> {
    /// How many elements there are, and how many bytes each has.
    fn count(&self) -> (usize, u32) {
        match self {
            Self::Floats(from) => (from.len(), 4),
            Self::Halves(from) => (from.len(), 2),
            Self::Bytes(from) => (from.len(), 1),
            Self::Wide(from) => (from.num_bytes(), 1),
        }
    }
}

impl Cluster {
    /// The kernels that come now send something. Without this, nobody sees whether they may: see `slots`.
    pub(super) fn sends(&self, on: &Stream, op: u32, count: usize, width: u32, place: Option<usize>) -> Result<()> {
        let (watch, what) = (Rc::clone(&self.watch), What::new(op, count, width));
        on.uses(move |on| watch.note(on, |slots, order, stream| slots.sends(order, stream, what, place)))
    }

    /// The kernels that have just been launched take something. If `more` come that don't say so, they are on this
    /// stream too.
    pub(super) fn takes(&self, on: &Stream, which: Which, more: bool) -> Result<()> {
        let watch = Rc::clone(&self.watch);
        on.uses(move |on| watch.note(on, |slots, order, stream| slots.takes(order, stream, which, more)))
    }

    /// The kernels that come now fill the slot of an operation, so many after the next one.
    pub(super) fn fills(&self, on: &Stream, ahead: u64) -> Result<()> {
        let watch = Rc::clone(&self.watch);
        on.uses(move |on| watch.note(on, |slots, order, stream| slots.fills(order, stream, ahead)))
    }

    pub(super) fn parts(&self) -> Result<Parts<'_>> {
        Ok(Parts { control: self.memory.control()?, state: self.memory.state()?, slab: self.memory.slab()? })
    }

    /// Waits until the next slot is free: `ds41_ring_wait_send_credit_1thread_kernel`.
    pub(super) fn wait_for_room(&self, on: &Stream) -> Result<()> {
        let Parts { control, state, .. } = self.parts()?;
        launch!(self, on, 1 x 32, send.prepare_wait_for_credit, wait_for_credit(&control, &state, LOOKS_FOR_ROOM));
        Ok(())
    }

    /// Rings the bell for `count` elements of `width` bytes, after `sends` has said so. `reserved` is the number of a
    /// reservation, or negative.
    pub(super) fn ring(&self, on: &Stream, op: u32, count: usize, width: u32, flags: u32, reserved: i32) -> Result<()> {
        let Parts { control, state, .. } = self.parts()?;
        launch!(self, on, 1 x 1, send.prepare_signal,
            signal(&control, &state, op, count as u64, width, flags, reserved));
        Ok(())
    }

    /// Puts `bytes` into the next slot with so many blocks, once that is free, and rings its bell for `op`.
    pub(super) fn send(&self, on: &Stream, bytes: Bytes<'_>, blocks: usize, op: u32, flags: u32) -> Result<()> {
        let (count, width) = bytes.count();
        self.sends(on, op, count, width, None)?;
        self.wait_for_room(on)?;
        let Parts { state, slab, .. } = self.parts()?;
        match bytes {
            Bytes::Floats(from) => {
                launch!(self, on, blocks x 256, stage_floats.prepare_stage_floats, stage_floats(from, &slab, &state));
            }
            Bytes::Halves(from) => {
                launch!(self, on, blocks x 256, stage_bf16.prepare_stage_bf16, stage_bf16(from, &slab, &state));
            }
            Bytes::Bytes(from) => {
                launch!(self, on, blocks x 256, stage_bytes.prepare_stage_bytes, stage_bytes(from, &slab, &state));
            }
            Bytes::Wide(from) => {
                launch!(self, on, blocks x 256, send_wide.prepare_stage_bytes_wide,
                    stage_bytes_wide(from, &slab, &state));
            }
        }
        self.ring(on, op, count, width, flags, -1)
    }

    /// Waits until each other rank has sent `bytes` bytes, in the last operation or `lag` before it.
    /// `ds41_ring_wait_peer_flags_1thread_kernel`.
    pub(super) fn wait_for_bytes(&self, on: &Stream, bytes: usize, lag: u64, hints: &Hints) -> Result<()> {
        let (Parts { control, state, .. }, bytes) = (self.parts()?, bytes as u64);
        if !hints.any() {
            launch!(self, on, 1 x 32, wait.prepare_wait_for_peers, wait_for_peers(&control, &state, bytes, lag, LOOKS));
            return Ok(());
        }
        let nothing = on.nothing::<u8>()?;
        let [first, second, third] = parts_of(hints, &nothing);
        let (rows, each) = as_row(third);
        launch!(self, on, 1 x 256, wait.prepare_wait_for_peers_and_fetch, wait_for_peers_and_fetch(
            &control, &state, first, second, third, bytes, lag, rows, each, each, LOOKS,
        ));
        Ok(())
    }

    /// Waits until all parts of a sum of `count` numbers are there, of which each rank has added up a quarter.
    /// `ds41_ring_wait_bf16ag_1thread_kernel`.
    pub(super) fn wait_for_quarters(&self, on: &Stream, count: usize, hints: &Hints) -> Result<()> {
        let (Parts { control, state, .. }, count) = (self.parts()?, count as u64);
        if !hints.any() {
            launch!(self, on, 1 x 32, wait.prepare_wait_for_quarters,
                wait_for_quarters(&control, &state, count, 0, LOOKS));
            return Ok(());
        }
        let nothing = on.nothing::<u8>()?;
        let [first, second, third] = parts_of(hints, &nothing);
        let (rows, each) = as_row(third);
        launch!(self, on, 1 x 256, wait.prepare_wait_for_quarters_and_fetch, wait_for_quarters_and_fetch(
            &control, &state, first, second, third, count, 0, rows, each, each, LOOKS,
        ));
        Ok(())
    }

    /// PDL-enabled `wait_for_bytes` (`lag == 0`): only called when immediately followed by an audited PDL
    /// consumer (`end_floats_in_{10,5}_early`) so its CTAs schedule and preload `norm` behind the RoCE wait.
    pub(super) fn wait_for_bytes_early(&self, on: &Stream, bytes: usize, hints: &Hints) -> Result<()> {
        let (Parts { control, state, .. }, bytes) = (self.parts()?, bytes as u64);
        if !hints.any() {
            launch!(self, on, 1 x 32, wait_for_peers_early.prepare_wait_for_peers_early,
                wait_for_peers_early(&control, &state, bytes, LOOKS));
            return Ok(());
        }
        let nothing = on.nothing::<u8>()?;
        let [first, second, third] = parts_of(hints, &nothing);
        let (rows, each) = as_row(third);
        launch!(self, on, 1 x 256, wait_for_peers_early_and_fetch.prepare_wait_for_peers_early_and_fetch,
            wait_for_peers_early_and_fetch(&control, &state, first, second, third, bytes, rows, each, each, LOOKS));
        Ok(())
    }

    /// PDL-enabled `wait_for_quarters` (`lag == 0`): only called when immediately followed by an audited PDL
    /// consumer (`end_quarters_in_{10,5}_early`).
    pub(super) fn wait_for_quarters_early(&self, on: &Stream, count: usize, hints: &Hints) -> Result<()> {
        let (Parts { control, state, .. }, count) = (self.parts()?, count as u64);
        if !hints.any() {
            launch!(self, on, 1 x 32, wait_for_quarters_early.prepare_wait_for_quarters_early,
                wait_for_quarters_early(&control, &state, count, LOOKS));
            return Ok(());
        }
        let nothing = on.nothing::<u8>()?;
        let [first, second, third] = parts_of(hints, &nothing);
        let (rows, each) = as_row(third);
        launch!(self, on, 1 x 256, wait_for_quarters_early_and_fetch.prepare_wait_for_quarters_early_and_fetch,
            wait_for_quarters_early_and_fetch(&control, &state, first, second, third, count, rows, each, each, LOOKS));
        Ok(())
    }
}

/// The three parts of the weights to read ahead, of which some may be missing.
pub fn parts_of<'a>(hints: &'a Hints, nothing: &'a Read<'static, u8>) -> [&'a Read<'static, u8>; 3] {
    [&hints.first, &hints.second, &hints.third].map(|part| part.as_ref().unwrap_or(nothing))
}

/// The third part is a table for the kernel, here with one row. `Ahead::third` has seen that its length fits.
fn as_row(third: &Read<'_, u8>) -> (u32, u32) {
    (u32::from(!third.is_empty()), third.len() as u32)
}
