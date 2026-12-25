//! The lower layers of a long prompt, from 7168 rows on. The rows go in two batches, one behind the other: while the
//! bytes of one are on their way to the other ranks, the GPU works on the other one.
//! `src/runtime/28_prefill_pingpong.cuh`, in the form that a default launch runs: `kHybrid16kW1W3`.
//!
//! In each batch a rank has a block of a quarter of the rows. It does all of attention for them, for which it only
//! needs the last 128 keys of the rank before, and picks their experts. Then all ranks get the packets of all rows, and
//! each does its quarter of the experts' inner numbers for all of them. The sums go back to the rank that has the row.
//!
//! The streams of a layer stay as they are until the next one starts, and get what both halves made then. So the last
//! sums of a layer can still be on their way while the first batch of the next one starts.

mod attention;
mod bands;
pub mod experts;
pub mod mixes;
pub mod plan;

use crate::check;
use crate::device::{Device, Event};
use crate::engram::Engram;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::{Halves, Layers};
use crate::memory::{Buffer, Read, Words};
use crate::model::{HIDDEN, SCALED, WINDOW};
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::Weights;
use cuda_device::atomic::SystemAtomicU32;
use mixes::Places;
use plan::Batch;
use std::sync::atomic::Ordering::Acquire;

/// The bytes of a row's own keys: 512 numbers in fp8, and their scales.
pub const ROW: usize = 512 + 512 / SCALED;
/// How many compressed entries a row may have chosen. `kIndexTopK`.
pub const TOP: usize = 512;
/// What the other ranks get of a row, in bytes: its numbers in fp8, their scales, its experts and how much each of
/// these counts. The rest is empty, so that the next packet starts at 256 bytes. `kMoeAgRowBytes`.
pub const PACKET: usize = 5376;
/// Bands on their way at a time, and so many events for each side of them.
const BANDS: usize = 20;

/// What the two batches have for themselves. The names are those of ds41-fast.
pub struct Long {
    /// The layer whose output isn't in the streams yet.
    open: Option<usize>,
    /// The weights of the mix that runs now, as sums of three numbers. `d_hc_fn_hilo_scratch`.
    split: Buffer<[f32; 2]>,
    /// The keys of a batch, of which this rank has its own, and those of the 128 rows before these. Behind them is room
    /// for the last 128 of each rank. `d_pp_qkv_ag`.
    keys: [Buffer<u8>; 2],
    /// The packets of all rows of a batch. `d_pp_moe_ag`.
    packets: [Buffer<u8>; 2],
    /// For each batch: its bytes can go, those of the others are there, and the experts' sums are done.
    /// `pp_ev_a_ready`, `pp_ev_a_comm` and `pp_ev_a_w2_rs`, and the same with `b`.
    ready: [Event; 2],
    arrived: [Event; 2],
    added: [Event; 2],
    /// For each band: its numbers are in the ring's memory, and the place that it had there is free again.
    /// `sp_w2_ev` and `sp_w2_tx_ev`.
    made: Vec<Event>,
    free: Vec<Event>,
    /// For rows in one batch: the packets of all ranks are there, and the experts' sums are done. `sp_moe_ag_done_ev`
    /// and `sp_comm_done_ev`.
    pub gathered: Event,
    summed: Event,
    /// A kernel met a row with experts that no row can have, and this is its number plus one.
    broken: Words,
}

impl Long {
    /// For passes of up to `most` rows.
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        let batch = (most / 2 + 64).max(crate::layers::plan::first_batch(most)).next_multiple_of(4);
        let bytes = |name: &str, which: usize, bytes: usize| device.zeros(format!("{name}[{which}]"), bytes);
        let keys = |which| bytes("d_pp_qkv_ag", which, (batch + 4 * WINDOW) * ROW);
        let packets = |which| bytes("d_pp_moe_ag", which, batch * PACKET);
        let two = |after: &str| -> Result<[Event; 2]> {
            Ok([device.event(&format!("pp_ev_a_{after}"))?, device.event(&format!("pp_ev_b_{after}"))?])
        };
        let bands = |name: &str| (0..BANDS).map(|band| device.event(&format!("{name}[{band}]"))).collect::<Result<_>>();
        Ok(Self {
            open: None,
            split: device.zeros("d_hc_fn_hilo_scratch", 24 * 4 * HIDDEN * 3 / 4)?,
            keys: [keys(0)?, keys(1)?],
            packets: [packets(0)?, packets(1)?],
            ready: two("ready")?,
            arrived: two("comm")?,
            added: two("w2_rs")?,
            made: bands("sp_w2_ev")?,
            free: bands("sp_w2_tx_ev")?,
            gathered: device.event("sp_moe_ag_done_ev")?,
            summed: device.event("sp_comm_done_ev")?,
            broken: device.words("h_broken_row", 1)?,
        })
    }

    /// Where a kernel that takes the packets of all ranks apart says that a row is broken.
    pub fn broken(&self) -> Result<Read<'_, SystemAtomicU32>> {
        self.broken.read(..)
    }

    /// Fails if a row was broken since the last time. This comes where the ring is asked, and after it: if the ring
    /// had a fault, that is the reason. Without one, the packet of another rank was wrong.
    pub fn check(&self) -> Result<()> {
        match self.broken[0].swap(0, Acquire) {
            0 => Ok(()),
            row => Err(Error(format!("row {} of a batch has come with experts that no row can have", row - 1))),
        }
    }

    /// Whether the output of a layer still has to go into the streams.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// The chunk that has stopped never goes on, so nobody needs the output of its last layer.
    pub fn give_up(&mut self) {
        self.open = None;
    }
}

impl Layers {
    /// A layer whose rows are in two batches. `forward_prefill_pingpong_range`.
    pub(crate) fn run_two(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass, engram: &mut Engram,
    ) -> Result<()> {
        let Self { rows, attention, experts, long } = self;
        let (number, layer, pairs) = (half.layer, &weights.layers[half.layer], &mut experts.pairs);
        check!(half.from == 0 && half.first == 0, "a layer that leaves out rows of two batches");
        check!(pass.images().is_none(), "a pass with images doesn't go in two batches");
        let open = long.open.take();
        let before = if half.starts { None } else { number.checked_sub(1) };
        check!(open == before, "layer {number} comes after {open:?}, and needs {before:?} open");

        let batches = Batch::both(half.end, weights.rank)?;
        let places = batches.each_ref().map(Places::from);
        if layer.engram.is_some() {
            for batch in &batches {
                engram.add(on, number, weights, None, rows, batch.rows.clone())?;
            }
        }
        // Compressed entries are made of rows in bf16, and searched with them.
        let whole = layer.compressor.is_some();
        for (batch, at) in batches.iter().zip(&places) {
            if open.is_some() {
                on.stream.wait_for(&long.added[batch.which])?;
            }
            if batch.which == 0 {
                long.split(on, &layer.attention_mix)?;
            }
            match open {
                Some(_) => long.go_on(on, rows, &layer.attention_mix, at, at, whole)?,
                None => long.start(on, rows, &layer.attention_mix, at, whole)?,
            }
            long.keys(on, rows, attention, layer, number, batch, pass)?;
        }
        for (batch, at) in batches.iter().zip(&places) {
            long.attend(on, rows, attention, layer, number, batch, slots, pass)?;
            if batch.which == 0 {
                long.split(on, &layer.forward_mix)?;
            }
            long.halfway(on, rows, &layer.forward_mix, at)?;
            long.pick(on, rows, pairs, layer, batch)?;
        }
        long.up(on, pairs, rows, layer, &batches)?;
        long.down(on, pairs, rows, layer, &batches)?;
        if half.goes_on {
            long.open = Some(number);
            return Ok(());
        }
        for (batch, at) in batches.iter().zip(&places) {
            on.stream.wait_for(&long.added[batch.which])?;
            long.end(on, rows, at)?;
        }
        Ok(())
    }
}
