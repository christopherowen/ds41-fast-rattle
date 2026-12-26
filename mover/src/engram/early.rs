//! What a stream of its own does for decode passes while the main one is busy: it reads weights into the cache that are
//! needed next, and makes layer 14's Engram during layers 1 to 13. `src/runtime/37_early_work.cuh`, but for the rows of
//! the drafter's window.

use super::{LOOKED, MADE, engram_of, join, multiply_few_cols, quantize};
use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Buffer, Fixed, Pinned, Signal};
use crate::model::{ENGRAM_LAYERS, HEAD_WIDTH, HEADS, HIDDEN, RANKS};
use crate::weights::Weights;
use ds41_streams::early::Heads;
use std::ops::Range;

/// The most rows of a pass whose layer 14 is made early. `ew::kMaxRows`.
pub const EARLY: usize = 16;
/// How many numbers attention makes of a row on the way to its queries.
const INWARD: usize = 1280;
/// How much of layer 1's table is read into the cache before its rows are there. `kL1GapBytes`.
const READ: usize = 12 << 20;

/// The heads of some rows of a matrix, each `stride` bytes long. `ew::PfSpan`.
struct Span<'a> {
    of: &'a Fixed<u8>,
    rows: Range<usize>,
    stride: usize,
    head: usize,
}

/// Deterministic 32-aligned column partition matching `mover_paging::split_blocks(MADE, 32, rank, world)`.
/// Handles uneven TP3 splits (8544 / 8544 / 8512) without truncating columns.
fn owned_cols(rank: usize, world_size: usize) -> Range<usize> {
    let blocks = MADE / 32;
    let base = blocks / world_size;
    let extra = blocks % world_size;
    let start = (rank * base + rank.min(extra)) * 32;
    let count = (base + usize::from(rank < extra)) * 32;
    start..(start + count)
}

pub struct Early {
    /// Active tensor-parallel world size (`1..=4`). Replaces hardcoded `RANKS` so TP1/TP2 use
    /// async `Early` overlap instead of synchronous `raw.read`.
    world_size: usize,
    /// It has the least priority. `s_early`.
    stream: Stream,
    /// Where it starts, what the host waits for, and what the main stream waits for. `ev_early_fork`, `ev_early_out`
    /// and `ev_early_join`.
    fork: Event,
    out: Event,
    join: Event,
    /// The host stops the reads up to this number. `h_early_stop`.
    stop: Signal,
    /// The number of the last read. `early_gen_`.
    reads: u32,
    /// Layer 14's rows in fp8. `d_early_act_fp8` and `d_early_act_sc`.
    codes: Buffer<u8>,
    scales: Buffer<u8>,
    /// What this rank has made, and what all have: they gather it from host to host, as the main stream has the ring.
    /// `h_early_tx` and `h_early_rx`.
    own: Pinned<u8>,
    all: Pinned<u8>,
    /// Keys and values for each row. `d_engram_kv_l14`.
    pub made: Buffer<u8>,
}

impl Early {
    pub fn new(device: &Device) -> Result<Self> {
        Self::new_for_world(device, RANKS)
    }

    /// Creates an async Engram side-stream controller for `world_size` (`1..=4`).
    pub fn new_for_world(device: &Device, world_size: usize) -> Result<Self> {
        check!((1..=4).contains(&world_size), "unsupported Engram world_size {world_size}");
        let (_, least) = device.priorities()?;
        let own_cols = MADE.div_ceil(world_size).next_multiple_of(32);
        Ok(Self {
            world_size,
            stream: device.stream("s_early", least, false)?,
            fork: device.event("ev_early_fork")?,
            join: device.event("ev_early_join")?,
            out: device.event("ev_early_out")?,
            codes: device.zeros("d_early_act_fp8", EARLY * LOOKED)?,
            scales: device.zeros("d_early_act_sc", EARLY * LOOKED / 32)?,
            made: device.zeros("d_engram_kv_l14", EARLY * MADE * size_of::<u16>())?,
            own: device.pinned_for_kernels("h_early_tx", EARLY * own_cols * size_of::<u16>())?,
            all: device.pinned_for_kernels("h_early_rx", EARLY * MADE * size_of::<u16>())?,
            stop: device.signal("h_early_stop")?,
            reads: 0,
        })
    }

    /// Lets the stream wait for all that the main one has been given.
    pub fn after(&self, main: &Stream) -> Result<()> {
        main.record(&self.fork)?;
        self.stream.wait_for(&self.fork)
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Reads the start of layer 1's table into the cache, once layer 0 is done and until `stop`: of each row as much as
    /// lets all of them fit. `start_l1_gap_prefetch`.
    pub fn read_table<E>(&mut self, on: On<'_>, weights: &Weights<E>, rank: usize) -> Result<()> {
        let cols = owned_cols(rank, self.world_size);
        let own = cols.len();
        // Whole lines of the cache.
        let head = (READ / own).min(LOOKED) / 128 * 128;
        let table = &engram_of(weights, ENGRAM_LAYERS[0])?.table.weight;
        self.read(on, [Some(Span { of: table, rows: cols, stride: LOOKED, head }), None, None])
    }

    /// Reads what layer 0 multiplies with first, while the host prepares the next pass. The drafter calls it when its
    /// tokens are on their way to the host. `start_seam_prefetch`.
    pub fn read_layer_0<E>(&mut self, on: On<'_>, weights: &Weights<E>, rank: usize) -> Result<()> {
        let attention = &weights.layers[0].attention;
        let [down, keys, up] = seam_rows(rank, self.world_size, attention.up.weight.len());
        let spans = [
            (&attention.down.weight, down, HIDDEN),
            (&attention.keys.weight, keys, HIDDEN),
            (&attention.up.weight, up, INWARD),
        ];
        self.read(on, spans.map(|(of, rows, stride)| Some(Span { of, rows, stride, head: stride })))
    }

    /// `start_early_prefetch`.
    fn read(&mut self, on: On<'_>, of: [Option<Span<'_>>; 3]) -> Result<()> {
        self.after(on.stream)?;
        let stream = &self.stream;
        let mut heads = [Heads { rows: 0, stride: 0, head: 0 }; 3];
        let mut parts = [stream.nothing()?, stream.nothing()?, stream.nothing()?];
        for ((part, heads), span) in parts.iter_mut().zip(&mut heads).zip(of) {
            let Some(Span { of, rows, stride, head }) = span else { continue };
            *heads = Heads { rows: rows.len() as u32, stride: stride as u32, head: head as u32 };
            *part = stream.read(of, rows.start * stride..rows.end * stride)?;
        }
        self.reads = self.reads.wrapping_add(1);
        let program = &on.kernels.streams.prefetch_early;
        program.prefetch_early(
            stream,
            &*on.kernels.one(1, 256, |shape| program.prepare_prefetch_early(shape))?,
            &*parts[0],
            &*parts[1],
            &*parts[2],
            heads,
            &*self.stop.read()?,
            self.reads,
        )?;
        Ok(())
    }

    /// Ends all reads that were started. What they were for has come. `stop_early_prefetch`.
    pub fn stop(&self) {
        self.stop.set(self.reads);
    }

    /// Makes layer 14's keys and values of its rows, which this stream has brought. The main stream then waits for
    /// them. `run_engram_l14_early`.
    pub fn make<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, looked: &Buffer<u16>, rows: usize, rank: usize,
    ) -> Result<()> {
        let (main, on) = (on.stream, On { stream: &self.stream, ..on });
        let stream = on.stream;
        let table = &engram_of(weights, ENGRAM_LAYERS[1])?.table;
        quantize(on, stream.read(looked, ..rows * LOOKED)?, &mut self.codes, &mut self.scales)?;
        if self.world_size == 1 {
            // TP1 local identity path: write directly into `self.made` with zero host sync or gather!
            let total = rows * MADE * size_of::<u16>();
            let to = stream.write(&mut self.made, ..total)?;
            multiply_few_cols(on, table, 0..MADE, rows, &self.codes, &self.scales, to)?;
            stream.record(&self.join)?;
            return main.wait_for(&self.join);
        }
        let cols = owned_cols(rank, self.world_size);
        let max_cols = owned_cols(0, self.world_size).len();
        let actual_own = rows * cols.len() * size_of::<u16>();
        let padded_own = rows * max_cols * size_of::<u16>();
        let total_bytes = rows * MADE * size_of::<u16>();
        let to = stream.write_here(&mut self.own, ..actual_own)?;
        multiply_few_cols(on, table, cols, rows, &self.codes, &self.scales, to)?;
        stream.record(&self.out)?;
        stream.device().reach(&self.out)?;
        // `gather_host` requires equal byte lengths from every rank (on TP3 rank 2 has 8512 cols vs 8544).
        if actual_own < padded_own {
            self.own.values_mut(actual_own..padded_own)?.fill(0);
        }
        let gathered = on.ring.gather_host(&self.own.values(..padded_own)?)?;
        check!(
            gathered.len() == self.world_size * padded_own,
            "the ranks gathered {} bytes, and not {}",
            gathered.len(),
            self.world_size * padded_own
        );
        if self.world_size == RANKS && rows > 1 {
            // TP4 equal-quarter fast path using GPU `join` kernel.
            self.all.values_mut(..total_bytes)?.copy_from_slice(&gathered);
            let to = stream.write(&mut self.made, ..total_bytes)?;
            join(on, rows, stream.read_here(&self.all, ..total_bytes)?, to)?;
        } else {
            // Unified TP2/TP3/TP4(rows==1) exact row-major unpack handling unequal TP3 column widths
            // (8544 / 8544 / 8512) without truncating or relying on equal-quarter GPU `join`.
            {
                let mut dst = self.all.values_mut(..total_bytes)?;
                let row_stride = MADE * size_of::<u16>();
                for r in 0..self.world_size {
                    let r_cols = owned_cols(r, self.world_size);
                    let r_row_bytes = r_cols.len() * size_of::<u16>();
                    let r_dst_off = r_cols.start * size_of::<u16>();
                    let r_src_base = r * padded_own;
                    for row in 0..rows {
                        let src_start = r_src_base + row * r_row_bytes;
                        let dst_start = row * row_stride + r_dst_off;
                        dst[dst_start..dst_start + r_row_bytes]
                            .copy_from_slice(&gathered[src_start..src_start + r_row_bytes]);
                    }
                }
            }
            stream.put(&mut self.made, 0, &self.all, ..total_bytes)?;
        }
        stream.record(&self.join)?;
        main.wait_for(&self.join)
    }
}

/// Mirror run_few_for_world: TP2 computes the entire Q/KV projection
/// locally. Only WqB can be rank-local in the pack (weights::attention).
fn seam_rows(rank: usize, world: usize, up_bytes: usize) -> [Range<usize>; 3] {
    let shard = |count: usize| rank * count / world..(rank + 1) * count / world;
    let project = |count| if world == RANKS { shard(count) } else { 0..count };
    let up = if up_bytes == HEADS * HEAD_WIDTH * INWARD { shard(HEADS * HEAD_WIDTH) } else { 0..up_bytes / INWARD };
    [project(INWARD), project(HEAD_WIDTH), up]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_matches_tp2_local_projection_and_both_wqb_pack_layouts() {
        let rows = HEADS * HEAD_WIDTH / 2;
        for rank in 0..2 {
            assert_eq!(seam_rows(rank, 2, rows * INWARD), [0..INWARD, 0..HEAD_WIDTH, 0..rows]);
            assert_eq!(
                seam_rows(rank, 2, 2 * rows * INWARD),
                [0..INWARD, 0..HEAD_WIDTH, rank * rows..(rank + 1) * rows]
            );
        }
        assert_eq!(seam_rows(3, 4, 2 * rows * INWARD), [960..1280, 384..512, 24576..32768]);
    }
}
