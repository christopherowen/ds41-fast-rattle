//! What a stream of its own does for decode passes while the main one is busy: it reads weights into the cache that are
//! needed next, and makes layer 14's Engram during layers 1 to 13. `src/runtime/37_early_work.cuh`, but for the rows of
//! the drafter's window.

use super::{LOOKED, MADE, engram_of, join, multiply_few, quantize};
use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Buffer, Fixed, Pinned, Signal};
use crate::model::{ENGRAM_LAYERS, HEAD_WIDTH, HEADS, HIDDEN, RANKS};
use crate::weights::{Fp8, Weights};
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

pub struct Early {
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
        let (_, least) = device.priorities()?;
        Ok(Self {
            stream: device.stream("s_early", least, false)?,
            fork: device.event("ev_early_fork")?,
            join: device.event("ev_early_join")?,
            out: device.event("ev_early_out")?,
            codes: device.zeros("d_early_act_fp8", EARLY * LOOKED)?,
            scales: device.zeros("d_early_act_sc", EARLY * LOOKED / 32)?,
            made: device.zeros("d_engram_kv_l14", EARLY * MADE * size_of::<u16>())?,
            own: device.pinned_for_kernels("h_early_tx", EARLY * MADE / RANKS * size_of::<u16>())?,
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
    pub fn read_table(&mut self, on: On<'_>, weights: &Weights, rank: usize) -> Result<()> {
        let own = MADE / RANKS;
        // Whole lines of the cache.
        let head = (READ / own).min(LOOKED) / 128 * 128;
        let table = &engram_of(weights, ENGRAM_LAYERS[0])?.table.weight;
        self.read(on, [Some(Span { of: table, rows: rank * own..(rank + 1) * own, stride: LOOKED, head }), None, None])
    }

    /// Reads what layer 0 multiplies with first, while the host prepares the next pass. The drafter calls it when its
    /// tokens are on their way to the host. `start_seam_prefetch`.
    pub fn read_layer_0<'a>(&mut self, on: On<'_>, weights: &'a Weights, rank: usize) -> Result<()> {
        let attention = &weights.layers[0].attention;
        let spans = [
            (&attention.down, INWARD, HIDDEN),
            (&attention.keys, HEAD_WIDTH, HIDDEN),
            (&attention.up, HEADS * HEAD_WIDTH, INWARD),
        ];
        let quarter = |(of, rows, stride): (&'a Fp8, usize, usize)| {
            let own = rows / RANKS;
            Some(Span { of: &of.weight, rows: rank * own..(rank + 1) * own, stride, head: stride })
        };
        self.read(on, spans.map(quarter))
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
    pub fn make(
        &mut self, on: On<'_>, weights: &Weights, looked: &Buffer<u16>, rows: usize, rank: usize,
    ) -> Result<()> {
        let (main, on) = (on.stream, On { stream: &self.stream, ..on });
        let stream = on.stream;
        let own = rows * MADE / RANKS * size_of::<u16>();
        let table = &engram_of(weights, ENGRAM_LAYERS[1])?.table;
        quantize(on, stream.read(looked, ..rows * LOOKED)?, &mut self.codes, &mut self.scales)?;
        let to = stream.write_here(&mut self.own, ..own)?;
        multiply_few(on, table, rank, rows, &self.codes, &self.scales, to)?;
        stream.record(&self.out)?;
        stream.device().reach(&self.out)?;
        let gathered = on.ring.gather_host(&self.own.values(..own)?)?;
        check!(gathered.len() == RANKS * own, "the ranks gathered {} bytes, and not {}", gathered.len(), RANKS * own);
        self.all.values_mut(..RANKS * own)?.copy_from_slice(&gathered);
        if rows == 1 {
            stream.put(&mut self.made, 0, &self.all, ..RANKS * own)?;
        } else {
            let to = stream.write(&mut self.made, ..RANKS * own)?;
            join(on, rows, stream.read_here(&self.all, ..RANKS * own)?, to)?;
        }
        stream.record(&self.join)?;
        main.wait_for(&self.join)
    }
}
