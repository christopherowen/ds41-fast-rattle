//! What the four ranks do together. `Tp4CommHooks`, without the hooks that no default launch reaches.
//!
//! The mover only knows this trait. The real one sends the bytes by RDMA and has kernels of its own that wait for them;
//! it isn't ported yet, and until then every call fails. The one of `src/bin/traced.rs` leaves the same line in the
//! trace as `tests/trace/hooks.hpp`.
//!
//! All ranks make the same calls in the same order. Unless something else is said, a call only starts work on a stream.

use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::{Read, Write};

/// Work for the GPU while the bytes are on their way, launched after the own ones are sent. `set_next_ar_overlap_fn`.
pub type Meanwhile<'a> = Option<&'a mut dyn FnMut(&Stream) -> Result<()>>;

/// A band of the experts' output, on its way through the slots of the ring.
#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub at: u32,
    pub values: usize,
    /// Values without rows of their own, which every rank takes as zero.
    pub empty: usize,
    pub empties: usize,
    /// Bit by bit, the ranks that have such values.
    pub ranks: u32,
    pub ahead: u64,
}

/// Where the sum of a band goes: rows this far apart, so many columns of each, from this one on.
#[derive(Clone, Copy, Debug)]
pub struct Columns {
    pub row: usize,
    pub count: usize,
    pub from: usize,
    pub split: usize,
    pub lag: u64,
}

/// How the parts of a sum reach the other ranks: a kernel has put them into the ring's own memory, all at once, in four
/// waves, or in two waves for up to 16 rows of experts. `halves` says that each rank adds up a part and the parts are
/// gathered.
#[derive(Clone, Copy, Debug)]
pub enum Sent {
    Placed { halves: bool },
    Waves { halves: bool },
    TwoWaves,
}

/// What the ring's kernel needs beside the sum to do `Rows::go_on` too, in the same names as `Rows`.
pub struct Mixing<'a> {
    pub streams: Read<'a, u16>,
    pub shares: Read<'a, f32>,
    pub crossed: Read<'a, f32>,
    pub weighed: Read<'a, f32>,
    pub norm: Read<'a, u16>,
    pub next: Write<'a, u16>,
    pub scale: Write<'a, f32>,
    pub input: Write<'a, u16>,
    pub codes: Write<'a, u8>,
    pub scales: Write<'a, u8>,
    pub scratch: Write<'a, u8>,
}

fn missing<T>(what: &str) -> Result<T> {
    Err(Error::new(format!("the ring can't {what} yet")))
}

#[allow(unused_variables)]
pub trait Ring {
    // Sums, in which each rank ends up with the same.

    /// Adds up f32, and the sum is as exact as bf16. `allreduce_f32_bf16ag`.
    fn sum(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        missing("add up")
    }

    /// The same for rows whose kernel has already put them into the ring's own memory. `halves` says that each rank
    /// adds up a part and the parts are gathered. `direct_mr_finish_allreduce_f32`.
    fn sum_placed(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        missing("add up what is placed")
    }

    /// The same in two waves, for up to 16 rows of experts. `wormhole_2wave_finish_allreduce_f32`.
    fn sum_two_waves(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        missing("add up in two waves")
    }

    /// Makes the ring ready for a kernel that sends its rows in four waves. `wormhole_begin_op`.
    fn begin_waves(&self, on: &Stream, rows: usize, halves: bool, overlaps: bool) -> Result<()> {
        missing("begin waves")
    }

    /// `wormhole_finish_allreduce_f32`.
    fn sum_waves(
        &self, on: &Stream, values: &mut Write<'_, f32>, halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        missing("add up waves")
    }

    /// Adds up what a kernel has sent, puts the sum into the streams, and makes the input of the next half of a layer.
    /// `direct_mr_finish_fused_mhc_epilogue`, `wormhole_finish_fused_mhc_epilogue` and
    /// `wormhole_2wave_finish_fused_mhc_epilogue`.
    fn sum_and_mix(&self, on: &Stream, sent: Sent, rows: Mixing<'_>, meanwhile: Meanwhile<'_>) -> Result<()> {
        missing("add up and mix")
    }

    // Gathers. Each rank has a quarter, and ends up with all four, in the order of the ranks.

    /// `allgather_bf16`: up to a few hundred rows.
    fn gather_rows(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        missing("gather rows")
    }

    /// `allgather_bytes`, with the own quarter at its place in `all`.
    fn gather(&self, on: &Stream, all: &mut Write<'_, u8>) -> Result<()> {
        missing("gather")
    }

    /// Up to 4096 bytes from each. `allgather_decode_bytes`.
    fn gather_small(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        missing("gather a little")
    }

    /// Waits for quarters of so many numbers in the ring's own memory, and reads `next` into the cache until then.
    /// `direct_mr_wait_allgather_bf16`.
    fn wait_placed(&self, on: &Stream, quarter: usize, next: Option<&Read<'_, u8>>) -> Result<()> {
        missing("wait for what is placed")
    }

    /// `direct_mr_finish_allgather_bf16`.
    fn gather_placed(&self, on: &Stream, all: &mut Write<'_, u16>) -> Result<()> {
        missing("gather what is placed")
    }

    // Swaps. Each rank has a quarter for every rank, and gets one from every rank.

    /// `alltoall_bytes`.
    fn swap(&self, on: &Stream, from: &Read<'_, u8>, to: &mut Write<'_, u8>) -> Result<()> {
        missing("swap")
    }

    // The experts' output of long prompts, in bands, which kernels write into the ring's own memory.

    /// `w2_direct_mr_reserve_tx` and `w2_direct_mr_reserve_tx_ahead`.
    fn reserve_band(&self, on: &Stream, band: Band, own: &mut Write<'_, f32>) -> Result<()> {
        missing("reserve a band")
    }

    /// `w2_direct_mr_signal_tx`.
    fn send_band(&self, on: &Stream, values: usize, at: u32) -> Result<()> {
        missing("send a band")
    }

    /// `w2_direct_mr_wait_reduce`.
    fn sum_band(
        &self, on: &Stream, own: &Read<'_, f32>, values: usize, to: &mut Write<'_, u16>, columns: Columns,
    ) -> Result<()> {
        missing("add up a band")
    }

    // What the kernels that wait read into the cache, so that the time isn't lost.

    /// For the next sum: two parts of the weights. `set_next_l2_prefetch`.
    fn read_ahead(&self, first: &Read<'_, u8>, second: Option<&Read<'_, u8>>) -> Result<()> {
        missing("read ahead")
    }

    /// And a third one. `set_next_l2_prefetch_third`.
    fn read_ahead_too(&self, third: &Read<'_, u8>) -> Result<()> {
        missing("read ahead")
    }

    /// Goes on for so many nanoseconds after the sum, on a stream of its own. `set_next_l2_post`.
    fn read_after(&self, nanoseconds: u32) -> Result<()> {
        missing("read ahead")
    }

    /// `join_l2_post`.
    fn wait_for_reads(&self, on: &Stream) -> Result<()> {
        missing("read ahead")
    }

    // From host to host. These wait.

    /// Gathers a few bytes from each rank. `allgather_host_small`.
    fn gather_host(&self, own: &[u8]) -> Result<Vec<u8>> {
        missing("gather on the host")
    }

    /// Whether all ranks say yes. `vote_bool`.
    fn vote(&self, yes: bool) -> Result<bool> {
        missing("vote")
    }

    /// Fails if anything went wrong on the ring since the last time. It comes after a stream was waited for, and before
    /// anybody uses what the pass brought. `check_fault`.
    fn check(&self) -> Result<()> {
        missing("say whether it is well")
    }
}

/// No ring.
pub struct Missing;

impl Ring for Missing {}
