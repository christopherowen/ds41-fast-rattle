//! What the four ranks do together. `Tp4CommHooks`, without the hooks that no default launch reaches.
//!
//! The mover only knows this trait. The real one is `cluster::Cluster`: it sends the bytes by RDMA, and has kernels of
//! its own that wait for them. The one of `src/bin/traced.rs` leaves the same line in the trace as
//! `tests/trace/hooks.hpp`.
//!
//! All ranks make the same calls in the same order. Unless something else is said, a call only starts work on a stream.

use crate::cards;
use crate::check;
use crate::device::{Device, Stream};
use crate::early::Early;
use crate::error::{Error, Result};
use crate::memory::{Open, Read, Shared, Write};
use crate::model::HIDDEN;
use cuda_device::atomic::DeviceAtomicU32;
use ds41_common::Quad;
use ds41_prefill::experts::Reservation;
use ds41_ring::state::{self, op};
pub use mover_ring::topology::{CollectiveCapabilities, TransportMode, WorldSize};
use std::time::Duration;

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

impl Sent {
    /// How a decode pass sends the rows of half a layer.
    pub fn of(ring: &dyn Ring, rows: usize, experts: bool) -> Result<Self> {
        let way = ring.way_for(rows * HIDDEN, !experts)?;
        let world = ring.world_size();
        Ok(match world {
            1 => Self::Placed { halves: false },
            2 => Self::placed(way),
            3 => match rows {
                17..=64 if experts => Self::TwoWaves,
                _ => Self::placed(way),
            },
            _ => match rows {
                ..=8 => Self::placed(way),
                ..=64 if experts => Self::TwoWaves,
                _ => Self::Waves { halves: way.op == op::SCATTER_THEN_GATHER },
            },
        })
    }

    /// Adds up what was sent so.
    pub fn sum(
        self, ring: &dyn Ring, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        match self {
            Self::Placed { halves } => ring.sum_placed(on, values, halves, meanwhile),
            Self::Waves { halves } => ring.sum_waves(on, values, halves, meanwhile),
            Self::TwoWaves => ring.sum_two_waves(on, values, meanwhile),
        }
    }

    /// What `Ring::way` said to the kernel that has placed the rows.
    pub fn placed(way: Way) -> Self {
        Self::Placed { halves: way.op == op::SCATTER_THEN_GATHER }
    }
}

/// What a kernel that puts rows into the ring's memory has to ask of the CPU: `op` and `flags` of the kernels in
/// `kernels/ring`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Way {
    pub op: u32,
    pub flags: u32,
}

/// The ring's own memory, for kernels that send from it, or wait for what arrives in it.
pub struct Memory {
    slab: Open,
    state: Open,
    waves: Open,
}

impl Memory {
    /// `slab` begins with the control block, and the buffers of the slots come after it. The CPU, the network card and
    /// the GPU all use it. `state` is what only the GPU knows.
    pub fn new(device: &Device, slab: Open, state: Open) -> Result<Self> {
        check!(slab.bytes() >= size_of::<state::Control>(), "the ring's memory has no room for its control block");
        check!(state.bytes() >= size_of::<state::State>(), "the ring's state has {} bytes", state.bytes());
        let waves = device.zeros::<u32>("d_wormhole_wave_sync", 32)?;
        device.settle()?;
        Ok(Self { slab, state, waves: waves.open()? })
    }

    /// The control block, as `Control` of `kernels/ring` or of another crate that has it. `wormhole_ring_ctrl_dev` and
    /// `direct_mr_ring_ctrl_dev`, which are the same.
    pub fn control<T: Shared>(&self) -> Result<Read<'_, T>> {
        const { assert!(size_of::<T>() == size_of::<state::Control>()) };
        self.slab.part(..size_of::<T>())
    }

    /// The GPU's own state, as `State` of any crate. `wormhole_ring_dev_state`, `direct_mr_ring_dev_state` and
    /// `w2_direct_mr_ring_ds`.
    pub fn state<T: Shared>(&self) -> Result<Read<'_, T>> {
        const { assert!(size_of::<T>() == size_of::<state::State>()) };
        self.state.part(..size_of::<T>())
    }

    /// The control block and all buffers of the slots. The state has their addresses, and a kernel can only follow
    /// these into a slice that it was given.
    pub fn slab<T: Shared>(&self) -> Result<Read<'_, T>> {
        self.slab.part(..)
    }

    /// Where a kernel that makes a band finds what `reserve_band` has reserved, for each of the slots. It is a part of
    /// the state.
    pub fn reserved<T: Shared>(&self) -> Result<Read<'_, T>> {
        let start = std::mem::offset_of!(state::State, reserved);
        self.state.part(start..start + size_of::<state::Reservation>() * state::SLOTS)
    }

    /// What `reserve_band` has reserved, for each of the slots, and `slab`, for kernels that have plain types for these.
    ///
    /// # Safety
    /// The kernel reads only a reservation that is made, and writes only the bytes that it is of. Whoever made it did so
    /// before the launch, and nobody uses these bytes until the kernel has ended.
    pub unsafe fn for_a_band(&self) -> Result<(Read<'_, Reservation>, Write<'_, Quad>)> {
        let start = std::mem::offset_of!(state::State, reserved);
        const { assert!(size_of::<Reservation>() == size_of::<state::Reservation>()) };
        // SAFETY: the kernel only uses these bytes when nobody else does, as the caller says.
        Ok(unsafe { (self.state.plain(start..start + size_of::<Reservation>() * state::SLOTS)?, self.slab.plain_mut(..)?) })
    }

    /// How many blocks of a kernel that sends everything at once are done: a word of `waves`. `direct_done`.
    pub fn sent(&self) -> Result<Read<'_, DeviceAtomicU32>> {
        let start = std::mem::offset_of!(ds41_moe::wire::Waves, direct_done);
        self.waves.part(start..start + size_of::<DeviceAtomicU32>())
    }

    /// Which of its waves a kernel has sent, counted by its blocks. `d_wormhole_wave_sync`.
    pub fn waves<T: Shared>(&self) -> Result<Read<'_, T>> {
        self.waves.part(..)
    }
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

/// The same for the drafter. Its rows are the tokens that it guesses, `length` for each of its drafts.
pub struct DraftMixing<'a> {
    pub streams: Read<'a, u16>,
    pub shares: Read<'a, f32>,
    pub crossed: Read<'a, f32>,
    pub weighed: Read<'a, f32>,
    pub norm: Read<'a, u16>,
    pub input: Write<'a, u16>,
    pub then: Then<'a>,
    pub drafts: usize,
    pub length: usize,
}

/// What comes after half a layer of the drafter.
pub enum Then<'a> {
    /// The next half. If `once`, the streams and the numbers for them have only the first row of each draft, and after
    /// these one row for all the others, which are alike before the first half.
    Half { once: bool, next: Write<'a, u16>, scale: Write<'a, f32>, codes: Write<'a, u8>, scales: Write<'a, u8> },
    /// The drafter's heads. One of them takes the rows as they are before the norm.
    Heads { before: Write<'a, u16> },
}

fn missing<T>(what: &str) -> Result<T> {
    Err(Error::new(format!("the ring can't {what} yet")))
}

#[allow(unused_variables)]
pub trait Ring {
    /// Cross-track collective capabilities (`PARITY_PLAN.md` Section 5).
    fn capabilities(&self) -> CollectiveCapabilities {
        TransportMode::SwitchedTp4.capabilities()
    }

    /// Active tensor-parallel world size (`1..=4`).
    fn world_size(&self) -> u8 {
        self.capabilities().world_size
    }

    /// This process's rank (`0..world_size`).
    fn rank(&self) -> u32 {
        0
    }

    /// Whether collectives on this ring are CUDA-graph capturable (zero host `stream.finish()` in hot loops).
    fn is_graph_capturable(&self) -> bool {
        self.capabilities().graph_capturable
    }

    /// Carries out an order that connects the ranks. All others need that, except for `memory`, `way` and `flags`.
    fn meet(&self, order: cards::Order) -> Result<cards::Answer> {
        missing("connect the ranks")
    }

    /// How orders go over the network cards, if all ranks can send messages: `early`.
    fn orders(&self) -> Option<Early> {
        None
    }

    /// Rank 0 sends an order to all others. They have answered all orders before it.
    fn pass_on(&self, order: &[u8]) -> Result<()> {
        missing("send orders")
    }

    /// Waits until the last order has gone out to all that still take it. If the process ends before that, it is lost.
    fn all_passed_on(&self) {}

    /// Takes rank 0's next order if it is there.
    fn hear(&self, order: &mut Vec<u8>) -> Result<bool> {
        missing("take orders")
    }

    /// Ends it, after the last work and before the process goes. All ranks have to do that at the same time.
    fn close(&self) -> Result<()> {
        Ok(())
    }

    /// Its memory, for kernels of others.
    fn memory(&self) -> Result<&Memory> {
        missing("lend its memory")
    }

    /// How a kernel that puts so many numbers into it goes on, if their sum only has to be as exact as bf16.
    /// `direct_mr_select_op`.
    fn way(&self, values: usize) -> Result<Way> {
        missing("say how to send")
    }

    /// Sublayer-aware `way`: distinguishes attention vs MoE RS+AG thresholds (e.g. TP3: 81,920 attn vs 131,072 MoE).
    fn way_for(&self, values: usize, _is_attn: bool) -> Result<Way> {
        self.way(values)
    }

    /// The flags alone, for a kernel that always sends in the same way. `direct_mr_ring_flags`.
    fn flags(&self) -> Result<u32> {
        missing("say how to send")
    }

    // Sums, in which each rank ends up with the same.

    /// Adds up f32, and the sum is as exact as bf16. `allreduce_f32_bf16ag`.
    fn sum(&self, on: &Stream, values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        missing("add up")
    }

    /// Fused TP2 decode/speculative-decode all-reduce (`rank0 + rank1`) + residual add + RMSNorm -> BF16 with PDL
    /// early-launch (`M = 1..=8` rows, `HIDDEN == 5120`).
    /// Returns `Ok(true)` when executed on TP2 (`world_size == 2`, `1 <= rows <= 8`), or `Ok(false)` when
    /// unsupported so callers fall back cleanly to `sum` + separate epilogue.
    fn sum_and_norm_tp2(
        &self,
        on: &Stream,
        values: &Read<'_, f32>,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Zero-copy direct-MR (`Sent::Placed { halves: false }`) variant of `sum_and_norm_tp2`:
    /// skips TX staging (`send_floats_*`) when the producing kernel already placed FP32 outputs directly in the
    /// ring TX slab and rang the doorbell (`M = 1..=8` rows, `HIDDEN == 5120`).
    fn sum_placed_and_norm_tp2(
        &self,
        on: &Stream,
        residual: &mut Write<'_, f32>,
        gamma: &Read<'_, u16>,
        normed: &mut Write<'_, u16>,
        epsilon: f32,
        meanwhile: Meanwhile<'_>,
    ) -> Result<bool> {
        Ok(false)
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

    /// Waits for the parts of a sum of rows, which kernels of the other ranks have sent, adds them up, puts the sum into
    /// the streams, and makes the input of the next half of a layer. The stream has to have waited for the mixes before
    /// this. `direct_mr_finish_fused_mhc_epilogue`, `wormhole_finish_fused_mhc_epilogue` and
    /// `wormhole_2wave_finish_fused_mhc_epilogue`.
    fn sum_and_mix(&self, on: &Stream, sent: Sent, rows: Mixing<'_>) -> Result<()> {
        missing("add up and mix")
    }

    /// Waits for the parts of a sum of the drafter's rows, which a kernel has placed.
    /// `allreduce_f32_dspark_fused_mhc`, up to `after_wait_cb`.
    fn wait_for_draft(&self, on: &Stream, values: usize, way: Way) -> Result<()> {
        missing("wait for the drafter's rows")
    }

    /// The second half: adds up, and mixes. The stream has to have waited for the mixes.
    fn sum_and_mix_draft(&self, on: &Stream, way: Way, rows: DraftMixing<'_>) -> Result<()> {
        missing("add up and mix the drafter's rows")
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

    /// The same with the own quarter elsewhere.
    fn gather_from(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        missing("gather")
    }

    /// The same for the last rows of each rank. Only this has to arrive: those of the rank before, and those of rank 3.
    /// `swa_boundary_exchange`, without which everything goes to all.
    fn gather_last_rows(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        self.gather_from(on, own, all)
    }

    /// Up to 8192 bytes from each, since the drafter has 112 for each of 64 slots. `allgather_decode_bytes`.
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

    /// Each rank gets the sums of its quarter of `values`, rounded to bf16. `reducescatter_f32_to_bf16`.
    fn sum_to_owners(&self, on: &Stream, values: &Read<'_, f32>, own: &mut Write<'_, u16>) -> Result<()> {
        missing("add up what goes to its owners")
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

    /// Sends what was reserved as the first band from here on, and says in which of the ring's slots it is, so that
    /// another stream can wait for it while this one goes on with the next. `w2_direct_mr_signal_tx_decoupled`.
    ///
    /// Before the third operation after this one begins, its sum has to be done, and this stream has to wait for that. If
    /// each other rank gets 512 KiB or less in that operation, then there has to be another one between, which was sent
    /// after the sum, and which all ranks have begun before that one goes out. Otherwise the ring refuses it.
    fn send_band_in(&self, on: &Stream, values: usize, at: u32, slot: usize) -> Result<()> {
        missing("send a band")
    }

    /// Adds up a band of that slot. `w2_direct_mr_wait_reduce_band`.
    fn sum_band_in(
        &self, on: &Stream, own: &Read<'_, f32>, to: &mut Write<'_, u16>, columns: Columns, slot: usize,
    ) -> Result<()> {
        missing("add up a band")
    }

    // What the kernels that wait read into the cache, so that the time isn't lost.

    /// For the next sum: two parts of the weights, which have to be of a `Fixed` buffer. `set_next_l2_prefetch`.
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

    /// Waits until all ranks have come here, up to `within`.
    fn wait_for_all(&self, within: Duration) -> Result<()> {
        missing("wait for the other ranks")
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

impl Ring for Missing {
    fn capabilities(&self) -> CollectiveCapabilities {
        CollectiveCapabilities {
            world_size: 0,
            gpu_direct: false,
            graph_capturable: false,
            supports_pdl: false,
            supports_combine_tx: false,
            decoupled_tx_waves: 0,
        }
    }
}

/// TP1 (`world_size = 1`): zero-copy, zero-barrier, zero-RDMA local identity ring.
///
/// Never allocates an RDMA slab, never starts a proxy thread, and never calls `stream.finish()`.
/// Fully CUDA-graph capturable across all 40 layers.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalIdentity;

impl Ring for LocalIdentity {
    fn capabilities(&self) -> CollectiveCapabilities {
        TransportMode::LocalIdentity.capabilities()
    }

    fn world_size(&self) -> u8 {
        1
    }

    fn rank(&self) -> u32 {
        0
    }

    fn close(&self) -> Result<()> {
        Ok(())
    }

    fn way(&self, values: usize) -> Result<Way> {
        check!(values > 0, "TP1 identity sum of 0 values");
        Ok(Way { op: 0, flags: 0 })
    }

    fn flags(&self) -> Result<u32> {
        Ok(0)
    }

    fn sum(&self, on: &Stream, _values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn sum_placed(
        &self, on: &Stream, _values: &mut Write<'_, f32>, _halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn sum_two_waves(&self, on: &Stream, _values: &mut Write<'_, f32>, meanwhile: Meanwhile<'_>) -> Result<()> {
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn begin_waves(&self, _on: &Stream, _rows: usize, _halves: bool, _overlaps: bool) -> Result<()> {
        Ok(())
    }

    fn sum_waves(
        &self, on: &Stream, _values: &mut Write<'_, f32>, _halves: bool, meanwhile: Meanwhile<'_>,
    ) -> Result<()> {
        meanwhile.map_or(Ok(()), |run| run(on))
    }

    fn wait_for_draft(&self, _on: &Stream, _values: usize, _way: Way) -> Result<()> {
        Ok(())
    }

    fn sum_and_mix(&self, _on: &Stream, _sent: Sent, _rows: Mixing<'_>) -> Result<()> {
        Err(Error::new(
            "TP1 LocalIdentity has no ring slab: run local Rows::go_on epilogue directly on the compute stream",
        ))
    }

    fn sum_and_mix_draft(&self, _on: &Stream, _way: Way, _rows: DraftMixing<'_>) -> Result<()> {
        Err(Error::new(
            "TP1 LocalIdentity has no ring slab: run local draft mHC epilogue directly on the compute stream",
        ))
    }

    fn gather_rows(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        check!(all.len() == own.len(), "TP1 gather_rows length mismatch: {} != {}", all.len(), own.len());
        if own.cu_deviceptr() != all.cu_deviceptr() {
            on.copy::<u16>(all.part::<u16>(..)?, own.part::<u16>(..)?)?;
        }
        Ok(())
    }

    fn gather(&self, _on: &Stream, _all: &mut Write<'_, u8>) -> Result<()> {
        // In-place gather with world_size=1 is a pure zero-copy identity.
        Ok(())
    }

    fn gather_from(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        check!(all.len() == own.len(), "TP1 gather_from length mismatch: {} != {}", all.len(), own.len());
        if own.cu_deviceptr() != all.cu_deviceptr() {
            on.copy::<u8>(all.part::<u8>(..)?, own.part::<u8>(..)?)?;
        }
        Ok(())
    }

    fn gather_small(&self, on: &Stream, own: &Read<'_, u8>, all: &mut Write<'_, u8>) -> Result<()> {
        self.gather_from(on, own, all)
    }

    fn wait_placed(&self, _on: &Stream, _quarter: usize, _next: Option<&Read<'_, u8>>) -> Result<()> {
        Ok(())
    }

    fn gather_placed(&self, _on: &Stream, _all: &mut Write<'_, u16>) -> Result<()> {
        Ok(())
    }

    fn swap(&self, on: &Stream, from: &Read<'_, u8>, to: &mut Write<'_, u8>) -> Result<()> {
        check!(from.len() == to.len(), "TP1 swap length mismatch: {} != {}", from.len(), to.len());
        if from.cu_deviceptr() != to.cu_deviceptr() {
            on.copy::<u8>(to.part::<u8>(..)?, from.part::<u8>(..)?)?;
        }
        Ok(())
    }

    fn sum_to_owners(&self, _on: &Stream, values: &Read<'_, f32>, own: &mut Write<'_, u16>) -> Result<()> {
        check!(values.len() == own.len(), "TP1 sum_to_owners length mismatch: {} != {}", values.len(), own.len());
        Err(Error::new(
            "TP1 LocalIdentity has no remote peers: run local FP32->BF16 narrowing directly on the compute stream",
        ))
    }

    fn reserve_band(&self, _on: &Stream, band: Band, own: &mut Write<'_, f32>) -> Result<()> {
        check!(band.values == own.len(), "TP1 reserve_band length mismatch: {} != {}", band.values, own.len());
        Ok(())
    }

    fn send_band(&self, _on: &Stream, values: usize, _at: u32) -> Result<()> {
        check!(values > 0, "TP1 send_band of 0 values");
        Ok(())
    }

    fn sum_band(
        &self, _on: &Stream, own: &Read<'_, f32>, values: usize, _to: &mut Write<'_, u16>, _columns: Columns,
    ) -> Result<()> {
        check!(own.len() == values, "TP1 sum_band length mismatch: {} != {}", own.len(), values);
        Err(Error::new(
            "TP1 LocalIdentity has no remote peers: run local band FP32->BF16 store directly on the compute stream",
        ))
    }

    fn send_band_in(&self, _on: &Stream, values: usize, _at: u32, slot: usize) -> Result<()> {
        check!(values > 0 && slot < 8, "TP1 send_band_in invalid values={values} slot={slot}");
        Ok(())
    }

    fn sum_band_in(
        &self, _on: &Stream, own: &Read<'_, f32>, _to: &mut Write<'_, u16>, _columns: Columns, slot: usize,
    ) -> Result<()> {
        check!(slot < 8 && !own.is_empty(), "TP1 sum_band_in invalid slot={slot}");
        Err(Error::new(
            "TP1 LocalIdentity has no remote peers: run local band FP32->BF16 store directly on the compute stream",
        ))
    }

    fn read_ahead(&self, _first: &Read<'_, u8>, _second: Option<&Read<'_, u8>>) -> Result<()> {
        Ok(())
    }

    fn read_ahead_too(&self, _third: &Read<'_, u8>) -> Result<()> {
        Ok(())
    }

    fn read_after(&self, _nanoseconds: u32) -> Result<()> {
        Ok(())
    }

    fn wait_for_reads(&self, _on: &Stream) -> Result<()> {
        Ok(())
    }

    fn gather_host(&self, own: &[u8]) -> Result<Vec<u8>> {
        Ok(own.to_vec())
    }

    fn wait_for_all(&self, _within: Duration) -> Result<()> {
        Ok(())
    }

    fn vote(&self, yes: bool) -> Result<bool> {
        Ok(yes)
    }

    fn check(&self) -> Result<()> {
        Ok(())
    }
}
