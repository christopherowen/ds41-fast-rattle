//! Which bytes go from which rank to which: the functions of the Rattle package `rounds`, which has the proofs.
//!
//! There it is proved that after each collective every rank has every piece exactly once, and that each sum has each
//! rank's part once. Here is the same once more, because the thread that posts can't ask another process.
//! `tests/rounds_diff.cpp` compares both with the C++, by way of the program `rounds_table` for this file.

/// Bytes of a slot that go out, and bytes that come in from one peer.
pub const ROOM: u64 = 37_748_736;
pub const AREA: u64 = 12_582_912;
const HALF: u64 = AREA / 2;
/// From this many bytes on, a piece goes over both rails: `kGpuDirectRingRsbalMinBytes`.
pub const BOTH_RAILS: u64 = 24_576;
/// The same if the ranks have cables to their neighbours only.
pub const BOTH_CABLES: u64 = 4_096;
/// Pieces with more bytes than this go in phases: `kGpuDirectRingPairwiseMinBytes`.
pub const ONE_PHASE: u64 = 524_288;
/// In a ring of cables, everybody's bytes go around if they are more than this: `kRing4AgDefaultMinBytes`.
pub const AROUND: u64 = 131_072;
/// There, the neighbours pass everybody's numbers on if a rank has this many bytes of them:
/// `kDefaultBf16AgMinBytes`.
pub const PASSED_ON: u64 = 65_536;
/// The bit of `flags` that says that a rank reads only some of the others' rows: `kRingFlagSwaBoundary`.
pub const LAST_ROWS: u32 = 64;

/// What an operation sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    /// Everybody gets the same bytes, in waves of `len`.
    Whole { waves: u32, len: u64 },
    /// The bytes lie in the order of the partners.
    Partners { len: u64 },
    /// The bytes lie in the order of the ranks.
    Ranks { len: u64 },
    /// Each rank adds its share of `count` numbers up, and everybody gets the sums.
    Sum { count: u64 },
    /// The same in waves, with shares of `len` bytes.
    Sums { waves: u32, len: u64 },
}

/// An operation whose sizes are fine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    work: Work,
    /// Whether one pair of ranks after the other exchanges its pieces, so that no switch has to queue them.
    pub in_phases: bool,
}

/// `len` bytes that lie at `from` here and go to `at` there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub from: u64,
    pub at: u64,
    pub len: u64,
}

fn quarter(count: u64) -> u64 {
    count / 16 * 4
}

fn share(count: u64, rank: u32) -> u64 {
    if rank == 3 { count - 3 * quarter(count) } else { quarter(count) }
}

/// What an operation asks for, or `None` if it is unknown or doesn't fit.
pub fn check(op: u32, items: u64, width: u32, extra: u32) -> Option<Job> {
    if items == 0 || items > ROOM {
        return None;
    }
    let floats = width == 0 || width == 4;
    let rows = u64::from(extra % 65536);
    let work = match op {
        1 if floats => Work::Whole { waves: 1, len: 4 * items },
        3 if floats => Work::Sum { count: items },
        4 if width != 0 => Work::Ranks { len: items.checked_mul(u64::from(width))? },
        6 if floats => Work::Partners { len: 4 * items },
        7 if width == 0 || width == 2 => Work::Whole { waves: 1, len: 2 * items },
        8 if width <= 1 => Work::Whole { waves: 1, len: items },
        10 if floats && items == 5120 * u64::from(extra) => Work::Whole { waves: 4, len: items },
        11 if floats && items == 5120 * u64::from(extra) => Work::Sums { waves: 4, len: items / 4 },
        12 if floats && matches!(extra / 65536, 0 | 2560) && items == 5120 * rows => {
            Work::Sums { waves: 2, len: items / 2 }
        }
        _ => return None,
    };
    let fits = match work {
        Work::Whole { waves, len } => len <= AREA && u64::from(waves) * len <= AREA,
        Work::Partners { len } => len <= AREA,
        Work::Ranks { len } => len <= ROOM / 4,
        Work::Sum { count } => 16 <= count && 4 * share(count, 3) <= HALF,
        Work::Sums { waves, len } => len % 4 == 0 && len <= HALF && u64::from(waves) * len <= HALF,
    };
    let in_phases = match work {
        Work::Whole { len, .. } => op == 8 && len > ONE_PHASE,
        Work::Partners { len } | Work::Ranks { len } => len > ONE_PHASE,
        _ => false,
    };
    fits.then_some(Job { work, in_phases })
}

impl Job {
    pub fn waves(&self) -> u32 {
        match self.work {
            Work::Whole { waves, .. } | Work::Sums { waves, .. } => waves,
            _ => 1,
        }
    }

    /// Whether the ranks add up what comes in and then send the sums.
    pub fn has_sum(&self) -> bool {
        matches!(self.work, Work::Sum { .. } | Work::Sums { .. })
    }

    /// What `to` gets first, if it has this rank's pieces in `area`.
    pub fn first(&self, wave: u32, to: u32, area: u32) -> Piece {
        let (wave, to, area) = (u64::from(wave), u64::from(to), u64::from(area));
        match self.work {
            Work::Whole { len, .. } => Piece { from: wave * len, at: wave * len, len },
            Work::Partners { len } => Piece { from: area * len, at: 0, len },
            Work::Ranks { len } => Piece { from: to * len, at: 0, len },
            Work::Sum { count } => Piece { from: 4 * to * quarter(count), at: HALF, len: 4 * share(count, to as u32) },
            Work::Sums { len, .. } => Piece { from: (4 * wave + to) * len, at: HALF + wave * len, len },
        }
    }

    /// The sums that all others get from `me`.
    pub fn second(&self, wave: u32, me: u32) -> Piece {
        match self.work {
            Work::Sum { count } => Piece { from: 0, at: 0, len: 2 * share(count, me) },
            Work::Sums { len, .. } => {
                Piece { from: u64::from(wave) * (len / 2), at: u64::from(wave) * (len / 2), len: len / 2 }
            }
            _ => Piece { from: 0, at: 0, len: 0 },
        }
    }
}

/// The rank that has `me`'s pieces in `area`, and whose pieces `me` has there: `ring_peer_rank`.
pub fn partner(me: u32, area: u32) -> u32 {
    me ^ (area + 1)
}

/// In which order a rank serves the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// No two ranks start with the same one.
    Turns,
    /// The same, but the opposite rank of a ring of cables comes first, because its piece has to go through another.
    FarFirst,
    /// One partner after the other.
    Phases,
    /// Both neighbours of a ring of cables at once, and then the opposite rank.
    TwoPhases,
}

/// The order for an operation. `cables` says that each rank has cables to its neighbours only.
pub fn way(op: u32, in_phases: bool, cables: bool) -> Way {
    match (in_phases, cables) {
        (true, false) => Way::Phases,
        (true, true) => Way::TwoPhases,
        (false, true) if !matches!(op, 4 | 6 | 8) => Way::FarFirst,
        (false, _) => Way::Turns,
    }
}

/// Whom `me` sends to in a step, and in which area that one gets it.
pub fn turn(me: u32, step: u32, way: Way) -> (u32, u32) {
    let step = step as usize;
    let far = match way {
        Way::Phases => return (partner(me, step as u32), step as u32),
        Way::TwoPhases => return (partner(me, [0, 2, 1][step]), [0, 2, 1][step]),
        Way::Turns => [1, 2, 3][step],
        Way::FarFirst => [2, 1, 3][step],
    };
    let to = (me + far) % 4;
    (to, (to ^ me) - 1)
}

/// How the pieces of an operation get to where they belong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Straight from each rank to all others.
    Straight(Way),
    /// Around a ring of cables, one half each way: `run_direct_ring4_allgather`.
    Around,
    /// To both neighbours in a ring of cables, and each of them passes one half on: `ring4_add_gather`.
    PassedOn,
    /// To the neighbours in a ring of cables, first numbers and then sums of two: `run_ring4_paired_rs`.
    InPairs,
    /// To those ranks that read them: `run_ring4_swa_boundary`.
    ToReaders,
}

/// The route of an operation whose pieces have `len` bytes. In a ring of cables only `Straight` needs a processor of
/// another rank to pass something on.
pub fn route(op: u32, flags: u32, len: u64, in_phases: bool, cables: bool) -> Route {
    if cables && op == 8 && flags / LAST_ROWS % 2 == 1 {
        Route::ToReaders
    } else if cables && op == 8 && len > AROUND && both_rails(flags, len, cables) {
        Route::Around
    } else if op == 7 && passes_on(op, len, cables) {
        Route::PassedOn
    } else if cables && op == 6 && in_phases {
        Route::InPairs
    } else {
        Route::Straight(way(op, in_phases, cables))
    }
}

/// Whether the neighbours pass on what everybody gets, `len` bytes of each rank: `ring4_native_ag`. That may be the
/// second round of a sum in waves too, but not that of a sum in one go, nor numbers that every rank adds up itself.
pub fn passes_on(op: u32, len: u64, cables: bool) -> bool {
    cables && matches!(op, 7 | 11 | 12) && len >= PASSED_ON
}

/// The only rail that a half takes if it is passed on, or `None` if it takes both. Four waves have flags for one rail
/// each, and so they take turns: `ring4_add_gather`.
pub fn rail_passed_on(waves: u32, wave: u32, back: bool, both: bool) -> Option<u32> {
    match (both, waves) {
        (false, _) => Some(0),
        (true, 4) => Some((wave + u32::from(back)) % 2),
        (true, _) => None,
    }
}

/// What `me` passes on after both neighbours got everything: to whom, into which area, and in which area it has it. That
/// is the first half of what came from the rank before, or, `back`, the second half of what came from the one after.
pub fn passed_on(me: u32, back: bool) -> (u32, u32, u32) {
    let (to, from) = if back { ((me + 3) % 4, (me + 1) % 4) } else { ((me + 1) % 4, (me + 3) % 4) };
    (to, (to ^ from) - 1, (me ^ from) - 1)
}

/// To whom `me` sends this one of its three pieces if sums go in pairs. It gets into the area with the same number.
///
/// The pieces are the numbers for the ranks `me ^ 1`, `me ^ 2` and `me ^ 3`, and `me ^ 1` gets the first two. Then `me`
/// adds what it got of the second kind to its third piece, and sends that sum. So each rank adds the numbers up in the
/// same order as everywhere else: `(0 + 1) + (2 + 3)`.
pub fn in_pairs(me: u32, area: u32) -> u32 {
    if area == 2 { me ^ 3 } else { me ^ 1 }
}

/// The first or the second part of a piece of a sum in pairs. The first one ends at a cache line, and what is added to
/// it can go on while the second one still comes: `ring4_paired_segment`.
pub fn part(piece: Piece, second: bool) -> Piece {
    let first = piece.len / 512 * 256;
    if second {
        Piece { from: piece.from + first, at: piece.at + first, len: piece.len - first }
    } else {
        Piece { len: first, ..piece }
    }
}

/// Whether `me` reads the last rows of rank `from`: `swa_boundary_needed`. The window of its first rows begins in those of
/// the rank before it, and what stays for the next pass is all in those of rank 3.
pub fn reads(me: u32, from: u32) -> bool {
    from != me && (from + 1 == me || from == 3)
}

/// Whether it is `me` that sends the last rows of rank `from` to `to`, if only those get them that read them:
/// `swa_boundary_sender`. Only rank 1 reads rows of the rank opposite to it, and gets them from rank 2.
pub fn gives(me: u32, to: u32, from: u32) -> bool {
    reads(to, from) && me == if from ^ to == 2 { to + 1 } else { from }
}

/// Whom `me` sends to in a step if everything goes around, in which area that one gets it, and in which area `me` has it, or `None` for
/// its own bytes. The second half goes `back`, to the rank before.
pub fn around(me: u32, step: u32, back: bool) -> (u32, u32, Option<u32>) {
    let (to, from) = if back { ((me + 3) % 4, (me + step) % 4) } else { ((me + 1) % 4, (me + 4 - step) % 4) };
    (to, (to ^ from) - 1, source(me, from))
}

/// Where `me` has the piece of `rank`, or `None` if that is its own: `ring_peer_index`.
pub fn source(me: u32, rank: u32) -> Option<u32> {
    (me ^ rank).checked_sub(1)
}

/// Whether a piece goes over both rails: `ring_use_dual_rail`.
pub fn both_rails(flags: u32, len: u64, cables: bool) -> bool {
    flags % 2 == 1 && len >= if cables { BOTH_CABLES } else { BOTH_RAILS }
}

/// What each rail takes of a piece.
pub fn halves(piece: Piece, both: bool) -> (Piece, Option<Piece>) {
    if !both {
        return (piece, None);
    }
    let half = piece.len / 2;
    (Piece { len: half, ..piece }, Some(Piece { from: piece.from + half, at: piece.at + half, len: piece.len - half }))
}

/// Which operation adds up a part with `count` numbers of a sum with `all`: `ring_direct_mr_select_op`.
pub fn op_for_sum(all: u64, count: u64, rounded: bool) -> u32 {
    if rounded && all >= 16_384 && count >= 16 { 3 } else { 1 }
}

/// Part `nth` of something long: where it starts, and its length. `most` is above 0.
pub fn chunk(all: u64, most: u64, nth: u64) -> Option<(u64, u64)> {
    let from = nth.checked_mul(most)?;
    (from < all).then(|| (from, most.min(all - from)))
}

/// Whether a GPU may ask for the next operation before it has read this one, whose pieces have `len` bytes.
pub fn may_overlap(len: u64) -> bool {
    len > ONE_PHASE
}

/// Exchanges for the small gather and argmax of the CPUs, or zero for a bad rank or group size.
pub fn host_steps(ranks: u32, me: u32) -> u32 {
    if me >= ranks { 0 } else if ranks == 2 { 1 } else if ranks == 4 { 2 } else { 0 }
}

/// Whom `me` exchanges with first (step 0) and then (step 1), if two exchanges bring everything to everybody.
pub fn hop(me: u32, step: u32) -> u32 {
    me ^ (1 << step)
}

/// First rank sent, first rank received and number of ranks in each block of a small gather.
/// The first exchange fills a pair. Only four ranks need the second exchange, of whole pairs.
pub fn host_block(me: u32, step: u32) -> (u32, u32, u32) {
    let peer = hop(me, step);
    if step == 0 { (me, peer, 1) } else { (me / 2 * 2, peer / 2 * 2, 2) }
}

/// The quarter that `me` sends in each of the three steps of a scattered gather.
pub fn quarter_sent(me: u32, step: u32) -> u32 {
    me ^ [1, 3, 2][step as usize]
}

// ============================================================================
// Unified TP1..TP4 collective schedules (`ds41-fast` v0.19.0 parity)
// ============================================================================

use crate::topology::{WorldSize, op_is_bulk, op_root, peer_rank, remote_peer_index, uses_rx_credit_for_op};

/// Dual-rail selection for TP2/3 matches the GPU's State::both_rails, including forced splits.
pub fn both_rails_world(flags: u32, bytes: u64, enabled: bool, threshold: u64) -> bool {
    bytes >= 2 && (flags & 2 != 0 || (enabled && flags & 1 != 0 && bytes >= threshold))
}

/// Extended op codes matching `ds41::comm::GpuDirectRingOp` in v0.19.0.
pub mod world_op {
    pub const IDENTITY: u32 = 0;
    pub const ALLREDUCE_F32_1HOP: u32 = 1;
    pub const ALLREDUCE_BF16_1HOP: u32 = 2;
    pub const RS_F32_AG_BF16_2ROUND: u32 = 3;
    pub const ALLTOALL_FP8_1HOP: u32 = 4;
    pub const ALLGATHER_FP8_1HOP: u32 = 5;
    pub const PREFILL_RS_F32_TO_BF16: u32 = 6;
    pub const ALLGATHER_BF16_1HOP: u32 = 7;
    pub const ALLGATHER_BYTES_1HOP: u32 = 8;
    pub const ALLTOALL_VAR_BYTES_1HOP: u32 = 9;
    pub const WORMHOLE_LOW_M_1HOP_AR: u32 = 10;
    pub const WORMHOLE_HIGH_M_RS_F32_AG_BF16: u32 = 11;
    pub const WORMHOLE_2WAVE_RS_F32_AG_BF16: u32 = 12;
    pub const BCAST_ROOT0_BYTES_1HOP: u32 = 13;
    /// TP3 rank-2 Q-tail BF16 broadcast (`QTAIL_ROOT2_BF16`).
    pub const QTAIL_ROOT2_BF16: u32 = 14;
    /// TP3 2-wave MoE FP32 all-reduce (`MESH3_2WAVE_F32_1HOP`).
    pub const MESH3_2WAVE_F32_1HOP: u32 = 15;
}

/// Default TP3 prefill all-gather chunk cap (`DS41_TP3_AG_CHUNK_KB = 4096`).
pub const TP3_DEFAULT_AG_CHUNK_BYTES: u64 = 4 << 20;
/// TP2 RS+AG threshold (`8 * 5120 = 40_960` f32 elements).
pub const TP2_RSAG_MIN_ELEMS: u64 = 40_960;
/// TP3 attention RS+AG threshold (`DS41_DECODE_RSAG_MIN_BYTES_ATTN = 327_680` B = 81_920 f32).
pub const TP3_RSAG_MIN_ELEMS_ATTN: u64 = 81_920;
/// TP3 MoE RS+AG threshold (`DS41_DECODE_RSAG_MIN_BYTES = 524_288` B = 131_072 f32).
pub const TP3_RSAG_MIN_ELEMS_MOE: u64 = 131_072;
/// TP4 switchless `ring4` BF16 all-gather relay-free threshold (`DS41_RING4_BF16_AG_MIN_BYTES`).
pub const RING4_BF16_AG_MIN_BYTES: u64 = 65_536;
/// TP4 switchless `ring4` native 2-way byte all-gather threshold (`DS41_RING4_AG_MIN_BYTES`).
pub const RING4_AG_MIN_BYTES: u64 = 131_072;

/// Alignment unit for RS+AG rank partitions: 64 elements for TP2/TP3, 4 elements for TP4.
pub const fn partition_align(world: WorldSize) -> u64 {
    match world {
        WorldSize::Tp1 => 1,
        WorldSize::Tp2 | WorldSize::Tp3 => 64,
        WorldSize::Tp4 => 4,
    }
}

/// Per-rank partition `(offset, len)` of `count` elements across `world` ranks
/// (`ds41::comm::ring_make_partition`).
///
/// Every rank `0..world-1` gets `base = (count / world) & !(align - 1)` elements, and the last
/// rank `world - 1` gets `count - (world - 1) * base`. All partitions cover `0..count` contiguously
/// and disjointly.
pub const fn partition_share(world: WorldSize, count: u64, rank: u32) -> (u64, u64) {
    let w = world.as_u32() as u64;
    if rank >= world.as_u32() {
        return (0, 0);
    }
    if matches!(world, WorldSize::Tp1) {
        return (0, count);
    }
    let align = partition_align(world);
    let base = (count / w) / align * align;
    let offset = rank as u64 * base;
    let len = if rank + 1 == world.as_u32() { count - offset } else { base };
    (offset, len)
}

/// Unified TP1..TP4 work descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldWork {
    /// TP1 local identity: zero wire transfers.
    Identity { bytes: u64 },
    /// Broadcast / all-exchange of `len` bytes per wave (`1..=4` waves).
    Whole { waves: u32, len: u64 },
    /// Pre-partitioned peer slices indexed by local peer index `k in 0..world.peers()`.
    Partners { len: u64 },
    /// All-to-all slices indexed by destination rank `0..world`.
    Ranks { len: u64 },
    /// 2-round FP32 reduce-scatter + BF16 all-gather over `count` floats.
    Sum { count: u64 },
    /// Multi-wave 2-round FP32 reduce-scatter + BF16 all-gather (TP4 Wormhole).
    Sums { waves: u32, len: u64 },
    /// Rooted 1-to-all broadcast from `root` (`BCAST_ROOT0` or `QTAIL_ROOT2`).
    Rooted { root: u32, len: u64 },
}

/// Validated TP1..TP4 collective job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldJob {
    pub world: WorldSize,
    pub op: u32,
    pub work: WorldWork,
    pub in_phases: bool,
    pub needs_rx_credit: bool,
}

/// Validates an operation descriptor for `world in {1, 2, 3, 4}` without silent integer truncation.
pub fn check_world(world: WorldSize, op: u32, items: u64, width: u32, extra: u32) -> Option<WorldJob> {
    if items == 0 || items > ROOM {
        return None;
    }
    if matches!(world, WorldSize::Tp1) {
        let elem_bytes = match width {
            0 => 4u64,
            w => u64::from(w),
        };
        let bytes = items.checked_mul(elem_bytes)?;
        return Some(WorldJob {
            world,
            op: world_op::IDENTITY,
            work: WorldWork::Identity { bytes },
            in_phases: false,
            needs_rx_credit: false,
        });
    }

    // Reject world-incompatible ops explicitly (fail-closed).
    let needs_four = matches!(
        op,
        world_op::WORMHOLE_LOW_M_1HOP_AR
            | world_op::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            | world_op::WORMHOLE_2WAVE_RS_F32_AG_BF16
    );
    let needs_three = matches!(op, world_op::QTAIL_ROOT2_BF16 | world_op::MESH3_2WAVE_F32_1HOP);
    if (needs_four && !matches!(world, WorldSize::Tp4)) || (needs_three && !matches!(world, WorldSize::Tp3)) {
        return None;
    }

    let floats = width == 0 || width == 4;
    let halves_w = width == 0 || width == 2;
    let bytes_w = width <= 1;
    let w_u64 = u64::from(world.as_u32());
    let peers_u64 = world.peers() as u64;

    let work = match op {
        world_op::ALLREDUCE_F32_1HOP if floats => WorldWork::Whole { waves: 1, len: items.checked_mul(4)? },
        world_op::RS_F32_AG_BF16_2ROUND if floats => WorldWork::Sum { count: items },
        world_op::ALLTOALL_FP8_1HOP if width != 0 => WorldWork::Ranks { len: items.checked_mul(u64::from(width))? },
        world_op::PREFILL_RS_F32_TO_BF16 if floats => WorldWork::Partners { len: items.checked_mul(4)? },
        world_op::ALLGATHER_BF16_1HOP if halves_w => WorldWork::Whole { waves: 1, len: items.checked_mul(2)? },
        world_op::ALLGATHER_BYTES_1HOP if bytes_w => WorldWork::Whole { waves: 1, len: items },
        world_op::WORMHOLE_LOW_M_1HOP_AR if floats && items == 5120 * u64::from(extra) => {
            WorldWork::Whole { waves: 4, len: items }
        }
        world_op::WORMHOLE_HIGH_M_RS_F32_AG_BF16 if floats && items == 5120 * u64::from(extra) => {
            WorldWork::Sums { waves: 4, len: items / 4 }
        }
        world_op::WORMHOLE_2WAVE_RS_F32_AG_BF16
            if floats && matches!(extra / 65536, 0 | 2560) && items == 5120 * u64::from(extra % 65536) =>
        {
            WorldWork::Sums { waves: 2, len: items / 2 }
        }
        world_op::BCAST_ROOT0_BYTES_1HOP if bytes_w => WorldWork::Rooted { root: 0, len: items },
        world_op::QTAIL_ROOT2_BF16 if halves_w => WorldWork::Rooted { root: 2, len: items.checked_mul(2)? },
        world_op::MESH3_2WAVE_F32_1HOP if floats && (17..=64).contains(&extra) && items == 5120 * u64::from(extra) => {
            // 2 equal waves of 2560 FP32 cols per row = 10_240 bytes/row/wave.
            WorldWork::Whole { waves: 2, len: items.checked_mul(2)? }
        }
        _ => return None,
    };

    let fits = match work {
        WorldWork::Identity { .. } => true,
        WorldWork::Whole { waves, len } => {
            (1..=4).contains(&waves)
                && len > 0
                && len <= AREA
                && u64::from(waves).checked_mul(len).is_some_and(|tot| tot <= AREA && tot <= ROOM)
        }
        WorldWork::Partners { len } => {
            len > 0 && len <= AREA && peers_u64.checked_mul(len).is_some_and(|tot| tot <= ROOM)
        }
        WorldWork::Ranks { len } => len > 0 && len <= AREA && w_u64.checked_mul(len).is_some_and(|tot| tot <= ROOM),
        WorldWork::Sum { count } => {
            let last_rank = world.as_u32() - 1;
            let (_, last_len) = partition_share(world, count, last_rank);
            count >= world.rsag_floor_elems()
                && count.checked_mul(4).is_some_and(|b| b <= ROOM)
                && last_len.checked_mul(4).is_some_and(|b| b <= HALF)
                && last_len.checked_mul(2).is_some_and(|b| b <= crate::layout::SUMMED as u64)
        }
        WorldWork::Sums { waves, len } => {
            (1..=4).contains(&waves)
                && len > 0
                && len.is_multiple_of(4)
                && len <= HALF
                && u64::from(waves).checked_mul(len).is_some_and(|tot| tot <= HALF)
                && u64::from(waves).checked_mul(len).and_then(|t| t.checked_mul(4)).is_some_and(|tot| tot <= ROOM)
        }
        WorldWork::Rooted { root, len } => world.valid_rank(root) && len > 0 && len <= AREA && len <= ROOM,
    };
    if !fits {
        return None;
    }

    let peer_bytes = match work {
        WorldWork::Identity { .. } => 0,
        WorldWork::Whole { len, .. } | WorldWork::Partners { len } | WorldWork::Ranks { len } => len,
        WorldWork::Rooted { len, .. } => len,
        WorldWork::Sum { count } => partition_share(world, count, world.as_u32() - 1).1 * 4,
        WorldWork::Sums { len, .. } => len,
    };

    let in_phases = match world {
        WorldSize::Tp4 => match work {
            WorldWork::Whole { len, .. } => op == world_op::ALLGATHER_BYTES_1HOP && len > ONE_PHASE,
            WorldWork::Partners { len } | WorldWork::Ranks { len } => len > ONE_PHASE,
            _ => false,
        },
        WorldSize::Tp3 | WorldSize::Tp2 => op_is_bulk(op) && peer_bytes > ONE_PHASE,
        WorldSize::Tp1 => false,
    };

    let needs_rx_credit = uses_rx_credit_for_op(world, op, peer_bytes, ONE_PHASE);
    Some(WorldJob { world, op, work, in_phases, needs_rx_credit })
}

impl WorldJob {
    pub const fn waves(&self) -> u32 {
        match self.work {
            WorldWork::Whole { waves, .. } | WorldWork::Sums { waves, .. } => waves,
            _ => 1,
        }
    }

    pub const fn has_sum(&self) -> bool {
        matches!(self.work, WorldWork::Sum { .. } | WorldWork::Sums { .. })
    }

    /// What `sender` writes to `to` in round 1 of `wave` (`local_area` is `sender`'s peer index for `to`).
    pub fn first(&self, wave: u32, to: u32, local_area: u32) -> Piece {
        let wave_u64 = u64::from(wave);
        match self.work {
            WorldWork::Identity { .. } => Piece { from: 0, at: 0, len: 0 },
            WorldWork::Whole { len, .. } => Piece { from: wave_u64 * len, at: wave_u64 * len, len },
            WorldWork::Partners { len } => Piece { from: u64::from(local_area) * len, at: 0, len },
            WorldWork::Ranks { len } => Piece { from: u64::from(to) * len, at: 0, len },
            WorldWork::Sum { count } => {
                let (off, len) = partition_share(self.world, count, to);
                Piece { from: 4 * off, at: HALF, len: 4 * len }
            }
            WorldWork::Sums { len, .. } => {
                Piece { from: (4 * wave_u64 + u64::from(to)) * len, at: HALF + wave_u64 * len, len }
            }
            WorldWork::Rooted { len, .. } => Piece { from: 0, at: 0, len },
        }
    }

    /// What `me` broadcasts from its `aux` buffer in round 2 of a sum.
    pub fn second(&self, wave: u32, me: u32) -> Piece {
        match self.work {
            WorldWork::Sum { count } => {
                let (_, len) = partition_share(self.world, count, me);
                Piece { from: 0, at: 0, len: 2 * len }
            }
            WorldWork::Sums { len, .. } => {
                Piece { from: u64::from(wave) * (len / 2), at: u64::from(wave) * (len / 2), len: len / 2 }
            }
            _ => Piece { from: 0, at: 0, len: 0 },
        }
    }

    /// Remote RX area on `peer` where `me`'s write lands (handles TP3 asymmetry `1 - k`!).
    pub fn remote_area(&self, me: u32, local_area: u32) -> Option<(u32, u32)> {
        let to = peer_rank(me, local_area, self.world)?;
        let remote = remote_peer_index(me, local_area, self.world)?;
        Some((to, remote))
    }

    /// Whether `sender` participates as a sender in a rooted op (all ranks send for non-rooted ops).
    pub const fn rank_sends(&self, sender: u32) -> bool {
        match op_root(self.op) {
            Some(root) => sender == root,
            None => !matches!(self.world, WorldSize::Tp1),
        }
    }
}

/// Selects the decode/prefill all-reduce op across TP1..TP4 (`select_ring_direct_mode`):
/// - `TP1`: `IDENTITY` (0, zero wire traffic, zero sync)
/// - `TP2`: `RS_F32_AG_BF16` (3) when `rounded && all >= 40_960 && count >= 128`, else `ALLREDUCE_F32_1HOP` (1)
/// - `TP3`: `RS_F32_AG_BF16` (3) when `rounded && all >= threshold && count >= 192`
///   (`threshold = 81_920` for attention, `131_072` for MoE), else `ALLREDUCE_F32_1HOP` (1)
/// - `TP4`: matches `op_for_sum(all, count, rounded)` identically
pub const fn op_for_sum_world(world: WorldSize, all: u64, count: u64, rounded: bool, is_attn: bool) -> u32 {
    match world {
        WorldSize::Tp1 => world_op::IDENTITY,
        WorldSize::Tp2 => {
            if rounded && all >= TP2_RSAG_MIN_ELEMS && count >= 128 {
                world_op::RS_F32_AG_BF16_2ROUND
            } else {
                world_op::ALLREDUCE_F32_1HOP
            }
        }
        WorldSize::Tp3 => {
            let min_all = if is_attn { TP3_RSAG_MIN_ELEMS_ATTN } else { TP3_RSAG_MIN_ELEMS_MOE };
            if rounded && all >= min_all && count >= 192 {
                world_op::RS_F32_AG_BF16_2ROUND
            } else {
                world_op::ALLREDUCE_F32_1HOP
            }
        }
        WorldSize::Tp4 => {
            if rounded && all >= 16_384 && count >= 16 {
                world_op::RS_F32_AG_BF16_2ROUND
            } else {
                world_op::ALLREDUCE_F32_1HOP
            }
        }
    }
}

/// Equal-round chunk sizing for TP3 long prefill all-gathers (`DS41_TP3_AG_CHUNK_KB = 4096`):
/// splits `total_bytes` into `ceil(total_bytes / max_chunk)` nearly equal rounds (aligned to 16 B).
pub fn tp3_ag_chunk_bytes(total_bytes: u64, max_chunk: u64) -> u64 {
    if total_bytes == 0 || max_chunk == 0 || total_bytes <= max_chunk {
        return total_bytes;
    }
    let rounds = total_bytes.div_ceil(max_chunk);
    total_bytes.div_ceil(rounds).next_multiple_of(16).min(max_chunk)
}

/// Relay-free TP4 `ring4` Paired Reduce-Scatter stage partners (`DS41_RING4_PAIRED_RS=1`):
/// - Stage 1 exchanges raw FP32 operands along direct cables `0 <-> 1` and `2 <-> 3` (`me ^ 1`)
///   so each pair forms exact FP32 pair sums `p01 = r0 + r1` and `p23 = r2 + r3`.
/// - Stage 2 exchanges the FP32 pair sums along direct cables `0 <-> 3` and `1 <-> 2` (`me ^ 3`)
///   so every rank forms exact canonical `(p01 + p23)` -> single RNE BF16 rounding with ZERO CPU relay!
pub const fn ring4_paired_rs_stage_partner(me: u32, stage: u32) -> Option<u32> {
    if me >= 4 {
        return None;
    }
    match stage {
        0 => Some(me ^ 1), // 0 <-> 1, 2 <-> 3 (both direct ring4 neighbors!)
        1 => Some(me ^ 3), // 0 <-> 3, 1 <-> 2 (both direct ring4 neighbors!)
        _ => None,
    }
}

/// Relay-free TP4 `ring4` Sparse SWA directed edges (`DS41_RING4_SPARSE_SWA=1`):
/// transfers only what is read (`0->1`, `1->2`, `2->3`, `3->0`, `3->2`, and `3`'s rows forwarded `2->1`).
pub const RING4_SPARSE_SWA_EDGES: [(u32, u32, u32); 6] = [
    (0, 1, 0), // 0 -> 1 (origin 0)
    (1, 2, 1), // 1 -> 2 (origin 1)
    (2, 3, 2), // 2 -> 3 (origin 2)
    (3, 0, 3), // 3 -> 0 (origin 3)
    (3, 2, 3), // 3 -> 2 (origin 3)
    (2, 1, 3), // 2 -> 1 (forwarded origin 3)
];

/// Injective work-request tag encoding `(slot_idx, seq)` into 64 bits (`encode_direct_wr_id`):
/// high 4 bits carry `slot_idx < 3`, low 60 bits carry `seq < 2^60`.
pub const WR_SEQ_BITS: u32 = 60;
pub const WR_SEQ_MASK: u64 = (1u64 << WR_SEQ_BITS) - 1;

pub const fn encode_wr_id(slot: u32, seq: u64) -> Option<u64> {
    if slot >= 3 || seq > WR_SEQ_MASK {
        return None;
    }
    Some(((slot as u64) << WR_SEQ_BITS) | seq)
}

pub const fn decode_wr_id(wr_id: u64) -> (u32, u64) {
    ((wr_id >> WR_SEQ_BITS) as u32, wr_id & WR_SEQ_MASK)
}

/// Host collective step count for `world in {1, 2, 3, 4}`:
/// - `TP1`: 0 (local identity)
/// - `TP2`: 1 (direct pair exchange)
/// - `TP3`: 2 (1-hop triangle to both peers)
/// - `TP4`: 2 (2-step hypercube)
pub const fn host_steps_world(world: WorldSize, me: u32) -> u32 {
    if !world.valid_rank(me) {
        return 0;
    }
    match world {
        WorldSize::Tp1 => 0,
        WorldSize::Tp2 => 1,
        WorldSize::Tp3 | WorldSize::Tp4 => 2,
    }
}

#[cfg(test)]
mod world_tests {
    use super::*;

    #[test]
    fn partitions_cover_exact_and_align_for_all_worlds() {
        for world in WorldSize::ALL {
            for count in [1u64, 15, 16, 63, 64, 128, 192, 5120, 40_960, 81_920, 131_072, 262_144] {
                let mut cursor = 0u64;
                for rank in 0..world.as_u32() {
                    let (off, len) = partition_share(world, count, rank);
                    assert_eq!(off, cursor, "world={world:?} count={count} rank={rank}");
                    if rank + 1 < world.as_u32() {
                        assert_eq!(len % partition_align(world), 0);
                    }
                    cursor += len;
                }
                assert_eq!(cursor, count);
            }
        }
    }

    #[test]
    fn check_world_enforces_world_specific_ops_and_bounds() {
        // TP1 always yields identity with zero wire traffic.
        let j1 = check_world(WorldSize::Tp1, world_op::ALLREDUCE_F32_1HOP, 5120, 4, 0).unwrap();
        assert_eq!(j1.work, WorldWork::Identity { bytes: 20_480 });
        assert!(!j1.in_phases && !j1.needs_rx_credit);

        // TP2 rejects 4-rank Wormhole and 3-rank QTAIL/2wave.
        assert!(check_world(WorldSize::Tp2, world_op::WORMHOLE_LOW_M_1HOP_AR, 5120, 4, 1).is_none());
        assert!(check_world(WorldSize::Tp2, world_op::QTAIL_ROOT2_BF16, 1024, 2, 0).is_none());
        let j2_small = check_world(WorldSize::Tp2, world_op::ALLREDUCE_F32_1HOP, 5120, 4, 0).unwrap();
        assert!(!j2_small.needs_rx_credit); // lockstep decode skips phase_ready_flag RTT!
        let j2_bulk = check_world(WorldSize::Tp2, world_op::ALLGATHER_BYTES_1HOP, ONE_PHASE + 16, 1, 0).unwrap();
        assert!(j2_bulk.needs_rx_credit && j2_bulk.in_phases);

        // TP3 accepts MESH3_2WAVE and QTAIL_ROOT2, rejects TP4 Wormhole, enforces RX credit.
        assert!(check_world(WorldSize::Tp3, world_op::WORMHOLE_2WAVE_RS_F32_AG_BF16, 5120 * 16, 4, 16).is_none());
        let j3_2w = check_world(WorldSize::Tp3, world_op::MESH3_2WAVE_F32_1HOP, 5120 * 24, 4, 24).unwrap();
        assert_eq!(j3_2w.waves(), 2);
        assert!(j3_2w.needs_rx_credit);
        let j3_qt = check_world(WorldSize::Tp3, world_op::QTAIL_ROOT2_BF16, 6 * 512, 2, 0).unwrap();
        assert!(j3_qt.rank_sends(2) && !j3_qt.rank_sends(0) && !j3_qt.rank_sends(1));

        // TP4 rejects TP3-only ops, accepts TP4 Wormhole.
        assert!(check_world(WorldSize::Tp4, world_op::QTAIL_ROOT2_BF16, 512, 2, 0).is_none());
        assert!(check_world(WorldSize::Tp4, world_op::WORMHOLE_LOW_M_1HOP_AR, 5120 * 4, 4, 4).is_some());

        // Large TP2 prefill chunks (up to 8192 rows = 41,943,040 floats, plus awkward unaligned remainders)
        // stepped by `3_145_600` floats MUST always pass `check_world` for RS+AG (`4 * last_len <= HALF`).
        const TP2_CHUNK: u64 = 3_145_600;
        for total in [40_960u64, 128 * 5120, 1024 * 5120, 3_145_696, 4096 * 5120, 8192 * 5120] {
            let mut off = 0;
            while off < total {
                let count = TP2_CHUNK.min(total - off);
                let op = if total >= TP2_RSAG_MIN_ELEMS && count >= 128 {
                    world_op::RS_F32_AG_BF16_2ROUND
                } else {
                    world_op::ALLREDUCE_F32_1HOP
                };
                assert!(
                    check_world(WorldSize::Tp2, op, count, 4, 0).is_some(),
                    "TP2 chunk failed check_world: total={total} off={off} count={count} op={op}"
                );
                off += count;
            }
        }
    }

    #[test]
    fn ring4_paired_rs_uses_only_direct_ring_neighbors() {
        for me in 0..4u32 {
            for stage in 0..2u32 {
                let partner = ring4_paired_rs_stage_partner(me, stage).unwrap();
                let is_neighbor = (me + 1) % 4 == partner || (partner + 1) % 4 == me;
                assert!(is_neighbor, "me={me} stage={stage} partner={partner} must be a direct cable neighbor");
                assert_eq!(ring4_paired_rs_stage_partner(partner, stage), Some(me));
            }
        }
    }

    #[test]
    fn wr_id_encoding_is_injective() {
        for slot in 0..3u32 {
            for seq in [0u64, 1, 2, 42, (1 << 40) + 7, WR_SEQ_MASK] {
                let id = encode_wr_id(slot, seq).unwrap();
                assert_eq!(decode_wr_id(id), (slot, seq));
            }
        }
        assert!(encode_wr_id(3, 1).is_none());
        assert!(encode_wr_id(0, WR_SEQ_MASK + 1).is_none());
    }
}
