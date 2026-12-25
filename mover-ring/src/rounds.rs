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

/// Whether everybody's bytes go around a ring of cables, one half each way, instead of straight to all others:
/// `run_direct_ring4_allgather`. `both` says whether they may use both rails.
pub fn goes_around(op: u32, in_phases: bool, cables: bool, both: bool) -> bool {
    op == 8 && in_phases && cables && both
}

/// Whom `me` sends to in a step if they do, in which area that one gets it, and in which area `me` has it, or `None` for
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
