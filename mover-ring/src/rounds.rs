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
