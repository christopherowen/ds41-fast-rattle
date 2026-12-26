//! Which rows are needed, who has them, what is kept, and what goes to whom. The Rattle package `engram` has the same
//! functions with proofs. `engram_table` answers the questions of `tests/engram_diff.cpp` with these, and `engram_run`
//! with those, so both are compared with ds41-fast.
//!
//! Two of them find their way faster here: `once` and `Cache` look rows up in hash tables and not in lists.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::ops::Range;

/// The rows that a layer looks up for a token.
pub const HEADS: usize = 24;
/// Bytes of a row: 256 codes and 8 scales.
pub const ROW: u64 = 264;
pub const PAGE: u64 = 4096;
/// Rows of a page. What is left of it is nothing.
pub const IN_PAGE: u64 = 15;
/// More rows than any table has.
pub const MOST: u64 = 1 << 32;
/// Pages that nobody needs and that are read all the same, and the longest run in pages.
pub const GAP: u64 = 1;
pub const LONGEST: u64 = 32;
/// The most rows of a decode pass: `kDecodeGraphMaxM`.
pub const FEW: u32 = 192;
pub const RANKS: u32 = 4;

/// A layer's constants. Each head has rows of its own: `sizes` many, from `starts` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    pub factors: [u64; 4],
    pub sizes: [u32; HEADS],
    pub starts: [u32; HEADS],
}

/// Whether the heads share `rows` rows among themselves, one after the other and with nothing between.
pub fn are_fine(keys: &Keys, rows: u64) -> bool {
    let mut from = 0;
    keys.sizes.iter().zip(&keys.starts).all(|(&size, &start)| {
        let fine = size > 0 && u64::from(start) == from;
        from += u64::from(size);
        fine
    }) && from == rows
}

/// Whether names are given in turn, and there are `count`: the last checks of `ExactHash::validate`.
pub fn are_names(names: &[u32], count: u32) -> bool {
    let mut next = 0;
    names.iter().all(|&name| {
        let fine = u64::from(name) <= next;
        next += u64::from(u64::from(name) == next);
        fine
    }) && next == u64::from(count)
}

/// `row_ids`: the rows for a token and the three before it, the nearest first. `None` if one isn't a token. The keys
/// have to be fine.
pub fn rows(keys: &Keys, names: &[u32], four: &[u32; 4]) -> Option<[u64; HEADS]> {
    let mut parts = [0; 4];
    for ((part, &token), factor) in parts.iter_mut().zip(four).zip(keys.factors) {
        *part = u64::from(*names.get(token as usize)?).wrapping_mul(factor);
    }
    let mut mixed = parts[0];
    Some(std::array::from_fn(|head| {
        // The first eight heads go by two tokens, the next ones by three, and the last ones by all four.
        if head % 8 == 0 {
            mixed ^= parts[head / 8 + 1];
        }
        mixed % u64::from(keys.sizes[head]) + u64::from(keys.starts[head])
    }))
}

/// Rows that follow each other, and that one rank has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub from: u64,
    pub rows: u64,
    pub owner: u32,
    /// How many rows are before them in the owner's file.
    pub before: u64,
}

/// A row of a rank's file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub owner: u32,
    pub local: u64,
}

/// How many rows a rank has.
pub fn held(pieces: &[Piece], rank: u32) -> u64 {
    pieces.iter().filter(|piece| piece.owner == rank).map(|piece| piece.rows).sum()
}

/// Lays pieces one after the other, given their owners and how many rows they have. `None` if these are too many.
pub fn laid(pieces: impl IntoIterator<Item = (u32, u64)>) -> Option<Vec<Piece>> {
    let (mut found, mut from) = (Vec::new(), 0);
    for (owner, rows) in pieces {
        if rows > MOST - from {
            return None;
        }
        let before = held(&found, owner);
        found.push(Piece { from, rows, owner, before });
        from += rows;
    }
    Some(found)
}

/// The rows that `ranks` ranks have in files without a header: evenly split (`div_ceil`), with
/// the last rank holding the remainder. Matches `quarters(rows)` identically when `ranks == 4`.
pub fn split_rows(rows: u64, ranks: u32) -> Vec<u64> {
    assert!((1..=RANKS).contains(&ranks), "unsupported Engram ranks {ranks}");
    let each = rows.div_ceil(u64::from(ranks));
    let mut left = rows;
    (0..ranks)
        .map(|rank| {
            let own = if rank + 1 < ranks { left.min(each) } else { left };
            left -= own;
            own
        })
        .collect()
}

/// The rows that the ranks have in files without a header: a quarter each, and the last rank has the rest.
pub fn quarters(rows: u64) -> [u64; 4] {
    let parts = split_rows(rows, RANKS);
    std::array::from_fn(|rank| parts[rank])
}

/// Who has a row, and which of its rows it is: `map_owned_packed4k_row`. `None` if the table has no such row.
pub fn find(pieces: &[Piece], row: u64) -> Option<Place> {
    let piece = pieces.iter().find(|piece| row < piece.from + piece.rows)?;
    Some(Place { owner: piece.owner, local: piece.before + (row - piece.from) })
}

/// Where a row starts in a file whose rows begin at `start`: `packed_row_file_offset`.
pub fn at(start: u64, local: u64) -> u64 {
    start + local / IN_PAGE * PAGE + local % IN_PAGE * ROW
}

/// How long a file has to be that has so many rows.
pub fn size(start: u64, rows: u64) -> u64 {
    start + rows.div_ceil(IN_PAGE) * PAGE
}

/// Rows without those that are the same as an earlier one, and for each row that was asked for its place among them.
#[derive(Debug, PartialEq, Eq)]
pub struct Once {
    pub rows: Vec<u64>,
    pub which: Vec<usize>,
}

pub fn once(asked: &[u64]) -> Once {
    let (mut rows, mut seen) = (Vec::new(), HashMap::with_capacity(asked.len()));
    let which = asked.iter().map(|&row| {
        *seen.entry(row).or_insert_with(|| {
            rows.push(row);
            rows.len() - 1
        })
    });
    let which = which.collect();
    Once { rows, which }
}

/// Pages that follow each other in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub page: u64,
    pub pages: u64,
}

/// Whether no page is before the one ahead of it, and all are below 2^32.
pub fn is_ordered(pages: &[u64]) -> bool {
    pages.is_sorted() && pages.last().is_none_or(|&last| last < MOST)
}

/// The runs that have all these pages, which are in order: `EngramCoalescingPlan`. They begin and end with a page of
/// the list, and no two have the same page.
pub fn runs(pages: &[u64]) -> Vec<Run> {
    let mut found: Vec<Run> = Vec::new();
    for &page in pages {
        match found.last_mut() {
            Some(run) if page < run.page + run.pages + GAP + 1 && page + 1 - run.page <= LONGEST => {
                run.pages = page + 1 - run.page;
            }
            _ => found.push(Run { page, pages: 1 }),
        }
    }
    found
}

/// A slot, and what follows it in two lists. Rows and slots have 32 bits, since a table has fewer rows.
#[derive(Clone, Copy)]
struct Link {
    row: u32,
    /// The slots that were used just after and before it.
    newer: u32,
    older: u32,
    /// Another slot whose row has the same place in the index.
    next: u32,
}

/// Stands for no slot.
const NONE: u32 = u32::MAX;

/// Which rows are kept in memory, and in which slot: `SessionEngramReplayCache`. If no slot is free, a new row gets
/// that of the row that wasn't used for longest.
///
/// It has all its memory from the start, `Cache::EACH` bytes for each slot, so it doesn't grow while the mover runs.
pub struct Cache {
    /// The first slot of each place in the index. There are as many places as slots.
    first: Vec<u32>,
    /// One for each slot. Those in use form a list, from the one that was used last to the oldest one.
    links: Vec<Link>,
    used: usize,
    newest: u32,
    oldest: u32,
}

impl Cache {
    pub const EACH: usize = size_of::<Link>() + size_of::<u32>();

    /// `None` if there is no memory for so many slots.
    pub fn new(room: usize) -> Option<Self> {
        let (mut first, mut links) = (Vec::new(), Vec::new());
        if u32::try_from(room).is_ok_and(|room| room < NONE) {
            first.try_reserve_exact(room).ok()?;
            links.try_reserve_exact(room).ok()?;
            // This writes to all of it, so that the system finds the memory now.
            first.resize(room, NONE);
            links.resize(room, Link { row: NONE, newer: NONE, older: NONE, next: NONE });
            return Some(Self { first, links, used: 0, newest: NONE, oldest: NONE });
        }
        None
    }

    pub fn room(&self) -> usize {
        self.links.len()
    }

    /// The slots of these rows, and `None` for those that aren't there. They count as used, the last one as the latest.
    pub fn look(&mut self, rows: &[u64]) -> Vec<Option<usize>> {
        rows.iter().map(|&row| self.touch(row).map(|slot| slot as usize)).collect()
    }

    /// Gives each of these rows a slot, and its bytes have to go there before the cache is used again. No row of the
    /// batch loses its slot to another one, since they differ and there is room for them.
    pub fn keep(&mut self, rows: &[u64]) -> Vec<usize> {
        assert!(rows.len() <= self.room(), "{} rows for a cache of {}", rows.len(), self.room());
        rows.iter().map(|&row| self.touch(row).unwrap_or_else(|| self.add(row)) as usize).collect()
    }

    /// Where the slots of a row are listed. Neighbours in the table go to places far from each other.
    fn place(&self, row: u32) -> usize {
        let mixed = u64::from(row.wrapping_mul(0x9E37_79B1));
        ((mixed * self.first.len() as u64) >> 32) as usize
    }

    fn touch(&mut self, row: u64) -> Option<u32> {
        let row = u32::try_from(row).ok()?;
        let mut slot = *self.first.get(self.place(row))?;
        while slot != NONE && self.links[slot as usize].row != row {
            slot = self.links[slot as usize].next;
        }
        if slot == NONE {
            return None;
        }
        self.take_out(slot);
        self.put_first(slot);
        Some(slot)
    }

    /// Only for a row that isn't there.
    fn add(&mut self, row: u64) -> u32 {
        let row = u32::try_from(row).expect("a table has fewer rows");
        let slot = if self.used < self.room() {
            self.used += 1;
            self.used as u32 - 1
        } else {
            let slot = self.oldest;
            self.take_out(slot);
            self.forget(slot);
            slot
        };
        let place = self.place(row);
        let next = std::mem::replace(&mut self.first[place], slot);
        (self.links[slot as usize].row, self.links[slot as usize].next) = (row, next);
        self.put_first(slot);
        slot
    }

    /// Takes a slot out of the index.
    fn forget(&mut self, slot: u32) {
        let Link { row, next, .. } = self.links[slot as usize];
        let place = self.place(row);
        if self.first[place] == slot {
            self.first[place] = next;
            return;
        }
        let mut before = self.first[place] as usize;
        while self.links[before].next != slot {
            before = self.links[before].next as usize;
        }
        self.links[before].next = next;
    }

    /// Takes a slot out of the order of use.
    fn take_out(&mut self, slot: u32) {
        let Link { newer, older, .. } = self.links[slot as usize];
        match newer {
            NONE => self.newest = older,
            newer => self.links[newer as usize].older = older,
        }
        match older {
            NONE => self.oldest = newer,
            older => self.links[older as usize].newer = newer,
        }
    }

    fn put_first(&mut self, slot: u32) {
        let older = std::mem::replace(&mut self.newest, slot);
        (self.links[slot as usize].newer, self.links[slot as usize].older) = (NONE, older);
        match older {
            NONE => self.oldest = slot,
            older => self.links[older as usize].newer = slot,
        }
    }
}

/// A pass, as far as it matters for who needs which rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub tokens: u32,
    /// How many of them are in the first half. All of them, if the pass has no halves.
    pub first: u32,
    /// Whether every rank needs the rows of all tokens.
    pub whole: bool,
}

/// The tokens of a rank's share across `ranks` (`1..=4`). Matches `quarter` when `ranks == 4`.
pub fn share_range(tokens: Range<u32>, rank: u32, ranks: u32) -> Range<u32> {
    assert!((1..=RANKS).contains(&ranks) && rank < ranks, "invalid rank {rank} for {ranks} ranks");
    let left = tokens.end - tokens.start;
    let each = left.div_ceil(ranks);
    let start = (rank * each).min(left);
    tokens.start + start..tokens.start + start + each.min(left - start)
}

/// The tokens of a rank's quarter, if these are shared out: `plan::own` of the mover. The first ranks have more.
pub fn quarter(tokens: Range<u32>, rank: u32) -> Range<u32> {
    share_range(tokens, rank, RANKS)
}

impl Pass {
    fn half(&self, token: u32) -> Range<u32> {
        if token < self.first { 0..self.first } else { self.first..self.tokens }
    }

    /// Whether a rank needs a token's rows.
    pub fn wants(&self, rank: u32, token: u32) -> bool {
        self.wants_for_world(rank, token, RANKS)
    }

    /// World-parameterized `wants` across `ranks in 1..=4`.
    pub fn wants_for_world(&self, rank: u32, token: u32, ranks: u32) -> bool {
        token < self.tokens && (self.whole || share_range(self.half(token), rank, ranks).contains(&token))
    }

    /// The rank that needs a token's rows if the pass is shared out. No other one does.
    pub fn asker(&self, token: u32) -> u32 {
        self.asker_for_world(token, RANKS)
    }

    /// World-parameterized `asker` across `ranks in 1..=4`.
    pub fn asker_for_world(&self, token: u32, ranks: u32) -> u32 {
        let half = self.half(token);
        (token - half.start) / (half.end - half.start).div_ceil(ranks)
    }
}

/// The numbers of the rows that `from` sends to `to`, in order: row `24 * t + h` is token `t`'s for head `h`. `owners`
/// says for each row of the pass who has it.
pub fn sent(owners: &[u32], pass: &Pass, from: u32, to: u32) -> Vec<u32> {
    let numbered = (0..).zip(owners);
    numbered.filter(|&(index, &owner)| owner == from && pass.wants(to, index / 24)).map(|(index, _)| index).collect()
}

/// What the ranks do when a layer's rows are fetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fetch {
    /// They exchange the rows of the whole prompt's pass, and the first ones are for now.
    Exchange,
    /// The rows from this one on are there since the exchange.
    Copy { from: u32 },
    /// They exchange these rows, which are those of a decode pass. Every rank gets all.
    Few,
    /// Nobody has begun this.
    Wrong,
}

/// The prompt's pass that runs now, if there is one. A pass that decodes may come between two layers of it.
///
/// Nothing here depends on the rank. So ranks that get the same calls make the same exchanges in the same order.
#[derive(Clone, Copy, Debug, Default)]
pub struct Passes {
    /// The rows of the prompt's pass, and how many of them layers 1 and 14 have fetched.
    prompt: Option<(u32, [u32; 2])>,
}

impl Passes {
    /// A prompt's pass begins. False if the last one hasn't ended.
    pub fn begin(&mut self, rows: u32) -> bool {
        let is_first = self.prompt.is_none();
        self.prompt.get_or_insert((rows, [0; 2]));
        is_first
    }

    /// The rows that a layer has fetched so far, if a prompt's pass runs. Those that come next are at this place.
    pub fn at(&self, late: bool) -> Option<u32> {
        self.prompt.map(|(_, at)| at[usize::from(late)])
    }

    /// A layer fetches some rows, layer 14 if `late`. `next` says whether they are what the prompt's pass has at the
    /// place `at`.
    pub fn fetch(&mut self, late: bool, rows: u32, next: bool) -> Fetch {
        if let Some((all, at)) = &mut self.prompt {
            let at = &mut at[usize::from(late)];
            if next && 0 < rows && rows <= *all - *at {
                let from = *at;
                *at += rows;
                return if from == 0 { Fetch::Exchange } else { Fetch::Copy { from } };
            }
        }
        if 0 < rows && rows <= FEW { Fetch::Few } else { Fetch::Wrong }
    }

    /// The prompt's pass ends. False if there was none.
    pub fn end(&mut self) -> bool {
        self.prompt.take().is_some()
    }
}

/// What a layer's thread does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// It reads the rows of a pass.
    Pass,
    /// It reads rows of drafted tokens.
    Ahead,
    /// It reads rows of a prompt's next chunk.
    Later,
    Wait,
}

/// Passes come first. Layer 14 waits as long as layer 1 reads for a pass, since its rows are needed later:
/// `DS41_ENGRAM_PRIO_L1`. Then come the few rows of tokens that have just been drafted. The many rows of a prompt's next
/// chunk wait until neither layer reads for a pass, as they share the disk. `other_busy` says that the other one does.
pub fn turn(late: bool, other_busy: bool, passes: usize, ahead: usize, later: usize) -> Turn {
    match (late && other_busy, passes, ahead) {
        (true, ..) => Turn::Wait,
        (_, 0, 0) if later > 0 && !other_busy => Turn::Later,
        (_, 0, 0) => Turn::Wait,
        (_, 0, _) => Turn::Ahead,
        _ => Turn::Pass,
    }
}

/// How many drafted tokens of each stream are worth to be read ahead: `select_draft_pf_k_cap`.
pub fn drafts(streams: u32, depth: u32) -> u32 {
    match streams {
        12.. => depth.min(2),
        6..12 => depth.min(3),
        _ => depth,
    }
}

/// Default per-table Engram row cache cap on TP1/TP2 NVMe-offload shapes (`262,144` rows/table =
/// `142 MiB` total across L1 + L14, matching Candidate 90 `r10h` so TP1/TP2 keeps hot Engram rows
/// in RAM without starving GPU-resident MoE experts or `PrefillStreamBank`).
pub const OFFLOAD_ENGRAM_CACHE_ROWS_PER_TABLE: u64 = 262_144;
/// Total MiB for `2 * OFFLOAD_ENGRAM_CACHE_ROWS_PER_TABLE` rows (`2 * 262_144 * (264 + 20) / 2^20 = 142`).
pub const OFFLOAD_ENGRAM_CACHE_MIB: u64 = 142;
/// Minimum free host RAM (MiB) preserved when sizing the TP1/TP2 Engram row cache.
pub const OFFLOAD_ENGRAM_CACHE_MIN_FREE_MIB: u64 = 1024;

/// How large the caches of both layers may be together, in MiB: `compute_safe_engram_cache_mib`.
///
/// `available` is what the system has left, and `later` is what this process still takes. 9 GiB should stay free, and
/// 8 GiB have to.
pub fn budget(available: u64, later: u64) -> u64 {
    let spare = available.saturating_sub(later).saturating_sub(8192);
    let wanted = if spare >= 1024 + 256 { spare - 1024 } else { spare.min(256) }.min(24_576);
    if wanted >= 64 { wanted / 64 * 64 } else { wanted }
}

/// World-aware Engram cache budget (`ranks in 1..=4`):
/// - TP3/TP4 (`ranks >= 3`): identical to `budget(available, later)` (optionally capped by `override_mib`).
/// - TP1/TP2 (`ranks <= 2`): caps the Engram row cache to `OFFLOAD_ENGRAM_CACHE_MIB` (`142 MiB` =
///   `262,144` rows/table, or explicit `DS41_ENGRAM_CACHE_MIB` override), bounded by
///   `available - OFFLOAD_ENGRAM_CACHE_MIN_FREE_MIB` so TP1/TP2 gets a warm 524K-row Engram cache
///   while freeing ~2+ GiB for resident MoE experts and staying strictly OOM-safe.
pub fn budget_for_world(available: u64, later: u64, ranks: u32, override_mib: Option<u64>) -> u64 {
    if ranks >= 3 {
        let base = budget(available, later);
        return override_mib.map_or(base, |cap| base.min(cap));
    }
    let target = override_mib.unwrap_or(OFFLOAD_ENGRAM_CACHE_MIB).min(24_576);
    let safe_spare = available.saturating_sub(OFFLOAD_ENGRAM_CACHE_MIN_FREE_MIB);
    target.min(safe_spare)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarters_have_the_rest_last() {
        assert_eq!(quarters(10), [3, 3, 3, 1]);
        assert_eq!(quarters(4), [1; 4]);
        assert_eq!(quarters(1), [1, 0, 0, 0]);
        assert_eq!(quarters(384_006_168).iter().sum::<u64>(), 384_006_168);
        for ranks in 1..=RANKS {
            for total in [1u64, 7, 10, 384_006_168, 384_016_682] {
                let parts = split_rows(total, ranks);
                assert_eq!(parts.len(), ranks as usize);
                assert_eq!(parts.iter().sum::<u64>(), total);
            }
        }
        assert_eq!(split_rows(384_006_168, 2), [192_003_084, 192_003_084]);
        assert_eq!(split_rows(384_016_682, 2), [192_008_341, 192_008_341]);
    }

    #[test]
    fn the_asker_is_who_wants_it() {
        for (tokens, first) in [(1, 1), (7, 7), (640, 640), (9, 4), (7169, 3584), (30, 29)] {
            let pass = Pass { tokens, first, whole: false };
            for token in 0..tokens {
                let all: Vec<u32> = (0..RANKS).filter(|&rank| pass.wants(rank, token)).collect();
                assert_eq!(all, [pass.asker(token)], "token {token} of {pass:?}");
            }
        }
    }

    #[test]
    fn tp1_tp2_engram_budget_caps_to_262k_rows_and_preserves_tp4() {
        // Exact row count check: 142 MiB -> 262,144 rows/table across 2 tables (ROW=264, Cache::EACH=20).
        let rows_per_table = (OFFLOAD_ENGRAM_CACHE_MIB << 20) / 2 / (ROW + Cache::EACH as u64);
        assert_eq!(rows_per_table, OFFLOAD_ENGRAM_CACHE_ROWS_PER_TABLE);

        // TP2 with 5,500 MiB available and 12 GiB unmapped virtual slabs gets exact 142 MiB (not 0 and not 24 GiB).
        assert_eq!(budget_for_world(5_500, 12_288, 2, None), OFFLOAD_ENGRAM_CACHE_MIB);
        // Explicit DS41_ENGRAM_CACHE_MIB=384 override works within safe spare.
        assert_eq!(budget_for_world(5_500, 12_288, 2, Some(384)), 384);
        // Under tight memory (<= 1024 MiB free), fails safe to 0 MiB.
        assert_eq!(budget_for_world(1_024, 0, 2, None), 0);
        assert_eq!(budget_for_world(1_076, 0, 2, None), 52);
        // Even at 1,500 MiB free post-load (after Rows(8192) + DraftHead), grants full 142 MiB.
        assert_eq!(budget_for_world(1_500, 12_288, 2, None), OFFLOAD_ENGRAM_CACHE_MIB);
        // TP4 remains bit-identical to `budget`.
        assert_eq!(budget_for_world(40_000, 12_288, 4, None), budget(40_000, 12_288));
        assert_eq!(budget_for_world(40_000, 12_288, 4, Some(512)), 512);
    }

    #[test]
    fn a_full_cache_gives_up_the_oldest_row() {
        let mut cache = Cache::new(3).expect("there is memory");
        assert_eq!(cache.keep(&[10, 11, 12]), [0, 1, 2]);
        assert_eq!(cache.look(&[10, 99]), [Some(0), None]);
        assert_eq!(cache.keep(&[13, 14]), [1, 2]);
        assert_eq!(cache.look(&[11, 12, 13, 14, 10]), [None, None, Some(1), Some(2), Some(0)]);
    }

    /// Memory that this process has written to and still holds, in MiB.
    fn held_mib() -> u64 {
        let text = std::fs::read_to_string("/proc/self/status").expect("Linux has this");
        let line = text.lines().find_map(|line| line.strip_prefix("RssAnon:")).expect("a process has memory");
        line.trim().trim_end_matches(" kB").parse::<u64>().expect("a number") / 1024
    }

    /// Takes a minute: `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs 900 MiB"]
    fn the_index_of_a_full_cache_does_not_grow() {
        // One layer's half of 24 GiB.
        let room = (12usize << 30) / (ROW as usize + Cache::EACH);
        let before = held_mib();
        let mut cache = Cache::new(room).expect("there is memory");
        let start = held_mib() - before;
        assert!(start.abs_diff((room * Cache::EACH) as u64 >> 20) <= 2, "{start} MiB at the start");
        let (rows, mut row) = (99_000_000, 0);
        for turn in 1..=4 * room / 4096 {
            // Every row of the table once, in an order without neighbours, and then again.
            let batch = std::iter::repeat_with(|| {
                row = (row + 61_803_397) % rows;
                row
            });
            let batch: Vec<u64> = batch.take(4096).collect();
            let missing: Vec<u64> =
                cache.look(&batch).iter().zip(&batch).filter(|(slot, _)| slot.is_none()).map(|(_, &row)| row).collect();
            cache.keep(&missing);
            if turn % (room / 4096) == 0 {
                let now = held_mib() - before;
                println!("{room} slots, {} rows: {now} MiB", turn * 4096);
                assert!(now <= start + 2, "the index has grown from {start} to {now} MiB");
            }
        }
    }
}
