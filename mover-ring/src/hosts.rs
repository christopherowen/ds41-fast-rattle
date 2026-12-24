//! What the CPUs of the four ranks exchange with each other: the functions of `ClusterMesh` in `06_cluster_mesh.cuh`
//! whose names start with `hypercube`, and `exchange_engram_sparse_a2a_268b`.
//!
//! All ranks call the same functions in the same order with the same sizes. If one of them fails, then the ranks no
//! longer agree about what comes next, so the link refuses everything after it.
//!
//! `Pairs` does it here for ranks behind a switch, and `Ring` in `cables.rs` for a ring of cables.

#![forbid(unsafe_code)]

use crate::cables::Ring;
use crate::check;
use crate::error::Result;
use crate::link::{BUFFER, Exchanged, Link};
use crate::rounds::{chunk, hop, partner, quarter_sent};

/// Bytes of a row of the Engram table, and the same with its number before it: `kPhysicalRowBytes` and
/// `kSparseA2aEntryBytes`.
pub const ROW: usize = 264;
pub const ENTRY: usize = ROW + 4;
/// Gathers use both rails from this many bytes on.
const BOTH_RAILS: usize = 16_384;
/// One exchange of a gather, and of rows: `roce_chunk_bytes_`, which gathers cap at 8 MiB.
const GATHERED: u64 = 8 << 20;
const ROWS_AT_ONCE: u64 = (12 << 20) / ENTRY as u64;
/// From here on several threads merge.
const MANY: usize = 1 << 20;
const THREADS: usize = 4;

/// The CPUs of all ranks.
pub enum Hosts<'a> {
    Pairs(Pairs<'a>),
    Ring(Ring<'a>),
}

impl Hosts<'_> {
    /// Everybody gets the union of what all have. In each place at most one rank has something other than 0:
    /// `hypercube_gather_disjoint_bf16`.
    pub fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.gather(all),
            Self::Ring(ring) => ring.gather(all),
        }
    }

    /// The same, but each rank gets only its own quarter of the union. The other quarters are of no use after this:
    /// `hypercube_reducescatter_disjoint_bf16`.
    pub fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        if !all.len().is_multiple_of(8) {
            return self.gather(all);
        }
        match self {
            Self::Pairs(pairs) => pairs.scatter(all),
            Self::Ring(ring) => ring.scatter(all),
        }
    }

    /// Sends each rank the entries that are for it, and hands over what comes: `exchange_engram_sparse_a2a_268b`.
    /// `take` gets the rank that sent some entries, and the entries. No rank may send more than `most` of them.
    pub fn sparse(&mut self, out: &[Vec<u8>; 4], most: u64, take: impl FnMut(u32, &[u8]) -> Result<()>) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.sparse(out, most, take),
            Self::Ring(ring) => ring.sparse(out, most, take),
        }
    }

    /// Every row of `all` comes from one rank, and everybody gets all of them: `hypercube_allgather_compact_268b`.
    /// `mine` has this rank's rows as entries, each with its number before it.
    pub fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.compact(mine, all),
            Self::Ring(ring) => ring.compact(mine, all),
        }
    }

    /// The best candidate of all ranks for each row. Of two with the same score it is the lower token:
    /// `hypercube_allreduce_argmax`.
    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.best(mine),
            Self::Ring(ring) => ring.best(mine),
        }
    }

    /// Everybody gets a few bytes of each rank, in the order of the ranks: `hypercube_allgather_host_small`.
    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        match self {
            Self::Pairs(pairs) => pairs.small(mine),
            Self::Ring(ring) => ring.small(mine),
        }
    }
}

/// The links to the other ranks: `links[area]` leads to rank `me ^ (area + 1)`.
pub struct Pairs<'a> {
    pub me: u32,
    pub links: &'a mut [Link; 3],
}

/// A token and its score, as the ranks compare them: `DistributedArgmaxCandidate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub score: f64,
    pub token: i32,
}

impl Candidate {
    pub fn put(&self, to: &mut [u8; 16]) {
        to[..8].copy_from_slice(&self.score.to_le_bytes());
        to[8..12].copy_from_slice(&self.token.to_le_bytes());
        to[12..].fill(0);
    }

    /// Becomes the other one if that is better.
    pub fn or(&mut self, from: &[u8; 16]) {
        let score = f64::from_le_bytes(std::array::from_fn(|i| from[i]));
        let token = i32::from_le_bytes(std::array::from_fn(|i| from[8 + i]));
        if score > self.score || (score == self.score && token < self.token) {
            *self = Self { score, token };
        }
    }
}

/// Rows of the Engram table that come from all ranks, each from one.
pub struct Rows<'a> {
    all: &'a mut [u8],
    seen: Vec<bool>,
}

impl<'a> Rows<'a> {
    pub fn new(all: &'a mut [u8]) -> Self {
        let seen = vec![false; all.len() / ROW];
        Self { all, seen }
    }

    pub fn place(&mut self, entries: &[u8]) -> Result<()> {
        for entry in entries.as_chunks::<ENTRY>().0 {
            let row = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
            check!(row < self.seen.len(), "there is no row {row}");
            check!(!std::mem::replace(&mut self.seen[row], true), "row {row} comes twice");
            self.all[row * ROW..(row + 1) * ROW].copy_from_slice(&entry[4..]);
        }
        Ok(())
    }
}

/// Runs `work` for parts of `to`, on several threads if there is much. It gets where the part starts.
fn in_parts(to: &mut [u8], work: impl Fn(usize, &mut [u8]) + Sync) {
    if to.len() < MANY {
        return work(0, to);
    }
    let each = to.len().div_ceil(THREADS).next_multiple_of(4096);
    std::thread::scope(|scope| {
        for (i, part) in to.chunks_mut(each).enumerate() {
            let work = &work;
            scope.spawn(move || work(i * each, part));
        }
    });
}

pub fn copy(to: &mut [u8], from: &[u8]) {
    in_parts(to, |start, part| part.copy_from_slice(&from[start..start + part.len()]));
}

/// Puts two lists together of which at most one has something in each place: `ds41_or_u16_exact`.
fn merge(to: &mut [u8], exchanged: &Exchanged<'_>) {
    in_parts(to, |start, part| {
        let range = start..start + part.len();
        for ((to, one), two) in part.iter_mut().zip(&exchanged.sent[range.clone()]).zip(&exchanged.got[range]) {
            *to = one | two;
        }
    });
}

/// The same with what one of them has already.
pub fn merge_into(to: &mut [u8], got: &[u8]) {
    in_parts(to, |start, part| {
        for (to, from) in part.iter_mut().zip(&got[start..]) {
            *to |= from;
        }
    });
}

/// The parts of `len` bytes that are exchanged one after the other.
pub fn parts(len: usize, most: u64) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..).map_while(move |nth| chunk(len as u64, most, nth)).map(|(from, len)| from as usize..(from + len) as usize)
}

impl Pairs<'_> {
    /// The link that leads to `rank`.
    fn to(&mut self, rank: u32) -> &mut Link {
        &mut self.links[(self.me ^ rank) as usize - 1]
    }

    fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        let me = self.me;
        for part in parts(all.len(), GATHERED) {
            let (all, both) = (&mut all[part.clone()], part.len() >= BOTH_RAILS);
            copy(&mut self.to(hop(me, 0)).outgoing()?[..part.len()], all);
            // Both links are used at once, so they are borrowed apart.
            let [first, second, _] = &mut *self.links;
            let pair = first.exchange(part.len(), both)?;
            merge(&mut second.outgoing()?[..part.len()], &pair);
            merge(all, &second.exchange(part.len(), both)?);
        }
        Ok(())
    }

    /// `all` has a multiple of 8 bytes.
    fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        let (me, quarter) = (self.me, all.len() / 4);
        let of = |rank: u32, part: &std::ops::Range<usize>| {
            rank as usize * quarter + part.start..rank as usize * quarter + part.end
        };
        for part in parts(quarter, GATHERED) {
            let both = part.len() >= BOTH_RAILS;
            let link = self.to(hop(me, 0));
            copy(&mut link.outgoing()?[..part.len()], &all[of(quarter_sent(me, 0), &part)]);
            merge_into(&mut all[of(me, &part)], link.exchange(part.len(), both)?.got);
        }
        for part in parts(quarter, GATHERED) {
            let both = part.len() >= BOTH_RAILS;
            let [first, second, _] = &mut *self.links;
            copy(&mut first.outgoing()?[..part.len()], &all[of(quarter_sent(me, 1), &part)]);
            let got = first.exchange(part.len(), both)?.got;
            // The partner's part joins this rank's own on the way.
            merge(
                &mut second.outgoing()?[..part.len()],
                &Exchanged { sent: &all[of(quarter_sent(me, 2), &part)], got },
            );
            merge_into(&mut all[of(me, &part)], second.exchange(part.len(), both)?.got);
        }
        Ok(())
    }

    /// A number for a number.
    fn count(link: &mut Link, count: u64) -> Result<u64> {
        link.outgoing()?[..8].copy_from_slice(&count.to_le_bytes());
        let mut got = [0; 8];
        got.copy_from_slice(link.exchange(8, false)?.got);
        Ok(u64::from_le_bytes(got))
    }

    fn sparse(&mut self, out: &[Vec<u8>; 4], most: u64, mut take: impl FnMut(u32, &[u8]) -> Result<()>) -> Result<()> {
        let me = self.me;
        for (area, link) in self.links.iter_mut().enumerate() {
            let rank = partner(me, area as u32);
            let mine = &out[rank as usize];
            check!(mine.len().is_multiple_of(ENTRY), "{} bytes aren't whole entries", mine.len());
            let theirs = Self::count(link, (mine.len() / ENTRY) as u64)?;
            check!(theirs <= most, "rank {rank} sends {theirs} entries instead of {most} at most");
            let theirs = theirs as usize * ENTRY;
            // Both send as much as the longer one has. The rest is 0.
            for part in parts(mine.len().max(theirs), ROWS_AT_ONCE * ENTRY as u64) {
                let to = &mut link.outgoing()?[..part.len()];
                let some = &mine[part.start.min(mine.len())..part.end.min(mine.len())];
                copy(&mut to[..some.len()], some);
                to[some.len()..].fill(0);
                let got = link.exchange(part.len(), part.len() >= BOTH_RAILS)?.got;
                let some = theirs.min(part.end).saturating_sub(part.start);
                if some > 0 {
                    take(rank, &got[..some])?;
                }
            }
        }
        Ok(())
    }

    fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        let rows = all.len() / ROW;
        check!(mine.len().is_multiple_of(ENTRY) && all.len().is_multiple_of(ROW), "these aren't whole rows");
        check!(rows <= BUFFER / ENTRY && mine.len() <= rows * ENTRY, "too many rows: {rows}");
        if rows == 0 {
            return Ok(());
        }
        let mut to = Rows::new(all);
        to.place(mine)?;
        let mut held = mine.to_vec();
        for step in 0..2 {
            let link = self.to(hop(self.me, step));
            let theirs = Self::count(link, (held.len() / ENTRY) as u64)?;
            let sum = (held.len() / ENTRY) as u64 + theirs.min(rows as u64 + 1);
            check!(
                sum <= rows as u64 && (step == 0 || sum == rows as u64),
                "the ranks have {sum} rows instead of {rows}"
            );
            let theirs = theirs as usize * ENTRY;
            let most = held.len().max(theirs);
            if most > 0 {
                let out = &mut link.outgoing()?[..most];
                out[..held.len()].copy_from_slice(&held);
                out[held.len()..].fill(0);
                let got = &link.exchange(most, most >= BOTH_RAILS)?.got[..theirs];
                to.place(got)?;
                held.extend_from_slice(got);
            }
        }
        Ok(())
    }

    fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        check!(mine.len() <= BUFFER / 16, "too many rows: {}", mine.len());
        if mine.is_empty() {
            return Ok(());
        }
        for step in 0..2 {
            let link = self.to(hop(self.me, step));
            for (to, candidate) in link.outgoing()?.as_chunks_mut::<16>().0.iter_mut().zip(mine.iter()) {
                candidate.put(to);
            }
            let got = link.exchange(16 * mine.len(), false)?.got;
            for (candidate, from) in mine.iter_mut().zip(got.as_chunks::<16>().0) {
                candidate.or(from);
            }
        }
        Ok(())
    }

    fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        let (me, each) = (self.me as usize, mine.len());
        check!(2 * each <= BUFFER, "{each} bytes are too many");
        let mut all = vec![0; 4 * each];
        if each == 0 {
            return Ok(all);
        }
        all[me * each..(me + 1) * each].copy_from_slice(mine);
        for step in 0..2 {
            // In step 1 both have the bytes of two ranks, which lie side by side.
            let wide = each << step;
            let (from, to) = (me >> step, (me >> step) ^ 1);
            let link = self.to(hop(self.me, step));
            link.outgoing()?[..wide].copy_from_slice(&all[from * wide..(from + 1) * wide]);
            all[to * wide..(to + 1) * wide].copy_from_slice(link.exchange(wide, false)?.got);
        }
        Ok(all)
    }
}
