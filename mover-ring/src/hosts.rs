//! What the CPUs of the ranks exchange with each other: the functions of `ClusterMesh` in `06_cluster_mesh.cuh`
//! whose names start with `hypercube`, and `exchange_engram_sparse_a2a_268b`.
//!
//! All ranks call the same functions in the same order with the same sizes. If one of them fails, then the ranks no
//! longer agree about what comes next, so the link refuses everything after it.
//!
//! `Pairs` does it here for four ranks behind a switch, and `Ring` in `cables.rs` for a ring of cables.
//! Two CPUs need only one link for a small gather or for argmax. See `Pair`.

#![forbid(unsafe_code)]

use crate::cables::Ring;
use crate::check;
use crate::error::{Error, Result};
use crate::link::{BUFFER, Exchanged, Link, PATIENCE};
use crate::rounds::{chunk, hop, host_block, host_steps, partner, quarter_sent};
use crate::topology::{WorldSize, peer_rank};
use std::time::{Duration, Instant};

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
    Pair(HostPair<'a>),
    Triangle(Triangle<'a>),
    Ring(Ring<'a>),
}

impl Hosts<'_> {
    /// Everybody gets the union of what all have. In each place at most one rank has something other than 0:
    /// `hypercube_gather_disjoint_bf16`.
    pub fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.gather(all),
            Self::Pair(pair) => pair.gather(all),
            Self::Triangle(tri) => tri.gather(all),
            Self::Ring(ring) => ring.gather(all),
        }
    }

    /// The same, but each rank gets only its own partition of the union. The other partitions are of no use after this:
    /// `hypercube_reducescatter_disjoint_bf16`.
    pub fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        if !all.len().is_multiple_of(8) {
            return self.gather(all);
        }
        match self {
            Self::Pairs(pairs) => pairs.scatter(all),
            Self::Pair(pair) => pair.scatter(all),
            Self::Triangle(tri) => tri.scatter(all),
            Self::Ring(ring) => ring.scatter(all),
        }
    }

    /// Sends each rank the entries that are for it, and hands over what comes: `exchange_engram_sparse_a2a_268b`.
    /// `take` gets the rank that sent some entries, and the entries. No rank may send more than `most` of them.
    pub fn sparse(&mut self, out: &[Vec<u8>; 4], most: u64, take: impl FnMut(u32, &[u8]) -> Result<()>) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.sparse(out, most, take),
            Self::Pair(pair) => pair.sparse(out, most, take),
            Self::Triangle(tri) => tri.sparse(out, most, take),
            Self::Ring(ring) => ring.sparse(out, most, take),
        }
    }

    /// Every row of `all` comes from one rank, and everybody gets all of them: `hypercube_allgather_compact_268b`.
    /// `mine` has this rank's rows as entries, each with its number before it.
    pub fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.compact(mine, all),
            Self::Pair(pair) => pair.compact(mine, all),
            Self::Triangle(tri) => tri.compact(mine, all),
            Self::Ring(ring) => ring.compact(mine, all),
        }
    }

    /// Ends when all ranks have come here, and waits for the last one up to `within`: the vote of
    /// `late_command_vote_locked`.
    pub fn meet(&mut self, within: Duration) -> Result<()> {
        match self {
            Self::Pairs(pairs) => meet_all(&mut pairs.links[..2], within),
            Self::Pair(pair) => meet_all(std::slice::from_mut(pair.link), within),
            Self::Triangle(tri) => meet_all(tri.links, within),
            Self::Ring(ring) => ring.meet(within),
        }
    }

    /// The best candidate of all ranks for each row. Of two with the same score it is the lower token:
    /// `hypercube_allreduce_argmax`.
    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        match self {
            Self::Pairs(pairs) => pairs.cube()?.best(mine),
            Self::Pair(pair) => pair.best(mine),
            Self::Triangle(tri) => tri.best(mine),
            Self::Ring(ring) => ring.best(mine),
        }
    }

    /// Everybody gets a few bytes of each rank, in the order of the ranks: `hypercube_allgather_host_small`.
    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        match self {
            Self::Pairs(pairs) => pairs.cube()?.small(mine),
            Self::Pair(pair) => pair.small(mine),
            Self::Triangle(tri) => tri.small(mine),
            Self::Ring(ring) => ring.small(mine),
        }
    }
}

/// What the ranks tell each other when they meet.
pub const HERE: u64 = 0x6572_6568_6c6c_6121;

/// Meets the rank at the end of each link, one after the other. Of four ranks, the one at the end of the second link has
/// already met the fourth. All waits together end at `within`, or a moment later.
fn meet_all(links: &mut [Link], within: Duration) -> Result<()> {
    let start = Instant::now();
    for link in links {
        let left = within.saturating_sub(start.elapsed()).max(Duration::from_millis(1));
        check!(Pairs::count_with_timeout(link, HERE, left)? == HERE, "another rank is at something else");
    }
    Ok(())
}

/// A TP2 rank can reach the sparse count handshake while its peer is still
/// reading a full prompt's Engram table. Decode uses compact exchange instead.
const SPARSE_PREFILL_WAIT: Duration = Duration::from_secs(30);

/// Borrowed single-peer host exchange for TP2 (`world_size = 2`).
pub struct HostPair<'a> {
    pub me: u32,
    pub link: &'a mut Link,
}

/// Host link sequence numbers are independent of the GPU ring. Identify the
/// count handshake or the byte offset in the padded duplex payload on failure.
#[cold]
fn sparse_failure(me: u32, mine: usize, part: Option<(usize, &std::ops::Range<usize>)>, error: Error) -> Error {
    let peer = me ^ 1;
    match part {
        None => Error(format!(
            "TP2 Engram sparse count rank={me} peer={peer} send_bytes={mine}: {error}"
        )),
        Some((theirs, range)) => {
            let bytes = |total: usize| total.min(range.end).saturating_sub(range.start);
            Error(format!(
                "TP2 Engram sparse payload rank={me} peer={peer} offset={} send_bytes={}/{} recv_bytes={}/{}: {error}",
                range.start,
                bytes(mine),
                mine,
                bytes(theirs),
                theirs
            ))
        }
    }
}

impl HostPair<'_> {
    pub fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        for part in parts(all.len(), GATHERED) {
            let (all, both) = (&mut all[part.clone()], part.len() >= BOTH_RAILS);
            copy(&mut self.link.outgoing()?[..part.len()], all);
            merge(all, &self.link.exchange(part.len(), both)?);
        }
        Ok(())
    }

    pub fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        if !all.len().is_multiple_of(2) {
            return self.gather(all);
        }
        let (me, other, half) = (self.me as usize, (self.me ^ 1) as usize, all.len() / 2);
        for part in parts(half, GATHERED) {
            let both = part.len() >= BOTH_RAILS;
            let send = other * half + part.start..other * half + part.end;
            let recv = me * half + part.start..me * half + part.end;
            copy(&mut self.link.outgoing()?[..part.len()], &all[send]);
            merge_into(&mut all[recv], self.link.exchange(part.len(), both)?.got);
        }
        Ok(())
    }

    pub fn sparse(
        &mut self,
        out: &[Vec<u8>; 4],
        most: u64,
        mut take: impl FnMut(u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let rank = self.me ^ 1;
        let mine = &out[rank as usize];
        check!(mine.len().is_multiple_of(ENTRY), "{} bytes aren't whole entries", mine.len());
        let theirs = Pairs::count_with_timeout(self.link, (mine.len() / ENTRY) as u64, SPARSE_PREFILL_WAIT)
            .map_err(|e| sparse_failure(self.me, mine.len(), None, e))?;
        check!(theirs <= most, "rank {rank} sends {theirs} entries instead of {most} at most");
        let theirs = theirs as usize * ENTRY;
        for part in parts(mine.len().max(theirs), ROWS_AT_ONCE * ENTRY as u64) {
            let to = &mut self.link.outgoing()?[..part.len()];
            let some = &mine[part.start.min(mine.len())..part.end.min(mine.len())];
            copy(&mut to[..some.len()], some);
            to[some.len()..].fill(0);
            let got = self
                .link
                .exchange_with_timeout(part.len(), part.len() >= BOTH_RAILS, SPARSE_PREFILL_WAIT)
                .map_err(|e| sparse_failure(self.me, mine.len(), Some((theirs, &part)), e))?
                .got;
            let some = theirs.min(part.end).saturating_sub(part.start);
            if some > 0 {
                take(rank, &got[..some])?;
            }
        }
        Ok(())
    }

    pub fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        let rows = all.len() / ROW;
        check!(mine.len().is_multiple_of(ENTRY) && all.len().is_multiple_of(ROW), "these aren't whole rows");
        check!(mine.len() <= rows * ENTRY, "too many rows: {rows}");
        if rows == 0 {
            return Ok(());
        }
        let mut to = Rows::new(all);
        to.place(mine)?;
        let theirs = Pairs::count(self.link, (mine.len() / ENTRY) as u64)?;
        let sum = (mine.len() / ENTRY) as u64 + theirs.min(rows as u64 + 1);
        check!(sum == rows as u64, "the ranks have {sum} rows instead of {rows}");
        let theirs = theirs as usize * ENTRY;
        for part in parts(mine.len().max(theirs), ROWS_AT_ONCE * ENTRY as u64) {
            let out = &mut self.link.outgoing()?[..part.len()];
            let some = &mine[part.start.min(mine.len())..part.end.min(mine.len())];
            copy(&mut out[..some.len()], some);
            out[some.len()..].fill(0);
            let got = self.link.exchange(part.len(), part.len() >= BOTH_RAILS)?.got;
            let take_len = theirs.min(part.end).saturating_sub(part.start);
            if take_len > 0 {
                to.place(&got[..take_len])?;
            }
        }
        Ok(())
    }

    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        Cube::new(self.me, std::slice::from_mut(self.link))?.best(mine)
    }

    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        Cube::new(self.me, std::slice::from_mut(self.link))?.small(mine)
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
        Self::count_with_timeout(link, count, PATIENCE)
    }

    fn count_with_timeout(link: &mut Link, count: u64, timeout: Duration) -> Result<u64> {
        link.outgoing()?[..8].copy_from_slice(&count.to_le_bytes());
        let mut got = [0; 8];
        got.copy_from_slice(link.exchange_with_timeout(8, false, timeout)?.got);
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
        check!(mine.len() <= rows * ENTRY, "too many rows: {rows}");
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
            let sent_len = held.len();
            for part in parts(sent_len.max(theirs), ROWS_AT_ONCE * ENTRY as u64) {
                let out = &mut link.outgoing()?[..part.len()];
                let some = &held[part.start.min(sent_len)..part.end.min(sent_len)];
                copy(&mut out[..some.len()], some);
                out[some.len()..].fill(0);
                let got = link.exchange(part.len(), part.len() >= BOTH_RAILS)?.got;
                let take_len = theirs.min(part.end).saturating_sub(part.start);
                if take_len > 0 {
                    to.place(&got[..take_len])?;
                    if step == 0 {
                        held.extend_from_slice(&got[..take_len]);
                    }
                }
            }
        }
        Ok(())
    }

    // Of the three links only those to me ^ 1 and me ^ 2 take part.
    fn cube(&mut self) -> Result<Cube<'_, Link>> {
        Cube::new(self.me, &mut self.links[..2])
    }
}

/// Two CPUs with one connected link, to the other rank. Neither needs a GPU slab.
/// Both must make the same calls in the same order. After an error the pair stops.
pub struct Pair {
    me: u32,
    link: Link,
    stopped: bool,
}

/// One CPU (TP1 local identity): zero RDMA links, zero barriers, zero copies.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalHost;

impl LocalHost {
    pub fn best(&mut self, _mine: &mut [Candidate]) -> Result<()> {
        Ok(())
    }

    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        Ok(mine.to_vec())
    }
}

/// Three CPUs in a switchless triangle (or switched TP3): `links[0]` leads to `(me + 1) % 3`,
/// `links[1]` leads to `(me + 2) % 3`. Each peer is 1 hop away.
pub struct Triangle<'a> {
    pub me: u32,
    pub links: &'a mut [Link; 2],
}

impl Triangle<'_> {
    pub fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        for part in parts(all.len(), GATHERED) {
            let (all, both) = (&mut all[part.clone()], part.len() >= BOTH_RAILS);
            let orig = all.to_vec();
            let [first, second] = &mut *self.links;
            copy(&mut first.outgoing()?[..part.len()], &orig);
            let got0 = first.exchange(part.len(), both)?.got.to_vec();
            copy(&mut second.outgoing()?[..part.len()], &orig);
            let got1 = second.exchange(part.len(), both)?.got;
            merge_into(all, &got0);
            merge_into(all, got1);
        }
        Ok(())
    }

    pub fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        if !all.len().is_multiple_of(3) {
            return self.gather(all);
        }
        let (me, third) = (self.me, all.len() / 3);
        for (k, link) in self.links.iter_mut().enumerate() {
            let to = peer_rank(me, k as u32, WorldSize::Tp3).expect("valid TP3 peer") as usize;
            for part in parts(third, GATHERED) {
                let both = part.len() >= BOTH_RAILS;
                let send = to * third + part.start..to * third + part.end;
                let recv = me as usize * third + part.start..me as usize * third + part.end;
                copy(&mut link.outgoing()?[..part.len()], &all[send]);
                merge_into(&mut all[recv], link.exchange(part.len(), both)?.got);
            }
        }
        Ok(())
    }

    pub fn sparse(
        &mut self,
        out: &[Vec<u8>; 4],
        most: u64,
        mut take: impl FnMut(u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let me = self.me;
        for (k, link) in self.links.iter_mut().enumerate() {
            let rank = peer_rank(me, k as u32, WorldSize::Tp3).expect("valid TP3 peer");
            let mine = &out[rank as usize];
            check!(mine.len().is_multiple_of(ENTRY), "{} bytes aren't whole entries", mine.len());
            let theirs = Pairs::count(link, (mine.len() / ENTRY) as u64)?;
            check!(theirs <= most, "rank {rank} sends {theirs} entries instead of {most} at most");
            let theirs = theirs as usize * ENTRY;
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

    pub fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        let rows = all.len() / ROW;
        check!(mine.len().is_multiple_of(ENTRY) && all.len().is_multiple_of(ROW), "these aren't whole rows");
        check!(mine.len() <= rows * ENTRY, "too many rows: {rows}");
        if rows == 0 {
            return Ok(());
        }
        let mut to = Rows::new(all);
        to.place(mine)?;
        let mut total_rows = (mine.len() / ENTRY) as u64;
        for link in &mut *self.links {
            let theirs = Pairs::count(link, (mine.len() / ENTRY) as u64)?;
            total_rows += theirs.min(rows as u64 + 1);
            check!(total_rows <= rows as u64, "the ranks have {total_rows} rows instead of {rows}");
            let theirs = theirs as usize * ENTRY;
            for part in parts(mine.len().max(theirs), ROWS_AT_ONCE * ENTRY as u64) {
                let out = &mut link.outgoing()?[..part.len()];
                let some = &mine[part.start.min(mine.len())..part.end.min(mine.len())];
                copy(&mut out[..some.len()], some);
                out[some.len()..].fill(0);
                let got = link.exchange(part.len(), part.len() >= BOTH_RAILS)?.got;
                let take_len = theirs.min(part.end).saturating_sub(part.start);
                if take_len > 0 {
                    to.place(&got[..take_len])?;
                }
            }
        }
        check!(total_rows == rows as u64, "the ranks have {total_rows} rows instead of {rows}");
        Ok(())
    }

    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        check!(WorldSize::Tp3.valid_rank(self.me), "no rank {} in a triangle", self.me);
        check!(mine.len() <= BUFFER / 16, "too many rows: {}", mine.len());
        if mine.is_empty() {
            return Ok(());
        }
        let mut own = vec![0u8; 16 * mine.len()];
        for (to, candidate) in own.as_chunks_mut::<16>().0.iter_mut().zip(mine.iter()) {
            candidate.put(to);
        }
        // Exchange with both 1-hop neighbors directly so all 3 ranks compare all 3 candidates.
        let mut got_all = Vec::with_capacity(2 * own.len());
        for link in &mut *self.links {
            link.outgoing()?[..own.len()].copy_from_slice(&own);
            got_all.extend_from_slice(link.exchange(own.len(), false)?.got);
        }
        for peer_bytes in got_all.chunks_exact(own.len()) {
            for (candidate, from) in mine.iter_mut().zip(peer_bytes.as_chunks::<16>().0) {
                candidate.or(from);
            }
        }
        Ok(())
    }

    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        check!(WorldSize::Tp3.valid_rank(self.me), "no rank {} in a triangle", self.me);
        let each = mine.len();
        check!(each <= BUFFER, "{each} bytes are too many");
        let mut all = vec![0u8; 3 * each];
        if each == 0 {
            return Ok(all);
        }
        all[self.me as usize * each..(self.me as usize + 1) * each].copy_from_slice(mine);
        for (k, link) in self.links.iter_mut().enumerate() {
            let peer = peer_rank(self.me, k as u32, WorldSize::Tp3).expect("valid TP3 peer");
            link.outgoing()?[..each].copy_from_slice(mine);
            let got = link.exchange(each, false)?.got;
            all[peer as usize * each..(peer as usize + 1) * each].copy_from_slice(got);
        }
        Ok(all)
    }
}

impl Pair {
    /// Call on both sides after both have connected. Check the rank numbers before the first exchange of data.
    pub fn start(me: u32, mut link: Link) -> Result<Self> {
        check!(host_steps(2, me) == 1, "no rank {me} in a pair");
        link.leads_to(me ^ 1);
        let mut pair = Self { me, link, stopped: false };
        let heard = pair.small(&me.to_le_bytes())?;
        check!(heard.iter().copied().eq((0..2u32).flat_map(u32::to_le_bytes)), "the links cross: {heard:?}");
        Ok(pair)
    }

    fn exchange<T>(&mut self, work: impl FnOnce(&mut Cube<'_, Link>) -> Result<T>) -> Result<T> {
        check!(!self.stopped, "the pair stopped");
        self.stopped = true;
        let result = work(&mut Cube::new(self.me, std::slice::from_mut(&mut self.link))?)?;
        self.stopped = false;
        Ok(result)
    }

    /// As in `Hosts::best`, with one comparison per row.
    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        self.exchange(|cube| cube.best(mine))
    }

    /// Rank 0's bytes followed by rank 1's, as in `Hosts::small`.
    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        self.exchange(|cube| cube.small(mine))
    }
}

trait Peer {
    fn outgoing(&mut self) -> Result<&mut [u8]>;
    fn trade(&mut self, len: usize) -> Result<&[u8]>;
}

impl Peer for Link {
    fn outgoing(&mut self) -> Result<&mut [u8]> {
        Link::outgoing(self)
    }

    fn trade(&mut self, len: usize) -> Result<&[u8]> {
        Ok(self.exchange(len, false)?.got)
    }
}

// One link per step, in order. Link i goes to me ^ (1 << i).
struct Cube<'a, L> {
    me: u32,
    ranks: usize,
    links: &'a mut [L],
}

impl<'a, L: Peer> Cube<'a, L> {
    fn new(me: u32, links: &'a mut [L]) -> Result<Self> {
        check!(matches!(links.len(), 1 | 2), "expected one or two links");
        let ranks = 1 << links.len();
        check!(host_steps(ranks, me) as usize == links.len(), "no rank {me} among {ranks}");
        Ok(Self { me, ranks: ranks as usize, links })
    }

    fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        check!(mine.len() <= BUFFER / 16, "too many rows: {}", mine.len());
        if mine.is_empty() {
            return Ok(());
        }
        for link in &mut *self.links {
            for (to, candidate) in link.outgoing()?.as_chunks_mut::<16>().0.iter_mut().zip(mine.iter()) {
                candidate.put(to);
            }
            let got = link.trade(16 * mine.len())?;
            for (candidate, from) in mine.iter_mut().zip(got.as_chunks::<16>().0) {
                candidate.or(from);
            }
        }
        Ok(())
    }

    fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        let (me, each) = (self.me as usize, mine.len());
        check!(each <= BUFFER / (self.ranks / 2), "{each} bytes are too many");
        let mut all = vec![0; self.ranks * each];
        if each == 0 {
            return Ok(all);
        }
        all[me * each..(me + 1) * each].copy_from_slice(mine);
        for (step, link) in self.links.iter_mut().enumerate() {
            let (from, to, count) = host_block(self.me, step as u32);
            let (from, to, wide) = (from as usize * each, to as usize * each, count as usize * each);
            link.outgoing()?[..wide].copy_from_slice(&all[from..from + wide]);
            all[to..to + wide].copy_from_slice(link.trade(wide)?);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_failure_distinguishes_count_and_padded_payload() {
        let cause = Error("seq=42".into());
        let count = sparse_failure(1, 268, None, cause.clone());
        assert!(count.0.contains("count rank=1 peer=0 send_bytes=268"));
        let data = sparse_failure(0, 268, Some((804, &(536..804))), cause);
        assert!(
            data.0
                .contains("payload rank=0 peer=1 offset=536 send_bytes=0/268 recv_bytes=268/804")
        );
        assert!(data.0.contains("seq=42"));
    }

    struct Other {
        send: Vec<u8>,
        expect: Vec<u8>,
        reply: Vec<u8>,
    }

    impl Other {
        fn new(expect: &[u8], reply: &[u8]) -> Self {
            Self { send: vec![0; expect.len()], expect: expect.to_vec(), reply: reply.to_vec() }
        }
    }

    impl Peer for Other {
        fn outgoing(&mut self) -> Result<&mut [u8]> {
            Ok(&mut self.send)
        }

        fn trade(&mut self, len: usize) -> Result<&[u8]> {
            assert_eq!(len, self.reply.len());
            assert_eq!(self.send, self.expect);
            Ok(&self.reply)
        }
    }

    #[test]
    fn a_gather_sends_a_pair_only_with_four_ranks() {
        let mut links = [Other::new(&[3], &[2]), Other::new(&[2, 3], &[0, 1])];
        assert!(Cube::new(2, &mut links[..1]).is_err());
        assert!(Cube::new(4, &mut links).is_err());
        assert_eq!(Cube::new(1, &mut links[..1]).unwrap().small(&[3]).unwrap(), [2, 3]);
        assert_eq!(Cube::new(3, &mut links).unwrap().small(&[3]).unwrap(), [0, 1, 2, 3]);
    }

    #[test]
    fn the_second_comparison_gets_the_winner_of_the_first() {
        let row = |token| Candidate { score: 1.0, token };
        let bytes = |token| {
            let mut out = [0; 16];
            row(token).put(&mut out);
            out
        };
        let mut links = [Other::new(&bytes(7), &bytes(5)), Other::new(&bytes(5), &bytes(3))];
        let mut mine = [row(7)];
        Cube::new(0, &mut links[..1]).unwrap().best(&mut mine).unwrap();
        assert_eq!(mine, [row(5)]);
        mine[0] = row(7);
        Cube::new(0, &mut links).unwrap().best(&mut mine).unwrap();
        assert_eq!(mine, [row(3)]);
    }

    #[test]
    fn compact_chunks_preserve_entry_alignment_above_buffer_limit() {
        let chunk_bytes = ROWS_AT_ONCE * ENTRY as u64;
        assert!(chunk_bytes as usize <= BUFFER);
        assert_eq!(chunk_bytes as usize % ENTRY, 0);
        // 4K prefill Engram rows = 98,304 > BUFFER / ENTRY (62,601); verify whole-entry chunking.
        let total_rows = 98_304usize;
        let mine_bytes = (total_rows / 2) * ENTRY;
        let theirs_bytes = (total_rows - total_rows / 2) * ENTRY;
        let mut covered = 0usize;
        for part in parts(mine_bytes.max(theirs_bytes), chunk_bytes) {
            assert!(part.len() <= BUFFER);
            assert_eq!(part.start % ENTRY, 0);
            assert_eq!(part.len() % ENTRY, 0);
            let take_len = theirs_bytes.min(part.end).saturating_sub(part.start);
            assert_eq!(take_len % ENTRY, 0);
            covered += take_len;
        }
        assert_eq!(covered, theirs_bytes);
    }
}
