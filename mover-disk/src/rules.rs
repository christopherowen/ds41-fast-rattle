//! How reads are cut up, and when a batch of them is there. The Rattle package `reads` has the same functions with
//! proofs. `reads_table` answers the questions of `tests/reads_diff.cpp`, so both are compared with ds41-fast.

#![forbid(unsafe_code)]

/// What the disk and `O_DIRECT` read at least, and what every place has to be a multiple of.
pub const BLOCK: u32 = 4096;
/// The disk tells of its answers at once when there are so many.
pub const TOGETHER: u32 = 8;
/// `kPadTag`, the name of all reads that only fill a batch up.
pub const FILLER: u64 = 1 << 63;

/// Bytes of a file that belong into a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Read {
    /// Where they are in the file.
    pub from: u64,
    /// Where they go in the buffer.
    pub to: u64,
    pub len: u32,
}

/// The mover binds W1, W3 and W2 scales of every expert with one encoding. See `reads::expert_scales`.
pub fn expert_scales(kinds: &[u32], experts: u32) -> Option<bool> {
    let count = usize::try_from(experts).ok()?.checked_mul(3)?;
    if experts == 0 || kinds.len() != count {
        return None;
    }
    let kind = *kinds.first()?;
    (matches!(kind, 3 | 5) && kinds.iter().all(|&k| k == kind)).then_some(kind == 5)
}

/// Start and exclusive end of the next nonempty tensor in the resident pack. See `reads::place`.
pub fn place(end: u64, bytes: u64, room: u64) -> Option<(u64, u64)> {
    let begin = end.checked_next_multiple_of(256)?;
    let after = begin.checked_add(bytes)?;
    (bytes != 0 && after <= room).then_some((begin, after))
}

/// How many of the unprotected experts to evict. See `reads::evictions`.
pub fn evictions(room: u32, used: u32, misses: u32, spare: u32) -> Option<u32> {
    let free = room.checked_sub(used)?;
    let take = misses.saturating_sub(free);
    (spare <= used && take <= spare).then_some(take)
}

/// Keep the order of `keys` and skip every occurrence of the protected keys. See `reads::outside`.
pub fn outside(keys: &[u32], keep: &[u32]) -> Vec<u32> {
    let held: std::collections::HashSet<_> = keep.iter().copied().collect();
    keys.iter().copied().filter(|key| !held.contains(key)).collect()
}

/// Bytes of one hybrid scale row, including the tag. See `reads::scale_row`.
pub fn scale_row(mode: u32, columns: u32, room: u64) -> Option<u64> {
    let n = u64::from(columns);
    let size = match mode {
        0 => 1 + n,
        1 => 2 + n.div_ceil(8),
        2 => 2 + n.div_ceil(4),
        _ => return None,
    };
    (size <= room).then_some(size)
}

/// Start and length of the smallest run of 64 KiB blocks covering a nonempty tensor of a rank pack.
/// The file ends at a block boundary. The tensor need not start at one.
pub fn covering(start: u64, bytes: u32, end: u64) -> Option<(u64, u64)> {
    if bytes == 0 || !end.is_multiple_of(65536) || start > end || bytes as u64 > end - start {
        return None;
    }
    let skip = start % 65536;
    let len = (skip + u64::from(bytes)).div_ceil(65536) * 65536;
    Some((start - skip, len))
}

/// `split_requests_for_mdts`: the reads in pieces of at most `most` bytes. Nothing if one isn't aligned or leaves the
/// buffer, which has `room` bytes. An empty read has no piece, wherever it is.
pub fn split(reads: &[Read], most: u32, room: u64) -> Option<Vec<Read>> {
    if most == 0 || !most.is_multiple_of(BLOCK) || !reads.iter().all(|read| fits(read, room)) {
        return None;
    }
    let pieces = reads.iter().flat_map(|read| {
        (0..read.len).step_by(most as usize).map(|done| Read {
            from: read.from + u64::from(done),
            to: read.to + u64::from(done),
            len: most.min(read.len - done),
        })
    });
    Some(pieces.collect())
}

fn fits(read: &Read, room: u64) -> bool {
    let (block, len) = (u64::from(BLOCK), u64::from(read.len));
    len == 0
        || [len, read.from, read.to].iter().all(|n| n.is_multiple_of(block))
            && read.from.checked_add(len).is_some()
            && read.to.checked_add(len).is_some_and(|end| end <= room)
}

/// `pad_count_mod8`: how many reads of nothing useful make the batch a multiple of 8, if the queue has room for them.
pub fn fillers_for(count: u32, depth: u32) -> u32 {
    let missing = count.next_multiple_of(TOGETHER) - count;
    if depth.checked_sub(count).is_some_and(|free| missing <= free) { missing } else { 0 }
}

/// What an answer was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heard {
    /// A piece is there.
    Whole,
    /// A piece isn't there, or not all of it.
    Broken,
    Filler,
    /// Nobody asked for this, or it has been answered. The queue can't be trusted any more.
    Unknown,
}

/// An answer of the disk: the name of the read, and the count of bytes, or an error from 2³¹ on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer {
    pub name: u64,
    pub got: u32,
}

/// `CqeBatchTracker`: what a batch still waits for. The pieces have the names from `first` on.
pub struct Batch {
    first: u64,
    /// The length of each piece that has no answer yet.
    waiting: Vec<Option<u32>>,
    left: usize,
    fillers: u32,
    failed: bool,
}

impl Batch {
    pub fn new(pieces: &[Read], first: u64, fillers: u32) -> Self {
        let waiting = pieces.iter().map(|piece| Some(piece.len)).collect();
        Self { first, waiting, left: pieces.len(), fillers, failed: false }
    }

    /// `record_cqe`
    pub fn hear(&mut self, answer: Answer) -> Heard {
        let heard = self.what(answer);
        self.failed |= matches!(heard, Heard::Broken | Heard::Unknown);
        heard
    }

    fn what(&mut self, answer: Answer) -> Heard {
        if answer.name == FILLER {
            let Some(left) = self.fillers.checked_sub(1) else { return Heard::Unknown };
            self.fillers = left;
            return Heard::Filler;
        }
        let at = answer.name.checked_sub(self.first).and_then(|at| usize::try_from(at).ok());
        let Some(len) = at.and_then(|at| self.waiting.get_mut(at)).and_then(Option::take) else {
            return Heard::Unknown;
        };
        self.left -= 1;
        if answer.got == len && len < 1 << 31 { Heard::Whole } else { Heard::Broken }
    }

    /// Whether all has been answered, so that the disk writes nowhere any more.
    pub fn is_over(&self) -> bool {
        self.left == 0 && self.fillers == 0
    }

    /// Whether all bytes are there.
    pub fn is_good(&self) -> bool {
        self.is_over() && !self.failed
    }

    /// The names of the first `count` pieces that have no answer.
    pub fn unanswered(&self, count: usize) -> impl Iterator<Item = u64> {
        let first = self.first;
        (first..).zip(self.waiting.iter().take(count)).filter(|(_, len)| len.is_some()).map(|(name, _)| name)
    }

    /// How many fillers have no answer.
    pub fn fillers(&self) -> u32 {
        self.fillers
    }
}

/// Whether a paged layer uses the tiled W2 kernel. See `reads::short_tiles`.
pub fn short_tiles(ranks: u32, inner: u32) -> Option<bool> {
    match (ranks, inner) {
        (4, 576) => Some(true),
        (2, 1152) => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts() {
        let read = |from, to, len| Read { from, to, len };
        let reads = [read(4096, 0, 12288), read(1, 1, 0), read(0, 12288, 4096)];
        let pieces = vec![read(4096, 0, 8192), read(12288, 8192, 4096), read(0, 12288, 4096)];
        assert_eq!(split(&reads, 8192, 16384), Some(pieces));
        assert_eq!(split(&reads, 8192, 16383), None);
        assert_eq!(split(&reads, 0, 16384), None);
        assert_eq!(split(&[read(u64::MAX - 4095, 0, 4096)], 4096, 4096), None);
    }

    #[test]
    fn fills() {
        assert_eq!([0, 1, 8, 9, 15, 16].map(|count| fillers_for(count, 16)), [0, 7, 0, 7, 1, 0]);
        assert_eq!([1, 9, 12].map(|count| fillers_for(count, 12)), [7, 0, 0]);
    }
}
