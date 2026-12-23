//! This rank's rows of a balanced v2 Engram shard, in the format that `Hosts::compact` gathers.
//! `balanced_shard_v2_map_row` and `packed_row_offset_in_page` in `ds41_engram_hot_cache.hpp`.

use crate::check;
use crate::error::Result;
use crate::memory::{Memory, Pages, bytes};
use crate::reader::{DEPTH, Reader};
use crate::rules::{BLOCK, Read};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const HEADS: usize = 24;
const RANKS: usize = 4;
const ROW: usize = 264;
const PAGE: u64 = BLOCK as u64;
const PER_PAGE: u64 = PAGE / ROW as u64;

/// A file for one layer and one rank. Only whole pages go to the reader.
pub struct Balanced {
    reader: Reader,
    room: Arc<dyn Memory>,
    rank: usize,
    base: u64,
    first: [u64; HEADS + 1],
    start: [u64; HEADS],
    entries: Vec<u8>,
}

impl Balanced {
    /// `counts` are the 24 primes of this layer from the hash table. Check every head, not just their sum:
    /// two ranks must agree on which global row each head starts at, even for heads they don't store.
    pub fn open(path: &Path, layer: u32, rank: usize, counts: &[u32; HEADS]) -> Result<Self> {
        check!(matches!(layer, 1 | 14) && rank < RANKS, "bad Engram layer {layer} or rank {rank}");
        let room: Arc<dyn Memory> = Arc::new(Pages::new((DEPTH * BLOCK) as usize, 0)?);
        let mut reader = Reader::open(path, &room)?;
        reader.read(&[Read { from: 0, to: 0, len: BLOCK }], &room)?;
        // SAFETY: the header read finished, and only this function has the reader and its buffer.
        let header = unsafe { bytes(&*room, 0..BLOCK as usize) };
        let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        let wide = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
        let digest =
            header[..656].iter().fold(14695981039346656037u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(1099511628211));
        check!(
            &header[..8] == b"DS41ENG2" && word(8) == 2 && word(12) == 1 && wide(656) == digest,
            "not a balanced v2 Engram shard: {}",
            path.display()
        );
        check!(
            word(16) == layer && word(20) == rank as u32 && word(24) == RANKS as u32 && word(28) == HEADS as u32,
            "wrong Engram shard for layer {layer}, rank {rank}"
        );
        let mut first = [0; HEADS + 1];
        let mut start = [u64::MAX; HEADS];
        let mut rows = 0;
        for (head, &count) in counts.iter().enumerate() {
            let owner = head % RANKS;
            if owner == rank {
                start[head] = rows;
                rows += u64::from(count);
            }
            check!(
                count > 0
                    && header[56 + head] as usize == owner
                    && wide(80 + 8 * head) == first[head]
                    && wide(272 + 8 * head) == u64::from(count)
                    && wide(464 + 8 * head) == start[head],
                "wrong Engram layout at head {head}"
            );
            first[head + 1] = first[head] + u64::from(count);
        }
        let base = wide(48);
        check!(
            wide(32) == first[HEADS]
                && wide(40) == rows
                && base >= PAGE
                && base.is_multiple_of(PAGE)
                && base <= reader.len()
                && rows.div_ceil(PER_PAGE) <= (reader.len() - base) / PAGE,
            "wrong size of Engram shard: {}",
            path.display()
        );
        Ok(Self { reader, room, rank, base, first, start, entries: Vec::new() })
    }

    /// One table lookup per token. Each owned row has its position in the full result before its 264 bytes.
    /// Two positions on the same page cost one read per batch, even if they ask for the very same row.
    pub fn compact(&mut self, ids: &[[u64; HEADS]]) -> Result<&[u8]> {
        check!(ids.len() <= u32::MAX as usize / HEADS, "too many Engram positions");
        self.entries.clear();
        let mut pages = HashMap::new();
        let mut reads = Vec::new();
        let mut places = Vec::new();
        let mut position = 0u32;
        for batch in ids.chunks(DEPTH as usize / (HEADS / RANKS)) {
            pages.clear();
            reads.clear();
            places.clear();
            for token in batch {
                for head in (self.rank..HEADS).step_by(RANKS) {
                    let global = token[head];
                    check!(
                        (self.first[head]..self.first[head + 1]).contains(&global),
                        "row {global} outside Engram head {head}"
                    );
                    let index = self.start[head] + (global - self.first[head]);
                    let from = self.base + index / PER_PAGE * PAGE;
                    let to = *pages.entry(from).or_insert_with(|| {
                        let to = reads.len() as u64 * PAGE;
                        reads.push(Read { from, to, len: BLOCK });
                        to as usize
                    });
                    places.push((position + head as u32, to + (index % PER_PAGE) as usize * ROW));
                }
                position += HEADS as u32;
            }
            self.reader.read(&reads, &self.room)?;
            // SAFETY: all reads succeeded. The buffer is private and borrowed only until the next batch.
            let buffer = unsafe { bytes(&*self.room, 0..reads.len() * BLOCK as usize) };
            for &(number, at) in &places {
                self.entries.extend_from_slice(&number.to_le_bytes());
                self.entries.extend_from_slice(&buffer[at..at + ROW]);
            }
        }
        Ok(&self.entries)
    }
}
