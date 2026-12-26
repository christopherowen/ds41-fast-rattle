//! Protect every active row by touching the complete hit set before
//! replacing any row. At most the capacity can be active in one call.
use super::{
    ROW,
    disk::{BATCH, Disk},
};
use crate::sha256::Sha256;
use std::io::{Error, ErrorKind::InvalidData, Result};

pub(crate) fn paired(out: &mut [u32], a: &[u32], b: &[u32], own: std::ops::Range<usize>) {
    let (first, second) = out.split_at_mut(own.len());
    first.copy_from_slice(&a[own.clone()]);
    second.copy_from_slice(&b[own]);
}

const ABSENT: usize = usize::MAX;
const PENDING: usize = ABSENT - 1;

pub(super) struct Cache {
    sums: Vec<[u8; 32]>,
    partial: Sha256,
    seen: usize,
    row: Vec<usize>,
    token: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    first: usize,
    pending: Vec<usize>,
    pub cold: u64,
}

impl Cache {
    pub fn new(vocabulary: usize, rows: usize) -> Self {
        assert!(rows > 0 && rows <= vocabulary && vocabulary <= u32::MAX as usize);
        Self {
            sums: Vec::with_capacity(vocabulary),
            partial: Sha256::default(),
            seen: 0,
            row: (0..vocabulary)
                .map(|t| if t < rows { t } else { ABSENT })
                .collect(),
            token: (0..rows).collect(),
            prev: (0..rows).map(|s| (s + rows - 1) % rows).collect(),
            next: (0..rows).map(|s| (s + 1) % rows).collect(),
            first: 0,
            pending: Vec::with_capacity(rows),
            cold: 0,
        }
    }

    // The loader authenticates the whole tensor, including cold rows.
    // Its 64 MiB windows can split a 10 KiB row.
    pub fn absorb(&mut self, table: &mut [u8], at: usize, mut bytes: &[u8]) -> Result<()> {
        if self.seen != at
            || at + bytes.len() > self.row.len() * ROW
            || table.len() != self.token.len() * ROW
        {
            return Err(Error::new(InvalidData, "bad embedding window"));
        }
        if at < table.len() {
            let count = (table.len() - at).min(bytes.len());
            table[at..at + count].copy_from_slice(&bytes[..count]);
        }
        while !bytes.is_empty() {
            let count = (ROW - self.seen % ROW).min(bytes.len());
            self.partial.add(&bytes[..count]);
            self.seen += count;
            bytes = &bytes[count..];
            if self.seen.is_multiple_of(ROW) {
                self.sums.push(std::mem::take(&mut self.partial).end());
            }
        }
        Ok(())
    }

    fn touch(&mut self, slot: usize) {
        if self.first == slot {
            return;
        }
        let (a, b) = (self.prev[slot], self.next[slot]);
        self.next[a] = b;
        self.prev[b] = a;
        let last = self.prev[self.first];
        self.next[last] = slot;
        self.prev[slot] = last;
        self.next[slot] = self.first;
        self.prev[self.first] = slot;
        self.first = slot;
    }

    pub fn stage(&mut self, disk: &mut Disk, table: &mut [u8], ids: &mut [u32]) -> Result<()> {
        if self.sums.len() != self.row.len()
            || table.len() != self.token.len() * ROW
            || ids.len() > self.token.len()
        {
            return Err(Error::new(
                InvalidData,
                "incomplete or oversized embedding batch",
            ));
        }
        self.pending.clear();
        for token in ids.iter_mut() {
            // Both GPU kernels turn unknown tokens into token zero.
            if *token as usize >= self.row.len() {
                *token = 0;
            }
            let t = *token as usize;
            match self.row[t] {
                ABSENT => {
                    self.pending.push(t);
                    self.row[t] = PENDING;
                }
                PENDING => (),
                slot => self.touch(slot),
            }
        }
        if !self.pending.is_empty() {
            self.pending.sort_unstable();
            if let Err(error) = self.fetch(disk, table) {
                // Earlier authenticated rows may stay. Never publish a
                // missing or unverified row, even if retried after failure.
                for &t in &self.pending {
                    if self.row[t] == PENDING {
                        self.row[t] = ABSENT;
                    }
                }
                return Err(error);
            }
        }
        for id in ids {
            let slot = self.row[*id as usize];
            if !self.pending.is_empty() {
                self.touch(slot); // LRU follows token order, not disk order.
            }
            *id = slot as u32;
        }
        Ok(())
    }

    fn fetch(&mut self, disk: &mut Disk, table: &mut [u8]) -> Result<()> {
        for chunk in self.pending.chunks(BATCH) {
            let batch = disk.read(chunk)?;
            for (i, &t) in chunk.iter().enumerate() {
                let bytes = batch.row(i);
                let mut hash = Sha256::default();
                hash.add(bytes);
                if hash.end() != self.sums[t] {
                    return Err(Error::new(
                        InvalidData,
                        format!("bad checksum for embed.weight row {t}"),
                    ));
                }
                // Rotating the circular LRU promotes the last row to first.
                let slot = self.prev[self.first];
                self.first = slot;
                table[slot * ROW..(slot + 1) * ROW].copy_from_slice(bytes);
                self.row[self.token[slot]] = ABSENT;
                self.token[slot] = t;
                self.row[t] = slot;
                self.cold += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
