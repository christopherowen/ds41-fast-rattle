//! What one thread does for one layer: it finds rows of this rank in memory, or else reads them from the disk and keeps
//! them. `resolve_and_fetch_owned_rows` and `prepare_local_rows_sparse_a2a` of `src/engine/07_engram_store.cuh`.

use crate::check;
use crate::error::{During, Error, Result};
use crate::files::Table;
use crate::memory::{Memory, Pages, bytes};
use crate::rules::{Cache, PAGE, ROW as WIDE, Run, at, held, is_ordered, once, runs};
use mover_disk::reader::{READERS, Reader, Readers};
use mover_disk::rules::Read;
use mover_ring::hosts::{ENTRY, ROW};
use std::sync::Arc;

const _: () = assert!(ROW as u64 == WIDE);

/// What the disk fills at a time: `slab_bytes`.
const BUFFER: usize = 16 << 20;
/// From so many rows on several readers share them, if the layer has several.
const MANY: usize = 4096;

/// For each rank the rows that go to it. A row has its number in the pass, and its place among this rank's rows.
pub type Lists = [Vec<(u32, u64)>; 4];
/// The same with their bytes, as they are sent: the number, and the row.
pub type Entries = [Vec<u8>; 4];

type HelperCpus = [usize; READERS - 1];

/// Extra io_uring submitters inherit the L1 worker's CPU 7 on Linux. Allow an explicit choice of
/// separate cores for large misses without assuming which cores the ring and doorbell have reserved.
fn helper_cpus(value: &str) -> Option<HelperCpus> {
    let mut fields = value.split(',');
    let mut cpus = [0; READERS - 1];
    for i in 0..cpus.len() {
        let cpu = fields.next()?.trim().parse().ok()?;
        if cpus[..i].contains(&cpu) {
            return None;
        }
        cpus[i] = cpu;
    }
    fields.next().is_none().then_some(cpus)
}

enum Disk {
    One(Box<Reader>),
    Several(Readers, Option<HelperCpus>),
}

pub struct Layer {
    table: Arc<Table>,
    /// How many rows this rank has.
    own: u64,
    disk: Disk,
    buffer: Arc<dyn Memory>,
    cache: Cache,
    /// The bytes of the cache's slots.
    kept: Vec<u8>,
}

/// Consecutive runs that fit into the buffer, and where each of them goes.
fn loads(runs: &[Run]) -> impl Iterator<Item = Vec<(Run, u64)>> {
    let mut runs = runs.iter().copied().peekable();
    std::iter::from_fn(move || {
        let (mut load, mut pages) = (Vec::new(), 0);
        while let Some(run) = runs.next_if(|run| pages + run.pages <= BUFFER as u64 / PAGE) {
            load.push((run, pages * PAGE));
            pages += run.pages;
        }
        (!load.is_empty()).then_some(load)
    })
}

impl Layer {
    /// Nothing stays in memory before `keep`. The disk has to be one that can be read as quickly as it goes. Only layer
    /// 1 has several readers, since the GPU waits for it first.
    pub fn open(table: Arc<Table>, me: u32, several: bool) -> Result<Self> {
        let buffer: Arc<dyn Memory> = Arc::new(Pages::new(BUFFER, 0)?);
        let disk = if several {
            let cpus = std::env::var("DS41_ENGRAM_READER_CPUS").ok().and_then(|s| helper_cpus(&s));
            Disk::Several(Readers::open(&table.path, &buffer)?, cpus)
        } else {
            Disk::One(Box::new(Reader::open(&table.path, &buffer)?))
        };
        let first = match &disk {
            Disk::One(reader) => reader,
            Disk::Several(readers, _) => readers.any(),
        };
        // ds41-fast would go on without them, and each pass would wait for the disk.
        check!(first.is_direct(), "{}: the file system can't read around its cache (O_DIRECT)", table.path.display());
        check!(first.is_quick(), "{}: the system has no io_uring to read this with", table.path.display());
        let cache = Cache::new(0).ok_or_else(|| Error("no memory".into()))?;
        Ok(Self { own: held(&table.pieces, me), table, disk, buffer, cache, kept: Vec::new() })
    }

    /// From now on `room` rows stay in memory: `init_hot_cache`.
    pub fn keep(&mut self, room: usize) -> Result<()> {
        let none = |why: &dyn std::fmt::Display| Error(format!("no memory for {room} rows of the Engram: {why}"));
        let bytes = room.checked_mul(ROW).ok_or_else(|| none(&"too many"))?;
        let mut kept = Vec::new();
        kept.try_reserve_exact(bytes).map_err(|error| none(&error))?;
        // All bytes are written here, so that the system finds the memory now and not during a pass.
        kept.resize(bytes, 0xFF);
        self.cache = Cache::new(room).ok_or_else(|| none(&"their index is too large"))?;
        self.kept = kept;
        Ok(())
    }

    /// Fills `out` with the rows of `lists`. `beat` is called whenever the disk has answered. If this fails, nothing
    /// new is kept, and `out` has no meaning.
    pub fn fetch(&mut self, lists: &Lists, out: &mut Entries, beat: impl Fn()) -> Result<()> {
        self.fetch_counted(lists, out, beat).map(|_| ())
    }

    /// Returns the local lookup count and the distinct rows that needed a disk read.
    pub(crate) fn fetch_counted(
        &mut self,
        lists: &Lists,
        out: &mut Entries,
        beat: impl Fn(),
    ) -> Result<(usize, usize)> {
        let asked: Vec<u64> = lists.iter().flatten().map(|&(_, local)| local).collect();
        check!(asked.iter().all(|&local| local < self.own), "a row that this rank doesn't have");
        // The bytes of each row in `out`, in the order of `asked`.
        let mut to: Vec<&mut [u8; ROW]> = Vec::with_capacity(asked.len());
        for (list, out) in lists.iter().zip(out) {
            out.resize(list.len() * ENTRY, 0);
            for (entry, (number, _)) in out.as_chunks_mut::<ENTRY>().0.iter_mut().zip(list) {
                let (head, row) = entry.split_first_chunk_mut().expect("an entry is longer than its number");
                *head = number.to_le_bytes();
                to.push(row.first_chunk_mut().expect("the rest of an entry is a row"));
            }
        }
        let mut gaps = Vec::new();
        for (index, slot) in self.cache.look(&asked).into_iter().enumerate() {
            match slot {
                Some(slot) => to[index].copy_from_slice(&self.kept[slot * ROW..(slot + 1) * ROW]),
                None => gaps.push(index),
            }
        }
        let missing = once(&gaps.iter().map(|&index| asked[index]).collect::<Vec<_>>());
        // Where each missing row goes first. The others get it from there.
        let mut first = vec![usize::MAX; missing.rows.len()];
        for (&index, &which) in gaps.iter().zip(&missing.which).rev() {
            first[which] = index;
        }
        self.read(&missing.rows, |which, row| *to[first[which]] = *row, beat)?;
        for (&index, &which) in gaps.iter().zip(&missing.which) {
            if index != first[which] {
                *to[index] = *to[first[which]];
            }
        }
        // If there are more than the cache has room for, then only the last ones would stay.
        let skipped = missing.rows.len().saturating_sub(self.cache.room());
        for (slot, &index) in self.cache.keep(&missing.rows[skipped..]).into_iter().zip(&first[skipped..]) {
            self.kept[slot * ROW..(slot + 1) * ROW].copy_from_slice(to[index]);
        }
        Ok((asked.len(), missing.rows.len()))
    }

    /// Reads rows that differ, and gives each to `take` with its place in `rows`.
    fn read(&mut self, rows: &[u64], mut take: impl FnMut(usize, &[u8; ROW]), beat: impl Fn()) -> Result<()> {
        let place = |which: usize| at(self.table.start, rows[which]);
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_unstable_by_key(|&which| rows[which]);
        let pages: Vec<u64> = order.iter().map(|&which| place(which) / PAGE).collect();
        check!(is_ordered(&pages), "the pages aren't in order");
        let mut order = order.into_iter().peekable();
        for load in loads(&runs(&pages)) {
            let read = |&(run, to): &(Run, u64)| Read { from: run.page * PAGE, to, len: (run.pages * PAGE) as u32 };
            let reads: Vec<Read> = load.iter().map(read).collect();
            let done = match &mut self.disk {
                Disk::One(reader) => reader.read(&reads, &self.buffer),
                Disk::Several(readers, cpus) => {
                    let parts = if rows.len() < MANY { 1 } else { readers.count() };
                    let parts: Vec<&[Read]> = reads.chunks(reads.len().div_ceil(parts)).collect();
                    if let Some(cpus) = *cpus {
                        readers.read_with(&parts, &self.buffer, |i| {
                            // A restricted cpuset can refuse a CPU. Retain inherited affinity then.
                            let _ = mover_ring::cpu::stay_on(cpus[i]);
                        })
                    } else {
                        readers.read(&parts, &self.buffer)
                    }
                }
            };
            done.during(self.table.path.display())?;
            beat();
            for (run, to) in load {
                let end = (run.page + run.pages) * PAGE;
                while let Some(which) = order.next_if(|&which| place(which) < end) {
                    let from = (place(which) - run.page * PAGE + to) as usize;
                    // SAFETY: the buffer belongs to this layer, and only its readers write there. They have ended, as
                    // `read` only comes back without an error if every read was answered. All of the buffer was written
                    // when it was made.
                    let row = unsafe { bytes(&*self.buffer, from..from + ROW) };
                    take(which, row.first_chunk().expect("the range is a row"));
                }
            }
        }
        check!(order.next().is_none(), "a row that no read has brought");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_placement_requires_one_distinct_cpu_per_helper() {
        assert_eq!(helper_cpus("17, 18,16"), Some([17, 18, 16]));
        for bad in ["", "17,18", "17,17,16", "17,-1,16", "17,18,16,15"] {
            assert_eq!(helper_cpus(bad), None);
        }
    }

    #[test]
    fn loads_fill_the_buffer_and_no_more() {
        let all: Vec<Run> = (0..1000).map(|n| Run { page: 40 * n, pages: 1 + n % 32 }).collect();
        let found: Vec<_> = loads(&all).collect();
        assert_eq!(found.iter().flatten().map(|(run, _)| *run).collect::<Vec<_>>(), all);
        for load in &found {
            let mut end = 0;
            for (run, to) in load {
                assert_eq!(*to, end);
                end += run.pages * PAGE;
            }
            assert!(end <= BUFFER as u64);
        }
        assert_eq!(found.len(), 5);
    }
}
