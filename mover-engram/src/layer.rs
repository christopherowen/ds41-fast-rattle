//! What one thread does for one layer: it finds rows of this rank in memory, or else reads them from the disk and keeps
//! them. `resolve_and_fetch_owned_rows` and `prepare_local_rows_sparse_a2a` of `src/engine/07_engram_store.cuh`.

use crate::check;
use crate::error::{During, Error, Result};
use crate::files::Table;
use crate::memory::{Memory, Pages, bytes};
use crate::rules::{Cache, PAGE, ROW as WIDE, Run, at, held, is_ordered, once, runs};
use mover_disk::reader::{READERS, Reader, Readers, SECTOR};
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

/// Compare the complete entries in rank order after a host I/O trial.
pub fn entry_digest(entries: &Entries) -> [u8; 32] {
    let mut sha = crate::sha256::Sha256::default();
    for bytes in entries {
        sha.add(bytes);
    }
    sha.end()
}

/// First occurrence of each distinct miss in the flattened peer lists. These
/// vectors already exist during scatter. No row bytes are duplicated here.
pub(crate) struct Admission {
    rows: Vec<u64>,
    first: Vec<usize>,
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Parallel {
    Slabs,
    Lanes,
    /// L14 uses only the first reader until the consumer reaches this prompt ticket.
    Foreground,
}

// Align every non-final slice to the disk's completion group. With the same
// padding probe result on each FD this adds no filler reads to the slab.
fn foreground_width(reads: usize, readers: usize) -> usize {
    reads
        .div_ceil(readers)
        .next_multiple_of(mover_disk::rules::TOGETHER as usize)
}

enum Disk {
    One(Box<Reader>),
    Several(Readers, Option<HelperCpus>, Parallel),
}

pub struct Layer {
    table: Arc<Table>,
    /// How many rows this rank has.
    own: u64,
    disk: Disk,
    buffer: Arc<dyn Memory>,
    // Only populated for DS41_ENGRAM_LANES=wide. Entry zero aliases
    // buffer, which remains the only destination for small reads.
    rooms: Vec<Arc<dyn Memory>>,
    cache: Cache,
    /// The bytes of the cache's slots.
    kept: Vec<u8>,
}

/// Consecutive runs that fit into the buffer, and where each of them goes.
fn loads(runs: &[Run], capacity: u64) -> impl Iterator<Item = Vec<(Run, u64)>> {
    let mut runs = runs.iter().copied().peekable();
    std::iter::from_fn(move || {
        let (mut load, mut pages) = (Vec::new(), 0);
        while let Some(run) = runs.next_if(|run| pages + run.pages <= capacity / PAGE) {
            load.push((run, pages * PAGE));
            pages += run.pages;
        }
        (!load.is_empty()).then_some(load)
    })
}

/// Each distinct miss has one destination, borrowed from its first occurrence in the pass.
type Target<'a> = (u64, &'a mut [u8; ROW]);

/// A load still reserves the same whole pages of the slab. Only a run
/// consisting of one page can be trimmed. Cover every requested row in it,
/// including its scale bytes, in one read at the original in-page offset.
fn trim_sectors(reads: &mut [Read], offsets: &mut &[u64]) -> Result<()> {
    let sector = u64::from(SECTOR);
    for read in reads {
        let end = read.from + u64::from(read.len);
        let first = offsets
            .first()
            .copied()
            .ok_or_else(|| Error("empty Engram run".into()))?;
        check!(first >= read.from && first < end, "row outside Engram run");
        let mut last = first;
        while let Some((&next, rest)) = offsets.split_first() {
            if next >= end {
                break;
            }
            check!(next >= last && next <= end - WIDE, "invalid Engram row");
            last = next;
            *offsets = rest;
        }
        if u64::from(read.len) == PAGE {
            let lo = first / sector * sector;
            let hi = (last + WIDE).next_multiple_of(sector);
            read.to += lo - read.from;
            read.from = lo;
            read.len = (hi - lo) as u32;
        }
    }
    Ok(())
}

/// Keep all rows of a page together, including at the boundary between two readers.
fn partition<'a, 'b>(mut rows: &'a mut [Target<'b>], count: usize) -> Vec<&'a mut [Target<'b>]> {
    let mut lanes = Vec::with_capacity(count);
    for left in (1..=count).rev() {
        if rows.is_empty() {
            break;
        }
        let mut end = rows.len().div_ceil(left);
        while end < rows.len() && rows[end - 1].0 / PAGE == rows[end].0 / PAGE {
            end += 1;
        }
        let (lane, rest) = rows.split_at_mut(end);
        lanes.push(lane);
        rows = rest;
    }
    lanes
}

/// Disjoint whole pages in the one registered slab. Three readers leave one page unused.
fn lane_range(index: usize, count: usize) -> std::ops::Range<usize> {
    assert!(index < count && count <= READERS);
    let width = BUFFER / PAGE as usize / count * PAGE as usize;
    index * width..(index + 1) * width
}

fn open_wide(
    path: &std::path::Path,
    first: &Arc<dyn Memory>,
) -> Result<(Readers, Vec<Arc<dyn Memory>>)> {
    let mut rooms = Vec::with_capacity(READERS);
    rooms.push(Arc::clone(first));
    for _ in 1..READERS {
        rooms.push(Arc::new(Pages::new(BUFFER, 0)?));
    }
    let readers = Readers::open_separate(path, rooms.as_slice().try_into().expect("one room per reader"))?;
    rooms.truncate(readers.count());
    Ok((readers, rooms))
}

/// Only this reader accesses the pages in its lane until all the readers have joined.
fn read_lane(
    reader: &mut Reader,
    buffer: &Arc<dyn Memory>,
    lane: std::ops::Range<usize>,
    rows: &mut [Target<'_>],
    beat: &dyn Fn(),
) -> Result<()> {
    let (base, width) = (lane.start, lane.len());
    check!(width >= crate::rules::LONGEST as usize * PAGE as usize && lane.end <= buffer.len(), "invalid lane");
    let pages: Vec<u64> = rows.iter().map(|(offset, _)| offset / PAGE).collect();
    check!(is_ordered(&pages), "the pages aren't in order");
    let offsets = reader
        .sectors_enabled()
        .then(|| rows.iter().map(|r| r.0).collect::<Vec<_>>());
    let mut offsets = offsets.as_deref();
    let mut rows = rows.iter_mut().peekable();
    for load in loads(&runs(&pages), width as u64) {
        let mut reads = Vec::with_capacity(load.len());
        for &(run, to) in &load {
            let len = run.pages * PAGE;
            check!(to + len <= width as u64, "read crosses its lane");
            reads.push(Read { from: run.page * PAGE, to: base as u64 + to, len: len as u32 });
        }
        if let Some(offsets) = &mut offsets {
            trim_sectors(&mut reads, offsets)?;
            reader.read_sectors(&reads, buffer)?;
        } else {
            reader.read(&reads, buffer)?;
        }
        beat();
        // SAFETY: Pages initializes the whole allocation. Each job has a distinct lane index and
        // identical width. Every read above has completed inside its lane, and other readers write
        // only to their own lanes. This slice expires before this reader can reuse the lane.
        let data = unsafe { bytes(&**buffer, base..base + width) };
        for (run, to) in load {
            let end = (run.page + run.pages) * PAGE;
            while let Some((offset, dst)) = rows.next_if(|(at, _)| *at < end) {
                let from = (*offset - run.page * PAGE + to) as usize;
                dst.copy_from_slice(&data[from..from + ROW]);
            }
        }
    }
    check!(rows.next().is_none(), "a row that no read has brought");
    Ok(())
}

impl Layer {
    /// Nothing stays in memory before `keep`. By default only L1 has several readers.
    pub fn open(table: Arc<Table>, me: u32, several: bool) -> Result<Self> {
        Self::open_for_worker(table, me, several, false, false)
    }

    /// Read-only access to reader capabilities and physical submission counters.
    pub fn readers(&self) -> &[Reader] {
        match &self.disk {
            Disk::One(r) => std::slice::from_ref(r.as_ref()),
            Disk::Several(rs, ..) => rs.all(),
        }
    }

    /// Also used to reproduce the worker's I/O in the standalone TP2 probe.
    pub fn open_for_worker(
        table: Arc<Table>,
        me: u32,
        several: bool,
        sectors: bool,
        foreground: bool,
    ) -> Result<Self> {
        let buffer: Arc<dyn Memory> = Arc::new(Pages::new(BUFFER, 0)?);
        let mut rooms = Vec::new();
        let mut disk = if several {
            let cpus = std::env::var("DS41_ENGRAM_READER_CPUS").ok().and_then(|s| helper_cpus(&s));
            let policy = std::env::var("DS41_ENGRAM_LANES");
            let mode = if matches!(policy.as_deref(), Ok("1" | "wide")) {
                Parallel::Lanes
            } else {
                Parallel::Slabs
            };
            let readers = if policy.as_deref() == Ok("wide") {
                let (readers, separate) = open_wide(&table.path, &buffer)?;
                rooms = separate;
                eprintln!(
                    "TP2_ENGRAM_LANES rank={me} readers={} fixed={} bytes_per_lane={BUFFER}",
                    readers.count(),
                    readers.all().iter().filter(|r| r.registered()).count(),
                );
                readers
            } else {
                Readers::open(&table.path, &buffer)?
            };
            Disk::Several(readers, cpus, mode)
        } else if foreground {
            // Same 16 MiB slab, ordinary synchronous slab boundaries. No L1
            // lane or L1 helper setting applies to this L14 worker.
            let readers = Readers::open(&table.path, &buffer)?;
            eprintln!("TP2_ENGRAM_FOREGROUND rank={me} layer=14 readers={}", readers.count());
            // The foreground branch uses helper threads only after the
            // consumer arrives. Unpinned threads inherit the L14 worker's CPU.
            let cpus = std::env::var("DS41_TP2_ENGRAM_FOREGROUND_CPUS").ok().and_then(|s| helper_cpus(&s));
            Disk::Several(readers, cpus, Parallel::Foreground)
        } else {
            Disk::One(Box::new(Reader::open(&table.path, &buffer)?))
        };
        if sectors {
            let active = match &mut disk {
                Disk::One(reader) => reader.enable_sectors(),
                Disk::Several(readers, ..) => readers.enable_sectors(),
            }
            .during(table.path.display())?;
            eprintln!(
                "TP2_ENGRAM_SECTORS rank={me} file={} active={active}",
                table.path.display()
            );
        }
        let first = match &disk {
            Disk::One(reader) => reader,
            Disk::Several(readers, ..) => readers.any(),
        };
        // ds41-fast would go on without them, and each pass would wait for the disk.
        check!(first.is_direct(), "{}: the file system can't read around its cache (O_DIRECT)", table.path.display());
        check!(first.is_quick(), "{}: the system has no io_uring to read this with", table.path.display());
        let cache = Cache::new(0).ok_or_else(|| Error("no memory".into()))?;
        Ok(Self { own: held(&table.pieces, me), table, disk, buffer, rooms, cache, kept: Vec::new() })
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
    pub fn fetch_counted(
        &mut self,
        lists: &Lists,
        out: &mut Entries,
        beat: impl Fn(),
    ) -> Result<(usize, usize)> {
        self.fetch_with_gate(lists, out, beat, |_, _| ())
    }

    /// The optional L14 gate only schedules I/O. It never receives the plan,
    /// row destinations, or cache state, and runs outside the store lock.
    pub(crate) fn fetch_with_gate(
        &mut self,
        lists: &Lists,
        out: &mut Entries,
        beat: impl Fn(),
        mut gate: impl FnMut(usize, usize),
    ) -> Result<(usize, usize)> {
        let background = |done, total| {
            gate(done, total);
            false
        };
        self.prepare(lists, out, beat, background, false)
            .map(|(counts, _)| counts)
    }

    /// A deferred ticket must be committed by this same worker before its
    /// next cache operation. Failed reads never produce an admission.
    pub(crate) fn prepare(
        &mut self,
        lists: &Lists,
        out: &mut Entries,
        beat: impl Fn(),
        gate: impl FnMut(usize, usize) -> bool,
        defer: bool,
    ) -> Result<((usize, usize), Option<Admission>)> {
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
        if let Disk::Several(readers, cpus, Parallel::Lanes) = &mut self.disk
            && readers.count() > 1
            && missing.rows.len() >= MANY
        {
            // once() preserves first occurrence order. Borrow each destination exactly once before
            // sorting the jobs by file offset. No raw pointer to an entry crosses threads.
            let mut targets = Vec::with_capacity(first.len());
            let mut rest = to.as_mut_slice();
            let mut from = 0;
            for (&index, &row) in first.iter().zip(&missing.rows) {
                let (dst, tail) = rest[index - from..].split_first_mut().expect("first occurrence");
                targets.push((at(self.table.start, row), &mut **dst));
                rest = tail;
                from = index + 1;
            }
            targets.sort_unstable_by_key(|&(offset, _)| offset);
            let mut jobs = partition(&mut targets, readers.count());
            let count = jobs.len();
            check!(self.rooms.is_empty() || self.rooms.len() >= count, "missing Engram reader slab");
            let setup = |i: usize| {
                if let Some(cpus) = *cpus {
                    let _ = mover_ring::cpu::stay_on(cpus[i]);
                }
            };
            readers
                .run_lanes(&mut jobs, setup, beat, |i, reader, job, beat| {
                    // Retry uses the same disjoint destination even on the
                    // primary reader. Its registration is selected by Arc identity.
                    if self.rooms.is_empty() {
                        read_lane(reader, &self.buffer, lane_range(i, count), job, beat)
                    } else {
                        read_lane(reader, &self.rooms[i], 0..BUFFER, job, beat)
                    }
                })
                .during(self.table.path.display())?;
        } else {
            self.read(&missing.rows, |which, row| *to[first[which]] = *row, beat, gate)?;
        }
        for (&index, &which) in gaps.iter().zip(&missing.which) {
            if index != first[which] {
                *to[index] = *to[first[which]];
            }
        }
        // If there are more than the cache has room for, then only the last ones would stay.
        let skipped = missing.rows.len().saturating_sub(self.cache.room());
        let counts = (asked.len(), missing.rows.len());
        if defer && skipped < missing.rows.len() {
            return Ok((
                counts,
                Some(Admission {
                    rows: missing.rows,
                    first,
                }),
            ));
        }
        for (slot, &index) in self.cache.keep(&missing.rows[skipped..]).into_iter().zip(&first[skipped..]) {
            self.kept[slot * ROW..(slot + 1) * ROW].copy_from_slice(to[index]);
        }
        Ok((counts, None))
    }

    pub(crate) fn commit(&mut self, admission: Admission, entries: &Entries) {
        let Admission { rows, first } = admission;
        let skipped = rows.len().saturating_sub(self.cache.room());
        let mut peer = 0;
        let mut base = 0;
        // once() emits rows in first-occurrence order, so the flattened
        // source indices increase even across duplicates and empty peers.
        for (slot, &index) in self.cache.keep(&rows[skipped..]).into_iter().zip(&first[skipped..]) {
            while index >= base + entries[peer].len() / ENTRY {
                base += entries[peer].len() / ENTRY;
                peer += 1;
            }
            let end = (index - base + 1) * ENTRY;
            self.kept[slot * ROW..(slot + 1) * ROW].copy_from_slice(&entries[peer][end - ROW..end]);
        }
    }

    /// Reads rows that differ, and gives each to `take` with its place in `rows`.
    fn read(
        &mut self,
        rows: &[u64],
        mut take: impl FnMut(usize, &[u8; ROW]),
        beat: impl Fn(),
        mut gate: impl FnMut(usize, usize) -> bool,
    ) -> Result<()> {
        let place = |which: usize| at(self.table.start, rows[which]);
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_unstable_by_key(|&which| rows[which]);
        let pages: Vec<u64> = order.iter().map(|&which| place(which) / PAGE).collect();
        check!(is_ordered(&pages), "the pages aren't in order");
        let sectors = match &self.disk {
            Disk::One(reader) => reader.sectors_enabled(),
            Disk::Several(readers, ..) => readers.any().sectors_enabled(),
        };
        let offsets = sectors.then(|| order.iter().copied().map(place).collect::<Vec<_>>());
        let mut offsets = offsets.as_deref();
        let mut order = order.into_iter().peekable();
        let runs = runs(&pages);
        let mut done_runs = 0;
        for load in loads(&runs, BUFFER as u64) {
            let read = |&(run, to): &(Run, u64)| Read { from: run.page * PAGE, to, len: (run.pages * PAGE) as u32 };
            let mut reads: Vec<Read> = load.iter().map(read).collect();
            if let Some(offsets) = &mut offsets {
                trim_sectors(&mut reads, offsets)?;
            }
            let done = match &mut self.disk {
                Disk::One(reader) => {
                    if rows.len() >= MANY {
                        gate(done_runs, runs.len());
                        done_runs += load.len();
                    }
                    if sectors {
                        reader.read_sectors(&reads, &self.buffer)
                    } else {
                        reader.read(&reads, &self.buffer)
                    }
                }
                Disk::Several(readers, cpus, mode) => {
                    let width = if *mode == Parallel::Foreground {
                        let waiting = rows.len() >= MANY && gate(done_runs, runs.len());
                        done_runs += load.len();
                        if waiting && readers.count() > 1 {
                            foreground_width(reads.len(), readers.count())
                        } else {
                            reads.len()
                        }
                    } else {
                        let parts = if rows.len() < MANY { 1 } else { readers.count() };
                        reads.len().div_ceil(parts)
                    };
                    let mut parts: Vec<&[Read]> = reads.chunks(width).collect();
                    if *mode == Parallel::Foreground && parts.len() == 1 {
                        // Decode, hints and unboosted slabs retain the original
                        // single-reader error behavior, without a retry.
                        check!(!readers.has_lost(), "the disk may still write into the buffer");
                        if sectors {
                            readers.first().read_sectors(&reads, &self.buffer)
                        } else {
                            readers.first().read(&reads, &self.buffer)
                        }
                    } else if sectors {
                        let setup = |i: usize| {
                            if let Some(cpus) = *cpus {
                                let _ = mover_ring::cpu::stay_on(cpus[i]);
                            }
                        };
                        let buffer = &self.buffer;
                        readers.run_lanes(&mut parts, setup, || (), |_, reader, reads, _| {
                            reader.read_sectors(reads, buffer)
                        })
                    } else if let Some(cpus) = *cpus {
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

/// A regular file works with pread on hosts without io_uring.
#[cfg(test)]
pub(crate) fn test_layer(name: &str, room: usize) -> Layer {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("engram-commit-{name}-{}", std::process::id()));
    let mut image = vec![0; 3 * PAGE as usize];
    for id in 0..30 {
        let pos = at(PAGE, id) as usize;
        image[pos..pos + ROW].fill(id as u8 + 1);
    }
    std::fs::File::create_new(&path).unwrap().write_all(&image).unwrap();
    let buffer: Arc<dyn Memory> = Arc::new(Pages::new(BUFFER, 0).unwrap());
    let disk = Disk::One(Box::new(Reader::open(&path, &buffer).unwrap()));
    std::fs::remove_file(&path).unwrap();
    let table = Arc::new(Table {
        path,
        start: PAGE,
        pieces: Vec::new(),
        mark: [0; 32],
    });
    let mut layer = Layer {
        table,
        own: 30,
        disk,
        buffer,
        rooms: Vec::new(),
        cache: Cache::new(0).unwrap(),
        kept: Vec::new(),
    };
    layer.keep(room).unwrap();
    layer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_disk_read_never_admits_a_partial_prompt() {
        let mut layer = test_layer("short", 3);
        let mut out = Entries::default();
        let original = [vec![(0, 14)], vec![], vec![], vec![]];
        layer.fetch(&original, &mut out, || ()).unwrap();
        let before = layer.kept.clone();
        // The last row of this table would require another physical page.
        layer.own = 31;
        let beyond_file = [vec![(0, 0), (1, 30)], vec![], vec![], vec![]];
        assert!(
            layer
                .prepare(&beyond_file, &mut out, || (), |_, _| false, true)
                .is_err()
        );
        assert_eq!(layer.kept, before);
        assert_eq!(layer.cache.look(&[14, 0, 30]), [Some(0), None, None]);
    }

    #[test]
    fn deferred_admission_matches_bytes_hits_and_eviction_order() {
        let mut eager = test_layer("eager", 0);
        let mut deferred = test_layer("deferred", 0);
        for room in [0, 1, 3, 5, 30] {
            eager.keep(room).unwrap();
            deferred.keep(room).unwrap();
            for lists in [
                [vec![], vec![(42, 0), (1, 14)], vec![], vec![(8, 15), (3, 0), (7, 29)]],
                [vec![(0, 15), (9, 15)], vec![], vec![(1, 14)], vec![]],
                [vec![], vec![], vec![], vec![(1, 5), (4, 6), (7, 7), (8, 29), (3, 5)]],
                [vec![(2, 7), (1, 0)], vec![(77, 29)], vec![(5, 14)], vec![(9, 7)]],
            ] {
                let (mut a, mut b) = (Entries::default(), Entries::default());
                let expected = eager.fetch_counted(&lists, &mut a, || ()).unwrap();
                let before = deferred.kept.clone();
                let (got, admission) = deferred.prepare(&lists, &mut b, || (), |_, _| false, true).unwrap();
                assert_eq!(got, expected);
                assert_eq!(a, b);
                assert_eq!(deferred.kept, before);
                assert_eq!(admission.is_some(), room > 0 && got.1 > 0);
                if let Some(admission) = admission {
                    deferred.commit(admission, &b);
                }
                assert_eq!(deferred.kept, eager.kept);
            }
        }
    }

    #[test]
    fn every_sector_span_preserves_all_packed_rows_and_scale_bytes() {
        // Headerless and DS41ENG2. Include every nonempty set of 15 packed
        // rows, so both extremes of the minimal covering span are exercised.
        for start in [0, PAGE] {
            let mut isolated = 0;
            for mask in 1..(1u32 << 15) {
                let offsets: Vec<_> = (0..15)
                    .filter(|i| mask & (1 << i) != 0)
                    .map(|i| at(start, 45 + i))
                    .collect();
                let mut left = offsets.as_slice();
                let mut reads = [Read {
                    from: start + 3 * PAGE,
                    to: 5 * PAGE,
                    len: PAGE as u32,
                }];
                trim_sectors(&mut reads, &mut left).unwrap();
                assert!(left.is_empty());
                let r = reads[0];
                let end = r.from + u64::from(r.len);
                assert_eq!((r.from % 512, r.to % 512, r.len % 512), (0, 0, 0));
                assert_eq!(r.to - r.from, 2 * PAGE - start);
                assert!(r.from + 512 > offsets[0]);
                assert!(end - 512 < offsets.last().unwrap() + 264);
                assert!(offsets.iter().all(|&at| r.from <= at && at + 264 <= end));
                if mask.count_ones() == 1 {
                    isolated += r.len;
                }
            }
            assert_eq!(isolated, 8 * 512 + 7 * 1024);
        }
    }

    #[test]
    fn sector_loads_keep_coalesced_pages_and_reuse_the_same_slab_offsets() {
        let offsets = [at(0, 1), at(0, 45), at(0, 89), at(0, 134)];
        let mut left = offsets.as_slice();
        let mut first = [
            Read {
                from: 0,
                to: 0,
                len: 4096,
            },
            Read {
                from: 3 * PAGE,
                to: PAGE,
                len: 12288,
            },
        ];
        trim_sectors(&mut first, &mut left).unwrap();
        assert_eq!(first[0].len, 1024);
        assert_eq!(
            first[1],
            Read {
                from: 3 * PAGE,
                to: PAGE,
                len: 12288
            }
        );
        assert_eq!(left, &offsets[3..]);
        let mut last = [Read {
            from: 8 * PAGE,
            to: 0,
            len: 4096,
        }];
        trim_sectors(&mut last, &mut left).unwrap();
        assert_eq!(
            last[0],
            Read {
                from: 8 * PAGE + 3584,
                to: 3584,
                len: 512
            }
        );
        assert!(left.is_empty());
        assert!(trim_sectors(&mut first, &mut left).is_err());
    }

    #[test]
    fn helper_placement_requires_one_distinct_cpu_per_helper() {
        assert_eq!(helper_cpus("17, 18,16"), Some([17, 18, 16]));
        for bad in ["", "17,18", "17,17,16", "17,-1,16", "17,18,16,15"] {
            assert_eq!(helper_cpus(bad), None);
        }
    }

    #[test]
    fn foreground_slices_preserve_reader_and_padding_bounds() {
        use mover_disk::reader::DEPTH;
        use mover_disk::rules::fillers_for;
        for n in 1..=BUFFER / PAGE as usize {
            for count in 1..=READERS {
                let width = foreground_width(n, count);
                let chunks = n.div_ceil(width);
                assert!((1..=count).contains(&chunks));
                let pads = |len: usize| fillers_for(len as u32 % DEPTH, DEPTH);
                assert_eq!(
                    (chunks as u32 - 1) * pads(width) + pads(n - (chunks - 1) * width),
                    pads(n)
                );
            }
        }
    }

    #[test]
    fn lanes_share_neither_pages_nor_destinations() {
        let mut out = vec![[0; ROW]; 197];
        let mut targets: Vec<Target<'_>> =
            out.iter_mut().enumerate().map(|(i, dst)| (at(PAGE, i as u64), dst)).collect();
        for count in 1..=READERS {
            let mut end = 0;
            for i in 0..count {
                let range = lane_range(i, count);
                assert_eq!(range.start, end);
                assert!(range.end <= BUFFER && range.len().is_multiple_of(PAGE as usize));
                end = range.end;
            }
            let lanes = partition(&mut targets, count);
            assert_eq!(lanes.len(), count);
            assert_eq!(lanes.iter().map(|lane| lane.len()).sum::<usize>(), 197);
            for pair in lanes.windows(2) {
                assert!(pair[0].last().unwrap().0 / PAGE < pair[1][0].0 / PAGE);
            }
        }
    }

    #[test]
    fn lanes_match_original_and_file_across_slab_boundaries_and_cache_hits() {
        use std::io::Write;
        // One header page, then more than 16 MiB. Distinct words identify each byte range.
        let path = std::env::temp_dir().join(format!("engram-lanes-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        let pages = BUFFER / PAGE as usize + 517;
        let size = (pages + 1) * PAGE as usize;
        let mut image = vec![0; size];
        for (i, word) in image.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&(i as u32).to_le_bytes());
        }
        file.write_all(&image).unwrap();
        drop(file);
        let buffer: Arc<dyn Memory> = Arc::new(Pages::new(BUFFER, 0).unwrap());
        let readers = Readers::open(&path, &buffer).unwrap();
        let (wide, rooms) = open_wide(&path, &buffer).unwrap();
        let single = Reader::open(&path, &buffer).unwrap();
        std::fs::remove_file(&path).unwrap(); // The readers hold open descriptors.
        assert_eq!(readers.count(), READERS);
        let own = pages as u64 * 15;
        let table = Arc::new(Table { path, start: PAGE, pieces: Vec::new(), mark: [0; 32] });
        let disk = Disk::Several(readers, None, Parallel::Slabs);
        let mut layer = Layer { table, own, disk, buffer, rooms: Vec::new(), cache: Cache::new(0).unwrap(), kept: Vec::new() };
        let mut lists = Lists::default();
        for page in (0..pages as u64).rev() {
            // First and last rows in each page, plus a duplicate going to another rank.
            for (rank, offset) in [(0, 0), (1, 14), (2, 0)] {
                lists[rank].push(((page * 3 + rank as u64) as u32, page * 15 + offset));
            }
        }
        let mut expected = Entries::default();
        layer.fetch_with_gate(&lists, &mut expected, || (), |_, _| panic!("L1 yielded")).unwrap();
        for (list, entries) in lists.iter().zip(&expected) {
            for (&(number, local), entry) in list.iter().zip(entries.as_chunks::<ENTRY>().0) {
                let start = (1 + local as usize / 15) * 4096 + local as usize % 15 * 264;
                assert_eq!(entry[..4], number.to_le_bytes());
                assert_eq!(entry[4..], image[start..start + 264]);
            }
        }
        // The foreground request can arrive between any two slabs.
        let Disk::Several(_, _, mode) = &mut layer.disk else {
            unreachable!()
        };
        *mode = Parallel::Foreground;
        let mut out = Entries::default();
        for boost in [0, 1, 2] {
            layer.keep(pages * 2).unwrap();
            let mut calls = Vec::new();
            let gate = |done, total| {
                calls.push((done, total));
                calls.len() > boost
            };
            let (got, pending) = layer.prepare(&lists, &mut out, || (), gate, true).unwrap();
            assert_eq!(got, (3 * pages, 2 * pages));
            assert!(out == expected);
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].0, 0);
            assert!(calls[1].0 > 0 && calls[1].0 < calls[0].1);
            layer.commit(pending.unwrap(), &out);
            let gate = |_, _| panic!("fully cached L14 should issue no I/O");
            assert_eq!(
                layer.fetch_with_gate(&lists, &mut out, || (), gate).unwrap(),
                (3 * pages, 0)
            );
            assert!(out == expected);
        }
        let Disk::Several(_, _, mode) = &mut layer.disk else {
            unreachable!()
        };
        *mode = Parallel::Lanes;
        for room in [0, pages * 2] {
            layer.keep(room).unwrap();
            for repeat in 0..2 {
                out.iter_mut().for_each(|entries| entries.fill(0xFF));
                let misses = if room > 0 && repeat > 0 { 0 } else { 2 * pages };
                assert_eq!(layer.fetch_counted(&lists, &mut out, || ()).unwrap(), (3 * pages, misses));
                assert!(out == expected, "lane bytes changed at cache size {room}, pass {repeat}");
            }
        }
        assert_eq!(rooms.len(), READERS);
        assert!(Arc::ptr_eq(&rooms[0], &layer.buffer));
        for (i, room) in rooms.iter().enumerate() {
            assert_eq!(room.len(), BUFFER);
            assert!(rooms[..i].iter().all(|r| !Arc::ptr_eq(room, r)));
        }
        layer.disk = Disk::Several(wide, None, Parallel::Lanes);
        layer.rooms = rooms;
        layer.keep(pages * 2).unwrap();
        for misses in [2 * pages, 0] {
            out.iter_mut().for_each(|entries| entries.fill(0xAA));
            assert_eq!(layer.fetch_counted(&lists, &mut out, || ()).unwrap(), (3 * pages, misses));
            assert!(out == expected, "separate lanes changed bytes");
        }
        // Small requests still use the primary slab, even with wide lanes.
        layer.keep(0).unwrap();
        let mut small = Lists::default();
        small[0] = lists[0][..2].to_vec();
        assert_eq!(layer.fetch_counted(&small, &mut out, || ()).unwrap(), (2, 2));
        assert_eq!(out[0], expected[0][..2 * ENTRY]);
        layer.rooms.clear();
        // L14 uses one reader. Count physical coalesced runs, including
        // multiple rows per page, instead of counting the requested IDs.
        layer.disk = Disk::One(Box::new(single));
        layer.keep(pages * 2).unwrap();
        for repeat in 0..2 {
            let mut calls = Vec::new();
            let gate = |done, total| calls.push((done, total));
            out.iter_mut().for_each(|entries| entries.fill(0xFF));
            let got = layer.fetch_with_gate(&lists, &mut out, || (), gate).unwrap();
            assert_eq!(got, (3 * pages, if repeat == 0 { 2 * pages } else { 0 }));
            assert!(out == expected, "L14 bytes changed on pass {repeat}");
            if repeat == 0 {
                let total = pages.div_ceil(crate::rules::LONGEST as usize);
                let first = BUFFER / PAGE as usize / crate::rules::LONGEST as usize;
                assert_eq!(calls, [(0, total), (first, total)]);
            } else {
                assert!(calls.is_empty());
            }
        }
    }

    #[test]
    fn loads_fill_the_buffer_and_no_more() {
        let all: Vec<Run> = (0..1000).map(|n| Run { page: 40 * n, pages: 1 + n % 32 }).collect();
        let found: Vec<_> = loads(&all, BUFFER as u64).collect();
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
