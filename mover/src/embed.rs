//! Only the lookup kernels see compact row indices. All other consumers
//! keep the unmodified pass and DSpark metadata.
use crate::check;
use crate::device::{Device, Stream};
use crate::error::{During, Error, Result};
use crate::kernels::On;
use crate::memory::{Fixed, Pinned, Read};
use crate::model::{HIDDEN, VOCABULARY};
use crate::pack::{ExpertFile, Pack};
pub(crate) use cache::paired;
use std::cell::{Ref, RefCell};
use std::fs::File;
use std::time::{Duration, Instant};

mod cache;
mod disk;

const ROW: usize = HIDDEN * 2;
pub(crate) const ROWS: usize = 16384;

pub(crate) fn paged_pack(
    device: &Device,
    file: ExpertFile,
    ranks: usize,
) -> Result<(Pack, ExpertFile, Option<Embedding>)> {
    if ranks != 2 || std::env::var("DS41_OFFLOAD_EMBED").as_deref() != Ok("1") {
        let (pack, file) = Pack::resident_from(device, file)?;
        return Ok((pack, file, None));
    }
    let mut staged = None;
    let mut absorb = |source: &File, start, end, at, data: &[u8]| {
        if staged.is_none() {
            staged = Some(Stage::new(device, source, start, end)?);
        }
        let stage = staged.as_mut().unwrap();
        stage
            .cache
            .absorb(&mut stage.table.values_mut(..)?, at, data)
            .during("index embed.weight")
    };
    let (pack, file) = Pack::resident_with_embed(device, file, Some(&mut absorb))?;
    let stage = staged.ok_or_else(|| Error::new("empty embed.weight"))?;
    Ok((
        pack,
        file,
        Some(Embedding(Binding::Cached(RefCell::new(Box::new(stage))))),
    ))
}

/// Both allocations referenced by captured kernels live with the weights.
/// Replays use the same addresses and freshly staged contents.
pub(crate) struct Stage {
    table: Pinned<u8>,
    ids: Pinned<u32>,
    cache: cache::Cache,
    count: usize,
    disk: disk::Disk,
    requests: u64,
    stages: u64,
    prepare_time: Duration,
    vote_time: Duration,
}

impl Stage {
    fn new(device: &Device, file: &File, start: u64, end: u64) -> Result<Self> {
        let disk = disk::Disk::new(file, start, end).during("open embedding reader")?;
        eprintln!(
            "TP2_EMBED_READER direct={} uring={}",
            disk.reader.is_direct(),
            disk.reader.is_quick()
        );
        Ok(Self {
            table: device.pinned_for_kernels("h_embed_table", ROWS * ROW)?,
            ids: device.pinned_for_kernels("h_embed_ids", ROWS)?,
            cache: cache::Cache::new(VOCABULARY, ROWS),
            count: 0,
            disk,
            requests: 0,
            stages: 0,
            prepare_time: Duration::ZERO,
            vote_time: Duration::ZERO,
        })
    }

    fn prepare(
        &mut self,
        stream: &Stream,
        count: usize,
        fill: impl FnOnce(&mut [u32]) -> Result<()>,
    ) -> Result<()> {
        self.count = 0;
        check!(
            (1..=ROWS).contains(&count),
            "offloaded embedding supports 1..={ROWS} rows per pass"
        );
        // read_here records both buffers on capture AND replay. rewrite
        // waits for earlier uses before granting host write access.
        let mut ids = self.ids.rewrite(stream, ..count)?;
        fill(&mut ids)?;
        let mut table = self.table.rewrite(stream, ..)?;
        self.cache
            .stage(&mut self.disk, &mut table, &mut ids)
            .during("stage embed.weight")?;
        mover_disk::memory::before_gpu_sees();
        self.requests += count as u64;
        self.count = count;
        Ok(())
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let io = self.disk.reader.counts();
        eprintln!(
            "TP2_EMBED_DONE rows={} cold_rows={} batches={} pieces={} disk_bytes={} stages={} prepare_us={} vote_us={}",
            self.requests,
            self.cache.cold,
            io.batches,
            io.pieces,
            io.bytes,
            self.stages,
            self.prepare_time.as_micros(),
            self.vote_time.as_micros()
        );
    }
}

enum Binding {
    Full(Fixed<u16>),
    Cached(RefCell<Box<Stage>>),
}

/// Full input embeddings unless TP2 staging was explicitly selected.
pub struct Embedding(Binding);

impl From<Fixed<u16>> for Embedding {
    fn from(table: Fixed<u16>) -> Self {
        Self(Binding::Full(table))
    }
}

impl Embedding {
    /// A direct full-table read is only possible for a resident binding.
    pub fn resident(&self) -> Option<&Fixed<u16>> {
        match &self.0 {
            Binding::Full(table) => Some(table),
            Binding::Cached(_) => None,
        }
    }

    pub(crate) fn offloaded(&self) -> bool {
        self.resident().is_none()
    }

    /// This runs before every graph launch. The graph body is skipped on replay.
    pub(crate) fn stage(
        &self,
        on: On<'_>,
        count: usize,
        fill: impl FnOnce(&mut [u32]) -> Result<()>,
    ) -> Result<()> {
        if let Binding::Cached(stage) = &self.0 {
            let mut stage = stage.borrow_mut();
            let start = Instant::now();
            let ready = stage.prepare(on.stream, count, fill);
            stage.prepare_time += start.elapsed();
            stage.stages += 1;
            // Paired rank-owned slices can diverge in hit rate. Both peers vote
            // even on an all-hit call so a failed cold read stops both ranks.
            let start = Instant::now();
            let all = on.ring.vote(ready.is_ok())?;
            stage.vote_time += start.elapsed();
            ready?;
            check!(all, "peer failed to stage embed.weight");
        }
        Ok(())
    }

    pub(crate) fn source(&self) -> Source<'_> {
        match &self.0 {
            Binding::Full(table) => Source::Full(table),
            Binding::Cached(stage) => Source::Cached(Ref::map(stage.borrow(), |s| &**s)),
        }
    }
}

pub(crate) enum Source<'a> {
    Full(&'a Fixed<u16>),
    Cached(Ref<'a, Stage>),
}

impl Source<'_> {
    pub fn ids<'a>(
        &'a self,
        stream: &Stream,
        original: Read<'a, u32>,
        offset: usize,
    ) -> Result<Read<'a, u32>> {
        match self {
            Self::Full(_) => Ok(original),
            Self::Cached(stage) => {
                let end = offset + original.len();
                check!(end <= stage.count, "missing staged embedding rows");
                stream.read_here(&stage.ids, offset..end)
            }
        }
    }

    pub fn table(&self, stream: &Stream) -> Result<Read<'_, u16>> {
        match self {
            Self::Full(table) => stream.read(table, ..),
            Self::Cached(stage) => stream.read_here(&stage.table, ..)?.of(),
        }
    }

    pub fn vocabulary(&self) -> u32 {
        match self {
            Self::Full(_) => VOCABULARY as u32,
            Self::Cached(_) => ROWS as u32,
        }
    }
}
