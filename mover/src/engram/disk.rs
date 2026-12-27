//! The store of a mover that has tables and a ring. `mover-engram` brings the rows into memory that the GPU can copy
//! from, and a kernel makes the numbers of them where the layers want these. What `fetch_rows` of
//! `src/engine/07_engram_store.cuh` does from `:3690` on.

use super::LOOKED;
use super::fours::{BLOCK, Four};
use super::store::Store;
use crate::check;
use crate::cluster::Cluster;
use crate::device::{Device, Stream};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::plan;
use crate::memory::{Buffer, Pinned, Write};
use crate::model::{ENGRAM_LAYERS, RANKS};
use mover_engram::clock::Clock;
use mover_engram::rules::HEADS;
use mover_engram::store::{self as rows, Fill, Staging, TOKEN, cache_mib_for_world};
use mover_ring::hosts::Hosts;
use mover_ring::mesh::Mesh;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// The most rows of a decode pass: `kDecodeGraphMaxM`.
const FEW: usize = mover_engram::rules::FEW as usize;

/// What is done with the links between the hosts.
pub type Work<'a> = &'a mut dyn FnMut(&mut Hosts<'_>) -> mover_engram::error::Result<()>;

/// Whoever has the links between the hosts, and lends them. The hosts exchange rows by way of the same ones as
/// everything else.
pub trait Links {
    fn lend(&self, work: Work<'_>) -> Result<()>;
}

impl Links for Cluster {
    fn lend(&self, work: Work<'_>) -> Result<()> {
        self.hosts(work)
    }
}

/// For a test, which has no ring.
impl Links for RefCell<Mesh> {
    fn lend(&self, work: Work<'_>) -> Result<()> {
        Ok(self.borrow_mut().hosts(work)?)
    }
}

pub struct Disk {
    links: Rc<dyn Links>,
    inner: RefCell<Inner>,
}

struct Inner {
    store: rows::Store,
    /// All ranks have tables that belong together.
    agreed: bool,
    /// Rows as the disk has them: for each layer those of a decode pass and those of a prompt. `pf_raw_buf_`.
    here: [[Pinned<u8>; 2]; 2],
    /// The same on the GPU, one block of them. Layer 14's for a decode pass have a buffer of their own, since another
    /// stream copies them. `d_engram_raw_stage_`.
    there: Buffer<u8>,
    there_14: Buffer<u8>,
}

/// Where the store writes rows. The host waits for `stream` if the GPU may still copy what was there.
struct Here<'a> {
    places: &'a mut [[Pinned<u8>; 2]; 2],
    stream: &'a Stream,
}

impl Staging for Here<'_> {
    fn write(&mut self, late: bool, prompt: bool, len: usize, fill: Fill<'_>) -> mover_engram::error::Result<()> {
        let place = &mut self.places[usize::from(late)][usize::from(prompt)];
        let mut place = place.rewrite(self.stream, ..len).map_err(|error| mover_engram::error::Error(error.0))?;
        fill(&mut place)
    }
}

fn ours<T>(result: mover_engram::error::Result<T>) -> Result<T> {
    result.map_err(|error| Error(error.0))
}

impl Disk {
    /// Opens the tables of rank `me` in `folder` for passes of up to `most` rows. The links needn't be there yet.
    pub fn open(
        device: &Device, links: Rc<dyn Links>, hash: &Path, folder: &Path, me: u32, most: usize,
    ) -> Result<Self> {
        Self::open_for_world(device, links, hash, folder, me, RANKS as u32, most)
    }

    /// World-parameterized `Disk::open` across `ranks in 1..=4` (supports TP2/TP3/TP4 sharded Engram tables).
    pub fn open_for_world(
        device: &Device, links: Rc<dyn Links>, hash: &Path, folder: &Path, me: u32, ranks: u32, most: usize,
    ) -> Result<Self> {
        let store = ours(rows::Store::open_for_world(hash, folder, me, ranks))?;
        // A rank gets all rows of a non-shared prompt (TP1/TP2 Form::Many uses all rows), or its share on TP3/TP4.
        let own = if ranks <= 2 { most } else { plan::SHARED.max(most / (ranks as usize) + 2) };
        let place = |name: &str, rows: usize| device.pinned(name, rows * TOKEN);
        let here = [
            [place("h_engram_raw_l1", FEW)?, place("h_engram_raw_l1_prompt", own)?],
            [place("h_engram_raw_l14", FEW)?, place("h_engram_raw_l14_prompt", own)?],
        ];
        let there = device.zeros("d_engram_raw_stage", BLOCK * TOKEN)?;
        let there_14 = device.zeros("d_engram_raw_stage_l14", FEW * TOKEN)?;
        Ok(Self { links, inner: RefCell::new(Inner { store, agreed: false, here, there, there_14 }) })
    }
}

impl Disk {
    /// For a test: the times of the last fetch.
    pub fn note(&self, clock: &mut Clock, number: u32) -> Result<()> {
        ours(clock.note(number, &self.inner.borrow().store))
    }
}

impl Store for Disk {
    fn keep(&self, later: u64) -> Result<()> {
        let ranks = self.inner.borrow().store.ranks();
        let mib = ours(cache_mib_for_world(later, ranks))?;
        eprintln!(
            "mover: {mib} MiB of memory are for rows of the Engram (TP{ranks}), and {later} MiB for slabs are still free"
        );
        ours(self.inner.borrow().store.keep(mib))
    }

    /// The first fetch does this if there was no `Order::Warm`.
    fn agree(&self) -> Result<()> {
        let Inner { store, agreed, .. } = &mut *self.inner.borrow_mut();
        if !*agreed {
            self.links.lend(&mut |hosts| store.agree(hosts))?;
            *agreed = true;
        }
        Ok(())
    }

    fn ahead(&self, fours: &[Four]) -> Result<()> {
        ours(self.inner.borrow().store.ahead(fours))
    }

    /// The rows are exchanged when the pass fetches them, also if that could be done earlier. `beside` holds for all
    /// prompts whose rows the ranks share out, and for no others: see `Engram::begin`.
    fn begin(&self, fours: &[Four], first: Option<usize>, beside: bool) -> Result<()> {
        ours(self.inner.borrow_mut().store.begin(fours, first, beside))
    }

    fn fetch(&self, on: On<'_>, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()> {
        let late = layer == ENGRAM_LAYERS[1];
        check!(late || layer == ENGRAM_LAYERS[0], "layer {layer} has no Engram");
        check!(to.len() == fours.len() * LOOKED, "room for {} numbers, and {} rows", to.len(), fours.len());
        self.agree()?;
        let On { kernels, stream, .. } = on;
        let Inner { store, here, there, there_14, .. } = &mut *self.inner.borrow_mut();
        let mut places = Here { places: here, stream };
        let mut found = None;
        self.links.lend(&mut |hosts| {
            found = Some(store.fetch(hosts, late, fours, &mut places)?);
            Ok(())
        })?;
        let found = found.ok_or_else(|| Error::new("nobody has asked for the rows"))?;
        let rows = found.tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let there = if late && !found.prompt { there_14 } else { there };
        let here = &here[usize::from(late)][usize::from(found.prompt)];
        stream.put(there, 0, here, found.from * TOKEN..(found.from + rows) * TOKEN)?;
        let count = rows * HEADS;
        let program = &kernels.streams.decode_rows;
        program.decode_rows(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_decode_rows(shape))?,
            &*stream.read(there, ..rows * TOKEN)?,
            &mut *to.part(found.tokens.start * LOOKED..found.tokens.end * LOOKED)?,
            count as u32,
        )?;
        Ok(())
    }

    fn end(&self) -> Result<()> {
        ours(self.inner.borrow_mut().store.end())
    }
}
