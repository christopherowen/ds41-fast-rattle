//! The store of a mover that has tables and a ring. `mover-engram` brings the rows into memory that the GPU can copy
//! from, and a kernel makes the numbers of them where the layers want these. What `fetch_rows` of
//! `src/engine/07_engram_store.cuh` does from `:3690` on.

use super::LOOKED;
use super::fours::{BLOCK, Four};
use super::store::Store;
use crate::check;
use crate::device::{Device, Stream};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::plan;
use crate::memory::{Buffer, Pinned, Write};
use crate::model::{ENGRAM_LAYERS, RANKS};
use mover_engram::rules::HEADS;
use mover_engram::store::{self as rows, Fill, Staging, TOKEN, cache_mib};
use mover_ring::mesh::Mesh;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// The most rows of a decode pass: `kDecodeGraphMaxM`.
const FEW: usize = mover_engram::rules::FEW as usize;

pub struct Disk {
    /// The hosts exchange rows by way of the same links as everything else.
    mesh: Rc<RefCell<Mesh>>,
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
    /// Opens the tables in `folder` for passes of up to `most` rows. `later` MiB of memory are still going to be taken by
    /// others. This may take longer on one rank than on another, and an exchange only waits for seconds. So the ranks
    /// find out in the first fetch whether their tables belong together.
    pub fn open(
        device: &Device, mesh: Rc<RefCell<Mesh>>, hash: &Path, folder: &Path, most: usize, later: u64,
    ) -> Result<Self> {
        let me = mesh.borrow().me();
        // A rank gets the rows of a prompt that isn't shared, or of a quarter of each half.
        let own = plan::SHARED.max(most / RANKS + 2);
        let place = |name: &str, rows: usize| device.pinned(name, rows * TOKEN);
        let here = [
            [place("h_engram_raw_l1", FEW)?, place("h_engram_raw_l1_prompt", own)?],
            [place("h_engram_raw_l14", FEW)?, place("h_engram_raw_l14_prompt", own)?],
        ];
        let there = device.zeros("d_engram_raw_stage", BLOCK * TOKEN)?;
        let there_14 = device.zeros("d_engram_raw_stage_l14", FEW * TOKEN)?;
        // The cache gets what is left when all this is there.
        let store = ours(rows::Store::open(hash, folder, me, ours(cache_mib(later))?))?;
        Ok(Self { mesh, inner: RefCell::new(Inner { store, agreed: false, here, there, there_14 }) })
    }
}

impl Store for Disk {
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
        let On { kernels, stream, .. } = on;
        let Inner { store, agreed, here, there, there_14 } = &mut *self.inner.borrow_mut();
        let mut places = Here { places: here, stream };
        let found = ours(self.mesh.borrow_mut().hosts(|hosts| {
            if !*agreed {
                store.agree(hosts)?;
                *agreed = true;
            }
            store.fetch(hosts, late, fours, &mut places)
        }))?;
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
