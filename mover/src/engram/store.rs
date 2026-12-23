//! What the mover needs of the Engram's store: the rows themselves. Each rank has a part of them on its disk, so the
//! ranks fetch them together. `EngramRuntimeProvider` and the balanced, compact path of `ExternalEngramStore` of
//! `src/engine/07_engram_store.cuh`, and `include/ds41_engram_*.hpp`.

use super::LOOKED;
use super::fours::{BLOCK, Four};
use super::rows::Lookup;
use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::{Error, Result};
use crate::memory::{Pinned, Write};
use mover_ring::mesh::Mesh;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// All ranks make the same calls in the same order, since the ranks answer each other in them. An error ends the mover,
/// because the other ranks go on without knowing of it.
pub trait Store {
    /// These rows are looked up soon, in layers 1 and 14. It returns at once, and nobody hears of a row that isn't
    /// there before it is fetched. `engram_c1_prefetch` and what the engine reads ahead of a chunk.
    fn ahead(&self, fours: &[Four]) -> Result<()>;

    /// A prompt's pass begins, and fetches these rows in blocks, first those of layer 1 and then those of layer 14. If
    /// it runs in two halves, the first one has `first` rows. If `beside`, the ranks may exchange rows before they are
    /// fetched, since the pass asks nothing else of the links between the hosts until then. The pass may stop between
    /// two layers, and passes of slots that write then fetch theirs. `start_prefetch` and `arm_async_prefill_roce`.
    fn begin(&self, fours: &[Four], first: Option<usize>, beside: bool) -> Result<()>;

    /// Waits for the rows of a layer, and has `on` write them to `to`: 6144 numbers for each. `fetch_rows`.
    fn fetch(&self, on: &Stream, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()>;

    /// The prompt's pass has ended. `finish_prefetch`.
    fn end(&self) -> Result<()>;
}

/// Four balanced v2 shards per layer, with no speculative reads. Each fetch stands alone, so a decode pass can
/// come between two blocks of a prompt. `mesh` is shared with the rank's other collectives.
pub struct Packed {
    mesh: Rc<RefCell<Mesh>>,
    state: RefCell<State>,
}

struct State {
    lookup: Lookup,
    here: Pinned<u16>,
    copied: Event,
    in_use: bool,
}

impl Packed {
    /// All ranks call this together: they compare the hash of the metadata before using their shards.
    pub fn open(device: &Device, mesh: Rc<RefCell<Mesh>>, dir: &Path) -> Result<Self> {
        let lookup = mesh.borrow_mut().hosts(|hosts| Lookup::open(dir, hosts)).map_err(|e| Error(e.0))?;
        let here = device.pinned("h_engram_rows", BLOCK * LOOKED)?;
        let copied = device.event("ev_engram_copied")?;
        Ok(Self { mesh, state: RefCell::new(State { lookup, here, copied, in_use: false }) })
    }
}

impl Store for Packed {
    fn ahead(&self, _: &[Four]) -> Result<()> {
        Ok(())
    }

    fn begin(&self, _: &[Four], _: Option<usize>, _: bool) -> Result<()> {
        Ok(())
    }

    fn fetch(&self, on: &Stream, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()> {
        check!(fours.len() <= BLOCK && to.len() == fours.len() * LOOKED, "wrong Engram block size");
        let State { lookup, here, copied, in_use } = &mut *self.state.borrow_mut();
        // The previous copy may have been on the other stream. Wait only for that copy, not for its consumers.
        if *in_use {
            on.device().reach(copied)?;
        }
        {
            let mut values = here.values_mut(..to.len())?;
            self.mesh
                .borrow_mut()
                .hosts(|hosts| lookup.read(hosts, layer, fours, &mut values))
                .map_err(|e| Error(e.0))?;
        }
        on.put_into(to, here)?;
        on.record(copied)?;
        *in_use = true;
        Ok(())
    }

    fn end(&self) -> Result<()> {
        Ok(())
    }
}

/// For a mover without a store.
pub struct Missing;

fn missing<T>() -> Result<T> {
    Err(Error::new("the Engram's store isn't ported yet"))
}

impl Store for Missing {
    fn ahead(&self, _: &[Four]) -> Result<()> {
        missing()
    }

    fn begin(&self, _: &[Four], _: Option<usize>, _: bool) -> Result<()> {
        missing()
    }

    fn fetch(&self, _: &Stream, _: usize, _: &[Four], _: &mut Write<'_, u16>) -> Result<()> {
        missing()
    }

    fn end(&self) -> Result<()> {
        missing()
    }
}
