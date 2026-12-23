//! What the mover needs of the Engram's store: the rows themselves. Each rank has a part of them on its disk, so the
//! ranks fetch them together. This is `EngramRuntimeProvider`. What is behind it isn't ported: `ExternalEngramStore` of
//! `src/engine/07_engram_store.cuh`, and `include/ds41_engram_*.hpp`.

use super::fours::Four;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::Write;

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
