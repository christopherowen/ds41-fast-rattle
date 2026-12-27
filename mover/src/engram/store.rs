//! What the mover needs of the Engram's store: the rows themselves. Each rank has a part of them on its disk, so the
//! ranks fetch them together. This is `EngramRuntimeProvider`. `disk.rs` has the one that reads tables.

use super::fours::Four;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::Write;

/// All ranks make the same calls in the same order, since the ranks answer each other in them. An error ends the mover,
/// because the other ranks go on without knowing of it.
pub trait Store {
    /// Whether this store is backed by live Engram tables (`false` for `Missing`, e.g. `--no-engram`).
    fn present(&self) -> bool {
        true
    }

    /// All else has its memory, so rows that come more than once may stay in what is left. `later` MiB of that are
    /// still going to be taken. This comes once, before all other calls. `init_hot_cache`.
    fn keep(&self, later: u64) -> Result<()>;

    /// All ranks are ready. They compare their tables, so that wrong ones are found before the first pass.
    /// `config_digest_u64`.
    fn agree(&self) -> Result<()>;

    /// These rows are looked up soon, in layers 1 and 14. It returns at once, and nobody hears of a row that isn't
    /// there before it is fetched. `engram_c1_prefetch` and what the engine reads ahead of a chunk.
    fn ahead(&self, fours: &[Four]) -> Result<()>;

    /// A prompt's pass begins, and fetches these rows in blocks, first those of layer 1 and then those of layer 14. If
    /// it runs in two halves, the first one has `first` rows. If `beside`, the ranks may exchange rows before they are
    /// fetched, since the pass asks nothing else of the links between the hosts until then. The pass may stop between
    /// two layers, and passes of slots that write then fetch theirs. `start_prefetch` and `arm_async_prefill_roce`.
    fn begin(&self, fours: &[Four], first: Option<usize>, beside: bool) -> Result<()>;

    /// Waits for the rows of a layer, and has the stream of `on` write them to `to`: 6144 numbers for each.
    /// `fetch_rows`.
    fn fetch(&self, on: On<'_>, layer: usize, fours: &[Four], to: &mut Write<'_, u16>) -> Result<()>;

    /// The prompt's pass has ended. `finish_prefetch`.
    fn end(&self) -> Result<()>;
}

/// For a mover without a store.
pub struct Missing;

fn missing<T>() -> Result<T> {
    Err(Error::new("this mover has no tables of the Engram"))
}

impl Store for Missing {
    fn present(&self) -> bool {
        false
    }

    fn keep(&self, _: u64) -> Result<()> {
        Ok(())
    }

    fn agree(&self) -> Result<()> {
        Ok(())
    }

    fn ahead(&self, _: &[Four]) -> Result<()> {
        missing()
    }

    fn begin(&self, _: &[Four], _: Option<usize>, _: bool) -> Result<()> {
        missing()
    }

    fn fetch(&self, _: On<'_>, _: usize, _: &[Four], _: &mut Write<'_, u16>) -> Result<()> {
        missing()
    }

    fn end(&self) -> Result<()> {
        missing()
    }
}
