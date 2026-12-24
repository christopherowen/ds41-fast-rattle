//! The Engram's store, but for what needs a GPU. `README.md` says what comes from where, and what was left out.

pub use mover_common::{check, error, memory};

pub mod clock;
pub mod files;
pub mod layer;
pub mod rules;
pub mod store;

// The mover has this for its packs. It can't be taken from there, since the mover uses this crate.
#[allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]
#[path = "../../mover/src/sha256.rs"]
mod sha256;
