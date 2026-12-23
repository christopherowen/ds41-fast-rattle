//! The ring between the ranks.
//!
//! - `link` has the copies and sums for the mapped buffers of the links, which the engine uses without the ring.
//! - `shards` puts the ranks' parts of a gathered matrix next to each other.
//! - `span` has the checked views of memory that the others use.
//!
//! This program only builds the kernels. `tests/ptx/ring.py` compares them with those of ds41-fast.

#[macro_use]
mod span;
mod link;
mod shards;

fn main() {}
