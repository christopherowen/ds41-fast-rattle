//! The ring between the ranks.
//!
//! - `link` has the copies and sums for the mapped buffers of the links, which the engine uses without the ring.
//! - `send` has the kernels that put data into a send buffer of the ring and tell the CPU.
//! - `wait` has those that wait for the data of the other ranks.
//! - `shards` puts the ranks' parts of a gathered matrix next to each other.
//! - `span` has the checked views of memory that the others use, and `state` the ring's control block.
//!
//! This program only builds the kernels. `tests/ptx/ring.py` compares them with those of ds41-fast.

#[macro_use]
mod span;
mod link;
mod send;
mod shards;
mod state;
mod wait;

fn main() {}
