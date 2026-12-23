//! The ring between the ranks.
//!
//! - `link` has the copies and sums for the mapped buffers of the links, which the engine uses without the ring.
//! - `send` has the kernels that put data into a send buffer of the ring and tell the CPU.
//! - `wait` has those that wait for the data of the other ranks, and `arrive` what they share.
//! - `receive` has those that read them, and `waves` those for the sums that go over the ring in waves.
//! - `swap` has the all-to-all, where each rank has something else for each other.
//! - `marks` notes when things happened.
//! - `shards` puts the ranks' parts of a gathered matrix next to each other.
//! - `span` has the checked views of memory that the others use, and `state` the ring's control block.
//!
//! This program only builds the kernels. `tests/ptx/ring.py` compares them with those of ds41-fast.

#[macro_use]
mod span;
mod arrive;
mod link;
mod marks;
mod receive;
mod send;
mod shards;
mod state;
mod swap;
mod wait;
mod waves;

fn main() {}
