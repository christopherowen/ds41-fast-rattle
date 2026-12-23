//! Attention, its index and its caches.
//!
//! This program only builds the kernels. `tests/ptx/attention.py` compares them with those of ds41-fast.

mod bounded_keys;
mod caches;
mod flash;
mod flash_tiles;
mod key_scores;
mod norms;
mod prim;
mod projections;
mod search_keys;
mod top_keys;
mod verify;
mod wide_keys;

fn main() {}
