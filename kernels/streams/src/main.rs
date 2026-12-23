//! The model's four streams, the embedding, and the vision encoder.
//!
//! This program only builds the kernels. `tests/ptx/streams.py` compares them with those of ds41-fast.

mod glp;
mod next;
mod project;
mod rows;
mod single;
mod tall;
mod tools;
mod vision;

fn main() {}
