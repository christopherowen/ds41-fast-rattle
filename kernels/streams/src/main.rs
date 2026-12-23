//! The model's four streams, the embedding, and the vision encoder.
//!
//! This program only builds the kernels. `tests/ptx/streams.py` compares them with those of ds41-fast.

mod dense;
mod early;
mod engram;
mod glp;
mod next;
mod normed;
mod project;
// The ring's own view of its control block and state.
#[allow(dead_code)]
#[path = "../../ring/src/state.rs"]
mod ring;
mod routes;
mod rows;
mod shared;
mod single;
#[allow(dead_code, unused_macros, unused_imports)]
#[path = "../../ring/src/span.rs"]
mod span;
mod tall;
mod tools;
mod vision;
mod wire;

fn main() {}
