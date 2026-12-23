//! The dense layers and the mixture of experts.
//!
//! This program only builds the kernels. `tests/ptx/moe.py` compares them with those of ds41-fast.

// The last turn of an unrolled loop sets what nobody reads.
#![allow(unused_assignments)]

mod beside;
mod burst;
mod certified;
mod coded;
mod decode;
mod engine;
mod experts;
mod linear;
mod mapped;
mod packed;
mod prefill;
mod router;
mod shared;
// The ring's own view of its control block and state.
#[allow(dead_code)]
#[path = "../../ring/src/state.rs"]
mod ring;
#[allow(dead_code, unused_macros)]
#[path = "../../ring/src/span.rs"]
mod span;
mod tools;
mod wire;

fn main() {}
