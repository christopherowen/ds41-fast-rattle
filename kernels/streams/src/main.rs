//! The model's four streams, the embedding, and the vision encoder.
//!
//! This program only builds the kernels. `tests/ptx/streams.py` compares them with those of ds41-fast.

mod ahead;
// What ring's kernels do to wait. It calls `ring` by the name that it has there.
#[allow(dead_code)]
#[path = "../../ring/src/arrive.rs"]
mod arrive;
mod bringup;
// Its macros name some values that only the kernels with several buffers use.
#[allow(unused_variables, unused_mut, unused_assignments)]
mod dense;
mod early;
mod ends;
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
#[allow(unused_variables, unused_mut, unused_assignments)]
mod shared;
mod single;
#[allow(dead_code, unused_macros, unused_imports)]
#[path = "../../ring/src/span.rs"]
mod span;
mod tall;
mod tools;
mod vision;
mod wire;

use ring as state;

fn main() {}
