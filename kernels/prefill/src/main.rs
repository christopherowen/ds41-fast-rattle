//! What moves a prefill between the ranks.
//!
//! This program only builds the kernels. `tests/ptx/prefill.py` compares them with those of ds41-fast.

#[macro_use]
#[path = "../../ring/src/span.rs"]
#[allow(dead_code)]
mod span;
#[path = "../../ring/src/state.rs"]
#[allow(dead_code)]
mod ring;

mod bands;
mod chunks;
mod coded;
mod codes;
mod copied;
mod cyclic;
mod dense;
mod down;
mod encode;
mod experts;
mod halves;
mod lost;
mod mapped;
mod pipe;
mod prim;
mod router;
mod routes;
mod slices;
mod slots;
mod state;
mod window;

/// The same number, about which Lean then knows nothing. It gives up on a check whose terms get too long, so an index
/// that is checked and not proved goes through this.
#[inline(always)]
pub fn unknown(it: u32) -> u32 {
    it.rotate_left(0)
}

fn main() {}
