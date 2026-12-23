//! What moves a prefill between the ranks.
//!
//! This program only builds the kernels. `tests/ptx/prefill.py` compares them with those of ds41-fast.

mod cyclic;
mod dense;
mod encode;
mod prim;
mod routes;
mod state;

/// The same number, about which Lean then knows nothing. It gives up on a check whose terms get too long, so an index that
/// is checked and not proved goes through this.
#[inline(always)]
pub fn unknown(it: u32) -> u32 {
    it.rotate_left(0)
}

fn main() {}
