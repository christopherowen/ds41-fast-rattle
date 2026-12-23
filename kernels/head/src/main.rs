//! The choice of a token.
//!
//! This program only builds the kernels. `tests/ptx/head.py` compares them with those of ds41-fast.

#[macro_use]
mod device;
#[macro_use]
mod bounds;
mod certify;
mod exact;
mod packed;
mod tap;

fn main() {}
