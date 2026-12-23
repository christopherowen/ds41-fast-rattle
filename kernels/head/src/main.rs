//! The choice of a token.
//!
//! This program only builds the kernels. `tests/ptx/head.py` compares them with those of ds41-fast.

#[macro_use]
mod device;
#[macro_use]
mod bounds;
mod blocks;
mod certify;
mod chance;
mod drafted;
mod exact;
mod int8;
mod interval;
mod likely;
mod nibble;
mod older;
mod packed;
mod tap;
mod verdict;

fn main() {}
