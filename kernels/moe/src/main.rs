//! The dense layers and the mixture of experts.
//!
//! This program only builds the kernels. `tests/ptx/moe.py` compares them with those of ds41-fast.

mod coded;
mod experts;
mod linear;
mod router;
mod tools;

fn main() {}
