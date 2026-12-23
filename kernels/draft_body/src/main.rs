//! The body of the drafter.
//!
//! This program only builds the kernels. `tests/ptx/draft_body.py` compares them with those of ds41-fast.

#[macro_use]
mod parts;
mod adapter;
mod attention;
mod extras;
mod forks;
mod logits;
mod routing;
mod rows;
mod keys;
mod taps;

fn main() {}
