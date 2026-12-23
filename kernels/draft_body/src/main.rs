//! The body of the drafter.
//!
//! This program only builds the kernels. `tests/ptx/draft_body.py` compares them with those of ds41-fast.

#[macro_use]
mod parts;
mod adapter;
mod attention;
mod choice;
mod eagle;
mod experts;
mod extras;
mod forks;
mod keys;
mod logits;
mod network;
mod picks;
mod products;
mod ring;
mod routing;
mod rows;
mod scores;
mod setup;
mod streams;
mod taps;
mod three;

fn main() {}
