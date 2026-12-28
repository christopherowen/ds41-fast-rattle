//! The kinds of the memory pages: how they are found, and who gets which page. No CUDA is in here. `mover/src/kinds.rs`
//! has the calls.

#![forbid(unsafe_code)]

pub mod rules;
pub mod sorter;
pub mod speed;
