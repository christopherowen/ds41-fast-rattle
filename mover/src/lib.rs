//! The mover: the process of each rank that holds the GPU's memory, launches the kernels in the right order, moves
//! bytes, and answers. It decides nothing. `README.md` says how its parts fit together.

pub mod device;
pub mod error;
pub mod kernels;
pub mod memory;
pub mod model;
pub mod order;
pub mod orders;
pub mod pack;
pub mod pages;
pub mod pipe;
mod sha256;
pub mod weights;
pub mod words;
pub mod work;
