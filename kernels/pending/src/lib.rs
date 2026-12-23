//! Kernels that the mover launches and that aren't ported yet. Each has the signature and the contract that the port is
//! going to have, and does nothing but stop the GPU. So the mover's order of work can be written and compared with that
//! of ds41-fast before its kernels are there.
//!
//! Whoever ports one deletes it here, and the mover's launch then names the crate that has it. There is a file for each
//! part of the mover, so that several people can add to them at once.

use cuda_device::{cuda_module, kernel};

/// While no stand-in is left. A crate without a kernel has no image that could be loaded.
#[cuda_module]
pub mod none {
    use super::*;

    #[kernel]
    pub fn stand_in() {
        panic!();
    }
}

ds41_common::programs! {
    none = none,
}
