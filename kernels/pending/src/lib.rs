//! Kernels that the mover launches and that aren't ported yet. Each has the signature and the contract that the port is
//! going to have, and does nothing but stop the GPU. So the mover's order of work can be written and compared with that
//! of ds41-fast before its kernels are there.
//!
//! Whoever ports one deletes it here, and the mover's launch then names the crate that has it. There is a file for each
//! part of the mover, so that several people can add to them at once.

pub mod coded;
pub mod engram;
pub mod mixes;
pub mod moves;
pub mod weights;

ds41_common::programs! {
    weights = weights::kernels,
    mixes = mixes::kernels,
    mix_parts = mixes::parts,
    engram = engram::kernels,
    coded_few = coded::few,
    coded_tiles = coded::tiles,
    cyclic = moves::cyclic,
    move_rows = moves::move_rows,
}
