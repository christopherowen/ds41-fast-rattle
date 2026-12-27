//! Whether the mover can start with a pack. It reads the pack as the mover does when it starts, but into this program,
//! and needs neither a GPU nor its driver.
//!
//! The sources that judge are the mover's own: `pack`, `weights` and `packed` are its files, as they are. What they ask
//! of the GPU they get from `device`, `kernels` and `memory` here. `matrices` has the list of what is packed, and the
//! limits. Those stand between launches in the mover, so they are written down again, and this doesn't compile once the
//! mover's lines read otherwise.

#![deny(unsafe_code)]

pub mod device;
pub mod error;
pub mod kernels;
pub mod matrices;
pub mod memory;

#[path = "../../mover/src/model.rs"]
#[allow(dead_code)]
mod model;
// It tells the system that the file needn't stay in memory.
#[path = "../../mover/src/pack.rs"]
#[allow(unsafe_code, dead_code)]
pub mod pack;
#[path = "../../mover/src/packed.rs"]
#[allow(dead_code)]
mod packed;
// On ARM64 it uses the processor's own instructions for SHA-256.
#[path = "../../mover/src/sha256.rs"]
#[allow(unsafe_code)]
mod sha256;
#[path = "../../mover/src/weights.rs"]
#[allow(dead_code)]
pub mod weights;

// The CPU-only pack checker keeps the complete tensor and its ordinary
// checked binding, even when the runtime opts into staging.
mod embed {
    use crate::{device::Device, error::Result, memory::Fixed, pack::{ExpertFile, Pack}};

    pub type Embedding = Fixed<u16>;

    pub(crate) fn paged_pack(
        device: &Device, file: ExpertFile, _ranks: usize,
    ) -> Result<(Pack, ExpertFile, Option<Embedding>)> {
        let (pack, file) = Pack::resident_from(device, file)?;
        Ok((pack, file, None))
    }
}

mod long {
    pub mod experts {
        /// From so many rows on, prompts need coded scales of the experts. `matrices` compares it with the mover's.
        pub const PIPED: usize = 14336;
    }
}

/// Vision encoder constants referenced by `mover/src/weights.rs`.
mod pictures {
    pub const PATCH: usize = 588;
    pub mod encoder {
        pub const WIDTH: usize = 1024;
        pub const INNER: usize = 2816;
        pub const TILED: usize = 3 * 3 * WIDTH;
    }
}

/// The GPU's copies into shared memory need descriptions of the experts' matrices. Nothing here copies any.
mod tiles {
    use crate::error::Result;

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    pub struct Tile {
        pub columns: u32,
        pub rows: u32,
        pub fetch: u32,
    }

    impl Tile {
        pub fn of(self, _address: u64, _rows: usize, _columns: usize) -> Result<[u64; 16]> {
            Ok([0; 16])
        }
    }
}
