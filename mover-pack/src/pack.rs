//! The mover's pack, but for one thing that the mover refuses and that mustn't hide the rest.
//!
//! The mover wants the first row of the compressor's three gates, and ds41-fast's converter writes all 512. So it stops
//! at the first gate of each real pack. Here the gate is noted, and its first row taken. This file goes as soon as the
//! mover takes all rows.

use crate::device::Device;
use crate::error::Result;
use crate::file;
pub use crate::file::{Kind, row_starts, rows};
use crate::memory::{Fixed, Plain};
use crate::model::{HEAD_WIDTH, HIDDEN};
use std::cell::RefCell;
use std::path::Path;

pub struct Pack {
    file: file::Pack,
    pub rank: usize,
    pub ranks: usize,
    /// Why the mover stops at each gate.
    gates: RefCell<Vec<String>>,
}

impl Pack {
    pub fn load(device: &Device, path: &Path, check: bool) -> Result<Self> {
        let file = file::Pack::load(device, path, check)?;
        Ok(Self { rank: file.rank, ranks: file.ranks, file, gates: RefCell::default() })
    }

    pub fn device(&self) -> &Device {
        self.file.device()
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.has(name)
    }

    pub fn tensor<T: Plain>(&self, name: &str, kind: Kind, shape: &[usize]) -> Result<Fixed<T>> {
        let wanted = self.file.tensor(name, kind, shape);
        if let Err(why) = &wanted
            && name.ends_with(".attn.compressor.wgate.weight")
            && shape == [1, HIDDEN]
            && let Ok(all) = self.file.tensor::<T>(name, kind, &[HEAD_WIDTH, HIDDEN])
        {
            self.gates.borrow_mut().push(format!("{}, and the mover wants {shape:?}", why.0));
            return all.part(name, 0..HIDDEN * size_of::<T>());
        }
        wanted
    }

    pub fn scales(&self, name: &str, shape: [usize; 2]) -> Result<(Fixed<u8>, bool)> {
        self.file.scales(name, shape)
    }

    pub fn gates(&self) -> Vec<String> {
        self.gates.borrow().clone()
    }
}
