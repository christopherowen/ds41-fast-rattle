//! What stands for the GPU. It has no streams that run beside this program: whatever is asked of it has been done when
//! the call returns.

use crate::error::{During, Result};
use crate::memory::{Buffer, Bytes, Fixed, Place, Plain, Seen, Table};
use std::cell::RefCell;
use std::fs::File;
use std::ops::RangeBounds;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Where the header of a pack says where the first tensor is.
const FIRST: u64 = 40;

#[derive(Clone)]
pub struct Device {
    pack: Rc<PathBuf>,
}

impl Device {
    /// A device for one pack.
    pub fn new(pack: &Path) -> Self {
        Self { pack: Rc::new(pack.into()) }
    }

    /// The allocation `pack` is the file, whose header has been checked by then.
    pub fn unwritten<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Buffer<T>> {
        let name = name.into();
        let bytes = if name == "pack" {
            let (file, mut first) = (File::open(&*self.pack).during("open")?, [0; 8]);
            file.read_exact_at(&mut first, FIRST).during("read the header")?;
            Bytes::File(file, u64::from_le_bytes(first))
        } else {
            Bytes::Here(RefCell::default())
        };
        Ok(Buffer::new(bytes, name, len))
    }

    pub fn zeros<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Buffer<T>> {
        self.unwritten(name, len)
    }

    pub fn fixed<T: Plain>(&self, name: &str, values: &[T]) -> Result<Fixed<T>> {
        let mut to = self.unwritten(name, values.len())?;
        self.put_now(&mut to, 0, values)?;
        to.fix()
    }

    pub fn table<T: Plain>(&self, _name: &str, places: &[Place<T>]) -> Result<Table<T>> {
        Ok(Table(places.to_vec()))
    }

    pub fn fill_now<T: Plain>(&self, to: &mut Buffer<T>, range: impl RangeBounds<usize>, byte: u8) -> Result<()> {
        let to = to.seen(range)?.of::<u8>()?;
        let bytes = vec![byte; to.get()?.len()];
        to.put(&bytes)
    }

    pub fn put_now<T: Plain>(&self, to: &mut Buffer<T>, from: usize, values: &[T]) -> Result<()> {
        to.seen(from..from + values.len())?.put(values)
    }

    pub fn get_now<T: Plain>(&self, from: &Buffer<T>, range: impl RangeBounds<usize>) -> Result<Vec<T>> {
        from.seen(range)?.get()
    }

    pub fn settle(&self) -> Result<()> {
        Ok(())
    }

    pub fn default_stream(&self) -> Stream {
        Stream
    }
}

pub struct Stream;

impl Stream {
    pub fn read<T: Plain>(&self, from: &Buffer<T>, range: impl RangeBounds<usize>) -> Result<Box<Seen<T>>> {
        from.seen(range)
    }

    pub fn write<T: Plain>(&self, to: &mut Buffer<T>, range: impl RangeBounds<usize>) -> Result<Box<Seen<T>>> {
        to.seen(range)
    }

    pub fn nothing<T: Plain>(&self) -> Result<Box<Seen<T>>> {
        Buffer::new(Bytes::Here(RefCell::default()), "nothing".into(), 0).seen(..)
    }

    pub fn finish(&self) -> Result<()> {
        Ok(())
    }
}
