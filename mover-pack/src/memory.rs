//! What stands for the GPU's memory. The pack's bytes stay in its file and are read from there when somebody wants
//! them, so this takes little memory. All else is in this program, once it has been written.

use crate::check;
use crate::error::{During, Result};
use std::cell::RefCell;
use std::fs::File;
use std::marker::PhantomData;
use std::ops::{Bound, Deref, Range, RangeBounds};
use std::os::unix::fs::FileExt;
use std::rc::Rc;

/// Numbers that are stored as in the file, with the lowest byte first.
pub trait Plain: Copy + 'static {
    fn read(bytes: &[u8]) -> Self;
    fn write(self, to: &mut [u8]);
}

macro_rules! numbers {
    ($($number:ty)+) => {
        $(impl Plain for $number {
            fn read(bytes: &[u8]) -> Self {
                Self::from_le_bytes(std::array::from_fn(|at| bytes[at]))
            }

            fn write(self, to: &mut [u8]) {
                to.copy_from_slice(&self.to_le_bytes());
            }
        })+
    };
}
numbers!(u8 u16 u32 u64 u128 f32);

impl<T: Plain, const N: usize> Plain for [T; N] {
    fn read(bytes: &[u8]) -> Self {
        std::array::from_fn(|at| T::read(&bytes[at * size_of::<T>()..]))
    }

    fn write(self, to: &mut [u8]) {
        self.into_iter().zip(to.chunks_exact_mut(size_of::<T>())).for_each(|(number, to)| number.write(to));
    }
}

/// Where the bytes of an allocation are.
pub(crate) enum Bytes {
    /// In a file, from there on.
    File(File, u64),
    /// Here. What nobody has written yet is missing, and counts as zeros.
    Here(RefCell<Vec<u8>>),
}

/// Some elements in the memory of a buffer.
pub struct Seen<T> {
    bytes: Rc<Bytes>,
    start: usize,
    len: usize,
    kind: PhantomData<T>,
}

impl<T: Plain> Seen<T> {
    pub fn get(&self) -> Result<Vec<T>> {
        let mut bytes = vec![0; self.len * size_of::<T>()];
        match &*self.bytes {
            Bytes::File(file, first) => file.read_exact_at(&mut bytes, first + self.start as u64).during("read the pack")?,
            Bytes::Here(all) => {
                let all = all.borrow();
                let from = self.start.min(all.len())..(self.start + bytes.len()).min(all.len());
                bytes[..from.len()].copy_from_slice(&all[from]);
            }
        }
        Ok(bytes.chunks_exact(size_of::<T>()).map(T::read).collect())
    }

    /// Writes from the first element on. The pack's own bytes are in the file already.
    pub fn put(&self, values: &[T]) -> Result<()> {
        check!(values.len() <= self.len, "{} elements where {} have room", values.len(), self.len);
        if let Bytes::Here(all) = &*self.bytes {
            let (mut all, end) = (all.borrow_mut(), self.start + size_of_val(values));
            if all.len() < end {
                all.resize(end, 0);
            }
            let to = all[self.start..end].chunks_exact_mut(size_of::<T>());
            values.iter().zip(to).for_each(|(&value, to)| value.write(to));
        }
        Ok(())
    }

    pub fn of<U: Plain>(self: Box<Self>) -> Result<Box<Seen<U>>> {
        let bytes = self.len * size_of::<T>();
        check!(bytes.is_multiple_of(size_of::<U>()), "{bytes} bytes end inside of an element");
        Ok(Box::new(Seen { bytes: self.bytes, start: self.start, len: bytes / size_of::<U>(), kind: PhantomData }))
    }

    pub fn shared<U: Plain>(self: Box<Self>) -> Result<Box<Seen<U>>> {
        self.of()
    }
}

/// Elements that a kernel or this program may write.
pub struct Buffer<T> {
    bytes: Rc<Bytes>,
    name: String,
    /// In bytes, and in elements.
    start: usize,
    len: usize,
    kind: PhantomData<T>,
}

/// Elements that nobody writes any more.
pub struct Fixed<T>(Buffer<T>);

impl<T> Deref for Fixed<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Buffer<T> {
        &self.0
    }
}

impl<T: Plain> Buffer<T> {
    pub(crate) fn new(bytes: Bytes, name: String, len: usize) -> Self {
        Self { bytes: Rc::new(bytes), name, start: 0, len, kind: PhantomData }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Where it begins in its allocation. That stands for an address, which the GPU would give an allocation.
    pub fn address(&self) -> u64 {
        self.start as u64
    }

    pub fn fix(self) -> Result<Fixed<T>> {
        Ok(Fixed(self))
    }

    pub fn promise_fixed(self) -> Fixed<T> {
        Fixed(self)
    }

    pub(crate) fn seen(&self, range: impl RangeBounds<usize>) -> Result<Box<Seen<T>>> {
        let start = match range.start_bound() {
            Bound::Included(&at) => at,
            Bound::Excluded(&at) => at.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&at) => at.saturating_add(1),
            Bound::Excluded(&at) => at,
            Bound::Unbounded => self.len,
        };
        check!(start <= end && end <= self.len, "{start}..{end} of `{}`, which has {} elements", self.name, self.len);
        let (len, start) = (end - start, self.start + start * size_of::<T>());
        Ok(Box::new(Seen { bytes: Rc::clone(&self.bytes), start, len, kind: PhantomData }))
    }
}

impl<T: Plain> Fixed<T> {
    /// Some of its bytes, as other elements.
    pub fn part<U: Plain>(&self, name: &str, bytes: Range<usize>) -> Result<Fixed<U>> {
        let all = self.len * size_of::<T>();
        check!(bytes.start <= bytes.end && bytes.end <= all, "`{name}` isn't inside of `{}`", self.name);
        check!(bytes.len().is_multiple_of(size_of::<U>()), "`{name}` ends inside of an element");
        let start = self.start + bytes.start;
        check!(start.is_multiple_of(align_of::<U>()), "`{name}` isn't aligned for its elements");
        let (its, len) = (Rc::clone(&self.bytes), bytes.len() / size_of::<U>());
        Ok(Fixed(Buffer { bytes: its, name: name.into(), start, len, kind: PhantomData }))
    }

    /// Where it is, for the tables of the experts. Nobody reads what is there.
    pub fn place<U: Plain>(&self) -> Result<Place<U>> {
        Ok(Place { address: self.start as u64, len: self.len * size_of::<T>() / size_of::<U>(), kind: PhantomData })
    }
}

pub struct Place<T> {
    address: u64,
    len: usize,
    kind: PhantomData<T>,
}

impl<T> Clone for Place<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Place<T> {}

impl<T: Plain> Place<T> {
    pub fn nowhere() -> Self {
        Self { address: 0, len: 0, kind: PhantomData }
    }

    pub fn address(self) -> u64 {
        self.address
    }

    pub fn part(self, range: Range<usize>) -> Result<Self> {
        check!(range.start <= range.end && range.end <= self.len, "{range:?} of {} elements", self.len);
        let address = self.address + (range.start * size_of::<T>()) as u64;
        Ok(Self { address, len: range.len(), kind: PhantomData })
    }
}

/// The places of the experts' matrices.
pub struct Table<T>(pub Vec<Place<T>>);
