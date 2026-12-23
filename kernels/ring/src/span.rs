//! Checked views of memory. The kernels here copy most of their data 16 bytes at a time, between buffers whose elements
//! are floats, bf16 or bytes.

use cuda_device::{DisjointSlice, thread};

/// A buffer to read, as elements of `T`. An index past the end stops the kernel, as it does with a slice.
#[derive(Clone, Copy)]
pub struct Span<T> {
    at: *const T,
    len: usize,
}

impl<T: Copy> Span<T> {
    /// All of a slice.
    #[inline(always)]
    pub fn of(from: &[T]) -> Self {
        Self { at: from.as_ptr(), len: from.len() }
    }

    /// The same memory as elements of another size, for which it must be aligned.
    #[inline(always)]
    pub fn cast<U>(self) -> Span<U> {
        assert!(self.at as usize % align_of::<U>() == 0);
        Span { at: self.at.cast(), len: self.len * size_of::<T>() / size_of::<U>() }
    }

    /// Whether the address is a multiple of `bytes`.
    #[inline(always)]
    pub fn aligned(self, bytes: usize) -> bool {
        self.at as usize % bytes == 0
    }

    /// How many elements there are.
    #[inline(always)]
    pub fn len(self) -> usize {
        self.len
    }

    /// Reads one.
    #[inline(always)]
    pub fn get(self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: the element is in the slice that the view comes from.
        unsafe { *self.at.add(i) }
    }
}

/// A buffer to write, as elements of `T`. That no two threads write the same one is what `tests/ptx` checks.
#[derive(Clone, Copy)]
pub struct Sink<T> {
    at: *mut T,
    len: usize,
}

impl<T: Copy> Sink<T> {
    /// All of an output.
    #[inline(always)]
    pub fn of(to: &mut DisjointSlice<T>) -> Self {
        Self { at: to.as_mut_ptr(), len: to.len() }
    }

    /// The same memory as elements of another size, for which it must be aligned.
    #[inline(always)]
    pub fn cast<U>(self) -> Sink<U> {
        assert!(self.at as usize % align_of::<U>() == 0);
        Sink { at: self.at.cast(), len: self.len * size_of::<T>() / size_of::<U>() }
    }

    /// Whether the address is a multiple of `bytes`.
    #[inline(always)]
    pub fn aligned(self, bytes: usize) -> bool {
        self.at as usize % bytes == 0
    }

    /// Reads one that no other thread writes.
    #[inline(always)]
    pub fn get(self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: the element is in the slice that the view comes from.
        unsafe { *self.at.add(i) }
    }

    /// Writes one.
    #[inline(always)]
    pub fn put(self, i: usize, value: T) {
        assert!(i < self.len);
        // SAFETY: as above.
        unsafe { *self.at.add(i) = value }
    }
}

/// The number of this thread in the grid's first dimension.
#[inline(always)]
pub fn first() -> usize {
    (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize
}

/// How many threads the grid's first dimension has.
#[inline(always)]
pub fn stride() -> usize {
    (thread::gridDim_x() * thread::blockDim_x()) as usize
}

/// Runs the body for each number of a range that is this thread's. The threads of the grid's first dimension take turns.
macro_rules! deal {
    ($i:ident in $from:expr, $to:expr => $body:block) => {{
        let mut $i = $from + $crate::span::first();
        let end = $to;
        let stride = $crate::span::stride();
        while $i < end {
            $body
            $i += stride;
        }
    }};
}
