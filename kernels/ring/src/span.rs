//! Checked views of memory. The kernels here copy most of their data 16 bytes at a time, between buffers whose elements
//! are floats, bf16 or bytes.

use core::cell::UnsafeCell;
use cuda_device::{DisjointSlice, ptx_asm, thread};
use ds41_common::Quad;

/// A word that other kernels, the CPU or the network card write, though not while a kernel reads it. What makes sure of
/// that is a barrier, a flag or the order of the kernels, which `tests/ptx` and `tests/litmus` check.
#[repr(transparent)]
pub struct Word<T>(UnsafeCell<T>);

// SAFETY: see above.
unsafe impl<T> Sync for Word<T> {}

impl<T: Copy> Word<T> {
    /// Reads it.
    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: nobody writes it meanwhile.
        unsafe { *self.0.get() }
    }

    /// Writes it.
    #[inline(always)]
    pub fn set(&self, value: T) {
        // SAFETY: nobody reads or writes it meanwhile.
        unsafe { *self.0.get() = value }
    }
}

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

    /// Memory that others write too.
    #[inline(always)]
    pub fn shared(it: &[Word<T>]) -> Self {
        Self { at: it.as_ptr().cast_mut().cast(), len: it.len() }
    }

    /// All but the first elements.
    #[inline(always)]
    pub fn from(self, first: usize) -> Self {
        assert!(first <= self.len);
        // SAFETY: the pointer stays within the slice, or at its end.
        Self { at: unsafe { self.at.add(first) }, len: self.len - first }
    }

    /// The same memory, to read.
    #[inline(always)]
    pub fn read(self) -> Span<T> {
        Span { at: self.at, len: self.len }
    }
}

/// Elements that go to memory with `st.global.cg`, as `__stcg` stores them.
pub trait Stored: Copy {
    /// # Safety
    /// The address must be aligned, and no other thread may use it.
    unsafe fn store(to: *mut Self, value: Self);
}

impl Stored for Quad {
    #[inline(always)]
    unsafe fn store(to: *mut Self, it: Self) {
        unsafe {
            ptx_asm!("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};", in("l") to, in("r") it.0, in("r") it.1, in("r") it.2,
                in("r") it.3, clobber("memory"))
        }
    }
}

impl Stored for u32 {
    #[inline(always)]
    unsafe fn store(to: *mut Self, it: Self) {
        unsafe { ptx_asm!("st.global.cg.b32 [%0], %1;", in("l") to, in("r") it, clobber("memory")) }
    }
}

impl Stored for u64 {
    #[inline(always)]
    unsafe fn store(to: *mut Self, it: Self) {
        unsafe { ptx_asm!("st.global.cg.b64 [%0], %1;", in("l") to, in("l") it, clobber("memory")) }
    }
}

impl Stored for u16 {
    #[inline(always)]
    unsafe fn store(to: *mut Self, it: Self) {
        unsafe { ptx_asm!("st.global.cg.b16 [%0], %1;", in("l") to, in("r") it as u32, clobber("memory")) }
    }
}

impl Stored for u8 {
    #[inline(always)]
    unsafe fn store(to: *mut Self, it: Self) {
        unsafe { ptx_asm!("st.global.cg.b8 [%0], %1;", in("l") to, in("r") it as u32, clobber("memory")) }
    }
}

impl<T: Stored> Sink<T> {
    /// Writes one, past the first-level cache.
    #[inline(always)]
    pub fn store(self, i: usize, value: T) {
        assert!(i < self.len);
        // SAFETY: the element is in the slice that the view comes from.
        unsafe { T::store(self.at.add(i), value) }
    }

    /// Copies the elements that are this thread's of `stride`, which take turns.
    #[inline(always)]
    pub fn copy(self, from: Span<T>, first: usize, count: usize, stride: usize) {
        let mut i = first;
        while i < count {
            self.store(i, from.get(i));
            i += stride;
        }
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
