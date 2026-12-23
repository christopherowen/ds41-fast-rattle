//! Checked views of memory. The kernels here copy most of their data 16 bytes at a time, between buffers whose elements
//! are floats, bf16 or bytes.

use core::cell::UnsafeCell;
use cuda_device::{DisjointSlice, SpaceLayout, ptx_asm, thread};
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

    /// All but the first elements.
    #[inline(always)]
    pub fn from(self, first: usize) -> Self {
        assert!(first <= self.len);
        // SAFETY: the pointer stays within the slice, or at its end.
        Self { at: unsafe { self.at.add(first) }, len: self.len - first }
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

/// One of four. Unlike an index it keeps the four in registers: an array that a thread indexes is in its local memory.
#[inline(always)]
pub fn pick<T: Copy>(from: &[T; 4], which: usize) -> T {
    match which {
        0 => from[0],
        1 => from[1],
        2 => from[2],
        _ => from[3],
    }
}

/// Elements that kernels load from memory the network card writes, where a cache may have what was there before.
pub trait Loaded: Copy {
    /// Loads one with `ld.global.cv`, as `__ldcv` does: from memory, and not from a cache.
    /// # Safety
    /// The address must be aligned and belong to a buffer.
    unsafe fn fresh(from: *const Self) -> Self;
}

impl Loaded for Quad {
    #[inline(always)]
    unsafe fn fresh(from: *const Self) -> Self {
        let (a, b, c, d): (u32, u32, u32, u32);
        unsafe {
            ptx_asm!("ld.global.cv.v4.b32 {%0, %1, %2, %3}, [%4];", out("=r") a, out("=r") b, out("=r") c, out("=r") d,
                in("l") from, clobber("memory"))
        }
        Quad(a, b, c, d)
    }
}

impl Loaded for u32 {
    #[inline(always)]
    unsafe fn fresh(from: *const Self) -> Self {
        let it: u32;
        unsafe { ptx_asm!("ld.global.cv.b32 %0, [%1];", out("=r") it, in("l") from, clobber("memory")) }
        it
    }
}

impl Loaded for u16 {
    #[inline(always)]
    unsafe fn fresh(from: *const Self) -> Self {
        let it: u32;
        unsafe { ptx_asm!("ld.global.cv.u16 %0, [%1];", out("=r") it, in("l") from, clobber("memory")) }
        it as u16
    }
}

impl Loaded for u8 {
    #[inline(always)]
    unsafe fn fresh(from: *const Self) -> Self {
        let it: u32;
        unsafe { ptx_asm!("ld.global.cv.u8 %0, [%1];", out("=r") it, in("l") from, clobber("memory")) }
        it as u8
    }
}

impl<T: Loaded> Span<T> {
    /// Reads one from memory, not from a cache.
    #[inline(always)]
    pub fn fresh(self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: the element is in the slice that the view comes from.
        unsafe { T::fresh(self.at.add(i)) }
    }
}

impl Span<Quad> {
    /// Reads one past the first-level cache, with `ld.global.cg`.
    #[inline(always)]
    pub fn past(self, i: usize) -> Quad {
        assert!(i < self.len);
        let (a, b, c, d): (u32, u32, u32, u32);
        // SAFETY: as above.
        unsafe {
            ptx_asm!("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];", out("=r") a, out("=r") b, out("=r") c, out("=r") d,
                in("l") self.at.add(i))
        }
        Quad(a, b, c, d)
    }
}

impl Span<f32> {
    /// Reads one past the first-level cache, as `__ldcg` does. Only the kernels of `kernels/streams` need it.
    #[allow(dead_code)]
    #[inline(always)]
    pub fn past(self, i: usize) -> f32 {
        assert!(i < self.len);
        let it: f32;
        // SAFETY: as above.
        unsafe { ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") it, in("l") self.at.add(i), clobber("memory")) }
        it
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
    pub fn of<Space: SpaceLayout>(to: &mut DisjointSlice<T, Space>) -> Self {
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

    /// How many elements there are.
    #[inline(always)]
    pub fn len(self) -> usize {
        self.len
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
            ptx_asm!("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};", in("l") to, in("r") it.0, in("r") it.1,
                in("r") it.2, in("r") it.3, clobber("memory"))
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

/// Runs the body for each number of a range that is this thread's. The threads of the grid's first dimension take
/// turns.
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

/// Runs a load for eight numbers, and then a store for each of what was loaded, where the number is less than `$n`. The
/// blocks take turns with 2048 numbers each. The threads of a block have neighbouring ones.
macro_rules! copy_eight {
    ($n:expr, $i:ident => $load:expr, $it:ident => $store:expr) => {{
        let (n, me) = ($n, cuda_device::thread::threadIdx_x() as usize);
        let threads = cuda_device::thread::blockDim_x() as usize;
        let unit = 8 * threads;
        let mut base = cuda_device::thread::blockIdx_x() as usize * unit;
        while base < n {
            let mut held = [ds41_common::NOTHING; 8];
            $crate::span::copy_eight!(@each [0 1 2 3 4 5 6 7] J => {
                let $i = base + J * threads + me;
                if $i < n { held[J] = $load }
            });
            $crate::span::copy_eight!(@each [0 1 2 3 4 5 6 7] J => {
                let $i = base + J * threads + me;
                if $i < n { let $it = held[J]; $store }
            });
            base += cuda_device::thread::gridDim_x() as usize * unit;
        }
    }};
    (@each [$($k:literal)*] $j:ident => $body:block) => { $({ const $j: usize = $k; $body })* };
}
pub(crate) use copy_eight;
