//! Memory of the GPU and pinned memory of the host, with types and lengths, and the copies between them.
//!
//! A `Buffer` belongs to one struct of the mover. For a launch a stream lends out parts of it: `stream.read(&buffer,
//! 0..n)` gives a `Read`, and `stream.write(&mut buffer, 0..n)` a `Write`. Both deref to cuda-core's `DeviceBuffer`,
//! which the kernels' launch methods take. Three things are checked on the way:
//!
//! - The part lies in the buffer.
//! - Rust's borrows keep a launch from getting the same part twice if it writes one of them.
//! - `Order` knows that no other stream can still be at the part.
//!
//! That is why the functions here are safe, though a launch returns long before the kernel ends. The tracking of
//! cuda-core isn't used: it records an event for each launch, and refuses a stream that has waited for another one.

use crate::check;
use crate::device::{Device, Named, Stream};
use crate::error::{During, Result};
use crate::order::{Held, Log};
use cuda_core::sys::{self, CUdeviceptr};
use cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY as OUT_OF_MEMORY;
use cuda_core::{CudaContext, DeviceAllocation, DeviceBuffer, DeviceCopy, DriverError, IntoResult, RawDeviceBuffer};
use cuda_device::atomic::SystemAtomicU32;
use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ops::{Bound, Deref, DerefMut, Range, RangeBounds};
use std::ptr::null_mut;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

mod workspace;
pub(crate) use workspace::WorkspaceLoans;
use mover_paging::ws_loan::tp2::LoanPlane;

/// Elements for which every pattern of bits is a value, and which have no gaps between their fields. So bytes from a
/// file or from another kernel can be read as them. bf16 is `u16` here, and fp8 `u8`, as in the kernels.
///
/// # Safety
/// Both have to be true of the type.
pub unsafe trait Plain: DeviceCopy + 'static {}

macro_rules! plain {
    ($($number:ty)+) => {
        // SAFETY: numbers have no gaps, and every pattern is one.
        $(unsafe impl Plain for $number {})+
    };
}
plain!(u8 u16 u32 u64 u128 i8 i32 i64 f32 f64);
// SAFETY: four words, with a size of 16.
unsafe impl Plain for ds41_common::Quad {}
// SAFETY: the same.
unsafe impl Plain for ds41_core::Quad {}
// SAFETY: 512 codes of one byte or half of one, and their scales, without a gap.
unsafe impl Plain for ds41_prefill::attention::Coded {}
// SAFETY: the same.
unsafe impl Plain for ds41_prefill::attention::Entry {}
// SAFETY: 32 heads with 128 codes and four scales each, all in words, with a size of 2176.
unsafe impl Plain for ds41_attention::top_keys::Query {}
// SAFETY: these are arrays of bytes, aligned as the array of the whole is.
unsafe impl Plain for ds41_attention::key_scores::KeyPage {}

/// Structs of attention's kernels that have only numbers in them, and how many bytes these take. If a struct is as
/// large, it has no gaps.
macro_rules! plain_structs {
    ($($name:path: $bytes:expr;)+) => {$(
        const _: () = assert!(size_of::<$name>() == $bytes);
        // SAFETY: every pattern of bits is a number, and the line above says that there is nothing between them.
        unsafe impl Plain for $name {}
    )+};
}
plain_structs! {
    ds41_attention::flash::Entry: 64 * 4 + 32;
    ds41_attention::top_keys::Groups: 1 + 33;
    ds41_attention::verify::Share: 3 * 8 + 2 * 4;
    ds41_attention::verify::Candidate: 2 * 8 + 2 * 4;
    ds41_attention::verify::Packet: 24 + 10 * 8 + 8;
    ds41_attention::verify::Weights: 4 * 8 * 8 + 3 * 9 * 8 + 2 * 4;
    ds41_attention::verify::Verdict: 6 * 4 + 3 * 9 * 8;
    ds41_attention::verify::Support: 8 * 4 + 32 * 4 + 2 * 32 * 8;
    ds41_attention::verify::ForkShare: 32 * 8 + 2 * 8 + 4 * 4;
    ds41_attention::verify::Decision: 6 * 4 + 7 * 8;
    ds41_draft_body::forks::Forks: (3 + 4 + 4 + 5) * 4;
}
// SAFETY: a word and two halves of one.
unsafe impl Plain for ds41_prefill::routes::Work {}
// SAFETY: a score, a token and a word that is zero, with a size of 16.
unsafe impl Plain for ds41_core::slots::Candidate {}
// SAFETY: arrays of words, two of long words that start at a multiple of 8, and the words that fill 64 bytes.
unsafe impl Plain for ds41_draft_body::setup::Batch {}
// SAFETY: two words.
unsafe impl Plain for ds41_draft_body::setup::Tile {}
// SAFETY: the same.
unsafe impl Plain for ds41_draft_head::heads::Tile {}
// SAFETY: 64 words and 32 halves of one.
unsafe impl Plain for ds41_draft_head::heads::Draft5 {}
// SAFETY: words, with four bytes for `switched`, `count` and `flags`, and a size of 48.
unsafe impl Plain for ds41_draft_body::choice::Choice {}
// SAFETY: twelve words.
unsafe impl Plain for ds41_draft_body::logits::Choice {}
// SAFETY: 28 words.
unsafe impl Plain for ds41_draft_body::picks::Found {}
const _: () = assert!(
    size_of::<ds41_draft_head::candidates::Candidates>() == size_of::<ds41_draft_body::picks::Found>()
);
// SAFETY: 28 words, identical #[repr(C, align(16))] layout to `Found` (`RankTop12LseCand`).
unsafe impl Plain for ds41_draft_head::candidates::Candidates {}
// SAFETY: an array has no gaps that its elements don't have.
unsafe impl<T: Plain, const N: usize> Plain for [T; N] {}

/// Elements that others may write while a kernel reads or writes them: other threads of the same launch, kernels on
/// other streams, the CPU, or the network card. So they are made of atomics and cells.
///
/// # Safety
/// Every pattern of bits is a value of the type, and all of its bytes are in atomics or `UnsafeCell`s.
pub unsafe trait Shared: 'static {}

// SAFETY: a cell of numbers, for which any bits are fine.
unsafe impl<T: Plain> Shared for ds41_ring::span::Word<T> {}
// SAFETY: the same.
unsafe impl<T: Plain> Shared for ds41_moe::span::Word<T> {}
// SAFETY: the same.
unsafe impl<T: Plain> Shared for ds41_draft_body::parts::Word<T> {}

macro_rules! shared {
    ($($kind:ty)+) => {
        // SAFETY: atomics and cells of numbers, and nothing else but the gaps between them.
        $(unsafe impl Shared for $kind {})+
    };
}
// A crate of kernels that has types of its own for this adds them here.
shared! {
    cuda_device::atomic::DeviceAtomicU32
    cuda_device::atomic::DeviceAtomicU64
    SystemAtomicU32
    ds41_ring::state::Control
    ds41_ring::state::State
    ds41_ring::wait::Cursor
    ds41_streams::ends::Meeting
    ds41_streams::wire::Waves
    ds41_draft_body::ring::State
    ds41_moe::ring::Control
    ds41_moe::ring::State
    ds41_moe::wire::Waves
    ds41_draft_body::setup::Draft5
    ds41_draft_body::ring::Control
    ds41_draft_body::choice::Mailbox
}

/// Bytes on the GPU, as cuda-core wants to know them.
struct Bytes {
    start: CUdeviceptr,
    bytes: usize,
    context: Arc<CudaContext>,
}

// SAFETY: `start` and `bytes` are of a live allocation in `context`, and don't change. `Memory` keeps the allocation as
// long as anybody has a view, since views borrow a buffer and graphs hold its `Memory`.
unsafe impl DeviceAllocation for Bytes {
    fn device_ptr(&self) -> CUdeviceptr {
        self.start
    }

    fn len_bytes(&self) -> usize {
        self.bytes
    }

    fn context(&self) -> Arc<CudaContext> {
        self.context.clone()
    }
}

/// Who gives the memory back.
enum Owner {
    /// This, with `cuMemFree`.
    Here,
    /// The pages below it, which `pages` maps and unmaps.
    Pages(Rc<dyn std::any::Any>),
}

struct Memory {
    raw: RawDeviceBuffer,
    log: Rc<Log>,
    device: Device,
    owner: Owner,
    /// Nobody writes it any more, and it stays to the end of the process.
    fixed: Cell<bool>,
    /// Exclusive end of the always-available prefix, including on graph replay.
    /// Only registered sparse arenas can have live data beyond this boundary.
    available: Cell<usize>,
    /// A sparse arena still has usable bytes beyond its first loan.
    loan_runs: std::cell::OnceCell<Rc<[Range<usize>]>>,
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.fixed.get() {
            return;
        }
        let idle = self.log.is_idle(self.device.order());
        match &self.owner {
            // If something may still run on it, it is left to the end of the process, as the original does after a
            // failure.
            Owner::Pages(kept) if !idle => std::mem::forget(Rc::clone(kept)),
            Owner::Here if idle && self.raw.len_bytes() > 0 && self.device.context().bind_to_thread().is_ok() => {
                // SAFETY: `unwritten` got it from `cuMemAlloc`, no view of it is left, and no work.
                let _ = unsafe { sys::cuMemFree_v2(self.raw.cu_deviceptr()) };
            }
            _ => {}
        }
    }
}

/// Elements on the GPU.
pub struct Buffer<T> {
    memory: Rc<Memory>,
    name: Rc<str>,
    /// Where it starts in the memory, in bytes. Only a `Fixed` one starts inside.
    start: usize,
    len: usize,
    kind: PhantomData<T>,
}

/// Elements on the GPU that never change again, and are there until the process ends: the weights. Any number of these
/// may be of the same memory, and streams read them without a note.
pub struct Fixed<T>(Buffer<T>);

impl<T> Deref for Fixed<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Buffer<T> {
        &self.0
    }
}

impl<T: Plain> Fixed<T> {
    /// Some of its bytes, as other elements and with a name of their own. If that is the name of the whole, the trace
    /// says where in it they are.
    pub fn part<U: Plain>(&self, name: &str, bytes: Range<usize>) -> Result<Fixed<U>> {
        let all = self.len * size_of::<T>();
        check!(bytes.start <= bytes.end && bytes.end <= all, "`{name}` isn't inside of `{}`", self.name);
        let (start, len) = (self.start + bytes.start, bytes.len() / size_of::<U>());
        let address = self.memory.raw.cu_deviceptr() + start as u64;
        check!(bytes.len().is_multiple_of(size_of::<U>()), "`{name}` ends inside of an element");
        check!(address.is_multiple_of(align_of::<U>() as u64), "`{name}` isn't aligned for its elements");
        // An empty part may start where something else does.
        if !bytes.is_empty() && name != self.name() {
            self.memory.device.name(Named::Bytes(address), name);
        }
        Ok(Fixed(Buffer { memory: Rc::clone(&self.memory), name: name.into(), start, len, kind: PhantomData }))
    }

    /// Its address, for the tables of addresses that some kernels read. It stays true, since this never goes away.
    pub fn address(&self) -> CUdeviceptr {
        self.memory.raw.cu_deviceptr() + self.start as u64
    }

    /// The same with its length, as other elements.
    pub fn place<U: Plain>(&self) -> Result<Place<U>> {
        let (address, bytes) = (self.address(), self.len * size_of::<T>());
        let whole = bytes.is_multiple_of(size_of::<U>()) && address.is_multiple_of(align_of::<U>() as u64);
        check!(whole, "`{}` isn't whole elements of {} bytes", self.name, size_of::<U>());
        Ok(Place(std::ptr::slice_from_raw_parts(address as *const U, bytes / size_of::<U>())))
    }
}

/// Where a fixed buffer is, or a part of it, for a `Table`.
#[derive(Debug)]
pub struct Place<T>(*const [T]);

impl<T> Clone for Place<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Place<T> {}

impl<T: Plain> Place<T> {
    /// No elements, for a buffer that isn't there.
    pub fn nowhere() -> Self {
        Self(std::ptr::slice_from_raw_parts(std::ptr::dangling(), 0))
    }

    pub fn address(self) -> CUdeviceptr {
        self.0.cast::<T>() as CUdeviceptr
    }

    pub fn part(self, range: Range<usize>) -> Result<Self> {
        let (from, len) = part(range, self.0.len(), "a place")?;
        // The host never follows the address, so it only counts.
        Ok(Self(std::ptr::slice_from_raw_parts(self.0.cast::<T>().wrapping_add(from), len)))
    }
}

/// The places of other buffers, for kernels that choose one of them while they run. They have it as `&[&[T]]`: an
/// address and a length for each, where ds41-fast has the address alone.
pub struct Table<T> {
    places: Fixed<[u64; 2]>,
    /// Which of them have elements.
    filled: Vec<bool>,
    kind: PhantomData<T>,
}

impl<T> Table<T> {
    pub fn has(&self, at: usize) -> bool {
        self.filled.get(at).is_some_and(|&filled| filled)
    }
}

/// Memory that kernels on several streams, the CPU and the network card use at once: the ring's. What is in it says who
/// may go on, so nobody notes who uses it. It is there until the process ends.
pub struct Open {
    raw: RawDeviceBuffer,
    name: Rc<str>,
}

impl Open {
    /// Memory that somebody else has made, by its address on the GPU.
    ///
    /// # Safety
    /// All of it is there until the process ends, and nobody has a plain reference to it.
    pub unsafe fn at(device: &Device, name: &str, start: CUdeviceptr, bytes: usize) -> Result<Self> {
        check!(start != 0 && start.checked_add(bytes as u64).is_some(), "`{name}` has no address");
        device.name(Named::Bytes(start), name);
        let whole = Bytes { start, bytes, context: device.context().clone() };
        Ok(Self { raw: RawDeviceBuffer::foreign(Arc::new(whole), bytes), name: name.into() })
    }

    pub fn bytes(&self) -> usize {
        self.raw.len_bytes()
    }

    /// Some of its bytes for a launch.
    pub fn part<T: Shared>(&self, bytes: impl RangeBounds<usize>) -> Result<Read<'_, T>> {
        let (from, count) = part(bytes, self.bytes(), &self.name)?;
        check!(count.is_multiple_of(size_of::<T>()), "`{}` isn't whole elements there", self.name);
        // SAFETY: the bytes are in the memory, which stays. Any bits are a `T`, and it may be written meanwhile.
        // `from_storage` checks the alignment.
        let view = unsafe { DeviceBuffer::from_storage(self.raw.slice_bytes(from, count)?, count / size_of::<T>()) }?;
        Ok(Read { view, from: PhantomData })
    }

    /// The same for a kernel that reads them as plain elements.
    ///
    /// # Safety
    /// What the kernel reads of them is a `T`, and nobody writes that before it has ended.
    pub unsafe fn plain<T: Copy>(&self, bytes: impl RangeBounds<usize>) -> Result<Read<'_, T>> {
        let (from, count) = part(bytes, self.bytes(), &self.name)?;
        check!(count.is_multiple_of(size_of::<T>()), "`{}` isn't whole elements there", self.name);
        // SAFETY: the bytes are in the memory, which stays. The caller vouches for the rest.
        let view = unsafe { DeviceBuffer::from_storage(self.raw.slice_bytes(from, count)?, count / size_of::<T>()) }?;
        Ok(Read { view, from: PhantomData })
    }

    /// The same for a kernel that writes them.
    ///
    /// # Safety
    /// Nobody else uses what the kernel writes before it has ended.
    pub unsafe fn plain_mut<T: Plain>(&self, bytes: impl RangeBounds<usize>) -> Result<Write<'_, T>> {
        // SAFETY: any bits are a `T`, and the caller vouches for the rest.
        let Read { view, .. } = unsafe { self.plain(bytes) }?;
        Ok(Write { view, from: PhantomData })
    }
}

/// The part of `0..len` that a range means.
fn part(range: impl RangeBounds<usize>, len: usize, name: &str) -> Result<(usize, usize)> {
    let start = match range.start_bound() {
        Bound::Included(&at) => at,
        Bound::Excluded(&at) => at.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&at) => at.saturating_add(1),
        Bound::Excluded(&at) => at,
        Bound::Unbounded => len,
    };
    check!(start <= end && end <= len, "{start}..{end} of `{name}`, which has {len} elements");
    Ok((start, end - start))
}

/// How many bytes some elements take.
pub fn bytes_of<T>(len: usize) -> Result<usize> {
    len.checked_mul(size_of::<T>()).filter(|&bytes| bytes <= isize::MAX as usize).ok_or_else(|| {
        crate::error::Error(format!("{len} elements of {} bytes are too many", size_of::<T>()))
    })
}

impl Device {
    /// Memory with whatever is in it. Only for those who write all of it before anyone reads it.
    pub(crate) fn unwritten<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Buffer<T>> {
        let (name, bytes) = (name.into(), bytes_of::<T>(len)?);
        let start = self.allocate(bytes)?.during(format_args!("allocate {bytes} bytes for `{name}`"))?;
        self.held(name, start, bytes, len, Owner::Here, Rc::default())
    }

    /// The same, or `None` if the GPU has no memory left for it.
    pub(crate) fn unwritten_if_it_fits<T: Plain>(&self, name: String, len: usize) -> Result<Option<Buffer<T>>> {
        let bytes = bytes_of::<T>(len)?;
        match self.allocate(bytes)? {
            Err(DriverError(OUT_OF_MEMORY)) => Ok(None),
            start => {
                let start = start.during(format_args!("allocate {bytes} bytes for `{name}`"))?;
                self.held(name, start, bytes, len, Owner::Here, Rc::default()).map(Some)
            }
        }
    }

    /// Memory that somebody has to give back. For no bytes there is none.
    fn allocate(&self, bytes: usize) -> Result<std::result::Result<CUdeviceptr, DriverError>> {
        self.context().bind_to_thread()?;
        let mut start: CUdeviceptr = 0;
        if bytes == 0 {
            return Ok(Ok(start));
        }
        // SAFETY: the context is current, and `start` is there to be written.
        Ok(unsafe { sys::cuMemAlloc_v2(&mut start, bytes) }.result().map(|()| start))
    }

    /// A buffer on addresses that `pages` maps. `kept` has to unmap them when it goes away. It has the same `log`.
    ///
    /// # Safety
    /// `bytes_of::<T>(len)` bytes from `start` on are reserved as long as `kept` lives, and nobody else uses them.
    pub(crate) unsafe fn on_pages<T: Plain>(
        &self, name: &str, start: CUdeviceptr, len: usize, kept: Rc<dyn std::any::Any>, log: Rc<Log>,
    ) -> Result<Buffer<T>> {
        self.held(name.into(), start, bytes_of::<T>(len)?, len, Owner::Pages(kept), log)
    }

    fn held<T>(
        &self, name: String, start: CUdeviceptr, bytes: usize, len: usize, owner: Owner, log: Rc<Log>,
    ) -> Result<Buffer<T>> {
        self.name(Named::Bytes(start), &name);
        let raw = RawDeviceBuffer::foreign(Arc::new(Bytes { start, bytes, context: self.context().clone() }), bytes);
        let memory = Memory {
            available: Cell::new(raw.len_bytes()),
            loan_runs: std::cell::OnceCell::new(),
            raw,
            log,
            device: self.clone(),
            owner,
            fixed: Cell::new(false),
        };
        check!(start.is_multiple_of(align_of::<T>() as u64), "`{name}` isn't aligned for its elements");
        Ok(Buffer { memory: Rc::new(memory), name: name.into(), start: 0, len, kind: PhantomData })
    }

    /// Numbers that the host has made and that never change again. They are written on the default stream. Whoever
    /// calls this has to `settle` before any other stream may read them.
    pub(crate) fn fixed<T: Plain>(&self, name: &str, values: &[T]) -> Result<Fixed<T>> {
        let mut buffer = self.unwritten(name, values.len())?;
        self.put_now(&mut buffer, 0, values)?;
        Ok(buffer.promise_fixed())
    }

    /// The places of buffers. As with `fixed`, other streams may read it after `settle`.
    pub(crate) fn table<T: Plain>(&self, name: &str, places: &[Place<T>]) -> Result<Table<T>> {
        // SAFETY: a pointer to a slice is two words, and any words are two numbers.
        let words = places.iter().map(|place| unsafe { std::mem::transmute::<*const [T], [u64; 2]>(place.0) });
        let filled = places.iter().map(|place| place.0.len() > 0).collect();
        Ok(Table { places: self.fixed(name, &words.collect::<Vec<_>>())?, filled, kind: PhantomData })
    }

    /// Memory that is all zeros. `alloc_z`.
    pub fn zeros<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Buffer<T>> {
        let mut buffer = self.unwritten(name, len)?;
        self.fill_now(&mut buffer, .., 0)?;
        Ok(buffer)
    }

    /// Sets each byte of a part, on the default stream. `cudaMemset`. It may still run when this returns. Streams that
    /// are tied to the default one wait for it by themselves, and `settle` is for the others.
    pub fn fill_now<T: Plain>(&self, to: &mut Buffer<T>, range: impl RangeBounds<usize>, byte: u8) -> Result<()> {
        let (stream, name) = (self.default_stream(), Rc::clone(&to.name));
        let to = stream.write(to, range)?;
        if to.num_bytes() > 0 {
            // SAFETY: the part is alive and in bounds, `write` saw that nobody uses it, and any byte is fine in it.
            unsafe { sys::cuMemsetD8_v2(to.cu_deviceptr(), byte, to.num_bytes()) }.result().during(name)?;
        }
        Ok(())
    }

    /// Waits for the default stream.
    pub fn settle(&self) -> Result<()> {
        self.default_stream().finish()
    }

    /// Copies from the host, on the default stream. `cudaMemcpy`. `values` have been read when this returns. For fewer
    /// than 64 KiB, CUDA may still be writing them to the GPU.
    pub fn put_now<T: Plain>(&self, to: &mut Buffer<T>, from: usize, values: &[T]) -> Result<()> {
        let (stream, name) = (self.default_stream(), Rc::clone(&to.name));
        let to = stream.write(to, from..from.saturating_add(values.len()))?;
        if to.num_bytes() > 0 {
            // SAFETY: both are alive and have these bytes, and the call returns when they have been read.
            unsafe { sys::cuMemcpyHtoD_v2(to.cu_deviceptr(), values.as_ptr().cast(), to.num_bytes()) }
                .result()
                .during(name)?;
        }
        Ok(())
    }

    /// Copies to the host, and waits for it. `cudaMemcpy`.
    pub fn get_now<T: Plain>(&self, from: &Buffer<T>, range: impl RangeBounds<usize>) -> Result<Vec<T>> {
        let (stream, name) = (self.default_stream(), &from.name);
        let from = stream.read(from, range)?;
        let mut values = Vec::<T>::with_capacity(from.len());
        if from.num_bytes() > 0 {
            // SAFETY: both have room for these bytes, and the call returns when they have been written.
            unsafe { sys::cuMemcpyDtoH_v2(values.as_mut_ptr().cast(), from.cu_deviceptr(), from.num_bytes()) }
                .result()
                .during(name)?;
        }
        // SAFETY: the copy has written them all, and any bytes are fine in them.
        unsafe { values.set_len(from.len()) };
        self.order().finished(stream.id());
        Ok(values)
    }
}

impl<T: Plain> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    /// Takes the buffer out of what has it, so that a stream can write to it while the rest is in use. No elements stay
    /// behind.
    pub fn take(&mut self) -> Self {
        let (memory, name) = (Rc::clone(&self.memory), Rc::clone(&self.name));
        std::mem::replace(self, Self { memory, name, start: 0, len: 0, kind: PhantomData })
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Promises that nobody writes it from now on. The host has to have waited for whoever wrote it.
    pub fn fix(self) -> Result<Fixed<T>> {
        check!(self.memory.log.is_idle(self.memory.device.order()), "`{}` may still be written", self.name);
        Ok(self.promise_fixed())
    }

    /// Lets everybody use it at once from now on. The host has to have waited for whoever wrote it.
    pub fn open(self) -> Result<Open> {
        let Fixed(buffer) = self.fix()?;
        // It is fixed now, so its memory stays.
        Ok(Open { raw: buffer.memory.raw.slice_bytes(buffer.start, buffer.len * size_of::<T>())?, name: buffer.name })
    }

    /// The same, for a caller that waits before anybody else gets it.
    pub(crate) fn promise_fixed(self) -> Fixed<T> {
        self.memory.fixed.set(true);
        Fixed(self)
    }

    fn view<'a>(&self, on: &Stream, range: impl RangeBounds<usize>, writes: bool) -> Result<DeviceBuffer<T>>
    where
        T: 'a,
    {
        let (start, len) = part(range, self.len, &self.name)?;
        if len == 0 {
            return on.empty();
        }
        let (from, bytes) = (self.start + start * size_of::<T>(), len * size_of::<T>());
        if !self.memory.fixed.get() {
            let (memory, name) = (Rc::clone(&self.memory), Rc::clone(&self.name));
            on.uses(move |stream| {
                check!(
                    from + bytes <= memory.available.get()
                        || memory.loan_runs.get().is_some_and(|runs| {
                            mover_paging::ws_loan::tp2::outside_loans(runs, from, from + bytes)
                        }),
                    "access to loaned bytes of {name}"
                );
                memory
                    .log
                    .used_by(stream.device().order(), stream.id(), &name, from..from + bytes, writes)
            })?;
        }
        let raw = self.memory.raw.slice_bytes(from, bytes)?;
        // SAFETY: any bytes are a `T`, by `Plain`. The memory has been written before: `unwritten` says so. It lives as
        // long as the view, which borrows this buffer, and the log above keeps other work away.
        Ok(unsafe { DeviceBuffer::from_storage(raw, len) }?)
    }
}

/// A part of a buffer that a launch reads.
pub struct Read<'a, T> {
    view: DeviceBuffer<T>,
    from: PhantomData<&'a T>,
}

/// A part of a buffer that a launch writes, and may read too.
pub struct Write<'a, T> {
    view: DeviceBuffer<T>,
    from: PhantomData<&'a mut T>,
}

impl<T> Deref for Read<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.view
    }
}

impl<T> Deref for Write<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.view
    }
}

impl<T> DerefMut for Write<'_, T> {
    fn deref_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.view
    }
}

/// The same bytes as other elements, such as four rows of bf16 as `u64`.
fn cast<T: Plain, U: Plain>(view: DeviceBuffer<T>) -> Result<DeviceBuffer<U>> {
    let bytes = view.num_bytes();
    check!(bytes.is_multiple_of(size_of::<U>()), "{bytes} bytes aren't whole elements of {}", size_of::<U>());
    // SAFETY: any bytes are a `U`. `from_storage` checks the length and the alignment.
    Ok(unsafe { DeviceBuffer::from_storage(view.into_storage(), bytes / size_of::<U>()) }?)
}

/// Some of the elements, as others.
fn some<T: Plain, U: Plain>(view: &DeviceBuffer<T>, range: impl RangeBounds<usize>) -> Result<DeviceBuffer<U>> {
    let (from, len) = part(range, view.len(), "a part of a buffer")?;
    let raw = view.storage().slice_bytes(from * size_of::<T>(), len * size_of::<T>())?;
    // SAFETY: any bytes are a `T`, by `Plain`, and the part was written before if the whole was.
    cast(unsafe { DeviceBuffer::<T>::from_storage(raw, len) }?)
}

impl<T: Plain> Read<'_, T> {
    /// Some of the elements, as others.
    pub fn part<U: Plain>(&self, range: impl RangeBounds<usize>) -> Result<Read<'_, U>> {
        Ok(Read { view: some(self, range)?, from: PhantomData })
    }

    /// The same part for a launch that comes later.
    ///
    /// # Safety
    /// The buffer is a `Fixed` one: it is there until the process ends, and nobody writes it.
    pub unsafe fn stays(&self) -> Result<Read<'static, T>> {
        Ok(Read { view: some(self, ..)?, from: PhantomData })
    }
}

impl<T: Plain> Write<'_, T> {
    /// Some of the elements, as others. While anybody has them, nobody else gets any.
    pub fn part<U: Plain>(&mut self, range: impl RangeBounds<usize>) -> Result<Write<'_, U>> {
        Ok(Write { view: some(self, range)?, from: PhantomData })
    }

    /// The same for a launch that only reads them.
    pub fn seen<U: Plain>(&self, range: impl RangeBounds<usize>) -> Result<Read<'_, U>> {
        Ok(Read { view: some(self, range)?, from: PhantomData })
    }
}

impl<'a, T: Plain> Read<'a, T> {
    pub fn of<U: Plain>(self) -> Result<Read<'a, U>> {
        Ok(Read { view: cast(self.view)?, from: PhantomData })
    }

    /// Some of its bytes, as other elements.
    pub fn bytes<U: Plain>(self, bytes: Range<usize>) -> Result<Read<'a, U>> {
        let (from, count) = part(bytes, self.view.num_bytes(), "a part of a buffer")?;
        check!(count.is_multiple_of(size_of::<U>()), "{count} bytes aren't whole elements of {}", size_of::<U>());
        let all = self.view.into_storage();
        // SAFETY: the part is inside of what this has, and any bytes are a `U`. `from_storage` checks the alignment.
        let view = unsafe { DeviceBuffer::from_storage(all.slice_bytes(from, count)?, count / size_of::<U>()) }?;
        Ok(Read { view, from: PhantomData })
    }
}

impl<'a, T: Plain> Write<'a, T> {
    pub fn of<U: Plain>(self) -> Result<Write<'a, U>> {
        Ok(Write { view: cast(self.view)?, from: PhantomData })
    }

    /// For a kernel whose threads all write to it, with atomics.
    pub fn shared<U: Shared>(self) -> Result<Read<'a, U>> {
        let bytes = self.view.num_bytes();
        check!(bytes.is_multiple_of(size_of::<U>()), "{bytes} bytes aren't whole elements of {}", size_of::<U>());
        // SAFETY: any bits are a `U`, and only this launch has the part. `from_storage` checks the rest.
        let view = unsafe { DeviceBuffer::from_storage(self.view.into_storage(), bytes / size_of::<U>()) }?;
        Ok(Read { view, from: PhantomData })
    }
}

impl Stream {
    /// A part of a buffer for work on this stream that only reads it.
    pub fn read<'a, T: Plain>(&self, buffer: &'a Buffer<T>, range: impl RangeBounds<usize>) -> Result<Read<'a, T>> {
        Ok(Read { view: buffer.view(self, range, false)?, from: PhantomData })
    }

    /// A part of a buffer for work on this stream that writes it.
    pub fn write<'a, T: Plain>(
        &self, buffer: &'a mut Buffer<T>, range: impl RangeBounds<usize>,
    ) -> Result<Write<'a, T>> {
        Ok(Write { view: buffer.view(self, range, true)?, from: PhantomData })
    }

    /// Two parts of one buffer for the same work, which writes the second one.
    pub fn read_and_write<'a, T: Plain>(
        &self, buffer: &'a mut Buffer<T>, reads: impl RangeBounds<usize>, writes: impl RangeBounds<usize>,
    ) -> Result<(Read<'a, T>, Write<'a, T>)> {
        let ((a, m), (b, n)) = (part(reads, buffer.len, buffer.name())?, part(writes, buffer.len, buffer.name())?);
        let ([read], [write]) = self.parts(buffer, [a..a + m], [b..b + n])?;
        Ok((read, write))
    }

    /// Any number of parts of one buffer for the same work. What is written may not overlap with anything else.
    pub fn parts<'a, T: Plain, const R: usize, const W: usize>(
        &self, buffer: &'a mut Buffer<T>, reads: [Range<usize>; R], writes: [Range<usize>; W],
    ) -> Result<([Read<'a, T>; R], [Write<'a, T>; W])> {
        for (at, one) in writes.iter().enumerate() {
            let mut others = reads.iter().chain(&writes[..at]);
            check!(
                others.all(|other| other.is_empty() || other.end <= one.start || one.end <= other.start),
                "a launch uses a part of `{}` twice, and writes it",
                buffer.name()
            );
        }
        // Views of parts that don't overlap, or are only read, may be there at the same time.
        let view = |range: &Range<usize>, writes| buffer.view(self, range.clone(), writes);
        let read = |range| Ok(Read { view: view(range, false)?, from: PhantomData });
        let write = |range| Ok(Write { view: view(range, true)?, from: PhantomData });
        let reads = reads.iter().map(read).collect::<Result<Vec<_>>>()?;
        let writes = writes.iter().map(write).collect::<Result<Vec<_>>>()?;
        let counted = "as many views as parts";
        Ok((reads.try_into().ok().expect(counted), writes.try_into().ok().expect(counted)))
    }

    /// A table for a kernel. `U` may be any other plain type of the same size.
    pub fn places<'a, T: Plain, U: Plain>(&self, table: &'a Table<T>) -> Result<Read<'a, &'static [U]>> {
        const { assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() >= align_of::<U>()) };
        let view = table.places.view(self, .., false)?;
        let (count, storage) = (view.len(), view.into_storage());
        // SAFETY: each is the address and the length of elements in a `Fixed`, so they are there to the end and never
        // change. A reference to a slice has the layout of a pointer to one.
        Ok(Read { view: unsafe { DeviceBuffer::from_storage(storage, count) }?, from: PhantomData })
    }

    /// Descriptions of tiles for a kernel that lets the GPU copy these.
    pub fn tiles<'a>(
        &self, of: &'a Fixed<[u64; 16]>, range: impl RangeBounds<usize>,
    ) -> Result<Read<'a, cuda_device::tma::TmaDescriptor>> {
        let view = of.view(self, range, false)?;
        let (count, storage) = (view.len(), view.into_storage());
        // SAFETY: a description is these 16 words. `from_storage` checks that they start at 64 bytes.
        Ok(Read { view: unsafe { DeviceBuffer::from_storage(storage, count) }?, from: PhantomData })
    }

    /// Descriptions of tiles from a dynamically updated `Buffer<[u64; 16]>` (e.g. paged TP2 prefill TMA).
    pub fn tiles_of_buffer<'a>(
        &self, of: &'a Buffer<[u64; 16]>, range: impl RangeBounds<usize>,
    ) -> Result<Read<'a, cuda_device::tma::TmaDescriptor>> {
        let view = of.view(self, range, false)?;
        let (count, storage) = (view.len(), view.into_storage());
        // SAFETY: a description is these 16 words. `from_storage` checks that they start at 64 bytes.
        Ok(Read { view: unsafe { DeviceBuffer::from_storage(storage, count) }?, from: PhantomData })
    }

    /// For a slice that the C++ kernel takes as a null pointer.
    pub fn nothing<T: 'static>(&self) -> Result<Read<'static, T>> {
        Ok(Read { view: self.empty()?, from: PhantomData })
    }

    /// For a slice that the C++ kernel takes as a null pointer, and would write.
    pub fn nothing_mut<T: 'static>(&self) -> Result<Write<'static, T>> {
        Ok(Write { view: self.empty()?, from: PhantomData })
    }

    fn empty<T>(&self) -> Result<DeviceBuffer<T>> {
        let bytes = Bytes { start: 0, bytes: 0, context: self.device().context().clone() };
        // SAFETY: there are no elements.
        Ok(unsafe { DeviceBuffer::from_storage(RawDeviceBuffer::foreign(Arc::new(bytes), 0), 0) }?)
    }

    /// A part of pinned memory for a kernel that reads it where it is.
    pub fn read_here<'a, T: Plain>(&self, from: &'a Pinned<T>, range: impl RangeBounds<usize>) -> Result<Read<'a, T>> {
        Ok(Read { view: self.pinned_view(from, range, false)?, from: PhantomData })
    }

    /// A part of pinned memory for a kernel that writes to it. The host can't read it before that has ended.
    pub fn write_here<'a, T: Plain>(
        &self, to: &'a mut Pinned<T>, range: impl RangeBounds<usize>,
    ) -> Result<Write<'a, T>> {
        Ok(Write { view: self.pinned_view(to, range, true)?, from: PhantomData })
    }

    fn pinned_view<T: Plain>(
        &self, of: &Pinned<T>, range: impl RangeBounds<usize>, writes: bool,
    ) -> Result<DeviceBuffer<T>> {
        let part = of.view(self, range, writes)?;
        let bytes = part.len * size_of::<T>();
        // The GPU knows memory from `cuMemHostAlloc` by the same address as the host.
        let whole = Bytes { start: part.start as u64, bytes, context: self.device().context().clone() };
        // SAFETY: any bytes are a `T`, and `pinned` has written them all. The memory lives as long as the view, which
        // borrows it, and after that until the log says that no work is left. The same log keeps the host away.
        Ok(unsafe { DeviceBuffer::from_storage(RawDeviceBuffer::foreign(Arc::new(whole), bytes), part.len) }?)
    }

    /// Sets each byte of a part. `cudaMemsetAsync`.
    pub fn fill<T: Plain>(&self, to: &mut Buffer<T>, range: impl RangeBounds<usize>, byte: u8) -> Result<()> {
        let name = Rc::clone(&to.name);
        let to = self.write(to, range)?;
        if to.num_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: the part is in bounds, nothing else uses it, and any byte is fine in it.
        unsafe { sys::cuMemsetD8Async(to.cu_deviceptr(), byte, to.num_bytes(), self.raw()) }.result().during(name)
    }

    /// Copies on the GPU. `cudaMemcpyAsync`.
    pub fn copy<T: Plain>(&self, to: Write<'_, T>, from: Read<'_, T>) -> Result<()> {
        check!(to.len() == from.len(), "a copy of {} elements to {}", from.len(), to.len());
        if to.num_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: both have as many bytes, and `to` is nowhere else, since it was borrowed for writing.
        let done = unsafe {
            sys::cuMemcpyDtoDAsync_v2(to.cu_deviceptr(), from.cu_deviceptr(), to.num_bytes(), self.raw())
        };
        done.result().during("copy on the GPU")
    }

    /// Copies pinned memory to the GPU while the host goes on. The host can't write `from` until it knows that the
    /// copy has ended.
    pub fn put<T: Plain>(
        &self, to: &mut Buffer<T>, at: usize, from: &Pinned<T>, range: impl RangeBounds<usize>,
    ) -> Result<()> {
        let name = Rc::clone(&to.name);
        let from = from.view(self, range, false)?;
        let to = self.write(to, at..at.saturating_add(from.len))?;
        if to.num_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: both have these bytes. `from` stays as it is until the copy has ended, since `Pinned` asks `Order`
        // before the host writes it or it is freed.
        unsafe { sys::cuMemcpyHtoDAsync_v2(to.cu_deviceptr(), from.start.cast(), to.num_bytes(), self.raw()) }
            .result()
            .during(name)
    }

    /// Copies to pinned memory while the host goes on. The host can't read `to` until it knows that the copy has ended.
    pub fn get<T: Plain>(
        &self, to: &mut Pinned<T>, at: usize, from: &Buffer<T>, range: impl RangeBounds<usize>,
    ) -> Result<()> {
        let name = &from.name;
        let from = self.read(from, range)?;
        let to = to.view(self, at..at.saturating_add(from.len()), true)?;
        if from.num_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: both have these bytes, and nobody reads `to` before the copy has ended, as `put` says.
        unsafe { sys::cuMemcpyDtoHAsync_v2(to.start.cast(), from.cu_deviceptr(), from.num_bytes(), self.raw()) }
            .result()
            .during(name)
    }
}

struct Block {
    name: String,
    start: *mut c_void,
    log: Log,
    device: Device,
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.log.is_idle(self.device.order()) && !self.start.is_null() {
            // SAFETY: `pinned` got it from `cuMemHostAlloc`, and no copy is left that uses it.
            let _ = unsafe { sys::cuMemFreeHost(self.start) };
        }
    }
}

/// Memory of the host that the GPU can copy from and to by itself.
pub struct Pinned<T> {
    block: Rc<Block>,
    len: usize,
    kind: PhantomData<T>,
}

struct PinnedPart<T> {
    start: *mut T,
    len: usize,
}

impl Device {
    /// Pinned memory, all zeros. `cudaHostAlloc`.
    pub fn pinned<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Pinned<T>> {
        self.pinned_with(name.into(), len, 0)
    }

    /// The same for kernels that use it where it is, and not by copies. `cudaHostAllocMapped`.
    pub fn pinned_for_kernels<T: Plain>(&self, name: impl Into<String>, len: usize) -> Result<Pinned<T>> {
        self.pinned_with(name.into(), len, sys::CU_MEMHOSTALLOC_DEVICEMAP)
    }

    fn pinned_with<T: Plain>(&self, name: String, len: usize, flags: u32) -> Result<Pinned<T>> {
        let bytes = bytes_of::<T>(len)?;
        self.context().bind_to_thread()?;
        let mut start = null_mut();
        if bytes > 0 {
            // SAFETY: the context is current, and `start` is there to be written.
            unsafe { sys::cuMemHostAlloc(&mut start, bytes, flags) }
                .result()
                .during(format_args!("allocate {bytes} bytes of pinned memory for `{name}`"))?;
            check!((start as usize).is_multiple_of(align_of::<T>()), "`{name}` isn't aligned for its elements");
            // SAFETY: it has that many bytes, and nobody else knows of it.
            unsafe { std::ptr::write_bytes(start.cast::<u8>(), 0, bytes) };
        }
        self.name(Named::Bytes(start as u64), &name);
        let block = Block { name, start, log: Log::default(), device: self.clone() };
        Ok(Pinned { block: Rc::new(block), len, kind: PhantomData })
    }
}

/// Words of pinned memory that the host and kernels on any stream may read and write at any time. They are there until
/// the process ends.
pub struct Words {
    open: Open,
    here: &'static [AtomicU32],
}

/// A word that only the host writes.
pub struct Signal(Words);

impl Device {
    /// So many words, all zeros.
    pub fn words(&self, name: &str, len: usize) -> Result<Words> {
        check!(len > 0, "`{name}` has no words");
        let words = self.pinned_for_kernels::<u32>(name, len)?;
        let start = words.block.start.cast::<u32>();
        std::mem::forget(words);
        // SAFETY: the words are aligned and never freed, and from here on they are only used as atomics, here and by
        // kernels.
        let here = unsafe { std::slice::from_raw_parts(start.cast::<AtomicU32>(), len) };
        // SAFETY: the same. The GPU has them at the same address.
        Ok(Words { open: unsafe { Open::at(self, name, start as u64, size_of_val(here)) }?, here })
    }

    /// A signal that is zero.
    pub fn signal(&self, name: &str) -> Result<Signal> {
        Ok(Signal(self.words(name, 1)?))
    }
}

impl Words {
    /// Safe `'static` host atomic slice for background proxy threads (`Words` memory is never freed).
    pub fn host_words(&self) -> &'static [AtomicU32] {
        self.here
    }

    pub fn read(&self, range: impl RangeBounds<usize>) -> Result<Read<'_, SystemAtomicU32>> {
        self.shared(range)
    }

    /// The same as other elements, for a kernel that knows what is where.
    pub fn shared<T: Shared>(&self, range: impl RangeBounds<usize>) -> Result<Read<'_, T>> {
        let (from, len) = part(range, self.here.len(), &self.open.name)?;
        self.open.part(from * 4..(from + len) * 4)
    }
}

impl Deref for Words {
    type Target = [AtomicU32];

    fn deref(&self) -> &[AtomicU32] {
        self.here
    }
}

impl Signal {
    pub fn set(&self, value: u32) {
        self.0[0].store(value, Ordering::Release);
    }

    pub fn read(&self) -> Result<Read<'_, SystemAtomicU32>> {
        self.0.read(..)
    }
}

impl<T: Plain> Pinned<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn name(&self) -> &str {
        &self.block.name
    }

    fn view(&self, on: &Stream, range: impl RangeBounds<usize>, writes: bool) -> Result<PinnedPart<T>> {
        let (from, len) = part(range, self.len, self.name())?;
        let (block, bytes) = (Rc::clone(&self.block), from * size_of::<T>()..(from + len) * size_of::<T>());
        on.uses(move |stream| {
            block.log.used_by(stream.device().order(), stream.id(), &block.name, bytes.clone(), writes)
        })?;
        Ok(PinnedPart { start: self.start(from), len })
    }

    /// What is in a part. It fails if the GPU may still write there. While the host has the values, the GPU gets no
    /// work that writes them, which a graph could do without borrowing this.
    pub fn values(&self, range: impl RangeBounds<usize>) -> Result<Values<'_, T>> {
        let (from, len) = part(range, self.len, self.name())?;
        let bytes = from * size_of::<T>()..(from + len) * size_of::<T>();
        let held = self.block.log.used_by_host(self.block.device.order(), self.name(), bytes, false)?;
        // SAFETY: the part is in the block, and any bytes are a `T`. Copies that write it have ended, and `held` and
        // the borrow keep new ones away.
        let values = unsafe { std::slice::from_raw_parts(self.start(from), len) };
        Ok(Values { values, _held: held })
    }

    /// The same, to write it. It fails if the GPU may still be at it.
    pub fn values_mut(&mut self, range: impl RangeBounds<usize>) -> Result<ValuesMut<'_, T>> {
        let (from, len) = part(range, self.len, self.name())?;
        let bytes = from * size_of::<T>()..(from + len) * size_of::<T>();
        let held = self.block.log.used_by_host(self.block.device.order(), self.name(), bytes, true)?;
        // SAFETY: as in `values`, and this borrows the block's only owner for writing.
        let values = unsafe { std::slice::from_raw_parts_mut(self.start(from), len) };
        Ok(ValuesMut { values, _held: held })
    }

    /// The same, but if the GPU may still be at it, the host waits for `stream` first.
    pub fn rewrite(&mut self, stream: &Stream, range: impl RangeBounds<usize>) -> Result<ValuesMut<'_, T>> {
        let (from, len) = part(range, self.len, self.name())?;
        let bytes = from * size_of::<T>()..(from + len) * size_of::<T>();
        if !self.block.log.is_idle_at(self.block.device.order(), &bytes) {
            stream.finish()?;
        }
        self.values_mut(from..from + len)
    }

    /// The address of an element that is there or one past the end, and never null.
    fn start(&self, from: usize) -> *mut T {
        if self.block.start.is_null() {
            return std::ptr::NonNull::dangling().as_ptr();
        }
        // SAFETY: the caller has checked `from` against `len`.
        unsafe { self.block.start.cast::<T>().add(from) }
    }
}

/// Values in pinned memory that the host reads.
pub struct Values<'a, T> {
    values: &'a [T],
    _held: Held<'a>,
}

/// Values in pinned memory that the host writes.
pub struct ValuesMut<'a, T> {
    values: &'a mut [T],
    _held: Held<'a>,
}

impl<T> Deref for Values<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.values
    }
}

impl<T> Deref for ValuesMut<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.values
    }
}

impl<T> DerefMut for ValuesMut<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.values
    }
}

/// A temporary table of FP4 matrices indexed by expert number. Unlike a `Table`, the data and
/// addresses can both change between passes. Only the current list has nonempty slices.
pub(crate) struct MatrixSlots {
    data: Buffer<u8>,
    addresses: Buffer<[u64; 2]>,
    host_addresses: Vec<[u64; 2]>,
    bytes: usize,
    ready: bool,
}

/// Host-side builder for streaming multiple chunks into `MatrixSlots` without resetting prior
/// chunks or publishing partial device pointer tables.
pub(crate) struct MatrixSlotsPut {
    addresses: Vec<*const [u128]>,
    capacity: usize,
}

fn slot_slice_ptr(base: u64, slot: usize, bytes: usize, capacity: usize, id: u32) -> Result<(*const [u128], usize)> {
    check!(
        slot < capacity,
        "slot {slot} out of bounds for capacity {capacity} (expert {id})"
    );
    let at = slot
        .checked_mul(bytes)
        .ok_or_else(|| crate::error::Error(format!("slot offset overflow for expert {id}")))?;
    let address = base
        .checked_add(at as u64)
        .ok_or_else(|| crate::error::Error(format!("slot pointer overflow for expert {id}")))?
        as *const u128;
    check!(address.is_aligned(), "misaligned matrix for expert {id}");
    Ok((std::ptr::slice_from_raw_parts(address, bytes / 16), at))
}

fn slice_ptr_to_words(p: *const [u128]) -> [u64; 2] {
    // SAFETY: as for Device::table, each fat pointer is two words, and any bits are numbers.
    unsafe { std::mem::transmute::<*const [u128], [u64; 2]>(p) }
}

fn nowhere_words() -> [u64; 2] {
    slice_ptr_to_words(Place::<u128>::nowhere().0)
}

/// Pure host-side address table transition for `MatrixSlots::replace_slots`, verifying bijection,
/// slot bounds, non-duplicate slots/experts, and preserving all un-replaced expert pointers.
/// Supports optional `WS_LOAN` backing (`loan_base`, `loan_offset`, `loan_cap`) for slots
/// `base_capacity .. base_capacity + loan_cap`. Only the agreed capacity defines
/// this boundary. The physical allocation may have unused slots after Warm.
pub(crate) fn apply_slot_replacements_with_loan(
    host_addresses: &mut [[u64; 2]],
    base: u64,
    bytes: usize,
    physical_capacity: usize,
    base_capacity: usize,
    loan_backing: Option<(u64, usize, usize)>, // (staging_base, loan_slot_start, loan_cap)
    replacements: &[(usize, Option<u32>, u32)],
) -> Result<Vec<(bool, usize)>> {
    let backing = loan_backing.map(|(staging_base, start, count)| {
        let bank = LoanPlane {
            tails: &[],
            plane: 0,
            staging_base,
            staging_slots: start.saturating_add(count),
        };
        (bank, start, count)
    });
    apply_mapped_replacements(
        host_addresses,
        base,
        bytes,
        physical_capacity,
        base_capacity,
        backing,
        replacements,
    )
}

/// The returned offsets are logical byte offsets. Only contiguous, staging-only
/// callers can use them directly for copies. The proxy reads final addresses
/// from the same table it uploads, including noncontiguous workspace slots.
pub(crate) fn apply_mapped_replacements(
    host_addresses: &mut [[u64; 2]],
    base: u64,
    bytes: usize,
    physical_capacity: usize,
    base_capacity: usize,
    loan_backing: Option<(LoanPlane<'_>, usize, usize)>,
    replacements: &[(usize, Option<u32>, u32)],
) -> Result<Vec<(bool, usize)>> {
    check!(base_capacity <= physical_capacity, "agreed cap {base_capacity} exceeds allocation {physical_capacity}");
    let experts = host_addresses.len();
    let empty = nowhere_words();
    let loan_cap = loan_backing.map_or(0, |(_, _, c)| c);
    let eff_capacity = base_capacity
        .checked_add(loan_cap)
        .ok_or_else(|| crate::error::Error::new("loan capacity overflow"))?;
    let mut used_slots = Vec::with_capacity(replacements.len());
    let mut used_new = Vec::with_capacity(replacements.len());
    let mut destinations = Vec::with_capacity(replacements.len());
    let mut new_words = Vec::with_capacity(replacements.len());
    for &(slot, old_eid, new_eid) in replacements {
        check!(slot < eff_capacity, "replace slot {slot} >= effective capacity {eff_capacity}");
        check!((new_eid as usize) < experts, "replace new expert {new_eid} >= {experts}");
        if let Some(old) = old_eid {
            check!((old as usize) < experts, "replace old expert {old} >= {experts}");
        }
        check!(!used_slots.contains(&slot), "duplicate replace slot {slot}");
        check!(!used_new.contains(&new_eid), "duplicate replace new expert {new_eid}");
        let (is_loan, ptr, at) = if slot < base_capacity {
            let (p, off) = slot_slice_ptr(base, slot, bytes, base_capacity, new_eid)?;
            (false, p, off)
        } else {
            let (bank, loan_start, lcap) = loan_backing.ok_or_else(|| {
                crate::error::Error(format!("loan slot {slot} without WS_LOAN backing for expert {new_eid}"))
            })?;
            let local_loan = slot - base_capacity;
            check!(local_loan < lcap, "loan slot {local_loan} >= loan_cap {lcap}");
            let index = loan_start
                .checked_add(local_loan)
                .ok_or_else(|| crate::error::Error::new("loan index overflow"))?;
            let ptr = bank
                .address(index, bytes)
                .ok_or_else(|| crate::error::Error(format!("invalid WS_LOAN slot {index} for expert {new_eid}")))?;
            let (p, _) = slot_slice_ptr(ptr, 0, bytes, 1, new_eid)?;
            let off = index
                .checked_mul(bytes)
                .ok_or_else(|| crate::error::Error::new("loan offset overflow"))?;
            (true, p, off)
        };
        used_slots.push(slot);
        used_new.push(new_eid);
        destinations.push((is_loan, at));
        new_words.push(slice_ptr_to_words(ptr));
    }
    let mut next = host_addresses.to_vec();
    for &(_, old_eid, _) in replacements {
        if let Some(old) = old_eid {
            next[old as usize] = empty;
        }
    }
    for (&(_, _, new_eid), words) in replacements.iter().zip(new_words) {
        check!(next[new_eid as usize] == empty, "replace target expert {new_eid} already mapped in MatrixSlots");
        next[new_eid as usize] = words;
    }
    host_addresses.copy_from_slice(&next);
    Ok(destinations)
}

fn apply_slot_replacements(
    host_addresses: &mut [[u64; 2]],
    base: u64,
    bytes: usize,
    capacity: usize,
    replacements: &[(usize, Option<u32>, u32)],
) -> Result<Vec<usize>> {
    let dests = apply_slot_replacements_with_loan(host_addresses, base, bytes, capacity, capacity, None, replacements)?;
    Ok(dests.into_iter().map(|(_, at)| at).collect())
}

impl MatrixSlots {
    pub(crate) fn new(device: &Device, name: &str, count: usize, bytes: usize, experts: usize) -> Result<Self> {
        check!(bytes > 0 && bytes.is_multiple_of(16), "invalid matrix size {bytes}");
        Ok(Self {
            data: device.unwritten(name, count * bytes)?,
            addresses: device.unwritten(format!("{name}_at"), experts)?,
            host_addresses: vec![nowhere_words(); experts],
            bytes,
            ready: false,
        })
    }

    /// Temporarily publish resident addresses plus directly mapped cold VMM
    /// addresses. The staging data allocation is untouched.
    ///
    /// # Safety
    /// The caller owns the aligned, GPU-readable capacity * bytes at base
    /// until all indirect reads drain on this stream. No capture, caching
    /// or side-stream reads. Retire the table even on partial failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn bind_prefill_vmm(
        &mut self,
        stream: &Stream,
        resident: &MatrixSlots,
        pinned: &mut Pinned<[u64; 2]>,
        base: u64,
        bytes: usize,
        capacity: usize,
        slots: &[(u32, usize)],
    ) -> Result<()> {
        check!(
            resident.ready && bytes == self.bytes && bytes == resident.bytes
                && self.addresses.len() == resident.host_addresses.len(),
            "incompatible direct tail resident table"
        );
        let mut words = resident.host_addresses.clone();
        for &(id, slot) in slots {
            let (ptr, _) = slot_slice_ptr(base, slot, bytes, capacity, id)?;
            let entry = words.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            check!(*entry == nowhere_words(), "direct tail expert {id} already resident");
            *entry = slice_ptr_to_words(ptr);
        }
        self.ready = false;
        pinned.rewrite(stream, ..words.len())?.copy_from_slice(&words);
        stream.put(&mut self.addresses, 0, pinned, ..words.len())?;
        self.host_addresses = words;
        self.ready = true;
        Ok(())
    }

    pub(crate) fn retire_prefill_vmm(&mut self, drained: bool) {
        self.ready = false;
        if drained {
            self.host_addresses.fill(nowhere_words());
        }
    }

    /// Starts a multi-chunk upload into `MatrixSlots`. Leaves `self.ready = false` until
    /// `finish_put` publishes the complete device pointer table.
    pub(crate) fn begin_put(&mut self) -> MatrixSlotsPut {
        self.ready = false;
        MatrixSlotsPut {
            addresses: vec![Place::<u128>::nowhere().0; self.addresses.len()],
            capacity: self.data.len() / self.bytes,
        }
    }

    /// Uploads a chunk of `(slot, expert_id, bytes)` entries into `self.data` and records each
    /// aligned device slice pointer into `batch` without overwriting prior chunks.
    pub(crate) fn put_chunk<'a>(
        &mut self,
        batch: &mut MatrixSlotsPut,
        device: &Device,
        items: impl Iterator<Item = (usize, u32, &'a [u8])>,
    ) -> Result<()> {
        let base = self.data.memory.raw.cu_deviceptr();
        for (slot, id, data) in items {
            check!(data.len() == self.bytes, "wrong matrix size for expert {id}");
            let (slice_ptr, at) = slot_slice_ptr(base, slot, self.bytes, batch.capacity, id)?;
            device.put_now(&mut self.data, at, data)?;
            let place =
                batch.addresses.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            check!((*place).len() == 0, "duplicate expert {id} in MatrixSlotsPut");
            *place = slice_ptr;
        }
        Ok(())
    }

    /// Uploads a contiguous slice of `ids.len()` experts into slots `slot_base..slot_base + ids.len()`
    /// with ONE single `device.put_now` transfer (32x fewer CUDA driver calls during boot!).
    pub(crate) fn put_chunk_contiguous(
        &mut self,
        batch: &mut MatrixSlotsPut,
        device: &Device,
        slot_base: usize,
        ids: &[u32],
        contiguous_bytes: &[u8],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let expected = ids.len().checked_mul(self.bytes).ok_or_else(|| crate::error::Error::new("chunk size overflow"))?;
        check!(contiguous_bytes.len() == expected, "wrong contiguous chunk size {} != {expected}", contiguous_bytes.len());
        let base = self.data.memory.raw.cu_deviceptr();
        let start_at = slot_base.checked_mul(self.bytes).ok_or_else(|| crate::error::Error::new("slot offset overflow"))?;
        for (k, &id) in ids.iter().enumerate() {
            let (slice_ptr, _) = slot_slice_ptr(base, slot_base + k, self.bytes, batch.capacity, id)?;
            let place =
                batch.addresses.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            check!((*place).len() == 0, "duplicate expert {id} in MatrixSlotsPut");
            *place = slice_ptr;
        }
        device.put_now(&mut self.data, start_at, contiguous_bytes)?;
        Ok(())
    }

    /// Publishes the complete device pointer table after all chunks have been uploaded.
    pub(crate) fn finish_put(&mut self, batch: MatrixSlotsPut, device: &Device) -> Result<()> {
        let words: Vec<[u64; 2]> = batch.addresses.into_iter().map(slice_ptr_to_words).collect();
        device.put_now(&mut self.addresses, 0, &words)?;
        self.host_addresses = words;
        self.ready = true;
        Ok(())
    }

    /// In-place replacement of `k` resident GPU slots (`(slot, old_eid, new_eid, bytes)`):
    /// copies ONLY those `k` experts into `self.data[slot * self.bytes..]`, clears `old_eid -> nowhere`,
    /// maps `new_eid -> slot_ptr`, and publishes the 6 KiB device pointer table while leaving all
    /// other `capacity - k` resident experts untouched in GPU memory.
    pub(crate) fn replace_slots(&mut self, device: &Device, replacements: &[(usize, Option<u32>, u32, &[u8])]) -> Result<()> {
        check!(self.ready, "cannot replace_slots on uninitialized MatrixSlots");
        if replacements.is_empty() {
            return Ok(());
        }
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        for &(_, _, new_eid, data) in replacements {
            check!(data.len() == self.bytes, "wrong matrix size for replaced expert {new_eid}");
        }
        let meta: Vec<(usize, Option<u32>, u32)> =
            replacements.iter().map(|&(slot, old, new, _)| (slot, old, new)).collect();
        let mut next_host = self.host_addresses.clone();
        let offsets = apply_slot_replacements(&mut next_host, base, self.bytes, capacity, &meta)?;
        for (&(_, _, _, data), at) in replacements.iter().zip(offsets) {
            device.put_now(&mut self.data, at, data)?;
        }
        device.put_now(&mut self.addresses, 0, &next_host)?;
        self.host_addresses = next_host;
        Ok(())
    }

    /// Stream-ordered async replacement of `k` resident GPU slots (`(slot, old_eid, new_eid, bytes)`)
    /// using caller-owned pinned staging buffers (`stage_data`, `stage_addrs`).
    /// Queues `cuMemcpyHtoDAsync_v2` directly on `stream` with **ZERO `device.settle()`** so other
    /// streams (e.g., `side.aux` shared experts) overlap 100% with the cold-expert H2D upload!
    pub(crate) fn replace_slots_async(
        &mut self,
        stream: &Stream,
        stage_data: &mut Pinned<u8>,
        stage_addrs: &mut Pinned<[u64; 2]>,
        replacements: &[(usize, Option<u32>, u32, &[u8])],
    ) -> Result<()> {
        check!(self.ready, "cannot replace_slots_async on uninitialized MatrixSlots");
        if replacements.is_empty() {
            return Ok(());
        }
        let k = replacements.len();
        let total_bytes = k * self.bytes;
        check!(total_bytes <= stage_data.len(), "cold pinned stage too small ({} < {total_bytes})", stage_data.len());
        check!(
            self.host_addresses.len() <= stage_addrs.len(),
            "addr pinned stage too small ({} < {})",
            stage_addrs.len(),
            self.host_addresses.len()
        );
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        for &(_, _, new_eid, data) in replacements {
            check!(data.len() == self.bytes, "wrong matrix size for replaced expert {new_eid}");
        }
        let meta: Vec<(usize, Option<u32>, u32)> =
            replacements.iter().map(|&(slot, old, new, _)| (slot, old, new)).collect();
        let mut next_host = self.host_addresses.clone();
        let offsets = apply_slot_replacements(&mut next_host, base, self.bytes, capacity, &meta)?;
        {
            let mut dst = stage_data.rewrite(stream, ..total_bytes)?;
            for (idx, &(_, _, _, data)) in replacements.iter().enumerate() {
                dst[idx * self.bytes..(idx + 1) * self.bytes].copy_from_slice(data);
            }
        }
        for (idx, at) in offsets.into_iter().enumerate() {
            stream.put(&mut self.data, at, stage_data, idx * self.bytes..(idx + 1) * self.bytes)?;
        }
        {
            let mut dst = stage_addrs.rewrite(stream, ..next_host.len())?;
            dst.copy_from_slice(&next_host);
        }
        stream.put(&mut self.addresses, 0, stage_addrs, ..next_host.len())?;
        self.host_addresses = next_host;
        Ok(())
    }

    /// Raw GPU pointers `(data_cu_ptr, addresses_cu_ptr, base_capacity, bytes)` for the dedicated
    /// `DoorbellProxy` `s_promo` DMA upload stream.
    pub(crate) fn raw_device_ptrs(&self) -> (u64, u64, usize, usize) {
        (
            self.data.memory.raw.cu_deviceptr(),
            self.addresses.memory.raw.cu_deviceptr(),
            self.data.len() / self.bytes,
            self.bytes,
        )
    }

    /// A smaller agreed resident prefix may need more transient slots than this
    /// rank planned. Before the first pass there are no staged rows to preserve.
    /// Free the old plane first to avoid a second full allocation during warmup.
    /// Callers hold the idle proxy lock and refresh its pointers before use.
    pub(crate) fn grow_empty_staging(&mut self, device: &Device, needed: usize) -> Result<()> {
        if needed <= self.data.len() / self.bytes {
            return Ok(());
        }
        check!(
            !self.ready && self.data.memory.log.is_idle(device.order()),
            "staging plane already in use"
        );
        let size = needed
            .checked_mul(self.bytes)
            .ok_or_else(|| crate::error::Error::new("staging size overflow"))?;
        let name = self.data.name().to_owned();
        self.data = device.unwritten("staging.empty", 0)?;
        self.data = device.unwritten(name, size)?;
        Ok(())
    }

    pub(crate) fn host_addresses(&self) -> &[[u64; 2]] {
        &self.host_addresses
    }

    pub(crate) fn host_addresses_clone(&self) -> Vec<[u64; 2]> {
        self.host_addresses.clone()
    }

    pub(crate) fn set_host_addresses(&mut self, addrs: Vec<[u64; 2]>) {
        self.host_addresses = addrs;
    }

    /// Stream-ordered async replacement supporting both base resident slots and `WS_LOAN` slots
    /// backed by `loan_target` (`staging` `MatrixSlots`) with ZERO `device.settle()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replace_slots_with_loan_async(
        &mut self,
        stream: &Stream,
        agreed_base: usize,
        loan_target: Option<(&mut MatrixSlots, usize, usize)>,
        stage_data: &mut Pinned<u8>,
        stage_addrs: &mut Pinned<[u64; 2]>,
        replacements: &[(usize, Option<u32>, u32, &[u8])],
    ) -> Result<()> {
        check!(self.ready, "cannot replace_slots_with_loan_async on uninitialized MatrixSlots");
        if replacements.is_empty() {
            return Ok(());
        }
        let k = replacements.len();
        let total_bytes = k * self.bytes;
        check!(total_bytes <= stage_data.len(), "cold pinned stage too small ({} < {total_bytes})", stage_data.len());
        check!(
            self.host_addresses.len() <= stage_addrs.len(),
            "addr pinned stage too small ({} < {})",
            stage_addrs.len(),
            self.host_addresses.len()
        );
        let base_capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        for &(_, _, new_eid, data) in replacements {
            check!(data.len() == self.bytes, "wrong matrix size for replaced expert {new_eid}");
        }
        let meta: Vec<(usize, Option<u32>, u32)> =
            replacements.iter().map(|&(slot, old, new, _)| (slot, old, new)).collect();
        let loan_meta = loan_target.as_ref().map(|(s, start, cap)| (s.data.memory.raw.cu_deviceptr(), *start, *cap));
        let mut next_host = self.host_addresses.clone();
        let dests =
            apply_slot_replacements_with_loan(&mut next_host, base, self.bytes, base_capacity, agreed_base, loan_meta, &meta)?;
        {
            let mut dst = stage_data.rewrite(stream, ..total_bytes)?;
            for (idx, &(_, _, _, data)) in replacements.iter().enumerate() {
                dst[idx * self.bytes..(idx + 1) * self.bytes].copy_from_slice(data);
            }
        }
        let mut loan_slots = loan_target.map(|(s, _, _)| s);
        for (idx, (is_loan, at)) in dests.into_iter().enumerate() {
            if is_loan {
                let target = loan_slots.as_deref_mut().ok_or_else(|| {
                    crate::error::Error::new("internal: missing loan target buffer for WS_LOAN slot")
                })?;
                stream.put(&mut target.data, at, stage_data, idx * self.bytes..(idx + 1) * self.bytes)?;
            } else {
                stream.put(&mut self.data, at, stage_data, idx * self.bytes..(idx + 1) * self.bytes)?;
            }
        }
        {
            let mut dst = stage_addrs.rewrite(stream, ..next_host.len())?;
            dst.copy_from_slice(&next_host);
        }
        stream.put(&mut self.addresses, 0, stage_addrs, ..next_host.len())?;
        self.host_addresses = next_host;
        Ok(())
    }

    /// Reads the indirect pointer table AND marks `loan_backing` as read when `WS_LOAN` is active
    /// so `Order` tracks loaned slot reads on `stream`.
    pub(crate) fn read_with_loan<'a>(
        &'a self,
        stream: &Stream,
        loan_backing: Option<&'a MatrixSlots>,
    ) -> Result<Read<'a, &'a [u128]>> {
        if let Some(loan) = loan_backing {
            let _loan_data = stream.read(&loan.data, ..)?;
        }
        self.read(stream)
    }

    /// Same as `read_with_loan` typed as `&[Quad]` for `kernels/prefill` (`copied_64`, `copied_128`,
    /// `down_32_by_64_1152`, `down_by_expert_1152`). `Quad` has the exact same 16-byte size and
    /// alignment as `u128`.
    pub(crate) fn read_quads_with_loan<'a>(
        &'a self,
        stream: &Stream,
        loan_backing: Option<&'a MatrixSlots>,
    ) -> Result<Read<'a, &'a [ds41_common::Quad]>> {
        check!(self.ready, "no matrices to read");
        const {
            assert!(size_of::<ds41_common::Quad>() == size_of::<u128>());
            assert!(align_of::<ds41_common::Quad>() == align_of::<u128>());
        }
        if let Some(loan) = loan_backing {
            let _loan_data = stream.read(&loan.data, ..)?;
        }
        let _data = stream.read(&self.data, ..)?;
        let view = self.addresses.view(stream, .., false)?;
        let (count, storage) = (view.len(), view.into_storage());
        // SAFETY: `put` / `replace_slots` wrote aligned 16-byte slices of length `bytes / 16`
        // (same layout for `u128` and `Quad`), and both buffers are tracked on `stream`.
        Ok(Read { view: unsafe { DeviceBuffer::from_storage(storage, count) }?, from: PhantomData })
    }

    /// Clears a set of experts back to `nowhere` in both `host_addresses` and device `addresses`
    /// (used when `Order::Warm` clamps `base_caps` down to a cross-rank lockstep minimum).
    pub(crate) fn clear_experts(&mut self, device: &Device, eids: &[u32]) -> Result<()> {
        check!(self.ready, "cannot clear_experts on uninitialized MatrixSlots");
        if eids.is_empty() {
            return Ok(());
        }
        let empty = nowhere_words();
        for &eid in eids {
            check!((eid as usize) < self.host_addresses.len(), "clear expert {eid} out of range");
            self.host_addresses[eid as usize] = empty;
        }
        device.put_now(&mut self.addresses, 0, &self.host_addresses)?;
        Ok(())
    }

    /// GPU-to-GPU migration of surviving hot experts out of reclaimed `WS_LOAN` `staging` slots into
    /// freed base slots (`moves`: `(from_staging_slot, to_base_slot, eid)`) plus eviction pointer
    /// invalidation (`evicts`), queued asynchronously on the default stream (caller calls
    /// `device.settle()` once after all layers). Zero host copies, zero NVMe reads!
    pub(crate) fn move_from_loan_and_clear(
        &mut self,
        device: &Device,
        staging: &MatrixSlots,
        tails: &[[u64; 3]],
        plane: usize,
        moves: &[(usize, usize, u32)],
        evicts: &[u32],
    ) -> Result<()> {
        check!(self.ready, "cannot move_from_loan_and_clear on uninitialized MatrixSlots");
        check!(self.bytes == staging.bytes, "mismatched MatrixSlots byte stride for loan move");
        if moves.is_empty() && evicts.is_empty() {
            return Ok(());
        }
        let base_cap = self.data.len() / self.bytes;
        let stage_cap = staging.data.len() / self.bytes;
        let base_ptr = self.data.memory.raw.cu_deviceptr();
        let stage_ptr = staging.data.memory.raw.cu_deviceptr();
        let bank = LoanPlane {
            tails,
            plane,
            staging_base: stage_ptr,
            staging_slots: stage_cap,
        };
        let empty = slice_ptr_to_words(Place::<u128>::nowhere().0);
        for &eid in evicts {
            let place = self
                .host_addresses
                .get_mut(eid as usize)
                .ok_or_else(|| crate::error::Error(format!("no expert {eid}")))?;
            *place = empty;
        }
        for &(from_stage_slot, to_base_slot, eid) in moves {
            let (slice_ptr, dst_at) = slot_slice_ptr(base_ptr, to_base_slot, self.bytes, base_cap, eid)?;
            let src = bank
                .address(from_stage_slot, self.bytes)
                .ok_or_else(|| crate::error::Error(format!("invalid WS_LOAN source {from_stage_slot}")))?;
            let (source, _) = slot_slice_ptr(src, 0, self.bytes, 1, eid)?;
            check!(
                self.host_addresses.get(eid as usize) == Some(&slice_ptr_to_words(source)),
                "WS_LOAN expert {eid} does not point at loan slot {from_stage_slot}"
            );
            // SAFETY: staging and the leased row tails are disjoint from the
            // resident allocation. The caller holds the lease through settle().
            unsafe { sys::cuMemcpyDtoDAsync_v2(base_ptr + dst_at as u64, src, self.bytes, std::ptr::null_mut()) }
                .result()
                .during("MatrixSlots WS_LOAN keep-hot D2D copy")?;
            let place = self
                .host_addresses
                .get_mut(eid as usize)
                .ok_or_else(|| crate::error::Error(format!("no expert {eid}")))?;
            *place = slice_ptr_to_words(slice_ptr);
        }
        device.put_now(&mut self.addresses, 0, &self.host_addresses)?;
        Ok(())
    }

    /// Stream-ordered async in-place slot replacement directly from a `HostNumaVmm` (`src_is_vmm = true`,
    /// hardware `cuMemcpyDtoDAsync_v2`) or host slice (`src_is_vmm = false`, `cuMemcpyHtoDAsync_v2`).
    /// Caller MUST call `stream.finish()` before releasing or mutating the backing host/VMM memory!
    pub(crate) fn replace_slots_from_ptr_on_stream(
        &mut self,
        stream: &Stream,
        replacements: &[(usize, Option<u32>, u32, *const u8)],
        src_is_vmm: bool,
    ) -> Result<()> {
        check!(self.ready, "cannot replace_slots_from_ptr_on_stream on uninitialized MatrixSlots");
        if replacements.is_empty() {
            return Ok(());
        }
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        let meta: Vec<(usize, Option<u32>, u32)> =
            replacements.iter().map(|&(slot, old, new, _)| (slot, old, new)).collect();
        let mut next_host = self.host_addresses.clone();
        let offsets = apply_slot_replacements(&mut next_host, base, self.bytes, capacity, &meta)?;
        for (&(_, _, _, src_ptr), at) in replacements.iter().zip(offsets) {
            let dst_view = stream.write(&mut self.data, at..at + self.bytes)?;
            // SAFETY: caller keeps `src_ptr..+self.bytes` live until `stream.finish()`.
            let res = if src_is_vmm {
                unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        dst_view.cu_deviceptr(),
                        src_ptr as u64,
                        self.bytes,
                        stream.raw(),
                    )
                }
            } else {
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_view.cu_deviceptr(),
                        src_ptr.cast(),
                        self.bytes,
                        stream.raw(),
                    )
                }
            };
            res.result().during("MatrixSlots stream replace_slots copy")?;
        }
        let addr_view = stream.write(&mut self.addresses, 0..next_host.len())?;
        self.host_addresses = next_host;
        // SAFETY: `self.host_addresses` stays live until caller's `stream.finish()`.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                addr_view.cu_deviceptr(),
                self.host_addresses.as_ptr().cast(),
                self.host_addresses.len() * size_of::<[u64; 2]>(),
                stream.raw(),
            )
        }
        .result()
        .during("MatrixSlots stream replace_slots addr copy")?;
        Ok(())
    }

    /// Post-MoE stream-ordered GPU-to-GPU in-place slot replacement directly from `staging`
    /// (`cuMemcpyDtoDAsync_v2`, ZERO NVMe re-reads and ZERO host `stream.finish()`!).
    /// Each tuple is `(dst_resident_slot, old_eid, new_eid, src_staging_slot)`.
    /// Ordered strictly after MoE reads on `stream` and strictly before layer `L+1` overwrites `staging`.
    pub(crate) fn replace_slots_from_staging_on_stream(
        &mut self,
        stream: &Stream,
        staging: &MatrixSlots,
        addr_stage: Option<&mut Pinned<[u64; 2]>>,
        replacements: &[(usize, Option<u32>, u32, usize)],
    ) -> Result<()> {
        check!(self.ready, "cannot replace_slots_from_staging_on_stream on uninitialized resident MatrixSlots");
        check!(staging.ready, "cannot replace_slots_from_staging_on_stream from uninitialized staging MatrixSlots");
        check!(self.bytes == staging.bytes, "mismatched MatrixSlots byte stride for post-MoE seed");
        if replacements.is_empty() {
            return Ok(());
        }
        let capacity = self.data.len() / self.bytes;
        let staging_capacity = staging.data.len() / staging.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        let meta: Vec<(usize, Option<u32>, u32)> =
            replacements.iter().map(|&(slot, old, new, _)| (slot, old, new)).collect();
        let mut next_host = self.host_addresses.clone();
        let dst_offsets = apply_slot_replacements(&mut next_host, base, self.bytes, capacity, &meta)?;
        for (&(_, _, new_eid, src_slot), dst_at) in replacements.iter().zip(dst_offsets) {
            check!(
                src_slot < staging_capacity,
                "post-MoE seed src staging slot {src_slot} out of bounds ({staging_capacity}) for expert {new_eid}"
            );
            let src_at = src_slot * self.bytes;
            let src_view = stream.read(&staging.data, src_at..src_at + self.bytes)?;
            let dst_view = stream.write(&mut self.data, dst_at..dst_at + self.bytes)?;
            // SAFETY: `src_view` and `dst_view` are valid device allocations tracked on `stream`.
            unsafe {
                sys::cuMemcpyDtoDAsync_v2(
                    dst_view.cu_deviceptr(),
                    src_view.cu_deviceptr(),
                    self.bytes,
                    stream.raw(),
                )
            }
            .result()
            .during("MatrixSlots post-MoE staging->resident D2D copy")?;
        }
        self.host_addresses = next_host;
        if let Some(pinned) = addr_stage {
            let n = self.host_addresses.len();
            {
                let mut dst = pinned.rewrite(stream, ..n)?;
                dst.copy_from_slice(&self.host_addresses);
            }
            stream.put(&mut self.addresses, 0, pinned, ..n)?;
        } else {
            let addr_view = stream.write(&mut self.addresses, 0..self.host_addresses.len())?;
            // SAFETY: `self.host_addresses` stays live inside `self` until the next layer's `stream.finish()`.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    addr_view.cu_deviceptr(),
                    self.host_addresses.as_ptr().cast(),
                    self.host_addresses.len() * size_of::<[u64; 2]>(),
                    stream.raw(),
                )
            }
            .result()
            .during("MatrixSlots post-MoE seed addr copy")?;
        }
        Ok(())
    }

    /// Uploads ONLY the `cold_items` into `self.data` (`staging`) and publishes a merged device
    /// pointer table inheriting every resident expert pointer from `resident` (3.2x less NVMe/GPU I/O
    /// on wide prefill `StagingFallback` — never re-reads or re-uploads already-resident experts!).
    /// Coalesces adjacent contiguous slices (e.g. from `PrefillStreamBank`) into single bulk
    /// `cuMemcpyDtoDAsync_v2` (when `src_is_vmm = true`, zero pageable bounce!) or `cuMemcpyHtoDAsync_v2`
    /// transfers on `stream`.
    pub(crate) fn put_merged_with_resident_on_stream<'a>(
        &mut self,
        stream: &Stream,
        resident: &MatrixSlots,
        cold_items: impl Iterator<Item = (u32, &'a [u8])>,
        src_is_vmm: bool,
    ) -> Result<()> {
        self.put_prefill_wave(stream, resident, 0, cold_items, src_is_vmm)
    }

    /// Append a completed bank without recopying earlier planes. The caller
    /// waits on upload_done before recycling the bank or replacing this table.
    pub(crate) fn put_prefill_wave<'a>(
        &mut self,
        stream: &Stream,
        resident: &MatrixSlots,
        start_slot: usize,
        cold_items: impl Iterator<Item = (u32, &'a [u8])>,
        src_is_vmm: bool,
    ) -> Result<()> {
        check!(resident.ready, "cannot merge from uninitialized resident MatrixSlots");
        check!(self.bytes == resident.bytes, "mismatched MatrixSlots byte stride");
        check!(start_slot == 0 || self.ready, "missing first prefill wave");
        let prior = if start_slot == 0 { resident } else { &*self };
        let mut words = prior.host_addresses.clone();
        self.ready = false;
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        // Coalesce contiguous runs of `(dst_at, host_ptr, len)` to issue bulk async copies on `stream`.
        let mut run: Option<(usize, *const u8, usize)> = None;
        let flush = |stream: &Stream, data: &mut Buffer<u8>, run: Option<(usize, *const u8, usize)>| -> Result<()> {
            if let Some((dst_at, host_ptr, len)) = run
                && len > 0
            {
                let dst_view = stream.write(data, dst_at..dst_at + len)?;
                // SAFETY: `host_ptr..+len` stays live until the caller calls `stream.finish()` right
                // after all 3 planes finish queuing (before releasing `PrefillStreamBank`).
                let res = if src_is_vmm {
                    unsafe {
                        sys::cuMemcpyDtoDAsync_v2(dst_view.cu_deviceptr(), host_ptr as u64, len, stream.raw())
                    }
                } else {
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(dst_view.cu_deviceptr(), host_ptr.cast(), len, stream.raw())
                    }
                };
                res.result().during("MatrixSlots merged cold async copy")?;
            }
            Ok(())
        };
        for (index, (id, data)) in cold_items.enumerate() {
            check!(data.len() == self.bytes, "wrong matrix size for cold expert {id}");
            let slot = start_slot
                .checked_add(index)
                .ok_or_else(|| crate::error::Error::new("wave slot overflow"))?;
            let (slice_ptr, at) = slot_slice_ptr(base, slot, self.bytes, capacity, id)?;
            let place =
                words.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            *place = slice_ptr_to_words(slice_ptr);
            match run {
                Some((r_at, r_ptr, r_len))
                    if r_at + r_len == at && (r_ptr as usize) + r_len == (data.as_ptr() as usize) =>
                {
                    run = Some((r_at, r_ptr, r_len + data.len()));
                }
                prev => {
                    flush(stream, &mut self.data, prev)?;
                    run = Some((at, data.as_ptr(), data.len()));
                }
            }
        }
        flush(stream, &mut self.data, run)?;
        let addr_view = stream.write(&mut self.addresses, 0..words.len())?;
        // SAFETY: `words` lives in `self.host_addresses` (stored right below) and caller calls
        // `stream.finish()` before mutating `self.host_addresses` again.
        self.host_addresses = words;
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                addr_view.cu_deviceptr(),
                self.host_addresses.as_ptr().cast(),
                self.host_addresses.len() * size_of::<[u64; 2]>(),
                stream.raw(),
            )
        }
        .result()
        .during("MatrixSlots merged addr async copy")?;
        self.ready = true;
        Ok(())
    }

    /// Append a contiguous batch of paired C1 misses from the idle promotion
    /// staging buffers. Both DMA sources stay tracked by Pinned until reuse.
    /// Unlike a promotion, only the merged staging directory changes.
    pub(crate) fn append_pinned_batch(
        &mut self,
        stream: &Stream,
        start: usize,
        ids: &[u32],
        data: &Pinned<u8>,
        addrs: &mut Pinned<[u64; 2]>,
    ) -> Result<()> {
        check!(
            self.ready && start != 0 && !ids.is_empty(),
            "missing first paired staging batch"
        );
        let capacity = self.data.len() / self.bytes;
        check!(ids.len() <= capacity.saturating_sub(start), "paired staging overflow");
        let bytes = ids.len() * self.bytes;
        check!(
            bytes <= data.len() && self.host_addresses.len() <= addrs.len(),
            "short paired pinned stage"
        );
        let base = self.data.memory.raw.cu_deviceptr();
        let mut words = self.host_addresses.clone();
        for (offset, &id) in ids.iter().enumerate() {
            let (ptr, _) = slot_slice_ptr(base, start + offset, self.bytes, capacity, id)?;
            let place = words
                .get_mut(id as usize)
                .ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            *place = slice_ptr_to_words(ptr);
        }
        addrs.rewrite(stream, ..words.len())?.copy_from_slice(&words);
        stream.put(&mut self.data, start * self.bytes, data, ..bytes)?;
        stream.put(&mut self.addresses, 0, addrs, ..words.len())?;
        self.host_addresses = words;
        Ok(())
    }

    /// Appends additional `cold_items` into `self.data` (`staging`) starting at `start_slot`
    /// without disturbing existing slots `0..start_slot`, and updates `self.addresses` on `stream`.
    /// Used by same-layer `2×16K` Layer-Major Prefill reuse when Chunk 1 activates a few cold
    /// experts not already staged by Chunk 0 (`0.00 ms` when empty!).
    pub(crate) fn append_cold_on_stream<'a>(
        &mut self,
        stream: &Stream,
        start_slot: usize,
        cold_items: impl Iterator<Item = (u32, &'a [u8])>,
    ) -> Result<()> {
        check!(self.ready, "cannot append_cold_on_stream on uninitialized staging MatrixSlots");
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        let mut words = self.host_addresses.clone();
        let mut any = false;
        for (offset, (id, data)) in cold_items.enumerate() {
            check!(data.len() == self.bytes, "wrong matrix size for appended cold expert {id}");
            let slot = start_slot + offset;
            let (slice_ptr, at) = slot_slice_ptr(base, slot, self.bytes, capacity, id)?;
            let place =
                words.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            *place = slice_ptr_to_words(slice_ptr);
            let dst_view = stream.write(&mut self.data, at..at + self.bytes)?;
            // SAFETY: caller keeps `data` alive until `upload_done` event completes on `stream`.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst_view.cu_deviceptr(),
                    data.as_ptr().cast(),
                    self.bytes,
                    stream.raw(),
                )
            }
            .result()
            .during("MatrixSlots append cold async copy")?;
            any = true;
        }
        if !any {
            return Ok(());
        }
        let addr_view = stream.write(&mut self.addresses, 0..words.len())?;
        self.host_addresses = words;
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                addr_view.cu_deviceptr(),
                self.host_addresses.as_ptr().cast(),
                self.host_addresses.len() * size_of::<[u64; 2]>(),
                stream.raw(),
            )
        }
        .result()
        .during("MatrixSlots append cold addr async copy")?;
        Ok(())
    }

    pub(crate) fn put_merged_with_resident<'a>(
        &mut self,
        device: &Device,
        resident: &MatrixSlots,
        cold_items: impl Iterator<Item = (u32, &'a [u8])>,
    ) -> Result<()> {
        check!(resident.ready, "cannot merge from uninitialized resident MatrixSlots");
        check!(self.bytes == resident.bytes, "mismatched MatrixSlots byte stride");
        self.ready = false;
        let capacity = self.data.len() / self.bytes;
        let base = self.data.memory.raw.cu_deviceptr();
        let mut words = resident.host_addresses.clone();
        for (slot, (id, data)) in cold_items.enumerate() {
            check!(data.len() == self.bytes, "wrong matrix size for cold expert {id}");
            let (slice_ptr, at) = slot_slice_ptr(base, slot, self.bytes, capacity, id)?;
            device.put_now(&mut self.data, at, data)?;
            let place =
                words.get_mut(id as usize).ok_or_else(|| crate::error::Error(format!("no expert {id}")))?;
            *place = slice_ptr_to_words(slice_ptr);
        }
        device.put_now(&mut self.addresses, 0, &words)?;
        self.host_addresses = words;
        self.ready = true;
        Ok(())
    }

    /// Publish the addresses only after copying all the matrices. The caller settles the default
    /// stream before launching, and waits for the reading stream before reusing the slots.
    pub(crate) fn put<'a>(&mut self, device: &Device, items: impl Iterator<Item = (u32, &'a [u8])>) -> Result<()> {
        let mut batch = self.begin_put();
        self.put_chunk(&mut batch, device, items.enumerate().map(|(slot, (id, data))| (slot, id, data)))?;
        self.finish_put(batch, device)
    }

    pub(crate) fn read<'a>(&'a self, stream: &Stream) -> Result<Read<'a, &'a [u128]>> {
        check!(self.ready, "no matrices to read");
        // Log indirect reads too, so a different stream cannot overwrite the matrices during a launch.
        let _data = stream.read(&self.data, ..)?;
        let view = self.addresses.view(stream, .., false)?;
        let (count, storage) = (view.len(), view.into_storage());
        // SAFETY: put made each entry an aligned slice of this object's data or an empty slice.
        // Both buffers are borrowed together and both reads are tracked until the stream is done.
        Ok(Read { view: unsafe { DeviceBuffer::from_storage(storage, count) }?, from: PhantomData })
    }
}

#[cfg(test)]
mod matrix_slots_tests {
    use super::*;

    #[test]
    fn chunked_slot_addresses_preserve_all_experts_across_chunks() {
        let cap = 262usize;
        let experts = 384usize;
        let bytes = 5120 * 1152 / 2;
        let base = 0x1_0000_0000u64;
        let mut addresses = vec![Place::<u128>::nowhere().0; experts];
        for (chunk_idx, chunk) in (0..cap as u32).collect::<Vec<_>>().chunks(16).enumerate() {
            let slot_base = chunk_idx * 16;
            for (k, &eid) in chunk.iter().enumerate() {
                let (ptr, at) = slot_slice_ptr(base, slot_base + k, bytes, cap, eid).unwrap();
                assert_eq!(at, (slot_base + k) * bytes);
                assert_eq!(addresses[eid as usize].len(), 0);
                addresses[eid as usize] = ptr;
            }
        }
        // Every resident expert 0..cap must have a distinct, aligned, non-empty slice of length bytes/16.
        for eid in 0..cap {
            let p = addresses[eid];
            assert_eq!(p.len(), bytes / 16, "expert {eid} lost its pointer!");
            assert_eq!(p.cast::<u128>() as u64, base + (eid * bytes) as u64);
        }
        // Cold experts cap..384 remain empty nowhere slices.
        for eid in cap..experts {
            assert_eq!(addresses[eid].len(), 0);
        }
        // Out-of-bounds slot fails closed.
        assert!(slot_slice_ptr(base, cap, bytes, cap, 0).is_err());
    }

    #[test]
    fn asymmetric_warm_promote_and_reclaim_preserves_expert_identity() {
        use crate::layers::experts::offload::{OffloadState, PromotionPlan, ResidencyMode};
        use crate::model::{EXPERTS, LAYERS};
        use mover_paging::budget::{CapProfile, cap_profile_weights_ppm, compute_layer_caps_for_total_slots};

        // Recreate the two realwarm boot budgets. Use distinct expert IDs as the
        // payload of each workspace slot, so an unwritten or shifted source fails.
        let weights = cap_profile_weights_ppm(CapProfile::Routed);
        let caps = [11003, 11087].map(|n| compute_layer_caps_for_total_slots(n, &weights, 192).unwrap());
        let agreed = std::array::from_fn(|l| caps[0][l].min(caps[1][l]));
        let mut exposed = 0;
        for physical in caps {
            let mut state = OffloadState::new(ResidencyMode::Tp2Offload, physical, true, true).unwrap();
            for (l, &cap) in physical.iter().enumerate() {
                for eid in 0..cap {
                    state.record_gpu_loaded(l, eid, eid as u16).unwrap();
                }
                state.mark_layer_materialized(l).unwrap();
            }
            state.lockstep_clamp_caps(&agreed).unwrap();
            let mut staged = [None; 192];
            state.activate_ws_loan(staged.len());
            for l in 0..LAYERS {
                let granted = state.loaned_caps()[l] as usize;
                if granted == 0 {
                    continue;
                }
                let eid = agreed[l];
                let PromotionPlan::PromoteInPlace { replacements, .. } =
                    state.plan_in_place_promotions(l, &[eid]).unwrap()
                else {
                    panic!("loan slot unavailable in layer {l}")
                };
                let r = &replacements[0];
                let offsets = apply_slot_replacements_with_loan(
                    &mut [nowhere_words(); EXPERTS],
                    0x10000,
                    16,
                    physical[l] as usize,
                    state.base_caps()[l] as usize,
                    Some((0x20000, state.loan_offsets()[l], granted)),
                    &[(r.slot, r.old_eid, r.new_eid)],
                )
                .unwrap();
                assert!(offsets[0].0);
                assert_eq!(staged[offsets[0].1 / 16].replace((l, eid)), None);
                state.commit_in_place_promotions(l, &[eid], &replacements).unwrap();
                state.touch_all_hit(l, &[eid]);
            }
            let (moves, _) = state.reclaim_ws_loan_keep_hot().unwrap();
            assert!(!moves.is_empty());
            for m in moves {
                assert_eq!(staged[m.from_staging_slot], Some((m.layer, m.eid)));
                assert!(m.to_base_slot < agreed[m.layer] as usize);
                exposed += usize::from(physical[m.layer] > agreed[m.layer]);
            }
        }
        assert!(exposed > 0);
    }

    #[test]
    fn workspace_boundary_crossing_promotions_match_reclaim_addresses() {
        use mover_paging::ws_loan::tp2::{PLANE, tail_slots};
        let mut tails = tail_slots(1 << 32, 8196 * 40960, 40960).unwrap();
        tails.extend(tail_slots(3 << 32, 8196 * 16384, 16384).unwrap());
        let n = tails.len();
        // A layer can straddle the boundary between row tails and staging.
        // Only two physical staging slots are free below the overflow suffix.
        for plane in 0..3 {
            let base = (6 + plane as u64) << 32;
            let stage = (10 + plane as u64) << 32;
            let bank = LoanPlane {
                tails: &tails,
                plane,
                staging_base: stage,
                staging_slots: 2,
            };
            let mut table = vec![nowhere_words(); 384];
            let replacements = [(263, None, 379), (261, None, 370), (260, None, 280), (262, None, 321)];
            apply_mapped_replacements(&mut table, base, PLANE, 265, 261, Some((bank, n - 1, 3)), &replacements)
                .unwrap();
            for (eid, source) in [
                (280, base + (260 * PLANE) as u64),
                (370, tails[n - 1][plane]),
                (321, stage),
                (379, stage + PLANE as u64),
            ] {
                assert_eq!(table[eid], [source, PLANE as u64 / 16]);
            }
            for i in 0..3 {
                let source = bank.address(n - 1 + i, PLANE).unwrap();
                assert_eq!(table[[370, 321, 379][i]][0], source);
            }
            let prior = table.clone();
            // Even an incorrect logical cap must not let DMA enter the suffix,
            // nor may an earlier valid replacement be published on error.
            let bad = [(261, Some(370), 375), (264, None, 350)];
            assert!(
                apply_mapped_replacements(&mut table, base, PLANE, 265, 261, Some((bank, n - 1, 4)), &bad).is_err()
            );
            assert_eq!(table, prior);
        }
    }

    #[test]
    fn warm_clamp_uses_identical_loan_sources_on_unequal_ranks() {
        let (base, stage, bytes) = (0x2_0000_0000u64, 0x3_0000_0000u64, 5120 * 1152 / 2);
        for physical in [260, 261, 263, 300] {
            let mut table = vec![nowhere_words(); 384];
            let dests = apply_slot_replacements_with_loan(
                &mut table,
                base,
                bytes,
                physical,
                260,
                Some((stage, 12, 5)),
                &[(259, None, 330), (260, None, 331), (262, None, 332), (264, None, 333)],
            )
            .unwrap();
            assert_eq!(
                dests,
                [
                    (false, 259 * bytes),
                    (true, 12 * bytes),
                    (true, 14 * bytes),
                    (true, 16 * bytes)
                ]
            );
            for (eid, slot) in [(331, 12), (332, 14), (333, 16)] {
                let (src, _) = slot_slice_ptr(stage, slot, bytes, 17, eid).unwrap();
                assert_eq!(table[eid as usize], slice_ptr_to_words(src));
            }
            let before = table.clone();
            for (agreed, slot) in [(260, 265), (physical + 1, 0)] {
                assert!(
                    apply_slot_replacements_with_loan(
                        &mut table,
                        base,
                        bytes,
                        physical,
                        agreed,
                        Some((stage, 12, 5)),
                        &[(slot, None, 350)],
                    )
                    .is_err()
                );
                assert_eq!(table, before);
            }
        }
    }

    #[test]
    fn replace_slots_updates_only_victims_and_preserves_all_other_resident_pointers() {
        let cap = 200usize;
        let experts = 384usize;
        let bytes = 5120 * 1152 / 2;
        let base = 0x2_0000_0000u64;
        let empty = nowhere_words();
        let mut table = vec![empty; experts];
        for s in 0..cap {
            let (ptr, _) = slot_slice_ptr(base, s, bytes, cap, s as u32).unwrap();
            table[s] = slice_ptr_to_words(ptr);
        }
        let before = table.clone();

        // Replace 2 victims (slots 5 and 42 -> old experts 5 and 42) with cold experts 300 and 383.
        let repls = [(5usize, Some(5u32), 300u32), (42usize, Some(42u32), 383u32)];
        let offsets = apply_slot_replacements(&mut table, base, bytes, cap, &repls).unwrap();
        assert_eq!(offsets, vec![5 * bytes, 42 * bytes]);

        // Old victims are now nowhere.
        assert_eq!(table[5], empty);
        assert_eq!(table[42], empty);

        // New promoted experts point to slots 5 and 42 with exact slice length.
        let (p300, _) = slot_slice_ptr(base, 5, bytes, cap, 300).unwrap();
        let (p383, _) = slot_slice_ptr(base, 42, bytes, cap, 383).unwrap();
        assert_eq!(table[300], slice_ptr_to_words(p300));
        assert_eq!(table[383], slice_ptr_to_words(p383));

        // Every other resident expert 0..cap (except 5 and 42) is 100% untouched!
        for eid in 0..cap {
            if eid != 5 && eid != 42 {
                assert_eq!(table[eid], before[eid], "un-replaced expert {eid} pointer changed!");
            }
        }
        // Fail-closed on duplicate slot or already-mapped target expert.
        assert!(apply_slot_replacements(&mut table, base, bytes, cap, &[(7, Some(7), 300)]).is_err());
        assert!(apply_slot_replacements(&mut table, base, bytes, cap, &[(7, Some(7), 250), (7, Some(8), 251)]).is_err());

        // WS_LOAN slot (`slot == cap`, backed by `staging_base` at offset 12) maps cleanly without touching base slots.
        let staging_base = 0x3_0000_0000u64;
        let dests = apply_slot_replacements_with_loan(
            &mut table,
            base,
            bytes,
            cap,
            cap,
            Some((staging_base, 12, 10)),
            &[(cap, None, 370)],
        )
        .unwrap();
        assert_eq!(dests, vec![(true, 12 * bytes)]);
        let (p370, _) = slot_slice_ptr(staging_base, 12, bytes, 22, 370).unwrap();
        assert_eq!(table[370], slice_ptr_to_words(p370));
    }
}
