//! Memory that a network card, a disk or a GPU may read and write while the program runs.

use crate::error::Result;
use std::alloc::{Layout, alloc, dealloc};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{Ordering::Release, fence};

/// Bytes that a device may use at any time, once it was told of them.
///
/// # Safety
///
/// `start()..start() + len()` is one allocation, and it stays where it is as long as the value lives.
pub unsafe trait Memory: Send + Sync {
    fn start(&self) -> *mut u8;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Whole pages of ordinary memory.
pub struct Pages {
    start: NonNull<u8>,
    layout: Layout,
}

// SAFETY: this only holds an allocation of its own. Who may touch its bytes and when is up to the two unsafe functions
// below.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

// SAFETY: the allocation is freed in `drop` and never moves.
unsafe impl Memory for Pages {
    fn start(&self) -> *mut u8 {
        self.start.as_ptr()
    }

    fn len(&self) -> usize {
        self.layout.size()
    }
}

/// Where whole pages start on any computer that this runs on: a Spark has pages of 4 or of 64 KiB, which is up to its
/// kernel. `kSlabAlignBytes`.
const PAGE: usize = 65536;

impl Pages {
    /// `len` bytes, all `fill`. `len` is above 0.
    pub fn new(len: usize, fill: u8) -> Result<Self> {
        let layout = Layout::from_size_align(len, PAGE).ok().filter(|layout| layout.size() > 0);
        let layout = layout.ok_or_else(|| crate::error::Error(format!("can't have a buffer of {len} bytes")))?;
        // SAFETY: the layout has a size above 0. The bytes are written before anybody can read them.
        let start = unsafe {
            let start = NonNull::new(alloc(layout));
            start.inspect(|start| start.as_ptr().write_bytes(fill, len))
        };
        crate::check!(start.is_some(), "no memory for {len} bytes");
        Ok(Self { start: start.unwrap(), layout })
    }
}

/// The bytes in `range`, which has to lie inside.
///
/// # Safety
///
/// As long as the result lives, neither the program nor a device writes there. All bytes have been written once.
pub unsafe fn bytes(memory: &dyn Memory, range: Range<usize>) -> &[u8] {
    assert!(range.start <= range.end && range.end <= memory.len());
    // SAFETY: the range is inside of one allocation that lives as long as `memory`, and the caller knows that nobody
    // writes.
    unsafe { std::slice::from_raw_parts(memory.start().add(range.start), range.len()) }
}

/// The bytes in `range`, to write.
///
/// # Safety
///
/// As long as the result lives, neither the program nor a device uses these bytes in another way. All of them have been
/// written once.
#[allow(clippy::mut_from_ref)]
pub unsafe fn bytes_mut(memory: &dyn Memory, range: Range<usize>) -> &mut [u8] {
    assert!(range.start <= range.end && range.end <= memory.len());
    // SAFETY: as in `bytes`, and the caller knows that nobody else uses them.
    unsafe { std::slice::from_raw_parts_mut(memory.start().add(range.start), range.len()) }
}

/// Lets all that this thread has written be seen by devices before anything that it writes next:
/// `ring_host_to_gpu_dma_fence` and `host_to_gpu_dma_fence`.
///
/// A release orders these stores for other CPUs. `dmb osh` also covers the outer domain, which the GPU is in.
pub fn before_gpu_sees() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a barrier touches no memory and no register.
    unsafe {
        std::arch::asm!("dmb osh", options(nostack, preserves_flags));
    }
    fence(Release);
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: `new` allocated it with this layout.
        unsafe { dealloc(self.start.as_ptr(), self.layout) }
    }
}
