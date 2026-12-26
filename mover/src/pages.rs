//! Buffers whose memory comes and goes. The original's `CudaVmmState` and the part of `ElasticKvVmm` that maps
//! (`21_kv_pool.cuh`, `ds41_kv_vmm.hpp`).
//!
//! The KV pool is far bigger than the memory that is free. So its buffers are only addresses at first. Memory is mapped
//! to them in slabs, which are so many pages of every buffer. The engine chooses the slabs, by its own rules and by
//! what `/proc/meminfo` says, and asks for them here.
//!
//! Two failures are part of normal work. There is no memory left: then all of the call is undone, and the answer is
//! `false`. Or it takes too long to come. Without free pages of 2 MiB, Linux moves other memory about for each one, and
//! all requests wait meanwhile. Then the answer is `false` as well, but the memory that came is kept for the next `map`,
//! and any other order gives it back (`release`).
//!
//! After any other failure the mover stops. It unmaps nothing then, since the GPU may still write there, and the end of
//! the process frees all.

use crate::check;
use crate::device::{Device, Stream};
use crate::error::{During, Error, Result};
use crate::memory::{Buffer, Plain, bytes_of};
use crate::order::Log;
use cuda_core::{DriverError, IntoResult};
use cuda_core::sys::{self, CUdeviceptr, cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY as OUT_OF_MEMORY};
use cuda_core::vmm::{Mapping, PhysicalAllocation, VirtualReservation, align_size, allocation_granularity, set_access};
use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// So long a `map` may ask for memory: `kGrowMapMs`. The last page may take 4 s more.
pub const PATIENCE: Duration = Duration::from_secs(5);

/// Memory behind some addresses. The fields go away in this order: the mapping first.
struct Mapped {
    _mapping: Mapping,
    _memory: PhysicalAllocation,
}

/// As much as the GPU can map at once, and how many slabs need it. A slab may end in the middle of one.
#[derive(Default)]
struct Granule {
    mapped: Option<Mapped>,
    slabs: u32,
}

/// The addresses of one buffer. What is mapped goes away before them.
struct Space {
    granules: RefCell<Vec<Granule>>,
    addresses: VirtualReservation,
    page_bytes: usize,
    name: String,
    log: Rc<Log>,
}

/// The slabs of all buffers.
pub struct Pages {
    device: Device,
    spaces: Vec<Rc<Space>>,
    granule: usize,
    pages: usize,
    slab: usize,
    mapped: Vec<bool>,
    patience: Duration,
    /// The granules that have memory, but no slab yet, and which buffer each is of.
    kept: Vec<(usize, usize)>,
}

impl Pages {
    /// For so many pages, which come and go by `slab` at a time.
    pub fn new(device: &Device, pages: usize, slab: usize, patience: Duration) -> Result<Self> {
        check!(pages > 0 && slab > 0, "{pages} pages in slabs of {slab}");
        device.context().bind_to_thread()?;
        let granule = allocation_granularity(device.context().cu_device()).during("ask how much can be mapped")?;
        check!(granule > 0, "the GPU can't map memory");
        let mapped = vec![false; pages.div_ceil(slab)];
        Ok(Self { device: device.clone(), spaces: Vec::new(), granule, pages, slab, mapped, patience, kept: Vec::new() })
    }

    /// How many there can be, and how many come and go together.
    pub fn count(&self) -> usize {
        self.pages
    }

    pub fn slab(&self) -> usize {
        self.slab
    }

    /// The addresses of a buffer with so many elements in each page. Nothing is behind them yet. `reserve_buffers`.
    pub fn reserve<T: Plain>(&mut self, name: &str, per_page: usize) -> Result<Buffer<T>> {
        check!(!self.mapped.contains(&true), "`{name}` comes after the first slab");
        check!(per_page > 0, "`{name}` has empty pages");
        let len = per_page.checked_mul(self.pages).ok_or_else(|| Error(format!("`{name}` is too big")))?;
        let page_bytes = bytes_of::<T>(per_page)?;
        let bytes = bytes_of::<T>(len)?;
        check!(bytes <= isize::MAX as usize - self.granule, "`{name}` is too big");
        let addresses = VirtualReservation::new(align_size(bytes, self.granule), self.granule)
            .during(format_args!("reserve {bytes} bytes of addresses for `{name}`"))?;
        let start = addresses.base();
        let granules = (0..addresses.size() / self.granule).map(|_| Granule::default()).collect();
        let (name, log) = (name.to_owned(), Rc::new(Log::default()));
        let space =
            Rc::new(Space { granules: RefCell::new(granules), addresses, page_bytes, name, log: Rc::clone(&log) });
        // SAFETY: `space` holds the reservation, which has these bytes and is new. The buffer keeps `space`.
        let buffer = unsafe { self.device.on_pages(&space.name, start, len, Rc::clone(&space) as Rc<_>, log) }?;
        self.spaces.push(space);
        Ok(buffer)
    }

    /// How many bytes have addresses, but no memory yet: `reserved_va_bytes` without `allocated_bytes`.
    pub fn unmapped(&self) -> u64 {
        let empty = |space: &Rc<Space>| space.granules.borrow().iter().filter(|one| one.mapped.is_none()).count();
        self.spaces.iter().map(empty).sum::<usize>() as u64 * self.granule as u64
    }

    pub fn slabs(&self) -> usize {
        self.mapped.len()
    }

    pub fn is_mapped(&self, slab: usize) -> bool {
        self.mapped.get(slab).copied().unwrap_or(false)
    }

    /// Whether a page has memory.
    pub fn has(&self, page: usize) -> bool {
        page < self.pages && self.is_mapped(page / self.slab)
    }

    /// The granules that a slab needs in a buffer. `slab_granule_range`. It can't overflow: `reserve` checked the end.
    fn granules(&self, space: &Space, slab: usize) -> Range<usize> {
        let first = slab * self.slab;
        let end = (first + self.slab).min(self.pages);
        first * space.page_bytes / self.granule..(end * space.page_bytes).div_ceil(self.granule)
    }

    fn check(&self, slabs: &[usize], mapped: bool) -> Result<()> {
        for (at, &slab) in slabs.iter().enumerate() {
            check!(slab < self.mapped.len(), "there is no slab {slab}");
            check!(!slabs[..at].contains(&slab), "slab {slab} is there twice");
            check!(self.mapped[slab] == mapped, "slab {slab} is {}mapped", if mapped { "not " } else { "" });
        }
        Ok(())
    }

    /// Puts memory behind some slabs, and zeros into it. It waits until they are there. If there is too little memory,
    /// or it takes too long, no slab gets any, and it says `false`. `map_slabs`.
    ///
    /// Each call gets a granule at least, so enough calls get all of them.
    pub fn map(&mut self, slabs: &[usize], stream: &Stream) -> Result<bool> {
        self.check(slabs, false)?;
        self.device.context().bind_to_thread()?;
        let begun = Instant::now();
        let (mut new, mut asked): (Vec<(usize, usize)>, _) = (Vec::new(), false);
        for (at, &slab) in slabs.iter().enumerate() {
            for (which, space) in self.spaces.iter().enumerate() {
                for granule in self.granules(space, slab) {
                    let mut granules = space.granules.borrow_mut();
                    if granules[granule].mapped.is_none() {
                        let late = asked && begun.elapsed() >= self.patience;
                        let memory = if late { None } else { self.memory(space, granule)? };
                        asked = true;
                        let Some(mapped) = memory else {
                            drop(granules);
                            self.undo(&slabs[..at], slab, which, granule);
                            self.kept.extend(new);
                            if !late {
                                self.release();
                            }
                            return Ok(false);
                        };
                        granules[granule].mapped = Some(mapped);
                        new.push((which, granule));
                    } else if granules[granule].slabs == 0 {
                        // It is from the last call, and nobody has written there yet.
                        self.kept.retain(|&one| one != (which, granule));
                        new.push((which, granule));
                    }
                    granules[granule].slabs += 1;
                }
            }
        }
        // No fill starts before all is mapped, so that nothing has to be waited for in `undo`.
        for &(which, granule) in &new {
            let space = &self.spaces[which];
            let bytes = granule * self.granule..(granule + 1) * self.granule;
            space.log.used_by(self.device.order(), stream.id(), &space.name, bytes, true)?;
            // SAFETY: the granule has just been mapped, and has this many bytes.
            unsafe { sys::cuMemsetD8Async(self.address(space, granule), 0, self.granule, stream.raw()) }
                .result()
                .during(format_args!("clear new memory of `{}`", space.name))?;
        }
        if !new.is_empty() {
            stream.finish()?;
        }
        slabs.iter().for_each(|&slab| self.mapped[slab] = true);
        self.release();
        Ok(true)
    }

    fn address(&self, space: &Space, granule: usize) -> CUdeviceptr {
        space.addresses.base() + (granule * self.granule) as u64
    }

    /// Memory for a granule, or `None` if there is none left. `map_granule`.
    fn memory(&self, space: &Space, granule: usize) -> Result<Option<Mapped>> {
        let device = self.device.context().cu_device();
        let made = || -> std::result::Result<Mapped, DriverError> {
            let address = self.address(space, granule);
            let memory = PhysicalAllocation::new(device, self.granule)?;
            let mapping = Mapping::new(address, self.granule, &memory, 0)?;
            let mapped = Mapped { _mapping: mapping, _memory: memory };
            set_access(address, self.granule, &[device])?;
            Ok(mapped)
        };
        match made() {
            Ok(mapped) => Ok(Some(mapped)),
            Err(DriverError(OUT_OF_MEMORY)) => Ok(None),
            Err(other) => Err(other).during(format_args!("map memory for `{}`", space.name)),
        }
    }

    /// Gives the memory back that no slab has.
    pub fn release(&mut self) {
        while let Some((which, granule)) = self.kept.pop() {
            self.spaces[which].granules.borrow_mut()[granule].mapped = None;
        }
    }

    /// Takes back a `map` that stopped at a granule of a slab. The memory stays where it is.
    fn undo(&self, done: &[usize], slab: usize, which: usize, stopped: usize) {
        for (at, space) in self.spaces.iter().enumerate() {
            let mut granules = space.granules.borrow_mut();
            let mut take = |range: Range<usize>| range.for_each(|granule| granules[granule].slabs -= 1);
            done.iter().for_each(|&slab| take(self.granules(space, slab)));
            let part = self.granules(space, slab);
            match at.cmp(&which) {
                std::cmp::Ordering::Less => take(part),
                std::cmp::Ordering::Equal => take(part.start..stopped),
                std::cmp::Ordering::Greater => {}
            }
        }
    }

    /// Gives the memory of some slabs back. The host has to have waited for all work on the buffers. `unmap_slabs`.
    pub fn unmap(&mut self, slabs: &[usize]) -> Result<()> {
        self.check(slabs, true)?;
        for space in &self.spaces {
            check!(space.log.is_idle(self.device.order()), "`{}` is unmapped while work may be at it", space.name);
        }
        for &slab in slabs {
            for space in &self.spaces {
                let mut granules = space.granules.borrow_mut();
                for granule in self.granules(space, slab) {
                    granules[granule].slabs -= 1;
                    if granules[granule].slabs == 0 {
                        granules[granule].mapped = None;
                    }
                }
            }
            self.mapped[slab] = false;
        }
        Ok(())
    }
}
