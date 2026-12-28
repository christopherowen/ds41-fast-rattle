//! Memory for the weights, sorted by the kind of its pages: `src/ds41_page_kinds.cu` and `GpuReader` of
//! `include/ds41_page_sort.cuh`.
//!
//! A GB10 has pages of memory of two kinds, and reads those of one kind faster together. So `room` takes nearly all
//! free memory, page by page, and measures it. `mover-kinds` tells the kinds by the times and says who gets which page.
//! Then this maps the pages in that order, and gives the others back. Only the memory behind the addresses is chosen:
//! for everybody else the weights are one buffer, as without this.
//!
//! If a call fails, or the kinds can't be told, there are two ways out:
//!
//! - All that was taken goes back, and the weights get plain memory. The log says why. They are read a few percent
//!   slower.
//! - If something can't go back, or the GPU doesn't answer any more, the mover stops with a message. Nobody knows then
//!   what is still free, and nothing more is asked of the driver.
//!
//! Two parts of the weights can't get the same page, whatever `mover-kinds` says: a `Frame` moves out of the pool into
//! its place. And there is no place without memory: `Held::map` puts the frames at one address after the other, up to
//! the end.

use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::{During, Error, Result};
use crate::kernels::Kernels;
use crate::memory::{Buffer, Fixed, Pinned};
use crate::pack::Entry;
use cuda_core::IntoResult;
use cuda_core::sys::{self, CUdevice, CUdeviceptr};
use cuda_core::vmm::{Mapping, PhysicalAllocation, VirtualReservation, set_access};
use ds41_core::Quad;
use mover_engram::store::available_mib;
use mover_kinds::rules::{self, COLD, EXPERTS, Shared, Span};
use mover_kinds::sorter::{Gauge, LEAST_PAGES, Report, SETS, UNKNOWN, sort_pages};
use mover_kinds::speed::speed;
use std::fmt::Display;
use std::mem::{ManuallyDrop, forget};
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// `kMinAllowedFreeRamMiB`: so many MiB always stay free.
pub const LEAST_FREE: u32 = 3072;
const PAGE: usize = rules::PAGE as usize;
/// `kSortMs`: so long may the sorting take. 90 GiB take 2.5 s.
const LIMIT_MS: f64 = 6000.0;
/// So many pages are taken between two looks at the free memory.
const LOOK: usize = 256;
/// What has just gone back is seen as free some seconds later: so often this looks, every tenth of a second.
const LOOKS: usize = 100;
/// Threads of a block: four warps. More only blur the borders between two sets.
const THREADS: u32 = 128;
/// `kWarmUp`: sets in front of a launch that don't count, for pairs of pages and for others.
const WARM: [usize; 2] = [8, 1];
/// A launch leaves one more time than it has sets.
const TIMES: usize = SETS + WARM[0] + 1;

/// Why the pages don't get sorted.
enum Stop {
    /// All that was taken can still go back.
    Unsorted(String),
    /// Some of it can't, or the GPU may still read it.
    Lost(String),
}

type Step<T> = std::result::Result<T, Stop>;

fn unsorted<T>(why: &str) -> Step<T> {
    Err(Stop::Unsorted(why.into()))
}

/// Says what couldn't be done.
trait Or<T> {
    fn or_unsorted(self, why: &str) -> Step<T>;
    fn or_lost(self, why: &str) -> Step<T>;
}

impl<T, E: Display> Or<T> for std::result::Result<T, E> {
    fn or_unsorted(self, why: &str) -> Step<T> {
        self.map_err(|error| Stop::Unsorted(format!("{why}: {error}")))
    }

    fn or_lost(self, why: &str) -> Step<T> {
        self.map_err(|error| Stop::Lost(format!("{why}: {error}")))
    }
}

/// Some pages of memory in one piece, without an address. They don't go back by themselves, since somebody has to hear
/// of it if that fails.
struct Frame(ManuallyDrop<PhysicalAllocation>);

impl Frame {
    fn take(gpu: CUdevice, pages: usize) -> Step<Self> {
        let taken = PhysicalAllocation::new(gpu, pages * PAGE).or_unsorted("no memory")?;
        Ok(Self(ManuallyDrop::new(taken)))
    }

    fn give_back(self) -> Step<()> {
        // SAFETY: only this has the handle, and it ends here.
        unsafe { sys::cuMemRelease(self.0.handle()) }.result().or_lost("no way back for a piece of memory")
    }
}

/// Addresses in a row, and how many of the frames are at them, from the first one on.
struct Addresses {
    base: CUdeviceptr,
    bytes: usize,
    mapped: usize,
}

/// Memory, and maybe the addresses at which it is. `Pages`.
#[derive(Default)]
struct Held {
    frames: Vec<Option<Frame>>,
    at: Option<Addresses>,
}

impl Held {
    /// Takes a frame out. Nobody else can get it after that.
    fn give(&mut self, frame: usize) -> Step<Frame> {
        match self.frames.get_mut(frame).and_then(Option::take) {
            Some(frame) => Ok(frame),
            None => unsorted("a page has two owners"),
        }
    }

    /// Puts all frames at one address after the other.
    fn map(&mut self, gpu: CUdevice) -> Step<&Addresses> {
        if self.frames.is_empty() || self.frames.iter().any(Option::is_none) || self.at.is_some() {
            return unsorted("a place has no memory");
        }
        let bytes = self.frames.iter().flatten().map(|frame| frame.0.size()).sum();
        let range = VirtualReservation::new(bytes, PAGE).or_unsorted("no addresses")?;
        let at = self.at.insert(Addresses { base: range.base(), bytes, mapped: 0 });
        // `unmap` gives them back, and says whether that worked.
        forget(range);
        let mut next = at.base;
        for frame in self.frames.iter().flatten() {
            forget(Mapping::new(next, frame.0.size(), &frame.0, 0).or_unsorted("no mapping")?);
            at.mapped += 1;
            next += frame.0.size() as u64;
        }
        set_access(at.base, bytes, &[gpu]).or_unsorted("no access")?;
        Ok(at)
    }

    /// Takes the addresses away. The memory stays.
    fn unmap(&mut self) -> Step<()> {
        let Some(at) = self.at.take() else { return Ok(()) };
        const WHY: &str = "no way back for some addresses";
        // `cuMemUnmap` waits for nobody, and after an error something may still read there.
        // SAFETY: the context is current.
        unsafe { sys::cuCtxSynchronize() }.result().or_lost("the GPU does not answer")?;
        if at.mapped == self.frames.len() {
            // SAFETY: this maps all of these addresses, and nobody uses them any more.
            unsafe { sys::cuMemUnmap(at.base, at.bytes) }.result().or_lost(WHY)?;
        } else {
            let mut next = at.base;
            for frame in self.frames.iter().flatten().take(at.mapped) {
                // SAFETY: this mapped the frame there, and nobody has used it.
                unsafe { sys::cuMemUnmap(next, frame.0.size()) }.result().or_lost(WHY)?;
                next += frame.0.size() as u64;
            }
        }
        // SAFETY: this reserved them, and nothing is mapped there any more.
        unsafe { sys::cuMemAddressFree(at.base, at.bytes) }.result().or_lost(WHY)
    }

    /// Gives everything back, what came last first.
    fn close(mut self) -> Step<()> {
        self.unmap()?;
        self.frames.into_iter().rev().flatten().try_for_each(Frame::give_back)
    }
}

/// `GpuReader`: reads sets of pages, and says how long each took.
struct Reader<'a> {
    device: &'a Device,
    kernels: &'a Kernels,
    stream: Stream,
    /// The time when the kernel starts, and when it has ended.
    around: [Event; 2],
    /// One for each processor. That is enough for all the bandwidth.
    blocks: usize,
    memory: &'a Buffer<Quad>,
    pages: Option<(Pinned<u32>, Buffer<u32>)>,
    /// The times, the counter from which the warps take rows, and what they have seen.
    noted: Buffer<u64>,
    times: Pinned<u64>,
    began: Instant,
    /// The first call that failed. Nothing is read after that.
    failed: Option<Error>,
    /// The GPU doesn't answer, and may still read.
    is_lost: bool,
}

impl<'a> Reader<'a> {
    fn new(device: &'a Device, kernels: &'a Kernels, memory: &'a Buffer<Quad>) -> Result<Self> {
        let mut blocks = 0;
        let count = sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
        // SAFETY: `blocks` is there to be written.
        unsafe { sys::cuDeviceGetAttribute(&mut blocks, count, device.context().cu_device()) }
            .result()
            .during("ask for the processors")?;
        Ok(Self {
            device,
            kernels,
            stream: device.stream("kinds", 0, false)?,
            around: [device.timed_event("kinds_from")?, device.timed_event("kinds_to")?],
            blocks: usize::try_from(blocks).map_err(|_| Error::new("the GPU has no processors"))?,
            memory,
            pages: None,
            noted: device.unwritten("kinds_noted", TIMES + 24)?,
            times: device.pinned("kinds_times", TIMES)?,
            began: Instant::now(),
            failed: None,
            is_lost: false,
        })
    }

    /// `GpuReader::launch`. Nothing if no time has passed.
    fn launch(&mut self, sets: &[u32], per_set: usize) -> Result<Option<Vec<f32>>> {
        let (count, warm) = (sets.len() / per_set, WARM[usize::from(per_set != 2)]);
        let all = count + warm;
        check!(count > 0 && all < TIMES, "{count} sets of pages in one launch");
        let len = all * per_set;
        if self.pages.as_ref().is_none_or(|(_, there)| there.len() < len) {
            // The old ones go first.
            self.pages = None;
            let here = self.device.pinned("kinds_pages_here", len)?;
            self.pages = Some((here, self.device.unwritten("kinds_pages", len)?));
        }
        let Some((here, there)) = &mut self.pages else { return Ok(None) };
        for (at, to) in here.values_mut(..len)?.chunks_exact_mut(per_set).enumerate() {
            // In front are the sets that come after the first few, the last of these first.
            let from = if at < warm { (2 * warm - 1 - at) % count } else { at - warm };
            to.copy_from_slice(&sets[from * per_set..][..per_set]);
        }
        let (stream, program) = (&self.stream, &self.kernels.core.pages);
        stream.fill(&mut self.noted, .., 0)?;
        stream.put(there, 0, here, ..len)?;
        stream.record(&self.around[0])?;
        let ([], [times, next, seen]) =
            stream.parts(&mut self.noted, [], [0..TIMES, TIMES..TIMES + 8, TIMES + 8..TIMES + 24])?;
        program.read_sets(
            stream,
            &*self.kernels.one(self.blocks, THREADS, |shape| program.prepare_read_sets(shape))?,
            &*stream.read(self.memory, ..)?,
            &*stream.read(there, ..len)?,
            &*next.shared()?,
            &*times.shared()?,
            &*seen.shared()?,
            all as u32,
            per_set as u32,
        )?;
        stream.record(&self.around[1])?;
        stream.get(&mut self.times, 0, &self.noted, ..TIMES)?;
        self.wait()?;
        // The events know how long all of it took, and the warps how much of that each set had. So a warp that was held
        // up, and missed borders, can't make the whole look faster than it was.
        let whole = self.device.milliseconds(&self.around[0], &self.around[1])?;
        let times = self.times.values(..=all)?;
        let cycles = times[all] as f64;
        let each = if cycles > 0.0 { 1e3 * f64::from(whole) / cycles } else { 0.0 };
        let took = |at: usize| (times[at + 1].wrapping_sub(times[at]) as f64 * each) as f32;
        Ok((each > 0.0).then(|| (warm..all).map(took).collect()))
    }

    fn wait(&mut self) -> Result<()> {
        let done = self.stream.finish();
        self.is_lost |= done.is_err();
        done
    }

    /// The first call that failed, if one did. Its buffers go away with it.
    fn end(mut self) -> Step<Option<Error>> {
        if !self.is_lost && self.wait().is_ok() {
            return Ok(self.failed);
        }
        // The GPU may still use what it has.
        forget(self);
        Err(Stop::Lost("the GPU does not answer".into()))
    }
}

impl Gauge for Reader<'_> {
    fn measure(&mut self, pages: &[u32], per_set: usize) -> Option<Vec<f32>> {
        let mut all = Vec::with_capacity(pages.len() / per_set);
        for sets in pages.chunks(SETS * per_set) {
            if self.failed.is_some() {
                return None;
            }
            match self.launch(sets, per_set) {
                Ok(times) => all.extend(times?),
                Err(error) => self.failed = Some(error),
            }
        }
        self.failed.is_none().then_some(all)
    }

    fn elapsed(&mut self) -> f64 {
        self.began.elapsed().as_secs_f64() * 1e3
    }
}

/// What the steps below need.
struct Sorting<'a> {
    device: &'a Device,
    kernels: &'a Kernels,
    gpu: CUdevice,
    /// So many MiB stay free.
    keep: u32,
    /// What the weights take.
    bytes: usize,
}

impl Sorting<'_> {
    fn free(&self) -> Step<u32> {
        let mib = available_mib().or_unsorted("the free memory is not known")?;
        Ok(u32::try_from(mib).unwrap_or(u32::MAX))
    }

    /// `room_for`: the driver doesn't refuse memory that isn't there, and Linux ends processes then.
    fn room_for(&self, pages: usize, handles: usize) -> Step<()> {
        let count = |number: usize| u32::try_from(number).unwrap_or(u32::MAX);
        if rules::is_enough(self.free()?, self.keep, count(pages), count(handles)) {
            return Ok(());
        }
        unsorted("not enough free memory")
    }

    /// `sorted_pages`: takes so many pages and finds the kind of each. The places that nobody reads come later.
    fn take_and_sort(&self, pool: &mut Held, count: usize, later: usize) -> Step<(Vec<u8>, Report)> {
        if count < LEAST_PAGES {
            return unsorted("too few pages to sort");
        }
        for taken in 0..count {
            if taken.is_multiple_of(LOOK) {
                self.room_for(count - taken + later, count - taken)?;
            }
            pool.frames.push(Some(Frame::take(self.gpu, 1)?));
        }
        let &Addresses { base, bytes, .. } = pool.map(self.gpu)?;
        // SAFETY: `pool` has just got these addresses, and the buffer is gone before `unmap` takes them away. Nobody
        // writes there, and any bits are numbers.
        let memory = unsafe { self.device.on_pages::<Quad>("kinds", base, bytes / 16, Rc::new(()), Rc::default()) };
        let memory = memory.or_unsorted("a CUDA error")?;
        let mut reader = Reader::new(self.device, self.kernels, &memory).or_unsorted("a CUDA error")?;
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |time| time.as_nanos() as u64);
        let (kinds, mut report) = sort_pages(&mut reader, count, LIMIT_MS, seed);
        let failed = reader.end()?;
        let kinds = if failed.is_none() { kinds } else { None };
        let mut more = String::new();
        if let Some(error) = failed {
            (report.why, report.pages) = ("a CUDA error", [count, 0, 0]);
            more = format!(" | {error}");
        }
        eprintln!("[ds41_pages] {}{more}", report.line(kinds.is_some()));
        drop(memory);
        pool.unmap()?;
        let Some(kinds) = kinds else { return unsorted(&format!("{}{more}", report.why)) };
        if report.pages[usize::from(UNKNOWN)] * 50 > count {
            return unsorted("more than 2 % of the pages are unclear");
        }
        Ok((kinds, report))
    }

    /// `build`: puts sorted memory behind the places of the weights. It gives their address, and what they got for the
    /// log. After an error `pool` and `slab` have what has to go back.
    fn build(&self, pool: &mut Held, slab: &mut Held, layers: &[u32]) -> Step<(CUdeviceptr, String)> {
        let (began, before) = (Instant::now(), self.free()?);
        let count = rules::to_sort(layers, before, self.keep);
        let cold = layers.iter().filter(|layer| **layer >= COLD).count();
        let (kinds, report) = self.take_and_sort(pool, count, cold)?;
        let shared = rules::share(&kinds, layers);
        let pieces = rules::cut_up(layers);
        slab.frames.resize_with(pieces.len(), || None);
        let places = || pieces.iter().enumerate();
        for (at, piece) in places().filter(|(_, piece)| piece.layer < EXPERTS) {
            let Some(page) = shared.own[piece.at] else { return unsorted("too few pages") };
            slab.frames[at] = Some(pool.give(page)?);
        }
        // Then what nobody reads, so that little of the memory that wasn't sorted is left for the experts.
        for (at, piece) in places().filter(|(_, piece)| piece.layer >= COLD) {
            self.room_for(piece.len, 0)?;
            slab.frames[at] = Some(Frame::take(self.gpu, piece.len)?);
        }
        // `take_blocks`: the driver gives out first what came back last. So a stretch of experts gets the pages that go
        // back right before it is taken.
        for (at, piece) in places().filter(|(_, piece)| (EXPERTS..COLD).contains(&piece.layer)) {
            for page in shared.back[piece.at..piece.at + piece.len].iter().flatten() {
                pool.give(*page)?.give_back()?;
            }
            self.room_for(piece.len, 0)?;
            slab.frames[at] = Some(Frame::take(self.gpu, piece.len)?);
        }
        for page in &shared.left {
            pool.give(*page)?.give_back()?;
        }
        if pool.frames.iter().any(Option::is_some) {
            return unsorted("a page is left over");
        }
        let &Addresses { base, bytes, .. } = slab.map(self.gpu)?;
        if bytes < self.bytes {
            return unsorted("a place has no memory");
        }
        let taken = i64::from(before) - self.free().map_or(0, i64::from) - 2 * layers.len() as i64;
        let what = told(layers, &kinds, &shared);
        let [unclear, one, two] = report.pages;
        let (handles, seconds) = (pieces.len(), began.elapsed().as_secs_f64());
        let found = format!("{one} and {two} pages were found, {unclear} unclear");
        Ok((base, format!("{what} | {found} | about {taken} MiB for {handles} handles | {seconds:.2} s")))
    }

    /// Waits until plain memory for the weights fits. `alloc` of `src/ds41_page_kinds.cu`.
    fn wait(&self) -> Result<()> {
        let mib = self.bytes >> 20;
        let needed = u64::from(self.keep) + mib as u64;
        for look in 0..=LOOKS {
            if available_mib()? >= needed {
                return Ok(());
            }
            if look < LOOKS {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let (free, keep) = (available_mib()?, self.keep);
        Err(Error(format!("the weights of {mib} MiB do not fit: {free} MiB are free, and {keep} have to stay so")))
    }
}

/// What the places got, for the log.
fn told(layers: &[u32], kinds: &[u8], shared: &Shared) -> String {
    let mut seen = [0; EXPERTS as usize];
    let (mut own, mut experts, mut others) = (0, 0, 0);
    for (at, &layer) in layers.iter().enumerate().filter(|(_, layer)| **layer < COLD) {
        if layer < EXPERTS {
            own += 1;
            seen[layer as usize] |= shared.own[at].map_or(0, |page| kinds[page]);
        } else {
            experts += 1;
            let wanted = if shared.is_one(layer) { 1 } else { 2 };
            others += usize::from(shared.back[at].is_none_or(|page| kinds[page] != wanted));
        }
    }
    let both = seen.iter().filter(|kinds| **kinds == 3).count();
    format!(
        "{} MiB, {} MiB of it sorted by the kind of the memory page, layers below {} have the first kind, {both} have \
         both | {} MiB of experts, for {} MiB of them no page of their kind was left",
        2 * layers.len(),
        2 * own,
        shared.border,
        2 * experts,
        2 * others
    )
}

/// `alloc` of `src/ds41_page_kinds.cu`: room for the tensors of a pack, `bytes` bytes at once, and `keep` MiB stay
/// free. The pages of each layer have one kind if that can be done, and else they are as they come. Whoever gets it has
/// to write all of it.
pub fn room(
    device: &Device, kernels: &Kernels, rank: u32, keep: u32, bytes: usize, entries: &[Entry],
) -> Result<Buffer<u8>> {
    device.context().bind_to_thread()?;
    let keep = keep.max(LEAST_FREE);
    let span = |entry: &Entry| Span {
        from: entry.start as u64,
        len: entry.bytes as u64,
        layer: rules::reader_of(entry.name.as_bytes(), entry.section),
    };
    let layers = rules::layers_of(bytes as u64, &entries.iter().map(span).collect::<Vec<_>>());
    let sorting = Sorting { device, kernels, gpu: device.context().cu_device(), keep, bytes };
    let (mut pool, mut slab) = (Held::default(), Held::default());
    let why = match sorting.build(&mut pool, &mut slab, &layers) {
        Ok((base, what)) => {
            eprintln!("[ds41_memory] rank={rank} weights: {what}");
            // SAFETY: `slab` has at least so many bytes from `base` on, and `build` has mapped memory at all of them.
            // It is kept, and never takes them away.
            return unsafe { device.on_pages("pack", base, bytes, Rc::new(slab), Rc::default()) };
        }
        Err(Stop::Lost(why)) => return Err(Error(format!("the memory pages could not be sorted by kind: {why}"))),
        Err(Stop::Unsorted(why)) => why,
    };
    if let Err(Stop::Lost(last) | Stop::Unsorted(last)) = pool.close().and_then(|()| slab.close()) {
        let what = "and some of the memory could not be given back";
        return Err(Error(format!("the memory pages could not be sorted by kind: {why}, {what}: {last}")));
    }
    eprintln!("[ds41_memory] rank={rank} weights: memory pages are not sorted by kind: {why}");
    sorting.wait()?;
    device.unwritten("pack", bytes)
}

/// `log_speed`: says how fast random pages of the weights are read together. 258 GB/s: one kind, 235: both. It is an
/// error only if the GPU doesn't answer.
pub fn log_speed(device: &Device, kernels: &Kernels, rank: u32, pack: &Fixed<u8>) -> Result<()> {
    let (start, bytes) = (pack.address(), pack.len());
    let first = (start.next_multiple_of(PAGE as u64) - start) as usize;
    let last = first + bytes.saturating_sub(first) / PAGE * PAGE;
    let measured = pack.part::<Quad>(pack.name(), first.min(bytes)..last.min(bytes)).and_then(|memory| {
        let mut reader = Reader::new(device, kernels, &memory)?;
        let speed = speed(&mut reader, start, bytes as u64);
        match reader.end() {
            Ok(None) => Ok(Ok(speed)),
            Ok(Some(error)) => Err(error),
            Err(Stop::Unsorted(why) | Stop::Lost(why)) => Ok(Err(Error(why))),
        }
    });
    let why = match measured {
        Ok(Err(lost)) => return Err(lost).during("measure the memory of the weights"),
        Ok(Ok(Some(speed))) => {
            eprintln!(
                "[ds41_memory] rank={rank} weights: random pages of one part read together at {:.1} GB/s, {:.1} in the \
                 slowest of {} parts, {:.1} in the fastest",
                speed.mean, speed.slowest, speed.parts, speed.fastest
            );
            return Ok(());
        }
        Ok(Ok(None)) => String::new(),
        Err(error) => format!(": {error}"),
    };
    eprintln!("[ds41_memory] rank={rank} weights: the speed of the memory could not be measured{why}");
    Ok(())
}
