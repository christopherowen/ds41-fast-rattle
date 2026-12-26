//! Reads many pieces of a file at once: `RawUringEngramReader`, and `ReadRings` with several of them.
//!
//! The kernel gets up to 512 reads together and answers them in any order. If there is no `io_uring`, then the pieces
//! are read one after the other instead. Nothing counts as read before all pieces of a batch were answered with all
//! their bytes. If something doesn't come in time, it is cancelled. If even that doesn't end it, then the disk may
//! still write into the memory. So that memory is never given back, and `has_lost` says that nobody should use it
//! again.

use crate::check;
use crate::error::{Error, Result};
use crate::memory::{Memory, Pages, before_gpu_sees};
use crate::rules::{BLOCK, Batch, FILLER, Heard, Read, TOGETHER, fillers_for, split};
use crate::uring::{Uring, Work};
use std::fs::File;
use std::io::ErrorKind;
use std::mem::forget;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Arc;
use std::thread::ScopedJoinHandle;
use std::time::{Duration, Instant};

/// Bytes that the disk reads at once: `kDefaultMdtsBytes`.
pub const MOST: u32 = 128 << 10;
/// Reads that may be on their way together.
pub const DEPTH: u32 = 512;
/// Only for explicitly probed Engram readers. Ordinary reads still require BLOCK.
pub const SECTOR: u32 = 512;
/// How long a batch may take: `kDefaultCqeWaitTimeoutMs`.
pub const PATIENCE: Duration = Duration::from_secs(15);
/// Recheck CQ progress after a short sleep even if a full batch did not wake the waiter.
/// This is a syscall limit. The absolute deadline and cancellation policy stay per batch.
const CQ_RECHECK: Duration = Duration::from_millis(8);
/// How long a batch of the probe may take.
const PROBE_PATIENCE: Duration = Duration::from_millis(200);
/// The name of all requests to cancel something.
const CANCEL: u64 = u64::MAX;
/// How often cancelled reads are looked for, and after how many times there is a pause in between.
const LOOKS: u32 = 64;
const LOOKS_AT_ONCE: u32 = 16;

/// How much was done since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub batches: u64,
    pub pieces: u64,
    pub fillers: u64,
    pub bytes: u64,
    pub timeouts: u64,
}

/// How far to go before coming back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Until {
    /// The kernel has the first requests.
    Started,
    /// Nothing can be done without waiting.
    Now,
    Over,
}

/// Some reads that were asked for.
struct Running {
    to: Arc<dyn Memory>,
    pieces: Vec<Read>,
    /// The first piece of the batch, or of the next one if there is none.
    at: usize,
    batch: Option<Sent>,
}

/// Requests that the kernel gets together.
struct Sent {
    batch: Batch,
    pieces: u32,
    fillers: u32,
    /// How many requests the kernel still has to take, how many it took, and how many of those it has answered.
    left: u32,
    taken: u32,
    answered: u32,
    /// The kernel refused some, so they won't be asked for again.
    refused: bool,
    end: Instant,
    /// All fillers that were answered had all their bytes. Only the probe wants to know.
    fillers_whole: bool,
}

impl Sent {
    fn is_over(&self) -> bool {
        self.left == 0 && self.answered == self.taken
    }

    /// A timed or interrupted enter can consume SQEs without reporting a submit count.
    /// Only this reader publishes to its SQ and it has exactly one pending batch.
    fn reconcile(&mut self, waiting: u32) {
        let left = waiting.min(self.left);
        self.taken += self.left - left;
        self.left = left;
    }

    fn wait_slice(&self, now: Instant) -> Duration {
        self.end.saturating_duration_since(now).min(CQ_RECHECK)
    }
}

/// A file, and the kernel's queues for reads from it.
pub struct Reader {
    file: File,
    direct: bool,
    sectors: bool,
    len: u64,
    uring: Option<Uring>,
    /// Where fillers go.
    scratch: Arc<Pages>,
    /// The memory that the kernel knows, as its first buffer. The scratch is the second.
    room: Option<Arc<dyn Memory>>,
    /// Whether batches are filled up.
    fills: bool,
    /// Why nothing can be read any more.
    broken: Option<String>,
    /// Some reads couldn't be ended.
    lost: bool,
    next: u64,
    running: Option<Running>,
    counts: Counts,
}

/// Opens a file to read around the cache, if the file system can do that.
pub(crate) fn open_direct(path: &Path) -> Result<(File, bool)> {
    let open = |flags| File::options().read(true).custom_flags(flags).open(path);
    #[cfg(target_os = "linux")]
    let found = match open(libc::O_DIRECT) {
        Err(error) if matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP)) => {
            open(0).map(|file| (file, false))
        }
        found => found.map(|file| (file, true)),
    };
    #[cfg(not(target_os = "linux"))]
    let found = open(0).map(|file| (file, false));
    found.map_err(|error| Error(format!("can't open {}: {error}", path.display())))
}

impl Reader {
    /// Opens a file. Most reads will go to `room`, which the kernel is told of. Tries out whether the disk is quicker
    /// with batches of 8.
    pub fn open(path: &Path, room: &Arc<dyn Memory>) -> Result<Self> {
        let (file, direct) = open_direct(path)?;
        let len = file.metadata().map_err(|error| Error(format!("{}: {error}", path.display())))?.len();
        let scratch = Arc::new(Pages::new(BLOCK as usize, 0)?);
        let mut reader = Self {
            file,
            direct,
            sectors: false,
            len,
            uring: None,
            scratch,
            room: None,
            fills: false,
            broken: None,
            lost: false,
            next: 0,
            running: None,
            counts: Counts::default(),
        };
        reader.set_up(room);
        if direct && len >= u64::from(BLOCK) && reader.uring.as_ref().is_some_and(|uring| uring.entries() >= TOGETHER) {
            reader.fills = reader.probe();
            if reader.broken.take().is_some() {
                // This was only a measurement. The reads that are left can only write to the old scratch.
                reader.set_up(room);
            }
        }
        reader.counts = Counts::default();
        Ok(reader)
    }

    fn set_up(&mut self, room: &Arc<dyn Memory>) {
        self.uring = Uring::new(DEPTH).ok();
        self.room = None;
        if let Some(uring) = &self.uring {
            // SAFETY: `self` keeps both buffers for as long as the queues, and `stop` never frees one that is still
            // read into.
            if unsafe { uring.register(&[&**room, &*self.scratch]) }.is_ok() {
                self.room = Some(room.clone());
            }
        }
    }

    /// Whether the kernel takes many reads at once.
    pub fn is_quick(&self) -> bool {
        self.uring.is_some()
    }

    /// Whether the file is read around the cache.
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Whether batches are filled up.
    pub fn fills(&self) -> bool {
        self.fills
    }

    /// Bytes of the file when it was opened.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether this reader registered its staging slab with io_uring.
    pub fn registered(&self) -> bool {
        self.room.is_some()
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Reads into `to`. If this fails, then nobody knows what is there. All else as in `start`.
    pub fn read(&mut self, reads: &[Read], to: &Arc<dyn Memory>) -> Result<()> {
        self.prepare(reads, to)?;
        self.go(Until::Over).map(|_| ())
    }

    /// Enable sub-page reads only for a direct descriptor whose filesystem
    /// advertises compatible alignment and accepts a real unaligned-to-page read.
    pub fn enable_sectors(&mut self) -> Result<bool> {
        self.is_well()?;
        check!(self.running.is_none(), "other reads aren't over");
        self.sectors = self.direct && self.is_quick() && probe_sectors(&self.file)?;
        Ok(self.sectors)
    }

    pub fn sectors_enabled(&self) -> bool {
        self.sectors
    }

    /// Engram keeps each result in the same page and at the same byte
    /// offset as its full-page read. Never retry failed I/O as a larger read.
    pub fn read_sectors(&mut self, reads: &[Read], to: &Arc<dyn Memory>) -> Result<()> {
        self.is_well()?;
        check!(self.running.is_none(), "other reads aren't over");
        check!(self.sectors, "no sector support on this file");
        check!(
            (to.start() as usize).is_multiple_of(BLOCK as usize),
            "unaligned sector slab"
        );
        check!(
            valid_sectors(reads, self.len, to.len() as u64),
            "invalid Engram sector read"
        );
        self.running = Some(Running {
            to: to.clone(),
            pieces: reads.to_vec(),
            at: 0,
            batch: None,
        });
        self.go(Until::Over).map(|_| ())
    }

    /// Asks for bytes, and returns once the kernel has the first requests. `look` and `wait` say when all are there.
    /// Until then nobody else may use these places in `to`.
    ///
    /// Without `io_uring` this reads all of them.
    pub fn start(&mut self, reads: &[Read], to: &Arc<dyn Memory>) -> Result<()> {
        self.prepare(reads, to)?;
        self.go(if self.uring.is_some() { Until::Started } else { Until::Over }).map(|_| ())
    }

    /// Whether everything that was asked for is there. Never waits, but has to be called for the rest to be asked for.
    pub fn look(&mut self) -> Result<bool> {
        self.go(Until::Now)
    }

    /// Waits until everything is there.
    pub fn wait(&mut self) -> Result<()> {
        self.go(Until::Over).map(|_| ())
    }

    fn prepare(&mut self, reads: &[Read], to: &Arc<dyn Memory>) -> Result<()> {
        self.is_well()?;
        check!(self.running.is_none(), "other reads aren't over");
        check!((to.start() as usize).is_multiple_of(BLOCK as usize), "a buffer doesn't start at a page");
        let pieces = split(reads, MOST, to.len() as u64);
        let Some(pieces) = pieces else { return Err(Error("a read isn't aligned, or leaves its buffer".into())) };
        self.running = Some(Running { to: to.clone(), pieces, at: 0, batch: None });
        Ok(())
    }

    fn is_well(&self) -> Result<()> {
        self.broken.as_ref().map_or(Ok(()), |why| Err(Error(format!("the file can't be read any more: {why}"))))
    }

    /// Goes on with what was asked for. True if it is over.
    fn go(&mut self, until: Until) -> Result<bool> {
        self.is_well()?;
        let Some(mut running) = self.running.take() else { return Ok(true) };
        let over = if self.uring.is_some() {
            self.go_quickly(&mut running, until)
        } else {
            self.go_slowly(&running).map(|()| true)
        };
        match over {
            Ok(false) => self.running = Some(running),
            Ok(true) => {
                before_gpu_sees();
                self.counts.batches += u64::from(!running.pieces.is_empty());
            }
            Err(_) => self.lost |= keep(running),
        }
        over
    }

    /// Whether the disk may still write into the buffer of the reads that failed. Whoever has it has to leave it alone
    /// from then on.
    pub fn has_lost(&self) -> bool {
        self.lost
    }

    /// `read_segments_pread_locked`
    fn go_slowly(&mut self, running: &Running) -> Result<()> {
        for piece in &running.pieces {
            // SAFETY: `split` or `valid_sectors` checked the piece against the buffer, which `running` keeps. Nobody else uses
            // these bytes until the reads are over, as `start` says.
            unsafe {
                read_exact(&self.file, piece.from, running.to.start().add(piece.to as usize), piece.len as usize)
            }
            .map_err(|error| Error(format!("the disk didn't read: {error}")))?;
            self.counts.pieces += 1;
            self.counts.bytes += u64::from(piece.len);
        }
        Ok(())
    }

    /// `read_segments_uring_locked`
    fn go_quickly(&mut self, running: &mut Running, until: Until) -> Result<bool> {
        loop {
            let Some(sent) = &mut running.batch else {
                if running.at == running.pieces.len() {
                    return Ok(true);
                }
                running.batch = Some(self.send(running)?);
                continue;
            };
            if !self.step(sent, until)? {
                return Ok(false);
            }
            let (good, count) = (sent.batch.is_good(), sent.pieces as usize);
            running.batch = None;
            check!(good, "the disk didn't read all bytes");
            let done = &running.pieces[running.at..running.at + count];
            self.counts.bytes += done.iter().map(|piece| u64::from(piece.len)).sum::<u64>();
            running.at += count;
            if until == Until::Started {
                return Ok(running.at == running.pieces.len());
            }
        }
    }

    /// Writes the next requests into the queue.
    fn send(&mut self, running: &Running) -> Result<Sent> {
        let Some(uring) = &self.uring else { return Err(Error("there is no queue".into())) };
        let pieces = &running.pieces[running.at..];
        let pieces = &pieces[..pieces.len().min(uring.entries() as usize)];
        let fillers = if self.fills { fillers_for(pieces.len() as u32, uring.entries()) } else { 0 };
        self.push(pieces, fillers, Some(&running.to), PATIENCE)
    }

    fn push(
        &mut self,
        pieces: &[Read],
        fillers: u32,
        to: Option<&Arc<dyn Memory>>,
        patience: Duration,
    ) -> Result<Sent> {
        let Some(uring) = &mut self.uring else { return Err(Error("there is no queue".into())) };
        if self.next >= FILLER - u64::from(uring.entries()) - 2 {
            self.next = 0;
        }
        let first = self.next + 1;
        self.next += pieces.len() as u64;
        let known = self.room.is_some();
        let is_room = to.zip(self.room.as_ref()).is_some_and(|(to, room)| Arc::ptr_eq(to, room));
        let file = self.file.as_raw_fd();
        let mut fits = true;
        for (piece, name) in pieces.iter().zip(first..) {
            let Some(to) = to else { break };
            let to = to.start().wrapping_add(piece.to as usize);
            let work = Work::Read { file, from: piece.from, to, len: piece.len, buffer: is_room.then_some(0) };
            // SAFETY: `split` or `valid_sectors` checked the buffer bounds. `Running` keeps the buffer until the read
            // is over, and if that never happens, then `go` never gives it back. Nobody else uses these bytes, as
            // `start` says.
            fits &= unsafe { uring.push(work, name) };
        }
        for _ in 0..fillers {
            let work = Work::Read { file, from: 0, to: self.scratch.start(), len: BLOCK, buffer: known.then_some(1) };
            // SAFETY: the scratch has so many bytes, and nobody ever reads them. It lives as long as `self`, or for
            // ever.
            fits &= unsafe { uring.push(work, FILLER) };
        }
        uring.publish();
        let count = pieces.len() as u32;
        let mut sent = Sent {
            batch: Batch::new(pieces, first, fillers),
            pieces: count,
            fillers,
            left: count + fillers,
            taken: 0,
            answered: 0,
            refused: false,
            end: Instant::now() + patience,
            fillers_whole: true,
        };
        if !fits {
            // This can't happen, as all earlier requests have been taken.
            return Err(self.stop(&mut sent, "the queue is full"));
        }
        Ok(sent)
    }

    /// Goes on with a batch. True if all that the kernel took has been answered.
    fn step(&mut self, sent: &mut Sent, until: Until) -> Result<bool> {
        loop {
            let Some(uring) = &mut self.uring else { return Err(Error("there is no queue".into())) };
            if !hear(uring, sent, false) {
                return Err(self.stop(sent, "the kernel answered what nobody asked for"));
            }
            if sent.is_over() {
                self.counts.pieces += u64::from(sent.pieces.min(sent.taken));
                self.counts.fillers += u64::from(sent.taken.saturating_sub(sent.pieces));
                if sent.refused {
                    return Err(self.stop(sent, "the kernel didn't take all reads"));
                }
                return Ok(true);
            }
            let now = Instant::now();
            if now >= sent.end {
                self.counts.timeouts += 1;
                return Err(self.stop(sent, "the disk didn't answer in time"));
            }
            // The first time the kernel gets all requests and waits for all answers in one call, unless something else
            // should go on once the disk has begun.
            let answers = match (until, sent.left, sent.taken) {
                (Until::Now, 0, _) => return Ok(false),
                (Until::Over, 0, taken) => taken - sent.answered,
                (Until::Over, left, 0) => left,
                (Until::Started, 0, _) => return Ok(false),
                _ => 0,
            };
            match uring.enter(sent.left, answers, false, sent.wait_slice(now)) {
                Ok(0) if sent.left > 0 => (sent.refused, sent.left) = (true, 0),
                Ok(count) => {
                    let count = count.min(sent.left);
                    (sent.taken, sent.left) = (sent.taken + count, sent.left - count);
                }
                Err(error)
                    if error.kind() == ErrorKind::Interrupted
                        || matches!(error.raw_os_error(), Some(libc::ETIME | libc::EAGAIN | libc::EBUSY)) =>
                {
                    // Drain any CQEs at the top before checking the original deadline. In particular
                    // never resubmit consumed requests or wait for more than the remaining answers.
                    sent.reconcile(uring.waiting());
                }
                // The kernel may have taken some before it failed. What it took has to be answered, and the rest is
                // over.
                Err(_) if sent.left > 0 => {
                    let all = sent.pieces + sent.fillers;
                    (sent.taken, sent.left, sent.refused) = (all - uring.waiting().min(all), 0, true);
                }
                Err(error) => return Err(self.stop(sent, &format!("the kernel doesn't wait: {error}"))),
            }
        }
    }

    /// Cancels what is on its way, and gives the queues up: `cancel_and_quiesce`. Nothing can be read after this.
    fn stop(&mut self, sent: &mut Sent, why: &str) -> Error {
        self.broken = Some(why.into());
        let Some(mut uring) = self.uring.take() else { return Error(why.into()) };
        // Else the kernel would begin what it hasn't taken as soon as it is asked for anything else.
        uring.take_back();
        sent.left = 0;
        if !sent.is_over() {
            let (pieces, fillers) = (sent.taken.min(sent.pieces), sent.taken.saturating_sub(sent.pieces));
            let names: Vec<u64> = sent.batch.unanswered(pieces as usize).collect();
            let mut asked = 0;
            for name in names {
                // SAFETY: this reads nothing.
                asked += u32::from(unsafe { uring.push(Work::Cancel { name, all: false }, CANCEL) });
            }
            if sent.batch.fillers() > sent.fillers - fillers {
                // SAFETY: this reads nothing.
                asked += u32::from(unsafe { uring.push(Work::Cancel { name: FILLER, all: true }, CANCEL) });
            }
            uring.publish();
            // Whether this helps shows in the answers.
            let _ = uring.enter(asked, 0, false, Duration::ZERO);
            for look in 0..LOOKS {
                let _ = uring.enter(0, 0, true, Duration::ZERO);
                hear(&mut uring, sent, true);
                if sent.is_over() {
                    break;
                }
                if look < LOOKS_AT_ONCE {
                    std::thread::yield_now()
                } else {
                    std::thread::sleep(Duration::from_micros(50))
                }
            }
        }
        if !sent.is_over() {
            // `go` does the same with the buffer that these reads are for.
            forget((self.scratch.clone(), self.room.clone()));
        }
        Error(why.into())
    }

    /// `probe_pad_mod8_locked`: some disks tell of their answers only when there are 8 of them, or after a while. Then
    /// 4 reads take much longer than 8.
    fn probe(&mut self) -> bool {
        let mut time = |count| {
            let start = Instant::now();
            let mut sent = self.push(&[], count, None, PROBE_PATIENCE).ok()?;
            self.step(&mut sent, Until::Over).ok()?;
            sent.fillers_whole.then(|| start.elapsed())
        };
        let mut times = || {
            // The first ones wake the disk up.
            for _ in 0..3 {
                time(TOGETHER)?;
            }
            let mut found = [[Duration::ZERO; 5]; 2];
            for i in 0..5 {
                (found[0][i], found[1][i]) = (time(TOGETHER / 2)?, time(TOGETHER)?);
            }
            Some(found.map(|mut times| {
                times.sort_unstable();
                times[2]
            }))
        };
        times().is_some_and(|[few, many]| is_slow_with_few(few, many))
    }
}

fn valid_sectors(reads: &[Read], file_len: u64, room: u64) -> bool {
    let page = u64::from(BLOCK);
    let mut end = 0;
    for &Read { from, to, len } in reads {
        let offset = from % page;
        let n = u64::from(len);
        if len == 0
            || len > MOST
            || !len.is_multiple_of(SECTOR)
            || !from.is_multiple_of(u64::from(SECTOR))
            || offset != to % page
            || (offset + n > page && (offset != 0 || !len.is_multiple_of(BLOCK)))
            || from.checked_add(n).is_none_or(|e| e > file_len)
            || to < end
            || to.checked_add(n).is_none_or(|e| e > room)
        {
            return false;
        }
        end = to + n;
    }
    true
}

#[cfg(any(test, all(target_os = "linux", target_env = "gnu")))]
fn supports_sectors(mem: u32, offset: u32) -> bool {
    [mem, offset].into_iter().all(|a| a != 0 && SECTOR.is_multiple_of(a))
}

#[cfg(any(test, all(target_os = "linux", target_env = "gnu")))]
fn sector_probe_result(read: std::io::Result<usize>) -> Result<bool> {
    match read {
        Ok(n) if n == SECTOR as usize => Ok(true),
        Ok(n) => Err(Error(format!("short Engram sector probe: {n} of {SECTOR}"))),
        Err(e)
            if matches!(
                e.raw_os_error(),
                Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS | libc::EPERM)
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(Error(format!("Engram sector probe failed: {e}"))),
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn probe_sectors(file: &File) -> Result<bool> {
    use std::os::unix::fs::FileExt;
    // SAFETY: zero is valid for statx and the entire structure is writable.
    let mut info: libc::statx = unsafe { std::mem::zeroed() };
    // SAFETY: query the same live fd used for io_uring via an empty C string.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_statx,
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            &raw mut info,
        )
    };
    if rc != 0
        || info.stx_mask & libc::STATX_DIOALIGN == 0
        || !supports_sectors(info.stx_dio_mem_align, info.stx_dio_offset_align)
    {
        return Ok(false);
    }
    #[repr(align(4096))]
    struct Aligned([u8; BLOCK as usize]);
    let mut probe = Aligned([0; BLOCK as usize]);
    let n = SECTOR as usize;
    sector_probe_result(file.read_at(&mut probe.0[n..2 * n], u64::from(SECTOR)))
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn probe_sectors(_: &File) -> Result<bool> {
    Ok(false)
}

/// `should_enable_pad_mod8`
fn is_slow_with_few(few: Duration, many: Duration) -> bool {
    few > Duration::from_micros(80) && many > Duration::ZERO && 2 * few > 5 * many
}

/// Gives the reads up, but not their buffer if the disk may still write there. Then this is true.
fn keep(running: Running) -> bool {
    let lost = running.batch.is_some_and(|sent| !sent.is_over());
    if lost {
        forget(running.to);
    }
    lost
}

impl Drop for Reader {
    fn drop(&mut self) {
        if let Some(mut running) = self.running.take() {
            if let Some(sent) = &mut running.batch {
                self.stop(sent, "nobody waits any more");
            }
            keep(running);
        }
    }
}

/// Reads `len` bytes: `pread_exact`.
///
/// # Safety
///
/// The bytes from `to` on may be written, and nobody else uses them meanwhile.
pub(crate) unsafe fn read_exact(file: &File, from: u64, to: *mut u8, len: usize) -> std::io::Result<()> {
    let mut done = 0;
    while done < len {
        let at = i64::try_from(from + done as u64).map_err(|_| ErrorKind::InvalidInput)?;
        // SAFETY: the rest of the bytes is inside of what the caller vouches for.
        let got = unsafe { libc::pread(file.as_raw_fd(), to.add(done).cast(), len - done, at) };
        match got {
            0 => return Err(ErrorKind::UnexpectedEof.into()),
            1.. => done += got as usize,
            _ => {
                let error = std::io::Error::last_os_error();
                if error.kind() != ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }
    Ok(())
}

/// Several readers of one file, as one thread can't ask for as much as the disk can read: `ReadRings`.
pub struct Readers {
    readers: Vec<Reader>,
}

/// `kDefaultReadRings`
pub const READERS: usize = 4;

impl Readers {
    /// Opens the file once, and up to `READERS` times if that works.
    pub fn open(path: &Path, room: &Arc<dyn Memory>) -> Result<Self> {
        let mut readers = vec![Reader::open(path, room)?];
        readers.extend((1..READERS).map_while(|_| Reader::open(path, room).ok()));
        Ok(Self { readers })
    }

    /// As `open`, with one registration per worker. The caller keeps the
    /// rooms in this order, even for readers using unregistered I/O.
    pub fn open_separate(path: &Path, rooms: &[Arc<dyn Memory>; READERS]) -> Result<Self> {
        let mut readers = vec![Reader::open(path, &rooms[0])?];
        readers.extend(rooms[1..].iter().map_while(|room| Reader::open(path, room).ok()));
        Ok(Self { readers })
    }

    /// How many parts `read` takes at most.
    pub fn count(&self) -> usize {
        self.readers.len()
    }

    /// What holds for one reader holds for all: it's the same file.
    pub fn any(&self) -> &Reader {
        &self.readers[0]
    }

    /// Read-only inspection of the available submitters and their counters.
    pub fn all(&self) -> &[Reader] {
        &self.readers
    }

    /// The first reader, for what doesn't need several.
    pub fn first(&mut self) -> &mut Reader {
        &mut self.readers[0]
    }

    /// A lane can use sector reads only when every descriptor passed its probe.
    pub fn enable_sectors(&mut self) -> Result<bool> {
        for reader in &mut self.readers {
            if !reader.enable_sectors()? {
                self.readers.iter_mut().for_each(|r| r.sectors = false);
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// As `Reader::has_lost`.
    pub fn has_lost(&self) -> bool {
        self.readers.iter().any(Reader::has_lost)
    }

    /// Reads all parts at once, each with a reader of its own. If one of them fails, then the first reader reads
    /// everything again. But if the disk may still write into the buffer, then nothing is read any more: all readers
    /// share it.
    pub fn read(&mut self, parts: &[&[Read]], to: &Arc<dyn Memory>) -> Result<()> {
        self.read_with(parts, to, |_| {})
    }

    /// As `read`, with a setup hook on each extra submitter (indices start at 0). Never touches the calling thread.
    pub fn read_with(&mut self, parts: &[&[Read]], to: &Arc<dyn Memory>, setup: impl Fn(usize) + Sync) -> Result<()> {
        let mut jobs = [&[][..]; READERS];
        check!(parts.len() <= jobs.len(), "{} parts are too many", parts.len());
        let jobs = &mut jobs[..parts.len()];
        jobs.copy_from_slice(parts);
        self.run_lanes(jobs, setup, || (), |_, reader, reads, _| reader.read(reads, to))
    }

    /// One group of submitters for an entire job, even when each uses its part of the slab many times.
    /// The caller gets the progress callback. Helpers get a no-op. Each job must stay in its own range
    /// and be repeatable from the beginning on the primary reader after all submitters have joined.
    pub fn run_lanes<T: Send>(
        &mut self,
        jobs: &mut [T],
        setup: impl Fn(usize) + Sync,
        beat: impl Fn(),
        run: impl Fn(usize, &mut Reader, &mut T, &dyn Fn()) -> Result<()> + Sync,
    ) -> Result<()> {
        check!(jobs.len() <= self.readers.len(), "{} parts are too many", jobs.len());
        check!(!self.has_lost(), "the disk may still write into the buffer");
        let Some((own, rest)) = jobs.split_first_mut() else { return Ok(()) };
        let (first, others) = self.readers.split_first_mut().expect("at least one reader");
        let done = std::thread::scope(|scope| {
            let (run, setup) = (&run, &setup);
            let threads = others.iter_mut().zip(rest).enumerate().map(|(i, (reader, job))| {
                scope.spawn(move || {
                    setup(i);
                    run(i + 1, reader, job, &|| ())
                })
            });
            let threads: Vec<_> = threads.collect();
            let own = run(0, first, own, &beat);
            let one = |thread: ScopedJoinHandle<'_, _>| {
                thread.join().unwrap_or_else(|_| Err(Error("a thread that reads has ended".into())))
            };
            threads.into_iter().map(one).fold(own, Result::and)
        });
        let Err(error) = done else { return Ok(()) };
        // Never hide a short sector read behind the single-reader retry.
        if self.any().sectors_enabled() {
            return Err(error);
        }
        check!(!self.has_lost(), "{error}, and may still write into the buffer");
        jobs.iter_mut().enumerate().try_for_each(|(i, job)| run(i, self.first(), job, &beat))
    }
}

/// Goes through all answers. False if one is of nothing that was asked for.
fn hear(uring: &mut Uring, sent: &mut Sent, cancelled: bool) -> bool {
    let mut known = true;
    while let Some(answer) = uring.next_answer() {
        if cancelled && answer.name == CANCEL {
            continue;
        }
        match sent.batch.hear(answer) {
            Heard::Unknown => known = false,
            heard => {
                sent.answered += 1;
                sent.fillers_whole &= heard != Heard::Filler || answer.got == BLOCK;
            }
        }
    }
    known
}

#[cfg(test)]
mod wait_tests {
    use super::*;

    #[test]
    fn sector_probe_distinguishes_unsupported_from_io_failure() {
        assert!(supports_sectors(512, 512));
        assert!(supports_sectors(64, 512));
        for bad in [0, 384, 1024, 4096] {
            assert!(!supports_sectors(bad, 512));
            assert!(!supports_sectors(512, bad));
        }
        assert!(sector_probe_result(Ok(512)).unwrap());
        for errno in [libc::EINVAL, libc::EOPNOTSUPP, libc::ENOSYS, libc::EPERM] {
            assert!(!sector_probe_result(Err(std::io::Error::from_raw_os_error(errno))).unwrap());
        }
        assert!(sector_probe_result(Ok(0)).is_err());
        assert!(sector_probe_result(Ok(511)).is_err());
        assert!(sector_probe_result(Err(std::io::Error::from_raw_os_error(libc::EIO))).is_err());
    }

    #[test]
    fn sectors_preserve_page_displacements_and_bound_both_endpoints() {
        let read = |from, to, len| Read { from, to, len };
        let good = [read(7680, 3584, 512), read(8192, 4096, 8192)];
        assert!(valid_sectors(&good, 16384, 12288));
        assert!(!valid_sectors(&good, 16383, 12288));
        assert!(!valid_sectors(&good, 16384, 12287));
        assert!(split(&good, MOST, 12288).is_none());
        assert!(!valid_sectors(&[good[0], good[0]], 16384, 12288));
        for r in [
            read(0, 0, 0),
            read(0, 0, 511),
            read(512, 0, 512),
            read(1, 1, 512),
            read(3584, 3584, 1024),
            read(0, 0, 4608),
            read(0, 0, MOST + BLOCK),
            read(u64::MAX - 511, 3584, 512),
            read(3584, u64::MAX - 511, 512),
        ] {
            assert!(!valid_sectors(&[r], u64::MAX, u64::MAX), "{r:?}");
        }
    }

    #[test]
    fn sector_failure_does_not_retry_or_publish_short_reads() {
        let path = std::env::temp_dir().join(format!("reader-sector-{}", std::process::id()));
        let file = std::fs::File::create_new(&path).unwrap();
        file.set_len(4096).unwrap();
        let buffer: Arc<dyn Memory> = Arc::new(Pages::new(4096, 0).unwrap());
        let mut readers = Readers::open(&path, &buffer).unwrap();
        let primary = readers.first();
        // Exercise the production bounds and completion path with the host
        // reader even where the real descriptor cannot support io_uring.
        primary.file = File::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        primary.uring = None;
        let r = [Read {
            from: 512,
            to: 512,
            len: 512,
        }];
        assert!(!primary.enable_sectors().unwrap());
        assert!(primary.read_sectors(&r, &buffer).is_err());
        primary.sectors = true;
        assert!(primary.read(&r, &buffer).is_err());
        primary.read_sectors(&r, &buffer).unwrap();
        assert_eq!(primary.counts().bytes, 512);
        file.set_len(513).unwrap();
        let mut calls = [0];
        let result = readers.run_lanes(
            &mut calls,
            |_| (),
            || (),
            |_, reader, calls, _| {
                *calls += 1;
                reader.read_sectors(&r, &buffer)
            },
        );
        assert!(result.is_err());
        assert_eq!(calls, [1]);
        assert_eq!(readers.any().counts().bytes, 512);
    }

    #[test]
    fn lane_retry_joins_helpers_and_requires_a_quiescent_slab() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let path = std::env::temp_dir().join(format!("reader-lanes-{}", std::process::id()));
        std::fs::File::create_new(&path).unwrap();
        let buffer: Arc<dyn Memory> = Arc::new(Pages::new(65536, 0).unwrap());
        let mut readers = Readers::open(&path, &buffer).unwrap();
        std::fs::remove_file(path).unwrap();
        let caller = std::thread::current().id();
        for lost in [false, true] {
            let helpers = AtomicUsize::new(0);
            let mut counts = [0; READERS];
            let done = readers.run_lanes(
                &mut counts,
                |_| (),
                || (),
                |i, reader, calls, _| {
                    *calls += 1;
                    if *calls == 2 {
                        assert_eq!(std::thread::current().id(), caller);
                        assert_eq!(helpers.load(Ordering::Relaxed), READERS - 1);
                    } else if i > 0 {
                        helpers.fetch_add(1, Ordering::Relaxed);
                        if i == 1 {
                            reader.lost = lost;
                            return Err(Error("injected read error".into()));
                        }
                    }
                    Ok(())
                },
            );
            assert_eq!(done.is_err(), lost);
            assert_eq!(counts, [if lost { 1 } else { 2 }; READERS]);
        }
    }

    #[test]
    fn rechecks_never_extend_the_deadline_or_resubmit_accepted_reads() {
        let now = Instant::now();
        let mut sent = Sent {
            batch: Batch::new(&[], 1, DEPTH),
            pieces: 0,
            fillers: DEPTH,
            left: DEPTH,
            taken: 0,
            answered: 0,
            refused: false,
            end: now + PATIENCE,
            fillers_whole: true,
        };
        assert_eq!(sent.wait_slice(now), CQ_RECHECK);
        for remaining in (0..=DEPTH).rev() {
            sent.reconcile(remaining);
            sent.reconcile(remaining);
            assert_eq!(sent.taken, DEPTH - remaining);
            assert_eq!(sent.left, remaining);
            assert!(!sent.is_over());
            sent.answered = sent.taken;
            assert_eq!(sent.is_over(), remaining == 0);
        }
        let tail = Duration::from_micros(53);
        assert_eq!(sent.wait_slice(sent.end - tail), tail);
        assert_eq!(sent.wait_slice(sent.end), Duration::ZERO);
        assert_eq!(sent.end, now + PATIENCE);
    }
}
