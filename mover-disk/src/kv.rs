//! The file for parked conversations, one for each rank: what `Store` in `ds41_nvme_kv_store.hpp` does with the disk,
//! and the threads that read from it, `Reader` in `ds41_nvme_kv_tier.hpp`.
//!
//! What the file holds where is decided by the Rattle package `store`. Here are only its bytes. Everything that is read
//! or written starts at a multiple of 4096 and is as long.

use crate::check;
use crate::crc::{BLOCK, block_crc};
use crate::error::{During, Error, Result};
use crate::memory::{Memory, Pages, before_gpu_sees, bytes};
use crate::reader::read_exact;
use std::collections::VecDeque;
use std::fs::{DirBuilder, File, Permissions, TryLockError};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// What everything has to be a multiple of: `kSectorBytes`.
pub const SECTOR: usize = 4096;
/// Where the first block is, behind the lists: `kDataOffset`.
pub const BLOCKS_AT: u64 = 17 << 20;
/// Threads that read blocks: `read_threads` of `TierConfig`.
pub const READERS: usize = 4;

/// The file of one rank. Nobody else can open it as long as this lives.
pub struct KvFile {
    file: File,
    path: PathBuf,
    len: u64,
}

/// A buffer whose bytes start at a multiple of 4096.
pub struct Sectors(Pages);

impl Sectors {
    /// `len` bytes, all 0.
    pub fn new(len: usize) -> Result<Self> {
        check!(len.is_multiple_of(SECTOR), "{len} bytes aren't whole sectors");
        Ok(Self(Pages::new(len, 0)?))
    }
}

impl std::ops::Deref for Sectors {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: only `self` leads to these pages, and it is borrowed.
        unsafe { bytes(&self.0, 0..self.0.len()) }
    }
}

impl std::ops::DerefMut for Sectors {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: only `self` leads to these pages, and nobody else borrows it.
        unsafe { crate::memory::bytes_mut(&self.0, 0..self.0.len()) }
    }
}

/// Makes sure that a directory is there which only this user can enter: `make_dirs` and `ensure_private_dir`.
fn private(directory: &Path) -> Result<()> {
    let plain = directory.is_absolute() && !directory.components().any(|part| part == Component::ParentDir);
    check!(plain, "the directory must be an absolute path without '..'");
    let mut builder = DirBuilder::new();
    let shown = directory.display();
    builder.mode(0o700).recursive(true).create(directory).during(format!("can't make {shown}"))?;
    let found = std::fs::symlink_metadata(directory).during(format!("can't look at {shown}"))?;
    check!(found.is_dir(), "{shown} is no directory");
    check!(found.uid() == user(), "{shown} belongs to somebody else");
    check!(found.mode() & 0o077 == 0, "others can enter {shown}");
    Ok(())
}

fn user() -> u32 {
    // SAFETY: this only reads a number, and can't fail.
    unsafe { libc::geteuid() }
}

impl KvFile {
    /// Opens the file of `rank`, or makes an empty one. It will get `len` bytes, and `spare` bytes of the disk have to
    /// be free beside it. Fails if somebody else could read it or has it open.
    pub fn open(directory: &Path, rank: u32, len: u64, spare: u64) -> Result<Self> {
        check!(len > BLOCKS_AT && len.is_multiple_of(BLOCK as u64), "a file of {len} bytes has no whole blocks");
        private(directory)?;
        let path = directory.join(format!("rank{rank}.kv"));
        let open = |flags| {
            let mut options = File::options();
            options.read(true).write(true).create(true).mode(0o600).custom_flags(libc::O_NOFOLLOW | flags).open(&path)
        };
        #[cfg(target_os = "linux")]
        let direct_flag = libc::O_DIRECT;
        #[cfg(not(target_os = "linux"))]
        let direct_flag = 0;
        let file = match open(direct_flag) {
            Err(error) if matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP)) => open(0),
            found => found,
        };
        let shown = path.display();
        let file = file.during(format!("can't open {shown}"))?;
        let found = file.metadata().during(format!("can't look at {shown}"))?;
        check!(
            found.is_file() && found.uid() == user() && found.nlink() == 1,
            "{shown} is no private file of this user"
        );
        if found.mode() & 0o777 != 0o600 {
            file.set_permissions(Permissions::from_mode(0o600)).during(format!("can't make {shown} private"))?;
        }
        file.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => Error(format!("{shown} is in use by another process")),
            TryLockError::Error(error) => Error(format!("can't lock {shown}: {error}")),
        })?;
        let free = free_bytes(&file).during(format!("can't look at the disk of {shown}"))? + 512 * found.blocks();
        let needed = len.saturating_add(spare);
        check!(free >= needed, "the disk has {} GiB free, but the file needs {}", free >> 30, needed >> 30);
        Ok(Self { file, path, len })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How many blocks the file has room for.
    pub fn blocks(&self) -> u32 {
        ((self.len - BLOCKS_AT) / BLOCK as u64).try_into().unwrap_or(u32::MAX)
    }

    /// Bytes that the file has now. If it isn't `len`, then it needs `empty`.
    pub fn found(&self) -> Result<u64> {
        Ok(self.file.metadata().during("can't look at the file")?.len())
    }

    /// Throws everything away and takes all the room that the file needs: `format`, but for its first sector.
    pub fn empty(&self) -> Result<()> {
        self.file.set_len(0).during("can't empty the file")?;
        #[cfg(target_os = "linux")]
        {
            let len = i64::try_from(self.len).during("the file is too long")?;
            // SAFETY: this only uses numbers.
            let failed = unsafe { libc::posix_fallocate(self.file.as_raw_fd(), 0, len) };
            if failed != 0 {
                let _ = self.file.set_len(0);
                return Err(Error(format!("no room for the file: {}", std::io::Error::from_raw_os_error(failed))));
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.file.set_len(self.len).during("no room for the file")?;
        }
        self.sync()
    }

    /// Goes on once the disk has everything: `fdatasync`.
    pub fn sync(&self) -> Result<()> {
        self.file.sync_data().during("the disk didn't take everything")
    }

    fn check(&self, at: u64, bytes: &[u8]) -> Result<()> {
        let end = at.checked_add(bytes.len() as u64);
        let fits = end.is_some_and(|end| end <= self.len) && at.is_multiple_of(SECTOR as u64);
        let whole = bytes.len().is_multiple_of(SECTOR) && (bytes.as_ptr() as usize).is_multiple_of(SECTOR);
        check!(fits && whole, "{} bytes at {at} aren't whole sectors of the file", bytes.len());
        Ok(())
    }

    /// Reads from one of the lists.
    pub fn read(&self, at: u64, to: &mut Sectors) -> Result<()> {
        self.check(at, to)?;
        self.file.read_exact_at(to, at).during("the disk didn't read")
    }

    /// Writes to one of the lists.
    pub fn write(&self, at: u64, from: &[u8]) -> Result<()> {
        self.check(at, from)?;
        self.file.write_all_at(from, at).during("the disk didn't write")
    }

    /// Where byte `at` of a block is: `data_offset`.
    fn place(&self, block: u32, at: usize) -> Result<u64> {
        check!(block < self.blocks() && at <= BLOCK, "there is no byte {at} of block {block}");
        Ok(BLOCKS_AT + u64::from(block) * BLOCK as u64 + at as u64)
    }

    /// Writes a part of a block: `write_piece`. A writer that has to go slowly writes one part after the other.
    pub fn write_block(&self, block: u32, at: usize, from: &[u8]) -> Result<()> {
        check!(from.len() <= BLOCK - at.min(BLOCK), "a block has no room for {} bytes at {at}", from.len());
        self.write(self.place(block, at)?, from)
    }

    /// Writes zeros over `len` bytes of a block from `at` on.
    pub fn erase(&self, block: u32, at: usize, len: usize) -> Result<()> {
        static NOTHING: Block = Block([0; BLOCK]);
        check!(len <= BLOCK, "a block has no {len} bytes");
        self.write_block(block, at, &NOTHING.0[..len])
    }

    /// Reads a block, and checks its sums.
    ///
    /// # Safety
    ///
    /// The bytes from `to` on may be written, and nobody else uses them meanwhile.
    unsafe fn read_block(&self, block: u32, sums: &[u32; 4], to: *mut u8) -> Result<()> {
        let at = self.place(block, 0)?;
        // SAFETY: the caller vouches for a block of bytes from `to` on.
        unsafe { read_exact(&self.file, at, to, BLOCK) }.during("the disk didn't read")?;
        // SAFETY: as above. All of these bytes were just written.
        let found = block_crc(unsafe { &*to.cast::<[u8; BLOCK]>() });
        check!(found == *sums, "block {block} isn't what was written");
        Ok(())
    }
}

#[repr(align(4096))]
struct Block([u8; BLOCK]);

fn free_bytes(file: &File) -> std::io::Result<u64> {
    // SAFETY: the struct is plain numbers.
    let mut found: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `found` is a `struct statvfs`.
    if unsafe { libc::fstatvfs(file.as_raw_fd(), &mut found) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    u64::from(found.f_bavail).checked_mul(u64::from(found.f_frsize)).ok_or(ErrorKind::InvalidData.into())
}

/// Threads that read blocks and check them.
///
/// A thread that hangs in a read is left alone. It owns the file and the buffer, so both stay as long as it needs them.
pub struct BlockReaders {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// There is something to read, or it is all over.
    more: Condvar,
    /// All was read.
    done: Condvar,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Task>,
    /// What waits, and what is being read.
    open: usize,
    failed: Option<Error>,
    /// Nobody waits for the threads any more.
    stops: bool,
}

struct Task {
    file: Arc<KvFile>,
    block: u32,
    sums: [u32; 4],
    to: Arc<dyn Memory>,
    at: usize,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn run(&self) {
        loop {
            let state = self.more.wait_while(self.state(), |state| !state.stops && state.waiting.is_empty());
            let mut state = state.unwrap_or_else(PoisonError::into_inner);
            let Some(task) = state.waiting.pop_front() else { return };
            let skips = state.failed.is_some() || state.stops;
            drop(state);
            // SAFETY: `start` checked that the block is inside of the buffer, which the task keeps, and that the parts
            // of a batch are apart. Nobody else uses them until the batch is over, as `start` says.
            let read = if skips { Ok(()) } else { unsafe { task.read() } };
            let mut state = self.state();
            if let Err(error) = read {
                state.failed.get_or_insert(error);
            }
            state.open -= 1;
            if state.open == 0 {
                self.done.notify_all();
            }
        }
    }
}

impl Task {
    /// # Safety
    ///
    /// The buffer has room for a block at `at`, and nobody else uses that meanwhile.
    unsafe fn read(&self) -> Result<()> {
        // SAFETY: the caller vouches for it.
        unsafe { self.file.read_block(self.block, &self.sums, self.to.start().add(self.at)) }
    }
}

impl BlockReaders {
    pub fn new() -> Result<Self> {
        let mut readers = Self { shared: Arc::default(), threads: Vec::new() };
        for _ in 0..READERS {
            let shared = readers.shared.clone();
            let thread = std::thread::Builder::new().name("kv-read".into()).spawn(move || shared.run());
            readers.threads.push(thread.during("no thread to read blocks")?);
        }
        Ok(readers)
    }

    /// Reads blocks, one behind the other, into `to` from `at` on. Each has the sums that it was written with. `wait`
    /// says when all are there. Until then nobody else may use that part of `to`.
    pub fn start(
        &mut self,
        file: &Arc<KvFile>,
        blocks: &[(u32, [u32; 4])],
        to: &Arc<dyn Memory>,
        at: usize,
    ) -> Result<()> {
        let fits =
            blocks.len().checked_mul(BLOCK).and_then(|len| len.checked_add(at)).is_some_and(|end| end <= to.len());
        check!(fits && (to.start() as usize + at).is_multiple_of(SECTOR), "{} blocks don't fit there", blocks.len());
        let mut state = self.shared.state();
        check!(state.open == 0 && !state.stops, "other blocks are still being read");
        state.failed = None;
        state.open = blocks.len();
        let places = (at..).step_by(BLOCK);
        let task = |(&(block, sums), at)| Task { file: file.clone(), block, sums, to: to.clone(), at };
        state.waiting.extend(blocks.iter().zip(places).map(task));
        self.shared.more.notify_all();
        Ok(())
    }

    /// Waits until all blocks are there and are what was written. If that takes longer than `end`, then the threads are
    /// given up, and nothing can be read any more.
    pub fn wait(&mut self, end: Instant) -> Result<()> {
        let left = end.saturating_duration_since(Instant::now());
        let state = self.shared.done.wait_timeout_while(self.shared.state(), left, |state| state.open > 0);
        let (mut state, _) = state.unwrap_or_else(PoisonError::into_inner);
        if state.open > 0 {
            state.stops = true;
            self.shared.more.notify_all();
            return Err(Error("the disk didn't read the blocks in time".into()));
        }
        before_gpu_sees();
        state.failed.take().map_or(Ok(()), Err)
    }

    /// Whether `wait` would return at once.
    pub fn is_over(&self) -> bool {
        self.shared.state().open == 0
    }
}

impl Drop for BlockReaders {
    fn drop(&mut self) {
        self.shared.state().stops = true;
        self.shared.more.notify_all();
        let end = Instant::now() + std::time::Duration::from_secs(1);
        while Instant::now() < end && !self.threads.iter().all(|thread| thread.is_finished()) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for thread in self.threads.drain(..).filter(|thread| thread.is_finished()) {
            let _ = thread.join();
        }
    }
}
