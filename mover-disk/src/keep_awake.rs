//! Keeps the disk and the CPUs from going to sleep: `EngramApstKeepalive` and `CpuDmaLatencyGuard`.

use crate::check;
use crate::error::{Error, Result};
use crate::memory::{Memory, Pages};
use crate::reader::{open_direct, read_exact};
use crate::rules::BLOCK;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the disk may be idle: `kDefaultApstIntervalMs`. After 25 ms its next answer takes 1.3 ms longer, and after
/// 120 ms 10 ms longer.
pub const EVERY: Duration = Duration::from_millis(7);
/// How long to wait for a last read before the thread is left alone with it.
const PATIENCE: Duration = Duration::from_secs(1);

/// Reads the first page of a file again and again, around the cache.
pub struct KeepAwake {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    stops: Mutex<bool>,
    changed: Condvar,
    reads: AtomicU64,
    failures: AtomicU64,
}

impl KeepAwake {
    /// Fails if the file can't be opened or has less than a page.
    pub fn start(path: &Path) -> Result<Self> {
        let (file, _) = open_direct(path)?;
        let len = file.metadata().map_err(|error| Error(format!("{}: {error}", path.display())))?.len();
        check!(len >= u64::from(BLOCK), "{} has no whole page", path.display());
        let page = Pages::new(BLOCK as usize, 0)?;
        let shared = Arc::new(Shared::default());
        let theirs = shared.clone();
        let thread = std::thread::Builder::new().name("keep-awake".into()).spawn(move || theirs.run(&file, &page));
        let thread = thread.map_err(|error| Error(format!("no thread to keep the disk awake: {error}")))?;
        Ok(Self { shared, thread: Some(thread) })
    }

    /// How many reads went well, and how many didn't.
    pub fn counts(&self) -> (u64, u64) {
        (self.shared.reads.load(Relaxed), self.shared.failures.load(Relaxed))
    }
}

impl Shared {
    fn run(&self, file: &File, page: &Pages) {
        loop {
            // SAFETY: the page belongs to this thread alone.
            let read = unsafe { read_exact(file, 0, page.start(), page.len()) };
            (if read.is_ok() { &self.reads } else { &self.failures }).fetch_add(1, Relaxed);
            let stops = self.stops.lock().unwrap_or_else(PoisonError::into_inner);
            let stops = self.changed.wait_timeout_while(stops, EVERY, |stops| !*stops);
            if *stops.unwrap_or_else(PoisonError::into_inner).0 {
                return;
            }
        }
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        *self.shared.stops.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.shared.changed.notify_all();
        let Some(thread) = self.thread.take() else { return };
        let end = Instant::now() + PATIENCE;
        while !thread.is_finished() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(1));
        }
        // A thread that hangs in a read owns all that it uses.
        if thread.is_finished() {
            let _ = thread.join();
        }
    }
}

/// Asks the CPUs to wake up at once, as long as the result lives. Only some users may do that, so it may be nothing.
pub fn quick_cpus() -> Option<File> {
    let mut device = File::options().write(true).open("/dev/cpu_dma_latency").ok()?;
    // The longest time to wake up, in microseconds.
    device.write_all(&0i32.to_ne_bytes()).ok()?;
    Some(device)
}
