//! Notes for the test programs, by which a late exchange can be explained: when each rank asked, when it had its own
//! rows, when the exchange was over, how long its threads had to wait for a processor, and how long the program itself
//! took for its results.

#![forbid(unsafe_code)]

use crate::error::{During, Result};
use crate::store::Store;
use std::ffi::OsString;
use std::fs::File;
use std::io::Write;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct Clock {
    file: Option<File>,
    results: u128,
}

/// Microseconds since 1970, so that several processes can be compared.
fn micros(time: SystemTime) -> u128 {
    time.duration_since(UNIX_EPOCH).map_or(0, |since| since.as_micros())
}

/// How long the process's own thread and those of the two layers have waited for a processor so far, in microseconds.
fn waited() -> [u64; 3] {
    let mut all = [0; 3];
    let Ok(threads) = std::fs::read_dir("/proc/self/task") else { return all };
    for thread in threads.flatten().map(|thread| thread.path()) {
        let read = |name| std::fs::read_to_string(thread.join(name)).unwrap_or_default();
        let is_own = thread.file_name().is_some_and(|name| *name == *std::process::id().to_string());
        let which = match read("comm").trim() {
            "engram-1" => 1,
            "engram-14" => 2,
            _ if is_own => 0,
            _ => continue,
        };
        // The time on a processor, the time that it could have run but didn't, and how often it ran.
        let nanos = read("schedstat").split_whitespace().nth(1).and_then(|nanos| nanos.parse::<u64>().ok());
        all[which] = nanos.unwrap_or(0) / 1000;
    }
    all
}

impl Clock {
    /// Notes go to this file, if there is one.
    pub fn new(file: Option<OsString>) -> Result<Self> {
        Ok(Self { file: file.map(File::create).transpose().during("notes")?, results: 0 })
    }

    /// The program has been busy with its results since then.
    pub fn count(&mut self, since: Instant) {
        self.results += since.elapsed().as_micros();
    }

    /// The fetch of line `number` is over, or has failed.
    pub fn note(&mut self, number: u32, store: &Store) -> Result<()> {
        let Some(file) = &mut self.file else { return Ok(()) };
        let (asked, had) = store.times();
        let [own, early, late] = waited();
        let (asked, had, now) = (micros(asked), had.map_or(0, micros), micros(SystemTime::now()));
        writeln!(file, "{number} {asked} {had} {now} {own} {early} {late} {}", self.results).during("notes")
    }
}
