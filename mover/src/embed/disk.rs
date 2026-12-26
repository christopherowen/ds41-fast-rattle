//! Small batches of verified cold rows. The Reader owns the registered
//! scratch allocation and handles cancellation before it can be reused.
use mover_disk::memory::{Memory, Pages, bytes};
use mover_disk::reader::Reader;
use mover_disk::rules::{BLOCK, Read};
use std::fs::File;
use std::io::{Error, Result};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;

const PAGE: u64 = BLOCK as u64;
pub(super) const BATCH: usize = 256;
const WINDOW: usize = (super::ROW + BLOCK as usize - 1).next_multiple_of(BLOCK as usize);

pub(super) struct Disk {
    pub reader: Reader,
    room: Arc<dyn Memory>,
    start: u64,
    end: u64,
    reads: Vec<Read>,
    offsets: Vec<usize>,
}

impl Disk {
    pub fn new(file: &File, start: u64, end: u64) -> Result<Self> {
        // Reopen the checked inode, never a potentially replaced pack path.
        let dir = if cfg!(target_os = "linux") {
            "/proc/self/fd"
        } else {
            "/dev/fd"
        };
        let path = Path::new(dir).join(file.as_raw_fd().to_string());
        let room: Arc<dyn Memory> = Arc::new(Pages::new(BATCH * WINDOW, 0).map_err(Error::other)?);
        let reader = Reader::open(&path, &room).map_err(Error::other)?;
        if reader.len() < end || !end.is_multiple_of(PAGE) || start >= end {
            return Err(Error::other("bad embed.weight file range"));
        }
        Ok(Self {
            reader,
            room,
            start,
            end,
            reads: Vec::with_capacity(BATCH),
            offsets: Vec::with_capacity(BATCH),
        })
    }

    // Sorted misses make consecutive or overlapping windows a single
    // contiguous request. Reader::read splits again at the device limit.
    pub fn read(&mut self, tokens: &[usize]) -> Result<Complete<'_>> {
        if self.reader.has_lost() {
            return Err(Error::other("embedding reader lost its I/O buffer"));
        }
        if tokens.len() > BATCH || !tokens.is_sorted() {
            return Err(Error::other("bad embedding batch"));
        }
        self.reads.clear();
        self.offsets.clear();
        let mut dest = 0;
        for &token in tokens {
            let begin = self.start + (token * super::ROW) as u64;
            let from = begin / PAGE * PAGE;
            let end = (begin + super::ROW as u64).next_multiple_of(PAGE);
            if end > self.end {
                return Err(Error::other("short embed.weight"));
            }
            let read = match self.reads.last_mut() {
                Some(last) if last.from + u64::from(last.len) >= from => {
                    last.len = (end - last.from) as u32;
                    last
                }
                _ => {
                    self.reads.push(Read {
                        from,
                        len: (end - from) as u32,
                        to: dest,
                    });
                    self.reads.last_mut().unwrap()
                }
            };
            self.offsets.push((read.to + begin - read.from) as usize);
            dest = read.to + u64::from(read.len);
        }
        self.reader
            .read(&self.reads, &self.room)
            .map_err(Error::other)?;
        Ok(Complete {
            room: &*self.room,
            offsets: &self.offsets,
        })
    }
}

pub(super) struct Complete<'a> {
    room: &'a dyn Memory,
    offsets: &'a [usize],
}

impl Complete<'_> {
    pub fn row(&self, n: usize) -> &[u8] {
        let start = self.offsets[n];
        // SAFETY: Complete is issued only after successful completion of
        // every piece. Its borrow prevents any further reads into this
        // private, initialized allocation until all slices are released.
        unsafe { bytes(self.room, start..start + super::ROW) }
    }
}
