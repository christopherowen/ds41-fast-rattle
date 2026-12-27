#![cfg_attr(not(target_os = "linux"), allow(dead_code))]
//! The kernel's queues for reads, `io_uring`, without a library: `init_ring_locked` and `close_ring_locked` of
//! `RawUringEngramReader`.
//!
//! Both queues lie in memory that the kernel shares. All that is read or written there goes through atomics.

use crate::memory::Memory;
use crate::rules::Answer;
#[cfg(target_os = "linux")]
use std::ffi::c_void;
use std::io::{Error, ErrorKind, Result};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(not(target_os = "linux"))]
use std::os::fd::{AsRawFd, OwnedFd};
#[cfg(target_os = "linux")]
use std::ptr::{NonNull, null, null_mut};
#[cfg(not(target_os = "linux"))]
use std::ptr::{NonNull, null_mut};
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::time::Duration;

/// `struct io_sqring_offsets` and `struct io_cqring_offsets`: where the words of a queue are. The seventh is the start
/// of the numbers for the one, and the sixth is that of the answers for the other.
type Places = [u32; 10];

/// `struct io_uring_params`
#[repr(C)]
#[derive(Default)]
struct Parameters {
    entries: u32,
    answers: u32,
    flags: u32,
    cpu: u32,
    idle: u32,
    features: u32,
    other: u32,
    reserved: [u32; 3],
    asked: Places,
    answered: Places,
}

/// `struct io_uring_getevents_arg`
#[repr(C)]
struct Until {
    signals: u64,
    signals_len: u32,
    least_wait: u32,
    time: *const libc::timespec,
}

const _: () = assert!(size_of::<Parameters>() == 120 && size_of::<Until>() == 24);

const HEAD: usize = 0;
const TAIL: usize = 1;
const MASK: usize = 2;
const NUMBERS: usize = 6;
const ANSWERS: usize = 5;
/// Words of `struct io_uring_sqe`, and of `struct io_uring_cqe`.
const REQUEST: u32 = 16;
const ANSWER: u32 = 4;
/// `IORING_FEAT_SINGLE_MMAP` and `IORING_FEAT_EXT_ARG`. Linux has them since 5.4 and 5.11.
const NEEDED: u32 = 1 | 1 << 8;
const REQUESTS_AT: i64 = 0x1000_0000;
const GET_ANSWERS: u32 = 1;
const WITH_TIME: u32 = 1 << 3;
const REGISTER_BUFFERS: u32 = 0;

/// Memory that the kernel shares.
struct Shared {
    start: NonNull<AtomicU32>,
    words: usize,
}

// SAFETY: the mapping belongs to the process, and all access goes through atomics.
unsafe impl Send for Shared {}

impl Shared {
    fn new(fd: &OwnedFd, bytes: usize, at: i64) -> Result<Self> {
        let access = libc::PROT_READ | libc::PROT_WRITE;
        #[cfg(target_os = "linux")]
        let flags = libc::MAP_SHARED | libc::MAP_POPULATE;
        #[cfg(not(target_os = "linux"))]
        let flags = libc::MAP_SHARED;
        // SAFETY: this asks for a new mapping wherever there is room, so it replaces nothing.
        let start = unsafe { libc::mmap(null_mut(), bytes, access, flags, fd.as_raw_fd(), at) };
        if start == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        let start = NonNull::new(start.cast()).ok_or(ErrorKind::OutOfMemory)?;
        Ok(Self { start, words: bytes / 4 })
    }

    /// The word at a place that counts words.
    fn word(&self, at: u32) -> &AtomicU32 {
        assert!((at as usize) < self.words);
        // SAFETY: the word is inside of the mapping, which starts at a page and lives as long as `self`. Any bytes are
        // fine for an atomic, and the kernel uses this memory in the same way.
        unsafe { self.start.add(at as usize).as_ref() }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: `new` made this mapping, and no reference into it lives longer than `self`.
        unsafe { libc::munmap(self.start.as_ptr().cast(), 4 * self.words) };
    }
}

/// What the kernel can be asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// Bytes of a file into memory, which is one of the registered buffers if there is a number.
    Read { file: i32, from: u64, to: *mut u8, len: u32, buffer: Option<u16> },
    /// Give up what has this name, or all that has it.
    Cancel { name: u64, all: bool },
}

/// A pair of queues: one for requests, one for answers.
pub struct Uring {
    fd: OwnedFd,
    queues: Shared,
    requests: Shared,
    /// Where things are, in words.
    asked: Places,
    answered: Places,
    entries: u32,
    /// The end of the requests that this side has written.
    tail: u32,
}

impl Uring {
    /// Fails if the kernel has no `io_uring`, if it doesn't let the program use it, or if it is too old.
    pub fn new(entries: u32) -> Result<Self> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = entries;
            Err(Error::from_raw_os_error(libc::ENOSYS))
        }
        #[cfg(target_os = "linux")]
        {
            let mut found = Parameters::default();
            // SAFETY: the kernel writes a `struct io_uring_params` there, and nothing else.
            let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, &raw mut found) };
            if fd < 0 {
                return Err(Error::last_os_error());
            }
            // SAFETY: the descriptor is new, so nobody else owns it.
            let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
            if found.features & NEEDED != NEEDED {
                return Err(ErrorKind::Unsupported.into());
            }
            let bytes = (found.asked[NUMBERS] as usize + 4 * found.entries as usize)
                .max(found.answered[ANSWERS] as usize + 4 * (ANSWER * found.answers) as usize);
            let queues = Shared::new(&fd, bytes, 0)?;
            let requests = Shared::new(&fd, 4 * (REQUEST * found.entries) as usize, REQUESTS_AT)?;
            let (mut asked, mut answered) = (found.asked.map(|at| at / 4), found.answered.map(|at| at / 4));
            // These two never change, so the words here are the masks themselves.
            for places in [&mut asked, &mut answered] {
                places[MASK] = queues.word(places[MASK]).load(Relaxed);
            }
            let tail = queues.word(asked[TAIL]).load(Relaxed);
            Ok(Self { fd, queues, requests, asked, answered, entries: found.entries, tail })
        }
    }

    /// How many requests may wait for the kernel.
    pub fn entries(&self) -> u32 {
        self.entries
    }

    /// Tells the kernel of buffers, so that it doesn't have to look at their pages for each read.
    ///
    /// # Safety
    ///
    /// The buffers live until this value is gone, and until all reads into them have been answered.
    pub unsafe fn register(&self, buffers: &[&dyn Memory]) -> Result<()> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buffers;
            return Err(Error::from_raw_os_error(libc::ENOSYS));
        }
        #[cfg(target_os = "linux")]
        {
            let parts = buffers
                .iter()
                .map(|memory| libc::iovec { iov_base: memory.start().cast::<c_void>(), iov_len: memory.len() });
            let parts: Vec<_> = parts.collect();
            let fd = self.fd.as_raw_fd();
            // SAFETY: `parts` is a list of so many buffers. The kernel copies it, and only takes note of the buffers.
            let failed = unsafe {
                libc::syscall(libc::SYS_io_uring_register, fd, REGISTER_BUFFERS, parts.as_ptr(), parts.len() as u32)
            };
            if failed < 0 { Err(Error::last_os_error()) } else { Ok(()) }
        }
    }

    /// Writes a request into the queue. The kernel doesn't see it before `publish`. False if there is no room.
    ///
    /// # Safety
    ///
    /// The memory of a read lives, and nobody else uses it, until the read has been answered.
    pub unsafe fn push(&mut self, work: Work, name: u64) -> bool {
        if self.waiting() >= self.entries {
            return false;
        }
        let at = self.tail & self.asked[MASK];
        let mut words = [0u32; REQUEST as usize];
        let mut long = |at: usize, value: u64| (words[at], words[at + 1]) = (value as u32, (value >> 32) as u32);
        long(8, name);
        match work {
            Work::Read { file, from, to, len, buffer } => {
                long(2, from);
                long(4, to as u64);
                // `IORING_OP_READ_FIXED` or `IORING_OP_READ`
                (words[0], words[1], words[6]) = (if buffer.is_some() { 4 } else { 22 }, file as u32, len);
                words[10] = u32::from(buffer.unwrap_or(0));
            }
            Work::Cancel { name, all } => {
                long(4, name);
                // `IORING_OP_ASYNC_CANCEL`, and `IORING_ASYNC_CANCEL_ALL`
                (words[0], words[7]) = (14, u32::from(all));
            }
        }
        for (word, value) in (REQUEST * at..).zip(words) {
            self.requests.word(word).store(value, Relaxed);
        }
        self.queues.word(self.asked[NUMBERS] + at).store(at, Relaxed);
        self.tail = self.tail.wrapping_add(1);
        true
    }

    /// Lets the kernel see all that was pushed.
    pub fn publish(&self) {
        // With release, so that whoever sees the new end also sees the requests.
        self.queues.word(self.asked[TAIL]).store(self.tail, Release);
    }

    /// How many requests the kernel hasn't taken.
    pub fn waiting(&self) -> u32 {
        self.tail.wrapping_sub(self.queues.word(self.asked[HEAD]).load(Acquire))
    }

    /// Takes back all requests that the kernel hasn't taken. It only looks at them during `enter`.
    pub fn take_back(&mut self) {
        self.tail = self.queues.word(self.asked[HEAD]).load(Acquire);
        self.publish();
    }

    /// Hands `count` requests to the kernel, and waits until there are `answers` answers, or until the time is up.
    /// Returns how many it took.
    pub fn enter(&self, count: u32, answers: u32, look: bool, time: Duration) -> Result<u32> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (count, answers, look, time);
            return Err(Error::from_raw_os_error(libc::ENOSYS));
        }
        #[cfg(target_os = "linux")]
        {
            let time = libc::timespec { tv_sec: time.as_secs() as i64, tv_nsec: i64::from(time.subsec_nanos()) };
            let until = Until { signals: 0, signals_len: 8, least_wait: 0, time: &raw const time };
            let flags = if answers > 0 { GET_ANSWERS | WITH_TIME } else { u32::from(look) * GET_ANSWERS };
            let (until, len) = if answers > 0 { (&raw const until, size_of::<Until>()) } else { (null(), 0) };
            // SAFETY: with `WITH_TIME` the last two arguments are a `struct io_uring_getevents_arg` and its size, and both
            // it and the time live until the call returns. Else they are no set of signals.
            let taken = unsafe {
                libc::syscall(libc::SYS_io_uring_enter, self.fd.as_raw_fd(), count, answers, flags, until, len)
            };
            if taken < 0 { Err(Error::last_os_error()) } else { Ok(taken as u32) }
        }
    }

    /// The next answer, if there is one.
    pub fn next_answer(&mut self) -> Option<Answer> {
        let head = self.queues.word(self.answered[HEAD]);
        // Only this side moves the head. The end is read with acquire, so the answers before it are there, and so is
        // all that the kernel wrote before them.
        let at = head.load(Relaxed);
        if at == self.queues.word(self.answered[TAIL]).load(Acquire) {
            return None;
        }
        let start = self.answered[ANSWERS] + ANSWER * (at & self.answered[MASK]);
        let word = |i| self.queues.word(start + i).load(Relaxed);
        let answer = Answer { name: u64::from(word(0)) | u64::from(word(1)) << 32, got: word(2) };
        // With release, so that the kernel writes there again only after it was read.
        head.store(at.wrapping_add(1), Release);
        Some(answer)
    }
}
