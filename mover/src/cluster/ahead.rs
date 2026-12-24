//! What a kernel reads into the cache while it waits for the other ranks. These are only hints: whether they come in
//! time or not, the numbers are the same.

use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::Result;
use crate::kernels::Kernels;
use crate::memory::{Buffer, Read};
use crate::model::LAYERS;
use cuda_core::DeviceBuffer;
use ds41_moe::beside::Cursor as Place;
use ds41_ring::state::MOST;
use ds41_ring::wait::Cursor;
use std::cell::{Cell, RefCell};

/// How many waits note where their hints stopped until the next `join`. A pass has one such wait in each layer, and ends
/// with a `join`.
const CURSORS: usize = LAYERS;
/// Nanoseconds for the 28 KiB of a turn: 100 GB/s. `kPostIterNs`.
const PACE: u32 = 287;

/// Hints for one wait.
#[derive(Default)]
pub struct Hints {
    pub first: Option<Read<'static, u8>>,
    pub second: Option<Read<'static, u8>>,
    /// Only for the waits of sums whose rows are placed.
    pub third: Option<Read<'static, u8>>,
    /// For so many nanoseconds after the bytes have come, another stream goes on with the first two.
    after: u32,
}

impl Hints {
    /// `attach_pf`.
    pub fn any(&self) -> bool {
        [&self.first, &self.second].into_iter().flatten().any(|part| !part.is_empty())
    }

    /// Whether a stream goes on after the wait: `take_l2_post`.
    pub fn go_on(&self) -> bool {
        // The GPU copies by 16 bytes there.
        let whole =
            [&self.first, &self.second].into_iter().flatten().all(|part| part.cu_deviceptr().is_multiple_of(16));
        self.after > 0 && self.any() && whole
    }

    /// One part for the next wait: `pf_ptr` of `ring_direct_mr_wait_allgather_bf16`.
    pub fn only(part: Option<&Read<'_, u8>>) -> Result<Self> {
        // SAFETY: as in `Ahead::first`.
        let first = part.map(|part| unsafe { part.stays() }).transpose()?;
        Ok(Self { first, ..Self::default() })
    }
}

/// As much of a part as a kernel that waits reads at most.
fn most<'a>(part: &'a Option<Read<'static, u8>>, nothing: &'a Read<'static, u8>) -> Result<Read<'a, u8>> {
    let part = part.as_ref().unwrap_or(nothing);
    part.part(..part.len().min(MOST))
}

pub struct Ahead {
    /// For the next wait: `next_l2_pf_*` and `next_l2_post_ns_`.
    next: RefCell<Hints>,
    /// `s_l2_post_`. Nothing waits for it but `join`, so that the hints delay nobody.
    stream: Stream,
    fork: Event,
    joined: Event,
    /// Where the hints of a wait stopped, sixteen words for each. The C++ has one place for all, which the next wait
    /// may write while the stream still reads it.
    cursors: RefCell<Buffer<u32>>,
    /// How many of these are in use since the last `join`.
    used: Cell<usize>,
}

/// The one after a wait with hints, for `Ahead::go_on`.
pub struct Noted(usize);

impl Ahead {
    /// `ensure_l2_post_resources`. The C++ only warns if this fails, and has no such hints then.
    pub fn new(device: &Device) -> Result<Self> {
        let cursors = device.zeros("d_l2_post_cursor", CURSORS * size_of::<Cursor>() / 4)?;
        device.settle()?;
        Ok(Self {
            next: RefCell::default(),
            stream: device.stream("s_l2_post", 0, false)?,
            fork: device.event("ev_l2_post_fork")?,
            joined: device.event("ev_l2_post_join")?,
            cursors: RefCell::new(cursors),
            used: Cell::new(0),
        })
    }

    /// `set_next_l2_prefetch`.
    pub fn first(&self, first: &Read<'_, u8>, second: Option<&Read<'_, u8>>) -> Result<()> {
        // SAFETY: `Ring::read_ahead` takes parts of the weights, and these are fixed.
        let stays = |part: &Read<'_, u8>| unsafe { part.stays() };
        let (first, second) = (Some(stays(first)?), second.map(stays).transpose()?);
        self.next.replace(Hints { first, second, ..Hints::default() });
        Ok(())
    }

    /// `set_next_l2_prefetch_third`.
    pub fn third(&self, third: &Read<'_, u8>) -> Result<()> {
        check!(third.len() <= u32::MAX as usize, "{} bytes to read ahead", third.len());
        // SAFETY: as in `first`.
        self.next.borrow_mut().third = Some(unsafe { third.stays() }?);
        Ok(())
    }

    /// `set_next_l2_post`.
    pub fn after(&self, nanoseconds: u32) {
        self.next.borrow_mut().after = nanoseconds;
    }

    /// Each hint is for one wait.
    pub fn take(&self) -> Hints {
        self.next.take()
    }

    /// Whether there is something for the next wait.
    pub fn has_any(&self) -> bool {
        self.next.borrow().any()
    }

    /// Whether a wait can still note where it stops. One that can't has nobody to go on with its hints, since no stream
    /// ever waits for hints to get a place.
    pub fn has_place(&self) -> bool {
        self.used.get() < CURSORS
    }

    /// Lends a wait on `on` the first two parts of `hints`, and a place to note where it stops, if it `has_place`. After
    /// it comes `go_on`.
    pub fn noting(
        &self, on: &Stream, hints: &Hints,
        wait: impl FnOnce(&Read<'_, u8>, &Read<'_, u8>, &DeviceBuffer<Cursor>) -> Result<()>,
    ) -> Result<Noted> {
        check!(self.has_place(), "more than {CURSORS} waits note where their hints stopped");
        let at = self.used.get();
        let mut cursors = self.cursors.borrow_mut();
        let (nothing, cursor) = (on.nothing()?, on.write(&mut cursors, place(at))?.shared::<Cursor>()?);
        wait(&most(&hints.first, &nothing)?, &most(&hints.second, &nothing)?, &cursor)?;
        self.used.set(at + 1);
        Ok(Noted(at))
    }

    /// Goes on with the hints of the wait before, on a stream of its own. `fork_l2_post`.
    pub fn go_on(&self, kernels: &Kernels, on: &Stream, Noted(at): Noted, hints: &Hints) -> Result<()> {
        let stream = &self.stream;
        on.record(&self.fork)?;
        stream.wait_for(&self.fork)?;
        let (cursors, nothing) = (self.cursors.borrow(), stream.nothing()?);
        let noted = stream.read(&cursors, place(at))?;
        // SAFETY: the kernel before has written these words, any words are such a place, and nobody writes them before
        // `join`. `from_storage` checks where they start.
        let noted = unsafe { DeviceBuffer::<Place>::from_storage(noted.storage().clone(), 1) }?;
        let (first, second) = (most(&hints.first, &nothing)?, most(&hints.second, &nothing)?);
        let tables = &kernels.moe.tables;
        let launch = kernels.one(1, 224, |shape| tables.prepare_go_on_fetching(shape))?;
        tables.go_on_fetching(stream, &*launch, &first, &second, &noted, hints.after, PACE)?;
        Ok(())
    }

    /// Lets `on` wait for what `go_on` launched. A graph has to end with this. `join_l2_post`.
    pub fn join(&self, on: &Stream) -> Result<()> {
        if self.used.replace(0) > 0 {
            self.stream.record(&self.joined)?;
            on.wait_for(&self.joined)?;
        }
        Ok(())
    }
}

/// The words of a cursor.
fn place(at: usize) -> std::ops::Range<usize> {
    let words = size_of::<Cursor>() / 4;
    at * words..(at + 1) * words
}
