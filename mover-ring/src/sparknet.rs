//! The calls to `libsparknet_roce.so`, which joins four ranks that have cables to their neighbours only:
//! `ds41_sparknet_transport.cuh`.
//!
//! It has two parts, each with connections and a thread of its own. The mesh writes into the other ranks' slabs. A
//! neighbour's card gets such a write at once, and what is for the opposite rank goes through a neighbour's memory,
//! where that one's thread passes it on. The host part lets the CPUs of all ranks exchange something.
//!
//! The library has to be v0.8.0 of dgx-spark-networking, and `library` checks that. In later ones the thread that
//! passes things on may oversleep.

use crate::check;
use crate::error::{Error, Result};
use crate::late::{self, Part};
use crate::layout::RANKS;
use crate::link::WINDOW;
use crate::map::{DEVICES, Map, SYSTEM};
use crate::memory::{Memory, Pages, bytes, bytes_mut};
use crate::rounds::Piece;
use crate::slab::Slab;
use libc::{c_char, c_int, c_void};
use std::ffi::CStr;
use std::path::Path;
use std::ptr::{NonNull, null};
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// What a rank has to know of another one to connect with its mesh, and with its host part: `roce_mesh_blob_t` and
/// `roce_blob_t`. Only the library looks inside.
pub const MESH_CARD: usize = 272;
pub const HOST_CARD: usize = 472;
pub type MeshCard = [u8; MESH_CARD];
pub type HostCard = [u8; HOST_CARD];

/// The most bytes that a rank gives the others in one exchange between CPUs: `kDefaultHostSlotBytes`.
pub const SLOT: usize = 32 << 20;
/// Up to this many bytes such an exchange uses one device of each cable: `single_lane_max_bytes_`.
pub const ONE_LANE: usize = 24_576;
/// The most bytes of a message: `SPARKNET_ROCE_MESH_CTRL_MAX_PAYLOAD`.
pub const MESSAGE: usize = 4080;
/// How long an exchange between CPUs may take: `kDefaultTimeoutUs`.
const PATIENCE: Duration = Duration::from_secs(10);
/// How long the library's thread may take to see that one took too long.
const THREAD_PATIENCE: Duration = Duration::from_millis(500);
/// What lies between two flags for such exchanges.
const FLAG: usize = 128;
/// The same as `PATIENCE` for the very last one, in which nothing is told.
const LAST_PATIENCE: Duration = Duration::from_secs(1);
/// How long a message may take to go out, in milliseconds.
const MESSAGE_PATIENCE: c_int = 5000;
/// 1 means that ranks with no cable between them send through a neighbour.
const RING: c_int = 1;
const TRAFFIC_CLASS: c_int = 0;
/// The version of the library: `SPARKNET_VERSION_NUMBER`.
pub const VERSION: c_int = 800;
/// The versions of its two layouts: `SPARKNET_ROCE_ABI_VERSION` and `SPARKNET_ROCE_MESH_ABI_VERSION`.
pub const HOST_LAYOUT: c_int = 10;
pub const MESH_LAYOUT: c_int = 1;

/// Bits that go with the length of an exchange, and a place among the words that the library shares with its caller.
mod bits {
    pub const TO_EACH: u32 = 1 << 31;
    pub const ONE_LANE: u32 = 1 << 30;
    pub const PATIENCE_AT: usize = 7;
    /// There the library puts the number of an exchange that took too long.
    pub const LATE_AT: usize = 2;
    /// For `roce_stat`: the last exchange that the library's thread is done with. `SPARKNET_ROCE_STAT_LAST_SEQ`
    pub const LAST: i32 = 2;
}

/// As the library counts time. It never waits longer than these say.
fn micros(time: Duration) -> u32 {
    u32::try_from(time.as_micros()).unwrap_or(u32::MAX)
}

mod raw {
    use super::*;

    crate::library::functions! {
        "libsparknet_roce":
        version = c"sparknet_version_number": fn() -> c_int;
        mesh_layout = c"roce_mesh_abi_version": fn() -> c_int;
        mesh_card = c"roce_mesh_blob_size": fn() -> c_int;
        host_layout = c"roce_abi_version": fn() -> c_int;
        host_card = c"roce_blob_bytes": fn() -> u64;
        wake = c"roce_set_host_wake": fn(c_int);
        new_mesh = c"roce_mesh_create": fn(
            c_int, c_int, c_int, *mut c_void, usize, c_int, *const *const c_char, *const u32, *const c_int, c_int,
            *const c_int, c_int, *mut c_void, *mut c_char, usize
        ) -> *mut c_void;
        connect_mesh = c"roce_mesh_connect": fn(*mut c_void, *const c_void, usize) -> c_int;
        start_mesh = c"roce_mesh_start": fn(*mut c_void) -> c_int;
        free_mesh = c"roce_mesh_destroy": fn(*mut c_void);
        write = c"roce_mesh_post_direct_write": fn(*mut c_void, c_int, u32, usize, usize, usize, usize, u64, u64) -> c_int;
        written = c"roce_mesh_poll_direct_send_cq": fn(*mut c_void, c_int, u32, *mut u64, c_int) -> c_int;
        send = c"roce_mesh_post_ctrl_send": fn(*mut c_void, c_int, *const c_void, usize, u32) -> c_int;
        sent = c"roce_mesh_wait_ctrl_send": fn(*mut c_void, c_int, u32, c_int) -> c_int;
        take = c"roce_mesh_try_poll_ctrl_recv": fn(*mut c_void, u32, *mut *const u8, *mut usize) -> c_int;
        mesh_failed = c"roce_mesh_failed": fn(*const c_void) -> c_int;
        mesh_error = c"roce_mesh_error": fn(*const c_void) -> *const c_char;
        places = c"roce_layout": fn(c_int, u64, *mut u64) -> c_int;
        new_host = c"roce_create": fn(
            c_int, c_int, *const *const c_char, c_int, *const c_int, c_int, *const u32, *const c_int, c_int, c_int,
            *mut c_void, u64, u64, *mut c_char, u64
        ) -> *mut c_void;
        own_card = c"roce_local_blob": fn(*mut c_void, *mut c_void, u64) -> c_int;
        connect_host = c"roce_connect": fn(*mut c_void, *const c_void, u64) -> c_int;
        start_host = c"roce_start": fn(*mut c_void) -> c_int;
        exchange = c"roce_host_op": fn(*mut c_void, u32, u32, u64) -> c_int;
        host_failed = c"roce_failed": fn(*mut c_void) -> c_int;
        host_error = c"roce_error": fn(*mut c_void) -> *const c_char;
        host_count = c"roce_stat": fn(*mut c_void, c_int) -> u64;
        free_host = c"roce_destroy": fn(*mut c_void);
    }
}
use raw::Library;

/// The library, if it is the right one. It is opened once.
fn library() -> Result<&'static Library> {
    static LIBRARY: OnceLock<std::result::Result<Library, String>> = OnceLock::new();
    LIBRARY.get_or_init(|| the_right_one(c"libsparknet_roce.so")).as_ref().map_err(|error| Error(error.clone()))
}

/// Opens it and looks at its version. Both sizes are those of the cards above, so it writes no more than they have.
fn the_right_one(name: &CStr) -> std::result::Result<Library, String> {
    // Releases before 0.8.0 lack some of the functions, `sparknet_version_number` among them.
    let which = |why| format!("{why}. It has to be v0.8.0 of dgx-spark-networking");
    let found = crate::library::open(name).map_err(|error| which(error.0))?;
    // SAFETY: it was opened just now, and is never closed.
    let library = unsafe { Library::find(found) }.map_err(which)?;
    // SAFETY: these take nothing and only return a number.
    let is = unsafe {
        (
            (library.version)(),
            (library.host_layout)(),
            (library.mesh_layout)(),
            (library.mesh_card)(),
            (library.host_card)(),
        )
    };
    let wanted = (VERSION, HOST_LAYOUT, MESH_LAYOUT, MESH_CARD as c_int, HOST_CARD as u64);
    if is != wanted {
        return Err(format!(
            "libsparknet_roce.so isn't v0.8.0 of dgx-spark-networking: its version, layouts and sizes are {is:?} \
             instead of {wanted:?}"
        ));
    }
    Ok(library)
}

/// The library reads and writes cards as structs that start at a multiple of 8.
#[repr(align(16))]
struct Aligned<T>(T);

/// What the library wrote into a buffer for errors.
fn said(text: &[c_char]) -> String {
    // SAFETY: a `c_char` is a byte, and any bytes are fine.
    let text = unsafe { std::slice::from_raw_parts(text.as_ptr().cast::<u8>(), text.len()) };
    CStr::from_bytes_until_nul(text).map(|text| text.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A map as the library takes it.
struct Lists {
    names: Vec<*const c_char>,
    networks: [u32; DEVICES],
    prefixes: [c_int; DEVICES],
}

impl Lists {
    /// The pointers are good as long as `map` lives.
    fn new(map: &Map) -> Self {
        let mut lists = Self { names: Vec::new(), networks: [0; DEVICES], prefixes: [0; DEVICES] };
        for (i, device) in map.devices.iter().enumerate() {
            lists.names.push(device.name.as_ptr());
            (lists.networks[i], lists.prefixes[i]) = (device.network, device.prefix as c_int);
        }
        lists
    }
}

/// The connections between the slabs: `roce_mesh_t`.
struct Handle {
    mesh: NonNull<c_void>,
    library: &'static Library,
    /// For messages.
    map: Map,
    /// The cards write here as long as the mesh lives.
    _slab: Arc<Slab>,
}

// SAFETY: the library lets one thread write and ask for what is written, another one send and take messages, and all
// ask whether it has failed. `Writer` and `Messages` are the only ones of their kind, and they can't be used by two
// threads at once.
unsafe impl Send for Handle {}
// SAFETY: as above.
unsafe impl Sync for Handle {}

impl Handle {
    fn trouble(&self) -> Option<String> {
        // SAFETY: the mesh lives.
        let failed = unsafe { (self.library.mesh_failed)(self.mesh.as_ptr()) } != 0;
        failed.then(|| self.error("a thread that passes things on for other ranks failed").0)
    }

    /// An error after a call that failed.
    fn error(&self, what: &str) -> Error {
        // SAFETY: the mesh lives. Its text is part of it and there is a 0 behind it at all times, as the buffer began
        // empty and its last byte is never written with anything else. If the call didn't say why, then this is an
        // older text or none. Should another thread fail right now too, then the text may be a mix of both.
        let why = unsafe { CStr::from_ptr((self.library.mesh_error)(self.mesh.as_ptr())) };
        Error(format!("{what}: {}{}", why.to_string_lossy(), self.map.dark_ports(Path::new(SYSTEM))))
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: nobody uses it any more, as this is the last one who has it. The library ends its thread first.
        unsafe { (self.library.free_mesh)(self.mesh.as_ptr()) }
    }
}

/// A mesh that isn't connected yet.
pub struct Mesh {
    handle: Handle,
    me: u32,
}

impl Mesh {
    /// Opens the devices of the map, shows them the slab, and makes the queue pairs.
    pub fn open(map: &Map, slab: &Arc<Slab>) -> Result<(Self, MeshCard)> {
        let library = library()?;
        let (lists, mut card, mut why) = (Lists::new(map), Aligned([0; MESH_CARD]), [0 as c_char; 512]);
        // SAFETY: the library is told before it has any thread that sleeps. All lists have as many entries as it reads:
        // `Map` has at most `DEVICES` devices, and a route for each rank and lane. The slab stays as long as the mesh,
        // and the card has the size that the library asks for.
        let mesh = unsafe {
            (library.wake)(1);
            (library.new_mesh)(
                map.rank as c_int,
                RANKS as c_int,
                RING,
                slab.start().cast(),
                slab.len(),
                map.devices.len() as c_int,
                lists.names.as_ptr(),
                lists.networks.as_ptr(),
                lists.prefixes.as_ptr(),
                map.lanes as c_int,
                map.routes.as_ptr(),
                TRAFFIC_CLASS,
                card.0.as_mut_ptr().cast(),
                why.as_mut_ptr(),
                why.len(),
            )
        };
        let mesh = NonNull::new(mesh).ok_or_else(|| Error(format!("roce_mesh_create failed: {}", said(&why))))?;
        Ok((Self { handle: Handle { mesh, library, map: map.clone(), _slab: slab.clone() }, me: map.rank }, card.0))
    }

    /// Connects with all others. The cards are in the order of the ranks.
    pub fn connect(&mut self, cards: &[MeshCard; RANKS]) -> Result<()> {
        let Handle { mesh, library, .. } = &self.handle;
        let cards = Aligned(*cards);
        // SAFETY: the cards lie one after the other, and the library reads no more than their size says. It checks what
        // it takes from them.
        let failed = unsafe { (library.connect_mesh)(mesh.as_ptr(), cards.0.as_ptr().cast(), size_of_val(&cards.0)) };
        if failed != 0 { Err(self.handle.error("roce_mesh_connect failed")) } else { Ok(()) }
    }

    /// Starts the thread that passes things on. All ranks have to be connected.
    pub fn start(self) -> Result<(Writer, Messages)> {
        // SAFETY: the mesh lives, and nobody else uses it.
        let failed = unsafe { (self.handle.library.start_mesh)(self.handle.mesh.as_ptr()) };
        if failed != 0 {
            return Err(self.handle.error("roce_mesh_start failed"));
        }
        let (mesh, me) = (Arc::new(self.handle), self.me);
        Ok((Writer { mesh: mesh.clone(), me }, Messages { mesh, me, unanswered: [0; RANKS] }))
    }
}

/// Writes into the other ranks' slabs: the half of the mesh that the ring's thread has. `SparknetRingMesh`
pub struct Writer {
    mesh: Arc<Handle>,
    me: u32,
}

impl Writer {
    /// Writes a piece into a rank's slab, and after it `seq` into the flag there. Offsets count from the start of a
    /// slab. For the opposite rank, `rail` says which way around the ring it goes.
    ///
    /// The flag never arrives before the bytes. A completion with `name` says that the next card has both, and that the
    /// piece may be written again.
    pub fn write(&mut self, to: u32, rail: usize, piece: Option<Piece>, flag: u64, seq: u64, name: u64) -> Result<()> {
        check!(to != self.me && (to as usize) < RANKS && rail < 2, "there is no way {rail} to rank {to}");
        let piece = piece.unwrap_or(Piece { from: 0, at: 0, len: 0 });
        let Handle { mesh, library, map, .. } = &*self.mesh;
        // SAFETY: the mesh lives, and only this thread writes. The library checks that everything lies inside of the
        // slabs. Who may write to the piece while the cards read it is up to the slab's flags.
        let failed = unsafe {
            (library.write)(
                mesh.as_ptr(),
                to as c_int,
                rail as u32,
                piece.from as usize,
                piece.at as usize,
                piece.len as usize,
                flag as usize,
                seq,
                name,
            )
        };
        if failed != 0 {
            return Err(self.mesh.error(&format!("a write to rank {to} failed{}", map.way_to(to, rail))));
        }
        Ok(())
    }

    /// Takes the names of writes that have gone out, and fails if one of them didn't, or anything else of the mesh.
    pub fn written(&mut self, to: u32, rail: usize, names: &mut [u64; 16]) -> Result<usize> {
        let Handle { mesh, library, map, .. } = &*self.mesh;
        // SAFETY: the mesh lives, only this thread asks, and there are 16 places.
        let count = unsafe {
            (library.written)(mesh.as_ptr(), to as c_int, rail as u32, names.as_mut_ptr(), names.len() as c_int)
        };
        usize::try_from(count).map_err(|_| {
            let way = map.way_to(to, rail);
            self.mesh.error(&format!("a write into the slab of rank {to} failed{way}"))
        })
    }
}

/// Messages from rank 0 to the others: the half of the mesh that the main thread has.
pub struct Messages {
    mesh: Arc<Handle>,
    me: u32,
    /// By rank.
    unanswered: [u32; RANKS],
}

impl Messages {
    /// Sends a message, from rank 0. They are numbered from 0 on. The library has 64 places for them, so whoever sends
    /// has to say now and then that they were `answered`.
    pub fn send(&mut self, to: u32, text: &[u8], seq: u32) -> Result<()> {
        check!(self.me == 0 && (1..RANKS as u32).contains(&to), "no messages go from rank {} to rank {to}", self.me);
        check!(!text.is_empty() && text.len() <= MESSAGE, "a message has {} bytes", text.len());
        check!(self.unanswered[to as usize] < WINDOW, "{WINDOW} messages are without an answer");
        let Handle { mesh, library, .. } = &*self.mesh;
        // SAFETY: the mesh lives, only this thread sends, and the library copies the text before it returns.
        let failed = unsafe { (library.send)(mesh.as_ptr(), to as c_int, text.as_ptr().cast(), text.len(), seq) };
        self.unanswered[to as usize] += 1;
        if failed != 0 { Err(self.mesh.error(&format!("a message to rank {to} didn't go out"))) } else { Ok(()) }
    }

    /// Over which cable the messages of rank 0 come, for an error.
    pub fn way_from(&self, rank: u32) -> String {
        let map = &self.mesh.map;
        if self.me == rank ^ 2 {
            // The library always sends these forward.
            let by = (rank + 1) % RANKS as u32;
            format!(", which rank {by} should pass on over {}", map.cable_to(by))
        } else {
            format!(" over {}", map.cable_to(rank))
        }
    }

    /// Waits until a message has gone out. It has to be asked before the next one goes to the same rank.
    pub fn sent(&mut self, to: u32, seq: u32) -> Result<()> {
        let Handle { mesh, library, .. } = &*self.mesh;
        // SAFETY: the mesh lives, and only this thread asks.
        let failed = unsafe { (library.sent)(mesh.as_ptr(), to as c_int, seq, MESSAGE_PATIENCE) };
        if failed != 0 { Err(self.mesh.error(&format!("a message to rank {to} didn't go out"))) } else { Ok(()) }
    }

    /// A rank has answered all messages up to now.
    pub fn answered(&mut self, rank: u32) -> Result<()> {
        check!((rank as usize) < RANKS, "there is no rank {rank}");
        self.unanswered[rank as usize] = 0;
        Ok(())
    }

    /// Takes message `seq` of rank 0 if it is there, and puts it into `to`.
    pub fn take(&mut self, seq: u32, to: &mut Vec<u8>) -> Result<bool> {
        let (mut start, mut len) = (null(), 0);
        let Handle { mesh, library, .. } = &*self.mesh;
        // SAFETY: the mesh lives, and only this thread asks.
        let found = unsafe { (library.take)(mesh.as_ptr(), seq, &mut start, &mut len) };
        check!(found >= 0, "{}", self.mesh.error("no message from rank 0"));
        if found == 0 {
            return Ok(false);
        }
        check!(!start.is_null() && (1..=MESSAGE).contains(&len), "a message has {len} bytes");
        to.clear();
        // SAFETY: the library has that many bytes there. Rank 0 writes there again 64 messages later, and it has to
        // wait for an answer before that, which nobody gives while this copies.
        to.extend_from_slice(unsafe { std::slice::from_raw_parts(start, len) });
        Ok(true)
    }

    /// Why the mesh has failed, if it has. The thread that passes things on for others notices what no write of this
    /// rank does.
    pub fn trouble(&self) -> Option<String> {
        self.mesh.trouble()
    }
}

/// Exchanges between the CPUs of all ranks: `roce_ctx_t`, and the start of each `host_*` function.
pub struct Host {
    host: NonNull<c_void>,
    library: &'static Library,
    /// For messages.
    map: Map,
    /// What the ranks exchange, in two slots that take turns.
    region: Pages,
    /// Where what comes in and what goes out start there.
    incoming: usize,
    outgoing: usize,
    /// Where the other ranks' cards say that something has come, and where the words are that the library shares.
    flags: usize,
    words: usize,
    me: u32,
    seq: u32,
    /// All ranks are connected, and no exchange has failed.
    works: bool,
}

// SAFETY: any one thread may use the library's object at a time, and all calls but `trouble` need the only reference.
unsafe impl Send for Host {}

/// What an exchange brought: as many bytes from each rank.
pub struct Got<'a> {
    host: &'a Host,
    slot: usize,
    len: usize,
}

impl<'a> Got<'a> {
    /// The bytes of another rank.
    pub fn from(&self, rank: u32) -> &'a [u8] {
        assert!(rank != self.host.me && (rank as usize) < RANKS);
        let start = self.host.incoming + (2 * rank as usize + self.slot) * SLOT;
        // SAFETY: the library said that they have all come. The next exchange but one writes there again, and nobody
        // can begin it before this rank has begun the next one, for which it needs the only reference.
        unsafe { bytes(&self.host.region, start..start + self.len) }
    }
}

impl Host {
    /// Opens the devices of the map once more, for these exchanges, and makes the queue pairs.
    pub fn open(map: &Map) -> Result<(Self, HostCard)> {
        let library = library()?;
        let mut places = [0u64; 7];
        // SAFETY: the library writes 7 numbers.
        check!(
            unsafe { (library.places)(RANKS as c_int, SLOT as u64, places.as_mut_ptr()) } == 0,
            "roce_layout failed"
        );
        let [incoming, flags, outgoing, words, all, apart, _] = places.map(|place| place as usize);
        let fits = incoming + 2 * RANKS * SLOT <= flags
            && flags + 2 * RANKS * DEVICES * FLAG <= outgoing
            && outgoing + 2 * SLOT <= words
            && words + 128 <= all
            && apart == FLAG;
        check!(fits, "the library's places overlap: {places:?}");
        let region = Pages::new(all, 0)?;
        // SAFETY: nobody else knows the region yet.
        unsafe { bytes_mut(&region, words + 4 * bits::PATIENCE_AT..words + 4 * bits::PATIENCE_AT + 4) }
            .copy_from_slice(&micros(PATIENCE).to_ne_bytes());
        let (lists, mut why) = (Lists::new(map), [0 as c_char; 512]);
        // SAFETY: as in `Mesh::open`. The region lives as long as the library's object, which goes first in `drop`.
        let host = unsafe {
            (library.new_host)(
                RANKS as c_int,
                map.rank as c_int,
                lists.names.as_ptr(),
                map.devices.len() as c_int,
                map.routes.as_ptr(),
                map.lanes as c_int,
                lists.networks.as_ptr(),
                lists.prefixes.as_ptr(),
                TRAFFIC_CLASS,
                RING,
                region.start().cast(),
                region.len() as u64,
                SLOT as u64,
                why.as_mut_ptr(),
                why.len() as u64,
            )
        };
        let host = NonNull::new(host).ok_or_else(|| Error(format!("roce_create failed: {}", said(&why))))?;
        let (map, me) = (map.clone(), map.rank);
        let host = Self { host, library, map, region, incoming, outgoing, flags, words, me, seq: 0, works: false };
        let mut card = Aligned([0; HOST_CARD]);
        // SAFETY: the object lives, and the card has the size that the library asks for.
        let failed = unsafe { (library.own_card)(host.host.as_ptr(), card.0.as_mut_ptr().cast(), HOST_CARD as u64) };
        check!(failed == 0, "{}", host.error("roce_local_blob failed"));
        Ok((host, card.0))
    }

    /// Connects with all others. The cards are in the order of the ranks.
    pub fn connect(&mut self, cards: &[HostCard; RANKS]) -> Result<()> {
        let cards = Aligned(*cards);
        // SAFETY: as in `Mesh::connect`.
        let failed = unsafe {
            (self.library.connect_host)(self.host.as_ptr(), cards.0.as_ptr().cast(), size_of_val(&cards.0) as u64)
        };
        check!(failed == 0, "{}", self.error("roce_connect failed"));
        Ok(())
    }

    /// Starts the thread that sends and passes things on. All ranks have to be connected.
    pub fn start(&mut self) -> Result<()> {
        // SAFETY: the object lives, and nobody else uses it.
        let failed = unsafe { (self.library.start_host)(self.host.as_ptr()) };
        check!(failed == 0, "{}", self.error("roce_start failed"));
        self.works = true;
        Ok(())
    }

    /// The buffer for what goes out next.
    pub fn outgoing(&mut self) -> Result<&mut [u8]> {
        check!(self.works, "the ranks aren't connected, or an exchange has failed before");
        let start = self.outgoing + (self.seq.wrapping_add(1) % 2) as usize * SLOT;
        // SAFETY: the last exchange but one used this slot, and the last one has ended here. So all others have begun
        // that one, for which each first had to get all of the one before. Nothing of it is on its way any more.
        Ok(unsafe { bytes_mut(&self.region, start..start + SLOT) })
    }

    /// Exchanges with all others at once: `roce_host_op`. All ranks have to ask for the same.
    ///
    /// Each gets the first `len` bytes of `outgoing`, or if `to_each`, the bytes from `rank * len` on. `len` is a
    /// multiple of 16.
    pub fn exchange(&mut self, len: usize, to_each: bool) -> Result<Got<'_>> {
        self.exchange_within(PATIENCE, len, to_each)
    }

    /// Makes sure that the last exchange got to all ranks, before this one goes away.
    ///
    /// A rank whose exchange has ended may still have to pass on what two others gave each other. So all exchange
    /// something once more. If this works, then all others have all of the one before. It may fail without harm, because
    /// some rank has to be the first to leave. But that one had to wait too, so nobody needs it any more.
    pub fn part(&mut self) {
        if self.works
            && let Ok(out) = self.outgoing()
        {
            out[..16].fill(0);
            let _ = self.exchange_within(LAST_PATIENCE, 16, false);
        }
    }

    /// The same with another limit for this one. The library's thread takes it over too.
    pub fn exchange_within(&mut self, patience: Duration, len: usize, to_each: bool) -> Result<Got<'_>> {
        check!(self.works, "the ranks aren't connected, or an exchange has failed before");
        let most = if to_each { SLOT / RANKS } else { SLOT };
        check!(len > 0 && len <= most && len.is_multiple_of(16), "an exchange of {len} bytes");
        // Whatever goes wrong now, the cards may still read and write.
        self.works = false;
        self.seq = self.seq.wrapping_add(1);
        let how = if to_each { bits::TO_EACH } else { 0 } | if len <= ONE_LANE { bits::ONE_LANE } else { 0 };
        let start = Instant::now();
        // SAFETY: the object lives, and its thread runs. It uses only the region.
        let failed =
            unsafe { (self.library.exchange)(self.host.as_ptr(), self.seq, len as u32 | how, micros(patience).into()) };
        if failed != 0 {
            return Err(self
                .late(len, start.elapsed(), patience)
                .unwrap_or_else(|| self.error("an exchange between the CPUs failed")));
        }
        self.works = true;
        Ok(Got { slot: (self.seq % 2) as usize, host: self, len })
    }

    /// A word that the library or a card may write at any time.
    fn word(&self, at: usize) -> u32 {
        assert!(at.is_multiple_of(4) && at + 4 <= self.region.len());
        // SAFETY: the word is inside of the region, and any bytes are fine for an atomic one.
        unsafe { (*self.region.start().add(at).cast::<AtomicU32>()).load(Acquire) }
    }

    /// Whom this rank waited for, if the last exchange took too long. The library doesn't say it, and its text may be a
    /// mix of two, as its thread writes one at the same time.
    fn late(&self, len: usize, took: Duration, limit: Duration) -> Option<Error> {
        // Either this thread's own limit has ended, or that of the library's thread, which waits as long for the same.
        if self.word(self.words + 4 * bits::LATE_AT) != self.seq && took < limit * 9 / 10 {
            return None;
        }
        let what = format!("exchange {} between the CPUs took longer than {} s", self.seq, limit.as_secs());
        // The library's thread ends as soon as it sees that. So if it doesn't, it isn't running.
        let end = Instant::now() + THREAD_PATIENCE;
        while !self.has_failed() {
            // SAFETY: the object lives.
            let last = unsafe { (self.library.host_count)(self.host.as_ptr(), bits::LAST) } as u32;
            if last == self.seq {
                break;
            }
            if Instant::now() > end {
                return Some(Error(format!(
                    "{what}: this rank's own thread sparknet-proxy stands still at exchange {}. Is its CPU busy, which \
                     SPARKNET_ROCE_PROXY_CPU names?",
                    last.wrapping_add(1)
                )));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        // One flag for each lane of a neighbour's cable, and two for each lane of the opposite rank, one each way.
        let (each, lanes) = (2 * self.map.lanes, if len <= ONE_LANE { 1 } else { self.map.lanes });
        let parts = (0..RANKS as u32).filter(|from| *from != self.me).flat_map(|from| {
            let count = if from == self.me ^ 2 { 2 * lanes } else { lanes };
            (0..count).map(move |nth| {
                let at = ((2 * from as usize + (self.seq % 2) as usize) * each + nth) * FLAG;
                let came = self.word(self.flags + at) == self.seq;
                Part { from, by: late::hands_over(self.me, from, nth), came }
            })
        });
        let said = late::say(self.me, &parts.collect::<Vec<_>>(), Some(&self.map));
        let said = said.unwrap_or_else(|| "the last of it came just after that. A rank is too slow".into());
        Some(Error(format!("{what}: {said}{}", self.map.dark_ports(Path::new(SYSTEM)))))
    }

    fn has_failed(&self) -> bool {
        // SAFETY: the object lives.
        unsafe { (self.library.host_failed)(self.host.as_ptr()) != 0 }
    }

    fn error(&self, what: &str) -> Error {
        // SAFETY: the object lives. For its text the same holds as for that of the mesh.
        let why = unsafe { CStr::from_ptr((self.library.host_error)(self.host.as_ptr())) };
        Error(format!("{what}: {}{}", why.to_string_lossy(), self.map.dark_ports(Path::new(SYSTEM))))
    }

    /// Why this has failed, if it has.
    pub fn trouble(&self) -> Option<String> {
        self.has_failed().then(|| self.error("the exchanges between the CPUs").0)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: nobody else uses it. The library ends its thread and lets go of the region, which is freed after this.
        unsafe { (self.library.free_host)(self.host.as_ptr()) }
    }
}
