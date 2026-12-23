//! The calls to libibverbs, and an owner for each thing that it creates.
//!
//! The library is opened when the first device is, so a machine without it can build the mover and gets an error at the
//! start. `ibv_post_send`, `ibv_post_recv`, `ibv_poll_cq` and `ibv_req_notify_cq` are no functions of the library. Its
//! header makes them calls through a table in the context, so the layouts below have to be the library's. The main ones
//! are checked when this is compiled. All that this uses are also read or written by the stand-in in
//! `tests/trace/verbs`, and `layout.sh` there compares the stand-in's header with the real one.

use crate::check;
use crate::error::{During, Error, Result};
use crate::memory::Memory;
use libc::{c_char, c_int, c_uint, c_void};
use std::ffi::{CStr, CString};
use std::mem::{offset_of, size_of, zeroed};
use std::ops::Range;
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, OnceLock};

/// The library's structs, as far as this needs them.
mod raw {
    use super::*;

    #[repr(C)]
    pub struct Context {
        pub device: *mut c_void,
        /// `ibv_context_ops`
        pub calls: [*const c_void; 32],
    }

    #[repr(C)]
    pub struct Queue {
        pub context: *mut Context,
    }

    #[repr(C)]
    pub struct Channel {
        pub context: *mut Context,
        pub fd: c_int,
    }

    #[repr(C)]
    pub struct Region {
        pub context: *mut Context,
        pub domain: *mut c_void,
        pub address: *mut c_void,
        pub len: usize,
        pub handle: u32,
        pub lkey: u32,
        pub rkey: u32,
    }

    #[repr(C)]
    pub struct Pair {
        pub context: *mut Context,
        pub user: *mut c_void,
        pub domain: *mut c_void,
        pub send_queue: *mut Queue,
        pub receive_queue: *mut Queue,
        pub shared_receives: *mut c_void,
        pub handle: u32,
        pub number: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Completion {
        pub name: u64,
        pub status: c_int,
        pub kind: c_int,
        pub vendor: u32,
        pub bytes: u32,
        pub note: u32,
        pub pair: u32,
        pub source: u32,
        pub flags: c_uint,
        pub rest: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Piece {
        pub address: u64,
        pub len: u32,
        pub key: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Send {
        pub name: u64,
        pub next: *mut Send,
        pub pieces: *mut Piece,
        pub count: c_int,
        pub kind: c_int,
        pub flags: c_uint,
        pub note: u32,
        pub remote: u64,
        pub remote_key: u32,
        /// For kinds of work that this never asks for.
        pub rest: [u64; 9],
    }

    #[repr(C)]
    pub struct Receive {
        pub name: u64,
        pub next: *mut Receive,
        pub pieces: *mut Piece,
        pub count: c_int,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Limits {
        pub sends: u32,
        pub receives: u32,
        pub send_pieces: u32,
        pub receive_pieces: u32,
        pub inline: u32,
    }

    #[repr(C)]
    pub struct NewPair {
        pub user: *mut c_void,
        pub send_queue: *mut Queue,
        pub receive_queue: *mut Queue,
        pub shared_receives: *mut c_void,
        pub limits: Limits,
        pub kind: c_int,
        pub all_signaled: c_int,
    }

    #[repr(C)]
    pub struct Route {
        pub gid: [u8; 16],
        pub flow: u32,
        pub gid_index: u8,
        pub hops: u8,
        pub traffic_class: u8,
    }

    #[repr(C)]
    pub struct Address {
        /// Its address has to be a multiple of 8, as that of `ibv_gid`.
        pub align: [u64; 0],
        pub route: Route,
        pub lid: u16,
        pub level: u8,
        pub path_bits: u8,
        pub rate: u8,
        pub is_global: u8,
        pub port: u8,
    }

    #[repr(C)]
    pub struct Change {
        pub state: c_int,
        pub current: c_int,
        pub mtu: c_int,
        pub migration: c_int,
        pub qkey: u32,
        pub receive_psn: u32,
        pub send_psn: u32,
        pub to_pair: u32,
        pub access: c_uint,
        pub limits: Limits,
        pub address: Address,
        pub other_address: Address,
        pub pkey_index: u16,
        pub other_pkey_index: u16,
        pub notify: u8,
        pub draining: u8,
        pub reads: u8,
        pub reads_here: u8,
        pub receiver_wait: u8,
        pub port: u8,
        pub timeout: u8,
        pub retries: u8,
        pub receiver_retries: u8,
        pub other_port: u8,
        pub other_timeout: u8,
        pub rate_limit: u32,
    }

    const _: () = {
        assert!(
            size_of::<Completion>() == 48
                && size_of::<Send>() == 128
                && size_of::<Receive>() == 32
                && size_of::<Piece>() == 16
        );
        assert!(
            offset_of!(Send, remote) == 40 && offset_of!(Send, remote_key) == 48 && offset_of!(Completion, flags) == 36
        );
        assert!(offset_of!(Pair, number) == 52 && offset_of!(Region, lkey) == 36 && offset_of!(Region, rkey) == 40);
        assert!(size_of::<NewPair>() == 64 && size_of::<Change>() == 144 && offset_of!(Channel, fd) == 8);
        assert!(
            offset_of!(Change, address) == 56 && offset_of!(Change, pkey_index) == 120 && size_of::<Address>() == 32
        );
    };

    // Places in the table of a context.
    pub const POLL: usize = 11;
    pub const NOTIFY: usize = 12;
    pub const POST_SEND: usize = 25;
    pub const POST_RECEIVE: usize = 26;

    macro_rules! library {
        ($($field:ident = $name:literal: fn($($argument:ty),*) $(-> $result:ty)?;)*) => {
            /// The functions of the library.
            pub struct Library { $(pub $field: unsafe extern "C" fn($($argument),*) $(-> $result)?,)* }

            impl Library {
                /// # Safety
                ///
                /// `library` is an open libibverbs.
                pub unsafe fn find(library: *mut c_void) -> std::result::Result<Self, String> {
                    $(
                        // SAFETY: the library is open, and the name ends with a 0.
                        let $field = unsafe { libc::dlsym(library, $name.as_ptr()) };
                        if $field.is_null() {
                            return Err(format!("libibverbs has no {:?}", $name));
                        }
                    )*
                    // SAFETY: these are the types that `infiniband/verbs.h` declares for them.
                    Ok(unsafe {
                        Self { $($field: std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn($($argument),*) $(-> $result)?
                        >($field),)* }
                    })
                }
            }
        };
    }

    library! {
        list = c"ibv_get_device_list": fn(*mut c_int) -> *mut *mut c_void;
        free_list = c"ibv_free_device_list": fn(*mut *mut c_void);
        name = c"ibv_get_device_name": fn(*mut c_void) -> *const c_char;
        open = c"ibv_open_device": fn(*mut c_void) -> *mut Context;
        close = c"ibv_close_device": fn(*mut Context) -> c_int;
        gid = c"ibv_query_gid": fn(*mut Context, u8, c_int, *mut [u64; 2]) -> c_int;
        new_domain = c"ibv_alloc_pd": fn(*mut Context) -> *mut c_void;
        free_domain = c"ibv_dealloc_pd": fn(*mut c_void) -> c_int;
        new_region = c"ibv_reg_mr": fn(*mut c_void, *mut c_void, usize, c_int) -> *mut Region;
        free_region = c"ibv_dereg_mr": fn(*mut Region) -> c_int;
        new_channel = c"ibv_create_comp_channel": fn(*mut Context) -> *mut Channel;
        free_channel = c"ibv_destroy_comp_channel": fn(*mut Channel) -> c_int;
        new_queue = c"ibv_create_cq": fn(*mut Context, c_int, *mut c_void, *mut Channel, c_int) -> *mut Queue;
        free_queue = c"ibv_destroy_cq": fn(*mut Queue) -> c_int;
        event = c"ibv_get_cq_event": fn(*mut Channel, *mut *mut Queue, *mut *mut c_void) -> c_int;
        heard_events = c"ibv_ack_cq_events": fn(*mut Queue, c_uint);
        new_pair = c"ibv_create_qp": fn(*mut c_void, *mut NewPair) -> *mut Pair;
        change_pair = c"ibv_modify_qp": fn(*mut Pair, *mut Change, c_int) -> c_int;
        free_pair = c"ibv_destroy_qp": fn(*mut Pair) -> c_int;
    }
}

fn library() -> Result<&'static raw::Library> {
    static LIBRARY: OnceLock<std::result::Result<raw::Library, String>> = OnceLock::new();
    let found = LIBRARY.get_or_init(|| {
        // SAFETY: the name ends with a 0. What the library does when it is loaded is as safe as if it were linked.
        let library = unsafe { libc::dlopen(c"libibverbs.so.1".as_ptr(), libc::RTLD_NOW) };
        if library.is_null() {
            return Err("there is no libibverbs.so.1".into());
        }
        // SAFETY: it was opened just now, and is never closed.
        unsafe { raw::Library::find(library) }
    });
    found.as_ref().map_err(|error| Error(error.clone()))
}

fn last_error() -> std::io::Error {
    std::io::Error::last_os_error()
}

/// Bits of `ibv_qp_attr_mask`, `ibv_access_flags`, `ibv_send_flags` and `ibv_wc_flags`, and other numbers of the
/// header.
mod bits {
    pub const STATE: i32 = 1;
    pub const ACCESS: i32 = 1 << 3;
    pub const PKEY: i32 = 1 << 4;
    pub const PORT: i32 = 1 << 5;
    pub const ADDRESS: i32 = 1 << 7;
    pub const MTU: i32 = 1 << 8;
    pub const TIMEOUT: i32 = 1 << 9;
    pub const RETRIES: i32 = 1 << 10;
    pub const RECEIVER_RETRIES: i32 = 1 << 11;
    pub const RECEIVE_PSN: i32 = 1 << 12;
    pub const READS: i32 = 1 << 13;
    pub const RECEIVER_WAIT: i32 = 1 << 15;
    pub const SEND_PSN: i32 = 1 << 16;
    pub const READS_HERE: i32 = 1 << 17;
    pub const TO_PAIR: i32 = 1 << 20;
    pub const LOCAL_WRITE: i32 = 1;
    pub const REMOTE_WRITE: i32 = 2;
    pub const SIGNALED: u32 = 2;
    pub const INLINE: u32 = 8;
    pub const WITH_NOTE: u32 = 2;
    pub const WRITE: i32 = 0;
    pub const WRITE_WITH_NOTE: i32 = 1;
    pub const RELIABLE: i32 = 2;
    pub const INIT: i32 = 1;
    pub const READY_TO_RECEIVE: i32 = 2;
    pub const READY_TO_SEND: i32 = 3;
    pub const MTU_1024: i32 = 3;
}

/// An open network card.
pub struct Device {
    context: NonNull<raw::Context>,
    library: &'static raw::Library,
}

/// What the regions and queue pairs of one card belong to.
pub struct Domain {
    domain: NonNull<c_void>,
    device: Arc<Device>,
}

/// Wakes a thread that sleeps until something comes into a queue.
pub struct Channel {
    channel: NonNull<raw::Channel>,
    device: Arc<Device>,
}

/// A completion queue.
pub struct Queue {
    queue: NonNull<raw::Queue>,
    channel: Option<Channel>,
    device: Arc<Device>,
}

/// Memory that a card may use. The memory lives at least as long.
pub struct Region {
    region: NonNull<raw::Region>,
    memory: Arc<dyn Memory>,
    domain: Arc<Domain>,
}

/// A queue pair, whose completions come into one queue.
pub struct Pair {
    pair: NonNull<raw::Pair>,
    pub max_inline: usize,
    queue: Arc<Queue>,
    domain: Arc<Domain>,
}

macro_rules! shared {
    ($($type:ty),*) => { $(
        // SAFETY: libibverbs lets any thread use any of its objects, and takes locks where it has to.
        unsafe impl Send for $type {}
        // SAFETY: as above.
        unsafe impl Sync for $type {}
    )* };
}
shared!(Device, Domain, Channel, Queue, Region, Pair);

/// What has ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub name: u64,
    pub good: bool,
    pub kind: Kind,
    pub bytes: u32,
    /// The number that came with a write, if there was one.
    pub note: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Written,
    Received,
    Other,
}

/// Where the bytes of a write lie.
pub enum Source<'a> {
    /// The card reads them later. They stay as they are until the write has ended.
    Region(&'a Region, Range<usize>),
    /// The library copies them now.
    Now(&'a [u8]),
}

/// A write into another rank's memory.
pub struct Write<'a> {
    pub name: u64,
    pub source: Source<'a>,
    pub to: u64,
    pub key: u32,
    /// Whether a completion says that it has ended.
    pub signaled: bool,
    /// A number that the other rank gets a completion with.
    pub note: Option<u32>,
}

impl Device {
    /// Opens the card with this name.
    pub fn open(name: &str) -> Result<Arc<Self>> {
        let library = library()?;
        let mut count = 0;
        // SAFETY: the library writes the count. The list has that many devices, which are valid until it is freed, and
        // it is freed once on each way out. An open context doesn't need the list.
        let context = unsafe {
            let list = (library.list)(&mut count);
            check!(!list.is_null(), "can't list the network cards: {}", last_error());
            let mut devices = (0..usize::try_from(count).unwrap_or(0)).map(|i| *list.add(i));
            let device = devices.find(|device| {
                let found = (library.name)(*device);
                !found.is_null() && CStr::from_ptr(found).to_bytes() == name.as_bytes()
            });
            let context = device.map(|device| NonNull::new((library.open)(device)).ok_or_else(last_error));
            (library.free_list)(list);
            context
        };
        let context = context.ok_or_else(|| Error(format!("there is no network card {name}")))?;
        Ok(Arc::new(Self { context: context.during(format!("can't open the network card {name}"))?, library }))
    }

    /// The card's address in the network.
    pub fn gid(&self, index: u8) -> Result<[u8; 16]> {
        let mut gid = [0u64; 2];
        // SAFETY: the context is open, and `gid` has the size and alignment of `ibv_gid`.
        let failed = unsafe { (self.library.gid)(self.context.as_ptr(), 1, c_int::from(index), &mut gid) };
        check!(failed == 0, "the network card has no address {index}");
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&gid[0].to_ne_bytes());
        bytes[8..].copy_from_slice(&gid[1].to_ne_bytes());
        Ok(bytes)
    }

    fn call(&self, place: usize) -> *const c_void {
        // SAFETY: the context is open. The library fills its table before it returns the context, and doesn't change
        // it.
        unsafe { (*self.context.as_ptr()).calls[place] }
    }
}

impl Domain {
    pub fn new(device: &Arc<Device>) -> Result<Arc<Self>> {
        // SAFETY: the context is open.
        let domain = NonNull::new(unsafe { (device.library.new_domain)(device.context.as_ptr()) });
        let domain = domain.ok_or_else(last_error).during("can't allocate a protection domain")?;
        Ok(Arc::new(Self { domain, device: device.clone() }))
    }
}

impl Channel {
    /// A channel whose descriptor never blocks.
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        // SAFETY: the context is open.
        let channel = NonNull::new(unsafe { (device.library.new_channel)(device.context.as_ptr()) });
        let channel = Self {
            channel: channel.ok_or_else(last_error).during("can't create a completion channel")?,
            device: device.clone(),
        };
        // SAFETY: the descriptor is the channel's, and stays open as long as it lives.
        let failed = unsafe {
            let flags = libc::fcntl(channel.fd(), libc::F_GETFL, 0);
            flags < 0 || libc::fcntl(channel.fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) < 0
        };
        check!(!failed, "can't change a completion channel: {}", last_error());
        Ok(channel)
    }

    fn fd(&self) -> c_int {
        // SAFETY: the channel lives.
        unsafe { (*self.channel.as_ptr()).fd }
    }
}

impl Queue {
    /// A queue with room for 256 completions.
    pub fn new(device: &Arc<Device>, channel: Option<Channel>) -> Result<Arc<Self>> {
        let raw_channel = channel.as_ref().map_or(null_mut(), |channel| channel.channel.as_ptr());
        // SAFETY: the context is open, and the channel lives and is its own.
        let queue = unsafe { (device.library.new_queue)(device.context.as_ptr(), 256, null_mut(), raw_channel, 0) };
        let queue = NonNull::new(queue).ok_or_else(last_error).during("can't create a completion queue")?;
        Ok(Arc::new(Self { queue, channel, device: device.clone() }))
    }

    /// Takes what has ended, at most as much as fits into `ended`, and returns how much that is.
    pub fn poll(&self, ended: &mut [Completion]) -> Result<usize> {
        const MOST: usize = 16;
        type Poll = unsafe extern "C" fn(*mut raw::Queue, c_int, *mut raw::Completion) -> c_int;
        // SAFETY: a completion is plain numbers.
        let mut found: [raw::Completion; MOST] = unsafe { zeroed() };
        let most = ended.len().min(MOST);
        // SAFETY: this place of the table has a function of this type. The queue lives, and `found` has room for
        // `most`.
        let count = unsafe {
            let poll = std::mem::transmute::<*const c_void, Poll>(self.device.call(raw::POLL));
            poll(self.queue.as_ptr(), most as c_int, found.as_mut_ptr())
        };
        check!((0..=most as c_int).contains(&count), "can't poll a completion queue");
        for (to, from) in ended.iter_mut().zip(&found[..count as usize]) {
            *to = Completion {
                name: from.name,
                good: from.status == 0,
                kind: match from.kind {
                    1 => Kind::Written,
                    129 => Kind::Received,
                    _ => Kind::Other,
                },
                bytes: from.bytes,
                note: (from.flags & bits::WITH_NOTE != 0).then(|| u32::from_be(from.note)),
            };
        }
        Ok(count as usize)
    }

    /// The descriptor that becomes readable when something comes in after `ask_for_event`.
    pub fn fd(&self) -> Option<c_int> {
        self.channel.as_ref().map(Channel::fd)
    }

    pub fn ask_for_event(&self) -> Result<()> {
        type Notify = unsafe extern "C" fn(*mut raw::Queue, c_int) -> c_int;
        // SAFETY: this place of the table has a function of this type, and the queue lives.
        let failed = unsafe {
            let notify = std::mem::transmute::<*const c_void, Notify>(self.device.call(raw::NOTIFY));
            notify(self.queue.as_ptr(), 0)
        };
        check!(failed == 0, "can't ask a completion queue for an event");
        Ok(())
    }

    /// Takes all events, so that the descriptor is quiet again.
    pub fn take_events(&self) {
        let Some(channel) = &self.channel else { return };
        let (mut queue, mut user, mut count) = (null_mut(), null_mut(), 0);
        // SAFETY: the channel lives and never blocks. All its events are this queue's, and each is acknowledged once.
        unsafe {
            while (self.device.library.event)(channel.channel.as_ptr(), &mut queue, &mut user) == 0 {
                count += 1;
            }
            if count > 0 {
                (self.device.library.heard_events)(self.queue.as_ptr(), count);
            }
        }
    }
}

impl Region {
    /// Registers all of `memory`. If `remote`, then other ranks may write to it.
    pub fn new(domain: &Arc<Domain>, memory: Arc<dyn Memory>, remote: bool) -> Result<Self> {
        let access = bits::LOCAL_WRITE | if remote { bits::REMOTE_WRITE } else { 0 };
        // SAFETY: the memory is valid as long as `memory` lives, which this keeps until the region is gone.
        let region = unsafe {
            (domain.device.library.new_region)(domain.domain.as_ptr(), memory.start().cast(), memory.len(), access)
        };
        let region =
            NonNull::new(region).ok_or_else(last_error).during(format!("can't register {} bytes", memory.len()))?;
        Ok(Self { region, memory, domain: domain.clone() })
    }

    /// Where it starts, for the other ranks.
    pub fn address(&self) -> u64 {
        self.memory.start() as u64
    }

    pub fn len(&self) -> usize {
        self.memory.len()
    }

    pub fn is_empty(&self) -> bool {
        self.memory.is_empty()
    }

    /// What another rank needs to write to it.
    pub fn remote_key(&self) -> u32 {
        // SAFETY: the region lives.
        unsafe { (*self.region.as_ptr()).rkey }
    }

    fn local_key(&self) -> u32 {
        // SAFETY: the region lives.
        unsafe { (*self.region.as_ptr()).lkey }
    }
}

/// The other end of a queue pair.
#[derive(Clone, Copy, Debug)]
pub struct End {
    pub pair: u32,
    pub psn: u32,
    pub gid: [u8; 16],
}

impl Pair {
    /// A reliable pair with room for 128 writes, which takes up to `max_inline` bytes at once.
    pub fn new(domain: &Arc<Domain>, queue: &Arc<Queue>, receives: u32, max_inline: u32) -> Result<Self> {
        let limits = raw::Limits { sends: 128, receives, send_pieces: 1, receive_pieces: 1, inline: max_inline };
        let raw_queue = queue.queue.as_ptr();
        let mut wanted = raw::NewPair {
            user: null_mut(),
            send_queue: raw_queue,
            receive_queue: raw_queue,
            shared_receives: null_mut(),
            limits,
            kind: bits::RELIABLE,
            all_signaled: 0,
        };
        // SAFETY: the domain and the queue live, and belong to one device.
        let pair = NonNull::new(unsafe { (domain.device.library.new_pair)(domain.domain.as_ptr(), &mut wanted) });
        let pair = pair.ok_or_else(last_error).during("can't create a queue pair")?;
        // The library writes back what it gives.
        Ok(Self { pair, max_inline: wanted.limits.inline as usize, queue: queue.clone(), domain: domain.clone() })
    }

    /// The same, but with room for 64 bytes at once if 256 are too many.
    pub fn with_inline(domain: &Arc<Domain>, queue: &Arc<Queue>, receives: u32) -> Result<Self> {
        Self::new(domain, queue, receives, 256).or_else(|_| Self::new(domain, queue, receives, 64))
    }

    pub fn number(&self) -> u32 {
        // SAFETY: the pair lives.
        unsafe { (*self.pair.as_ptr()).number }
    }

    fn change(&self, change: &mut raw::Change, mask: c_int, what: &str) -> Result<()> {
        // SAFETY: the pair lives, and `mask` names only fields that are set.
        let error = unsafe { (self.domain.device.library.change_pair)(self.pair.as_ptr(), change, mask) };
        check!(error == 0, "can't {what} a queue pair: {}", std::io::Error::from_raw_os_error(error.abs()));
        Ok(())
    }

    /// Lets it take receives.
    pub fn init(&self) -> Result<()> {
        // SAFETY: the struct is plain numbers.
        let mut change: raw::Change = unsafe { zeroed() };
        (change.state, change.port, change.access) = (bits::INIT, 1, bits::REMOTE_WRITE as u32);
        self.change(&mut change, bits::STATE | bits::PKEY | bits::PORT | bits::ACCESS, "set up")
    }

    /// Connects it with the other end, from both directions. `psn` is the number that its own packets start from.
    pub fn connect(&self, to: &End, gid_index: u8, psn: u32) -> Result<()> {
        // SAFETY: the struct is plain numbers.
        let mut change: raw::Change = unsafe { zeroed() };
        (change.state, change.mtu, change.to_pair) = (bits::READY_TO_RECEIVE, bits::MTU_1024, to.pair);
        (change.receive_psn, change.reads_here, change.receiver_wait) = (to.psn, 1, 12);
        (change.address.is_global, change.address.port) = (1, 1);
        change.address.route = raw::Route { gid: to.gid, flow: 0, gid_index, hops: 1, traffic_class: 0 };
        let mask =
            bits::ADDRESS | bits::MTU | bits::TO_PAIR | bits::RECEIVE_PSN | bits::READS_HERE | bits::RECEIVER_WAIT;
        self.change(&mut change, bits::STATE | mask, "connect")?;

        // SAFETY: as above.
        let mut change: raw::Change = unsafe { zeroed() };
        // An answer that doesn't come within 4 ms is asked for again, 7 times.
        (change.state, change.timeout, change.retries, change.receiver_retries) = (bits::READY_TO_SEND, 10, 7, 7);
        (change.send_psn, change.reads) = (psn, 1);
        let mask = bits::TIMEOUT | bits::RETRIES | bits::RECEIVER_RETRIES | bits::SEND_PSN | bits::READS;
        self.change(&mut change, bits::STATE | mask, "start")
    }

    /// Lets one more write with a note come in.
    pub fn receive(&self) -> Result<()> {
        type Post = unsafe extern "C" fn(*mut raw::Pair, *mut raw::Receive, *mut *mut raw::Receive) -> c_int;
        let mut receive = raw::Receive { name: 1, next: null_mut(), pieces: null_mut(), count: 0 };
        let mut bad = null_mut();
        // SAFETY: this place of the table has a function of this type. The pair lives, and the library copies the
        // request.
        let error = unsafe {
            let post = std::mem::transmute::<*const c_void, Post>(self.domain.device.call(raw::POST_RECEIVE));
            post(self.pair.as_ptr(), &mut receive, &mut bad)
        };
        check!(error == 0, "can't post a receive: {}", std::io::Error::from_raw_os_error(error.abs()));
        Ok(())
    }

    /// Posts one write, or two of which the second one arrives after the first. If this fails, some may have been
    /// posted.
    pub fn write<const N: usize>(&self, writes: [Write<'_>; N]) -> Result<()> {
        type Post = unsafe extern "C" fn(*mut raw::Pair, *mut raw::Send, *mut *mut raw::Send) -> c_int;
        const { assert!(N > 0) };
        let mut pieces = [raw::Piece { address: 0, len: 0, key: 0 }; N];
        // SAFETY: the struct is plain numbers and pointers that may be null.
        let mut sends: [raw::Send; N] = unsafe { zeroed() };
        for ((write, piece), send) in writes.iter().zip(&mut pieces).zip(&mut sends) {
            let (address, len, key) = match &write.source {
                Source::Region(region, range) => {
                    check!(range.start <= range.end && range.end <= region.len(), "a write from outside of its region");
                    (region.address() + range.start as u64, range.len(), region.local_key())
                }
                Source::Now(bytes) => {
                    check!(bytes.len() <= self.max_inline, "{} bytes are too many to copy into a request", bytes.len());
                    (bytes.as_ptr() as u64, bytes.len(), 0)
                }
            };
            let short = u32::try_from(len).during("a write is too long")?;
            *piece = raw::Piece { address, len: short, key };
            (send.name, send.count, send.pieces) = (write.name, 1, piece);
            send.kind = if write.note.is_some() { bits::WRITE_WITH_NOTE } else { bits::WRITE };
            // What is short enough goes with the request, so that the card needn't fetch it.
            send.flags =
                if write.signaled { bits::SIGNALED } else { 0 } | if len <= self.max_inline { bits::INLINE } else { 0 };
            (send.note, send.remote, send.remote_key) = (write.note.unwrap_or(0).to_be(), write.to, write.key);
        }
        let start = sends.as_mut_ptr();
        let mut bad = null_mut();
        // SAFETY: this place of the table has a function of this type. The pair lives. The requests and pieces live
        // until the call returns, and so does what `Now` borrows. A region's memory lives as long as the region does,
        // and a card stops using it when the region is freed. The links between the requests stay inside `sends`.
        let error = unsafe {
            for i in 1..N {
                (*start.add(i - 1)).next = start.add(i);
            }
            let post = std::mem::transmute::<*const c_void, Post>(self.domain.device.call(raw::POST_SEND));
            post(self.pair.as_ptr(), start, &mut bad)
        };
        check!(error == 0, "can't post a write: {}", std::io::Error::from_raw_os_error(error.abs()));
        Ok(())
    }

    /// Takes what has ended on it and on all others that share its queue.
    pub fn poll(&self, ended: &mut [Completion]) -> Result<usize> {
        self.queue.poll(ended)
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }
}

/// An empty completion, to make room with.
pub const NOTHING: Completion = Completion { name: 0, good: false, kind: Kind::Other, bytes: 0, note: None };

macro_rules! freed {
    ($($type:ty: $self:ident => $library:expr, $free:ident($handle:expr);)*) => { $(
        impl Drop for $type {
            fn drop(&mut $self) {
                // SAFETY: this is the only owner, and all that was made from it holds an `Arc` of it, so it goes last.
                unsafe { ($library.$free)($handle.as_ptr()) };
            }
        }
    )* };
}
freed! {
    Device: self => self.library, close(self.context);
    Domain: self => self.device.library, free_domain(self.domain);
    Channel: self => self.device.library, free_channel(self.channel);
    Queue: self => self.device.library, free_queue(self.queue);
    Region: self => self.domain.device.library, free_region(self.region);
    Pair: self => self.domain.device.library, free_pair(self.pair);
}

/// Whether libibverbs is there, and which cards it finds.
pub fn cards() -> Result<Vec<CString>> {
    let library = library()?;
    let mut count = 0;
    // SAFETY: as in `Device::open`.
    unsafe {
        let list = (library.list)(&mut count);
        check!(!list.is_null(), "can't list the network cards: {}", last_error());
        let names = (0..usize::try_from(count).unwrap_or(0)).map(|i| (library.name)(*list.add(i)));
        let names = names.filter(|name| !(*name).is_null()).map(|name| CStr::from_ptr(name).to_owned()).collect();
        (library.free_list)(list);
        Ok(names)
    }
}
