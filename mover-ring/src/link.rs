//! The connection between two ranks, over both rails of their network cards: `DualRailRoceLink` of `rdma_direct4.cpp`.
//!
//! Each rail has a queue pair for exchanges between the two CPUs, and one that writes from slab to slab. The first rail
//! has a third one, for messages. How they are set up and what goes over the wire is the C++'s, so that both can form
//! one ring. How a rank's cards get to the other one is up to the caller.

use crate::check;
use crate::error::{Error, Result};
use crate::memory::{Pages, bytes, bytes_mut};
use crate::rounds::{BOTH_RAILS, Piece, halves};
use crate::slab::Slab;
use crate::verbs::{Channel, Completion, Device, Domain, End, Kind, NOTHING, Pair, Queue, Region, Source, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bytes that one exchange takes at most: `kRoceBufBytes`.
pub const BUFFER: usize = 16 << 20;
/// How long an exchange or a message may take.
pub const PATIENCE: Duration = Duration::from_secs(5);
/// Bytes of a message at most: `kRdmaCtrlMaxPayloadBytes`.
pub const MESSAGE: usize = MESSAGE_SLOT - 16;
const MESSAGE_SLOT: usize = 320 << 10;
const MESSAGE_SLOTS: usize = 64;
/// Messages that may be on their way without an answer: `kRdmaCtrlCreditWindow`.
pub const WINDOW: u32 = 48;
const RECEIVES: usize = 64;
const NUMBERS: u32 = 0x1FFF_FFFF;

/// The address of a card for RoCE v2.
pub type Gid = [u8; 16];

/// The names of the cards, one for each rail, and which of its addresses each uses. `DS41_VERBS`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cards {
    pub names: [String; 2],
    pub gid: u8,
}

impl Default for Cards {
    fn default() -> Self {
        Self { names: ["rocep1s0f0", "roceP2p1s0f0"].map(String::from), gid: 3 }
    }
}

/// What the other end needs of one rail, beside the card's address: `QpInfo`. A queue pair is its number and the first
/// of the numbers that it gives its packets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Card {
    pub exchange: (u32, u32),
    pub key: u32,
    pub address: u64,
    pub direct: (u32, u32),
    /// All 0 if this end takes no messages. Only the first rail does.
    pub messages: (u32, u32),
    pub messages_key: u32,
    pub messages_address: u64,
}

/// Writes from this rank's slab into the peer's, over one rail. The ring's thread owns them while it runs.
pub struct Direct {
    pair: Pair,
    slab: Option<Region>,
    queue: Arc<Queue>,
    domain: Arc<Domain>,
    /// Where the peer's slab starts, and the key to it.
    there: Option<(u64, u32)>,
}

impl Direct {
    fn new(domain: &Arc<Domain>, device: &Arc<Device>) -> Result<Self> {
        let queue = Queue::new(device, None)?;
        let pair = Pair::with_inline(domain, &queue, 1)?;
        Ok(Self { pair, slab: None, queue, domain: domain.clone(), there: None })
    }

    /// Lets the card use the slab, and returns the key that the peer needs.
    pub fn register(&mut self, slab: &Arc<Slab>) -> Result<u32> {
        self.there = None;
        let region = self.slab.insert(Region::new(&self.domain, slab.clone(), true)?);
        Ok(region.remote_key())
    }

    /// Takes the slab away from the card, and so from the peer.
    pub fn forget(&mut self) {
        self.there = None;
        self.slab = None;
    }

    /// Says where the peer's slab is. All slabs have the same size.
    pub fn bind(&mut self, address: u64, key: u32) {
        self.there = Some((address, key));
    }

    /// Writes a piece into the peer's slab, and after it `seq` into the flag there. Offsets count from the start of a
    /// slab.
    ///
    /// Both go over one queue pair, so the flag never arrives before the bytes. A completion with `name` says that both
    /// have gone out, and that the piece may be written again.
    pub fn write(&self, piece: Option<Piece>, flag: u64, seq: u64, name: u64) -> Result<()> {
        let (Some(slab), Some((there, key))) = (&self.slab, self.there) else {
            return Err(Error("the slabs aren't connected".into()));
        };
        let room = slab.len() as u64;
        let inside = |at: u64, len: u64| at <= room && len <= room - at;
        check!(inside(flag, 8), "a flag outside of the slab");
        let bytes = seq.to_ne_bytes();
        let raised = Write { name, source: Source::Now(&bytes), to: there + flag, key, signaled: true, note: None };
        let Some(piece) = piece.filter(|piece| piece.len > 0) else { return self.pair.write([raised]) };
        check!(inside(piece.from, piece.len) && inside(piece.at, piece.len), "a piece outside of the slab");
        let from = piece.from as usize..(piece.from + piece.len) as usize;
        self.pair.write([
            Write { name, source: Source::Region(slab, from), to: there + piece.at, key, signaled: false, note: None },
            raised,
        ])
    }

    /// Takes the names of writes that have gone out, and fails if one of them didn't.
    pub fn written(&self, names: &mut [u64; 16]) -> Result<usize> {
        let mut ended = [NOTHING; 16];
        let count = self.queue.poll(&mut ended)?;
        for (name, ended) in names.iter_mut().zip(&ended[..count]) {
            check!(ended.good, "a write into another rank's slab failed");
            *name = ended.name;
        }
        Ok(count)
    }
}

/// Messages from one CPU to the other: the parts of `RailState` whose names start with `ctrl`.
///
/// Rank 0 tells the others so what to do next. A message goes into one of 64 places, so at most `WINDOW` may be without
/// an answer.
pub struct Messages {
    pair: Pair,
    outgoing_region: Region,
    incoming_region: Region,
    queue: Arc<Queue>,
    outgoing: Arc<Pages>,
    incoming: Arc<Pages>,
    there: (u64, u32),
    /// The message that the card still reads out of `outgoing`.
    on_its_way: Option<u32>,
    unanswered: u32,
}

impl Messages {
    fn new(domain: &Arc<Domain>, device: &Arc<Device>) -> Result<Self> {
        let outgoing = Arc::new(Pages::new(MESSAGE_SLOT, 0)?);
        let incoming = Arc::new(Pages::new(MESSAGE_SLOTS * MESSAGE_SLOT, 0)?);
        let queue = Queue::new(device, Some(Channel::new(device)?))?;
        let outgoing_region = Region::new(domain, outgoing.clone(), false)?;
        let incoming_region = Region::new(domain, incoming.clone(), true)?;
        let pair = Pair::with_inline(domain, &queue, 128)?;
        Ok(Self {
            pair,
            outgoing_region,
            incoming_region,
            queue,
            outgoing,
            incoming,
            there: (0, 0),
            on_its_way: None,
            unanswered: 0,
        })
    }

    fn connect(&mut self, to: &Card, gids: (u8, Gid), psn: u32) -> Result<()> {
        check!(to.messages.0 != 0 && to.messages_address != 0, "the peer takes no messages");
        self.pair.init()?;
        for _ in 0..RECEIVES {
            self.pair.receive()?;
        }
        self.pair.connect(&End { pair: to.messages.0, psn: to.messages.1, gid: gids.1 }, gids.0, psn)?;
        self.there = (to.messages_address, to.messages_key);
        Ok(())
    }

    fn slot(seq: u32) -> usize {
        seq as usize % MESSAGE_SLOTS * MESSAGE_SLOT
    }

    /// Sends a message. `sent` has to be asked before the next one. An error means that no more can be sent.
    pub fn send(&mut self, text: &[u8], seq: u32) -> Result<()> {
        check!(!text.is_empty() && text.len() <= MESSAGE, "a message has {} bytes", text.len());
        check!(self.on_its_way.is_none(), "a message is still on its way");
        check!(self.unanswered < WINDOW, "{WINDOW} messages are without an answer");
        let source = if text.len() <= self.pair.max_inline {
            Source::Now(text)
        } else {
            // SAFETY: no message is on its way, so the card doesn't read this buffer, and nothing else borrows it.
            unsafe { bytes_mut(&*self.outgoing, 0..text.len()) }.copy_from_slice(text);
            Source::Region(&self.outgoing_region, 0..text.len())
        };
        let (address, key) = self.there;
        let to = address + Self::slot(seq) as u64;
        self.on_its_way = Some(seq);
        self.unanswered += 1;
        self.pair.write([Write { name: u64::from(seq), source, to, key, signaled: true, note: Some(seq) }])
    }

    /// Waits until the last message has gone out.
    pub fn sent(&mut self) -> Result<()> {
        let Some(seq) = self.on_its_way else { return Ok(()) };
        let mut ended = [NOTHING];
        let mut patience = Patience::new(PATIENCE);
        while self.queue.poll(&mut ended)? == 0 {
            check!(patience.lasts(), "a message didn't go out in time");
        }
        check!(
            ended[0].good && ended[0].kind == Kind::Written && ended[0].name == u64::from(seq),
            "a message didn't go out"
        );
        self.on_its_way = None;
        Ok(())
    }

    /// The peer has answered all messages up to now.
    pub fn answered(&mut self) {
        self.unanswered = 0;
    }

    /// Takes message `seq` if it is there, and puts it into `to`.
    pub fn take(&mut self, seq: u32, to: &mut Vec<u8>) -> Result<bool> {
        let mut ended = [NOTHING];
        if self.queue.poll(&mut ended)? == 0 {
            return Ok(false);
        }
        let Completion { good, kind, bytes: len, note, .. } = ended[0];
        check!(good && kind == Kind::Received && note == Some(seq), "message {seq} was due, but {note:?} came");
        let len = len as usize;
        check!((1..=MESSAGE).contains(&len), "a message has {len} bytes");
        let start = Self::slot(seq);
        to.clear();
        // SAFETY: the completion came after the bytes. The peer writes there again 64 messages later, and it has to
        // wait for an answer before that, which nobody gives while this copies.
        to.extend_from_slice(unsafe { bytes(&*self.incoming, start..start + len) });
        self.pair.receive()?;
        Ok(true)
    }

    /// The descriptor that becomes readable when a message comes, once `ask_for_event` was called.
    pub fn queue(&self) -> &Queue {
        &self.queue
    }
}

/// Exchanges between the two CPUs, over one rail.
struct Exchange {
    pair: Pair,
    outgoing: Region,
    /// Only the peer uses it.
    _incoming: Region,
    queue: Arc<Queue>,
    there: (u64, u32),
    /// What came for the next exchange before this one had ended.
    early: Option<(u32, u32)>,
}

struct Rail {
    messages: Option<Messages>,
    direct: Option<Direct>,
    exchange: Exchange,
    card: Card,
    /// Which address of the card this uses, and the address.
    gid: (u8, Gid),
    // What everything above belongs to goes last.
    _domain: Arc<Domain>,
}

impl Rail {
    /// `init` of `RailState`
    fn new(index: usize, name: &str, gid: u8, buffers: &[Arc<Pages>; 2], psn: u32) -> Result<Self> {
        let device = Device::open(name)?;
        let domain = Domain::new(&device)?;
        let queue = Queue::new(&device, None)?;
        let outgoing = Region::new(&domain, buffers[0].clone(), false)?;
        let incoming = Region::new(&domain, buffers[1].clone(), true)?;
        let pair = Pair::new(&domain, &queue, 128, 64)?;
        let direct = Direct::new(&domain, &device)?;
        let gid = (gid, device.gid(gid)?);
        let mut card = Card {
            exchange: (pair.number(), psn),
            key: incoming.remote_key(),
            direct: (direct.pair.number(), psn + 0x100),
            address: incoming.address(),
            ..Card::default()
        };
        // Without them the messages go over the sockets.
        let messages = if index == 0 { Messages::new(&domain, &device).ok() } else { None };
        if let Some(messages) = &messages {
            card.messages = (messages.pair.number(), psn + 0x200);
            (card.messages_key, card.messages_address) =
                (messages.incoming_region.remote_key(), messages.incoming_region.address());
        }
        let exchange = Exchange { pair, outgoing, _incoming: incoming, queue, there: (0, 0), early: None };
        Ok(Self { messages, direct: Some(direct), exchange, card, gid, _domain: domain })
    }

    /// `bring_up` of `RailState`
    fn connect(&mut self, to: &Card, gid: Gid) -> Result<()> {
        self.exchange.pair.init()?;
        for _ in 0..RECEIVES {
            self.exchange.pair.receive()?;
        }
        let (own, end) = (self.gid.0, |(pair, psn)| End { pair, psn, gid });
        self.exchange.pair.connect(&end(to.exchange), own, self.card.exchange.1)?;
        self.exchange.there = (to.address, to.key);
        if let Some(direct) = &self.direct {
            direct.pair.init()?;
            direct.pair.connect(&end(to.direct), own, self.card.direct.1)?;
        }
        let psn = self.card.messages.1;
        let connected = |messages: &mut Messages| messages.connect(to, (own, gid), psn).is_ok();
        self.messages = self.messages.take().and_then(|mut messages| connected(&mut messages).then_some(messages));
        Ok(())
    }
}

impl Exchange {
    /// What a write says of its exchange: its number, whether the bytes are odd, whether both rails take part, and the
    /// rail.
    fn note(number: u32, len: usize, both: bool, rail: usize) -> u32 {
        number & NUMBERS | (len as u32 & 1) << 29 | u32::from(both) << 30 | (rail as u32) << 31
    }

    fn write(&self, piece: Piece, number: u32, note: u32) -> Result<()> {
        let (address, key) = self.there;
        let to = address + u64::from(number & 1) * BUFFER as u64 + piece.at;
        let source = Source::Region(&self.outgoing, piece.from as usize..(piece.from + piece.len) as usize);
        self.pair.write([Write {
            name: piece.len << 32 | u64::from(note),
            source,
            to,
            key,
            signaled: true,
            note: Some(note),
        }])
    }

    /// Waits until this rail's part has gone out and the peer's has come: `wait_both`.
    ///
    /// The peer may already have begun the next exchange, whose bytes go to the other half of the buffer. Nothing else
    /// may come.
    fn wait(&mut self, len: u32, number: u32, note: u32, timeout: Duration) -> Result<()> {
        let mut end = Patience::new(timeout);
        let (mut sent, mut got) = (false, false);
        if let Some(early) = self.early.take() {
            check!(early == (note, len), "the peer exchanges something else");
            got = true;
        }
        let mut ended = [NOTHING; 2];
        while !(sent && got) {
            let count = self.queue.poll(&mut ended[..if sent || got { 1 } else { 2 }])?;
            if count == 0 {
                if !end.lasts() {
                    return Err(exchange_timeout(&end, timeout, sent, got));
                }
                continue;
            }
            for ended in &ended[..count] {
                check!(ended.good, "a write between two ranks failed");
                match (ended.kind, ended.note) {
                    (Kind::Received, Some(came)) => {
                        self.pair.receive()?;
                        if !got {
                            check!((came, ended.bytes) == (note, len), "the peer exchanges something else");
                            got = true;
                        } else {
                            let next = number.wrapping_add(1) & NUMBERS;
                            check!(
                                self.early.is_none() && came & NUMBERS == next && came >> 31 == note >> 31,
                                "the peer is too far ahead"
                            );
                            self.early = Some((came, ended.bytes));
                        }
                    }
                    (Kind::Written, _) => {
                        check!(!sent && ended.name == u64::from(len) << 32 | u64::from(note), "an unknown write ended");
                        sent = true;
                    }
                    _ => check!(false, "a completion that nobody asked for"),
                }
            }
        }
        Ok(())
    }
}

/// Each rail starts a fresh timeout interval. Reuse its deadline so successful
/// exchanges need neither another clock read nor any diagnostic formatting.
#[cold]
fn exchange_timeout(wait: &Patience, timeout: Duration, sent: bool, received: bool) -> Error {
    let elapsed = timeout + wait.end.elapsed();
    Error(format!(
        "host exchange timeout rail_wait_us={} sent={sent} received={received}",
        elapsed.as_micros()
    ))
}

/// Says when it is too late. It looks at the clock now and then only.
pub struct Patience {
    end: Instant,
    looks: u32,
}

impl Patience {
    pub fn new(time: Duration) -> Self {
        Self { end: Instant::now() + time, looks: 0 }
    }

    pub fn lasts(&mut self) -> bool {
        self.looks = self.looks.wrapping_add(1);
        !self.looks.is_multiple_of(4096) || Instant::now() <= self.end
    }
}

/// Both rails to one peer.
pub struct Link {
    rails: [Rail; 2],
    /// What goes out, and what comes in, in two halves that take turns.
    buffers: [Arc<Pages>; 2],
    number: u32,
    /// Both ends know each other, and no exchange has failed.
    works: bool,
    /// The rank at the other end, for whoever reads an error.
    peer: Option<u32>,
}

/// What an exchange brought. Both have the same length.
pub struct Exchanged<'a> {
    pub sent: &'a [u8],
    pub got: &'a [u8],
}

impl Link {
    /// Opens both cards, and makes all queue pairs of this end. `lower` says whether this rank is the lower one of the
    /// two.
    pub fn open(cards: &Cards, lower: bool) -> Result<Self> {
        let (fill, psn) = if lower { (0x33, 0x1000) } else { (0x55, 0x2000) };
        let buffers = [Arc::new(Pages::new(BUFFER, fill)?), Arc::new(Pages::new(2 * BUFFER, 0)?)];
        let rail = |i: usize| Rail::new(i, &cards.names[i], cards.gid, &buffers, psn + 1 + i as u32);
        let rails = [rail(0)?, rail(1)?];
        Ok(Self { rails, buffers, number: 0, works: false, peer: None })
    }

    /// Says which rank is at the other end, for errors.
    pub fn leads_to(&mut self, rank: u32) {
        self.peer = Some(rank);
    }

    /// What the other end needs.
    pub fn cards(&self) -> [Card; 2] {
        self.rails.each_ref().map(|rail| rail.card)
    }

    /// The addresses of the cards of this end.
    pub fn gids(&self) -> [Gid; 2] {
        self.rails.each_ref().map(|rail| rail.gid.1)
    }

    /// Connects this end with the other one. Nothing may go out before that end has done the same.
    pub fn connect(&mut self, theirs: &[Card; 2], gids: &[Gid; 2]) -> Result<()> {
        for ((rail, card), gid) in self.rails.iter_mut().zip(theirs).zip(gids) {
            rail.connect(card, *gid)?;
        }
        self.works = true;
        Ok(())
    }

    /// Shows both cards the slab, and returns the keys that the other end needs to write to it.
    pub fn register(&mut self, slab: &Arc<Slab>) -> Result<[u32; 2]> {
        let mut keys = [0; 2];
        for (key, rail) in keys.iter_mut().zip(&mut self.rails) {
            let direct = rail.direct.as_mut().ok_or_else(|| Error("the ring's thread has this link".into()))?;
            *key = direct.register(slab)?;
        }
        Ok(keys)
    }

    /// Says where the other rank's slab is.
    pub fn bind(&mut self, address: u64, keys: [u32; 2]) {
        for (rail, key) in self.rails.iter_mut().zip(keys) {
            if let Some(direct) = &mut rail.direct {
                direct.bind(address, key);
            }
        }
    }

    /// The buffer for what goes out next.
    pub fn outgoing(&mut self) -> Result<&mut [u8]> {
        check!(self.works, "the link isn't connected, or has failed before");
        // SAFETY: `exchange` returns only once the cards have read everything, or breaks the link. No other rank may
        // write here.
        Ok(unsafe { bytes_mut(&*self.buffers[0], 0..BUFFER) })
    }

    /// Sends the first `len` bytes of `outgoing` and gets as many from the peer, which has to ask for the same:
    /// `exchange_full_duplex`. `both` asks for both rails even if there is little to send.
    pub fn exchange(&mut self, len: usize, both: bool) -> Result<Exchanged<'_>> {
        self.exchange_with_timeout(len, both, PATIENCE)
    }

    /// The timeout applies separately to each rail, as in the default exchange.
    pub(crate) fn exchange_with_timeout(&mut self, len: usize, both: bool, timeout: Duration) -> Result<Exchanged<'_>> {
        check!(self.works, "the link isn't connected, or has failed before");
        check!((1..=BUFFER).contains(&len), "an exchange of {len} bytes");
        // Whatever goes wrong now, the cards may still read and write.
        self.works = false;
        let both = (both || len as u64 > BOTH_RAILS) && len >= 2;
        let number = self.number;
        let (first, second) = halves(Piece { from: 0, at: 0, len: len as u64 }, both);
        let parts = [Some(first), second];
        let note = |rail| Exchange::note(number, len, both, rail);
        for (i, part) in parts.iter().enumerate() {
            if let Some(part) = part {
                self.rails[i].exchange.write(*part, number, note(i))?;
            }
        }
        for (i, part) in parts.iter().enumerate() {
            if let Some(part) = part {
                let done = self.rails[i].exchange.wait(part.len as u32, number, note(i), timeout);
                let peer = self.peer;
                done.map_err(|error| {
                    let whom = peer.map_or("another rank".into(), |rank| format!("rank {rank}"));
                    Error(format!(
                        "the exchange with {whom} over rail {i} (seq={number} wire_bytes={len} rail_bytes={}): {error}",
                        part.len
                    ))
                })?;
            }
        }
        self.works = true;
        self.number = number.wrapping_add(1) & NUMBERS;
        let start = (number & 1) as usize * BUFFER;
        // SAFETY: both borrows end before the next exchange. Until this rank sends that one, the peer can't begin the
        // one after it, which is the next to write to this half. And nobody writes to what went out, as `outgoing`
        // borrows the link too.
        unsafe {
            Ok(Exchanged { sent: bytes(&*self.buffers[0], 0..len), got: bytes(&*self.buffers[1], start..start + len) })
        }
    }

    /// The queue pair for messages, if this end could set it up. The other end may lack its own, so the ranks have to
    /// agree before they use it: `exchange_and_agree_capabilities`, which is the caller's.
    pub fn messages(&mut self) -> Option<&mut Messages> {
        self.rails[0].messages.as_mut()
    }

    /// Hands the writes between the slabs over to whoever drives them.
    pub fn take_direct(&mut self) -> Option<[Direct; 2]> {
        let [one, two] = &mut self.rails;
        Some([one.direct.take()?, two.direct.take()?])
    }

    /// Takes them back, so that everything is freed in the right order.
    pub fn return_direct(&mut self, direct: [Direct; 2]) {
        for (rail, direct) in self.rails.iter_mut().zip(direct) {
            rail.direct = Some(direct);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_reports_rail_wait_and_completion_directions() {
        let wait = Patience {
            end: Instant::now(),
            looks: 0,
        };
        for timeout in [PATIENCE, Duration::from_secs(30)] {
            let error = exchange_timeout(&wait, timeout, true, false);
            assert!(error.0.contains("sent=true received=false"));
            let us = error
                .0
                .split_once("rail_wait_us=")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap();
            assert!(us.parse::<u128>().unwrap() >= timeout.as_micros());
        }
    }

    #[test]
    fn a_note_has_all_fields() {
        assert_eq!(Exchange::note(5, 3, true, 1), 5 | 1 << 29 | 1 << 30 | 1 << 31);
        assert_eq!(Exchange::note(0x2000_0001, 4, false, 0), 1);
    }
}
