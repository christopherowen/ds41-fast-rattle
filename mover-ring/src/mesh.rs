//! All that connects one rank with the three others: `ClusterMesh` in `06_cluster_mesh.cuh`, as far as the ring needs
//! it.
//!
//! The order is the C++'s: sockets, links, a meeting of all, the slabs, and the sizes that all have to agree about.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Result};
use crate::hosts::Hosts;
use crate::layout::{PEERS, RANKS, SLAB, checksum, fault};
use crate::link::{Link, Meeting, Messages};
use crate::memory::Memory;
use crate::net;
use crate::rounds::{BOTH_RAILS, ONE_PHASE, partner};
use crate::serve::{Counts, Cpus, Server};
use crate::slab::Slab;
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a rank waits for the others while they start.
pub const START: Duration = Duration::from_secs(180);
const HANDSHAKE: u32 = 0x4453_5357;
const MEETING: u32 = 0x524F_4345;
const SLABS: u32 = 0x534C_4142;
/// The most bytes of one exchange between CPUs, whether gathers use phases, and one more limit, which nothing here
/// uses.
const OTHER_SIZES: [u64; 3] = [12 << 20, 1, 0];

/// Where the ranks are. Rank 0 listens at `port + 100 + rank` for each other rank, and the lower rank of a link at
/// `port + 4 * lower + higher`.
#[derive(Clone, Copy, Debug)]
pub struct Addresses {
    pub ranks: [Ipv4Addr; RANKS],
    pub port: u16,
}

impl Addresses {
    fn port(&self, offset: u32) -> Result<u16> {
        u16::try_from(u32::from(self.port) + offset).during("there is no such port")
    }
}

/// The sockets between rank 0 and the others. Rank 0 has three of them, and the others have one.
pub struct Sockets {
    me: u32,
    streams: Vec<TcpStream>,
}

impl Sockets {
    /// Connects, and makes sure that all ranks run the same model: `connect_control_sockets`.
    fn connect(me: u32, addresses: &Addresses, layers: u32, end: Instant) -> Result<Self> {
        let hello = |rank: u32| {
            let mut bytes = [0; 16];
            for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip([HANDSHAKE, rank, RANKS as u32, layers]) {
                to.copy_from_slice(&word.to_le_bytes());
            }
            bytes
        };
        if me == 0 {
            // All listen first, so that the others may come in any order.
            let listeners = (1..RANKS as u32).map(|rank| net::listen(addresses.ranks[0], addresses.port(100 + rank)?));
            let listeners = listeners.collect::<Result<Vec<_>>>()?;
            let streams = listeners
                .iter()
                .zip(1..)
                .map(|(listener, rank)| net::accept(listener, end, &|| Ok(())).during(format!("rank {rank}")));
            let sockets = Self { me, streams: streams.collect::<Result<_>>()? };
            for (stream, rank) in sockets.streams.iter().zip(1..) {
                check!(
                    net::receive(stream, end).during(format!("rank {rank}"))? == hello(rank),
                    "rank {rank} runs something else"
                );
            }
            sockets.tell(&[hello(0); 3], end)?;
            Ok(sockets)
        } else {
            let stream =
                net::connect(SocketAddrV4::new(addresses.ranks[0], addresses.port(100 + me)?), end, &|| Ok(()))?;
            net::send(&stream, &hello(me), end)?;
            check!(net::receive(&stream, end)? == hello(0), "rank 0 runs something else");
            Ok(Self { me, streams: vec![stream] })
        }
    }

    /// The socket to a rank. The others only have one to rank 0.
    pub fn to(&self, rank: u32) -> Result<&TcpStream> {
        let found = if self.me == 0 { (rank as usize).checked_sub(1) } else { (rank == 0).then_some(0) };
        found
            .and_then(|i| self.streams.get(i))
            .ok_or_else(|| crate::error::Error(format!("there is no socket to rank {rank}")))
    }

    /// Rank 0 tells each other rank something.
    fn tell<const N: usize>(&self, texts: &[[u8; N]; PEERS], end: Instant) -> Result<()> {
        for (stream, text) in self.streams.iter().zip(texts) {
            net::send(stream, text, end)?;
        }
        Ok(())
    }

    /// Rank 0 hears something from all, and each other rank then hears what `answer` makes of it. Rank 0 gets it too.
    fn agree<const N: usize>(
        &self,
        mine: [u8; N],
        answer: impl Fn(&[[u8; N]; RANKS]) -> [[u8; N]; RANKS],
        end: Instant,
    ) -> Result<[u8; N]> {
        if self.me != 0 {
            net::send(&self.streams[0], &mine, end)?;
            return net::receive(&self.streams[0], end);
        }
        let mut all = [mine; RANKS];
        for (to, stream) in all[1..].iter_mut().zip(&self.streams) {
            *to = net::receive(stream, end)?;
        }
        let [own, others @ ..] = answer(&all);
        self.tell(&others, end)?;
        Ok(own)
    }

    /// Fails if another rank has ended. Rank 0 sees that of all, and the others see it of rank 0, which then ends too.
    fn are_open(&self) -> Result<()> {
        self.streams.iter().try_for_each(net::is_open)
    }

    /// Goes on once all ranks are here: `control_ready_barrier`.
    pub fn meet(&self, end: Instant) -> Result<()> {
        let word = MEETING.to_le_bytes();
        let all_said = |all: &[[u8; 4]; RANKS]| [if *all == [word; RANKS] { word } else { [0; 4] }; RANKS];
        check!(self.agree(word, all_said, end)? == word, "the ranks aren't at the same point");
        Ok(())
    }

    /// Whether all ranks say yes.
    fn all(&self, yes: bool, end: Instant) -> Result<bool> {
        let all_say = |all: &[[u8; 4]; RANKS]| [u32::from(all.iter().all(|word| *word != [0; 4])).to_le_bytes(); RANKS];
        Ok(self.agree(u32::from(yes).to_le_bytes(), all_say, end)? != [0; 4])
    }
}

/// Where a rank's slab is, for one other rank: `DirectSlabMrInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlabAt {
    address: u64,
    bytes: u64,
    keys: [u32; 2],
    checksum: u64,
}

/// Whether a rank's slab is ready, and where each other rank finds it: `SlabExchangeMsg`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Offer {
    ready: bool,
    slabs: [SlabAt; RANKS],
}

impl Offer {
    const BYTES: usize = 8 + 32 * RANKS;

    fn encode(&self) -> [u8; Self::BYTES] {
        let mut bytes = [0; Self::BYTES];
        bytes[..4].copy_from_slice(&SLABS.to_le_bytes());
        bytes[4..8].copy_from_slice(&u32::from(self.ready).to_le_bytes());
        for (to, slab) in bytes[8..].as_chunks_mut::<32>().0.iter_mut().zip(&self.slabs) {
            to[..8].copy_from_slice(&slab.address.to_le_bytes());
            to[8..16].copy_from_slice(&slab.bytes.to_le_bytes());
            to[16..20].copy_from_slice(&slab.keys[0].to_le_bytes());
            to[20..24].copy_from_slice(&slab.keys[1].to_le_bytes());
            to[24..].copy_from_slice(&slab.checksum.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8; Self::BYTES]) -> Option<Self> {
        let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i]));
        let long = |at: usize| u64::from(word(at)) | u64::from(word(at + 4)) << 32;
        let slab = |at: usize| SlabAt {
            address: long(at),
            bytes: long(at + 8),
            keys: [word(at + 16), word(at + 20)],
            checksum: long(at + 24),
        };
        (word(0) == SLABS).then(|| Self { ready: word(4) != 0, slabs: std::array::from_fn(|rank| slab(8 + 32 * rank)) })
    }

    /// Gives each rank what the others have for it, if all are ready and have the same slab.
    fn swap(all: &[[u8; Self::BYTES]; RANKS]) -> [[u8; Self::BYTES]; RANKS] {
        let offers = all.each_ref().map(Self::decode);
        let fine = |offer: &Option<Self>, rank: usize| {
            let same = |slab: &SlabAt| slab.address != 0 && slab.bytes == SLAB as u64 && slab.checksum == checksum();
            offer.is_some_and(|offer| offer.ready && (0..RANKS).all(|other| other == rank || same(&offer.slabs[other])))
        };
        let ready = offers.iter().enumerate().all(|(rank, offer)| fine(offer, rank));
        std::array::from_fn(|rank| {
            let of = |other: usize| {
                offers[other].filter(|_| ready && other != rank).map_or(SlabAt::default(), |offer| offer.slabs[rank])
            };
            Self { ready, slabs: std::array::from_fn(of) }.encode()
        })
    }
}

/// One rank of the running ring.
pub struct Mesh {
    me: u32,
    sockets: Sockets,
    server: Option<Server>,
    links: [Link; PEERS],
    slab: Arc<Slab>,
}

impl Mesh {
    /// Connects with all others, and starts the thread that serves the kernels. All ranks have to call this within
    /// `START`.
    pub fn connect(me: u32, addresses: &Addresses, layers: u32, slab: Slab, cpus: Option<Cpus>) -> Result<Self> {
        check!((me as usize) < RANKS, "there is no rank {me}");
        let end = Instant::now() + START;
        let sockets = Sockets::connect(me, addresses, layers, end).during("the sockets")?;
        // In the order of the pairs, as all ranks have to take them.
        let mut found: [Option<Link>; PEERS] = [None, None, None];
        for low in 0..RANKS as u32 {
            for high in low + 1..RANKS as u32 {
                if me == low || me == high {
                    let address = addresses.ranks[low as usize];
                    let meeting = Meeting { address, port: addresses.port(4 * low + high)?, listens: me == low };
                    found[(low ^ high) as usize - 1] = Some(
                        Link::connect(meeting, end, &|| sockets.are_open())
                            .during(format!("the link from {low} to {high}"))?,
                    );
                }
            }
        }
        let [Some(one), Some(two), Some(three)] = found else {
            return Err(crate::error::Error("a link is missing".into()));
        };
        sockets.meet(end)?;
        let mut mesh = Self { me, sockets, server: None, links: [one, two, three], slab: Arc::new(slab) };
        mesh.connect_slabs(cpus, Instant::now() + START)?;
        Ok(mesh)
    }

    /// `exchange_and_bind_direct_slabs`, `exchange_and_agree_wire_thresholds`, and the start of the thread
    fn connect_slabs(&mut self, cpus: Option<Cpus>, end: Instant) -> Result<()> {
        let mut direct = Vec::new();
        for link in &mut self.links {
            direct.extend(link.take_direct());
        }
        let Ok(mut direct) = <[_; PEERS]>::try_from(direct) else {
            return Err(crate::error::Error("a link is in use".into()));
        };
        // Whatever goes wrong here, the others hear of it.
        let mut offer = Offer { ready: true, ..Offer::default() };
        let mut trouble = None;
        for (area, rails) in direct.iter_mut().enumerate() {
            let mut keys = [0; 2];
            for (key, rail) in keys.iter_mut().zip(rails) {
                match rail.register(&self.slab) {
                    Ok(found) => *key = found,
                    Err(error) => trouble = trouble.or(Some(error)),
                }
            }
            let slab = SlabAt { address: self.slab.start() as u64, bytes: SLAB as u64, keys, checksum: checksum() };
            offer.slabs[partner(self.me, area as u32) as usize] = slab;
        }
        offer.ready = trouble.is_none();
        let theirs = Offer::decode(&self.sockets.agree(offer.encode(), Offer::swap, end)?).filter(|offer| offer.ready);
        if let Some(theirs) = &theirs {
            for (area, rails) in direct.iter_mut().enumerate() {
                let slab = theirs.slabs[partner(self.me, area as u32) as usize];
                for (key, rail) in slab.keys.into_iter().zip(rails) {
                    rail.bind(slab.address, key);
                }
            }
        }
        let connected = self.sockets.all(theirs.is_some(), end)?;
        let agreed = if connected { self.agree_about_sizes(end) } else { Ok(()) };
        if let (true, Ok(())) = (connected, &agreed) {
            self.server = Some(Server::start(self.me, self.slab.clone(), direct, cpus)?);
            return Ok(());
        }
        for (link, direct) in self.links.iter_mut().zip(direct) {
            link.return_direct(direct);
        }
        agreed?;
        Err(trouble.unwrap_or_else(|| crate::error::Error("the slabs of the ranks don't fit together".into())))
    }

    /// In the C++ the ranks take the most careful of what they have. Here the sizes are constants, and a rank that has
    /// others is an error.
    fn agree_about_sizes(&self, end: Instant) -> Result<()> {
        let mut mine = [0; 40];
        let sizes = [BOTH_RAILS, OTHER_SIZES[0], ONE_PHASE, OTHER_SIZES[1], OTHER_SIZES[2]];
        for (to, size) in mine.as_chunks_mut::<8>().0.iter_mut().zip(sizes) {
            to.copy_from_slice(&size.to_le_bytes());
        }
        let same =
            |all: &[[u8; 40]; RANKS]| [if all.iter().all(|sizes| *sizes == mine) { mine } else { [0; 40] }; RANKS];
        check!(self.sockets.agree(mine, same, end)? == mine, "the ranks were built with other sizes");
        Ok(())
    }

    pub fn me(&self) -> u32 {
        self.me
    }

    pub fn slab(&self) -> &Arc<Slab> {
        &self.slab
    }

    pub fn sockets(&self) -> &Sockets {
        &self.sockets
    }

    /// Lets the CPUs of all ranks exchange something. If it fails, then the ring stops too, because the ranks no longer
    /// agree.
    pub fn hosts<T>(&mut self, work: impl FnOnce(&mut Hosts<'_>) -> Result<T>) -> Result<T> {
        self.is_well()?;
        self.exchange(work)
    }

    /// `vote_bool_all_ranks`. A no (2) is recoverable. A fault (3) has to reach the other ranks even if the
    /// GPU ring has stopped. Only the vote may still use the separate host links, which refuse a broken link.
    pub fn vote(&mut self, yes: bool) -> Result<bool> {
        let health = self.drain().and_then(|()| self.is_well());
        let mine = if health.is_err() {
            3u64
        } else if yes {
            1
        } else {
            2
        };
        self.exchange(|hosts| {
            let all = hosts.small(&mine.to_le_bytes())?;
            health?;
            let mut agreed = true;
            for (rank, &word) in all.as_chunks::<8>().0.iter().enumerate() {
                let vote = u64::from_le_bytes(word);
                check!(matches!(vote, 1 | 2), "rank {rank} reported a ring fault or an invalid vote: {vote}");
                agreed &= vote == 1;
            }
            Ok(agreed)
        })
    }

    fn exchange<T>(&mut self, work: impl FnOnce(&mut Hosts<'_>) -> Result<T>) -> Result<T> {
        let done = work(&mut Hosts { me: self.me, links: &mut self.links });
        if done.is_err() {
            self.slab.stop_for(fault::NETWORK);
        }
        done
    }

    /// The queue pair for messages to or from another rank, if this rank could set it up. See `Link::messages` for what
    /// the ranks have to agree on first.
    pub fn messages(&mut self, rank: u32) -> Option<&mut Messages> {
        self.links.get_mut(((self.me ^ rank) as usize).checked_sub(1)?)?.messages()
    }

    /// Fails if the ring has stopped: `check_ring_fault`.
    pub fn is_well(&self) -> Result<()> {
        check!(self.slab.fault() == fault::NONE, "the ring has stopped: fault {}", self.slab.fault());
        Ok(())
    }

    /// Waits until all that the kernels asked for has gone out.
    pub fn drain(&self) -> Result<()> {
        self.server.as_ref().map_or(Ok(()), Server::drain)
    }

    pub fn counts(&self) -> Counts {
        self.server.as_ref().map_or(Counts { operations: 0, writes: 0 }, Server::counts)
    }

    /// Ends the thread and all connections, and returns the slab. No card uses it any more. The kernels have to be done
    /// before it goes.
    pub fn close(mut self) -> Arc<Slab> {
        self.end();
        self.slab.clone()
    }

    fn end(&mut self) {
        if let Some(direct) = self.server.take().and_then(Server::stop) {
            for (link, direct) in self.links.iter_mut().zip(direct) {
                link.return_direct(direct);
            }
        }
    }
}

impl Drop for Mesh {
    fn drop(&mut self) {
        self.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offers() -> [Offer; RANKS] {
        std::array::from_fn(|rank| Offer {
            ready: true,
            slabs: std::array::from_fn(|other| {
                if rank == other {
                    SlabAt::default()
                } else {
                    let key = (10 * rank + other) as u32;
                    SlabAt {
                        address: 4096 * (rank as u64 + 1),
                        bytes: SLAB as u64,
                        keys: [key, key + 100],
                        checksum: checksum(),
                    }
                }
            }),
        })
    }

    #[test]
    fn everybody_gets_the_keys_for_it() {
        let answers = Offer::swap(&offers().map(|offer| offer.encode()));
        for (rank, answer) in answers.iter().enumerate() {
            let answer = Offer::decode(answer).unwrap();
            assert!(answer.ready);
            for other in (0..RANKS).filter(|other| *other != rank) {
                assert_eq!(answer.slabs[other], offers()[other].slabs[rank]);
            }
        }
    }

    #[test]
    fn one_bad_slab_stops_all() {
        let spoil: [fn(&mut Offer); 4] = [
            |offer| offer.ready = false,
            |offer| offer.slabs[0].address = 0,
            |offer| offer.slabs[1].bytes -= 1,
            |offer| offer.slabs[3].checksum ^= 1,
        ];
        for spoil in spoil {
            let mut offers = offers();
            spoil(&mut offers[2]);
            for answer in Offer::swap(&offers.map(|offer| offer.encode())) {
                assert_eq!(Offer::decode(&answer), Some(Offer::default()));
            }
        }
        let mut bytes = offers().map(|offer| offer.encode());
        bytes[1][0] ^= 1;
        assert!(Offer::swap(&bytes).iter().all(|answer| Offer::decode(answer) == Some(Offer::default())));
    }
}
