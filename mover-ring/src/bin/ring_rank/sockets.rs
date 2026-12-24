//! How ds41-fast's ranks find each other over sockets: `connect_control_sockets` and what follows it in
//! `06_cluster_mesh.cuh`, and `DualRailRoceLink::connect` of `rdma_direct4.cpp`.
//!
//! The mover gets the others' cards from the engine, and has no sockets. Only here are they needed, so that ranks of
//! both kinds can form one ring. So everything goes over the wire as the C++ has it, and in its order: sockets, links,
//! a meeting of all, the slabs, and the sizes that all have to agree about. For a ring of cables it is what `init` of
//! `ds41_sparknet_transport.cuh` sends.

use crate::net::{self, Hope};
use mover_ring::cables::{Offer as CableOffer, Opened};
use mover_ring::check;
use mover_ring::error::{During, Error, Result};
use mover_ring::layout::{PEERS, RANKS, SLAB, checksum};
use mover_ring::link::{BUFFER, Card, Cards, Gid, Link};
use mover_ring::map::Map;
use mover_ring::memory::Memory;
use mover_ring::mesh::Mesh;
use mover_ring::rounds::{BOTH_CABLES, BOTH_RAILS, ONE_PHASE, partner};
use mover_ring::slab::Slab;
use mover_ring::sparknet::ONE_LANE;
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a rank waits for the others while they start.
const START: Duration = Duration::from_secs(180);
const HANDSHAKE: u32 = 0x4453_5357;
/// The same if there is no switch.
const CABLES: u32 = 0x4453_534E;
const AGREEMENT: u32 = 0x534E_5731;
const MEETING: u32 = 0x524F_4345;
const SLABS: u32 = 0x534C_4142;
const TOKEN: u32 = 0x5244_5932;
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
    fn connect(me: u32, addresses: &Addresses, kind: u32, layers: u32, end: Instant) -> Result<Self> {
        let hello = |rank: u32| {
            let mut bytes = [0; 16];
            for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip([kind, rank, RANKS as u32, layers]) {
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

    /// Everybody gets what everybody says.
    fn share<const N: usize>(&self, mine: [u8; N], end: Instant) -> Result<[[u8; N]; RANKS]> {
        let mut all = [mine; RANKS];
        if self.me != 0 {
            net::send(&self.streams[0], &mine, end)?;
            for one in &mut all {
                *one = net::receive(&self.streams[0], end)?;
            }
            return Ok(all);
        }
        for (to, stream) in all[1..].iter_mut().zip(&self.streams) {
            *to = net::receive(stream, end)?;
        }
        for stream in &self.streams {
            net::send(stream, all.as_flattened(), end)?;
        }
        Ok(all)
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

/// Connects with all others, and starts the thread that serves the kernels. All ranks have to call this within `START`.
pub fn connect(me: u32, addresses: &Addresses, layers: u32, slab: Slab) -> Result<(Mesh, Sockets)> {
    let (slab, end) = (Arc::new(slab), Instant::now() + START);
    let sockets = Sockets::connect(me, addresses, HANDSHAKE, layers, end).during("the sockets")?;
    // In the order of the pairs, as all ranks have to take them.
    let mut found: [Option<Link>; PEERS] = [None, None, None];
    for low in 0..RANKS as u32 {
        for high in low + 1..RANKS as u32 {
            if me == low || me == high {
                let (address, port) = (addresses.ranks[low as usize], addresses.port(4 * low + high)?);
                let link = link((address, port), me == low, end, &|| sockets.are_open());
                found[(low ^ high) as usize - 1] = Some(link.during(format!("the link from {low} to {high}"))?);
            }
        }
    }
    let [Some(one), Some(two), Some(three)] = found else { return Err(Error("a link is missing".into())) };
    let mut links = [one, two, three];
    sockets.meet(end)?;
    connect_slabs(me, &sockets, &mut links, &slab, Instant::now() + START)?;
    Ok((Mesh::start(me, links, slab, None)?, sockets))
}

/// The same for a ring of cables, as `map` has it: `SparknetTransport::init`, and what `connect` does around it.
pub fn connect_cables(me: u32, addresses: &Addresses, layers: u32, slab: Slab, map: &Path) -> Result<(Mesh, Sockets)> {
    let end = Instant::now() + START;
    let sockets = Sockets::connect(me, addresses, CABLES, layers, end).during("the sockets")?;
    let map = Map::load(map, me)?.0;
    let mut agreement = [0; 32];
    let sizes = [u64::from(AGREEMENT) | 1 << 32, (map.lanes | ONE_LANE << 32) as u64, SLAB as u64, checksum()];
    for (to, size) in agreement.as_chunks_mut::<8>().0.iter_mut().zip(sizes) {
        to.copy_from_slice(&size.to_le_bytes());
    }
    check!(sockets.share(agreement, end)? == [agreement; RANKS], "the ranks were built with other sizes, or lanes");
    let mut opened = Opened::new(&map, Arc::new(slab))?;
    let own = *opened.offer();
    let (meshes, hosts) = (sockets.share(own.mesh, end)?, sockets.share(own.host, end)?);
    let offers = std::array::from_fn(|rank| CableOffer {
        rank: rank as u32,
        slab: if rank == me as usize { own.slab } else { 4096 },
        mesh: meshes[rank],
        host: hosts[rank],
        ..own
    });
    opened.connect(&offers)?;
    let mesh = opened.start(None)?;
    sockets.meet(end)?;
    agree_sizes(&sockets, BOTH_CABLES, end)?;
    Ok((mesh, sockets))
}

/// One link. The lower rank listens at `at`: `DualRailRoceLink::connect`.
fn link(at: (Ipv4Addr, u16), listens: bool, end: Instant, hope: Hope) -> Result<Link> {
    let mut link = Link::open(&Cards::default(), listens)?;
    let socket = if listens {
        net::accept(&net::listen(at.0, at.1)?, end, hope)?
    } else {
        net::connect(SocketAddrV4::new(at.0, at.1), end, hope)?
    };
    for (card, gid) in link.cards().iter().zip(link.gids()) {
        net::send(&socket, &encode(card, gid), end)?;
    }
    let (one, two) = (decode(&net::receive(&socket, end)?)?, decode(&net::receive(&socket, end)?)?);
    link.connect(&[one.0, two.0], &[one.1, two.1])?;
    net::send(&socket, &TOKEN.to_le_bytes(), end)?;
    check!(net::receive(&socket, end)? == TOKEN.to_le_bytes(), "the peer isn't ready");
    Ok(link)
}

/// `exchange_and_bind_direct_slabs`, and then the sizes.
fn connect_slabs(me: u32, sockets: &Sockets, links: &mut [Link; PEERS], slab: &Arc<Slab>, end: Instant) -> Result<()> {
    // Whatever goes wrong here, the others hear of it.
    let mut offer = Offer { ready: true, ..Offer::default() };
    let mut trouble = None;
    for (area, link) in links.iter_mut().enumerate() {
        let keys = link.register(slab).unwrap_or_else(|error| {
            trouble.get_or_insert(error);
            [0; 2]
        });
        offer.slabs[partner(me, area as u32) as usize] =
            SlabAt { address: slab.start() as u64, bytes: SLAB as u64, keys, checksum: checksum() };
    }
    offer.ready = trouble.is_none();
    let theirs = Offer::decode(&sockets.agree(offer.encode(), Offer::swap, end)?).filter(|offer| offer.ready);
    if let Some(theirs) = &theirs {
        for (area, link) in links.iter_mut().enumerate() {
            let slab = theirs.slabs[partner(me, area as u32) as usize];
            link.bind(slab.address, slab.keys);
        }
    }
    if !sockets.all(theirs.is_some(), end)? {
        return Err(trouble.unwrap_or_else(|| Error("the slabs of the ranks don't fit together".into())));
    }
    agree_sizes(sockets, BOTH_RAILS, end)
}

/// `exchange_and_agree_wire_thresholds`
fn agree_sizes(sockets: &Sockets, both_rails: u64, end: Instant) -> Result<()> {
    let mut mine = [0; 40];
    let sizes = [both_rails, OTHER_SIZES[0], ONE_PHASE, OTHER_SIZES[1], OTHER_SIZES[2]];
    for (to, size) in mine.as_chunks_mut::<8>().0.iter_mut().zip(sizes) {
        to.copy_from_slice(&size.to_le_bytes());
    }
    let same = |all: &[[u8; 40]; RANKS]| [if all.iter().all(|sizes| *sizes == mine) { mine } else { [0; 40] }; RANKS];
    check!(sockets.agree(mine, same, end)? == mine, "the ranks were built with other sizes");
    Ok(())
}

const CARD: usize = 72;

/// A card as `QpInfo` has it.
fn encode(card: &Card, gid: Gid) -> [u8; CARD] {
    let mut bytes = [0; CARD];
    let mut at = 0;
    let mut put = |field: &[u8]| {
        bytes[at..at + field.len()].copy_from_slice(field);
        at += field.len();
    };
    for word in [card.exchange.0, card.exchange.1, card.key, card.direct.0] {
        put(&word.to_le_bytes());
    }
    put(&card.address.to_le_bytes());
    put(&(BUFFER as u64).to_le_bytes());
    for word in [card.direct.1, card.messages.0, card.messages.1, card.messages_key] {
        put(&word.to_le_bytes());
    }
    put(&card.messages_address.to_le_bytes());
    put(&gid);
    bytes
}

fn decode(bytes: &[u8; CARD]) -> Result<(Card, Gid)> {
    let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let long = |at: usize| u64::from(word(at)) | u64::from(word(at + 4)) << 32;
    check!(long(24) == BUFFER as u64, "the peer has buffers of {} bytes", long(24));
    let card = Card {
        exchange: (word(0), word(4)),
        key: word(8),
        direct: (word(12), word(32)),
        address: long(16),
        messages: (word(36), word(40)),
        messages_key: word(44),
        messages_address: long(48),
    };
    Ok((card, std::array::from_fn(|i| bytes[56 + i])))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_comes_back() {
        let card = Card {
            exchange: (1, 2),
            key: 3,
            direct: (4, 5),
            address: 6 << 40,
            messages: (8, 9),
            messages_key: 10,
            messages_address: 11 << 40,
        };
        let mut bytes = encode(&card, [12; 16]);
        assert_eq!(decode(&bytes).ok(), Some((card, [12; 16])));
        assert_eq!(&bytes[..20], &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        bytes[24] = 1;
        assert!(decode(&bytes).is_err());
    }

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
