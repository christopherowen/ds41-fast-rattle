//! All that connects one rank with the three others: `ClusterMesh` in `06_cluster_mesh.cuh`, as far as the ring needs
//! it.
//!
//! A rank opens its cards and makes an `Offer`. The caller carries all four offers to all ranks, and decides whether
//! they fit together. Then each rank connects, and once all have, each starts its thread. Nothing here waits for
//! another rank before that.

#![forbid(unsafe_code)]

use crate::cables;
use crate::error::{During, Error, Result};
use crate::hosts::{HostPair, Hosts, Pairs, Triangle};
use crate::layout::{PEERS, RANKS, SLAB, checksum, checksum_for, fault};
use crate::link::{self, Card, Cards, Gid, Link, PATIENCE, Patience};
use crate::memory::Memory;
use crate::rounds::{BOTH_RAILS, ONE_PHASE, partner};
use crate::serve::{Counts, Cpus, Server, Wires};
use crate::slab::Slab;
use crate::sparknet::{self, Host, Writer};
use crate::topology::{WorldSize, peer_index, peer_rank, ring_slab_bytes};
use crate::{check, drive};
use std::sync::Arc;

/// What has to be the same on all ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// Of all places in the slab.
    pub checksum: u64,
    pub slab: u64,
    /// From how many bytes on a piece uses both rails, and up to how many it goes without phases.
    pub both_rails: u64,
    pub one_phase: u64,
    /// The most bytes of a rank's piece in one operation.
    pub most: u64,
}

impl Sizes {
    pub fn ours() -> Self {
        Self {
            checksum: checksum(),
            slab: SLAB as u64,
            both_rails: BOTH_RAILS,
            one_phase: ONE_PHASE,
            most: drive::most::SUM,
        }
    }

    /// World-aware wire sizes (`TP1..TP4`). Identical to `Sizes::ours()` for TP4 switched.
    pub fn for_world(world: WorldSize, cables: bool) -> Self {
        Self {
            checksum: checksum_for(world),
            slab: ring_slab_bytes(world) as u64,
            both_rails: world.default_rsbal_min_bytes(cables),
            one_phase: ONE_PHASE,
            most: drive::most::SUM,
        }
    }
}

/// What one other rank needs to reach this one: the queue pairs of both rails, and the keys to the slab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Way {
    pub cards: [Card; 2],
    pub keys: [u32; 2],
}

/// What a rank tells the others about itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub rank: u32,
    pub sizes: Sizes,
    /// Where its slab starts.
    pub slab: u64,
    pub gids: [Gid; 2],
    /// The way to it for each other rank. The one for itself is empty.
    pub ways: [Way; RANKS],
}

impl Offer {
    /// Fails if `me` can't connect with the rank that made this. That rank should have the number `rank`.
    fn suits(&self, me: u32, rank: u32) -> Result<()> {
        self.suits_world(me, rank, WorldSize::Tp4, &Sizes::ours())
    }

    /// World-aware offer validation for `world in {2, 3, 4}`.
    pub fn suits_world(&self, me: u32, rank: u32, world: WorldSize, expected: &Sizes) -> Result<()> {
        check!(world.uses_ring(), "TP1 does not exchange RDMA offers");
        check!(world.valid_rank(me) && world.valid_rank(rank) && me != rank, "invalid rank pair ({me}, {rank})");
        check!(self.rank == rank, "this is from rank {}", self.rank);
        check!(self.sizes == *expected, "it was built with other sizes");
        check!(self.slab != 0 && self.slab.is_multiple_of(4096), "its slab doesn't start at a page");
        for card in &self.ways[me as usize].cards {
            check!(card.exchange.0 != 0 && card.direct.0 != 0 && card.address != 0, "a queue pair is missing");
        }
        check!(!self.gids.contains(&[0; 16]), "a card has no address");
        Ok(())
    }
}

/// One rank that has opened its cards, and doesn't know the others yet, or not all of them.
pub struct Opened {
    me: u32,
    links: [Link; PEERS],
    slab: Arc<Slab>,
    offer: Offer,
    connected: bool,
}

impl Opened {
    /// Opens the cards, makes the queue pairs for all others, and shows the cards the slab.
    pub fn new(me: u32, cards: &Cards, slab: Arc<Slab>) -> Result<Self> {
        check!((me as usize) < RANKS, "there is no rank {me}");
        let open = |area| {
            let rank = partner(me, area);
            Link::open(cards, me < rank).during(format!("the link to rank {rank}"))
        };
        let links = [open(0)?, open(1)?, open(2)?];
        let (slab_at, gids) = (slab.start() as u64, links[0].gids());
        let offer = Offer { rank: me, sizes: Sizes::ours(), slab: slab_at, gids, ways: Default::default() };
        let mut opened = Self { me, links, slab, offer, connected: false };
        for (area, link) in opened.links.iter_mut().enumerate() {
            let keys = link.register(&opened.slab).during("the cards can't use the slab")?;
            opened.offer.ways[partner(me, area as u32) as usize] = Way { cards: link.cards(), keys };
        }
        Ok(opened)
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    pub fn slab(&self) -> &Arc<Slab> {
        &self.slab
    }

    /// Connects with all others. Returns for each rank whether messages can go to and from it, as far as this end
    /// knows.
    pub fn connect(&mut self, offers: &[Offer; RANKS]) -> Result<[bool; RANKS]> {
        check!(!self.connected, "the ranks are connected already");
        check!(offers[self.me as usize] == self.offer, "rank {} has offered something else", self.me);
        let mut messages = [false; RANKS];
        for (area, link) in self.links.iter_mut().enumerate() {
            let rank = partner(self.me, area as u32);
            let offer = &offers[rank as usize];
            offer.suits(self.me, rank).during(format!("the offer of rank {rank}"))?;
            let way = &offer.ways[self.me as usize];
            link.connect(&way.cards, &offer.gids).during(format!("the link to rank {rank}"))?;
            link.bind(offer.slab, way.keys);
            messages[rank as usize] = link.messages().is_some();
        }
        self.connected = true;
        Ok(messages)
    }

    /// Starts the thread that serves the kernels. All ranks have to be connected.
    pub fn start(self, cpus: Option<Cpus>) -> Result<Mesh> {
        check!(self.connected, "the ranks aren't connected");
        Mesh::start(self.me, self.links, self.slab, cpus)
    }
}

/// One rank of any ring world (`TP2`, `TP3`, or `TP4`) that has opened its cards for its
/// `world.peers()` remote neighbors and validates offers using `Offer::suits_world`.
pub struct OpenedWorld {
    world: WorldSize,
    me: u32,
    cables: bool,
    links: Vec<Link>,
    slab: Arc<Slab>,
    offer: Offer,
    connected: bool,
}

impl OpenedWorld {
    /// Opens cards and registers the slab for `world in {Tp2, Tp3, Tp4}`.
    pub fn new(world: WorldSize, me: u32, cables: bool, cards: &Cards, slab: Arc<Slab>) -> Result<Self> {
        check!(world.uses_ring(), "TP1 uses LocalIdentity and does not open RDMA links");
        check!(world.valid_rank(me), "there is no rank {me} in {world:?}");
        let mut links = Vec::with_capacity(world.peers());
        for area in 0..world.peers() as u32 {
            let rank = peer_rank(me, area, world).expect("valid peer rank");
            links.push(Link::open(cards, me < rank).during(format!("the link to rank {rank}"))?);
        }
        let (slab_at, gids) = (slab.start() as u64, links[0].gids());
        let offer = Offer {
            rank: me,
            sizes: Sizes::for_world(world, cables),
            slab: slab_at,
            gids,
            ways: Default::default(),
        };
        let mut opened = Self { world, me, cables, links, slab, offer, connected: false };
        for (area, link) in opened.links.iter_mut().enumerate() {
            let keys = link.register(&opened.slab).during("the cards can't use the slab")?;
            let peer = peer_rank(me, area as u32, world).expect("valid peer rank");
            opened.offer.ways[peer as usize] = Way { cards: link.cards(), keys };
        }
        Ok(opened)
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    /// Validates and binds all `world` offers (`offers.len() == world.as_usize()`).
    pub fn connect(&mut self, offers: &[Offer]) -> Result<Vec<bool>> {
        check!(!self.connected, "the ranks are connected already");
        let w = self.world.as_usize();
        check!(offers.len() == w, "expected {w} offers for {:?}, got {}", self.world, offers.len());
        check!(offers[self.me as usize] == self.offer, "rank {} has offered something else", self.me);
        let expected = Sizes::for_world(self.world, self.cables);
        let mut messages = vec![false; w];
        for (area, link) in self.links.iter_mut().enumerate() {
            let rank = peer_rank(self.me, area as u32, self.world).expect("valid peer rank");
            let offer = &offers[rank as usize];
            offer.suits_world(self.me, rank, self.world, &expected).during(format!("the offer of rank {rank}"))?;
            let way = &offer.ways[self.me as usize];
            link.connect(&way.cards, &offer.gids).during(format!("the link to rank {rank}"))?;
            link.bind(offer.slab, way.keys);
            messages[rank as usize] = link.messages().is_some();
        }
        self.connected = true;
        Ok(messages)
    }

    /// Starts the ring proxy thread and returns a running `Mesh` for `TP2`, `TP3`, or `TP4`.
    pub fn start(self, cpus: Option<Cpus>) -> Result<Mesh> {
        check!(self.connected, "the ranks aren't connected");
        match self.world {
            WorldSize::Tp4 => {
                let links: [Link; PEERS] = self.links.try_into().map_err(|_| Error("expected 3 TP4 links".into()))?;
                Mesh::start(self.me, links, self.slab, cpus)
            }
            WorldSize::Tp2 | WorldSize::Tp3 => Mesh::start_world(self.world, self.me, self.links, self.slab, cpus),
            WorldSize::Tp1 => Err(Error("TP1 uses LocalIdentity without a Mesh".into())),
        }
    }
}

/// What connects a rank with the others, beside what the ring's thread has.
enum Net {
    /// Links to rank `me ^ 1`, `me ^ 2` and `me ^ 3`, through a switch (TP4).
    Switch([Link; PEERS]),
    /// World-parameterized links (`1` for TP2, `2` for TP3, `3` for TP4).
    World(WorldSize, Vec<Link>),
    /// Cables to the rank before and the one after. The first field goes first when this ends.
    Cables(sparknet::Messages, Box<Host>),
}

/// One rank of the running ring.
pub struct Mesh {
    world: WorldSize,
    me: u32,
    server: Option<Server>,
    net: Net,
    slab: Arc<Slab>,
}

impl Mesh {
    /// Starts the thread that serves the kernels. `links` lead to rank `me ^ 1`, `me ^ 2` and `me ^ 3`, and both ends
    /// of each are connected and bound to each other's slabs.
    pub fn start(me: u32, mut links: [Link; PEERS], slab: Arc<Slab>, cpus: Option<Cpus>) -> Result<Self> {
        for (area, link) in links.iter_mut().enumerate() {
            link.leads_to(partner(me, area as u32));
        }
        let direct = links.iter_mut().filter_map(Link::take_direct).collect::<Vec<_>>();
        let Ok(direct) = <[_; PEERS]>::try_from(direct) else { return Err(Error("a link is in use".into())) };
        let direct = Box::new(direct);
        let server = Server::start(me, slab.clone(), Wires::Switch(direct), cpus)?;
        Ok(Self { world: WorldSize::Tp4, me, server: Some(server), net: Net::Switch(links), slab })
    }

    /// Starts the thread that serves the kernels for `world in {Tp2, Tp3, Tp4}` over `world.peers()` links.
    pub fn start_world(
        world: WorldSize,
        me: u32,
        mut links: Vec<Link>,
        slab: Arc<Slab>,
        cpus: Option<Cpus>,
    ) -> Result<Self> {
        check!(world.uses_ring() && world.valid_rank(me), "invalid rank {me} for {world:?}");
        check!(links.len() == world.peers(), "expected {} links for {world:?}, got {}", world.peers(), links.len());
        for (area, link) in links.iter_mut().enumerate() {
            let peer = peer_rank(me, area as u32, world).expect("valid peer rank");
            link.leads_to(peer);
        }
        let direct = links.iter_mut().filter_map(Link::take_direct).collect::<Vec<_>>();
        check!(direct.len() == world.peers(), "a link is in use");
        let server = Server::start_world(world, me, slab.clone(), Wires::World(world, direct), cpus)?;
        Ok(Self { world, me, server: Some(server), net: Net::World(world, links), slab })
    }

    /// The same for a ring of cables. All three parts of its net are connected and run.
    pub fn with_cables(
        me: u32,
        writer: Writer,
        messages: sparknet::Messages,
        host: Host,
        slab: Arc<Slab>,
        cpus: Option<Cpus>,
    ) -> Result<Self> {
        let server = Server::start(me, slab.clone(), Wires::Cables(writer), cpus)?;
        Ok(Self { world: WorldSize::Tp4, me, server: Some(server), net: Net::Cables(messages, Box::new(host)), slab })
    }

    pub fn me(&self) -> u32 {
        self.me
    }

    pub fn slab(&self) -> &Arc<Slab> {
        &self.slab
    }

    /// Fails if the ring has stopped, and says why: `check_ring_fault`.
    ///
    /// The threads that pass things on for other ranks may find a broken cable that this rank's own writes don't need.
    /// Then this stops the ring.
    pub fn is_well(&self) -> Result<()> {
        if let Net::Cables(messages, host) = &self.net
            && let Some(why) = messages.trouble().or_else(|| host.trouble())
        {
            self.slab.note(why);
            self.slab.stop_for(fault::NETWORK);
        }
        self.slab.is_well()
    }

    /// Lets the CPUs of all ranks exchange something. If it fails, then the ring stops too, because the ranks no longer
    /// agree.
    pub fn hosts<T>(&mut self, work: impl FnOnce(&mut Hosts<'_>) -> Result<T>) -> Result<T> {
        self.is_well()?;
        let me = self.me;
        let done = work(&mut match &mut self.net {
            Net::Switch(links) => Hosts::Pairs(Pairs { me, links }),
            Net::World(WorldSize::Tp2, links) => Hosts::Pair(HostPair { me, link: &mut links[0] }),
            Net::World(WorldSize::Tp3, links) => {
                let pair: &mut [Link; 2] = (&mut links[..2]).try_into().expect("2 TP3 links");
                Hosts::Triangle(Triangle { me, links: pair })
            }
            Net::World(WorldSize::Tp4, links) => {
                let three: &mut [Link; 3] = (&mut links[..3]).try_into().expect("3 TP4 links");
                Hosts::Pairs(Pairs { me, links: three })
            }
            Net::World(WorldSize::Tp1, _) => return Err(Error("TP1 has no host links".into())),
            Net::Cables(_, host) => Hosts::Ring(cables::Ring { me, host }),
        });
        if let Err(error) = &done {
            // The thread may have stopped the ring before. Then that is the reason.
            self.slab.is_well()?;
            self.slab.note(error.0.clone());
            self.slab.stop_for(fault::NETWORK);
        }
        done
    }

    /// Hears from all others over each link that later carries something else: a rank says its number. All ranks have
    /// to call this at the same time, with the same `messages`. It says whether to use the queue pairs for messages.
    pub fn greet(&mut self, messages: bool) -> Result<()> {
        let (me, ranks) = (self.me, self.world.as_u32());
        let heard = self.hosts(|hosts| hosts.small(&me.to_le_bytes()))?;
        check!(heard.iter().copied().eq((0..ranks).flat_map(u32::to_le_bytes)), "the links cross: {heard:?}");
        if !messages {
            return Ok(());
        }
        // One of each pair sends. A queue pair that takes its answers works in both directions. With cables only rank 0
        // has something to say.
        let senders = match self.net {
            Net::Switch(_) | Net::World(_, _) => ranks,
            Net::Cables(_, _) => 1,
        };
        let to = if me < senders { me + 1..ranks } else { 0..0 };
        for rank in to.clone() {
            self.send(rank, &me.to_le_bytes(), 0)?;
        }
        for rank in to {
            self.sent(rank, 0)?;
            self.answered(rank)?;
        }
        for rank in 0..me.min(senders) {
            let (mut patience, mut heard) = (Patience::new(PATIENCE), Vec::new());
            while !self.take(rank, 0, &mut heard)? {
                check!(patience.lasts(), "no message came from rank {rank}{}", self.way_from(rank));
            }
            check!(heard == rank.to_le_bytes(), "the message of rank {rank} says {heard:?}");
        }
        Ok(())
    }

    /// Over which cable a message comes, for an error.
    fn way_from(&self, rank: u32) -> String {
        if let Net::Cables(messages, _) = &self.net { messages.way_from(rank) } else { String::new() }
    }

    /// The link to another rank for messages, if this rank could set it up. See `Link::messages` for what the ranks
    /// have to agree on first.
    fn link(links: &mut [Link], world: WorldSize, me: u32, rank: u32) -> Result<&mut link::Messages> {
        let link = peer_index(me, rank, world).and_then(|area| links.get_mut(area as usize));
        link.and_then(Link::messages).ok_or_else(|| Error(format!("there are no messages to rank {rank}")))
    }

    /// The most bytes of a message.
    pub fn longest_message(&self) -> usize {
        match self.net {
            Net::Switch(_) | Net::World(_, _) => link::MESSAGE,
            Net::Cables(_, _) => sparknet::MESSAGE,
        }
    }

    /// Sends a message to another rank. They are numbered from 0 on, for each rank by itself. With cables only rank 0
    /// can send any.
    pub fn send(&mut self, to: u32, text: &[u8], seq: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, WorldSize::Tp4, self.me, to)?.send(text, seq),
            Net::World(world, links) => Self::link(links, *world, self.me, to)?.send(text, seq),
            Net::Cables(messages, _) => messages.send(to, text, seq),
        }
    }

    /// Waits until the last message to a rank has gone out, which was number `seq`.
    pub fn sent(&mut self, to: u32, seq: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, WorldSize::Tp4, self.me, to)?.sent(),
            Net::World(world, links) => Self::link(links, *world, self.me, to)?.sent(),
            Net::Cables(messages, _) => messages.sent(to, seq),
        }
    }

    /// A rank has answered all messages up to now.
    pub fn answered(&mut self, rank: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, WorldSize::Tp4, self.me, rank)?.answered(),
            Net::World(world, links) => Self::link(links, *world, self.me, rank)?.answered(),
            Net::Cables(messages, _) => messages.answered(rank)?,
        }
        Ok(())
    }

    /// Takes message `seq` of another rank if it is there, and puts it into `to`.
    pub fn take(&mut self, from: u32, seq: u32, to: &mut Vec<u8>) -> Result<bool> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, WorldSize::Tp4, self.me, from)?.take(seq, to),
            Net::World(world, links) => Self::link(links, *world, self.me, from)?.take(seq, to),
            Net::Cables(messages, _) => {
                check!(from == 0, "no messages come from rank {from}");
                messages.take(seq, to)
            }
        }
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
        if let Net::Cables(_, host) = &mut self.net {
            host.part();
        }
        self.end();
        self.slab.clone()
    }

    fn end(&mut self) {
        let wires = self.server.take().and_then(Server::stop);
        match (wires, &mut self.net) {
            (Some(Wires::Switch(direct)), Net::Switch(links)) => {
                for (link, direct) in links.iter_mut().zip(*direct) {
                    link.return_direct(direct);
                }
            }
            (Some(Wires::World(_, direct)), Net::World(_, links)) => {
                for (link, direct) in links.iter_mut().zip(direct) {
                    link.return_direct(direct);
                }
            }
            _ => {}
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

    fn offer(rank: u32) -> Offer {
        let card = Card {
            exchange: (1, 2),
            key: 3,
            address: 4096,
            direct: (4, 5),
            messages: (6, 7),
            messages_key: 8,
            messages_address: 4096,
        };
        let way = Way { cards: [card; 2], keys: [10, 11] };
        Offer { rank, sizes: Sizes::ours(), slab: 1 << 30, gids: [[9; 16]; 2], ways: [way; RANKS] }
    }

    #[test]
    fn an_offer_has_to_suit() {
        assert!(offer(2).suits(0, 2).is_ok());
        let spoil: [fn(&mut Offer); 10] = [
            |offer| offer.rank = 3,
            |offer| offer.sizes.checksum ^= 1,
            |offer| offer.sizes.slab -= 1,
            |offer| offer.sizes.both_rails += 1,
            |offer| offer.slab = 0,
            |offer| offer.slab += 8,
            |offer| offer.ways[0].cards[1].exchange.0 = 0,
            |offer| offer.ways[0].cards[0].direct.0 = 0,
            |offer| offer.ways[0].cards[0].address = 0,
            |offer| offer.gids[1] = [0; 16],
        ];
        for (i, spoil) in spoil.into_iter().enumerate() {
            let mut offer = offer(2);
            spoil(&mut offer);
            assert!(offer.suits(0, 2).is_err(), "{i}");
        }
        // What this rank doesn't use is up to the others.
        let mut offer = offer(2);
        offer.ways[1] = Way::default();
        offer.ways[0].cards[0].messages = (0, 0);
        assert!(offer.suits(0, 2).is_ok());
    }

    #[test]
    fn world_offers_validate_tp2_tp3_tp4_and_reject_mismatches() {
        for (world, cables) in [(WorldSize::Tp2, true), (WorldSize::Tp3, false), (WorldSize::Tp4, false)] {
            let expected = Sizes::for_world(world, cables);
            let mut o = offer(1);
            o.sizes = expected;
            assert!(o.suits_world(0, 1, world, &expected).is_ok());
            // Reject wrong world's sizes (layout checksum mismatch).
            let other_world = if world == WorldSize::Tp2 { WorldSize::Tp3 } else { WorldSize::Tp2 };
            assert!(o.suits_world(0, 1, world, &Sizes::for_world(other_world, cables)).is_err());
            // Reject self-connection and out-of-range rank.
            assert!(o.suits_world(1, 1, world, &expected).is_err());
            assert!(o.suits_world(0, world.as_u32(), world, &expected).is_err());
        }
    }
}
