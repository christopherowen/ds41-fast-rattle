//! What connects a rank to the others: `ClusterMesh` in `06_cluster_mesh.cuh`, as far as the ring needs
//! it.
//!
//! A rank opens its cards and makes an `Offer`. The caller carries all offers to all ranks, and decides whether
//! they fit together. Then each rank connects, and once all have, each starts its thread. Nothing here waits for
//! another rank before that.

#![forbid(unsafe_code)]

use crate::cables;
use crate::error::{During, Error, Result};
use crate::hosts::{Hosts, Pair, Pairs};
use crate::layout::{PEERS, RANKS, SLAB, checksum, fault};
use crate::link::{self, Card, Cards, Gid, Link, PATIENCE, Patience};
use crate::memory::Memory;
use crate::rounds::{BOTH_RAILS, ONE_PHASE, partner};
use crate::serve::{Counts, Cpus, Server, Wires};
use crate::slab::Slab;
use crate::sparknet::{self, Host, Writer};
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
    /// Where its slab starts, or zero for a host pair.
    pub slab: u64,
    pub gids: [Gid; 2],
    /// The way to it for each other rank. The one for itself is empty.
    pub ways: [Way; RANKS],
}

impl Offer {
    /// Fails if `me` can't connect with the rank that made this. That rank should have the number `rank`.
    fn suits(&self, me: u32, rank: u32) -> Result<()> {
        check!(self.rank == rank, "this is from rank {}", self.rank);
        check!(self.sizes == Sizes::ours(), "it was built with other sizes");
        check!(self.slab != 0 && self.slab.is_multiple_of(4096), "its slab doesn't start at a page");
        self.check_cards(me)
    }

    fn check_cards(&self, me: u32) -> Result<()> {
        for card in &self.ways[me as usize].cards {
            check!(card.addresses_fit(), "a peer buffer would wrap around");
            check!(card.exchange.0 != 0 && card.direct.0 != 0 && card.address != 0, "a queue pair is missing");
        }
        check!(!self.gids.contains(&[0; 16]), "a card has no address");
        Ok(())
    }
}

/// One link over two rails for the host collectives of a pair. As in the C++ with the direct ring off,
/// there is no slab to register. A pair can't start the four-rank kernel server.
pub struct OpenedPair {
    link: Link,
    offer: Offer,
}

/// Both ends have to connect before either can send. The engines first agree on whether to use messages.
pub struct ConnectedPair {
    me: u32,
    link: Link,
}

impl OpenedPair {
    const SIZES: Sizes =
        Sizes { checksum: 0, slab: 0, both_rails: BOTH_RAILS, one_phase: 0, most: link::BUFFER as u64 };

    pub fn new(me: u32, cards: &Cards) -> Result<Self> {
        check!(me < 2, "no rank {me} in a pair");
        let peer = me ^ 1;
        let link = Link::open(cards, me < peer)?;
        let mut ways = [Way::default(); RANKS];
        ways[peer as usize].cards = link.cards();
        let offer = Offer { rank: me, sizes: Self::SIZES, slab: 0, gids: link.gids(), ways };
        offer.check_cards(peer)?;
        Ok(Self { link, offer })
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    /// Check the echo of our own offer, then the only way that should lead to us.
    fn other<'a>(own: &Offer, offers: &'a [Offer]) -> Result<&'a Offer> {
        let me = own.rank as usize;
        check!(me < 2, "no rank {me} in a pair");
        check!(offers.len() == 2, "expected two offers, got {}", offers.len());
        check!(offers[me] == *own, "rank {me} offered something else");
        let peer = me ^ 1;
        let other = &offers[peer];
        check!(other.rank == peer as u32, "this is from rank {}", other.rank);
        check!(other.sizes == Self::SIZES && other.slab == 0, "rank {peer} has other sizes or a slab");
        other.check_cards(own.rank)?;
        for (to, way) in other.ways.iter().enumerate() {
            check!(to == me || *way == Way::default(), "rank {peer} offers an extra way to rank {to}");
        }
        check!(other.ways[me].keys == [0; 2], "rank {peer} sent slab keys");
        for (local, remote) in own.gids.iter().zip(other.gids) {
            check!(*local != remote, "the ranks have the same address");
        }
        Ok(other)
    }

    /// Consumes the open link even on failure. A partially connected queue pair can't be tried again.
    pub fn connect(mut self, offers: &[Offer]) -> Result<(ConnectedPair, [bool; 2])> {
        let me = self.offer.rank;
        let other = Self::other(&self.offer, offers)?;
        self.link.connect(&other.ways[me as usize].cards, &other.gids)?;
        let mut messages = [false; 2];
        messages[other.rank as usize] = self.link.messages().is_some();
        Ok((ConnectedPair { me, link: self.link }, messages))
    }
}

impl ConnectedPair {
    /// Call on both ranks after both have connected, with the same decision about messages.
    pub fn start(self, messages: bool) -> Result<Pair> {
        Pair::greet(self.me, self.link, messages)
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

/// What connects a rank with the others, beside what the ring's thread has.
enum Net {
    /// Links to rank `me ^ 1`, `me ^ 2` and `me ^ 3`, through a switch.
    Switch([Link; PEERS]),
    /// Cables to the rank before and the one after. The first field goes first when this ends.
    Cables(sparknet::Messages, Box<Host>),
}

/// One rank of the running ring.
pub struct Mesh {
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
        Ok(Self { me, server: Some(server), net: Net::Switch(links), slab })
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
        Ok(Self { me, server: Some(server), net: Net::Cables(messages, Box::new(host)), slab })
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
        let me = self.me;
        let heard = self.hosts(|hosts| hosts.small(&me.to_le_bytes()))?;
        check!(heard.iter().copied().eq((0..RANKS as u32).flat_map(u32::to_le_bytes)), "the links cross: {heard:?}");
        if !messages {
            return Ok(());
        }
        // One of each pair sends. A queue pair that takes its answers works in both directions. With cables only rank 0
        // has something to say.
        let senders = if let Net::Switch(_) = self.net { RANKS as u32 } else { 1 };
        let to = if me < senders { me + 1..RANKS as u32 } else { 0..0 };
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
    fn link(links: &mut [Link; PEERS], me: u32, rank: u32) -> Result<&mut link::Messages> {
        let link = ((me ^ rank) as usize).checked_sub(1).and_then(|area| links.get_mut(area));
        link.and_then(Link::messages).ok_or_else(|| Error(format!("there are no messages to rank {rank}")))
    }

    /// The most bytes of a message.
    pub fn longest_message(&self) -> usize {
        if let Net::Switch(_) = self.net { link::MESSAGE } else { sparknet::MESSAGE }
    }

    /// Sends a message to another rank. They are numbered from 0 on, for each rank by itself. With cables only rank 0
    /// can send any.
    pub fn send(&mut self, to: u32, text: &[u8], seq: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, self.me, to)?.send(text, seq),
            Net::Cables(messages, _) => messages.send(to, text, seq),
        }
    }

    /// Waits until the last message to a rank has gone out, which was number `seq`.
    pub fn sent(&mut self, to: u32, seq: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, self.me, to)?.sent(),
            Net::Cables(messages, _) => messages.sent(to, seq),
        }
    }

    /// A rank has answered all messages up to now.
    pub fn answered(&mut self, rank: u32) -> Result<()> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, self.me, rank)?.answered(),
            Net::Cables(messages, _) => messages.answered(rank)?,
        }
        Ok(())
    }

    /// Takes message `seq` of another rank if it is there, and puts it into `to`.
    pub fn take(&mut self, from: u32, seq: u32, to: &mut Vec<u8>) -> Result<bool> {
        match &mut self.net {
            Net::Switch(links) => Self::link(links, self.me, from)?.take(seq, to),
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
        if let (Some(Wires::Switch(direct)), Net::Switch(links)) = (wires, &mut self.net) {
            for (link, direct) in links.iter_mut().zip(*direct) {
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

    fn host_offer(rank: u32) -> Offer {
        let mut it = offer(rank);
        it.sizes = OpenedPair::SIZES;
        it.slab = 0;
        it.gids = [[rank as u8 + 1; 16]; 2];
        let cards = it.ways[0].cards;
        it.ways = [Way::default(); RANKS];
        it.ways[(rank ^ 1) as usize].cards = cards;
        it
    }

    #[test]
    fn a_pair_has_one_way_and_no_slab() {
        for me in 0..2 {
            let peer = me ^ 1;
            let both = [host_offer(0), host_offer(1)];
            let own = &both[me];
            assert_eq!(OpenedPair::other(own, &both).unwrap(), &both[peer]);
            assert!(OpenedPair::other(own, &both[..1]).is_err());
            assert!(OpenedPair::other(own, &both.repeat(2)).is_err());
            assert!(OpenedPair::other(own, &[both[1], both[0]]).is_err());
            let mut changed = both;
            changed[me].ways[peer].cards[0].key ^= 1;
            assert!(OpenedPair::other(own, &changed).is_err());
            for to in 0..RANKS {
                let mut changed = both;
                changed[peer].ways[to].keys[1] = 1;
                assert!(OpenedPair::other(own, &changed).is_err());
            }
            for rail in 0..2 {
                let mut changed = both;
                changed[peer].gids[rail] = own.gids[rail];
                assert!(OpenedPair::other(own, &changed).is_err());
                let mut changed = both;
                changed[peer].ways[me].cards[rail].exchange.0 = 0;
                assert!(OpenedPair::other(own, &changed).is_err());
                let mut changed = both;
                changed[peer].ways[me].cards[rail].address = u64::MAX;
                assert!(OpenedPair::other(own, &changed).is_err());
            }
            let mut changed = both;
            changed[peer].ways[me].cards[0].messages_address = u64::MAX;
            assert!(OpenedPair::other(own, &changed).is_err());
            let mut changed = both;
            changed[peer].sizes = Sizes::ours();
            assert!(OpenedPair::other(own, &changed).is_err());
            let mut changed = both;
            changed[peer].slab = 4096;
            assert!(OpenedPair::other(own, &changed).is_err());
            assert!(both[peer].suits(me as u32, peer as u32).is_err());
        }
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
}
