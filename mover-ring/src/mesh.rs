//! All that connects one rank with the three others: `ClusterMesh` in `06_cluster_mesh.cuh`, as far as the ring needs
//! it.
//!
//! A rank opens its cards and makes an `Offer`. The caller carries all four offers to all ranks, and decides whether
//! they fit together. Then each rank connects, and once all have, each starts its thread. Nothing here waits for
//! another rank before that.

#![forbid(unsafe_code)]

use crate::error::{During, Error, Result};
use crate::hosts::Hosts;
use crate::layout::{PEERS, RANKS, SLAB, checksum, fault};
use crate::link::{Card, Cards, Gid, Link, Messages, PATIENCE, Patience};
use crate::memory::Memory;
use crate::rounds::{BOTH_RAILS, ONE_PHASE, partner};
use crate::serve::{Counts, Cpus, Server};
use crate::slab::Slab;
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
    /// Where its slab starts.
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

/// One rank of the running ring.
pub struct Mesh {
    me: u32,
    server: Option<Server>,
    links: [Link; PEERS],
    slab: Arc<Slab>,
}

impl Mesh {
    /// Starts the thread that serves the kernels. `links` lead to rank `me ^ 1`, `me ^ 2` and `me ^ 3`, and both ends
    /// of each are connected and bound to each other's slabs.
    pub fn start(me: u32, mut links: [Link; PEERS], slab: Arc<Slab>, cpus: Option<Cpus>) -> Result<Self> {
        let direct = links.iter_mut().filter_map(Link::take_direct).collect::<Vec<_>>();
        let Ok(direct) = direct.try_into() else { return Err(Error("a link is in use".into())) };
        let server = Server::start(me, slab.clone(), direct, cpus)?;
        Ok(Self { me, server: Some(server), links, slab })
    }

    pub fn me(&self) -> u32 {
        self.me
    }

    pub fn slab(&self) -> &Arc<Slab> {
        &self.slab
    }

    /// Lets the CPUs of all ranks exchange something. If it fails, then the ring stops too, because the ranks no longer
    /// agree.
    pub fn hosts<T>(&mut self, work: impl FnOnce(&mut Hosts<'_>) -> Result<T>) -> Result<T> {
        self.slab.is_well()?;
        let done = work(&mut Hosts { me: self.me, links: &mut self.links });
        if let Err(error) = &done {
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
        // One of each pair sends. A queue pair that takes its answers works in both directions.
        let none = |rank| Error(format!("there are no messages to rank {rank}"));
        for rank in me + 1..RANKS as u32 {
            self.messages(rank).ok_or_else(|| none(rank))?.send(&me.to_le_bytes(), 0)?;
        }
        for rank in me + 1..RANKS as u32 {
            let link = self.messages(rank).ok_or_else(|| none(rank))?;
            link.sent()?;
            link.answered();
        }
        for rank in 0..me {
            let (link, mut heard) = (self.messages(rank).ok_or_else(|| none(rank))?, Vec::new());
            let mut patience = Patience::new(PATIENCE);
            while !link.take(0, &mut heard)? {
                check!(patience.lasts(), "no message came from rank {rank}");
            }
            check!(heard == rank.to_le_bytes(), "the message of rank {rank} says {heard:?}");
        }
        Ok(())
    }

    /// The queue pair for messages to or from another rank, if this rank could set it up. See `Link::messages` for what
    /// the ranks have to agree on first.
    pub fn messages(&mut self, rank: u32) -> Option<&mut Messages> {
        self.links.get_mut(((self.me ^ rank) as usize).checked_sub(1)?)?.messages()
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
}
