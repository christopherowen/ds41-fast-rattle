//! A ring of cables: each rank has them to the rank before it and to the one after it, and there is no switch.
//! `SparknetTransport` of `ds41_sparknet_transport.cuh`.
//!
//! What goes over the cables, and how it gets to the opposite rank, is up to the library that `sparknet.rs` calls. Here
//! is how the ranks find each other with it, and what their CPUs exchange. All of this gives the same as with a switch,
//! byte for byte.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Error, Result};
use crate::hosts::{Candidate, ENTRY, HERE, ROW, Rows, copy, merge_into, parts};
use crate::layout::{RANKS, checksum_of};
use crate::link::Gid;
use crate::map::Map;
use crate::memory::Memory;
use crate::mesh::{Mesh, Sizes};
use crate::rounds::BOTH_CABLES;
use crate::serve::Cpus;
use crate::slab::Slab;
use crate::sparknet::{self, Host, HostCard, MeshCard, ONE_LANE, SLOT};
use crate::verbs::{self, Device, Domain, End, Pair, Queue};
use std::net::Ipv4Addr;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

/// Where the library's card has the addresses of the network cards: `roce_mesh_blob_t::gid`.
const GIDS: usize = 92;
/// Where it has the device for each neighbour, the next rank first, and each lane: `roce_mesh_blob_t::dir_hca`.
const ENDS: usize = 172;

impl Sizes {
    /// For a ring of cables. The checksum also has what the library needs to be the same: `SparknetWireAgreement`.
    pub fn with_cables(lanes: usize) -> Self {
        let ours = Self::ours();
        let more = [1, lanes, ONE_LANE, SLOT, sparknet::VERSION as usize];
        Self { checksum: checksum_of(ours.checksum, &more.map(|size| size as u64)), both_rails: BOTH_CABLES, ..ours }
    }
}

/// What a rank tells the others about itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub rank: u32,
    pub sizes: Sizes,
    /// Where its slab starts.
    pub slab: u64,
    /// The addresses of the cards that lead to the rank after it and to the one before it.
    pub gids: [Gid; 2],
    /// For the connections between the slabs, and for those between the CPUs.
    pub mesh: MeshCard,
    pub host: HostCard,
}

impl Offer {
    /// Fails if a rank with these `sizes` can't connect with the one that made this. That one should be `rank`. The
    /// library looks at the rest.
    fn suits(&self, sizes: &Sizes, rank: u32) -> Result<()> {
        check!(self.rank == rank, "this is from rank {}", self.rank);
        check!(self.sizes == *sizes, "it has other sizes, or another version of the library, or other lanes");
        check!(self.slab != 0 && self.slab.is_multiple_of(4096), "its slab doesn't start at a page");
        check!(!self.gids.contains(&[0; 16]), "a card has no address");
        Ok(())
    }
}

/// The address of a network card in the library's card of a rank.
fn gid_of(card: &MeshCard, device: usize) -> Gid {
    std::array::from_fn(|i| card.get(GIDS + 16 * device + i).copied().unwrap_or(0))
}

fn address(gid: &Gid) -> String {
    Ipv4Addr::from([gid[12], gid[13], gid[14], gid[15]]).to_string()
}

/// Whether a card at `to` answers one of this node, as far as its driver has to know that to connect with it.
fn reach(name: &str, from: &Gid, to: &Gid) -> Result<()> {
    let device = Device::open(name)?;
    // An address is there once for each version of the protocol. The one for the later version comes last.
    let index = (0..32).rev().find(|index| device.gid(*index).is_ok_and(|gid| gid == *from));
    let index = index.ok_or_else(|| Error("the card has lost its address".into()))?;
    let pair = Pair::with_inline(&Domain::new(&device)?, &Queue::new(&device, None)?, 0)?;
    pair.init()?;
    // Nobody is there with this number, and nothing is sent to it.
    pair.connect(&End { pair: 1, psn: 0, gid: *to }, index, 0)
}

/// One rank that has opened its cards, and doesn't know the others yet, or not all of them.
pub struct Opened {
    map: Map,
    mesh: sparknet::Mesh,
    host: Host,
    slab: Arc<Slab>,
    offer: Offer,
    connected: bool,
}

impl Opened {
    /// Opens the cards of the map, makes the queue pairs, and shows the cards the slab. No kernel has used that yet.
    pub fn new(map: &Map, slab: Arc<Slab>) -> Result<Self> {
        let explain = |error: Error| {
            let cards = verbs::cards().unwrap_or_default();
            Error(map.explain(&error.0, &cards.iter().map(|name| name.to_string_lossy().into()).collect::<Vec<_>>()))
        };
        let (mesh, mesh_card) = sparknet::Mesh::open(map, &slab).map_err(explain)?;
        let (host, host_card) = Host::open(map).map_err(explain)?;
        slab.use_cables(map);
        let gid = |to| gid_of(&mesh_card, map.cable(to).next().unwrap_or(0));
        let offer = Offer {
            rank: map.rank,
            sizes: Sizes::with_cables(map.lanes),
            slab: slab.start() as u64,
            gids: map.neighbours().map(gid),
            mesh: mesh_card,
            host: host_card,
        };
        Ok(Self { map: map.clone(), mesh, host, slab, offer, connected: false })
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    pub fn slab(&self) -> &Arc<Slab> {
        &self.slab
    }

    /// Connects with the ranks that this one has cables to. Messages can go from rank 0 to all others then, and to no
    /// other rank.
    pub fn connect(&mut self, offers: &[Offer; RANKS]) -> Result<[bool; RANKS]> {
        let me = self.offer.rank;
        check!(!self.connected, "the ranks are connected already");
        check!(offers[me as usize] == self.offer, "rank {me} has offered something else");
        for (offer, rank) in offers.iter().zip(0..) {
            offer.suits(&self.offer.sizes, rank).during(format!("the offer of rank {rank}"))?;
        }
        let connected = self.mesh.connect(&offers.each_ref().map(|offer| offer.mesh));
        let connected = connected.and_then(|()| self.host.connect(&offers.each_ref().map(|offer| offer.host)));
        connected.map_err(|error| self.look_at_cables(offers, &error))?;
        self.connected = true;
        Ok(std::array::from_fn(|rank| rank != me as usize))
    }

    /// The library says that it can't connect, but not with whom. So this tries each lane of both cables, which takes
    /// a second for each that is dark, and says which cards get no answer.
    fn look_at_cables(&self, offers: &[Offer; RANKS], error: &Error) -> Error {
        let mut said = format!("rank {}: {error}", self.map.rank);
        let mut dark = [false; 2];
        for (end, to) in self.map.neighbours().into_iter().enumerate() {
            let theirs = &offers[to as usize].mesh;
            for (lane, device) in self.map.cable(to).enumerate() {
                // This rank is behind the next one, and before the one before.
                let there = gid_of(theirs, usize::from(theirs[ENDS + 2 * (1 - end) + lane]));
                let (name, here) = (self.map.devices[device].name(), gid_of(&self.offer.mesh, device));
                if let Err(error) = reach(&name, &here, &there) {
                    dark[end] = true;
                    said += &format!(
                        ". {name} ({}) doesn't reach rank {to} at {}: {error}. Is the cable to rank {to} missing, or \
                         does it lead elsewhere?",
                        address(&here),
                        address(&there)
                    );
                }
            }
        }
        if dark == [true; 2] {
            said += " This rank reaches neither neighbour. Are its two cables in each other's port?";
        }
        Error(said)
    }

    /// Starts the threads that pass things on, and the one that serves the kernels. All ranks have to be connected.
    pub fn start(mut self, cpus: Option<Cpus>) -> Result<Mesh> {
        check!(self.connected, "the ranks aren't connected");
        let (writer, messages) = self.mesh.start()?;
        self.host.start()?;
        Mesh::with_cables(self.offer.rank, writer, messages, self.host, self.slab, cpus)
    }
}

/// The CPUs of all ranks, in a ring of cables. The functions are those of `Hosts`. Here each rank gives something to
/// all others at once.
pub struct Ring<'a> {
    pub me: u32,
    pub host: &'a mut Host,
}

/// Everything goes in units of so many bytes. What is behind the end is 0.
const UNIT: usize = 16;

/// Puts `from` into the front of `to`, and 0 behind it.
fn fill(to: &mut [u8], from: &[u8]) {
    let (front, rest) = to.split_at_mut(from.len());
    copy(front, from);
    rest.fill(0);
}

/// What `range` has of a list with `len` bytes.
fn within(range: &Range<usize>, len: usize) -> Range<usize> {
    range.start.min(len)..range.end.min(len)
}

impl Ring<'_> {
    fn others(&self) -> impl Iterator<Item = u32> + Clone + use<> {
        let me = self.me;
        (0..RANKS as u32).filter(move |rank| *rank != me)
    }

    /// `host_gather_disjoint_bf16`
    pub fn gather(&mut self, all: &mut [u8]) -> Result<()> {
        for part in parts(all.len(), SLOT as u64) {
            let (wide, others) = (part.len().next_multiple_of(UNIT), self.others());
            let all = &mut all[part];
            fill(&mut self.host.outgoing()?[..wide], all);
            let got = self.host.exchange(wide, false)?;
            others.for_each(|rank| merge_into(all, got.from(rank)));
        }
        Ok(())
    }

    /// `host_reducescatter_disjoint_bf16`. `all` has a multiple of 8 bytes.
    pub fn scatter(&mut self, all: &mut [u8]) -> Result<()> {
        let quarter = all.len() / RANKS;
        for part in parts(quarter, (SLOT / RANKS) as u64) {
            let (wide, others) = (part.len().next_multiple_of(UNIT), self.others());
            let of = |rank: u32| rank as usize * quarter + part.start..rank as usize * quarter + part.end;
            let out = self.host.outgoing()?;
            others.clone().for_each(|rank| fill(&mut out[rank as usize * wide..][..wide], &all[of(rank)]));
            let own = &mut all[of(self.me)];
            let got = self.host.exchange(wide, true)?;
            others.for_each(|rank| merge_into(own, got.from(rank)));
        }
        Ok(())
    }

    /// Ends when all ranks have come here, and waits for the last one up to `within`.
    pub fn meet(&mut self, within: Duration) -> Result<()> {
        let mut here = [0; UNIT];
        here[..8].copy_from_slice(&HERE.to_le_bytes());
        self.host.outgoing()?[..UNIT].copy_from_slice(&here);
        let others = self.others();
        let got = self.host.exchange_within(within, UNIT, false)?;
        for rank in others {
            check!(got.from(rank) == here, "rank {rank} is at something else");
        }
        Ok(())
    }

    /// Everybody tells everybody a few numbers.
    fn numbers<const N: usize>(&mut self, mine: [u64; N]) -> Result<[[u64; N]; RANKS]> {
        let wide = (8 * N).next_multiple_of(UNIT);
        let out = &mut self.host.outgoing()?[..wide];
        out.fill(0);
        for (to, number) in out.as_chunks_mut::<8>().0.iter_mut().zip(mine) {
            *to = number.to_le_bytes();
        }
        let (mut all, others) = ([mine; RANKS], self.others());
        let got = self.host.exchange(wide, false)?;
        for rank in others {
            for (to, number) in all[rank as usize].iter_mut().zip(got.from(rank).as_chunks::<8>().0) {
                *to = u64::from_le_bytes(*number);
            }
        }
        Ok(all)
    }

    /// `host_exchange_engram_sparse_a2a_268b`
    pub fn sparse(
        &mut self,
        out: &[Vec<u8>; 4],
        most: u64,
        mut take: impl FnMut(u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let me = self.me as usize;
        for rank in self.others() {
            let len = out[rank as usize].len();
            check!(len.is_multiple_of(ENTRY), "{len} bytes aren't whole entries");
        }
        // How many entries go from each rank to each other one.
        let own = std::array::from_fn::<_, RANKS, _>(|rank| if rank == me { 0 } else { out[rank].len() / ENTRY });
        let counts = self.numbers(own.map(|count| count as u64))?;
        let mut longest = 0;
        for (from, counts) in counts.iter().enumerate() {
            check!(
                from == me || counts[me] <= most,
                "rank {from} sends {} entries instead of {most} at most",
                counts[me]
            );
            let theirs = counts.iter().enumerate().filter(|(to, _)| *to != from).map(|(_, count)| *count);
            longest = theirs.fold(longest, u64::max);
        }
        let bytes = |count: u64| usize::try_from(count).ok().and_then(|count| count.checked_mul(ENTRY));
        let longest = bytes(longest).ok_or_else(|| Error(format!("a rank sends {longest} entries")))?;
        // All send as much as the longest list has.
        for part in parts(longest, (SLOT / RANKS / ENTRY * ENTRY) as u64) {
            let (wide, others) = (part.len().next_multiple_of(UNIT), self.others());
            let to = self.host.outgoing()?;
            for rank in others.clone() {
                let mine = &out[rank as usize];
                fill(&mut to[rank as usize * wide..][..wide], &mine[within(&part, mine.len())]);
            }
            let got = self.host.exchange(wide, true)?;
            for rank in others {
                let some = within(&part, counts[rank as usize][me] as usize * ENTRY).len();
                if some > 0 {
                    take(rank, &got.from(rank)[..some])?;
                }
            }
        }
        Ok(())
    }

    /// `host_allgather_compact_268b`
    pub fn compact(&mut self, mine: &[u8], all: &mut [u8]) -> Result<()> {
        let rows = all.len() / ROW;
        check!(mine.len().is_multiple_of(ENTRY) && all.len().is_multiple_of(ROW), "these aren't whole rows");
        check!(mine.len() / ENTRY <= rows, "too many rows: {rows}");
        if rows == 0 {
            return Ok(());
        }
        let counts = self.numbers([(mine.len() / ENTRY) as u64])?.map(|[count]| count);
        let sum = counts.into_iter().fold(0, u64::saturating_add);
        check!(sum == rows as u64, "the ranks have {sum} rows instead of {rows}");
        let mut to = Rows::new(all);
        to.place(mine)?;
        // None has more than all of them, so this fits.
        let lens = counts.map(|count| count as usize * ENTRY);
        for part in parts(lens.into_iter().fold(0, usize::max), (SLOT / ENTRY * ENTRY) as u64) {
            let (wide, others) = (part.len().next_multiple_of(UNIT), self.others());
            fill(&mut self.host.outgoing()?[..wide], &mine[within(&part, mine.len())]);
            let got = self.host.exchange(wide, false)?;
            for rank in others {
                to.place(&got.from(rank)[..within(&part, lens[rank as usize]).len()])?;
            }
        }
        Ok(())
    }

    /// `host_allreduce_argmax`
    pub fn best(&mut self, mine: &mut [Candidate]) -> Result<()> {
        let mut own = vec![0; 16 * mine.len()];
        for (to, candidate) in own.as_chunks_mut::<16>().0.iter_mut().zip(mine.iter()) {
            candidate.put(to);
        }
        let all = self.small(&own)?;
        for (i, from) in all.as_chunks::<16>().0.iter().enumerate() {
            // Its own one is no better than itself.
            mine[i % (own.len() / 16)].or(from);
        }
        Ok(())
    }

    /// `host_allgather_bytes`
    pub fn small(&mut self, mine: &[u8]) -> Result<Vec<u8>> {
        let each = mine.len();
        let mut all = vec![0; RANKS * each];
        all[self.me as usize * each..][..each].copy_from_slice(mine);
        for part in parts(each, SLOT as u64) {
            let (wide, others) = (part.len().next_multiple_of(UNIT), self.others());
            fill(&mut self.host.outgoing()?[..wide], &mine[part.clone()]);
            let got = self.host.exchange(wide, false)?;
            for rank in others {
                copy(&mut all[rank as usize * each..][part.clone()], &got.from(rank)[..part.len()]);
            }
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offer(rank: u32) -> Offer {
        let sizes = Sizes::with_cables(2);
        Offer { rank, sizes, slab: 1 << 30, gids: [[9; 16]; 2], mesh: [1; 272], host: [2; 472] }
    }

    #[test]
    fn an_offer_has_to_suit() {
        let sizes = Sizes::with_cables(2);
        assert!(offer(2).suits(&sizes, 2).is_ok());
        let spoil: [fn(&mut Offer); 7] = [
            |offer| offer.rank = 3,
            |offer| offer.sizes = Sizes::with_cables(1),
            |offer| offer.sizes = Sizes::ours(),
            |offer| offer.sizes.both_rails += 1,
            |offer| offer.slab = 0,
            |offer| offer.slab += 8,
            |offer| offer.gids[1] = [0; 16],
        ];
        for (i, spoil) in spoil.into_iter().enumerate() {
            let mut offer = offer(2);
            spoil(&mut offer);
            assert!(offer.suits(&sizes, 2).is_err(), "{i}");
        }
    }

    #[test]
    fn parts_of_short_lists() {
        assert_eq!([0, 5, 12, 30].map(|len| within(&(10..20), len)), [0..0, 5..5, 10..12, 10..20]);
    }
}
