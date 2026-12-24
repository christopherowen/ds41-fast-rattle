//! How ds41-fast's ranks find each other for a ring of cables: `init` of `ds41_sparknet_transport.cuh`, and what
//! `06_cluster_mesh.cuh` does around it.

use crate::net;
use crate::sockets::{Addresses, START, Sockets, agree_sizes};
use mover_ring::cables::{Offer, Opened};
use mover_ring::check;
use mover_ring::error::{During, Result};
use mover_ring::layout::{RANKS, SLAB, checksum};
use mover_ring::map::Map;
use mover_ring::mesh::Mesh;
use mover_ring::rounds::BOTH_CABLES;
use mover_ring::slab::Slab;
use mover_ring::sparknet::ONE_LANE;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const HANDSHAKE: u32 = 0x4453_534E;
const AGREEMENT: u32 = 0x534E_5731;

/// Connects with all others, as `map` has the cables, and starts the threads. All ranks have to call this within
/// `START`.
pub fn connect(me: u32, addresses: &Addresses, layers: u32, slab: Slab, map: &Path) -> Result<(Mesh, Sockets)> {
    let end = Instant::now() + START;
    let sockets = Sockets::connect(me, addresses, HANDSHAKE, layers, end).during("the sockets")?;
    let map = Map::load(map, me)?.0;
    let mut agreement = [0; 32];
    let sizes = [u64::from(AGREEMENT) | 1 << 32, (map.lanes | ONE_LANE << 32) as u64, SLAB as u64, checksum()];
    for (to, size) in agreement.as_chunks_mut::<8>().0.iter_mut().zip(sizes) {
        to.copy_from_slice(&size.to_le_bytes());
    }
    check!(share(&sockets, agreement, end)? == [agreement; RANKS], "the ranks were built with other sizes, or lanes");
    let mut opened = Opened::new(&map, Arc::new(slab))?;
    let own = *opened.offer();
    let (meshes, hosts) = (share(&sockets, own.mesh, end)?, share(&sockets, own.host, end)?);
    let offers = std::array::from_fn(|rank| Offer {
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

/// Everybody gets what everybody says.
fn share<const N: usize>(sockets: &Sockets, mine: [u8; N], end: Instant) -> Result<[[u8; N]; RANKS]> {
    let mut all = [mine; RANKS];
    if sockets.me != 0 {
        net::send(&sockets.streams[0], &mine, end)?;
        for one in &mut all {
            *one = net::receive(&sockets.streams[0], end)?;
        }
        return Ok(all);
    }
    for (to, stream) in all[1..].iter_mut().zip(&sockets.streams) {
        *to = net::receive(stream, end)?;
    }
    for stream in &sockets.streams {
        net::send(stream, all.as_flattened(), end)?;
    }
    Ok(all)
}
