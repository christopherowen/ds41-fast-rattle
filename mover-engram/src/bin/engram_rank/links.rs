//! How the ranks of a test find each other: over sockets of this computer. `engram_disk` of the mover uses this too.

use super::sockets::{self, Addresses, Sockets};
use mover_ring::error::Result;
use mover_ring::mesh::Mesh;
use mover_ring::slab::Slab;
use std::net::Ipv4Addr;
use std::time::{Duration, Instant};

/// Connects with the three other ranks. All use ports from `port` on.
pub fn connect(me: u32, port: u16) -> Result<(Mesh, Sockets)> {
    sockets::connect(me, &Addresses { ranks: [Ipv4Addr::LOCALHOST; 4], port }, 43, Slab::ordinary(me)?)
}

/// Waits until all ranks are here. An exchange has only seconds, and before the first one some ranks load for longer.
pub fn meet(sockets: &Sockets) -> Result<()> {
    sockets.meet(Instant::now() + Duration::from_secs(200))
}

/// Ends the links, but not before all others have what they need of this rank.
pub fn leave(mut mesh: Mesh, sockets: &Sockets) -> Result<()> {
    mesh.hosts(|hosts| hosts.small(&[1]).map(|_| ()))?;
    mesh.drain()?;
    meet(sockets)?;
    drop(mesh.close());
    Ok(())
}
