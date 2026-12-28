//! What the mover is started with: `mover HASH FOLDER`. HASH is the file `engram_hash_meta_1214.bin`, and FOLDER has the
//! Engram's tables of this rank. Both are absolute.

use crate::check;
use crate::cluster::Cluster;
use crate::engram::disk::{Disk, Links};
use crate::engram::store::{Missing, Store};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::kinds::LEAST_FREE;
use crate::mover::Connect;
use crate::ring::{LocalIdentity, Ring, TransportMode};
use std::path::PathBuf;
use std::rc::Rc;

/// Parses `DS41_WORLD_SIZE` (`1 | 2 | 3 | 4`, default `4`) and transport flags into a `TransportMode`.
pub fn parse_mode(world_size: Option<&str>, tp2_quad_rail: bool, tp3_switched: bool) -> Result<TransportMode> {
    match world_size.map(str::trim) {
        None | Some("") | Some("4") => Ok(TransportMode::SwitchedTp4),
        Some("1") => Ok(TransportMode::LocalIdentity),
        Some("2") => Ok(TransportMode::DirectPair { quad_rail: tp2_quad_rail }),
        Some("3") => Ok(if tp3_switched { TransportMode::SwitchedTp3 } else { TransportMode::TriangleRing }),
        Some(other) => Err(Error(format!("unsupported DS41_WORLD_SIZE={other:?}; expected 1, 2, 3, or 4"))),
    }
}

/// Reads `DS41_WORLD_SIZE`, `DS41_TP2_QUAD_RAIL`, and `DS41_TP3_SWITCHED` from the environment.
pub fn configured_mode() -> Result<TransportMode> {
    let world = std::env::var("DS41_WORLD_SIZE").ok();
    let quad_rail = env_flag("DS41_TP2_QUAD_RAIL");
    let tp3_switched = env_flag("DS41_TP3_SWITCHED");
    parse_mode(world.as_deref(), quad_rail, tp3_switched)
}

/// `DS41_MIN_FREE_MIB`: how many MiB of memory stay free, or 3072. That is also the least.
pub fn configured_keep() -> Result<u32> {
    let Some(given) = std::env::var("DS41_MIN_FREE_MIB").ok().filter(|text| !text.trim().is_empty()) else {
        return Ok(LEAST_FREE);
    };
    let mib = given.trim().parse::<u32>();
    mib.map(|mib| mib.max(LEAST_FREE)).map_err(|_| Error(format!("DS41_MIN_FREE_MIB={given:?} is no number of MiB")))
}

fn env_flag(name: &str) -> bool {
    matches!(std::env::var(name).ok().as_deref().map(str::trim), Some("1" | "true" | "TRUE" | "yes" | "YES"))
}

/// HASH and FOLDER.
fn paths() -> Result<[PathBuf; 2]> {
    let mut given = std::env::args_os().skip(1).map(PathBuf::from);
    let (Some(hash), Some(folder)) = (given.next(), given.next()) else {
        return Err(Error::new("the mover needs the paths of the Engram's hash file and of the folder with its tables"));
    };
    if let Some(more) = given.next() {
        return Err(Error(format!("the mover takes two paths, and doesn't know {}", more.display())));
    }
    for path in [&hash, &folder] {
        check!(path.is_absolute(), "{} isn't an absolute path", path.display());
    }
    check!(hash.is_file(), "there is no file {}", hash.display());
    check!(folder.is_dir(), "there is no folder {}", folder.display());
    Ok([hash, folder])
}

/// Connects the ranks for an explicit `TransportMode`, with optional Engram disk files.
pub fn connect_for_mode(mode: TransportMode, engram: Option<[PathBuf; 2]>) -> Result<Connect> {
    let now = Box::new(move |device: &Device, kernels: &Rc<Kernels>, rank: u32, rows: usize| {
        if mode == TransportMode::LocalIdentity {
            check!(rank == 0, "TP1 LocalIdentity only supports rank 0, got rank {rank}");
            let ring: Rc<dyn Ring> = Rc::new(LocalIdentity);
            let store: Rc<dyn Store> = Rc::new(Missing);
            return Ok((ring, store));
        }
        let ring = Rc::new(Cluster::for_mode(device, kernels, mode, rank)?);
        let world_ranks = u32::from(ring.world_size());
        let store: Rc<dyn Store> = match engram {
            Some([hash, folder]) => {
                let links = Rc::clone(&ring) as Rc<dyn Links>;
                Rc::new(Disk::open_for_world(device, links, &hash, &folder, rank, world_ranks, rows)?)
            }
            None => Rc::new(Missing),
        };
        Ok((ring as Rc<dyn Ring>, store))
    });
    Ok(Connect { world: mode.world().as_u8(), keep: Some(configured_keep()?), now })
}

/// Connects the ranks with the real cards (selected via `DS41_WORLD_SIZE`), and opens these files.
pub fn connect() -> Result<Connect> {
    let [hash, folder] = paths()?;
    let mode = configured_mode()?;
    connect_for_mode(mode, Some([hash, folder]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_supports_tp1_through_tp4() {
        assert_eq!(parse_mode(None, false, false).unwrap(), TransportMode::SwitchedTp4);
        assert_eq!(parse_mode(Some(""), false, false).unwrap(), TransportMode::SwitchedTp4);
        assert_eq!(parse_mode(Some("1"), false, false).unwrap(), TransportMode::LocalIdentity);
        assert_eq!(parse_mode(Some("2"), false, false).unwrap(), TransportMode::DirectPair { quad_rail: false });
        assert_eq!(parse_mode(Some("2"), true, false).unwrap(), TransportMode::DirectPair { quad_rail: true });
        assert_eq!(parse_mode(Some("3"), false, false).unwrap(), TransportMode::TriangleRing);
        assert_eq!(parse_mode(Some("3"), false, true).unwrap(), TransportMode::SwitchedTp3);
        assert_eq!(parse_mode(Some("4"), false, false).unwrap(), TransportMode::SwitchedTp4);
    }

    #[test]
    fn parse_mode_rejects_invalid_world_size() {
        assert!(parse_mode(Some("0"), false, false).is_err());
        assert!(parse_mode(Some("5"), false, false).is_err());
        assert!(parse_mode(Some("two"), false, false).is_err());
    }
}
