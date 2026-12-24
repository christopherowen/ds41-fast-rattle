//! What the mover is started with: `mover HASH FOLDER`. HASH is the file `engram_hash_meta_1214.bin`, and FOLDER has the
//! Engram's tables of this rank. Both are absolute.

use crate::check;
use crate::cluster::Cluster;
use crate::engram::disk::{Disk, Links};
use crate::error::{Error, Result};
use crate::mover::Connect;
use std::path::PathBuf;
use std::rc::Rc;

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

/// Connects the ranks with the real cards, and opens these files.
pub fn connect() -> Result<Connect> {
    let [hash, folder] = paths()?;
    Ok(Box::new(move |device, kernels, rank, rows| {
        let ring = Rc::new(Cluster::new(device, kernels, rank)?);
        let links = Rc::clone(&ring) as Rc<dyn Links>;
        Ok((ring, Rc::new(Disk::open(device, links, &hash, &folder, rank, rows)?)))
    }))
}
