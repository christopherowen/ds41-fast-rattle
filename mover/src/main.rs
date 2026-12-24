//! The process between the engine and the libraries that it can't call: `mover HASH FOLDER`. HASH is the file
//! `engram_hash_meta_1214.bin`, and FOLDER has the Engram's tables of this rank. Both are absolute. `README.md` says
//! what goes through the pipes.

use mover::check;
use mover::cluster::Cluster;
use mover::engram::disk::{Disk, Links};
use mover::error::{Error, Result};
use mover::mover::{Connect, Mover};
use mover::pipe;
use std::path::PathBuf;
use std::rc::Rc;

fn serve() -> Result<()> {
    let paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    // Whatever is wrong with the paths is the answer to the order to load.
    let connect: Connect = Box::new(move |device, kernels, rank, rows| {
        let [hash, folder] = &paths[..] else {
            return Err(Error::new("the mover needs the paths of the Engram's hash file and of the folder with its tables"));
        };
        for path in &paths {
            check!(path.is_absolute(), "{} isn't an absolute path", path.display());
        }
        let ring = Rc::new(Cluster::new(device, kernels, rank)?);
        let links = Rc::clone(&ring) as Rc<dyn Links>;
        Ok((ring, Rc::new(Disk::open(device, links, hash, folder, rank, rows)?)))
    });
    let mut mover = Mover::new(None, connect);
    pipe::serve(&mut std::io::stdin().lock(), &mut pipe::answers()?, &mut mover)
}

fn main() {
    let served = serve();
    // Nothing is taken down, neither here nor after an error. The driver does that, whatever the GPU still runs.
    let status = served.map_or_else(
        |error| {
            eprintln!("mover: {error}");
            1
        },
        |()| 0,
    );
    std::process::exit(status);
}
