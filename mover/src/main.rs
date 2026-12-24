//! The process between the engine and the libraries that it can't call. `README.md` says what goes through the pipes.

use mover::cluster::Cluster;
use mover::engram::store;
use mover::error::Result;
use mover::mover::{Connect, Mover};
use mover::pipe;
use std::rc::Rc;

fn serve() -> Result<()> {
    let connect: Connect = Box::new(|device, kernels, rank| {
        Ok((Rc::new(Cluster::new(device, kernels, rank)?), Rc::new(store::Missing)))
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
