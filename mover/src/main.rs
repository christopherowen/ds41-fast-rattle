//! The process between the engine and the libraries that it can't call. `README.md` says what goes through the pipes.

use mover::engram::store;
use mover::error::Result;
use mover::mover::Mover;
use mover::pipe;
use mover::ring;
use std::rc::Rc;

fn serve() -> Result<()> {
    let mut mover = Mover::new(None, Box::new(|_| Ok((Rc::new(ring::Missing), Rc::new(store::Missing)))));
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
