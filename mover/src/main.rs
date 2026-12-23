//! The process between the engine and the libraries that it can't call. `README.md` says what goes through the pipes.

use mover::mover::Mover;
use mover::pipe;
use mover::ring::Missing;
use std::rc::Rc;

fn main() {
    let served = pipe::answers().and_then(|mut to| {
        pipe::serve(&mut std::io::stdin().lock(), &mut to, &mut Mover::new(None, Box::new(|_| Ok(Rc::new(Missing)))))
    });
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
