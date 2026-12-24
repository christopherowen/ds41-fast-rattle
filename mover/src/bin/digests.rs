//! The mover, which also writes digests of what each layer passes on: `digests HASH FOLDER`. `mover/src/digests.rs` says
//! what the lines are, and `tests/digests/README.md` how to use them. It is much slower than `mover`.

use mover::arguments;
use mover::digests::Shows;
use mover::error::Result;
use mover::mover::Mover;
use mover::pipe;

fn serve() -> Result<()> {
    let mut mover = Shows(Mover::new(None, arguments::connect()));
    pipe::serve(&mut std::io::stdin().lock(), &mut pipe::answers()?, &mut mover)
}

fn main() {
    let served = serve();
    // Nothing is taken down, neither here nor after an error. The driver does that, whatever the GPU still runs.
    let status = served.map_or_else(
        |error| {
            eprintln!("digests: {error}");
            1
        },
        |()| 0,
    );
    std::process::exit(status);
}
