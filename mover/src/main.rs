//! The process between the engine and the libraries that it can't call: `mover HASH FOLDER`, see `arguments.rs`.
//! `README.md` says what goes through the pipes.

use mover::arguments;
use mover::error::Result;
use mover::mover::Mover;
use mover::pipe;

fn serve() -> Result<()> {
    let mut mover = Mover::new(None, arguments::connect());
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
