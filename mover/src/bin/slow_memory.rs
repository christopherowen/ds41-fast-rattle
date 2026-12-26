//! Gives slabs memory that comes a piece at a time. It needs no GPU, but the stand-ins of `tests/trace`:
//!
//! ```sh
//! tests/trace/run.sh BUILT OBJ PACK /dev/null mover/target/release/slow_memory again
//! ```
//!
//! The last line is `PASS` or `FAIL`, and it ends with 0 or 1.

use mover::check;
use mover::device::{Device, Stream};
use mover::error::Result;
use mover::pages::{PATIENCE, Pages};
use std::process::ExitCode;
use std::time::Duration;

const PAGES: usize = 1000;
const SLAB: usize = 64;

/// Two buffers whose pages don't fill granules, so slabs share some. With no patience, each `map` gets one.
fn pages(patience: Duration) -> Result<(Pages, Stream)> {
    let device = Device::new(None)?;
    let stream = device.stream("main", 0, false)?;
    let mut pages = Pages::new(&device, PAGES, SLAB, patience)?;
    pages.reserve::<u8>("wide", 300_000)?;
    pages.reserve::<u32>("narrow", 9_000)?;
    Ok((pages, stream))
}

/// How much memory these slabs take if it comes at once.
fn needs(slabs: &[usize]) -> Result<u64> {
    let (mut pages, stream) = pages(PATIENCE)?;
    let before = pages.unmapped();
    check!(pages.map(slabs, &stream)?, "there is enough memory for {slabs:?}");
    Ok(before - pages.unmapped())
}

/// Each call gets further, and none of the slabs has memory before all have it.
fn gets_further() -> Result<()> {
    let slabs = [3, 4, 9];
    let all = needs(&slabs)?;
    let (mut pages, stream) = pages(Duration::ZERO)?;
    let before = pages.unmapped();
    let (mut last, mut calls, mut done) = (0, 0, false);
    while !done {
        done = pages.map(&slabs, &stream)?;
        let got = before - pages.unmapped();
        check!(got > last && got <= all, "{got} bytes after {last}, of {all}");
        check!(done == (got == all), "{got} bytes of {all}, and it says {done}");
        check!(slabs.iter().all(|&slab| pages.is_mapped(slab) == done), "a slab has memory too early or too late");
        (last, calls) = (got, calls + 1);
    }
    check!(calls > slabs.len(), "all came in {calls} calls");
    stream.finish()?;
    pages.unmap(&slabs)?;
    check!(pages.unmapped() == before, "some memory hasn't come back");
    println!("{all} bytes in {calls} calls");
    Ok(())
}

/// What no slab has goes back, before any other order.
fn goes_back() -> Result<()> {
    let (mut pages, stream) = pages(Duration::ZERO)?;
    let before = pages.unmapped();
    for _ in 0..2 {
        check!(!pages.map(&[0, 1], &stream)?, "it has come too soon");
    }
    check!(pages.unmapped() < before, "nothing was kept");
    pages.release();
    check!(pages.unmapped() == before, "some memory hasn't come back");
    // The next try begins from nothing, and gets there too.
    while !pages.map(&[0, 1], &stream)? {}
    check!(before - pages.unmapped() == needs(&[0, 1])?, "another amount of memory");
    Ok(())
}

/// The second try is for fewer slabs, as the engine does it. So some of what was kept is of no use.
fn fewer() -> Result<()> {
    let (mut pages, stream) = pages(Duration::ZERO)?;
    let before = pages.unmapped();
    for _ in 0..3 {
        check!(!pages.map(&[2, 12], &stream)?, "it has come too soon");
    }
    while !pages.map(&[12], &stream)? {}
    check!(before - pages.unmapped() == needs(&[12])?, "it has kept what no slab has");
    check!(pages.is_mapped(12) && !pages.is_mapped(2), "other slabs have memory");
    Ok(())
}

fn main() -> ExitCode {
    for (what, test) in [("gets further", gets_further as fn() -> Result<()>), ("goes back", goes_back), ("fewer", fewer)] {
        if let Err(error) = test() {
            println!("{what}: {error}\nFAIL");
            return ExitCode::from(1);
        }
    }
    println!("PASS");
    ExitCode::SUCCESS
}
