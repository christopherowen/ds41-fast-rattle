//! Loads a pack on one GPU as the mover does, into memory whose pages are sorted by their kind, and compares every byte
//! on the GPU with the file:
//!
//! `sorted PACK [--plain]`
//!
//! With `--plain` the weights get the memory as it comes, so that one sees what the sorting is good for. The lines that
//! begin with `[ds41_memory]` say how fast random pages of the weights are read. It needs no ring and no other Spark.
//! `DS41_MIN_FREE_MIB` says how much memory stays free, as for the mover.
//!
//! The last line is `PASS` or `FAIL`, and it ends with 0 or 1.

use mover::arguments::configured_keep;
use mover::check;
use mover::device::Device;
use mover::error::{During, Error, Result};
use mover::kernels::Kernels;
use mover::kinds;
use mover::pack::Pack;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "sorted PACK [--plain]";
/// So much comes back from the GPU at once.
const WINDOW: usize = 64 << 20;

/// Compares what is on the GPU with the file, in which the tensors begin at `data`. It gives the number of windows that
/// differ.
fn compare(device: &Device, pack: &Pack, path: &Path) -> Result<usize> {
    let file = File::open(path).during("open the pack")?;
    let mut header = [0; 112];
    file.read_exact_at(&mut header, 0).during("read the header")?;
    // `PackHeader::data_offset`.
    let data = u64::from_le_bytes(std::array::from_fn(|at| header[40 + at]));
    let (stream, there) = (device.stream("compare", 0, false)?, pack.whole());
    let (mut back, mut wanted) = (device.pinned::<u8>("back", WINDOW)?, vec![0; WINDOW]);
    let mut wrong = 0;
    for at in (0..there.len()).step_by(WINDOW) {
        let len = WINDOW.min(there.len() - at);
        stream.get(&mut back, 0, there, at..at + len)?;
        stream.finish()?;
        file.read_exact_at(&mut wanted[..len], data + at as u64).during("read the pack")?;
        if back.values(..len)?[..] != wanted[..len] {
            wrong += 1;
            println!("the bytes from {at} on are WRONG");
        }
    }
    Ok(wrong)
}

fn run(path: &Path, is_plain: bool) -> Result<bool> {
    let (device, keep) = (Device::new(None)?, configured_keep()?);
    let kernels = Kernels::load(&device)?;
    let began = Instant::now();
    let pack = if is_plain {
        Pack::load(&device, path, true)?
    } else {
        Pack::load_into(&device, path, true, |bytes, tensors| kinds::room(&device, &kernels, 0, keep, bytes, tensors))?
    };
    println!("rank {} of {}, loaded in {:.1} s", pack.rank, pack.ranks, began.elapsed().as_secs_f64());
    kinds::log_speed(&device, &kernels, 0, pack.whole())?;
    let wrong = compare(&device, &pack, path)?;
    check!(wrong == 0, "{wrong} parts of the weights differ from the file");
    println!("all {} bytes on the GPU are those of the file", pack.whole().len());
    Ok(true)
}

fn main() -> ExitCode {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let done = match given.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [path] => run(Path::new(path), false),
        [path, "--plain"] => run(Path::new(path), true),
        _ => Err(Error::new(USAGE)),
    };
    if let Err(error) = &done {
        println!("sorted: {error}");
    }
    let good = matches!(done, Ok(true));
    println!("{}", if good { "PASS" } else { "FAIL" });
    if good { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
