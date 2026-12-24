//! Runs the Engram's store of the mover without a GPU: `engram_disk RANK PORT FOLDER SCRIPT OUT`. The stand-in of
//! `tests/trace` takes the place of the driver, and that of `tests/trace/verbs` the network's. The script and OUT are
//! those of `engram_rank` in `mover-engram`, but OUT has the numbers that the layers get, in bf16, and only fetches.
//! `tests/trace/engram/run.py mover` starts four of these.

#[path = "../../../mover-engram/src/bin/engram_rank/links.rs"]
mod links;
#[path = "../../../mover-ring/src/bin/ring_rank/net.rs"]
mod net;
#[path = "../../../mover-ring/src/bin/ring_rank/sockets.rs"]
mod sockets;

use mover::check;
use mover::device::{Device, Side};
use mover::engram::LOOKED;
use mover::engram::disk::{Disk, Links};
use mover::engram::fours::{BLOCK, Four};
use mover::engram::store::Store;
use mover::error::{During, Error, Result};
use mover::kernels::{Kernels, On};
use mover::ring::Missing;
use mover_engram::clock::Clock;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

/// The most rows of a pass in the scripts.
const MOST: usize = 16_384;
/// What memory has that nobody wrote. No row gives such a number: its last bits are 0.
const UNTOUCHED: u8 = 0xDD;

fn error(error: impl std::fmt::Display) -> Error {
    Error(error.to_string())
}

/// What others are said to need, so that the store leaves about `mib` MiB over what always stays free.
fn all_but(mib: u64) -> Result<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").map_err(error)?;
    let line = text.lines().find_map(|line| line.strip_prefix("MemAvailable:")).unwrap_or_default();
    let kib = line.trim().trim_end_matches("kB").trim().parse::<u64>().map_err(error)?;
    Ok((kib / 1024).saturating_sub(8192 + mib))
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [me, port, folder, script, out] = &arguments[..] else {
        eprintln!("engram_disk RANK PORT FOLDER SCRIPT OUT");
        std::process::exit(2)
    };
    match run(me, port, Path::new(folder), script, out) {
        Ok(fetched) => println!("rank {me}: {fetched} tokens fetched"),
        Err(error) => {
            println!("rank {me} stops: {error}");
            std::process::exit(3)
        }
    }
}

fn run(me: &str, port: &str, folder: &Path, script: &str, out: &str) -> Result<usize> {
    let me = me.parse::<u32>().map_err(error)?;
    let (mesh, sockets) = links::connect(me, port.parse().map_err(error)?).map_err(error)?;
    let mesh = Rc::new(RefCell::new(mesh));
    let device = Device::new(None)?;
    let kernels = Kernels::load(&device)?;
    // As in the mover, decode passes have a stream of their own for layer 14.
    let (stream, early) = (device.stream("stream", 0, true)?, device.stream("early", 0, true)?);
    let side = Side::new(&device)?;
    let hash = folder.join("engram_hash_meta_1214.bin");
    let store = Disk::open(&device, Rc::clone(&mesh) as Rc<dyn Links>, &hash, folder, me, MOST)?;
    store.keep(all_but(700)?)?;
    links::meet(&sockets).map_err(error)?;
    let mut looked = device.zeros::<u16>("d_engram_rows", BLOCK * LOOKED)?;
    device.settle()?;
    let bytes = std::fs::read(folder.join("fours")).map_err(error)?;
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let fours: &[Four] = words.as_chunks::<4>().0;
    let some = |from: usize, count: usize| {
        fours.get(from..from + count).ok_or_else(|| Error::new("the script asks for tokens that aren't there"))
    };
    let mut clock = Clock::new(std::env::var_os("ENGRAM_CLOCK")).map_err(error)?;
    let (mut fetched, mut out) = (0, BufWriter::new(File::create(out).map_err(error)?));
    for (number, line) in (0u32..).zip(std::fs::read_to_string(script).map_err(error)?.lines()) {
        let mut words = line.split_whitespace();
        let what = words.next().unwrap_or("");
        let n: Vec<usize> = words.map(|word| word.parse().map_err(error)).collect::<Result<_>>()?;
        match (what, &n[..]) {
            ("ahead", &[from, count]) => store.ahead(some(from, count)?)?,
            ("begin", &[from, count, first, shared]) => {
                store.begin(some(from, count)?, (first > 0).then_some(first), shared != 0)?;
            }
            ("end", []) => store.end()?,
            ("fetch", &[layer, from, count]) => {
                let to = if layer == 14 && count <= 16 { &early } else { &stream };
                let on = On { kernels: &kernels, stream: to, side: &side, ring: &Missing };
                to.fill(&mut looked, ..count * LOOKED, UNTOUCHED)?;
                let done = store.fetch(on, layer, some(from, count)?, &mut to.write(&mut looked, ..count * LOOKED)?);
                store.note(&mut clock, number)?;
                done.during(format!("line {number}"))?;
                to.finish()?;
                let since = Instant::now();
                let values = device.get_now(&looked, ..count * LOOKED)?;
                let none = u16::from_le_bytes([UNTOUCHED; 2]);
                let written: Vec<bool> =
                    values.chunks(LOOKED).map(|token| token.iter().any(|&each| each != none)).collect();
                let start = written.iter().position(|&is| is).unwrap_or(0);
                let tokens = written.iter().filter(|&&is| is).count();
                check!(written[start..start + tokens].iter().all(|&is| is), "the rows aren't next to each other");
                for word in [number, start as u32, tokens as u32] {
                    out.write_all(&word.to_le_bytes()).map_err(error)?;
                }
                let bytes: Vec<u8> = values[start * LOOKED..(start + tokens) * LOOKED]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                out.write_all(&bytes).map_err(error)?;
                clock.count(since);
                fetched += tokens;
            }
            _ => return Err(Error(format!("a bad line: {line}"))),
        }
    }
    out.flush().map_err(error)?;
    drop(store);
    let mesh = Rc::into_inner(mesh).ok_or_else(|| Error::new("somebody still has the links"))?;
    links::leave(mesh.into_inner(), &sockets).map_err(error)?;
    Ok(fetched)
}
