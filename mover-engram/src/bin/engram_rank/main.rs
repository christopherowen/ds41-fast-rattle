//! One rank that fetches rows of the Engram, on a computer without a GPU and against the stand-in for libibverbs:
//! `engram_rank RANK PORT FOLDER SCRIPT OUT`. `tests/trace/engram/run.py` starts four of them.
//!
//! FOLDER has the hash's file, this rank's tables, and `fours`, which are numbers of four bytes. The lines of the
//! script are what the mover asks of its store, and all ranks get the same. `FROM` and `COUNT` are a part of `fours`.
//!
//! - `ahead FROM COUNT`, `begin FROM COUNT FIRST SHARED`, `end`: as in the mover. FIRST is 0 if there are no halves.
//! - `fetch LAYER FROM COUNT`: OUT gets the line's number, the first token whose rows this rank has now, how many there
//!   are, and their bytes.
//! - `cut RANK LAYER PAGES`: that rank's file loses all but so many pages, while it is open.
//! - `die RANK`: that rank is gone at once.
//! - `sleep MS`

#![forbid(unsafe_code)]

mod links;
#[path = "../../../../mover-ring/src/bin/ring_rank/net.rs"]
mod net;
#[path = "../../../../mover-ring/src/bin/ring_rank/sockets.rs"]
mod sockets;

use mover_engram::clock::Clock;
use mover_engram::error::{Error, Result};
use mover_engram::files::{LAYERS, name};
use mover_engram::store::{Fill, Staging, Store, TOKEN};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

/// Ordinary memory instead of what a GPU would read.
#[derive(Default)]
struct Here {
    places: [[Vec<u8>; 2]; 2],
}

impl Staging for Here {
    fn write(&mut self, late: bool, prompt: bool, len: usize, fill: Fill<'_>) -> Result<()> {
        let place = &mut self.places[usize::from(late)][usize::from(prompt)];
        // Whatever isn't written shows up as a difference.
        place.clear();
        place.resize(len, 0xDD);
        fill(place)
    }
}

fn error(error: impl std::fmt::Display) -> Error {
    Error(error.to_string())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [me, port, folder, script, out] = &arguments[..] else {
        eprintln!("engram_rank RANK PORT FOLDER SCRIPT OUT");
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

/// For the test of the memory: what this process has written to and still holds.
fn say_memory() -> Result<()> {
    let text = std::fs::read_to_string("/proc/self/status").map_err(error)?;
    let line = text.lines().find_map(|line| line.strip_prefix("RssAnon:")).unwrap_or("0 kB");
    println!("holds {} KiB", line.trim().trim_end_matches(" kB"));
    Ok(())
}

fn run(me: &str, port: &str, folder: &Path, script: &str, out: &str) -> Result<u64> {
    let me = me.parse::<u32>().map_err(error)?;
    let (mut mesh, sockets) = links::connect(me, port.parse().map_err(error)?)?;
    let mib = std::env::var("ENGRAM_MIB").map_or(Ok(16), |mib| mib.parse()).map_err(error)?;
    say_memory()?;
    let mut store = Store::open(&folder.join("engram_hash_meta_1214.bin"), folder, me)?;
    say_memory()?;
    store.keep(mib)?;
    say_memory()?;
    links::meet(&sockets)?;
    mesh.hosts(|hosts| store.agree(hosts))?;
    let bytes = std::fs::read(folder.join("fours")).map_err(error)?;
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let fours = words.as_chunks::<4>().0;
    let some = |from: usize, count: usize| {
        fours.get(from..from + count).ok_or_else(|| Error("the script asks for tokens that aren't there".into()))
    };
    let (mut here, mut fetched) = (Here::default(), 0);
    let mut clock = Clock::new(std::env::var_os("ENGRAM_CLOCK"))?;
    let mut out = BufWriter::new(File::create(out).map_err(error)?);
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
                let late = layer == LAYERS[1] as usize;
                let found = mesh.hosts(|hosts| store.fetch(hosts, late, some(from, count)?, &mut here));
                clock.note(number, &store)?;
                let (found, since) = (found?, Instant::now());
                let tokens = found.tokens.len();
                for word in [number, found.tokens.start as u32, tokens as u32] {
                    out.write_all(&word.to_le_bytes()).map_err(error)?;
                }
                let place = &here.places[usize::from(late)][usize::from(found.prompt)];
                out.write_all(&place[found.from * TOKEN..(found.from + tokens) * TOKEN]).map_err(error)?;
                clock.count(since);
                fetched += tokens as u64;
            }
            ("cut", &[rank, layer, pages]) => {
                if rank == me as usize {
                    let path = folder.join(name(layer == LAYERS[1] as usize, me));
                    let file = OpenOptions::new().write(true).open(path).map_err(error)?;
                    file.set_len(4096 * pages as u64).map_err(error)?;
                }
            }
            ("die", &[rank]) => {
                if rank == me as usize {
                    std::process::abort();
                }
            }
            ("sleep", &[ms]) => std::thread::sleep(Duration::from_millis(ms as u64)),
            _ => return Err(Error(format!("a bad line: {line}"))),
        }
    }
    out.flush().map_err(error)?;
    links::leave(mesh, &sockets)?;
    drop(store);
    Ok(fetched)
}
