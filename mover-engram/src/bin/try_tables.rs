//! Reads rows of this Spark's tables of the Engram as its mover does, and says how long that takes. One Spark is enough,
//! since the rows that others have are left out: `try_tables HASH FOLDER RANK [SEED]`.
//!
//! The tokens are random, so their rows are all over the files, and none is kept in memory. A real text asks for many
//! rows again that the mover still has. So this is the worst that the disk has to do for a pass of that size.
//!
//! Some of the rows are compared with what an ordinary read of the same place gives. It ends with 0 if they are the
//! same, and not empty.

#![forbid(unsafe_code)]

use mover_disk::keep_awake::KeepAwake;
use mover_engram::check;
use mover_engram::error::{During, Error, Result};
use mover_engram::files::{Hash, LAYERS, ROWS, TOKENS, Table, name};
use mover_engram::layer::{Entries, Layer, Lists};
use mover_engram::rules::{at, find, held};
use mover_ring::cpu::stay_on;
use mover_ring::hosts::{ENTRY, ROW};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Tokens of a pass, and how many such passes. More than 192 are prompts, and only these use all readers of layer 1.
const CASES: [(usize, usize); 8] =
    [(1, 100), (4, 100), (8, 100), (16, 100), (64, 100), (192, 50), (1000, 20), (8192, 5)];
/// Between two passes, as if the GPU worked on one. A disk that has nothing to do may take a nap.
const APART: Duration = Duration::from_millis(10);
/// So many rows of the first pass of each case are read a second time.
const COMPARED: usize = 1200;

/// `splitmix64`
struct Random(u64);

impl Random {
    fn token(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % TOKENS as u64) as u32
    }
}

/// A layer, and the same file for ordinary reads.
struct Both {
    table: Arc<Table>,
    layer: Layer,
    file: File,
    compared: usize,
    empty: usize,
}

impl Both {
    fn open(folder: &Path, late: bool, me: u32, hash: &Hash) -> Result<Self> {
        let table = Arc::new(Table::open(folder, late, me, hash.keys(late))?);
        let file = File::open(&table.path).during(table.path.display())?;
        let about = file.metadata().during(table.path.display())?;
        println!(
            "layer {}: {} has {} of {} rows and {} header. {:.1} of its {:.1} GB are on the disk",
            LAYERS[usize::from(late)],
            name(late, me),
            held(&table.pieces, me),
            ROWS[usize::from(late)],
            if table.start == 0 { "no" } else { "a" },
            about.blocks() as f64 * 512e-9,
            about.len() as f64 * 1e-9,
        );
        let layer = Layer::open(table.clone(), me, !late)?;
        Ok(Self { table, layer, file, compared: 0, empty: 0 })
    }

    /// The rows of this rank for these tokens, as places in its file.
    fn own(&self, hash: &Hash, late: bool, me: u32, fours: &[[u32; 4]]) -> Result<Vec<(u32, u64)>> {
        let (mut own, mut number) = (Vec::new(), 0);
        for four in fours {
            for row in hash.rows(late, four)? {
                let place = find(&self.table.pieces, row).ok_or_else(|| Error(format!("no rank has row {row}")))?;
                if place.owner == me {
                    own.push((number, place.local));
                }
                number += 1;
            }
        }
        Ok(own)
    }

    /// Compares rows that `fetch` has brought with an ordinary read.
    fn compare(&mut self, own: &[(u32, u64)], entries: &[u8]) -> Result<()> {
        for ((_, local), entry) in own.iter().zip(entries.as_chunks::<ENTRY>().0).take(COMPARED) {
            let (from, mut row) = (at(self.table.start, *local), [0; ROW]);
            self.file.read_exact_at(&mut row, from).during(self.table.path.display())?;
            check!(entry[ENTRY - ROW..] == row, "{}: other bytes at {from}", self.table.path.display());
            self.compared += 1;
            self.empty += usize::from(row == [0; ROW]);
        }
        Ok(())
    }
}

/// The middle one of these times, the one that 99 of 100 don't exceed, and the longest, in milliseconds.
fn times(mut all: Vec<Duration>) -> [f64; 3] {
    all.sort_unstable();
    let last = all.len() - 1;
    [last / 2, last * 99 / 100, last].map(|at| all[at].as_secs_f64() * 1e3)
}

fn run(hash: &Path, folder: &Path, me: u32, seed: u64) -> Result<()> {
    let hash = Hash::open(hash)?;
    let mut both = [Both::open(folder, false, me, &hash)?, Both::open(folder, true, me, &hash)?];
    let _awake = KeepAwake::start(&both[0].table.path)?;
    // As the thread for layer 1. Another CPU does as well, only slower.
    let _ = stay_on(7);
    println!("Milliseconds for the rows of a pass, seed {seed}: the middle one, 99 of 100, and the longest");
    println!("{:>7} {:>7} {:>9} {:>26} {:>26}", "tokens", "passes", "own rows", "layer 1", "layer 14");
    let (mut random, mut entries) = (Random(seed), Entries::default());
    for (tokens, passes) in CASES {
        let (mut took, mut rows) = ([vec![], vec![]], 0);
        for pass in 0..passes {
            std::thread::sleep(APART);
            let mut four = || std::array::from_fn(|_| random.token());
            let fours: Vec<[u32; 4]> = (0..tokens).map(|_| four()).collect();
            // Layer 14's rows come after those of layer 1 in the mover too.
            for (late, one) in both.iter_mut().enumerate() {
                let lists: Lists = [one.own(&hash, late == 1, me, &fours)?, vec![], vec![], vec![]];
                let since = Instant::now();
                one.layer.fetch(&lists, &mut entries, || ())?;
                took[late].push(since.elapsed());
                rows += lists[0].len();
                if pass == 0 {
                    one.compare(&lists[0], &entries[0])?;
                }
            }
        }
        let [early, late] = took.map(|took| times(took).map(|time| format!("{time:8.2}")).concat());
        println!("{tokens:>7} {passes:>7} {:>9} {early:>26} {late:>26}", rows / passes / 2);
    }
    for Both { table, compared, empty, .. } in &both {
        println!("{}: {compared} rows are the same in an ordinary read, {empty} are empty", table.path.display());
        check!(empty * 2 < *compared, "{} isn't a real table, or not all of it was copied", table.path.display());
    }
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |since| since.as_millis() as u64);
    let (names, rest) = arguments.split_at(arguments.len().min(2));
    let numbers: Option<Vec<u64>> = rest.iter().map(|word| word.parse().ok()).collect();
    let (me, seed) = match numbers.as_deref() {
        Some(&[me @ 0..4]) => (me as u32, now),
        Some(&[me @ 0..4, seed]) => (me as u32, seed),
        _ => {
            eprintln!("try_tables HASH FOLDER RANK [SEED]");
            std::process::exit(2)
        }
    };
    match run(Path::new(&names[0]), Path::new(&names[1]), me, seed) {
        Ok(()) => println!("PASS"),
        Err(error) => {
            println!("WRONG: {error}");
            std::process::exit(1)
        }
    }
}
