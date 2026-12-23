//! Does what a script says with a table and with the file for parked conversations: `disk_run FOLDER SEED SCRIPT`.
//!
//! `tests/trace/disk/original.cpp` says what the lines mean, and does the same with ds41-fast's code.

use mover_disk::crc::{BLOCK, block_crc};
use mover_disk::error::Result;
use mover_disk::kv::{BlockReaders, KvFile, Sectors};
use mover_disk::memory::{Memory, Pages, bytes};
use mover_disk::reader::Reader;
use mover_disk::rules::Read;
use std::collections::HashMap;
use std::path::Path;
use std::process::exit;
use std::sync::Arc;
use std::time::{Duration, Instant};

const PAGES: u64 = 16384;
const ROOM: usize = 16 << 20;
const OTHER: usize = 4 << 20;

fn mix(seed: u64, line: u64, at: u64) -> u64 {
    let z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(line.wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add(at.wrapping_mul(0xA076_1D64_78BD_642F));
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn word_of_table(at: u64) -> u64 {
    let z = (at + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (z ^ (z >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

fn word_of_block(block: u64, at: u64) -> u64 {
    word_of_table((block + 1) << 40 | at)
}

fn stop(what: &str, code: i32) -> ! {
    println!("stops: {what}");
    exit(code)
}

fn need<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| stop(&error.0, 3))
}

/// Puts a line into the trace of the stand-in. Without it this does nothing.
fn say(text: &str) {
    // SAFETY: there is no such descriptor, so nothing is written.
    unsafe { libc::write(-77, text.as_ptr().cast(), text.len()) };
}

fn name(what: &str, memory: &dyn Memory) {
    say(&format!("name {what} {} {}", memory.start() as usize, memory.len()));
}

fn some_reads(seed: u64, line: u64, count: u64, room: usize) -> Vec<Read> {
    let (mut reads, mut to) = (Vec::new(), 0);
    for i in 0..count {
        let kind = mix(seed, line, 3 * i);
        let pages = match kind % 8 {
            0 => 1 + (kind >> 8) % 64,
            1 => 0,
            _ => 1 + (kind >> 8) % 3,
        };
        to += 4096 * (mix(seed, line, 3 * i + 1) % 2);
        if to + 4096 * pages > room as u64 {
            break;
        }
        let from = 4096 * (mix(seed, line, 3 * i + 2) % (PAGES - 64));
        reads.push(Read { from, to, len: 4096 * pages as u32 });
        to += 4096 * pages;
    }
    reads
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [folder, seed, script] = &arguments[..] else { exit(2) };
    let (folder, Ok(seed), Ok(script)) = (Path::new(folder), seed.parse::<u64>(), std::fs::read_to_string(script))
    else {
        exit(2)
    };
    let room: Arc<dyn Memory> = Arc::new(need(Pages::new(ROOM, 0)));
    let other: Arc<dyn Memory> = Arc::new(need(Pages::new(OTHER, 0)));
    let mut reader = need(Reader::open(&folder.join("table"), &room));
    let bit = u8::from;
    println!(
        "reader: quick {}, direct {}, fills {}",
        bit(reader.is_quick()),
        bit(reader.is_direct()),
        bit(reader.fills())
    );
    name("room", &*room);
    name("other", &*other);

    let file = Arc::new(need(KvFile::open(&folder.join("kv"), 0, 41 << 20, 1 << 20)));
    need(file.empty());
    let staging: Arc<dyn Memory> = Arc::new(need(Pages::new(32 * BLOCK, 0)));
    let mut readers = need(BlockReaders::new());
    name("staging", &*staging);
    let mut sums = HashMap::new();
    say("begin");

    for (line, words) in (1..).zip(script.lines()) {
        let mut words = words.split_whitespace();
        let what = words.next().unwrap_or("");
        let mut number = || words.next().and_then(|word| word.parse::<u64>().ok()).unwrap_or(0);
        let (a, b) = (number(), number());
        say(&format!("line {line}"));
        let done = match what {
            "read" | "pipe" => {
                let to = if b == 1 { &other } else { &room };
                let reads = some_reads(seed, line, a, to.len());
                let done = if what == "read" {
                    reader.read(&reads, to)
                } else {
                    reader.start(&reads, to).and_then(|()| reader.wait())
                };
                if done.is_ok() {
                    for read in &reads {
                        let place = read.to as usize..read.to as usize + read.len as usize;
                        // SAFETY: the reads are over, and nobody else writes there.
                        let got = unsafe { bytes(&**to, place) };
                        let right = (read.from / 8..).flat_map(|at| word_of_table(at).to_ne_bytes());
                        if !got.iter().copied().eq(right.take(got.len())) {
                            stop("wrong bytes", 5);
                        }
                    }
                }
                done
            }
            "odd" => {
                let read = |from, to, len| Read { from, to, len };
                let reads = [read(0, 0, 100), read(512, 0, 4096), read(0, ROOM as u64 - 4096, 8192)];
                reader.read(&reads[a as usize % 3..][..1], &room)
            }
            "put" => {
                let mut block = need(Sectors::new(BLOCK));
                for (word, at) in block.chunks_exact_mut(8).zip(0..) {
                    word.copy_from_slice(&word_of_block(a, at).to_ne_bytes());
                }
                sums.insert(a as u32, block_crc((&*block).try_into().unwrap()));
                let mut pieces = block.chunks(b as usize).enumerate();
                pieces.try_for_each(|(i, piece)| file.write_block(a as u32, i * b as usize, piece))
            }
            "erase" => {
                sums.insert(a as u32, block_crc(&[0; BLOCK]));
                file.erase(a as u32, 0, BLOCK)
            }
            "get" => {
                let blocks: Vec<_> = (a as u32..(a + b) as u32)
                    .map(|block| (block, sums.get(&block).copied().unwrap_or_default()))
                    .collect();
                let end = Instant::now() + Duration::from_secs(20);
                let done = readers.start(&file, &blocks, &staging, 0).and_then(|()| readers.wait(end));
                if done.is_ok() {
                    // SAFETY: the reads are over, and nobody else writes there.
                    let got = unsafe { bytes(&*staging, 0..blocks.len() * BLOCK) };
                    for (word, i) in got.chunks_exact(8).zip(0..) {
                        let (block, at) = (a + i / (BLOCK as u64 / 8), i % (BLOCK as u64 / 8));
                        if word != word_of_block(block, at).to_ne_bytes() && word != [0; 8] {
                            stop("a wrong block", 5);
                        }
                    }
                }
                done
            }
            "sync" => file.sync(),
            _ => exit(2),
        };
        print!("line {line}: {}", if done.is_ok() { "well" } else { "refused" });
        if what == "put" {
            sums[&(a as u32)].iter().for_each(|sum| print!(" {sum:08x}"));
        }
        println!();
        if let (Err(error), true) = (&done, std::env::var_os("DISK_SAY").is_some()) {
            println!("{error}");
        }
    }
    say("end");
    let counts = reader.counts();
    println!("batches {}, bytes {}", counts.batches, counts.bytes);
    drop((readers, file, staging, reader, room, other));
    say("over");
    println!("all as computed");
}
