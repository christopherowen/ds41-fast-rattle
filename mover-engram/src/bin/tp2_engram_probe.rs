//! Host-only TP2 prompt read, one rank/layer at a time. Use release builds.
//! tp2_engram_probe PACK RANK LAYER prose.ids single|parallel
//! In parallel mode use DS41_ENGRAM_LANES and DS41_ENGRAM_READER_CPUS
//! as for L1, even if testing the L14 file. No GPU, peer, expert I/O or
//! decode. Each prompt starts cold in the 150 MiB software cache.
//! Output digest, misses and page counters compare only within a rank/layer.

#![deny(unsafe_code)]

use mover_disk::keep_awake::KeepAwake;
use mover_disk::reader::Counts;
use mover_engram::files::{Hash, TOKENS, Table};
use mover_engram::layer::{Entries, Layer, Lists, entry_digest};
use mover_engram::rules::{Cache, HEADS, Pass, find};
use mover_ring::cpu::stay_on;
use mover_ring::hosts::{ENTRY, ROW};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn parse(line: &str) -> Result<(&str, Vec<u32>)> {
    let (label, text) = line
        .split_once('|')
        .ok_or("expected label|comma-separated IDs")?;
    let ids = text
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<u32>, _>>()?;
    if label.is_empty()
        || label.contains(char::is_whitespace)
        || ids.is_empty()
        || ids.len() > 32768
        || !ids.len().is_multiple_of(8)
        || ids.iter().any(|&x| x >= TOKENS as u32 || x == 129264)
    {
        return Err("expected 8-aligned paired text input, up to 32768 tokens".into());
    }
    Ok((label, ids))
}

// Form::Two split. History continues through the midpoint.
fn plan(
    ids: &[u32],
    mut local: impl FnMut([u32; 4]) -> Result<[Option<u64>; HEADS]>,
) -> Result<Lists> {
    let pass = Pass {
        tokens: ids.len() as u32,
        first: (ids.len() / 2) as u32,
        whole: false,
    };
    let mut lists = Lists::default();
    for i in 0..ids.len() {
        let to = pass.asker_for_world(i as u32, 2) as usize;
        let four = std::array::from_fn(|j| i.checked_sub(j).map_or(2, |ix| ids[ix]));
        for (head, row) in local(four)?.into_iter().enumerate() {
            if let Some(row) = row {
                lists[to].push(((i * HEADS + head) as u32, row));
            }
        }
    }
    Ok(lists)
}

fn validate(lists: &Lists, entries: &Entries) -> Result<String> {
    for (list, buf) in lists.iter().zip(entries) {
        if list.len() * ENTRY != buf.len() {
            return Err("wrong entry count".into());
        }
        for ((n, _), entry) in list.iter().zip(buf.chunks_exact(ENTRY)) {
            if n.to_le_bytes() != entry[..4] {
                return Err("wrong entry order".into());
            }
        }
    }
    Ok(entry_digest(entries).iter().map(|v| format!("{v:02x}")).collect())
}

fn counts(layer: &Layer) -> Counts {
    let mut total = Counts::default();
    for reader in layer.readers() {
        let c = reader.counts();
        total.batches += c.batches;
        total.bytes += c.bytes;
        total.pieces += c.pieces;
        total.fillers += c.fillers;
        total.timeouts += c.timeouts;
    }
    total
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [pack, rank, which, file, mode] = args.as_slice() else {
        return Err("tp2_engram_probe PACK RANK 1|14 prose.ids single|parallel".into());
    };
    let me: u32 = rank.parse()?;
    if me > 1
        || !matches!(which.as_str(), "1" | "14")
        || !matches!(mode.as_str(), "single" | "parallel")
    {
        return Err("invalid rank, layer or mode".into());
    }
    let text = std::fs::read_to_string(file)?;
    let cases = text.lines().map(parse).collect::<Result<Vec<_>>>()?;
    if cases.is_empty() {
        return Err("no paired prompts".into());
    }
    let late = which == "14";
    let pack = Path::new(pack);
    let hash = Hash::open(&pack.join("engram_hash_meta_1214.bin"))?;
    let table = Arc::new(Table::open_for_world(pack, late, me, 2, hash.keys(late))?);
    let _awake = KeepAwake::start(&table.path)?;
    let cpu = if late { 8 } else { 7 };
    stay_on(cpu)?;
    if mode == "parallel"
        && let Ok(value) = std::env::var("DS41_ENGRAM_READER_CPUS")
    {
        let ids = value
            .split(',')
            .map(|x| x.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if ids.len() != 3
            || ids.contains(&cpu)
            || ids.iter().enumerate().any(|(i, x)| ids[..i].contains(x))
        {
            return Err("expected three distinct helper IDs different from worker".into());
        }
        for helper in ids {
            std::thread::spawn(move || stay_on(helper))
                .join()
                .map_err(|_| "cpu placement panicked")??;
        }
    }
    let sectors = std::env::var("DS41_TP2_ENGRAM_SECTORS").as_deref() == Ok("1");
    let mut layer = Layer::open_for_worker(table.clone(), me, mode == "parallel", sectors, false)?;
    println!(
        "probe rank={me} layer={which} cpu={cpu} mode={mode} helpers_requested={:?} lanes_requested={:?}",
        std::env::var("DS41_ENGRAM_READER_CPUS").ok(),
        std::env::var("DS41_ENGRAM_LANES").ok()
    );
    for (i, r) in layer.readers().iter().enumerate() {
        println!(
            "reader={i} direct={} uring={} fixed={} padded={} sectors={}",
            r.is_direct(),
            r.is_quick(),
            r.registered(),
            r.fills(),
            r.sectors_enabled()
        );
        if !r.is_quick() || !r.is_direct() {
            return Err("all readers must support direct io_uring".into());
        }
    }
    for (label, ids) in cases {
        layer.keep((150 << 20) / (ROW + Cache::EACH))?;
        let t = Instant::now();
        let lists = plan(&ids, |four| {
            let mut own = [None; HEADS];
            for (slot, row) in own.iter_mut().zip(hash.rows(late, &four)?) {
                let p = find(&table.pieces, row).ok_or("row outside table")?;
                if p.owner == me {
                    *slot = Some(p.local);
                }
            }
            Ok(own)
        })?;
        let plan_time = t.elapsed();
        let before = counts(&layer);
        let mut entries = Entries::default();
        let first = Cell::new(None);
        let last = Cell::new(Duration::ZERO);
        let t = Instant::now();
        let (lookups, misses) = layer.fetch_counted(&lists, &mut entries, || {
            let elapsed = t.elapsed();
            first.set(first.get().or(Some(elapsed)));
            last.set(elapsed);
        })?;
        let elapsed = t.elapsed();
        let after = counts(&layer);
        let pieces = after.pieces - before.pieces;
        let digest = validate(&lists, &entries)?;
        println!(
            "prompt={label} rank={me} layer={which} rows={} lookups={lookups} misses={misses} \
            plan_us={} worker_us={} first_beat_us={} after_last_beat_us={} batches={} pieces={pieces} \
            fillers={} bytes={} timeouts={} worker_kops={:.1} sha256={digest}",
            ids.len(),
            plan_time.as_micros(),
            elapsed.as_micros(),
            first.get().unwrap_or_default().as_micros(),
            (elapsed - last.get()).as_micros(),
            after.batches - before.batches,
            after.fillers - before.fillers,
            after.bytes - before.bytes,
            after.timeouts - before.timeouts,
            pieces as f64 / elapsed.as_secs_f64() / 1000.
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_boundaries_history_and_entry_order() {
        let (_, ids) = parse("x|0,1,2,3,4,5,6,7").unwrap();
        let mut seen = Vec::new();
        let lists = plan(&ids, |four| {
            seen.push(four);
            let mut own = [None; HEADS];
            own[17] = Some(42);
            Ok(own)
        })
        .unwrap();
        assert_eq!(seen[0], [0, 2, 2, 2]);
        assert_eq!(seen[4], [4, 3, 2, 1]);
        assert_eq!(lists[0], [0, 1, 4, 5].map(|t| (t * 24 + 17, 42)));
        assert_eq!(lists[1], [2, 3, 6, 7].map(|t| (t * 24 + 17, 42)));
        let mut entries = Entries::default();
        for (list, out) in lists.iter().zip(&mut entries) {
            for (n, _) in list {
                out.extend(n.to_le_bytes());
                out.extend([0u8; ROW]);
            }
        }
        let digest = validate(&lists, &entries).unwrap();
        entries[1][ENTRY - 1] ^= 1;
        assert_ne!(validate(&lists, &entries).unwrap(), digest);
        entries[0][0] ^= 1;
        assert!(validate(&lists, &entries).is_err());
    }

    #[test]
    fn only_paired_text() {
        for bad in [
            "garbage",
            "|0,1,2,3,4,5,6,7",
            "x|1,2,3,4",
            "x|0,1,2,3,4,5,6,129264",
            "x|0,1,2,3,4,5,6,129280",
        ] {
            assert!(parse(bad).is_err());
        }
    }
}
