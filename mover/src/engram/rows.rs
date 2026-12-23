//! The compact gather of `ExternalEngramStore::fetch_rows`. All ranks ask for the same fours, including the rows
//! they leave to other ranks to project. A rank reads only its own heads. There is no cache or read-ahead here.

use super::LOOKED;
use super::fours::{BLOCK, Four};
use super::hash::ExactHash;
use crate::model::ENGRAM_LAYERS;
use mover_disk::engram::Balanced;
use mover_ring::check;
use mover_ring::error::{During, Error, Result};
use mover_ring::hosts::{ENTRY, Hosts, ROW};
use mover_ring::link::BUFFER;
use std::fs::File;
use std::path::Path;

const HEADS: usize = 24;
const WIDTH: usize = LOOKED / HEADS;
const _: () = assert!(BLOCK * HEADS * ENTRY <= BUFFER && WIDTH + WIDTH / 32 == ROW);

pub(super) struct Lookup {
    hash: ExactHash,
    shards: [Balanced; 2],
    ids: Vec<[u64; HEADS]>,
    all: Vec<u8>,
    table: Vec<[u16; 256]>,
}

impl Lookup {
    pub fn open(dir: &Path, hosts: &mut Hosts<'_>) -> Result<Self> {
        // Even a rank that could not open its files has to take part. Otherwise its peers can enter the first
        // gather with nobody to answer them. Keep the success flag separate: zero is a possible digest.
        let local = Self::local(dir, hosts.me as usize);
        let mut report = [0; 9];
        if let Ok(rows) = &local {
            report[0] = 1;
            report[1..].copy_from_slice(&rows.hash.digest().to_le_bytes());
        }
        let all = hosts.small(&report)?;
        let rows = local?;
        for (rank, other) in all.chunks_exact(report.len()).enumerate() {
            check!(other[0] == 1, "rank {rank} could not open its Engram files");
            check!(other == report, "the ranks have different Engram hashes");
        }
        Ok(rows)
    }

    fn local(dir: &Path, rank: usize) -> Result<Self> {
        let path = dir.join("engram_hash_meta_1214.bin");
        let hash = ExactHash::read(File::open(&path).during(path.display())?).during(path.display())?;
        let open = |layer| {
            let path = dir.join(format!("engram_L{layer}_rank{rank}.bin"));
            let counts = hash.primes(layer).ok_or_else(|| Error(format!("no Engram at layer {layer}")))?;
            Balanced::open(&path, layer as u32, rank, counts)
        };
        let [first, second] = ENGRAM_LAYERS;
        let shards = [open(first)?, open(second)?];
        Ok(Self { hash, shards, ids: Vec::new(), all: Vec::new(), table: dequant_table() })
    }

    pub fn read(&mut self, hosts: &mut Hosts<'_>, layer: usize, fours: &[Four], to: &mut [u16]) -> Result<()> {
        check!(fours.len() <= BLOCK && to.len() == fours.len() * LOOKED, "wrong Engram block size");
        let Some(index) = ENGRAM_LAYERS.iter().position(|&n| n == layer) else {
            return Err(Error(format!("no Engram at layer {layer}")));
        };
        self.ids.clear();
        for &four in fours {
            self.ids.push(self.hash.row_ids(layer, four).ok_or_else(|| Error(format!("bad Engram tokens {four:?}")))?);
        }
        let mine = self.shards[index].compact(&self.ids)?;
        self.all.resize(fours.len() * HEADS * ROW, 0);
        hosts.compact(mine, &mut self.all)?;
        for (row, out) in self.all.chunks_exact(ROW).zip(to.chunks_exact_mut(WIDTH)) {
            let (codes, scales) = row.split_at(WIDTH);
            for ((group, values), &scale) in codes.chunks_exact(32).zip(out.chunks_exact_mut(32)).zip(scales) {
                let table = &self.table[scale as usize];
                for (value, &code) in values.iter_mut().zip(group) {
                    *value = table[code as usize];
                }
            }
        }
        Ok(())
    }
}

/// `dequant_lut_` in `07_engram_store.cuh`. Scale 0 is 2^-127, not zero. Scale 255 is zero. The two e4m3 NaNs
/// both give CUDA's bf16 NaN, even when multiplied by zero. Round to nearest, ties to even.
fn dequant_table() -> Vec<[u16; 256]> {
    (0..256u32)
        .map(|scale| {
            let factor = f32::from_bits(match scale {
                0 => 0x00400000,
                255 => 0,
                _ => scale << 23,
            });
            std::array::from_fn(|code| {
                let magnitude = (code & 127) as u32;
                if magnitude == 127 {
                    return 0x7fff;
                }
                let x = if magnitude < 8 {
                    magnitude as f32 / 512.0
                } else {
                    f32::from_bits(((magnitude >> 3) + 120) << 23 | (magnitude & 7) << 20)
                };
                let bits = (x * factor).to_bits();
                let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
                ((code as u16 & 128) << 8) | rounded as u16
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::engram::MADE;
    use crate::engram::store::{Packed, Store};
    use crate::ring::Ring;
    use mover_ring::mesh::{Addresses, Mesh};
    use mover_ring::slab::Slab;
    use std::cell::RefCell;
    use std::net::Ipv4Addr;
    use std::rc::Rc;
    use std::time::{Duration, Instant};

    /// `tests/engram_rows.sh` starts one copy on each of four ranks, with the stand-ins for CUDA and verbs.
    #[test]
    #[ignore = "needs the four ranks of tests/engram_rows.sh"]
    fn packed_rows_on_four_ranks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let me = std::env::var("RING_RANK")?.parse()?;
        let addresses = Addresses { ranks: [Ipv4Addr::LOCALHOST; 4], port: std::env::var("ENGRAM_PORT")?.parse()? };
        let mut mesh = Mesh::connect(me, &addresses, 43, Slab::ordinary(me)?, None)?;
        let dir = Path::new(".");
        let fours: Vec<Four> = (0..64).map(|n| [n * 701, n * 31, n + 2, 2]).collect();
        let expected = |layer| {
            std::fs::read(format!("expected{layer}.bin"))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&bits| u16::from_le_bytes(bits))
                .collect::<Vec<_>>()
        };

        // A full prompt block crosses many disk batches and nearly fills the ring's buffer. The CUDA stand-in
        // doesn't copy this many bytes, so compare at the host boundary.
        let mut lookup = mesh.hosts(|hosts| Lookup::open(dir, hosts))?;
        let prompt: Vec<_> = fours.iter().copied().cycle().take(BLOCK).collect();
        let mut block = vec![0; BLOCK * LOOKED];
        mesh.hosts(|hosts| lookup.read(hosts, 1, &prompt, &mut block))?;
        assert!(block.iter().eq(expected(1).iter().cycle().take(block.len())));
        drop(lookup);

        // Switch streams before the first destination is read back. Reusing the pinned buffer must not overwrite it.
        let mesh = Rc::new(RefCell::new(mesh));
        let device = Device::new(None)?;
        let store = Packed::open(&device, mesh.clone(), dir)?;
        let main = device.stream("main", 0, false)?;
        let other = device.stream("other", 0, false)?;
        let mut one = device.zeros("one", fours.len() * LOOKED)?;
        let mut two = device.zeros("two", 16 * LOOKED)?;
        device.settle()?;
        store.begin(&fours, None, false)?;
        store.fetch(&main, 1, &fours, &mut main.write(&mut one, ..)?)?;
        store.ahead(&fours[3..19])?;
        store.fetch(&other, 14, &fours[3..19], &mut other.write(&mut two, ..)?)?;
        // Early::make gathers one quarter of the projected layer 14 rows on the very same links.
        let ring: &dyn Ring = &*mesh;
        let bytes = 16 * MADE / 4 * size_of::<u16>();
        let gathered = ring.gather_host(&vec![me as u8; bytes])?;
        assert_eq!(gathered.len(), 4 * bytes);
        for (rank, part) in gathered.chunks_exact(bytes).enumerate() {
            assert!(part.iter().all(|&byte| byte == rank as u8));
        }
        ring.check()?;
        store.end()?;
        main.finish()?;
        other.finish()?;
        assert!(device.get_now(&one, ..)? == expected(1));
        assert!(device.get_now(&two, ..)? == expected(14)[3 * LOOKED..19 * LOOKED]);
        drop(store);
        let mut mesh = Rc::into_inner(mesh).unwrap().into_inner();
        mesh.drain()?;
        mesh.sockets().meet(Instant::now() + Duration::from_secs(20))?;
        // One missing shard must stop *all* ranks at open, not leave three waiting for their first gather.
        let path = if me == 3 { Path::new("missing") } else { dir };
        assert!(mesh.hosts(|hosts| Lookup::open(path, hosts)).is_err());
        drop(mesh.close());
        Ok(())
    }
}
