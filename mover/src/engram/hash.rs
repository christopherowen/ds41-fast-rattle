//! The 24 global rows that a `Four` names, before they are divided among ranks. `include/ds41_engram_hash_exact.hpp`.

use super::fours::{BEFORE, Four, PAD};
use crate::model::{ENGRAM_LAYERS, VOCABULARY};
use crate::sha256::Sha256;
use std::io::{self, ErrorKind, Read};

const HEADS: usize = 8;
const ROWS: usize = BEFORE * HEADS;
const COMPRESSED: u32 = 99092;

struct Table {
    multipliers: [u64; 4],
    primes: [u32; ROWS],
    offsets: [u32; ROWS],
}

pub struct ExactHash {
    tables: [Table; 2],
    tokens: Box<[u32]>,
    digest: u64,
}

fn sum(bytes: &[u8]) -> [u8; 32] {
    let mut sha = Sha256::default();
    sha.add(bytes);
    sha.end()
}

impl ExactHash {
    /// `engram_hash_meta_1214.bin`, from `pack/export_engram_hash_1214.py`. There is no legacy fallback.
    pub fn read(from: impl Read) -> io::Result<Self> {
        const HEADER: usize = 32;
        const PRIMES: usize = HEADER + 2 * 4 * 8;
        const OFFSETS: usize = PRIMES + 2 * ROWS * 4;
        const MAP: usize = OFFSETS + 2 * ROWS * 4;
        const FOOTER: usize = MAP + 4 * VOCABULARY;
        const SIZE: usize = FOOTER + 32;
        let bad = |why| io::Error::new(ErrorKind::InvalidData, why);
        let mut bytes = Vec::with_capacity(SIZE + 1);
        from.take((SIZE + 1) as u64).read_to_end(&mut bytes)?;
        if bytes.len() != SIZE {
            return Err(bad("wrong length of Engram metadata"));
        }
        let (words, _) = bytes.as_chunks::<4>();
        let word = |i: usize| u32::from_le_bytes(words[i]);
        if &bytes[..8] != b"DS41EGH1"
            || word(2) != 1
            || word(3) as usize != VOCABULARY
            || word(4) != COMPRESSED
            || [word(6) as usize, word(7) as usize] != ENGRAM_LAYERS
        {
            return Err(bad("wrong header of Engram metadata"));
        }
        let digest = sum(&bytes[..FOOTER]);
        if digest != bytes[FOOTER..] {
            return Err(bad("wrong checksum of Engram metadata"));
        }
        // The tokenizer can change the map, but never the divisors, offsets or multipliers.
        const TEACHER: [u8; 32] = [
            0x0c, 0x54, 0x26, 0xa3, 0x03, 0x05, 0xe3, 0x9b, 0x18, 0xb2, 0x03, 0x24, 0x89, 0xa7, 0x33, 0x54, 0xda, 0x3c,
            0x40, 0x3f, 0x03, 0xe4, 0xcb, 0x59, 0xa7, 0xe3, 0x66, 0xae, 0x42, 0x4f, 0xf3, 0x6a,
        ];
        if sum(&bytes[HEADER..MAP]) != TEACHER {
            return Err(bad("Engram tables differ from the 1214 teacher"));
        }
        let tokens: Box<[_]> = (MAP / 4..FOOTER / 4).map(word).collect();
        if tokens[PAD as usize] != word(5) {
            return Err(bad("wrong compressed Engram pad token"));
        }
        // New numbers must appear in order from zero. Old ones can be used again.
        let mut next = 0;
        for &token in &tokens {
            if token > next {
                return Err(bad("gap in the Engram token map"));
            }
            if token == next {
                next += 1;
            }
        }
        if next != COMPRESSED {
            return Err(bad("wrong size of the compressed Engram vocabulary"));
        }
        // The file has both layers' multipliers, then both sets of primes, then both sets of offsets.
        let (wide, _) = bytes[HEADER..PRIMES].as_chunks::<8>();
        let tables = std::array::from_fn(|layer| Table {
            multipliers: std::array::from_fn(|i| u64::from_le_bytes(wide[layer * 4 + i])),
            primes: std::array::from_fn(|i| word(PRIMES / 4 + layer * ROWS + i)),
            offsets: std::array::from_fn(|i| word(OFFSETS / 4 + layer * ROWS + i)),
        });
        Ok(Self { tables, tokens, digest: u64::from_le_bytes(std::array::from_fn(|i| digest[i])) })
    }

    /// The little-endian prefix compared at startup. `digest_u64`.
    pub fn digest(&self) -> u64 {
        self.digest
    }

    fn table(&self, layer: usize) -> Option<&Table> {
        ENGRAM_LAYERS.iter().position(|&n| n == layer).map(|i| &self.tables[i])
    }

    /// The sizes and order of the heads on disk must match the divisors used for lookup.
    pub fn primes(&self, layer: usize) -> Option<&[u32; ROWS]> {
        Some(&self.table(layer)?.primes)
    }

    /// `layer` is the number that `Store::fetch` sees (1 or 14). Eight rows each for the last two, three and four
    /// tokens, in that order. No rank or shard enters the calculation.
    pub fn row_ids(&self, layer: usize, four: Four) -> Option<[u64; ROWS]> {
        let table = self.table(layer)?;
        let mut products = [0; 4];
        for i in 0..4 {
            products[i] = u64::from(*self.tokens.get(four[i] as usize)?) * table.multipliers[i];
        }
        let mut rows = [0; ROWS];
        let mut rolling = products[0];
        for (group, &product) in products[1..].iter().enumerate() {
            rolling ^= product;
            for head in 0..HEADS {
                let i = group * HEADS + head;
                rows[i] = rolling % u64::from(table.primes[i]) + u64::from(table.offsets[i]);
            }
        }
        Some(rows)
    }
}
