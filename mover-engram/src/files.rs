//! The files: the constants of the hash (`ExactHash::load`), and each rank's part of the two tables
//! (`ExternalEngramStore::open` and `BalancedShardHeaderV2`).
//!
//! A file that isn't as it should be is refused, and the message says why. Nothing else is tried instead.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Error, Result};
use crate::rules::{HEADS, Keys, PAGE, Piece, RANKS, are_fine, are_names, held, laid, rows, size, split_rows};
use crate::sha256::Sha256;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// The layers that look rows up.
pub const LAYERS: [u32; 2] = [1, 14];
/// The rows of both tables: `kEngramTableSizeL1` and `kEngramTableSizeL14`.
pub const ROWS: [u64; 2] = [384_006_168, 384_016_682];
/// `kVocabSize`, `kEngramCompressedVocab` and `kEngramPadTokenId`.
pub const TOKENS: usize = 129_280;
const NAMES: u32 = 99_092;
const PAD: usize = 2;
/// Where the constants of both layers are in the file, then the names of the tokens, and then the checksum.
const KEYS: std::ops::Range<usize> = 32..480;
const SUM: usize = 480 + 4 * TOKENS;
const LENGTH: usize = SUM + 32;
/// The checksum of the released model's constants. Other ones would find other rows without anybody noticing.
const RELEASED: [u8; 32] = [
    0x0c, 0x54, 0x26, 0xa3, 0x03, 0x05, 0xe3, 0x9b, 0x18, 0xb2, 0x03, 0x24, 0x89, 0xa7, 0x33, 0x54, 0xda, 0x3c, 0x40,
    0x3f, 0x03, 0xe4, 0xcb, 0x59, 0xa7, 0xe3, 0x66, 0xae, 0x42, 0x4f, 0xf3, 0x6a,
];

fn sum(bytes: &[u8]) -> [u8; 32] {
    let mut sum = Sha256::default();
    sum.add(bytes);
    sum.end()
}

/// Numbers in a file, the lowest byte first.
fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

fn long(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

/// How tokens become rows.
pub struct Hash {
    names: Vec<u32>,
    keys: [Keys; 2],
    pub sum: [u8; 32],
}

impl Hash {
    pub fn open(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        // One byte more than there should be, to see whether the file is too long.
        let read = File::open(path).and_then(|file| file.take(LENGTH as u64 + 1).read_to_end(&mut bytes));
        read.during(path.display())?;
        Self::of(&bytes).during(path.display())
    }

    fn of(bytes: &[u8]) -> Result<Self> {
        check!(bytes.len() == LENGTH, "the file of the Engram's hash doesn't have {LENGTH} bytes");
        check!(&bytes[..8] == b"DS41EGH1" && word(bytes, 8) == 1, "this isn't the Engram's hash in version 1");
        let has = [word(bytes, 12), word(bytes, 16), word(bytes, 24), word(bytes, 28)];
        check!(
            has == [TOKENS as u32, NAMES, LAYERS[0], LAYERS[1]],
            "tokens, names and layers of another model: {has:?}"
        );
        let own = sum(&bytes[..SUM]);
        check!(own == bytes[SUM..], "the checksum is wrong");
        check!(sum(&bytes[KEYS]) == RELEASED, "the constants aren't those of the released model");
        let names: Vec<u32> = (0..TOKENS).map(|token| word(bytes, KEYS.end + 4 * token)).collect();
        check!(word(bytes, 20) == names[PAD], "the name of the token before the first one is wrong");
        check!(are_names(&names, NAMES), "the names of the tokens aren't given in turn");
        let keys = [0, 1].map(|late| {
            let heads = |from: usize| std::array::from_fn(|head| word(bytes, from + 4 * (HEADS * late + head)));
            let factors = std::array::from_fn(|i| long(bytes, KEYS.start + 8 * (4 * late + i)));
            Keys { factors, sizes: heads(KEYS.start + 64), starts: heads(KEYS.start + 64 + 8 * HEADS) }
        });
        check!(keys.iter().zip(ROWS).all(|(keys, rows)| are_fine(keys, rows)), "the heads don't share out the tables");
        Ok(Self { names, keys, sum: own })
    }

    /// The rows that a layer looks up for a token and the three before it, the nearest first.
    pub fn rows(&self, late: bool, four: &[u32; 4]) -> Result<[u64; HEADS]> {
        let found = rows(&self.keys[usize::from(late)], &self.names, four);
        found.ok_or_else(|| Error(format!("the Engram knows no token of {four:?}")))
    }

    pub fn keys(&self, late: bool) -> &Keys {
        &self.keys[usize::from(late)]
    }
}

/// A rank's part of a table, and who has the others.
pub struct Table {
    pub path: PathBuf,
    /// Where the rows start in the file.
    pub start: u64,
    pub pieces: Vec<Piece>,
    /// Two files with the same mark have the same rows. All zero if there is nothing but zeros at the places that it is
    /// about.
    pub mark: [u8; 32],
}

/// The pages that make the mark of a file: so many of them, so far from each other.
const MARKED: u64 = 16;
const BETWEEN: u64 = 1536 << 20;

/// The name of a rank's file for a layer.
pub fn name(late: bool, rank: u32) -> String {
    format!("engram_L{}_rank{rank}.bin", LAYERS[usize::from(late)])
}

/// A header: its bytes up to the checksum, and that.
const HEADER: usize = 656;

/// `fnv1a_64_bytes`
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |sum, &byte| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3))
}

impl Table {
    pub fn open(folder: &Path, late: bool, me: u32, keys: &Keys) -> Result<Self> {
        Self::open_for_world(folder, late, me, RANKS, keys)
    }

    /// Opens rank `me`'s Engram table shard for `ranks` (`1..=4`), supporting both `DS41ENG2`
    /// balanced-shard headers (validating `world_size == ranks`) and headerless contiguous shards.
    pub fn open_for_world(folder: &Path, late: bool, me: u32, ranks: u32, keys: &Keys) -> Result<Self> {
        check!((1..=RANKS).contains(&ranks) && me < ranks, "invalid Engram rank {me} for {ranks} ranks");
        let path = folder.join(name(late, me));
        let mut page = [0; PAGE as usize];
        let file = File::open(&path).during(path.display())?;
        let len = file.metadata().during(path.display())?.len();
        file.read_exact_at(&mut page, 0).during(path.display())?;
        let found = if &page[..8] == b"DS41ENG2" {
            Self::by_header(&page, late, me, ranks, keys).map(|pieces| (PAGE, pieces))
        } else {
            let pieces = laid((0..ranks).zip(split_rows(ROWS[usize::from(late)], ranks)));
            pieces.map(|pieces| (0, pieces)).ok_or_else(|| Error("too many rows".into()))
        };
        let (start, pieces) = found.during(path.display())?;
        let needs = size(start, held(&pieces, me));
        check!(len >= needs, "{}: the file has {len} bytes, and its rows need {needs}", path.display());
        let mark = Self::mark(&file, start, needs).during(path.display())?;
        Ok(Self { path, start, pieces, mark })
    }

    fn mark(file: &File, start: u64, end: u64) -> std::io::Result<[u8; 32]> {
        let (mut sum, mut page, mut has_any) = (Sha256::default(), [0; PAGE as usize], false);
        for at in (0..MARKED).map(|i| start + i * BETWEEN).take_while(|at| at + PAGE <= end) {
            file.read_exact_at(&mut page, at)?;
            has_any |= page != [0; PAGE as usize];
            sum.add(&page);
        }
        Ok(if has_any { sum.end() } else { [0; 32] })
    }

    /// Which rank has which heads: `decode_balanced_shard_header_v2` and `validate_balanced_shard_header_v2`. The
    /// heads also have to be those of the hash, which the original doesn't look at.
    fn by_header(page: &[u8], late: bool, me: u32, ranks: u32, keys: &Keys) -> Result<Vec<Piece>> {
        check!(long(page, HEADER) == fnv(&page[..HEADER]), "the header's checksum is wrong");
        let has = [8, 16, 20, 24, 28].map(|at| word(page, at));
        let needs = [2, LAYERS[usize::from(late)], me, ranks, HEADS as u32];
        check!(has == needs, "version, layer, rank, ranks and heads are {has:?} instead of {needs:?}");
        check!(long(page, 48) == PAGE, "the rows start at {} instead of {PAGE}", long(page, 48));
        let owners: Vec<u32> = page[56..56 + HEADS].iter().map(|&owner| owner.into()).collect();
        check!(owners.iter().all(|&owner| owner < ranks), "a head belongs to none of the {ranks} ranks: {owners:?}");
        let sizes = (0..HEADS).map(|head| long(page, 272 + 8 * head));
        let pieces = laid(owners.into_iter().zip(sizes)).ok_or_else(|| Error("too many rows".into()))?;
        for (head, piece) in pieces.iter().enumerate() {
            let (start, rows) = (u64::from(keys.starts[head]), u64::from(keys.sizes[head]));
            check!(
                long(page, 80 + 8 * head) == start && piece.from == start && piece.rows == rows,
                "head {head} has other rows than the hash finds"
            );
            let before = if piece.owner == me { piece.before } else { u64::MAX };
            check!(long(page, 464 + 8 * head) == before, "head {head} is at another place in the file");
        }
        let (all, own) = (ROWS[usize::from(late)], held(&pieces, me));
        check!(long(page, 32) == all && long(page, 40) == own && own > 0, "the header counts other rows");
        Ok(pieces)
    }

    /// What all ranks have to see in the same way.
    pub fn sum(&self) -> [u8; 32] {
        let mut sum = Sha256::default();
        sum.add(&self.start.to_le_bytes());
        for piece in &self.pieces {
            sum.add(&piece.owner.to_le_bytes());
            sum.add(&piece.rows.to_le_bytes());
        }
        sum.end()
    }
}
