//! Weights whose products are known. All numbers are small whole ones or powers of two, so a sum of them is exact in
//! any order, and codes of 8 bits have them without rounding.
//!
//! A row is known by its token, one of `TOKENS`. It has the numbers 1 and -1, and goes through all layers without a
//! change, since all sums over the ranks are 0 here. The matrices have a few numbers in each row. Those of all layers
//! are the same ones, and the file has them once.
//!
//! If the ranks share the rows, each works out all of attention for its own ones, or puts together what the four have
//! made. That is 0 too: the quarters of `join` are the same but for `JOIN`, and those of `out` but for `OUT`. In such a
//! pass a rank also gets the keys of the others' rows, and here these are its own ones, turned by its own positions. So
//! the weights for these passes read nothing of what is turned. For all others, whatever isn't turned back shows.

use mover::check;
use mover::error::{During, Result};
use mover::model::{
    CHOOSERS, DRAFT_EXPERTS, DRAFT_LAYERS, ENGRAM_LAYERS, EXPERTS, HEAD_ROWS, HEAD_WIDTH, HEADS, HIDDEN, INNER, LAYERS,
    QUERY, RANKS, SCALED, SOURCES, VOCABULARY,
};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The tokens that have rows. Each has six experts of its own.
pub const TOKENS: usize = EXPERTS / CHOSEN;
const CHOSEN: usize = 6;
/// So many different experts there are. The others have the same weights.
const KINDS: usize = 8;
/// The weights of a row's six experts add up to 1.5: `router.rs`.
const SHARE: f32 = 0.25;
/// The numbers in the first columns of all rows are 1, and `GATE` there opens the gates of all experts. They let
/// through 10 times a number, and never more: `gated` in `kernels/moe/src/experts.rs`.
const OPEN: usize = SCALED;
const GATE: f32 = 32.0;
const OPENED: f32 = 10.0;
const ASKED: f32 = 4096.0;
/// The outputs of this rank's heads that a quarter of the last matrix reads.
const JOINED: usize = 8192;
const READ: usize = JOINED / RANKS;
/// What each quarter of `join` is multiplied with, as a power of two, and each one of `out`. If a rank does all heads,
/// the four add up to 0: 1 - 1 + 2 - 2. So they do if it gets four times what it has made itself. But a rank that takes
/// another one's quarter in a decode pass makes other numbers.
const JOIN: [i32; RANKS] = [0, 0, 1, 1];
const OUT: [f32; RANKS] = [1.0, -1.0, 1.0, -1.0];
/// The numbers of a key from here on are turned by its position.
const TURNED: usize = HEAD_WIDTH - 64;
/// Eight heads share a matrix on the way back to a row.
const TOGETHER: usize = 8;
const IN_A_GROUP: usize = TOGETHER * HEAD_WIDTH;

/// A number that looks random, below `below`.
fn some(of: &str, a: usize, b: usize, below: usize) -> usize {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for byte in of.bytes().chain(a.to_le_bytes()).chain(b.to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3);
    }
    hash ^= hash >> 29;
    (hash.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 33) as usize % below
}

fn sign(of: &str, a: usize, b: usize) -> f32 {
    if some(of, a, b, 2) == 0 { 1.0 } else { -1.0 }
}

/// The row of a token.
pub fn row(token: usize) -> Vec<f32> {
    (0..HIDDEN).map(|column| if column < OPEN { 1.0 } else { sign("row", token, column) }).collect()
}

/// A matrix with a few numbers in each row: the column and the number.
struct Sparse {
    columns: usize,
    rows: Vec<Vec<(usize, f32)>>,
    /// The power of two that a row's codes are multiplied with.
    powers: Vec<i32>,
}

impl Sparse {
    /// `count` numbers, 1 or -1, in each row, times a power of two. Their columns are in different parts of the `wide`
    /// columns that start at `from(row)`.
    fn new(
        name: &str, rows: usize, columns: usize, count: usize, from: impl Fn(usize) -> usize, wide: usize,
        power: impl Fn(usize) -> i32,
    ) -> Self {
        let part = wide / count;
        let value = |row: usize, n: usize| {
            let column = from(row) + n * part + some(name, row, n, part);
            (column, sign(name, row, column) * (power(row) as f32).exp2())
        };
        let of = |row| (0..count).map(|n| value(row, n)).collect();
        Self { columns, rows: (0..rows).map(of).collect(), powers: (0..rows).map(power).collect() }
    }

    /// The same without the columns that have the turned numbers of a head. It takes others instead.
    fn without_turned(mut self) -> Self {
        for row in &mut self.rows {
            for at in 0..row.len() {
                while row[at].0 % HEAD_WIDTH >= TURNED || row[..at].iter().any(|its| its.0 == row[at].0) {
                    row[at].0 -= HEAD_WIDTH - TURNED;
                }
            }
        }
        self
    }

    /// Four times the same rows, times a power of two each.
    fn four_high(self, powers: [i32; RANKS]) -> Self {
        let times = |by: i32| move |&(column, value): &(usize, f32)| (column, value * (by as f32).exp2());
        let four = |by: i32| self.rows.iter().map(move |row| row.iter().map(times(by)).collect());
        let rows = powers.into_iter().flat_map(four).collect();
        let powers = powers.into_iter().flat_map(|by| self.powers.iter().map(move |power| power + by)).collect();
        Self { columns: self.columns, rows, powers }
    }

    /// Four times the same columns, times 1 or -1 each.
    fn four_wide(self, signs: [f32; RANKS]) -> Self {
        let columns = self.columns;
        let four = |row: &Vec<(usize, f32)>| {
            let part = |(at, sign): (usize, f32)| {
                row.iter().map(move |&(column, value)| (at * columns + column, sign * value))
            };
            signs.into_iter().enumerate().flat_map(part).collect()
        };
        Self { columns: RANKS * columns, rows: self.rows.iter().map(four).collect(), powers: self.powers.clone() }
    }

    /// Row by row the same number, a power of two, in the column that `at` names.
    fn one(rows: usize, columns: usize, value: f32, at: impl Fn(usize) -> usize) -> Self {
        let power = value.log2() as i32;
        Self { columns, rows: (0..rows).map(|row| vec![(at(row), value)]).collect(), powers: vec![power; rows] }
    }

    fn times(&self, x: &[f32]) -> Vec<f32> {
        self.rows.iter().map(|row| row.iter().map(|&(column, value)| value * x[column]).sum()).collect()
    }

    /// In fp8 with a scale for 32 x 32 of it. Rows that share a scale have the same power.
    fn fp8(&self) -> (Vec<u8>, Vec<u8>) {
        let (mut codes, mut scales) = (vec![0; self.rows.len() * self.columns], Vec::new());
        for (at, (row, power)) in self.rows.iter().zip(&self.powers).enumerate() {
            for &(column, value) in row {
                codes[at * self.columns + column] = if value < 0.0 { 0xB8 } else { 0x38 };
            }
            if at.is_multiple_of(SCALED) {
                scales.extend(coded(at / SCALED, self.columns / SCALED, *power));
            }
        }
        (codes, scales)
    }

    /// In fp4 with a scale for 32 numbers of each row.
    fn fp4(&self) -> (Vec<u8>, Vec<u8>) {
        let (mut codes, mut scales) = (vec![0; self.rows.len() * self.columns / 2], Vec::new());
        for (at, (row, power)) in self.rows.iter().zip(&self.powers).enumerate() {
            for &(column, value) in row {
                let code = if value < 0.0 { 0b1010 } else { 0b0010 };
                codes[(at * self.columns + column) / 2] |= code << (column % 2 * 4);
            }
            scales.extend(coded(at, self.columns / SCALED, *power));
        }
        (codes, scales)
    }
}

/// Equal scales in one of the three ways in which a pack has them.
fn coded(row: usize, count: usize, power: i32) -> Vec<u8> {
    let scale = (127 + power) as u8;
    match row % 3 {
        0 => [vec![0], vec![scale; count]].concat(),
        // One bit for each, or two, that are added to the least one.
        bits => [vec![bits as u8, scale], vec![0; (count * bits).div_ceil(8)]].concat(),
    }
}

fn halves(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The three matrices of an expert, or of the shared one.
struct Expert {
    w1: Sparse,
    w3: Sparse,
    w2: Sparse,
}

impl Expert {
    /// `power` is for the scales of the last matrix, and `step` says how many rows share one.
    fn new(name: &str, step: usize) -> Self {
        let power = |row: usize| (row / step % 3) as i32 - 1;
        Self {
            w1: Sparse::one(INNER, HIDDEN, GATE, |row| row % OPEN),
            w3: Sparse::new(&format!("{name}.w3"), INNER, HIDDEN, 3, |_| OPEN, HIDDEN - OPEN, |_| 0),
            w2: Sparse::new(&format!("{name}.w2"), HIDDEN, INNER, 3, |_| 0, INNER, power),
        }
    }

    fn times(&self, x: &[f32]) -> Vec<f32> {
        let inner: Vec<f32> = self.w3.times(x).into_iter().map(|value| OPENED * value).collect();
        self.w2.times(&inner)
    }
}

/// Where the queries have number `at` of the keys. Each rank makes a quarter of both.
fn asked(at: usize) -> usize {
    let own = HEAD_WIDTH / RANKS;
    at / own * (QUERY / RANKS) + at % own
}

/// All matrices that count here. A head asks for its own row's key, `ASKED` times. Keys are turned by their positions,
/// so those of the other rows fit so much less that nothing is left of them, although the rows are of the same token.
pub struct Made {
    pub rank: usize,
    /// A quarter of its rows starts with a quarter of the rows of `keys`.
    queries: Sparse,
    /// Makes the keys of all heads the queries too.
    heads: Sparse,
    keys: Sparse,
    join: Sparse,
    out: Sparse,
    shared: Expert,
    experts: Vec<Expert>,
}

impl Made {
    /// For passes whose rows the ranks share, or for all others.
    pub fn new(rank: usize, shared: bool) -> Self {
        // One number, so that all are 1 or -1 and the norm leaves them.
        let keys = Sparse::new("keys", HEAD_WIDTH, HIDDEN, 1, |_| 0, HIDDEN, |_| 0);
        let mut queries = Sparse::new("queries", QUERY, HIDDEN, 3, |_| 0, HIDDEN, |_| 0);
        for (at, row) in keys.rows.iter().enumerate() {
            queries.rows[asked(at)].clone_from(row);
        }
        let join = Sparse::new("join", READ, IN_A_GROUP, 3, |_| 0, IN_A_GROUP, |_| 0);
        let join = if shared { join.without_turned() } else { join };
        Self {
            rank,
            queries,
            heads: Sparse::one(HEADS * HEAD_WIDTH, QUERY, ASKED, |row| asked(row % HEAD_WIDTH)),
            keys,
            join: join.four_high(JOIN),
            // Three numbers for what each rank reads of it.
            out: Sparse::new("out", HIDDEN, READ, 3, |_| 0, READ, |row| (row / SCALED % 3) as i32 - 1).four_wide(OUT),
            shared: Expert::new("shared", SCALED),
            experts: (0..KINDS).map(|kind| Expert::new(&format!("expert {kind}"), 1)).collect(),
        }
    }

    /// This rank's quarter of the queries of a token's row, before their norm, and that of the keys.
    pub fn asks(&self, token: usize) -> (Vec<f32>, Vec<f32>) {
        let x = row(token);
        let own = |all: Vec<f32>| all[self.rank * all.len() / RANKS..(self.rank + 1) * all.len() / RANKS].to_vec();
        (own(self.queries.times(&x)), own(self.keys.times(&x)))
    }

    /// What this rank's heads make of a row, if all rows in its window are of the same token. In a decode pass the
    /// queries and the keys come from all ranks, and here all send what this one does (`gathered`).
    pub fn attended(&self, token: usize, gathered: bool) -> Vec<f32> {
        let keys = if gathered { self.asks(token).1.repeat(RANKS) } else { self.keys.times(&row(token)) };
        // Each head gets the key of its row, since that is the value too.
        let heads = keys.repeat(TOGETHER);
        let own = self.rank * JOINED / RANKS..(self.rank + 1) * JOINED / RANKS;
        let joined = self.join.times(&heads);
        let joined: Vec<f32> =
            joined.into_iter().enumerate().map(|(at, y)| if own.contains(&at) { y } else { 0.0 }).collect();
        self.out.times(&joined)
    }

    /// What this rank's experts make of a row.
    pub fn made(&self, token: usize) -> Vec<f32> {
        let x = row(token);
        let mut sum = self.shared.times(&x);
        for expert in token * CHOSEN..(token + 1) * CHOSEN {
            let part = self.experts[expert % KINDS].times(&x);
            sum.iter_mut().zip(part).for_each(|(sum, value)| *sum += SHARE * value);
        }
        sum
    }

    /// Writes the weights as a pack: `mover/src/pack.rs` reads it.
    pub fn write(&self, path: &Path) -> Result<()> {
        let file = File::create(path).during(path.display())?;
        let mut to = Packer { file, places: HashMap::new(), next: 0, table: Vec::new() };
        self.add_all(&mut to)?;
        to.finish(self.rank).during(path.display())
    }

    fn add_all(&self, to: &mut Packer) -> Result<()> {
        let embed: Vec<f32> = (0..TOKENS).flat_map(row).collect();
        to.add("embed.weight", BF16, &[VOCABULARY, HIDDEN], "embed", || halves(&embed))?;
        to.ones("norm.weight", &[HIDDEN])?;
        to.zeros("head.weight", BF16, &[HEAD_ROWS, HIDDEN])?;
        for layer in 0..LAYERS {
            let name = format!("layers.{layer}.");
            self.add_layer(to, &name, EXPERTS)?;
            to.zeros(&format!("{name}ffn.gate.bias_vl"), F32, &[EXPERTS])?;
            let at = |part: &str| format!("{name}attn.{part}");
            if SOURCES.contains(&layer) {
                // Compressed keys are zeros, and lose against a row's own key.
                to.zeros(&at("compressor.wkv.weight"), BF16, &[HEAD_WIDTH, HIDDEN])?;
                to.ones(&at("compressor.norm.weight"), &[HEAD_WIDTH])?;
                to.zeros(&at("indexer.wk.weight"), BF16, &[128, HEAD_WIDTH])?;
                to.ones(&at("indexer.k_norm.weight"), &[128])?;
                if mover::model::halves(layer) {
                    to.zeros(&at("compressor.wgate.weight"), BF16, &[1, HIDDEN])?;
                }
            }
            if CHOOSERS.contains(&layer) {
                to.empty_fp8(&at("indexer.wq_b"), 4096, QUERY)?;
                to.zeros(&at("indexer.weights_proj.weight"), BF16, &[32, HIDDEN])?;
            }
            if ENGRAM_LAYERS.contains(&layer) {
                to.zeros(&format!("{name}engram.q_weight"), BF16, &[4, HIDDEN])?;
                to.zeros(&format!("{name}engram.k_weight"), BF16, &[4, HIDDEN])?;
                to.empty_fp8(&format!("{name}engram.wkv"), 25600, 6144)?;
            }
        }
        to.empty_fp8("mtp.0.main_proj", HIDDEN, 3 * HIDDEN)?;
        to.ones("mtp.0.main_norm.weight", &[HIDDEN])?;
        for layer in 0..DRAFT_LAYERS {
            self.add_layer(to, &format!("mtp.{layer}."), DRAFT_EXPERTS)?;
        }
        to.ones("mtp.2.norm.weight", &[HIDDEN])?;
        to.zeros("mtp.2.markov_head.embed.weight", BF16, &[VOCABULARY, 256])?;
        to.zeros("mtp.2.markov_head.head.weight", BF16, &[VOCABULARY, 256])?;
        to.zeros("mtp.2.confidence_head.proj.weight", BF16, &[1, HIDDEN + 256])
    }

    fn add_layer(&self, to: &mut Packer, name: &str, experts: usize) -> Result<()> {
        for part in ["attn", "ffn"] {
            to.zeros(&format!("{name}hc_{part}_fn"), F32, &[24, 4 * HIDDEN])?;
            to.zeros(&format!("{name}hc_{part}_scale"), F32, &[3])?;
            to.zeros(&format!("{name}hc_{part}_base"), F32, &[24])?;
            to.ones(&format!("{name}{part}_norm.weight"), &[HIDDEN])?;
        }
        let at = |part: &str| format!("{name}attn.{part}");
        to.fp8(&at("wq_a"), "queries", &self.queries)?;
        to.ones(&at("q_norm.weight"), &[QUERY])?;
        to.fp8(&at("wq_b"), "heads", &self.heads)?;
        to.fp8(&at("wkv"), "keys", &self.keys)?;
        to.ones(&at("kv_norm.weight"), &[HEAD_WIDTH])?;
        // So little that a head reads nothing but its rows.
        to.add(&at("attn_sink"), F32, &[HEADS], "sink", || floats(&[-100.0; HEADS]))?;
        to.fp8(&at("wo_a"), "join", &self.join)?;
        to.fp8(&at("wo_b"), "out", &self.out)?;
        let at = |part: &str| format!("{name}ffn.{part}");
        // An expert's score is 80 for its token, and about 0 for others.
        let gate = || {
            let rows = (0..experts).map(|expert| row(expert / CHOSEN));
            halves(&rows.flat_map(|row| row.into_iter().map(|value| value / 64.0)).collect::<Vec<_>>())
        };
        to.add(&at("gate.weight"), BF16, &[experts, HIDDEN], &format!("gate of {experts}"), gate)?;
        to.zeros(&at("gate.bias"), F32, &[experts])?;
        for (part, matrix) in [("w1", &self.shared.w1), ("w3", &self.shared.w3), ("w2", &self.shared.w2)] {
            to.fp8(&at(&format!("shared_experts.{part}")), &format!("shared {part}"), matrix)?;
        }
        for expert in 0..experts {
            let (kind, own) = (expert % KINDS, &self.experts[expert % KINDS]);
            for (part, matrix) in [("w1", &own.w1), ("w3", &own.w3), ("w2", &own.w2)] {
                to.fp4(&at(&format!("experts.{expert}.{part}")), &format!("expert {kind} {part}"), matrix)?;
            }
        }
        Ok(())
    }
}

/// The kinds of tensors, as a pack has them.
const F32: u32 = 0;
const BF16: u32 = 1;
const FP8: u32 = 2;
const FP4: u32 = 4;
const CODED: u32 = 5;

/// Where the first tensor begins, and what each of them starts at a multiple of.
const START: u64 = 32 << 20;
const APART: u64 = 256;
const ENTRY: usize = 232;

/// Writes a pack. Tensors with the same bytes lie at the same place, and zeros are holes in the file.
struct Packer {
    file: File,
    /// Where some bytes are, by their name, and how many.
    places: HashMap<String, (u64, u64)>,
    next: u64,
    table: Vec<u8>,
}

impl Packer {
    /// A tensor whose bytes are those of `what`, which are made once. They may be fewer than it has: the rest is 0.
    fn add(
        &mut self, name: &str, kind: u32, shape: &[usize], what: &str, make: impl FnOnce() -> Vec<u8>,
    ) -> Result<()> {
        let len = shape.iter().product::<usize>() as u64 * [4, 2, 1, 1, 1, 1][kind as usize];
        self.add_coded(name, kind, shape, len, None, what, make)
    }

    /// `stored` is how many bytes there are, or as many as `make` gives.
    #[allow(clippy::too_many_arguments)]
    fn add_coded(
        &mut self, name: &str, kind: u32, shape: &[usize], len: u64, stored: Option<u64>, what: &str,
        make: impl FnOnce() -> Vec<u8>,
    ) -> Result<()> {
        let (at, bytes) = match self.places.get(what) {
            Some(&place) => place,
            None => {
                let (at, bytes) = (self.next, make());
                self.file.write_all_at(&bytes, START + at).during(format_args!("write `{name}`"))?;
                let bytes = if kind == CODED { stored.unwrap_or(bytes.len() as u64) } else { len };
                self.next = (at + bytes).next_multiple_of(APART);
                self.places.insert(what.into(), (at, bytes));
                (at, bytes)
            }
        };
        check!(kind == CODED || len == bytes, "`{name}` has {len} bytes, and `{what}` {bytes}");
        let mut entry = [0; ENTRY];
        check!(name.len() < 128 && shape.len() <= 4, "`{name}` doesn't fit");
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[128..132].copy_from_slice(&kind.to_le_bytes());
        entry[136..140].copy_from_slice(&(shape.len() as u32).to_le_bytes());
        for (at, size) in shape.iter().enumerate() {
            entry[144 + 8 * at..][..8].copy_from_slice(&(*size as u64).to_le_bytes());
        }
        for (field, value) in [START + at, bytes, len].into_iter().enumerate() {
            entry[176 + 8 * field..][..8].copy_from_slice(&value.to_le_bytes());
        }
        self.table.extend(entry);
        Ok(())
    }

    /// Zeros. There is one place for all of them, or for those of the same size at least.
    fn zeros(&mut self, name: &str, kind: u32, shape: &[usize]) -> Result<()> {
        let what = format!("zeros {kind} {}", shape.iter().product::<usize>());
        self.add(name, kind, shape, &what, Vec::new)
    }

    fn ones(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        let count = shape.iter().product();
        self.add(name, BF16, shape, &format!("ones {count}"), || halves(&vec![1.0; count]))
    }

    fn fp8(&mut self, name: &str, what: &str, matrix: &Sparse) -> Result<()> {
        let shape = [matrix.rows.len(), matrix.columns];
        self.add(&format!("{name}.weight"), FP8, &shape, &format!("{what} in fp8"), || matrix.fp8().0)?;
        self.scales(name, [shape[0] / SCALED, shape[1] / SCALED], &format!("{what} scales"), || matrix.fp8().1)
    }

    fn empty_fp8(&mut self, name: &str, rows: usize, columns: usize) -> Result<()> {
        self.zeros(&format!("{name}.weight"), FP8, &[rows, columns])?;
        let (rows, columns) = (rows / SCALED, columns / SCALED);
        let ones = || (0..rows).flat_map(|row| coded(row, columns, 0)).collect();
        self.scales(name, [rows, columns], &format!("scales {rows} x {columns}"), ones)
    }

    fn fp4(&mut self, name: &str, what: &str, matrix: &Sparse) -> Result<()> {
        let shape = [matrix.rows.len(), matrix.columns];
        let halved = [shape[0], shape[1] / 2];
        self.add(&format!("{name}.weight"), FP4, &halved, &format!("{what} in fp4"), || matrix.fp4().0)?;
        self.scales(name, [shape[0], shape[1] / SCALED], &format!("{what} scales"), || matrix.fp4().1)
    }

    fn scales(&mut self, name: &str, shape: [usize; 2], what: &str, make: impl FnOnce() -> Vec<u8>) -> Result<()> {
        let len = (shape[0] * shape[1]) as u64;
        self.add_coded(&format!("{name}.scale"), CODED, &shape, len, None, what, make)
    }

    fn finish(self, rank: usize) -> Result<()> {
        let end = START + self.next.next_multiple_of(65536);
        check!(112 + self.table.len() as u64 <= START, "the table has {} bytes", self.table.len());
        let mut front = b"DS41PACK".to_vec();
        for word in [1, rank as u32, RANKS as u32, 1] {
            front.extend(word.to_le_bytes());
        }
        for word in [(self.table.len() / ENTRY) as u64, 112, START, end] {
            front.extend(word.to_le_bytes());
        }
        front.resize(112, 0);
        front.extend(&self.table);
        self.file.write_all_at(&front, 0).during("write the table")?;
        Ok(self.file.set_len(end).during("make it long enough")?)
    }
}
