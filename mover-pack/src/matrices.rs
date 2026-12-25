//! The matrices that the mover packs when it starts, and what each of them needs to fit.
//!
//! `Packed` itself refuses a matrix that hardly gets smaller. Kernels for few rows have a place in shared memory for
//! the extra exponents of eight rows, and for some matrices the mover refuses to start if that is too small. ds41-fast
//! goes on with the matrix as it was.

use crate::device::{Device, Stream};
use crate::error::Result;
use crate::kernels::{Kernels, On};
use crate::model::{EXPERTS, INNER, QUERY, SCALED};
use crate::packed::Packed;
use crate::weights::{Fp8, Weights};
use std::ops::Range;

/// The lines of the mover that this file repeats.
macro_rules! as_in {
    ($file:literal: $($line:literal)+) => {
        $(const _: () = if !holds(include_str!(concat!("../../mover/src/", $file)), $line) {
            panic!("{}", concat!("mover/src/", $file, " has changed, and this file has to follow: ", $line));
        };)+
    };
}

/// Whether a text has a line, or a part of one.
#[allow(long_running_const_eval)]
const fn holds(text: &str, line: &str) -> bool {
    let (text, line, mut at) = (text.as_bytes(), line.as_bytes(), 0);
    while at + line.len() <= text.len() {
        let mut same = 0;
        while same < line.len() && text[at + same] == line[same] {
            same += 1;
        }
        if same == line.len() {
            return true;
        }
        at += 1;
    }
    false
}

as_in!("long/experts.rs": "pub const PIPED: usize = 14336;");
as_in!("layers/attention.rs": "const JOINED: usize = 8192;");
as_in!("layers/attention/few.rs":
    "const PART: usize = JOINED / RANKS;"
    "let which = weights.rank * PART..(weights.rank + 1) * PART;"
    r#"Packed::new(device, on, &format!("{name}.indexer.wq_b"), &chooser.queries, QUERY)"#
    "index::fits(queries)?;"
    r#"let out = Packed::of_columns(device, on, &format!("{name}.wo_b"), out, JOINED, which.clone())?;"#);
as_in!("layers/attention/index.rs":
    "const TIDE_ROOMS: [usize; 4] = [264, 456, 648, 1288];"
    "check!(packed.most + 8 <= TIDE_ROOMS[3],");
as_in!("layers/experts/few.rs":
    "const TIDE_ROOMS: [usize; 3] = [232, 328, 584];"
    r#"shared: Packed::new(device, on, &format!("{name}.shared_experts.w2"), &forward.shared.w2, INNER)?,"#
    "check!(most + 8 <= TIDE_ROOMS[2],");
as_in!("drafter/products.rs":
    "pub const QUERY: usize = 1280;"
    "pub const OWN_HEADS: usize = 8192;"
    "pub const JOINED: usize = 8192;"
    "pub const OWN_JOINED: usize = 2048;"
    "pub const GROUPS: usize = 2;"
    "pub const GROUP: usize = OWN_HEADS / GROUPS;"
    "const TIDE_ROOMS: [usize; 4] = [264, 456, 648, 1288];"
    "const CODES_ROOMS: [usize; 3] = [648, 1288, 1608];"
    "let up = own_rows(&attention.up, rank * OWN_HEADS..(rank + 1) * OWN_HEADS, QUERY)?;"
    "let join = own_rows(&attention.join, rank * OWN_JOINED..(rank + 1) * OWN_JOINED, GROUP)?;"
    "let own = rank * OWN_JOINED..(rank + 1) * OWN_JOINED;"
    r#"up: Packed::new(device, on, &of("attn.wq_b"), &up, QUERY)?,"#
    r#"join: Packed::new(device, on, &of("attn.wo_a"), &join, GROUP)?,"#
    r#"out: Packed::of_columns(device, on, &of("attn.wo_b"), &attention.out, JOINED, own)?,"#
    r#"shared: Packed::new(device, on, &of("ffn.shared_experts.w2"), &layer.forward.shared.w2, INNER)?,"#
    "check!(packs.up.most + 8 <= TIDE_ROOMS[3],"
    "check!(packs.join.most + 8 <= CODES_ROOMS[2],"
    "let scales = rows.start / SCALED * columns / SCALED..rows.end / SCALED * columns / SCALED;"
    "let weight = of.weight.part(of.weight.name(), rows.start * columns..rows.end * columns)?;");

const JOINED: usize = 8192;
const OWN_HEADS: usize = 8192;
const OWN_JOINED: usize = 2048;
const GROUP: usize = OWN_HEADS / 2;

/// The most words of extra exponents that eight rows may have: the largest place for them, without the eight words that
/// the kernels leave free. Only this matrix has a limit. The other places are large enough for any matrix, since a word
/// has eight exponents, and so eight rows can't need more words than a row has numbers.
const DRAFT_JOIN: usize = 1608 - 8;
const _: () = assert!(QUERY + 8 <= 1288 && INNER + 8 <= 584 && GROUP > DRAFT_JOIN);

/// How a matrix does.
pub struct Judged {
    pub name: String,
    /// Its bytes, and those that it has when it is packed.
    pub before: usize,
    pub after: usize,
    /// The most words of extra exponents that eight of its rows have, and how many there may be. Without a limit the
    /// kernels go around in the place that they have.
    pub most: usize,
    pub limit: Option<usize>,
    /// Why the mover wouldn't start.
    pub wrong: Option<String>,
}

/// Counts what packing would give without packing, so that there are numbers for a matrix that is refused as well.
/// `z2b`: three exponents of the matrix have codes, and the others take a word for each eight in each quarter of a tile.
fn count(numbers: &[u8], columns: usize) -> (usize, usize) {
    let exponent = |number: u8| (number >> 3 & 15) as usize;
    let mut often = [0usize; 16];
    numbers.iter().for_each(|&number| often[exponent(number)] += 1);
    let mut order: [usize; 16] = std::array::from_fn(|exponent| exponent);
    order.sort_by_key(|&exponent| (usize::MAX - often[exponent], exponent));
    let is_extra: [bool; 16] = std::array::from_fn(|exponent| !order[..3].contains(&exponent));
    let pairs = columns / 128;
    let ends: [usize; 4] = std::array::from_fn(|at| if at == 3 { columns } else { pairs * (at + 1) / 4 * 128 });
    let (mut most, mut all) = (0, 0);
    for tile in numbers.chunks(8 * columns) {
        let mut extra = [0usize; 4];
        for row in tile.chunks(columns) {
            let mut from = 0;
            for (extra, end) in extra.iter_mut().zip(ends) {
                *extra += row[from..end].iter().filter(|&&number| is_extra[exponent(number)]).count();
                from = end;
            }
        }
        let words = extra.iter().map(|extra| extra.div_ceil(8)).sum::<usize>();
        (most, all) = (most.max(words), all + words);
    }
    let whole = |bytes: usize| bytes.next_multiple_of(256);
    let (tiles, scales) = (numbers.len() / columns / 8, numbers.len() / 1024);
    (256 + whole(numbers.len() / 4 * 3) + whole(4 * (4 * tiles + 1)) + whole(scales) + whole(4 * all), most)
}

struct Judge<'a> {
    device: &'a Device,
    kernels: &'a Kernels,
    all: Vec<Judged>,
}

impl Judge<'_> {
    /// Packs a matrix as the mover does. `columns` are those of the whole matrix, and `own` those that are packed.
    fn add(
        &mut self, name: String, matrix: &Fp8, columns: usize, own: Range<usize>, limit: Option<usize>,
    ) -> Result<()> {
        let device = self.device;
        let numbers = device.get_now(&matrix.weight, ..)?;
        let numbers: Vec<u8> = numbers.chunks(columns).flat_map(|row| &row[own.clone()]).copied().collect();
        let (after, most) = count(&numbers, own.len());
        let on = On { kernels: self.kernels, stream: &Stream };
        let packed = if own.len() == columns {
            Packed::new(device, on, &name, matrix, columns)
        } else {
            Packed::of_columns(device, on, &name, matrix, columns, own)
        };
        let wrong = match packed {
            Err(why) => Some(why.0),
            // The mover's packing decides, and the numbers beside it have to be right too.
            Ok(packed) if packed.most != most => Some(format!("it has {} words of them, not {most}", packed.most)),
            Ok(_) => limit.filter(|&limit| most > limit).map(|limit| format!("{most} words, and {limit} have room")),
        };
        self.all.push(Judged { name, before: numbers.len() + numbers.len() / 1024, after, most, limit, wrong });
        Ok(())
    }
}

/// Some rows of a matrix. `own_rows`.
fn own_rows(of: &Fp8, rows: Range<usize>, columns: usize) -> Result<Fp8> {
    let scales = rows.start / SCALED * columns / SCALED..rows.end / SCALED * columns / SCALED;
    let weight = of.weight.part(of.weight.name(), rows.start * columns..rows.end * columns)?;
    Ok(Fp8 { weight, scale: of.scale.part(of.scale.name(), scales)? })
}

/// Packs all matrices that the mover packs, for the layers and for the drafter.
pub fn judge(device: &Device, kernels: &Kernels, weights: &Weights) -> Result<Vec<Judged>> {
    let (mut judge, rank) = (Judge { device, kernels, all: Vec::new() }, weights.rank);
    let own = rank * OWN_JOINED..(rank + 1) * OWN_JOINED;
    for (at, layer) in weights.layers.iter().enumerate() {
        if let Some(chooser) = &layer.chooser {
            judge.add(format!("layers.{at}.attn.indexer.wq_b"), &chooser.queries, QUERY, 0..QUERY, None)?;
        }
        judge.add(format!("layers.{at}.attn.wo_b"), &layer.attention.out, JOINED, own.clone(), None)?;
        let shared = &layer.forward.shared.w2;
        judge.add(format!("layers.{at}.ffn.shared_experts.w2"), shared, INNER, 0..INNER, None)?;
    }
    for (at, layer) in weights.draft.layers.iter().enumerate() {
        let up = own_rows(&layer.attention.up, rank * OWN_HEADS..(rank + 1) * OWN_HEADS, QUERY)?;
        judge.add(format!("mtp.{at}.attn.wq_b"), &up, QUERY, 0..QUERY, None)?;
        let join = own_rows(&layer.attention.join, rank * OWN_JOINED..(rank + 1) * OWN_JOINED, GROUP)?;
        judge.add(format!("mtp.{at}.attn.wo_a"), &join, GROUP, 0..GROUP, Some(DRAFT_JOIN))?;
        judge.add(format!("mtp.{at}.attn.wo_b"), &layer.attention.out, JOINED, own.clone(), None)?;
        judge.add(format!("mtp.{at}.ffn.shared_experts.w2"), &layer.forward.shared.w2, INNER, 0..INNER, None)?;
    }
    Ok(judge.all)
}

/// How many layers have experts whose scales are coded, and how many haven't. Prompts of 14336 rows and more go through
/// a kernel that only reads coded ones, and the mover doesn't start for them if they aren't.
pub fn coded(weights: &Weights) -> [usize; 2] {
    let layers = weights.layers.iter().map(|layer| layer.forward.experts.narrow_tiles.as_ref());
    let coded = layers.filter(|tiles| tiles.is_some_and(|tiles| tiles.len() == 2 * EXPERTS)).count();
    [coded, weights.layers.len() - coded]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// `judge` has a line for each place where the mover packs a matrix.
    #[test]
    fn the_mover_packs_nothing_else() {
        fn count(folder: &Path) -> usize {
            let entries = std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path());
            // The programs beside the mover have packed matrices of their own.
            let entries = entries.filter(|path| !path.ends_with("bin"));
            let of = |path: std::path::PathBuf| match path.is_dir() {
                true => count(&path),
                false => {
                    let text = std::fs::read_to_string(path).unwrap();
                    text.matches("Packed::new(").count() + text.matches("Packed::of_columns(").count()
                }
            };
            entries.map(of).sum()
        }
        assert_eq!(count(Path::new("../mover/src")), 7);
    }

    #[test]
    fn numbers_are_counted_as_packing_does() {
        let device = Device::new(Path::new("none"));
        let mut state = 1u32;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state >> 16
        };
        // Up to all sixteen exponents, and an odd number of panels too.
        for (rows, columns, exponents) in
            [(64, 576, 4), (256, 576, 9), (64, 1280, 5), (32, 2048, 1), (32, 2048, 3), (96, 4096, 6), (64, 1280, 16)]
        {
            let weight: Vec<u8> = (0..rows * columns).map(|_| (next() & 0x87 | next() % exponents << 3) as u8).collect();
            let scale: Vec<u8> = (0..rows * columns / 1024).map(|_| next() as u8).collect();
            let matrix = Fp8 { weight: device.fixed("w", &weight).unwrap(), scale: device.fixed("s", &scale).unwrap() };
            let kernels = Kernels::default();
            let mut judge = Judge { device: &device, kernels: &kernels, all: Vec::new() };
            judge.add("it".into(), &matrix, columns, 0..columns, None).unwrap();
            let it = &judge.all[0];
            assert_eq!(it.before, weight.len() + scale.len());
            // An error of the mover's has its own count of the bytes, and `add` compares the words.
            let wrong = format!("`it` has {} bytes, and packed it still has {}", it.before, it.after);
            assert_eq!(it.wrong, (it.after * 100 >= it.before * 96).then_some(wrong), "{rows} rows of {columns}");
        }
    }
}
