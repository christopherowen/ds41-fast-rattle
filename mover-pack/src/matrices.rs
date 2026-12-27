//! The matrices that the mover packs when it starts, and what each of them needs to fit.
//!
//! `Packed` itself refuses a matrix that hardly gets smaller. Kernels for few rows have a place in shared memory for
//! the extra exponents of eight rows, and for some matrices the mover refuses to start if that is too small. ds41-fast
//! goes on with the matrix as it was.

use crate::device::{Device, Stream};
use crate::error::{Error, Result};
use crate::kernels::{Kernels, On};
use crate::model::{EXPERTS, HEAD_WIDTH, HEADS, HIDDEN, INNER, QUERY, SCALED, heads_for_world, inner_for_world};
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
as_in!("tiles.rs": "pub const GROUPS: usize = 8;");
as_in!("mover.rs": "if world_size <= 2 || has_external {");
as_in!("layers/attention.rs":
    "const JOINED: usize = 8192;"
    "let own_groups = own_heads / (HEADS / GROUPS);"
    "let part = own_groups * (JOINED / GROUPS);"
    "let part_offset = group_offset * (JOINED / GROUPS);"
    "let (out_columns, out_col_start) = if out_total_cols == JOINED {"
    "(JOINED, part_offset)"
    "(part, 0)");
as_in!("layers/attention/few.rs":
    "let shard = Shard::of(weights.rank, weights.ranks, &layer.attention)?;"
    "let raw_only = weights.ranks == 2 && tp2_raw_wob_mode() == Tp2RawWob::All;"
    r#"Some("all" | "ALL") => Tp2RawWob::All,"#
    "let which = shard.out_col_start..shard.out_col_start + shard.part;"
    r#"Packed::new(device, on, &format!("{name}.indexer.wq_b"), &chooser.queries, QUERY)"#
    "index::fits(queries)?;"
    r#"Some(Packed::of_columns(
                    device,
                    on,
                    &format!("{name}.wo_b"),
                    out,
                    shard.out_columns,
                    which,
                )?)"#);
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
    "pub const TOTAL_GROUPS: usize = 8;"
    "pub const MADE: usize = OWN_JOINED / GROUPS;"
    "let shard = DraftShard::of(rank, weights.ranks, attention)?;"
    "let own_groups = own_heads / (HEADS / TOTAL_GROUPS);"
    "let part = own_groups * MADE;"
    "let part_offset = group_offset * MADE;"
    "let heads_row = own_heads * HEAD_WIDTH;"
    "let up_start = shard.up_head_start * HEAD_WIDTH;"
    "let up = own_rows(&attention.up, up_start..up_start + shard.heads_row, QUERY)?;"
    "let join_start = shard.join_group_start * MADE;"
    "let join = own_rows(&attention.join, join_start..join_start + shard.part, GROUP)?;"
    "let own = shard.out_col_start..shard.out_col_start + shard.part;"
    "let inner = layer.forward.shared.w2.weight.len() / HIDDEN;"
    r#"up: Packed::new(device, on, &of("attn.wq_b"), &up, QUERY)?,"#
    r#"join: Packed::new(device, on, &of("attn.wo_a"), &join, GROUP)?,"#
    r#"out: Packed::of_columns(device, on, &of("attn.wo_b"), &attention.out, shard.out_columns, own)?,"#
    r#"shared: Packed::new(device, on, &of("ffn.shared_experts.w2"), &layer.forward.shared.w2, inner)?,"#
    "check!(packs.up.most + 8 <= TIDE_ROOMS[3],"
    "check!(packs.join.most + 8 <= CODES_ROOMS[2],"
    "let scales = rows.start / SCALED * columns / SCALED..rows.end / SCALED * columns / SCALED;"
    "let weight = of.weight.part(of.weight.name(), rows.start * columns..rows.end * columns)?;");

const JOINED: usize = 8192;
const GROUP: usize = HEADS / 8 * HEAD_WIDTH;
const _: () = assert!(QUERY == 1280 && GROUP == 4096 && JOINED / 8 == 1024 && INNER == 576);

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
        crate::check!(
            columns != 0 && matrix.weight.len().is_multiple_of(columns) && !own.is_empty() && own.end <= columns,
            "invalid column slice {own:?} of {columns} in {name}"
        );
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

/// A replicated tensor uses the global span. A rank-local tensor starts
/// at zero, independently for each projection (see Shard and DraftShard).
fn span(actual: usize, full: usize, global: &Range<usize>) -> Result<Range<usize>> {
    if actual == full {
        Ok(global.clone())
    } else if actual == global.len() {
        Ok(0..actual)
    } else {
        Err(Error(format!("matrix width {actual} does not match {full} or {}", global.len())))
    }
}

fn parts(rank: usize, ranks: usize) -> Result<(Range<usize>, Range<usize>)> {
    let heads = heads_for_world(rank, ranks).ok_or_else(|| Error::new("bad attention rank"))?;
    let start = (0..rank).map(|r| heads_for_world(r, ranks).unwrap()).sum::<usize>();
    let range = |width| start * width..(start + heads) * width;
    Ok((range(HEAD_WIDTH), range(JOINED / HEADS)))
}

/// Packs all matrices that the mover packs, for the layers and for the drafter.
pub fn judge(device: &Device, kernels: &Kernels, weights: &Weights) -> Result<Vec<Judged>> {
    let mut judge = Judge { device, kernels, all: Vec::new() };
    let (heads, part) = parts(weights.rank, weights.ranks)?;
    let raw_only = weights.ranks == 2
        && matches!(std::env::var("DS41_TP2_RAW_WOB").as_deref().map(str::trim), Ok("all" | "ALL"));
    for (at, layer) in weights.layers.iter().enumerate() {
        if let Some(chooser) = &layer.chooser {
            judge.add(format!("layers.{at}.attn.indexer.wq_b"), &chooser.queries, QUERY, 0..QUERY, None)?;
        }
        let out = &layer.attention.out;
        let columns = out.weight.len() / HIDDEN;
        let own = span(columns, JOINED, &part)?;
        if !raw_only {
            judge.add(format!("layers.{at}.attn.wo_b"), out, columns, own, None)?;
        }
        // TP1/2 always run PagedLoaded, which uses the shared FP8 matrix directly.
        if weights.ranks > 2 {
            let shared = &layer.forward.shared.w2;
            judge.add(format!("layers.{at}.ffn.shared_experts.w2"), shared, INNER, 0..INNER, None)?;
        }
    }
    for (at, layer) in weights.draft.layers.iter().enumerate() {
        let attn = &layer.attention;
        let rows = span(attn.up.weight.len() / QUERY, HEADS * HEAD_WIDTH, &heads)?;
        let up = own_rows(&attn.up, rows, QUERY)?;
        judge.add(format!("mtp.{at}.attn.wq_b"), &up, QUERY, 0..QUERY, None)?;
        let rows = span(attn.join.weight.len() / GROUP, JOINED, &part)?;
        let join = own_rows(&attn.join, rows, GROUP)?;
        judge.add(format!("mtp.{at}.attn.wo_a"), &join, GROUP, 0..GROUP, Some(DRAFT_JOIN))?;
        let columns = attn.out.weight.len() / HIDDEN;
        let own = span(columns, JOINED, &part)?;
        judge.add(format!("mtp.{at}.attn.wo_b"), &attn.out, columns, own, None)?;
        let shared = &layer.forward.shared.w2;
        let inner = shared.weight.len() / HIDDEN;
        crate::check!(Some(inner) == inner_for_world(weights.ranks), "bad draft shared width {inner}");
        judge.add(format!("mtp.{at}.ffn.shared_experts.w2"), shared, inner, 0..inner, None)?;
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

    #[test]
    fn shard_spans_match_replicated_and_local_attention() {
        for (ranks, widths) in [(1, &[8192][..]), (2, &[4096, 4096]), (3, &[3072, 3072, 2048]), (4, &[2048; 4])] {
            let mut cursor = 0;
            for (rank, &width) in widths.iter().enumerate() {
                let (heads, part) = parts(rank, ranks).unwrap();
                assert_eq!(part, cursor..cursor + width);
                assert_eq!(heads, cursor * 4..(cursor + width) * 4);
                assert_eq!(span(JOINED, JOINED, &part).unwrap(), part);
                assert_eq!(span(width, JOINED, &part).unwrap(), 0..width);
                assert_eq!(span(4 * width, HEADS * HEAD_WIDTH, &heads).unwrap(), 0..4 * width);
                assert!(span(width - 1, JOINED, &part).is_err());
                cursor += width;
            }
            assert_eq!(cursor, JOINED);
            assert!(parts(ranks, ranks).is_err());
        }
    }

    #[test]
    fn launch_widths_match_kernel_sources() {
        let norms = include_str!("../../kernels/attention/src/norms.rs");
        assert!(norms.contains(&format!("const RANK: usize = {QUERY};")));
        assert!(norms.contains(&format!("const HIDDEN: usize = {HIDDEN};")));
        assert!(norms.contains(&format!("const DIM: usize = {HEAD_WIDTH};")));
        let draft = include_str!("../../kernels/draft_body/src/attention.rs");
        assert!(draft.contains(&format!("const HEAD: usize = {HEAD_WIDTH};")));
        let packed = include_str!("../../kernels/moe/src/packed.rs");
        assert!(packed.contains(&format!("apart!(apart_576, {INNER} inputs, ODD);")));
    }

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
