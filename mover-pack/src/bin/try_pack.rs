//! Says whether the mover can start with a pack: `try_pack [--no-sums] WHERE...`. Each WHERE is a pack, or a folder with
//! one or more `rankN.ds41`. It needs no GPU.
//!
//! It checks the pack's table and the checksums of its tensors, and finds every tensor that the mover asks for. Then it
//! packs the matrices that the mover packs, with the mover's own source. The last line is YES if all packs are good for a
//! start, and NO if one isn't, and the program ends with 0 or 1.

#![forbid(unsafe_code)]

use mover_pack::check;
use mover_pack::device::Device;
use mover_pack::error::{During, Error, Result};
use mover_pack::kernels::Kernels;
use mover_pack::matrices::{Judged, coded, judge};
use mover_pack::pack::Pack;
use mover_pack::weights::Weights;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The packs of a folder, or a pack itself.
fn packs(place: PathBuf) -> Result<Vec<PathBuf>> {
    if !place.is_dir() {
        return Ok(vec![place]);
    }
    let all: Vec<_> = (0..4).map(|rank| place.join(format!("rank{rank}.ds41"))).filter(|pack| pack.exists()).collect();
    check!(!all.is_empty(), "{} has no rank0.ds41 to rank3.ds41", place.display());
    Ok(all)
}

fn line(matrix: &Judged) -> String {
    let share = matrix.after as f64 * 100. / matrix.before as f64;
    let limit = matrix.limit.map_or("any".into(), |limit| limit.to_string());
    let how = matrix.wrong.as_ref().map_or("fits".into(), |why| format!("DOES NOT FIT: {why}"));
    format!("{:<34} {share:>6.2} % {:>6} {limit:>6}  {how}", matrix.name, matrix.most)
}

/// The matrices that come closest to a limit, first those that hardly get smaller.
fn closest(all: &[Judged]) -> String {
    let three = |mut all: Vec<(f64, String)>| {
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.into_iter().take(3).map(|(_, text)| text).collect::<Vec<_>>().join(", ")
    };
    let share = |matrix: &Judged| matrix.after as f64 * 100. / matrix.before as f64;
    let shares = all.iter().map(|matrix| (share(matrix), format!("{} {:.2} %", matrix.name, share(matrix)))).collect();
    let words = all.iter().filter_map(|matrix| {
        let limit = matrix.limit?;
        Some((matrix.most as f64 / limit as f64, format!("{} {} of {limit}", matrix.name, matrix.most)))
    });
    format!("closest to 96 %: {}\nclosest to their limit of words: {}", three(shares), three(words.collect()))
}

/// Judges a pack. An error says why the mover would stop before it packs anything.
fn try_one(path: &Path, sums: bool) -> Result<bool> {
    let (began, device, kernels) = (Instant::now(), Device::new(path), Kernels::default());
    let pack = Pack::load(&device, path, sums)?;
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let number = name.strip_prefix("rank").and_then(|name| name.strip_suffix(".ds41"));
    if let Some(number) = number {
        check!(number == pack.rank.to_string(), "{name} is the pack of rank {}", pack.rank);
    }
    let sums = if sums { "all checksums are right" } else { "the checksums weren't looked at" };
    println!("{}: rank {} of {}, {sums}, {:.0} s", path.display(), pack.rank, pack.ranks, began.elapsed().as_secs_f64());
    let weights = Weights::bind(&pack, &kernels)?;
    let gates = pack.gates();
    match gates.len() {
        0 => println!("every tensor is there, with the type and the shape that the mover wants"),
        _ => println!("every tensor is there, and all but these have the type and the shape that the mover wants:"),
    }
    gates.iter().for_each(|why| println!("  {why}: THE MOVER DOESN'T START"));

    // The share may be 96 % at most, and the words are those of the eight rows that have the most extra exponents.
    println!("{:<34} {:>8} {:>6} {:>6}", "matrix", "packed", "words", "limit");
    let all = judge(&device, &kernels, &weights)?;
    all.iter().for_each(|matrix| println!("{}", line(matrix)));
    let wrong = all.iter().filter(|matrix| matrix.wrong.is_some()).count();
    println!("{}", closest(&all));
    let [coded, plain] = coded(&weights);
    match plain {
        0 => println!("the experts' scales are coded in all {coded} layers: fits"),
        _ => println!("the experts' scales aren't coded in {plain} layers: DOES NOT FIT prompts of 14336 rows and more"),
    }
    let seconds = began.elapsed().as_secs_f64();
    println!("{}: {wrong} of {} matrices don't fit, {seconds:.0} s", path.display(), all.len());
    let good = wrong == 0 && plain == 0;
    match (gates.len(), good) {
        (0, _) => println!(),
        (_, true) => println!("only the {} gates keep the mover from starting with it\n", gates.len()),
        (_, false) => println!("and the {} gates keep the mover from starting with it too\n", gates.len()),
    }
    Ok(good && gates.is_empty())
}

fn run() -> Result<bool> {
    let (mut sums, mut places) = (true, Vec::new());
    for given in std::env::args_os().skip(1) {
        if given == "--no-sums" { sums = false } else { places.push(PathBuf::from(given)) }
    }
    check!(!places.is_empty(), "try_pack [--no-sums] WHERE..., and each WHERE is a pack or a folder with packs");
    let all = places.into_iter().map(packs).collect::<Result<Vec<_>>>()?.concat();
    let mut good = true;
    for pack in all {
        good &= try_one(&pack, sums).unwrap_or_else(|why| {
            println!("the mover can't start with it: {why}\n");
            false
        });
    }
    Ok(good)
}

fn main() {
    let good = run().during("try_pack").unwrap_or_else(|Error(why)| {
        println!("{why}");
        false
    });
    println!("{}", if good { "YES" } else { "NO" });
    std::process::exit(i32::from(!good));
}
