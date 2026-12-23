//! Matrices in fp8 that are packed without loss, so that kernels read less. `z2b`.
//!
//! A number has a sign, four bits of exponent and three of mantissa. Three exponents have codes of two bits, those that
//! the matrix has most often. The fourth code says that the exponent is among the extra ones, in their order.
//!
//! The rows are in tiles of eight, and the columns in panels of 64. A thread of a kernel has 16 numbers of a panel,
//! four of each 16 columns: these are a lane. For each lane a panel has two words of signs and mantissas and a word of
//! codes. Two panels are packed together, so that a thread loads four words and then two. The panels of a tile are in
//! four groups, whose extra exponents start at a word of their own.

use crate::check;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Fixed, Read};
use crate::model::SCALED;
use crate::weights::Fp8;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::thread;

/// Rows of a tile and columns of a panel.
const TILE: usize = 8;
const PANEL: usize = 64;
/// The threads that share a panel, and the words of each and of all.
const LANES: usize = 32;
const WORDS: usize = 3 * LANES;
/// Groups of panels in a tile. `kGroupsPerRowTile`.
const GROUPS: usize = 4;
/// Extra exponents in a word.
const IN_WORD: usize = 8;
/// The code of exponents that are extra.
const EXTRA: u8 = 3;
/// Each part starts at a multiple of this. `kAlign`.
const ALIGNED: usize = 256;
/// `kMagic`, `kVersion`, `Block32x32Raw8` and `WeftPairInterleaved`.
const HEADER: [u32; 2] = [0x3134_5a32, 1];
const LAYOUT: [u32; 2] = [1, 1];

/// A packed matrix, as the host makes it.
struct Blob {
    bytes: Vec<u8>,
    panels: Range<usize>,
    starts: Range<usize>,
    scales: Range<usize>,
    extra: Range<usize>,
    frequent: u32,
    most: usize,
}

/// A packed matrix on the GPU. `Z2bView`.
pub struct Packed {
    pub panels: Fixed<u32>,
    /// The extra exponents, and in which word those of each group start.
    pub extra: Fixed<u32>,
    pub starts: Fixed<u32>,
    /// A scale for each 32 x 32 numbers, as they were.
    pub scales: Fixed<u8>,
    /// The three exponents with a code, a byte for each.
    pub frequent: u32,
    /// The most words of extra exponents that a tile has.
    pub most: usize,
}

fn exponent(number: u8) -> usize {
    (number >> 3 & 15) as usize
}

/// The panels of a group. Only the last one may have an odd number of them. `group_panels`.
fn group(panels: usize, at: usize) -> Range<usize> {
    let pairs = panels / 2;
    let end = if at + 1 == GROUPS { panels } else { pairs * (at + 1) / GROUPS * 2 };
    pairs * at / GROUPS * 2..end
}

/// Codes for the exponents, and the three that have one of their own. Among equally frequent ones the lower one comes
/// first. `pick_top3_exps`.
fn codes(matrix: &[u8]) -> ([u8; 16], u32) {
    let mut counts = [0u64; 16];
    matrix.iter().for_each(|&number| counts[exponent(number)] += 1);
    let mut order: [usize; 16] = std::array::from_fn(|exponent| exponent);
    order.sort_by_key(|&exponent| std::cmp::Reverse(counts[exponent]));
    let mut codes = [EXTRA; 16];
    (0..EXTRA).for_each(|code| codes[order[code as usize]] = code);
    (codes, order[0] as u32 | (order[1] as u32) << 8 | (order[2] as u32) << 16)
}

/// Packs a tile. `rows` has its eight rows one after the other. `encode_group_standard` and `interleave_panels_weft`.
fn pack_tile(rows: &[u8], codes: &[u8; 16], words: &mut [u32], extra: &mut [u32], starts: &[u32]) {
    let columns = rows.len() / TILE;
    let panels = columns / PANEL;
    for at in 0..GROUPS {
        let mut next = (starts[at] - starts[0]) as usize * IN_WORD;
        for panel in group(panels, at) {
            let is_paired = panel / 2 * 2 + 1 < panels;
            let (first, side) = if is_paired { (panel / 2 * 2 * WORDS, panel % 2) } else { (panel * WORDS, 0) };
            let wide = 1 + is_paired as usize;
            for lane in 0..LANES {
                let from = lane / 4 * columns + panel * PANEL + lane % 4 * 4;
                let (mut halves, mut coded) = ([0u32; 2], 0u32);
                for part in 0..4 {
                    for (at, &number) in rows[from + part * 16..][..4].iter().enumerate() {
                        let (number, code) = (number as u32, codes[exponent(number)]);
                        halves[part / 2] |= (number >> 4 & 8 | number & 7) << (8 * at + 4 * (part % 2));
                        coded |= (code as u32) << (4 * at + 16 * (part % 2) + 2 * (part / 2));
                        if code == EXTRA {
                            extra[next / IN_WORD] |= (number >> 3 & 15) << (next % IN_WORD * 4);
                            next += 1;
                        }
                    }
                }
                words[first + 2 * (wide * lane + side)] = halves[0];
                words[first + 2 * (wide * lane + side) + 1] = halves[1];
                words[first + wide * (WORDS - LANES + lane) + side] = coded;
            }
        }
    }
}

/// Packs a matrix of so many columns. `encode_mxfp8`.
fn pack(matrix: &[u8], scales: &[u8], columns: usize) -> Result<Blob> {
    let (tile, panels) = (TILE * columns, columns / PANEL);
    let is_whole = columns > 0 && columns.is_multiple_of(PANEL) && matrix.len().is_multiple_of(4 * tile);
    check!(is_whole && !matrix.is_empty(), "{} numbers in rows of {columns} can't be packed", matrix.len());
    check!(scales.len() * 1024 == matrix.len(), "{} scales for {} numbers", scales.len(), matrix.len());
    let (codes, frequent) = codes(matrix);

    let (mut starts, mut most, mut widest, mut all) = (vec![0u32], 0, 0, 0u64);
    for rows in matrix.chunks(tile) {
        let first = starts[starts.len() - 1];
        for at in 0..GROUPS {
            let part = group(panels, at);
            let numbers = rows.chunks(columns).flat_map(|row| &row[part.start * PANEL..part.end * PANEL]);
            let count = numbers.filter(|&&number| codes[exponent(number)] == EXTRA).count();
            let words = count.div_ceil(IN_WORD) as u32;
            (widest, all) = (widest.max(words), all + count as u64);
            starts.push(starts[starts.len() - 1] + words);
        }
        most = most.max(starts[starts.len() - 1] - first);
    }

    let mut words = vec![0u32; matrix.len() / tile * panels * WORDS];
    let mut extra = vec![0u32; starts[starts.len() - 1] as usize];
    let (tiles, workers) = (matrix.len() / tile, thread::available_parallelism().map_or(1, NonZeroUsize::get));
    let each = tiles.div_ceil(workers);
    thread::scope(|scope| {
        let mut rest = &mut extra[..];
        let parts = matrix.chunks(each * tile).zip(words.chunks_mut(each * panels * WORDS)).enumerate();
        for (at, (matrix, words)) in parts {
            let starts = &starts[at * each * GROUPS..][..matrix.len() / tile * GROUPS + 1];
            let extra = rest.split_off_mut(..(starts[starts.len() - 1] - starts[0]) as usize).unwrap_or_default();
            scope.spawn(move || {
                let rows = matrix.chunks(tile).zip(words.chunks_mut(panels * WORDS)).enumerate();
                for (at, (rows, words)) in rows {
                    let its = &starts[at * GROUPS..][..GROUPS + 1];
                    let extra = &mut extra[(its[0] - starts[0]) as usize..(its[GROUPS] - starts[0]) as usize];
                    pack_tile(rows, &codes, words, extra, its);
                }
            });
        }
    });

    let of = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    let sizes = [(matrix.len() / columns) as u32, columns as u32];
    let counts = [frequent, extra.len() as u32, widest, most, all as u32, (all >> 32) as u32];
    let mut bytes = of(&[&HEADER[..], &sizes, &LAYOUT, &counts].concat());
    let mut add = |part: &[u8]| {
        bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
        bytes.extend(part);
        bytes.len() - part.len()..bytes.len()
    };
    let (panels, starts, scales, extra) = (add(&of(&words)), add(&of(&starts)), add(scales), add(&of(&extra)));
    bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
    Ok(Blob { bytes, panels, starts, scales, extra, frequent, most: most as usize })
}

/// Some columns of each row.
fn pick(matrix: &[u8], columns: usize, which: Range<usize>) -> Result<Vec<u8>> {
    let is_whole = which.end <= columns && !which.is_empty() && matrix.len().is_multiple_of(columns);
    check!(is_whole, "columns {which:?} of {columns}, in {} numbers", matrix.len());
    Ok(matrix.chunks(columns).flat_map(|row| &row[which.clone()]).copied().collect())
}

impl Packed {
    /// Packs a matrix that is on the GPU already, and lets a kernel compare both. `init_from_sources` and
    /// `verify_z2b_roundtrip_gpu`. The original goes on without packing if a matrix gets hardly smaller, if there is
    /// little memory or after a failure. A rank that does so alone gets other sums, so here each of these is an error.
    pub fn new(device: &Device, on: On<'_>, name: &str, matrix: &Fp8, columns: usize) -> Result<Self> {
        let (numbers, scales) = (device.get_now(&matrix.weight, ..)?, device.get_now(&matrix.scale, ..)?);
        let (weight, scale) = (on.stream.read(&matrix.weight, ..)?, on.stream.read(&matrix.scale, ..)?);
        Self::of(device, on, name, &numbers, &scales, columns, weight, scale)
    }

    /// The same for some of the columns, whose numbers aren't next to each other. The original has them copied on the
    /// GPU, and here the host picks them. What the kernel compares with is only there for that.
    pub fn of_columns(
        device: &Device, on: On<'_>, name: &str, matrix: &Fp8, columns: usize, which: Range<usize>,
    ) -> Result<Self> {
        let (numbers, scales) = (device.get_now(&matrix.weight, ..)?, device.get_now(&matrix.scale, ..)?);
        let numbers = pick(&numbers, columns, which.clone())?;
        let scales = pick(&scales, columns / SCALED, which.start / SCALED..which.end / SCALED)?;
        let mut weight = device.zeros(format!("{name}.weight"), numbers.len())?;
        let mut scale = device.zeros(format!("{name}.scale"), scales.len())?;
        device.settle()?;
        device.put_now(&mut weight, 0, &numbers)?;
        device.put_now(&mut scale, 0, &scales)?;
        let (weight, scale) = (on.stream.read(&weight, ..)?, on.stream.read(&scale, ..)?);
        Self::of(device, on, name, &numbers, &scales, which.len(), weight, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn of(
        device: &Device, on: On<'_>, name: &str, numbers: &[u8], scales: &[u8], columns: usize,
        weight: Read<'_, u8>, scale: Read<'_, u8>,
    ) -> Result<Self> {
        let On { kernels, stream, .. } = on;
        let blob = pack(numbers, scales, columns)?;
        let (before, after) = (numbers.len() + scales.len(), blob.bytes.len());
        // `kDefaultMaxRatio`.
        check!(after * 100 < before * 96, "`{name}` has {before} bytes, and packed it still has {after}");
        let all = device.fixed(&format!("{name}.z2b"), &blob.bytes)?;
        let packed = Self {
            panels: all.part(&format!("{name}.panels"), blob.panels)?,
            extra: all.part(&format!("{name}.extra"), blob.extra)?,
            starts: all.part(&format!("{name}.starts"), blob.starts)?,
            scales: all.part(&format!("{name}.scales"), blob.scales)?,
            frequent: blob.frequent,
            most: blob.most,
        };
        device.settle()?;
        let mut wrong = device.zeros::<u32>(format!("{name}.wrong"), 1)?;
        device.settle()?;
        let program = &kernels.moe.packed;
        program.compare_unpacked(
            stream,
            &*kernels.one(numbers.len() / columns / TILE, 128, |shape| program.prepare_compare_unpacked(shape))?,
            &*stream.read(&packed.panels, ..)?,
            &*stream.read(&packed.extra, ..)?,
            &*stream.read(&packed.starts, ..)?,
            &*stream.nothing()?,
            &*stream.read(&packed.scales, ..)?,
            packed.frequent,
            columns as u32,
            LAYOUT[0],
            true,
            &*weight.of()?,
            &*scale,
            &*stream.write(&mut wrong, ..)?.shared()?,
        )?;
        stream.finish()?;
        let wrong = device.get_now(&wrong, ..)?[0];
        check!(wrong == 0, "{wrong} words of `{name}` differ after they were packed");
        Ok(packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows and columns, the bytes that ds41-fast packs them into, and the FNV-1a hash of these. The numbers come from a
    /// program with its `encode_mxfp8` and the same weights.
    const THEIRS: [(usize, usize, usize, u64); 4] = [
        (128, 576, 65792, 0xf673_9a30_db77_0e05),
        (64, 1280, 72448, 0x61a0_e2cc_fd3f_18af),
        (256, 5120, 1_149_440, 0x1988_644c_22f9_bae6),
        (5120, 576, 2_598_912, 0x4889_e043_6136_0974),
    ];

    #[test]
    fn some_columns_are_picked_from_each_row() {
        let matrix: Vec<u8> = (0..24).collect();
        assert_eq!(pick(&matrix, 8, 2..4).unwrap(), [2, 3, 10, 11, 18, 19]);
        assert_eq!(pick(&matrix, 24, 0..24).unwrap(), matrix);
        assert!(pick(&matrix, 8, 6..9).is_err() && pick(&matrix, 7, 0..2).is_err() && pick(&matrix, 8, 4..4).is_err());
    }

    #[test]
    fn matrices_are_packed_as_in_ds41_fast() {
        const EXPONENTS: [u8; 16] = [7, 7, 7, 7, 7, 6, 6, 6, 6, 8, 8, 5, 9, 4, 10, 7];
        for (rows, columns, bytes, hash) in THEIRS {
            let mut state = 12345u32;
            let mut next = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state >> 16
            };
            let numbers = (0..rows * columns).map(|_| next());
            let matrix = numbers.map(|n| (n & 0x87) as u8 | EXPONENTS[(n >> 8 & 15) as usize] << 3);
            let matrix = matrix.collect::<Vec<_>>();
            let scales: Vec<u8> = (0..matrix.len() / 1024).map(|_| 112 + (next() & 15) as u8).collect();
            let blob = pack(&matrix, &scales, columns).unwrap();
            let fnv = |hash: u64, &byte: &u8| (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
            let found = blob.bytes.iter().fold(0xcbf2_9ce4_8422_2325, fnv);
            assert_eq!((blob.bytes.len(), found), (bytes, hash), "{rows} rows of {columns}");
        }
    }
}
