//! Products of a prompt's rows with a matrix of the model, by the kernels that also a short prompt of a few rows gets.
//! `launch_linear_fp8_prequant` of `src/runtime/07_linear_mxfp8.cuh` with `force_prefill_kernels`, and
//! `launch_linear_dense` of `08_linear_bf16.cuh`. A decode pass has kernels of its own, and so do some products that
//! are always the same: `tiles.rs` and `packed.rs`.

use crate::check;
use crate::cublaslt::{Library, ROOM, Scales, Shape, TILE, Way};
use crate::device::Device;
use crate::engram::LOOKED;
use crate::engram::fours::BLOCK;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::Rows;
use crate::memory::{Buffer, Fixed, Plain, Read, Write};
use crate::model::{HIDDEN, QUERY, RANKS, SCALED};
use crate::weights::{Compressor, Fp8, Weights};
use cuda_core::sys::CUdeviceptr;
use std::ops::Range;

/// Up to so many rows, cuBLASLt has no part in it.
pub const FEW: usize = 1024;
const FEW_AND_ONE: usize = FEW + 1;

/// Rows of a pass in fp8, with a scale for each 32 numbers.
pub struct Coded<'a> {
    codes: Read<'a, u128>,
    scales: Read<'a, u8>,
    columns: usize,
}

impl<'a> Coded<'a> {
    pub fn new(codes: Read<'a, u8>, scales: Read<'a, u8>, columns: usize) -> Result<Self> {
        check!(columns > 0 && codes.len().is_multiple_of(columns), "{} codes aren't rows of {columns}", codes.len());
        check!(scales.len() * SCALED == codes.len(), "{} scales for {} codes", scales.len(), codes.len());
        Ok(Self { codes: codes.of()?, scales, columns })
    }

    pub fn rows(&self) -> usize {
        self.codes.num_bytes() / self.columns
    }
}

/// What a product takes of a matrix in fp8: the numbers that it makes, which are rows of the matrix, and the columns
/// that the rows of the pass have.
pub struct Part<'a> {
    pub of: &'a Fp8,
    pub makes: Range<usize>,
    pub reads: Range<usize>,
    /// How many columns the matrix has.
    pub columns: usize,
}

impl<'a> Part<'a> {
    pub fn all(of: &'a Fp8, columns: usize) -> Self {
        Self { of, makes: 0..of.weight.len() / columns, reads: 0..columns, columns }
    }

    /// What the kernels take of it, all of it in groups with a scale: `k`, `w_row`, `w_column` and `w_columns`.
    fn groups(&self, x: &Coded<'_>) -> Result<[u32; 4]> {
        check!(
            self.reads.len() == x.columns && self.reads.end <= self.columns,
            "rows of {} numbers for columns {:?} of `{}`", x.columns, self.reads, self.of.weight.name()
        );
        check!(
            self.makes.end * self.columns <= self.of.weight.len() && self.makes.start.is_multiple_of(SCALED)
                && self.reads.start.is_multiple_of(SCALED),
            "`{}` has no rows {:?} of {}", self.of.weight.name(), self.makes, self.columns
        );
        let group = |columns: usize| (columns / SCALED) as u32;
        Ok([group(self.reads.len()), self.makes.start as u32, group(self.reads.start), group(self.columns)])
    }
}

/// Whether the product is too small for tiles of 128 x 128, which leave most of the GPU without work then.
fn is_small(rows: usize, columns: usize) -> bool {
    rows <= 128 || columns < 128 || rows.div_ceil(128) * columns.div_ceil(128) < 36
}

macro_rules! coded {
    ($on:ident, $x:ident, $w:ident, $to:ident, $name:ident, $prepare:ident, $tile:literal $(, $last:expr)?) => {{
        let On { kernels, stream, .. } = $on;
        let (m, n, program) = ($x.rows(), $w.makes.len(), &kernels.moe.$name);
        let [k, w_row, w_column, w_columns] = $w.groups($x)?;
        program.$name(
            stream,
            &*kernels.two([n.div_ceil($tile), m.div_ceil($tile)], [256, 1], |shape| program.$prepare(shape))?,
            &*$x.codes,
            &*$x.scales,
            &*stream.read(&$w.of.weight, ..)?.of()?,
            &*stream.read(&$w.of.scale, ..)?,
            &mut *$to.of()?,
            m as u32,
            n as u32,
            k,
            w_row,
            w_column,
            w_columns,
            k,
            0,
            n as u32,
            0,
            0,
            $($last,)?
        )?;
        Ok(())
    }};
}

/// The product in f32, all ranks' parts of which make a sum.
pub fn sum<T: Plain>(on: On<'_>, x: &Coded<'_>, w: &Part<'_>, to: Write<'_, T>) -> Result<()> {
    match x.rows() {
        rows if is_small(rows, w.makes.len()) => coded!(on, x, w, to, coded_64x64, prepare_coded_64x64, 64, false),
        _ => coded!(on, x, w, to, coded_128x128, prepare_coded_128x128, 128, false),
    }
}

/// The product in bf16.
pub fn rounded<T: Plain>(
    on: On<'_>, large: &mut Large, x: &Coded<'_>, w: &Part<'_>, to: Write<'_, T>,
) -> Result<()> {
    match x.rows() {
        rows if is_small(rows, w.makes.len()) => coded!(on, x, w, to, coded_64x64_bf16, prepare_coded_64x64_bf16, 64),
        rows if rows > FEW && large.has_coded(x, w) => large.coded(on, x, w, to),
        _ => coded!(on, x, w, to, coded_128x128_bf16, prepare_coded_128x128_bf16, 128),
    }
}

/// `rounded` in decode passes, which have other kernels for up to 128 rows. `rt_linear_mxfp8_tc_decode_kernel`.
pub fn few_rounded<T: Plain>(
    on: On<'_>, large: &mut Large, x: &Coded<'_>, w: &Part<'_>, to: Write<'_, T>,
) -> Result<()> {
    macro_rules! launch {
        ($name:ident, $prepare:ident, $rows:literal, $threads:literal) => {{
            let On { kernels, stream, .. } = on;
            let (m, n, program) = (x.rows(), w.makes.len(), &kernels.moe.$name);
            let [k, w_row, w_column, w_columns] = w.groups(x)?;
            let blocks = [n.div_ceil(32), m.div_ceil($rows)];
            program.$name(
                stream,
                &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                &*x.codes,
                &*x.scales,
                &*stream.read(&w.of.weight, ..)?.of()?,
                &*stream.read(&w.of.scale, ..)?,
                &mut *to.of()?,
                m as u32,
                n as u32,
                k,
                w_row,
                w_column,
                w_columns,
                k,
                0,
                n as u32,
                0,
                0,
            )?;
            Ok(())
        }};
    }
    match x.rows() {
        65..=96 => launch!(decode_96x32_bf16, prepare_decode_96x32_bf16, 96, 384),
        ..=128 => launch!(decode_64x32_bf16, prepare_decode_64x32_bf16, 64, 512),
        _ => rounded(on, large, x, w, to),
    }
}

macro_rules! plain {
    ($on:ident, $x:ident, $w:ident, $to:ident, $scale:ident, $rows:ident, $columns:ident, $name:ident,
     $prepare:ident, [$high:literal, $wide:literal]) => {{
        let On { kernels, stream, .. } = $on;
        let program = &kernels.moe.$name;
        let blocks = [$columns.div_ceil($wide), $rows.div_ceil($high)];
        program.$name(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.$prepare(shape))?,
            &*$x.of()?,
            &*stream.read($w, ..)?.of()?,
            &mut *$to.of()?,
            $rows as u32,
            $columns as u32,
            $scale,
        )?;
        Ok(())
    }};
}

/// How many rows and columns there are.
fn sizes(x: &Read<'_, u16>, w: &Fixed<u16>) -> Result<(usize, usize)> {
    check!(x.len().is_multiple_of(HIDDEN), "{} numbers aren't rows of {HIDDEN}", x.len());
    check!(w.len().is_multiple_of(HIDDEN), "`{}` isn't for rows of {HIDDEN}", w.name());
    Ok((x.len() / HIDDEN, w.len() / HIDDEN))
}

/// The same for rows and a matrix in bf16, with a result in f32.
pub fn plain<T: Plain>(
    on: On<'_>, large: &mut Large, x: Read<'_, u16>, w: &Fixed<u16>, to: Write<'_, T>,
) -> Result<()> {
    let ((rows, columns), scale) = (sizes(&x, w)?, 1.0);
    match (rows, columns) {
        (_, ..8) => {
            let On { kernels, stream, .. } = on;
            let program = &kernels.moe.linear_any;
            let shape = kernels.two([columns.div_ceil(4), rows], [32, 4], |shape| program.prepare_linear_any(shape))?;
            let (rows, columns) = (rows as u32, columns as u32);
            let (w, w_f32) = (stream.read(w, ..)?.of()?, stream.nothing()?);
            program.linear_any(stream, &*shape, &*x.of()?, &*w, &*w_f32, &mut *to.of()?, rows, columns, scale)?;
            Ok(())
        }
        (_, ..64) => plain!(on, x, w, to, scale, rows, columns, linear_32x32, prepare_linear_32x32, [32, 32]),
        (FEW_AND_ONE.., _) if large.has_plain(rows, columns, false) => large.plain(on, &x, w, false, to),
        (65.., 128..) => plain!(on, x, w, to, scale, rows, columns, linear_128x128, prepare_linear_128x128, [128, 128]),
        _ => plain!(on, x, w, to, scale, rows, columns, linear_64x128, prepare_linear_64x128, [64, 128]),
    }
}

/// The same with a result in bf16.
pub fn plain_rounded<T: Plain>(
    on: On<'_>, large: &mut Large, x: Read<'_, u16>, w: &Fixed<u16>, to: Write<'_, T>,
) -> Result<()> {
    let ((rows, columns), scale) = (sizes(&x, w)?, 1.0);
    match rows {
        FEW_AND_ONE.. if large.has_plain(rows, columns, true) => large.plain(on, &x, w, true, to),
        65.. => {
            plain!(on, x, w, to, scale, rows, columns, linear_128x128_bf16, prepare_linear_128x128_bf16, [128, 128])
        }
        _ => plain!(on, x, w, to, scale, rows, columns, linear_64x128_bf16, prepare_linear_64x128_bf16, [64, 128]),
    }
}

/// A block does eight columns for all rows. `rt_linear_bf16_tc_decode_kernel`.
macro_rules! tall {
    ($on:ident, $x:ident, $w:ident, $to:ident, $rows:ident, $columns:ident, $name:ident, $prepare:ident,
     $threads:literal) => {{
        let On { kernels, stream, .. } = $on;
        let program = &kernels.moe.$name;
        program.$name(
            stream,
            &*kernels.two([$columns.div_ceil(8), 1], [$threads, 1], |shape| program.$prepare(shape))?,
            &*$x.of()?,
            &*stream.read($w, ..)?.of()?,
            &mut *$to.of()?,
            $rows as u32,
            $columns as u32,
            1.0,
        )?;
        Ok(())
    }};
}

/// Tiles of 64 rows and 128 columns. `rt_prefill_bf16_64x128_k64_opt_kernel`.
macro_rules! over {
    ($on:ident, $x:ident, $w:ident, $to:ident, $rows:ident, $columns:ident, $name:ident, $prepare:ident) => {{
        let On { kernels, stream, .. } = $on;
        let program = &kernels.attention.$name;
        let blocks = [$columns.div_ceil(128), $rows.div_ceil(64)];
        program.$name(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.$prepare(shape))?,
            &*$x.of()?,
            &*stream.read($w, ..)?.of()?,
            &mut *$to.of()?,
            $rows as u32,
            $columns as u32,
            HIDDEN as u32 / 64,
            1.0,
        )?;
        Ok(())
    }};
}

/// `plain` in decode passes, which have other kernels for up to 128 rows.
pub fn plain_few<T: Plain>(
    on: On<'_>, large: &mut Large, x: Read<'_, u16>, w: &Fixed<u16>, to: Write<'_, T>,
) -> Result<()> {
    let (rows, columns) = sizes(&x, w)?;
    macro_rules! launch {
        ($name:ident, $prepare:ident, $threads:literal) => {
            tall!(on, x, w, to, rows, columns, $name, $prepare, $threads)
        };
    }
    match (rows, columns) {
        (129.., _) | (_, ..8) => plain(on, large, x, w, to),
        (..=16, _) => launch!(decode_16, prepare_decode_16, 128),
        (..=32, _) => launch!(decode_32, prepare_decode_32, 128),
        (_, 128..) => over!(on, x, w, to, rows, columns, project_wide, prepare_project_wide),
        (..=64, _) => launch!(decode_64, prepare_decode_64, 128),
        (..=96, _) => launch!(decode_96, prepare_decode_96, 192),
        _ => launch!(decode_128, prepare_decode_128, 256),
    }
}

/// The same with a result in bf16, for a matrix that makes 128 numbers or more.
pub fn plain_few_rounded<T: Plain>(
    on: On<'_>, large: &mut Large, x: Read<'_, u16>, w: &Fixed<u16>, to: Write<'_, T>,
) -> Result<()> {
    let (rows, columns) = sizes(&x, w)?;
    check!(columns >= 128, "a product of {rows} rows with {columns} numbers in bf16");
    match rows {
        ..=16 => tall!(on, x, w, to, rows, columns, decode_16_bf16, prepare_decode_16_bf16, 128),
        ..=32 => tall!(on, x, w, to, rows, columns, decode_32_bf16, prepare_decode_32_bf16, 128),
        ..=128 => over!(on, x, w, to, rows, columns, project_narrow, prepare_project_narrow),
        _ => plain_rounded(on, large, x, w, to),
    }
}

/// A matrix that more than `FEW` rows are multiplied with.
#[derive(Clone, Copy)]
enum Matrix<'a> {
    Coded(&'a Fp8),
    Plain(&'a Fixed<u16>),
}

/// All of these, and the shapes of their products, still without a count of rows.
fn matrices<E>(weights: &Weights<E>) -> Vec<(Shape, Matrix<'_>)> {
    let coded = |of: &Fp8, reads| Shape { rows: 0, makes: of.weight.len() / reads, reads, coded: true, rounded: true };
    let mut all = Vec::new();
    for layer in &weights.layers {
        if let Some(engram) = &layer.engram {
            all.push((coded(&engram.table, LOOKED), Matrix::Coded(&engram.table)));
        }
        if let Some(chooser) = &layer.chooser {
            all.push((coded(&chooser.queries, QUERY), Matrix::Coded(&chooser.queries)));
        }
        if let Some(Compressor { keys, gate, .. }) = &layer.compressor {
            let (makes, rounded) = (keys.len() / HIDDEN, gate.is_none());
            all.push((Shape { rows: 0, makes, reads: HIDDEN, coded: false, rounded }, Matrix::Plain(keys)));
        }
    }
    all
}

/// The products of more than `FEW` rows, which cuBLASLt makes. `prewarm_prefill_cublaslt`.
///
/// It has a way for each count of rows that a rank may get. If one is missing the mover doesn't start: the original
/// goes on with a kernel of its own then, on this rank alone and with other bits.
pub struct Large {
    library: Library,
    /// For each kind of product the ways for `FEW + 1` rows, for one more, and so on.
    ways: Vec<(Shape, Vec<Way>)>,
    /// The scales of the matrices in tiles, and where the scales are that these come from.
    tiled: Vec<(CUdeviceptr, Fixed<u32>)>,
    /// Those of the rows.
    tiles: Buffer<u32>,
    room: Buffer<u8>,
}

/// The most rows that a rank multiplies with a matrix at once, if a pass has up to `most`: on TP4 its quarter of them,
/// and on non-TP4 (`Form::Many` without 4-way SP) all `most` rows. Those of the Engram come in blocks.
fn most_at_once(shape: &Shape, most: usize) -> usize {
    most_at_once_for_world(shape, most, RANKS)
}

fn most_at_once_for_world(shape: &Shape, most: usize, world_size: usize) -> usize {
    let own = if world_size == RANKS { most.div_ceil(RANKS) } else { most };
    if shape.reads == LOOKED { own.min(BLOCK) } else { own }
}

/// Puts the scales of so many rows into tiles. Each row of scales counts for `each` rows.
fn tile(
    on: On<'_>, shape: Shape, [rows, each]: [usize; 2], from: &Read<'_, u8>, to: &mut Write<'_, u32>,
) -> Result<()> {
    let (On { kernels, stream, .. }, blocks) = (on, shape.reads / SCALED);
    check!(from.len() == rows / each * blocks, "{} scales for {rows} rows of {blocks}", from.len());
    let program = &kernels.prefill.tile_scales;
    program.tile_scales(
        stream,
        &*kernels.one(to.len().div_ceil(256), 256, |shape| program.prepare_tile_scales(shape))?,
        from,
        to,
        rows as u32,
        blocks as u32,
        blocks.div_ceil(TILE[1]) as u32,
        each as u32,
    )?;
    Ok(())
}

/// The scales for a product with `matrix`: its own, which are among `tiled`, and those of the rows.
fn scales_of<'a>(
    on: On<'_>, shape: Shape, matrix: &Fp8, tiled: &'a [(CUdeviceptr, Fixed<u32>)], rows: &'a Buffer<u32>,
) -> Result<Scales<'a>> {
    let of = tiled.iter().find(|(from, _)| *from == matrix.scale.address());
    let (_, of) = of.ok_or_else(|| Error::new(format!("`{}` isn't in tiles", matrix.scale.name())))?;
    Ok(Scales { matrix: on.stream.read(of, ..)?, rows: on.stream.read(rows, ..shape.tiles(shape.rows))? })
}

impl Large {
    /// For passes of up to `most` rows.
    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>, most: usize) -> Result<Self> {
        let (stream, matrices) = (on.stream, matrices(weights));
        let world_size = weights.ranks;
        let coded = matrices.iter().map(|(shape, _)| shape).filter(|shape| shape.coded);
        let tiles = coded.map(|shape| shape.tiles(most_at_once_for_world(shape, most, world_size))).max();
        let mut all = Self {
            library: Library::load()?,
            ways: Vec::new(),
            tiled: Vec::new(),
            tiles: device.unwritten("d_large_scales", tiles.unwrap_or(0))?,
            room: device.unwritten("d_large_room", ROOM)?,
        };
        device.settle()?;
        for (shape, matrix) in matrices {
            let most = most_at_once_for_world(&shape, most, world_size);
            let scales = if let Matrix::Coded(matrix) = matrix {
                let name = format!("{}.tiles", matrix.scale.name());
                let mut tiled = device.unwritten(name, shape.tiles(shape.makes))?;
                let scales = stream.read(&matrix.scale, ..)?;
                tile(on, shape, [shape.makes, SCALED], &scales, &mut stream.write(&mut tiled, ..)?)?;
                stream.finish()?;
                all.tiled.push((matrix.scale.address(), tiled.fix()?));
                Some(scales_of(on, Shape { rows: most, ..shape }, matrix, &all.tiled, &all.tiles)?)
            } else {
                None
            };
            if all.ways.iter().all(|(kind, _)| *kind != shape) {
                let shapes = (FEW_AND_ONE..=most).map(|rows| Shape { rows, ..shape });
                let ways = shapes.map(|shape| all.library.way(shape, scales.as_ref())).collect::<Result<_>>()?;
                drop(scales);
                all.ways.push((shape, ways));
            }
        }
        Ok(all)
    }

    /// What the ranks compare, since all of them have to multiply the same way.
    pub fn chosen(&self) -> u64 {
        let settings = self.ways.iter().flat_map(|(_, ways)| ways).flat_map(|way| way.settings);
        let numbers = std::iter::once(self.library.version as u64).chain(settings.map(u64::from));
        numbers.fold(0xCBF2_9CE4_8422_2325, |sum, number| (sum ^ number).wrapping_mul(0x100_0000_01B3))
    }

    /// Multiplies. `x` are rows in fp8, with their scales, or in bf16.
    fn multiply<X: Plain, W: Plain, Y: Plain>(
        &mut self, on: On<'_>, shape: Shape, x: &Read<'_, X>, scales: Option<(&Read<'_, u8>, &Fp8)>,
        w: &Read<'_, W>, mut to: Write<'_, Y>,
    ) -> Result<()> {
        if let Some((scales, _)) = scales {
            let mut tiles = on.stream.write(&mut self.tiles, ..shape.tiles(shape.rows))?;
            tile(on, shape, [shape.rows, 1], scales, &mut tiles)?;
        }
        let kind = self.ways.iter_mut().find(|(kind, _)| *kind == Shape { rows: 0, ..shape });
        let way = kind.zip(shape.rows.checked_sub(FEW_AND_ONE)).and_then(|((_, ways), at)| ways.get_mut(at));
        let way = way.ok_or_else(|| {
            Error::new(format!("cuBLASLt wasn't asked at the start how to multiply {shape:?}"))
        })?;
        let scales = scales.map(|(_, matrix)| scales_of(on, shape, matrix, &self.tiled, &self.tiles)).transpose()?;
        let room = &mut on.stream.write(&mut self.room, ..)?;
        self.library.multiply(on.stream, way, w, x, scales.as_ref(), &mut to, room)
    }

    /// Whether cuBLASLt was pre-planned for this exact shape and row count.
    fn has_way(&self, shape: Shape) -> bool {
        let Some(at) = shape.rows.checked_sub(FEW_AND_ONE) else {
            return false;
        };
        self.ways
            .iter()
            .find(|(kind, _)| *kind == Shape { rows: 0, ..shape })
            .is_some_and(|(_, ways)| at < ways.len())
    }

    fn has_coded(&self, x: &Coded<'_>, w: &Part<'_>) -> bool {
        let Part { of, ref makes, ref reads, columns } = *w;
        *reads == (0..columns)
            && *makes == (0..of.weight.len() / columns)
            && x.columns == columns
            && self.has_way(Shape { rows: x.rows(), makes: makes.len(), reads: columns, coded: true, rounded: true })
    }

    fn has_plain(&self, rows: usize, makes: usize, rounded: bool) -> bool {
        self.has_way(Shape { rows, makes, reads: HIDDEN, coded: false, rounded })
    }

    /// `launch_prefill_rowsplit_mxfp8`. It would cut 8,192 rows and more into parts, which no rank ever has.
    fn coded<T: Plain>(&mut self, on: On<'_>, x: &Coded<'_>, w: &Part<'_>, to: Write<'_, T>) -> Result<()> {
        let Part { of, ref makes, ref reads, columns } = *w;
        check!(
            *reads == (0..columns) && *makes == (0..of.weight.len() / columns) && x.columns == columns,
            "cuBLASLt multiplies with all of `{}`, and not with {makes:?} of {reads:?}", of.weight.name()
        );
        let shape = Shape { rows: x.rows(), makes: makes.len(), reads: columns, coded: true, rounded: true };
        self.multiply(on, shape, &x.codes, Some((&x.scales, of)), &on.stream.read(&of.weight, ..)?, to)
    }

    /// `launch_prefill_rowsplit_bf16`.
    fn plain<T: Plain>(
        &mut self, on: On<'_>, x: &Read<'_, u16>, w: &Fixed<u16>, rounded: bool, to: Write<'_, T>,
    ) -> Result<()> {
        let (rows, makes) = sizes(x, w)?;
        let shape = Shape { rows, makes, reads: HIDDEN, coded: false, rounded };
        self.multiply(on, shape, x, None, &on.stream.read(w, ..)?, to)
    }

    /// Multiplies something with each setting that there is: the library loads a kernel only when it runs for the
    /// first time, and that takes long. Nobody needs what comes out.
    pub fn warm<E>(on: On<'_>, weights: &Weights<E>, rows: &mut Rows) -> Result<()> {
        let (stream, all) = (on.stream, matrices(weights));
        for (at, &(shape, matrix)) in all.iter().enumerate() {
            if all[..at].iter().any(|(other, _)| *other == shape) {
                continue;
            }
            let Some((_, ways)) = rows.large.ways.iter().find(|(kind, _)| *kind == shape) else { continue };
            let is_new = |at: usize| ways[..at].iter().all(|way| way.settings != ways[at].settings);
            let counts: Vec<_> = (0..ways.len()).filter(|&at| is_new(at)).map(|at| FEW_AND_ONE + at).collect();
            for count in counts {
                let bytes = count * shape.makes * if shape.rounded { 2 } else { 4 };
                let (to, numbers) = (stream.write(&mut rows.shared, ..bytes)?, count * shape.reads);
                match matrix {
                    Matrix::Coded(of) => {
                        let scales = stream.read(&rows.scales, ..numbers / SCALED)?;
                        let x = Coded::new(stream.read(&rows.codes, ..numbers)?, scales, shape.reads)?;
                        rows.large.coded(on, &x, &Part::all(of, shape.reads), to)?;
                    }
                    Matrix::Plain(of) => {
                        rows.large.plain(on, &stream.read(&rows.input, ..numbers)?, of, shape.rounded, to)?;
                    }
                }
            }
        }
        stream.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rank_has_a_quarter_of_the_rows() {
        let of = |reads, most| most_at_once(&Shape { rows: 0, makes: 512, reads, coded: true, rounded: true }, most);
        assert_eq!([16384, 4097, 4096].map(|most| of(QUERY, most)), [4096, 1025, 1024]);
        assert_eq!([16384, 9217, 9216, 8192].map(|most| of(LOOKED, most)), [2304, 2304, 2304, 2048]);
    }
}
