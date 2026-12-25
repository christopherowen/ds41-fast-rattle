//! Rows in fp8 times a matrix, as the drafter launches it. `launch_linear_fp8_prequant` of
//! `src/runtime/07_linear_mxfp8.cuh`, those of `include/ds41_decode_fused.cuh`, and for up to 48 rows
//! `include/ds41_z2b_runtime_bridge.cuh`, whose weights are packed.

use crate::check;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Buffer, Read, Write};
use crate::model::{INNER, SCALED};
use crate::packed::Packed;
use crate::weights::{Fp8, Weights};
use std::ops::Range;

/// What the heads' queries are made of, and how long the results of a rank's heads are, before and after the first
/// matrix on the way back to a row. That one has two groups of rows on a rank, each for half of the results.
pub const QUERY: usize = 1280;
pub const OWN_HEADS: usize = 8192;
pub const JOINED: usize = 8192;
pub const OWN_JOINED: usize = 2048;
pub const GROUPS: usize = 2;
/// How long the rows of that matrix are, and how many of them a group has.
pub const GROUP: usize = OWN_HEADS / GROUPS;
pub const MADE: usize = OWN_JOINED / GROUPS;

/// Up to so many rows go through the packed matrices.
pub const PACKED: usize = 48;
/// Room in shared memory for the extra exponents of a tile, in words. The kernels leave eight more than a tile needs.
const ROOMS: [usize; 2] = [648, 1608];
/// The same for the queries of up to 16 rows, and for the way back. For the queries ds41-fast ends at 648, and takes a
/// kernel for plain weights if a tile needs more, as two of the real matrices do. The last room here is enough for any
/// matrix: a tile has 8 x 1280 exponents, and a word has eight of them.
const TIDE_ROOMS: [usize; 4] = [264, 456, 648, 1288];
const CODES_ROOMS: [usize; 3] = [648, 1288, 1608];
/// Words of a block that goes around in less room, whatever a tile has. `kRingWords`.
const CIRCLE: usize = 256;

/// The packed matrices of a layer, or this rank's part of them.
pub struct Packs {
    pub up: Packed,
    pub join: Packed,
    pub out: Packed,
    pub shared: Packed,
}

impl Packs {
    pub fn new(device: &Device, on: On<'_>, weights: &Weights, number: usize) -> Result<Self> {
        let (layer, rank, name) = (&weights.draft.layers[number], weights.rank, format!("mtp.{number}"));
        let of = |part: &str| format!("{name}.{part}");
        let attention = &layer.attention;
        let up = own_rows(&attention.up, rank * OWN_HEADS..(rank + 1) * OWN_HEADS, QUERY)?;
        let join = own_rows(&attention.join, rank * OWN_JOINED..(rank + 1) * OWN_JOINED, GROUP)?;
        let own = rank * OWN_JOINED..(rank + 1) * OWN_JOINED;
        let packs = Self {
            up: Packed::new(device, on, &of("attn.wq_b"), &up, QUERY)?,
            join: Packed::new(device, on, &of("attn.wo_a"), &join, GROUP)?,
            out: Packed::of_columns(device, on, &of("attn.wo_b"), &attention.out, JOINED, own)?,
            shared: Packed::new(device, on, &of("ffn.shared_experts.w2"), &layer.forward.shared.w2, INNER)?,
        };
        check!(packs.up.most + 8 <= TIDE_ROOMS[3], "`{name}` has {} words of extra exponents in `wq_b`", packs.up.most);
        // The original goes on with this matrix as it was, and only this rank would.
        check!(packs.join.most + 8 <= CODES_ROOMS[2], "`{name}` has {} of them in `wo_a`", packs.join.most);
        Ok(packs)
    }
}

/// Some rows of a matrix, which keep its name.
fn own_rows(of: &Fp8, rows: Range<usize>, columns: usize) -> Result<Fp8> {
    let scales = rows.start / SCALED * columns / SCALED..rows.end / SCALED * columns / SCALED;
    let weight = of.weight.part(of.weight.name(), rows.start * columns..rows.end * columns)?;
    Ok(Fp8 { weight, scale: of.scale.part(of.scale.name(), scales)? })
}

/// Rows in fp8, with a scale for each 32 numbers.
pub struct Coded<'a> {
    pub codes: Read<'a, u8>,
    pub scales: Read<'a, u8>,
}

/// Where a product finds its numbers. Each group multiplies its own part of a row with its own rows of the matrix.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub rows: usize,
    /// The numbers of a row that a group makes and looks at.
    pub made: usize,
    pub looked: usize,
    pub groups: usize,
    /// The first row and column of the matrix, and how many columns it has.
    pub row: usize,
    pub column: usize,
    pub columns: usize,
}

impl Sizes {
    /// All of a row times all of the matrix.
    pub fn whole(rows: usize, made: usize, looked: usize) -> Self {
        Self { rows, made, looked, groups: 1, row: 0, column: 0, columns: looked }
    }

    /// Whether there are so few tiles that they have 64 rows and columns, and not 128. `launch_linear_fp8_prequant`.
    pub fn is_small(self) -> bool {
        self.made < 128 || self.made.div_ceil(128) * self.rows.div_ceil(128) * self.groups < 36
    }
}

/// Launches a kernel whose blocks make tiles of so many columns and rows.
macro_rules! product {
    ($on:expr, $krate:ident.$name:ident, $prepare:ident, [$wide:literal, $high:literal], $threads:literal, $x:expr,
     $table:expr, $sizes:expr, [$($to:expr),*] $(, $last:expr)*) => {{
        use $crate::{drafter::products as own, kernels::On, model::SCALED, weights::Fp8};
        let (On { kernels, stream, .. }, x, table, sizes): (_, own::Coded<'_>, &Fp8, own::Sizes) =
            ($on, $x, $table, $sizes);
        let program = &kernels.$krate.$name;
        let blocks = [sizes.made.div_ceil($wide), sizes.rows.div_ceil($high) * sizes.groups];
        // Between two groups there is nothing if there is one. What the kernels look at is counted in scales.
        let next = |numbers: usize| if sizes.groups > 1 { numbers as u32 } else { 0 };
        let looked = sizes.looked / SCALED;
        program.$name(
            stream,
            &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
            &*x.codes.of()?,
            &*x.scales.of()?,
            &*stream.read(&table.weight, ..)?.of()?,
            &*stream.read(&table.scale, ..)?.of()?,
            $($to,)*
            sizes.rows as u32,
            sizes.made as u32,
            looked as u32,
            sizes.row as u32,
            (sizes.column / SCALED) as u32,
            (sizes.columns / SCALED) as u32,
            (looked * sizes.groups) as u32,
            next(looked),
            (sizes.made * sizes.groups) as u32,
            next(sizes.made),
            next(sizes.made),
            $($last,)*
        )?
    }};
}
pub(super) use product;

/// Rows in bf16 for the keys, of which `made` numbers are fewer than 1537.
pub fn multiply(on: On<'_>, x: Coded<'_>, table: &Fp8, sizes: Sizes, to: Write<'_, u16>) -> Result<()> {
    check!(sizes.made <= 1536 && sizes.rows <= 128, "a product of {sizes:?} for the drafter's keys");
    let mut to = to.of()?;
    match sizes.rows {
        ..=16 => product!(on, moe.decode_16x16_bf16, prepare_decode_16x16_bf16, [16, 16], 64, x, table, sizes,
                          [&mut *to]),
        17..=32 => product!(on, moe.decode_32x16_bf16, prepare_decode_32x16_bf16, [16, 32], 128, x, table, sizes,
                            [&mut *to]),
        65..=96 => product!(on, moe.decode_96x16_bf16, prepare_decode_96x16_bf16, [16, 96], 384, x, table, sizes,
                            [&mut *to]),
        _ => product!(on, moe.decode_64x16_bf16, prepare_decode_64x16_bf16, [16, 64], 256, x, table, sizes,
                      [&mut *to]),
    }
    Ok(())
}

/// Rows in bf16 for more than 128 rows. `rt_linear_mxfp8_mma_tiled_kernel`.
pub fn multiply_wide(on: On<'_>, x: Coded<'_>, table: &Fp8, sizes: Sizes, to: Write<'_, u8>) -> Result<()> {
    let mut to = to.of()?;
    if sizes.is_small() {
        product!(on, moe.coded_64x64_bf16, prepare_coded_64x64_bf16, [64, 64], 256, x, table, sizes, [&mut *to]);
    } else {
        product!(on, moe.coded_128x128_bf16, prepare_coded_128x128_bf16, [128, 128], 256, x, table, sizes, [&mut *to]);
    }
    Ok(())
}

/// Launches a kernel for a packed matrix. Its results go to `$to`, which is empty if they are to be fp8 again, or into
/// the ring's memory.
macro_rules! packed {
    ($on:expr, $name:ident, $prepare:ident, [$wide:literal], $threads:literal, $x:expr, $table:expr, $sizes:expr,
     $room:expr, $sent:expr, [$bf16:expr, $to:expr] $(, $last:expr)*) => {{
        use $crate::{drafter::products as own, kernels::On, packed::Packed, ring::Way};
        let (On { kernels, stream, ring, .. }, x, table, sizes): (_, own::Coded<'_>, &Packed, own::Sizes) =
            ($on, $x, $table, $sizes);
        let (program, (room, turning), sent): (_, (usize, bool), Option<Way>) = (&kernels.moe.$name, $room, $sent);
        let blocks = [sizes.made / $wide, sizes.groups];
        // Each warp has a room of its own.
        let bytes = ($threads / 32 * 4 * room) as u32;
        let memory = sent.map(|_| ring.memory()).transpose()?;
        let nothing = || stream.nothing_mut::<u8>();
        program.$name(
            stream,
            &*kernels.two_sharing(blocks, [$threads, 1], bytes, |shape| program.$prepare(shape))?,
            &*x.codes.of()?,
            &*x.scales,
            &*stream.read(&table.panels, ..)?,
            &*stream.read(&table.extra, ..)?,
            &*stream.read(&table.starts, ..)?,
            &*stream.nothing()?,
            &*stream.read(&table.scales, ..)?,
            table.frequent,
            sizes.looked as u32,
            1,
            true,
            $to,
            $bf16,
            sizes.rows as u32,
            sizes.made as u32,
            (sizes.looked * sizes.groups) as u32,
            sizes.looked as u32,
            (sizes.made * sizes.groups) as u32,
            sizes.made as u32,
            room as u32,
            turning,
            &*memory.as_ref().map_or_else(|| nothing()?.shared(), |memory| memory.control())?,
            &*memory.as_ref().map_or_else(|| nothing()?.shared(), |memory| memory.state())?,
            &*memory.as_ref().map_or_else(|| nothing()?.shared(), |memory| memory.waves())?,
            &*memory.as_ref().map_or_else(|| nothing()?.shared(), |memory| memory.slab())?,
            0,
            sent.map_or(0, |way| way.op),
            sent.map_or(0, |way| way.flags),
            sent.is_some(),
            $($last,)*
        )?
    }};
}
pub(super) use packed;

/// The room for the extra exponents of a tile, or `CIRCLE` if a block has to go around in it.
pub fn room(of: &Packed) -> (usize, bool) {
    match ROOMS.into_iter().find(|room| of.most + 8 <= *room) {
        Some(room) => (room, false),
        None => (CIRCLE, true),
    }
}

/// The same for the queries of up to 16 rows, and for the first matrix on the way back. `Packs::new` has seen that it
/// is enough.
pub fn tide_room(of: &Packed) -> (usize, bool) {
    (TIDE_ROOMS.into_iter().find(|room| of.most + 8 <= *room).unwrap_or(TIDE_ROOMS[3]), false)
}

pub fn codes_room(of: &Packed) -> usize {
    CODES_ROOMS.into_iter().find(|room| of.most + 8 <= *room).unwrap_or(CODES_ROOMS[2])
}

/// The first `count` rows of `width` numbers.
pub fn coded<'a>(
    on: On<'_>, codes: &'a Buffer<u8>, scales: &'a Buffer<u8>, count: usize, width: usize,
) -> Result<Coded<'a>> {
    let numbers = count * width;
    Ok(Coded { codes: on.stream.read(codes, ..numbers)?, scales: on.stream.read(scales, ..numbers / SCALED)? })
}
