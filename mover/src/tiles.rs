//! Products of matrices in fp8 that the GPU copies into shared memory tile by tile, without its threads.
//! `include/ds41_prefill_tma.cuh`.
//!
//! Such a kernel takes a description of the matrix with its address in it. The compiler can't see that the memory is
//! still there and that nobody writes it, so these launches are `unsafe`. The functions here are safe, since they hold
//! the parts of the buffers that the descriptions are of, until the launch is on its stream.

use crate::check;
use crate::error::{During, Result};
use crate::kernels::On;
use crate::memory::{Read, Write};
use crate::model::{HEAD_WIDTH, HEADS, HIDDEN, SCALED};
use crate::weights::Fp8;
use cuda_core::IntoResult;
use cuda_core::sys;
use cuda_device::tma::TmaDescriptor;
use std::ops::Range;

/// The rows of `x` that a block takes, with any of these kernels.
const ROWS: usize = 128;
/// The queries' and the heads' inner widths.
const QUERY: usize = 1280;
const JOINED: usize = 8192;
/// The heads in groups of eight, each of which has a matrix of its own on the way back.
pub const GROUPS: usize = 8;

/// What a kernel copies at once from a matrix of bytes into shared memory.
#[derive(Clone, Copy)]
pub struct Tile {
    /// As many bytes lie together in shared memory: 32, 64 or 128.
    pub columns: u32,
    pub rows: u32,
    /// How many bytes the L2 cache fetches at a time: 128 or 256, or 0 if only those that are asked for.
    pub fetch: u32,
}

impl Tile {
    /// The description of a matrix that the GPU's copies take. `encode_tma_2d_u8_raw`.
    pub fn of(self, address: u64, rows: usize, columns: usize) -> Result<[u64; 16]> {
        check!(address.is_multiple_of(16) && columns.is_multiple_of(16), "tiles need rows that start at 16 bytes");
        let (size, stride) = ([columns as u64, rows as u64], [columns as u64]);
        let (tile, step) = ([self.columns, self.rows], [1u32, 1]);
        let together = match self.columns {
            32 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_32B,
            64 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B,
            _ => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
        };
        let fetch = match self.fetch {
            0 => sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
            128 => sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _ => sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        };
        // SAFETY: it is 128 bytes of plain numbers, for which zeros are fine.
        let mut map: sys::CUtensorMap = unsafe { std::mem::zeroed() };
        // SAFETY: the arrays have two elements each, as many as there are dimensions, or one for the only stride. The
        // address is that of a matrix of this size.
        unsafe {
            sys::cuTensorMapEncodeTiled(
                &mut map,
                sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                address as *mut std::ffi::c_void,
                size.as_ptr(),
                stride.as_ptr(),
                tile.as_ptr(),
                step.as_ptr(),
                sys::CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
                together,
                fetch,
                sys::CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        }
        .result()
        .during("describe the tiles of a matrix")?;
        // SAFETY: both are 128 bytes, and any numbers are fine.
        Ok(unsafe { std::mem::transmute::<sys::CUtensorMap, [u64; 16]>(map) })
    }
}

/// A matrix in fp8 for a launch. Rows of a pass have a scale for each 32 numbers, and weights one for each 32 x 32.
pub struct Matrix<'a> {
    codes: Read<'a, u8>,
    scales: Read<'a, u16>,
    rows: usize,
    columns: usize,
}

impl<'a> Matrix<'a> {
    /// Rows of a pass.
    pub fn rows(codes: Read<'a, u8>, scales: Read<'a, u8>, columns: usize) -> Result<Self> {
        let rows = codes.len() / columns;
        check!(rows > 0 && codes.len() == rows * columns, "{} codes aren't rows of {columns}", codes.len());
        check!(scales.len() * SCALED == codes.len(), "{} scales for {} codes", scales.len(), codes.len());
        Ok(Self { codes, scales: scales.of()?, rows, columns })
    }

    fn weights(on: On<'_>, of: &'a Fp8, rows: usize, columns: usize) -> Result<Self> {
        let (codes, scales) = (on.stream.read(&of.weight, ..)?, on.stream.read(&of.scale, ..)?);
        check!(codes.len() == rows * columns, "`{}` isn't {rows} x {columns}", of.weight.name());
        check!(scales.len() * SCALED * SCALED == codes.len(), "`{}` has other scales", of.weight.name());
        Ok(Self { codes, scales: scales.of()?, rows, columns })
    }

    /// Only its first rows, for a kernel that needs no others.
    fn until(self, rows: usize) -> Self {
        Self { rows: self.rows.min(rows), ..self }
    }

    fn tiles(&self, tile: Tile) -> Result<TmaDescriptor> {
        let words = tile.of(self.codes.cu_deviceptr(), self.rows, self.columns)?;
        // SAFETY: the driver has made these words. The matrix that they describe is all of `codes`.
        Ok(unsafe { TmaDescriptor::from_raw_words(words) })
    }
}

/// How many blocks do `rows` rows.
fn high(rows: usize) -> usize {
    rows.div_ceil(ROWS)
}

/// Rows times two matrices at once: `down` makes the 1280 numbers from which the queries come, and `keys` the row's own
/// 512. The results are bf16. `try_launch_wq_a_wkv_tma`.
pub fn two(
    on: On<'_>, x: &Matrix<'_>, down: &Fp8, keys: &Fp8, to: Write<'_, u8>, to_keys: Write<'_, u8>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let m = x.rows;
    check!(x.columns == HIDDEN, "rows of {} numbers", x.columns);
    let (down, keys) = (Matrix::weights(on, down, QUERY, HIDDEN)?, Matrix::weights(on, keys, HEAD_WIDTH, HIDDEN)?);
    let (mut to, mut to_keys) = (to.of()?, to_keys.of()?);
    let sizes = (m as u32, QUERY as u32, HEAD_WIDTH as u32, HIDDEN as u32);
    let wide = m >= 2048;
    macro_rules! launch {
        ($launch:ident, $prepare:ident, $columns:literal, $bytes:literal, $x:expr, $w:expr) => {{
            let blocks = [(QUERY + HEAD_WIDTH) / $columns, high(m)];
            let program = &kernels.prefill.$launch;
            let shape = kernels.two_sharing(blocks, [256, 1], $bytes, |shape| program.$prepare(shape))?;
            let (x_tiles, down_tiles, keys_tiles) = (x.tiles($x)?, down.tiles($w)?, keys.tiles($w)?);
            // SAFETY: the descriptions are of parts that `x`, `down` and `keys` hold for reading on this stream.
            // Until the stream has done this, `Order` lets nobody write them, and nobody gives their memory back.
            unsafe {
                program.$launch(
                    stream, &*shape, x_tiles, down_tiles, keys_tiles, &*x.scales, &*down.scales, &*keys.scales,
                    &mut *to, &mut *to_keys, sizes.0, sizes.1, sizes.2, sizes.3,
                )
            }?;
        }};
    }
    if wide {
        let (x, w) = (Tile { columns: 128, rows: 128, fetch: 128 }, Tile { columns: 128, rows: 256, fetch: 128 });
        launch!(mapped_two_wide, prepare_mapped_two_wide, 256, 99456, x, w);
    } else {
        let tile = Tile { columns: 64, rows: 128, fetch: 128 };
        launch!(mapped_two, prepare_mapped_two, 128, 50048, tile, tile);
    }
    Ok(())
}

/// The queries of all heads in bf16, from 1280 numbers of each row. The end of each query is turned by the row's
/// position. `try_launch_wq_b_rope_tma`.
pub fn queries(
    on: On<'_>, x: &Matrix<'_>, up: &Fp8, to: Write<'_, u8>, positions: &Read<'_, i32>, speeds: &Read<'_, f32>,
) -> Result<()> {
    queries_of(on, x, up, 0..HEADS, to, positions, speeds)
}

/// The same for some heads.
pub fn queries_of(
    on: On<'_>, x: &Matrix<'_>, up: &Fp8, heads: Range<usize>, to: Write<'_, u8>, positions: &Read<'_, i32>,
    speeds: &Read<'_, f32>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, n) = (x.rows, heads.len() * HEAD_WIDTH);
    check!(x.columns == QUERY && positions.len() == m, "{} positions for {m} rows of {}", positions.len(), x.columns);
    let up_rows = up.weight.len() / QUERY;
    check!(heads.end * HEAD_WIDTH <= up_rows, "there are no heads {heads:?} in {up_rows} rows");
    let up = Matrix::weights(on, up, up_rows, QUERY)?.until(heads.end * HEAD_WIDTH);
    let program = &kernels.prefill.mapped;
    let blocks = [n / 128, high(m)];
    let shape = kernels.two_sharing(blocks, [256, 1], 50048, |shape| program.prepare_mapped_queries(shape))?;
    let tile = Tile { columns: 64, rows: 128, fetch: 128 };
    let (x_tiles, up_tiles) = (x.tiles(tile)?, up.tiles(tile)?);
    // SAFETY: as in `two`, of `x` and `up`.
    unsafe {
        program.mapped_queries(
            stream, &*shape, x_tiles, up_tiles, &*x.scales, &*up.scales, &mut *to.of()?, m as u32, n as u32,
            QUERY as u32, (heads.start * HEAD_WIDTH) as u32, &**positions, &**speeds,
        )
    }?;
    Ok(())
}

/// The outputs of all heads times the first matrix on the way back to a row, in eight groups. The result is fp8 again.
/// `try_launch_wo_a_quant_tma`.
pub fn join(on: On<'_>, x: &Matrix<'_>, join: &Fp8, codes: Write<'_, u8>, scales: Write<'_, u8>) -> Result<()> {
    join_of(on, x, join, 0..GROUPS, codes, scales)
}

/// The same for some groups, with the outputs of their heads alone.
pub fn join_of(
    on: On<'_>, x: &Matrix<'_>, join: &Fp8, groups: Range<usize>, codes: Write<'_, u8>, mut scales: Write<'_, u8>,
) -> Result<()> {
    const COLUMNS: usize = HEADS * HEAD_WIDTH / GROUPS;
    const MADE: usize = JOINED / GROUPS;
    let On { kernels, stream, .. } = on;
    let m = x.rows;
    check!(x.columns == groups.len() * COLUMNS, "rows of {} numbers", x.columns);
    let join_rows = join.weight.len() / COLUMNS;
    check!(groups.end * MADE <= join_rows, "there are no groups {groups:?} in {join_rows} rows");
    let join = Matrix::weights(on, join, join_rows, COLUMNS)?.until(groups.end * MADE);
    let program = &kernels.prefill.mapped;
    let blocks = [MADE / 256, high(m) * groups.len()];
    let shape = kernels.two_sharing(blocks, [256, 1], 99456, |shape| program.prepare_mapped_codes(shape))?;
    let x_tiles = x.tiles(Tile { columns: 128, rows: 128, fetch: 128 })?;
    let join_tiles = join.tiles(Tile { columns: 128, rows: 256, fetch: 128 })?;
    let (columns, made) = (COLUMNS as u32, MADE as u32);
    // SAFETY: as in `two`, of `x` and `join`.
    unsafe {
        program.mapped_codes(
            stream, &*shape, x_tiles, join_tiles, &*x.scales, &*join.scales, &mut *codes.of()?, &mut *scales,
            m as u32, made, columns, (groups.start * MADE) as u32, x.columns as u32, columns,
            (groups.len() * MADE) as u32, made, made, high(m) as u32,
        )
    }?;
    Ok(())
}

/// The second matrix on the way back to a row. The product is the sum of four, as four ranks would make it, so that it
/// is the same in every form of a pass. The result is bf16. `try_launch_wob_canon4_tma`.
pub fn sum(on: On<'_>, x: &Matrix<'_>, out: &Fp8, to: Write<'_, u16>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let m = x.rows;
    check!(x.columns == JOINED, "rows of {} numbers", x.columns);
    let out = Matrix::weights(on, out, HIDDEN, JOINED)?;
    let program = &kernels.prefill.mapped_sums;
    let blocks = [HIDDEN / 128, high(m)];
    let shape = kernels.two_sharing(blocks, [256, 1], 66688, |shape| program.prepare_mapped_sum(shape))?;
    let tile = Tile { columns: 128, rows: 128, fetch: 256 };
    let (x_tiles, out_tiles) = (x.tiles(tile)?, out.tiles(tile)?);
    let (part, scales) = (JOINED / 4, JOINED / SCALED);
    // SAFETY: as in `two`, of `x` and `out`.
    unsafe {
        program.mapped_sum(
            stream, &*shape, x_tiles, out_tiles, &*x.scales, &*out.scales, &mut *to.of()?, m as u32, HIDDEN as u32,
            part as u32, scales as u32, (scales / 4) as u64, JOINED as u32, HIDDEN as u32,
        )
    }?;
    Ok(())
}

/// Persistent CTA count and scratch bytes (`6.0 MiB`) required by 3-stage warp-specialized TMA `sum_kept`.
pub const SUM_KEPT_BLOCKS: usize = 48;
pub const SUM_KEPT_SCRATCH_BYTES: usize = SUM_KEPT_BLOCKS * 16_384 * size_of::<[f32; 2]>();

/// 3-stage warp-specialized TMA `wo_b` (`rt_tma_ws_wob_128x128_k128_s3_6mb_kernel`, dedicated TMA producer
/// warp 8, 48 persistent CTAs, `evict_last` L2 weight pinning) using caller-provided `6.0 MiB` `kept` scratch.
pub fn sum_kept(
    on: On<'_>, x: &Matrix<'_>, out: &Fp8, to: Write<'_, u16>, mut kept: Write<'_, [f32; 2]>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let m = x.rows;
    check!(x.columns == JOINED, "rows of {} numbers", x.columns);
    check!(kept.len() >= SUM_KEPT_BLOCKS * 16_384, "sum_kept scratch too small: {}", kept.len());
    let out = Matrix::weights(on, out, HIDDEN, JOINED)?;
    let program = &kernels.prefill.mapped_sums;
    let shape = kernels.one_sharing(SUM_KEPT_BLOCKS, 288, 99968, |shape| program.prepare_mapped_sum_kept(shape))?;
    let tile = Tile { columns: 128, rows: 128, fetch: 256 };
    let (x_tiles, out_tiles) = (x.tiles(tile)?, out.tiles(tile)?);
    let (part, scales) = (JOINED / 4, JOINED / SCALED);
    // SAFETY: as in `two`, of `x` and `out`.
    unsafe {
        program.mapped_sum_kept(
            stream, &*shape, x_tiles, out_tiles, &*x.scales, &*out.scales, &mut *to.of()?, &mut *kept, m as u32,
            HIDDEN as u32, part as u32, scales as u32, (scales / 4) as u64, JOINED as u32, HIDDEN as u32,
        )
    }?;
    Ok(())
}
