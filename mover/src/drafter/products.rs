//! A few rows in fp8 times a matrix, as the drafter launches it. `launch_linear_fp8_prequant` of
//! `src/runtime/07_linear_mxfp8.cuh`, with `tc_decode`.

use crate::check;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::memory::{Read, Write};
use crate::weights::Fp8;
use std::ops::Range;

/// A matrix, how long the rows are that it takes, and which of its columns are made.
pub struct Factor<'a> {
    pub table: &'a Fp8,
    pub looked: usize,
    pub columns: Range<usize>,
}

/// Launches one of the kernels. A block makes a tile of so many rows and columns.
macro_rules! product {
    ($on:ident, $launch:ident, $prepare:ident, $threads:literal, [$high:literal, $wide:literal],
     $of:ident, $rows:ident, $codes:ident, $scales:ident, $($to:ident),+) => {{
        let On { kernels, stream, .. } = $on;
        let program = &kernels.moe.$launch;
        // The kernels count what they look at in groups with a scale.
        let (made, looked) = ($of.columns.len(), ($of.looked / 32) as u32);
        let blocks = [made.div_ceil($wide), $rows.div_ceil($high)];
        program.$launch(
            stream,
            &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
            &*$codes.of()?,
            &*$scales,
            &*stream.read(&$of.table.weight, ..)?.of()?,
            &*stream.read(&$of.table.scale, ..)?,
            $(&mut *$to.of()?,)+
            $rows as u32,
            made as u32,
            looked,
            $of.columns.start as u32,
            0,
            looked,
            looked,
            0,
            made as u32,
            0,
            0,
        )?;
        Ok(())
    }};
}

/// Rows in bf16. With up to 1536 columns a tile has 16 of them, and otherwise 32.
pub fn multiply(
    on: On<'_>, of: Factor<'_>, rows: usize, codes: Read<'_, u8>, scales: Read<'_, u8>, to: Write<'_, u16>,
) -> Result<()> {
    check!(of.columns.len() <= 1536, "a product of {} columns for the drafter", of.columns.len());
    match rows {
        ..=16 => product!(on, decode_16x16_bf16, prepare_decode_16x16_bf16, 64, [16, 16], of, rows, codes, scales, to),
        17..=32 => {
            product!(on, decode_32x16_bf16, prepare_decode_32x16_bf16, 128, [32, 16], of, rows, codes, scales, to)
        }
        65..=96 => {
            product!(on, decode_96x16_bf16, prepare_decode_96x16_bf16, 384, [96, 16], of, rows, codes, scales, to)
        }
        33..=128 => {
            product!(on, decode_64x16_bf16, prepare_decode_64x16_bf16, 256, [64, 16], of, rows, codes, scales, to)
        }
        _ => Err(Error(format!("a product of {rows} rows for the drafter"))),
    }
}
