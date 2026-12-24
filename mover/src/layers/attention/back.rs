//! The first of two products that make a row of the outputs of its heads. Each eight heads have a matrix of their own.
//! `rt_prefill_mxfp8_128x128_k64_s3_kernel` and `rt_prefill_mxfp8_narrow_k64_s4_kernel` in
//! `src/runtime/25_attention.cuh`.

use super::JOINED;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Read, Write};
use crate::model::{HEAD_WIDTH, HEADS};
use crate::tiles::{self, GROUPS, Matrix};
use crate::weights::Fp8;
use std::ops::Range;

/// What a group reads and makes.
const READS: usize = HEADS / GROUPS * HEAD_WIDTH;
const MADE: usize = JOINED / GROUPS;
/// Up to so many rows the tiles are smaller, and from so many on the GPU fetches them by itself.
const NARROW: usize = 128;
pub const MAPPED: usize = 512;

/// For some of the groups, whose heads' outputs `x` has. It ends in fp8.
pub fn join(
    on: On<'_>, x: Read<'_, u8>, x_scales: Read<'_, u8>, matrix: &Fp8, groups: Range<usize>, to: Write<'_, u8>,
    mut to_scales: Write<'_, u8>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (reads, makes) = (groups.len() * READS, groups.len() * MADE);
    let m = x.len() / reads;
    if m >= MAPPED {
        return tiles::join_of(on, &Matrix::rows(x, x_scales, reads)?, matrix, groups, to, to_scales);
    }
    macro_rules! launch {
        ($name:ident, $shape:expr $(, $columns:expr)?) => {
            kernels.attention.$name.$name(
                stream,
                &*$shape,
                &*x.of()?,
                &*x_scales.of()?,
                &*stream.read(&matrix.weight, ..)?.of()?,
                &*stream.read(&matrix.scale, ..)?.of()?,
                &mut *to.of()?,
                &mut *to_scales,
                m as u32,
                $($columns as u32,)?
                (READS / 64) as u32,
                (reads / 64) as u32,
                (READS / 64) as u32,
                makes as u32,
                MADE as u32,
                (groups.start * MADE) as u32,
                MADE as u32,
            )?
        };
    }
    if m <= NARROW && groups.len() < GROUPS {
        let (program, blocks) = (&kernels.attention.project_groups_narrow, [MADE / 32, groups.len()]);
        let shape = kernels.two(blocks, [256, 1], |shape| program.prepare_project_groups_narrow(shape))?;
        launch!(project_groups_narrow, shape);
    } else {
        let blocks = [MADE / 128 * m.div_ceil(128), groups.len()];
        let program = &kernels.attention.project_groups;
        let shape = kernels.two(blocks, [256, 1], |shape| program.prepare_project_groups(shape))?;
        launch!(project_groups, shape, MADE);
    }
    Ok(())
}
