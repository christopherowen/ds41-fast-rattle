//! How the source layers 2, 8 and 14 search among the compressed entries for a batch of a long prompt. Each rank
//! searches for its own rows, and nobody else needs what it finds.

use super::{Batch, TOP};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::attention::Attention;
use crate::layers::{Rows, SHARED_KEYS};
use crate::long::mixes::of;
use crate::memory::Write;
use crate::model::{HEAD_WIDTH, HIDDEN, SCALED, SOURCES};
use crate::not_ported;
use crate::pass::{Part, Pass};
use crate::slots::{Slots, TABLE};
use crate::weights::{Chooser, Fp8};
use std::ops::Range;

/// The index has 32 heads of 128 numbers for each row, which come from the 1280 that all queries are made of.
const HEADS: usize = 32;
const WIDTH: usize = 128;
const QUERY: usize = 1280;
/// The bytes of a row in `Rows::shared`: the queries in bf16, the same as e2m1 codes with their scales, and how much
/// each head counts. `d_iq`, `d_iq_packed` and `d_iw`.
const PLAIN: usize = HEADS * WIDTH * 2;
const CODED: usize = HEADS * (WIDTH / 2 + 4);
const COUNTS: usize = HEADS * 4;
/// Where they start, for each row that there is room for.
const AT_PLAIN: usize = SHARED_KEYS + 2 * HEAD_WIDTH;
const AT_CODED: usize = AT_PLAIN + PLAIN;
const AT_COUNTS: usize = AT_CODED + CODED;

/// What the search reads, in `Rows::shared`.
pub struct Queries {
    pub coded: Range<usize>,
    pub counts: Range<usize>,
}

impl Attention {
    /// Searches for each own row of the batch, and leaves in `tops`, `chosen` and `found` what it has chosen.
    /// The part of `run_mb_cqsp64_attn_mhc_router_pack` for `is_index_source_layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn choose_batch(
        &mut self, on: On<'_>, chooser: &Chooser, number: usize, batch: &Batch, slots: &Slots, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (own, m, most) = (&batch.own, batch.own.len(), rows.scale.len());
        let part = |start: usize, bytes: usize| most * start..most * start + m * bytes;
        let plain = part(AT_PLAIN, PLAIN);
        let queries = Queries { coded: part(AT_CODED, CODED), counts: part(AT_COUNTS, COUNTS) };
        multiply(on, &chooser.queries, rows, batch, plain.clone())?;

        let (window, program) = (&kernels.prefill.window, &kernels.attention.pack_queries);
        window.turn_heads(
            stream,
            &*kernels.two([m.div_ceil(8), 1], [32, 8], |shape| window.prepare_turn_heads(shape))?,
            &mut *stream.write(&mut rows.shared, plain.clone())?.of()?,
            &*pass.read_rows(stream, Part::Positions, own.clone())?.of()?,
            &*self.speeds_of(stream, number)?,
            m as u32,
            HEADS as u32,
            WIDTH as u32,
        )?;
        {
            let ([plain], [coded]) = stream.parts(&mut rows.shared, [plain], [queries.coded.clone()])?;
            let program = &kernels.attention.pack_queries;
            program.pack_queries(
                stream,
                &*kernels.one(m, 128, |shape| program.prepare_pack_queries(shape))?,
                &*plain.of()?,
                &mut *coded.of()?,
                &mut *stream.nothing_mut()?,
            )?;
        }
        let linear = &kernels.moe.linear_32x32;
        linear.linear_32x32(
            stream,
            &*kernels.two([1, m.div_ceil(32)], [256, 1], |shape| linear.prepare_linear_32x32(shape))?,
            &*stream.read(&rows.input, of(own, HIDDEN))?.of()?,
            &*stream.read(&chooser.weights, ..)?.of()?,
            &mut *stream.write(&mut rows.shared, queries.counts.clone())?.of()?,
            m as u32,
            HEADS as u32,
            1.0,
        )?;
        let program = &kernels.attention.scale_weights;
        program.scale_weights(
            stream,
            &*kernels.one((m * HEADS).div_ceil(256), 256, |shape| program.prepare_scale_weights(shape))?,
            &mut *stream.write(&mut rows.shared, queries.counts.clone())?.of()?,
        )?;

        let source = SOURCES.iter().position(|&source| source == number);
        let source = source.ok_or_else(|| Error::new(format!("layer {number} has no entries of its own")))?;
        self.search(on, own.clone(), number, &queries, slots, pass, rows)?;
        let program = &kernels.attention.find_entries;
        program.find_entries(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_find_entries(shape))?,
            &*stream.read(&self.tops, of(own, TOP))?,
            &*stream.read(&self.chosen, own.clone())?.of()?,
            &*pass.read_rows(stream, Part::Slots, own.clone())?.of()?,
            &*stream.read(&slots.tables, ..)?,
            &mut *stream.write(&mut self.found, of(&batch.packed, TOP))?,
            source as u32,
            TABLE as u32,
        )?;
        Ok(())
    }
}

/// The index's queries of the own rows, from their numbers in fp8. `launch_linear_fp8_prequant`.
fn multiply(on: On<'_>, table: &Fp8, rows: &mut Rows, batch: &Batch, to: Range<usize>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, n, groups) = (batch.own.len(), HEADS * WIDTH, (QUERY / SCALED) as u32);
    check!(m > 128, "a block of {m} rows");
    if m > 1024 {
        // cuBLASLt multiplies here, as in `engram.rs`.
        return not_ported!("a product of more than 1024 rows");
    }
    let to: Write<'_, u8> = stream.write(&mut rows.shared, to)?;
    let program = &kernels.moe.coded_128x128_bf16;
    program.coded_128x128_bf16(
        stream,
        &*kernels.two([n / 128, m.div_ceil(128)], [256, 1], |shape| program.prepare_coded_128x128_bf16(shape))?,
        &*stream.read(&rows.codes, batch.codes(QUERY))?.of()?,
        &*stream.read(&rows.scales, batch.scales(QUERY))?,
        &*stream.read(&table.weight, ..)?.of()?,
        &*stream.read(&table.scale, ..)?,
        &mut *to.of()?,
        m as u32,
        n as u32,
        groups,
        0,
        0,
        groups,
        groups,
        0,
        n as u32,
        0,
        0,
    )?;
    Ok(())
}
