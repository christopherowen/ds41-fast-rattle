//! Which 512 entries each row of a prompt reads. A row that is after no more than these reads all. Otherwise it has 32
//! queries for the index, which come from the same 1280 numbers as those of the heads, and a weight for each.
//! The part of `run_attention_sublayer` in `src/runtime/25_attention.cuh` for `is_index_source_layer`.

use super::search::{Places, Queries};
use super::Choosing;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{Rows, SHARED_SEARCH};
use crate::long::TOP;
use crate::long::mixes::of;
use crate::memory::{Buffer, Read};
use crate::model::{HIDDEN, QUERY, SCALED, halves};
use crate::pass::Text;
use crate::products::{self, Coded};

/// The index has 32 heads of 128 numbers for each row.
const HEADS: usize = 32;
const WIDTH: usize = 128;
/// The bytes of a row in `Rows::shared`: the queries in bf16, the same as e2m1 codes with their scales, and how much
/// each head counts. `d_iq`, `d_iq_packed` and `d_iw`.
const PLAIN: usize = HEADS * WIDTH * 2;
const CODED: usize = HEADS * (WIDTH / 2 + 4);
const COUNTS: usize = HEADS * 4;
/// Where they start, for each row that there is room for.
const AT_PLAIN: usize = SHARED_SEARCH;
const AT_CODED: usize = AT_PLAIN + PLAIN;
const AT_COUNTS: usize = AT_CODED + CODED;

/// Where rows that search put what they have chosen.
pub struct Chosen<'a> {
    pub tops: &'a mut Buffer<i32>,
    pub counts: &'a mut Buffer<u32>,
    /// The row of the first one there.
    pub at: usize,
    /// The blocks of entries that layer 20 has chosen for each row, or chooses now, and how many.
    pub blocks: &'a mut Buffer<i32>,
    pub block_counts: &'a mut Buffer<u32>,
    pub blocks_at: usize,
}

/// Makes the queries for the index in `Rows::shared`.
pub fn ask(
    on: On<'_>, asks: &Choosing<'_>, places: Places<'_>, speeds: &Read<'_, f32>, rows: &mut Rows,
) -> Result<Queries> {
    let On { kernels, stream, .. } = on;
    let (m, most) = (asks.rows.len(), rows.scale.len());
    let part = |start: usize, bytes: usize| most * start..most * start + m * bytes;
    let plain = part(AT_PLAIN, PLAIN);
    let queries = Queries { coded: part(AT_CODED, CODED), counts: part(AT_COUNTS, COUNTS) };
    {
        let codes = asks.codes..asks.codes + m * QUERY;
        let scales = stream.read(&rows.scales, codes.start / SCALED..codes.end / SCALED)?;
        let x = Coded::new(stream.read(&rows.codes, codes)?, scales, QUERY)?;
        let table = products::Part::all(&asks.chooser.queries, QUERY);
        products::rounded(on, &mut rows.large, &x, &table, stream.write(&mut rows.shared, plain.clone())?)?;
    }
    {
        let to = stream.write(&mut rows.shared, plain.clone())?;
        let positions = places.positions(stream, asks.rows.clone())?;
        let sizes = (m as u32, HEADS as u32, WIDTH as u32);
        if m > 128 {
            let program = &kernels.prefill.window;
            let shape = kernels.two([m.div_ceil(8), 1], [32, 8], |shape| program.prepare_turn_heads(shape))?;
            program.turn_heads(stream, &*shape, &mut *to.of()?, &*positions, &**speeds, sizes.0, sizes.1, sizes.2)?;
        } else {
            let program = &kernels.attention.rotate_head;
            let shape = kernels.two([HEADS, m], [32, 1], |shape| program.prepare_rotate_head(shape))?;
            let to = &mut *to.of()?;
            program.rotate_head(stream, &*shape, to, &*positions, &**speeds, sizes.0, sizes.1, sizes.2, 0)?;
        }
    }
    {
        let program = &kernels.attention.pack_queries;
        let ([plain], [coded]) = stream.parts(&mut rows.shared, [plain], [queries.coded.clone()])?;
        program.pack_queries(
            stream,
            &*kernels.one(m, 128, |shape| program.prepare_pack_queries(shape))?,
            &*plain.of()?,
            &mut *coded.of()?,
            &mut *stream.nothing_mut()?,
        )?;
    }
    let x = stream.read(&rows.input, asks.input * HIDDEN..(asks.input + m) * HIDDEN)?;
    let to = stream.write(&mut rows.shared, queries.counts.clone())?;
    products::plain(on, &mut rows.large, x, &asks.chooser.weights, to)?;
    let program = &kernels.attention.scale_weights;
    program.scale_weights(
        stream,
        &*kernels.one((m * HEADS).div_ceil(256), 256, |shape| program.prepare_scale_weights(shape))?,
        &mut *stream.write(&mut rows.shared, queries.counts.clone())?.of()?,
    )?;
    Ok(queries)
}

/// How many entries the last one of some rows can read.
pub fn entries(texts: &[Text], layer: usize) -> usize {
    let tokens = |text: &Text| (text.from + text.rows.len()) / if halves(layer) { 2 } else { 1 };
    texts.iter().map(tokens).max().unwrap_or(0)
}

/// Rows that read all entries before them. `rt_csa2_indexer_fast_small_ctx_kernel`.
pub fn all_of(on: On<'_>, positions: Read<'_, i32>, layer: usize, to: &mut Chosen<'_>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, at) = (positions.len(), to.at..to.at + positions.len());
    let positions = positions.of()?;
    let program = &kernels.draft_body.taps;
    let blocks = to.blocks_at..to.blocks_at + m;
    program.pick_all(
        stream,
        &*kernels.one(m, 256, |shape| program.prepare_pick_all(shape))?,
        &*positions,
        &mut *stream.write(to.tops, of(&at, TOP))?.of()?,
        &mut *stream.write(to.counts, at)?,
        &mut *stream.write(to.block_counts, blocks)?,
        layer as u32,
        if halves(layer) { 2 } else { 1 },
    )?;
    Ok(())
}
