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
use crate::check;
use crate::packed::Packed;
use std::ops::Range;
use crate::model::{HIDDEN, QUERY, SCALED, halves};
use crate::pass::{Part, Pass, Text};
use crate::products::{self, Coded};
use crate::weights::Chooser;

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

/// The most rows for which there are kernels with packed weights, and the room that they have in shared memory for the
/// extra exponents of a tile, in words: for up to 16 rows, and for more. `z2b_mxfp8_decode_tide_sma_kernel` and
/// `z2b_mxfp8_decode_wide_allwarp_kernel`. For up to 16 rows ds41-fast ends at 648, and takes a kernel for plain
/// weights if a tile needs more. With the real weights all eight matrices do. The last room here is enough for any
/// matrix: a tile has 8 x 1280 exponents, a word has eight of them, and the kernel wants eight words more.
const PACKED: usize = 48;
const TIDE_ROOMS: [usize; 4] = [264, 456, 648, 1288];
const ROOMS: [usize; 2] = [648, 1608];

/// Whether there is room for the words that a tile of the matrix needs.
pub fn fits(packed: &Packed) -> Result<()> {
    check!(packed.most + 8 <= TIDE_ROOMS[3], "eight rows of a wq_b have {} words of extra exponents", packed.most);
    Ok(())
}

/// Where so many rows have their queries, of the `most` that there is room for.
fn made(m: usize, most: usize) -> Queries {
    let part = |start: usize, bytes: usize| most * start..most * start + m * bytes;
    Queries { coded: part(AT_CODED, CODED), counts: part(AT_COUNTS, COUNTS) }
}

/// The queries of up to eight rows of a decode pass and the weights of their heads, in one kernel.
/// `kv_search::launch_front`.
pub fn ask_at_once(
    on: On<'_>, chooser: &Chooser, m: usize, pass: &Pass, speeds: &Read<'_, f32>, rows: &mut Rows,
) -> Result<Queries> {
    /// Four blocks for the weights of the heads, and one for each 32 columns of the queries.
    const BLOCKS: usize = 4 + HEADS * WIDTH / 32;
    let On { kernels, stream, .. } = on;
    let queries = made(m, rows.scale.len());
    let ([], [coded, counts]) = stream.parts(&mut rows.shared, [], [queries.coded.clone(), queries.counts.clone()])?;
    let program = &kernels.attention.ask;
    program.ask(
        stream,
        &*kernels.one(BLOCKS, 128, |shape| program.prepare_ask(shape))?,
        &*stream.read(&rows.codes, ..m * QUERY)?.of()?,
        &*stream.read(&rows.scales, ..m * QUERY / SCALED)?.of()?,
        &*stream.read(&chooser.queries.weight, ..)?.of()?,
        &*stream.read(&chooser.queries.scale, ..)?.of()?,
        &*stream.read(&rows.input, ..m * HIDDEN)?.of()?,
        &*stream.read(&chooser.weights, ..)?.of()?,
        &*pass.read(stream, Part::Positions)?.of()?,
        &**speeds,
        &mut *coded.of()?,
        &mut *counts.of()?,
    )?;
    Ok(queries)
}

/// Makes the queries for the index in `Rows::shared`. Rows of a decode pass have the packed matrix for that.
pub fn ask(
    on: On<'_>, asks: &Choosing<'_>, few: Option<&Packed>, places: Places<'_>, speeds: &Read<'_, f32>, rows: &mut Rows,
) -> Result<Queries> {
    let On { kernels, stream, .. } = on;
    let (m, most) = (asks.rows.len(), rows.scale.len());
    let (plain, queries) = (most * AT_PLAIN..most * AT_PLAIN + m * PLAIN, made(m, most));
    let packed = few.filter(|_| m <= PACKED);
    if let Some(packed) = packed {
        multiply_packed(on, packed, &places.positions(stream, asks.rows.clone())?, speeds, plain.clone(), rows)?;
    } else {
        let codes = asks.codes..asks.codes + m * QUERY;
        let scales = stream.read(&rows.scales, codes.start / SCALED..codes.end / SCALED)?;
        let x = Coded::new(stream.read(&rows.codes, codes)?, scales, QUERY)?;
        let table = products::Part::all(&asks.chooser.queries, QUERY);
        let to = stream.write(&mut rows.shared, plain.clone())?;
        match few {
            Some(_) => products::few_rounded(on, &mut rows.large, &x, &table, to)?,
            None => products::rounded(on, &mut rows.large, &x, &table, to)?,
        }
    }
    if packed.is_none() {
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
    match few {
        Some(_) => products::plain_few(on, &mut rows.large, x, &asks.chooser.weights, to)?,
        None => products::plain(on, &mut rows.large, x, &asks.chooser.weights, to)?,
    }
    let program = &kernels.attention.scale_weights;
    program.scale_weights(
        stream,
        &*kernels.one((m * HEADS).div_ceil(256), 256, |shape| program.prepare_scale_weights(shape))?,
        &mut *stream.write(&mut rows.shared, queries.counts.clone())?.of()?,
    )?;
    Ok(queries)
}

/// The product with packed weights, for the first rows of `rows.codes`. The kernel also turns the last numbers of each
/// head.
fn multiply_packed(
    on: On<'_>, matrix: &Packed, positions: &Read<'_, i32>, speeds: &Read<'_, f32>, to: Range<usize>, rows: &mut Rows,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, n, k) = (positions.len(), (HEADS * WIDTH) as u32, QUERY as u32);
    macro_rules! launch {
        ($name:ident, $prepare:ident, $room:expr) => {{
            let (program, room) = (&kernels.moe.$name, $room.into_iter().find(|room| matrix.most + 8 <= *room));
            let room = room.unwrap_or(0) as u32;
            check!(room > 0, "eight rows of a wq_b have {} words of extra exponents", matrix.most);
            let blocks = [HEADS * WIDTH / 32, 1];
            program.$name(
                stream,
                &*kernels.two_sharing(blocks, [128, 1], 16 * room, |shape| program.$prepare(shape))?,
                &*stream.read(&rows.codes, ..m * QUERY)?.of()?,
                &*stream.read(&rows.scales, ..m * QUERY / SCALED)?,
                &*stream.read(&matrix.panels, ..)?,
                &*stream.read(&matrix.extra, ..)?,
                &*stream.read(&matrix.starts, ..)?,
                &*stream.nothing()?,
                &*stream.read(&matrix.scales, ..)?,
                matrix.frequent,
                k,
                1,
                true,
                &mut *stream.write(&mut rows.shared, to)?.of()?,
                true,
                m as u32,
                n,
                k,
                k,
                n,
                n,
                room,
                false,
                &*stream.nothing_mut::<u8>()?.shared()?,
                &*stream.nothing_mut::<u8>()?.shared()?,
                &*stream.nothing_mut::<u8>()?.shared()?,
                &*stream.nothing_mut::<u8>()?.shared()?,
                0,
                0,
                0,
                false,
                &**positions,
                &**speeds,
                WIDTH as u32,
                &mut *stream.nothing_mut()?,
                &mut *stream.nothing_mut()?,
                &*stream.nothing_mut::<u32>()?.shared()?,
                &*stream.nothing_mut::<u32>()?.shared()?,
            )?
        }};
    }
    match m {
        // With so little room six blocks fit into a processor, and not four.
        ..=8 if matrix.most + 8 <= TIDE_ROOMS[0] => {
            launch!(tide_8_dense_early, prepare_tide_8_dense_early, TIDE_ROOMS)
        }
        ..=8 => launch!(tide_8_early, prepare_tide_8_early, TIDE_ROOMS),
        ..=16 => launch!(tide_16_early, prepare_tide_16_early, TIDE_ROOMS),
        ..=32 => launch!(many_32, prepare_many_32, ROOMS),
        _ => launch!(many_48, prepare_many_48, ROOMS),
    }
    Ok(())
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
