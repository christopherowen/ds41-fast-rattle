//! Attention for rows that every rank has: each does a quarter of the heads, and the ring adds up what the four have
//! made of theirs. The part of `run_attention_sublayer` in `src/runtime/25_attention.cuh` for `force_prefill_kernels`
//! without `sp_active`.

use super::index;
use super::{Attention, Choosing, QUERY, SCORE, Shard, Spread, To, back, from_zero, source_for};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{EPSILON, Halves, Rows, SHARED_JOINED, SHARED_KEYS, SHARED_QUERIES};
use crate::long::TOP;
use crate::long::mixes::of;
use crate::memory::{Buffer, Read, Write};
use crate::model::{HEAD_WIDTH, HIDDEN, LAYERS, SCALED, WINDOW};
use crate::pass::{Part, Pass};
use crate::products::{self, Coded};
use crate::slots::{Slots, TABLE};
use crate::tiles::{self, Matrix};
use crate::weights::{self, Weights};
use std::ops::Range;

/// From so many rows on the GPU copies tiles of the matrices into shared memory by itself, and up to so many the
/// kernels have smaller tiles.
const MAPPED: usize = 512;
const NARROW: usize = 128;

impl Attention {
    /// From `rows.codes`, and from `rows.input` in layers that make entries or choose some, to `rows.output`.
    pub(super) fn run_whole<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (number, layer, rank) = (half.layer, &weights.layers[half.layer], weights.rank);
        let (m, kept, before) = (half.rows(), half.kept(), half.first - half.from);
        let own = &layer.attention;
        let shard = Shard::of(rank, weights.ranks, own)?;
        let most = rows.scale.len();
        let queries = most * SHARED_QUERIES..most * SHARED_QUERIES + kept * 2 * QUERY;
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        if kept == m {
            let ([], [to, to_keys]) = stream.parts(&mut rows.shared, [], [queries.clone(), keys.clone()])?;
            let codes = stream.read(&rows.codes, ..m * HIDDEN)?;
            down(on, own, codes, stream.read(&rows.scales, ..m * HIDDEN / SCALED)?, to, to_keys)?;
        } else {
            let to = stream.write(&mut rows.shared, keys.clone())?;
            let x = coded(on, &rows.codes, &rows.scales, 0..m)?;
            products::rounded(on, &mut rows.large, &x, &products::Part::all(&own.keys, HIDDEN), to)?;
        }
        let program = &kernels.attention.norm_window;
        program.norm_window(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_norm_window(shape))?,
            &mut *stream.write(&mut rows.shared, keys.clone())?.of()?,
            &*stream.nothing()?,
            &*stream.read(&own.key_norm, ..)?,
            &*pass.read_rows(stream, Part::Positions, half.from..half.end)?.of()?,
            &*self.speeds_of(stream, number)?,
            m as u32,
            EPSILON,
        )?;
        if kept == 0 {
            return keep_window(on, half, keys, slots, pass, rows);
        }
        if kept < m {
            let to = stream.write(&mut rows.shared, queries.clone())?;
            let x = coded(on, &rows.codes, &rows.scales, before..m)?;
            products::rounded(on, &mut rows.large, &x, &products::Part::all(&own.down, HIDDEN), to)?;
        }
        let program = &kernels.attention.norm_and_fp8;
        program.norm_and_fp8(
            stream,
            &*kernels.one(kept, 256, |shape| program.prepare_norm_and_fp8(shape))?,
            &mut *stream.write(&mut rows.shared, queries)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&own.query_norm, ..)?,
            &mut *stream.write(&mut rows.codes, ..kept * QUERY)?.of()?,
            &mut *stream.write(&mut rows.scales, ..kept * QUERY / SCALED)?,
            kept as u32,
            EPSILON,
        )?;
        self.queries_sharded(on, half, shard, own, pass, rows)?;
        if layer.compressor.is_some() && !half.is_compressed() {
            self.compress_whole(on, layer, number, half.from..half.end, 0, slots, pass, rows)?;
        }
        if let Some(chooser) = &layer.chooser {
            self.choose_whole(on, chooser, half, rank, weights.ranks, slots, pass, rows)?;
        }
        self.attend_whole_sharded(on, half, shard, own, slots, pass, rows)?;
        keep_window(on, half, keys, slots, pass, rows)?;
        back_whole(on, own, shard, kept, rows)?;
        let mix = (half.is_parted() && !rows.projected).then_some(&layer.attention_mix);
        rows.sum_and_share(on, mix, kept, None)
    }

    /// The queries of this rank's heads. The last 64 numbers of each turn with the position.
    pub(super) fn queries(
        &self, on: On<'_>, half: Halves, rank: usize, own: &weights::Attention, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let shard = Shard::of(rank, crate::model::RANKS, own)?;
        self.queries_sharded(on, half, shard, own, pass, rows)
    }

    pub(super) fn queries_sharded(
        &self, on: On<'_>, half: Halves, shard: Shard, own: &weights::Attention, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let stream = on.stream;
        let (m, heads) = (half.kept(), shard.up_head_start..shard.up_head_start + shard.own_heads);
        check!(
            m * 2 * shard.heads_row <= rows.scale.len() * SHARED_QUERIES,
            "queries {} bytes overflow shared scratch before SHARED_QUERIES ({} bytes)",
            m * 2 * shard.heads_row,
            rows.scale.len() * SHARED_QUERIES
        );
        let codes = stream.read(&rows.codes, ..m * QUERY)?;
        let scales = stream.read(&rows.scales, ..m * QUERY / SCALED)?;
        let to = stream.write(&mut rows.shared, ..m * 2 * shard.heads_row)?;
        let positions = pass.read_rows(stream, Part::Positions, half.first..half.end)?.of()?;
        up(on, own, codes, scales, heads, &positions, &self.speeds_of(stream, half.layer)?, to)
    }

    /// Each rank chooses for all rows that come out.
    #[allow(clippy::too_many_arguments)]
    fn choose_whole(
        &mut self, on: On<'_>, chooser: &weights::Chooser, half: Halves, rank: usize, ranks: usize, slots: &mut Slots,
        pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let kept = half.first..half.end;
        let texts = pass.texts(kept.clone());
        let asks = Choosing {
            chooser,
            layer: half.layer,
            spread: Spread::All,
            rows: kept.clone(),
            entries: index::entries(&texts, half.layer),
            texts: from_zero(texts, half.first),
            codes: 0,
            input: half.first - half.from,
            together: (ranks == crate::model::RANKS).then_some(rank),
            tops: To::Pass(half.first),
            blocks: To::Pass(half.first),
        };
        self.choose(on, &asks, slots, pass, rows)?;
        self.find(on, half.layer, Spread::All, kept.clone(), kept, asks.tops, slots, pass)
    }

    /// The scores of a rank's heads, and what they read. It ends in `rows.codes`, in fp8.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_whole(
        &self, on: On<'_>, half: Halves, rank: usize, own: &weights::Attention, slots: &Slots, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let shard = Shard::of(rank, crate::model::RANKS, own)?;
        self.attend_whole_sharded(on, half, shard, own, slots, pass, rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_whole_sharded(
        &self, on: On<'_>, half: Halves, shard: Shard, own: &weights::Attention, slots: &Slots, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        check!(
            shard.own_heads % 16 == 0,
            "attend_sixteen requires own_heads ({}) divisible by 16",
            shard.own_heads
        );
        let On { kernels, stream, .. } = on;
        let (m, kept, number) = (half.kept(), half.first..half.end, half.layer);
        let source = source_for(number);
        let start = rows.scale.len() * SHARED_KEYS;
        let program = &kernels.prefill.attend_sixteen;
        let part = |part| pass.read_rows(stream, part, kept.clone());
        let (tops, found) = self.known(Spread::All, &kept);
        let (tops, counts) = self.best(stream, tops, m)?;
        let found = found.filter(|_| source.is_some());
        program.attend_sixteen(
            stream,
            &*kernels.two_sharing([shard.own_heads.div_ceil(16), m], [128, 1], 50176, |shape| {
                program.prepare_attend_sixteen(shape)
            })?,
            &*stream.read(&rows.shared, ..m * 2 * shard.heads_row)?.of()?,
            &*stream.read(&rows.shared, start..start + half.rows() * 2 * HEAD_WIDTH)?.of()?,
            &*stream.read(&slots.ring, ..)?.of()?,
            &*if pass.inline.is_some() { stream.nothing()? } else { part(Part::Window)?.of()? },
            &*if source.is_some() { stream.read(&slots.entries, ..)?.of()? } else { stream.nothing()? },
            &*if source.is_some() { stream.read(&slots.tables, ..)? } else { stream.nothing()? },
            &*if source.is_some() { tops } else { stream.nothing()? },
            &*match found {
                Some(found) => stream.read(&self.found, of(&found, TOP))?,
                None => stream.nothing()?,
            },
            &*counts,
            &*part(Part::Slots)?.of()?,
            &*part(Part::Positions)?.of()?,
            &*stream.read(&own.sink, ..)?,
            &*stream.nothing()?,
            &*self.speeds_of(stream, number)?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut rows.codes, ..m * shard.heads_row)?.of()?,
            &mut *stream.write(&mut rows.scales, ..m * shard.heads_row / SCALED)?.of()?,
            SCORE,
            shard.own_heads as u32,
            shard.sink_head_start as u32,
            number as u32,
            LAYERS as u32,
            source.unwrap_or(0) as u32,
            TABLE as u32,
            pass.inline.map_or(-1, |first| first as i32),
        )?;
        Ok(())
    }
}

/// Rows of `rows.codes` with all their numbers.
fn coded<'a>(on: On<'_>, codes: &'a Buffer<u8>, scales: &'a Buffer<u8>, which: Range<usize>) -> Result<Coded<'a>> {
    let codes = on.stream.read(codes, of(&which, HIDDEN))?;
    Coded::new(codes, on.stream.read(scales, of(&which, HIDDEN / SCALED))?, HIDDEN)
}

/// Two products of the same rows, in bf16: the numbers that the queries come from, and the rows' own keys.
pub fn down(
    on: On<'_>, own: &weights::Attention, codes: Read<'_, u8>, scales: Read<'_, u8>, to: Write<'_, u8>,
    to_keys: Write<'_, u8>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let m = codes.len() / HIDDEN;
    if m >= MAPPED {
        return tiles::two(on, &Matrix::rows(codes, scales, HIDDEN)?, &own.down, &own.keys, to, to_keys);
    }
    let (down, keys) = (&own.down, &own.keys);
    let sizes = [m, QUERY, HEAD_WIDTH, HIDDEN / 64].map(|size| size as u32);
    macro_rules! launch {
        ($name:ident, $shape:expr) => {
            kernels.attention.$name.$name(
                stream,
                &*$shape,
                &*codes.of()?,
                &*scales.of()?,
                &*stream.read(&down.weight, ..)?.of()?,
                &*stream.read(&down.scale, ..)?.of()?,
                &mut *to.of()?,
                &*stream.read(&keys.weight, ..)?.of()?,
                &*stream.read(&keys.scale, ..)?.of()?,
                &mut *to_keys.of()?,
                sizes[0],
                sizes[1],
                sizes[2],
                sizes[3],
            )?
        };
    }
    if m <= NARROW {
        let program = &kernels.attention.project_twice_narrow;
        let blocks = (QUERY + HEAD_WIDTH) / 32;
        launch!(project_twice_narrow, kernels.one(blocks, 256, |shape| program.prepare_project_twice_narrow(shape))?);
    } else {
        let program = &kernels.attention.project_twice;
        let blocks = [(QUERY + HEAD_WIDTH) / 128, m.div_ceil(128)];
        launch!(project_twice, kernels.two(blocks, [256, 1], |shape| program.prepare_project_twice(shape))?);
    }
    Ok(())
}

/// The queries of some heads, for rows in fp8 with the numbers that they are made of.
#[allow(clippy::too_many_arguments)]
pub fn up(
    on: On<'_>, own: &weights::Attention, codes: Read<'_, u8>, scales: Read<'_, u8>, heads: Range<usize>,
    positions: &Read<'_, i32>, speeds: &Read<'_, f32>, to: Write<'_, u8>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, made) = (positions.len(), heads.len() * HEAD_WIDTH);
    if m >= MAPPED {
        return tiles::queries_of(on, &Matrix::rows(codes, scales, QUERY)?, &own.up, heads, to, positions, speeds);
    }
    let program = &kernels.attention.project_queries;
    program.project_queries(
        stream,
        &*kernels.two([made / 128, m.div_ceil(128)], [256, 1], |shape| program.prepare_project_queries(shape))?,
        &*codes.of()?,
        &*scales.of()?,
        &*stream.read(&own.up.weight, ..)?.of()?,
        &*stream.read(&own.up.scale, ..)?.of()?,
        &mut *to.of()?,
        &**positions,
        &**speeds,
        made as u32,
        (QUERY / 64) as u32,
        (heads.start * HEAD_WIDTH) as u32,
    )?;
    Ok(())
}

/// The slots keep the keys of their last 128 rows.
pub fn keep_window(
    on: On<'_>, half: Halves, keys: Range<usize>, slots: &mut Slots, pass: &Pass, rows: &Rows,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (all, m) = (half.from..half.end, half.rows());
    let in_a_row = pass.texts(all.clone()).len() == 1;
    let values = stream.read(&rows.shared, keys.clone())?;
    let (of_slots, positions) =
        (pass.read_rows(stream, Part::Slots, all.clone())?, pass.read_rows(stream, Part::Positions, all)?.of()?);
    if in_a_row && m > WINDOW && half.kept() > 0 {
        let program = &kernels.prefill.window;
        program.keep_window(
            stream,
            &*kernels.one(WINDOW, 64, |shape| program.prepare_keep_window(shape))?,
            &*values.of()?,
            &*of_slots.of()?,
            &*positions,
            &mut *stream.write(&mut slots.ring, ..)?.of()?,
            m as u32,
            half.layer as u32,
            LAYERS as u32,
        )?;
        return Ok(());
    }
    drop((values, of_slots, positions));
    commit(on, half.layer, half.from..half.end, keys, m > 1 && (in_a_row || m <= WINDOW), slots, pass, rows)
}

/// The same with a kernel that takes every row. If rows are `ordered`, some of them may be of the same slot, and only
/// the last ones for a place in the window count. `rt_kv_win_ring_commit_kernel`.
#[allow(clippy::too_many_arguments)]
pub fn commit(
    on: On<'_>, layer: usize, all: Range<usize>, keys: Range<usize>, ordered: bool, slots: &mut Slots, pass: &Pass,
    rows: &Rows,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, program) = (all.len(), &kernels.attention.commit_bf16_window);
    program.commit_bf16_window(
        stream,
        &*kernels.two([HEAD_WIDTH / 256, m], [256, 1], |shape| program.prepare_commit_bf16_window(shape))?,
        &*stream.read(&rows.shared, keys)?.of()?,
        &*pass.read_rows(stream, Part::Slots, all.clone())?,
        &*pass.read_rows(stream, Part::Positions, all)?.of()?,
        &mut *stream.write(&mut slots.ring, ..)?,
        m as u32,
        layer as u32,
        LAYERS as u32,
        ordered as u32,
    )?;
    Ok(())
}

/// From the outputs of this rank's heads to its part of the rows, in two products. Each eight heads have a matrix of
/// their own in the first one.
fn back_whole(on: On<'_>, own: &weights::Attention, shard: Shard, m: usize, rows: &mut Rows) -> Result<()> {
    let made = shard.part;
    let stream = on.stream;
    let start = rows.scale.len() * SHARED_JOINED;
    let (codes, scales) = (start..start + m * made, start + m * made..start + m * (made + made / SCALED));
    let groups = shard.join_group_start..shard.join_group_start + shard.own_groups;
    {
        let x = stream.read(&rows.codes, ..m * shard.heads_row)?;
        let x_scales = stream.read(&rows.scales, ..m * shard.heads_row / SCALED)?;
        let ([], [to, to_scales]) = stream.parts(&mut rows.shared, [], [codes.clone(), scales.clone()])?;
        back::join(on, x, x_scales, &own.join, groups, to, to_scales)?;
    }
    let x = Coded::new(stream.read(&rows.shared, codes)?, stream.read(&rows.shared, scales)?, made)?;
    let out = products::Part {
        of: &own.out,
        makes: 0..HIDDEN,
        reads: shard.out_col_start..shard.out_col_start + made,
        columns: shard.out_columns,
    };
    products::sum(on, &x, &out, stream.write(&mut rows.output, ..m * HIDDEN)?)
}
