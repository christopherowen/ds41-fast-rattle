//! Attention in the drafter's layers. Each guess sees the rows in its slot's window and the other guesses, also the
//! later ones. `run_dspark_attn_p15d` of `src/runtime/31_dspark_body.cuh`.

use super::body::{Body, DIRECT, Half, SHARED_RESULTS, With, results};
use super::products::{
    Coded, DraftShard, GROUP, MADE, PACKED, QUERY, Sizes, coded, codes_room, multiply, multiply_wide, packed, product,
    room, tide_room,
};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{EPSILON, Rows, SHARED_JOINED, SHARED_KEYS, SHARED_QUERIES};
use crate::model::{HEAD_WIDTH, HIDDEN, RANKS, SCALED};
use crate::ring::Way;
use crate::weights::Fp8;
use ds41_common::Quad;
use std::ops::Range;

/// One over the root of `HEAD_WIDTH`.
const SCALE: f32 = f32::from_bits(0x3d35_04f3);
/// Bytes of a number in bf16, and what a rank makes of the queries and of the keys before they are gathered.
const BF16: usize = 2;
const OWN_QUERY: usize = QUERY / RANKS;
const OWN_KEY: usize = HEAD_WIDTH / RANKS;
/// TP2 (`W = 2`) sharded drafter QKV widths: exact 32-row FP8 scale boundaries (`640` Q + `256` KV = `896` bf16/row).
const OWN_QUERY_TP2: usize = QUERY / 2;
const OWN_KEY_TP2: usize = HEAD_WIDTH / 2;

fn parse_opt_in_bool(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "TRUE" | "yes" | "YES"))
}

/// Opt-in TP2 sharded drafter QKV attention down-projection (`DS41_TP2_SHARD_DRAFTER=1`, default OFF).
pub(super) fn tp2_shard_drafter_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_opt_in_bool(std::env::var("DS41_TP2_SHARD_DRAFTER").ok().as_deref()))
}

const fn tp2_drafter_qkv_row_starts(rank: usize) -> (usize, usize) {
    (rank * OWN_QUERY_TP2, rank * OWN_KEY_TP2)
}

const fn tp2_drafter_qkv_ag_elems(count: usize) -> usize {
    count * (OWN_QUERY_TP2 + OWN_KEY_TP2)
}

/// Some rows in `Rows::shared`, from one of its places on: `width` bytes for each.
fn place(rows: &Rows, start: usize, count: usize, width: usize) -> Range<usize> {
    let start = rows.scale.len() * start;
    start..start + count * width
}

/// The heads' queries. `d_q_local`.
fn heads(count: usize, heads_row: usize) -> Range<usize> {
    0..count * heads_row * BF16
}

/// What the rank's heads have made after the first matrix, in fp8. `d_o_mid_local`.
fn joined(rows: &Rows, count: usize, part: usize) -> [Range<usize>; 2] {
    let Range { start, end } = place(rows, SHARED_JOINED, count, part);
    [start..end, end..end + count * part / SCALED]
}

/// Some rows of a matrix, and their scales, starting at `first_row`.
fn matrix_rows<'a>(
    on: On<'_>, of: &'a Fp8, first_row: usize, rows: usize, columns: usize,
) -> Result<Coded<'a>> {
    let start = first_row * columns;
    let end = (first_row + rows) * columns;
    let scales = first_row / SCALED * (columns / SCALED)..(first_row + rows) / SCALED * (columns / SCALED);
    Ok(Coded { codes: on.stream.read(&of.weight, start..end)?, scales: on.stream.read(&of.scale, scales)? })
}

impl Body {
    /// Reads `rows.codes`, and makes this rank's part of the output: in the ring's memory if there is a `way`, and else
    /// in `rows.output`.
    pub(super) fn attend<E>(
        &mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, way: Option<Way>,
    ) -> Result<()> {
        let shard = DraftShard::of(with.weights.rank, with.weights.ranks, &half.layer.attention)?;
        if half.keys() <= DIRECT {
            if with.weights.ranks == RANKS {
                self.project_together(on, with, half)?;
            } else if with.weights.ranks == 2 && tp2_shard_drafter_enabled() {
                self.project_together_tp2(on, with, half)?;
            } else {
                self.project_local(on, with, half)?;
            }
        } else {
            self.project_alone(on, with, half)?;
        }
        self.norm_queries(on, with, half)?;
        if half.is_first() {
            self.spread(on, with, half, shard)?;
        } else {
            self.turn_queries(on, with, half, shard)?;
            if half.keys() <= DIRECT || !half.is_thinned() {
                self.finish_keys(on, with, half)?;
            }
        }
        self.look(on, with, half, shard)?;
        self.join_heads(on, with, half, shard)?;
        self.leave(on, with, half, shard, way)
    }

    /// Local Q+KV projection for TP1–TP3 (`count <= DIRECT`), avoiding TP4's 4-rank QKV gather.
    fn project_local<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (stream, attention, count) = (on.stream, &half.layer.attention, half.keys());
        let queries = place(with.rows, SHARED_QUERIES, count, QUERY * BF16);
        let keys = if half.is_first() { SHARED_JOINED } else { SHARED_KEYS };
        let keys = place(with.rows, keys, count, HEAD_WIDTH * BF16);
        let Rows { codes, scales, shared, .. } = &mut *with.rows;
        let x = coded(on, codes, scales, count, HIDDEN)?;
        multiply(on, x, &attention.down, Sizes::whole(count, QUERY, HIDDEN), stream.write(shared, queries.clone())?.of()?)?;
        let x = coded(on, codes, scales, count, HIDDEN)?;
        multiply(on, x, &attention.keys, Sizes::whole(count, HEAD_WIDTH, HIDDEN), stream.write(shared, keys)?.of()?)?;
        if half.is_thinned() {
            let program = &on.kernels.draft_body.rows;
            let to = Self::queries(with.rows, half);
            let quads = (QUERY * BF16 / size_of::<Quad>()) as u32;
            let ([from], [to]) = stream.parts(&mut with.rows.shared, [queries], [to])?;
            program.keep_rows(
                stream,
                &*on.kernels.two([1, half.rows()], [256, 1], |shape| program.prepare_keep_rows(shape))?,
                &*from.of()?,
                &mut *to.of()?,
                half.drafts as u32,
                half.length as u32,
                half.kept as u32,
                quads,
            )?;
        }
        Ok(())
    }

    /// Where the queries are before their norm. The last layer has fewer of them than keys, and they are put side by
    /// side.
    fn queries(rows: &Rows, half: Half<'_>) -> Range<usize> {
        let is_moved = half.is_thinned() && half.keys() <= DIRECT;
        place(rows, if is_moved { SHARED_JOINED } else { SHARED_QUERIES }, half.queries(), QUERY * BF16)
    }

    /// A rank makes a quarter of the numbers for the queries and the keys, and gathers the others'.
    /// `rt_fused_qkv_shard_mxfp8_p12_kernel` and `launch_unpack_qkv_ag_bf16`.
    fn project_together<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (On { kernels, stream, ring, .. }, With { weights, rows, .. }) = (on, with);
        let (count, attention, own) = (half.keys(), &half.layer.attention, OWN_QUERY + OWN_KEY);
        let memory = ring.memory()?;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $high:literal) => {{
                let x = coded(on, &rows.codes, &rows.scales, count, HIDDEN)?;
                let queries = matrix_rows(on, &attention.down, weights.rank * OWN_QUERY, OWN_QUERY, HIDDEN)?;
                let keys = matrix_rows(on, &attention.keys, weights.rank * OWN_KEY, OWN_KEY, HIDDEN)?;
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([own / 8, count.div_ceil($high)], [128, 1], |shape| program.$prepare(shape))?,
                    &*x.codes.of()?,
                    &*x.scales.of()?,
                    &*queries.codes.of()?,
                    &*queries.scales.of()?,
                    &*keys.codes.of()?,
                    &*keys.scales.of()?,
                    &mut *stream.nothing_mut()?,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    ring.flags()?,
                    0,
                    0,
                    &mut *stream.nothing_mut()?,
                    count as u32,
                    OWN_QUERY as u32,
                    OWN_KEY as u32,
                    (HIDDEN / SCALED) as u32,
                    0,
                    0,
                )?
            }};
        }
        match count {
            ..=8 => launch!(project_queries_8_wide_early, prepare_project_queries_8_wide_early, 8),
            ..=16 => launch!(project_queries_16_wide_early, prepare_project_queries_16_wide_early, 16),
            ..=32 => launch!(project_queries_32_wide_early, prepare_project_queries_32_wide_early, 32),
            ..=48 => launch!(project_queries_48_wide_early, prepare_project_queries_48_wide_early, 48),
            ..=64 => launch!(project_queries_64_wide_early, prepare_project_queries_64_wide_early, 64),
            _ => launch!(project_queries_32, prepare_project_queries_32, 32),
        }
        let all = count * own * RANKS;
        ring.gather_placed(stream, &mut stream.write(&mut rows.quarters, ..all)?)?;

        let queries = place(rows, SHARED_QUERIES, count, QUERY * BF16);
        let keys = if half.is_first() { SHARED_JOINED } else { SHARED_KEYS };
        let keys = place(rows, keys, count, HEAD_WIDTH * BF16);
        let program = &kernels.ring.shards;
        let ([], [q, kv]) = stream.parts(&mut rows.shared, [], [queries.clone(), keys])?;
        let quads = |numbers: usize| (numbers * BF16 / size_of::<Quad>()) as u32;
        program.join_q_and_kv(
            stream,
            // No more blocks than there are processors.
            &*kernels.one((all / 8).div_ceil(256).min(48), 256, |shape| program.prepare_join_q_and_kv(shape))?,
            &*stream.read(&rows.quarters, ..all)?.of()?,
            &mut *q.of()?,
            &mut *kv.of()?,
            count as u32,
            quads(OWN_QUERY),
            quads(OWN_KEY),
        )?;
        if half.is_thinned() {
            let program = &kernels.draft_body.rows;
            let to = Self::queries(rows, half);
            let ([from], [to]) = stream.parts(&mut rows.shared, [queries], [to])?;
            program.keep_rows(
                stream,
                &*kernels.two([1, half.rows()], [256, 1], |shape| program.prepare_keep_rows(shape))?,
                &*from.of()?,
                &mut *to.of()?,
                half.drafts as u32,
                half.length as u32,
                half.kept as u32,
                quads(QUERY),
            )?;
        }
        Ok(())
    }

    /// TP2 (`W = 2`) opt-in (`DS41_TP2_SHARD_DRAFTER=1`) sharded drafter QKV projection: each rank computes half
    /// of `W_q_a` (`640` rows) and half of `W_kv_a` (`256` rows) directly into the Direct-MR ring TX slab, waits
    /// via `ring.wait_placed`, and unpacks straight from the slab into `[queries, keys]` with `unpack_qkv_tp2`.
    fn project_together_tp2<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (On { kernels, stream, ring, .. }, With { weights, rows, .. }) = (on, with);
        let (count, attention, own) = (half.keys(), &half.layer.attention, OWN_QUERY_TP2 + OWN_KEY_TP2);
        let (q_first, kv_first) = tp2_drafter_qkv_row_starts(weights.rank);
        let memory = ring.memory()?;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $high:literal) => {{
                let x = coded(on, &rows.codes, &rows.scales, count, HIDDEN)?;
                let queries = matrix_rows(on, &attention.down, q_first, OWN_QUERY_TP2, HIDDEN)?;
                let keys = matrix_rows(on, &attention.keys, kv_first, OWN_KEY_TP2, HIDDEN)?;
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([own / 8, count.div_ceil($high)], [128, 1], |shape| program.$prepare(shape))?,
                    &*x.codes.of()?,
                    &*x.scales.of()?,
                    &*queries.codes.of()?,
                    &*queries.scales.of()?,
                    &*keys.codes.of()?,
                    &*keys.scales.of()?,
                    &mut *stream.nothing_mut()?,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    ring.flags()?,
                    0,
                    0,
                    &mut *stream.nothing_mut()?,
                    count as u32,
                    OWN_QUERY_TP2 as u32,
                    OWN_KEY_TP2 as u32,
                    (HIDDEN / SCALED) as u32,
                    0,
                    0,
                )?
            }};
        }
        match count {
            ..=8 => launch!(project_queries_8_wide_early, prepare_project_queries_8_wide_early, 8),
            ..=16 => launch!(project_queries_16_wide_early, prepare_project_queries_16_wide_early, 16),
            ..=32 => launch!(project_queries_32_wide_early, prepare_project_queries_32_wide_early, 32),
            ..=48 => launch!(project_queries_48_wide_early, prepare_project_queries_48_wide_early, 48),
            ..=64 => launch!(project_queries_64_wide_early, prepare_project_queries_64_wide_early, 64),
            _ => launch!(project_queries_32, prepare_project_queries_32, 32),
        }
        ring.wait_placed(stream, tp2_drafter_qkv_ag_elems(count), None)?;

        let queries = place(rows, SHARED_QUERIES, count, QUERY * BF16);
        let keys = if half.is_first() { SHARED_JOINED } else { SHARED_KEYS };
        let keys = place(rows, keys, count, HEAD_WIDTH * BF16);
        let program = &kernels.streams.unpack_qkv_tp2;
        let ([], [q, kv]) = stream.parts(&mut rows.shared, [], [queries.clone(), keys])?;
        let blocks = (count * (QUERY + HEAD_WIDTH) / 8).div_ceil(256).min(48);
        program.unpack_qkv_tp2(
            stream,
            &*kernels.one(blocks, 256, |shape| program.prepare_unpack_qkv_tp2(shape))?,
            &*memory.state()?,
            &*memory.slab()?,
            &mut *q.of()?,
            &mut *kv.of()?,
            count as u32,
        )?;
        if half.is_thinned() {
            let program = &kernels.draft_body.rows;
            let to = Self::queries(rows, half);
            let quads = (QUERY * BF16 / size_of::<Quad>()) as u32;
            let ([from], [to]) = stream.parts(&mut rows.shared, [queries], [to])?;
            program.keep_rows(
                stream,
                &*kernels.two([1, half.rows()], [256, 1], |shape| program.prepare_keep_rows(shape))?,
                &*from.of()?,
                &mut *to.of()?,
                half.drafts as u32,
                half.length as u32,
                half.kept as u32,
                quads,
            )?;
        }
        Ok(())
    }

    /// The same for more than `DIRECT` rows, of which each rank makes all numbers.
    fn project_alone<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (stream, attention, all) = (on.stream, &half.layer.attention, half.all());
        let keys = place(with.rows, SHARED_KEYS, all, HEAD_WIDTH * BF16);
        let queries = Self::queries(with.rows, half);
        let of_keys = Sizes::whole(all, HEAD_WIDTH, HIDDEN);
        let of_queries = Sizes::whole(half.rows(), QUERY, HIDDEN);
        let Rows { codes, scales, shared, .. } = &mut *with.rows;
        if !half.is_thinned() {
            let x = coded(on, codes, scales, all, HIDDEN)?;
            multiply_wide(on, x, &attention.down, of_queries, stream.write(shared, queries)?)?;
            let x = coded(on, codes, scales, all, HIDDEN)?;
            return multiply_wide(on, x, &attention.keys, of_keys, stream.write(shared, keys)?);
        }
        let x = coded(on, codes, scales, all, HIDDEN)?;
        multiply_wide(on, x, &attention.keys, of_keys, stream.write(shared, keys)?)?;
        self.finish_keys(on, with, half)?;

        // The rows that need queries go to `results`, which nobody uses yet. `rt_dspark_compact_mtp2_act_fp8_kernel`.
        let (count, rows) = (half.rows() * HIDDEN, &mut *with.rows);
        let Range { start, end } = results(rows, count + count / SCALED);
        let kept = [start..start + count, start + count..end];
        let program = &on.kernels.draft_body.rows;
        let ([], [to, mut to_scales]) = stream.parts(&mut rows.shared, [], kept.clone())?;
        let x = coded(on, &rows.codes, &rows.scales, all, HIDDEN)?;
        program.keep_codes(
            stream,
            &*on.kernels.two([2, half.rows()], [256, 1], |shape| program.prepare_keep_codes(shape))?,
            &*x.codes.of()?,
            &*x.scales,
            &mut *to.of()?,
            &mut *to_scales,
            half.drafts as u32,
            half.length as u32,
            half.kept as u32,
        )?;
        let ([codes, scales], [to]) = stream.parts(&mut rows.shared, kept, [queries])?;
        let x = Coded { codes, scales };
        if half.rows() <= DIRECT {
            multiply(on, x, &attention.down, of_queries, to.of()?)
        } else {
            multiply_wide(on, x, &attention.down, of_queries, to)
        }
    }

    /// Norms the numbers for the queries, and rounds them. `rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel`.
    fn norm_queries<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (On { kernels, stream, .. }, rows, count) = (on, &mut *with.rows, half.queries());
        let (program, queries) = (&kernels.attention.norm_and_fp8, Self::queries(rows, half));
        program.norm_and_fp8(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_norm_and_fp8(shape))?,
            &mut *stream.write(&mut rows.shared, queries)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&half.layer.attention.query_norm, ..)?,
            &mut *stream.write(&mut rows.codes, ..count * QUERY)?.of()?,
            &mut *stream.write(&mut rows.scales, ..count * QUERY / SCALED)?,
            count as u32,
            EPSILON,
        )?;
        Ok(())
    }

    /// The heads' queries of all guesses in the first layer, from those rows that differ, and the keys. Only a guess's
    /// position tells it from the others. `launch_dspark_dedup_wq_b_rope` and `dspark_dedup_kv_norm_rope_qdq_kernel`.
    fn spread<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, shard: DraftShard) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let With { speeds, rows, batch, .. } = with;
        let (once, all, attention) = (half.queries(), half.all(), &half.layer.attention);
        let (drafts, length) = (half.drafts as u32, half.length as u32);
        let (own_heads, heads_row, up_row_start) = (shard.own_heads, shard.heads_row, shard.up_head_start * HEAD_WIDTH);
        check!(
            all * heads_row * BF16 <= rows.scale.len() * SHARED_RESULTS,
            "drafter queries {} bytes overflow shared scratch before SHARED_RESULTS ({} bytes)",
            all * heads_row * BF16,
            rows.scale.len() * SHARED_RESULTS
        );
        macro_rules! launch {
            ($name:ident, $prepare:ident, $threads:literal) => {{
                let x = coded(on, &rows.codes, &rows.scales, once, QUERY)?;
                let table = matrix_rows(on, &attention.up, up_row_start, heads_row, QUERY)?;
                let program = &kernels.draft_body.$name;
                program.$name(
                    stream,
                    &*kernels.one(heads_row / 32, $threads, |shape| program.$prepare(shape))?,
                    &*x.codes.of()?,
                    &*x.scales,
                    &*table.codes.of()?,
                    &*table.scales,
                    &*stream.read(&batch.positions, ..all)?,
                    &**speeds,
                    &mut *stream.write(&mut rows.shared, heads(all, heads_row))?.of()?,
                    drafts,
                    length,
                    heads_row as u32,
                    (QUERY / SCALED) as u32,
                )?
            }};
        }
        match once {
            ..=16 => launch!(first_queries_16, prepare_first_queries_16, 128),
            ..=32 => launch!(first_queries_32, prepare_first_queries_32, 256),
            _ => {
                let x = coded(on, &rows.codes, &rows.scales, once, QUERY)?;
                let sizes = Sizes { row: up_row_start, ..Sizes::whole(once, heads_row, QUERY) };
                let place = results(rows, once * heads_row * BF16);
                let mut to = stream.write(&mut rows.shared, place.clone())?.of()?;
                product!(on, moe.decode_64x32_bf16, prepare_decode_64x32_bf16, [32, 64], 512, x, &attention.up, sizes,
                         [&mut *to]);
                let program = &kernels.draft_body.attention;
                let ([from], [to]) = stream.parts(&mut rows.shared, [place], [heads(all, heads_row)])?;
                program.spread_queries(
                    stream,
                    &*kernels.two([own_heads, all], [64, 1], |shape| program.prepare_spread_queries(shape))?,
                    &*from.of()?,
                    &*stream.read(&batch.positions, ..all)?,
                    &**speeds,
                    &mut *to.of()?,
                    drafts,
                    length,
                    own_heads as u32,
                )?;
            }
        }
        let program = &kernels.draft_body.keys;
        let from = place(rows, SHARED_JOINED, once, HEAD_WIDTH * BF16);
        let to = place(rows, SHARED_KEYS, all, HEAD_WIDTH * BF16);
        let ([from], [to]) = stream.parts(&mut rows.shared, [from], [to])?;
        program.spread_keys(
            stream,
            &*kernels.one(all, 256, |shape| program.prepare_spread_keys(shape))?,
            &*from.of()?,
            &*stream.nothing()?,
            &*stream.read(&attention.key_norm, ..)?,
            &*stream.read(&batch.positions, ..all)?,
            &**speeds,
            &mut *to.of()?,
            drafts,
            length,
            EPSILON,
        )?;
        Ok(())
    }

    /// The heads' queries in the other layers, turned by their positions. `try_launch_dspark_wq_b_rope` and
    /// `launch_wq_b_rope_p12`.
    fn turn_queries<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, shard: DraftShard) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let With { speeds, rows, batch, .. } = with;
        let (count, table) = (half.rows(), &half.layer.attention.up);
        let (own_heads, heads_row, up_row_start) = (shard.own_heads, shard.heads_row, shard.up_head_start * HEAD_WIDTH);
        check!(
            count * heads_row * BF16 <= rows.scale.len() * SHARED_RESULTS,
            "drafter queries {} bytes overflow shared scratch before SHARED_RESULTS ({} bytes)",
            count * heads_row * BF16,
            rows.scale.len() * SHARED_RESULTS
        );
        let up = &self.packs[half.number].up;
        let x = coded(on, &rows.codes, &rows.scales, count, QUERY)?;
        let sizes = Sizes { row: up_row_start, ..Sizes::whole(count, heads_row, QUERY) };
        let positions = stream.read(self.positions(batch, half), ..count)?;
        let to = stream.write(&mut rows.shared, heads(count, heads_row))?;
        if count > DIRECT {
            multiply_wide(on, x, table, sizes, to)?;
            let program = &kernels.attention.rotate_head;
            program.rotate_head(
                stream,
                &*kernels.two([own_heads, count], [32, 1], |shape| program.prepare_rotate_head(shape))?,
                &mut *stream.write(&mut rows.shared, heads(count, heads_row))?.of()?,
                &*positions,
                &**speeds,
                count as u32,
                own_heads as u32,
                HEAD_WIDTH as u32,
                0,
            )?;
            return Ok(());
        }
        let mut to = to.of()?;
        macro_rules! packed_and_turned {
            ($name:ident, $prepare:ident, $room:expr) => {
                packed!(
                    on, $name, $prepare, [32], 128, x, up, sizes, $room, None, [true, &mut *to],
                    &*positions,
                    &**speeds,
                    HEAD_WIDTH as u32,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?
                )
            };
        }
        macro_rules! turned {
            ($name:ident, $prepare:ident) => {
                product!(on, streams.$name, $prepare, [16, 64], 256, x, table, sizes,
                         [&mut *to, &*positions, &**speeds, HEAD_WIDTH as u32], 1)
            };
        }
        match count {
            // With so little room six blocks fit into a processor, and not four.
            ..=8 if tide_room(up).0 == 264 => {
                packed_and_turned!(tide_8_dense_early, prepare_tide_8_dense_early, tide_room(up))
            }
            ..=8 => packed_and_turned!(tide_8_early, prepare_tide_8_early, tide_room(up)),
            ..=16 => packed_and_turned!(tide_16_early, prepare_tide_16_early, tide_room(up)),
            ..=32 => packed_and_turned!(many_32, prepare_many_32, room(up)),
            ..=PACKED => packed_and_turned!(many_48, prepare_many_48, room(up)),
            ..=64 => turned!(turned_64_wide_early, prepare_turned_64_wide_early),
            _ => turned!(turned_64, prepare_turned_64),
        }
        Ok(())
    }

    /// Norms the keys of all guesses, turns them, and rounds them as those in the windows.
    /// `rt_dspark_kv_norm_rope_qdq_scatter_kernel`.
    fn finish_keys<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (With { speeds, rows, batch, .. }, count) = (with, half.all());
        let program = &kernels.draft_body.keys;
        let keys = place(rows, SHARED_KEYS, count, HEAD_WIDTH * BF16);
        program.finish_draft_keys(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_finish_draft_keys(shape))?,
            &mut *stream.write(&mut rows.shared, keys)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&half.layer.attention.key_norm, ..)?,
            &*stream.read(&batch.positions, ..count)?,
            &**speeds,
            EPSILON,
        )?;
        Ok(())
    }

    /// Looks at the windows and the guesses, and rounds what the heads have found. `rt_dspark_bidir_attn_kernel` and
    /// `dspark_inv_rope_tail64_quant_fp8_kernel`.
    fn look<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, shard: DraftShard) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let With { speeds, slots, rows, batch, .. } = with;
        let (count, drafts) = (half.rows(), half.drafts);
        let (own_heads, heads_row) = (shard.own_heads, shard.heads_row);
        let found = results(rows, count * heads_row * BF16);
        let keys = place(rows, SHARED_KEYS, half.all(), HEAD_WIDTH * BF16);
        let ([queries, keys], [to]) =
            stream.parts(&mut rows.shared, [heads(count, heads_row), keys], [found.clone()])?;
        let mut to = to.of()?;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $heads:literal) => {{
                let program = &kernels.draft_body.$name;
                program.$name(
                    stream,
                    &*kernels.two([own_heads / $heads, count], [32, $heads], |shape| program.$prepare(shape))?,
                    &*queries.of()?,
                    &*stream.read(&slots.drafter[half.number], ..)?.of()?,
                    &*stream.read(&batch.slots, ..drafts)?,
                    &*stream.read(&batch.firsts, ..drafts)?,
                    &*stream.read(&batch.spans, ..drafts)?,
                    &*keys.of()?,
                    &*stream.read(&half.layer.attention.sink, ..)?,
                    &*stream.nothing()?,
                    &mut *to,
                    SCALE,
                    half.length as u32,
                    own_heads as u32,
                    shard.sink_head_start as u32,
                    half.kept as u32,
                )?
            }};
        }
        match count {
            ..=8 => launch!(attend_draft_1, prepare_attend_draft_1, 1),
            ..=16 => launch!(attend_draft_2, prepare_attend_draft_2, 2),
            _ => launch!(attend_draft_4, prepare_attend_draft_4, 4),
        }
        let program = &kernels.draft_body.attention;
        program.turn_back_and_quantize(
            stream,
            &*kernels.two([own_heads, count], [128, 1], |shape| program.prepare_turn_back_and_quantize(shape))?,
            &*stream.read(&rows.shared, found)?.of()?,
            &*stream.read(self.positions(batch, half), ..count)?,
            &**speeds,
            &mut *stream.write(&mut rows.codes, ..count * heads_row)?.of()?,
            &mut *stream.write(&mut rows.scales, ..count * heads_row / SCALED)?,
            own_heads as u32,
        )?;
        Ok(())
    }

    /// The first matrix on the way back to a row, and its results in fp8: up to `DIRECT` rows in `joined`, and else in
    /// `rows.codes`. `try_launch_dspark_wo_a_fp8` and `launch_wo_a_fp8_p12`.
    fn join_heads<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, shard: DraftShard) -> Result<()> {
        let (On { kernels, stream, .. }, With { rows, .. }, count) = (on, with, half.rows());
        let (join, table) = (&self.packs[half.number].join, &half.layer.attention.join);
        let (own_groups, heads_row, part) = (shard.own_groups, shard.heads_row, shard.part);
        let row = shard.join_group_start * MADE;
        let sizes = Sizes { rows: count, made: MADE, looked: GROUP, groups: own_groups, row, column: 0, columns: GROUP };
        if count > DIRECT {
            let place = place(rows, SHARED_JOINED, count, part * BF16);
            let x = coded(on, &rows.codes, &rows.scales, count, heads_row)?;
            multiply_wide(on, x, table, sizes, stream.write(&mut rows.shared, place.clone())?)?;
            let program = &kernels.head.taps;
            program.quantize_rows(
                stream,
                // A thread takes four numbers.
                &*kernels.one(count * part / 512, 128, |shape| program.prepare_quantize_rows(shape))?,
                &*stream.read(&rows.shared, place)?.of()?,
                &mut *stream.write(&mut rows.codes, ..count * part)?.of()?,
                &mut *stream.write(&mut rows.scales, ..count * part / SCALED)?,
            )?;
            return Ok(());
        }
        let places = joined(rows, count, part);
        let ([], [codes, mut scales]) = stream.parts(&mut rows.shared, [], places)?;
        let mut codes = codes.of()?;
        let x = coded(on, &rows.codes, &rows.scales, count, heads_row)?;
        macro_rules! launch {
            ($name:ident, $prepare:ident) => {{
                let (program, room) = (&kernels.moe.$name, codes_room(join));
                program.$name(
                    stream,
                    &*kernels
                        .two_sharing([MADE / 8, own_groups], [32, 1], 4 * room as u32, |shape| program.$prepare(shape))?,
                    &*x.codes.of()?,
                    &*x.scales,
                    &*stream.read(&join.panels, ..)?,
                    &*stream.read(&join.extra, ..)?,
                    &*stream.read(&join.starts, ..)?,
                    &*stream.nothing()?,
                    &*stream.read(&join.scales, ..)?,
                    join.frequent,
                    GROUP as u32,
                    &mut *stream.write(&mut self.joined, ..)?,
                    &*stream.write(&mut self.joins, ..)?.shared()?,
                    &mut *codes,
                    &mut *scales,
                    count as u32,
                    MADE as u32,
                    heads_row as u32,
                    GROUP as u32,
                    part as u32,
                    MADE as u32,
                    room as u32,
                )?
            }};
        }
        macro_rules! packed_and_coded {
            ($name:ident, $prepare:ident) => {
                packed!(
                    on, $name, $prepare, [32], 128, x, join, sizes, room(join), None,
                    [true, &mut *stream.nothing_mut()?],
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    &mut *codes,
                    &mut *scales,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?
                )
            };
        }
        match (count, codes_room(join)) {
            (..=8, 648) => launch!(few_codes_8_early, prepare_few_codes_8_early),
            (..=8, 1288) => launch!(few_codes_8_large_early, prepare_few_codes_8_large_early),
            (..=8, _) => launch!(few_codes_8_huge_early, prepare_few_codes_8_huge_early),
            (..=16, 648) => launch!(few_codes_16_early, prepare_few_codes_16_early),
            (..=16, 1288) => launch!(few_codes_16_large_early, prepare_few_codes_16_large_early),
            (..=16, _) => launch!(few_codes_16_huge_early, prepare_few_codes_16_huge_early),
            (..=32, _) => packed_and_coded!(many_32, prepare_many_32),
            (..=PACKED, _) => packed_and_coded!(many_48, prepare_many_48),
            (..=64, _) => product!(on, streams.coded_64_wide_early, prepare_coded_64_wide_early, [32, 64], 512, x,
                                   table, sizes, [&mut *codes, &mut *scales], own_groups as u32),
            _ => product!(on, streams.coded_32, prepare_coded_32, [32, 32], 256, x, table, sizes,
                          [&mut *codes, &mut *scales], own_groups as u32),
        }
        Ok(())
    }

    /// The last matrix, whose results are summed up over the ranks. `try_launch_dspark_wo_b` and `launch_wo_b_p12`.
    fn leave<E>(
        &mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, shard: DraftShard, way: Option<Way>,
    ) -> Result<()> {
        let (On { stream, ring, .. }, With { rows, .. }, count) = (on, with, half.rows());
        let (out, table) = (&self.packs[half.number].out, &half.layer.attention.out);
        let part = shard.part;
        let sizes = Sizes { column: shard.out_col_start, columns: shard.out_columns, ..Sizes::whole(count, HIDDEN, part) };
        let Some(way) = way else {
            let x = if count > DIRECT {
                coded(on, &rows.codes, &rows.scales, count, part)?
            } else {
                let [codes, scales] = joined(rows, count, part);
                Coded { codes: stream.read(&rows.shared, codes)?, scales: stream.read(&rows.shared, scales)? }
            };
            let mut to = stream.write(&mut rows.output, ..count * HIDDEN)?.of()?;
            if sizes.is_small() {
                product!(on, moe.coded_64x64, prepare_coded_64x64, [64, 64], 256, x, table, sizes, [&mut *to], false);
            } else {
                product!(on, moe.coded_128x128, prepare_coded_128x128, [128, 128], 256, x, table, sizes, [&mut *to], false);
            }
            return Ok(());
        };
        let [codes, scales] = joined(rows, count, part);
        let x = Coded { codes: stream.read(&rows.shared, codes)?, scales: stream.read(&rows.shared, scales)? };
        macro_rules! many {
            ($name:ident, $prepare:ident) => {
                packed!(
                    on, $name, $prepare, [32], 128, x, out, sizes, room(out), Some(way),
                    [false, &mut *stream.nothing_mut()?],
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?
                )
            };
        }
        match count {
            ..=8 => packed!(on, few_8_early, prepare_few_8_early, [8], 32, x, out, sizes, room(out), Some(way),
                            [false, &mut *stream.nothing_mut()?]),
            ..=16 => many!(many_16_early, prepare_many_16_early),
            ..=32 => many!(many_32, prepare_many_32),
            ..=PACKED => many!(many_48, prepare_many_48),
            _ => {
                let memory = ring.memory()?;
                product!(on, streams.sent_64, prepare_sent_64, [16, 64], 256, x, table, sizes,
                         [&*memory.control()?, &*memory.state()?, &*memory.waves()?, &*memory.slab()?, way.op,
                          way.flags, 1, 0, 0], 1)
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp2_shard_drafter_env_default_off() {
        assert!(!parse_opt_in_bool(None));
        assert!(!parse_opt_in_bool(Some("0")));
        assert!(parse_opt_in_bool(Some("1")));
        assert!(parse_opt_in_bool(Some("true")));
    }

    #[test]
    fn tp2_shard_drafter_unpack_qkv_bit_exact() {
        assert_eq!(OWN_QUERY_TP2, 640);
        assert_eq!(OWN_KEY_TP2, 256);
        assert_eq!(OWN_QUERY_TP2 % SCALED, 0);
        assert_eq!(OWN_KEY_TP2 % SCALED, 0);
        assert_eq!(tp2_drafter_qkv_row_starts(0), (0, 0));
        assert_eq!(tp2_drafter_qkv_row_starts(1), (640, 256));
        assert!(tp2_drafter_qkv_ag_elems(DIRECT) * BF16 <= (12 << 20));

        // Mirrors `unpack_qkv_tp2` across `count in 1..=16`, `rank in 0..2`.
        for count in 1..=16usize {
            let q_part = count * 80;
            let kv_part = count * 32;
            let mut slabs = [vec![0u64; q_part + kv_part], vec![0u64; q_part + kv_part]];
            for rank in 0..2usize {
                for row in 0..count {
                    for col in 0..80usize {
                        let gcol = rank * 80 + col;
                        slabs[rank][row * 80 + col] = (1u64 << 48) | ((row as u64) << 16) | (gcol as u64);
                    }
                    for col in 0..32usize {
                        let gcol = rank * 32 + col;
                        slabs[rank][q_part + row * 32 + col] = (2u64 << 48) | ((row as u64) << 16) | (gcol as u64);
                    }
                }
            }
            let mut q_out = vec![0u64; 160 * count];
            let mut kv_out = vec![0u64; 64 * count];
            let total_q = 2 * q_part;
            let total = total_q + 2 * kv_part;
            for i in 0..total {
                if i < total_q {
                    let (rank, rest) = (i / q_part, i % q_part);
                    let (row, col) = (rest / 80, rest % 80);
                    q_out[(row * 2 + rank) * 80 + col] = slabs[rank][rest];
                } else {
                    let k = i - total_q;
                    let (rank, rest) = (k / kv_part, k % kv_part);
                    let (row, col) = (rest / 32, rest % 32);
                    kv_out[(row * 2 + rank) * 32 + col] = slabs[rank][q_part + rest];
                }
            }
            for row in 0..count {
                for gcol in 0..160usize {
                    assert_eq!(q_out[row * 160 + gcol], (1u64 << 48) | ((row as u64) << 16) | (gcol as u64));
                }
                for gcol in 0..64usize {
                    assert_eq!(kv_out[row * 64 + gcol], (2u64 << 48) | ((row as u64) << 16) | (gcol as u64));
                }
            }
        }
    }
}
