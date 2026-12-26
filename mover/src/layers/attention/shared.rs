//! Attention for rows that the ranks share: each has a block of a quarter of them, or every fourth one.
//!
//! In the first twenty layers, and in fourths, a rank does all heads of its own rows. Then it only needs the keys of
//! the other rows in the window. From layer 20 on, blocks go another way: the ranks give each other what the queries
//! are made of too, each does a quarter of the heads for all rows, and then they swap the outputs. The part of
//! `run_attention_sublayer` in `src/runtime/25_attention.cuh` for `sp_active`.

use super::back::MAPPED;
use super::whole::{down, keep_window, up};
use super::{
    Attention, Choosing, HEADS_ROW, JOINED, QUERY, SCORE, Shard, Spread, To, back, from_zero, index, source_for,
};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::plan::{TRIMS, sp_stride_for_world};
use crate::layers::{EPSILON, Form, Halves, Rows};
use crate::layers::{SHARED_JOINED, SHARED_KEYS, SHARED_OUTPUTS, SHARED_QUERIES, SHARED_SEARCH};
use crate::long::TOP;
use crate::long::mixes::of;
use crate::model::{HEAD_WIDTH, HEADS, HIDDEN, LAYERS, RANKS, SCALED, WINDOW};
use crate::pass::{Part, Pass};
use crate::slots::{Slots, TABLE};
use crate::tiles::{self, GROUPS, Matrix};
use crate::weights::{self, Layer, Weights};
use std::ops::Range;

/// The bytes of a row's keys with their scales, and of these together with what its queries are made of.
const KEYS: usize = 528;
const PACKED: usize = 1856;
/// The bytes of a row halfway back, which a rank sends to the one that has the row.
const SENT: usize = 2112;
/// The bytes of a row's chosen entries, with their count.
const BEST: usize = 2064;
/// The most blocks of kernels that go through memory from its start to its end.
const BLOCKS: usize = 96;
/// From so many rows on, a block of the kernel for all heads does several.
const SEVERAL: usize = 256;
/// More entries than that are searched in the blocks that layer 20 has chosen.
const MANY: usize = super::BLOCKS * 8;

/// Which rows of a layer this rank has.
struct Own {
    spread: Spread,
    rank: usize,
    ranks: usize,
    /// Its rows in the buffers of the pass: blocks have the places there that they would have if this rank had all
    /// rows. Fourths are one after another from the start. The first ones only fill the window.
    here: Range<usize>,
    kept: Range<usize>,
    /// Base row index of `rows.codes` / `rows.scales` / `rows.input` (`0` when globally indexed, `half.from`
    /// when `start_wide` / `go_on_wide` shifted them to start at 0 on CED-trimmed upper layers).
    io_base: usize,
    /// How many each rank has at most: of those that go in, and of those that come out.
    each: usize,
    each_kept: usize,
}

impl Own {
    fn new(half: &Halves, rank: usize, ranks: usize) -> Result<Self> {
        let (into, out) = (half.own_for_world(ranks, rank, half.from), half.own_for_world(ranks, rank, half.first));
        let dealt = half.form == Form::Fourths;
        check!(!out.is_empty(), "rank {rank} has none of {} rows in layer {}", half.kept(), half.layer);
        check!(dealt || half.first == 0, "blocks of only some rows in layer {}", half.layer);
        let start = if dealt { into.start } else { 0 };
        Ok(Self {
            spread: if dealt { Spread::Fourths } else { Spread::Blocks },
            rank,
            ranks,
            here: into.start - start..into.end - start,
            kept: out.start - start..out.end - start,
            io_base: 0,
            each: if dealt { half.rows().div_ceil(ranks) } else { sp_stride_for_world(ranks, half.rows()) },
            each_kept: if dealt { half.kept().div_ceil(ranks) } else { sp_stride_for_world(ranks, half.kept()) },
        })
    }

    /// Block partition for a contiguous sub-batch `batch_rows` (`0..half_m` or `half_m..rows_count`)
    /// under 2-half full-SP Ping-Pong (`from == first == batch_rows.start`, globally indexed `io_base = 0`).
    fn for_batch(batch_rows: &Range<usize>, rank: usize, ranks: usize) -> Result<Self> {
        let m = batch_rows.len();
        let each = sp_stride_for_world(ranks, m);
        check!(m.is_multiple_of(ranks) && each * ranks == m, "ping-pong batch {m} not evenly divisible by TP{ranks}");
        let start = batch_rows.start + rank * each;
        let own = start..start + each;
        Ok(Self {
            spread: Spread::Blocks,
            rank,
            ranks,
            here: own.clone(),
            kept: own,
            io_base: 0,
            each,
            each_kept: each,
        })
    }

    /// TP2 CED-trimmed upper-layer (`L20..L37`) `Form::Blocks` partition where `half.first >= half.from`:
    /// Rank 0 carries the `drop = half.first - half.from` window-only prefix rows alongside its `kept_each`
    /// kept rows (`here_each = drop + kept_each`), while Rank 1 carries the remaining `<= kept_each` rows,
    /// so `ring.gather` over `2 * here_each` keys AND `2 * kept_each` outputs are both 100% contiguous.
    fn for_ced_tp2(half: &Halves, rank: usize, ranks: usize) -> Result<Self> {
        check!(ranks == 2, "for_ced_tp2 requires TP2 (got world_size={ranks})");
        let drop = half.first.checked_sub(half.from).ok_or_else(|| Error::new("half.first < half.from"))?;
        let kept_each = sp_stride_for_world(ranks, half.kept());
        let here_each = kept_each + drop;
        let kept_start = (half.first + rank * kept_each).min(half.end);
        let kept_end = (half.first + (rank + 1) * kept_each).min(half.end);
        let kept = kept_start..kept_end;
        let here = if rank == 0 { half.from..kept_end } else { kept.clone() };
        check!(!kept.is_empty(), "TP2 CED rank {rank} has 0 kept rows in layer {}", half.layer);
        Ok(Self {
            spread: Spread::Blocks,
            rank,
            ranks,
            here,
            kept,
            io_base: half.from,
            each: here_each,
            each_kept: kept_each,
        })
    }

    fn io_here(&self) -> Range<usize> {
        self.here.start - self.io_base..self.here.end - self.io_base
    }

    fn io_kept(&self) -> Range<usize> {
        self.kept.start - self.io_base..self.kept.end - self.io_base
    }

    /// Absolute position of the first key in the gathered block. Pass::leave_out
    /// has already advanced inline by io_base for a trimmed CED layer. A
    /// ping-pong sub-batch keeps the original inline and a zero io_base.
    fn block_origin(&self, inline: Option<u32>, from: usize) -> Option<u32> {
        inline.map(|first| first + (from - self.io_base) as u32)
    }
}

/// Rows in a part of `Rows::shared` that starts at `start` for each row that there is room for.
fn part(rows: &Rows, start: usize, which: &Range<usize>, bytes: usize) -> Range<usize> {
    let start = rows.scale.len() * start;
    start + which.start * bytes..start + which.end * bytes
}

/// Where `all_heads_inner` writes the `wo_b` output of this rank's SP rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SpOut {
    /// TP4 `run_shared`: BF16 local slice into `rows.attended`.
    Attended,
    /// Hybrid SP bridge: BF16 slice -> `ring.gather` -> FP32 widen all `kept` rows into `rows.output`.
    /// When `share_tops` is true (TP2 CED upper layers `20..37`), chooser layers gather `tops`/`chosen`
    /// (and `blocks`/`candidates` at layer 20) into `Spread::All` so downstream shifted CED layers
    /// (`21..39`) reuse `self.found` and `self.blocks` bit-exactly.
    GatherOutput { share_tops: bool },
    /// Full-SP (`DS41_TP2_FULL_SP_PREFILL=1`): BF16 local slice via 3-stage warp-specialized TMA
    /// `tiles::sum_kept` directly into `rows.next[next_offset..next_offset + kept * HIDDEN]` (`u16`),
    /// with ZERO post-`wo_b` `ring.gather` and ZERO `bf16_to_floats` widen!
    /// When `found_offset` is `Some(at)`, chooser & attention index `self.found[at..at + kept]`
    /// (2-half Ping-Pong where Batch 0 and Batch 1 coexist inside `self.found`).
    LocalNextBf16 { next_offset: usize, found_offset: Option<usize> },
}

impl Attention {
    /// Whether `run_sp_to_output` can execute `Form::Blocks` SP prefill attention + TMA `wo_b`
    /// cleanly for `(world_size, m)` within `rows`'s existing buffers (zero extra GPU allocation).
    pub fn can_run_sp_to_output(&self, world_size: usize, m: usize, rows: &Rows) -> bool {
        if !(2..=RANKS).contains(&world_size) {
            return false;
        }
        let most = rows.scale.len();
        let each = sp_stride_for_world(world_size, m);
        let last_len = m.saturating_sub((world_size - 1) * each);
        let keys_start = (each * 2 * HEADS_ROW).next_multiple_of(256);
        let keys_end = keys_start.saturating_add(world_size * each * KEYS);
        last_len >= MAPPED
            && each * 2 * HEADS_ROW <= most * SHARED_JOINED
            && keys_end <= most * SHARED_QUERIES
            && world_size * each * HIDDEN * 2 <= most * SHARED_JOINED
            && each * HEADS_ROW <= rows.codes.len()
            && each * (HEADS_ROW / SCALED) <= rows.scales.len()
    }

    /// Whether TP2 CED-trimmed upper layers (`L20..L37`, `half.first >= half.from`) can run
    /// `Form::Blocks` SP attention + 3-stage TMA `tiles::sum_kept` `wo_b` cleanly within existing buffers.
    pub fn can_run_sp_ced_to_output(&self, world_size: usize, half: &Halves, rows: &Rows) -> bool {
        if world_size != 2 || half.layer < TRIMS || half.first < half.from || half.kept() == 0 {
            return false;
        }
        let most = rows.scale.len();
        let drop = half.first - half.from;
        let kept_each = sp_stride_for_world(world_size, half.kept());
        let last_kept = half.kept().saturating_sub(kept_each);
        let here_each = kept_each + drop;
        let keys_start = (kept_each * 2 * HEADS_ROW).next_multiple_of(256);
        let keys_end = keys_start.saturating_add(world_size * here_each * KEYS);
        let tops_gather = world_size * kept_each * TOP * size_of::<i32>();
        let search_scratch = rows.shared.len().saturating_sub(most * SHARED_SEARCH);
        last_kept >= MAPPED
            && half.kept() * TOP <= self.found.len()
            && kept_each * 2 * HEADS_ROW <= most * SHARED_JOINED
            && keys_end <= most * SHARED_QUERIES
            && world_size * kept_each * HIDDEN * 2 <= most * SHARED_JOINED
            && kept_each * HEADS_ROW <= rows.codes.len()
            && kept_each * (HEADS_ROW / SCALED) <= rows.scales.len()
            && tops_gather <= search_scratch
    }

    /// Runs `Form::Blocks` sequence-parallel attention (`all_heads` -> CQSP64 FlashMLA -> TMA `wo_b`)
    /// on each rank's `sp_stride_for_world` slice (including TP2 CED-trimmed upper layers `20..37` where
    /// `half.from > 0` / `half.first > half.from`), gathers compact BF16 outputs across ranks, and widens
    /// `half.kept()` rows into `rows.output[..half.kept() * HIDDEN]`.
    pub fn run_sp_to_output<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let sp_half = Halves { form: Form::Blocks, ..half };
        let ced_upper = sp_half.layer >= TRIMS && (sp_half.from > 0 || sp_half.first > sp_half.from);
        let (own, share_tops) = if ced_upper {
            check!(
                self.can_run_sp_ced_to_output(weights.ranks, &sp_half, rows),
                "run_sp_to_output CED preconditions violated for world={} layer={} from={} first={} end={}",
                weights.ranks,
                sp_half.layer,
                sp_half.from,
                sp_half.first,
                sp_half.end
            );
            (Own::for_ced_tp2(&sp_half, weights.rank, weights.ranks)?, true)
        } else {
            let own = Own::new(&sp_half, weights.rank, weights.ranks)?;
            let m = sp_half.rows();
            check!(
                sp_half.from == 0 && sp_half.first == 0 && self.can_run_sp_to_output(own.ranks, m, rows),
                "run_sp_to_output preconditions violated for world={} m={m}",
                own.ranks
            );
            (own, false)
        };
        let layer = &weights.layers[sp_half.layer];
        self.project_and_norm_shared(on, &own, layer, rows)?;
        self.all_heads_inner(on, sp_half, &own, layer, slots, pass, rows, SpOut::GatherOutput { share_tops })
    }

    /// True full-SP (`Form::Blocks`) attention for `PagedPrefill`: writes this rank's `own.kept`
    /// BF16 `wo_b` output directly into `rows.next[..own.kept.len() * HIDDEN]` via 3-stage
    /// warp-specialized TMA `tiles::sum_kept` (zero post-`wo_b` `ring.gather`, zero `bf16_to_floats`!).
    pub fn run_sp_local_bf16<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let sp_half = Halves { form: Form::Blocks, ..half };
        let own = Own::new(&sp_half, weights.rank, weights.ranks)?;
        let m = sp_half.rows();
        check!(
            sp_half.from == 0 && sp_half.first == 0 && self.can_run_sp_to_output(own.ranks, m, rows),
            "run_sp_local_bf16 preconditions violated for world={} m={m}",
            own.ranks
        );
        let layer = &weights.layers[sp_half.layer];
        self.project_and_norm_shared(on, &own, layer, rows)?;
        self.all_heads_inner(
            on,
            sp_half,
            &own,
            layer,
            slots,
            pass,
            rows,
            SpOut::LocalNextBf16 { next_offset: 0, found_offset: None },
        )
    }

    /// 2-half Ping-Pong full-SP (`Form::Two`) attention for one contiguous sub-batch `batch_rows`
    /// (`0..half_m` or `half_m..rows_count`) on `L0..L19`: writes this rank's `wo_b` BF16 output directly
    /// into `rows.next[packed_row_offset * HIDDEN ..]` and stores/reads `self.found` at `packed_row_offset`
    /// so Batch 0 and Batch 1 coexist inside `rows.next` and `self.found` with zero extra VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sp_local_bf16_batch<E>(
        &mut self, on: On<'_>, half: Halves, batch_rows: Range<usize>, packed_row_offset: usize, weights: &Weights<E>,
        slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let batch_half = Halves {
            form: Form::Blocks,
            from: batch_rows.start,
            first: batch_rows.start,
            end: batch_rows.end,
            ..half
        };
        let own = Own::for_batch(&batch_rows, weights.rank, weights.ranks)?;
        check!(
            batch_half.layer < TRIMS
                && self.can_run_sp_to_output(own.ranks, batch_rows.len(), rows)
                && (packed_row_offset + own.kept.len()) * TOP <= self.found.len(),
            "run_sp_local_bf16_batch preconditions violated for world={} batch={batch_rows:?} packed={packed_row_offset}",
            own.ranks
        );
        let layer = &weights.layers[batch_half.layer];
        self.project_and_norm_shared(on, &own, layer, rows)?;
        self.all_heads_inner(
            on,
            batch_half,
            &own,
            layer,
            slots,
            pass,
            rows,
            SpOut::LocalNextBf16 { next_offset: packed_row_offset * HIDDEN, found_offset: Some(packed_row_offset) },
        )
    }

    /// From this rank's rows in `rows.codes` and `rows.input` to those in `rows.attended`.
    pub(super) fn run_shared<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (layer, own) = (&weights.layers[half.layer], Own::new(&half, weights.rank, weights.ranks)?);
        if own.spread == Spread::Fourths {
            let program = &kernels.prefill.cyclic;
            let (all, count) = (half.from..half.end, own.here.len());
            program.share_meta(
                stream,
                &*kernels.one(count.div_ceil(256), 256, |shape| program.prepare_share_meta(shape))?,
                &*pass.read_rows(stream, Part::Slots, all.clone())?,
                &*pass.read_rows(stream, Part::Positions, all)?,
                &mut *stream.write(&mut self.dealt.slots, ..count)?,
                &mut *stream.write(&mut self.dealt.positions, ..count)?,
                half.from as u32,
                own.rank as u32,
            )?;
        }
        self.project_and_norm_shared(on, &own, layer, rows)?;
        // Rows of fourths know which entries they read only if they have chosen them as such.
        let chose = self.holds.as_ref().is_some_and(|holds| holds.spread == Spread::Fourths);
        let all_heads = match own.spread {
            Spread::Fourths => layer.chooser.is_some() || chose,
            _ => half.layer < TRIMS || own.ranks != RANKS,
        };
        if all_heads {
            self.all_heads_inner(on, half, &own, layer, slots, pass, rows, SpOut::Attended)
        } else {
            self.own_heads(on, half, &own, layer, slots, pass, rows)
        }
    }

    /// Projects this rank's own SP slice (`down` TMA + `norm_to_fp8`).
    fn project_and_norm_shared<E>(
        &self, on: On<'_>, own: &Own, layer: &Layer<E>, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let io_here = own.io_here();
        // What the rows have in fp8 is no longer needed after this, and the queries' numbers take its place.
        let queries = part(rows, SHARED_QUERIES, &io_here, 2 * QUERY);
        {
            let to_keys = part(rows, SHARED_KEYS, &io_here, 2 * HEAD_WIDTH);
            let ([], [to, to_keys]) = stream.parts(&mut rows.shared, [], [queries.clone(), to_keys])?;
            let codes = stream.read(&rows.codes, of(&io_here, HIDDEN))?;
            let scales = stream.read(&rows.scales, of(&io_here, HIDDEN / SCALED))?;
            down(on, &layer.attention, codes, scales, to, to_keys)?;
        }
        let (count, program) = (own.here.len(), &kernels.attention.norm_to_fp8);
        program.norm_to_fp8(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_norm_to_fp8(shape))?,
            &*stream.read(&rows.shared, queries)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&layer.attention.query_norm, ..)?,
            &mut *stream.write(&mut rows.codes, of(&io_here, QUERY))?.of()?,
            &mut *stream.write(&mut rows.scales, of(&io_here, QUERY / SCALED))?,
            count as u32,
            EPSILON,
        )?;
        Ok(())
    }

    /// Each rank does all heads of its own rows, writing `wo_b` according to `out`.
    #[allow(clippy::too_many_arguments)]
    fn all_heads_inner<E>(
        &mut self, on: On<'_>, half: Halves, own: &Own, layer: &Layer<E>, slots: &mut Slots, pass: &mut Pass,
        rows: &mut Rows, out: SpOut,
    ) -> Result<()> {
        let On { kernels, stream, side, ring } = on;
        let (count, m, kept, number) = (own.here.len(), half.rows(), own.kept.len(), half.layer);
        let (io_here, io_kept) = (own.io_here(), own.io_kept());
        // On TP4, `kept * 2 * HEADS_ROW <= most * SHARED_OUTPUTS`; on TP2/TP3, `kept` is larger so place
        // compact MXFP8 keys right after `up`'s query buffer (strictly `< most * SHARED_QUERIES`).
        let start = if own.ranks == RANKS {
            rows.scale.len() * SHARED_OUTPUTS
        } else {
            (own.each_kept * 2 * HEADS_ROW).next_multiple_of(256)
        };
        // The keys of all rows in their order. Fourths come from the ring in another one, and are behind these first.
        let keys = start..start + m * KEYS;
        let sent = if own.spread == Spread::Fourths { keys.end.next_multiple_of(16) } else { start };
        let sent = sent..sent + own.ranks * own.each * KEYS;
        {
            let place = sent.start + own.rank * own.each * KEYS;
            let new = part(rows, SHARED_KEYS, &io_here, 2 * HEAD_WIDTH);
            let ([new], [to]) = stream.parts(&mut rows.shared, [new], [place..place + count * KEYS])?;
            let program = &kernels.prefill.encode;
            program.norm_and_pack(
                stream,
                &*kernels.one(count, 256, |shape| program.prepare_norm_and_pack(shape))?,
                &*new.of()?,
                &*stream.nothing()?,
                &*stream.read(&layer.attention.key_norm, ..)?,
                &*self.places(own.spread, pass).positions(stream, own.here.clone())?,
                &*self.speeds_of(stream, number)?,
                &mut *to.of()?,
                count as u32,
                EPSILON,
            )?;
        }
        stream.record(&self.ready)?;
        side.comm.wait_for(&self.ready)?;
        ring.gather(&side.comm, &mut side.comm.write(&mut rows.shared, sent.clone())?)?;
        side.comm.record(&self.arrived)?;
        {
            let codes = stream.read(&rows.codes, of(&io_kept, QUERY))?;
            let scales = stream.read(&rows.scales, of(&io_kept, QUERY / SCALED))?;
            let to = stream.write(&mut rows.shared, ..kept * 2 * HEADS_ROW)?;
            let positions = self.places(own.spread, pass).positions(stream, own.kept.clone())?;
            up(on, &layer.attention, codes, scales, 0..HEADS, &positions, &self.speeds_of(stream, number)?, to)?;
        }
        stream.wait_for(&self.arrived)?;
        if own.spread == Spread::Fourths {
            let ([sent], [keys]) = stream.parts(&mut rows.shared, [sent.clone()], [keys.clone()])?;
            let (program, words) = (&kernels.prefill.cyclic, KEYS / 16);
            let blocks = (m * words).div_ceil(256).min(BLOCKS);
            program.unpack_rows(
                stream,
                &*kernels.one(blocks, 256, |shape| program.prepare_unpack_rows(shape))?,
                &*sent.of()?,
                &mut *keys.of()?,
                half.from as u32,
                own.each as u32,
                words as u32,
            )?;
        }
        if layer.compressor.is_some() && !half.is_compressed() {
            let input = io_here.start;
            self.compress_shared_for_world(
                on, layer, number, half.from..half.end, own.rank, own.ranks, input, false, slots, pass, rows,
            )?;
        }
        let (found_offset, share_tops) = match out {
            SpOut::LocalNextBf16 { found_offset, .. } => (found_offset, false),
            SpOut::GatherOutput { share_tops } => (None, share_tops),
            SpOut::Attended => (None, false),
        };
        if layer.chooser.is_some() {
            if let Some(at) = found_offset {
                let (_, tops) = self.choose_shared(on, half, own, layer, sent, false, slots, pass, rows)?;
                self.holds = None;
                self.find_at(on, number, Spread::Blocks, own.kept.clone(), tops, of(&(at..at + kept), TOP), slots, pass)?;
            } else if share_tops {
                self.choose_shared(on, half, own, layer, sent, true, slots, pass, rows)?;
                self.find(on, number, Spread::All, half.first..half.end, half.first..half.end, To::Pass(half.first), slots, pass)?;
            } else {
                let (its, tops) = self.choose_shared(on, half, own, layer, sent, false, slots, pass, rows)?;
                self.find(on, number, own.spread, own.kept.clone(), its, tops, slots, pass)?;
            }
        }
        self.attend_all(on, half, own, &layer.attention, keys.clone(), found_offset, share_tops, slots, pass, rows)?;
        keep_coded_window(on, half, keys, slots, pass, rows)?;
        match out {
            SpOut::GatherOutput { .. } => back_all_to_output(on, &layer.attention, own, half.kept(), rows),
            SpOut::LocalNextBf16 { next_offset, .. } => {
                back_all_local_next_bf16(on, &layer.attention, own, next_offset, rows)
            }
            SpOut::Attended => back_all(on, &layer.attention, kept, rows),
        }
    }

    /// Each own row chooses its entries. If later layers have all rows again, the ranks tell each other. Returns which
    /// rows of the pass these are, and where their choice is.
    #[allow(clippy::too_many_arguments)]
    fn choose_shared<E>(
        &mut self, on: On<'_>, half: Halves, own: &Own, layer: &Layer<E>, between: Range<usize>, share_tops: bool,
        slots: &mut Slots, pass: &Pass, rows: &mut Rows,
    ) -> Result<(Range<usize>, To)> {
        let (number, kept) = (half.layer, half.first..half.end);
        let chooser = layer.chooser.as_ref().ok_or_else(|| Error::new(format!("layer {number} can't choose")))?;
        let texts = pass.texts(kept.clone());
        let entries = index::entries(&texts, number);
        let io_kept = own.io_kept();
        let numbers = (io_kept.start * QUERY, io_kept.start);
        let mut asks = Choosing {
            chooser,
            layer: number,
            spread: own.spread,
            rows: own.kept.clone(),
            texts: Vec::new(),
            entries,
            codes: numbers.0,
            input: numbers.1,
            together: None,
            tops: To::Pass(own.kept.start),
            blocks: To::Pass(own.kept.start),
        };
        if own.spread != Spread::Fourths {
            asks.texts = from_zero(pass.texts(own.kept.clone()), own.kept.start);
            if entries <= TOP {
                // This is so little that each rank does it for all rows.
                asks = Choosing { rows: kept.clone(), tops: To::Pass(half.first), blocks: To::Pass(half.first), ..asks };
            }
            self.choose(on, &asks, slots, pass, rows)?;
            if share_tops && entries > TOP {
                self.gather_blocks_choices(on, half, own, number == TRIMS && entries >= MANY, rows)?;
            }
            self.own_blocks = None;
            return Ok((own.kept.clone(), To::Pass(own.kept.start)));
        }
        check!(texts.len() == 1, "only the rows of one prompt are dealt out");
        asks.texts = vec![(texts[0].slot, 0..own.kept.len())];
        let first = To::Pass(half.first);
        let stays = half.stays && (number != TRIMS || entries <= MANY || half.blocks_stay);
        if entries <= TOP && !stays {
            let stream = on.stream;
            let positions = pass.read_rows(stream, Part::Positions, kept.clone())?.of()?;
            let Self { chosen, tops, candidates, blocks, .. } = self;
            let mut to = index::Chosen {
                tops, counts: chosen, at: half.first, blocks, block_counts: candidates, blocks_at: half.first,
            };
            index::all_of(on, positions, number, &mut to)?;
        }
        asks.tops = if stays { first } else { To::Own(0) };
        asks.blocks = match self.own_blocks {
            _ if number == TRIMS && stays => first,
            Some((row, at)) if number > TRIMS && entries > MANY => {
                let before = half.own_for_world(own.ranks, own.rank, half.first).start.checked_sub(row);
                at.after(before.ok_or_else(|| Error::new("layer 20 left out rows that a later layer has"))?)
            }
            _ => To::Own(0),
        };
        if number > TRIMS && entries > MANY && self.own_blocks.is_none() {
            self.share_blocks(on, half, own)?;
        }
        self.choose(on, &asks, slots, pass, rows)?;
        if number == TRIMS {
            self.own_blocks = stays.then(|| (half.own_for_world(own.ranks, own.rank, half.first).start, asks.blocks));
        }
        if !stays && entries > TOP {
            self.tell_others(on, half, own, between, rows)?;
            if number == TRIMS && entries >= MANY {
                self.tell_blocks(on, half, own, rows)?;
            }
        }
        Ok((half.own_for_world(own.ranks, own.rank, half.first), asks.tops))
    }

    /// Takes the own rows of the blocks of entries that layer 20 has chosen when each rank knew them for all rows.
    fn share_blocks(&mut self, on: On<'_>, half: Halves, own: &Own) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (rows, kept) = (half.first..half.end, own.kept.len());
        let (program, blocks) = (&kernels.prefill.cyclic, [super::BLOCKS / 256, kept]);
        program.share_candidates(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.prepare_share_candidates(shape))?,
            &*stream.read(&self.blocks, of(&rows, super::BLOCKS))?.of()?,
            &*stream.read(&self.candidates, rows)?,
            &mut *stream.write(&mut self.dealt.blocks, ..kept * super::BLOCKS)?.of()?,
            &mut *stream.write(&mut self.dealt.candidates, ..kept)?,
            half.first as u32,
            own.rank as u32,
        )?;
        Ok(())
    }

    /// Gives all ranks what the own rows have chosen. `between` starts where `Rows::shared` has room for that.
    fn tell_others(
        &mut self, on: On<'_>, half: Halves, own: &Own, between: Range<usize>, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (kept, all, each) = (own.kept.len(), half.first..half.end, own.each_kept * BEST);
        let packed = between.start..between.start + own.ranks * each;
        let (place, program) = (packed.start + own.rank * each, &kernels.prefill.cyclic);
        let blocks = |rows: usize| (rows * BEST / 16).div_ceil(256).min(BLOCKS);
        program.pack_best(
            stream,
            &*kernels.one(blocks(kept), 256, |shape| program.prepare_pack_best(shape))?,
            &*stream.read(&self.dealt.tops, ..kept * TOP)?.of()?,
            &*stream.read(&self.dealt.chosen, ..kept)?,
            &mut *stream.write(&mut rows.shared, place..place + kept * BEST)?.of()?,
        )?;
        ring.gather(stream, &mut stream.write(&mut rows.shared, packed.clone())?)?;
        program.unpack_best(
            stream,
            &*kernels.one(blocks(all.len()), 256, |shape| program.prepare_unpack_best(shape))?,
            &*stream.read(&rows.shared, packed)?.of()?,
            &mut *stream.write(&mut self.tops, of(&all, TOP))?.of()?,
            &mut *stream.write(&mut self.chosen, all)?,
            half.first as u32,
            own.each_kept as u32,
        )?;
        Ok(())
    }

    /// The same for the blocks that layer 20 has chosen, and for how many these are.
    fn tell_blocks(&mut self, on: On<'_>, half: Halves, own: &Own, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (all, each) = (half.first..half.end, own.each_kept);
        let (start, program) = (rows.scale.len() * SHARED_SEARCH, &kernels.prefill.cyclic);
        let Self { blocks, candidates, dealt, .. } = self;
        let blocks = stream.write(blocks, of(&all, super::BLOCKS))?.of::<u32>()?;
        let its_blocks = stream.read(&dealt.blocks, ..each * super::BLOCKS)?.of::<u8>()?;
        let counts = stream.write(candidates, all)?;
        let its_counts = stream.read(&dealt.candidates, ..each)?.of::<u8>()?;
        for (own_part, mut to, width) in [(its_blocks, blocks, super::BLOCKS), (its_counts, counts, 1)] {
            let sent = start..start + own.ranks * own_part.len();
            ring.gather_from(stream, &own_part, &mut stream.write(&mut rows.shared, sent.clone())?)?;
            program.unpack_word_rows(
                stream,
                &*kernels.one(BLOCKS, 256, |shape| program.prepare_unpack_word_rows(shape))?,
                &*stream.read(&rows.shared, sent)?.of()?,
                &mut *to,
                half.first as u32,
                each as u32,
                width as u32,
            )?;
        }
        Ok(())
    }

    /// Gathers `self.tops` + `self.chosen` (and at layer 20, `self.blocks` + `self.candidates`) across
    /// ranks on TP2 CED-trimmed upper layers (`20..37`) using the post-`choose` `SHARED_SEARCH` scratch
    /// region so every downstream layer (`21..39`, shifted by CED) has full `Spread::All` choices.
    fn gather_blocks_choices(
        &mut self, on: On<'_>, half: Halves, own: &Own, with_blocks: bool, rows: &mut Rows,
    ) -> Result<()> {
        fn gather_buf<T: crate::memory::Plain>(
            on: On<'_>, scratch: usize, own: &Own, all: &Range<usize>, buf: &mut crate::memory::Buffer<T>,
            width: usize, rows: &mut Rows,
        ) -> Result<()> {
            let On { stream, ring, .. } = on;
            let own_elems = own.kept.len() * width;
            let each_bytes = own.each_kept * width * size_of::<T>();
            let total_bytes = own.ranks * each_bytes;
            let all_elems = all.len() * width;
            check!(
                scratch + total_bytes <= rows.shared.len(),
                "CED choice gather ({total_bytes} B) exceeds SHARED_SEARCH scratch"
            );
            let place = scratch + own.rank * each_bytes;
            stream.copy(
                stream.write(&mut rows.shared, place..place + own_elems * size_of::<T>())?.of::<T>()?,
                stream.read(buf, of(&own.kept, width))?,
            )?;
            ring.gather(stream, &mut stream.write(&mut rows.shared, scratch..scratch + total_bytes)?)?;
            stream.copy(
                stream.write(buf, of(all, width))?,
                stream.read(&rows.shared, scratch..scratch + all_elems * size_of::<T>())?.of::<T>()?,
            )?;
            Ok(())
        }
        let scratch = rows.scale.len() * SHARED_SEARCH;
        let all = half.first..half.end;
        gather_buf(on, scratch, own, &all, &mut self.tops, TOP, rows)?;
        gather_buf(on, scratch, own, &all, &mut self.chosen, 1, rows)?;
        if with_blocks {
            gather_buf(on, scratch, own, &all, &mut self.blocks, super::BLOCKS, rows)?;
            gather_buf(on, scratch, own, &all, &mut self.candidates, 1, rows)?;
        }
        Ok(())
    }

    /// All heads of the own rows, whose outputs end in `rows.codes`. `launch_prefill_csa2_flash_attn_cqsp64`.
    #[allow(clippy::too_many_arguments)]
    fn attend_all(
        &self, on: On<'_>, half: Halves, own: &Own, weights: &weights::Attention, keys: Range<usize>,
        found_offset: Option<usize>, share_tops: bool, slots: &Slots, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (m, number, source) = (own.kept.len(), half.layer, source_for(half.layer));
        // The rows that go in are all in a row if they are fourths, or if the pass says so.
        let origin = match own.spread {
            Spread::Fourths => pass.texts(half.from..half.end).first().map(|text| text.from as u32),
            _ => own.block_origin(pass.inline, half.from),
        };
        let (tops, found) = if let Some(at) = found_offset {
            (To::Pass(own.kept.start), source.is_some().then(|| at..at + m))
        } else if share_tops {
            let (tops, found) = self.known(Spread::All, &own.kept);
            (tops, found.filter(|_| source.is_some()))
        } else {
            let known = if own.spread == Spread::Fourths {
                half.own_for_world(own.ranks, own.rank, half.first)
            } else {
                own.kept.clone()
            };
            let (tops, found) = self.known(own.spread, &known);
            (tops, found.filter(|_| source.is_some()))
        };
        let several = origin.is_some() && m >= SEVERAL && (source.is_none() || found.is_some());
        let places = self.places(own.spread, pass);
        let program = &kernels.prefill.encode;
        program.turns(
            stream,
            &*kernels.one(m.div_ceil(8), 256, |shape| program.prepare_turns(shape))?,
            &*places.positions(stream, own.kept.clone())?,
            &*self.speeds_of(stream, number)?,
            &mut *stream.write(&mut rows.codes, ..m * HEADS_ROW)?.of()?,
            if several { 4 } else { 1 },
        )?;
        let queries = stream.read(&rows.shared, ..m * 2 * HEADS_ROW)?.of()?;
        let keys = stream.read(&rows.shared, keys)?.of()?;
        let (tops, counts) = self.best(stream, tops, m)?;
        let found = match &found {
            Some(found) => Some(stream.read(&self.found, of(found, TOP))?),
            None => None,
        };
        let entries = match source {
            Some(_) => stream.read(&slots.entries, ..)?.of()?,
            None => stream.nothing()?,
        };
        let (of_slots, positions) =
            (places.slots(stream, own.kept.clone())?, places.positions(stream, own.kept.clone())?);
        let sink = stream.read(&weights.sink, ..)?;
        let codes = stream.write(&mut rows.codes, ..m * HEADS_ROW)?;
        let scales = stream.write(&mut rows.scales, ..m * HEADS_ROW / SCALED)?;
        let origin = origin.map_or(-1, |origin| origin as i32);
        macro_rules! several {
            ($name:ident, $prepare:ident, $blocks:expr, $found:expr) => {{
                let program = &kernels.prefill.$name;
                program.$name(
                    stream,
                    &*kernels.one_sharing($blocks, 256, 100928, |shape| program.$prepare(shape))?,
                    &*queries,
                    &*keys,
                    &*stream.nothing()?,
                    &*stream.read(&slots.ring, ..)?.of()?,
                    &*entries,
                    &*$found,
                    &*counts,
                    &*of_slots,
                    &*positions,
                    &*sink,
                    &*stream.nothing()?,
                    true,
                    &mut *stream.nothing_mut()?,
                    &mut *codes.of()?,
                    &mut *scales.of()?,
                    SCORE,
                    number as u32,
                    LAYERS as u32,
                    origin,
                )?;
            }};
        }
        macro_rules! single {
            ($name:ident, $prepare:ident, $tops:expr) => {{
                let program = &kernels.prefill.$name;
                program.$name(
                    stream,
                    &*kernels.one_sharing(m, 256, 101184, |shape| program.$prepare(shape))?,
                    &*queries,
                    &*keys,
                    &*stream.nothing()?,
                    &*stream.read(&slots.ring, ..)?.of()?,
                    &*match origin {
                        ..0 => pass.read_rows(stream, Part::Window, own.kept.clone())?.of()?,
                        _ => stream.nothing()?,
                    },
                    &*entries,
                    &*if source.is_some() { stream.read(&slots.tables, ..)? } else { stream.nothing()? },
                    &*$tops,
                    &*counts,
                    &*of_slots,
                    &*positions,
                    &*sink,
                    &*stream.nothing()?,
                    true,
                    &mut *stream.nothing_mut()?,
                    &mut *codes.of()?,
                    &mut *scales.of()?,
                    SCORE,
                    number as u32,
                    LAYERS as u32,
                    source.unwrap_or(0) as u32,
                    TABLE as u32,
                    origin,
                    1,
                )?;
            }};
        }
        match (several, found, source) {
            // `env_prefill_fa_fast_start`, 3 by default. Only a shared layer's rows are many enough.
            (true, Some(found), _) if number < TRIMS => {
                several!(attend_rows_early, prepare_attend_rows_early, m, found.of()?)
            }
            (true, Some(found), _) => several!(attend_rows, prepare_attend_rows, m.div_ceil(4), found.of()?),
            (true, None, _) => several!(attend_window, prepare_attend_window, m.min(48), stream.nothing()?),
            (false, Some(found), _) => single!(attend_full, prepare_attend_full, found),
            (false, None, Some(_)) => single!(attend_full_by_page, prepare_attend_full_by_page, tops),
            (false, None, None) => single!(attend_full_by_page, prepare_attend_full_by_page, stream.nothing()?),
        }
        Ok(())
    }

    /// The ranks give each other what their rows' queries are made of, and each does a quarter of the heads for all.
    #[allow(clippy::too_many_arguments)]
    fn own_heads<E>(
        &mut self, on: On<'_>, half: Halves, own: &Own, layer: &Layer<E>, slots: &mut Slots, pass: &mut Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (count, m, kept, most) = (own.here.len(), half.rows(), half.kept(), rows.scale.len());
        let packed = 0..own.ranks * own.each * PACKED;
        let window = &kernels.prefill.window;
        {
            let place = own.rank * own.each * PACKED;
            let new = part(rows, SHARED_KEYS, &own.here, 2 * HEAD_WIDTH);
            let ([], [new, to]) = stream.parts(&mut rows.shared, [], [new, place..place + count * PACKED])?;
            window.norm_and_pack_row(
                stream,
                &*kernels.one(count, 256, |shape| window.prepare_norm_and_pack_row(shape))?,
                &mut *new.of()?,
                &*stream.nothing()?,
                &*stream.read(&layer.attention.key_norm, ..)?,
                &*self.places(own.spread, pass).positions(stream, own.here.clone())?,
                &*self.speeds_of(stream, half.layer)?,
                &*stream.read(&rows.codes, of(&own.here, QUERY))?.of()?,
                &*stream.read(&rows.scales, of(&own.here, QUERY / SCALED))?.of()?,
                &mut *to.of()?,
                count as u32,
                EPSILON,
            )?;
        }
        ring.gather(stream, &mut stream.write(&mut rows.shared, packed.clone())?)?;
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        {
            let ([packed], [keys]) = stream.parts(&mut rows.shared, [packed], [keys.clone()])?;
            let codes = stream.write(&mut rows.codes, ..kept * QUERY)?;
            let scales = stream.write(&mut rows.scales, ..kept * QUERY / SCALED)?;
            let each = own.each as u32;
            if own.spread == Spread::Fourths {
                window.unpack_all_ranks(
                    stream,
                    &*kernels.one(m, 128, |shape| window.prepare_unpack_all_ranks(shape))?,
                    &*packed.of()?,
                    &mut *codes.of()?,
                    &mut *scales.of()?,
                    &mut *keys.of()?,
                    half.from as u32,
                    m as u32,
                    (half.first - half.from) as u32,
                    each,
                )?;
            } else {
                window.unpack_other_ranks(
                    stream,
                    &*kernels.one(m, 128, |shape| window.prepare_unpack_other_ranks(shape))?,
                    &*packed.of()?,
                    &mut *codes.of()?,
                    &mut *scales.of()?,
                    &mut *keys.of()?,
                    m as u32,
                    each,
                    own.rank as u32,
                )?;
            }
        }
        let shard = Shard::of(own.rank, own.ranks, &layer.attention)?;
        self.queries_sharded(on, half, shard, &layer.attention, pass, rows)?;
        if layer.chooser.is_some() {
            self.choose_and_tell(on, half, own, layer, slots, pass, rows)?;
        }
        self.attend_whole_sharded(on, half, shard, &layer.attention, slots, pass, rows)?;
        keep_window(on, half, keys, slots, pass, rows)?;
        back_swapped(on, &layer.attention, half, own, rows)
    }

    /// Each rank chooses for its own rows, and then all know the entries of all rows.
    #[allow(clippy::too_many_arguments)]
    fn choose_and_tell<E>(
        &mut self, on: On<'_>, half: Halves, own: &Own, layer: &Layer<E>, slots: &mut Slots, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        check!(own.spread == Spread::Blocks, "layer {} has fourths that don't know their entries", half.layer);
        let entries = index::entries(&pass.texts(0..half.end), half.layer);
        self.choose_shared(on, half, own, layer, 0..0, false, slots, pass, rows)?;
        let all = own.ranks * own.each;
        if entries > TOP {
            ring.gather(stream, &mut stream.write(&mut self.tops, ..all * TOP)?.of()?)?;
            ring.gather(stream, &mut stream.write(&mut self.chosen, ..all)?.of()?)?;
            if half.layer == TRIMS && entries >= MANY {
                ring.gather(stream, &mut stream.write(&mut self.blocks, ..all * super::BLOCKS)?.of()?)?;
                ring.gather(stream, &mut stream.write(&mut self.candidates, ..all)?.of()?)?;
            }
        }
        let rows = 0..half.end;
        self.find(on, half.layer, Spread::All, rows.clone(), rows, To::Pass(0), slots, pass)
    }
}

/// The slots keep the keys of their last 128 rows, which are in fp8 here.
fn keep_coded_window(
    on: On<'_>, half: Halves, keys: Range<usize>, slots: &mut Slots, pass: &Pass, rows: &mut Rows,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (all, m) = (half.from..half.end, half.rows());
    if pass.texts(all.clone()).len() == 1 && m > WINDOW {
        let program = &kernels.prefill.encode;
        program.commit_window(
            stream,
            &*kernels.one(WINDOW, 32, |shape| program.prepare_commit_window(shape))?,
            &*stream.read(&rows.shared, keys)?.of()?,
            &*pass.read_rows(stream, Part::Slots, all.clone())?.of()?,
            &*pass.read_rows(stream, Part::Positions, all)?.of()?,
            &mut *stream.write(&mut slots.ring, ..)?.of()?,
            m as u32,
            half.layer as u32,
            LAYERS as u32,
        )?;
        return Ok(());
    }
    let start = rows.scale.len() * SHARED_KEYS;
    let plain = start..start + m * 2 * HEAD_WIDTH;
    {
        let ([keys], [plain]) = stream.parts(&mut rows.shared, [keys], [plain.clone()])?;
        let program = &kernels.core.slots;
        program.unpack_window(
            stream,
            &*kernels.one(m.div_ceil(8), 256, |shape| program.prepare_unpack_window(shape))?,
            &*keys.of()?,
            &mut *plain.of()?,
            m as u32,
        )?;
    }
    keep_window(on, half, plain, slots, pass, rows)
}

/// Sequence-parallel `back_all` writing each rank's BF16 output slice directly into `rows.shared[0..]`
/// via 3-stage warp-specialized TMA `tiles::sum_kept` (when scratch fits, else `tiles::sum`), gathering
/// all ranks' slices in-place via `ring.gather`, and widening `0..kept_all * HIDDEN` BF16 -> FP32 into `rows.output`.
fn back_all_to_output(
    on: On<'_>, weights: &weights::Attention, own: &Own, kept_all: usize, rows: &mut Rows,
) -> Result<()> {
    let On { kernels, stream, ring, .. } = on;
    let kept = own.kept.len();
    let start = rows.scale.len() * SHARED_JOINED;
    let (codes, scales) = (start..start + kept * JOINED, start + kept * JOINED..start + kept * (JOINED + JOINED / SCALED));
    {
        let x = stream.read(&rows.codes, ..kept * HEADS_ROW)?;
        let x_scales = stream.read(&rows.scales, ..kept * HEADS_ROW / SCALED)?;
        let ([], [to, to_scales]) = stream.parts(&mut rows.shared, [], [codes.clone(), scales.clone()])?;
        back::join(on, x, x_scales, &weights.join, 0..GROUPS, to, to_scales)?;
    }
    let row_bytes = HIDDEN * size_of::<u16>();
    let place = own.rank * own.each_kept * row_bytes..own.rank * own.each_kept * row_bytes + kept * row_bytes;
    let gathered = 0..own.ranks * own.each_kept * row_bytes;
    check!(gathered.end <= start, "SP gather buffer {} overlaps join codes at {start}", gathered.end);
    check!(kept >= MAPPED, "back_all_to_output requires kept ({kept}) >= MAPPED ({MAPPED})");
    let kept_scratch_start = gathered.end.next_multiple_of(256);
    if kept_scratch_start + tiles::SUM_KEPT_SCRATCH_BYTES <= start {
        let kept_scratch = kept_scratch_start..kept_scratch_start + tiles::SUM_KEPT_SCRATCH_BYTES;
        let ([x, x_scales], [to, kept_buf]) = stream.parts(&mut rows.shared, [codes, scales], [place, kept_scratch])?;
        tiles::sum_kept(on, &Matrix::rows(x, x_scales, JOINED)?, &weights.out, to.of()?, kept_buf.of()?)?;
    } else {
        let ([x, x_scales], [to]) = stream.parts(&mut rows.shared, [codes, scales], [place])?;
        tiles::sum(on, &Matrix::rows(x, x_scales, JOINED)?, &weights.out, to.of()?)?;
    }
    ring.gather(stream, &mut stream.write(&mut rows.shared, gathered)?)?;
    let program = &kernels.ring.link;
    let elems = kept_all * HIDDEN;
    let blocks = elems.div_ceil(4 * 256).min(256).max(1);
    program.bf16_to_floats(
        stream,
        &*kernels.one(blocks, 256, |shape| program.prepare_bf16_to_floats(shape))?,
        &*stream.read(&rows.shared, 0..elems * size_of::<u16>())?.of()?,
        &mut *stream.write(&mut rows.output, ..elems)?,
    )?;
    Ok(())
}

/// True full-SP `back_all`: writes ONLY this rank's `own.kept.len()` BF16 rows directly into
/// `rows.next[next_offset..next_offset + kept * HIDDEN]` via 3-stage warp-specialized TMA
/// `tiles::sum_kept` (48 persistent CTAs, dedicated TMA producer warp, `evict_last` L2 weight pinning),
/// with ZERO post-`wo_b` `ring.gather` and ZERO `bf16_to_floats` widen!
fn back_all_local_next_bf16(
    on: On<'_>, weights: &weights::Attention, own: &Own, next_offset: usize, rows: &mut Rows,
) -> Result<()> {
    let On { stream, .. } = on;
    let kept = own.kept.len();
    let start = rows.scale.len() * SHARED_JOINED;
    let (codes, scales) = (start..start + kept * JOINED, start + kept * JOINED..start + kept * (JOINED + JOINED / SCALED));
    {
        let x = stream.read(&rows.codes, ..kept * HEADS_ROW)?;
        let x_scales = stream.read(&rows.scales, ..kept * HEADS_ROW / SCALED)?;
        let ([], [to, to_scales]) = stream.parts(&mut rows.shared, [], [codes.clone(), scales.clone()])?;
        back::join(on, x, x_scales, &weights.join, 0..GROUPS, to, to_scales)?;
    }
    let elems = kept * HIDDEN;
    check!(kept >= MAPPED, "back_all_local_next_bf16 requires kept ({kept}) >= MAPPED ({MAPPED})");
    let to = stream.write(&mut rows.next, next_offset..next_offset + elems)?;
    if tiles::SUM_KEPT_SCRATCH_BYTES <= start {
        let ([x, x_scales], [kept_buf]) =
            stream.parts(&mut rows.shared, [codes, scales], [0..tiles::SUM_KEPT_SCRATCH_BYTES])?;
        tiles::sum_kept(on, &Matrix::rows(x, x_scales, JOINED)?, &weights.out, to, kept_buf.of()?)
    } else {
        let (x, x_scales) = (stream.read(&rows.shared, codes)?, stream.read(&rows.shared, scales)?);
        tiles::sum(on, &Matrix::rows(x, x_scales, JOINED)?, &weights.out, to)
    }
}

/// From the outputs of all heads to the row. The sums of the second product wait where the queries were.
fn back_all(on: On<'_>, weights: &weights::Attention, m: usize, rows: &mut Rows) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let start = rows.scale.len() * SHARED_JOINED;
    let (codes, scales) = (start..start + m * JOINED, start + m * JOINED..start + m * (JOINED + JOINED / SCALED));
    {
        let x = stream.read(&rows.codes, ..m * HEADS_ROW)?;
        let x_scales = stream.read(&rows.scales, ..m * HEADS_ROW / SCALED)?;
        let ([], [to, to_scales]) = stream.parts(&mut rows.shared, [], [codes.clone(), scales.clone()])?;
        back::join(on, x, x_scales, &weights.join, 0..GROUPS, to, to_scales)?;
    }
    if m >= MAPPED {
        let (x, scales) = (stream.read(&rows.shared, codes)?, stream.read(&rows.shared, scales)?);
        let to = stream.write(&mut rows.attended, ..m * HIDDEN)?;
        return tiles::sum(on, &Matrix::rows(x, scales, JOINED)?, &weights.out, to);
    }
    let blocks = (HIDDEN / 128 * m.div_ceil(128)).min(BLOCKS);
    let slab = ..blocks * (2 * 128 * 128) * 8;
    let ([x, x_scales], [slab]) = stream.parts(&mut rows.shared, [codes, scales], [0..slab.end])?;
    let (program, slice) = (&kernels.prefill.sum_in_slab, JOINED / RANKS);
    program.sum_in_slab(
        stream,
        &*kernels.one(blocks, 256, |shape| program.prepare_sum_in_slab(shape))?,
        &*x.of()?,
        &*x_scales.of()?,
        &*stream.read(&weights.out.weight, ..)?.of()?,
        &*stream.read(&weights.out.scale, ..)?.of()?,
        &mut *stream.write(&mut rows.attended, ..m * HIDDEN)?.of()?,
        &mut *slab.of()?,
        m as u32,
        HIDDEN as u32,
        slice as u32,
        JOINED as u32,
        slice as u64,
        (JOINED / SCALED) as u32,
        (slice / SCALED) as u64,
        JOINED as u32,
        HIDDEN as u32,
    )?;
    Ok(())
}

/// From the outputs of this rank's heads for all rows to the own rows: each rank does its part of the first product,
/// and gives it to the rank that has the row.
fn back_swapped(
    on: On<'_>, weights: &weights::Attention, half: Halves, own: &Own, rows: &mut Rows,
) -> Result<()> {
    check!(own.ranks == RANKS, "back_swapped requires TP4 (world_size={})", own.ranks);
    /// What the heads of a rank make of a row, the numbers that a group makes, and the groups of a rank.
    const READS: usize = HEADS_ROW / RANKS;
    const MADE: usize = JOINED / GROUPS;
    const OWN: usize = GROUPS / RANKS;
    let On { kernels, stream, ring, .. } = on;
    let (m, each, start) = (half.kept(), own.each_kept, rows.scale.len() * SHARED_OUTPUTS);
    let high = (each * RANKS).div_ceil(128);
    let program = &kernels.prefill.send_middle;
    let (sent, got) = (0..each * RANKS * SENT, start..start + each * RANKS * SENT);
    program.send_middle(
        stream,
        &*kernels.two([MADE / 128, high * OWN], [256, 1], |shape| program.prepare_send_middle(shape))?,
        &*stream.read(&rows.codes, ..m * READS)?.of()?,
        &*stream.read(&rows.scales, ..m * READS / SCALED)?.of()?,
        &*stream.read(&weights.join.weight, ..)?.of()?,
        &*stream.read(&weights.join.scale, ..)?.of()?,
        &mut *stream.write(&mut rows.shared, sent.clone())?.of()?,
        m as u32,
        (each * RANKS) as u32,
        MADE as u32,
        (READS / OWN) as u32,
        READS as u32,
        (READS / OWN) as u32,
        (own.rank * OWN * MADE) as u32,
        MADE as u32,
        if own.spread == Spread::Fourths { half.first as i32 } else { -1 },
        each as u32,
        high as u32,
    )?;
    {
        let ([sent], [mut got]) = stream.parts(&mut rows.shared, [sent], [got.clone()])?;
        ring.swap(stream, &sent, &mut got)?;
    }
    let (count, program) = (own.kept.len(), &kernels.prefill.sum_of_ranks);
    let blocks = [HIDDEN / 128, count.div_ceil(64)];
    program.sum_of_ranks(
        stream,
        &*kernels.two(blocks, [256, 1], |shape| program.prepare_sum_of_ranks(shape))?,
        &*stream.read(&rows.shared, got)?.of()?,
        &*stream.read(&weights.out.weight, ..)?.of()?,
        &*stream.read(&weights.out.scale, ..)?.of()?,
        &mut *stream.write(&mut rows.attended, ..count * HIDDEN)?.of()?,
        count as u32,
        each as u32,
        HIDDEN as u32,
        if count >= 2048 { 24 } else { 16 },
    )?;
    Ok(())
}

#[cfg(test)]
mod window_origin_tests {
    use super::*;
    use crate::layers::plan::plan_for_world;
    use crate::work::Kind;

    #[test]
    fn trimmed_keys_cover_every_live_query_window_on_both_ranks() {
        // The paged path plans replicated rows, then repartitions eligible layers.
        for rows in [1466, 2541, 2542, 2736, 8192, 16_384] {
            let halves = plan_for_world(1, Kind::PromptEnd, rows, Some(0)).unwrap();
            for base in [0, 16_384u32] {
                let mut inline = base;
                let mut previous = 0;
                for half in &halves {
                    inline += (half.from - previous) as u32; // Pass::leave_out
                    previous = half.from;
                    if half.layer < TRIMS || half.kept().saturating_sub(sp_stride_for_world(2, half.kept())) < MAPPED {
                        continue;
                    }
                    for rank in 0..2 {
                        let own = Own::for_ced_tp2(half, rank, 2).unwrap();
                        let origin = own.block_origin(Some(inline), half.from).unwrap();
                        assert_eq!(origin, base + half.from as u32);
                        assert_eq!(own.block_origin(None, half.from), None);
                        for query in own.kept {
                            let last = base as usize + query;
                            let first = (last + 1).saturating_sub(WINDOW);
                            // Any earlier key can only belong to a previous chunk.
                            assert!(first.max(base as usize) >= origin as usize);
                            assert!(last - (origin as usize) < half.rows());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ping_pong_preserves_second_batch_offset() {
        for batch in [0..4096, 4096..8192] {
            for rank in 0..2 {
                let own = Own::for_batch(&batch, rank, 2).unwrap();
                assert_eq!(own.block_origin(Some(8192), batch.start), Some(8192 + batch.start as u32));
                assert_eq!(own.block_origin(None, batch.start), None);
            }
        }
    }
}
