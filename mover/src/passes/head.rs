//! Chooses the next token of rows from their state after the last layer. `run_lmhead_g16` of
//! `src/runtime/16b_lm_head_g16.cuh`, and what `29_decode_forward.cuh` does before and after it.
//!
//! Each rank has a quarter of the vocabulary. Few tokens can win, so most are ruled out by a coarse form of the
//! weights: from that comes a bound for each token's score, and from the exact scores of 768 likely tokens one for the
//! best score. The tokens that are left get a finer bound, and only those that are left then an exact score.

use crate::error::{Error, Result};
use crate::faults::Faults;
use crate::kernels::On;
use crate::layers::Rows;
use crate::memory::{Buffer, Pinned};
use crate::model::{HIDDEN, RANKS, SCALED, VOCABULARY};
use crate::orders::MASK;
use crate::pass::{FEW, Part, Pass};
use crate::products;
use crate::ring::Ring;
use crate::weights::Weights;
use crate::{check, device::Device};
use super::masks::{Masked, Masks};
use ds41_core::slots::Candidate;
use std::cmp::Ordering;
use std::ops::Range;

/// The most rows that the kernels take at a time.
const MOST: usize = 64;
/// The buffers have room for so many, as the ones of ds41-fast.
const WIDEST: usize = 96;
/// Up to so many rows a mask is one word. After that it is two.
const NARROW: usize = 16;
/// How many likely tokens a scan finds for each row.
const LIKELY: usize = 768;

/// Per-rank vocabulary row count for `world_size in 1..=4`, aligned to `SCALED = 32` (`ds41_tp_layout.hpp`).
pub const fn head_rows_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    let blocks = VOCABULARY / SCALED;
    let base = blocks / world_size;
    let spare = blocks % world_size;
    let owned_blocks = base + if rank < spare { 1 } else { 0 };
    Some(owned_blocks * SCALED)
}

/// First vocabulary token ID owned by `rank` for `world_size in 1..=4` (prefix sum of `head_rows_for_world`).
pub const fn head_row_offset_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    let mut offset = 0usize;
    let mut r = 0usize;
    while r < rank {
        if let Some(rows) = head_rows_for_world(r, world_size) {
            offset += rows;
        }
        r += 1;
    }
    Some(offset)
}

/// Dynamic offsets into `lists` for a rank owning `head_rows` vocabulary rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListLayout {
    masks: usize,
    masks_left: usize,
    found: usize,
    list: usize,
    left: usize,
}

impl ListLayout {
    const fn of(head_rows: usize) -> Self {
        let masks = 0;
        let masks_left = 2 * head_rows;
        let found = 4 * head_rows;
        let list = found + 2 * LIKELY * WIDEST;
        let left = list + head_rows;
        Self { masks, masks_left, found, list, left }
    }

    const fn total(head_rows: usize) -> usize {
        let l = Self::of(head_rows);
        let needed = l.left + head_rows;
        let base = MOST * head_rows / 4;
        if base >= needed { base } else { needed }
    }
}

pub struct Head {
    head_rows: usize,
    world_size: usize,
    /// The coarse logit of each token for each row, and after these how large its score can be. Then the exact scores
    /// take their place. `d_cert_coarse`.
    scores: Buffer<f32>,
    /// The tokens that are left, and for which rows. `d_cert_surv_ids`.
    lists: Buffer<u32>,
    /// How many are left after each step. `d_cert_n_surv`.
    counts: Buffer<u32>,
    /// The norm of each row, the bound of its best score, and a token. `d_cert_x_norms`, `d_cert_best_lb` and
    /// `d_cert_seed_v`.
    norms: Buffer<f32>,
    bounds: Buffer<u64>,
    seeds: Buffer<u64>,
    /// The bounds that this rank sends, and those of all. `d_g16_thresholds`.
    sent: Buffer<f32>,
    /// This rank's best token of each row and its score. `d_arg_scores` and `d_arg_ids`.
    best: Buffer<f64>,
    tokens: Buffer<i32>,
    /// The two together, those of all ranks, and the best of these. `d_lm_arg_local`, `d_lm_arg_gather` and
    /// `h_lm_arg_out`.
    own: Buffer<Candidate>,
    gathered: Buffer<Candidate>,
    here: Pinned<Candidate>,
    /// Which rows of `choose_among` had numbers that aren't any, or only zeros. `h_row_fault_`.
    bad: Pinned<u32>,
}

/// Which slots' faults make a score bad on the GPU.
#[derive(Clone, Copy)]
pub enum Suspects {
    /// Those of all rows of the pass.
    All,
    One(usize),
    /// None. The host looks at them.
    None,
}

/// Launches the first kernel that takes so many rows. `$launch` is what it is prepared with.
macro_rules! by_rows {
    ($on:ident, $rows:ident, $blocks:literal of $threads:literal, $launch:ident => [
        $($most:literal $kernel:ident $prepare:ident $bytes:literal)*
    ], $arguments:tt) => {
        match $rows {
            $(..=$most => {
                let program = &$on.kernels.head.$kernel;
                let $launch = $on.kernels.one_sharing($blocks, $threads, $bytes, |shape| program.$prepare(shape))?;
                program.$kernel $arguments?;
            })*
            rows => return Err(Error::new(format!("{rows} rows at a time in the head"))),
        }
    };
}

impl Head {
    pub fn new(device: &Device) -> Result<Self> {
        Self::new_for_world(device, 0, RANKS)
    }

    /// Allocates head scratch buffers sized for `(rank, world_size)` across TP1–TP4.
    pub fn new_for_world(device: &Device, rank: usize, world_size: usize) -> Result<Self> {
        let head_rows = head_rows_for_world(rank, world_size)
            .ok_or_else(|| Error::new(format!("unsupported head (rank={rank}, world_size={world_size})")))?;
        Ok(Self {
            head_rows,
            world_size,
            scores: device.zeros("d_cert_coarse", FEW * head_rows)?,
            lists: device.zeros("d_cert_surv_ids", ListLayout::total(head_rows))?,
            counts: device.zeros("d_cert_n_surv", WIDEST)?,
            norms: device.zeros("d_cert_x_norms", WIDEST)?,
            bounds: device.zeros("d_cert_best_lb", WIDEST)?,
            seeds: device.zeros("d_cert_seed_v", WIDEST)?,
            sent: device.zeros("d_g16_thresholds", MOST * (1 + world_size))?,
            best: device.zeros("d_arg_scores", FEW)?,
            tokens: device.zeros("d_arg_ids", FEW)?,
            own: device.zeros("d_lm_arg_local", FEW)?,
            gathered: device.zeros("d_lm_arg_gather", FEW * world_size)?,
            here: device.pinned("h_lm_arg_out", FEW)?,
            bad: device.pinned_for_kernels("h_row_fault", FEW)?,
        })
    }

    /// Finds this rank's best token of the first `count` rows of `input`. In decode passes the ranks `share` the bounds
    /// of the best scores, so that fewer tokens are left. `run_lmhead_g16`.
    pub fn choose<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, input: &Buffer<u16>, pass: &Pass, faults: &Faults, count: usize,
        share: bool,
    ) -> Result<()> {
        self.choose_for_world(on, weights, input, pass, faults, count, share, self.world_size)
    }

    /// Unified TP1–TP4 entry point for certified G16 head selection using world-parameterized
    /// `kernels/head` (`scan_*`, `scan_rests_*`, `join_bounds_*`) and `kernels/core` (`best_of_ranks`).
    ///
    /// Fails closed on any invalid `(rank, world_size)` or mismatched weight/scratch buffer shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn choose_for_world<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, input: &Buffer<u16>, pass: &Pass, faults: &Faults, count: usize,
        share: bool, world_size: usize,
    ) -> Result<()> {
        let head_rows = head_rows_for_world(weights.rank, world_size).ok_or_else(|| {
            Error::new(format!("unsupported head (rank={}, world_size={world_size})", weights.rank))
        })?;
        check!(0 < count && count <= FEW, "tokens for {count} rows");
        check!(
            weights.head.len() == head_rows * HIDDEN,
            "head weight shape mismatch for TP{world_size} rank {}: got {} elems, expected {}",
            weights.rank,
            weights.head.len(),
            head_rows * HIDDEN
        );
        check!(
            head_rows <= self.head_rows,
            "Head scratch sized for {} rows but TP{world_size} rank {} requires {head_rows} (use Head::new_for_world)",
            self.head_rows,
            weights.rank
        );
        let planes = &weights.packed_head;
        check!(
            planes.bounds.len() == head_rows
                && planes.finer.len() == head_rows
                && planes.coarse.len() == head_rows * 1440
                && planes.rest.len() == head_rows * 1440,
            "packed head planes mismatch for TP{world_size} rank {} (expected {head_rows} rows)",
            weights.rank
        );
        if share && world_size > 1 {
            check!(
                self.sent.len() >= MOST * (1 + world_size),
                "Head threshold buffer sized for {} elems, need {} for TP{world_size} sharing",
                self.sent.len(),
                MOST * (1 + world_size)
            );
        }
        let each = count.div_ceil(count.div_ceil(MOST));
        for from in (0..count).step_by(each) {
            self.choose_some(
                on,
                weights,
                input,
                pass,
                faults,
                from..(from + each).min(count),
                share,
                world_size,
                head_rows,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_some<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, input: &Buffer<u16>, pass: &Pass, faults: &Faults,
        which: Range<usize>, share: bool, world_size: usize, head_rows: usize,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (program, planes, rows) = (&kernels.head, &weights.packed_head, which.len());
        let first = head_row_offset_for_world(weights.rank, world_size)
            .ok_or_else(|| Error::new(format!("invalid head offset for rank {} world {world_size}", weights.rank)))?
            as u32;
        let numbers = rows * head_rows;
        let wide = if rows <= NARROW { 1 } else { 2 };
        let layout = ListLayout::of(head_rows);
        let input = stream.read(input, which.start * HIDDEN..which.end * HIDDEN)?;

        let begin = &program.start_rows_chained;
        begin.start_rows_chained(
            stream,
            &*kernels.one(rows, 256, |shape| begin.prepare_start_rows_chained(shape))?,
            &*input,
            &mut *stream.write(&mut self.norms, ..rows)?,
            &mut *stream.write(&mut self.bounds, ..rows)?,
            &mut *stream.write(&mut self.seeds, ..rows)?,
            &mut *stream.write(&mut self.counts, ..rows.max(3))?,
            rows as u32,
            HIDDEN as u32,
        )?;
        let input = input.of::<u128>()?;
        let seeds = pass.read_rows(stream, Part::Seeds, which.clone())?.of::<u64>()?;
        let positions = pass.read_rows(stream, Part::SampledAt, which.clone())?.of::<u64>()?;
        let heats = pass.read_rows(stream, Part::Temperatures, which.clone())?.of::<f32>()?;
        let whole = stream.read(&weights.head, ..)?.of::<u128>()?;
        let codes = stream.read(&planes.coarse, ..)?.of::<u128>()?;
        let rests = stream.read(&planes.rest, ..)?.of::<u128>()?;
        let bounds = stream.read(&planes.bounds, ..)?;
        let finer = stream.read(&planes.finer, ..)?;
        let norms = stream.read(&self.norms, ..rows)?;
        let found = layout.found..layout.found + 2 * LIKELY * rows;

        // How large each token's score can be, and the likely ones.
        let ([], [mut logits, mut most]) =
            stream.parts(&mut self.scores, [], [0..numbers, MOST * head_rows..MOST * head_rows + numbers])?;
        let mut likely = stream.write(&mut self.lists, found.clone())?.of()?;
        by_rows!(on, rows, 48 of 512, launch => [
            8 scan_8_16w prepare_scan_8_16w 81920
            16 scan_16_16w prepare_scan_16_16w 81920
            32 scan_32 prepare_scan_32 65536
            48 scan_48 prepare_scan_48 49152
            64 scan_64 prepare_scan_64 65536
        ], (
            stream, &launch, &input, &codes, &bounds, &norms, &seeds, &positions, &heats, &mut logits, &mut most,
            &mut likely, first,
        ));
        drop((logits, most, likely));

        // The best score is no less than that of a token whose exact score is known, on any rank.
        let exact = &program.seed_rows;
        exact.seed_rows(
            stream,
            &*kernels.one_sharing(rows, 256, 61696, |shape| exact.prepare_seed_rows(shape))?,
            &input,
            &whole,
            &norms,
            &seeds,
            &positions,
            &heats,
            &*stream.read(&self.lists, found)?.of()?,
            &mut *stream.write(&mut self.bounds, ..rows)?,
            &mut *stream.write(&mut self.sent, ..rows)?,
            &mut *stream.nothing_mut()?,
            LIKELY as u32,
            1,
            first,
        )?;
        if share && world_size > 1 {
            let ([own], [all]) = stream.parts(&mut self.sent, [0..rows], [MOST..MOST + world_size * rows])?;
            ring.gather_small(stream, &own.of()?, &mut all.of()?)?;
            let all = stream.read(&self.sent, MOST..MOST + world_size * rows)?;
            let mut bounds = stream.write(&mut self.bounds, ..rows)?;
            if rows <= NARROW {
                let join = &program.join_bounds_16;
                let launch = kernels.one(1, 16, |shape| join.prepare_join_bounds_16(shape))?;
                join.join_bounds_16(stream, &launch, &all, &mut bounds)?;
            } else {
                let join = &program.join_bounds_64;
                let launch = kernels.one(1, 64, |shape| join.prepare_join_bounds_64(shape))?;
                join.join_bounds_64(stream, &launch, &all, &mut bounds)?;
            }
        }

        // The tokens that may still win, and for which rows.
        let best = stream.read(&self.bounds, ..rows)?;
        let most = stream.read(&self.scores, MOST * head_rows..MOST * head_rows + numbers)?;
        let (masks, masks_left) = (
            layout.masks..layout.masks + wide * head_rows,
            layout.masks_left..layout.masks_left + wide * head_rows,
        );
        let (list, left) = (layout.list..layout.list + head_rows, layout.left..layout.left + head_rows);
        {
            let ([], [mut ids, masks]) = stream.parts(&mut self.lists, [], [list.clone(), masks.clone()])?;
            let count = stream.write(&mut self.counts, ..1)?.shared()?;
            let blocks = head_rows.div_ceil(256);
            if rows <= NARROW {
                let keep = &program.keep_tokens_16_chained;
                let launch = kernels.one(blocks, 256, |shape| keep.prepare_keep_tokens_16_chained(shape))?;
                let mut masks = masks.of()?;
                keep.keep_tokens_16_chained(
                    stream, &launch, &most, &best, &mut ids, &mut masks, &count, head_rows as u32,
                )?;
            } else {
                let keep = &program.keep_tokens_64_chained;
                let launch = kernels.one(blocks, 256, |shape| keep.prepare_keep_tokens_64_chained(shape))?;
                let mut masks = masks.of()?;
                keep.keep_tokens_64_chained(
                    stream, &launch, &most, &best, &mut ids, &mut masks, &count, head_rows as u32,
                )?;
            }
        }
        drop(most);

        // The same with the rest of their weights.
        {
            let logits = stream.read(&self.scores, ..numbers)?;
            let ([ids, masks], [mut ids_left, masks_left]) =
                stream.parts(&mut self.lists, [list, masks], [left.clone(), masks_left.clone()])?;
            let ([count], [count_left]) = stream.parts(&mut self.counts, [0..1], [1..2])?;
            let count_left = count_left.shared()?;
            by_rows!(on, rows, 48 of 512, launch => [
                8 scan_rests_8 prepare_scan_rests_8 81920
                16 scan_rests_16 prepare_scan_rests_16 81920
                32 scan_rests_32 prepare_scan_rests_32 65536
                48 scan_rests_48 prepare_scan_rests_48 49152
                64 scan_rests_64 prepare_scan_rests_64 65536
            ], (
                stream, &launch, &input, &rests, &finer, &norms, &seeds, &positions, &heats, &logits, &best, &ids,
                &*masks.of()?, &count, &count_left, &mut ids_left, &mut *masks_left.of()?, &mut *stream.nothing_mut()?,
                first,
            ));
        }

        // Exact scores of those that are left, and the best of them.
        let ids = stream.read(&self.lists, left)?;
        let count = stream.read(&self.counts, 1..2)?;
        let room = if rows <= NARROW { NARROW } else { MOST };
        {
            let masks = stream.read(&self.lists, masks_left)?;
            let mut scores = stream.write(&mut self.scores, ..2 * room * head_rows)?.of()?;
            by_rows!(on, rows, 48 of 256, launch => [
                16 score_list_16 prepare_score_list_16 61696
                32 score_list_32 prepare_score_list_32 51456
                48 score_list_48 prepare_score_list_48 71936
                64 score_list_64 prepare_score_list_64 92416
            ], (
                stream, &launch, &input, &whole, &norms, &seeds, &positions, &heats, &ids, &*masks.of()?, &count,
                &mut scores, first,
            ));
        }
        let last = &program.best_of_list;
        last.best_of_list(
            stream,
            &*kernels.one(rows, 256, |shape| last.prepare_best_of_list(shape))?,
            &*stream.read(&self.scores, ..2 * room * head_rows)?.of()?,
            &ids,
            &count,
            &norms,
            &mut *stream.write(&mut self.best, which.clone())?,
            &mut *stream.write(&mut self.tokens, which)?,
            &*faults.head()?,
            1,
            1,
            room as u32,
            first as i32,
        )?;
        Ok(())
    }

    /// The same with `masks`: in a row that has one, only the tokens in it may come. A bound for the best score would be
    /// one for a token that may not, so here all logits are made. `HeadPath::kDense`.
    pub fn choose_among(
        &mut self, on: On<'_>, weights: &Weights, rows: &mut Rows, pass: &Pass, faults: &Faults, count: usize,
        masks: &Masks, masked: Masked,
    ) -> Result<()> {
        check!(0 < count && count <= FEW, "tokens for {count} rows");
        masked.check(count)?;
        let first = head_row_offset_for_world(weights.rank, self.world_size)
            .ok_or_else(|| Error::new(format!("no tokens for rank {} of {}", weights.rank, self.world_size)))?;
        let head_rows = self.head_rows;
        let On { kernels, stream, .. } = on;
        let find = &kernels.core.slots;
        find.find_faults(
            stream,
            &*kernels.one(count, 256, |shape| find.prepare_find_faults(shape))?,
            &*stream.read(&rows.input, ..count * HIDDEN)?,
            &mut *stream.write_here(&mut self.bad, ..count)?,
        )?;
        // There is room for the coarse logits of as many rows.
        let logits = stream.write(&mut self.scores, ..count * head_rows)?;
        let input = stream.read(&rows.input, ..count * HIDDEN)?;
        let product = if count <= 16 { products::plain_few } else { products::plain };
        product(on, &mut rows.large, input, &weights.head, logits)?;
        let program = &kernels.core.head;
        program.choose_tokens(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_choose_tokens(shape))?,
            &*stream.read(&self.scores, ..count * head_rows)?,
            &*stream.read(&rows.input, ..count * HIDDEN)?,
            &*pass.read_rows(stream, Part::Seeds, 0..count)?.of()?,
            &*pass.read_rows(stream, Part::SampledAt, 0..count)?.of()?,
            &*pass.read_rows(stream, Part::Temperatures, 0..count)?.of()?,
            &*stream.read(&masks.limited, ..masked.end)?,
            &*stream.read(&masks.allowed, ..masked.end * MASK)?,
            &mut *stream.write(&mut self.best, ..count)?,
            &mut *stream.write(&mut self.tokens, ..count)?.of()?,
            &*faults.head()?,
            head_rows as u32,
            first as u32,
            MASK as u32,
        )?;
        Ok(())
    }

    /// Which rows of `choose_among` were bad, after the stream has ended.
    pub fn bad(&self, count: usize) -> Result<Vec<bool>> {
        Ok(self.bad.values(..count)?.iter().map(|&bad| bad != 0).collect())
    }

    /// Joins the scores and the tokens of `count` rows. A slot whose entries are bad gets a score that no token can
    /// have. `rt_lm_head_pack_arg_cands_kernel`.
    pub fn pack(
        &mut self, on: On<'_>, pass: &Pass, faults: &Faults, count: usize, suspects: Suspects, early: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.slots;
        let ((mut fault, mut cleared), told) = ((stream.nothing()?, 0), faults.read()?);
        let (mut bad, mut from, mut good) = (stream.nothing()?, stream.nothing()?, stream.nothing()?);
        let (mut slots, mut positions) = (stream.nothing()?, stream.nothing()?);
        match suspects {
            Suspects::All => {
                (bad, from, good) = (told.bad, told.from, told.good);
                (slots, positions) = (pass.read(stream, Part::Slots)?, pass.read(stream, Part::Positions)?);
            }
            Suspects::One(slot) => (fault, cleared) = faults.of(slot)?,
            Suspects::None => {}
        }
        let scores = stream.read(&self.best, ..count)?.of()?;
        let tokens = stream.read(&self.tokens, ..count)?.of()?;
        let mut own = stream.write(&mut self.own, ..count)?;
        let blocks = count.div_ceil(32);
        macro_rules! pack {
            ($kernel:ident $prepare:ident) => {
                program.$kernel(
                    stream,
                    &*kernels.one(blocks, 32, |shape| program.$prepare(shape))?,
                    &scores,
                    &tokens,
                    &mut own,
                    &fault,
                    cleared,
                    &bad,
                    &from,
                    &good,
                    &slots,
                    &positions,
                )?
            };
        }
        if early {
            pack!(pack_candidates_early prepare_pack_candidates_early);
        } else {
            pack!(pack_candidates prepare_pack_candidates);
        }
        Ok(())
    }

    /// Gets the candidates of all ranks for the first `count` rows.
    pub fn gather(&mut self, on: On<'_>, count: usize) -> Result<()> {
        self.gather_for_world(on, count, self.world_size)
    }

    /// World-parameterized candidate gather across `world_size in 1..=4` (no-op on TP1).
    pub fn gather_for_world(&mut self, on: On<'_>, count: usize, world_size: usize) -> Result<()> {
        check!((1..=RANKS).contains(&world_size) && count <= FEW, "bad gather count={count} world={world_size}");
        if world_size == 1 {
            return Ok(());
        }
        check!(
            self.gathered.len() >= count * world_size,
            "Head gather buffer too small ({} < {}) for TP{world_size}",
            self.gathered.len(),
            count * world_size
        );
        let own = on.stream.read(&self.own, ..count)?.of()?;
        on.ring
            .gather_small(on.stream, &own, &mut on.stream.write(&mut self.gathered, ..count * world_size)?.of()?)
    }

    /// Finds the best of them on the GPU. `rt_lm_head_reduce4_argmax_kernel`.
    pub fn reduce(&mut self, on: On<'_>, count: usize) -> Result<()> {
        self.reduce_for_world(on, count, self.world_size)
    }

    /// World-parameterized GPU candidate argmax reduction across `world_size in 1..=4` (no-op on TP1).
    pub fn reduce_for_world(&mut self, on: On<'_>, count: usize, world_size: usize) -> Result<()> {
        check!((1..=RANKS).contains(&world_size) && count <= FEW, "bad reduce count={count} world={world_size}");
        if world_size == 1 {
            return Ok(());
        }
        check!(
            self.gathered.len() >= count * world_size,
            "Head gather buffer too small ({} < {}) for TP{world_size}",
            self.gathered.len(),
            count * world_size
        );
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.head;
        program.best_of_ranks(
            stream,
            &*kernels.one(count.div_ceil(32), 32, |shape| program.prepare_best_of_ranks(shape))?,
            &*stream.read(&self.gathered, ..count * world_size)?.of()?,
            &mut *stream.write(&mut self.own, ..count)?.of()?,
        )?;
        Ok(())
    }

    /// Copies `count` candidates of this rank to the host, or those of all ranks for one row.
    pub fn send(&mut self, on: On<'_>, count: usize) -> Result<()> {
        on.stream.get(&mut self.here, 0, &self.own, ..count)
    }

    pub fn send_gathered(&mut self, on: On<'_>) -> Result<()> {
        self.send_gathered_for_world(on, self.world_size)
    }

    pub fn send_gathered_for_world(&mut self, on: On<'_>, world_size: usize) -> Result<()> {
        check!((1..=RANKS).contains(&world_size), "bad world_size {world_size}");
        if world_size == 1 {
            return on.stream.get(&mut self.here, 0, &self.own, ..1);
        }
        on.stream.get(&mut self.here, 0, &self.gathered, ..world_size)
    }

    pub fn sent_gathered(&self) -> Result<[Candidate; RANKS]> {
        let here = self.here.values(..RANKS)?;
        Ok(std::array::from_fn(|rank| here[rank]))
    }

    pub fn sent_gathered_for_world(&self, world_size: usize) -> Result<Vec<Candidate>> {
        check!((1..=RANKS).contains(&world_size), "bad world_size {world_size}");
        Ok(self.here.values(..world_size)?.to_vec())
    }

    /// What has come, after the stream has ended.
    pub fn sent(&self, count: usize) -> Result<Vec<Candidate>> {
        Ok(self.here.values(..count)?.to_vec())
    }
}

/// The token of the winning candidate, unless `numeric_guard::score_faulted`. Even a finite score can
/// mean that no rank had a candidate.
pub fn token(of: &Candidate) -> Option<u32> {
    let score = f64::from_bits(of.0);
    (score > -1e299 && score < 1e300).then_some(of.1)
}

/// The best of the four ranks' candidates, as the ranks find it when they compare in pairs: first with the neighbour,
/// and then with the other pair. A rank keeps its own unless the other one's is better, so with a score that isn't a
/// number they may not agree. `prompt_winner` and `hypercube_allreduce_argmax`.
pub fn best(of: [Candidate; RANKS], rank: usize) -> Candidate {
    let pair = |rank: usize| better(of[rank], of[rank ^ 1]);
    better(pair(rank), pair(rank ^ 2))
}

/// Unified TP1–TP4 candidate reduction matching `ds41-fast` v0.19.0.
///
/// Canonical rank order + NaN/Inf symmetry: if ANY rank reports `NaN` or `+Inf` (fault score `>= 1e300`),
/// EVERY rank returns the identical canonical fault candidate `Candidate(f64::INFINITY.to_bits(), 0, 0)`,
/// eliminating rank-order NaN disagreement across TP2/TP3/TP4.
pub fn best_for_world(of: &[Candidate], rank: usize, world_size: usize) -> Result<Candidate> {
    check!(
        (1..=RANKS).contains(&world_size) && of.len() == world_size && rank < world_size,
        "invalid candidate reduction world_size={world_size} rank={rank} len={}",
        of.len()
    );
    for &c in of {
        let s = f64::from_bits(c.0);
        if s.is_nan() || s >= 1e300 {
            return Ok(Candidate(f64::INFINITY.to_bits(), 0, 0));
        }
    }
    Ok(match world_size {
        1 => of[0],
        2 => better(of[0], of[1]),
        3 => better(better(of[0], of[1]), of[2]),
        4 => better(better(of[0], of[1]), better(of[2], of[3])),
        _ => unreachable!(),
    })
}

fn better(own: Candidate, other: Candidate) -> Candidate {
    let is_better = match f64::from_bits(other.0).partial_cmp(&f64::from_bits(own.0)) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Equal) => (other.1 as i32) < own.1 as i32,
        _ => false,
    };
    if is_better { other } else { own }
}

/// The best of all ranks for each candidate of this one, by way of the host. `allreduce_argmax`.
pub fn best_by_host(ring: &dyn Ring, rank: usize, own: &[Candidate]) -> Result<Vec<Candidate>> {
    best_by_host_for_world(ring, rank, RANKS, own)
}

/// Unified TP1–TP4 host candidate reduction. On TP1 (`world_size == 1`), returns `own` directly with zero I/O.
pub fn best_by_host_for_world(
    ring: &dyn Ring, rank: usize, world_size: usize, own: &[Candidate],
) -> Result<Vec<Candidate>> {
    check!((1..=RANKS).contains(&world_size) && rank < world_size, "bad world_size={world_size} rank={rank}");
    if world_size == 1 {
        return Ok(own.to_vec());
    }
    let words = own.iter().flat_map(|of| [of.0, of.1.into()]);
    let bytes: Vec<u8> = words.flat_map(u64::to_le_bytes).collect();
    let all = ring.gather_host(&bytes)?;
    check!(all.len() == world_size * bytes.len(), "{} bytes of the ranks' candidates", all.len());
    let word = |at: usize| u64::from_le_bytes(std::array::from_fn(|byte| all[8 * at + byte]));
    let of = |r: usize, row: usize| {
        let at = 2 * (r * own.len() + row);
        Candidate(word(at), word(at + 1) as u32, 0)
    };
    (0..own.len())
        .map(|row| {
            let cands: Vec<Candidate> = (0..world_size).map(|r| of(r, row)).collect();
            best_for_world(&cands, rank, world_size)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ranks_find_the_same_best_token() {
        let of = |score: f64, token| Candidate(score.to_bits(), token, 0);
        for (all, best_token) in [
            ([of(1.0, 5), of(2.0, 40000), of(1.5, 70000), of(-3.0, 100000)], 40000),
            ([of(2.0, 5), of(2.0, 40000), of(2.0, 70000), of(2.0, 100000)], 5),
            ([of(-1e300, 5), of(-1e300, 40000), of(-7.0, 70000), of(-1e300, 100000)], 70000),
        ] {
            (0..RANKS).for_each(|rank| assert_eq!(token(&best(all, rank)), Some(best_token)));
        }
        // An infinity says that the row is bad, on whichever rank.
        let bad = [of(1.0, 5), of(2.0, 40000), of(f64::INFINITY, 64640), of(1e10, 100000)];
        (0..RANKS).for_each(|rank| assert_eq!(token(&best(bad, rank)), None));
    }

    #[test]
    fn only_a_score_inside_the_sampling_interval_gives_a_token() {
        let low = -1e299_f64;
        let high = 1e300_f64;
        let of = |s: f64, token| Candidate(s.to_bits(), token, 0);
        for s in [-1e300, low.next_down(), low, high, high.next_up(), f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert_eq!(token(&of(s, 17)), None, "{s}");
        }
        for s in [low.next_up(), -0.0, 0.0, high.next_down()] {
            assert_eq!(token(&of(s, 17)), Some(17), "{s}");
        }
        // A rank can have no candidate even though another one has a winner.
        let empty = std::array::from_fn(|i| of(-1e300, i as u32));
        for rank in 0..RANKS {
            assert_eq!(token(&best(empty, rank)), None);
            for winner in 0..RANKS {
                let mut all = empty;
                all[winner] = of(-7.0, 17);
                assert_eq!(token(&best(all, rank)), Some(17));
                all[winner] = of(f64::INFINITY, 31);
                assert_eq!(token(&best(all, rank)), None);
            }
        }
    }

    #[test]
    fn head_rows_and_layouts_partition_vocab_across_tp1_to_tp4() {
        for world in 1..=RANKS {
            let mut sum = 0usize;
            for rank in 0..world {
                let rows = head_rows_for_world(rank, world).unwrap();
                let off = head_row_offset_for_world(rank, world).unwrap();
                assert_eq!(off, sum, "world={world} rank={rank}");
                assert_eq!(rows % SCALED, 0, "aligned to SCALED=32");
                assert_eq!(rows % 8, 0, "aligned to 8-token coarse tile");
                let layout = ListLayout::of(rows);
                assert_eq!(layout.masks, 0);
                assert!(layout.masks + 2 * rows <= layout.masks_left);
                assert!(layout.masks_left + 2 * rows <= layout.found);
                assert!(layout.found + 2 * LIKELY * WIDEST <= layout.list);
                assert!(layout.list + rows <= layout.left);
                assert!(layout.left + rows <= ListLayout::total(rows));
                sum += rows;
            }
            assert_eq!(sum, VOCABULARY, "world={world}");
            assert_eq!(head_rows_for_world(world, world), None);
        }
        assert_eq!(head_rows_for_world(0, 1), Some(129_280));
        assert_eq!(head_rows_for_world(0, 2), Some(64_640));
        assert_eq!(head_rows_for_world(1, 2), Some(64_640));
        assert_eq!(head_row_offset_for_world(1, 2), Some(64_640));
        assert_eq!(head_rows_for_world(0, 3), Some(43_104));
        assert_eq!(head_rows_for_world(1, 3), Some(43_104));
        assert_eq!(head_rows_for_world(2, 3), Some(43_072));
        assert_eq!(head_row_offset_for_world(2, 3), Some(86_208));
        assert_eq!(head_rows_for_world(3, 4), Some(32_320));
        assert_eq!(head_row_offset_for_world(3, 4), Some(96_960));
    }

    #[test]
    fn best_for_world_is_rank_and_nan_symmetric() {
        let of = |score: f64, token| Candidate(score.to_bits(), token, 0);
        let key = |c: Candidate| (c.0, c.1, c.2);
        for world in 1..=RANKS {
            let clean: Vec<Candidate> = (0..world).map(|r| of(r as f64, (r * 100 + 7) as u32)).collect();
            let expected = clean[world - 1];
            for rank in 0..world {
                assert_eq!(key(best_for_world(&clean, rank, world).unwrap()), key(expected));
            }
            for nan_rank in 0..world {
                let mut with_nan = clean.clone();
                with_nan[nan_rank] = of(f64::NAN, 999);
                for rank in 0..world {
                    let out = best_for_world(&with_nan, rank, world).unwrap();
                    assert_eq!(token(&out), None);
                    assert_eq!(key(out), key(Candidate(f64::INFINITY.to_bits(), 0, 0)));
                }
            }
        }
    }
}
