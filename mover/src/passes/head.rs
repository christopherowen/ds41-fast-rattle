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
use crate::model::{HEAD_ROWS, HIDDEN, RANKS};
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

/// Where things are in `lists`. Both lists have room for all tokens.
const MASKS: usize = 0;
const MASKS_LEFT: usize = 2 * HEAD_ROWS;
const FOUND: usize = 4 * HEAD_ROWS;
const LIST: usize = FOUND + 2 * LIKELY * WIDEST;
const LEFT: usize = LIST + HEAD_ROWS;

pub struct Head {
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
        Ok(Self {
            scores: device.zeros("d_cert_coarse", FEW * HEAD_ROWS)?,
            lists: device.zeros("d_cert_surv_ids", MOST * HEAD_ROWS / 4)?,
            counts: device.zeros("d_cert_n_surv", WIDEST)?,
            norms: device.zeros("d_cert_x_norms", WIDEST)?,
            bounds: device.zeros("d_cert_best_lb", WIDEST)?,
            seeds: device.zeros("d_cert_seed_v", WIDEST)?,
            sent: device.zeros("d_g16_thresholds", MOST * (1 + RANKS))?,
            best: device.zeros("d_arg_scores", FEW)?,
            tokens: device.zeros("d_arg_ids", FEW)?,
            own: device.zeros("d_lm_arg_local", FEW)?,
            gathered: device.zeros("d_lm_arg_gather", FEW * RANKS)?,
            here: device.pinned("h_lm_arg_out", FEW)?,
            bad: device.pinned_for_kernels("h_row_fault", FEW)?,
        })
    }

    /// Finds this rank's best token of the first `count` rows of `input`. In decode passes the ranks `share` the bounds
    /// of the best scores, so that fewer tokens are left. `run_lmhead_g16`.
    pub fn choose(
        &mut self, on: On<'_>, weights: &Weights, input: &Buffer<u16>, pass: &Pass, faults: &Faults, count: usize,
        share: bool,
    ) -> Result<()> {
        check!(0 < count && count <= FEW, "tokens for {count} rows");
        let each = count.div_ceil(count.div_ceil(MOST));
        for from in (0..count).step_by(each) {
            self.choose_some(on, weights, input, pass, faults, from..(from + each).min(count), share)?;
        }
        Ok(())
    }

    fn choose_some(
        &mut self, on: On<'_>, weights: &Weights, input: &Buffer<u16>, pass: &Pass, faults: &Faults,
        which: Range<usize>, share: bool,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (program, planes, rows) = (&kernels.head, &weights.packed_head, which.len());
        let first = (weights.rank * HEAD_ROWS) as u32;
        let numbers = rows * HEAD_ROWS;
        let wide = if rows <= NARROW { 1 } else { 2 };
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
        let found = FOUND..FOUND + 2 * LIKELY * rows;

        // How large each token's score can be, and the likely ones.
        let ([], [mut logits, mut most]) =
            stream.parts(&mut self.scores, [], [0..numbers, MOST * HEAD_ROWS..MOST * HEAD_ROWS + numbers])?;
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
        if share {
            let ([own], [all]) = stream.parts(&mut self.sent, [0..rows], [MOST..MOST + RANKS * rows])?;
            ring.gather_small(stream, &own.of()?, &mut all.of()?)?;
            let all = stream.read(&self.sent, MOST..MOST + RANKS * rows)?;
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
        let most = stream.read(&self.scores, MOST * HEAD_ROWS..MOST * HEAD_ROWS + numbers)?;
        let (masks, masks_left) = (MASKS..MASKS + wide * HEAD_ROWS, MASKS_LEFT..MASKS_LEFT + wide * HEAD_ROWS);
        let (list, left) = (LIST..LIST + HEAD_ROWS, LEFT..LEFT + HEAD_ROWS);
        {
            let ([], [mut ids, masks]) = stream.parts(&mut self.lists, [], [list.clone(), masks.clone()])?;
            let count = stream.write(&mut self.counts, ..1)?.shared()?;
            let blocks = HEAD_ROWS.div_ceil(256);
            if rows <= NARROW {
                let keep = &program.keep_tokens_16_chained;
                let launch = kernels.one(blocks, 256, |shape| keep.prepare_keep_tokens_16_chained(shape))?;
                let mut masks = masks.of()?;
                keep.keep_tokens_16_chained(
                    stream, &launch, &most, &best, &mut ids, &mut masks, &count, HEAD_ROWS as u32,
                )?;
            } else {
                let keep = &program.keep_tokens_64_chained;
                let launch = kernels.one(blocks, 256, |shape| keep.prepare_keep_tokens_64_chained(shape))?;
                let mut masks = masks.of()?;
                keep.keep_tokens_64_chained(
                    stream, &launch, &most, &best, &mut ids, &mut masks, &count, HEAD_ROWS as u32,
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
            let mut scores = stream.write(&mut self.scores, ..2 * room * HEAD_ROWS)?.of()?;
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
            &*stream.read(&self.scores, ..2 * room * HEAD_ROWS)?.of()?,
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
        let On { kernels, stream, .. } = on;
        let find = &kernels.core.slots;
        find.find_faults(
            stream,
            &*kernels.one(count, 256, |shape| find.prepare_find_faults(shape))?,
            &*stream.read(&rows.input, ..count * HIDDEN)?,
            &mut *stream.write_here(&mut self.bad, ..count)?,
        )?;
        // There is room for the coarse logits of as many rows.
        let logits = stream.write(&mut self.scores, ..count * HEAD_ROWS)?;
        let input = stream.read(&rows.input, ..count * HIDDEN)?;
        let product = if count <= 16 { products::plain_few } else { products::plain };
        product(on, &mut rows.large, input, &weights.head, logits)?;
        let program = &kernels.core.head;
        program.choose_tokens(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_choose_tokens(shape))?,
            &*stream.read(&self.scores, ..count * HEAD_ROWS)?,
            &*pass.read_rows(stream, Part::Seeds, 0..count)?.of()?,
            &*pass.read_rows(stream, Part::SampledAt, 0..count)?.of()?,
            &*pass.read_rows(stream, Part::Temperatures, 0..count)?.of()?,
            &*stream.read(&masks.limited, ..masked.end)?,
            &*stream.read(&masks.allowed, ..masked.end * MASK)?,
            &mut *stream.write(&mut self.best, ..count)?,
            &mut *stream.write(&mut self.tokens, ..count)?.of()?,
            &*faults.head()?,
            HEAD_ROWS as u32,
            (weights.rank * HEAD_ROWS) as u32,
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
        let own = on.stream.read(&self.own, ..count)?.of()?;
        on.ring.gather_small(on.stream, &own, &mut on.stream.write(&mut self.gathered, ..count * RANKS)?.of()?)
    }

    /// Finds the best of them on the GPU. `rt_lm_head_reduce4_argmax_kernel`.
    pub fn reduce(&mut self, on: On<'_>, count: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.core.head;
        program.best_of_ranks(
            stream,
            &*kernels.one(count.div_ceil(32), 32, |shape| program.prepare_best_of_ranks(shape))?,
            &*stream.read(&self.gathered, ..count * RANKS)?.of()?,
            &mut *stream.write(&mut self.own, ..count)?.of()?,
        )?;
        Ok(())
    }

    /// Copies `count` candidates of this rank to the host, or those of all ranks for one row.
    pub fn send(&mut self, on: On<'_>, count: usize) -> Result<()> {
        on.stream.get(&mut self.here, 0, &self.own, ..count)
    }

    pub fn send_gathered(&mut self, on: On<'_>) -> Result<()> {
        on.stream.get(&mut self.here, 0, &self.gathered, ..RANKS)
    }

    pub fn sent_gathered(&self) -> Result<[Candidate; RANKS]> {
        let here = self.here.values(..RANKS)?;
        Ok(std::array::from_fn(|rank| here[rank]))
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
    let words = own.iter().flat_map(|of| [of.0, of.1.into()]);
    let bytes: Vec<u8> = words.flat_map(u64::to_le_bytes).collect();
    let all = ring.gather_host(&bytes)?;
    check!(all.len() == RANKS * bytes.len(), "{} bytes of the ranks' candidates", all.len());
    let word = |at: usize| u64::from_le_bytes(std::array::from_fn(|byte| all[8 * at + byte]));
    let of = |rank: usize, row: usize| {
        let at = 2 * (rank * own.len() + row);
        Candidate(word(at), word(at + 1) as u32, 0)
    };
    Ok((0..own.len()).map(|row| best(std::array::from_fn(|rank| of(rank, row)), rank)).collect())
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
}
