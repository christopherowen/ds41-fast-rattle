//! How the rows of a long prompt are cut: into two batches, each of these into a block for each rank, and what the
//! experts make of them into bands of columns, which go over the ring one after another. `MbView` and
//! `W2DirectMrBandPlan` (include/ds41_prefill_w2_direct_mr_plan.hpp).

use crate::check;
use crate::error::Result;
use crate::layers::plan::{Form, first_batch, own};
use crate::model::{HEAD_WIDTH, HEADS, HIDDEN, RANKS, SCALED};
use std::ops::Range;

/// Up to so many rows, the experts take both batches together. `resolve_auto_mode`.
const TOGETHER: usize = 8192;
/// The most rows of a batch: more than this would leave too few for the other one.
const MOST: usize = 9344;
/// The numbers in fp8 for which each row has room.
const WIDEST: usize = 8192;
/// Columns that the experts' last kernel works on at once.
pub const TILE: usize = 256;

/// One of the two batches, and the rows of it that this rank works on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    /// 0 or 1.
    pub which: usize,
    pub rank: usize,
    /// Its rows, among those of the pass.
    pub rows: Range<usize>,
    /// How many rows a rank has. The last one may have fewer.
    pub stride: usize,
    /// Those of this rank, among those of the pass.
    pub own: Range<usize>,
    /// Where the own rows are in buffers that have only them, first those of the first batch.
    pub packed: Range<usize>,
}

impl Batch {
    /// Both batches of a pass. `compute_microbatch_split` and `make_mb`.
    pub fn both(rows: usize, rank: usize) -> Result<[Self; 2]> {
        let first = first_batch(rows);
        check!(rank < RANKS && 1024 <= first && first <= MOST, "{first} of {rows} rows in the first batch");
        let one = |which: usize, rows: Range<usize>, before: usize| {
            let stride = rows.len().div_ceil(RANKS);
            // Only then all rows that a block may lack are missing in that of the last rank.
            check!(rows.len() >= 1024 && 3 * stride <= rows.len(), "a batch of {} rows", rows.len());
            let start = rows.start + rank * stride;
            let own = start..(start + stride).min(rows.end);
            Ok(Self { which, rank, rows, stride, packed: before..before + own.len(), own })
        };
        Ok([one(0, 0..first, 0)?, one(1, first..rows, first / RANKS)?])
    }

    /// All rows of a pass in one batch.
    pub fn one(rows: usize, rank: usize) -> Result<Self> {
        let stride = rows.div_ceil(RANKS);
        check!(rank < RANKS && 3 * stride < rows, "{rows} rows for each rank to have some");
        let own = rank * stride..((rank + 1) * stride).min(rows);
        Ok(Self { which: 0, rank, rows: 0..rows, stride, packed: 0..own.len(), own })
    }

    /// Where the own rows are among those of the batch.
    pub fn at(&self) -> usize {
        self.rank * self.stride
    }

    /// Where the own rows are in `Rows::codes`, with so many numbers each. The rows of a batch lie close together from
    /// the place on that its first one has if they are as wide as they can get.
    pub fn codes(&self, columns: usize) -> Range<usize> {
        let start = self.rows.start * WIDEST + self.at() * columns;
        start..start + self.own.len() * columns
    }

    /// The same in `Rows::scales`, with one for each 32 numbers.
    pub fn scales(&self, columns: usize) -> Range<usize> {
        let codes = self.codes(columns);
        codes.start / SCALED..codes.end / SCALED
    }

    /// Where the outputs of all heads are in `Rows::codes`, which only this rank has, for its own rows.
    pub fn heads(&self) -> Range<usize> {
        let start = self.rows.start * WIDEST;
        start..start + self.own.len() * HEADS * HEAD_WIDTH
    }

    /// Rows of the batch that aren't the own ones, for numbers that belong to the second half of a layer while the
    /// first half has its own at `own`: those of the next rank for rank 0, and those of rank 0 for all others.
    pub fn other(&self) -> Range<usize> {
        let start = self.rows.start + if self.rank == 0 { self.stride } else { 0 };
        start..start + self.own.len()
    }
}

/// How the experts' output goes over the ring: of a single batch, or of both together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bands {
    pub count: usize,
    /// The columns of a band, and how many tiles of `TILE` that is.
    pub columns: usize,
    pub tiles: usize,
    /// How many of these a kernel makes at once.
    pub made: usize,
    /// How many rows each rank gets. The ranks in `short`, a bit for each, have so many fewer.
    pub rows: usize,
    pub missing: usize,
    pub short: u32,
    /// If it is of both batches, where the rows of the second one start, and how many of either a rank gets.
    pub split: Option<[usize; 3]>,
}

impl Bands {
    /// `plan_w2_direct_mr_bands`. More rows go in more and smaller bands, so that the sums of one stay in the cache.
    /// Only a pass with a picture has more than 9,728 in one batch. A kernel makes half a band of these.
    fn new(rows: usize, part: usize, split: Option<[usize; 3]>) -> Self {
        let (count, tiles, made) = match rows {
            ..=4608 => (5, 4, 4),
            ..=9728 => (10, 2, 2),
            _ => (10, 2, 1),
        };
        let columns = tiles * TILE;
        const { assert!(HIDDEN == 20 * TILE) };
        // Only the last rank has fewer rows.
        let missing = part * RANKS - rows;
        let short = if missing > 0 { 1 << (RANKS - 1) } else { 0 };
        Self { count, columns, tiles, made, rows: part, missing, short, split }
    }

    /// `None` if there are too many rows to take both together. Then each batch has bands of its own.
    pub fn of_both([first, second]: &[Batch; 2]) -> Option<Self> {
        let split = [first.rows.end, first.stride, second.stride];
        (second.rows.end <= TOGETHER).then(|| Self::new(second.rows.end, first.stride + second.stride, Some(split)))
    }

    pub fn of(batch: &Batch) -> Self {
        Self::new(batch.rows.len(), batch.stride, None)
    }

    /// For rows that the ranks take by turns.
    pub fn of_turns(rows: Range<usize>) -> Self {
        let part = rows.len().div_ceil(RANKS);
        let all = Self::new(rows.len(), part, None);
        let short = |rank: &usize| own(Form::Fourths, *rank, rows.start, rows.end).len() < part;
        let short = (0..RANKS).filter(short).fold(0, |ranks, rank| ranks | 1 << rank);
        Self { missing: (short != 0).into(), short, ..all }
    }

    /// How many numbers a rank gets of each other one.
    pub fn values(&self) -> usize {
        self.rows * self.columns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_has_two_batches_and_blocks() {
        // The numbers of ds41-fast's trace.
        let [a, b] = Batch::both(9000, 0).unwrap();
        assert_eq!((a.rows.clone(), a.stride, a.own.clone(), a.packed.clone()), (0..4480, 1120, 0..1120, 0..1120));
        assert_eq!((b.rows.clone(), b.stride, b.own.clone(), b.packed.clone()), (
            4480..9000,
            1130,
            4480..5610,
            1120..2250
        ));
        assert_eq!((a.other(), b.other()), (1120..2240, 5610..6740));
        let [a, b] = Batch::both(7232, 0).unwrap();
        assert_eq!((a.stride, b.stride), (896, 912));
    }

    #[test]
    fn the_ranks_have_all_rows_between_them() {
        for rows in (7168..=16384).step_by(37) {
            for which in 0..2 {
                let of = |rank| Batch::both(rows, rank).unwrap()[which].clone();
                let mut next = of(0).rows.start;
                for rank in 0..RANKS {
                    let batch = of(rank);
                    assert_eq!((batch.own.start, batch.rows.start + batch.at()), (next, next));
                    assert!(batch.own.len() <= batch.stride && batch.own.len() + 3 >= batch.stride);
                    let other = batch.other();
                    assert!(other.end <= batch.own.start || batch.own.end <= other.start);
                    assert!(batch.rows.contains(&other.start) && other.end <= batch.rows.end);
                    next = batch.own.end;
                }
                assert_eq!(next, of(0).rows.end);
            }
        }
    }

    #[test]
    fn bands_have_all_columns() {
        for rows in 7168..=16384 {
            let both = Batch::both(rows, 3).unwrap();
            let mut all = vec![Bands::of(&both[0]), Bands::of(&both[1])];
            all.extend(Bands::of_both(&both));
            // `Ring::send_band_in` only takes such bands.
            assert!(all.iter().all(|bands| 4 * bands.values() > 512 << 10), "{rows} rows");
            for bands in all {
                assert_eq!(bands.count * bands.columns, HIDDEN);
                assert!(bands.missing < RANKS);
                assert!(4 * bands.values() <= 12 << 20, "a slot of the ring has room for it");
            }
        }
    }

    #[test]
    fn a_long_batch_is_made_in_halves() {
        let made = |rows| Bands::of(&Batch::one(rows, 0).unwrap()).made;
        assert_eq!([4608, 4609, 9728, 9729, 16384].map(made), [4, 2, 2, 1, 1]);
    }

    #[test]
    fn up_to_8192_rows_go_together() {
        let bands = Bands::of_both(&Batch::both(7232, 0).unwrap()).unwrap();
        assert_eq!(bands, Bands {
            count: 10,
            columns: 512,
            tiles: 2,
            made: 2,
            rows: 1808,
            missing: 0,
            short: 0,
            split: Some([3584, 896, 912])
        });
        assert_eq!(Bands::of_both(&Batch::both(8193, 0).unwrap()), None);
        let [a, b] = Batch::both(9000, 0).unwrap().map(|batch| Bands::of(&batch));
        assert_eq!((a.count, a.columns, a.values(), a.missing), (5, 1024, 1146880, 0));
        assert_eq!((b.count, b.columns, b.values(), b.missing), (5, 1024, 1157120, 0));
    }
}
