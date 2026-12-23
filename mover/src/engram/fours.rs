//! By what the Engram finds a row, and which rows of a block are the same. `include/ds41_vision_inject.hpp`, and
//! `include/ds41_engram_dedup.hpp`.

use std::collections::HashMap;
use std::ops::Range;

/// A token and the three before it, the nearest one first. `toks4`.
pub type Four = [u32; 4];

/// How many tokens before a row decide about it.
pub const BEFORE: usize = 3;
/// What stands for a token that isn't there. `kEngramPadTokenId`.
pub(super) const PAD: u32 = 2;
/// The token of a row that an image fills. `kImageTokenId`.
pub const IMAGE: u32 = 129264;

/// Fewer rows than this aren't compared, so many have to be the same as others, and at most so many of a hundred may be
/// left. `EngramDedupConfig`.
const COMPARED: usize = 17;
const SAVED: usize = 32;
const LEFT: usize = 95;
/// From more rows on cuBLASLt multiplies. A block doesn't change sides because some of its rows are the same.
const TILED: usize = 1024;

/// By what the rows of `tokens` are found. The first of them is at the position `from`, and `before` has the tokens in
/// front of it, the last one next to it. `None` for a row before which there are tokens that nobody knows.
/// `build_engram_toks4_with_image_boundary`.
pub fn fours(from: u32, before: &[u32], tokens: &[u32]) -> Vec<Option<Four>> {
    let token = |at: usize, back: usize| {
        if at >= back {
            return Some(tokens[at - back]);
        }
        let back = back - at;
        if back > from as usize { Some(PAD) } else { before.len().checked_sub(back).map(|at| before[at]) }
    };
    let four = |at: usize| {
        let mut four = [tokens[at], PAD, PAD, PAD];
        if tokens[at] == IMAGE {
            return Some(four);
        }
        for back in 1..=BEFORE {
            match token(at, back)? {
                // What is before an image has nothing to do with the text after it.
                IMAGE => break,
                known => four[back] = known,
            }
        }
        Some(four)
    };
    (0..tokens.len()).map(four).collect()
}

/// Rows of a block without those that are the same as an earlier one. `EngramDedupPlan`.
#[derive(Debug, PartialEq, Eq)]
pub struct Unlike {
    /// The rows that are left, counted from the first one of the block.
    pub chosen: Vec<u32>,
    /// For each row of the block which of these it is.
    pub sources: Vec<u32>,
}

/// `None` if too few are the same to be worth it. `build_exact_4gram_dedup_plan`.
pub fn unlike(fours: &[Four]) -> Option<Unlike> {
    let rows = fours.len();
    if rows < COMPARED {
        return None;
    }
    let (mut chosen, mut seen) = (Vec::new(), HashMap::with_capacity(rows));
    let sources = fours.iter().zip(0..).map(|(four, row)| {
        *seen.entry(four).or_insert_with(|| {
            chosen.push(row);
            chosen.len() as u32 - 1
        })
    });
    let sources: Vec<u32> = sources.collect();
    let left = chosen.len();
    let worth = rows - left >= SAVED && left * 100 <= rows * LEFT && (rows <= TILED || left > TILED);
    worth.then_some(Unlike { chosen, sources })
}

/// The most rows that are fetched and multiplied at a time. `kMaxEngramDedupChunk` and `kEngramFixedBlockRows`.
pub const BLOCK: usize = 2304;
const TOGETHER: usize = 2048;

/// The blocks in which rows are fetched: all ranks fetch all blocks, one after the other. If each rank works on a
/// quarter of the rows, no block has rows of two ranks, unless one block is enough for all. `engram_block_rows`.
pub fn blocks(rows: usize) -> Vec<Range<usize>> {
    if rows <= TOGETHER {
        return vec![0..rows];
    }
    let quarter = rows.div_ceil(4);
    let step = quarter.div_ceil(quarter.div_ceil(BLOCK));
    let parts = (0..rows).step_by(quarter).map(|from| from..(from + quarter).min(rows));
    parts.flat_map(|part| part.clone().step_by(step).map(move |from| from..(from + step).min(part.end))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_found_by_the_tokens_before_it() {
        let all = |from, before: &[u32], tokens: &[u32]| fours(from, before, tokens);
        assert_eq!(
            all(0, &[], &[10, 11, 12, 13, 14]),
            [[10, 2, 2, 2], [11, 10, 2, 2], [12, 11, 10, 2], [13, 12, 11, 10], [14, 13, 12, 11]].map(Some)
        );
        assert_eq!(all(1, &[9], &[10, 11]), [[10, 9, 2, 2], [11, 10, 9, 2]].map(Some));
        assert_eq!(all(7, &[5, 6, 7, 8, 9], &[10, 11]), [[10, 9, 8, 7], [11, 10, 9, 8]].map(Some));
        assert!(all(7, &[], &[]).is_empty());
    }

    #[test]
    fn tokens_that_nobody_knows_are_no_pads() {
        assert_eq!(fours(7, &[9], &[10, 11, 12, 13]), [None, None, Some([12, 11, 10, 9]), Some([13, 12, 11, 10])]);
        assert_eq!(fours(3, &[], &[10])[0], None);
        // Nothing before an image counts, so nobody has to know it.
        assert_eq!(fours(7, &[IMAGE], &[10, 11]), [[10, 2, 2, 2], [11, 10, 2, 2]].map(Some));
    }

    #[test]
    fn rows_of_images_stand_alone() {
        assert_eq!(
            fours(0, &[], &[10, IMAGE, IMAGE, 11, 12]),
            [[10, 2, 2, 2], [IMAGE, 2, 2, 2], [IMAGE, 2, 2, 2], [11, 2, 2, 2], [12, 11, 2, 2]].map(Some)
        );
    }

    #[test]
    fn rows_that_are_the_same_are_left_out() {
        let rows = |unlike: usize, all: usize| (0..all).map(|row| [(row % unlike) as u32, 2, 2, 2]).collect::<Vec<_>>();
        let found = unlike(&rows(100, 300)).unwrap();
        assert_eq!(found.chosen, (0..100).collect::<Vec<_>>());
        assert_eq!(found.sources[99..102], [99, 0, 1]);
        // Too few rows, too few of them the same, or too small a part of them.
        assert_eq!(unlike(&rows(1, 16)), None);
        assert_eq!(unlike(&rows(100, 131)), None);
        assert!(unlike(&rows(100, 132)).is_some());
        assert_eq!(unlike(&rows(961, 1000)), None);
        // Then fewer rows would go through another kernel.
        assert_eq!(unlike(&rows(1024, 2000)), None);
        assert!(unlike(&rows(1025, 2000)).is_some());
        assert!(unlike(&rows(500, 1000)).is_some());
    }

    #[test]
    fn no_block_has_rows_of_two_ranks() {
        assert_eq!(blocks(1200), [0..1200]);
        assert_eq!(blocks(5000), [0..1250, 1250..2500, 2500..3750, 3750..5000]);
        assert_eq!(blocks(9216).iter().map(|block| block.len()).collect::<Vec<_>>(), [2304; 4]);
        let odd = blocks(9219);
        assert_eq!(odd[..3], [0..1153, 1153..2305, 2305..3458]);
        for rows in [1, 2048, 2049, 7167, 9219, 16384] {
            let all = blocks(rows);
            assert_eq!((all[0].start, all.last().unwrap().end), (0, rows));
            assert!(all.windows(2).all(|two| two[0].end == two[1].start));
            assert!(all.iter().all(|block| (1..=BLOCK).contains(&block.len())));
        }
    }
}
