//! Which rows each layer of a pass works on, where they are, and with which kernels. `forward_tokens` finds this out
//! layer by layer; here it is decided before anything is launched.
//!
//! The upper layers of a prompt only fill the window of the last 128 tokens, and bring the last row to the head. So
//! each of them needs 127 rows less than the one below it, counted from the end of the prompt. Rows that no layer needs
//! any more are left out, and in most chunks of a long prompt no layer from 20 on runs at all.

use super::mixes::PARTED;
use crate::check;
use crate::error::Result;
use crate::model::{ENGRAM_LAYERS, LAYERS, RANKS};
use crate::work::Kind;
use std::ops::Range;

/// The most rows of a decode pass. `kDecodeGraphMaxM`.
pub const FEW: usize = 192;
/// The most rows of several prompts in one pass. `kPrefillBatchMaxRows`.
pub const TOGETHER: usize = 2048;
/// From so many rows on the ranks share them. `kSpMinRows`.
pub const SHARED: usize = 640;
/// As long as a layer needs so many rows, it stays with fourths. `env_ced_c4_cont_min_m`.
const STILL_SHARED: usize = 500;
/// From so many rows on, the layers of two batches overlap. `kMinPingPongChunkTokens`.
pub const LONG: usize = 7168;
/// The layer that compresses all rows for those above it, which only work on the last ones.
pub const TRIMS: usize = 20;
/// From `TRIMS` on, every fourth layer chooses entries, and the three after it read the same ones.
const CHOOSES: usize = 4;
/// All ranks have all rows again from this layer on, since the drafter wants their states. `env_ced_c4_exit_layer`.
const WHOLE: usize = 37;

/// How the rows of a layer are spread over the ranks, and which kernels run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// The rows of slots that write. Each rank has all of them, and kernels for a few rows run.
    Few,
    /// The rows of prompts, however few these are. Each rank has all of them.
    Many,
    /// Each rank has a block of a quarter of the rows. `sp_active`.
    Blocks,
    /// The rows of a long prompt in two batches, each in blocks. `long.rs` runs all layers of this form at once, and
    /// one batch computes while the bytes of the other are on their way. `forward_prefill_pingpong_range`.
    Two,
    /// Each rank has every fourth row, so that leaving out the first ones moves nothing. `sp_cyclic4`.
    Fourths,
}

/// What a layer has to do. The rows are counted from the first one of the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halves {
    pub layer: usize,
    pub form: Form,
    /// Whether the pass is of one prompt.
    pub alone: bool,
    /// The end of the rows: how many the pass has.
    pub end: usize,
    /// The first row that goes in, since the window needs it. `cur_off`.
    pub from: usize,
    /// The first row that comes out. There may be none, and then the layer only fills the window. `off_q_layer`.
    pub first: usize,
    /// Whether the layer has to make its input from the streams. Otherwise the layer before has done it.
    pub starts: bool,
    /// Whether its end makes the input of the next layer.
    pub goes_on: bool,
    /// Whether the layer and all that read the entries it chooses have fourths. Then no rank has to know those of the
    /// others' rows. `c4_dec_cqsp64_local_idx_mask_`.
    pub stays: bool,
    /// The same for the blocks of entries that `TRIMS` chooses for the layers after it that choose among them.
    pub blocks_stay: bool,
}

impl Halves {
    /// How many rows go in. `M`.
    pub fn rows(&self) -> usize {
        self.end - self.from
    }

    /// How many rows come out. `M_q`.
    pub fn kept(&self) -> usize {
        self.end - self.first
    }

    /// Whether other kernels find the mixes, in parts, while the ring adds up the output of each half. They do that for
    /// a few rows of prompts, if all of them go on.
    pub fn is_parted(&self) -> bool {
        self.form == Form::Many && self.rows() <= PARTED && self.kept() == self.rows()
    }

    /// Whether `Passes` has compressed all rows for this layer already. `kv_source_already_written`.
    pub fn is_compressed(&self) -> bool {
        self.layer == TRIMS && self.form != Form::Few
    }

    /// Where a rank has the rows from `first` on in the buffers of the streams (TP4 default).
    pub fn own(&self, rank: usize, first: usize) -> Range<usize> {
        own(self.form, rank, first, self.end)
    }

    /// World-size-aware row ownership (`world_size in 1..=4`, matches `tp_collective::sp_stride`).
    pub fn own_for_world(&self, world_size: usize, rank: usize, first: usize) -> Range<usize> {
        own_for_world(world_size, self.form, rank, first, self.end)
    }
}

/// Sequence-parallel (`Form::Blocks`) row stride per rank across `world_size in 1..=4`.
/// TP2 and TP3 round `ceil(rows / world_size)` up to an even count so 2:1 compressed KV pairs
/// never straddle a rank boundary (`tp_collective::sp_stride`).
pub const fn sp_stride_for_world(world_size: usize, rows: usize) -> usize {
    if world_size <= 1 {
        return rows;
    }
    let raw = rows.div_ceil(world_size);
    if world_size == 2 || world_size == 3 { (raw + 1) & !1 } else { raw }
}

/// Where a rank has the rows from `first` to `end`, in the buffers of the streams. In blocks these are at their own
/// places. Of the fourths, row `n` is the one at `n / 4` of rank `n % 4`.
pub fn own(form: Form, rank: usize, first: usize, end: usize) -> Range<usize> {
    own_for_world(RANKS, form, rank, first, end)
}

/// Unified TP1–TP4 row ownership (`ds41::tp::sp_stride` / `sp_rows` / `CyclicRows`).
/// TP2 and TP3 round block strides up to even so 2:1 compressed KV pairs never straddle ranks.
pub fn own_for_world(world_size: usize, form: Form, rank: usize, first: usize, end: usize) -> Range<usize> {
    if world_size <= 1 {
        return first..end;
    }
    let before = |row: usize| (row + world_size - 1 - rank) / world_size;
    match form {
        Form::Few | Form::Many => first..end,
        Form::Blocks | Form::Two => {
            let len = end.saturating_sub(first);
            let each = sp_stride_for_world(world_size, len);
            let at = |r: usize| (first + r * each).min(end);
            at(rank)..at(rank + 1)
        }
        Form::Fourths => before(first)..before(end),
    }
}

/// Front rows skipped by MoE experts under `DS41_CED_TAIL_ROWS` (`tp_exec/src/lib.rt::ced_dead_rows`).
/// Always leaves at least one live row when `rows > 0`, and never drops any row read downstream.
pub const fn ced_dead_rows(rows: usize, live: usize) -> usize {
    if rows <= 1 {
        return 0;
    }
    let keep = if live == 0 {
        1
    } else if live < rows {
        live
    } else {
        rows
    };
    rows - keep
}

/// Balanced long-prompt chunk sizing (`DS41_PREFILL_EVEN_ROWS`, `tp_exec/src/lib.rt::next_long_chunk`).
pub const fn next_long_chunk(remaining: usize, chunk: usize, even_rows: usize) -> usize {
    const GRANULE: usize = 128;
    const MIN_REST: usize = 1025;
    if remaining == 0 || chunk == 0 {
        return 0;
    }
    if remaining <= chunk {
        return remaining;
    }
    let n = remaining.div_ceil(chunk);
    let rest = remaining - (n - 1) * chunk;
    let rounded = (remaining / n).div_ceil(GRANULE) * GRANULE;
    let even = if rounded < chunk { rounded } else { chunk };
    if even_rows == 0 || rest >= even_rows || rest < MIN_REST || even < even_rows {
        chunk
    } else {
        even
    }
}

/// Whether `WS_LOAN` slots must be reclaimed before this pass uses the prefill workspace (`rows > 640`).
pub const fn ws_loan_must_reclaim(rows: usize) -> bool {
    rows > SHARED
}

/// How many of a long prompt's rows are in the first of its two batches: about half of them, in whole tiles of the
/// products. From 12,288 rows on it gets more, so that its own work covers the time in which the network brings what
/// the experts of the second one need. `compute_microbatch_split` and `compute_h16_asymmetric_split`.
pub fn first_batch(rows: usize) -> usize {
    const TILE: usize = 128;
    let first = if rows < 12288 { rows / 2 + TILE / 2 } else { rows * 563 / 1000 };
    first / TILE * TILE
}

/// How many tokens at the end of a prompt go into a layer. As many come out as go into the next one.
/// `ced_exact_win_tail_for_layer` and `ced_exact_compute_tail_for_layer`.
fn tail(layer: usize) -> usize {
    1 + 127 * (LAYERS - layer)
}

/// The layers of a pass with so many rows. For a prompt that is alone in it, `after` says how many of its tokens come
/// in later passes. If the layers end before `TRIMS`, that one still compresses all rows, and nothing else is left to
/// do.
pub fn plan(kind: Kind, rows: usize, after: Option<usize>) -> Result<Vec<Halves>> {
    plan_for_world(RANKS, kind, rows, after)
}

/// Unified TP1–TP4 layer planner: eliminates TP2 `m <= 3` bottlenecks and supports full batched chunked prefill
/// (`m = 1..16384`), TP1 replicated batched prefill (`Form::Many`), TP2 block-SP + CED tail trimming,
/// TP3 `sp_min = 256` + cyclic-3 tail, and TP4 reference layout.
pub fn plan_for_world(world_size: usize, kind: Kind, rows: usize, after: Option<usize>) -> Result<Vec<Halves>> {
    check!((1..=RANKS).contains(&world_size), "unsupported world_size {world_size}");
    check!(rows > 0, "a pass without rows");
    let sp_min = if world_size == 3 { 256 } else { SHARED };
    let mut form = match kind {
        Kind::Decode => {
            check!(rows <= FEW && after.is_none(), "{rows} rows of slots that write");
            Form::Few
        }
        Kind::Prompt | Kind::PromptEnd => {
            check!(after.is_some() || rows <= TOGETHER, "{rows} rows of several prompts");
            check!(kind == Kind::Prompt || after.is_none_or(|after| after == 0), "the end of a prompt that goes on");
            if world_size == 1 {
                Form::Many
            } else if rows >= LONG && after.is_some() {
                Form::Two
            } else if rows >= sp_min {
                Form::Blocks
            } else {
                Form::Many
            }
        }
    };
    // The first row that a layer needs.
    let needs = |layer: usize| match after {
        Some(after) if layer >= TRIMS => (rows + after).saturating_sub(tail(layer)).min(rows),
        _ => 0,
    };
    let mut layers: Vec<Halves> = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        let (from, first) = (needs(layer), if layer < TRIMS { 0 } else { needs(layer + 1) });
        if from == rows {
            break;
        }
        let cyclic_ok = world_size >= 3;
        form = match form {
            Form::Two | Form::Blocks if layer >= TRIMS && after.is_some() => match rows - from {
                _ if first == 0 && layer < WHOLE => form,
                m if cyclic_ok && m >= sp_min && layer < WHOLE => Form::Fourths,
                m if !cyclic_ok && world_size == 2 && m >= sp_min => Form::Blocks,
                _ => Form::Many,
            },
            Form::Fourths if layer >= WHOLE || rows - from < STILL_SHARED => Form::Many,
            _ => form,
        };
        if let Some(before) = layers.last_mut() {
            // Something else happens to the streams first: they change places, the Engram adds to them, or all rows are
            // compressed, for which another kernel makes the input in every form.
            let compresses = layer == TRIMS && form != Form::Few;
            before.goes_on = before.form == form && !ENGRAM_LAYERS.contains(&layer) && !compresses;
        }
        let starts = layers.last().is_none_or(|before| !before.goes_on);
        layers.push(Halves {
            layer,
            form,
            alone: after.is_some(),
            end: rows,
            from,
            first,
            starts,
            goes_on: false,
            stays: false,
            blocks_stay: false,
        });
        if first == rows {
            break;
        }
    }
    // A layer that has no rows any more reads nothing.
    let dealt: Vec<bool> = layers.iter().map(|half| half.form == Form::Fourths).collect();
    let stays = |layer: usize| dealt.get(layer).is_none_or(|&dealt| dealt);
    for half in &mut layers {
        half.stays = half.form == Form::Fourths && (half.layer..half.layer + CHOOSES).all(stays);
        half.blocks_stay = half.layer == TRIMS && (TRIMS + CHOOSES..LAYERS).step_by(CHOOSES).all(stays);
    }
    Ok(layers)
}

/// The same layers for a prompt with images, which runs in one batch however long it is. `vis_chunk_active_`.
pub fn in_one_batch(layers: &mut [Halves]) {
    layers.iter_mut().filter(|half| half.form == Form::Two).for_each(|half| half.form = Form::Blocks);
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_long_prompt_has_two_batches() {
        let rows = [7168, 7232, 7296, 9000, 12287, 12288, 16384];
        assert_eq!(rows.map(super::first_batch), [3584, 3584, 3712, 4480, 6144, 6912, 9216]);
    }

    use super::*;
    use Form::*;

    /// The layers at which something changes: layer, form, first row in, and first row out.
    fn changes(kind: Kind, rows: usize, after: Option<usize>) -> Vec<(usize, Form, usize, usize)> {
        let layers = plan(kind, rows, after).unwrap();
        let mut found: Vec<(usize, Form, usize, usize)> = Vec::new();
        for (number, half) in layers.iter().enumerate() {
            assert_eq!((half.layer, half.end), (number, rows));
            if found.last().is_none_or(|last| (last.1, last.2, last.3) != (half.form, half.from, half.first)) {
                found.push((number, half.form, half.from, half.first));
            }
        }
        found
    }

    /// The layers that make their input themselves.
    fn starting(kind: Kind, rows: usize, after: Option<usize>) -> Vec<usize> {
        let layers = plan(kind, rows, after).unwrap();
        for pair in layers.windows(2) {
            assert_eq!(pair[0].goes_on, !pair[1].starts);
        }
        assert!(!layers.last().unwrap().goes_on);
        layers.iter().filter(|half| half.starts).map(|half| half.layer).collect()
    }

    // The rows of the prompts are those in the trace of ds41-fast.

    #[test]
    fn a_decode_pass_works_on_all_rows() {
        assert_eq!(changes(Kind::Decode, 192, None), [(0, Few, 0, 0)]);
        assert_eq!(starting(Kind::Decode, 6, None), [0, 1, 14]);
        plan(Kind::Decode, 193, None).unwrap_err();
    }

    #[test]
    fn a_short_prompt_only_ends_with_one_row() {
        assert_eq!(changes(Kind::PromptEnd, 100, Some(0)), [(0, Many, 0, 0), (39, Many, 0, 99)]);
        assert_eq!(changes(Kind::PromptEnd, 1, Some(0)), [(0, Many, 0, 0)]);
        assert_eq!(starting(Kind::PromptEnd, 100, Some(0)), [0, 1, 14, 20]);
    }

    #[test]
    fn the_last_layers_need_fewer_rows() {
        assert_eq!(
            changes(Kind::PromptEnd, 600, Some(0)),
            [
                (0, Many, 0, 0), (35, Many, 0, 91), (36, Many, 91, 218), (37, Many, 218, 345), (38, Many, 345, 472),
                (39, Many, 472, 599),
            ]
        );
        assert_eq!(starting(Kind::PromptEnd, 600, Some(0)), [0, 1, 14, 20]);
    }

    #[test]
    fn blocks_become_fourths_when_rows_are_left_out() {
        assert_eq!(
            changes(Kind::PromptEnd, 1000, Some(0)),
            [
                (0, Blocks, 0, 0), (32, Fourths, 0, 110), (33, Fourths, 110, 237), (34, Fourths, 237, 364),
                (35, Fourths, 364, 491), (36, Fourths, 491, 618), (37, Many, 618, 745), (38, Many, 745, 872),
                (39, Many, 872, 999),
            ]
        );
        assert_eq!(starting(Kind::PromptEnd, 1000, Some(0)), [0, 1, 14, 20, 32, 37]);
        let long = changes(Kind::PromptEnd, 5000, Some(0));
        assert_eq!(long[..3], [(0, Blocks, 0, 0), (20, Fourths, 2459, 2586), (21, Fourths, 2586, 2713)]);
        assert_eq!(changes(Kind::PromptEnd, 9000, Some(0))[..2], [(0, Two, 0, 0), (20, Fourths, 6459, 6586)]);
        let mut images = plan(Kind::PromptEnd, 9000, Some(0)).unwrap();
        in_one_batch(&mut images);
        let forms = images.iter().map(|half| half.form);
        assert!(forms.eq([(20, Blocks), (17, Fourths), (3, Many)].iter().flat_map(|&(n, form)| vec![form; n])));
    }

    #[test]
    fn chunks_far_from_the_end_stop_early() {
        for (rows, after, form) in [(16384, 23616, Two), (16384, 7232, Two), (2000, 2541, Blocks), (12, 5000, Many)] {
            assert_eq!(changes(Kind::Prompt, rows, Some(after)), [(0, form, 0, 0)]);
            assert_eq!(plan(Kind::Prompt, rows, Some(after)).unwrap().len(), TRIMS);
        }
        // Layer 20 fills the window with 41 rows, and nobody needs what comes out of it.
        assert_eq!(changes(Kind::Prompt, 1000, Some(2500)), [(0, Blocks, 0, 0), (20, Many, 959, 1000)]);
        assert_eq!(changes(Kind::Prompt, 1000, Some(2000))[1..3], [(20, Many, 459, 586), (21, Many, 586, 713)]);
        let near = changes(Kind::Prompt, 1000, Some(1800));
        assert_eq!(near[1..4], [(20, Fourths, 259, 386), (21, Fourths, 386, 513), (22, Many, 513, 640)]);
    }

    #[test]
    fn several_prompts_keep_all_rows() {
        assert_eq!(changes(Kind::PromptEnd, 900, None), [(0, Blocks, 0, 0)]);
        assert_eq!(changes(Kind::PromptEnd, 24 * 64, None), [(0, Blocks, 0, 0)]);
        assert_eq!(starting(Kind::PromptEnd, 900, None), [0, 1, 14, 20]);
        plan(Kind::PromptEnd, 2049, None).unwrap_err();
        plan(Kind::PromptEnd, 100, Some(1)).unwrap_err();
    }

    #[test]
    fn each_row_has_one_rank() {
        for (form, first, end) in [(Blocks, 0, 1001), (Fourths, 110, 1000), (Fourths, 0, 1), (Fourths, 7, 7)] {
            let parts = [0, 1, 2, 3].map(|rank| own(form, rank, first, end));
            assert_eq!(parts.iter().map(|part| part.len()).sum::<usize>(), end - first);
        }
        assert_eq!([0, 1, 2, 3].map(|rank| own(Fourths, rank, 110, 1000).len()), [222, 222, 223, 223]);
        assert_eq!(own(Blocks, 3, 0, 1001), 753..1001);
        assert_eq!(own(Many, 3, 5, 9), 5..9);
    }
}
