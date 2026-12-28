//! The search among the entries of a slot for the 512 that each row reads. The index has a key of 128 numbers for each
//! entry, and a row has 32 queries with a weight each. `launch_prefill_mxf4_full_indexer` of
//! `src/runtime/23_cqsp_comm.cuh`, and what it calls in `include/ds41_csa2_longctx.cuh` and
//! `include/ds41_csa2_prefill_prune.cuh`.
//!
//! All ways find the same entries. Most kernels keep a list of the best ones while they read the keys. For a few rows
//! others write all scores down, count them in a histogram, and then take the best 512 of them: that has more to do at
//! once.

use super::bounds::Bounds;
use super::index::Chosen;
use crate::check;
use crate::device::{Device, Stream};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{Rows, Scores};
use crate::long::TOP;
use crate::long::mixes::of;
use crate::memory::{Buffer, Read};
use crate::model::{PAGE, RANKS, SOURCES, halves};
use crate::pass::{Part, Pass};
use crate::slots::{Slots, TABLE};
use crate::work::LONGEST;
use ds41_attention::key_scores::KeyPage;
use ds41_attention::top_keys::{Groups, Query};
use ds41_common::Quad;
use std::ops::Range;

/// How many rows can have their scores written down at once. `lctx_ws_max_m_`.
pub const AT_ONCE: usize = 16;
/// The bins of a histogram, and how many scores in the last bin a row has room for. `kLctxMaxPivCand`.
const BINS: usize = 2048;
const TIES: usize = 4096;
/// How many pages each of these rows reads first, to know what the best scores are about. `kDecodeSeedKeys`.
const SEEDS: usize = 2048 / PAGE;
/// From so many entries on the ranks share them, if all have the same rows, and pages can be left out.
const MANY: usize = 16384;
/// Up to so many rows the kernels that write scores down are quicker. `kIndexerMaxRows`.
const FEW: usize = 128;
/// From so many rows on a block does eight. `kPrefillIndexerQ8MinM`.
const EIGHTS: usize = 384;
/// The rows whose best entries the ranks exchange at once. `tp4_idx_max_m_`.
const EXCHANGED: usize = 256;
/// The layer that also chooses blocks of eight entries, and how many of these: layers after it only search there.
const BLOCKS_FROM: usize = SOURCES[SOURCES.len() - 1];
pub const BLOCKS: usize = 2048;

/// What the search reads, in `Rows::shared`.
#[derive(Clone)]
pub struct Queries {
    pub coded: Range<usize>,
    pub counts: Range<usize>,
}

/// Where the slots and the positions of the rows are on the GPU.
#[derive(Clone, Copy)]
pub enum Places<'a> {
    Pass(&'a Pass),
    /// Every fourth row of a pass, which a rank has copied for itself.
    Own { slots: &'a Buffer<u32>, positions: &'a Buffer<u32> },
}

impl<'a> Places<'a> {
    pub fn slots(&self, on: &Stream, rows: Range<usize>) -> Result<Read<'a, i32>> {
        match self {
            Self::Pass(pass) => pass.read_rows(on, Part::Slots, rows)?.of(),
            Self::Own { slots, .. } => on.read(slots, rows)?.of(),
        }
    }

    pub fn positions(&self, on: &Stream, rows: Range<usize>) -> Result<Read<'a, i32>> {
        match self {
            Self::Pass(pass) => pass.read_rows(on, Part::Positions, rows)?.of(),
            Self::Own { positions, .. } => on.read(positions, rows)?.of(),
        }
    }
}

/// So many rows after some that start at `at`.
fn after(at: usize, first: usize, count: usize) -> Range<usize> {
    at + first..at + first + count
}

/// Rows that search.
pub struct Asking<'a> {
    pub places: Places<'a>,
    /// Which rows of these places.
    pub rows: Range<usize>,
    /// Rows of the same slot that follow each other, counted from the first one here.
    pub texts: &'a [(usize, Range<usize>)],
    pub queries: Queries,
    pub layer: usize,
    /// The number of the layer that made the entries, among the sources.
    pub source: usize,
    /// The most entries that one of the rows can read.
    pub entries: usize,
    /// This rank, if the others have the same rows.
    pub together: Option<usize>,
}

impl Asking<'_> {
    pub fn count(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn slots(&self, on: &Stream, rows: Range<usize>) -> Result<Read<'_, i32>> {
        self.places.slots(on, self.rows.start + rows.start..self.rows.start + rows.end)
    }

    pub(super) fn positions(&self, on: &Stream, rows: Range<usize>) -> Result<Read<'_, i32>> {
        self.places.positions(on, self.rows.start + rows.start..self.rows.start + rows.end)
    }

    /// How many tokens an entry stands for.
    pub fn ratio(&self) -> usize {
        if halves(self.layer) { 2 } else { 1 }
    }
}

/// Which rows have their scores written down, and how. `launch_decode_indexer_mxf4_radix`.
#[derive(Clone, Copy, Default)]
struct Scan {
    first: usize,
    rows: usize,
    /// The rows of a block.
    width: usize,
    /// If only a quarter of the entries is searched: that of this rank.
    rank: Option<usize>,
    /// Whether pages may be left out in which no key can be good enough.
    screens: bool,
    /// Whether the rows of a block may be of several slots. Those that have a page in common read it once.
    forks: bool,
}

/// What the kernels keep for themselves.
pub struct Search {
    /// The histogram of each row, and a finer one of the scores around the last that is taken. `d_lctx_hist0` and
    /// `d_lctx_hist1`.
    histogram: Buffer<u32>,
    finer: Buffer<u32>,
    /// Scores in the last bin, and which keys they are of. `d_lctx_piv_ord` and `d_lctx_piv_idx`. The cutoffs of the
    /// rows are in the second one before that.
    tie_ranks: Buffer<u32>,
    tie_places: Buffer<i32>,
    /// How many are taken, and how many are in the last bin. `d_lctx_out_cnt` and `d_lctx_piv_cnt`.
    taken: Buffer<u32>,
    tied: Buffer<u32>,
    /// The best of this rank's quarter of the entries, and those of all ranks. `d_tp4_idx_local_val` and others.
    values: Buffer<f32>,
    keys: Buffer<i32>,
    all_values: Buffer<f32>,
    all_keys: Buffer<i32>,
    /// The scores of the keys in a row's blocks, in two halves. `d_idx_split_idx`.
    split: Buffer<u32>,
    bounds: Bounds,
}

/// `cand::plane_words` and `cand::stride_a`: a half of `split`, and what a row needs in each.
const HALF: usize = 1152 * TOP;
const HALF_ROW: usize = BLOCKS * 8 / 2;

impl Search {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            histogram: device.zeros("d_lctx_hist0", AT_ONCE * BINS)?,
            finer: device.zeros("d_lctx_hist1", AT_ONCE * BINS)?,
            tie_ranks: device.zeros("d_lctx_piv_ord", AT_ONCE * TIES)?,
            tie_places: device.zeros("d_lctx_piv_idx", AT_ONCE * TIES)?,
            taken: device.zeros("d_lctx_out_cnt", AT_ONCE)?,
            tied: device.zeros("d_lctx_piv_cnt", AT_ONCE)?,
            values: device.zeros("d_tp4_idx_local_val", EXCHANGED * TOP)?,
            keys: device.zeros("d_tp4_idx_local_idx", EXCHANGED * TOP)?,
            all_values: device.zeros("d_tp4_idx_gather_val", RANKS * EXCHANGED * TOP)?,
            all_keys: device.zeros("d_tp4_idx_gather_idx", RANKS * EXCHANGED * TOP)?,
            split: device.zeros("d_idx_split_idx", 2 * HALF)?,
            bounds: Bounds::new(device)?,
        })
    }

    /// For rows of prompts. The best entries go to `to`.
    pub fn prompts(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &mut Slots, rows: &mut Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        let (count, entries) = (asking.count(), asking.entries);
        check!(entries > TOP, "a search among {entries} entries, which are all chosen");
        // The blocks of layer 20 are all entries of a slot that has no more than these.
        if asking.layer > BLOCKS_FROM && entries > BLOCKS * 8 {
            return self.among_blocks(on, asking, slots, rows, to);
        }
        let few = count <= FEW;
        let screens = few && halves(asking.layer);
        if asking.texts.len() == 1 && asking.layer == BLOCKS_FROM {
            return self.in_chunks(on, asking, slots, rows, to);
        }
        if let Some(rank) = asking.together.filter(|_| asking.texts.len() == 1 && entries >= MANY) {
            return self.with_others(on, asking, slots, rank, rows, to);
        }
        if asking.texts.len() > 1 || few {
            // A block only does rows of one slot.
            for (_, text) in asking.texts {
                for (first, rows_here) in tiles(text.clone(), AT_ONCE) {
                    let width = width(rows_here);
                    let scan = Scan { first, rows: rows_here, width, rank: None, screens, forks: false };
                    self.write_down(on, asking, scan, slots, rows, to)?;
                }
            }
            return Ok(());
        }
        let eights = count >= EIGHTS;
        match (entries, eights) {
            (MANY.., _) => self.bounds.search(on, asking, slots, eights, rows, to),
            (_, true) => search_pairs(on, asking, slots, rows, to),
            (_, false) => search_4(on, asking, slots, rows, to),
        }
    }

    /// The ranks have the same rows, and each searches a quarter of the entries. Then all choose among the best ones
    /// of each. The original has a mode of `search_4` for more than `FEW` rows here, which finds the same.
    fn with_others(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &Slots, rank: usize, rows: &mut Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        for start in (0..asking.count()).step_by(EXCHANGED) {
            let count = EXCHANGED.min(asking.count() - start);
            for (first, rows_here) in tiles(start..start + count, AT_ONCE) {
                let screens = halves(asking.layer);
                let width = width(rows_here);
                let scan = Scan { first, rows: rows_here, width, rank: Some(rank), screens, forks: false };
                self.write_down(on, asking, scan, slots, rows, to)?;
            }
            let (own, all) = (..count * TOP, ..RANKS * count * TOP);
            let mut values = stream.write(&mut self.all_values, all)?.of()?;
            ring.gather_from(stream, &stream.read(&self.values, own)?.of()?, &mut values)?;
            let mut keys = stream.write(&mut self.all_keys, all)?.of()?;
            ring.gather_from(stream, &stream.read(&self.keys, own)?.of()?, &mut keys)?;
            drop((values, keys));
            let program = &kernels.attention.merge_ranks;
            let here = to.at + start..to.at + start + count;
            program.merge_ranks(
                stream,
                &*kernels.one(count, 256, |shape| program.prepare_merge_ranks(shape))?,
                &*stream.read(&self.all_values, all)?,
                &*stream.read(&self.all_keys, all)?,
                &*asking.positions(stream, start..start + count)?,
                &mut *stream.write(to.tops, of(&here, TOP))?,
                &mut *stream.write(to.counts, here.clone())?.of()?,
                &mut *stream.write(to.block_counts, after(to.blocks_at, start, count))?.of()?,
                asking.layer as i32,
                asking.ratio() as u32,
                RANKS as u32,
            )?;
        }
        Ok(())
    }

    /// All rows are of one slot. This also chooses blocks of entries, for the layers after it.
    /// `launch_prefill_indexer_mxf4_chunked_radix`.
    fn in_chunks(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &Slots, rows: &mut Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        const BUDGET: usize = 96;
        let pages = asking.entries.div_ceil(PAGE);
        for first in (0..asking.count()).step_by(AT_ONCE) {
            let count = AT_ONCE.min(asking.count() - first);
            let scan = Scan { first, rows: count, width: 8, rank: None, screens: false, forks: false };
            let parts = pages.div_ceil(1023).max(BUDGET / count.div_ceil(8)).min(pages);
            self.score(on, asking, scan, slots, rows, to, parts, false, false)?;
            let parts = (BUDGET / count).max(1).min(asking.entries.div_ceil(4096));
            self.take(on, asking, scan, rows, to, parts)?;
        }
        Ok(())
    }

    /// Writes down the scores of some rows, and takes the best.
    fn write_down(
        &mut self, on: On<'_>, asking: &Asking<'_>, scan: Scan, slots: &Slots, rows: &mut Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        let Pages { first, count: pages } = Pages::of(asking.entries, scan.rank);
        check!(pages > 0, "a rank has none of {} entries", asking.entries);
        let keys = pages * PAGE;
        let budget = if keys >= MANY { 96 } else { 48 };
        // More pages could have more keys in a bin than a block counts.
        let parts = pages.div_ceil(1023).max(budget / scan.rows.div_ceil(scan.width)).min(pages);
        // The best 512 of some keys say what the others at least need. A page whose scales are too small has none such.
        if scan.screens && keys > SEEDS * PAGE {
            self.score(on, asking, scan, slots, rows, to, SEEDS, true, false)?;
            self.find_cutoffs(on, asking, scan, first * PAGE, keys, None, rows)?;
            self.score(on, asking, scan, slots, rows, to, parts, false, true)?;
        } else {
            self.score(on, asking, scan, slots, rows, to, parts, false, false)?;
        }
        let parts = (48 / scan.rows).max(1).min(keys.div_ceil(4096));
        self.take(on, asking, scan, rows, to, parts)
    }

    /// Finds which scores a key needs at least to be among the best of a row, after some pages have been read. The rows
    /// may be in groups of a slot.
    #[allow(clippy::too_many_arguments)]
    fn find_cutoffs(
        &mut self, on: On<'_>, asking: &Asking<'_>, scan: Scan, first: usize, keys: usize,
        groups: Option<Read<'_, Groups>>, rows: &Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.attention.find_cutoffs;
        program.find_cutoffs(
            stream,
            &*kernels.one(scan.rows, 256, |shape| program.prepare_find_cutoffs(shape))?,
            &*stream.read(&self.histogram, ..scan.rows * BINS)?,
            &*stream.read(&rows.shared, part(&asking.queries.coded, asking.count(), &scan)?)?.of::<Query>()?,
            &*stream.read(&rows.shared, part(&asking.queries.counts, asking.count(), &scan)?)?.of()?,
            &*asking.positions(stream, scan.first..scan.first + scan.rows)?,
            asking.ratio() as u32,
            first as i32,
            keys as i32,
            &mut *stream.write(&mut self.tie_places, ..)?,
            &*match groups {
                Some(groups) => groups,
                None => stream.nothing()?,
            },
        )?;
        Ok(())
    }

    /// For rows of a decode pass, which may be of any slots. The launches are the same for every pass that is `Alike`:
    /// the kernels find out themselves how many pages a row has. Up to eight rows are in one block. More of them are in
    /// groups of the same slot, 16 at a time, and the pass knows which ones.
    #[allow(clippy::too_many_arguments)]
    pub fn few(
        &mut self, on: On<'_>, asking: &Asking<'_>, some_far: bool, pass: &Pass, slots: &Slots, rows: &mut Rows,
        to: &mut Chosen<'_>,
    ) -> Result<()> {
        const TOGETHER: usize = 8;
        if asking.layer > BLOCKS_FROM && some_far {
            return self.among_blocks(on, asking, slots, rows, to);
        }
        let (m, screens, longest) = (asking.count(), halves(asking.layer), LONGEST as usize);
        if m <= TOGETHER {
            let width = width(m);
            let scan = Scan { first: 0, rows: m, width, rank: None, screens, forks: width > 1 };
            if screens {
                self.score(on, asking, scan, slots, rows, to, SEEDS, true, false)?;
                self.find_cutoffs(on, asking, scan, 0, longest, None, rows)?;
            }
            // It only says how many blocks have a part of the pages each. ds41-fast goes by entries, and records a graph
            // with the count of its first pass. So where two tokens have one entry, it has 48 up to token 32,767.
            let parts = if some_far { 96 } else { 48 };
            self.score(on, asking, scan, slots, rows, to, parts, false, screens)?;
            return self.take(on, asking, scan, rows, to, (48 / m).clamp(1, 8));
        }
        for first in (0..m).step_by(AT_ONCE) {
            let scan = Scan { first, rows: AT_ONCE.min(m - first), screens, ..Scan::default() };
            if screens {
                self.score_groups(on, asking, scan, pass, slots, rows, to, true)?;
                self.find_cutoffs(on, asking, scan, 0, longest, Some(pass.groups(on.stream, first / AT_ONCE)?), rows)?;
            }
            self.score_groups(on, asking, scan, pass, slots, rows, to, false)?;
            self.take(on, asking, scan, rows, to, (48 / scan.rows).clamp(1, 8))?;
        }
        Ok(())
    }

    /// For up to eight rows of a decode pass, none of which can use as many as `MANY` entries. The kernel that takes the
    /// best ones also writes to `found` where these are in the memory of the slots. `kv_search::launch_back`.
    pub fn near(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &Slots, rows: &mut Rows, to: &mut Chosen<'_>,
        found: &mut Buffer<i32>,
    ) -> Result<()> {
        const PARTS: usize = 96;
        let On { kernels, stream, .. } = on;
        let (m, scores) = (asking.count(), Scores::of(rows).all);
        let at = to.at..to.at + m;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $threads:literal) => {{
                let program = &kernels.attention.$name;
                let reads = [asking.queries.coded.clone(), asking.queries.counts.clone()];
                let ([coded, counts], [scores]) = stream.parts(&mut rows.shared, reads, [scores.clone()])?;
                program.$name(
                    stream,
                    &*kernels.one(PARTS, $threads, |shape| program.$prepare(shape))?,
                    &*coded.of::<Query>()?,
                    &*counts.of()?,
                    &*asking.slots(stream, 0..m)?,
                    &*asking.positions(stream, 0..m)?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                    &mut *scores.of()?,
                    &mut *stream.write(&mut self.histogram, ..m * BINS)?,
                    &mut *stream.write(to.tops, of(&at, TOP))?,
                    &mut *stream.write(to.counts, at.clone())?.of()?,
                    &mut *stream.write(to.block_counts, after(to.blocks_at, 0, m))?.of()?,
                    asking.layer as i32,
                    asking.source as u32,
                    asking.ratio() as u32,
                    TABLE as u32,
                    LONGEST,
                )?
            }};
        }
        match width(m) {
            1 => launch!(score_1_early, prepare_score_1_early, 256),
            2 => launch!(score_2_early, prepare_score_2_early, 256),
            4 => launch!(score_4_early, prepare_score_4_early, 256),
            6 => launch!(score_6_early, prepare_score_6_early, 192),
            _ => launch!(score_8_early, prepare_score_8_early, 256),
        }
        let program = &kernels.attention.choose_keys;
        program.choose_keys(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_choose_keys(shape))?,
            &*stream.read(&rows.shared, scores)?.of()?,
            LONGEST,
            &mut *stream.write(&mut self.histogram, ..m * BINS)?,
            &*asking.slots(stream, 0..m)?,
            &*asking.positions(stream, 0..m)?,
            &*stream.read(&slots.tables, ..)?,
            &mut *stream.write(to.tops, of(&at, TOP))?,
            &mut *stream.write(to.counts, at)?.of()?,
            &mut *stream.write(to.block_counts, after(to.blocks_at, 0, m))?.of()?,
            &mut *stream.write(found, ..m * TOP)?,
            asking.layer as i32,
            asking.source as u32,
            asking.ratio() as u32,
            TABLE as u32,
        )?;
        self.list_blocks(on, asking, 0..m, rows, to)
    }

    /// `score` for rows in groups. Each group gets some of the blocks, and its own width.
    /// `lctx_csa2_indexer_grouped_radix_score_kernel`.
    #[allow(clippy::too_many_arguments)]
    fn score_groups(
        &mut self, on: On<'_>, asking: &Asking<'_>, scan: Scan, pass: &Pass, slots: &Slots, rows: &mut Rows,
        to: &mut Chosen<'_>, seeds: bool,
    ) -> Result<()> {
        // The blocks for all groups together, and for each at least and at most. A block can't count more than 1023
        // pages of the longest text.
        let [budget, least, most] = if seeds { [256, 1, SEEDS] } else { [96, TABLE.div_ceil(1023), 96] };
        let On { kernels, stream, .. } = on;
        let (here, count) = (scan.first..scan.first + scan.rows, asking.count());
        let reads = [part(&asking.queries.coded, count, &scan)?, part(&asking.queries.counts, count, &scan)?];
        let scores = Scores::of(rows).all;
        let ([coded, counts], [scores]) = stream.parts(&mut rows.shared, reads, [scores])?;
        let (at, blocks) = (after(to.at, scan.first, scan.rows), budget.max(scan.rows * least).min(scan.rows * most));
        macro_rules! launch {
            ($name:ident, $prepare:ident, $cutoffs:expr) => {{
                let program = &kernels.attention.$name;
                program.$name(
                    stream,
                    &*kernels.one(blocks, 256, |shape| program.$prepare(shape))?,
                    &*coded.of::<Query>()?,
                    &*counts.of()?,
                    &*asking.slots(stream, here.clone())?,
                    &*asking.positions(stream, here.clone())?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                    &mut *scores.of()?,
                    &mut *stream.write(&mut self.histogram, ..scan.rows * BINS)?,
                    &mut *stream.write(to.tops, of(&at, TOP))?,
                    &mut *stream.write(to.counts, at)?.of()?,
                    &mut *stream.write(to.block_counts, after(to.blocks_at, here.start, scan.rows))?.of()?,
                    &*pass.groups(stream, scan.first / AT_ONCE)?,
                    budget as u32,
                    least as u32,
                    most as u32,
                    asking.layer as i32,
                    asking.source as u32,
                    asking.ratio() as u32,
                    TABLE as u32,
                    LONGEST,
                    seeds as u32,
                    &*$cutoffs,
                )?
            }};
        }
        if scan.screens && !seeds {
            launch!(score_groups_screened, prepare_score_groups_screened, stream.read(&self.tie_places, ..)?)
        } else {
            launch!(score_groups, prepare_score_groups, stream.nothing()?)
        }
        Ok(())
    }

    /// Writes down the scores of each row, and counts them.
    #[allow(clippy::too_many_arguments)]
    fn score(
        &mut self, on: On<'_>, asking: &Asking<'_>, scan: Scan, slots: &Slots, rows: &mut Rows, to: &mut Chosen<'_>,
        parts: usize, seeds: bool, screened: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (here, count) = (scan.first..scan.first + scan.rows, asking.count());
        let reads = [part(&asking.queries.coded, count, &scan)?, part(&asking.queries.counts, count, &scan)?];
        let scores = Scores::of(rows).all;
        let ([coded, counts], [scores]) = stream.parts(&mut rows.shared, reads, [scores])?;
        let (rank, ranks) = scan.rank.map_or((0, 1), |rank| (rank, RANKS));
        let most = if ranks > 1 { asking.entries } else { 0 };
        let at = to.at + here.start..to.at + here.end;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $threads:literal) => {{
                let program = &kernels.attention.$name;
                let blocks = [parts, scan.rows.div_ceil(scan.width)];
                program.$name(
                    stream,
                    &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                    &*coded.of::<Query>()?,
                    &*counts.of()?,
                    &*asking.slots(stream, here.clone())?,
                    &*asking.positions(stream, here.clone())?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                    &mut *scores.of()?,
                    &mut *stream.write(&mut self.histogram, ..scan.rows * BINS)?,
                    &mut *stream.write(to.tops, of(&at, TOP))?,
                    &mut *stream.write(to.counts, at)?.of()?,
                    &mut *stream.write(to.block_counts, after(to.blocks_at, here.start, scan.rows))?.of()?,
                    asking.layer as i32,
                    asking.source as u32,
                    asking.ratio() as u32,
                    TABLE as u32,
                    parts as u32,
                    LONGEST,
                    rank as u32,
                    ranks as u32,
                    most as u32,
                    seeds as u32,
                    &*if screened { stream.read(&self.tie_places, ..)? } else { stream.nothing()? },
                )?
            }};
        }
        if scan.forks {
            match (scan.width, screened) {
                (2, false) => launch!(score_2_forks, prepare_score_2_forks, 256),
                (2, true) => launch!(score_2_forks_screened, prepare_score_2_forks_screened, 256),
                (4, false) => launch!(score_4_forks, prepare_score_4_forks, 256),
                (4, true) => launch!(score_4_forks_screened, prepare_score_4_forks_screened, 256),
                (6, false) => launch!(score_6_forks, prepare_score_6_forks, 192),
                (6, true) => launch!(score_6_forks_screened, prepare_score_6_forks_screened, 192),
                (8, false) => launch!(score_8_forks, prepare_score_8_forks, 256),
                (8, true) => launch!(score_8_forks_screened, prepare_score_8_forks_screened, 256),
                (width, _) => check!(false, "blocks of {width} rows of several slots"),
            }
            return Ok(());
        }
        match (scan.width, screened) {
            (1, false) => launch!(score_1, prepare_score_1, 256),
            (1, true) => launch!(score_1_screened, prepare_score_1_screened, 256),
            (2, false) => launch!(score_2, prepare_score_2, 256),
            (2, true) => launch!(score_2_screened, prepare_score_2_screened, 256),
            (4, false) => launch!(score_4, prepare_score_4, 256),
            (4, true) => launch!(score_4_screened, prepare_score_4_screened, 256),
            (6, false) => launch!(score_6, prepare_score_6, 192),
            (6, true) => launch!(score_6_screened, prepare_score_6_screened, 192),
            (8, false) => launch!(score_8_rows, prepare_score_8_rows, 256),
            (8, true) => launch!(score_8_rows_screened, prepare_score_8_rows_screened, 256),
            (width, _) => check!(false, "blocks of {width} rows"),
        }
        Ok(())
    }

    /// Takes the best 512 of the scores.
    fn take(
        &mut self, on: On<'_>, asking: &Asking<'_>, scan: Scan, rows: &mut Rows, to: &mut Chosen<'_>, parts: usize,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (m, here) = (scan.rows, scan.first..scan.first + scan.rows);
        let positions = asking.positions(stream, here.clone())?;
        let (ratio, most, scores) = (asking.ratio() as u32, asking.entries as u32, Scores::of(rows));
        let at = to.at + here.start..to.at + here.end;
        // This rank's best keys go to the others first.
        let own = of(&(scan.first % EXCHANGED..scan.first % EXCHANGED + m), TOP);
        let (rank, ranks) = scan.rank.map_or((0, 1), |rank| (rank, RANKS));
        {
            let (tops, values) = match scan.rank {
                None => (stream.write(to.tops, of(&at, TOP))?, stream.nothing_mut()?),
                Some(_) => (stream.write(&mut self.keys, own.clone())?, stream.write(&mut self.values, own.clone())?),
            };
            let (mut tops, mut values) = (tops, values);
            let program = &kernels.attention.filter_keys;
            program.filter_keys(
                stream,
                &*kernels.two([parts, m], [256, 1], |shape| program.prepare_filter_keys(shape))?,
                &*stream.read(&rows.shared, scores.all.clone())?.of::<Quad>()?,
                &*stream.read(&self.histogram, ..m * BINS)?,
                &*positions,
                &mut *tops,
                &mut *values,
                &mut *stream.write(&mut self.taken, ..m)?,
                &mut *stream.write(&mut self.tie_ranks, ..m * TIES)?,
                &mut *stream.write(&mut self.tie_places, ..m * TIES)?,
                &mut *stream.write(&mut self.tied, ..m)?,
                &mut *stream.write(&mut self.finer, ..m * BINS)?,
                most,
                ratio,
                LONGEST,
                parts as u32,
                rank as u32,
                ranks as u32,
            )?;
        }
        if scan.rank.is_some() {
            let program = &kernels.attention.finish_part;
            program.finish_part(
                stream,
                &*kernels.one(m, 256, |shape| program.prepare_finish_part(shape))?,
                &*stream.read(&rows.shared, scores.all)?.of()?,
                &mut *stream.write(&mut self.histogram, ..m * BINS)?,
                &mut *stream.write(&mut self.finer, ..m * BINS)?,
                &*stream.read(&self.tie_ranks, ..m * TIES)?,
                &*stream.read(&self.tie_places, ..m * TIES)?,
                &mut *stream.write(&mut self.taken, ..m)?,
                &mut *stream.write(&mut self.tied, ..m)?,
                &*positions,
                &mut *stream.write(&mut self.keys, own.clone())?,
                &mut *stream.write(&mut self.values, own)?,
                most,
                ratio,
                LONGEST,
                rank as u32,
                ranks as u32,
            )?;
            return Ok(());
        }
        let program = &kernels.attention.finish_keys;
        program.finish_keys(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_finish_keys(shape))?,
            &*stream.read(&rows.shared, scores.all.clone())?.of()?,
            &mut *stream.write(&mut self.histogram, ..m * BINS)?,
            &mut *stream.write(&mut self.finer, ..m * BINS)?,
            &*stream.read(&self.tie_ranks, ..m * TIES)?,
            &*stream.read(&self.tie_places, ..m * TIES)?,
            &mut *stream.write(&mut self.taken, ..m)?,
            &mut *stream.write(&mut self.tied, ..m)?,
            &*positions,
            &mut *stream.write(to.tops, of(&at, TOP))?,
            &mut *stream.write(to.counts, at)?.of()?,
            &mut *stream.write(to.block_counts, after(to.blocks_at, here.start, m))?.of()?,
            asking.layer as i32,
            ratio,
            LONGEST,
        )?;
        self.list_blocks(on, asking, here, rows, to)
    }

    /// Layer 20 also chooses blocks of entries from the scores of some rows. `launch_l20_blocks`.
    fn list_blocks(
        &mut self, on: On<'_>, asking: &Asking<'_>, here: Range<usize>, rows: &mut Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        if asking.layer != BLOCKS_FROM {
            return Ok(());
        }
        let (On { kernels, stream, .. }, m, scores) = (on, here.len(), Scores::of(rows));
        let (program, parts) = (&kernels.attention.choose_blocks, (48 / m).clamp(1, 16));
        let ([all], [maxima]) = stream.parts(&mut rows.shared, [scores.all], [scores.maxima])?;
        let at = to.blocks_at + here.start..to.blocks_at + here.end;
        program.choose_blocks(
            stream,
            &*kernels.two([parts, m], [256, 1], |shape| program.prepare_choose_blocks(shape))?,
            &*all.of()?,
            LONGEST,
            &*asking.positions(stream, here)?,
            asking.ratio() as u32,
            &mut *stream.write(to.blocks, of(&at, BLOCKS))?,
            &mut *stream.write(to.block_counts, at)?.of()?,
            &mut *maxima.of()?,
            &mut *stream.write(&mut self.histogram, ..m * BINS)?,
            &mut *stream.write(&mut self.taken, ..m)?,
            parts as u32,
        )?;
        Ok(())
    }

    /// Searches in the blocks that layer 20 has chosen for each row. `launch_cand_indexer_mxf4`.
    fn among_blocks(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &Slots, rows: &Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        const MOST: usize = HALF / HALF_ROW;
        let On { kernels, stream, .. } = on;
        for first in (0..asking.count()).step_by(MOST) {
            let m = MOST.min(asking.count() - first);
            let (here, parts) = (first..first + m, (48 / m).clamp(1, 8));
            let scan = Scan { first, rows: m, ..Scan::default() };
            let at = to.blocks_at + first..to.blocks_at + first + m;
            let halves = [0..m * HALF_ROW, HALF..HALF + m * HALF_ROW];
            {
                let ([], [low, high]) = stream.parts(&mut self.split, [], halves.clone())?;
                let (mut low, mut high) = (low, high);
                let program = &kernels.attention.score_candidates;
                program.score_candidates(
                    stream,
                    &*kernels.two([parts, m], [256, 1], |shape| program.prepare_score_candidates(shape))?,
                    &*stream.read(&rows.shared, part(&asking.queries.coded, asking.count(), &scan)?)?.of::<Query>()?,
                    &*stream.read(&rows.shared, part(&asking.queries.counts, asking.count(), &scan)?)?.of()?,
                    &*asking.slots(stream, here.clone())?,
                    &*asking.positions(stream, here.clone())?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                    &*stream.read(to.blocks, of(&at, BLOCKS))?,
                    &*stream.read(to.block_counts, at.clone())?.of()?,
                    &mut *low,
                    &mut *high,
                    asking.source as u32,
                    asking.ratio() as u32,
                    TABLE as u32,
                    parts as u32,
                )?;
            }
            let [low, high] = halves;
            let rows_to = to.at + first..to.at + first + m;
            let program = &kernels.attention.choose_candidates;
            program.choose_candidates(
                stream,
                &*kernels.one(m, 256, |shape| program.prepare_choose_candidates(shape))?,
                &*stream.read(&self.split, low)?,
                &*stream.read(&self.split, high)?,
                &*stream.read(to.blocks, of(&at, BLOCKS))?,
                &*stream.read(to.block_counts, at)?.of()?,
                &*asking.positions(stream, here)?,
                asking.ratio() as u32,
                &mut *stream.write(to.tops, of(&rows_to, TOP))?,
                &mut *stream.write(to.counts, rows_to)?.of()?,
            )?;
        }
        Ok(())
    }
}

/// The pages that a rank searches.
struct Pages {
    first: usize,
    count: usize,
}

impl Pages {
    fn of(entries: usize, rank: Option<usize>) -> Self {
        let all = entries.div_ceil(PAGE);
        let Some(rank) = rank else { return Self { first: 0, count: all } };
        let each = all.div_ceil(RANKS);
        let first = (rank * each).min(all);
        Self { first, count: each.min(all - first) }
    }
}

/// Up to `most` rows at a time. A single row at the end isn't left alone. `for_each_lctx_tile`.
fn tiles(rows: Range<usize>, most: usize) -> Vec<(usize, usize)> {
    let (mut first, mut tiles) = (rows.start, Vec::new());
    while first < rows.end {
        let left = rows.end - first;
        let count = if left == most + 1 && most > 2 { most - 1 } else { left.min(most) };
        tiles.push((first, count));
        first += count;
    }
    tiles
}

/// How many of so many rows a block does. `pick_lctx_decode_target_qgrp`.
fn width(rows: usize) -> usize {
    match rows {
        ..=2 => rows,
        3..=4 => 4,
        5..=6 | 12 => 6,
        _ => 8,
    }
}

/// The part of `all`, which has as much for each of `count` rows, that belongs to some of them.
fn part(all: &Range<usize>, count: usize, rows: &Scan) -> Result<Range<usize>> {
    let each = all.len() / count;
    check!(each * count == all.len() && rows.first + rows.rows <= count, "{} rows of {count}", rows.rows);
    Ok(all.start + rows.first * each..all.start + (rows.first + rows.rows) * each)
}

/// `launch_prefill_indexer_mxf4_q4_256t`.
fn search_4(on: On<'_>, asking: &Asking<'_>, slots: &Slots, rows: &Rows, to: &mut Chosen<'_>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, at, program) = (asking.count(), to.at..to.at + asking.count(), &kernels.attention.search_4);
    program.search_4(
        stream,
        &*kernels.one_sharing(m.div_ceil(4), 256, 41504, |shape| program.prepare_search_4(shape))?,
        &*stream.read(&rows.shared, asking.queries.coded.clone())?.of::<Query>()?,
        &*stream.read(&rows.shared, asking.queries.counts.clone())?.of()?,
        &*asking.slots(stream, 0..m)?,
        &*asking.positions(stream, 0..m)?,
        &*stream.read(&slots.tables, ..)?,
        &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
        &mut *stream.write(to.tops, of(&at, TOP))?,
        &mut *stream.write(to.counts, at)?.of()?,
        &mut *stream.write(to.block_counts, after(to.blocks_at, 0, m))?.of()?,
        asking.layer as i32,
        asking.source as u32,
        asking.ratio() as u32,
        TABLE as u32,
    )?;
    Ok(())
}

/// `launch_prefill_indexer_mxf4_q8_512t`.
fn search_pairs(on: On<'_>, asking: &Asking<'_>, slots: &Slots, rows: &Rows, to: &mut Chosen<'_>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (m, at, program) = (asking.count(), to.at..to.at + asking.count(), &kernels.attention.search_pairs);
    program.search_pairs(
        stream,
        &*kernels.one_sharing(m.div_ceil(8), 512, 83008, |shape| program.prepare_search_pairs(shape))?,
        &*stream.read(&rows.shared, asking.queries.coded.clone())?.of::<Query>()?,
        &*stream.read(&rows.shared, asking.queries.counts.clone())?.of()?,
        &*asking.slots(stream, 0..m)?,
        &*asking.positions(stream, 0..m)?,
        &*stream.read(&slots.tables, ..)?,
        &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
        &mut *stream.write(to.tops, of(&at, TOP))?,
        &mut *stream.write(to.counts, at)?.of()?,
        asking.source as u32,
        asking.ratio() as u32,
        TABLE as u32,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_row_is_left_alone() {
        assert_eq!(tiles(0..16, 16), [(0, 16)]);
        assert_eq!(tiles(3..20, 16), [(3, 15), (18, 2)]);
        assert_eq!(tiles(0..95, 16), [(0, 16), (16, 16), (32, 16), (48, 16), (64, 16), (80, 15)]);
        assert_eq!(tiles(0..1, 16), [(0, 1)]);
        assert!(tiles(4..4, 16).is_empty());
    }

    #[test]
    fn each_rank_has_a_quarter_of_the_pages() {
        let of = |entries, rank| {
            let Pages { first, count } = Pages::of(entries, Some(rank));
            (first, count)
        };
        assert_eq!([0, 1, 2, 3].map(|rank| of(64 * 10, rank)), [(0, 3), (3, 3), (6, 3), (9, 1)]);
        assert_eq!([0, 1, 2, 3].map(|rank| of(64 * 5 + 1, rank)), [(0, 2), (2, 2), (4, 2), (6, 0)]);
        assert_eq!(Pages::of(1000, None).count, 16);
    }
}
