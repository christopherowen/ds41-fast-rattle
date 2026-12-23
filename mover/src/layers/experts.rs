//! The second half of a layer: a matrix product that is the same for all rows, and six experts for each row.
//! `src/runtime/26_moe.cuh`.
//!
//! Both have two steps. The first makes 576 numbers of a row, this rank's quarter, in fp8 with a scale for each 32. The
//! second makes a row of them again. A row's sum is that of the shared product and of its six experts, over all ranks.
//! Kernels take the experts one by one, so lists say which rows have chosen each: `Lists`.

mod few;

use super::{Form, Halves, PARTED, Rows};
use crate::device::{Device, Event};
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS, SCALED};
use crate::not_ported;
use crate::pass::Pass;
use crate::ring::Sent;
use crate::weights::{self, FeedForward, Weights};
use ds41_ring::state::op;
use few::Few;
use std::ops::Range;

/// How many experts a row chooses. `kTopK`.
const CHOSEN: usize = 6;
/// Experts with more rows than this get kernels that copy whole tiles into shared memory. `w1w3_mapped_cutoff`.
const FEW: usize = 16;
/// The most tiles of 128 rows. `kMaxMoeTiles`.
const TILES: usize = 4096;
/// Prompts with so many rows have both steps of the experts at the same time. `kLptMinM` and `kLptAutoMaxM`.
const LEAST: usize = 4;
const AT_ONCE: usize = 32;
/// Up to so many rows, kernels start before the one in front of them has ended. `decode_pdl_enabled`.
const EARLY: usize = 16;
/// From so many rows on, the experts with many rows are apart from those with few.
const SPLIT: usize = 160;
/// Up to so many rows, the sums go into the ring in four waves as they are made. `kRingWormholeHighMMaxM`.
const WAVES: usize = 192;
/// How many parts of a row take turns in the second step, up to so many rows. `kPrefillMoeP13cMaxM`. For more rows
/// there is a turn for each 256 columns.
const TURNS: usize = HIDDEN / 64;
const MOST_TURNS: usize = 2560;
/// The bytes of a row that ranks send each other: its codes, scales, experts and shares. `kSpMoeAgRowBytes`.
const PACKED: usize = HIDDEN + HIDDEN / SCALED + 2 * 4 * CHOSEN;
/// Counts of how many rows of each expert each block of `count_experts` has found.
const COUNTS: usize = 48 * EXPERTS;

/// Lists of the rows that have chosen an expert, one expert after the other.
struct Lists {
    /// The experts that any row has chosen, how many there are, and where the rows of each start. `d_active_exp`,
    /// `d_num_active` and `d_expert_offs`.
    active: Buffer<u32>,
    count: Buffer<u32>,
    starts: Buffer<u32>,
    /// For each of these pairs its row, the share of the expert in the row's sum, and which of the row's six it is.
    /// `d_expert_rows`, `d_pair_rw` and `d_pair_slot`.
    rows: Buffer<u32>,
    shares: Buffer<f32>,
    slots: Buffer<u8>,
    /// Where the pairs of each row are. `d_tok_to_pairs`.
    places: Buffer<u32>,
}

/// Tiles of rows that one expert has. `d_moe_tile_ei`, `d_moe_tile_moff` and `d_moe_num_tiles`, or those with `dense`.
struct Tiles {
    experts: Buffer<u32>,
    rows: Buffer<u32>,
    count: Buffer<u32>,
}

/// What the experts have on the GPU for themselves.
pub struct Experts {
    /// How well each expert fits to each row. `d_router_raw`.
    scores: Buffer<f32>,
    /// The six experts of each row, and their shares in its sum. `d_router_eids` and `d_router_rw`.
    chosen: Buffer<u32>,
    shares: Buffer<f32>,
    lists: Lists,
    tiles: Tiles,
    /// The experts with many rows, in tiles, and those with only a few. `d_moe_sparse_ei` and `d_moe_num_sparse`.
    dense: Tiles,
    sparse: Buffer<u32>,
    sparses: Buffer<u32>,
    /// What blocks count together: which pair is next, or which tile. `d_moe_work_ctr`.
    next: Buffer<u32>,
    /// Whose turn it is to add to a part of a row. `d_moe_ticket`.
    turns: Buffer<u32>,
    /// What the first step has made for each pair, and for each row's shared product. `d_moe_act_fp8`,
    /// `d_moe_act_sc`, `d_shared_act_fp8` and `d_shared_act_sc`.
    codes: Buffer<u8>,
    scales: Buffer<u8>,
    shared_codes: Buffer<u8>,
    shared_scales: Buffer<u8>,
    /// Halves of the shared first step that wait for each other, and how many are there. `d_sh_pair_buf` and
    /// `d_sh_pair_ctr`.
    halves: Buffer<u32>,
    arrived: Buffer<u32>,
    /// The input is there, for the shared product on another stream, and its output is. `ev_moe_in_ready` and
    /// `ev_shared_done`.
    begins: Event,
    shared_made: Event,
    few: Few,
}

/// Where this half has its parts of `Rows::shared`: the output of the shared product, `d_shared_up`, and after it
/// either counts or the output of each pair, `d_moe_pair_out`.
struct Parts {
    shared: Range<usize>,
    counts: Range<usize>,
    pairs: Range<usize>,
}

impl Parts {
    /// `d_shared_up` has room for the most rows, so what follows is always at the same place.
    fn of(rows: &Rows, count: usize) -> Self {
        let most = rows.output.len() / HIDDEN;
        let (from, bytes) = (most * HIDDEN * size_of::<f32>(), count * HIDDEN * size_of::<f32>());
        Self { shared: 0..bytes, counts: from..from + COUNTS * size_of::<u32>(), pairs: from..from + CHOSEN * bytes }
    }
}

impl Experts {
    /// For passes of up to `most` rows.
    pub fn new(device: &Device, on: On<'_>, weights: &Weights, most: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        let pairs = most * CHOSEN;
        Ok(Self {
            scores: device.zeros("d_router_raw", most * EXPERTS)?,
            chosen: device.zeros("d_router_eids", pairs)?,
            shares: device.zeros("d_router_rw", pairs)?,
            lists: Lists {
                active: device.zeros("d_active_exp", EXPERTS)?,
                count: device.zeros("d_num_active", 1)?,
                starts: device.zeros("d_expert_offs", EXPERTS + 1)?,
                rows: device.zeros("d_expert_rows", pairs)?,
                shares: device.zeros("d_pair_rw", pairs)?,
                slots: device.zeros("d_pair_slot", pairs)?,
                places: device.zeros("d_tok_to_pairs", pairs)?,
            },
            tiles: Tiles {
                experts: device.zeros("d_moe_tile_ei", TILES)?,
                rows: device.zeros("d_moe_tile_moff", TILES)?,
                count: device.zeros("d_moe_num_tiles", 1)?,
            },
            dense: Tiles {
                experts: device.zeros("d_moe_dense_tile_ei", TILES)?,
                rows: device.zeros("d_moe_dense_tile_moff", TILES)?,
                count: device.zeros("d_moe_num_dense_tiles", 1)?,
            },
            sparse: device.zeros("d_moe_sparse_ei", EXPERTS)?,
            sparses: device.zeros("d_moe_num_sparse", 1)?,
            next: device.zeros("d_moe_work_ctr", 64)?,
            turns: device.zeros("d_moe_ticket", (most * HIDDEN / 256).max(most.min(MOST_TURNS) * TURNS))?,
            codes: device.zeros("d_moe_act_fp8", pairs * INNER)?,
            scales: device.zeros("d_moe_act_sc", pairs * INNER / SCALED)?,
            shared_codes: device.zeros("d_shared_act_fp8", most * RANKS * INNER)?,
            shared_scales: device.zeros("d_shared_act_sc", most * RANKS * INNER / SCALED)?,
            halves: device.zeros("d_sh_pair_buf", 2 * PARTED * INNER)?,
            arrived: device.zeros("d_sh_pair_ctr", RANKS * INNER / SCALED)?,
            begins: device.event("ev_moe_in_ready")?,
            shared_made: device.event("ev_shared_done")?,
            few: Few::new(device, on, weights)?,
        })
    }

    /// Reads `rows.input` and `rows.codes`, and leaves the sum over all ranks in `rows.output`. `run_moe_sublayer`.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let weights = &weights.layers[half.layer].forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        match half.form {
            Form::Many if half.kept() <= PARTED => self.run_short(on, weights, half, images, rows),
            Form::Many => self.run_long(on, weights, half, images, rows),
            _ => not_ported!("the experts of rows that the ranks share"),
        }
    }

    /// Up to 128 rows of prompts. The shared product runs beside the experts.
    fn run_short(
        &mut self, on: On<'_>, weights: &FeedForward, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, side, ring, .. } = on;
        let count = half.kept();
        stream.record(&self.begins)?;
        side.aux.wait_for(&self.begins)?;
        let beside = On { stream: &side.aux, ..on };
        self.gate_shared_narrow(beside, &weights.shared, count, rows)?;
        self.end_shared(beside, &weights.shared, count, rows)?;
        side.aux.record(&self.shared_made)?;
        self.score(on, weights, count, rows)?;
        match images {
            Some(images) => {
                self.pick(on, weights, count, Some((images, half.first, 1)), None)?;
                if count < PARTED { self.list_few(on, count)? } else { self.list(on, count, 0, rows)? }
            }
            None if count <= EARLY => self.pick_and_list_few(on, weights, count)?,
            None => self.pick_and_list(on, weights, count)?,
        }
        let sent = match count {
            ..LEAST => {
                self.first(on, &weights.experts, count, None, rows)?;
                stream.wait_for(&self.shared_made)?;
                self.last(on, &weights.experts, count, None, rows)?;
                return ring.sum(stream, &mut stream.write(&mut rows.output, ..count * HIDDEN)?, None);
            }
            ..=AT_ONCE => self.both(on, &weights.experts, half.layer, count, rows)?,
            _ => {
                let halves = ring.way(count * HIDDEN)?.op == op::SCATTER_THEN_GATHER;
                self.one_by_one(on, weights, count, Some(halves), true, rows)?;
                Sent::Waves { halves }
            }
        };
        sent.sum(ring, stream, &mut stream.write(&mut rows.output, ..count * HIDDEN)?)
    }

    /// More rows, of which each rank has all.
    fn run_long(
        &mut self, on: On<'_>, weights: &FeedForward, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        let count = half.kept();
        self.score(on, weights, count, rows)?;
        self.pick(on, weights, count, images.map(|images| (images, half.first, 1)), None)?;
        self.list(on, count, 0, rows)?;
        let halves = ring.way(count * HIDDEN)?.op == op::SCATTER_THEN_GATHER;
        let waves = (count <= WAVES).then_some(halves);
        self.one_by_one(on, weights, count, waves, false, rows)?;
        let mut output = stream.write(&mut rows.output, ..count * HIDDEN)?;
        match waves {
            Some(halves) => ring.sum_waves(stream, &mut output, halves, None),
            None => ring.sum(stream, &mut output, None),
        }
    }

    /// Both steps for all pairs, one after the other. The shared product runs beside them, or in between. `waves` is as
    /// in `last`.
    fn one_by_one(
        &mut self, on: On<'_>, weights: &FeedForward, count: usize, waves: Option<bool>, beside: bool, rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        // The kernel that lists more rows doesn't clear them.
        if count >= PARTED {
            stream.fill(&mut self.next, ..2, 0)?;
        }
        if let Some(halves) = waves {
            ring.begin_waves(stream, count, halves, false)?;
        }
        if count >= SPLIT {
            self.first_by_size(on, &weights.experts, count, 0, rows)?;
        } else {
            self.first(on, &weights.experts, count, None, rows)?;
        }
        if beside {
            stream.wait_for(&self.shared_made)?;
        } else {
            self.gate_shared(on, &weights.shared, count, rows)?;
            self.end_shared(on, &weights.shared, count, rows)?;
        }
        self.last(on, &weights.experts, count, waves, rows)
    }

    /// How well each expert fits to each row. `rt_prefill_bf16_64x128_k64_opt_kernel`.
    fn score(&mut self, on: On<'_>, weights: &FeedForward, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.attention.project_scores;
        program.project_scores(
            stream,
            &*kernels
                .two([EXPERTS / 128, count.div_ceil(64)], [256, 1], |shape| program.prepare_project_scores(shape))?,
            &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
            &*stream.read(&weights.gate, ..)?.of()?,
            &mut *stream.write(&mut self.scores, ..count * EXPERTS)?.of()?,
            count as u32,
            EXPERTS as u32,
            HIDDEN as u32 / 64,
        )?;
        Ok(())
    }

    /// The six experts of each row, and the lists of them, in one kernel for up to 128 rows.
    /// `rt_router_topk6_pack_csr_fused_kernel`.
    fn pick_and_list(&mut self, on: On<'_>, weights: &FeedForward, count: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, lists, pairs) = (&kernels.moe.pick_and_list, &mut self.lists, count * CHOSEN);
        program.pick_and_list(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_pick_and_list(shape))?,
            &*stream.read(&self.scores, ..count * EXPERTS)?,
            &*stream.read(&weights.bias, ..)?,
            &*stream.nothing()?,
            count as u32,
            &mut *stream.write(&mut self.chosen, ..pairs)?,
            &mut *stream.write(&mut self.shares, ..pairs)?,
            &mut *stream.write(&mut lists.active, ..)?,
            &mut *stream.write(&mut lists.starts, ..)?,
            &mut *stream.write(&mut lists.rows, ..pairs)?,
            &mut *stream.write(&mut lists.shares, ..pairs)?,
            &mut *stream.write(&mut lists.places, ..pairs)?,
            &mut *stream.write(&mut lists.slots, ..pairs)?,
            &mut *stream.write(&mut lists.count, ..)?,
            0,
            &mut *stream.write(&mut self.tiles.experts, ..)?,
            &mut *stream.write(&mut self.tiles.rows, ..)?,
            &mut *stream.write(&mut self.tiles.count, ..)?,
            &mut *stream.write(&mut self.next, ..2)?,
            &*stream.nothing_mut::<u32>()?.shared()?,
        )?;
        Ok(())
    }

    /// The six experts of each row alone. Rows of images have a bias of their own: `images` has their marks, the first
    /// row and how far apart the rows are. If the ranks share the rows, the experts also go into what this one sends of
    /// each row, `packed`. `rt_router_topk6_canonical_kernel`.
    fn pick(
        &mut self, on: On<'_>, weights: &FeedForward, count: usize, images: Option<(&Buffer<u8>, usize, usize)>,
        packed: Option<(&mut Buffer<u8>, Range<usize>)>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.moe.router;
        let images = images.zip(weights.image_bias.as_ref());
        program.pick_experts(
            stream,
            &*kernels.one(count, 32, |shape| program.prepare_pick_experts(shape))?,
            &*stream.read(&self.scores, ..count * EXPERTS)?,
            &*stream.read(&weights.bias, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut self.chosen, ..count * CHOSEN)?,
            &mut *stream.write(&mut self.shares, ..count * CHOSEN)?,
            count as u32,
            &mut *match packed {
                Some((to, range)) => stream.write(to, range)?.of()?,
                None => stream.nothing_mut()?,
            },
            PACKED as u32 / 4,
            &*match images {
                Some((_, bias)) => stream.read(bias, ..)?,
                None => stream.nothing()?,
            },
            &*stream.nothing()?,
            &*match images {
                Some(((marks, ..), _)) => stream.read(marks, ..)?,
                None => stream.nothing()?,
            },
            images.map_or(0, |((_, first, _), _)| first) as u32,
            images.map_or(1, |((.., step), _)| step) as u32,
            &*stream.nothing_mut::<u32>()?.shared()?,
        )?;
        Ok(())
    }

    /// The lists for up to 127 rows. `rt_moe_pack_csr_kernel`.
    fn list_few(&mut self, on: On<'_>, count: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, lists, pairs) = (&kernels.moe.router, &mut self.lists, count * CHOSEN);
        program.list_pairs(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_list_pairs(shape))?,
            &*stream.read(&self.chosen, ..pairs)?,
            &*stream.read(&self.shares, ..pairs)?,
            count as u32,
            &mut *stream.write(&mut lists.active, ..)?,
            &mut *stream.write(&mut lists.starts, ..)?,
            &mut *stream.write(&mut lists.rows, ..pairs)?,
            &mut *stream.write(&mut lists.shares, ..pairs)?,
            &mut *stream.write(&mut lists.places, ..pairs)?,
            &mut *stream.write(&mut lists.slots, ..pairs)?,
            &mut *stream.write(&mut lists.count, ..)?,
            0,
            &mut *stream.write(&mut self.tiles.experts, ..)?,
            &mut *stream.write(&mut self.tiles.rows, ..)?,
            &mut *stream.write(&mut self.tiles.count, ..)?,
            &mut *stream.write(&mut self.next, ..2)?,
        )?;
        Ok(())
    }

    /// The lists for any number of rows, and if `tile` isn't 0, tiles of so many rows. `rt_moe_pack_csr_hist_kernel`,
    /// `rt_moe_pack_csr_scan_kernel` and `rt_moe_pack_csr_scatter_kernel`.
    fn list(&mut self, on: On<'_>, count: usize, tile: u32, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (pairs, counts, lists) = (count * CHOSEN, Parts::of(rows, count).counts, &mut self.lists);
        let program = &kernels.core.small;
        program.count_experts(
            stream,
            &*kernels.one(48, 256, |shape| program.prepare_count_experts(shape))?,
            &*stream.read(&self.chosen, ..pairs)?,
            &mut *stream.write(&mut rows.shared, counts.clone())?.of()?,
            pairs.div_ceil(48) as u32,
        )?;
        program.place_experts(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_place_experts(shape))?,
            &mut *stream.write(&mut rows.shared, counts.clone())?.of()?,
            &mut *stream.write(&mut lists.active, ..)?,
            &mut *stream.write(&mut lists.starts, ..)?,
            &mut *stream.write(&mut lists.count, ..)?,
            &mut *stream.write(&mut self.tiles.experts, ..)?,
            &mut *stream.write(&mut self.tiles.rows, ..)?,
            &mut *stream.write(&mut self.tiles.count, ..)?,
            tile,
        )?;
        let program = &kernels.moe.router;
        program.scatter_pairs(
            stream,
            &*kernels.one(48, 256, |shape| program.prepare_scatter_pairs(shape))?,
            &*stream.read(&self.chosen, ..pairs)?,
            &*stream.read(&self.shares, ..pairs)?,
            &*stream.read(&rows.shared, counts)?.of()?,
            &mut *stream.write(&mut lists.rows, ..pairs)?,
            &mut *stream.write(&mut lists.shares, ..pairs)?,
            &mut *stream.write(&mut lists.places, ..pairs)?,
            &mut *stream.write(&mut lists.slots, ..pairs)?,
        )?;
        Ok(())
    }

    /// The first step for all experts: for those with up to `FEW` rows as in `first`, and for tiles of the others. The
    /// blocks of the former count in `next[at]`. The second list may have more tiles than there is room for, and these
    /// would be left out, as in the original.
    fn first_by_size(
        &mut self, on: On<'_>, experts: &weights::Experts, count: usize, at: usize, rows: &Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.moe.router;
        program.split_experts(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_split_experts(shape))?,
            &*stream.read(&self.lists.starts, ..)?,
            &*stream.read(&self.lists.count, ..)?,
            FEW as u32,
            128,
            &mut *stream.write(&mut self.sparse, ..)?,
            &mut *stream.write(&mut self.sparses, ..)?,
            &mut *stream.write(&mut self.dense.experts, ..)?,
            &mut *stream.write(&mut self.dense.rows, ..)?,
            &mut *stream.write(&mut self.dense.count, ..)?,
            &mut *stream.write(&mut self.next, at..at + 1)?,
        )?;
        self.first(on, experts, count, Some(at), rows)?;
        let (pairs, tiles) = (count * CHOSEN, (count * CHOSEN / (FEW + 1) + 32).min(TILES));
        let (program, lists) = (&kernels.prefill.copied_128, &self.lists);
        let shape = [INNER / 96, tiles];
        program.copied_128(
            stream,
            &*kernels.two_sharing(shape, [384, 1], 57344, |shape| program.prepare_copied_128(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&lists.rows, ..pairs)?.of()?,
            &*stream.read(&lists.shares, ..pairs)?,
            &*stream.read(&lists.starts, ..)?.of()?,
            &*stream.read(&lists.active, ..)?,
            &*stream.read(&self.dense.experts, ..)?,
            &*stream.read(&self.dense.rows, ..)?.of()?,
            &*stream.read(&self.dense.count, ..)?,
            &*stream.places(&experts.w1.weights)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*stream.places(&experts.w3.weights)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut self.codes, ..pairs * INNER)?.of()?,
            &mut *stream.write(&mut self.scales, ..pairs * INNER / SCALED)?,
            INNER as u32,
        )?;
        Ok(())
    }

    /// The first step for all pairs, or for the experts with few rows, whose blocks count in `next[few]`.
    /// `rt_moe_decode_w1w3_p13c_k32pp_kernel`, and
    /// `rt_moe_decode_w1w3_p15i_k16seq_kernel` for one row.
    fn first(
        &mut self, on: On<'_>, experts: &weights::Experts, count: usize, few: Option<usize>, rows: &Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (lists, pairs) = (&self.lists, count * CHOSEN);
        let at = few.unwrap_or(0);
        macro_rules! launch {
            ($name:ident, $prepare:ident, $blocks:literal) => {{
                let program = &kernels.moe.$name;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&lists.rows, ..pairs)?,
                    &*stream.read(&lists.shares, ..pairs)?,
                    &*stream.read(&lists.starts, ..)?,
                    &*stream.read(&lists.active, ..)?,
                    &*stream.places(&experts.w1.weights)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.places(&experts.w3.weights)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    &mut *stream.write(&mut self.codes, ..pairs * INNER)?,
                    &mut *stream.write(&mut self.scales, ..pairs * INNER / SCALED)?,
                    INNER as u32,
                    &*stream.read(if few.is_some() { &self.sparses } else { &lists.count }, ..)?,
                    &*stream.write(&mut self.next, at..at + 1)?.shared()?,
                    &*if few.is_some() { stream.read(&self.sparse, ..)? } else { stream.nothing()? },
                )?
            }};
        }
        match count {
            1 => launch!(first_16_short_early, prepare_first_16_short_early, 108),
            ..LEAST => launch!(first_8_early, prepare_first_8_early, 144),
            _ => launch!(first_16, prepare_first_16, 96),
        }
        Ok(())
    }

    /// The second step for all pairs, with the shared output on top. The sums go to `rows.output`, or if there are
    /// `waves`, into the ring's own memory: then this says whether each rank adds up a part. The blocks count in
    /// `next[1]`. `rt_moe_decode_w2_fast_p13c_kernel` and `rt_moe_decode_w2_wormhole_p15o_kernel`.
    fn last(
        &mut self, on: On<'_>, experts: &weights::Experts, count: usize, waves: Option<bool>, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (lists, pairs, shared) = (&self.lists, count * CHOSEN, Parts::of(rows, count).shared);
        macro_rules! launch {
            (
                $name:ident, $prepare:ident, $blocks:literal, $control:expr, $state:expr, $waves:expr, $slab:expr,
                $quarters:expr
            ) => {{
                let program = &kernels.moe.$name;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.codes, ..pairs * INNER)?.of()?,
                    &*stream.read(&self.scales, ..pairs * INNER / SCALED)?,
                    &*stream.read(&lists.starts, ..)?,
                    &*stream.read(&lists.active, ..)?,
                    &*stream.read(&lists.count, ..)?,
                    &*stream.places(&experts.w2.weights)?,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                    HIDDEN as u32,
                    &*stream.write(&mut self.next, 1..2)?.shared()?,
                    &*stream.read(&lists.rows, ..pairs)?,
                    &*stream.read(&lists.slots, ..pairs)?,
                    &*stream.read(&rows.shared, shared)?.of()?,
                    &*stream.write(&mut self.turns, ..count * TURNS)?.shared()?,
                    count as u32,
                    &*$control,
                    &*$state,
                    &*$waves,
                    &*$slab,
                    $quarters,
                    false,
                )?
            }};
        }
        match waves {
            Some(quarters) => {
                let memory = ring.memory()?;
                launch!(
                    last_16_waves,
                    prepare_last_16_waves,
                    144,
                    memory.control()?,
                    memory.state()?,
                    memory.waves()?,
                    memory.slab()?,
                    quarters
                );
            }
            None if count < LEAST => {
                launch!(
                    last_8_early,
                    prepare_last_8_early,
                    192,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    false
                );
            }
            None => {
                launch!(
                    last_16,
                    prepare_last_16,
                    144,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    stream.nothing_mut::<u8>()?.shared()?,
                    false
                );
            }
        }
        Ok(())
    }

    /// The first step of the shared product for up to 128 rows. `rt_prefill_mxfp8_narrow_k64_s4_kernel`.
    fn gate_shared_narrow(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.attention.project_shared_narrow;
        let steps = HIDDEN as u32 / 64;
        program.project_shared_narrow(
            stream,
            &*kernels.one(INNER / 16, 256, |shape| program.prepare_project_shared_narrow(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&weights.w1.weight, ..)?.of()?,
            &*stream.read(&weights.w1.scale, ..)?.of()?,
            &*stream.read(&weights.w3.weight, ..)?.of()?,
            &*stream.read(&weights.w3.scale, ..)?.of()?,
            &mut *stream.write(&mut self.shared_codes, ..count * INNER)?.of()?,
            &mut *stream.write(&mut self.shared_scales, ..count * INNER / SCALED)?,
            &mut *stream.write(&mut self.halves, ..PARTED * INNER / 2)?,
            &*stream.write(&mut self.arrived, ..INNER / SCALED)?.shared()?,
            count as u32,
            INNER as u32,
            steps,
            steps,
            steps,
        )?;
        Ok(())
    }

    /// The same for more rows. `rt_prefill_shared_w1w3_128x64_k64_s3_kernel`.
    fn gate_shared(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.attention.project_shared;
        let (blocks, steps) = ([INNER / 64, count.div_ceil(128)], HIDDEN as u32 / 64);
        program.project_shared(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.prepare_project_shared(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&weights.w1.weight, ..)?.of()?,
            &*stream.read(&weights.w1.scale, ..)?.of()?,
            &*stream.read(&weights.w3.weight, ..)?.of()?,
            &*stream.read(&weights.w3.scale, ..)?.of()?,
            &mut *stream.write(&mut self.shared_codes, ..count * INNER)?.of()?,
            &mut *stream.write(&mut self.shared_scales, ..count * INNER / SCALED)?,
            count as u32,
            INNER as u32,
            steps,
            steps,
            steps,
        )?;
        Ok(())
    }

    /// The second step of the shared product, whose output the experts' last kernel adds.
    /// `rt_linear_mxfp8_mma_tiled_kernel`.
    fn end_shared(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let to = Parts::of(rows, count).shared;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $tile:literal) => {{
                let program = &kernels.moe.$name;
                let blocks = [HIDDEN / $tile, count.div_ceil($tile)];
                program.$name(
                    stream,
                    &*kernels.two(blocks, [256, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&self.shared_codes, ..count * INNER)?.of()?,
                    &*stream.read(&self.shared_scales, ..count * INNER / SCALED)?,
                    &*stream.read(&weights.w2.weight, ..)?.of()?,
                    &*stream.read(&weights.w2.scale, ..)?,
                    &mut *stream.write(&mut rows.shared, to)?.of()?,
                    count as u32,
                    HIDDEN as u32,
                    (INNER / SCALED) as u32,
                    0,
                    0,
                    (INNER / SCALED) as u32,
                    (INNER / SCALED) as u32,
                    0,
                    HIDDEN as u32,
                    0,
                    0,
                    false,
                )?
            }};
        }
        match count {
            ..=PARTED => launch!(coded_64x64, prepare_coded_64x64, 64),
            _ => launch!(coded_128x128, prepare_coded_128x128, 128),
        }
        Ok(())
    }
}
