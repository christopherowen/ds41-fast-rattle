//! The second half of a layer: a matrix product that is the same for all rows, and six experts for each row.
//! `src/runtime/26_moe.cuh`.
//!
//! Both have two steps. The first makes 576 numbers of a row, this rank's quarter, in fp8 with a scale for each 32. The
//! second makes a row of them again. A row's sum is that of the shared product and of its six experts, over all ranks.
//! Kernels take the experts one by one, so lists say which rows have chosen each: `Pairs`.

mod few;
pub mod offload;
pub(crate) mod packed_sp;
mod paged;
pub use paged::{PagedResident, PagedShort};
pub mod shared;

use super::{Form, Halves, PARTED, Rows};
use crate::check;
use crate::device::{Device, Event};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::long::experts::{PICKED as CHOSEN, Pairs, TILES};
use crate::memory::Buffer;
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS, SCALED};
use crate::ring::Sent;
use crate::weights::{self, FeedForward, Layer, Mix, Weights};
use ds41_ring::state::op;
use few::Few;
use std::ops::Range;

/// Experts with more rows than this get kernels that copy whole tiles into shared memory. `w1w3_mapped_cutoff`.
const FEW: usize = 16;
/// Prompts with so many rows have both steps of the experts at the same time. `kLptMinM` and `kLptAutoMaxM`.
const LEAST: usize = 4;
const AT_ONCE: usize = 32;
/// Up to so many rows, the second step takes 16 rows of an expert at once, and for more rows 32.
const NARROW: usize = 48;
/// Up to so many rows, kernels start before the one in front of them has ended. `decode_pdl_enabled`.
const EARLY: usize = 16;
/// From so many rows on, the experts with many rows are apart from those with few.
const SPLIT: usize = 160;
/// Up to so many own rows of those that the ranks share, the input is normed before the scores are found.
const EARLY_NORMED: usize = 128;
/// Up to so many rows, the sums go into the ring in four waves as they are made. `kRingWormholeHighMMaxM`.
const WAVES: usize = 192;
/// How many parts of a row take turns in the second step, up to 2560 rows. For more rows there is a turn for each 256
/// columns. `Pairs::turns` has room for both.
const TURNS: usize = HIDDEN / 64;
/// The bytes of a row that ranks send each other: its codes, scales, experts and shares. `kSpMoeAgRowBytes`.
pub const PACKED: usize = HIDDEN + HIDDEN / SCALED + 2 * 4 * CHOSEN;
/// Counts of how many rows of each expert each block of `count_experts` has found.
const COUNTS: usize = 48 * EXPERTS;

/// What the experts have on the GPU for themselves.
pub struct Experts<F = Few> {
    /// The rows with their experts, sorted by the expert, and what the first step makes of them.
    pub pairs: Pairs,
    /// Where the pairs of each row are. `d_tok_to_pairs`.
    pub(crate) places: Buffer<u32>,
    /// The experts with only a few rows, and those with many, in tiles: which expert, its first pair, and how many
    /// tiles there are. `d_moe_sparse_ei`, `d_moe_num_sparse`, `d_moe_dense_tile_ei`, `d_moe_dense_tile_moff` and
    /// `d_moe_num_dense_tiles`.
    sparse: Buffer<u32>,
    sparses: Buffer<u32>,
    dense_expert: Buffer<u32>,
    dense_first: Buffer<u32>,
    denses: Buffer<u32>,
    /// Halves of the shared first step that wait for each other, and how many are there. `d_sh_pair_buf` and
    /// `d_sh_pair_ctr`.
    halves: Buffer<u32>,
    arrived: Buffer<u32>,
    /// Per-rank MoE inner width (`2304` for TP1, `1152` for TP2, `768` for TP3, `576` for TP4).
    inner: usize,
    /// The input is there, for the shared product on another stream, and its output is. `ev_moe_in_ready` and
    /// `ev_shared_done`.
    pub(crate) begins: Event,
    pub(crate) shared_made: Event,
    pub(crate) few: F,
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
        Self::allocate(device, most, || Few::new(device, on, weights))
    }
}

impl<F> Experts<F> {
    fn allocate(device: &Device, most: usize, few: impl FnOnce() -> Result<F>) -> Result<Self> {
        Self::allocate_with_inner(device, most, INNER, few)
    }

    /// Allocates expert scratch buffers for a runtime per-rank MoE inner width (`576 | 768 | 1152 | 2304`).
    /// Keeps TP4 (`INNER == 576`) allocations bit-identical and resizes `pairs.codes`/`pairs.scales`
    /// plus `halves`/`arrived` for wider TP1/TP2/TP3 shards without touching `long/experts.rs`.
    pub(super) fn allocate_with_inner(
        device: &Device, most: usize, inner: usize, few: impl FnOnce() -> Result<F>,
    ) -> Result<Self> {
        check!(matches!(inner, 576 | 768 | 1152 | 2304), "unsupported TP MoE inner width {inner}");
        let mut pairs = Pairs::new(device, most)?;
        if inner != INNER {
            let pair_count = (most + 3).next_multiple_of(4) * CHOSEN;
            pairs.codes = device.zeros("d_moe_act_fp8", pair_count * inner)?;
            pairs.scales = device.zeros("d_moe_act_sc", pair_count * inner / SCALED)?;
        }
        Ok(Self {
            pairs,
            places: device.zeros("d_tok_to_pairs", (most + 3).next_multiple_of(4) * CHOSEN)?,
            sparse: device.zeros("d_moe_sparse_ei", EXPERTS)?,
            sparses: device.zeros("d_moe_num_sparse", 1)?,
            dense_expert: device.zeros("d_moe_dense_tile_ei", TILES)?,
            dense_first: device.zeros("d_moe_dense_tile_moff", TILES)?,
            denses: device.zeros("d_moe_num_dense_tiles", 1)?,
            halves: device.zeros("d_sh_pair_buf", 2 * PARTED * inner)?,
            arrived: device.zeros("d_sh_pair_ctr", (RANKS * INNER).max(inner) / SCALED)?,
            inner,
            begins: device.event("ev_moe_in_ready")?,
            shared_made: device.event("ev_shared_done")?,
            few: few()?,
        })
    }
}

impl Experts {
    /// Reads `rows.input` and `rows.codes`, and leaves the sum over all ranks in `rows.output`. `run_moe_sublayer`.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let Layer { forward: weights, forward_mix, .. } = &weights.layers[half.layer];
        let images = images.filter(|_| weights.image_bias.is_some());
        let mix = half.is_parted().then_some(forward_mix);
        match half.form {
            Form::Many if half.kept() <= PARTED => self.run_short(on, weights, mix, half, images, rows),
            Form::Many => self.run_long(on, weights, half, images, rows),
            _ => Err(Error::new("the ranks share these rows, and `run_shared` is for them")),
        }
    }

    /// Up to 128 rows of prompts. The shared product runs beside the experts. `mix` is as in `Rows::sum_and_share`.
    fn run_short(
        &mut self, on: On<'_>, weights: &FeedForward, mix: Option<&Mix>, half: Halves, images: Option<&Buffer<u8>>,
        rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        let count = half.kept();
        self.begin_short(on, weights, half, images, rows)?;
        let sent = match count {
            ..LEAST => {
                self.first(on, &weights.experts, count, None, rows)?;
                stream.wait_for(&self.shared_made)?;
                self.last(on, &weights.experts, count, None, rows)?;
                None
            }
            ..=AT_ONCE => Some(self.both(on, &weights.experts, half.layer, count, rows)?),
            _ => {
                let halves = ring.way(count * HIDDEN)?.op == op::SCATTER_THEN_GATHER;
                self.one_by_one(on, weights, count, Some(halves), true, rows)?;
                Some(Sent::Waves { halves })
            }
        };
        rows.sum_and_share(on, mix, count, sent)
    }

    /// More rows, of which each rank has all.
    fn run_long(
        &mut self, on: On<'_>, weights: &FeedForward, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, ring, .. } = on;
        let count = half.kept();
        self.score(on, weights, 0..count, rows)?;
        self.pick(on, weights, 0..count, images.map(|images| (images, half.first, 1)), None)?;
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
            stream.fill(&mut self.pairs.next, ..2, 0)?;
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
}

impl<F> Experts<F> {
    /// Start the shared product and list the pairs before choosing how to read the experts.
    fn begin_short<E>(
        &mut self, on: On<'_>, weights: &FeedForward<E>, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        let On { stream, side, .. } = on;
        let count = half.kept();
        stream.record(&self.begins)?;
        side.aux.wait_for(&self.begins)?;
        let beside = On { stream: &side.aux, ..on };
        if count <= PARTED {
            self.gate_shared_narrow(beside, &weights.shared, count, rows)?;
        } else {
            self.gate_shared(beside, &weights.shared, count, rows)?;
        }
        self.end_shared(beside, &weights.shared, count, rows)?;
        side.aux.record(&self.shared_made)?;
        self.score(on, weights, 0..count, rows)?;
        match images {
            Some(images) => {
                self.pick(on, weights, 0..count, Some((images, half.first, 1)), None)?;
                if count < PARTED { self.list_few(on, count)? } else { self.list(on, count, 0, rows)? }
            }
            None if count <= EARLY => self.pick_and_list_few(on, weights, count, None)?,
            None if count <= PARTED => self.pick_and_list(on, weights, count)?,
            None => {
                self.pick(on, weights, 0..count, None, None)?;
                self.list(on, count, 0, rows)?;
            }
        }
        Ok(())
    }

    /// How well each expert fits to each of the rows at `own`. `rt_prefill_bf16_64x128_k64_opt_kernel`.
    fn score<E>(&mut self, on: On<'_>, weights: &FeedForward<E>, own: Range<usize>, rows: &Rows) -> Result<()> {
        let (On { kernels, stream, .. }, count) = (on, own.len());
        let program = &kernels.attention.project_scores;
        program.project_scores(
            stream,
            &*kernels
                .two([EXPERTS / 128, count.div_ceil(64)], [256, 1], |shape| program.prepare_project_scores(shape))?,
            &*stream.read(&rows.input, own.start * HIDDEN..own.end * HIDDEN)?.of()?,
            &*stream.read(&weights.gate, ..)?.of()?,
            &mut *stream.write(&mut self.pairs.scores, ..count * EXPERTS)?.of()?,
            count as u32,
            EXPERTS as u32,
            HIDDEN as u32 / 64,
        )?;
        Ok(())
    }

    /// The six experts of each row, and the lists of them, in one kernel for up to 128 rows.
    /// `rt_router_topk6_pack_csr_fused_kernel`.
    fn pick_and_list<E>(&mut self, on: On<'_>, weights: &FeedForward<E>, count: usize) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, pairs) = (&kernels.moe.router, count * CHOSEN);
        program.pick_and_list(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_pick_and_list(shape))?,
            &*stream.read(&self.pairs.scores, ..count * EXPERTS)?,
            &*stream.read(&weights.bias, ..)?,
            &*stream.nothing()?,
            count as u32,
            &mut *stream.write(&mut self.pairs.ids, ..pairs)?,
            &mut *stream.write(&mut self.pairs.shares, ..pairs)?,
            &mut *stream.write(&mut self.pairs.active, ..)?,
            &mut *stream.write(&mut self.pairs.starts, ..)?,
            &mut *stream.write(&mut self.pairs.rows, ..pairs)?,
            &mut *stream.write(&mut self.pairs.weights, ..pairs)?.of()?,
            &mut *stream.write(&mut self.places, ..pairs)?,
            &mut *stream.write(&mut self.pairs.slots, ..pairs)?,
            &mut *stream.write(&mut self.pairs.actives, ..)?,
            0,
            &mut *stream.write(&mut self.pairs.tile_expert, ..)?,
            &mut *stream.write(&mut self.pairs.tile_first, ..)?,
            &mut *stream.write(&mut self.pairs.tiles, ..)?,
            &mut *stream.write(&mut self.pairs.next, ..2)?,
            &*stream.nothing_mut::<u32>()?.shared()?,
        )?;
        Ok(())
    }

    /// The six experts of each row alone, which go to the places `to`. Rows of images have a bias of their own:
    /// `images` has their marks, the first row and how far apart the rows are. If the ranks share the rows, the experts
    /// also go into what this one sends of each row, `packed`. `rt_router_topk6_canonical_kernel`.
    fn pick<E>(
        &mut self, on: On<'_>, weights: &FeedForward<E>, to: Range<usize>, images: Option<(&Buffer<u8>, usize, usize)>,
        packed: Option<(&mut Buffer<u8>, Range<usize>)>,
    ) -> Result<()> {
        let (On { kernels, stream, .. }, count) = (on, to.len());
        let to = to.start * CHOSEN..to.end * CHOSEN;
        let program = &kernels.moe.router;
        let images = images.zip(weights.image_bias.as_ref());
        program.pick_experts(
            stream,
            &*kernels.one(count, 32, |shape| program.prepare_pick_experts(shape))?,
            &*stream.read(&self.pairs.scores, ..count * EXPERTS)?,
            &*stream.read(&weights.bias, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut self.pairs.ids, to.clone())?,
            &mut *stream.write(&mut self.pairs.shares, to)?,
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
        let (program, pairs) = (&kernels.moe.router, count * CHOSEN);
        program.list_pairs(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_list_pairs(shape))?,
            &*stream.read(&self.pairs.ids, ..pairs)?,
            &*stream.read(&self.pairs.shares, ..pairs)?,
            count as u32,
            &mut *stream.write(&mut self.pairs.active, ..)?,
            &mut *stream.write(&mut self.pairs.starts, ..)?,
            &mut *stream.write(&mut self.pairs.rows, ..pairs)?,
            &mut *stream.write(&mut self.pairs.weights, ..pairs)?.of()?,
            &mut *stream.write(&mut self.places, ..pairs)?,
            &mut *stream.write(&mut self.pairs.slots, ..pairs)?,
            &mut *stream.write(&mut self.pairs.actives, ..)?,
            0,
            &mut *stream.write(&mut self.pairs.tile_expert, ..)?,
            &mut *stream.write(&mut self.pairs.tile_first, ..)?,
            &mut *stream.write(&mut self.pairs.tiles, ..)?,
            &mut *stream.write(&mut self.pairs.next, ..2)?,
        )?;
        Ok(())
    }

    /// The lists for any number of rows, and if `tile` isn't 0, tiles of so many rows. `rt_moe_pack_csr_hist_kernel`,
    /// `rt_moe_pack_csr_scan_kernel` and `rt_moe_pack_csr_scatter_kernel`.
    fn list(&mut self, on: On<'_>, count: usize, tile: u32, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (pairs, counts) = (count * CHOSEN, Parts::of(rows, count).counts);
        let program = &kernels.core.small;
        program.count_experts(
            stream,
            &*kernels.one(48, 256, |shape| program.prepare_count_experts(shape))?,
            &*stream.read(&self.pairs.ids, ..pairs)?,
            &mut *stream.write(&mut rows.shared, counts.clone())?.of()?,
            pairs.div_ceil(48) as u32,
        )?;
        program.place_experts(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_place_experts(shape))?,
            &mut *stream.write(&mut rows.shared, counts.clone())?.of()?,
            &mut *stream.write(&mut self.pairs.active, ..)?,
            &mut *stream.write(&mut self.pairs.starts, ..)?,
            &mut *stream.write(&mut self.pairs.actives, ..)?,
            &mut *stream.write(&mut self.pairs.tile_expert, ..)?,
            &mut *stream.write(&mut self.pairs.tile_first, ..)?,
            &mut *stream.write(&mut self.pairs.tiles, ..)?,
            tile,
        )?;
        let program = &kernels.moe.router;
        program.scatter_pairs(
            stream,
            &*kernels.one(48, 256, |shape| program.prepare_scatter_pairs(shape))?,
            &*stream.read(&self.pairs.ids, ..pairs)?,
            &*stream.read(&self.pairs.shares, ..pairs)?,
            &*stream.read(&rows.shared, counts)?.of()?,
            &mut *stream.write(&mut self.pairs.rows, ..pairs)?,
            &mut *stream.write(&mut self.pairs.weights, ..pairs)?.of()?,
            &mut *stream.write(&mut self.places, ..pairs)?,
            &mut *stream.write(&mut self.pairs.slots, ..pairs)?,
        )?;
        Ok(())
    }
}

impl Experts {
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
            &*stream.read(&self.pairs.starts, ..)?,
            &*stream.read(&self.pairs.actives, ..)?,
            FEW as u32,
            128,
            &mut *stream.write(&mut self.sparse, ..)?,
            &mut *stream.write(&mut self.sparses, ..)?,
            &mut *stream.write(&mut self.dense_expert, ..)?,
            &mut *stream.write(&mut self.dense_first, ..)?,
            &mut *stream.write(&mut self.denses, ..)?,
            &mut *stream.write(&mut self.pairs.next, at..at + 1)?,
        )?;
        self.first(on, experts, count, Some(at), rows)?;
        self.first_in_tiles(on, experts, count, count * CHOSEN / (FEW + 1) + 32, true, rows)
    }

    /// The first step for all tiles of 128 rows, or for those of the experts with many rows. There are up to `most` of
    /// them. `rt_prefill_moe_w1w3_a4_opt_kernel<128>`.
    fn first_in_tiles(
        &mut self, on: On<'_>, experts: &weights::Experts, count: usize, most: usize, many: bool, rows: &Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (pairs, shape) = (count * CHOSEN, [INNER / 96, most.min(TILES)]);
        let program = &kernels.prefill.copied_128;
        let (expert, first, tiles) = match many {
            true => (&self.dense_expert, &self.dense_first, &self.denses),
            false => (&self.pairs.tile_expert, &self.pairs.tile_first, &self.pairs.tiles),
        };
        program.copied_128(
            stream,
            &*kernels.two_sharing(shape, [384, 1], 57344, |shape| program.prepare_copied_128(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&self.pairs.rows, ..pairs)?.of()?,
            &*stream.read(&self.pairs.weights, ..pairs)?.of()?,
            &*stream.read(&self.pairs.starts, ..)?.of()?,
            &*stream.read(&self.pairs.active, ..)?,
            &*stream.read(expert, ..)?,
            &*stream.read(first, ..)?.of()?,
            &*stream.read(tiles, ..)?,
            &*stream.places(&experts.w1.weights)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*stream.places(&experts.w3.weights)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut self.pairs.codes, ..pairs * INNER)?.of()?,
            &mut *stream.write(&mut self.pairs.scales, ..pairs * INNER / SCALED)?,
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
        let (pairs, at) = (count * CHOSEN, few.unwrap_or(0));
        macro_rules! launch {
            ($name:ident, $prepare:ident, $blocks:literal) => {{
                let program = &kernels.moe.$name;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&self.pairs.rows, ..pairs)?,
                    &*stream.read(&self.pairs.weights, ..pairs)?.of()?,
                    &*stream.read(&self.pairs.starts, ..)?,
                    &*stream.read(&self.pairs.active, ..)?,
                    &*stream.places(&experts.w1.weights)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.places(&experts.w3.weights)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    &mut *stream.write(&mut self.pairs.codes, ..pairs * INNER)?,
                    &mut *stream.write(&mut self.pairs.scales, ..pairs * INNER / SCALED)?,
                    INNER as u32,
                    &*stream.read(if few.is_some() { &self.sparses } else { &self.pairs.actives }, ..)?,
                    &*stream.write(&mut self.pairs.next, at..at + 1)?.shared()?,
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
        let (pairs, shared) = (count * CHOSEN, Parts::of(rows, count).shared);
        macro_rules! launch {
            (
                $name:ident, $prepare:ident, $blocks:literal, $control:expr, $state:expr, $waves:expr, $slab:expr,
                $quarters:expr
            ) => {{
                let program = &kernels.moe.$name;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.pairs.codes, ..pairs * INNER)?.of()?,
                    &*stream.read(&self.pairs.scales, ..pairs * INNER / SCALED)?,
                    &*stream.read(&self.pairs.starts, ..)?,
                    &*stream.read(&self.pairs.active, ..)?,
                    &*stream.read(&self.pairs.actives, ..)?,
                    &*stream.places(&experts.w2.weights)?,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                    HIDDEN as u32,
                    &*stream.write(&mut self.pairs.next, 1..2)?.shared()?,
                    &*stream.read(&self.pairs.rows, ..pairs)?,
                    &*stream.read(&self.pairs.slots, ..pairs)?,
                    &*stream.read(&rows.shared, shared)?.of()?,
                    &*stream.write(&mut self.pairs.turns, ..count * TURNS)?.shared()?,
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
        macro_rules! launch_with_waves {
            ($name:ident, $prepare:ident, $blocks:literal, $quarters:expr) => {{
                let memory = ring.memory()?;
                launch!(
                    $name,
                    $prepare,
                    $blocks,
                    memory.control()?,
                    memory.state()?,
                    memory.waves()?,
                    memory.slab()?,
                    $quarters
                )
            }};
        }
        match waves {
            Some(quarters) if count <= NARROW => {
                launch_with_waves!(last_16_waves, prepare_last_16_waves, 192, quarters);
            }
            Some(quarters) => launch_with_waves!(last_32_waves, prepare_last_32_waves, 144, quarters),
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
                    last_32,
                    prepare_last_32,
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
}

impl<F> Experts<F> {
    /// The first step of the shared product for up to 128 rows. `rt_prefill_mxfp8_narrow_k64_s4_kernel`.
    fn gate_shared_narrow(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.attention.project_shared_narrow;
        let (inner, steps) = (self.inner, HIDDEN as u32 / 64);
        program.project_shared_narrow(
            stream,
            &*kernels.one(inner / 16, 256, |shape| program.prepare_project_shared_narrow(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&weights.w1.weight, ..)?.of()?,
            &*stream.read(&weights.w1.scale, ..)?.of()?,
            &*stream.read(&weights.w3.weight, ..)?.of()?,
            &*stream.read(&weights.w3.scale, ..)?.of()?,
            &mut *stream.write(&mut self.pairs.shared_codes, ..count * inner)?.of()?,
            &mut *stream.write(&mut self.pairs.shared_scales, ..count * inner / SCALED)?,
            &mut *stream.write(&mut self.halves, ..PARTED * inner / 2)?,
            &*stream.write(&mut self.arrived, ..inner / SCALED)?.shared()?,
            count as u32,
            inner as u32,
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
        let inner = self.inner;
        let (blocks, steps) = ([inner / 64, count.div_ceil(128)], HIDDEN as u32 / 64);
        program.project_shared(
            stream,
            &*kernels.two(blocks, [256, 1], |shape| program.prepare_project_shared(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&weights.w1.weight, ..)?.of()?,
            &*stream.read(&weights.w1.scale, ..)?.of()?,
            &*stream.read(&weights.w3.weight, ..)?.of()?,
            &*stream.read(&weights.w3.scale, ..)?.of()?,
            &mut *stream.write(&mut self.pairs.shared_codes, ..count * inner)?.of()?,
            &mut *stream.write(&mut self.pairs.shared_scales, ..count * inner / SCALED)?,
            count as u32,
            inner as u32,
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
        let (inner, to) = (self.inner, Parts::of(rows, count).shared);
        macro_rules! launch {
            ($name:ident, $prepare:ident, $tile:literal) => {{
                let program = &kernels.moe.$name;
                let blocks = [HIDDEN / $tile, count.div_ceil($tile)];
                program.$name(
                    stream,
                    &*kernels.two(blocks, [256, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&self.pairs.shared_codes, ..count * inner)?.of()?,
                    &*stream.read(&self.pairs.shared_scales, ..count * inner / SCALED)?,
                    &*stream.read(&weights.w2.weight, ..)?.of()?,
                    &*stream.read(&weights.w2.scale, ..)?,
                    &mut *stream.write(&mut rows.shared, to)?.of()?,
                    count as u32,
                    HIDDEN as u32,
                    (inner / SCALED) as u32,
                    0,
                    0,
                    (inner / SCALED) as u32,
                    (inner / SCALED) as u32,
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
