//! The drafter's three layers, which make all guesses of a batch at once. `src/runtime/31_dspark_body.cuh`, and the
//! launches of `include/ds41_dspark_body_opt.cuh`.
//!
//! Before the first layer all guesses are the same row but for the first one of each slot, so the first half begins
//! with one row for each slot, and one more. Up to `DIRECT` guesses, the kernel that ends a half leaves the rows in the
//! ring's memory, and while the ring brings the others' rows, another stream finds the next mixes. The last layer needs
//! the keys of all guesses, but queries only for those that somebody has asked for.

use super::batch::{Batch, ROWS, Shape};
use super::products::{DraftShard, Packs};
use crate::check;
use crate::device::{Device, Event};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::experts::Experts;
use crate::layers::{EPSILON, Rows};
use crate::long::experts::{PICKED, Pairs};
use crate::memory::{Buffer, Fixed, Read};
use crate::model::{HIDDEN, INNER, RANKS, SCALED};
use crate::ring::{DraftMixing, Mixing, Sent, Then, Way};
use crate::slots::Slots;
use crate::weights::{DraftLayer, Mix, Weights};
use std::mem::swap;
use std::ops::Range;

/// Up to so many rows a kernel puts its results into the ring's memory. `can_use_dspark_direct_mr_1wave`.
pub const DIRECT: usize = 128;
/// Eight parts of a row's 24 numbers, which the kernel for its mixes adds up, in f32.
const PARTS: usize = 192;
/// Where `d_o_local` starts in `Rows::shared`, for each row that there is room for.
pub(super) const SHARED_RESULTS: usize = 16384;

/// Standalone tiny scratch workspace used by `Drafter` when running alongside `PagedResident` (TP1/TP2)
/// instead of TP4's `Experts<Few>`. Keeps `PagedResident` / `Experts<Paged>` 100% untouched.
pub struct DraftScratch {
    pub pairs: Pairs,
    pub places: Buffer<u32>,
    pub sums: Buffer<f32>,
    pub arrived: Buffer<u32>,
    pub begins: Event,
    pub shared_made: Event,
}

impl DraftScratch {
    pub fn new(device: &Device, inner: usize) -> Result<Self> {
        let mut pairs = Pairs::new(device, ROWS)?;
        if inner != INNER {
            let pair_count = (ROWS + 3).next_multiple_of(4) * PICKED;
            pairs.codes = device.zeros("d_dspark_moe_act_fp8", pair_count * inner)?;
            pairs.scales = device.zeros("d_dspark_moe_act_sc", pair_count * inner / SCALED)?;
            pairs.shared_codes = device.zeros("d_dspark_sh_act_fp8", ROWS * inner)?;
            pairs.shared_scales = device.zeros("d_dspark_sh_act_sc", ROWS * inner / SCALED)?;
        }
        Ok(Self {
            pairs,
            places: device.zeros("d_dspark_tok_to_pairs", (ROWS + 3).next_multiple_of(4) * PICKED)?,
            sums: device.zeros("d_dspark_sh_p12_scratch", 2 * ROWS * inner)?,
            arrived: device.zeros("d_dspark_sh_p12_ctr", ROWS.div_ceil(32) * inner / SCALED)?,
            begins: device.event("ev_dspark_moe_in_ready")?,
            shared_made: device.event("ev_dspark_shared_done")?,
        })
    }

    pub fn workspace(&mut self) -> DraftWorkspace<'_> {
        DraftWorkspace {
            pairs: &mut self.pairs,
            places: &mut self.places,
            sums: &mut self.sums,
            arrived: &mut self.arrived,
            begins: &self.begins,
            shared_made: &self.shared_made,
        }
    }
}

/// Mutable scratch buffers shared by `Body::think` / `Body::share`, borrowed from either TP4 `Experts`
/// or TP1/TP2 `DraftScratch`.
pub struct DraftWorkspace<'a> {
    pub pairs: &'a mut Pairs,
    pub places: &'a mut Buffer<u32>,
    pub sums: &'a mut Buffer<f32>,
    pub arrived: &'a mut Buffer<u32>,
    pub begins: &'a Event,
    pub shared_made: &'a Event,
}

impl<'a> DraftWorkspace<'a> {
    pub fn from_experts(experts: &'a mut Experts) -> Self {
        Self {
            pairs: &mut experts.pairs,
            places: &mut experts.places,
            sums: &mut experts.few.sums,
            arrived: &mut experts.few.arrived,
            begins: &experts.begins,
            shared_made: &experts.shared_made,
        }
    }
}

/// What belongs to others, and the batch.
pub struct With<'a, E = crate::weights::Experts> {
    pub weights: &'a Weights<E>,
    /// `d_rope_freqs`, of which the first half is for the drafter too.
    pub speeds: Read<'a, f32>,
    pub slots: &'a Slots,
    pub rows: &'a mut Rows,
    pub workspace: DraftWorkspace<'a>,
    pub batch: &'a Batch,
}

/// The rows of half a layer.
#[derive(Clone, Copy)]
pub struct Half<'a> {
    pub number: usize,
    pub layer: &'a DraftLayer,
    pub drafts: usize,
    /// The guesses of each slot, and how many of them this layer makes. `blk` and `cur_blk`.
    pub length: usize,
    pub kept: usize,
}

impl Half<'_> {
    /// `M_d` and `M_cur`.
    pub fn all(self) -> usize {
        self.drafts * self.length
    }

    pub fn rows(self) -> usize {
        self.drafts * self.kept
    }

    pub fn is_first(self) -> bool {
        self.number == 0
    }

    /// The rows that attention begins with, and those that get keys. `M_qnorm` and `M_pre`.
    pub fn queries(self) -> usize {
        if self.is_first() { self.drafts + 1 } else { self.rows() }
    }

    pub fn keys(self) -> usize {
        if self.is_first() { self.drafts + 1 } else { self.all() }
    }

    /// Whether the rows that stay aren't just the first ones. `compact_mtp2`.
    pub fn is_thinned(self) -> bool {
        self.kept < self.length && self.drafts > 1
    }
}

pub struct Body {
    /// Between them another stream finds the mixes, while the ring brings the rows. `ev_dspark_mhc_start_` and
    /// `ev_dspark_mhc_done_`.
    mixes: [Event; 2],
    /// `d_dspark_mhc_split` and `d_dspark_mhc_arrive`.
    parts: Buffer<f32>,
    arrived: Buffer<u32>,
    /// The packed matrices of each layer.
    pub(super) packs: Vec<Packs>,
    /// What the first matrix on the way back to a row makes, before it is in fp8, and how many blocks have made parts
    /// of it. In the original the bridge to the packed matrices has them.
    pub(super) joined: Buffer<u32>,
    pub(super) joins: Buffer<u32>,
    /// The positions of the guesses that the last layer makes, if it makes fewer. The original keeps them in
    /// `d_dspark_seed_pos`.
    kept_positions: Buffer<i32>,
}

/// Whether TP2/TP3 drafter interior halves (`!is_once && Next::Half`) fuse collective sum + mHC
/// post-update + RMSNorm + FP8 quant via world-aware `ring.sum_and_mix` (`DS41_DSPARK_FUSED_MHC=1`).
fn dspark_fused_mhc_enabled() -> bool {
    !matches!(
        std::env::var("DS41_DSPARK_FUSED_MHC").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

impl Body {
    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>) -> Result<Self> {
        let packs = (0..weights.draft.layers.len()).map(|number| Packs::new(device, on, weights, number));
        let max_groups = weights
            .draft
            .layers
            .first()
            .map(|layer| DraftShard::of(weights.rank, weights.ranks, &layer.attention).map(|s| s.own_groups))
            .transpose()?
            .unwrap_or(2);
        let group_scale = (max_groups / 2).max(1);
        if weights.ranks == 2 {
            eprintln!(
                "TP2_SHARD_DRAFTER rank={} enabled={}",
                weights.rank,
                super::attention::tp2_shard_drafter_enabled(),
            );
        }
        Ok(Self {
            mixes: [device.event("ev_dspark_mhc_start")?, device.event("ev_dspark_mhc_done")?],
            parts: device.zeros("d_dspark_mhc_split", ROWS * PARTS)?,
            arrived: device.zeros("d_dspark_mhc_arrive", ROWS)?,
            packs: packs.collect::<Result<_>>()?,
            joined: device.zeros("d_dspark_joined", 49152 * group_scale)?,
            joins: device.zeros("d_dspark_joins", 64 * group_scale)?,
            kept_positions: device.zeros("d_dspark_kept_pos", ROWS)?,
        })
    }

    /// The positions of a half's guesses. `pos_cur`.
    pub(super) fn positions<'a>(&'a self, batch: &'a Batch, half: Half<'_>) -> &'a Buffer<i32> {
        if half.is_thinned() { &self.kept_positions } else { &batch.positions }
    }

    /// All three layers. They leave the rows for the head in `rows.input`, and the same before their norm in
    /// `results`. `run_dspark_body_eager_p15d`.
    pub fn run<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, shape: Shape) -> Result<()> {
        check!(shape.rows() <= ROWS, "{} guesses at once", shape.rows());
        self.start(on, with, shape)?;
        let weights = with.weights;
        let layers = &weights.draft.layers;
        let mut thinned = false;
        for (number, layer) in layers.iter().enumerate() {
            let next = layers.get(number + 1);
            let kept = if next.is_some() { shape.length() } else { shape.depth };
            let half = Half { number, layer, drafts: shape.drafts, length: shape.length(), kept };
            if half.is_thinned() {
                self.thin(on, with, half)?;
                swap(&mut with.rows.streams, &mut with.rows.next);
                thinned = true;
            }
            self.attention(on, with, half)?;
            turn(with.rows);
            self.forward(on, with, half, next)?;
            turn(with.rows);
        }
        // Whoever comes next finds these where they were, also after a graph that has this in it.
        if thinned {
            swap(&mut with.rows.streams, &mut with.rows.next);
        }
        Ok(())
    }

    /// The four streams of the first rows, and what goes into the first half.
    /// `dspark_dedup_embed_mhc_init_norm_quant_kernel`.
    fn start<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, shape: Shape) -> Result<()> {
        let (On { kernels, stream, .. }, With { weights, rows, batch, .. }, count) = (on, with, shape.once());
        let program = &kernels.draft_body.start_streams;
        let source = weights.embed.source();
        program.start_streams(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_start_streams(shape))?,
            &*source.ids(stream, stream.read(&batch.tokens_once, ..count)?.of()?, 0)?.of()?,
            &*stream.nothing()?,
            &*source.table(stream)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&weights.draft.layers[0].attention_mix.norm, ..)?.of()?,
            &mut *stream.write(&mut rows.streams, ..count * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scale, ..count)?,
            &mut *stream.write(&mut rows.input, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.codes, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?,
            EPSILON,
        )?;
        Ok(())
    }

    /// Puts the rows that the last layer makes side by side: their streams, one over the root mean square of these, and
    /// their positions. `rt_dspark_compact_mtp2_h4_meta_kernel`.
    fn thin<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (On { kernels, stream, .. }, With { rows, batch, .. }) = (on, with);
        let (all, count) = (half.all(), half.rows());
        let program = &kernels.draft_body.rows;
        program.keep_streams(
            stream,
            &*kernels.two([4, count], [256, 1], |shape| program.prepare_keep_streams(shape))?,
            &*stream.read(&rows.streams, ..all * 4 * HIDDEN)?.of()?,
            &*stream.read(&rows.scale, ..all)?,
            &*stream.read(&batch.positions, ..all)?,
            &mut *stream.write(&mut rows.next, ..count * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.weighed, ..count)?,
            &mut *stream.write(&mut self.kept_positions, ..count)?,
            half.length as u32,
            half.kept as u32,
        )?;
        Ok(())
    }

    fn attention<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let world_size = with.weights.ranks;
        let (way, mix) = (way(on, world_size, half.rows())?, &half.layer.attention_mix);
        let beside = half.all() <= DIRECT && world_size > 1;
        if !beside {
            self.mix(on, with.rows, mix, half.queries(), half.is_thinned())?;
        }
        self.attend(on, with, half, way)?;
        if beside {
            self.mix_beside(on, with.rows, mix, half.queries(), half.is_thinned())?;
        }
        self.go_on(
            on,
            with.rows,
            half,
            world_size,
            way,
            beside,
            half.is_first(),
            Next::Half(&half.layer.forward_mix.norm),
        )
    }

    /// The experts of a layer. After those of the last one come the heads.
    fn forward<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, next: Option<&DraftLayer>) -> Result<()> {
        let world_size = with.weights.ranks;
        let (way, mix) = (way(on, world_size, half.rows())?, &half.layer.forward_mix);
        let beside = half.all() <= DIRECT && world_size > 1;
        if !beside {
            self.mix(on, with.rows, mix, half.rows(), false)?;
        }
        self.think(on, with, half, way)?;
        if beside {
            self.mix_beside(on, with.rows, mix, half.rows(), false)?;
        }
        let next = match next {
            Some(next) => Next::Half(&next.attention_mix.norm),
            None => Next::Heads(&with.weights.draft.norm),
        };
        self.go_on(on, with.rows, half, world_size, way, beside, false, next)
    }

    /// The mixes on `side.aux`, while the ring brings the rows. `after_stage_cb`.
    fn mix_beside(&mut self, on: On<'_>, rows: &mut Rows, mix: &Mix, count: usize, is_thinned: bool) -> Result<()> {
        let aux = &on.side.aux;
        on.stream.record(&self.mixes[0])?;
        aux.wait_for(&self.mixes[0])?;
        self.mix(On { stream: aux, ..on }, rows, mix, count, is_thinned)?;
        aux.record(&self.mixes[1])
    }

    /// How the streams and a half's output are mixed. `launch_dspark_mhc_project_sinkhorn`.
    fn mix(&mut self, on: On<'_>, rows: &mut Rows, mix: &Mix, count: usize, is_thinned: bool) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.draft_body.project_streams_wide;
        // `thin` has put the scales of the rows that stay there.
        let scale = stream.read(if is_thinned { &rows.weighed } else { &rows.scale }, ..count)?;
        program.project_streams_wide(
            stream,
            &*kernels.one(24 * 8, 128, |shape| program.prepare_project_streams_wide(shape))?,
            &*stream.read(&rows.streams, ..count * 4 * HIDDEN)?.of()?,
            &*stream.read(&mix.function, ..)?.of()?,
            &*scale,
            &*stream.write(&mut self.parts, ..count * PARTS)?.shared()?,
            &*stream.write(&mut self.arrived, ..1)?.shared()?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.nothing()?,
            &*stream.read(&mix.base, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut rows.next_weighed, ..count * 4)?,
            &mut *stream.write(&mut rows.shares, ..count * 4)?,
            &mut *stream.write(&mut rows.crossed, ..count * 16)?,
        )?;
        if count > 8 {
            let program = &kernels.draft_body.balance_draft_mixes;
            program.balance_draft_mixes(
                stream,
                &*kernels.one(count.div_ceil(8), 128, |shape| program.prepare_balance_draft_mixes(shape))?,
                &*stream.write(&mut self.parts, ..count * PARTS)?.shared()?,
                &*scale,
                &*stream.read(&mix.scale, ..)?,
                &*stream.nothing()?,
                &*stream.read(&mix.base, ..)?,
                &*stream.nothing()?,
                &mut *stream.write(&mut rows.next_weighed, ..count * 4)?,
                &mut *stream.write(&mut rows.shares, ..count * 4)?,
                &mut *stream.write(&mut rows.crossed, ..count * 16)?,
            )?;
        }
        Ok(())
    }

    /// Adds up the half's output over all ranks, adds that to the streams, and makes the next half's input. With
    /// `is_once` the streams have only the rows that differ before the first half.
    #[allow(clippy::too_many_arguments)]
    fn go_on(
        &mut self, on: On<'_>, rows: &mut Rows, half: Half<'_>, world_size: usize, way: Option<Way>, beside: bool,
        is_once: bool, next: Next<'_>,
    ) -> Result<()> {
        // On TP2/TP3 (`world_size in 2..=3`), the 4 interior MTP halves (`!is_once`, `Next::Half`)
        // run world-aware fused PDL `ring.sum_and_mix` (`end_floats_in_10_early` / `end_quarters_in_10_early`)
        // directly on the placed RDMA TX/RX slabs, eliminating 4 `take_sum` launches + 4 `rows.output`
        // HBM round-trips + 4 separate `update_draft_streams` launches per draft step (0-ULP identical).
        if world_size > 1 && world_size != RANKS && !is_once && half.all() <= DIRECT && dspark_fused_mhc_enabled() {
            if let (Some(way), Next::Half(norm)) = (way, next) {
                let (On { stream, ring, .. }, count) = (on, half.rows());
                if beside {
                    stream.wait_for(&self.mixes[1])?;
                }
                let mixing = Mixing {
                    streams: stream.read(&rows.streams, ..count * 4 * HIDDEN)?,
                    shares: stream.read(&rows.shares, ..count * 4)?,
                    crossed: stream.read(&rows.crossed, ..count * 16)?,
                    weighed: stream.read(&rows.next_weighed, ..count * 4)?,
                    norm: stream.read(norm, ..)?,
                    next: stream.write(&mut rows.next, ..count * 4 * HIDDEN)?,
                    scale: stream.write(&mut rows.scale, ..count)?,
                    input: stream.write(&mut rows.input, ..count * HIDDEN)?,
                    codes: stream.write(&mut rows.codes, ..count * HIDDEN)?,
                    scales: stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?,
                    scratch: stream.write(&mut rows.scratch, ..)?,
                };
                return ring.sum_and_mix(stream, Sent::placed(way), mixing);
            }
        }
        // Only TP4 uses the 4-rank `wait_for_draft`/`sum_and_mix_draft` ring kernels.
        // Remaining TP1–TP3 halves (`is_once` or `Next::Heads`) reduce via `Sent::placed(way).sum` + `update_draft_streams`.
        if half.all() > DIRECT || world_size != RANKS {
            return self.go_on_alone(on, rows, half, world_size, way, beside, is_once, next);
        }
        let (On { stream, ring, .. }, count) = (on, half.rows());
        let from = if is_once { half.drafts + 1 } else { count };
        let before = results(rows, count * HIDDEN * size_of::<u16>());
        let way = way.ok_or_else(|| Error::new("the ring's memory has no room for so few guesses"))?;
        ring.wait_for_draft(stream, count * HIDDEN, way)?;
        stream.wait_for(&self.mixes[1])?;
        let (norm, then) = match next {
            Next::Half(norm) => (
                norm,
                Then::Half {
                    once: is_once,
                    next: stream.write(&mut rows.next, ..count * 4 * HIDDEN)?,
                    scale: stream.write(&mut rows.scale, ..count)?,
                    codes: stream.write(&mut rows.codes, ..count * HIDDEN)?,
                    scales: stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?,
                },
            ),
            Next::Heads(norm) => (norm, Then::Heads { before: stream.write(&mut rows.shared, before)?.of()? }),
        };
        let mixing = DraftMixing {
            streams: stream.read(&rows.streams, ..from * 4 * HIDDEN)?,
            shares: stream.read(&rows.shares, ..from * 4)?,
            crossed: stream.read(&rows.crossed, ..from * 16)?,
            weighed: stream.read(&rows.next_weighed, ..from * 4)?,
            norm: stream.read(norm, ..)?,
            input: stream.write(&mut rows.input, ..count * HIDDEN)?,
            then,
            drafts: half.drafts,
            length: half.kept,
        };
        ring.sum_and_mix_draft(stream, way, mixing)
    }

    /// The same for more rows (or TP1–TP3 worlds), with `update_draft_streams` after the world-aware sum.
    /// `launch_dspark_mhc_post_update_norm_quant`.
    #[allow(clippy::too_many_arguments)]
    fn go_on_alone(
        &mut self, on: On<'_>, rows: &mut Rows, half: Half<'_>, world_size: usize, way: Option<Way>, beside: bool,
        is_once: bool, next: Next<'_>,
    ) -> Result<()> {
        let (On { kernels, stream, ring, .. }, count) = (on, half.rows());
        let from = if is_once { half.drafts + 1 } else { count };
        let before = results(rows, count * HIDDEN * size_of::<u16>());
        if world_size > 1 {
            crate::decode_timing::mark(kernels, stream, 0, "draft_body")?;
            let mut output = stream.write(&mut rows.output, ..count * HIDDEN)?;
            match way {
                Some(way) => Sent::placed(way).sum(ring, stream, &mut output, None)?,
                None => ring.sum(stream, &mut output, None)?,
            }
            let phase = if is_once {
                "draft_first_sum"
            } else if matches!(&next, Next::Heads(_)) {
                "draft_last_sum"
            } else {
                "draft_other_sum"
            };
            crate::decode_timing::mark(kernels, stream, 0, phase)?;
        }
        if beside {
            stream.wait_for(&self.mixes[1])?;
        }
        // What only another half needs, and what only the heads do.
        let (norm, there, of_heads) = match next {
            Next::Half(norm) => (norm, count, before.start..before.start),
            Next::Heads(norm) => (norm, 0, before),
        };
        let program = &kernels.draft_body.update_draft_streams;
        program.update_draft_streams(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_update_draft_streams(shape))?,
            &*stream.read(&rows.output, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.streams, ..from * 4 * HIDDEN)?.of()?,
            &*stream.read(&rows.shares, ..from * 4)?,
            &*stream.read(&rows.crossed, ..from * 16)?,
            &*stream.read(&rows.next_weighed, ..from * 4)?,
            &*stream.nothing()?,
            &*stream.read(norm, ..)?.of()?,
            &mut *stream.write(&mut rows.next, ..there * 4 * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scale, ..there)?,
            &mut *stream.write(&mut rows.input, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.codes, ..there * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scales, ..there * HIDDEN / SCALED)?,
            &mut *stream.write(&mut rows.shared, of_heads)?.of()?,
            half.drafts as u32,
            if is_once { half.length as u32 } else { 0 },
            EPSILON,
        )?;
        Ok(())
    }
}

/// What comes after half a layer, with the norm of its rows.
#[derive(Clone, Copy)]
enum Next<'a> {
    Half(&'a Fixed<u16>),
    Heads(&'a Fixed<u16>),
}

/// How the kernel that ends a half sends its rows, if there are few enough. On TP1 there is no ring.
fn way(on: On<'_>, world_size: usize, count: usize) -> Result<Option<Way>> {
    if world_size <= 1 || count > DIRECT { Ok(None) } else { on.ring.way(count * HIDDEN).map(Some) }
}

/// The next half has what this one has made.
fn turn(rows: &mut Rows) {
    swap(&mut rows.streams, &mut rows.next);
    swap(&mut rows.weighed, &mut rows.next_weighed);
}

/// The first bytes of `d_o_local` in `Rows::shared`: what the rank's heads make, and in the end the rows for the heads
/// before their norm.
pub(super) fn results(rows: &Rows, bytes: usize) -> Range<usize> {
    let start = rows.scale.len() * SHARED_RESULTS;
    start..start + bytes
}
