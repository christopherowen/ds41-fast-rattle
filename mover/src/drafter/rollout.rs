//! From the drafter's last layer to tokens. The head gives each guess this rank's quarter of its logits. Then a slot's
//! guesses become tokens one after the other, since a second, small head adds something to the logits that depends on
//! the token before. `draft_dspark_block` of `src/runtime/32_dspark_draft.cuh`, from its line 1000 on, and
//! `draft_dspark_fork_continuation`.
//!
//! In each step a rank sends its best tokens, and a kernel chooses from those of all four. It knows the noise
//! with which the model will choose its token, so it can guess which one that will be. It also gives the second and the
//! third best, from which the planner makes branches. If a slot drafts alone, the two guesses after its first one are
//! made a second time, as if the first one had been the second best token.

use super::batch::{Batch, ROWS, Shape};
use super::body::results;
use crate::check;
use crate::device::{Device, Stream};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::Rows;
use crate::memory::{Buffer, Pinned, Values};
use crate::model::{HIDDEN, RANKS, VOCABULARY};
use crate::passes::draft_head::{DraftHead, SharedG16Policy};
use crate::passes::head::{head_row_offset_for_world, head_rows_for_world};
use crate::weights::Weights;
use ds41_common::Quad;
use ds41_draft_body::{choice::Choice, picks::Found};
use std::ops::Range;

/// The columns of the small head. `D_mk`.
const NARROW: usize = 256;
/// Up to so many guesses the head's matrix is read with four bits, and only its best tokens get the exact logits.
const FEW: usize = 8;
/// The parts of the logits in which blocks look for the best ones. `kDsparkNumCtas`.
const PARTS: usize = 48;
/// How many tokens each rank sends, summing to `<= 16` across all ranks (`asym_rank_k_local`).
const fn listed_for_world(rank: usize, world_size: usize) -> Option<u32> {
    match (world_size, rank) {
        (4, 0) => Some(12),
        (4, 1) => Some(2),
        (4, 2) | (4, 3) => Some(1),
        (3, 0) => Some(12),
        (3, 1) | (3, 2) => Some(2),
        (2, 0) => Some(12),
        (2, 1) => Some(4),
        (1, 0) => Some(12),
        _ => None,
    }
}
/// The words of a `Choice`.
const WORDS: u32 = (size_of::<Choice>() / 4) as u32;
/// When another token than the best one is chosen, for a `top_p` below 1 and for 1: `Top8SwitchConfig`.
const BELOW: [f64; 3] = [1.5, 0.2, 1.3];
const WHOLE: [f64; 3] = [1.1, 0.05, 3.5];
/// How far the drafter's logits are from the model's. `posterior_sigma`.
const SPREAD: f64 = 0.85;

pub struct Rollout {
    head_rows: usize,
    head_offset: usize,
    world_size: usize,
    /// This rank's rows of the small head with eight bits for each number, and what a code of each row is worth.
    /// `d_dspark_mk_i8_w` and `d_dspark_mk_i8_sc`.
    small: Buffer<u64>,
    small_scales: Buffer<f32>,
    /// The head with eight bits, for more than `FEW` guesses. The first such batch makes it.
    head: Option<Buffer<Quad>>,
    /// Top-K shortlisted token IDs per draft row for `DraftHead::SharedG16` (`ROWS * 128`, 64 KiB).
    shortlist: Buffer<i32>,
    /// `d_logits_local`.
    logits: Buffer<f32>,
    /// The best tokens of each part, those of this rank, and those of all ranks. `d_dspark_part_top2`,
    /// `d_dspark_step_pack` and `d_dspark_gather_pack`.
    found: Buffer<Found>,
    own: Buffer<Found>,
    all: Buffer<Found>,
    /// `d_dspark_conf`.
    sure: Buffer<f32>,
    /// The tokens: a row for each step, and then those after the second choice. `d_dspark_top8_out` and
    /// `h_dspark_top8_out`.
    choices: Buffer<Choice>,
    here: Pinned<Choice>,
}

/// One token for each of some drafts.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// How many of them there are. If they are `twins`, they are two for the same slot, which begin differently.
    drafts: usize,
    twins: bool,
    /// The guesses of a slot, and which one it is.
    depth: usize,
    at: usize,
    /// Where the choice of the first draft goes, and that of a twin.
    first: usize,
    twin: usize,
    /// Whether another step comes after it.
    goes_on: bool,
    /// Whether the CPU gets the tokens at once.
    publishes: bool,
}

impl Rollout {
    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>) -> Result<Self> {
        let world_size = weights.ranks;
        let head_rows = head_rows_for_world(weights.rank, world_size)
            .ok_or_else(|| Error::new(format!("invalid drafter rollout (rank={}, ranks={world_size})", weights.rank)))?;
        let head_offset = head_row_offset_for_world(weights.rank, world_size)
            .ok_or_else(|| Error::new(format!("invalid drafter rollout offset (rank={}, ranks={world_size})", weights.rank)))?;
        let mut small = device.unwritten("d_dspark_mk_i8_w", head_rows * NARROW / 8)?;
        let mut small_scales = device.unwritten("d_dspark_mk_i8_sc", head_rows)?;
        let (On { kernels, stream, .. }, program) = (on, &on.kernels.draft_head.weights);
        program.shorten_head(
            stream,
            &*kernels.one(head_rows / 4, 128, |shape| program.prepare_shorten_head(shape))?,
            &*stream.read(&weights.draft.markov_head, ..)?.of()?,
            &mut *stream.write(&mut small, ..)?,
            &mut *stream.write(&mut small_scales, ..)?,
            VOCABULARY as u32,
            head_offset as u32,
            head_rows as u32,
            NARROW as u32,
        )?;
        Ok(Self {
            head_rows,
            head_offset,
            world_size,
            small,
            small_scales,
            head: None,
            shortlist: device.zeros("d_dspark_g16_ids", ROWS * 128)?,
            logits: device.zeros("d_logits_local", ROWS * head_rows)?,
            found: device.zeros("d_dspark_part_top2", 4096)?,
            own: device.zeros("d_dspark_step_pack", 64)?,
            all: device.zeros("d_dspark_gather_pack", 64 * RANKS)?,
            sure: device.zeros("d_dspark_conf", 64)?,
            choices: device.zeros("d_dspark_top8_out", 512)?,
            here: device.pinned("h_dspark_top8_out", 512)?,
        })
    }

    /// Unpacks the head if a batch needs it, which no graph can do. `restore_raw_head`.
    pub fn prepare(&mut self, on: On<'_>, head: &DraftHead, shape: Shape) -> Result<()> {
        let DraftHead::Packed(head) = head else {
            return Ok(());
        };
        if self.head.is_some() || shape.drafts * shape.depth <= FEW {
            return Ok(());
        }
        let (On { kernels, stream, .. }, program) = (on, &on.kernels.draft_body.setup);
        let mut raw = stream.device().unwritten("head.int8", self.head_rows * HIDDEN / size_of::<Quad>())?;
        program.unpack_head(
            stream,
            &*kernels.one(self.head_rows * HIDDEN / 4096, 256, |shape| program.prepare_unpack_head(shape))?,
            &*stream.read(&head.tiles, ..)?.of()?,
            &*stream.read(&head.low, ..)?,
            &*stream.read(&head.seventh, ..)?,
            &*stream.read(&head.patches, ..)?,
            &mut *stream.write(&mut raw, ..)?,
        )?;
        stream.finish()?;
        self.head = Some(raw);
        Ok(())
    }

    /// Everything after the body (with tree twin continuations enabled — TP4 default).
    pub fn run<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, head: &DraftHead, rows: &Rows, batch: &mut Batch, shape: Shape,
    ) -> Result<()> {
        self.run_with_twins(on, weights, head, rows, batch, shape, true)
    }

    /// Everything after the body, optionally omitting unused `shape.after()` twin continuations
    /// (`allow_twins = false`) on linear single-stream decode so steps `at == 1..=2` launch
    /// single-slot `best1_int8` instead of `best2_int8` and halve `gather_small` payloads.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_twins<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, head: &DraftHead, rows: &Rows, batch: &mut Batch, shape: Shape,
        allow_twins: bool,
    ) -> Result<()> {
        let Shape { drafts, depth } = shape;
        let after = shape.after_for(allow_twins);
        self.multiply(on, weights, head, &rows.input, drafts * depth)?;
        for at in 0..depth {
            let twins = 0 < at && at <= after;
            if twins && at == 1 {
                self.start_twin(on, batch)?;
            }
            let step = Step {
                drafts: if twins { 2 } else { drafts },
                twins,
                depth,
                at,
                first: at * drafts,
                twin: depth + at.saturating_sub(1),
                goes_on: at + 1 < depth,
                publishes: shape.is_mailed(),
            };
            self.step(on, weights, rows, batch, step)?;
        }
        Ok(())
    }

    /// Guesses again what comes after place `before` of the last batch, which had one slot, if that is the token
    /// `batch` begins with now. It makes `wanted` guesses. `draft_dspark_fork_continuation`.
    pub fn follow<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, rows: &Rows, batch: &mut Batch, depth: usize, before: usize,
        wanted: usize,
    ) -> Result<()> {
        check!(0 < wanted && before + 1 + wanted <= depth, "{wanted} guesses after place {before} of {depth}");
        for more in 0..wanted {
            let step = Step {
                drafts: 1,
                twins: false,
                depth,
                at: before + 1 + more,
                first: more,
                twin: 0,
                goes_on: more + 1 < wanted,
                publishes: false,
            };
            self.step(on, weights, rows, batch, step)?;
        }
        Ok(())
    }

    /// Copies what `run` or `follow` has chosen to the host.
    pub fn fetch(&mut self, stream: &Stream, count: usize) -> Result<()> {
        stream.get(&mut self.here, 0, &self.choices, ..count)
    }

    /// The same there. The stream has to have finished.
    pub fn read(&self, count: usize) -> Result<Values<'_, Choice>> {
        self.here.values(..count)
    }

    /// The logits of all guesses:
    /// - `DraftHead::SharedG16`: Tensor Core `scan_draft_*` over `weights.packed_head.coarse` ->
    ///   `choose_likely` (top 128/96/64) -> `refine_bf16_few` directly over `weights.head` BF16
    ///   (PDL-chained, zero duplicate Draft5/SevenBits allocation, works for all TP1–TP4 shards).
    /// - `DraftHead::Packed`: legacy `Draft5` + `SevenBits` / unpacked int8 path (TP4 default).
    fn multiply<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, head: &DraftHead, input: &Buffer<u16>, count: usize,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        check!(0 < count && count <= ROWS, "the logits of {count} guesses");
        let head_rows = self.head_rows;
        let logits = ..count * head_rows;
        if let DraftHead::SharedG16(_) = head {
            check!(count <= 64, "SharedG16 draft head supports up to 64 rows, got {count}");
            let x_u128 = stream.read(input, ..count * HIDDEN)?.of::<u128>()?;
            let codes = stream.read(&weights.packed_head.coarse, ..)?.of::<u128>()?;
            macro_rules! scan_g16 {
                ($($limit:literal $name:ident $prepare:ident $bytes:literal)*) => {
                    match count {
                        $(..=$limit => {
                            let program = &kernels.head.$name;
                            program.$name(
                                stream,
                                &*kernels.one_sharing(48, 512, $bytes, |shape| program.$prepare(shape))?,
                                &*x_u128,
                                &*codes,
                                &mut *stream.write(&mut self.logits, logits)?,
                                count as u32,
                            )?;
                        })*
                        _ => unreachable!(),
                    }
                };
            }
            scan_g16! {
                8  scan_draft_8  prepare_scan_draft_8  81920
                16 scan_draft_16 prepare_scan_draft_16 81920
                32 scan_draft_32 prepare_scan_draft_32 65536
                48 scan_draft_48 prepare_scan_draft_48 98304
                64 scan_draft_64 prepare_scan_draft_64 65536
            }
            drop(codes);
            let most = SharedG16Policy::refine_cap(count);
            let select = &kernels.head.choose_likely;
            select.choose_likely(
                stream,
                &*kernels.one(count, 512, |shape| select.prepare_choose_likely(shape))?,
                &*stream.read(&self.logits, logits)?,
                &mut *stream.write(&mut self.shortlist, ..count * most)?,
                most as u32,
                count as u32,
            )?;
            let refine = &kernels.head.refine_bf16_few;
            refine.refine_bf16_few(
                stream,
                &*kernels.two([most.div_ceil(4), count], [32, 4], |shape| refine.prepare_refine_bf16_few(shape))?,
                &*x_u128,
                &*stream.read(&weights.head, ..)?.of::<u128>()?,
                &*stream.read(&self.shortlist, ..count * most)?,
                &mut *stream.write(&mut self.logits, logits)?,
                most as u32,
                count as u32,
                head_rows as u32,
            )?;
            return Ok(());
        }
        let DraftHead::Packed(head) = head else { unreachable!() };
        let x = stream.read(input, ..count * HIDDEN)?.of()?;
        let n = head_rows as u32;
        macro_rules! few {
            ($($name:ident $prepare:ident $rows:literal)*) => {
                match count {
                    $($rows => {
                        let program = &kernels.draft_head.$name;
                        program.$name(
                            stream,
                            &*kernels.two([head_rows / 4, 1], [32, 4], |shape| program.$prepare(shape))?,
                            &*x,
                            &*stream.read(&head.coarse, ..)?.of()?,
                            &*stream.read(&head.scales, ..)?,
                            &mut *stream.write(&mut self.logits, logits)?,
                            n,
                        )?
                    })*
                    _ => return Err(Error::new(format!("{count} guesses aren't few"))),
                }
            };
        }
        if count <= FEW {
            few! {
                draft_rows1 prepare_draft_rows1 1
                draft_rows2 prepare_draft_rows2 2
                draft_rows3 prepare_draft_rows3 3
                draft_rows4 prepare_draft_rows4 4
                draft_rows5 prepare_draft_rows5 5
                draft_rows6 prepare_draft_rows6 6
                draft_rows7 prepare_draft_rows7 7
                draft_rows8 prepare_draft_rows8 8
            }
            let program = &kernels.draft_head.heads;
            // A block takes 256 of the tokens.
            let blocks = [head_rows.div_ceil(256), count];
            program.refine_best(
                stream,
                &*kernels.two(blocks, [32, 4], |shape| program.prepare_refine_best(shape))?,
                &*x,
                &*stream.read(&head.tiles, ..)?.of()?,
                &*stream.read(&head.low, ..)?,
                &*stream.read(&head.seventh, ..)?,
                &*stream.read(&head.patches, ..)?,
                &*stream.read(&head.scales, ..)?,
                &mut *stream.write(&mut self.logits, logits)?,
                count as u32,
                n,
            )?;
            return Ok(());
        }
        let raw = self.head.as_ref().ok_or_else(|| Error::new("nobody has unpacked the head"))?;
        macro_rules! many {
            ($($name:ident $prepare:ident [$wide:literal, $high:literal] of $threads:literal, $rows:pat)*) => {
                match count {
                    $($rows => {
                        let program = &kernels.draft_head.$name;
                        let blocks = [head_rows.div_ceil($wide), count.div_ceil($high)];
                        program.$name(
                            stream,
                            &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                            &*x,
                            &*stream.read(raw, ..)?.of()?,
                            &*stream.nothing()?,
                            &*stream.read(&head.scales, ..)?,
                            &mut *stream.write(&mut self.logits, logits)?,
                            &*stream.nothing()?,
                            &*stream.nothing()?,
                            &*stream.nothing()?,
                            count as u32,
                            n,
                        )?
                    })*
                }
            };
        }
        many! {
            int8_tiles16 prepare_int8_tiles16 [64, 16] of 256, 0..=16
            int8_tiles32 prepare_int8_tiles32 [64, 32] of 256, 17..=32
            int8_tiles48 prepare_int8_tiles48 [64, 48] of 384, 33..=48
            int8_tiles64 prepare_int8_tiles64 [64, 64] of 256, 49..=64
            int8_tiles80 prepare_int8_tiles80 [32, 80] of 320, 65..=80
            int8_tiles96 prepare_int8_tiles96 [64, 96] of 384, 81..=96
            int8_tiles112 prepare_int8_tiles112 [64, 112] of 448, 97..=112
            int8_tiles128 prepare_int8_tiles128 [64, 128] of 256, _
        }
        Ok(())
    }

    /// A second draft for the only slot, which begins with the second best token. `rt_dspark_seed_y_kernel`.
    fn start_twin(&self, on: On<'_>, batch: &mut Batch) -> Result<()> {
        let (On { kernels, stream, .. }, program) = (on, &on.kernels.draft_body.logits);
        program.start_second(
            stream,
            &*kernels.one(1, 1, |shape| program.prepare_start_second(shape))?,
            &*stream.read(&self.choices, ..1)?.of()?,
            &mut *stream.write(&mut batch.last_tokens, ..2)?,
            &mut *stream.write(&mut batch.seeds, ..2)?,
            &mut *stream.write(&mut batch.steps, ..2)?,
            &mut *stream.write(&mut batch.temperatures, ..2)?,
            &mut *stream.write(&mut batch.most_likely, ..2)?,
        )?;
        Ok(())
    }

    fn step<E>(&mut self, on: On<'_>, weights: &Weights<E>, rows: &Rows, batch: &mut Batch, step: Step) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let Step { drafts, twins, depth, at, .. } = step;
        let (n, its) = (drafts as u32, &weights.draft);
        let (head_rows, head_offset, world_size) = (self.head_rows, self.head_offset, self.world_size);
        // The slots have their guesses one after the other. Twins read the same ones.
        let slots = if twins { 1 } else { drafts };
        let guesses = slots * depth;

        // How sure the drafter is. `rt_dspark_confidence_step_kernel`.
        let program = &kernels.draft_body.logits;
        program.confidence(
            stream,
            &*kernels.one(drafts, 256, |shape| program.prepare_confidence(shape))?,
            &*stream.read(&rows.shared, results(rows, guesses * HIDDEN * size_of::<u16>()))?.of()?,
            &*stream.read(&batch.last_tokens, ..drafts)?,
            &*stream.nothing()?,
            &*stream.read(&its.markov_embed, ..)?,
            &*stream.nothing()?,
            &*stream.read(&its.confidence, ..)?,
            &mut *stream.write(&mut self.sure, ..drafts)?,
            if twins { 0 } else { depth as u32 },
            at as u32,
            NARROW as u32,
        )?;

        // The best tokens of each part, and then those of the rank. `launch_dspark_markov_asym_p17f_part` and
        // `launch_dspark_asym_lse_final_pack_p17f`.
        let listed = listed_for_world(weights.rank, world_size)
            .ok_or_else(|| Error::new(format!("invalid drafter listed count for rank={} world={world_size}", weights.rank)))?;
        macro_rules! best {
            ($name:ident, $prepare:ident, $most:literal, $threads:literal) => {{
                let program = &kernels.draft_body.$name;
                let blocks = [PARTS, drafts.div_ceil($most)];
                program.$name(
                    stream,
                    &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&self.logits, ..guesses * head_rows)?,
                    &*stream.read(&batch.last_tokens, ..drafts)?,
                    &*stream.read(&its.markov_embed, ..)?.of()?,
                    &*stream.read(&its.markov_head, ..)?.of()?,
                    &*stream.read(&self.small, ..)?,
                    &*stream.read(&self.small_scales, ..)?,
                    &*stream.read(&batch.temperatures, ..drafts)?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &mut *stream.write(&mut self.found, ..drafts * PARTS)?,
                    &mut *stream.nothing_mut()?,
                    1.0,
                    1.0,
                    n,
                    depth as u32,
                    at as u32,
                    if twins { 0 } else { depth as u32 },
                    at as u32,
                    head_rows as u32,
                    head_offset as u32,
                    PARTS as u32,
                    listed,
                    listed,
                    0,
                )?
            }};
        }
        match drafts {
            1 => best!(best1_int8, prepare_best1_int8, 1, 1024),
            2 if twins => best!(best2_int8, prepare_best2_int8, 2, 1024),
            ..=4 => best!(best4_int8, prepare_best4_int8, 4, 1024),
            5..=8 => best!(best8_int8, prepare_best8_int8, 8, 768),
            _ => best!(best16_int8, prepare_best16_int8, 16, 512),
        }
        macro_rules! join {
            ($name:ident, $prepare:ident) => {{
                let program = &kernels.draft_body.$name;
                program.$name(
                    stream,
                    &*kernels.one(drafts, 256, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.found, ..drafts * PARTS)?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &mut *stream.write(&mut self.own, ..drafts)?,
                    n,
                    PARTS as u32,
                    0,
                    0,
                    listed,
                    listed,
                    0,
                )?
            }};
        }
        match listed {
            ..=4 => join!(join_4, prepare_join_4),
            _ => join!(join_12, prepare_join_12),
        }
        if world_size == 1 {
            let own = stream.read(&self.own, ..drafts)?;
            stream.copy(stream.write(&mut self.all, ..drafts)?, own)?;
        } else {
            let own = stream.read(&self.own, ..drafts)?.of()?;
            ring.gather_small(stream, &own, &mut stream.write(&mut self.all, ..drafts * world_size)?.of()?)?;
        }

        // The choice. `dspark_reduce_asym_top16_lse_pack_p17f_kernel`.
        let program = &kernels.draft_body.choice;
        let alone = slots == 1 && step.publishes;
        let end = if twins { step.twin + 1 } else { step.first + drafts };
        program.choose_drafts(
            stream,
            &*kernels.one(drafts, 32, |shape| program.prepare_choose_drafts(shape))?,
            &*stream.read(&self.all, ..drafts * world_size)?,
            &*stream.read(&batch.seeds, ..drafts)?,
            &*stream.read(&batch.steps, ..drafts)?,
            &*stream.read(&batch.temperatures, ..drafts)?,
            &*stream.read(&batch.most_likely, ..drafts)?,
            &*stream.read(&self.sure, ..drafts)?,
            &mut *stream.write(&mut self.choices, ..end)?,
            &mut *stream.write(&mut batch.last_tokens, ..if step.goes_on { drafts } else { 0 })?,
            &*batch.mail.shared(if alone { 0..batch.mail.len() } else { 0..0 })?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            BELOW[0],
            BELOW[1],
            BELOW[2],
            WHOLE[0],
            WHOLE[1],
            WHOLE[2],
            SPREAD,
            true,
            true,
            false,
            false,
            world_size as u32,
            n,
            at as u32,
            step.first as u32,
            0,
            if twins { step.twin as i32 } else { -1 },
        )?;
        if step.publishes && slots > 1 {
            self.publish(on, batch, step)?;
        }
        Ok(())
    }

    /// Lets the CPU see the tokens of a step. `rt_dspark_publish_step_toks_host_kernel`.
    fn publish(&self, on: On<'_>, batch: &Batch, step: Step) -> Result<()> {
        let (On { kernels, stream, .. }, program) = (on, &on.kernels.head.taps);
        let [tokens, seconds, thirds, steps] = batch.parts_of_mail();
        let choices: Range<usize> = 0..step.first + step.drafts;
        program.publish_tokens(
            stream,
            &*kernels.one(1, 32, |shape| program.prepare_publish_tokens(shape))?,
            &*stream.read(&self.choices, choices)?.of()?,
            &*batch.mail.read(tokens)?,
            &*batch.mail.read(seconds)?,
            &*batch.mail.read(thirds)?,
            &*batch.mail.read(steps)?,
            WORDS,
            0,
            step.first as u32,
            step.drafts as u32,
            step.at as u32,
        )?;
        Ok(())
    }
}
