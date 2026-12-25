//! The experts for rows that the ranks share. Each rank picks those of its own rows, and packs them with the rows. All
//! ranks get all of that, and each does its quarter of the inner numbers for all rows. The sums go back to the rank
//! that has the row: `long/bands.rs`.

use super::{CHOSEN, EARLY_NORMED, Experts, Form, Halves, PACKED, Rows, TILES};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::plan::{TOGETHER, TRIMS};
use crate::layers::shared::{Places, each};
use crate::long::Long;
use crate::long::experts::{FED, TASKS};
use crate::long::plan::{Bands, Batch};
use crate::memory::Buffer;
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS, SCALED};
use crate::weights::{self, Weights};
use ds41_prefill::routes::Work;
use std::ops::Range;

/// Up to so many rows in blocks, the second step is that for few rows. `env_prefill_moe_p13c_max_m`.
const WHOLE: usize = 768;
/// Up to so many rows, experts with up to `FEW` of them have a kernel of their own. `use_p16h_hybrid_a4`.
const HYBRID: usize = 2560;
/// From so many rows on, the GPU copies the tiles of the first step by itself. `kW1W3P24dMinMAuto`.
const COPIED: usize = 4096;
/// Where the blocks of the kernel for the experts with few rows count. `d_moe_work_ctr + 28`.
const COUNTED: usize = 28;
/// Columns of a task of the first step, and how many such parts there are.
const PARTS: usize = INNER / 192;
/// The most rows of a task. An expert's last rows are a task of 32 or 64 if that is enough.
const TASK: usize = 96;
/// The tasks of 32 rows, and those of 64, are at the end of the list. Before each of these is one word that counts
/// them. `tail_stride`.
const TAIL: usize = EXPERTS * PARTS + 1;

impl Experts {
    /// Reads the input of this rank's rows, and leaves the sums for them in `rows.made`. `Places` says where they are.
    /// `run_moe_sublayer` with `sp_active`.
    pub fn run_shared(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, images: Option<&Buffer<u8>>, rows: &mut Rows,
        long: &mut Long, at: &Places,
    ) -> Result<()> {
        let On { stream, side, ring, .. } = on;
        let (layer, rank, count) = (&weights.layers[half.layer], weights.rank, half.kept());
        let (forward, packed) = (&layer.forward, packed(&half, rank, at));
        if norms_later(&half, at) {
            self.score_and_norm(on, layer, half.form, at, packed.clone(), rows)?;
        } else {
            self.score(on, forward, at.input.clone(), rows)?;
        }
        let (by_turns, first) = (half.form == Form::Fourths, half.own(rank, half.first).start);
        let marks = if by_turns { (first * RANKS + rank, RANKS) } else { (first, 1) };
        let images = images.filter(|_| forward.image_bias.is_some()).map(|images| (images, marks.0, marks.1));
        self.pick(on, forward, at.input.clone(), images, Some((&mut rows.shared, packed)))?;
        let all = ..RANKS * each(&half) * PACKED;
        ring.gather(stream, &mut stream.write(&mut rows.shared, all)?)?;
        stream.record(&long.gathered)?;
        side.comm.wait_for(&long.gathered)?;
        self.unpack(on, &half, rank, rows, long)?;

        if half.form == Form::Blocks && count <= WHOLE {
            self.list(on, count, 0, rows)?;
            self.one_by_one(on, forward, count, None, false, rows)?;
            let (own, all) = (each(&half) * HIDDEN, RANKS * each(&half) * HIDDEN);
            if count * HIDDEN < all {
                stream.fill(&mut rows.output, count * HIDDEN..all, 0)?;
            }
            let sums = stream.read(&rows.output, ..all)?;
            return ring.sum_to_owners(stream, &sums, &mut stream.write(&mut rows.made, ..own)?);
        }
        self.list(on, count, 128, rows)?;
        self.gate_shared(on, &forward.shared, count, rows)?;
        // Kernels that only prompts have run for the upper layers of a prompt that is alone, and for few rows.
        let sized = half.layer >= TRIMS && (half.alone || count <= TOGETHER / 2);
        match count {
            ..=HYBRID if sized => self.first_by_task(on, &forward.experts, count, rows)?,
            ..=HYBRID => self.first_by_size(on, &forward.experts, count, COUNTED, rows)?,
            ..COPIED => {
                let most = (count * CHOSEN).div_ceil(128) + EXPERTS;
                self.first_in_tiles(on, &forward.experts, count, most, false, rows)?;
            }
            _ => {
                // So many tasks if each expert has some that aren't full.
                let blocks = ((count * CHOSEN).div_ceil(TASK) + EXPERTS) * PARTS;
                self.list_tasks(on, blocks.min(TASKS), None)?;
                if count < FED {
                    self.first_96(on, &forward.experts, count, blocks.min(TASKS), rows)?;
                } else {
                    self.first_fed(on, &forward.experts, count, blocks.min(TASKS), rows)?;
                }
            }
        }
        let (bands, first) = match by_turns {
            true => (Bands::of_turns(half.first..half.end), Some(half.first)),
            false => (Bands::of(&Batch::one(count, rank)?), None),
        };
        long.down_one(on, &mut self.pairs, rows, layer, count, &bands, first)
    }

    /// Norms the input, makes its codes, and finds how well each expert fits. The codes of blocks also go to
    /// `rows.codes`. `rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, true>`.
    fn score_and_norm(
        &mut self, on: On<'_>, layer: &weights::Layer, form: Form, at: &Places, packed: Range<usize>, rows: &mut Rows,
    ) -> Result<()> {
        let (On { kernels, stream, .. }, count) = (on, at.input.len());
        let only = |range: &Range<usize>| if form == Form::Fourths { 0..0 } else { range.clone() };
        let program = &kernels.attention.project_scores_of_norm;
        program.project_scores_of_norm(
            stream,
            &*kernels.two([EXPERTS / 128, count.div_ceil(64)], [256, 1], |shape| {
                program.prepare_project_scores_of_norm(shape)
            })?,
            &*stream.read(&rows.input, at.input.start * HIDDEN..at.input.end * HIDDEN)?.of()?,
            &*stream.read(&layer.forward.gate, ..)?.of()?,
            &mut *stream.write(&mut self.pairs.scores, ..count * EXPERTS)?.of()?,
            &*stream.read(&layer.forward_mix.norm, ..)?.of()?,
            &*stream.read(&rows.scale, at.input.clone())?,
            &mut *stream.write(&mut rows.codes, only(&at.codes))?.of()?,
            &mut *stream.write(&mut rows.scales, only(&at.scales))?,
            &mut *stream.write(&mut rows.shared, packed)?.of()?,
            PACKED as u32,
        )?;
        Ok(())
    }

    /// Puts what all ranks have sent where the kernels want it. `rt_sp_unpack_moe_ag_kernel` and
    /// `rt_cyclic4_unpack_moe_ag_kernel`.
    fn unpack(&mut self, on: On<'_>, half: &Halves, rank: usize, rows: &mut Rows, long: &Long) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (count, each, words) = (half.kept(), each(half), PACKED / 16);
        if half.form == Form::Fourths {
            let program = &kernels.prefill.cyclic;
            program.unpack_routed(
                stream,
                &*kernels.one(count, 256, |shape| program.prepare_unpack_routed(shape))?,
                &*stream.read(&rows.shared, ..RANKS * each * PACKED)?.of()?,
                &mut *stream.write(&mut rows.codes, ..count * HIDDEN)?.of()?,
                &mut *stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                &mut *stream.write(&mut self.pairs.ids, ..count * CHOSEN)?,
                &mut *stream.write(&mut self.pairs.shares, ..count * CHOSEN)?.of()?,
                &*long.broken()?,
                half.first as u32,
                count as u32,
                each as u32,
            )?;
            return Ok(());
        }
        let program = &kernels.streams.rows;
        program.unpack_activations(
            stream,
            &*kernels.one((count * words).div_ceil(256), 256, |shape| program.prepare_unpack_activations(shape))?,
            &*stream.read(&rows.shared, ..count * PACKED)?.of()?,
            &mut *stream.write(&mut rows.codes, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &mut *stream.write(&mut self.pairs.ids, ..count * CHOSEN)?,
            &mut *stream.write(&mut self.pairs.shares, ..count * CHOSEN)?.of()?,
            &*long.broken()?,
            count as u32,
            words as u32,
            each as u32,
            rank as u32,
        )?;
        Ok(())
    }

    /// Lists the tasks of the first step, `most` or fewer. With `few`, the experts with up to `FEW` rows get a list of
    /// their own, and what is left of the others after tasks of 96 rows gets two, behind that of these: for up to
    /// `few` rows, and for up to 64. `rt_p24d_build_work_96_kernel`.
    fn list_tasks(&mut self, on: On<'_>, most: usize, few: Option<i32>) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.prefill.lists;
        let (sized, only) = (few.is_some(), |len: usize| if few.is_some() { 0..len } else { 0..0 });
        program.list_tiles_of_96(
            stream,
            &*kernels.one(1, 384, |shape| program.prepare_list_tiles_of_96(shape))?,
            &*stream.read(&self.pairs.starts, ..)?,
            &*stream.read(&self.pairs.actives, ..)?,
            &mut *stream.write(&mut self.pairs.tasks, ..2 * most)?.of::<Work>()?,
            &mut *stream.write(&mut self.pairs.count, ..)?,
            &mut *stream.write(&mut self.sparse, only(EXPERTS))?,
            &mut *stream.write(&mut self.sparses, only(1))?,
            &mut *match few {
                Some(_) => stream.write(&mut self.pairs.next, COUNTED..COUNTED + 1)?,
                None => stream.nothing_mut()?,
            },
            PARTS as u32,
            false,
            sized,
            few.unwrap_or(-1),
            1,
            !sized,
        )?;
        Ok(())
    }

    /// The first step for tasks of three sizes, and for the experts with only a few rows as in `first`.
    fn first_by_task(&mut self, on: On<'_>, experts: &weights::Experts, count: usize, rows: &Rows) -> Result<()> {
        const CUT: usize = 32;
        self.list_tasks(on, TASKS, Some(CUT as i32))?;
        self.first(on, experts, count, Some(COUNTED), rows)?;
        // Each task has at least so many rows of its own. `ced_grid_blocks` and `sized_main_blocks`.
        let blocks = |least: usize| count * CHOSEN / least * PARTS;
        self.first_32(on, experts, count, blocks(super::FEW + 1).min(TAIL - 1), rows)?;
        self.first_64(on, experts, count, blocks(CUT + 1).min(TAIL - 1), rows)?;
        let most = ((count * CHOSEN).div_ceil(TASK) + EXPERTS) * PARTS;
        self.first_96(on, experts, count, blocks(64 + 1).min(most), rows)
    }
}

/// The first step for a list of tasks. The list only gets as long as its kernel has said, so there are as many blocks
/// as could be needed. `rt_prefill_moe_w1w3_p24d_384t_kernel`, and `rt_prefill_moe_w1w3_p24d_ws_kernel` for `first_fed`.
macro_rules! first_of_tasks {
    ($(
        $function:ident: $name:ident $prepare:ident, $threads:literal, $bytes:literal, $list:expr $(, $more:expr)?;
    )*) => {
        impl Experts {
            $(fn $function(
                &mut self, on: On<'_>, experts: &weights::Experts, count: usize, blocks: usize, rows: &Rows,
            ) -> Result<()> {
                let (On { kernels, stream, .. }, program) = (on, &on.kernels.prefill.$name);
                let pairs = count * CHOSEN;
                let (tasks, counted) = match $list {
                    0 => (0..2 * TASKS, stream.read(&self.pairs.count, ..)?),
                    nth => {
                        let start = TASKS - nth * TAIL;
                        (2 * (start + 1)..2 * (start + TAIL), stream.read(&self.pairs.tasks, 2 * start..2 * start + 1)?)
                    }
                };
                program.$name(
                    stream,
                    &*kernels.one_sharing(blocks, $threads, $bytes, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    [u32::MAX; 3],
                    (HIDDEN / 16) as u32,
                    &*stream.read(&self.pairs.rows, ..pairs)?,
                    &*stream.read(&self.pairs.weights, ..pairs)?.of()?,
                    &*stream.read(&self.pairs.starts, ..)?.of()?,
                    &*stream.read(&self.pairs.active, ..)?,
                    &*stream.tiles(&experts.w1.tiles, ..)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.tiles(&experts.w3.tiles, ..)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    false,
                    &mut *stream.write(&mut self.pairs.codes, ..pairs * INNER)?.of()?,
                    &mut *stream.write(&mut self.pairs.scales, ..pairs * INNER / SCALED)?,
                    INNER as u32,
                    &*stream.read(&self.pairs.tasks, tasks)?.of()?,
                    &*counted,
                    $($more,)?
                )?;
                Ok(())
            })*
        }
    };
}

first_of_tasks! {
    first_32: up_32 prepare_up_32, 384, 61440, 1;
    first_64: up_64 prepare_up_64, 384, 70528, 2;
    first_96: up_96 prepare_up_96, 384, 79616, 0;
    first_fed: up_team prepare_up_team, 512, 90368, 0, false;
}

/// Where this rank packs its rows in `Rows::shared`, for the other ranks.
pub fn packed(half: &Halves, rank: usize, at: &Places) -> Range<usize> {
    let start = rank * each(half);
    start * PACKED..(start + at.input.len()) * PACKED
}

/// Whether the kernel that finds the scores norms the input. If not, the one before has done it. `launch_ffn_mhc_p21b`.
pub fn norms_later(half: &Halves, at: &Places) -> bool {
    at.input.len() > EARLY_NORMED && (half.form == Form::Fourths || half.kept() >= COPIED)
}

const _: () = assert!(TILES == 4096 && 2 * TAIL < TASKS);
