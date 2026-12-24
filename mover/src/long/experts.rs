//! Six experts for each row. A rank picks those of its own rows and packs them with the rows, and all ranks get all
//! packets. Then the pairs of rows and experts are sorted by the expert, those of both batches together, and the first
//! two matrices run over them.

use super::mixes::of;
use super::{Batch, Long, PACKET};
use crate::check;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Rows;
use crate::memory::Buffer;
use crate::model::{EXPERTS, HIDDEN, INNER, SCALED};
use crate::weights::Layer;

/// How many experts a row has. `kTopK`.
pub const PICKED: usize = 6;
/// The most tiles of an expert's rows in a list, and the most tasks for the first product. `p16a_work_cap_`.
pub const TILES: usize = 4096;
pub const TASKS: usize = 24576;
/// The parts in which pairs are counted, each by a block.
const PARTS: usize = 48;
const COUNTS: usize = PARTS * EXPERTS;
/// Where a packet has the experts and what they count for, in words.
const IDS: usize = (HIDDEN + HIDDEN / SCALED) / 4;
const COUNT_FOR: usize = IDS + PICKED;
/// The processors of the GPU. Kernels that take their work from a list have a block for each.
pub const PROCESSORS: usize = 48;
/// From so many rows on, some threads of a block only load tiles for the others. `kW1W3P24dWsMinMAuto`.
pub const FED: usize = 12000;
/// From so many rows on, there is enough to do for each expert to have the next tiles on their way meanwhile.
const PIPED: usize = 14336;
/// Up to so many rows, a turn is for 64 columns, and else for 256. `kPrefillMoeP13cMaxM`.
const TURNING: usize = 2560;
/// Rows of an expert and columns of a product that a task has.
const TASK: [usize; 2] = [96, 192];

/// The pairs of rows and experts of a pass, sorted, and what the experts make of them. The names are those of
/// ds41-fast.
pub struct Pairs {
    /// How well each expert fits to each row. `d_router_raw`.
    pub scores: Buffer<f32>,
    /// The picked ones of each row, and what each counts for. `d_router_eids` and `d_router_rw`.
    pub ids: Buffer<u32>,
    pub shares: Buffer<f32>,
    /// The row of each pair, sorted by the expert, what the pair counts for, and which of the row's six it is.
    /// `d_expert_rows`, `d_pair_rw` and `d_pair_slot`.
    pub rows: Buffer<u32>,
    pub weights: Buffer<u32>,
    pub slots: Buffer<u8>,
    /// Where the pairs of each expert with rows start, and where those of them that are of the second batch do.
    /// `d_expert_offs` and `d_expert_mid`.
    pub starts: Buffer<u32>,
    pub middles: Buffer<u32>,
    /// These experts, and how many they are. `d_active_exp` and `d_num_active`.
    pub active: Buffer<u32>,
    pub actives: Buffer<u32>,
    /// Tiles of up to 128 pairs of an expert: which one, the first pair, and how many tiles there are.
    /// `d_moe_tile_ei`, `d_moe_tile_moff` and `d_moe_num_tiles`.
    pub tile_expert: Buffer<u32>,
    pub tile_first: Buffer<u32>,
    pub tiles: Buffer<u32>,
    /// The next tile of each band that no block has taken yet, and whose turn it is to add to a row. `d_moe_work_ctr`
    /// and `d_moe_ticket`.
    pub next: Buffer<u32>,
    pub turns: Buffer<u32>,
    /// The tasks of the first product, two words for each, and how many there are. The next one that nobody has taken
    /// is in the last two words. `d_p16a_work_items` and `d_p16a_num_work`.
    pub tasks: Buffer<u32>,
    pub count: Buffer<u32>,
    /// The inner numbers of each pair in fp8, and those of what all rows go through. `d_moe_act_fp8`, `d_moe_act_sc`,
    /// `d_shared_act_fp8` and `d_shared_act_sc`.
    pub codes: Buffer<u8>,
    pub scales: Buffer<u8>,
    pub shared_codes: Buffer<u8>,
    pub shared_scales: Buffer<u8>,
}

impl Pairs {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        Self::at_width(device, most, INNER)
    }

    pub(crate) fn at_width(device: &Device, most: usize, inner: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        let pairs = most * PICKED;
        // The shared buffers have room for the whole product across all ranks.
        let shared = 4 * INNER;
        Ok(Self {
            scores: device.zeros("d_router_raw", most * EXPERTS)?,
            ids: device.zeros("d_router_eids", pairs)?,
            shares: device.zeros("d_router_rw", pairs)?,
            rows: device.zeros("d_expert_rows", pairs)?,
            weights: device.zeros("d_pair_rw", pairs)?,
            slots: device.zeros("d_pair_slot", pairs)?,
            starts: device.zeros("d_expert_offs", EXPERTS + 1)?,
            middles: device.zeros("d_expert_mid", EXPERTS + 1)?,
            active: device.zeros("d_active_exp", EXPERTS)?,
            actives: device.zeros("d_num_active", 1)?,
            tile_expert: device.zeros("d_moe_tile_ei", TILES)?,
            tile_first: device.zeros("d_moe_tile_moff", TILES)?,
            tiles: device.zeros("d_moe_num_tiles", 1)?,
            next: device.zeros("d_moe_work_ctr", 64)?,
            turns: device.zeros("d_moe_ticket", (most * HIDDEN / 256).max(most.min(TURNING) * HIDDEN / 64))?,
            tasks: device.zeros("d_p16a_work_items", 2 * TASKS)?,
            count: device.zeros("d_p16a_num_work", 1)?,
            codes: device.zeros("d_moe_act_fp8", pairs * inner)?,
            scales: device.zeros("d_moe_act_sc", pairs * inner / SCALED)?,
            shared_codes: device.zeros("d_shared_act_fp8", most * shared)?,
            shared_scales: device.zeros("d_shared_act_sc", most * shared / SCALED)?,
        })
    }
}

impl Long {
    /// Picks the experts of this rank's rows, and sends the packets of these on their way. `run_mb_router_and_pack`.
    pub fn pick(
        &mut self, on: On<'_>, rows: &mut Rows, pairs: &mut Pairs, layer: &Layer, batch: &Batch,
    ) -> Result<()> {
        let On { kernels, stream, side, ring } = on;
        let (own, m, which) = (&batch.own, batch.own.len(), batch.which);
        let packets = &mut self.packets[which];
        let packed = batch.at() * PACKET..(batch.at() + m) * PACKET;
        let program = &kernels.attention.project_scores_of_norm;
        program.project_scores_of_norm(
            stream,
            &*kernels.two([EXPERTS / 128, m.div_ceil(64)], [256, 1], |shape| {
                program.prepare_project_scores_of_norm(shape)
            })?,
            &*stream.read(&rows.input, of(own, HIDDEN))?.of()?,
            &*stream.read(&layer.forward.gate, ..)?.of()?,
            &mut *stream.write(&mut pairs.scores, ..m * EXPERTS)?.of()?,
            &*stream.read(&layer.forward_mix.norm, ..)?.of()?,
            &*stream.read(&rows.scale, own.clone())?,
            &mut *stream.nothing_mut()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(packets, packed.clone())?.of()?,
            PACKET as u32,
        )?;
        let program = &kernels.prefill.pick_and_pack_experts;
        program.pick_and_pack_experts(
            stream,
            &*kernels.one(m.div_ceil(4), 128, |shape| program.prepare_pick_and_pack_experts(shape))?,
            &*stream.read(&pairs.scores, ..m * EXPERTS)?,
            &*stream.read(&layer.forward.bias, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut pairs.ids, of(own, PICKED))?,
            &mut *stream.write(&mut pairs.shares, of(own, PICKED))?,
            m as u32,
            &mut *stream.write(packets, packed)?.of()?,
            &*stream.nothing_mut::<u32>()?.shared()?,
        )?;
        stream.record(&self.ready[which])?;
        side.comm.wait_for(&self.ready[which])?;
        ring.gather(&side.comm, &mut side.comm.write(packets, ..4 * batch.stride * PACKET)?)?;
        side.comm.record(&self.arrived[which])
    }

    /// The first two matrices: what all rows go through, for each batch, and then the experts of both.
    pub fn up(
        &mut self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, layer: &Layer, batches: &[Batch; 2],
    ) -> Result<()> {
        for batch in batches {
            on.stream.wait_for(&self.arrived[batch.which])?;
            self.up_shared(on, pairs, layer, batch)?;
        }
        self.sort(on, pairs, rows, batches)?;
        if batches[1].rows.end >= PIPED {
            self.up_piped(on, pairs, layer, batches)?;
            // This kernel holds all processors until its list is empty. The other stream has the higher priority, and
            // none of its kernels may get stuck behind this one.
            on.stream.record(&self.ready[1])?;
            return on.side.comm.wait_for(&self.ready[1]);
        }
        self.up_tiled(on, pairs, layer, batches)
    }

    /// `rt_prefill_shared_w1w3_128x64_k64_s3_kernel`.
    fn up_shared(&self, on: On<'_>, pairs: &mut Pairs, layer: &Layer, batch: &Batch) -> Result<()> {
        // A step of the kernel is 64 numbers of a row.
        const STEP: usize = 64;
        let On { kernels, stream, .. } = on;
        let (packets, m, shared) = (&self.packets[batch.which], batch.rows.len(), &layer.forward.shared);
        let program = &kernels.attention.project_shared;
        program.project_shared(
            stream,
            &*kernels.two([INNER / 64, m.div_ceil(128)], [256, 1], |shape| program.prepare_project_shared(shape))?,
            &*stream.read(packets, ..m * PACKET)?.of()?,
            &*stream.read(packets, HIDDEN..m * PACKET)?.of()?,
            &*stream.read(&shared.w1.weight, ..)?.of()?,
            &*stream.read(&shared.w1.scale, ..)?.of()?,
            &*stream.read(&shared.w3.weight, ..)?.of()?,
            &*stream.read(&shared.w3.scale, ..)?.of()?,
            &mut *stream.write(&mut pairs.shared_codes, of(&batch.rows, INNER))?.of()?,
            &mut *stream.write(&mut pairs.shared_scales, of(&batch.rows, INNER / SCALED))?,
            m as u32,
            INNER as u32,
            (HIDDEN / STEP) as u32,
            (PACKET / STEP) as u32,
            (PACKET / 2) as u32,
        )?;
        Ok(())
    }

    /// Sorts the pairs of both batches by the expert: counts them, finds where each expert's start, and puts them
    /// there. `rt_moe_pack_csr_hist_ab_packed_kernel` and the two after it.
    fn sort(&self, on: On<'_>, pairs: &mut Pairs, rows: &mut Rows, [a, b]: &[Batch; 2]) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (words, bytes) = ((PACKET / 4) as u32, |batch: &Batch| batch.rows.len() * PACKET);
        let (of_a, of_b) = ((a.rows.len() * PICKED) as u32, (b.rows.len() * PICKED) as u32);
        // Counted here, since nothing else has it now. `d_moe_pair_out`.
        let (counts_a, counts_b) = (0..4 * COUNTS, 4 * COUNTS..8 * COUNTS);
        {
            let ([], [to_a, to_b]) = stream.parts(&mut rows.shared, [], [counts_a.clone(), counts_b.clone()])?;
            let program = &kernels.prefill.sort_two;
            program.count_two(
                stream,
                &*kernels.one(PARTS, 256, |shape| program.prepare_count_two(shape))?,
                &*stream.read(&self.packets[0], ..bytes(a))?.of()?,
                &*stream.read(&self.packets[1], ..bytes(b))?.of()?,
                &mut *to_a.of()?,
                &mut *to_b.of()?,
                of_a,
                of_b,
                words,
                IDS as u32,
            )?;
        }
        {
            // The counts turn into places. The list of tiles comes with them, and so do the tasks for the first
            // product.
            let ([], [to_a, to_b]) = stream.parts(&mut rows.shared, [], [counts_a.clone(), counts_b.clone()])?;
            let program = &kernels.prefill.lists;
            program.scan_two(
                stream,
                &*kernels.one(1, 384, |shape| program.prepare_scan_two(shape))?,
                &mut *to_a.of()?,
                &mut *to_b.of()?,
                &mut *stream.write(&mut pairs.active, ..)?,
                &mut *stream.write(&mut pairs.starts, ..)?,
                &mut *stream.write(&mut pairs.middles, ..)?,
                &mut *stream.write(&mut pairs.actives, ..)?,
                &mut *stream.write(&mut pairs.tile_expert, ..)?,
                &mut *stream.write(&mut pairs.tile_first, ..)?,
                &mut *stream.write(&mut pairs.tiles, ..)?,
                &mut *stream.nothing_mut()?,
                &mut *stream.nothing_mut()?,
                &mut *stream.nothing_mut()?,
                &mut *stream.write(&mut pairs.next, ..32)?,
                &mut *stream.write(&mut pairs.tasks, ..)?.of()?,
                &mut *stream.write(&mut pairs.count, ..)?,
                128,
                (INNER / TASK[1]) as u32,
                false,
                false,
                1,
                false,
            )?;
        }
        let all = ..(of_a + of_b) as usize;
        let program = &kernels.prefill.sort_two;
        program.place_two(
            stream,
            &*kernels.one(PARTS, 256, |shape| program.prepare_place_two(shape))?,
            &*stream.read(&self.packets[0], ..bytes(a))?.of()?,
            &*stream.read(&self.packets[0], ..bytes(a))?.of()?,
            &*stream.read(&self.packets[1], ..bytes(b))?.of()?,
            &*stream.read(&self.packets[1], ..bytes(b))?.of()?,
            &*stream.read(&rows.shared, counts_a)?.of()?,
            &*stream.read(&rows.shared, counts_b)?.of()?,
            &mut *stream.write(&mut pairs.rows, all)?,
            &mut *stream.write(&mut pairs.weights, all)?,
            &mut *stream.write(&mut pairs.slots, all)?,
            of_a,
            0,
            of_b,
            a.rows.end as u32,
            words,
            IDS as u32,
            COUNT_FOR as u32,
        )?;
        Ok(())
    }

    /// The experts' first two matrices, with a block for each task. The list only gets as long as the kernel before
    /// says, so there are as many blocks as could be needed. `rt_prefill_moe_w1w3_p24d_384t_kernel` and
    /// `rt_prefill_moe_w1w3_p24d_ws_kernel`.
    fn up_tiled(&self, on: On<'_>, pairs: &mut Pairs, layer: &Layer, [a, b]: &[Batch; 2]) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (experts, all) = (&layer.forward.experts, b.rows.end * PICKED);
        let columns = INNER / TASK[1];
        // Each expert may have a tile that isn't full. Two tiles are never of fewer than 97 rows together, unless one
        // of them is all that an expert has.
        let blocks = ((all.div_ceil(TASK[0]) + EXPERTS) * columns).min(2 * all / (TASK[0] + 1) * columns);
        check!(blocks <= TASKS, "{blocks} tasks of up to {TASKS}");
        macro_rules! up {
            ($launch:ident, $prepare:ident, $threads:literal, $shared:literal $(, $more:expr)?) => {{
                let program = &kernels.prefill.$launch;
                program.$launch(
                    stream,
                    &*kernels.one_sharing(blocks, $threads, $shared, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.packets[0], ..a.rows.len() * PACKET)?.of()?,
                    &*stream.read(&self.packets[1], ..b.rows.len() * PACKET)?.of()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    [a.rows.end as u32, u32::MAX, u32::MAX],
                    (PACKET / 16) as u32,
                    &*stream.read(&pairs.rows, ..all)?,
                    &*stream.read(&pairs.weights, ..all)?.of()?,
                    &*stream.read(&pairs.starts, ..)?.of()?,
                    &*stream.read(&pairs.active, ..)?,
                    &*stream.tiles(&experts.w1.tiles, ..)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.tiles(&experts.w3.tiles, ..)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    false,
                    &mut *stream.write(&mut pairs.codes, ..all * INNER)?.of()?,
                    &mut *stream.write(&mut pairs.scales, ..all * INNER / SCALED)?,
                    INNER as u32,
                    &*stream.read(&pairs.tasks, ..)?.of()?,
                    &*stream.read(&pairs.count, ..)?,
                    $($more,)?
                )?
            }};
        }
        if b.rows.end < FED {
            up!(up_96, prepare_up_96, 384, 79616);
        } else {
            up!(up_team, prepare_up_team, 512, 90368, false);
        }
        Ok(())
    }

    /// The same with a block for each processor, which takes one task after the other. Only packs whose scales are
    /// coded have what it needs. ds41-fast runs the kernel of `up_tiled` for others, and doesn't say so.
    /// `rt_prefill_moe_w1w3_pipe_kernel`.
    fn up_piped(&self, on: On<'_>, pairs: &mut Pairs, layer: &Layer, [a, b]: &[Batch; 2]) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, experts, all) = (&kernels.prefill.up_by_sm, &layer.forward.experts, b.rows.end * PICKED);
        let last = 2 * TASKS - 2;
        stream.fill(&mut pairs.tasks, last..last + 1, 0)?;
        let Some(maps) = &experts.narrow_tiles else {
            return Err(crate::error::Error::new("passes of 14336 rows need a pack with coded scales of the experts"));
        };
        let ([tasks], [next]) = stream.parts(&mut pairs.tasks, [0..last], [last..last + 1])?;
        program.up_by_sm(
            stream,
            &*kernels.one_sharing(PROCESSORS, 512, 94720, |shape| program.prepare_up_by_sm(shape))?,
            &*stream.tiles(maps, ..EXPERTS)?,
            &*stream.tiles(maps, EXPERTS..)?,
            &*stream.read(&self.packets[0], ..a.rows.len() * PACKET)?.of()?,
            &*stream.read(&self.packets[1], ..b.rows.len() * PACKET)?.of()?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            [a.rows.end as u32, u32::MAX, u32::MAX],
            (PACKET / 16) as u32,
            &*stream.read(&pairs.rows, ..all)?,
            &*stream.read(&pairs.weights, ..all)?.of()?,
            &*stream.read(&pairs.starts, ..)?,
            &*stream.read(&pairs.active, ..)?,
            &*stream.places(&experts.w1.weights)?,
            &*stream.places(&experts.w3.weights)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut pairs.codes, ..all * INNER)?.of()?,
            &mut *stream.write(&mut pairs.scales, ..all * INNER / SCALED)?,
            &*tasks.of()?,
            &*stream.read(&pairs.count, ..)?,
            &*next.shared()?,
        )?;
        Ok(())
    }
}
