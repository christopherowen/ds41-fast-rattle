//! The experts for a few rows: in decode passes, and the second half of their work in short prompts too.
//!
//! Up to 48 rows, one kernel makes the scores and the first step of the shared product. Its second step has packed
//! weights then, and runs on `side.aux`. Up to 64 rows, both steps of the experts run at the same time: the second one,
//! on `side.w2`, waits for the parts of each expert that the first one has counted.

use super::{CHOSEN, Experts, Parts};
use crate::check;
use crate::device::{Device, Event};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{Halves, ROUTED, ROUTES, Rows};
use crate::memory::{Buffer, Place, Table};
use crate::model::{EXPERTS, HIDDEN, INNER, RANKS, SCALED};
use crate::packed::Packed;
use crate::ring::Sent;
use crate::weights::{self, FeedForward, Weights};
use ds41_ring::state::op;
use std::ops::Range;

/// Up to so many rows the scores are made together with the shared product. `kBinvCoschedMaxM`.
const TOGETHER: usize = 48;
/// Up to so many rows both steps of the experts run at the same time.
const AT_ONCE: usize = 64;
/// How often a block of the second step looks whether an expert is done before it gives up. `max_wait_spins`.
const SPINS: u32 = 200_000_000;
/// The numbers that both steps count with. `kLptStateU32Count`.
const COUNTS: usize = 2 * EXPERTS + 16;
/// Room in shared memory for the extra exponents of a tile, in words.
const ROOMS: [usize; 2] = [648, 1608];
/// The same in the kernels for up to 16 rows, which leave eight words more than a tile needs. ds41-fast ends at 328, and
/// takes a kernel for plain weights if a tile needs more. With the real weights several matrices do. The last room here
/// is enough for any matrix: a tile has 8 x 576 exponents, and a word has eight of them.
const TIDE_ROOMS: [usize; 3] = [232, 328, 584];
/// Words of a block that goes around in less room, whatever a tile has. `kRingWords`.
const CIRCLE: usize = 256;

/// What these kernels need besides.
pub struct Few {
    /// The first step of the shared product before it is in fp8, and how many blocks have made parts of it.
    /// `d_sh_p12_scratch` and `d_sh_p12_ctr`.
    pub(crate) sums: Buffer<f32>,
    pub(crate) arrived: Buffer<u32>,
    /// `d_moe_lpt_state`.
    counts: Buffer<u32>,
    layers: Vec<Layer>,
}

/// And for each layer.
struct Layer {
    /// The shared `w2`.
    shared: Packed,
    /// A word for each row of the experts' `w2`, with its scales or where they are. `d_w2_exp_tc`.
    scales: Table<u32>,
    /// The lists are there, the first step has begun with its last tasks, and the second one is done. `ev_csr_ready`,
    /// `ev_w1w3_pdl` and `ev_w2_done`.
    listed: Event,
    begun: Event,
    done: Event,
}

impl Few {
    pub fn new(device: &Device, on: On<'_>, weights: &Weights) -> Result<Self> {
        let layer = |(at, layer): (usize, &weights::Layer)| {
            let (name, forward) = (format!("layers.{at}.ffn"), &layer.forward);
            Ok(Layer {
                scales: scales_in_words(device, on, &format!("{name}.experts.w2.words"), &forward.experts.w2)?,
                shared: Packed::new(device, on, &format!("{name}.shared_experts.w2"), &forward.shared.w2, INNER)?,
                listed: device.event(&format!("ev_csr_ready[{at}]"))?,
                begun: device.event(&format!("ev_w1w3_pdl[{at}]"))?,
                done: device.event(&format!("ev_w2_done[{at}]"))?,
            })
        };
        let layers = weights.layers.iter().enumerate().map(layer).collect::<Result<Vec<_>>>()?;
        let most = layers.iter().map(|layer| layer.shared.most).max().unwrap_or(0);
        check!(most + 8 <= TIDE_ROOMS[2], "eight rows of a shared w2 have {most} words of extra exponents");
        Ok(Self {
            sums: device.zeros("d_sh_p12_scratch", 2 * 192 * RANKS * INNER)?,
            arrived: device.zeros("d_sh_p12_ctr", 192 / 32 * RANKS * INNER / SCALED)?,
            counts: device.zeros("d_moe_lpt_state", COUNTS)?,
            layers,
        })
    }
}

/// `build_w2_table`.
fn scales_in_words(device: &Device, on: On<'_>, name: &str, w2: &weights::Matrices) -> Result<Table<u32>> {
    let On { kernels, stream, .. } = on;
    // The words come after the address of each expert's. The kernels here read a `Table` instead.
    let mut all = device.unwritten::<u32>(name, EXPERTS * (HIDDEN + 2))?;
    let program = &kernels.moe.tables;
    let ([], [rows, mut words]) = stream.parts(&mut all, [], [0..2 * EXPERTS, 2 * EXPERTS..EXPERTS * (HIDDEN + 2)])?;
    program.table_of_scales(
        stream,
        &*kernels.two([HIDDEN / 256, EXPERTS], [256, 1], |shape| program.prepare_table_of_scales(shape))?,
        &mut *rows.of()?,
        &mut *words,
        &*stream.places(&w2.scales)?,
        &*stream.places(&w2.rows)?,
    )?;
    stream.finish()?;
    let all = all.fix()?.place::<u32>()?;
    let places = (0..EXPERTS).map(|expert| match w2.rows.has(expert) {
        true => all.part(2 * EXPERTS + expert * HIDDEN..2 * EXPERTS + (expert + 1) * HIDDEN),
        false => Ok(Place::nowhere()),
    });
    device.table(&format!("{name}_at"), &places.collect::<Result<Vec<_>>>()?)
}

impl Experts {
    /// The experts in decode passes. The ring has the sums in its own memory after that, and `Sent` says how.
    pub fn run_few(&mut self, on: On<'_>, half: Halves, weights: &Weights, rows: &mut Rows) -> Result<Sent> {
        let On { stream, side, ring, .. } = on;
        let (count, layer, rank) = (half.rows(), half.layer, weights.rank);
        let weights = &weights.layers[layer].forward;
        let beside = On { stream: &side.aux, ..on };
        if count <= TOGETHER {
            self.score_and_gate(on, weights, count, rows)?;
        }
        stream.record(&self.begins)?;
        side.aux.wait_for(&self.begins)?;
        if count <= TOGETHER {
            self.end_shared_packed(beside, layer, count, rows)?;
        } else {
            self.gate_shared_few(beside, &weights.shared, count, rows)?;
            self.end_shared_few(beside, &weights.shared, count, rows)?;
        }
        side.aux.record(&self.shared_made)?;
        if count > TOGETHER {
            self.score(on, weights, 0..count, rows)?;
        }
        // Rank 0 tells the engine which experts the rows got in four layers.
        let place = ROUTED.iter().position(|&routed| routed == layer).filter(|_| rank == 0 && count <= ROUTES);
        let routes = place.map(|place| place * ROUTES * CHOSEN).map(|start| start..start + count * CHOSEN);
        self.pick_and_list_few(on, weights, count, routes.map(|range| (&mut rows.routes, range)))?;
        if count <= AT_ONCE {
            return self.both(on, &weights.experts, layer, count, rows);
        }
        let halves = ring.way(count * HIDDEN)?.op == op::SCATTER_THEN_GATHER;
        self.one_by_one(on, weights, count, Some(halves), true, rows)?;
        Ok(Sent::Waves { halves })
    }

    /// Both steps at the same time, for up to `AT_ONCE` rows. Up to eight rows the sums go into the ring's own memory
    /// at once, and else in two waves. `launch_decode_moe_lpt_ordered`.
    pub(super) fn both(
        &mut self, on: On<'_>, experts: &weights::Experts, layer: usize, count: usize, rows: &mut Rows,
    ) -> Result<Sent> {
        let On { kernels, stream, side, ring } = on;
        let (few, pairs) = (&mut self.few, count * CHOSEN);
        let (its, sent, memory) = (&few.layers[layer], Sent::of(ring, count, true)?, ring.memory()?);
        let places = Parts::of(rows, count);
        let is_placed = matches!(sent, Sent::Placed { .. });
        let (mode, op, flags, split) = if is_placed {
            let way = ring.way(count * HIDDEN)?;
            (1, way.op, way.flags, 0)
        } else {
            (2, 0, ring.flags()?, HIDDEN as u32 / 2)
        };
        macro_rules! first {
            ($name:ident, $prepare:ident) => {{
                let program = &kernels.moe.$name;
                program.$name(
                    stream,
                    &*kernels.one(144, 128, |shape| program.$prepare(shape))?,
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
                    &*stream.read(&self.pairs.actives, ..)?,
                    &*stream.write(&mut few.counts, ..)?.shared()?,
                    mode,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*if is_placed { stream.nothing_mut::<u8>()?.shared()? } else { memory.waves()? },
                    &*memory.slab()?,
                    op,
                    flags,
                    count as u32,
                    split,
                )?
            }};
        }
        macro_rules! last {
            ($name:ident, $prepare:ident) => {{
                let (program, stream) = (&kernels.moe.$name, &side.w2);
                let ([shared], [outputs]) = stream.parts(&mut rows.shared, [places.shared], [places.pairs])?;
                program.$name(
                    stream,
                    &*kernels.one(144, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.pairs.codes, ..pairs * INNER)?.of()?,
                    &*stream.read(&self.pairs.scales, ..pairs * INNER / SCALED)?,
                    &*stream.read(&self.pairs.starts, ..)?,
                    &*stream.read(&self.pairs.active, ..)?,
                    &*stream.read(&self.pairs.actives, ..)?,
                    &*stream.places(&experts.w2.weights)?,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&its.scales)?,
                    true,
                    &*stream.read(&self.pairs.rows, ..pairs)?,
                    &*stream.read(&self.pairs.slots, ..pairs)?,
                    &*shared.of()?,
                    &mut *outputs.of()?,
                    &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                    &*stream.write(&mut self.pairs.turns, ..count * HIDDEN / 64)?.shared()?,
                    &*stream.write(&mut few.counts, ..)?.shared()?,
                    HIDDEN as u32,
                    mode,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*if is_placed { stream.nothing_mut::<u8>()?.shared()? } else { memory.waves()? },
                    &*memory.slab()?,
                    op,
                    flags,
                    count as u32,
                    split,
                    SPINS,
                )?
            }};
        }
        stream.record(&its.listed)?;
        side.w2.wait_for(&its.listed)?;
        side.w2.wait_for(&self.shared_made)?;
        if is_placed {
            first!(up_early_8, prepare_up_early_8)
        } else {
            first!(up_early, prepare_up_early)
        }
        stream.record(&its.begun)?;
        side.w2.wait_for(&its.begun)?;
        match count {
            ..=8 => last!(down_early_8, prepare_down_early_8),
            ..=12 => last!(down_early_16, prepare_down_early_16),
            _ => last!(down_early_32, prepare_down_early_32),
        }
        side.w2.record(&its.done)?;
        stream.wait_for(&its.done)?;
        Ok(sent)
    }

    /// The scores, and the first step of the shared product. `router_shared_ldg256` and
    /// `rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel`.
    fn score_and_gate(&mut self, on: On<'_>, weights: &FeedForward, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (shared, few) = (&weights.shared, &mut self.few);
        let arrived = count.div_ceil(8) * INNER / 8;
        macro_rules! launch {
            ($crate_:ident, $name:ident, $prepare:ident, $($last:expr),*) => {{
                let program = &kernels.$crate_.$name;
                program.$name(
                    stream,
                    &*kernels.one(192, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?,
                    &*stream.read(&shared.w1.weight, ..)?.of()?,
                    &*stream.read(&shared.w1.scale, ..)?,
                    &*stream.read(&shared.w3.weight, ..)?.of()?,
                    &*stream.read(&shared.w3.scale, ..)?,
                    &mut *stream.write(&mut few.sums, ..2 * count * INNER)?,
                    &*stream.write(&mut few.arrived, ..arrived)?.shared()?,
                    &mut *stream.write(&mut self.pairs.shared_codes, ..count * INNER)?,
                    &mut *stream.write(&mut self.pairs.shared_scales, ..count * INNER / SCALED)?,
                    $($last),*
                )?
            }};
        }
        let floats = stream.read(&rows.input, ..count * HIDDEN)?.of()?;
        let gate = stream.read(&weights.gate, ..)?.of()?;
        let mut scores = stream.write(&mut self.pairs.scores, ..count * EXPERTS)?;
        let (inner, m, k) = (INNER as u32, count as u32, HIDDEN as u32 / 32);
        match count {
            ..=8 => launch!(moe, score_and_gate_early, prepare_score_and_gate_early, &*floats, &*gate, &mut *scores, m),
            ..=16 => launch!(
                streams,
                shared_and_router_16_early,
                prepare_shared_and_router_16_early,
                inner,
                &*floats,
                &*gate,
                &mut *scores,
                m,
                k
            ),
            ..=32 => launch!(
                streams,
                shared_and_router_32,
                prepare_shared_and_router_32,
                inner,
                &*floats,
                &*gate,
                &mut *scores,
                m,
                k
            ),
            _ => launch!(
                streams,
                shared_and_router_48,
                prepare_shared_and_router_48,
                inner,
                &*floats,
                &*gate,
                &mut *scores,
                m,
                k
            ),
        }
        Ok(())
    }

    /// The second step of the shared product with packed weights. `wide`, `z2b_mxfp8_decode_tide_sma_kernel` and
    /// `z2b_mxfp8_decode_wide_allwarp_kernel`.
    fn end_shared_packed(&mut self, on: On<'_>, layer: usize, count: usize, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (w2, to) = (&self.few.layers[layer].shared, Parts::of(rows, count).shared);
        let x_scale = stream.read(&self.pairs.shared_scales, ..count * INNER / SCALED)?;
        let (panels, extra) = (stream.read(&w2.panels, ..)?, stream.read(&w2.extra, ..)?);
        let (starts, scales) = (stream.read(&w2.starts, ..)?, stream.read(&w2.scales, ..)?);
        let mut y = stream.write(&mut rows.shared, to)?.of()?;
        let (m, n, k) = (count as u32, HIDDEN as u32, INNER as u32);
        if count <= 8 {
            let (program, room) = (&kernels.moe.apart_576, (w2.most + 9) / 4 * 4);
            program.apart_576(
                stream,
                &*kernels.one_sharing(320, 64, 8 * room as u32, |shape| program.prepare_apart_576(shape))?,
                &*stream.read(&self.pairs.shared_codes, ..count * INNER)?.of()?,
                &*x_scale,
                &*panels,
                &*extra,
                &*starts,
                &*scales,
                w2.frequent,
                n,
                &mut *y,
                m,
                room as u32,
                1,
            )?;
            return Ok(());
        }
        macro_rules! launch {
            ($name:ident, $prepare:ident, $room:expr, $turning:expr) => {{
                let (program, room) = (&kernels.moe.$name, $room);
                program.$name(
                    stream,
                    &*kernels.two_sharing([160, 1], [128, 1], 16 * room as u32, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.pairs.shared_codes, ..count * INNER)?.of()?,
                    &*x_scale,
                    &*panels,
                    &*extra,
                    &*starts,
                    &*stream.nothing()?,
                    &*scales,
                    w2.frequent,
                    k,
                    1,
                    true,
                    &mut *y,
                    false,
                    m,
                    n,
                    k,
                    k,
                    n,
                    n,
                    room as u32,
                    $turning,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    0,
                    0,
                    0,
                    false,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                )?
            }};
        }
        // Blocks that keep all extra exponents of a tile need the room for them, and others go around in a circle.
        let (room, turning) = match ROOMS.into_iter().find(|room| w2.most + 8 <= *room) {
            Some(room) => (room, false),
            None => (CIRCLE, true),
        };
        match count {
            ..=16 => {
                let room = TIDE_ROOMS.into_iter().find(|room| w2.most + 8 <= *room).unwrap_or(TIDE_ROOMS[2]);
                launch!(tide_16_odd_early, prepare_tide_16_odd_early, room, false)
            }
            ..=32 => launch!(many_32_any, prepare_many_32_any, room, turning),
            _ => launch!(many_48_any, prepare_many_48_any, room, turning),
        }
        Ok(())
    }

    /// The first step of the shared product for more rows. `rt_shared_w1w3_swiglu_quant_decode_kernel`.
    fn gate_shared_few(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let program = &kernels.moe.gate_32_rows;
        let blocks = [INNER / 32, count.div_ceil(32)];
        program.gate_32_rows(
            stream,
            &*kernels.two(blocks, [128, 1], |shape| program.prepare_gate_32_rows(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?,
            &*stream.read(&weights.w1.weight, ..)?.of()?,
            &*stream.read(&weights.w1.scale, ..)?,
            &*stream.read(&weights.w3.weight, ..)?.of()?,
            &*stream.read(&weights.w3.scale, ..)?,
            &mut *stream.write(&mut self.pairs.shared_codes, ..count * INNER)?,
            &mut *stream.write(&mut self.pairs.shared_scales, ..count * INNER / SCALED)?,
            count as u32,
            INNER as u32,
        )?;
        Ok(())
    }

    /// And the second one. `rt_linear_mxfp8_tc_decode_p12_kernel`.
    fn end_shared_few(&mut self, on: On<'_>, weights: &weights::Shared, count: usize, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (program, to) = (&kernels.streams.floats_64_by_6, Parts::of(rows, count).shared);
        let (n, k) = (HIDDEN as u32, (INNER / SCALED) as u32);
        program.floats_64_by_6(
            stream,
            &*kernels
                .two([HIDDEN / 16, count.div_ceil(64)], [256, 1], |shape| program.prepare_floats_64_by_6(shape))?,
            &*stream.read(&self.pairs.shared_codes, ..count * INNER)?.of()?,
            &*stream.read(&self.pairs.shared_scales, ..count * INNER / SCALED)?,
            &*stream.read(&weights.w2.weight, ..)?.of()?,
            &*stream.read(&weights.w2.scale, ..)?,
            &mut *stream.write(&mut rows.shared, to)?.of()?,
            count as u32,
            n,
            k,
            0,
            0,
            k,
            k,
            0,
            n,
            0,
            0,
            1,
        )?;
        Ok(())
    }
}

impl<F> Experts<F> {
    /// The six experts of each row, and the lists of them. The experts also go to `routes`, for the engine.
    /// `rt_router_topk6_csr_pdl_p15i_kernel`.
    pub(super) fn pick_and_list_few<E>(
        &mut self, on: On<'_>, weights: &FeedForward<E>, count: usize,
        mut routes: Option<(&mut Buffer<u16>, Range<usize>)>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let pairs = count * CHOSEN;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $threads:literal) => {{
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.one(1, $threads, |shape| program.$prepare(shape))?,
                    &*stream.read(&self.pairs.scores, ..count * EXPERTS)?,
                    &*stream.read(&weights.bias, ..)?,
                    &*stream.nothing()?,
                    &mut *stream.write(&mut self.pairs.ids, ..pairs)?,
                    &mut *stream.write(&mut self.pairs.shares, ..pairs)?,
                    &mut *stream.write(&mut self.pairs.active, ..)?,
                    &mut *stream.write(&mut self.pairs.starts, ..)?,
                    &mut *stream.write(&mut self.pairs.rows, ..pairs)?,
                    &mut *stream.write(&mut self.pairs.weights, ..pairs)?.of()?,
                    &mut *stream.write(&mut self.places, ..pairs)?,
                    &mut *stream.write(&mut self.pairs.slots, ..pairs)?,
                    &mut *stream.write(&mut self.pairs.actives, ..)?,
                    &mut *stream.write(&mut self.pairs.next, ..2)?,
                    count as u32,
                    &mut *match &mut routes {
                        Some((routes, range)) => stream.write(routes, range.clone())?,
                        None => stream.nothing_mut()?,
                    },
                    &*stream.nothing_mut::<u32>()?.shared()?,
                )?
            }};
        }
        match count {
            ..=8 => launch!(pick_and_list_16_early, prepare_pick_and_list_16_early, 256),
            ..=16 => launch!(pick_and_list_64_early, prepare_pick_and_list_64_early, 512),
            ..=64 => launch!(pick_and_list_64, prepare_pick_and_list_64, 512),
            ..=128 => launch!(pick_and_list_128, prepare_pick_and_list_128, 512),
            _ => launch!(pick_and_list_192, prepare_pick_and_list_192, 512),
        }
        Ok(())
    }
}
