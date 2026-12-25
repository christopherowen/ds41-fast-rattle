//! The experts in the drafter's layers: 128 in each, of which a row gets three. `run_dspark_moe_p15d` of
//! `src/runtime/31_dspark_body.cuh`, and `launch_dspark_moe_sublayer_fast` of `include/ds41_dspark_body_opt.cuh`.
//!
//! They use the lists of the model's layers, `Pairs`, which have room for more.

use super::body::{Body, DIRECT, Half, With};
use super::products::{PACKED, Sizes, coded, packed, product, room};
use crate::check;
use crate::error::Result;
use crate::kernels::On;
use crate::model::{DRAFT_EXPERTS, HIDDEN, INNER, SCALED};
use crate::ring::Way;

/// How many experts a row gets.
const CHOSEN: usize = 3;
/// Up to so many rows, one kernel makes the first step of all products, and another one the second.
const FEW: usize = 16;
/// How many parts of a row take turns in the second step for more rows.
const TURNS: usize = HIDDEN / 64;
/// TP2 per-rank MoE inner width (`2304 / 2`).
const TP2_INNER: usize = 1152;

fn draft_inner(its: &crate::weights::FeedForward) -> Result<usize> {
    let inner = its.shared.w2.weight.len() / HIDDEN;
    check!(inner == INNER || inner == TP2_INNER, "unsupported drafter MoE inner width {inner}");
    Ok(inner)
}

impl Body {
    /// Reads `rows.input` and `rows.codes`, and makes this rank's part of the output: in the ring's memory if there is
    /// a `way`, and else in `rows.output`.
    pub(super) fn think<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, way: Option<Way>) -> Result<()> {
        check!(half.layer.forward.gate.len() == DRAFT_EXPERTS * HIDDEN, "the drafter has {DRAFT_EXPERTS} experts");
        match way {
            Some(way) if half.rows() <= FEW => self.think_of_few(on, with, half, way),
            _ => self.think_of_many(on, with, half, way),
        }
    }

    /// The shared expert's product goes along with the others in both steps.
    fn think_of_few<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, way: Way) -> Result<()> {
        let (On { kernels, stream, ring, .. }, With { rows, workspace, .. }) = (on, with);
        let (count, its, memory) = (half.rows(), &half.layer.forward, ring.memory()?);
        let inner = draft_inner(its)?;
        let (chosen, pairs, places) = (count * CHOSEN, &mut *workspace.pairs, &mut *workspace.places);
        let (m, all) = (count as u32, DRAFT_EXPERTS as u32);

        // `dspark_router_bf16_tc_kernel` and `dspark_router_topk3_csr_kernel`.
        let program = &kernels.draft_body.score_few_early;
        program.score_few_early(
            stream,
            &*kernels.one(DRAFT_EXPERTS / 8, 32, |shape| program.prepare_score_few_early(shape))?,
            &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
            &*stream.read(&its.gate, ..)?.of()?,
            &mut *stream.write(&mut pairs.scores, ..count * DRAFT_EXPERTS)?,
            m,
            all,
        )?;
        let program = &kernels.draft_body.route_three_of_few_early;
        program.route_three_of_few_early(
            stream,
            &*kernels.one(1, 256, |shape| program.prepare_route_three_of_few_early(shape))?,
            &*stream.read(&pairs.scores, ..count * DRAFT_EXPERTS)?,
            &*stream.read(&its.bias, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut pairs.ids, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.shares, ..chosen)?,
            &mut *stream.write(&mut pairs.active, ..DRAFT_EXPERTS)?.of()?,
            &mut *stream.write(&mut pairs.starts, ..DRAFT_EXPERTS + 1)?.of()?,
            &mut *stream.write(&mut pairs.rows, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.weights, ..chosen)?.of()?,
            &mut *stream.write(places, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.slots, ..chosen)?,
            &mut *stream.write(&mut pairs.actives, ..)?.of()?,
            &mut *stream.write(&mut pairs.next, ..2)?,
            m,
            all,
        )?;

        // `dspark_moe_w1w3_compact_pdl_kernel` and `dspark_moe_w2_compact_pdl_kernel`.
        macro_rules! launch {
            ($first:ident, $prepare_first:ident, $last:ident, $prepare_last:ident) => {{
                let program = &kernels.draft_body.$first;
                let x = coded(on, &rows.codes, &rows.scales, count, HIDDEN)?;
                program.$first(
                    stream,
                    &*kernels.one(96, 128, |shape| program.$prepare_first(shape))?,
                    &*x.codes.of()?,
                    &*x.scales,
                    &*stream.read(&its.shared.w1.weight, ..)?.of()?,
                    &*stream.read(&its.shared.w1.scale, ..)?,
                    &*stream.read(&its.shared.w3.weight, ..)?.of()?,
                    &*stream.read(&its.shared.w3.scale, ..)?,
                    &*stream.write(&mut pairs.shared_codes, ..count * inner)?.shared()?,
                    &*stream.write(&mut pairs.shared_scales, ..count * inner / SCALED)?.shared()?,
                    &*stream.read(&pairs.rows, ..chosen)?,
                    &*stream.read(&pairs.weights, ..chosen)?.of()?,
                    &*stream.read(&pairs.starts, ..DRAFT_EXPERTS + 1)?,
                    &*stream.read(&pairs.active, ..DRAFT_EXPERTS)?,
                    &*stream.places(&its.experts.w1.weights)?,
                    &*stream.places(&its.experts.w1.scales)?,
                    &*stream.places(&its.experts.w1.rows)?,
                    &*stream.places(&its.experts.w3.weights)?,
                    &*stream.places(&its.experts.w3.scales)?,
                    &*stream.places(&its.experts.w3.rows)?,
                    &*stream.write(&mut pairs.codes, ..chosen * inner)?.shared()?,
                    &*stream.write(&mut pairs.scales, ..chosen * inner / SCALED)?.shared()?,
                    m,
                    inner as u32,
                    &*stream.read(&pairs.actives, ..)?,
                    &*stream.write(&mut pairs.next, ..1)?.shared()?,
                )?;
                let program = &kernels.draft_body.$last;
                program.$last(
                    stream,
                    &*kernels.one(HIDDEN / 32, 128, |shape| program.$prepare_last(shape))?,
                    &*stream.read(&pairs.codes, ..chosen * inner)?.of()?,
                    &*stream.read(&pairs.scales, ..chosen * inner / SCALED)?,
                    &*stream.read(&pairs.starts, ..DRAFT_EXPERTS + 1)?,
                    &*stream.read(&pairs.active, ..DRAFT_EXPERTS)?,
                    &*stream.read(&pairs.actives, ..)?,
                    &*stream.places(&its.experts.w2.weights)?,
                    &*stream.places(&its.experts.w2.scales)?,
                    &*stream.places(&its.experts.w2.rows)?,
                    &*stream.read(&pairs.rows, ..chosen)?,
                    &*stream.read(&pairs.slots, ..chosen)?,
                    &*stream.read(&pairs.shared_codes, ..count * inner)?.of()?,
                    &*stream.read(&pairs.shared_scales, ..count * inner / SCALED)?,
                    &*stream.read(&its.shared.w2.weight, ..)?.of()?,
                    &*stream.read(&its.shared.w2.scale, ..)?,
                    &*stream.write(&mut rows.output, ..count * HIDDEN)?.shared()?,
                    m,
                    HIDDEN as u32,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.slab()?,
                    &*memory.sent()?,
                    way.op,
                    way.flags,
                )?
            }};
        }
        match (inner, count <= 8) {
            (TP2_INNER, true) => launch!(
                first_layers_8_early,
                prepare_first_layers_8_early,
                all_last_layers_8_to_ring_early_1152,
                prepare_all_last_layers_8_to_ring_early_1152
            ),
            (TP2_INNER, false) => launch!(
                first_layers_16_early,
                prepare_first_layers_16_early,
                all_last_layers_16_to_ring_early_1152,
                prepare_all_last_layers_16_to_ring_early_1152
            ),
            (_, true) => launch!(
                first_layers_8_early,
                prepare_first_layers_8_early,
                all_last_layers_8_to_ring_early,
                prepare_all_last_layers_8_to_ring_early
            ),
            (_, false) => launch!(
                first_layers_16_early,
                prepare_first_layers_16_early,
                all_last_layers_16_to_ring_early,
                prepare_all_last_layers_16_to_ring_early
            ),
        }
        Ok(())
    }

    /// The shared expert's product is made on another stream, and is in `d_shared_up` before the second step.
    fn think_of_many<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>, way: Option<Way>) -> Result<()> {
        let On { kernels, stream, side, ring } = on;
        let (count, its) = (half.rows(), &half.layer.forward);
        let inner = draft_inner(its)?;
        let (chosen, m, all) = (count * CHOSEN, count as u32, DRAFT_EXPERTS as u32);
        stream.record(with.workspace.begins)?;
        side.aux.wait_for(with.workspace.begins)?;
        self.share(On { stream: &side.aux, ..on }, with, half)?;
        let With { rows, workspace, .. } = with;
        side.aux.record(workspace.shared_made)?;
        let (pairs, places) = (&mut *workspace.pairs, &mut *workspace.places);

        // `dspark_router_bf16_tc_kernel` and `dspark_router_topk3_csr_kernel`.
        let program = &kernels.draft_body.three;
        let blocks = [DRAFT_EXPERTS / 8, count.div_ceil(32)];
        program.score_many(
            stream,
            &*kernels.two(blocks, [128, 1], |shape| program.prepare_score_many(shape))?,
            &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
            &*stream.read(&its.gate, ..)?.of()?,
            &mut *stream.write(&mut pairs.scores, ..count * DRAFT_EXPERTS)?,
            m,
            all,
        )?;
        let program = &kernels.draft_body.route_three;
        program.route_three(
            stream,
            &*kernels.one(1, 256, |shape| program.prepare_route_three(shape))?,
            &*stream.read(&pairs.scores, ..count * DRAFT_EXPERTS)?,
            &*stream.read(&its.bias, ..)?,
            &*stream.nothing()?,
            &mut *stream.write(&mut pairs.ids, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.shares, ..chosen)?,
            &mut *stream.write(&mut pairs.active, ..DRAFT_EXPERTS)?.of()?,
            &mut *stream.write(&mut pairs.starts, ..DRAFT_EXPERTS + 1)?.of()?,
            &mut *stream.write(&mut pairs.rows, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.weights, ..chosen)?.of()?,
            &mut *stream.write(places, ..chosen)?.of()?,
            &mut *stream.write(&mut pairs.slots, ..chosen)?,
            &mut *stream.write(&mut pairs.actives, ..)?.of()?,
            &mut *stream.write(&mut pairs.next, ..2)?,
            m,
            all,
        )?;

        // `rt_moe_decode_w1w3_p13c_k32pp_kernel`.
        macro_rules! first {
            ($name:ident, $prepare:ident, $blocks:literal) => {{
                let program = &kernels.moe.$name;
                let x = coded(on, &rows.codes, &rows.scales, count, HIDDEN)?;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*x.codes.of()?,
                    &*x.scales.of()?,
                    &*stream.read(&pairs.rows, ..chosen)?,
                    &*stream.read(&pairs.weights, ..chosen)?.of()?,
                    &*stream.read(&pairs.starts, ..DRAFT_EXPERTS + 1)?,
                    &*stream.read(&pairs.active, ..DRAFT_EXPERTS)?,
                    &*stream.places(&its.experts.w1.weights)?,
                    &*stream.places(&its.experts.w1.scales)?,
                    &*stream.places(&its.experts.w1.rows)?,
                    &*stream.places(&its.experts.w3.weights)?,
                    &*stream.places(&its.experts.w3.scales)?,
                    &*stream.places(&its.experts.w3.rows)?,
                    &mut *stream.write(&mut pairs.codes, ..chosen * inner)?,
                    &mut *stream.write(&mut pairs.scales, ..chosen * inner / SCALED)?,
                    inner as u32,
                    &*stream.read(&pairs.actives, ..)?,
                    &*stream.write(&mut pairs.next, ..1)?.shared()?,
                    &*stream.nothing()?,
                )?
            }};
        }
        if count <= PACKED { first!(first_8, prepare_first_8, 192) } else { first!(first_16, prepare_first_16, 144) }
        stream.wait_for(workspace.shared_made)?;

        // `dspark_moe_w2_fused_combine_kernel`.
        macro_rules! last {
            ($name:ident, $prepare:ident, $blocks:literal $(, $more:expr)*) => {{
                let program = &kernels.draft_body.$name;
                program.$name(
                    stream,
                    &*kernels.one($blocks, 128, |shape| program.$prepare(shape))?,
                    &*stream.read(&pairs.codes, ..chosen * inner)?.of()?,
                    &*stream.read(&pairs.scales, ..chosen * inner / SCALED)?,
                    &*stream.read(&pairs.starts, ..DRAFT_EXPERTS + 1)?,
                    &*stream.read(&pairs.active, ..DRAFT_EXPERTS)?,
                    &*stream.read(&pairs.actives, ..)?,
                    &*stream.places(&its.experts.w2.weights)?,
                    &*stream.places(&its.experts.w2.scales)?,
                    &*stream.places(&its.experts.w2.rows)?,
                    &*stream.read(&pairs.rows, ..chosen)?,
                    &*stream.read(&pairs.slots, ..chosen)?,
                    &*stream.read(&rows.shared, ..count * HIDDEN * size_of::<f32>())?.of()?,
                    &*stream.write(&mut rows.output, ..count * HIDDEN)?.shared()?,
                    &*stream.write(&mut pairs.turns, ..count * TURNS)?.shared()?,
                    &*stream.write(&mut pairs.next, 1..2)?.shared()?,
                    HIDDEN as u32,
                    $($more,)*
                )?
            }};
        }
        let Some(way) = way else {
            if inner == TP2_INNER {
                last!(last_layers_32_1152, prepare_last_layers_32_1152, 144);
            } else {
                last!(last_layers_32, prepare_last_layers_32, 144);
            }
            return Ok(());
        };
        let memory = ring.memory()?;
        let (control, state, slab, sent) = (memory.control()?, memory.state()?, memory.slab()?, memory.sent()?);
        if count <= PACKED {
            if inner == TP2_INNER {
                last!(
                    last_layers_16_to_ring_1152,
                    prepare_last_layers_16_to_ring_1152,
                    192,
                    &*control,
                    &*state,
                    &*slab,
                    &*sent,
                    way.op,
                    way.flags
                );
            } else {
                last!(
                    last_layers_16_to_ring,
                    prepare_last_layers_16_to_ring,
                    192,
                    &*control,
                    &*state,
                    &*slab,
                    &*sent,
                    way.op,
                    way.flags
                );
            }
        } else {
            check!(count <= DIRECT, "{count} rows don't go into the ring's memory");
            if inner == TP2_INNER {
                last!(
                    last_layers_32_to_ring_1152,
                    prepare_last_layers_32_to_ring_1152,
                    144,
                    &*control,
                    &*state,
                    &*slab,
                    &*sent,
                    way.op,
                    way.flags
                );
            } else {
                last!(
                    last_layers_32_to_ring,
                    prepare_last_layers_32_to_ring,
                    144,
                    &*control,
                    &*state,
                    &*slab,
                    &*sent,
                    way.op,
                    way.flags
                );
            }
        }
        Ok(())
    }

    /// Both steps of the shared expert's product. `dspark_shared_w1w3_swiglu_quant_m32_kernel` and
    /// `launch_dspark_shared_w2`.
    fn share<E>(&mut self, on: On<'_>, with: &mut With<'_, E>, half: Half<'_>) -> Result<()> {
        let (On { kernels, stream, .. }, With { rows, workspace, .. }) = (on, with);
        let (count, its, w2) = (half.rows(), &half.layer.forward.shared, &self.packs[half.number].shared);
        let inner = draft_inner(&half.layer.forward)?;
        let (pairs, sums, arrived) = (&mut *workspace.pairs, &mut *workspace.sums, &mut *workspace.arrived);
        let program = &kernels.draft_body.shared_expert;
        let blocks = [inner / 4, count.div_ceil(32)];
        let x = coded(on, &rows.codes, &rows.scales, count, HIDDEN)?;
        program.shared_expert(
            stream,
            &*kernels.two(blocks, [128, 1], |shape| program.prepare_shared_expert(shape))?,
            &*x.codes.of()?,
            &*x.scales,
            &*stream.read(&its.w1.weight, ..)?.of()?,
            &*stream.read(&its.w1.scale, ..)?,
            &*stream.read(&its.w3.weight, ..)?.of()?,
            &*stream.read(&its.w3.scale, ..)?,
            &*stream.write(sums, ..2 * count * inner)?.shared()?,
            &*stream.write(arrived, ..count.div_ceil(32) * inner / SCALED)?.shared()?,
            &mut *stream.write(&mut pairs.shared_codes, ..count * inner)?,
            &mut *stream.write(&mut pairs.shared_scales, ..count * inner / SCALED)?,
            count as u32,
            inner as u32,
        )?;

        let x = coded(on, &pairs.shared_codes, &pairs.shared_scales, count, inner)?;
        let sizes = Sizes::whole(count, HIDDEN, inner);
        let to = stream.write(&mut rows.shared, ..count * HIDDEN * size_of::<f32>())?;
        if count > PACKED {
            let (mut to, w2) = (to.of()?, &its.w2);
            product!(on, streams.floats_64_by_6, prepare_floats_64_by_6, [16, 64], 256, x, w2, sizes, [&mut *to], 1);
            return Ok(());
        }
        let mut to = to.of()?;
        macro_rules! launch {
            ($name:ident, $prepare:ident) => {
                packed!(
                    on, $name, $prepare, [32], 128, x, w2, sizes, room(w2), None, [false, &mut *to],
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?
                )
            };
        }
        if count <= 32 { launch!(many_32_any, prepare_many_32_any) } else { launch!(many_48_any, prepare_many_48_any) }
        Ok(())
    }
}
