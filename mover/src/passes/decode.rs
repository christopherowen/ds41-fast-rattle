//! A pass over the last tokens of slots, and drafts after these. `forward_tokens` with `want_prestage_decode`, and
//! `run_decode_graph_segment`.
//!
//! It is cut into three graphs, and the last one ends with a token for each row. The rows that layers 1 and 14 look up
//! come from other ranks through the host, and are brought while the graph before runs. If rows have masks, the choice
//! comes after the last graph.

use super::graphs::{GraphGate, Key};
use super::head::{Head, Suspects};
use super::masks::Masked;
use super::states;
use crate::check;
use crate::drafter;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{Form, ROUTES, Rows, plan};
use crate::model::{ENGRAM_LAYERS, LAYERS, WINDOW};
use crate::mover::Loaded;
use crate::pass::Pass;
use crate::slots::{Slots, UNSURE};
use crate::weights::Weights;
use crate::work::{Kind, Work};
use ds41_core::slots::Candidate;
use std::mem::take;

/// The first layer of each graph. `kDecodeGraphSegmentA` and the next two.
const FIRST: [usize; 3] = [0, ENGRAM_LAYERS[0], ENGRAM_LAYERS[1]];

/// Up to so many rows, the kernels at the end begin while the one before still runs. `lmhead_pdl_enabled_for_m`.
const EARLY: usize = 16;
/// The most rows with drafts that are made ready for the drafter. `early_work::seed_on`.
const SEEDED: usize = 64;

/// A decode pass of any slots, for one to four ranks. The host doesn't wait between its layers.
pub fn run_for_world(
    all: &mut Loaded, work: &Work, masked: Option<Masked>, world_size: u8, gate: GraphGate,
) -> Result<Vec<Candidate>> {
    check!((1..=crate::model::RANKS as u8).contains(&world_size), "unsupported world_size {world_size}");
    check!((work.from, work.to) == (0, LAYERS as u32), "a decode pass through some of the layers");
    check!(work.parts.iter().all(|part| part.len() <= UNSURE), "too many rows of one slot");
    let halves = plan::plan_for_world(world_size as usize, Kind::Decode, work.rows(), None)?;
    let Loaded { gpu, weights, slots, pass, layers, engram, passes, .. } = &mut *all;
    let on = gpu.on();
    engram.begin(on, take(&mut slots.fours), Form::Few, None)?;
    if world_size > 1 {
        on.ring.check()?;
    }
    for (at, first) in FIRST.into_iter().enumerate() {
        engram.bring(on, first, weights)?;
        let end = FIRST.get(at + 1).copied().unwrap_or(LAYERS);
        let chooses = end == LAYERS && masked.is_none();
        let key = Key { first, alike: pass.alike()?.of_layers(first), engram: engram.way(first), chooses };
        passes.graphs.run_gated(on.stream, key, gate, || {
            if first == 0 {
                super::embed(on, weights, pass, layers)?;
            }
            for half in &halves[first..end] {
                states::keep_means(on, *half, 0, weights.rank, &mut layers.rows, pass, slots)?;
                layers.run(on, *half, weights, slots, pass, engram)?;
                layers.rows.show(on, half, weights.rank)?;
            }
            if chooses {
                choose_for_world(on, weights, slots, pass, &mut layers.rows, &mut passes.head, world_size)?;
            }
            // A graph always ends so, whatever `stream` has waited for already.
            on.side.end_aux()?;
            on.side.wait_for_aux(on.stream)?;
            if world_size > 1 {
                on.ring.wait_for_reads(on.stream)?;
            }
            Ok(())
        })?;
    }
    if let Some(masked) = masked {
        let count = pass.rows();
        states::keep_last(on, 0..count, &layers.rows, pass, slots, false)?;
        states::norm(on, &weights.norm, &mut layers.rows, 0..count, 0, false)?;
        layers.rows.show_heads(on, 0..count)?;
        let (head, masks) = (&mut passes.head, &passes.masks);
        head.choose_among(on, weights, &mut layers.rows, pass, &slots.faults, count, masks, masked)?;
        head.pack(on, pass, &slots.faults, count, Suspects::None, false)?;
    }
    // The drafter gets these rows now if none of them can be taken back. Otherwise they are only made ready for it.
    let sure = work.parts.iter().all(|part| part.len() == 1);
    let rows = work.rows();
    if sure && rows <= WINDOW {
        drafter::seed(all, work)?;
    }
    all.passes.head.send(all.gpu.on(), rows)?;
    if rows <= ROUTES {
        if all.weights.rank == 0 {
            all.gpu.stream.get(&mut all.passes.routes, 0, &all.layers.rows.routes, ..)?;
        }
        all.passes.routed = Some(rows);
    }
    if sure || rows > SEEDED {
        all.gpu.stream.finish()?;
    } else {
        // The host goes on as soon as the tokens are there.
        all.gpu.stream.record(&all.passes.ended)?;
        drafter::stage(all, work)?;
        all.gpu.device.reach(&all.passes.ended)?;
    }
    if world_size > 1 {
        all.gpu.ring.check()?;
    }
    if masked.is_some() {
        let parts = work.parts.iter();
        let asked = parts.flat_map(|part| (part.from..).take(part.len()).map(|at| (part.slot as usize, at)));
        let asked: Vec<_> = asked.collect();
        let bad = all.passes.head.bad(rows)?;
        let head = &all.passes.head;
        return super::by_host_for_world(
            all.gpu.on(), &all.weights, &all.slots, head, &asked, &bad, world_size as usize,
        );
    }
    // The ranks have compared their tokens on the GPU already: `choose_for_world`.
    all.passes.head.sent(rows)
}

/// The end of the last graph: the best token of each row across `world_size` ranks.
/// - TP2/TP3/TP4 (`world_size > 1`): full GPU threshold sharing (`join_bounds_{16,64}`) +
///   GPU `gather_for_world` + canonical `best_of_ranks` inside the captured CUDA graph.
/// - TP1 (`world_size == 1`): pure local identity (zero cross-rank I/O).
fn choose_for_world(
    on: On<'_>, weights: &Weights, slots: &mut Slots, pass: &Pass, rows: &mut Rows, head: &mut Head, world_size: u8,
) -> Result<()> {
    let count = pass.rows();
    let early = count <= EARLY;
    let world = world_size as usize;
    let gpu_reduce = world > 1;
    states::keep_last(on, 0..count, rows, pass, slots, early)?;
    states::norm(on, &weights.norm, rows, 0..count, 0, early)?;
    rows.show_heads(on, 0..count)?;
    head.choose_for_world(on, weights, &rows.input, pass, &slots.faults, count, gpu_reduce, world)?;
    head.pack(on, pass, &slots.faults, count, Suspects::All, early)?;
    if gpu_reduce {
        head.gather_for_world(on, count, world)?;
        head.reduce_for_world(on, count, world)?;
    }
    Ok(())
}
