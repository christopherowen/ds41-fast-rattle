//! A pass over the last tokens of slots, and drafts after these. `forward_tokens` with `want_prestage_decode`, and
//! `run_decode_graph_segment`.
//!
//! It is cut into three graphs, and the last one ends with a token for each row. The rows that layers 1 and 14 look up
//! come from other ranks through the host, and are brought while the graph before runs.

use super::graphs::Key;
use super::head::{self, Head, Suspects};
use super::states;
use crate::check;
use crate::drafter;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::{Form, ROUTES, Rows, plan};
use crate::model::{ENGRAM_LAYERS, LAYERS, WINDOW};
use crate::mover::Loaded;
use crate::orders::Answer;
use crate::pass::Pass;
use crate::slots::{Slots, UNSURE};
use crate::weights::Weights;
use crate::work::{Kind, Work};
use std::mem::take;

/// The first layer of each graph. `kDecodeGraphSegmentA` and the next two.
const FIRST: [usize; 3] = [0, ENGRAM_LAYERS[0], ENGRAM_LAYERS[1]];

/// Up to so many rows, the kernels at the end begin while the one before still runs. `lmhead_pdl_enabled_for_m`.
const EARLY: usize = 16;
/// The most rows with drafts that are made ready for the drafter. `early_work::seed_on`.
const SEEDED: usize = 64;

pub fn run(all: &mut Loaded, work: &Work) -> Result<Answer> {
    check!((work.from, work.to) == (0, LAYERS as u32), "a decode pass through some of the layers");
    check!(work.parts.iter().all(|part| part.len() <= UNSURE), "too many rows of one slot");
    let halves = plan::plan(Kind::Decode, work.rows(), None)?;
    let Loaded { gpu, weights, slots, pass, layers, engram, passes, .. } = &mut *all;
    let on = gpu.on();
    engram.begin(on, take(&mut slots.fours), Form::Few, None)?;
    on.ring.check()?;
    for (at, first) in FIRST.into_iter().enumerate() {
        engram.bring(on, first, weights)?;
        let end = FIRST.get(at + 1).copied().unwrap_or(LAYERS);
        let key = Key { first, alike: pass.alike()?.of_layers(first), engram: engram.way(first) };
        passes.graphs.run(on.stream, key, || {
            if first == 0 {
                super::embed(on, weights, pass, layers)?;
            }
            for half in &halves[first..end] {
                states::keep_means(on, *half, 0, weights.rank, &mut layers.rows, pass, slots)?;
                layers.run(on, *half, weights, slots, pass, engram)?;
                layers.rows.show(on, half, weights.rank)?;
            }
            if end == LAYERS {
                choose(on, weights, slots, pass, &mut layers.rows, &mut passes.head)?;
            }
            // A graph always ends so, whatever `stream` has waited for already.
            on.side.end_aux()?;
            on.side.wait_for_aux(on.stream)?;
            on.ring.wait_for_reads(on.stream)
        })?;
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
    all.gpu.ring.check()?;
    Ok(Answer::Tokens(all.passes.head.sent(rows)?.iter().map(head::token).collect()))
}

/// The end of the last graph: the best token of each row on all ranks.
fn choose(
    on: On<'_>, weights: &Weights, slots: &mut Slots, pass: &Pass, rows: &mut Rows, head: &mut Head,
) -> Result<()> {
    let count = pass.rows();
    let early = count <= EARLY;
    states::keep_last(on, 0..count, rows, pass, slots, early)?;
    states::norm(on, &weights.norm, rows, 0..count, 0, early)?;
    rows.show_heads(on, 0..count)?;
    head.choose(on, weights, &rows.input, pass, &slots.faults, count, true)?;
    head.pack(on, pass, &slots.faults, count, Suspects::All, early)?;
    head.gather(on, count)?;
    head.reduce(on, count)
}
