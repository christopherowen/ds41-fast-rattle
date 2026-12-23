//! A pass over the last tokens of slots, and drafts after these. `forward_tokens` with `want_prestage_decode`, and
//! `run_decode_graph_segment`.
//!
//! It is cut into three graphs. The rows that layers 1 and 14 look up come from other ranks through the host, and are
//! brought while the graph before runs.

use super::graphs::Key;
use crate::check;
use crate::drafter;
use crate::error::Result;
use crate::layers::{Form, plan};
use crate::model::{ENGRAM_LAYERS, LAYERS};
use crate::mover::Loaded;
use crate::orders::Answer;
use crate::slots::UNSURE;
use crate::work::{Kind, Work};
use std::mem::take;

/// The first layer of each graph. `kDecodeGraphSegmentA` and the next two.
const FIRST: [usize; 3] = [0, ENGRAM_LAYERS[0], ENGRAM_LAYERS[1]];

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
                layers.run(on, *half, weights, slots, pass, engram)?;
            }
            on.side.join(on.stream)?;
            on.ring.wait_for_reads(on.stream)
        })?;
    }
    // The drafter gets these rows now if none of them can be taken back. Otherwise they are only made ready for it.
    let sure = work.parts.iter().all(|part| part.len() == 1);
    if sure {
        drafter::seed(all, work)?;
    }
    all.gpu.stream.finish()?;
    all.gpu.ring.check()?;
    Ok(Answer::Tokens(Vec::new()))
}
