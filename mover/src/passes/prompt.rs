//! A pass over a chunk of a prompt, or over several short prompts. `forward_tokens` with `is_prefill_chunk`.

use crate::error::Result;
use crate::layers::{Form, plan};
use crate::model::LAYERS;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Asked};
use crate::work::Work;
use std::mem::take;

pub fn run(all: &mut Loaded, work: &Work, asked: &[Asked]) -> Result<Answer> {
    let rows = work.rows();
    // How many tokens of a prompt that is alone come in later passes.
    let after = match (&work.parts[..], asked) {
        ([part], [asked]) => Some((asked.prompt as usize).saturating_sub(part.from as usize + part.len())),
        _ => None,
    };
    let halves = plan::plan(work.kind()?, rows, after)?;
    let Loaded { gpu, weights, slots, pass, layers, engram, .. } = &mut *all;
    let on = gpu.on();
    if work.from == 0 {
        let first = (halves[0].form == Form::Two).then(|| plan::first_batch(rows));
        engram.begin(on, take(&mut slots.fours), halves[0].form, first)?;
        super::embed(on, weights, pass, layers)?;
        pass.send_images(on.stream, work)?;
    }
    let mut now = halves.iter().filter(|half| (work.from..work.to).contains(&(half.layer as u32))).peekable();
    if now.next_if(|half| half.form == Form::Two).is_some() {
        while now.next_if(|half| half.form == Form::Two).is_some() {}
        not_ported!("the lower layers of a long prompt")?;
    }
    for half in now {
        layers.run(on, *half, weights, slots, pass, engram)?;
    }
    all.gpu.stream.finish()?;
    all.gpu.ring.check()?;
    if work.to as usize == LAYERS {
        all.engram.end()?;
    }
    Ok(Answer::Tokens(Vec::new()))
}
