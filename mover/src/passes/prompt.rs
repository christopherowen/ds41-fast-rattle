//! A pass over a chunk of a prompt, or over several short prompts. `forward_tokens` with `is_prefill_chunk`.

use crate::error::Result;
use crate::layers::plan;
use crate::mover::Loaded;
use crate::orders::{Answer, Asked};
use crate::work::Work;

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
        super::embed(on, weights, pass, layers)?;
    }
    for half in halves.iter().filter(|half| (work.from..work.to).contains(&(half.layer as u32))) {
        layers.run(on, *half, weights, slots, pass, engram)?;
    }
    all.gpu.stream.finish()?;
    all.gpu.ring.check()?;
    Ok(Answer::Tokens(Vec::new()))
}
