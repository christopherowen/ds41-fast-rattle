//! A pass through all layers and the head. `forward_tokens` and what it calls: `src/runtime/27b_prefill_slice.cuh`,
//! `29_decode_forward.cuh`, and `sample_from_slots_last_hidden_batch` of `35_slot_state.cuh`.

mod decode;
pub mod draft_head;
pub mod graphs;
pub mod head;
pub mod masks;
mod moves;
pub mod paged_decode;
pub mod pause;
mod prompt;
pub(crate) mod states;
pub use graphs::GraphGate;
pub use paged_decode::{PagedDecode, PagedPrefill, PagedSpecRunner};

use crate::check;
use crate::device::{Device, Event};
use crate::drafter;
use crate::error::{Error, Result};
use crate::kernels::{Kernels, On};
use crate::layers::{Layers, ROUTED, ROUTES};
use crate::memory::Pinned;
use crate::model::{HIDDEN, LAYERS, RANKS, VOCABULARY};
use crate::mover::Loaded;
use crate::orders::{Answer, Asked, Sampling};
use crate::pass::{Part, Pass};
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{Kind, SLOTS};
use draft_head::DraftHead;
use ds41_core::slots::Candidate;
use graphs::Graphs;
use head::{Head, Suspects};
use masks::{Masked, Masks};
use pause::Paused;

/// What passes have on the GPU for themselves: what the head needs, and the graphs of decode passes.
pub struct Passes {
    graphs: Graphs,
    head: Head,
    pub masks: Masks,
    /// The head for the drafter.
    pub draft_head: DraftHead,
    /// When a pass with drafts has ended but for what the drafter gets of it. `ev_fwd_out`.
    ended: Event,
    /// A chunk of a prompt that has stopped between two layers.
    paused: Option<Paused>,
    /// For each slot the weights 1, 0, 0 and 0.
    first: Pinned<f32>,
    /// `Rows::routes` of the last decode pass, which only rank 0 reads, and of how many rows. `h_tetris_eids`.
    routes: Pinned<u16>,
    routed: Option<usize>,
}

impl Passes {
    pub fn new<E>(device: &Device, kernels: &Kernels, weights: &Weights<E>) -> Result<Self> {
        let mut first = device.pinned("h_first_stream", 4 * SLOTS)?;
        first.values_mut(..)?.iter_mut().step_by(4).for_each(|weight| *weight = 1.0);
        let (graphs, head, ended) = (
            Graphs::default(),
            Head::new_for_world(device, weights.rank, weights.ranks)?,
            device.event("ev_fwd_out")?,
        );
        let draft_head = DraftHead::new(device, kernels, &weights.head)?;
        let mut routes = device.pinned("h_tetris_eids", ROUTED.len() * ROUTES * 6)?;
        routes.values_mut(..)?.fill(u16::MAX);
        let masks = Masks::new(device)?;
        Ok(Self { graphs, head, masks, draft_head, ended, paused: None, first, routes, routed: None })
    }
}

/// `Order::Run`. `work` are the words that rank 0 wrote for all ranks.
///
/// `as_many` changes nothing. ds41-fast can force the kernels for many rows onto up to 1,024 rows of one slot's text.
/// But with `DS41_BATCH_INVARIANT_EXACT`, which is on by default, those have them anyway: `class_chunk` in
/// `29_decode_forward.cuh:685`. Nothing else there reads `micro_forced_class`, but for a check that such a pass fits.
///
/// The rest of a chunk that has stopped runs as its first layers did, and `as_shown` changes nothing then.
///
/// This is the entry for one to four ranks, `world_size`; `gate` says whether the layers may run as graphs.
#[allow(clippy::too_many_arguments)]
pub fn pass_for_world(
    all: &mut Loaded, as_shown: bool, asked: &[Asked], work: &[u32], masked: Option<Masked>, scores: bool,
    world_size: usize, gate: graphs::GraphGate,
) -> Result<Answer> {
    check!((1..=RANKS).contains(&world_size), "unsupported world_size {world_size}");
    let work = all.tables.follow(work)?;
    check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
    if let Some(masked) = masked {
        masked.check(match work.kind()? {
            Kind::Decode => work.rows(),
            Kind::PromptEnd if work.to as usize == LAYERS => work.parts.len(),
            Kind::Prompt | Kind::PromptEnd => 0,
        })?;
    }
    drafter::catch_up(all)?;
    pause::follow(all, &work)?;
    all.passes.routed = None;
    let on = all.gpu.on();
    let shown = all.pictures.shown(&work)?;
    all.slots.save(on, &work)?;
    all.slots.send(on.stream, &work)?;
    if work.from == 0 {
        all.pass.send(on.stream, &work, asked, &all.slots, shown, as_shown)?;
    }
    if let Some(digests) = &mut all.layers.rows.digests {
        digests.begin(&work)?;
    }
    let rows = match work.kind()? {
        Kind::Decode => decode::run_for_world(all, &work, masked, world_size as u8, gate),
        Kind::Prompt | Kind::PromptEnd => prompt::run_for_world(all, &work, asked, masked, world_size),
    }?;
    if work.to as usize == LAYERS {
        all.pictures.ran(&work);
    }
    reply(&rows, scores)
}

fn reply(rows: &[Candidate], scores: bool) -> Result<Answer> {
    if scores { Ok(Answer::Scored(scored(rows)?)) } else { Ok(tokens(rows)) }
}

/// The four streams of each row, from its token. The counts of what the rows choose start at zero too.
pub fn embed<E>(on: On<'_>, weights: &Weights<E>, pass: &Pass, layers: &mut Layers) -> Result<()> {
    embed_into(on, weights, pass, &mut layers.rows, &mut layers.attention)
}

/// Generic version of `embed` that operates directly on `Rows` and `Attention` (for `PagedResident` TP1/TP2).
pub fn embed_into<E>(
    on: On<'_>, weights: &Weights<E>, pass: &Pass, rows: &mut crate::layers::Rows,
    attention: &mut crate::layers::attention::Attention,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (count, program) = (pass.rows(), &kernels.core.small);
    let source = weights.embed.source();
    program.embed_tokens(
        stream,
        &*kernels.two([4 * HIDDEN / 256, count], [256, 1], |shape| program.prepare_embed_tokens(shape))?,
        &*source.ids(stream, pass.read(stream, Part::Tokens)?, 0)?,
        &*stream.nothing()?,
        &*source.table(stream)?,
        &mut *stream.write(&mut rows.streams, ..count * 4 * HIDDEN)?,
        &mut *stream.write(&mut rows.weighed, ..count * 4)?,
        &mut *stream.write(&mut attention.chosen, ..count)?,
        &mut *stream.write(&mut attention.candidates, ..count)?,
        source.vocabulary(),
    )?;
    rows.show_embedded(on, count)
}

/// `Order::Experts`. `get_last_tetris_row_eids`, for all rows at once.
pub fn experts(all: &Loaded) -> Result<Answer> {
    let Some(rows) = all.passes.routed else {
        return Err(Error::new("the last pass has left no experts here"));
    };
    let ids = all.passes.routes.values(..)?;
    let mut words = Vec::with_capacity(rows * ROUTED.len() * 3);
    for row in 0..rows {
        for layer in 0..ROUTED.len() {
            let six = &ids[(layer * ROUTES + row) * 6..][..6];
            words.extend(six.chunks_exact(2).map(|two| u32::from(two[0]) | u32::from(two[1]) << 16));
        }
    }
    Ok(Answer::Experts(words))
}

/// `Order::Warm`: all ranks are ready, and will launch the same for the same work. `prewarm_prefill_cluster_agreed`.
///
/// Whatever a rank has found out about its own machine, and goes by when it launches, belongs into `own`.
pub fn warm(all: &mut Loaded) -> Result<Answer> {
    warm_for_world(all, RANKS)
}

/// Unified TP1–TP4 startup warmup agreement. On TP1 (`world_size == 1`), skips cross-rank host gather/vote.
pub fn warm_for_world(all: &mut Loaded, world_size: usize) -> Result<Answer> {
    check!((1..=RANKS).contains(&world_size), "unsupported world_size {world_size}");
    let Loaded { gpu, slots, pass, layers, engram, .. } = all;
    if world_size > 1 {
        let own = [pass.most() as u64, slots.pages.count() as u64, slots.pages.slab() as u64, layers.rows.large.chosen()];
        let bytes: Vec<u8> = own.iter().flat_map(|number| number.to_le_bytes()).collect();
        let said = gpu.ring.gather_host(&bytes)?;
        check!(said.len() == world_size * bytes.len(), "{} bytes from all ranks", said.len());
        for (rank, theirs) in said.chunks_exact(bytes.len()).enumerate() {
            check!(theirs == bytes, "rank {rank} has other room for rows and pages, or another cuBLASLt, than {own:?}");
        }
        engram.agree()?;
    }
    gpu.stream.finish()?;
    if world_size > 1 {
        gpu.ring.check()?;
        check!(gpu.ring.vote(true)?, "another rank isn't ready");
    }
    Ok(Answer::Done)
}

/// `Order::Sample`. `sample_from_slots_last_hidden_batch`, and `sample_from_slot_last_hidden` with a mask.
///
/// Each slot's row goes into the first of four streams that are empty otherwise, and is weighed with 1, so that the
/// same norm runs as at the end of a pass.
///
/// For one to four ranks, `world_size`.
pub fn sample_for_world(
    all: &mut Loaded, asked: &[Sampling], masked: Option<Masked>, world_size: usize,
) -> Result<Answer> {
    check!((1..=RANKS).contains(&world_size), "unsupported world_size {world_size}");
    let count = asked.len();
    check!(0 < count && count <= SLOTS, "a token for {count} slots");
    masked.map_or(Ok(()), |masked| masked.check(count))?;
    pause::check_whole(all, asked.iter().map(|of| of.slot))?;
    let Loaded { gpu, weights, slots, pass, layers, passes, .. } = &mut *all;
    let (on, stream, rows) = (gpu.on(), &gpu.stream, &mut layers.rows);
    stream.fill(&mut rows.streams, ..count * 4 * HIDDEN, 0)?;
    for (row, of) in asked.iter().enumerate() {
        let slot = of.slot as usize;
        let to = stream.write(&mut rows.streams, row * 4 * HIDDEN..(row * 4 + 1) * HIDDEN)?;
        stream.copy(to, stream.read(&slots.last, slot * HIDDEN..(slot + 1) * HIDDEN)?)?;
    }
    stream.put(&mut rows.weighed, 0, &passes.first, ..count * 4)?;
    pass.choose_only(count);
    let samples: Vec<_> = asked.iter().map(|of| (of.position, of.sample)).collect();
    let head = &mut passes.head;
    states::norm(on, &weights.norm, rows, 0..count, 0, false)?;
    pass.send_samples(stream, &samples)?;
    if let Some(masked) = masked {
        head.choose_among(on, weights, rows, pass, &slots.faults, count, &passes.masks, masked)?;
    } else {
        head.choose_for_world(on, weights, &rows.input, pass, &slots.faults, count, false, world_size)?;
    }
    head.pack(on, pass, &slots.faults, count, Suspects::None, false)?;
    head.send(on, count)?;
    stream.finish()?;
    let asked: Vec<_> = asked.iter().map(|of| (of.slot as usize, of.position)).collect();
    let bad = if masked.is_some() { head.bad(count)? } else { Vec::new() };
    Ok(tokens(&by_host_for_world(on, weights, slots, head, &asked, &bad, world_size)?))
}

fn tokens(rows: &[Candidate]) -> Answer {
    Answer::Tokens(rows.iter().map(head::token).collect())
}

/// A separate scored reply uses the token or the fault sentinel, then the low and high
/// halves of the original score. Keep the bits even when no token can be used.
fn scored(rows: &[Candidate]) -> Result<Vec<u32>> {
    check!(rows.len() <= crate::pass::FEW, "too many winners");
    let mut words = Vec::with_capacity(3 * rows.len());
    for row in rows {
        let token = match head::token(row) {
            Some(id) if (id as usize) < VOCABULARY => id,
            Some(id) => return Err(Error::new(format!("invalid token {id}"))),
            None => u32::MAX,
        };
        words.extend([token, row.0 as u32, (row.0 >> 32) as u32]);
    }
    Ok(words)
}

/// Mark faults at or before the requested position before exchanging candidates. `bad` are rows of `choose_among`.
pub(crate) fn by_host_for_world<E>(
    on: On<'_>, weights: &Weights<E>, slots: &Slots, head: &Head, asked: &[(usize, u32)], bad: &[bool], world_size: usize,
) -> Result<Vec<Candidate>> {
    gather_for_world(
        on.ring,
        weights.rank,
        world_size,
        head.sent(asked.len())?,
        asked,
        bad,
        |slot| slots.faults.first(slot),
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_for_world(
    ring: &dyn crate::ring::Ring, rank: usize, world_size: usize, mut own: Vec<Candidate>, asked: &[(usize, u32)],
    bad: &[bool],
    first_fault: impl Fn(usize) -> Option<u32>,
) -> Result<Vec<Candidate>> {
    check!(own.len() == asked.len(), "wrong number of candidates");
    check!(bad.is_empty() || bad.len() == own.len(), "wrong number of bad rows");
    for (at, (candidate, &(slot, position))) in own.iter_mut().zip(asked).enumerate() {
        if bad.get(at) == Some(&true) || first_fault(slot).is_some_and(|first| first <= position) {
            candidate.0 = f64::INFINITY.to_bits();
        }
    }
    head::best_by_host_for_world(ring, rank, world_size, &own)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_the_score_even_when_there_is_no_token() {
        let rows = [
            Candidate((-0.0f64).to_bits(), 129279, 0),
            Candidate((-1e300f64).to_bits(), 9, 0),
            Candidate(0x7ff8_0000_0000_0021, 5, 0),
        ];
        assert_eq!(reply(&rows, false).unwrap(), Answer::Tokens(vec![Some(129279), None, None]));
        let answer = reply(&rows, true).unwrap();
        assert_eq!(answer.words(), [
            129279, 0, 0x8000_0000, u32::MAX, 0x8800_759c, 0xfe37_e43c, u32::MAX, 33, 0x7ff8_0000,
        ]);
        assert_eq!(Answer::read(48, &answer.words()).unwrap(), answer);
        assert!(Answer::read(48, &[0, 0, 0, 1]).is_err());
        assert!(Answer::read(48, &[0, 0, 0x7ff0_0000]).is_err());
        assert!(Answer::read(48, &[u32::MAX, 0, 0]).is_err());
        assert!(scored(&[Candidate(0, 129280, 0)]).is_err());
        assert!(scored(&[rows[0]; 193]).is_err());
        assert_eq!(scored(&[rows[0]; 192]).unwrap().len(), 576);
    }

    #[test]
    fn a_slot_fault_goes_to_the_other_ranks_at_its_first_bad_position() {
        struct Ring;
        impl crate::ring::Ring for Ring {
            fn gather_host(&self, sent: &[u8]) -> Result<Vec<u8>> {
                let score = |i| u64::from_le_bytes(sent[i..i + 8].try_into().unwrap());
                assert_eq!(score(0), 0);
                assert_eq!(score(16), f64::INFINITY.to_bits());
                Ok(sent.repeat(RANKS))
            }
        }
        let own = vec![Candidate(0, 7, 0), Candidate(0, 42, 0)];
        let rows = gather_for_world(&Ring, 0, RANKS, own.clone(), &[(9, 50), (2, 127)], &[], |slot| match slot {
            9 => Some(51),
            2 => Some(127),
            _ => unreachable!(),
        }).unwrap();
        assert_eq!(tokens(&rows), Answer::Tokens(vec![Some(7), None]));
        // A row whose numbers were bad before its choice.
        let rows = gather_for_world(&Ring, 0, RANKS, own.clone(), &[(9, 50), (2, 127)], &[false, true], |_| None).unwrap();
        assert_eq!(tokens(&rows), Answer::Tokens(vec![Some(7), None]));
        assert!(gather_for_world(&Ring, 0, RANKS, own, &[(9, 50), (2, 127)], &[true], |_| None).is_err());
    }
}
