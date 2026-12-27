//! The small model that guesses the next tokens of a slot. `src/runtime/30_dspark_window.cuh`, `31_dspark_body.cuh`,
//! `32_dspark_draft.cuh`, those parts of `33_verify.cuh` that it calls, and `stage_dspark_seed` of `37_early_work.cuh`.
//!
//! It has three layers. They see the keys of the slot's last 128 rows, which `window` makes from what the model's last
//! layers were given, and make all guesses at once. Then `rollout` turns these into tokens, one after the other.

mod attention;
mod batch;
mod body;
mod experts;
mod graphs;
mod products;
mod rollout;
mod seed;
mod window;

use crate::check;
use crate::device::{Device, Event};
use crate::engram::{Engram, fours};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Rows;
use crate::layers::attention::Attention;
use crate::model::{HIDDEN, INNER, RANKS, VOCABULARY, WINDOW};
use crate::mover::Loaded;
use crate::orders::{Answer, Drafting, Drafts, Guess};
use crate::pass::{FEW, Pass};
use crate::passes::draft_head::DraftHead;
use crate::slots::{Slots, TAPPED};
use crate::weights::Weights;
use crate::work::{SLOTS, Work};
use batch::{Batch, DEEPEST, ROWS, Shape};
use body::{Body, DraftScratch, DraftWorkspace, With};
use ds41_draft_body::choice::Choice;
use graphs::Graphs;
use mover_exec::tree::StreamPriceCurve;
use rollout::Rollout;
pub use rollout::dspark_1ag_enabled;
pub(crate) use attention::tp2_shard_drafter_enabled;
pub(crate) use seed::SeedMain;
use std::sync::atomic::{AtomicU32, Ordering};
use window::{Row, Taps, Tools, Window};

pub struct Drafter {
    window: Window,
    batch: Batch,
    body: Body,
    rollout: Rollout,
    graphs: Graphs,
    /// Completion fallback if a TP2 draft doesn't publish all its proposals.
    prefetch_done: Option<Event>,
    seam_l2pf: bool,
    /// Standalone scratch for TP1/TP2 `PagedLoaded` (None on TP4 `Loaded`, which borrows `layers.experts`).
    scratch: Option<DraftScratch>,
    /// How many guesses the slot of the last `draft` got, if that had only one and `follow` may still come.
    /// `last_dspark_cont_ctx_`.
    last: Option<usize>,
}

/// Whether `draft_for_world` computes extra 2-branch twin continuations (`shape.after() = 2`).
/// Default OFF on linear paged TP1/TP2 decode (`DS41_DSPARK_TWINS=1` enables tree continuations),
/// eliminating `start_twin` + double Markov `best2_int8` scans & 2x `gather_small` on steps 1..2.
pub fn dspark_twins_enabled() -> bool {
    matches!(
        std::env::var("DS41_DSPARK_TWINS").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn enabled(name: &str) -> bool {
    !matches!(std::env::var(name).ok().as_deref().map(str::trim), Some("0" | "false" | "FALSE" | "no" | "NO"))
}

/// A hint only. The ordinary verifier still fetches the final rows, including
/// any branch, replacement, or continuation chosen after the neural draft.
fn prefetch_draft(
    position: u32,
    anchor: u32,
    before: &[u32],
    steps: &AtomicU32,
    primary: &[AtomicU32],
    mut complete: impl FnMut() -> Result<bool>,
    mut ahead: impl FnMut(&[fours::Four]) -> Result<()>,
) -> Result<()> {
    let mut tokens = Vec::with_capacity(before.len() + 1 + primary.len());
    tokens.extend_from_slice(before);
    tokens.push(anchor);
    let mut sent = 0;
    loop {
        // Batch::fill resets the counter before launch. choice::publish
        // releases each primary token before advancing that counter.
        let done = complete()?;
        let published = (steps.load(Ordering::Acquire) as usize).min(primary.len());
        while sent <= published {
            if sent > 0 {
                let token = primary[sent - 1].load(Ordering::Relaxed);
                if token as usize >= VOCABULARY {
                    return Ok(());
                }
                tokens.push(token);
            }
            let (history, next) = tokens.split_at(tokens.len() - 1);
            if let Some(row) = fours::fours(position + sent as u32, history, next)[0] {
                ahead(&[row])?;
            }
            sent += 1;
        }
        if sent > primary.len() || done {
            return Ok(());
        }
        // Yield the CPU to the two Engram workers between mailbox checks.
        std::thread::sleep(std::time::Duration::from_micros(20));
    }
}

impl Drafter {
    /// `on` has to finish before anybody drafts. Works for TP1–TP4 (`&Weights<E>`, including `PagedExperts`).
    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>) -> Result<Self> {
        if weights.ranks == 2 {
            eprintln!("TP2_SEED_MAIN rank={} mode={:?}", weights.rank, SeedMain::get());
        }
        let scratch = if weights.ranks != RANKS {
            let inner = weights
                .draft
                .layers
                .first()
                .map_or(INNER, |l| l.forward.shared.w2.weight.len() / HIDDEN);
            Some(DraftScratch::new(device, inner)?)
        } else {
            None
        };
        Ok(Self {
            window: Window::new(device)?,
            batch: Batch::new(device)?,
            body: Body::new(device, on, weights)?,
            rollout: Rollout::new(device, on, weights)?,
            graphs: Graphs::default(),
            prefetch_done: if weights.ranks == 2 && enabled("DS41_ENGRAM_PREFETCH") {
                Some(device.event("ev_dspark_prefetch_done")?)
            } else {
                None
            },
            seam_l2pf: weights.ranks == 2 && enabled("DS41_TP2_SEAM_L2PF"),
            scratch,
            last: None,
        })
    }

    /// Something else may have used the memory that the last draft left its rows in.
    pub fn moves_on(&mut self) {
        self.last = None;
    }

    /// `(cached_entries, replays, captures, eager_runs)` for the drafter's CUDA graph cache.
    pub fn graph_stats(&self) -> (usize, u64, u64, u64) {
        self.graphs.stats()
    }

    /// Generic TP1–TP4 neural DSpark drafting for `PagedLoaded` (`Weights<PagedExperts>` or any `Weights<E>`),
    /// using our compiled SM121a `*_1152` kernels on TP2 and standalone `DraftScratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_for_world<E>(
        &mut self,
        on: On<'_>,
        weights: &Weights<E>,
        slots: &mut Slots,
        rows: &mut Rows,
        attention: &Attention,
        engram: &mut Engram,
        draft_head: &DraftHead,
        count: u32,
        drafting: &[Drafting],
    ) -> Result<Drafts> {
        let depth = count as usize;
        check!(0 < depth && depth <= DEEPEST && !drafting.is_empty(), "{count} guesses for {} slots", drafting.len());
        let allow_twins = dspark_twins_enabled();
        let most = ROWS / Shape { drafts: drafting.len(), depth }.length();
        let mut drafts = Drafts::default();
        for some in drafting.chunks(most) {
            let shape = Shape { drafts: some.len(), depth };
            let after = shape.after_for(allow_twins);
            self.run_for_world(on, weights, slots, rows, attention, engram, draft_head, shape, some, allow_twins)?;
            let choices = self.rollout.read(shape.drafts * depth + after)?;
            add(&mut drafts, &choices, shape)?;
        }
        if drafting.len() == 1 {
            let after = Shape { drafts: 1, depth }.after_for(allow_twins);
            let choices = self.rollout.read(depth + after)?;
            (drafts.other, drafts.after) = others(&choices, depth)?;
            drop(choices);
            self.last = Some(depth);
        }
        Ok(drafts)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_for_world<E>(
        &mut self,
        on: On<'_>,
        weights: &Weights<E>,
        its: &mut Slots,
        rows: &mut Rows,
        attention: &Attention,
        engram: &mut Engram,
        head: &DraftHead,
        shape: Shape,
        slots: &[Drafting],
        allow_twins: bool,
    ) -> Result<()> {
        let trace = crate::decode_timing::Trace::begin(on.kernels, on.stream, weights.ranks == 2, shape.depth)?;
        let captures = self.graphs.stats().2;
        let speeds = attention.speeds_of(on.stream, 0)?;
        let mut tools = Tools { on, weights, speeds, rows };
        let mut known = Vec::with_capacity(slots.len());
        let mut missing = Vec::new();
        for one in slots {
            let (position, length) = (one.position, its.length(one.slot as usize));
            check!(position > 0 && position == length, "slot {} doesn't end at {position}", one.slot);
            let of = self.window.known(its, one.slot);
            if of.end != position || of.count == 0 {
                missing.push(Row { slot: one.slot, position: position - 1 });
            }
        }
        self.window.seed_last(&mut tools, its, &missing)?;
        known.extend(slots.iter().map(|one| (*one, self.window.known(its, one.slot))));
        drop(tools);

        let Self { batch, body, rollout, graphs, scratch, .. } = self;
        let scratch = scratch
            .as_mut()
            .ok_or_else(|| crate::error::Error::new("Drafter::draft_for_world requires non-TP4 DraftScratch"))?;
        batch.fill(on.stream, shape, &known)?;
        weights.embed.stage(on, shape.once(), |ids| batch.embedding_ids(ids))?;
        rollout.prepare(on, head, shape)?;
        let after = shape.after_for(allow_twins);
        crate::decode_timing::mark(on.kernels, on.stream, 0, "draft_setup")?;
        graphs.run(on.stream, shape, || {
            batch.send(on, shape)?;
            let speeds = attention.speeds_of(on.stream, 0)?;
            let workspace = scratch.workspace();
            body.run(on, &mut With { weights, speeds, slots: its, rows, workspace, batch }, shape)?;
            crate::decode_timing::mark(on.kernels, on.stream, 0, "draft_body")?;
            rollout.run_with_twins(on, weights, head, rows, batch, shape, allow_twins)?;
            on.side.join(on.stream)
        })?;
        crate::decode_timing::segment(on.stream, 0, "draft_graph")?;
        crate::decode_timing::mark(on.kernels, on.stream, 0, "draft_head")?;
        rollout.fetch(on.stream, shape.drafts * shape.depth + after)?;
        if engram.is_present() {
            if weights.ranks == RANKS || self.seam_l2pf {
                engram.early.read_layer_0(on, weights, weights.rank)?;
            }
            if let (Some(done), [slot]) = (&self.prefetch_done, slots) {
                on.stream.record(done)?;
                let [primary, _, _, steps] = batch.parts_of_mail();
                prefetch_draft(
                    slot.position,
                    slot.token,
                    &its.known[slot.slot as usize].last,
                    &batch.mail[steps.start],
                    &batch.mail[primary][..slot.depth as usize],
                    || on.stream.device().has_reached(done),
                    |rows| engram.ahead_fours(rows),
                )?;
            }
        }
        crate::decode_timing::mark(on.kernels, on.stream, 0, "draft_fetch_seam")?;
        on.stream.finish()?;
        trace.report(weights.rank, "draft", shape.rows(), graphs.stats().2 - captures, None);
        if weights.ranks > 1 {
            on.ring.check()?;
        }
        Ok(())
    }

    /// Seeds the drafter's 128-row window from `Slots::pass_taps` for any `Weights<E>` (TP1–TP4).
    pub fn seed_for_world<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, slots: &mut Slots, rows: &mut Rows, attention: &Attention,
        work: &Work,
    ) -> Result<()> {
        let speeds = attention.speeds_of(on.stream, 0)?;
        let mut tools = Tools { on, weights, speeds, rows };
        self.window.seed(&mut tools, slots, Taps::Pass(0), &rows_of(work).collect::<Vec<_>>())
    }

    /// Notes & flushes prompt tail taps into the drafter's 128-row window for any `Weights<E>` (TP1–TP4).
    #[allow(clippy::too_many_arguments)]
    pub fn seed_prompts_for_world<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, slots: &mut Slots, rows: &mut Rows, attention: &Attention,
        work: &Work, kept: usize, later: bool,
    ) -> Result<()> {
        let total = work.rows();
        check!(0 < kept && kept <= WINDOW.min(total), "the last {kept} of {total} rows");
        let speeds = attention.speeds_of(on.stream, 0)?;
        let mut tools = Tools { on, weights, speeds, rows };
        let tail = if work.parts.len() > 1 && later && total > FEW { total } else { total - kept };
        self.window.note_tail(rows_of(work).skip(tail));
        self.window.note(before_tail(work, tail).into_iter());
        if !later {
            self.window.catch_up(&mut tools, slots)?;
        }
        Ok(())
    }

    /// Flushes any deferred drafter window seeds before a pass or draft for any `Weights<E>`.
    pub fn catch_up_for_world<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, slots: &mut Slots, rows: &mut Rows, attention: &Attention,
    ) -> Result<()> {
        let speeds = attention.speeds_of(on.stream, 0)?;
        let mut tools = Tools { on, weights, speeds, rows };
        self.window.catch_up(&mut tools, slots)
    }

    /// Truncates a slot's drafter window on rollback (after speculative rejection).
    pub fn forget_slot(&mut self, slot: u32, from: u32) -> Result<()> {
        check!((slot as usize) < SLOTS, "there is no slot {slot}");
        self.window.forget(slot, from);
        Ok(())
    }

    /// Stages keys for a speculative verify pass before acceptance is known (`stage_dspark_seed`).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_for_world<E>(
        &mut self, on: On<'_>, weights: &Weights<E>, slots: &mut Slots, pass: &Pass, rows: &mut Rows,
        attention: &Attention, work: &Work,
    ) -> Result<()> {
        let speeds = attention.speeds_of(on.stream, 0)?;
        let mut tools = Tools { on, weights, speeds, rows };
        self.window.stage(&mut tools, slots, pass)?;
        self.window.has_staged(rows_of(work).map(|row| row.position));
        Ok(())
    }

    /// Commits accepted rows from the last speculative pass into the drafter's 128-row window (`Order::Cut`).
    pub fn take_rows_for_world(
        &mut self, on: On<'_>, slots: &mut Slots, rows: &[(u32, u32, u32, u32)],
    ) -> Result<()> {
        check!(rows.iter().all(|&(slot, ..)| (slot as usize) < SLOTS), "there is no such slot");
        let rows = rows.iter().flat_map(|&(slot, first, from, count)| {
            (0..count).map(move |at| (Row { slot, position: from + at }, first + at))
        });
        self.window.take(on, slots, rows)
    }
}

/// `Order::Draft`. `draft_dspark_block`.
pub fn draft(all: &mut Loaded, count: u32, slots: &[Drafting]) -> Result<Answer> {
    let depth = count as usize;
    check!(0 < depth && depth <= DEEPEST && !slots.is_empty(), "{count} guesses for {} slots", slots.len());
    // The original has kernels for up to 256 rows, and goes on with others if there are more. Nobody has seen whether
    // they work, so here such a batch is more than one.
    let most = ROWS / Shape { drafts: slots.len(), depth }.length();
    let mut drafts = Drafts::default();
    for some in slots.chunks(most) {
        let shape = Shape { drafts: some.len(), depth };
        run(all, shape, some)?;
        let choices = all.drafter.rollout.read(shape.drafts * depth + shape.after())?;
        add(&mut drafts, &choices, shape)?;
    }
    if slots.len() == 1 {
        let choices = all.drafter.rollout.read(depth + Shape { drafts: 1, depth }.after())?;
        (drafts.other, drafts.after) = others(&choices, depth)?;
        drop(choices);
        all.drafter.last = Some(depth);
    }
    Ok(Answer::Drafts(drafts))
}

/// A batch of drafts. What they are is in `Rollout::read` after it.
fn run(all: &mut Loaded, shape: Shape, slots: &[Drafting]) -> Result<()> {
    let (window, mut tools, its, _) = windows(all)?;
    let mut known = Vec::with_capacity(slots.len());
    let mut missing = Vec::new();
    for one in slots {
        let (position, length) = (one.position, its.length(one.slot as usize));
        check!(position > 0 && position == length, "slot {} doesn't end at {position}", one.slot);
        let of = window.known(its, one.slot);
        if of.end != position || of.count == 0 {
            missing.push(Row { slot: one.slot, position: position - 1 });
        }
    }
    // Those windows don't end where the draft begins. They get the last row again. `seed_dspark_window`.
    window.seed_last(&mut tools, its, &missing)?;
    known.extend(slots.iter().map(|one| (*one, window.known(its, one.slot))));

    let Loaded { gpu, weights, slots: its, layers, engram, passes, drafter, .. } = all;
    let (on, head) = (gpu.on(), &passes.draft_head);
    let Drafter { batch, body, rollout, graphs, .. } = drafter;
    batch.fill(on.stream, shape, &known)?;
    rollout.prepare(on, head, shape)?;
    graphs.run(on.stream, shape, || {
        batch.send(on, shape)?;
        let speeds = layers.attention.speeds_of(on.stream, 0)?;
        let (rows, workspace) = (&mut layers.rows, DraftWorkspace::from_experts(&mut layers.experts));
        body.run(on, &mut With { weights, speeds, slots: its, rows, workspace, batch }, shape)?;
        rollout.run(on, weights, head, rows, batch, shape)?;
        on.side.join(on.stream)
    })?;
    rollout.fetch(on.stream, shape.drafts * shape.depth + shape.after())?;
    // The next pass begins with these weights.
    engram.early.read_layer_0(on, weights, weights.rank)?;
    on.stream.finish()?;
    on.ring.check()
}

/// `Order::Follow`: guesses that come after another token than the one that the last draft has at place `before`.
/// Everything that the last layer made is still there. `draft_dspark_fork_continuation`.
pub fn follow(all: &mut Loaded, before: u32, token: u32, wanted: u32) -> Result<Answer> {
    let Loaded { gpu, weights, layers, drafter, .. } = all;
    let (on, before, wanted) = (gpu.on(), before as usize, wanted as usize);
    let Drafter { batch, rollout, last, .. } = drafter;
    let depth = last.ok_or_else(|| crate::error::Error::new("the last order wasn't a draft for one slot"))?;
    check!((token as usize) < VOCABULARY, "there is no token {token}");
    check!(before + 1 + wanted <= depth, "{wanted} guesses after place {before} of {depth}");
    batch.begin_with(on.stream, token)?;
    rollout.follow(on, weights, &layers.rows, batch, depth, before, wanted)?;
    rollout.fetch(on.stream, wanted)?;
    on.stream.finish()?;
    on.ring.check()?;
    let mut drafts = Drafts::default();
    for choice in rollout.read(wanted)?.iter() {
        drafts.tokens.push(token_of(choice.token)?);
        drafts.seen.push(choice.p.to_bits());
    }
    Ok(Answer::Drafts(drafts))
}

/// Nobody has chosen a token where the kernel has put -1.
fn token_of(token: i32) -> Result<Option<u32>> {
    check!(token < VOCABULARY as i32, "the drafter has guessed token {token}");
    Ok(u32::try_from(token).ok())
}

/// Takes the guesses of a batch, which has a row for each step, slot by slot. `unpack_top8_draft`.
fn add(to: &mut Drafts, choices: &[Choice], shape: Shape) -> Result<()> {
    for draft in 0..shape.drafts {
        for choice in choices[draft..].iter().step_by(shape.drafts).take(shape.depth) {
            to.tokens.push(token_of(choice.token)?);
            to.sure.push(choice.sure.to_bits());
            to.seen.push(choice.p.to_bits());
        }
    }
    Ok(())
}

/// The second and the third token of each guess for a single slot, and what would come after the second one of the
/// first guess.
fn others(choices: &[Choice], depth: usize) -> Result<(Vec<Guess>, Vec<Guess>)> {
    let guess = |token, chance: f32| -> Result<Guess> {
        let token = token_of(token)?;
        Ok(Guess { token, chance: if token.is_some() { chance.to_bits() } else { 0 } })
    };
    let (guesses, after) = choices.split_at(depth);
    let mut other = Vec::with_capacity(2 * depth);
    for choice in guesses {
        other.extend([guess(choice.second, choice.second_p)?, guess(choice.third, choice.third_p)?]);
    }
    let after = if guesses[0].second < 0 { &[] } else { after };
    let after = after.iter().map(|choice| guess(choice.token, choice.p)).collect::<Result<_>>()?;
    Ok((other, after))
}

/// What makes keys, and what has to go with it.
fn windows(all: &mut Loaded) -> Result<(&mut Window, Tools<'_>, &mut Slots, &Pass)> {
    let Loaded { gpu, weights, slots, pass, layers, drafter, .. } = all;
    let on = gpu.on();
    let speeds = layers.attention.speeds_of(on.stream, 0)?;
    Ok((&mut drafter.window, Tools { on, weights, speeds, rows: &mut layers.rows }, slots, pass))
}

/// The slot and the position of each row of a pass.
fn rows_of(work: &Work) -> impl Iterator<Item = Row> {
    work.parts.iter().flat_map(|part| (part.from..).take(part.len()).map(|position| Row { slot: part.slot, position }))
}

/// Puts the last rows of a pass into the windows of their slots, before anything waits for that pass.
/// `seed_dspark_window_from_taps_dev`.
pub fn seed(all: &mut Loaded, work: &Work) -> Result<()> {
    let (window, mut tools, slots, _) = windows(all)?;
    window.seed(&mut tools, slots, Taps::Pass(0), &rows_of(work).collect::<Vec<_>>())
}

/// The same for a pass with drafts, of which nobody knows yet how many stay. The rows are kept apart until then.
/// `stage_dspark_seed`.
pub fn stage(all: &mut Loaded, work: &Work) -> Result<()> {
    let (window, mut tools, slots, pass) = windows(all)?;
    window.stage(&mut tools, slots, pass)?;
    window.has_staged(rows_of(work).map(|row| row.position));
    Ok(())
}

/// The same for the last 128 rows of each prompt in a pass. If a prompt is alone, the last layers may have had fewer
/// than its rows in this pass: `kept` of them. If `later`, the pass has chosen tokens, which shouldn't wait for this.
/// Then it only notes the rows, and `catch_up` does it. `commit_batched_prefill_dspark_window_locked` in the engine, and
/// `defer_dspark_window_from_batch`.
pub fn seed_prompts(all: &mut Loaded, work: &Work, kept: usize, later: bool) -> Result<()> {
    let rows = work.rows();
    check!(0 < kept && kept <= WINDOW.min(rows), "the last {kept} of {rows} rows");
    let (window, mut tools, slots, _) = windows(all)?;
    // The last rows of the pass have a place of their own. If several prompts with more than a few rows get tokens,
    // ds41-fast doesn't use it.
    let tail = if work.parts.len() > 1 && later && rows > FEW { rows } else { rows - kept };
    window.note_tail(rows_of(work).skip(tail));
    window.note(before_tail(work, tail).into_iter());
    if !later {
        window.catch_up(&mut tools, slots)?;
    }
    Ok(())
}

/// The last 128 rows of each prompt that has some of them before row `tail`, with their places in the pass, which keeps
/// so many of its rows. A prompt that is alone has all of them behind that.
fn before_tail(work: &Work, tail: usize) -> Vec<(Row, u32)> {
    let (mut all, mut first) = (Vec::new(), 0);
    for part in &work.parts {
        let (begin, end) = (first, first + part.len());
        first = end;
        let start = begin.max(end.saturating_sub(WINDOW));
        if work.parts.len() > 1 && start < tail && end <= TAPPED {
            let row = |place: usize| Row { slot: part.slot, position: part.from + (place - begin) as u32 };
            all.extend((start..end).map(|place| (row(place), place as u32)));
        }
    }
    all
}

/// Does what `seed_prompts` and `take_rows` have put off. It comes before the next pass, as that has rows of its own,
/// and before `draft` and copies of a slot's state. `flush_pending_dspark_seed`.
pub fn catch_up(all: &mut Loaded) -> Result<()> {
    let (window, mut tools, slots, _) = windows(all)?;
    window.catch_up(&mut tools, slots)
}

/// The slot has no rows from `from` on any more. What is still to be done for those isn't done, and its window ends
/// there. `truncate_dspark_window_slot` and `reset_dspark_window_slot`.
pub fn forget(all: &mut Loaded, slot: u32, from: u32) -> Result<()> {
    check!((slot as usize) < SLOTS, "there is no slot {slot}");
    all.drafter.window.forget(slot, from);
    Ok(())
}

/// Puts rows of the last pass into the windows of their slots: a slot, its first row in the pass, the position of that,
/// and how many rows. It may only note them, and do it before the next draft. `defer_dspark_window_from_batch`.
pub fn take_rows(all: &mut Loaded, rows: &[(u32, u32, u32, u32)]) -> Result<()> {
    let Loaded { gpu, slots, drafter, .. } = all;
    check!(rows.iter().all(|&(slot, ..)| (slot as usize) < SLOTS), "there is no such slot");
    let rows = rows.iter().flat_map(|&(slot, first, from, count)| {
        (0..count).map(move |at| (Row { slot, position: from + at }, first + at))
    });
    drafter.window.take(gpu.on(), slots, rows)
}

/// A checkpoint of a slot has been made. `checkpoint_slot_state`.
pub fn keep(all: &mut Loaded, slot: u32, number: u32) {
    all.drafter.window.keep(&all.slots, slot, number);
}

/// A slot has the state of a checkpoint. `restore_slot_state`.
pub fn restore(all: &mut Loaded, slot: u32, number: u32) -> Result<()> {
    all.drafter.window.restore(&all.slots, slot, number)
}

/// Nobody needs the checkpoint any more.
pub fn forget_kept(all: &mut Loaded, number: u32) {
    all.drafter.window.forget_kept(number);
}

/// Lockstep integer-only speculative depth cap for TP1–TP4 (`tp_exec/src/lib.rt::dynamic_k_cap`).
/// Enforces `active_reqs * (K + 1) * 6 <= min_layer_cap` when NVMe expert offload is active.
pub const fn dynamic_k_single_pass_cap(active_reqs: u32, min_layer_cap: u32, ceiling_k: u32) -> u32 {
    let max_m = min_layer_cap / 6;
    if active_reqs == 0 || active_reqs > max_m {
        return 0;
    }
    let cap_k = max_m / active_reqs - 1;
    if cap_k < ceiling_k { cap_k } else { ceiling_k }
}

/// Lockstep Q16 dead-row survival cutoff (`DS41_TP2_DEAD_ROWS_TAU`, `tp_exec/src/lib.rt::dead_rows_last_live`).
/// Returns the last live verification row `L in 0..=confs_q16.len()`. Invalid confidences (`> 65536`) fail safe.
pub fn dead_rows_last_live_q16(confs_q16: &[u32], tau_q16: u32, min_live: u32) -> usize {
    const Q16: u64 = 65_536;
    let k = confs_q16.len();
    if tau_q16 == 0 || k == 0 || confs_q16.iter().any(|&c| c as u64 > Q16) {
        return k;
    }
    let min_keep = (min_live as usize).min(k);
    let mut surv = Q16;
    let mut last_live = 0usize;
    for (idx, &p) in confs_q16.iter().enumerate() {
        let r = idx + 1;
        surv = (surv * p as u64) / Q16;
        if r <= min_keep || surv >= tau_q16 as u64 {
            last_live = r;
        } else {
            break;
        }
    }
    last_live
}

/// Default Q16 dead-row survival threshold by world size (`0.25 = 16_384` on TP2, `0.30 = 19_661` on TP1).
pub const fn default_dead_rows_tau_q16(world_size: u8) -> u32 {
    match world_size {
        1 => mover_exec::spec::TP1_DEAD_ROWS_TAU_Q16,
        2 => mover_exec::spec::TP2_DEAD_ROWS_TAU_Q16,
        _ => 0,
    }
}

/// Maximum PLD copy depth by world size (Candidate 90 `copy_drafts_max_drafts`: `23` on TP2–TP4,
/// `15` on TP1 when previous copy held 100%, `5` otherwise).
pub const fn pld_max_k_for_world(world_size: u8, prev_copy_full_hit: bool) -> u32 {
    match world_size {
        1 if prev_copy_full_hit => mover_exec::spec::TP1_COPY_DRAFTS_MAX,
        2..=4 if prev_copy_full_hit => mover_exec::spec::TP2_COPY_DRAFTS_MAX,
        1..=4 => mover_exec::spec::USUAL_DRAFT_DEPTH,
        _ => 0,
    }
}

/// Candidate-90 batch-gated dynamic draft depth (`5 <-> 7`, `MAX_LONG_REQUESTS = 2`).
pub const fn batch_gated_draft_depth(active_reqs: u32, consecutive_full_accepts: u32, max_k: u32) -> u32 {
    mover_exec::spec::batch_gated_draft_depth(active_reqs, consecutive_full_accepts, max_k)
}

/// Effective single-stream policy used both for startup agreement and by each controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct C1Policy {
    pub neural_max_k: u32,
    pub strict_copy: bool,
    pub exact_sam: bool,
    pub joint: bool,
    pub curve: Option<StreamPriceCurve>,
}

impl C1Policy {
    pub fn from_env(world_size: u8) -> Self {
        Self::parse(world_size, |key| std::env::var(key).ok())
    }

    fn parse(world_size: u8, get: impl Fn(&str) -> Option<String>) -> Self {
        let tp2 = |key: &str| world_size == 2 && get(key).as_deref() == Some("1");
        let curve = match get("DS41_STREAM_PRICES").as_deref().map(str::trim) {
            Some("0" | "false" | "FALSE" | "no" | "NO") => None,
            _ if tp2("DS41_TP2_C1_PRICES_V019") => Some(StreamPriceCurve::Tp2V019),
            _ => Some(StreamPriceCurve::Legacy),
        };
        let neural_max_k = get("DS41_TP2_C1_NEURAL_MAX_K")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|k| world_size == 2 && (1..=mover_exec::spec::MAX_SPEC_K).contains(k))
            .unwrap_or(mover_exec::spec::MAX_SPEC_K);
        Self {
            neural_max_k,
            strict_copy: tp2("DS41_TP2_C1_STRICT_COPY"),
            exact_sam: tp2("DS41_TP2_C1_EXACT_SAM"),
            joint: curve.is_some() && tp2("DS41_TP2_C1_JOINT"),
            curve,
        }
    }
}

/// Inputs actually used to cut a neural proposal, before SAM and verifier feedback.
pub enum DraftCut {
    Disabled,
    DeadRows,
    InvalidConfidence,
    Priced {
        world: mover_exec::WorldSize,
        curve: StreamPriceCurve,
        renewal_tps_x1000: u64,
        p_cold_q16: u32,
        calibrated_q16: Vec<u32>,
    },
}

/// Lockstep Prompt-Lookup Decoding (`PLD`, up to `23` copy-drafts on TP2–TP4 / `15` on TP1)
/// + Candidate-90 batch-gated DSpark depth (`5 <-> 7`, `MAX_LONG_REQUESTS = 2`, `dead_rows_tau = 0.25` TP2)
/// + Adaptive 2-Branch `SpecTree` controller backed by our AnTT-proved `mover_exec::{spec, tree}` kernels.
///
/// Zero extra drafter GPU compute for PLD: proposes speculative draft tokens from n-gram
/// suffix lookup, throttles `K` deterministically under NVMe cold-miss pressure (`DynamicKGovernor`),
/// optionally attaches a 2-branch fork (`plan_spec_tree_q16`), and verifies every step with
/// 100% lossless greedy `K=0` equivalence (`verify_speculative_greedy` / `verify_tree_greedy`).
pub struct PldSpecController {
    world: mover_exec::WorldSize,
    pld: mover_exec::spec::PldPlanner,
    sam: mover_exec::sam::SamChainDrafter,
    governor: mover_exec::spec::DynamicKGovernor,
    depth_tracker: mover_exec::spec::SlotDraftDepthTracker,
    dead_rows_cfg: mover_exec::spec::DeadRowsConfig,
    tree_cfg: mover_exec::tree::SpecTreeConfig,
    alt_gov: mover_exec::tree::AltBranchGovernor,
    oco: mover_exec::tree::OcoDepthCalibrator,
    /// Dynamic TP2 neural proposals only. Fixed-K and copy proposals bypass choose_early_stop_k.
    c1_neural_max_k: u32,
    /// Standalone copy skips only. Both ranks decide before entering DSpark.
    c1_strict_copy: bool,
    /// TP2 C=1 may omit structural renaming for both local skips and continuations.
    c1_exact_sam: bool,
    c1_curve: Option<StreamPriceCurve>,
    /// Both ranks arm this on proposal and consume it on observation, including K=0.
    step_curve: StreamPriceCurve,
    /// Lockstep EMA renewal rate in millitokens/s (modeled step time, zero wall-clock jitter).
    renewal_tps_x1000: u64,
    /// Calibrated pre-OCO `q_d` probabilities from the most recent DSpark draft for causal OCO update.
    last_draft_qs_q16: Vec<u32>,
}

impl PldSpecController {
    pub fn new(world_size: u8, avg_resident_cap: u32, min_layer_cap: u32) -> Result<Self> {
        let world = mover_exec::WorldSize::try_from(world_size)
            .map_err(|e| crate::error::Error(e.0))?;
        let mut cfg = mover_exec::spec::DynamicKConfig::for_world(world);
        cfg.avg_resident_cap = avg_resident_cap;
        cfg.min_layer_cap = min_layer_cap;
        let init_tps_x1000 = match world {
            mover_exec::WorldSize::One => 18_000,
            mover_exec::WorldSize::Two => 45_000,
            _ => 80_000,
        };
        let policy = C1Policy::from_env(world_size);
        Ok(Self {
            world,
            c1_curve: policy.curve,
            c1_neural_max_k: policy.neural_max_k,
            c1_strict_copy: policy.strict_copy,
            c1_exact_sam: policy.exact_sam,
            step_curve: StreamPriceCurve::Legacy,
            pld: mover_exec::spec::PldPlanner::new(world),
            sam: mover_exec::sam::SamChainDrafter::new(),
            governor: mover_exec::spec::DynamicKGovernor::new(cfg),
            depth_tracker: mover_exec::spec::SlotDraftDepthTracker::new(),
            dead_rows_cfg: mover_exec::spec::DeadRowsConfig::for_world(world),
            tree_cfg: mover_exec::tree::SpecTreeConfig::for_world(world),
            alt_gov: mover_exec::tree::AltBranchGovernor::new(),
            oco: mover_exec::tree::OcoDepthCalibrator::new(),
            renewal_tps_x1000: init_tps_x1000,
            last_draft_qs_q16: Vec::new(),
        })
    }

    pub fn world(&self) -> mover_exec::WorldSize {
        self.world
    }

    pub fn dead_rows_config(&self) -> mover_exec::spec::DeadRowsConfig {
        self.dead_rows_cfg
    }

    pub fn consecutive_full_accepts(&self) -> u32 {
        self.depth_tracker.consecutive_full_accepts()
    }

    pub fn p_cold_ewma_q16(&self) -> u32 {
        self.governor.p_cold_ewma_q16()
    }

    pub fn accept_prob_q16(&self) -> u32 {
        self.governor.accept_prob_q16()
    }

    /// Resets the per-slot full-accept promotion streak (e.g. on slot reset or fault).
    pub fn reset_streak(&mut self) {
        self.depth_tracker.reset();
    }

    /// Feeds prompt or newly committed tokens into the lockstep PLD & SAM indices.
    pub fn append_tokens(&mut self, tokens: &[u32]) {
        self.pld.append_slice(tokens);
        self.sam.append_slice(tokens);
    }

    /// Truncates the PLD & SAM history on slot rollback so zero rejected speculative tokens leak.
    pub fn truncate_to(&mut self, len: usize) {
        self.pld.truncate_to(len);
        self.sam.truncate_to(len);
    }

    /// Read-only post-DSpark SAM tail chaining (`DS41_SAM_CHAIN=1`, `sam_chain_max=4`, `sam_chain_max_b=2`):
    /// appends up to 4 free suffix continuation tokens onto pruned DSpark drafts using the committed
    /// `SuffixAutomaton` + `SkeletonSam` without mutating any state or running extra GPU draft passes.
    pub fn chain_sam_after_dspark(
        &self,
        active_reqs: u32,
        dspark_tokens: &[u32],
        max_total_k: u32,
    ) -> Vec<u32> {
        self.sam.extend_post_dspark_with_fallback(
            active_reqs,
            dspark_tokens,
            max_total_k,
            self.governor.p_cold_ewma_q16(),
            !(self.c1_exact_sam && active_reqs == 1),
        )
    }

    /// Cross-session copy proposals use the same static gate as a local PLD
    /// hit on TP2 when DS41_TP2_C1_STRICT_COPY=1 is set on both ranks.
    pub fn propose_corpus_skip(
        &self,
        corpus: &mover_exec::sam::CorpusSam,
        active_reqs: u32,
        max_k: u32,
    ) -> Vec<u32> {
        if active_reqs == 0 || max_k < 2 {
            return Vec::new();
        }
        let cap = if active_reqs == 1 {
            max_k.min(mover_exec::sam::CORPUS_SAM_MAX_SKIP_K)
        } else {
            let graph_cap = (mover_exec::spec::MAX_FAST_DECODE_ROWS / active_reqs).saturating_sub(1);
            max_k.min(graph_cap).min(mover_exec::spec::USUAL_DRAFT_DEPTH)
        };
        if self.c1_strict_copy && active_reqs == 1 {
            return corpus.propose_skip_with_match(self.sam.tail_slice(), cap).into_strict_copy(cap);
        }
        corpus.propose_skip(self.sam.tail_slice(), cap)
    }

    /// Read-only cross-session `CorpusSam` post-DSpark tail extension fallback (`match >= 4`).
    pub fn chain_corpus_after_dspark(
        &self,
        corpus: &mover_exec::sam::CorpusSam,
        active_reqs: u32,
        dspark_tokens: &[u32],
        max_total_k: u32,
    ) -> Vec<u32> {
        corpus.extend_post_dspark(
            active_reqs,
            self.sam.tail_slice(),
            dspark_tokens,
            max_total_k,
            self.governor.p_cold_ewma_q16(),
        )
    }

    /// Zero-GPU-cost O(1) `SpecMemory` (`{3, 5, 8}` 2-way N-gram table) cross-session skip fallback.
    pub fn propose_spec_memory_skip(
        &self,
        spec_mem: &mover_exec::sam::SpecMemory,
        active_reqs: u32,
        max_k: u32,
    ) -> Vec<u32> {
        if active_reqs == 0 || max_k < 2 {
            return Vec::new();
        }
        let cap = if active_reqs == 1 {
            max_k.min(mover_exec::sam::SPEC_MEM_MAX_DRAFT_K)
        } else {
            let graph_cap = (mover_exec::spec::MAX_FAST_DECODE_ROWS / active_reqs).saturating_sub(1);
            max_k.min(graph_cap).min(mover_exec::spec::USUAL_DRAFT_DEPTH)
        };
        if self.c1_strict_copy && active_reqs == 1 {
            return spec_mem.propose_skip_with_match(self.sam.tail_slice(), cap).into_strict_copy(cap);
        }
        spec_mem.propose_skip(self.sam.tail_slice(), cap)
    }

    /// Read-only `SpecMemory` post-DSpark tail extension fallback (`{8, 5, 3}` N-gram chain).
    pub fn chain_spec_memory_after_dspark(
        &self,
        spec_mem: &mover_exec::sam::SpecMemory,
        active_reqs: u32,
        dspark_tokens: &[u32],
        max_total_k: u32,
    ) -> Vec<u32> {
        spec_mem.extend_post_dspark(
            active_reqs,
            self.sam.tail_slice(),
            dspark_tokens,
            max_total_k,
            self.governor.p_cold_ewma_q16(),
        )
    }

    /// Confidence-gated DSpark draft depth: caps Candidate-90 `choose_batch_gated_k` by
    /// `early_stop_draft_depth(accept_prob_q16, dead_rows_tau_q16, min_k, base_k)` so low-survival
    /// steps skip GPU rollout steps that `dead_rows` would immediately prune.
    /// For single-stream (`active_reqs == 1`), keeps `min_k = min(base_k, 5)` (`Shape::LEAST = 5`,
    /// which MTP layers 0–1 already execute in parallel) so `C=1` prose is never pre-starved below
    /// `K=5` before per-token `Drafts::sure` (`dead_rows`) inspects the actual step confidences,
    /// subject to the caller's budget and optional `DS41_TP2_C1_NEURAL_MAX_K` cap.
    pub fn choose_early_stop_k(&mut self, active_reqs: u32, max_k: u32, enable_early_stop: bool) -> u32 {
        let max_k = if active_reqs == 1 {
            self.step_curve = self.c1_curve.unwrap_or_default();
            max_k.min(self.c1_neural_max_k)
        } else {
            self.step_curve = StreamPriceCurve::Legacy;
            max_k
        };
        let base_k = self.choose_batch_gated_k(active_reqs, max_k);
        let min_k = if active_reqs == 1 {
            base_k.min(mover_exec::spec::USUAL_DRAFT_DEPTH)
        } else {
            2
        };
        if !enable_early_stop || base_k <= min_k {
            return base_k;
        }
        mover_exec::sam::early_stop_draft_depth(
            self.governor.accept_prob_q16(),
            self.dead_rows_cfg.tau_q16,
            min_k,
            base_k,
        )
    }

    /// Updates resident capacity bounds after lockstep `Order::Warm` cap agreement.
    pub fn update_resident_caps(&mut self, avg_cap: u32, min_layer_cap: u32) {
        self.governor.update_resident_caps(avg_cap, min_layer_cap);
    }

    /// Bound all verification rows, including a possible sibling, before pruning.
    pub fn c1_verify_limit(&self, max_rows: usize) -> usize {
        let cfg = self.governor.config();
        if !cfg.enforce_single_pass_cap || max_rows == 0 {
            return max_rows;
        }
        1 + mover_exec::spec::single_pass_k_cap(1, cfg.min_layer_cap, (max_rows - 1) as u32).0 as usize
    }

    /// Extracts the trained DSpark confidence probability (`Drafts::sure` = `o.conf` from
    /// `rt_dspark_confidence_step_kernel`, matching `ds41-fast` `out_conf` in `32_dspark_draft.cuh:25`)
    /// as Q16, falling back to raw softmax `Drafts::seen` (`o.p_top1`) only when `sure` is absent
    /// or negative sentinel (`-1.0`). Returns `Q16_ONE + 1` fail-safe sentinel on invalid floats.
    fn draft_conf_q16(drafts: &Drafts, idx: usize) -> u32 {
        if let Some(&bits) = drafts.sure.get(idx) {
            let c = f32::from_bits(bits);
            if c.is_finite() && (0.0..=1.0).contains(&c) {
                return (c * mover_exec::spec::Q16_ONE as f32).round() as u32;
            }
        }
        if let Some(&bits) = drafts.seen.get(idx) {
            let p = f32::from_bits(bits);
            if p.is_finite() && (0.0..=1.0).contains(&p) {
                return (p * mover_exec::spec::Q16_ONE as f32).round() as u32;
            }
            return mover_exec::spec::Q16_ONE + 1;
        }
        mover_exec::spec::Q16_ONE
    }

    /// Computes strictly causal pre-L0 dead verification row cutoff using the world's default
    /// Candidate-90 threshold (`0.25` TP2, `0.30` TP1) adjusted by `p_cold_q16`.
    pub fn dead_rows_last_live(&self, confs_q16: &[u32], p_cold_q16: u32) -> usize {
        mover_exec::spec::compute_dead_rows_plan_q16(confs_q16, self.dead_rows_cfg, p_cold_q16, false)
            .last_live_k as usize
    }

    /// Prunes low-survival tail drafts from a neural `DSpark` proposal using the trained confidence
    /// head (`Drafts::sure` = `o.conf`, with `Drafts::seen` fallback) BEFORE launching the 40-layer
    /// target verify pass, eliminating wasted cold NVMe misses on truly dead tail rows while
    /// preserving live prose drafts and `K=0` exactness.
    pub fn prune_dspark_drafts(&self, drafts: &Drafts, p_cold_q16: u32) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(drafts.tokens.len());
        let mut confs_q16 = Vec::with_capacity(drafts.tokens.len());
        for (idx, tok) in drafts.tokens.iter().enumerate() {
            let Some(id) = *tok else { break };
            tokens.push(id);
            confs_q16.push(Self::draft_conf_q16(drafts, idx));
        }
        let last_live = self.dead_rows_last_live(&confs_q16, p_cold_q16);
        tokens.truncate(last_live);
        tokens
    }

    /// Prunes a neural `DSpark` proposal for `active_reqs`:
    /// - On `active_reqs == 1` with `DS41_STREAM_PRICES=1` (default ON): feeds DSpark's trained
    ///   per-token confidence head (`Drafts::sure` = `o.conf`, with `Drafts::seen` fallback) into
    ///   the per-request bounded `OcoDepthCalibrator` + silicon-calibrated Dinkelbach renewal
    ///   pricing. `DS41_TP2_C1_PRICES_V019=1` opts dynamic TP2 steps into the v0.19 row cost.
    /// - On `active_reqs > 1` or `DS41_STREAM_PRICES=0`: falls back cleanly to `prune_dspark_drafts`.
    pub fn prune_dspark_drafts_adaptive(&mut self, drafts: &Drafts, active_reqs: u32, p_cold_q16: u32) -> Vec<u32> {
        self.prune_dspark_drafts_observed(drafts, active_reqs, p_cold_q16, |_| {})
    }

    /// The ordinary specialization drops the already-computed vector with no extra
    /// copies or runtime logging switch. An audit can retain it even when K is zero.
    pub fn prune_dspark_drafts_observed(
        &mut self,
        drafts: &Drafts,
        active_reqs: u32,
        p_cold_q16: u32,
        observe: impl FnOnce(DraftCut),
    ) -> Vec<u32> {
        if active_reqs != 1 || self.c1_curve.is_none() {
            self.last_draft_qs_q16.clear();
            observe(DraftCut::DeadRows);
            return self.prune_dspark_drafts(drafts, p_cold_q16);
        }
        let mut tokens = Vec::with_capacity(drafts.tokens.len());
        let mut raw_qs = Vec::with_capacity(drafts.tokens.len());
        let mut cal_qs = Vec::with_capacity(drafts.tokens.len());
        for (idx, tok) in drafts.tokens.iter().enumerate() {
            let Some(id) = *tok else { break };
            tokens.push(id);
            let conf = Self::draft_conf_q16(drafts, idx);
            if conf > mover_exec::spec::Q16_ONE {
                // Invalid sentinel -> fail-safe keep all drafts alive.
                self.last_draft_qs_q16.clear();
                observe(DraftCut::InvalidConfidence);
                return drafts.tokens.iter().take_while(|t| t.is_some()).flatten().copied().collect();
            }
            raw_qs.push(conf);
            cal_qs.push(self.oco.calibrate_q_q16(idx, conf));
        }
        let keep = mover_exec::tree::select_stream_prices_k_with_curve(
            &cal_qs,
            self.world,
            p_cold_q16,
            self.renewal_tps_x1000,
            self.step_curve,
        );
        observe(DraftCut::Priced {
            world: self.world,
            curve: self.step_curve,
            renewal_tps_x1000: self.renewal_tps_x1000,
            p_cold_q16,
            calibrated_q16: cal_qs,
        });
        raw_qs.truncate(keep);
        self.last_draft_qs_q16 = raw_qs;
        tokens.truncate(keep);
        tokens
    }

    /// Updates lockstep EMA renewal rate (millitokens/s) and bounded OCO depth calibration
    /// strictly from committed outcomes and deterministic silicon-calibrated step latency (zero wall clock).
    fn observe_renewal_and_oco(
        &mut self,
        emitted_tokens: usize,
        primary_hits: usize,
        verify_rows: u32,
        telemetry: mover_exec::PagingTelemetry,
    ) {
        if !self.last_draft_qs_q16.is_empty() {
            self.oco.observe_outcome(&self.last_draft_qs_q16, primary_hits);
            self.last_draft_qs_q16.clear();
        }
        let dk_cfg = self.governor.config();
        let ver_us = std::mem::take(&mut self.step_curve).verify_step_us(
            self.world,
            verify_rows.saturating_sub(1) as usize,
            telemetry.p_cold_q16,
        );
        let draft_us = if verify_rows > 1 {
            dk_cfg.draft_pass_us as u64 + (verify_rows as u64 - 1) * dk_cfg.draft_depth_us as u64
        } else {
            0
        };
        let step_us = (ver_us + draft_us).max(1_000);
        let inst_mtps = ((emitted_tokens.max(1) as u64) * 1_000_000_000 / step_us).clamp(5_000, 250_000);
        // EMA decay 0.125 (1/8) for smooth, strictly lockstep integer renewal tracking.
        self.renewal_tps_x1000 = (self.renewal_tps_x1000 * 7 + inst_mtps) / 8;
    }

    /// Returns the lockstep `DynamicKGovernor` speculative depth `K` for this step, bounded by
    /// single-pass residency cap and cold-miss pressure.
    pub fn choose_k(&mut self, active_reqs: u32, max_k: u32) -> u32 {
        self.governor.choose_k(active_reqs, max_k).chosen_k
    }

    /// Returns the Candidate-90 batch-gated dynamic draft depth (`5 <-> 7`, `MAX_LONG_REQUESTS = 2`):
    /// - Promotes to `7` only after 2 consecutive full accepts AND `active_reqs <= 2`, keeping
    ///   `C = 3..=8` strictly `<= 5` so multi-stream decode fits inside the 48-row CUDA-graph tier.
    /// - For single-stream (`active_reqs == 1`): never lets `DynamicKGovernor` pre-starve `proposed_k`
    ///   below `USUAL_DRAFT_DEPTH (5)` (bounded only by `max_k` and `single_pass_k_cap`), because
    ///   `Shape::LEAST = 5` already runs MTP-0/1 on 5 rows and per-token post-draft pruning
    ///   (`prune_dspark_drafts_adaptive` / `dead_rows`) inspects the actual `Drafts::sure` confidences
    ///   before launching the 40-layer verify pass.
    pub fn choose_batch_gated_k(&mut self, active_reqs: u32, max_k: u32) -> u32 {
        let streak = self.depth_tracker.consecutive_full_accepts();
        let chosen = self.governor.choose_k_batch_gated(active_reqs, streak, max_k).chosen_k;
        if active_reqs == 1 && max_k > 0 {
            let cfg = self.governor.config();
            let capped = max_k.min(mover_exec::spec::MAX_SPEC_K);
            let single_cap = if cfg.enforce_single_pass_cap {
                mover_exec::spec::single_pass_k_cap(1, cfg.min_layer_cap, capped).0
            } else {
                capped
            };
            let floor = mover_exec::spec::USUAL_DRAFT_DEPTH.min(single_cap);
            chosen.max(floor)
        } else {
            chosen
        }
    }

    /// Proposes up to `K` speculative draft tokens via PLD:
    /// - For `active_reqs == 1`: unlocks Candidate-90 `copy_drafts_max_drafts` (`23` TP2–TP4, `15` TP1)
    ///   when the previous copy held 100%, bounded by single-pass residency cap and `remaining_room`.
    /// - For `active_reqs >= 2`: bounded by `DynamicKGovernor` and the 48-row fast CUDA-graph tier.
    pub fn propose_pld(&mut self, active_reqs: u32, remaining_room: u32) -> Vec<u32> {
        if active_reqs == 0 || remaining_room == 0 {
            return Vec::new();
        }
        let room = if active_reqs == 1 {
            let cfg = self.governor.config();
            let copy_cap = self.pld.max_k();
            let (layer_cap, _, _) = if cfg.enforce_single_pass_cap {
                mover_exec::spec::single_pass_k_cap(1, cfg.min_layer_cap, copy_cap)
            } else {
                (copy_cap, false, false)
            };
            layer_cap.min(remaining_room)
        } else {
            let graph_cap = (mover_exec::spec::MAX_FAST_DECODE_ROWS / active_reqs).saturating_sub(1);
            let cap = self.choose_k(active_reqs, mover_exec::spec::USUAL_DRAFT_DEPTH).min(graph_cap);
            cap.min(remaining_room)
        };
        if room == 0 {
            return Vec::new();
        }
        if self.c1_strict_copy && active_reqs == 1 {
            // Require exact suffix evidence. The structural SAM can propose
            // renamed continuations, which have no exact match length.
            return self.pld.propose(room).into_strict_copy(room);
        }
        let sam_toks = self
            .sam
            .propose_standalone_with_fallback(room as usize, !(self.c1_exact_sam && active_reqs == 1));
        if !sam_toks.is_empty() {
            return sam_toks;
        }
        self.pld.propose(room).tokens
    }

    /// Proposes a multi-fork hot-path `MultiForkTree` (`1..=3` concurrent branches on `p_cold <= 0.05`,
    /// `<= 1` branch on warmer steps) at zero extra GPU draft pass cost:
    /// - Collects competitive top-2 and top-3 candidates from `Drafts::other` across all uncertain depths
    ///   (`p1 <= 0.80`, `p_cand >= 0.15`),
    /// - Extends the highest-value candidate up to `BRANCH = 3` tokens via read-only `SamChainDrafter` + `CorpusSam`,
    /// - Filters via pure-integer Q16 throughput planner `plan_multi_fork_q16`.
    pub fn propose_c1_multi_fork(
        &self,
        raw_drafts: &Drafts,
        pruned_primary: &[u32],
        corpus: Option<&mover_exec::sam::CorpusSam>,
        telemetry: mover_exec::PagingTelemetry,
        max_total_rows: usize,
    ) -> Result<Option<mover_exec::tree::MultiForkTree>> {
        if pruned_primary.is_empty() || 1 + pruned_primary.len() + 1 > max_total_rows {
            return Ok(None);
        }
        let to_q16 = |bits: u32| -> u32 {
            let p = f32::from_bits(bits);
            if p.is_finite() && (0.0..=1.0).contains(&p) {
                (p * mover_exec::spec::Q16_ONE as f32).round() as u32
            } else {
                0
            }
        };
        let mut raw_confs_q16 = Vec::with_capacity(pruned_primary.len());
        let mut raw_p1_q16 = Vec::with_capacity(pruned_primary.len());
        let mut primary_confs_q16 = Vec::with_capacity(pruned_primary.len());
        for idx in 0..pruned_primary.len() {
            let conf = Self::draft_conf_q16(raw_drafts, idx).min(mover_exec::spec::Q16_ONE);
            let p1 = raw_drafts.seen.get(idx).map(|&b| to_q16(b)).unwrap_or(conf);
            let (q_cal, _) = mover_exec::tree::calibrated_opt_tree_probs_q16(conf, p1, 0, idx);
            raw_confs_q16.push(conf);
            raw_p1_q16.push(p1);
            primary_confs_q16.push(q_cal);
        }
        // Preserve confident K >= 5 linear chains (`prod(conf) >= 0.40`, `ds41_c1_opt_tree.hpp`)
        // so full 5/5 accepts promote to `K = 7` without paying sibling row overhead.
        if mover_exec::tree::keep_shipped_linear_chain(&raw_confs_q16) {
            return Ok(None);
        }

        let mut cands: Vec<mover_exec::tree::MultiForkCandidate> = Vec::new();
        for fork_at in 0..pruned_primary.len() {
            if primary_confs_q16[fork_at] > 52_429 {
                continue; // primary already > 0.80 calibrated acceptance probability
            }
            for rank_off in 0..2usize {
                let Some(guess) = raw_drafts.other.get(2 * fork_at + rank_off) else {
                    continue;
                };
                let Some(alt0) = guess.token else {
                    continue;
                };
                if alt0 == pruned_primary[fork_at] {
                    continue;
                }
                let p_alt_raw = to_q16(guess.chance);
                if !self.alt_gov.allow_fork(p_alt_raw) {
                    continue; // tightened p2 >= 0.25 floor + online EMA alt_hit_rate governor
                }
                let (_, s_cal) = mover_exec::tree::calibrated_opt_tree_probs_q16(
                    raw_confs_q16[fork_at],
                    raw_p1_q16[fork_at],
                    p_alt_raw,
                    fork_at,
                );
                let mut toks = vec![alt0];
                let mut confs = vec![s_cal.max(1)];
                // Prefer DSpark's real neural twin continuations (`Drafts::after` when DS41_DSPARK_TWINS=1)
                // at `(fork_at == 0, rank_off == 0)`, falling back to read-only SAM / CorpusSam.
                if fork_at == 0 && rank_off == 0 && !raw_drafts.after.is_empty() {
                    for g in raw_drafts.after.iter().take(2) {
                        if let Some(t) = g.token {
                            toks.push(t);
                            confs.push(to_q16(g.chance).max(1));
                        } else {
                            break;
                        }
                    }
                }
                if toks.len() == 1 {
                    // Try read-only SAM / CorpusSam continuation (up to 2 extra tokens for potential Branch 0).
                    let mut prefix = Vec::with_capacity(fork_at + 1);
                    prefix.extend_from_slice(&pruned_primary[..fork_at]);
                    prefix.push(alt0);
                    let max_total = (prefix.len() + 2) as u32;
                    let mut ext = self.chain_sam_after_dspark(1, &prefix, max_total);
                    if ext.is_empty() {
                        if let Some(cs) = corpus {
                            ext = cs.extend_post_dspark(
                                1,
                                self.sam.tail_slice(),
                                &prefix,
                                max_total,
                                self.governor.p_cold_ewma_q16(),
                            );
                        }
                    }
                    for tok in ext.into_iter().take(2) {
                        toks.push(tok);
                        confs.push(42_598);
                    }
                }
                cands.push(mover_exec::tree::MultiForkCandidate { fork_at, tokens: toks, confs_q16: confs });
            }
        }
        if cands.is_empty() {
            return Ok(None);
        }
        let dk_cfg = self.governor.config();
        mover_exec::tree::plan_multi_fork_q16(
            pruned_primary,
            &primary_confs_q16,
            &cands,
            self.tree_cfg,
            &dk_cfg,
            telemetry,
            max_total_rows,
        )
        .map_err(|e| crate::error::Error(e.0))
    }

    /// Proposes a zero-extra-draft-pass 2-branch `c1_tree` (`SpecTree`) using DSpark's already-computed
    /// 2nd-best candidate (`Drafts::other`) at the first uncertain depth (`p1 <= 0.80`, `p2 >= 0.15`),
    /// optionally extended to `1..=3` tokens via read-only `SamChainDrafter`, and gated by pure-integer
    /// Q16 throughput economics (`plan_spec_tree_q16`).
    pub fn propose_c1_tree_alt(
        &self,
        raw_drafts: &Drafts,
        pruned_primary: &[u32],
        telemetry: mover_exec::PagingTelemetry,
        max_total_rows: usize,
    ) -> Result<Option<(mover_exec::tree::SpecTree, mover_exec::tree::SpecTreePlanDecision)>> {
        if pruned_primary.is_empty() || 1 + pruned_primary.len() + 1 > max_total_rows {
            return Ok(None);
        }
        let to_q16 = |bits: u32| -> u32 {
            let p = f32::from_bits(bits);
            if p.is_finite() && (0.0..=1.0).contains(&p) {
                (p * mover_exec::spec::Q16_ONE as f32).round() as u32
            } else {
                0
            }
        };
        let mut raw_confs_q16 = Vec::with_capacity(pruned_primary.len());
        let mut raw_p1_q16 = Vec::with_capacity(pruned_primary.len());
        let mut primary_confs_q16 = Vec::with_capacity(pruned_primary.len());
        for idx in 0..pruned_primary.len() {
            let conf = Self::draft_conf_q16(raw_drafts, idx).min(mover_exec::spec::Q16_ONE);
            let p1 = raw_drafts.seen.get(idx).map(|&b| to_q16(b)).unwrap_or(conf);
            let (q_cal, _) = mover_exec::tree::calibrated_opt_tree_probs_q16(conf, p1, 0, idx);
            raw_confs_q16.push(conf);
            raw_p1_q16.push(p1);
            primary_confs_q16.push(q_cal);
        }
        if mover_exec::tree::keep_shipped_linear_chain(&raw_confs_q16) {
            return Ok(None);
        }
        // Find the first uncertain depth where DSpark's 2nd-best token is competitive.
        let mut best_fork: Option<(usize, u32, u32)> = None;
        for fork_at in 0..pruned_primary.len() {
            let p1 = primary_confs_q16[fork_at];
            if p1 > 52_429 {
                continue; // primary already > 0.80 calibrated acceptance probability
            }
            let Some(second) = raw_drafts.other.get(2 * fork_at) else {
                continue;
            };
            let Some(alt0) = second.token else {
                continue;
            };
            if alt0 == pruned_primary[fork_at] {
                continue;
            }
            let p2_raw = to_q16(second.chance);
            if self.alt_gov.allow_fork(p2_raw) {
                let (_, s_cal) = mover_exec::tree::calibrated_opt_tree_probs_q16(
                    raw_confs_q16[fork_at],
                    raw_p1_q16[fork_at],
                    p2_raw,
                    fork_at,
                );
                best_fork = Some((fork_at, alt0, s_cal.max(1)));
                break;
            }
        }
        let Some((fork_at, alt0, p2_q16)) = best_fork else {
            return Ok(None);
        };
        let alt_room = (max_total_rows.saturating_sub(1 + pruned_primary.len())).min(crate::branches::BRANCH as usize);
        if alt_room == 0 {
            return Ok(None);
        }
        let mut alt_tokens = vec![alt0];
        let mut alt_confs_q16 = vec![p2_q16];
        if alt_room > 1 {
            // Walk read-only SAM along `[...history, primary[..fork_at], alt0]` for up to 2 free alt tokens.
            let mut prefix = Vec::with_capacity(fork_at + 1);
            prefix.extend_from_slice(&pruned_primary[..fork_at]);
            prefix.push(alt0);
            let max_total = (prefix.len() + alt_room - 1) as u32;
            let ext = self.chain_sam_after_dspark(1, &prefix, max_total);
            for tok in ext.into_iter().take(alt_room - 1) {
                alt_tokens.push(tok);
                alt_confs_q16.push(42_598); // conservative 0.65 continuation prior
            }
        }
        let (tree, decision) =
            self.plan_tree(pruned_primary, &primary_confs_q16, fork_at, &alt_tokens, &alt_confs_q16, telemetry)?;
        if decision.use_fork && tree.has_fork() && tree.alt.len() <= crate::branches::BRANCH as usize {
            Ok(Some((tree, decision)))
        } else {
            Ok(None)
        }
    }

    /// Plans a compact 2-branch speculative tree (`SpecTree`) using pure integer Q16 throughput
    /// economics (`plan_spec_tree_q16`). Falls back to a linear chain whenever cold-miss rate is high
    /// or the alt branch does not beat linear throughput by `min_gain_bps`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_tree(
        &self,
        primary: &[u32],
        primary_confs_q16: &[u32],
        fork_at: usize,
        alt_candidate: &[u32],
        alt_confs_q16: &[u32],
        telemetry: mover_exec::PagingTelemetry,
    ) -> Result<(mover_exec::tree::SpecTree, mover_exec::tree::SpecTreePlanDecision)> {
        let dk_cfg = self.governor.config();
        mover_exec::tree::plan_spec_tree_q16(
            primary,
            primary_confs_q16,
            fork_at,
            alt_candidate,
            alt_confs_q16,
            self.tree_cfg,
            &dk_cfg,
            telemetry,
        )
        .map_err(|e| crate::error::Error(e.0))
    }

    /// Feeds live per-step paging telemetry into `DynamicKGovernor` on `K=0` / empty-draft steps
    /// so `p_cold_ewma_q16` and `k0_probe` stay current even when no speculative drafts were proposed.
    pub fn observe_telemetry(&mut self, telemetry: mover_exec::PagingTelemetry) {
        self.governor.observe_step(telemetry, 0, 0, 1, None);
        self.alt_gov.tick_non_fork_step();
        self.observe_renewal_and_oco(1, 0, 1, telemetry);
    }

    /// Verifies linear drafts against target winners (`target_winners[0..=drafts.len()]`) with
    /// AnTT-proved greedy `K=0` exactness, updates PLD, `DynamicKGovernor`, renewal rate & OCO state,
    /// and appends committed tokens to the PLD history.
    pub fn verify_linear_and_observe(
        &mut self,
        drafts: &[u32],
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
    ) -> Result<mover_exec::spec::VerifyOutcome> {
        self.verify_linear_with_neural_prefix(drafts, target_winners, eos, max_left, telemetry, drafts.len())
    }

    /// The prefix length is a decision shared by both ranks. The leader's private
    /// confidence array cannot determine the depth of the next collective.
    fn observe_depth(&mut self, telemetry: mover_exec::PagingTelemetry, proposed: u32, accepted: u32) {
        if proposed > 0 {
            self.depth_tracker.observe(proposed, accepted);
        }
        self.governor.observe_step(telemetry, accepted, proposed, 1, None);
    }

    /// Score only the DSpark prefix for depth decisions. Copied suffixes still
    /// count toward actual output, verification cost, and the committed history.
    pub fn verify_linear_with_neural_prefix(
        &mut self,
        drafts: &[u32],
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
        neural: usize,
    ) -> Result<mover_exec::spec::VerifyOutcome> {
        if neural > drafts.len() {
            return Err(crate::error::Error("neural prefix exceeds the verified draft".into()));
        }
        let outcome = mover_exec::spec::verify_speculative_greedy(
            drafts,
            target_winners,
            drafts.len() as u32,
            eos,
            max_left,
        )
        .map_err(|e| crate::error::Error(e.0))?;
        self.pld.observe_pld_outcome(drafts.len() as u32, outcome.accepted_drafts);
        self.observe_depth(telemetry, neural as u32, outcome.accepted_drafts.min(neural as u32));
        self.alt_gov.tick_non_fork_step();
        self.observe_renewal_and_oco(
            outcome.emitted.len(),
            outcome.accepted_drafts as usize,
            1 + drafts.len() as u32,
            telemetry,
        );
        self.pld.append_slice(&outcome.emitted);
        self.sam.append_slice(&outcome.emitted);
        Ok(outcome)
    }

    /// Verifies a multi-fork `MultiForkTree` (`1..=4` branches) with AnTT-proved greedy `K=0` exactness
    /// and zero cross-branch state leakage, updating governor, PLD, SAM, renewal rate & OCO state.
    pub fn verify_multi_fork_and_observe(
        &mut self,
        tree: &mover_exec::tree::MultiForkTree,
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
    ) -> mover_exec::tree::MultiForkVerifyOutcome {
        self.verify_multi_fork_with_neural_prefix(tree, target_winners, eos, max_left, telemetry, None)
    }

    /// A matching alternate does not make the primary neural choice correct.
    pub fn verify_multi_fork_with_neural_prefix(
        &mut self,
        tree: &mover_exec::tree::MultiForkTree,
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
        neural: Option<usize>,
    ) -> mover_exec::tree::MultiForkVerifyOutcome {
        let outcome = mover_exec::tree::verify_multi_fork_greedy(tree, target_winners, eos, max_left);
        let proposed = tree.primary.len() as u32;
        self.pld.observe_pld_outcome(proposed, outcome.accepted_drafts as u32);
        // The saved confidences describe the primary only. A winning sibling
        // proves a miss at the fork, and says nothing about later primary rows.
        let attempts = neural.unwrap_or(tree.primary.len()).min(tree.primary.len());
        let primary_hits = outcome
            .winning_branch
            .map_or(outcome.accepted_drafts, |b| tree.branches[b].fork_at)
            .min(attempts);
        let depth_hits = if neural.is_some() { primary_hits } else { outcome.accepted_drafts };
        self.observe_depth(telemetry, attempts as u32, depth_hits as u32);
        if tree.has_forks() {
            self.alt_gov.observe_fork_outcome(outcome.winning_branch.is_some());
        } else {
            self.alt_gov.tick_non_fork_step();
        }
        self.observe_renewal_and_oco(outcome.tokens.len(), primary_hits, tree.total_rows() as u32, telemetry);
        self.pld.append_slice(&outcome.tokens);
        self.sam.append_slice(&outcome.tokens);
        outcome
    }

    /// Verifies a 2-branch `SpecTree` against target winners with AnTT-proved greedy `K=0` exactness
    /// and zero cross-branch state leakage, updating governor, PLD, renewal rate & OCO state.
    pub fn verify_tree_and_observe(
        &mut self,
        tree: &mover_exec::tree::SpecTree,
        target_winners: &[Option<u32>],
        eos: Option<u32>,
        max_left: usize,
        telemetry: mover_exec::PagingTelemetry,
    ) -> mover_exec::tree::TreeVerifyOutcome {
        let outcome = mover_exec::tree::verify_tree_greedy(tree, target_winners, eos, max_left);
        let proposed = tree.primary.len() as u32;
        self.pld.observe_pld_outcome(proposed, outcome.accepted_drafts as u32);
        self.depth_tracker.observe(proposed, outcome.accepted_drafts as u32);
        self.governor.observe_step(telemetry, outcome.accepted_drafts as u32, proposed, 1, None);
        if tree.has_fork() {
            self.alt_gov.observe_fork_outcome(outcome.taken_alt);
        } else {
            self.alt_gov.tick_non_fork_step();
        }
        let primary_hits = if outcome.taken_alt { tree.fork_at } else { outcome.accepted_drafts };
        self.observe_renewal_and_oco(outcome.tokens.len(), primary_hits, tree.total_rows() as u32, telemetry);
        self.pld.append_slice(&outcome.tokens);
        self.sam.append_slice(&outcome.tokens);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_c1_policy_ignores_inactive_and_invalid_overrides() {
        let default = C1Policy::parse(2, |_| None);
        assert_eq!(default.neural_max_k, mover_exec::spec::MAX_SPEC_K);
        assert!(!default.joint);
        let joint = C1Policy::parse(2, |key| (key == "DS41_TP2_C1_JOINT").then(|| "1".to_owned()));
        assert_eq!(joint, C1Policy { joint: true, ..default });
        assert_eq!(default.curve, Some(StreamPriceCurve::Legacy));
        for value in ["", "0", "9", "invalid", "8"] {
            assert_eq!(default, C1Policy::parse(2, |key| (key == "DS41_TP2_C1_NEURAL_MAX_K").then(|| value.into())));
        }
        let options = |key: &str| {
            Some(
                match key {
                    "DS41_TP2_C1_NEURAL_MAX_K" => " 5 ",
                    _ => "1",
                }
                .to_owned(),
            )
        };
        for world in [1, 3, 4] {
            assert_eq!(default, C1Policy::parse(world, options));
        }
        let active = C1Policy::parse(2, options);
        assert_eq!(active.neural_max_k, 5);
        assert!(active.strict_copy && active.exact_sam && active.joint);
        assert_eq!(active.curve, Some(StreamPriceCurve::Tp2V019));
        for value in ["0", " false ", "NO"] {
            let disabled =
                C1Policy::parse(2, |key| if key == "DS41_STREAM_PRICES" { Some(value.into()) } else { options(key) });
            assert_eq!(disabled, C1Policy { curve: None, joint: false, ..active });
        }
    }

    #[test]
    fn draft_prefetch_tracks_published_prefix_and_stops_at_completion() {
        let steps = AtomicU32::new(0);
        let primary = [11, 12, 13, 14].map(AtomicU32::new);
        let mut seen = Vec::new();
        let mut polls = 0;
        prefetch_draft(
            3,
            10,
            &[7, 8, 9],
            &steps,
            &primary,
            || {
                steps.store([0, 2, 3][polls], Ordering::Release);
                polls += 1;
                Ok(polls == 3)
            },
            |rows| {
                seen.extend_from_slice(rows);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, [[10, 9, 8, 7], [11, 10, 9, 8], [12, 11, 10, 9], [13, 12, 11, 10]]);
    }

    #[test]
    fn draft_prefetch_skips_unknown_context_and_stops_at_missing_token() {
        let primary = [11, 12, 13, u32::MAX, 15].map(AtomicU32::new);
        let mut seen = Vec::new();
        prefetch_draft(
            10,
            10,
            &[],
            &AtomicU32::new(5),
            &primary,
            || Ok(true),
            |rows| {
                seen.extend_from_slice(rows);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, [[13, 12, 11, 10]]);
    }

    #[test]
    fn pld_spec_controller_proposes_and_verifies_losslessly() {
        let mut ctrl = PldSpecController::new(2, 262, 231).unwrap();
        ctrl.c1_strict_copy = false;
        ctrl.append_tokens(&[10, 20, 30, 35, 40, 50, 60, 10, 20, 30, 35]);
        let drafts = ctrl.propose_pld(1, 3);
        assert_eq!(drafts, vec![40, 50, 60]);
        let tel = mover_exec::PagingTelemetry {
            layer_hits: 40,
            layer_misses: 0,
            p_cold_q16: 0,
        };
        let out = ctrl
            .verify_linear_and_observe(&drafts, &[Some(40), Some(50), Some(99), Some(100)], None, 16, tel)
            .unwrap();
        assert_eq!(out.emitted, vec![40, 50, 99]);
        assert_eq!(out.accepted_drafts, 2);
        assert_eq!(out.kept_rows, 3);
    }

    #[test]
    fn exact_sam_preserves_literal_matches_and_batched_fallback() {
        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        ctrl.c1_strict_copy = false;
        let hist = [100, 200, 300, 200, 100, 300, 200, 100, 999];
        let renamed = [10, 20, 30, 20, 10];
        ctrl.append_tokens(&hist);
        ctrl.c1_exact_sam = false;
        assert_eq!(ctrl.chain_sam_after_dspark(1, &renamed, 8), [30, 20, 10]);
        ctrl.c1_exact_sam = true;
        assert!(ctrl.chain_sam_after_dspark(1, &renamed, 8).is_empty());
        assert_eq!(ctrl.chain_sam_after_dspark(2, &renamed, 8), [30, 20, 10]);
        assert_eq!(ctrl.chain_sam_after_dspark(1, &hist[..5], 8), [300, 200, 100]);
        ctrl.append_tokens(&renamed);
        assert!(ctrl.propose_pld(1, 3).is_empty());
        ctrl.c1_exact_sam = false;
        assert_eq!(ctrl.propose_pld(1, 3), [30, 20, 10]);
        ctrl.c1_exact_sam = true;
        ctrl.truncate_to(hist.len());
        ctrl.append_tokens(&hist[..5]);
        assert_eq!(ctrl.propose_pld(1, 3), [300, 200, 100]);
        for world in [1, 3, 4] {
            assert!(!PldSpecController::new(world, 267, 192).unwrap().c1_exact_sam);
        }
    }

    #[test]
    fn strict_copy_scopes_skips_to_tp2_single_stream_and_committed_history() {
        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        let weak = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5];
        ctrl.append_tokens(&weak);
        ctrl.c1_strict_copy = false;
        assert_eq!(ctrl.propose_pld(1, 5), [6, 7, 8, 9, 10]);
        ctrl.c1_strict_copy = true;
        assert!(ctrl.propose_pld(1, 5).is_empty());
        assert!(!ctrl.propose_pld(2, 5).is_empty());
        let mut corpus = mover_exec::sam::CorpusSam::new();
        corpus.append_turn_committed(&weak[..10]);
        let mut mem = mover_exec::sam::SpecMemory::new();
        mem.ingest_committed(&weak[..10]);
        assert!(ctrl.propose_corpus_skip(&corpus, 1, 5).is_empty());
        assert!(ctrl.propose_spec_memory_skip(&mem, 1, 5).is_empty());

        // Both ranks learn the correction from the verifier. The discarded
        // neural suffix must never become part of the next copy lookup.
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        for is_leader in [true, false] {
            let mut rank = PldSpecController::new(2, 267, 192).unwrap();
            rank.c1_strict_copy = true;
            rank.append_tokens(&weak);
            assert!(rank.propose_pld(1, 4).is_empty());
            if is_leader {
                // Only the leader prunes neural proposals before broadcasting.
                let draft = Drafts {
                    tokens: vec![Some(99), Some(98)],
                    sure: vec![1.0f32.to_bits(); 2],
                    ..Drafts::default()
                };
                assert_eq!(rank.prune_dspark_drafts_adaptive(&draft, 1, 0), [99, 98]);
            }
            let result = rank
                .verify_linear_and_observe(&[99, 98], &[Some(6), Some(7), Some(8)], None, 8, hot)
                .unwrap();
            assert_eq!(result.emitted, [6]);
            assert_eq!(rank.propose_pld(1, 4), [7, 8, 9, 10]);
        }
        for world in [1, 3, 4] {
            let other = PldSpecController::new(world, 267, 192).unwrap();
            assert!(!other.c1_strict_copy);
        }
    }

    #[test]
    fn c1_verify_limit_includes_the_anchor_and_updates_with_residency() {
        let mut ctrl = PldSpecController::new(2, 267, 36).unwrap();
        assert_eq!(ctrl.c1_verify_limit(0), 0);
        assert_eq!(ctrl.c1_verify_limit(8), 6);
        assert_eq!(ctrl.c1_verify_limit(3), 3);
        ctrl.update_resident_caps(267, 42);
        assert_eq!(ctrl.c1_verify_limit(8), 7);
    }

    #[test]
    fn tp2_c1_neural_limits_are_scoped_to_one_dynamic_step() {
        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        ctrl.c1_strict_copy = false;
        ctrl.c1_curve = Some(StreamPriceCurve::Tp2V019);
        ctrl.c1_neural_max_k = 5;
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        let drafts = [10, 11, 12, 13, 14];
        let winners = [Some(10), Some(11), Some(12), Some(13), Some(14), Some(15)];
        for _ in 0..2 {
            ctrl.verify_linear_and_observe(&drafts, &winners, None, 32, hot)
                .unwrap();
        }
        // Fixed K bypasses choose_early_stop_k. Multi-stream still promotes to seven.
        assert_eq!(ctrl.step_curve, StreamPriceCurve::Legacy);
        assert_eq!(ctrl.choose_early_stop_k(2, 7, false), 7);
        assert_eq!(ctrl.step_curve, StreamPriceCurve::Legacy);
        assert_eq!(ctrl.choose_early_stop_k(1, 7, false), 5);
        assert_eq!(ctrl.step_curve, StreamPriceCurve::Tp2V019);
        let previous = ctrl.renewal_tps_x1000;
        ctrl.observe_telemetry(hot);
        assert_eq!(ctrl.renewal_tps_x1000, (previous * 7 + 1_000_000_000 / 35_280) / 8);
        assert_eq!(ctrl.step_curve, StreamPriceCurve::Legacy);
        ctrl.append_tokens(&[10, 20, 30, 35, 40, 50, 60, 61, 62, 63, 10, 20, 30, 35]);
        assert_eq!(ctrl.propose_pld(1, 6), vec![40, 50, 60, 61, 62, 63]);
        assert_eq!(ctrl.step_curve, StreamPriceCurve::Legacy);
    }

    #[test]
    fn priced_audit_preserves_the_full_calibrated_vector_before_feedback() {
        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        ctrl.c1_curve = Some(StreamPriceCurve::Tp2V019);
        ctrl.c1_neural_max_k = 5;
        ctrl.renewal_tps_x1000 = 42_000;
        let proposal = Drafts {
            tokens: (10..15).map(Some).collect(),
            sure: vec![0.72f32.to_bits(); 5],
            ..Drafts::default()
        };
        // Match the Python fixture. The first proposal bypasses the dynamic depth choice.
        for (expected, keep) in [(StreamPriceCurve::Legacy, 5), (StreamPriceCurve::Tp2V019, 3)] {
            if expected == StreamPriceCurve::Tp2V019 {
                ctrl.choose_early_stop_k(1, 5, false);
            }
            let mut recorded = None;
            let tokens = ctrl.prune_dspark_drafts_observed(&proposal, 1, 6554, |d| recorded = Some(d));
            let Some(DraftCut::Priced {
                world,
                curve,
                renewal_tps_x1000,
                p_cold_q16,
                calibrated_q16,
            }) = recorded
            else {
                panic!("expected a priced step");
            };
            assert_eq!((world, curve), (mover_exec::WorldSize::Two, expected));
            assert_eq!((renewal_tps_x1000, p_cold_q16), (42_000, 6554));
            assert_eq!(calibrated_q16, [47186; 5]);
            assert_eq!(tokens.len(), keep);
            assert_eq!(ctrl.last_draft_qs_q16.len(), keep);
        }
        ctrl.observe_telemetry(mover_exec::PagingTelemetry::from_counts(40, 0));
        let mut recorded = None;
        let traced = ctrl.prune_dspark_drafts_observed(&proposal, 1, 0, |d| recorded = Some(d));
        let Some(DraftCut::Priced { calibrated_q16, .. }) = recorded else {
            panic!()
        };
        assert!(calibrated_q16[0] < 47186);
        assert_eq!(&calibrated_q16[1..], &[47186; 4]);
        assert_eq!(traced, ctrl.prune_dspark_drafts_adaptive(&proposal, 1, 0));
    }

    #[test]
    fn tp2_c1_reprices_dynamic_drafts_only() {
        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        ctrl.c1_curve = Some(StreamPriceCurve::Tp2V019);
        ctrl.c1_neural_max_k = 5;
        ctrl.renewal_tps_x1000 = 42_000;
        let prop = Drafts {
            tokens: vec![Some(10), Some(11), Some(12), Some(13), Some(14)],
            sure: vec![0.72f32.to_bits(); 5],
            ..Drafts::default()
        };
        assert_eq!(ctrl.prune_dspark_drafts_adaptive(&prop, 1, 6_554).len(), 5);
        ctrl.choose_early_stop_k(1, 5, false);
        assert_eq!(ctrl.prune_dspark_drafts_adaptive(&prop, 1, 6_554), vec![10, 11, 12]);
    }

    #[test]
    fn neural_feedback_uses_the_shared_prefix_even_when_a_copy_misses() {
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        let guesses = [10, 11, 12, 13, 14, 15, 16, 17];
        let winners = [10, 11, 12, 13, 14, 90, 91, 92, 93].map(Some);
        let mut ranks = [0, 1].map(|_| PldSpecController::new(2, 270, 192).unwrap());
        for (rank, ctrl) in ranks.iter_mut().enumerate() {
            ctrl.c1_neural_max_k = 8;
            for round in 1..=2 {
                if rank == 0 {
                    ctrl.last_draft_qs_q16 = vec![60_000; 5];
                }
                let out = ctrl
                    .verify_linear_with_neural_prefix(&guesses, &winners, None, 9, hot, 5)
                    .unwrap();
                assert_eq!(out.emitted, [10, 11, 12, 13, 14, 90]);
                assert_eq!(ctrl.consecutive_full_accepts(), round);
                let before = ctrl.accept_prob_q16();
                let copies = ctrl
                    .verify_linear_with_neural_prefix(&guesses, &winners, None, 9, hot, 0)
                    .unwrap();
                assert_eq!(copies.emitted, out.emitted);
                assert_eq!(ctrl.consecutive_full_accepts(), round);
                assert_eq!(ctrl.accept_prob_q16(), before);
            }
            assert_eq!(ctrl.choose_batch_gated_k(1, 8), 7);
            assert!(
                ctrl.verify_linear_with_neural_prefix(&guesses, &winners, None, 9, hot, 9)
                    .is_err()
            );
        }
        assert_eq!(ranks[0].accept_prob_q16(), ranks[1].accept_prob_q16());
    }

    #[test]
    fn matching_a_sibling_does_not_credit_the_wrong_neural_winner() {
        use mover_exec::tree::{MultiForkTree, TreeBranch};
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        let mut ctrl = PldSpecController::new(2, 270, 192).unwrap();
        let tree = MultiForkTree::new(
            vec![1, 2, 3, 4, 5],
            vec![TreeBranch {
                fork_at: 4,
                tokens: vec![6],
            }],
            16,
        )
        .unwrap();
        let winners = [1, 2, 3, 4, 6, 99, 7].map(Some);
        let out = ctrl.verify_multi_fork_with_neural_prefix(&tree, &winners, None, 9, hot, Some(5));
        assert_eq!(out.tokens, [1, 2, 3, 4, 6, 7]);
        assert_eq!(out.accepted_drafts, 5);
        assert_eq!(out.winning_branch, Some(0));
        assert_eq!(ctrl.consecutive_full_accepts(), 0);
    }

    #[test]
    fn multi_fork_oco_stops_at_divergence_while_renewal_counts_the_whole_branch() {
        use mover_exec::tree::{MultiForkTree, TreeBranch};
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        let tree = MultiForkTree::new(
            vec![10, 11, 12, 13, 14],
            vec![TreeBranch {
                fork_at: 3,
                tokens: vec![20, 21],
            }],
            8,
        )
        .unwrap();
        let mut primary = PldSpecController::new(2, 270, 192).unwrap();
        let mut sibling = PldSpecController::new(2, 270, 192).unwrap();
        primary.last_draft_qs_q16 = vec![32_768; 5];
        sibling.last_draft_qs_q16 = vec![32_768; 5];
        let winners = [10, 11, 12, 13, 14, 99, 21, 99].map(Some);
        primary.verify_multi_fork_and_observe(&tree, &winners, None, 9, hot);
        let winners = [10, 11, 12, 20, 14, 99, 21, 99].map(Some);
        let out = sibling.verify_multi_fork_and_observe(&tree, &winners, None, 9, hot);
        assert_eq!(out.tokens, [10, 11, 12, 20, 21, 99]);
        assert_eq!(out.accepted_drafts, 5);
        assert_eq!(sibling.consecutive_full_accepts(), 1);
        assert_eq!(sibling.accept_prob_q16(), primary.accept_prob_q16());
        assert_eq!(sibling.renewal_tps_x1000, primary.renewal_tps_x1000);
        assert!(primary.oco.calibrate_q_q16(4, 32_768) > 32_768);
        assert!(sibling.oco.calibrate_q_q16(2, 32_768) > 32_768);
        assert!(sibling.oco.calibrate_q_q16(3, 32_768) < 32_768);
        assert_eq!(sibling.oco.calibrate_q_q16(4, 32_768), 32_768);
        assert!(sibling.last_draft_qs_q16.is_empty());
    }

    #[test]
    fn two_branch_oco_marks_a_root_alternate_as_one_primary_miss() {
        let hot = mover_exec::PagingTelemetry::from_counts(40, 0);
        let mut ctrl = PldSpecController::new(2, 270, 192).unwrap();
        let tree = mover_exec::tree::SpecTree::with_fork(vec![10, 11], 0, vec![20], 8).unwrap();
        ctrl.last_draft_qs_q16 = vec![32_768; 2];
        let winners = [20, 11, 12, 99].map(Some);
        let out = ctrl.verify_tree_and_observe(&tree, &winners, None, 9, hot);
        assert!(out.taken_alt);
        assert_eq!(out.tokens, [20, 99]);
        assert_eq!(out.accepted_drafts, 1);
        assert!(ctrl.oco.calibrate_q_q16(0, 32_768) < 32_768);
        assert_eq!(ctrl.oco.calibrate_q_q16(1, 32_768), 32_768);
    }

    #[test]
    fn pld_spec_controller_candidate90_policies() {
        assert_eq!(default_dead_rows_tau_q16(2), 16_384);
        assert_eq!(default_dead_rows_tau_q16(1), 19_661);
        assert_eq!(pld_max_k_for_world(2, false), 5);
        assert_eq!(pld_max_k_for_world(2, true), 23);
        assert_eq!(pld_max_k_for_world(1, true), 15);

        let mut ctrl = PldSpecController::new(2, 267, 192).unwrap();
        let tel = mover_exec::PagingTelemetry { layer_hits: 40, layer_misses: 0, p_cold_q16: 0 };
        // Exercise the legacy policy independently of any experimental environment overrides.
        ctrl.c1_curve = Some(StreamPriceCurve::Legacy);
        ctrl.c1_neural_max_k = mover_exec::spec::MAX_SPEC_K;
        // Two consecutive full 5-draft accepts unlock depth 7 for C<=2 while keeping C>=3 at <=5.
        for _ in 0..2 {
            let d = [10u32, 11, 12, 13, 14];
            let w = [Some(10), Some(11), Some(12), Some(13), Some(14), Some(15)];
            let out = ctrl.verify_linear_and_observe(&d, &w, None, 32, tel).unwrap();
            assert_eq!(out.accepted_drafts, 5);
        }
        assert_eq!(ctrl.consecutive_full_accepts(), 2);
        assert_eq!(ctrl.choose_batch_gated_k(1, 7), 7);
        assert_eq!(ctrl.choose_batch_gated_k(2, 7), 7);
        for c in 3..=8u32 {
            assert!(ctrl.choose_batch_gated_k(c, 7) <= 5);
        }

        // Pre-L0 dead-row pruning truncates low-survival tail drafts (tau = 0.25 on TP2).
        let prop = Drafts {
            tokens: vec![Some(10), Some(11), Some(12), Some(13), Some(14)],
            sure: vec![],
            seen: [0.9f32, 0.8, 0.2, 0.9, 0.9].map(f32::to_bits).to_vec(),
            other: vec![],
            after: vec![],
        };
        // surv[1]=0.9 >= 0.25, surv[2]=0.72 >= 0.25, surv[3]=0.144 < 0.25 -> prunes to 2 drafts!
        assert_eq!(ctrl.prune_dspark_drafts(&prop, 0), vec![10, 11]);

        // Regression test (#424): even under elevated cold miss pressure (25% cold) and misses,
        // C=1 never starves proposed_k below USUAL_DRAFT_DEPTH (5), and stream-priced pruning on
        // realistic prose confidences (`Drafts::sure = 0.72`, `seen = 0.50`) keeps K >= 4 at 10% cold.
        let cold_tel = mover_exec::PagingTelemetry::from_counts(30, 10);
        for _ in 0..8 {
            let d = [10u32, 11, 12, 13, 14];
            let w = [Some(10), Some(99), Some(99), Some(99), Some(99), Some(99)];
            let _ = ctrl.verify_linear_and_observe(&d, &w, None, 32, cold_tel).unwrap();
        }
        assert_eq!(ctrl.choose_batch_gated_k(1, 7), 5);
        assert_eq!(ctrl.choose_early_stop_k(1, 7, true), 5);
        let prose_prop = Drafts {
            tokens: vec![Some(10), Some(11), Some(12), Some(13), Some(14)],
            sure: [0.72f32; 5].map(f32::to_bits).to_vec(),
            seen: [0.50f32; 5].map(f32::to_bits).to_vec(),
            other: vec![],
            after: vec![],
        };
        assert!(ctrl.prune_dspark_drafts_adaptive(&prose_prop, 1, 6_554).len() >= 4);
    }

    fn choice(token: i32, second: i32, third: i32) -> Choice {
        Choice {
            token,
            second,
            sure: 0.5,
            p: 0.25,
            second_p: 0.125,
            gap: 1.0,
            switched: 0,
            count: 16,
            flags: 0,
            score_gap: 1.0,
            third,
            third_p: 0.0625,
            zeros: [0; 2],
        }
    }

    /// The slots, the first and the last position and place of each run of rows.
    fn before(prompts: &[(u32, usize)], tail: usize) -> Vec<(u32, u32, u32, u32, u32)> {
        let part = |&(slot, rows): &(u32, usize)| crate::work::Rows {
            slot, from: 7, tokens: vec![1; rows], drafts: Vec::new(), tables: Default::default(), same: [0; 4],
        };
        let work = Work { copies: Vec::new(), kind: 1, from: 0, to: 40, parts: prompts.iter().map(part).collect() };
        let rows = before_tail(&work, tail);
        let runs = rows.chunk_by(|a, b| a.0.slot == b.0.slot && a.1 + 1 == b.1);
        runs.map(|run| {
            let (first, last) = (run[0], run[run.len() - 1]);
            (first.0.slot, first.0.position, last.0.position, first.1, last.1)
        }).collect()
    }

    #[test]
    fn a_prompt_that_is_alone_has_all_its_last_rows_at_the_end() {
        for rows in [1, 128, 2048, 5000] {
            assert!(before(&[(3, rows)], rows - WINDOW.min(rows)).is_empty(), "{rows} rows");
        }
    }

    #[test]
    fn each_prompt_of_a_pass_gives_its_last_rows() {
        let two = [(3, 300), (5, 40)];
        assert_eq!(before(&two, 340), [(3, 179, 306, 172, 299), (5, 7, 46, 300, 339)]);
        // The second one is all in the tail, and the first one only in part.
        assert_eq!(before(&two, 212), [(3, 179, 306, 172, 299)]);
        // Nobody keeps the rows past 2048.
        assert_eq!(before(&[(3, 300), (5, 1800)], 2100), [(3, 179, 306, 172, 299)]);
    }

    #[test]
    fn guesses_go_slot_by_slot() {
        let choices: Vec<Choice> = (0..6).map(|token| choice(token, -1, -1)).collect();
        let mut drafts = Drafts::default();
        add(&mut drafts, &choices, Shape { drafts: 2, depth: 3 }).unwrap();
        assert_eq!(drafts.tokens, [0, 2, 4, 1, 3, 5].map(Some));
        assert_eq!((drafts.sure[5], drafts.seen[5]), (0.5f32.to_bits(), 0.25f32.to_bits()));
        assert!(drafts.other.is_empty() && drafts.after.is_empty());
        assert!(add(&mut drafts, &[choice(VOCABULARY as i32, 1, 1)], Shape { drafts: 1, depth: 1 }).is_err());
    }

    #[test]
    fn one_slot_gets_other_tokens_too() {
        let choices = [choice(1, 2, -1), choice(3, -1, -1), choice(7, 0, 0), choice(8, 0, 0)];
        let (other, after) = others(&choices, 2).unwrap();
        let guess = |token, chance: f32| Guess { token, chance: chance.to_bits() };
        assert_eq!(other, [guess(Some(2), 0.125), guess(None, 0.0), guess(None, 0.0), guess(None, 0.0)]);
        assert_eq!(after, [guess(Some(7), 0.25), guess(Some(8), 0.25)]);
        let (_, after) = others(&[choice(1, -1, -1), choice(7, 0, 0)], 1).unwrap();
        assert_eq!(after, []);
    }
}
