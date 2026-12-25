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
mod window;

use crate::check;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::model::{VOCABULARY, WINDOW};
use crate::mover::Loaded;
use crate::orders::{Answer, Drafting, Drafts, Guess};
use crate::pass::{FEW, Pass};
use crate::slots::{Slots, TAPPED};
use crate::weights::Weights;
use crate::work::{SLOTS, Work};
use batch::{Batch, DEEPEST, ROWS, Shape};
use body::{Body, With};
use ds41_draft_body::choice::Choice;
use graphs::Graphs;
use rollout::Rollout;
use window::{Row, Taps, Tools, Window};

pub struct Drafter {
    window: Window,
    batch: Batch,
    body: Body,
    rollout: Rollout,
    graphs: Graphs,
    /// How many guesses the slot of the last `draft` got, if that had only one and `follow` may still come.
    /// `last_dspark_cont_ctx_`.
    last: Option<usize>,
}

impl Drafter {
    /// `on` has to finish before anybody drafts.
    pub fn new(device: &Device, on: On<'_>, weights: &Weights) -> Result<Self> {
        Ok(Self {
            window: Window::new(device)?,
            batch: Batch::new(device)?,
            body: Body::new(device, on, weights)?,
            rollout: Rollout::new(device, on, weights)?,
            graphs: Graphs::default(),
            last: None,
        })
    }

    /// Something else may have used the memory that the last draft left its rows in.
    pub fn moves_on(&mut self) {
        self.last = None;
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
        let (rows, experts) = (&mut layers.rows, &mut layers.experts);
        body.run(on, &mut With { weights, speeds, slots: its, rows, experts, batch }, shape)?;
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

/// Maximum PLD copy depth by world size (`DS41_C1_PLD_MAX_K=8` on TP2/TP3/TP4 when previous copy held 100%).
pub const fn pld_max_k_for_world(world_size: u8, prev_copy_full_hit: bool) -> u32 {
    match world_size {
        2..=4 if prev_copy_full_hit => 8,
        1..=4 => 5,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
