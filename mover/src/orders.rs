//! What the engine orders, what the mover answers, and the words of both. The table in `mover/README.md` has the words
//! too, for the side that is in Rattle.
//!
//! An order is a kind, and words that depend on it. `words.rs` says how they are read. Each order gets one answer, and
//! the next order comes only after that.

use crate::check;
use crate::error::{Error, Result};
use crate::pictures::{PATCH, Size};
use crate::work::{LONGEST, SLOTS};
use crate::words::{ABSENT, Reader, count, put_list, put_text, put_wide};

/// How many words the mask of a row has: a bit for each token.
pub const MASK: usize = crate::model::VOCABULARY.div_ceil(32);

/// So many rows draw again in one order. `kMaxMaskedRows`.
pub const MOST_AGAIN: usize = 8;

/// How to choose a token from the logits. `SampleParams`. The temperature is the bits of a float.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    pub seed: u64,
    pub temperature: u32,
}

/// What a pass has to know of a part beside its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    /// How long the whole prompt is, or 0 if the slot writes already. `prompt_total_len`.
    pub prompt: u32,
    pub sample: Sample,
}

/// One slot that drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafting {
    pub slot: u32,
    /// Its last token, and the position of that.
    pub token: u32,
    pub position: u32,
    /// How many drafts it needs. It gets as many as the others, and those past this are not checked.
    pub depth: u32,
    pub sample: Sample,
}

/// A slot goes back to a length. `WireTruncateItem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub slot: u32,
    pub length: u32,
    /// How many of its rows in the last pass stay. The state after the last of them becomes the slot's, and they go
    /// into the drafter's window.
    pub rows: u32,
}

/// Another choice for the token after `depth` drafts, in a slot of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Branch {
    pub slot: u32,
    pub depth: u32,
    pub length: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampling {
    pub slot: u32,
    pub position: u32,
    pub sample: Sample,
}

/// A row that gives a token once more. It is a row of the last pass, or none for the state after the last row of its slot.
/// `MaskedRow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Again {
    pub row: Option<u32>,
    pub slot: u32,
    pub position: u32,
    pub sample: Sample,
}

/// A row whose logits are weighed. `own` is the token that it gave, if that may come. `top_p` and `min_p` are the bits of
/// floats, and 0 for `top_k` or `min_p` is no limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weighing {
    pub again: Again,
    pub own: Option<u32>,
    pub top_p: u32,
    pub top_k: u32,
    pub min_p: u32,
}

/// What a filter needs to know of a row's logits. A chance is a whole number: `ahead` is how much all tokens before one have
/// together. The engine finds the row's token with it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weighed {
    /// Some number of the row isn't finite.
    pub faulty: bool,
    /// How much all tokens have together that `top_k` and `min_p` leave.
    pub total: u64,
    /// How much stands ahead of `own`, if they leave it.
    pub own: Option<u64>,
    /// The token with the best score of those that the whole filter leaves.
    pub best: Option<Best>,
}

/// `next` is how much stands ahead of the first token with a better score, or more than all have together if there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Best {
    pub token: u32,
    pub ahead: u64,
    pub next: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// The first order, and only that: opens the GPU, loads the weights, and makes all buffers. `Ds41Tp4Runtime::init`.
    Load {
        rank: u32,
        /// The most rows of a pass: 16384, or 8192 if memory is short. `max_batch_tokens`.
        rows: u32,
        pages: u32,
        /// Pages of a slab. They are mapped together.
        slab: u32,
        /// Whether to compare the weights with their checksums.
        checks: bool,
        pack: String,
    },
    /// Puts memory behind slabs, and zeros into it. `Full` if there isn't enough, and then nothing has changed.
    Map { slabs: Vec<u32> },
    Unmap { slabs: Vec<u32> },
    /// Runs each kernel once, so that the first request doesn't wait for that. `prewarm_prefill_cluster_agreed`.
    Warm,
    /// A pass, or the layers of one. `forward_tokens`.
    Run {
        /// Whether a few rows of a prompt run with the kernels for many. `set_next_force_prefill_class`.
        as_many: bool,
        /// Whether it runs as if a picture were in it. `chunk_vision_class`.
        as_shown: bool,
        /// One for each part.
        asked: Vec<Asked>,
        /// The words that rank 0 wrote for all ranks. `Tables::follow` reads them.
        work: Vec<u32>,
    },
    /// Same work as Run, retaining the score for each physical winner.
    RunScored { as_many: bool, as_shown: bool, asked: Vec<Asked>, work: Vec<u32> },
    /// `draft_dspark_block`. All slots get `count` drafts.
    Draft { count: u32, slots: Vec<Drafting> },
    /// More guesses after the last `Draft`, as if it had guessed `token` at place `before`. That was for one slot, and
    /// since then there were no other orders but `Map`, `Unmap`, `Experts` and this one.
    /// `draft_dspark_fork_continuation`.
    Follow { before: u32, token: u32, wanted: u32 },
    /// Ends the check of drafts. `exec_worker_truncate_locked`.
    Cut { slots: Vec<Cut> },
    /// Gives slots the state that another one had at `base`. `prepare_fork_slots`.
    Branch { slot: u32, base: u32, branches: Vec<Branch> },
    /// One branch, or none, becomes the slot's own text. `finish_fork_slots`.
    Join { slot: u32, winner: Option<u32>, kept: u32 },
    /// Copies what a slot has beside its pages into the host's memory, under a number. `checkpoint_slot_state`.
    Keep { slot: u32, length: u32, number: u32 },
    /// `restore_slot_state`.
    Restore { slot: u32, length: u32, number: u32 },
    Forget { numbers: Vec<u32> },
    /// Slots start over. `reset_slot`.
    Reset { slots: Vec<u32> },
    /// A slot has the first `kept` tokens' pages from another one, and runs again from `from` on for the rest of its
    /// state. `arm_prefix_resume`.
    Replay { slot: u32, from: u32, kept: u32 },
    /// Chooses a token from the state after a slot's last row. `sample_from_slots_last_hidden_batch`.
    Sample { slots: Vec<Sampling> },
    /// Tokens that will run soon, so that their Engram rows are read from the disk by then.
    Ahead { slot: u32, from: u32, tokens: Vec<u32> },
    /// The last order.
    Stop,
    /// Which experts the rows of the last pass got, after a decode pass of up to 64 rows. Only rank 0 has them: it
    /// reads them after each such pass. The others say that there are none, for as many rows. The planner of branches
    /// goes by it. `get_last_tetris_row_eids`.
    Experts,
    /// Rank 0 makes the rows of a picture, and all ranks keep them under a number. `patches` are the bits of floats: for
    /// each patch its numbers, one row of patches after the other. `Full` if a rank has no memory for the rows, and then
    /// nothing has changed. `encode_span_from_host_patches`.
    Look { number: u32, size: Size, patches: Vec<u32> },
    /// A picture is in the text of a slot from a position on. That holds until all of its rows have run, or until the
    /// slot goes back or starts over. `VisionInjectDesc`.
    Place { slot: u32, from: u32, number: u32 },
    /// Nobody needs these pictures any more.
    Drop { numbers: Vec<u32> },
    /// These rows draw again, and only what their masks allow. `masks` has `MASK` words for each, one after the other. Token
    /// `n` may come if bit `n % 32` of word `n / 32` is 1. `sample_rows_masked`.
    Redraw { rows: Vec<Again>, masks: Vec<u32> },
    /// What the logits of these rows say to their filters. There is a mask for each, or none for all. Rank 0 has the logits
    /// of all tokens then, and the others say zeros. `gather_row_logits`.
    Weigh { rows: Vec<Weighing>, masks: Vec<u32> },
    /// Two orders or more, one after the other. All but the last are such that are only ever answered with `Done`, and the
    /// answer is that of the last one. So the engine doesn't wait for answers with nothing in them. The C++ sends some of
    /// these with the next command too: `prepare_fork`, `cut` and the look ahead of `CMD_FORWARD`.
    Row { orders: Vec<Order> },
}

/// Whether an order of this kind is only ever answered with `Done`, on all ranks alike: `Cut`, `Branch`, `Join`, `Keep`,
/// `Restore`, `Forget`, `Reset`, `Replay`, `Ahead`, `Place` and `Drop`.
fn is_quiet(kind: u32) -> bool {
    matches!(kind, 7..=14 | 16 | 41 | 42)
}

/// Whether one of this kind may be the last in a row, beside those: `Run`, `Draft`, `Sample`, `Experts`, `RunScored`,
/// `Redraw`, `Weigh` and `Follow`.
fn is_last(kind: u32) -> bool {
    matches!(kind, 5 | 6 | 15 | 32 | 48 | 50 | 51 | 56)
}

/// What the mover says to an order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Done,
    /// There is no memory for these slabs. Nothing has changed.
    Full,
    /// To `Run`, `Sample` and `Redraw`: a token for each row that was asked for, in their order. `None` if a row had numbers
    /// that aren't any.
    Tokens(Vec<Option<u32>>),
    /// Token or ABSENT, low and high halves of the binary64 score for each row.
    Scored(Vec<u32>),
    /// To `Draft` and `Follow`.
    Drafts(Drafts),
    /// To `Experts`: twelve words for each row of the last pass, in its order. They have six experts for layer 8, and
    /// then as many for layers 16, 24 and 36, two in a word with the first one in the low half.
    Experts(Vec<u32>),
    /// To `Weigh`, for each row.
    Weighed(Vec<Weighed>),
    /// The last answer. The mover ends, and what the GPU has is lost.
    Failed(String),
}

/// Guesses. The chances are the bits of floats, and so is how sure the drafter is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Drafts {
    /// To `Draft`: `count` tokens for each slot, one slot after the other. To `Follow`: those that were wanted. A draft
    /// ends where there is no token.
    pub tokens: Vec<Option<u32>>,
    /// For each of them how sure the drafter is. `Follow` doesn't say.
    pub sure: Vec<u32>,
    /// And how likely it is that the model chooses the same. The noise of the choice is known.
    pub seen: Vec<u32>,
    /// If `Draft` was for one slot, the second and the third token for each guess.
    pub other: Vec<Guess>,
    /// Then also up to two guesses that would come after the second token of the first one, if that has one.
    pub after: Vec<Guess>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guess {
    pub token: Option<u32>,
    pub chance: u32,
}

impl Sample {
    fn read(from: &mut Reader<'_>) -> Self {
        let seed = from.wide();
        Self { seed, temperature: from.word() }
    }

    fn put(&self, to: &mut Vec<u32>) {
        put_wide(to, self.seed);
        to.push(self.temperature);
    }

    fn check(&self) -> Result<()> {
        let temperature = f32::from_bits(self.temperature);
        check!(temperature.is_sign_positive() && temperature.is_finite(), "a temperature of {temperature}");
        Ok(())
    }
}

impl Again {
    fn read(from: &mut Reader<'_>) -> Self {
        Self { row: from.small(), slot: from.word(), position: from.word(), sample: Sample::read(from) }
    }

    fn put(&self, to: &mut Vec<u32>) {
        to.extend([self.row.unwrap_or(ABSENT), self.slot, self.position]);
        self.sample.put(to);
    }

    fn check(&self) -> Result<()> {
        check!((self.slot as usize) < SLOTS, "there is no slot {}", self.slot);
        check!(self.position < LONGEST, "position {} is past the end", self.position);
        self.sample.check()
    }
}

impl Weighing {
    fn read(from: &mut Reader<'_>) -> Self {
        let (again, own) = (Again::read(from), from.small());
        let [top_p, top_k, min_p] = from.words();
        Self { again, own, top_p, top_k, min_p }
    }

    fn put(&self, to: &mut Vec<u32>) {
        self.again.put(to);
        to.extend([self.own.unwrap_or(ABSENT), self.top_p, self.top_k, self.min_p]);
    }

    fn check(&self) -> Result<()> {
        self.again.check()?;
        check!(self.again.sample.temperature > 0, "a filter for a row without noise");
        check!(self.own.is_none_or(|token| (token as usize) < crate::model::VOCABULARY), "a token that isn't one");
        for (name, bits) in [("top_p", self.top_p), ("min_p", self.min_p)] {
            check!(bits <= 1f32.to_bits(), "a {name} of {}", f32::from_bits(bits));
        }
        Ok(())
    }
}

impl Weighed {
    fn read(from: &mut Reader<'_>) -> Self {
        let has = from.word();
        let (total, own) = (from.wide(), from.wide());
        let best = Best { token: from.word(), ahead: from.wide(), next: from.wide() };
        Self {
            faulty: has & 1 != 0,
            total,
            own: Some(own).filter(|_| has & 2 != 0),
            best: Some(best).filter(|_| has & 4 != 0),
        }
    }

    /// Ten words. The first one says which of the others there are.
    fn put(&self, to: &mut Vec<u32>) {
        let best = self.best.unwrap_or(Best { token: 0, ahead: 0, next: 0 });
        to.push(u32::from(self.faulty) | u32::from(self.own.is_some()) << 1 | u32::from(self.best.is_some()) << 2);
        put_wide(to, self.total);
        put_wide(to, self.own.unwrap_or(0));
        to.push(best.token);
        put_wide(to, best.ahead);
        put_wide(to, best.next);
    }
}

/// Writes a list of things of several words.
fn put_each<T>(to: &mut Vec<u32>, all: &[T], mut put: impl FnMut(&mut Vec<u32>, &T)) {
    to.push(count(all.len()));
    all.iter().for_each(|each| put(to, each));
}

/// Two words for each. The list has its length in words in front, as the others do.
fn put_guesses(to: &mut Vec<u32>, all: &[Guess]) {
    to.push(count(2 * all.len()));
    all.iter().for_each(|guess| to.extend([guess.token.unwrap_or(ABSENT), guess.chance]));
}

/// Reads such a list. If one word is left over, it is missing when the list is written again.
fn guesses(from: &mut Reader<'_>) -> Vec<Guess> {
    let guess = |two: &[u32]| Guess { token: Some(two[0]).filter(|&token| token != ABSENT), chance: two[1] };
    from.list().chunks_exact(2).map(guess).collect()
}

/// Slots of a list, of which none may be there twice.
fn check_slots(slots: impl IntoIterator<Item = u32>) -> Result<()> {
    let mut seen = [false; SLOTS];
    for slot in slots {
        check!((slot as usize) < SLOTS, "there is no slot {slot}");
        check!(!std::mem::replace(&mut seen[slot as usize], true), "slot {slot} twice");
    }
    check!(seen.contains(&true), "an order for no slot");
    Ok(())
}

impl Order {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Load { .. } => 1,
            Self::Map { .. } => 2,
            Self::Unmap { .. } => 3,
            Self::Warm => 4,
            Self::Run { .. } => 5,
            Self::RunScored { .. } => 48,
            Self::Draft { .. } => 6,
            Self::Cut { .. } => 7,
            Self::Branch { .. } => 8,
            Self::Join { .. } => 9,
            Self::Keep { .. } => 10,
            Self::Restore { .. } => 11,
            Self::Forget { .. } => 12,
            Self::Reset { .. } => 13,
            Self::Replay { .. } => 14,
            Self::Sample { .. } => 15,
            Self::Ahead { .. } => 16,
            Self::Stop => 17,
            Self::Experts => 32,
            Self::Follow { .. } => 56,
            Self::Look { .. } => 40,
            Self::Place { .. } => 41,
            Self::Drop { .. } => 42,
            Self::Redraw { .. } => 50,
            Self::Weigh { .. } => 51,
            Self::Row { .. } => 57,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        let to = &mut words;
        match self {
            Self::Load { rank, rows, pages, slab, checks, pack } => {
                to.extend([*rank, *rows, *pages, *slab, u32::from(*checks)]);
                put_text(to, pack);
            }
            Self::Map { slabs } | Self::Unmap { slabs } => put_list(to, slabs),
            Self::Warm | Self::Stop | Self::Experts => {}
            Self::Run { as_many, as_shown, asked, work } | Self::RunScored { as_many, as_shown, asked, work } => {
                to.push(u32::from(*as_many) | u32::from(*as_shown) << 1);
                put_each(to, asked, |to, asked| {
                    to.push(asked.prompt);
                    asked.sample.put(to);
                });
                put_list(to, work);
            }
            Self::Draft { count, slots } => {
                to.push(*count);
                put_each(to, slots, |to, slot| {
                    to.extend([slot.slot, slot.token, slot.position, slot.depth]);
                    slot.sample.put(to);
                });
            }
            Self::Follow { before, token, wanted } => to.extend([*before, *token, *wanted]),
            Self::Cut { slots } => put_each(to, slots, |to, cut| to.extend([cut.slot, cut.length, cut.rows])),
            Self::Branch { slot, base, branches } => {
                to.extend([*slot, *base]);
                put_each(to, branches, |to, branch| to.extend([branch.slot, branch.depth, branch.length]));
            }
            Self::Join { slot, winner, kept } => to.extend([*slot, winner.unwrap_or(ABSENT), *kept]),
            Self::Keep { slot, length, number } | Self::Restore { slot, length, number } => {
                to.extend([*slot, *length, *number]);
            }
            Self::Forget { numbers } => put_list(to, numbers),
            Self::Reset { slots } => put_list(to, slots),
            Self::Replay { slot, from, kept } => to.extend([*slot, *from, *kept]),
            Self::Sample { slots } => put_each(to, slots, |to, one| {
                to.extend([one.slot, one.position]);
                one.sample.put(to);
            }),
            Self::Ahead { slot, from, tokens } => {
                to.extend([*slot, *from]);
                put_list(to, tokens);
            }
            Self::Look { number, size, patches } => {
                to.extend([*number, size.high, size.wide]);
                put_list(to, patches);
            }
            Self::Place { slot, from, number } => to.extend([*slot, *from, *number]),
            Self::Drop { numbers } => put_list(to, numbers),
            Self::Redraw { rows, masks } => {
                put_each(to, rows, |to, one| one.put(to));
                put_list(to, masks);
            }
            Self::Weigh { rows, masks } => {
                put_each(to, rows, |to, one| one.put(to));
                put_list(to, masks);
            }
            Self::Row { orders } => put_each(to, orders, |to, order| {
                to.push(order.kind());
                put_list(to, &order.words());
            }),
        }
        words
    }

    /// The order that these words are. It fails if they aren't what `words` writes for one, or if no engine gives it.
    pub fn read(kind: u32, words: &[u32]) -> Result<Self> {
        let from = &mut Reader::new(words);
        let order = match kind {
            1 => {
                let [rank, rows, pages, slab, checks] = from.words();
                Self::Load { rank, rows, pages, slab, checks: checks != 0, pack: from.text() }
            }
            2 => Self::Map { slabs: from.list() },
            3 => Self::Unmap { slabs: from.list() },
            4 => Self::Warm,
            5 | 48 => {
                let how = from.word();
                let (as_many, as_shown) = (how & 1 != 0, how & 2 != 0);
                let asked = from.each(|from| Asked { prompt: from.word(), sample: Sample::read(from) });
                let work = from.list();
                if kind == 5 {
                    Self::Run { as_many, as_shown, asked, work }
                } else {
                    Self::RunScored { as_many, as_shown, asked, work }
                }
            }
            6 => Self::Draft {
                count: from.word(),
                slots: from.each(|from| {
                    let [slot, token, position, depth] = from.words();
                    Drafting { slot, token, position, depth, sample: Sample::read(from) }
                }),
            },
            7 => Self::Cut {
                slots: from.each(|from| {
                    let [slot, length, rows] = from.words();
                    Cut { slot, length, rows }
                }),
            },
            8 => Self::Branch {
                slot: from.word(),
                base: from.word(),
                branches: from.each(|from| {
                    let [slot, depth, length] = from.words();
                    Branch { slot, depth, length }
                }),
            },
            9 => Self::Join { slot: from.word(), winner: from.small(), kept: from.word() },
            10 | 11 => {
                let [slot, length, number] = from.words();
                if kind == 10 { Self::Keep { slot, length, number } } else { Self::Restore { slot, length, number } }
            }
            12 => Self::Forget { numbers: from.list() },
            13 => Self::Reset { slots: from.list() },
            14 => {
                let [slot, from, kept] = from.words();
                Self::Replay { slot, from, kept }
            }
            15 => Self::Sample {
                slots: from.each(|from| {
                    let [slot, position] = from.words();
                    Sampling { slot, position, sample: Sample::read(from) }
                }),
            },
            16 => Self::Ahead { slot: from.word(), from: from.word(), tokens: from.list() },
            17 => Self::Stop,
            32 => Self::Experts,
            40 => {
                let [number, high, wide] = from.words();
                Self::Look { number, size: Size { high, wide }, patches: from.list() }
            }
            41 => {
                let [slot, from, number] = from.words();
                Self::Place { slot, from, number }
            }
            42 => Self::Drop { numbers: from.list() },
            50 => Self::Redraw { rows: from.each(Again::read), masks: from.list() },
            51 => Self::Weigh { rows: from.each(Weighing::read), masks: from.list() },
            56 => {
                let [before, token, wanted] = from.words();
                Self::Follow { before, token, wanted }
            }
            57 => {
                let messages = from.each(|from| (from.word(), from.list()));
                // Before any of them is read, since a row in a row could have another one in it, and so on.
                if let Some((last, others)) = messages.split_last() {
                    let fits = others.iter().all(|&(kind, _)| is_quiet(kind)) && (is_quiet(last.0) || is_last(last.0));
                    check!(fits, "orders in a row that can't be in one");
                }
                Self::Row { orders: messages.iter().map(|(kind, words)| Self::read(*kind, words)).collect::<Result<_>>()? }
            }
            _ => return Err(Error::new(format!("there is no order {kind}"))),
        };
        check!(order.words() == words, "order {kind} has {} words that nobody writes", words.len());
        order.check()?;
        Ok(order)
    }

    /// What can be said of an order without the state of the mover.
    fn check(&self) -> Result<()> {
        match self {
            Self::Load { rank, rows, pages, slab, pack, .. } => {
                check!((*rank as usize) < crate::model::RANKS, "there is no rank {rank}");
                check!([8192, 16384].contains(rows), "passes of up to {rows} rows");
                check!(*pages > 0 && *slab > 0, "{pages} pages in slabs of {slab}");
                check!(!pack.is_empty() && !pack.contains('\0'), "`{pack}` isn't the name of a file");
            }
            Self::Map { slabs } | Self::Unmap { slabs } => {
                check!(!slabs.is_empty() && slabs.is_sorted_by(|a, b| a < b), "the slabs aren't in order");
            }
            Self::Run { asked, .. } | Self::RunScored { asked, .. } => {
                for one in asked {
                    check!(one.prompt <= LONGEST, "a prompt of {} tokens", one.prompt);
                    one.sample.check()?;
                }
            }
            Self::Draft { count, slots } => {
                check!((1..=8).contains(count), "{count} drafts");
                check_slots(slots.iter().map(|slot| slot.slot))?;
                for slot in slots {
                    check!((slot.token as usize) < crate::model::VOCABULARY, "token {} isn't one", slot.token);
                    let goes = (1..LONGEST).contains(&slot.position) && (1..=*count).contains(&slot.depth);
                    check!(goes, "slot {} can't draft so", slot.slot);
                    slot.sample.check()?;
                }
            }
            Self::Follow { before, token, wanted } => {
                check!((*token as usize) < crate::model::VOCABULARY, "token {token} isn't one");
                check!((1..=2).contains(wanted) && *before < 8 - wanted, "{wanted} guesses after place {before}");
            }
            Self::Cut { slots } => {
                check_slots(slots.iter().map(|cut| cut.slot))?;
                check!(slots.iter().all(|cut| cut.length <= LONGEST && cut.rows <= cut.length), "a cut past the end");
            }
            Self::Branch { slot, base, branches } => {
                check!(!branches.is_empty(), "no branches");
                check_slots(branches.iter().map(|branch| branch.slot).chain([*slot]))?;
                check!(*base < LONGEST && branches.iter().all(|one| one.length <= LONGEST), "a branch past the end");
            }
            Self::Join { slot, .. } => check_slots([*slot])?,
            Self::Keep { slot, length, .. } | Self::Restore { slot, length, .. } => {
                check_slots([*slot])?;
                check!((1..=LONGEST).contains(length), "a checkpoint after {length} tokens");
            }
            Self::Reset { slots } => check_slots(slots.iter().copied())?,
            Self::Replay { slot, from, kept } => {
                check_slots([*slot])?;
                check!(from <= kept && *kept <= LONGEST, "tokens {from} to {kept} again");
            }
            Self::Sample { slots } => {
                check_slots(slots.iter().map(|one| one.slot))?;
                for one in slots {
                    check!(one.position < LONGEST, "position {} is past the end", one.position);
                    one.sample.check()?;
                }
            }
            Self::Ahead { slot, from, tokens } => {
                check_slots([*slot])?;
                check!(*from as usize + tokens.len() <= LONGEST as usize, "tokens past the end");
                check!(tokens.iter().all(|&token| (token as usize) < crate::model::VOCABULARY), "a token isn't one");
            }
            Self::Look { number, size, patches } => {
                size.check()?;
                let count = size.patches() * PATCH;
                check!(patches.len() == count, "{} numbers for a picture of {count}", patches.len());
                let finite = patches.iter().all(|&bits| f32::from_bits(bits).is_finite());
                check!(finite, "picture {number} has a number that is infinite or none");
            }
            Self::Place { slot, from, .. } => {
                check_slots([*slot])?;
                check!(*from < LONGEST, "a picture at {from}, past the end");
            }
            Self::Drop { numbers } => {
                check!(!numbers.is_empty(), "no pictures to drop");
                let twice = numbers.iter().enumerate().find(|(at, number)| numbers[..*at].contains(number));
                check!(twice.is_none(), "picture {} goes twice", twice.map_or(0, |(_, &number)| number));
            }
            Self::Redraw { rows, masks } => {
                check!((1..=MOST_AGAIN).contains(&rows.len()), "{} rows draw again", rows.len());
                rows.iter().try_for_each(Again::check)?;
                check!(masks.len() == MASK * rows.len(), "{} words for the masks of {} rows", masks.len(), rows.len());
            }
            Self::Weigh { rows, masks } => {
                check!((1..=MOST_AGAIN).contains(&rows.len()), "{} rows are weighed", rows.len());
                rows.iter().try_for_each(Weighing::check)?;
                let fits = masks.is_empty() || masks.len() == MASK * rows.len();
                check!(fits, "{} words for the masks of {} rows", masks.len(), rows.len());
            }
            Self::Row { orders } => check!(orders.len() > 1, "a row of {} orders", orders.len()),
            Self::Warm | Self::Forget { .. } | Self::Stop | Self::Experts => {}
        }
        Ok(())
    }
}

impl Answer {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Done => 1,
            Self::Full => 2,
            Self::Tokens(_) => 3,
            Self::Scored(_) => 48,
            Self::Drafts(_) => 4,
            Self::Failed(_) => 5,
            Self::Experts(_) => 32,
            Self::Weighed(_) => 51,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        match self {
            Self::Done | Self::Full => {}
            Self::Scored(rows) => words.extend_from_slice(rows),
            Self::Tokens(tokens) => {
                put_each(&mut words, tokens, |to, token| to.push(token.unwrap_or(ABSENT)));
            }
            Self::Drafts(drafts) => {
                put_each(&mut words, &drafts.tokens, |to, token| to.push(token.unwrap_or(ABSENT)));
                put_list(&mut words, &drafts.sure);
                put_list(&mut words, &drafts.seen);
                put_guesses(&mut words, &drafts.other);
                put_guesses(&mut words, &drafts.after);
            }
            Self::Failed(why) => put_text(&mut words, why),
            Self::Experts(of) => put_list(&mut words, of),
            Self::Weighed(rows) => put_each(&mut words, rows, |to, one| one.put(to)),
        }
        words
    }

    /// For tests, and for a program that stands in for the engine.
    pub fn read(kind: u32, words: &[u32]) -> Result<Self> {
        let from = &mut Reader::new(words);
        let answer = match kind {
            1 => Self::Done,
            2 => Self::Full,
            3 => Self::Tokens(from.each(Reader::small)),
            48 => {
                check!(words.len() <= crate::pass::FEW * 3 && words.len().is_multiple_of(3), "wrong scored length");
                for row in words.chunks_exact(3) {
                    let score = f64::from_bits(u64::from(row[1]) | (u64::from(row[2]) << 32));
                    let good = score > -1e299 && score < 1e300;
                    let fits = if good { (row[0] as usize) < crate::model::VOCABULARY } else { row[0] == ABSENT };
                    check!(fits, "inconsistent winner");
                }
                Self::Scored(words.to_vec())
            }
            4 => Self::Drafts(Drafts {
                tokens: from.each(Reader::small),
                sure: from.list(),
                seen: from.list(),
                other: guesses(from),
                after: guesses(from),
            }),
            5 => Self::Failed(from.text()),
            32 => Self::Experts(from.list()),
            51 => Self::Weighed(from.each(Weighed::read)),
            _ => return Err(Error::new(format!("there is no answer {kind}"))),
        };
        check!(answer.words() == words, "answer {kind} has {} words that nobody writes", words.len());
        Ok(answer)
    }
}

#[cfg(test)]
mod both_sides;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn one_of_each() -> Vec<Order> {
        let sample = Sample { seed: 1 << 40, temperature: 0.7f32.to_bits() };
        let drafting = |slot| Drafting { slot, token: 5, position: 100, depth: 3, sample };
        let again = |row| Again { row, slot: 3, position: 105, sample };
        let filter = (0.9f32.to_bits(), 40, 0.05f32.to_bits());
        let weighing = |row, own| Weighing { again: again(row), own, top_p: filter.0, top_k: filter.1, min_p: filter.2 };
        vec![
            Order::Load { rank: 3, rows: 16384, pages: 9, slab: 2, checks: true, pack: "/a/päck".into() },
            Order::Map { slabs: vec![0, 1, 7] },
            Order::Unmap { slabs: vec![7] },
            Order::Warm,
            Order::Run { as_many: true, as_shown: false, asked: vec![Asked { prompt: 100, sample }], work: vec![1, 2] },
            Order::RunScored { as_many: false, as_shown: true, asked: vec![Asked { prompt: 1, sample }], work: vec![] },
            Order::Draft { count: 5, slots: vec![drafting(0), drafting(9)] },
            Order::Follow { before: 3, token: 7, wanted: 1 },
            Order::Cut { slots: vec![Cut { slot: 1, length: 105, rows: 2 }] },
            Order::Branch { slot: 1, base: 7, branches: vec![Branch { slot: 2, depth: 1, length: 9 }] },
            Order::Join { slot: 1, winner: None, kept: 0 },
            Order::Join { slot: 1, winner: Some(0), kept: 1 },
            Order::Keep { slot: 1, length: 105, number: 12 },
            Order::Restore { slot: 3, length: 105, number: 12 },
            Order::Forget { numbers: vec![12, 13] },
            Order::Reset { slots: vec![1, 2] },
            Order::Replay { slot: 4, from: 128, kept: 256 },
            Order::Sample { slots: vec![Sampling { slot: 1, position: 105, sample }] },
            Order::Ahead { slot: 1, from: 105, tokens: vec![4, 5] },
            Order::Experts,
            Order::Look { number: 7, size: Size { high: 1, wide: 2 }, patches: vec![0.5f32.to_bits(); 2 * PATCH] },
            Order::Place { slot: 1, from: 105, number: 7 },
            Order::Drop { numbers: vec![7, 0] },
            Order::Redraw { rows: vec![again(Some(5)), again(None)], masks: (0..2 * MASK as u32).collect() },
            Order::Weigh { rows: vec![weighing(None, None), weighing(Some(0), Some(129_279))], masks: vec![] },
            Order::Weigh { rows: vec![weighing(Some(9), Some(7))], masks: (0..MASK as u32).collect() },
            Order::Row {
                orders: vec![
                    Order::Cut { slots: vec![Cut { slot: 1, length: 105, rows: 2 }] },
                    Order::Forget { numbers: vec![] },
                    Order::Draft { count: 5, slots: vec![drafting(0)] },
                ],
            },
            Order::Stop,
        ]
    }

    #[test]
    fn each_order_and_answer_comes_back() {
        for order in one_of_each() {
            assert_eq!(Order::read(order.kind(), &order.words()), Ok(order));
        }
        let answers = [
            Answer::Done,
            Answer::Full,
            Answer::Tokens(vec![Some(5), None]),
            Answer::Scored(vec![]),
            Answer::Scored(vec![5, 0, 0, ABSENT, 0, 0x7ff0_0000]),
            Answer::Drafts(Drafts::default()),
            Answer::Drafts(Drafts {
                tokens: vec![Some(1), None],
                sure: vec![3, 4],
                seen: vec![5, 6],
                other: vec![Guess { token: Some(7), chance: 8 }, Guess { token: None, chance: 0 }],
                after: vec![Guess { token: Some(9), chance: 10 }],
            }),
            Answer::Failed("no memory".into()),
            Answer::Experts(vec![7 << 16 | 5; 12]),
            Answer::Weighed(vec![
                Weighed::default(),
                Weighed {
                    faulty: false,
                    total: 1 << 45,
                    own: Some(1 << 33),
                    best: Some(Best { token: 129_279, ahead: 1 << 40 | 3, next: u64::MAX }),
                },
                Weighed { faulty: true, own: Some(0), ..Weighed::default() },
            ]),
        ];
        for answer in answers {
            assert_eq!(Answer::read(answer.kind(), &answer.words()), Ok(answer));
        }
    }

    #[test]
    fn other_words_are_refused_or_mean_what_they_say() {
        for order in one_of_each() {
            let (kind, words) = (order.kind(), order.words());
            // A picture has a thousand words that are all alike, and a mask even more.
            let some = |at: &usize| *at < 20 || at + 2 > words.len();
            for end in (0..words.len()).filter(some) {
                assert!(Order::read(kind, &words[..end]).is_err(), "{order:?} with only {end} words");
            }
            assert!(Order::read(kind, &[&words[..], &[0]].concat()).is_err(), "{order:?} with one word more");
            for at in (0..words.len()).filter(some) {
                for value in [0, 1, 2, 63, 64, 1 << 20, 1 << 31, u32::MAX] {
                    let mut other = words.clone();
                    other[at] = value;
                    if let Ok(read) = Order::read(kind, &other) {
                        assert_eq!(read.words(), other);
                    }
                }
            }
        }
        assert!(Order::read(0, &[]).is_err());
        assert!(Order::read(18, &[]).is_err());
    }

    #[test]
    fn an_order_that_makes_no_sense_is_refused() {
        let sample = Sample::default();
        let refused = |order: Order| Order::read(order.kind(), &order.words()).is_err();
        assert!(refused(Order::Reset { slots: vec![64] }));
        assert!(refused(Order::Reset { slots: vec![5, 5] }));
        assert!(refused(Order::Reset { slots: vec![] }));
        assert!(refused(Order::Map { slabs: vec![3, 3] }));
        assert!(refused(Order::Replay { slot: 0, from: 2, kept: 1 }));
        assert!(refused(Order::Load { rank: 4, rows: 8192, pages: 1, slab: 1, checks: false, pack: "a".into() }));
        assert!(refused(Order::Draft { count: 9, slots: vec![] }));
        let draft = |position, depth| Order::Draft {
            count: 3,
            slots: vec![Drafting { slot: 1, token: 5, position, depth, sample }],
        };
        assert!(!refused(draft(1, 1)) && !refused(draft(LONGEST - 1, 3)));
        assert!(refused(draft(0, 1)) && refused(draft(LONGEST, 1)) && refused(draft(1, 0)) && refused(draft(1, 4)));
        let follow = |before, wanted| Order::Follow { before, token: 5, wanted };
        assert!(!refused(follow(0, 1)) && !refused(follow(6, 1)) && !refused(follow(5, 2)));
        assert!(refused(follow(7, 1)) && refused(follow(6, 2)) && refused(follow(0, 0)) && refused(follow(0, 3)));
        assert!(refused(follow(u32::MAX, 1)) && refused(Order::Follow { before: 0, token: 129_280, wanted: 1 }));
        let look = |high, wide, count, bits| Order::Look { number: 0, size: Size { high, wide }, patches: vec![bits; count] };
        assert!(!refused(look(2, 1, 2 * PATCH, 0)) && refused(look(2, 1, 2 * PATCH - 1, 0)));
        assert!(refused(look(2, 1, 2 * PATCH, f32::NAN.to_bits())) && refused(look(0, 1, 0, 0)));
        assert!(refused(Order::Place { slot: 0, from: LONGEST, number: 0 }));
        assert!(refused(Order::Drop { numbers: vec![] }) && refused(Order::Drop { numbers: vec![4, 5, 4] }));
        let again = Again { row: Some(3), slot: 63, position: LONGEST - 1, sample: Sample { temperature: 1, ..sample } };
        let redraw = |rows: Vec<Again>, words| Order::Redraw { rows, masks: vec![0; words] };
        assert!(!refused(redraw(vec![again], MASK)) && !refused(redraw(vec![again; 8], 8 * MASK)));
        assert!(refused(redraw(vec![], 0)) && refused(redraw(vec![again; 9], 9 * MASK)));
        assert!(refused(redraw(vec![again], 0)) && refused(redraw(vec![again; 2], 2 * MASK - 1)));
        assert!(refused(redraw(vec![Again { slot: 64, ..again }], MASK)));
        assert!(refused(redraw(vec![Again { position: LONGEST, ..again }], MASK)));
        let weighing = Weighing { again, own: None, top_p: 0.5f32.to_bits(), top_k: 3, min_p: 0 };
        let weigh = |one: Weighing, words| Order::Weigh { rows: vec![one], masks: vec![0; words] };
        assert!(!refused(weigh(weighing, 0)) && !refused(weigh(weighing, MASK)) && refused(weigh(weighing, 1)));
        assert!(refused(weigh(Weighing { again: Again { sample, ..again }, ..weighing }, 0)));
        assert!(refused(weigh(Weighing { own: Some(129_280), ..weighing }, 0)));
        assert!(refused(weigh(Weighing { min_p: 1.5f32.to_bits(), ..weighing }, 0)));
        assert!(refused(weigh(Weighing { top_p: (-0.0f32).to_bits(), ..weighing }, 0)));
        let hot = Sample { temperature: f32::NAN.to_bits(), ..sample };
        assert!(refused(Order::Sample { slots: vec![Sampling { slot: 0, position: 0, sample: hot }] }));
        assert!(!refused(Order::Sample { slots: vec![Sampling { slot: 0, position: 0, sample }] }));
        let row = |orders: &[Order]| Order::Row { orders: orders.to_vec() };
        let forget = Order::Forget { numbers: vec![5] };
        assert!(refused(row(&[])) && refused(row(&[forget.clone()])));
        assert!(!refused(row(&[forget.clone(), forget.clone()])) && !refused(row(&[forget.clone(), draft(1, 1)])));
        assert!(refused(row(&[draft(1, 1), forget.clone()])) && refused(row(&[forget.clone(), draft(0, 1)])));
        for never in [Order::Stop, Order::Warm, Order::Map { slabs: vec![1] }, look(2, 1, 2 * PATCH, 0)] {
            assert!(!refused(never.clone()) && refused(row(&[forget.clone(), never])));
        }
        // A deep one is refused too, and quickly.
        let deep = (0..2_000).fold(vec![0], |inner: Vec<u32>, _| [&[2, 12, 1, 0, 57, inner.len() as u32], &inner[..]].concat());
        assert!(Order::read(57, &deep).is_err());
        assert!(refused(row(&[forget.clone(), row(&[forget.clone(), forget])])));
    }
}
