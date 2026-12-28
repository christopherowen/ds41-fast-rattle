# What decides the drafts of a pass

Rank 0 decides before each decode pass where drafts come from, how many each slot gets, and which of them are checked.
This is a list of these decisions in ds41-fast at d29e908, with what runs by default. The lines are of
`src/engine/12_step_tp4.cuh` where no file is named. "Ported" names the package here. Lines with "v0.20.2" in front are
of that release.

"By default" means what `scripts/cluster_4x_start.sh` starts: four ranks, 64 slots, and the switches it sets itself.
One of them decides about drafts: `DS41_SPEC_K=5`. Without the script the engine's own default is 0
(`src/engine/14_c_api.cuh:709`), and then nothing is drafted at all, not even copies. `CliConfig` has no option for
it. The script also sets `DS41_CONC_UNIFY`, `DS41_C1_TREE_COST_V2` and `DS41_C1_DUAL_CONF_CUTOFF` to 1, which is what
the code does without them. The values below were printed by a small program that calls each `from_env` of the
original with no `DS41_*` set.

## The kinds of passes

| Slots that decode | Sampling | Drafter's depth | What is checked |
|---|---|---|---|
| 1, and no other request | greedy | 5, 6, 7 or 8 by what was accepted | depth and siblings chosen together, or a copy, or up to 15 tokens of earlier text with changes |
| 1, and no other request | temperature above 0 | the same | a tree with at most one branch, or one of the two copies |
| 1, but others wait or read their prompts | any | 5, or 7 after 5 accepted drafts | the same as for one request: the trees only ask for one slot that decodes |
| 2 to 7 | any | 5, or 7 for a slot whose runs are long | shares by expected tokens per time |
| 8 to 16 | any | 3, 5 or 7, the same for all slots | the same |
| 17 to 64 | any | 4, 3 or 2 rows for each slot | the same |

A grammar changes little: its slot has no branches and no wrong-path reuse, and the drafts get masks. That is
in the lines 4925 to 4955, and here in `forms`.

## Before the drafter runs

| Decision | Where | By default | From what | Ported |
|---|---|---|---|---|
| Which slots decode | 1735–1748 | on | state of each request | `step` |
| Whether a part of a prompt goes first | 1761–1782 | on | `DS41_PREFILL_SLICE_ADAPTIVE` | `passes` |
| Passes with few slots each | 1840–1895 | off: only with token or block checks | `DS41_SPEC_VERIFY_MODE` | |
| Depth for one stream | 2126–2170, `ds41_c1_adaptive_depth.hpp` | on, up to 8 | accepted runs of the last 16 passes, prices, room | `alone` |
| Depth 7 after 5 accepted drafts | 2140–2146, 2171–2186 | on, for at most 2 slots that decode | last count of accepted drafts | `drafts` |
| Most drafts for a count of slots | 2195–2204, `max_proposals_per_slot` | on: 6 for 2 slots, 5 for 3 to 16, then 4, 3, 2 | count of slots | `drafts` |
| Depth by how long runs are | 2219–2248, `ds41_dspark_adapt_blk.hpp` | on for 2 to 16 slots | a score for each request | `drafts` |
| Rows for more than 16 slots | 2249–2269, `predraft_slot_cap` | on | count of slots, steps so far | `drafts` |
| Fewer drafts for a slot that is ahead | `compute_straggler_slot_caps` | off: `DS41_B18_LEAD_CUTOFF` is 0 | | |
| No drafts from so many slots on | `c64_k0_min_slots` | off: 0 | | |
| Earlier text with changes for one stream | v0.20.2: 3238–3257, `ds41_edit_copy.hpp` | on, before all other sources: greedy, or `top_p` 1 and `top_k` 0 | the bytes of the text, prices | `edits`: `alone` says how long |
| A copy from the text for one stream | 2433–2475, `select_pld_draft` | on: greedy, or `top_p` 1 and `top_k` 0 | text, match, drafts | `alone`: `copies` finds it |
| A copy from the text otherwise | 2478–2513, `AdaptiveWideCopyPolicy` | on | text, what copies did before | `drafts`: `copies` finds it, `habits` says how long |
| A guess from tables of what followed what | 2583–2620, `query_draft` in `ds41_tage_ras.hpp` | on for greedy slots without a copy: a table of 3.4 MiB for each request | the last 34 tokens | `guess`: `guesses` asks it, and `drafts` takes four tokens or more |
| The end of a request, its positions and the pages | 2369–2700 | on | `max_tokens`, length of the model | `drafts`, but for the pages |
| All slots at most as deep as fits a rectangle | 2706–2752 | on | limits of a pass | `drafts` |

## After the drafter

| Decision | Where | By default | From what | Ported |
|---|---|---|---|---|
| How likely a draft is accepted | `accept_probability` in `ds41_profiled_budget.hpp` | on for 2 to 64 slots | the drafter's two numbers for it, temperature | `chances` |
| How likely a copy is accepted | `copy_survival` in `ds41_dspark_adapt_blk.hpp` | on for 8 to 64 slots, else 0.99 for each token | match, what copies did before | `habits` |
| Shares of the slots | 4001–4185, `profiled_budget::plan` | on for 2 to 64 slots | the above, a table of prices | `shares` |
| Shares by a fixed count of rows | `GlobalScoredPrefixBudget::allocate`, MoE-TETRIS | not reached: `plan` comes first | `DS41_PROFILED_BUDGET=0` | |
| Cut where both numbers are low | 3535–3560, `dual_conf_prefix_limit` | on for temperatures up to 0.7 | the drafter's two numbers | `alone` |
| The tree of one stream, sampled | 3480–3870, `ds41_c1_routing_tree.hpp` | on, one branch of up to 3 tokens | three candidates for each depth, experts of tokens seen before | `branch`, with `routes` |
| The tree of one stream, greedy | 3892–4000, `ds41_c1_opt_tree.hpp` | on | two candidates for each depth, and no experts | `tree` |
| A line of 8 drafts instead of the tree | 3839–3868, `should_choose_linear_k8` | on | prices, whether 9 rows were tried | `eight` in `tree` |
| The other token of the last miss as a branch | `WrongPathReuseState` in `ds41_gumbel_top8_switch.hpp` | on, one stream, sampled | what the target chose after a miss | `misses` changes the chances |
| Going on after the drafts with changed text | v0.20.2: 5333–5363 | on for one stream without a branch, up to 15 drafts in all, at any temperature | the bytes of the text with the drafts, how sure the drafter is, prices | `edits`: `alone` says how long |
| Going on after the drafts from the text | 4215–4560, `propose_for_tail` | on for 1 or 2 requests, up to 4 tokens, but not after a tree that has a bound: a sampled one, or a greedy one with a branch or fewer drafts | text with the drafts | `alone`: `copies` finds it |
| The same with other words, or from the tables of what followed what | 4473, `SkeletonSamIndex::extend_chain`, and 4490, `query_post_dspark_chain` | on where the text has no such place | as above | left out, see below |
| Whether a branch has a slot and its pages | 4588–4850 | on | free slots and pages | `drive` and `serve` |

## After the check

| What is learnt | Where | By default | Ported |
|---|---|---|---|
| Score of how long runs are | 5575–5880, `RunScore` | on | `habits` |
| What copies did | the same, `observe_wide`, `observe_narrow` | on | `habits` |
| Depth for one stream | `C1AdaptState` | on | `alone` |
| What a step brought against its plan | 6096–6150, `TreeRenewalState` | on | `earns` |
| Experts of a token | `route_history` | on | `routes` |
| The same for planners of more streams | `expert_affinity` | on, but the default ones don't read it | |
| Other token after a miss | `wpr_state` | on | `misses` |

## What the loop calls

The package `guesses` holds what each request has learnt, and calls the others in the order of `step_locked_tp4`. The
loop has one `Guesses`, made with `Limits`: `places` is the length of the model, `rows` how many rows a pass may have,
and `heads` for how many the mover gives chances.

1. Before a pass in which slots write, `plan(writers, held, free)`. A `Writer` is a slot with its request's number, its
   sampling, how many tokens may still come, whether it may draft now, its whole text, and how much of that is the
   prompt. `held` is how many requests the engine has, also those that wait: with one, its own rules decide, and with up
   to two, text may follow the drafter's tokens. `free` says that a slot that writes alone may have a branch. If there
   is an order, the mover gets it. Only slots that may draft are in it (`ensures able`), each with a depth above zero
   and within its room, so the mover never refuses it (`drive/proofs/Drafting.antt`).
2. `heard(answer)` with the answer to that order. If it is false, no slot has drafts. Then `follow()`: if it has an
   order, `followed(answer)` gets the answer.
3. `ready(writers)` has the drafts of each slot number, whenever the pass runs. It may be asked more than once, and
   the writers may be others than those of `plan`: a plan goes only with its own request, and only while the text is
   the same.
4. `side(writers, count)` has the branch that goes with them, if the slot has so many drafts in the pass.
5. After the pass, `ran(slot, id, pass)` for each slot that wrote, also for one without drafts. The `Pass` says how many
   of its drafts were checked, which may be fewer if there weren't pages for all of them, what the model chose, what the
   request got, whether its branch won, and which experts the rows got.

If any slot has drafts in a pass, the drafter waits for the rows of all of them. `Shorten` then says how many stay, also
for the slots without drafts, all of whose rows do. Without that the drafter would have a gap there, and would know nothing
any more of the text before it. `Shorten` needs no answer, so it goes out in one message with the next `Draft`
([engine.md](engine.md#several-orders-in-one-message)).

What happens inside, with several slots:

1. A slot that has another request than before, or whose text isn't the one that `guesses` knows, begins anew from its
   text. So does one that wasn't among the writers of the last `plan`.
2. `drafts::plan` says where each slot's drafts come from. If the drafter has something to do, that is the order.
3. `drafts::cut` says from the drafter's numbers how many of them are checked. For a slot that writes alone it is
   `branch` if its tokens are drawn, and `tree::greedy` if they aren't, also while others wait.
4. With up to two requests, `alone::go_on` lets up to four tokens of the text follow the drafter's. Two slots have 12
   rows together then. None follow the drafts of a slot that writes alone if they were drawn, or if some were left out.
5. After the pass, `Request::learn` gets the drafts that came from its source. What followed them only counts as time:
   1750 microseconds for each.

With one request in the engine:

1. `alone` says how deep the drafter goes. Earlier text with changes comes first (`front` in `guesses/src/edited.rt`),
   and then the drafter gets no order. A copy from the text is next, by the rule of `alone` if the request is greedy or
   has neither `top_p` nor `top_k`, and otherwise by the usual one.
2. `misses` changes how likely the drafter's tokens are, and `alone::keep` leaves out the unlikely ones. Both need a
   sampled request, and both also work for a slot that writes alone while others wait.
3. `tree::greedy` says for a greedy request how many of the drafter's tokens are worth their time, and whether another
   token beside them is. For a sampled one `branch` does, which also looks at the experts of the tokens (`routes`). What
   a microsecond is worth comes from `earns`. This too works for a slot that writes alone while others wait.
4. If there is no branch, `edits` goes on behind the drafter's tokens (`behind`). What it finds takes the place of the
   up to four tokens of the text.
5. After the pass, `alone` hears what became of the drafts too. `misses` hears it in every pass: it keeps what the
   model chose after the first wrong draft. `earns` hears it if the pass was just what `tree` had chosen, with no text
   after the drafts and none of them left out later. The time that it hears is the plan's, and not a measured one.

[Below](#a-pass-with-a-branch) is how a branch runs.

## Earlier text with changes

Structured answers repeat with differences: the next record of a list, a file with a name changed, a quotation with a
number in front of each line. A copy ends at the first difference. `edits` keeps a cursor in the earlier text, at the
place that corresponds to the end of the answer, and learns within the request what changes on the way: which value a
field takes, which word is replaced by which, and what is put in or left out at which kind of place. The draft is the
earlier text with these differences put in, up to the first field that nothing explains. It is the port of
`ds41_edit_copy.hpp`.

- **It works on bytes.** The same value has other tokens behind a comma than behind a quotation mark. So the drive hands
  the vocabulary on to `guesses`. The bytes become tokens again as the tokenizer would write them, from a place where it
  always splits, up to 24 tokens before the end of the answer. If the tokens from there to the end don't come out as
  they are, there is no draft.
- **Each token has a chance** by the reason for it, which is corrected by what was right in this request.
  `alone::edited` and `edited_after` take the length that brings the most tokens beyond what the drafter brings in the
  same time. In place of the drafter it has to promise 0.2 tokens more. One token alone is never taken.
- **What is proved:** a draft has at most 15 tokens and no more than were asked for. The model has each of them, one
  without text only if the request had it before, and together they spell the bytes that the rules made. Making one
  leaves everything as it was, and nothing panics or runs forever, whatever the text. For `alone`, that no other length
  is better by its prices. Not proved is which text comes out: `tests/edits_diff.cpp` compares that with the original.
- **Memory and time.** Only the request that was alone last has an `Edits`. A long prompt is read over several passes,
  at most 16,384 tokens in each, or 512 of the answer, and until then there are no such drafts. The original reads all
  of it at once.
- **What it teaches:** nothing but the time of its rows. What became of the tokens says nothing about the drafter or
  about plain copies.

A pass may so have 16 rows of one slot whose drafts can be taken back, and the mover keeps the windows of as many.

## Between the drafter's answer and the pass

These are the steps of `step_locked_tp4` from the drafter's order to the pass, lines 2940 to 4960, and what
`tests/guesses_diff.cpp` does about each. They were found by reading, with the script's settings in mind.

The test calls these functions of the original:

| Lines | What |
|---|---|
| 3446 | `apply_wpr_v2_multi_depth`. The test always gives it the third choices. The original does so only if a branch can run, but the chance of the draft itself comes out the same |
| 3506 | `calibrate_tree_probs`: only makes 0 of what is no chance |
| 3525 | `dual_conf_prefix_limit` |
| 3764 | `sam_chain_k_limit`: no text follows the drafts of a sampled tree |
| 3607–3868 | The planners of `ds41_c1_routing_tree.hpp` for a sampled slot, the question about a second token, and `should_choose_linear_k8` |
| 3904–3930 | `select_verify_k_linear`, `plan_greedy_adapt_k_v2`, `plan_opt_tree` and `should_choose_linear_k8` |
| 4038, 4081 | `accept_probability`, `copy_survival` |
| 4111, 4116 | `draft_cost_scale` and `profiled_budget::plan` |
| 4227, 4464 | `resolve_conc_b18_row_cap`, and `propose_for_tail` |
| 6144 | `TreeRenewalState::observe_step` |

These it has lines of its own for:

| Lines | What | Why it is the same |
|---|---|---|
| 4034 | A sampled slot's second number only counts if the drafter marked it as a posterior | It does so for every sampled slot with two tokens that have finite numbers |
| 4110 | How many rows the drafter had for each slot | The test asks `resolve_dspark_body_blk`, which the drafter asks too, with the same numbers |
| 4117 | The deepest that a slot may be | The test takes the deepest that one is. None is deeper than its bound, since line 2688 raises it for longer copies |
| 2256, 4118 | Whose turn it is among equals: the original counts all passes for the one, and those with several slots for the other | It isn't the same slot, as there is one counter here, for the passes in which slots write. But each has its turn as often, and the slots together get as many drafts |
| 4166–4190, 4549–4563 | A copy gets shorter, and the rows are counted | Written again line by line |

These it leaves out, and they change nothing with the script's settings:

| Lines | What | Why |
|---|---|---|
| 2945–3060, 3209–3230, 4254–4399 | Tables, scales and mixtures for block checks | No slot is checked that way. `DS41_PROPOSAL_CALIBRATE` is off as well |
| 3061–3152 | `set_p25b_draft_state` | Its three switches are off, or off for 64 slots |
| 3158–3170 | `try_reuse_c1_draft` | `DS41_C1_GPU_PIPELINE` |
| 3298–3421 | Plans of `ds41_smdp_rls_control.hpp` | `DS41_SMDP_RLS` |
| 3432, 3712, 4194 | `tree_probs`, `continuation_prob` and its budget | Only with a file for `DS41_DSPARK_B2_ADAPTER` |
| 3479–3488 | Second and third choices that are the same token | Only the trees use them |
| 3553, 3726 | `c2t_calibrate_chain` | `DS41_C1_C2T_CALIB` |
| 3558–3604, 4497–4527 | Tails from a corpus | `DS41_CORPUS_SUFFIX_PATH` |
| 3847–3866 | `c1_dink_ctrl` | `DS41_C1_DINKELBACH` |
| 4000, 4073 | `DS41_MARGIN_IRLS`, and `survival_curve` where the drafter gave no numbers | The first is off. The second isn't reached, since `plan` always has the second number |
| 4123–4165 | Other budgets than `profiled_budget::plan` | It comes first for 2 to 64 slots |

And these it leaves out although they do change something. In all of them ds41-fast checks other drafts than the port,
so "the same drafts" in the README is meant without them:

| Lines | What | For whom | What it changes |
|---|---|---|---|
| 4473 | `SkeletonSamIndex::extend_chain` | A greedy slot alone, or two slots | More tokens after the drafter's, if the text has no such place |
| 4490 | `query_post_dspark_chain` | The same | The same |
| 4907–4933 | Masks of a grammar for each draft | A slot with a grammar | The masks, and only the drafts that the grammar allows (`Forms::fitting`) |

The first two stay out because they don't help. Both were run over seven texts, source code and documents with 145,000 places,
with the original's own headers, and what they added was compared with how the text goes on:

- **`extend_chain`** looks for a place in the text that is like the end but for the names. It would have to know which
  tokens are no names, brackets for instance, and nobody tells it. So any few tokens that differ from each other match any
  others, and of the rows that it adds, 5 of 100 are right. That is
  [entry 41](ds41-fast-bugs.md#41-other-names-match-everything) of the bugs.
- **`query_post_dspark_chain`** asks the tables once more after the drafter's tokens. It has an answer at 443 of the 145,000
  places, and never in made-up rows of JSON, SQL or Markdown. 36 of 100 rows are right.

Where the text itself goes on after the drafter's tokens, which is tried first, 30 to 53 of 100 rows are right.

`query_draft` is worth it where a copy was refused, since some before it failed. Of the rows that it gives there, 91 of 100
were right in made-up rows of JSON, all in SQL, and 97 in a list of sentences that repeat. In code and documents it
hardly ever answers.

## A pass with a branch

A branch tries another token in place of a draft, and maybe some after it. Only a slot that writes alone has one, without
a copy or a grammar, and at most one at a time. `guesses` chooses it, `Running::branch` finds a slot and pages for it, and
`drive` runs the pass:

1. `Draft`, and `heard`. If `follow` has an order, it goes to the mover right after that, before any other pass: `stage`
   allows `Follow` only as long as the last `Draft` still stands. `Books::follow` asks it, and if it says no, the plan stays
   as it is.
2. If a branch is wanted and all slots without a request still have what one left, the one that has waited longest is
   given up (`make_room`). ds41-fast does the same with at most two requests (2839 to 2866), but before it knows if there
   will be a branch.
3. `ready`, and `Stepper::next`. If the pass has one part, that part writes, and all of its drafts are in it, `side` goes
   to `Running::branch`. It gives a fork, or none if there is no slot or page. Nothing has to be given back later.
4. `Fork` with the slot, where its rows begin, and the branch. The pages that `Fork::copies` names are copied before the
   pass, as those of any other pass. Then `Run`, with the part of the fork behind the slot's own. A pass with a branch
   isn't cut into pieces. The branch's tokens are drawn like those of its slot. If `stage` or `shown` wouldn't take the
   `Fork`, for instance since a picture is still to come in that slot, the pass has no branch (`branch_off`).
5. For any slot that writes alone at a temperature above 0, `Experts`, before anything else runs. They are what `routes`
   learns from.
6. `Running::take_branched` in place of `take`, with the tokens of the slot's rows and of the branch. It says if it won.
7. `Join` with the winner, or none, and how many of its rows the slot keeps. With a winner it takes the place of
   `Shorten`. Without one the slot's own drafts are still open, so `Shorten` comes right after it.
8. `ran`, with what became of the branch.

It is proved that the mover hears of each branch as `serve` planned it (`said_of`), that its answer is split into the rows
of the slot and those of each branch, with none left over (`Rows_of`), and that `Join` is the first order after the pass
and names the branch that `serve` took, with the rows that stay (`joined` of `Books::land`). `step` proves that the
request then has the tokens that the model gives one at a time.

`Fork`, `Run` and what comes after it belong to one turn, and `prepare` only ends requests between turns. So nobody can
cancel a request between `Fork` and `Join`. All ranks get the order `Fork`. In the message of the pass a fork is one more
part, with its own slot and pages (`lead::add_branches`), so `share` stays as it is.

No branch begins in the last 12 tokens of the longest text, 1,048,576: `stage` wants room for the longest pass and a
branch.

## How the planners of the trees are called

`tree` is for a greedy slot that writes alone, and `routes` and `branch` for one with a temperature above 0. Both take
from `earns` what a microsecond is worth. `guesses` calls them.

For each slot there is an `earns::Earned` and a `routes::Routes`, both new with each request.

The tree of a greedy request is `tree::greedy(token, sure, seen, other, free, hurdle, extra, alone, tested)`, with the
lists of `Drafts`. `hurdle` is `earned.worth()`, `extra` is `alone::extra_of` of the place, `tested` is
`alone.tested()`, and `free` says that there is a slot without a request. The plan's branch has `other[4 * before]` as
its token.

The tree of any other request takes these steps. They have the same `hurdle` and `extra`:

1. `drafted = Drafted::new(last, guesses, keep, routes)`, with the raised chances and what `keep` left.
2. `best = drafted.best(routes, free, hurdle, extra)`.
3. `drafted.ask(routes, hurdle, extra, ready, best)` says whether it is worth to know what follows a second token.
   `ready` is the length of the list `after`. If the answer is `(0, more)` with `more <= ready`, the tokens are there.
   Else the order `Follow` gets them.
4. `best = drafted.followed(routes, before, tokens, seen, hurdle, extra, asked, best)`.
5. `best = drafted.or_eight(extra, tested, best)`.

`serve` then gets the plan as a `Try` with `depth = before`, and leaves the branch out if there is no slot or no page
for it.

After a pass that gave the request a token:

1. `earned.passed(tokens, time, hoped)` if the pass was what the planner chose and the request goes on. `time` is that
   of the plan and not a measured one, and `hoped` the plan's `tokens` at a temperature above 0.
2. Each row of a branch takes 1200 microseconds, for the time of `Request::learn`.
3. If a branch was taken, `miss.forget()`.
4. At a temperature above 0, `routes.learn(token, experts)` for each row that stays, in the order of the text: the last
   token's, those of the drafts that were right, and those of the branch if it won. `token` is what the row read, and
   `experts` the 24 of the answer `Experts`, without those that are 65535.

## How the tables are asked

`guess` has the tables of one greedy request. In each `plan`, `guesses` lets them learn the text's new tokens, at most 8,192 at
a time, and asks what follows once they know the whole text. A long prompt takes some passes until then, and none of them
waits for it. The answer goes to `drafts` with `Request::tell`. Where no copy is worth it, four tokens or more take the
place of the drafter's, and the source is `Table`. Each counts as 99 of 100 likely, like a copy for one or two requests.
What becomes of them changes neither the score of the drafter nor that of the copies.

What a text leads to in the eight tables depends on a number for its last 1, 2, 3, 5, 8, 13, 21 and 34 tokens. The original
computes all eight anew for each place of a text, from 87 tokens. `Learner` gets those of the next place from the ones
before: each loses its oldest token and gets the new one. The proof says that they are the numbers of the original's formula
(`further`). From pass to pass it keeps them with the last 34 tokens, and compares these first. So a new prompt, which takes up
to 8,192 places in a pass while the GPUs wait, needs a few steps for each table and place.

## What the planners read

These are all numbers that the packages for drafts take from the GPU. A float comes as its bits. "None" is
`0xffffffff`, and its chance is 0. Nothing else that ds41-fast's drafter reports is read.

The answer `Drafts` has five lists: `token*, sure*, seen*, other*, after*`.

| List | What it has | In ds41-fast | Read by |
|---|---|---|---|
| `token` | each draft of each slot, in the order of the slots and then of the depth | `primary_id` | all |
| `sure` | for each, how sure the drafter is that it is accepted | `conf` | `chances`, `alone`, `tree`, `branch` |
| `seen` | for each, how likely the token is | `p_top1` | `chances`, `tree`, `branch` |
| `other` | only if one slot drafted: for each draft the second token, its chance, the third token, its chance | `fork_alt_id`, `p_top2`, `fork2_alt_id`, `p_top3` | `tree` takes the second one, `branch` both |
| `after` | only if one slot drafted, and its first draft has a second token: the `min(depth - 1, 2)` tokens that would follow that one, each with its chance | `graph_y` | `branch` |

At a temperature above 0, the chances say how likely the token wins with the noise that the target will use
(`kFlagGumbelPosterior`). At 0 they are plain chances among all tokens. The temperature alone decides which it is.

`branch` may want to know what follows another second token. That needs a second launch, since the head of the drafter
runs again (`draft_dspark_fork_continuation`). It is the order `Follow`, number 56, between `Draft` and `Run`. It has
three words: how many drafts are before the branch, the branch's first token, and how many tokens are wanted after it (1
or 2). It is never deeper than the drafts: `before + 1 + wanted <= depth`. The answer is `Drafts` again, with the tokens
in `token` and their chances in `seen`.

After a pass of one slot with a temperature above 0, `branch` reads `Experts` (order 32) for the rows that stay: the
slot's own rows up to the last accepted draft, and those of the branch if it won. A row with 65535 is left out.

## Not reached by default

These are left out. Behind each is what would have to be set.

- Block and token checks, and all that is only for them: `DS41_SPEC_VERIFY_MODE`. That is `ds41_stochastic_sam.hpp`,
  `ds41_ot_fork_exact.hpp`, the tables of `ds41_propcal.hpp`, and the small batches of the lines 1840 to 1895. Their own
  switches are on, but the default check with shared Gumbel noise never asks for them.
- `ds41_smdp_rls_control.hpp`: `DS41_SMDP_RLS`.
- Drafts from what other requests said: `DS41_SPEC_MEM`, which the script sets to 0.
- `ds41_c1_dinkelbach.hpp` as a planner: `DS41_C1_DINKELBACH` or `DS41_C1_EXPERT_AWARE_TREE`.
- `ds41_c1_gpu_pipeline.cuh`: `DS41_C1_GPU_PIPELINE`.
- `ds41_oco_sam_hfd.hpp`: `DS41_OCO_GUMBEL_CAL`, `DS41_OCO_LOGIT_TEMP` and `DS41_SAM_SOFT_PRIOR`. The numbers go through
  unchanged. The guard for fast weights is on, but these are off for 64 slots.
- `ds41_joint_survival.hpp`: `DS41_JOINT_PREFIX_SURVIVAL`.
- The logistic correction `C2TWeights`: `DS41_C1_C2T_CALIB`.
- Copies from a corpus: `DS41_CORPUS_SUFFIX_PATH`.
- Measured prices: `DS41_C1_TREE_V2_PLANT_ID`. With `DS41_BATCH_INVARIANT_EXACT=1` they are never used.
- The sweep that measures the table of prices: `DS41_PROFILED_BUDGET_SWEEP`.
- A chain from the text after a sampled tree: `DS41_C1_ROUTING_SAM_CHAIN`.
- Statistics and traces: `DS41_W4_PRUNE_STATS`, `DS41_TRACE_DUMP_PATH`.
