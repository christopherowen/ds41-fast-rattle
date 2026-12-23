# What decides the drafts of a pass

Rank 0 decides before each decode pass where drafts come from, how many each slot gets, and which of them are checked.
This is a list of these decisions in ds41-fast at d29e908, with what runs by default. The lines are of
`src/engine/12_step_tp4.cuh` where no file is named. "Ported" names the package here.

"By default" means what `scripts/cluster_4x_start.sh` starts: four ranks, 64 slots, and the switches it sets itself. One
of them decides about drafts: `DS41_SPEC_K=5`. Without the script the engine's own default is 0
(`src/engine/14_c_api.cuh:709`), and then nothing is drafted at all, not even copies. `CliConfig` has no option for it.
The script also sets `DS41_CONC_UNIFY`, `DS41_C1_TREE_COST_V2` and `DS41_C1_DUAL_CONF_CUTOFF` to 1, which is what the code
does without them. The values below were printed by a small program that calls each `from_env` of the original with no
`DS41_*` set.

## The kinds of passes

| Slots that decode | Sampling | Drafter's depth | What is checked |
|---|---|---|---|
| 1, and no other request | greedy | 5, 6, 7 or 8 by what was accepted | depth and siblings chosen together, or a copy |
| 1, and no other request | temperature above 0 | the same | a tree with at most one branch, or a copy |
| 1, but others wait or read their prompts | any | 5, or 7 after 5 accepted drafts | the same trees, or a copy; then the text's tail |
| 2 to 7 | any | 5, or 7 for a slot whose runs are long | shares by expected tokens per time |
| 8 to 16 | any | 3, 5 or 7, the same for all slots | the same |
| 17 to 64 | any | 4, 3 or 2 rows for each slot | the same |

A grammar changes little: its slot has no branches and no wrong-path reuse, and the drafts get masks. That is
in the lines 4925 to 4955 and belongs to the grammars.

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
| A copy from the text for one stream | 2433–2475, `select_pld_draft` | on: greedy, or `top_p` 1 and `top_k` 0 | text, match, drafts | `alone`: `copies` finds it |
| A copy from the text otherwise | 2478–2513, `AdaptiveWideCopyPolicy` | on | text, what copies did before | `drafts`: `copies` finds it, `habits` says how long |
| A guess from tables of what followed what | 2583–2620, `query_draft` in `ds41_tage_ras.hpp` | on for greedy slots without a copy: a table of 3.4 MiB for each request | the last 34 tokens | `guess` |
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
| Going on after the drafts from the text | 4215–4560 | on for 1 or 2 requests, up to 4 tokens | text with the drafts | `alone`: `copies` finds it |
| Whether a branch has its pages | 4588–4850 | on | free pages | `serve` |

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

## What the loop holds, and when it calls what

For each slot the loop holds a `drafts::Request`. It makes one with `Request::new(tokens, heat, at, left)` when the
prompt is read and its first token is there: `tokens` are the prompt and that token, `at` is the place of that token,
and `left` is how many more may come. A slot without a request has `Request::new(&[], Heat::Greedy, 0, 0)`, which
never gets a draft. `heat` comes from `chances::heat_of`, with the temperature as the bits of a float.

For the engine it holds `Limits`, which never changes, and a count of the passes with slots that decode. In `Limits`,
`places` is the length of the model, `rows` how many rows a pass may have, and `heads` for how many the mover gives
chances.

Before a pass, with the slots that `step` chose in `who`:

1. `plan(all, who, limits, turn)` says for each slot where its drafts come from. For `Source::Copy(copy)` they are
   `text().tokens()[copy.from..]`.
2. If `deepest(sources)` isn't 0, the drafter makes so many tokens for each slot with `Source::Drafter`, in the order
   of `who`. Its answer is a rectangle, so it also makes tokens that nobody uses.
3. With two slots or more, `cut(all, who, sources, seen, sure, limits, turn)` says how many drafts of each slot are
   checked. `sure` are the drafter's confidences and `seen` the chances of the draw, both as bits of floats, `deepest`
   for each slot that the drafter worked for. `seen` may be empty, but the C++ has both. A slot that decodes alone has
   all its drafts checked.
4. A pass has one row for each slot, and one for each draft that is checked. That is never more than `rows` or 192,
   and no draft stands after a request's last token or the model's last position. Whether the slot has pages for its
   drafts is the pool's to say. If it hasn't, the loop takes fewer drafts, and says so in step 5.

After a pass, for each slot:

5. `learn(source, chances, checked, accepted, more, tokens)`. `source` is what `plan` said, `chances` are the slot's
   eight numbers in `Cut::chances` (none if it decoded alone), `checked` is how many drafts were in the pass,
   `accepted` how many of these were right, and `tokens` what the request got, with the one that the model chose
   itself. `more` is the time of other rows of this slot, 0 without any.

## The same with one request

While the engine holds only one request, `alone` takes the place of `plan` and `cut`. For each slot the loop also
holds an `alone::Alone`, a `misses::Miss`, an `earns::Earned`, a `routes::Routes` and a `guess::Guess`, all new with
each request.

Before a pass:

1. `most` is the least of 8, `request.room(places)` and `rows - 1`, and `extra` is `extra_of(request.at())`.
   `alone.depth(most, extra)` is the drafter's depth. If it is 0, there are no drafts.
2. A copy comes first. If the request is greedy, or has `top_p` 1 and `top_k` 0, then `copy` is
   `request.text().propose(depth)` and `alone.copy(copy.count, copy.matched, depth, extra)` says how much of it is
   taken. With other sampling `request.source(depth, most)` decides. If there is a copy, the drafter doesn't run, and
   nothing more is chosen.
   If there is none and the request is greedy, `guess.drafts(text, depth)` may have at least four tokens. They count as
   a copy.
3. For a sampled request without a grammar, `miss.raise(at, guesses, drawn)` changes how likely the drafter's tokens
   are. `drawn` says that these chances are those of the draw. After that `miss.forget()`.
4. `keep(sure, first, temperature)` says how many of the drafts stay. `sure` are the drafter's confidences, read with
   `chances::read`, and `first` the raised chances of its own tokens. Then comes the tree, see below.
5. Without a tree, and also with two requests after `cut`, `go_on(request.text(), drafts, most, rows)` lets up to four
   tokens of the text follow the drafter's. Here `most` isn't more than `keep` left, and `rows` is what the pass has
   left. With two slots a pass has 12 rows in all.

After a pass that gave the request a token:

6. `alone.drafted(count, accepted, tokens, extra)`, where `count` are the drafter's tokens in the pass, also if there
   were none, or `alone.copied(count, accepted)` after a copy. `extra` is that of step 1. Tokens of the text after the
   drafter's count in neither.
7. `miss.learn(at, chosen, accepted)` with what the model chose in each row of the drafts, for any slot whose request
   goes on, and in passes with several slots too. If a branch was taken or there is a grammar, `miss.forget()`.
8. `request.learn` as above, without chances. `checked` are the drafter's tokens, and the time of those that followed
   goes into `more`: 1750 for each, and 1200 for each row of a branch.
9. `earned.passed(tokens, time, hoped)` if the pass was a plan of `tree` or `branch`, or the drafts that these kept,
   and the request goes on. `time` is that of the plan and not a measured one, and `hoped` the plan's `tokens` at a
   temperature above 0.
10. At a temperature above 0, `routes.learn(token, experts)` for each row that stays, in the order of the text: the
    last token's, those of the drafts that were right, and those of the branch if it won. `token` is what the row
    read, and `experts` the 24 of the answer `Experts`, without those that are 65535.
11. `guess.learn(text, from)` with the text's new tokens, for a greedy request. The first call has the whole prompt.

The tree of a greedy request is `tree::greedy(token, sure, seen, other, free, hurdle, extra, alone, tested)`, with the
lists of `Drafts`. `hurdle` is `earned.worth()`, `tested` is `alone.tested()`, and `free` says that there is a slot
without a request. The plan's branch has `other[4 * before]` as its token.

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
