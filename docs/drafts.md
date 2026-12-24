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
| 1, but others wait or read their prompts | any | 5, or 7 after 5 accepted drafts | the drafts as they are; or a copy; then the text's tail |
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
| A guess from tables of what followed what | 2583–2620, `query_draft` in `ds41_tage_ras.hpp` | on for greedy slots without a copy: a table of 3.4 MiB for each request | the last 34 tokens, brackets that are open | |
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
| The tree of one stream, sampled | 3480–3870, `ds41_c1_routing_tree.hpp` | on, one branch of up to 3 tokens | three candidates for each depth, experts of tokens seen before | |
| The tree of one stream, greedy | 3892–4000, `ds41_c1_opt_tree.hpp` | on | the same without experts | |
| A line of 8 drafts instead of the tree | 3839–3868, `should_choose_linear_k8` | on | prices, whether 9 rows were tried | |
| The other token of the last miss as a branch | `WrongPathReuseState` in `ds41_gumbel_top8_switch.hpp` | on, one stream, sampled | what the target chose after a miss | `misses` changes the chances |
| Going on after the drafts from the text | 4215–4560 | on for 1 or 2 requests, up to 4 tokens | text with the drafts | `alone`: `copies` finds it |
| Whether a branch has its pages | 4588–4850 | on | free pages | |

## After the check

| What is learnt | Where | By default | Ported |
|---|---|---|---|
| Score of how long runs are | 5575–5880, `RunScore` | on | `habits` |
| What copies did | the same, `observe_wide`, `observe_narrow` | on | `habits` |
| Depth for one stream | `C1AdaptState` | on | `alone` |
| What a step brought against its plan | 6096–6150, `TreeRenewalState` | on | |
| Experts of a token | `route_history`, `expert_affinity` | on | |
| Other token after a miss | `wpr_state` | on | `misses` |

## What the loop calls

The package `guesses` holds what each request has learnt, and calls the others in the order of `step_locked_tp4`. The
loop has one `Guesses`, made with `Limits`: `places` is the length of the model, `rows` how many rows a pass may have,
and `heads` for how many the mover gives chances.

1. Before a pass in which slots write, `plan(writers, held)`. A `Writer` is a slot with its request's number, its
   sampling, how many tokens may still come, whether it may draft now, and its whole text. `held` is how many requests
   the engine has, also those that wait: with one, its own rules decide, and with up to two, text may follow the
   drafter's tokens. If there is an order, the mover gets it.
2. `heard(answer)` with the answer to that order. If it is false, no slot has drafts.
3. `ready(writers)` has the drafts of each slot number, whenever the pass runs. It may be asked more than once, and
   the writers may be others than those of `plan`: a plan goes only with its own request, and only while the text is
   the same.
4. After the pass, `ran(slot, id, checked, chosen, tokens, more)` for each slot that wrote, also for one without
   drafts. `checked` is how many of its drafts were in the pass, which may be fewer if there weren't pages for all of
   them.

What happens inside, with several slots:

1. A slot that has another request than before, or whose text isn't the one that `guesses` knows, begins anew from its
   text. So does one that wasn't among the writers of the last `plan`.
2. `drafts::plan` says where each slot's drafts come from. If the drafter has something to do, that is the order.
3. `drafts::cut` says from the drafter's numbers how many of them are checked. A slot that writes alone while others
   wait has all of them checked, but for those that `alone::keep` leaves out.
4. With up to two requests, `alone::go_on` lets up to four tokens of the text follow the drafter's. Two slots have 12
   rows together then.
5. After the pass, `Request::learn` gets the drafts that came from its source. What followed them only counts as time:
   1750 microseconds for each.

With one request in the engine:

1. `alone` says how deep the drafter goes. A copy from the text comes first, by the rule of `alone` if the request is
   greedy or has neither `top_p` nor `top_k`, and otherwise by the usual one.
2. `misses` changes how likely the drafter's tokens are, and `alone::keep` leaves out the unlikely ones. Both need a
   sampled request, and both also work for a slot that writes alone while others wait.
3. After the pass, `alone` hears what became of the drafts too. `misses` hears it in every pass: it keeps what the
   model chose after the first wrong draft.

Branches aren't in it yet. The next part says what they need.

## What branches need from the loop

None of this is written yet. A branch tries another token in place of a draft. Only a slot that writes alone has any,
and only without a copy or a grammar. The packages for the trees choose it, `Stepper::branch` finds a slot and pages for it,
and the mover has the orders `Follow`, `Fork` and `Join`.

`guesses` would get two more questions, and one of its functions would hear more:

- `follow(&self) -> Option<Order>`, after `heard`: whether it is worth to know what comes after a second token.
  `followed(&mut self, answer) -> bool` takes the answer. That is again `Drafts`, with `tokens` and `seen`.
- `tries(&self, slot, id, free) -> Vec<Try>`, beside `ready`: the branches of this pass. `free` says whether a slot is
  free. A tree may also have fewer drafts of its own than the plan without one, so with branches `ready` must know what
  `tries` says.
- `ran` also hears which branch won and how many rows the branches had, and, at a temperature above 0, the answer
  `Experts`.

The loop would do this for a pass:

1. `Draft`, and `heard` as now. If `follow` has an order, it goes to the mover right after that, before any other pass:
   `stage` allows `Follow` only as long as the last `Draft` still stands.
2. `ready`, and `Stepper::next` as now. If the pass has one part, and that part writes, `tries` goes to
   `Stepper::branch`. It gives the forks that got a slot and pages, maybe none. Nothing has to be given back later.
3. With forks, the order `Fork` with the slot, where its rows begin, and the branches. The pages that `Fork::copies`
   names are copied before the pass, as those of any other pass. Then `Run`, with the parts of the forks behind the
   slot's own. A pass with forks isn't cut into pieces.
4. If the temperature is above 0, `Experts`, before anything else runs.
5. `Stepper::take_branched` in place of `take`, with the tokens of the slot's rows and of each branch. It says who won.
6. `Join` with the winner, or none, and how many rows the slot keeps. It has to come after every `Fork`, also if nobody
   won. It takes the place of `Shorten` for this slot.
7. `ran`, with the winner.

If the request ends or is cancelled between `Fork` and `Join`, the `Join` still has to come first, without a winner. The
other ranks need the forks too, so `share` has to carry them with the pass.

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
