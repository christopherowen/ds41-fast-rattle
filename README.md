# spark-ds41f-rattle

A port of [ds41-fast](https://github.com/knapcio/ds41-fast), the C++ and CUDA engine that runs DeepSeek-V4.1-Flash on
four DGX Sparks, to [Rattle](https://github.com/anthropics/rattle). Rattle is a language like Rust in which each
function states what it does, and the build fails unless a proof shows that it does that.

**This is not an engine yet.** It can't load a model or answer a request. It has the first parts of one, each proved:

| Part | What its contract says | State |
| :--- | :--- | :--- |
| `plan` | KV pages and capacity; which prefill slices share a forward pass, with every slice in one pass exactly once and no pass that could have been fuller | Proved |
| `order` | Which prompt prefills next, and that a long one waits for at most 3 short turns | Proved |
| `pool` | The page tables: no page is lost, given out twice, or in one table twice, through growth, truncation, prefix sharing, forks and the copy before a write. Above them, the four tables of each slot: what a slot wrote stays readable, and it never writes to a page that another one reads. The pages that a fork copies to are free, so no copy overwrites what another slot has | Proved |
| `admit` | What a request begins with, and which slots go for it. A request gets every page that it can come to need before it starts, so none runs out of them later. A slot goes only if the request doesn't fit without that, and it is always the one that the rule names. A request is refused only if the slots that run leave no room, and then nothing has changed. After a request ends, there is room for the same one again | Proved |
| `resume` | What a prompt may reuse of another slot, and how it goes on from a checkpoint, also from one shortly before the end of another prompt: each row that counts is computed by the same kernels, from exact inputs, as in a prompt that reuses nothing. It takes the least work of all plans that do that. The other slot may still run, and then a prompt can wait for it, but never for one that waits itself. All ranks vote on it, and never end with different ideas of a slot, even if the network fails for some of them | Proved |
| `store` | Where the checkpoints near the end of each prompt lie in memory: a slot only reads what was computed for its own tokens and has not been overwritten, exactly one rank keeps each row, and all that can be kept is, unless there is no room | Proved |
| `accept` | Which draft tokens a slot takes after a pass that verified them: for any model, exactly those that it gives one at a time. Each row that the slot keeps was computed from those tokens | Proved, for drafts that are compared with the model's own tokens |
| `serve` | The loop that ties `admit`, `pool` and `accept` together, from a request to its last token: if the GPU computes each part of a pass rightly from the rows that the part reads, every request gets exactly the tokens that the model gives one at a time. That holds whatever else runs, whatever it shares with other requests, whatever is evicted, and whichever drafts it gets, also after others were cancelled, and if it waited for another request and then went on from that one's rows. No part of a pass writes to a place that another one reads or writes. Each pass that runs something brings the end nearer | Proved, for drafts that are compared with the model's own tokens. Not in it yet: the ring of a slot's last rows, and the other ranks |
| `weave` | A long chunk of a prompt may stop between two layers, let other passes run, and go on. Meanwhile requests come, end and begin again. The chunk still has the same rows and pages when it goes on, nothing else writes what it reads or reads what it writes, and what it has half written spoils nothing for the others | Proved |
| `cut` | Where such a chunk stops: only before a layer where it may, and if another long prompt waits, at the last one that is in time for the next tokens of the others. It learns from each piece what a layer costs | Proved, in whole microseconds |
| `turn` | Which slots run in the next pass, by the rules of `order`. Each request whose prompt is read gets at least one token from every pass. A prompt can wait for another one with the same start. While any request is left, something runs, whoever waits for whom. So with `serve` the loop never stalls | Proved |
| `step` | What the GPU does next, from all of these: a pass, or some layers of a long chunk. Each brings the end nearer, so the loop always ends. After each piece of a chunk, those that make tokens go first, and the chunk never waits for more than three passes in a row | Proved |
| `share` | What rank 0 tells the other ranks of each pass: the pages to copy, the tokens, and what has changed in the page tables. A rank accepts exactly the messages that rank 0 writes, and finds the very same work in them | Proved |
| `lead` | Rank 0's side of that: the message for a pass has exactly the parts and pages that `serve` planned, and every copy since the last pass | Proved |
| `orders` | What the engine tells its mover, the process that drives the GPU. Each order's message means that order and no other, and only orders that the mover takes can be written. Of an answer the engine knows at each moment if it is whole, how many bytes are missing, or that it is none | Proved |
| `reads` | Reads from the disk: how they are cut up, and when a batch is there. The pieces are the bytes that were asked for, each once and in its place, and a batch counts as read only if each piece had exactly one answer, with all its bytes | Proved. `mover-disk` makes the calls |
| `rounds` | What the four ranks send each other in the ring: which piece goes to whom, in which step, on which rail and to which place. Then each rank has every byte exactly once and in its place, each sum has each rank's part once, and no two ranks send to the same one in a step | Proved. `mover-ring` makes the calls |
| `mover-ring`, `mover-disk` | The calls to the network cards and to the disk, in Rust. They decide nothing: `rounds`, `reads` and `store` do | [Tested](mover-ring/README.md) on [stand-ins](mover-disk/README.md) for libibverbs and the kernel, and not on a Spark |
| `copies` | Drafts that are copied from a slot's own text: `find` takes what comes after the longest of the last 16 places that end as the text does, within the last 65,536 tokens. The copy stands in the text, and up to 64 tokens before it are the same as at the end | Proved |
| `shares` | How the rows of a pass are shared among slots: `share` gives each slot some of its up to eight drafts. No other way to share them, with a number of rows that the GPU has a form for, brings more tokens for its time. A pass never has more than 192 rows, or more than it may have | Proved |
| `chances` | How likely a draft is accepted, from the two numbers that the drafter gives for it, and without floats. The logarithms and powers are the sums that `specs` has, digit by digit. A number that is none, or beyond 0 and 1, does no harm | Proved. How near the sums are to the real functions is measured |
| `tree` | Which drafts of a single stream are checked when nothing is random, and which second token beside them. `best_tree` and `best_line` try all: no tree with one draft or more, and no line, brings more tokens for its time | Proved. The prices of the passes are measured, and set |
| `earns` | How much a microsecond is worth to a single stream, from what its last passes brought. It stays between 20 and 180 tokens a second | Not proved yet: the contracts are written |
| `routes` | Which experts the rows of a request's tokens went to, and how many different ones the rows of a pass need | Not proved yet: the contracts are written |
| `branch` | The same as `tree` at a temperature above 0: the second or third token of a place, and up to two after the second one. How long a pass takes also depends on the experts that its rows share. No tree that it may choose brings more | Not proved yet: the contracts are written |
| `guess` | Drafts from eight tables of what followed the last 1 to 34 tokens of the same request. If they are certain enough, the drafter isn't asked | Not proved yet: the contracts are written |
| `habits` | What a request's drafts did in its last passes, and what that says about the next ones: how many tokens in a row are accepted, and how far copies from the text are right. `choose` takes the length of a copy that brings the most tokens for its time, and no other length up to the limit brings more. Only the request's own passes count | Proved |
| `drafts` | Where the drafts of each slot come from, and how many of them a pass checks, for up to 64 slots that decode: `plan` before the drafter runs, `cut` after it, and `learn` after the pass. A pass never has more rows than it may, and no draft stands after a request's last token or the model's last position. No other way to share the rows brings more tokens for the time. What a request learns comes only from its own drafts | Proved |
| `misses` | What the model chose after the last wrong draft, as a second opinion on the next drafts. It changes how likely the drafter's tokens are, but no token comes in or goes, and chances that add up to at most 1 still do | Proved |
| `alone` | The drafts while the engine has one request: how deep the drafter goes, whether a copy from the text is worth more, how many of the drafter's tokens are checked, and what of the text follows them. All of it comes from the request's own last passes and from fixed prices | Proved |
| `wire` | What the four ranks tell each other: each message decodes to what was sent, anything else is refused, and each rank runs a prefix of rank 0's commands in its order | Proved, for text generation. Images, grammars and a few others are missing |
| `digest` | SHA-256, whole or in parts: the result is what the standard's formulas give, written out in `specs` | Proved |
| `shelf` | Where parked conversations lie on the disk, and each step that changes it. It may crash after any step, and each write that wasn't synced may be there, or not, or torn. Still every record that is found afterwards has all of its own data, every stored one is found unless it was dropped, and no block with data is forgotten. That holds whatever is asked for in between and whichever step fails | Proved, if no torn entry has the right SHA-256 |
| `label` | The bytes of that file: what is written is read again as it was, and an entry that is accepted has only blocks that exist, none of them twice | Proved |
| `recall` | Which stored conversation a prompt gets back: the one that leaves the fewest rows. What to read into which place, so that nothing is overwritten that the GPU still copies, and when to give up. How fast to write, which slot is stored next, and that all ranks use the same record or none does | Proved |
| `calls` | The thinking, the text and the tool calls in what the model writes, whole or as it comes. A call that is written as it should be is found as it is. However the text is cut into pieces, the events are in the end the same. What was sent is never taken back, nothing is lost or sent twice, and text waits only while it could still begin a marker | Proved |
| `stops` | Where an answer ends: at the first stop sequence in its text, or because the engine is done. The text that is sent is exactly the text before that, and it waits only while it could still begin a stop sequence | Proved |
| `answers` | The answers of the OpenAI and Anthropic interfaces, whole and as a stream, byte for byte. A JSON reader gets each text back as it was. A client can take the events apart again, whatever the model or a request wrote. A client that puts the pieces of a call or a text together has in the end what the whole answer has | Proved. The reader of JSON is not here yet, so the calls of custom tools in `/v1/responses` are missing |
| `pace` | When the tokens of each stream go out while a long prompt is read, and how long the engine may leave the streams waiting. No token is lost, sent twice or out of order. Nothing is held when no long prompt waits, or after a request ends for whatever reason. A held token goes out by the time that the rule promises, however many come after it, and the engine never gets more time than every reserve lasts | Proved, in whole microseconds |
| `passes` | A program around `plan`: if it exits with 0, it has read all its input and written the whole plan of it | Proved down to its ARM64 machine code |
| `kernels` | 251 of ds41-fast's CUDA kernels, in Rust for NVIDIA's cuda-oxide: the choice of a token, a slot's state, the four streams around a layer, the images, the LM head, the body of the drafter, and all of the ring between the ranks. ds41-fast launches [614](kernels/launched.txt). A verifier checks of the simpler ones that they stay inside their buffers, that no two threads write to the same place, and that the threads of a block meet at each barrier. The others check each access while they run | The same bytes as the C++ kernels on a CPU; not run on a GPU |

[docs/port.md](docs/port.md) has what comes next, and how much of ds41-fast is left: nearly all of it.
[docs/ds41-fast-bugs.md](docs/ds41-fast-bugs.md) lists the bugs that the port found in the original.

## What "proved down to its ARM64 machine code" means

The Sparks have ARM64 processors, and Rattle compiles for x86-64. [rattle-arm64](https://github.com/christopherowen/rattle-arm64/tree/main/rattle/ports/arm64)
adds a small verified backend for ARM64 Linux. `tools/arm64.sh` uses it to make an executable, and AnTT's core, the
proof checker that Rattle is built on, checks that these bytes, run by Linux, keep the program's claim. Neither
Rattle's compiler nor the backend has to be right for that.

Two programs are proved so far. The claim of `passes` is all that it is for. `tests/serve_run` has the whole step loop,
with every crate that it needs. Its claim is only that it never panics, uses no memory that it doesn't have, and does
nothing but read its input and write its output. That its tokens are right is proved of the Rattle code, not named in the
claim.

What does have to be right: the claim itself (a program's folder `claim` and the specs that it names), the models of ARM64's
instructions, of Linux's calls and of its loader, Rattle's semantics, and AnTT. The claim holds for all
arguments and every environment. The process has one thread, and may stop if its stack or memory runs out. Rattle is a
research preview that its authors say isn't maintained or audited.

## What was checked

- All proofs, by a full build. No axioms are added, and nothing is left out.
- Against the C++, on random input:

| Part | Compared with | Result |
| :--- | :--- | :--- |
| `passes` | `group_prefill_slices`, byte for byte | 16,000 requests with the x86-64 executable and 2,400 with the ARM64 one under QEMU, all the same |
| `pool` | `Ds41KvPool` with a simulated GPU | 4.7 million operations. Tables and counts are the same but for the pages' names, and each slot reads what was written for it |
| `order` and `plan` | `plan_interleaved_prefill`, `prefill_must_yield_after_chunk`, `kv_fork_pages` and `kv_valid_capacity` | 1.1 million turns and 640,000 page counts, all the same |
| `resume` | `Provenance`, `plan_best`, `checkpoint_gate`, `choose_live_donor`, `run_resume_admission`, and the plans, costs and boundaries of Layer-20 checkpoints | 5.5 million questions. The same, but `resume` finds a way for some long continuations that the C++ refuses |
| `store` | `l20_ckpt::Store`: every block, share, window and eviction | 6.5 million operations with 42 million numbers, all the same |
| `cut` | The adaptive policy of `ds41_prefill_slice.hpp` | 2.6 million pieces, 860,000 times to wait or not, and 5.5 million costs, which differ by 0.006 ms at most. 48 choices differ by rounding, 24 on purpose, and 8,570 because the C++ [stops too late](docs/ds41-fast-bugs.md#12-a-long-prompt-stops-later-than-it-could) |
| `wire` | The C++ encoders and decoders, and which way a message goes | 3.5 million requests, all the same |
| `orders` | The mover's own reader and writer, which are in Rust | 200,000 orders and 200,000 answers, half of them damaged. Both sides take the same ones and refuse the same ones |
| `reads` | `split_requests_for_mdts`, `pad_count_mod8` and `CqeBatchTracker` | 800,000 questions, all the same |
| `digest` | `sha256.rs` of the server, whole and in parts | 40,000 messages, all the same |
| `shelf` and `label` | `nvme_kv::Store` and `Writer`, with real files | 42,000 calls and 16,000 records. The file is the same byte by byte, also after 3,400 starts with 970 damaged entries, but for [what differs on purpose](docs/port.md#where-it-differs-from-the-c-on-purpose). The C++'s `nvme_kv_ctl.py` reads it too. Then 2,200 power cuts, which kept, lost or tore any write that wasn't synced: each record that was found had all of its data, and none was missing |
| `recall` | `Index`, `rows_left`, `stored_len`, the chains, `SegmentList`, `Reader` with real files, and copies of `Writer::pace` and `nvme_kv_spill_one_locked` | 200,000 questions of one record, 21,000 searches, 10,000 payloads, 1,200 records read and 1.1 million other steps, all the same but for what differs on purpose: 755 searches gave a better answer |
| `calls` | `StreamingDsmlSseState` and `parse_completion` | 122,000 answers in 7.6 million pieces. The same events and the same whole answers, but the end of a broken call is [told sooner](docs/port.md#where-it-differs-from-the-c-on-purpose) |
| `stops` | `decode_step_with_stop_filter` and `run_stream_to_completion_with_stops_and_pending` | 203,000 answers in 3.4 million steps. The same text, reason and count, but `stops` always names the shortest of two stop sequences at one place |
| `answers` | `format_openai_chat_response_with_stop`, `format_anthropic_message_response_with_stop`, the code that writes in the three `serve_parsed_*_live`, and `Envelope`, `Output` and `generate` of `responses.rs` | 85,000 answers, each in 10 forms, with 1.9 GB of text, all the same byte for byte |
| `rounds` | What four `GpuDirectRingProxy` post, for all sizes that the engine asks for and for others | 29,516 questions. 24,869 of them need 844,140 pieces, and all are the same |
| `pace` | `Hub`, `Ledger`, `Reserve` and `Pacer` of `pace.rs`, with a clock that the test sets, and the settings | 37,000 plays with 870,000 steps and 19 million tokens, all the same: what goes out, when the next one does, and the time for the engine |
| `copies` | `PromptLookup::propose` and `propose_for_tail` | 236,000 questions about 8,000 texts, also ones longer than the C++ remembers, all the same |
| `shares` | `profiled_budget::plan` with the default `CostTable` | 100,000 passes with 1,487,054 slots, also ones at their limit: the same shares in all |
| `chances` | `profiled_budget::accept_probability` | 2 million questions, a quarter of them with a number that is none. At most 0.000023 apart, and the C++ is as far from the same formula in doubles |
| `habits` | `RunScore`, `AdaptiveWideCopyPolicy` and `copy_survival` | 701 requests with 1.5 million steps: 300,000 lengths of copies all the same, 299,000 means within 0.00014 and 1.2 million chances within 0.00000005 |
| `drafts` | The lines 2044 to 2745, 4002 to 4190 and 5691 to 5782 of `step_locked_tp4`, written again around `plan_depths`, `predraft_slot_cap`, `compute_predraft_compaction_plan` and the functions above | 95,971 passes of 25,415 requests, with 1,383,568 slots: the same sources, counts and shares, but for one depth at a bound, where the comparison left out the 173 passes after it |
| `misses` | `WrongPathReuseState` and `apply_wpr_v2_multi_depth` | 284,877 passes with 1,197,851 guesses, 122,397 of them raised: all within 0.0000000005 |
| `alone` | `C1AdaptiveDepthState`, `StaticSpecCostTable`, `dual_conf_prefix_limit`, and the tail from the text of `step_locked_tp4` | 1,846,534 questions in 1,000,000 passes, 146,504 of them with a copy and 15,522 with eight drafts, and 61,165 cuts: the same answers |
| `admit` | The admission loop of `ds41_submit`, `KvAdmissionBudget`, `ParkedSlotPrefixManager` and `Ds41KvPool` together, with a simulated GPU | 1.45 million operations. The same choice, slot, evictions, tables and order of last use after each |

`accept`, `serve`, `weave` and `step` have no counterpart in the C++ that could be called alone: there they are in the
middle of files of thousands of lines. `share` and `lead` differ from the C++ on purpose. For all but `accept`, and for
`turn`, `tests/serve_check.cpp` plays the GPUs of four ranks with a toy model. Each rank has pages of its own, and every
token depends on all that a slot reads through its page tables on all four. Ranks 1 to 3 are processes that know only
the messages from rank 0. It runs the parts of a pass in any order, and a long chunk in pieces with other passes between
them. In 200 random schedules with 400,000 requests and 7.6 million tokens, each request got the tokens that the model
gives alone. 22,700 of them were cancelled, and 15,100 waited for another one. 135,000 chunks ran with 171,000 stops and
408,000 passes in between, and 13,000 of them were dropped in the middle. If it leaves out a copy of a page, changes an
entry, also one of a chunk that has stopped, or takes a wrong draft, on purpose, the tokens differ. A changed bit in a
message shows too: the rank refuses the message, or the pass or the tokens differ. The ARM64 executable of the same
program, under QEMU, gave the same as the x86-64 one in 40 other schedules of 1,000 requests.

- With bugs put in, one at a time, to see if the proofs refuse them:

| Part | Refused | The others |
| :--- | :--- | :--- |
| `pool` | 38 of 38 | |
| `admit` | 73 of 73 | |
| `resume` | 55 of 55 | |
| `store` | 88 of 88 | |
| `accept` | 13 of 13 | |
| `serve` | 59 of 59 | |
| `turn` | 40 of 40 | |
| `weave` | 21 of 21 | |
| `cut` | 73 of 73 | |
| `step` | 72 of 72 | |
| `share` | 29 of 29 | |
| `lead` | 10 of 10 | |
| `orders` | 29 of 29 | One got through at first: `take` could ask for more bytes when none were missing. Its contract refuses that now |
| `reads` | 22 of 22 | |
| `calls` | 24 of 24 | |
| `stops` | 20 of 20 | |
| `answers` | 32 of 32 | |
| `rounds` | 30 of 30 | |
| `pace` | 30 of 30 | |
| `wire` | 23 of 23 | |
| `digest` | 24 of 24 | |
| `shelf` | 30 of 30 | |
| `label` | 26 of 26 | |
| `recall` | 46 of 46 | |
| `copies` | 24 of 24 | |
| `shares` | 26 of 26 | |
| `kernels` | 6 of 7 | One, which does no harm: a page that is copied to itself. That condition is gone now |

- `mover-ring` and ds41-fast's ring, on a [stand-in](tests/trace/verbs) for libibverbs that connects four processes and
  delivers writes in any order that RDMA allows. 60 rings with ranks of both, 40 with the port's only and 10 with
  ds41-fast's only did 1,130 operations for the GPU and 614 exchanges between CPUs. Each result was the one that plain
  arithmetic gives. In 12 more scripts both posted the same 19,974 writes and calls. In 90 rings one call failed in one
  rank, or its cable was pulled. In 82 of them all four ranks stopped, and in 8 the rank could do without that call, as
  ds41-fast's does.
- `mover-disk` and ds41-fast's readers, on a [stand-in](tests/trace/disk) for the kernel. They made the same 124,128
  calls in 100 scripts, with the same bytes and files. In 200 more scripts, with 228,375 calls, a call or a read failed
  in 159. Again there was no difference, but for 22 that failed while the reader started only the results were compared.
- 62 bugs that were put into `mover-ring` and `mover-disk`, one at a time. The checks missed 17 of them at first and were
  made sharper. Now they find all.
- How lanes, blocks, kernels, the CPU and the network card hand data over, against NVIDIA's memory model:
  [tests/litmus](tests/litmus) has each pattern of ds41-fast and of our kernels as a small test, and two model checkers
  say if the reader can miss the data. Ours are sound. Three of the original's aren't, and are in the bug list.
- The arithmetic of 28 of those kernels, on a stand-in for the GPU where each lane is a thread of the CPU: it gives what the
  references in `kernels` say. That isn't the comparison with the C++ kernels on a GPU, which hasn't been run.
- Each ported kernel against the C++ one, by running the PTX of both on the CPU: [tests/ptx](tests/ptx). Both write the same
  bytes, also where the assembler is free to round a sum in one of two ways. In the Rust one, a flag or a
  barrier orders any two accesses that could race. It orders memory at least as strictly as the C++, and waits for the kernel
  before it where the C++ does.

- The ARM64 executables under the kernel that the Sparks run, 7.0.0-1019-nvidia-64k with its pages of 64 KiB, in an
  emulated computer: small programs, `passes`, and `serve_run` with 16 recorded schedules, half of them as rank 0 and half
  as another rank. Each gave the same as on x86-64.

Not checked: anything on a DGX Spark. The processor was emulated in each of these, and no kernel has run on a GPU.

## Building

You need x86-64 Linux, Bazel, and [Rattle built from source](https://github.com/anthropics/rattle/blob/main/rattle/README.md#building-from-source)
at the commit in `upstreams.json`, in a folder `rattle` beside this one. Building Rattle takes hours, once.

```sh
bazel build //plan //order //pool //admit //resume //store //accept //serve //turn //weave //cut //step //share //lead //orders //reads //rounds //wire //digest //shelf //label //recall //pace //passes   # checks every proof
python3 tests/mutants.py pool                                          # puts bugs in, and expects the proofs to fail
```

The comparisons with the C++ are `tests/*_diff.*`. Each says at its top how to build and run it.

For ARM64, take `rattle/ports/arm64` from rattle-arm64 at its commit in `upstreams.json`:

```sh
./retarget.sh ../rattle/rattle ../for-arm64/rattle     # about 15 minutes, once
./merge.sh ../rattle/rattle ../arm64-theories
RATTLE=../for-arm64/rattle THEORIES=../arm64-theories tools/arm64.sh passes passes-arm64      # or tests/serve_run
```

The kernels build on a Spark, with CUDA 13.5 (`nvcc` 13.5.79 was used), LLVM 21 and Lean 4.33.1. `kernels/core/Cargo.toml` says where cuda-oxide goes. [docs/kernels.md](docs/kernels.md) says how to port one.

```sh
(cd kernels/core && cargo oxide build --arch sm_121a)
```

## Licence

MIT, as ds41-fast is: see `LICENSE`. The files in `passes` that say `Apache-2.0` come from Rattle's own programs, with
changes that each file names, and are under `licenses/Apache-2.0.txt`.
