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
| `accept` | Which draft tokens a slot takes after a pass that verified them: for any model, exactly those that it gives one at a time. Each row that the slot keeps was computed from those tokens. If a row has numbers that aren't any and its token is needed, the text ends there with an error | Proved, for drafts that are compared with the model's own tokens |
| `serve` | The loop that ties `admit`, `pool` and `accept` together, from a request to its last token: if the GPU computes each part of a pass rightly from the rows that the part reads, every request gets exactly the tokens that the model gives one at a time. That holds whatever else runs, whatever it shares with other requests, whatever is evicted, and whichever drafts it gets, also after others were cancelled, and if it waited for another request and then went on from that one's rows. No part of a pass writes to a place that another one reads or writes. If a request needs a row whose numbers aren't any, it ends with an error, nothing of its slot is used again, and the others go on. Each pass that runs something brings the end nearer | Proved, for drafts that are compared with the model's own tokens. Not in it yet: the ring of a slot's last rows, and the other ranks |
| `weave` | A long chunk of a prompt may stop between two layers, let other passes run, and go on. Meanwhile requests come, end and begin again. The chunk still has the same rows and pages when it goes on, nothing else writes what it reads or reads what it writes, and what it has half written spoils nothing for the others | Proved |
| `cut` | Where such a chunk stops: only before a layer where it may, and if another long prompt waits, at the last one that is in time for the next tokens of the others. It learns from each piece what a layer costs | Proved, in whole microseconds |
| `turn` | Which slots run in the next pass, by the rules of `order`. Each request whose prompt is read gets at least one token from every pass. A prompt can wait for another one with the same start. While any request is left, something runs, whoever waits for whom. So with `serve` the loop never stalls | Proved |
| `step` | What the GPU does next, from all of these: a pass, or some layers of a long chunk. Each brings the end nearer, so the loop always ends. After each piece of a chunk, those that make tokens go first, and the chunk never waits for more than three passes in a row | Proved |
| `share` | What rank 0 tells the other ranks of each pass: the pages to copy, the tokens, and what has changed in the page tables. A rank accepts exactly the messages that rank 0 writes, and finds the very same work in them | Proved |
| `lead` | Rank 0's side of that: the message for a pass has exactly the parts and pages that `serve` planned, and every copy since the last pass | Proved |
| `orders` | What the engine tells its mover, the process that drives the GPU. Each order's message means that order and no other, and only orders that the mover takes can be written. Of an answer the engine knows at each moment if it is whole, how many bytes are missing, or that it is none | Proved |
| `reads` | Reads from the disk: how they are cut up, and when a batch is there. The pieces are the bytes that were asked for, each once and in its place, and a batch counts as read only if each piece had exactly one answer, with all its bytes | Proved. The calls to `io_uring` are missing |
| `wire` | What the four ranks tell each other: each message decodes to what was sent, anything else is refused, and each rank runs a prefix of rank 0's commands in its order. What a step leaves goes with the next message, and the ranks do the same as if it had come alone | Proved |
| `links` | How the four ranks reach each other over TCP: what one receives is what another sent, whole and in order, or the links are broken and stay so. Every wait ends by its deadline. A vote says yes only if all ranks said yes, and no two ranks end it with different results. No rank goes on with one of another build, job or number, or with one whose settings differ. Rank 0 also sends orders as they are and gets answers of any length, and it can wait for them together with other sockets | Proved, if TCP keeps the order of its bytes. That a computer which lost power is noticed rests on Linux's keepalive |
| `crew` | One order at a time on all ranks: the movers of any two ranks get the same orders, but for a `Map` that one of them had no memory for, and its `Unmap`. No order goes out before all ranks have answered the last one | Proved, over the whole history of both state machines |
| `slabs` | Which slabs of pages get memory before a request is admitted, and which lose it. What gets some had none, and is enough or all there is. What loses it has none of its pages in use. After a refusal it doesn't ask for as many again before some rank has more memory | Proved. `pool` has no free page without memory, and none in a table |
| `digest` | SHA-256, whole or in parts: the result is what the standard's formulas give, written out in `specs` | Proved |
| `shelf` | Where parked conversations lie on the disk, and each step that changes it. It may crash after any step, and each write that wasn't synced may be there, or not, or torn. Still every record that is found afterwards has all of its own data, every stored one is found unless it was dropped, and no block with data is forgotten. That holds whatever is asked for in between and whichever step fails | Proved, if no torn entry has the right SHA-256 |
| `label` | The bytes of that file: what is written is read again as it was, and an entry that is accepted has only blocks that exist, none of them twice | Proved |
| `recall` | Which stored conversation a prompt gets back: the one that leaves the fewest rows. What to read into which place, so that nothing is overwritten that the GPU still copies, and when to give up. How fast to write, which slot is stored next, and that all ranks use the same record or none does | Proved |
| `calls` | The thinking, the text and the tool calls in what the model writes, whole or as it comes. A call that is written as it should be is found as it is. However the text is cut into pieces, the events are in the end the same. What was sent is never taken back, nothing is lost or sent twice, and text waits only while it could still begin a marker | Proved |
| `stops` | Where an answer ends: at the first stop sequence in its text, or because the engine is done. The text that is sent is exactly the text before that, and it waits only while it could still begin a stop sequence | Proved |
| `answers` | The answers of the OpenAI and Anthropic interfaces, whole and as a stream, byte for byte. A JSON reader gets each text back as it was. A client can take the events apart again, whatever the model or a request wrote. A client that puts the pieces of a call or a text together has in the end what the whole answer has | Proved. The reader of JSON is not here yet, so the calls of custom tools in `/v1/responses` are missing |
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
| `wire` | The C++ encoders and decoders, which way a message goes, and what goes along with it | 4.2 million requests. The same, but `wire` refuses more of the messages with a changed word |
| `links` | `parse_peers_csv` | 110,000 lists of ranks. 25,000 are the same in both, and the C++ takes 1,280 more |
| `crew` | The parser of `/proc/meminfo`, `estimate_required_mem_mib` and `fits_mem_floor` | 800,000 texts and 800,000 sums, all the same |
| `slabs` | `select_slabs_to_map`, `select_slabs_to_shrink` and `plan_shrink_slabs` | 830,000 questions, all the same. Then 296,000 times slabs of `pool` got memory or were to lose it while slots took pages and gave them back, and each page in use had memory |
| `orders` | The mover's own reader and writer, which are in Rust | 200,000 orders and 200,000 answers, half of them damaged. Both sides take the same ones and refuse the same ones |
| `reads` | `split_requests_for_mdts`, `pad_count_mod8` and `CqeBatchTracker` | 800,000 questions, all the same |
| `digest` | `sha256.rs` of the server, whole and in parts | 40,000 messages, all the same |
| `shelf` and `label` | `nvme_kv::Store` and `Writer`, with real files | 42,000 calls and 16,000 records. The file is the same byte by byte, also after 3,400 starts with 970 damaged entries, but for [what differs on purpose](docs/port.md#where-it-differs-from-the-c-on-purpose). The C++'s `nvme_kv_ctl.py` reads it too. Then 2,200 power cuts, which kept, lost or tore any write that wasn't synced: each record that was found had all of its data, and none was missing |
| `recall` | `Index`, `rows_left`, `stored_len`, the chains, `SegmentList`, `Reader` with real files, and copies of `Writer::pace` and `nvme_kv_spill_one_locked` | 200,000 questions of one record, 21,000 searches, 10,000 payloads, 1,200 records read and 1.1 million other steps, all the same but for what differs on purpose: 755 searches gave a better answer |
| `calls` | `StreamingDsmlSseState` and `parse_completion` | 122,000 answers in 7.6 million pieces. The same events and the same whole answers, but the end of a broken call is [told sooner](docs/port.md#where-it-differs-from-the-c-on-purpose) |
| `stops` | `decode_step_with_stop_filter` and `run_stream_to_completion_with_stops_and_pending` | 203,000 answers in 3.4 million steps. The same text, reason and count, but `stops` always names the shortest of two stop sequences at one place |
| `answers` | `format_openai_chat_response_with_stop`, `format_anthropic_message_response_with_stop`, the code that writes in the three `serve_parsed_*_live`, and `Envelope`, `Output` and `generate` of `responses.rs` | 85,000 answers, each in 10 forms, with 1.9 GB of text, all the same byte for byte |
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

`tests/links_check.cpp` starts four ranks as processes that talk over loopback, and tries to get them to disagree. It
halts or kills one, asks one too late or for something else, cuts a link or puts garbage into it, or lets a stranger come
first, with garbage, with silence, or with the greeting of another job, build or rank. In 1,100 clusters with 7,700 rounds,
no two ranks had different results, none said yes if one had voted no, and none started with a wrong one. On a busy
computer, a rank that was killed was noticed within 0.2 s, and 1,100 of 159,000 answers came after their deadline, the
latest by 0.27 s. A computer that was gone was noticed within 15 s.

`tests/crew_check.cpp` runs the state machines of 2 to 4 ranks against each other. Ranks have too little memory, orders
come too early or are wrong, and movers break. In 40,000 runs with 765,000 orders, a third of them a `Map`, the movers of
all ranks got the same orders, but for those of a `Map` without memory.

- With bugs put in, one at a time, to see if the proofs refuse them:

| Part | Refused | The others |
| :--- | :--- | :--- |
| `pool` | 38 of 38 | 19 new ones, for the slabs of pages, haven't been tried yet |
| `admit` | 73 of 73 | 12 new ones, for the slabs of pages, haven't been tried yet |
| `resume` | 55 of 55 | |
| `store` | 88 of 88 | |
| `accept` | 13 of 13 | |
| `serve` | 59 of 59 | 8 new ones, for the slabs of pages, haven't been tried yet |
| `turn` | 40 of 40 | |
| `weave` | 21 of 21 | 5 new ones, for the slabs of pages, haven't been tried yet |
| `cut` | 73 of 73 | |
| `step` | 72 of 72 | 5 new ones, for the slabs of pages, haven't been tried yet |
| `share` | 29 of 29 | |
| `lead` | 10 of 10 | |
| `orders` | 29 of 29 | One got through at first: `take` could ask for more bytes when none were missing. Its contract refuses that now |
| `reads` | 22 of 22 | |
| `calls` | 24 of 24 | |
| `stops` | 20 of 20 | |
| `answers` | 32 of 32 | |
| `wire` | 53 of 53 | |
| `links` | 59 of 59 | 19 new ones, for words of any length and for waiting, haven't been tried yet |
| `crew` | 39 of 40 | The other one changed nothing. What replaced it hasn't been tried yet |
| `slabs` | 29 of 29 | |
| `digest` | 24 of 24 | |
| `shelf` | 30 of 30 | |
| `label` | 26 of 26 | |
| `recall` | 46 of 46 | |
| `kernels` | 6 of 7 | One, which does no harm: a page that is copied to itself. That condition is gone now |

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
bazel build //plan //order //pool //admit //resume //store //accept //serve //turn //weave //cut //step //share //lead //orders //reads //wire //links //crew //slabs //digest //shelf //label //recall //passes   # checks every proof
python3 tests/mutants.py pool                                          # puts bugs in, and expects the proofs to fail
```

The comparisons with the C++ are `tests/*_diff.*`, `tests/serve_check.cpp`, `tests/links_check.cpp` and
`tests/crew_check.cpp`. Each says at its top how to build and run it.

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
