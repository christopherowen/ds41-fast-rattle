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
| `reads` | Reads from the disk: how they are cut up, and when a batch is there. The pieces are the bytes that were asked for, each once and in its place, and a batch counts as read only if each piece had exactly one answer, with all its bytes | Proved. The calls to `io_uring` are missing |
| `wire` | What the four ranks tell each other: each message decodes to what was sent, anything else is refused, and each rank runs a prefix of rank 0's commands in its order | Proved, for text generation. Images, grammars and a few others are missing |
| `digest` | SHA-256, whole or in parts: the result is what the standard's formulas give, written out in `specs` | Proved |
| `tokens` | Text to tokens and back: cutting a text into pieces, joining bytes by the merges, special tokens, places for images, and reading an answer as it comes. The merges are applied exactly as the rule says, though a tree finds the next one. The tokens of a prompt say the prompt again, for every text, and an answer reads the same however its tokens come | Proved |
| `lists` | The tokens and merges of a file `tokenizer.json`. They are exactly those that stand in it, in its order: written out again, each is what the file has there. A file is refused only if a part is missing, is of another kind, or has an ID that is too large | Proved. DeepSeek's own file hasn't been tried |
| `chat` | The prompt for a conversation: messages, tools, calls and their answers, thoughts, and tasks. The result is exactly what `specs` spells out. It has a place for each image, and no others. No text of a user, a system message or a tool can pass for a special token: two conversations that differ only in such texts have the same special tokens, if their last turn begins at the same message | Proved |
| `json` | JSON: which texts mean which value, by the grammar of RFC 8259 and up to 64 levels deep, and anything else is refused. What the writer writes reads back as the same value | Proved |
| `decimal` | Numbers in decimal: whole ones in a range, and the bits of the nearest `f64` and `f32`, computed without floats | Proved |
| `http` | HTTP/1.1 for the server. A request is read from its bytes as they come, and any way to cut them gives the same request, which ends at the same byte. It is refused if two readers could disagree on where it ends. Responses and events: a reader gets back what was written | Proved. The sockets are missing |
| `passes` | A program around `plan`: if it exits with 0, it has read all its input and written the whole plan of it | Proved down to its ARM64 machine code |
| `kernels` | 31 CUDA kernels, in Rust for NVIDIA's cuda-oxide: those that copy and check a slot's state, the mixes of the four streams around a layer, the choice of a token, and small ones of the embedding, the quantizers and the MoE router. Its verifier checks that they stay inside their buffers, that no two threads write to the same place, and that the threads of a block meet at each barrier and those of a warp at each shuffle and vote | Verified; not run on a GPU |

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
| `reads` | `split_requests_for_mdts`, `pad_count_mod8` and `CqeBatchTracker` | 800,000 questions, all the same |
| `digest` | `sha256.rs` of the server, whole and in parts | 40,000 messages, all the same |
| `tokens` | `tokenizer1214.rs` of the server | 620 vocabularies, with 37,200 prompts, as many answers that come in steps, and every character beside others of each kind, all the same |
| `lists` | `from_hf_json`, on made-up files | 62,000 files. 39,966 have lists: 31,299 the same as the original's, and 8,667 where names of parts, brackets or IDs from 2^31 on make the original read something else. `lists` refuses 22,034, each for the right reason, and the original takes 9,166 of these. A made-up file of 2.7 MB with 128,800 tokens and 127,744 merges takes 0.3 s and 61 MB, loading them too. That and files of 2 MB with one deep or long part run on a stack of 256 KB |
| `chat` | `encoding1214.rs` of the server | 300,000 conversations, as they are and with their messages in order, those that it refuses too. All the same but for 2,566 and 3,575 with an image where the prompt has no place for one: `chat` refuses these |
| `json` | `parse_json`, `to_json_string` and the error texts | 200,000 texts, 74,600 of them JSON, all the same |
| `decimal` | `str::parse` for `f64`, `f32`, `u64` and `i64` | 100,000 texts, all the same |
| `http` | `read_full_http_request_inner`, with the body cut at random places | 100,000 requests: 60,495 the same, 31,239 refused by both, and 8,266 refused by one of them, all for a reason in [the port plan](docs/port.md) |
| `http` | the check of the host, the responses and the events | 100,000 orders, all the same |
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
| `reads` | 22 of 22 | |
| `wire` | 23 of 23 | |
| `digest` | 24 of 24 | |
| `tokens` | 26 of 26 | |
| `lists` | 26 of 26 | |
| `chat` | 30 of 30 | |
| `json` | 24 of 24 | |
| `decimal` | 23 of 23 | |
| `http` | 33 of 33 | |
| `kernels` | 6 of 7 | One, which does no harm: a page that is copied to itself. That condition is gone now |

- How lanes, blocks, kernels, the CPU and the network card hand data over, against NVIDIA's memory model:
  [tests/litmus](tests/litmus) has each pattern of ds41-fast and of our kernels as a small test, and two model checkers
  say if the reader can miss the data. Ours are sound. Three of the original's aren't, and are in the bug list.
- The arithmetic of 29 kernels, on a stand-in for the GPU where each lane is a thread of the CPU: it gives what the
  references in `kernels` say. That isn't the comparison with the C++ kernels on a GPU, which hasn't been run.
- The bytes of 24 kernels against those of the C++ ones, by running the PTX of both on the CPU, with a detector for races:
  [tests/ptx](tests/ptx).

- The ARM64 executables under the kernel that the Sparks run, 7.0.0-1019-nvidia-64k with its pages of 64 KiB, in an
  emulated computer: small programs, `passes`, and `serve_run` with 16 recorded schedules, half of them as rank 0 and half
  as another rank. Each gave the same as on x86-64.

Not checked: anything on a DGX Spark. The processor was emulated in each of these, and no kernel has run on a GPU.

## Building

You need x86-64 Linux, Bazel, and [Rattle built from source](https://github.com/anthropics/rattle/blob/main/rattle/README.md#building-from-source)
at the commit in `upstreams.json`, in a folder `rattle` beside this one. Building Rattle takes hours, once.

```sh
bazel build //plan //order //pool //admit //resume //store //accept //serve //turn //weave //cut //step //share //lead //reads //wire //json //decimal //http //passes   # checks every proof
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
