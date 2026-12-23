# The port

ds41-fast at `d29e908` (v0.15.0 and one fix) compiles about 215,000 lines of C++ and CUDA into its two parts, the engine and the
runtime, with 744 kernels. This has most of the first 5 of 8 steps, a beginning of the sixth, and the core of the last one. Those are the small ones.

## What goes where

| Code | Language | Why |
| :--- | :--- | :--- |
| Everything that decides, and everything that talks to Linux: planning, page tables, accept and rollback, wire formats, files, sockets | Rattle | Its contracts state the rule, and its proof reaches the machine code |
| Kernels | Rust for cuda-oxide | Rattle has no way to write code for a GPU. cuda-oxide proves that a kernel stays inside its buffers and that its barriers match, and not that its arithmetic is right |
| Calls into `libcuda` and the RDMA verbs | A small Rust process beside the Rattle one | Both are closed or foreign libraries that a program has to link, and the verified backend links nothing. The two processes talk through pipes |

So the tokens that come out will be tested, and not proved. What can be proved is that the same request leads to the
same work on all four ranks, and that no page, buffer or message is mixed up on the way.

## The order

| Step | What | From | State |
| ---: | :--- | :--- | :--- |
| 1 | KV pages, capacity, prefill grouping | `ds41_kv_layout.hpp`, `ds41_sched.hpp` | `plan`, `passes` |
| 2 | Prefill order | `ds41_sched.hpp` | `order` |
| 3 | The page pool's tables | `src/runtime/21_kv_pool.cuh` | `pool`. The calls that map memory are left |
| 4 | Admission, accept, rollback and prefix reuse, with Layer-20 checkpoints | `14_c_api.cuh`, `ds41_sched.hpp`, `ds41_block_verify.hpp`, `ds41_prefix_resume.hpp`, `ds41_l20_ckpt.hpp` | `resume` has the plans, the checkpoint gate, the plans of Layer-20 checkpoints, slots that still run, and the vote of the ranks. `store` has the memory of Layer-20 checkpoints. `admit` has what a request falls back to when a plan can't be used, and what is evicted for it. `serve` ends a cancelled request and keeps its pages. `turn` and `serve` have requests that wait for a running one. Left: which checkpoints of a cancelled slot stay exact. `accept` takes draft tokens that the model gives too. Left: block verify, which accepts by chance, and grammars |
| 5 | The control protocol between ranks: each message decodes to what was sent | `05_ctrl_protocol.cuh`, `ds41_ctrl_fastpath.hpp`, `ds41_startup_agree.hpp` | `wire`. Left: images, grammar masks, block verify, probabilities for evaluations and prompts, fork continuation, and the sockets themselves |
| 6 | RDMA ring, Engram reads, NVMe KV | `gpu_direct_ring.cpp`, `ds41_engram_uring.hpp`, `ds41_kv_nvme_l2.hpp` | `reads` has how the Engram reads are cut up, filled up and counted. Left: the calls to `io_uring`, the reader's timeouts and its probe of the disk, the KV files, and the whole ring |
| 7 | Kernels, hottest first: MoE, attention, LM head, drafter, mHC, vision | `src/runtime`, `include`, `kernels`, `vision` | 31 of 744 |
| 8 | The step loop, and the HTTP server in `front/` (28,850 lines of Rust) | `src/engine`, `front` | `serve` has the loop's core: a request comes in, each pass runs a part of some slots, and tokens come out. `turn` says which slots run, `cut` and `weave` stop a long chunk between two layers so that others get their tokens, and `step` decides from all of these what comes next. `lead` and `share` bring each pass to the other ranks. For the server, `http` reads requests and writes responses and events, `json` reads and writes their bodies, and `decimal` the numbers in them. Left: see below |

## What `serve` ties together, and what it assumes

`serve/specs/Right.antt` says what "right" is: the pages of each slot have the rows that its tokens need, and the text of
each request is its prompt with what the model gives after it. `submit` and `take` keep that. So it holds from the first
request to the last one.

`Ran`, in the same file, is all that it assumes of the GPU. A pass changes only the new entries of its parts. And if a
part finds the right entries before its own, its own are right, and so are its tokens. The kernels, the tables that they
get, and the copies of pages have to do that. A pass is a type of its own, so nothing can be submitted or finished
between a plan and its answers.

A long chunk of a prompt may stop before most layers (`ds41_prefill_slice.hpp`), and its pass goes on later. For `serve`
that is one pass, begun early: what it has written may be anything until the pass ends. `weave` proves that no request
that comes, ends or runs meanwhile touches the chunk's entries. So what a piece leaves for the next one is still there.
The runtime has to keep the rows themselves, as they are between two layers.

A request may wait until another one has computed the start that they share. In the C++ it keeps its slot meanwhile, and
the pages are attached to that later. Here it keeps its slot too, with nothing in it, and then `restart` admits it again,
so what is proved of admission holds for it as well. It can't be refused: its own end left the room. `turn::stays` says
how long it waits: until the other one is there, ends, or waits itself. `resume` says whom to wait for, and `resume` or
the choices of `restart` say what it goes on from.

Not in it yet:

- What a slot has beside its pages: the ring of its last rows, and the first token of a pair. `resume` and `store` say how
  a slot that shares a prefix gets them.
- Which parts of a pass run in one forward. `serve` proves that they don't touch each other, so any grouping gives the
  same. `plan` makes the groups of the prompts.
- How a message gets to the other ranks. `wire` has the formats and the order, and the sockets are left.

## Where it differs from the C++ on purpose

- **`pool`, a truncation without a free page.** The slot is empty then. The C++ returns an error, and the engine gives
  the request up.
- **`pool`, a truncation to the present length.** It returns pages that a failed growth left in the slot. The C++ does
  nothing.
- **`pool`, the most pages of a slot.** The caller checks it, since it is the width of a row in the GPU's table.
- **`admit`, when pages are taken.** A request gets all its pages when it is admitted. The C++ counts them then, and takes
  them one by one while the request runs. So the pool here has fewer free pages at first, and as many once the C++ has
  taken all.
- **`admit`, the clock.** One counter gives a parked slot its number and its time of use. At 2^64 - 1 it stops, and no
  slot is parked any more.
- **`admit`, a share of nothing.** A request that shares pages has to share at least one token.
- **`resume`, a long continuation whose rest is too small for a chunk of its own.** The first chunk takes half of the
  rest and a whole chunk. The C++ divides all rows by the count of chunks and runs whole ones after that. From five
  chunks of 4096 rows on, or nine of 8192, that can leave too few for the last one, and it refuses the checkpoint.
- **`resume`, strict plans.** `DS41_PREFIX_RESUME=1` reuses an entry only if the very same chunk would compute it
  again. That setting isn't here. With the default, 2, the C++ tries such a plan too, but it is never better than the
  other one. Commit 087b19a proves that, and the next one removes it, with the bookkeeping that only it needed.
- **`store`, what is in use.** A block is in use while a slot refers to it. The C++ counts references and keeps a map of
  blocks. Both find the lowest free place, so the addresses are the same.
- **`store`, one writing at a time.** A new chunk gives up what an earlier one had begun to write. A slot that starts
  over is dropped by a call, and not noticed by its count of resets.
- **`store`, which slot loses its checkpoints first.** The contract says that it is one with the oldest time of use. It
  says that `touch` sets a new time, and not that this is later than all others. The comparison covers that.
- **`store`, a resume that is refused.** Looking a checkpoint up changes nothing, so nothing has to be undone. The C++
  clears the whole store then.
- **`share`, the other ranks have no pool.** In the C++ each rank has one, and commands such as submit, truncate and fork
  keep the four the same. That needs each rank to decide everything alike. Here rank 0 decides, and sends the finished
  work of each pass: the copies, the tokens, and the page tables as far as they changed. So there is nothing that the
  ranks could disagree on. A pass costs a message of about 70 words in the tests. How that grows with real prompts, and
  what it costs next to the C++, hasn't been measured.
- **`reads`, a read outside of the buffer.** It is refused with the alignment. In the C++ the reader checks that apart.
- **`kernels`, an image's rows.** `place_image` gets for each row of the chunk its row of the image. The C++ has the list
  the other way round, and two blocks would write the same row if it named one twice.
- **`cut`, whole microseconds.** The C++ counts in fractions of milliseconds. The costs differ by less than 0.01 ms.
- **`cut`, a stop that has to be in time.** It takes the latest layer that is. The C++ can take a later one:
  [bug 12](ds41-fast-bugs.md#12-a-long-prompt-stops-later-than-it-could).
- **`cut`, an end without the last 20 layers.** The C++ counts a tenth of a layer for it when it asks if the chunk should
  wait, and nothing elsewhere. Here it is nothing everywhere.
- **`cut`, what it leaves out.** The older rule without `DS41_PREFILL_SLICE_ADAPTIVE`, the fixed stops for tests, and
  prefill without the shortcut for the last 20 layers (`DS41_CED_PREFILL=0`).
- **`step`, which chunk it is about.** It asks `turn` which prompt would run now, and then whether that one should wait.
  Without shortest-first, the C++ guesses here: the prompt with the most rows left, and none while a short one waits.
- **`step`, how long ago a prompt began.** It counts from the prompt's first chunk. The C++ counts from the first one that
  ran while others made tokens.
- **`wire`** refuses flags that it doesn't know, slots from 64 on, and padding that isn't zero. The C++ ignores the
  first and doesn't check the second.
- **`tokens`, which vocabularies it takes.** It refuses one with an ID of 2^20 or more, with two tokens for one ID,
  without a token for each byte, or with a merge whose parts or result aren't plain tokens. The server takes them all.
  It then drops bytes, or which token it means depends on the order in a hash map.
- **`tokens`, a text that is listed twice.** The first one counts. The server takes the last.
- **`tokens`, bytes that aren't UTF-8.** They become U+FFFD, one for each start of a character that breaks off. The
  server gets only UTF-8.
- **`tokens`, marks in a decoded text.** Each character says if it comes from a control token. The server has the text
  and a list of places.
- **`tokens`, long prompts.** The server cuts them into parts for several threads. Here one thread does it all.
- **`lists`, how the file is read.** As JSON. The original looks for `"vocab"`, `"merges"` and `"added_tokens"` in the
  file's text and takes what comes behind the first place with that name, so a part or a text with such a name, or a
  bracket in an added token, leads it astray.
- **`lists`, which files it takes.** `added_tokens`, `model`, `model.vocab` and `model.merges` have to be there and of
  their kind, an ID is a whole number from 0 to 2^32 - 1, and a merge has two texts. The original goes on without
  `added_tokens` or merges, and with a file that ends too soon or has something behind its end. It reads IDs up to
  2^31 - 1 only. The message says which part is wrong. It has a place in a list where the original has one in the file.
- **`lists`, a name that comes twice in `vocab`.** Its last ID counts, as in the original.
- **`lists`, DeepSeek's file.** It wasn't there for the tests: they have made-up ones only. Before the first start,
  DeepSeek's own `tokenizer.json` has to be read with `lists` and loaded with `tokens`, and its tokens for some real
  prompts compared with those of the original. `load` refuses more than the original does, as said above.
- **`chat`, answers of tools in answers of tools.** They are one flat list with a mark where one begins and ends, so
  nothing here calls itself.
- **`chat`, what is wrong with a message.** The error has the place of the message. The server has a text without it.
- **`chat`, an image where the prompt has no place for one.** `encode` refuses it: only messages of users have places,
  and those of tools, which become part of them. The server refuses an image of a system message, a developer or the
  model when it reads the request. One in a `latest_reminder` gets through there, and the prompt leaves it out. The
  request then fails after the image was read, since there are fewer places than images. Here a prompt always has
  exactly as many places as `image_order` has images.
- **`json`, a name that comes twice in an object.** The value has it once, where it first stood and with its last value. The
  original keeps both, and skips the first one when it looks a name up or writes the value. So the text is the same.
- **`json`, bytes that aren't UTF-8.** A string that has them is refused. The original only gets text.
- **`decimal`, numbers of more than 1100 digits.** They have no float here, without the zeros in front. They stay text
  unless someone asks for the float.
- **`decimal`, an `f32`.** It is the nearest one to the text. The original reads an `f64` and makes the `f32` from it. That
  rounds twice, and now and then gives the next one.
- **`decimal`, what a number is.** Only what JSON calls one. `str::parse` also takes `inf`, `.5`, `5.` and `+5`.
- **`http`, lines of a head.** Each ends with CR and LF. A name stands right before its colon, and a line isn't continued on
  the next one. The original also ends a line at an LF alone, takes blanks before the colon, and skips lines without one.
- **`http`, a second `Transfer-Encoding`.** It is refused, as is any coding but `chunked`. A `Content-Length` may come twice if
  both are the same, as in the original.
- **`http`, chunks.** Nothing may stand before a chunk's size, and no control character in its line or in a trailer.
- **`http`, limits.** They count the bytes of the request, and not what came behind it in the same piece. A size line has at
  most 8192 bytes and a trailer 16384, always. In the original all of this depends on how the input was cut:
  the same request may pass or not.

## What Rattle and its ARM64 backend still lack for this

- **Threads.** The engine has one for each ring and for reading ahead. The proof about threads is for x86-64's memory
  order, and ARM64's is weaker, so it needs a model of that first.
- **Floats**, for sampling on the CPU.
- **`io_uring`, `epoll` and mappings of files.** Files, sockets, lists of buffers and `ppoll` work, and so do arguments
  and the environment.
- **Speed.** The verified backend doesn't optimize. That is fine for decisions, which take microseconds in a step of
  milliseconds, and not for moving data.

## Rules

1. A part is done when its proofs check, it matches the C++ in a differential test, and deliberate bugs make the
   proofs fail.
2. A contract fixes the whole result, and not only a bound on it. Ask what a lazy program could return and still meet
   it.
3. A kernel is done when its output is identical byte for byte on a Spark, it is no slower there, and `tests/litmus` has
   each way in which it hands data over. If its PTX has only barriers, shared memory, warp operations and relaxed atomics
   of one block, `verify` and the tests that are there are enough. Anything else, such as a counter or a flag between
   blocks, a fence, or a word for the CPU, needs a test of its own, and one with a part taken away that then fails.
4. The port follows upstream's `main`. After an update, compare the C++ files in the table above, and port any change
   to code that is already here.
5. A kernel states its block and its buffers' lengths in `launch_contract`, so the host checks each launch, and no
   launch is `unsafe`. Where Lean can follow the kernel, `verify` proves its accesses and removes the bounds checks.
   With our fork it also proves that lanes meet: at a barrier even in a loop, and at each shuffle, vote and reduction.
   NVIDIA's accepted kernels that can hang there. It still can't see a lane that never leaves a loop. That the lanes of a
   warp get the same result from a vote is an assumption.
6. A bug in the original goes into [ds41-fast-bugs.md](ds41-fast-bugs.md), with its place, its effect, and how you know.
7. When something can't be written or proved, extend Rattle, its ARM64 backend or cuda-oxide, in our forks.
