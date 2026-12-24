# The port

ds41-fast at `d29e908` (v0.15.0 and one fix) compiles about 215,000 lines of C++ and CUDA into its two parts, the engine and the
runtime, with about 710 kernels, of which it can launch 614 ([launched.txt](../kernels/launched.txt)). This has most of the first 5 of 8 steps, a beginning of the sixth, and the core of the last one. Those are the small ones.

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
| 3 | The page pool's tables | `src/runtime/21_kv_pool.cuh` | `pool`, with the slabs of pages that have memory, and `slabs`, which says when they get it and lose it. The calls that map it are the mover's |
| 4 | Admission, accept, rollback and prefix reuse, with Layer-20 checkpoints | `14_c_api.cuh`, `ds41_sched.hpp`, `ds41_block_verify.hpp`, `ds41_prefix_resume.hpp`, `ds41_l20_ckpt.hpp` | `resume` has the plans, the checkpoint gate, the plans of Layer-20 checkpoints, slots that still run, and the vote of the ranks. `store` has the memory of Layer-20 checkpoints. `admit` has what a request falls back to when a plan can't be used, and what is evicted for it. `serve` ends a cancelled request and keeps its pages. `turn` and `serve` have requests that wait for a running one. Left: which checkpoints of a cancelled slot stay exact. `accept` takes draft tokens that the model gives too. Left: block verify, which accepts by chance, and grammars |
| 5 | The control protocol between ranks: each message decodes to what was sent | `05_ctrl_protocol.cuh`, `ds41_ctrl_fastpath.hpp`, `ds41_startup_agree.hpp`, `04_net_helpers.cuh`, `06_cluster_mesh.cuh` | `wire` has all messages, and `links` the TCP connections: the start, votes, gathers and orders. `crew` has what a rank does with an order and its answers. The original's own messages [aren't needed to run](#what-the-ranks-say-to-each-other) |
| 6 | RDMA ring, Engram reads, NVMe KV | `gpu_direct_ring.cpp`, `ds41_engram_uring.hpp`, `ds41_kv_nvme_l2.hpp` | `reads` has how the Engram reads are cut up, filled up and counted. `shelf` has the directory of the file with parked conversations, and every step that changes it. `label` has the file's bytes, and `recall` chooses the records, says what to read when, and how the ranks agree. For these the originals are `ds41_nvme_kv_store.hpp`, `ds41_nvme_kv_tier.hpp` and `10b_nvme_kv.cuh`. Left: the calls to `io_uring`, the Engram reader's timeouts and its probe of the disk, the process that moves the data of the KV files, and the whole ring |
| 7 | Kernels, hottest first: MoE, attention, LM head, drafter, mHC, vision | `src/runtime`, `include`, `kernels`, `vision` | 251 of the 614 that ds41-fast launches: all of the ring's, the LM head's, the vision's, the drafter's body's and those of a slot's state, and a part of the streams'. Those that [nothing launches](ds41-fast-bugs.md#kernels-that-nothing-launches) stay out |
| 8 | The step loop, and the HTTP server in `front/` (28,850 lines of Rust) | `src/engine`, `front` | `serve` has the loop's core: a request comes in, each pass runs a part of some slots, and tokens come out. `turn` says which slots run, `cut` and `weave` stop a long chunk between two layers so that others get their tokens, and `step` decides from all of these what comes next. `lead` and `share` bring each pass to the other ranks. `calls` finds the thinking, the text and the tool calls in what the model writes. `stops` ends an answer at a stop sequence, counts its tokens, and says why it is over. `answers` writes the answers of the four interfaces, whole and as a stream. Left: see below |

## What `serve` ties together, and what it assumes

`serve/specs/Right.antt` says what "right" is: the pages of each slot have the rows that its tokens need, and the text of
each request is its prompt with what the model gives after it. `submit` and `take` keep that. So it holds from the first
request to the last one.

`Ran`, in the same file, is all that it assumes of the GPU. A pass changes only the new entries of its parts. And if a
part finds the right entries before its own, its own are right, and so are its tokens. The kernels, the tables that they
get, and the copies of pages have to do that. Where a row has numbers that aren't any, the pass gives no token for it, and
nothing is assumed of that row or of the later ones of its part. For a part that ends before its text does, the pass has to
say if any of its rows was like that. A pass is a type of its own, so nothing can be submitted or finished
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
- Values of tool parameters that aren't text. `answers` leaves them to a trait, `Tidy`, which the package that reads JSON
  has to give. The calls of custom tools in `/v1/responses` need that reader too, so they are left.
- The other ranks. `links` brings an order to them, and `crew` knows what to do with it, but nothing calls them from the
  step loop yet.

## What the ranks say to each other

In ds41-fast rank 0 describes each piece of work in a format of its own: a forward pass, a reset, an image, a grammar's
masks, a change of the pages' memory, and 20 more. Each rank turns that into work for its GPU. Here rank 0 decides all of
it and writes an order for its mover (`orders`). It sends the same words to the other ranks, which pass them on. So these
formats aren't needed to run. `wire` has them all, with proofs, and `tests/wire_diff.cpp` compares them, since they were
the best description of what the ranks have to know. But only this is used in the engine:

- `wire::words`, how words lie in bytes;
- `wire::handshake` and `wire::agreement`, what the ranks say when they meet.

`links::commands` sends the original's commands, and only `tests/links_run` calls it. `wire::order` and `wire::defer`, which
command goes over RDMA and which one waits for the next, have no use either: every order goes over TCP, and each has its
answer before the next one.

Nothing of the original's protocol is left out but its way through RDMA buffers (`CtrlRxBuffer`, `parse_verbs_csv`,
`parse_rdma_ctrl_str`, `parse_ctrl_coalesce_trunc_str`), for the same reason.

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
- **`accept` and `serve`, tokens before a row whose numbers aren't any.** The request gets them, and then its error. The C++
  drops all tokens of that step, except with a grammar. The tokens are the model's either way.
- **`cut`, an end without the last 20 layers.** The C++ counts a tenth of a layer for it when it asks if the chunk should
  wait, and nothing elsewhere. Here it is nothing everywhere.
- **`cut`, what it leaves out.** The older rule without `DS41_PREFILL_SLICE_ADAPTIVE`, the fixed stops for tests, and
  prefill without the shortcut for the last 20 layers (`DS41_CED_PREFILL=0`).
- **`step`, which chunk it is about.** It asks `turn` which prompt would run now, and then whether that one should wait.
  Without shortest-first, the C++ guesses here: the prompt with the most rows left, and none while a short one waits.
- **`step`, how long ago a prompt began.** It counts from the prompt's first chunk. The C++ counts from the first one that
  ran while others made tokens.
- **`shelf`, what is done before a block is erased.** The entries of all dropped records are cleared and synced first,
  every time. The C++ does that once, when it begins to erase. So a record that is dropped a little later comes back
  after a crash, with zeros for its data.
- **`shelf`, a step that fails.** After a failed sync, everything that wasn't synced is done again. The C++ takes the
  entries for cleared.
- **`shelf`, an entry that can't be read.** It is cleared, and then its place is used again. The C++ takes the place for
  empty and its blocks for free, and leaves the entry on the disk.
- **`shelf`, a file that is wiped.** A new shelf takes the old one's place only after the file was written. The C++ forgets
  first, and if the disk fails then, it no longer knows which blocks have data.
- **`shelf`, a record that doesn't fit.** If the jobs that wait have all the room, nothing is evicted. The C++ evicts
  every record, and then says no all the same. A uid that is reserved already is refused.
- **`shelf`, a job that is cancelled.** Its room is free at once, or after the step that is running. What it had written is
  erased as soon as nothing else is to do. The C++ waits until somebody asks for that, which may take an hour.
- **`shelf`, times.** They are seconds from 1970 on, and a record that was used before that has no time.
- **`shelf`, two records with one uid.** Only the newer one stays on the disk. The C++ clears the other one too, but only
  before the next writing.
- **`label`, what else is refused.** An entry with a block twice, one whose sum of all blocks is wrong, and entries and
  superblocks with other bytes where nothing belongs. The C++ never writes any of these.
- **`recall`, two records that save as much.** The one that was stored first is taken. The C++ takes the one with the
  lower uid.
- **`recall`, a checkpoint with few rows after it.** It counts, as it does when the request is admitted. The C++ leaves
  it out when it looks for a record, and so it may take a worse one, or none. For long continuations see `resume`.
- **`recall`, whether the ranks mean the same record.** All that rank 0 says of it is compared. The C++ sends
  `strict_chunk` and `strict_frozen` too, but doesn't look at them.
- **`recall`, a payload that is too large.** It is refused when its parts are put together. The C++ finds out when it
  reserves the blocks.
- **`recall`, how fast it writes.** It counts in whole nanoseconds, rounded up, and not with doubles.
- **`recall`, reading.** The next blocks are read as soon as there is a place for them. The C++ waits until half of the
  memory is free. If a read never ends, it can go on once it does, and the C++ never reads again.
- **`calls`, the end of a broken call.** It is told as soon as the call is known to be broken. The server's Rust waits for
  the marker after it. What the client gets is the same.
- **`calls`, control tokens in pieces.** Every character of a control token is marked as such, so the token may be cut
  anywhere. The Rust marks where the token begins, and finds `</think>` only in one piece.
- **`stops`, two stop sequences that begin at the same place.** The shortest one is named, since it is there first. The
  server's Rust names the first one in the request's list if both come in the same step, and else the shortest. So
  there the name depends on how the tokens came. The text that is sent is the same.
- **`answers`, a broken call in `/v1/responses`.** Since `calls` knows it sooner, such an answer can end as `failed` where
  the server's Rust still waits, runs out of tokens and says `incomplete`.
- **`answers`, streams that aren't streams.** The Rust can also write a whole answer in the form of a stream. No request
  gets there but those of its tests, so that is left out.
- **`wire`** refuses flags that it doesn't know, slots from 64 on, and padding that isn't zero. The C++ ignores the
  first and doesn't check the second.
- **`wire`, a grammar's masks.** Each row has a byte that says whether it has a mask, and the first mask starts at the
  next whole word. In the C++ it starts right after those bytes.
- **`wire`, a block to check.** Places without a draft, and bytes that only align a field, are zero. The C++ sends what
  was in memory there. A fork's depth has to be one of the slot's drafts, and each other choice has to be the token at
  its place in the list.
- **`wire`, questions about logits.** Rank 0 can't encode more than 64 rows for an evaluation, or 256 for a trace. The
  C++ sends them, and the workers stop.
- **`links`, how all ranks tell each other something.** Each has one TCP connection, to rank 0, which hears from all and
  then tells them. The C++ does votes and small gathers over RDMA, where each rank talks to two others.
- **`links`, what is before each message.** Its length, its turn and its kind. The C++ sends most messages bare, so a
  rank that is one message behind takes the next one for its own.
- **`links`, whose words they are.** Rank 0 sends all votes back, and not only the result. A rank whose own words come
  back changed breaks its links. Each rank compares all agreements itself. In the C++ rank 0 does, and tells the result.
- **`links`, the first words.** They also have the number of the job, which all ranks of a cluster share, and a worker
  checks that it talks to rank 0. The C++ has neither.
- **`links`, a stranger at the start.** Whoever says something else is closed, and rank 0 goes on listening. It has five
  seconds for its first words. The C++ takes the first who comes, and closes the port. A worker with another build
  gets no answer here, so the start ends at its deadline and not at once.
- **`links`, deadlines.** Every wait has one, also at the start, and all of a round share it. After it, the links are
  closed and stay so. The C++ waits without end at some places of the start.
- **`links`, who comes first.** Rank 0 lets the workers in in the order of their ranks. The C++ takes them as they come.
- **`links`, the list of ranks.** It has to be as it would be printed: no blanks, no comma at the end, and nothing after
  a port. The C++ accepts these.
- **`links`, a computer that is gone.** All sockets have keepalive and `TCP_USER_TIMEOUT`, so a rank that says nothing
  because its computer lost power is noticed after about 10 seconds, also while nobody waits for a message. If something
  is sent to it in that time, it can take longer, up to 15 seconds in the tests. The C++ has neither. There it shows at
  the next message, or never if the worker only listens.
- **`crew`, an order that some rank has no memory for.** The answer of each rank has the memory that is left there, so
  rank 0 knows the least of all. In the C++ all ranks vote yes or no, and each measures its own.
- **`pool`, which page is free next.** The one that was freed last, and those of a new slab after all others. The C++
  takes the lowest. So which slabs become empty can differ.
- **`slabs`, what stays in reserve.** Nothing. The C++ keeps 64 pages with memory for copies before a write
  (`kForkReservePages`), and asks before each pass if the pages for it have memory. Here a request has all pages that it
  can come to need, with memory, from its start.
- **`admit`, memory for what is shared.** There is memory for the pages of all requests that run as if they shared none,
  so that one can always start over. The C++ maps only the pages in use, so it needs less if many requests share a long
  prompt. It is never more than all pages.
- **`slabs`, after a refusal.** The C++ asks again with the same slabs at every admission. `slabs` asks only for fewer, or
  when some rank has more memory than it had.
- **`slabs`, while a long chunk is stopped.** Slabs may be given back then too. The C++ waits for the chunk's end.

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
