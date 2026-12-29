# The port

ds41-fast is about 215,000 lines of C++ and CUDA in v0.15.0, compiled into two parts, the engine and the runtime. In v0.20.2 they
have 712 kernels, of which it can launch 643, and 18 more for images ([launched.txt](../kernels/launched.txt)). This has most of each of the 8 steps below. What a step lacks stands with it.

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
| 3 | The page pool's tables | `src/runtime/21_kv_pool.cuh` | `pool`. The mover makes the calls that map memory |
| 4 | Admission, accept, rollback and prefix reuse, with Layer-20 checkpoints | `14_c_api.cuh`, `ds41_sched.hpp`, `ds41_block_verify.hpp`, `ds41_prefix_resume.hpp`, `ds41_l20_ckpt.hpp` | `resume` has the plans, the checkpoint gate, the plans of Layer-20 checkpoints, slots that still run, and the vote of the ranks. `store` has the memory of Layer-20 checkpoints. `admit` has what a request falls back to when a plan can't be used, and what is evicted for it. `serve` ends a cancelled request and keeps its pages. `turn` and `serve` have requests that wait for a running one. `begin` chooses from all that the slots have, and says what each order for the mover has to be. `crowd`, in `admit` and `begin`, limits what stays parked. After a numerical fault, `begin` lets nobody go on from any slot that has entries in common with the request. `accept` takes draft tokens that the model gives too. Block verify, which accepts by chance, is off by default in the original (`DS41_SPEC_VERIFY_MODE`) and stays out |
| 5 | The control protocol between ranks: each message decodes to what was sent | `05_ctrl_protocol.cuh`, `ds41_ctrl_fastpath.hpp`, `ds41_startup_agree.hpp`, `04_net_helpers.cuh`, `06_cluster_mesh.cuh` | `wire` has all messages, `masks` has what the one with grammar masks says, and `links` the TCP connections: the start, votes, gathers and commands. Over the network cards (`DS41_RDMA_CTRL`, on by default there) an order goes from rank 0's mover to the others ([engine.md](engine.md#orders-over-the-network-cards)). Their answers go over TCP, and rank 0 waits for them. In the original they give none. What a pass cuts goes out along with the next draft there (`DS41_CTRL_COALESCE_TRUNC`). Here every order that is only answered with "done" goes out with the next one ([engine.md](engine.md#several-orders-in-one-message)). Left: how much time both save, on Sparks |
| 6 | RDMA ring, Engram reads, NVMe KV | `gpu_direct_ring.cpp`, `rdma_direct4.cpp`, `06_cluster_mesh.cuh`, `ds41_engram_uring.hpp`, `ds41_kv_nvme_l2.hpp` | `rounds` has which bytes go from which rank to which, and `mover-ring` sends them. `reads` has how the Engram reads are cut up, filled up and counted, and `mover-disk` makes them, reads and writes the KV files, and keeps the disk awake. `engram` has the rules of the Engram's store, and `mover-engram` what moves its rows: [engram.md](engram.md). `shelf` has the directory of the file with parked conversations, and every step that changes it. `label` has the file's bytes, and `recall` chooses the records, says what to read when, and how the ranks agree. For these the originals are `ds41_nvme_kv_store.hpp`, `ds41_nvme_kv_tier.hpp` and `10b_nvme_kv.cuh`. Parked conversations on the disk are off by default in the original (`DS41_NVME_KV`), so nothing moves their pages, and `shelf`, `label` and `recall` have no user. Left: a run of the ring of cables on real cards |
| 7 | Kernels, hottest first: MoE, attention, LM head, drafter, mHC, vision | `src/runtime`, `include`, `kernels`, `vision` | All that ds41-fast can reach with this model. Those that [nothing launches](ds41-fast-bugs.md#kernels-that-nothing-launches) stay out |
| 8 | The step loop, and the HTTP server in `front/` (28,850 lines of Rust) | `src/engine`, `front` | `serve` has the loop's core: a request comes in, each pass runs a part of some slots, and tokens come out. `turn` says which slots run, `cut` and `weave` stop a long chunk between two layers so that others get their tokens, and `step` decides from all of these what comes next. `lead` and `share` bring each pass to the other ranks. `calls` finds the thinking, the text and the tool calls in what the model writes. `stops` ends an answer at a stop sequence, counts its tokens, and says why it is over. `answers` writes the answers of the four interfaces, whole and as a stream. `pace` spreads the tokens of the streams while a long prompt is read. `replies` keeps earlier answers with their conversations. `responses` reads the requests of `/v1/responses`, `respond` writes their answers, `talks` holds the conversation of each connection that waits for one, and `clerk` stands between `desk` and `talks`. `gauges` writes `/metrics`. `intake` says what a request wants, `job` what its client gets for its tokens, and `seat` what happens on its connection. `desk` has all connections, and `door` their sockets. `http` reads requests and writes responses and events, `json` reads and writes their bodies, and `decimal` the numbers in them. `ask` says what a request asks for. `chat` makes the prompt of a conversation, and `tokens` turns text into tokens and back. `schema` reads a JSON schema, `grammar` follows an answer byte by byte, `masks` says which tokens may come, and `forms` holds each request to its grammar. Left: see below |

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

A request that runs alone may also try other tokens in place of its drafts, each in a slot that nobody uses. `branch`
says which of them run, and which free pages they get for this pass. `Ran_with` in `serve/specs/Forks.antt` is what is
assumed then: that a branch which finds the right entries before its own, and whose earlier drafts have good rows, gets
right ones too, and that it writes only to its own pages, which nobody has. `Joined` is what the mover's `Join` has to
do before anything else runs or is copied: the rows that stay go from the branch that won to the slot. Then the request has
its tokens as if the branch had been its drafts, and all that is proved of a pass without branches holds.

A long chunk of a prompt may stop before most layers (`ds41_prefill_slice.hpp`), and its pass goes on later. For `serve`
that is one pass, begun early: what it has written may be anything until the pass ends. `weave` proves that no request
that comes, ends or runs meanwhile touches the chunk's entries. So what a piece leaves for the next one is still there.
The runtime has to keep the rows themselves, as they are between two layers.

A request may wait until another one has computed the start that they share. In the C++ it keeps its slot meanwhile, and
the pages are attached to that later. Here it keeps its slot too, with nothing in it, and then `restart` admits it again,
so what is proved of admission holds for it as well. It can't be refused: its own end left the room. `turn::stays` says
how long it waits: until the other one is there, ends, or waits itself. `resume` says whom to wait for, and `begin`
says what it goes on from.

Not in it yet:

- What a slot has beside its pages: the ring of its last rows, and the first token of a pair. `resume` and `store` say how
  a slot that shares a prefix gets them.
- Which parts of a pass run in one forward. `serve` proves that they don't touch each other, so any grouping gives the
  same. `plan` makes the groups of the prompts.
- Images on real GPUs. All parts are there, and they have run together with stand-ins for the GPUs. The port has these
  kernels for short chunks with an image, which ds41-fast launches by default and the mover doesn't: `attend_4`, `attend_4_shared`, `attend_8` and
  `attend_8_shared` in `attention`; `shared_8_early`, `shared_16_early`, `shared_32` and `update_row_and_norm_short` in
  `streams`; `decode_16_chance`, `decode_32_chance`, `linear_128x128_chance`, `gate_128_rows`, `coded_128x128_codes` and
  `up_16` in `moe`; and `pack_expert_ids` in `core`.
- Four Sparks in a ring of cables, without a switch, on real cards. The engine, the launcher and the `mover` have it, and
  the mover calls SparkNet's library as ds41-fast does. Four movers have run a prompt that way, with that library, and
  with stand-ins for the GPUs and the cards. Three Sparks in a triangle and SparkNet's other ways aren't there.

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
- **`begin`, checkpoints.** Each slot has one at most, with the slot's number, and a new request gets a copy of it. The
  C++ has places for more. It also makes one where a request ends after its prompt, but its own gate refuses that one
  each time, since these rows came from passes for single tokens. So that one isn't made here.
- **`begin`, a prompt that a checkpoint has as a whole.** Its first token is chosen before it has a slot. If that token
  ends the request, it never gets one. It also finds the checkpoint of a request that ended with its prompt, and it does
  so with chunks of 1024 rows or fewer. The C++ doesn't use checkpoints with such small chunks.
- **`begin`, how much a new slot has to compute.** After rows that run again, its first chunk has at least 128 tokens of
  its own. Where the C++ has fewer, it takes a page less from the other slot, or doesn't take this choice.
- **`begin`, a request whose wait is over.** It chooses as a new one does, so it may also go on from a checkpoint. The
  C++ then looks at pages only. It counts as admitted at this moment.
- **`begin`, how long it waits.** If the other slot has rows to run again, its next chunk has to be over too.
- **`begin`, a slot that is cancelled while its prompt is read.** If it began with a checkpoint of another slot, it
  doesn't offer that one too. The other slot still has it.
- **`begin`, the memory of checkpoints.** All have the same size, so it counts them. The memory of one that is forgotten
  is used for the next one, and not given back.
- **`begin`, after a numerical fault.** Nobody goes on any more from any slot that has entries in common with the
  request, whether it had them from there or gave them, directly or through others. Those that are parked go at once,
  and those that run finish and go then. The C++ does this only with the slot that the request had its pages from. So
  if A had the fault, and B had begun with its pages, C could still go on from B.
- **`begin`, what it leaves out.** Layer-20 checkpoints and the KV files, which are off by default.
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
- **`stage`, a cut that comes too late.** The state after each row of a pass is in one buffer for all slots, and the next
  pass writes over it. So a cut that keeps rows has to come before the next pass, whichever slots that is for, and only
  after a pass of slots that write. `stage` and the mover refuse any other. The C++ only looks whether the last pass had
  that many rows (`commit_slot_tap_from_batch`, `commit_dspark_window_from_batch`), and not whose they are. There the
  order of the calls makes sure of it: rank 0 cuts in the step that ran the pass, and the other ranks when that command
  comes, or before anything else of the next draft or pass.
- **`reads`, a read outside of the buffer.** It is refused with the alignment. In the C++ the reader checks that apart.
- **`engram`, who exchanges the rows.** The mover's thread does it when a pass fetches them. In the C++ the threads that
  read also exchange the rows of decode passes, a little earlier.
- **The mover, the drafter's rows when a request goes on from another's pages.** If a prompt has just ended, its last
  rows aren't in the drafter's window yet. ds41-fast then finishes them before the slot changes, each rank alone
  (`flush_and_sync_pending_dspark_window`, src/runtime/30_dspark_window.cuh). The mover does it with the next pass, and
  each rank does a quarter. A comment there says that both give the same bits. **Nobody has compared them yet**: the
  whole product (`decode_64x32_bf16`) against the four quarters (`decode_64x16_bf16`) has to come before this counts.
- **The mover, when the second step of the experts begins.** For a few rows ds41-fast's first step gives an event while
  it still runs (`cudaLaunchAttributeProgrammaticEvent`), and the second one starts at that. Here the event comes after
  the first step. On a Spark it takes 2.5 to 3.6 us from the end of the one to the start of the other, so all 39 layers
  could win about 0.12 ms for each pass. That isn't worth a launch of its own in `cuda-core`.
- **`engram`, a cache for each layer.** Each has half of the memory, and one list of what was used last. The C++ has one
  cache for both, in 16 parts with a list each. So other rows stay in memory, and the same ones are found.
- **`engram`, what is read ahead.** Drafted tokens and the next chunk of a prompt go straight into the cache, for both
  layers. The C++ keeps them in tables of their own first, and reads layer 14's drafted rows only for a single stream.
- **`engram`, a second buffer for the second chunk of a pair** (`ds41_engram_p32k_double_buf.hpp`, v0.18.0). There is
  none, since a pair's halves are one pass here: both are read and exchanged together.
- **`engram`, who decides what comes next.** `Waits::soon` in `turn` says it before each chunk: this prompt's next one, and
  behind its last one the first chunk of the prompt that `order` would choose then (`pick` in
  `ds41_engram_queue_lookahead.hpp`, v0.18.0). The engine sends its tokens with the order `Ahead`. The long reads wait
  until no pass needs the disk in either layer, also those of layer 1. The C++ only lets layer 14 wait for layer 1.
- **`engram`, rows that can't be read ahead.** The next fetch fails. The C++ goes on, and reads them again.
- **`engram`, what a row is sent with.** Its number in the pass, and the receiver knows which numbers have to come. The
  C++ sends its token's place in the receiver's quarter and its head, and only counts the rows that come.
- **`engram`, files.** A file that isn't as it should be is refused. The C++ also takes the released `safetensors` files,
  and takes any file without the mark of a header for one of the older kind. A header has to have the same heads as the
  hash, and its rows have to start at 4096.
- **`engram`, disks that can only be read slowly.** A file system without `O_DIRECT` or a system without `io_uring` is
  refused at the start, with the file's name. The C++ says so in the log and reads in another way.
- **`engram`, the ranks compare their files before the first rows.** All four must have the same hash and share both
  tables out in the same way, and no two may have the same file. The C++ compares the hash, the kind of the files and
  their number of rows, and not who has which heads.
- **`engram`, memory that nobody can count.** If the system doesn't say how much is left, the store doesn't start. The
  C++ takes a fixed size.
- **`cards`, messages through a switch.** The C++ checks the links to and from rank 0 in `rdma_ctrl_links_ready`.
  The mover greets every pair in `Mesh::greet`, so all ranks have to agree that they can send messages to every other
  rank. With two ranks these are the same links. With four, losing a link between two followers turns messages off too.
- **`cards`, ranks with other settings.** From which size on both rails are used, up to which size something is sent in one
  phase, and the layout of the slab have to be the same on all ranks, or none starts. The C++ takes the most careful value
  of all ranks, or goes without RDMA from slab to slab, and only says so in the log.
- **`cards`, a rank without a ring.** All ranks stop, and say which one it is. In the C++ a rank without its slab or its
  thread only warns, and all ranks then use a slower way through the hosts.
- **`cards`, the names of the network cards.** Both have to be given, they have to differ, and both use the same index of an
  address. The C++ uses one card for both rails if only one is given, and ignores a second index.
- **`rounds`, sums of fewer than 16 numbers.** They are refused. The engine never asks for so few, because its rule
  (`select_ring_direct_mode`) then lets each GPU add up all numbers itself.
- **`rounds`, operations that nobody asks for.** 2, 5, 9 and 13 are refused, and so are two waves that split the 5,120
  columns after 3,840 or 4,096. Nothing on the default path asks for them.
- **The `mover`, a graph without memory.** The mover records the launches of a decode pass once for each number of rows, and the
  driver needs memory for that. If there is none, the mover ends, and the engine with it. In the C++ that rank launches the
  kernels one by one, says so, and goes on, more slowly
  (`src/runtime/29_decode_forward.cuh:1571` in v0.20.2). For the memory of a checkpoint there is no difference: if one rank gets
  none, both end (`src/engine/10_step_common.cuh:1155`).
- **`mover-ring` and `mover-disk`** have lists of their own: [the ring](../mover-ring/README.md) and
  [the disk](../mover-disk/README.md).
- **`images`, exact numbers.** The original plans the patches with `f64`. `images` computes each step's `f64` with whole
  numbers, so the plan is the same for every size.
- **`images`, the size of a file.** It is read from the header, before any pixel. A file that is wrong further on still
  gets a size, and `pictures` refuses it later. The original also looks at what stands before the pixels, such as the
  tables.
- **`images`, parts before the size.** There may be 1000 of them. The original has no such limit.
- **`images`, a side over 16384 pixels.** The reason is always that the image is too large. For some PNGs the original
  says that the header is wrong.
- **`pictures`, a process.** The original decodes in the threads of its requests, two at a time. Here a process of its
  own does that, one at a time, and the engine doesn't wait for it.
- **`pictures`, a color past the palette of a PNG.** It is black. The original takes whatever is in memory there.
- **`pictures`, a PNG of many empty blocks.** The fixed codes are made once. The original makes them for each block, so
  one file can keep it busy for two minutes.
- **`looks`, one file at a time.** The files of all requests are read one after another, in the order of the requests. The
  original reads two at once, whichever come first.
- **`looks`, the same file again.** Its pixels are read once more only if the ranks no longer have its rows. The original
  may still have the rows in the memory of rank 0's host, and sends them again. Within one request a file that is there
  twice is read and counted once.
- **`looks`, a file that is broken behind its header.** `/v1/messages/count_tokens` counts it, since it only reads the
  headers. The limit for files is looked at when the pixels are wanted, and errors of the prompt come first.
- **`looks`, a request that no longer fits.** If a picture goes that a request counted on while it waited, or its pixels
  don't fit any more, it gets 503, or 529 for `/v1/messages`, and can come again.
- **`looks`, an image that is too large for the model.** The answer says so in words of its own.
- **`looks`, when `pictures` has ended.** Requests with images get 503 until the engine starts again. In the original
  a fault in the decoder ends the server.
- **`gallery`, the key of an image.** The original hashes a name of the weights with the file. An engine has one pack for as
  long as it runs, and its pictures end with it, so this name is empty here.
- **`gallery`, how rows after a checkpoint are cut.** As in `resume`, the second way is half of the rest and a whole
  chunk.
- **`kernels`, an image's rows.** `place_image` gets for each row of the chunk its row of the image. The C++ has the list
  the other way round, and two blocks would write the same row if it named one twice.
- **`cut`, whole microseconds.** The C++ counts in fractions of milliseconds. The costs differ by less than 0.01 ms.
- **`cut`, a stop that has to be in time.** It takes the latest layer that is. The C++ can take a later one:
  [bug 12](https://github.com/christopherowen/ds41-fast-rattle/blob/8587ab80df9f32db041a06359d403af69117fab4/docs/ds41-fast-bugs.md#12-a-long-prompt-stops-later-than-it-could),
  which v0.16.0 fixed.
- **`accept` and `serve`, tokens before a row whose numbers aren't any.** The request gets them, and then its error. The C++
  drops all tokens of that step, except with a grammar. The tokens are the model's either way.
- **`serve`, the pages of branches.** They stay free while the branches use them, so nothing has to be given back. The C++
  gives them to the slots of the branches, and takes them back after the pass.
- **`serve`, a branch without a slot or pages.** Only that one is left out. The C++ drops all branches of the pass if one
  gets no pages.
- **`drive`, parked slots and branches.** If no slot is empty, the one that has been parked longest is given up for a branch,
  as in the C++, but only once a branch is wanted.
- **`drive`, a branch near the end.** `stage` wants room for the longest pass and a branch, so none begins in the last 12
  tokens of a text of 1,048,576. The C++ only looks at how many tokens the request may still get.
- **`cut`, an end without the last 20 layers.** The C++ counts a tenth of a layer for it when it asks if the chunk should
  wait, and nothing elsewhere. Here it is nothing everywhere.
- **`cut`, what it leaves out.** The older rule without `DS41_PREFILL_SLICE_ADAPTIVE`, the fixed stops for tests, and
  prefill without the shortcut for the last 20 layers (`DS41_CED_PREFILL=0`).
- **`copies`, a text that grows.** It keeps the tokens in one list with a link for each, and the C++ in a ring of 65,536.
  Both look at the same tokens. The list takes 8 bytes for each token of the answer.
- **`shares`, whole numbers.** Chances are parts of 2^30, and times are in units of 10 ns. The C++ counts in floats.
  Where two ways to share the rows are as good as each other up to rounding, the answers could differ. In 100,000 passes
  none did.
- **`shares`, what it leaves out.** The sweep over all sizes for measurements (`DS41_PROFILED_BUDGET_SWEEP`), and other
  prices than the default ones.
- **`chances`, whole numbers.** Logarithms and powers are sums of 8 and 11 terms, in parts of 2^30. For 1.5 million pairs
  of numbers the chance is at most 0.0000011 from the formula in doubles, and at most 0.000023 from the C++. The C++ is
  that far off itself, as a float has few digits near 0 and 1.
- **`chances`, a slot without numbers.** If the drafter gives none for a slot, its drafts have the chance 0 and get no
  rows. The C++ takes an older estimate from what was accepted before (`ew_estimator.survival_curve`).
- **`tree` and `earns`, whole numbers.** Chances are parts of 2^30, times are whole microseconds, and what a
  microsecond is worth is in parts of 2^40 of a token. The C++ counts in doubles. Where two trees are as good as each
  other up to rounding, the two may choose differently.
- **`tree`, a chance a bit above 1.** It counts as 1. The C++ keeps the usual line then, if it is more than a millionth
  above. A float only gets there by rounding.
- **`tree`, the second token's chance.** It is in parts of 2^44. In parts of 2^30, as the others are, the plan was
  another one in one of 200,000 cases: a second token with 0.00001, and the first one with all the rest.
- **`tree` and `earns`, what they leave out.** All settings of `TreeCostV2Config` and `kOptTreeWeights` have their
  default here. So there is at most one branch, and prices are never measured.
- **`tree`, the pages of a branch.** It only says which one is worth it, and that it is no longer than the drafts.
  `serve` finds the slot and the pages, and leaves the branch out if there are none. The C++ does the same after its
  plan (4588 to 4850), but it also checks things there that its plan already ensures.
- **`habits`, whole numbers.** Chances are parts of 2^30, and the average chance of a draft that wasn't made is a root in
  32768ths. The C++ counts in floats and calls `pow`. In 300,000 passes the mean run differs by at most 0.00014 tokens,
  and in 300,000 questions each copy is as long as in the C++.
- **`branch`, a chance that is no number.** It counts as 0, like one below 0. The C++ does the same for a tree, but never
  takes eight drafts then. The mover gives no token where a row has such numbers, so the engine doesn't get there.
- **`drafts`, what a pass checks.** `habits`, `chances` and `shares` count in whole numbers, so where two copies or two
  ways to share the rows are as good as each other up to rounding, the answers could differ. In 95,971 passes one did: a
  mean run lay within 0.0003 of the bound for deeper drafts.
- **`alone`, whole numbers.** Chances are parts of 2^30, times are microseconds, and the rate of the last passes is tokens
  for each millisecond in parts of 2^30. The C++ counts in doubles.
- **`alone`, what it leaves out.** The trees and the line of eight drafts, other limits than the default ones
  (`DS41_C1_DUAL_CONF_C` and the like), and tails from a corpus.
- **`misses`, whole numbers.** Chances are parts of 2^30, and the C++ counts in doubles. They were at most 0.0000000005
  apart. If the second and the third token are as likely as each other, either may come first.
- **`misses`, a chance that is no number.** It counts as 0. In the C++, raising the first of three chances also makes 0 of
  the third if the second is no number. The mover gives no token where a row has such numbers, so neither gets there.
- **`guesses`, a request that sits out a `plan`.** What was learnt about it is gone, and it begins anew from its text. In
  the C++ it stays with the request. The loop names every slot that writes in each `plan`, so none of them sits out.
- **`guesses`, numbers that aren't any.** If the drafter has no token at some place, the slot's drafts end there. If its
  answer hasn't as many numbers as were asked for, the pass has no drafts.
- **`guesses`, whose turn it is.** Where slots are as good as each other, or rows are left over for some of more than 16
  slots, they take turns. The C++ counts all passes for the one, and those with several slots for the other. Here one
  counter goes on with each pass in which slots write, so it may be another slot's turn.
- **`guesses`, text after the drafter's tokens.** If the text has no such place, the C++ also looks for one with other
  words (`SkeletonSamIndex`), and in the tables of `ds41_tage_ras.hpp`. Here nothing follows then: on real texts the first
  is nearly always wrong, and the second hardly ever answers ([drafts.md](drafts.md)).
- **`guesses`, when the tables learn.** The C++ lets them learn all of a prompt before its first draft. Here it is
  8,192 tokens for each pass, so that no pass waits for it. Until they know the whole text, the drafter's tokens stand.
- **`edits`, how much it reads.** A pass reads at most 16,384 tokens of a prompt, or 512 of an answer. Until it has read all,
  there are no drafts from changed text. The C++ reads all of a prompt before its first draft.
- **`edits`, who is alone.** Only the request that was alone last keeps what was learnt.
- **`edits`, whole numbers.** Chances are parts of 2^30. They were at most 0.0000019 apart from the doubles of the C++.
- **`fields`, long lines.** A field is looked for in about 16,000 bytes of a line. The C++ goes on to the end of the line.
- **`guesses`, a request that comes or goes in between.** The drafts of a pass belong to a request and to its text as it
  was. If either has changed before the pass runs, the slot has none.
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
  the marker after it. What the client gets is the same, unless an error comes in between. Then a stream of `/v1/messages`
  ends the block of that call before the error.
- **`calls`, control tokens in pieces.** Every character of a control token is marked as such, so the token may be cut
  anywhere. The Rust marks where the token begins, and finds `</think>` only in one piece.
- **`stops`, two stop sequences that begin at the same place.** The shortest one is named, since it is there first. The
  server's Rust names the first one in the request's list if both come in the same step, and else the shortest. So
  there the name depends on how the tokens came. The text that is sent is the same.
- **`answers`, a broken call in `/v1/responses`.** Since `calls` knows it sooner, such an answer can end as `failed` where
  the server's Rust still waits, runs out of tokens and says `incomplete`.
- **`answers`, a custom tool with two inputs.** The model may write the parameter `input` twice. Then the client gets the
  first one, piece by piece and in the end. The server's Rust streams the first and says in the end that it was the last.
- **`answers`, streams that aren't streams.** The Rust can also write a whole answer in the form of a stream. No request
  gets there but those of its tests, so that is left out.
- **`pace`, when the last long prompt has its first token.** All tokens that are held go out at once. In the server a
  stream only learns that when its next token is due or comes, up to nine tenths of the gap later.
- **`pace`, tokens that are still on their way.** Tokens go out in the same call that brings them. In the server another
  thread does that a little later, and until then the engine may get more time than the reserve lasts.
- **`responses`, numbers.** The answer repeats `temperature` and `top_p` with the digits that the request has. The server's
  Rust writes the nearest `f32`, so 0.7 comes back as 0.7 there too, but 0.123456789 as 0.12345679. For -0 ours says 0.
- **`responses`, pictures.** They are only taken out of the request, and read later. So if a picture is broken and
  something after it is wrong too, the client is told of the second. The server's Rust tells of the first.
- **`responses`, a name that is in an object twice.** Only its last value counts, as in all of `json`. The server's Rust
  looks at both, so it can refuse a request for the first one.
- **`replies`, the size of a turn.** It is 64 bytes, and 24 for each item beside its text. The server's Rust counts the
  trees of its JSON as they are in memory. So the limit in bytes lets another number of answers stay.
- **`respond`, when a response is complete.** `completed_at` is `created_at` and the seconds since the engine took the
  request. The server's Rust looks at the clock of the day again, which somebody may have set meanwhile.
- **`respond`, a request that the engine refuses.** It always gets 503. The original says 400 if the engine calls the
  request wrong, and 500 for a fault that it doesn't know.
- **`respond`, a failure before the engine's first news.** The response says 0 cached tokens. The original knows the
  number as soon as the engine takes the request.
- **`desk`, how many responses are stored.** 512, with 256 MiB, or a quarter of that while memory is short, and an hour after the
  last use, as in the original without other settings. `DS41_RESPONSES_STORE_MAX`, `DS41_RESPONSES_STORE_MIB` and `DS41_RESPONSES_TTL_SECS` aren't read.
- **`schema`, which reason.** A schema that isn't supported is refused, always with the same text. The C++'s server, which is
  Rust, has a text for each reason, some sixty. Both refuse the same ones, except for the next point.
- **`schema`, many names and words.** The original puts all names and all words of an `enum` into tries, with at most
  16,384 nodes each, and refuses a schema that needs more. Here is no such limit. The others are the same: 12 levels, 1,024
  schemas, 128 properties, names of 512 bytes, and 4,096 words.
- **`intake`, answers that follow a schema.** The original does that if `DS41_JSON_SCHEMA` is 1, and else it only tells the
  model what `response_format` asks for. Here it is always so, and the setting isn't read.
- **`drive`, drafts that a grammar forbids.** The original checks them too, and they never stay. Here they aren't sent. The
  tokens are the same.
- **`grammar`, states.** The original gives each state a number, and keeps a table of them that has at most 16,384. Here a
  state is no number, and there is no table.
- **`grammar`, long lists of words.** The original finds the words of an `enum` that begin like the text in a trie. Here all
  words are looked at for each byte. With 129,000 tokens and 1,500 words of 9 letters a row took about 50 ms, and in the
  original less than 1 ms.
- **`masks`, which rows are kept.** The original keeps the rows of 256 states of any kind. Here only the rows of texts, and
  of names that may be any text, are kept, for 256 states too. The others are made anew each time.
- **`wire`** refuses flags that it doesn't know, slots from 64 on, and padding that isn't zero. The C++ ignores the
  first and doesn't check the second.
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
- **`tokens`, which vocabularies it takes.** It refuses one with an ID from 129,280 on, as v0.20 does, with two tokens for one ID,
  without a token for each byte, or with a merge whose parts or result aren't plain tokens. The server takes them all.
  It then drops bytes, or which token it means depends on the order in a hash map.
- **`tokens`, a text that is listed twice.** The first one counts. The server takes the last.
- **`tokens`, bytes that aren't UTF-8.** They become U+FFFD, one for each start of a character that breaks off. The
  server gets only UTF-8.
- **`tokens`, marks in a decoded text.** Each character says if it comes from a control token. The server has the text
  and a list of places.
- **`tokens`, long prompts.** The server cuts them into parts for several threads. Here one thread makes all tokens of a prompt.
- **`lists`, how the file is read.** As JSON. The original looks for `"vocab"`, `"merges"` and `"added_tokens"` in the
  file's text and takes what comes behind the first place with that name, so a part or a text with such a name, or a
  bracket in an added token, leads it astray.
- **`lists`, which files it takes.** `added_tokens`, `model`, `model.vocab` and `model.merges` have to be there and of
  their kind, an ID is a whole number from 0 to 2^32 - 1, and a merge has two texts. The original goes on without
  `added_tokens` or merges, and with a file that ends too soon or has something behind its end. It reads IDs up to
  129,279 only. The message says which part is wrong. It has a place in a list where the original has one in the file.
- **`lists`, a name that comes twice in `vocab`.** Its last ID counts, as in the original.
- **`tokens`, the built-in vocabulary.** The tests use it, and the engine never does: without a `tokenizer.json` it doesn't
  start. The original goes on with it, but its numbers aren't those of DeepSeek's file.
- **`chat`, answers of tools in answers of tools.** They are one flat list with a mark where one begins and ends, so
  nothing here calls itself.
- **`chat`, what is wrong with a message.** The error has the place of the message. The server has a text without it.
- **`chat`, an image where the prompt has no place for one.** `encode` refuses it: only messages of users have places,
  and those of tools, which become part of them. The server refuses an image of a system message, a developer or the
  model when it reads the request, and since v0.18.0 also one in a `latest_reminder`. Here a prompt always has exactly
  as many places as the messages have images.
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
  most 8192 bytes and a trailer 16384, always. Until v0.19.0 all of this depended on how the input was cut in the original.
- **`ask`, numbers of more than 1100 digits.** As a parameter they aren't a finite number. In the text for the model they stay
  as they are, and the original rounds them.
- **`ask`, an `f32`.** `temperature` and `top_p` are the nearest ones to the text, as in `decimal`.
- **`ask`, pictures.** They are only taken out of the request here. Whoever makes the pixels counts their tokens then, and
  says if a file is broken. So with two mistakes in a request, the answer may name the other one.
- **`ask`, the seed.** If the request has none, the answer is that it has none, and the caller draws one.
- **`intake`, what isn't there.** A request that asks for the probabilities of its prompt's tokens gets 501.
- **`intake`, the token 129264.** The rows of an image have it. A client that sends it in a list of tokens gets 400, and
  `drive` takes no prompt that has it anywhere but in the rows of its pictures. The C++ runs it as text. If the
  model writes it, it is text here too, also when the request goes on or runs again.
- **`job`, tokens that come with a fault.** They still reach the client, before the error. The original drops them.
- **`job`, `created`.** In a whole answer it is when the request came, as in a stream. The original takes the time when it
  writes the answer.
- **`desk`, what `pace` calls a long prompt.** The whole prompt counts, with the part that is there already.
- **`desk`, when the engine is gone.** A request that the engine hasn't taken yet is told that the server is busy (503, or 529
  for `/v1/messages`). In the original it fails like those that run.
- **`desk`, a stream that waits for a slot.** It has its header at once. If there is no memory for it when its turn comes, an
  event says so. The original answers nothing until the request has a slot, so it can still say 503, or 529 for
  `/v1/messages`. Whole answers do that here too.
- **`desk`, cached tokens when the engine is gone.** If the engine told nothing about a request, a stream says 0 cached
  tokens. The original knows the number as soon as the engine takes the request.
- **`desk`, times in `/metrics`.** They begin when a piece of the request is read, and not when a thread takes the connection.

- **`errands`, how many requests are read at once.** Six of up to 256 KiB, two of up to 4 MiB, and one larger one. The others
  wait in their line. The original has a thread for each connection, so 64 large requests all need their memory at the same time.

## What a request costs to read

Requests are read on [threads of their own](engine.md#requests-on-threads-of-their-own), so a long one holds up only others that
are as long. Until 26 December rank 0 read them with the thread that also leads the engine, and all others waited. The time
grows with the length of the request, for all kinds that were tried. These are nanoseconds of CPU for each byte of a body of 4 MB,
from the first byte to the prompt in tokens, on a core of an x86-64 machine. They were measured with `tests/desk_run`,
five times each, and the least counts:

| Body | ns per byte |
|---|---|
| One call of a tool with many short arguments | 510 |
| One tool with a large schema | 125 |
| Text of one letter, of spaces only, or in Chinese | 105 to 110 |
| Text with marks of the prompt's format | 86 |
| Text in English words, in one message or in pieces of 64 bytes | 56 to 66 |
| Many tools, many calls with answers that belong to none, names that nobody knows | 59 to 76 |
| Many messages, many pieces of text in one message, a prompt in tokens | 28 to 49 |
| Numbers, or JSON that ends too soon | 2 to 24 |

- **The arguments of a call cost the most,** since each becomes a line of the prompt that is much longer than itself:
  `"a1":1,` has seven bytes, and its line has a mark at both ends. 4 MB take 2.1 s, and 32 MB would take about 16 s.
- **A body in chunks of one byte** costs 165 to 218 ns for each byte that it holds, measured once with 1 MB.
- **Many calls with their answers** took time with the square of their number until `5946711`. Reading and ordering
  32,768 of them now takes 0.12 s.
- **An answer** costs 1.4 to 3.4 µs for each token, with 1,000 tokens as with 100,000.
- **A few words that go on from a stored response** cost as much as the whole conversation, since its prompt is made
  again. On the same machine, with DeepSeek's tokenizer, the middle one of 30 times (`tests/stall_diff.rs`, `LONG`):

  | Tokens of the prompt | Reading the stored items | Building the text | The tokens | Together | The original |
  |---|---|---|---|---|---|
  | 34,587 | 0.6 ms | 0.3 ms | 16.8 ms | 17.7 ms | 25.3 ms |
  | 137,659 | 2.1 ms | 1.7 ms | 65.2 ms | 69.0 ms | 88.1 ms |
  | 1,009,274 | 18.1 ms | 15.7 ms | 492.4 ms | 526.3 ms | 694.6 ms |

  Sending the conversation whole costs about the same.
- **Another client's stream** goes on. The test with huge requests in `tests/whole.py` sends some with a call that has 2,200,000
  arguments, 32 MB. One takes 2.6 to 3.2 s. In two runs the stream stood still for 0.18 and 0.23 s at most, and 187 and 234 small
  requests were answered meanwhile, in 0.06 s at most. Before there were threads, the stream stood still for 3.05 s, and no other
  request got an answer. These are times of a busy x86-64 computer.

The table is with a small vocabulary. `tests/stall_diff.rs` measures whole requests with DeepSeek's `tokenizer.json`, and
the original's functions beside them. Both ran on a busy host:

| A text of the user | Bytes | Tokens | Port | Original |
|---|---|---|---|---|
| English words | 433 KB | 100,021 | 0.04 s | 0.04 s |
| One word without an end | 800 KB | 100,007 | 0.38 s | 0.44 s |
| Digits | 300 KB | 100,021 | 0.02 s | 0.02 s |
| English words | 32 MB | 7,742,416 | 3.1 s | 3.4 s |
| One word without an end | 32 MB | 4,193,822 | 25.8 s | 26.0 s |
| Digits | 32 MB | 11,183,476 | 2.5 s | 2.4 s |

**So one client can hold up those for 25 s or more that also send more than 4 MB.** The original needs as long, but has a thread
for each request. Of 1 MB, messages of the system with a tool in each take the longest: 1.5 s, and 1.2 s in the original. Nearly all of
that is for the tokens, since each brings a long text of its own into the prompt.

A prompt that is too long for the model gets refused. Since `within`, its tokens are only made until there are too many.
The text of the prompt is still built whole, and one word without an end is still read to its end. The tokens of
`/v1/responses` and of a count are still made to the end, since their answers say how many there are. These are bodies of 32 MB
with the 1,048,576 tokens that the model has room for. The memory is the most that the program had, less what it had before:

| Body of 32 MB | To the end | Until there are too many | The original | Memory | The original's |
|---|---|---|---|---|---|
| English words | 2.9 s | 1.6 s | 3.3 s | 365 MB | 211 MB |
| A tool in each message of the system | 41.7 s | 2.5 s | 40.4 s | 1,094 MB | 2,247 MB |
| Empty messages | 8.1 s | 4.1 s | 2.4 s | 1,221 MB | 1,311 MB |
| Small numbers, in a tool | 8.5 s | 3.9 s | 9.3 s | 1,454 MB | 3,593 MB |
| An argument with a list of `5e-324` | 25.1 s | 22.5 s | 5.6 s | 434 MB | 1,259 MB |
| One word without an end | 28.2 s | 30.1 s | 25.1 s | 2,435 MB | 1,271 MB |
| Lists in lists, in an argument | 16.0 s | 21.5 s | 12.9 s | 3,790 MB | 2,351 MB |

The computer was busy, so two of these took longer although they had no more to do. For the last three, the time is in the
text of the prompt or in one word, where nothing stops early.

**The memory is a danger of its own.** On a Spark, the weights and the KV leave 4,096 MiB free by default, and the script ends
the whole engine when less than 3,072 MiB are left for three seconds in a row. So one request that needs more than 1 GB for
that long can end it. Threads don't change that. There is one body of more than 4 MB at a time, as before, and beside it two of
up to 4 MB, for which the worst of these need about 500 MB each. Nobody has tried it on a Spark.

**A Spark is much slower.** English words cost the ARM64 engine 14,434 instructions for a byte, and 85 ns here. If other
bodies slow down alike, a second here is about 170 billion instructions, or 15 to 65 s on a Spark. That is reckoned from
one count and an estimate of a Spark's speed, not measured:

| Body | Here | On a Spark |
|---|---|---|
| 256 KB of English words | 0.02 s | 0.3 to 1.4 s |
| 256 KB, one word | 0.14 s | 2 to 9 s |
| 256 KB, a tool in each message of the system | 0.38 s | 6 to 25 s |
| 1 MB, a tool in each message of the system | 1.5 s | 22 to 98 s |
| 32 MB, one word | 28 s | 7 to 30 min |

Only the client of such a request waits for that, and others whose requests are in the same line.

## What a first start needs

[running.md](running.md) has the steps.

- The weights in ds41-fast's own files, `rank0.ds41` to `rank3.ds41`, and the tables beside them. Its programs in `pack/`
  make them from DeepSeek's. They run once, and aren't ported.
- The engine and the `mover` for ARM64. `tools/arm64.sh` makes the engine. The `mover` has to hold the kernels as machine
  code (`CUDA_OXIDE_EMBED=cubin`): a driver of CUDA 13.0 doesn't read the PTX of CUDA 13.5.
- For a ring of cables, SparkNet's library `libsparknet_roce.so`, version 0.8.0, and a map of the cables.

Kernels that copy boxes of tensor maps declare an alignment of 1024 for their shared memory. With such a kernel in the module
`ptxas` rounds the shared memory of all of them up to a multiple of 1024, so it makes other machine code of the others too. A GPU
[has run that code](../README.md#the-kernels-on-a-gpu).

## What Rattle and its ARM64 backend still lack for this

- **System calls from threads.** The backend has threads, and a theorem about ARM64's own, weaker memory, and `errands` uses them. But
  under a claim about system calls, such as the engine's, Rattle's contracts let a new thread make none. So it can't wake
  the engine up, which looks for results by the clock instead. The original's threads for the rings and for reading ahead are in the `mover`.
- **Floats.** The backend has them now. Nothing needs them so far: `decimal` and `gauges` compute the bits of floats with whole numbers.
- **`io_uring`, `epoll` and mappings of files.** `mover-disk` has the first of these. Files, sockets, lists of buffers and
  `ppoll` work, and so do arguments and the environment.
- **Pages of 4 KiB.** The theorem about whole executables is for Linux with pages of 64 KiB. Many Sparks run a kernel with
  4 KiB. Nothing there is known to go wrong, but it isn't proved.
- **Speed.** The verified backend keeps most locals in memory, so the ARM64 engine needs more instructions than the x86-64 one, whose
  times say nothing about a Spark. Since 29 December, passes inline functions before that. Under
  QEMU's user mode an engine without them took 32 times as much CPU time to read the tokenizer, 23
  times for a long prompt, and 5 times for a stream, where much of the time is Linux's.

  A pass with drafts has two messages, and before each the GPUs wait for rank 0. Thirteen ARM64 engines were counted from 26 to
  29 December, each with one change more, in millions of instructions, in the middle of all passes
  (`DS41_KV_TOKENS=20971520`, 300 tokens for each stream, 32 slots, toy movers):

  1. 60cb666d… waits for an answer to each order, so a pass had three messages or more.
  2. f37b7c80… sends orders that are only answered with "done" [in one message with the next one](engine.md#several-orders-in-one-message).
  3. afc46e67… gets the numbers by which `guess` finds copies in a text from those of the place before. The others added up to 64
     tokens again at each place.
  4. cb95117b… turns the words of an order into bytes, and compares texts, sixteen words at a time. It also reads its tables of
     constants where they lie. Before, each look at one copied all of it.
  5. 5f0256fa… comes from a better backend. Most locals of a function are read and written by one instruction, where it took two or more.
  6. 1c90b3ae… doesn't go through all connections any more when no token goes out and nothing is due. The others did so twice for
     each message, and moved each connection's state several times.
  7. b43f4de3… comes from a backend with shorter calls. A function puts its arguments straight where they stay, and words near
     its frame are copied without a pointer to them.
  8. 28868565… comes from a backend that copies and fills more than 64 bytes in turns of 64, where it took a turn for each word
     or byte. It also has all that came to the engine since the seventh, which needs as many instructions as before.
  9. bce4aa0e… is the same program, but [passes](https://github.com/christopherowen/rattle-arm64/tree/main/rattle/ports/arm64#the-passes-over-mir)
     inline functions, and leave out what nothing needs, before the backend compiles it. AnTT's core checks that too.
  10. d537b600… is the same program too, from a backend that uses what MIR says of alignment, so most pointers aren't tested any more
      before an access. It also writes with `str` what MIR stores plainly, where it had the ordered `stlr`.
  11. 8d2a3a61… is the same program again. The passes now turn a variable into locals if its address is used only to load, store
      and test whole fields. They also leave a function by itself if it would bring its caller a large frame.
  12. 1c3f2afc… is the same program again, from a backend that doesn't store a value that only the next statement with code
      reads. That one computes it where it needs it.
  13. 809085f9… is the same program again, from a backend that jumps right after it has compared two numbers. Before, it first made a
      0 or 1 of the answer, and then compared that.

  | Streams that get text in the pass | 1 | 8 | 16 |
  |---|---|---|---|
  | Messages in a pass, on average, in the first engine | 5.6 | 3.0 | 3.0 |
  | In the others | 2.6 to 3.3 | 2.0 | 2.0 |
  | Rank 0, from each answer of its mover to its mover having the next message, all of a pass together. The GPUs wait for this. 1 | 6.2 | 12.0 | 22.0 |
  | 2 | 5.0 | 11.1 | 20.6 |
  | 3 | 4.8 | 10.3 | 18.9 |
  | 4 | 4.4 | 9.3 | 16.6 |
  | 5 | 3.1 | 6.4 | 11.2 |
  | 6 | 3.0 | 5.4 | 9.4 |
  | 7 | 2.5 | 4.3 | 7.3 |
  | 8 | 2.0 | 3.8 | 6.8 |
  | 9 | 1.0 | 1.8 | 3.2 |
  | 10 | 0.9 | 1.6 | 2.9 |
  | 11 | 0.8 | 1.5 | 2.7 |
  | 12 | 0.8 | 1.4 | 2.3 |
  | 13 | 0.7 | 1.2 | 2.1 |
  | Of these before the pass itself, in the seventh | 1.3 | 2.1 | 3.3 |
  | Rank 0 after the messages, in the seventh: text, JSON and sockets, while the GPUs work | 0.5 | 1.6 | 3.4 |
  | The same, in the eighth | 0.2 | 1.2 | 2.6 |
  | The same, in the ninth | 0.1 | 0.7 | 1.5 |
  | The same, in the tenth and the eleventh | 0.1 | 0.6 | 1.3 |
  | The same, in the twelfth | 0.1 | 0.6 | 1.2 |
  | The same, in the thirteenth | 0.1 | 0.5 | 1.1 |

  A stream alone has more messages, since it asks for the experts of its rows and may try another token beside its drafts.

  So two thirds of a pass or more are on the path that the GPUs wait for, 0.6 million and 0.10 for each stream in the thirteenth.
  With 32 streams that would be about 4 million. The thirteenth reads DeepSeek's tokenizer and answers after 5.8 billion
  instructions, where the twelfth needs 6.5, the eleventh 7.4, the tenth 8.8, the ninth 9.8 and the eighth 23.8. It reads a prompt
  of 112 KB with 76 million, where they need 85, 103, 106, 122 and 311. Rank 1 took another 1.1 million from an order's arrival to
  its mover having it, with the older backend and before the orders went over the network cards. Twice a second the look at the
  slabs added 3.2 million on rank 0 with that backend.

  Nobody has measured a pass on a Spark. A core of one did 2.4 to 4.8 billion instructions in a second for the tokenizer and
  for text (see below). That was code of the older backend, without the passes. At the same
  speed the GPUs would wait 0.4 to 0.9 milliseconds in each pass with 16 streams. Fewer instructions may each take longer, so
  only a Spark can say how much of that comes true. No text for a
  client is made before the order is out. Since 26 December requests are read on threads of their own, so a long new prompt holds
  up the other streams only with what follows its reading.

### Speed: must the GPUs wait for all orders?

This comes from reading both engines and from the counts above. No time was taken on a Spark.

- **What needs no answer** doesn't wait any more. What a pass cuts goes out with the next `Draft`, and a
  slot's `Reset` with its first pass. That saves the way to the mover and to all ranks and back for
  each of them, and a little of rank 0's work. The original does it for what is cut, unless `DS41_CTRL_COALESCE_TRUNC` is 0.
- **`Draft` can't go out before the tokens of the pass are there**, since it begins with the last one that was accepted. The
  original has a way around this too, for one stream: with `DS41_C1_GPU_PIPELINE` the GPU itself compares the tokens and
  starts the next draft, while rank 0 does its books. But it's off unless somebody asks for it. The comment there says that
  a waiting draft of 5 tokens keeps the engine from going up to 7, and that each step pays for more kernels. So a
  comparison with the original as it is by default has no draft that starts early in this way.
- **`Run` needs the drafts.** Which slots run, and which pages they have, is known while the GPUs still draft. How many rows
  each slot gets isn't. Nobody has looked into how much rank 0 could do ahead.
- **The verified backend keeps most locals in memory.** Inlining halved what the eighth engine needed, since each call of a small
  function takes dozens of instructions, and the library has many of them. What is left also loads and stores locals that a register
  could hold. Nobody has counted how much of these numbers that is.

A function that others go into needs more of the stack. With requests that nest as deep as the engine takes them, and with answers
of the model that do, rank 0's main thread used 696 KiB of its 4 MiB at most in the eleventh engine to the thirteenth, 828 in the
ninth, and 512 in the eighth, whose functions aren't inlined. Its other threads used 492 KiB of their 8 MiB, 484 in the ninth, and
304 in the eighth. From the frames in the machine code and the engine's own limits, such as 65 levels of JSON, nothing that a client
sends takes more than 0.9 MiB of the first and 0.6 of the others in these three. That is reckoned and not proved. A process whose
stack runs out ends, which the claim allows.

Whatever goes out earlier, the copies of pages rest on three things that have to stay so: only `Run` writes to pages, each
`Run` has all the copies that still wait, and the mover makes these before the rest of it, in their order.

### Speed: what grows with the requests

These are instructions of rank 0, with `DS41_KV_TOKENS=20971520` (819,200 pages in 400 slabs) and 64 slots. Passes, the
tokenizer and a request that gets a slot were counted twice: with the ARM64 engine ff8aeeb7…, which looked at all pages in each
pass and copied the prompts, and with cea02e24…, which doesn't. The other rows are of an older one, d6003fcb…, without drafts.
*Counted* is what QEMU's user mode ran. *Reckoned* follows from the counts for one page, token or byte, for sizes that nobody
ran, or from reading the source where it says so. The times take 2.4 to 4.8 billion instructions for a second. That
comes from sp2, a Spark, and from counts that weren't made in the same run: reading DeepSeek's tokenizer takes 39 billion
instructions in QEMU, and took 10.8 s on a fast core, so 3.6 billion a second, and 2.4 on a slow one. 256 KB of English took
0.785 s on a fast core, which is 4.4 to 4.8 billion a second, with 13,197 or 14,434 instructions for a byte. Passes weren't
timed there.

| What | Counted | Reckoned |
|---|---|---|
| **Each pass**, all of it: up to the next order, and then the text and the sockets. A request gets its pages for the prompt and `max_tokens` when it comes in, and they are looked at only before its first pass | 6 texts of 16,000 tokens: 11.0 to 11.3 million, and 21.6 to 21.9 before. 16 of 200 with `max_tokens` 8,000: 20.2 to 20.7, and 26.2 to 26.9 before. 32 of these: 36.5 to 37.7, and 49.9 to 51.2 before | 5 million, and 1 for each running request. 64 short chats: 69 million, 14 to 29 ms. Pages add nothing now. Before, each added 0.001, so 0.8 billion for all of them, 0.17 to 0.33 s |
| **A prompt**, from text to tokens, in one go. No other stream gets on meanwhile | 13,197 for a byte, and 11,646 if the same text came before. 14,545 and 12,940 without the table for ASCII. 131 KB: 1.7 billion | 100,000 tokens: 0.8 to 1.6 s. 1,000,000 tokens: 8 to 16 s |
| `tokens::kind_of`, 0.9 % of that | 120 for an ASCII character, from a table. 1,419 without it, a tenth of all | Other characters still take about 1,400 |
| **A request that gets a slot**: its prompt is compared with those that the slots hold, where they are | 20 tokens, while 6 of 16,000 run: 0.7 million, and 68.4 while these were copied twice. 100,000 tokens that begin like one that a slot holds: 127 million, 212 for a token in each of 6 comparisons | 32 slots that all hold the same 100,000 tokens: up to 4 billion, 0.8 to 1.7 s |
| **A request that waits for pages** while a slot is free: once for each order that maps slabs, and not at all if no slab can come | | From reading: a look at the list of slabs in each pass. Before, the same copies in each pass, 1.5 to 2.9 s if long prompts fill all pages |
| **Slabs that get memory** | 4 slabs at the start: 1.9 billion before `split` began at the end of the list, and a few million since | 1 million for a slab |
| **Slabs that are taken away**: `split` goes through all free pages for each. Each look, twice a second, takes only so many as it can in 500,000 steps, but at least one | | A look: 0.1 to 0.2 s. All 400 slabs: 1 to 2 minutes, with requests between. In one go it was 20 to 39 s without any |
| **The look for spare slabs**, twice a second | 3.6 million, and 381 million before `spare` left out the slabs without memory | |

## Which cuda-oxide

`upstreams.json` has the commit: `bcede2b` of the branch `libnvvm-ptx` in our fork. The kernels need these of its commits,
which NVIDIA's `main` doesn't have:

| What | Why |
| :--- | :--- |
| Rules for `verify`: `mma` with registers, indices of several digits, writes after a barrier, lanes that have to meet | Without them Lean refuses kernels that it now proves |
| What Lean hears of values on the stack | See below: Lean could prove a kernel that reads or writes outside of its buffers |
| `.sys` on updates of system scope, and `convert::cvt_f32_bf16` | The network cards and the CPU read these words, and the instruction is that of the C++ |
| `ptx-compiler = "libnvvm"`, in `kernels/.cargo/cuda-oxide.toml` | NVIDIA's optimizer makes the PTX, as for ds41-fast's kernels, and no longer LLVM's |
| `CUDA_OXIDE_EMBED=cubin` | The Sparks' driver doesn't read the PTX of CUDA 13.5, so the program has machine code |
| `grid.x`, `grid.y` and `grid.z` in `requires` | The launcher refuses a grid that is too small. Lean doesn't get these conditions, so no proof depends on them |
| A closure without an attribute is always inlined | As a call it reads what it captures through local memory. 17 kernels had such calls, and `project_twice_narrow` took seven times as long as the kernel that it ports. `tests/ptx/calls.py` finds them |

**What Lean is told.** With `verify` a kernel loses its checks at run time, so Lean must not be told more than is so. NVIDIA's
exporter does so in places ([issue 1939](https://github.com/NVIDIA/cuda-rust/issues/1939), open on 28 December 2026): it takes one
field of a struct for another that nothing was written to, or a struct for its first field. We found more of the kind. It missed
what a function writes through a `&mut`, kept a value from before a loop, and lost a pointer inside an `Option`, whose access Lean
then never saw. Our fork forgets what it can't follow, and refuses such a pointer. It has 14 tests for this. With the exporter of
before, a wrong kernel gets through in 9 of them. None of our kernels relied on this: all 82 with `verify` are proved again
without a change to a contract, for 81 of them Lean gets the same text as before, and the machine code of all is the same. We left
out the fourth fault of the issue. It is about TMEM, which the Sparks' GPU doesn't have.

**Registers that don't fit.** `ptxas` says which kernels move registers to local memory and back (`tests/ptx/stack.py`). With LLVM's
optimizer 261 of our 1,251 kernels did. With NVIDIA's 48 do, about 4 in 100, and of ds41-fast's 2,853 it is 34, about 1 in 100.
Local memory is slow, but how much time the change saves hasn't been measured on a GPU. No byte test can show such a thing, since the
results are the same.

**Open: Lean can't follow a kernel that goes round until all rows are done.** `unpack_rows`, `unpack_word_rows`, `pack_best` and
`unpack_best` do that. A block takes the rows `block`, `block + grid.x`, `block + 2 * grid.x` and so on, and that no two blocks
write the same place (`disjoint_writes`) isn't proved. The tests in `tests/ptx` show it for their cases, with a detector for races.
Two things are missing in cuda-oxide:

- Its model of a launch doesn't say that a block's number is below the number of blocks (`validThread`). Without that, block 5 of
  4 would write where block 1 does in its next round.
- Its rule for products (`tryMulOrderSplit`) wants factors that come from the thread's own numbers. Here one is the round, which
  is the variable of a loop.

The kernels would also have to compute a row's place from the round in each round, where they now add to the last one. Lean forgets
what such a sum was. This changes their PTX, so all three come after the first start.

That they stay within their buffers (`no_oob_idx`) can't be proved alone either. They write through a `DisjointSlice`, whose check
ends in a trap, and Lean refuses a kernel with one. A slice as `&mut [T]` has no trap, and then cuda-oxide wants the proof of
`disjoint_writes` as well. So the check stays in these kernels, and stops one that would write past the end.

## What v0.18.0 adds

The port began with v0.15.0, and does what [v0.20.2](#what-v0202-changes) does now. This is what v0.18.0 (`45a2f1b`, 24 December
2026) does by default with four nodes and the port lacks, from its changelog and its code. The answers stay the same to the bit
unless it says otherwise.

| What | Where in v0.18.0 | What it touches here |
| :--- | :--- | :--- |
| The command for a long prompt says what all rows share only once, goes over RDMA, and brings the tokens of the whole prompt at the first time | `ds41_prefill_ctrl.hpp`, `ds41_prefill_pair_run.hpp` | Nothing any more. `Run` has always said these things once: a pair of chunks takes 128 KiB here, and took 1.2 MB there. That is 1 ms at 1 Gb/s before a pass of 32,768 rows, so sending the tokens of later chunks with the first one isn't worth another kind of order. Orders go [over the network cards](engine.md#orders-over-the-network-cards) too |
| A ring of cables: transfers that no neighbour's CPU has to pass on. They are the sums of a prompt in pairs (`DS41_RING4_PAIRED_RS`), gathers of bf16 from 64 KiB on (`DS41_RING4_BF16_AG_MIN_BYTES`), gathers of bytes from 128 KiB on around the ring, where the rows of the opposite rank are unpacked first (`DS41_RING4_AG_MIN_BYTES`, `DS41_RING4_AG_ARRIVAL_UNPACK`), and only those of the 128 last rows that a rank reads (`DS41_RING4_SPARSE_SWA`) | `ds41_ring4_opt.hpp`, `ds41_ring4_paired_rs.hpp`, `ds41_gpu_direct_ring.hpp` | Nothing any more. `rounds` has the routes with their proofs, `mover-ring` [takes them](../mover-ring/README.md#a-ring-of-cables), and three kernels add for the partner: `wait_for_partner`, `add_partner` and `add_pairs_to_rows` |

Clusters of three nodes, and one engine that serves the model with and without steering, are new too. Both are off unless a setting
asks for them, and nobody has planned them for the port. [The list of bugs](ds41-fast-bugs.md) says which
ones each release fixed.

Of the kernels that are ported, v0.15.0's PTX has 2,114 variants, launched or not. In v0.18.0 the text of 1,343 is the same, though
some have got another parameter, such as the number of nodes. 716 have changed, some of them only by a fix for one of those bugs.
55 are gone, and 249 are new. `tests/ptx/between.py` lists them with their crates. Four kernels had to change for that: the attention of images, that of long prompts, the choice of a draft from a list, and the
first step of the experts for up to 8 rows.

## What v0.19.0 changes

v0.19.0 (`471610f`, 25 December 2026) runs on one and on two Sparks too, and nearly all that is new is only for these. This section
is about four, and [the next one](#fewer-than-four-sparks) about the others. With four nodes the setting of each new default is off, or does nothing. What is left are corrections, and the
engine has them:

- **Memory that comes too slowly** counts as none, and then the requests go on without it for a while:
  [engine.md](engine.md#the-memory-of-the-pages). The answer to a request that gets none says that it may work in a minute.
- **A call that the model writes although the request has no tools** is left out, and the client never sees its marks.
- **The tools and the form of a developer's message** get into the prompt, as those of the system's message do.
- **A `tool_choice` without a type** that names a tool asks for that tool. In a picture's place, a `latest_reminder` is
  refused like a system message.
- **Numbers in the prompt** that are as near to two shortest texts get the one with the even last digit, as in Python.
- **`http`** sends no `100 Continue` to a client of HTTP/1.0.
- **`/metrics`** counts the checkpoints that were refused because of a picture, as `other`.
- **The map of the cables**: a control character in a card's name or address is refused, and so is an escape such as `\u0072`.

All host parts are compared with v0.19.0, and `tests/pieces.py` says which lines of it are written again in the tests. The
corrections of the start and of the log were never needed here. One thing is left:

- The question how much memory the ranks have goes over the cables in v0.19.0, and here over TCP, as all orders do.

**The kernels** give the same results as those of v0.19.0. Of the variants that are ported, it changes the text of 42, and 156
have got one more parameter, such as the number of nodes. The tests of these kernels ran again with v0.19.0's PTX, and
none of ours had to change. The others have the same text in both (`tests/ptx/between.py`). Two things are new in the tests:
- `tests/ptx/ptx.py` knows the kernels with one more parameter or argument, and gives them what stands for four nodes without
  the offload to disk. So the tests run with the PTX of either version.
- `best_of_tile` has rows of 32,320 tokens now, as each of four ranks has. v0.19.0 goes by that number, and no longer by the
  length of the row, so the 6,000 of before were too few for it.

v0.19.0 has 38 more kernels than v0.18.0. One of them runs with four nodes: `rt_dsv41_iota_vis_kernel`, for rows that read
all entries before them. It does what our `pick_all` does, and also writes -1 behind a row's last entry. Whoever reads the
entries goes by their number, so ours doesn't. The others are for one or two nodes, or can't be reached, and `kernels/*/kernels.txt` has
the reason for each.

**The movers** make the same calls as v0.19.0: 1,542,876 lines of all four ranks are the same with a stand-in for the
ring. With the real ring it is 1,720,464 at a switch, and 1,896,064 in a ring of cables, with all the routes that the
table about v0.18.0 says of such a ring. `tests/trace/mesh.cu` connects the cables itself, so it turns these on as the
engine does. The block of a pass has 64 bytes more, always 0, where the original keeps a setting of the offload.
`tests/trace/compare.py` knows which launches have one more argument, and what four nodes pass there. Each kernel that
v0.19.0 launches by default has a test in `tests/ptx` that compares it with ours.

## What v0.20.2 changes

v0.20.0 to v0.20.2 (`329734c`, all of 27 December 2026) make one, two and three Sparks faster, and with v0.20.2 four as well. This
section is about four. Three defaults are new there: the memory is sorted at the start, drafts copy text with changes, and the
search for old tokens is shorter.

**Drafts from earlier text with changes.** Structured answers repeat with differences: the next record, a changed name, numbered
lines. `edits` (`ds41_edit_copy.hpp`) keeps a cursor in the earlier text and learns within the request what changes. For a request
that is alone, such a draft takes the drafter's place if it promises 0.2 tokens more in the same time, or else may follow the drafter's
tokens. `alone` chooses the length by the prices of the pass. A slot may have 15 drafts in a pass now, and the drafter still
makes 8 at most. `fields` finds the values of fields in a prompt. A long prompt is read over several passes, where the original reads
it at once. The better choice at temperatures above 0, longer greedy drafts and the end of drafts for experts on NVMe are for one
to three Sparks, and aren't ported.

**Pictures.** A request may have up to 128 pictures with 26,214 rows, in place of 32 with 16,384. Their pixels are only read if they are
needed: not for a picture that the ranks still have, nor for one in the part of the prompt that needn't run again
([engine.md](engine.md)). All ranks have a picture here, so nothing is sent again, where the original keeps the rows on rank 0
and sends them.

**Which tokens may come.** With v0.20 a pass draws among all tokens, also for a request with a schema. Only if the grammar
refuses the token does the row draw again, with its mask. `top_p`, `top_k` and `min_p`, which is new, now go by exact rules, and rank 0
chooses from all logits of the row ([engine.md](engine.md#which-tokens-may-come)). Here `redraw` says which rows are looked at again,
and `sieve` which token a filter leaves. The mover says of a row only what that choice needs, and not all its logits, for
Rattle's ARM64 has no logarithm. The tokens are the same. Drafts that a grammar refuses still don't go out here.
Requests with a schema or a filter get no branches, and nothing behind a wrong draft is kept for them, as in v0.20.2. A request without
either costs no extra order.

**Sorted memory.** Before the mover loads the weights, it finds out which of two kinds each free page of memory has, and gives each
layer pages of one kind ([running.md](running.md#sorted-memory)). `kinds` proves that each page is given away once or is left over, and
that the pieces are all of the weights. The mover can't call it, so it has the same functions in Rust (`mover-kinds`). The tests ask both the
same as the original. A page with the wrong kind would only cost speed.

**The server**, all of it in the engine:

- **Blanks at both ends of an answer** stay. Only those beside a call of a tool go, and the line feeds before a chat's thought.
- **A chat's stream** says what it used only with `stream_options.include_usage`.
- **Thinking** is also off with `thinking: {"type": "disabled"}`, and with `thinking_mode: "chat"` in `chat_template_kwargs`.
- **`HEAD`** gets the head of the reply alone. Unknown addresses below `/v1` give an error in JSON.
- **A form with a task**, or where the model goes on with a message, is refused.
- **A `tokenizer.json`** with a token that the model doesn't have is refused at the start.
- **Stored responses** may take a quarter of their bytes while Linux has less memory left than `--floor-mib`.
- **A stop** gives the clients half a second for their last replies.

**The network and the start**:

- **A late order** makes all movers meet on the ring first: [engine.md](engine.md#orders-over-the-network-cards). The original does
  that for the orders of pictures and of log probabilities, which only go over TCP there. Here it is each order that doesn't fit
  into a message.
- **A card tries longer**, about half a second in place of 32 ms, before the ring counts as broken.
- **The launcher** works with a full `/tmp`, takes settings with the line ends of Windows, and refuses a list where one value
  belongs. It writes down a process before anything can wait or fail.

Some corrections were never needed here:

- **A long prompt that never started** because short ones kept coming. At most three rounds of short prompts go first, in `turn`.
- **After a numerical fault** nobody may begin from any slot that could have the damaged entries, also from one that still runs.
  `begin` marks them all at once, before the next request is looked at.
- **An interrupted start** can't block the next one, for no lock is held while files are read.
- **A cleanup that fails halfway** ends the engine, as each order that fails does.

Some things stay different:

- The question how much memory the ranks have, and the orders `Map` and `Unmap`, go over TCP. v0.20 asks over the cables.

**The kernels**: of the variants that are ported, v0.20.2 changes the text of 54, and has 43 new ones. With one to eight rows, the search for 512
old tokens takes three kernels: `ask` makes the queries and weights, `score_N_early` scores all keys, and `choose_keys` picks the best
512 and finds their entries. Once a row is at position 16,384 or later, only `ask` is used, and the rest goes as before. Up to 16 rows of
a slot can be taken back, for 15 drafts from a copy. A row whose input to the head is all zeros counts as a fault where the
token is chosen, without a kernel of its own.

v0.20 has four more kernels than v0.19.0, and all run with four nodes: the three of the search, and the one that times the
pages (`read_sets`).

On 28 December all tests of all kernels ran against v0.20.2's PTX, and not only those of the kernels that it changes: 1,386, with the
same results on both sides. In `rounds.py` too few blocks leave out no work in any of them.

**The movers** make the same calls as v0.20.2: 1,628,945 lines of all four ranks are the same with a stand-in for the ring. With
the real ring it is 1,810,781 at a switch, and 1,988,321 in a ring of cables. The memory is sorted on both sides. Without a
name, v0.20.2 has six more buffers then, and `tests/trace/compare.py` counts them.

## Fewer than four Sparks

Most of this is the work of [christomitov](https://github.com/christomitov). The mover can cut the weights up for one to four Sparks,
send and add up among two to four, read experts from the disk where they don't all fit into memory, and draft there.
`mover/src/bin/tp2_bench.rs` runs a prompt that way on two Sparks and times it.

What is missing, or not known:

- **The engine can't start it.** `engine` and all that is proved about its orders are for four ranks.
- **Nothing launches 12 of the kernels yet.** They are `all_last_layers_{8,16}_1152`, the same two with `_early` and with
  `_to_ring`, `last_layers_16_1152`, `take_from_first_world`, `norm_projections_tp2`, `sent_8_wide`, `score_and_gate_1152` and
  `up_tiles_16_masked`. They have been compared like all the others: the 59 kernels that are only for fewer Sparks, or only
  launched there, now have the bytes of ds41-fast's too. It has none like `wait_and_add_residual_rmsnorm_tp2` and the same with
  `_rows`, so these were compared with four of its kernels in a row. They add the squares in another order, so a row could differ
  in its last bit, but none did in the tests. And where an expert has to come from the disk, the GPU asks our CPU side for it in
  another layout, so for the three kernels that do so, the test says what has to be there.
- **`paging`, `tp_exec` and `tp_collective` are models.** Their proofs check, and say what the rules in `mover-paging`, `mover-exec` and
  `mover-ring` have to do. No test compares the models with that Rust, and no planted bugs show what the contracts would miss.
- **No launch was compared** with ds41-fast's on fewer Sparks, as `tests/trace` does it for four.

Four Sparks do what they did before: they launch the same kernels as ds41-fast, in the same order and with the same arguments, at
a switch and in a ring of cables. `tests/trace/real.sh` compared that after both sides had been put together. Four things were put
back or repaired for that:

- The attention of a pass with one row takes eight heads at a time on four Sparks, as in ds41-fast, and doesn't fetch the last
  matrix ahead. Other numbers may be better, but nobody has measured them on four.
- The mover loads the weights first and connects its cards after that, as ds41-fast does. Where experts come from the disk, it is the
  other way round, for the ranks have to agree on the places.
- The kernels that wait for the ring start after the kernel before them, as in ds41-fast. Four new ones could start sooner, and read
  the number of the operation without waiting for the kernel that sets it. They are gone. Two for two Sparks did the same, and now
  wait first. The stand-in for CUDA refuses such a launch from now on.
- With two and three Sparks a rank waits until the others have begun an operation, before it writes to a slot that they
  may still read: ds41-fast's `ring_uses_rx_credit_for_op`. The code that writes counted on that, and the one that sends left it
  out for most operations.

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
   to code that is already here. `tests/ptx/between.py` says which kernels differ. That was done last for v0.20.2.
5. A kernel states its block and its buffers' lengths in `launch_contract`, so the host checks each launch, and no
   launch is `unsafe`. Where Lean can follow the kernel, `verify` proves its accesses and removes the bounds checks.
   With our fork it also proves that lanes meet: at a barrier even in a loop, and at each shuffle, vote and reduction.
   NVIDIA's accepted kernels that can hang there. It still can't see a lane that never leaves a loop. That the lanes of a
   warp get the same result from a vote is an assumption.
   A contract also says how many blocks the kernel needs (`rows <= 2 * grid.x`), or a launch with too few leaves rows as
   they were. That happened, see [the mover's README](../mover/README.md#what-each-check-cant-see).
6. A bug in the original goes into [ds41-fast-bugs.md](ds41-fast-bugs.md), with its place, its effect, and how you know.
   When a release of the original fixes some, one commit takes them out.
7. When something can't be written or proved, extend Rattle, its ARM64 backend or cuda-oxide, in our forks.
