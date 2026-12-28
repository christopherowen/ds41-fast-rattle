# The mover

The mover is the one process of each rank that calls foreign libraries: CUDA, libibverbs, and later the disk. The engine,
which is in Rattle, starts it and talks to it through two pipes. The mover decides nothing. It gets an order, launches
the kernels in the right order, moves bytes, and answers. It takes the place of `src/runtime`,
`src/pack_vmm_loader.cpp`, `src/gpu_direct_ring.cpp` and the Engram's store of ds41-fast.

This is also the guide for those who port the rest. Paths and lines of ds41-fast are those at
`d29e908` (v0.15.0), unless another version stands beside them.

## What is here

| File | What |
|---|---|
| `main.rs`, `arguments.rs`, `pipe.rs`, `orders.rs`, `words.rs` | the pipes, the orders and the answers |
| `early.rs` | orders that also come [over the network cards](../docs/engine.md#orders-over-the-network-cards) |
| `mover.rs` | `Loaded`, which has all that is on the GPU, and which function each order goes to |
| `device.rs`, `order.rs` | streams, events and graphs, and what each stream has waited for |
| `memory.rs`, `pages.rs` | buffers, pinned memory, and addresses that get memory slab by slab |
| `kernels.rs` | the kernels, and how a launch is prepared |
| `pack.rs`, `sha256.rs`, `weights.rs`, `model.rs` | the weights and their shapes |
| `work.rs`, `pass.rs`, `slots.rs` | the work of a pass, what the GPU knows of its rows, and what each slot has |
| `branches.rs` | what changes a slot beside its passes: starting over, going back, branches, and running a part again |
| `layers/` | a layer; `layers/plan.rs` says which rows it works on, and `layers/mixes.rs` is the example for a port |
| `layers/attention.rs`, `layers/attention/` | the heads, the compressed entries, and which of these a row reads |
| `products.rs`, `cublaslt.rs` | rows of prompts times a matrix of the model, and cuBLASLt for more than 1,024 rows of them |
| `layers/shared.rs`, `layers/ahead.rs` | layers whose rows the ranks share; what decode passes read into the cache ahead of time |
| `layers/experts.rs`, `layers/experts/`, `packed.rs` | the experts, and matrices of theirs that are packed for decode passes |
| `experts.rs`, `layers/experts/paged.rs` | a host pool and a separate path through one feed-forward layer for one to three prompt rows. `PagedShort` loads the selected experts synchronously. The pass loop still uses resident experts |
| `engram.rs`, `engram/` | what layers 1 and 14 look up; `engram/store.rs` is a trait for where it comes from, and `engram/disk.rs` reads it from the disks |
| `long.rs`, `long/` | the lower layers of long prompts, whose rows go in two batches; `long/plan.rs` has their sizes |
| `tiles.rs` | matrices that a kernel reads tile by tile, and their products |
| `ring.rs` | what the ranks do together, as a trait |
| `cluster.rs`, `cluster/`, `slab.rs` | the real one: it launches the kernels of `kernels/ring`, and `mover-ring` serves them |
| `cluster/slots.rs` | refuses an operation that would write to a slot which another rank may still read |
| `cards.rs` | the orders that connect the ranks |
| `passes.rs`, `passes/prompt.rs`, `passes/decode.rs` | a pass from its tokens to the next ones, `Warm` and `Sample` |
| `passes/graphs.rs` | the graphs of decode passes |
| `passes/head.rs`, `passes/draft_head.rs` | the head: each rank's best token, and the head's forms for the drafter |
| `passes/states.rs` | the rows that a pass leaves behind for the head and the drafter |
| `passes/moves.rs` | how rows change places when the ranks share them in another way from a layer on |
| `passes/pause.rs` | a chunk of a prompt that stops between two layers |
| `faults.rs` | what kernels find wrong, and whose rows it was |
| `drafter.rs`, `drafter/` | the small model that guesses tokens: each slot's window, its three layers, and its tokens |
| `pictures.rs`, `pictures/encoder.rs` | the image model on rank 0, the rows that all ranks keep of each picture, and where these go in a prompt |
| `cublas.rs` | the part of cuBLAS that multiplies the image model's matrices |
| `driver.rs` | looks at the start whether the GPU's driver has every function that the mover calls |
| `bin/traced.rs` | gives the mover the orders for all phases of `original.cu`, with the stand-ins of `tests/trace` |
| `digests.rs`, `bin/digests.rs` | a mover that also writes digests of the rows after each layer, to find the first one that differs from ds41-fast. `tests/digests/README.md` says how |
| `bin/ringed.rs` | a mover that uses the ring in every way when it gets `Warm`, for `tests/trace/four.py` |
| `bin/slow_memory.rs` | a test: maps slabs while each piece of memory takes its time, and looks at what stays for the next try |

A stand-in for the ring that lacks an operation says so with `missing`, and there the mover ends like after any other
error. Only `bin/traced.rs` goes on without it (`leave_out_what_is_missing`), so that all the rest is in the trace.

## Launching a kernel

From `layers/mixes.rs`:

```rust
let On { kernels, stream, .. } = on;
let program = &kernels.core.mix_and_norm;
program.mix_and_norm(
    stream,
    &*kernels.one(rows, 256, |shape| program.prepare_mix_and_norm(shape))?,
    &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
    &*stream.read(&self.weighed, ..rows * 4)?.of()?,
    &*stream.read(&mix.norm, ..)?.of()?,
    &mut *stream.write(&mut self.input, ..rows * HIDDEN)?.of()?,
    &mut *stream.nothing_mut()?,
    EPSILON,
)?;
```

- `cuda_module` makes `prepare_KERNEL` and `KERNEL` for each kernel with a `launch_contract`. They are safe to call: the
  first checks the block, and the second how the buffers' lengths relate. A kernel without a contract would need
  `unsafe`, and the mover has none for that.
- There is no way round that. The second is called for every launch, also while a graph is recorded, and `kernels.one` only
  keeps what the first gave. A graph runs again with the grid and the arguments that were checked when it was recorded,
  since the mover never changes a node of one. cuBLASLt launches kernels of its own. `tests/trace/launchable.py` looks for
  calls that would launch a kernel without its contract, or change a launch in a graph.
- `kernels.one` and `two` take the blocks in each direction and the threads of a block, and keep what they prepared.
  `one_sharing` is for a kernel whose shared memory is given at the launch.
- `stream.read` and `stream.write` give a part of a buffer to one launch, and `.of()` changes the type of its elements.
  `stream.parts` gives several parts of one buffer. `stream.nothing` is for a pointer that is null in C++.
- Each of them also notes who uses the bytes. If another stream may still be at them and nothing waits for it, the
  launch fails and says which buffer it is. So a forgotten event is an error on every run, and not a race on some.
- The host can't read or write pinned memory while a copy may be at it: `Pinned::values` fails then.
- Weights are `Fixed`: nobody can write them any more, and nothing is noted for them.
- Name buffers, streams and events as ds41-fast does. The names are in the traces.

`unsafe` is only in `device.rs`, `memory.rs`, `pages.rs`, `kinds.rs`, `slab.rs`, `tiles.rs`, `pack.rs`, `pipe.rs`,
`cublaslt.rs`, `cluster/ahead.rs`, the two programs in `bin` and `bin/parts/stage.rs`, and where kernels write to the
ring's memory at the same time (`ring.rs`, `long/bands.rs`). In `sha256.rs` the mover and Engram use ARM instructions on
little-endian AArch64 after checking for SHA2 and NEON. The vector loads and stores take complete groups of 16 bytes.
A port of a phase needs none.

## How a crate of kernels has to look

`docs/kernels.md` has the rules under "The crate". In short:

- `src/lib.rs` instead of `src/main.rs`, without `fn main`. Modules, `cuda_module`s and the structs that kernels take
  are `pub`. The file ends in a `ds41_common::programs!` list, and `Kernels` in `kernels.rs` gets a field for the crate.
- A kernel with `domain = 2` takes `DisjointSlice<T, Grid>`. With `DisjointSlice<T>` it compiles and its PTX is right,
  but nobody can launch it. Nothing with `domain = 3` can be launched, and neither can a kernel that a macro makes
  inside of a `cuda_module`: the macro has to make the whole module, as in `kernels/ring/src/wait.rs`.
  `python3 tests/trace/launchable.py` finds all three.
- A launch that `overlaps` in the trace needs `#[programmatic_dependent_launch]` at the kernel. Eleven kernels are
  launched with and without it, and have to be two, made by one macro. `tests/trace/default_variants.txt` says how each
  kernel is launched.

No two crates may have a kernel of the same name, or the mover can't be linked. `tests/trace/launchable.py` finds that
too. It only reads the source, and doesn't see kernels whose arguments come from a macro. `tests/trace/typed.py` does:
it has the compiler check a launch of every kernel, those that the mover doesn't launch yet too.

## Checking a port without a GPU

`tests/trace` has stand-ins for `libcuda.so.1` that write down each call. `original.cu` runs ds41-fast's `Tp4Runtime`
with them, and `bin/traced.rs` runs the mover: it gives it the orders that an engine would give for the same
phases. `compare.py` compares the two traces line by line, with all arguments. All of this is done as each of the four
ranks: `{rank}` in an argument stands for the rank.

```sh
# In the container of `kernels/core/Cargo.toml`, with the tree of ds41-fast in ORIG.
R="tests/trace/run.sh OUT OBJ rank{rank}.ds41"          # makes the packs too if there are none; the files are sparse
tests/trace/build.sh ORIG OBJ OUT                       # stand-ins and the traced original, 8 minutes the first time
python3 tests/trace/ranks.py $R cpp.{rank}.txt          # ds41-fast, about a minute
(cd mover && cargo oxide build --arch sm_121a)
python3 tests/trace/ranks.py $R rust.{rank}.txt mover/target/release/traced
python3 tests/trace/compare.py cpp.{rank}.txt rust.{rank}.txt    # --phase REGEX for some phases
python3 tests/trace/dropped.py cpp.{rank}.txt           # what no rule compares; two or three minutes for a rank
python3 tests/trace/failures.py failures.{rank}.txt $R OUT mover/target/release/traced
tests/trace/engram/build.sh ORIG ROWS                   # with `libmemory.so`, and what makes tables of the Engram
tests/trace/engram/tables.sh ROWS TABLES
SET="LD_PRELOAD=ROWS/libmemory.so TRACE_MEMINFO=TABLES/meminfo" python3 tests/trace/orders.py orders.{rank}.txt \
    rank{rank}.ds41 $R /dev/null mover/target/release/mover TABLES/engram_hash_meta_1214.bin TABLES
bazel build //tests/stage_run                           # and where bazel can't run in this container, copy it here
python3 tests/trace/ranks.py $R stage.{rank}.txt mover/target/release/traced rank{rank}.ds41 stage.{rank}.txt \
    bazel-bin/tests/stage_run/stage_run RUNS SEED
(cd mover && RUSTC_BOOTSTRAP=1 cargo test --lib)
python3 tests/trace/launchable.py
```

A container may have no `io_uring`, and then the mover refuses its tables. For `orders.py` the stand-in for the disk helps:
`SET="LD_PRELOAD=ROWS/libmemory.so:TABLES/libdisk.so DISK_ROOT=TABLES/ DISK_SEED=0 TRACE_MEMINFO=TABLES/meminfo"`, with whole
paths.

**The packs are made up**, and what the mover does with them says nothing about the real weights if these have other names,
types or shapes. `python3 tests/trace/kinds.py` compares each rank's pack with `checkpoint_kinds.txt`, which has those of all
tensors of the checkpoint, and `kinds.py PACK RANK` does it with a pack that is there, also a real one. The three gates of the
compressor have 512 rows in the checkpoint. The packs above have one row there, unless `TRACE_GATE_WIDTH=512` is set, so compare
with both.

### Sorted memory for the weights

Before the weights are loaded, `kinds.rs` takes nearly all free memory, finds the kind of each page, and puts the pages
behind the weights in that order. [`mover-kinds`](../mover-kinds/README.md) has the rules for that. The stand-ins have
such memory: `tests/trace/pages.hpp` gives each page a kind (`TRACE_PAGES=two`, `one` or `none`) and a time to a launch
of `read_sets`. Both programs get the same pages and the same clock, so they have to ask for the same sets, find the
same kinds and put the same pages at the same places. The noise is like that of ds41-fast's own test, and with it no
memory of two kinds was left unsorted: 510 were tried. With noise that has sharp ends its sorter gave up in 3 of 20
cases. The trace has a digest of the pages that each launch reads, and of those that are behind the weights in the end.
The rules for comparing them are in `tests/trace/same/kinds.py`.

`sorted.py` loads a small pack, lets the first five and the last five calls of each kind fail and some between, and
compares every byte of the weights in the end:

```sh
ONLY_STAND_INS=1 tests/trace/build.sh ORIG OBJ OUT
python3 tests/trace/sorted.py OUT mover/target/release/sorted
```

### Parallel reads for paged experts

With `--features parallel-expert-reads`, the host pool overlaps reads of FP4 matrices for batches of one to six routes.
The routes must be strictly increasing and fit in the pool. A single miss uses three readers and two or more
use six, including the caller. Other batches use the serial reader. Each reader reuses its own aligned buffer.
Overlapping reads of the pack never share a destination.

The pool checks each tensor before admitting it. It admits in expert order, even if a later read finishes first.
A failed read keeps its victim and any earlier successful fills stay cached. Allow room for up to six experts
in transit plus six aligned matrix buffers. Scales use the serial path. The regular resident pass loop is unchanged.

```sh
(cd mover && RUSTC_BOOTSTRAP=1 cargo test --lib --features parallel-expert-reads)
```

### Reading the traces

`default_kernels.txt`, `default_variants.txt` and `default_lines.txt` in `tests/trace` say what ds41-fast does by
default. They are made from the trace, so they are only as right as the stand-ins are. ds41-fast looks at the types of
the weights and at what cuBLASLt offers, and picks other kernels without a word. Two such mistakes were in the lists
before commit 1b5b499: the weights `hc_attn_fn` and `hc_ffn_fn` were bf16 and not f32, and cuBLASLt never had a plan.
Don't use lists from before it. Nobody here has seen the real pack. That these weights are f32 is what
`include/ds41_mhc_split40.cuh:12` and `tests/test_pass15q_prefill_wire_gpu.cu:227` say, and `weights.rs` refuses a pack
with other types.

To port a phase:

1. Look at its lines in the trace of ds41-fast, and at its functions in `tests/trace/default_lines.txt`. That file has
   the lines of `src/runtime` that ran. Port those and leave out the others. The list only knows the phases of
   `original.cu`. If the engine can reach a line in another way by default, add a phase there first. For what the ring
   and the disk do there are only stand-ins, so what follows their errors isn't in the list.
2. If a phase is new, add its orders to `bin/traced.rs`.
3. Write `tests/trace/same/YOURS.py`. `same.launch` says how a launch of the C++ kernel looks here, with each slice as
   its buffer and its length. A launch without such a rule is compared by its buffers only, and `compare.py` says so.
   Take the numbers from our kernel's documentation, and not from what ds41-fast passes: the same number may count
   elements there and groups of 32 here, and a rule that copies a mistake of the mover agrees with it. `rules.py` gives
   each rule the launches of the byte tests in `tests/ptx`, and says which numbers our kernels got other ones for there.
   It runs in the image of `tests/ptx`: `python3 -O tests/trace/rules.py CRATE...`, for the crates of the kernels.
4. Where the port differs on purpose, say it with `same.only`, `same.anywhere`, `same.host` or `same.name`, with a
   reason. If only a part is ported, say so in the reason of a `same.only` that names the lines that are missing. At its
   end `compare.py` says how often each rule let something differ. One that did so more often than its reason explains
   is too wide.
5. A rule may leave no argument out without a word. Where ds41-fast's kernel has an argument that ours doesn't, the
   rule says one of these, each with a reason:

   | In a rule | What it says | What `compare.py` does |
   | :--- | :--- | :--- |
   | `l.built_in(reason, {14: 2, '3.5': 0, '<1>': 'true'})` | our kernel only knows this value: of argument 14, of word 5 in the structure at 3, of template argument 1 | refuses each launch with another one, and names the kernel, the phase and the value |
   | `l.not_read(reason, 4)` | ds41-fast's kernel doesn't read it either in such a launch | nothing |
   | `l.not_compared(reason, 4)` | it counts, and can't be compared | nothing, so there should be few |
   | `l.before = [LINE]` | ours has this line right before the launch | compares it |
   | `same.over(number, 32)` | ours counts in groups of 32 | refuses a number with a rest |
   | `same.place(NAME, pointer)` | a buffer that has no name in ds41-fast | refuses it if it moves |

   `dropped.py cpp.{rank}.txt` finds what a rule forgot. It gives each argument other values, and if the rule neither
   refuses one of them nor makes something else of it, nothing compares that argument. It has to pass, as `compare.py`
   does. For traces over cables both need `--more real`, which adds the rules of the real ring.

`layers/mixes.rs` is the example: its functions, which launch the kernels of `core` and `streams`, and
`tests/trace/same/mixes.py`. They cover all that mixes the streams
in the phase `prefill_100`, and the sums that do so in `decode_1` and `decode_4`, which run in graphs.

A line of a copy from the host ends in a digest of the bytes, so what goes to the GPU is compared too. Of an address
only its place in the buffer counts. The tables here have slices, where those of ds41-fast have addresses. If all slices
of a table are equally long, the digest is that of the addresses, and the length comes after it (`each 92160`). What
kernels compute isn't compared: `tests/ptx` does that for each kernel. The numbers of the slots' pages are in the trace
themselves, and after each phase the GPU has to have the same ones, whichever program sent them when.

Only all four ranks together are a PASS. Where a rank's part begins is 0 as rank 0, so a trace of rank 0 doesn't show a
part that is taken from the wrong place. Until 2026-12-24 only that one was compared, and three errors were hidden: rows
that made entries of the KV cache came from the wrong place, a decode pass read ahead another rank's weights, and the
drafter's ranks sent twelve tokens each, instead of 12, 2, 1 and 1. With RANK set, a check runs as one rank only and
says so. A rule that is only for one rank asks for `same.rank`, and says why.

`zeros.py` looks at the byte tests for the same reason: a number that is 0 as rank 0 only has to be something else in one
of them. It runs in the image of `tests/ptx`: `python3 tests/trace/zeros.py TRACES/r.{rank}.txt`.

`failures.py` lets the first, the middle and the last call of each kind fail. After that the mover may only clean up,
and it has to end with status 1 and a message. If the call was one that sorts the memory for the weights, it may also
say so and go on without. `orders.py` does the same through the pipes, and sends messages that are none.

`failures.py --calls REGEX` only takes the calls whose names match, such as `cuMem`. With `--at REGEX` it only takes the
launches and the memory whose lines in the trace match, and lets the first, the middle and the last one of each kernel
and each sort of buffer fail. That is for what a change is about.

`failures.py` takes hours, so it isn't run for every state. On 24 December 2026 it ran with the mover of 380a6b9a, as
all four ranks: 37 kinds of calls, so 105 cases for each rank and 420 in all, and each was handled. In 17 cases of each
rank the mover ends with status 0, since it only fails to free something, or to ask if it may. `traced` runs alone in
these cases, with the stand-in for the ring. They haven't been run again with what came later: the repair of four
kernels in `kernels/prefill/src/cyclic.rs`, and the check of the ring's slots in `mover/src/cluster`.

The last command compares the mover with `stage`, the engine's own idea of it. `bin/parts/stage.rs` gives random orders
to both. Whatever `stage` takes, the mover has to take. Where only the mover takes an order, it has to be for a reason
that is listed there, and in the comments of `stage`.

The traces have no `Forget`, which asks nothing of CUDA. Only `orders.py` tries it. Nothing here tries `Load` for 8192
rows.

### What each check can't see

No check here sees everything, and a mistake can lie between two of them. One did until 24 December 2026. ds41-fast
launches `rt_cyclic4_unpack_idx_topk_kernel` with at most 96 blocks, and its threads go round until all rows are done.
Ours, `unpack_best`, did two rows in each block and no more, and got the same 96 blocks. So in a prompt all rows after
the 192nd kept what an earlier pass had left there. Three more kernels in `kernels/prefill/src/cyclic.rs` had the same
mistake. Nothing failed:

| Check | What it compares | What it can't see | Why it was silent |
| :--- | :--- | :--- | :--- |
| `compare.py` | each call and launch, with all arguments | what a kernel does with them | 96 blocks in both |
| `tests/ptx` | what two kernels write | how the mover launches them, unless the test says the same | the test gave ours as many blocks as it needed |
| `rules.py`, `zeros.py` | the arguments of both | the number of blocks | it isn't an argument |
| a contract, `launch_contract` | the block's shape and the lengths of the buffers | what it doesn't say | nothing in it named the grid |
| Lean, `verify` | that no index is outside, and no two threads write the same | places that nobody writes, without `writes_all_elems` | that clause was missing |
| `four.py prompt` | that each send has its wait, and all ranks answer | numbers: most kernels don't run | the kernel didn't run |
| `stage` | which orders are taken | what the answers are | but `pack_best` has `writes_all_elems`, so its launch was refused: that is how it was found, with random order 2009 as rank 2 |
| `digests`, on GPUs | the rows of the ranks with each other | a mistake that all ranks make alike | it hadn't run |

Two more were found on 25 December 2026, when four Sparks gave other numbers than ds41-fast for prompts of 640 rows and
more. Both launches were in the traces, and `compare.py` passed them:

- `pack_entries` had a ratio of 2 built in. ds41-fast's kernel has it as an argument, and passes 1 for layer 20. The
  rule took that argument and never looked at it. Now a rule has to say what it leaves out, and `dropped.py` finds what
  it doesn't say.
- `balance_mixes` got 4 parts, as ds41-fast's kernel does. That one reads the number only if the mixes come in parts,
  and ours read an empty slice then. The lines were the same, and meant something else. No trace can show this, only a
  test that gives our kernel what the mover gives it: `tests/ptx/meaning.py` takes the launches of the byte tests through
  the rules, and compares what comes out with the launch of ours in the same test.

The day before, `down` had got the starts of 384 experts, and it takes the end of the last one from the 385th.
ds41-fast passes no lengths, so the rule had the mover's. A launch contract can refuse this, or a run of the kernel with
the slices that the mover gives it, as `bells` does.

And the first pass with drafts stopped the GPUs of all four Sparks with `CUDA_ERROR_MISALIGNED_ADDRESS`. `first_layers_8_early`
fills an array of scales with 16 bytes at once, and had declared it for 4. So did three more kernels beside it. The interpreter of
`tests/ptx` took the arrays in their order, and there this one lay at a multiple of 16 by luck. Now it puts each array at the least
lucky place that its alignment allows, and `widths.py` finds such an array without running anything. `card.py` had stopped at
all four within a second on one Spark, had it been run before.

So a kernel is only right if its test launches it as the mover does. For the four kernels `shares.py` now compares what
four movers really had, see below. In a prompt of 1,500 rows each rank launched `unpack_rows` nine times, and
`pack_best` and `unpack_best` once. All wrote the same as ds41-fast's kernels with as many blocks. `unpack_word_rows`
wasn't launched there: only a long text needs it, whose layer 20 has other rows than the layers after it. The phase
`prefill_36100` launches it twice on each rank, with 2,314 rows of 2,048 words, and with as many of one word. That is
ds41-fast's launch, with the same arguments and 96 blocks, which go round. Without going round they would have done 12
rows of the first kind. No kernel runs in a trace, so what it writes there is only known from `tests/ptx`.

In that phase the prompt has 36,100 tokens, in chunks of 9,000. None before it had a chunk that ends past 32,768 tokens
with so few after it that the ranks don't share their rows. A mover from before the repair stops in it, since the
launcher refuses 96 blocks for `pack_best`'s 578 rows. Recording it takes about 0.1 s of the 30 s for all phases, so it
is in the default trace. All four ranks ask for the same as ds41-fast in it, with the stand-in for the ring and with
the real one, through a switch and over cables.

**Words that a kernel changes and puts back** hid another mistake until the same day. The blocks of a kernel count in
`Waves` how many are done, and the last one sets the counter to 0 again. The output of the attention, for 9 to 48 rows,
counted in the word of the experts' output, `w2_wave_done`. ds41-fast has another one for it, `wob_wave_done`. The same
bytes are left at the end, so `tests/ptx` passed, and nothing else in the table above looks into a kernel. It showed when
`tests/ptx/one_block.py` launched the kernels with a single block, where nobody comes last.

It did no harm. In the recordings of four movers with the real ring, 12,756 launches on each rank counted in that word,
all on the same stream, and before each the sum of the one before had arrived. Side by side, two of them would have
counted each other's blocks. `tests/ptx/touched.py` now compares what both kernels do with each byte while they run, and
in the tests of these kernels the words that they must not use hold numbers.

### With four ranks

`bin/traced.rs` has a stand-in for the ring, and so has the traced original. Three more checks have the real one:

```sh
tests/trace/engram/build.sh ORIG MADE && tests/trace/engram/tables.sh MADE TABLES    # small tables of the Engram
tests/trace/four.sh mover/target/release bazel-bin/tests/cards_run/cards_run FOUR TABLES    # fills the folder FOUR
tests/trace/four.py FOUR start                          # four movers connect through their pipes, and stop
tests/trace/four.py FOUR wrong                          # an order comes twice, or an exchange fails: nothing may go on
tests/trace/four.py FOUR exam                           # they use the ring in every way, and compare each result
tests/trace/four.py FOUR refused                        # what could write to a slot too early must not go out
tests/trace/four.py FOUR prompt 100                     # they run a prompt and one more token, and give the same answers
tests/trace/four.py FOUR digests 48                     # they write digests, and a changed number has to be found
tests/trace/four.py FOUR misfit                         # one says something that doesn't fit: all have to stop
tests/trace/four.py FOUR broken 60 1                    # a call of one fails, or it dies: all have to stop
tests/trace/four.py FOUR early                          # orders that come over the network cards too
tests/trace/four.sh mover/target/release bazel-bin/tests/cards_run/cards_run FOUR TABLES TAG    # for cables too
tests/trace/four.py FOUR exam cables                    # each check above also goes in a ring of cables
tests/trace/four.py FOUR cabling cables                 # a cable is missing or two are swapped: a rank names its card
RING=1 tests/trace/build.sh ORIG OBJ2 OUT2              # the traced original with its own `ClusterMesh`
tests/trace/real.sh OUT2 OBJ2 FOUR/pack mover/target/release/traced OUT2    # all launches of both rings, in all phases
RING=1 SPARKNET=TAG tests/trace/build.sh ORIG OBJ3 OUT3 # the same with the cables of ds41-fast
CABLES=1 tests/trace/real.sh OUT3 OBJ3 FOUR/pack mover/target/release/traced OUT3
REAL="OUT2 OBJ2 FOUR/pack" REAL_CABLES="OUT3 OBJ3 FOUR/pack" PLAIN="OUT OBJ FOUR/pack/rank{rank}.ds41 CPP.{rank}.txt" \
    tests/trace/mutants.py mover FOUR                   # with bugs: a check has to fail
```

TAG is the tree of dgx-spark-networking at v0.8.0. Its library is built from there and runs unchanged, on the
stand-in for libibverbs. ds41-fast uses the same one.

- `four.py` starts four movers. The network cards are the stand-ins of `tests/trace/verbs`, and `tests/cards_run`, which is
  the package `cards` of the engine, decides on each rank what comes next. Its only own part is to carry the words.
- After `start` nothing may be open any more at the network cards: the stand-in for libibverbs counts it.
- In `wrong` each order of the start comes twice, and the second one has to be refused. Then what a rank does beside an exchange
  fails, and the next exchange may not begin.
- In `exam` the ring's kernels really run: `live.cpp` lets the interpreter of `tests/ptx` carry out their PTX. What
  other kernels would put into the ring, `ringed` puts there itself. It has no part for the kernels that also mix the
  streams. Hints to read weights ahead change no number, so `four.py` counts the kernels that got one.
- In `refused` it sends bands in ways that break the rule of the slots. Before anything goes out, all four movers have to
  say which two operations it is about. The unit tests of `cluster/slots.rs` have more such cases.
- In `prompt` only the ring's kernels run that wait or signal, and every operation goes around the ring with its true
  size. The kernels of the experts, of the attention's last product and of the streams don't run, since they are too
  slow for the interpreter. But they send their results themselves: the first two in decode passes, and the experts in
  each layer of a prompt that keeps 4 to 192 rows. In a long prompt that is the last layer but one, which keeps 128.
  `sends.cpp` does that part of them and nothing else. So `prompt` shows that each send has its wait on all ranks, and
  says nothing about the numbers. With `COPIES=1` the ring's other kernels run too, and those of the streams, which
  takes long. With `RAN=FOLDER` each rank keeps a list of the kernels that ran, with times.
- With `SHARES=FOLDER`, `prompt` also runs the four kernels that put rows of all ranks together (`unpack_best` and those
  beside it), as the mover launches them. What the others would have computed are numbers that look like chance, and the
  ring really brings the ones for `unpack_best`. `CPP=/tmp/original tests/trace/shares.py FOLDER` then gives the same to
  ds41-fast's kernels, with as many blocks, and compares every byte.
- With CALLS=FOLDER each mover writes down what it asks SparkNet for. `verbs/run.py V like FOLDER cables` then lets
  ds41-fast do the same operations in the same ring, and compares every write.
- `real.sh` compares what both ask of CUDA for a sum, a gather or a swap: which kernels with how many blocks, in which order
  and with which arguments. No kernel runs there. Then `slots.py` looks in both traces whether a slot of the ring could be
  written to while another rank still reads it: see
  [Who may write into a slot](../mover-ring/README.md#who-may-write-into-a-slot).

`four.py` ran on 23 December. In the exam all 144 exchanges were right. All ten starts with a misfit ended as they
should. So did 64 starts with a failure: in 57 all four movers stopped, and in 7 the failure had a way around it or
never came. On 24 December `start` with the weights passed too, with a switch and with cables, and `real.sh` ended
without a difference. The exam has 164 exchanges now, and all were right in one run with a switch and in one with
cables. Since the mover looks at the slots itself, the exam and `refused` passed again both ways, and all 744 phases of
`MORE=1` ran over cables without a refusal. On 26 December the shorter routes of a ring of cables came. The exam has 172
exchanges with these, all right at a switch and with cables. With `like` ds41-fast then did the same 188 operations in
the same ring: all 7,688 writes were the same.

### With bugs put in

`tests/trace/mutants.py` puts one bug at a time into a crate, builds it, and runs its unit tests and the checks with the
stand-ins until one fails. A bug counts as caught only then.

| Crate | Caught | When |
| :--- | :--- | :--- |
| `mover-disk` | 36 of 36 | 28 December 2026 |
| `mover-ring` | 74 of 75, and the other one changes nothing | 28 December 2026 |
| `mover` | 83 of 85, and the other two change nothing | 28 December 2026 |
| `mover-kinds` | 44 of 44 | 28 December 2026 |
| `mover-sorted`, which is `src/kinds.rs` of `mover` | 16 of 16 | 28 December 2026 |

All of them ran against v0.20.2.
In the earlier runs 28, 29, 32 and 39 got through. The checks `behind`, `after` and `lost` of `verbs/run.py` find the
last three, in this order. 29 was the only one that could make a wrong result.

Number 28 got through all of these. A rank in a ring of cables then waits for the piece of one neighbour, and not both,
before it writes to the opposite rank. That one piece already says that the opposite rank has begun the operation, so its
slot is free, and only the time differs. `mover-ring/tests/phases.rs` finds it, by christomitov: the real thread runs there
with a writer that says when each piece arrives. It finds 29 too.

Bugs 58 to 67 are about the orders that go over the network cards. 67 got through at first: rank 0 then ends once its
last order has gone out to rank 1, and the others may miss it. `wrong` finds it now, since the stand-in for the cards
can hold back what goes to one rank (`RING_LATE`).

Bugs 45 to 75 of `mover-ring` and 68 to 85 of `mover` are about the shorter routes in a ring of cables. The code was
right in all of these places, but six of those in `mover-ring` got through at first:

- 51: if a sum in pairs doesn't come, a rank says that its own GPU was late, though its partner never sent anything. 52:
  such a sum begins while earlier writes are still on the wires. 58: the second half of the last rows is passed on once
  the first one is there. `phases.rs` finds these three now.
- 60: what is passed on in four waves goes over one cable only. 65: a piece of just 128 KiB goes around the ring. 66: a
  sum is passed on that never is. `same` finds these with the real ring of ds41-fast, since it now always has an
  operation for each route, and the largest that doesn't take it.

53 changes nothing: a rank then doesn't note that the last piece of a sum in pairs may still come. After such a sum it
is always there. 70 only shows at a switch, where `real.sh` finds it.

21 of the bugs in `mover` were caught with the code of 17088ea2. That run let 2, 3, 4, 14 and 19 through. 28 and 29 only ran into
the script's limit of 10 minutes, and most likely 27 too, which has no reason in the log: `exam` takes 5 to 6 minutes without any
bug on a busy machine, and `real.sh` 7 to 9. So these eight ran again with the code of a2e05a69 and half an hour for each check:

| Bug | What it does | What found it |
| :--- | :--- | :--- |
| 2 | the ranks don't meet at the end, and the ring isn't closed | `start`: 15 queue pairs and 24 regions of memory are still open |
| 3 | a second order to open the cards is taken | `wrong`: the order comes twice, and all go on |
| 4 | after an error the ring isn't told to stop | `wrong`: "an exchange began after an error" |
| 14 | hints go to another piece of a long sum | `exam`: 49 hints were given, and 34 kernels got one |
| 28 | nobody waits for the stream that goes on reading ahead | `real.sh`: "stream ends a graph without waiting for s_l2_post" |
| 29 | the third part to read ahead is lost | `real.sh`: `decode_4` doesn't launch `wait_for_quarters_and_fetch` as ds41-fast does |
| 19 | leaves out the question whether there are more than 16 rows | nothing. `read_after`, which that way needs, is only called for 17 to 32 |
| 27 | leaves out the question whether what is read ahead begins at a multiple of 16 | nothing. The mover puts each tensor at a multiple of 256, and what it reads there begins at a quarter of a matrix. All 1,480 such launches in the traces begin at a multiple of 16 in their tensor |

30 to 41 are bugs with pictures, in the code that has them. The unit tests find 30 to 33, and `real.sh` the other eight. In
the first run 34, 36 and 37 got through: no check cut a picture between two chunks and looked at which rows came, none had
a rank without memory for a picture, and none compared which quarter of the rows a rank passes on. Now they do.

42 to 57 are bugs with rows that draw again or are weighed, and all 16 were caught on 28 December 2026. The unit tests find 44
to 48, which change what a row draws with, and 53 to 57, which weigh a row wrongly. The comparison with ds41-fast's calls
(`run.sh` and `compare.py`) finds 42, 43 and 49 to 52: a row's state comes from the wrong place, too few words are
copied, too many rows or a row that no pass had are taken, and the question whether the ring still works is left out.

On 28 December 52 got through first. Only the stand-in for the ring notes that question, and `mutants.py` had just the comparison with
the real one, at a switch. 13 of 68 to 85 are found by the comparison over cables, for which it had to be started once more. Now it makes
all three comparisons each time. In that run 1 to 67 had the old checks, and 19, 27, 52 and 68 to 85 the new ones too.

A check that runs into the limit only counts now if it ends in time without the bug right after it. In the runs before, that had
happened to one more bug that counted, 20 in `mover-disk`. It ran again: `same 12 1` never ended, and took 6 s without the bug.

These replace the earlier counts, 62 bugs in `mover-ring` and `mover-disk` that were all caught. Until 15077a07 the script
ended every command after 10 minutes, also the compiler. If that happened to the tests, the bug counted as caught, and if
it happened to the programs, the ones from before were tried. So on a busy machine the clock could decide. Four bugs also
no longer fitted the source.

Of the bugs in the sorted memory, eight got through at first, and the code was right there too. Now some of the invented
tensors share a page in equal parts, some memories read just around the limits of the last check, or have only 20 to 140
pages of one kind, and other programs may take memory in the middle of the sorting (`TRACE_OTHERS`). `sorted.py` also
demands that at least 3 GiB stay free all the time. Two of the eight changed nothing, and others took their places. One of
the two was in a line that nobody needs, in ds41-fast either, and it is gone.

### Sends that no run on a GPU has shown yet

Some kernels put their results into the ring's memory themselves, and then ring for them. If one doesn't ring, all four
ranks end after 5 s or so. The others say that nothing came from the rank at fault. That one says "this rank's own GPU
didn't put its numbers in place in time" if a wave's bell is missing. If `ready` is, then its CPU knows of nothing that
is due, and it says "another rank didn't send in time" like a rank that isn't at fault.

| Kernels | For | What each launch has to leave |
| :--- | :--- | :--- |
| `last_16_waves`, `last_32_waves` | the experts, 33 to 192 rows in prompts (the second from 49 on), and 65 to 192 in decode passes, after `begin_waves`. In every prompt of more than 32 tokens, since the last layer but one keeps up to 128 | all four `wave_ready` of the slot |
| `up_early`, then `down_early_16` or `down_early_32` | the experts, 9 to 32 rows, and up to 64 in decode passes | `up_early` the slot's `order` and its `ready`, and the other the first two `wave_ready` |
| `up_early_8`, then `down_early_8` | the experts, up to 8 rows (prompts from 4 on) | the slot's `order` and its `ready` |
| `few_8_early` | the attention of decode passes, up to 8 rows | the slot's `order` and its `ready` |
| `many_16_early`, `many_32`, `many_48`, `sent_64` | the same for 9 to 192 rows, after `begin_waves` | all four `wave_ready` |
| `project_queries_8_wide_early` to `project_queries_64_wide_early`, `project_queries_32` | the queries and keys of decode passes, up to 8 rows together with `project_share` | the slot's `order` and its `ready` |
| `all_last_layers_8_to_ring_early`, `all_last_layers_16_to_ring_early`, `last_layers_16_to_ring`, `last_layers_32_to_ring` | the drafter's experts, up to 128 rows | the slot's `order` and its `ready` |

`bells` tries them on one GPU. It needs no weights, no ring and no other Spark:

```sh
mover/target/release/bells FOLDER                       # 63 cases. It ends with 0 or 1, after 180 s at the latest
mover/target/release/bells FOLDER decode:9 prompt:33    # only these: passes of 9 and of 33 rows
```

- The mover itself loads a made-up pack from FOLDER and launches its kernels, alone or in whole passes. So the
  arguments are those of a run on four Sparks. FOLDER needs 200 MB, and the GPU 2.2 GB.
- A thread stands for the other three ranks. It waits for each bell for 2 s (`--patience`), and answers as they would.
  A bell that is missing gets a line with its kernels, rows, layer and wave.
- At the bell all numbers have to be there, and they may not change until the memory is used again. So a bell that
  comes too early is seen too, if the thread is faster than the kernel.
- The numbers have to be right. The weights are such that plain sums on the CPU give the same ones. Only keys that
  were turned by their positions are rounded, so there the attention's numbers may be a bit off.
- All that comes in the middle of whole passes is checked for its bells only, if it isn't in the table above.
- [one-spark.md](../docs/one-spark.md#3-do-the-kernels-ring) has a table of all kernels that it covers, says what it
  leaves out, and explains what it prints.

What there is without a GPU:

- `bells` with `tests/trace/live.cpp`, where the interpreter carries out the PTX of all kernels (`TRACE_LIVE='*'`).
  A pass of 64 rows through one layer takes minutes there, so not all 63 cases ran like this. From 512 rows on it can't,
  since kernels read through tensor maps then, and the stand-in's aren't ones that the interpreter reads. On 24 December:

  | Cases | Kernels | Result |
  | :--- | :--- | :--- |
  | `decode` of 1 to 192 rows, `prompt` of 1 to 193 rows | all but `pack_head` and three that check it | all right, with the right numbers in each send |
  | With `--layer 2` or `--layer 20`: `decode` of 4 to 33 rows, `prompt` of 4 to 100 | the same | all right |
  | `whole-decode:1`, `whole-prompt:4`, `draft:1` | the same | right, with the right numbers in 200 of 220 sends. The others were checked for their bells |
  | `prompt:600`, `whole-decode` of 8 to 64 rows, `whole-prompt` of 33 to 1000 rows, `draft` of 2 to 16 slots | those of the ring. `sends.cpp` does the others' part | all bells came, in the right order |
  | `decode:1`, `decode:9`, `prompt:1`, `prompt:33` | all, with `bells` for ARM64 under QEMU | right, 28 sends. It also names a bell that is missing |

- Mistakes in the PTX, one for each run (`TRACE_CHANGE`):

  | Mistake | Runs | What `bells` said |
  | :--- | ---: | :--- |
  | A bell is missing: in each kernel of the table in [one-spark.md](../docs/one-spark.md#what-it-covers) that rings in `decode` and `prompt`, but `project_share` | 22 | the kernel, its rows, and which waves |
  | The same for `send_bf16_512` and `send_bytes_32` in `whole-decode:1` | 2 | that no bell came after the last kernel that it knows |
  | A wave's bell comes after its first part: `many_32`, `last_16_waves`, `last_32_waves` | 3 | the kernel, and that it rang too early |
  | A sum with a wrong sign: `down_early_8` | 1 | the kernel, and that its numbers are wrong |
  | A bell is missing in a way through a kernel that these passes don't take: `down_early_8`, `up_early_8`, `project_queries_8_wide_early`, `sent_64` | 4 | all is right |
  | The bell of `project_share` is missing | 1 | all is right |

  The last one is a gap of the interpreter: `project_share` and `project_queries_8_wide_early` run at the same time, and
  the last one rings for both. The interpreter runs them one after the other. On a GPU either can be the last.
  Another one is the time, which stands still there. So `go_on_fetching` never ends there, and was left out. It fetches
  weights ahead for some nanoseconds in decode passes of 17 to 32 rows, and doesn't ring.
- `tests/ptx/moe.py` compares every byte of the control block with what ds41-fast's kernels leave there.
- `03-last-rings-doorbell` in `tests/litmus` shows that the CPU sees the results once it sees the bell, for the same
  instructions in NVIDIA's memory model.

### Packed and plain weights on one GPU

`both_ways` multiplies the real matrices of a pack with the kernels for packed weights and with those for plain ones, and
compares the bytes. These are the ones for up to 16 rows where ds41-fast takes the plain kernels if a matrix has too many
rare exponents ("Different on purpose"). It needs a pack with real weights, and no ring:

```sh
mover/target/release/both_ways PACK                     # `--rounds 0` leaves out the times
```

- It loads the pack and packs its matrices as the mover does, and launches the kernels with all their blocks, with 1, 8, 9
  and 16 rows that look like chance. It takes the matrices that it finds, so a pack may have only these.
- It says how much shared memory a processor has, and how many blocks of each kernel the driver lets run there at once.
- Then it takes the time of both ways, going from matrix to matrix, so that the weights come from memory as in a pass.
- The last line is `PASS` or `FAIL`.

On the Sparks it passed with the real packs of all four ranks: 51 matrices and 204 products both ways on each, 0 differ.
These are the times of a product with those of rank 2, in us, the middle one of 40 rounds. Those of the other ranks are
the same to within 1 us:

| Matrices | Way | 1 row | 8 rows | 9 rows | 16 rows |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `wq_b` of the index, 8 | plain | 31.0 | 30.8 | 31.1 | 31.1 |
| | packed | 24.7 | 24.7 | 24.7 | 24.7 |
| `w2` of the shared experts, 40 | plain | 15.9 | 18.2 | 20.2 | 21.2 |
| | packed | 16.5 | 16.5 | 15.8 | 15.8 |
| the drafter's `wq_b`, 3 | plain | 43.9 | 43.9 | 44.7 | 44.6 |
| | packed | 39.8 | 39.7 | 39.9 | 39.8 |

### For the Sparks

A Spark has an ARM64 processor, and memory pages of 4 or of 64 KiB, which is up to its kernel. `tools/mover-arm64.sh`
builds the mover for it on an x86-64 computer, without a network. No library of the Sparks is needed for that: the
program names only `libc`, `libm` and `libgcc_s`, and opens `libcuda.so.1`, `libibverbs.so.1` and `libcublasLt.so.13`
when it runs.

```sh
# In the container of `kernels/core/Cargo.toml`. ARM64 is a folder with a toolchain and Ubuntu's files for ARM64.
export ARM64=DIR ORIG=... SPARKNET=...                  # the trees of ds41-fast, and of dgx-spark-networking at v0.8.0
KERNELS=mover/target/release/mover tools/mover-arm64.sh std build library parts check
# With qemu-aarch64, and with qemu-system-aarch64 and a kernel of the Sparks.
tests/trace/run.sh DIR/lib OBJ rank0.ds41 arm64.txt $(tests/trace/arm64.sh DIR program traced)
tests/trace/arm64.sh DIR rings X86 mixed 14 1 cables     # X86 is what tests/trace/verbs/build.sh makes
tests/trace/arm64.sh DIR four CARDS_RUN PACKS TABLES prompt 48
tests/trace/arm64.sh DIR machine 1019-nvidia-64k 'for test in parts/*-test; do $test; done'
```

`check` compares the kernels in both programs, and they have to be the same text. The trace has to be the same as that
of the x86-64 program too, line by line. Only the order of what the driver frees in the end may differ. QEMU runs on an
x86-64 processor, which keeps more order between two threads than ARM64 does. So no run here shows a missing `Acquire`
or `Release`. For these there are only the comments at each atomic, and the runs on a Spark.

In `four` the movers and the ring's threads are ARM64 code, and what stands for the GPU isn't: QEMU gives the kernels to
the interpreter of `tests/ptx` outside of the emulation, see `tests/trace/outside.hpp`. That takes as long as on x86-64.
Only loading is slower, and takes a few minutes. In the emulated computer everything is emulated.

In the emulated computer with pages of 64 KiB, one of the first six rings of `verbs/run.py` ended with "an exchange took
too long": it took more than 5 s. The same six went well twice after that. The cause isn't known. The emulation is slow,
but nobody has shown that this was it. If it comes again, keep the times of all four ranks.

## The pipes

Orders come in through the standard input, and answers go out through the standard output. Whatever a library prints
goes to the standard error. A message is two words, its kind and how many words follow, and then these. All words are
`u32`, the low byte first. There may be 2^24 of them.

The mover answers each order before it reads the next one. An order that isn't exactly what `orders.rs` writes is
refused. After any error the mover answers `Failed` and ends with status 1. If the engine goes away, it ends too.

In the tables, `x*` is a list: how many there are, and then each. A text is its length in bytes, and then the bytes,
filled up with zeros to whole words. A 64-bit number is its low word and its high word. "None" is `0xffffffff`. `sample`
stands for `seed (2 words), temperature (bits of a float)`.

| Kind | Order | Words | Answer |
|---|---|---|---|
| 1 | `Load`, the first one | rank, rows (8192 or 16384), pages, pages of a slab, checksums (0 or 1), text: the pack | Done |
| 2 | `Map` | slab*, in order | Done, or Full |
| 3 | `Unmap` | slab*, in order | Done |
| 4 | `Warm` | | Done |
| 5 | `Run` | as for many rows (0 or 1), (length of the prompt or 0, sample)*, word* | Tokens |
| 6 | `Draft` | how many, (slot, last token, its position, depth, sample)* | Drafts |
| 7 | `Cut` | (slot, new length, rows of the last pass that stay)* | Done |
| 8 | `Branch` | slot, base, (slot of the branch, drafts before it, length)* | Done |
| 9 | `Join` | slot, slot of the winner or none, how many of its tokens stay | Done |
| 10 | `Keep` | slot, length, number of the checkpoint | Done |
| 11 | `Restore` | slot, length, number | Done |
| 12 | `Forget` | number* | Done |
| 13 | `Reset` | slot* | Done |
| 14 | `Replay` | slot, first position to run again, tokens whose pages are there | Done |
| 15 | `Sample` | (slot, position, sample)* | Tokens |
| 16 | `Ahead` | slot, first position, token* | Done |
| 17 | `Stop`, the last one | | Done |
| 32 | `Experts`, to which only rank 0 knows the answer | | Experts |
| 33 | `Open` | index of the address, text*2: the network cards of both rails | Opened |
| 34 | `Connect` | what each of the four ranks answered to `Open` | Connected |
| 35 | `Start` | whether messages can go between all ranks (0 or 1), the CPU of the mover's thread, or none | Started |
| 36 | `OpenCables`, in place of `Open` if cables connect the ranks in a ring | text: the path of the map of the cables, 1 to 4095 bytes | OpenedCables |
| 48 | `RunScored` | as for `Run` | Scored |
| 50 | `Redraw`: rows of the last pass, or the last ones of slots, draw again with masks | (row or none, slot, position, sample)*, and for all of these 4,040 words each* | Tokens |
| 51 | `Weigh`: what the logits of such rows say to a filter | (row or none, slot, position, sample, the token that it gave or none, top_p, top_k, min_p)*, and 4,040 words for each or nothing* | Weighed |
| 56 | `Follow`, after a `Draft` for one slot | how many guesses of it stay before, the token after these, how many more (1 or 2) | Drafts |
| 57 | `Row`: two orders or more, one after the other | (kind, word*)* | that to the last one |

| Kind | Answer | Words |
|---|---|---|
| 1 | `Done` | |
| 2 | `Full`: no memory for these slabs, and nothing has changed | |
| 3 | `Tokens` | token*, or none where a row had numbers that aren't any |
| 4 | `Drafts` | token or none*, how sure*, chance*, (token or none, chance)* for others, the same for those after the second |
| 5 | `Failed`, the last one | text |
| 32 | `Experts` | word*: twelve for each row |
| 33 | `Opened` | the 105 words of an offer, see below |
| 34 | `Connected` | for each rank, whether messages can go to and from it (0 or 1; 0 for this rank itself) |
| 35 | `Started`: this rank has heard from all others over the ring | |
| 36 | `OpenedCables` | the 207 words of an offer with cables, see below |
| 48 | `Scored` | for each row, token or none, then score (2 words) |
| 51 | `Weighed`, to which only rank 0 knows the answer | for each row (which of these there are: 1 a fault, 2 what is ahead of its token, 4 the best token; the sum of all that `top_k` and `min_p` leave, what is ahead of its token, the best token that is kept, what is ahead of it, and of the first one that isn't kept)*. The sums have 2 words each |

The last list of `Run` is the message of `share/src/lib.rt` as it is: rank 0 writes it for all ranks, and each engine
passes it on. It has the rows, the tokens and the pages.

`RunScored` runs the same pass once. Its answer keeps the binary64 score of each winner after reduction,
even when there is no token. A token is present exactly when the score is above −1e299 and below 1e300.
There is no list length before the rows. The message length in words is three times their number, at most 576.
A decode pass gives one row per physical row, including replay and drafts. A prompt end gives one per part.
A pass that stops between layers or chooses nothing gives an empty `Scored`. The caller checks the row count against
the pass before using any winner.

The driver still gives `Run`. Only use `RunScored` when all ranks and movers know kind 48. An older mover stops
on an unknown order. A low score alone cannot tell the engine that a grammar had no choice.

Orders and answers from 32 on came later than the others. These numbers are given out, for both alike:

| Kinds | For |
|---|---|
| 32 | `Experts` |
| 33 to 39 | the ring's set-up |
| 40 to 47 | images |
| 48 to 55 | which tokens may come. 49 was `Mask` |
| 56, 58 to 63 | the drafter |
| 57 | orders in a row |

In a `Row` all orders but the last are such that are only ever answered with `Done`, on all ranks alike: 7 to 14, 16, 41
and 42. The last one is one of these too, or 5, 6, 15, 32, 48, 50, 51 or 56. So a slot that goes back to a length does so in the
message of the next drafts or the next pass, and the engine waits once instead of twice. The mover carries them out one after
the other, and stops at the first that fails. A row is never in a row.

`Experts` asks which experts the rows of the last `Run` got. The planner of branches for a single stream goes by that.
The order has no words. It comes after a decode pass of up to 64 rows and before the next `Run`. At any other time it is
an error, which ends the mover. All ranks get it, as `crew` gives each order to all, but only rank 0 reads the experts
from the GPU, as ds41-fast does. The others answer for as many rows with 65535 everywhere, and nobody uses that. The
answer is a list, so its first word is how many follow: twelve for each row of that pass. The rows are in the order in
which the pass had them: all of its first part, then all of its second one, and so on. A row's twelve words are three
for layer 8, three for layer 16, three for layer 24 and three for layer 36. Each word has two numbers of experts, the
first one in the low half. The six of a layer are in the order of their numbers, and 65535 stands for none, if the row
had numbers that aren't any.

`Open`, `Connect` and `Start` come in this order after `Load`, and before anything that needs the other ranks. The package
`cards` of the engine makes them (`docs/engine.md`, "How the ranks connect"), and `cards.rs` reads them. An offer has:

| Words | What |
|---|---|
| 1 | the rank |
| 5 × 2 | checksum of the slab's layout, bytes of the slab, from how many bytes on both rails are used, up to how many something goes in one phase, the most bytes of a piece |
| 2 | where the slab starts |
| 2 × 4 | the address (GID) of each rail's card, its bytes in their order |
| 4 × 21 | for each rank, how it reaches this one: for each rail a queue pair, its first number, a key and an address for the bells, a queue pair and its first number for the slab, and the slab's key; then a queue pair, its first number, a key and an address (2) for messages, zeros if there are none. For the rank itself all are zeros |

With cables, `Connect` has 828 words: what the four ranks answered to `OpenCables`. The first 13 words of such an offer and
the two addresses are as above, 21 in all. Then come 272 bytes that SparkNet's library says about the way over the cables,
`roce_mesh_blob_t`, and 472 bytes about its messages between CPUs, `roce_blob_t`. The library passes data on through the
ranks in between, so that the kernels and all that uses the ring don't know which of the two it is. See
[mover-ring](../mover-ring/README.md).

After `Start` the ring's thread runs (`mover-ring`). If anything goes wrong there, the kernels that wait give up, the next
call of the ring fails with the reason, and the mover answers `Failed`. `Stop` waits for the GPU, lets all bytes arrive that
others wait for, and closes the queue pairs once all ranks are that far. So all ranks have to get it.

Rules for the engine that follow from this:

- It chooses slots, pages and slabs. It maps a slab on all ranks or on none: if one says `Full`, the others unmap it.
- The tables of a slot are always those of its last pass, on both sides. `Reset` doesn't clear them, and neither does
  `Cut`: a row only reads pages before its own position.
- What several ranks have to agree on is asked by the engine. The mover only checks the ring's health.
- After each pass with drafts comes a `Cut` for every slot that had some, or a `Join` for the one with branches. A slot
  whose drafts are open can't run again, start over or be kept.
- A slot with branches is in the next pass, and so are these. `Branch` has where the slot is now. The first branch has
  up to three tokens, and the others one. While they run, the tables of the slot itself have to reach as far as the
  longest branch, since what the winner writes past its own page goes there.
- A `Join` without a winner needs a `Cut` of the slot after it. A slot that takes part in branches can't start over
  before the `Join`.
- `Replay` is for a slot that has just started over. The rows from the first position to the last page that is there run
  again, and write no entries: other slots may read these pages.
- The mover copies pages only when a pass says so, before it. So the pages that a branch shares with its slot and will
  write into are in the copies of the pass that the branch runs in.
- What a row looks up in the Engram depends on its token and the three before it, back to the last image. The mover
  remembers the last 16 tokens of each slot, also in checkpoints. It doesn't know those before the first position of a
  `Replay`, nor any after a `Cut` that takes back 14 tokens or more. Then an `Ahead` has to come before the next pass,
  with at least the three tokens before it. Without them the mover refuses the pass. The tokens of an `Ahead` that have
  run already are only there for this, and have to be the ones that the slot has.
- `Ahead` with tokens that haven't run lets the store read their rows from the disk. A row whose earlier tokens aren't
  known isn't read ahead.

## The Engram's store

`Store` in `engram/store.rs` is all that the mover asks of it. A row of 6144 numbers in bf16 is found by a `Four`: its
token and the three before it, the nearest first, with 2 where there is none. The ranks have parts of the rows, so all
of them make the same calls in the same order.

- `keep(later)` comes once, when all else has its memory. The store may fill what is left with rows that it has read, but
  for `later` MiB. The mover asks for as much as the slabs still lack, and for 4 GiB at most.
- `agree()` comes with the order `Warm`, before the first pass. The ranks compare their tables.
- `ahead(fours)` says that rows are needed soon, in both layers. A decode pass calls it before layer 0, and so does the
  order `Ahead`. It returns at once.
- `begin(fours, first, beside)` starts a prompt's pass, before its tokens are embedded. A long prompt runs in two
  halves, and `first` is the length of the first one. `beside` allows the store to use the links between the hosts by
  itself until the rows are fetched.
- `fetch(on, layer, fours, to)` waits for the rows and has the stream of `on` write them to the GPU. Prompts fetch blocks
  of up to 2304 rows, first all of layer 1 and then all of layer 14. If each rank works on a quarter of the rows, it uses
  only its own blocks, and yet all ranks fetch all. For a decode pass of up to 16 rows, `on` has another stream
  for layer 14, which waits until the main one has written layer 1's rows. So the store may use the same memory for
  both.
- `end()` comes after the prompt's pass.

A prompt's pass may stop between two layers, and decode passes run then: their `ahead` and `fetch` come between `begin`
and `end`. An error of the store ends the mover, since the other ranks go on without knowing. ds41-fast also lets the
store say that it has no rows, and leaves the Engram out then. Here a rank without a store can't run.

`Disk` in `engram/disk.rs` is that store. The crate [mover-engram](../mover-engram) brings the rows, as bytes, into
memory that the GPU can copy from. `Disk` has that memory, copies the rows to the GPU, and starts the kernel that makes
numbers of them. The ring lends it the links between the hosts (`Links`), since the ranks exchange rows over the same
ones. `bin/engram_disk.rs` runs it with the stand-ins for the driver and the network:
[mover-engram](../mover-engram/README.md#how-it-was-checked) says how. With the tables of the real model it ran on [four Sparks](../README.md#on-four-sparks).

The process gets the paths: `mover HASH FOLDER`. HASH is the file `engram_hash_meta_1214.bin`, and FOLDER has
`engram_L1_rank{R}.bin` and `engram_L14_rank{R}.bin` of its rank. If they are missing or don't fit, the answer to `Load`
is `Failed` and says why. It doesn't read the weights first if a path is missing, isn't absolute or leads nowhere, or if
there are more than two. At `Warm` all ranks compare their tables (`agree`).
[mover-engram](../mover-engram/README.md#what-stops-the-start) has the list, and how much memory it takes.

**The mover fills nearly all free memory with rows.** ds41-fast does so too: up to 24 GiB, as long as 9 GiB stay free. So
a test on a computer that others use needs `tests/trace/memory.cpp`, which tells the mover of less free memory.

In `bin/traced.rs` the ring's stand-in is the store too, with the lines of `hooks.hpp`.

## Layers and experts

`Layers::run` runs one layer. The plan says in which form, and each has its own order of kernels:

| Form | Rows | The mixes | The experts |
|---|---|---|---|
| `Few` | decode passes, up to 192 | `Layers::run_few`: found on the stream `mhc`, and applied by the kernel that waits for the sums | `experts/few.rs` |
| `Many` | prompts with fewer than 640 rows, and the last layers of the others | `Rows::start`, `go_on` and `balance`, or the `_wide` ones from 129 rows on, or if only some rows go on | `experts.rs` |
| `Blocks` | prompts from 640 rows on; each rank has a quarter | `Layers::run_shared`, with the kernels of `long/mixes.rs` | `experts/shared.rs` |
| `Fourths` | layers 20 to 36 of a prompt that is alone; each rank has every fourth row | the same | the same |
| `Two` | the lower layers from 7,168 rows on | `long.rs` | `long/experts.rs` |

- Between two layers `Rows::projected` or `Halves::goes_on` say what is done already for the next one. A graph of a
  decode pass ends with `Rows::sum`, and the next one begins with `start_few`.
- The kernels of the second step for up to 192 rows put their sums right into the ring's memory. `Sent` says how, and
  the ring's part for it is `sum_and_mix`, or `sum_two_waves` and `sum_waves`. The stream waits for the mixes before
  `sum_and_mix`, whose first kernel waits for the other ranks' parts.
- With up to 64 rows in decode passes, and 4 to 32 in prompts, both steps of the experts run at the same time
  (`Few::both`). The first kernel of ds41-fast tells the second one itself that it may start: it signals the event
  `ev_w1w3_pdl` in the middle. `cuda-core` has no such launch. Here the stream records the event after the first
  kernel, and the second one waits longer.
- Up to eight rows of a decode pass, attention finds its mixes itself, and has to record `Rows::mixed[0]` when they are
  there. For more rows `Layers::run_few` calls `share_beside` before attention.
- For rows that the ranks share, attention writes this rank's rows to `Rows::attended`, from its start on, as the
  experts do in `Rows::made`. `layers::shared::places` says where everything else is.
- `Packed::new` packs the shared experts' last matrix when the weights are loaded, and a kernel compares it with the
  original. ds41-fast goes on with the plain matrix if packing saves less than 4%, if memory is short, or after any
  error. The sums of such a rank would come from another kernel, so here each of these ends the mover.

## Attention

A row reads the last 128 tokens of its slot, and in most layers up to 512 compressed entries of older ones. Each file in
`layers/attention/` has a part of it:

| File | What |
|---|---|
| `whole.rs` | rows that every rank has (`Many`): each does a quarter of the heads, and the ring adds up their outputs |
| `few.rs` | decode passes (`Few`). Every rank has these rows too, but makes only a quarter of what their queries and keys come from |
| `shared.rs` | rows that the ranks share (`Blocks`, `Fourths`). Below layer 20, and in fourths, a rank does all heads of its rows. From layer 20 on blocks go another way: each does a quarter of the heads of all rows, and then they swap the outputs |
| `entries.rs` | how layers 2, 8, 14 and 20 make entries, and put them on the pages of their slots |
| `index.rs`, `search.rs` | the 512 entries that each row reads in these layers, and in the ones after them up to the next one of these |
| `bounds.rs` | what is known of whole pages, so that a search among many entries can leave some out |
| `back.rs` | the first of the two products after the heads |

- `Attention::found` has the entries that the last search found. A prompt that stops between two layers keeps those of
  its rows in `Paused` (`passes/pause.rs`), since the passes in between find others.
- All searches find the same entries, so which one runs is only about speed. The rows say it, and how many entries the
  slot has.
- `Slots::send` tells `Certified` in `bounds.rs` where a pass starts to write in a slot. What was known of the slot's
  pages from there on doesn't hold any more, and the next search that uses bounds finds it anew.
- In a decode pass the kernels that make a rank's part of something put it right into the ring's memory, and the last
  block of the last of them sends it. For up to 48 rows the matrix of the way back is packed (`packed.rs`), and for more
  it is as it was.
- The launches of a decode pass are in graphs, so they are chosen by `Alike` and by the layer, and by nothing else. How
  many entries the searches of a few rows look at comes from the pass's own numbers in `Rows`.
- `products.rs` has the kernels of prompts for up to 1,024 rows, by their number. For more cuBLASLt has the way, and
  its scales of the matrices are in tiles, which a kernel puts in order at the start.

## Long prompts

From 7,168 rows on the layers below 20 take the rows of a prompt in two batches (`Form::Two`). While the bytes of one
are on their way to the other ranks, the GPU works on the other one. `Layers::run_two` in `long.rs` is the order of it,
and each step of a batch is a function in `long/`:

| Function | File | What |
|---|---|---|
| `split`, `start`, `go_on` | `long/mixes.rs` | the input of a layer; `go_on` also puts what both halves of the layer before made into the streams |
| `keys` | `long/attention.rs` | the own keys, and on the second stream the last 128 of each rank |
| `attend` | `long/attention.rs` | the queries, the compressed entries, all heads, and the way back to a row |
| `halfway`, `pick` | `long/mixes.rs`, `long/experts.rs` | the input of the experts, which experts a row goes to, and the packets with both to all ranks |
| `up` | `long/experts.rs` | sorts the pairs of rows and experts of both batches, and multiplies with the first two matrices |
| `down` | `long/bands.rs` | the last matrix, some columns at a time; each band goes to the rank that has the row |
| `end` | `long/mixes.rs` | after the last of these layers, the streams get what is still open |

- Up to 8,192 rows both batches go through `down` in the same launches, and from there on one after the other.
- `up` has three kernels: up to 11,999 rows, up to 14,335, and one with a block for each processor for more. The third
  needs the scales of the experts in codes. A pack without them is refused at the start if passes can be that long, where
  ds41-fast takes another kernel without a word.
- The last sums of a layer are still on their way when the next one starts. Between two layers `Long::is_open` says so.
  If a prompt stops there, `passes/pause.rs` keeps the rows that they belong to.
- A pass with images can't go in two batches. `plan::in_one_batch` gives its layers another form.
- `Experts::pairs` has the buffers of the sorted pairs. Prompts in one batch use the same ones.
- The functions of `long/mixes.rs` take `Places`, and those of `long/bands.rs` take `Bands`, so rows in one batch use
  them too.
- The source layers 2, 8 and 14 make compressed entries of a batch and search among all of the slot, before the heads
  run, with the functions that other prompts use too (`layers/attention/`).

## What is settled

A switch of ds41-fast that is off by default isn't ported, and one that is on is the code. The settings are those of
`scripts/cluster_4x_start.sh`: four ranks, 64 slots, 20,971,520 tokens of compressed entries, up to 16384 rows in a
pass.

- **On, and now the only way:** `BATCH_INVARIANT_EXACT`, `KV_VMM`, `KV_PACKED_ONLY`, `CUDA_GRAPH`, `TC_DECODE_GEMV`,
  `DECODE_FUSED`, `DECODE_MOE_OPT`, `DECODE_DIRECT_MR`, `DECODE_M32_FAST`, `DECODE_M64_FAST`, `DECODE_M192_FAST`,
  `LONGCTX_OPT`, `LONGCTX_SHARED_IDX`, `LONGCTX_CERT_PRUNE`, `CSA2_SHARED_BIGM`, `ENGRAM_GATE_FAST`, `WIDE_SH`, `L2PF`,
  `L2PF_WINDOWS` (31), `L2PF_W1_WQB_TAIL`, `RING_WAIT_L2PF`, `EARLY_WORK` (31), `ATTN_FUSE_RING_COMMIT`,
  `KV_WRITE_SIDE_STREAM`, `MHC_SIDE_STREAM`, `MHC_SHARDED`, `MHC_BEHIND_AR`, `PDL_FUSED_EPILOGUE`,
  `C1_MOE_PDL_REDASYNC`, `LPT_WORMHOLE`, `WORMHOLE_ROCE`, `Z2B_MXFP8` with all its parts, `LMHEAD_G16`, `LMHEAD_PDL`,
  `GRAPH_RING_ARGMAX`, `CERT_P17C`, `CERT_INT8_IN_BINV`, `L39_PREFILL_TAIL_TRIM`, `PREFILL_ATTN_OPT`,
  `PREFILL_SUPERBATCH`, `PREFILL_MHC_P13E`, `PREFILL_W2_P13E`, `PREFILL_MHC_SKIP_H4B`, `PREFILL_MHC_DIRECT_MOE_AG`,
  `PREFILL_MOE_HYBRID_W1W3`, `PREFILL_HYBRID_16K_W1W3`, `PREFILL_W1W3_PIPE_SINGLE`, `PREFILL_SWA_BOUNDARY_AG`,
  `FORCE_PREFILL_FAST`, `SP_WO_A2A`, `PP_FUSE_P43B`, `PF_SCRATCH`, `DSPARK_WIN_KV`, `DSPARK_INT8_HEAD`,
  `DSPARK_MTP2_DEMAND_PRUNE`, `DSPARK_GRAPH`, `DSPARK_RING_GRAPH`, `DSPARK_BODY_OPT`, `DEFER_DSPARK_SEED`,
  `BV_GPU_MERGE`. All have `DS41_` in front.
- **Off, and not ported:** `DSPARK_INT4_HEAD`, `DSPARK_SVD_HEAD`, `DSPARK_HEAD_G16`, `CERT_SPLIT_*`, `CERT_HI4_LOW_M`,
  `PB_CERT_BV`, `GATE_SEP`, `ATTN_SERIAL3_M16`, `RING_WAIT_L2PF_SKIP_WHEN_MHC_DEFERRED`, `PREFILL_W2_L2PIN`,
  `W2_L2_BUDGET_MIB`, `PREFILL_W1W3_M96`, `PREFILL_W1W3_P16A`, `PREFILL_DISCARD_L2`, `PREFILL_PAIRED_32K_W1W3`,
  `W2_ZIPF_INTERLEAVE`, `W2_DIRECT_MR_CDFP16`, `CDFP16_RS`, `WORMHOLE_LOW_M`, `GRAPH_NODE_PRIO`, `DECODE_BLOCKING_SYNC`,
  `SYNC_OVERLAP_AUTOSEED`, `SYNC_ASYNC_CKPT`, `C1_GPU_PIPELINE`, `ENGRAM_STALL_LOG`, `SAM_SOFT_PRIOR`, `OCO_*`,
  `PROPOSAL_CALIBRATE`, `L20_CKPT`, `EAGLE3`, `GLP`, `NVME_KV`, and images by RDMA. The fast weights of the drafter
  (`HFD`) are on, but ds41-fast turns them off itself for 64 slots.
- **For the ring:** on are `RING_DIRECT`, `RING_ZERO_COPY`, `AR_BF16_AG`, `AR_DECODE_RSAG`, `AR_RSBAL`, `SP_PREFILL`,
  `SP_W2_OVERLAP`, `RING_PREFILL_RS`, `RING_PREFILL_AG`, `RING_DECODE_AG` and `RDMA_CTRL`. Their limits are the defaults:
  sums of up to 1024 rows, a sum in quarters from 16,384 numbers on, both rails from 24,576 bytes on, one phase up to
  524,288 bytes, pieces of 12 MiB, or of 9 MiB for each rank in a swap, and 8 blocks on the streams beside the main one.
  `AR_RABENSEIFNER` only matters without the ring. `VISION_ROCE_BCAST` is off, and not ported. `SPARKNET_MAP` is off too, but
  it is ported: `OpenCables`.
- **An argument of `Open` and `Start`:** `VERBS` and `PIN_CPU`. The CPUs of the ring's threads follow from the latter, as in
  ds41-fast without `RING_PIN_CPU`.
- **An argument of `Load`:** the checksums of the pack, the most rows of a pass, the pages, and the pages of a slab.

In the trace of the default launch these have no part either: `forward_tokens_paired_32k` (`28b`, 1,000 lines) and
`verify_dspark_block_distributed` (`33`, 1,570 lines). cuBLASLt and `forward_prefill_pingpong_range` do. Prompts take
the latter from 7,168 rows on.

## When it refuses to start

ds41-fast often goes on with other kernels when something is missing at the start: memory, a kernel's setting, a way of
cuBLASLt. Some of these change the numbers, others only the speed. Mostly nobody hears of it, and the ranks compare only
a part of what they chose. The mover has one way, and ends with a message if that isn't there. What a package still has
to do for it has the package's number:

- **Memory.** Whatever can't be allocated is an error, also the forms of weights that only save time: the drafter's of
  the head (`passes/draft_head.rs`), its packed matrices and its small head (`drafter/`), those of `wo_b`, `wq_b` and
  `wo_a` (1), and the buffers of long prompts (5). ds41-fast also chooses by free memory how a long prompt runs, and
  does so anew for each prompt. Here the engine's work alone decides it (`layers/plan.rs`).
- **Weights** of another type or shape than the one that the kernels are for (`Pack::tensor`). The message has both.
- **Scales of the experts that aren't coded** (5), if passes may have 14,336 rows or more. ds41-fast takes a slower kernel
  then, and doesn't say so.
- **The drafter's packed matrices** (4). A `wo_a` with more than 1600 words of extra exponents in a row of tiles has no
  kernel for few rows, and `Packs::new` refuses it. The real ones have up to 1312. ds41-fast takes another kernel then,
  on this rank alone. It also goes on without packing if memory is short or a matrix hardly gets smaller, and doesn't
  say so. Here that is an error too.
- **cuBLASLt** (1): each shape that prompts use is asked for at the start. If there is no way that doesn't split K for
  one of them, the mover refuses to start. What it chose goes into `own` in `passes::warm`, so that ranks with
  different ways refuse too. ds41-fast takes a kernel of its own then. Its ranks compare whether they have cuBLASLt,
  and which version, but not that.
- **Graphs.** A graph that can't be captured is an error. In ds41-fast this rank then launches the kernels one by one,
  and after two such errors never tries again.
- **All ranks** compare what they were loaded with in `Warm`, and vote. No rank answers `Done` before all are ready.

## Different on purpose

- One block has what a pass knows of its rows, also for more than 192 of them, and the windows of these come from pinned
  memory. ds41-fast has a buffer for each kind, and a vector.
- All new entries of the page tables are sent before the pass. ds41-fast sends those of a layer when it comes to it.
- Up to 16 rows are multiplied with packed weights, whatever the matrix. In ds41-fast the kernels for it have room for
  640 words of extra exponents in a row of tiles, or for 320 in the `w2` of the shared experts. If a matrix has more, it
  takes a kernel for plain weights, which reads more, and nobody hears of it. With the real weights that is so for the
  `wq_b` of the index in all eight layers, for five to seven of the 40 `w2`, which are others on each rank, and for two
  or three of the drafter's `wq_b`. Here the room goes up to 1288 and 584 words. No matrix can have more: a row of tiles
  has 8 x 1280 exponents, or 8 x 576, a word has eight of them, and the kernel wants eight words more. The results have
  the same bytes, also with the real matrices that have the most words (`as from plain weights` in `tests/ptx/moe.py`),
  and on the Sparks with all of them (`both_ways`).
- From 640 rows on, the experts of most rows come through the ring. After a fault of it there may be old bytes instead,
  and six experts that no row can have. Such a row gets the first six and weights of zero, and its number goes into
  `h_broken_row`. So the pass ends, and then the mover does, with the ring's reason or with that row. In ds41-fast the
  GPU would wait for a missing part for good (39 in [the list](../docs/ds41-fast-bugs.md)).
- Checkpoints are in pinned memory, which is used again.
- `Slots` counts the tokens of each slot itself, from the passes, and refuses what doesn't fit.
- A slot gets its branches before the pass keeps what its drafts write over. ds41-fast does it the other way round.
- `Cut` and `Join` also take the state after the last row that stays. In ds41-fast the engine calls that apart.
- While a slot runs a part again, its table on the GPU has no pages there. ds41-fast fills a buffer with -1 and copies
  it, and here it is a fill.
- Page tables aren't cleared when a slot starts over.
- A row that looks up something without knowing the tokens before it is an error. ds41-fast takes missing tokens for it.
- Rows of a prompt that look up the same are found by that alone. ds41-fast leaves out the first three rows of a chunk
  and of a half, whose earlier tokens are in another one. The same rows may be multiplied fewer times, with the same
  result. The lists for it are in pinned memory, and are made once for both layers.
- Buffers for `-1` are filled once, and not first with zeros.
- The keys of a batch have no room for queries. ds41-fast gathers these too if a switch says so.
- Buffers aren't freed at the end. The process ends, and the driver takes them.
- The ring has one kind of memory, `cuMemCreate` on the host's node. If that fails the mover ends. ds41-fast tries
  `cudaHostAlloc` then, and after that goes on without a ring. A sum of more than 1024 rows is refused, which ds41-fast
  sends through the hosts.
- What a stream reads ahead after a wait has a place of its own for each wait. ds41-fast has one for all, which the next
  wait may write while the stream still reads it. There is a place for each layer of a pass, and a wait that finds none
  gets no hints after it. The main stream never waits for hints but where ds41-fast does, at the end of a graph.
- How a prompt runs follows from the work alone, which is the same on all ranks. So they don't ask each other for it
  before each prompt.
- When a prompt drops so many rows that each rank has all of them from then on, they are gathered with copies and the
  gather that all other moves use. ds41-fast has two kernels for that case, `rt_sp_ced_pack_h4_ranges_kernel` and
  `rt_sp_ced_unpack_h4_ranges_kernel`. None of the traced phases comes to that, but a chunk of 1000 rows does, if 2000
  tokens come after it.
- When the whole text of a slot is there already, `Sample` copies the state behind its last token to its row. ds41-fast has a
  kernel for that, `rt_gather_slots_last_hidden_h4_kernel`.
- Rows of the last pass that the drafter's windows still lack are put side by side by one kernel, and coded by another,
  before the draft's graph. In ds41-fast one kernel does both at the beginning of that graph,
  `rt_act_quant_mxfp8_bf16_kernel<true>` in `seed_dspark_window_prologue_graphed`. No recorded phase has such a draft.
- With a row at token 16,384 or later, the search of a decode pass has 96 blocks. ds41-fast takes 48 if the pass that
  recorded the graph had fewer than 16,384 entries in that source, and keeps them when the text grows. That only changes
  how many pages a block has. The usual traces have no text of such a length in a decode pass.
- A prompt with fewer than 640 rows and images runs the same kernels as one without. ds41-fast has other ones there for
  some numbers of rows.
- The mover forgets a chunk that has stopped between two layers when its slot is cut or starts over. ds41-fast lets the
  chunk run to its end first.
- The device isn't waited for as a whole. The mover waits for its streams.
- A draft of more than 192 rows is made in batches, with five guesses from 39 slots on. ds41-fast has kernels for up to
  256 rows, and beyond that takes others that nobody has seen work. So 39 to 51 slots are one batch there and two here.
  That costs time, but a pass with drafts has no more than 192 rows either, and so one limit does for all buffers.
- The drafter's scores have room for 192 rows, and not for 512, and it has no room for what is never sent.
- The drafter has tokens, positions and seeds of its own, and `Follow` still finds there what its draft had. In
  ds41-fast they are where a pass has its own. The positions of the rows that the last layer keeps have a buffer too,
  and don't borrow that of the windows' rows, so that each buffer has one use.
- Rows that a slot's window still lacks before a checkpoint are made by all ranks together, as before a pass. In
  ds41-fast each rank then makes all of them alone. One way is enough, and it is the one that the traces compare.
- Rows for the windows are sent from pinned memory, and in ds41-fast from vectors.
- `Follow` is refused unless the last order that used the drafter's memory was a `Draft` for one slot. It only sends the
  token, since the seed, the temperature and the position are still there.
- Threads on the host wait for the GPU and the cards with `yield`. So does ds41-fast by default. With `DS41_HOST_WFET=1`
  its ring's thread sleeps with `WFET` after half a millisecond without work, which saves power. That isn't here.

## What the comparison found since

The comparison on all four ranks ended without a difference on 2026-12-23. After that these errors were found, which it had
not shown:

| What | Why it wasn't seen | State |
| :--- | :--- | :--- |
| In a pass with two batches that began at an odd position, rows of the second batch took a wrong partner for their entry. The numbers were wrong, without an error | No prompt of the test began at an odd position | Repaired. Nine such chunks, with up to 16,384 rows, ask for the same as in ds41-fast on all four ranks |
| The second step of the experts took 16 rows of an expert at once in prompts of more than 48 rows, where ds41-fast takes 32, and had the wrong grid for fewer | The rule had the same wrong name | Repaired and compared |
| In prompts of up to 128 rows the mixes of a layer began after the wait for the other ranks, and in ds41-fast before it. That only cost time | The stand-in for the ring wrote one line for both | Repaired and compared. The stand-in now also says when a sum is taken |
| For prompts of 640 to 768 rows the experts' sums went to the other ranks in bands, and in ds41-fast at once. That only cost time: a rank's sums have the same bits in both ways (`down, for few rows` in `tests/ptx/prefill.py`), and so have those of all ranks (`add_quarters, in bands` in `tests/ptx/ring.py`) | No prompt of the test had so many rows | Repaired and compared, with 29 lengths from 1 to 641 rows |
| After a pass with a single row the drafter got that row with the next order, and in ds41-fast at once | The same | Repaired and compared |
| If the last 128 tokens of a prompt were in two chunks, the drafter got other rows of layers 37 and 38 for those in the first chunk. Only the drafter reads these, so its guesses could be worse, but the text stays the same | No prompt of the test ended with a chunk of fewer than 128 rows | Repaired and compared |

Until then the comparison also left out lines of ds41-fast that no rule named, without saying so. Now each line of both
sides has to be the same or to have a rule. None of those that were hidden changes a result. With the ring's own code in place of the stand-in, `real.sh` ends without a difference too, since
2026-12-24 and as all four ranks. It had found the mixes that began too late.

## What is left

Five packages, which can be worked on at the same time. Each has its own files here and in `tests/trace/same`. In
shared files each only adds lines: orders in `bin/traced.rs`, a module in `lib.rs`, a crate in `kernels.rs`, and a
buffer in `Rows`. "Lines" are those of the code that ran by default, of all that are code, as counted in v0.15.0. For v0.18.0
`tests/trace/default_lines.txt` has them by function.

| Package | Files here | From `src/runtime` | Lines |
|---|---|---|---|
| 1 Attention, which is there | `layers/attention.rs`, `layers/attention/`, `products.rs` | `25_attention`; `run_kv_source_write` and `_impl` of `24_engram_kv_write`; `23_cqsp_comm` but for the Engram; cuBLASLt with `prewarm_prefill_cublaslt` of `22_init_lifecycle` | 1,060 of 1,610 |
| 2 Experts and the layer, which are there | `layers/experts.rs`, `layers/experts/`, `layers/mod.rs`, `layers/shared.rs`, `layers/ahead.rs`, `layers/mixes.rs`, `packed.rs` | `26_moe`, `27_layer_forward` | 880 of 1,660 |
| 3 Passes and the head, which are there | `passes.rs`, `passes/`, `faults.rs` | `29_decode_forward`, `27b_prefill_slice`; `prewarm_prefill_cluster_agreed` of `22_init_lifecycle`; `sample_from_slot_last_hidden` of `35_slot_state` | 1,520 of 2,860 |
| 4 Drafter, which is there | `drafter.rs`, `drafter/` | `30_dspark_window`, `31_dspark_body`, `32_dspark_draft`; the three setters of `33_verify`; `stage_dspark_seed`, `commit_staged_seed`, `run_seed_stage_body` and `clear_seed_graphs` of `37_early_work` | 1,160 of 2,790 |
| 5 Long prompts, which are there | `long.rs`, `long/` | `28_prefill_pingpong` | 880 of 2,070 |

Long passes with images go in one batch, and all others in two. So with an image a rank has up to 4,096 rows at once and
not 2,304. From 12,000 rows on, the experts' first step is `up_team` there too, and from 9,729 on a kernel makes only
half a band. The phases `image_9000`, `image_13001` and `image_16383` compare this with ds41-fast. One thing isn't done:

- With exactly 16,384 rows, the first three layers that search the entries let the ranks take the rows by turns in
  ds41-fast (`use_strided_enc_idx`), since a later row has more to search. Here each rank takes its quarter in one
  piece. ds41-fast's comment says that both find the same, "strictly 0-ULP", so only the time differs. This takes two
  swaps that the ring doesn't have yet, `alltoall_idx_q` and `alltoall_idx_topk`.

Package 3 is done. The graphs of a decode pass are compared whole, and so is
how many steps each has. No order asks for logits yet.

Package 4 has the default way only. What is off in ds41-fast isn't here, and no order asks for it. All kernels that
these parts launch are ported, so what they need is code in the mover, and phases in `original.cu` to compare it with:

| Left out | On in ds41-fast with | What the engine needs before it can use it |
|---|---|---|
| Drafts with a second model, EAGLE-3 | `DS41_EAGLE3_PATH` | `load_eagle3` and `draft_eagle3_block` of `34_eagle3` (600 lines). `Load` has to get the file, and `Draft` has to say which model guesses. The kernels are in `kernels/draft_body/src/eagle.rs` |
| The check of a draft by its tokens or as a block | `DS41_SPEC_VERIFY_MODE=token` or `block` | Most of `33_verify` (3,000 lines). `Draft` has to keep its scores, and a new order has to answer how many guesses stay and which token comes next. The kernels are in `kernels/attention/src/verify.rs`, `kernels/head/src/interval.rs` and `verdict.rs`, and `rt_dspark_local_top2_lse_kernel` in `kernels/draft_body/src/logits.rs` |
| A direction that is taken out of the text's states, GLP | `--glp`, `--glp-alpha` | It is a part of the layers and not of the drafter: `05b_glp_fused`, and its places in `27_layer_forward` and `28_prefill_pingpong`. `Load` has to get the file and the strength, and the ranks have to compare both in `Warm`. The kernels are in `kernels/streams/src/glp.rs` |
| Guesses that a slot's own text makes likelier | `DS41_SAM_SOFT_PRIOR=1` | `ensure_p25b_draft_scratch` and `set_p25b_draft_state` of `33_verify`, and a table for each slot in `Draft`, which the engine makes. The kernels are in `kernels/draft_body/src/extras.rs` |
| Scales for the drafter's scores | `DS41_PROPOSAL_CALIBRATE=1` | `set_proposal_scales` of `33_verify`: two numbers in `Draft`, which the kernels read on the GPU (`kernels/draft_body/src/logits.rs`). The engine finds the numbers |
| One exchange for the whole draft of a single slot | `DS41_DSPARK_GUMBEL_1AG=1` | Its branch in `run_chunk_head_and_rollout` of `32_dspark_draft`, and the buffers of `ensure_dspark_shortlist_scratch`. The kernels are in `kernels/draft_head/src/gather_once.rs` |

`Batch::mail` is written, but the Engram has to read it to fetch the rows of guesses early. ds41-fast does that for up
to 32 slots. `DS41_DSPARK_PREP_FAST=0`, `DS41_DSPARK_K7_PROTECT_MASK=0` and `DS41_CONC_UNIFY=0` have no counterpart
here: the mover has the default way, and the engine chooses how many guesses it asks for.

As each of the four ranks, what is ported asks CUDA for the same as ds41-fast, in all phases that both programs have, but
for what `tests/trace/same` gives a reason for, and for [these](#what-the-comparison-found-since). `compare.py` names the phases that only one of them has: it can't compare
those. Which bytes the kernels then make isn't in a trace, and neither is what the other ranks really send.

Notes for them:

- `init` of `22_init_lifecycle` (550 lines) is mostly buffers. Each package makes its own in its `new`. That is also
  where the second forms of the weights are made that only it uses: `z2b` for `wo_b`, `wq_b` and `wo_a` (1), for the
  shared `w2` and the tables of `build_w2_table` (2), the head for the drafter (3, `passes/draft_head.rs`), and the
  drafter's own (4, `Packs` and `Rollout`). `destroy` (520 lines) needs no port.
- `layers/plan.rs` decides before a pass starts which rows each layer works on, and in which form, and `Layers::run`
  gets a `Halves` for each layer. `Few` is for slots that write. Prompts have the other forms, which run the kernels
  for many rows (`force_prefill_kernels`) whatever the count is: `Many`, where each rank has all rows, and `Blocks` and
  `Fourths`, where the ranks share them. `own` says where a rank has its rows. The upper layers of a prompt need fewer
  and fewer rows, and may only have to fill the window: then no row comes out. Start with `prefill_100`: it has no
  graph, and `Layers::run` is written for it.
- A pass calls the Engram so (3). Before the layers comes `Engram::begin`, which takes `Slots::fours`. A decode pass is
  cut before layers 1 and 14, and calls `Engram::bring` before each of its three graphs. `Engram::way` belongs to the
  key of a graph, since layer 14 needs fewer launches if its rows were made early. After a prompt's last wait comes
  `Engram::end`.
- `Early::read_layer_0` comes after the drafter's tokens are on their way to the host (4). `engram::join` puts the
  ranks' quarters of some rows together.
- `Rows` has the memory that attention, the Engram and the experts take turns with (`shared`), and that for the quarters
  of up to 192 rows (`quarter`, `quarters`). `pass.images()` has the marks of rows that images fill, if there are any.
- `Gpu` has what all work needs: the device, the main stream, the streams beside it (`Side`), the ring and the kernels.
  `gpu.on()` lends it as an `On`. Who gives work to `side.aux` may leave the wait for it to `side.join`, which each
  graph and each pass ends with.
- A decode pass runs `run_few` of attention and of the experts, in graphs that are kept (`passes/graphs.rs`). A graph is
  found by its first layer, by `Engram::way`, and by `Alike`: what the kernels are chosen by. What is launched in a
  decode pass may depend on nothing else, and everything that the mover remembers has to be as before after a graph,
  since nothing of it happens when the graph runs again.
- The kernel that chooses the experts of a few rows also gives them to `rows.routes`, in the layers `ROUTED`, for up to
  `ROUTES` rows, and on rank 0 (2). The end of a decode pass copies them to the host for `Experts`.
- What a chunk that stops between two layers still needs of the buffers that decode passes use has to be in
  `Paused::copy` in `passes/pause.rs`. The choice of entries is there too. Two batches (5) may stop as well. What they leave for the next layer has to be in buffers
  that no decode pass writes.
- `passes::run` calls the drafter where ds41-fast does (4). `catch_up` comes before each pass, before `Draft` and before
  `Keep`. `seed` and `stage` come after decode passes, and `seed_prompts` after prompts: at once if no token was
  chosen, and else only as a note for `catch_up`. `forget` comes with `Cut` and `Reset`.
- The drafter reads the head from `passes.draft_head` (4). Its codes are `Draft5` for scans, and `SevenBits` for the
  scores of the tokens that a scan finds.
- 3 owns the graphs. `Stream::capture` records what a stream is given. Another stream joins when it waits for an event
  that was recorded in the graph, and from then on its work is in the graph too. In the end the first stream has to
  have waited for all of that. What would go wrong is refused: work on a stream that isn't in the graph, a wait in the
  graph for an event outside of it, and a wait outside for an event of the graph. `drafter::draft` shows how it is
  done. Decode passes are cut into three or four graphs, so that the Engram's rows may come in between.
- `Rows::sum_and_go_on` is the end of a half in decode passes, for 1 and 2. The drafter has its own, in two calls:
  `Ring::wait_for_draft`, and `Ring::sum_and_mix_draft` after the stream has waited for the mixes (4).
- Many kernels of 1, 2 and 4 read the ring's own memory. `on.ring.memory()?` lends it: `control`, `state`, `waves`, and
  `slab` for the control block and all slots. Say which type the kernel has for it, as in `&*memory.control()?`. A
  crate with types of its own for these adds them to `shared!` in `memory.rs`. A kernel that puts rows into a slot also
  takes `op` and `flags`, which `Ring::way` gives.
- Only `rt_moe_decode_w1w3_lpt_redasync_kernel` signals an event while it runs. cuda-core has no launch for that. A
  plain event after it is right, but it waits longer (2).
- `Slots::hide` and `Slots::show` go around the writes of a source's entries (1). They do something only while a slot
  runs a part again.
- `Slots::cut` and `Slots::join` end in `drafter::take_rows`, the rows that the drafter needs (4). It is only called
  when rows stay.
- The rows that a draft leaves in `Rows::shared` and its scores are what `Follow` reads. `Drafter::moves_on` forgets
  them, and `mover.rs` calls it before each order that may write there.
- A draft for up to 32 slots writes each token into `Batch::mail` as soon as it is chosen. Nobody reads that yet. In
  ds41-fast the Engram does, and prefetches the rows of the guesses for the next pass.
- The products of packed matrices have their rules in `tests/trace/same/products.py`, for the experts, the Engram, the
  drafter and attention. A buffer that has another name only in some phases gets it by `same.name(..., phases=...)`.
- `Slots` has the states after the rows of a pass, `pass_last` and `pass_taps`, which the end of a pass fills (3).
- Kernels that find a fault write it to `slots.faults` (`faults.rs`). The host reads it with the tokens, and forgets it
  when the slot goes back.

Beside `src/runtime`, and in none of the packages: the image model, in `pictures.rs` and `pictures/encoder.rs`. Of the ring, the mover has no order for messages
between the engines, which go through the sockets of `links`. No Rattle program uses the mover's pipes yet, but for
tests: `orders` and `cards` only have what goes through them.
