# Which layer differs first?

If the mover and ds41-fast give different tokens for the same prompt, this says in which layer their rows part. Both write a
digest of the rows after the embedding, after each layer, and of what goes into the head. `first.py` compares them.

**No Spark has run any of this yet.** Without a GPU both programs have: see [below](#without-a-spark). The patch applies to
ds41-fast at `d29e908`.

- `mover/src/digests.rs` has the lines and what they mean. The program `digests` is the mover, and writes them. `mover` never
  does.
- `ds41-fast.patch` makes ds41-fast write the same lines.
- `first.py ask` sends the prompts, and `first.py mover` and `first.py both` read the logs.

The prompts have 4, 48, 100 and 1000 tokens, and each comes twice. The first digests are those of the shortest one, where a
difference is the easiest to look at. After each prompt there is one pass with its token.

## Running it

`docs/running.md` has the commands for four Sparks, under "Which layer differs first". Both programs need all four, one after
the other, and no other requests meanwhile.

In ds41-fast `DS41_SPEC_K=0` means no drafts. The engine here makes none yet. If it does one day, they have to be off for
this.

## What it compares, in this order

1. **The digests themselves.** Both say the digest of the same numbers first.
2. **The logs.** A line that names a fallback, a pass that ended with an error, and a pass without the Engram's rows for layer 1
   or 14 are refused, and it prints them. If somebody has looked at such a line and it is harmless, `--fine REGEX` lets it
   through, and it is still printed. "loaded fallback native 1214 vision pack" is one. That the Engram's rows came late is only
   printed: the pass waits for them. Only ds41-fast says so. The mover waits too, but has no line for it.
3. **Each program with itself.** The same prompt has to give the same digests both times, on each rank. Then the ranks have to
   agree wherever they have the same rows. Up to 639 rows that is everywhere. A difference here isn't a wrong port, and nothing
   else is compared then.
4. **The two programs**, each rank with the same rank. It names the first pass, the first place in it and the first row. If all
   layers are the same and the token isn't, what goes into the head tells whether the head is wrong or the norm before it.

It ends with 0 for PASS, 1 if something differs, and 2 if the logs can't tell. If two logs have different rows at a place, that
is a difference too.

## What it doesn't see

- Rows that aren't among the last 128 of a rank. In a prompt of 1000 rows each rank has 250 of its own until layer 36.
- Rows that no later layer needs. Neither program computes all of them, and `first.py` names the places that have none.
- Prompts of 7168 rows and more in the layers that run in two batches. ds41-fast runs some of them outside of
  `forward_tokens`, and those have no lines at all.
- Whether attention or the experts are wrong in a layer. For that both would have to write a digest between them. That isn't
  written yet, and is for the time when a layer differs.
- How fast anything is. Each layer copies its rows, and after each pass the host reads them.

In passes of up to 192 rows of slots that write, the copies are in CUDA's graphs. What a graph makes of a copy between two
kernels that may overlap is documented nowhere. If ds41-fast can't capture one, it says "falling back", and is refused here.
The mover stops.

## Without a Spark

```sh
LOGS=OUT tests/trace/four.py FOUR digests 48        # four movers that talk to each other, see `mover/README.md`
tests/digests/mistakes.py 'OUT/case0.{rank}' 48     # does first.py notice what it should? With the logs of that
tests/digests/both.sh BUILT OBJ PTX TRACED FOLDER   # the mover and ds41-fast with the patch, each rank on its own
```

| | What it shows |
| :--- | :--- |
| `four.py` | Four movers with the program `digests` agree in all rows of a prompt with 48 tokens, both times. If one rank has another bit after a layer, `first.py` names that rank, layer and row. Few kernels run there, so all other numbers are zero |
| `mistakes.py` | `first.py` finds each of 21 mistakes that are put into such logs, or lets those pass that aren't any |
| `both.sh` | The kernels that make the streams, add to them and hand them to the head run on both sides, with made-up sums. So each row has other numbers after each layer. With prompts of 4 and 48 tokens the mover and ds41-fast write the same digests. Attention and the experts don't run there, so it says nothing about them |

`both.sh` needs PTX of ds41-fast that is optimized as for a Spark. With what `tests/trace/build.sh` makes, some rows had one
number that was rounded another way: there the compiler doesn't put a product and a sum into one step.

## Building the patched ds41-fast on a Spark

From its `docs/running.md`. **Nobody has done it with the patch.**

```sh
git checkout d29e908 && git apply tests/digests/ds41-fast.patch      # the patch is from this repository
make -B lib-cuda                                                     # makes build/libds41_fast.so
```

| What | Which |
| :--- | :--- |
| Compiler | nvcc 13.0.88 in `/usr/local/cuda`, which is its default |
| For the numbers in its README | nvcc 13.5.79 beside it, from Debian packages, with `BUILD=build-135`, `CUDA_HOME` and `NVCC_FLAGS` as in `docs/running.md`. Some kernels exist only there |
| Packages | `build-essential clang libibverbs-dev rdma-core`. With cables also SparkNet, and `SPARKNET_DIR=` for `make` |
| While it runs | driver 595.91.07 and `libcublasLt.so.13`, from `DS41_CUDA_LIB_DIR`. CUDA's runtime is linked into the library |
| Server | `ds41-serve`, which the patch doesn't change. One that is there already will do |
| Memory | about 215 MB more on the GPU |

How long it takes isn't known: ds41-fast says nothing of it, and nobody has measured it for this. `make -B` makes all of the
library. The patch only changes what `src/ds41_tp4_runtime.cu` includes, so after a first build only that file is made again,
but it has most of the kernels. Use the compiler of the library that is served otherwise: some kernels depend on it.

## Without the server

The server is the least work: its launcher has all the settings, and `cache_salt` lets the same prompt come twice. But the
library can be called directly, through `include/ds41_fast.h`: `ds41_engine_create`, `ds41_engine_submit_ex`, and
`ds41_engine_step` until nothing is left, on all four ranks at the same time. The settings then have to come from the
environment, as the launcher sets them, with the same `DS41_LAUNCH_GEN_ID` on each rank. `tests/test_tp4_engine_e2e.cpp` does so
with `--mode mesh --existing-pack rankN.ds41`, but with prompts of its own. For these ones it would need a small program.
