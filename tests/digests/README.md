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
| `both.sh` | The kernels that make the streams, add to them and hand them to the head run on both sides, with made-up sums. So each row has other numbers after each layer. With prompts of 4, 48 and 1000 tokens the mover and ds41-fast write the same digests as each rank. Attention and the experts don't run there, so it says nothing about them. In the prompt of 1000 the ranks swap rows, and there each gets its own ones back, so it doesn't show that the right rows arrive |

`both.sh` needs PTX of ds41-fast that is optimized as for a Spark. With what `tests/trace/build.sh` makes, some rows had one
number that was rounded another way: there the compiler doesn't put a product and a sum into one step.

## Building the patched ds41-fast on a Spark

**This is untested on ARM64.** The steps are those of ds41-fast's `docs/running.md`, with the patch in between. They make
`~/ds41-run/libds41_fast_digests.so`, and touch no other file there. First copy `tests/digests/ds41-fast.patch` from here into
the home folder of one Spark. Then paste this there:

```sh
(
set -euo pipefail
test "$(dpkg --print-architecture)" = arm64
git clone https://github.com/knapcio/ds41-fast.git ~/ds41-fast-digests
cd ~/ds41-fast-digests
git checkout d29e9081ac8ccb073f81eedb3352386a85a781fa
git apply ~/ds41-fast.patch

# nvcc 13.5.79 in a folder of its own. /usr/local/cuda stays as it is.
root=~/toolchains/ds41-cuda135; cuda=$root/root/usr/local/cuda-13.5
if [ ! -x $cuda/bin/nvcc ]; then
  mkdir -p $root/debs $root/root
  (cd $root/debs && apt-get download cuda-nvcc-13-5=13.5.79-1 cuda-crt-13-5=13.5.79-1 libnvvm-13-5=13.5.79-1 \
    libnvptxcompiler-13-5=13.5.79-1 cuda-cudart-13-5=13.5.76-1 cuda-cudart-dev-13-5=13.5.76-1 \
    cuda-culibos-dev-13-5=13.5.76-1 cuda-driver-dev-13-5=13.5.76-1 cccl-13-5=13.3.5.0.6-1 \
    cuda-cuobjdump-13-5=13.5.76-1 cuda-nvdisasm-13-5=13.5.76-1 cuda-nvtx-13-5=13.5.76-1 \
    libcublas-13-5=13.11.0.59-1 libcublas-dev-13-5=13.11.0.59-1
  for each in ./*.deb; do dpkg-deb -x "$each" $root/root; done)
fi
make cuda-toolchain-check CUDA_HOME=$cuda EXPECTED_NVCC=V13.5.79

flags='-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude'
flags+=' --ftz=false --prec-div=true --prec-sqrt=true --fmad=true'
# For a ring of cables, add SPARKNET_DIR=... with the folder of dgx-spark-networking to this line.
make -B -j1 lib-cuda BUILD=build-135 CUDA_HOME=$cuda NVCC_FLAGS="$flags"
grep -qa 'digest rows' build-135/libds41_fast.so      # else the patch isn't in it
mkdir -p ~/ds41-run
install -m 644 build-135/libds41_fast.so ~/ds41-run/libds41_fast_digests.so
sha256sum ~/ds41-run/libds41_fast_digests.so
)
```

Then copy that file to the other three nodes, and compare the sums: all four need the same one.

- **Before:** the packages `build-essential clang libibverbs-dev rdma-core`, and NVIDIA's repository for `ubuntu2404/sbsa` in
  apt, where the compiler comes from.
- **The compiler matters.** The kernels here were ported from what nvcc 13.5.79 makes, and ds41-fast has some of them only
  with that one. Its default is 13.0.88 in `/usr/local/cuda`. A plain `make -B lib-cuda` takes that and makes
  `build/libds41_fast.so`. Its numbers were never compared with the mover's.
- **While it runs** it needs `libcublasLt.so.13`. The block above brings 13.11.0.59 to
  `~/toolchains/ds41-cuda135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib`. Copy that folder to the same place on the
  other nodes, and name it in `DS41_CUDA_LIB_DIR`. The mover needs the same version. CUDA's runtime is linked into the
  library. ds41-fast was qualified with driver 595.91.07. Whether 580 takes these kernels isn't known.
- **The server** is `ds41-serve`, which the patch doesn't change. One that is there already will do.
- **What has been tried:** the same `make` for x86-64, with nvcc 13.5.79. Seven of the eight object files were made. The
  eighth is `ds41_tp4_runtime.o`, which has nearly all of the patch and most of the kernels. There `cudafe++` and the front
  of `cicc` took the patched file, and then it was stopped, after more than ten minutes of computing. So its machine code
  wasn't made, and **the library as a whole has never been built with the patch**. For the stand-ins its host part was
  compiled with g++, and runs. The patch changes no kernel.
- **How long it takes** isn't known: ds41-fast says nothing of it, and nobody has seen it end. It uses only the CPU, and
  writes only into those three folders. But a build beside a measurement disturbs it.

## Without the server

The server is the least work: its launcher has all the settings, and `cache_salt` lets the same prompt come twice. But the
library can be called directly, through `include/ds41_fast.h`: `ds41_engine_create`, `ds41_engine_submit_ex`, and
`ds41_engine_step` until nothing is left, on all four ranks at the same time. The settings then have to come from the
environment, as the launcher sets them, with the same `DS41_LAUNCH_GEN_ID` on each rank. `tests/test_tp4_engine_e2e.cpp` does so
with `--mode mesh --existing-pack rankN.ds41`, but with prompts of its own. For these ones it would need a small program.
