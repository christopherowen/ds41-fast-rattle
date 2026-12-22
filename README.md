# spark-ds41f-rattle

A port of [ds41-fast](https://github.com/knapcio/ds41-fast), the C++ and CUDA engine that runs DeepSeek-V4.1-Flash on
four DGX Sparks, to [Rattle](https://github.com/anthropics/rattle). Rattle is a language like Rust in which each
function states what it does, and the build fails unless a proof shows that it does that.

**This is not an engine yet.** It can't load a model or answer a request. It has the first parts of one, each proved:

| Part | What its contract says | State |
| :--- | :--- | :--- |
| `plan` | KV pages and capacity; which prefill slices share a forward pass, with every slice in one pass exactly once and no pass that could have been fuller | Proved |
| `order` | Which prompt prefills next, and that a long one waits for at most 3 short turns | Proved |
| `pool` | The page tables: no page is lost, given out twice, or in one table twice, through growth, truncation, prefix sharing, forks and the copy before a write | Proved |
| `passes` | A program around `plan`: if it exits with 0, it has read all its input and written the whole plan of it | Proved down to its ARM64 machine code |
| `kernels` | Two CUDA kernels, in Rust for NVIDIA's cuda-oxide, whose verifier checks that they stay inside their buffers | Verified; not run on a GPU |

[docs/port.md](docs/port.md) has what comes next, and how much of ds41-fast is left: nearly all of it.

## What "proved down to its ARM64 machine code" means

The Sparks have ARM64 processors, and Rattle compiles for x86-64. [rattle-arm64](https://github.com/christopherowen/rattle-arm64/tree/main/rattle/ports/arm64)
adds a small verified backend for ARM64 Linux. `tools/arm64.sh` uses it to make an executable, and AnTT's core, the
proof checker that Rattle is built on, checks that these bytes, run by Linux, keep the program's claim. Neither
Rattle's compiler nor the backend has to be right for that.

What does have to be right: the claim itself (`passes/claim` and the specs that it names), the models of ARM64's
instructions, of Linux's calls and of its loader, Rattle's semantics, and AnTT. The process gets no arguments and no
environment, has one thread, and may stop if its stack or memory runs out. Rattle is a research preview that its
authors say isn't maintained or audited.

## What was checked

- All proofs, by a full build. No axioms are added, and nothing is left out.
- `passes` against ds41-fast's `group_prefill_slices`, byte for byte: 16,000 random requests with the x86-64
  executable, and 2,400 with the ARM64 one under QEMU.
- `pool` with 14 bugs put in, one at a time. The proofs refuse 13. The other one changes no result.

Not checked: anything on a DGX Spark. Its pages have 64 KiB, as the theorem assumes, but QEMU ran with 4 KiB.

## Building

You need x86-64 Linux, Bazel, and [Rattle built from source](https://github.com/anthropics/rattle/blob/main/rattle/README.md#building-from-source)
at the commit in `upstreams.json`, in a folder `rattle` beside this one. Building Rattle takes hours, once.

```sh
bazel build //plan //order //pool //passes     # checks every proof
python3 tests/mutants.py pool                  # puts bugs in, and expects the proofs to fail
```

For ARM64, take `rattle/ports/arm64` from rattle-arm64 at its commit in `upstreams.json`:

```sh
./retarget.sh ../rattle/rattle ../for-arm64/rattle     # about 15 minutes, once
./merge.sh ../rattle/rattle ../arm64-theories
RATTLE=../for-arm64/rattle THEORIES=../arm64-theories tools/arm64.sh passes passes-arm64
```

The kernels build on a Spark, with LLVM 21 and Lean 4.33.1. `kernels/Cargo.toml` says where cuda-oxide goes.

```sh
(cd kernels && cargo oxide build --arch sm_121a)
```

## Licence

MIT, as ds41-fast is: see `LICENSE`. The files in `passes` that say `Apache-2.0` come from Rattle's own programs, with
changes that each file names, and are under `licenses/Apache-2.0.txt`.
