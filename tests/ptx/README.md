# Kernels against kernels, on a CPU

This runs the PTX that nvcc makes of a kernel of ds41-fast, and the PTX that cuda-oxide makes of its port, on the same random
inputs. Every byte that either writes has to be the same. It needs no GPU, and doesn't replace one: see the end.

| File | What it is |
| :--- | :--- |
| `interpret.cpp` | The interpreter: PTX as text in, buffers changed. `ptx.py` compiles it when it is first used |
| `ptx.py` | `Module`, `Call`, `Slice`, and `Pair.check`, which does the comparison |
| `inputs.py` | Random numbers in the formats of the model |
| `core.py` and others | The tests of the crate with the same name in `kernels` |
| `params.py` | Prints what parameters a kernel has |
| `original.sh` | Compiles ds41-fast's kernels to PTX |
| `launched.py` | Finds the kernels that ds41-fast can launch, from its object files. The result is in `kernels/launched.txt` |
| `lists.py` | Checks the lists in `kernels/*/kernels.txt` against that |
| `fused.py` | Shows whether `ptxas` fuses the sums and products of a kernel |

```sh
tests/ptx/original.sh ../ds41-fast /tmp/original                         # nvcc of CUDA 13.5, about 8 minutes
for crate in kernels/*/; do (cd $crate && cargo oxide build --arch sm_121a); done
CPP=/tmp/original RUST=kernels python3 tests/ptx/core.py [PART-OF-A-NAME...]
```

What a test does, for each of its cases:

- It runs both kernels twice with different inputs. In the second run the blocks and warps go in the opposite order, so a kernel
  whose result depends on that shows it.
- The first run has a detector for races. It fails if two warps of a block touch the same byte without a barrier between
  them, or two blocks at all, and one of them writes. Atomics and volatile accesses don't count. For the C++ it only says so.
- It fails if the C++ asks more of the order of memory than the Rust: an atomic operation, an acquire, a release, a fence, or a
  load or store that isn't plain, at a wider scope. The bytes would be the same here either way. `order='...'` says why it's fine.
- `ptxas` may make one instruction of a multiply and the sum that uses it when neither names a rounding mode (`mul.f32`, not
  `mul.rn.f32`), which changes the last bit. If either kernel has such a pair, both run again with the pairs fused, with the
  first and with the second product of a sum, and have to agree there too. If they don't, `fused.py` shows what `ptxas` makes of
  the C++. If it fuses the pair, the port has to (`mul_add`). If not, `fused='...'` says so, with the counts and the version.
- A kernel can be launched while the one before still runs, and then waits for it (`griddepcontrol.wait`). It fails if the C++
  waits and the Rust doesn't, or if the Rust reads or writes a buffer before that and the C++ only after. It also fails if only
  one of them lets the next kernel start early. `early='...'` says why it's fine.
- An asynchronous copy arrives as late as it may: at the wait for it. Until then its bytes are spoiled.
- Memory outside of the buffers can't be read or written, and an access has to be aligned.
- Then it spoils results of the Rust kernel's instructions, one at a time, and counts how many of them change the outcome. If few
  do, the inputs are too tame.
- It says how much of either kernel ran.
- A run of all tests fails if the crate's list calls a kernel ported that no test compared, or if ds41-fast launches it with
  other template arguments by default (`tests/trace/default_variants.txt`) and no test compared those.

What it can't show: how fast a kernel is; what the GPU's `ex2`, `lg2`, `rcp`, `rsqrt`, `sin` and `cos` give, since here they give
the nearest float (both kernels get the same from them); how a GPU orders two accesses to memory, for which
`tests/litmus` is there; and whether `ptxas` treats a pair that it may fuse the same way in both.
