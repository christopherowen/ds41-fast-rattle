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
- An asynchronous copy arrives as late as it may: at the wait for it. Until then its bytes are spoiled.
- Memory outside of the buffers can't be read or written, and an access has to be aligned.
- Then it spoils results of the Rust kernel's instructions, one at a time, and counts how many of them change the outcome. If few
  do, the inputs are too tame.
- It says how much of either kernel ran.

What it can't show: how fast a kernel is; what the GPU's `ex2`, `lg2`, `rcp`, `rsqrt`, `sin` and `cos` give, since here they give
the nearest float (both kernels get the same from them); and how a GPU orders two accesses to memory, for which
`tests/litmus` is there.
