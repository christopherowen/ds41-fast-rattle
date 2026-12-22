# The port

ds41-fast at `6ada186` (v0.15.0) compiles about 215,000 lines of C++ and CUDA into its two parts, the engine and the
runtime, with 744 kernels. This has the first 3 of 8 steps, and those are the small ones.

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
| 4 | Accept, rollback and prefix reuse, with Layer-20 checkpoints | `ds41_block_verify.hpp`, `ds41_prefix_resume.hpp`, `ds41_l20_ckpt.hpp` | |
| 5 | The control protocol between ranks: each message decodes to what was sent | `05_ctrl_protocol.cuh`, `ds41_startup_agree.hpp` | |
| 6 | RDMA ring, Engram reads, NVMe KV | `gpu_direct_ring.cpp`, `ds41_engram_uring.hpp`, `ds41_kv_nvme_l2.hpp` | |
| 7 | Kernels, hottest first: MoE, attention, LM head, drafter, mHC, vision | `src/runtime`, `include`, `kernels`, `vision` | 2 of 744 |
| 8 | The step loop, and the HTTP server in `front/` (28,850 lines of Rust) | `src/engine`, `front` | |

## What Rattle and its ARM64 backend still lack for this

- **Threads.** The engine has one for each ring and for reading ahead. The proof about threads is for x86-64's memory
  order, and ARM64's is weaker, so it needs a model of that first.
- **Floats**, for sampling on the CPU.
- **Calls with a list of buffers**, such as `sendmsg`, and `io_uring`.
- **Arguments and the environment.** A program gets its settings on its standard input until then.
- **Speed.** The verified backend doesn't optimize. That is fine for decisions, which take microseconds in a step of
  milliseconds, and not for moving data.

## Rules

1. A part is done when its proofs check, it matches the C++ in a differential test, and deliberate bugs make the
   proofs fail.
2. A contract fixes the whole result, and not only a bound on it. Ask what a lazy program could return and still meet
   it.
3. A kernel is done when its output is identical byte for byte on a Spark, and it is no slower there.
4. The port follows upstream's `main`. After an update, compare the C++ files in the table above, and port any change
   to code that is already here.
5. A kernel states its block and its buffers' lengths in `launch_contract`, so the host checks each launch, and no
   launch is `unsafe`. Where Lean can follow the kernel, `verify` proves its accesses and removes the bounds checks.
   The verifier has gaps that we found and didn't fix: it can accept a barrier that depends on a vote which only one
   lane reaches, and it doesn't check that a warp's lanes reach `shfl` together. So read those by hand.
6. When something can't be written or proved, extend Rattle, its ARM64 backend or cuda-oxide, in our forks.
