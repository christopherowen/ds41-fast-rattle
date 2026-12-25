# GPU hand-overs, checked against NVIDIA's memory model

Lanes, blocks, kernels, the CPU and the network card pass data to each other. Each way of doing so is a small test
here. A model checker tries every order that PTX allows and says if the reader can miss the data: `possible` or
`never`. Next to each pattern that should hold is the same one with a fence, a barrier or a scope taken away. That one
must come out as `possible`, or the test shows nothing.

`./run.sh` runs all of them in Docker, without a network, and compares with the two `expected.txt`. It takes about
two minutes. The first run builds the image from the pinned sources in `Dockerfile`.

- `ptx/`: 86 tests for Dartagnan (Dat3M 4.5.0, `cat/ptx-v7.5.cat`), the main tool.
- `nvlitmus/`: 17 of them again for `nvlitmus` from NVIDIA's `mixedproxy`, as a second opinion.

The instructions in the tests are the ones that nvcc 13.5.79 and cuda-oxide emit, not what the source suggests. nvcc
13.0.48 emits the same ones for these patterns. It only leaves out `.relaxed.gpu`, which is the default.

## ds41-fast

Paths are at commit `6ada186`. `ring.hpp` stands for `include/ds41_gpu_direct_ring.hpp`.

| Tests | Pattern | Where, for example | Outcome | What breaks it |
|---|---|---|---|---|
| `01-counter-relaxed*` | Blocks count themselves with `atomicAdd`, the last one reads what all wrote | `include/ds41_mhc_split40.cuh:299` | **possible** | Nothing, it is so as written |
| `01-counter-onelane-relaxed` | The same, and the lane that counts also reads | `include/ds41_pdl_fused_epilogue.cuh:1027` | **possible** | Nothing, it is so as written |
| `01-counter-acqrel` | The same with an `acq_rel` counter, `last_arrival()` | `include/ds41_decode_fused.cuh:227` | never | Block scope, no barrier, only one half |
| `01-counter-fence-both-sides` | Relaxed counter, and every lane fences before and after | `include/ds41_csa2_longctx.cuh:889` | never | `acq_rel` fences |
| `02-last-sets-flag-relaxed` | The last block, found by `atomicAdd`, sets a flag for a running kernel | `include/ds41_z2b_mxfp8_cuda.cuh:724` | **possible** | Nothing, it is so as written |
| `03-last-rings-doorbell` | System fence, `atomicAdd`, system fence, doorbell for the CPU | `include/ds41_wormhole_roce.cuh:240` | never | No second fence, GPU scope |
| `04-flag-between-blocks` | `st.release.gpu` and `ld.acquire.gpu`, a barrier on each side | `include/ds41_decode_moe_lpt.cuh:3755` | never | Relaxed store or load, no barrier, block scope |
| `05-ticket-*` | Blocks take turns and add to the same row | `include/ds41_decode_moe_lpt.cuh:2407` | never | One relaxed link, no barrier, no fence |
| `06-ready-count` | `red.async.release` counts, the reader waits for the full count | `include/ds41_decode_moe_lpt.cuh:3147` | never | Relaxed add or load, block scope |
| `08-send-credit` | Wait until the network card is done with a buffer, barrier, write to it | `include/ds41_z2b_mxfp8_cuda.cuh:611` | never | Relaxed load |
| `08-send-credit-vote-only` | The same with only a warp vote between | `ring.hpp:2588` | **possible** | Nothing, it is so as written |
| `09-doorbell*` | Data, system fence, `gpu_ready_seq` for the CPU | `ring.hpp:2640` | never | GPU scope, a plain store, no barrier |
| `10-arrival-flag*` | The card writes data, then a flag that a lane acquires | `ring.hpp:3385` | never | GPU scope, volatile without a fence, no barrier |
| `13-kernel-order` | One kernel writes, a later one reads | everywhere | never | A read before `griddepcontrol.wait` |
| `30-arrival-next-kernel` | A lane acquires the card's flag, its kernel ends, the next kernel reads the data | `ring.hpp:3385`, the wait kernels | never | Relaxed load, GPU scope |
| `31-credit-next-kernel` | A lane acquires the send credit, its kernel ends, the next kernel writes the buffer | the ring's stage kernels | never | Relaxed load |
| `32-status-beside-flag` | The CPU writes how a collective went, then that it is done | `cpu_done_seq` and `status` in `ring.hpp` | never | Relaxed load of the flag |
| `33-settings-on-first-use` | The first block copies settings and sets a flag for the others | `direct_mr_enabled` in `ring.hpp` | never | Relaxed store or load, no barrier |
| `34-fault-word` | A kernel and the CPU add to the same word | the fault word in `ring.hpp` | never | GPU scope: one of the two is lost |
| `14-flag-in-block` | One lane tells the others of its block to stop | the ring's wait kernels | never | Relaxed store |

NVIDIA's model doesn't promise that the ones marked **possible** work. That they have worked so far is the hardware's
doing. Nothing here ran on a GPU.

## Our kernels

| Tests | Pattern | Where | Outcome | What breaks it |
|---|---|---|---|---|
| `20-shared-array-barrier` | `SharedArray` written, `sync_threads`, read | `inverse_rms`, `find_faults`, `place_experts`, `mix_norm_quantize`, `mix_and_norm`, `find_bad_logits`, `mark_bad_drafts`, `choose_tokens` | never | No barrier |
| `21-block-atomic-count` | `BlockAtomicU32` set to 0, barrier, `fetch_add`, barrier, `load` | `count_experts` | never | Either barrier missing |
| `22-carry-next-kernel` | Data, barrier, position word, both read by the next kernel | `commit_carry`, `restore_carry` | never | A reader in the same kernel |
| `23-shared-bound` | `BlockAtomicI32` set, barrier, raised by some lanes and read by others | `choose_tokens` | never | No barrier. With plain reads, as in the C++, the bound may seem to fall, which does no harm |
| `30` to `34`, above | The same hand-overs as in the C++, with the same instructions or stronger | `kernels/ring` | never | |
| `24-rust-counter-acqrel` | Last-block counter with `DeviceAtomicU32::fetch_add(1, AcqRel)` | nowhere yet | never | `Relaxed` |

`verify` proves the first row for each kernel: no two lanes touch a `SharedArray` slot without a barrier between, and
all lanes reach every barrier. It also proves that lanes write to different places of a buffer, and, with our fork of
cuda-oxide, that the lanes of a warp meet at each shuffle, vote and reduction. It doesn't look at
the order of `Relaxed`, `Acquire` and `Release`, and gives no credit for a flag or a counter between blocks. As soon
as a kernel has one, it needs a test here. `tests/ptx` compares the order that each kernel asks for with that of the C++.

`34-fault-word-weak-scope` is what cuda-oxide makes of `SystemAtomicU32::fetch_or`: it drops the scope. Until our fork mends
that, a kernel that changes a word together with the CPU has `atom.global.sys` in `ptx_asm!`.

`kernels.txt` lists which instructions of each kernel order or share memory, by its PTX. After a build of the kernels,
`tests/litmus/kernels.py kernels/*/ds41_*.ptx` compares, and fails if a kernel has a new kind. Most have `ld.global.nc` for
buffers that they only read. Those are sound as long as nobody writes to such a buffer while the kernel runs.

Until 25 December 2026 the list only had the kernels of `core`. Now it has all 1,251. **Nobody has gone through those outside of
`core` and `ring` one by one**, to see that each hand-over in them is like one that is tested here. `tests/ptx` compares them with the C++, and that shows
that ours ask for the same order, not that this order is enough.

## What the tests take for granted

- A test is written by hand. Nothing proves that it matches the kernel. It has two to four lanes and one word of data.
- `membar.gl` is two rows, `fence.sc.gpu` and `fence.acq_rel.gpu`. The manual says that `membar` is `fence.sc` and
  that this is also a release and an acquire fence. Dartagnan's model file only counts `fence.acq_rel` as such.
- `bar.warp.sync` is a barrier for the lanes of that warp. Votes and shuffles order nothing. The manual says so.
- The end of a kernel is a release and the start of the next one an acquire, both at system scope. The same goes for
  an event between two streams and for `griddepcontrol.wait`.
- The CPU and the network card are a thread on another device that releases and acquires at system scope. That the
  card makes the data visible before the flag, and that the CPU's side is right on ARM, is not checked here. No tool
  covers both models at once.
- Not in either tool: `ld.global.nc` (`__ldg`), which has no place in NVIDIA's model at all, `cp.async`, `mbarrier`,
  proxies, stale L1 lines as such, and accesses of different sizes.

## The tools' own faults

- Dartagnan's model file lets a `red` followed by a fence acquire. The manual says since PTX 9 that it doesn't.
  `90-tool-red-then-fence` notes it. No pattern here depends on it.
- `90-tool-fence-sc-alone` notes the fault with `fence.sc`. If it changes with a new version, `membar` can be one row.
- `nvlitmus` as published ignores fences in release and acquire patterns, because a fence has no proxy. `Dockerfile`
  mends that line. Without the change, 3 of the 17 tests differ.

Both tools follow PTX 7.5. The memory model in the manual of PTX 9.5 has the same rules for everything used here.
