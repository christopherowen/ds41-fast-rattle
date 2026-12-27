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
| `24-rust-counter-acqrel` | Last-block counter with `DeviceAtomicU32::fetch_add(1, AcqRel)` | every counter of the last block, in `draft_body`, `draft_head`, `moe` and `streams` | never | `Relaxed` |
| `01-counter-fence-both-sides` | Relaxed counter, and every lane has a full fence before and after | `choose_blocks` (`attention/src/top_keys.rs`) | never | `acq_rel` fences |
| `03-last-rings-doorbell`, `09-doorbell` | Data, system fence, the bell of the slot or wave | `Slot::ready` and `Slot::wave_ready`, in each crate with a ring | never | GPU scope, no fence, no barrier |
| `04-flag-between-blocks`, `05-ticket-*` | A flag or a turn for each part of a row, `Release` and `Acquire` | the experts and what adds up their results: `turns`, `arrived`, `READY` in `moe`, `prefill` and `draft_body` | never | One relaxed link, no barrier, no fence |
| `14-flag-in-block` | One lane tells the others of its block to stop | `stop` in `ring` and `streams` | never | Relaxed store |
| `09`, `32` and `34`, above | The request for experts from the disk, the CPU's answer, and the fault word | `doorbell_*` in `moe` | never | |

`verify` proves the first row for each kernel: no two lanes touch a `SharedArray` slot without a barrier between, and
all lanes reach every barrier. It also proves that lanes write to different places of a buffer, and, with our fork of
cuda-oxide, that the lanes of a warp meet at each shuffle, vote and reduction. It doesn't look at
the order of `Relaxed`, `Acquire` and `Release`, and gives no credit for a flag or a counter between blocks.

`tests/ptx` does. In every byte test it follows what each lane may know of the others by this model, and fails if a lane reads or
writes what it needn't have seen yet. It also knows which bytes the card and the CPU hand on with which flag. That is one run of
the kernel itself, with real arguments, and the tests here are all orders of a small part of it. So each covers what the other
can't, and a new kind of hand-over needs a test here too.

`34-fault-word-weak-scope` is what cuda-oxide makes of `SystemAtomicU32::fetch_or`: it drops the scope. Until our fork mends
that, a kernel that changes a word together with the CPU has `atom.global.sys` in `ptx_asm!`.

`kernels.txt` lists which instructions of each kernel order or share memory, by its PTX. After a build of the kernels,
`tests/litmus/kernels.py kernels/*/ds41_*.ptx` compares, and fails if a kernel has a new kind. Most have `ld.global.nc` for
buffers that they only read. Those are sound as long as nobody writes to such a buffer while the kernel runs.

All 1,251 kernels were run with that check on 25 December 2026. It found some whose lanes only had a shuffle or a vote where a
barrier has to be, as in `08-send-credit-vote-only`, one relaxed counter of the last block, and fault words that several blocks
wrote plainly. All of them are mended.

`tests/ptx/weaker.py` takes out one ordering instruction at a time and lists those that no test misses. It ran over all
kernels that order something for 13 hours, until 26 December. In 1,163 tests it took out 9,549, where one counts in each test that
reaches it. 7,273 were missed at once, so the tests see these at work. The others are 2,215 different ones:

| What no test misses | How many |
| :--- | ---: |
| Acquires, most of them of a flag that says nothing about other data | 666 |
| Fences, 126 of them only since another one beside them does the same | 555 |
| Barriers of a block | 497 |
| Releases | 263 |
| Barriers of a warp | 135 |
| `mbarrier`, a barrier in shared memory | 99 |

An instruction in this list can be one too many, or one whose case no test has. The first costs a little time, and the second
is a gap in the tests. Ten of the 108 parts were cut after four hours, all of them of `moe` or `prefill`, so a few kernels with
many sizes aren't in it.

On 26 December the acquires, the releases and the fences were gone through, in groups:

| Which | How many | Why no test missed them |
| :--- | ---: | :--- |
| Acquires of the CPU's fault word, and of the GPU's own | 392 | They only say whether to go on. Nothing else is read because of them |
| Acquires of the ring's settings | 93 | Only one block ever copies them, and it is there when it reads them |
| Acquires of the claim of a credit | 51 | Who has it says nothing about what is there. The credit itself does |
| Acquires of a slot's flags and of the count of credits | 67 | **A gap**, for the drafter: its tests didn't tell the detector what the card had read. In ten kernels that wait for waves it is the CPU's word that one is done, and in `up_*` a count that only the first block looks at |
| Acquires of a turn, before anybody waits for it | 24 | The compiler makes one look of its own before the loop, and in no test has the turn changed by then. The one in the loop is the same line of the source, and a test misses that |
| Releases of a slot that is ready, after a system fence | 85 | The fence does it already |
| Releases of the GPU's own fault word and of the ring's settings | 92 | As with the acquires |
| Releases of a bell without such a fence | a few | **A gap**: a kernel that rang without an order rang no bell for the detector, and nothing was said |
| Fences right before a barrier of the block | 118 | ds41-fast has the same ones there |
| Fences before a release for the CPU or the card | 77 | The release does it already |
| Fences on one side of a counter | 69 | Another one beside them does the same, or the block had no work |
| Fences after a fault was noted | 55 | The CPU reads that word when the kernel has ended |

Both gaps are closed. A third rule came with them: what a block reads as an atomic with no order before it has to be on a list
with a reason (`tests/ptx/loose.txt`). The numbers above are from before that. In the groups are most of them and not each one.

With the three rules, all crates but `moe` and `prefill` ran again later on 26 December. In 812 tests 7,037 instructions were
taken out. No test misses 1,531 different ones, where it was 1,608 of the same crates before:

| | Before | With the three rules |
| :--- | ---: | ---: |
| Acquires | 560 | 529 |
| Releases | 185 | 166 |
| Fences | 374 | 365 |
| Barriers of a block | 370 | 370 |
| Barriers of a warp | 119 | 101 |

So the tests now see the acquires of the slot's flags in the drafter's kernels, and the releases of the credit. Of the 64-bit
ones, the acquire of the claim is left there, which is in the third group above, and in `last_layers_16_to_ring` and
`last_layers_32_to_ring` also the credit's own. That is this check's doing: it runs one block after another, and there the first
one has done all tasks before the others begin. With `JOBS=4` it notices them.

Some barriers of a block are of the first kind. One lane clears a word, and after a barrier the others set bits in it.
If a kernel is made for one draft only, then it is the same lane that does both, and nobody needs the barrier. ds41-fast
has it there too.

There are no more barriers than in ds41-fast on the whole. On 26 December both programs ran 2,326 cases of 1,236 kernels,
and the interpreter counted how often a block stops at one. That was as often in 1,937 cases, less often here in 281,
and more often in 108. In most of these it is one stop more. The greatest differences are in `multiply_q_and_kv_16` (20
instead of none), in `tide_8_early` and `tide_16_early` (19 instead of 9) and in `attend_4_early` (20 instead of 12).
What a stop costs on a Spark wasn't measured.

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
