# The mover

The mover is the one process of each rank that calls foreign libraries: CUDA, and later RDMA and the disk. The engine,
which is in Rattle, starts it and talks to it through two pipes. The mover decides nothing. It gets an order, launches
the kernels in the right order, moves bytes, and answers. It takes the place of `src/runtime`,
`src/pack_vmm_loader.cpp`, `src/gpu_direct_ring.cpp` and the Engram's store of ds41-fast.

This is also the guide for those who port the rest. Paths of ds41-fast are those at the commit in `upstreams.json`.

## What is here

| File | What |
|---|---|
| `main.rs`, `pipe.rs`, `orders.rs`, `words.rs` | the pipes, the orders and the answers |
| `mover.rs` | `Loaded`, which has all that is on the GPU, and which function each order goes to |
| `device.rs`, `order.rs` | streams, events and graphs, and what each stream has waited for |
| `memory.rs`, `pages.rs` | buffers, pinned memory, and addresses that get memory slab by slab |
| `kernels.rs` | the kernels, and how a launch is prepared |
| `pack.rs`, `sha256.rs`, `weights.rs`, `model.rs` | the weights and their shapes |
| `work.rs`, `pass.rs`, `slots.rs` | the work of a pass, what the GPU knows of its rows, and what each slot has |
| `layers/` | a layer; `layers/mixes.rs` is the example for a port |
| `ring.rs` | what the ranks do together, as a trait |
| `layers/attention.rs`, `layers/experts.rs`, `passes.rs`, `drafter.rs`, `branches.rs`, `engram.rs` | not ported yet |
| `bin/traced.rs` | runs what is ported with the stand-ins of `tests/trace` |

An order for something that isn't ported fails with a message that says so, and the mover ends.

## Launching a kernel

```rust
let On { kernels, stream, .. } = on;
let program = &kernels.core.mhc;
program.mix_and_norm(
    stream,
    &*kernels.one(rows, 256, |shape| program.prepare_mix_and_norm(shape))?,
    &*stream.read(&self.streams, ..rows * 4 * HIDDEN)?.of()?,
    &mut *stream.write(&mut self.input, ..rows * HIDDEN)?.of()?,
    EPSILON,
)?;
```

- `cuda_module` makes `prepare_KERNEL` and `KERNEL` for each kernel with a `launch_contract`. They are safe to call: the
  first checks the block, and the second how the buffers' lengths relate. A kernel without a contract would need
  `unsafe`, and the mover has none for that.
- `kernels.one`, `two` and `three` take the blocks in each direction and keep what they prepared. `one_sharing` is for a
  kernel whose shared memory is given at the launch.
- `stream.read` and `stream.write` give a part of a buffer to one launch, and `.of()` changes the type of its elements.
  `stream.parts` gives several parts of one buffer. `stream.nothing` is for a pointer that is null in C++.
- Each of them also notes who uses the bytes. If another stream may still be at them and nothing waits for it, the
  launch fails and says which buffer it is. So a forgotten event is an error on every run, and not a race on some.
- The host can't read or write pinned memory while a copy may be at it: `Pinned::values` fails then.
- Weights are `Fixed`: nobody can write them any more, and nothing is noted for them.
- Name buffers, streams and events as ds41-fast does. The names are in the traces.

`unsafe` is only in `device.rs`, `memory.rs`, `pages.rs`, `pack.rs`, `weights.rs`, `pipe.rs` and `bin/traced.rs`. A port
of a phase needs none.

## How a crate of kernels has to look

`docs/kernels.md` has the rules under "The crate". In short:

- `src/lib.rs` instead of `src/main.rs`, without `fn main`. Modules, `cuda_module`s and the structs that kernels take are
  `pub`. The file ends in a `ds41_common::programs!` list, and `Kernels` in `kernels.rs` gets a field for the crate.
- A kernel with `domain = 2` takes `DisjointSlice<T, Grid>`. With `DisjointSlice<T>` it compiles and its PTX is right,
  but nobody can launch it. Nothing with `domain = 3` can be launched. `python3 tests/trace/launchable.py` finds both.
- A launch that `overlaps` in the trace needs `#[programmatic_dependent_launch]` at the kernel. Eleven kernels are
  launched both ways and have to be two, made by one macro. `tests/trace/default_variants.txt` has them.

A kernel that isn't ported yet gets a stand-in in `kernels/pending`, with the signature and the contract that the port
will have. It stops the GPU. Add a file for your part of the mover. When the port is there, delete the stand-in and
change the name of the crate at the launch.

## Checking a port without a GPU

`tests/trace` has stand-ins for `libcuda.so.1` that write down each call. `original.cu` runs ds41-fast's `Tp4Runtime` with
them, and `bin/traced.rs` runs the mover. `compare.py` compares the two traces line by line, with all arguments.

```sh
# In the container of `kernels/core/Cargo.toml`, with the tree of ds41-fast in ORIG.
tests/trace/build.sh ORIG OBJ OUT                       # stand-ins and the traced original, 8 minutes the first time
python3 tests/trace/fake_pack.py ORIG/src/pack rank0.ds41 0   # see its help; the file is sparse
tests/trace/run.sh OUT OBJ rank0.ds41 cpp.txt           # about a minute
(cd mover && cargo oxide build --arch sm_121a)
tests/trace/run.sh OUT OBJ rank0.ds41 rust.txt mover/target/release/traced
python3 tests/trace/compare.py cpp.txt rust.txt [--phase REGEX]
python3 tests/trace/failures.py out.txt tests/trace/run.sh OUT OBJ rank0.ds41 OUT mover/target/release/traced
python3 tests/trace/orders.py out.txt rank0.ds41 tests/trace/run.sh OUT OBJ rank0.ds41 /dev/null mover/target/release/mover
(cd mover && RUSTC_BOOTSTRAP=1 cargo test --lib)
```

To port a phase:

1. Look at its lines in the trace of ds41-fast, and at its functions in `tests/trace/default_lines.txt`. That file has
   the lines of `src/runtime` that ran. Port those and leave out the others. The list only knows the phases of
   `original.cu`. If the engine can reach a line in another way by default, add a phase there first.
2. Write it, and add the phase to `bin/traced.rs` with the same name.
3. Write `tests/trace/same/YOURS.py`. `same.launch` says how a launch of the C++ kernel looks here, with each slice as its
   buffer and its length. A launch without such a rule is compared by its buffers only, and `compare.py` says so.
4. Say with `same.covers` which lines of a phase are ported. When all are, take it out.
5. Where the port differs on purpose, say it with `same.only`, `same.anywhere`, `same.host` or `same.name`, with a reason.

A line of a copy from the host ends in a digest of the bytes, so what goes to the GPU is compared too. What kernels
compute isn't: `tests/ptx` compares that for each kernel.

`failures.py` lets the first, the middle and the last call of each kind fail. After that the mover may only clean up, and
it has to end with status 1 and a message. `orders.py` does the same through the pipes, and sends messages that are none.

## The pipes

Orders come in through the standard input, and answers go out through the standard output. Whatever a library prints goes
to the standard error. A message is two words, its kind and how many words follow, and then these. All words are `u32`,
the low byte first. There may be 2^24 of them.

The mover answers each order before it reads the next one. An order that isn't exactly what `orders.rs` writes is
refused. After any error the mover answers `Failed` and ends with status 1. If the engine goes away, it ends too.

In the tables, `x*` is a list: how many there are, and then each. A text is its length in bytes, and then the bytes,
filled up with zeros to whole words. A 64-bit number is its low word and its high word. "None" is `0xffffffff`.
`sample` stands for `seed (2 words), temperature (bits of a float), top_p (the same), top_k`.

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

| Kind | Answer | Words |
|---|---|---|
| 1 | `Done` | |
| 2 | `Full`: no memory for these slabs, and nothing has changed | |
| 3 | `Tokens` | token*, or none where a row had numbers that aren't any |
| 4 | `Drafts` | token*, how sure (bits of a float)* |
| 5 | `Failed`, the last one | text |

The last list of `Run` is the message of `share/src/lib.rt` as it is: rank 0 writes it for all ranks, and each engine
passes it on. It has the rows, the tokens and the pages. The kinds of answers and orders from 32 on are for what is left:
the ring's set-up, images, and masks for grammars.

Rules for the engine that follow from this:

- It chooses slots, pages and slabs. It maps a slab on all ranks or on none: if one says `Full`, the others unmap it.
- The tables of a slot are always those of its last pass, on both sides. `Reset` doesn't clear them, and neither does
  `Cut`: a row only reads pages before its own position.
- What several ranks have to agree on is asked by the engine. The mover only checks the ring's health.

## What is settled

A switch of ds41-fast that is off by default isn't ported, and one that is on is the code. The settings are those of
`scripts/cluster_4x_start.sh`: four ranks, 64 slots, 20,971,520 tokens of compressed entries, up to 16384 rows in a pass.

- **On, and now the only way:** `BATCH_INVARIANT_EXACT`, `KV_VMM`, `KV_PACKED_ONLY`, `CUDA_GRAPH`, `TC_DECODE_GEMV`,
  `DECODE_FUSED`, `DECODE_MOE_OPT`, `DECODE_DIRECT_MR`, `DECODE_M32_FAST`, `DECODE_M64_FAST`, `DECODE_M192_FAST`,
  `LONGCTX_OPT`, `LONGCTX_SHARED_IDX`, `LONGCTX_CERT_PRUNE`, `CSA2_SHARED_BIGM`, `ENGRAM_GATE_FAST`, `WIDE_SH`, `L2PF`,
  `L2PF_WINDOWS` (31), `L2PF_W1_WQB_TAIL`, `RING_WAIT_L2PF`, `EARLY_WORK` (31), `ATTN_FUSE_RING_COMMIT`,
  `KV_WRITE_SIDE_STREAM`, `MHC_SIDE_STREAM`, `MHC_SHARDED`, `MHC_BEHIND_AR`, `PDL_FUSED_EPILOGUE`, `C1_MOE_PDL_REDASYNC`,
  `LPT_WORMHOLE`, `WORMHOLE_ROCE`, `Z2B_MXFP8` with all its parts, `LMHEAD_G16`, `LMHEAD_PDL`, `GRAPH_RING_ARGMAX`,
  `CERT_P17C`, `CERT_INT8_IN_BINV`, `L39_PREFILL_TAIL_TRIM`, `PREFILL_ATTN_OPT`, `PREFILL_SUPERBATCH`, `PREFILL_MHC_P13E`,
  `PREFILL_W2_P13E`, `PREFILL_MHC_SKIP_H4B`, `PREFILL_MHC_DIRECT_MOE_AG`, `PREFILL_MOE_HYBRID_W1W3`,
  `PREFILL_HYBRID_16K_W1W3`, `PREFILL_W1W3_PIPE_SINGLE`, `PREFILL_SWA_BOUNDARY_AG`, `FORCE_PREFILL_FAST`, `SP_WO_A2A`,
  `PP_FUSE_P43B`, `PF_SCRATCH`, `DSPARK_WIN_KV`, `DSPARK_INT8_HEAD`, `DSPARK_MTP2_DEMAND_PRUNE`, `DSPARK_GRAPH`,
  `DSPARK_RING_GRAPH`, `DSPARK_BODY_OPT`, `DEFER_DSPARK_SEED`, `BV_GPU_MERGE`. All have `DS41_` in front.
- **Off, and not ported:** `DSPARK_INT4_HEAD`, `DSPARK_SVD_HEAD`, `DSPARK_HEAD_G16`, `CERT_SPLIT_*`, `CERT_HI4_LOW_M`,
  `PB_CERT_BV`, `GATE_SEP`, `ATTN_SERIAL3_M16`, `RING_WAIT_L2PF_SKIP_WHEN_MHC_DEFERRED`, `PREFILL_W2_L2PIN`,
  `W2_L2_BUDGET_MIB`, `PREFILL_W1W3_M96`, `PREFILL_W1W3_P16A`, `PREFILL_DISCARD_L2`, `PREFILL_PAIRED_32K_W1W3`,
  `W2_ZIPF_INTERLEAVE`, `W2_DIRECT_MR_CDFP16`, `CDFP16_RS`, `WORMHOLE_LOW_M`, `GRAPH_NODE_PRIO`, `DECODE_BLOCKING_SYNC`,
  `SYNC_OVERLAP_AUTOSEED`, `SYNC_ASYNC_CKPT`, `C1_GPU_PIPELINE`, `ENGRAM_STALL_LOG`, `SAM_SOFT_PRIOR`, `OCO_*`,
  `PROPOSAL_CALIBRATE`, `L20_CKPT`, `EAGLE3`, `GLP`, `NVME_KV`, and images by RDMA. The fast weights of the drafter
  (`HFD`) are on, but ds41-fast turns them off itself for 64 slots.
- **An argument of `Load`:** the checksums of the pack, the most rows of a pass, the pages, and the pages of a slab.

In the trace of the default launch these have no part either: cuBLASLt, `forward_prefill_pingpong_range`,
`forward_tokens_paired_32k`, and `verify_dspark_block_distributed`. Together they are 7,000 lines.

## Different on purpose

- One block has what a pass knows of its rows, also for more than 192 of them, and the windows of these come from pinned
  memory. ds41-fast has a buffer for each kind, and a vector.
- All new entries of the page tables are sent before the pass. ds41-fast sends those of a layer when it comes to it.
- Checkpoints are in pinned memory, which is used again.
- Page tables aren't cleared when a slot starts over.
- Buffers for `-1` are filled once, and not first with zeros.
- Buffers aren't freed at the end. The process ends, and the driver takes them.
- The device isn't waited for as a whole. The mover waits for its streams.

## What is left

Five packages, which can be worked on at the same time. Each has its own files here, in `kernels/pending/src` and in
`tests/trace/same`. In shared files each only adds lines: a phase in `bin/traced.rs`, a module in
`kernels/pending/src/lib.rs`, and a crate in `kernels.rs`. "Lines" are those that are code and ran, of all that are code.

| Package | Files here | From `src/runtime` | Lines | Compare |
|---|---|---|---|---|
| 1 Attention | `layers/attention.rs`, `layers/attention/` | `25_attention`; `run_kv_source_write` and `_impl` of `24_engram_kv_write`; `23_cqsp_comm` | 1,040 of 1,780 | attention's launches in all `prefill_*` and `decode_*` |
| 2 Experts | `layers/experts.rs`, `layers/experts/` | `26_moe` | 450 of 950 | those of the experts in the same phases |
| 3 Passes and the head | `passes.rs`, `passes/`, `layers/mod.rs`, `layers/mixes.rs` | `29_decode_forward`, `27_layer_forward`, `27b_prefill_slice`; the first 270 lines of `28_prefill_pingpong`; `prewarm_*` of `22_init_lifecycle`; `sample_*` of `35_slot_state` | 1,800 of 3,700 | whole phases, `warm`, `sample` |
| 4 Drafter | `drafter.rs`, `drafter/` | `30_dspark_window`, `31_dspark_body`, `32_dspark_draft`; the three setters of `33_verify`; `stage_dspark_seed` and what it calls of `37_early_work` | 1,150 of 4,300 | `draft_*`, and the seeds at the start of `decode_*` |
| 5 Slots and Engram | `branches.rs`, `slots.rs`, `engram.rs`, `engram/` | `21_kv_pool` without the pool itself; `arm_prefix_resume` of `35_slot_state`; `run_engram_layer` of `24_engram_kv_write`; the rest of `37_early_work` | 600 of 1,000 | `verify_*`, `fork`, `resume`, and the Engram's lines in all passes |

Notes for them:

- `init` of `22_init_lifecycle` is mostly buffers. Each package makes its own in its `new`. That is also where the second
  forms of the weights are made that only it uses: `z2b` for `wo_b`, `wq_b` and `wo_a` (1), for the shared `w2` and the
  tables of `build_w2_table` (2), the INT8 head (3), and the drafter's heads (4).
- 1 and 2 have a form for a few rows, one for prompts of up to 640 rows, and one in which the ranks share the rows.
  Start with `prefill_100`: it has no graph and no fused ends. `Layers::run` is written for it.
- 3 owns the graphs. `Stream::capture` takes the other streams that wait for events in it, since CUDA then captures them
  too. Decode passes are cut into three graphs, so that the Engram's rows may come in between.
- 3 and 4 use the ring's fused sums, which mix the streams too: `sum_mix` and `sum_mix_draft` in the trace. `Ring` has no
  method for them yet. Whoever comes first adds them, with a line in `Told` of `bin/traced.rs`.
- Some kernels read the ring's own memory, `ring_control` and `ring_state`. `Ring` has to give these out as views.
- Only `rt_moe_decode_w1w3_lpt_redasync_kernel` signals an event while it runs. cuda-core has no launch for that. A plain
  event after it is right, but it waits longer (2).
- `embed_tokens` of `kernels/core` doesn't clear `d_comp_topk_n` and `d_cand_count`, and `rt_embed_mhc_init_kernel` does.
  Either 3 clears them with fills, or the kernel gets them back.
- `Slots::send` copies pages that two slots share. Nothing in the trace of ds41-fast does that in a pass, so it is only
  checked through the pipe (5).

Beside `src/runtime`, and in none of the packages: the ring (`src/gpu_direct_ring.cpp`, 4,009 lines,
`include/ds41_wormhole_roce.*`, 3,732, and the connections of `src/engine/06_cluster_mesh.cuh`), the Engram's store
(`include/ds41_engram_*.hpp`, about 7,400), and images. The Rattle side of the pipes is also missing.
