# The Engram's store

Layers 1 and 14 look up rows in a large table each. This file says what of ds41-fast's store a default run reaches: no
`DS41_*` variable is set, `front/src/main.rs` has the defaults of `CliConfig`, and the model runs on four Sparks. Each
switch was followed to the value in the code. Paths are at commit `d29e908`, and `store` is
`src/engine/07_engram_store.cuh`.

The rules are in the Rattle package `engram`, and what moves bytes is in the Rust crate `mover-engram`.

## What a lookup is

- A row of a pass is found by its token and the three before it. 2 stands for a token before the first one, and nothing
  counts that is before an image. `mover/src/engram/fours.rs` makes these.
- Each layer looks up 24 rows for that. The table's rows have 264 bytes: 256 numbers in fp8, and a scale for each 32.
  Layer 1's table has 384,006,168 rows, and layer 14's 384,016,682.
- Each rank has a part of both tables on its disk. It reads the rows that it has, and the ranks exchange them.
- The GPU makes 6144 numbers in bf16 of the 24 rows.

## On by default, and ported

| Part | Where | Switch, and its default |
|---|---|---|
| The hash of the released model, and the checks of its file | `include/ds41_engram_hash_exact.hpp` | `DS41_ENGRAM_LEGACY_HASH` off |
| Which rank has a row, and where: a quarter each | `store:292`, `store:1675` | none, for files without a header |
| The same with a header that gives whole heads to ranks | `include/ds41_engram_hot_cache.hpp:2023` to the end | none, the file says so |
| Rows in pages of 4 KiB, 15 each | `include/ds41_engram_hot_cache.hpp:105` | none |
| The cache in memory: the rows that were used last | `include/ds41_engram_hot_cache.hpp:563` | `DS41_ENGRAM_CACHE_MIB` unset, so its size comes from the free memory |
| The cache's size | `include/ds41_engram_prewarm.hpp:379` to `:540`, `store:426`, `src/engine/14_c_api.cuh:638` | `DS41_ENGRAM_SAFETY_FLOOR_MIB` unset: 9216 stay free, and up to 4096 for slabs that have no memory yet (`DS41_KV_VMM_ENGRAM_RESERVE_MIB`). The cache is made last, when the runtime has its memory. Its index is part of the size |
| Pages of one batch joined into longer reads | `include/ds41_engram_uring.hpp:2088` | `DS41_ENGRAM_COALESCE` on, with gaps of 1 page |
| Several readers for many rows of layer 1 | `include/ds41_engram_read_rings.hpp` | `DS41_ENGRAM_READ_RINGS` 4 |
| A thread for each layer that reads before the GPU needs the rows | `store:3101` | `DS41_ENGRAM_PREFETCH` on |
| Layer 14's reads wait for layer 1's | `store:3170` | `DS41_ENGRAM_PRIO_L1` 2 |
| Rows of tokens that the drafter has just proposed | `store:747`, `store:2863`, `include/ds41_engram_draft_prefetch.hpp` | `DS41_ENGRAM_DRAFT_PREFETCH` on |
| Rows of a prompt's next chunk, from 128 tokens on | `store:1113`, `store:3980` | `DS41_ENGRAM_LOOKAHEAD` on |
| Rows of the prompt that comes next, while the last chunk of another one runs (since v0.18.0) | `include/ds41_engram_queue_lookahead.hpp` | `DS41_ENGRAM_QUEUE_LOOKAHEAD` on |
| A prompt's rows set aside while others decode | `store:1237` to `:1322` | `DS41_PREFILL_SLICE` on, since `DS41_PREFILL_SLICE_ADAPTIVE` is |
| All ranks get all rows: passes of less than 640 rows | `store:2558`, `src/engine/06_cluster_mesh.cuh:1784` | `DS41_ENGRAM_DECODE_COMPACT_ROCE` on |
| Each rank gets the rows of its quarter: prompts from 640 rows on | `store:2302`, `store:3023`, `src/engine/06_cluster_mesh.cuh:1655` | `DS41_ENGRAM_SPARSE_A2A` on, `DS41_SP_MIN_M` 640 |
| The GPU makes bf16 of the rows | `store:112` | `DS41_ENGRAM_GPU_DEQUANT` on |
| Rows go straight into what is sent | `store:2302` | `DS41_ENGRAM_DIRECT_DST` on |
| The threads run on CPUs 7 and 8 | `store:3101` | `DS41_ENGRAM_PF_PIN` on |
| A read now and then, so that the disk doesn't sleep | `store:405` | none, see `mover-disk` |
| Buffers are written once at the start | `store:574` | `DS41_STARTUP_PRETOUCH` on |

`docs/running.md` of ds41-fast makes the files with `pack/export_aux_tables_1214.py --split-engram`. Those
have no header, so each rank has a quarter of the rows. `scripts/rebalance_engram_shards.py` makes the ones with a
header. Both can be read here, since the file itself says which it is.

A file without a header doesn't say whose it is. The exporter writes the SHA-256 of each whole file into
`engram_manifest.json`, under the file's name, and nothing about single rows. So only reading a whole file shows that it
has the right name: `sha256sum` on each rank, once after copying. Files that were given a header aren't in the manifest,
but the header names their rank.

`DS41_FORCE_PREFILL_FAST` is 15 by default. Its bit 16 would let ranks share prompts from 256 rows on, and it isn't set.

## On by default, and done in another way

| Part | Where | What is here instead |
|---|---|---|
| The exchange of a decode pass runs in the threads that read: `DS41_ENGRAM_ASYNC_ROCE` | `store:3343` | The rows are exchanged when the pass fetches them. By then the GPU has layer 0 to do, or layers 1 to 13 |
| Several threads look into the cache: `DS41_ENGRAM_PAR_CACHE` | `include/ds41_engram_hot_cache.hpp:1183` | Each layer's thread has a cache of its own, so nobody waits for a lock |
| The cache has 16 parts with a list each | `include/ds41_engram_hot_cache.hpp:563` | One list for each layer. Layers 1 and 14 have no part in common there either |
| Drafted rows go into a small table first: `StepPrefetchCache` | `include/ds41_engram_draft_prefetch.hpp:248` | They go into the cache, as they do there in the end |
| The next chunk's rows go into the staging memory | `store:3980` | They go into the cache too, so the chunk finds them there |
| A paused prompt's buffers are swapped: `ParkedBatch` | `store:4176` | Prompts and decode passes have buffers of their own |
| Rows are compared with the last batch, so that it isn't begun twice | `store:864` | A pass is begun once |

## Off by default, or never reached, and left out

| Part | Where | Why not |
|---|---|---|
| The table in the released `safetensors` files, `parse_safetensors_tensor_offsets` | `store:35`, `store:319`, `store:2126` | `DS41_ENGRAM_DIR` is unset, and it is the only caller |
| The CPU makes bf16 of the rows: `host_ue8m0_to_float`, `host_fp8_e4m3_to_float`, `dequant_row_to_bf16` | `store:15`, `store:29`, `store:1578` | `DS41_ENGRAM_GPU_DEQUANT` is on. The kernel is `decode_rows` in `kernels/streams` |
| Gathers of bf16 rows with zeros for those that others have | `store:2228`, `store:2615` | They need `DS41_ENGRAM_GPU_DEQUANT=0`, `DS41_ENGRAM_SPARSE_A2A=0` or `DS41_ENGRAM_DECODE_COMPACT_ROCE=0` |
| One gather for both layers of a decode pass | `store:3515` | `DS41_ENGRAM_FUSE_DECODE` is unset, and `DS41_GRAPH_ENGRAM_SPLIT` is on |
| The exchange of a prompt in the threads: `arm_async_prefill_roce` | `store:1086` | `DS41_ENGRAM_ASYNC_ROCE_PREFILL` is off |
| Two chunks of 16,384 at once: `start_prefetch_paired` | `store:1025` | `DS41_PREFILL_PAIRED_32K_W1W3` is off |
| Rows for a draft that a GPU pipeline has queued: `start_c1_prefetch` | `store:1416` | `DS41_C1_GPU_PIPELINE` is off |
| A hash that finds its constants itself: `init_hash_constants` | `store:1522` | `DS41_ENGRAM_LEGACY_HASH` is off |
| A run without tables | `store:187` | `DS41_ALLOW_NO_ENGRAM` is off |
| A line for each slow read: `Recorder` | `include/ds41_engram_stall_log.hpp` | `DS41_ENGRAM_STALL_LOG` is off |
| The read that keeps the disk awake moves through the file | `include/ds41_engram_stall_log.hpp:40` | `DS41_ENGRAM_KEEPALIVE_ROTATE` is off |
| Checksums of cached rows | `include/ds41_engram_hot_cache.hpp:170` | `verify_integrity` is false in `store:470` |
| Rows that stay in the cache for ever: `StaticZipfHotTable` | `include/ds41_engram_hot_cache.hpp:297` | Its budget is 0 in `store:467` |
| A fetch of rows that nobody has begun | `store:3831` | Only with `DS41_ENGRAM_PREFETCH=0`, or if the rows differ from those of the batch. Here that is an error |
| Counts and times | `StepProfileStats` | `DS41_PROFILE_STEP` is off |

`include/ds41_engram_dedup.hpp` is on by default. It is about what the GPU multiplies, so it is in
`mover/src/engram/fours.rs`.

Nothing in `src/` calls these: `HotBucketTracker`, the list of hot rows and its file, `plan_sorted_lba_prewarm_spans`
and `execute_sorted_lba_prewarm`, `EngramDequantLut`, `PreDequantBf16RowCache`
(`include/ds41_engram_prewarm.hpp:555` to the end), `clamp_engram_cache_mib`, `resolve_and_fetch_batch` and
`build_packed_page_plan` (`include/ds41_engram_hot_cache.hpp`), and stripes of reads by deadline
(`include/ds41_engram_uring.hpp:2141`).

## What isn't part of the store

- What a drafted token is worth: the engine asks for at most 2 drafted tokens of each stream if there are 12 or more,
  and 3 from 6 on (`select_draft_pf_k_cap`). It asks for layer 14's rows only if there is one stream. `drafts` in the
  package `engram` has these numbers. The mover's trait has no way to ask for a single layer, so both are read, layer 14
  last.
- Which chunk comes next: `Waits::soon` in the package `turn`. The engine sends its tokens with the order `Ahead`, before
  the chunk that runs first.
