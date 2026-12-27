# TP1–TP4 Parity Plan: `spark-ds41f-rattle` vs `ds41-fast` v0.19.0

## 1. Repository Baselines & Upstream Status

| Repository | Local Path | Commit / Tag | Notes |
| :--- | :--- | :--- | :--- |
| `christopherowen/spark-ds41f-rattle` | `/Users/cmitov/dev/rattle-tp-parity` | `1a4412d9` (`origin/main`, `origin/to-v0.18`) | Clean working clone; local `main` base for worktrees |
| `knapcio/ds41-fast` | `/Users/cmitov/dev/ds41-fast-v0.19.0` | `471610f` (tag `v0.19.0`) | Read-only shallow reference clone |

### What Is ALREADY Merged on `spark-ds41f-rattle` `origin/main` (`1a4412d9`) — DO NOT DUPLICATE

Upstream `spark-ds41f-rattle` is already aligned to `ds41-fast` v0.18.0 for **TP4 switched** (and partial TP4 switchless `ring4`), plus early TP2/paging scaffolding:

1. **TP4 Core & Engine (`.rt` / `.antt`):**
   - `rounds/` + `mover-ring/src/rounds.rs`: TP4 switched + switchless `ring4` schedule (4 ranks, `RANKS=4`, `ROOM=37_748_736`, `AREA=12_582_912`).
   - `cards/` + `mover/src/cards.rs`: **already supports `Ranks::Two` and `Ranks::Four`** (PR #28, commit `168804be`/`06d7dfc3`). Does NOT yet support `Ranks::One` (TP1 no-RDMA) or `Ranks::Three` (TP3 ring/switched).
   - `links/`, `crew/`, `ranks/`, `wire/`, `share/`, `lead/`, `engine/`: proved for 4 ranks; need generalization to `world_size in 1..=4`.
   - `plan/`, `order/`, `pool/`, `admit/`, `resume/`, `store/`, `accept/`, `serve/`, `weave/`, `cut/`, `turn/`, `step/`, `slabs/`, `begin/`, `forwards/`, `stage/`, `drive/`: proved scheduling/KV/prefix/accept core.
   - `copies/`, `shares/`, `chances/`, `tree/`, `earns/`, `habits/`, `drafts/`, `misses/`, `alone/`, `guesses/`: proved speculative drafting & prompt-lookup rules (TP4-centric cost tables; no NVMe-aware `DYNAMIC_K`/`KNAPSACK_K`/`DEAD_ROWS_TAU` or TP2 `C1_PLD_MAX_K=8`).
   - `reads/`, `engram/`, `shelf/`, `label/`, `recall/`: proved disk read splitting (`evictions`, `outside`, `place`), Engram balanced sharding, and NVMe KV shelf.
2. **Early Paged Expert Scaffolding (already on `origin/main` — extend/replace, do not re-create from scratch):**
   - `mover/src/pack.rs`: `Pack::load_resident` & `ExpertFile` already exist.
   - `mover/src/weights.rs`: `Weights::load_paged` & `PagedExperts` already exist.
   - `mover/src/experts.rs`: `ExpertPool` (host-side LRU cache with `#[cfg(feature = "parallel-expert-reads")]` up to 6 experts, PR #30 `643441b5`).
   - `mover/src/layers/experts/paged.rs`: `PagedShort` — **only works for `1..=3` prompt rows, hardcodes `INNER == 576` (TP4 width), calls `stream.finish()` every layer even on cache hits, and rejects `device.recording()` (blocks CUDA graphs)**.
3. **Mover TP4 Fast Paths (already on `origin/main`):**
   - `mover/src/passes/graphs.rs`: `Graphs` CUDA graph cache (`MOST=192`, `RARE=2`, canonical decode buckets).
   - `mover/src/passes/decode.rs` & `mover/src/passes/prompt.rs`: TP4 batched decode (3 graph segments split at Engram layers 1 and 14) and TP4 batched/split prefill (`Form::Few`, `Many`, `Blocks`, `Two`, `Fourths`).
   - `mover/src/engram/early.rs`: `Early` side-stream async Engram prefetch & L2 weight prefetch for TP4.
   - `mover/src/cublaslt.rs`: dynamic `libcublasLt.so.13` FP8/BF16 batched prefill matmul wrapper.

### Unmerged Upstream Branches to Watch Before Final Rebase/Merge
Upstream has unmerged `origin/port/*` WIP branches (`origin/one-spark-weights`, `origin/port/two-ranks`, `origin/port/paged-width`, `origin/port/expert-pages`, `origin/port/optional-ranks`, `origin/port/wide-wo-a`, `origin/port/grammar-*`, `origin/port/scored-*`). Before any future upstream pull/rebase, inspect `git fetch origin && git log HEAD..origin/main --oneline` so we rebase cleanly without reverting upstream fixes.

---

## 2. Local Toolchain & Verification Strategy

Inspected on this host (`aarch64-apple-darwin`, macOS):

| Tool | Status | Notes |
| :--- | :--- | :--- |
| `cargo` / `rustc` | **Installed:** `cargo 1.99.0`, `rustc 1.99.0` (`stable`, `1.96.1`, `1.99.1` toolchains) | `aarch64-apple-darwin` target active |
| `bazel` / `bazelisk` | **Not installed** | `MODULE.bazel` requires x86-64 Linux + local `../rattle/rattle` (`anthropics/rattle` @ `3237c149`) |
| `rattle` / `rattlec` / `AnTT` | **Not installed** | `.rt` and `.antt` proofs cannot be machine-checked locally; must strictly conform to repo syntax/semantics and be audited line-by-line by `@verifier` |
| `cuda-oxide` (`kernels/target/cuda-rust`) | **Not checked out locally** | `mover/` depends on `../kernels/target/cuda-rust/cuda-{core,device,host}` (Linux CUDA/SM121a build) |
| `mover-common`, `pictures` | **`cargo test` PASSES natively on macOS** | Pure portable Rust |
| `mover-ring` | **10 macOS compile errors** — ALL in `src/cpu.rs` (`libc::cpu_set_t`, `sched_*affinity`) | Gating `cpu.rs` Linux syscalls with `#[cfg(target_os = "linux")]` enables full native `cargo test` on macOS |
| `mover-disk` | **9 macOS compile errors** (`O_DIRECT`, `posix_fallocate`, `MAP_POPULATE`, `SYS_io_uring_*`, `statvfs` u32/u64) | Gating Linux-only syscalls enables portable `cargo test` on macOS |

### Mandatory Local Verification Rule for Authors
Because `mover/` requires `cuda-oxide` (unavailable on macOS) while pure-Rust crates compile and run tests natively on macOS:
1. **Every author MUST place all TP1–TP4 core logic, state machines, schedulers, numerical/ring simulators, and differential tests in their owned portable Rust crate** (`mover-ring` for `tp-collective`, new `mover-paging` for `tp-paging`, new `mover-exec` for `tp-exec`) so `cargo test` executes and passes 100% locally on macOS **and** Linux.
2. **Every author MUST also update their assigned `mover/src/...` integration files** to wire the new TP1–TP4 paths cleanly (eliminating host `stream.finish()` in hot hit/collective loops, `!recording()` blockers, `m <= 3` bottlenecks, and serial `swap_other()` loops), keeping them strictly syntax-clean and consistent with `mover`'s types.
3. **Every author MUST write complete Rattle (`.rt`) + AnTT (`specs/*.antt`, `proofs/*.antt`, `BUILD.bazel`) packages** following the exact conventions of `rounds/`, `cards/`, `reads/`, `accept/`, and `drafts/` (no `sorry`, no `admit`, no extra axioms, explicit total functions `#![total(derives)]`, `#[total]`, `ensures { ... }`).

---

## 3. Exact `ds41-fast` v0.19.0 TP1–TP4 Architecture Specification

### 3.1 Unified Tensor-Parallel Sharding Geometry (`include/ds41_tp_layout.hpp`)

DeepSeek-V4.1-Flash-1214 dimensions: `LAYERS=40` (20 encoder + 20 decoder), `HIDDEN=5120`, `HEADS=64` (`8` output groups × `8` heads/group), `EXPERTS=384` (top-6 routed), `MOE_INTER_TOTAL=2304`, `VOCAB=129,280`, `ENGRAM_LAYERS={1, 14}` (`24` hash cols = 3 n-grams × 8 heads), `SCALE_BLOCK=32` (MXFP8/MXFP4 UE8M0).

| Parameter | TP1 (`W=1`) | TP2 (`W=2`) | TP3 (`W=3`) | TP4 (`W=4`) |
| :--- | :--- | :--- | :--- | :--- |
| Attention groups / heads per rank | `8` / `64` | `4` / `32` | `3, 3, 2` / `24, 24, 16` (uneven!) | `2` / `16` |
| `wo_a` / `wo_b` mid-dim (`o_mid`) | `8192` | `4096` | `3072, 3072, 2048` | `2048` |
| MoE `inter_per_rank` (`INNER`) | `2304` | `1152` | `768` | `576` |
| Vocab rows (`HEAD_ROWS`) | `129,280` | `64,640` | `43,104 / 43,104 / 43,072` (aligned to 32) | `32,320` |
| NVMe Expert Offload | **Active** (18 MiB raw / 17.262 MiB compact, ~132/384 resident) | **Active** (9 MiB raw / 8.629 MiB compact, ~267/384 resident) | **Inactive** (all 384/384 RAM-resident) | **Inactive** (all 384/384 RAM-resident) |
| Canonical FP32 sum order | `r0` (identity) | `r0 + r1` | `(r0 + r1) + r2` | `((r0 + r1) + (r2 + r3))` |
| L20 Checkpoints (`DS41_L20_CKPT`) | Off | Off | On | On |
| Vision TP (`--shard-vision`) | Off (`VISION_OFFLOAD=1`) | Off (`VISION_OFFLOAD=1`) | Off (`VISION_DP` / `VISION_ROCE`) | On |

### 3.2 Collectives & Topologies (`src/gpu_direct_ring.cpp`, `include/ds41_gpu_direct_ring.hpp`, `docs/tp{1,2,3,4}.md`, `docs/switchless-ring.md`)

- **TP1 (`world_size=1`):** Zero-copy, zero-barrier local identity path. No RDMA QP creation, no ring proxy thread, no GPU sync, no host-checked barrier. All reductions are identity; all-gathers are direct slice views.
- **TP2 (`world_size=2`):** 1 cable (2 RoCE devices/rails: `rocep1s0f0`, `roceP2p1s0f0`; optional 2nd cable = 4 devices). Direct GPU-Direct RDMA pairwise all-reduce replacing host-checked `mover/pair/sum.rs` (which suffered 3 syncs / 4 RTTs per layer).
  - Canonical FP32 sum: `r0 + r1` (deterministic, identical on both ranks).
  - Zero host `stream.finish()` inside the 40-layer loop; fully CUDA-graph capturable via GPU control slab + doorbell + cursor/epoch monotonicity.
  - Supports `DS41_TP2_COMBINE_TX=1` (MoE layer sum writes straight into TX buffer), `DS41_W2_DECOUPLED_TX=2`, and PDL overlap hooks.
  - Small-count direct mode vs dual-rail split (`BOTH_RAILS=24_576` B; direct-cable threshold `4_096` B) vs phased transfers (`ONE_PHASE=524_288` B).
- **TP3 (`world_size=3`):** Built-in 3-node switchless triangle ring (no `sparknet` dependency: port 0 → `(r+1)%3`, port 1 → `(r+2)%3`, 4 RoCE devices) PLUS `DS41_TP3_SWITCHED=1` (1 port / 2 devices behind a switch).
  - Canonical FP32 sum: `(r0 + r1) + r2`.
  - 1-hop direct all-reduce below threshold (`DS41_DECODE_RSAG_MIN_BYTES_ATTN=327680` = 16 rows; `DS41_DECODE_RSAG_MIN_BYTES=524288` = 26 rows) and 2-round RS+AG above threshold.
  - TP3 uneven-rank optimizations (all bit-identical): `DS41_TP3_MOE_2WAVE_AR` (17–64 rows), `DS41_TP3_ROUTER_RANK2` (rank 2 computes router up to 32 rows), `DS41_TP3_QTAIL_HEADS` (rank 2 computes tail 4/6 Q heads of ranks 0/1), `DS41_TP3_AG_CHUNK_KB=4096`, `DS41_TP3_CYCLIC3_CED=1`.
- **TP4 (`world_size=4`):** Switched (2 devices/1 port) and switchless `ring4` (`sparknet v0.8.0`, 4 devices/2 ports, direct neighbors `(r+1)&3`, `(r+3)&3`, opposite `r^2` via cut-through relay or relay-free routes).
  - Canonical FP32 sum: `((r0 + r1) + (r2 + r3))`.
  - Switchless `ring4` v0.18–v0.19 fast paths: `DS41_RING4_PAIRED_RS=1` (stage 1 `0<->1, 2<->3` FP32 pair sums, stage 2 `0<->3, 1<->2` final FP32→BF16 without CPU relay), `DS41_RING4_BF16_AG_MIN_BYTES=65536` (relay-free 2-hop neighbor forwarding), `DS41_RING4_SPARSE_SWA=1` (62.5% traffic reduction), `DS41_RING4_AG_MIN_BYTES=131072` + `ARRIVAL_UNPACK=1`.
  - Fail-closed agreement across all ranks: any startup config/layout mismatch or runtime link fault propagates abort/error cleanly to all ranks without partial commit or deadlock.

### 3.3 NVMe Expert Offload, Residency & Async Engram (`src/tp2_expert_offload.cpp`, `include/ds41_nvme_offload_spec.hpp`, `ds41_tp2_expert_cache.hpp`, `ds41_tp2_memory_budget.hpp`, `ds41_tp2_ws_loan.hpp`, `docs/one-and-two-sparks-details.md`)

- **Role-Major `DS41EXPB` Format & Slab Geometry:**
  - TP1 (`I=2304`): `18.000 MiB` raw (`W13=12 MiB` = 96×128 KiB MDTS SQEs, `W2=6 MiB` = 48×128 KiB SQEs); `18,100,224 B` (~17.262 MiB) compact packed-scale slot. VMM sub-slabs ≤ `1,008 MiB` (`56` slots/slab × `7` slabs/layer).
  - TP2 (`I=1152`): `9.000 MiB` raw (`W13=6 MiB` = 48×128 KiB SQEs, `W2=3 MiB` = 24×128 KiB SQEs); `9,048,064 B` (~8.629 MiB) compact slot. VMM sub-slabs ≤ `1,008 MiB` (`112` slots/slab × `4` slabs/layer).
  - TP3 & TP4: All-resident fast path (`384/384` per layer, zero paging overhead, zero indirection miss checks).
- **GPU-Resident Hit Fast Path (CRITICAL):**
  - Maintain a deterministic device-visible resident map `slot_table[layer][expert] -> Option<u16>` (or `INVALID_SLOT`) updated under lockstep integer rules with `dmb osh` / release fence.
  - When all routed experts of a decode layer hit in resident GPU memory (`misses == 0`), **ZERO host `stream.finish()` is issued**, and the layer remains **100% compatible with CUDA graph capture/replay** (`recording() == true`).
  - Only genuine misses ring the doorbell / invoke async `io_uring` `O_DIRECT` demand read (W13 before W2) into staging / cold-beside slots (`DS41_TP2_COLD_BESIDE=1`: cold experts from SSD compute alongside GPU-resident hot experts without stalling hot compute).
- **Residency & Eviction Policies (Lockstep Deterministic Across TP2 Ranks):**
  - Per-layer capacity budget solver (`DS41_TP2_CAP_PROFILE=routed` default vs `entropy`): allocates `sum(cap[0..39]) == total_slots`, respecting `min_layer_cap` (`72` for TP1, `192` for TP2) and `max_cap = 384`, with fail-closed memory floor `DS41_MIN_FREE_MIB >= 3072 MiB` (`+512 MiB` safety margin) and 64-bit FNV-1a `residency_digest` agreement across ranks.
  - Eviction policies (`DS41_TP2_EVICTION`): `corouted-next` (default, predicts next-step co-routed experts), `corouted` (same-step co-routing), and `lfu` (fixed-point decaying LFU, Q24.8 integer math, zero floats).
  - **WS_LOAN (`DS41_TP2_WS_LOAN=1`):** Lends idle prefill workspace tails behind `kHeadRows=640` (+ `kPadRows=16`, 4096-byte aligned) as extra resident expert slots during decode (~215 slots on TP1, ~389/rank on TP2) after `kSmallStreak=2` small passes. **Strict reclaim invariant:** ANY pass with `rows > head_rows` (or `kAllRows`) reclaims ALL loaned slots atomically before workspace use, migrating hot experts back into base slots and dropping coldest victims — zero aliasing, zero dangling pointers.
  - **Async Promotion & Prefetch State Machine:**
    * `DS41_TP2_PROMO_STREAM=1` & `DS41_TP2_EARLY_PROMOTE=1` (TP1): copies cold experts (W13 early, then W2) into resident RAM slots on a promotion stream while the model runs on; pinned in-flight slots cannot be evicted until completion epoch advances.
    * `DS41_TP2_LOOKAHEAD_MAX=4` (TP2 history-based lookahead with hit-rate gate) & `DS41_OFFLOAD_ROUTER_PRED=1`, `K=5` (TP1 next-layer router lookahead).
    * `DS41_TP2_PREFILL_SEED=1` & `DS41_TP2_PREFILL_SEED_ROWS=1`: seeds most-used prompt experts into decode residency without corrupting active decode pins.
    * `DS41_PREFILL_STREAM=1` + `DS41_TP2_PREFILL_BANK_SLOTS=48` (or `8` under tight RAM): streams SSD reads continuously in waves while GPU computes prefill; idle-time preloading (`DS41_TP2_IDLE_LOAD=1`, up to 16 experts/layer).
- **Async Engram (replacing synchronous `raw.read` in TP2):**
  - Unify `engram::Early` across TP1–TP4: async `io_uring` background prefetch of L1/L14 Engram rows overlapped with preceding layers, queue lookahead (`DS41_ENGRAM_QUEUE_LOOKAHEAD=1`), and TP1 idle-gap Engram fetch (`DS41_TP1_ENGRAM_IDLE=4`), respecting `DS41_ENGRAM_CACHE_MIB=384` (TP1/TP2), `2048` (TP3), `8192` (TP4).

### 3.4 Unified TP1–TP4 Execution, Batched Prefill, CUDA Graphs, Multi-Slot Decode & Speculative Decoding (`29_decode_forward.cuh`, `32_dspark_draft.cuh`, `ds41_tp2_dynamic_k.hpp`, `ds41_dspark_head_g16.hpp`, `ds41_tp2_one_w2.hpp`, `ds41_tp1_layer_major.hpp`)

- **Unified Batched Chunked Prefill (replacing `m <= 3` in `PagedShort` / `pair/run.rs`):**
  - Full chunked batched prefill `m = 1..16384` across TP1–TP4 using cuBLASLt dense projections and tiled/paged MoE GEMM (`DS41_TP2_PREFILL_TMA_ROWS=768` on TP2, `4096` on TP1; `DS41_PREFILL_MOE_P13C_MAX_M=384` on TP3, `768` on TP4).
  - `DS41_TP2_PREFILL_ONE_W2=1` (TP2, chunks ≥ 12,288 rows: W1/W3 in waves, single L2-banded W2 pass streaming peer half directly to TX).
  - `DS41_ENC_CQSP64=1` (TP1/TP2/TP3/TP4 encoder attention; `DS41_DEC_CQSP64=1` on TP3/TP4 decoder layers).
  - `DS41_CED_TAIL_ROWS=7` (TP2/TP3/TP4: drop decoder tail rows no later layer reads; `DS41_TP3_CYCLIC3_CED=1` on TP3).
  - `DS41_PREFILL_EVEN_ROWS=10240` (split uneven prompt tails into balanced chunks, e.g., 24K → 12K+12K).
  - `DS41_TP1_LAYER_MAJOR=1` (+ `LAYER_MAJOR_TAIL=1`, `PREFILL_JOIN_CHUNKS=1`, `PREFILL_COPY_COLD=1`, `PREFILL_SHARED=4`): up to 4 chunks / waiting prompts share SSD reads on TP1.
- **CUDA Graph Capture Across TP1–TP4 (`mover/src/passes/graphs.rs`):**
  - Capture hot decode graph segments `[0..1]`, `[1..14]`, `[14..40]` across ALL topologies TP1–TP4.
  - Graph eligibility gate cleanly checks: (a) collective path is GPU-direct / zero-host-sync (guaranteed by `tp-collective` for TP1–TP4), and (b) paging path is on GPU-resident hit fast path or GPU-doorbell cold path (from `tp-paging`), falling back cleanly to eager launch ONLY on non-capturable host miss paths — removing the hard `!recording()` blanket failure.
- **Batched Multi-Slot Decode (replacing serial `swap_other()`):**
  - Concurrent batched multi-slot decode across TP1–TP4 (up to 16 slots on TP1/TP2, 64 slots on TP3/TP4), preserving exact per-slot KV page tables, SWA rings, Engram positions, and batch-size cap guard (`C * (K + 1) * 6 <= min_layer_cap` with clean scratch sub-pass fallback when exceeded).
- **Adaptive Speculative Decoding Parity (DSpark + PLD + Dynamic-K + Dead-Row Pruning + Shared G16 Head):**
  - DSpark drafter (`K=1..5` default; `C1_PLANNER_DEPTH=1` up to `K=8` on TP2 at `T > 0`; `C1_K8_UNLOCK_TP3=1` on TP3).
  - Prompt-Lookup Decoding (`DS41_C1_PLD_MAX_K=8` on TP2/TP3/TP4 when previous copy held 100%).
  - NVMe-aware `DS41_TP2_DYNAMIC_K=1` + `DS41_TP2_KNAPSACK_K=1` (`K` ladder `{5, 4, 3, 2, 1, 0}` driven by deterministic lockstep EWMA `p_cold` and acceptance rate — NEVER wall-clock time; hysteresis `4%`, cooldown `3` steps, `k0_probe_steps=16` so drafting never sticks permanently at `K=0`).
  - Dead-row pruning (`DS41_TP2_DEAD_ROWS_TAU`, adaptive default ≥ `0.20` rising with `p_cold`, bypassed for C1 `T=0` when `DS41_STREAM_PRICES=1` governs).
  - Shared G16 Draft LM Head (`DS41_DSPARK_HEAD_G16=1`, `DS41_DSPARK_HEAD_BF16_REFINE=1`, `kMaxRows=56`, refine caps `128`/`96`/`64`, saves 562 MiB on TP1 / 281 MiB/rank on TP2, supports TP1/TP2/TP3/TP4 vocab shards, automatically bypassed when `save_draft_logits=true`).
  - Prefix-cache & reset cleanup: `DS41_PREFIX_MICRO_CONT=1` (1..1024-token continuation), `DS41_PREFIX_SPLIT=1`, `DS41_PREFIX_PASS_COST=1`, and clean KV/drafter-window/fault rollback on truncation, EOS, or numerical fault across concurrent slots.

---

## 4. Toolchain-Gated vs Pure Rust/Rattle Boundaries

| Component | Pure Rust + Rattle (Implemented & Tested Here) | Toolchain / Hardware-Gated (Not Buildable on macOS) |
| :--- | :--- | :--- |
| TP1–TP4 collective schedules, ring/pairwise simulation, determinism, fault propagation, `.rt`/`.antt` proofs | **100% implemented & `cargo test` verified** | Live ConnectX-7 RoCE verbs / `sparknet v0.8.0` / `libibverbs` execution on Sparks |
| TP1–TP4 residency directory, cap solver, `corouted-next` eviction, `WS_LOAN`, promo/lookahead/prefill-stream/async-Engram state machines, `.rt`/`.antt` proofs | **100% implemented & `cargo test` verified** | Live Linux `io_uring` `O_DIRECT` + `IORING_REGISTER_BUFFERS` + `dmb osh` C2C GPU DMA |
| TP1–TP4 batched prefill planner (`ONE_W2`, `CED_TAIL_ROWS`, `EVEN_ROWS`, `LAYER_MAJOR`), CUDA graph gate, batched multi-slot decode, `DYNAMIC_K`/`DEAD_ROWS_TAU`/PLD/G16 head planner, `.rt`/`.antt` proofs | **100% implemented & `cargo test` verified** | **CUDA 13.5.79 / PTX 9.1–9.2 (`sm_121a` cubin) & `libcublasLt 13.11.0.59`**, `cuda-oxide` kernel compilation (e.g., `down_steps_16` for `INNER=1152/2304`, TMA/PDL SM121a PTX 9.1+ intrinsics, FP8/FP4 tiled MoE cubins), live CUDA graph capture |
| Rattle `.rt` / `.antt` proof checking | **Complete `.rt`, `specs/*.antt`, `proofs/*.antt`, `BUILD.bazel` authored & audited by `@verifier`** | Bazel + `anthropics/rattle` (`3237c149`) x86-64 Linux machine check & `rattle-arm64` ELF proof |

---

## 5. Exact Non-Overlapping Ownership Split & Cross-Track Interfaces

**HARD MERGE RULE:** No two authors may edit the same file. Shared integration files (`mover/Cargo.toml`, `mover/src/lib.rs`, `mover/src/mover.rs`, `mover/src/model.rs`, `mover/src/layers/mod.rs`, `mover-common/**`, `README.md`, `MODULE.bazel`, `PARITY_PLAN.md`) are **FROZEN** on feature branches and wired only at final integration merge.

### Cross-Track Interface Contract (Zero Shared File Edits)
All three tracks align on these exact value-level invariants (represented via each crate's local `WorldSize` enum with `#[repr(u8)]` values `1, 2, 3, 4` and `TryFrom<u8>`):
1. **Topology & Sharding Geometry (`WorldSize` ∈ `{1, 2, 3, 4}`):**
   - `inner_per_rank(w)`: `1 => 2304`, `2 => 1152`, `3 => 768`, `4 => 576`
   - `vocab_range(rank, w)`: `split_blocks(129_280, 32, rank, w)` (`129_280`; `64_640`; `43_104/43_104/43_072`; `32_320`)
   - `head_range(rank, w)`: `split_blocks(8, 1, rank, w) * 8` (`64`; `32`; `24/24/16`; `16`)
   - `uses_nvme_offload(w)`: `matches!(w, 1 | 2)`
   - `min_layer_cap(w)`: `1 => 72`, `2 => 192`, `3 | 4 => 384`
2. **Collective ↔ Exec Graph Contract:**
   - `CollectiveCapabilities { world_size: u8, gpu_direct: bool, graph_capturable: bool, supports_pdl: bool, supports_combine_tx: bool, decoupled_tx_waves: u8 }`
   - For TP1: `gpu_direct = true, graph_capturable = true` (zero-sync local identity).
   - For TP2/TP3/TP4 GPU-direct ring: `gpu_direct = true, graph_capturable = true` (zero host `stream.finish()` in the 40-layer loop).
3. **Paging ↔ Exec Graph & Workspace Contract:**
   - `PagingGraphEligibility { all_resident_hit: bool, gpu_doorbell_cold: bool, graph_capturable: bool, loan_active: bool, min_layer_cap: u32, max_single_pass_rows: u32 }`
   - `graph_capturable == (all_resident_hit || gpu_doorbell_cold)` (never blocks CUDA graphs when all routed experts are GPU-resident hits or GPU-doorbell-dispatched!).
   - Before any pass with `rows > ws_loan_head_rows` (default `640`), `tp-exec` signals `reclaim_ws_loan(rows)` and `tp-paging` guarantees `loan_active == false` before prefill workspace writes begin.
   - `PagingTelemetry { layer_hits: u32, layer_misses: u32, p_cold_q16: u32 }` (deterministic integer counts only — never wall-clock latency — fed to `tp-exec`'s `DYNAMIC_K` / `DEAD_ROWS_TAU` governor).

---

### Track 1: `@tp-collective`
- **Worktree:** `/Users/cmitov/dev/rattle-tp-parity-wt/collective`
- **Branch:** `feat/tp-collective`
- **Owned Files & Packages (EXCLUSIVE):**
  - Portable Rust crate: `mover-ring/**` (add `#[cfg(target_os = "linux")]` portability shim in `mover-ring/src/cpu.rs` so `cd mover-ring && cargo test` passes natively on macOS & Linux; generalize `rounds.rs`, `sum.rs`, `layout.rs`, `map.rs`, `mesh.rs`, `drive.rs`, plus new TP1–TP4 topology/ring/pairwise modules and 1/2/3/4-rank ring memory simulator + bit-exact f32 reference + fault-injection tests).
  - Mover integration files: `mover/src/ring.rs`, `mover/src/cluster.rs`, `mover/src/cluster/**` (`sums.rs`, `moves.rs`, `launches.rs`, `ahead.rs`, `slots.rs`, plus new submodules e.g. `topology.rs`, `tp1_identity.rs`, `tp2_direct.rs`, `tp3_ring.rs`), `mover/src/cards.rs`, `mover/src/cards/**`.
  - Rattle formal verification packages: `rounds/**`, `cards/**`, `links/**`, plus optional new `tp_collective/**` (`BUILD.bazel`, `src/*.rt`, `specs/*.antt`, `proofs/*.antt`).
- **Required Deliverables:**
  1. TP1 zero-sync/zero-RDMA local identity path.
  2. TP2 GPU-direct RDMA pairwise all-reduce (replacing host-checked `sum.rs`), canonical FP32 `r0 + r1`, zero host `stream.finish()` in 40-layer loop, CUDA-graph capturable, `COMBINE_TX` & decoupled TX / PDL hooks.
  3. TP3 (3-node ring + `DS41_TP3_SWITCHED` + 2-wave MoE AR / rank2 router / qtail metadata) and TP4 (switched + `ring4` switchless + `PAIRED_RS` + relay-free BF16 AG + sparse SWA) unified `WorldSize(1..=4)` schedule, peer routing, buffer sizing, and canonical rank-ordered reduction.
  4. Formal `.rt` + `.antt` proofs for:
     - Rank-order determinism & symmetry across `world_size ∈ {1, 2, 3, 4}` (`r0`, `r0+r1`, `(r0+r1)+r2`, `(r0+r1)+(r2+r3)`).
     - Non-aliasing slot / cursor / epoch monotonicity (no overwrite of unread peer partial, no crossed tags/phases, bounded slot offsets).
     - Fail-closed agreement & error propagation across all ranks (including rollback/abort safety).
  5. Passing `cargo test` in `mover-ring/`.

### Track 2: `@tp-paging`
- **Worktree:** `/Users/cmitov/dev/rattle-tp-parity-wt/paging`
- **Branch:** `feat/tp-paging`
- **Owned Files & Packages (EXCLUSIVE):**
  - New portable Rust crate: `mover-paging/**` (depends only on `mover-common`; compiles & passes `cargo test` natively on macOS & Linux — implements unified TP1–TP4 residency directory, GPU-resident hit fast path & indirection table, `routed` vs `entropy` cap solver, `corouted-next` / `corouted` / `lfu` eviction, `WS_LOAN`, `COLD_BESIDE`, `PROMO_STREAM`, `EARLY_PROMOTE`, `LOOKAHEAD_MAX`, `OFFLOAD_ROUTER_PRED`, `PREFILL_SEED`, `PREFILL_STREAM`, `IDLE_LOAD`, `PREFILL_BANK_SLOTS`, compact vs raw slot geometry, and async Engram early-fetch state machine + simulation/property/fault tests).
  - Existing Rust crates: `mover-disk/**` (add `#[cfg(target_os = "linux")]` shims so `cargo test` works natively on macOS), `mover-engram/**`, `mover-pack/**`.
  - Mover integration files: `mover/src/experts.rs`, `mover/src/layers/experts.rs`, `mover/src/layers/experts/**` (`paged.rs`, `few.rs`, `shared.rs`, plus new `offload.rs` / `resident.rs`), `mover/src/engram.rs`, `mover/src/engram/**`, `mover/src/pack.rs`, `mover/src/packed.rs`, `mover/src/weights.rs`.
  - Rattle formal verification packages: new `paging/**` (`BUILD.bazel`, `src/*.rt`, `specs/*.antt`, `proofs/*.antt`), plus `reads/**` and `engram/**` if extended.
- **Required Deliverables:**
  1. GPU-resident hit fast path: device-side resident map / indirection so all-hit layers require **ZERO host `stream.finish()`** and remain CUDA-graph compatible; fallback to async demand/doorbell paging only on genuine misses, with `COLD_BESIDE` splitting hot-RAM vs cold-SSD experts.
  2. Full v0.19.0 residency & eviction parity: `routed` vs `entropy` cap profile solver (`sum(cap) <= budget`, `min_layer_cap` floor, `residency_digest`), `corouted-next` / `corouted` / `lfu` eviction, `WS_LOAN` borrow/reclaim, `PREFILL_SEED`, `PROMO_STREAM`, `LOOKAHEAD_MAX`, `OFFLOAD_ROUTER_PRED`, `PREFILL_STREAM`, `IDLE_LOAD`.
  3. Async Engram (`engram::Early` across TP1–TP4 replacing synchronous `raw.read` in TP2, plus `TP1_ENGRAM_IDLE` & `ENGRAM_QUEUE_LOOKAHEAD`).
  4. Unified TP1–TP4 residency model (TP1 18 MiB / TP2 9 MiB + compact forms; TP3/TP4 all-resident zero-overhead fast path).
  5. Formal `.rt` + `.antt` proofs for:
     - Losslessness / weight-identity theorem: eviction, promotion, lookahead, `COLD_BESIDE`, `PREFILL_SEED`, and `WS_LOAN` never alter which expert weights are selected — every routed `(layer, expert)` resolves to the exact canonical shard or triggers a miss load before compute.
     - Memory-safety / non-aliasing theorem: `WS_LOAN` slots are strictly reclaimed before any prefill workspace use (`rows > head_rows`); no slot pinned by an in-flight layer/promotion stream can be evicted or overwritten; per-layer capacity sums never exceed the memory budget and free RAM floor (`>= 3072 MiB`).
  6. Passing `cargo test` in `mover-paging/` (and `mover-disk/`).

### Track 3: `@tp-exec`
- **Worktree:** `/Users/cmitov/dev/rattle-tp-parity-wt/exec`
- **Branch:** `feat/tp-exec`
- **Owned Files & Packages (EXCLUSIVE):**
  - New portable Rust crate: `mover-exec/**` (depends only on `mover-common`; compiles & passes `cargo test` natively on macOS & Linux — implements unified TP1–TP4 execution planner, batched chunked prefill scheduler with `ONE_W2`/`ENC_CQSP64`/`CED_TAIL_ROWS`/`PREFILL_EVEN_ROWS`/`TP1_LAYER_MAJOR`/`PREFILL_SHARED`, CUDA graph capture/eligibility cache, batched multi-slot decode coordinator, DSpark speculative decoding governor with `K=1..5`, PLD up to `K=8`, `DYNAMIC_K`, `KNAPSACK_K`, `DEAD_ROWS_TAU`, `STREAM_PRICES`, shared G16 head planner, prefix-cache/reset cleanup + exhaustive differential tests).
  - Mover integration files: `mover/src/passes.rs`, `mover/src/passes/**` (`prompt.rs`, `decode.rs`, `graphs.rs`, `draft_head.rs`, `head.rs`, `moves.rs`, `pause.rs`, `states.rs`), `mover/src/drafter.rs`, `mover/src/drafter/**`, `mover/src/long.rs`, `mover/src/long/**`, `mover/src/layers/plan.rs`, `mover/src/pass.rs`, `mover/src/work.rs`, `mover/src/slots.rs`, `mover/src/cublaslt.rs`, `mover/src/branches.rs`.
  - Rattle formal verification packages: new `tp_exec/**` (`BUILD.bazel`, `src/*.rt`, `specs/*.antt`, `proofs/*.antt`), plus `accept/**`, `drafts/**`, `alone/**`, `guesses/**`, `plan/**`, `resume/**`, `begin/**`, `forwards/**`, `shares/**` if extended.
- **Required Deliverables:**
  1. Unified TP1–TP4 batched chunked prefill (`m = 64..16384`, cuBLASLt, tiled/paged MoE GEMM dispatch, `ONE_W2`, `ENC_CQSP64`, `CED_TAIL_ROWS`, `PREFILL_EVEN_ROWS`, `TP1_LAYER_MAJOR`, `PREFILL_SHARED`), eliminating `m <= 3` single/3-row loops.
  2. CUDA graph capture across TP1–TP4 hot decode segments (`passes/graphs.rs`, gated cleanly on `CollectiveCapabilities.graph_capturable && PagingGraphEligibility.graph_capturable`).
  3. True batched multi-slot decode across TP1–TP4 (replacing serial `swap_other()`), with single-pass capacity guard and scratch sub-pass fallback.
  4. Full speculative decoding parity: DSpark (`K=1..5`, C1 `T>0` up to `K=8`), PLD (`K=1..8`), lockstep deterministic `DYNAMIC_K` + `KNAPSACK_K` + `k0_probe`, `DEAD_ROWS_TAU`, `STREAM_PRICES`, shared G16 head (`G16` + `BF16_REFINE`, TP1–TP4 vocab shards), and prefix-cache/reset cleanup (`MICRO_CONT`, `PREFIX_SPLIT`, `PASS_COST`, fault/EOS rollback).
  5. Formal `.rt` + `.antt` proofs for:
     - Speculative verify / Cut / rollback / `DYNAMIC_K` / `DEAD_ROWS_TAU` / PLD losslessness: accepted tokens, EOS handling, truncation, and KV/state rollback are strictly identical to `K=0` greedy target decode, with zero leaked tentative state across concurrent slots.
     - Chunked prefill & prefix-cache equivalence: chunked batching (including `CED_TAIL_ROWS`, `PREFILL_EVEN_ROWS`, `TP1_LAYER_MAJOR`, and prefix restore boundaries) preserves exact token positions, KV page mappings, and Engram window alignment.
  6. Passing `cargo test` in `mover-exec/`.

---

## 6. Worktrees & Incremental Merge Policy

Three git worktrees created from `/Users/cmitov/dev/rattle-tp-parity` (`main`):

| Track | Worktree Path | Branch |
| :--- | :--- | :--- |
| `@tp-collective` | `/Users/cmitov/dev/rattle-tp-parity-wt/collective` | `feat/tp-collective` |
| `@tp-paging` | `/Users/cmitov/dev/rattle-tp-parity-wt/paging` | `feat/tp-paging` |
| `@tp-exec` | `/Users/cmitov/dev/rattle-tp-parity-wt/exec` | `feat/tp-exec` |

### Merge Policy
1. Each author commits cleanly on their own branch and hands off directly to `@verifier` (do NOT push to any remote).
2. As each feature branch passes `@verifier`, it is merged incrementally into local `main` in `/Users/cmitov/dev/rattle-tp-parity` (never pushing to remote).
3. After all three branches are merged into local `main`, a lightweight final integration commit wires `mover/Cargo.toml`, `mover/src/lib.rs`, `mover/src/mover.rs`, and `mover/src/model.rs` across the three crates and re-runs the full test suite (`mover-common`, `mover-ring`, `mover-disk`, `mover-paging`, `mover-exec`, `pictures`).
