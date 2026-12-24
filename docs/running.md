# Starting it on four Sparks

**Nobody has done this yet.** These are the steps for the first time. What is missing before that is in
[port.md](port.md#what-a-first-start-needs). Until the last step the Sparks only hold files, and what runs there now keeps
running.

## 1. The weights

The engine reads the files that ds41-fast's own programs make of DeepSeek's checkpoint, version 1214. They run once:

```sh
MODEL=~/models/DeepSeek-V4.1-Flash-1214 PACK=~/models/ds41-pack-tp4      # the 48 files of the checkpoint, and an empty folder
python3 pack/pack_model_1214.py --model-dir "$MODEL" --all-ranks --world-size 4 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" --world-size 4 --out-dir "$PACK" --split-engram
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
```

ds41-fast plans with 600 GB for all of it, and 150 GB on each of the other nodes. Every node needs
`pack_manifest.json`, `tokenizer.json` and `engram_hash_meta_1214.bin`, and of the large files those of its rank:
`rankN.ds41`, `engram_L1_rankN.bin` and `engram_L14_rankN.bin`. ds41-fast's `ds41_cert_int8_head_rankN.bin` isn't used. The
mover makes the same from the pack when it starts.

Compare the files after copying. A table of the Engram that has no header doesn't say which rank it is for. If two nodes have
each other's, the engine starts, and its answers are wrong. So make a list where the files were made, copy it with them, and
check it on each node. It has to name six files there, the three of all nodes and the three of its rank:

```sh
cd "$PACK" && sha256sum pack_manifest.json tokenizer.json *.bin rank?.ds41 >SHA256SUMS     # where they were made
cd "$PACK" && sha256sum --ignore-missing -c SHA256SUMS                                    # on each node
```

If the checkpoint is in a cache of Hugging Face, `MODEL` is the folder below `snapshots`. The conversion reads all of it and
writes as much again, which slows down anything else that uses the disk.

## 2. The programs

Two for ARM64, the same on all nodes. Neither is built on a Spark.

| Program | Built by | |
| :--- | :--- | :--- |
| `engine` | `tools/arm64.sh engine engine-arm64` | One program for all ranks |
| `mover` | `tools/mover-arm64.sh std mover` with `CUDA_OXIDE_EMBED=cubin`, see below | Has to hold the kernels as machine code. The Sparks' driver 580 doesn't read the PTX of CUDA 13.5 |

The mover is built in the container of `kernels/core/Cargo.toml`, with cuda-oxide's backend that embeds machine code. The
sources have to be those of one commit, in a folder that nothing else changes meanwhile. `std` takes minutes and is needed
once, all kernels take half an hour to an hour, and the mover without new kernels two minutes:

```sh
export CUDA_OXIDE_BACKEND=BACKEND/librustc_codegen_cuda.so CUDA_OXIDE_PTX_VERSION=9.2 CUDA_OXIDE_EMBED=cubin
ARM64=DIR tools/mover-arm64.sh std mover          # DIR/target/aarch64-unknown-linux-gnu/release/mover
```

The programs go to `~/ds41-run/engine` and `~/ds41-run/mover`. The mover asks for `libcuda.so.1` and `libibverbs.so.1`, which the
driver and Ubuntu bring, and for `libcublasLt.so.13` in `DS41_CUDA_LIB_DIR`. ds41-fast was qualified with 13.1.1.3 of CUDA
13.0 and 13.11.0.59 of CUDA 13.5. All nodes need the same one.

[one-spark.md](one-spark.md) has the steps for a first try on a single Spark, which needs no weights. Before anything
else is prepared, that Spark can tell if its driver takes the kernels. This needs no weights and takes
seconds, but it uses the GPU, so nothing else may be measured there meanwhile:

```sh
python3 tests/try_kernels.py ~/ds41-run/mover
```

NVIDIA promises that a driver of CUDA 13.0 runs what a compiler of 13.5 makes. Nobody has a record of driver 580 doing so
with machine code of 13.5: ds41-fast ran its own on driver 595. If 580 refuses, NVIDIA's package `cuda-compat-13-5` has a
newer `libcuda.so.1` for the same kernel module. `DS41_CUDA_LIB_DIR` can name its folder and that of `libcublasLt.so.13`,
whole paths with a `:` between. That library is known to report imported memory as memory of the CPU, so the ring has to be
watched with it.

## 3. How the Sparks are connected

- **With a switch**: `DS41_PEERS` has their addresses, `DS41_VERBS` both network cards.
- **With cables in a ring**: `DS41_PEERS` has the addresses of the management network, because rank 2 has no cable to rank 0.
  Each node needs `libsparknet_roce.so` of [SparkNet](https://github.com/christopherowen/dgx-spark-networking) 0.8.0 in
  `~/ds41-run`, and the same file with the map of the cables, such as `nodes-ring4.local.json`. `DS41_SPARKNET_MAP` names that
  one. The ranks follow the cables, 0, 1, 2, 3 and back to 0.

## 4. The settings

```sh
cp launch/cluster.conf.example cluster.conf      # and write the four nodes into it
launch/start.sh --config cluster.conf --dry-run  # says what it would start, and starts nothing
```

`launch/start.sh --help` has all settings. For the first time, `DS41_MAX_SLOTS=4` and `DS41_KV_TOKENS=1048576` leave the most
memory free.

## 5. The start

Anything else that uses the GPUs has to be stopped first, on all four nodes. Memory is shared between the CPU and the GPU,
and the weights take most of it.

```sh
launch/start.sh --config cluster.conf
curl -s http://127.0.0.1:8199/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "Say hello."}], "temperature": 0, "max_tokens": 64}'
launch/stop.sh --config cluster.conf
```

`start.sh` compares the programs, the weights' manifest, the tokenizer and the map on all nodes, and starts nothing if one
differs. If a rank ends, all end, and it shows the last lines of each. The logs are in `~/.cache/ds41-rattle` on each node.

## What to look at the first time

1. **Does the driver take the kernels?** `tests/try_kernels.py` has shown it before. The mover loads all of them before it
   reads the weights. If a set is refused, it says which, and every rank ends within seconds.
2. **Do the cards find each other?** If not, rank 0 names the rank and the step, and all end.
3. **Is the first answer sensible?** With `temperature` 0 it has to be the same each time.
4. **Is it the same as ds41-fast's?** Same weights, same prompt, `temperature` 0, and in ds41-fast no drafts
   (`DS41_SPEC_K=0`). This is the comparison that counts. `tests/ptx` has compared the kernels on a CPU only. If it
   isn't the same, `tests/digests` finds the first layer that differs.
5. **Then** how fast it is. Before 4 there is no point in it.
