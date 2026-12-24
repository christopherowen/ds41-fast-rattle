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
| `mover` | `tools/mover-arm64.sh`, not merged yet | Has to hold the kernels as machine code. The Sparks' driver 580 doesn't read the PTX of CUDA 13.5 |

They go to `~/ds41-run/engine` and `~/ds41-run/mover`. The mover asks for `libcuda.so.1` and `libibverbs.so.1`, which the
driver and Ubuntu bring, and for `libcublasLt.so.13` in `DS41_CUDA_LIB_DIR`. ds41-fast was qualified with 13.1.1.3 of CUDA
13.0 and 13.11.0.59 of CUDA 13.5. All nodes need the same one.

Before anything else is prepared, one Spark can tell if its driver takes the kernels. This needs no weights and takes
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

### The library for a ring of cables

It is built once, on one Spark. That needs Ubuntu's `libibverbs-dev`, and a checkout of SparkNet that has the tag `v0.8.0`:

```sh
mkdir sparknet && git -C dgx-spark-networking archive v0.8.0 | tar -x -C sparknet && make -C sparknet lib
cp sparknet/build/libsparknet_roce.so ~/ds41-run/        # and copy this file to the other three
sha256sum ~/ds41-run/libsparknet_roce.so "$DS41_SPARKNET_MAP"        # on each node: all four have to say the same
```

It compiles two C files with `-O2 -std=gnu11 -Wall -Wextra -Werror -fPIC`, the flags that ds41-fast has for it, and links them
with `-libverbs -lpthread`. Nobody has built it against the real libibverbs for ARM64 for this port yet, only against the
stand-in of the tests. The mover refuses any other version than 0.8.0.

### Trying the network before the engine

The mover can't try the cables by itself. It makes the ring when it loads the weights, and the engine's processes carry the
cards from one mover to the others. But `ring_rank` can. It has the mover's own ring, with the same library, the same map and
real cards, and plays the kernels on the CPU. So it needs no GPU, no weights and no engine. `tools/mover-arm64.sh parts` builds
it. It goes to `~/ds41-run` on all four nodes, with `tests/try_ring.txt`, and then all four start within three minutes:

```sh
. ./cluster.conf
for rank in 0 1 2 3; do
  ssh "${DS41_HOSTS[$rank]}" "cd ~/ds41-run && LD_LIBRARY_PATH=. SPARKNET_ROCE_PROXY_CPU=fast SPARKNET_ROCE_QP_TIMEOUT=10 \
    DS41_PEERS=$DS41_PEERS DS41_SPARKNET_MAP=$DS41_SPARKNET_MAP ./ring_rank $rank 29700 1 try_ring.txt" &
done; wait
```

Each rank does every kind of operation that the engine uses, and compares what it gets with what the others must have sent. It
ends with `rank N: 30 lines, … all as computed`, or says what is wrong. It opens ports 29801 to 29803 on rank 0's address in
`DS41_PEERS`. It uses the network cards, so nothing else may be measured there meanwhile. Without `DS41_SPARKNET_MAP` it tries
a ring through a switch, with the default cards.

What it says if the cables are wrong, and the mover too:

| | |
| :--- | :--- |
| No cable, or it is loose | `RDMA device rocep1s0f1 port 1 not active. The map has rocep1s0f1, at the cable to rank 2` |
| Two cables are swapped | `rocep1s0f0 (10.100.0.11) doesn't reach rank 1 at 10.100.0.12`, from the ranks at both ends |
| The map names a card that isn't there | `RDMA device mlx5_9 not found. The map has mlx5_9, at the cable to rank 3. This node has …` |
| The interface lacks the address of the map | `RDMA device … has no IPv4 RoCE v2 GID in 10.9.9.0/24` |

Only the stand-in for the cards has shown the first two. It takes a port without a cable for one that isn't active, and lets
the search for a wrong address end with `Connection timed out`, as Linux does after about a second.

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
   (`DS41_SPEC_K=0`). This is the comparison that counts. `tests/ptx` has compared the kernels on a CPU only.
5. **Then** how fast it is. Before 4 there is no point in it.
