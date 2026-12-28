# Starting it on four Sparks

These are the steps for the first time. Four Sparks at a switch have gone through them, [with this
result](../README.md#on-four-sparks). Nobody has done it with a ring of cables yet. Until the last step the Sparks only hold
files, and what runs there now keeps running.

## What you need

- The folder `ds41-run`, with `engine`, `mover`, `pictures`, `ring_rank`, `try_pack`, `launch/`, the small tests `try_kernels.py`
  and `try_ring.txt`, and `SHA256SUMS`. In this repository the tests are in `tests/`. All commands below run in that
  folder, if they don't say where.
- Four Sparks, and one computer to start them from. That can be one of the four. `ssh HOST true` has to work from there for
  all four without asking for anything, also for the one that it runs on: the scripts reach each rank like that.
- The weights, see the next step, and for a ring of cables [one more library](#the-library-for-a-ring-of-cables) and a map.

## 1. The weights

The engine reads the files that ds41-fast's own programs make of DeepSeek's checkpoint, version 1214. They run once, in a
checkout of ds41-fast. The commit is the one in `upstreams.json`. The last of them needs all four packages:

```sh
git clone https://github.com/knapcio/ds41-fast && cd ds41-fast && git checkout 45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8
python3 -m venv .venv && . .venv/bin/activate && python3 -m pip install numpy torch safetensors 'tokenizers<1'
```

An image for containers that has these packages already does as well. The programs need no network then, and the checkpoint
can be mounted so that nothing can write to it.

The second step of its `docs/running.md` has the command that downloads the checkpoint. Then:

```sh
MODEL=~/models/DeepSeek-V4.1-Flash-1214 PACK=~/models/ds41-pack-tp4      # the 48 files of the checkpoint, and an empty folder
python3 pack/pack_model_1214.py --model-dir "$MODEL" --all-ranks --world-size 4 --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" --world-size 4 --out-dir "$PACK" --split-engram
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
```

On a Spark with the checkpoint on its own disk, the packs of all four ranks took 5 minutes, and the tables as long. The
programs needed less than 400 MiB of memory and no GPU. Together it is 530 GB, and what one node needs is 132 GB. ds41-fast
plans with 600 GB, and 150 GB on each of the other nodes. Every node needs
`pack_manifest.json`, `tokenizer.json` and `engram_hash_meta_1214.bin`, and of the large files those of its rank:
`rankN.ds41`, `engram_L1_rankN.bin` and `engram_L14_rankN.bin`. ds41-fast's `ds41_cert_int8_head_rankN.bin` isn't used. The
mover makes the same from the pack when it starts.

Compare the files after copying. A table of the Engram that has no header doesn't say which rank it is for. If two nodes have
each other's, the engine starts, and its answers are wrong. So make a list where the files were made, and copy it with them:

```sh
cd "$PACK" && sha256sum pack_manifest.json tokenizer.json *.bin rank?.ds41 >SHA256SUMS
```

This copies to each node what it needs, from the computer where `$PACK` is. The hosts are in the order of the ranks:

```sh
hosts=(spark-01 spark-02 spark-03 spark-04)
for rank in 0 1 2 3; do
  ssh "${hosts[$rank]}" mkdir -p models/ds41-pack-tp4
  rsync -a "$PACK"/{SHA256SUMS,pack_manifest.json,tokenizer.json,engram_hash_meta_1214.bin} \
    "$PACK"/{rank$rank.ds41,engram_L1_rank$rank.bin,engram_L14_rank$rank.bin} "${hosts[$rank]}:models/ds41-pack-tp4/"
done
```

From one Spark to the three others at once, over the fast network, copying took 4 minutes, and reading back 1.5 minutes.

Then this reads them back from the disk on each node, and compares. An ordinary `sha256sum -c` may read what the copy has left
in memory, and `iflag=direct` doesn't. It has to call six files right, the three of all nodes and the three of its rank. Don't
start anything before that:

```sh
cd ~/models/ds41-pack-tp4 && while read -r sum file; do
  [ -e "$file" ] || continue
  [ "$(dd if="$file" iflag=direct bs=16M status=none | sha256sum)" = "$sum  -" ] && echo "$file: right" || echo "$file: WRONG"
done <SHA256SUMS
```

Then ask on each node whether a mover can start with its pack. This comes before the first start:

```sh
~/ds41-run/try_pack ~/models/ds41-pack-tp4; echo "ended with $?"
```

The last line has to be `YES`, and the status 0. When it starts, the mover packs 100 of the matrices once more, and it only
starts if they get smaller and if some numbers of three of them fit into the room that the kernels have. With the real
weights they do, on all four ranks: the largest keeps 92.67 % of its bytes, where 96 are too many. `try_pack` does the same
with the mover's own code, needs neither the GPU nor its driver, and changes nothing. But it reads all of the pack and uses
up to 16 processors for a minute or more, so nobody may measure anything on that Spark meanwhile. If it says `NO`, the lines
before it have `DOES NOT FIT` or say why the mover can't start. [Its guide](../mover-pack/README.md) says what that means.

If the checkpoint is in a cache of Hugging Face, `MODEL` is the folder below `snapshots`. The conversion reads all of it and
writes as much again, which slows down anything else that uses the disk.

## 2. The programs

Three for ARM64, the same on all nodes. None is built on a Spark.

| Program | Built by | |
| :--- | :--- | :--- |
| `engine` | `tools/arm64.sh engine engine-arm64` | One program for all ranks |
| `mover` | `tools/mover-arm64.sh std mover` with `CUDA_OXIDE_EMBED=cubin`, see below | Has to hold the kernels as machine code. The Sparks' driver 580 doesn't read the PTX of CUDA 13.5 |
| `pictures` | `tools/mover-arm64.sh std pictures` in the same container, in seconds | Reads the images in requests, on rank 0 only |

`try_pack` of the step before comes from `tools/mover-arm64.sh std pack` in the same container, in seconds. It has no kernels.

The mover is built in the container of `kernels/core/Cargo.toml`, with cuda-oxide's backend that embeds machine code. The
sources have to be those of one commit, in a folder that nothing else changes meanwhile. `std` takes minutes and is needed
once, all kernels take half an hour to an hour, and the mover without new kernels two minutes:

```sh
export CUDA_OXIDE_BACKEND=BACKEND/librustc_codegen_cuda.so CUDA_OXIDE_EMBED=cubin
ARM64=DIR tools/mover-arm64.sh std mover          # DIR/target/aarch64-unknown-linux-gnu/release/mover
```

The toolkit there needs `ptxas` 13.5.79. The script asks the finished programs which one assembled their kernels, and deletes
them if it was another. `tools/ptxas.py` says why.

The programs go to `~/ds41-run/engine`, `~/ds41-run/mover` and `~/ds41-run/pictures`. The mover asks for `libcuda.so.1` and `libibverbs.so.1`, which the
driver and Ubuntu bring, and for `libcublasLt.so.13` in `DS41_CUDA_LIB_DIR`. ds41-fast was qualified with 13.1.1.3 of CUDA
13.0 and 13.11.0.59 of CUDA 13.5. All nodes need the same one.

From the folder above `ds41-run`, this copies it to all four and compares the files there. It leaves out `tables`: these are
made-up ones for the first try on one Spark, and `scp` or `rsync` would make 52 GB of them.

```sh
for host in spark-01 spark-02 spark-03 spark-04; do
  tar --exclude=ds41-run/tables -cf - ds41-run | ssh $host 'tar -xf - && cd ds41-run &&
    sha256sum --quiet --ignore-missing -c SHA256SUMS && sha256sum /usr/local/cuda/lib64/libcublasLt.so.13' || echo "$host isn't right"
done
```

`SHA256SUMS` is about the programs here, and the file of the same name beside the weights is about these.

[one-spark.md](one-spark.md) has the steps for a first try on a single Spark, which needs no weights. Before anything
else is prepared, that Spark can tell if its driver takes the kernels. This needs no weights and takes
seconds, but it uses the GPU, so nothing else may be measured there meanwhile:

```sh
cd ~/ds41-run && timeout 180 python3 try_kernels.py ./mover        # on that Spark
```

It has to print `PASS: the driver took all kernels, in N seconds`.

NVIDIA promises that a driver of CUDA 13.0 runs what a compiler of 13.5 makes. Driver 580.196.07 of four Sparks takes all of
these kernels. If yours refuses, NVIDIA's package `cuda-compat-13-5` has a
newer `libcuda.so.1` for the same kernel module. `DS41_CUDA_LIB_DIR` can name its folder and that of `libcublasLt.so.13`,
whole paths with a `:` between. That library is known to report imported memory as memory of the CPU, so the ring has to be
watched with it.

## 3. How the Sparks are connected

- **With a switch**: `DS41_PEERS` has their addresses, `DS41_VERBS` both network cards. The `3` in `rocep1s0f0:3` is the
  index of the card's address, and `show_gids` on a Spark lists it: the line with the IPv4 address and `v2`. Both cards
  need the same index, and all four Sparks too.
- **With cables in a ring**: `DS41_PEERS` has the addresses of the management network, because rank 2 has no cable to rank 0.
  Each node needs `libsparknet_roce.so` of [SparkNet](https://github.com/christopherowen/dgx-spark-networking) 0.8.0 in
  `~/ds41-run`, and the same file with the map of the cables, such as `nodes-ring4.local.json`. `DS41_SPARKNET_MAP` names that
  one. The ranks follow the cables, 0, 1, 2, 3 and back to 0.

### With a switch: is the network right?

Each Spark has one cable to the switch, in port 0. That port is two devices, `rocep1s0f0` and `roceP2p1s0f0`, and each has an
address in a network of its own. A switch needs no `libsparknet_roce.so` and no map. In this order, on all four nodes:

1. **`rdma link`** has both devices with `state ACTIVE physical_state LINK_UP`.
2. **`show_gids`** has both with an IPv4 address and `v2` at the same index, mostly 3. `ip link` says `mtu 9000`.
3. **`ping -c 3 -M do -s 8972 ADDRESS`** reaches each other node at both of its addresses. If only small packets come through,
   the switch or a node has a smaller MTU.
4. **`ring_rank`** without a map, [see below](#trying-the-network-before-the-engine). It sends up to 12 MiB from three ranks to
   one at the same time.
5. **What the cards had to send again**: these numbers should be the same before and after step 4, and after the first start.

   ```sh
   cd /sys/class/infiniband/rocep1s0f0/ports/1/hw_counters        # and those of roceP2p1s0f0
   grep . out_of_sequence packet_seq_err local_ack_timeout_err roce_adp_retrans
   ```

If they grow, the switch drops packets when all send to one. No number gets wrong by that, since the cards send them again.
But a rank may wait 4 ms or more each time, and after seven times in vain the ranks end. `np_cnp_sent` in the same folder may
grow: there the switch has marked packets, and the card told the sender to slow down. That is how it should be. The mover's
packets have traffic class 0, which is also ds41-fast's default. There `DS41_RDMA_TRAFFIC_CLASS` sets another one, for a switch
that never drops packets of some class. The port doesn't have that setting yet.

Four Sparks at a switch have passed all five steps, and the mover has run there with made-up weights. None of the four numbers
of step 5 grew.

### The cables and their addresses

Four cables, in the ports of the ConnectX-7. Port 0 of each Spark goes to the next rank, and port 1 to the one before. The
other way round works too, if the map says so.

Each port is two devices, since it sits on two PCIe links, and one of them carries only half of what the cable can. So each
cable has two networks, and all four devices of a Spark get an address. This is SparkNet's plan. The last number is the
rank plus one:

| Cable | Port 0 of the first, port 1 of the second | First network | Second network |
| :--- | :--- | :--- | :--- |
| Rank 0 to 1 | `rocep1s0f0`, `roceP2p1s0f0` to `rocep1s0f1`, `roceP2p1s0f1` | `10.12.1.1` to `10.12.1.2` | `10.12.2.1` to `10.12.2.2` |
| Rank 1 to 2 | the same | `10.23.1.2` to `10.23.1.3` | `10.23.2.2` to `10.23.2.3` |
| Rank 2 to 3 | the same | `10.34.1.3` to `10.34.1.4` | `10.34.2.3` to `10.34.2.4` |
| Rank 3 to 0 | the same | `10.14.1.4` to `10.14.1.1` | `10.14.2.4` to `10.14.2.1` |

These are the names for RDMA, which the map has. The addresses belong to the network interfaces of the same ports:
`rdma link` says which is which. All are `/24`, fixed, with an MTU of 9000 and without IPv6. If the Sparks have addresses for
their cables already, keep these and write them into the map.

The map is one file, the same on all four, with a whole path that is the same too. It has one entry for each rank. This is rank
0's:

```json
{"schema_version": 1, "nodes": [
  {"name": "spark-01", "rank": 0,
   "roce_peer_hcas": {"1": ["rocep1s0f0", "roceP2p1s0f0"], "3": ["rocep1s0f1", "roceP2p1s0f1"]},
   "roce_subnets": {"rocep1s0f0": "10.12.1.0/24", "roceP2p1s0f0": "10.12.2.0/24",
                    "rocep1s0f1": "10.14.1.0/24", "roceP2p1s0f1": "10.14.2.0/24"}}
]}
```

- Both ends of a cable list its two devices in the same order, so that the first at one end is in the network of the first at
  the other.
- A map of SparkNet for these four fits as it is. One for three Sparks in a triangle doesn't: each rank there has a cable to
  both others. From a triangle to a ring of four, one cable moves and one is added.
- `sparknet topology discover HOST1 HOST2 HOST3 HOST4 --out DIR` reads how the Sparks are cabled, writes the map and the files
  for the network, and changes nothing on them. `python3 -m pip install` of a checkout of SparkNet brings that command.

With kernel 7.0 each Spark also needs `kho=off` in `/proc/cmdline`, or the cards may refuse the memory.

### Locked memory

The cards need memory that stays where it is, and Linux lets a session lock only so much. `ssh HOST 'ulimit -l'` has to say
`unlimited` on each node. If it says a number, there are two ways that change no file on a Spark:

- **For `launch/start.sh`:** `DS41_RAISE_MEMLOCK=1`. Each rank then raises the limit of its own session with
  `sudo -n prlimit`, and nothing else gets it. For that, `ssh HOST 'sudo -n true'` must say nothing, so `sudo` may not ask for a password.
  Without the setting, or if that fails, the start ends before it loads anything, and names the node.
- **For a program that you start yourself:** `sudo prlimit --memlock=unlimited:unlimited --pid $$` in the same shell. It holds for
  this shell and what it starts, until the shell ends. It doesn't hold for what `ssh` starts from there, not even on the same
  node: each session of SSH begins with the limit of the system.

### Is each cable right?

In this order, each step on all four nodes. The first three only look, or send a few packets:

1. **`rdma link`** has all four devices, each with `state ACTIVE physical_state LINK_UP`. One that is `DOWN` has no cable, or a
   loose one. The same line names the network interface.
2. **`ip -br addr`** and **`ip link`**: these four interfaces have the addresses of the table, and `mtu 9000`.
3. **`ping`** each neighbour through each interface, with packets that only pass if both ends have the MTU. For rank 0 that is
   four times, here the first one:

   ```sh
   ping -c 3 -M do -s 8972 -I INTERFACE 10.12.1.2        # INTERFACE is that of rocep1s0f0
   ```

   No answer from an interface that is up means that its cable goes to another Spark, or that an address is wrong. If both
   devices of a port are silent, look at the cable. If it is one of them, look at its address.
4. **`ring_rank`**, see below. It says for each cable `link to rank 1: rocep1s0f0 + roceP2p1s0f0 (2 of 2 PCIe functions, port 200
   Gb/s, MTU 9000)`, warns if one is slower, and then compares every byte that comes.
5. **How fast each cable is**, with both devices at once. From rank 0 to 1:

   ```sh
   # on rank 1
   ib_write_bw -d rocep1s0f1 -x 3 -p 18515 -D 5 --report_gbits & ib_write_bw -d roceP2p1s0f1 -x 3 -p 18516 -D 5 --report_gbits & wait
   # on rank 0
   ib_write_bw -d rocep1s0f0 -x 3 -p 18515 -D 5 --report_gbits 10.12.1.2 &
   ib_write_bw -d roceP2p1s0f0 -x 3 -p 18516 -D 5 --report_gbits 10.12.2.2 & wait
   ```

   ds41-fast's docs expect about 98 Gb/s from each, and 109 if only one runs. `3` is the usual index of the address, and
   `show_gids` lists it.

Steps 4 and 5 use the network cards, so nothing else may run or be measured there meanwhile. None of this has been done for
this port: the steps are from the docs of ds41-fast and SparkNet 0.8.0.

### The library for a ring of cables

It is built once, on one Spark. That needs Ubuntu's `libibverbs-dev`, and a checkout of SparkNet that has the tag `v0.8.0`.
`MAP` is the path of the map there:

```sh
git clone https://github.com/christopherowen/dgx-spark-networking
mkdir sparknet && git -C dgx-spark-networking archive v0.8.0 | tar -x -C sparknet && make -C sparknet lib
cp sparknet/build/libsparknet_roce.so ~/ds41-run/        # and copy this file to the other three
sha256sum ~/ds41-run/libsparknet_roce.so MAP        # on each node: all four have to say the same
```

It compiles two C files with `-O2 -std=gnu11 -Wall -Wextra -Werror -fPIC`, the flags that ds41-fast has for it, and links them
with `-libverbs -lpthread`. Nobody has built it against the real libibverbs for ARM64 for this port yet, only against the
stand-in of the tests. The mover refuses any other version than 0.8.0.

### Trying the network before the engine

**One rule that the ring doesn't check yet.** It has three slots, and takes them in turn. After a band whose sum is computed in a
stream of its own, the third small exchange can overwrite the band before it has been added up. Then the sum is wrong, without an
error, over cables and through a switch. The ring's own test did that. The recorded passes of the mover and of ds41-fast never do.

The mover can't try the cables by itself. It makes the ring when it loads the weights, and the engine's processes carry the
cards from one mover to the others. But `ring_rank` can. It has the mover's own ring, with the same library, the same map and
real cards, and plays the kernels on the CPU. So it needs no GPU, no weights and no engine. `tools/mover-arm64.sh parts` builds
it. It is in `~/ds41-run` on all four nodes, with `try_ring.txt`. This takes the nodes from `cluster.conf`, so
[write that](#4-the-settings) first. All four have to start within three minutes:

```sh
. ./cluster.conf
for rank in 0 1 2 3; do
  ssh "${DS41_HOSTS[$rank]}" "cd ~/ds41-run && LD_LIBRARY_PATH=. SPARKNET_ROCE_PROXY_CPU=fast SPARKNET_ROCE_QP_TIMEOUT=14 \
    DS41_PEERS=$DS41_PEERS DS41_SPARKNET_MAP=$DS41_SPARKNET_MAP ./ring_rank $rank 29700 1 try_ring.txt" &
done; wait
```

Where a session may lock too little memory, put `sudo -n prlimit --memlock=unlimited:unlimited --pid \$\$ &&` in front of
`cd`, in the same quotes.

Each rank does every kind of operation that the engine uses, and compares what it gets with what the others must have sent. It
ends with `rank N: 30 lines, … all as computed`, or says what is wrong. It opens ports 29801 to 29803 on rank 0's address in
`DS41_PEERS`. Through a switch it also opens some of 29701 to 29711 on ranks 0 to 2. It uses the network cards, so nothing else
may be measured there meanwhile. Without `DS41_SPARKNET_MAP` it tries a ring through a switch, always with `rocep1s0f0:3` and
`roceP2p1s0f0:3`.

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
cp launch/cluster.conf.example cluster.conf      # and change the lines below
launch/start.sh --config cluster.conf --check-packs --dry-run  # says what it would start, and starts nothing
```

| Line | The first time |
| :--- | :--- |
| `DS41_HOSTS=(…)` | The four names for `ssh`, rank 0 first |
| `DS41_PEERS=…` | Their addresses in the same order, each with `:29610`. The example's are refused, but not by `--dry-run` |
| `DS41_VERBS=…` | With a switch: both cards, with the index of their address |
| `DS41_SPARKNET_MAP=…` | With cables in a ring: the whole path of the map, without the `#` in front |
| `DS41_MAX_SLOTS=4`, `DS41_KV_TOKENS=1048576` | Leave the most memory free |
| `DS41_HEALTH_TIMEOUT=…` | Only if 900 seconds until the first token aren't enough. After that `start.sh` stops all ranks, and the engine itself gives the weights 600 seconds. Four Sparks answered 42 seconds after the start |
| `DS41_CUDA_LIB_DIR=…` | Only if `libcublasLt.so.13` isn't in `/usr/local/cuda/lib64` |

A path with a `~` has to be in quotes there: `DS41_PACK_DIR="~/packs"`. What stands in the file goes before what the shell
has. `launch/start.sh --help` has all settings.

## 5. The start

Anything else that uses the GPUs has to be stopped first, on all four nodes. Memory is shared between the CPU and the GPU,
and the weights take most of it: `free -g` has to show 100 GB or more as available on each.

```sh
launch/start.sh --config cluster.conf --check-packs
```

With `--check-packs` each node uses Python 3 to compare the pack's header and tensor table with its entry in the
common manifest. This catches an old rank file beside a new manifest even if both checkpoints have the same index.
It reads no tensor payload. Still check `SHA256SUMS` after copying the files, including the Engram tables.

It prints for each rank how much memory is free, then its process and its log. It is ready with the line
`it answers after N seconds: http://127.0.0.1:8199/v1/chat/completions on` and the name of rank 0's Spark. The engine
listens only there, and only for that computer itself. So the first question is asked **on rank 0's Spark**:

```sh
curl -s http://127.0.0.1:8199/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "Say hello."}],
       "temperature": 0, "reasoning_effort": 0, "max_tokens": 64}'
```

The answer is one line of JSON, and its text is in `choices`, `message`, `content`. Without `"reasoning_effort": 0` the model
thinks first. That is in `reasoning_content`, and 64 tokens may not be enough to get beyond it.

An answer can have to be JSON, or to follow a JSON Schema: with `response_format` in a chat, and with `text.format` in
`/v1/responses`. Then the model can only choose tokens that fit, and it needs no setting. A schema that the engine doesn't
support is refused with status 400. No GPU has made such an answer yet.

```sh
launch/stop.sh --config cluster.conf        # where start.sh ran
```

`start.sh` compares the programs, the weights' manifest, the tokenizer and the map on all nodes, and starts nothing if one
differs. If a rank ends, all end, and it shows the last lines of each. The logs are in `~/.cache/ds41-rattle` on each node.

Before the movers load any weights, rank 0's engine reads the tokenizer. That keeps one processor busy, and the log says
nothing yet. DeepSeek's `tokenizer.json` takes the ARM64 engine 39 billion instructions. On a Spark that is 11 seconds on a
fast core, and 17 on a slow one. If it takes a minute, something is wrong. The x86-64 engine needs 0.4 seconds for the same
file.

Before the first pass, each mover asks cuBLASLt how to multiply, once for each number of rows from 1,025 on that a rank can
get. That is 3,072 times for each kind of matrix, and 1,280 times for the Engram's. Nobody has measured yet how long this
takes on a Spark.

### If a rank stands still

No rank waits for ever. After 5 s the ring's thread stops, or after 10 s if the CPUs exchange something. The mover ends then, and
all four ranks with it. In a ring of cables the message names a rank and a cable:

| What it says | What it means |
| :--- | :--- |
| `operation 812: nothing came from rank 2 over the cable to rank 2 (rocep1s0f0, roceP2p1s0f0)` | Rank 2 is late, has ended or waits itself, or this cable is dead |
| `… nothing came from rank 2, neither way around` | The same of the opposite rank. Both neighbours do their part |
| `… rank 1 didn't pass on what rank 2 sent, over the cable to rank 1` | This cable works. The one between ranks 1 and 2 doesn't, or a thread of rank 1 gets no CPU |
| `… this rank's own thread sparknet-proxy stands still at exchange 4` | SparkNet's thread on this node got no CPU for 10 s |
| `… the last of it came just after that` | Nothing is broken, but a rank was more than 10 s behind |
| `transport retry counter exceeded` | A card got no answer. Mostly the rank at the other end had ended before |

What to do:

1. Read the log of the rank that is named. If it ended first, the reason is there.
2. If it names this rank in turn, it is the cable between them: steps 1 and 3 of [the cables](#is-each-cable-right).
3. If neither has a reason, somebody had no CPU. `top -H` on that node shows what else runs. SparkNet's threads
   `sparknet-proxy` and `sparknet-mesh` keep to the CPUs of `DS41_SPARKNET_PROXY_CPU`, and nothing else should be bound to these.

**If the ranks name different ones, believe the one with the lowest number of an operation or exchange.** A rank that waits sends
nothing more, so the others soon wait for it and name it, although it isn't the cause. If the numbers are the same, follow the
names: if rank 1 waits for rank 2, and rank 2 for rank 3, then it is rank 3. The ring's thread writes such a line to the
log after 3 s already, before any rank gives up. So the first line of this kind in the four logs is the one to go by:

```sh
. ./cluster.conf
for rank in 0 1 2 3; do
  ssh "${DS41_HOSTS[$rank]}" "grep -HE '(operation|exchange) [0-9]+.*(came|pass on|stands still)' ~/.cache/ds41-rattle/rank$rank.log"
done
```

Then `launch/stop.sh`, and `ring_rank` as [above](#trying-the-network-before-the-engine): it tells within a minute whether the
network works without the GPU. If it does, start again. Nothing has to be reset, as each start makes new connections. If it
happens twice in the same place, keep the four logs.

This was tried with a stand-in for the cards: each rank stood still in turn, as a whole, and with either of the library's two
threads (`tests/trace/verbs/run.py V late cables`). No cable has been pulled out of a Spark for it.

## What to look at the first time

1. **Does the driver take the kernels?** `tests/try_kernels.py` has shown it before. The mover loads all of them before it
   reads the weights. If a set is refused, it says which, and every rank ends within seconds.
2. **Do the cards find each other?** If not, rank 0 names the rank and the step, and all end.
3. **Is the first answer sensible?** With `temperature` 0 it has to be the same each time.
4. **Is it the same as ds41-fast's?** Same weights, same prompt, `temperature` 0, and in ds41-fast no drafts
   (`DS41_SPEC_K=0`). This is the comparison that counts, and [four Sparks have made it](../README.md#on-four-sparks). If it
   isn't the same, the digests below find the first layer that differs.
5. **Then** how fast it is. Before 4 there is no point in it.
6. **Do long prompts that begin alike work?** They bring two orders that nothing else does.
   [Below](#long-prompts-that-begin-alike) is how to see them.

### Long prompts that begin alike

A prompt that goes on after an earlier one uses its checkpoint. If it leaves the earlier one before its end, no checkpoint
fits. Then it takes over the rows that both have, and runs the last of them again: the orders `Replay` and `Ahead`. That
takes a prompt of 5,228 tokens or more, of which 2,688 or more are the same.

```sh
ask() { python3 -c 'import json, sys; print(json.dumps({"model": "deepseek-v4.1-flash-1214", "prompt": sys.stdin.read(),
  "temperature": 0, "max_tokens": 32, "cache_salt": sys.argv[1]}))' "$1" |
  curl -s http://127.0.0.1:8199/v1/completions -H 'Content-Type: application/json' -d @-; echo; }
seq 1 3000 | ask one
(seq 1 2500; seq 5000 5500) | ask one
(seq 1 2500; seq 5000 5500) | ask other
curl -s http://127.0.0.1:8199/metrics | grep '^ds41_prefix_requests_total'
```

- All three have to say 5,228 `prompt_tokens` or more. If not, take longer rows of numbers.
- The second one has to say `cached_tokens` above 0, a multiple of 128, and the metrics `outcome="resume"` 1.
- The third one has the same prompt with another salt, so it may use nothing, and has `cached_tokens` 0. **Its text has to
  be that of the second one.** ds41-fast promises that too (`Exactness rule` in its `docs/running.md`). If it isn't, the
  rows that were taken over are wrong, or not enough of them ran again.
- The log says nothing about orders that go well. If the mover refuses one, rank 0 says `rank 2 is gone, or its mover
  failed`, and the reason is in that rank's log.

With stand-ins for the GPUs these lines work (`tests/whole.py`). With DeepSeek's tokenizer the prompts have 8,001, 8,004 and
8,004 tokens then, and the second one has 2,816 of them cached. On four Sparks with the real weights they had the same
numbers, and the second text was that of the third one.

No request brings the mover's orders `Branch`, `Join`, `Follow` and `Experts`. They are for trees of drafts, and the engine
doesn't make any yet.

### Sorted memory

The memory of a Spark has pages of 2 MiB of two kinds, about half each. Pages of one kind are read together at 254 to
259 GB/s, and a mix of both at 234, says ds41-fast. So before a mover loads the weights, it takes nearly all free memory,
finds the kind of each page by timing reads, gives each layer pages of one kind, and gives the rest back. The numbers are
the same as without that. On three Sparks ds41-fast's steps got 4 to 5 % shorter, its start took 12 to 16 s longer, and
0.2 to 0.4 GiB less stayed free. Nobody has measured it with this mover yet.

Each rank's log says what came of it:

| Line | What it means |
| :--- | :--- |
| `[ds41_pages]` | How the kinds were found, or why not |
| `[ds41_memory] rank=0 weights: 79638 MiB, … of it sorted by the kind of the memory page` | It worked. What follows says how much of the experts got pages of the other kind, since none of theirs were left |
| `[ds41_memory] rank=0 weights: memory pages are not sorted by kind: …` | It didn't, and says why. The weights are in memory as it comes, and all works as usual, only slower. If it says `not enough free memory`, something else uses it |
| `[ds41_memory] rank=0 weights: random pages of one part read together at … GB/s` | How fast the weights are read now. With one kind in each part it is 250 or more |
| `the memory pages could not be sorted by kind: …` | The GPU didn't answer, or didn't take memory back. The mover ends, and so do all ranks. Start again, and if it comes back, restart that Spark |

`sorted` tries it on one GPU with one pack, compares every byte there with the file, and
[says how fast they are read](one-spark.md#8-are-the-weights-right-in-sorted-memory-and-read-faster).

### Large requests and the memory

One request may be 32 MB long, and rank 0's engine needs memory of its own to read it. Of the kinds that we tried, these need
the most, measured on x86-64. The original's server needs 0.2 to 2.4 GB for the same ones:

| A request of 32 MB | The most memory at once |
| :--- | :--- |
| A text in English | 0.4 GB |
| Many small messages | 1.2 GB |
| One word without a blank | 2.4 GB |
| Lists in lists, as the argument of a call | 3.8 GB |

The memory is only needed while the request is read. Shorter requests need less, about in proportion. Several requests
can come at once, but rank 0 reads one after the other.

- **What is free:** with all weights loaded and 4 slots, a Spark had 9.8 GB free at the least, and 10.0 to 10.5 GB while
  it ran. With more slots and more tokens (`DS41_KV_TOKENS`) it is less: the engine takes memory for tokens until
  `DS41_KV_FLOOR_MIB` are left, 4,096 by default.
- **At the start:** `start.sh` refuses to start a rank if less is free than its pack takes, 3,000 MiB more for the rest,
  and `DS41_MIN_FREE_MIB`. Then the mover takes nearly all free memory for a few seconds, to
  [sort its pages](#sorted-memory).
- **What happens if it isn't enough:** if less than `DS41_MIN_FREE_MIB`, 3,072 by default, are free for three seconds in a
  row, the script ends that rank, and so all of them. All clients lose their answers. With 9.8 GB free, about 6.8 GB are
  there for requests. With only 4,096 MiB free, a request of the last kinds can end the engine.
- **How to see it:** `awk '/MemAvailable/' /proc/meminfo` on rank 0 while it runs, and in its log afterwards
  `only … MiB of memory are free, and 3072 have to be`.
- **What helps:** fewer slots, fewer tokens, or a larger `DS41_KV_FLOOR_MIB`. Nobody has tried such a request on a Spark.

This is a known gap. Two processes of their own are to read the requests later, each with a limit for its memory. Then the
engine goes on, and only the client of that request gets an error.

## If it ends by itself

A client only gets the original's words, `engine step failed (rc=-6)`, whatever the reason is. **The reason is in rank 0's log**,
in one of the last lines that begin with `engine:`. If one rank ends, all do, so the other logs often say just that rank 0 is
gone.

| What rank 0's log says | What it means | Where to look next |
| :--- | :--- | :--- |
| `rank 2 doesn't answer` | Rank 0's mover has 60 s for an order. Once it is done, the others have 30 s more. For loading it is 600 s each. All that weren't done are named, one in each line | The log of the rank that is named. If it is all of them, one GPU has probably kept the others waiting: each rank's mover says what it was at |
| The same, and then `it had 8 s to close its network cards` | Only after a stop: the mover of rank 2 took too long to end. No client was waiting any more | Nothing is broken. Linux takes back the memory and the cards when the processes end, and `stop.sh` waits for that. If it comes at each stop, a Spark needs more than it gets (`CLOSING` and `OTHERS` in `engine/src/lead.rt`): keep all four logs |
| `process … is killed`, from the keeper and after a stop | The same, if the last pass took so long that less than 3 s were left for the cards | The same |
| `rank 2 is gone, or its mover failed` | Its engine or its mover has ended, or said that it can't do an order | The lines of rank 2's mover, just before the end of its log. If they name another rank, or a cable: [if a rank stands still](#if-a-rank-stands-still) |
| `a rank or the mover of rank 0 is gone` | The same, seen when the next order was to go out | The log that ends first |
| `rank 2 doesn't run the same as rank 0, or can't run it` | Another program, other settings or other weights | Its log and its settings |
| `not all ranks are there` | They didn't meet in time | `ssh` to each node, `DS41_HOSTS`, and a firewall |
| `the network cards of rank 2 can't be used`, `… don't fit to the others` | The cards, their names or the map | [Trying the network](#trying-the-network-before-the-engine) |
| `the weights of … MiB do not fit` | The mover waited 10 s for enough free memory, and there wasn't | What else uses the memory of that Spark: `ps aux --sort=-rss` |
| `only … MiB of memory are free, and 3072 have to be`, from the keeper | Too little memory was free for three seconds, and the keeper ended the rank | [Large requests and the memory](#large-requests-and-the-memory). Something else that runs on that Spark can be the reason too: `ps aux --sort=-rss` |
| `a rank has no memory for this order` | A Spark has too little memory left | `free -m` there, and fewer slots |
| `the mover's answer doesn't fit its order` | A mistake in the engine | Keep all four logs. It isn't the Sparks |
| `somebody else has the port` | Port 8199 is in use, perhaps by another engine | `ss -ltnp` on rank 0 |

`stop.sh` ends with 0 as soon as nothing runs any more. If a rank ended with an error, its line says `has ended, with an error: see`
and the name of its log. If that log only has the lines about the network cards from above, there is nothing to do.

If `start.sh` ends with `it runs, but had no token within 10 seconds`, all have loaded, but each pass of the model takes longer
than that. The engine answers `/health_generate` with 503 then, as the original does. On a Spark that would be far too slow: look
for another program on a GPU, and at the clock of each (`nvidia-smi`).

To start it again, just run `start.sh`; `stop.sh` isn't needed first. If it says `this rank runs already`, a mover is still waiting
for data of the rank that is gone. Its keeper kills it after 20 seconds, so try again then. In the test with four real movers,
everything had ended 21 seconds after one of them was killed. On a Spark this wasn't measured.

## Which layer differs first

`digests` is a mover that also writes a digest of the rows after each layer. A patch makes ds41-fast write the same, and
`tests/digests/first.py` compares both. [tests/digests/README.md](../tests/digests/README.md) says what it sees and what it
doesn't. This is how [the first start](../README.md#on-four-sparks) was compared.

**What has to be there**, on each node in `~/ds41-run`, besides `engine`:

| File | From |
| :--- | :--- |
| `digests` | made along with `mover`, by `tools/mover-arm64.sh mover` |
| `libds41_fast_digests.so` | ds41-fast at v0.19.0 with `tests/digests/ds41-fast.patch`: the README there has the commands |

ds41-fast also needs its own `ds41-serve` and `cluster.conf`, as for serving. Make a copy of that `cluster.conf` as
`digests.conf`, and in the copy set:

```sh
DS41_LIB='~/ds41-run/libds41_fast_digests.so'
# On one line, with what else is in there, but without another DS41_SPEC_K
DS41_ENV=(DS41_SPEC_K=0 DS41_PREFIX_PARK=0 DS41_ENGRAM_STALL_LOG=1)
```

**Our run**, from the node of rank 0. `NODES` are the four, in the order of the ranks:

```sh
NODES=(spark-01 spark-02 spark-03 spark-04)
DS41_MOVER='~/ds41-run/digests' launch/start.sh --config cluster.conf --check-packs      # cluster.conf must not set DS41_MOVER itself
tests/digests/first.py ask 8199
launch/stop.sh --config cluster.conf
for r in 0 1 2 3; do scp "${NODES[$r]}:.cache/ds41-rattle/rank$r.log" ours.$r.txt; done
tests/digests/first.py mover ours.{rank}.txt
```

The last command has to say PASS before ds41-fast's run is worth its time. If it doesn't, the mover doesn't agree with itself,
and a comparison with anything else means nothing.

**ds41-fast's run**, in its own folder:

```sh
scripts/cluster_4x_start.sh --config digests.conf
OUR_TREE/tests/digests/first.py ask 8199
scripts/cluster_4x_stop.sh --config digests.conf
for r in 0 1 2 3; do scp "${NODES[$r]}:.cache/ds41-fast-cluster/rank$r.log" theirs.$r.txt; done
```

**The comparison**, with both sets of logs in one folder. It runs on any computer, and the GPUs can serve again:

```sh
tests/digests/first.py both ours.{rank}.txt theirs.{rank}.txt
```

It says PASS, or the first pass, layer and row that differ, or which line of a log it doesn't accept.

**How large the logs get.** A digest is 17 bytes, and a pass has at most 128 rows at each of 41 places, so at most 90 KB on
each rank. All that `ask` sends makes 0.4 MB on each rank, and the eight files have 3.3 MB, besides what the programs log
anyway. A pass of 4 rows had 3.7 KB with stand-ins for the kernels, and one of 1 row 1.6 KB.

**How much slower it is.** This is calculated, not measured. A prompt with 128 rows or more on a rank copies 215 MB on the GPU,
and then one thread of the CPU reads them. That is about 0.07 s for the pass, most of it for the CPU. A pass of one token takes
about 1 ms more. Both programs also need 215 MB more of the GPU's memory. So neither says how fast the engine is, and `mover`
and the library without the patch are the ones to serve with.
