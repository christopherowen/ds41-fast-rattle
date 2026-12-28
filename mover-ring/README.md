# The ring

The mover's part for the network between the four ranks. A kernel fills a slot of the slab and raises a flag. The thread
here writes the pieces into the other ranks' slabs over RDMA, adds up what has to be added up, and tells the kernel when
its slot is free again. It decides nothing: which piece goes where is a table of the Rattle package `rounds`.

The four ranks are joined by a switch, or by [cables between neighbours](#a-ring-of-cables). The kernels, the slab, the
thread and the results are the same for both.

| File | From ds41-fast |
| :--- | :--- |
| `verbs.rs` | `rdma_direct4.cpp`, `ds41_wormhole_roce.hpp`: devices, and the calls to libibverbs, which is loaded when it runs |
| `link.rs` | `rdma_direct4.cpp`: one queue pair with its memory, for RDMA writes with flags or for messages |
| `layout.rs`, `slab.rs` | `ds41_gpu_direct_ring.hpp`: where everything lies in the slab, and its flags |
| `rounds.rs` | The same functions as the package `rounds`. `rounds_table` answers the questions of `tests/rounds_diff.cpp` with them |
| `serve.rs` | `GpuDirectRingProxy` of `gpu_direct_ring.cpp`: the thread, its waits, its ends |
| `sum.rs`, `cpu.rs` | The sums of the reduce-scatter, with three helpers for long ones, and what the CPUs are told |
| `hosts.rs`, `drive.rs` | The exchanges of `06_cluster_mesh.cuh` that the CPU does itself, and how long ones are cut up |
| `mesh.rs` | `06_cluster_mesh.cuh`: what a rank tells the others, how it connects with them, and how it ends |
| `map.rs` | `ds41_sparknet_config.hpp`: the file that says which device is at which cable |
| `sparknet.rs`, `library.rs` | `ds41_sparknet_transport.cuh`: the calls to `libsparknet_roce.so`, which is loaded when it runs |
| `cables.rs` | `ds41_sparknet_transport.cuh`: how the ranks of a ring of cables connect, and what their CPUs exchange |
| `bin/ring_rank/` | A rank for the tests. It has the sockets of `rdma_direct4.cpp`, so that ranks of ds41-fast can be in its ring |

`mover-common` has what this and `mover-disk` share. Each `unsafe` block says why it holds.

## Settings that were settled

These environment variables are gone, and their defaults are the code: `DS41_ROCE_QP_TIMEOUT` (14),
`DS41_RDMA_TRAFFIC_CLASS` (0), `DS41_RING_RSAG_THREADS` (4), `DS41_RING_RSAG_PAR_MIN_ELEMS` (16384), `DS41_HOST_WFET`,
`DS41_PROFILE_SKEW` and `DS41_P38A_PROF` (all off). So are an MTU of 1024, two rails, control messages over RDMA, and
the ring for the all-gathers of a prefill. The bounds between the ways to do a collective (24,576 and 524,288 items, and
pieces of 12 MiB) belong to the caller, as they decide which operation it asks for. Rings of two or three aren't here.

For a ring of cables these are constants too: `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` (24,576),
`SPARKNET_ROCE_TRAFFIC_CLASS` (0), the wake-up of sleeping threads (on), and `DS41_RING_RSBAL_MIN_BYTES` (4,096, as in
ds41-fast without a switch). `libsparknet_roce.so` still reads variables of its own, among them
`SPARKNET_ROCE_PROXY_CPU` and `SPARKNET_ROCE_QP_TIMEOUT`.

## Two CPUs

For two ranks, `hosts::Pair` takes one connected `link::Link` to the other rank. After both ends connect,
call `Pair::start` on both. It checks the rank numbers. Then the two ranks make the same calls with the same sizes, in order.
An error stops the pair.

- `small` gathers up to 16 MiB per rank, rank 0 first. Four ranks exchange one block each and then whole pairs, so each
  rank can contribute at most 8 MiB there.
- `best` compares each candidate once. As in `hypercube_allreduce_argmax`, a tie goes to the lower token. If a score is
  NaN, neither comparison succeeds and each side keeps its own candidate.

This covers the two host exchanges only. The GPU ring, weight packs used by the mover and launcher still need four ranks.

## How a ring starts

The library opens no sockets. A rank opens its cards (`Opened::new`) and has an `Offer` then: its queue pairs, addresses
and keys, and the sizes that have to be the same everywhere. Whoever uses it carries the four offers to all ranks, and
decides whether they fit together. The Rattle package `cards` does that for the engine, and `Offer::suits` only refuses
what this rank can't use at all. Then each rank connects (`Opened::connect`), starts its thread once all are connected
(`Opened::start`), and hears from the others (`Mesh::greet`).

The names of the two cards and their GID index are settings (`Cards`), as `DS41_VERBS` is in ds41-fast. The defaults are
`rocep1s0f0`, `roceP2p1s0f0`, and index 3.

A rank goes on if it can't set up a queue pair for messages, as in the C++, and `connect` says which it has. Before any
rank uses `messages`, all have to know that each has its own.

## Who may write into a slot

The slab has three slots for what arrives, so operation s + 3 lands where s was. A rank knows when its own cards have
read what it sends. But nobody tells it when the others have added up or copied what they got. So this has to follow
from something else:

> Before a rank sends operation s + 3, it has waited for something that each other rank sent after it was done with s.

- If a rank does all its operations in one stream, that is always so. It sends s + 1 after it has read s, and the others
  wait for s + 1 before they get to s + 3.
- A piece of more than 512 KiB goes in phases. Both sides first say that they have begun the same operation. So a rank
  that begins s + 3 only when it is done with s is safe, whatever the others know.
- A smaller piece is written at once. If a band is added up after something else was sent, and small operations follow,
  then the third one can land in a slot that a slower rank still adds up. Nothing notices that: the flags are there, and
  only the sum is wrong.
- That can't happen if another operation was sent after s was read, and goes in phases or is added up by the CPUs. The
  ring's thread takes one after the other, and is done with such a one only when all ranks have begun it. So the last,
  small piece of a long gather may go out before the piece before it was read.

So the mover looks at each operation before it launches a kernel for it: `mover/src/cluster/slots.rs`. All ranks launch
the same in the same order. So it is enough that a rank looks at its own streams, and at the events that they waited
for. If an operation breaks the rule, the mover stops and names both operations, that one and the one whose slot it
would get. It also counts the operations, and after each pass compares that with the kernels' own count. Two things it
can't see:

- Kernels of the experts, of the attention and of the drafter send by themselves. The mover counts these operations when
  it waits for them. So for them the error comes after the launch, but before any result goes to the engine.
- If a graph has work on two streams, it is checked as it is recorded. When it runs, all of it counts as one stream.

ds41-fast has no such check. It keeps late bands above 512 KiB (`can_use_w2_decoupled_tx_split_ab` and `dmr_lag1`). All
bands that `long/plan.rs` makes are larger too, 2,361,344 bytes at least, and a unit test goes through all lengths.

**The exam broke it until 24 December**, and no pass did. `ringed` sent a band of 600 rows, 100 bytes, a band of 4 rows
and 100 bytes, before the first band had to be added up everywhere. In 3 of 19 runs on a busy computer a sum was wrong.
If one sum starts 8 s late, it is wrong each time, in 25 places: the 100 bytes. With one band less, or with a second
small band in place of the last 100 bytes, all sums are right in spite of the delay.

`tests/trace/slots.py` looks for such places in a recorded pass, with the streams, events and CPU threads of all four
ranks. It finds those of the old exam, which `slots_test.py` keeps, and `real.sh` runs both. Now the exam keeps to the
rule, and the mover refuses the old bands. On 24 December:

| Recording | Operations of each rank | Reads that were checked | Too early |
| :--- | ---: | ---: | ---: |
| The mover | 19,891 | 463,256 | 0 |
| ds41-fast | 19,398 | 453,640 | 0 |
| The old exam's bands | 18 | 212 | 24 |

And on 26 December, against v0.19.0 and with more kinds of passes:

| Recording | Operations of each rank | Reads that were checked | Too early |
| :--- | ---: | ---: | ---: |
| The mover, at a switch | 25,755 | 603,444 | 0 |
| ds41-fast, at a switch | 25,039 | 585,440 | 0 |
| The mover, in a ring of cables | 25,755 | 855,860 | 0 |
| ds41-fast, in a ring of cables | 25,039 | 829,088 | 0 |

Over cables there are more reads, since the kernels that add up for a partner read a slot too. The mover has a few
passes that ds41-fast doesn't have, and the other way around.

In a ring of cables all of this holds too. A rank's thread is only done with a band that goes in pairs once all four have
begun it: the partner's numbers only go out when the opposite rank has said that it is ready. With the last rows, a rank
raises the flags of the pieces that never come only when it has heard of all others. `slots.py` also finds out if the
kernels that add for a partner come too late, so that the ranks wait for each other.

A kernel that waits sees a flag as raised if it has the operation's number or a higher one. `slots.py` also counts the
waits that could see the number of the third operation after theirs, which would hide that a piece is missing. There are
none among the 1,400,052 waits of 744 phases of 24 December, nor among the 310,116 at a switch and 382,940 over cables
that the mover had on 26 December.

This holds for what was recorded, through a switch and over cables:

- decode passes of 1 to 192 rows: 1 to 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192, and of 1 to 64
  slots;
- prompts of 1 to 40,000 tokens, 41 lengths. The passes have up to 16,384 rows. From 7,168 rows on there are two batches,
  whose bands go together up to 8,192 rows and apart above that;
- prompts in two chunks (2 of 301, 1,001, 5,001 and 9,001 tokens, and 301 and 50), several prompts at once (3 of 300 and
  24 of 64), and a prompt of 9,000 rows that stops twice between layers;
- prompts of 1,200, 9,000, 13,001 and 16,383 rows with a picture. These run in one batch, however long they are;
- the drafter with 1 to 56 slots and up to 7 tokens, and the passes that check its tokens;
- forks, a checkpoint that is restored, a prompt that shares 4,096 tokens, and the Engram's rows in all of these.

## A ring of cables

Each Spark has a cable to the one before it and to the one after it, and there is no switch. What is for the opposite
rank goes through a neighbour. As in ds41-fast, SparkNet does that
([dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking)), a C library with threads of its own.
The library copies what it passes on through the memory of a CPU, and that costs time. So some operations take routes on
which no rank sends anything to the opposite one. `route` in `rounds` chooses, by the same sizes as ds41-fast:

- An operation in phases has two of them. A rank first writes to both neighbours at once, as each has its own cable.
  Then comes the opposite rank, half of its piece each way around.
- If all get the same piece of more than 128 KiB, then it goes around the ring, one half each way, and each rank passes
  on what comes. The opposite rank's piece is there first, and the kernels unpack it first.
- Rows and sums that all get, from 64 KiB on, go to both neighbours. Each neighbour passes one half on to the other one.
- A band of a long prompt, from which each rank needs a sum of its own, goes in pairs above 512 KiB. A rank sends its
  partner (`rank ^ 1`) the numbers for that one and those for the partner's opposite rank. A kernel adds the latter to its
  own, and the sum goes to the other neighbour. So each rank gets one piece of numbers and one of sums.
- The last 128 rows of each rank's block go only to the ranks that read them. These are the next rank, and for rank 3 all
  others. Six pieces go over a cable instead of twelve, and only one of them has to be passed on.

Nothing in the sums changes, so the results are the same to the last bit. In pairs they are `(0 + 1) + (2 + 3)`, and that
is how a kernel adds up four ranks at a switch.

ds41-fast has the same for the sums of decode passes, which the neighbours could pass on or make in pairs. Both are off
by default there, and aren't here.

`Map::load` reads the file that ds41-fast takes in `DS41_SPARKNET_MAP` (its `docs/switchless-ring.md` describes it), and
refuses what the C++ refuses. `cables::Opened` stands for `mesh::Opened`, and has other cards in its `Offer`. From
`start` on, a `Mesh` is a `Mesh`.

**The library** has to be v0.8.0. Our build neither fetches nor builds it. To make it from the tag, on a Spark with the
headers of libibverbs (`libibverbs-dev`):

    mkdir sparknet && git -C dgx-spark-networking archive v0.8.0 | tar -x -C sparknet && make -C sparknet lib

That compiles two C files with `-O2 -std=gnu11 -Wall -Wextra -Werror -fPIC`, and links them with `-libverbs -lpthread`.
ds41-fast compiles the same `_roce_proxy.c` with the same flags into its own library.

`sparknet/build/libsparknet_roce.so` has to be where the loader looks, for example in a folder of `LD_LIBRARY_PATH`. It
is under the Apache License 2.0, and nothing of it is in this repository. A rank asks the library for its version, the
versions of its layouts and the sizes of its two cards (272 and 472 bytes), and refuses anything but v0.8.0. From
v0.9.0 on, the thread that passes things on can sleep until its own rank wakes it, and what a neighbour sends doesn't.
In v0.8.0 it naps for 50 µs and looks again (`mesh_relay_main`, line 4018 of `_roce_proxy.c`), so a rank that sends
late is passed on. Whoever takes a v0.9.x has to leave out `roce_set_host_wake(1)`, as ds41-fast does there, or needs a
patch of the library: a wait with a limit in that thread, which v0.9.4 doesn't have yet.

Before `roce_mesh_create`, ds41-fast sets one thing in v0.8.0: `roce_set_host_wake(1)`. So does this.

**If something is wrong at the start**, each rank that notices it says so, and all stop. The message names the rank, the
card, and the cable that the map has it at:

| | What the ranks at that place say |
| :--- | :--- |
| No cable, or its other end is loose | "RDMA device rocep1s0f1 port 1 not active. The map has rocep1s0f1, at the cable to rank 2. Is that cable plugged in at both ends?" |
| Two cables of a rank are in each other's port | "rocep1s0f0 (10.100.0.11) doesn't reach rank 1 at 10.100.0.12", for each such card. The rank whose cables they are says that it reaches neither neighbour |
| The map has a card that isn't there | "RDMA device mlx5_9 not found. The map has mlx5_9, at the cable to rank 3. This node has …" |
| The interface has no address in the network of the map | "RDMA device roceP2p1s0f1 has no IPv4 RoCE v2 GID in 10.9.9.0/24. The map has roceP2p1s0f1, at the cable to rank 1 …" |
| The map can't be read, or has no such rank | "rank 2 can't use the map /etc/ds41/ring.json: …" |

If two cables are swapped, the library only says that it can't connect. Then `Opened::connect` tries each card by
itself. Linux asks who has an address, and gives up after a second. While the ring runs, a message about a failed write
also has the ports that are down, from `/sys/class/infiniband`.

**Only the stand-in has shown this**, and no real card: that the port of a missing cable isn't active, and that a wrong
address ends in a timeout after about a second. The names of the cards, their ports and their addresses are the
stand-in's as well.

`ring_rank` can try the cables without a GPU and before the engine starts: see
[running.md](../docs/running.md#trying-the-network-before-the-engine).

**If a cable is pulled** while the ring runs, the cards try again for a while (`SPARKNET_ROCE_QP_TIMEOUT`), and then
the library says that it has failed. Nobody connects again, neither here nor in ds41-fast. A try takes 4.096 µs times 2 to the
power of that number, and there are seven more: at the default of 14 about half a second in all. Up to v0.19.0 it was 10, and then
a pause of 30 ms could stop all four Sparks.

| | ds41-fast | Here |
| :--- | :--- | :--- |
| A rank at the cable, with a write of its own on it | The thread stops the ring, and the next look at it fails | The same. The engine gets the library's words as the reason |
| A rank at the cable that only passes things on | `check_ring_fault` asks the library too | `Mesh::is_well` asks it too, before each launch |
| The two others | Notice it when nothing comes for 5 s, or for 10 s between CPUs | The same, or before, because the engine stops all ranks when one fails |
| Afterwards | The mesh is poisoned until the engine starts again | The mover answers `Failed` and ends |

**If a rank stands still**, or a thread of it does, then the others stop too, and say which rank it is. Whoever waits
looks at the flags in its own memory (`late.rs`). Each belongs to a rank, and what comes from the opposite rank to the
neighbour that hands it over. So a message has the rank, and the cable with its cards.

| Who waits | How long | What a rank says |
| :--- | :--- | :--- |
| The ring's thread, for an operation of the kernels | 5 s, `PATIENCE` in `link.rs` | "operation 812: nothing came from rank 2 over the cable to rank 2 (rocep1s0f0, roceP2p1s0f0). …" |
| A kernel, if that thread is done already | as long as it counts, like ds41-fast's | The same. After 3 s the thread writes it to the log too |
| All CPUs, before an order that only came over TCP | 30 s, `LATEST` in `mover/src/early.rs` | As below, with 30 s |
| The CPUs, for an exchange | 10 s, `kDefaultTimeoutUs` | "exchange 3 between the CPUs took longer than 10 s: nothing came from rank 2 …" |
| The same, if the rank's own thread in the library doesn't run | 10 s | "… this rank's own thread sparknet-proxy stands still at exchange 4. …" |

### Can SparkNet's threads miss a wake?

Its thread `sparknet-proxy` sleeps without a limit once the CPUs have had nothing to exchange for 0.5 s. This is the
only such sleep: `sparknet-mesh` and this package's own thread nap for 0.05 to 1 ms at most. So a lost wake would
stop an exchange until this rank begins the next one. By the code of v0.8.0 none is lost, on ARM64 either. This is
SparkNet's code, and nothing of ds41-fast's or ours. The lines are those of `_roce_proxy.c`. The instructions are what
`aarch64-linux-gnu-gcc` 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.2) makes of them with the options of SparkNet's Makefile,
`-O2 -std=gnu11 -Wall -Wextra -Werror -fPIC`:

| The thread, `proxy_main` | | Whoever wakes it, `roce_host_op` and `roce_wake_all` | |
| :--- | :--- | :--- | :--- |
| S1, 2008: "I sleep" | `stlr` | W1, 2163: the new number | `stlr` |
| S2, 2009: counts itself | `ldaddal` | W2, 1823: counts the wake | `ldaddal` |
| S3, 2010: has somebody woken it? | `ldar` | W3, 1825: does anybody sleep? | `ldar` |
| S4, 2016: is there a new number? | `ldar` | W4, 1828: takes "I sleep" back | `swpal` |
| S5, 2028: `futex` sleeps only if S1 still stands | system call | W5, 1829: `futex` wakes it | system call |

- ARM64 lets a load pass an older store. But no `ldar` passes an older `stlr` or `ldaddal`. So S3 stays behind S2, and
  W3 behind W2. Then either S3 sees the wake, or W3 sees the sleeper. Without the LSE instructions both `ldaddal` are
  `ldaxr` and `stlxr`, and the same holds.
- If W3 sees the sleeper, then it saw S2, and S1 is older than that. So W4 finds "I sleep" and takes it back. The kernel
  compares under a lock: the thread either doesn't sleep at all, or W5 finds it.
- If S3 sees the wake, the thread looks at the number again. W1 is older than W2, so the new one is there.
- `roce_stop` (2142) doesn't count a wake. It says "stop" (`swpal`), takes "I sleep" back (`stlr`) and wakes the
  thread. If S1 comes after that, the thread looks at "stop" behind S1 and S2 (`ldar`, 2017), and finds it. If S1
  comes before, the kernel compares as above. By the rules of C alone the second look wouldn't have to find it, since
  it is no `seq_cst` one, but the instructions leave no other way.

The GCC of a Spark may be another one. `python3 tests/sparknet_sleep.py libsparknet_roce.so` reads the finished library
there, and says YES if the instructions of these steps are the same or keep the same order. `sparknet_sleep_check.py`
has tried it on 38 libraries. 15 are right ones, with `-O0` to `-O3` and for older and newer CPUs, and it said YES to
all of them. In the others a step was weaker, was gone or had changed its place, or the names were taken out, and it
said NO to each.

x86-64 would hide a missing order, so running it there proves nothing about that. What a test there can show is each
order in time. `run.py V asleep cables` holds both sides at nine places for up to 1 ms (`held.py`, a changed copy of
the library's source). In 15 rings the thread slept 11,822 times. In 286 cases it saw the wake by itself, in 130 the
kernel saw it, and none was lost. If the thread does S3 and S4 before S1, as if they had been moved, 32 are lost in one
ring, so the test would notice.

## Where it differs from the C++ on purpose

- **Every wait ends.** In the C++, `accept` and the reads from a socket while the ranks find each other have no limit.
  Here nothing waits for another rank before all are connected. The sockets of `ring_rank` have 180 s.
- **A wait for 5 s counts from the last thing that moved**, and not from the start of an operation.
- **A link is set up once.** In the C++ the higher rank of a pair begins again up to 20 times, whatever went wrong.
- **The first fault stays.** The C++ ORed a new one onto it until v0.18.0, and the codes aren't bits.
- **Settings have to be the same on all ranks.** The C++ agrees on one of them without a word.
- **What nobody asks for is refused**: the operations 2, 5, 9 and 13, the splits 4096 and 3840 into two waves, and sums
  of fewer than 16 numbers.
- **A row that comes twice** when the ranks gather rows is an error. The C++ counts only how many there are.
- **A failed exchange between CPUs stops the ring too**, and so do two ranks that send different sizes.
- **Messages** are copied out before their buffer goes back to the card, and no more than 48 are on their way.
- **A kernel that doesn't say that its numbers are there** is an error of its own, and its own rank has it: "this rank's
  own GPU didn't put its numbers in place in time". In ds41-fast it is the same one as for a peer that is late. That also
  goes for the sums that a kernel makes for the partner in a ring of cables.
- **A half of a sum** is added up as soon as its rail has it, also in the operations with waves.
- **A wait that takes too long names the rank and the cable.** ds41-fast says "fault 5", or what the library says, which
  has neither.
- **Statistics** other than counts of operations and writes aren't kept.

In a ring of cables also:

- **Only a ring of four** is taken from a map, and `DS41_SPARKNET_TOPOLOGY` isn't read. SparkNet's own way through a
  switch and its mesh of six cables aren't here.
- **`SPARKNET_ROCE_HOST_WAKE` isn't read.** Threads without work always sleep, as they do by default in ds41-fast.
- **The four offers say more.** The checksum has the count of lanes, the bound for one lane, the size of an exchange and
  the version of the library. The C++ compares the first three and the slab.
- **Both parts of the library are opened, then both are connected, then both started.** In the C++ the part for the CPUs
  is opened after the other one runs. So nothing here waits for another rank before all are connected.
- **The CPUs exchange 16 bytes more before a rank leaves.** The end of an exchange at one rank doesn't say that all
  others have it, as its thread may still have to pass something on. The C++ can stop that thread too early. It does no
  harm there, because nothing is exchanged before the end that anybody needs.
- **No row number from another rank is taken unseen**, as in a ring with a switch.

## How it was checked

`tests/trace/verbs` has a stand-in for libibverbs. Four processes on one computer share memory, and the stand-in
delivers writes in any order that RDMA allows, late, or not at all. `run.py` there makes scripts of operations and

- compares what each rank gets with plain arithmetic, for this ring, for ds41-fast's, and for rings with ranks of both.
  As soon as a slot may be filled again, the simulated kernels spoil it;
- compares what this ring and ds41-fast's post, queue pair by queue pair;
- lets a call fail in one rank, or pulls a cable, and looks at how all four end, and at what is left of the card's
  objects. All have to stop, except when a queue pair could be made with less room, or the one for messages is missing;
- looks whether two ranks ever send something long to the same one at once, in operations that go in phases;
- lets a whole rank stand still for 25 s, or one of SparkNet's threads for good (`late`), and looks whether the others
  name that rank and its cable. And whenever a ring of the other tests has ended well, nothing in it may count as late;
- lets one rank read a slot 0.4 s late, while two small operations and then a long one follow (`behind`). The long one
  gets the same slot, and nobody may write there before that rank has begun it too;
- lets a rank send only when the others have given up, and these look only after that (`after`). They still have to name
  it. In a ring of cables all writes of a rank also get lost from some point on, so that only a part of an exchange
  between the CPUs is there (`lost`). Then nobody may say that all has come;
- leaves out what a kernel of one rank puts in place later, a wave or the sums for its partner (`silent`). That rank has
  to say that it was its own GPU.

`layout.sh` there compares the header that the stand-in is built from with the real one of libibverbs.

With `cables` as the last word, `run.py` does the first three of these for a ring of cables. Then the stand-in has four
devices for each rank, and a queue pair works only between two ends of one cable. The library is the real one, built
from the tag's own sources against the stand-in, so what it passes on goes through its code. Between it and the ranks
sits `sparknet_log.cpp`, which writes down each call: `same` compares those of this ring and of ds41-fast, with a
checksum of the bytes that the CPUs exchange. `like` does that for the writes of four whole movers, which
`tests/trace/four.py` runs. It also plugs cables in wrongly, and looks at what the ranks say. `maps.py` compares
`map.rs` with the C++ over random and broken maps.

`late` had no bad ring on 24 December, out of 32 with cables and 16 with a switch. The run before that had 8 bad ones
with cables. Its outputs are gone, all but two. Of the 32 scripts exactly 8 are of two kinds that the test got wrong,
and the outputs of an earlier run show it for each of them. In four, everything goes around the ring. There the
opposite rank only waits for its two neighbours and names these, and they name the right one. In the other four,
SparkNet's thread that stood still had nothing to pass on, and all results were right. The test expects the first now,
and has another operation for the second.

**`tests/trace/real.sh` failed in 4 of 8 runs with cables**, on a busy computer, with exchanges between the CPUs that
took longer than 10 s. Shown: if one rank is held for 15 s while it reads its weights, the others end like that, and
name it. The test let the ranks begin to exchange something before all had loaded. The engine waits for all of them,
and now the test does too: it passes with a rank held there, and 7 of 7 times without one. Concluded, as those four
logs name no rank: that it was the same there.

`library` starts rings with a wrong library of SparkNet: with none, with one that lacks `sparknet_version_number`, and
with ones that say 0.7.0 and 0.9.0. Each message names v0.8.0.

The unit tests also passed as an ARM64 program, in an emulator.

Not checked: a real card, a real cable, a whole ring on ARM64, and any speed.
