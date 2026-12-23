# The ring

The mover's part for the network between the four ranks. A kernel fills a slot of the slab and raises a flag. The thread
here writes the pieces into the other ranks' slabs over RDMA, adds up what has to be added up, and tells the kernel when
its slot is free again. It decides nothing: which piece goes where is a table of the Rattle package `rounds`.

| File | From ds41-fast |
| :--- | :--- |
| `net.rs`, `verbs.rs` | `rdma_direct4.cpp`, `ds41_wormhole_roce.hpp`: devices, sockets, and the calls to libibverbs, which is loaded when it runs |
| `link.rs` | `rdma_direct4.cpp`: one queue pair with its memory, for RDMA writes with flags or for messages |
| `layout.rs`, `slab.rs` | `ds41_gpu_direct_ring.hpp`: where everything lies in the slab, and its flags |
| `rounds.rs` | The same functions as the package `rounds`. `rounds_table` answers the questions of `tests/rounds_diff.cpp` with them |
| `serve.rs` | `GpuDirectRingProxy` of `gpu_direct_ring.cpp`: the thread, its waits, its ends |
| `sum.rs`, `cpu.rs` | The sums of the reduce-scatter, with three helpers for long ones, and what the CPUs are told |
| `hosts.rs`, `drive.rs` | The exchanges of `06_cluster_mesh.cuh` that the CPU does itself, and how long ones are cut up |
| `mesh.rs` | `06_cluster_mesh.cuh`: how the ranks find each other, agree, and end |

`mover-common` has what this and `mover-disk` share. Each `unsafe` block says why it holds.

## Settings that were settled

These environment variables are gone, and their defaults are the code: `DS41_ROCE_QP_TIMEOUT` (10),
`DS41_RDMA_TRAFFIC_CLASS` (0), `DS41_RING_RSAG_THREADS` (4), `DS41_RING_RSAG_PAR_MIN_ELEMS` (16384), `DS41_HOST_WFET`,
`DS41_PROFILE_SKEW` and `DS41_P38A_PROF` (all off). So are GID index 3, an MTU of 1024, two rails with the devices
`rocep1s0f0` and `roceP2p1s0f0`, control messages over RDMA, and the ring for the all-gathers of a prefill. The bounds
between the ways to do a collective (24,576 and 524,288 items, and pieces of 12 MiB) belong to the caller, as they
decide which operation it asks for. SparkNet, the neighbour ring, and rings of two or three aren't here.

## What the caller still has to do

As in the C++, a rank goes on if it can't set up its queue pair for messages, and only that rank knows. So before any rank
uses `messages`, all have to agree over the sockets that each has its own. In the C++ that is
`exchange_and_agree_capabilities`, which isn't here.

## Where it differs from the C++ on purpose

- **Every wait ends.** In the C++, `accept` and the reads from a socket while the ranks find each other have no limit.
  Here the whole start has 180 s.
- **A wait for 5 s counts from the last thing that moved**, and not from the start of an operation.
- **A link is set up once.** In the C++ the higher rank of a pair begins again up to 20 times, whatever went wrong. Here
  only the connection of the sockets is tried again, and all ranks stop at once if one of them ends.
- **The first fault stays.** The C++ ORs a new one onto it, and the codes aren't bits.
- **Settings have to be the same on all ranks.** The C++ agrees on one of them without a word.
- **What nobody asks for is refused**: the operations 2, 5, 9 and 13, the splits 4096 and 3840 into two waves, and sums
  of fewer than 16 numbers.
- **A row that comes twice** when the ranks gather rows is an error. The C++ counts only how many there are.
- **A failed exchange between CPUs stops the ring too**, and so do two ranks that send different sizes.
- **Messages** are copied out before their buffer goes back to the card, and no more than 48 are on their way.
- **A half of a sum** is added up as soon as its rail has it, also in the operations with waves.
- **Statistics** other than counts of operations and writes aren't kept.

## How it was checked

`tests/trace/verbs` has a stand-in for libibverbs. Four processes on one computer share memory, and the stand-in
delivers writes in any order that RDMA allows, late, or not at all. `run.py` there makes scripts of operations and

- compares what each rank gets with plain arithmetic, for this ring, for ds41-fast's, and for rings with ranks of both.
  As soon as a slot may be filled again, the simulated kernels spoil it;
- compares what this ring and ds41-fast's post, queue pair by queue pair;
- lets a call fail in one rank, or pulls a cable, and looks at how all four end, and at what is left of the card's
  objects. All have to stop, except when a queue pair could be made with less room, or the one for messages is missing;
- looks whether two ranks ever send something long to the same one at once, in operations that go in phases.

`layout.sh` there compares the header that the stand-in is built from with the real one of libibverbs.

The unit tests also passed as an ARM64 program, in an emulator.

Not checked: a real card, a whole ring on ARM64, and any speed.
