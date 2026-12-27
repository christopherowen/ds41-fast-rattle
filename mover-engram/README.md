# The Engram's rows

The mover's part that brings what layers 1 and 14 look up. Each rank has a quarter of both tables on its disk. A thread
for each layer reads this rank's rows and keeps the ones that were used last in memory. When a pass fetches rows, the
ranks exchange them. [docs/engram.md](../docs/engram.md) says what of ds41-fast's store runs by default, and what was
left out.

| File | From ds41-fast |
| :--- | :--- |
| `rules.rs` | The same functions as the Rattle package `engram`: which rows, whose, where, what is kept, who gets what |
| `files.rs` | `ExactHash::load`, `ExternalEngramStore::open` and `BalancedShardHeaderV2`: the files and their checks |
| `layer.rs` | `resolve_and_fetch_owned_rows` and the first half of `prepare_local_rows_sparse_a2a`: a layer's rows out of memory or from the disk |
| `store.rs` | `start_prefetch`, `prefetch_worker_loop`, `finish_sparse_a2a`, `run_decode_compact_gather`: threads, passes and exchanges |

The disk is read by `mover-disk`, and the links between the ranks are those of `mover-ring`. Nothing here knows of a
GPU. `mover/src/engram/disk.rs` ties it to the mover: it has the memory that the GPU copies from, and starts the
kernel that makes numbers of the rows.

## How a pass gets its rows

- `ahead` gives tokens to the threads whose rows a later pass will ask for. They only go into memory. The threads find
  out themselves which rows those are, so the call returns at once. Calls with up to 192 tokens are for drafts. Longer
  ones are chunks of prompts, and are read in pieces of 192 tokens, only while neither layer reads for a pass. Passes
  come before both kinds. Layer 14's thread waits while layer 1's reads for a pass.
- `begin` lets both threads read all that a prompt's pass needs of this rank.
- `fetch` waits for them, and then the ranks exchange the rows. A prompt's first fetch in a layer exchanges the rows of
  the whole pass, and the next ones find them in place. Any other fetch is a decode pass.
- All exchanges are made by the thread that calls `fetch`. All ranks make the same calls, so they make the same
  exchanges in the same order. An exchange waits 5 s for the others, as in ds41-fast, so the ranks should have loaded
  before the first one.
- `agree` comes before all of them, with the order `Warm`: the ranks compare their files.

Each row travels with its number in the pass. Every rank computes which numbers come from whom, and compares them with
what comes. So a row that is missing, comes twice, or belongs elsewhere stops the mover.

Any error does. It says when this rank asked, when it had its own rows, and when it gave up, in seconds since 1970. So
the messages of all ranks together show who was late, and whether that was because of its disk. The other ranks notice
that nothing comes, and stop too: in the tests below after 7 s at most.

## TP2 timing

Set `DS41_TP2_ENGRAM_TIMING=1` to print cumulative `[engram_timing]` lines on store shutdown. Each rank reports
layers 1 and 14 separately for prompt tickets, small fetches (`few`) and completed read-ahead slices (`ahead`).
Empty groups are omitted. `lookups` counts local rows requested, including duplicates. `unique_misses` sums the
distinct missing rows in each job before page coalescing. It does not count physical reads.

`wait_ms` measures foreground time waiting for local rows. `stage_exchange_ms` covers host staging and exchange
with peers. Both exclude subsequent GPU copies and kernels. `worker_ms` measures background cache lookup and fill,
including disk reads and, for read-ahead, row discovery. Worker time overlaps foreground work.

### Isolating prompt reads

The standalone probe exercises one rank and one layer on a local Linux host. It expects a pack directory and
a text manifest with one `label|id,id,...` per line. It uses paired sequence-parallel row order, a fresh
150 MiB software cache per case and no GPU, expert traffic or peer exchange.

```sh
cargo build --release --locked --manifest-path mover-engram/Cargo.toml --bin tp2_engram_probe
probe=mover-engram/target/release/tp2_engram_probe
"$probe" "$PACK" 1 1 prose.ids single
"$probe" "$PACK" 1 1 prose.ids parallel
DS41_ENGRAM_READER_CPUS="$CPUS" DS41_ENGRAM_LANES=1 "$probe" "$PACK" 1 1 prose.ids parallel
DS41_ENGRAM_READER_CPUS="$CPUS" DS41_ENGRAM_LANES=wide "$probe" "$PACK" 1 1 prose.ids parallel
```

Set `CPUS` to three distinct available helper CPUs outside the worker's CPU (7 for L1, 8 for L14).
Compare output digests, misses, submitted pieces, registration and elapsed time within each rank/layer.
Repeat for layer 14. Parallel mode applies the L1 policy to either file. The live L14 foreground policy
only uses its helper CPUs (`DS41_TP2_ENGRAM_FOREGROUND_CPUS`) once the consumer reaches the ticket.

The default shares a 16 MiB buffer, joining helpers on each slab. With `DS41_ENGRAM_LANES=1` one team
processes all large L1 misses in disjoint portions of that buffer. `wide` gives each active reader its
own 16 MiB buffer, up to 48 MiB extra per rank. Small reads still use only the primary buffer.

## What stops the start

With these the answer to `Load` is `Failed`, and the message has the file's path. ds41-fast checks the first three too:

- The hash's file is missing, has another length or a wrong checksum, or is that of another model.
- A table is missing or too short.
- A table's header has a wrong checksum, is that of another layer or rank, or has other heads than the hash finds.
- A table is on a file system without `O_DIRECT`, or the system has no `io_uring` (as in most containers). ds41-fast
  goes on without them, and each pass then waits for the disk. Our start ends instead.
- There is no memory for the cache.

At `Warm` the ranks stop if they have another hash, share out the rows in another way, or if two of them have the same
file. Its name is in the message. To see that, `Table::mark` reads 16 pages of each file.

A table without a header doesn't say whose it is, and ds41-fast doesn't notice either. If two ranks have each other's
file under their own name, the mover starts and finds wrong rows. `engram_manifest.json` has the SHA-256 of each file by
its name, so compare that once with `sha256sum` on every rank after copying. A file has 24 GiB, too much for each start.

## Memory

`keep` takes all memory of the cache at once, and writes to it, so that it can't be missing later. The mover calls it at
the end of `Load`, when all else has its memory:

| Free then, by `MemAvailable` | For rows |
| :--- | :--- |
| 37,888 MiB or more | 24,576 MiB |
| 13,568 to 37,887 MiB | what is free but for 13,312 MiB: 4 GiB for slabs, and 9 GiB that stay free. In whole 64 MiB |
| 12,288 to 13,567 MiB | what is free but for 12,288 MiB, and 256 MiB at most |
| less | nothing: all rows are read from the disk, and nothing stops |

The 4 GiB for slabs are less if fewer are left to map. The index of the cache is part of these numbers, as in ds41-fast.
A row takes 284 bytes, 264 of them for itself, so 24 GiB keep 90.7 million rows.

Beside the cache the store takes:

- 33 MiB for the files: a buffer of 16 MiB for each layer, and the hash. Measured.
- Pinned memory for the rows that the GPU copies: 52 MiB if passes have up to 16,384 rows, and 27 MiB for 8,192. On
  the GPU 15 MiB. Both computed: two times 192 rows and 640 or a quarter of a pass and 2, and 2,304 and 192 rows, of
  6,336 bytes.
- What a pass sends and gets. This grows with the longest pass so far, and then stays.

`run.py memory` measures that nothing else grows. Four ranks read 20 times as many rows as their caches keep, and what
each of them holds is the same in both halves of the run: 515 MiB with caches of 16 MiB (33 prompts of 3,000 tokens),
and 564 MiB with 64 MiB (132 prompts). 430 MiB of that belong to the links, which the mover has anyway. At the start
each cache takes exactly its size, also with 1,024 MiB. The index of a layer's half of 24 GiB stays at 865 MiB while
181 million rows go through it (`cargo test --release -- --ignored`).

## Settings that were settled

These environment variables are gone, and their defaults are the code: `DS41_ENGRAM_PREFETCH`, `DS41_ENGRAM_COALESCE`,
`DS41_ENGRAM_SPARSE_A2A`, `DS41_ENGRAM_DECODE_COMPACT_ROCE`, `DS41_ENGRAM_GPU_DEQUANT`, `DS41_ENGRAM_DIRECT_DST`,
`DS41_ENGRAM_DRAFT_PREFETCH`, `DS41_ENGRAM_LOOKAHEAD`, `DS41_ENGRAM_PF_PIN` and `DS41_STARTUP_PRETOUCH` (on),
`DS41_ENGRAM_COALESCE_GAP_PAGES` (1), `DS41_ENGRAM_READ_RINGS` (4), `DS41_ENGRAM_PRIO_L1` (2),
`DS41_ENGRAM_SAFETY_FLOOR_MIB` (9216), `DS41_ENGRAM_CACHE_MIB` (by the free memory), `DS41_ENGRAM_LEGACY_HASH`,
`DS41_ENGRAM_FUSE_DECODE`, `DS41_ENGRAM_ASYNC_ROCE_PREFILL`, `DS41_ENGRAM_KEEPALIVE_ROTATE` and
`DS41_ALLOW_NO_ENGRAM` (off). `DS41_ENGRAM_ASYNC_ROCE` and `DS41_ENGRAM_PAR_CACHE` are on in ds41-fast, and what they
switch is done in another way here. `DS41_ENGRAM_DIR` is gone too: whoever makes the store says where the files are. The
mover gets the paths as arguments, and leaves 4 GiB for slabs (`DS41_KV_VMM_ENGRAM_RESERVE_MIB`).

## How it was checked

- `tests/engram_diff.cpp` asks `rules.rs` the same as the Rattle package, by way of `engram_table`.
- `tests/trace/engram` makes tables with the real numbers of rows and holes where nobody looks. Four processes on one
  computer fetch rows from them, with the stand-ins for the network of `tests/trace/verbs` and for `io_uring` of
  `tests/trace/disk`. Every byte that a rank gets is compared with what ds41-fast's own hash,
  header and places find in the same files. `run.py broken` lets a rank die, files be too short, wrong or cut off, and
  the disk fail.
- `run.py mover` does the same as `right` with `mover/src/engram/disk.rs`, by way of `engram_disk` in `mover`. The
  stand-in for the driver copies the rows and uses a table of the numbers the GPU would give. The test compares what
  a layer finds in its place, and checks that nothing else was written there.
- Unit tests: `cargo test`.

"An exchange took too long" means that another rank came over 5 s late or is gone. The tests hit this on a busy host
when the tables weren't in its memory: in all 3 of 3 runs a rank was 5.3 to 10.8 s late, and everything written before
that had arrived. With a limit of 60 s, 2 of 2 runs were right, with a rank up to 5.8 s late. A rank waits up to 40 s
for its own disk, so a slow disk in one rank shows up in the others as this message.

Once it also came in a run of whole movers, which `tests/trace/four.py` started for script 3 on the busy host. Then 10
of 10 runs with clocks in them were right. In these the slowest rank came 1.96 s after the first one. So a rank that got
no processor for some seconds may have been the reason, but no run has shown it.

Not checked: real tables, a real disk, a real network, and any speed. `try_tables` reads real tables on one Spark, says
how long that takes for passes of 1 to 8192 tokens, and compares the bytes with an ordinary read. Nobody has run it
there. So far it has read files with holes, also in an emulated ARM64 computer with the Sparks' kernel, its `io_uring`
and ext4, and with a stand-in that puts something into the holes. It noticed each of 4 reads with wrong bytes, tables
that are mostly empty, and a system without `io_uring`. In the emulated computer `run.py right 1 4` was right too, with
`REAL_DISK=1` and the tables in memory, and so was `right 2 4` with them on ext4, once an exchange was allowed to take
600 s on the busy host. [one-spark.md](../docs/one-spark.md#6-is-the-disk-quick-enough-for-the-engram)
says how to run it. The kernel has its own test:

### The rows on one GPU

`gpu` first checks the same bytes as `right`. It then sends the rows of all four local processes to one GPU and
compares ds41-fast's kernel, `decode_rows` and the table used by `mover`. It also tries every scale with every code.
Without this comparison, both sides of `mover` could be wrong in the same way: `files.cpp` and `kernel.cpp` use the
same table. For [scale 255](../docs/ds41-fast-bugs.md#37-the-engrams-cpu-and-gpu-disagree) they were.

The build below checks `decode_rows` with Lean. For `n` rows the launch needs `264 * n` bytes and `256 * n`
outputs, and the mover launches `n` blocks of 256 threads. The ratio alone would also admit 33 bytes for 32
outputs, but the first scale is at byte 256. Lean checks both reads and the write, that no two threads write the
same word, and that a covering grid writes every word. It doesn't check the value written. That's what `gpu` tests.

To try the proofs, change one thing at a time in `kernels/streams/src/engram.rs` and rebuild `streams`. Reading
scales at `257 + thread / 32` instead of `256 + thread / 32` goes past the row. Writing `out[row * 256]` makes
the threads collide. Guarding with `at + 1 < out.len()` leaves the last word unwritten. Each must fail verification.

With CUDA 13.5, the checkouts of `upstreams.json` and `DS41` pointing to ds41-fast:

```sh
(cd kernels/streams && cargo oxide build --arch sm_121a)
(cd mover-engram && cargo build --release --locked --bin engram_rank)
out=$(mktemp -d)
bash tests/trace/engram/build.sh "$DS41" "$out" kernels/streams/ds41_streams.ptx
cp mover-engram/target/release/engram_rank "$out/"
# On the Spark, in a fresh folder in memory, with the real driver on the library path. One such run takes up to 10 GB:
python3 tests/trace/engram/run.py "$out" "$(mktemp -d -p /dev/shm)" gpu 2 4
python3 tests/trace/engram/run.py "$out" "$(mktemp -d -p /dev/shm)" gpu 1 9
```

`tools/mover-arm64.sh` with the steps `library`, `parts` and `rows` makes the same folder on an x86-64 computer, see
[one-spark.md](../docs/one-spark.md#5-are-the-engrams-rows-right-on-the-gpu). With `REAL_DISK=1` the ranks read with the
system's own `io_uring`.

The first two scripts use both file formats. The last has a prompt of 8,001 tokens and decode passes between its
layers. The tables are made up. The network is a stand-in, and the GPU reads the result of the fetches, not the
mover's staging buffers. This doesn't check `Disk`'s streams on a GPU, four machines, or speed.
