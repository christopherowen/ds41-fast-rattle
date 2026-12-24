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

The disk is read by `mover-disk`, and the links between the ranks are those of `mover-ring`. Nothing here knows of a GPU.
`mover/src/engram/disk.rs` ties it to the mover: it has the memory that the GPU copies from, and starts the kernel that
makes numbers of the rows.

## How a pass gets its rows

- `ahead` gives rows to the threads that a later pass will ask for. They only go into memory. Calls with up to 192
  tokens go before longer ones, and passes before all of them. Layer 14's thread waits while layer 1's reads for a pass.
- `begin` lets both threads read all that a prompt's pass needs of this rank.
- `fetch` waits for them, and then the ranks exchange the rows. A prompt's first fetch in a layer exchanges the rows of
  the whole pass, and the next ones find them in place. Any other fetch is a decode pass.
- All exchanges are made by the thread that calls `fetch`. All ranks make the same calls, so they make the same
  exchanges in the same order. An exchange waits 5 s for the others, as in ds41-fast, so the ranks should have loaded
  before the first one. In that one they also compare their files.

Each row travels with its number in the pass. Every rank computes which numbers come from whom, and compares them with
what comes. So a row that is missing, comes twice, or belongs elsewhere stops the mover.

Any error does. The other ranks then notice that nothing comes, and stop too: in the tests below after 7 s at most.

## Settings that were settled

These environment variables are gone, and their defaults are the code: `DS41_ENGRAM_PREFETCH`, `DS41_ENGRAM_COALESCE`,
`DS41_ENGRAM_SPARSE_A2A`, `DS41_ENGRAM_DECODE_COMPACT_ROCE`, `DS41_ENGRAM_GPU_DEQUANT`, `DS41_ENGRAM_DIRECT_DST`,
`DS41_ENGRAM_DRAFT_PREFETCH`, `DS41_ENGRAM_LOOKAHEAD`, `DS41_ENGRAM_PF_PIN` and `DS41_STARTUP_PRETOUCH` (on),
`DS41_ENGRAM_COALESCE_GAP_PAGES` (1), `DS41_ENGRAM_READ_RINGS` (4), `DS41_ENGRAM_PRIO_L1` (2),
`DS41_ENGRAM_SAFETY_FLOOR_MIB` (9216), `DS41_ENGRAM_CACHE_MIB` (by the free memory), `DS41_ENGRAM_LEGACY_HASH`,
`DS41_ENGRAM_FUSE_DECODE`, `DS41_ENGRAM_ASYNC_ROCE_PREFILL`, `DS41_ENGRAM_KEEPALIVE_ROTATE` and
`DS41_ALLOW_NO_ENGRAM` (off). `DS41_ENGRAM_ASYNC_ROCE` and `DS41_ENGRAM_PAR_CACHE` are on in ds41-fast, and what they
switch is done in another way here. `DS41_ENGRAM_DIR` is gone too: whoever makes the store says where the files are.

## How it was checked

- `tests/engram_diff.cpp` asks `rules.rs` the same as the Rattle package, by way of `engram_table`.
- `tests/trace/engram` makes tables with the real numbers of rows and holes where nobody looks. Four processes on one
  computer fetch rows from them, with the stand-in for the network of `tests/trace/verbs`, and with `pread` or the
  stand-in for `io_uring` of `tests/trace/disk`. Every byte that a rank gets is compared with what ds41-fast's own hash,
  header and places find in the same files. `run.py broken` lets a rank die, files be too short, wrong or cut off, and
  the disk fail.
- `run.py mover` does the same as `right` with `mover/src/engram/disk.rs`, by way of `engram_disk` in `mover`. The
  stand-in for the driver copies the rows and uses a table of the numbers the GPU would give. The test compares what
  a layer finds in its place, and checks that nothing else was written there.
- Unit tests: `cargo test`.

### The rows on one GPU

`gpu` first checks the same bytes as `right`. It then sends the rows of all four local processes to one GPU and
compares ds41-fast's kernel, `decode_rows` and the table used by `mover`. It also tries every scale with every code.
Without this comparison, both sides of `mover` could be wrong in the same way: `files.cpp` and `kernel.cpp` use the
same table. For [scale 255](../docs/ds41-fast-bugs.md#36-the-engrams-cpu-and-gpu-disagree) they were.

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
# On the Spark, in a fresh folder on a disk with sparse files, with the real driver on the library path:
python3 tests/trace/engram/run.py "$out" "$(mktemp -d)" gpu 2 4
python3 tests/trace/engram/run.py "$out" "$(mktemp -d)" gpu 1 9
```

The first two scripts use both file formats. The last has a prompt of 8,001 tokens and decode passes between its
layers. The tables are made up. The network is a stand-in, and the GPU reads the result of the fetches, not the
mover's staging buffers. This doesn't check `Disk`'s streams on a GPU, four machines, or speed.
