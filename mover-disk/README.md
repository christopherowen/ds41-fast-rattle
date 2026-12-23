# The disk

The mover's part for the two things that ds41-fast reads from the disk while it runs: the Engram tables, and parked
conversations. It decides nothing. Which rows are needed is up to the engine, and what the file for conversations holds
where is up to the Rattle package `store`.

| File | From ds41-fast |
| :--- | :--- |
| `rules.rs` | The same functions as the Rattle package `reads`: how reads are cut up, filled up and counted. `reads_table` answers the questions of `tests/reads_diff.cpp` with them |
| `uring.rs` | `ds41_engram_uring.hpp`: the queues that a program shares with the kernel |
| `reader.rs` | `RawUringEngramReader` and `ReadRings` of the same file: batches, waits, cancelling, the probe of the disk, and `pread` where there is no `io_uring` |
| `keep_awake.rs` | `EngramApstKeepalive` and `CpuDmaLatencyGuard`: a read every 7 ms, so that the disk doesn't go to sleep |
| `kv.rs` | The parts of `Store` in `ds41_nvme_kv_store.hpp` that touch the file, and `Reader` in `ds41_nvme_kv_tier.hpp` |
| `crc.rs` | `block_crc`: a CRC32C for each quarter of a block of 1 MiB |

`mover-common` has what this and `mover-ring` share: errors, page-aligned memory, and the barrier before the GPU sees
something.

## Settings that were settled

These environment variables are gone, and their defaults are the code: `DS41_ENGRAM_URING_PAD` (auto: the probe
decides), `DS41_CPU_DMA_LATENCY_ZERO` (on), `DS41_ENGRAM_URING_TIMEOUT_MS` (15000), `DS41_ENGRAM_READ_RINGS` (4),
`DS41_ENGRAM_KEEPALIVE_ROTATE` and `DS41_ENGRAM_STALL_LOG` (off). So are 512 requests in a queue, 128 KiB for a request,
a keep-alive read every 7 ms, and four threads that read blocks. The size of the file, where it is, how long a
conversation stays, and how fast it is written belong to the engine.

## Where it differs from the C++ on purpose

- **Reads that didn't end are cancelled.** The C++ asks `#if defined(IORING_OP_ASYNC_CANCEL)`. That is an `enum`, so its
  code for that is never compiled.
- **Requests that the kernel hasn't taken are taken back first.** Else the call that should cancel would begin them.
- **A buffer that may still be written to is lost for good.** `has_lost` says so. The four readers share one buffer
  here, and in the C++ each has its own. So none of them reads any more then.
- **It needs two features of Linux 5.11**: one mapping for both queues, and a time limit for a wait. Without them it
  uses `pread`, as it does if there is no `io_uring`.
- **The kernel gets to know both buffers or none.** The C++ tries again with one.
- **Reads always have to be aligned**, also if the file isn't read around the cache.
- **`start`, `look` and `wait`** take the place of a callback for when the disk has begun.
- **The caller says which reader reads what.**
- **A thread that hangs in a read is left alone** with its file and buffer. The C++ waits for it when it ends.

## How it was checked

- `tests/reads_diff.cpp` asks `rules.rs` the same as the Rattle package.
- `tests/trace/disk` has a stand-in for the calls to Linux. It answers in any order, late, twice, or not at all, takes
  some of the requests, and lets calls fail. `run.py` there lets ds41-fast's readers and these do the same work, and
  compares every call, all bytes, all sums and the file.
- `tests/files.rs` has what no script uses: who may open the file, room on the disk, wrong sums, the keep-alive reads,
  and four readers at once. It runs with and without the stand-in. Without it, it also passed as an ARM64 program in an
  emulator, with that computer's instructions for CRC32C.

All nine tests of `tests/files.rs` also passed on an ASUS GX10 (GB10), on ext4 on NVMe, with Linux
`7.0.0-1019-nvidia-64k` and its 64 KiB pages. `readers_share_the_work` checked the contents of 4096 pages of 4 KiB.
A passing test alone would allow the fallback to `pread`. In a second run `strace` showed four opens with `O_DIRECT`,
four successful `io_uring_setup` calls, a buffer registration on each ring, and calls to `io_uring_enter` but none to
`pread64`.

To repeat it, build with `cargo test --locked --release --test files --no-run` here. Run the executable it names on
the host as `$files`, with `DISK_ROOT` exported to a writable directory on the disk to check, without the stand-in:

```sh
"$files" --test-threads=1 --nocapture
strace -f -e trace=openat,io_uring_setup,io_uring_register,io_uring_enter,pread64 \
    "$files" --exact readers_share_the_work --nocapture
```

Not checked: a disk that is slow with few reads, or any speed.
