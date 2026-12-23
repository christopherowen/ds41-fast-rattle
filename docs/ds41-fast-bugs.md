# Bugs found in ds41-fast

What the port found in the original's C++, at `6ada186` (v0.15.0). A place in the code is a file and a line of that
commit. Add an entry when you find something, and say how you know. When upstream fixes one, name the commit here and
keep the entry.

- **Confirmed**: a test shows the wrong behaviour in the original code.
- **Read**: it follows from the code, and nobody has run it.
- **Reachable** says if the engine itself can get there. A decoder that accepts nonsense isn't a live bug as long as
  only its own encoder writes to it.

| | What | Effect | How sure | Reachable |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [Some long continuations are refused](#1-some-long-continuations-are-refused) | Slower, never wrong | Confirmed | Yes, for long prompts. Rarely with the default chunk |
| 2 | [Each rank picks its chunk size alone](#2-each-rank-picks-its-chunk-size-alone) | The cluster doesn't start | Read | Yes, if free memory differs between the nodes |
| 3 | [A failed append keeps pages](#3-a-failed-append-keeps-pages) | Pages are out of use for a while | Confirmed for the pool | Not traced |
| 4 | [A worker doesn't check slot numbers](#4-a-worker-doesnt-check-slot-numbers) | Depends on who uses the slot | Read | Only with a damaged or foreign message |
| 5 | [The inline trailer ignores unknown flags](#5-the-inline-trailer-ignores-unknown-flags) | A new flag is lost without an error | Read | Only with a mixed build, which the startup check may catch |
| 6 | [Bytes after a command are ignored](#6-bytes-after-a-command-are-ignored) | A wrong length isn't noticed there | Read | Only with a damaged or foreign message |
| 7 | [A draft command can announce a mask that it doesn't send](#7-a-draft-command-can-announce-a-mask-that-it-doesnt-send) | The worker stops | Read | No, the only caller sends it |

## 1. Some long continuations are refused

`include/ds41_prefix_resume.hpp:744`, `checkpoint_gate`. When the rows after a checkpoint leave a last chunk of at
most 1024 rows, it tries one other first chunk: all rows divided by the count of chunks. After that it runs whole
chunks, so what is left for the last one is about `(chunk + (n - 1) * rest) / n` rows. With many chunks that is too
few again, and the verdict is `kContinuationClass`.

It happens with a small rest from about 5 chunks of 4096 rows on, 9 of 8192, or 17 of 16384, the default. The request then uses a shorter
checkpoint or a resume plan, or computes the whole prompt.

Found by `tests/resume_diff.cpp`: in 80,000 rounds, `resume` allows 5,268 checkpoints that the gate refuses.
A fix: give the first chunk half of a whole chunk and the rest, rounded up. `resume/src/checkpoint.rt` does that, and
it is proved that no first chunk works with as few chunks where that one doesn't.

## 2. Each rank picks its chunk size alone

`src/engine/14_c_api.cuh:484`. With more than 8192 rows in a chunk, which is the default, each rank reads its own
`MemAvailable` and goes down to 8192 if it is short. `max_batch_tokens` is part of the digest that all ranks compare
at startup (`:1003`), so if one node goes down and another doesn't, the cluster refuses to start. The refusal
(`include/ds41_startup_agree.hpp:478`) names a digest, and not the chunk size.

A fix: agree on the least chunk size of all ranks first, or name the setting in the refusal.

## 3. A failed append keeps pages

`src/runtime/21_kv_pool.cuh:1000`, `ensure_compressed_capacity`. It undoes its own work when pages run out, but it
works on one of a slot's four tables. Callers go through the tables in turn (`src/runtime/29_decode_forward.cuh:1334`),
so if the third one fails, the first two keep pages for entries that never come, and
their counts of entries are already higher. `truncate_slot` to the present
length returns early and doesn't free them (`:904`), and `share_prefix_pages` refuses the slot, because its tables
aren't empty although its length is 0 (`:1510`). A reset frees them.

Found by `tests/slots_diff.cu`. Not traced: what the engine does with the slot after the error. If it always resets the
slot, nothing is lost.

## 4. A worker doesn't check slot numbers

`src/engine/06_cluster_mesh.cuh:3302`, `:3327` and after. The worker checks how many slots a command has, and not that
each is below `kMaxSlots`. `truncate_slot` checks again. The other users weren't traced.

## 5. The inline trailer ignores unknown flags

`include/ds41_ctrl_fastpath.hpp:740`, `read_inline_trailer`. It looks at one bit of `flags`. It also passes on the
slots of the items unchecked, as in 4.

## 6. Bytes after a command are ignored

`src/engine/06_cluster_mesh.cuh`. Only `CMD_SAMPLE_FROM_HIDDEN_BATCH` (`:3302`) tests that nothing is left after it.

## 7. A draft command can announce a mask that it doesn't send

`src/engine/06_cluster_mesh.cuh:2315`. The flags say "enabled, some allowed, not all" even if the list of masked slots
is null, and then the list isn't sent. The worker reads it all the same (`:3414`) and gives up.
