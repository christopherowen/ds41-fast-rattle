# Bugs found in ds41-fast

What the port found in the original's C++, at `6ada186` (v0.15.0), and one that it missed. A place in the code is a file
and a line of that commit. Up to `d29e908`, upstream has fixed 13 and none of the others. Add an entry when you find
something, and say how you know. When upstream fixes one, name the commit here and keep the entry.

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
| 8 | [The last block may miss what the others wrote](#8-the-last-block-may-miss-what-the-others-wrote) | A row could be computed from old values, without an error | Read. Two model checkers allow it, and nobody has seen it on a GPU | Yes, in normal decoding |
| 9 | [Lanes write to a send buffer after a vote](#9-lanes-write-to-a-send-buffer-after-a-vote) | The card could send zeros in place of old data | Read. A model checker allows it, and nobody has seen it on a GPU | Yes, in a sharded prefill whose rows aren't a multiple of 4 |
| 10 | [A wave flag comes from a relaxed counter](#10-a-wave-flag-comes-from-a-relaxed-counter) | A reader could miss a part of the wave | Read. Two model checkers allow it | No, only tests use the flag |
| 11 | [The shutdown can overtake earlier commands](#11-the-shutdown-can-overtake-earlier-commands) | Some ranks keep the last conversations on disk and others don't | Read | Yes, but unlikely |
| 12 | [A long prompt stops later than it could](#12-a-long-prompt-stops-later-than-it-could) | The next tokens of the other requests are late, never wrong | Confirmed | Yes, when another long prompt waits, or if a chunk runs more than one layer at a time |
| 13 | [A long command doesn't fit in sparknet's ring](#13-a-long-command-doesnt-fit-in-sparknets-ring) | The engine stops until it is restarted | Reported by a user, and fixed upstream | Yes, with sparknet, when a command has 113 to 9,101 rows |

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

## 8. The last block may miss what the others wrote

Blocks write a part of a row, fence, pass a barrier, and lane 0 counts them with `atomicAdd`. The block that comes last
reads what all of them wrote. `atomicAdd` is relaxed. NVIDIA's memory model then promises nothing to the reader, because
nothing on its side acquires. The original's own `last_arrival()` (`include/ds41_decode_fused.cuh:223`) counts with
`acq_rel` and says why. These places don't use it:

- By default: `include/ds41_mhc_split40.cuh:299`, `include/ds41_pdl_fused_epilogue.cuh:1027` and `:1376`,
  `include/ds41_dspark_body_opt.cuh:1002` and `:1400`, and `include/ds41_dspark_diet_cuda.cuh:1153`.
- With a setting or as a fallback: `src/runtime/05_embed_mhc.cuh:302`, `src/runtime/12_moe_router_csr.cuh:460`, and
  `include/ds41_router_l2_prefetch_cuda.cuh:1016`, `:1172`, `:1287`, `:1499` and `:1727`.

It likely works on today's GPUs. The readers skip the L1 cache, and NVIDIA's own sample `threadFenceReduction` reads
the same way after a relaxed `atomicInc`. So this is a promise that is missing, and not a failure that anyone has seen.

A fix: `last_arrival()` in all of them. `tests/litmus` has the pattern as it is (`01-counter-relaxed`, possible) and
with the fix (`01-counter-acqrel`, never).

## 9. Lanes write to a send buffer after a vote

`include/ds41_gpu_direct_ring.hpp:2588` and `include/ds41_prefill_w2_cdfp16_cuda.cuh:349`. Lane 0 waits until the card
has sent the buffer. The other lanes learn that from `__ballot_sync` and `__shfl_sync`, which order no memory, and then
write zeros to it. The model allows the card to read those zeros while it still sends the old data. For that the GPU
would have to finish a store before the vote that decides on it, which is unlikely.

A fix: `__syncwarp()` before `ds41_ring_wait_send_credit_warp_device` returns. The other callers have a barrier, or
only lane 0 writes. Tests: `08-send-credit-vote-only` and `08-send-credit`.

## 10. A wave flag comes from a relaxed counter

`include/ds41_z2b_mxfp8_cuda.cuh:724` and `include/ds41_wormhole_roce.cuh:223`. As in 8, and here the last block also
sets a flag for another kernel that is already running. Its `st.release.gpu` only covers what that block has seen, which
needn't be what the others wrote. The engine passes no flag there (`src/runtime/26_moe.cuh:2215`).

Test: `02-last-sets-flag-relaxed`.

## 11. The shutdown can overtake earlier commands

`src/engine/06_cluster_mesh.cuh:4389`. Commands go over RDMA or TCP. One over TCP starts with a mark that says how many
RDMA commands come before it, unless all of them are acknowledged (`:2052`), so that a worker does those first. `shutdown_and_close` sends
`CMD_SHUTDOWN` without that mark, and without a deadline. Just before, `nvme_kv_close` may have sent the last
conversations to put on disk. A worker that reads the shutdown first would skip those.

Rank 0 waits until the card has sent the RDMA commands, and workers look at RDMA first, so this hardly happens. The
restore votes, so a record that only some ranks have costs time and gives no wrong output.

A fix: send it as all other commands are sent, with `force_tcp`.

## 12. A long prompt stops later than it could

`include/ds41_prefill_slice.hpp:578`, `plan_cut`. It looks for the last layer that the chunk can run before the other
requests need their next tokens. No chunk may stop before layer 14, because a read from disk belongs to that one. If the
search ends there, the loop moves the stop on to 15, and so past the time that it has just computed. The chunk could stop
before 13, which is in time.

`tests/cut_diff.cpp` compares it with `cut`, which takes the latest stop that is in time. Of 847,000 stops with random
costs and times, the C++ made 8,570 too late in this way, by up to 248 ms. With the costs that it starts with, a layer of
16,384 rows takes 55 ms, so there it is about one or two of these.

A fix: move on only the stop that the chunk makes by itself, and take the deadline's stop back to 13 if that is still
ahead.

## 13. A long command doesn't fit in sparknet's ring

`include/ds41_ctrl_fastpath.hpp:593`, `plan_ctrl_send`. Since v0.12.0, commands of up to 327,664 bytes go over RDMA. That
is what fits in a place of the engine's own ring. sparknet's has places of 4,080 bytes, and refuses a longer command. A
prefill of 113 to 9,101 rows has one, and then rank 0 gives up.

A user reported it ([issue 54](https://github.com/knapcio/ds41-fast/issues/54)), and `c3394cd` fixed it. The port had the
same limit and didn't notice: the contract of `is_short` repeated the number, and didn't ask whose ring it is. Now it
does.
