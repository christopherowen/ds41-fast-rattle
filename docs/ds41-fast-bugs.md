# Bugs found in ds41-fast

What the port found in the original's code, and one bug that it missed. A place is a file and a line: of `6ada186` (v0.15.0) in
entries 1 to 14, of `d29e908` from 15 on, and of `45a2f1b` (v0.18.0) in 41. All entries were compared with v0.18.0 (`45a2f1b`) by reading, on 2026-12-25,
those that were open there with v0.19.0 (`471610f`), on 2026-12-26,
and those that were still open with v0.20.2 (`329734c`), on 2026-12-27 and again on 2026-12-28. That day all kernels ran against v0.20.2's, with the order
check, and what that found is in 14 and 40.
v0.16.0 fixes 1 and 3 to 13, most of that in `f3b6f71`. v0.18.0 fixes 14 to 20, 22 to 24 and 26 to 33, and a part of 21, 25 and 35,
all in `d103d5d`. v0.19.0 fixes 2, 34 and 36, and most of what was left of 35, in nine commits that name this list. v0.20.0 fixes 38
and three more of 35. Add an entry when you find something, and say how you know. When upstream fixes one, name the commit here and keep the entry. Kernels that nothing launches have
[a list of their own](#kernels-that-nothing-launches), which is of `d29e908`.

- **Confirmed**: a test shows the wrong behaviour in the original code.
- **Read**: it follows from the code, and nobody has run it.
- **Reachable** says if the engine itself can get there. A decoder that accepts nonsense isn't a live bug as long as
  only its own encoder writes to it.

| | What | Effect | How sure | Reachable | Upstream |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | [Some long continuations are refused](#1-some-long-continuations-are-refused) | Slower, never wrong | Confirmed | Yes, for long prompts. Rarely with the default chunk | Fixed in v0.16.0 |
| 2 | [Each rank picks its chunk size alone](#2-each-rank-picks-its-chunk-size-alone) | The cluster doesn't start | Read | Yes, if free memory differs between the nodes | Fixed in v0.19.0 |
| 3 | [A failed append keeps pages](#3-a-failed-append-keeps-pages) | Pages are out of use for a while | Confirmed for the pool | Not traced | Fixed in v0.16.0 |
| 4 | [A worker doesn't check slot numbers](#4-a-worker-doesnt-check-slot-numbers) | Depends on who uses the slot | Read | Only with a damaged or foreign message | Fixed in v0.16.0 |
| 5 | [The inline trailer ignores unknown flags](#5-the-inline-trailer-ignores-unknown-flags) | A new flag is lost without an error | Read | Only with a mixed build, which the startup check may catch | Fixed in v0.16.0 |
| 6 | [Bytes after a command are ignored](#6-bytes-after-a-command-are-ignored) | A wrong length isn't noticed there | Read | Only with a damaged or foreign message | Fixed in v0.16.0 |
| 7 | [A draft command can announce a mask that it doesn't send](#7-a-draft-command-can-announce-a-mask-that-it-doesnt-send) | The worker stops | Read | No, the only caller sends it | Fixed in v0.16.0 |
| 8 | [The last block may miss what the others wrote](#8-the-last-block-may-miss-what-the-others-wrote) | A row could be computed from old values, without an error | Read. Two model checkers allow it, and nobody has seen it on a GPU | Yes, in normal decoding | Fixed in v0.16.0 |
| 9 | [Lanes write to a send buffer after a vote](#9-lanes-write-to-a-send-buffer-after-a-vote) | The card could send zeros in place of old data | Confirmed: a model checker allows it, and the order check reports it. Nobody has seen it on a GPU | Yes, in a sharded prefill whose rows aren't a multiple of 4, and where the ranks share the projections of a decode pass | Fixed in v0.16.0 |
| 10 | [A wave flag comes from a relaxed counter](#10-a-wave-flag-comes-from-a-relaxed-counter) | A reader could miss a part of the wave | Read. Two model checkers allow it | No, only tests use the flag | Fixed in v0.16.0 |
| 11 | [The shutdown can overtake earlier commands](#11-the-shutdown-can-overtake-earlier-commands) | Some ranks keep the last conversations on disk and others don't | Read | Yes, but unlikely | Fixed in v0.16.0 |
| 12 | [A long prompt stops later than it could](#12-a-long-prompt-stops-later-than-it-could) | The next tokens of the other requests are late, never wrong | Confirmed | Yes, when another long prompt waits, or if a chunk runs more than one layer at a time | Fixed in v0.16.0 |
| 13 | [A long command doesn't fit in sparknet's ring](#13-a-long-command-doesnt-fit-in-sparknets-ring) | The engine stops until it is restarted | Reported by a user | Yes, with sparknet, when a command has 113 to 9,101 rows | Fixed in v0.16.0 |
| 14 | [Two kernels overwrite a sum that others may still read](#14-two-kernels-overwrite-a-sum-that-others-may-still-read) | None | Confirmed: the race detector reports it | Yes, while the INT8 head is built | Fixed in v0.18.0 |
| 15 | [A dropped conversation is erased while it still counts](#15-a-dropped-conversation-is-erased-while-it-still-counts) | After a crash the file offers a conversation whose data is zeros | Confirmed, with the original's own crash hook | Yes, with `DS41_NVME_KV` | Fixed in v0.18.0 |
| 16 | [An entry that can't be read counts as free](#16-an-entry-that-cant-be-read-counts-as-free) | Later it may point to the data of another conversation | Confirmed | Yes, with `DS41_NVME_KV`, after a read error | Fixed in v0.18.0 |
| 17 | [A failed sync forgets which entries to clear](#17-a-failed-sync-forgets-which-entries-to-clear) | As in 15 | Confirmed | Yes, with `DS41_NVME_KV`, after a failed sync | Fixed in v0.18.0 |
| 18 | [A failed wipe leaves data that nothing erases](#18-a-failed-wipe-leaves-data-that-nothing-erases) | Conversations stay on the disk | Confirmed | Yes, with `DS41_NVME_KV`, if the wipe can't read or write the file | Fixed in v0.18.0 |
| 19 | [The search on the disk ignores short continuations](#19-the-search-on-the-disk-ignores-short-continuations) | Slower, never wrong | Confirmed | Yes, with `DS41_NVME_KV` | Fixed in v0.18.0 |
| 20 | [A rank that stops during the setup leaves the others waiting](#20-a-rank-that-stops-during-the-setup-leaves-the-others-waiting) | The other ranks hang until somebody stops them | Confirmed on a stand-in for the network cards | Yes, if a rank ends while the links are set up | Fixed in v0.18.0 |
| 21 | [Two faults of the ring make a third](#21-two-faults-of-the-ring-make-a-third) | The log names a fault that didn't happen | Confirmed on the same stand-in | Yes, after a failure in the ring | Mostly fixed in v0.18.0 and v0.19.0 |
| 22 | [Reads that hang are never cancelled](#22-reads-that-hang-are-never-cancelled) | The Engram reader and its buffer are lost after one stuck read | Confirmed on a stand-in for the kernel | Yes, if the disk doesn't answer in time | Fixed in v0.18.0 |
| 23 | [A bad score in an image leaves old values](#23-a-bad-score-in-an-image-leaves-old-values) | A row of an image keeps what an earlier layer left there | Read | Only after a number that isn't one, and only if the image runs on one rank | Fixed in v0.18.0 |
| 24 | [The drafter's head ignores the scale of each draft](#24-the-drafters-head-ignores-the-scale-of-each-draft) | Worse drafts, never wrong | Read | Only with `DS41_DSPARK_FAST_P17F=0` | Fixed in v0.18.0 |
| 25 | [Shared arrays may be misaligned](#25-shared-arrays-may-be-misaligned) | The GPU stops with an error, or a layer of a long prompt gets wrong numbers | Read. The compilers 13.5.79 and 13.0.88 place them well | No, as long as the compiler places them so | Open. v0.18.0 fixes two kernels and a part of three more |
| 26 | [A merge whose result isn't a token gives other bytes](#26-a-merge-whose-result-isnt-a-token-gives-other-bytes) | Wrong tokens | Read | Only with an odd `tokenizer.json` | Fixed in v0.18.0 |
| 27 | [An image in a reminder is refused for the wrong reason](#27-an-image-in-a-reminder-is-refused-for-the-wrong-reason) | A confusing message | Read | Yes | Fixed in v0.18.0 |
| 28 | [A search for keys can read a counter too late](#28-a-search-for-keys-can-read-a-counter-too-late) | A row looks at the wrong keys, without an error | Confirmed: the race detector reports it, and one order of the threads gives wrong keys. Nobody has seen it on a GPU | Yes, when one pass has rows of several prompts | Fixed in v0.18.0 |
| 29 | [The merge of a split search counts wrong](#29-the-merge-of-a-split-search-counts-wrong) | As in 28 | Confirmed in an interpreter: wrong keys | Only with `DS41_LONGCTX_OPT=0` | Fixed in v0.18.0 |
| 30 | [The same broken call is failed or incomplete](#30-the-same-broken-call-is-failed-or-incomplete) | `/v1/responses` gives another status and another error | Confirmed | Yes | Fixed in v0.18.0 |
| 31 | [A small JPEG stops the server](#31-a-small-jpeg-stops-the-server) | The process ends, with all its requests | Confirmed | Yes, for anybody who may send an image | Fixed in v0.18.0 |
| 32 | [Some images are decoded with old memory](#32-some-images-are-decoded-with-old-memory) | Colors are random | Confirmed | Yes, with a damaged PNG | Fixed in v0.18.0 |
| 33 | [A PNG can keep a decoder busy for minutes](#33-a-png-can-keep-a-decoder-busy-for-minutes) | Other images wait | Confirmed | Yes, with a PNG made for it | Fixed in v0.18.0 |
| 34 | [Tools in a developer message vanish](#34-tools-in-a-developer-message-vanish) | The model doesn't know the tools | Read | Yes, with `tools` inside of a message | Fixed in v0.19.0 |
| 35 | [Small ones](#35-small-ones) | Little | Read, but for one | Some, see there | 24 fixed, 5 are told in the log now, 1 is mostly fixed, and the others are open |
| 36 | [A silent connection blocks the start](#36-a-silent-connection-blocks-the-start) | The cluster doesn't start, and no rank says why | Read | Yes, if something else connects to a control port first, or a rank hangs while it starts | Fixed in v0.19.0 |
| 37 | [The Engram's CPU and GPU disagree](#37-the-engrams-cpu-and-gpu-disagree) | The original's functions for the CPU give 0 where its kernel gives no number | Confirmed on a GB10 | Only in tables that have the scale 255. Whether the real ones do isn't known | Open, but the comment says so since v0.19.0 |
| 38 | [Special tokens in an answer take minutes](#38-special-tokens-in-an-answer-take-minutes) | A core is busy for minutes or for hours | Confirmed | Yes, for anybody who may send a request | Fixed in v0.20.0 |
| 39 | [After a fault of the ring, a long prompt can wait for good](#39-after-a-fault-of-the-ring-a-long-prompt-can-wait-for-good) | The process has to be killed, and the log doesn't say why | Read | Only after a fault of the ring, with a prompt of 640 rows or more | Open |
| 40 | [Lanes write what others may still be reading](#40-lanes-write-what-others-may-still-be-reading) | None seen. The memory model would allow a wrong number | Confirmed: the order check reports it. Nobody has seen it on a GPU | Yes, in normal decoding | Open |
| 41 | [Other names match everything](#41-other-names-match-everything) | The model checks drafts of which 5 in 100 are right. Slower, never wrong | Confirmed | Yes, for one or two greedy requests | Open |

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

**Fixed** in `f3b6f71` (v0.16.0), with that first chunk.

## 2. Each rank picks its chunk size alone

`src/engine/14_c_api.cuh:484`. With more than 8192 rows in a chunk, which is the default, each rank reads its own
`MemAvailable` and goes down to 8192 if it is short. `max_batch_tokens` is part of the digest that all ranks compare
at startup (`:1003`), so if one node goes down and another doesn't, the cluster refuses to start. The refusal
(`include/ds41_startup_agree.hpp:478`) names a digest, and not the chunk size.

A fix: agree on the least chunk size of all ranks first, or name the setting in the refusal.

**Fixed** in `e2e58e9` (v0.19.0): the ranks agree on the least one before they get their memory. Since `f3b6f71` (v0.16.0), the
warning of the rank that goes down and the refusal both said that this may be the reason.

## 3. A failed append keeps pages

`src/runtime/21_kv_pool.cuh:1000`, `ensure_compressed_capacity`. It undoes its own work when pages run out, but it
works on one of a slot's four tables. Callers go through the tables in turn (`src/runtime/29_decode_forward.cuh:1334`),
so if the third one fails, the first two keep pages for entries that never come, and
their counts of entries are already higher. `truncate_slot` to the present
length returns early and doesn't free them (`:904`), and `share_prefix_pages` refuses the slot, because its tables
aren't empty although its length is 0 (`:1510`). A reset frees them.

Found by `tests/slots_diff.cu`. Not traced: what the engine does with the slot after the error. If it always resets the
slot, nothing is lost.

**Fixed** in `f3b6f71` (v0.16.0). All callers now give the pages and the counts of the earlier tables back
(`ensure_compressed_capacity_all_sources`, and lists of what to undo in the two passes).

## 4. A worker doesn't check slot numbers

`src/engine/06_cluster_mesh.cuh:3302`, `:3327` and after. The worker checks how many slots a command has, and not that
each is below `kMaxSlots`. `truncate_slot` checks again. The other users weren't traced.

**Fixed** in `f3b6f71` (v0.16.0). Each command that names a slot is refused if the slot is out of range. `CMD_NVME_KV` is still
tested only where it is carried out, which is enough.

## 5. The inline trailer ignores unknown flags

`include/ds41_ctrl_fastpath.hpp:740`, `read_inline_trailer`. It looks at one bit of `flags`. It also passes on the
slots of the items unchecked, as in 4.

**Fixed** in `f3b6f71` (v0.16.0). Unknown flags are refused, and so are slots out of range.

## 6. Bytes after a command are ignored

`src/engine/06_cluster_mesh.cuh`. Only `CMD_SAMPLE_FROM_HIDDEN_BATCH` (`:3302`) tests that nothing is left after it.

**Fixed** in `f3b6f71` (v0.16.0) for commands over RDMA. Over TCP there is no length to compare with, and extra bytes would be
refused as the start of the next command.

## 7. A draft command can announce a mask that it doesn't send

`src/engine/06_cluster_mesh.cuh:2315`. The flags say "enabled, some allowed, not all" even if the list of masked slots
is null, and then the list isn't sent. The worker reads it all the same (`:3414`) and gives up.

**Fixed** in `f3b6f71` (v0.16.0). Rank 0 refuses to send it.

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

**Fixed** in `f3b6f71` (v0.16.0), in all of these places. The new `ds41::prim::last_arrival_gpu` counts with `acq_rel`. The relaxed
counters that are left only hand out work, reset themselves, or have a fence on both sides.

## 9. Lanes write to a send buffer after a vote

`include/ds41_gpu_direct_ring.hpp:2588`, `include/ds41_prefill_w2_cdfp16_cuda.cuh:349` and `include/ds41_mhc_sharded.cuh:289`. Lane 0 waits until the card
has sent the buffer. The other lanes learn that from `__ballot_sync` and `__shfl_sync`, which order no memory, and then
write zeros to it. The model allows the card to read those zeros while it still sends the old data. For that the GPU
would have to finish a store before the vote that decides on it, which is unlikely.

In the third place they write sums of a decode pass, and not zeros. The port had that one too until 25 December 2026, when its
tests began to follow which bytes the card is done with. They find all three.

A fix: `__syncwarp()` before `ds41_ring_wait_send_credit_warp_device` returns, and before the one for several blocks does
(`ds41_ring_wait_send_credit_multi_cta_warp_device`). The other callers have a barrier, or
only lane 0 writes. Tests: `08-send-credit-vote-only` and `08-send-credit`.

**Fixed** in `f3b6f71` (v0.16.0), with a barrier in both. The ways out without one only return "no", and then nobody writes.

## 10. A wave flag comes from a relaxed counter

`include/ds41_z2b_mxfp8_cuda.cuh:724` and `include/ds41_wormhole_roce.cuh:223`. As in 8, and here the last block also
sets a flag for another kernel that is already running. Its `st.release.gpu` only covers what that block has seen, which
needn't be what the others wrote. The engine passes no flag there (`src/runtime/26_moe.cuh:2215`).

Test: `02-last-sets-flag-relaxed`.

**Fixed** in `f3b6f71` (v0.16.0), as 8.

## 11. The shutdown can overtake earlier commands

`src/engine/06_cluster_mesh.cuh:4389`. Commands go over RDMA or TCP. One over TCP starts with a mark that says how many
RDMA commands come before it, unless all of them are acknowledged (`:2052`), so that a worker does those first. `shutdown_and_close` sends
`CMD_SHUTDOWN` without that mark, and without a deadline. Just before, `nvme_kv_close` may have sent the last
conversations to put on disk. A worker that reads the shutdown first would skip those.

Rank 0 waits until the card has sent the RDMA commands, and workers look at RDMA first, so this hardly happens. The
restore votes, so a record that only some ranks have costs time and gives no wrong output.

A fix: send it as all other commands are sent, with `force_tcp`.

**Fixed** in `f3b6f71` (v0.16.0), with `force_tcp` and a limit of 5 seconds. If that fails, it sends the command as before.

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

**Fixed** in `f3b6f71` (v0.16.0), in this way.

## 13. A long command doesn't fit in sparknet's ring

`include/ds41_ctrl_fastpath.hpp:593`, `plan_ctrl_send`. Since v0.12.0, commands of up to 327,664 bytes go over RDMA. That
is what fits in a place of the engine's own ring. sparknet's has places of 4,080 bytes, and refuses a longer command. A
prefill of 113 to 9,101 rows has one, and then rank 0 gives up.

A user reported it ([issue 54](https://github.com/knapcio/ds41-fast/issues/54)), and `c3394cd` fixed it, which is in v0.16.0. The port had the
same limit and didn't notice: the contract of `is_short` repeated the number, and didn't ask whose ring it is. Now it
does.

## 14. Two kernels overwrite a sum that others may still read

`src/runtime/16_lm_head.cuh:367` and `:384`, and `include/ds41_cert_head_tc_cuda.cuh:1233` and `:1260`. All lanes read
the first sum for `w_norm`, and later lane 0 writes a new sum to the same place, without a barrier between them. A slow
lane can read the new one. Only lane 0 uses `w_norm`, and it reads before it writes, so no result can change.

A fix: only lane 0 reads the sum.

**Fixed** in `d103d5d` (v0.18.0), in this way. The order check still reports both in v0.20.2: the compiler lets all lanes load the sum, and
only lane 0 uses it. The source has no such read any more.

## 15. A dropped conversation is erased while it still counts

`include/ds41_nvme_kv_tier.hpp:516`, `sweep`. It first clears the entries of dropped conversations, and then erases their
blocks, 64 at a time, until none is left. A conversation that is dropped in the meantime joins the blocks to erase, but
its entry is cleared only by the next sweep. If the node crashes in between, the file has a valid entry whose blocks are
zeros. Expiry, a failed restore and an eviction can each drop one at that moment. `halt_sweep` would stop the sweep, but
only a wipe and the shutdown call it.

A restore notices, because the checksums are wrong. So the cost is a restore that fails.

Found by the crash test of `shelf`, and shown with the original's `CrashHook`: one conversation in the file, 3 of 3 blocks zeros.
A fix: clear the entries again before each 64 blocks.

**Fixed** in `d103d5d` (v0.18.0), in this way. If one is dropped after that, the sweep begins again before it erases anything.

## 16. An entry that can't be read counts as free

`include/ds41_nvme_kv_store.hpp:761`, `load`. When a sector of the directory can't be read, it goes on with the next one.
The place then counts as empty, and so do the blocks of its conversation, which others may take. If the sector can be read at a
later start, its entry is valid and names blocks with another conversation's data. The checksums notice that at a restore.

A fix: write zeros there before the place or its blocks are used again. `shelf` does that.

**Fixed** in `d103d5d` (v0.18.0). It writes zeros there when it opens the file, and refuses the file if it can't.

## 17. A failed sync forgets which entries to clear

`include/ds41_nvme_kv_store.hpp:470`, `flush_clears`. It empties `clear_pending_`, and writes zeros over the entries. The caller
syncs after that (`include/ds41_nvme_kv_tier.hpp:435` and `:524`). If the sync fails, the zeros may never have reached the disk, but
nothing remembers that, and the blocks are erased or used again later. A crash then gives what 15 or 16 describes.

A fix: forget them only after the sync.

**Fixed** in `d103d5d` (v0.18.0). An entry is only forgotten after a sync that began after its zeros were written.

## 18. A failed wipe leaves data that nothing erases

`include/ds41_nvme_kv_store.hpp:580`, `wipe`. It first clears what it knows of the file in memory, also which blocks have data.
Then it reads the superblock and formats the file. If either fails, the blocks still have their data, and nothing knows of it
until another wipe works.

A fix: clear the memory at the end, and leave all blocks marked until then.

**Fixed** in `d103d5d` (v0.18.0), in this way.

## 19. The search on the disk ignores short continuations

`include/ds41_nvme_kv_tier.hpp:127`, `rows_left`. It asks `checkpoint_gate` without the last argument, which is false by default.
The admission passes `prefix_micro_cont_enabled` there (`src/engine/14_c_api.cuh:2033`), which is on by default. So a stored
conversation with at most 1024 rows after its checkpoint seems not to help, and a worse one or none is restored. The same
function rates the parked slots, so a restore may also happen that wasn't needed.

Found by the comparison of `recall`. A fix: pass the setting on.

**Fixed** in `d103d5d` (v0.18.0), for the search and for the parked slots.

## 20. A rank that stops during the setup leaves the others waiting

`src/rdma_direct4.cpp:804`, `tcp_open`, and `:833`, `tcp_xchg`. Two ranks agree on their queue pairs over a socket. `accept` and
the reads from it have no time limit. If the other rank has ended before it connects, `accept` waits for ever, and so the rank
never says what is wrong.

Found when one call failed in one rank: of 28 rings with the original's code, 13 ended with ranks that hang.

A fix: a time limit for the whole setup. `mover-ring` has 180 seconds.

**Fixed** in `d103d5d` (v0.18.0), with 180 seconds for the whole setup, or `DS41_RDMA_SETUP_TIMEOUT_MS`.

## 21. Two faults of the ring make a third

`src/gpu_direct_ring.cpp:2106` puts a fault into the ring's word with `ring_host_or_release_u32`, which is a bitwise OR. But the
codes are the numbers 1 to 5 (`include/ds41_gpu_direct_ring.hpp:398`) and not bits. A time limit (5) after wrong bounds (2) reads as 7,
which is no code, and a failed transport (3) after a shutdown (4) does too.

It still isn't 0, so everybody stops as they should. Only the reason is wrong. A fix: keep the first code.

**Mostly fixed** in `d103d5d` (v0.18.0), where the ring's own code keeps the first one, and in `fef7bbf` (v0.19.0), where all of the CPU's
does. Six places in kernels still use the OR in v0.20.2: `include/ds41_cdfp16_ring_cuda.cuh:723` and `:809`,
`include/ds41_pdl_fused_epilogue.cuh:1550`, `include/ds41_ring4_paired_rs.hpp:197`, `include/ds41_tp3_qtail.cuh:111` and
`include/ds41_wormhole_roce.cuh:817`. The kernels here keep the first one everywhere.

The code for two nodes, which came with v0.19.0, does it again with a word of its own. Its codes are the numbers 1 to 5 too
(`include/ds41_tp2_doorbell_abi.hpp:111` in v0.20.2), and both sides OR them (`src/runtime/26_moe.cuh:305` and `:322`,
`src/runtime/29_decode_forward.cuh:4604` and `:4614`, `include/ds41_tp2_split_moe.cuh:2226` and others). A time limit (1) and a failed read (2)
make 3, which means invalid.

## 22. Reads that hang are never cancelled

`include/ds41_engram_uring.hpp:1466` has the code that cancels reads after the time limit, between `#if
defined(IORING_OP_ASYNC_CANCEL)` and `#endif`. But that name is a value of an `enum` in `linux/io_uring.h` and not a macro, so the
condition is always false and the code is never compiled. After a read that hangs, the ring is closed while the read is
still open. The buffer can't be used again, since the kernel may still write to it, and the reader is given up.

Without the `#if` there would be a second bug. A read that is in the queue, but which the kernel hasn't taken yet, would be begun by
the call that is meant to cancel it.

A fix: test for the kernel's version or `IORING_ASYNC_CANCEL_ALL`, which is a macro, and take back what the kernel hasn't taken first.
`mover-disk` does that.

**Fixed** in `d103d5d` (v0.18.0), both the condition and the second bug.

## 23. A bad score in an image leaves old values

`flash_attn_noncausal_d64_kernel` (`vision/ds41_vision_kernels.cu:452`) writes a row of its result only if the sum of the
weights is above zero. If a score is infinite or no number, the sum isn't a number, and the row keeps what an earlier layer
left in the buffer. Then the image goes on with numbers that look fine. The kernel for images on several ranks had the same
fault: it writes zeros there now, and a comment says why (`:526`). The fix is the same.

**Fixed** in `d103d5d` (v0.18.0).

## 24. The drafter's head ignores the scale of each draft

`dspark_markov_asym_lse_clean_batched_part_kernel` (`include/ds41_dspark_int8_head.cuh:4182`) gets a scale for each draft in
`mk_scale_vec`, and its caller passes one (`src/runtime/32_dspark_draft.cuh:1119`). The kernel only uses it to decide that
the scales aren't all 1 (`:4239`). The sums at `:4517` and `:4603` multiply by `mk_scale`, the one scale for all, instead.
The kernel that takes the best token does it right (`:2021`, `:2278`). `:3148` and `:3728`, in kernels that nothing launches,
have the same fault.

This path runs only with `DS41_DSPARK_FAST_P17F=0`, and wrong scales make worse drafts, not wrong answers. The port leaves
the argument out. A fix: `sm_mscale`, as in the kernel for the best token.

**Fixed** in `d103d5d` (v0.18.0), in this way. The kernels that nothing launches still have it (`:3152`, `:3199`, `:3732`, `:3823`).

## 25. Shared arrays may be misaligned

A thread that reads or writes 4 or 16 bytes at once needs an address that is a multiple of that, or the GPU stops with an
error. A box that `cp.async.bulk.tensor` copies needs even more in shared memory: with rows of 128 bytes the copy shuffles
them by the bits of the address below 1024, and with rows of 64 bytes by those below 512. The kernel turns that back as if its
memory began at such a multiple. If it doesn't, the numbers are wrong and nothing reports it. The kernels below declare their
shared arrays with less, so it is `ptxas` that decides whether they work. Each does today, but only by the compiler's habit.

| Array | Kernel | Declared | Needed | Launched | Where it lies |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `smSFA`, `include/ds41_z2b_mxfp8_cuda.cuh:1541` | `z2b_mxfp8_decode_tide_sma_kernel` | 1 | 4 | By default | 3072, 5120 |
| `smSFA`, `:1202` | `z2b_mxfp8_decode_wide_allwarp_kernel` | 1 | 4 | By default | 5120, 9216, 13312, 17408 |
| `sm_x`, `src/runtime/05_embed_mhc.cuh:1815` | `rt_mhc_pre_mix_rmsnorm_kernel` | 2 | 16 | By default | 1024 |
| `sm_ccnt`, `src/runtime/12_moe_router_csr.cuh:842` | `rt_moe_pack_csr_kernel` | 2 | 4 | By default | 4096 |
| `sm_val`, `sm_sc`, `include/ds41_csa2_prefill_prune.cuh:447` | `csa2_build_page_certs_kernel` | 1 | 16, 4 | By default, in long prompts | 1024, 5120 |
| `dyn_smem`, `include/ds41_prefill_tma.cuh:595`, `:1457`, `:1792` | `rt_tma_256t_dense_kernel`, `rt_tma_256t_wq_a_wkv_kernel`, `rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel` | 16 | 1024 or 512 | By default, in long prompts | 1024 |
| `sm_raw`, `include/ds41_prefill_w1w3_tiled.cuh:752`, `:1138` | `rt_prefill_moe_w1w3_p24d_384t_kernel`, `…_ws_kernel`, `rt_prefill_moe_w1w3_pipe_kernel` | 128 | 512 | By default, in long prompts | 1024 |
| `smSFA`, `include/ds41_z2b_mxfp8_cuda.cuh:1995` | `z2b_rides_idx_wqb_plus_iw_kernel` | 1 | 4 | No setting forbids it, but not in our recordings | 3072, 5120 |
| `dyn_smem`, `include/ds41_prefill_tma.cuh:953`, `:1210` | `rt_tma_ws_wob_128x128_k128_s3_6mb_kernel`, `rt_tma_256t_wob_128x128_k64_s2_zerows_kernel` | 16 | 1024, 512 | With `DS41_PREFILL_WOB_REGCKPT=0` | 1024 |
| `sm_raw`, `include/ds41_prefill_moe_tma.cuh:371` | `rt_prefill_moe_w1w3_tma_64x96_kernel` | 128 | 512 | With `DS41_W1W3_P24D=0` | 1024 |
| `dyn_sm`, `:784` | `rt_prefill_moe_w2_tma_128_kernel` | 128 | 1024 | With `DS41_PREFILL_MOE_TMA_W2=1` | 1024 |
| `sm_x`, `sm_emk`, `sm_tbn`, `sm_u`, `sm_h`, `sm_rh`, `sm_m0`, `sm_m1`, `sm_yn`, `include/ds41_causal_refiner.cuh:1186` to `:1877` | `k_bf16_in_k5120_gemv`, `k_input_fuse`, `k_gru_zr`, `k_gru_n_update`, `k_ff_down_res`, `k_swiglu_gate_up`, `k_w_out_bs_conf` | 2, 4 | 16 | With a pack that has the causal refiner's tensors | 1024 to 17408 |
| `smA`, `smSFA`, `kernels/ds41_mxfp4_blackwell_mma.cu:207`, `:393` | `ds41_moe_blackwell_mxfp8_fp4_w1w3_swiglu_kernel`, `ds41_moe_blackwell_w2_smem_resident_kernel` | 1 | 16, 4 | Only without a pack | 1024, 3072, 10240 |

Three more are never launched with four nodes and this model: `rt_moe_exact1214_w2_kernel`
(`src/runtime/15_moe_exact_shared.cuh:422`), `rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel`
(`include/ds41_prefill_tma.cuh:1619`) and those of `kernels/ds41_mxfp4_blackwell_mma.cu` in
[the list below](#kernels-that-nothing-launches).

How this is known: what a kernel needs is computed from its PTX, and where an array lies from the machine code that `ptxas`
makes of it. All 423 instances in the runtime and those of the last row were assembled with 13.5.79 and with 13.0.88. Both
put each array at the same place, but for one instance of `rt_tma_256t_dense_kernel`, which has an instruction that 13.0.88
doesn't know. Only the PTX of `nvcc` 13.5 was looked at. It has 2,837 kernels, and in these 240 accesses take their address
from memory or from a place that the reading lost. Nobody has looked at those, so the table may lack some. `ptxas` puts the
arrays of a kernel one after the other as they are declared, from 1024 on, each at the next multiple of its own alignment. So
today's places hold until somebody declares another array before one of these, changes a length, or uses a compiler that sorts
them. Nobody has seen one fail on a GPU, or tried to.

A fix: `alignas(16)` for the arrays, and `alignas(1024)` for the memory of the boxes, which the port has.

**Partly fixed** in `d103d5d` (v0.18.0): `sm_val` and `sm_sc`, and `sm_x`, `sm_emk`, `sm_tbn`, `sm_u`, `sm_h` and `sm_rh` of the causal
refiner have `alignas(16)` now. The other rows are as they were, also `sm_yn`, `sm_m0` and `sm_m1` of the refiner,
and v0.20.2 changed none of them.

## 26. A merge whose result isn't a token gives other bytes

If two parts merge into something that the vocabulary lacks, `front/src/tokenizer1214.rs:485` keeps the bytes of its spelling
in the alphabet that `tokenizer.json` uses for bytes, and `emit_sym` (`:769`) gives their tokens. But that alphabet writes a
space as `Ġ`, so a space and an `a` come out as the bytes C4 A0 61 and not 20 61. It needs a vocabulary with such a merge.
Two more things there need an odd file as well: if two texts have the same ID, the order in a `HashMap` decides what it reads
as (`:466`), and `from_hf_json` (`:552`) finds its parts by searching the text for `"vocab"` and the like, so a token with
that text before them misleads it. It also ends an added token at the first `}`, even inside its text. And a byte for which the vocabulary has
no token is left out of the prompt without a word (`:769`).

The port refuses such a vocabulary when it starts.

**Fixed** in `d103d5d` (v0.18.0) for the bytes. The other things are as they were, also in v0.20.2.

## 27. An image in a reminder is refused for the wrong reason

`front/src/main.rs:1038` refuses images in system, developer and assistant messages, but not in `latest_reminder`. There the
prompt leaves the image out (`front/src/encoding1214.rs:355`), while it still counts. So the request fails later with `image
placeholder count (0) does not match decoded images (1)`. A fix: add the role to the list.

**Fixed** in `d103d5d` (v0.18.0), in this way.

## 28. A search for keys can read a counter too late

Three kernels look for the 512 best keys of a row. They gather candidates, and when there are many, all threads merge them into
the best so far. Each thread decides that by itself from a counter in shared memory. After the last barrier of one page, a fast
warp can already add the candidates of the next page while a slow warp still reads the counter for this one. Then the
threads disagree on whether to merge, and wait at different barriers.

- `rt_csa2_indexer_tc_kernel` (`src/runtime/10_csa2_indexer.cuh:436`): read at `:658`, added to at `:643`. By reading, it runs by default
  in a prefill on several ranks if one pass has rows of several prompts (`src/runtime/25_attention.cuh:1613`).
- `rt_csa2_indexer_q4_tc_kernel` (`:153`): read at `:381`, added to at `:367`. Only with `DS41_LONGCTX_OPT=0`.
- `lctx_csa2_indexer_prefill_mxf4_kernel` (`include/ds41_csa2_longctx.cuh:5251`): read at `:5487`, written at `:5481`. For more than 131,072
  keys, and only if neither the pruned search nor the one for eight rows is used. With four ranks that takes a setting. With three
  ranks, v0.16.0 doesn't prune by default, so there a chunk of fewer than 384 rows gets there.

The race detector of `tests/ptx` reports it in the C++ of all three. With one order of the threads, the last one gave rows with only
425 to 458 different keys among their 512. On a GPU, a warp would have to be late by the work of a whole page, so it should be
rare. But nothing would notice it: the answer is just a bit worse.

`lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel` had the same fault, and upstream has fixed it there (`:6143`), with a comment that says why. The fix is
the same: decide with `__syncthreads_or`, and put a barrier after the last read of the counter.

**Fixed** in `d103d5d` (v0.18.0). The first two decide with `__syncthreads_or`, and all three have a barrier after the last read.

## 29. The merge of a split search counts wrong

`rt_csa2_indexer_split_merge_kernel` (`src/runtime/10_csa2_indexer.cuh:705`) joins the best keys of several parts. Before it takes a part, each
thread tests `sm_n_cand + cnt > 512` (`:743`), while threads that are done with the test already count up `sm_n_cand` (`:761`). If the part fits, but
not twice, a slow thread sees a sum that is too high and merges, while the others go on. A first part with 512 keys is enough.

Unlike in 28, the test and the counting are close together, so this could well happen on a GPU. In the interpreter of `tests/ptx`, a row
got wrong keys, and the same search in one part agrees with the port. It runs only with `DS41_LONGCTX_OPT=0`, for fewer than 48 rows.

A fix: read the counter once behind a barrier, and put another barrier before anybody counts.

**Fixed** in `d103d5d` (v0.18.0), in this way.

## 30. The same broken call is failed or incomplete

`front/src/responses.rs:1142`, `generate`. It looks for a broken tool call after each batch of tokens. If the call breaks in the same batch in
which the answer reaches its limit, the status is `incomplete`. If the batch ends in between, it is `failed` with `The model produced a
malformed tool call`. How many tokens come at once depends on the drafts and on the load, so the same answer can get either.

Found by the comparison of `answers`, which cuts the same answers into different batches. A fix: say `failed` for a broken call in both
cases, or look at the tokens one by one.

**Fixed** in `d103d5d` (v0.18.0). It looks at the tokens one by one, and a broken call is `failed`.

## 31. A small JPEG stops the server

`front/img/vendor/stb_image.h:2148`, `stbi__jpeg_huff_decode`. The fast table marks a code that it doesn't know with 255. In a Huffman
table with 256 codes that all have at most 9 bits, 255 is also the place of the last code. The decoder takes that one for an unknown code,
searches among the longer ones, finds a wrong place, and its assertion fails. `front/build.rs:15` compiles it without `NDEBUG`, so
`abort` ends the whole process.

A JPEG of about 700 bytes does it (exit code 134). No real encoder writes such a table, but anybody who may send an image can. It is
the most urgent one of this list. A fix: `-DNDEBUG` in `front/build.rs`, and `return -1` where the assertion is. The port refuses such a
table, and decodes in a process of its own.

**Fixed** in `d103d5d` (v0.18.0), in this way. It also refuses such a table.

## 32. Some images are decoded with old memory

`front/img/vendor/stb_image.h:5109`, `stbi__parse_png_file`. `palette[1024]` is on the stack and isn't cleared. If a PNG has a color whose number is past
the end of its palette, `stbi__expand_png_palette` (`:4985`) takes what was there before. Two runs gave different pixels, with
addresses of the stack among them. So the same image can give different answers. A fix: `palette[1024] = {0}`. The port takes black.

**Fixed** in `d103d5d` (v0.18.0), in this way. The transparent color of a PNG had the same fault, and is cleared too.

## 33. A PNG can keep a decoder busy for minutes

`front/img/vendor/stb_image.h:4526`, `stbi__parse_zlib`. For each block with fixed codes it makes the same two tables again, also if the
block is empty. A PNG of 18 MiB, the largest that is accepted, has room for 15 million of those. It took 127.6 s on a busy host, and 0.36 s in
the port, which makes the tables once. Meanwhile it holds one of the two permits to decode (`front/src/vision.rs:23`), so two such images
hold up all others.

**Fixed** in `d103d5d` (v0.18.0). The tables are made once for each stream.

## 34. Tools in a developer message vanish

**Fixed** in `ea2d99a` (v0.19.0). A developer's message keeps its own tools and its form.

`front/src/main.rs:1056`. A message can have `tools` of its own, as in DeepSeek's format. They only go into the prompt if the role is
`system`. A `developer` message is a system message as well (`front/src/encoding1214.rs:185` renames it), but its tools are left out without
an error. If it is the first message, the `tools` of the request are left out too: `has_tools` is set for any role (`:1072`), so it looks as if
the message had brought its own (`:1086`). The same goes for a `response_format` in such a message (`:1061`), but without the second part.

The port did the same as long as it was compared with v0.18.0, and does it right now.

## 35. Small ones

Most of these were found by reading. The first could affect answers even with the default settings if one rank keeps an old pack. The others don't make an answer wrong with the default settings.

| Where | What |
|---|---|
| `pack/pack_model_1214.py:339-342`, `src/engine/14_c_api.cuh:840-844`, `include/ds41_startup_agree.hpp:470` | **Fixed** in `b001c00` and `579239f` (v0.19.0). **Confirmed for the startup comparison.** A stale rank pack passes if the checkpoints have the same index and tensor count. Only those two inputs enter the pack comparison. Packed `norm.weight` twice with the same index, once with ones and once with twos. Both passed the loader's checksums. With the other fields fixed, `verify_cluster_agreement` accepted replacing rank 1 with the second pack. A newline added to the index made it refuse. A full run on mixed weights wasn't tried. Comparing the local tensor table with the common manifest catches the substitution, as do the checksums after copying |
| `src/runtime/34_eagle3.cuh:590` | **Fixed** in `d103d5d` (v0.18.0). Copies the confidences also if the head has fewer than two features. Then no kernel has written them (`:523`), and the copy has old numbers. Only with `DS41_EAGLE3_PATH` |
| `include/ds41_nvme_kv_store.hpp:570` | **Fixed** in `d103d5d` (v0.18.0). `flush_usage` notes that the times are written before it writes them. If the write fails, they are lost until the next use of any entry |
| `include/ds41_dspark_b3_adapter.hpp:82` | **Gone** since `2be0d31` (v0.20.0), which removed the file. `DS41_DSPARK_B3_ADAPTER` has no effect. It names a file with an adapter for the drafter, and the comment says that a wrong one has to stop the start. But only a test includes the file that reads it. So whoever sets it gets the drafter without the adapter, and no message. The older `DS41_DSPARK_B2_ADAPTER` works (`src/runtime/22_init_lifecycle.cuh:2138`), but the two aren't refused together, as `:84` means to |
| `include/ds41_dspark_svd_head.cuh:706` | **Fixed** in `d103d5d` (v0.18.0). Some threads of a warp may leave before a shuffle that names all 32 (`:712`). It needs a rank whose part of the vocabulary isn't a multiple of 4, as with three ranks |
| `include/ds41_dspark_diet_cuda.cuh:1153` | **Fixed** in `f3b6f71` (v0.16.0), as 8. The last block to arrive reads what the others wrote, but its `atomicAdd` is relaxed and has no fence after it. The memory model of PTX doesn't promise that it sees their writes |
| `include/ds41_dspark_diet_cuda.cuh:1418` | **Fixed** in `d103d5d` (v0.18.0). Publishes a draft without clearing its two alternatives, unlike `publish_single`. The disk may prefetch for old ones. Only with `DS41_DSPARK_MK_SHORTLIST_1AG` |
| `front/src/main.rs:8057` | **Fixed** in `ea2d99a` (v0.19.0). Without `--tokenizer`, the server also starts with real weights, on a built-in vocabulary, and says so in one line. No byte has the number there that it has in DeepSeek's file, and `</think>` is 128799, which is `<｜System｜>` in the file. The model gets a prompt without sense |
| `include/ds41_kv_database.hpp:1505` | **Gone** since `2be0d31` (v0.20.0). `ShadowRerenderScheduler` takes 128790 and 128791 for `<think>` and `</think>`. In DeepSeek's file they are 128821 and 128822, so it would strip no thoughts. Only its test uses it |
| `front/src/dsml_parser.rs:1195` | If one stop sequence is the beginning of another, the name of the one that is reported depends on how the text arrived. The text is the same |
| `front/src/dsml_parser.rs:749` | After a broken call, the later calls of an answer have other numbers in a stream (`call_N_I`) than in a whole answer, because the stream has already sent the broken one |
| `front/src/pace.rs:189` | `deadline_us` counts a pause before each token that waits, but the first token of an answer goes out at once. Until it has, the engine believes that it has up to 0.9 of the gap more time than it has, 225 ms by default. That lasts only until the thread that sends has woken up |
| `include/ds41_nvme_kv_store.hpp:319` | **Fixed** in `bb7d53f` (v0.19.0). `reserve` evicts one conversation after another until the new one fits. If conversations that are still being written hold the space, it evicts all and then says no. Only with `DS41_NVME_KV`, and a small file |
| `include/ds41_nvme_kv_tier.hpp:727` | **Fixed** in `bb7d53f` (v0.19.0). The log says it now. One read that takes longer than `DS41_NVME_KV_DEADLINE_MS` (2.5 s) turns reading off until the next start, also if the disk answers later. The code means to do that, but nothing in the log says that it is for good |
| `src/engine/10b_nvme_kv.cuh:588` | **Fixed** in `d103d5d` (v0.18.0). A rank compares its record with rank 0's before a restore, but not `strict_chunk` and `strict_frozen`, which are sent as well. A difference would go unnoticed |
| `src/engine/06_cluster_mesh.cuh:1784` | `hypercube_allgather_compact_268b` checks how many rows came, and that each number is in range. If a row came twice in place of another, the other would keep old bytes. It takes a rank that sends nonsense |
| `include/ds41_engram_uring.hpp:1218` | The test read at the start counts every answer as one of its own. It runs before any other read, so it can't meet a foreign one today |
| `src/runtime/34_eagle3.cuh:401` | **Fixed** in `d103d5d` (v0.18.0): it refuses such a file. The stride of the features is the smaller one of what the file says and what the engine has. If they differ, the rows are read at the wrong places, where an error would be better. Only with `DS41_EAGLE3_PATH` |
| `include/ds41_csa2_longctx.cuh:3549` | The comment says that this sum has the same bits as the one of `lctx_csa2_flash_split_merge_kernel`. The compiler fuses a product into it here and not there, so the last bit can differ. Only with `DS41_ATTN_SERIAL3_M16` |
| `include/ds41_prefill_attn_opt.cuh:214`, `:587`, `src/runtime/15_moe_exact_shared.cuh:520` | If N isn't a multiple of 128, threads of the first one wait for each other for ever. If it isn't one of 64, the other two write scales past the end. The shapes of this model are multiples |
| `include/ds41_prefill_opt.cuh:528`, `include/ds41_prefill_superbatch.cuh:1043` | **It says so** since `d0c7565` (v0.19.0). If cuBLASLt offers no plan without a split K, a prefill takes another way without a word. So a new cuBLASLt could make it slower, or change last bits, and the log wouldn't show it. The port refuses to start |
| `include/ds41_oco_sam_hfd.hpp:8`, `:166`, `:175` | **Fixed** in `d103d5d` (v0.18.0). The comments say that `DS41_OCO_GUMBEL_CAL` and `DS41_OCO_LOGIT_TEMP` are on by default. They are off (`:196`) |
| `front/src/main.rs:7639`, `:7651`, `:7487`, `:7563` | **Fixed** in `ea2d99a` (v0.19.0). **Confirmed** by a comparison. Whether a request passes depends on how the network cut it. The check of the size also counts bytes after the request's end, and the limits for the lines between chunks only apply while the end of the line is missing. So a request just below 32 MiB is sometimes refused with 413 |
| `front/src/main.rs:7664` | Lines of the head may end without CR, a name may have a space before its colon, and lines without a colon are skipped. A proxy in front could read the same bytes in another way. The server closes the connection after each answer, so that has little effect |
| `front/src/main.rs:931`, `:941` | **Fixed** in `ea2d99a` (v0.19.0). A `tool_choice` that is an object without a `type` counts as forced when it is checked against a `response_format`, and as no choice when the prompt is made. So with only a `name` in it, the model isn't told to use that tool |
| `front/src/main.rs:7721`, `:7730` | **Fixed** in `ea2d99a` (v0.19.0). Sends `100 Continue` to clients of HTTP/1.0 too, which don't know it. They would have to ask for it first |
| `src/engine/04_net_helpers.cuh:28` | **Fixed** in `25c7625` (v0.19.0). A comma at the end is still ignored. The port in the list of ranks is read with `atoi`, so `29610abc` counts as 29610. A comma at the end of the list is ignored too |
| `src/engine/12_step_tp4.cuh:130`, `:138` | **Fixed** in `9f3dd97` (v0.19.0). When a request's numbers turn out to be damaged, the slot that it took entries from is dropped, so that a retry begins anew. But that slot may have taken the entries from another one itself, and others may have them from it. Those stay, so a retry can meet the same damaged entries, and it fails again. Each failure drops one more. The port marks all slots that may have them |
| `src/engine/14_c_api.cuh:2047`, `front/src/main.rs:5312` | **Fixed** in `ea2d99a` (v0.19.0). Both are counted as `other`. `/metrics` counts for four reasons how often the longest checkpoint was refused. With images there are two more, `image_mismatch` and `vision_chunk_class`. Only the log has them, and the total that counts all isn't printed. The port writes the same lines |
| `include/ds41_tage_ras.hpp:1609`, `:1619` | Nothing but tests gives the guesses of `DS41_TAGE_RAS`, which is on by default, the text of the tokens (`init_vocab`). So `initialized_` stays false (`:1065`, `:324`): it never guesses a closing bracket or tag, and its long patterns see each name and number as it is, not as any name or number. Drafts are worse than they could be, and answers stay right. v0.18.0 has the same. The port leaves these two parts out |
| `front/src/main.rs:423` | **Fixed** in `ea2d99a` (v0.19.0). **Confirmed** by running it beside Python 3.12. `python_number` takes its digits from Rust's `{:e}`. If a float is as near to one shortest text as to the other, Rust takes the upper one, and Python the one with an even last digit. Of 20,003 such numbers, 10,054 differed, all of those where the lower text ends with an even digit. So `268932996858768.125` becomes `268932996858768.13`, and `json.dumps` writes `.12`. It takes a number with at least 16 digits. By reading, such a number gets into the prompt from the arguments of an earlier call (`:853`), the schema of a tool (`:926`) or a `response_format` (`:1062`). There the model reads another last digit than from DeepSeek's template, which uses `tojson`. The port does the same for now |
| `front/src/encoding1214.rs:219` | **Fixed** in `ea2d99a` (v0.19.0). Putting the answers of tools in order compares each with all calls, several times. With thousands of both in one request that takes long. **Confirmed** by `tests/stall_diff.rs`: a request of 1 MB with 8,594 calls, and their answers in another order, took 7.5 s on a busy host. The time grows with the square of the number. The port did the same at first, and now takes 0.11 s |
| `front/src/responses.rs:815`, `:1049` | If the model writes the argument `input` of a custom tool twice, the pieces of the stream are those of the first one, and `done` and the finished call have the last one. A client that puts the pieces together calls the tool with something else than one that waits |
| `src/runtime/37_early_work.cuh:274` | If one rank can't record the graph for the rows after a decode pass, it launches these kernels one by one from then on. All four ranks work in step, so all become slower, but only that rank prints a line. The start doesn't compare it. The text stays the same |
| `src/runtime/32_dspark_draft.cuh:1735` | **It says so** since `d0c7565` (v0.19.0). The same for the graph of a draft of one shape, until the graphs are made anew. Nothing is printed, only a counter of the profile goes up |
| `src/runtime/32_dspark_draft.cuh:331` | **It says so** since `d0c7565` (v0.19.0). If there is no memory for the INT8 head of the drafter, the reason is dropped, and this rank takes the BF16 head. Each draft tries it again. The line at the start says `int8` all the same, since it only looks at the settings (`src/engine/14_c_api.cuh:1520`) |
| `include/ds41_z2b_runtime_bridge.cuh:824`, `:789` | **It says so** since `d0c7565` (v0.19.0). If a computer has too little free memory for the drafter's packed matrices, its rank does without all of them. That slows down all four, and nothing is printed |
| `include/ds41_z2b_runtime_bridge.cuh:419`, `:426` | **It says so** since `d0c7565` (v0.19.0). The same for the packed matrices of the layers, which count more. With too little free memory a rank packs only some of them, and nothing is printed, or none, and then only rank 0 prints a line. If it is another rank, all four are slower and no log says why |
| `include/ds41_z2b_mxfp8_cuda.cuh:2757`, `:2931`, `src/runtime/25_attention.cuh:1679`, `src/runtime/26_moe.cuh:437`, `src/runtime/31_dspark_body.cuh:331` | **Confirmed** with the counts of the real weights. For up to 16 rows, the kernels for packed weights only take a matrix in which no eight rows need more than 640 words for their rarer exponents, or 320 in the `w2` of the shared experts. If one has more, its rank takes the kernel for plain weights, and nothing is printed. With the published weights that is so for the `wq_b` of the index in all eight layers, on all ranks, with 717 to 1273 words. So in decode passes the packed copy of these is only read from 17 rows on. It is also so for five to seven of the 40 shared `w2`, others on each rank, from 9 rows on, and for two or three of the drafter's three `wq_b`. The plain kernels read 8 to 12 % more. How much time that costs ds41-fast isn't measured. The mover's kernels were timed alone, on the Sparks with the real matrices of all four ranks: the plain way took about 31 us instead of 25 for a matrix of the index, 20 to 21 instead of 16 for a `w2` from 9 rows on, and 44 instead of 40 for a `wq_b` of the drafter. Reckoned from these, the eight matrices of the index would make about 50 us in a decode pass. Neither a pass nor ds41-fast's own kernels were timed for it. The numbers stay right: the results have the same bytes both ways, so it doesn't matter either that one rank takes a layer packed and another one plain |
| `include/ds41_decode_moe_opt.cuh:654`, `:674`, `src/runtime/13_moe_decode.cuh:492`, `:509` | One thread fetches a block's next task, and the others read it after a barrier. If the task's expert has no rows, all go on to the next one without another barrier, so a slow thread could read that one instead. The experts in the list always have rows, so it can't happen today |
| `src/runtime/21_kv_pool.cuh:1093`, `:904` | A slot that took entries from another one has a note not to write these again (`arm_resume_redirect`, `:1682`). `reset_slot` removes the note (`:727`), and `truncate_slot` doesn't. `prepare_fork_slots` resets a slot only if it has tokens. So one that was cut to nothing before that would become a branch and still have the note, and what the branch writes at those positions would be lost without a word. No request brings that about. The engine cuts a slot to where the rows began that it checks, plus those that stay (`src/engine/12_step_tp4.cuh:5850`), or to a checkpoint, and neither is ever 0. Random orders found the same gap in the port. It is closed there, and `stage` refuses such a cut too |
| `include/ds41_sparknet_transport.cuh:197` | **Fixed** in `25c7625` (v0.19.0). Only with cables in a ring. `DS41_SPARKNET_SINGLE_LANE_MAX_BYTES` takes `24576x` for 24576, and a value above 1 MiB leaves the default in place without a word. If the ranks differ then, they do refuse to start |
| `include/ds41_sparknet_transport.cuh:203`, `include/ds41_sparknet_config.hpp:78` | **Fixed** in `25c7625` (v0.19.0). **Confirmed** by a comparison of 100,000 maps. If a name or an address in the map has a byte 0 in it, what follows is cut off without a word |
| `include/ds41_sparknet_config.hpp:296` | The reader stops at the end of `nodes`, and takes the first of two fields with the same name. So a map that is broken behind that, or has a second `nodes`, is accepted. JSON readers in general take the last one |
| `include/ds41_sparknet_transport.cuh:772` | The ranks don't compare their maps, and what doesn't fit in one of them is only a warning in the log. If two maps differ, the start fails later, with `ibv_modify_qp(RTR,mesh): Connection timed out`, which names neither a rank nor a card. The port tries each cable then, and says which one |
| `include/ds41_gpu_direct_ring.hpp:2527`, `:2593`, `:3335`, `include/ds41_wormhole_roce.cuh:1474` | A kernel that waits for the ring reads `fault_cached`, waits, and writes 0 there if all went well. It would take back what a kernel on another stream has noted meanwhile. **Can't happen** in what the engine launches with the default settings, up to chunks of 16,384 rows: in recordings of 744 passes no two launches on different streams write this word at the same time. The ring's own word, `fault`, would still have it too, and the engine reads that one before it uses a pass's results. The port writes the 0 only where it waits for a send buffer |
| `include/ds41_decode_fused.cuh:4120`, `:4159` | The kernel reads `kv_cur` with `__ldg` and at its end writes to the same place. `__ldg` is only for memory that nobody writes while the kernel runs. It can't do harm here, since what is written depends on all that was read. The check for `.nc` in `tests/ptx` found it |
| `include/ds41_prefill_w2_cdfp16_cuda.cuh:671`, `:1048`, `:1067` | Only with `DS41_W2_DIRECT_MR_CDFP16=1`. If the head of a coded band is wrong, the kernel notes that in `fault_cached` alone, and nothing on the CPU reads that. The rank sends nothing more and says nothing, and the others stop after their time limit. So the log blames the wrong ranks |
| `include/ds41_prefill_w2_cdfp16_cuda.cuh:1018` | Each thread looks for a fault for itself, while another block of the same launch may be noting one (`:1047`). If the first thread leaves and others go on, they read a head that nobody has put into shared memory, and take an address from it. It needs a message with a wrong head. Only with `DS41_W2_DIRECT_MR_CDFP16` |
| `include/ds41_cert_head_tc.hpp:485-501`, `include/ds41_cert_head_tc_cuda.cuh` | **Fixed** in `01cf011` (v0.20.0). Where nothing is known of a token's score, its lower bound is -3.4e38. But the lowest `float` is -3.4028e38, so a score can be below that, and then the bound is wrong. It takes a temperature near 3e-39. The port had taken the number over |
| `include/ds41_edit_copy.hpp:427-433` | New in v0.20.0. A copied draft that changes the values of a table looks for the next one in its column. All other searches there stop after 16,000 bytes, this one only at the end of the line. So with a text of several MB in one line, each draft may read all of it, while the GPUs wait. Nobody has measured it |
| `include/ds41_edit_copy.hpp:193`, `:956` | New in v0.20.0. Tokens without text are kept as a byte 0xFF and their number. A token whose own text begins with that byte is taken for one of them, and then the place of the next token is wrong. At worst a draft is worse, and no answer is wrong |
| `src/engine/07_engram_store.cuh:291`, `:259` | A table of the Engram without a header doesn't say whose it is. If two ranks have each other's file, both start and look up wrong rows, without an error. Since `a8b1b53` (v0.16.0) the launcher compares the files with `engram_manifest.json`, if the pack has one, and since `4edf18e` (v0.19.0) the engine at least refuses one of another size. With a header, each rank sees only its own share of the heads, so in files that weren't made together a row could have two owners or none. That is **fixed** in `fe6b357` (v0.16.0): there is only one way to share them out |
| `src/engine/04_net_helpers.cuh:67` | `DS41_VERBS` can name an address index for each of the two cards (`a:3,b:5`). The second one is read and dropped, and both cards take the first. If only one card is named, it is used for both rails, and nothing says so |
| `src/engine/06_cluster_mesh.cuh:2639`, `:2702`, `:2763` | Rank 0 sends any number of rows in `CMD_EVAL_DSPARK_PROBS` and `CMD_TRACE_GATHER_TOP32`, but a worker gives up if there are more than 64 (`:3668`) or 256 (`:3691`). No caller has more today. `CMD_BLOCK_VERIFY` sends its structs as they lie in memory, with four bytes in each that nobody has set |
| `front/src/main.rs:3257` | If a request's numbers turn out to be damaged, tokens that came in the same batch before that never reach the client. How many come at once depends on the drafts, so the same answer can end sooner or later before its error |
| `include/ds41_nvme_kv_tier.hpp:641` | If a conversation is dropped or a write fails while it is being put on the disk, its blocks are free, but what they already have is erased only at the next clean-up. If nothing else asks for one, that is up to an hour later. Only with `DS41_NVME_KV` |
| `include/ds41_decode_fused.cuh:1331` | **Confirmed** in the PTX of v0.20.2. `rt_mhc_post_update_phase1_96t_p15i_kernel` means to load its 24 factors before it waits for the kernel before it, and the comment says so. The compiler moves these loads behind the wait, so they save no time. The loads of the rows do stay before it |

## 36. A silent connection blocks the start

**Fixed** in `e2e58e9` (v0.19.0). A port stays open until the right rank has greeted, and every wait at the start has a limit.

`src/engine/06_cluster_mesh.cuh`, `src/engine/04_net_helpers.cuh:95`

Rank 0 waits up to 180 s for the others to connect. What it reads after that has no limit: `recv_all` waits until the
bytes are there or the connection ends. The greetings (`:4638`, and on the other side `:4695`), the barrier before the
network cards (`:4711`) and the agreement on the settings (`:924`, `:950`) all use it. So a rank that hangs there, or whose
computer is gone, keeps the others waiting until somebody stops them, and nothing is written.

Rank 0 also takes the first connection that comes to a rank's port and closes the port then (`:4608`). If that was somebody
else, a port scanner for example, the real rank can't get in any more. If the stranger says nothing, rank 0 waits for ever.
If it says something else, the start fails.

Three smaller things are in the same lines. A worker's `connect` has no limit of its own either (`:4666`). Rank 0 doesn't look whether its answer to the agreement could be sent, and goes on
(`:943`). And a worker takes the greeting from any rank, since it compares all fields but that one (`:4699`).

In the port each of these waits has a deadline. Rank 0 keeps its port open until the right rank has greeted it, and both
sides check who greets.

## 37. The Engram's CPU and GPU disagree

**Confirmed.** `src/engine/07_engram_store.cuh:16` gives zero for scale 255. At `:93` the GPU gives a NaN, despite
`:89`. On a GB10, of all 65,536 pairs of a scale and a code, 254 differ in bf16: all codes but the two NaNs at that
scale. For code `0x38` the CPU gives `0000` and the GPU `7fff`. The port's kernel agrees with the original's GPU.
[The comparison](../mover-engram/README.md#the-rows-on-one-gpu) also checks the stand-in, which used to follow the CPU.

**Reachable:** the test tables have such scales. Whether the released weights have any isn't known.

Since `73ad5aa` (v0.19.0) the comment says where the two differ. The code is the same, also in v0.20.2.

## 38. Special tokens in an answer take minutes

**Fixed** in `6f998d0` (v0.20.0), as below: it goes through the text once.

**Confirmed** by `tests/stall_diff.rs`. An earlier answer of the model may contain eight special tokens, such as `<｜box｜>`.
`push_assistant_content` (`front/src/encoding1214.rs:54`) searches for all eight, takes the first one that it finds, and
begins anew behind it. Those that don't occur are searched up to the end of the text each time. So the time grows with the
square of the length.

A request of 1 MB, with a text and thoughts of the model that consist of `<｜box｜><｜/box｜>` only, took 59.7 s on a busy
host. The port took 0.16 s. With 256 KB it was 3.7 s. The names and values in the arguments of earlier calls take the same
way (`:456`, `:458`). With one such value of 1 MB it was 244.5 s, and 0.42 s in the port. Up to 32 MB are accepted, and
the length of the prompt is only checked after this. That would take about 1,000 times as long as 1 MB, but nobody has run
it. Each request has a thread of its own, so the others go on, with one core less for each such request.

A fix: go through the text once, and look at each place that begins with `<` if one of the eight stands there.

## 39. After a fault of the ring, a long prompt can wait for good

**Read, not seen.** Once the ring has a fault, its kernels return and leave the receive buffer as it is
(`ds41_ring_unpack_allgather_bytes_wide_kernel`, `include/ds41_gpu_direct_ring.hpp:4963`). Prompts of 640 rows or more send each row's six
experts that way. The buffer is `d_q_local`, which also holds queries of the attention. The kernels after the ring don't look at
what is in it:

- `rt_sp_unpack_moe_ag_kernel` (`src/runtime/03_device_mem_mma.cuh:277`) and `rt_cyclic4_unpack_moe_ag_kernel`
  (`include/ds41_prefill_cyclic4_ced.cuh:508`) copy it.
- From 7,168 rows on, `rt_moe_pack_csr_scatter_ab_packed_kernel` (`include/ds41_prefill_w1w3_warp_tma.cuh:271`) puts it into
  the lists of the experts, and leaves out what is no expert (`:305`, `:322`).

The second step of the experts then adds up a row's six parts one after the other, and each waits on the GPU until the
one before it has been added (`include/ds41_prefill_w2_direct_mr.cuh:439`, `include/ds41_prefill_w2_l2reuse.cuh:710`,
`include/ds41_prefill_opt.cuh:2389` and others). These loops have no time limit, and don't ask whether the ring has a fault.
If the bytes say 384, or the same expert twice, a row lacks a part, and whoever needs it waits for good. The host only asks
for the ring's fault after the pass, so it never gets there: the process has to be killed, and nobody learns the reason.

A NaN can't cause this, since the router repairs its choice (`include/ds41_router_guard.cuh:53`).

A fix: look at the six when they come. The port's kernels give a row with experts that no row can have the first six and
weights of zero, and note it. So the pass ends, and then it fails with the ring's fault.

## 40. Lanes write what others may still be reading

The lanes of a warp read a number in shared memory, compare theirs with it, and find the best by shuffles. Then the first lane writes
it back. A shuffle or a vote makes lanes wait, but orders no memory, as in [9](#9-lanes-write-to-a-send-buffer-after-a-vote). So
NVIDIA's memory model allows that a lane reads the new number where it should have the old one. The order check of `tests/ptx` reports it
for these, at `6ada186`:

- `src/runtime/11_csa2_flash_attn.cuh:699` and `:715`: the largest score of a head so far.
- `include/ds41_dspark_int8_head.cuh:2297` and `:2331`, `:2372` and `:2407`: the best token of a draft. `:4541` and `:4555`: the best ones.
- `dspark_markov_asym_p17f_part_kernel` in `include/ds41_dspark_fast_body.cuh`, for 16 drafts.
- `include/ds41_prefill_mhc_direct_ag.cuh:775` and `:789`: here lanes read the codes of 32 columns after a barrier, and in the next step
  others write the next codes to the same place.
- `include/ds41_router_l2_prefetch_cuda.cuh:660`: for one row with up to 32 experts to choose from, six lanes write the chosen ones and
  their weights to shared memory, in the order of their numbers. Then each lane reads one that another may have written, without any
  barrier. In v0.18.0 it's the same.
- `include/ds41_router_l2_prefetch_cuda.cuh:436` and `:445` (`:440` and `:449` in v0.20.2), with five rows or more: twelve lanes read the words
  of a row that say which experts may still be chosen, and copy them out. In the next turn the first lane writes the words of another row
  to the same place, after votes only. If a lane read these, an expert could be missing in its row, and the row would get wrong ones without an
  error. Only with `DS41_CERT_INT8_ROUTER=1`, as the place before.
- `include/ds41_pb_cert_bv_cuda.cuh:488` and `:595`: each lane writes minus infinity for a row, and the first one later writes the bounds of
  all of them. If the two changed places, the row would seem to need no closer look. Only with `DS41_PB_CERT_BV`.
- The kernels that wait for the ring read `fault_cached` in all lanes, and the first one writes it after a vote
  (`include/ds41_gpu_direct_ring.hpp:4171`, `:4832` and `:5398`, and the same in `include/ds41_pdl_fused_epilogue.cuh`). With two nodes
  `rt_tp2_combine_tx_begin_kernel` does it too (`include/ds41_tp2_split_moe.cuh:3436` and `:3444` in v0.20.2).

It likely can't go wrong on today's GPUs: a warp starts its reads and writes of shared memory in their order, and mostly the number
that a lane gives to the shuffle depends on what it has read. So this is a promise that is missing, as in 8.

In a few more places several blocks write the same word without an atomic: 1 for a fault, or the same sequence number
(`include/ds41_cdfp16_ring_cuda.cuh:726` and `:812`, `include/ds41_prefill_w2_cdfp16_cuda.cuh:671`, `:1048` and `:1067`,
`src/runtime/06_norm_rope_quant.cuh:258`). `include/ds41_router_guard.cuh:47` and `:48` write the number of a bad row there, so if
two rows are bad, chance decides which one the log names. And some read a word plainly that others raise by atomics, to skip work
(`src/runtime/04_prefill_wire_philox.cuh:358`, `src/runtime/16_lm_head.cuh:876`, `src/runtime/17_eagle3_kernels.cuh:732` and `:1489`, `include/ds41_pb_cert_bv_cuda.cuh:1216`). An old value there only means that less is skipped.

A fix: `__syncwarp()` before the first lane writes, and before the next step. The port has that. In v0.16.0 the two places at `:2297` and
`:2372` are as they were. The others weren't looked at there. In v0.20.2 the check still reports something at every point of this
list but the one in `include/ds41_prefill_mhc_direct_ag.cuh`, where the code is the same as before (`:829` and `:843`).

## 41. Other names match everything

`SkeletonSamIndex` in `include/ds41_spec.hpp` finds a place in the text that is like its end but for the names, such as a line of
code that was written before with another variable. It has to know which tokens are no names: brackets, keywords and the like. These
are the `fixed_literals`, which its constructor takes (`:58`) or `set_fixed_literals` (`:61`). A test gives it some
(`tests/test_core.cpp:126`), but the engine gives it none (`src/engine/01_request_state.cuh:150`). Then every token is a name, and two
windows of 5, 8 or 12 tokens match if tokens are repeated at the same places in them. So any five tokens that differ from each other match
any five others, and the draft takes what stands at the same places in the end of the text.

For one or two greedy requests, `src/engine/12_step_tp4.cuh:4557` asks it (`extend_chain`) for up to four tokens after the drafter's, if the text
has no place that really is the same.

**Confirmed** with the header of v0.18.0, on seven texts: source code, documents and a script. At each place it was asked as the engine asks, and
its tokens were compared with how the text goes on. Of 15,932 rows, 755 were right, which is 5 of 100:

| Text | Places | With an answer | Rows | Right |
| :--- | ---: | ---: | ---: | ---: |
| `include/ds41_spec.hpp` | 39,983 | 1,673 | 4,185 | 318 |
| `include/ds41_tage_ras.hpp` | 22,023 | 743 | 1,878 | 74 |
| A source file of the port | 3,809 | 153 | 399 | 15 |
| A script in Python | 2,532 | 265 | 683 | 18 |
| Documents of the port | 39,983 | 1,701 | 4,054 | 168 |
| This document | 34,856 | 1,781 | 4,344 | 134 |
| The README of ds41-fast | 1,684 | 149 | 389 | 28 |

A place that really is the same, which is tried first, gives rows of which 30 to 53 of 100 are right in these texts. No answer is wrong because
of this, since the model checks each token. How much time these rows cost wasn't measured.

A fix: give it the tokens without a letter and the keywords, or leave this source out. The port leaves it out. In v0.19.0 and v0.20.2 it is the same.

## Kernels that nothing launches

This is dead code and no bug: it makes no output wrong. 117 of the kernels, with about 9,500 lines, are never launched
by the engine or the runtime, with any setting. 99 of them are compiled into the library all the same, which costs build time and
size. The port leaves them all out. The lines are those of `d29e908`.

**Mostly open**: `c8f22e2` (v0.17.0) removed 43 of them, **R** below, and `2be0d31` (v0.20.0) four more, **S**. The other 70 are
still in v0.20.2. v0.19.0 has seven new ones, and two that nothing can reach. They have a [table of their own](#new-in-v0190), and are
in v0.20.2 too. Each kernel that came with v0.20 has a launch.

How we know: in the object files there is no way from the library's functions to a launch of them (`tests/ptx/launched.py`). And in the source,
either no launch of them exists, or only in functions that nobody calls. For `ds41_ring_wait_and_reduce4_f32_kernel`,
`ds41_ring_wait_and_unpack_bf16ag_kernel` and `ds41_ring_wait_and_unpack_allgather_bf16_kernel` it is another branch of an `#if`:
`DS41_RING_HAS_1THREAD_WAIT` is always defined (`include/ds41_gpu_direct_ring.hpp:33`).

Two more are launched in the source, but nothing can get there. `rt_mhc_project_and_pre_mix_fused_f32_kernel`
(`src/runtime/05_embed_mhc.cuh:1147`) and `rt_mhc_post_update_next_fused_f32_kernel` (`:906`) only run if a layer has weights that
weren't split. With `DS41_MHC_ONTHEFLY_FP32=0` the start splits the weights of all layers, or it fails
(`src/runtime/22_init_lifecycle.cuh:1565`), and with the default they aren't used. They stay out too.

Kernels that this model never reaches, and those that only a setting reaches, have tables of their own below.

**T**: a test of ds41-fast launches it, so removing it means changing that test. **P**: `pack/build_svd_head.cu` does. **A**: the
runtime sets its attributes at the start, and never launches it. **N**: it isn't in the library either. **R**: v0.17.0 removed it.
**S**: v0.20.0 did.

| File | Kernels, with their lines |
| :--- | :--- |
| `include/ds41_decode_fused.cuh` | `rt_mhc_post_update_phase1_48cta_p12_kernel` (1119, **N**, **R**), `rt_mhc_post_update_phase2_48cta_p12_kernel` (1235, **R**), `rt_mhc_post_update_rsqrt_premix_512t_p12_kernel` (1711, **N**, **R**), `rt_mhc_project_smallm_f32_p12_kernel` (1878, **R**), `rt_mhc_sinkhorn_mcta_p12_kernel` (2025, **R**), `rt_mhc_project_split8_gemv_p12_kernel` (2053, **R**), `rt_mhc_sinkhorn_from_sharded_ag_p12_kernel` (2148, **R**), `rt_router_gemv_topk6_csr_96cta_p12_kernel` (2294, **N**, **R**), `rt_router_sharded96_top6_cpasync_p12_kernel` (2435, **N**, **R**), `rt_router_topk6_csr_p12_kernel` (2645, **T**), `rt_router_sharded96_top6_mcta_p12_kernel` (2916, **R**), `rt_router_sharded96_top6_mcta_pdl_p15i_kernel` (2956, **T**), `rt_router_merge_top6_csr_p12_kernel` (3009, **T**), `rt_router_merge_top6_csr_pdl_p15i_kernel` (3077, **T**), `rt_csa2_swa_flash_attn_tc_p12_kernel` (3153, **R**), `rt_csa2_flash_split_merge_ring_p12_kernel` (3442, **R**), `rt_csa2_swa_flash_attn_tc_pdl_p15i_kernel` (3519, **R**), `rt_csa2_flash_split_merge_ring_pdl_p15i_kernel` (3806, **R**), `rt_fused_qkv_post_norms_p12_kernel` (3893, **R**), `rt_router_sharded96_gemv_cpasync_p12_kernel` (5093, **R**) |
| `include/ds41_dspark_int8_head.cuh` | `pb_cert_packed7_kernel` (1535), `dspark_markov_top2_clean_batched_part_kernel` (2900, **T**), `dspark_top2_final_pack_kernel` (3250, **T**, **N**), `dspark_local_top2_strided_pack_kernel` (3288, **T**, **N**), `dspark_reduce_top8_pack_kernel` (3334, **T**, **N**), `dspark_markov_top4_lse_clean_batched_part_kernel` (3470, **T**), `dspark_top4_lse_final_pack_kernel` (3935, **T**, **N**), `dspark_local_top4_lse_strided_pack_kernel` (3980, **T**, **N**), `dspark_reduce_top16_lse_pack_kernel` (4039, **T**, **N**) |
| `include/ds41_csa2_longctx.cuh` | `lctx_pack_idx_k_pages_kernel` (297, **T**), `lctx_unpack_idx_k_pages_kernel` (389, **R**), `lctx_csa2_split_tree_merge_step_kernel` (1824, **T**), `lctx_csa2_indexer_prefill_tc_kernel` (1981, **A**), `lctx_csa2_indexer_decode_mxf4_splitk_kernel` (4624, **A**) |
| `kernels/ds41_mxfp4_moe.cu` | `ds41_moe_union_up_swiglu_kernel` (55, **T**), `ds41_moe_combine_canonical_kernel` (188, **T**), `ds41_moe_down_mxfp4_0ulp_kernel` (211, **T**), `ds41_moe_cold_m1_smem_h_kernel` (303), `ds41_moe_tc_fused_w1w3_swiglu_kernel` (380) |
| `include/ds41_prefill_attn_opt.cuh` | `rt_prefill_csa2_flash_attn_opt_kernel` (1141, **T**, **A**) |
| `kernels/ds41_c1_megakernel.cu` | `ds41_c1_fused_mhc_rmsnorm_mxfp8_kernel` (49, **N**, **S**), `ds41_c1_fused_router_csr_kernel` (212, **N**, **S**) |
| `kernels/ds41_mxfp4_blackwell_mma.cu` | `ds41_moe_lockfree_gather_reduce_kernel` (560), `ds41_moe_m1_bf16_w1w3_swiglu_kernel` (641), `ds41_moe_m1_w2_scatter_kernel` (722), `ds41_moe_cold_grouped_w1w3_swiglu_kernel` (791), `ds41_moe_cold_grouped_w2_scatter_kernel` (907) |
| `kernels/ds41_layer_full.cu` | `ds41_mhc_pre_mix_kernel` (25), `ds41_mhc_post_residual_kernel` (47, **T**), `ds41_rope_qk_kernel` (81), `ds41_csa2_swa_flash_decode_kernel` (107, **T**), `ds41_mla_fp4kv_splitk_kernel` (184, **T**), `ds41_mla_splitk_reduce_kernel` (290, **T**), `ds41_swiglu_clamp_kernel` (318, **T**), `ds41_device_bucket_partition_kernel` (335, **T**), `ds41_device_pack_routed_pairs_kernel` (434, **T**) |
| `include/ds41_hfd_fastweights_cuda.cuh` | `rt_hfd_compute_keys_kernel` (399, **R**), `rt_hfd_update_from_block_verify_kernel` (463, **R**), `rt_hfd_update_greedy_pa_kernel` (926, **R**), `rt_hfd_add_logits_kernel` (1062, **R**) |
| `include/ds41_wormhole_roce.cuh` | `ds41_wormhole_begin_op_kernel` (267, **N**, **R**), `ds41_wormhole_wait_waves_1warp_kernel` (997, **R**), `ds41_wormhole_unpack_bf16_reduce_kernel` (1068, **R**) |
| `src/runtime/14_moe_prefill.cuh` | `rt_moe_prefill_w2_c4_ticket_kernel` (379, **A**) |
| `include/ds41_prefill_sp_a2a_kernels.cuh` | `rt_p15k_wo_b_sp_a2a_64x128_reg_kernel` (457) |
| `src/runtime/05_embed_mhc.cuh` | `rt_mhc_post_update_rsqrt_premix_4cta_kernel` (2227, **N**) |
| `include/ds41_cdfp16_rs_cuda.cuh` | `cdfp16_encode_vec_kernel` (79, **R**), `cdfp16_encode_tail_kernel` (124, **R**), `cdfp16_certify_reduce4_stashed_kernel` (178, **R**) |
| `src/runtime/18_dspark_kernels.cuh` | `rt_dspark_local_argmax_strided_kernel` (1407, **R**), `rt_dspark_markov_argmax_part_kernel` (1482, **R**), `rt_dspark_argmax_final_kernel` (1587, **R**) |
| `include/ds41_gpu_direct_ring.hpp` | `ds41_ring_wait_and_reduce4_f32_kernel` (4190), `ds41_ring_wait_and_reduce4_bf16_kernel` (4236), `ds41_ring_wait_and_unpack_bf16ag_kernel` (4445), `ds41_ring_wait_and_unpack_allgather_bf16_kernel` (4855, **T**) |
| `include/ds41_pb_cert_bv_cuda.cuh` | `pb_cert_ref_bf16_tc_kernel` (2620, **R**), `pb_cert_rescore_sparse_support_kernel` (2758, **R**) |
| `include/ds41_decode_moe_lpt.cuh` | `rt_moe_build_lpt_order_kernel` (2673, **T**), `rt_moe_decode_w2_lpt_lockfree_kernel` (2808, **T**) |
| `include/ds41_dspark_body_opt.cuh` | `dspark_dedup_scatter_bf16_kernel` (196, **R**), `dspark_dedup_scatter_fp8_kernel` (221, **R**), `dspark_dedup_scatter_f32_kernel` (255, **R**), `dspark_shortlist_merge4_contig_kernel` (3250), `dspark_shortlist_merge4_ptrs_kernel` (3274) |
| `kernels/ds41_drafter_svd_head.cu` | `ds41_svd_project_h_kernel` (26, **P**), `ds41_svd_screen_int8_dp4a_kernel` (62, **P**), `ds41_svd_exact_rescore_bf16_kernel` (111, **P**) |
| `kernels/ds41_csa2_attn.cu` | `ds41_csa2_subpage_ub_kernel` (31), `ds41_csa2_exact_score_surviving_kernel` (85), `ds41_kv_compress_2to1_kernel` (126) |
| `include/ds41_prefill_discard_stride.cuh` | `p15o_idx_strided_gather_u4_kernel` (557, **T**), `p15o_idx_strided_unperm_u4_kernel` (608, **T**), `p15o_idx_strided_unperm_i32_kernel` (643, **T**) |
| `kernels/ds41_dense_fp8.cu` | `ds41_dense_fp8_block32_gemv_kernel` (53, **T**), `ds41_router_scores_bf16_kernel` (103, **T**) |
| `src/runtime/03_device_mem_mma.cuh` | `rt_sp_pack_qkv_ag_kernel` (156, **R**), `rt_sp_unpack_qkv_ag_kernel` (197, **R**) |
| `include/ds41_z2b_mxfp8_cuda.cuh` | `z2b_decode_to_raw_gpu_kernel` (2088, **R**) |
| `kernels/ds41_glp.cu` | `ds41_glp_project_rows_kernel` (95, **T**), `ds41_glp_project_rows_devm_kernel` (107, **T**), `ds41_glp_project_rows_f32_bf16canon_devm_kernel` (294, **T**), `ds41_glp_project_rows_bf16_devm_kernel` (404, **T**), `ds41_glp_project_mhc4_mean_bf16_devm_kernel` (474, **T**) |
| `include/ds41_prefill_cyclic4_ced.cuh` | `rt_cyclic4_unpack_qkv_ag_kernel` (420) |
| `kernels/ds41_comm_direct4.cu` | `ds41_direct4_publish_and_wait_kernel` (32), `ds41_direct4_reduce_fp32_kernel` (61) |
| `include/ds41_prefill_superbatch.cuh` | `rt_cyclic4_pack_rows_kernel` (457, **N**, **R**), `rt_cyclic4_unpack_rows_kernel` (483, **N**, **R**) |
| `include/ds41_sharded_reads.cuh` | `rt_pack_qkv_shard_bf16` (428, **T**) |
| `include/ds41_decode_moe_opt.cuh` | `rt_prefetch_l2_weights_kernel` (2007, **R**) |
| `src/runtime/06_norm_rope_quant.cuh` | `rt_act_quant_dequant_fp8_inplace_kernel` (339, **R**) |
| `include/ds41_prefill_w1w3_warp_tma.cuh` | `rt_moe_build_tiles_range_kernel` (436, **T**) |
| `include/ds41_cert_head_tc_cuda.cuh` | `p17c_cert_split_reconstruct_row_int8_kernel` (1654, **R**) |
| `src/runtime/36_debug.cuh` | `p17c_l2_flush_kernel` (344, **T**) |
| `include/ds41_dspark_b3_adapter.hpp` | `project` (281, **T**, **N**, **S**), `score_depth` (327, **T**, **N**, **S**). Only a test includes this file, so `DS41_DSPARK_B3_ADAPTER` does nothing, see [35](#35-small-ones). The kernel of the same name in `include/ds41_dspark_b2_adapter.hpp` (234) is launched |

### New in v0.19.0

| File | Kernels, with their lines in `471610f` |
| :--- | :--- |
| `src/runtime/12_moe_router_csr.cuh` | `rt_tp2_compute_dead_rows_mask_kernel` (67), `rt_router_mask_dead_rows_kernel` (128) |
| `src/runtime/33_verify.cuh` | `rt_verify_clamp_dead_rows_kernel` (23), `rt_decode_suffix_replay_commit_last_kernel` (35) |
| `src/runtime/16b_lm_head_g16.cuh` | `g16_build_packed12_kernel` (611) |
| `src/runtime/05_embed_mhc.cuh` | `rt_embed_mhc_init_packed12_kernel` (44) |
| `include/ds41_tp2_split_moe.cuh` | `rt_tp2_prefill_patch_expert_tables_kernel` (3770, **T**). Only tests call its launcher (4685) |

`g16_seed_packed12_kernel` (`src/runtime/16b_lm_head_g16.cuh:525`) and `g16_exact_packed12_kernel` (`:572`) have a launch, for a
head in 12 bits. It asks for `head_packed12` (`:941`, `:970`), and nothing ever sets that.

### Kernels that this model never reaches

These have a launch, but it is for a size that DeepSeek-V4.1-Flash doesn't have on four ranks, or behind a choice that no
caller makes. So no setting and no request gets there. It is dead code for this model only, and no bug: another model or another
number of ranks could need some of it. The port had 66 kernels for them, and leaves them out since 25 December 2026. They
aren't among the 117 above.

How we know: each condition was read at the place that is named. Apart from that, all traces of ds41-fast were searched for
these kernels, of each of the four ranks, alone and over cables, with made-up weights and with the sizes of the real ones, and
so was the list of the kernels that run by default. None of them is there.

| Kernel | Which of its variants | Why never here | Kernels in the port |
| :--- | :--- | :--- | ---: |
| `rt_moe_decode_w2_fast_p13c_kernel` (`include/ds41_decode_moe_opt.cuh:1564`), `rt_moe_decode_w2_wormhole_p15o_kernel` (`include/ds41_wormhole_roce.cuh:345`), `rt_moe_decode_w2_lpt_kernel` (`include/ds41_decode_moe_lpt.cuh:2927`), `rt_moe_decode_lpt_fused_kernel` (`:3518`) | those for 512 inner columns | An expert has 2304 inner columns, so a rank has 576 | 28 |
| `z2b_mxfp8_decode_coop4_kernel` (`include/ds41_z2b_mxfp8_cuda.cuh:1007`) | all | For packed matrices of up to 1,152 rows (`:2502`). Only those with 4,096 rows or more are packed (`include/ds41_z2b_mxfp8.hpp:190`), or 2,048 for `wo_a`, which has a kernel of its own | 8 |
| `z2b_mxfp8_decode_seq16_kernel` (`include/ds41_z2b_mxfp8_cuda.cuh:822`) | for 9 to 16 rows of input | Only if `force_mode` asks for it (`:2348`, `:2502`), and no caller does | 2 |
| `z2b_mxfp8_decode_seq16_kernel`, `z2b_mxfp8_decode_wide_allwarp_kernel` (`:1165`) | for up to 16 rows of input and an odd number of panels of 64 columns | Only the shared expert's `w2` has an odd number, and it has kernels of its own for up to 16 rows (`:2907`) | 6 |
| `z2b_mxfp8_decode_wide_allwarp_kernel` | with one or two warps for 17 rows of input and more, and with two for up to 16 | For matrices of up to 2,048 rows (`:2372`), which aren't packed as above, or for more than 48 rows of input, which never go there (`include/ds41_z2b_runtime_bridge.cuh:149`) | 16 |
| `wide` (`include/ds41_z2b_mxfp8.cuh:153`), `coop8` (`:64`) | `wide` for 1,280, 2,048 and 4,096 columns, `coop8` for 5,120 | Only the shared expert's `w2` goes there, which has 576 columns (`include/ds41_z2b_runtime_bridge.cuh:134`) | 4 |
| `rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel` (`include/ds41_prefill_tma.cuh:1604`) | all | For shared experts of 1,024 columns or more on a rank (`:120`), and here they are 576. That holds for each value of `DS41_PREFILL_TMA` | 1 |
| `rt_prefill_mxfp8_128x128_k64_s3_kernel` (`include/ds41_prefill_attn_opt.cuh:214`) | the one that evicts what it has read | Only with `a_evict_first` (`:1875`), which is off, and all five callers leave it so | 1 |

One more isn't reached either: `rt_linear_mxfp8_gemv_kernel` (`src/runtime/07_linear_mxfp8.cuh:11`) is for a matrix whose sides
aren't multiples of 32, or whose weights don't start at a multiple of 16 bytes (`:1144`). All matrices that go this way have
sides that are multiples of 32, and a pack starts each tensor at a multiple of 256 bytes (`pack/ds41_pack.py:25`).
The port still has it, as `coded_one` and `coded_one_bf16`.

### Kernels that only a setting reaches

They run if somebody sets one of these, so they aren't dead. Each is off by default, or on by default if the table says `=0`.
The port never launches 672 of its kernels for them, and `kernels/unlaunched.txt` has their names. Some others it only launches on
fewer than four Sparks.

| Setting | Read at | Kernels in the port |
| :--- | :--- | ---: |
| `DS41_BATCH_INVARIANT_EXACT=0` | `src/runtime/25_attention.cuh:1656`, `src/runtime/26_moe.cuh:570`, `src/runtime/27_layer_forward.cuh:261` | 55 |
| `DS41_C1_GPU_PIPELINE=1` | `include/ds41_c1_gpu_pipeline.cuh:29` | 4 |
| `DS41_DECODE_STAGE_PROF` | `src/runtime/22_init_lifecycle.cuh:627` | 1 |
| `DS41_DECODE_STAGE_PROF` with `DS41_P38A_PROF=1` | `include/ds41_decode_ar_overlap.hpp:16` | 3 |
| `DS41_GATE_SEP=1` | `src/runtime/02_env_flags.cuh:157` | 1 |
| `DS41_RING_DIRECT=0` | `src/engine/06_cluster_mesh.cuh:99` | 10 |
| `DS41_C1_RDMA_STRIPE=1` | `include/ds41_wormhole_roce.hpp:154` | 5 |
| `DS41_GLP_*` with a file | `include/ds41_glp.hpp:108` | 9 |
| `DS41_P41A_MHC_TERMS=1` | `include/ds41_mhc_behind_ar.hpp:652` | 1 |
| `DS41_MHC_ONTHEFLY_FP32=0` | `include/ds41_mhc_behind_ar.hpp:101` | 8 |
| `DS41_MHC_ONTHEFLY_FP32=0` with `DS41_PREFILL_MHC_P13E=0` | the same, `src/runtime/02_env_flags.cuh:197` | 2 |
| `DS41_PREFILL_MHC64=1` | `include/ds41_prefill_mhc64.cuh:25` | 4 |
| `DS41_PREFILL_MHC_P13E=0` | `src/runtime/02_env_flags.cuh:197` | 2 |
| `DS41_PREFILL_MHC_SKIP_H4B=0` | `src/runtime/02_env_flags.cuh:207` | 4 |
| `DS41_PREFILL_MHC_P21B=0` | `include/ds41_prefill_mhc_direct_ag.cuh:60` | 1 |
| `DS41_PREFILL_MHC_DIRECT_MOE_AG=0` | `src/runtime/02_env_flags.cuh:208` | 1 |
| `DS41_ROUTER_SHARED_LDG256=0` | `include/ds41_router_l2_prefetch.hpp:94` | 2 |
| `DS41_PDL_FUSED_EPILOGUE=0` | `src/engine/06_cluster_mesh.cuh:9542` | 5 |
| `DS41_PDL_FUSED_EPILOGUE=0` with `DS41_DECODE_FUSED=0` | `src/runtime/27_layer_forward.cuh:1234` | 1 |
| `DS41_ENGRAM_GATE_FAST=0` | `src/runtime/02_env_flags.cuh:97` | 1 |
| `DS41_P41B_DENSE=0` or `=1` | `include/ds41_decode_fused.cuh:116` | 24 |
| `DS41_BINV_COSCHED_ROUTER_SHARED=0` | `include/ds41_decode_fused.cuh:184` | 3 |
| `DS41_DECODE_MOE_LPT=0` or `DS41_DECODE_MOE_LPT_MODE` | `include/ds41_decode_moe_lpt.cuh:166`, `:246` | 22 |
| `DS41_C1_MOE_PDL_REDASYNC=0` or `DS41_DECODE_M32_FAST`, or if such a launch fails | `include/ds41_decode_moe_lpt.cuh:347`, `include/ds41_decode_m32_fast.hpp:139` | 16 |
| `DS41_WORMHOLE_LOW_M=1` | `src/runtime/02_env_flags.cuh:275` | 3 |
| `DS41_DECODE_FUSED=0` or `DS41_TC_DECODE_GEMV=0` | `include/ds41_mhc_sharded.hpp:224` | 10 |
| `DS41_TC_DECODE_GEMV=0` | `src/runtime/02_env_flags.cuh:89`, `src/runtime/07_linear_mxfp8.cuh:1151` | 10 |
| `DS41_DECODE_MOE_OPT=0` | `src/runtime/02_env_flags.cuh:278` | 11 |
| `DS41_CERT_INT8_ROUTER=1` | `include/ds41_router_l2_prefetch.hpp:184` | 21 |
| `DS41_Z2B_P37D_SHARED_W2=0` | `include/ds41_z2b_runtime_bridge.cuh:101` | 4 |
| `DS41_DSPARK_MOE_M3_PDL=0` | `include/ds41_dspark_moe_m3_pdl.hpp:175` | 1 |
| `DS41_DECODE_PDL=0` | `include/ds41_decode_fused.cuh:67` | 44 |
| `DS41_ATTN_SERIAL3_M16=1` | `src/runtime/02_env_flags.cuh:171` | 4 |
| `DS41_LONGCTX_OPT=0` | `src/runtime/02_env_flags.cuh:92` | 9 |
| `DS41_SPEC_VERIFY_MODE=token` or `=block` | `include/ds41_block_verify.hpp:178` | 12 |
| `DS41_PB_CERT_BV=1` | `src/runtime/02_env_flags.cuh:293` | 20 |
| `DS41_LMHEAD_G16=0` | `include/ds41_lmhead_g16_rt.hpp:39` | 25 |
| `DS41_LMHEAD_G16_WARPS` | `include/ds41_lmhead_g16_rt.hpp:54` | 4 |
| `DS41_DSPARK_HEAD_G16=1` | `include/ds41_dspark_head_g16.hpp:52` | 8 |
| `DS41_CERT_SPLIT_NIBBLE` and its kind | `src/runtime/02_env_flags.cuh:113` to `:139` | 7 |
| `DS41_DSPARK_DIRECT_MR=0` | `include/ds41_dspark_diet.hpp:131` | 3 |
| `DS41_DSPARK_FAST_P17F=0` | `include/ds41_dspark_fast_body.cuh:77` | 8 |
| `DS41_HYBRID_TOPRACE=1` | `include/ds41_gumbel_top8_switch.hpp:253` | 1 |
| `DS41_GSAMPLE_TOP8=0` or `DS41_GUMBEL_TOP8_SWITCH=0` | `include/ds41_gumbel_top8_switch.hpp:231`, `:234` | 7 |
| `DS41_DSPARK_OVERRIDE_PACK`, a pack with a refiner | `src/runtime/22_init_lifecycle.cuh:2128` | 46 |
| `DS41_DSPARK_OVERRIDE_PACK` or `DS41_DSPARK_MARKOV_OVERRIDE`, a pack whose table of the last token is wider than 256 | `src/runtime/22_init_lifecycle.cuh:2128` | 20 |
| `DS41_DSPARK_B2_ADAPTER` | `src/runtime/22_init_lifecycle.cuh:2138` | 1 |
| `DS41_DSPARK_GUMBEL_1AG=1` and `DS41_DSPARK_MK_SHORTLIST_1AG=1` | `include/ds41_dspark_gumbel_1ag.hpp:17`, `include/ds41_dspark_diet.hpp:93` | 6 |
| `DS41_DSPARK_DENSE_FP4=1` | `include/ds41_dspark_diet.hpp:126` | 25 |
| `DS41_DSPARK_SVD_HEAD=1` | `include/ds41_dspark_svd_head.cuh:107` | 33 |
| `DS41_DSPARK_INT4_HEAD=1` | `src/runtime/02_env_flags.cuh:103` | 12 |
| `DS41_DSPARK_RES16_ADAPTER` | `include/ds41_res16_adapter.hpp:380` | 5 |
| `DS41_EAGLE3_PATH` | `src/engine/14_c_api.cuh:691` | 21 |
| `DS41_OCO_LOGIT_TEMP=1` | `include/ds41_oco_sam_hfd.hpp:197` | 1 |
| `DS41_SAM_SOFT_PRIOR=1` | `include/ds41_oco_sam_hfd.hpp:512` | 2 |
| `DS41_PROPOSAL_CALIBRATE=1` | `src/engine/10_step_common.cuh:126` | 3 |
| `DS41_PROPOSAL_CALIBRATE=1` with `DS41_SPEC_VERIFY_MODE=block` | `src/engine/12_step_tp4.cuh:2945` | 7 |
| `DS41_HFD_FASTWEIGHTS` with room for it, which 64 slots don't have | `include/ds41_hfd_fastweights.hpp:82` | 7 |
| The same with `DS41_SPEC_VERIFY_MODE=block` | `src/runtime/33_verify.cuh:1643`, `:1934` | 3 |
| `DS41_DSPARK_HEAD_PACKED5=0` | `include/ds41_dspark_packed_head.hpp:17` | 8 |
| `DS41_DSPARK_MTP2_DEMAND_PRUNE=0` | `src/runtime/32_dspark_draft.cuh:852` | 1 |
| `DS41_PREFILL_PAIRED_32K_W1W3=1` | `include/ds41_prefill_paired_32k.hpp:64` | 3 |
| `DS41_PREFILL_DISCARD_L2=1` | `src/runtime/02_env_flags.cuh:249` | 1 |
| `DS41_PREFILL_W1W3_M96=1` | `src/runtime/02_env_flags.cuh:233` | 1 |
| `DS41_PREFILL_W1W3_P16A=1` | `src/runtime/02_env_flags.cuh:239` | 3 |
| `DS41_CDFP16_RS=1` | `src/engine/06_cluster_mesh.cuh:150` | 14 |
| `DS41_W2_DIRECT_MR_CDFP16=1` | `include/ds41_prefill_w2_cdfp16_plan.hpp:62` | 14 |
| `DS41_W2_P42A_RESW2=1` | `include/ds41_prefill_w2_resw2.cuh:39` | 1 |
| `DS41_W2_ZIPF_INTERLEAVE=1` | `src/runtime/02_env_flags.cuh:270` | 1 |
| `DS41_W2_DUAL_MB_REUSE=1` or `DS41_W2_P24A_DUAL_MB=1` | `include/ds41_prefill_w2_dual_mb_plan.hpp:9`, `:14` | 3 |
| `DS41_PREFILL_DIGEST=1` | `src/engine/09_engine_state.cuh:14` | 2 |
| `DS41_PREFILL_OPT=0` | `include/ds41_prefill_opt.cuh:38` | 6 |
| `DS41_CED_W2_P24B=0` | `include/ds41_ced_w2_tiled.cuh:56` | 5 |
| `DS41_DEC_CQSP64=1` | `include/ds41_prefill_cqsp64_enc.cuh:178` | 1 |
| `DS41_SP_WO_A2A=0` | `src/engine/07_engram_store.cuh:562` | 4 |
| `DS41_L20_CKPT=1` | `src/runtime/29_decode_forward.cuh:2964` | 1 |
| `DS41_PREFILL_WOB_REGCKPT=0` | `include/ds41_prefill_tma.cuh:93` | 2 |
| `DS41_PREFILL_TMA=0` | `include/ds41_prefill_tma.cuh:80` | 1 |
| `DS41_PREFILL_TMA=2` | `include/ds41_prefill_tma.cuh:128` | 1 |
| `DS41_PREFILL_MOE_TMA_W1W3=1` or `DS41_PREFILL_MOE_TMA_W2=1` | `include/ds41_prefill_moe_tma.cuh:72` | 2 |
| `DS41_PREFILL_MOE_P13C_MAX_M` above 768 | `include/ds41_prefill_cyclic4_ced.cuh:183` | 1 |
| `DS41_PREFILL_ATTN_OPT=0` | `src/runtime/02_env_flags.cuh:192` | 20 |
| `DS41_PREFILL_CUBLASLT=0`, or if cuBLASLt has no plan | `include/ds41_prefill_opt.cuh:47` | 6 |

Four more settings make ds41-fast do what it also does when it runs out of memory: `DS41_Z2B_MXFP8=0`, `DS41_DSPARK_MK_INT8=0`,
`DS41_DSPARK_HEAD_PACKED7=0` and `DS41_DSPARK_BODY_OPT=0`. Their kernels aren't counted here. The list has them under `missing`.
