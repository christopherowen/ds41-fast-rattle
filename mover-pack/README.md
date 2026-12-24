# Whether a pack is good for a start

`try_pack` says beforehand whether the mover can start with the weights that ds41-fast's programs have made. It needs no
GPU, no driver and no kernels, and takes less than 1 GB of memory.

```sh
try_pack ~/models/ds41-pack-tp4; echo "ended with $?"      # all rankN.ds41 that lie there. The last line is YES or NO
try_pack --no-sums rank0.ds41                              # one pack, without its checksums
```

Why it is needed: when it starts, the mover packs 100 matrices once more, so that kernels for few rows read less. Two
things about the weights decide whether that works, and no pack made up for a test can tell how they are in the real ones:

- A packed matrix must have less than 96 % of its bytes.
- Three exponents of a matrix have short codes. The others go into words of eight, and for some matrices there is only
  room for so many of these words in eight rows: 320 for the shared experts' `w2`, 640 for the index's `wq_b`, and 640 and
  1600 for the drafter's `wq_b` and `wo_a`. For the others the kernels go around in the room that there is.

ds41-fast goes on with such a matrix as it was, and says so only in a count on rank 0. The mover refuses to start.

For each matrix there is a line with the share of its bytes that is left, the most words that eight of its rows need, and
its limit. All 100 are looked at, also if one doesn't fit, and at the end stand those that come closest to a limit.

**With real weights it still says NO.** The mover wants one row of the three gates `compressor.wgate.weight`, and there are
512 of them. Until the mover is repaired, the program names the gates, and goes on with the rest. `only the 3 gates keep the
mover from starting with it` means that all else is good.

It also refuses what the mover refuses: a tensor that is missing or has another type or shape, scales of which only some
are coded, weights of the Engram whose product doesn't fit a float, a wrong checksum, and a pack that has another rank's
name. And it says NO if the experts' scales aren't coded. With these the mover starts, but it ends at the first prompt pass
of 14336 rows or more.

It doesn't look at the Engram's tables, at `tokenizer.json`, or at how much memory is free.

## How it judges as the mover does

The mover's own files `pack.rs`, `weights.rs`, `packed.rs`, `model.rs` and `sha256.rs` are compiled into this program as
they are. `src/pack.rs` here only lets it go on after the gates. `device.rs`, `memory.rs` and `kernels.rs` here stand for the GPU: the pack stays in its file, and of
the three kernels that these files launch, two do their work on the CPU. One counts the inexact products, and the other
unpacks each matrix and compares it.

The list of the matrices and the four limits stand between launches in the mover, so `matrices.rs` has them again. It
names the mover's lines, and doesn't compile if one of them has changed. A test counts the places where the mover packs.

## How it was checked

`tests/try_pack.py` makes packs with holes, whose tensors are nearly all zeros, and changes some of them:
