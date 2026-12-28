# The first time on one Spark

**Parts 2, 4, 5 and 6 have passed on Sparks** with the kernel `7.0.0-1027-nvidia` and driver 580. Of part 3 only the
cases with long prompts have run there since the last repairs, see [below](#3-do-the-kernels-ring). These steps show on
a single Spark what no computer without its GPU can: whether the driver takes the kernels, whether those that send to
the other Sparks say so, whether a mover starts there, and whether the Engram's rows come right and in time. They need
no weights. The four Sparks come after that, in [running.md](running.md).

The first and the third test ran in an emulated ARM64 computer with the Sparks' kernel (`7.0.0-1019-nvidia-64k`, pages
of 64 KiB, io_uring and a disk with ext4), with stand-ins for the driver and the network cards. The second one ran as in
[the mover's README](../mover/README.md#sends-that-no-run-on-a-gpu-has-shown-yet). Of the last two, everything but the
GPU and real tables ran in the emulated computer too. So new on the Spark are the driver, the GPU, the cards, the disk
and the processor.

## Before

- If others use the Sparks too, this one has to be yours first, by the rules that they have for that.
- Nobody may measure anything there meanwhile. The first test uses the GPU for seconds and little memory, and the second
  one for a minute or so and 3 GB. The third one takes nearly all memory, so the engine that is there now has to be
  stopped for it. The fourth one takes 6 GB and the GPU for a minute or so, and the fifth one only the disk. The last one
  needs real weights, the GPU for itself, and as much memory as the third one.
- Nothing is installed or changed. All files go into `~/ds41-run`, and removing that folder undoes everything.

## 1. The files

| File | From | Size |
| :--- | :--- | ---: |
| `mover`, `bells`, `both_ways`, `sorted` | `tools/mover-arm64.sh`, step `mover`, with `CUDA_OXIDE_EMBED=cubin` | 66 MB each |
| `try_kernels.py`, `try_one.py` | `tests/` | |
| `fake_pack.py` | `tests/trace/` | |
| `rows/` | `tools/mover-arm64.sh`, step `rows` | 23 MB |
| `tables/engram_hash_meta_1214.bin`, `tables/engram_L1_rank0.bin`, `tables/engram_L14_rank0.bin` | ds41-fast's `pack/export_aux_tables_1214.py`, or made up by `tests/trace/engram/tables.sh` | 52 GB, or 430 MB |

The made-up tables need the rows of 256 tokens or more (`tables.sh ROWS TABLES 256`). They are files with holes, and
`tar -S` keeps these. This copies the real ones too, with their checksums:

```sh
cd TABLES && sha256sum engram_hash_meta_1214.bin engram_L1_rank0.bin engram_L14_rank0.bin >SHA256SUMS
tar -S -cf - SHA256SUMS engram_hash_meta_1214.bin engram_L1_rank0.bin engram_L14_rank0.bin | ssh SPARK 'mkdir -p ds41-run/tables && tar -C ds41-run/tables -xf -'
```

On the Spark this reads them back from the disk and compares. An ordinary `sha256sum -c` may read what the copy has left in
memory, and `iflag=direct` doesn't. Nothing may read these tables before all three are right:

```sh
cd ~/ds41-run/tables && while read -r sum file; do
  [ "$(dd if="$file" iflag=direct bs=16M status=none | sha256sum)" = "$sum  -" ] && echo "$file: right" || echo "$file: WRONG"
done <SHA256SUMS
```

Then in `~/ds41-run`:

```sh
sha256sum mover bells                                       # have to be those of the build
uname -r; getconf PAGESIZE                                  # 4096 or 65536
nvidia-smi --query-gpu=driver_version --format=csv,noheader # 580 or newer
ldd ./mover                                                 # libgcc_s, libm, libc, and none "not found"
ldconfig -p | grep -E 'libcuda.so.1|libibverbs.so.1'        # both
ls /usr/local/cuda/lib64/libcublasLt.so.13                  # or in the folder of DS41_CUDA_LIB_DIR
cat /proc/sys/kernel/io_uring_disabled                      # 0
free -g; df -h .                                            # 100 GB of memory available for the third test
ls /sys/class/infiniband                                    # rocep1s0f0 and roceP2p1s0f0 are among them
ulimit -l                                                   # unlimited
```

These only read, and take seconds.

The size of the pages is up to the kernel: `7.0.0-1019-nvidia-64k` has pages of 64 KiB, and `7.0.0-1027-nvidia` has pages of
4 KiB. The emulated computer had the first, and the Sparks that were looked at so far have the second. Nothing in the mover
needs one of the two. Where it asks for memory or reads past the cache in steps of 64 KiB, that fits both.

## 2. Does the driver take the kernels?

```sh
timeout 180 python3 try_kernels.py ./mover
```

It should print `PASS: the driver took all kernels, in N seconds`. The emulated computer took 7 seconds, without a
driver.

| Instead | What it means |
| :--- | :--- |
| `FAIL after ...` with a message about a set of kernels, and lines of the driver before it | The driver refuses machine code of CUDA 13.5. See [running.md](running.md#2-the-programs) about `cuda-compat-13-5` |
| `"libcuda.so.1" is too old: it has no [...]` | The driver lacks these functions, which the mover calls |
| `there is no "libcuda.so.1"` | The driver isn't installed, or its library isn't where the system looks for one |

## 3. Do the kernels ring?

Kernels that send to the other Sparks write their numbers into the memory that the network cards read, and then ring a
bell for the CPU there. If a bell never comes, four Sparks end with an error that may blame another one. If it comes
before the numbers, they compute nonsense. `bells` tries this on one Spark. It launches the kernels as the mover does,
with made-up weights, and a thread of it does what the other three Sparks would. It needs no tables and no cards.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
mkdir -p bells-files && timeout 240 ./bells bells-files; echo "ended with $?"
```

It writes 200 MB of weights into the folder and removes them in the end. It prints a line for each of its cases:

```
loaded in 1.0 s
decode:1: 12 sends, with the right numbers in 12, 0.100 s
decode:3: 12 sends, with the right numbers in 12, 0.100 s
...
draft:16: 14 sends, with the right numbers in 0, 0.100 s
63 of 63 cases are right, with 3300 sends, in 60.0 s
ended with 0
```

That is how it looks. The times and the number of all sends are made up, since all 63 cases haven't run to the end on a
Spark yet. An earlier mover did the cases up to `whole-prompt:639` there on 24 December 2026, all of them right: 4 to 80
ms for each case of `decode`, 11 to 170 ms for `prompt`, and up to 1.2 s for `whole-prompt`. Then `whole-prompt:640`
hung. A mover with the repair for that got `whole-prompt:640` and some longer ones right as each of the four ranks, 4
cases a rank and 6 as rank 0, in 10 to 15 s with 6 to 11 s for loading. Those programs compared only the first sends of a
long prompt. This one compares the experts' bands too, and hasn't run on a Spark yet. `decode:9` is a decode pass of nine
rows, and `prompt:33` a prompt of 33. These run layer 0 four times. `whole-...` runs all layers, and `draft` the
drafter. **It is right if the last line says `63 of 63`, and it ended with 0.** After 180 seconds it ends by itself in
any case.

A case that isn't right says so in its line, and the others still run. All cases but the biggest ones of `whole-...`
have run without a GPU, but some of these only for their bells. So if `decode` and `prompt` are right, and only a
`whole-...` says that numbers are wrong, then the mistake may as well be in `bells`.

| It prints | What it means |
| :--- | :--- |
| ``WRONG: up_early_8 and down_early_8, 4 rows, layer 0: no bell for 2.0 s, neither `ready` nor a wave`` | These kernels ran, or still do, and the CPU saw no bell of theirs |
| ``... no bell for wave 2 of 4 in 2.0 s. `ready` came, and the bells of waves: 0, 1, 3`` | Only this wave's bell is missing |
| `... no bell, and a kernel that waits has given up, with fault 5` | The same, but a kernel noticed it first |
| `... rang too early, or misses numbers` or `... bytes changed after the bell` | The CPU saw the bell before all numbers. That is worse than no bell: four Sparks wouldn't notice |
| `... numbers are wrong at the bell` | All is there, but it isn't what the CPU has computed. If the same numbers are wrong each time, then it isn't about the bell |
| `WRONG: 180 s are over, and ... still` | A kernel hangs, or loading took too long. Try `./bells bells-files decode:1`. If a line `What was wrong first: ...` follows, then that one says why |

`./bells bells-files CASE` runs one case again. Two runs with the same line are worth more than one. Then look for the
kernel's name in [the mover's README](../mover/README.md#sends-that-no-run-on-a-gpu-has-shown-yet).

It runs as rank 0. From 640 rows on, each rank has other rows of a prompt, so run these as the others too, above all as
the last one:

```sh
for rank in 1 2 3; do ./bells bells-files --rank $rank whole-prompt:640 whole-prompt:1000; done
```

There the number of rows has to be a multiple of four, or one more than that for rank 0, two more for rank 1 and three
more for rank 2. With any other number a rank has a row less than another one, and nobody here would know that row.

### What it covers

| Kernels that ring | For | Cases |
| :--- | :--- | :--- |
| `up_early_8` with `down_early_8` | the experts of up to 8 rows | `decode:1` to `decode:8`, `prompt:4`, `prompt:8` |
| `up_early` with `down_early_16` or `down_early_32` | the experts of 9 to 32 rows, and up to 64 in decode passes | `decode:9` to `decode:64`, `prompt:9` to `prompt:32` |
| `begin_waves` with `last_16_waves` or `last_32_waves` | the experts of 33 to 192 rows in prompts, and of 65 to 192 in decode passes | `prompt:33` to `prompt:192`, `decode:65` to `decode:192` |
| `few_8_early`, and `begin_waves` with `many_16_early`, `many_32`, `many_48` or `sent_64` | the attention of decode passes | all of `decode` |
| `project_share`, `project_queries_8_wide_early` to `project_queries_64_wide_early`, `project_queries_32` | the queries and keys of decode passes | all of `decode` |
| `send_floats_512`, `send_floats_1024`, and `stage_floats` with `signal` | all other sums of prompts | all of `prompt` |
| `stage_quarters`, `down` or `down_32_by_64`, with `signal` | the experts of prompts from 640 rows on | `whole-prompt:640`, `whole-prompt:1000`, `whole-prompt:1000/8` |
| `all_last_layers_8_to_ring_early`, `all_last_layers_16_to_ring_early`, `last_layers_16_to_ring`, `last_layers_32_to_ring` | the drafter's experts | `draft:1`, `draft:2`, `draft:4`, `draft:16`: only their bells, and not their numbers |
| `send_bf16_512`, `send_bytes_32`, `send_bytes_256`, `send_bytes_512` | what comes in between and at the end of a pass | `whole-...` and `draft`: only that all of them come |

"All is well" says nothing about these:

- Prompts of more than 1000 rows. From 7168 rows on, a layer works on two batches at a time, and only then `signal_band`
  rings.
- The queries, keys and heads of prompts from 640 rows on, where each rank has its own rows. They are only checked for
  their bells.
- What the other Sparks send. The thread answers with zeros and with this Spark's own numbers, through no network card.
- Ways through the kernels that the mover never takes. `up_early_8` and `down_early_8` could also send in two waves, but
  the mover sends up to eight rows at once. In `project_queries_...` and `sent_64` a block without work could be the
  last one, and then rings from another place in the code. The mover launches exactly as many blocks as have work. So no
  pass gets there, and no case can.
- `project_share` alone. It runs at the same time as `project_queries_8_wide_early`, and the last of the two rings for
  both. Which one that is, is up to the GPU. The cases with up to eight rows run dozens of times, but nothing says who
  rang.
- Whether the numbers are those of the real weights, and how fast anything is.

## 4. Does a mover start?

The pack has zeros for weights. It takes 22 MB on the disk, and 83 GB once it is loaded.

This step opens the network cards, and they need memory that stays where it is. `ulimit -l` says how many KiB a session may
lock, and it has to say `unlimited`. If it says a number, such as 8192, raise it for this shell alone:

```sh
sudo prlimit --memlock=unlimited:unlimited --pid $$; ulimit -l
```

It changes no file. Only this shell and what it starts have the new limit, and it is gone when the shell ends. Another session
has the old one, so run the test in the same shell. The steps before this one don't need it.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python3 fake_pack.py rank0.ds41 0
timeout 1000 python3 try_one.py ./mover tables/engram_hash_meta_1214.bin tables rank0.ds41
```

It should print a line for each step, and `PASS` at the end. On a Spark, with made-up tables, it was:

```
kernel 7.0.0-1027-nvidia, pages of 4096 bytes, 116.8 GiB free
mover: 24576 MiB of memory are for rows of the Engram, and 356 MiB for slabs are still free
load the weights: done, after 14.5 s, 10.0 GiB free
open the cards: done, after 0.1 s, 10.0 GiB free
memory for two slabs: done, after 0.0 s, 9.9 GiB free
a slot that starts at row 128: done, after 0.0 s, 9.9 GiB free
keep a checkpoint: done, after 0.0 s, 9.9 GiB free
restore it: done, after 0.0 s, 9.9 GiB free
forget it: done, after 0.0 s, 9.9 GiB free
take a slab back: done, after 0.0 s, 9.9 GiB free
give it memory again: done, after 0.0 s, 9.9 GiB free
read rows of the Engram: done, 6740 KiB, after 1.1 s, 9.9 GiB free
stop: done, after 0.0 s, 9.9 GiB free
PASS
```

The mover fills what is free with rows of the Engram, up to 24 GiB, and leaves 13 GiB if there is less. The pack was a file
with holes, so its 83 GB didn't come from the disk. A real one takes longer to load, and that hasn't been measured. The test
stops the mover after 15 minutes.

| It fails at | What it means |
| :--- | :--- |
| `load the weights` | The message names the file, the library or the memory that is missing. With `libcublasLt.so.13`: `LD_LIBRARY_PATH` doesn't have its folder. With `O_DIRECT` or `io_uring`: the tables are on a file system or a kernel that lacks it. With a number of CUDA: the lines before it say more |
| `open the cards` | A card has another name (`--cards ONE,TWO`), or no address at this index (`--gid INDEX`, see `show_gids`) |
| `open the cards`: `can't register ... bytes: Cannot allocate memory` | The session may not lock enough memory for the cards: `ulimit -l` has to say `unlimited`, also in the session of SSH that starts the test. Or, with kernel 7.0, `kho=off` is missing in `/proc/cmdline` |
| `memory for two slabs`: `NO MEMORY` | Something else has the memory |
| `read rows of the Engram`: `NOTHING CAME FROM THE DISK` | The tables don't have these rows, such as made-up ones for fewer than 256 tokens, or the disk can't be read |

This shows that the weights' memory, the pages, the cards and the disk work. It says nothing about any number that a
kernel computes. The kernels run here only for what the start computes, and nobody looks at the result.

If the Engram's tables of a rank are already there, the same command with their folder and `RANK` at the end of the line
reads real rows. The pack has to be of the same rank: `python3 fake_pack.py rankN.ds41 N`.

## 5. Are the Engram's rows right on the GPU?

Four processes on this Spark are the four ranks. They fetch rows from made-up tables, and the GPU makes numbers of them,
with ds41-fast's kernel and with ours. The network is a stand-in, and the tables are in memory. They take 5 GB of it. It
needs neither the real tables nor weights.

```sh
mkdir /dev/shm/rows-files
REAL_DISK=1 python3 rows/run.py rows /dev/shm/rows-files gpu 1 4; rm -r /dev/shm/rows-files/*
REAL_DISK=1 python3 rows/run.py rows /dev/shm/rows-files gpu 1 9     # a prompt of 8001 tokens, and tables with a header
rm -r /dev/shm/rows-files
```

With `REAL_DISK=1` the ranks read with the system's `io_uring`.

Each should end with a line like this, and with 0:

```
Checking decode_rows on NVIDIA ...
ds41-fast CPU vs GPU: N of 65536 pairs differ, 0 outside scale 255
Both kernels and the stand-in agree on all 65536 pairs and N fetched rows
1 of 1 scripts bring the rows that ds41-fast gives, N in all
```

The middle line is about [a bug of ds41-fast](ds41-fast-bugs.md#37-the-engrams-cpu-and-gpu-disagree), and no failure.

| Instead | What it means |
| :--- | :--- |
| `script 4: rank 1 has other rows for ...` | The store is wrong, before the GPU has seen anything |
| `script 9: it should end well`, and `it took too long` | An exchange waits 5 s for the other ranks, and one of them came later. Most likely another program had the processors. The lines above say how long each rank `waited ... for a processor`. Look at `uptime`: the load should be near 0 before you start. Then try again. If a rank was late and hadn't waited for a processor, that's another matter |
| `row N, column N, scale N, code N: C++ ..., Rust ..., stand-in ...` | The kernels disagree |
| `CUDA N: ...` | The driver refuses one of the two kernels, or there is no memory |

The one who wrote this test ran it on a GB10. This build of it hasn't run there yet. Without the GPU's part, both scripts
brought the right rows on an x86-64 computer, 308,112 and 703,584. In the emulated computer the first one did too. The
second one took too long there, since its host was busy: the ranks waited 12 to 23 s for a processor.

The tables are in memory, so nothing of them stays on the Spark's disk. In the emulated computer they were also on its
ext4 with a journal, and the rows were right: 692,016 of two scripts. For that an exchange had to be allowed 600 s instead
of 5, since the host was busy.

That was with the emulated processor `neoverse-n2`. The computer had `max` before, and there the same steps broke in three
runs within 12 minutes: once ext4 reported errors, and twice Python or the shell crashed. A fourth run, with more
processors and the disks in the host's memory, went on for 33 minutes without an error. With `neoverse-n2` nothing broke
in 62 minutes of that, nor in 49 minutes of the steps that had broken. So the likely cause is the emulation of `max`,
which has instructions that a Spark lacks, and not this kernel. No Spark has confirmed that yet. So read copied tables
back from the disk as in [step 1](#1-the-files), and go no further if one is wrong.

## 6. Is the disk quick enough for the Engram?

This needs the real tables of one rank, any of them, and nothing else: no GPU, no pack and no other Spark. It reads rows
with the mover's own reader, as many as this rank has in passes of 1 to 8192 tokens, and compares some with an ordinary
read. It only reads.

```sh
rows/try_tables tables/engram_hash_meta_1214.bin tables RANK; echo "ended with $?"
```

It takes 8 seconds. Nothing else should use this disk meanwhile. On a Spark, with the real tables of rank 0, it was:

```
layer 1: engram_L1_rank0.bin has 96001542 of 384006168 rows and no header. 26.2 of its 26.2 GB are on the disk
layer 14: engram_L14_rank0.bin has 96004171 of 384016682 rows and no header. 26.2 of its 26.2 GB are on the disk
Milliseconds for the rows of a pass, seed ...: the middle one, 99 of 100, and the longest
 tokens  passes  own rows                    layer 1                   layer 14
      1     100         6       0.17    0.48    0.51       0.19    0.57    0.71
      4     100        24       0.15    0.77    0.85       0.11    0.84    0.87
      8     100        48       0.20    0.72    0.77       0.15    0.55    0.57
     16     100        96       0.31    0.71    0.89       0.21    0.71    0.73
     64     100       384       0.74    1.14    1.20       0.57    0.99    1.18
    192      50      1152       1.98    2.59    2.75       1.68    2.36    2.52
   1000      20      6000       8.58    9.33    9.38       7.97    8.22    8.37
   8192       5     49152      66.35   66.77   69.71      64.16   64.30   64.38
tables/engram_L1_rank0.bin: 4110 rows are the same in an ordinary read, 0 are empty
tables/engram_L14_rank0.bin: 4110 rows are the same in an ordinary read, 0 are empty
PASS
ended with 0
```

`PASS` is only about the bytes. **What the times have to be:**

- Look at layer 1, and at the line with as many tokens as a pass has: one for each stream, and those that the drafter
  proposes. For one stream that is up to 8.
- The mover asks for these rows as soon as it knows the drafter's tokens. By ds41-fast's notes, that hides about 0.85
  ms, and 12 reads at once took 0.42 ms on its disk. So up to about 1 ms costs nothing. Whatever is longer makes each
  pass longer by the rest.
- The GPU does 13 more layers before it needs the rows of layer 14.
- These tokens are random, and nothing is kept in memory. A real text asks for many rows again that the mover still has.
  So most passes wait less than this says.
- Four Sparks were tried, each with its own rank's tables. For one to eight tokens of layer 1, the middle pass took 0.15 to
  0.47 ms, and the longest of all 1.12 ms. So nearly all of these passes stay below 1 ms.
- The rank with the slowest disk holds up all four. So it is worth a run on each Spark, with that rank's tables.

| It says | What it means |
| :--- | :--- |
| `io_uring` or `O_DIRECT` | The mover would refuse these tables too, for the same reason |
| `the file has N bytes, and its rows need N` | The file is too short |
| `isn't a real table, or not all of it was copied` | Most rows are empty. `tables.sh` makes such files, and an unfinished copy may look like this |
| `other bytes at N` | The reader brings something else than an ordinary read. Nothing may go on before that is explained |
| Times of 10 ms and more for a few tokens | Something else uses the disk, or it is slow. Repeat it before you believe it |

It can't say whether a file belongs to this rank if it has no header. For that, compare its `sha256sum` with
`engram_manifest.json` once.

## 7. Are the packed weights right on the GPU, and quicker?

This needs the real pack of one rank, any of them, and nobody else on the GPU or in memory. For passes of up to 16 rows,
ds41-fast has kernels that read packed weights. It takes the plain ones instead for a matrix in which eight rows have too
many rare exponents, and with the real weights that is so for 15 to 17 matrices of each rank. The mover keeps them packed.
`both_ways` launches both kinds of kernels with the real matrices, and compares every byte of what they make:

```sh
./both_ways rank0.ds41; echo "ended with $?"             # `--rounds 0` leaves out the times
```

- The last line has to be `PASS`. With `FAIL` no engine may start with this pack, since its numbers would be wrong.
- It also says how much shared memory a processor of the GPU has, how many blocks run there at once, and how long both
  ways take. The packed one should be quicker, since it reads less memory. If it isn't, the results are right all the same.
- It only reads the pack.

It has passed with the real packs of all four ranks, each on a Spark of its own: 204 products both ways, and no byte
differs. It took 12 seconds. The packed way was quicker for all matrices but one kind, the `w2` of the shared experts with
a single row, where it took 16.5 us instead of 15.9.

## 8. Are the weights right in sorted memory, and read faster?

This needs the real pack of one rank too, any of them, and nobody else on the GPU or in memory. Before the mover loads the
weights, it [sorts nearly all free memory](running.md#sorted-memory) by the kind of its pages. `sorted` does only that, and
then compares every byte on the GPU with the file. The second line does the same with memory as it comes:

```sh
free -m; ./sorted rank0.ds41; echo "ended with $?"; free -m
./sorted rank0.ds41 --plain; echo "ended with $?"
```

- The last line has to be `PASS` both times. With `FAIL` no engine may start with this mover.
- The first run should say `sorted by the kind of the memory page`. If it says `not sorted by kind`, the reason is beside
  it. That is no mistake if it says that the kinds could not be shown, but it needs an explanation.
- `random pages of one part read together at … GB/s` should be 250 or more in the first run, and about 235 in the second one.
  On a Spark that was started a moment ago the memory can be sorted already, and then both are alike.
- It says how much memory the tables for single pages take (`about … MiB for … handles`), and how long the sorting took.
- `free -m` has to show as much afterwards as before.

**No GPU has done this yet.** What has run is [the same with a stand-in](../tests/trace/sorted.py), which has pages of two
kinds, and lets each kind of call fail.

## Afterwards

`nvidia-smi` shows no process of the mover any more, and `free -g` as much memory as before. Then remove
`~/ds41-run/rank0.ds41` and the made-up tables, so that nobody takes them for real ones. The program can stay for the
next step.
