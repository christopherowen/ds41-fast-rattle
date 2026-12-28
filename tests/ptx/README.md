# Kernels against kernels, on a CPU

This runs the PTX that nvcc makes of a kernel of ds41-fast, and the PTX that cuda-oxide makes of its port, on the same random
inputs. Every byte that either writes has to be the same. It needs no GPU, and doesn't replace one: see the end.

| File | What it is |
| :--- | :--- |
| `interpret.cpp` | The interpreter: PTX as text in, buffers changed. `ptx.py` compiles it when it is first used |
| `ptx.py` | `Module`, `Call`, `Slice`, and `Pair.check`, which does the comparison |
| `inputs.py` | Random numbers in the formats of the model |
| `core.py` and others | The tests of the crate with the same name in `kernels` |
| `trip.py` | Sends floats from rank to rank as codes, with the kernels of two crates, and checks the sums |
| `rules.py` | Tests what `ptx.py` says of kernels that read or write too early, of lanes that disagree on scales, of more than one last block, of arrays in unlucky places, of sums that take halves, of loads with `.nc`, of stores with gaps, and of accesses that nothing orders, and what `named.py` says of a sum |
| `loose.txt` | The reads that need no order, although other blocks write there meanwhile |
| `params.py` | Prints what parameters a kernel has |
| `original.sh` | Compiles ds41-fast's kernels to PTX |
| `between.py` | Says which kernels an update of ds41-fast has changed, from the PTX of both versions |
| `launched.py`, `launched_list.py` | Find the kernels that ds41-fast can launch, from its object files. The result is in `kernels/launched.txt` |
| `lists.py` | Checks the lists in `kernels/*/kernels.txt` against that |
| `fused.py` | Shows whether `ptxas` fuses the sums and products of a kernel |
| `pairs.py` | Says for each kernel of a crate whether `ptxas` fuses the same ones in the C++ and in the Rust |
| `one_block.py` | Runs the tests with a single block: a kernel that goes round has to do all its work with it too |
| `least.py` | Takes the smallest grid that a kernel's contract lets through, which has to be enough, and one block less, which may not be |
| `contracts.py` | Reads in the sources what each contract says of the number of blocks |
| `agree.py` | Compares the contracts with the formulas of `one_block.py`, and with each launch in recordings of the mover |
| `rounds.py` | Lists what each kernel does whose C++ asks for the number of blocks. The result is in `kernels/rounds.txt` |
| `refused.py` | Shows that contracts refuse launches with which a kernel would quietly compute something else |
| `weaker.py` | Takes the instructions of a kernel that order memory away, one at a time, and prints those that its tests don't miss |
| `tested.py` | Says which kernels have the PTX that all this passed with. Its list is in `kernels/tested.txt` |
| `named.py` | Says for each `fma` of a kernel whether the other side has it too, for the same three numbers |
| `widths.py` | Finds the shared and local arrays that are declared for less than a kernel reads or writes at once |
| `starts.py` | The same for the addresses that the mover gives to a kernel, from recordings of `tests/trace` |
| `unaligned.py` | Puts each such array at a place that is too narrow, and expects the test of its kernel to stop there |
| `boxes.py` | Reads finished programs: whether the boxes of tensor maps go to a multiple of 1024 in shared memory. `uncub.py` takes the machine code out of a program |
| `prefill_maps.py` | Checks the generated TP2 W1/W3 entries for 128-byte system-scope tensor-map acquisitions. The CPU interpreter ignores proxy fences. |
| `descriptors.py` | Reads finished programs too: whether each access to memory reads a descriptor that its kernel has written. `ptxas` 13.0 once named registers that nobody had filled, and the GPU stops there |
| `record.py` | Writes down the launches of the tests of a crate, with their buffers |
| `card.py` | Does those launches on a Spark's GPU, with the machine code of `libds41_fast.so` and of the mover |
| `calls.py` | Fails if a kernel calls a function, which makes it slow. `kernels/calls.txt` has the reasons where that's right |
| `stack.py` | Lists the kernels that keep something in local memory, such as registers that didn't fit |

```sh
tests/ptx/original.sh ../ds41-fast /tmp/original                         # nvcc of CUDA 13.5, about 8 minutes
for crate in kernels/*/; do (cd $crate && cargo oxide build --arch sm_121a); done
CPP=/tmp/original RUST=kernels python3 tests/ptx/core.py [PART-OF-A-NAME...]
CPP=/tmp/original RUST=kernels python3 tests/ptx/pairs.py core [PART-OF-A-NAME...]   # needs ptxas and nvdisasm
CPP=/tmp/original RUST=kernels python3 tests/ptx/least.py core [PART-OF-A-NAME...]
CPP=/tmp/original RUST=kernels RECORDINGS='FILE...' python3 tests/ptx/agree.py       # see `tests/trace/run.sh` for the recordings
CPP=/tmp/original RUST=kernels python3 tests/ptx/rounds.py core streams prefill      # --write makes the list anew
CPP=/tmp/original RUST=kernels python3 tests/ptx/refused.py [KERNEL...]                # RECORDINGS='FILE...' adds those of the mover
CPP=/tmp/original RUST=kernels python3 tests/ptx/unaligned.py core [PART-OF-A-NAME...]
CPP=/tmp/original RUST=kernels python3 tests/ptx/weaker.py core [PART-OF-A-NAME...]    # hours for all. PART=2/12 does a part
python3 tests/ptx/widths.py kernels/*/ds41_*.ptx                                      # a run of all tests of a crate does it too
python3 tests/ptx/boxes.py MOVER [BELLS...]                                          # finished programs. Needs nvdisasm, takes minutes
python3 tests/ptx/prefill_maps.py kernels/prefill/ds41_prefill.ptx                  # generated PTX, no device needed
python3 tests/ptx/descriptors.py MOVER [BELLS...]                                    # the same
RUST=kernels python3 tests/ptx/tested.py                                             # which kernels have to be tested again
CPP=/tmp/original RUST=kernels python3 tests/ptx/named.py core [PART-OF-A-NAME...]
RUST=kernels python3 tests/ptx/calls.py                                              # which kernels call a function
RUST=kernels python3 tests/ptx/stack.py                                              # which keep something in local memory. Needs ptxas
```

**A test chooses how many blocks it launches, and the mover chooses for itself.** A test that gives ours enough of them says
nothing about a launch with fewer. That hid four kernels that did their work only once, where ds41-fast's go round. So there are
two more questions, and each kernel needs an answer to one: `one_block.py` shows that a kernel goes round, and `least.py` that
its contract refuses every grid that is too small. `least.py` takes the conditions from the sources of the kernels, and
`SHIFT=1`, `SHIFT=-1` and `LOOPS=0` try whether it finds a contract that is off by one block, and a kernel that no longer goes round.

A contract that asks for too much is worse than one that asks for too little: the mover stops in the middle of a request. No byte
test can see that, because it doesn't know the mover's launches. So `agree.py` takes recordings of the mover with all their launches,
and no contract may refuse one. **After a change to a contract, run `least.py` for its crate, and `agree.py`.** At the end it lists
the contracts that no launch has tried.

**A kernel whose PTX is the same needn't be tested again.** `kernels/tested.txt` has a checksum of each kernel's PTX for that, and
`tested.py` compares it with a build, also with the mover's own. The numbers of registers don't count, since libNVVM can give them
out differently for the same kernel. When the tests of a kernel have passed, `tested.py --write COMMIT CRATE KERNEL` puts its new
checksum in. After a change to the tests or the interpreter, run them for all kernels.

What a test does, for each of its cases:

- It runs both kernels twice with different inputs. In the second run the blocks and warps go in the opposite order, so a kernel
  whose result depends on that shows it.
- The first run follows NVIDIA's memory model. For each lane it keeps what that lane knows of the others: up to which
  instruction of theirs everything has happened before its own next one. It learns that at a barrier of the block or the warp, from
  an acquire that reads what a release wrote, and from fences around relaxed accesses, each only as far as its scope goes. Two
  accesses to a byte, one of them a write, need such an order, unless both are atomic. If nothing orders them, that fails for ours, and
  for the C++ it is printed. Lanes of one warp count too: **a shuffle or a vote orders nothing**, though both make lanes wait.
- The same run looks at each flag for the CPU or the network card. If a byte that the kernel wrote before isn't ordered before the
  flag, the card may send the old one. That fails if it isn't so in the C++ as well.
  `later=(...)` names the buffers that the flag says nothing about.
- It also fails if the C++ tells the CPU or the card with some word that all before it is there, and ours writes that word without
  such an order. The bytes are the same then, and nothing else would show it.
- It fails if ours reads, with nothing that orders it, what another block may write as an atomic meanwhile. That is no race, but
  the block may get the old number. If the number is all that it wants, that's fine: `loose.txt` lists these, each with its reason.
  With `LOOSE=1` a test prints them, and those of the C++.
- Some kernels append to a list, and which entry comes first is up to the GPU. `lists=(...)` names the count, and the buffers that have
  a part of each entry. The new entries are sorted on both sides before they are compared. The parts of an entry stay together, and
  what isn't an entry has to be the same at the same place. Lists that aren't named have to have the same order.
- The same run looks for loads with `.nc` from a place that the launch also writes to. NVIDIA's memory model leaves these loads
  out, so nothing makes them see the new value, no barrier and no flag either. In ours that fails, and in the C++ it is printed.
  The compiler chooses these loads, so this has to be looked at again when it changes. A kernel that starts before the one before it
  has ended may also read with `.nc` what that one wrote. No test here sees two kernels at once.
- `handover='...'` says in words how the blocks hand over their results: mostly the last one counts the others and goes on alone.
  That excuses nothing. It fails if blocks of the Rust kernel write over each other's results in a buffer where those of the C++ don't. A kernel
  that counted to 3 instead of 120 went on 40 times, and only its last time had it all. `rules.py` tests this too.
  Where the C++ of a test has other buffers, `over=(...)` names those in which our blocks do so in turn.
  If blocks take turns, one may have done it all by chance, and then nobody came after it. So the test looks up to eight more times.
- Registers, shared memory and local memory hold random numbers at the start, other ones in each run, since nothing says what a
  GPU leaves there. A kernel that reads one before it writes to it gives other bytes then.
- It fails if the C++ asks more of the order of memory than the Rust: an atomic operation, an acquire, a release, a fence, or a
  load or store that isn't plain, at a wider scope. The bytes would be the same here either way. `order='...'` says why it's fine.
- `ptxas` may make one instruction of a multiply and the sum that uses it when neither names a rounding mode (`mul.f32`, not
  `mul.rn.f32`), which changes the last bit. If either kernel has such a pair, both run again with the pairs fused, with the
  first and with the second product of a sum, and have to agree there too. If they don't, `fused.py` shows what `ptxas` makes of
  the C++. If it fuses the pair, the port has to (`mul_add`). If not, `fused='...'` says so, with the counts and the version.
  This doesn't show that `ptxas` does the same with both. `pairs.py` does, see below.
- A kernel can be launched while the one before still runs, and then waits for it (`griddepcontrol.wait`). It fails if the C++
  waits and the Rust doesn't, or if the Rust reads or writes a buffer before that and the C++ only after. It also fails if only
  one of them lets the next kernel start early. `early='...'` says why it's fine. A buffer that no launch writes, like the
  weights, may be read at any time: the test marks it with `fixed(...)`, and fails if a kernel writes to it. `rules.py` tests
  all this with small kernels.
- A matrix product with scales takes one for each row and column, and several lanes hold the same one. If they don't hold the
  same bytes, nobody here knows which lane a GPU reads. The first run takes the scales from the first lane that has them. If the
  lanes disagree in a byte that counts, on either side, both kernels run again with the scales of each other lane, and have to
  agree each time. The line `lanes disagree on the scales of B` says in which of the two that was. `rules.py` tests this too.
- Each test of `moe.py` has one more case, whose inputs also have infinities, NaNs, floats without a leading bit, and the
  first and last codes and scales (`STRANGE` in `inputs.py`). `moe.py strange` runs all cases with such
  inputs.
- The ring's flags and data are there from the start, since no card runs. But the test says which bytes the card or the CPU wrote, or
  read, before it raised which flag (`Ring.handed` in `ring.py`). A lane that touches such bytes must have taken the flag over at system scope, or
  know of it from a lane that did. If a launch only looks at a flag, one of its lanes has to take it over, for the kernels after it.
- An asynchronous copy arrives as late as it may: at the wait for it. Until then its bytes are spoiled.
- Memory outside of the buffers can't be read or written, and an access has to be aligned.
- The shared and local arrays of the Rust kernel lie at the least lucky place that their alignment allows: one that is declared
  for 4 bytes starts at 4 more than a multiple of 8. `ptxas` puts them where it likes, so a kernel that only works at a lucky
  place may stop with the next compiler. Those of the C++ lie one after the other, each at the next multiple of its
  alignment, much as `ptxas` has them. Some of its kernels need that ([number 25](../../docs/ds41-fast-bugs.md#25-shared-arrays-may-be-misaligned)).
- Then it spoils results of the Rust kernel's instructions, one at a time, and counts how many of them change the outcome. If few
  do, the inputs are too tame.
- It says how much of either kernel ran.
- A run of all tests fails if the crate's list calls a kernel ported that no test compared, or if ds41-fast launches it with
  other template arguments by default (`tests/trace/default_variants.txt`) and no test compared those.

What it can't show: how fast a kernel is; what the GPU's `ex2`, `lg2`, `rcp`, `rsqrt`, `sin` and `cos` give, since here they give
the nearest float (both kernels get the same from them); what a GPU makes of two accesses that
nothing orders. `tests/litmus` tries small hand-overs in every order that the model allows, and here each kernel runs in one or two; and whether `ptxas` treats a pair that it may fuse the same way in both, for which `pairs.py` is there.

## Too few blocks

ds41-fast limits the blocks of many launches, and those kernels go round: a block does the work that has its number, and then that
of the block after the last. A port that does its work only once leaves the rest as it was. All other bytes are right then, and
the traces are equal. So `one_block.py CRATE` runs each test again with a single block in the first dimension, and then with a
single one in the second, for both kernels. For ours there are three ways to pass:

- **It does all its work so.** Then it goes round, or one block was enough.
- **It has a relation in `MAY_DIFFER`**, such as `rows <= 2 * grid.x`, without which it may not be launched. The test tries that
  too. With the fewest blocks that the relation allows, all the work has to be done, and with one block less it may not be. If
  there are recordings (`RECORDINGS`), each launch in them has to keep to it. A relation that isn't needed any more fails.
- **It leaves out just what the C++ leaves out**, or, where `MAY_DIFFER` says `OTHER`, some other work in the same cases. The
  test calls both OPEN and prints the names.

**OPEN is work that's left, and no reason.** In all nine crates it's 932 of 1,282 tests, with 873 kernels. The recordings of the
mover launch 256 of these. Another 68 kernels have a relation, which waits until it can stand in `requires`. Nothing refuses a
launch of an OPEN kernel with too few blocks, and nothing here would notice one. The number of blocks is chosen by our own code in
the mover. If that is wrong somewhere, only the comparison of the launches shows it, and only for the sizes that are recorded. So
each of these kernels needs a contract that names the grid, first those that the mover launches.

`agree.py` compares the relations with the contracts, and the contracts with recorded launches. A contract that is
too strict would stop the mover in the middle of a prompt. `agree.py` needs `contracts.py`, which is still on `mover-contracts`.

What `one_block.py` can't tell: 104 tests have no case with more than one block's work, and pass without showing anything. It
prints their names. 45 of them are in `ring`, where most kernels ring or wait for a bell and only ever get one block. The others
need a bigger case, or a reason. 38 tests don't end with one block, since their blocks wait for each other, and neither does the
C++. 11 stop by themselves.

One test fails for now: `project_8_in_40_by_terms` in `streams` counts its blocks in one dimension only, and waits for too few if
the second one has more than one. The change is on `mover-contracts`, whose kernels aren't merged here yet. Seven tests of `moe`
failed until 2026-12-24, because these kernels counted their finished blocks in another word of `Waves` than the C++.

## What a kernel touches

A test compares the bytes that are left at the end. A counter that goes up and is then set back to 0 leaves nothing, so a kernel
may count in a word that belongs to another one, and pass. `touched.py CRATE` looks at the launches themselves. For each byte of
each buffer it notes whether a kernel counts there (an atomic), writes there, or looks there (a read with an order), and both sides
have to do that in the same places. Plain reads don't matter: a read of a wrong place gives wrong results.

Which block takes a task is chance in some kernels. If a case differs, both sides run six more times in other orders, and only what
is different in all runs together counts. What may differ stands in `MAY_DIFFER` with its reason, and an entry that nothing needs
any more fails.

`ring.py` also fills the words of `Waves` that a kernel has no business with (`counters`). So a kernel that counts in one of them
never gets to its number, and the usual test fails.

With `MOVER=mover/src` the tests of kernels that the mover launches come first, and a line says how they went.

## Pairs that ptxas may fuse

`pairs.py` runs the same tests, but with each sum fused or not as `ptxas` has it. It compiles each kernel alone with line numbers,
which don't change the code, and reads in the machine code whether the line of a sum became an `FADD` or an `FFMA`. While both
kernels run, it notes every sum of a product where fusing changes the result, and looks for the sum of the same numbers in the
other kernel. A kernel is

- `explicit` if neither side has a product without a rounding mode that goes into such a sum. Nothing is left to `ptxas` then, and
  the test of `ptx.py` says it all. It isn't compiled or run.
- `exact` if all these products are exact, so that fusing them changes nothing. A product is if one factor is a power of two, or
  if both together have no more bits than the type (24 or 53). The tool knows the bits of constants and of converted values: an
  `f64` that was an `f32` has 24. The same goes for a sum of a product with a constant zero or infinity. It doesn't look at
  products too small to be normal numbers, or too large.
- `same` if the other kernel has sums of the same numbers for each of them, always with the same result, and the outputs agree.
- `DIFFERS` if the results of such a sum aren't the same, or the outputs aren't. It names the lines of the PTX on both sides.
- `can't tell` if no test runs a sum, if fusing it never matters with the numbers of the tests, if the other kernel has no sum of
  the same numbers, or if the machine code doesn't show what became of it. It says which. Give the test more numbers first.
- `settled` if that is so, and the test says in `pairs='...'` why it doesn't matter.

`ptxas` may compute once what stands in several places. Such a sum has no instruction, and counts as the sum of the same registers
that has one.

It holds for the version of `ptxas` that it prints, and a change of the code around a pair can change what `ptxas` does with it.

## Sums that say `fma`

`a * s + b * c` can be fused with either product: the other one is rounded before the sum, and the last bit depends on which. In
a source of ds41-fast nvcc chooses, and writes `fma` for it, so nothing is left to `ptxas`, and `pairs.py` calls it `explicit`.
The Rust names its choice itself, and that has to be nvcc's. The bytes rarely show it: a kernel that turns a pair and rounds it to
bf16 and then to four bits gave another byte once in some two million values, and then another token. `pack_entries`,
`write_eight_entries` and both `norm_projections` had it wrong until somebody looked for a single wrong digest.

So `named.py` looks at the sums themselves, in one run of each case of the same tests, and in up to 16 where an `fma` has fewer
than 20 results. Each `fma` whose result depends on what is
fused needs a partner on the other side: one with the same three numbers. A kernel is

- `same` if all of them have one.
- `more` if some results are alone, but no `fma` always is. One side did more than the other then: the way for large angles that
  it didn't need, or a page whose bound says that it can't win.
- `DIFFERS` if more than nine in ten results of an `fma` are alone, on either side.
- `settled` if that is so, and the test says in `named='...'` why it's right.

Memory of a block that nobody has written is zero in these runs. It's random otherwise, and rows that don't exist would have sums.
It prints which nvcc made the C++ side, since another one may choose otherwise. What's in this repository is for 13.5.79. Before
the port is compared with a ds41-fast that another nvcc built, `original.sh` and `named.py` have to run with that one.

`close_pair` in `inputs.py` makes numbers for which the bytes show it as well. The tests of the four kernels above have such a case.

## The same launches on a GPU

```sh
CPP=/tmp/original RUST=kernels python3 tests/ptx/record.py /tmp/prefill prefill      # anywhere, writes prefill.json and prefill.bin
tests/ptx/card.py libds41_fast.so mover /tmp/prefill --only pack_entries             # on a Spark whose GPU has nothing else to do
```

`card.py` shows what the interpreter can't: what a real GPU makes of both. It compares the buffers after each launch, and the 256
bytes behind each one, which have to stay as they are. If a kernel differs from itself in a second run, it says that instead.
Tests with tensor maps are left out so far, since theirs are made for the interpreter, and it says how many. So `ring`, `head` and
much of `moe` need the engine's digests (`tests/digests`). A difference isn't always a fault: some buffers hold what only one side
writes, and `ptx.py` knows from the test which bytes don't count, while this doesn't. A kernel may also throw lines out of the cache
that nobody reads again (`discard`), and then they hold what was in memory before, or not. [Four Sparks](../../README.md#the-kernels-on-a-gpu)
says what came of it.

A kernel that the GPU stops ends `card.py`, with its name. Take it out with `--without`, and go on.

Seven kernels of `prefill` should be the first: `shared_gate`, `narrow_f32`, `narrow_bf16`, `narrow_chance`, `dense_f32`,
`dense_bf16` and `dense_codes`. With NVIDIA's optimizer they have 15 copies like `LDGSTS.E.BYPASS.128 [R13+UR10], desc[UR11]`.
ds41-fast avoids this form, because `ptxas` 13.0 named a register there that nobody had filled, and the GPU stopped. The one of
CUDA 13.5 names the right register, as `descriptors.py` shows for all 15. With it, copies of 8 bytes in this form have given
the right bytes on a GB10. Copies of 16 bytes haven't run yet.
