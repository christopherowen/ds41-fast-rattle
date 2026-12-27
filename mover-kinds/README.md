# The kinds of the memory pages

A Spark has memory pages of 2 MiB of two kinds, and reads those of one kind faster together. Since 0.20, ds41-fast sorts
the pages before it loads the weights (`DS41_PAGE_KINDS=1`, the default). Everything about that which needs no CUDA is
here: how the kinds are found from times, and which page goes where. `mover/src/kinds.rs` makes the calls, and the kernel
`read_sets` in `kernels/core` reads the pages.

| File | From ds41-fast |
| :--- | :--- |
| `rules.rs` | The same functions as the Rattle package `kinds`: who reads a part of the weights, which layers get which kind, which page each place gets, how many pages to take, and whether there is enough memory. From `src/ds41_page_kinds.cu`, `Span::layer` and `src/pack_vmm_loader.cpp`. `kinds_table` answers the questions of `tests/kinds_diff.cpp` with them |
| `sorter.rs` | `PageSorter` of `ds41_page_sort.hpp`: asks for the times of sets of pages, and tells the kinds by them. `sort_table` does so for `tests/sort_diff.cpp` |
| `speed.rs` | `log_speed` of `src/ds41_page_kinds.cu`: how fast random pages of the weights are read, for the log |

There is no `unsafe` here, and no access to the clock or to the GPU: a `Gauge` has both, and in the tests it is made up.

## Who proves what

- **`rules.rs` isn't proved, and `kinds` is.** The mover can't call Rattle code, and to ask the engine in the middle of
  `Load` would take an exchange of its own. So the rules stand here once more, and both have the same comparison with the
  C++. The contracts of `kinds`: each page of the pool is given away exactly once, no other page is, each place gets one if
  there are enough, and the pieces have each place of the weights once and in order.
- **`mover/src/kinds.rs` doesn't rely on that.** A page moves out of the pool when it is given away, so it can't be in two
  places, and a place without a page ends the sorting. A mistake in these rules can cost speed, but can't mix weights up.
- **`sorter.rs` has no proof.** What it says about a page is a guess from times, and no rule tells a right guess from a
  wrong one. A wrong guess costs speed, too.

## How it was checked

- `tests/kinds_diff.cpp` cuts the functions out of ds41-fast and asks the Rattle package and `rules.rs` the same.
- `tests/sort_diff.cpp` gives the C++ `PageSorter` and `sorter.rs` the same made-up memory: two kinds, one, or none, with
  noise, drift, disturbed stretches and launches that fail. Every set that they ask for, all kinds and the whole report have
  to be the same, to the last bit.
- `tests/trace/sorted.py` runs the mover's part with [a stand-in for CUDA](../tests/trace/pages.hpp) that has such memory,
  and lets each kind of call fail. Every byte of the weights is compared in the end.

- `tests/trace/mutants.py mover-kinds OUT` puts the bugs of `tests/mutants/mover-kinds` into this crate, one at a time, and
  the unit tests or one of the two comparisons have to fail.

```sh
sh tests/kinds_parts.sh $DS41 parts
g++ -std=c++20 -O2 -I$DS41/include -Iparts tests/kinds_diff.cpp -o kinds_diff
g++ -std=c++20 -O2 -I$DS41/include tests/sort_diff.cpp -o sort_diff
(cd mover-kinds && cargo test --release && cargo build --release)
./kinds_diff 20000 1 mover-kinds/target/release/kinds_table
./sort_diff 2000 1 mover-kinds/target/release/sort_table
```

## Where it differs from the C++ on purpose

- **There is no switch.** `DS41_PAGE_KINDS` isn't read. What ds41-fast has for one and two Sparks isn't here.
- **A slab without experts gets as many pages as any other.** The C++ then takes 40 GiB at most. A pack for four Sparks
  always has experts, so that shows only with made-up packs.
- **The random sets of `log_speed` are others.** It has a random generator of its own, and the C++ takes `std::mt19937`.
