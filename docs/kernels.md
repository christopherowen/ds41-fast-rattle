# Porting a kernel

The kernels are Rust for cuda-oxide, a crate for each family in `kernels/`. `kernels/<crate>/kernels.txt` lists the
kernels of ds41-fast that belong to it, and what became of each. Paths in it are those of ds41-fast at the commit in
`upstreams.json`.

## What a port is

1. **The same bytes.** `tests/ptx/<crate>.py` runs the C++ kernel's PTX and the Rust one's on the same random inputs, on
   the CPU, and compares every buffer that either writes. Give it each branch that a real launch can reach: a last block
   that isn't full, a row outside the range, an empty input, a null pointer where the C++ allows one.
2. **No races.** The same run follows for each lane what NVIDIA's memory model lets it know of the others, and notes every
   two accesses to a byte that nothing orders, if one of them writes. An asynchronous copy arrives as late as it may. A race in
   the Rust kernel fails the test, and no comment excuses it: `handover='...'` only describes how blocks pass on their work. A
   race in the C++ kernel is a candidate for `docs/ds41-fast-bugs.md`. Mistakes that are easy to make:
   - A shuffle or a vote orders nothing. If all lanes of a warp read a word, and the first then writes to it, there has to be a
     `warp::sync_mask` between, also if a shuffle is there.
   - The block that comes last has to count with `AcqRel`, or it may miss what the others wrote.
   - A word that several blocks may write at the same time is an atomic, also if all write the same.
3. **The same order.** Atomics, acquires, releases and fences are at least as strong as in the C++, and of the same scope. The
   test compares them. `tests/ptx/weaker.py` takes them away one at a time, and says which of them no test would miss. `.sys` is what the CPU and the network card see: use the
   `SystemAtomic…` types for their words. cuda-oxide dropped that scope from updates until `c7da8e0` of our fork.
   A kernel that is launched early waits for the one before (`wait_for_the_kernel_before`) where the C++ does, and touches
   nothing before that which the C++ only touches after. With `verify` it needs a kernel of its own, since Lean takes no
   kernel that waits only sometimes.
4. **Checked accesses.** `launch_contract` states the block and how the buffers' lengths relate, so that the host checks
   every launch, and an index past the end stops the kernel. No launch is `unsafe`.
   It also says how many blocks the kernel needs, or too few of them leave rows as they were, and nothing reports it:
   - A kernel that goes round until all is done (`at += thread::gridDim_x() * 256`), or takes tasks from a counter, does
     with any grid. A comment before its contract says so: `// Any grid: the blocks go round until all is done.` It must
     not ask for a block per some number of rows: ds41-fast limits its launches, so the engine would stop at a long
     prompt. Where ds41-fast's kernel goes round, ours does too.
   - One that writes each element of a slice, from one row of blocks, has `writes_all_elems(slice)`.
   - Any other names the grid in `requires`: `rows <= 2 * grid.x` if a block does two rows. There is no division, so what
     would be rounded up stands as a product on the other side. The sums are done in 64 bits, and one that is larger is
     refused.
   - An optional slice that is empty by mistake stops nothing: the kernel does something else, and nobody reports it. So
     `requires` says when it may be empty. "Empty or as long as `b`" is `a.len() * a.len() == a.len() * b.len()`.
     `tests/ptx/refused.py` tries such lines with wrong launches.
   - If only the launch knows how many blocks are needed, a comment says why: `// No grid in the contract: ...`. If the
     grid has to be a multiple of a number, or has groups that the contract can't count, there is
     `// Multiples of 8 along y: ...` or `// One group along y: ...`.
   - `tests/ptx/rounds.py` lists what each kernel does whose C++ asks for the number of blocks, in `kernels/rounds.txt`.
     It fails for one that has nothing. `tests/ptx/one_block.py` tries each kernel with a single block.
   - `tests/ptx/least.py CRATE` reads all this from the sources, and tries each kernel with the smallest grid that its
     contract takes, and with one block less.
   - `tests/ptx/tested.py` says which kernels have the PTX that their tests passed with, and which have to be tested again.
5. **Proved where Lean can follow.** With `verify`, Lean proves the accesses and the barriers, and the checks go away.
   Try it for a kernel without tensor cores or asynchronous copies. Give up on it when the proof takes over a minute.
6. **As fast.** Keep the block's shape, the tensor-core instructions, the copies and their order. Don't drop an
   asynchronous copy or a prefetch because the test passes without it.

Port what ds41-fast launches: `kernels/launched.txt` says which kernels those are, and `tests/ptx/lists.py CRATE` whether a
crate's list agrees. A template needs only the arguments that some launch has: they are in the PTX, and so is
how many there are. One Rust kernel can stand for several if the difference is an argument that costs nothing. Kernels
that no code launches stay out, and so do those that this model never reaches. Both are listed in
[ds41-fast-bugs.md](ds41-fast-bugs.md#kernels-that-nothing-launches). Those that run by default come first; the switches and
their defaults are in `src/runtime/02_env_flags.cuh`, `docs/tuning.md` and `scripts/cluster_4x_start.sh` of ds41-fast.
`kernels/unlaunched.txt` names each kernel of ours that the mover doesn't launch, and why: most wait for a setting, some are
what ds41-fast falls back to when something is missing. `tests/trace/unlaunched.py MOVER` compares it with the program.

## The crate

A crate in `kernels/` is a library, since the mover links it and calls the launch methods that `cuda_module` makes:

- The kernels start at `src/lib.rs`. Modules and `cuda_module`s are `pub`, and so are the structs that kernels take.
- `lib.rs` ends in a list of the crate's `cuda_module`s, from which `programs!` of `kernels/common` makes `Programs`:

  ```rust
  pub mod linear;

  ds41_common::programs! {
      linear_small = linear::linear_small,
  }
  ```

- A program that checks the kernels may stand beside it in `src/main.rs`. It has no kernels of its own, or the PTX file
  of the crate would be that of the program.
- A kernel that starts before the one in front of it has ended has `#[programmatic_dependent_launch]`. If ds41-fast
  launches one both ways, it is two kernels here, made by one macro. `tests/trace/default_variants.txt` tells which.
- A kernel with `domain = 2` takes `DisjointSlice<T, Grid>`, with `Grid` from `kernels/common`. With `DisjointSlice<T>`
  it compiles, but the host can't launch it. `&mut [T]` is fine, and so is any slice with `domain = 1`. Nothing with
  `domain = 3` can be launched. `tests/trace/launchable.py` finds such kernels.
- `kernels/unlaunched.txt` has the kernels that the mover never launches, and why. After a change of what the mover launches,
  `tests/trace/unlaunched.py MOVER` says what is missing there or is there too much.

`cargo oxide build` in the crate's folder still writes `ds41_<crate>.ptx`, which `tests/ptx` reads.

## Two forms

`kernels/core/src/small.rs` has kernels with proofs:

```rust
#[kernel(launch_context = launch)]
#[launch_bounds(128)]
#[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (experts.len() == packed.len()))]
#[verify(no_oob_idx(experts, packed), disjoint_writes(packed))]
pub fn pack_expert_ids(experts: &[u32], packed: &mut [u16]) {
```

- An output that is `&mut [T]` needs `no_oob_idx` and `disjoint_writes`. `unsafe` isn't allowed in the body, and calls to
  unsafe intrinsics need none.
- Lean follows sums, constants times a variable, and one product of two variables that a `requires` names. Make a row's
  length a constant where it is one.
- A loop that has a barrier in it needs one in every turn, on a path that all lanes take. Give loops a fixed number of
  turns with an `if` inside, and not a start that depends on the thread. Shared memory must be written before the loop
  that reads it.
- Lean models no call that is left after inlining. Put code with branches into a macro.

`kernels/moe/src/linear.rs` has one without: outputs are `DisjointSlice<T>`, written with `put!` from `kernels/common`,
and intrinsics are in `unsafe`. A macro makes a module for each set of template arguments, since `cuda_module` doesn't
see kernels that a macro inside of it makes.

Things that differ from C++:

- Casts of shared memory: declare shared memory in the words that most accesses use, and convert values with
  `cuda_device::convert`, `to_bits` and `from_bits`. `u128` and `Quad` load and store 16 bytes at once.
- A pointer that may be null becomes a slice that may be empty. An enum for a type becomes a kernel for each.
- An instruction that `cuda_device` lacks goes into `ptx_asm!`. Search its `src/generated` first.
- `__float2bfloat16` is `convert::f32_to_bf16_rne`. `fma` contraction: NVIDIA's optimizer fuses `a * b + c` by default, in the
  C++ and in the Rust. It can only do so where it sees both at once, so write `mul_add` where the C++ PTX has `fma`. The first bytes
  that differ are often this.
- Both compilers leave some pairs to `ptxas`, as `mul.f32` and `add.f32` without `.rn`. The test runs them fused as well. Where
  the C++ has `.rn`, use `ptx_asm!` for it. Where it leaves `a * b - c * d` open, `difference!` in `kernels/common` does too.
  `ptxas` can still fuse such a pair in one kernel and not in the other. `tests/ptx/pairs.py CRATE` says for each kernel whether
  it does the same in both. If not, leave the pair open in the Rust as well, so that the test still compares both ways, and
  change the code around it. What helped so far: a product and its sum in the same block, and a product of its own for each sum.
  A product that `ptxas` leaves apart can also be `float::mul_rn_f32`, if the test still passes.
- `convert::bf16_to_f32` shifts the bits. The C++ mostly has `cvt.f32.bf16`, which makes a signalling NaN quiet.
- `powf`, `expf` and the like: compare with what the C++ PTX has, and write the same steps.

## Commands

```sh
cargo oxide build --arch sm_121a                # in kernels/<crate>, with cuda-oxide as Cargo.toml says
tests/ptx/original.sh DS41 FOLDER               # compiles the PTX of ds41-fast into FOLDER, about 8 minutes
CPP=FOLDER RUST=kernels python3 tests/ptx/moe.py [NAME...]
CPP=FOLDER RUST=kernels python3 tests/ptx/pairs.py CRATE [NAME...]   # after the test. Needs ptxas
CPP=FOLDER RUST=kernels python3 tests/ptx/params.py runtime rt_linear_bf16_mma_smallm_kernel
```

A line of the result says how much of both kernels ran, and how many results were noticed when they were spoiled one at a
time. Look at what didn't run with `Pair.missed`, and at `Pair.unnoticed`.

The interpreter does what the PTX manual says, with one difference: `ex2`, `lg2`, `rcp`, `rsqrt`, `sin` and `cos` give
the nearest float, and the GPU's are approximate. Both kernels get the same answer, so a match here is one there if they
use the same instructions. It doesn't model caches or how the GPU orders two accesses to memory; `tests/litmus` does.
