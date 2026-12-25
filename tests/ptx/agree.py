#!/usr/bin/env python3
"""Whether the contracts take each grid that is big enough, and no other: agree.py [CRATE...], beside ptx.py. Without a crate it takes all.

Nothing runs here. Three things that were made apart from each other are compared:

1. The contracts in the sources of the kernels, as `contracts.py` reads them.
2. The formulas in `one_block.py`, which were found by running the kernels with fewer blocks. Where one of the two says that a grid is enough and the
   other that it isn't, one is wrong. This is tried with the arguments of the byte tests, with those in the recordings, and with random ones that keep to
   the rest of the contract, and for each with grids at the edge of both: just enough blocks, one less and one more.
3. The launches in RECORDINGS. A contract that refuses one of them would stop the mover. The kernel and the line of the launch are printed.

It fails if any of this doesn't fit. Then it names the kernels whose contract names the grid and that no recording launches: these contracts were only
read, and never tried against a launch.

RECORDINGS are traces of the mover (`tests/trace/run.sh`, `real.sh` and `four.sh`), as for `one_block.py`. The last full run had, for all four ranks: the
744 phases with `prefill_36100`, those with the real ring, and the prompt of 16,384 tokens through `four.py`, with TRACE_OUT.

CPP and RUST are as for ptx.py. DRAWS is how many random arguments each formula gets. SHIFT=1 takes each contract as if it asked for one block less, and
SHIFT=-1 for one more. Then no formula may agree, which tries this program itself."""
import collections, functools, glob, importlib, os, random, re, sys
import numpy as np
import contracts, one_block, ptx

MISSING = 'missing'; SHIFT = int(os.environ.get('SHIFT', '0')); DRAWS = int(os.environ.get('DRAWS', '300'))
NAME = re.compile(r'\b(?:(grid|block)\.([xyz])|(\w+)\.len ?\(\)|([A-Za-z_]\w*))'); WORDS = dict(true='True', false='False')


class Contract:
    def __init__(self, given, relations, why, steps):
        self.names = [name for name, _ in given]; self.slices = [bool(re.search(r':\s*(& ?(mut )?\[|DisjointSlice)', it)) for _, it in given]
        # The launcher asks for this if a kernel has `writes_all_elems`.
        relations = [re.sub(r'writes_all_elems ?\((\w+)\)', r'\1.len() <= block.x * grid.x', it) for it in relations]
        self.grid = [it for it in relations if 'grid.' in it]; self.rest = [it for it in relations if 'grid.' not in it]


@functools.cache
def code(relation):
    def one(it):
        if it[1]: return f'{it[1]}["{it[2]}"]'
        return f'lengths["{it[3]}"]' if it[3] else WORDS.get(it[4]) or f'numbers["{it[4]}"]'
    return compile(re.sub(r'!(?!=)', ' not ', NAME.sub(one, relation).replace('&&', ' and ').replace('||', ' or ')).strip(), relation, 'eval')


def value(relation, grid, block, lengths, numbers): return eval(code(relation), {'__builtins__': {}}, dict(grid=dict(zip('xyz', grid)), block=dict(zip('xyz', block)), lengths=lengths, numbers=numbers))
def hold(relations, *launch): return all(value(it, *launch) for it in relations)
def takes(contract, grid, *launch): return hold(contract.grid, tuple(n + SHIFT for n in grid), *launch)


def edges(relations, axis, grid, *launch):
    """The numbers of blocks in a dimension around which a relation changes, the others being as in `grid`."""
    for it in relations:
        if f'grid.{"xyz"[axis]}' not in it: continue
        left, right = re.split(r'<=|>=|==|<|>', it); f = [value(f'({left}) - ({right})', grid[:axis] + (n,) + grid[axis + 1:], *launch) for n in (0, 1)]
        if f[0] != f[1]: at = f[0] // (f[0] - f[1]); yield from (n for n in range(at - 1, at + 3) if n > 0)


def grids(rng, sides, there, launch, count=60):
    """Grids at the edges of both sides, and some others."""
    out = {there}; axes = [k for k in range(3) if any(f'grid.{"xyz"[k]}' in it for side in sides for it in side)]
    for _ in range(count):
        grid = tuple(rng.choice((1, 2, 3, n, n + 1, 1 << 20)) if k in axes else n for k, n in enumerate(there))
        for axis in rng.sample(axes, len(axes)):
            near = [n for side in sides for n in edges(side, axis, grid, *launch)]
            if near: grid = grid[:axis] + (rng.choice(near),) + grid[axis + 1:]
        out.add(grid)
    return out


def drawn(rng, rest, block, lengths, numbers):
    """Other arguments, or nothing if they don't keep to the part of the contract that isn't about the grid."""
    def some(old): return rng.choice((old, old, rng.randrange(1, 10), rng.randrange(1, 400), rng.randrange(1, 40000), max(1, old + rng.randrange(-3, 4))))
    lengths = {it: some(n) for it, n in lengths.items()}; numbers = {it: some(n) if isinstance(n, int) and not isinstance(n, bool) else n for it, n in numbers.items()}
    for it in 4 * rest:
        found = re.fullmatch(r'(?:(\w+)\.len ?\(\)|(\w+)) ?(==|>=|<=|<|>) ?(.*)', it)
        if not found or '||' in it or '&&' in it or value(it, (1, 1, 1), block, lengths, numbers): continue
        try: n = int(value(found[4], (1, 1, 1), block, lengths, numbers))
        except ZeroDivisionError: continue
        n = {'==': n, '>=': n + rng.choice((0, 0, 1, 700)), '<=': rng.randrange(max(n, 0) + 1), '<': rng.randrange(max(n, 1)), '>': n + rng.randrange(1, 9)}[found[3]]
        if found[1]: lengths[found[1]] = n
        else: numbers[found[2]] = n
    try: return (lengths, numbers) if hold(rest, (1, 1, 1), block, lengths, numbers) else None
    except ZeroDivisionError: return None


def recorded(every):
    """The different launches in the recordings, {kernel: {(grid, block, lengths, numbers): the first line}}, and how many there are of each kernel."""
    out = collections.defaultdict(dict); count = collections.Counter()
    for kernel, grid, block, args, line in one_block.launches():
        it = every.get(kernel)
        if not it: continue
        if len(args) != len(it.names) + sum(it.slices): raise SystemExit(f'{kernel} has other arguments in the recordings: {line[:300]}')
        lengths, numbers, at = [], [], 0
        for name, is_slice in zip(it.names, it.slices):
            if is_slice: lengths.append((name, int(args[at + 1])))
            else: numbers.append((name, int(args[at]) if re.fullmatch(r'-?\d+', args[at]) else args[at]))
            at += 1 + is_slice
        count[kernel] += 1; out[kernel].setdefault((grid, block, tuple(lengths), tuple(numbers)), line.strip())
    return out, count


def show(relations, grid, block, lengths, numbers):
    used = {(it[3], it[4]) for relation in relations for it in NAME.finditer(relation)}
    return f'grid {grid}, ' + ', '.join([f'{it}.len() = {n}' for it, n in lengths.items() if (it, None) in used] + [f'{it} = {n}' for it, n in numbers.items() if (None, it) in used])


def tried(crate, name, rust, contract, launches, rng):
    """Compares the contract of the kernel that a test launches with the formula of the test. Returns what differs, and says how much was compared."""
    formula = tuple(it for it in one_block.MAY_DIFFER[crate][name] if it != one_block.ROOM); _, make, how = ptx.TESTS[name]; known = []
    for _, buffers, _, ours, *_ in one_block.cases_of(make, how.get('cases', ({},))):
        for call in one_block.meant(name, ours):
            attributes, names = one_block.source(crate, call.name); formula = formula or tuple(one_block.in_source(attributes))
            if [it for it, _ in names] != contract.names: return f'the formula is for other arguments, {[it for it, _ in names]}', ''
            lengths, numbers = one_block.arguments(rust, names, call, buffers)
            known.append((one_block.three(call.grid), one_block.three(call.block), {it: int(n) for it, n in lengths.items()}, {it: int(n) if isinstance(n, (int, np.integer)) else n for it, n in numbers.items()}))
    if not formula: return f'one_block.py finds no relation in the source, and the contract has {", ".join(contract.grid)}', ''
    if not contract.grid: return MISSING, f'the contract says nothing about the grid, and the formula is {", ".join(formula)}'
    known += [(grid, block, dict(lengths), dict(numbers)) for grid, block, lengths, numbers in list(launches)[:400]]; made = []
    for _ in range(200 * DRAWS):
        if len(made) == DRAWS: break
        grid, *old = rng.choice(known); new = drawn(rng, contract.rest, *old)
        if new: made.append((grid, old[0], *new))
    wrong = {}; n = 0
    for there, *launch in known + made:
        for grid in grids(rng, (formula, contract.grid), there, launch):
            n += 1; enough = hold(formula, grid, *launch)
            if enough != takes(contract, grid, *launch): wrong.setdefault('The contract refuses it, and the formula says that it\'s enough' if enough else 'The contract takes it, and the formula says that it\'s too little', show((*formula, *contract.grid), grid, *launch))
    said = f'{len(known)} arguments of tests and launches, {len(made)} random ones, {n} grids'
    return wrong and '\n      '.join([f'formula  {", ".join(formula)}', f'contract {", ".join(contract.grid)}', *(f'{what}: {it}' for what, it in wrong.items())]), said


def main(crates):
    every, of = {}, {}; rng = random.Random(1); bad = n = missing = 0
    for crate in crates:
        for name, it in contracts.whole(crate).items():
            if name in every: raise SystemExit(f'{of[name]} and {crate} both have a kernel {name}')
            every[name] = Contract(*it); of[name] = crate
    seen, count = recorded(every); apart = []
    for crate in crates:
        listed = one_block.MAY_DIFFER.get(crate)
        if not listed: continue
        importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
        for name, relations in listed.items():
            if one_block.OTHER in relations: apart.append(name); continue
            kernel = next(it.name for _, _, _, ours, *_ in one_block.cases_of(ptx.TESTS[name][1], ptx.TESTS[name][2].get('cases', ({},))) for it in one_block.meant(name, ours))
            wrong, said = tried(crate, name, rust, every[kernel], seen[kernel], rng); n += 1; missing += wrong == MISSING; bad += bool(wrong) and wrong != MISSING
            print(f'{"FAIL" if wrong else "ok  "} {name}: {said}' + (f'\n      {wrong}' if wrong and wrong != MISSING else ''), flush=True)
    print(f'{n} formulas of one_block.py compared with the contracts: {missing} of these kernels have none about the grid, and {bad} of the others differ. No formula to compare for: {", ".join(apart) or "none"}')
    named = [it for it in every if every[it].grid]; refused = 0
    for name in named:
        wrong = [line for (grid, block, lengths, numbers), line in seen[name].items() if 0 not in grid and not takes(every[name], grid, block, dict(lengths), dict(numbers))]
        if wrong: refused += 1; print(f'FAIL {of[name]} {name}: the contract refuses {len(wrong)} of {len(seen[name])} different launches, since {", ".join(every[name].grid)}:\n      {wrong[0][:600]}')
    launched = [it for it in named if seen[it]]; unseen = collections.defaultdict(list)
    for it in named:
        if not seen[it]: unseen[of[it]].append(it)
    print(f'{len(named)} of {len(every)} kernels name the grid in their contract. The recordings launch {len(launched)} of these, {sum(count[it] for it in launched)} times, and {refused} have launches that are refused')
    print(f'{sum(map(len, unseen.values()))} contracts were only read, and never tried against a launch:')
    for crate, names in unseen.items(): print(f'  {crate} ({len(names)}): {", ".join(names)}')
    free = [it for it in every if every[it].grid == [] and seen[it]]; print(f'{len(free)} kernels are launched whose contract says nothing about the grid')
    print(f'{"FAIL" if bad or missing or refused else "PASS"}: {bad} formulas differ, {missing} contracts are missing, and {refused} kernels in the recordings are refused'); return bool(bad or missing or refused)


if __name__ == '__main__':
    crates = sys.argv[1:] or sorted(it.split('/')[-2] for it in glob.glob(f'{contracts.HERE}/../../kernels/*/src')); sys.argv = sys.argv[:1]; sys.exit(main(crates))
