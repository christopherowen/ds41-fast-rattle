#!/usr/bin/env python3
"""Whether a contract asks for as many blocks as its kernel needs: least.py CRATE [PART-OF-A-NAME...], beside ptx.py.

For each byte test of a kernel whose `launch_contract` names the grid, this looks for the smallest grid that the contract
lets through, and launches the kernel with that one instead of the test's. It has to leave what ds41-fast's kernel does.
With one block less in a direction that the contract names, it has to leave something else in one of the cases, or the
contract refuses more than it must. The test's own grid has to be one that the contract takes. The tests say how many
blocks they launch, so without this a contract could be wrong and nobody would see it. CPP and RUST are as for ptx.py.

SHIFT=1 takes each contract as if it asked for one block less, and SHIFT=-1 for one more. Both have to be found, in at
least one test of each kernel: that tries this program itself."""
import importlib, os, re, sys
import numpy as np
import ptx
from rounds import kernels

SHIFT = int(os.environ.get('SHIFT', '0'))

def three(it): return (tuple(it) + (1, 1))[:3] if hasattr(it, '__len__') else (it, 1, 1)

def values(module, call, names, buffers):
    """The numbers that a contract may name, as the launch gives them: the lengths of slices, and the scalars."""
    params = iter(module.params(call.name)); found = {}
    for arg, name in zip(call.args, names, strict=True):
        p = next(params)
        if isinstance(arg, ptx.Slice):
            size = p[4] if p[4] > 1 else arg.size; next(params)
            found[name] = (buffers[arg.name].nbytes - arg.offset) // size if arg.length is None else arg.length
        elif isinstance(arg, (int, np.integer)): found[name] = int(arg) & (1 << 8 * p[2]) - 1
    return found

def as_relation(text): return re.sub(r'writes_all_elems\((\w+)\)', r'\1.len() <= BLOCK * grid.x', text)

def holds(relations, known, grid):
    def side(text): return re.sub(r'grid\.([xyz])', lambda it: str(grid['xyz'.index(it[1])] + SHIFT), re.sub(r'(\w+)\.len\(\)', r'\1', text))
    return all(eval(side(it), {'__builtins__': {}}, known) for it in relations)

def least(relations, known, grid):
    """The smallest grid that is allowed, found one direction after the other."""
    grid = list(grid)
    for k, axis in enumerate('xyz'):
        if any(f'grid.{axis}' in it for it in relations):
            fits = [n for n in range(1, grid[k] + 1) if holds(relations, known, grid[:k] + [n] + grid[k + 1:])]
            if not fits: raise ptx.Wrong(f'no grid up to {tuple(grid)} fits {relations} with {known}')
            grid[k] = fits[0]
    return tuple(grid)

def main(crate, *only):
    sys.argv = sys.argv[:1]; importlib.import_module(crate)
    said = {name: (names, [as_relation(it) for it in relations]) for name, (names, relations) in kernels(crate).items()}; bad = n = 0
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); cuda = {}; tried = set()
    def run(module, calls, buffers, links):
        mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links)
        for it in calls:
            for a in it.args:
                if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
            for a, k in it.aligned.items(): module.align(it.name, a, k)
            module.run(it.name, it.grid, it.block, it.args, mine, it.shared, only=it.only, sets=it.sets, jobs=it.jobs)
        return ptx.unlinked(mine, links)
    for test, (part, make, how) in ptx.TESTS.items():
        if only and not any(it in test for it in only): continue
        wrong, seen, grids = [], {}, []
        for sizes in how.get('cases', ({},)):
            buffers, theirs, ours, *rest = make(np.random.default_rng(0), **sizes); loose = rest[0] if rest else (); links = rest[1] if len(rest) > 1 else {}
            theirs, ours = ([it] if isinstance(it, ptx.Call) else it for it in (theirs, ours)); smaller = []
            for at, it in enumerate(ours):
                names, relations = said.get(it.name.split('<')[0].split('::')[-1], ((), ()))
                if not relations: continue
                for a in it.args:
                    if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
                known = values(rust, it, names, buffers) | dict(BLOCK=np.prod(it.block).item()); grid = three(it.grid); tried.add(it.name)
                if 0 in grid: continue  # a launch of no blocks, which does nothing
                if not holds(relations, known, grid): wrong.append(f'{sizes}: the contract refuses the grid {grid} of the test'); continue
                try: it.grid = least(relations, known, grid)
                except ptx.Wrong as error: wrong.append(f'{sizes}: {error}'); continue
                grids.append(f'{grid[:2]} to {it.grid[:2]}')
                smaller += [(at, k) for k, axis in enumerate('xyz') if any(f'grid.{axis}' in r for r in relations)]
            if not smaller: continue
            if part not in cuda: cuda[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
            cpp = run(cuda[part], theirs, buffers, links); mine = run(rust, ours, buffers, links); n += 1
            for it in buffers:
                if it not in loose and not np.array_equal(cpp[it], mine[it]): wrong.append(f'{sizes}: with the least grid {it} is {ptx.differ(cpp[it], mine[it], np.ascontiguousarray(buffers[it]))}')
            for at, k in smaller:
                it = ours[at]; key = it.name, 'xyz'[k]; seen.setdefault(key, False); full = it.grid
                if full[k] < 2 or seen[key]: continue
                it.grid = tuple(n - (i == k) for i, n in enumerate(full))
                try: fewer = run(rust, ours, buffers, links); seen[key] = any(not np.array_equal(fewer[b], mine[b]) for b in buffers if b not in loose)
                except ptx.Wrong: seen[key] = True
                it.grid = full
        if not grids and not wrong: continue
        wrong += [f'one block less along {axis} changes nothing for {name}' for (name, axis), it in seen.items() if not it]; bad += bool(wrong)
        print(f'{"BAD" if wrong else "ok "} {test}: {"; ".join(grids[:4])}', *wrong[:4], sep='\n      ' if wrong else '', flush=True)
    # Of `writes_all_elems` Lean proves that as many blocks as the launcher asks for are enough.
    for name in sorted(set(it for it, (_, relations) in said.items() if any('BLOCK' not in r for r in relations)) - {it.split('<')[0].split('::')[-1] for it in tried}):
        if not only: bad += 1; print(f'BAD {name}: its contract names the grid, and no test launches it')
    print(f'{n} cases, {bad} bad'); return bad != 0

if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
