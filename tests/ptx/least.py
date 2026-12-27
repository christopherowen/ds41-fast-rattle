#!/usr/bin/env python3
"""Whether a contract asks for as many blocks as its kernel needs: least.py CRATE [PART-OF-A-NAME...], beside ptx.py.

For each byte test this looks for the smallest grid that the kernel's `launch_contract` lets through, and launches it with
that one instead of the test's. It has to leave what ds41-fast's kernel does. If the contract doesn't name a direction, one
block has to do in it, and a second one must change nothing. With one block less in a direction that the contract does name, it has to
leave something else in one of the cases, or the contract refuses more than it must. The test's own grid has to be one that the contract takes.

The tests say how many blocks they launch, so without this a contract could be wrong or missing and nobody would see it.
A kernel that goes round until all is done has to do with one block, unless the contract names the direction, and a comment
`// Any grid: ...` before the contract has to say so. After `// No grid in the contract: ...`, with the reason, this leaves the direction
as it is. CPP and RUST are as for ptx.py.

This can't see a contract that refuses what the mover launches. `agree.py` does.

SHIFT=1 takes each contract as if it asked for one block less, and SHIFT=-1 for one more. Both have to be found, in at
least one test of each kernel: that tries this program itself. LOOPS=0 takes the kernels that go round, and only these, as if they did
it once: each has to be found too."""
import importlib, os, re, sys, tempfile
import numpy as np
import ptx
from contracts import kernels

SHIFT = int(os.environ.get('SHIFT', '0')); LOOPS = os.environ.get('LOOPS') != '0'

def three(it): return (tuple(it) + (1, 1))[:3] if hasattr(it, '__len__') else (it, 1, 1)

def values(module, call, names, buffers):
    """The numbers that a contract may name, as the launch gives them: the lengths of slices, and the scalars."""
    params = iter(module.params(call.name)); found = {}; args = list(call.args)
    while len(args) > len(names):  # some tests give a slice as its two numbers: an address or nothing, and a length
        at = next(at for at, it in enumerate(args) if it is None and args[at + 1] == 0 or isinstance(it, ptx.At)); args[at:at + 2] = [(args[at + 1],)]
    for arg, name in zip(args, names, strict=True):
        p = next(params)
        if isinstance(arg, tuple): next(params); found[name] = arg[0]; continue
        if isinstance(arg, ptx.Slice):
            size = p[4] if p[4] > 1 else arg.size; next(params)
            found[name] = (buffers[arg.name].nbytes - arg.offset) // size if arg.length is None else arg.length
        elif isinstance(arg, (int, np.integer)): found[name] = int(arg) & (1 << 8 * p[2]) - 1
    return found

def as_relation(text): return re.sub(r'writes_all_elems\((\w+)\)', r'\1.len() <= BLOCK * grid.x', text)

def holds(relations, known, grid):
    def side(text): return re.sub(r'grid\.([xyz])', lambda it: str(grid['xyz'.index(it[1])] + SHIFT), re.sub(r'(\w+)\.len\(\)', r'\1', text))
    return all(eval(side(it), {'__builtins__': {}}, known) for it in relations)

def least(relations, known, grid, steps):
    """The smallest grid that is allowed, found one direction after the other. `steps` says where only multiples of a number come."""
    grid = list(grid)
    for k, axis in enumerate('xyz'):
        if any(f'grid.{axis}' in it for it in relations):
            step = steps.get(axis, 1)
            if not step: continue  # there may be more groups than the contract knows of
            fits = [n for n in range(step, grid[k] + 1, step) if holds(relations, known, grid[:k] + [n] + grid[k + 1:])]
            if not fits: raise ptx.Wrong(f'no grid up to {tuple(grid)} fits {relations} with {known}')
            grid[k] = fits[0]
    return tuple(grid)

def same(a, b): return a.reshape(-1).view(np.uint8) == b.reshape(-1).view(np.uint8)

def once(path):
    """A module whose kernels go to the next round of so many blocks that it lies behind everything."""
    with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
        file.write(re.sub(r'%nctaid\.[xyz]\b', str(1 << 20), open(path).read())); file.flush(); return ptx.Module(file.name)

def main(crate, *only):
    sys.argv = sys.argv[:1]; importlib.import_module(crate)
    said = {name: (names, [as_relation(it) for it in relations]) for name, (names, relations, *_) in kernels(crate).items()}; why = {name: it[2] for name, it in kernels(crate).items() if it[2]}; rounds = {name for name, it in why.items() if it.startswith('Any grid')}; free = set(why) - rounds; bad = n = 0; few = set(); many = set()
    path = f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'; whole = ptx.Module(path); rust = whole if LOOPS else once(path); cuda = {}; answers = {}; code = {}; found = set()
    def reads(name, what, axis):
        """Whether a kernel asks for its block's number (`ctaid`) in this direction, or for how many there are (`nctaid`). One that goes round asks for both.
        One that only counts the blocks that have ended doesn't need its own number."""
        if name not in code: code[name] = whole.alone(name)
        return re.search(rf'%{what}\.{axis}\b', code[name]) is not None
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
            theirs, ours = ([it] if isinstance(it, ptx.Call) else it for it in (theirs, ours)); smaller, wider, changed = [], [], False; short_names = {it.name.split('<')[0].split('::')[-1] for it in ours}
            if not LOOPS and not short_names & rounds: continue
            for at, it in enumerate(ours):
                short = it.name.split('<')[0].split('::')[-1]; names, relations = said[short]; grid = it.grid = three(it.grid); mine = answers.setdefault(short, {})
                if 0 in grid: continue  # a launch of no blocks, which does nothing
                for a in it.args:
                    if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
                if relations:
                    known = values(rust, it, names, buffers) | dict(BLOCK=np.prod(it.block).item())
                    if not holds(relations, known, grid): wrong.append(f'{sizes}: the contract refuses the grid {grid} of the test'); continue
                    it.steps = {axis: int(known.get(step, step)) for axis, step in kernels(crate)[short][3].items()}
                    if any(step and grid['xyz'.index(axis)] % step for axis, step in it.steps.items()): wrong.append(f'{sizes}: the grid {grid} of the test is no multiple of {it.steps}'); continue
                    try: it.grid = least(relations, known, grid, it.steps)
                    except ptx.Wrong as error: wrong.append(f'{sizes}: {error}'); continue
                for k, axis in enumerate('xyz'):
                    if kernels(crate)[short][3].get(axis) == '0': mine[axis] = 'up to the launch'
                    elif any(f'grid.{axis}' in r for r in relations): smaller.append((at, k)); mine[axis] = 'contract'
                    elif short in free: mine[axis] = 'up to the launch'
                    elif reads(it.name, 'ctaid', axis) and (short in rounds or reads(it.name, 'nctaid', axis)) or short in rounds and k == 0: it.grid, it.only = tuple(1 if i == k else size for i, size in enumerate(it.grid)), None; mine[axis] = 'round'
                    elif not reads(it.name, 'ctaid', axis): mine[axis] = 'one block does it'
                    elif grid[k] > 1: it.grid = tuple(1 if i == k else size for i, size in enumerate(it.grid)); mine[axis] = 'one block does it'
                    else: mine.setdefault(axis, None); wider.append((at, k))
                changed |= it.grid != grid; grids.append(f'{grid[:2]} to {it.grid[:2]}')
            wider = [(at, k) for at, k in wider if answers[ours[at].name.split('<')[0].split('::')[-1]]['xyz'[k]] is None]
            if not smaller and not wider and not changed: continue
            if part not in cuda: cuda[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
            cpp = ptx.corrected(run(cuda[part], theirs, buffers, links), buffers); n += 1
            try: mine = run(rust, ours, buffers, links)
            except ptx.Wrong as error: wrong.append(f'{sizes}: with the fewest blocks, {[call.grid for call in ours]}: {error}'); mine = None
            if not LOOPS:
                if mine is None or any(it not in loose and not np.array_equal(cpp[it], mine[it]) for it in buffers): found |= short_names
                continue
            if mine is None: continue
            by_grid = how.get('by_grid', ())
            if (short_names & rounds or by_grid) and len(ours) == len(theirs) and any(it not in loose and not np.array_equal(cpp[it], mine[it]) for it in buffers):
                # What some kernels leave depends on how many blocks there are: the order of a list, or what a block knows of the others. So this one has
                # to leave what the C++ kernel does with as few, and nothing as it was that the C++ kernel changes with the test's grid.
                grids_of_theirs = [(it.grid, it.only) for it in theirs]
                for a, b in zip(theirs, ours): a.grid, a.only = b.grid, b.only
                few_of_theirs = ptx.corrected(run(cuda[part], theirs, buffers, links), buffers)
                for a, (grid, some) in zip(theirs, grids_of_theirs): a.grid, a.only = grid, some
                for it in buffers:
                    old = np.ascontiguousarray(buffers[it]); done = ~same(cpp[it], old)
                    if it in by_grid or short_names & rounds and (done & same(mine[it], old)).sum() <= done.sum() / 64: cpp[it] = few_of_theirs[it]
            for it in buffers:
                if it not in loose and not np.array_equal(cpp[it], mine[it]):
                    wrong.append(f'{sizes}: with the fewest blocks, {[call.grid for call in ours]}, {it} is {ptx.differ(cpp[it], mine[it], np.ascontiguousarray(buffers[it]))}')
            for at, k in wider:
                # The test has one block here. If a second one changes nothing, the first did it all.
                it = ours[at]; full = it.grid; it.grid = tuple(n + (i == k) for i, n in enumerate(full))
                try:
                    more = run(rust, ours, buffers, links)
                    if all(np.array_equal(more[b], mine[b]) for b in buffers if b not in loose): answers[it.name.split('<')[0].split('::')[-1]]['xyz'[k]] = 'one block does it'
                except ptx.Wrong: pass
                it.grid = full
            for at, k in smaller:
                it = ours[at]; key = it.name, 'xyz'[k]; seen.setdefault(key, None); full = it.grid; step = it.steps.get('xyz'[k], 1); step = step if full[k] > step else 1
                if full[k] < 2 or seen[key]: continue
                it.grid = tuple(n - step * (i == k) for i, n in enumerate(full))
                try: fewer = run(rust, ours, buffers, links); seen[key] = any(not np.array_equal(fewer[b], mine[b]) for b in buffers if b not in loose)
                except ptx.Wrong: seen[key] = True
                it.grid = full
        wrong += [f'one block less along {axis} changes nothing for {name}' for (name, axis), it in seen.items() if it is False]; few |= {f'{name} {axis}' for (name, axis), it in seen.items() if it is None}; many |= {f'{name} {axis}' for (name, axis), it in seen.items() if it}; bad += bool(wrong)
        if wrong or seen: print(f'{"BAD" if wrong else "ok "} {test}: {"; ".join(grids[:4])}', *wrong[:4], sep='\n      ' if wrong else '', flush=True)
    if not LOOPS:
        missed = sorted(name for name in rounds & set(answers) if any(reads(name, 'nctaid', axis) for axis in 'xyz') and name not in found)
        print(f'{n} cases of kernels that go round. ' + (f'Nobody would see it if these did not: {", ".join(missed)}' if missed else 'If one of them did not, a test would see it')); return bool(missed)
    if few - many: print(f'One block is enough in each test, so these factors are only shown not to refuse too much: {", ".join(sorted(few - many))}')
    kinds = {}
    for name, (_, relations) in sorted(said.items()):
        if only and name not in answers: continue
        # Lean proves of `writes_all_elems` that as many blocks as the launcher asks for are enough.
        if name not in answers and all('BLOCK' in it for it in relations) and relations: answers[name] = dict(x='contract')
        if name in free: answers.setdefault(name, dict(x='up to the launch'))
        none = [axis for axis, it in answers.get(name, {'any': None}).items() if it is None]
        if 'round' in answers.get(name, {}).values() and name not in rounds: bad += 1; print(f'BAD {name}: it goes round until all is done, and no comment `// Any grid: ...` before its contract says so')
        if name in rounds and answers.get(name, {}).get('x') != 'contract' and 'round' not in answers.get(name, {'any': None}).values(): bad += 1; print(f'BAD {name}: a comment says that any grid is enough, and no test shows it')
        if none: bad += 1; print(f'BAD {name}: no test shows whether more than one block is needed along {", ".join(none)}')
        kind = next((it for it in ('contract', 'up to the launch', 'round') if it in answers.get(name, {}).values()), 'one block does it'); kinds[kind] = kinds.get(kind, 0) + 1
    print(f'{n} cases, {bad} bad. {", ".join(f"{it}: {count}" for it, count in sorted(kinds.items()))}'); return bad != 0

if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
