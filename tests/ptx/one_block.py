"""Whether kernels go round when they have fewer blocks than work: one_block.py CRATE [NAME...], beside ptx.py.
Runs each comparison of the crate with ds41-fast again, with a single block in the grid's first dimension. A kernel that does its
work only once then leaves something out that the C++ does. The second question is whether the test would notice: block 0 of
a grid that says it has 100,000 blocks does only the first round, and must leave another result."""
import importlib, os, sys
import numpy as np
import ptx
MANY = 100_000
crate, only = sys.argv[1], sys.argv[2:]
importlib.import_module(crate)
rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); cpp = {}
def three(it): return (tuple(it) if hasattr(it, '__len__') else (it,)) + (1, 1)[:3 - (len(it) if hasattr(it, '__len__') else 1)]
def run(module, calls, buffers, links, first):
    mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links)
    for it in calls:
        for a in it.args:
            if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
        for a, n in it.aligned.items(): module.align(it.name, a, n)
        x, y, z = three(it.grid); grid = (first, y, z)
        blocks = [k * first for k in range(y * z)] if first == MANY else None
        module.run(it.name, grid, it.block, it.args, mine, it.shared, only=blocks, sets=it.sets, jobs=it.jobs)
    return ptx.unlinked(mine, links)
bad = n = 0
for name, (part, make, how) in ptx.TESTS.items():
    if only and not any(it in name for it in only): continue
    if part not in cpp: cpp[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
    n += 1; wrong = None; round_ = [0, 0]; wide = 1; errors = set()
    for sizes in how.get('cases', ({},)):
        buffers, theirs, ours, *rest = make(np.random.default_rng(0), **sizes); loose = rest[0] if rest else (); links = rest[1] if len(rest) > 1 else {}
        theirs, ours = ([it] if isinstance(it, ptx.Call) else it for it in (theirs, ours)); wide = max(wide, *(three(it.grid)[0] for it in ours))
        try: a, b = run(cpp[part], theirs, buffers, links, 1), run(rust, ours, buffers, links, 1)
        except ptx.Wrong as e: errors.add(str(e)[:150]); continue
        for it in buffers:
            if it not in loose and not np.array_equal(a[it], b[it]): wrong = wrong or f'case {sizes}: {it}: {ptx.differ(a[it], b[it], np.ascontiguousarray(buffers[it]))}'
        for k, (module, calls, full) in enumerate(((cpp[part], theirs, a), (rust, ours, b))):
            try: once = run(module, calls, buffers, links, MANY)
            except ptx.Wrong as e: errors.add('once: ' + str(e)[:150]); continue
            round_[k] += any(not np.array_equal(full[it], once[it]) for it in buffers if it not in loose)
    bad += bool(wrong)
    print(f'{"DIFFER" if wrong else "same  "} {name}: up to {wide} blocks in the tests, C++ goes round in {round_[0]} cases, Rust in {round_[1]}, of {len(how.get("cases", ({},)))}; C++ {", ".join(sorted({it.name for it in theirs}))}', wrong or '', '; '.join(sorted(errors)), flush=True)
print(f'{bad} of {n} differ')
