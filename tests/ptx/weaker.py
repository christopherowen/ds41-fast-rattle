#!/usr/bin/env python3
"""Whether a kernel needs each instruction that orders memory, and whether its tests would notice if it were missing:
weaker.py CRATE [PART-OF-A-NAME...], beside ptx.py.

It takes the instructions of our kernels that order memory, one at a time, and runs the kernel's tests with one that does its work
but orders nothing: a relaxed atomic instead of an acquire, a barrier that only makes lanes wait. The detector for races has to say
more then than it does otherwise. If it doesn't, the line is printed. Then either no test has the case for which it is there, or
nothing in this launch needs it, such as an acquire of what an earlier kernel or the CPU wrote, or it is too much.

RUST is as for ptx.py, and CPP is needed only to read the tests. PART=2/12 takes the second twelfth of the tests. KINDS picks the kinds of
instructions by the letters that `px_ordering` gives them."""
import importlib, os, sys, time
import numpy as np
import ptx

KINDS = os.environ.get('KINDS', 'arbfmsw')

def noted(module, make, sizes, weak=None):
    """What the detector says of our kernels in this case, and which they are. `weak` is (a kernel, an instruction)."""
    buffers, _, port, *more = make(np.random.default_rng(0), **sizes); links = more[1] if len(more) > 1 else {}; out = set(); names = []
    mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links)
    for it in [port] if isinstance(port, ptx.Call) else port:
        for a in it.args:
            if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
        for a, n in it.aligned.items(): module.align(it.name, a, n)
        if weak and weak[0] == it.name: ptx.LIB.px_weak(weak[1])
        module.run(it.name, it.grid, it.block, it.args, mine, it.shared, races=True, only=it.only, sets=it.sets, jobs=1)
        out |= {n for n in module.notes.split('\n') if n.startswith(('unordered', 'unsent'))}; names.append(it.name)
    return out, dict.fromkeys(names)

def check(module, name, make, cases=({},), **_):
    """The number of instructions, and those that nothing misses."""
    start = time.time(); reached = []; usual = []
    for sizes in cases:
        for n in noted(module, make, sizes)[1]: module.cover(n, reset=True)
        notes, names = noted(module, make, sizes); usual.append(notes)
        reached.append({(n, i) for n in names for i, (ran, kind) in enumerate(zip(module.cover(n), module.ordering(n))) if ran == '1' and kind in KINDS})
    every = sorted(set().union(*reached))
    left = [it for it in every if not any(it in its and noted(module, make, sizes, it)[0] - notes for sizes, its, notes in zip(cases, reached, usual))]
    for kernel, at in left: print(f'     {kernel} {at} {module.ordering(kernel)[at]}: {module.line(kernel, at)[:140]}')
    print(f'{name}: {len(every) - len(left)} of {len(every)} are missed, {time.time() - start:.1f} s', flush=True); return len(every), left

if __name__ == '__main__':
    crate, *only = sys.argv[1:]; k, n = map(int, os.environ.get('PART', '1/1').split('/')); importlib.import_module(crate); every = 0; left = set()
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    for name, (_, make, how) in list(ptx.TESTS.items())[k - 1::n]:
        if only and not any(it in name for it in only): continue
        some, its = check(rust, name, make, **how); every += some; left |= set(its)
    print(f'{every} instructions, and {len(left)} that nothing misses')
