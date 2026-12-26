#!/usr/bin/env python3
"""Whether a kernel needs each instruction that orders memory, and whether its tests would notice if it were missing:
weaker.py CRATE [PART-OF-A-NAME...], beside ptx.py.

It takes the instructions of our kernels that order memory, one at a time, and runs the kernel's tests with one that does its work
but orders nothing: a relaxed atomic instead of an acquire, a barrier that only makes lanes wait. The detector for races has to say
more then than it does otherwise. If it doesn't, the line is printed. Then either no test has the case for which it is there, or
nothing in this launch needs it, such as the acquire of a flag that says nothing of other data, or it is too much.

Then it takes out all of these together, one after the other. If the detector says more at one of them, then that one does the same as
one before it. The line says so with a `2`, and the kernel needs one of the two.

RUST is as for ptx.py, and CPP is needed only to read the tests. PART=2/12 takes the second twelfth of the tests. KINDS picks the kinds of
instructions by the letters that `px_ordering` gives them. JOBS is how many blocks run at once. With 1, the same is said each time, but
where blocks take tasks from a counter, the first may have done all of them before the others begin."""
import ctypes, importlib, os, sys, time
import numpy as np
import ptx

KINDS, JOBS = os.environ.get('KINDS', 'arbfmsw'), int(os.environ.get('JOBS', 1))

def noted(module, make, sizes, weak=()):
    """What the detector says of our kernels in this case, which they are, and the words with which they tell the CPU or the network card that all is there. `weak`
    has the instructions that order nothing, as (a kernel, a number)."""
    buffers, _, port, *more = make(np.random.default_rng(0), **sizes); links = more[1] if len(more) > 1 else {}; out = set(); bells = set(); names = []
    mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links)
    for it in [port] if isinstance(port, ptx.Call) else port:
        for a in it.args:
            if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
        for a, n in it.aligned.items(): module.align(it.name, a, n)
        if its := [at for kernel, at in weak if kernel == it.name]: ptx.LIB.px_weak((ctypes.c_int * len(its))(*its), len(its))
        ptx.outside(buffers, mine); module.run(it.name, it.grid, it.block, it.args, mine, it.shared, races=True, only=it.only, sets=it.sets, jobs=JOBS)
        out |= {n for n in module.notes.split('\n') if n.startswith(('unordered', 'unsent', 'loose'))}; bells |= {n for n in module.notes.split('\n') if n.startswith('bell ')}; names.append(it.name)
    return out, dict.fromkeys(names), bells

def check(module, name, make, cases=({},), **_):
    """The number of instructions, and those that nothing misses."""
    start = time.time(); reached = []; usual = []
    for sizes in cases:
        for n in noted(module, make, sizes)[1]: module.cover(n, reset=True)
        notes, names, bells = noted(module, make, sizes); usual.append((notes, bells))
        reached.append({(n, i) for n in names for i, (ran, kind) in enumerate(zip(module.cover(n), module.ordering(n))) if ran == '1' and kind in KINDS})
    every = sorted(set().union(*reached))
    def missed(it, weak):
        for sizes, its, (notes, bells) in zip(cases, reached, usual):
            if it not in its: continue
            more, _, left = noted(module, make, sizes, weak)
            if more - notes or bells - left: return True
        return False
    left = [it for it in every if not missed(it, [it])]; out = []
    for it in left:
        double = bool(out) and missed(it, [*out, it]); kernel, at = it
        if not double: out.append(it)
        print(f'   {"2" if double else " "} {kernel} {at} {module.ordering(kernel)[at]}: {module.line(kernel, at)[:140]}')
    print(f'{name}: {len(every) - len(out)} of {len(every)} are missed, {time.time() - start:.1f} s', flush=True); return len(every), out

if __name__ == '__main__':
    crate, *only = sys.argv[1:]; k, n = map(int, os.environ.get('PART', '1/1').split('/')); importlib.import_module(crate); every = 0; left = set()
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    for name, (_, make, how) in list(ptx.TESTS.items())[k - 1::n]:
        if only and not any(it in name for it in only): continue
        some, its = check(rust, name, make, **how); every += some; left |= set(its)
    print(f'{every} instructions, and {len(left)} that nothing misses')
