#!/usr/bin/env python3
"""touched.py CRATE [NAME...]: whether each kernel counts, writes and looks in the same bytes as the C++ one. CPP and RUST are as for `one_block.py`.
With MOVER=mover/src, the tests of the kernels that the mover launches come first, and a line says how they went.

The other tests compare what is left at the end. They don't see a word that a kernel changes and puts back, such as a counter of finished blocks that the
last block sets to 0. If ours counts in another word than the C++, then a kernel that runs beside it can count in the same one. So this notes for each byte of
each buffer what is done with it, on both sides:

- `counts`: an atomic operation.
- `writes`: a write of any kind.
- `looks`: a read with an order, or a volatile one, where the other side doesn't read at all. A kernel waits so for a bell or for another block.

A difference needs an entry in `MAY_DIFFER` that says why it does no harm. An entry that isn't needed any more fails."""
import collections, fnmatch, glob, importlib, os, re, sys
import numpy as np
import ptx
from one_block import cases_of

WAYS = dict(counts=(2, 2), writes=(7, 7), looks=(8, 26))  # The bits that one side has to have, and those of which the other one must have none.

TURNS = 6
RING = 'control', 'state', 'waves'

AGAIN = "the C++ writes the 0 again that it has read there before it waited. Ours writes there only if something went wrong. No other kernel writes this word meanwhile"
# Crate: {(test, buffer, way, case): the reason}. Each may have a `*`, and `case` may be missing.
MAY_DIFFER = {
    'ring': {
        ('wait_for_floats', 'state', 'writes'): AGAIN, ('wait_for_*waves*', 'state', 'writes'): AGAIN, ('begin_waves*', 'state', 'writes'): AGAIN, ('wait_and_*', 'state', 'writes'): AGAIN,
        ('wait_for_band', 'control', 'looks'): "the C++ reads the ring's fault also if the band wasn't sent, and does nothing then either way",
    },
    'moe': {
        ('up_*', 'state', 'writes', "*'failed': 1*"): 'if the ring has failed, ours notes it again, and the C++ leaves the 1 that is there',
        ('down_early_*', '*', '*', "*'late': 2*"): 'an expert never gets done, so the kernel fails. Which other tasks are still begun then is chance',
    },
    'streams': {('end_after_wait*', 'state', 'writes'): AGAIN},
    'core': {('restore_carry', 'at', 'writes'): "ours writes the position also if it's the one that is there already"},
    'draft_body': {('raise_suggested', 'looks', 'writes'): "ours writes a draft's last five tokens back also if only the last one is new. Each draft has five of its own"},
    'prefill': {('down, for few rows', '*', '*'): 'the test compares the sums of `down` with those of two other kernels, which have their own counters'},
}


def ran(module, calls, buffers, links, turn=0):
    """What the launches do with each byte."""
    mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links); ways = {n: np.zeros(b.nbytes, np.uint8) for n, b in mine.items()}
    for it in calls:
        for a in it.args:
            if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
        for a, n in it.aligned.items(): module.align(it.name, a, n)
        ptx.LIB.px_watch((ptx.c.c_uint64 * len(ways))(*(b.ctypes.data for b in ways.values())), len(ways))
        module.run(it.name, it.grid, it.block, it.args, mine, it.shared, only=it.only, sets=it.sets, jobs=it.jobs, reverse=turn % 2 == 1, seed=turn)
    return ways


def ranges(at):
    """Places as ranges: `64..67 80..83`."""
    ends = np.flatnonzero(np.diff(at) != 1); starts = at[np.r_[0, ends + 1]]; stops = at[np.r_[ends, len(at) - 1]]
    return ' '.join(f'{a}..{b}' for a, b in zip(starts[:4], stops)) + (f' and {len(starts) - 4} more' if len(starts) > 4 else '')


def unlike(a, b, loose):
    """Each buffer and way in which the two differ, and the places that only one of them has. What a test lets differ at the end, may be written elsewhere too."""
    for n in a:
        for way, (has, none) in WAYS.items():
            if way == 'writes' and n in loose: continue
            sides = [np.flatnonzero((x[n] & has != 0) & (y[n] & none == 0)) for x, y in ((a, b), (b, a))]
            if any(map(len, sides)): yield n, way, sides


def differences(cpp, rust, make, cases):
    """{(buffer, way): {case: what is only in one of them}}, and where the C++ counts in the ring's own structs."""
    out = {}; counted = set()
    for sizes, buffers, theirs, ours, loose, links in cases_of(make, cases):
        a, b = ran(cpp, theirs, buffers, links), ran(rust, ours, buffers, links); same = lambda: not any(True for _ in unlike(a, b, loose))
        # Which block takes a task, or sees first that something failed, is chance. So what is different has to be so in all of these runs together.
        for turn in range(1, 1 + TURNS):
            if same(): break
            for ways, more in (a, ran(cpp, theirs, buffers, links, turn)), (b, ran(rust, ours, buffers, links, turn)):
                for n in buffers: ways[n] |= more[n]
        counted |= {(n, ranges(at)) for n in RING if n in a and len(at := np.flatnonzero(a[n] & 2))}
        for n, way, sides in unlike(a, b, loose):
            out.setdefault((n, way), {})[f'{sizes}'] = ', '.join(f'only {who} {way} at {ranges(at)} of {buffers[n].nbytes}' for who, at in zip(('C++', 'Rust'), sides) if len(at))
    return out, counted


def first_the_mover_s(tests):
    """The tests in the order in which they run, and how many of them have a kernel that the mover names."""
    if not os.environ.get('MOVER'): return list(tests), 0
    named = {it for path in glob.glob(f'{os.environ["MOVER"]}/**/*.rs', recursive=True) if '/bin/' not in path for it in re.findall(r'\bprepare_(\w+)', open(path).read())}
    def launched(name): _, make, how = ptx.TESTS[name]; return any(it.name in named for _, _, _, ours, *_ in cases_of(make, how.get('cases', ({},))) for it in ours)
    first = [it for it in tests if launched(it)]; return first + [it for it in tests if it not in first], len(first)


def main():
    crate, only = sys.argv[1], sys.argv[2:]; importlib.import_module(crate); may = MAY_DIFFER.get(crate, {}); used = set()
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); cpp = {}; bad = n = 0; counters = collections.Counter()
    order, first = first_the_mover_s([name for name in ptx.TESTS if not only or any(it in name for it in only)])
    for name in order:
        if first and n == first: print(f'{"FAIL" if bad else "PASS"} so far: {n} tests of kernels that the mover launches, {bad} wrong. {len(order) - n} more follow', flush=True)
        part, make, how = ptx.TESTS[name]
        if part not in cpp: cpp[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
        n += 1
        try: found, counted = differences(cpp[part], rust, make, how.get('cases', ({},)))
        except ptx.Wrong as e: bad += 1; print(f'FAIL {name}: {e}', flush=True); continue
        counters.update(counted); wrong = []
        for (buffer, way), whats in found.items():
            left = []
            for case, what in whats.items():
                entries = [it for it in may if all(map(fnmatch.fnmatchcase, (name, buffer, way, case), it))]
                if entries: used.update(entries)
                else: left.append(f'{case}: {what}')
            if left: wrong.append(f'{buffer} {way}: {left[0]}' + f', and in {len(left) - 1} more cases' * (len(left) > 1))
        bad += bool(wrong); print(f'FAIL {name}: ' + '\n     '.join(wrong) if wrong else f'ok   {name}', flush=True)
    for it in set(may) - used if not only else (): bad += 1; print(f'FAIL {it}: it may differ, and it doesn\'t need that any more')
    for (buffer, at), k in sorted(counters.items()): print(f'The C++ counts in {buffer} at {at} in {k} tests')
    print(f'{"FAIL" if bad or not n else "PASS"}: {n} tests, {bad} wrong'); sys.exit(bool(bad or not n))


if __name__ == '__main__': main()
