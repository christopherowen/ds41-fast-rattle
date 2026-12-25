"""Shows that the tests notice an array in shared memory that is declared for less than a kernel needs.

`unaligned.py CRATE [PART-OF-A-NAME...]` takes each array of our kernels whose widest access is wider than its elements, as
`widths.py` sees it, and puts it at a place that is only aligned for half of that. The test of the kernel then has to stop at
a misaligned address. If it doesn't, no case reaches that access, and the test says nothing about it. CPP and RUST are as for
the tests.
"""
import importlib, os, re, sys, time
import numpy as np
import ptx, widths

crate, *only = sys.argv[1:]; importlib.import_module(crate); path = f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'
module, found = widths.kernels(path); bodies = {name: (args, body) for what, name, args, body in found if what == 'entry'}
rust = ptx.Module(path); start = time.time(); caught = 0; done = set(); left = []


def arrays_of(name):
    arrays, most, _ = widths.look(module, *bodies[name])
    for (how, n), (width, line) in most.items():
        # Where `widths.py` takes one array for another, a smaller width is right.
        if how != 'array' or arrays[n][0] != 'shared' or name in widths.KNOWN and arrays[n][2] in widths.KNOWN[name][0]: continue
        # The size of the elements is only in the name of the type, so what every array of a kernel gets by itself counts: 8 bytes at most.
        if width >= 8 and arrays[n][2] >= width: yield n, width, arrays[n][1], line


for test, (_, make, how) in ptx.TESTS.items():
    if only and not any(it in test for it in only): continue
    cases = how.get('cases', ({},)); wants = {}
    for sizes in cases:
        buffers, _, port, *rest = make(np.random.default_rng(0), **sizes); links = rest[1] if len(rest) > 1 else {}
        for k, call in enumerate([port] if isinstance(port, ptx.Call) else port):
            if call.name not in wants: wants[call.name] = [it for it in arrays_of(call.name) if (call.name, it[0]) not in done]
            for it in list(wants[call.name]):
                n, width, align, line = it; rust.align(call.name, n, width // 2); mine = ptx.linked({b: ptx.fresh(x) for b, x in buffers.items()}, links)
                for a in call.args:
                    if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
                try: rust.run(call.name, call.grid, call.block, call.args, mine, call.shared, only=call.only, sets=call.sets, jobs=call.jobs)
                except ptx.Wrong as e:
                    if 'misaligned' not in str(e): sys.exit(f'{test}: {call.name} with {n} at a multiple of {width // 2}: {e}')
                    wants[call.name].remove(it); done.add((call.name, n)); caught += 1; print(f'ok   {call.name}: {n} at {width // 2} instead of {align}', flush=True)
                finally: rust.align(call.name, n, align)
    left += [(name, *it) for name, its in wants.items() for it in its]
left = [it for it in left if (it[0], it[1]) not in done]
for name, n, width, align, line in left: print(f'FAIL {name}: no case reaches {line}, which takes {width} bytes of {n}')
print(f'{"FAIL" if left or not caught else "PASS"}: noticed {caught} arrays with less than their kernels need, and {len(left)} not, {time.time() - start:.0f} s'); sys.exit(bool(left or not caught))
