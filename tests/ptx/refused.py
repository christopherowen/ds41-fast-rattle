#!/usr/bin/env python3
"""Whether the launch contracts refuse what a kernel would take without a word: refused.py [KERNEL...], beside ptx.py.

An index past the end of a slice stops the kernel. But where ds41-fast tests a pointer for null, ours tests a slice for being
empty, and goes on with something else. With a length that is wrong such a kernel gives wrong numbers, and nobody reports it:
`balance_mixes` once had a count of parts and no parts, took 0.0 for each number, and mixed all rows alike. So a contract
says which slices go together. For each kernel here it has to take all launches of the byte tests that have its name, and to
refuse them with each of the mistakes below. This reads the contracts in the sources and runs no kernel.

RECORDINGS has the mover's own recordings from tests/trace, separated by spaces. The contracts have to take each launch in them too.
No recording has launched `down_by_expert` or `down_mapped` so far. For these two only the byte tests speak, which choose the
slices themselves, and nothing here shows that the mover launches them right."""
import collections, importlib, os, re, sys
import numpy as np
import ptx
from least import holds, three
from rounds import HERE

def less(name, by=1): return lambda k: k[name] and {name: k[name] - (by(k) if callable(by) else by)}

# The kernel: its crate, the file, its name there, and the mistakes. Each takes what a launch has, the lengths of its slices and its numbers,
# and gives what would be there instead, or nothing if that launch can't have this mistake.
ENDS = {
    '384 starts, and no ends': lambda k: not k['ends'] and dict(starts=k['active']),
    'an end less': less('ends'),
    'ends, and a start too few': lambda k: k['ends'] and dict(starts=k['active'] - 1),
}
MISTAKES = dict(
    balance_mixes=('core', 'mhc.rs', 'balance_mixes', {
        'a count of parts, and whole numbers': lambda k: not k['parts'] and dict(parts=4),
        'whole numbers for a row less': lambda k: not k['parts'] and dict(mixes=k['mixes'] - 24),
        'parts, and a count of none': lambda k: k['parts'] and dict(parts=0),
        'parts for a row less': lambda k: k['parts'] and dict(split=k['split'] - 6 * k['parts']),
        'parts of another count': lambda k: k['parts'] == 40 and dict(parts=16),
        'parts without scales': lambda k: k['parts'] and dict(scales=0),
        'a scale less': less('scales'),
    }),
    embed_tokens=('core', 'small.rs', 'embed_tokens', {
        'no table': lambda k: dict(wide=0, narrow=0),
        'a wide table without the last token': less('wide', 5120),
        'a narrow table without the last token': less('narrow', 5120),
        'a larger vocabulary than the table': lambda k: dict(vocabulary=k['vocabulary'] + 1),
        'a count less of what is chosen': less('chosen'),
        'a count less of candidates': less('candidates'),
    }),
    down=('prefill', 'down.rs', '$name', ENDS),
    down_by_expert=('prefill', 'chunks.rs', 'down_by_expert', ENDS),
    down_mapped=('moe', 'mapped.rs', 'down_mapped', ENDS | {
        'neither an estimate nor the last start': lambda k: k['ends'] and dict(estimate=0, starts=k['active']),
    }),
)

def contract(crate, file, name):
    """The names of a kernel's parameters and the relations in its contract, from the source."""
    with open(f'{HERE}/../../kernels/{crate}/src/{file}') as it: text = re.sub(r'\s*//.*', '', it.read())
    at = re.search(rf'pub fn {re.escape(name)}\(([^{{]*?)\) \{{', text); above = re.sub(r'\s+', ' ', text[text.rindex('#[kernel', 0, at.start()):at.start()])
    return re.findall(r'(\w+): (?:(?:&(?:mut )?\[|DisjointSlice<)(.\w*))?', at[1]), [part.strip() for part in re.search(r'requires = \((.*?),? ?\)\)\]', above)[1].split(',')]

SIZES = dict(u8=1, u16=2, u32=4, f32=4, u64=8, u128=16, Quad=16)

def had(call, names, buffers):
    """What a launch has of what a contract may name: the lengths of slices, and the numbers. An empty slice may stand as two arguments."""
    args = iter(call.args); found = {}
    for name, of in names:
        it = next(args)
        if not of: found[name] = it if isinstance(it, (int, np.integer)) else None
        elif it is None: found[name] = next(args)
        else: found[name] = (buffers[it.name].nbytes - it.offset) // SIZES.get(of, buffers[it.name].itemsize) if it.length is None else it.length
    assert not list(args), f'{call.name}: more arguments than parameters'
    return found

def recorded():
    """The launches in the recordings: the kernel, the grid and the arguments, where a slice is two, as they stand there."""
    found = collections.Counter()
    for path in os.environ.get('RECORDINGS', '').split():
        with open(path, errors='replace') as file:
            for line in file:
                if it := re.search(r'\blaunch (\w+) grid (\S+) block \S+ .*?\((.*)\) on ', line):
                    if it[1] in MISTAKES: found[it.groups()] += 1
    return found

def main(*only):
    sys.argv = sys.argv[:1]; bad = n = 0; launched = recorded()
    for kernel, (crate, file, name, mistakes) in MISTAKES.items():
        if only and kernel not in only: continue
        ptx.TESTS.clear(); sys.modules.pop(crate, None); importlib.import_module(crate)
        names, relations = contract(crate, file, name); wrong, tried, launches = [], dict.fromkeys(mistakes, 0), 0
        for test, (_, make, how) in ptx.TESTS.items():
            if not test.startswith(kernel): continue  # making the numbers for all the others takes minutes
            for sizes in how.get('cases', ({},)):
                buffers, _, ours, *_ = make(np.random.default_rng(0), **sizes)
                for it in [ours] if isinstance(ours, ptx.Call) else ours:
                    if it.name != kernel: continue
                    known = had(it, names, buffers); grid = three(it.grid); launches += 1
                    if not holds(relations, known, grid): wrong.append(f'{test} {sizes}: the contract refuses the launch of the test')
                    for what, change in mistakes.items():
                        if not (new := change(known)): continue
                        tried[what] += 1
                        if holds(relations, known | new, grid): wrong.append(f'{test} {sizes}: the contract takes {what}')
        refused = collections.Counter()
        for (its, grid, args), times in launched.items():
            if its != kernel: continue
            args = iter(args.split(', ')); known = {}; launches += times
            for name, of in names:
                it = next(args); it = next(args) if of else it; known[name] = int(it) if re.fullmatch(r'-?\d+', it) else None
            assert not list(args), f'{kernel}: more arguments in the recording than parameters'
            if no := [it for it in relations if not holds([it], known, three([int(it) for it in grid.split('x')]))]: refused[', '.join(no)] += times
        wrong += [f'{times} recorded launches without {no}' for no, times in refused.items()]
        wrong += [f'no launch can have {what}' for what, times in tried.items() if not times]
        n += sum(tried.values()); bad += bool(wrong)
        real = sum(times for (its, *_), times in launched.items() if its == kernel)
        print(f'{"BAD" if wrong else "ok "} {kernel}: {launches - real} launches of tests, {real or "none"} in recordings, {sum(tried.values())} mistakes', *wrong[:6], sep='\n      ' if wrong else '', flush=True)
    print(f'{"FAIL" if bad else "PASS"}: {n} mistakes, {bad} kernels bad'); return bad != 0

if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
