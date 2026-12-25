#!/usr/bin/env python3
"""Has every kernel that the mover never launches a reason in kernels/unlaunched.txt?

    tests/trace/unlaunched.py MOVER

MOVER is the linked program, with its symbols. A launch refers to the kernel's type, so a kernel whose type isn't in the program is
never launched. The other way round it says less: a kernel that is there has a launch, but perhaps no order leads to it. A kernel
without a launch and without a reason is wrong, and so is one with two reasons, or with a reason and a launch.
"""
import collections, os, re, subprocess, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
KINDS = ('default', 'setting', 'missing', 'part')


def reasons():
    """(crate, kernel, kind, reason) for each name in the list."""
    kind, why, named = None, None, True
    for line in open(os.path.join(ROOT, 'kernels', 'unlaunched.txt')):
        if line.startswith('#') or not line.strip(): continue
        if line[0] != ' ':
            assert named, f'no kernel has the reason: {why}'
            kind, why = line.rstrip('\n').split(': ', 1)
            assert kind in KINDS, f'{kind} is no kind of reason'
            named = False
        else:
            named = True
            crate, _, names = line.strip().partition(':')
            for name in names.split(): yield crate, name, kind, why


def main():
    symbols = subprocess.run(['nm', '-C', sys.argv[1]], capture_output=True, text=True, check=True).stdout
    launched = set(re.findall(r'__(\w+?)_CudaKernel', symbols))
    assert launched, 'the program has no symbols, or launches nothing'
    every = [tuple(line.split()[:2]) for line in open(os.path.join(ROOT, 'kernels', 'tested.txt')) if line[0] != '#']
    found, count, bad = {}, collections.Counter(), 0
    for crate, name, kind, why in reasons():
        if (crate, name) not in every: bad += 1; print(f'BAD {crate} {name}: has a reason, but there is no such kernel')
        elif (crate, name) in found: bad += 1; print(f'BAD {crate} {name}: two reasons: {found[crate, name]}; {why}')
        elif name in launched: bad += 1; print(f'BAD {crate} {name}: has a reason, and the mover launches it')
        found[crate, name] = why; count[kind] += 1
    for crate, name in every:
        if name not in launched and (crate, name) not in found: bad += 1; print(f'BAD {crate} {name}: never launched, and nothing says why')
    print(f'{len(every)} kernels, {len(every) - len(found)} with a launch in the mover, {len(found)} without:',
          ', '.join(f'{count[kind]} {kind}' for kind in KINDS))
    print('PASS' if not bad else f'FAIL: {bad} bad'); sys.exit(bad > 0)


if __name__ == '__main__': main()
