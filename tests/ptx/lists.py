"""Checks the lists of kernels, kernels/*/kernels.txt, against what ds41-fast launches, kernels/launched.txt. A crate's tests
check that each kernel that its list calls ported was compared.
A kernel that is launched in the source, but where nothing can get, is `never`, with `never reached: ` and the reason.
`lists.py` prints what is wrong and how much is left. With a crate's name, only that crate."""
import collections, glob, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
known = dict(line.split()[:2] for line in open(f'{ROOT}/kernels/launched.txt') if line[0] != '#')
place, wrong, totals = {}, [], collections.Counter()
for path in sorted(glob.glob(f'{ROOT}/kernels/*/kernels.txt')):
    crate = path.split('/')[-2]; mine = not sys.argv[1:] or crate in sys.argv[1:]; counts = collections.Counter()
    for number, line in enumerate(open(path), 1):
        if not line.strip() or line[0] == '#': continue
        file, kernel, state, *rest = line.split(None, 3); at = f'{crate}/kernels.txt:{number}: {kernel}'
        def say(what): mine and wrong.append(f'{at} {what}')
        if kernel in place: say(f'is in {place[kernel]} too')
        place[kernel] = crate; use = known.get(kernel, 'not compiled'); counts[state] += 1
        if state not in ('ported', 'off', 'never', 'todo'): say(f'has the state {state}')
        if state == 'never' and use == 'launched' and not ''.join(rest).startswith('reached: '): say('is said to be never launched, and is')
        if state in ('ported', 'todo') and use in ('unused', 'configured'): say('is never launched, and stays out')
    if mine: print(f'{crate}: ' + ', '.join(f'{n} {state}' for state, n in sorted(counts.items()))); totals += counts
if not sys.argv[1:]: wrong += [f'{kernel} is in no list' for kernel in known if kernel not in place]; print('all: ' + ', '.join(f'{n} {state}' for state, n in sorted(totals.items())))
print(*wrong, sep='\n'); sys.exit(bool(wrong))
