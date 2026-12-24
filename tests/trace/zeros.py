"""Do the byte tests of the kernels try what the mover gives them as ranks 1 to 3?

    python3 tests/trace/zeros.py TRACE

A kernel that forgets to add its first row, or reads its rank from the wrong place, is right as long as that number is
0. As rank 0 it is, and in a test that never has another number there. This compares the mover's traces of all four
ranks, where TRACE has `{rank}` in it, launch by launch. It finds the numbers that are 0 as rank 0 and not as another
rank, and fails if the tests in `tests/ptx` only have 0 there. A number is counted as `#[kernel]` counts it: a slice is
two.
"""
import collections, glob, importlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(f'{HERE}/../ptx'))
sys.dont_write_bytecode = True
trace = {'__file__': f'{HERE}/compare.py', '__name__': 'compare'}
exec(compile(open(f'{HERE}/compare.py').read().rsplit('main()', 1)[0], 'compare.py', 'exec'), trace)

def launches(path):
    """The arguments of all launches, by phase and kernel, in their order."""
    found = collections.defaultdict(list)
    for phase, lines in trace['phases'](path).items():
        for line in lines:
            if 'launch ' not in line: continue
            launch = trace['parse'](line)[1]
            found[phase, launch.name].append(launch.arguments)
    return found

def number(argument):
    try: return int(argument, 0)
    except ValueError: return None

def by_rank(name):
    """For each kernel, the numbers that are 0 as rank 0 and not as another one, with an example."""
    first, *others = [launches(name.replace('{rank}', str(rank))) for rank in range(4)]
    found, uneven = collections.defaultdict(dict), collections.Counter()
    for there in others:
        for key, all in there.items():
            mine = first.get(key, [])
            # As another rank it may launch more or fewer of them. Then nobody knows which belong together.
            if len(mine) != len(all): uneven[key[1]] += 1; continue
            for ours, theirs in zip(mine, all):
                for i, (a, b) in enumerate(zip(ours, theirs)):
                    if number(a) == 0 and number(b): found[key[1]].setdefault(i, b)
    return found, uneven

def tried(kernels):
    """All values that the tests of these kernels have for each number."""
    import numpy as np, ptx
    values = collections.defaultdict(set)
    for path in sorted(glob.glob(f'{HERE}/../../kernels/*/kernels.txt')):
        crate = path.split('/')[-2]
        if not os.path.exists(f'{HERE}/../ptx/{crate}.py'): continue
        for name, module in list(sys.modules.items()):
            if module is not ptx and os.path.dirname(getattr(module, '__file__', None) or '').endswith('tests/ptx'):
                del sys.modules[name]
        ptx.TESTS.clear()
        importlib.import_module(crate)
        for _, make, how in list(ptx.TESTS.values()):
            for case in how.get('cases', ({},)):
                made = make(np.random.default_rng(0), **case)[2]
                for call in [made] if isinstance(made, ptx.Call) else made:
                    kernel = call.name.split('<')[0]
                    if kernel not in kernels: continue
                    at = 0
                    for it in call.args:
                        if isinstance(it, (int, np.integer)): values[kernel, at].add(int(it))
                        # A slice without a length is a whole buffer, and none of these is empty.
                        if isinstance(it, ptx.Slice): values[kernel, at + 1].add(1 if it.length is None else it.length)
                        at += 2 if isinstance(it, ptx.Slice) else 1
                    values[kernel, None].add(0)
    return values

def main():
    found, uneven = by_rank(sys.argv[1])
    values, wrong = tried(found), 0
    for kernel, numbers in sorted(found.items()):
        for i, example in sorted(numbers.items()):
            seen = values.get((kernel, i), set())
            if seen - {0}: continue
            wrong += 1
            why = 'only 0' if seen else 'no number' if (kernel, None) in values else 'no test'
            print(f'{kernel}: number {i} is {example} as another rank, and the tests have {why} there')
    for kernel, count in sorted(uneven.items()): print(f'{kernel}: {count} phases have more or fewer as another rank')
    numbers = sum(map(len, found.values()))
    print(f'{"FAIL" if wrong or not numbers else "PASS"}: {numbers} numbers of {len(found)} kernels, {wrong} not tried')
    sys.exit(wrong > 0 or not numbers)

main()
