"""Does a test compare each kernel in the form in which the mover launches it? A form is which slices are empty, and the numbers that choose between ways.

A kernel often takes a default when a slice is empty. That is right where ds41-fast does the same for a null pointer. But a launch that no test compares with ds41-fast's kernel may take a default that ds41-fast doesn't take there, and nothing crashes."""
import collections, importlib, json, os, sys
import one_block, ptx
from reach import PARAMS, places, shape
FEW = 12


def main():
    crate = sys.argv[1]; importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    movers, tests = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    import re
    for kernel, grid, args in json.load(open(os.environ['LAUNCHES'])):
        if PARAMS[kernel]['crate'] != crate: continue
        lengths, numbers, at = {}, {}, 0
        for name, is_slice in shape(kernel):
            if is_slice: lengths[name] = int(args[at + 1])
            elif args[at] in ('true', 'false'): numbers[name] = int(args[at] == 'true')
            elif re.fullmatch(r'-?\d+', args[at]): numbers[name] = int(args[at])
            at += 1 + is_slice
        movers[kernel][tuple(n > 0 for n in lengths.values()), tuple(numbers.items())] += 1
    for name, (part, make, how) in ptx.TESTS.items():
        try:
            for case, buffers, _, ours, _, links in one_block.cases_of(make, how.get('cases', ({},))):
                for it in ours:
                    if it.name not in movers: continue
                    slices, numbers = places(rust, it, buffers); tests[it.name][tuple(s[2] > 0 for s in slices.values()), tuple(numbers.items())] += 1
        except Exception as wrong: print("can't", name, repr(wrong)[:300], flush=True)
    for kernel in sorted(movers):
        slices = [n for n, s in shape(kernel) if s]; values = collections.defaultdict(set)
        for of in movers, tests:
            for _, numbers in of[kernel]:
                for name, value in numbers: values[id(of), name].add(value)
        # A number chooses between ways if there are only a few of it. Sizes have more, or are the same in all launches and different in the tests.
        ways = [n for n, s in shape(kernel) if not s and (id(movers), n) in values and len(values[id(movers), n]) <= FEW and (max(values[id(movers), n]) <= 64 or len(values[id(movers), n]) == 1)]
        form = lambda it, ways: (it[0], tuple(v for n, v in it[1] if n in ways))
        there = {form(it, ()) for it in tests[kernel]}; exact = {form(it, ways) for it in tests[kernel]}
        # Each slice by itself: a default that no test takes at all, or a slice that no test gives.
        states = lambda of, i: {it[0][i] for it in of[kernel]}
        for i, name in enumerate(slices):
            for state in sorted(states(movers, i) - states(tests, i)) if tests[kernel] else (): print(f'ALONE   {kernel}: {name} is {"given" if state else "empty"} in launches, and never in a test', flush=True)
        seen = collections.Counter()
        for it, n in movers[kernel].items(): seen[form(it, ways)] += n
        for (full, chosen), n in sorted(seen.items(), key=str):
            empty = ' '.join(s for s, is_full in zip(slices, full) if not is_full)
            what = 'NO TEST' if not tests[kernel] else 'EMPTY  ' if (full, ()) not in there else 'numbers' if (full, chosen) not in exact else 'ok     '
            numbers = ' '.join(f'{w}={v}' for w, v in zip(ways, chosen)); others = {w: sorted(values[id(tests), w])[:9] for w in ways} if what == 'numbers' else ''
            print(f'{what} {kernel}: {n} launches, without {empty or "-"}; {numbers} {others}', flush=True)


if __name__ == '__main__': main()
