"""Says for each `fma` of a kernel whether ds41-fast fuses the same product with the same sum: named.py CRATE [PART-OF-A-NAME...]

`a * b + c * d` can be fused with either product, and the results differ in the last bit. nvcc chooses, and its PTX names the
choice, so `pairs.py` has nothing to ask ptxas. The bytes rarely show it, for most kernels round to far fewer bits in the end.
So this looks at the sums themselves, in the runs of `ptx.py`: the same three numbers have to come together on both sides.

An `fma` of either side fails if more than nine in ten of its results are alone, for then it has no partner. If fewer are, one side
did more than the other: the way for large angles that it didn't need, or a page whose bound says that it can't win. `named` of a
test says why an `fma` needs no partner."""
import collections, importlib, os, re, sys
import ptx

SIDES = 'C++', 'Rust'


def alone(make, how, pair, seeds):
    """The sums that the other side never has, for each side, as {(kernel, instruction): [how many it has, how many are alone]}."""
    ptx.LIB.px_trace(0)
    for seed in range(seeds):
        for sizes in how.get('cases', ({},)):
            for mode in 3, 2:
                ptx.LIB.px_trace(mode); pair.kept = None; pair.once(make, seed, fuse=3, **sizes)  # with no `px_ways`, 3 fuses nothing
    found = {}, {}
    for line in ptx.LIB.px_traced(pair.cuda.handle).decode().splitlines():
        side, kernel, at, same, differs, lost, *_ = line.split(); module = (pair.cuda, pair.rust)[int(side)]; text = ' '.join(module.line(kernel, int(at)).split())
        if text.startswith('fma') and int(lost): found[int(side)][kernel, int(at)] = int(same) + int(differs) + int(lost), int(lost), text
    ptx.LIB.px_trace(0); return found


def wrong(found):
    """How many results each `fma` has that is as good as always alone."""
    return [n for its in found for n, lost, _ in its.values() if 10 * lost > 9 * n]


def verdict(found, reason=None):
    return 'same' if not any(found) else 'more' if not wrong(found) else 'settled' if reason else 'DIFFERS'


def compiler(path):
    """Which nvcc made the PTX, for it's the one that chose."""
    with open(path) as file: head = file.read(2000)
    return (re.search(r'compilation tools, release [\d.]+, V([\d.]+)', head) or [0, 'an unknown version'])[1]


def main():
    crate, *only = sys.argv[1:]; importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); modules = {}; count = collections.Counter()
    for name, (module, make, how) in ptx.TESTS.items():
        if only and not any(it in name for it in only): continue
        if module not in modules:
            path = f'{os.environ["CPP"]}/{module}.ptx'; modules[module] = ptx.Module(path); print(f'{module}: the C++ by nvcc {compiler(path)}', flush=True)
        pair = ptx.Pair(modules[module], rust); pair.hints = False; pair.early = 'compared by ptx.py'; pair.races = [set(), set()]; pair.notes = set()
        try:
            for seeds in 1, 4, 16:  # a few results may all be alone by chance
                found = alone(make, how, pair, seeds)
                if how.get('named') or min(wrong(found), default=20) >= 20: break
        except ptx.Wrong as e: count["can't tell"] += 1; print(f"can't tell {name}: {e}", flush=True); continue
        word = verdict(found, how.get('named')); count[word] += 1
        if word == 'same': continue
        print(f'{word:8} {name}' + (f': {how["named"]}' if word == 'settled' else ''))
        for side, its in zip(SIDES, found):
            if its: print(f'         {side}: {len(its)} sums, {sum(lost for _, lost, _ in its.values())} of {sum(n for n, *_ in its.values())} results alone')
            for (_, at), (n, lost, text) in sorted(its.items(), key=lambda it: -it[1][1] / it[1][0])[:3]: print(f'             {lost} of {n} at {at}: `{text}`', flush=True)
    print(('FAIL' if count['DIFFERS'] or not count else 'PASS') + ': ' + ', '.join(f'{n} {word}' for word, n in count.items())); sys.exit(bool(count['DIFFERS'] or not count))


if __name__ == '__main__': main()
