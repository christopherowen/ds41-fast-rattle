import collections, fractions, importlib, itertools, json, os, re, sys
import numpy as np
import one_block, ptx
F = fractions.Fraction
PARAMS = json.load(open(os.environ['PARAMS'])); CHECKS = json.load(open(os.environ['CHECKS']))

def shape(kernel):
    return [(a.replace('mut ', ''), bool(re.match(r'(& ?(mut )?\[|DisjointSlice)', t.split(' : ', 1)[1]))) for a, t in PARAMS[kernel]['given']]

def features(row):
    lengths, numbers, grid = row
    one = {'1': 1} | {k: v for k, v in numbers.items()} | {f'{k}.len': v for k, v in lengths.items()} | {'grid.x': grid[0], 'grid.y': grid[1]}
    out = dict(one); names = [k for k in one if k != '1']
    for i, a in enumerate(names):
        for b in names[i:]:
            if '.len' in a and '.len' in b: continue
            out[f'{a}*{b}'] = one[a] * one[b]
    return out

def formulas(rows, name):
    """All r * feature + d that give the length in all rows."""
    rows = [r for r in rows if r[0][name] > 0]; out = {}
    if not rows: return out
    feats = [features(r) for r in rows]; y = [r[0][name] for r in rows]
    for f in feats[0]:
        if name + '.len' in f: continue
        x = [it.get(f) for it in feats]
        if None in x: continue
        if f == '1':
            if len(set(y)) == 1: out[f] = (F(y[0]), F(0))
            continue
        if x[0] > 0 and all(b * x[0] == y[0] * a for a, b in zip(x, y)): out[f] = (F(y[0], x[0]), F(0)); continue
        pts = sorted(set(zip(x, y)))
        if len(pts) < 3 or pts[0][0] == pts[-1][0]: continue
        slope = F(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0]); d = pts[0][1] - slope * pts[0][0]
        if slope and all(slope * a + d == b for a, b in pts): out[f] = (slope, d)
    return out

def arguments(rust, call, buffers):
    lengths, numbers, params = {}, {}, iter(rust.params(call.name))
    args = iter(call.args)
    for name, is_slice in shape(call.name):
        arg = next(args); size = next(params)[4]
        if not is_slice:
            if isinstance(arg, (int, np.integer)): numbers[name] = int(arg)
            continue
        next(params)
        if not isinstance(arg, ptx.Slice): n = next(args); lengths[name] = int.from_bytes(n, 'little') if isinstance(n, bytes) else int(n or 0); continue
        b = buffers[arg.name]; lengths[name] = int((b.nbytes - arg.offset) // (size if size > 1 else b.itemsize) if arg.length is None else arg.length)
    return lengths, numbers

def main():
    crate = sys.argv[1]; importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    tests = collections.defaultdict(dict); movers = collections.defaultdict(dict)
    for kernel, grid, args in json.load(open(os.environ['LAUNCHES'])):
        if PARAMS[kernel]['crate'] != crate: continue
        lengths, numbers, at = {}, {}, 0
        for name, is_slice in shape(kernel):
            if is_slice: lengths[name] = int(args[at + 1])
            elif re.fullmatch(r'-?\d+', args[at]): numbers[name] = int(args[at])
            at += 1 + is_slice
        movers[kernel].setdefault((tuple(grid), tuple(lengths.items()), tuple(numbers.items())), (lengths, numbers, grid))
    for name, (part, make, how) in ptx.TESTS.items():
        try:
            for _, buffers, _, ours, *_ in one_block.cases_of(make, how.get('cases', ({},))):
                for call in ours:
                    if call.name not in movers: continue
                    lengths, numbers = arguments(rust, call, buffers)
                    tests[call.name][str((lengths, numbers))] = (lengths, numbers, one_block.three(call.grid))
        except Exception as wrong: print('can\'t', name, repr(wrong)[:200])
    for kernel in sorted(movers):
        mine, its = list(movers[kernel].values()), list(tests[kernel].values())
        if not its: print(f'{kernel}: NO TEST'); continue
        if len(mine) > 3000: mine = mine[::len(mine) // 3000 + 1]
        flat = 0
        for name, is_slice in shape(kernel):
            at = flat; flat += 1 + is_slice
            if not is_slice: continue
            left = CHECKS.get(kernel, {}).get(str(at + 1), {})
            data = any('m' in k for k in left)
            if formulas(mine + its, name): continue
            of_tests = formulas(its, name); feats = [(features(r), r[0][name]) for r in mine if r[0][name] > 0]
            if not feats: continue
            longer = [f for f, (r, d) in of_tests.items() if all(f in x and r * x[f] + d <= y for x, y in feats)]
            same = [f for f, (r, d) in of_tests.items() if sum(f in x and r * x[f] + d == y for x, y in feats) > 0]
            kind = 'longer' if longer else 'none' if not of_tests else 'SHORTER'
            y = sorted({y for _, y in feats}); t = sorted({r[0][name] for r in its})
            of_mine = formulas(mine, name)
            show = lambda d: ', '.join(f'{r}*{f}{f"+{e}" if e else ""}' for f, (r, e) in itertools.islice(sorted(d.items(), key=lambda it: (it[0].count('*'), len(it[0]))), 4))
            print(f'{kind} {"DATA" if data else "    " if left else "free"} {kernel}.{name}: mover {y[:3]}..{y[-1]} ({len(feats)}) = {show(of_mine)} | tests {t[:3]}..{t[-1]} ({len(its)}) = {show(of_tests)}' + (f' | at least {longer[:3]}' if longer else ''))
main()
