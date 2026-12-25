import collections, fractions, importlib, itertools, json, os, re, sys, time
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

SZ = {'u8':1,'i8':1,'bool':1,'u16':2,'i16':2,'u32':4,'i32':4,'f32':4,'u64':8,'i64':8,'f64':8,'u128':16,'Quad':16,'TmaDescriptor':128,'DeviceAtomicU32':4,'DeviceAtomicU64':8,'SystemAtomicU32':4,'Entry':288,'KeyPage':4352,'Groups':34,'Coded':528,'Tile':8}

def size(kernel, k):
    t = PARAMS[kernel]['given'][k][1].split(' : ', 1)[1]; m = re.match(r'& ?(?:mut )?\[(.*)\]$', t) or re.match(r'DisjointSlice < (.*?)(?:, \w+)? >$', t); e = m[1].strip()
    if e.startswith('&'): return 16
    if (w := re.match(r'Word ?< ?(.*?) ?>$', e)): e = w[1]
    if (w := re.match(r'\[(\w+) ?; ?(\d+)\]$', e)): return SZ.get(w[1], 0) * int(w[2])
    return SZ.get(e, 0)

def signature(row): return tuple(n > 0 for n in row[0].values())

def places(rust, call, buffers):
    """Each slice's buffer, start and length in elements of its Rust type; and the numbers."""
    out, numbers, params, args = {}, {}, iter(rust.params(call.name)), iter(call.args)
    for k, (name, is_slice) in enumerate(shape(call.name)):
        arg = next(args); p = next(params)
        if not is_slice:
            if isinstance(arg, (bool, int, np.integer)): numbers[name] = int(arg)
            continue
        next(params); unit = size(call.name, k)
        if isinstance(arg, ptx.Slice):
            b = buffers[arg.name]; n = (b.nbytes - arg.offset) // (p[4] if p[4] > 1 else b.itemsize) if arg.length is None else arg.length; out[name] = (arg.name, arg.offset, int(n), unit); continue
        n = next(args); n = int.from_bytes(n, 'little') if isinstance(n, bytes) else int(n or 0)
        where = (arg.name, arg.offset) if isinstance(arg, ptx.At) else (arg, 0) if isinstance(arg, str) else (None, 0); out[name] = (*where, n, unit)
    return out, numbers

def at_the_edge(module, crate, movers):
    """Lets the tests of the experts use the last ones: as many active experts as the rows can have, and the last six of all."""
    if hasattr(module, 'packed_rows'):
        rows_of = module.packed_rows
        def exactly(*given, **more): coded, at = rows_of(*given, **more); return coded[:-8].copy(), at
        module.packed_rows = exactly
    if os.environ['EDGE'] == 'coded': return
    if crate == 'prefill':
        old = module.Experts.__init__
        def init(self, rng, m, sizes, kinds=('plain', 'packed', 'odd')): old(self, rng, m, sizes, kinds[:3])
        module.Experts.__init__ = init
        def picks(self, rng, m, n, second=0, half=None, tile=128):
            first = 384 - n; n = 384
            rows = [first + np.sort(rng.choice(384 - first, 6, replace=False)) for _ in range(m)]; of = [[r for r in range(m) if e in rows[r]] for e in range(n)]; module.Experts.__init__(self, rng, m, [len(it) for it in of]); self.kinds = ('packed', 'plain', 'odd')
            self.b |= dict(rows=np.array(sum(of, []), np.uint32), slots=np.array([rows[r].tolist().index(e) for e in range(n) for r in of[e]], np.uint8)); del self.b['shares']; starts = self.b['starts']
            middle = np.array([starts[e] + sum(r < second for r in of[e]) for e in range(n)], np.int32); self.b['ends'] = starts[1:].astype(np.int32)
            if half == 0: self.b['ends'] = middle
            if half == 1: self.b['starts'] = np.append(middle, 5).astype(np.int32)
            its = [(e, at) for e in range(n) for at in range(0, int(self.b['ends'][e] - self.b['starts'][e]), tile)]; self.tiles = len(its)
            self.b |= dict(tile_expert=np.array([e for e, _ in its] + [77] * 3, np.int32), tile_row=np.array([at for _, at in its] + [55] * 3, np.int32), count=np.array([len(its)], np.int32), next=np.zeros(1, np.uint32))
        module.Picks.__init__ = picks
        for name, (part, make, how) in ptx.TESTS.items():
            if any('sizes' in it for it in how.get('cases', ())): how['cases'] = [it | dict(sizes=(0,) * (384 - len(it['sizes'])) + tuple(it['sizes'])) for it in how['cases']]
    if crate == 'moe':
        def init(self, rng, m, inner, width, pool=9, kinds=(False, True, True), odd=0, most=384):
            self.b, self.links, self.rng, self.kinds, self.m, self.inner, self.width = {}, {}, rng, kinds, m, inner, width
            pool = min(6 * m, most); ids = np.arange(most - pool, most); picks = [np.sort(it) for it in rng.permutation(ids)[:pool // 6 * 6].reshape(-1, 6)]; picks += [ids[-6:]] * (m - len(picks))
            pairs = sorted((int(e), row, slot) for row in range(m) for slot, e in enumerate(picks[row])); active = sorted({e for e, _, _ in pairs}); self.n = len(active)
            starts = [sum(p[0] < e for p in pairs) for e in active] + [len(pairs)]; self.ids = [int(e) for e in ids]; self.odd = odd
            self.b |= dict(rows=np.array([p[1] for p in pairs], np.uint32), slots=np.array([p[2] for p in pairs], np.uint8), shares=rng.uniform(0.02, 1.5, len(pairs)).astype(np.float32),
                           starts=np.array(starts + [7] * (384 - self.n), np.uint32), active=np.array(active + [9999] * (384 - self.n), np.uint32), count=np.array([self.n], np.uint32))
        module.Experts.__init__ = init
        for name, (part, make, how) in ptx.TESTS.items():
            most = max((it[0]['rows'] // 6 for it in movers.get(name, ()) if 'rows' in it[0]), default=0)
            if most and 'waves' not in name and how.get('cases') and 'm' in how['cases'][0]: how['cases'] = [how['cases'][0] | dict(m=min(most, 66))] + list(how['cases'])
    if crate == 'draft_body':
        def init(self, rng, n, pool, packed):
            self.b, self.links, self.rng, self.packed = {}, {}, rng, packed; pool = min(3 * n, 128); self.ids = list(range(128 - pool, 128)); order = [int(e) for e in rng.permutation(self.ids)]
            picks = [sorted(order[3 * row:3 * row + 3]) if 3 * row + 3 <= pool else self.ids[-3:] for row in range(n)]; pairs = sorted((e, row, slot) for row in range(n) for slot, e in enumerate(picks[row])); active = sorted({p[0] for p in pairs}); rest = 128 - len(active); self.pairs = len(pairs)
            self.b |= dict(rows=np.array([p[1] for p in pairs], np.uint32), slots=np.array([p[2] for p in pairs], np.uint8), shares=rng.uniform(0.02, 1.5, len(pairs)).astype(np.float32), active=np.array(active + [0] * rest, np.uint32), count=np.array([len(active)], np.uint32),
                           starts=np.array([sum(p[0] < e for p in pairs) for e in active] + [len(pairs)] * (rest + 1), np.uint32))
        module.Experts.__init__ = init

def main():
    crate = sys.argv[1]; only = sys.argv[2:]; module = importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    movers = collections.defaultdict(dict); seen = collections.defaultdict(list)
    for kernel, grid, args in json.load(open(os.environ['LAUNCHES'])):
        if PARAMS[kernel]['crate'] != crate: continue
        lengths, numbers, at = {}, {}, 0
        for name, is_slice in shape(kernel):
            if is_slice: lengths[name] = int(args[at + 1])
            elif args[at] in ('true', 'false'): numbers[name] = int(args[at] == 'true')
            elif re.fullmatch(r'-?\d+', args[at]): numbers[name] = int(args[at])
            at += 1 + is_slice
        movers[kernel].setdefault((tuple(grid), tuple(lengths.items()), tuple(numbers.items())), (lengths, numbers, grid))
    movers = {k: list(v.values()) for k, v in movers.items()}; movers = {k: v[::len(v) // 2000 + 1] for k, v in movers.items() if k in os.environ.get('KERNELS', k).split()}
    if os.environ.get('EDGE'): at_the_edge(module, crate, movers)
    for name, (part, make, how) in ptx.TESTS.items():
        if only and not any(it in name for it in only): continue
        began = time.time(); n = 0
        try:
            for case, buffers, _, ours, _, links in one_block.cases_of(make, how.get('cases', ({},))):
                if not any(it.name in movers for it in ours): continue
                mine = ptx.linked({k: ptx.fresh(b) for k, b in buffers.items()}, links)
                for it in ours:
                    ways = {k: np.zeros(b.nbytes, np.uint8) for k, b in mine.items()}
                    for a in it.args:
                        if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
                    ptx.LIB.px_watch((ptx.c.c_uint64 * len(ways))(*(b.ctypes.data for b in ways.values())), len(ways))
                    rust.run(it.name, it.grid, it.block, it.args, mine, it.shared, only=it.only, sets=it.sets, jobs=it.jobs); n += 1
                    if it.name not in movers: continue
                    slices, numbers = places(rust, it, buffers); reach = {}
                    for arg, (b, start, length, unit) in slices.items():
                        if b is None or not length: reach[arg] = 0; continue
                        w = np.flatnonzero(ways[b][start:]); u = unit or 1; ends = w[w < length * u] if unit else w; reach[arg] = int(ends[-1]) // u + 1 if len(ends) else 0
                    seen[it.name].append((name, case, ({a: s[2] for a, s in slices.items()}, numbers, one_block.three(it.grid)), reach))
        except Exception as wrong: print("can't", name, case, repr(wrong)[:300], flush=True)
        if n: print(f'# {name}: {n} runs, {time.time() - began:.0f} s', flush=True)
    for kernel in sorted(movers):
        if not seen[kernel]:
            if not only: print(f'{kernel}: NO TEST')
            continue
        for k, (arg, is_slice) in enumerate(shape(kernel)):
            if not is_slice or not size(kernel, k): continue
            flat = sum(1 + s for _, s in shape(kernel)[:k]); left = CHECKS.get(kernel, {}).get(str(flat + 1), {}); mark = 'DATA' if any('m' in it for it in left) else '    ' if left else 'free'
            best = collections.Counter(); why = {}; known = {}; tests = 0; full = 0; others = False
            for name, case, row, reach in seen[kernel]:
                sig = signature(row)
                if sig not in known:
                    same = [r for r in movers[kernel] if signature(r) == sig]; others |= not same; same = same or [r for r in movers[kernel] if r[0][arg]]; known[sig] = (formulas(same, arg) if same else None, same)
                of, same = known[sig]
                if of is None or not row[0][arg]: continue
                tests += 1; feats = features(row); full += reach[arg] == row[0][arg]
                if not of: why.setdefault('no formula', (name, sorted({r[0][arg] for r in same})[:3])); continue
                for f, (r, d) in of.items():
                    if f not in feats: continue
                    room = r * feats[f] + d
                    if room >= reach[arg]: best[f] += 1; full_here = room == reach[arg]
                    else: why.setdefault(f, (name, case, f'reaches {reach[arg]} of {row[0][arg]}, and the mover would give {room}'))
            if not tests: continue
            fits = [f for f, n in best.items() if n == tests]; plain = [f for f in fits if f != '1' and not f.startswith('grid')]
            kind = 'ok   ' if plain else 'const' if fits else 'SHORT' if 'no formula' not in why else 'none '
            print(f'{kind} {mark} {kernel}.{arg}: {tests} tests{' (of another form)' if others else ''}, {full} to its end; {", ".join((plain or fits)[:3]) if fits else str(list(why.items())[:2])[:420]}', flush=True)
if __name__ == '__main__': main()
