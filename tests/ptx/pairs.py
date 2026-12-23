"""Says for each kernel of a crate whether ptxas fuses the same products with the same sums as in ds41-fast: pairs.py CRATE [PART-OF-A-NAME...]

Runs the tests of the crate as `ptx.py` does, with CPP and RUST as there, but with each sum fused or not as in the machine code. It
needs ptxas and nvdisasm of the toolkit that builds the engine. README.md says how it works."""
import collections, importlib, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import fused, ptx

NOWHERE = 'has no instruction of its own'
SEEDS = 6  # the most inputs for each case, if the first don't settle all sums
MOST = 12  # lines for a test


def values(text):
    """What the lines of a kernel compute, for those that add, multiply or convert registers that no other line sets. Lines with the same have the same value."""
    made = {}; sets = collections.Counter(); at = {}
    for n, line in enumerate(text.split('\n'), 1):
        if m := re.match(r'\s*(@!?%\w+\s+)?([a-z][\w.]*)\s+([^,;]*),\s*([^;]*);', line):
            to = re.findall(r'%\w+', m[3]); sets.update(to)
            if m[2].split('.')[0] in ('add', 'sub', 'mul', 'cvt') and len(to) == 1 and not m[1]: made[to[0]] = m[2], m[4]; at[n] = to[0]
    known = {}
    def write(reg):
        if reg not in known: known[reg] = None if sets[reg] > 1 else reg if reg not in made else within(*made[reg])
        return known[reg]
    def within(op, rest):
        parts = [write(it) if it[0] == '%' else it for it in re.split(r'(%\w+)', rest) if it]; return None if None in parts else f'{op}({"".join(parts)})'
    return {n: it for n, reg in at.items() if (it := write(reg))}


class Kernel:
    """The sums of a kernel that ptxas may fuse with a product, and what it did with each."""
    def __init__(self, module, name, short):
        self.module, self.name, self.short, self.fused, self.unclear, self.trouble = module, name, short, {}, {}, None  # `name` is mangled
        # A sum whose only product is exact comes to the same in both ways.
        self.all = module.sums(name); self.sums = [it for it in self.all if any(what in '*?' for what, *_ in it[2])]

    def compile(self):
        if not self.sums: return
        code = collections.defaultdict(set)
        try:
            for line, op in fused.machine(self.module.alone(self.name)): code[line].add(op.removeprefix('U')[1:4])
        except fused.subprocess.CalledProcessError as e: self.trouble = f'{e.cmd[0]} fails'; return
        for at, line, sides in self.sums:
            made = code[line] & {'ADD', 'FMA'}; known = [k for k, it in enumerate(sides) if it[0] in '*=']; loose = any(it[0] == '?' for it in sides)
            gone = [k for k in known if 'MUL' not in code[sides[k][2]]]
            if len(made) != 1: self.unclear[at] = 'is fused in some places and not in others' if made else NOWHERE
            elif made == {'ADD'}: continue
            elif len(known) == 1 and not loose: self.fused[at] = known[0] + 1
            elif len(gone) == 1: self.fused[at] = gone[0] + 1
            else: self.unclear[at] = 'is fused with one of two products, and the machine code does not show with which' if known else 'is fused with a product that is one of several values'
        # What stands in several places ptxas may compute once, and the instruction is then for one of them.
        value = values(self.module.alone(self.name)) if NOWHERE in self.unclear.values() else {}; ways = collections.defaultdict(set)
        for at, line, _ in self.sums:
            if at not in self.unclear and line in value: ways[value[line]].add(self.fused.get(at, 0))
        for at, line, _ in self.sums:
            if self.unclear.get(at) == NOWHERE and len(way := ways[value.get(line)]) == 1: del self.unclear[at]; self.fused.update({at: k for k in way if k})

    def says(self, at):
        k = self.fused.get(at); it = next((it for it in self.all if it[0] == at), None); line = ' '.join(self.module.line(self.name, at).split())
        if k: return f'`{line}` fused with `{" ".join(self.module.line(self.name, it[2][k - 1][1]).split())}`'
        return f'`{line}`' + (f', which {self.unclear[at]}' if at in self.unclear else '' if line.startswith('fma') else ', not fused')


def compare(name, make, how, pair, sides):
    """What becomes of the sums of a test, as (a word, details)."""
    kernels = [k for side in sides for k in side]; sums = {(s, k.name, it[0]): k for s, side in enumerate(sides) for k in side for it in k.sums}
    if not sums: return ('exact' if any(k.all for k in kernels) else 'explicit'), []
    for k in kernels:
        if k.trouble: return "can't tell", [f'{k.short}: {k.trouble}']
        k.module.ways(k.name, k.fused); k.module.cover(k.name, True)
    count = collections.defaultdict(collections.Counter); other = {}; bytes_differ = None
    known = {key: any(it[0] == key[2] and any(what == '*' for what, *_ in it[2]) for it in k.sums) for key, k in sums.items()}  # a sum of one of several values can't be fused as it stands
    for seed in range(SEEDS):
        for sizes in how.get('cases', ({},)):
            ptx.LIB.px_trace(0)
            for mode in 1, 2:
                ptx.LIB.px_trace(mode); pair.kept = None; wrong = pair.once(make, seed, fuse=3, **sizes); bytes_differ = bytes_differ or wrong and f'{wrong} (case {sizes}, seed {seed})'
            for line in ptx.LIB.px_traced(pair.cuda.handle).decode().splitlines():
                side, kernel, at, same, differs, alone, its, there = line.split(); key = int(side), kernel, int(at); count[key].update(same=int(same), differs=int(differs), alone=int(alone))
                if its != '-': other.setdefault(key, (1 - int(side), its, int(there)))
        if bytes_differ or all(count[key]['same'] or count[key]['differs'] for key, it in known.items() if it): break
    ptx.LIB.px_trace(0); by = {(s, k.name): k for s, side in enumerate(sides) for k in side}; differ, unsure, fine = [], [], collections.Counter()
    for key, k in sums.items():
        side, kernel, at = key; n = count[key]; where = f'{("C++", "Rust")[side]} {k.says(at)}' + (f' in {k.short}' if len(by) > 2 else '')
        if n['differs']:
            to = other[key]; (unsure if at in k.unclear or to[2] in by[to[:2]].unclear else differ).append(f'{where}. {("C++", "Rust")[to[0]]} {by[to[:2]].says(to[2])}. {n["differs"]} of {n["differs"] + n["same"]} results differ')
        elif not known[key] and at not in k.unclear: fine['not fused'] += 1
        elif k.module.cover(kernel)[at] == '0': unsure.append(f'{where}: no test runs it')
        elif at in k.unclear: unsure.append(where)
        elif not k.module.rounded(kernel, at): unsure.append(f'{where}: fused or not, it comes to the same with the numbers of the tests')
        elif n['same']: fine['the same'] += 1
        else: unsure.append(f'{where}: the other kernel has no sum of the same numbers')
    if bytes_differ and not differ: (unsure if any(k.unclear for k in kernels) else differ).append(f'with the sums as ptxas makes them, {bytes_differ}')
    if unsure and not differ and how.get('pairs'): return 'settled', [f'{len(unsure)} not compared: {how["pairs"]}'] + ([', '.join(f'{n} {what}' for what, n in fine.items())] if fine else [])
    lines = differ + unsure; more = [f'and {len(lines) - MOST} more'] if len(lines) > MOST else []
    return ('DIFFERS' if differ else "can't tell" if unsure else 'same'), lines[:MOST] + more + ([', '.join(f'{n} {what}' for what, n in fine.items())] if fine else [])


def main():
    crate, *only = sys.argv[1:]; importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); modules = {}; kernels = {}; todo = []
    for name, (module, make, how) in ptx.TESTS.items():
        if only and not any(it in name for it in only): continue
        if module not in modules: modules[module] = ptx.Module(f'{os.environ["CPP"]}/{module}.ptx')
        pair = ptx.Pair(modules[module], rust); sides = [dict(), dict()]
        for sizes in how.get('cases', ({},)):
            for side, calls in enumerate(make(ptx.np.random.default_rng(0), **sizes)[1:3]):
                for it in [calls] if isinstance(calls, ptx.Call) else calls:
                    m = (pair.cuda, rust)[side]; key = m.path, m.kernel(it.name).decode()
                    for variable, n in it.aligned.items(): m.align(it.name, variable, n)  # before the first look at the kernel
                    if key not in kernels: kernels[key] = Kernel(m, key[1], it.name)
                    sides[side][key] = kernels[key]
        todo.append((name, make, how, pair, [list(it.values()) for it in sides]))
    # If neither has a product that goes into a sum, or all are exact, there is nothing to compile.
    wanted = {id(k): k for *_, sides in todo for side in sides for k in side}
    with ThreadPoolExecutor(int(os.environ.get('PTX_JOBS', '4'))) as pool: list(pool.map(Kernel.compile, wanted.values()))
    print(fused.version()); found = collections.Counter()
    for name, make, how, pair, sides in todo:
        pair.hints = False; pair.early = 'compared by ptx.py'; pair.races = [set(), set()]; pair.notes = set()
        try: word, details = compare(name, make, how, pair, sides)
        except ptx.Wrong as e: word, details = "can't tell", [str(e)]
        found[word] += 1; print(f'{word:10} {name}' + ''.join(f'\n{"":13}{it}' for it in details), flush=True)
    print(('FAIL' if found['DIFFERS'] or not todo else 'PASS') + ': ' + ', '.join(f'{n} {word}' for word, n in found.items())); sys.exit(bool(found['DIFFERS'] or not todo))


if __name__ == '__main__': main()
