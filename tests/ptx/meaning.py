"""Do the byte tests and the comparison of the traces read each launch the same way?

A byte test runs a kernel of ds41-fast and ours, each with its own arguments, and compares what they leave. `tests/trace/same` says how each launch of
ds41-fast looks here. If the two disagree about a kernel, then the traces can be equal, all byte tests can pass, and the engine is still wrong: the number of
parts of a sum that isn't in parts meant nothing there, and here it chose a slice that was empty.

meaning.py CRATE [CPP_TRACE...]: takes each launch of ds41-fast in the tests through the rules of `same`, and compares what comes out with our launch in
the same test. With traces of ds41-fast it also says which of the launches in them have a form that no test has: other null pointers, another template,
or another number that chooses between ways."""
import collections, copy, glob, importlib, json, os, re, struct, sys, traceback
import numpy as np
import one_block, ptx
from reach import PARAMS, places, shape
TRACE = os.environ.get('TRACE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'trace')
FEW = 12


class Any(dict):
    """How large each matrix is, and the tests' own as large as any."""
    def __missing__(self, name): return 5120 * 5120


def rules(checks):
    """The functions in `same`. Without their checks they also take the sizes of the tests."""
    sys.path.insert(0, TRACE); import compare
    found = compare.Rules(1)
    for path in sorted(glob.glob(f'{TRACE}/same/*.py')):
        room = {'same': found, '__file__': path, '__name__': os.path.basename(path)[:-3]}
        exec(compile(open(path).read(), path, 'exec', optimize=0 if checks else 1), room)
        if 'NUMBERS' in room: room['NUMBERS'] = Any(room['NUMBERS'])
    return compare, found.launches


def refused(rule, launch):
    """The check that keeps the traces from having such a launch."""
    try: rule(launch)
    except Exception as bad:
        at = traceback.extract_tb(bad.__traceback__)[-1]
        return f' [never in the traces: {os.path.basename(at.filename)}:{at.lineno} {at.line[:90]}]'
    return ''


def pretty(module):
    """The whole name of a kernel of ds41-fast, as a trace has it."""
    names = module.names(); mangled = {module.kernel(it): it for it in names if '<' in it}
    return lambda name: mangled.get(module.kernel(name), name)


def words(call, params):
    """The arguments of a launch as a trace has them."""
    def one(arg, size):
        if arg is None: return '0'
        if isinstance(arg, str): return arg
        if isinstance(arg, ptx.At): return arg.name + (f'+{arg.offset}' if arg.offset else '')
        if isinstance(arg, ptx.Struct):
            # A trace has the fields of 32 bits, and what isn't a pointer in two of them.
            kinds = [k for n, k in re.findall(r'(\d*)([a-zA-Z?])', arg.layout) if k != 'x' for _ in range(int(n or 1))]
            return '{' + ' '.join(f'{int(it) & 0xFFFFFFFF} {int(it) >> 32}' if k == 'Q' and isinstance(it, (int, np.integer)) else one(it, 0) for k, it in zip(kinds, arg.fields)) + '}'
        if isinstance(arg, bytes): return str(int.from_bytes(arg, 'little')) if len(arg) in (1, 2, 4, 8) else '{' + ' '.join(str(int.from_bytes(arg[k:k + 4], 'little')) for k in range(0, len(arg), 4)) + '}'
        if isinstance(arg, (float, np.floating)): return hex(struct.unpack('<I', struct.pack('<f', arg))[0]) if size == 4 else hex(struct.unpack('<Q', struct.pack('<d', arg))[0])
        return str(int(arg))
    return [one(arg, p[2]) for arg, p in zip(call.args, params)]


def split_name(name):
    name = re.sub(r'\([\w: ]+\)(?=-?\d)', '', name); depth = 0
    for i, c in enumerate(name):
        depth += (c == '<') - (c == '>')
        if c == '(' and not depth: name = name[:i]; break
    head, _, rest = name.partition('<'); head = head.split('::')[-1].split(' ')[-1]
    return head, [it.strip().rstrip('u') if it.strip()[:1].isdigit() else it.strip() for it in rest.rstrip('>').split(',')] if rest else []


def form(name, template, args, ways):
    return name, tuple(template), tuple(it in ('0', 'null') for it in args), tuple(args[i] for i in ways if i < len(args))


def main():
    crate, *traces = sys.argv[1:]; importlib.import_module(crate); rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx')
    (compare, launches), (_, strict) = rules(False), rules(True); cpp = {}; there = collections.defaultdict(list); wrong = collections.Counter(); checked = collections.Counter(); unruled = collections.Counter()
    for test, (part, make, how) in ptx.TESTS.items():
        path = f'{os.environ["CPP"]}/{part}.ptx'
        if path not in cpp: module = ptx.Module(path); cpp[path] = module, pretty(module)
        module, whole = cpp[path]
        try: cases = list(one_block.cases_of(make, how.get('cases', ({},))))
        except Exception as bad: print("can't", test, repr(bad)[:300], flush=True); continue
        for sizes, buffers, theirs, ours, loose, links in cases:
            left = list(ours)
            for call in theirs:
                try: name, template = split_name(whole(call.name)); args = words(call, module.params(call.name))
                except Exception as bad: print("can't", test, call.name, repr(bad)[:200], flush=True); continue
                there[name].append((template, args, test))
                if name not in launches: unruled[name, test] += 1; continue
                launch = compare.Launch(name, template, 'x'.join(map(str, one_block.three(call.grid))), 'x'.join(map(str, one_block.three(call.block))), str(call.shared), [], args, 's')
                launch.grid, launch.block = (re.sub(r'(x1)+$', '', it) for it in (launch.grid, launch.block))
                why = refused(strict[name], copy.copy(launch))
                try: said = launches[name](launch)
                except Exception as bad: wrong[f'RULE    {test}: the rule of {name} fails: {bad!r}{why}'[:300]] += 1; continue
                if said is None: continue
                to, given = said[0], [str(it) for it in said[1]]
                mine = next((it for it in left if it.name == to), None)
                if mine is None: wrong[f'NAME    {test}: {name}{template} is {to} in the traces, and the test has {", ".join(sorted({it.name for it in ours}))}{why}'] += 1; continue
                if len(theirs) > 1: left.remove(mine)
                slices, numbers = places(rust, mine, buffers); at = 0; params = dict(zip([n for n, s in shape(to)], [None] * 99)); checked[to] += 1
                plain = iter(mine.args)
                for k, (param, is_slice) in enumerate(shape(to)):
                    if at >= len(given): wrong[f'SHORT   {test}: {to} has more arguments than the rule gives{why}'] += 1; break
                    if is_slice:
                        where, length = given[at], given[at + 1]; at += 2; buffer, offset, n, unit = slices[param]
                        is_empty = length == '0'
                        if is_empty != (n == 0): wrong[f'EMPTY   {test} {sizes if not why else ""}: {to}.{param} is {"empty" if is_empty else "given"} in the traces, and {"empty" if n == 0 else "given"} in the test{why}'] += 1
                        elif n and buffer and where not in (f'{buffer}+{offset}', buffer if not offset else ''): wrong[f'PLACE   {test}: {to}.{param} is {where} in the traces, and {buffer}+{offset} in the test{why}'] += 1
                    else:
                        value = given[at]; at += 1; value = {'true': '1', 'false': '0'}.get(value, value)
                        if param not in numbers: continue
                        mask = (1 << 64) - 1
                        try: same = int(value, 0) & mask == numbers[param] & mask or (int(value, 0) ^ numbers[param]) & 0xFFFFFFFF == 0
                        except ValueError: same = False
                        if not same: wrong[f'NUMBER  {test} {sizes}: {to}.{param} is {value} in the traces, and {numbers[param]} in the test' if not why else f'NUMBER  {test}: {to}.{param}{why}'] += 1
    for line in sorted(wrong, key=lambda it: '[never' in it): print(line, flush=True)
    print(f'# {crate}: {sum(checked.values())} launches of {len(checked)} kernels compared with the rules; without a rule: {", ".join(sorted({k[0] for k in unruled}))}', flush=True)
    if not traces: return
    seen = collections.defaultdict(collections.Counter); cache = {}
    for path in traces:
        for line in open(path):
            if 'launch ' not in line: continue
            key = line.partition(' on ')[0]
            m = compare.parse(line.rstrip('\n'))
            if not m or m[1].name not in there: continue
            seen[m[1].name][tuple(m[1].template), tuple(m[1].arguments)] += 1
    for name, all_of in sorted(seen.items()):
        width = min(len(args) for _, args in all_of); values = [{args[i] for _, args in all_of} for i in range(width)]
        def small(it): return re.fullmatch(r'-?\d+', it) and abs(int(it)) <= 64
        ways = [i for i in range(width) if len(values[i]) <= FEW and all(map(small, values[i]))]
        clean = lambda template: [re.sub(r'\([\w: ]+\)', '', it).rstrip('u').strip() for it in template]
        tests = {form(name, t, a, ways) for t, a, _ in there[name]}; bare = {it[:3] for it in tests}; kinds = {it[1] for it in tests}
        found = collections.Counter()
        for (template, args), n in all_of.items(): found[form(name, clean(template), args, ways)] += n
        for it, n in sorted(found.items(), key=str):
            if it in tests: continue
            nulls = [i for i, null in enumerate(it[2]) if null]
            what = 'TEMPLATE' if it[1] not in kinds else 'NULLS   ' if it[:3] not in bare else 'numbers '
            print(f'{what} {name}<{", ".join(it[1])}>: {n} launches, 0 at {nulls}, with {dict(zip(ways, it[3]))}' + (f'; the tests have {sorted({tuple(i for i, null in enumerate(x[2]) if null) for x in tests if x[1] == it[1]})}' if what == 'NULLS   ' else ''), flush=True)


if __name__ == '__main__': main()
