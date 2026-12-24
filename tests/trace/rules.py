"""Are the rules in `same/` right? The comparison of the traces can't say: a rule that is wrong in the same way as the
mover agrees with it. But the byte tests in `tests/ptx` have pairs of launches that were seen to make the same bytes.

    python3 -O tests/trace/rules.py [CRATE...] [--kernel REGEX]

gives each rule the launch of ds41-fast from such a pair, and compares the numbers that it makes of it with those of the
launch of our kernel. `-O` is needed, since rules assert the sizes of the model, and the tests have smaller ones. For
the same reason a number that a rule knows, and doesn't read, may differ. Lengths of slices are not compared."""
import glob, importlib, importlib.util, os, re, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(f'{HERE}/../ptx'))
arguments = sys.argv[1:]
wanted = arguments.pop(arguments.index('--kernel') + 1) if '--kernel' in arguments else ''
crates = [it for it in arguments if it != '--kernel']
sys.argv = [sys.argv[0]]
# `compare.py` runs when it is imported, so that only what comes before its last line is taken.
trace = {'__file__': f'{HERE}/compare.py', '__name__': 'compare'}
exec(compile(open(f'{HERE}/compare.py').read().rsplit('main()', 1)[0], 'compare.py', 'exec'), trace)
import numpy as np
import ptx

def rules():
    all = trace['Rules'](0)
    for path in sorted(glob.glob(f'{HERE}/same/*.py')):
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        module = importlib.util.module_from_spec(spec)
        module.same = all
        spec.loader.exec_module(module)
    return all

# What the tests call a matrix isn't its name in a pack, from which some rules take its size.
NAMES = [{}, *({'w': f'layers.0.{name}.weight', 'ws': f'layers.0.{name}.scale'} for name in ('attn.wq_a', 'attn.wo_a'))]

def tests(crate):
    """All files of tests put them into the same table, and some use another one of these."""
    for name, module in list(sys.modules.items()):
        if module is not ptx and os.path.dirname(getattr(module, '__file__', None) or '').endswith('tests/ptx'):
            del sys.modules[name]
    ptx.TESTS.clear()
    importlib.import_module(crate)
    return list(ptx.TESTS.items())

def place(it, names):
    name, offset = (it, 0) if isinstance(it, str) else (it.name, it.offset)
    name = names.get(name, name)
    return f'{name}+{offset}' if offset else name

def number(it):
    """A number as the trace has it."""
    if isinstance(it, (bool, np.bool_)): return str(int(it))
    if isinstance(it, (float, np.floating)):
        wide = isinstance(it, (float, np.float64)) and not isinstance(it, np.float32)
        return '0x%016x' % struct.unpack('<Q', struct.pack('<d', it)) if wide else \
            '0x%08x' % struct.unpack('<I', struct.pack('<f', it))
    return str(int(it))

def words(it, names):
    """A struct as the trace has it: places, and words of four bytes."""
    layout, at = it.layout, {}
    fields = iter(it.fields)
    codes = re.findall(r'(\d*)([a-zA-Z?])', layout)
    end = 0
    for count, code in codes:
        for _ in range(1 if code in 'sx' else int(count or 1)):
            size = struct.calcsize('<' + (count if code in 'sx' else '') + code)
            if code != 'x':
                field = next(fields)
                if isinstance(field, (str, ptx.At)): at[end] = place(field, names)
                elif field is None: at[end] = '0'
            end += size
    blank = [0 if field is None or isinstance(field, (str, ptx.At)) else field for field in it.fields]
    return spelled(struct.pack('<' + layout, *blank), at)

def spelled(raw, at={}):
    raw += bytes(-len(raw) % 4)
    k, found = 0, []
    while k < len(raw):
        found.append(at[k] if k in at else str(struct.unpack_from('<I', raw, k)[0]))
        k += 8 if k in at else 4
    return '{' + ' '.join(found) + '}'

def theirs(call, names):
    name, _, template = call.name.partition('<')
    grid = call.grid if hasattr(call.grid, '__len__') else (call.grid,)
    block = call.block if hasattr(call.block, '__len__') else (call.block,)
    # The trace doesn't say a last direction of one.
    shape = lambda it: re.sub(r'(x1)+$', '', 'x'.join(map(str, it)))
    said = [words(it, names) if isinstance(it, ptx.Struct) else '0' if it is None else spelled(it)
            if isinstance(it, bytes) else place(it, names) if isinstance(it, (str, ptx.At)) else number(it)
            for it in call.args]
    return trace['Launch'](name.split('::')[-1], trace['split'](template[:-1]), shape(grid),
                           shape(block), str(call.shared) if call.shared else None, [], said, 'stream')

def ours(call):
    """What our kernel gets, with None for each length."""
    all = []
    for it in call.args:
        all += [None, None] if isinstance(it, ptx.Slice) else \
            [None if it is None or isinstance(it, (str, bytes, ptx.At, ptx.Struct)) else number(it)]
    return all

def main():
    same, seen, wrong, unsaid = rules(), {}, {}, {}
    for crate in crates or [path.split('/')[-2] for path in sorted(glob.glob(f'{HERE}/../../kernels/*/kernels.txt'))]:
        if not os.path.exists(f'{HERE}/../ptx/{crate}.py'): continue
        for name, (_, make, how) in tests(crate):
            for case in how.get('cases', ({},)):
                made = make(np.random.default_rng(0), **case)
                calls = [[it] if isinstance(it, ptx.Call) else it for it in made[1:3]]
                if len(calls[0]) != 1 or len(calls[1]) != 1: continue
                cpp, rust = calls[0][0], calls[1][0]
                kernel = cpp.name.split('<')[0].split('::')[-1]
                if kernel not in same.launches or not re.search(wanted, f'{kernel} {rust.name}'): continue
                for names in NAMES:
                    error = None
                    try: here, said = same.launches[kernel](theirs(cpp, names))
                    except Exception as caught: error = f'{type(caught).__name__}: {caught}'; continue
                    if here != '?': break
                key = f'{kernel} -> {rust.name}'
                if error: unsaid.setdefault(key, f'{error}'); continue
                if here != rust.name: unsaid.setdefault(key, f'the rule says {here}'); continue
                there = ours(rust)
                said = [{'true': '1', 'false': '0'}.get(str(it), str(it)) for it in said]
                if len(said) != len(there):
                    wrong.setdefault(key, set()).add(f'{len(said)} arguments for {len(there)}')
                    continue
                seen[key] = seen.get(key, 0) + 1
                for k, (a, b) in enumerate(zip(said, there)):
                    if b is not None and a != b and a != '~':
                        try:
                            if int(a, 0) == int(b, 0): continue
                        except ValueError: pass
                        wrong.setdefault(key, set()).add(f'{k}: {a} for {b}')
    for key in sorted(seen): print(f'{"differs" if key in wrong else "agrees "} {key}, {seen[key]} cases')
    for key, all in sorted(wrong.items()):
        print(f'WRONG? {key}: ' + '; '.join(sorted(all, key=lambda it: (len(it), it))[:14]))
    for key, why in sorted(unsaid.items()): print(f'not tried: {key}: {why}')
    print(f'{len(seen)} pairs, {len(wrong)} with other numbers, {len(unsaid)} not tried')

main()
