"""Which kernels read or write more at once than an array of theirs is aligned for. Reads the PTX and runs nothing.

`widths.py FILE.ptx...` follows, in each kernel, which arrays and which arguments an address can come from: through moves,
sums, choices and conversions, whatever the order. That may find too many, and never too few. Prints for each array in
shared or local memory that is declared for less than its widest access: the kernel, the array, both numbers, and the
line. With ARGS=FILE it writes the widest access to each argument there, for `starts.py`. It fails if there is such an array,
or if an entry of `KNOWN` isn't needed any more. A run of all tests of a crate does this too, with the crate's PTX.
"""
import collections, json, math, os, re, sys
SIZES = {'b8': 1, 's8': 1, 'u8': 1, 'b16': 2, 's16': 2, 'u16': 2, 'f16': 2, 'bf16': 2, 'b32': 4, 's32': 4, 'u32': 4, 'f32': 4, 'b64': 8, 's64': 8,
         'u64': 8, 'f64': 8, 'b128': 16}
NAME = r'[A-Za-z_$%][\w$]*'
VAR = re.compile(rf'\.(shared|local|global|const)\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+({NAME})\s*(?:\[\s*(\d*)\s*\])?')
WORD = re.compile(rf'{NAME}(?:\.[xyzw])?')
# Whatever keeps an address: the operands from which it can come.
KEEPS = {'mov': (1,), 'cvta': (1,), 'add': (1, 2), 'sub': (1,), 'addc': (1, 2), 'mad': (3,), 'selp': (1, 2), 'or': (1, 2), 'and': (1,), 'cvt': (1,), 'min': (1, 2),
         'max': (1, 2), 'shfl': (1,), 'xor': (1, 2), 'lea': (1, 2, 3)}

# Kernels in which it takes one array for another: the sizes of the arrays, and why. There is none now.
KNOWN = {}


def operands(text):
    out, depth, start = [], 0, 0
    for at, c in enumerate(text):
        if c in '{[(': depth += 1
        elif c in '}])': depth -= 1
        elif c == ',' and depth == 0: out.append(text[start:at].strip()); start = at + 1
    return out + [text[start:].strip()]


def offset(place):
    hit = re.search(r'\+\s*(-?\d+)\s*\]', place); return int(hit.group(1)) if hit else 0


def width_of(parts):
    """How many bytes an access takes at once, from the parts of its name."""
    size = next((SIZES[p] for p in reversed(parts) if p in SIZES), 0)
    return size * next((int(p[1:]) for p in parts if p in ('v2', 'v4', 'v8')), 1)


def kernels(path):
    """The module's arrays, and each kernel's name, arguments and body."""
    text = re.sub(r'//[^\n]*', '', open(path, errors='replace').read())
    at, module, found = 0, {}, []
    for hit in re.finditer(rf'^[^\n]*?\.(entry|func)\b', text, re.M):
        if hit.start() < at: continue
        module.update({v[3]: v for v in map(lambda m: m.groups(), VAR.finditer(text, at, hit.start()))})
        open_ = text.find('{', hit.end()); end = text.find(';', hit.end())
        if end >= 0 and end < open_: at = end; continue
        depth, k = 1, open_ + 1
        for brace in re.compile(r'[{}]').finditer(text, k):
            depth += 1 if brace.group() == '{' else -1
            if depth == 0: k = brace.end(); break
        head = text[hit.end():open_]; name = re.search(NAME, re.sub(r'^\s*\([^)]*\)', '', head)).group()
        found.append((hit.group(1), name, re.findall(rf'\.param\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+(?:\.ptr\s+(?:\.\w+\s+)*?(?:\.align\s+\d+\s+)?)?({NAME})', head), text[open_ + 1:k - 1])); at = k
    module.update({v[3]: v for v in map(lambda m: m.groups(), VAR.finditer(text, at))})
    return module, found


def apart(body):
    """The same with other names for the registers that a block `{ .reg ... }` declares, so that no two blocks share one."""
    number = iter(range(len(body)))
    def renamed(hit):
        block, own = hit.group(), next(number)
        for name in re.findall(rf'\.reg\s+\.\w+\s+({NAME})\s*;', block): block = re.sub(re.escape(name) + r'(?![\w$])', f'{name}_{own}', block)
        return block
    return re.sub(r'\{(?:[^{}]|\{[^{}]*\})*\}', renamed, body)


def look(module, args, body, tell=False):
    """For each array and argument the widest access, and the instruction."""
    body = apart(body)
    arrays = {n: (space, int(align or SIZES.get(kind, 1)), int(count or 1) * SIZES.get(kind, 1)) for n, (space, align, kind, _, count) in module.items()}
    arrays.update({v[3]: (v[0], int(v[1] or SIZES.get(v[2], 1)), int(v[4] or 1) * SIZES.get(v[2], 1)) for v in map(lambda m: m.groups(), VAR.finditer(body))})
    depot, named = next((n for n, its in arrays.items() if its[0] == 'local' and 'depot' in n), None), {}
    names = {name: at for at, (_, name) in enumerate(args)}
    comes, edges, access = collections.defaultdict(set), collections.defaultdict(set), []
    made = collections.defaultdict(list)
    kept, taken = collections.defaultdict(set), collections.defaultdict(set)  # what is stored through an address, and what is read there
    for name in arrays: comes[name].add(('array', name))
    for name, at in names.items(): comes[name].add(('argument', at))  # an argument's own address, from which it is read through a register
    # Arguments hold addresses, and what is read through these may be one too.
    for line in body.replace('{\n', '\n').split(';'):
        line = line.strip()
        while (hit := re.match(rf'^{NAME}:\s*', line)) or (hit := re.match(r'^[{}]\s*', line)): line = line[hit.end():]
        line = re.sub(r'^@!?%?\w+\s+', '', line)
        if not line or line[0] == '.': continue
        op, _, rest = line.partition(' '); op, _, tabs = op.partition('\t'); rest = tabs + ' ' + rest if tabs else rest
        parts, its = op.split('.'), operands(rest)
        kind = parts[0]
        if kind in ('ldmatrix', 'ld', 'ldu', 'st', 'atom', 'red', 'cp', 'mbarrier'):
            if 'param' in parts:
                if kind == 'ld':
                    for to in WORD.findall(its[0]):
                        if (what := WORD.search(its[1])) and what.group() in names: comes[to].add(('argument', names[what.group()]))
                        elif what: edges[what.group()].add(to)
                elif (what := WORD.search(its[0])): [edges[x].add(what.group()) for x in WORD.findall(its[1])]
                continue
            width = 16 if kind == 'ldmatrix' else width_of(parts)
            places = [x for x in its if x.startswith('[')]; widths = [width] * len(places)
            # An asynchronous copy takes 4, 8 or 16 bytes at once. One in bulk needs both ends at 16, beside a barrier. A box of a
            # tensor map lies as the bits of its address below 1024 say, if its rows have 128 bytes. With shorter rows less would do.
            if kind == 'cp' and 'bulk' in parts:
                if 'tensor' in parts: places, widths = [places[0], places[-1]], [1024, 8]
                else: widths = [16, 16, 8]
            elif kind == 'cp': widths = [int(next((x for x in its if x in ('4', '8', '16')), width))] * 2
            elif kind == 'mbarrier': widths = [8]
            # The memory in which it is, if the instruction says so.
            spaces = [next((x for x in ('shared', 'global', 'local', 'const') if x in op.replace(':', '.').split('.')), None)] * 3
            if kind == 'cp': spaces = ['shared', 'shared', 'shared'] if 'tensor' in parts else ['shared', 'global', 'shared']
            for place, width, space in zip(places, widths, spaces):
                where = WORD.search(place)
                if where: access.append((where.group(), width, space, ' '.join(line.split())))
            if kind in ('ld', 'ldu') and (where := WORD.search(its[1])):
                taken[where.group(), offset(its[1])] |= set(WORD.findall(its[0]))
            if kind == 'st' and (where := WORD.search(its[0])): kept[where.group(), offset(its[0])] |= set(WORD.findall(its[1]))
            continue
        if kind == 'add' and its[1] in ('%SP', '%SPL') and its[2].isdigit() and depot:
            # A variable in local memory, which goes up to the next one.
            variable = f'{depot} from {its[2]}'; arrays[variable] = ('local', math.gcd(arrays[depot][1], int(its[2])) if int(its[2]) else arrays[depot][1], 0)
            comes[its[0]].add(('array', variable)); named[its[0]] = variable; continue
        if its and WORD.fullmatch(its[0]):
            made[its[0]].append((its[1], 0) if kind in ('mov', 'cvta', 'cvt') else (its[1], int(its[2])) if kind == 'add' and re.fullmatch(r'-?\d+', its[2]) else None)
        if kind in KEEPS and len(its) > 1:
            for at in KEEPS[kind]:
                if at < len(its):
                    for from_ in WORD.findall(its[at]):
                        for to in WORD.findall(its[0]): edges[from_].add(to)

    def place(name, more):
        """The array and the byte in it, if a register is always the same one."""
        for _ in range(50):
            if name in arrays: return name, more
            if name in named: return named[name], more
            if len(made.get(name, ())) != 1 or made[name][0] is None: return None
            name, plus = made[name][0]; more += plus
    stores, loads = collections.defaultdict(list), collections.defaultdict(list)
    for all_, by in ((kept, stores), (taken, loads)):
        for (where, more), what in all_.items(): by[where].append((place(where, more), what))
    # What is stored in an array may be read from it: from the same byte, if both are known.
    cells = {at for by in (stores, loads) for its in by.values() for at, _ in its if at}
    todo = list(comes)
    while todo:
        here = todo.pop(); its = comes[here]
        nexts = [(to, its) for to in edges.get(here, ())]
        for how, what in list(its):
            if how == 'array':
                for at, values in stores.get(here, ()):
                    for cell in [('in', *at), ('in', what)] if at else [('in', what), *(('in', *cell) for cell in cells if cell[0] == what)]:
                        for value in values:
                            if cell not in edges[value]: edges[value].add(cell); nexts.append((cell, comes[value]))
                for at, values in loads.get(here, ()):
                    cell = ('in', *at) if at else ('in', what)
                    for to in values:
                        if to not in edges[cell]: edges[cell].add(to); nexts.append((to, comes[cell]))
            elif how in ('argument', 'through'): nexts += [(to, {('through', what)}) for _, values in loads.get(here, ()) for to in values]
        for to, what in nexts:
            if not what <= comes[to]: comes[to] |= what; todo.append(to)
    most, unknown = {}, []
    for where, width, space, line in access:
        if not comes.get(where): unknown.append(where)
        for what in comes.get(where, ()):
            if what[0] == 'array' and space and arrays[what[1]][0] != space: continue
            if width > most.get(what, (0,))[0]: most[what] = (width, line)
    return (arrays, most, len(unknown), unknown) if tell else (arrays, most, len(unknown))


def check(paths):
    """Looks at all kernels of these files and prints what is wrong. Returns whether something is."""
    wrong = count = lost = 0; of_args = {}; every = {}; excused = set()
    for path in paths:
        module, found = kernels(path)
        for what, name, args, body in found:
            arrays, most, unknown = look(module, args, body); count += what == 'entry'; lost += unknown
            of_args[name] = {f'{how} {n}': most[how, n][0] for how, n in most if how != 'array'} | {'arguments': len(args)}
            every[name] = {n: (arrays[n], most['array', n][0]) for how, n in most if how == 'array'}
            for (how, n), (width, line) in sorted(most.items(), key=str):
                if how == 'array' and arrays[n][1] < width and not (arrays[n][0] == 'global' and arrays[n][2] < width):  # the address of an empty slice
                    if name in KNOWN and arrays[n][2] in KNOWN[name][0] and ' cp.async.' in f' {line}': excused.add((name, arrays[n][2])); continue
                    wrong += 1; print(f'{path.split("/")[-1]} {name}: {arrays[n][0]} {n}, {arrays[n][2]} bytes, is aligned to {arrays[n][1]}, and this takes {width} at once: {line}')
    old = [(name, size) for name in KNOWN if name in every for size in KNOWN[name][0] if (name, size) not in excused]
    for name, size in old: print(f'KNOWN has {name} with an array of {size} bytes, and that is right without it')
    for name in sorted({name for name, _ in excused}): print(f'{name}: left out, since {KNOWN[name][1]}')
    if os.environ.get('ARGS'): json.dump(of_args, open(os.environ['ARGS'], 'w'))
    if os.environ.get('ARRAYS'): json.dump(every, open(os.environ['ARRAYS'], 'w'))
    print(f'{count} kernels, {wrong} arrays with less than their widest access needs, {lost} accesses through an address of unknown origin')
    return bool(wrong or old or not count)


if __name__ == '__main__': sys.exit(check(sys.argv[1:]))
