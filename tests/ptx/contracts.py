"""What the contracts of the kernels say of the number of blocks, read from the sources: kernels(CRATE). rounds.py and least.py use it, so
no list of theirs can part from the contracts. Most kernels are made by macros, so this carries out the `macro_rules!` that stand
outside of functions."""
import functools, glob, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CLOSES = {'(': ')', '[': ']', '{': '}'}
KINDS = ('tt', 'ident', 'lifetime', 'block', 'literal', 'vis', 'expr', 'ty', 'path', 'pat', 'meta', 'stmt', 'item')
TOKEN = re.compile(r'''\s+|/\*.*?\*/|//\ No\ grid\ in\ the\ contract[^:\n]*:\ (?P<free>[^\n]*)|//\ (?P<any>Any\ grid:\ [^\n]*)|//\ Multiples\ of\ (?P<step>\w+)\ along\ (?P<axis>[xyz]):[^\n]*|//\ One\ group\ along\ (?P<one>[xyz]):[^\n]*|//(?!/(?!/)|!)[^\n]*|(?P<doc>///[^\n]*|//![^\n]*)|(?P<text>[bc]?r(?P<marks>\#*)".*?"(?P=marks)|[bc]?"(?:\\.|[^"\\])*"|b?'(?:\\.[^']*|[^'\\])')
    |(?P<life>'\w+)|(?P<number>\d[\w]*(?:\.\d[\w]*)?(?:(?<=[eE])[+-]\d+)?)|(?P<name>[A-Za-z_]\w*)|(?P<sign>\.\.=|\.\.\.|<<=|>>=|=>|->|::|\.\.|&&|\|\||[<>=!+*/%&|^-]=|<<|.)''', re.S | re.X)

class Group(tuple):
    """What stands between two brackets: Group((OPENING, TREES))."""

def trees(text):
    """A source as Rust's macros see it: words, and groups of them in brackets. A doc comment is an attribute."""
    at, open_ = 0, [(None, [])]
    while at < len(text):
        it = TOKEN.match(text, at); at = it.end()
        if it['free'] or it['any']: open_[-1][1].extend(['#', Group(('[', ['free', it['free'] or it['any']]))])
        if it['one']: open_[-1][1].extend(['#', Group(('[', ['step', it['one'], '0']))])
        if it['step']: open_[-1][1].extend(['#', Group(('[', ['step', it['axis'], it['step']]))])
        elif it['doc']:
            if it['doc'].startswith('///'): open_[-1][1].extend(['#', Group(('[', ['doc', '=', '"doc"']))])
        elif word := it['text'] or it['life'] or it['number'] or it['name'] or it['sign']:
            if word in CLOSES: open_.append((word, []))
            elif word in CLOSES.values():
                kind, inside = open_.pop(); assert CLOSES[kind] == word; open_[-1][1].append(Group((kind, inside)))
            else: open_[-1][1].append(word)
    assert len(open_) == 1; return open_[0][1]

def is_name(it): return isinstance(it, str) and re.match(r'[A-Za-z_]\w*$', it) is not None
def is_literal(it): return isinstance(it, str) and (it in ('true', 'false') or re.match(r'''\d|[bc]?r?\#*"|b?'.*'$''', it) is not None)

def parse(pattern):
    """The left or the right side of a rule: ('one', NAME, KIND), ('many', PARTS, BETWEEN, SIGN), groups and words. In the body of a macro
    `$x: u32` isn't a piece of the kind `u32`."""
    out, at = [], 0
    while at < len(pattern):
        it = pattern[at]
        if it == '$' and at + 1 < len(pattern):
            then = pattern[at + 1]
            if isinstance(then, Group) and then[0] == '(':
                at += 2; between = None
                if pattern[at] not in ('*', '+', '?'): between = pattern[at]; at += 1
                out.append(('many', parse(then[1]), between, pattern[at])); at += 1; continue
            if at + 3 < len(pattern) and pattern[at + 2] == ':' and pattern[at + 3] in KINDS: out.append(('one', then, pattern[at + 3])); at += 4; continue
            out.append(('one', then, None)); at += 2; continue
        out.append(('group', it[0], parse(it[1])) if isinstance(it, Group) else it); at += 1
    return out

def ends(kind, given, at):
    """Where a piece of this kind may end that begins at `at`. The longest comes first."""
    if at >= len(given): return [at] if kind == 'vis' else []
    it = given[at]
    if kind == 'tt': return [at + 1]
    if kind == 'ident': return [at + 1] if is_name(it) and it not in ('true', 'false') else []
    if kind == 'lifetime': return [at + 1] if isinstance(it, str) and re.match(r"'\w+$", it) else []
    if kind == 'block': return [at + 1] if isinstance(it, Group) and it[0] == '{' else []
    if kind == 'literal': at += it == '-'; return [at + 1] if at < len(given) and is_literal(given[at]) else []
    if kind == 'vis': return [at + 2, at + 1] if it == 'pub' and at + 1 < len(given) and isinstance(given[at + 1], Group) else [at + 1] if it == 'pub' else [at]
    stops = {'expr': (',', ';', '=>'), 'ty': (',', ';', '=>', '=', '|'), 'path': (',', ';', '=>', '=', '|'), 'pat': (',', '=>', '=', 'if', 'in'), 'meta': (',', ';'), 'stmt': (';',), 'item': ()}[kind]
    end, deep = at, 0
    while end < len(given) and not (deep == 0 and isinstance(given[end], str) and given[end] in stops):
        if kind in ('ty', 'path') and isinstance(given[end], Group) and given[end][0] == '{' and deep == 0: break
        if kind in ('ty', 'path'): deep += {'<': 1, '>': -1, '<<': 2, '>>': -2}.get(given[end], 0) if isinstance(given[end], str) else 0
        end += 1
    return [end] if end > at else []

def matches(pattern, given):
    """All ways to read `given` as the pattern: what each `$name` is."""
    return (known for known, end in first(pattern, given, 0) if end == len(given))

def first(pattern, given, at, k=0):
    """The ways to read a piece of `given` from `at` on as the pattern, with where it ends."""
    if k == len(pattern): yield {}, at; return
    it = pattern[k]
    if isinstance(it, str):
        if at < len(given) and given[at] == it: yield from first(pattern, given, at + 1, k + 1)
    elif it[0] == 'group':
        if at < len(given) and isinstance(given[at], Group) and given[at][0] == it[1]:
            for inside in matches(it[2], given[at][1]):
                for rest, end in first(pattern, given, at + 1, k + 1): yield inside | rest, end
                return
    elif it[0] == 'one':
        for stop in ends(it[2], given, at):
            for rest, end in first(pattern, given, stop, k + 1): yield {it[1]: given[at:stop]} | rest, end
    else:
        # As many times as it goes, and then fewer, since what follows may need the last one.
        found, places = [], [at]
        while it[3] != '?' or not found:
            start = places[-1]
            if found and it[2] is not None:
                if start >= len(given) or given[start] != it[2]: break
                start += 1
            one = next(first(it[1], given, start), None)
            if one is None or one[1] == places[-1]: break
            found.append(one[0]); places.append(one[1])
        for count in range(len(found), -1 if it[3] != '+' else 0, -1):
            for rest, end in first(pattern, given, places[count], k + 1):
                yield {name: ('each', [one.get(name) for one in found[:count]]) for name in names(it[1])} | rest, end

def names(pattern):
    for it in pattern:
        if isinstance(it, str): continue
        if it[0] == 'one': yield it[1]
        else: yield from names(it[2] if it[0] == 'group' else it[1])

def filled(body, known):
    out = []
    for it in body:
        if isinstance(it, str): out.append(it)
        elif it[0] == 'group': out.append(Group((it[1], filled(it[2], known))))
        elif it[0] == 'one':
            value = known.get(it[1]); assert not isinstance(value, tuple), f'${it[1]} is a list here'
            out.extend(['$', it[1]] if value is None else value)
        else:
            lists = {name: known[name][1] for name in names(it[1]) if isinstance(known.get(name), tuple)}; assert lists, 'nothing to repeat'
            for turn in range(len(next(iter(lists.values())))):
                if turn and it[2] is not None: out.append(it[2])
                out.extend(filled(it[1], known | {name: values[turn] for name, values in lists.items()}))
    return out

def joined(some):
    out = ''
    for it in some:
        word = f'{it[0]}{joined(it[1])}{CLOSES[it[0]]}' if isinstance(it, Group) else it
        out += word if not out or out[-1] in '.(!&' or word[0] in '.(,;)' else ' ' + word
    return out

def split(some, angles=False):
    """The parts between commas. With `angles`, a comma between `<` and `>` isn't one, as in types."""
    out, deep = [[]], 0
    for it in some:
        if angles and isinstance(it, str): deep += {'<': 1, '>': -1, '>>=': -2}.get(it, 0)
        out.append([]) if it == ',' and deep == 0 else out[-1].append(it)
    return [it for it in out if it]

def walk(some, macros, found, deep=0):
    """Goes through the items of a file or a module, and carries out the calls of macros."""
    assert deep < 40; at = 0; contract = free = None; steps = {}; is_kernel = False
    while at < len(some):
        it, then = some[at], some[at + 1] if at + 1 < len(some) else None
        if it == '#' and isinstance(then, Group):
            what = then[1][0] if then[1] else ''; is_kernel |= what == 'kernel'
            if what == 'free': free = then[1][1]
            if what == 'step': steps[then[1][1]] = then[1][2]
            if what == 'launch_contract': contract = split(then[1][1][1])
            at += 2; continue
        if it == 'macro_rules': at += 4 if some[at + 3][0] == '{' else 5; contract, is_kernel, free, steps = None, False, None, {}; continue
        if is_name(it) and then == '!' and isinstance(some[at + 2], Group):
            for rule, body in macros.get(it, ()):
                known = next(matches(rule, some[at + 2][1]), None)
                if known is not None: walk(filled(body, known), macros, found, deep + 1); break
            else: assert it not in macros, f'no rule of {it}! fits {joined(some[at + 2][1])[:200]}'
            at += 3; continue
        if it == 'fn':
            end = at
            while not (isinstance(some[end], Group) and some[end][0] == '{') and some[end] != ';': end += 1
            if is_kernel:
                given = next(part[1] for part in some[at:end] if isinstance(part, Group) and part[0] == '('); relations = []
                for part in contract or []:
                    if part[0] == 'requires': relations += [joined(one) for one in split(part[2][1])]
                # `verify` stands beside the contract, and `writes_all_elems` has the launcher compare a length with the grid.
                found[then] = [(next(word for word in one if is_name(word) and word != 'mut'), joined(one)) for one in split(given, angles=True)], relations + covers(some, at), free, steps
            contract, is_kernel, free, steps = None, False, None, {}; at = end + 1; continue
        if isinstance(it, Group) and it[0] == '{':
            if at > 1 and some[at - 2] == 'mod': walk(it[1], macros, found, deep + 1)
            contract, is_kernel, free, steps = None, False, None, {}
        at += 1

def covers(some, at):
    out = []
    while at > 0 and not (isinstance(some[at], Group) and some[at][0] == '{') and some[at] != ';':
        if isinstance(some[at], Group) and some[at][0] == '[' and some[at][1] and some[at][1][0] == 'verify':
            out += [joined(one) for one in split(some[at][1][1][1]) if one[0] == 'writes_all_elems']
        at -= 1
    return out

def rules(some):
    """The macros of a file: for each its rules, a pattern and a body."""
    for at, it in enumerate(some):
        if it == 'macro_rules' and some[at + 1] == '!':
            inside, all_ = some[at + 3][1], []; k = 0
            while k < len(inside):
                assert inside[k + 1] == '=>'; all_.append((parse(inside[k][1]), parse(inside[k + 2][1]))); k += 3 + (k + 3 < len(inside) and inside[k + 3] == ';')
            yield some[at + 2], all_
        elif isinstance(it, Group) and it[0] == '{' and at > 1 and some[at - 2] == 'mod': yield from rules(it[1])

@functools.cache
def whole(crate):
    """For each kernel of a crate its parameters with their types, all relations of its contract, and why none of them names the grid,
    if a comment `// No grid in the contract: ...` before the `launch_contract` says so. `// Any grid: ...` says that one block is
    enough in the directions that the contract doesn't name, because the kernel goes round. Last come the directions in which the launch gives
    only multiples of so many blocks, from comments like `// Multiples of 8 along y: ...`. A contract can't ask for that. After
    `// One group along y: ...` it is 0: the contract asks for the blocks of one group, and there may be more."""
    files, everywhere, found = {}, {}, {}
    for path in sorted(glob.glob(f'{HERE}/../../kernels/{crate}/src/**/*.rs', recursive=True)):
        with open(path) as file: files[path] = trees(file.read())
        everywhere |= dict(rules(files[path]))
    for some in files.values(): walk(some, everywhere | dict(rules(some)), found)
    return found

def kernels(crate):
    """The same with only the names of the parameters, and only the relations that name the grid."""
    return {name: ([it for it, _ in given], [it for it in dict.fromkeys(relations) if 'grid.' in it or 'writes_all_elems' in it], why, steps) for name, (given, relations, why, steps) in whole(crate).items()}

if __name__ == '__main__':
    for crate in sys.argv[1:]:
        for name, (_, relations, why, _) in sorted(kernels(crate).items()): print(crate, name, ', '.join(relations) or why or '-')
