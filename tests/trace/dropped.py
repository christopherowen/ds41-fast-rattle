"""Finds what the rules of `same/*.py` leave out of a launch of ds41-fast without a word:
dropped.py CPP_TRACE... [--more FOLDER]

A rule turns a launch of ds41-fast into the one that it has to be here. An argument that it unpacks and never looks at
is gone then, and the two lines are the same whatever its value is. So each number, pointer and template argument gets
other values here, one at a time. If a rule neither refuses one of these nor makes something else of it, nothing
compares the argument. A rule can say what it leaves out: `built_in` has the one value that a kernel here knows, which
is compared at every launch, `not_read` what the original doesn't read either, and `not_compared` what counts and can't
be compared.

It takes one launch for all that differ only in numbers of three digits or more and in the names of buffers, which is
two or three minutes for a rank. EVERY=1 takes each launch, which is far longer. A folder of `same` has more rules, as
in `compare.py`: a trace of the real ring needs `real`.
"""
import collections, copy, re, os, sys
import compare, ranks

# What it may find, and why.
KNOWN = {
    ('rt_dspark_bidir_attn_kernel', '(14)', '0'): "0 says there that all rows are kept, and so does their number",
    ('ds41_ring_reduce_rs_f32_to_bf16_direct_kernel', '(3)', '0'): "0 says there that the rows from the split on come "
        "right behind the others, and so does this place",
    ('ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel', '(2)', '0'): "the same",
}
NO_RULE = {
    'rt_row_fault_kernel': "only in `decode_grammar`, and the mover has no masks for grammars yet",
    'rt_lm_head_local_argmax_kernel': "only in `decode_grammar`, and in `decode_logits`, which no order asks for yet",
}

EVERY = 'EVERY' in os.environ
BUFFER, LONG = re.compile(r'(?<![\w.])[A-Za-z_][\w.\[\]]*(\+\d+)?'), re.compile(r'\d{3,}')

def others(text):
    """Other values of the same kind."""
    if text in ('true', 'false'): return ['false' if text == 'true' else 'true']
    if m := re.fullmatch(r'(\(.*\))?(-?\d+)([uUlL]*)', text):
        n = int(m[2])
        # The nearest one, then some that are multiples of what counts in tiles and pages, and then those far off.
        more = [n + 1, n + 64, n + 4096, n * 3 + 1048576, 2 * n, n // 2, 0, 1, 2, 3]
        return [(m[1] or '') + str(each) + m[3] for each in dict.fromkeys(more) if each != n]
    if re.fullmatch(r'-?[\d.]+(e[-+]?\d+)?|-?inf|nan', text): return ['0.123', '7.5']
    if compare.is_pointer(text):
        name, _, offset = text.partition('+')
        return [f'{name}+{int(offset or 0) + 65536}', '0']
    return []

class State:
    """What the rules remember between launches."""
    # These don't change after the rules are read.
    FIXED = {'launches', 'lines', 'renamed', 'hosts', 'renamed_there', 'mixed', 'tables', 'moved', 'said', 'needless'}

    def __init__(self, rules, modules):
        self.rules, self.modules, self.places = rules, modules, None

    def all(self):
        for module in self.modules:
            for name, value in vars(module).items():
                if isinstance(value, (dict, list, set)) and not name.startswith('__'):
                    yield (module.__name__, name), value
        for name, value in vars(self.rules).items():
            if name not in self.FIXED and not callable(value): yield ('same', name), value

    def look(self):
        return {where: copy.copy(value) for where, value in self.all()}

    def learn(self, before):
        """Only what has changed since `before` is state."""
        now = dict(self.all())
        self.places = {where for where in now if where not in before or before[where] != now[where]}

    def keep(self):
        return {where: copy.copy(value) for where, value in self.all() if where in self.places}

    def back(self, kept):
        for module in self.modules:
            for (where, name), value in kept.items():
                if where != module.__name__: continue
                it = vars(module)[name]
                if isinstance(it, list): it[:] = value
                else: it.clear(); it.update(value)
        for (where, name), value in kept.items():
            if where == 'same': setattr(self.rules, name, copy.copy(value))

def places(launch):
    """Each value of a launch: where it is, its text, and a function that gives the launch another one."""
    def template(i): return lambda l, v: l.template.__setitem__(i, v)
    def argument(i): return lambda l, v: l.arguments.__setitem__(i, v)
    def word(i, before, after): return lambda l, v: l.arguments.__setitem__(i, ''.join([*before, v, *after]))
    def field(what): return lambda l, v: setattr(l, what, v)
    for i, text in enumerate(launch.template): yield f'<{i}>', text, template(i)
    for i, text in enumerate(launch.arguments):
        if not text.startswith('{'): yield f'({i})', text, argument(i); continue
        parts = re.split(r'([^\s{}]+)', text)
        for j in range(1, len(parts), 2): yield f'({i}.{j // 2})', parts[j], word(i, parts[:j], parts[j + 1:])
    for what in 'grid', 'block', 'shared': yield what, getattr(launch, what) or '0', field(what)

def fresh(l):
    return compare.Launch(l.name, l.template[:], l.grid, l.block, l.shared, l.marks[:], l.arguments[:], l.stream)

def outcome(rule, l):
    """What a rule makes of a launch."""
    try: name, arguments = rule(l)
    except (ArithmeticError, AssertionError, LookupError, ValueError) as error:
        return 'refused', f'{type(error).__name__} {error}'[:200]
    return name, *map(tuple, (map(str, arguments), l.marks, l.before)), l.grid, l.block, l.shared or '0', l.stream

def left_out(launch, rule, state, before, result, after):
    """The places of a launch with the other values that make no difference there."""
    state.back(before)
    first = fresh(launch)
    outcome(rule, first)
    unread = {place if str(place).startswith('<') else f'({place})' for place in first.unread}
    for where, text, put in places(launch):
        if where in unread or re.sub(r'\.\d+\)', '.*)', where) in unread: continue
        values, same = others(text), []
        for value in values:
            state.back(before)
            changed = fresh(launch)
            put(changed, value)
            if outcome(rule, changed) == result and state.keep() == after: same.append(value)
        if same: yield where, text, 'any value' if same == values else ' '.join(same)

def check(path, folder, found, no_rule, refused):
    rules = compare.Rules(int(os.environ.get('RANK', 0)))
    modules = compare.load(rules, folder)
    state = State(rules, modules)
    trace = {}
    for phase, lines in compare.phases(path).items():
        lines = rules.left('cpp', lines, phase, collections.Counter())
        trace[phase] = [each for line in map(rules.here(phase), lines) if (each := compare.parse(line))]
    start = state.look()
    for phase, launches in trace.items():
        rules.phase = phase
        for _, launch in launches:
            if rule := rules.launches.get(launch.name): outcome(rule, fresh(launch))
    state.learn(start)
    state.back({where: value for where, value in start.items() if where in state.places})
    done, count = {}, 0
    for phase, launches in trace.items():
        rules.phase = phase
        for _, launch in launches:
            rule = rules.launches.get(launch.name)
            if not rule: no_rule[launch.name].add(phase); continue
            before, count = state.keep(), count + 1
            result = outcome(rule, fresh(launch))
            after = state.keep()
            if result[0] == 'refused': refused[launch.name, result[1]].add(phase); continue
            shape = [*launch.template, launch.grid, *launch.arguments]
            if not EVERY: shape = [BUFFER.sub('p', LONG.sub('#', each)) for each in shape]
            key = (launch.name, result[0], *shape)
            if key in done: continue
            done[key] = True
            for where, text, values in left_out(launch, rule, state, before, result, after):
                found[launch.name, where, result[0], values].add(text)
            state.back(after)
    return count, len(done)

def main():
    rank = ranks.each(together=True)
    os.environ['RANK'] = str(rank)
    found, no_rule, refused = (collections.defaultdict(set) for _ in range(3))
    count = tried = 0
    traces, folder = sys.argv[1:], None
    if '--more' in traces:
        i = traces.index('--more'); _, folder = traces[i:i + 2]; del traces[i:i + 2]
    for path in traces:
        more, some = check(path, folder, found, no_rule, refused)
        count, tried = count + more, tried + some
    bad = 0
    for (name, where, here, values), texts in sorted(found.items()):
        if (name, where, values) in KNOWN: continue
        bad += 1
        print(f'{name} {where} is {" or ".join(sorted(texts)[:6])}, and `{here}` is the same with {values}')
    for name, phases in sorted(no_rule.items()):
        if name in NO_RULE: continue
        bad += 1
        print(f'{name} has no rule, in {" ".join(sorted(phases))}')
    for (name, why), phases in sorted(refused.items()):
        bad += 1
        print(f'{name} is refused in {" ".join(sorted(phases))}: {why}')
    ranks.end(bad or not tried, f'{count} launches, {tried} of them tried with other values, and {bad} places left out')

if __name__ == '__main__': main()
