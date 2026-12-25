"""Finds what the rules of `same/*.py` leave out of a launch of ds41-fast without a word: dropped.py CPP_TRACE...

A rule turns a launch of ds41-fast into the one that it has to be here. An argument that it unpacks and never looks at
is gone then, and the two lines are the same whatever its value is. So each number, pointer and template argument gets
other values here, one at a time. If the rule neither refuses any of these nor makes something else of them, nothing
compares the argument.
"""
import collections, copy, os, re, sys
import compare

QUICK = 'QUICK' in os.environ

def others(text):
    """Other values of the same kind."""
    if text in ('true', 'false'): return ['false' if text == 'true' else 'true']
    if m := re.fullmatch(r'(\(.*\))?(-?\d+)([uUlL]*)', text):
        n = int(m[2])
        # 1 is the nearest one, the next ones stay multiples of what counts in tiles and pages, the last ones are far off.
        more = [n + 1, n + 64, n + 4096, n * 3 + 1048576, 2 * n, n // 2, 0, 1, 2, 3]
        return [(m[1] or '') + str(each) + m[3] for each in dict.fromkeys(more) if each != n]
    if re.fullmatch(r'-?[\d.]+(e[-+]?\d+)?|-?inf|nan', text): return ['0.123', '7.5']
    if compare.is_pointer(text):
        name, _, offset = text.partition('+')
        return [f'{name}+{int(offset or 0) + 65536}', '0']
    return []

class State:
    """What the rules remember between launches."""
    def __init__(self, rules, modules):
        self.rules, self.modules = rules, modules
        self.fixed = {'launches', 'lines', 'renamed', 'hosts', 'renamed_there', 'mixed', 'tables', 'moved', 'said', 'needless'}
        self.places = None

    def all(self):
        for module in self.modules:
            for name, value in vars(module).items():
                if isinstance(value, (dict, list, set)) and not name.startswith('__'): yield (module.__name__, name), value
        for name, value in vars(self.rules).items():
            if name not in self.fixed and not callable(value): yield ('same', name), value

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
                if where != module.__name__ : continue
                it = vars(module)[name]
                if isinstance(it, list): it[:] = value
                else: it.clear(); it.update(value)
        for (where, name), value in kept.items():
            if where == 'same': setattr(self.rules, name, copy.copy(value))

def places(launch):
    """Each value of a launch: where it is, its text, and a function that gives the launch another one."""
    def put(i, make): return lambda l, v: l.arguments.__setitem__(i, make(v))
    for i, text in enumerate(launch.template):
        yield f'<{i}>', text, lambda l, v, i=i: l.template.__setitem__(i, v)
    for i, text in enumerate(launch.arguments):
        if text.startswith('{'):
            parts = re.split(r'([^\s{}]+)', text)
            for j in range(1, len(parts), 2):
                yield f'({i}.{j // 2})', parts[j], put(i, lambda v, parts=parts, j=j: ''.join([*parts[:j], v, *parts[j + 1:]]))
        else: yield f'({i})', text, put(i, lambda v: v)
    for what in 'grid', 'block', 'shared': yield what, getattr(launch, what) or '0', lambda l, v, what=what: setattr(l, what, v)

def fresh(l):
    return compare.Launch(l.name, l.template[:], l.grid, l.block, l.shared, l.marks[:], l.arguments[:], l.stream)

def outcome(rule, l):
    try: name, arguments = rule(l)
    except Exception as error: return 'refused', f'{type(error).__name__} {error}'[:200]
    return name, tuple(map(str, arguments)), l.grid, l.block, l.shared or '0', tuple(l.marks), l.stream

def check(path, rules, modules, found, phase_of, unruled, wrong):
    state = State(rules, modules)
    trace = {phase: [line for line in map(rules.here(phase), rules.left('cpp', lines, phase, collections.Counter())) if 'launch ' in line]
             for phase, lines in compare.phases(path).items()}
    start = state.look()
    for phase, lines in trace.items():
        rules.phase = phase
        for line in lines:
            if (it := compare.parse(line)) and (rule := rules.launches.get(it[1].name)): outcome(rule, it[1])
    state.learn(start)
    state.back({where: value for where, value in start.items() if where in state.places})
    done = {}
    for phase, lines in trace.items():
        rules.phase = phase
        for line in lines:
            it = compare.parse(line)
            if not it: continue
            launch = it[1]
            rule = rules.launches.get(launch.name)
            if not rule: unruled[launch.name] += 1; continue
            before = state.keep()
            key = (launch.name, *launch.template, *(re.sub(r'(?<![\w.])[A-Za-z_][\w.\[\]]*(\+\d+)?', 'p', re.sub(r'\d{3,}', '#', a)) for a in launch.arguments), launch.grid if QUICK else line, str(before) if not QUICK else '')
            result = outcome(rule, fresh(launch))
            after = state.keep()
            if result[0] in ('refused', '?'): wrong[launch.name, result[:2]] += 1; continue
            if key not in done:
                done[key] = []
                first = fresh(launch)
                state.back(before)
                outcome(rule, first)
                unread = {f'({place})' if '<' not in str(place) else place for place in first.unread}
                for where, text, put in places(launch):
                    if where in unread or re.sub(r'\.\d+\)', '.*)', where) in unread: continue
                    left = []
                    values = others(text)
                    for value in values:
                        state.back(before)
                        changed = fresh(launch)
                        put(changed, value)
                        if outcome(rule, changed) == result and state.keep() == after: left.append(value)
                    if left: done[key].append((where, tuple(left), len(left) == len(values)))
                state.back(after)
            if not done[key]: continue
            texts = {where: text for where, text, _ in places(launch)}
            for where, left, whole in done[key]:
                found[launch.name, where, result[0], whole or left][texts[where]] += 1
                phase_of[launch.name, where, texts[where]].add(phase)

def load(rank):
    rules = compare.Rules(rank)
    return rules, compare.load(rules)

if __name__ == '__main__':
    found, phase_of = collections.defaultdict(collections.Counter), collections.defaultdict(set)
    unruled, wrong = collections.Counter(), collections.Counter()
    rules, modules = load(int(os.environ.get('RANK', 0)))
    for path in sys.argv[1:]: check(path, rules, modules, found, phase_of, unruled, wrong)
    for whole in True, False:
        print('== nothing compares' if whole else '== some other values pass')
        for (name, where, here, all), values in sorted(found.items()):
            if (all is True) != whole: continue
            say = ', '.join(f'{v} {c}x' for v, c in values.most_common(6)) + (f' and {len(values) - 6} more' if len(values) > 6 else '')
            print(f'{name} {where}: {here}: {len(values)} values: {say}' + (f' <- {" ".join(all)}' if all is not True else ''))
    print('== without a rule:', dict(unruled))
    print('== refused:', dict(wrong))
