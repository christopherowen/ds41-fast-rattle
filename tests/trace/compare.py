"""Compares what the mover asked of CUDA with what ds41-fast asked for the same work:
compare.py CPP_TRACE RUST_TRACE [--phase REGEX] [--show N] [--more FOLDER]

It does so for all four ranks, and `{rank}` in the names of the traces stands for each. A rule can ask for `same.rank`.

The phases that both have are compared line by line, in the order in which the host asked. What differs on purpose is
in `same/*.py`, each with a reason: how a launch looks here, and lines that only one of the two has. The folder FOLDER
of `same` has more of these, for traces that need them. Everything else is a difference, and the program fails. As long
as only a part of a phase is ported, `same.covers` says which lines of ds41-fast are. In a phase whose order doesn't
matter, only the buffers, streams and events that the mover has are compared, and the others are counted.

A buffer without a name in the trace of ds41-fast (`device12`), or a graph, is the one that stands in its place here, as
long as it is the same one each time.
"""
import collections, glob, importlib.util, itertools, os, re, sys, traceback
import ranks

HERE = os.path.dirname(os.path.abspath(__file__))

class Launch:
    """A launch of ds41-fast, as the functions in `same/` get it."""
    def __init__(self, name, template, grid, block, shared, marks, arguments, stream):
        self.name, self.template, self.grid, self.block, self.shared = name, template, grid, block, shared
        self.marks, self.arguments, self.stream = marks, arguments, stream

    def __getitem__(self, i):
        return self.arguments[i]

    def number(self, i):
        return int(self.arguments[i], 0)

class Rules:
    """What `same/*.py` are given as `same`."""
    # A slice without elements. Its address means nothing.
    nothing = ('~', 0)

    def __init__(self, rank):
        self.rank = rank
        self.launches, self.lines, self.renamed, self.hosts = {}, [], {}, []
        self.renamed_there = []
        self.mixed, self.covered, self.moved, self.said = {}, [], [], []

    def launch(self, name):
        """Marks a function that takes a `Launch` and returns the name and the arguments of the launch here. A slice is
        its buffer and then its length. It may change `grid`, `block`, `shared`, `marks` and `stream` of what it is
        given."""
        def keep(function):
            assert name not in self.launches, name
            self.launches[name] = function
            return function
        return keep

    def only(self, side, pattern, reason, phases='.*'):
        """Lines that only `cpp` or only `rust` has."""
        assert side in ('cpp', 'rust') and reason
        self.lines.append((side, re.compile(pattern), reason, re.compile(phases)))

    def host(self, pattern, reason):
        """Pinned memory here, where ds41-fast copies from memory that isn't pinned."""
        self.hosts.append((re.compile(pattern), reason))

    def line(self, pattern, here, reason):
        """How a line of ds41-fast that isn't a launch looks here, as in `re.sub`."""
        self.said.append((re.compile(pattern), here, reason))

    def in_any_order(self, phase, reason):
        """A phase in which only the lines matter, and not their order."""
        self.mixed[phase] = reason

    def covers(self, phases, lines, until=None):
        """Which lines of ds41-fast are ported in phases of which only parts are. All rules for a phase count together.
        `until` ends this one at the first line that matches."""
        self.covered.append((re.compile(phases), re.compile(lines), until and re.compile(until)))

    def anywhere(self, pattern, reason, phases='.*'):
        """Lines that may come at another place of the same phase."""
        self.moved.append((re.compile(pattern), reason, re.compile(phases)))

    def name(self, cpp, rust, offset=0, phases=None):
        """A buffer, stream or event that has another name here, or is a part of another one from `offset` on. If that
        is so only in some phases, this goes before what holds for all."""
        if phases: self.renamed_there.append((re.compile(phases), cpp, (rust, offset)))
        else: self.renamed[cpp] = rust, offset

def split(text):
    """Arguments at the commas that are in no brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in '({[<') - (c in ')}]>')
        if c == ',' and depth == 0: parts.append(text[start:i].strip()); start = i + 1
    return parts + [text[start:].strip()] if text.strip() else []

LAUNCH = re.compile(r'((?:[|>] )?)launch (.*?) grid (\S+) block (\S+)(?: shared (\d+))?((?: overlaps| signals \S+)*) '
                    r'\((.*)\) on (\S+)$')

def parse(line):
    m = LAUNCH.match(line)
    if not m: return None
    name, _, template = m[2].partition('<')
    return m[1], Launch(name, split(template[:-1]), m[3], m[4], m[5], m[6].split(), split(m[7]), m[8])

def phases(path):
    found, name = collections.OrderedDict(), ''
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('== '): name = line[3:]; found[name] = []
        elif name: found[name].append(line)
    return found

def is_pointer(argument):
    return re.match(r'[A-Za-z_]', argument) and argument not in ('null', 'nan', 'inf', 'true', 'false')

def ported(crates):
    """The names here of each kernel of ds41-fast, from the lists of the crates."""
    names = collections.defaultdict(set)
    for path in glob.glob(crates + '/*/kernels.txt'):
        for line in open(path):
            if line.startswith('#') or not line.strip(): continue
            _, name, what = line.split(None, 2)
            if not what.startswith('ported'): continue
            for each in re.findall(r'[\w:{},]*[\w}]', re.sub(r'\([^()]*\)', '', what[len('ported'):])):
                for choice in itertools.product(*(p[1:-1].split(',') if p.startswith('{') else [p]
                                                  for p in re.split(r'(\{[^}]*\})', each))):
                    names[name].add(''.join(choice).split('::')[-1])
    return names

def main():
    rank = ranks.each(together=True)
    words = sys.argv[1:]
    options = {'--phase': None, '--show': '20', '--more': None}
    for option in options:
        if option in words:
            at = words.index(option)
            options[option] = words[at + 1]
            del words[at:at + 2]
    cpp, rust = map(phases, words)
    rules, names = Rules(rank), ported(HERE + '/../../kernels')
    more = glob.glob(f"{HERE}/same/{options['--more']}/*.py") if options['--more'] else []
    for path in sorted(glob.glob(HERE + '/same/*.py')) + sorted(more):
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        module = importlib.util.module_from_spec(spec)
        module.same = rules
        spec.loader.exec_module(module)

    used, loose, unnamed, back = collections.Counter(), collections.Counter(), {}, {}

    def keep(side, line, phase):
        for which, pattern, reason, phases in rules.lines:
            if which == side and pattern.search(line) and phases.fullmatch(phase): used[side, reason] += 1; return False
        return True

    def name(line):
        """The buffer, stream or event that a line is about."""
        words = line.split()
        return words[2] if words[0] in ('allocate', 'copy', 'copy-async') else words[1]

    def hosted(line):
        if not line.startswith('copy'): return line
        for pattern, reason in rules.hosts:
            line, count = pattern.subn('host', line)
            if count: used['rust', reason] += 1
        return line

    def renamed(line):
        def other(m):
            name, offset = renamed_here.get(m[1]) or rules.renamed.get(m[1], (m[1], 0))
            offset += int(m[2] or 0)
            return name + (f'+{offset}' if offset else '')
        return re.sub(r'\b([A-Za-z_][\w.\[\]]*)(?:\+(\d+)\b)?', other, line)

    def ported_lines(phase, lines):
        """Those that `covers` names, or all if it says nothing about the phase."""
        found = [rule for rule in rules.covered if rule[0].fullmatch(phase)]
        if not found: return lines
        chosen = set()
        for _, pattern, until in found:
            for i, line in enumerate(lines):
                if until and until.search(line): break
                if pattern.search(line): chosen.add(i)
        return [lines[i] for i in sorted(chosen)]

    def move(lines, others):
        """Takes out of both what may come anywhere and is in both."""
        for pattern, reason, phases in rules.moved:
            if not phases.fullmatch(phase): continue
            left = collections.Counter(line for line in lines if pattern.search(line))
            left &= collections.Counter(line for line, _ in others if pattern.search(line))
            used['both', reason] += sum(left.values())
            for which, text in (lines, lambda each: each), (others, lambda each: each[0]):
                out, kept = left.copy(), []
                for each in which:
                    if out[text(each)]: out[text(each)] -= 1
                    else: kept.append(each)
                which[:] = kept
            yield sum(left.values())

    def here(line):
        """How a line of ds41-fast looks here. Without a rule for a launch, only its buffers are compared."""
        found = parse(line)
        if not found:
            for pattern, there, reason in rules.said:
                line, count = pattern.subn(there, line)
                if count: used['both', reason] += 1
            return line, False
        captured, launch = found
        rule = rules.launches.get(launch.name)
        if rule:
            try: name, arguments = rule(launch)
            except (AssertionError, LookupError, ValueError) as error:
                # It counts as a difference.
                at = traceback.extract_tb(error.__traceback__)[-1]
                return f'the rule at {os.path.basename(at.filename)}:{at.lineno} does not expect: {line}', False
            # The trace of the mover has a bool as a number.
            arguments = [{'true': '1', 'false': '0'}.get(str(a), str(a)) for a in arguments]
        else:
            loose[launch.name] += 1
            name, arguments = '/'.join(sorted(names.get(launch.name, ['?' + launch.name]))), launch.arguments
            arguments = [a for each in arguments for a in each.strip('{}').split() if is_pointer(a)]
        shared = f' shared {launch.shared}' if launch.shared and launch.shared != '0' else ''
        marks = ''.join(' ' + mark for mark in launch.marks)
        return (f'{captured}launch {name} grid {launch.grid} block {launch.block}{shared}{marks} '
                f'({", ".join(arguments)}) on {launch.stream}'), not rule

    def same(a, b, is_loose):
        if is_loose:
            found, wanted = parse(b), parse(a)
            if not found or found[1].name not in wanted[1].name.split('/'): return False
            b = b.replace(f'launch {found[1].name} ', f'launch {wanted[1].name} ', 1)
            buffers = filter(is_pointer, found[1].arguments)
            b = b.replace(f'({", ".join(found[1].arguments)})', f'({", ".join(buffers)})')
        if a == b: return True
        # Now only names that ds41-fast doesn't have may differ, graphs, and the addresses of empty slices.
        x, y = re.split(r'(\b(?:device|graph)\d+\b)', a), b
        pattern = ''.join(r'([\w.\[\]]+)' if i % 2 else re.escape(p).replace(re.escape('~'), r'\d+')
                          for i, p in enumerate(x))
        m = re.fullmatch(pattern, y)
        if not m: return False
        for mine, its in zip(x[1::2], m.groups()):
            if unnamed.get(mine, its) != its or back.get(its, mine) != mine: return False
        for mine, its in zip(x[1::2], m.groups()):
            unnamed[mine], back[its] = its, mine
            if a.startswith('free '): del unnamed[mine], back[its]
        return True

    wrong = compared = 0
    show = int(options['--show'])
    for side, trace in ('ds41-fast', cpp), ('the mover', rust):
        # Each says this when it has done everything.
        if 'stop' not in trace:
            print(f'{side} ended early, in {next(reversed(trace), "no phase")}')
            wrong += 1
    for side, trace, other in ('ds41-fast', cpp, rust), ('the mover', rust, cpp):
        print(f'phases that only {side} has, not compared: {" ".join(sorted(trace.keys() - other.keys()))}')
    for phase, lines in rust.items():
        if phase not in cpp or options['--phase'] and not re.fullmatch(options['--phase'], phase): continue
        renamed_here = {cpp: rust for phases, cpp, rust in rules.renamed_there if phases.fullmatch(phase)}
        rules.phase = phase
        theirs = [renamed(line) for line in ported_lines(phase, cpp[phase]) if keep('cpp', line, phase)]
        lines = [hosted(line) for line in lines if keep('rust', line, phase)]
        theirs = [here(line) for line in theirs]
        if phase in rules.mixed:
            there = {name(line) for line in rust[phase] if re.match('allocate|make|launch', line)}
            missing = {name(line) for line, _ in theirs if re.match('allocate|make', line)} - there
            print(f'{phase}: {len(missing)} buffers, streams and events of ds41-fast are not here')
            theirs = [(line, loose) for line, loose in theirs
                      if name(line).partition('+')[0] in there and not line.startswith('finish ')]
            left = collections.Counter(line for line, _ in theirs)
            lines = [line for line in lines if not line.startswith('finish ')]
            left.subtract(lines)
            used['both', rules.mixed[phase]] += len(theirs)
            compared += len(theirs) - sum(max(count, 0) for count in left.values())
            theirs = [(line, False) for line, count in sorted(left.items()) for _ in range(count)]
            lines = [line for line, count in sorted(left.items()) for _ in range(-count)]
            # These may still be the same but for what the rules leave open.
            for line, _ in theirs[:]:
                found = next((other for other in lines if same(line, other, False)), None)
                if found is None: continue
                theirs.remove((line, False))
                lines.remove(found)
                compared += 1
        else: compared += sum(move(lines, theirs))
        i = j = bad = 0
        while i < len(theirs) or j < len(lines):
            if i < len(theirs) and j < len(lines) and same(theirs[i][0], lines[j], theirs[i][1]):
                i, j, compared = i + 1, j + 1, compared + 1
                continue
            # Look for the nearest place where both go on alike.
            di, dj = next(((a, d - a) for d in range(1, 40) for a in range(d + 1)
                           if i + a < len(theirs) and j + d - a < len(lines)
                           and same(theirs[i + a][0], lines[j + d - a], theirs[i + a][1])),
                          (len(theirs) - i, len(lines) - j))
            for text, _ in theirs[i:i + di]:
                bad += 1
                if wrong + bad <= show: print(f'{phase}: - {text}')
            for text in lines[j:j + dj]:
                bad += 1
                if wrong + bad <= show: print(f'{phase}: + {text}')
            i, j = i + di, j + dj
        print(f'{phase}: {len(theirs)} lines of ds41-fast, {len(lines)} here, {bad} differ')
        wrong += bad
    for (side, reason), count in sorted(used.items()): print(f'{side}, {count} lines: {reason}')
    for name, count in loose.most_common(): print(f'compared without lengths and numbers: {name}, {count} times')
    ranks.end(wrong or not compared, f'{compared} lines are the same'
              + f' in the phases {options["--phase"]}' * (options['--phase'] is not None))

main()
