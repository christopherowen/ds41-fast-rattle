"""Compares what the mover asked of CUDA with what ds41-fast asked for the same work:
compare.py CPP_TRACE RUST_TRACE [--phase REGEX] [--show N] [--more FOLDER]

It does so for all four ranks, and `{rank}` in the names of the traces stands for each. A rule can ask for `same.rank`.

The phases that both have are compared line by line, in the order in which the host asked. What differs on purpose is
in `same/*.py`, each with a reason: how a launch looks here, and lines that only one of the two has. The folder FOLDER
of `same` has more of these, for traces that need them. Everything else is a difference, and the program fails. In a
phase whose order doesn't matter, only the buffers, streams and events that the mover has are compared, and the others
are counted. At the end it says which rules let something differ and how often, and which ones did nothing.

A buffer without a name in the trace of ds41-fast (`device12`), or a graph, is the one that stands in its place here, as
long as it is the same one each time.
"""
import collections, glob, importlib.util, itertools, os, re, sys, traceback
import ranks

HERE = os.path.dirname(os.path.abspath(__file__))

# Whether a launch has to have what the rules know to be built in. The launches of `tests/ptx` have other sizes, so
# whoever gives them to the rules runs with `python3 -O`, which leaves out all checks.
CHECKS = __debug__

class Launch:
    """A launch of ds41-fast, as the functions in `same/` get it."""
    def __init__(self, name, template, grid, block, shared, marks, arguments, stream):
        self.name, self.template, self.grid, self.block, self.shared = name, template, grid, block, shared
        self.marks, self.arguments, self.stream = marks, arguments, stream
        # What the rule says that nobody reads, which only `dropped.py` asks for.
        self.unread = []
        # Lines that are right before this launch here, and that ds41-fast doesn't have.
        self.before = []

    def __getitem__(self, i):
        return self.arguments[i]

    def number(self, i):
        return int(self.arguments[i], 0)

    def at(self, place):
        """What stands at a place: `14` is an argument, `'3.5'` a word of one that is a structure, `'3.*'` all of its
        words, and `'<2>'` a template argument.
        Else it is `'grid'`, `'block'` or `'shared'`."""
        if place in ('grid', 'block', 'shared'): return [getattr(self, place) or '0']
        if isinstance(place, int): return [self.arguments[place]]
        if place.startswith('<'): return [self.template[int(place[1:-1])]]
        i, _, word = place.partition('.')
        words = self.arguments[int(i)].strip('{}').split()
        return words if word == '*' else [words[int(word)]]

    def built_in(self, reason, places):
        """Arguments of ds41-fast that a kernel here doesn't have, since it only knows one value of each: `places` has
        these, or a set where several do the same."""
        if not CHECKS: return
        for place, wanted in places.items():
            wanted = {str(each) for each in (wanted if isinstance(wanted, (set, tuple)) else [wanted])}
            for found in self.at(place):
                if found not in wanted:
                    here = ' or '.join(sorted(wanted))
                    raise AssertionError(f'{self.name} has {found} at {place}, and here is {here} built in: {reason}')

    def not_read(self, reason, *places):
        """Arguments that ds41-fast's kernel doesn't read either when it is launched like this."""
        assert reason
        self.unread += places

    def not_compared(self, reason, *places):
        """Arguments that count, and that can't be compared."""
        self.not_read(reason, *places)

class Rules:
    """What `same/*.py` are given as `same`."""
    # A slice without elements. Its address means nothing.
    nothing = ('~', 0)
    # For how many rows the last sum in waves was begun. Only the rules for the real ring read it.
    rows_of_waves = None
    # The ring's memory. ds41-fast only says where it starts, and a kernel here gets all of it. This is what the
    # stand-ins have.
    ring_bytes = 65536

    def __init__(self, rank, shift=0):
        self.rank, self.shift = rank, shift
        self.launches, self.lines, self.renamed, self.hosts = {}, [], {}, []
        self.renamed_there = []
        self.mixed, self.tables, self.moved, self.said, self.needless = {}, {}, [], [], []
        self.places = {}
        self.always = []

    @property
    def checks(self): return CHECKS

    @staticmethod
    def digest(numbers): return digest(numbers)

    @staticmethod
    def why(reason):
        """The reason with the place of the rule."""
        assert reason
        rule = sys._getframe(2)
        return f'{os.path.relpath(rule.f_code.co_filename, HERE)}:{rule.f_lineno}: {reason}'

    def launch(self, name):
        """Marks a function that takes a `Launch` and returns the name and the arguments of the launch here. A slice is
        its buffer and then its length. `~` stands for any number, and `NAME+~` for any place in the buffer NAME. It
        may change `grid`, `block`, `shared`, `marks` and `stream` of what it is given."""
        def keep(function):
            assert name not in self.launches, name
            self.launches[name] = function
            return function
        return keep

    def every(self, reason, places, *names):
        """What `built_in` says, for all launches of these kernels."""
        self.always.append((reason, places, names))

    def only(self, side, pattern, reason, phases='.*', until='$^', since='^'):
        """Lines that only `cpp` or only `rust` has, in these phases, before the first line that matches `until`, and
        from the first one on that matches `since`."""
        assert side in ('cpp', 'rust')
        self.lines.append((side, re.compile(pattern), self.why(reason), re.compile(phases), re.compile(until),
                           re.compile(since)))

    def host(self, pattern, reason):
        """Pinned memory here, where ds41-fast copies from memory that isn't pinned."""
        self.hosts.append((re.compile(pattern), self.why(reason)))

    def line(self, pattern, here, reason):
        """How a line of ds41-fast that isn't a launch looks here, as in `re.sub`."""
        self.said.append((re.compile(pattern), here, self.why(reason)))

    def in_any_order(self, phase, reason):
        """A phase in which only the lines matter, and not their order."""
        self.mixed[phase] = self.why(reason)

    def table(self, buffer, reason):
        """A table whose numbers are in the trace. ds41-fast sends them in other pieces, at other times, or once more.
        After each phase, all that either has sent in it has to be the same on the GPU."""
        self.tables[buffer] = self.why(reason)

    def waited(self, events, reason):
        """Events that only make a stream wait for what it has waited for already. `needless` checks that this is so
        each time, and where it isn't, the lines are compared."""
        self.needless.append((re.compile(events), self.why(reason)))

    def anywhere(self, pattern, reason, phases='.*'):
        """Lines that may come at another place of the same phase."""
        self.moved.append((re.compile(pattern), self.why(reason), re.compile(phases)))

    def name(self, cpp, rust, offset=0, phases=None):
        """A buffer, stream or event that has another name here, or is a part of another one from `offset` on. If that
        is so only in some phases, this goes before what holds for all."""
        if phases: self.renamed_there.append((re.compile(phases), cpp, (rust, offset)))
        else: self.renamed[cpp] = rust, offset

    @staticmethod
    def over(number, each):
        """How often `each` is in a number of ds41-fast. A kernel here that counts in other units can't say the rest."""
        times, rest = divmod(int(number), each)
        assert rest == 0 or not CHECKS, f'{number} is no multiple of {each}'
        return times

    def place(self, name, pointer):
        """Where ds41-fast has what is called `name` here, if it has no name there. It has to be there each time."""
        before = self.places.setdefault(name, pointer)
        assert pointer == before or not CHECKS, f'{name} was at {before} before, and is at {pointer}'

    def here(self, phase):
        """What renames the buffers of a line of ds41-fast in this phase."""
        there = {cpp: rust for phases, cpp, rust in self.renamed_there if phases.fullmatch(phase)}
        def other(m):
            name, offset = there.get(m[1]) or self.renamed.get(m[1], (m[1], 0))
            offset += int(m[2] or 0)
            return name + (f'+{offset}' if offset else '')
        return lambda line: re.sub(r'\b([A-Za-z_][\w.\[\]]*)(?:\+(\d+)\b)?', other, line)

    def left(self, side, lines, phase, used):
        """The lines that `only` leaves."""
        later = [rule for rule in self.lines if rule[0] == side and rule[3].fullmatch(phase)]
        found = []
        for line in lines:
            if later:
                found += [rule for rule in later if rule[5].search(line)]
                later = [rule for rule in later if rule not in found]
            found = [rule for rule in found if not rule[4].search(line)]
            reason = next((rule[2] for rule in found if rule[1].search(line)), None)
            if reason: used[side, reason] += 1
            else: yield line

def digest(numbers):
    """What `digest` in `recorder.cpp` says of the bytes that a copy brings, for an even number of `u32`."""
    total = 14695981039346656037
    # Its last word is always a zero.
    for low, high in zip([*numbers[::2], 0], [*numbers[1::2], 0]):
        total = (total ^ (high << 32 | low)) * 1099511628211 % 2**64
        total ^= total >> 29
    return f'{(total ^ total >> 32) % 2**32:08x}'

def split(text):
    """Arguments at the commas that are in no brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in '({[<') - (c in ')}]>')
        if c == ',' and depth == 0: parts.append(text[start:i].strip()); start = i + 1
    return parts + [text[start:].strip()] if text.strip() else []

LAUNCH = re.compile(r'((?:[|>] )?)launch (.*?) grid (\S+) block (\S+)(?: shared (\d+))?((?: overlaps| signals \S+)*) '
                    r'\((.*)\) on (\S+)$')

# What launches have at their end since v0.19.0: how many template arguments there were before, and the new one, and the same
# for the other arguments. Four nodes always give it this value. It is for the offload to disk, for how many nodes there are,
# or a hint for the cache of a single one. The rules get the launch without it.
SINCE = {
    'ds41_ring_stage_tx_alltoall_bytes_kernel': (0, '4', None, None),
    'ds41_ring_unpack_alltoall_bytes_kernel': (0, '4', None, None),
    'rt_mhc_p21b_128t_kernel': (3, '0', None, None),
    'rt_csa2_write_compressed_pool_kernel': (0, 'false', None, None),
    'rt_prefill_moe_w2_p24a_kernel': (9, 'false', None, None),
    'rt_prefill_moe_w1w3_p24d_384t_kernel': (3, 'false', None, None),
    'rt_prefill_moe_w1w3_p24d_ws_kernel': (3, 'false', None, None),
    'rt_prefill_moe_w1w3_pipe_kernel': (1, 'false', 18, '0'),
    'rt_router_topk6_canonical_kernel': (None, None, 13, '0'),
    'rt_router_topk6_pack_csr_fused_kernel': (None, None, 18, '0'),
    'rt_moe_pack_csr_kernel': (None, None, 15, '0'),
    'dspark_markov_asym_p17f_part_kernel': (9, 'false', 29, '0x7fffffff'),
}

def parse(line):
    m = LAUNCH.match(line)
    if not m: return None
    name, _, template = m[2].partition('<')
    template, arguments = split(template[:-1]), split(m[7])
    if name in SINCE:
        parameters, parameter, count, last = SINCE[name]
        for given, before, wanted in ((template, parameters, parameter), (arguments, count, last)):
            # With another value it stays, and then the rule for this kernel doesn't expect it.
            if before is not None and len(given) == before + 1 and given[-1] == wanted: del given[-1]
    return m[1], Launch(name, template, m[3], m[4], m[5], m[6].split(), arguments, m[8])

def phases(path):
    found, name = collections.OrderedDict(), ''
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('== '): name = line[3:]; found[name] = []
        elif name: found[name].append(line)
    return found

def shift(cpp):
    """By how much the numbers of the buffers without a name are higher than without sorted memory, which takes some more
    before the weights are there. The first one after these has number 10 without it."""
    for line in cpp.get('load', ()):
        first = re.fullmatch(r'allocate device device(\d+) 884736', line)
        if first: return int(first[1]) - 10
    return 0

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

def load(rules, more=None):
    """Runs the files with the rules, and gives their modules."""
    modules = []
    for path in sorted(glob.glob(HERE + '/same/*.py')) + sorted(glob.glob(f'{HERE}/same/{more}/*.py') if more else []):
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        module = importlib.util.module_from_spec(spec)
        module.same = rules
        spec.loader.exec_module(module)
        modules.append(module)
    for reason, places, names in rules.always:
        for name in names:
            def checked(l, rule=rules.launches[name], reason=reason, places=places):
                l.built_in(reason, places)
                return rule(l)
            rules.launches[name] = checked
    return modules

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
    rules, names = Rules(rank, shift(cpp)), ported(HERE + '/../../kernels')
    load(rules, options['--more'])

    used, loose, left_open, unnamed, back = *(collections.Counter() for _ in range(3)), {}, {}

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

    def follow(trace, buffer):
        """For each phase: the numbers in this buffer after it, those sent in it, and how many copies did that.
        These are gone from the trace."""
        change = re.compile(rf'(copy|fill)(?:-async)? (h2d |d2d )?{buffer}(?:\+(\d+))?(?: <-)? (\S+) (\d+)'
                            r'(?: = pages (.*?))?(?: on \S+)?')
        has, after = {}, {}
        for phase, lines in trace.items():
            sent, rest = {}, []
            for line in lines:
                found = change.fullmatch(line)
                if not found: rest.append(line); continue
                how, where, start, value, bytes, pages = found.groups()
                words = range(int(start or 0) // 4, (int(start or 0) + int(bytes)) // 4)
                if where == 'h2d ':
                    runs = [(each + '*1').split('*')[:2] for each in pages.split()]
                    sent.update(zip(words, [int(first) + i for first, count in runs for i in range(int(count))]))
                    has.update((word, sent[word]) for word in words)
                    continue
                rest.append(line)
                # Nothing is there after 255, and what comes from another buffer isn't known.
                for word in words if len(words) < len(has) else [word for word in has if word in words]:
                    if how == 'fill' and value == '255': has.pop(word, None)
                    else: has[word] = None
            after[phase] = dict(has), sent, len(lines) - len(rest)
            trace[phase] = rest
        return after

    def needless(trace, events, reason):
        """Takes the steps with these events out of a trace that change nothing."""
        # How much each stream has done, how much of it each other one has waited for, and what an event stands for.
        done, seen, stands = collections.Counter(), collections.defaultdict(collections.Counter), {}
        for phase, lines in trace.items():
            gone = {}
            for i, line in enumerate(lines):
                # The steps of a graph count when it runs, and not when it is made.
                found = re.fullmatch(r'(?:> )?(?:(record|wait) (\S+)|[^|].*) on (\S+)', line)
                if not found: continue
                how, event, stream = found.groups()
                if how == 'record': stands[event] = i, stream, done[stream], seen[stream].copy()
                elif how == 'wait' and event in stands:
                    at, other, count, more = stands[event]
                    if events.fullmatch(event) and lines[at] == f'record {event} on {other}':
                        gone[at] = gone.get(at, True) and seen[stream][other] >= count
                        gone[i] = gone[at]
                    seen[stream] |= more | collections.Counter({other: count})
                else: done[stream] += 1
            used['both', reason] += sum(gone.values())
            trace[phase] = [line for i, line in enumerate(lines) if not gone.get(i)]

    def tables(phase):
        """The numbers that are not the same in both."""
        for buffer, reason in rules.tables.items():
            (has, sent, some), (here, too, others) = (told[buffer][side][phase] for side in ('cpp', 'rust'))
            used['both', reason] += some + others
            for word in sorted(sent.keys() | too.keys()):
                # What was sent counts, also if the pass itself took it out again when it had run.
                a, b = sent.get(word, has.get(word, -1)), too.get(word, here.get(word, -1))
                if a != b and a is not None: yield f'{buffer}+{4 * word} = ' + '{}', a, b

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
        """How a line of ds41-fast looks here, as one line or more, and if only the buffers of a launch are compared,
        since it has no rule."""
        found = parse(line)
        if not found:
            for pattern, there, reason in rules.said:
                line, count = pattern.subn(there, line)
                if count: used['both', reason] += 1
            return [(line, False)]
        captured, launch = found
        rule = rules.launches.get(launch.name)
        if rule:
            try: name, arguments = rule(launch)
            except (ArithmeticError, AssertionError, LookupError, ValueError) as error:
                # It counts as a difference.
                at = [it for it in traceback.extract_tb(error.__traceback__) if '/same/' in it.filename][-1]
                why = f' ({error})' if isinstance(error, AssertionError) and launch.name in str(error) else ''
                where = f'{os.path.basename(at.filename)}:{at.lineno}'
                return [(f'the rule at {where} does not expect{why}: {line}', False)]
            # The trace of the mover has a bool as a number.
            arguments = [{'true': '1', 'false': '0'}.get(str(a), str(a)) for a in arguments]
        else:
            loose[launch.name] += 1
            name, arguments = '/'.join(sorted(names.get(launch.name, ['?' + launch.name]))), launch.arguments
            arguments = [a for each in arguments for a in each.strip('{}').split() if is_pointer(a)]
        shared = f' shared {launch.shared}' if launch.shared and launch.shared != '0' else ''
        marks = ''.join(' ' + mark for mark in launch.marks)
        line = (f'{captured}launch {name} grid {launch.grid} block {launch.block}{shared}{marks} '
                f'({", ".join(arguments)}) on {launch.stream}')
        return [(each, False) for each in launch.before] + [(line, not rule)]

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
        pattern = ''.join(r'([\w.\[\]]+)' if i % 2 else re.escape(p).replace(re.escape('+~'), r'(?:\+\d+)?')
                          .replace(re.escape('~'), r'\d+') for i, p in enumerate(x))
        m = re.fullmatch(pattern, y)
        if not m: return False
        for mine, its in zip(x[1::2], m.groups()):
            if unnamed.get(mine, its) != its or back.get(its, mine) != mine: return False
        for mine, its in zip(x[1::2], m.groups()):
            unnamed[mine], back[its] = its, mine
            if a.startswith('free '): del unnamed[mine], back[its]
        if '~' in a.replace('~, 0', ''): left_open[a.partition('launch ')[2].partition(' ')[0] or a] += 1
        return True

    for events, reason in rules.needless:
        for trace in cpp, rust: needless(trace, events, reason)
    told = {buffer: {'cpp': follow(cpp, buffer), 'rust': follow(rust, buffer)} for buffer in rules.tables}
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
        rules.phase = phase
        theirs = [*map(rules.here(phase), rules.left('cpp', cpp[phase], phase, used))]
        lines = [hosted(line) for line in rules.left('rust', lines, phase, used)]
        theirs = [each for line in theirs for each in here(line)]
        for text, a, b in tables(phase): theirs.append((text.format(a), False)); lines.append(text.format(b))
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
    # A rule that lets more through than its reason says shows here.
    for (side, reason), count in sorted(used.items(), key=lambda each: each[0][::-1]):
        print(f'{reason} ({side}, {count})')
    every = {rule[2] for rule in rules.lines} | {each[-1] for each in rules.hosts + rules.said}
    every |= {reason for _, reason, _ in rules.moved} | {*rules.mixed.values(), *rules.tables.values()}
    every |= {reason for _, reason in rules.needless}
    if not options['--phase']:
        for reason in sorted(every - {reason for _, reason in used}): print(f'{reason} (nothing did)')
    for name, count in left_open.most_common():
        print(f'with a number that ds41-fast does not say: {name}, {count} times')
    for name, count in loose.most_common(): print(f'compared without lengths and numbers: {name}, {count} times')
    ranks.end(wrong or not compared, f'{compared} lines are the same'
              + f' in the phases {options["--phase"]}' * (options['--phase'] is not None))

if __name__ == '__main__': main()
