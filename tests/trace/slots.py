"""Looks for writes into a slot of the ring that another rank may still read:
slots.py TRACE [--show N], with `{rank}` in the name of the trace

The ring has three slots, so operation s + 3 lands where s was. A rank waits until its own cards have read what it
sends, but nothing tells it that the others have taken what they got. That has to follow from what it waited for in
between. This program checks it for each operation of a trace, with the kernels of all four ranks and their CPU threads.
The trace is one with the real ring, as `real.sh` makes, of the mover or of ds41-fast. Launches of ds41-fast are read by
the rules in `same/`.

For each launch it works out what has ended for certain before it starts, whatever else is slow: what its stream has
done, what events and the host have waited for, and what other ranks had to do so that something of theirs arrives. The
rules are those of `mover-ring/src/serve.rs`, through a switch. With cables a thread waits for more, and never for less.
In particular, it is only done with a band that goes in pairs once this rank's kernels have added the partner's numbers.

Pieces above 512 KiB are only written once the other side has said that it has begun the same operation. Where nothing
else keeps them apart, the program says which kernels these are, and how small the smallest piece was: the same with
fewer rows would be wrong, unless the engine then does it differently.

A kernel waits until a flag has the number of its operation, or a higher one. The program also counts the waits that
could end with a higher one, since the flag of s + 3 is that of s. In a trace without an early write there are none. So
a higher number is never right.

What it takes for granted: a kernel that may start before the one in front of it has ended waits for that end before it
touches the ring. `slots_test.py` checks this program.
"""
import collections, glob, importlib.util, os, re, sys
import compare

HERE = os.path.dirname(os.path.abspath(__file__))
RANKS, SLOTS, HALF = range(4), 3, 6291456

class Wrong(Exception): pass

def quarter(count): return count // 16 * 4
def share(count, rank): return count - 3 * quarter(count) if rank == 3 else quarter(count)

class Op:
    """An operation as one rank has it. `check` in `mover-ring/src/rounds.rs` knows these kinds."""
    def __init__(self, kind, count, width, rows, at, in_pairs=False):
        self.kind, self.count, self.width, self.rows, self.at = kind, count, width, rows, at
        self.sums = kind in (3, 11, 12)
        if kind not in (1, 3, 4, 6, 7, 8, 10, 11, 12): raise Wrong(f'an operation of kind {kind} at {at}')
        self.bytes = {1: 4 * count, 4: count * width, 6: 4 * count, 7: 2 * count, 8: count, 10: 4 * count}.get(kind, 0)
        self.in_phases = kind in (4, 6, 8) and self.bytes > 524288
        # What a kernel, or a rank's own thread, has done before the bell, and what was there before the thread's turn.
        self.bell = self.start = self.end = None
        # Whether the partners add up first, and what was there once the kernels had done that with both parts.
        self.in_pairs, self.added = in_pairs, [None, None]
        if in_pairs and not (kind == 6 and self.in_phases): raise Wrong(f'something else than a band in pairs at {at}')

    def what(self): return self.kind, self.count, self.width, self.rows

    def first(self, to):
        """The bytes of a receive area that the first round writes at rank `to`."""
        if self.kind == 3: return HALF, HALF + 4 * share(self.count, to)
        if self.kind in (11, 12): return HALF, HALF + 4 * self.count // 4
        return 0, self.bytes

    def second(self, of):
        """Those of the second one, with the sums of rank `of`."""
        return (0, 2 * share(self.count, of)) if self.kind == 3 else (0, self.count // 2) if self.sums else (0, 0)

def meet(a, b): return a[0] < b[1] and b[0] < a[1]
def join(a, b): return a if b is None else b if a is None else tuple(map(max, a, b))

def word(text): return int(text, 0)

IN_PAIRS, LAST = 16, 8

def in_pairs(name, a):
    """Whether what a launch sends goes in pairs."""
    return name in ('signal', 'signal_band') and word(a[7]) & IN_PAIRS != 0

# What our kernels do with the ring. `sent` gives the operation that a launch begins, `lag` how far behind the last one
# is what it reads or waits for, and `band` the slot of a band if it keeps its number there.
def sent(name, a):
    """The kind, count, width and rows of what a launch sends, if it does."""
    def waves(kind, rows): return kind, 5120 * rows, 4, rows
    if name in ('signal', 'signal_band'): return word(a[4]), word(a[5]), word(a[6]), 0
    if name.startswith('send_floats_'): return word(a[8]), word(a[7]), 4, 0
    if name.startswith('send_bf16_'): return word(a[8]), word(a[7]), 2, 0
    if name.startswith('send_bytes_'): return word(a[8]), word(a[7]), 1, 0
    if name.startswith('begin_waves'): return waves(word(a[4]), word(a[5]))
    if name == 'up_early': return waves(12, word(a[44]))
    if name == 'down_early_8' or name == 'down_8' and a[32] == a[36] == '1':
        return *waves(word(a[41]), word(a[43]))[:3], 0
    if name in ('few_8_early', 'many_16_early', 'many_32', 'many_48') or name == 'few_8' and a[30] == '1':
        return (*waves(word(a[38]), word(a[21]))[:3], 0) if word(a[40]) & 1 else None
    if name == 'sent_64' and a[18] == '1': return word(a[16]), 5120 * word(a[21]), 4, 0
    if name.startswith('project_queries_') and a[17] == '1':
        return 7, word(a[24]) or word(a[27]) * (word(a[28]) + word(a[29])), 2, 0
    return None

# Waits: where the lag is, and the check that what they wait for is what was sent.
WAITS = {
    'wait_for_floats': (5, lambda op, a: 4 * word(a[4]) == op.bytes),
    'wait_for_peers': (5, lambda op, a: word(a[4]) == op.bytes),
    'wait_for_peer': (6, lambda op, a: word(a[4]) == op.bytes),
    'wait_for_partner': (None, lambda op, a: 4 * word(a[4]) == op.bytes and op.in_pairs),
    'wait_for_quarters': (5, lambda op, a: word(a[4]) == op.count and op.kind == 3),
    'wait_for_peers_and_fetch': (11, lambda op, a: word(a[10]) == op.bytes),
    'wait_for_quarters_and_fetch': (11, lambda op, a: word(a[10]) == op.count and op.kind == 3),
    'wait_and_add_floats': (None, lambda op, a: op.kind == 1),
    **{f'wait_for_{n}_waves{how}{more}': (10 if more else 4, lambda op, a, kinds=kinds: op.kind in kinds)
       for n, kinds in (('two', (12,)), ('four', (10, 11))) for how in ('', '_early', '_then_early')
       for more in ('', '_and_fetch')},
    **{f'wait_and_gather_{what}': (None, lambda op, a, width=width: word(a[8]) * width == op.bytes)
       for what, width in (('bf16_512', 2), ('bytes_32', 1), ('bytes_256', 1), ('bytes_512', 1))},
}
# Kernels that read what has come: where the lag is, or None for the last operation.
READS = {
    'gather_bytes_wide': 9, 'gather_bytes': 9, 'take_swap': 11, 'add_quarters': 11, 'add_quarter_to_rows': 14,
    'add_partner': None, 'add_pairs_to_rows': 14,
    **dict.fromkeys(['wait_and_add_floats', 'wait_and_gather_bf16_512', 'wait_and_gather_bytes_32',
                     'wait_and_gather_bytes_256', 'wait_and_gather_bytes_512', 'gather_bf16', 'widen_quarters',
                     'add_floats_of_ranks', 'take_two_waves', 'take_two_waves_and_add', 'take_four_waves',
                     'take_four_waves_and_add', 'take_two_waves_early', 'take_four_waves_early', 'end_quarters',
                     'end_floats', 'update_streams_from_quarters', 'update_streams_from_sums', 'balance_shares',
                     'norm_projections_early', 'norm_projections_shared']),
}
ENDS = re.compile(r'end_(floats|quarters)_in_\d+(_early)?')
# Those that only fill what goes out, or ring for waves of an operation that has begun, or do nothing with it.
FILLS = re.compile(r'stage_\w+|reserve|wait_for_credit|down')
OTHERS = re.compile(r'up_early_8|last_\d+_waves|down_early_\d+|down_8|few_8(_early)?|many_\d+(_early)?|project_share|'
                    r'sent_64|(all_)?last_layers_\d+_to_ring(_early)?|project_queries_\w+|norm_projections')

OURS = re.compile('|'.join([*map(re.escape, [*WAITS, *READS]), ENDS.pattern, FILLS.pattern, 'signal', 'signal_band',
                            r'send_(floats|bf16|bytes)_\d+', 'wait_for_band', 'add_quarter_to_rows_of_band',
                            'begin_waves(_early)?']))

class Rank:
    def __init__(self, me, lines, all):
        self.me, self.lines, self.all = me, lines, all
        self.streams, self.events, self.host = {}, {}, None
        self.ops, self.bands, self.count = [None], {}, collections.Counter()
        # Who has read the number of the last operation since it began, and who has read which operation.
        self.users, self.readers, self.at_home = [], collections.defaultdict(list), collections.defaultdict(list)
        self.waits = collections.defaultdict(list)

    def step(self, stream):
        """A launch on this stream: its own place in the clock, and what has ended before it."""
        at = self.all.place(self.me, stream)
        self.count[at] += 1
        now = list(join(join(self.streams.get(stream), self.host), self.all.nothing))
        now[at] = self.count[at]
        return at, self.count[at], tuple(now)

    def run(self):
        """Goes through the lines. It yields where it needs something of another rank that isn't there yet."""
        graph = None
        for number, phase, line in self.lines:
            if line.startswith('|'): continue
            inside = line.startswith('> ')
            if graph and not inside:
                # What comes after a graph waits for all of it.
                outer, events, on = graph
                for name in [name for name in self.streams if name.startswith('in graphs: ')]:
                    outer[on] = join(outer.get(on), self.streams[name])
                self.streams, self.events, graph = outer, events, None
            line = line[2:] if inside else line
            words = line.split()
            if words[0] == 'run':
                graph = self.streams, self.events, words[-1]
                root = join(self.streams.get(words[-1]), self.host)
                self.streams, self.events = collections.defaultdict(lambda root=root: root), {}
                continue
            stream = ('in graphs: ' if inside else '') + words[-1]
            if inside: self.streams[stream]
            if words[0] == 'record': self.events[words[1]] = join(self.streams.get(stream), self.host)
            elif words[0] == 'wait':
                if inside and words[1] not in self.events:
                    raise Wrong(f'rank {self.me}: line {number} waits for an event from outside')
                self.streams[stream] = join(self.streams.get(stream), self.events.get(words[1]))
            elif words[0] == 'finish':
                for name in list(self.streams) if words[1] == 'device' else [words[1]]:
                    self.host = join(self.host, (self.streams if name in self.streams else self.events).get(name))
            elif words[0] == 'launch':
                # Such an event only says that all blocks of the launch let others start, and not that it has ended.
                if early := re.search(r' signals (\S+) \(', line):
                    self.events[early[1]] = join(self.streams.get(stream), self.host)
                yield from self.launch(line, stream, (number, phase))

    def launch(self, line, stream, at):
        name, a = self.all.read(line)
        if name is None: return
        place, nth, now = self.step(stream)
        where = f'{name} (line {at[0]}, on {stream})'
        new, last = sent(name, a), len(self.ops) - 1
        band = {'signal_band': 9, 'wait_for_band': 5, 'add_quarter_to_rows_of_band': 14, 'wait_for_partner': 6,
                'add_partner': 6, 'add_pairs_to_rows': 15}.get(name)
        slot = word(a[band]) if band else None
        if slot == LAST and name.endswith(('partner', 'pairs_to_rows')): band = None

        def the_last(number):
            """The operation so many before the last, whose number this launch gets from the state."""
            op = self.ops[last] if last else None
            if op and now[op.bell_at[0]] < op.bell_at[1]:
                self.all.unsure(at, f'rank {self.me}: {where} may run before operation {last} has begun')
            self.users.append((place, nth, where))
            return last - number

        if name in WAITS or name == 'wait_for_band':
            lag, fits = WAITS.get(name, (None, lambda op, a: 4 * word(a[4]) == op.bytes))
            seq = self.bands[slot][0] if band else the_last(word(a[lag]) if lag else 0)
            if seq < 1 or not fits(self.ops[seq], a):
                raise Wrong(f'rank {self.me}: {where} waits for something else than operation {seq}, '
                            f'{seq and self.ops[seq].what()}')
            part = word(a[5]) if name == 'wait_for_partner' else None
            # After the last part it only tells the thread that the sums are there.
            peers = [self.me ^ word(a[5]) + 1] if name == 'wait_for_peer' else \
                [self.me ^ 1] if part is not None and part < 2 else \
                [] if part == 2 else [r for r in RANKS if r != self.me]
            for peer in peers:
                while (has := self.all.came(peer, self.me, seq, part is not None)) is None: yield
                now = join(now, has)
            self.waits[seq].append((place, nth, where, peers))
            if part:
                if self.ops[seq].added[part - 1]: raise Wrong(f'rank {self.me}: {where} rings again')
                self.ops[seq].added[part - 1] = now
                self.all.serve()
            if band and part is not None: self.bands[slot][1].append((place, nth, where))
        if name in READS or name == 'add_quarter_to_rows_of_band' or ENDS.fullmatch(name):
            state = a.index('ring_state') + 1 if 'ring_state' in a else None
            if name.startswith('norm_projections') and (state is None or word(a[state]) == 0): return
            lag = READS.get(name)
            # `project_share` has written down for this one which operation it is.
            if band: seq = self.bands[slot][0]
            else: seq = last if name == 'balance_shares' else the_last(word(a[lag]) if lag else 0)
            self.readers[seq].append((place, nth, where, at))
            # These get their own rank's part from elsewhere.
            if not (band or name in ('take_swap', 'add_quarters', 'add_quarter_to_rows', 'add_partner',
                                     'add_pairs_to_rows')):
                self.at_home[seq].append((place, nth, where, at))
            if band: self.bands[slot][1].append((place, nth, where))
        elif FILLS.fullmatch(name):
            if name != 'down':
                the_last(0)
                self.all.own.append((self.me, last + 1, now, where, at))
        elif not (new or name in WAITS or name == 'wait_for_band' or OTHERS.fullmatch(name)):
            raise Wrong(f'nothing is known of {where}')
        if new:
            seq = last + 1
            op = Op(*new, at, in_pairs(name, a))
            if last and now[self.ops[last].bell_at[0]] < self.ops[last].bell_at[1]:
                self.all.unsure(at, f'rank {self.me}: {where} may run before operation {last} has begun')
            for user in self.users:
                if now[user[0]] < user[1]:
                    self.all.unsure(at, f'rank {self.me}: {where} may run before {user[2]} has the number of the last '
                                        'operation')
            self.users = []
            # The slot's credit: this rank's thread is done with what it had before.
            if seq > SLOTS:
                while self.ops[seq - SLOTS].end is None: yield
                now = join(now, self.ops[seq - SLOTS].end)
            op.bell, op.bell_at, op.name = now, (place, nth), where
            self.all.own.append((self.me, seq, now, where, at))
            self.ops.append(op)
            if name == 'signal_band':
                for reader in self.bands.get(slot, (0, []))[1]:
                    if now[reader[0]] < reader[1]:
                        self.all.unsure(at, f'rank {self.me}: {where} may run before {reader[2]} has the number of its '
                                            'band')
                self.bands[slot] = seq, []
            self.all.serve()
        self.streams[stream] = now

class All:
    def __init__(self, path):
        # How a launch looks here is the same for all ranks, but for places in buffers that don't matter for this.
        self.rules = compare.Rules(0)
        for each in sorted(glob.glob(HERE + '/same/*.py')) + sorted(glob.glob(HERE + '/same/real/*.py')):
            spec = importlib.util.spec_from_file_location(os.path.basename(each)[:-3], each)
            module = importlib.util.module_from_spec(spec)
            module.same = self.rules
            spec.loader.exec_module(module)
        self.places, self.own, self.notes = {}, [], []
        self.next, self.turn = [1] * 4, 0
        traces = [self.lines(path.replace('{rank}', str(rank))) for rank in RANKS]
        for rank in RANKS:
            self.places.setdefault((rank, 'its thread'), len(self.places))
            for name in self.found[rank]: self.places.setdefault((rank, name), len(self.places))
        self.nothing = (0,) * len(self.places)
        self.ranks = [Rank(rank, lines, self) for rank, lines in enumerate(traces)]

    def lines(self, path):
        """The lines that matter, with their number and phase, and which streams the ring's launches are on."""
        phase, kept, streams = '', [], set()
        for number, line in enumerate(open(path), 1):
            line = line.rstrip('\n')
            if line.startswith('== '): phase = line[3:]
            elif re.match(r'(> )?(run|record|wait|finish|launch) ', line):
                kept.append((number, phase, line))
                streams.add(('in graphs: ' if line[0] == '>' else '') + line.split()[-1])
        self.found = getattr(self, 'found', []) + [sorted(streams)]
        return kept

    def place(self, rank, stream): return self.places[rank, stream]

    def read(self, line):
        """The name and arguments that a launch has here, or None if it has nothing to do with the ring."""
        name = line.split(' ', 2)[1].partition('<')[0]
        if not ('ring_state' in line or OURS.fullmatch(name) or 'wormhole' in name): return None, None
        # These only fill what `reserve` has made room for.
        if name in ('down', 'down_32_by_64', 'rt_prefill_moe_w2_p24a_kernel', 'rt_ced_w2_direct_mr_p24b_kernel'):
            return 'down', []
        _, launch = compare.parse(line)
        rule = self.rules.launches.get(launch.name)
        if rule:
            launch = compare.parse(re.sub(r'\b([A-Za-z_][\w.\[\]]*)(?:\+(\d+)\b)?', self.renamed, line))[1]
            name, arguments = rule(launch)
            return name, [{'true': '1', 'false': '0'}.get(str(a), str(a)) for a in arguments]
        if name.startswith(('ds41_', 'rt_', 'z2b_', 'dspark_')): raise Wrong(f'no rule for {name}')
        return name, launch.arguments

    def renamed(self, found):
        name, offset = self.rules.renamed.get(found[1], (found[1], 0))
        offset += int(found[2] or 0)
        return name + (f'+{offset}' if offset else '')

    def serve(self):
        """Lets the threads go as far as they can with the bells that have rung."""
        moved = True
        while moved:
            moved = False
            for rank in RANKS:
                ops, at = self.ranks[rank].ops, self.next[rank]
                if at >= len(ops): continue
                op = ops[at]
                if op.start is None: op.start, moved = join(ops[at - 1].end if at > 1 else None, op.bell), True
                if op.sums or op.in_phases:
                    others = [self.ranks[r].ops[at].start if at < len(self.ranks[r].ops) else None for r in RANKS]
                    if None in others or op.in_pairs and None in op.added: continue
                    end = list(op.start)
                    for other in others + (op.added if op.in_pairs else []): end = join(end, other)
                    end = list(end)
                    end[self.places[rank, 'its thread']] = at
                    op.end = tuple(end)
                else: op.end = op.start
                self.next[rank], moved = at + 1, True

    def came(self, peer, me, seq, only_numbers=False):
        """What has ended if the last of what `peer` sends in this operation is there at `me`. In pairs the partner
        sends numbers, and the other neighbour sums, once it has the numbers of the opposite rank."""
        ops = self.ranks[peer].ops
        if seq >= len(ops): return None
        op = ops[seq]
        if op.in_pairs and not only_numbers and peer != me ^ 1:
            near = self.ranks[me ^ 3].ops
            if seq >= len(near) or near[seq].added[1] is None: return None
            return join(near[seq].added[1], self.first(peer, me, seq))
        if op.sums: return op.end
        return op.start if not op.in_phases else self.first(peer, me, seq)

    def first(self, peer, me, seq):
        """What has ended before `peer` writes anything of this operation at `me`."""
        ops, mine = self.ranks[peer].ops, self.ranks[me].ops
        if ops[seq].start is None or not ops[seq].in_phases: return ops[seq].start
        # In phases, both say first that they have begun.
        return mine[seq].start and join(ops[seq].start, mine[seq].start) if seq < len(mine) else None

    def unsure(self, at, what): self.notes.append((at, what))

    def done(self): return sum(len(rank.ops) + sum(rank.count.values()) for rank in self.ranks)

    def run(self):
        left = {rank.me: rank.run() for rank in self.ranks}
        while left:
            before = self.done(), len(left)
            for me in list(left):
                if next(left[me], 'done') == 'done': del left[me]
            if left and before == (self.done(), len(left)):
                at = [len(rank.ops) for rank in self.ranks]
                raise Wrong(f'the ranks {sorted(left)} wait for each other, at operations {at}')

    def check(self):
        """Each place where a slot is written to again, and the readers of what was there."""
        ops, bad = [rank.ops for rank in self.ranks], []
        if len({len(each) for each in ops}) != 1:
            raise Wrong(f'the ranks have {[len(each) - 1 for each in ops]} operations')
        checked, only = collections.Counter(), {}
        for seq in range(1, len(ops[0])):
            if len({each[seq].what() for each in ops}) != 1:
                raise Wrong(f'operation {seq} is {[each[seq].what() for each in ops]}')
            if seq <= SLOTS: continue
            old = seq - SLOTS
            for me in RANKS:
                now, was, phase = ops[me][seq], ops[me][old], ops[me][seq].at[1]
                # The rank's thread adds up the first round, and kernels take what stays.
                thread = self.places[me, 'its thread'], old, 'its thread, which adds up', was.at
                for peer in RANKS:
                    if peer == me: continue
                    writes = [(now.first(me), self.first(peer, me, seq))]
                    if now.sums: writes.append((now.second(peer), ops[peer][seq].end))
                    part = was.second(peer) if was.sums else was.first(me)
                    reads = [(part, reader) for reader in self.ranks[me].readers[old]]
                    if was.sums: reads.append((was.first(me), thread))
                    for where, reader in reads:
                        for to, clock in writes:
                            if not meet(where, to): continue
                            checked[phase] += 1
                            if now.in_phases and ops[peer][seq].start[reader[0]] < reader[1]:
                                pair = now.name.split()[0], reader[2].split()[0]
                                only.setdefault(pair, collections.Counter())[now.bytes, phase] += 1
                            if clock[reader[0]] < reader[1]:
                                bad.append((now.at, f'rank {peer} may write operation {seq} {now.what()} of '
                                            f'{ops[peer][seq].name} into rank {me} while {reader[2]} reads operation '
                                            f'{old} {was.what()}'))
        # What a rank sends stays in its own slot, and some kernels read it there.
        for me, seq, clock, where, at in self.own:
            for reader in self.ranks[me].at_home[seq - SLOTS] if seq > SLOTS else []:
                checked[at[1]] += 1
                if clock[reader[0]] < reader[1]:
                    bad.append((at, f'rank {me}: {where} may fill the slot of operation {seq} while {reader[2]} reads '
                                f'what this rank sent in {seq - SLOTS}'))
        return checked, only, bad

    def higher(self):
        """The waits that could see the number of the third operation after theirs, and how many there are in all."""
        found, count = [], 0
        for me in RANKS:
            for seq, waits in self.ranks[me].waits.items():
                for place, nth, where, peers in waits:
                    count += len(peers)
                    if seq + SLOTS >= len(self.ranks[me].ops): continue
                    for peer in peers:
                        if self.first(peer, me, seq + SLOTS)[place] < nth:
                            found.append((self.ranks[me].ops[seq].at, f'rank {me}: {where} could see the flag of rank '
                                          f'{peer} for operation {seq + SLOTS}, and waits for {seq}'))
        return found, count

def main():
    words, show = sys.argv[1:], 20
    if '--show' in words:
        at = words.index('--show')
        show = int(words[at + 1])
        del words[at:at + 2]
    [path] = words
    all = All(path)
    try:
        all.run()
        checked, only, bad = all.check()
        higher, waits = all.higher()
    except Wrong as error:
        sys.exit(f'FAIL: {error}')
    kinds = collections.Counter(op.kind for op in all.ranks[0].ops[1:])
    kinds = ', '.join(f'{kind}: {count}' for kind, count in sorted(kinds.items()))
    print(f'{len(all.ranks[0].ops) - 1} operations of each rank, of kind {kinds}')
    print(f'{sum(checked.values())} times something is read before its slot is written to again, in {len(checked)} '
          'phases')
    for (writer, reader), sizes in sorted(only.items()):
        (least, phase), count = min(sizes), sum(sizes.values())
        print(f'only the size keeps {writer} apart from {reader}: {count} times, at least {least} bytes, in {phase}')
    print(f'{waits} times a kernel waits for something of another rank')
    for title, found in (('a slot may be written to too early', bad),
                         ('the number of an operation is not certain', all.notes),
                         ('a wait could end with the number of a later operation', higher)):
        by_phase = collections.Counter(at[1] for at, _ in found)
        print(f'{title}: {len(found)} times' + ''.join(f'\n  {phase}: {count}' for phase, count in by_phase.items()))
        for at, what in found[:show]: print(f'  {at[1]}: {what}')
    if not sum(checked.values()): sys.exit('FAIL: nothing was checked')
    if bad or all.notes or higher: sys.exit('FAIL')
    print('PASS')

if __name__ == '__main__': main()
