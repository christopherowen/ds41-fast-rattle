#!/usr/bin/env python3
"""Four movers on this machine, with stand-ins for the GPUs and the network cards, that find each other through their
pipes as the engine's processes let them.

    four.py FOLDER KIND [COUNT] [SEED] [cables]

FOLDER is what `four.sh` fills. The package `cards` decides here what each mover gets next, as it does in the engine:
`cards_run` asks it. KIND is

- `start`: the mover itself starts, does nothing, and stops. Then it may have nothing open any more at the network cards.
- `early`: the mover itself gets orders that rank 0 also sends over the network cards, more than may be on their way at
  once. Every rank has to have got each of them twice, and has to notice if its engine gives another one than rank 0's.
  And `ringed` waits for a rank that comes later than another exchange may take, but not for one that is too late.
- `wrong`: each order of the start comes twice, and an exchange fails. Nothing may go on after that.
- `exam`: `ringed` starts, uses the ring in every way that the mover does, and stops. The ring's kernels really run.
  EXAM=gathers does only what begins with that, see `Exam::all`.
- `refused`: `ringed` uses the ring in ways in which a rank could write into a slot that another one still reads. The
  movers have to see that before anything goes out.
- `prompt`: the mover itself runs a prompt of COUNT tokens, or 100, and then TOKENS more, one after the other, or one.
  Only those of the ring's kernels run that wait or signal, and `sends.cpp` sends for the kernels of other modules. So
  the numbers mean nothing, and it doesn't show that the real ones send. But every order has to be answered, by all
  ranks alike. With COPIES=1 the ring's other kernels and those of the streams run too, which takes long.
  With SHARES=FOLDER the kernels run too that put rows of all ranks together, and `shares.py` compares them with
  ds41-fast's: FOLDER gets what each had and made, in `shares0` to `shares3`.
- `digests`: `digests` runs such a prompt twice, each time with the token that comes after it, and `first.py` of
  `tests/digests` has to find that all ranks agree. Then a number changes on one rank, and it has to find that place.
  These prompts have SEED tokens, or 4. LOGS=FOLDER gets what the ranks wrote: `case0.0` to `case0.3` are
  of the first prompt, where nothing changes.
- `engram`: the mover itself runs prompts of all lengths and passes of slots that write. No kernel runs but a stand-in
  for the one that makes numbers of the Engram's rows. All rows that it gets are compared with those of ds41-fast, as
  each of the four ranks, and where they go. The tables need the rows of 7,400 tokens: `engram/tables.sh`.
- `tables`: what the mover says if one rank has wrong tables, and with which order.
- `broken`: a call of one rank fails, or its process dies, at COUNT places from SEED on. All four have to stop.
- `misfit`: one rank says something that doesn't fit to the others. All have to stop with the same reason.
- `cabling`: a cable is missing, two are swapped, or a map is wrong. Each rank at that place has to name its card.
- `still`: a thread of SparkNet does nothing any more in one rank, as if nobody woke it (`verbs/held.py`). All four have
  to stop, and those who wait for that rank have to name it and the cable.

With `cables` the ranks are in a ring of cables. Then they use the real library of SparkNet, on the stand-in for
libibverbs, and FOLDER needs what `four.sh` makes with its last argument. A folder in CALLS gets what each asks that
library for, in `calls0` to `calls3`. `run.py` in `verbs` compares it with ds41-fast (`like`). All that the movers write
to their logs goes to the file SAID, if that is set.

All but `start` use `ringed bare`, which has the ring of the mover and no weights. The mover loads them first, and that
takes a minute on a free machine and ten on a busy one. WHOLE=1 loads them in every kind.
"""
import collections, json, os, random, re, select, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

sys.path.append(f'{os.path.dirname(os.path.abspath(__file__))}/verbs')
from ring_map import ring_map

DIGESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../digests')

cables = 'cables' in sys.argv
if cables: sys.argv.remove('cables')

folder, kind = os.path.abspath(sys.argv[1]), sys.argv[2]
count, first = int(sys.argv[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 0
LOAD, MAP, WARM, RUN, KEEP, FORGET, STOP, OPEN = 1, 2, 4, 5, 10, 12, 17, 33
NAMES = {LOAD: 'Load', MAP: 'Map', WARM: 'Warm', RUN: 'Run', KEEP: 'Keep', FORGET: 'Forget', STOP: 'Stop'}
DONE, TOKENS, FAILED = 1, 3, 5
NONE = 0xffffffff
WHY = ['its mover failed', 'it says that it is another rank', 'its sizes differ', 'its address is taken']
PATIENCE = float(os.environ.get('PATIENCE', 60))

def message(kind, *words): return struct.pack(f'<{len(words) + 2}I', kind, len(words), *words)
def words_of(data): return struct.unpack(f'<{len(data) // 4}I', data)
def text(string):
    data = string.encode()
    return (len(data), *words_of(data + b'\0' * (-len(data) % 4)))

class Decides:
    """One rank's use of the package `cards`."""
    def __init__(self, cpu=NONE):
        self.run = subprocess.Popen([f'{folder}/cards_run'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ask(2, struct.pack('<2I', cpu, cables))
    def ask(self, kind, body):
        self.run.stdin.write(struct.pack('<2I', kind, len(body)) + body)
        self.run.stdin.flush()
    def word(self): return words_of(self.run.stdout.read(4))[0]
    def list(self): return words_of(self.run.stdout.read(4 * self.word()))
    def open_cables(self, path):
        self.ask(5, path.encode())
        return self.list()
    def open(self, one='rocep1s0f0', two='roceP2p1s0f0', index=3):
        self.ask(0, struct.pack('<3I', index, len(one), len(two)) + one.encode() + two.encode())
        return self.list()
    def front(self, data):
        """The answer at the front of these bytes, or nothing yet."""
        self.ask(1, data)
        what = self.word()
        if what == 0: raise ValueError('the bytes of the mover are no answer')
        size = self.word()
        if what == 1:
            assert size > len(data)
            return None
        words = self.list()
        assert size == 4 * len(words) == len(data)
        return words
    def tell(self, answer):
        self.ask(3, struct.pack(f'<{len(answer)}I', *answer))
        return self.list()
    def hear(self, told):
        self.ask(4, struct.pack(f'<{len(told)}I', *told))
        what = self.word()
        if what == 1: return 'give', self.list()
        if what == 2: return 'ready', self.word()
        return 'stop', [(self.word(), WHY[self.word()]) for _ in range(self.word())]
    def end(self):
        self.run.stdin.close()
        self.run.wait()

class Rank:
    """One mover, and what the engine's process beside it does."""
    def __init__(self, rank, place, program, how, settings):
        libraries = f'{folder}:{folder}/verbs'
        env = {'PATH': os.environ['PATH'], 'LD_LIBRARY_PATH': libraries, 'TRACE_MEMINFO': f'{folder}/meminfo',
               'TRACE_ROOM': '86016', 'RING_SEA': f'{place}/sea', 'RING_RANK': str(rank), 'RING_SEED': '1',
               'EXAM': os.environ.get('EXAM', ''), **settings}
        # With TRACE_OUT=FOLDER/{rank}.txt each rank leaves what it asked CUDA for, as `slots.py` reads it.
        if 'TRACE_OUT' in os.environ: env['TRACE_OUT'] = os.environ['TRACE_OUT'].replace('{rank}', str(rank))
        if program != 'ringed':
            # It fills what this file says is free with rows of the Engram, and not the memory of this machine.
            env['TRACE_MEMINFO'] = f'{folder}/tables/meminfo'
            # A container has no io_uring, and without that the store refuses to start. The stand-in only reads files
            # that are below DISK_ROOT.
            env = {'DISK_ROOT': f'{folder}/tables/', 'DISK_SEED': str(rank), **env}
            env['LD_PRELOAD'] = ':'.join([f'{folder}/tables/libdisk.so', *filter(None, [env.get('LD_PRELOAD')])])
        # The mover takes nearly all free memory to sort it, and that has to be the stand-in's.
        env['LD_PRELOAD'] = ':'.join([f'{folder}/libmemory.so', *filter(None, [env.get('LD_PRELOAD')])])
        if cables:
            env = {'RING_CABLES': '1', 'SPARKNET_REAL': f'{folder}/verbs/sparknet_real.so', **env}
            if 'CALLS' in os.environ: env['SPARKNET_LOG'] = f'{os.environ["CALLS"]}/calls{rank}'
        self.rank, self.said, self.decides = rank, open(f'{place}/said{rank}', 'w+'), Decides()
        self.run = subprocess.Popen([f'{folder}/{program}', *how], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=self.said, env=env, bufsize=0)
    def give(self, data):
        try: self.run.stdin.write(data)
        except BrokenPipeError: pass
    def answer(self, patience):
        """The next answer with its first two words, or nothing if the mover is gone or takes too long."""
        data, end = b'', time.time() + patience
        while time.time() < end:
            answer = self.decides.front(data)
            if answer is not None: return answer
            # As many bytes as the answer has at least, so that nothing of the next one comes along.
            want = 8 if len(data) < 8 else 8 + 4 * words_of(data[4:8])[0]
            if not select.select([self.run.stdout], [], [], 0.2)[0]: continue
            more = os.read(self.run.stdout.fileno(), want - len(data))
            if not more: return None
            data += more
        return None
    def why(self):
        """What it said last, but for the count of orders that went over the network cards."""
        self.said.seek(0)
        lines = self.said.read().strip().split('\n')
        return [line for line in lines if ' orders went over the network cards too' not in line or line is lines[0]][-1]

def reason(answer):
    if answer is None: return 'nothing'
    if answer[0] != FAILED: return f'an answer of kind {answer[0]}'
    return struct.pack(f'<{len(answer) - 3}I', *answer[3:])[:answer[2]].decode()

def four(program='ringed', settings={}, each={}, orders=(), change=None, rails={}, kill=None, most=16384,
         tables={}, logs=None, again=None, left=False):
    """Lets four movers start, carry out `orders` and stop. Returns how they went: what `cards` decided, what each said
    last, and how its process ended. `change` may alter what a rank tells the others, and `kill` is a rank and the
    step at which its process dies. An order may be a list, with one for each rank. `rails` has the names of a rank's cards, or in a ring of cables what alters its
    map. No pass has more than `most` rows, and `tables` has the folders of ranks whose tables are elsewhere. An order
    may be a function of the last answer. The folder `logs` gets what each rank wrote. The order `again` of the start comes
    twice. With `left`, nothing may be open at the network cards at the end."""
    def how(rank):
        if program == 'ringed': return [] if os.environ.get('WHOLE') else ['bare']
        return [f'{folder}/tables/engram_hash_meta_1214.bin', tables.get(rank, f'{folder}/tables')]
    place = tempfile.mkdtemp(prefix='four-', dir=os.environ.get('RING_TMP', '/tmp'))
    calls = [{'RING_TRACE': f'{place}/calls{rank}'} if left else {} for rank in range(4)]
    ranks = [Rank(rank, place, program, how(rank), {**settings, **calls[rank], **each.get(rank, {})}) for rank in range(4)]
    step, last, outcome = 0, [None] * 4, None
    def all_do(messages, patience=PATIENCE):
        nonlocal step, last
        if kill and kill[1] == step: ranks[kill[0]].run.kill()
        step += 1
        start, kind = time.time(), words_of(messages[0][:4])[0]
        for rank, data in zip(ranks, messages): rank.give(data)
        def one(rank): return rank.answer(patience), time.time() - start
        with ThreadPoolExecutor(4) as pool: answers = list(pool.map(one, ranks))
        last = [answer for answer, _ in answers]
        if os.environ.get('LOUD') and kind in NAMES:
            took = ', '.join(f'{seconds:.1f}' for _, seconds in answers)
            print(f'      {time.strftime("%T")} {NAMES[kind]}: answers after {took} s', flush=True)
        return last
    load = [message(LOAD, rank, most, 819456, 2048, 0, *text(f'{folder}/pack/rank{rank}.ds41')) for rank in range(4)]
    loaded = all_do(load, 1800)
    if any(answer is None or answer[0] != DONE for answer in loaded): outcome = 'load', None
    def map_of(rank):
        known = ring_map()
        if rank in rails: rails[rank](known['nodes'][rank])
        with open(f'{place}/map{rank}.json', 'w') as file: json.dump(known, file)
        return f'{place}/map{rank}.json'
    if cables: say = [rank.decides.open_cables(map_of(rank.rank)) for rank in ranks]
    else: say = [rank.decides.open(**rails.get(rank.rank, {})) for rank in ranks]
    while outcome is None:
        messages = [struct.pack(f'<{len(words)}I', *words) for words in say]
        answers = all_do(messages)
        if words_of(messages[0][:4])[0] == again: answers = all_do(messages)
        told = [list(rank.decides.tell(answer or [])) for rank, answer in zip(ranks, answers)]
        if change: change(step, told)
        heard = [rank.decides.hear([word for one in told for word in one]) for rank in ranks]
        # What all hear is the same, so they do the same.
        assert all(one == heard[0] for one in heard), heard
        if heard[0][0] == 'give': say = [heard[0][1]] * 4
        else: outcome = heard[0]
    if outcome[0] == 'ready':
        for order in [*orders, message(STOP)]:
            order = order(last[0]) if callable(order) else order
            answers = all_do(order if isinstance(order, list) else [order] * 4, 3000)
            wrong = [rank for rank, answer in enumerate(answers) if answer is None or answer[0] not in (DONE, TOKENS)]
            if wrong:
                outcome = 'failed', wrong
                break
            assert all(answer == answers[0] for answer in answers), answers
        else: outcome = 'stopped', outcome[1]
    # The engine is gone, and so its movers go too.
    for rank in ranks: rank.run.stdin.close()
    end, codes = time.time() + 60, []
    for rank in ranks:
        try: codes.append(rank.run.wait(max(0.1, end - time.time())))
        except subprocess.TimeoutExpired:
            codes.append(None)
            rank.run.kill()
            rank.run.wait()
        rank.decides.end()
    said = [rank.why() for rank in ranks]
    if left and outcome[0] == 'stopped':
        ends = [open(call['RING_TRACE']).read().rstrip().rpartition('\n')[2] for call in calls]
        if any(set(re.findall(r'=(\d+)', end)) != {'0'} for end in ends): outcome = 'open at the end', ends
    if 'SAID' in os.environ:
        with open(os.environ['SAID'], 'a') as file:
            for rank in ranks:
                rank.said.seek(0)
                file.write(f'== rank {rank.rank}, ends {codes[rank.rank]}\n{rank.said.read()}')
    if logs: subprocess.run(['cp', *(f'{place}/said{rank}' for rank in range(4)), logs], check=True)
    subprocess.run(['rm', '-rf', place])
    return outcome, [reason(answer) for answer in last], codes, said

# What a rank says that waited for the copy of an order in vain.
LOST = "an order of the engine didn't come over the network cards"

# The interpreter takes long for big sums, so the clock of the ring's 5 s goes slower.
# RAN=FOLDER keeps a list of the kernels that ran in each mover: `live.cpp`.
LIVE = {'TRACE_LIVE': 'wait_for_credit,reserve,wait_for_peers,end_after_wait,update_streams_from_sums,wait_for_partner',
        'LD_PRELOAD': f'{folder}/verbs/libslow.so', 'RING_SLOW': os.environ.get('RING_SLOW', '200')}
# For whole passes, where the kernels that only copy take hours. The cards take their delays from the slow clock too.
FLAGS = {'RING_DELAY': '0'} if 'COPIES' in os.environ else {
    'TRACE_NO_COPIES': '1', 'RING_SLOW': os.environ.get('RING_SLOW', '10'), 'RING_DELAY': '3'}
RAN = {rank: {'TRACE_RAN': f'{os.environ["RAN"]}/ran{rank}'} for rank in range(4)} if 'RAN' in os.environ else {}
bad = 0
def judge(what, fine, result):
    global bad
    bad += not fine
    outcome, last, codes, said = result
    print(f'{"ok  " if fine else "BAD "} {what}: {outcome}, ends {codes}')
    if not fine or os.environ.get('LOUD'):
        for rank in range(4): print(f'      rank {rank}: {last[rank]!r}, {said[rank]!r}')
    sys.stdout.flush()

def fetched(trace):
    """How many kernels that wait got weights to read ahead. `ringed` has these in the only buffer of 20 MiB. `go_on_fetching` has
    what is left of a hint that another one began."""
    said = open(trace).read()
    weights, = re.findall(r'^allocate device (\w+) 20971520$', said, re.M)
    return len(re.findall(rf'^launch (?!go_on_fetching)\w+ .*\b{weights}\b', said, re.M))

class Slots:
    """Passes of slots, laid out as in `mover/src/work.rs`. Token i of each slot is 1000 + i, or the one in `tokens`,
    and each has a slab."""
    def __init__(self, tokens=range(1000, 100000)):
        self.had, self.tokens = collections.defaultdict(lambda: [0] * 4), tokens
    def run(self, kind, parts, prompt=0):
        """Each part is a slot, its length up to now, and how many tokens and drafts it gets."""
        work = [kind, 0, 40, 0, len(parts)]
        for slot, start, count, drafts in parts:
            now, end = start + count, start + count + drafts
            work += [slot, start, count, *self.tokens[start:now], drafts, *self.tokens[now:end]]
            # The pages of each table in the slot's last pass.
            had = self.had[slot]
            for table in range(4):
                # The first three have an entry for two tokens, and the last one has one for each. A page has 64.
                pages, first = -(-(end if table == 3 else end // 2) // 64), 2048 * slot + 512 * table
                work += [had[table], pages - had[table], *range(first + had[table], first + pages)]
                had[table] = pages
        return message(RUN, 0, len(parts), *[prompt, 42, 0, 0] * len(parts), len(work), *work)

LAYERS = 1, 14
def looked_up(start, rows):
    """How ds41-fast fetches the rows of a prompt's pass, as lines for `engram/files.cpp`: `engram_block_rows`, and
    `compute_microbatch_split` for a pass in two halves."""
    def blocks(start, rows):
        quarter = -(-rows // 4)
        step = rows if rows <= 2048 else -(-quarter // -(-quarter // 2304))
        for part in range(start, start + rows, rows if rows <= 2048 else quarter):
            end = min(part + quarter, start + rows) if rows > 2048 else start + rows
            for at in range(part, end, step): yield at, min(step, end - at)
    first = (rows // 2 + 64) // 128 * 128 if rows >= 7168 else 0
    halves = [(start, first), (start + first, rows - first)] if first else [(start, rows)]
    yield f'begin {start} {rows} {first} {int(rows >= 640)}'
    for layer in LAYERS:
        for half in halves: yield from (f'fetch {layer} {at} {count}' for at, count in blocks(*half))
    yield 'end'

def other_rows(got, should, lines):
    """The first line for which a rank has other rows or has them elsewhere, or nothing, and how many are right."""
    got, should = open(got, 'rb').read(), open(should, 'rb').read()
    at, i, tokens, places = 0, 0, 0, {}
    while i < len(should):
        line, first, count = struct.unpack_from('<3I', should, i)
        rows = should[i + 12:i + 12 + 12288 * count]
        i += 12 + len(rows)
        # A rank that has no tokens of a block starts no kernel.
        if not count: continue
        if at + 16 > len(got): return f'`{lines[line]}`, which is missing', tokens
        place, numbers = struct.unpack_from('<2Q', got, at)
        # Slots that write have a buffer of their own for layer 14.
        inside = 'begin' in ' '.join(lines[:line]).rpartition('end')[2]
        buffer = places.setdefault('14' in lines[line].split()[1] and not inside, place - 12288 * first)
        if (place - buffer, numbers) != (12288 * first, 6144 * count):
            return (f'`{lines[line]}`: {numbers} numbers at {place - buffer} instead of {count} tokens at {first}',
                    tokens)
        if got[at + 16:at + 16 + len(rows)] != rows: return f'`{lines[line]}`, which has other rows', tokens
        at += 16 + len(rows)
        tokens += count
    return ('the end, after which there are more', tokens) if at < len(got) else ('', tokens)

if kind == 'start':
    for turn in range(int(sys.argv[3]) if len(sys.argv) > 3 else 1):
        result = four('mover', {'RING_SEED': str(turn), 'RING_DELAY': str([0, 30, 300][turn % 3])}, left=True)
        judge('four movers start and stop', result[0] == ('stopped', 1) and result[2] == [0] * 4, result)
    # Without messages between the ranks, none of them uses any, whoever lacks them. SparkNet has them, or it fails.
    if not cables:
        result = four('mover', each={2: {'RING_FAIL': 'create_comp_channel:1'}})
        judge('rank 2 has no messages', result[0] == ('stopped', 0) and result[2] == [0] * 4, result)
elif kind == 'early':
    WENT = r'mover: (\d+) orders went over the network cards too, and (\d+) of them came there first'
    nothing, many = message(FORGET, 0), 150
    with tempfile.TemporaryDirectory() as logs:
        def went(rank): return re.findall(WENT, open(f'{logs}/said{rank}').read())
        result = four('mover', orders=[nothing] * many, logs=logs)
        counts = [went(rank) for rank in range(4)]
        judge(f'{many} orders go over the network cards too: {counts}',
              result[0][0] == 'stopped' and result[2] == [0] * 4 and counts[0] == [(str(many), '0')] and
              all([both for both, _ in one] == [str(many)] for one in counts), result)
        for rank in 1, 3:
            other = [nothing] * 4
            other[rank] = message(WARM)
            result = four('mover', orders=[nothing, other])
            fits = result[1][rank] == 'order 12 came over the network cards, and the engine gave another one, 4'
            # Over cables the message to rank 2 passes through a neighbour, which may be the one that has just stopped.
            lost = cables and result[1][2] == LOST
            judge(f'rank {rank} gets another order than the others', fits and
                  result[0] in [('failed', [rank])] + [('failed', sorted([rank, 2]))] * lost, result)
        if not cables:
            result = four('mover', each={2: {'RING_FAIL': 'create_comp_channel:1'}}, orders=[nothing] * 3, logs=logs)
            judge('one rank has no messages, so none goes over the cards', result[0][0] == 'stopped' and
                  result[2] == [0] * 4 and not any(map(went, range(4))), result)
    result = four('ringed', {'EXAM': 'late:2+11000'}, orders=[message(WARM)])
    judge('all wait for a rank that comes 11 s late', result[0][0] == 'stopped' and result[2] == [0] * 4, result)
    result = four('ringed', {'EXAM': 'late:1+36000'}, orders=[message(WARM)])
    # Over cables the late one finds what the others have sent, and it is the engine that stops it.
    waited = [bool(re.search(r'than 30 s: nothing came from rank 1|rail_wait_us=(29[5-9]|30\d)\d{5} ', it)) for it in result[1]]
    judge('nobody waits for one that comes 36 s late', result[0][0] == 'failed' and result[2] == [1] * 4 and
          all(waited[rank] for rank in (0, 2, 3)), result)
elif kind == 'wrong':
    # Order 34 connects the cards, which is refused by a card that is connected already.
    for order, state in [(36 if cables else 33, 'is open'), (34, None), (35, 'runs')]:
        result = four('ringed', again=order)
        judge(f'order {order} comes twice', result[0][0] == 'stop' and None not in result[2] and
              (state is None or result[1] == [f"order {order} doesn't come here: the ring {state}"] * 4), result)
    # Over cables a neighbour passes the order on to rank 2, and may end before it has. The 5 s that rank 2 waits then
    # are of the slow clock.
    result = four('ringed', {**LIVE, 'EXAM': 'error', 'RING_SLOW': '10'}, orders=[message(WARM)])
    judge('an exchange fails', result[0] == ('failed', [0, 1, 2, 3]) and
          all('what runs meanwhile failed' in it or cables and rank == 2 and it == LOST
              for rank, it in enumerate(result[1])), result)
    if not cables:
        # Rank 0 has to stay until its card has sent the order to rank 3 too.
        result = four('ringed', {**LIVE, 'EXAM': 'error', 'RING_SLOW': '10'}, {0: {'RING_LATE': '3,500000'}},
                      orders=[message(WARM)])
        judge('an exchange fails while an order is still on its way', result[0] == ('failed', [0, 1, 2, 3]) and
              all('what runs meanwhile failed' in it for it in result[1]), result)
elif kind == 'exam':
    with tempfile.TemporaryDirectory() as launches:
        os.environ.setdefault('TRACE_OUT', f'{launches}/{{rank}}.txt')
        result = four('ringed', LIVE, orders=[message(WARM)])
        judge('an exam', result[0][0] == 'stopped' and result[2] == [0] * 4, result)
        if result[0][0] == 'stopped' and not os.environ.get('WHOLE'):
            hints = [(int(re.search(r'(\d+) with hints', result[3][rank])[1]), fetched(os.environ['TRACE_OUT'].replace('{rank}', str(rank))))
                     for rank in range(4)]
            judge(f'hints given, and kernels that got one: {hints}', all(given == got for given, got in hints), result)
    print('\n'.join(result[3]))
elif kind == 'refused':
    # The first one is what the exam did until 24 December. In the others small bands are added up one band later.
    late = 'operation {} on the ring, {}, would come into the slot of operation {}, {}, which another rank may still'
    small, few = 'a band of 5120 x 4 bytes', 'a gather of 100 x 1 bytes'
    # Over cables more than 102 rows go in pairs, and then the exam has nothing that comes between.
    rows = 100 if cables else 600
    for bands, why in [(f'{rows}+7,4+2', late.format(4, few, 1, f'a band of {1280 * rows} x 4 bytes')),
                       # The exam does all twice, and only the second time there is something in the slot.
                       ('4*4', late.format(4, small, 1, small)), ('4*3', late.format(5, small, 2, small)),
                       ('600*3,4', None)]:
        # All see it, unless the others are gone before: then a rank only says that nothing comes from them. That takes
        # seconds of the slow clock, so it is not as slow as in the exam.
        result = four('ringed', {**LIVE, 'EXAM': f'bands:{bands}', 'RING_SLOW': '20'}, orders=[message(WARM)])
        fine = result[0][0] == 'stopped' and result[2] == [0] * 4 if why is None else \
            result[0] == ('failed', [0, 1, 2, 3]) and result[2] == [1] * 4 and any(why in it for it in result[1])
        judge(f'the bands {bands}', fine, result)
elif kind == 'prompt':
    # The kernels of the experts and of the attention's last product don't run here: `sends.cpp` stands in for their
    # sends and does nothing else of them. So this doesn't show that the real ones send.
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    run, more = Slots().run, int(os.environ.get('TOKENS', 1))
    # A message says how many pages the pass before it had, so they are made in the order in which they go.
    orders = [message(MAP, 2, 0, 1), message(WARM), run(1, [(0, 0, rows, 0)], rows)]
    orders += [run(2, [(0, rows + i, 1, 0)]) for i in range(more)]
    kernels, each = LIVE | FLAGS, {rank: dict(RAN.get(rank, {})) for rank in range(4)}
    if 'SHARES' in os.environ:
        kernels['TRACE_LIVE'] += ',pack_best,unpack_best,unpack_rows,unpack_word_rows'
        for rank in range(4): each[rank]['TRACE_SHARES'] = f'{rank}:{os.environ["SHARES"]}/shares{rank}'
    result = four('mover', kernels, each, orders=orders)
    judge(f'a prompt of {rows} tokens, and {more} more (the sends of the experts\' kernels are stand-ins)',
          result[0][0] == 'stopped' and result[2] == [0] * 4, result)
elif kind == 'digests':
    sys.path.insert(0, DIGESTS)
    import first as digests
    long, short, layer = int(sys.argv[3]) if len(sys.argv) > 3 else 48, first or 4, 6
    # One start is enough for all cases, since to load takes the longest. Each case has a slot for each of two turns.
    # A turn copies the rows of each place once for the prompt, and once for the token that comes after it.
    places = digests.HEAD
    cases = [
        (long, 'nothing changes', None, [], 0, ['PASS']),
        (short, f'rank 2 has another number after layer {layer}', 2, [layer + 1, 2 * places + layer + 1], 1,
         [f'after layer {layer}', f'1 of {short} rows', 'rank 0 and rank 2']),
        (short, 'it has that only the second time', 2, [2 * places + layer + 1], 1,
         [f'after layer {layer}', f'1 of {short} rows', 'the first turn of rank 2 and turn 2']),
        (short, 'rank 1 has it for the next token', 1, [places + layer + 1, 3 * places + layer + 1], 1,
         [f'from position {short} on', f'after layer {layer}', 'rank 0 and rank 1'])]
    slabs, spoilt = range(2 * len(cases)), collections.defaultdict(list)
    orders = [message(MAP, len(slabs), *slabs), message(WARM)]
    for case, (rows, _, rank, copies, _, _) in enumerate(cases):
        tokens = digests.prompt(rows)
        slots = Slots(tokens)
        def next_token(slot, rows=rows, tokens=tokens, slots=slots):
            def order(answer):
                tokens[rows:] = answer[-1:]
                return slots.run(2, [(slot, rows, 1, 0)])
            return order
        for slot in 2 * case, 2 * case + 1:
            orders += [slots.run(1, [(slot, 0, rows, 0)], rows), next_token(slot)]
        spoilt[rank] += [4 * places * case + copy + 1 for copy in copies]
    size = places * 128 * 40960
    each = {rank: {'TRACE_SPOIL': f'{size}:{",".join(map(str, spoilt[rank]))}', **RAN.get(rank, {})}
            for rank in range(4)}
    place = tempfile.mkdtemp(prefix='digests-', dir=os.environ.get('RING_TMP', '/tmp'))
    result = four('digests', LIVE | FLAGS, each, orders, logs=place)
    judge(f'prompts of {long} and {short} tokens and one more each, with digests', result[0][0] == 'stopped' and
          result[2] == [0] * 4, result)
    for case, (rows, what, _, _, end, words) in enumerate(cases):
        for rank in range(4):
            with open(f'{place}/said{rank}') as said, open(f'{place}/case{case}.{rank}', 'w') as out:
                for line in said:
                    # Four passes are of this case. A line without a pass belongs to all.
                    of = re.match(r'digest (?!test)\w+ (\d+)', line)
                    if not of or (int(of[1]) - 1) // 4 == case: out.write(line)
        found = subprocess.run([sys.executable, f'{DIGESTS}/first.py', 'mover', f'{place}/case{case}.{{rank}}',
                                '--prompts', str(rows)], stdout=subprocess.PIPE, text=True)
        fine = found.returncode == end and all(word in found.stdout for word in words)
        bad += not fine
        print(f'{"ok  " if fine else "BAD "} {what}: first.py ends with {found.returncode} and says\n{found.stdout}',
              end='', flush=True)
    if 'LOGS' in os.environ: subprocess.run(['cp', '-r', f'{place}/.', os.environ['LOGS']], check=True)
    subprocess.run(['rm', '-rf', place])
elif kind == 'tables':
    # What is wrong with the tables of one rank, with which order it stops, and what it says.
    place = tempfile.mkdtemp(prefix='tables-', dir=os.environ.get('RING_TMP', '/tmp'))
    def other(name, change):
        os.mkdir(f'{place}/{name}')
        for layer in LAYERS:
            for rank in range(4):
                file = f'engram_L{layer}_rank{rank}.bin'
                os.symlink(os.path.realpath(f'{folder}/tables/{file}'), f'{place}/{name}/{file}')
        change(f'{place}/{name}')
        return f'{place}/{name}'
    def twice(where):
        one, two = (f'{where}/engram_L1_rank{rank}.bin' for rank in range(2))
        subprocess.run(['cp', '--sparse=always', '--remove-destination', os.path.realpath(one), one], check=True)
        # The marks of files are about places like this one, and the made-up tables have a hole there.
        with open(one, 'r+b') as file: file.seek(1536 << 20); file.write(b'rows')
        os.remove(two)
        os.symlink(one, two)
    both = other('twice', twice)
    for what, when, word, case in [
        ('a table is missing', 'load', 'engram_L14_rank2.bin', dict(tables={2: other('none',
            lambda where: os.remove(f'{where}/engram_L14_rank2.bin'))})),
        ('there is no io_uring', 'load', 'no io_uring', dict(each={3: {'DISK_FAIL': 'setup:1'}})),
        ('two ranks have the same table', 'failed', 'engram_L1_rank1.bin is the same file as', dict(
            tables={0: both, 1: both}, orders=[message(MAP, 2, 0, 1), message(WARM)], each={rank: {'DISK_ROOT': '/'}
            for rank in range(2)}))]:
        result = four('mover', **case)
        judge(f'{what}: `{word}`', result[0][0] == when and any(word in said for said in result[1]), result)
    subprocess.run(['rm', '-rf', place])
elif kind == 'engram':
    for most in 16384, 8192:
        print(f'passes of up to {most} rows', flush=True)
        slots, lines = Slots(), []
        orders = [message(MAP, 8, *range(8)), message(WARM)]
        def prompt(slot, *chunks):
            start = 0
            for chunk in chunks:
                lines.extend(looked_up(start, chunk))
                last = start + chunk == sum(chunks)
                orders.append(slots.run(1 if last else 0, [(slot, start, chunk, 0)], sum(chunks)))
                start += chunk
        def write(*parts):
            """The rows of all parts follow each other, so that one line of the script has them."""
            rows = sum(count + drafts for _, _, count, drafts in parts)
            lines.extend(f'fetch {layer} {parts[0][1]} {rows}' for layer in LAYERS)
            orders.append(slots.run(2, parts))
        prompt(0, 100)
        # The second one launches the graph of the first one again.
        write((0, 100, 1, 0))
        write((0, 101, 1, 0))
        # Layer 14's rows go another way if there are more than 16.
        for slot, rows in (1, 200), (2, 208), (3, 216): prompt(slot, rows)
        write(*((slot, 192 + 8 * slot, 1, 7) for slot in (1, 2, 3)))
        prompt(4, 1000)
        prompt(5, 3000, 700)
        prompt(6, 7300)
        write((6, 7300, 1, 0))
        prompt(7, 128)
        orders += [message(KEEP, 7, 128, 1), message(FORGET, 1, 1)]
        place = tempfile.mkdtemp(prefix='engram-', dir=os.environ.get('RING_TMP', '/tmp'))
        kernels = {'LD_PRELOAD': f'{folder}/tables/libkernel.so:{folder}/libcuda.so.1'}
        # An emulated mover may come to an exchange more than 5 s after the others.
        if 'RING_SLOW' in os.environ:
            kernels['LD_PRELOAD'] += f':{folder}/verbs/libslow.so'
            kernels['RING_SLOW'] = os.environ['RING_SLOW']
        result = four('mover', kernels, {rank: {'ENGRAM_OUT': f'{place}/{rank}'} for rank in range(4)}, orders,
                      most=most)
        judge('prompts and slots that write', result[0][0] == 'stopped' and result[2] == [0] * 4, result)
        with open(f'{place}/script', 'w') as script: script.write('\n'.join(lines) + '\n')
        # `files` writes beside the tables, where another exam may do the same at this moment.
        for table in os.listdir(f'{folder}/tables'):
            if not table.startswith('expect'): os.symlink(f'{folder}/tables/{table}', f'{place}/{table}')
        subprocess.run([f'{folder}/tables/files', 'numbers', place, f'{place}/script'], check=True)
        for rank in range(4):
            wrong, tokens = other_rows(f'{place}/{rank}', f'{place}/expect{rank}', lines)
            bad += bool(wrong)
            print(f'{"BAD " if wrong else "ok  "} rank {rank}: the rows of {tokens} tokens are as in ds41-fast',
                  *([f'before {wrong}'] if wrong else []), flush=True)
        subprocess.run(['rm', '-rf', place])
elif kind == 'misfit':
    def told(at, change):
        """Alters what rank 2 tells after its `at`th order from `cards`. Step 1 is to load."""
        def alter(step, told):
            if step == at + 1: change(told[2], told)
        return alter
    def put(place, value):
        def change(mine, _): mine[place] = value(mine[place])
        return change
    def same_address(mine, told): mine[14:18] = told[0][14:18]
    cases = [
        ('another rank', told(1, put(1, lambda _: 3)), [(2, WHY[1])]),
        ('another layout', told(1, put(2, lambda word: word ^ 1)), [(2, WHY[2])]),
        ('two rails from another size on', told(1, put(6, lambda _: 65536)), [(2, WHY[2])]),
        ('the address of rank 0', told(1, same_address), [(2, WHY[3])]),
        ('it could not open its cards', told(1, put(0, lambda _: 2)), [(2, WHY[0])]),
        ('it could not connect', told(2, put(0, lambda _: 2)), [(2, WHY[0])]),
        ('it heard nothing over the ring', told(3, put(0, lambda _: 2)), [(2, WHY[0])]),
    ]
    for what, change, why in cases:
        result = four(change=change)
        judge(what, result[0] == ('stop', why) and result[2] == [1] * 4, result)
    # Messages go only if all ranks can send them to all others.
    result = four(change=told(2, put(2, lambda _: 0)))
    judge('one way for messages is missing', result[0] == ('stopped', 0) and result[2] == [0] * 4, result)
    for what, rails in [] if cables else [('a card that is not there', {'one': 'mlx5_9'}),
                        ('an address that is not there', {'index': 77})]:
        result = four(rails={2: rails})
        judge(what, result[0] == ('stop', [(2, WHY[0])]) and result[2] == [1] * 4, result)
elif kind == 'cabling':
    def cabling(what, sayers, names, settings={}, rails={}):
        """Starts, and expects that these ranks stop it, and that each names itself and these cards."""
        result = four(settings=settings, rails=rails)
        fine = result[0] == ('stop', [(rank, WHY[0]) for rank in sayers]) and result[2] == [1] * 4
        for rank in sayers:
            text = result[1][rank]
            fine = fine and f'rank {rank}' in text and all(name in text for name in names[rank])
        judge(what, fine, result)
        for rank in sayers: print(f'      rank {rank}: {result[1][rank]}')
    ports = [['rocep1s0f0', 'roceP2p1s0f0'], ['rocep1s0f1', 'roceP2p1s0f1']]
    def port(rank, to): return ports[(to == (rank + 1) % 4) != (rank % 2 == 0)]
    for cable in range(4):
        one, two = cable, (cable + 1) % 4
        cabling(f'no cable between ranks {one} and {two}', sorted([one, two]),
            {one: port(one, two)[:1] + [f'rank {two}'], two: port(two, one)[:1] + [f'rank {one}']},
            {'RING_CABLING': f'missing:{cable}'})
    for rank in range(4):
        before, after = (rank + 3) % 4, (rank + 1) % 4
        cabling(f'the two cables of rank {rank} are swapped', sorted([before, rank, after]),
            {rank: ports[0] + ports[1], before: port(before, rank) + [f'rank {rank}'],
             after: port(after, rank) + [f'rank {rank}']}, {'RING_CABLING': f'swapped:{rank}'})
    def rename(node):
        node['roce_peer_hcas']['3'][0] = 'mlx5_9'
        node['roce_subnets']['mlx5_9'] = node['roce_subnets'].pop('rocep1s0f0')
    cabling('a card in the map that is not there', [2], {2: ['mlx5_9', 'rank 3', 'rocep1s0f0']}, rails={2: rename})
    def swap(node):
        peers = node['roce_peer_hcas']
        peers['1'], peers['3'] = peers['3'], peers['1']
    cabling('the cards of two cables are swapped in one map', [1, 2, 3], {1: port(1, 2), 2: ports[0] + ports[1],
        3: port(3, 2)}, rails={2: swap})
    def other_net(node): node['roce_subnets']['roceP2p1s0f1'] = '10.9.9.0/24'
    cabling('another network in one map', [2], {2: ['roceP2p1s0f1', '10.9.9.0', 'rank 1']}, rails={2: other_net})
    cabling('a rank that the map lacks', [2], {2: ['rank 2']}, rails={2: lambda node: node.update(rank=7)})
elif kind == 'still':
    for thread, rank in [(thread, rank) for thread in ('proxy', 'mesh') for rank in range(4)]:
        held = {'SPARKNET_REAL': f'{folder}/verbs/sparknet_held.so', 'SPARKNET_STUCK': f'{thread}:3'}
        # The clock goes slower for the interpreter, but not as slow as in the exam, since this waits for its end.
        settings = {'EXAM': 'what goes'} if thread == 'proxy' else {**LIVE, 'EXAM': 'sums', 'RING_SLOW': '10'}
        result = four('ringed', settings, {rank: held}, orders=[message(WARM)])
        near = [other for other in range(4) if other not in (rank, rank ^ 2)]
        if thread == 'proxy':
            cable = f'nothing came from rank {rank} over the cable to rank {rank} ('
            fine = all(cable in result[1][one] for one in near) \
                and f'nothing came from rank {rank}, neither way around' in result[1][rank ^ 2] \
                and "this rank's own thread sparknet-proxy stands still" in result[1][rank]
        else:
            # On a busy computer the thread may do more in each round. Then it already stands still when it should pass
            # rank 0's order on to rank 2, which never begins, and the others miss that rank.
            fine = any(f"rank {rank} didn't pass on what rank {one ^ 2} sent, over the cable" in result[1][one]
                       for one in near) or rank in (1, 3) and result[1][2] == LOST
        judge(f'the thread sparknet-{thread} of rank {rank} stands still',
              fine and result[0] == ('failed', [0, 1, 2, 3]) and result[2] == [1] * 4, result)
        for one in range(4): print(f'      rank {one}: {result[1][one]}', flush=True)
elif kind == 'broken':
    # Each call that can fail, at some of the times that it is made, in one rank. `run.py` has the numbers.
    calls = {'get_device_list': 1, 'open_device': 2, 'alloc_pd': 2, 'create_cq': 9, 'reg_mr': 12, 'create_qp': 15,
             'query_gid': 2, 'modify_qp': 45, 'post_recv': 200, 'post_send': 8, 'poll_cq': 200, 'wc': 8, 'cut': 4,
             'mute': 4}
    if cables:
        calls = {'get_device_list': 8, 'open_device': 8, 'query_port': 8, 'query_gid_ex': 20, 'alloc_pd': 8,
                 'create_cq': 14, 'reg_mr': 12, 'create_qp': 18, 'modify_qp': 54, 'post_send': 8, 'poll_cq': 200,
                 'wc': 8, 'cut': 4, 'pull': 4, 'mute': 4}
    ends = collections.Counter()
    for seed in range(first, first + count):
        r = random.Random(seed)
        rank, turn = r.randrange(4), seed % (len(calls) + 2)
        if turn >= len(calls):
            kill = rank, r.randrange(0, 5)
            what, result = f'rank {rank} dies before step {kill[1]}', four(kill=kill)
        else:
            call = list(calls)[turn]
            nth = 1 if seed < len(calls) else r.randrange(1, calls[call] + 1)
            what = f'{call} {nth} of rank {rank}'
            result = four(each={rank: {'RING_FAIL': f'{call}:{nth}'}})
        outcome, last, codes, _ = result
        well = outcome[0] == 'stopped' and codes == [0] * 4
        # Either nobody noticed, or all agreed on a way around it, or all stop. No process waits for ever.
        stops = None not in codes and (
            any(codes) if outcome[0] == 'failed' else outcome[0] in ('stop', 'load') and all(codes))
        ends['went on' if well else outcome[0]] += 1
        judge(what, well or stops, result)
    print(f'{count} starts with a failure: {dict(ends)}')
print(f'{bad} bad')
sys.exit(bad > 0)
