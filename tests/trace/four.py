#!/usr/bin/env python3
"""Four movers on this machine, with stand-ins for the GPUs and the network cards, that find each other through their
pipes as the engine's processes let them.

    four.py FOLDER KIND [COUNT] [SEED] [cables]

FOLDER is what `four.sh` fills. The package `cards` decides here what each mover gets next, as it does in the engine:
`cards_run` asks it. KIND is

- `start`: the mover itself starts, does nothing, and stops.
- `exam`: `ringed` starts, uses the ring in every way that the mover does, and stops. The ring's kernels really run.
  EXAM=gathers does only what begins with that, see `Exam::all`.
- `prompt`: the mover itself runs a prompt of COUNT tokens, or 100, and then TOKENS more, one after the other, or one.
  Only the ring's kernels run. So the numbers mean nothing, but every order has to be answered, by all ranks alike.
- `broken`: a call of one rank fails, or its process dies, at COUNT places from SEED on. All four have to stop.
- `misfit`: one rank says something that doesn't fit to the others. All have to stop with the same reason.
- `cabling`: a cable is missing, two are swapped, or a map is wrong. Each rank at that place has to name its card.

With `cables` the ranks are in a ring of cables. Then they use the real library of SparkNet, on the stand-in for
libibverbs, and FOLDER needs what `four.sh` makes with its last argument. A folder in CALLS gets what each asks that
library for, in `calls0` to `calls3`. `run.py` in `verbs` compares it with ds41-fast (`like`).

All but `start` use `ringed bare`, which has the ring of the mover and no weights. The mover loads them first, and that
takes a minute on a free machine and ten on a busy one. WHOLE=1 loads them in every kind.
"""
import collections, json, os, random, re, select, struct, subprocess, sys, tempfile, time

sys.path.append(f'{os.path.dirname(os.path.abspath(__file__))}/verbs')
from ring_map import ring_map

cables = 'cables' in sys.argv
if cables: sys.argv.remove('cables')

folder, kind = os.path.abspath(sys.argv[1]), sys.argv[2]
count, first = int(sys.argv[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 0
LOAD, MAP, WARM, RUN, STOP, OPEN = 1, 2, 4, 5, 17, 33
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
               'RING_SEA': f'{place}/sea', 'RING_RANK': str(rank), 'RING_SEED': '1',
               'EXAM': os.environ.get('EXAM', ''), **settings}
        if program == 'mover':
            # It fills what this file says is free with rows of the Engram, and not the memory of this machine.
            env['TRACE_MEMINFO'] = f'{folder}/tables/meminfo'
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
        self.said.seek(0)
        return self.said.read().strip().split('\n')[-1]

def reason(answer):
    if answer is None: return 'nothing'
    if answer[0] != FAILED: return f'an answer of kind {answer[0]}'
    return struct.pack(f'<{len(answer) - 3}I', *answer[3:])[:answer[2]].decode()

def four(program='ringed', settings={}, each={}, orders=(), change=None, rails={}, kill=None):
    """Lets four movers start, carry out `orders` and stop. Returns how they went: what `cards` decided, what each said
    last, and how its process ended. `change` may alter what a rank tells the others, and `kill` is a rank and the
    step at which its process dies. `rails` has the names of a rank's cards, or in a ring of cables what alters its
    map."""
    tables = f'{folder}/tables'
    how = [f'{tables}/engram_hash_meta_1214.bin', tables] if program == 'mover' else (
        [] if os.environ.get('WHOLE') else ['bare'])
    place = tempfile.mkdtemp(prefix='four-', dir=os.environ.get('RING_TMP', '/tmp'))
    ranks = [Rank(rank, place, program, how, {**settings, **each.get(rank, {})}) for rank in range(4)]
    step, last, outcome = 0, [None] * 4, None
    def all_do(messages, patience=PATIENCE):
        nonlocal step, last
        if kill and kill[1] == step: ranks[kill[0]].run.kill()
        step += 1
        for rank, data in zip(ranks, messages): rank.give(data)
        last = [rank.answer(patience) for rank in ranks]
        return last
    load = [message(LOAD, rank, 16384, 819456, 2048, 0, *text(f'{folder}/pack/rank{rank}.ds41')) for rank in range(4)]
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
        answers = all_do([struct.pack(f'<{len(words)}I', *words) for words in say])
        told = [list(rank.decides.tell(answer or [])) for rank, answer in zip(ranks, answers)]
        if change: change(step, told)
        heard = [rank.decides.hear([word for one in told for word in one]) for rank in ranks]
        # What all hear is the same, so they do the same.
        assert all(one == heard[0] for one in heard), heard
        if heard[0][0] == 'give': say = [heard[0][1]] * 4
        else: outcome = heard[0]
    if outcome[0] == 'ready':
        for order in [*orders, message(STOP)]:
            answers = all_do([order] * 4, 3000)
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
    subprocess.run(['rm', '-rf', place])
    return outcome, [reason(answer) for answer in last], codes, said

# The interpreter takes long for big sums, so the clock of the ring's 5 s goes slower.
LIVE = {'TRACE_LIVE': 'wait_for_credit,reserve,wait_for_peers,end_after_wait,update_streams_from_sums',
        'LD_PRELOAD': f'{folder}/verbs/libslow.so', 'RING_SLOW': '200'}
bad = 0
def judge(what, fine, result):
    global bad
    bad += not fine
    outcome, last, codes, said = result
    print(f'{"ok  " if fine else "BAD "} {what}: {outcome}, ends {codes}')
    if not fine or os.environ.get('LOUD'):
        for rank in range(4): print(f'      rank {rank}: {last[rank]!r}, {said[rank]!r}')
    sys.stdout.flush()

if kind == 'start':
    for turn in range(int(sys.argv[3]) if len(sys.argv) > 3 else 1):
        result = four('mover', {'RING_SEED': str(turn), 'RING_DELAY': str([0, 30, 300][turn % 3])})
        judge('four movers start and stop', result[0] == ('stopped', 1) and result[2] == [0] * 4, result)
    # Without messages between the ranks, none of them uses any, whoever lacks them. SparkNet has them, or it fails.
    if not cables:
        result = four('mover', each={2: {'RING_FAIL': 'create_comp_channel:1'}})
        judge('rank 2 has no messages', result[0] == ('stopped', 0) and result[2] == [0] * 4, result)
elif kind == 'exam':
    result = four('ringed', LIVE, orders=[message(WARM)])
    judge('an exam', result[0][0] == 'stopped' and result[2] == [0] * 4, result)
    print('\n'.join(result[3]))
elif kind == 'prompt':
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    had = [0] * 4
    def run(kind, start, count, prompt):
        """A pass of slot 0, laid out as in `mover/src/work.rs`. `had`: the pages of each table in the last one."""
        work = [kind, 0, 40, 0, 1, 0, start, count, *range(1000 + start, 1000 + start + count), 0]
        for table in range(4):
            # The first three have an entry for two tokens, and the last one has one for each. A page has 64.
            entries = start + count if table == 3 else (start + count) // 2
            pages = -(-entries // 64)
            work += [had[table], pages - had[table], *range(512 * table + had[table], 512 * table + pages)]
            had[table] = pages
        return message(RUN, 0, 1, prompt, 42, 0, 0, 0, 0, len(work), *work)
    more = int(os.environ.get('TOKENS', 1))
    after = [run(2, rows + i, 1, 0) for i in range(more)]
    result = four('mover', LIVE, orders=[message(MAP, 2, 0, 1), run(1, 0, rows, rows), *after])
    judge(f'a prompt of {rows} tokens, and {more} more', result[0][0] == 'stopped' and result[2] == [0] * 4, result)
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
