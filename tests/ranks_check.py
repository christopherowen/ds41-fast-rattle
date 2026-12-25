#!/usr/bin/env python3
"""Runs all four ranks as processes that talk over loopback: `ranks_run` as rank 0 and three `engine`s. This script plays
their movers, and gives rank 0 its orders.

    tests/ranks_check.py COUNT SEED ./ranks_run ./engine [SLOWER]

COUNT is how many clusters to start. Some are a ring of cables, and the others have a switch. Each connects its movers, gets
some orders, and in most of them one of these happens:

- A mover has no memory for slabs. No rank may keep them then, and all go on.
- A mover fails, ends, or says something that is no answer. An engine is killed. A mover is too slow.
- A mover's network cards don't work, or don't fit to the others.
- An engine has another build, or it isn't there at all.

Every mover has to get the orders that rank 0 was given, in their order and nothing else, but for what a missing `Map` takes
back. Rank 0 has to name what happened. If no order can come any more, every engine has to end by itself, soon, and to say
that it didn't end well. After `Stop` all have to end well."""

import fcntl
import os
import random
import select
import signal
import struct
import subprocess
import sys
import threading
import time

CLUSTERS, SEED, LEAD, ENGINE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
LOAD, MAP, UNMAP, WARM, KEEP, FORGET, RESET, STOP = 1, 2, 3, 4, 10, 12, 13, 17
DONE, FULL, FAILED = [1, 0], [2, 0], [5, 2, 3, 0x796877]
CABLES = '/etc/sparknet/ring4.map'
# On a slow computer, or under an emulator, all may take longer.
SLOWER = int(sys.argv[5]) if len(sys.argv) > 5 else 1
MOST, SOON = 700 * SLOWER, 15 * SLOWER
stopped = False


class Closed(Exception):
    pass


def pack(words):
    return struct.pack(f'<{len(words)}I', *words)


def high_pipe():
    ends = os.pipe()
    high = [fcntl.fcntl(end, fcntl.F_DUPFD_CLOEXEC, 10) for end in ends]
    for end in ends: os.close(end)
    return high


class Mover(threading.Thread):
    """Answers each order. `plan` says what it does at the order with that number instead."""

    def __init__(self, rank, plan, dice):
        super().__init__(daemon=True)
        self.rank, self.plan, self.dice, self.got = rank, plan, dice, []
        # Not 3 and 4, which the engine's own ones become.
        (self.orders, self.engine_orders), (self.engine_answers, self.answers) = high_pipe(), high_pipe()

    def read(self, count):
        parts = b''
        while len(parts) < count:
            part = os.read(self.orders, count - len(parts))
            if not part: raise Closed
            parts += part
        return parts

    def say(self, words):
        data = pack(words)
        # Pieces may come one after another.
        cut = self.dice.randrange(1, len(data)) if self.dice.random() < 0.3 else len(data)
        os.write(self.answers, data[:cut])
        if cut < len(data):
            time.sleep(0.002)
            os.write(self.answers, data[cut:])

    def answer(self, order):
        if order[0] in (33, 36):
            sizes = [7] * 10
            if self.plan.get('misfit'): sizes[self.dice.randrange(10)] += 1
            rank = 3 - self.rank if self.plan.get('liar') else self.rank
            count = 105 if order[0] == 33 else 207
            return [order[0], count, rank, *sizes, 0, 0, *([10, 0, 0, self.rank] * 2), *([self.rank] * (count - 21))]
        if order[0] == 34: return [34, 4, *[int(not (self.plan.get('mute') and other == (self.rank + 1) % 4)) for other in range(4)]]
        if order[0] == 35: return [35, 0]
        return DONE

    def run(self):
        try:
            while True:
                head = struct.unpack('<2I', self.read(8))
                order = [*head, *struct.unpack(f'<{head[1]}I', self.read(4 * head[1]))]
                self.got.append(order)
                what = self.plan.get(len(self.got) - 1)
                if self.dice.random() < 0.3: time.sleep(self.dice.random() * 0.01)
                if what == 'end': break
                if what == 'slow': time.sleep(1.2 * SLOWER)
                if what == 'silent': continue
                if what == 'garbage':
                    self.say([self.dice.randrange(6, 1 << 32), self.dice.randrange(1 << 32)])
                    continue
                if what == 'full':
                    self.say(FULL)
                    continue
                if what == 'fail':
                    self.say(FAILED)
                    break
                self.say(self.answer(order))
                if order[0] == STOP: break
        except (Closed, BrokenPipeError):
            pass
        os.close(self.orders)
        os.close(self.answers)


class Cluster:
    def __init__(self, dice, plans, port, change, cables):
        self.movers = [Mover(rank, plans.get(rank, {}), dice) for rank in range(4)]
        self.engines, self.lead = [], None
        job = dice.randrange(1, 1 << 64)
        for rank, mover in enumerate(self.movers):
            names = {
                '--rank': rank, '--job': job, '--build': 11 + (change == ('build', rank)), '--weights': 12, '--table': 13,
                '--leader': f'127.0.0.1:{port}', '--card': 'rocep1s0f0', '--other-card': 'roceP2p1s0f0', '--gid': 3, '--cpu': 'none',
                '--pack': f'/packs/rank{rank}.ds41', '--tokenizer': '/t', '--port': 8199, '--slots': 64, '--kv-tokens': 20971520,
                '--max-model-len': 1048576, '--floor-mib': 3072, '--chain': 4, '--checkpoints-mib': 256,
                '--map': CABLES if cables else 'none', '--sees': 0,
            }
            if change == ('missing', rank):
                self.engines.append(None)
                continue
            words = [str(word) for pair in names.items() for word in pair]
            orders, answers = mover.engine_orders, mover.engine_answers
            shell = f'exec 3>&{orders} 4<&{answers} {orders}>&- {answers}<&-; exec "$0" "$@"'
            self.engines.append(subprocess.Popen(
                ['bash', '-c', shell, LEAD if rank == 0 else ENGINE, *words], pass_fds=(orders, answers),
                stdin=subprocess.PIPE if rank == 0 else subprocess.DEVNULL, stdout=subprocess.PIPE if rank == 0 else subprocess.DEVNULL,
                stderr=subprocess.PIPE))
        for mover in self.movers:
            os.close(mover.engine_orders)
            os.close(mover.engine_answers)
            mover.start()

    def hear(self, limit):
        """What rank 0 says, or nothing if it is gone."""
        out, data, end = self.engines[0].stdout.fileno(), b'', time.time() + limit
        while len(data) < 4 or len(data) < 4 + 4 * struct.unpack('<I', data[:4])[0]:
            if not select.select([out], [], [], max(0, end - time.time()))[0]: raise AssertionError('rank 0 says nothing')
            part = os.read(out, 4 if len(data) < 4 else 65536)
            if not part: return None
            data += part
        return list(struct.unpack(f'<{len(data) // 4 - 1}I', data[4:]))

    def ask(self, words, limit=SOON):
        try:
            os.write(self.engines[0].stdin.fileno(), pack([len(words), *words]))
        except BrokenPipeError:
            return None
        return self.hear(limit)

    def ends(self, who, limit=SOON):
        """How these engines end."""
        end = time.time() + limit
        for rank in who:
            try:
                self.engines[rank].wait(max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                raise AssertionError(f'the engine of rank {rank} goes on') from None
        return [self.engines[rank].returncode for rank in who]

    def close(self):
        for engine in self.engines:
            if engine is None: continue
            if engine.poll() is None: engine.kill()
            engine.wait()
        for mover in self.movers: mover.join(5)


def text(words):
    data = words.encode()
    return [len(data), *struct.unpack(f'<{(len(data) + 3) // 4}I', data + b'\0' * (-len(data) % 4))]


def load(rank):
    body = [rank, 16384, 1024 * 80, 2048, 0, *text(f'/packs/rank{rank}.ds41')]
    return [LOAD, len(body), *body]


def listed(kind, those):
    return [kind, len(those) + 1, len(those), *those]


def next_order(dice, slabs, slots):
    """An order that can come now, and the slabs after it."""
    pick = dice.random()
    if pick < 0.5:
        free = [slab for slab in range(40) if slab not in slabs]
        some = sorted(dice.sample(free, dice.randrange(1, 4)))
        return listed(MAP, some), slabs | set(some)
    if pick < 0.6 and slabs:
        some = sorted(dice.sample(sorted(slabs), 1))
        return listed(UNMAP, some), slabs - set(some)
    return listed(RESET, sorted(dice.sample(range(slots), dice.randrange(1, 5)))), slabs


def one(seed, port):
    dice = random.Random(seed)
    what = dice.choice(['nothing', 'nothing', 'full', 'full', 'fail', 'end', 'garbage', 'silent', 'slow', 'killed', 'killed', 'misfit', 'liar', 'mute', 'build', 'missing'])
    victim = dice.randrange(1, 4) if what in ('build', 'missing') else dice.randrange(4)
    count = dice.randrange(3, 14)
    # The first four that a mover gets are `Load` and those of the network cards.
    when = dice.randrange(4, 4 + count) if dice.random() < 0.7 or what in ('full', 'slow', 'silent') else dice.randrange(4)
    plans = {}
    if what in ('misfit', 'liar', 'mute'): plans[victim] = {what: True}
    if what in ('fail', 'end', 'garbage', 'silent', 'slow'): plans[victim] = {when: what}
    cables = dice.random() < 0.4
    global last
    cluster = last = Cluster(dice, plans, port, (what, victim) if what in ('build', 'missing') else None, cables)
    others = [rank for rank in range(4) if cluster.engines[rank]]
    try:
        first = cluster.hear(40)
        if what in ('build', 'missing'):
            assert first == [0], f'{what}: rank 0 says {first}'
            # Without one of them, the others go on looking until 120 seconds are over. Once is enough to see that they stop then.
            global stopped
            waits = what == 'missing' and not stopped
            codes = cluster.ends([0] if what == 'missing' and stopped else others, 125 if waits else SOON)
            stopped = stopped or waits
            assert all(code == 1 for code in codes), f'the engines end with {codes}'
            assert all(mover.got == [] for mover in cluster.movers), 'a mover has got something'
            return what
        assert first == [1], f'rank 0 says {first}'
        given = [[load(rank)] for rank in range(4)]
        killed = what == 'killed'

        def broken(answer, ranks=None):
            """No order can come any more. Rank 0 knows which rank it was, unless it was killed itself."""
            if ranks is not None and not (killed and victim == 0): assert answer in ranks, f'{what} at rank {victim}: rank 0 says {answer}'
            cluster.engines[0].stdin.close()
            alive = [rank for rank in range(4) if not (killed and rank == victim)]
            codes = cluster.ends(alive)
            assert all(code == 1 for code in codes[1:] if 0 in alive) or codes, 'an engine ends well'
            assert all(codes[alive.index(rank)] == 1 for rank in alive if rank), f'the engines end with {codes}'
            cluster.close()
            for rank, mover in enumerate(cluster.movers):
                assert mover.got == given[rank][:len(mover.got)], f'mover {rank} got {mover.got}, and not a part of {given[rank]}'
                assert len(mover.got) + 1 >= len(given[rank]) or mover.got == given[rank][:len(mover.got)]
            return what

        def kill():
            time.sleep(dice.random() * 0.01)
            cluster.engines[victim].send_signal(dice.choice([signal.SIGKILL, signal.SIGTERM]))

        if killed and when < 4: threading.Thread(target=kill).start()
        answer = cluster.ask([1, MOST, *load(0)])
        early = what in ('fail', 'end', 'garbage', 'killed') and when < 4
        if answer != [10, 1]:
            assert early, f'Load: {answer}'
            return broken(answer, [[12, victim], None, [3], [13]])
        offers = [cluster.movers[rank].answer([36 if cables else 33]) for rank in range(4)] if what not in ('misfit',) else None
        answer = cluster.ask([2, MOST])
        for rank in range(4):
            given[rank] += [cluster.movers[rank].got[1]] if len(cluster.movers[rank].got) > 1 else []
        bad = what in ('misfit', 'liar') or early
        if answer is None or answer[0] != 20:
            assert bad, f'{what}: connect: {answer}'
            if answer is not None and answer[0] == 22:
                if what == 'liar': assert victim in answer[1:]
                elif what == 'misfit': assert answer[1:] == ([1, 2, 3] if victim == 0 else [victim]), f'misfit at {victim}: {answer}'
                else: assert answer[1:] == [victim], f'{what} at {victim}: {answer}'
            else: assert killed, f'{what}: connect: {answer}'
            cluster.engines[0].stdin.close()
            codes = cluster.ends([rank for rank in range(1, 4) if not (killed and rank == victim)])
            assert all(code == 1 for code in codes), f'the engines end with {codes}'
            return what
        assert not (what in ('misfit', 'liar')), f'{what}: connect: {answer}'
        assert answer == [20, int(what != 'mute')]
        size = 207 if cables else 105
        for rank, mover in enumerate(cluster.movers):
            got = mover.got
            assert [order[0] for order in got] == [1, 36 if cables else 33, 34, 35], f'mover {rank} got {got}'
            assert got[0] == load(rank)
            if cables: assert got[1] == [36, len(text(CABLES)), *text(CABLES)]
            else: assert got[1][:3] == [33, got[1][1], 3] and got[1][1:] == cluster.movers[0].got[1][1:]
            assert got[2] == cluster.movers[0].got[2] and got[2][1] == 4 * size
            assert all(got[2][2 + size * other:][:size] == offers[other][2:] for other in range(4)), 'the offers are mixed up'
            assert got[3] == [35, 2, int(what != 'mute'), 0xffffffff] or got[3][:3] == [35, 2, int(what != 'mute')]
            given[rank] = list(got)
        slabs, full = set(), 0
        for number in range(4, 4 + count):
            order, after = next_order(dice, slabs, 64)
            if what == 'full' and order[0] == MAP and dice.random() < 0.6:
                refuse = [rank for rank in range(4) if dice.random() < 0.4]
                for rank in refuse: cluster.movers[rank].plan[len(given[rank])] = 'full'
            else: refuse = []
            for rank in range(4): given[rank].append(order)
            if killed and number == when: threading.Thread(target=kill).start()
            answer = cluster.ask([1, MOST, *order])
            if refuse:
                assert answer == [11], f'full at {refuse}: {answer}'
                full += 1
                for rank in range(4):
                    if rank not in refuse and len(refuse) < 4: given[rank].append(listed(UNMAP, order[3:]))
                continue
            if answer == [10, 1]:
                assert not (what in ('fail', 'end', 'garbage', 'silent') and number >= when), f'{what} at {victim}: {answer}'
                slabs = after
                continue
            if what == 'silent' or what == 'slow':
                if victim == 0 and what == 'slow': raise AssertionError(f'slow at 0: {answer}')
                assert number == when and answer == [14, victim], f'{what} at {victim}: {answer}'
                return broken(answer)
            assert what in ('fail', 'end', 'garbage', 'killed') and number >= when, f'{what} at {victim}, order {number}: {answer}'
            return broken(answer, [[12, victim], None, [3], [13]])
        if killed:
            cluster.engines[victim].wait(SOON)
            # The others may still get this one.
            for rank in range(4): given[rank].append(listed(RESET, [1]))
            return broken(cluster.ask([1, MOST, *listed(RESET, [1])]), [[12, victim], None, [3], [13]])
        for rank in range(4): given[rank].append([STOP, 0])
        answer = cluster.ask([1, MOST, STOP, 0])
        assert answer == [10, 1], f'Stop: {answer}'
        cluster.engines[0].stdin.close()
        codes = cluster.ends(range(4))
        assert codes == [0] * 4, f'the engines end with {codes}'
        cluster.close()
        for rank, mover in enumerate(cluster.movers):
            assert mover.got == given[rank], f'mover {rank} got {mover.got}, not {given[rank]}'
        return what + (' and slabs that some ranks had no memory for' if full else '')
    finally:
        cluster.close()


counts = {}
for number in range(CLUSTERS):
    seed = SEED * 1_000_000 + number
    try:
        said = one(seed, 20_000 + number % 20_000)
    except AssertionError as wrong:
        print(f'cluster {seed}: {wrong}')
        print(*(f'rank {rank} ends with {engine.returncode}: {engine.stderr.read().decode()}' for rank, engine in enumerate(last.engines) if engine), sep='\n')
        print(*(f'mover {mover.rank}, with {mover.plan}, got {mover.got}'[:300] for mover in last.movers), sep='\n')
        sys.exit(1)
    counts[said] = counts.get(said, 0) + 1
for said, count in sorted(counts.items()): print(f'{count:6} {said}')
print(f'all {CLUSTERS} clusters did what they had to')
