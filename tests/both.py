#!/usr/bin/env python3
"""The real engine with the real movers, as `launch/start.sh` starts them on four Sparks. Here all of it is on one
computer without a GPU.

    tests/both.py ENGINE MOVER FOUR [NAME...]

ENGINE and MOVER are the programs. FOUR is the folder that `tests/trace/four.sh` fills: stand-ins for the driver, the
network cards and the disk, packs, tables of the Engram, and SparkNet's library for the ring of cables. `whole.py` has
the real engine with toys for movers, and `trace/four.py` has the real movers with a script for the engine. Only here
do both meet.

`Switch` has the four ranks at a switch, and `Ring` has them in a ring of cables.

Only those of the ring's kernels run that wait or signal, and `trace/sends.cpp` sends for the others. So the tokens
mean nothing. What it shows: each order that the engine gives is one that the mover takes, each answer is one that the
engine expects, all ranks go on together, and they stop.

If there is strace (`STRACE` says how to call it), each rank keeps what went through the engine's two pipes, and the
test prints it. The clock of the movers goes `RING_SLOW` times slower, or 10 times, so that the ring doesn't give up on
a kernel that is interpreted. In a ring of cables it is 5 times. When all stop there, one rank is the first to leave,
and another may wait a second for its last word. Ten of those would be more than the engine gives it. With `RAN=FOLDER`
each mover lists the kernels that ran there. The limits of the engine are those that it always has."""

import json
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import whole
from whole import Answer, words

sys.path.append(str(whole.HERE / 'trace' / 'verbs'))
from ring_map import ring_map

ORDERS = {1: 'Load', 2: 'Map', 3: 'Unmap', 4: 'Warm', 5: 'Run', 6: 'Draft', 7: 'Cut', 8: 'Branch', 9: 'Join',
          10: 'Keep', 11: 'Restore', 12: 'Forget', 13: 'Reset', 14: 'Replay', 15: 'Sample', 16: 'Ahead', 17: 'Stop',
          32: 'Experts', 50: 'Redraw', 51: 'Weigh', 56: 'Follow', 57: 'Row'}
DONE, TOKENS, FAILED = 1, 3, 5
# The same script on all ranks, since `start.sh` compares them. The name of a node ends with its rank.
MOVER_HERE = '''#!/bin/bash
rank=${{HOME: -1}}
export RING_RANK=$rank DISK_SEED=$rank RING_SEA="$NODES/sea" RING_SEED=1 DISK_ROOT=/ {settings}
[ -z "$RAN" ] || export TRACE_RAN="$RAN/ran$rank"
export LD_PRELOAD={four}/libmemory.so:{four}/tables/libdisk.so:{four}/verbs/libslow.so
exec "$NODES/bin/mover" "$@"
'''
# So many MiB of memory are free for the scripts. What the movers see is in `meminfo`.
AWK = '''#!/bin/bash
case "$*" in *MemAvailable*) echo 117000; exit ;; esac
exec /usr/bin/awk "$@"
'''


class Switch(whole.Whole):
    cables = False

    @classmethod
    def setUpClass(cls):
        """It needs no toys."""
        cls.built = Path(tempfile.mkdtemp(prefix='both-'))
        cls.addClassCleanup(shutil.rmtree, cls.built, ignore_errors=True)
        (cls.built / 'mover').symlink_to(MOVER)

    def setUp(self):
        super().setUp()
        slow = {'RING_SLOW': '5' if self.cables else '10', 'RING_DELAY': '3', 'TRACE_NO_COPIES': '1', 'TRACE_LIVE':
                'wait_for_credit,reserve,wait_for_peers,end_after_wait,update_streams_from_sums,wait_for_partner'}
        extra = {'TRACE_MEMINFO': FOUR / 'tables' / 'meminfo', 'TRACE_ROOM': '86016',
                 **{name: os.environ.get(name, value) for name, value in slow.items()}}
        # `start.sh` puts these folders before all others in which a program looks for its libraries.
        self.settings.update(DS41_CUDA_LIB_DIR=f'{FOUR}:{FOUR}/verbs', DS41_HEALTH_TIMEOUT='1500',
                             PATH=f"{self.nodes / 'bin'}:{os.environ['PATH']}")
        self.write(self.nodes / 'bin' / 'awk', AWK)
        if self.cables:
            extra.update(RING_CABLES='1', SPARKNET_REAL=FOUR / 'verbs' / 'sparknet_real.so')
            (self.nodes / 'map.json').write_text(json.dumps(ring_map()))
            self.settings.update(DS41_SPARKNET_MAP=str(self.nodes / 'map.json'),
                                 DS41_SPARKNET_LIB_DIR=str(FOUR / 'verbs'))
        for rank in range(4):
            packs = self.home(rank) / 'models' / 'ds41-pack-tp4'
            for name in ('engram_hash_meta_1214.bin', f'engram_L1_rank{rank}.bin', f'engram_L14_rank{rank}.bin'):
                (packs / name).unlink()
                (packs / name).symlink_to(FOUR / 'tables' / name)
            (packs / f'rank{rank}.ds41').symlink_to(FOUR / 'pack' / f'rank{rank}.ds41')
            self.write(self.home(rank) / 'ds41-run' / 'mover', MOVER_HERE.format(
                four=FOUR, settings=' '.join(f"{name}='{value}'" for name, value in extra.items())))
            if whole.STRACE: self.listen(rank)
        self.addCleanup(self.tell)

    # ---- What the engines and the movers say to each other

    def listen(self, rank):
        """strace writes down what the engine of this rank writes to its mover, and what it reads from it."""
        here = self.home(rank) / 'ds41-run'
        (here / 'engine').rename(here / 'real')
        self.write(here / 'engine', '#!/bin/bash\n'
            f'here=$(dirname "$0")\nexec {whole.STRACE} -D -ttt -xx -s 1000000 -e trace=read,write -o "$here/calls" '
            '--argv0="$0" "$here/real" "$@"\n')

    def said(self, rank):
        """The orders of a rank, each with its time, its words, and the time and the words of its answer."""
        path, orders = self.home(rank) / 'ds41-run' / 'calls', []
        if not path.exists(): return orders
        bytes_of = {'3': b'', '4': b''}
        for line in path.read_text(errors='replace').splitlines():
            found = re.match(r'([\d.]+) (?:write\((3)|read\((4)), "((?:\\x[0-9a-f]{2})*)".*\) = \d+$', line)
            if not found: continue
            pipe = found[2] or found[3]
            data = bytes_of[pipe] + bytes.fromhex(found[4].replace('\\x', ''))
            while len(data) >= 8 and len(data) >= 8 + 4 * struct.unpack_from('<I', data, 4)[0]:
                kind, count = struct.unpack_from('<2I', data)
                message = kind, struct.unpack_from(f'<{count}I', data, 8)
                if pipe == '3': orders.append([float(found[1]), message, None, None])
                elif orders and orders[-1][3] is None: orders[-1][2:] = float(found[1]), message
                else: orders.append([None, None, float(found[1]), message])
                data = data[8 + 4 * count:]
            bytes_of[pipe] = data
        return orders

    def answer_of(self, message):
        if message is None: return 'NO ANSWER'
        kind, rest = message
        if kind == FAILED: return 'FAILED: ' + struct.pack(f'<{len(rest) - 1}I', *rest[1:])[:rest[0]].decode()
        return {DONE: 'done', TOKENS: 'tokens'}.get(kind, f'answer {kind}') + f' {list(rest)[:8]}' * bool(rest)

    def tell(self):
        """All orders of rank 0, and where the others got another one or another answer."""
        said = [self.said(rank) for rank in range(4)]
        if not any(said): return
        began = min(orders[0][0] or orders[0][2] for orders in said if orders)
        print('\n---- the orders of rank 0: when, what, how many words, how long, the answer', file=sys.stderr)
        for number, (at, order, back, answer) in enumerate(said[0]):
            name = ORDERS.get(order[0], f'cards {order[0]}') if order else 'NO ORDER'
            if name == 'Row': name = ' '.join(self.names(order[1]))
            took = f'{back - at:8.3f} s' if at and back else '         -'
            if order and 0 < len(order[1]) < 12: name += f' {list(order[1])}'
            print(f'{(at or back) - began:8.2f} {name:24} {len(order[1]) if order else 0:5} {took} '
                  f'{self.answer_of(answer)[:200]}', file=sys.stderr)
            for rank in (1, 2, 3):
                if number >= len(said[rank]):
                    print(f'         rank {rank} has no such order', file=sys.stderr)
                    continue
                other = said[rank][number]
                mine = other[3] and other[3][0], order and other[1] and other[1][0] == order[0]
                if mine != (answer and answer[0], True):
                    print(f'         rank {rank}: {other[1] and ORDERS.get(other[1][0], other[1][0])}, '
                          f'{self.answer_of(other[3])[:200]}', file=sys.stderr)
        for rank in (1, 2, 3):
            if len(said[rank]) > len(said[0]):
                print(f'rank {rank} has {len(said[rank]) - len(said[0])} more orders', file=sys.stderr)
        sys.stderr.flush()

    def fine(self):
        """No mover refused anything or said something that nobody had asked for, and all did the same."""
        if not whole.STRACE: return
        first = None
        for rank in range(4):
            orders = self.said(rank)
            self.assertTrue(orders, f'rank {rank} has no orders')
            for _, order, _, answer in orders:
                self.assertTrue(order and answer and answer[0] != FAILED, (rank, order, self.answer_of(answer)))
            # `Load` and the orders about the network cards name the rank. Only the mover of rank 0 knows what a row weighs.
            same = [(order, answer if self.last(order) != 'Weigh' else None) for _, order, _, answer in orders
                    if 1 < order[0] < 32 or order[0] in (50, 51, 57)]
            if first is None: first = same
            for mine, other in zip(first, same): self.assertEqual(mine, other, f'rank {rank}')
            self.assertEqual(len(first), len(same), f'rank {rank}')
        self.early()

    def early(self):
        """Every order that all movers get went over the network cards too, if it fits into a message. On a computer that
        is so busy, it is luck which copy comes first."""
        due = [kind for _, (kind, rest), _, _ in self.said(0)
               if (kind in (32, 50, 51, 56, 57) or 3 < kind < 17) and 8 + 4 * len(rest) <= (4080 if self.cables else 327664)]
        self.assertTrue(due)
        for rank in range(4):
            last = re.findall(r'mover: (\d+) orders went over the network cards too, and (\d+) of them came there first',
                              self.log(rank))[-1:]
            print(f'rank {rank}: {len(due)} orders should go over the network cards, and it says {last}', file=sys.stderr)
            self.assertEqual([both for both, _ in last], [str(len(due))])
            if rank == 0: self.assertEqual(last[0][1], '0')

    def alone(self):
        """The orders of rank 0, one by one, also those that went out in a row: the name, the words and the answer. All but the
        last of a row have no answer."""
        for _, (kind, rest), _, answer in self.said(0):
            if kind != 57:
                yield ORDERS.get(kind), rest, answer
                continue
            at = 1
            for left in reversed(range(rest[0])):
                kind, count = rest[at:at + 2]
                yield ORDERS.get(kind), rest[at + 2:at + 2 + count], None if left else answer
                at += 2 + count
            self.assertEqual(at, len(rest), 'a row of another form')

    @staticmethod
    def names(rest):
        """The names of the orders in a row."""
        at = 1
        for _ in range(rest[0]):
            yield ORDERS.get(rest[at], str(rest[at]))
            at += 2 + rest[at + 1]

    def last(self, order):
        """The name of an order, or of the last one of a row."""
        return [*self.names(order[1])][-1] if order[0] == 57 else ORDERS.get(order[0])

    def given(self):
        """The names of the orders that the engine gave."""
        return {name for name, _, _ in self.alone()}

    def went(self, *names):
        """The engine has given these orders."""
        if whole.STRACE: self.assertLessEqual(set(names), self.given())

    def taken_back(self):
        """In how many passes a draft was wrong. `Cut` says how many rows of each slot stay."""
        tokens, count = 0, 0
        for name, rest, answer in self.alone():
            if name == 'Run' and answer[0] == TOKENS: tokens = answer[1][0]
            if name == 'Cut': count += sum(rest[3::3]) < tokens
        print(f'{count} passes had a wrong draft', file=sys.stderr, flush=True)
        return count

    def without_drafts(self):
        """In how many passes a slot had no drafts, and another one had some. `Cut` or `Join` has to name both: the drafter
        waits for the rows of all slots of such a pass."""
        count, waits = 0, set()
        for name, rest, _ in self.alone():
            if name == 'Cut': waits -= set(rest[1::3])
            if name == 'Join': waits.discard(rest[0])
            if name in ('Run', 'Draft'): self.assertEqual(waits, set(), 'the drafter never got the last rows of these slots')
            if name != 'Run': continue
            # What each part wants, the kind of the pass, its layers, the copies and the parts.
            at = 3 + 6 * rest[1]
            if rest[at] != 2: continue
            copies, parts = rest[at + 3], rest[at + 4]
            at += 5 + 2 * copies
            drafts = {}
            for _ in range(parts):
                slot, tokens = rest[at], rest[at + 2]
                at += 3 + tokens
                drafts[slot] = rest[at]
                at += 1 + rest[at]
                for _ in range(4): at += 2 + rest[at + 1]
            self.assertEqual(at, len(rest), 'an order of another form')
            if any(drafts.values()): waits, count = set(drafts), count + (0 in drafts.values())
        print(f'{count} passes had a slot without drafts, and one with some', file=sys.stderr, flush=True)
        return count

    # ---- The start, and what a client gets

    def start(self, expect=0, **settings):
        # What the network cards of all ranks have in common.
        (self.nodes / 'sea').unlink(missing_ok=True)
        began = time.time()
        status, said = self.call('start.sh', limit=1800, **settings)
        took = f'{time.time() - began:.1f} s'
        print(f'\n---- start.sh ended with {status} after {took}\n{said}', file=sys.stderr, flush=True)
        self.assertEqual(status, expect, said + self.logs())
        return said

    def ends(self):
        """What a person sees if the engine gives up: the logs, once all have ended."""
        end = time.time() + 60
        while any((self.run_dir(rank) / f'rank{rank}.pid').exists() and whole.runs(self.keeper(rank))
                  for rank in range(4)) and time.time() < end: time.sleep(0.2)
        return self.logs()

    def body(self, prompt, most, streams=False):
        return {'model': 'ds41', 'prompt': prompt, 'max_tokens': most, 'temperature': 0.0, 'ignore_eos': True,
                'stream': streams, **({'stream_options': {'include_usage': True}} if streams else {})}

    def gets(self, answer, most, what):
        """An answer with as many tokens as it may have. Which ones doesn't matter."""
        began = time.time()
        answer.whole()
        if answer.status != 200: self.fail(f'{answer.status}: {answer.bytes[:500]}{self.ends()}')
        if b'data: ' in answer.bytes:
            events = [data for _, data in answer.events()]
            self.assertEqual(events.pop(), '[DONE]')
            usage = events[-1]['usage']
        else: usage = json.loads(answer.bytes)['usage']
        print(f'{what}: {usage}, {time.time() - began:.1f} s, {answer.bytes[:300]}', file=sys.stderr, flush=True)
        self.assertEqual(usage['completion_tokens'], most, usage)
        return usage

    def ask(self, prompt, most, what, streams=False):
        return self.gets(Answer('/v1/completions', self.body(prompt, most, streams), limit=1500), most, what)

    def test_all_kinds(self):
        """The start, a short prompt, one that keeps more than 32 rows, a stream, two at once that begin alike, and the
        stop."""
        self.start()
        for rank in range(4): self.assertIn(' MiB of it sorted by the kind of the memory page, ', self.log(rank))
        # A letter is about one token. With 150 rows a pass takes longer here than the engine waits.
        dice = random.Random(1)
        self.ask('four', 4, 'a short one')
        usage = self.ask(words(dice, 45), 2, 'a longer one')
        self.assertGreater(usage['prompt_tokens'], 32)
        self.ask('a stream', 4, 'a stream', streams=True)
        same = words(dice, 40)
        both = [Answer('/v1/completions', self.body(same + end, 3), limit=1500) for end in (' one', ' the other')]
        for answer in both: self.gets(answer, 3, 'one of two')
        self.stop()
        self.fine()

    def test_a_conversation(self):
        """A prompt that is long enough for a checkpoint, the same with more after it, and the same again."""
        self.start()
        dice = random.Random(2)
        text = words(dice, 560)
        first = self.ask(text, 2, 'a long one')
        self.assertGreaterEqual(first['prompt_tokens'], 512)
        more = self.ask(text + words(dice, 30), 2, 'the same with more after it')
        self.assertGreaterEqual(more['prompt_tokens_details']['cached_tokens'], 512)
        same = self.ask(text, 2, 'the same again')
        self.assertGreaterEqual(same['prompt_tokens_details']['cached_tokens'], 512)
        self.stop()
        self.fine()
        self.went('Keep', 'Restore')

    def test_memory_and_checkpoints(self):
        """Eleven of the longest answers at once need more memory than there is at first, and more than the 16 slabs that
        always stay. The rest goes back when their clients have left. Then there are three prompts with a checkpoint, and
        room for two."""
        self.start(DS41_PREFIX_CKPT_HOST_MIB='16', DS41_KV_TOKENS='1600000', DS41_MAX_MODEL_LEN='140000',
                   DS41_MAX_SLOTS='12')
        # A request gets 131,072 tokens at most (`MOST_TOKENS` in `ask`).
        long = [Answer('/v1/completions', self.body(f'for long {at}', 131072, True), limit=1500) for at in range(11)]
        for answer in long:
            while b'data: ' not in answer.bytes: self.assertTrue(answer.more(), answer.bytes)
        for answer in long: answer.leave()
        left, dice = time.monotonic(), random.Random(3)
        for _ in range(3): self.ask(words(dice, 560), 2, 'a long one')
        # Slabs that got their memory less than 30 seconds ago keep it (`pause` in `slabs`).
        time.sleep(max(0, left + 35 - time.monotonic()))
        self.ask('one more', 2, 'one more')
        self.stop()
        self.fine()
        self.went('Unmap', 'Forget')

    def test_drafts(self):
        """Requests that write for longer, alone and two at once. The drafter's drafts are all right here, since they
        and the tokens are all 0. So there are prompts too with other words after a 0, which the engine takes for
        drafts."""
        self.start()
        self.ask('once upon a time', 24, 'alone')
        # The numbers of single bytes.
        def again(at): return [*range(at, at + 12), 0, *range(at + 20, at + 32), *range(at, at + 12)]
        self.ask(again(50), 6, 'alone, with a wrong copy')
        # The drafter's guesses all have a chance of 0 here, so only copies of the text are left as drafts. In the last pair
        # one has some, and the other one none.
        for prompts in ('one', 'the other one'), (again(100), again(150)), ('one more', again(200)):
            both = [Answer('/v1/completions', self.body(prompt, 12), limit=1500) for prompt in prompts]
            for answer in both: self.gets(answer, 12, 'one of two')
        self.stop()
        self.fine()
        if not whole.STRACE: return
        if 'Draft' not in self.given(): self.skipTest('this engine orders no drafts')
        self.went('Draft', 'Cut')
        self.assertGreater(self.taken_back(), 0)
        self.assertGreater(self.without_drafts(), 0)

    def test_which_tokens_may_come(self):
        """Every pass gives the token 0 here, and all logits of a row are 0. A filter lets that token stay. A schema refuses it.
        With a filter too, rank 0 finds the first token that may come, so the answer is whole. Without one the row draws
        again, which gives 0 once more, and that ends the request but not the engine."""
        self.start()
        some = {'temperature': 0.7, 'top_k': 3, 'seed': 5}
        self.gets(Answer('/v1/completions', {**self.body('with a filter', 6), **some}, limit=1500), 6, 'a filter')
        schema = {'type': 'object', 'properties': {'sure': {'type': 'boolean'}}, 'required': ['sure'], 'additionalProperties': False}
        path, body = self.held('chat', 'Is it so?', schema, False, False, 40)
        text, _, whole, used = self.got('chat', Answer(path, {**body, **some}, limit=1500).whole(), False)
        print(f'a schema with a filter: {text!r}, {used} tokens', file=sys.stderr, flush=True)
        self.assertTrue(whole)
        self.assertIsInstance(json.loads(text)['sure'], bool)
        answer = Answer(path, body, limit=1500).whole()
        print(f'a schema alone: {answer.status}, {answer.bytes!r}', file=sys.stderr, flush=True)
        self.assertGreaterEqual(answer.status, 500)
        self.ask('one more', 2, 'one more')
        self.stop()
        self.fine()
        self.went('Weigh', 'Redraw')

    def test_a_dead_mover(self):
        """The mover of rank 2 is killed while a request runs. The client gets an error, and all processes end. Who
        starts it again too early is told so, and after that it works."""
        self.start()
        answer = Answer('/v1/completions', self.body('for long', 500, True), limit=1500)
        answer.until(1)
        os.kill(self.child(2, 'mover'), 9)
        began = time.time()
        answer.whole()
        print(f'the client got {answer.bytes[-400:]!r} after {time.time() - began:.1f} s', file=sys.stderr, flush=True)
        self.assertIn(b'event: error', answer.bytes)
        # The movers of the others still wait for the data of rank 2.
        self.assertRegex(self.start(expect=1), 'this rank runs already, as process [0-9]+. Stop it first')
        while any(whole.runs(self.keeper(rank)) for rank in range(4)):
            self.assertLess(time.time() - began, 300, self.logs())
            time.sleep(0.2)
        print(f'all have ended after {time.time() - began:.1f} s{self.logs()}', file=sys.stderr, flush=True)
        self.assertRegex(self.log(0), 'rank 2 is gone, or its mover failed')
        # What the first start wrote down about its processes is still there, and nobody has stopped anything.
        for rank in range(4): self.assertTrue((self.run_dir(rank) / f'rank{rank}.pid').exists())
        self.start()
        self.ask('again', 2, 'after the second start')
        self.stop()

    def test_another_pack(self):
        """Rank 1 has the pack of rank 2. `start.sh` has to say so, and to leave nothing behind."""
        pack = self.home(1) / 'models' / 'ds41-pack-tp4' / 'rank1.ds41'
        pack.unlink()
        pack.symlink_to(FOUR / 'pack' / 'rank2.ds41')
        said = self.start(expect=1)
        self.assertRegex(said, 'rank 1 .*the pack is for rank 2, and not for 1')
        self.nothing_runs()


# What `whole.py` tests there is for the toys.
for one in dir(whole.Whole):
    if one.startswith('test_') and one not in vars(Switch): setattr(Switch, one, None)


class Ring(Switch):
    cables = True


if __name__ == '__main__':
    if len(sys.argv) < 4: sys.exit(__doc__)
    whole.ENGINE, MOVER, FOUR = (Path(sys.argv.pop(1)).resolve() for _ in range(3))
    unittest.main()
