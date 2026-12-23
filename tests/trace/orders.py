"""Gives the mover orders through its pipes, with the stand-ins in place of the GPU: orders.py OUT PACK PROGRAM...

It checks the answers, that each call that fails reaches the engine as the last answer, that a slab for which there is
no memory doesn't, and that the mover stops at any message that isn't an order. The bytes are written here once more,
apart from `mover/src/orders.rs`.
"""
import os, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from failures import calls_of, each_failure

LOAD, MAP, UNMAP, WARM, RUN, DRAFT, CUT, BRANCH, JOIN = range(1, 10)
KEEP, RESTORE, FORGET, RESET, REPLAY, SAMPLE, AHEAD, STOP = range(10, 18)
DONE, FULL, TOKENS, DRAFTS, FAILED = range(1, 6)

out, pack, program = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:]

def message(kind, *words):
    return struct.pack(f'<{len(words) + 2}I', kind, len(words), *words)

def text(string):
    """A count of bytes, and then these, filled up with zeros to whole words."""
    data = string.encode()
    return (len(data), *struct.unpack(f'<{(len(data) + 3) // 4}I', data + b'\0' * (-len(data) % 4)))

def load(rank=0, name=pack):
    return message(LOAD, rank, 16384, 819456, 2048, 0, *text(name))

def give(data, fail='', out=out):
    """Sends all bytes and ends the pipe. The status, the answers, and what the mover printed last."""
    env = {**os.environ, 'TRACE_FAIL': fail, 'TRACE_OUT': out}
    done = subprocess.run(program, input=data, env=env, capture_output=True)
    answers, rest = [], done.stdout
    while rest:
        kind, count = struct.unpack_from('<2I', rest)
        words = struct.unpack_from(f'<{count}I', rest, 8)
        rest = rest[8 + 4 * count:]
        if kind == FAILED: words = struct.pack(f'<{count - 1}I', *words[1:])[:words[0]].decode()
        answers.append((kind, words))
    return done.returncode, answers, done.stderr.decode().strip().split('\n')[-1]

sys.stdout.reconfigure(line_buffering=True)
work = [message(MAP, 2, 0, 1), message(KEEP, 9, 100, 1), message(RESTORE, 9, 100, 1), message(FORGET, 1, 1),
        message(UNMAP, 1, 1), message(MAP, 1, 1)]
stop = message(STOP)
def run_12(page):
    """A prompt of 12 tokens in slot 0, whose tables have a page each, the first of which is `page`."""
    work = [1, 0, 40, 0, 1, 0, 0, 12, *range(12), 0]
    for each in (page, 1, 2, 3): work += [0, 1, each]
    return message(RUN, 0, 1, 12, 42, 0, 0, 0, 0, len(work), *work)
# What it is given, which call fails, the status, and the kinds of the answers.
cases = [
    ('all orders', load() + b''.join(work) + stop, '', 0, [DONE] * 8),
    ('stop before anything', stop, '', 0, [DONE]),
    # The slabs of an order that is answered with `Full` are not there, so slab 0 can be asked for again.
    ('no memory at all', load() + work[0] + stop, 'cuMemCreate:1', 0, [DONE, FULL, DONE]),
    ('no memory for the second slab', b''.join([load(), work[0], message(MAP, 1, 0), stop]), 'cuMemCreate:30', 0,
     [DONE, FULL, DONE, DONE]),
    ('no memory later', load() + b''.join(work) + stop, 'cuMemCreate:67', 0, [DONE] * 6 + [FULL, DONE]),
]
for what, data, answers in [
        ('the engine goes away', b'', 0),
        ('it goes away later', load(), 1),
        ('half a header', load() + b'\1\0', 1),
        ('half an order', load() + work[0][:-2], 1),
        ('an unknown order', load() + message(99) + stop, 1),
        ('a word too many', load() + message(MAP, 1, 0, 0) + stop, 1),
        ('a huge message', struct.pack('<2I', WARM, 1 << 31) + stop, 0),
        ('an order before the first', work[0] + stop, 0),
        ('two times the first', load() * 2 + stop, 1),
        ('another rank', load(rank=1) + stop, 0),
        ('no pack', load(name='/nothing') + stop, 0),
        ('a slab that is there', load() + work[0] * 2 + stop, 2),
        ('a slab that is not there', load() + work[4] + stop, 1),
        ('no such checkpoint', load() + work[2] + stop, 1),
        ('another length', load() + work[0] + work[1] + message(RESTORE, 9, 99, 1) + stop, 3),
        ('a pass that is none', load() + message(RUN, 0, 0, 1, 7) + stop, 1),
        ('a pass with a page that has no memory', load() + work[0] + run_12(2048 * 2) + stop, 2),
        ('a pass, of which only the start is ported', load() + work[0] + run_12(0) + stop, 2)]:
    cases.append((what, data, '', 1, [DONE] * answers + [FAILED]))

def check(case):
    what, data, fail, status, answers = case
    mine = f'{out}.{what.replace(" ", "_")}'
    got, all_answers, said = give(data, fail, mine)
    for path in (mine, mine + '.calls'):
        if os.path.exists(path): os.remove(path)
    kinds = [kind for kind, _ in all_answers]
    return (got, kinds) == (status, answers), f'{what}: status {got}, answers {kinds}' + (f', {said!r}' if got else '')

wrong = 0
with ThreadPoolExecutor(4) as pool:
    for fine, line in pool.map(check, cases):
        wrong += not fine
        print('ok  ' if fine else 'BAD ', line)

def run(fail, out):
    status, answers, said = give(b''.join([load(), *work, stop]), fail, out)
    # The engine has to be told, and nothing may come after that.
    told = [i for i, (kind, _) in enumerate(answers) if kind == FAILED]
    if status and told != [len(answers) - 1]: return 99, f'the answers were {answers}'
    return status, answers[-1][1] if told else said

# `failures.py` with `traced` lets the calls of the first order fail. A slab without memory is no failure: see above.
give(load() + stop)
wrong += each_failure(out, run, calls_of(out), apart=['cuMemCreate'])
print('FAIL' if wrong else 'PASS')
sys.exit(wrong > 0)
