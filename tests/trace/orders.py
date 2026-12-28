"""Gives the mover orders through its pipes, with the stand-ins in place of the GPU: orders.py OUT PACK PROGRAM...
PROGRAM... is the mover with the paths of its tables, and what starts it. `engram/tables.sh` makes tables for that.

It checks the answers, that each call that fails reaches the engine as the last answer, that a slab for which there is
no memory doesn't, and that the mover stops at any message that isn't an order. The bytes are written here once more,
apart from `mover/src/orders.rs`. It does all that as each rank, for which `{rank}` in its arguments stands.
"""
import os, re, struct, sys
from concurrent.futures import ThreadPoolExecutor
import ranks
from failures import calls_of, each_failure, run_once

LOAD, MAP, UNMAP, WARM, RUN, DRAFT, CUT, BRANCH, JOIN = range(1, 10)
KEEP, RESTORE, FORGET, RESET, REPLAY, SAMPLE, AHEAD, STOP = range(10, 18)
DONE, FULL, TOKENS, DRAFTS, FAILED = range(1, 6)
EXPERTS, FOLLOW = 32, 56

RANK = ranks.each()
out, pack, program = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:]

def message(kind, *words):
    return struct.pack(f'<{len(words) + 2}I', kind, len(words), *words)

def text(string):
    """A count of bytes, and then these, filled up with zeros to whole words."""
    data = string.encode()
    return (len(data), *struct.unpack(f'<{(len(data) + 3) // 4}I', data + b'\0' * (-len(data) % 4)))

def load(rank=RANK, name=pack):
    return message(LOAD, rank, 16384, 819456, 2048, 0, *text(name))

def give(data, fail='', out=out, program=program, **more):
    """Sends all bytes and ends the pipe. The status, the answers, and what the mover printed last."""
    env = {**os.environ, 'TRACE_FAIL': fail, 'TRACE_OUT': out, **more}
    done = run_once(program, input=data, env=env)
    answers, rest = [], done.stdout
    while rest:
        kind, count = struct.unpack_from('<2I', rest)
        words = struct.unpack_from(f'<{count}I', rest, 8)
        rest = rest[8 + 4 * count:]
        if kind == FAILED: words = struct.pack(f'<{count - 1}I', *words[1:])[:words[0]].decode()
        answers.append((kind, words))
    return done.returncode, answers, done.stderr.decode().strip().split('\n')[-1]

sys.stdout.reconfigure(line_buffering=True)
# The second one is two orders: only a slot with tokens can be kept.
work = [message(MAP, 2, 0, 1), message(REPLAY, 9, 128, 256) + message(KEEP, 9, 128, 1), message(RESTORE, 9, 128, 1),
        message(FORGET, 1, 1), message(UNMAP, 1, 1), message(MAP, 1, 1)]
stop = message(STOP)
def run_12(page, *copies, slot=0, start=0):
    """12 tokens of a prompt, whose tables have a page for each 64 tokens, the first of which is `page`. `copies` are
    pages that are copied before it."""
    work = [1, 0, 40, len(copies), 1, *(page for pair in copies for page in pair), slot, start, 12, *range(12), 0]
    for each in (page, 1, 2, 3): work += [0, start // 64 + 1, *[each] * (start // 64 + 1)]
    return message(RUN, 0, 1, 12, 42, 0, 0, 0, 0, len(work), *work)
NONE = 0xffffffff
def branch(slot, base, *branches):
    return message(BRANCH, slot, base, len(branches), *(word for one in branches for word in one))
# Slot 3 has 256 tokens' pages from another slot and runs again from 128 on. No pass has run yet.
shares = load() + message(RESET, 3, 3, 4, 5) + message(REPLAY, 3, 128, 256)
splits = shares + branch(3, 128, (4, 1, 3), (5, 0, 1))
def draft(count, *slots):
    """Guesses for slots. Of each: its number, its last token, that one's place, and how many it wants."""
    return message(DRAFT, count, len(slots), *(word for one in slots for word in (*one, 42, 0, 0, 0, 0)))
def follow(before, token, wanted):
    return message(FOLLOW, before, token, wanted)
def copied(page, to):
    """What the copy of a page has to be: its entries and its keys."""
    return [rf'^copy-async d2d range\d+\+{to * size} <- range\d+\+{page * size} {size} '
            for size in (64 * 288, 64 * 68)]
# Shows how long it takes to read the pack, before others run beside each other. See `run_once`.
give(load() + stop)
loaded = calls_of(out)
# So often the start asks for memory: first for that which it sorts for the weights, and last for the ring's.
made = loaded['cuMemCreate']
# What it is given, which call fails, the status, the kinds of the answers, and maybe lines that its trace has in this
# order, and what it says last.
cases = [
    ('all orders', load() + b''.join(work) + stop, '', 0, [DONE] * 9),
    ('stop before anything', stop, '', 0, [DONE]),
    # The slabs of an order that is answered with `Full` are not there, so slab 0 can be asked for again.
    ('no memory to sort', load() + b''.join(work) + stop, 'cuMemCreate:1', 0, [DONE] * 9),
    ('no memory for the ring', load() + stop, f'cuMemCreate:{made}', 1, [FAILED]),
    ('no memory at all', load() + work[0] + stop, f'cuMemCreate:{made + 1}', 0, [DONE, FULL, DONE]),
    ('no memory for the second slab', b''.join([load(), work[0], message(MAP, 1, 0), stop]), f'cuMemCreate:{made + 29}', 0,
     [DONE, FULL, DONE, DONE]),
    ('slots split and go back', splits + message(JOIN, 3, NONE, 0) + message(CUT, 1, 3, 100, 0)
     + branch(3, 100, (5, 7, 1)) + message(JOIN, 3, NONE, 0) + message(RESET, 1, 3) + message(REPLAY, 3, 256, 384)
     + stop, '', 0, [DONE] * 11),
    ('no memory later', load() + b''.join(work) + stop, f'cuMemCreate:{made + 66}', 0, [DONE] * 7 + [FULL, DONE]),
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
        ('another rank', load(rank=(RANK + 1) % 4) + stop, 0),
        ('no pack', load(name='/nothing') + stop, 0),
        ('the experts of no pass', load() + message(EXPERTS) + stop, 1),
        ('the experts of a row', load() + message(EXPERTS, 0) + stop, 1),
        ('a slab that is there', load() + work[0] * 2 + stop, 2),
        ('a slab that is not there', load() + work[4] + stop, 1),
        ('no such checkpoint', load() + work[2] + stop, 1),
        ('another length', load() + work[0] + work[1] + message(RESTORE, 9, 99, 1) + stop, 4),
        ('a pass that is none', load() + message(RUN, 0, 0, 1, 7) + stop, 1),
        ('a pass with a page that has no memory', load() + work[0] + run_12(2048 * 2) + stop, 2),
        ('a copy of a page that has no memory', load() + work[0] + run_12(0, (5, 4096)) + stop, 2),
        ('a pass, of which only the start is ported', load() + work[0] + run_12(0) + stop, 2),
        ('a pass after tokens that nobody knows', shares + work[0] + run_12(0, slot=3, start=128) + stop, 4),
        ('it knows two of them',
         shares + work[0] + message(AHEAD, 3, 126, 2, 7, 8) + run_12(0, slot=3, start=128) + stop, 5),
        ('other tokens than before',
         shares + message(AHEAD, 3, 125, 3, 7, 8, 9) + message(AHEAD, 3, 127, 1, 8) + stop, 4),
        ('tokens past the longest text', load() + message(AHEAD, 3, 1 << 20, 1, 7) + stop, 1),
        ('tokens of no slot', load() + message(AHEAD, 64, 0, 0) + stop, 1),
        ('a slot is kept with another length', load() + message(KEEP, 9, 100, 1) + stop, 1),
        ('two branches at a time', splits + branch(0, 0, (6, 0, 1)) + stop, 4),
        ('branches somewhere else', shares + branch(3, 129, (4, 0, 1)) + stop, 3),
        ('no branches', shares + branch(3, 128) + stop, 3),
        ('five branches', shares + branch(3, 128, *((slot, 0, 1) for slot in range(4, 9))) + stop, 3),
        ('a branch in its own slot', shares + branch(3, 128, (3, 0, 1)) + stop, 3),
        ('two branches in a slot', shares + branch(3, 128, (4, 0, 1), (4, 1, 1)) + stop, 3),
        ('a branch without a slot', shares + branch(3, 128, (64, 0, 1)) + stop, 3),
        ('a branch after too many drafts', shares + branch(3, 128, (4, 8, 1)) + stop, 3),
        ('a branch of four tokens', shares + branch(3, 128, (4, 0, 4)) + stop, 3),
        ('a second branch of two tokens', shares + branch(3, 128, (4, 0, 2), (5, 0, 2)) + stop, 3),
        ('nothing to join', shares + message(JOIN, 3, NONE, 0) + stop, 3),
        ('the branches of another slot', splits + message(JOIN, 0, NONE, 0) + stop, 4),
        ('a winner that is no branch', splits + message(JOIN, 3, 6, 1) + stop, 4),
        ('a winner that has not run', splits + message(JOIN, 3, 4, 1) + stop, 4),
        ('a slot with branches starts over', splits + message(RESET, 1, 3) + stop, 4),
        ('a branch starts over', splits + message(RESET, 1, 5) + stop, 4),
        ('a slot goes back to more', shares + message(CUT, 1, 3, 129, 0) + stop, 3),
        ('rows stay that did not run', shares + message(CUT, 1, 3, 128, 1) + stop, 3),
        ('no such slot to start over', load() + message(RESET, 1, 64) + stop, 1),
        ('a slot with tokens gets others', shares + message(REPLAY, 3, 128, 256) + stop, 3),
        ('it runs again from the middle of a page', load() + message(REPLAY, 3, 64, 256) + stop, 1),
        ('it runs nothing again', load() + message(REPLAY, 3, 256, 256) + stop, 1)]:
    cases.append((what, data, '', 1, [DONE] * answers + [FAILED]))
# The same for the drafter, and why. One mover alone has no ring, so no draft ends well here. `traced` has orders that
# may not follow one.
for what, data, answers, why in [
        ('drafts for no slot', load() + draft(5), 1, 'an order for no slot'),
        ('nine guesses', shares + draft(9, (3, 7, 128, 9)), 3, '9 drafts'),
        ('a slot that wants more than all', shares + draft(3, (3, 7, 128, 4)), 3, "slot 3 can't draft so"),
        ('two drafts for a slot', shares + draft(3, (3, 7, 128, 3), (3, 8, 128, 3)), 3, 'slot 3 twice'),
        ('a draft after no token', shares + draft(3, (3, 129280, 128, 3)), 3, "token 129280 isn't one"),
        ('a draft in the middle of a slot', shares + draft(3, (3, 7, 127, 3)), 3, "slot 3 doesn't end at 127"),
        ('a draft without a ring', shares + draft(3, (3, 7, 128, 3)), 3, "the ring isn't open yet"),
        ('guesses that follow no draft', load() + follow(0, 9, 1), 1, "the last order wasn't a draft for one slot"),
        ('three more guesses', load() + follow(0, 9, 3), 1, '3 guesses after place 0')]:
    cases.append((what, data + stop, '', 1, [DONE] * answers + [FAILED], [], why))
# Two slots share a page, and one of them writes into it.
cases.append(('shared pages are copied', load() + work[0] + run_12(0, (5, 4095), (4095, 6)) + stop, '', 1,
              [DONE, DONE, FAILED], copied(5, 4095) + copied(4095, 6) + [r'^copy-async h2d device\d+ <- pinned\d+ 4 ']))

def check(case):
    what, data, fail, status, answers, *more = case
    left, why = [*more, *([], '')[len(more):]]
    mine = f'{out}.{what.replace(" ", "_")}'
    got, all_answers, said = give(data, fail, mine)
    for line in open(mine) if left else []:
        if left and re.search(left[0], line): left = left[1:]
    for path in (mine, mine + '.calls'):
        if os.path.exists(path): os.remove(path)
    kinds = [kind for kind, _ in all_answers]
    return (got, kinds, left, said) == (status, answers, [], f'mover: {why}' if why else said), (
        f'{what}: status {got}, answers {kinds}' + (f', {said!r}' if got else '')
        + (f', and nothing like {left[0]!r}' if left else '') + (f', and not {why!r}' if why not in said else ''))

wrong = 0
with ThreadPoolExecutor(4) as pool:
    for fine, line in pool.map(check, cases):
        wrong += not fine
        print('ok  ' if fine else 'BAD ', line)

# The pack isn't there either, but the paths are looked at first.
*mover, hash, folder = program
none, more = 'the mover needs the paths of ', "the mover takes two paths, and doesn't know --no"
for given, why in [((), none), ((hash,), none), (('tables', folder), "tables isn't an absolute path"),
                   ((hash + '.', folder), f'there is no file {hash}.'), ((hash, hash), f'there is no folder {hash}'),
                   ((hash, folder, '--no'), more)]:
    # `run.sh` has arguments of its own for a program without any.
    nothing = {} if given else {'NOTHING': '1'}
    status, answers, _ = give(load(name='/nothing') + stop, program=[*mover, *given], **nothing)
    fine = (status, [kind for kind, _ in answers]) == (1, [FAILED]) and why in answers[0][1]
    wrong += not fine
    print('ok  ' if fine else 'BAD ', f'the mover with {given}: status {status}, answers {answers}')

def run(fail, out):
    status, answers, said = give(b''.join([load(), *work, stop]), fail, out)
    # The engine has to be told, and nothing may come after that.
    told = [i for i, (kind, _) in enumerate(answers) if kind == FAILED]
    if status and told != [len(answers) - 1]: return 99, f'the answers were {answers}'
    return status, answers[-1][1] if told else said

# `failures.py` with `traced` lets the calls of the first order fail. A slab without memory is no failure: see above.
wrong += each_failure(out, run, loaded, apart=['cuMemCreate'])
ranks.end(wrong, f'{wrong} cases and failures went wrong')
