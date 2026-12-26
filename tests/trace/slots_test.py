"""Whether `slots.py` still sees what it is there for: slots_test.py

The first trace is a real one, of the bands in `ringed` as they were on 24 December. In it a rank could write 100 bytes
into a slot that a slower one still added up, and with one rank held for 8 s the sum was wrong each time. The others are
made here, right ones and wrong ones, so that each way to be sure and each way to be wrong is in at least one. A kernel
that reads a slot before anything is in it isn't looked for: `compare.py` sees that a wait is missing.
"""
import os, re, sys, tempfile
import slots

HERE = os.path.dirname(os.path.abspath(__file__))
RING, SLAB = 'ring_control, 1, ring_state, 1', 'ring_control, 235962368'
BIG, SMALL = 768000, 5120   # Numbers of a band for each rank.

def launch(text, on, block=32): return f'launch {text} on {on}'.replace(' (', f' grid 1 block {block} (', 1)

def gather(on='stream', bytes=100):
    return [launch(f'send_bytes_32 ({RING}, {SLAB}, d_a, {bytes}, 8, 5)', on),
            launch(f'wait_and_gather_bytes_32 ({RING}, {SLAB}, d_b, {4 * bytes}, {bytes}, {bytes}, 0, 9)', on)]

def reserve(on): return launch(f'reserve ({RING}, {SLAB}, d_out, 9, 0, 9, 0, 0, 0, 0, 9)', on)

def send(values, slot, on='stream'):
    return [reserve(on), launch(f'signal_band ({RING}, 6, {values}, 4, 13, 0, {slot})', on, 1)]

def add(values, slot, on='comm'):
    return [launch(f'wait_for_band ({RING}, {values}, {slot}, 9)', on),
            launch(f'add_quarter_to_rows_of_band (ring_state, 1, {SLAB}, d_out, {values}, d_in, {values}, 2, 0, '
                   f'1280, 1280, 0, 0, {slot})', on)]

def apart(values, count=8, free=True, last=True, recorded_early=False, then='comm'):
    """The bands of `Long::down_apart`, and the gathers of the next layer in the stream that added them up."""
    lines = []
    for number in range(count):
        slot = number % 3
        lines.append(reserve('stream'))
        if number >= 3 and free: lines.append(f'wait free[{slot}] on stream')
        if number == count - 1 and last: lines.append(f'wait free[{(slot + 1) % 3}] on stream')
        lines += send(values, slot)[1:] + [f'record made[{slot}] on stream', f'wait made[{slot}] on comm']
        both = [*add(values, slot), f'record free[{slot}] on comm']
        lines += both[:1] + both[2:] + both[1:2] if recorded_early else both
    return lines + 5 * gather(then)

def one_behind(values, count=5):
    """The bands of `Long::band_by_band`: each goes out before the one in front of it is added up."""
    def sent(): return [reserve('comm'), launch(f'signal ({RING}, 6, {values}, 4, 13, 0)', 'comm', 1)]
    def added(lag):
        return [launch(f'wait_for_floats ({RING}, {values}, {lag}, 9)', 'comm'),
                launch(f'add_quarter_to_rows (ring_state, 1, {SLAB}, d_out, {values}, d_in, {values}, 2, 0, '
                       f'1280, 1280, 0, 0, {lag})', 'comm')]
    lines = sent()
    for _ in range(count - 1): lines += sent() + added(1)
    return lines + added(0) + 4 * gather('comm')

def partners(values, slot=8, on='comm', parts=(0, 1, 2)):
    """What the kernels do for a band that goes in pairs, before anything else waits for it."""
    lines = []
    for part in parts:
        lines.append(launch(f'wait_for_partner ({RING}, {values}, {part}, {slot}, 9)', on))
        if part < 2: lines.append(launch(f'add_partner (ring_state, 1, {SLAB}, {values}, {part}, {slot})', on))
    return lines

def add_pairs(values, slot=8, lag=0, on='comm'):
    wait = add(values, slot, on)[0] if slot < 8 else launch(f'wait_for_floats ({RING}, {values}, {lag}, 9)', on)
    return [wait, launch(f'add_pairs_to_rows (ring_state, 1, {SLAB}, d_out, {values}, d_in, {values}, 2, 0, '
                         f'1280, 1280, 0, 0, {lag}, {slot})', on)]

def in_pairs(count=8, free=True, late=False, **how):
    """`apart` in a ring of cables. If the partners are `late`, the sums of all wait first."""
    lines = []
    for number in range(count):
        slot = number % 3
        lines.append(reserve('stream'))
        if number >= 3 and free: lines.append(f'wait free[{slot}] on stream')
        if number == count - 1: lines.append(f'wait free[{(slot + 1) % 3}] on stream')
        lines += [launch(f'signal_band ({RING}, 6, {BIG}, 4, 29, 0, {slot})', 'stream', 1),
                  f'record made[{slot}] on stream', f'wait made[{slot}] on comm']
        both = [partners(BIG, slot, **how), add_pairs(BIG, slot)]
        lines += sum(reversed(both) if late else both, []) + [f'record free[{slot}] on comm']
    return lines + 5 * gather('comm')

def pairs_one_behind(count=5, at_once=True):
    """`one_behind` in a ring of cables. The partners add up right after a band went out, or before its sums."""
    def sent():
        band = [reserve('comm'), launch(f'signal ({RING}, 6, {BIG}, 4, 29, 0)', 'comm', 1)]
        return band + (partners(BIG) if at_once else [])
    def added(lag): return ([] if at_once else partners(BIG)) + add_pairs(BIG, lag=lag)
    lines = sent()
    for _ in range(count - 1): lines += sent() + added(1)
    return lines + added(0) + 4 * gather('comm')

def summed(count=409600):
    """A sum that the CPUs do, and whose results a kernel takes."""
    return [launch(f'signal ({RING}, 3, {count}, 4, 5, -1)', 'stream', 1),
            launch(f'wait_for_quarters ({RING}, {count}, 0, 9)', 'stream'),
            launch(f'widen_quarters (ring_state, 1, {SLAB}, d_c, {count})', 'stream')]

def beside(join, inside=False):
    """A band that another stream adds up, and then three small gathers. `join` stands between them."""
    mark = '> ' if inside else ''
    band = [mark + line for line in [*send(BIG, 0), 'record made on stream', 'wait made on comm', *add(BIG, 0),
                                     'record done on comm']]
    return (['run graph1 on stream'] if inside else []) + band + join + 3 * gather() + ['finish device'] + gather()

EARLY, UNSURE = 'a slot may be written to too early', 'the number of an operation is not certain'
CASES = [
    ('small gathers, one after the other', 5 * gather(), None),
    ('bands in a stream of their own', apart(BIG), None),
    ('the same with small ones', apart(SMALL), EARLY),
    ('the same without the wait for the last sum of a slot', apart(BIG, free=False), EARLY),
    ('the same without the wait for the next layer', apart(BIG, last=False), EARLY),
    ('the same if the next layer is in the other stream', apart(BIG, then='stream'), EARLY),
    ('the same if the event comes before the sum', apart(BIG, recorded_early=True), EARLY),
    ('bands that are added up one behind', one_behind(BIG), None),
    ('the same with small ones', one_behind(SMALL), EARLY),
    ('bands in pairs', in_pairs(), None),
    # The ring's thread waits for the partners' sums of the band before, and those come after the last sum of the slot.
    ('the same without the wait for the last sum of a slot', in_pairs(free=False), UNSURE),
    ('the same if nobody says that the second part is added', in_pairs(parts=(0, 1)), 'wait for each other'),
    ('the same if the sums of all wait first', in_pairs(late=True), 'wait for each other'),
    ('the same if a part is added twice', in_pairs(parts=(0, 1, 1)), 'rings again'),
    ('bands in pairs that are added up one behind', pairs_one_behind(), None),
    ('the same if the partners add up after the next band went out', pairs_one_behind(at_once=False),
     'wait for each other'),
    ('sums that the CPUs do', 5 * summed(), None),
    ('the same between gathers', 3 * (summed() + gather()), None),
    ('a band beside small gathers', beside([]), EARLY),
    ('the same with an event for its sum', beside(['wait done on stream']), None),
    ('the same if the event is another one', beside(['wait made on stream']), EARLY),
    ('the same if the host waits for its sum', beside(['finish comm']), None),
    ('the same if the host waits for the other stream', beside(['finish stream']), EARLY),
    ('the same if all of it is a graph', beside([], inside=True), None),
    ('gathers in two streams that know nothing of each other', gather() + gather('comm') + gather(), UNSURE),
    ('a wait for something else than what was sent', gather()[:1] + gather(bytes=99)[1:], 'waits for something else'),
    ('a kernel that nobody has told this about', gather() + [launch('take_all (ring_state, 1)', 'stream')],
     'nothing is known'),
]

def judged(lines):
    """What `slots.py` says to a trace that is the same for all ranks: each kind of finding with its texts."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt') as file:
        file.write('== test\n' + '\n'.join(lines) + '\n')
        file.flush()
        try:
            all = slots.All(file.name)
            all.run()
            checked, _, bad = all.check()
        except slots.Wrong as error: return {str(error): [str(error)]}, 0
        return {EARLY: [what for _, what in bad], UNSURE: [what for _, what in all.notes]}, sum(checked.values())

wrong = 0
def expect(what, fine, seen):
    global wrong
    wrong += not fine
    print(f'{"ok  " if fine else "BAD "} {what}{"" if fine else f": {seen}"}')

with open(f'{HERE}/slots/exam_of_24_december.txt') as file: real = file.read().split('\n')[:-1]
found, _ = judged(real)
places = {tuple(map(int, re.findall(r'operation (\d+)', what))) for what in found.get(EARLY, [])}
expect('the exam of 24 December has two such places, one in each half',
       places == {(9, 6), (18, 15)} and len(found[EARLY]) == 24 and not found[UNSURE], found)
for what, lines, should in CASES:
    found, checked = judged(lines)
    has = [kind for kind, texts in found.items() if texts]
    # If a slot is taken too early, the numbers can be uncertain as well.
    expect(what, not has and checked if should is None else has and should in has[0], (has, checked, found))
sys.exit(f'FAIL, {wrong} wrong' if wrong else print(f'PASS, {len(CASES) + 1} traces'))
