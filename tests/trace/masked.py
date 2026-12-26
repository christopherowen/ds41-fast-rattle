"""Checks passes with masks in the trace of the mover: masked.py RUST_TRACE, with `{rank}` in its name.

`traced` runs some passes twice, without masks (`unmasked_*`) and then with them (`masked_*`). ds41-fast has other
kernels for the layers of a pass with masks, which give the same numbers, and `compare.py` only compares what comes after
them. Here the layers have to be those of the pass without masks, which `compare.py` compares in full. Then each row
that has a mask has to get its own words, and no other row any.
"""
import re, sys
import compare, ranks

WORDS, STEP = 4040, 2654435761
# In these phases some rows have none, and this is the pass without masks that has as many rows.
SOME = {'masked_some_of_6': 'unmasked_6_rows', 'masked_prefill_3x300': None}
AS = {'masked_greedy': 'unmasked_6_rows', **SOME}
# These have a number that counts what was there before.
COUNTED = {'check_carry': 'passes', 'norm_in_place': 'passes', 'prefetch_early': 'long passes', 'snapshot_win_ring': 'tokens',
           'commit_staged': 'tokens'}

def layers(lines):
    """What a pass runs up to the last layer, in the order in which it runs, whether in a graph or not."""
    lines = [line.removeprefix('> ') for line in lines]
    end = next(at for at, line in enumerate(lines) if line.startswith('launch last_hidden'))
    # The windows of an earlier pass may come before it.
    start = max((at + 1 for at, line in enumerate(lines[:end]) if 'd_dspark_seed_' in line and 'mean_tap' not in line), default=0)
    # Making a graph runs nothing, and the CPU only then says what it will read soon.
    left = re.compile(r'\| |capture |captured |ready |run |ring prefetch_(next|after )|copy-async h2d d_(grammar|page_tables)')
    found = [re.sub(' = [0-9a-f]{8} on', ' on', line) for line in lines[start:end] if not left.match(line)]
    # With masks, the last layer's other work is waited for before the head, and else behind it.
    waits = re.compile(r'(record|wait) ev_(aux_idle|l2_post_join) on |ring prefetch_after_join ')
    while waits.match(found[-1]): found.pop()
    return found

def windows(lines):
    """What makes the drafter's windows of a pass."""
    lines = [line.removeprefix('> ') for line in lines]
    end = next(at for at, line in enumerate(lines) if line.startswith('launch last_hidden'))
    return [line for line in lines[end:] if re.match('launch .*(d_dspark_seed_|d_seed_stage)', line)]

def apart(one, other):
    """The numbers that aren't the same in two lines, if the rest is."""
    [a, b] = [re.split(r'(?<![\w.])(\d+)\b', line) for line in (one, other)]
    if len(a) != len(b) or a[::2] != b[::2]: return None
    return [(int(x), int(y)) for x, y in zip(a[1::2], b[1::2]) if x != y]

def differences(plain, masked):
    later = {}
    for one, other in ((layers(plain), layers(masked)), (windows(plain), windows(masked))):
        if len(one) != len(other): yield f'{len(one)} lines without masks, {len(other)} with them'
        for before, after in zip(one, other):
            if before == after: continue
            name, found = before.split()[1], apart(before, after)
            by = {y - x for x, y in found or [(0, 0)]}
            # The places in the text of all rows that a slot keeps are later ones.
            if name not in COUNTED or min(by) <= 0 or len(by) > 1 or len(found) > 1 and name != 'commit_staged' \
                    or by != {later.setdefault(COUNTED[name], *by)}:
                yield f'- {before}\n+ {after}'

def words(phase, lines):
    """What is wrong with the masks of a phase."""
    copies = re.compile(r'copy-async h2d d_grammar_(masks|row_active)(?:\+(\d+))? <- h_grammar_\1(?:\+(\d+))? (\d+) = (\w+) on stream')
    found = [copies.fullmatch(line).groups() for line in lines if 'h2d d_grammar' in line]
    *masks, (last, *_, count, flags) = found
    has = lambda row: phase not in SOME or row % 3 != 1
    rows = [row for row in range(int(count)) if has(row)]
    if last != 'row_active' or not rows or rows[-1] != int(count) - 1: yield f'{count} rows and {rows}'
    sent = []
    for name, to, start, size, said in masks:
        first, some = int(to or 0) // (4 * WORDS), int(size) // (4 * WORDS)
        sent += range(first, first + some)
        numbers = (at * STEP % 2**32 for at in range(first * WORDS, (first + some) * WORDS))
        data = b''.join(number.to_bytes(4, 'little') for number in numbers)
        if name != 'masks' or to != start or digest(data) != said: yield f'other words from row {first} on'
    if sent != rows: yield f'masks for {sent} and not {rows}'
    if flags != digest(bytes(has(row) for row in range(int(count)))): yield f'the flags of {count} rows'

def digest(data):
    """What `digest` in `recorder.cpp` says of these bytes."""
    total = 14695981039346656037
    data += bytes(8 - len(data) % 8)
    for at in range(0, len(data), 8):
        total = (total ^ int.from_bytes(data[at:at + 8], 'little')) * 1099511628211 % 2**64
        total ^= total >> 29
    return f'{(total ^ total >> 32) % 2**32:08x}'

def main():
    ranks.each()
    trace, wrong, checked = compare.phases(sys.argv[1]), 0, 0
    for phase, lines in trace.items():
        if not phase.startswith('masked_'): continue
        plain = AS.get(phase, 'un' + phase)
        found = list(words(phase, lines))
        if plain in trace: found += differences(trace[plain], lines)
        # `compare.py` leaves out what a graph runs here.
        if any(line.startswith('> launch last_hidden') for line in lines): found.append('a graph chooses tokens without the masks')
        for each in found[:9]: print(f'{phase}: {each}')
        wrong, checked = wrong + len(found), checked + (plain in trace)
    # Here each mask is for a row that gets no token, so the mover refuses the order, and that has to come first.
    runs = [line for line in trace.get('masks_too_far', ['nothing']) if not line.startswith(('phase', 'copy', 'wait', 'record', 'finish'))]
    for each in runs[:9]: print(f'masks_too_far: {each}')
    wrong += len(runs)
    ranks.end(wrong or checked < 7, f'{checked} passes with masks have the layers of those without')

if __name__ == '__main__': main()
