#!/usr/bin/env python3
"""Finds the first layer whose rows differ between the mover and ds41-fast. README.md says how both have to run.

    tests/digests/first.py ask PORT              # on rank 0: sends each prompt twice to the server there
    tests/digests/first.py mover LOG{rank}       # does the mover agree with itself?
    tests/digests/first.py both LOG{rank} LOG{rank}      # the mover's logs, and then those of ds41-fast

`{rank}` stands for 0 to 3. With `--fine REGEX` a line that somebody has looked at isn't refused. `--prompts 4,48` is
for prompts of other lengths than 4, 48, 100 and 1000. `--alone` is for ranks that ran without the others, as in
`both.sh`: where they would have got rows from each other, the ranks aren't compared with each other.

It ends with 0 if all is the same, 1 if something differs, and 2 if the logs can't tell."""

import json
import re
import sys
import urllib.request
from collections import defaultdict

RANKS = 4
# The shortest first: if the first layer differs already, that is the easiest one to look at.
LENGTHS = [4, 48, 100, 1000]
# Up to here every rank has all rows in every layer.
SHARED = 639
EMBEDDED, HEAD = 0, 41
START, MASK = 0xcbf29ce484222325, (1 << 64) - 1

# A program that does something else than it should, or a pass that ended with an error.
REFUSED = re.compile(r'fall(ing|s)?[ _-]?back|fail(ed)?[ _-]closed|\bFATAL\b|\bWARNING\b|capture failed|numerical fault'
                     r'|\bNaN\b|fault detected|fetch failed|^digests: |^mover: (pass|row) ')
# ds41-fast says this for each decode pass if DS41_ENGRAM_STALL_LOG=1. The pass waits, so the numbers are the same.
LATE = re.compile(r'\bstall step=.* wait_ms=(?!0\.000 )')
# What follows each kind of line. H is a digest.
KINDS = {'test': 'H', 'pass': r'\d+ \d+ \d+ H', 'rows': r'\d+ \d+ \d+ \d+( H)+', 'token': r'\d+ (\d+|none)',
         'without': r'\d+ \d+', 'failed': r'\d+'}
KIND = '|'.join(f'{kind} {rest}' for kind, rest in KINDS.items()).replace('H', '[0-9a-f]{16}')
LINE = re.compile(f'digest ({KIND})$')


class Unclear(Exception):
    """The logs don't say whether the programs do the same."""


class Differs(Exception):
    pass


def mix(value, word):
    value = (value ^ word) * 0x100000001b3 & MASK
    return value ^ value >> 32


def digest(words):
    value = START
    for word in words: value = mix(value, word)
    return f'{value:016x}'


def test_row():
    """The digest of the numbers from 0 to 20479, four in a word. Both programs say it first."""
    return digest(sum(at + i << 16 * i for i in range(4)) for at in range(0, 20480, 4))


def prompt(length):
    """Tokens that look like chance, the same ones every time."""
    tokens, value = [], length
    for _ in range(length):
        value = (value * 1103515245 + 12345) % 2 ** 31
        tokens.append(1000 + (value >> 8) % 100000)
    return tokens


def ask(port):
    for length in LENGTHS:
        for turn in range(2):
            # With a salt of its own, no request starts from what another one has left behind.
            body = {'model': 'deepseek-v4.1-flash-1214', 'prompt': prompt(length), 'temperature': 0, 'max_tokens': 2,
                    'ignore_eos': True, 'cache_salt': f'digests {length} {turn}'}
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions', json.dumps(body).encode(),
                                             {'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=300) as answer:
                text = json.load(answer)['choices'][0]['text']
            print(f'{length} tokens: {text!r}', flush=True)


class Pass:
    def __init__(self, start, rows, tokens):
        self.key = (start, rows, tokens)
        self.token, self.places = None, defaultdict(dict)    # places: position -> digest


def read(name, path, fine):
    """The passes in a log. What it prints or refuses is a line of the log itself."""
    passes, now, tested, refused = [], {}, False, []
    with open(path, errors='replace') as log: lines = log.read().split('\n')
    for number, line in enumerate(lines, 1):
        where = f'{name}, line {number}: {line[:200]}'
        if not line.startswith('digest '):
            if LATE.search(line): print(f'late   {where}')
            elif REFUSED.search(line):
                if fine and fine.search(line): print(f'fine   {where}')
                else: refused.append(where)
            continue
        match = LINE.match(line)
        if not match: raise Unclear(f'{where}\n    is no whole line')
        kind, *words = match[1].split()
        if kind == 'test':
            if words != [test_row()]: raise Unclear(f'{where}\n    has another digest of the same numbers')
            tested, now = True, {}
        elif kind == 'pass':
            now[words[0]] = one = Pass(int(words[1]), int(words[2]), words[3])
            passes.append(one)
        elif kind in ('without', 'failed') or words[0] not in now:
            refused.append(where)
        elif kind == 'token':
            now[words[0]].token = words[1]
        else:
            place, first, step = map(int, words[1:4])
            now[words[0]].places[place].update({first + i * step: one for i, one in enumerate(words[4:])})
    if refused: raise Unclear('\n    '.join(['these lines are refused:', *refused]))
    if not tested: raise Unclear(f'{name} has no digests: is {path} the log of a program that writes them?')
    return passes


def place_name(place):
    return {EMBEDDED: 'after the embedding', HEAD: 'in what goes into the head'}.get(place, f'after layer {place - 1}')


def pass_name(key):
    start, rows, _ = key
    return f'the prompt of {rows} rows' if start == 0 else f'the pass of {rows} rows from position {start} on'


def same(key, one, other, names, everywhere=True):
    """Compares a pass of two logs, from the first place to the last one. If not `everywhere`, only the rows that both
    ranks have."""
    for place in range(HEAD + 1):
        a, b = one.places.get(place, {}), other.places.get(place, {})
        if everywhere and a.keys() != b.keys():
            only = sorted(a.keys() ^ b.keys())
            raise Differs(f'{pass_name(key)}, {place_name(place)}: {names[0]} has {len(a)} rows and {names[1]} has '
                          f'{len(b)}. Only one of them has position {only[0]}')
        both = sorted(a.keys() & b.keys())
        wrong = [position for position in both if a[position] != b[position]]
        if wrong:
            raise Differs(f'{pass_name(key)}, {place_name(place)}: {len(wrong)} of {len(both)} rows differ between '
                          f'{names[0]} and {names[1]}. The first is position {wrong[0]}')
    if None not in (one.token, other.token) and one.token != other.token:
        known = one.places.get(HEAD) and other.places.get(HEAD)
        raise Differs(f'{pass_name(key)}: {names[0]} has token {one.token} and {names[1]} has '
                      f'{other.token}. '
                      + ('What goes into the head is the same, so it is the head' if known else
                         'The layers are the same, and nobody said what goes into the head'))


def with_itself(program, ranks, alone):
    """The passes of each rank by their tokens, after comparing the turns, and then the ranks. `alone`: no rank got rows
    from another one, so after passes that need these the ranks may differ."""
    found = []
    for rank, passes in enumerate(ranks):
        turns = defaultdict(list)
        for one in passes: turns[one.key].append(one)
        found.append(turns)
    keys = sorted(set.intersection(*(set(turns) for turns in found)), key=lambda key: (key[0] + key[1], key))
    for length in LENGTHS:
        key = (0, length, digest(prompt(length)))
        for rank, turns in enumerate(found):
            if len(turns[key]) < 2:
                raise Unclear(f'{program}, rank {rank}: {pass_name(key)} ran {len(turns[key])} times from its start, '
                              f'and not twice')
        token = found[0][key][0].token
        if token in (None, 'none'): raise Unclear(f'{program}: {pass_name(key)} has no token')
        after = (length, 1, digest([int(token)]))
        if not all(turns[after] for turns in found):
            raise Unclear(f'{program}: after {pass_name(key)} there is no pass with its token {token}')
        if after not in keys: keys.append(after)
        for place in range(HEAD + 1):
            if not any(turns[key][0].places.get(place) for turns in found):
                print(f'       {program}, {pass_name(key)}: no rows {place_name(place)}')
    for key in keys:
        for rank, turns in enumerate(found):
            for turn, one in enumerate(turns[key][1:], 2):
                same(key, turns[key][0], one, (f'the first turn of rank {rank}', f'turn {turn}'))
    for key in keys:
        if alone and key[1] > SHARED:
            print(f"       {program}, {pass_name(key)}: the ranks ran alone, so they aren't compared with each other")
            continue
        for rank in range(1, RANKS):
            same(key, found[0][key][0], found[rank][key][0], ('rank 0', f'rank {rank}'), key[1] <= SHARED)
    return found, keys


def logs(program, paths, fine):
    if '{rank}' not in paths: raise Unclear(f'{paths} has no place for {{rank}}')
    return [read(f'{program}, rank {rank}', paths.replace('{rank}', str(rank)), fine) for rank in range(RANKS)]


def compare(words, fine, alone):
    programs = list(zip(('the mover', 'ds41-fast'), words))
    # All of them first, so that every refused line is known before anything is compared.
    read_logs = [(program, logs(program, paths, fine)) for program, paths in programs]
    found = []
    for program, ranks in read_logs:
        try: found.append(with_itself(program, ranks, alone))
        except Differs as what:
            raise Differs(f'{program} does not agree with itself. This has another cause than a wrong port:\n'
                          f'    {what}')
        rows = sum(len(one) for turns in found[-1][0] for key in found[-1][1] for one in turns[key][0].places.values())
        print(f'same   {program}: each turn, and all {RANKS} ranks, in {len(found[-1][1])} passes with {rows} rows')
    if len(found) == 1: return
    (ours, our_keys), (theirs, their_keys) = found
    keys = [key for key in our_keys if key in their_keys]
    for length in LENGTHS:
        # A pass after the prompt is only in both if both have chosen the same token. If not, the prompt differs.
        if (0, length, digest(prompt(length))) not in keys: raise Unclear(f'only one ran the prompt of {length} rows')
    for key in sorted(keys, key=lambda key: (key[0] + key[1], key)):
        for rank in range(RANKS):
            same(key, ours[rank][key][0], theirs[rank][key][0], ('the mover', f'ds41-fast on rank {rank}'))
        print(f'same   {pass_name(key)}')


def main():
    words, fine = sys.argv[1:], None
    alone = '--alone' in words
    if alone: words.remove('--alone')
    if '--fine' in words:
        at = words.index('--fine')
        fine = re.compile(words[at + 1])
        del words[at:at + 2]
    if '--prompts' in words:
        at = words.index('--prompts')
        LENGTHS[:] = map(int, words[at + 1].split(','))
        del words[at:at + 2]
    if len(words) == 2 and words[0] == 'ask': return ask(int(words[1]))
    if (words[:1], len(words)) not in ((['mover'], 2), (['both'], 3)): sys.exit(__doc__)
    try: compare(words[1:], fine, alone)
    except Unclear as what:
        print(f'UNCLEAR: {what}')
        sys.exit(2)
    except Differs as what:
        print(f'DIFFERS: {what}')
        sys.exit(1)
    print('PASS' if words[0] == 'both' else 'PASS: the mover agrees with itself. ds41-fast was not compared')


if __name__ == '__main__': main()
