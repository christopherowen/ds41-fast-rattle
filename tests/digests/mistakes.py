#!/usr/bin/env python3
"""Does first.py notice what it should? mistakes.py LOG{rank} ROWS

The logs are of the program `digests`, with a prompt of ROWS tokens twice: `tests/trace/four.py FOLDER digests ROWS`
with LOGS=FOLDER leaves `case0.{rank}`. Here they are also those of ds41-fast, with one mistake at a time."""

import os
import re
import subprocess
import sys
import tempfile

import first

RANKS = range(first.RANKS)


def changed(line):
    """The line with another last digest."""
    return line[:-1] + ('0' if line[-1] != '0' else '1')


def main():
    if len(sys.argv) != 3 or '{rank}' not in sys.argv[1]: sys.exit(__doc__)
    paths, rows = sys.argv[1], int(sys.argv[2])
    logs = [open(paths.replace('{rank}', str(rank)), errors='replace').read().split('\n') for rank in RANKS]
    here = os.path.dirname(os.path.abspath(__file__))
    bad = 0

    def alter(pattern, change, ranks=RANKS):
        """Every line of these ranks for which the pattern holds becomes the lines that `change` gives."""
        def make(rank):
            if rank not in ranks: return logs[rank]
            hits = [bool(re.match(pattern, line)) for line in logs[rank]]
            assert any(hits), pattern
            return [new for hit, line in zip(hits, logs[rank]) for new in (change(line) if hit else [line])]
        return [make(rank) for rank in RANKS]

    def more(line, ranks=RANKS): return [log + [line] * (rank in ranks) for rank, log in enumerate(logs)]

    def other_token():
        """The head gives another token, both times, and the next pass has it."""
        now = alter(r'digest token [13] ', lambda line: [f'{line.rsplit(" ", 1)[0]} 77'])
        return [[re.sub(r'^(digest pass [24] \d+ 1) .*', rf'\1 {first.digest([77])}', line) for line in log]
                for log in now]

    # Passes 1 and 3 are the prompt, and place 13 is after layer 12.
    cases = [
        ('the same logs', logs, [], 0, ['PASS']),
        ('another row after layer 12', alter(r'digest rows [13] 13 ', lambda line: [changed(line)]), [], 1,
         [f'the prompt of {rows} rows, after layer 12: 1 of {rows} rows differ', 'the mover and ds41-fast']),
        ('the same from there on', alter(r'digest rows [13] (1[3-9]|[2-4]\d) ', lambda line: [changed(line)]), [], 1,
         ['after layer 12:']),
        ('another row after the embedding', alter(r'digest rows [13] 0 ', lambda line: [changed(line)]), [], 1,
         ['after the embedding:']),
        ('another row in the next pass', alter(r'digest rows [24] 41 ', lambda line: [changed(line)]), [], 1,
         [f'the pass of 1 rows from position {rows} on, in what goes into the head']),
        ('another row on one rank', alter(r'digest rows [13] 13 ', lambda line: [changed(line)], [3]), [], 1,
         ['ds41-fast does not agree with itself', 'after layer 12', 'rank 0 and rank 3']),
        ('another row the second time', alter(r'digest rows 3 13 ', lambda line: [changed(line)]), [], 1,
         ['ds41-fast does not agree with itself', 'after layer 12', 'turn 2']),
        ('another token', other_token(), [], 1, ['has 77', 'so it is the head']),
        ('no rows after layer 12', alter(r'digest rows [13] 13 ', lambda line: []), [], 1,
         ['after layer 12', 'has 0.']),
        ('a row less', alter(r'digest rows [13] 13 ', lambda line: [line.rsplit(' ', 1)[0]]), [], 1,
         ['after layer 12', f'has {rows} rows', str(rows - 1)]),
        ('it ran once', alter(r'digest \w+ [34] ', lambda line: []), [], 2, ['ran 1 times']),
        ('another digest of the same numbers', alter('digest test ', lambda line: [changed(line)]), [], 2,
         ['another digest']),
        ('no digests', alter('digest ', lambda line: []), [], 2, ['has no digests']),
        ('half of a line', alter(r'digest rows 1 13 ', lambda line: ['digest rows 1 13']), [], 2, ['no whole line']),
        ('a word in a line', alter(r'digest rows 1 13 ', lambda line: [line + 'x']), [], 2, ['no whole line']),
        ('a pass that failed', more('digest failed 4', [1]), [], 2, ['refused', 'rank 1', 'digest failed 4']),
        ('no Engram', more('digest without 3 14', [2]), [], 2, ['refused', 'digest without 3 14']),
        ('a fallback', more('[ds41_tp4] rank=0 CUDA Graph capture failed for M=1; falling back to eager', [0]), [], 2,
         ['refused', 'falling back']),
        ('a line that is fine', more('rank=0 loaded fallback native 1214 vision pack', [0]), ['--fine', 'vision pack'],
         0, ['fine ', 'PASS']),
        ('a late store', more('[ds41_engram] rank=0 stall step=1 slot=0 M=1 wait_ms=3.200 local_ms=0.1', [0]), [], 0,
         ['late ', 'PASS']),
        ('a store in time', more('[ds41_engram] rank=0 stall step=1 slot=0 M=1 wait_ms=0.000 local_ms=0.1', [0]), [], 0,
         ['PASS']),
    ]
    with tempfile.TemporaryDirectory() as place:
        for what, theirs, options, end, words in cases:
            for rank in RANKS:
                with open(f'{place}/{rank}', 'w') as file: file.write('\n'.join(theirs[rank]))
            found = subprocess.run([sys.executable, f'{here}/first.py', 'both', paths, f'{place}/{{rank}}', '--prompts',
                                    str(rows), *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            fine = found.returncode == end and all(word in found.stdout for word in words)
            if 'in time' in what: fine = fine and 'late ' not in found.stdout
            bad += not fine
            print(f'{"ok  " if fine else "BAD "} {what}: {found.stdout.strip().splitlines()[-1][:200]}')
            if not fine: print(found.stdout)
    print(f'{len(cases)} cases, {bad} bad')
    sys.exit(bad > 0)


if __name__ == '__main__': main()
