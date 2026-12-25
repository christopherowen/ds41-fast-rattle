"""Compares every row in two sets of logs with digests: all.py OURS{rank} THEIRS{rank}

`first.py` compares pass N of one program with pass N of the other. That needs one client, and prompts that begin with
nothing kept. Here it doesn't matter which pass a row was in: the same place, row and digest have to be there as often on
both sides. What only one side has is listed. If the other has the same row with the same digest too, one of them only ran
it more often. Otherwise it is NEW.

Only passes of one slot have lines. With several clients at once, a prompt that ran alone on one side and together with
others on the other side is NEW too. So whether NEW rows mean anything has to be looked at, pass by pass.
It ends with 0 if there are none.
"""
import collections, sys


def rows(path):
    """The passes that have a digest, for each place, row and digest."""
    have = collections.defaultdict(list)
    for line in open(path, errors='replace'):
        words = line.split()
        if words[:2] != ['digest', 'rows']: continue
        number, place, first, step = map(int, words[2:6])
        for at, digest in enumerate(words[6:]): have[place, first + at * step, digest].append(number)
    return have


new_in_all = 0
for rank in range(4):
    ours, theirs = (rows(words.format(rank=rank)) for words in sys.argv[1:3])
    same = sum(min(len(ours.get(key, ())), len(theirs.get(key, ()))) for key in ours.keys() | theirs.keys())
    print(f'rank {rank}: {same} digests of rows are the same')
    if not same: sys.exit('There is nothing to compare')
    for name, mine, other in ('ours', ours, theirs), ('theirs', theirs, ours):
        more, new, times = set(), collections.defaultdict(set), [0, 0]
        for (place, row, digest), passes in mine.items():
            there = len(other.get((place, row, digest), ()))
            if len(passes) <= there: continue
            times[not there] += len(passes) - there
            if there: more.add(row)
            else: new[passes[0]].add(row)
        new_in_all += times[1]
        print(f'   only {name}: {times[0]} more often, of rows {sorted(more)[:12]}; {times[1]} NEW'
              + ''.join(f'; pass {number}: rows {min(which)} to {max(which)}' for number, which in sorted(new.items())))
print('PASS' if not new_in_all else f'{new_in_all} digests are NEW')
sys.exit(new_in_all > 0)
