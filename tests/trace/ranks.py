"""Runs a command as all four ranks at once, with RANK set and `{rank}` in its arguments replaced: ranks.py COMMAND...

An offset that a rank gets wrong is right as rank 0, where it is 0. So whatever checks the mover has to do that as all
four ranks. `compare.py`, `failures.py` and `orders.py` call `each` first, and nothing else says PASS.
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

RANKS = 4

def run(command, together):
    """Prints what each says, and returns the ranks as which it failed."""
    def one(rank):
        words = [word.replace('{rank}', str(rank)) for word in command]
        out = {'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT} if together else {}
        return subprocess.run(words, env={**os.environ, 'RANK': str(rank)}, text=True, **out)
    bad = []
    with ThreadPoolExecutor(RANKS if together else 1) as pool:
        for rank, done in enumerate(pool.map(one, range(RANKS))):
            print(done.stdout or '', end='', flush=True)
            if done.returncode: bad.append(rank)
    return bad

def verdict(bad):
    print(f'FAIL as rank {", ".join(map(str, bad))}' if bad else f'PASS as all {RANKS} ranks')
    sys.exit(bool(bad))

def each(together=False):
    """The rank to run as. A program that wasn't started as one rank is started again as each of them here, and ends."""
    if 'RANK' in os.environ: return int(os.environ['RANK'])
    if not any('{rank}' in word for word in sys.argv[1:]): sys.exit('FAIL: no argument has a place for {rank}')
    verdict(run([sys.executable, *sys.argv], together))

def end(wrong, what):
    """Ends a program that ran as one rank. That is no PASS, even if it was the only one."""
    print(f'rank {os.environ["RANK"]}: {"WRONG" if wrong else "nothing wrong"}, {what}')
    sys.exit(bool(wrong))

if __name__ == '__main__':
    bad = run(sys.argv[1:], True)
    if bad: print(f'failed as rank {", ".join(map(str, bad))}')
    sys.exit(bool(bad))
