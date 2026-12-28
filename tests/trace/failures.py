"""Lets each kind of call fail as each rank, and checks that the mover stops:
failures.py [--at REGEX | --calls REGEX] OUT PROGRAM ARGUMENTS...

`{rank}` in the arguments stands for the rank, which the program also gets as RANK.

PROGRAM is run once as it is, and then with the first, the middle and the last call of each kind failing. `OUT` in its
arguments stands for where it writes its trace. After the call that failed it may only clean up, and it has to end with
status 1 and to say what went wrong. Or the call was one that sorts the memory for the weights, and it says that it goes on
without. `sorted.py` tries more of these.

With --at only the launches and the memory whose lines in the trace match REGEX fail: the first, the middle and the last
one of each kernel, and of each sort of buffer. So one can try what a change is about before all the others. With --calls
only the calls whose names match fail, as `cuMem` for all that has to do with memory.

It takes hours. With TRIED=FOLDER each result is also added to `FOLDER/0.txt` as rank 0, and so on, as soon as it is
there. What is fine there isn't tried again, so a run that was stopped goes on with the same folder. That is only right
with the same program. JOBS says how many run beside each other, or else four.
"""
import collections, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import ranks

# What may follow a failure: nothing that starts work or moves bytes. A stream that was recording has to end that, and
# nobody may run the graph.
CLEANING = re.compile(r'(free|ask|finish|unmap|release|destroy) |captured graph\d+ steps \d+$|== end$')
# Nothing depends on these any more when they are called, so nobody is told if they fail.
QUIET = {
    'cuMemFree_v2': 'the buffer is gone for the mover, and its memory stays taken',
    'cuMemFreeHost': 'the same',
    'cuStreamDestroy_v2': 'the stream is idle, and the mover ends',
    'cuEventDestroy_v2': 'the event is not waited for any more',
    'cuMemUnmap': 'the slab is not in use, and its memory stays taken',
    'cuMemRelease': 'the same',
    'cuMemAddressFree': 'the same',
}
# What the mover says when it can't sort the memory or measure it. Then it goes on, and all it does is the same.
UNSORTED = re.compile(r'memory pages are not sorted by kind: |the speed of the memory could not be measured')
# These only ask whether memory may be freed. If that fails, it isn't, and the mover may end as if nothing had been.
ASKING = ('cuStreamQuery', 'cuEventQuery')

longest = 0

def run_once(command, **how):
    """Runs a program that is run again and again. If one takes ten times as long as the slowest before it, it hangs,
    and nothing more is tried. So the first one has to read the whole pack, which most do. Others stop at once."""
    global longest
    start, limit = time.monotonic(), max(60, 10 * longest) if longest else 1800
    try: done = subprocess.run(command, capture_output=True, timeout=limit, **how)
    except subprocess.TimeoutExpired:
        print(f'FAIL: still running after {limit:.0f} s, and the slowest one before took {longest:.0f} s: {command}, '
              f'TRACE_FAIL={how["env"].get("TRACE_FAIL")!r}, TRACE_OUT={how["env"].get("TRACE_OUT")!r}', flush=True)
        # The others may hang as well, so nobody waits for them.
        os._exit(1)
    longest = max(longest, time.monotonic() - start)
    return done

def calls_of(out):
    """How often each call was made that may fail."""
    return {name: int(count) for name, count in (line.split() for line in open(out + '.calls'))}

def tried_file():
    """Where this rank's results are kept, or None."""
    folder = os.environ.get('TRIED')
    return f'{folder}/{os.environ["RANK"]}.txt' if folder else None

def fine_before():
    """The failures that an earlier run has handled, as (name, at, count)."""
    path = tried_file()
    lines = open(path) if path and os.path.exists(path) else []
    fine = (re.match(r'ok  (\w+):(\d+) of (\d+): ', line) for line in lines)
    return {(it[1], int(it[2]), int(it[3])) for it in fine if it}

def places(out, regex):
    """The calls behind the lines of the trace `out` that match, as (name, at, count), at most three of each sort."""
    counts, found = collections.Counter(), collections.defaultdict(list)
    for line in open(out):
        line = line.removeprefix('| ')
        if line.startswith('launch '):
            how = line[:line.index('(')].split()
            # A launch that says more than its block goes through the other call.
            name = 'cuLaunchKernelEx' if {'overlaps', 'signals'} & set(how) else 'cuLaunchKernel'
            sort = how[1]
        elif line.startswith('allocate device '): name, sort = 'cuMemAlloc_v2', re.sub(r'\d+', 'N', line.split()[2])
        else: continue
        counts[name] += 1
        if re.search(regex, line): found[name, sort].append(counts[name])
    calls = calls_of(out)
    assert all(calls[name] == count for name, count in counts.items()), (counts, calls)
    return sorted({(name, at, calls[name]) for (name, _), all in found.items()
                   for at in (all[0], all[len(all) // 2], all[-1])})

def each_failure(out, run, before={}, apart=(), tried=(), keep=None, only=None, names=''):
    """`run(fail, out)` runs the program and gives its status and what it said last. Tries only calls that come after
    those in `before`, and leaves out those in `apart` and `tried`. Adds each result to the file `keep`. `only` picks
    calls by their lines, and `names` by their names. Returns how many failures it missed."""
    status, said = run('', out)
    assert status == 0 and not UNSORTED.search(said), (status, said)
    print(f'nothing fails: status 0, {longest:.0f} s for the slowest run so far')
    tries = []
    for name, count in sorted(calls_of(out).items()):
        if name in apart or not re.search(names, name): continue
        first = before.get(name, 0) + 1
        tries += [(name, at, count) for at in sorted({first, (first + count) // 2, count}) if first <= count]
    if only: tries = places(out, only)
    assert tries, 'nothing matches'
    if tried:
        left = [which for which in tries if which not in tried]
        print(f'{len(tries) - len(left)} of {len(tries)} failures were handled in an earlier run')
        tries = left
    def one(which):
        name, at, count = which
        mine = f'{out}.{name}.{at}'
        status, said = run(f'{name}:{at}', mine)
        lines = [line.rstrip('\n') for line in open(mine)]
        for path in (mine, mine + '.calls'): os.remove(path)
        where = next((i for i, line in enumerate(lines) if line.startswith('FAILED ')), None)
        after = [] if where is None else [line for line in lines[where + 1:] if not CLEANING.match(line)]
        if name in QUIET:
            bad = where is None or status not in (0, 1)
        elif status == 0 and UNSORTED.search(said):
            bad = where is None
        elif name in ASKING and status == 0:
            bad = where is None or after
        else:
            bad = where is None or status != 1 or not said or after
        line = (f'{"BAD " if bad else "ok  "}{name}:{at} of {count}: status {status}, {said!r}'
                + (f', then {len(after)} more, first {after[0][:80]!r}' if after else ''))
        if keep:
            # One write, so that the lines of others don't get into it.
            with open(keep, 'a') as file: file.write(line + '\n')
        return bool(bad), line
    wrong = 0
    # Each run reads the whole pack.
    with ThreadPoolExecutor(int(os.environ.get('JOBS', 4))) as pool:
        for bad, line in pool.map(one, tries):
            wrong += bad
            print(line)
    print(f'{len(tries)} failures tried, {wrong} not handled')
    return wrong

def main():
    ranks.each()
    if tried_file(): os.makedirs(os.environ['TRIED'], exist_ok=True)
    picked = {}
    if sys.argv[1] in ('--at', '--calls'):
        _, how, regex = [sys.argv.pop(0) for _ in range(3)]
        sys.argv.insert(0, __file__)
        picked = {'only' if how == '--at' else 'names': regex}
    program = sys.argv[2:]
    def run(fail, out):
        command = [out if word == 'OUT' else word for word in program]
        done = run_once(command, env={**os.environ, 'TRACE_FAIL': fail}, text=True)
        lines = done.stderr.strip().split('\n')
        said = next(filter(UNSORTED.search, lines), lines[-1]) if done.returncode == 0 else lines[-1]
        return done.returncode, said[:160]
    wrong = each_failure(sys.argv[1], run, tried=fine_before(), keep=tried_file(), **picked)
    ranks.end(wrong, f'{wrong} failures not handled')

if __name__ == '__main__':
    sys.stdout.reconfigure(line_buffering=True)
    main()
