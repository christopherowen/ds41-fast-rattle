"""Lets each kind of call fail, and checks that the mover's program stops: failures.py OUT PROGRAM ARGUMENTS...

PROGRAM is run once as it is, and then with the first, the middle and the last call of each kind failing. `OUT` in its
arguments stands for where it writes its trace. After the call that failed it may only clean up, and it has to end with
status 1 and to say what went wrong.
"""
import os, re, subprocess, sys

sys.stdout.reconfigure(line_buffering=True)

# What may follow a failure: nothing that starts work or moves bytes.
CLEANING = re.compile(r'(free|ask|finish|unmap|release|destroy) |== end$')
# Nothing depends on these any more when they are called, so nobody is told if they fail.
QUIET = {
    'cuMemFree_v2': 'the buffer is gone for the mover, and its memory stays taken',
    'cuMemFreeHost': 'the same',
    'cuStreamDestroy_v2': 'the stream is idle, and the mover ends',
    'cuEventDestroy_v2': 'the event is not waited for any more',
}

# These only ask whether memory may be freed. If that fails, it isn't, and the mover may end as if nothing had been.
ASKING = ('cuStreamQuery', 'cuEventQuery')

out, program = sys.argv[1], sys.argv[2:]
command = [out if word == 'OUT' else word for word in program]

def run(fail=''):
    done = subprocess.run(command, env={**os.environ, 'TRACE_FAIL': fail}, capture_output=True, text=True)
    return done.returncode, done.stderr.strip().split('\n')[-1][:160]

status, said = run()
assert status == 0, (status, said)
calls = [line.split() for line in open(out + '.calls')]
wrong = tried = 0
for name, count in sorted(calls):
    count = int(count)
    for at in sorted({1, (count + 1) // 2, count}):
        status, said = run(f'{name}:{at}')
        tried += 1
        lines = [line.rstrip('\n') for line in open(out)]
        where = next((i for i, line in enumerate(lines) if line.startswith('FAILED ')), None)
        after = [] if where is None else [line for line in lines[where + 1:] if not CLEANING.match(line)]
        if name in QUIET:
            bad = where is None or status not in (0, 1)
        elif name in ASKING and status == 0:
            bad = where is None or after
        else:
            bad = where is None or status != 1 or not said or after
        wrong += bool(bad)
        print(f'{"BAD " if bad else "ok  "}{name}:{at} of {count}: status {status}, {said!r}'
              + (f', then {len(after)} more, first {after[0][:80]!r}' if after else ''))
print('FAIL' if wrong else 'PASS', f'{tried} failures tried, {wrong} not handled')
sys.exit(wrong > 0)
