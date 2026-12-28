#!/usr/bin/env python3
"""Loads a small pack with random numbers into sorted memory, and lets each call fail that this takes:
sorted.py STANDINS PROGRAM [STEP]

STANDINS is the folder that `build.sh` filled with ONLY_STAND_INS=1, and PROGRAM the mover's `sorted`, which compares
every byte on the GPU with the file. A call that fails may leave the weights in memory that isn't sorted, and then the
log has to say why. Or it ends the program with a message. But that may never say that all is well when a byte is wrong,
and never crash. Nothing may be left behind either: after a failure all memory of the sorting has gone back. And at
least 3 GiB always stay free.

Of each kind of call the first five fail, the last five, and every STEP-th in between (97), or with STEP 0 only the
first and the last. Then it tries other sorts of memory, too little of it, and memory that is seen late when it goes
back. With HASTE=1 the first failure that isn't handled ends all this.
"""
import collections, hashlib, os, random, re, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

LINE = re.compile(r'\[ds41_memory\] rank=0 weights: (.*)')
# What may happen after a call that failed, by what the program says at the end.
SORTED, PLAIN, STOPPED = 'sorted', 'plain', 'stopped'
# If one of these fails, some memory may still be in use, and the program has to stop.
STOP = {'cuCtxSynchronize', 'cuMemAddressFree', 'cuMemRelease', 'cuMemUnmap', 'cuStreamSynchronize'}
# After these it has to go on: the weights are read slower, or the log doesn't know how fast they are.
GO_ON = {'cuEventElapsedTime_v2', 'cuEventRecord', 'cuLaunchKernel', 'cuMemAddressReserve', 'cuMemAlloc_v2',
         'cuMemCreate', 'cuMemMap', 'cuMemSetAccess', 'cuMemcpyHtoDAsync_v2', 'cuMemsetD8Async'}
PAGE = 2 << 20

def pack(path, more=0):
    """Four layers with experts, the drafter, the embedding, and a part of the images' encoder. About 300 MB, and `more`
    bytes for the drafter that are all zero. From 512 MiB on, the mover measures how fast it reads the weights."""
    rng, tensors = random.Random(1), []
    def add(name, section, size): tensors.append((name, section, rng.randbytes(size)))
    add('embed.weight', 0, 21_000_001)
    for layer in (0, 1, 25, 39):
        for part in range(9): add(f'layers.{layer}.attn.{part}', 1, rng.randrange(3_000_000))
        for expert in range(6): add(f'layers.{layer}.ffn.experts.{expert}.w1.weight', 3, 6_000_000 + expert)
    add('mtp.0.ffn.experts.0.w1.weight', 3, 9_000_000); add('mtp.0.main_proj.weight', 5, 30_000_000)
    add('vision.norm.weight', 6, 40_000_000); add('head.weight', 0, 5)
    if more: tensors.append(('mtp.1.main_proj.weight', 5, bytes(more)))
    up = lambda n, to: (n + to - 1) // to * to
    start = up(112 + 232 * len(tensors), 65536)
    table, at = [], start
    for name, section, data in tensors:
        table.append(struct.pack('<128sIIII4QQQQ32s', name.encode(), 2, section, 1, 0, len(data), 0, 0, 0, at,
                                 len(data), len(data), hashlib.sha256(data).digest()))
        at = up(at + len(data), 256)
    end = up(at, 65536)
    with open(path, 'wb') as file:
        file.write(struct.pack('<8sIIIIQQQQ32s24s', b'DS41PACK', 1, 0, 4, 1, len(tensors), 112, start, end, b'', b''))
        file.write(b''.join(table))
        for (_, _, data), line in zip(tensors, table):
            file.seek(struct.unpack('<128sIIII4QQQQ32s', line)[9]); file.write(data)
        file.truncate(end)
    # Where the tensors of each layer are, and its experts, counted from the first tensor on.
    found = []
    for (name, section, data), line in zip(tensors, table):
        at = struct.unpack('<128sIIII4QQQQ32s', line)[9] - start
        layer = None if section in (0, 6) else int(name.split('.')[1]) if name.startswith('layers.') else 40
        found.append((at, at + len(data), layer))
    return found

def kind_of(page):
    """As in `pages.hpp`."""
    most = (1 << 64) - 1
    number = page // 5 + 1
    number = (number ^ number >> 31) * 0x9e3779b97f4a7c15 & most
    number = (number ^ number >> 29) * 0xbf58476d1ce4e5b9 & most
    return (number >> 32) % 100 < 44

def laid(tensors, pages):
    """The kinds of the pages that only one layer has, for each layer."""
    whose = collections.defaultdict(set)
    for start, end, layer in tensors:
        for at in range(start // PAGE, -(-end // PAGE)): whose[at].add(layer)
    kinds = collections.defaultdict(set)
    for at, layers in whose.items():
        if len(layers) == 1 and None not in layers: kinds[min(layers)].add(kind_of(pages[at]))
    return dict(kinds)

def main():
    stand_ins, program = map(os.path.abspath, sys.argv[1:3])
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 97
    haste = 'HASTE' in os.environ
    folder = tempfile.mkdtemp(prefix='sorted-')
    weights = f'{folder}/rank0.ds41'
    tensors = pack(weights, 260_000_000)
    big = f'{folder}/big.ds41'
    pack(big, 2_300_000_000)
    with open(f'{folder}/meminfo', 'w') as file: file.write('MemTotal: 9 kB\nMemFree: 0 kB\nMemAvailable: 0 kB\n')
    # Room for 1,300 pages beside the 3 GiB and the 1 GiB that stay free.
    room = 3072 + 1024 + 1300 * 2 + 200

    def run(out, path=weights, **settings):
        env = {'PATH': os.environ['PATH'], 'LD_LIBRARY_PATH': stand_ins, 'LD_PRELOAD': f'{stand_ins}/libmemory.so',
               'TRACE_MEMINFO': f'{folder}/meminfo', 'TRACE_ROOM': str(room), 'TRACE_COPIED': str(1 << 40),
               'TRACE_CLOCK': '1', 'TRACE_OUT': out, 'TRACE_PAGES_OUT': f'{out}.pages', **settings}
        done = subprocess.run([program, path], capture_output=True, text=True, timeout=300, env=env)
        said = done.stdout.strip().split('\n')
        first = next(iter(LINE.findall(done.stderr)), '')
        if done.returncode == 0 and said[-1] == 'PASS' and 'on the GPU are those of the file' in said[-2]:
            how = PLAIN if first.startswith('memory pages are not sorted by kind: ') else SORTED
        elif (done.returncode == 1 and said[-1] == 'FAIL' and said[-2].startswith('sorted: ')
              and 'WRONG' not in done.stdout):
            how = STOPPED
        else:
            end = done.stdout[-600:], done.stderr[-600:]
            raise AssertionError(f'{settings}: status {done.returncode}: {end}')
        with open(f'{out}.pages') as file: counts, *ranges = file.read().splitlines()
        os.remove(f'{out}.pages')
        pieces, least = counts.split()
        if int(least) < 3072: raise AssertionError(f'{settings}: only {least} MiB were free: {how}: {first}')
        if how == PLAIN and (pieces, ranges) != ('0', []):
            raise AssertionError(f'{settings}: {pieces} pieces of memory and {len(ranges)} ranges are left')
        if how == SORTED:
            places = [int(page) for page in ranges[0].split()]
            if len(ranges) != 1 or f'for {pieces} handles' not in first or f'{2 * len(places)} MiB' not in first:
                raise AssertionError(f'{settings}: {pieces} pieces and {len(places)} pages: {first}')
            kinds = laid(tensors, places) if path == weights and 'TRACE_PAGES' not in settings else {}
            if any(len(its) > 1 for its in kinds.values()):
                raise AssertionError(f'{settings}: a layer has pages of both kinds: {kinds}')
        return how, said[-2] if how == STOPPED else first, done.stderr

    how, said, log = run(f'{folder}/all')
    print(f'nothing fails: {how}: {said}')
    assert how == SORTED and 'random pages of one part read together at' in log, log
    assert ', 0 have both' in said and ' 0 MiB of exp' not in said and 'for 0 MiB of them' in said, said
    assert '0 unclear' in said, said
    calls = {name: int(count) for name, count in (line.split() for line in open(f'{folder}/all.calls'))}
    assert STOP | GO_ON <= calls.keys(), calls
    # The calls of the sorting are those that come before the weights, and those of `log_speed` after them.
    tries = []
    for name, count in calls.items():
        some = {*range(1, 6), *range(count - 4, count + 1), *range(1, count + 1, step)} if step else {1, count}
        tries += [(name, at, count) for at in sorted(some) if 1 <= at <= count]
    hows, wrong = collections.defaultdict(collections.Counter), 0
    def one(which):
        name, at, _ = which
        out = f'{folder}/{name}.{at}'
        try: result = run(out, TRACE_FAIL=f'{name}:{at}')
        except (AssertionError, subprocess.TimeoutExpired) as error: result = None, str(error), ''
        trace = open(out).read() if os.path.exists(out) else ''
        for path in (out, f'{out}.calls', f'{out}.pages'):
            if os.path.exists(path): os.remove(path)
        return which, result, 'FAILED ' in trace
    with ThreadPoolExecutor(int(os.environ.get('JOBS', 3))) as pool:
        for (name, at, count), (how, said, log), has_failed in pool.map(one, tries):
            if wrong and haste: break
            if how is None or not has_failed:
                wrong += 1
                print(f'BAD {name}:{at} of {count}: {said}')
                continue
            if name in STOP and how != STOPPED or name in GO_ON and how == STOPPED:
                wrong += 1
                print(f'BAD {name}:{at} of {count}: {how}: {said}')
            hows[name][how, re.sub(r'\d+(\.\d+)?', 'N', said) if how != SORTED else ''] += 1
        pool.shutdown(cancel_futures=True)
    if wrong and haste: sys.exit(1)
    for name, all in sorted(hows.items()):
        for (how, said), count in all.items(): print(f'{name}, {count} of {calls[name]}: {how}{said and ": "}{said}')
    # Other memory. TRACE_LATE says how often one has to look until what went back is there. The big pack needs that.
    for settings, wanted, text in [
            ({'TRACE_PAGES': 'one'}, SORTED, ''), ({'TRACE_PAGES': 'none'}, PLAIN, ''),
            ({'TRACE_ROOM': '4500'}, PLAIN, 'too few pages'), ({'TRACE_ROOM': '3300'}, STOPPED, 'do not fit'),
            ({'TRACE_OTHERS': '1500'}, PLAIN, 'not enough free memory'),
            ({'path': big, 'TRACE_ROOM': '3300'}, STOPPED, 'do not fit'), ({'path': big}, SORTED, ''),
            ({'path': big, 'TRACE_PAGES': 'none', 'TRACE_LATE': '40'}, PLAIN, ''),
            ({'path': big, 'TRACE_PAGES': 'none', 'TRACE_LATE': '400'}, STOPPED, 'do not fit')]:
        how, said, _ = run(f'{folder}/other', **settings)
        good = how == wanted and text in said
        wrong += not good
        print(f'{"ok " if good else "BAD"} {settings}: {how}: {said}')
    print(f'{len(tries)} failures tried, {wrong} not handled')
    sys.exit(wrong != 0)

if __name__ == '__main__':
    sys.stdout.reconfigure(line_buffering=True)
    main()
