"""Whether each address that the mover gives to a kernel is a multiple of what the kernel reads or writes there at once.

`starts.py ARGS.json RECORDING...`: `widths.py` has made the first, and `tests/trace` the others. An allocation starts at a
multiple of 256 or more, and a recording says at which byte of it an argument starts. Fails if one doesn't fit, and says
which arguments of the kernels that were launched hold addresses of their own, since their targets are in no recording.
"""
import collections, json, math, re, sys
# These ask whether both ends are aligned, and copy in smaller steps if not (`kernels/ring/src/{send,link}.rs`). `ring.py` runs them with such starts.
ASK = {('send_bytes_256', 6), ('send_bytes_512', 6), ('stage_bytes', 0)}
widest = json.load(open(sys.argv[1]))
starts = collections.defaultdict(lambda: [0, 0, '']); launched = collections.Counter(); tables = collections.Counter()
for path in sys.argv[2:]:
    for line in open(path, errors='replace'):
        hit = re.search(r'\blaunch (\S+) grid .*?\((.*)\)', line)
        if not hit: continue
        name, args = hit.group(1), hit.group(2).split(', '); launched[name] += 1
        if name in widest and widest[name]['arguments'] != len(args): sys.exit(f'{name} has {widest[name]["arguments"]} arguments, and {len(args)} in {path}')
        for at, arg in enumerate(args):
            start = re.match(r'[A-Za-z_][^\s+]*(?:\+(\d+))?$', arg)
            if start:
                its = starts[name, at]; by = int(start.group(1) or 0); step = math.gcd(its[0], by)
                if step != its[0] or not its[1]: its[0], its[2] = step, arg
                its[1] += 1
unknown = sorted(name for name in launched if name not in widest); wrong = 0
for (name, at), (step, count, arg) in sorted(starts.items()):
    width = widest.get(name, {}).get(f'argument {at}', 0)
    if width and step % width: asks = (name, at) in ASK; wrong += not asks; print(('It asks first. ' if asks else '') + f'{name}, argument {at}: takes {width} bytes at once, and starts at a multiple of {math.gcd(step, 256)} only, such as {arg}')
for name in launched:
    for how, width in widest.get(name, {}).items():
        if how.startswith('through') and width > 1: tables[name, how, width] += 1
inside = sum(1 for step, _, _ in starts.values() if step % 256)
print(f'{inside} arguments start inside of an allocation at places that are no multiples of 256')
print(f'{len(launched)} kernels in {sum(launched.values())} launches, {len(starts)} arguments with addresses, {wrong} that start at the wrong place')
if unknown: print('without PTX:', *unknown)
print('Addresses in memory, whose targets nobody has looked at:', '; '.join(f'{n} {h} {w}' for n, h, w in sorted(tables)))
sys.exit(wrong > 0 or bool(unknown))
