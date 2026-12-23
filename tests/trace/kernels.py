"""Lists the kernels that a trace launches, the most frequent first: kernels.py TRACE KERNELS_DIR DS41 OUT_DIR

A launch inside a graph counts each time that the graph runs, and not when it is captured. Writes `default_kernels.txt`,
and `default_variants.txt` with the template arguments, blocks and shared memory of each.
"""
import collections, glob, os, re, sys

trace, crates, ds41, out = sys.argv[1:]
state, sources = {}, {}
for path in sorted(glob.glob(crates + '/*/kernels.txt')):
    for line in open(path):
        if line.strip() and not line.startswith('#'):
            _, name, what = line.split(None, 2)
            state.setdefault(name, (os.path.basename(os.path.dirname(path)), what.split()[0]))
for path in sorted(glob.glob(ds41 + '/include/*') + glob.glob(ds41 + '/src/runtime/*')):
    if os.path.isfile(path): sources[os.path.relpath(path, ds41)] = open(path, errors='replace').read()

def home(name):
    """Where a kernel is that no list has."""
    for path, text in sources.items():
        for m in re.finditer(rf'\b{name}\s*\(', text):
            before = text[max(0, m.start() - 300):m.start()]
            if '__global__' in before and not re.search(r'[;}]', before[before.rindex('__global__'):]): return path
    return '?'

groups = [('start', r'load|start|warm'), ('prefill', r'prefill_.*|resume|image|sample'),
          ('one', r'decode_1(_again)?|(verify|draft)_1(_deep)?(_again)?|fork'),
          ('many', r'decode_.*|draft_.*|verify_.*'), ('state', r'checkpoint.*|restore|stop')]
counts, variants = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
phase = ''
for line in open(trace):
    if line.startswith('== '): phase = line[3:].strip(); continue
    m = re.match(r'(?:> )?launch (.*?) grid \S+ block (\S+)(?: shared (\d+))?', line)
    if not m: continue
    name, _, arguments = m[1].partition('<')
    arguments = re.sub(r'(\d)u\b', r'\1', re.sub(r'\([^()]*\)', '', arguments[:-1]))
    counts[name][next(g for g, pattern in groups if re.fullmatch(pattern, phase))] += 1
    shared = f' shared {m[3]}' if m[3] else ''
    variants[name][f'<{arguments}> block {m[2]}{shared}'] += 1

order = sorted(counts, key=lambda n: (-sum(counts[n].values()), n))
with open(out + '/default_kernels.txt', 'w') as f:
    f.write('''\
# The kernels that ds41-fast launches with the settings of `scripts/cluster_4x_start.sh`, as `run.sh` recorded them
# on rank 0. Written by kernels.py. Columns: launches in all, then those while starting, in prefills, in passes and
# drafts for one slot, and in those for several; the crate below `kernels/` and the kernel's state in its list, or `-`
# and the file of ds41-fast if no list has it; the name. `never` in a list is wrong for the kernels that are here.
# The phases are in `original.cu`. They are a sample of widths and lengths, so only the order of size says something.
# The kernels of the ring are missing, since the hooks that launch them are stand-ins here (see `kernels/ring`).
#   all  start prefill   one  many crate       state  kernel
''')
    for name in order:
        c = counts[name]
        crate, what = state.get(name, ('-', '-'))
        where = f'  ({home(name)})' if crate == '-' else ''
        f.write(f'{sum(c.values()):7}{c["start"]:7}{c["prefill"]:8}{c["one"]:6}{c["many"]:6} ')
        f.write(f'{crate:<11} {what:<6} {name}{where}\n')
with open(out + '/default_variants.txt', 'w') as f:
    f.write('# Template arguments, blocks and shared memory of the launches in default_kernels.txt, with their '
            'count.\n')
    for name in order:
        for text, n in variants[name].most_common():
            f.write(f'{n:7} {name}{text}\n')
wrong = [n for n in order if state.get(n, ('', ''))[1] == 'never']
print(f'{len(order)} kernels, {sum(map(len, variants.values()))} variants. No list has {len(set(order) - set(state))}. '
      f'Launched, but `never` in a list: {len(wrong)}. In a list as todo, but not launched here: '
      f'{sum(w == "todo" and n not in counts for n, (_, w) in state.items())}.')
