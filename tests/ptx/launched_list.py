#!/usr/bin/env python3
"""Makes kernels/launched.txt from what launched.py says: launched_list.py REACH WITHOUT PTX_FOLDER [ONLY_SET...]

REACH is its output, and WITHOUT the one with WITHOUT="kernel_attributesEv mxf4_attributesEv", so without the functions that only
set attributes. ONLY_SET names kernels whose attributes `init` sets by itself, and which nothing launches: leave out `init` as well, and
look in the source at what is gone then. PTX_FOLDER has what original.sh makes."""
import collections, re, subprocess, sys

reach, without, folder, *only_set = sys.argv[1:]
def same(name): return re.sub(r'(_GLOBAL__N__)[0-9a-f]{8}(_\d+_\w+?_cu_)[0-9a-f]{8}', r'\g<1>00000000\g<2>00000000', name)  # as in launched.py
def states(path): return {line.split()[0]: line.split()[1] for line in open(path)}
def entries(*files): return {same(name) for file in files for name in re.findall(r'\.entry (\w+)', open(f'{folder}/{file}.ptx').read())}

def plain(text):
    """The name without its namespaces, template arguments and parameters."""
    out = ''; depth = 0
    for c in re.sub(r'^void ', '', text.replace('(anonymous namespace)', '')):
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and not depth: break
        elif not depth: out += c
    return out.split('::')[-1].strip()

any_way, launched = states(reach), states(without); own = entries('engine', 'runtime'); count = collections.defaultdict(collections.Counter)
glp, vision = (entries(file) - own for file in ('glp', 'vision')); names = list(any_way)
for name, text in zip(names, subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True, check=True).stdout.splitlines()):
    kernel = plain(text); live = launched[name] == 'live' and kernel not in only_set
    count[kernel]['glp' if name in glp else 'vision' if name in vision else 'launched' if live else 'configured' if any_way[name] == 'live' else 'unused'] += 1
print("# The kernels in ds41-fast's PTX, and whether its library can launch them. Made by tests/ptx/launched.py and launched_list.py, checked by tests/ptx/lists.py.")
print('# KERNEL launched VARIANTS | configured VARIANTS (only its attributes are set) | unused (no way from the library\'s functions to a launch) | glp or vision (in a file of their own, not looked at)')
for kernel, kinds in sorted(count.items()):
    kind = next(k for k in ('launched', 'configured', 'glp', 'vision', 'unused') if kinds[k]); print(kernel, kind + (f' {kinds[kind]}' if kind in ('launched', 'configured') else ''))
