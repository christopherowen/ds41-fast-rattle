#!/usr/bin/env python3
"""Which kernels have the PTX that the whole of tests/ptx passed with, and which have to be tested again.

    RUST=kernels tests/ptx/tested.py [CRATE...]
    RUST=kernels tests/ptx/tested.py --write COMMIT CRATE [KERNEL...]

RUST is as for ptx.py. kernels/tested.txt has a checksum for each kernel. It covers its instructions, the shared memory that it
names, and the functions that it calls. Some names have a hash of the crate in them, which differs between the mover's build and
one of the crate alone, so names like that count as the same. So do the numbers of the functions in the names of labels. libNVVM
doesn't always give registers the same numbers, so here they are numbered in the order in which they come. With --write, the list
takes over the PTX that is there now, for a crate or some of its kernels. Do that only after their tests have passed with it, and
give the commit that they ran on.
"""
import hashlib, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
LIST = os.path.join(ROOT, 'kernels', 'tested.txt')
HEAD = '# Kernels whose tests in tests/ptx have passed, with a checksum of their PTX. Made by tests/ptx/tested.py, which says what it covers.\n'
CRATES = ['ring', 'core', 'streams', 'draft_body', 'draft_head', 'head', 'prefill', 'attention', 'moe']


def numbered(function):
    """The function with its registers numbered in the order in which they come. What is declared, as `%rd<20>`, stays as it is."""
    names = {kind: {} for kind in re.findall(r'^\s*\.reg\s+\S+\s+(%[A-Za-z_$]+)<', function, re.M)}
    def name(it):
        if it[1] not in names: return it[0]  # one of the processor's own, like %envreg3
        return it[1] + str(names[it[1]].setdefault(it[2], len(names[it[1]]) + 1))
    return re.sub(r'(%[A-Za-z_$]+)(\d+)\b', name, function)


def checksums(crate):
    text = open(os.path.join(os.environ['RUST'], crate, f'ds41_{crate}.ptx')).read()
    text = re.sub(r'//[^\n]*', '', re.sub(r'Cs[0-9A-Za-z]{1,12}_(?=[0-9])', 'Cs_', text))
    places = {}  # what is declared outside of all functions, by name. Some of it comes after the first of them.
    declared = re.compile(r'^\.(?!entry|func|visible \.func|weak \.func|extern \.func)(?:visible|weak|extern|global|shared|const)[^\n(]*;\n', re.M)
    lines, text = declared.findall(text), declared.sub('', text)
    parts = re.split(r'^(?=(?:\.visible |\.weak )?\.(?:entry|func) )', text, flags=re.M)
    for line in map(str.strip, lines):
        name = re.search(r'([\w$]+)(?:\[\d*\])?(?:\s*=.*)?;$', line)
        if name: places[name[1]] = line
    calls = {}
    for part in parts[1:]:
        found = re.match(r'(?:\.visible |\.weak )?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)', part)
        calls.setdefault(found[2], ['', found[1]]); calls[found[2]][0] += numbered(part)
    out = {}
    for name, (body, kind) in calls.items():
        if kind != 'entry': continue
        whole, done, todo = '', set(), [name]
        while todo:
            it = todo.pop(0)
            if it in done: continue
            done.add(it); whole += calls[it][0]
            for word in re.findall(r'[\w$]+', calls[it][0]):
                if word in calls and calls[word][1] == 'func' and word not in done: todo.append(word)
        for word in dict.fromkeys(re.findall(r'[\w$]+', whole)):
            if word in places: whole += places[word] + '\n'
        # Labels and the places of local variables have the function's number in the file, which changes when another kernel goes.
        whole = re.sub(r'(\$L__BB|__local_depot)\d+', r'\1', whole)
        numbers = {}
        whole = re.sub(r'(__(?:device_global|dynamic_smem|shared_mem)_)[0-9a-f]{16}(?:_[0-9a-f]{16})?',
                       lambda it: numbers.setdefault(it[0], f'{it[1]}{len(numbers)}'), whole)
        out[name] = hashlib.sha256(whole.encode()).hexdigest()[:16]
    return out


def read():
    if not os.path.exists(LIST): return {}
    rows = [line.split() for line in open(LIST) if line.strip() and line[0] != '#']
    return {(crate, name): (checksum, commit) for crate, name, checksum, commit in rows}


def main():
    names, known = sys.argv[1:], read()
    if names and names[0] == '--write':
        commit, crate, only = names[1], names[2], names[3:]; now = checksums(crate)
        assert all(name in now for name in only), 'no such kernel'
        if not only: known = {key: it for key, it in known.items() if key[0] != crate}
        known.update({(crate, name): (now[name], commit) for name in only or now})
        rows = sorted(known.items(), key=lambda it: (CRATES.index(it[0][0]), it[0][1]))
        open(LIST, 'w').write(HEAD + ''.join(f'{crate} {name} {a} {b}\n' for (crate, name), (a, b) in rows))
        return print(f'{crate}: {len(only or now)} kernels are in the list')
    bad = 0
    for crate in names or CRATES:
        now = checksums(crate); old = {name: it[0] for (its, name), it in known.items() if its == crate}
        other = sorted(name for name in now if now[name] != old.get(name)); gone = sorted(set(old) - set(now)); bad += len(other) + len(gone)
        print(f'{crate}: {len(now)} kernels, {len(now) - len(other)} with the PTX that was tested' + (f'. To test: {", ".join(other)}' if other else '')
              + (f'. In the list only: {", ".join(gone)}' if gone else ''))
    sys.exit(bad > 0)


main()
