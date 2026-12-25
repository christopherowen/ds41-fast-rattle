#!/usr/bin/env python3
"""Which kernels can ds41-fast launch? Follows references from the C functions of its library and its static initialisers through
its object files, without CUDA's registration, which refers to every kernel. A kernel with no way to it is never launched.

    launched.py ENTRIES engine.o runtime.o

ENTRIES has the names of the kernels as PTX has them (`grep -ohE '\\.entry \\S+' *.ptx | cut -d' ' -f2`). tests/trace/host_only.sh makes the
objects. Prints `ENTRY live|dead < what refers to it < what refers to that ...`. WITHOUT has patterns of functions to leave out:
those that only set attributes make a kernel live that nothing launches. kernels/launched.txt has the result."""
import sys, re, subprocess, bisect, collections, struct
import os
# What is in an unnamed namespace has two numbers in its name that depend on the folder and the options.
def same(name): return re.sub(r'(_GLOBAL__N__)[0-9a-f]{8}(_\d+_\w+?_cu_)[0-9a-f]{8}', r'\g<1>00000000\g<2>00000000', name)
CUT = re.compile('|'.join(['cudaRegister|EntityRegister|__sti____|__nv_cuda'] + os.environ.get('WITHOUT', '').split()))
edges = collections.defaultdict(set); roots = set(); objs = []
for number, path in enumerate(sys.argv[2:]):
    raw = open(path, 'rb').read(); shoff, = struct.unpack_from('<Q', raw, 40); shent, shnum, shstr = struct.unpack_from('<HHH', raw, 58)
    heads = [struct.unpack_from('<IIQQQQIIQQ', raw, shoff + i * shent) for i in range(shnum or struct.unpack_from('<Q', raw, shoff + 32)[0])]
    if shstr == 0xffff: shstr = heads[0][6]
    def text(at, base): return same(raw[base + at:raw.index(b'\0', base + at)].decode())
    names = [text(h[0], heads[shstr][4]) for h in heads]; symtab = next(i for i, h in enumerate(heads) if h[1] == 2); h = heads[symtab]; strings = heads[h[6]][4]
    wide = next((x for x in heads if x[1] == 18), None); syms = []; table = collections.defaultdict(list)
    for i in range(h[5] // 24):
        n, info, _, sec, at, size = struct.unpack_from('<IBBHQQ', raw, h[4] + i * 24)
        if sec == 0xffff: sec = struct.unpack_from('<I', raw, wide[4] + 4 * i)[0]
        elif sec >= 0xff00: sec = 0
        kind, bind, name = info & 15, info >> 4, text(n, strings); key = name if bind else f'{number}:{sec}:{at}:{name}'
        syms.append((kind, sec, at, key))
        if kind in (0, 1, 2) and sec and name and not name.startswith('.L'): table[sec].append((at, size, key))
        if kind == 2 and bind and sec and name.startswith('ds41_') and 'engine.o' in path: roots.add(key)
    for t in table.values(): t.sort()
    # The compiler gives some functions two names.
    for sec, t in table.items():
        for (at, _, x), (also, _, y) in zip(t, t[1:]):
            if at == also: edges[x].add(y); edges[y].add(x)
    def owner(sec, at):
        t = table.get(sec, []); i = bisect.bisect_right(t, (at, 1 << 62, '')) - 1
        for k in range(i, max(-1, i - 64), -1):
            if t[k][0] <= at < t[k][0] + max(t[k][1], 1): return t[k][2]
        return f'{number}:{sec}:0:section {names[sec]}'
    open_at = collections.defaultdict(list)
    for i, h in enumerate(heads):
        if h[1] != 4: continue
        sec = h[7]; n = names[sec]
        if n.startswith(('.eh_frame', '.debug', '.gcc_except', '.note')): continue
        for k in range(h[5] // 24):
            at, info, add = struct.unpack_from('<QQq', raw, h[4] + k * 24); open_at[sec].append(at); kind, s, base, key = syms[info >> 32]
            if kind == 3: key = owner(s, base + add + (4 if info & 0xffffffff in (2, 4, 9, 41, 42) and names[s].startswith('.text') else 0)) if s else None
            if not key: continue
            if n.startswith(('.init_array', '.ctors')):
                if not CUT.search(key): roots.add(key)
            else: edges[owner(sec, at)].add(key)
    # References inside a section, which the assembler settles without a relocation. An instruction with one has no target yet:
    # objdump shows the next instruction, which is the start of another function if a call is the last thing in one.
    for t in open_at.values(): t.sort()
    code = iter([i for i, h in enumerate(heads) if h[2] & 4 and h[1] == 1 and h[5]]); sec = None; waiting = None
    def settle(end):
        if not waiting: return
        t = open_at.get(sec, []); i = bisect.bisect_left(t, waiting[0])
        if i < len(t) and t[i] < end: return
        a, b = owner(sec, waiting[0]), owner(sec, waiting[1])
        if a != b: edges[a].add(b)
    for l in subprocess.run(['objdump', '-d', '--no-show-raw-insn', path], capture_output=True, text=True, check=True).stdout.splitlines():
        if l.startswith('Disassembly of section '):
            settle(1 << 62); waiting = None; sec = next(code)
            if names[sec] != same(l[23:-1]): sys.exit(f'{names[sec]} is not {l}')
            continue
        m = re.match(r'\s*([0-9a-f]+):\s', l)
        if not m: continue
        at = int(m[1], 16); settle(at); m = re.match(r'\s*[0-9a-f]+:.*?(?:# |\s)([0-9a-f]+) <', l); waiting = (at, int(m[1], 16)) if m else None
    settle(1 << 62)
def plain(k): return k.split(':', 3)[3] if re.match(r'\d+:\d+:\d+:', k) else k
back = {r: None for r in roots}; todo = collections.deque(roots)
while todo:
    a = todo.popleft()
    for b in edges.get(a, ()):
        if b not in back and not CUT.search(plain(b)): back[b] = a; todo.append(b)
print(f'{len(roots)} roots, {len(back)} reached, {len(edges)} refer to something', file=sys.stderr); 
# A host function that launches a kernel has the kernel's name, with an L before the last part if it is static, or __device_stub_
# before it and more after it. The compiler may have put either into the other.
live, stubs = {}, []
for k in back:
    n = plain(k); live.setdefault(n, k)
    for m in re.finditer(r'L(?=[0-9])', n): live.setdefault(n[:m.start()] + n[m.end():], k)
    if '__device_stub__' in n and not n.startswith(('_ZZ', '_ZGV')): stubs.append((n.split('__device_stub_', 1)[1], k))
stubs.sort()
for e in map(same, open(sys.argv[1]).read().split()):
    i = bisect.bisect_left(stubs, (e, '')); k = live.get(e) or (stubs[i][1] if i < len(stubs) and stubs[i][0].startswith(e) else None); way = []; state = 'live' if k else 'dead'
    while k and back[k] and len(way) < 6: k = back[k]; way.append(plain(k))
    print(e, state, *('< ' + w for w in way))
