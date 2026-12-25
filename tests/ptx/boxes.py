#!/usr/bin/env python3
"""Whether the boxes of tensor maps go to addresses in shared memory that are right for them: boxes.py PROGRAM...

A box whose rows have 128 bytes lies shuffled by the bits of its address below 1024, and the kernel turns that back as if
its memory began at a multiple of 1024. Nothing reports an error if it doesn't, but the numbers are wrong. This reads the
machine code in finished programs, or in files that end in `.cubin`, so it shows what `ptxas` has made of the
kernels. It needs `nvdisasm` and no GPU. For each kernel with such copies (`UTMALDG`) it follows the registers along all
paths, as "c more than a multiple of m", and prints

- how many of its copies go to a multiple of 1024. The kernel is BAD if one goes to an address that surely isn't one. The
  others it can't follow: their addresses come from memory, or from a loop that it doesn't understand. That is no fault.
- where shared memory begins, if that is no multiple of 1024. Then the kernel is BAD too.

A program without any such copy fails, since ours have 16 kernels with them. SHIFT=128 takes shared memory as if it
began 128 bytes later, and has to find each kernel BAD: that tries this program itself. WHY=KERNEL shows where the
address of a copy gets lost."""
import collections, os, re, subprocess, sys, tempfile
from math import gcd
from uncub import cubins

NEED = 1024; SHIFT = int(os.environ.get('SHIFT', '0')); WHY = os.environ.get('WHY')
ANY = (1, 0); TOP = 1 << 32
NONE = {'ISETP', 'FSETP', 'DSETP', 'PLOP3', 'STG', 'STS', 'STL', 'ST', 'TMALDG', 'BRA', 'BRX', 'BSSY', 'BSYNC', 'BAR', 'WARPSYNC', 'LDGSTS', 'LDGDEPBAR', 'DEPBAR', 'CCTL', 'TMACCTL', 'EXIT', 'YIELD', 'MEMBAR', 'NOP'}


def fit(m, c): m = gcd(m, TOP) if m else 0; return (m, c % (m or TOP))
def join(a, b): return a if a == b else a | b if isinstance(a, frozenset) else fit(gcd(gcd(a[0], b[0]), abs(a[1] - b[1])), a[1])
def add(a, b): return fit(gcd(a[0], b[0]), a[1] + b[1])
def mul(a, b): return fit(gcd(gcd(a[0] * b[0], a[0] * b[1]), b[0] * a[1]), a[1] * b[1])


REG = re.compile(r'^(-?)(U?R)(\d+|Z)(?:\.\w+)*$'); LINE = re.compile(r'^\s*/\*([0-9a-f]+)\*/\s+(?:@(!?U?P\w+)\s+)?([A-Z][\w.]*)\s*([^;]*);')


def value(state, x):
    x = x.strip()
    if re.fullmatch(r'-?0x[0-9a-f]+|-?\d+', x): return fit(0, int(x, 0))
    hit = REG.match(x)
    if not hit: return ANY
    v = (0, 0) if hit[3] == 'Z' else state.get(hit[2] + hit[3], ANY); return mul(v, (0, -1)) if hit[1] else v


def step(state, op, its, starts):
    kind, *more = op.split('.'); base = kind.lstrip('U')
    if base == 'BSSY': state[its[0]] = frozenset(re.findall(r'\.L\w+', its[1])); return  # where the BSYNC of the same register goes on
    if base in ('BMOV', 'BREAK') and its and re.fullmatch(r'B\d+', its[0]): state.pop(its[0], None); return
    if base in ('CALL', 'RET'): return  # the edges go through what is called
    if base == 'STL':
        at = its[0]; state.pop(at, None); hit = re.fullmatch(r'\[R1(?:\+(0x[0-9a-f]+))?\]', at)
        if not hit: [state.pop(x) for x in list(state) if x[0] == '[']; return  # somewhere in local memory
        n = int(hit[1] or '0', 16); [state.pop(f'[R1+{hex(n + 4 * k)}]', None) for k in range(1, 4 if '128' in more else 2 if '64' in more else 1)]
        if '64' in more: state[at] = value(state, its[1])
        elif len(more) == 0: state[at] = value(state, its[1])
        return
    its = [x for x in its if not re.fullmatch(r'!?U?P(T|\d+)', x)]; to = REG.match(its[0]) if its else None
    if not to or base in NONE: return
    of = [x for x in its[1:] if not re.fullmatch(r'!?U?P(T|\d+)', x)]; v = [value(state, x) for x in of]; got = ANY; wide = 1
    if base == 'MOV' and v: got = v[0]
    elif base in ('IADD3', 'IADD', 'VIADD') and 'X' not in more and v: got = v[0]; [got := add(got, x) for x in v[1:]]
    elif base == 'IMAD' and 'X' not in more and 'HI' not in more and len(v) == 3:
        if 'WIDE' in more: wide = 2
        got = add(mul(v[0], v[1]), v[2])
    elif base == 'IMAD' and 'MOV' in more: got = v[-1]
    elif base == 'SHL' and v[1][0] == 0: got = mul(v[0], (0, 1 << v[1][1]))
    elif base == 'SHF' and 'L' in more and v[1][0] == 0: got = mul(v[0], (0, 1 << (v[1][1] & 31)))
    elif base == 'LEA' and 'HI' not in more and 'X' not in more and len(v) >= 3 and v[2][0] == 0:
        if v[2][1] == 0x18: v[1] = add(v[1], (0, SHIFT)); starts[v[1]] += 1  # the window of shared memory, and a place in it
        got = add(mul(v[0], (0, 1 << v[2][1])), v[1])
    elif base == 'SEL': got = join(v[0], v[1])
    elif kind == 'R2UR' and 'OR' not in more and v: got = v[0]
    elif base == 'LDL': got = state.get(its[1], ANY)
    if to[3] == 'Z': return
    if any('64' in x for x in more) or base == 'CS2R' or base[0] == 'D' or re.fullmatch(r'F\w+2', base): wide = 2
    if any('128' in x for x in more) or 'MMA' in base or re.fullmatch(r'F\w+4', base): wide = 4
    if base == 'LDSM': wide = 4 if more[-1] == '4' else 2 if more[-1] == '2' else 1
    n = int(to[3]); state[to[2] + str(n)] = got
    for k in range(1, wide): state[to[2] + str(n + k)] = ANY


def kernel(text):
    blocks, name = [['', [], []]], None  # label, instructions, where it goes
    for line in text.split('\n'):
        if hit := re.match(r'^\s*(\.L\w+|\$[\w$]+):', line): blocks.append([hit[1], [], []]); continue
        if not (hit := LINE.match(line)): continue
        _, guard, op, rest = hit.groups(); rest = re.sub(r'\(\*.*?\*\)', '', rest); its = [x.strip() for x in re.sub(r'\.reuse', '', rest).split(',')] if rest.strip() else []
        if op.startswith('BRX'): its = re.findall(r'\.L\w+', line)  # the note behind it names all targets
        blocks[-1][1].append((guard, op, its))
        if op.split('.')[0] in ('BRA', 'EXIT', 'BRX', 'JMP', 'RET', 'CALL', 'BREAK', 'SYNC', 'BSYNC'): blocks.append(['', [], []])
    if not any(op.startswith('UTMALDG') for _, ins, _ in blocks for _, op, _ in ins): return None
    back = [i + 1 for i, b in enumerate(blocks) if b[1] and b[1][-1][1].startswith('CALL')]
    named = {b[0]: i for i, b in enumerate(blocks) if b[0]}; syncs = set()
    for i, (_, ins, to) in enumerate(blocks):
        for _, op, its in ins:
            if 'BSSY' in op or 'BREAK' in op:
                syncs |= {named[x] for t in its for x in re.findall(r'\.L\w+', t) if x in named}
        last = ins[-1] if ins else None; kind = last[1].split('.')[0] if last else ''
        if kind == 'CALL' and not [x for t in last[2] for x in re.findall(r'\.L\w+|\$[\w$]+', t) if x in named]: raise SystemExit(f'a call to elsewhere: {last}')
        if kind == 'RET': to += back  # to behind each call, whichever it was
        if kind in ('BRA', 'JMP', 'BRX', 'CALL'): to += [named[x] for t in last[2] for x in re.findall(r'\.L\w+|\$[\w$]+', t) if x in named]
        free = last and (last[0] or any(re.fullmatch(r'!?U?P\d+', x) for x in last[2]))
        if i + 1 < len(blocks) and (kind not in ('BRA', 'JMP', 'EXIT', 'RET', 'BRX', 'CALL') or free): to.append(i + 1)
    came = {0: {}}; todo = collections.deque([0])
    while todo:
        i = todo.popleft(); state = dict(came[i]); run(blocks[i][1], state, collections.Counter(), None)
        last = blocks[i][1][-1] if blocks[i][1] else None; goes = list(blocks[i][2])
        if last and last[1].startswith('BSYNC'):
            at = state.get(last[2][0]); goes += [named[x] for x in at] if at else list(syncs); blocks[i][3:] = [goes]
        for n in goes:
            new = state if n not in came else {r: join(came[n][r], state[r]) for r in came[n] if r in state and join(came[n][r], state[r]) != ANY}
            if n not in came or new != came[n]: came[n] = dict(new); todo.append(n)
    if WHY: lost(blocks, came)
    starts, copies = collections.Counter(), []
    for i, state in came.items(): run(blocks[i][1], dict(state), starts, copies)
    dead = [i for i, b in enumerate(blocks) if i not in came and any(op.startswith('UTMALDG') for _, op, _ in b[1])]
    return starts, copies, dead


def lost(blocks, came):
    # For a copy to an unknown address: the registers from which it comes, back to where each was lost.
    seen = set()
    def back(i, upto, r, deep):
        for k in range(upto - 1, -1, -1):
            guard, op, its = blocks[i][1][k]; new = dict(state_at(i, k)); old = dict(new); run([blocks[i][1][k]], new, collections.Counter(), None)
            regs = [x for x in its if not re.fullmatch(r'!?U?P(T|\d+)', x)]
            if regs and REG.match(regs[0]) and (new.get(r) != old.get(r) or regs[0].split('.')[0] == r):
                print('  ' * deep, blocks[i][0], guard or '', op, ', '.join(its), '| has', [(x, value(old, x)) for x in regs[1:]])
                for x in regs[1:]:
                    if (h := REG.match(x)) and value(old, x) == ANY and (i, k, h[2] + h[3]) not in seen: seen.add((i, k, h[2] + h[3])); back(i, k, h[2] + h[3], deep + 1)
                return
        for j, b in enumerate(blocks):
            if i in b[-1] and j in came and (j, r) not in seen:
                seen.add((j, r)); out = dict(state_at(j, len(b[1])))
                if out.get(r, ANY) == ANY: print('  ' * deep, 'from', b[0] or j); back(j, len(b[1]), r, deep + 1)
    def state_at(i, k): state = dict(came[i]); run(blocks[i][1][:k], state, collections.Counter(), None); return state
    for i in came:
        for k, (_, op, its) in enumerate(blocks[i][1]):
            r = its[0].strip('[]') if its else ''
            if op.startswith('UTMALDG') and value(state_at(i, k), r) == ANY: print('copy to', r, 'in', blocks[i][0]); back(i, k, r, 1); return


def run(ins, state, starts, copies):
    for guard, op, its in ins:
        if op == 'R2UR.BROADCAST': guard = None  # in a loop that copies once for each value: the lane that is elected gives it to all
        if op.startswith('UTMALDG') and copies is not None: copies.append(value(state, its[0].strip('[]')))
        before = dict(state) if guard else None; step(state, op, its, starts)
        if guard:
            for r in list(state):
                if r not in before or join(before[r], state[r]) == ANY: del state[r]
                else: state[r] = join(before[r], state[r])


def look(path):
    """What is wrong with the kernels of a cubin, and how many copy boxes."""
    text = subprocess.run(['nvdisasm', '-c', path], capture_output=True, text=True, check=True).stdout; bad = n = 0
    for part in re.split(r'(?m)^\s*\.section\s+\.text\.', text)[1:]:
        name = re.match(r'[\w$]+', part)[0]
        if WHY and WHY != name: continue
        if not (got := kernel(part)): continue
        starts, copies, dead = got; n += 1; right = sum(m % NEED == 0 == c % NEED for m, c in copies)
        never = sorted({c % gcd(m, NEED) for m, c in copies if c % gcd(m, NEED)})  # whatever else isn't known
        wrong = [f'copies go to {", ".join(map(str, never))} more than a multiple'] if never else []
        begins = min((c for m, c in starts if not m), default=None)  # the lowest place that is known
        if begins is None: wrong.append('nothing says where shared memory begins')
        elif begins % NEED: wrong.append(f'shared memory begins at {begins}')
        if dead: wrong.append('it has copies that no path reaches')
        bad += bool(wrong)
        print(f'{"BAD" if wrong else "ok "} {os.path.basename(path)[:-6]} {name}: {len(copies)} copies, {right} followed to a multiple of {NEED}', *wrong, sep='; ', flush=True)
    return n, bad


def main(*paths):
    bad = 0
    for path in paths:
        with tempfile.TemporaryDirectory() as folder:
            n, wrong = map(sum, zip(*map(look, [path] if path.endswith('.cubin') else cubins(path, folder)), strict=True)); bad += bool(wrong or not n)
            print(f'{"FAIL" if wrong or not n else "PASS"} {path}: {n} kernels copy boxes, {wrong} of them BAD')
    return bool(bad or not paths)


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
