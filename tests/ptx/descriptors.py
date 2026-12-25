#!/usr/bin/env python3
"""Whether each access to memory reads a descriptor that its kernel has written: descriptors.py PROGRAM...

An access to global memory names a pair of uniform registers with its descriptor, `desc[UR4]`. A copy to shared memory with a hint for
the cache may also have `[R13+UR10], desc[UR11]`. Then UR10 is a part of the address and UR11 the upper half of the descriptor, whose lower
half is zero. There is one register in the instruction, UR10, and nvdisasm prints the other. `ptxas` 13.0.88 put UR0 there where it had
filled UR6 and UR7. The GPU stops at such a copy, and nothing else here would notice, since the other tests run the PTX.

This reads the machine code in finished programs, or in files that end in `.cubin`, and needs `nvdisasm` and no GPU. A kernel is BAD if one
of its accesses names an odd register alone, or a register that nothing before it in the code has written. PLANT=1 puts UR0 into each copy
with a hint and a uniform address, as that `ptxas` did, and has to find those kernels BAD."""
import os, re, subprocess, sys, tempfile
from uncub import cubins

PLANT = bool(os.environ.get('PLANT'))
LINE = re.compile(r'^\s*/\*([0-9a-f]+)\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)\s*([^;]*);')
WIDE = re.compile(r'\.(64|WIDE|128)\b')


def written(name, operands):
    """The uniform registers that an instruction writes."""
    first = operands.split(',')[0].strip(); hit = re.match(r'UR(\d+)\b', first)
    if not hit or name.startswith(('ST', 'LDG', 'BR')): return ()
    n = int(hit[1]); size = 4 if '.128' in name else 2 if WIDE.search(name) or re.match(r'S2UR\.64|LDCU\.64|UIMAD\.WIDE|UMOV\.64|UIADD3\.64', name) else 1
    return range(n, n + size)


def kernels(text):
    name = None
    for line in text.splitlines():
        if hit := re.match(r'\.text\.([\w$]+):', line): name = hit[1]; have = set(); yield name, None, None, have
        elif name and (hit := LINE.match(line)): yield name, hit[2], hit[3], have; have.update(written(hit[2], hit[3]))


def check(path):
    text = subprocess.run(['nvdisasm', '-c', path], capture_output=True, text=True, check=True).stdout
    if PLANT: text = re.sub(r'(LDGSTS\S* \[R\w+)\+UR\d+([^\]]*\]), desc\[UR\d+\]', r'\1+UR0\2, desc[UR1]', text)
    bad, seen, paired = {}, 0, 0
    for name, what, operands, have in kernels(text):
        for hit in re.finditer(r'desc\[UR(\d+)\]', operands or ''):
            n = int(hit[1]); seen += 1; pair = re.search(r'\[R\w+\+UR(\d+)[^\]]*\], desc', operands) if what.startswith('LDGSTS') else None
            if n % 2: paired += pair is not None; right = pair and int(pair[1]) == n - 1; need = {n - 1, n}
            else: right = True; need = {n, n + 1}
            if not right or not need <= have: bad.setdefault(name, f'{what} {operands.strip()}')
    return bad, seen, paired


def main():
    failed = False
    for program in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as out:
            count = all_seen = all_paired = 0
            for path in [program] if program.endswith('.cubin') else cubins(program, out):
                bad, seen, paired = check(path); all_seen += seen; all_paired += paired; count += len(bad)
                for name, why in bad.items(): print(f'BAD {os.path.basename(path)[:-6]} {name}: {why}')
            wrong = count > 0 or not all_seen; failed |= wrong
            print(f'{"FAIL" if wrong else "PASS"} {program}: {all_seen} descriptors, {all_paired} of them beside a part of an address, {count} kernels BAD')
    sys.exit(failed)


if __name__ == '__main__': main()
