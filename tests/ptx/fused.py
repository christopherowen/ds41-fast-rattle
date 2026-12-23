"""Shows whether ptxas fuses the sums and products of a kernel: fused.py FILE.ptx PART-OF-THE-KERNEL'S-NAME

Counts them in the PTX and in the machine code. A pair that ptxas may fuse has no rounding mode in the PTX. If it did fuse
some, the machine code has fewer FMUL and FADD, and more FFMA. Needs ptxas and nvdisasm of the toolkit that builds the engine.
`pairs.py` compares the kernels of a crate with those of ds41-fast in this way, one sum at a time."""
import collections, os, re, subprocess, sys, tempfile


def version(): return subprocess.run(['ptxas', '--version'], capture_output=True, text=True, check=True).stdout.split('\n')[-3]


def machine(ptx):
    """The sums and products in the machine code that ptxas makes of a file, as [(the line of the PTX that it is for, or 0, the instruction)]."""
    target = re.search(r'(?m)^\.target\s+(\w+)', ptx)[1]
    # cuda-oxide writes 8.8, though a kernel may have instructions of 9.2 in its `ptx_asm!`. ptxas and the driver refuse those.
    ptx = re.sub(r'(?m)^\.version\s+(?:[0-8]\.\d+|9\.[01])\b', '.version 9.2', ptx)
    with tempfile.TemporaryDirectory() as at:
        one, cubin = os.path.join(at, 'one.ptx'), os.path.join(at, 'one.cubin'); open(one, 'w').write(re.sub(r'(?m)^\s*\.(loc|file)\b.*', '', ptx))
        subprocess.run(['ptxas', '-O3', '-arch', target, '--generate-line-info', one, '-o', cubin], check=True)  # the code is the same without the lines
        code = subprocess.run(['nvdisasm', '-c', '-gp', cubin], capture_output=True, text=True, check=True).stdout
    out = []; line = 0
    for it in code.split('\n'):
        if '//##' in it: found = re.search(r'\bline (\d+)', it); line = int(found[1]) if found else 0
        elif found := re.search(r'\s(U?[FD](?:MUL|ADD|FMA)(?:32I?)?)\b', it): out.append((line, found[1]))
    return out


def main():
    text = open(sys.argv[1]).read()
    parts = re.split(r'(?m)^(?=(?:\.visible |\.weak )?\.(?:entry|func)\b)', text)
    found = [p for p in parts[1:] if '.entry' in p[:20] and sys.argv[2] in p.split('(', 1)[0]]
    if not found: sys.exit(f'{sys.argv[1]} has no such kernel')
    rest = [p for p in parts[1:] if '.func' in p[:20]]
    print(version(), re.search(r'(?m)^\.target\s+(\w+)', parts[0])[1])
    for kernel in found:
        ptx = collections.Counter(m[1] for m in re.finditer(r'(?m)^\s*(?:@!?%\w+\s+)?((?:mul|add|sub|fma|mad)(?:\.\w+)*\.f(?:32|64))\s', kernel))
        code = collections.Counter(op for _, op in machine(parts[0] + ''.join(rest) + kernel))
        print(re.search(r'\.entry\s+(\S+?)\(?\s', kernel)[1])
        print('  PTX:         ', ', '.join(f'{n} {k}' for k, n in sorted(ptx.items())))
        print('  machine code:', ', '.join(f'{n} {k}' for k, n in sorted(code.items())))


if __name__ == '__main__': main()
