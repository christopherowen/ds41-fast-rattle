"""Shows whether ptxas fuses the sums and products of a kernel: fused.py FILE.ptx PART-OF-THE-KERNEL'S-NAME

Counts them in the PTX and in the machine code. A pair that ptxas may fuse has no rounding mode in the PTX. If it did fuse
some, the machine code has fewer FMUL and FADD, and more FFMA. Needs ptxas and nvdisasm of the toolkit that builds the engine."""
import collections, os, re, subprocess, sys, tempfile

text = open(sys.argv[1]).read()
parts = re.split(r'(?m)^(?=(?:\.visible |\.weak )?\.(?:entry|func)\b)', text)
found = [p for p in parts[1:] if '.entry' in p[:20] and sys.argv[2] in p.split('(', 1)[0]]
if not found: sys.exit(f'{sys.argv[1]} has no such kernel')
rest = [p for p in parts[1:] if '.func' in p[:20]]
target = re.search(r'(?m)^\.target\s+(\w+)', parts[0])[1]
print(subprocess.run(['ptxas', '--version'], capture_output=True, text=True, check=True).stdout.split('\n')[-3], target)
for kernel in found:
    ptx = collections.Counter(m[1] for m in re.finditer(r'(?m)^\s*(?:@!?%\w+\s+)?((?:mul|add|sub|fma|mad)(?:\.\w+)*\.f(?:32|64))\s', kernel))
    with tempfile.TemporaryDirectory() as at:
        one, cubin = os.path.join(at, 'one.ptx'), os.path.join(at, 'one.cubin')
        open(one, 'w').write(parts[0] + ''.join(rest) + kernel)
        subprocess.run(['ptxas', '-O3', '-arch', target, one, '-o', cubin], check=True)
        code = subprocess.run(['nvdisasm', '-c', cubin], capture_output=True, text=True, check=True).stdout
    machine = collections.Counter(re.findall(r'\s([FD](?:MUL|ADD|FMA))\b', code))
    print(re.search(r'\.entry\s+(\S+?)\(?\s', kernel)[1])
    print('  PTX:         ', ', '.join(f'{n} {k}' for k, n in sorted(ptx.items())))
    print('  machine code:', ', '.join(f'{n} {k}' for k, n in sorted(machine.items())))
