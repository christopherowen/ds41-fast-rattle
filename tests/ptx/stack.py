#!/usr/bin/env python3
"""stack.py [PTX...]: the kernels that keep something in local memory, by what `ptxas -v` says of them. Without PTX, it takes that of all
crates in $RUST. Local memory is much slower than registers, and no other test shows that a kernel uses it, for the bytes are the same.
"Spills" are registers that didn't fit, which ds41-fast's kernels hardly ever have. "Arrays" is what else is there, such as an array whose
place is only known on the GPU. The bytes are counted in the code and not in what runs, so a kernel with more of them can still be the faster one.
Needs the ptxas of the toolkit that builds the engine, and takes one or two minutes for each large crate."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor


def kernels(path):
    """For each kernel: the bytes of its stack, those of the registers that it stores and loads again, and how many registers it has."""
    with tempfile.TemporaryDirectory() as room:
        done = subprocess.run(['ptxas', '-v', '-O3', '-arch=sm_121a', path, '-o', f'{room}/out.cubin'], capture_output=True, text=True)
    if done.returncode: sys.exit(f'{path}: {done.stderr[-1000:]}')
    out, name = {}, None
    for line in (done.stdout + done.stderr).splitlines():
        if it := re.search(r'Compiling entry function \'(\S+)\'', line): name = it[1]
        elif re.search(r'Function properties for', line) and name not in line: name = None  # a function that a kernel calls
        elif name and (it := re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', line)): out[name] = [int(n) for n in it.groups()]
        elif name in out and (it := re.search(r'Used (\d+) registers', line)): out[name].append(int(it[1]))
    return out


def main():
    paths = sys.argv[1:] or [it for c in sorted(os.listdir(os.environ['RUST'])) if os.path.exists(it := f'{os.environ["RUST"]}/{c}/ds41_{c}.ptx')]
    with ThreadPoolExecutor(int(os.environ.get('JOBS', '4'))) as pool: each = list(pool.map(kernels, paths))
    for path, found in zip(paths, each):
        some = {k: v for k, v in found.items() if v[0]}
        print(f'{os.path.basename(path)}: {len(some)} of {len(found)} kernels have a stack')
        for name, (stack, stored, loaded, *registers) in sorted(some.items(), key=lambda it: (-it[1][2], -it[1][0])):
            print(f'  {name}: {stack} bytes, spills of {stored} stored and {loaded} loaded, arrays of {max(stack - stored, 0)}, {registers[0] if registers else "?"} registers')


if __name__ == '__main__': main()
