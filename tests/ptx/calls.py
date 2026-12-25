#!/usr/bin/env python3
"""calls.py [--local] [PTX...]: fails if a kernel calls a function, and kernels/calls.txt doesn't say why.

A closure that the compiler leaves as a function gets what it uses through local memory, which is much slower than
registers: `project_twice_narrow` took seven times as long as the kernel that it ports. No other test here shows that,
for the bytes are the same. Without PTX, it takes that of all crates in $RUST. With --local it also prints which kernels
keep something in local memory without a call. That may be right, for an array whose place is only known on the GPU.

Each line of the list is a crate, a kernel, and the reason. A line that no kernel needs any more is an error too.
"""
import os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
LIST = os.path.join(ROOT, 'kernels', 'calls.txt')


def kernels(text):
    """What each kernel calls, itself or through others, and how many bytes of local memory all these keep."""
    text, bodies = re.sub(r'//[^\n]*', '', text), {}
    for it in re.finditer(r'^[^\n]*\.(entry|func)\b', text, re.M):
        begin, end = text.find('\n{', it.start()), text.find(';', it.start())
        if begin < 0 or 0 <= end < begin: continue  # only declared here
        head = re.sub(r'\.func\s*\([^)]*\)', '.func ', text[it.start():begin])
        bodies[re.search(r'\.(?:entry|func)\s+([\w$]+)', head)[1]] = it[1], text[begin:text.find('\n}', begin)]
    for name, (kind, _) in bodies.items():
        if kind != 'entry': continue
        reached, todo = [], [name]
        while todo:
            one = todo.pop()
            if one in reached: continue
            reached.append(one); body = bodies[one][1]
            todo += [word for word in re.findall(r'[\w$]+', body) if word in bodies and bodies[word][0] == 'func']
        local = sum(int(size) for one in reached for size in re.findall(r'\.local [^;]*\[(\d+)\];', bodies[one][1]))
        yield re.sub(r'^.*cuda_oxide_kernel_\w{8}_', '', name), len(reached) - 1, local


def main():
    paths = [it for it in sys.argv[1:] if it != '--local']
    if not paths:
        each = [f'{os.environ["RUST"]}/{it}/ds41_{it}.ptx' for it in sorted(os.listdir(os.environ['RUST']))]
        paths = [it for it in each if os.path.exists(it)]
    why, seen, count, wrong = {}, set(), 0, 0
    for line in open(LIST):
        if line.strip() and line[0] != '#':
            crate, kernel, reason = line.split(None, 2); why[crate, kernel] = reason.strip()
    for path in paths:
        crate = re.sub(r'^ds41_|\.ptx$', '', os.path.basename(path)); seen.add(crate)
        for kernel, calls, local in kernels(open(path).read()):
            count += 1; reason = why.pop((crate, kernel), None)
            if calls and not reason:
                wrong += 1; print(f'{crate} {kernel}: it calls {calls} functions, and has {local} bytes of local memory')
            elif reason and not calls:
                wrong += 1; print(f'{crate} {kernel}: it calls nothing, so its line in kernels/calls.txt has to go')
            elif local and '--local' in sys.argv: print(f'{crate} {kernel}: {local} bytes of local memory')
    for crate, kernel in why:
        if crate in seen: wrong += 1; print(f'{crate} {kernel}: kernels/calls.txt names it, but there is no such kernel')
    print(f'{"PASS" if count and not wrong else "FAIL"}: {count} kernels, {wrong} of them wrong')
    sys.exit(not count or bool(wrong))


if __name__ == '__main__': main()
