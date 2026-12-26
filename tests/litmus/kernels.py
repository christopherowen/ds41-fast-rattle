#!/usr/bin/env python3
"""kernels.py PTX... [--write]: which instructions of each kernel order or share memory, compared with kernels.txt.

Takes the PTX of all crates, `kernels/*/ds41_*.ptx`.

A kernel hands data over with these instructions and no others. If one gets a new kind, this fails. Then look for its
pattern in README.md, add a test if there is none, and write the list again with --write. How often a kernel has an
instruction isn't in the list.
"""
import pathlib
import re
import sys

# Barriers, fences and atomics, any access that isn't plain, and what lanes of a warp tell each other.
ORDERS = re.compile(r"(?:bar|barrier|membar|fence|atom|red|vote|shfl|redux|match|mbarrier|cp\.async|griddepcontrol)\b[\w.:]*"
                    r"|(?:ld|st)\.(?:\w+\.)*?(?:volatile|relaxed|acquire|release|sc|mmio|nc|cg|ca|cs|lu|cv|wb|wt)\b[\w.:]*")

write = "--write" in sys.argv[1:]
paths = sorted(pathlib.Path(p) for p in sys.argv[1:] if p != "--write")
lines = []
for path in paths:
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(), flags=re.S)
    crate, before = path.stem.removeprefix("ds41_"), len(lines)
    # A function that isn't a kernel has a line of its own, for whichever kernel calls it.
    for what, name, body in re.findall(r"\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*\([^)]*\)[^{;]*\{(.*?)^\}", text, re.M | re.S):
        # Inline assembly has several instructions on a line, in braces.
        steps = (re.sub(r"^\s*(?:@!?%\w+\s+)?", "", step) for step in re.split(r"[;{}\n]", body))
        name = re.sub(r"Cs[0-9A-Za-z]{1,12}_(?=[0-9])", "Cs_", name)  # without the hash of the build, as in tested.py
        found = {re.sub(r"(\.v\d+)?\.[bsuf]\d+$", "", match[0]) for step in steps if (match := ORDERS.match(step))}
        lines.append(f"{crate}{' function' * (what == 'func')} {name}: {' '.join(sorted(found)) or 'none'}\n")
    heads = re.findall(r"^\s*(?:\.\w+\s+)?\.(?:entry|func)\b[^{;]*([{;])", text, re.M)  # one that ends with `;` only says that it comes later
    if len(lines) - before != heads.count("{") or len(lines) == before:
        sys.exit(f"{path}: not all kernels were read")

known = pathlib.Path(__file__).with_name("kernels.txt")
if write:
    known.write_text("".join(sorted(lines)))
old = set(known.read_text().splitlines(True))
for line in sorted(old ^ set(lines), key=lambda line: line.split(":")[0]):
    print("now   " if line in lines else "before", line, end="")
print(f"{len(lines)} kernels and functions, {'as listed' if old == set(lines) else 'NOT as listed'}")
sys.exit(old != set(lines))
