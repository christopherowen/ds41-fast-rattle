#!/usr/bin/env python3
"""original.py FRONT/src DIFF.rs: prints the parts of the original's server that a comparison names.

DIFF.rs names them in lines like `//! original main.rs: enum JsonVal, impl JsonVal, fn parse_json`. The original is
formatted by rustfmt, so an item begins at the start of a line and ends with the next line that begins with a bracket.
`Type::name` is one function of an `impl`, and comes in an `impl` of its own.
"""
import pathlib
import re
import sys

source, diff = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for file, names in re.findall(r"^//! original (\S+): (.*)$", diff.read_text(), re.M):
    lines = (source / file).read_text().split("\n")
    for name in names.split(", "):
        if "::" in name and " " not in name:
            owner, method = name.split("::")
            start = [at for at, line in enumerate(lines) if re.match(rf"    (pub(\(\w+\))? )?fn {re.escape(method)}\W", line)]
            if len(start) != 1:
                sys.exit(f"{file} has {name} {len(start)} times")
            end = lines.index("    }", start[0])
            print("\n".join([f"impl {owner} {{", *lines[start[0] : end + 1], "}"]) + "\n")
            continue
        start = [at for at, line in enumerate(lines) if re.match(rf"(pub(\(\w+\))? )?{re.escape(name)}(?!\w)", line)]
        if len(start) != 1:
            sys.exit(f"{file} has {name} {len(start)} times")
        end = start[0]
        if not lines[end].split(" // ")[0].endswith((";", "}")):
            end += 1
            while not lines[end].startswith(("}", "]", ")")) or lines[end].endswith("{"):
                end += 1
        first = start[0]
        while lines[first - 1].startswith("#["):
            first -= 1
        print("\n".join(lines[first : end + 1]) + "\n")
