#!/usr/bin/env python3
"""crates.py PROGRAM: the crates of a program, for its file claim/PROGRAM.crates. Each stands before all that it uses."""

import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def uses(folder):
    text = open(os.path.join(HERE, folder, 'BUILD.bazel')).read()
    return [one for one in re.findall(r'"//([a-z0-9_/]+)(?::[a-z0-9_]+)?"', text) if one not in (folder, 'visibility')]


def add(folder, found, path=()):
    assert folder not in path, f'{folder} uses itself'
    for one in uses(folder): add(one, found, (*path, folder))
    if folder not in found: found.append(folder)


program, found = sys.argv[1].rstrip('/'), []
add(program, found)
claim = os.path.join(program, 'claim')
for folder in reversed(found): print(os.path.basename(folder), os.path.relpath(folder, claim))
print('std library/std\ncore library/core')
