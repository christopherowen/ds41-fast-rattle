#!/usr/bin/env python3
"""pieces.py DS41 FOLDER NAME...: takes pieces of the original's request loop out of its sources, for tests that run them.

A piece is known by how many lines it has and by their checksum, wherever it is in its file. If one of its lines changes,
nothing is found, and somebody has to read what is new. All were read at d29e908 first, and those that changed since then in
v0.20.2: `donor` asks `fault`, a function that had been a part of it, and `prefix` and `loop` know a draft that ends the answer or
whose last row was cut, which takes experts on a disk. With four nodes they do the same as before.
"""
import hashlib
import pathlib
import sys

PIECES = {
    'output': ('include/ds41_tp4_runtime.hpp', 7,
        'e0e86aae208df37c21ed3d88359b8761fd3718342f7d111e4836007295a9ed6b'),
    'state': ('src/engine/01_request_state.cuh', 2,
        'd6167ef2781230fb128c9b0a0a9ee2f5c191e5e4405136e3ef3c887dd4e87954'),
    'check': ('src/engine/12_step_tp4.cuh', 22,
        '1c62add0f37fe24be149883be8dd728e0d62f07845fb86a66281464300702076'),
    'fault': ('src/engine/10_step_common.cuh', 3,
        '38022f02786852fc585321b0c7c245e8cf0d47546c4d6c9f0d71204b64209c94'),
    'donor': ('src/engine/12_step_tp4.cuh', 8,
        '74a559b47ca6b74cdf2129e3653e8c2a3c520f713e1e62d584b61bee7026ae61'),
    'advance': ('src/engine/12_step_tp4.cuh', 24,
        '2955fc6e49aa9df8be4629707caa7acac2aabfdbf6324c67295b4dd26d0747bd'),
    'prefix': ('src/engine/12_step_tp4.cuh', 21,
        'e3eaf7931e0c47d7d3dee645d05a2e4b90071ecf8ecf2fc69a15fecd0d22d6b9'),
    'guard': ('src/engine/12_step_tp4.cuh', 2,
        '47c74aa0e3340074d776f2aee39b0a203031ae6c1b190368df10952035a396ee'),
    'loop': ('src/engine/12_step_tp4.cuh', 61,
        '5d31b9eea770ebd1007787d60f0837056aebc26e76506208e25192582bbc7edd'),
}

ds41, folder = map(pathlib.Path, sys.argv[1:3])
for name in sys.argv[3:]:
    file, count, checksum = PIECES[name]
    lines = (ds41 / file).read_text().splitlines(keepends=True)
    found = [piece for piece in (''.join(lines[at:at + count]) for at in range(len(lines) - count + 1))
             if hashlib.sha256(piece.encode()).hexdigest() == checksum]
    if len(found) != 1:
        sys.exit(f'{file} has the piece `{name}` {len(found)} times. It has to be read again.')
    (folder / f'{name}.inc').write_text(found[0])
