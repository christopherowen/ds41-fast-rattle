#!/usr/bin/env python3
"""pieces.py DS41 FOLDER NAME...: takes pieces of the original's request loop out of its sources, for tests that run them.

A piece is known by how many lines it has and by their checksum, wherever it is in its file. If one of its lines changes,
nothing is found, and somebody has to read what is new. All were read at d29e908, and v0.18.0 has the same ones. Two of
them changed in v0.19.0, and the new ones do the same: `donor` has another comment, and `prefix` counts the right drafts in
`cold_shield::walk`. That can cut rows, but only with two Sparks.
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
    'donor': ('src/engine/12_step_tp4.cuh', 9,
        '88f759f95c8a893e98eeaf9e902d80ac7d7415e1eece087f0e31d2d82da5d6b2',
        9, 'fd996a316a7acead5620c9402e812c63b12d44329a91ebe342c17a522e0e2a12'),
    'advance': ('src/engine/12_step_tp4.cuh', 24,
        '2955fc6e49aa9df8be4629707caa7acac2aabfdbf6324c67295b4dd26d0747bd'),
    'prefix': ('src/engine/12_step_tp4.cuh', 23,
        '519f8e24d0c008180c801b2379d688e7350636c1f703dbaac6e56bef11b511b6',
        20, 'bbdc5e811c8dff675288aa841618770261128ab9e2004ca875158d4265b5c251'),
    'guard': ('src/engine/12_step_tp4.cuh', 2,
        '47c74aa0e3340074d776f2aee39b0a203031ae6c1b190368df10952035a396ee'),
    'loop': ('src/engine/12_step_tp4.cuh', 61,
        '305a6d06c4b2d91d583f314a8d51a0c48cdcd577c03d1465d9c0595ce0011ee7'),
}

ds41, folder = map(pathlib.Path, sys.argv[1:3])
for name in sys.argv[3:]:
    file, *versions = PIECES[name]
    lines = (ds41 / file).read_text().splitlines(keepends=True)
    found = [piece for count, checksum in zip(versions[::2], versions[1::2])
             for piece in (''.join(lines[at:at + count]) for at in range(len(lines) - count + 1))
             if hashlib.sha256(piece.encode()).hexdigest() == checksum]
    if len(found) != 1:
        sys.exit(f'{file} has the piece `{name}` {len(found)} times. It has to be read again.')
    (folder / f'{name}.inc').write_text(found[0])
