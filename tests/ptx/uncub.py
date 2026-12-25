#!/usr/bin/env python3
"""Takes the machine code out of a program: uncub.py PROGRAM OUT writes the cubin of each crate to OUT, for `nvdisasm`."""
import os, re, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tools'))
from ptxas import CUBIN, crates


def cubins(program, out):
    """Writes the cubins of a program into a folder, and returns their paths."""
    os.makedirs(out, exist_ok=True); paths = []
    with open(program, 'rb') as file: data = file.read()
    for name, parts in crates(data):
        for kind, image in parts:
            if kind != CUBIN: continue
            paths.append(f'{out}/{re.sub(r"[^A-Za-z0-9_]", "_", name)}.cubin')
            with open(paths[-1], 'wb') as file: file.write(image)
    if not paths: sys.exit(f'{program} holds no machine code. Was it built with CUDA_OXIDE_EMBED=cubin?')
    return paths


if __name__ == '__main__': print(*cubins(*sys.argv[1:]), sep='\n')
