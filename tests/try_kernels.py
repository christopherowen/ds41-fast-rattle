#!/usr/bin/env python3
"""Asks the GPU's driver if it takes all kernels of the mover, without any weights.

    tests/try_kernels.py MOVER [MOVER'S ARGUMENT...]

If there are no arguments, the mover gets this file and its folder instead of the Engram's tables. It refuses to start
if these aren't there, but reads them only after the pack.

The mover loads its kernels first, and then the pack. Here it is told to load a pack that doesn't exist. So the kernels
are fine if it complains about that file, and any other end is a failure. It takes seconds and little memory, but it uses
the GPU: nothing else may be measured there meanwhile."""

import os
import struct
import subprocess
import sys
import time

LOAD, MOST = 1, 120
PACK = '/there/is/no/such/pack.ds41'


def main():
    if len(sys.argv) < 2: sys.exit(__doc__)
    here = os.path.abspath(__file__)
    mover = sys.argv[1:] if len(sys.argv) > 2 else [sys.argv[1], here, os.path.dirname(here)]
    text = PACK.encode()
    # Rank 0, passes of up to 8192 rows, one page in slabs of one, no checksums, and the name of the pack.
    words = [0, 8192, 1, 1, 0, len(text), *struct.unpack(f'<{(len(text) + 3) // 4}I', text.ljust((len(text) + 3) // 4 * 4, b'\0'))]
    began = time.monotonic()
    try:
        # The driver only gives the mover a number. With this it says itself what it doesn't like.
        done = subprocess.run(mover, input=struct.pack(f'<{len(words) + 2}I', LOAD, len(words), *words),
                              capture_output=True, timeout=MOST, env={'CUDA_LOG_FILE': 'stderr', **os.environ})
    except subprocess.TimeoutExpired:
        sys.exit(f'FAIL: the mover says nothing in {MOST} seconds')
    said = done.stderr.decode(errors='replace').strip()
    took = f'{time.monotonic() - began:.1f} seconds'
    if done.returncode == 1 and PACK in said and 'kernels' not in said:
        print(f'PASS: the driver took all kernels, in {took}')
    else:
        sys.exit(f'FAIL after {took}, with status {done.returncode}: {said or "no message"}')


if __name__ == '__main__': main()
