#!/usr/bin/env python3
"""Starts one mover by itself, and lets it do all that needs no other rank. For the first time on a Spark.

    tests/try_one.py MOVER HASH TABLES PACK [RANK] [--cards ONE,TWO] [--gid INDEX]

HASH is `engram_hash_meta_1214.bin`, TABLES the folder with the Engram's tables of this rank, and PACK its weights. It
loads these, opens both network cards, gives memory to pages and takes it back, keeps and restores a checkpoint, and
reads rows of the Engram from the disk. A prompt isn't among it, since the ranks add up each layer's numbers.

Each line says what the mover answered, how long it took, and how much memory the system still had. The weights take
83 GB, so nothing else can use the GPU meanwhile. A pack made by `tests/trace/fake_pack.py` takes as much memory, but
only a few megabytes on the disk: then all goes as it should, but the numbers mean nothing."""

import argparse
import os
import struct
import subprocess
import sys
import threading
import time

LOAD, MAP, UNMAP, KEEP, RESTORE, FORGET, REPLAY, AHEAD, STOP, OPEN = 1, 2, 3, 10, 11, 12, 14, 16, 17, 33
FULL, FAILED = 2, 5
# As `launch/start.sh` has it for four slots and 1,048,576 tokens, with 64 tokens in a page.
ROWS, PAGES, SLAB = 8192, 16384, 2048
# The mover says at once that it is done, and reads then. Only what the system counts shows if it did.
ROWS_READ = 'read rows of the Engram'


def message(kind, *words): return struct.pack(f'<{len(words) + 2}I', kind, len(words), *words)


def text(string):
    data = string.encode()
    return len(data), *struct.unpack(f'<{(len(data) + 3) // 4}I', data + b'\0' * (-len(data) % 4))


def free():
    with open('/proc/meminfo') as file:
        return next(int(line.split()[1]) for line in file if line.startswith('MemAvailable')) / 1024 / 1024


def read_by(process):
    """How many bytes the process has had from the disk, not counting what was in memory already."""
    with open(f'/proc/{process.pid}/io') as file:
        return next(int(line.split()[1]) for line in file if line.startswith('read_bytes'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ['mover', 'hash', 'tables', 'pack']: parser.add_argument(name)
    parser.add_argument('rank', type=int, nargs='?', default=0)
    parser.add_argument('--cards', default='rocep1s0f0,roceP2p1s0f0')
    parser.add_argument('--gid', type=int, default=3)
    parser.add_argument('--most', type=float, default=900, metavar='SECONDS', help='then the mover is stopped (900)')
    given = parser.parse_args()
    paths = [os.path.abspath(path) for path in [given.hash, given.tables, given.pack]]
    one, two = given.cards.split(',')
    orders = [
        ('load the weights', message(LOAD, given.rank, ROWS, PAGES, SLAB, 0, *text(paths[2]))),
        ('open the cards', message(OPEN, given.gid, *text(one), *text(two))),
        ('memory for two slabs', message(MAP, 2, 0, 1)),
        ('a slot that starts at row 128', message(REPLAY, 0, 128, 256)),
        ('keep a checkpoint', message(KEEP, 0, 128, 1)),
        ('restore it', message(RESTORE, 0, 128, 1)),
        ('forget it', message(FORGET, 1, 1)),
        ('take a slab back', message(UNMAP, 1, 1)),
        ('give it memory again', message(MAP, 1, 1)),
        (ROWS_READ, message(AHEAD, 0, 125, 131, *range(1125, 1256))),
        ('stop', message(STOP)),
    ]
    print(f'kernel {os.uname().release}, pages of {os.sysconf("SC_PAGESIZE")} bytes, {free():.1f} GiB free', flush=True)
    mover = subprocess.Popen([given.mover, *paths[:2]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             env={'CUDA_LOG_FILE': 'stderr', **os.environ})
    limit = threading.Timer(given.most, mover.kill)
    limit.daemon = True
    limit.start()
    fine = True
    for name, order in orders:
        before = read_by(mover) if name == ROWS_READ else 0
        began = time.monotonic()
        try:
            mover.stdin.write(order)
            mover.stdin.flush()
        except BrokenPipeError:
            pass
        head = mover.stdout.read(8)
        kind, count = struct.unpack('<2I', head) if len(head) == 8 else (None, 0)
        words = mover.stdout.read(4 * count)
        said = 'done'
        if kind is None: said = 'NO ANSWER'
        elif kind == FULL: said = 'NO MEMORY'
        elif kind == FAILED:
            size, = struct.unpack_from('<I', words)
            said = 'FAILED: ' + words[4:4 + size].decode(errors='replace')
        if name == ROWS_READ and said == 'done':
            while read_by(mover) == before and time.monotonic() - began < 10: time.sleep(0.1)
            time.sleep(1)
            came = read_by(mover) - before
            said = f'done, {came / 1024:.0f} KiB' if came else 'NOTHING CAME FROM THE DISK'
        print(f'{name}: {said}, after {time.monotonic() - began:.1f} s, {free():.1f} GiB free', flush=True)
        if not said.startswith('done'):
            fine = False
            break
    mover.stdin.close()
    status = mover.wait()
    print('PASS' if fine and status == 0 else f'FAIL: the mover ended with status {status}')
    sys.exit(not (fine and status == 0))


if __name__ == '__main__': main()
