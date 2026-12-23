#!/usr/bin/env python3
"""pictures_slow.py PROGRAM [FOLDER]: how long `pictures` takes for the images that keep it busy the longest.

Each of them stays within all limits. With FOLDER, the images are also written there.
"""
import pathlib
import resource
import struct
import subprocess
import sys
import time
import zlib

MOST = 18 << 20


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png(width, height, packed, color=0, depth=8, interlaced=0):
    header = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlaced)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", packed) + chunk(b"IEND", b"")


def empty_blocks(kind):
    """As many blocks without a byte as there is room for, and then a pixel."""
    if kind == "fixed":
        bits = "0" + "10" + "0000000"
    else:
        # One code of one bit for lengths, and two symbols: the end of the block, and a distance.
        order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1]
        lengths = {18: 1, 1: 1}
        codes = {1: "0", 18: "1"}
        bits = "0" + "01" + "00000" + "00000" + format(len(order) - 4, "04b")[::-1]
        bits += "".join(format(lengths.get(symbol, 0), "03b")[::-1] for symbol in order)
        zeros = lambda count: codes[18] + format(count - 11, "07b")[::-1]
        bits += zeros(138) + zeros(118) + codes[1] + codes[1] + "0"
    whole = bits * 8
    part = bytes(int(whole[at : at + 8][::-1], 2) for at in range(0, len(whole), 8))
    blocks = part * ((MOST - 200) // len(part))
    return b"\x78\x01" + blocks + zlib.compress(b"\0\7", 0)[2:]


def segment(marker, data):
    return bytes([255, marker]) + struct.pack(">H", len(data) + 2) + data


def many_scans(width, height, filled):
    """A gray progressive JPEG of 500 scans. Each scan passes all blocks once."""
    out = b"\xff\xd8" + segment(0xDB, bytes([0]) + bytes([1] * 64))
    out += segment(0xC2, struct.pack(">BHHBBBB", 8, height, width, 1, 1, 0x11, 0))
    blocks = ((width + 7) // 8) * ((height + 7) // 8)
    counts = lambda *found: bytes([found.count(length) for length in range(1, 17)])
    out += segment(0xC4, bytes([0x00]) + counts(1, 2) + bytes([0, 1]))
    # A run of 16384 blocks with nothing in them, one block without anything, and a coefficient of one bit.
    out += segment(0xC4, bytes([0x10]) + counts(1, 2, 3) + bytes([0x01, 0xE0, 0x00]))
    out += segment(0xDA, bytes([1, 1, 0x00, 0, 0, 0])) + b"\0" * ((blocks + 7) // 8)
    scans = 1
    for place in range(1, 64):
        for low in range(7, -1, -1):
            if scans == 500:
                break
            high = 0 if low == 7 else low + 1
            if filled and high == 0 and place <= 4:
                # Each block gets a coefficient, and each later scan another bit of it.
                body = stuffed("01" * blocks)
            elif filled and place <= 4:
                body = stuffed(runs(blocks, 1))
            else:
                body = stuffed(runs(blocks, 0))
            out += segment(0xDA, bytes([1, 1, 0x00, place, place, high << 4 | low])) + body
            scans += 1
    return out + b"\xff\xd9"


def runs(blocks, more):
    """Runs that skip all blocks. With `more`, there is a bit for each of them."""
    out = []
    while blocks >= 16384:
        size = min(blocks, 32767)
        out.append("10" + format(size - 16384, "014b") + "0" * (size * more))
        blocks -= size
    out.append(("110" + "0" * more) * blocks)
    return "".join(out)


def bits_to_bytes(bits):
    bits += "1" * (-len(bits) % 8)
    return int("1" + bits, 2).to_bytes(len(bits) // 8 + 1, "big")[1:]


def stuffed(bits):
    return bits_to_bytes(bits).replace(b"\xff", b"\xff\0")


def tables():
    """Nothing but tables of codes, one after another."""
    counts = [0] * 16
    counts[8] = 1
    table = bytes([0x10]) + bytes(counts) + bytes([0x21])
    many = segment(0xC4, table * 3600)
    return b"\xff\xd8" + many * (MOST // len(many) - 1) + segment(0xC0, struct.pack(">BHHBBBB", 8, 8, 8, 1, 1, 0x11, 0))


def main():
    side = 5656
    rows = lambda filter, bytes_in_row, height: zlib.compress((bytes([filter]) + bytes([1] * bytes_in_row)) * height)
    images = {
        "a PNG of 32 million pixels, each filtered": (side, side, png(side, side, rows(4, side * 3, side), 2)),
        # A larger one needs more memory than an image may have.
        "an interlaced PNG of 28 million pixels":
            (5300, 5300, png(5300, 5300, zlib.compress(bytes(5300 * 5302)), 0, 8, 1)),
        "a PNG of 15 million empty blocks": (1, 1, png(1, 1, empty_blocks("fixed"))),
        "a PNG of empty blocks with codes": (1, 1, png(1, 1, empty_blocks("own"))),
        "a JPEG of 500 empty scans": (side, side, many_scans(side, side, False)),
        "a JPEG of 500 scans, some with bits": (side, side, many_scans(side, side, True)),
        "a JPEG of nothing but tables": (8, 8, tables()),
    }
    for number, (name, (width, height, raw)) in enumerate(images.items()):
        if len(sys.argv) > 2:
            (pathlib.Path(sys.argv[2]) / f"slow-{number}").write_bytes(raw)
        assert len(raw) <= MOST, (name, len(raw))
        padded = raw + bytes(-len(raw) % 4)
        request = struct.pack("<7I", 1, 5 + len(padded) // 4, width, height, 39, 39, len(raw)) + padded
        start = time.time()
        done = subprocess.run([sys.argv[1]], input=request, stdout=subprocess.PIPE, check=True).stdout
        kind, count, first = struct.unpack("<3I", done[:12])
        answer = "read" if kind == 0 else f"refused for reason {first}"
        print(f"{time.time() - start:6.2f} s, {len(raw):9} bytes: {name}, {answer}")
    print(f"at most {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024} MiB")


main()
