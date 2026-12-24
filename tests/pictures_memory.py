#!/usr/bin/env python3
"""pictures_memory.py PROGRAM [MIB]: how much memory `pictures` takes for the images that need the most.

Each of them stays within all limits, and is as long as a file may be. With MIB, the program may not have more address
space than that, as when the launcher starts it.
"""
import os
import resource
import struct
import subprocess
import sys
import zlib

MOST = 18 << 20


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png(width, height, packed, color=0, depth=8, interlaced=0):
    """With as much text as the file may have."""
    header = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlaced)
    start = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    rest = chunk(b"IDAT", packed) + chunk(b"IEND", b"")
    return start + chunk(b"tEXt", os.urandom(MOST - len(start) - len(rest) - 12)) + rest


def segment(marker, data):
    return bytes([255, marker]) + struct.pack(">H", len(data) + 2) + data


def jpeg(width, height, parts, progressive):
    """Each block has its first coefficient only, and that is 0. Comments fill the file."""
    out = b"\xff\xd8" + segment(0xDB, bytes([0]) + bytes([1] * 64))
    ids = range(1, parts + 1)
    frame = struct.pack(">BHHB", 8, height, width, parts) + b"".join(bytes([one, 0x11, 0]) for one in ids)
    out += segment(0xC2 if progressive else 0xC0, frame)
    one_code = bytes([1] + [0] * 15 + [0])
    out += segment(0xC4, b"\x00" + one_code) + segment(0xC4, b"\x10" + one_code)
    scan = bytes([parts]) + b"".join(bytes([one, 0]) for one in ids) + bytes([0, 0 if progressive else 63, 0])
    # A bit for the first coefficient, and one more for the end of the block.
    bits = ((width + 7) // 8) * ((height + 7) // 8) * parts * (1 if progressive else 2)
    last = bytes([(1 << (8 - bits % 8)) - 1]) if bits % 8 else b""
    end = segment(0xDA, scan) + bytes(bits // 8) + last + b"\xff\xd9"
    comment = segment(0xFE, bytes(65000))
    return out + comment * ((MOST - len(out) - len(end)) // len(comment)) + end


def request(width, height, rows, columns, raw):
    assert len(raw) <= MOST, len(raw)
    padded = raw + bytes(-len(raw) % 4)
    return struct.pack("<7I", 1, 5 + len(padded) // 4, width, height, rows, columns, len(raw)) + padded


def run(program, limit, asked):
    """What the program says to each request, and the most memory that it had."""
    limits = (lambda: resource.setrlimit(resource.RLIMIT_AS, (limit << 20, limit << 20))) if limit else None
    child = subprocess.Popen([program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=limits)
    answers = []
    for one in asked:
        child.stdin.write(one)
        child.stdin.flush()
        kind, count = struct.unpack("<2I", child.stdout.read(8))
        words = child.stdout.read(4 * count)
        answers.append("read" if kind == 0 else f"refused for reason {struct.unpack('<I', words)[0]}")
    child.stdin.close()
    _, status, used = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    assert child.returncode == 0, child.returncode
    return answers, used.ru_maxrss / 1024


def main():
    program, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
    side = 5656
    zeros = lambda width_in_bytes, height: zlib.compress(bytes((width_in_bytes + 1) * height))
    images = {
        "a gray PNG with far too much data": (440, 430, 31, 31, png(440, 430, zlib.compress(bytes(193_000_000), 9))),
        "a color PNG of 21 million pixels": (4600, 4600, 128, 128, png(4600, 4600, zeros(4600 * 3, 4600), 2)),
        "a PNG of 13 million pixels of 16 bits": (3600, 3600, 128, 128, png(3600, 3600, zeros(3600 * 6, 3600), 2, 16)),
        "an interlaced PNG of 28 million pixels":
            (5300, 5300, 128, 128, png(5300, 5300, zlib.compress(bytes(5300 * 5302)), 0, 8, 1)),
        "a color JPEG of 32 million pixels": (side, side, 128, 128, jpeg(side, side, 3, False)),
        "a progressive color JPEG of 16 million pixels": (4000, 4000, 128, 128, jpeg(4000, 4000, 3, True)),
        "a progressive gray JPEG of 32 million pixels": (side, side, 128, 128, jpeg(side, side, 1, True)),
        "a long color JPEG": (16384, 1953, 44, 370, jpeg(16384, 1953, 3, False)),
    }
    asked = [request(*one) for one in images.values()]
    most = 0
    for name, one in zip(images, asked):
        answers, used = run(program, limit, [one])
        print(f"{used:6.1f} MiB: {name}, {answers[0]}")
        most = max(most, used)
    _, used = run(program, limit, asked * 2)
    print(f"{used:6.1f} MiB: all of them twice, one after another")
    print(f"at most {max(most, used):.1f} MiB")


main()
