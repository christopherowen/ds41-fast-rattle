#!/usr/bin/env python3
"""Answers what `tests/cards_run` answers, for `four.py` on a computer for which that isn't built. It stands in for the
package `cards`, but nothing about it is proved. `cards.py CARDS_RUN` asks both, and stops if their answers differ."""
import struct, subprocess, sys

NONE = 0xffffffff
COUNTS, KINDS = {'connect': 4, 'start': 0, 'ended': 0}, {'connect': 34, 'start': 35}

def words(data): return list(struct.unpack(f'<{len(data) // 4}I', data))
def packed(*all): return struct.pack(f'<{len(all)}I', *all)
def listed(all): return packed(len(all), *all)

class Meeting:
    def __init__(self, cpu, cables):
        self.cpu, self.phase, self.messages = cpu, 'open', 0
        self.counts, self.kinds = {'open': 207 if cables else 105, **COUNTS}, {'open': 36 if cables else 33, **KINDS}

    def tell(self, answer):
        count = self.counts[self.phase]
        if self.phase != 'ended' and len(answer) == 2 + count and answer[:2] == [self.kinds[self.phase], count]:
            return [1, *answer[2:]]
        return [2] + [0] * count

    def hear(self, all):
        phase, self.phase = self.phase, 'ended'
        count = self.counts[phase]
        told = [all[(1 + count) * rank:][:1 + count] for rank in range(4)]
        troubles = [(rank, 0) for rank in range(4) if told[rank][:1] != [1]]
        parts = [one[1:] for one in told]
        if not troubles and phase == 'open': troubles = misfits(parts)
        if troubles or phase == 'ended': return packed(3, len(troubles), *(word for one in troubles for word in one))
        if phase == 'open':
            self.phase = 'connect'
            return packed(1) + listed([34, 4 * count, *(word for one in parts for word in one)])
        if phase == 'connect':
            self.phase = 'start'
            self.messages = int(all_yes(parts))
            return packed(1) + listed([35, 2, self.messages, self.cpu])
        return packed(2, self.messages)

def all_yes(parts): return all(parts[rank][other] == 1 for rank in range(4) for other in range(4) if other != rank)

def misfits(parts):
    meets = lambda one, other: any(parts[one][at:at + 4] == parts[other][at:at + 4] for at in (13, 17))
    return [(rank, 1) for rank in range(4) if parts[rank][0] != rank] \
        + [(rank, 2) for rank in range(1, 4) if parts[rank][1:11] != parts[0][1:11]] \
        + [(rank, 3) for rank in range(1, 4) if any(meets(rank, other) for other in range(rank))]

def rails(body):
    index, one, two = struct.unpack_from('<3I', body)
    names = body[12:12 + one], body[12 + one:12 + one + two]
    is_mark = lambda byte: byte in b'-._' or byte < 128 and chr(byte).isalnum()
    fits = lambda name: 0 < len(name) < 64 and all(map(is_mark, name))
    if names[0] == names[1] or not all(map(fits, names)): return packed(0)
    text = [word for name in names for word in [len(name), *words(name + b'\0' * (-len(name) % 4))]]
    return listed([33, 1 + len(text), index % 256, *text])

def cables(path):
    if not 0 < len(path) < 4096 or 0 in path: return packed(0)
    text = [len(path), *words(path + b'\0' * (-len(path) % 4))]
    return listed([36, len(text), *text])

def front(data):
    if len(data) < 8: return packed(1, 8)
    size = 8 + 4 * words(data[4:8])[0]
    if size > 8 + 4 * 262144: return packed(0)
    if len(data) < size: return packed(1, size)
    return packed(2, size) + listed(words(data[:size]))

def answer(kind, body):
    global meeting
    if kind == 0: return rails(body)
    if kind == 1: return front(body)
    if kind == 2:
        cpu, by_cable = words(body)
        meeting = Meeting(cpu, by_cable == 1)
        return b''
    if kind == 5: return cables(body)
    return listed(meeting.tell(words(body))) if kind == 3 else meeting.hear(words(body))

meeting, stream = Meeting(NONE, False), sys.stdin.buffer
both = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE) if sys.argv[1:] else None
while len(head := stream.read(8)) == 8:
    kind, count = struct.unpack('<2I', head)
    body = stream.read(count)
    said = answer(kind, body)
    if both:
        both.stdin.write(head + body)
        both.stdin.flush()
        other = both.stdout.read(len(said))
        if other != said: sys.exit(f'question {kind} with {body.hex()}: {said.hex()} here, {other.hex()} there')
    sys.stdout.buffer.write(said)
    sys.stdout.buffer.flush()
if both:
    both.stdin.close()
    if both.stdout.read(): sys.exit('it said more than this')
