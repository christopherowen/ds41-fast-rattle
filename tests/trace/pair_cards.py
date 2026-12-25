"""Run with python3 tests/trace/pair_cards.py PATH_TO_CARDS_RUN.

Ask the engine side of the handshake. Supply only mover replies and gathered
records. Compare all the words, including the two offers and the message vote.
"""
import struct
import subprocess
import sys


def pack(*words):
    return struct.pack(f'<{len(words)}I', *words)


def transcripts():
    requests, replies = bytearray(), bytearray()

    def ask(kind, body, expected):
        data = body if isinstance(body, bytes) else pack(*body)
        requests.extend(pack(kind, len(data)) + data)
        replies.extend(pack(*expected))

    def result(name, status=0):
        value = name, bytes(requests), bytes(replies), status
        requests.clear()
        replies.clear()
        return value

    def gather(rows):
        return [word for row in rows for word in (1, *row)]

    none = 0xffffffff
    # A switch offer starts with the rank and ten common size words.
    # Both rail addresses and the remaining data distinguish the ranks.
    offers = [[r, *range(1, 11), *(0x40000000 + 1000*r+i for i in range(11, 105))] for r in range(4)]
    for name, count, cpu, denied in [
        ('tp2', 2, 17, None), ('no01', 2, none, (0, 1)), ('no10', 2, none, (1, 0)),
        ('legacy', 4, none, None), ('tp4', 4, none, None),
        # Rank 0 can reach everybody, but the switch greeting also uses this pair.
        ('no12', 4, none, (1, 2)),
    ]:
        ask(2, [cpu, 0] if name == 'legacy' else [cpu, 0, count], [])
        for offer in offers[:count]:
            ask(3, [33, 105, *offer], [106, 1, *offer])
        total = 105 * count
        ask(4, gather(offers[:count]), [1, total+2, 34, total, *sum(offers[:count], [])])
        votes = [[int(i != j and (i, j) != denied) for j in range(count)] for i in range(count)]
        for row in votes:
            ask(3, [34, count, *row], [count+1, 1, *row])
        messages = int(denied is None)
        ask(4, gather(votes), [1, 4, 35, 2, messages, cpu])
        ask(3, [35, 0], [1, 1])
        ask(4, [1]*count, [2, messages])
        ask(3, [35, 0], [1, 2])
        ask(4, [1]*count, [3, 0])
        yield result(name)

    # The second mover did not answer. Keep the failure distinct from a bad offer.
    ask(2, [none, 0, 2], [])
    ask(3, [], [106, 2, *([0]*105)])
    ask(4, [1, *offers[0], 2, *([0]*105)], [3, 1, 1, 0])
    yield result('failed')

    # A bad offer must name the right rank and reason and leave the meeting over.
    for name, offset, reason in [('rank', 0, 1), ('size', 1, 2), ('first_rail', 13, 3), ('second_rail', 17, 3)]:
        one = offers[1].copy()
        length = 4 if reason == 3 else 1
        if reason == 2:
            one[offset] += 1
        else:
            one[offset:offset+length] = offers[0][offset:offset+length]
        ask(2, [none, 0, 2], [])
        ask(4, gather([offers[0], one]), [3, 1, 1, reason])
        ask(4, [1, 1], [3, 0])
        yield result(name)

    # Check that a bad count stops the adapter before it answers a second open.
    rails = pack(9, 6, 6) + b'mlx5_0mlx5_1'
    order = [9, 33, 7, 9, 6, 0x35786c6d, 0x305f, 6, 0x35786c6d, 0x315f]
    for count in (0, 1, 3, 5, none):
        ask(7, rails, order)
        ask(2, [none, 0, count], [])
        ask(7, rails, [])
        yield result(f'bad{count}', 1)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for case, data, expected, status in transcripts():
        run = subprocess.run([sys.argv[1]], input=data, stdout=subprocess.PIPE, timeout=30)
        if (run.stdout, run.returncode) != (expected, status):
            sys.exit(f'{case} failed with exit {run.returncode} and {len(run.stdout)} reply bytes')
        print(case, 'ok')
