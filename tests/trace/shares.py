#!/usr/bin/env python3
"""Whether the rows that four movers have put together are those that ds41-fast's kernels would have: shares.py FOLDER

FOLDER is what `SHARES=FOLDER four.py ... prompt COUNT` leaves. For each launch of the kernels that share rows out among the
ranks and put them together again, the kernel of ds41-fast runs with the same number of blocks on the same numbers, and
has to leave the same everywhere, also where it writes nothing. What `unpack_best` found has to be what ds41-fast's
kernel packs on each of the four ranks. CPP has ds41-fast's PTX, as for `tests/ptx`."""
import collections, os, sys
import numpy as np
sys.path.insert(0, f'{os.path.dirname(os.path.abspath(__file__))}/../ptx')
import ptx

# The bytes of an element of each slice, how many of them the kernel reads, the kernel of ds41-fast, and what comes
# after its buffers: from the lengths of ours and the numbers that ours gets.
KERNELS = {
    'pack_best': ([16, 4, 16], 2, 'rt_cyclic4_pack_idx_topk_kernel', lambda n: [n[1]]),
    'unpack_best': ([16, 16, 4], 1, 'rt_cyclic4_unpack_idx_topk_kernel', lambda n, offset, stride: [offset, n[2], stride]),
    'unpack_rows': ([16, 16], 1, 'rt_cyclic4_unpack_bf16_rows_kernel',
                    lambda n, offset, stride, width: [offset, n[1] // width, stride, 8 * width]),
    'unpack_word_rows': ([4, 4], 1, 'rt_cyclic4_unpack_i32_rows_kernel',
                         lambda n, offset, stride, width: [offset, n[1] // width, stride, width]),
}

def launches(path):
    with open(path, 'rb') as file:
        while line := file.readline().decode().split():
            name, blocks, *numbers = line[0], *map(int, line[1:])
            sizes, reads, *_ = KERNELS[name]
            lengths, rest = numbers[:len(sizes)], numbers[len(sizes):]
            read = lambda i: np.frombuffer(file.read(lengths[i] * sizes[i]), np.uint8)
            before = [read(i) for i in range(len(sizes))]
            yield name, blocks, lengths, rest, before, before[:reads] + [read(i) for i in range(reads, len(sizes))]

def original(module, name, blocks, lengths, rest, before):
    _, _, kernel, numbers = KERNELS[name]
    buffers = {str(i): ptx.fresh(it) for i, it in enumerate(before)}
    module.run(kernel, blocks, 256, [*buffers, *numbers(lengths, *rest)], buffers)
    return list(buffers.values())

def main():
    paths = sorted(f'{os.environ["CPP"]}/{it}' for it in os.listdir(os.environ['CPP']) if it.endswith('.ptx'))
    names = {it[2] for it in KERNELS.values()}
    module = next(it for it in map(ptx.Module, paths) if all(any(n in found for found in it.names()) for n in names))
    ranks = [list(launches(f'{sys.argv[1]}/shares{rank}')) for rank in range(4)]
    shapes = [[(it[0], it[3]) for it in rank] for rank in ranks]
    bad, seen = int(any(it != shapes[0] for it in shapes)), collections.defaultdict(list)
    if bad: print('BAD  the ranks have launched other kernels')
    packed = None
    for launch in zip(*ranks):
        name = launch[0][0]
        after = [original(module, *it[:5]) for it in launch]
        for rank, (it, should) in enumerate(zip(launch, after)):
            for i, (mine, its) in enumerate(zip(it[5], should)):
                if not np.array_equal(mine, its):
                    size = KERNELS[name][0][i]
                    where = np.flatnonzero((mine != its).reshape(-1, size).any(1))
                    bad += 1
                    print(f'BAD  {name} on rank {rank}, {it[1]} blocks, {it[2]}: buffer {i} has {len(where)} of '
                          f'{len(its) // size} elements that ds41-fast has otherwise, from {where[0]} on')
        if name == 'pack_best': packed = [it[2] for it in after]
        if name == 'unpack_best':
            own = launch[0][3][1] * 129 * 16
            for rank, it in enumerate(launch):
                for of, rows in enumerate(packed):
                    if not np.array_equal(it[4][0][of * own:][:len(rows)], rows):
                        bad += 1
                        print(f'BAD  unpack_best on rank {rank} got other rows from rank {of} than it has packed')
        words = max(it[2][-2 if name == 'unpack_best' else -1] for it in launch)
        seen[name].append((words, launch[0][1]))
    for name, its in seen.items():
        words = 129 / 128 if name == 'unpack_best' else 1
        more = sum(n * words > 256 * blocks for n, blocks in its)
        print(f'{name}: {len(its)} launches on each rank, {more} of them with more words than threads, '
              f'at most {max(n for n, _ in its)} words with {max(b for _, b in its)} blocks')
    missing = sorted(set(KERNELS) - set(seen))
    if missing: print('not launched:', *missing)
    print(f'{bad} bad')
    sys.exit(bad != 0)

main()
