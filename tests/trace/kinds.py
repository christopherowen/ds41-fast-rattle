"""Checks that `fake_pack.py` makes a pack as ds41-fast's converter would of the real checkpoint: kinds.py

What the mover does with made-up weights says nothing about the real ones if these have other names, types or shapes.
So `checkpoint_kinds.txt` has those of all tensors of the checkpoint, from the headers of its files, and none of their
numbers. A line stands for many tensors: `{0-39}` in a name for each number from 0 to 39.

Here each rank's part is cut out of them as `pack/pack_model_1214.py` of ds41-fast does it, and compared with the table
of a made-up pack. The converter itself gave the same names, types and shapes for all four ranks, with a checkpoint of
these headers and zeros.

    kinds.py                 makes a pack for each rank and checks it
    kinds.py PACK RANK       checks a pack that is there, also a real one
    kinds.py list < SHAPES   writes `checkpoint_kinds.txt` anew. A line of SHAPES has a tensor's name, its type, and its
                             shape as in 512x5120, with tabs between them
"""
import itertools, os, re, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = f'{HERE}/checkpoint_kinds.txt'
RANKS = 4
KINDS = ['F32', 'BF16', 'FP8', 'UE8', 'FP4', 'HYBRID']
# What a pack calls the types of the checkpoint. Two fp4 numbers are one I8 there.
CALLED = {'F32': 'F32', 'BF16': 'BF16', 'F8_E4M3': 'FP8', 'F8_E8M0': 'HYBRID', 'I8': 'FP4'}
BYTES = {'F32': 4, 'BF16': 2}
# The mover has no pictures yet, and nobody asks for the drafter's bias for them.
LEFT_OUT = re.compile(r'(vision|aligner)\.|image_|mtp\.\d+\.ffn\.gate\.bias_vl$')


def ranges(numbers):
    """0-3,7 for 0, 1, 2, 3 and 7."""
    parts = []
    for _, group in itertools.groupby(enumerate(sorted(numbers)), lambda pair: pair[1] - pair[0]):
        group = [number for _, number in group]
        parts.append(f'{group[0]}-{group[-1]}' if len(group) > 1 else str(group[0]))
    return ','.join(parts)


def lines(tensors):
    """The lines for these tensors, of which each is a name, a type and a shape."""
    kinds = {}
    for name, *rest in tensors:
        numbers = tuple(int(number) for number in re.findall(r'\d+', name))
        kinds.setdefault((re.sub(r'\d+', '{}', name), *rest), []).append(numbers)
    for (pattern, kind, shape), all_numbers in kinds.items():
        columns = [set(column) for column in zip(*all_numbers)]
        whole = 1
        for column in columns: whole *= len(column)
        assert whole == len(all_numbers) == len(set(all_numbers)), f'{pattern}: not all combinations of its numbers'
        texts = ['{' + ranges(column) + '}' if len(column) > 1 else str(*column) for column in columns]
        yield '\t'.join([pattern.format(*texts), kind, shape])


def expanded(name):
    """All names that a line stands for."""
    parts = re.split(r'\{([\d,-]+)\}', name)
    choices = []
    for at, part in enumerate(parts):
        if at % 2 == 0: choices.append([part]); continue
        ends = [[int(end) for end in one.split('-')] for one in part.split(',')]
        choices.append([str(number) for one in ends for number in range(one[0], one[-1] + 1)])
    return map(''.join, itertools.product(*choices))


def wanted():
    """The names, types and shapes of a rank's pack."""
    pack = {}
    for line in open(LIST):
        if line.startswith('#'): continue
        pattern, kind, shape = line.rstrip('\n').split('\t')
        for name in expanded(pattern):
            # The tables of the Engram stay on the disk.
            if '.engram.embed.' in name: continue
            sizes = [int(size) for size in shape.split('x')]
            # A rank has a quarter of the experts' inner numbers, and of the tokens' scores.
            if name == 'head.weight' or re.search(r'\.ffn\.(shared_)?experts\..*\bw[13]\.', name): sizes[0] //= RANKS
            elif re.search(r'\.ffn\.(shared_)?experts\..*\bw2\.', name): sizes[1] //= RANKS
            assert name not in pack, f'{name} is in the list twice'
            pack[name] = (CALLED[kind], tuple(sizes))
    return pack


def table(path, rank):
    """The same of a pack that is there. Its lengths have to fit the shapes."""
    found = {}
    with open(path, 'rb') as file:
        magic, _, its_rank, ranks, _, count, start = struct.unpack('<8sIIIIQQ', file.read(40))
        assert (magic, its_rank, ranks) == (b'DS41PACK', rank, RANKS), f'{path} is no pack of rank {rank}'
        file.seek(start)
        for _ in range(count):
            name, kind, _, length, _, *rest = struct.unpack('<128sIIII4QQQQ32s', file.read(232))
            name, kind, shape = name.rstrip(b'\0').decode(), KINDS[kind], tuple(rest[:length])
            size = BYTES.get(kind, 1)
            for one in shape: size *= one
            assert rest[6] == size, f'{name}: {rest[6]} bytes for {shape} of {kind}'
            found[name] = (kind, shape)
    return found


def show(names, say):
    """A line for tensors that differ in the same way."""
    alike = {}
    for name in names: alike.setdefault((re.sub(r'\d+', 'N', name), say(name)), []).append(name)
    for (pattern, text), some in alike.items():
        print(f'  {some[0]}{f" and {len(some) - 1} more like {pattern}" if len(some) > 1 else ""}: {text}')
    return len(names)


def check(path, rank, made_up):
    want, have = wanted(), table(path, rank)
    text = lambda what: f'{what[0]} {"x".join(map(str, what[1]))}'
    missing = [name for name in want if name not in have and not (made_up and LEFT_OUT.match(name))]
    bad = show(missing, lambda name: f'is missing, {text(want[name])} in the checkpoint')
    more = [name for name in have if name not in want]
    bad += show(more, lambda name: f'{text(have[name])}, and not in the checkpoint')
    other = [name for name in have if name in want and have[name] != want[name]]
    bad += show(other, lambda name: f'{text(have[name])}, and {text(want[name])} in the checkpoint')
    print(f'rank {rank}: {len(have)} tensors, {bad} of them wrong or missing')
    return bad


if __name__ == '__main__':
    if sys.argv[1:] == ['list']:
        head = [line for line in open(LIST) if line.startswith('#')] if os.path.exists(LIST) else []
        text = ''.join(line + '\n' for line in lines([line.rstrip('\n').split('\t')[:3] for line in sys.stdin]))
        with open(LIST, 'w') as file: file.write(''.join(head) + text)
        sys.exit()
    if len(sys.argv) == 3:
        sys.exit(1 if check(sys.argv[1], int(sys.argv[2]), False) else 0)
    bad = 0
    with tempfile.TemporaryDirectory() as folder:
        for rank in range(RANKS):
            path = f'{folder}/rank{rank}.ds41'
            make = [sys.executable, f'{HERE}/fake_pack.py', path, str(rank), '--gate-width', '512']
            subprocess.run(make, check=True, stdout=subprocess.DEVNULL)
            bad += check(path, rank, True)
            os.remove(path)
    print('FAIL' if bad else 'PASS')
    sys.exit(1 if bad else 0)
