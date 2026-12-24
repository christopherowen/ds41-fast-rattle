"""Writes a rank's pack as `pack/pack_model_1214.py` of ds41-fast would, with zeros for weights: fake_pack.py OUT RANK

The file has holes, so it takes a few megabytes on disk. The scales are stored row by row, as in a real pack, and the
zero in front of a row says that it isn't compressed.

With OUT RANK LENGTHS, as in `4,48`, the tokens of the prompts of `tests/digests` with these lengths have an embedding,
and the last norm isn't zero either.

With OUT RANK random, all weights are random numbers of a sensible size, so the engine answers with real tokens that
make no sense. Every number is written, so the file takes as much disk as a real pack. With OUT RANK random TABLES, a
folder with this rank's tables of the Engram by `engram/tables.sh`, new ones go next to OUT. They have the same sizes,
and ordinary numbers in every row. The last line that is printed has a digest of what all ranks must have alike.

The types matter: ds41-fast chooses kernels by them, and says nothing. A pack keeps those of the checkpoint. The weights
that mix the streams (`hc_*`) are F32 there, all other dense ones BF16, but for biases and sinks.
"""
import hashlib, multiprocessing, os, random, re, struct, sys

sys.path.append(f'{os.path.dirname(os.path.abspath(__file__))}/../digests')
from first import prompt

F32, BF16, FP8, UE8, FP4, HYBRID = range(6)
SIZE = {F32: 4, BF16: 2, FP8: 1, UE8: 1, FP4: 1, HYBRID: 1}
H, HEADS, LAYERS = 5120, 64, 40
out, rank, world = sys.argv[1], int(sys.argv[2]), 4
full = sys.argv[3:4] == ['random']
lengths = [int(length) for length in sys.argv[3].split(',')] if len(sys.argv) > 3 and not full else []
tensors = []

def add(name, dtype, *shape, stored=None):
    logical = SIZE[dtype]
    for n in shape: logical *= n
    tensors.append((name, dtype, shape, logical if stored is None else stored, logical))

def coded(columns):
    """How long a row of scales is as it is, with one bit for each and with two."""
    return [1 + columns, 2 + (columns + 7) // 8, 2 + (columns + 3) // 4]

def scales(name, rows, columns):
    """In a random pack the three ways take turns. In the others all rows are as they are."""
    lines = coded(columns)
    stored = sum(lines[row % 3] for row in range(rows)) if full else rows * lines[0]
    add(name + '.scale', HYBRID, rows, columns, stored=stored)

def fp8(name, rows, columns):
    add(name + '.weight', FP8, rows, columns)
    scales(name, rows // 32, columns // 32)

def fp4(name, rows, columns):
    add(name + '.weight', FP4, rows, columns // 2)
    scales(name, rows, columns // 32)

def layer(p, experts):
    for part in 'attn', 'ffn':
        add(f'{p}hc_{part}_fn', F32, 24, 4 * H); add(f'{p}hc_{part}_scale', F32, 3); add(f'{p}hc_{part}_base', F32, 24)
        add(f'{p}{part}_norm.weight', BF16, H)
    a = p + 'attn.'
    fp8(a + 'wq_a', 1280, H); add(a + 'q_norm.weight', BF16, 1280); fp8(a + 'wq_b', HEADS * 512, 1280)
    fp8(a + 'wkv', 512, H); add(a + 'kv_norm.weight', BF16, 512); add(a + 'attn_sink', F32, HEADS)
    fp8(a + 'wo_a', 8192, 4096); fp8(a + 'wo_b', H, 8192)
    f = p + 'ffn.'
    add(f + 'gate.weight', BF16, experts, H); add(f + 'gate.bias', F32, experts)
    part = 2304 // world
    fp8(f + 'shared_experts.w1', part, H); fp8(f + 'shared_experts.w3', part, H); fp8(f + 'shared_experts.w2', H, part)
    for e in range(experts):
        x = f'{f}experts.{e}.'
        fp4(x + 'w1', part, H); fp4(x + 'w3', part, H); fp4(x + 'w2', H, part)

add('embed.weight', BF16, 129280, H); add('norm.weight', BF16, H); add('head.weight', BF16, 129280 // world, H)
for l in range(LAYERS):
    p = f'layers.{l}.'; a = p + 'attn.'
    layer(p, 384)
    add(p + 'ffn.gate.bias_vl', F32, 384)
    if l in (2, 8, 14, 20):
        add(a + 'compressor.wkv.weight', BF16, 512, H); add(a + 'compressor.norm.weight', BF16, 512)
        add(a + 'indexer.wk.weight', BF16, 128, 512); add(a + 'indexer.k_norm.weight', BF16, 128)
        if l != 20: add(a + 'compressor.wgate.weight', BF16, 1, H)
    if l in (2, 8, 14, 20, 24, 28, 32, 36):
        fp8(a + 'indexer.wq_b', 4096, 1280); add(a + 'indexer.weights_proj.weight', BF16, 32, H)
    if l in (1, 14):
        add(p + 'engram.q_weight', BF16, 4, H); add(p + 'engram.k_weight', BF16, 4, H)
        fp8(p + 'engram.wkv', 25600, 6144)
fp8('mtp.0.main_proj', H, 3 * H); add('mtp.0.main_norm.weight', BF16, H)
for m in range(3): layer(f'mtp.{m}.', 128)
add('mtp.2.norm.weight', BF16, H)
add('mtp.2.markov_head.embed.weight', BF16, 129280, 256); add('mtp.2.markov_head.head.weight', BF16, 129280, 256)
add('mtp.2.confidence_head.proj.weight', BF16, 1, H + 256)

PIECE, PAGE, ROW = 1 << 26, 4096, 264

def of_each(byte):
    """For `translate`: what becomes of each random byte."""
    return bytes(byte(b) for b in range(256))

def code(b):
    """A number in fp8. Nearly all have one of three exponents, as the mover's packed matrices need it. Never a NaN."""
    if b < 248: return b % 48 // 24 << 7 | (5 + b % 24 // 8) << 3 | b % 8
    return (b & 1) << 7 | (0, 1, 3, 4, 8, 9, 10, 11)[b - 248] << 3 | 3 * (b - 248) % 8

CODES = of_each(code)

def dense(raw, high, free=0x80):
    """Numbers in bf16. Their upper byte is `high`, with random bits where `free` has ones."""
    raw[1::2] = raw[1::2].translate(of_each(lambda b: high | b & free))
    return raw

def coded_rows(rng, rows, columns, least, most):
    """Scales between `least` and `most`, coded in the three ways by turns."""
    lines, turns = coded(columns), (rows + 2) // 3
    every, one, two = sum(lines), lines[0], lines[0] + lines[1]
    raw = bytearray(rng.randbytes(every * turns))
    def each(at, byte): raw[at::every] = raw[at::every].translate(of_each(byte))
    each(0, lambda b: 0); each(one, lambda b: 1); each(two, lambda b: 2)
    for column in range(columns): each(1 + column, lambda b: least + b % (most - least + 1))
    each(one + 1, lambda b: least + b % (most - least)); each(two + 1, lambda b: least + b % (most - least - 2))
    # The bits after the last scale are zero.
    if columns % 8: each(two - 1, lambda b: b & (1 << columns % 8) - 1)
    if columns % 4: each(every - 1, lambda b: b & (1 << columns % 4 * 2) - 1)
    return raw[:sum(lines[row % 3] for row in range(rows))]

def own(name):
    """Whether each rank has another part of it."""
    return name == 'head.weight' or re.search(r'experts\.(\d+\.)?w[123]\.', name) is not None

def numbers_of(name, dtype, shape, stored):
    """The bytes of a tensor, in pieces. The seed is its name, and also the rank if each has another part."""
    rng = random.Random(f'{name} {rank}' if own(name) else name)
    if dtype == HYBRID:
        yield coded_rows(rng, *shape, 118, 123)
        return
    if dtype == F32 and not name.endswith('_fn'):
        least, most = -1, 1
        if name.endswith('_scale'): least = 0.5
        if name.endswith('attn_sink'): least, most = -2, 2
        if 'gate.bias' in name: least, most = -0.05, 0.05
        yield struct.pack(f'<{shape[0]}f', *(rng.uniform(least, most) for _ in range(shape[0])))
        return
    for at in range(0, stored, PIECE):
        raw = bytearray(rng.randbytes(min(PIECE, stored - at)))
        if dtype == FP8: raw = raw.translate(CODES)
        elif dtype == F32:
            # From 2^-9 to 2^-7: 20,480 of them are added up.
            raw[3::4] = raw[3::4].translate(of_each(lambda b: 0x3b | b & 0x80))
        elif dtype == BF16:
            matrix = len(shape) == 2 and 'embed' not in name and 'engram' not in name
            # Up to 1/32, or to 1/8 for scores of tokens, which should lie apart. The rest is between 1/8 and 2.
            raw = dense(raw, 0x3d if 'head' in name else 0x3c) if matrix else dense(raw, 0x3e, 0x81)
        yield raw

def write_tensor(job):
    (name, dtype, shape, stored, _), at = job
    digest, file = hashlib.sha256(), os.open(out, os.O_WRONLY)
    for raw in numbers_of(name, dtype, shape, stored):
        assert os.pwrite(file, raw, at) == len(raw)
        digest.update(raw); at += len(raw); stored -= len(raw)
    os.close(file)
    assert stored == 0, name
    return b'' if own(name) else digest.digest()

def write_rows(job):
    """Pages of a table: 15 rows of 256 codes and 8 scales, and zeros after them."""
    path, at, size = job
    raw = bytearray(random.Random(f'{os.path.basename(path)} {at}').randbytes(size)).translate(CODES)
    pages, other = size // PAGE, random.Random(f'scales {os.path.basename(path)} {at}')
    for row in range(PAGE // ROW):
        for scale in range(256, ROW):
            raw[row * ROW + scale::PAGE] = other.randbytes(pages).translate(of_each(lambda b: 119 + b % 9))
    for rest in range(PAGE // ROW * ROW, PAGE): raw[rest::PAGE] = bytes(pages)
    file = os.open(path, os.O_WRONLY)
    assert os.pwrite(file, raw, at) == size
    os.close(file)

up = lambda n, to: (n + to - 1) // to * to
start = up(112 + 232 * len(tensors), 65536)
table, at = [], start
for name, dtype, shape, stored, logical in tensors:
    table.append(struct.pack('<128sIIII4QQQQ32s', name.encode(), dtype, 0, len(shape), 0, *(shape + (0,) * 4)[:4],
                             at, stored, logical, b''))
    at = up(at + stored, 256)
end = up(at, 65536)
with open(out, 'wb') as f:
    f.write(struct.pack('<8sIIIIQQQQ32s24s', b'DS41PACK', 1, rank, world, 1, len(tensors), 112, start, end, b'', b''))
    f.write(b''.join(table)); f.truncate(end)
    if lengths:
        places = {tensor[0]: struct.unpack('<128sIIII4QQQQ32s', line)[9] for tensor, line in zip(tensors, table)}
        def numbers(at, seed):
            """A row of numbers between 1/8 and 2."""
            row = bytearray(random.Random(seed).randbytes(2 * H))
            row[1::2] = bytes(0x3e | byte & 0x81 for byte in row[1::2])
            f.seek(at); f.write(row)
        numbers(places['norm.weight'], -1)
        for token in {0, *(token for length in lengths for token in prompt(length))}:
            numbers(places['embed.weight'] + 2 * H * token, token)
print(f'{len(tensors)} tensors, {end / 1e9:.1f} GB')
if full:
    places = [struct.unpack('<128sIIII4QQQQ32s', line)[9] for line in table]
    jobs = sorted(zip(tensors, places), key=lambda job: -job[0][3])
    pages = []
    for layer in (1, 14) if len(sys.argv) > 4 else ():
        name = f'engram_L{layer}_rank{rank}.bin'
        old, new = f'{sys.argv[4]}/{name}', f'{os.path.dirname(os.path.abspath(out))}/{name}'
        size = os.path.getsize(old)
        with open(old, 'rb') as file: assert size % PAGE == 0 and file.read(4) != b'DS41', f'{old} has a header'
        with open(new, 'xb') as file: file.truncate(size)
        pages += [(new, at, min(PIECE, size - at)) for at in range(0, size, PIECE)]
    with multiprocessing.get_context('fork').Pool(int(os.environ.get('JOBS', 8))) as pool:
        digests = pool.map(write_tensor, jobs, chunksize=1)
        pool.map(write_rows, pages, chunksize=1)
    print('alike on all ranks:', hashlib.sha256(b''.join(digests)).hexdigest())
