"""Writes a rank's pack as `pack/pack_model_1214.py` of ds41-fast would, with zeros for weights: fake_pack.py OUT RANK

The file has holes, so it takes a few megabytes on disk. The scales are stored row by row, as in a real pack, and the
zero in front of a row says that it isn't compressed.

With OUT RANK LENGTHS, as in `4,48`, the tokens of the prompts of `tests/digests` with these lengths have an embedding,
and the last norm isn't zero either. Use --gate-width 512 for one compressor score per channel in layers 2, 8 and 14.
The default makes one score per token. Set TRACE_GATE_WIDTH=1 or 512 in run.sh or four.sh to request that shape
and check the directory of an existing fixture. Use separate pack paths for different widths.

The types matter: ds41-fast chooses kernels by them, and says nothing. A pack keeps those of the checkpoint. The weights
that mix the streams (`hc_*`) are F32 there, all other dense ones BF16, but for biases and sinks.
"""
import argparse, os, random, struct, sys

sys.path.append(f'{os.path.dirname(os.path.abspath(__file__))}/../digests')
from first import prompt

F32, BF16, FP8, UE8, FP4, HYBRID = range(6)
SIZE = {F32: 4, BF16: 2, FP8: 1, UE8: 1, FP4: 1, HYBRID: 1}
H, HEADS, LAYERS = 5120, 64, 40
parser = argparse.ArgumentParser()
parser.add_argument('out')
parser.add_argument('rank', type=int)
parser.add_argument('lengths', nargs='?')
parser.add_argument('--gate-width', type=int, choices=(1, 512), default=1)
parser.add_argument('--no-images', action='store_true', help='leave out the image model, as a pack may')
parser.add_argument('--reuse', action='store_true', help='reuse only a matching header and tensor directory')
args = parser.parse_args()
if args.reuse and args.lengths: parser.error("--reuse cannot check prompt embeddings")
out, rank, world = args.out, args.rank, 4
lengths = [int(length) for length in args.lengths.split(',')] if args.lengths is not None else []
tensors = []

def add(name, dtype, *shape, stored=None):
    logical = SIZE[dtype]
    for n in shape: logical *= n
    tensors.append((name, dtype, shape, logical if stored is None else stored, logical))

def fp8(name, rows, columns):
    add(name + '.weight', FP8, rows, columns)
    add(name + '.scale', HYBRID, rows // 32, columns // 32, stored=rows // 32 * (1 + columns // 32))

def fp4(name, rows, columns):
    add(name + '.weight', FP4, rows, columns // 2)
    add(name + '.scale', HYBRID, rows, columns // 32, stored=rows * (1 + columns // 32))

def section(name):
    """`classify_section` of ds41-fast's pack/ds41_pack.py, but for the parts between which nobody tells apart."""
    if '.ffn.experts.' in name: return 3
    if name.startswith(('vision.', 'aligner.', 'image_')): return 6
    return 0 if name.startswith(('embed.', 'head.', 'norm.')) else 1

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
        if l != 20: add(a + 'compressor.wgate.weight', BF16, args.gate_width, H)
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
if not args.no_images:
    dense = lambda name, makes, reads: (add(name + '.weight', BF16, makes, reads), add(name + '.bias', BF16, makes))
    dense('vision.patch_embed.proj', 1024, 588); add('vision.norm.weight', BF16, 1024)
    for l in range(32):
        p = f'vision.blocks.{l}.'
        add(p + 'norm1.weight', BF16, 1024); dense(p + 'attn.wqkv', 3072, 1024); dense(p + 'attn.wo', 1024, 1024)
        add(p + 'norm2.weight', BF16, 1024); add(p + 'mlp.w1.weight', BF16, 5632, 1024)
        add(p + 'mlp.w2.weight', BF16, 1024, 2816)
    dense('aligner.w1', H, 9216); dense('aligner.w2', H, H)
    for part in 'start', 'newline', 'end': add('image_' + part, BF16, H)

up = lambda n, to: (n + to - 1) // to * to
start = up(112 + 232 * len(tensors), 65536)
table, at = [], start
for name, dtype, shape, stored, logical in tensors:
    table.append(struct.pack('<128sIIII4QQQQ32s', name.encode(), dtype, section(name), len(shape), 0, *(shape + (0,) * 4)[:4],
                             at, stored, logical, b''))
    at = up(at + stored, 256)
end = up(at, 65536)
header = struct.pack('<8sIIIIQQQQ32s24s', b'DS41PACK', 1, rank, world, 1, len(tensors), 112, start, end, b'', b'')
directory = b''.join(table)
if args.reuse and os.path.exists(out):
    with open(out, 'rb') as f:
        if f.read(len(header)) != header or f.read(len(directory)) != directory or os.fstat(f.fileno()).st_size != end:
            sys.exit(f'{out} does not match rank {rank} with gate width {args.gate_width}. Use a fresh pack path.')
    sys.exit(0)
with open(out, 'xb' if args.reuse else 'wb') as f:
    f.write(header); f.write(directory); f.truncate(end)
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
