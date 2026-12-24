"""Writes a rank's pack as `pack/pack_model_1214.py` of ds41-fast would, with zeros for weights: fake_pack.py OUT RANK

The file has holes, so it takes a few megabytes on disk. The scales are stored row by row, as in a real pack, and the
zero in front of a row says that it isn't compressed.

The types matter: ds41-fast chooses kernels by them, and says nothing. A pack keeps those of the checkpoint. The weights
that mix the streams (`hc_*`) are F32 there, all other dense ones BF16, but for biases and sinks.
"""
import struct, sys

F32, BF16, FP8, UE8, FP4, HYBRID = range(6)
SIZE = {F32: 4, BF16: 2, FP8: 1, UE8: 1, FP4: 1, HYBRID: 1}
H, HEADS, LAYERS = 5120, 64, 40
out, rank, world = sys.argv[1], int(sys.argv[2]), 4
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
# The image model. All ranks have it, and only rank 0 uses it.
W, INNER = 1024, 2816
add('vision.patch_embed.proj.weight', BF16, W, 588); add('vision.patch_embed.proj.bias', BF16, W)
for b in range(32):
    v = f'vision.blocks.{b}.'
    add(v + 'norm1.weight', BF16, W); add(v + 'attn.wqkv.weight', BF16, 3 * W, W); add(v + 'attn.wqkv.bias', BF16, 3 * W)
    add(v + 'attn.wo.weight', BF16, W, W); add(v + 'attn.wo.bias', BF16, W); add(v + 'norm2.weight', BF16, W)
    add(v + 'mlp.w1.weight', BF16, 2 * INNER, W); add(v + 'mlp.w2.weight', BF16, W, INNER)
add('vision.norm.weight', BF16, W)
add('aligner.w1.weight', BF16, H, 9 * W); add('aligner.w1.bias', BF16, H); add('aligner.w2.weight', BF16, H, H)
add('aligner.w2.bias', BF16, H)
for name in 'image_start', 'image_newline', 'image_end': add(name, BF16, H)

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
print(f'{len(tensors)} tensors, {end / 1e9:.1f} GB')
