# `mover/src/engram.rs` and `mover/src/engram/`. A row looks up 6144 numbers, and gets 25,600 of them.
import re

LOOKED, MADE, GROUPS = 6144, 25600, 192

@same.launch('rt_act_quant_mxfp8_bf16_kernel')
def quantize_rows(l):
    rows, codes, scales, count, width, before = l.arguments
    assert (l.template, before) == (['false'], '0')
    numbers = int(count) * int(width)
    return 'quantize_rows', [rows, numbers // 4, codes, numbers // 4, scales, numbers // 32]

@same.launch('rt_engram_gather_quant_mxfp8_kernel')
def gather_coded(l):
    # Ours also knows how many rows it may take from, which the original doesn't say.
    rows, chosen, codes, scales, count, width = l.arguments
    assert int(width) == LOOKED
    m = int(count)
    return 'gather_coded', [rows, '~', chosen, m, codes, m * LOOKED // 4, scales, m * GROUPS, GROUPS]

# The columns and rows of the matrices that these kernels multiply with.
TABLES = {
    'engram.wkv': (LOOKED, MADE), 'attn.indexer.wq_b': (1280, 4096), 'ffn.shared_experts.w2': (576, 5120),
    'attn.wq_a': (5120, 1280), 'attn.wkv': (5120, 512), 'attn.wo_a': (4096, 8192), 'attn.wo_b': (8192, 5120)}

def table(l):
    """The arguments of a product in fp8, and how many numbers it makes."""
    codes, scales, weight, scale, out, rows, columns, width, *rest = l.arguments
    from_row, from_column, whole, stride, group, out_stride, out_group, row_group, out_codes, out_scales, *more = rest
    looked, made = TABLES[re.sub(r'^layers\.\d+\.|\.weight.*', '', weight)]
    assert int(whole) == looked and set(more) == {'0'}, l.arguments
    m, n = int(rows), int(rows) * int(out_stride)
    given = [codes, m * int(stride) // 16, scales, m * int(stride) // 32, weight, made * looked // 16, scale,
             made * looked // 1024]
    out = [out_codes, n // 4, out_scales, n // 32] if out == '0' else [out, n]
    return given, out, [rows, columns, int(width) // 32, from_row, from_column, looked // 32, int(stride) // 32,
                        int(group) // 32, out_stride, out_group, row_group]

def in_tables(l):
    """Not so for the matrices of the drafter, whose package isn't here yet."""
    return any(re.match(rf'layers\.\d+\.{name}\.', l[2]) for name in TABLES)

@same.launch('rt_linear_mxfp8_mma_tiled_kernel')
def coded_tiles(l):
    is_bf16, high, wide, last = l.template
    if not in_tables(l): return 'coded_tiles', l.arguments
    assert high == wide
    given, out, numbers = table(l)
    if last == 'true': return f'coded_{high}x{wide}_codes', [*given, *out, *numbers]
    if is_bf16 == 'false': return f'coded_{high}x{wide}', [*given, out[0], out[1] // 4, *numbers, 0]
    return f'coded_{high}x{wide}_bf16', [*given, out[0], out[1] // 8, *numbers]

@same.launch('rt_linear_mxfp8_tc_decode_kernel')
def coded_few(l):
    if not in_tables(l): return 'coded_few', l.arguments
    # Warps over the rows and the columns, and what each warp of these makes.
    name = {'1, 4, 8, 1': 'decode_16x32', '2, 4, 8, 1': 'decode_32x32', '4, 4, 4, 1': 'decode_64x32',
            '6, 2, 4, 2': 'decode_96x32'}[', '.join(l.template[1:5])]
    is_bf16, codes, last = l.template[0], *l.template[5:]
    assert (is_bf16, last) == ('true', 'false')
    given, out, numbers = table(l)
    if codes == 'true': return name + '_codes', [*given, *out, *numbers]
    return name + '_bf16', [*given, out[0], out[1] // 2, *numbers]

@same.launch('rt_unpack_rowshard_bf16')
def join_rows(l):
    quarters, out, rows, width = l.arguments
    size = int(rows) * int(width) // 2
    return 'join_rows', [quarters, size, out, size, rows, int(width) // 8]

@same.launch('rt_engram_gate_add_fast_kernel')
def add_engram_rows_by_products(l):
    streams, made, products, one, query, a, b, key, c, d, rows, width, epsilon, sources, images = l.arguments
    assert (l.template, one, a, b, c, d, width) == (['true'], *('1',) * 5, '5120')
    assert (sources, images) == ('0', '0')
    m = int(rows)
    # A grid of one row has no second number in the trace.
    return 'add_engram_rows_by_products', [streams, 20480 * m, made, MADE * m, products, 20480, rows, epsilon,
                                           *same.nothing, *same.nothing]

@same.launch('rt_engram_gate_add_prefill_kernel')
def add_engram(l):
    streams, made, query, a, key, b, rows, epsilon, sources, images = l.arguments
    assert (a, b) == ('1', '1')
    m = int(rows)
    # Of rows that are the same only one is there, and the original doesn't say how many are left.
    size = MADE * m // 8 if sources == '0' else '~'
    return 'add_engram', [streams, 2560 * m, made, size, query, 2560, key, 2560, rows, epsilon,
                          *(same.nothing if sources == '0' else (sources, m)),
                          *(same.nothing if images == '0' else (images, m))]

@same.launch('rt_early_l2_prefetch_kernel')
def prefetch_early(l):
    *spans, stop, number = l.arguments
    given, heads = [], []
    for span in spans:
        start, rows, stride, head = span.strip('{}').split()[:4]
        given += same.nothing if start == '0' else (start, int(rows) * int(stride))
        heads += [rows, stride, head]
    return 'prefetch_early', [*given, '{' + ' '.join(heads) + '}', stop, 1, number]

# How many rows a phase has.
MANY = {'prefill_12': 12, 'prefill_100': 100, 'prefill_600': 600, 'prefill_1000': 1000, 'prefill_1500': 1500,
        'prefill_2000': 2000, 'prefill_3000': 3000, 'prefill_5000': 5000, 'prefill_3x300': 900, 'prefill_24x64': 1536,
        'resume': 296, 'image': 1200}
same.covers('prefill_sliced', '^ring engram_(start|arm|finish)')
FEW = {'decode_1': 1, 'decode_4': 4, 'verify_1': 6, 'verify_4': 24, 'verify_1_deep': 8, 'decode_1_again': 1,
       'decode_4_again': 4, 'verify_1_again': 6, 'verify_4_again': 24, 'verify_1_deep_again': 8, 'decode_greedy': 6,
       'decode_logits': 6, 'fork': 8, 'fork_deep': 10, 'fork_whole': 10, 'fork_second': 8, 'fork_nothing': 8}
FEW |= {f'decode_{m}_rows': m for m in [2, 3, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192]}
LINES = (r'launch .*(engram\.(wkv\.weight, |q_weight|product)|\(d_engram_rows|d_q_local, \d+, 6400\) on)|'
         r'ring gather_bf16 \(d_sharded_ag_tx, (d_sharded_ag_buf|d_q_local), {quarter}\) ')
for phase, rows in MANY.items():
    mine = LINES.replace('{quarter}', str(rows * 6400))
    same.covers(phase, rf'^ring engram_|d_engram_dedup|h2d d_vis_row_mask|^({mine})')
# Long prompts gather nothing, since a rank needs the numbers of its own rows alone.
same.covers('prefill_(9000|13001|16384|40000)', rf'^ring engram_|d_engram_dedup|^({LINES})')
for phase, rows in FEW.items():
    mine = LINES.replace('{quarter}', str(rows * 6400))
    same.covers(phase, rf'^ring engram_|\b(s|ev|h)_early|^ring gather_host \({rows * 12800}\)|^([|>] )?({mine})')
same.covers('draft_.*', r'\b(s|ev|h)_early')
same.only('rust', '^ring engram_ahead ', "the engine of ds41-fast says this to the store by itself, before a decode "
          "pass")
same.host('(?<=<- )h_engram_dedup_(src|map)', "ds41-fast copies these lists from vectors")
same.only('rust', '^allocate pinned h_engram_dedup_', "the same")
same.only('cpp', '^multiply d_q_local ', "cuBLASLt isn't called yet, and these warm it up at the start", 'start')
same.host('(?<=<- )h_vis_row_mask', "ds41-fast copies the marks of images from a vector")
same.only('rust', '^(allocate|fill) .*[dh]_vis_row_mask ', "there these come with the first image")
same.anywhere('^copy-async h2d d_vis_row_mask ', "the pages of all layers come before these here")
same.only('cpp', '^allocate device d_vis_row_mask ', "the same", 'image')
