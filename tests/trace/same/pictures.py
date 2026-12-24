# `mover/src/pictures.rs` and `mover/src/pictures/model.rs`. The blocks of these kernels go over rows and columns in
# ds41-fast. Here they go over all numbers in one line, since each row is a multiple of 256 long.
import math

no = same.nothing
WIDTH, NINE, TEXT, ANGLES = 1024, 9216, 5120, 32
# The slot has the picture's 400 rows from here on, in a pass of 1200.
FIRST = 100

def line(l):
    l.grid = str(math.prod(map(int, l.grid.split('x'))))

@same.launch('cast_f32_to_bf16_kernel')
def cast(l):
    numbers, to, count = l.arguments
    return 'cast', [numbers, count, to, count]

@same.launch('add_bias_bf16_kernel')
def add_bias(l):
    x, bias, rows, columns = l.arguments
    line(l)
    return 'add_bias', [x, int(rows) * int(columns), bias, columns]

@same.launch('add_bias_residual_bf16_kernel')
def add_branch(l):
    to, x, bias, rows, columns = l.arguments
    line(l)
    m = int(rows) * int(columns)
    return 'add_branch', [to, m, x, m, *(no if bias == '0' else (bias, columns)), columns]

@same.launch('rope_cos_sin_2d_1214_kernel')
def patch_angles(l):
    cosines, sines, high, wide, base = l.arguments
    m = int(high) * int(wide) * ANGLES
    return 'patch_angles', [cosines, m, sines, m, wide, base]

@same.launch('rmsnorm_bf16_kernel')
def patch_norm(l):
    x, norm, to, rows, width, epsilon = l.arguments
    m = int(rows) * int(width)
    return 'patch_norm', [x, m, norm, width, to, m, epsilon]

@same.launch('qkv_bias_split_rope_1214_kernel')
def split_heads(l):
    all, bias, cosines, sines, *heads, rows = l.arguments
    m = int(rows)
    return 'split_heads', [all, 3 * WIDTH * m, bias, 3 * WIDTH, cosines, ANGLES * m, sines, ANGLES * m,
                           *(each for head in heads for each in (head, WIDTH * m)), m, WIDTH // 64]

@same.launch('flash_attn_noncausal_d64_kernel')
def attend_patches(l):
    *parts, rows = l.arguments
    # The last word says that a row gets zeros if its scores aren't numbers. ds41-fast leaves there what was there.
    return 'attend_patches', [*(each for part in parts for each in (part, WIDTH * int(rows))), rows, WIDTH // 64, 1]

@same.launch('swiglu_bf16_kernel')
def swiglu(l):
    both, to, rows, columns = l.arguments
    line(l)
    m = int(rows) * int(columns)
    return 'swiglu', [both, 2 * m, to, m, columns]

@same.launch('aligner_unfold_3x3_kernel')
def unfold(l):
    x, to, high, wide, squares_high, squares_wide = l.arguments
    squares = int(squares_high) * int(squares_wide)
    return 'unfold', [x, int(high) * int(wide) * WIDTH, to, squares * NINE, high, wide, squares, squares_wide]

@same.launch('gelu_erf_bias_inplace_kernel')
def gelu(l):
    x, bias, rows, columns = l.arguments
    line(l)
    return 'gelu', [x, int(rows) * int(columns), bias, columns, columns]

@same.launch('assemble_image_span_kernel')
def assemble(l):
    squares, start, newline, end, to, high, wide = l.arguments
    count = int(high) * int(wide)
    rows = count + int(high) + 2
    return 'assemble', [squares, count * TEXT, start, TEXT, newline, TEXT, end, TEXT, to, rows * TEXT, rows, count, wide]

@same.launch('rt_vision_inject_mhc_kernel')
def place_image(l):
    embeds, rows, sources, streams, count, width, arrived, turn = l.arguments
    blocks, high = map(int, l.grid.split('x'))
    assert (width, arrived, turn, high) == (str(TEXT), '0', '0', int(count)), l.arguments
    # The rows of a picture are always one after the other. So the kernel gets the streams of these alone, and has a
    # block for each of the four.
    m = int(count)
    l.grid = f'{blocks}x{4 * m}'
    return 'place_image', [f'{sources}+{4 * FIRST}', m, embeds, '~', 'd_vis_record', 4,
                           f'{streams}+{8 * TEXT * FIRST}', 4 * TEXT * m, 0, 0]

same.name('d_embeds', 'd_vis_embeds')
same.line(r'^copy-async (h2d d_vision_patches <- host \d+) on stream$', r'copy \1 on default',
          "the mover waits for the copy of the patches, which come from memory that isn't pinned")
same.line(r'^(copy-async h2d d_vis_embed_idx) (<- host)', rf'\1+{4 * FIRST} \2', "the mover has a number for each row")
same.host(rf'(?<=<- )h_vis_embed_idx\+{4 * FIRST}', "ds41-fast copies this list from a vector")
same.only('cpp', '^(allocate device|copy-async h2d) d_vis_chunk_rows ', "the rows of a picture are one after the other")
same.only('cpp', '^allocate device d_vis_embed_idx ', "ds41-fast makes this list with the first image")
same.only('rust', '^(allocate|fill) .*[dh]_vis_(embed_idx|record|parts) ', "ds41-fast has a list only from the first "
          "image on, and none of the others", 'start')

# What brings the rows to all ranks. In ds41-fast rank 0 copies them to the host and sends them there, chunk by chunk.
same.only('rust', '^fill d_vis_embeds 0 ', "all new memory gets zeros here", 'look')
same.only('rust', '^ring (vote|swap|gather|check)', "ds41-fast sends the rows over the hosts later", 'look')
