# `mover/src/pictures.rs` and `pictures/encoder.rs`: the image model, and the rows that come out of it.
#
# ds41-fast has a workspace, and a picture of another size finds its parts elsewhere in it. `vision.cu` names these as the
# buffers are called here.
WIDTH, HIDDEN, PATCH, ANGLES, INNER, TILED = 1024, 5120, 588, 32, 2816, 9216
PICTURES = r'image(_\w+)?'
# In which rows of each pass `original.cu` has the picture, and which of the picture's rows is the first there.
PLACED = {'image': [(100, 400, 0)], 'image_9000': [(2250, 1024, 0)], 'image_13001': [(3250, 1024, 0)],
          'image_16383': [(4095, 1024, 0)], 'image_cut': [(1500, 500, 0), (0, 524, 500)]}

def in_a_line(l, rows, columns):
    """The kernels that take one number after the other, where ds41-fast has a block for 256 of each row."""
    assert l.grid == f'{-(-columns // 256)}x{rows}'
    l.grid = str(-(-rows * columns // 256))
    return rows * columns

@same.launch('cast_f32_to_bf16_kernel')
def cast(l):
    _, _, count = l.arguments
    return 'cast', [l[0], count, l[1], count]

@same.launch('add_bias_bf16_kernel')
def add_bias(l):
    values, bias, rows, columns = l.arguments
    return 'add_bias', [values, in_a_line(l, int(rows), int(columns)), bias, columns]

@same.launch('add_bias_residual_bf16_kernel')
def add_branch(l):
    to, branch, bias, rows, columns = l.arguments
    size = in_a_line(l, int(rows), int(columns))
    return 'add_branch', [to, size, branch, size, *(same.nothing if bias == '0' else (bias, columns)), columns]

@same.launch('rope_cos_sin_2d_1214_kernel')
def patch_angles(l):
    cosines, sines, high, wide, theta = l.arguments
    size = int(high) * int(wide) * ANGLES
    return 'patch_angles', [cosines, size, sines, size, wide, theta]

@same.launch('rmsnorm_bf16_kernel')
def patch_norm(l):
    rows, norm, out, count, width, epsilon = l.arguments
    l.built_in('the image model has this width', {4: WIDTH})
    size = int(count) * WIDTH
    return 'patch_norm', [rows, size, norm, WIDTH, out, size, epsilon]

@same.launch('qkv_bias_split_rope_1214_kernel')
def split_heads(l):
    *_, count = l.arguments
    size, angles = int(count) * WIDTH, int(count) * ANGLES
    sizes = [3 * size, 3 * WIDTH, angles, angles, size, size, size]
    return 'split_heads', [each for pair in zip(l.arguments, sizes) for each in pair] + [count, 16]

@same.launch('vit_attn_mma_d64_kernel')
def attend_patches(l):
    q, k, v, out, count, heads, first, end = l.arguments
    size = int(count) * int(heads) * 64
    return 'attend_patches', [q, size // 8, k, size // 8, v, size // 8, out, size // 2, count, heads, first, end]

@same.launch('swiglu_bf16_kernel')
def swiglu(l):
    both, out, rows, columns = l.arguments
    size = in_a_line(l, int(rows), int(columns))
    return 'swiglu', [both, 2 * size, out, size, columns]

@same.launch('aligner_unfold_3x3_kernel')
def unfold(l):
    rows, out, high, wide, tiles_high, tiles_wide = l.arguments
    tiles = int(tiles_high) * int(tiles_wide)
    return 'unfold', [rows, int(high) * int(wide) * WIDTH, out, tiles * TILED, high, wide, tiles, tiles_wide]

@same.launch('gelu_erf_bias_inplace_kernel')
def gelu(l):
    values, bias, rows, columns = l.arguments
    return 'gelu', [values, in_a_line(l, int(rows), int(columns)), bias, columns, columns]

@same.launch('assemble_image_span_kernel')
def assemble(l):
    tiles, start, newline, end, out, high, wide = l.arguments
    count, rows = int(high) * int(wide), int(high) * (int(wide) + 1) + 2
    return 'assemble', [tiles, count * HIDDEN, start, HIDDEN, newline, HIDDEN, end, HIDDEN, out, rows * HIDDEN,
                        rows, count, wide]

@same.launch('rt_vision_inject_mhc_kernel')
def place_image(l):
    image, rows, sources, streams, count, width, record, number = l.arguments
    assert (rows, width, record, number) == ('d_vis_chunk_rows', str(HIDDEN), '0', '0')
    all_rows = sum(part[1] for part in PLACED[same.phase])
    (first, placed, seen), = (part for part in PLACED[same.phase] if part[1] == int(count))
    # The same rows, but a block for each of the four streams.
    l.grid = f'20x{4 * placed}'
    at = lambda name, bytes: f'{name}+{bytes}' if bytes else name
    return 'place_image', [at(sources, 4 * seen), count, image, all_rows * HIDDEN, sources, 4,
                           at(streams, first * 4 * HIDDEN * 2), placed * 4 * HIDDEN, 0, 0]

def numbers(name, of):
    for phase, passes in PLACED.items():
        for first, rows, seen in passes:
            sent = same.digest([*of(first, rows, seen)])
            same.only('cpp', rf'^copy-async h2d {name} <- host {4 * rows} = {sent} ', "the rows of a picture follow each "
                      "other, so a slice says which they are", phase)

numbers('d_vis_chunk_rows', lambda first, rows, seen: range(first, first + rows))
numbers('d_vis_embed_idx', lambda first, rows, seen: range(seen, seen + rows))
same.only('cpp', '^allocate device d_vis_(chunk_rows|embed_idx) ', "the same", PICTURES)
same.only('rust', '^(allocate device|copy h2d) d_vis_embed_idx ', "it is there from the start", 'start')
same.only('cpp', '^(allocate|free) device d_vis_(x|patches)', "the engine of ds41-fast makes these once too, and only "
          "`original.cu` for each picture", PICTURES)
same.only('rust', '^allocate device d_vis_(patches|x|h|big|aux|cos|sin) ', "the same", 'start')
same.line(r'^copy-async h2d d_vis_patches <- (host \d+(?: = \S+)?) on \S+$', r'copy h2d d_vis_patches <- \1 on default',
          "the patches come with the order, so they are read before it goes on")

# How the rows get to all ranks. `original.cu` gives them to each rank by itself, since the server of ds41-fast sends them
# from host to host.
SENT = "the server of ds41-fast sends the rows of a picture from host to host, and here they go over the ring"
same.only('rust', r'^(allocate device d_vis_quarters |ring vote \(1\)$|ring swap \(d_vis_embeds_\d+, d_vis_quarters, \d+\) |'
          r'ring gather \(d_vis_quarters, d_vis_embeds_\d+, \d+\) |ring check \(\)$)', SENT,
          PICTURES, '^free device d_vis_quarters')
same.only('rust', r'^launch ((wait_for_credit|stage_swap|signal|wait_for_peers|take_swap|gather_bytes_wide) |'
          r'stage_bytes_wide grid \S+ block \d+ \(d_vis_quarters, )', SENT, PICTURES, '^free device d_vis_quarters')
same.only('rust', '^free device d_vis_quarters', SENT, PICTURES)
same.only('rust', '^finish stream$', "rank 0 says after each part of the image model that it is still there", PICTURES,
          r'^(ring swap \(d_vis_|launch stage_swap )')
if same.rank:
    # The image model is the end of the pack, behind the last tensor of the drafter.
    WHY = "all ranks load the whole pack, but only rank 0 has names for the image model here"
    same.only('cpp', r'^copy h2d (vision|aligner)\.\S+ <- host ', WHY, 'load')
    same.only('rust', r'^copy h2d mtp\.2\.confidence_head\.proj\.weight\+\d{8,} <- host ', WHY, 'load')
