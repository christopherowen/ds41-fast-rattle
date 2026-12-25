# `mover/src/engram.rs` and `mover/src/engram/`. A row looks up 6144 numbers, and gets 25,600 of them.
import re

LOOKED, MADE, GROUPS = 6144, 25600, 192

@same.launch('rt_act_quant_mxfp8_bf16_kernel')
def quantize_rows(l):
    rows, codes, scales, count, width, before = l.arguments
    assert (l.template, before) == (['false'], '0')
    numbers = int(count) * same.over(width, 32) * 32
    return 'quantize_rows', [rows, numbers // 4, codes, numbers // 4, scales, numbers // 32]

@same.launch('rt_engram_gather_quant_mxfp8_kernel')
def gather_coded(l):
    # Ours also knows how many rows it may take from, which the original doesn't say.
    rows, chosen, codes, scales, count, width = l.arguments
    assert int(width) == LOOKED
    m = int(count)
    return 'gather_coded', [rows, '~', chosen, m, codes, m * LOOKED // 4, scales, m * GROUPS, GROUPS]

@same.launch('rt_unpack_rowshard_bf16')
def join_rows(l):
    quarters, out, rows, width = l.arguments
    size = int(rows) * int(width) // 2
    return 'join_rows', [quarters, size, out, size, rows, int(width) // 8]

@same.launch('rt_engram_gate_add_fast_kernel')
def add_engram_rows_by_products(l):
    l.not_read('it gets the products of the weights instead', 4, 7)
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
    for i in range(3):
        if l[i].startswith('{0 '): l.built_in('no span', {f'{i}.*': 0})
        else: l.not_read('the gap behind the last number', f'{i}.4')
    *spans, stop, number = l.arguments
    given, heads = [], []
    for span in spans:
        start, rows, stride, head = span.strip('{}').split()[:4]
        given += same.nothing if start == '0' else (start, int(rows) * int(stride))
        heads += [rows, stride, head]
    return 'prefetch_early', [*given, '{' + ' '.join(heads) + '}', stop, 1, number]

same.only('rust', '^ring engram_ahead ', "the engine of ds41-fast says this to the store by itself, before a decode "
          "pass")
same.host('(?<=<- )h_engram_dedup_(src|map)', "ds41-fast copies these lists from vectors")
same.only('rust', '^allocate pinned h_engram_dedup_', "the same")
same.host('(?<=<- )h_vis_row_mask', "ds41-fast copies the marks of images from a vector")
same.only('rust', '^(allocate|fill) .*[dh]_vis_row_mask ', "there these come with the first image")
same.anywhere('^copy-async h2d d_vis_row_mask ', "the pages of all layers come before these here")
same.only('cpp', '^allocate device d_vis_row_mask ', "the same", r'image(_\d+)?')
same.only('cpp', '^free device d_vis_', "ds41-fast makes larger ones for a longer chunk", r'image_\d+')
same.only('cpp', r'^allocate device d_(embeds|vis_(chunk_rows|embed_idx)) |'
          r'^copy-async h2d d_vis_(chunk_rows|embed_idx) |'
          r'^launch rt_vision_inject_mhc_kernel ', "NOT PORTED YET: what images put into their rows. The mover stops "
          "at such a pass, and only `traced` goes on (`Pass::send_images`)", r'image(_\d+)?')
