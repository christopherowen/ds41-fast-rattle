# `mover/src/long.rs`, `mover/src/long/` and `mover/src/tiles.rs`.
import re

LONG = 'prefill_(9000|13001|16384|36100|40000|sliced|2x9001)'
no = same.nothing
NEVER = -1

# What a launch doesn't say, from one before it: how many rows a batch has, by its keys or its packets, how many pairs
# of rows and experts a pass has, and where the ring's memory is.
rows_of, pairs_of = {}, {}

# Parts of what attention, the Engram and the experts take turns with, for up to 16388 rows.
same.name('d_o_mid_local', 'd_q_local', 16388 * 32768)
same.name('d_qr', 'd_q_local', 16388 * 36864)
same.name('d_kv_win_cur', 'd_q_local', 16388 * 39424)
same.name('d_flash_split_o', 'd_q_local', 16388 * 40448)
same.name('d_iq_packed', 'd_q_local', 16388 * 48640)
same.name('d_iw', 'd_q_local', 16388 * 50816)
same.name('d_shared_up', 'd_q_local')
same.name('d_moe_pair_out', 'd_q_local', 16388 * 20480)
# `hooks.hpp` makes both before any phase, and they have no names but these then.
same.name(f'ring_control{1053 + same.shift}', 'ring_control')
same.name(f'ring_state{1054 + same.shift}', 'ring_state')
# Each layer has both lists of these in one buffer, of 384 tiles in 128 bytes.
for layer in range(48):
    same.name(f'layers.{layer}.ffn.experts.w3_pipe_tiles', f'layers.{layer}.ffn.experts.w1_pipe_tiles', 384 * 128)

same.line(r'^(allocate device|fill) (d_pp_qkv_ag\[\d\])( 0)? 21676032', r'\1 \2\3 5136384',
          "ds41-fast has room for the queries here, which a switch gathers too")
same.only('cpp', '^fill d_rope_freqs 0 256 ', "these numbers never change, and nothing is there before them", 'start')
same.only('rust', '^(allocate device|fill) d_cqsp64_topk_phys ', "ds41-fast makes it with the first long prompt",
          'start')
same.only('rust', '^fill d_hc_fn_hilo_scratch ', "ds41-fast leaves there what was there before", 'start')
# Where our kernels say that a row has come with experts that no row can have. ds41-fast's don't look.
BROKEN = 'h_broken_row'
same.only('rust', f'^allocate pinned {BROKEN} ', "ds41-fast's kernels don't look at the experts of a row", 'start')

def at(pointer, more):
    """A place `more` bytes behind another one."""
    name, _, start = pointer.partition('+')
    return f'{name}+{int(start or 0) + more}' if int(start or 0) + more else name

# ---------------------------------------------------------------- mixes.rs
@same.launch('rt_mhc_presplit_hc_fn_f32_p21b_kernel')
def split_weights(l):
    weights, split, width = l.arguments
    assert width == '5120'
    return 'split_weights', [weights, 122880, split, 368640]

def no_bands(bands, stride, rows):
    """Whether an output of the experts has all columns together. `stride` is the rows of a block, for bands. Without
    any, no kernel reads it (ds41_prefill_mhc_opt.cuh:654, ds41_prefill_mhc_direct_ag.cuh:417). The last rank's block
    may have fewer rows than the others."""
    return bands == '0' and (int(stride) in (0, rows) or same.rank == 3 and int(stride) > rows)

@same.launch('rt_mhc_p21b_128t_kernel')
def mixes(l):
    streams, sub, after, matrix, second, second_after, second_matrix, premix, split = l[:9]
    factors, wide, offsets, _, norm, _, before, next_after, next_matrix, scratch, x, codes, scales, packed = l[9:23]
    rows, width, epsilon, whole = int(l[23]), l[24], l[25], l[26]
    assert (width, wide) == ('5120', '0')
    row = lambda pointer, each: [pointer, each * rows]
    weights = [split, 184320, factors, 3, offsets, 24, norm, 640]
    # All rows have it at the same place here, behind the packets of all ranks.
    room = ['d_q_local+268500992', int(l.grid) * 16 * 640]
    input = [*room, *row(x, 640), *row(codes, 320), *row(scales, 10), *no, 336, rows, epsilon, whole]
    l.built_in('the norm goes to all, and nothing but the norm is kept', {12: 0, 14: 0})
    l.not_read('a hint for the cache, and a place for numbers in between', 18, 27)
    mode, later, _ = l.template
    if mode == '2': l.built_in('there is nothing to add yet', dict.fromkeys(range(1, 7), 0))
    elif mode == '0': l.built_in('there is only one to add, and the router gets its input', {4: 0, 5: 0, 6: 0, 26: 1})
    if later == 'true': l.not_read('the norm comes later, and so do codes', 20, 21, 22, 27, 30)
    elif codes == '0': l.built_in('no codes, so no scales', {21: 0})
    if mode != '1': l.built_in('there are no bands', {28: 0, 29: 0})
    else: l.not_read('without bands nobody reads how many rows one has', 29)
    if mode != '0':
        l.built_in('no packets for the other ranks, and nobody asks for the size of the norm', {22: 0, 31: 0})
        l.not_read('no packets, so they have no size', 30)
    if mode == '1' and next_after == after:
        l.built_in('the next mixes take the place of these', {17: matrix})
    if l.template == ['2', 'false', 'true']:
        return 'start_layer', [*row(streams, 2560), *row(premix, 4), *weights, *row(before, 4), *row(next_after, 4),
                               *row(next_matrix, 16), *input]
    if l.template == ['1', 'false', 'true']:
        assert no_bands(l[28], l[29], rows)
        apart = [*no, *no] if next_after == after else [*row(next_after, 4), *row(next_matrix, 16)]
        return 'end_layer', [*row(streams, 2560), *row(sub, 640), *row(after, 4), *row(matrix, 16), *row(second, 640),
                             *row(second_after, 4), *row(second_matrix, 16), 640, rows, *row(premix, 4), *weights,
                             *row(before, 4), *apart, *input]
    halves = [*row(streams, 2560), *row(sub, 640), *row(after, 4), *row(matrix, 16), *row(premix, 4), *weights, *no,
              *row(before, 4), *row(next_after, 4), *row(next_matrix, 16), *room, *row(x, 640)]
    if l.template == ['0', 'false', 'true']:
        coded = [*no, *no] if codes == '0' else [*row(codes, 320), *row(scales, 10)]
        return 'between_halves', [*halves, *coded, *row(packed, 333), same.over(l[30], 16), l[31], rows, rows, epsilon]
    # ds41-fast gives this one the place of the packets, and it writes nothing there. It has a place for codes too.
    assert l.template == ['0', 'true', 'true']
    return 'between_halves_and_norm_later', [*halves, *no, *no, *no, 336, l[31], rows, rows, epsilon]

@same.launch('rt_mhc_post_update_skip_h4b_kernel')
def update_twice(l):
    streams, sub, after, matrix, second, second_after, second_matrix, rows, width, bands, stride = l.arguments
    m = int(rows)
    assert width == '5120' and no_bands(bands, stride, m)
    l.not_read('without bands nobody reads how many rows one has', 10)
    # For `deal_streams` in `same/moves.py`.
    same.block = streams, m
    return 'update_twice', [streams, 2560 * m, sub, 640 * m, after, 4 * m, matrix, 16 * m, second, 640 * m,
                            second_after, 4 * m, second_matrix, 16 * m, 640, m]

# ---------------------------------------------------------------- tiles.rs
def matrix(tiles):
    """The rows and columns of a matrix that a kernel copies in tiles."""
    words = tiles.strip('{}').split()
    return int(words[5]), int(words[3])

def scales(l, tiles, scales):
    rows, columns = matrix(tiles)
    return [scales, rows * columns // 64 // (1 if rows == int(l) else 32)]

@same.launch('rt_tma_256t_wq_a_wkv_kernel')
def mapped_two(l):
    wide = l.template[0] == '256'
    l.built_in('how the work is divided', {
        '<1>': 128 if wide else 64, '<2>': 2 if wide else 3, '<3>': 1 if wide else 2})
    x, down, keys, x_scales, down_scales, keys_scales, to, to_keys, *sizes = l.arguments
    m = int(sizes[0])
    name = {'128': 'mapped_two', '256': 'mapped_two_wide'}[l.template[0]]
    return name, [x, down, keys, x_scales, 80 * m, down_scales, 1280 * 5120 // 2048, keys_scales, 512 * 5120 // 2048,
                  to, 160 * m, to_keys, 64 * m, *sizes]

def behind_codes(codes, bytes, scales):
    """Where the scales of `codes` are. In ds41-fast `d_moe_pair_out` starts 1536 bytes for each row behind
    `d_o_mid_local`, in the middle of it. So the trace has this name for what is far in there."""
    if scales == at('d_q_local', 16388 * 20480 + bytes - 16388 * 1536): return at(codes, bytes)
    return scales

@same.launch('rt_tma_256t_dense_kernel')
def mapped_product(l):
    l.not_read('a hint for the cache', 18)
    x, w, x_scales, w_scales, to, m, n, k = l[:8]
    rows = int(m)
    if l.template[:2] == ['128', '128']:
        # A rank makes its own heads for all rows, or all heads for its own rows.
        assert n in ('8192', '32768') and k == '1280', l.arguments
        assert l[9:18] == ['0', '1280', '1280', '0', n, '0', '0', '0', '0']
        assert l.template[2:] == '64, 3, 2, true, false, true, true, true'.split(', '), l.template
        first = int(l[8])
        assert first % 8192 == 0 and first + int(n) <= 32768, l.arguments
        return 'mapped_queries', [x, w, x_scales, 20 * rows, w_scales, 32768 * 1280 // 2048, to, int(n) // 8 * rows, m,
                                  n, k, first, l[19], rows, l[20], 32]
    assert l.template == '128, 256, 128, 2, 1, true, true, false, false, false'.split(', ') and to == '0'
    l.built_in('it takes all columns, and turns nothing', {9: 0, 19: 0, 20: 0})
    # The groups are in the third dimension of the grid, and here they are in the second.
    x_blocks, high, groups = map(int, l.grid.split('x'))
    l.grid = f'{x_blocks}x{high * groups}'
    w_row, _, width, x_stride, x_group, y_stride, y_group, w_group, codes, codes_scales = l[8:18]
    assert (width, x_stride, y_stride) == ('4096', str(4096 * groups), str(1024 * groups)), l.arguments
    # Each rank has some of the eight groups, and the rows of the matrix that belong to them.
    assert int(w_row) in range(0, 8192, 1024 * groups), l.arguments
    codes_scales = behind_codes(codes, 1024 * groups * rows, codes_scales)
    return 'mapped_codes', [x, w, x_scales, 64 * groups * rows, w_scales, 8192 * 4096 // 2048, codes,
                            256 * groups * rows, codes_scales, 32 * groups * rows, m, n, k, w_row, x_stride, x_group,
                            y_stride, y_group, w_group, high]

@same.launch('rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel')
def mapped_sum(l):
    x, w, x_scales, w_scales, to, m, *sizes = l.arguments
    x_scales = behind_codes(x.strip('{}').split()[0], int(sizes[4]) * int(m), x_scales)
    return 'mapped_sum', [x, w, x_scales, 128 * int(m), w_scales, 5120 * 8192 // 2048, to, 640 * int(m), m, *sizes]

# ---------------------------------------------------------------- attention.rs
@same.launch('rt_kv_win_norm_rope_mxfp8_emit_kernel')
def norm_and_pack(l):
    x, norm, is_bf16, positions, speeds, packed, first, rows, epsilon = l.arguments
    m = int(rows)
    assert (is_bf16, first) == ('1', '0')
    return 'norm_and_pack', [x, 64 * m, *no, norm, 512, positions, m, speeds, 32, packed, 33 * m, m, epsilon]

@same.launch('rt_swa_boundary_scatter_mxfp8_kernel')
def place_edges(l):
    if l[2] == '0': l.not_read('the first rank has nothing before its rows', 4)
    edges, all, rank, rows, stride = l.arguments
    rows_of[all] = int(rows)
    # Those before the own rows, and those at the end of the batch, if the rank doesn't have them itself.
    before, end = int(rank) * int(stride), int(rows)
    edge = lambda last: [at(all, (last - 128) * 528), 128 * 33]
    return 'place_edges', [edges, 4 * 128 * 33, *(no if rank == '0' else edge(before)),
                           *(no if rank == '3' else edge(end)), rank]

@same.launch('rt_prefill_cqsp64_inv_rope_table_kernel')
def turns(l):
    positions, speeds, table, rows, copies = l.arguments
    return 'turns', [positions, rows, speeds, 32, table, 4096 * int(rows), copies]

@same.launch('rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel')
def attend(l):
    each, _, _, early, turns = l.template
    assert (int(l[18]) >= 0) == (int(l[19]) > 0) == (each != '0'), 'a layer that reads entries has a ratio'
    l.not_read('it only asks whether there is one', 18, 19)
    l.built_in('it makes codes, and the window is in codes too', {'<1>': 1, '<2>': 'false', 21: 0})
    if each == '0': l.not_read('this layer reads no entries', 4)
    queries, keys, ring, entries, found, counts, slots, positions, sinks, are_bf16, turn, out, codes, scales = l[:14]
    scale, rows, layer, layers, _, _, origin, _ = l[14:]
    m = int(rows)
    assert (are_bf16, turn, out, turns) == ('0', '1', '0', 'false')
    name = {('0', 'true'): 'attend_window', ('1', 'true'): 'attend_rows_early', ('4', 'false'): 'attend_rows'}[each, early]
    assert (entries == '0') == (name == 'attend_window')
    chosen = [*no, *no] if entries == '0' else [entries, ALL_ENTRIES, found, 512 * m]
    return name, [queries, 4096 * m, keys, rows_of.get(keys, '~'), *no, ring, ALL_KEYS, *chosen, counts, m, slots, m,
                  positions, m, sinks, 64, *no, 1, *no, codes, 2048 * m, scales, 64 * m, scale, layer, layers, origin]

# What the slots have room for: keys in 16 bytes, and entries in 288.
ALL_KEYS, ALL_ENTRIES = 40 * 64 * 128 * 64, '~'

@same.launch('rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel')
def commit_window(l):
    # The blocks are in the second dimension there, for no reason.
    keys, slots, positions, ring, rows, layer, layers = l.arguments
    assert l.grid == '1x128'
    l.grid = '128'
    return 'commit_window', [keys, 132 * int(rows), slots, rows, positions, rows, ring, ALL_KEYS, rows, layer, layers]

# ---------------------------------------------------------------- experts.rs
@same.launch('rt_prefill_bf16_64x128_k64_opt_kernel')
def project_scores_of_norm(l):
    x, gate, scores, rows, experts, width, one, _, more = l.arguments
    m = int(rows)
    l.built_in('no row has a scale of its own', {7: 0})
    if l.template[1] == '0': return same.wide_product(l)
    assert (l.template[:2], experts, width, one) == (['false', '2'], '384', '5120', '0x3f800000')
    if l.template[2] == 'false':
        l.built_in('it only makes scores', {'8.*': 0})
        return 'project_scores', [x, 640 * m, gate, 640 * 384, scores, 192 * m, m, 384, 80]
    # A null pointer looks like two zeros.
    norm, inverses, *coded, packed, stride, gap = more.strip('{}').split()
    assert gap == '0' and (packed != '0' or stride == '0')
    assert coded[2:] == ['0'] * len(coded[2:]), more
    if coded == ['0'] * 4: coded = [*no, *no]
    else: coded = [coded[0], 640 * m, coded[1], 160 * m]
    return 'project_scores_of_norm', [x, 640 * m, gate, 640 * 384, scores, 192 * m, norm, 640, inverses, m, *coded,
                                      packed, int(stride) // 8 * m, stride]

@same.launch('rt_prefill_p39e_router_packed_kernel')
def pick_and_pack_experts(l):
    scores, bias, is_bf16, ids, weights, rows, packed = l.arguments
    m = int(rows)
    assert is_bf16 == '0'
    return 'pick_and_pack_experts', [scores, 384 * m, bias, 384, *no, ids, 6 * m, weights, 6 * m, m, packed, 1344 * m,
                                     *no]

@same.launch('rt_prefill_shared_w1w3_128x64_k64_s3_kernel')
def project_shared(l):
    x, x_scales, w1, s1, w3, s3, codes, scales, rows, columns, width, stride, scales_stride = l.arguments
    m = int(rows)
    assert (columns, width) == ('576', '5120')
    if (stride, scales_stride) == ('0', '0'):
        return 'project_shared', [x, 320 * m, x_scales, 80 * m, w1, 184320, s1, 1440, w3, 184320, s3, 1440, codes,
                                  36 * m, scales, 18 * m, m, 576, 80, 80, 80]
    assert (stride, scales_stride) == ('5376', '5376')
    return 'project_shared', [x, 336 * m, x_scales, (5376 * m - 5120) // 2, w1, 184320, s1, 1440, w3, 184320, s3, 1440,
                              codes, 36 * m, scales, 18 * m, m, 576, 80, 84, 2688]

@same.launch('rt_moe_pack_csr_hist_ab_packed_kernel')
def count_two(l):
    a, of_a, b, of_b, stride, ids, *counts = l.arguments
    counts_a, counts_b = map(behind_nothing, counts)
    return 'count_two', [a, int(of_a) * 224, b, int(of_b) * 224, counts_a, 18432, counts_b, 18432, BROKEN, 1, of_a, of_b,
                         same.over(stride, 4), same.over(ids, 4)]

@same.launch('rt_moe_pack_csr_scan_ab_kernel')
def scan_two(l):
    l.not_read('these lists are for another kernel, and no launch here reads them', 13, 14, 15)
    l.built_in('it only lists tiles of 96 rows', {'<1>': 'ds41::prefill_w1w3_p24d::CsrWork96T<576>'})
    l.not_read('they are for tiles of other sizes, and there are none', '12.5', '12.7')
    counts_a, counts_b, active, starts, middles, actives, tile, room, experts, firsts, tiles, counters, work = l[:13]
    items, made, columns, most, whole, _, group, _ = work.strip('{}').split()
    counts_a, counts_b = behind_nothing(counts_a), behind_nothing(counts_b)
    # The last word says how tasks of other sizes are made. This list has none of these.
    assert l.template[0] == 'false' and (whole, group) == ('0', '1')
    return 'scan_two', [counts_a, 18432, counts_b, 18432, active, 384, starts, 385, middles, 385, actives, 1,
                        experts, room, firsts, room, tiles, 1, *no, *no, *no, counters, 32, items, most, made, 1,
                        tile, columns, 0, 0, group, 0]

@same.launch('rt_moe_pack_csr_scatter_ab_packed_kernel')
def place_two(l):
    l.built_in('nobody asks which pairs a row has', {12: 0})
    a, of_a, b, of_b, first, stride, ids, shares, at_a, at_b, tokens, weights, _, slots = l.arguments
    a_words, b_words, pairs = int(of_a) * 224, int(of_b) * 224, int(of_a) + int(of_b)
    pairs_of['pass'] = pairs
    at_a, at_b = behind_nothing(at_a), behind_nothing(at_b)
    return 'place_two', [a, a_words, a, a_words, b, b_words, b, b_words, at_a, 18432, at_b, 18432, tokens, pairs,
                         weights, pairs, slots, pairs, of_a, 0, of_b, first,
                         *(same.over(n, 4) for n in (stride, ids, shares))]

@same.launch('rt_moe_build_tiles_seq_kernel')
def list_tiles_in_order(l):
    starts, actives, tile, room, experts, firsts, tiles, counters, ends = l.arguments
    if ends == '0': ends = at(starts, 4)
    return 'list_tiles_in_order', [starts, 384, ends, 384, actives, 1, experts, room, firsts, room, tiles, 1,
                                   counters, 32, tile]

@same.launch('rt_prefill_moe_w1w3_p24d_384t_kernel')
def up_96(l):
    l.not_read('each expert has a description of its own, so nobody reads the one for all', '0.*', '1.*')
    assert l.template[::2] == ['false', 'false']
    return up_tiled(l, f'up_{l.template[1]}')

@same.launch('rt_prefill_moe_w1w3_p24d_ws_kernel')
def up_team(l):
    l.not_read('each expert has a description of its own, so nobody reads the one for all', '0.*', '1.*')
    assert l.template == ['false', 'false', 'false']
    return up_tiled(l, 'up_team', 0)

def up_tiled(l, name, *more):
    # The two descriptions are for weights that lie one behind the other, which no pack has.
    x, x_scales, rows, shares, starts, active, w1, s1, r1, w3, s3, r3, codes, scales, width, inner = l[2:18]
    tasks, count, second, first, stride, _ = l[18:]
    l.built_in('the input is not in four parts', {'23.*': 0})
    pairs, wide = pairs_of['pass'], name in ('up_96', 'up_team')
    assert (width, inner) == ('5120', '576')
    of = lambda *tables: [each for table in tables for each in (table, 384)]
    if second == '0':
        assert (first, stride) == ('0', '0')
        input = [x, 320 * (pairs // 6), *no, *no, *no, x_scales, 10 * (pairs // 6), u32s(NEVER, NEVER, NEVER), 320]
    else:
        assert (wide, stride, x_scales) == (True, '5376', at(x, 5120))
        input = [x, 336 * int(first), second, 56 * pairs - 336 * int(first), *no, *no, *no,
                 u32s(first, NEVER, NEVER), 336]
    return name, [*input, rows, pairs, shares, pairs, starts, 385, active, 384, *of(w1, s1, r1, w3, s3, r3), 0, codes,
                  36 * pairs, scales, 18 * pairs, inner, tasks, 24576 if wide else 1152, count, 1, *more]

@same.launch('rt_p24d_build_work_96_kernel')
def list_tiles_of_96(l):
    if l[7] == '0': l.built_in('without tiles of other sizes there are no lists of them', {9: 0, 10: 0, 11: 0})
    starts, actives, columns, most, whole, tasks, made, sized, cutoff, *few, group, mixed = l.arguments
    few, few_made, counter = few
    lists = [few, 384, few_made, 1, counter, 1] if sized == '1' else [*no, *no, *no]
    return 'list_tiles_of_96', [starts, 385, actives, 1, tasks, most, made, 1, *lists, columns, whole, sized, cutoff,
                                group, mixed]

def u32s(*numbers): return '{' + ' '.join(map(str, numbers)) + '}'

@same.launch('rt_prefill_moe_w1w3_pipe_kernel')
def up_by_sm(l):
    w1_maps, w3_maps, x, rows, shares, starts, active, w1, w3, s1, r1, s3, r3, codes, scales, tasks, count, next = \
        l.arguments
    a, b, c, d, first, end, last, stride = x.strip('{}').split()
    m, pairs = int(end), 6 * int(end)
    assert (b, c, last, stride) == (c, d, end, '5376')
    of = lambda *tables: [each for table in tables for each in (table, 384)]
    return 'up_by_sm', [*of(w1_maps, w3_maps), a, 336 * int(first), b, 336 * (m - int(first)), *no, *no,
                        u32s(first, NEVER, NEVER), 336, rows, pairs, shares, pairs, starts, 385, active, 384,
                        *of(w1, w3, s1, r1, s3, r3), codes, 36 * pairs, scales, 18 * pairs, tasks, 24575, count, 1,
                        next, 1]

# ---------------------------------------------------------------- rows that the ranks share
@same.launch('rt_sp_unpack_moe_ag_kernel')
def unpack_activations(l):
    l.built_in('a block does many rows there', {'grid': 96})
    packed, codes, scales, ids, shares, rows, stride, rank, words = l.arguments
    # Every block does many rows there, one after the other. There is one for each 256 words here.
    m, l.grid = int(rows), str(-(-int(rows) * int(words) // 256))
    pairs_of['pass'] = 6 * m
    return 'unpack_activations', [packed, int(words) * m, codes, 320 * m, scales, 10 * m, ids, 6 * m, shares, 6 * m,
                                  BROKEN, 1, m, words, stride, rank]

@same.launch('rt_cyclic4_unpack_moe_ag_kernel')
def unpack_routed(l):
    l.built_in('a block does many rows there', {'grid': 96})
    packed, codes, scales, ids, shares, first, rows, stride = l.arguments
    # There is a block for each row here.
    m, l.grid = int(rows), rows
    pairs_of['pass'] = 6 * m
    return 'unpack_routed', [packed, 4 * int(stride) * 333, codes, 320 * m, scales, 10 * m, ids, 6 * m, shares, 6 * m,
                             BROKEN, 1, first, m, stride]

def behind_nothing(place):
    """`d_moe_pair_out` also has these there. Here they have the buffer for themselves, from its start."""
    name, _, start = place.partition('+')
    if name != 'd_q_local' and not same.checks: return place
    assert name == 'd_q_local' and int(start) >= 16388 * 20480, place
    return at(name, int(start) - 16388 * 20480)

@same.launch('rt_ced_w2_direct_mr_p24b_kernel')
def down_32_by_64(l):
    l.not_read('it adds the shared part itself, so nobody asks whether it is there', 20)
    l.built_in('nothing outlives a task, and no layer is in parts', {25: 0, '26.5': 0})
    x, x_scales, rows, slots, starts, active, experts, firsts, tiles, w, s, r, outside, band, turns, own = l[:16]
    next, width, band_from, stride, _, state, which, own_rows, first, _, shared, *rest = l[16:]
    shared_x, shared_xs, shared_w, shared_ws, m, _ = shared.strip('{}').split()
    m, q, pairs, stride, band = int(m), int(own_rows), pairs_of['pass'], int(stride), behind_nothing(band)
    assert l.template == ['576', '2', '2', 'true', 'true', 'true'] and (outside, set(rest)) == ('0', {'0'})
    of = lambda *tables: [each for table in tables for each in (table, 384)]
    return 'down_32_by_64', [
        x, 36 * pairs, x_scales, 9 * pairs, rows, pairs, slots, pairs, starts, 385, active, 384, experts, 4096, firsts,
        4096, tiles, 1, *of(w, s, r), *no, 1, band, m * stride // 4, turns, m * stride // 64, own, q * stride // 4,
        next, 1, width, band_from, stride, u32s(q, 0, 0, 0, first), at(state, RESERVED), 3, which, 'ring_control',
        same.ring_bytes // 16, 64, 1, shared_x, 36 * m, shared_xs, 9 * m, shared_w, 184320, shared_ws, 1440]

# ---------------------------------------------------------------- bands.rs
@same.launch('rt_prefill_moe_w2_p24a_kernel')
def down(l):
    l.built_in('it takes all experts, and adds the shared part itself', {'<7>': 'false', 34: 0})
    l.not_read('it is only for a part of the experts, and is false otherwise', 22)
    l.not_read('it is of a type without members, so its byte says nothing', 42)
    x, x_scales, rows, slots, starts, active, experts, firsts, tiles, w, s, r, outside, band, turns, own = l[:16]
    next, width, first_tile, count, stride, band_from, _, group, state, which, own_rows, split, a, b = l[16:30]
    ends, first_row, m, turn, _, shared_x, shared_xs, shared_w, shared_ws, shared_rows, *rest = l[30:]
    m, q, one_fence, band = int(m), int(own_rows), l.template[6], behind_nothing(band)
    assert l.template[:6] == ['true', 'true', 'false', 'false', 'ds41::runtime::P24aRawTx', 'false']
    far, keep, _ = rest
    assert (outside, turn, int(shared_rows), far) == ('0', '-1', m, '0')
    of = lambda *tables: [each for table in tables for each in (table, 384)]
    # An expert ends where the next one starts, or where another list says.
    starts_to, ends = (385, [*no]) if ends == '0' else (384, [ends, 384])
    pairs = pairs_of['pass']
    return 'down', [
        x, 36 * pairs, x_scales, 9 * pairs, rows, pairs, slots, pairs, starts, starts_to, *ends, active, 384,
        experts, 4096, firsts, 4096, tiles, 1, *of(w, s, r), *no, 0, 0, band, m * int(group) * 64, turns,
        m * int(group),
        own, q * int(stride) // 4, 0, next, 1, first_tile, count, group, width, stride, band_from, first_row,
        u32s(q, split, a, b, NEVER), at(state, RESERVED), 3, which, 'ring_control',
        same.ring_bytes // 16, 0, 0, 0, 0, keep, 0, int(one_fence == 'true'), 0, 0, 1, shared_x, 36 * m,
        shared_xs, 9 * m, shared_w, 184320, shared_ws, 1440, 0, *no, *no]
RESERVED = 256
