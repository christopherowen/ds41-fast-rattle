# `mover/src/layers/attention.rs`, `mover/src/layers/attention/` and `mover/src/products.rs`.
import re

no = same.nothing
# What a slot has room for: keys in 16 bytes, entries, the index's keys, and the pages of all slots.
RING, ENTRIES, KEYS, PAGES = 40 * 64 * 128 * 64, '~', '~', 64 * 4 * 16384
# The scores of 16 rows for the longest text, and the bins and the ties of each.
SCORES, BINS, TIES = 16 * 1048576, 2048, 4096
JOINED = 8192

# What attention has in turns in one buffer, for up to 16388 rows. `same/long.py` has more of these.
same.name('d_o_local', 'd_q_local', 16388 * 16384)
same.name('d_comp_ckv', 'd_q_local', 16388 * 40448)
same.name('d_comp_cscore', 'd_q_local', 16388 * 42496)
same.name('d_comp_latent', 'd_q_local', 16388 * 44544)
same.name('d_iq', 'd_q_local', 16388 * 40448)
same.name('d_flash_split_ml', 'd_q_local', 16388 * 40448 + 37748736)
same.name('d_lctx_ord_scores', 'd_q_local', 16388 * 50944)
same.name('d_lctx_blk_max', 'd_q_local', 16388 * 50944 + 4 * SCORES)

# At the end of a pass ds41-fast waits for the streams beside `stream`, whether they have done anything since.
same.waited('ev_aux_idle|ev_slice_join_(comm|mhc)', "the stream has waited for the last of that work before")

same.line(r'^((allocate device|fill) d_topk_phys( 0)?) 786432\b', r'\1 393216', "a decode pass has 192 rows at most")
same.line(r'^((allocate device|fill) d_mhc_shard_grp_ctr( 0)?) 128\b', r'\1 36',
          "ds41-fast has room for more than the nine counters")

# Long prompts have these words of a pass behind each other, each for as many rows as there is room for.
same.name('d_comp_pair_even', 'd_pass', 4 * 65600)
same.name('d_comp_save_even', 'd_pass', 5 * 65600)

def two(l):
    """The numbers of a grid. If the second one is 1, the trace doesn't say it."""
    return [*map(int, l.grid.split('x')), 1, 1][:3]

# ---------------------------------------------------------------- whole.rs and back.rs
# `same/experts.py` has the rule for this kernel and leaves what attention does with it to this function.
def narrow_product(l):
    a, sa, b, sb, d, sd, out, more, codes, scales, *rest = l[0].strip('{}').split()
    if l.template[0][-1] == '0':
        *zeros, m, n, more_n, k, k_2, groups = rest[:12]
        assert set(zeros + rest[12:]) == {'0'} and k == k_2 and int(groups) * 32 == int(k), l.arguments
        l.built_in('it makes no codes', {'0.8': 0, '0.9': 0})
        m, n, more_n, k = map(int, (m, n, more_n, k))
        return 'project_twice_narrow', [a, m * k // 16, sa, m * k // 64, b, n * k // 16, sb, n * k // 2048, out,
                                        m * n // 8, d, more_n * k // 16, sd, more_n * k // 2048, more, m * more_n // 8,
                                        m, n, more_n, k // 64]
    assert l.template == ['(ds41::prefill_attn_opt::NarrowOut)1'], l.template
    l.built_in('it makes codes of one matrix', {f'0.{word}': 0 for word in range(4, 12)})
    l.not_read('the gap behind the last number', '0.29')
    # A null pointer looks like two zeros.
    _, _, codes, scales, *zeros, m, n, more_n, k, x_stride, steps, x_group, y_stride, y_group, first, w_group, _ = rest
    assert set(zeros + [more_n]) == {'0'} and (n, int(steps) * 32) == ('1024', int(x_stride)), l.arguments
    m, k, x_stride, x_group, y_stride = map(int, (m, k, x_stride, x_group, y_stride))
    across, high, groups = two(l)
    l.grid = f'{across * high}x{groups}'
    return 'project_groups_narrow', [
        a, m * x_stride // 16, sa, m * x_stride // 64, b, JOINED * 4096 // 16, sb, JOINED * 4096 // 2048, codes,
        m * y_stride // 4, scales, m * y_stride // 32, m, same.over(k, 64), same.over(x_stride, 64),
        same.over(x_group, 64), y_stride, y_group,        first, w_group]

same.narrow_product = narrow_product

@same.launch('rt_prefill_mxfp8_128x128_k64_s3_kernel')
def tiled_product(l):
    n, k = l[6], l[7]
    l.built_in('it takes all columns, and is no hint for the cache', {9: 0, 18: 0})
    one_group = {10: k, 11: k, 12: 0, 13: n, 14: 0, 15: 0, 16: 0, 17: 0}
    a, sa, b, sb, out, m, n, k, first, w_column, w_columns, x_stride, x_group, y_stride, y_group, w_group = l[:16]
    codes, scales, _, positions, speeds, d, sd, more, more_n = l[16:]
    m, n, k = map(int, (m, n, k))
    if l.template == ['true', 'false', 'false', 'true', 'false']:
        l.built_in('one group, and no positions', {8: 0, **one_group, 19: 0, 20: 0})
        more_n = int(more_n)
        return 'project_twice', [a, m * k // 16, sa, m * k // 64, b, n * k // 16, sb, n * k // 2048, out, m * n // 8, d,
                                 more_n * k // 16, sd, more_n * k // 2048, more, m * more_n // 8, m, n, more_n, k // 64]
    if l.template == ['true', 'false', 'true', 'false', 'false']:
        l.built_in('one group, and no second matrix', {**one_group, 21: 0, 22: 0, 23: 0, 24: 0})
        whole = 32768
        return 'project_queries', [a, m * k // 16, sa, m * k // 64, b, whole * k // 16, sb, whole * k // 2048, out,
                                   m * n // 8, positions, m, speeds, 32, n, k // 64, first]
    assert l.template[:4] == ['true', 'true', 'false', 'false'], l.template
    l.built_in('it makes codes, with no positions and no second matrix', {
        4: 0, 10: 4096, **dict.fromkeys(range(19, 25), 0)})
    across, high, groups = two(l)
    l.grid = f'{across * high}x{groups}'
    whole = 8192 * 4096
    assert l.template[4] == 'false'
    return 'project_groups', [
        a, m * int(x_stride) // 16, sa, m * int(x_stride) // 64, b, whole // 16, sb, whole // 2048, codes,
        m * int(y_stride) // 4, scales, m * int(y_stride) // 32, m, n, same.over(k, 64), same.over(x_stride, 64),
        same.over(x_group, 64), y_stride, y_group, first, w_group]

@same.launch('rt_kv_win_norm_rope_fp8qdq_kernel')
def norm_window(l):
    x, norm, is_bf16, positions, speeds, rows, epsilon = l.arguments
    assert is_bf16 == '1'
    return 'norm_window', [x, 64 * int(rows), *no, norm, 512, positions, rows, speeds, 32, rows, epsilon]

@same.launch('rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel')
def norm_to_fp8(l):
    x, norm, is_bf16, codes, scales, rows, width, epsilon = l.arguments
    m = int(rows)
    assert (is_bf16, width) == ('1', '1280')
    name = {'false': 'norm_to_fp8', 'true': 'norm_and_fp8'}[l.template[0]]
    return name, [x, 160 * m, *no, norm, 1280, codes, 320 * m, scales, 40 * m, m, epsilon]

@same.launch('rt_p15k_csa2_flash_attn_opt_kernel')
def attend_sixteen(l):
    reads = l[22] != '-1'
    assert reads == (l[23] != '0'), 'a layer that reads entries has a ratio'
    l.not_read('it only asks whether there is one', 23)
    if not reads: l.not_read('this layer reads no entries', 4, 5, 6, 26)
    queries, keys, ring, before, entries, pages, tops, counts, slots, positions, sink, is_f32, speeds, wide = l[:14]
    codes, scales, scale, rows, heads, first_head, layer, layers, source, _, most, origin, found = l[14:]
    m, reads = int(rows), source != '-1'
    assert (is_f32, wide, heads) == ('0', '0', '16')
    return 'attend_sixteen', [
        queries, 1024 * m, keys, '~', ring, RING, *(no if before == '0' else (before, 128 * m)),
        *(entries, ENTRIES, pages, PAGES, tops, 512 * m) * reads, *(no * 3) * (not reads),
        *(no if found == '0' or not reads else (found, 512 * m)), counts, m, slots, m, positions, m, sink, 64, *no,
        speeds, 32, *no, codes, 512 * m, scales, 16 * m, scale, heads, first_head, layer, layers,
        source if reads else 0, most, origin]

@same.launch('rt_prefill_kv_win_ring_commit_contig_kernel')
def keep_window(l):
    keys, slots, positions, ring, rows, layer, layers = l.arguments
    assert l.grid == '1x128'
    l.grid = '128'
    return 'keep_window', [keys, 64 * int(rows), slots, rows, positions, rows, ring, RING, rows, layer, layers]

@same.launch('rt_kv_win_ring_commit_kernel')
def commit_window_of_some(l):
    keys, slots, positions, ring, rows, layer, layers, ordered = l.arguments
    return 'commit_bf16_window', [keys, 512 * int(rows), slots, rows, positions, rows, ring, RING * 8, rows, layer,
                                  layers, ordered]

# ---------------------------------------------------------------- products.rs
# The scales of the matrices in tiles have no names there. The recorder numbers what has none, so a new buffer shifts
# these. Rank 0 alone has one for rows of logits before them, and sorted memory takes some too.
less = int(same.rank != 0) - same.shift
TILED = {1316: '2.attn.indexer.wq_b', 1347: '8.attn.indexer.wq_b', 1378: '14.attn.indexer.wq_b',
         1410: '20.attn.indexer.wq_b', 1431: '24.attn.indexer.wq_b', 1452: '28.attn.indexer.wq_b',
         1473: '32.attn.indexer.wq_b', 1494: '36.attn.indexer.wq_b', 1312: '1.engram.wkv', 1381: '14.engram.wkv'}
for number, name in TILED.items(): same.name(f'device{number - less}', f'layers.{name}.scale.tiles')
same.name(f'device{1300 - less}', 'd_large_room')
same.name(f'device{1301 - less}', 'd_large_scales')
same.line(r'^(allocate device d_large_scales) 2621440$', r'\1 442368', "a rank never has so many rows of a prompt")

def tile_scales(l, each):
    scales, tiled, rows, blocks, whole, tiles = l.arguments
    return 'tile_scales', [scales, int(rows) // each * int(blocks), tiled, int(whole) * int(tiles), rows, blocks, tiles,
                           each]

@same.launch('sb_swizzle_sfa_kernel')
def tile_scales_of_rows(l): return tile_scales(l, 1)

@same.launch('sb_swizzle_sfb_blk32_kernel')
def tile_scales_of_a_matrix(l): return tile_scales(l, 32)

same.only('cpp', r'^launch sb_swizzle_sfb_blk32_kernel .*\.(attn\.w\w+|shared_experts\.w\d)\.scale(\+\d+)?, ',
          "cuBLASLt never multiplies with these, since prompts of so many rows have other kernels", 'start')
for side, ours in ('cpp', 'sb_swizzle_sfa_kernel'), ('rust', r'tile_scales .*\(d_act_scale'):
    same.only(side, f'^(multiply |launch {ours})',
              "ds41-fast multiplies something once with counts of rows that it has chosen before, and the mover once "
              "for each way that cuBLASLt has for the rows of prompts", 'start')

# ---------------------------------------------------------------- shared.rs
@same.launch('rt_cyclic4_extract_meta_kernel')
def share_meta(l):
    slots, positions, own_slots, own_positions, first, rank, own = l.arguments
    return 'share_meta', [slots, '~', positions, '~', own_slots, own, own_positions, own, first, rank]

@same.launch('rt_cyclic4_unpack_kv_mxfp8_kernel')
def unpack_rows(l):
    packed, rows, first, m, each = l.arguments
    return 'unpack_rows', [packed, 4 * int(each) * 33, rows, int(m) * 33, first, each, 33]

@same.launch('rt_cyclic4_pack_idx_topk_kernel')
def pack_best(l):
    tops, counts, packed, own = l.arguments
    return 'pack_best', [tops, 128 * int(own), counts, own, packed, 129 * int(own)]

@same.launch('rt_cyclic4_unpack_idx_topk_kernel')
def unpack_best(l):
    packed, tops, counts, first, rows, each = l.arguments
    return 'unpack_best', [packed, 516 * int(each), tops, 128 * int(rows), counts, rows, first, each]

@same.launch('rt_cyclic4_unpack_i32_rows_kernel')
def unpack_word_rows(l):
    packed, words, first, rows, each, width = l.arguments
    # For `share_candidates`, which reads these counts from some row on.
    if width == '1': told['counts'] = words, int(rows)
    return 'unpack_word_rows', [packed, 4 * int(each) * int(width), words, int(rows) * int(width), first, each, width]

told = {}

@same.launch('rt_cyclic4_gather_cand_kernel')
def share_candidates(l):
    blocks, counts, own_blocks, own_counts, first, rank, rows, width = l.arguments
    (name, start), (of, at), m = place(counts), place(told['counts'][0]), told['counts'][1]
    left = m - (start - at) // 4
    assert (name, width) == (of, '2048') and 0 < left <= m, l.arguments
    return 'share_candidates', [blocks, 2048 * left, counts, left, own_blocks, 2048 * int(rows), own_counts, rows,
                                first, rank]

def place(pointer):
    name, _, start = pointer.partition('+')
    return name, int(start or 0)

@same.launch('rt_prefill_csa2_flash_attn_cqsp64_kernel')
def attend_full(l):
    reads = l[21] != '-1'
    assert reads == (l[22] != '0'), 'a layer that reads entries has a ratio'
    l.not_read('it only asks whether there is one', 22)
    finds = reads and l[25] != '0'
    l.built_in('a block has one row, and makes codes', {'<0>': 1, '<1>': 'false', '<2>': str(finds).lower()})
    if not reads: l.not_read('this layer reads no entries', 5, 6, 7, 25)
    elif finds: l.not_read('it gets the rows of the entries, and not their numbers', 7)
    queries, keys, wide, ring, before, entries, pages, tops, counts, slots, positions, sink, is_f32, turn, out = l[:15]
    codes, scales, scale, rows, layer, layers, source, ratio, most, origin, found = l[15:]
    m, reads = int(rows), source != '-1'
    assert (wide, is_f32, turn, out) == ('0', '0', '1', '0')
    name = 'attend_full' if found != '0' and reads else 'attend_full_by_page'
    given = found if name == 'attend_full' else tops
    return name, [
        queries, 4096 * m, keys, '~', *no, ring, RING, *(no if before == '0' else (before, 128 * m)),
        *((entries, ENTRIES, pages, PAGES, given, 512 * m) if reads else no * 3), counts, m, slots, m, positions, m,
        sink, 64, *no, 'true', *no, codes, 2048 * m, scales, 64 * m, scale, layer, layers, source if reads else 0, most,
        origin, 1]

@same.launch('rt_kv_win_mxfp8_dequant_to_bf16_kernel')
def unpack_window(l):
    packed, rows, m = l.arguments
    return 'unpack_window', [packed, 33 * int(m), rows, 64 * int(m), m]

@same.launch('rt_prefill_wob_canon4_128x128_persist_2cta_kernel')
def sum_in_slab(l):
    x, x_scales, w, w_scales, out, slab, m, n, *sizes = l.arguments
    rows = int(m)
    return 'sum_in_slab', [x, 512 * rows, x_scales, 128 * rows, w, 5120 * 512, w_scales, 160 * 128, out,
                           640 * rows, slab, int(l.grid) * 2 * 128 * 128, m, n, *sizes]

@same.launch('rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel')
def norm_and_pack_row(l):
    keys, norm, is_bf16, positions, speeds, codes, scales, packed, rows, epsilon = l.arguments
    m = int(rows)
    assert is_bf16 == '1'
    return 'norm_and_pack_row', [keys, 64 * m, *no, norm, 512, positions, m, speeds, 32, codes, 80 * m, scales, 5 * m,
                                 packed, 116 * m, m, epsilon]

@same.launch('rt_p15k_sp_unpack_qkv_ag_mxfp8_kernel')
def unpack_other_ranks(l):
    packed, codes, scales, keys, rows, each, rank = l.arguments
    m = int(rows)
    return 'unpack_other_ranks', [packed, 464 * int(each), codes, 80 * m, scales, 5 * m, keys, 128 * m, m, each, rank]

@same.launch('rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel')
def unpack_all_ranks(l):
    packed, codes, scales, keys, first, rows, skipped, each = l.arguments
    m, kept = int(rows), int(rows) - int(skipped)
    return 'unpack_all_ranks', [packed, 464 * int(each), codes, 80 * kept, scales, 5 * kept, keys, 128 * m, first, m,
                                skipped, each]

@same.launch('rt_p15k_wo_a_quant_sp_a2a_kernel')
def send_middle(l):
    x, x_scales, w, w_scales, sent, m, room, n, k, stride, group, row, w_group, first, each = l.arguments
    across, high, groups = two(l)
    l.grid = f'{across}x{high * groups}'
    rows = int(m)
    return 'send_middle', [x, 512 * rows, x_scales, 128 * rows, w, 8192 * 256, w_scales, 256 * 64, sent,
                           132 * int(room), m, room, n, k, stride, group, row, w_group, first, each, high]

@same.launch('rt_p15k_wo_b_sp_a2a_64x128_k128_kernel')
def sum_of_ranks(l):
    sent, w, w_scales, out, rows, each, n = l.arguments
    return 'sum_of_ranks', [sent, 528 * int(each), w, 5120 * 512, w_scales, 160 * 64, out, 640 * int(rows), rows, each,
                            n, l.template[0]]

# ---------------------------------------------------------------- entries.rs
@same.launch('rt_linear_bf16_mma_large_kernel')
def linear(l):
    small = l.template[2] == '32'
    l.built_in('how the work is divided', {'<4>': 2 if small else 4, '<5>': 4 if small else 2})
    x, w, to, rows, columns, width, scale, chance = l.arguments
    assert (l.template[1], width, chance) == ('0', '5120', '0')
    m, n, is_bf16 = int(rows), int(columns), l.template[0] == 'true'
    name = f'linear_{l.template[2]}x{l.template[3]}' + '_bf16' * is_bf16
    return name, [x, 640 * m, w, 640 * n, to, m * n, rows, columns, scale]

@same.launch('rt_linear_bf16_tc_decode_kernel')
def linear_few(l):
    x, w, to, rows, columns, width, scale, chance = l.arguments
    is_bf16, wide, tiles = l.template
    assert (wide, width, chance) == ('0', '5120', '0')
    m, n = int(rows), int(columns)
    return f'decode_{16 * int(tiles)}' + '_bf16' * (is_bf16 == 'true'), [x, 640 * m, w, 640 * n, to, m * n, rows,
                                                                          columns, scale]

# `same/long.py` has the rule for this kernel and leaves what attention does with it to this function.
def wide_product(l):
    x, w, to, rows, columns, width, one, chance, more = l.arguments
    assert (l.template[2], width, one, chance, is_all_zero(more)) == ('false', '5120', '0x3f800000', '0', True)
    m, n = int(rows), int(columns)
    return {'false': 'project_wide', 'true': 'project_narrow'}[l.template[0]], [
        x, 640 * m, w, 640 * n, to, m * n // 2, m, n, 80, one]

def is_all_zero(struct):
    return set(struct.strip('{}').split()) == {'0'}

same.wide_product = wide_product

@same.launch('rt_linear_dense_kernel')
def linear_any(l):
    x, w, is_bf16, to, rows, columns, width, scale = l.arguments
    m, n = int(rows), int(columns)
    assert is_bf16 == '1' and l.template == ['false']
    assert width == '5120'
    return 'linear_any', [x, 640 * m, w, 640 * n, *no, to, m * n, rows, columns, scale]

@same.launch('rt_csa2_build_pairs_kernel')
def pair_tokens(l):
    slots, positions, even, waits, rows = l.arguments
    return 'pair_tokens', [slots, rows, positions, rows, even, rows, waits, rows]

CARRY, WAITING = 64 * 3 * 512, 64 * 3

# The number of `prefill_sliced` in ds41-fast, which depends on how many passes come before it.
SLICED = 16

def number_of(number):
    """The number of a pass. The mover counts each of the three pieces of `prefill_sliced`. That can't blame a wrong
    slot: each slot has its own word for the last pass that wrote something bad, and one for the last pass that doesn't
    count any more. Both come from the mover's own count, which only grows (`faults.rs`)."""
    number = int(number)
    return '~' if number == SLICED else number + 2 * (number > SLICED)

@same.launch('rt_csa2_pool_2to1_kernel')
def pool_with_carry(l):
    keys, weights, slots, positions, even, carry, carry_weights, carry_at, pooled, rows, source, width = l.arguments
    m = int(rows)
    return 'pool_with_carry', [keys, 512 * m, weights, m * int(width), slots, m, positions, m, even, m,
                               carry, CARRY, carry_weights, CARRY, carry_at, WAITING, pooled, 512 * m, m, source, width]

@same.launch('rt_csa2_check_even_carry_kernel')
def check_carry(l):
    keys, weights, slots, positions, rows, width, bad, bad_from, passes, number, slot, position = l.arguments
    m = int(rows)
    each = lambda pointer: no if pointer == '0' else (pointer, m)
    return 'check_carry', [keys, 512 * m, weights, m * int(width), *each(slots), *each(positions), m, width, bad,
                           64, bad_from, 64, *(no if passes == '0' else (passes, 1)), number_of(number), slot, position]

@same.launch('rt_csa2_save_even_carry_kernel')
def keep_even(l):
    keys, weights, slots, positions, waits, carry, carry_weights, carry_at, rows, source, width = l.arguments
    m = int(rows)
    return 'keep_even', [keys, 512 * m, weights, m * int(width), slots, m, positions, m, waits, m,
                         carry, CARRY, carry_weights, CARRY, carry_at, WAITING, m, source, width]

@same.launch('rt_csa2_record_spec_even_kernel')
def record_evens(l):
    keys, weights, slots, positions, bases, pairs, pair_weights, pairs_at, rows, source, width = l.arguments
    m = int(rows)
    return 'record_evens', [keys, 512 * m, weights, m * int(width), slots, m, positions, m, bases, 64, pairs,
                            '~', pair_weights, '~', pairs_at, '~', m, source, width]

@same.launch('rt_fork_sync_prefix_comp_kv_kernel')
def share_entries(l):
    forks, pages, wide, entries, plain_keys, keys, source, ratio, most = l.arguments
    assert (wide, plain_keys) == ('0', '0')
    return 'share_entries', [forks, 1, pages, PAGES, *no, entries, '~', *no, keys, '~', source, ratio, most]

@same.launch('rt_rmsnorm_bf16_inplace_kernel')
def norm_in_place(l):
    x, norm, is_bf16, rows, width, epsilon, bad, slots, slot, pairs, number, bad_from, positions, passes = l.arguments
    m = int(rows)
    assert (is_bf16, width) == ('1', '512')
    each = lambda pointer: no if pointer == '0' else (pointer, m)
    return 'norm_in_place', [x, 512 * m, *no, norm, 512, m, width, epsilon, bad, 64, *each(slots), slot, *each(pairs),
                             number_of(number), bad_from, 64, *each(positions), *(no if passes == '0' else (passes, 1))]

@same.launch('rt_csa2_write_compressed_pool_kernel')
def write_entries(l):
    latent, keys, is_bf16, norm, norm_is_bf16, slots, positions, pages, speeds, plain, entries, plain_keys = l[:12]
    rows, source, ratio, most, epsilon, index, keep_minus = l[12:]
    m = int(rows)
    assert (is_bf16, norm_is_bf16, plain, plain_keys) == ('1', '1', '0', '0')
    return 'write_entries', [latent, 512 * m, *no, keys, 8192, *no, norm, 128, slots, m, positions, m, pages, PAGES,
                             speeds, 32, *no, entries, ENTRIES, *no, m, source, ratio, most, epsilon, index, KEYS,
                             keep_minus]

@same.launch('rt_prefill_csa2_write_compressed_pool_opt_kernel')
def write_eight_entries(l):
    l.built_in('it writes the keys of the search too', {'<0>': 'ds41::runtime::PrefillIndexWriter'})
    latent, keys, norm, is_bf16, slots, positions, pages, speeds, plain, entries, plain_keys, writer = l[:12]
    rows, source, ratio, most, epsilon = l[12:]
    m = int(rows)
    assert (is_bf16, plain, plain_keys) == ('1', '0', '0')
    return 'write_eight_entries', [latent, 64 * m, keys, 8192, *no, norm, 128, slots, m, positions, m, pages, PAGES,
                                   speeds, 32, *no, entries, ENTRIES, *no, writer.strip('{}'), KEYS, m, source, ratio,
                                   most, epsilon]

@same.launch('rt_repack_index_prefix_kernel')
def repack_keys(l):
    page, writer = l.arguments
    return 'repack_keys', [page, 1, writer.strip('{}'), KEYS]

def pooling(l, rows, pairs, first, step, weight, weight_step, width, many):
    across, high, _ = two(l)
    l.grid = str(across * high)
    keys, weights, out = rows
    return 'pool_pairs', [keys, many * 512, weights, many * int(width), out, pairs * 512, first, step, weight,
                          weight_step, width]

@same.launch('rt_prefill_csa2_local_pool_2to1_kernel')
def pool_pairs(l):
    keys, weights, out, pairs, width = l.arguments
    return pooling(l, (keys, weights, out), int(pairs), 0, 512, 0, int(width), width, 2 * int(pairs))

@same.launch('rt_prefill_csa2_local_pool_2to1_off_kernel')
def pool_pairs_from(l):
    # There may be a row before the pairs, and one after them, which the original doesn't say.
    keys, weights, out, first, pairs, width = l.arguments
    name, given = pooling(l, (keys, weights, out), int(pairs), int(first) * 512, 512,
                          int(first) * int(width), int(width), width, 0)
    given[1] = given[3] = '~'
    return name, given

@same.launch('rt_prefill_csa2_pool_straddle2_kernel')
def pool_pairs_apart(l):
    sent, each, plain, out, width = l.arguments
    first, step = same.over(plain, 4), same.over(each, 4)
    name, given = pooling(l, (sent, sent, out), 2, first, step, first + 512, step, width, 0)
    given[1] = given[3] = int(each)
    return name, given

@same.launch('rt_prefill_csa2_pack_raw_row_kernel')
def pack_row(l):
    keys, weights, to, row, width = l.arguments
    return 'pack_row', [keys, '~', weights, '~', to, 512 + int(width), row, width]

@same.launch('rt_prefill_csa2_save_trailer_carry_kernel')
def keep_row(l):
    row, carry, weights, at, slot, source, width, position = l.arguments
    place = int(slot) * 3 + int(source)
    behind = lambda name, more: f'{name}+{more}' if more else name
    return 'keep_row', [row, 512 + int(width), behind(carry, place * 2048), 512,
                        behind(weights, place * 2048), int(width), behind(at, place * 4), 1, position]

@same.launch('rt_prefill_csa2_pack_356b_local_kernel')
def pack_entries(l):
    pooled, keys, norm, is_bf16, speeds, to, count, first, epsilon, ratio = l.arguments
    n = int(count)
    assert is_bf16 == '1'
    return 'pack_entries', [pooled, 64 * n, keys, 8192, *no, norm, 128, speeds, 32, to, 356 * n, n, first, epsilon,
                            ratio]

def placing(l, count, slot, source, most, each, counts, firsts, size):
    sent, pages, plain, entries, plain_keys, keys = l[:6]
    assert (plain, plain_keys) == ('0', '0')
    row = (int(slot) * 4 + int(source)) * int(most)
    words = lambda numbers: '{' + ' '.join(map(str, numbers)) + '}'
    return 'place_entries', [sent, size // 4, pages, PAGES, *no, entries, ENTRIES, *no, keys, KEYS, row, each // 4,
                             words(counts), words(firsts)]

@same.launch('rt_prefill_csa2_scatter_356b_to_pools_kernel')
def place_entries(l):
    slot, source, first, count, most = l[6:]
    n = int(count)
    return placing(l, n, slot, source, most, 0, [n, 0, 0, 0], [first, 0, 0, 0], 356 * n)

@same.launch('rt_prefill_csa2_scatter_356b_any_m_kernel')
def place_entries_of_ranks(l):
    slot, source, first, most, each, *rest = l[6:]
    counts, firsts = [int(n) for n in rest[:4]], [int(first) + int(n) for n in rest[4:]]
    return placing(l, sum(counts), slot, source, most, int(each), counts, firsts, 4 * int(each))

# ---------------------------------------------------------------- index.rs
@same.launch('rt_prefill_rope_tail64_bf16_kernel')
def turn_heads(l):
    x, positions, speeds, rows, heads, width, back = l.arguments
    assert back == '0'
    m = int(rows)
    # A grid of one block of rows has no second number in the trace.
    return 'turn_heads', [x, m * int(heads) * int(width) // 2, positions, m, speeds, 32, rows, heads, width]

@same.launch('rt_rope_tail64_bf16_kernel')
def rotate_heads(l):
    x, positions, speeds, rows, heads, width, back = l.arguments
    m = int(rows)
    name = {'32': 'rotate_head', '32x8': 'rotate_8_heads'}[l.block]
    # For the drafter's last layer ds41-fast borrows a buffer of the windows.
    positions = positions.replace('d_dspark_seed_pos', 'd_dspark_kept_pos')
    return name, [x, m * int(heads) * int(width) // 2, positions, m, speeds, 32, rows, heads, width, back]

@same.launch('lctx_pack_iq_bf16_to_mxf4_kernel')
def pack_queries(l):
    values, packed, rounded, rows = l.arguments
    assert rounded == '0'
    return 'pack_queries', [values, 512 * int(rows), packed, rows, *no]

@same.launch('lctx_scale_index_weights_kernel')
def scale_weights(l):
    return 'scale_weights', l.arguments

# v0.19.0 launches the second one except for prompts in pairs. It also writes -1 behind a row's last entry, and all that read
# the entries go by their number.
@same.launch('rt_csa2_indexer_fast_small_ctx_kernel')
@same.launch('rt_dsv41_iota_vis_kernel')
def pick_all(l):
    positions, tops, counts, blocks, rows, layer, ratio = l.arguments
    return 'pick_all', [positions, rows, tops, 512 * int(rows), counts, rows, blocks, rows, layer, ratio]

def finding(l, name):
    tops, counts, slots, tables, entries, rows, source, pages = l.arguments
    m = int(rows)
    return name, [tops, 512 * m, counts, m, slots, m, tables, PAGES, entries, 512 * m, source, pages]

@same.launch('lctx_resolve_topk_phys_rows_kernel')
def find_entries(l): return finding(l, 'find_entries')

@same.launch('lctx_resolve_topk_phys_rows_pdl_kernel')
def find_entries_early(l):
    assert l.template == ['true']
    return finding(l, 'find_entries_early')

# ---------------------------------------------------------------- search.rs and bounds.rs
def asked(l, m):
    """The arguments of a search that come first: the queries, their weights, where the rows are, and the keys."""
    queries, weights, slots, positions, pages, keys = l[:6]
    return [queries, m, weights, 32 * m, slots, m, positions, m, pages, PAGES, keys, KEYS]

@same.launch('lctx_csa2_indexer_mq_mxf4_radix_score_kernel')
def score_rows(l):
    l.built_in('4,096 bytes for each key at once, and the lists', {'shared': 8704 + 4096 * int(l.template[0])})
    width, bins, forks, screened = l.template
    scores, histogram, tops, counts, blocks, rows, layer, source, ratio, most, parts, stride = l[6:18]
    rank, ranks, all_keys, seeds, cutoffs = l[18:]
    m = int(rows)
    assert bins == '512'
    # The original asks for shared memory at the launch, and here the kernel has it.
    l.shared = '0'
    rows_or_forks = '_forks' if forks == 'true' else '_rows' * (width == '8')
    name = f'score_{width}{rows_or_forks}' + '_screened' * (screened == 'true')
    return name, [*asked(l, m), scores, SCORES, histogram, BINS * m, tops, 512 * m, counts, m, blocks, m, layer, source,
                  ratio, most, parts, stride, rank, ranks, all_keys, seeds,
                  *(no if cutoffs == '0' else (cutoffs, 16 * TIES))]

@same.launch('front_kernel')
def ask(l):
    x, scales, w, w_scales, normed, heads, positions, speeds, packed, weights, rows = l.arguments
    m = int(rows)
    return 'ask', [x, 80 * m, scales, 5 * m, w, 327680, w_scales, 640, normed, 640 * m, heads, 20480, positions, m,
                   speeds, 32, packed, m, weights, 32 * m]

@same.launch('score_kernel')
def score_early(l):
    l.built_in('4,096 bytes for each key at once, and the lists', {'shared': 8704 + 4096 * int(l.template[0])})
    scores, histogram, tops, counts, blocks, rows, layer, source, ratio, most, stride = l[6:]
    m = int(rows)
    # The original asks for shared memory at the launch, and here the kernel has it.
    l.shared = '0'
    return f'score_{l.template[0]}_early', [
        *asked(l, m), scores, SCORES, histogram, BINS * m, tops, 512 * m, counts, m, blocks, m, layer, source, ratio,
        most, stride]

@same.launch('select_kernel')
def choose_keys(l):
    scores, stride, histogram, slots, positions, pages, tops, counts, blocks, entries, *rest = l.arguments
    m = int(l.grid)
    return 'choose_keys', [scores, SCORES, stride, histogram, BINS * m, slots, m, positions, m, pages, PAGES, tops,
                           512 * m, counts, m, blocks, m, entries, 512 * m, *rest]

@same.launch('lctx_radix_topk_filter_kernel')
def filter_keys(l):
    l.built_in('a row reads 512 entries', {'<0>': 512})
    if l[-1] == '1': l.not_read('it is only for ranks that share the entries', 11)
    scores, histogram, positions, tops, values, taken, ranks_of, places, tied, finer, rows, most = l[:12]
    ratio, stride, parts, rank, ranks = l[12:]
    m = int(rows)
    # The kernel only looks at this number if the ranks share the entries, and a graph here is kept for any number.
    if ranks == '1': most = '~'
    return 'filter_keys', [scores, SCORES // 4, histogram, BINS * m, positions, m, tops, 512 * m,
                           *(no if values == '0' else (values, 512 * m)), taken, m, ranks_of, TIES * m, places,
                           TIES * m, tied, m, finer, BINS * m, most, ratio, stride, parts, rank, ranks]

@same.launch('lctx_radix_topk_finalize_kernel')
def finish_keys(l):
    is_part = l[-1] != '1'
    l.built_in('a row reads 512 entries, and only ranks that share them need them in order', {
        '<0>': 512, '<1>': str(is_part).lower()})
    l.not_read('nothing writes the picked blocks', 11)
    if is_part:
        l.built_in('`merge_ranks` writes the counts', {10: 0, 12: 0})
        l.not_read('only the counts are different for layer 20', 15)
    else:
        l.built_in('nobody has to know the scores, and there is one rank', {9: 0, 18: 0})
        l.not_read('it is only for ranks that share the entries', 14)
    scores, histogram, finer, ranks_of, places, taken, tied, positions, tops, values, counts = l[:11]
    blocks, block_counts, rows, most, layer, ratio, stride, rank, ranks = l[11:]
    m = int(rows)
    given = [scores, SCORES, histogram, BINS * m, finer, BINS * m, ranks_of, TIES * m, places, TIES * m, taken, m, tied,
             m, positions, m, tops, 512 * m]
    if ranks != '1':
        return 'finish_part', [*given, values, 512 * m, most, ratio, stride, rank, ranks]
    return 'finish_keys', [*given, counts, m, block_counts, m, layer, ratio, stride]

@same.launch('lctx_csa2_tp4_merge_top512_kernel')
def merge_ranks(l):
    # It also gets the place of the chosen blocks there, and never writes to it (ds41_csa2_longctx.cuh:627).
    l.not_read('nothing writes the picked blocks', 5)
    values, places, positions, tops, counts, _, block_counts, rows, layer, ratio, ranks = l.arguments
    m, all = int(rows), 512 * int(rows) * int(ranks)
    assert l.template == ['true']
    return 'merge_ranks', [values, all, places, all, positions, m, tops, 512 * m, counts, m, block_counts, m, layer,
                           ratio, ranks]

@same.launch('lctx_select_l20_blocks_kernel')
def choose_blocks(l):
    scores, stride, positions, ratio, blocks, counts, maxima, histogram, done, parts = l.arguments
    m = two(l)[1]
    return 'choose_blocks', [scores, SCORES, stride, positions, m, ratio, blocks, 2048 * m, counts, m, maxima,
                             SCORES // 8, histogram, BINS * m, done, m, parts]

@same.launch('lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel')
def search_4(l):
    l.not_read('it is handed on, and nothing writes the picked blocks', 8)
    l.built_in('ours needs more for the same lists', {'shared': 41472})
    tops, counts, blocks, block_counts, rows, layer, source, ratio, most, rank, ranks, *shares = l[6:]
    m = int(rows)
    assert (rank, ranks, shares) == ('0', '1', ['0', '0'])
    # The kernel needs 32 bytes more here.
    l.shared = '41504'
    return 'search_4', [*asked(l, m), tops, 512 * m, counts, m, block_counts, m, layer, source, ratio, most]

@same.launch('lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel')
def search_pairs(l):
    l.built_in('ours needs more for the same lists', {'shared': 82944})
    tops, counts, rows, source, ratio, most = l[6:]
    m = int(rows)
    l.shared = '83008'
    return 'search_pairs', [*asked(l, m), tops, 512 * m, counts, m, source, ratio, most]

CENTERS, BOUNDS = 16384 // 64, 16384

@same.launch('csa2_build_page_certs_kernel')
def bound_pages(l):
    pages, keys, centers, low, high, slot, source, most, total, entries, first = l.arguments
    return 'bound_pages', [pages, PAGES, keys, KEYS, centers, CENTERS, low, BOUNDS, high, BOUNDS, slot, source, most,
                           total, entries, first]

@same.launch('csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel')
def search_4_bounded(l):
    # Only layer 20 picks blocks, and this kernel doesn't run for it.
    assert l[14] != '20'
    l.not_read('the picked blocks and the number of the layer are only for layer 20', 11, 12, 14)
    l.built_in('it counts nothing for a report', {18: 0})
    l.built_in('ours needs more for the same lists', {'shared': 41472})
    centers, low, high, tops, counts, blocks, block_counts, rows, layer, source, ratio, most, _ = l[6:]
    m = int(rows)
    l.shared = '45264'
    return 'search_4_bounded', [*asked(l, m), centers, CENTERS, low, BOUNDS // 4, high, BOUNDS // 4, tops, 512 * m,
                                counts, m, source, ratio, most]

@same.launch('csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel')
def search_pairs_bounded(l):
    l.built_in('it counts nothing for a report', {15: 0})
    l.built_in('ours needs more for the same lists', {'shared': 89344})
    centers, low, high, tops, counts, rows, source, ratio, most, _ = l[6:]
    m = int(rows)
    l.shared = '95824'
    return 'search_pairs_bounded', [*asked(l, m), centers, CENTERS, low, BOUNDS // 4, high, BOUNDS // 4, tops, 512 * m,
                                    counts, m, source, ratio, most]

HALF_ROW = 8192

@same.launch('lctx_csa2_indexer_cand_mxf4_kernel')
def score_candidates(l):
    l.built_in('its scores are sorted by their digits', {'<0>': 'true'})
    blocks, counts, plain, low, zero, tops, rows, source, ratio, most, parts, high = l[6:]
    m = int(rows)
    assert (plain, zero, tops) == ('0', '0', '0')
    return 'score_candidates', [*asked(l, m), blocks, 2048 * m, counts, m, low, HALF_ROW * m, high, HALF_ROW * m,
                                source, ratio, most, parts]

@same.launch('lctx_cand_radix_kernel')
def choose_candidates(l):
    low, high, blocks, counts, positions, ratio, tops, top_counts = l.arguments
    m = int(l.grid)
    return 'choose_candidates', [low, HALF_ROW * m, high, HALF_ROW * m, blocks, 2048 * m, counts, m, positions, m,
                                 ratio, tops, 512 * m, top_counts, m]

@same.launch('lctx_csa2_indexer_grouped_radix_score_kernel')
def score_groups(l):
    # The launch doesn't say how many rows of its 16 there are.
    l.built_in('one size with 8 keys at once, and one for few rows', {'shared': (41472, 12800)})
    scores, histogram, tops, counts, blocks, groups, budget, layer, source, ratio, most, stride, seeds, cutoffs = l[6:]
    assert l.template[0] == '512'
    l.shared = '0'
    queries, weights, slots, positions, pages, keys = l[:6]
    each = lambda pointer: (pointer, '~')
    return 'score_groups' + '_screened' * (l.template[1] == 'true'), [
        *each(queries), *each(weights), *each(slots), *each(positions), pages, PAGES, keys, KEYS, scores, SCORES,
        *each(histogram), *each(tops), *each(counts), *each(blocks), groups, 1, *budget.strip('{}').split(), layer,
        source, ratio, most, stride, seeds, *(no if cutoffs == '0' else (cutoffs, 16 * TIES))]

@same.launch('lctx_decode_cutoffs_kernel')
def find_cutoffs(l):
    histogram, queries, weights, positions, ratio, first, own, cutoffs, groups = l.arguments
    m = int(l.grid)
    assert l.template == ['512']
    return 'find_cutoffs', [histogram, BINS * m, queries, m, weights, 32 * m, positions, m, ratio, first, own, cutoffs,
                            16 * TIES, *(no if groups == '0' else (groups, 1))]

# ---------------------------------------------------------------- few.rs
def in_two(a, b):
    return f'{a}x{b}' if b > 1 else str(a)

def ring_memory(): return ['ring_control', same.ring_bytes]
FEW = 192

@same.launch('rt_fused_qkv_shard_mxfp8_p12_kernel')
def project_queries(l):
    room = int(l.template[-2])
    is_wide = {'0': False, '2': True}[l.template[-1].split(')')[1]]
    l.built_in('how the work is divided', {'<0>': (room + 15) // 16, '<1>': 4, '<2>': 16 if is_wide else 8, '<3>': 2})
    l.not_read("the ring's memory gets the numbers", 6)
    x, scales, q, q_scale, k, k_scale, _, rows, for_queries, for_keys, width, *starts, to = l.arguments
    m, (*_, early, room, load) = int(rows), l.template
    control, state, waves, flags, extra, count, zero, *told = to.strip('{}').split()
    # Weights that are read in wide words, whose scales are too.
    is_wide = load.endswith('2')
    if extra == '0': l.built_in('nobody adds to what it sends', {'13.7': 0, '13.8': 0})
    word = 8 if is_wide else 1
    assert (for_queries, for_keys, width, zero) == ('320', '128', '5120', '0')
    # The drafter gives the kernel only this rank's rows of its matrices.
    parts = 4
    if q.startswith('mtp.'):
        at = lambda name, bytes: f'{name}+{bytes}' if bytes else name
        q_row, k_row = map(int, starts)
        q, q_scale = at(q, q_row * 5120), at(q_scale, q_row * 5)
        k, k_scale = at(k, k_row * 5120), at(k_scale, k_row * 5)
        parts, starts = 1, (0, 0)
    # The ring's memory gets the numbers, and nobody reads the buffer that ds41-fast names too.
    return f'project_queries_{room}' + '_wide' * is_wide + '_early' * (early == 'true'), [
        x, 320 * m, scales, 160 * m // word, q, parts * 320 * 320, q_scale, parts * 320 * 5 // word, k,
        parts * 128 * 320, k_scale, parts * 128 * 5 // word, *no, control, 1, state, 1, waves, 1, *ring_memory(),
        flags, extra, count,
        *((told[0], 1) if extra != '0' else no), m, for_queries, for_keys, 160, *starts]

@same.launch('rt_fused_qkv_post_norms_pdl_p15i_kernel')
def norm_projections(l):
    l.built_in("it is the ring's own memory, and `ring_memory` is that", {13: 'ring_control'})
    joined, queries, keys, norm, is_bf16, key_norm, key_is_bf16, positions, speeds, codes, scales = l[:11]
    rows, epsilon, control, state = l[11:]
    m, how = int(rows), l.template
    assert (joined, is_bf16, key_is_bf16) == ('0', '1', '1') and how[0] == how[1]
    return 'norm_projections' + ('_early' if how[0] == 'true' else '_shared'), [
        *no, state, 1, *ring_memory(), queries, 160 * m, keys, 64 * m, norm, 320, *no, key_norm, 512, positions, m,
        speeds, 32, codes, 160 * m, scales, 40 * m, m, epsilon]

@same.launch('rt_mhc_shard_split30_dmr_kernel')
def project_share(l):
    streams, function, parts, groups, rows, width, rank, control, state, waves, begin, blocks, count, flags, told = l[:]
    m = int(rows)
    assert (l.grid, width) == ('3x1x10', '5120')
    l.grid = '3x10'
    return 'project_share', [streams, 2560 * m, function, 24 * 5120, m, parts, 240 * m, groups, 9, rank, control, 1,
                             state, 1, waves, 1, *ring_memory(), same.over(begin, 4), blocks, count, flags, told, 1]

@same.launch('rt_mhc_shard_dmr_rx_sinkhorn_kernel')
def balance_shares(l):
    state, told, begin, rows, scale, factors, f, offsets, o, before, after, matrix = l.arguments
    m = int(rows)
    assert (f, o) == ('0', '0')
    return 'balance_shares', [state, 1, *ring_memory(), told, 1, same.over(begin, 4), m, scale, m, factors, 3,
                              offsets, 24, before, 4 * m, after, 4 * m, matrix, 16 * m]

@same.launch('p20b_attn_window_l2pf_kernel')
def prefetch_two(l):
    l.built_in('its number of threads', {'<0>': l.block})
    # The last one can stop it when it runs, and only for the experts of two nodes.
    a, size, b, other, pause, *how, unless = l.arguments
    assert (b, other, unless) == ('0', '0', '0')
    return 'prefetch_two', [a, size, *no, pause, *how]

@same.launch('lctx_csa2_flash_decode_cqsp_splitk_kernel')
def attend(l):
    reads = l[26] != '-1'
    assert reads == (l[27] != '0'), 'a layer that reads entries has a ratio'
    l.not_read('it only asks whether there is one', 27)
    if not reads: l.not_read('this layer reads no entries', 9)
    queries, keys, ring, before, entries, wide, pages, tops, counts, found, slots, positions, sink, is_f32 = l[:14]
    speeds, turn, codes, scales, parts, shares, scale, rows, heads, first_head, layer, layers, source = l[14:27]
    ratio, most, splits, first, reads_from = l[27:]
    fine, each, shared, early, turns = l.template
    m, splits, reads, all_blocks = int(rows), int(splits), source != '-1', 1
    assert (wide, is_f32, turn, heads, turns) == ('0', '0', '0', '16', 'false')
    for number in l.grid.split('x'): all_blocks *= int(number)
    l.grid = in_two(all_blocks // m, m)
    name = f'attend_{each}' + '_shared' * (shared == 'true') + '_fine' * (fine == 'true') + '_early' * (early == 'true')
    return name, [
        queries, 1024 * m, keys, 64 * m, ring, RING, before, 128 * m, first, entries, ENTRIES, pages, PAGES, tops,
        512 * m, counts, m, *((found, 512 * m) if reads else no), slots, m, positions, m, reads_from, 64, sink, 64, *no,
        speeds, 32, codes, 512 * m, scales, 16 * m, parts, 16 * 256 * splits * m, shares, 32 * splits * m, scale, heads,
        first_head, layer, layers, source if reads else 4, most, splits]

def joining(l, name):
    parts, shares, zero, rows, heads, splits, positions, speeds, codes, scales, keys, ring, slots, layer, layers = l[:]
    m, made = int(rows), 16 * int(splits) * int(rows)
    assert (zero, heads) == ('0', '16')
    commits = keys != '0'
    if not commits: l.built_in('no new keys to keep', {11: 0, 12: 0})
    return name, [parts, 128 * made, shares, 2 * made, positions, m, speeds, 32, codes, 2048 * m, scales, 256 * m,
                  *((keys, 128 * m, ring, 2 * RING, slots, m) if commits else no * 3), layer, layers, heads, splits]

@same.launch('lctx_csa2_flash_split_merge_kernel')
def join_splits(l): return joining(l, 'join_splits')

@same.launch('lctx_csa2_flash_split_merge_pdl_kernel')
def join_splits_early(l):
    assert l.template == ['true']
    return joining(l, 'join_splits_early')

same.only('cpp', r'^launch lctx_resolve_topk_phys_rows\w* .*, d_topk_phys, ',
          'only the kernel of decode passes reads these, and the entries are found again for the one of prompts',
          r'(masked_)?prefill_.*|resume(_written)?|image(_\w+)?')
