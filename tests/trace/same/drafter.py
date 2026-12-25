# `mover/src/drafter.rs` and `mover/src/drafter/`. A slot has five or seven guesses, and each layer of the drafter has
# 128 experts, of which a row chooses three.

ROW, HEADS, QUERY, KEY, INNER, EXPERTS, CHOSEN = 5120, 8192, 1280, 512, 576, 128, 3
TOKENS, OWN, NARROW, TAP, WINDOW, SLOTS = 129280, 32320, 256, 15360, 128, 64
# Words of extra exponents that a block has room for, and eight more.
ROOMS = {'0': 648, '1': 1608, '2': 256}

# ---------------------------------------------------------------- its buffers
for each in 'token_ids', 'positions', 'sample_seeds', 'sample_pos', 'sample_temps':
    # `pass.py` has them in the block of a pass. The drafter has a batch of its own.
    same.name('d_' + each, 'd_' + each, 0, 'draft_.*')
# The memory that all layers share.
same.name('d_o_local', 'd_q_local', 16388 * 16384, 'draft_.*')
same.name('d_shared_up', 'd_q_local', 0, 'draft_.*')

def coded(codes, scales, m, width, code=16, scale=1):
    """Rows in fp8, with as many bytes in an element."""
    return [codes, m * width // code, scales, m * width // 32 // scale]

def matrix(weight, scale, numbers, word=1, first=0):
    """So many numbers in fp8, after the `first` ones, which are other ranks'."""
    at = lambda name, bytes: f'{name}+{bytes}' if bytes else name
    return [at(weight, first), numbers // 16, at(scale, first // 1024), numbers // 1024 // word]

def pairs(m, *names):
    return [it for name in names for it in (name, CHOSEN * m)]

def tables(*names):
    return [it for name in names for it in (name, EXPERTS)]

def sink(of):
    """Where a kernel of the experts sends its sums: the ring's memory, and which of its places."""
    control, state, waves, op, flags, m, split, *_ = of.strip('{}').split()
    assert split == '0'
    # The counter of blocks is `direct_mr_cta_done`.
    return [control, 1, state, 1, 'ring_control', same.ring_bytes // 16, waves + '+80', 1], [op, flags]

# ---------------------------------------------------------------- the batch
@same.launch('dspark_unpack_meta_slab_kernel')
def unpack_batch(l):
    slab, slots, firsts, spans, tokens, positions, once, seeds, heats, steps, tops, last, *commit = l.arguments
    drafts, rows = int(commit[3]), int(commit[4])
    assert (l.template, commit[:3], commit[5]) == (['0'], ['0'] * 3, '0')
    return 'unpack_batch', [
        slab, 1, slots, drafts, firsts, drafts, spans, drafts, tokens, rows, positions, rows, once, drafts + 1,
        seeds, drafts, heats, drafts, steps, drafts, tops, drafts, last, drafts, *same.nothing * 3]

@same.launch('dspark_dedup_embed_mhc_init_norm_quant_kernel')
def start_streams(l):
    (tokens, wide, is_bf16, norm, norm_is_bf16, streams, scale, x, codes, scales, m, row, vocabulary,
     epsilon) = l.arguments
    assert (is_bf16, norm_is_bf16, row, vocabulary) == ('1', '1', str(ROW), str(TOKENS))
    m = int(m)
    return 'start_streams', [
        tokens, m, *same.nothing, wide, TOKENS * ROW // 8, *same.nothing, norm, ROW // 4, streams, m * ROW // 2, scale,
        m, x, m * ROW // 4, *coded(codes, scales, m, ROW, 4), epsilon]

# ---------------------------------------------------------------- the streams
def grid(l, *blocks):
    """Blocks in one or two directions, where ds41-fast has three."""
    l.grid = 'x'.join(map(str, blocks))

@same.launch('dspark_mhc_project_sinkhorn_kernel')
def project_streams(l):
    streams, function, scale, parts, arrived, factors, a, offsets, b, before, after, matrix, m, width = l.arguments
    assert (l.template, l.grid, a, b, width) == (['false', '8'], '24x1x8', '0', '0', str(4 * ROW))
    grid(l, 24 * 8)
    m = int(m)
    # With more than 8 rows it counts nothing, and another kernel comes after it. Ours names the counter all the same.
    assert (arrived == '0') == (m > 8)
    assert arrived in ('0', 'd_dspark_mhc_arrive')
    arrived = 'd_dspark_mhc_arrive'
    return 'project_streams_wide', [
        streams, m * ROW, function, 24 * ROW, scale, m, parts, 48 * m, arrived, 1, factors, 3, *same.nothing,
        offsets, 24, *same.nothing, before, 4 * m, after, 4 * m, matrix, 16 * m]

@same.launch('dspark_sinkhorn_tiles_kernel')
def balance(l):
    parts, scale, factors, a, offsets, b, before, after, matrix, m = l.arguments
    assert (a, b) == ('0', '0')
    m = int(m)
    return 'balance_draft_mixes', [
        parts, 48 * m, scale, m, factors, 3, *same.nothing, offsets, 24, *same.nothing, before, 4 * m, after, 4 * m,
        matrix, 16 * m]

@same.launch('dspark_mhc_post_update_norm_quant_256t_kernel')
def update_streams(l):
    if l.template[3] == 'true': l.built_in('the last layer makes no codes', {7: 0, 8: 0, 10: 0, 11: 0})
    else: l.built_in('only the last layer keeps its input', {12: 0})
    if l.template[1] == 'false': l.not_read('each row has streams of its own', 15)
    (streams, output, after, matrix, before, norm, is_bf16, out, scale, x, codes, scales, mixed, m, drafts, length, row,
     epsilon) = l.arguments
    _, is_once, goes_on, is_last = (word == 'true' for word in l.template)
    assert (l.template[0], is_bf16, row, goes_on) == ('false', '1', str(ROW), not is_last)
    m, drafts, length = int(m), int(drafts), int(length)
    first = drafts + 1 if is_once else m
    made = [out, m * ROW // 2, scale, m, x, m * ROW // 4, *coded(codes, scales, m, ROW, 4), *same.nothing]
    if is_last: made = [*same.nothing * 2, x, m * ROW // 4, *same.nothing * 2, mixed, m * ROW // 8]
    return 'update_draft_streams', [
        output, m * ROW // 4, streams, first * ROW // 2, after, 4 * first, matrix, 16 * first, before, 4 * first,
        *same.nothing, norm, ROW // 4, *made, drafts, length if is_once else 0, epsilon]

# ---------------------------------------------------------------- attention
@same.launch('rt_unpack_qkv_ag_bf16')
def join_shards(l):
    quarters, q, kv, m, q_row, kv_row = l.arguments
    m, both = int(m), (int(q_row), int(kv_row))
    return 'join_q_and_kv', [quarters, m * sum(both) // 2, q, m * both[0] // 2, kv, m * both[1] // 2, m,
                             *(numbers // 8 for numbers in both)]

@same.launch('dspark_dedup_wq_b_rope_kernel')
def first_queries(l):
    x, scales, up, up_scales, positions, turns, out, drafts, length, width, looked, row = l.arguments
    assert (l.template[1:], width, looked) == (['4', '8', '2'], str(HEADS), str(QUERY))
    # Ours gets only this rank's rows, which begin with number `row`.
    once, m = int(drafts) + 1, int(drafts) * int(length)
    return f'first_queries_{16 * int(l.template[0])}', [
        *coded(x, scales, once, QUERY), *matrix(up, up_scales, HEADS * QUERY, first=int(row) * QUERY),
        positions, m, turns, 32,
        out, m * HEADS // 2, drafts, length, width, QUERY // 32]

@same.launch('dspark_dedup_scatter_rope_tail64_bf16_kernel')
def spread_queries(l):
    queries, positions, turns, out, drafts, length, heads, width = l.arguments
    assert width == str(KEY)
    m = int(drafts) * int(length)
    return 'spread_queries', [queries, (int(drafts) + 1) * HEADS // 8, positions, m, turns, 32, out, m * HEADS // 8,
                              drafts, length, heads]

@same.launch('dspark_dedup_kv_norm_rope_qdq_kernel')
def spread_keys(l):
    keys, norm, is_bf16, positions, turns, out, drafts, length, epsilon = l.arguments
    assert is_bf16 == '1'
    m = int(drafts) * int(length)
    return 'spread_keys', [keys, (int(drafts) + 1) * KEY, *same.nothing, norm, KEY, positions, m, turns, 32, out,
                           m * KEY, drafts, length, epsilon]

@same.launch('rt_dspark_kv_norm_rope_qdq_scatter_kernel')
def finish_keys(l):
    if l[6] == '0': l.built_in('nothing goes into the window of a slot', {5: 0})
    keys, norm, is_bf16, positions, turns, slots, windows, m, epsilon = l.arguments
    assert is_bf16 == '1'
    m = int(m)
    before = [keys, m * KEY, *same.nothing, norm, KEY, positions, m, turns, 32]
    if windows == '0': return 'finish_draft_keys', [*before, epsilon]
    return 'keys_to_window', [*before, slots, m, windows, WINDOW * SLOTS * KEY, epsilon]

@same.launch('rt_dspark_bidir_attn_kernel')
def attend(l):
    (queries, windows, slots, firsts, spans, keys, wide, narrow, out, scale, drafts, length, heads, first,
     kept) = l.arguments
    # ds41-fast says 0 for all rows.
    kept = length if kept == '0' else kept
    drafts, rows = int(drafts), int(drafts) * int(kept)
    at_once = {'32': 1, '32x2': 2, '32x4': 4}[l.block]
    assert (narrow, heads) == ('0', '16')
    return f'attend_draft_{at_once}', [
        queries, rows * HEADS // 8, windows, WINDOW * SLOTS * KEY // 8, slots, drafts, firsts, drafts, spans, drafts,
        keys, drafts * int(length) * KEY // 8, wide, 64, *same.nothing, out, rows * HEADS // 8, scale, length, heads,
        first, kept]

@same.launch('dspark_inv_rope_tail64_quant_fp8_kernel')
def turn_back(l):
    x, positions, turns, codes, scales, m, heads = l.arguments
    m, positions = int(m), kept(positions)
    return 'turn_back_and_quantize', [x, m * HEADS // 4, positions, m, turns, 32, *coded(codes, scales, m, HEADS, 4),
                                      heads]

# The last layer drops the guesses that nobody asked for.
def kept(positions):
    """ds41-fast borrows a buffer of the windows for what is left."""
    return positions.replace('d_dspark_seed_pos', 'd_dspark_kept_pos')

@same.launch('rt_dspark_compact_mtp2_h4_meta_kernel')
def keep_streams(l):
    streams, scale, positions, to, to_scale, to_positions, drafts, length, some, width = l.arguments
    before, after = int(drafts) * int(length), int(drafts) * int(some)
    assert int(width) == 4 * ROW
    return 'keep_streams', [streams, before * ROW // 2, scale, before, positions, before, to, after * ROW // 2,
                            to_scale, after, kept(to_positions), after, length, some]

@same.launch('rt_dspark_compact_mtp2_rows_bf16_kernel')
def keep_rows(l):
    rows, to, drafts, length, some, width = l.arguments
    each = int(drafts) * same.over(width, 8)
    return 'keep_rows', [rows, each * int(length), to, each * int(some), drafts, length, some, same.over(width, 8)]

@same.launch('rt_dspark_compact_mtp2_act_fp8_kernel')
def keep_codes(l):
    codes, scales, to, to_scales, drafts, length, some, width = l.arguments
    before, after = (int(drafts) * int(each) for each in (length, some))
    return 'keep_codes', [*coded(codes, scales, before, int(width)), *coded(to, to_scales, after, int(width)),
                          drafts, length, some]

# ---------------------------------------------------------------- the experts
# How many rows the last launch gave scores for.
routed = [0]

@same.launch('dspark_router_warp_pdl_kernel')
def score_few(l):
    x, gate, scores, m, experts = l.arguments
    assert (l.template, experts) == ([str(ROW), 'true'], str(EXPERTS))
    m = routed[0] = int(m)
    return 'score_few_early', [x, m * ROW // 2, gate, EXPERTS * ROW // 2, scores, m * EXPERTS, m, experts]

@same.launch('dspark_router_bf16_tc_kernel')
def score_many(l):
    x, gate, scores, m, experts, row = l.arguments
    assert (l.template, experts, row) == (['2'], str(EXPERTS), str(ROW))
    m = routed[0] = int(m)
    return 'score_many', [x, m * ROW // 8, gate, EXPERTS * ROW // 8, scores, m * EXPERTS, m, experts]

def chosen(l):
    (scores, bias, bf16, ids, weights, active, starts, rows, shares, places, slots, count, work, m,
     experts) = l.arguments
    assert (bf16, experts) == ('0', str(EXPERTS))
    m = int(m)
    return [scores, m * EXPERTS, bias, EXPERTS, *same.nothing, *pairs(m, ids, weights), active, EXPERTS, starts,
            EXPERTS + 1, *pairs(m, rows, shares, places, slots), count, 1, work, 2, m, experts]

@same.launch('dspark_router_topk3_csr_pdl_kernel')
def route_few(l):
    # Ours has room for 16 rows, and there is one for 8 there.
    assert l.template == ['true', '8' if int(l[13]) <= 8 else '16']
    return 'route_three_of_few_early', chosen(l)

@same.launch('dspark_router_topk3_csr_kernel')
def route(l):
    return 'route_three', chosen(l)

def both(m, codes, scales, code=1):
    """What is between two steps, for as many rows or pairs."""
    return [codes, m * INNER // code, scales, m * INNER // 32]

@same.launch('dspark_moe_w1w3_fused_pdl_kernel')
def first_layers(l):
    (x, scales, w1, s1, w3, s3, codes, code_scales, rows, shares, starts, active, *of, made, made_scales, m, row, inner,
     count, work) = l.arguments
    assert (l.template[0], row, inner) == ('true', str(ROW), str(INNER))
    m = int(m)
    return f'first_layers_{l.template[1]}_early', [
        *coded(x, scales, m, ROW), *matrix(w1, s1, INNER * ROW), *matrix(w3, s3, INNER * ROW),
        *both(m, codes, code_scales), *pairs(m, rows, shares), starts, EXPERTS + 1, active, EXPERTS, *tables(*of),
        *both(CHOSEN * m, made, made_scales), m, inner, count, 1, work, 1]

@same.launch('dspark_moe_w2_compact_pdl_kernel')
def all_last_layers(l):
    l.not_read("the ring's memory gets the sums", 14)
    l.built_in('it sends the rows that it makes', {'17.5': l[15]})
    (codes, scales, starts, active, count, *of, rows, slots, own_codes, own_scales, w2, s2, _, m, row, to) = l.arguments
    assert (l.template[:2], row) == (['true', 'true'], str(ROW))
    m, (memory, ends) = int(m), sink(to)
    # Its rows are in the ring's memory, but it reads the end of the buffer that ds41-fast names too.
    return f'all_last_layers_{l.template[2]}_to_ring_early', [
        *both(CHOSEN * m, codes, scales, 16), starts, EXPERTS + 1, active, EXPERTS, count, 1, *tables(*of),
        *pairs(m, rows, slots), *both(m, own_codes, own_scales, 16), *matrix(w2, s2, ROW * INNER), 'd_sub_out',
        m * ROW // 4, m, row, *memory, *ends]

@same.launch('dspark_shared_w1w3_swiglu_quant_m32_kernel')
def shared_expert(l):
    x, scales, w1, s1, w3, s3, sums, arrived, codes, code_scales, m, inner, row = l.arguments
    assert (l.template, inner, row) == (['16', '2'], str(INNER), str(ROW))
    m = int(m)
    return 'shared_expert', [
        *coded(x, scales, m, ROW), *matrix(w1, s1, INNER * ROW), *matrix(w3, s3, INNER * ROW), sums, 2 * m * INNER,
        arrived, -(-m // 32) * INNER // 32, *both(m, codes, code_scales), m, inner]

@same.launch('dspark_moe_w2_fused_combine_kernel')
def last_layers(l):
    codes, scales, starts, active, count, *of, out, row, work, rows, slots, shared, turns, to = l.arguments
    assert (l.template[0], l.template[2:4], row) == (str(INNER), ['2', '3'], str(ROW))
    is_sent = l.template[4] == 'true'
    if not is_sent: l.built_in('it sends nothing', {f'15.{word}': int(word == 6) for word in range(10)})
    # ds41-fast doesn't say how many rows there are if it sends nothing. They are those that just got their experts.
    m = int(to.strip('{}').split()[5]) if is_sent else routed[0]
    assert is_sent or turns != '0'
    memory, ends = sink(to) if is_sent else ([], [])
    return f'last_layers_{16 * int(l.template[1])}' + '_to_ring' * is_sent, [
        *both(CHOSEN * m, codes, scales, 16), starts, EXPERTS + 1, active, EXPERTS, count, 1, *tables(*of),
        *pairs(m, rows, slots), shared, m * ROW // 4, out, m * ROW // 4, turns, m * ROW // 64, work, 1, row, *memory,
        *ends]

# ---------------------------------------------------------------- the heads
def parts_of_head(view):
    of, *rest = view.strip('{}').split()
    same.place('head.seven_tiles', of)
    same.place('head.draft', rest[-1])
    assert rest[:2] == [f'{of}+{OWN * 80}', f'{of}+{OWN * 3920}'], view
    tiles, low, seventh, patches, rows, row, bits, _, coarse = view.strip('{}').split()
    assert (rows, row, bits) == (str(OWN), str(ROW), '7')
    # Without patches ds41-fast has the end of its buffer there.
    patches = same.nothing if patches == 'host' else ['head.seven_patches', '~']
    return coarse, ['head.seven_tiles', 10 * OWN, 'head.seven_low', 960 * OWN, 'head.seven_seventh', 320 * OWN,
                    *patches]

@same.launch('dspark_int8_head_gemv_kernel')
def multiply_few(l):
    l.built_in('the head is packed', {1: 0})
    l.not_read('the gap behind the number of bits', '10.7')
    x, _, scales, out, m, rows, row, *extra, view = l.arguments
    assert (extra, rows, row) == (['0'] * 3, str(OWN), str(ROW))
    m, (coarse, exact) = int(m), parts_of_head(view)
    if l.template[1:] == ['true', '7', 'true']:
        # ds41-fast says one row, and has blocks for each row in the second direction.
        assert l.template[0] == l.arguments[4] == '1'
        m = int((l.grid + 'x1').split('x')[1])
        return 'refine_best', [x, m * ROW // 8, *exact, scales, OWN, out, m * OWN, m, rows]
    assert l.template == [str(m), 'true', '5', 'false']
    l.not_read('the drafter reads 5 bits of a number, which are apart', '10.1', '10.2', '10.3')
    return f'draft_rows{m}', [x, m * ROW // 8, 'head.draft', '~', scales, OWN, out, m * OWN, rows]

@same.launch('dspark_int8_head_mma_kernel')
def multiply(l):
    rows = int(l.template[0])
    l.built_in('how the work is divided', {
        '<1>': 32 if rows == 80 else 64, '<2>': 4 if rows == 128 else rows // 16,
        '<3>': {16: 8, 32: 4, 48: 4}.get(rows, 2), '<4>': 1 if rows > 80 else 2})
    x, head, scales, out, m, rows, row, *extra = l.arguments
    assert (extra, rows, row) == (['0'] * 3, str(OWN), str(ROW))
    m = int(m)
    return f'int8_tiles{l.template[0]}', [x, m * ROW // 8, head, OWN * ROW // 16, *same.nothing, scales, OWN, out,
                                          m * OWN, *same.nothing * 3, m, rows]

@same.launch('unpack_head7_kernel')
def unpack_head(l):
    l.built_in('the only way there is', {'<0>': 0})
    l.not_read('the gap behind the number of bits', '0.7')
    view, out = l.arguments
    return 'unpack_head', [*parts_of_head(view)[1], out, OWN * ROW // 16]

@same.launch('dspark_quant_mk_head_bf16_to_i8_kernel')
def shorten_head(l):
    head, tokens, first, out, scales, rows, width = l.arguments
    size = int(rows) * int(width)
    return 'shorten_head', [head, TOKENS * NARROW // 8, out, size // 8, scales, rows, tokens, first, rows, width]

# ---------------------------------------------------------------- one token after the other
@same.launch('rt_dspark_confidence_step_kernel')
def confidence(l):
    (states, tokens, embed, is_bf16, vocabulary, width, weights, weights_are_bf16, numbers, out, m, length, step,
     row) = l.arguments
    assert (is_bf16, weights_are_bf16, vocabulary, width, numbers, row) == (
        '1', '1', str(TOKENS), str(NARROW), str(ROW + NARROW), str(ROW))
    # Two drafts for the same slot read the same states, and ds41-fast doesn't say how long they are.
    size = int(m) * int(length) * ROW if length != '0' else '~'
    return 'confidence', [states, size, tokens, m, *same.nothing, embed, TOKENS * NARROW, *same.nothing, weights,
                          ROW + NARROW, out, m, length, step, width]

@same.launch('dspark_markov_asym_p17f_part_kernel')
def best(l):
    high = int(l.template[0])
    l.built_in('how the work is divided', {
        '<1>': {8: 24, 16: 16}.get(high, 32), '<2>': 16 if high == 16 else 32, '<3>': 256})
    l.built_in('both matrices of the drafter have all tokens', {3: TOKENS, 5: TOKENS})
    (logits, tokens, embed, _, head, _, heats, found, mixed, m, depths, depth, rows, first, width, parts, base, scale,
     stride, at, seeds, steps, a, b, short, short_scales, *extra) = l.arguments
    # The first rank sends 12 tokens, and the others fewer.
    count = l.template[4]
    assert l.template[5:] == ['true', count, '0', 'true'] and {mixed, seeds, steps, a, b, *extra} == {'0'}
    assert (rows, width, parts, at) == (str(OWN), str(NARROW), '48', '-1')
    # Ours is told what -1 stands for. Two drafts for one slot read the same logits.
    assert stride in ('0', '-1')
    are_twins = stride == '0'
    m = int(m)
    return f'best{l.template[0]}_int8', [
        logits, (1 if are_twins else m) * int(depths) * OWN, tokens, m, embed, TOKENS * NARROW // 8, head,
        TOKENS * NARROW // 8, short, OWN * NARROW // 8, short_scales, OWN, heats, m, *same.nothing * 7, found, 48 * m,
        *same.nothing, base, scale, m, depths, depth, 0 if are_twins else depths, depth, rows, first, parts,
        count, count, 0]

@same.launch('dspark_asym_lse_final_pack_p17f_kernel')
def join(l):
    found, out, m, parts, *extra = l.arguments
    count = l.template[0]
    assert (l.template, set(extra)) == ([count, count, '0', 'true'], {'0'})
    return f'join_{12 if int(count) > 4 else 4}', [
        found, int(m) * int(parts), *same.nothing * 3, out, m, m, parts, 0, 0, count, count, 0]

@same.launch('dspark_reduce_asym_top16_lse_pack_p17f_kernel')
def choose(l):
    l.not_read('only the CPU looks at the number of further rows and at the prices of a tree', '7.15', '7.17')
    (lists, ranks, seeds, steps, heats, tops, sure, how, step, out, last, m, first, mail, *extra, twin) = l.arguments
    assert (l.template, set(extra), ranks) == (['false', 'true'], {'0'}, '4')
    *words, switches, _, race, _ = how.strip('{}').split()
    assert (switches, race) == ('257', '0')
    words = [int(word, 0) for word in words]
    numbers = [f'{high << 32 | low:#x}' for low, high in zip(words[::2], words[1::2])]
    m = int(m)
    end = int(first) + m if twin == '-1' else int(twin) + 1
    return 'choose_drafts', [
        lists, 4 * m, seeds, m, steps, m, heats, m, tops, m, sure, m, out, end,
        *((last, m) if last != '0' else same.nothing), *((mail, 1) if mail != '0' else same.nothing), *same.nothing * 3,
        *numbers, 1, 1, 0, 0, ranks, m, step, first, 0, twin]

@same.launch('rt_dspark_seed_y_kernel')
def start_second(l):
    root, *of = l.arguments
    return 'start_second', [root, 1, *(it for name in of for it in (name, 2))]

@same.launch('rt_dspark_publish_step_toks_host_kernel')
def publish(l):
    choices, are_choices, first, m, step, mail = l.arguments
    assert are_choices == '1'
    # A choice has 12 words. The mailbox has 64 bytes, of which the fifth word counts the steps, and then the tokens.
    words = (int(first) + int(m)) * 12
    return 'publish_tokens', [choices, words, *(it for part in range(3) for it in (f'{mail}+{64 + 2048 * part}', 512)),
                              f'{mail}+16', 1, 12, 0, first, m, step]

# ---------------------------------------------------------------- the rows in its windows
@same.launch('rt_gather_slot_taps_kernel')
def gather_taps(l):
    taps, slots, out, m, width = l.arguments
    size = same.over(width, 8)
    return 'gather_taps', [taps, '~', slots, m, out, int(m) * size, size]

@same.launch('dspark_main_norm_quant_5120_kernel')
def norm_and_quantize(l):
    x, norm, is_bf16, codes, scales, m, epsilon = l.arguments
    assert (l.template, is_bf16) == (['0'], '1')
    m = int(m)
    return 'norm_and_quantize', [x, m * ROW, *same.nothing, norm, ROW, *coded(codes, scales, m, ROW, 4), epsilon]

@same.launch('rt_dspark_commit_staged_kernel')
def commit_staged(l):
    rows, staged, *windows = l.arguments
    return 'commit_staged', [rows, staged, 24576, *(it for name in windows for it in (name, WINDOW * SLOTS * KEY // 4))]

same.host(r'(?<=<- )h_dspark_seed(\+\d+)?', "ds41-fast sends these from vectors")

# How the slot chooses its tokens is still there from its draft.
same.only('cpp', r'^copy-async h2d d_sample_(seeds|temps|pos|top_ps) <- h_dspark_', "ds41-fast sends these again "
          "before it follows another token", 'draft_follow.*')

# ---------------------------------------------------------------- the start
same.only('rust', r'^(allocate device|fill) d_(token_ids|positions|sample_(seeds|pos|temps|top_ps)) ',
          "ds41-fast has the batches of the drafter where those of the passes are", 'start')
# Buffers that are smaller here.
for each, there, here, reason in (
        ('device d_dspark_seed_pos', 768, 512, "the positions that the last layer keeps have a buffer of their own"),
        ('device d_dspark_step_pack', 8192, 7168, "64 lists of 112 bytes are all that it gets"),
        ('device d_logits_local', 66191360, 24821760, "a batch has no more than 192 rows"),
        ('pinned h_dspark_meta_slab', 6592, 6464, "the last 128 bytes are never sent")):
    same.line(rf'^(allocate {each}) {there}$', rf'\1 {here}', reason)
    if each.startswith('device'): same.line(rf'^(fill {each.split()[1]} 0) {there} ', rf'\1 {here} ', reason)
same.only('rust', r'^(allocate device|fill) d_dspark_kept_pos ', "the same", 'start')
# How `few_codes` adds what its blocks have made.
JOINED = "it has no name there"
same.line(r'^allocate device device\d+ 196608$', 'allocate device d_dspark_joined 196608', JOINED)
same.line(r'^allocate device device\d+ 256$', 'allocate device d_dspark_joins 256', JOINED)
same.only('rust', r'^fill d_dspark_join(ed|s) 0 ', "ds41-fast only clears the second one, on the stream", 'start')
same.only('rust', r'^allocate pinned h_dspark_seed ', "ds41-fast sends these from vectors", 'start')
