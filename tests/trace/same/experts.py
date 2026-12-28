# `mover/src/layers/experts.rs` and `mover/src/packed.rs`. A row chooses six of 384 experts, and has 576 numbers in
# between.

ROW, INNER, EXPERTS, CHOSEN = 5120, 576, 384, 6
WORDS = EXPERTS * (ROW + 2)

def part(name, count, by=1):
    """`count` numbers per row or pair, `by` in an element of the slice here."""
    return [name, count // by]

def rows(codes, scales, m, code=16, scale=1):
    """Rows of the input in fp8, with as many bytes in an element."""
    return [codes, m * ROW // code, scales, m * ROW // 32 // scale]

def pairs(m, *names):
    return [it for name in names for it in (name, CHOSEN * m)]

def middle(codes, scales, count, code=1):
    """What is between the two steps, for rows or pairs."""
    return [codes, count * INNER // code, scales, count * INNER // 32]

def lists(active, starts, *count):
    return [active, EXPERTS, starts, EXPERTS + 1, *([count[0], 1] if count else [])]

def tables(*names):
    return [it for name in names for it in (name, EXPERTS)]

def matrix(weight, scale, columns, word=16):
    """A matrix in fp8 that has 576 numbers on its other side."""
    return [weight, columns * INNER // 16, scale, columns * INNER // 1024 // word]

def tiles(experts, rows, count, most=4096):
    return [experts, most, rows, most, count, 1]

# ---------------------------------------------------------------- which experts
@same.launch('rt_router_topk6_pack_csr_fused_kernel')
def pick_and_list(l):
    (scores, bias, bf16, m, ids, weights, active, starts, of, shares, places, slots, count, tile, *made,
     work) = l.arguments
    assert bf16 == '0'
    m = int(m)
    return 'pick_and_list', [scores, EXPERTS * m, bias, EXPERTS, *same.nothing, m, *pairs(m, ids, weights),
                             *lists(active, starts), *pairs(m, of, shares, places, slots), count, 1, tile,
                             *tiles(*made), work, 2, *same.nothing]

@same.launch('rt_router_topk6_csr_pdl_p15i_kernel')
def pick_and_list_few(l):
    l.built_in('its number of threads', {'<1>': l.block})
    scores, bias, bf16, ids, weights, active, starts, of, shares, places, slots, count, work, m, tap = l.arguments
    assert (l.template[3:], bf16) == (['true', '(ds41::decode_fused::RouterSelect)1'], '0')
    m, early = int(m), '_early' * (l.template[0] == 'true')
    # In four layers of small passes, rank 0 also keeps the experts for the engine.
    kept = [tap, CHOSEN * m] if tap != '0' else same.nothing
    return f'pick_and_list_{l.template[2]}{early}', [
        scores, EXPERTS * m, bias, EXPERTS, *same.nothing, *pairs(m, ids, weights), *lists(active, starts),
        *pairs(m, of, shares, places, slots), count, 1, work, 2, m, *kept, *same.nothing]

@same.launch('rt_router_topk6_canonical_kernel')
def pick_experts(l):
    if l[10] == '0': l.built_in('there are no pictures', {8: 0})
    scores, bias, bf16, ids, weights, m, packed, stride, theirs, theirs_bf16, marks, first, step = l.arguments
    assert (bf16, theirs_bf16) == ('0', '0')
    m, words = int(m), same.over(stride, 4)
    sent = [packed, m * words] if packed != '0' else same.nothing
    images = [theirs, EXPERTS, *same.nothing, marks, 16384] if marks != '0' else [*same.nothing * 3]
    return 'pick_experts', [scores, EXPERTS * m, bias, EXPERTS, *same.nothing, *pairs(m, ids, weights), m, *sent,
                            words or '~', *images, first, step, *same.nothing]

@same.launch('rt_moe_pack_csr_kernel')
def list_pairs(l):
    ids, weights, m, active, starts, of, shares, places, slots, count, tile, *made, work = l.arguments
    m = int(m)
    return 'list_pairs', [*pairs(m, ids, weights), m, *lists(active, starts), *pairs(m, of, shares, places, slots),
                          count, 1, tile, *tiles(*made), work, 2]

COUNTS = 48 * EXPERTS

@same.launch('rt_moe_pack_csr_hist_kernel')
def count_experts(l):
    ids, all, counts = l.arguments
    return 'count_experts', [ids, all, counts, COUNTS, -(-int(all) // 48)]

@same.launch('rt_moe_pack_csr_scan_kernel')
def place_experts(l):
    counts, active, starts, count, tile, *made = l.arguments
    return 'place_experts', [counts, COUNTS, *lists(active, starts, count), *tiles(*made), tile]

@same.launch('rt_moe_pack_csr_scatter_kernel')
def scatter_pairs(l):
    ids, weights, all, counts, *made = l.arguments
    return 'scatter_pairs', [ids, all, weights, all, counts, COUNTS, *(it for name in made for it in (name, all))]

@same.launch('rt_moe_split_sparse_dense_w1w3_kernel')
def split_experts(l):
    starts, count, few, tile, most, sparse, sparses, *made, work = l.arguments
    return 'split_experts', [starts, EXPERTS + 1, count, 1, few, tile, sparse, EXPERTS, sparses, 1,
                             *tiles(*made, int(most)), work, 1]

# ---------------------------------------------------------------- the first step
def first(l):
    """What all kernels of the first step have in front, its tables, and the two buffers that it writes."""
    x, scales, of, shares, starts, active, *rest = l.arguments
    return [x, '~', scales, '~', of, '~', shares, '~', starts, EXPERTS + 1, active, EXPERTS], rest[:6], rest[6:8]

@same.launch('rt_moe_decode_w1w3_p13c_k32pp_kernel')
def first_step(l):
    l.built_in('the sizes of an expert', {14: ROW, 15: INNER})
    before, at, made = first(l)
    row, inner, count, work, some = l.arguments[14:]
    assert (l.template[0], row, inner) == ('16', str(ROW), str(INNER)) or l.template[0] == '8'
    name = f'first_{l.template[0]}' + '_early' * (l.template[1] == 'true')
    given = [*before, *tables(*at), made[0], '~', made[1], '~', INNER, count, 1, work, 1,
             *([some, EXPERTS] if some != '0' else same.nothing)]
    # The drafter's layers have fewer experts.
    fewer = {EXPERTS: 128, EXPERTS + 1: 129} if at[0].startswith('mtp.') else {}
    return name, [fewer.get(it, it) for it in given]

@same.launch('rt_moe_decode_w1w3_p15i_k16seq_kernel')
def first_step_of_one(l):
    assert l.template[0] == '16'
    name, given = first_step(l)
    return 'first_16_short' + '_early' * (l.template[1] == 'true'), given

@same.launch('rt_prefill_moe_w1w3_a4_opt_kernel')
def first_step_in_tiles(l):
    l.built_in('the size of a row', {17: ROW})
    x, scales, of, shares, starts, active, experts, places, count, *at = l.arguments
    at, (codes, code_scales, row, inner) = at[:6], at[6:]
    return f'copied_{l.template[0]}', [
        x, '~', scales, '~', of, '~', shares, '~', starts, EXPERTS + 1, active, EXPERTS, *tiles(experts, places, count),
        *tables(*at), codes, '~', code_scales, '~', inner]

def sink(of):
    """Where the pair sends its sums."""
    words = of.strip('{}').split()
    if words[2] == '0': assert words.pop(3) == '0'  # No address, but two numbers.
    control, state, waves, op, flags, m, split, mode, gap = words
    assert gap == '0'
    return [mode, control, 1, state, 1, *([waves, 1] if waves != '0' else same.nothing),
            'ring_control', same.ring_bytes], [op, flags, m, split]

@same.launch('rt_moe_decode_w1w3_lpt_redasync_kernel')
def first_step_at_once(l):
    # The kernel would tell `down_early` itself that it may start. `cuda-core` can't launch it so.
    l.built_in('the sizes of an expert', {14: ROW, 15: INNER})
    l.built_in('how it sends', {'<0>': 2 if l.template[1] == 'true' else 1})
    l.built_in('the lists for more than 8 rows come with faster tiles of 8 rows', {'<2>': l.template[1]})
    same.signals += 'signals' in l.marks
    l.marks = [mark for mark in l.marks if mark not in ('signals',) and not mark.startswith('ev_')]
    before, at, made = first(l)
    row, inner, count, counts, to = l.arguments[14:]
    mode, end = sink(to)
    m = int(end[2])
    x, _, scales, _, of, _, shares, _, *rest = before
    before = [x, m * ROW // 16, scales, m * ROW // 512, of, CHOSEN * m, shares, CHOSEN * m, *rest]
    name = 'up_early' if l.template[1] == 'true' else 'up_early_8'
    return name, [*before, *tables(*at), *middle(*made, CHOSEN * m), INNER, count, 1, counts, 784, *mode, *end]

# ---------------------------------------------------------------- the second step
def last(l):
    """How many rows of an expert the kernel takes at once: 16 or twice as many, or only half as many."""
    assert l.template[0] == str(INNER) and l.template[3] == 'true'
    return 'last_' + {('1', 'true'): '8', ('1', 'false'): '16', ('2', 'false'): '32'}[l.template[1], l.template[5]]

@same.launch('rt_moe_decode_w2_fast_p13c_kernel')
def second_step(l):
    l.built_in('how the work is divided, and it tells nobody that it is done', {'<2>': 2, 15: 0, 16: 0})
    codes, scales, starts, active, count, w, s, o, out, stride, work, of, slots, shared, turns, *ends = l.arguments
    name = last(l) + '_early' * (l.template[4] == 'true')
    return name, [codes, '~', scales, '~', starts, EXPERTS + 1, active, EXPERTS, count, 1, *tables(w, s, o), out, '~',
                  stride, work, 1, of, '~', slots, '~', shared, '~', turns, '~', '~', *same.nothing * 4, 0, 0]

@same.launch('rt_moe_decode_w2_wormhole_p15o_kernel')
def second_step_in_waves(l):
    l.built_in('how the work is divided', {'<2>': 2})
    assert l.template[6].endswith((')2', ')1')), l.template
    l.built_in("the ring's own types", {
        '<8>': 'ds41::comm::GpuDirectRingControl', '<9>': 'ds41::comm::GpuRingDevState'})
    l.built_in('it waits for nobody, and notes no times', {19: 0, 20: 0})
    (codes, scales, starts, active, count, w, s, o, out, m, stride, work, of, slots, shared, turns, control, state,
     waves, *ends) = l.arguments
    m, halves = int(m), {'2': 1, '1': 0}[l.template[6][-1]]
    return last(l) + '_waves' + '_early' * (l.template[4] == 'true'), [
        *middle(codes, scales, CHOSEN * m, 16), starts, EXPERTS + 1, active, EXPERTS, count, 1, *tables(w, s, o), out,
        m * ROW // 4, stride, work, 1, *pairs(m, of, slots), shared, m * ROW // 4, turns, m * ROW // 64, m, control, 1,
        state, 1, waves, 1, 'ring_control', same.ring_bytes, halves, l.template[7]]

@same.launch('rt_moe_decode_w2_lpt_redasync_kernel')
def second_step_at_once(l):
    l.built_in('the size of a row, and tables with descriptions', {15: ROW, '7.1': 1})
    l.not_read('the gap behind the last word', '7.2')
    l.built_in('how it sends', {'<0>': 1 if l.template[1] == 'false' else 2})
    l.built_in('the lists for more than 8 rows come with faster tiles of 8 rows', {'<4>': l.template[1]})
    if l.template[1] == 'false': l.built_in('tiles of 8 rows are never 32 rows', {'<2>': 'false'})
    (codes, scales, starts, active, count, w, s, o, of, slots, shared, apart, out, turns, counts, row, to,
     spins) = l.arguments
    mode, end = sink(to)
    m, words = int(end[2]), o.strip('{}').split()[0]
    same.rows_of_waves = m
    name = 'down_early_' + ('8' if l.template[1] == 'false' else '32' if l.template[2] == 'true' else '16')
    return name, [*middle(codes, scales, CHOSEN * m, 16), starts, EXPERTS + 1, active, EXPERTS, count, 1,
                  *tables(w, s, words + '_at'), 'true',
                  *pairs(m, of, slots), shared, m * ROW // 4, apart, CHOSEN * m * ROW // 4, out, m * ROW // 4,
                  turns, m * ROW // 64, counts, 784, ROW, *mode, *end, spins]

# ---------------------------------------------------------------- the shared product
@same.launch('rt_prefill_mxfp8_narrow_k64_s4_kernel')
def project_shared_narrow(l):
    if l.template != ['(ds41::prefill_attn_opt::NarrowOut)2']: return same.narrow_product(l)
    l.built_in('it makes codes of both matrices with one group', {
        **{f'0.{word}': 0 for word in (6, 7, 8, 9, 16, *range(20, 25))}, '0.17': ROW, '0.18': ROW, '0.19': ROW // 32})
    l.not_read('the gap behind the last number', '0.25')
    x, scales, *of = l.arguments[0].strip('{}').split()
    w, (codes, code_scales, halves, arrived, m, inner) = of[:4], of[8:14]
    m = int(m)
    return 'project_shared_narrow', [
        *rows(x, scales, m, 16, 2), *gates(w, 2), *middle(codes, code_scales, m, 4), halves, 128 * INNER // 2,
        arrived, INNER // 32, m, inner, *[ROW // 64] * 3]

def gates(w, scale=1):
    """The two matrices of the first step."""
    both = (w[:2], w[2:])
    return [it for its, scales in both for it in (its, INNER * ROW // 16, scales, INNER * ROW // 1024 // scale)]

@same.launch('router_shared_ldg256')
def score_and_gate(l):
    x, scales, *w, sums, arrived, codes, code_scales, floats, gate, scores, m = l.arguments
    m = int(m)
    return 'score_and_gate' + '_early' * (l.template == ['true']), [
        *rows(x, scales, m), *gates(w), sums, 2 * INNER * m, arrived, '~', *middle(codes, code_scales, m),
        floats, m * ROW // 8, gate, EXPERTS * ROW // 8, scores, EXPERTS * m, m]

@same.launch('rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel')
def shared_and_router(l):
    l.built_in('how the work is divided', {'<1>': 8, '<2>': 3 if l.template[0] == '16' else 2,
                                           '<5>': 3 if l.template[0] == '48' else 4})
    l.built_in('it does not pick experts, so it needs no bias', {'<4>': 'false', 13: 0, 14: 0})
    x, scales, *w = l.arguments[:6]
    sums, arrived, codes, code_scales, inner, floats, gate, _, _, scores = l.arguments[6:16]
    assert set(l.arguments[16:-2]) == {'0'} and (inner, l.arguments[-1]) == (str(INNER), str(ROW))
    m = int(l.arguments[-2])
    return f'shared_and_router_{l.template[0]}' + '_early' * (l.template[3] == 'true'), [
        *rows(x, scales, m), *gates(w), sums, 2 * INNER * m, arrived, '~', *middle(codes, code_scales, m), INNER,
        floats, m * ROW // 8, gate, EXPERTS * ROW // 8, scores, EXPERTS * m, m, ROW // 32]

@same.launch('rt_shared_w1w3_swiglu_quant_decode_kernel')
def gate_rows(l):
    x, scales, *w, codes, code_scales, m, inner, row = l.arguments
    assert (l.template, inner, row) == (['2'], str(INNER), str(ROW))
    m = int(m)
    return 'gate_32_rows', [*rows(x, scales, m), *gates(w), *middle(codes, code_scales, m), m, INNER]

@same.launch('wide')
def apart(l):
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '2.10', '2.11', '2.12')
    x, scales, view, out, m, room, groups = l.arguments
    assert l.template == ['576u', 'false']
    m, (extra, small, frequent, _) = int(m), same.packed(view)
    return 'apart_576', [*middle(x, scales, m, 4), *extra, *small, frequent, ROW, out, m * ROW, m, room, groups]

# ---------------------------------------------------------------- the start
# A table of the experts' matrices has slices here, with a length after each address: 16 bytes for each expert.
def table(l):
    of, kind = l[2], l[3]
    rows, columns = (ROW, INNER) if of[1] == '2' else (INNER, ROW)
    # Weights are counted in 16 bytes. Each row of the scales has a byte before them, which says how they are packed.
    each = rows if kind == 'rows' else rows * columns // 32 if of[0] == 'w' else rows * (1 + columns // 32)
    return f'{l[1]}{of}_{kind} <- host {2 * int(l[4])} = {l[5]} each {each} '

TABLE = r'ffn\.experts\.)([ws][123])_(at|rows)'
same.line(rf'^(copy h2d \S+\.{TABLE} <- host (\d+) = (\S+) ', table, "the kernels check the lengths")
same.line(rf'^(allocate device \S+\.{TABLE} (\d+)$', lambda l: f'{l[1]}{l[2]}_{l[3]} {2 * int(l[4])}',
          "the kernels check the lengths")

for layer in range(40): same.name(f'device{1512 + same.shift - (same.rank != 0) + layer}', f'layers.{layer}.ffn.experts.w2.words')

@same.launch('build_w2_table')
def table_of_scales(l):
    words, scales, starts = l.arguments
    l.stream = 'stream'  # ds41-fast makes one for each table, and waits for it.
    return 'table_of_scales', [words, EXPERTS, f'{words}+{8 * EXPERTS}', EXPERTS * ROW, *tables(scales, starts)]

same.only('rust', r'^(allocate device|copy h2d) \S+\.ffn\.experts\.w2\.words_at ', "the kernels check the lengths",
          'start')
same.only('rust', r'^([|>] )?record ev_w1w3_pdl\[',
          "`cuda-core` has no launch with an event that the kernel itself signals")

# So each of these launches is two steps of a graph here.
same.signals = 0
def none_yet(line):
    same.signals = 0
    return line[0]
same.line(r'^capture graph', none_yet, "the launches from here on that signal an event are counted")
same.line(r'^(captured graph\d+ steps )(\d+)$', lambda line: line[1] + str(int(line[2]) + same.signals),
          "a launch that signals an event is two steps here")
