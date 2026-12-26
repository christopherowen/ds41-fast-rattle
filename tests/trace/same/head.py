# `mover/src/passes/head.rs` and `states.rs`.

V, ROW, SLOTS, KEPT, TAPS = 32320, 5120, 64, 2048, 3
FAULTS = 'h_fault_sink'

# ds41-fast has the scores and the lists in another order for up to 16 rows. Here they are always where they are for
# more, in words of 4 bytes.
FEW = {('d_cert_coarse', 0): ('d_cert_coarse', 0), ('d_cert_coarse', 1034240): ('d_cert_surv_ids', 129280),
       ('d_cert_coarse', 1071104): ('d_cert_coarse', 0), ('d_cert_coarse', 1588224): ('d_cert_coarse', 64 * V),
       ('d_cert_surv_ids', 0): ('d_cert_surv_ids', 276736), ('d_cert_surv_ids', V): ('d_cert_surv_ids', 0),
       ('d_cert_surv_ids', 2 * V): ('d_cert_surv_ids', 309056), ('d_cert_surv_ids', 3 * V): ('d_cert_surv_ids', 64640)}

def place(argument, rows):
    if rows > 16: return argument
    name, _, offset = argument.partition('+')
    name, word = FEW[name, int(offset or 0) // 4]
    return f'{name}+{4 * word}' if word else name

def sampled(argument, m):
    norms, seeds, positions, heats, *_ = argument[1:-1].split()
    return [norms, m, seeds, m, positions, m, heats, m]

def first(argument):
    """The first token of this rank, which has a quarter of the vocabulary."""
    token = argument[1:-1].split()[4]
    assert int(token) % V == 0
    return token

@same.launch('rt_cert_int8_xnorm_init_kernel')
def start_rows(l):
    x, norms, best, tokens, counts, rows, width = l.arguments
    m = int(rows)
    assert l.template == ['true']
    return 'start_rows_chained', [x, ROW * m, norms, m, best, m, tokens, m, counts, max(m, 3), m, width]

@same.launch('g16_stage1_kernel')
def scan(l):
    l.not_read('the gap behind the last number', '3.5')
    l.built_in('how the work is divided', {'<1>': (8, 16) if int(l.template[0]) <= 16 else 16, '<2>': 2})
    x, codes, bounds, rows, logits, most, found, m = l.arguments
    m, (most_rows, words, _) = int(m), l.template
    name = f'scan_{most_rows}' + (f'_{words}w' if int(most_rows) <= 16 else '')
    return name, [x, 640 * m, codes, 90 * V * 2, bounds, V, *sampled(rows, m), place(logits, m), V * m,
                  place(most, m), V * m, place(found, m), 768 * m, first(rows)]

@same.launch('g16_seed_kernel')
def seed_rows(l):
    l.not_read('the gap behind the last number', '2.5')
    x, head, rows, found, count, best, sent, every, top = l.arguments
    m = int(l.grid)
    assert every == '0'
    return 'seed_rows', [x, 640 * m, head, 640 * V, *sampled(rows, m), place(found, m), 768 * m, best, m, sent, m,
                         *same.nothing, count, top, first(rows)]

@same.launch('g16_merge_kernel')
def join_bounds(l):
    gathered, best, m = l.arguments
    m = int(m)
    return f'join_bounds_{l.block}', [gathered, 4 * m, best, m]

@same.launch('p17c_cert_filter_f32_m16_kernel')
def keep_tokens_16(l):
    most, best, ids, masks, count, m, tokens, room = l.arguments
    m = int(m)
    assert (l.template, tokens, room) == (['true'], str(V), str(V))
    return 'keep_tokens_16_chained', [place(most, m), V * m, best, m, place(ids, m), V, place(masks, m), V, count, 1, V]

@same.launch('g16_filter_wide_kernel')
def keep_tokens_64(l):
    most, best, ids, masks, count, m = l.arguments
    m = int(m)
    return 'keep_tokens_64_chained', [most, V * m, best, m, ids, V, masks, V, count, 1, V]

@same.launch('g16_stage2_kernel')
def scan_rests(l):
    l.not_read('the gap behind the last number', '3.5')
    x, codes, bounds, rows, logits, best, ids, masks, count, left, masks_left, finer, m = l.arguments
    m = int(m)
    assert finer == '0' and count == 'd_cert_n_surv'
    return f'scan_rests_{l.template[0]}', [
        x, 640 * m, codes, 180 * V, bounds, V, *sampled(rows, m), place(logits, m), V * m, best, m, place(ids, m), V,
        place(masks, m), V, count, 1, count + '+4', 1, place(left, m), V, place(masks_left, m), V, *same.nothing,
        first(rows)]

@same.launch('g16_exact_kernel')
def score_list(l):
    l.not_read('the gap behind the last number', '2.5')
    x, head, rows, ids, masks, count, scores, m = l.arguments
    m, most = int(m), int(l.template[0])
    # The masks of the board are after its scores there, and 32 bytes of them are never used.
    if most > 16: l.shared = str(int(l.shared) - 32)
    return f'score_list_{most}', [x, 640 * m, head, 640 * V, *sampled(rows, m), place(ids, m), V, place(masks, m), V,
                                  count, 1, place(scores, m), V * (16 if most == 16 else 64), first(rows)]

@same.launch('g16_final_kernel')
def best_of_list(l):
    l.not_read('the scores have the temperature and the chance already', '3.1', '3.2', '3.3')
    l.not_read('the gap behind the last number', '3.5')
    scores, ids, count, rows, best, tokens, top, stride = l.arguments
    m, room = int(l.grid), int(l.template[0])
    # Where it says which row was bad is a global of the original's module.
    return 'best_of_list', [place(scores, m), V * room, place(ids, m), V, count, 1, sampled(rows, m)[0], m, best, m,
                            tokens, m, FAULTS + '+772', 1, top, stride, room, first(rows)]

@same.launch('rt_lm_head_pack_arg_cands_kernel')
def pack_candidates(l):
    if l[4] == '0': l.not_read('nobody notes faults', 5)
    scores, tokens, out, m, fault, cleared, *slots = l.arguments
    m = int(m)
    # Slots have started over here that had not in the traced original. Its driver leaves out what the engine does then.
    if fault != '0':
        l.not_compared('slots have started over here that had not in the traced original', 5)
        cleared = '~'
    given = [part for words in zip(slots, (SLOTS, SLOTS, SLOTS, m, m)) for part in words]
    if slots == ['0'] * 5: given = same.nothing * 5
    return 'pack_candidates_early' if l.template == ['true'] else 'pack_candidates', [
        scores, m, tokens, m, out, m, *((fault, 1) if fault != '0' else same.nothing), cleared, *given]

@same.launch('rt_lm_head_reduce4_argmax_kernel')
def best_of_ranks(l):
    gathered, own, m = l.arguments
    return 'best_of_ranks', [gathered, 4 * int(m), own, m]

@same.launch('rt_capture_last_hidden_kernel')
def last_hidden(l):
    l.built_in('the size of a row', {7: ROW})
    streams, weighed, slots, all_rows, kept, m, room, width = l.arguments
    m, room = int(m), int(room)
    all_rows = (all_rows, ROW * room) if all_rows != '0' else same.nothing
    return 'last_hidden_early' if l.template == ['true'] else 'last_hidden', [
        streams, 4 * ROW * m, weighed, 4 * m, slots, m, *all_rows, kept, ROW * SLOTS, m, room]

def means(all_rows, tail):
    return [*((all_rows, ROW * TAPS * KEPT) if all_rows != '0' else same.nothing),
            *((tail, ROW * TAPS * 128) if tail != '0' else same.nothing)]

@same.launch('rt_capture_mhc_mean_tap_kernel')
def mean_tap(l):
    l.built_in('the size of a row', {8: ROW})
    streams, slots, all_rows, kept, m, room, taps, tap, width, tail, tail_from = l.arguments
    m = int(m)
    return 'mean_tap', [streams, 4 * ROW * m, slots, m, *means(all_rows, tail), kept, ROW * TAPS * SLOTS, m, room, taps,
                        tap, tail_from]

# In blocks of a quarter each.
@same.launch('rt_sp_mhc_mean_tap_local_kernel')
def mean_tap_of_block(l):
    l.built_in('the size of a row', {3: ROW})
    streams, out, m, width = l.arguments
    m = int(m)
    return 'mean_tap', [streams, 4 * ROW * m, *same.nothing, out, ROW * m, *same.nothing,
                        *same.nothing, m, m, 1, 0, 0]

@same.launch('rt_sp_scatter_taps_kernel')
def place_taps(l):
    l.built_in('the size of a row', {8: ROW})
    rows, slots, all_rows, kept, m, room, taps, tap, width, tail, tail_from = l.arguments
    m = int(m)
    return 'place_taps', [rows, ROW * m, slots, m, *means(all_rows, tail), kept, ROW * TAPS * SLOTS,
                          m, room, taps, tap, tail_from]

same.line(r'^ring best \((\d+)\)', lambda found: f'ring gather_host ({16 * int(found[1])})',
          "each rank gets all candidates at once, and compares them itself")

same.host('(?<=<- )h_first_stream', "ds41-fast sends this from its stack")
for part, there, size in ('seeds', 393664, 8), ('spos', 524864, 8), ('temps', 656064, 4):
    same.line(rf'^(copy-async h2d d_pass\+{there} <-) host {size} ', rf'\1 h_fwd_{part} {size} ',
              "in `sample`, ds41-fast sends this from its stack")
RESULT = "the token and its score come the way that they do for several prompts"
same.only('cpp', r'^copy-async d2h host <- d_arg_', RESULT, '(masked_)?sample')
same.only('rust', r'^launch pack_candidates |^copy-async d2h h_lm_arg_out ', RESULT, '(masked_)?sample')

# Rows of slots, and not of the longest pass.
for name, there, own in ('device d_arg_scores', 131104, 1536), ('device d_arg_ids', 65552, 768), \
        ('pinned h_lm_arg_out', 262208, 3072):
    for line in f'allocate {name} ', f'fill {name.split()[1]} 0 ':
        same.line(rf'^{line}{there}\b', line + str(own), "no more than 192 rows get a token")
same.only('rust', r'^(allocate device|fill) d_cert_(best_lb|seed_v) ', "no name in the trace of ds41-fast", 'start')
same.only('rust', '^allocate pinned h_first_stream ', "what ds41-fast has on its stack", 'start')
same.line('^(allocate pinned h_fault_sink 780)$', r'\1 flags 2', "what kernels read, and the flag changes nothing")
