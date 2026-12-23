"""The choice of a token, kernels/head."""
from inputs import *
from ptx import Call, Slice, Struct, main, test

def out(b, *names):
    """Slices that a kernel without proofs writes: its PTX doesn't say how large their elements are."""
    return [Slice(n, b[n].size) for n in names]


# ---------------------------------------------------------------- tap.rs
def blocks_of_32(rng, rows, width):
    """bf16 rows whose groups of 32 have scales of their own, one of them all zeros, and an infinity and a NaN."""
    it = np.concatenate([bf16(rng, 32, k, k + 6) for k in rng.integers(-60, 60, rows * width // 32)]); it[32:64] = 0x8000; it[70] = 0x7F80; it[100] = 0xFFC1
    it[128:160] = rng.integers(0, 2, 32) << 15 | 0x7F7F; return it.reshape(rows, width)


def quantize(rng, picked, rows=3, width=1280):
    b = dict(x=blocks_of_32(rng, 5 if picked else rows, width), rows=i32(4, 0, 2), codes=junk(rng, (rows, width), np.uint8), scales=junk(rng, (rows, width // 32), np.uint8)); grid = -(-rows * width // 512)
    return b, Call(f'rt_act_quant_mxfp8_bf16_kernel<{"true" if picked else "false"}>', grid, 128, ['x', 'codes', 'scales', rows, width, 'rows' if picked else None]), \
        Call('quantize_chosen_rows' if picked else 'quantize_rows', grid, 128, [Slice('x')] + [Slice('rows')] * picked + [Slice('codes'), Slice('scales')] + [width // 32] * picked)


@test('quantize_rows')
def _(rng): return quantize(rng, False)
@test('quantize_chosen_rows')
def _(rng): return quantize(rng, True)


@test('gather_taps')
def _(rng, rows=3, width=3000):
    return dict(taps=junk(rng, (4, width), np.uint16), slots=i32(3, 0, 2), out=junk(rng, (rows, width), np.uint16)), Call('rt_gather_slot_taps_kernel', (2, 4), 256, ['taps', 'slots', 'out', rows, width]), \
        Call('gather_taps', (2, 4), 256, [Slice('taps'), Slice('slots'), Slice('out', rows * width // 8), width // 8])


@test('publish_tokens', cases=[dict(wide=True, rows=32), dict(wide=False, rows=3), dict(wide=True, rows=3, grid=2)])
def _(rng, wide, rows, grid=1, step=2, first=5):
    words, most = 12 if wide else 4, 512; b = dict(records=junk(rng, (first + rows, words), np.int32), box=junk(rng, 16 + 3 * most, np.uint32))
    tokens, published = 64, 16
    return b, Call('rt_dspark_publish_step_toks_host_kernel', grid, 32, ['records', wide, first, rows, step, 'box']), \
        Call('publish_tokens', grid, 32, [Slice('records')] + [Slice('box', most, tokens + 4 * most * k) for k in range(3)] + [Slice('box', 1, published), words, 0 if wide else 2, first, rows, step])


# ---------------------------------------------------------------- certify.rs
def ordered(x): """An f64 as an integer in the same order."""; it = np.asarray(x, np.float64).view(np.uint64); return np.where(it >> np.uint64(63) != 0, ~it, it ^ np.uint64(1 << 63))
def early(name, on): """The kernel's name with its template argument for a chained launch."""; return f'{name}<{"true" if on else "false"}>'


HEAD_ROW, FAULTS = 3 * 64 + 1, dict(g_fault_sink='sink')  # where a report of a row goes: FaultSink::head_row
def sink(rng): return junk(rng, 3 * 64 + 3, np.uint32)
def reported(on=True): return Slice('sink', int(on), 4 * HEAD_ROW)


def start_rows(rng, on, rows, width):
    x = bf16_any(rng, (rows, width)); x[0] = bf16(rng, width); x[-1, 7] = 0x7F80
    if rows > 1: x[1] = 0
    if rows > 2: x[2, 9] = 0x7FC1
    b = dict(x=x, norms=junk(rng, rows, np.float32), best=junk(rng, rows, np.uint64), tokens=junk(rng, rows, np.uint64), counts=junk(rng, max(rows, 3), np.uint32))
    return b, Call(early('rt_cert_int8_xnorm_init_kernel', on), rows + 1, 256, [*b, rows, width]), Call('start_rows' + '_chained' * on, rows + 1, 256, [*map(Slice, b), rows, width])


@test('start_rows', cases=[dict(rows=n, width=w) for n, w in ((1, 5120), (2, 700), (5, 5120))])
def _(rng, rows, width): return start_rows(rng, False, rows, width)
@test('start_rows_chained', cases=[dict(rows=n, width=5120) for n in (1, 5)])
def _(rng, rows, width): return start_rows(rng, True, rows, width)


def best_of_parts(rng, on, rows, parts, bad, null=False):
    scores = rng.choice([1.5, 1.25, -3.0, -1e300], (rows, parts)) * rng.choice([1, 1, 1.0001], (rows, parts)); norms = floats(rng, rows, zeros=0).__abs__(); ids = rng.integers(0, 40, (rows, parts)).astype(np.int32)
    if bad == 'none': scores[2] = -1e300
    if bad == 'score': scores[1, 3] = np.inf
    if bad == 'norm': norms[3] = 1e-31
    if bad == 'big norm': norms[0] = np.inf
    b = dict(scores=scores, ids=ids, out=junk(rng, rows, np.float64), chosen=junk(rng, rows, np.int32), norms=norms, sink=sink(rng))
    return b, Call(early('rt_cert_int8_rescore_final_kernel', on), rows + 1, 32, ['scores', 'ids', 'out', 'chosen', rows, parts, 7000, 'norms'], sets={} if null else FAULTS), \
        Call('best_of_parts' + '_chained' * on, rows + 1, 32, [*map(Slice, list(b)[:5]), reported(not null), parts, 7000])


PARTS = [dict(rows=4, parts=48, bad='none'), dict(rows=4, parts=20, bad='score'), dict(rows=5, parts=70, bad='norm'), dict(rows=2, parts=48, bad='big norm', null=True)]
@test('best_of_parts', cases=PARTS)
def _(rng, **how): return best_of_parts(rng, False, **how)
@test('best_of_parts_chained', cases=PARTS)
def _(rng, **how): return best_of_parts(rng, True, **how)


def keep_tokens(rng, cpp, rust, rows, words, short=False, tokens=32320, shown=True):
    """`short`: the list has too few places. About one token in 200 stays, and an f32 bound is one of the scores."""
    most = rng.normal(size=(rows, tokens)).astype(np.float32); best = np.sort(most, 1)[:, -max(1, tokens // 200 // rows)].astype(np.float64); best[::3] += 1e-9; best[1::3] -= 1e-9; most[0, 5] = np.inf
    if rust == 'keep_tokens_96': most[rows - 1, 11] = np.nan
    room = 50 if short else tokens; blocks = -(-tokens // 256)
    b = dict(most=most, best=ordered(best), ids=junk(rng, room, np.int32), masks=junk(rng, room * words, np.uint32).view(np.uint64 if words > 1 else np.uint32), counts=i32(0, 3))
    return b, Call(cpp, blocks, 256, [*b, rows] + ([tokens, room] if shown else []), jobs=1), Call(rust, blocks, 256, [Slice('most'), Slice('best'), *out(b, 'ids', 'masks'), Slice('counts', 1), tokens], jobs=1)


@test('keep_tokens_16', cases=[dict(rows=16), dict(rows=3, short=True), dict(rows=1, tokens=1000)])
def _(rng, **how): return keep_tokens(rng, 'p17c_cert_filter_f32_m16_kernel<false>', 'keep_tokens_16', words=1, **how)
@test('keep_tokens_16_chained', cases=[dict(rows=16), dict(rows=3, short=True)])
def _(rng, **how): return keep_tokens(rng, 'p17c_cert_filter_f32_m16_kernel<true>', 'keep_tokens_16_chained', words=1, **how)
@test('keep_tokens_64', cases=[dict(rows=64), dict(rows=17, short=True)])
def _(rng, **how): return keep_tokens(rng, 'p17c_cert_filter_f32_wide_kernel', 'keep_tokens_64', words=2, **how)
@test('keep_tokens_64_chained', cases=[dict(rows=64), dict(rows=17)])
def _(rng, **how): return keep_tokens(rng, 'g16_filter_wide_kernel', 'keep_tokens_64_chained', words=2, shown=False, **how)
@test('keep_tokens_96', cases=[dict(rows=96), dict(rows=65, short=True), dict(rows=20, tokens=1000)])
def _(rng, **how): return keep_tokens(rng, 'p17c_cert_filter_f32_m96_kernel', 'keep_tokens_96', words=4, **how)


# ---------------------------------------------------------------- packed.rs
TOKENS = 32320


@test('pack_head', fused='ptxas 13.5.79 leaves the 64 products of the C++ apart: 204 mul.f32 give 204 FMUL')
def _(rng, tokens=16):
    weights = np.concatenate([bf16(rng, HIDDEN // 16, k, k + 5) for k in rng.integers(-34, -3, tokens * 16)]).reshape(tokens, HIDDEN); weights[1] = bf16_any(rng, HIDDEN); weights[2, 40] = 0x7FC1; weights[3, 77] = 0xFF80; weights[4] = 0; weights[5, :32] = 0x7F7F
    b = dict(weights=weights, coarse=junk(rng, (tokens, 1440), np.uint16), rest=junk(rng, (tokens, 1440), np.uint16), bounds=junk(rng, tokens, np.float32), finer=junk(rng, tokens, np.float32))
    return b, Call('g16_build_kernel', tokens, 160, list(b)), Call('pack_head', tokens, 160, [Slice('weights'), *out(b, 'coarse', 'rest', 'bounds', 'finer')])


def rows_of(rng, rows):
    """How each row of X chooses its token. Some are greedy, one of them by a temperature that is no number."""
    temps = rng.choice([0.7, 1.0, 1.3, 0.01, 40], rows).astype(np.float32); temps[1::4] = 0; temps[2:3] = np.nan; temps[5:6] = -1
    return dict(norms=np.sqrt(rng.uniform(50, 200, rows)).astype(np.float32), seeds=junk(rng, rows, np.uint64), pos=rng.integers(0, 1 << 40, rows).astype(np.uint64), temps=temps)


ROWS, ROW_NAMES = Struct('4Qi4x', 'norms', 'seeds', 'pos', 'temps', 3 * TOKENS), ('norms', 'seeds', 'pos', 'temps')
def codes(rng, *shape):
    """4-bit codes and their scales, all for weights of about 2^-7."""
    it = junk(rng, (*shape, 1152), np.uint8); it[..., :128] = rng.integers(216, 232, (*shape, 128)); return it


def scan(rng, cpp, rust, rows, warps, blocks, only, size):
    """A few blocks of a grid, with all of their groups. `size` is that of the shared memory in KB."""
    many = blocks * warps
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), codes=codes(rng, TOKENS // 8, 20), bounds=rng.uniform(0.02, 0.08, TOKENS).astype(np.float32), **rows_of(rng, rows), logits=junk(rng, (rows, TOKENS), np.float32), most=junk(rng, (rows, TOKENS), np.float32), best=junk(rng, (rows, many), np.uint64))
    b['bounds'][::9] = np.inf; b['x'][rows - 1, 5] = 0x7F80 if rows > 3 else 0
    return b, Call(cpp, blocks, warps * 32, ['x', 'codes', 'bounds', ROWS, 'logits', 'most', 'best', rows], shared=size << 10, only=only), \
        Call(rust, blocks, warps * 32, [*map(Slice, ('x', 'codes', 'bounds', *ROW_NAMES)), *out(b, 'logits', 'most', 'best'), 3 * TOKENS], shared=size << 10, only=only)


for cpp_args, rust_name, how in (('8, 16, 2', 'scan_8_16w', dict(warps=16, size=80, few=3, most=8)), ('8, 24, 2', 'scan_8_24w', dict(warps=24, size=80, few=8, most=1)), ('8, 8, 5', 'scan_8_8w', dict(warps=8, size=80, few=8, most=5)),
                                 ('16, 16, 2', 'scan_16_16w', dict(warps=16, size=80, few=9, most=16)), ('16, 24, 2', 'scan_16_24w', dict(warps=24, size=80, few=16, most=12)), ('16, 8, 5', 'scan_16_8w', dict(warps=8, size=80, few=16, most=9)),
                                 ('32, 16, 2', 'scan_32', dict(warps=16, size=64, few=17, most=32)), ('48, 16, 2', 'scan_48', dict(warps=16, size=48, few=33, most=48)), ('64, 16, 2', 'scan_64', dict(warps=16, size=64, few=49, most=64))):
    def make(rng, rows, cpp=f'g16_stage1_kernel<{cpp_args}>', rust=rust_name, how=how):
        return scan(rng, cpp, rust, rows, how['warps'], 2048 // how['warps'], (0, 1880 % (2048 // how['warps'])), how['size'])
    test(rust_name, cases=[dict(rows=how['few']), dict(rows=how['most'])], flips=8)(make)


def scan_rests(rng, size, rust, rows, words, kb, count, finer=False, blocks=6):
    """The list has `count` tokens, and about a third of what it asks for can still win."""
    x = bf16(rng, (rows, HIDDEN), -6, 2); ids = np.sort(rng.choice(TOKENS, max(count, 1), False)).astype(np.int32)
    masks = junk(rng, (len(ids), words), np.uint32); masks[:, 0] &= (1 << min(rows, 32)) - 1; masks[:, 0] |= rng.integers(0, 2, len(ids)).astype(np.uint32)
    if rows < 64 and words == 2: masks[:, 1] &= np.uint32((1 << max(rows - 32, 0)) - 1)
    b = dict(x=x, codes=np.zeros((TOKENS, 2880), np.uint8), bounds=rng.uniform(0.001, 0.02, TOKENS).astype(np.float32), **rows_of(rng, rows), logits=rng.normal(size=(rows, TOKENS)).astype(np.float32), best=ordered(rng.normal(1, 1, rows)),
             ids=ids, masks=masks.reshape(-1).view(np.uint64 if words == 2 else np.uint32), counts=i32(count, 0, 9), kept=junk(rng, TOKENS, np.int32), kept_masks=junk(rng, TOKENS * words, np.uint32).view(np.uint64 if words == 2 else np.uint32), finer=junk(rng, (rows, TOKENS), np.float32))
    b['codes'][ids] = junk(rng, (len(ids), 2880), np.uint8); b['codes'][ids, :320] = rng.integers(190, 216, (len(ids), 320)); b['best'][0] = ordered(-1e300)
    return b, Call(f'g16_stage2_kernel<{size}>', blocks, 512, ['x', 'codes', 'bounds', ROWS, 'logits', 'best', 'ids', 'masks', 'counts', 'kept', 'kept_masks', 'finer' if finer else None, rows], shared=kb << 10, jobs=1), \
        Call(rust, blocks, 512, [*map(Slice, ('x', 'codes', 'bounds', *ROW_NAMES, 'logits', 'best', 'ids', 'masks')), Slice('counts', 1), Slice('counts', 1, 4), *out(b, 'kept', 'kept_masks'), Slice('finer', b['finer'].size if finer else 0), 3 * TOKENS], shared=kb << 10, jobs=1)


for size, words, kb, few in ((8, 1, 80, 3), (16, 1, 80, 9), (32, 2, 64, 17), (48, 2, 48, 33), (64, 2, 64, 49)):
    def make(rng, size=size, words=words, kb=kb, **how): return scan_rests(rng, size, f'scan_rests_{size}', words=words, kb=kb, **how)
    test(f'scan_rests_{size}', cases=[dict(rows=size, count=300, finer=True), dict(rows=few, count=1001), dict(rows=few, count=0)], flips=8)(make)


# ---------------------------------------------------------------- exact.rs
def head_of(rng, tokens): """bf16 weights of the head's first tokens."""; return bf16(rng, (tokens, HIDDEN), -9, -5)


@test('seed_rows', cases=[dict(count=960, top=8, keep=True), dict(count=300, top=1), dict(count=5, top=0)], flips=12)
def _(rng, count, top, keep=False, rows=6, tokens=500):
    found = (rng.integers(1 << 30, 3 << 30, (rows, count)).astype(np.uint64) << np.uint64(32)) | rng.integers(0, tokens, (rows, count)).astype(np.uint64); found[rng.random((rows, count)) < 0.1] = 0
    found[1, :3] = found[1, 4]; found[2] = 0; found[3, 3:] = 0
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), **rows_of(rng, rows), found=found, best=junk(rng, rows, np.uint64), sent=junk(rng, rows, np.float32), all=junk(rng, (rows, 8), np.float64))
    b['x'][4, 9] = 0x7F80; b['x'][5] = 0x7E80; b['head'][:] ^= 0; b['temps'][5] = 0
    return b, Call('g16_seed_kernel', rows, 256, ['x', 'head', ROWS, 'found', count, 'best', 'sent', 'all' if keep else None, top], shared=61696), \
        Call('seed_rows', rows, 256, [*map(Slice, ('x', 'head', *ROW_NAMES, 'found')), *out(b, 'best', 'sent'), Slice('all', b['all'].size if keep else 0), count, top, 3 * TOKENS], shared=61696)


def join_bounds(rng, rust, rows, threads):
    own = rng.normal(size=rows); own[0] = -1e300; gathered = rng.normal(size=(4, rows)).astype(np.float32); gathered[:, 0] = -np.inf; gathered[2, 1] = np.nan
    return dict(gathered=gathered, best=ordered(own)), Call('g16_merge_kernel', 1, threads, ['gathered', 'best', rows]), Call(rust, 1, threads, [Slice('gathered'), Slice('best')])


@test('join_bounds_16', cases=[dict(rows=16), dict(rows=2)])
def _(rng, rows): return join_bounds(rng, 'join_bounds_16', rows, 16)
@test('join_bounds_64', cases=[dict(rows=64), dict(rows=17)])
def _(rng, rows): return join_bounds(rng, 'join_bounds_64', rows, 64)


def score_list(rng, size, words, rows, count, tokens=200, blocks=3):
    room = 16 if size == 16 else 64; masks = junk(rng, count * words, np.uint32).view(np.uint64 if words == 2 else np.uint32)
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), **rows_of(rng, rows), ids=rng.integers(0, tokens, count).astype(np.int32), masks=masks, count=i32(count), scores=junk(rng, (count, room), np.float64)); b['x'][rows - 1, 77] = 0x7FC1
    return b, Call(f'g16_exact_kernel<{size}>', blocks, 256, ['x', 'head', ROWS, 'ids', 'masks', 'count', 'scores', rows], shared={16: 61696, 32: 51488, 48: 71968, 64: 92448}[size]), \
        Call(f'score_list_{size}', blocks, 256, [*map(Slice, ('x', 'head', *ROW_NAMES, 'ids', 'masks', 'count')), *out(b, 'scores'), 3 * TOKENS], shared={16: 61696, 32: 51456, 48: 71936, 64: 92416}[size])


for size, words, few in ((16, 1, 3), (32, 2, 17), (48, 2, 41), (64, 2, 49)):
    def make(rng, size=size, words=words, **how): return score_list(rng, size, words, **how)
    test(f'score_list_{size}', cases=[dict(rows=size, count=37), dict(rows=few, count=5)], flips=12)(make)


@test('best_of_list', cases=[dict(room=16, rows=5, count=900, top=1), dict(room=64, rows=5, count=300, top=8, stride=9, bad='norm'), dict(room=16, rows=5, count=5, top=8), dict(room=64, rows=3, count=0, top=1), dict(room=16, rows=4, count=300, top=2, bad='score'), dict(room=16, rows=4, count=300, top=2, bad='score', null=True)])
def _(rng, room, rows, count, top, stride=8, bad=None, null=False):
    scores = rng.choice([1.5, 1.25, 2.5, -1e300, -3], (max(count, 1), room)) * rng.choice([1, 1.001, 1.01, 1.1], (max(count, 1), room)); norms = rows_of(rng, rows)['norms']
    if bad == 'norm': norms[2] = 1e-31
    if bad == 'score': scores[7, 1] = np.inf; scores[:, 3] = -1e300
    b = dict(scores=scores, ids=rng.permutation(TOKENS)[:max(count, 1)].astype(np.int32), count=i32(count), norms=norms, out=junk(rng, (rows, stride), np.float64), out_ids=junk(rng, (rows, stride), np.int32), sink=sink(rng))
    return b, Call(f'g16_final_kernel<{room}>', rows, 256, ['scores', 'ids', 'count', Struct('4Qi4x', 'norms', None, None, None, TOKENS), 'out', 'out_ids', top, stride], sets={} if null else FAULTS), \
        Call('best_of_list', rows, 256, [*map(Slice, ('scores', 'ids', 'count', 'norms')), *out(b, 'out', 'out_ids'), reported(not null), top, stride, room, TOKENS])


# ---------------------------------------------------------------- int8.rs
FIRST = 3 * TOKENS  # the rank's first token


@test('pack_int8', cases=[dict(width=HIDDEN, tokens=8), dict(width=700, tokens=9)])
def _(rng, width, tokens):
    weights = bf16(rng, (tokens, width), -20, -3); weights[1] = bf16_any(rng, width); weights[2, 40] = 0x7FC1; weights[3, 77] = 0xFF80; weights[4] = 0; weights[5, :99] = 0x7F7F; weights[6] = 0; weights[6, 5] = 1
    b = dict(weights=weights, codes=junk(rng, (tokens, width), np.int8), scales=junk(rng, tokens, np.float32), norms=junk(rng, tokens, np.float32), bounds=junk(rng, tokens, np.float32))
    return b, Call('rt_cert_int8_build_kernel', tokens + 1, 256, [*b, tokens, width]), Call('pack_int8', tokens + 1, 256, [Slice('weights'), *out(b, 'codes', 'scales', 'norms', 'bounds'), width])


def known(b, plain=False):
    """How the rows choose, for the original and for ours. A `plain` launch has no tables, so that all rows are greedy."""
    names = ROW_NAMES[1:]; return [None if plain else n for n in names], [Slice(n, 0 if plain else b[n].size) for n in names]


def int8_scan(rng, args, rust, rows, threads, tokens=200, plain=False):
    codes = np.clip(rng.normal(0, 35, (tokens, HIDDEN)).round(), -127, 127).astype(np.int8); codes[3, :9] = -128; start = ordered(np.where(rng.random(rows) < 0.5, -1e300, 9.0))
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), codes=codes, scales=(rng.uniform(1, 2, tokens) * 2.0 ** -13).astype(np.float32), bounds=rng.uniform(0.02, 0.08, tokens).astype(np.float32), **rows_of(rng, rows),
             most=junk(rng, (rows, tokens), np.float32), best=start, found=rng.choice([0, 1 << 63], rows).astype(np.uint64))
    b['bounds'][::9] = np.inf; b['x'][rows - 1, 5] = 0x7F80 if rows > 3 else 0; theirs, ours = known(b, plain=plain)
    return b, Call(args, 5, threads, ['x', 'codes', 'scales', 'bounds', 'norms', *theirs, 'most', 'best', 'found', rows, tokens, HIDDEN, FIRST]), \
        Call(rust, 5, threads, [*map(Slice, ('x', 'codes', 'scales', 'bounds', 'norms')), *ours, *out(b, 'most'), Slice('best'), Slice('found'), FIRST])


for rust_name, cpp_name, few, most, threads in (('scan_int8_16', 'p17c_cert_int8_m16_fused_pass1_kernel<false>', 3, 16, 256), ('scan_int8_16_chained', 'p17c_cert_int8_m16_fused_pass1_kernel<true>', 9, 16, 256), ('scan_int8_32', 'p17c_cert_int8_m32_fused_pass1_kernel', 20, 32, 256),
                                                ('scan_int8_48', 'p17c_cert_int8_wide_fused_pass1_kernel<48, 3, 4, 2>', 17, 48, 384), ('scan_int8_64', 'p17c_cert_int8_wide_fused_pass1_kernel<64, 4, 2, 2>', 49, 64, 256), ('scan_int8_96', 'p17c_cert_int8_wide_fused_pass1_kernel<96, 6, 2, 1>', 65, 96, 384)):
    def make(rng, cpp=cpp_name, rust=rust_name, threads=threads, **how): return int8_scan(rng, cpp, rust, threads=threads, **how)
    test(rust_name, cases=[dict(rows=few), dict(rows=most), dict(rows=few, plain=True, tokens=130)], flips=8)(make)


def bound_logits(rng, cpp, rust, rows, tokens=1400, wide=2, plain=False):
    b = dict(logits=rng.normal(0, 4, (rows, tokens)).astype(np.float32), bounds=rng.uniform(0.02, 0.08, tokens).astype(np.float32), **rows_of(rng, rows), most=junk(rng, (rows, tokens), np.float32), best=ordered(np.where(rng.random(rows) < 0.5, -1e300, 9.0)), found=np.zeros(rows, np.uint64))
    b['logits'][0, 5:7] = np.inf, np.nan; b['bounds'][::9] = np.inf; b['logits'][rows - 1, 9] = 3e38; theirs, ours = known(b, plain=plain)
    return b, Call(cpp, (wide, rows + 1), 256, ['logits', 'bounds', 'norms', *theirs, 'most', 'best', 'found', rows, tokens, FIRST]), \
        Call(rust, (wide, rows + 1), 256, [*map(Slice, ('logits', 'bounds', 'norms')), *ours, *out(b, 'most'), Slice('best'), Slice('found'), FIRST])


for rust_name, cpp_name in (('bound_logits', 'p17c_cert_int8_bounds_from_yhat_kernel<false>'), ('bound_logits_chained', 'p17c_cert_int8_bounds_from_yhat_kernel<true>')):
    def make(rng, cpp=cpp_name, rust=rust_name, **how): return bound_logits(rng, cpp, rust, **how)
    test(rust_name, cases=[dict(rows=6), dict(rows=2, tokens=500, wide=3), dict(rows=3, plain=True)])(make)


@test('raise_bounds', cases=[dict(rows=9), dict(rows=3, plain=True)])
def _(rng, rows, plain=False, tokens=50):
    found = (rng.integers(1 << 30, 3 << 30, rows).astype(np.uint64) << np.uint64(32)) | rng.integers(0, tokens, rows).astype(np.uint64); found[1] = 0
    if rows > 5: found[2] += np.uint64(tokens); found[3] |= np.uint64(1 << 31)
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), found=found, **rows_of(rng, rows), best=np.where(rng.random(rows) < 0.3, ordered(1e9), ordered(-1e300)))
    if rows > 5: b['x'][4, 9] = 0x7F80
    theirs, ours = known(b, plain=plain)
    return b, Call('rt_cert_int8_seed_rescore_kernel', rows + 1, 32, ['x', 'head', 'found', *theirs, 'best', rows, tokens, HIDDEN, FIRST]), \
        Call('raise_bounds', rows + 1, 32, [*map(Slice, ('x', 'head', 'found')), *ours, Slice('best'), FIRST])


def best_exact(rng, cpp, rust, words, rows, count, plain=False, tokens=60, room=40, parts=3):
    """A `count` above `room` stands for a list that was too short: then all tokens count."""
    few = np.uint32 if words == 1 else np.uint64; many = max(words // 2, 1); masks = junk(rng, room * words, np.uint32).view(few); masks[::3] &= few(0xFF); masks[1::7] = 0
    if words == 1: masks &= np.uint32((1 << rows) - 1)
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), ids=rng.integers(0, tokens, room).astype(np.int32), masks=masks, count=i32(count), **rows_of(rng, rows), scores=junk(rng, (rows, parts), np.float64), chosen=junk(rng, (rows, parts), np.int32))
    b['x'][rows - 1, 77] = 0x7FC1; b['x'][0, :] = 0; b['head'][9] = b['head'][17]; theirs, ours = known(b, plain=plain)
    return b, Call(cpp, parts + 1, 256, ['x', 'head', 'ids', 'masks', 'count', *theirs, 'scores', 'chosen', rows, tokens, HIDDEN, FIRST, parts, room]), \
        Call(rust, parts + 1, 256, [*map(Slice, ('x', 'head', 'ids', 'masks', 'count')), *ours, *out(b, 'scores', 'chosen'), rows, parts, FIRST])


for rust_name, cpp_name, words, few, most in (('best_exact_16', 'rt_cert_int8_rescore_part_kernel<false>', 1, 5, 16), ('best_exact_16_chained', 'rt_cert_int8_rescore_part_kernel<true>', 1, 9, 16),
                                              ('best_exact_64', 'rt_cert_int8_rescore_part_wide_kernel', 2, 20, 64), ('best_exact_96', 'rt_cert_int8_rescore_part_m96_kernel', 4, 65, 96)):
    def make(rng, cpp=cpp_name, rust=rust_name, words=words, **how): return best_exact(rng, cpp, rust, words, **how)
    test(rust_name, cases=[dict(rows=most, count=40), dict(rows=few, count=41), dict(rows=few, count=0, plain=True, tokens=20), dict(rows=few, count=5)], flips=12)(make)


# ---------------------------------------------------------------- nibble.rs
def planes(rng, tokens): return junk(rng, (tokens, HIDDEN // 2), np.uint8)


@test('scan_high', cases=[dict(rows=16), dict(rows=3, keep=False), dict(rows=9, plain=True)], flips=8)
def _(rng, rows, keep=True, plain=False, tokens=200):
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), high=planes(rng, tokens), scales=(rng.uniform(1, 2, tokens) * 2.0 ** -13).astype(np.float32), bounds=rng.uniform(0.02, 0.08, tokens).astype(np.float32), **rows_of(rng, rows),
             dots=junk(rng, (rows, tokens), np.float32), most=junk(rng, (rows, tokens), np.float32), best=ordered(np.where(rng.random(rows) < 0.5, -1e300, 9.0)), found=np.zeros(rows, np.uint64))
    b['bounds'][::9] = np.inf; b['x'][rows - 1, 5] = 0x7F80; theirs, ours = known(b, plain=plain)
    return b, Call(f'p17c_cert_split_hi4_m16_pass1_kernel<{"true" if keep else "false"}>', 5, 256, ['x', 'high', 'scales', 'bounds', 'norms', *theirs, 'dots' if keep else None, 'most', 'best', 'found', rows, tokens, HIDDEN, FIRST]), \
        Call('scan_high', 5, 256, [*map(Slice, ('x', 'high', 'scales', 'bounds', 'norms')), *ours, Slice('dots', b['dots'].size if keep else 0), *out(b, 'most'), Slice('best'), Slice('found'), FIRST])


@test('multiply_planes', cases=[dict(rows=20)], flips=12)
def _(rng, rows, tokens=100):
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), high=planes(rng, tokens), low=planes(rng, tokens), scales=floats(rng, tokens), logits=junk(rng, (rows, tokens), np.float32))
    return b, Call('p17c_cert_split_wide_yhat_kernel', (3, 3), 256, [*b, rows, tokens, HIDDEN]), Call('multiply_planes', (3, 3), 256, [*map(Slice, ('x', 'high', 'low', 'scales')), *out(b, 'logits'), rows])


def weights_of(rng, tokens, width):
    it = bf16(rng, (tokens, width), -20, -3); it[1] = bf16_any(rng, width); it[2] = 0; it[3, :99] = 0x7F7F; it[4] = 0; it[4, 5] = 1; it[5, 7] = 0x7FC1; it[6, 8] = 0xFF80; return it


@test('pack_planes', cases=[dict(width=HIDDEN, tokens=8), dict(width=700, tokens=9)])
def _(rng, width, tokens):
    half = width // 2; many = tokens * half
    b = dict(weights=weights_of(rng, tokens, width), planes=junk(rng, 2 * many, np.uint8), scales=junk(rng, tokens, np.float32), high_bounds=junk(rng, tokens, np.float32), bounds=junk(rng, tokens, np.float32))
    return b, Call('p17c_cert_split_nibble_build_from_bf16_kernel', tokens + 1, 256, [*b, tokens, width]), \
        Call('pack_planes', tokens + 1, 256, [Slice('weights'), Slice('planes', many), Slice('planes', many, many), *out(b, 'scales', 'high_bounds', 'bounds'), half])


@test('pack_high', cases=[dict(width=HIDDEN, tokens=8), dict(width=700, tokens=9)])
def _(rng, width, tokens):
    b = dict(weights=weights_of(rng, tokens, width), scales=(rng.uniform(1, 2, tokens) * 2.0 ** -10).astype(np.float32), high=junk(rng, (tokens, width // 2), np.uint8), bounds=junk(rng, tokens, np.float32)); b['scales'][2] = 0
    return b, Call('p17c_cert_build_decoupled_hi4_from_bf16_kernel', tokens + 1, 256, [*b, tokens, width]), Call('pack_high', tokens + 1, 256, [Slice('weights'), Slice('scales'), *out(b, 'high', 'bounds'), width // 2])


@test('pack_high_of_int8', cases=[dict(width=HIDDEN, tokens=8), dict(width=700, tokens=9)])
def _(rng, width, tokens):
    b = dict(codes=junk(rng, (tokens, width), np.int8), scales=(rng.uniform(1, 2, tokens) * 2.0 ** -10).astype(np.float32), code_bounds=rng.uniform(0, 1, tokens).astype(np.float32), high=junk(rng, (tokens, width // 2), np.uint8), bounds=junk(rng, tokens, np.float32))
    b['code_bounds'][1] = np.inf; b['scales'][2] = 0
    return b, Call('p17c_cert_build_decoupled_hi4_from_int8_kernel', tokens + 1, 256, [*b, tokens, width]), Call('pack_high_of_int8', tokens + 1, 256, [*map(Slice, ('codes', 'scales', 'code_bounds')), *out(b, 'high', 'bounds'), width // 2])


def keep_by(rng, low, rows, count, plain=False, tokens=200, room=70, blocks=3):
    """Whether the tokens of a list may still win, by the low plane or by i8 codes. About half may."""
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 0), codes=planes(rng, tokens) if low else np.clip(rng.normal(0, 35, (tokens, HIDDEN)), -127, 127).astype(np.int8), dots=rng.normal(0, 30, (rows, tokens)).astype(np.float32),
             scales=(rng.uniform(1, 2, tokens) * 2.0 ** (-7 if low else -10)).astype(np.float32), bounds=rng.uniform(0.001, 0.02, tokens).astype(np.float32), high_bounds=rng.uniform(0.01, 0.2, tokens).astype(np.float32), **rows_of(rng, rows), best=ordered(rng.normal(1, 1, rows)),
             ids=rng.permutation(tokens)[:room].astype(np.int32), masks=(junk(rng, room, np.uint32) & np.uint32((1 << rows) - 1)).astype(np.uint32), count=i32(count), kept=junk(rng, room, np.int32), kept_masks=junk(rng, room, np.uint32), kept_count=i32(2))
    b['bounds'][::31] = np.inf; b['x'][rows - 1, 5] = 0x7F80; b['masks'][3] = 0; theirs, ours = known(b, plain=plain); more = ['dots', 'high_bounds'] if low else []
    return b, Call('p17c_cert_split_lo4_refine_m16_kernel' if low else 'p17c_cert_flat_i8_refine_m16_kernel', blocks + 1, 256, ['x', 'codes', *more[:1], 'scales', 'bounds', *more[1:], 'norms', *theirs, 'best', 'ids', 'masks', 'count', 'kept', 'kept_masks', 'kept_count', rows, tokens, HIDDEN, FIRST, room, blocks], jobs=1), \
        Call('keep_by_low' if low else 'keep_by_int8', blocks + 1, 256, [*map(Slice, ('x', 'codes', *more, 'scales', 'bounds', 'norms')), *ours, *map(Slice, ('best', 'ids', 'masks', 'count')), *out(b, 'kept', 'kept_masks'), Slice('kept_count'), blocks, FIRST], jobs=1)


KEEP = [dict(rows=16, count=70), dict(rows=5, count=30, plain=True), dict(rows=5, count=71), dict(rows=5, count=0)]
@test('keep_by_low', cases=KEEP)
def _(rng, **how): return keep_by(rng, True, **how)
@test('keep_by_int8', cases=KEEP)
def _(rng, **how): return keep_by(rng, False, **how)


# ---------------------------------------------------------------- older.rs
for size in (1, 6, 8, 16):
    def make(rng, rows, plain=False, size=size, tokens=78):
        b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), codes=junk(rng, (tokens, HIDDEN), np.int8), scales=(rng.uniform(1, 2, tokens) * 2.0 ** -10).astype(np.float32), bounds=rng.uniform(0.001, 0.02, tokens).astype(np.float32), **rows_of(rng, rows),
                 most=junk(rng, (rows, tokens), np.float64), best=ordered(np.where(rng.random(rows) < 0.5, -1e300, 9.0)), found=np.zeros(rows, np.uint64))
        b['bounds'][::9] = np.inf; b['x'][rows - 1, 5] = 0x7F80 if rows > 1 else 0; theirs, ours = known(b, plain=plain)
        return b, Call(f'rt_cert_int8_pass1_kernel<{size}>', tokens // 8 + 1, 256, ['x', 'codes', 'scales', 'bounds', 'norms', *theirs, 'most', 'best', 'found', rows, tokens, HIDDEN, FIRST]), \
            Call(f'bound_tokens_{size}', tokens // 8 + 1, 256, [*map(Slice, ('x', 'codes', 'scales', 'bounds', 'norms')), *ours, *out(b, 'most'), Slice('best'), Slice('found'), FIRST])
    test(f'bound_tokens_{size}', cases=[dict(rows=size), dict(rows=max(1, size - 1), plain=True)], flips=8)(make)


@test('list_tokens', cases=[dict(rows=16), dict(rows=3), dict(rows=3, none=True)])
def _(rng, rows, none=False, tokens=700):
    best = rng.normal(8 if none else 2, 0.1, rows); most = rng.normal(0, 1, (rows, tokens)); most[:, ::50] = np.inf if not none else 0; most[0, 7] = np.nan if not none else 0; most[1, 8] = best[1] if not none else 0
    b = dict(most=most, best=ordered(best), ids=junk(rng, tokens, np.uint32), masks=junk(rng, tokens, np.uint32), count=i32(0))
    return b, Call('rt_cert_int8_filter_kernel', tokens // 256 + 1, 256, [*b, rows, tokens], jobs=1), Call('list_tokens', tokens // 256 + 1, 256, [Slice('most'), Slice('best'), *out(b, 'ids', 'masks'), Slice('count')], jobs=1)


@test('bound_drafted', cases=[dict(rows=6), dict(rows=3, plain=True), dict(rows=6, start=-1e300)])
def _(rng, rows, plain=False, start=11.0, tokens=1500):
    logits = rng.normal(0, 3, (rows, tokens)).astype(np.float32); logits[0, 3:6] = np.inf, np.nan, -np.inf; logits[1, 9] = 3e38
    b = dict(logits=logits, bounds=rng.uniform(0.01, 0.2, tokens).astype(np.float32), **rows_of(rng, rows), most=junk(rng, (rows, tokens), np.float32), best=ordered(np.full(rows, start)), found=np.zeros(rows, np.uint64))
    b['bounds'][::99] = np.inf; theirs, ours = known(b, plain=plain); grid = (tokens // 512 + 1, rows + 1)
    return b, Call('rt_cert_int8_bounds_from_yhat_kernel', grid, 256, ['logits', 'bounds', 'norms', *theirs, 'most', 'best', 'found', rows, tokens, FIRST]), \
        Call('bound_drafted', grid, 256, [*map(Slice, ('logits', 'bounds', 'norms')), *ours, *out(b, 'most'), Slice('best'), Slice('found'), FIRST])


# ---------------------------------------------------------------- drafted.rs
for size, kb, few, most in ((8, 80, 3, 8), (16, 80, 9, 16), (32, 64, 17, 32), (48, 96, 33, 48), (64, 64, 49, 56)):
    def make(rng, rows, size=size, kb=kb):
        b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), codes=codes(rng, TOKENS // 8, 20), logits=junk(rng, (rows, TOKENS), np.float32)); cpp = 'g16d_scan_kernel' if size <= 16 else 'g16d_scan_wide_kernel'
        return b, Call(f'{cpp}<{size}>', 128, 512, [*b, rows], shared=kb << 10, only=(0, 88)), Call(f'scan_draft_{size}', 128, 512, [Slice('x'), Slice('codes'), *out(b, 'logits'), rows], shared=kb << 10, only=(0, 88))
    test(f'scan_draft_{size}', cases=[dict(rows=few), dict(rows=most)], flips=8)(make)


@test('choose_likely', cases=[dict(rows=6, most=128), dict(rows=2, most=64)])
def _(rng, rows, most):
    logits = rng.normal(0, 3, (rows, TOKENS)).astype(np.float32); logits[1, 5:9] = np.inf, np.nan, -np.inf, 40
    if rows > 5: logits[2] = 1.5; logits[3] = np.nan; logits[4] = -np.abs(logits[4]) ** 3; logits[5, 700:900] = 60
    b = dict(logits=logits, ids=junk(rng, (rows, most), np.int32)); return b, Call('g16d_select_kernel', rows, 512, ['logits', 'ids', most]), Call('choose_likely', rows, 512, [Slice('logits'), *out(b, 'ids'), most, rows])


def seven_bits(weights):
    """i8 weights as `pack_head` (ds41_dspark_packed_head.hpp) stores them: tiles, low bits, seventh bits and patches."""
    tokens = len(weights); it = weights.astype(np.uint8).reshape(tokens * 10, 32, 4, 4)  # tile, lane, word, byte
    low, last = (it[:, :, :3] & 0x3F).transpose(0, 2, 1, 3), it[:, :, 3]
    low = np.stack([low[:, 0] | (last & 0x03) << 6, low[:, 1] | (last & 0x0C) << 4, low[:, 2] | (last & 0x30) << 2], 1).astype(np.uint8)
    places = (4 * np.arange(4)[None, :] + np.arange(4)[:, None]).astype(np.uint32)  # by word and byte
    def bits(of): return (of.astype(np.uint32) << places).sum((2, 3)).astype(np.uint16)
    seventh, patch = bits(it >> 6 & 1), bits((it >> 7 ^ it >> 6) & 1); has = patch != 0
    counts = has.sum(1); tiles = np.stack([(has.astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(1), np.cumsum(counts) - counts], 1).astype(np.uint32)
    return dict(tiles=tiles, low=low.reshape(-1).view(np.uint32).copy(), seventh=seventh.copy(), patches=patch[has].copy())


def refine(rng, few, rows, most, tokens=60):
    weights = np.clip(rng.normal(0, 30, (tokens, HIDDEN)), -128, 127).astype(np.int8); ids = rng.integers(0, tokens, (rows, most)).astype(np.int32)
    for row in range(rows): ids[row] = rng.permutation(tokens)[:most]; ids[row, most - 3 * row - 2:] = -1
    ids[1] = -1; b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), scales=floats(rng, tokens), **seven_bits(weights), ids=ids, logits=junk(rng, (rows, TOKENS), np.float32))
    view = Struct('4Q3i4xQ', 'tiles', 'low', 'seventh', 'patches', TOKENS, HIDDEN, 7, None); grid, block = ((most // 4, rows), (32, 4)) if few else ((most // 8, rows), 256)
    return b, Call('g16d_refine_gemv_kernel' if few else 'g16d_refine_tc_kernel', grid, block, ['x', 'scales', view, 'ids', 'logits', most]), \
        Call('refine_few' if few else 'refine_many', grid, block, [*map(Slice, ('x', 'scales', 'tiles', 'low', 'seventh', 'patches', 'ids')), *out(b, 'logits'), most, rows])


@test('refine_few')
def _(rng): return refine(rng, True, 4, 32)
@test('refine_many')
def _(rng): return refine(rng, False, 3, 24)


if __name__ == '__main__': main('head')
