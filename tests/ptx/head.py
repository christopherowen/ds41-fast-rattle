"""The choice of a token, kernels/head."""
from inputs import *
from ptx import Call, Slice, Struct, main, spared, test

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
def _(rng, **how): return keep_tokens(rng, 'g16_filter_wide_kernel<>', 'keep_tokens_64_chained', words=2, shown=False, **how)
@test('keep_tokens_96', cases=[dict(rows=96), dict(rows=65, short=True), dict(rows=20, tokens=1000)])
def _(rng, **how): return keep_tokens(rng, 'p17c_cert_filter_f32_m96_kernel', 'keep_tokens_96', words=4, **how)


# ---------------------------------------------------------------- packed.rs
TOKENS = 32320


@test('pack_head', fused='ptxas 13.5.79 leaves the 64 products of the C++ apart: 204 mul.f32 give 204 FMUL')
def _(rng, tokens=16):
    weights = np.concatenate([bf16(rng, HIDDEN // 16, k, k + 5) for k in rng.integers(-34, -3, tokens * 16)]).reshape(tokens, HIDDEN); weights[1] = bf16_any(rng, HIDDEN); weights[2, 40] = 0x7FC1; weights[3, 77] = 0xFF80; weights[4] = 0; weights[5, :32] = 0x7F7F
    b = dict(weights=weights, coarse=junk(rng, (tokens, 1440), np.uint16), rest=junk(rng, (tokens, 1440), np.uint16), bounds=junk(rng, tokens, np.float32), finer=junk(rng, tokens, np.float32))
    return b, Call('g16_build_kernel', tokens, 160, [*b, None]), Call('pack_head', tokens, 160, [Slice('weights'), *out(b, 'coarse', 'rest', 'bounds', 'finer')])


def rows_of(rng, rows):
    """How each row of X chooses its token. Some are greedy, one of them by a temperature that is no number."""
    temps = rng.choice([0.7, 1.0, 1.3, 0.01, 40], rows).astype(np.float32); temps[1::4] = 0; temps[2:3] = np.nan; temps[5:6] = -1
    return dict(norms=np.sqrt(rng.uniform(50, 200, rows)).astype(np.float32), seeds=junk(rng, rows, np.uint64), pos=rng.integers(0, 1 << 40, rows).astype(np.uint64), temps=temps)


def lowest(b, row=4):
    """Makes all scores of a row lower than -3.4e38, and still f32: it has such a temperature. Some tokens have an exact logit."""
    b['temps'][row] = 2.93962e-39; b['logits'][row] = -1; b['bounds'][10:20] = 0; b['best'][row] = ordered(-1e300)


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
    test(rust_name, cases=[dict(rows=how['few']), dict(rows=how['most'])], flips=8, by_grid=('best',))(make)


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
    test(f'scan_rests_{size}', cases=[dict(rows=size, count=300, finer=True), dict(rows=few, count=1001), dict(rows=few, count=0)], flips=8, lists=(('counts', 1, ('kept', 'kept_masks')),))(make)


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
    return dict(gathered=gathered, best=ordered(own)), Call('g16_merge_kernel<4>', 1, threads, ['gathered', 'best', rows]), Call(rust, 1, threads, [Slice('gathered'), Slice('best')])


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
    if rows > 5: lowest(b)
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
KEPT = ('kept_count', 0, ('kept', 'kept_masks')),
@test('keep_by_low', cases=KEEP, lists=KEPT)
def _(rng, **how): return keep_by(rng, True, **how)
@test('keep_by_int8', cases=KEEP, lists=KEPT)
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


# A block skips tokens that can't reach the best score that an earlier block found, so the blocks go one after the other.
@test('bound_drafted', cases=[dict(rows=6), dict(rows=3, plain=True), dict(rows=6, start=-1e300)])
def _(rng, rows, plain=False, start=11.0, tokens=1500):
    logits = rng.normal(0, 3, (rows, tokens)).astype(np.float32); logits[0, 3:6] = np.inf, np.nan, -np.inf; logits[1, 9] = 3e38
    b = dict(logits=logits, bounds=rng.uniform(0.01, 0.2, tokens).astype(np.float32), **rows_of(rng, rows), most=junk(rng, (rows, tokens), np.float32), best=ordered(np.full(rows, start)), found=np.zeros(rows, np.uint64))
    b['bounds'][::99] = np.inf; theirs, ours = known(b, plain=plain); grid = (tokens // 512 + 1, rows + 1)
    if rows > 5: lowest(b)
    return b, Call('rt_cert_int8_bounds_from_yhat_kernel', grid, 256, ['logits', 'bounds', 'norms', *theirs, 'most', 'best', 'found', rows, tokens, FIRST], jobs=1), \
        Call('bound_drafted', grid, 256, [*map(Slice, ('logits', 'bounds', 'norms')), *ours, *out(b, 'most'), Slice('best'), Slice('found'), FIRST], jobs=1)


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


def refine(rng, few, rows, most, some=60):
    """The weights of `some` tokens again and again, for ours takes the number of tokens from that of the scales."""
    ids = np.stack([rng.permutation(TOKENS)[:most] for _ in range(rows)]).astype(np.int32)
    for row in range(rows): ids[row, most - 3 * row - 2:] = -1
    packed = seven_bits(np.clip(rng.normal(0, 30, (some, HIDDEN)), -128, 127).astype(np.int8))
    for name in ('tiles', 'low', 'seventh'):
        it = packed[name]; packed[name] = np.resize(it.reshape(some, -1), (TOKENS, it.size // some)).reshape(-1, *it.shape[1:])
    ids[1] = -1; b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), scales=floats(rng, TOKENS), **packed, ids=ids, logits=junk(rng, (rows, TOKENS), np.float32))
    view = Struct('4Q3i4xQ', 'tiles', 'low', 'seventh', 'patches', TOKENS, HIDDEN, 7, None); grid, block = ((most // 4, rows), (32, 4)) if few else ((most // 8, rows), 256)
    return b, Call('g16d_refine_gemv_kernel' if few else 'g16d_refine_tc_kernel', grid, block, ['x', 'scales', view, 'ids', 'logits', most]), \
        Call('refine_few' if few else 'refine_many', grid, block, [*map(Slice, ('x', 'scales', 'tiles', 'low', 'seventh', 'patches', 'ids')), *out(b, 'logits'), most, rows])


@test('refine_few')
def _(rng): return refine(rng, True, 4, 32)
@test('refine_many')
def _(rng): return refine(rng, False, 3, 24)


def shortlist(rng, rows, most, tokens):
    """The tokens that `choose_likely` has kept for each row, of which some have fewer, and one none."""
    ids = np.stack([rng.permutation(tokens)[:most] for _ in range(rows)]).astype(np.int32)
    for row in range(rows): ids[row, most - 3 * row % most:] = -1
    if rows > 1: ids[1] = -1
    return ids


@test('refine_g16_int8', cases=[dict(rows=1, most=32), dict(rows=8, most=28), dict(rows=9, most=24), dict(rows=12, most=16, bad=True), dict(rows=4, most=16, bad=True)])
def _(rng, rows, most, bad=False, tokens=60):
    # The original makes the scales beforehand, `rt_cert_int8_build_kernel`: the largest weight of a row over 127, and none if a weight isn't finite. Ours makes them here.
    head = head_of(rng, tokens); ids = shortlist(rng, rows, most, tokens); few = rows <= 8
    if bad: head[ids[0, 0], 4711], head[ids[0, 1], 3], head[ids[0, 2]] = 0x7F80, 0xFFC1, 0
    largest = (head & 0x7FFF).max(1); scales = np.where(largest >= 0x7F80, 0, (np.minimum(largest, 0x7F7F).astype(np.uint32) << 16).view(np.float32) / np.float32(127)).astype(np.float32)
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head, scales=scales, ids=ids, logits=junk(rng, (rows, tokens), np.float32))
    return b, Call(f"g16d_refine_{'gemv' if few else 'tc'}_kernel<uint4 const*, int>", (most // (4 if few else 8), rows), (32, 4) if few else 256, ['x', 'scales', 'head', 'ids', 'logits', most, tokens]), \
        Call('refine_g16_int8', (-(-most // 8), rows), 256, [*map(Slice, ('x', 'head', 'ids')), *out(b, 'logits'), most, rows, tokens])


@test('refine_bf16_few', order='the atomic marks which logits are exact, for which ours has no list', cases=[dict(rows=1, most=32), dict(rows=5, most=30), dict(rows=60, most=13)])
def _(rng, rows, most, tokens=60):
    # No kernel of the original adds these products up in this order. With small whole numbers no sum is rounded, so that the one which takes the exact
    # logits of listed tokens has to give the same: this compares which numbers are taken, and where they go, but not the order.
    whole = lambda *shape: bits(rng.integers(-15, 16, shape).astype(np.float32)); ids = shortlist(rng, rows, most, tokens); masks = np.zeros(tokens, np.uint64)
    for row in range(rows):
        for it in ids[row][ids[row] >= 0]: masks[it] |= np.uint64(1 << row)
    b = dict(x=whole(rows, HIDDEN), head=whole(tokens, HIDDEN), all=np.arange(tokens, dtype=np.int32), masks=masks, count=i32(tokens), logits=junk(rng, (rows, tokens), np.float32), ids=ids, known=spared(junk(rng, (rows, 2), np.uint32)))
    return b, Call('pb_cert_rescore_active_bf16_kernel', 3, 256, ['x', 'head', 'all', 'masks', 'count', 'logits', 'known', rows, tokens, HIDDEN]), \
        Call('refine_bf16_few', (-(-most // 4), rows), (32, 4), [*map(Slice, ('x', 'head', 'ids')), *out(b, 'logits'), most, rows, tokens])


# ---------------------------------------------------------------- blocks.rs
REST = HIDDEN - 64  # the columns that aren't exact
NOTHING = -0x7F800001  # minus infinity as an integer in the order of f32


def layout(tokens): return Struct('6i', tokens, HIDDEN, 64, REST, REST // 32, 160)
def columns(rng): it = rng.permutation(HIDDEN).astype(np.int32); return dict(exact_at=np.sort(it[:64]), rest_at=np.sort(it[64:]))
def order_f32(x): """An f32 as an integer in the same order."""; it = np.asarray(x, np.float32).view(np.int32); return np.where(it >= 0, it, it ^ 0x7FFFFFFF).astype(np.int32)


@test('split_head')
def _(rng, tokens=9):
    b = dict(weights=weights_of(rng, tokens, HIDDEN), **columns(rng), exact=junk(rng, (tokens, 64), np.uint16), codes=junk(rng, (tokens, REST), np.int8), steps=junk(rng, (tokens, 160), np.uint8), **{k: junk(rng, tokens, np.float32) for k in ('scales', 'missed', 'norms')})
    return b, Call('pb_cert_pack_kernel', tokens + 1, 256, [*b, layout(tokens)]), Call('split_head', tokens + 1, 256, [Slice('weights'), Slice('exact_at'), Slice('rest_at'), *out(b, 'exact', 'codes', 'steps', 'scales', 'missed', 'norms')])


@test('split_rows')
def _(rng, rows=4, tokens=9000):
    words = (tokens + 31) // 32; b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), **columns(rng), exact=junk(rng, (rows, 64), np.uint16), rest=junk(rng, (rows, REST), np.uint16), **{k: junk(rng, rows, np.float32) for k in ('rest_norms', 'norms')}, most=junk(rng, rows, np.int32), count=junk(rng, 1, np.int32), taken=junk(rng, rows, np.int32), known=junk(rng, (rows, words), np.uint32))
    b['x'][1] = 0; b['x'][2, 77] = 0x7F80; return b, Call('pb_cert_prepare_x_kernel', rows + 1, 256, [*b, rows, layout(tokens)]), Call('split_rows', rows + 1, 256, [Slice('x'), Slice('exact_at'), Slice('rest_at'), *out(b, *list(b)[3:]), words])


def errors(rng, rows, tokens):
    """What bounds how far a logit by the codes is off."""
    return dict(missed=rng.uniform(1e-4, 6e-4, tokens).astype(np.float32), weights=rng.uniform(0.3, 0.8, tokens).astype(np.float32), rest_norms=rng.uniform(40, 80, rows).astype(np.float32), norms=rng.uniform(80, 90, rows).astype(np.float32))


for size, kernel in ((1, '1, true'), (4, '4, false'), (6, '6, true'), (8, '8, false'), (16, '16, 64, 1, 8'), (32, '32, 64, 2, 4'), (48, '48, 64, 3, 4'), (64, '64, 64, 4, 2')):
    def make(rng, rows, tokens=150, size=size, kernel=kernel):
        few = size <= 8; b = dict(x_exact=bf16(rng, (rows, 64), -2, 4), x_rest=bf16(rng, (rows, REST), -6, 2), exact=bf16(rng, (tokens, 64), -6, -2), codes=np.clip(rng.normal(0, 35, (tokens, REST)).round(), -127, 127).astype(np.int8), steps=junk(rng, (tokens, 160), np.uint8), scales=(rng.uniform(1, 2, tokens) * 2.0 ** -20).astype(np.float32),
                                  **errors(rng, rows, tokens), logits=junk(rng, (rows, tokens), np.float32), most=np.full(rows, NOTHING, np.int32))
        if rows > 1: b['x_rest'][rows - 1, 5] = 0x7F80; b['most'][0] = order_f32(50)
        grid, block = (tokens // 4 + 1, (32, 4)) if few else (tokens // 64 + 2, 384 if size == 48 else 256); given = [k for k in b if k not in ('logits', 'most')]
        return b, Call(f'pb_cert_base_{"gemv" if few else "mma"}_kernel<{kernel}>', grid, block, [*b, rows, layout(tokens)]), Call(f'bound_{"few" if few else "many"}_{size}', grid, block, [*map(Slice, given), *out(b, 'logits'), Slice('most')])
    test(f'bound_{"few" if size <= 8 else "many"}_{size}', cases=[dict(rows=size), dict(rows=size if kernel.endswith('true') else size * 3 // 4 - 1, tokens=60)], flips=12,
         named='the C++ computes the room of the last row too, whose logits aren\'t finite, and then takes infinity as the port does')(make)


# ---------------------------------------------------------------- likely.rs
@test('cut_rows', cases=[dict(budget=256), dict(budget=40, fixed=True), dict(budget=300, fixed=True), dict(budget=30, fixed=True), dict(budget=0), dict(budget=12)])
def _(rng, budget, fixed=False, rows=24, tokens=3000):
    logits = rng.gumbel(0, 2, (rows, tokens)).astype(np.float32); logits[6, ::3] = 9; it = errors(rng, rows, tokens); high = logits + it['missed'] * it['rest_norms'][:, None] + 6.5e-4 * it['weights'] * it['norms'][:, None]
    b = dict(logits=logits, **it, most=order_f32(high.max(1)), by=np.array([1, 0.5, 8, np.inf, -1, 0.1, *rng.uniform(0.3, 3, rows - 6)]), cut=junk(rng, rows, np.float32), tie=junk(rng, rows, np.float32), left=junk(rng, rows, np.int32)); b['most'][7] = NOTHING; b['logits'][0, 9] = np.nan
    return b, Call('pb_cert_select_active_hist_kernel', rows + 1, 256, [*b, rows, tokens, budget, fixed]), Call('cut_rows', rows + 1, 256, [*map(Slice, list(b)[:7]), *out(b, 'cut', 'tie', 'left'), budget, int(fixed)])


@test('list_likely', cases=[dict(rows=6), dict(rows=64), dict(rows=9, named=True)])
def _(rng, rows, named=False, tokens=700):
    logits = rng.gumbel(0, 2, (rows, tokens)).astype(np.float32); it = np.sort(logits, 1); b = dict(logits=logits, **errors(rng, rows, tokens), cut=it[:, -5].copy(), tie=it[:, -40].copy(), left=rng.integers(0, 40, rows).astype(np.int32), taken=np.zeros(rows, np.int32), drafted=FIRST + rng.integers(-20, tokens, rows).astype(np.int32),
        ids=junk(rng, tokens, np.int32), masks=junk(rng, tokens, np.uint64), count=i32(0), named=FIRST + rng.integers(-300, tokens, rows).astype(np.int32)); b['cut'][1] = np.inf; b['tie'][2] = np.inf; b['drafted'][3] = -1; grid = tokens // 256 + 1
    return b, Call('pb_cert_mark_union_active_kernel', grid, 256, [*list(b)[:-1], rows, tokens, FIRST, 'named' if named else None], jobs=1), \
        Call('list_likely', grid, 256, [*map(Slice, list(b)[:9]), Slice('drafted'), Slice('named', None if named else 0), *out(b, 'ids', 'masks'), Slice('count'), FIRST], jobs=1)


@test('refine_likely', cases=[dict(rows=40, count=40), dict(rows=64, count=9), dict(rows=3, count=5)], flips=16)
def _(rng, rows, count, tokens=60):
    ids = rng.permutation(tokens).astype(np.int32); masks = junk(rng, tokens, np.uint64); masks[::3] &= np.uint64(0x1F01); masks[1::7] = 0; masks &= np.uint64((1 << rows) - 1); ids[4], ids[2] = tokens, -1
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), ids=ids, masks=masks, count=i32(count), logits=junk(rng, (rows, tokens), np.float32), known=junk(rng, (rows, 2), np.uint32))
    return b, Call('pb_cert_rescore_active_bf16_kernel', 3, 256, [*b, rows, tokens, HIDDEN]), Call('refine_likely', 3, 256, [*map(Slice, ('x', 'head', 'ids', 'masks', 'count')), *out(b, 'logits'), Slice('known'), rows, tokens, 2])


@test('refine_failed', cases=[dict(rows=40, some=True), dict(rows=5, some=False), dict(rows=3, some=True, doubt=False)], flips=16)
def _(rng, rows, some, doubt=True, tokens=42):
    b = dict(x=bf16(rng, (rows, HIDDEN), -6, 2), head=head_of(rng, tokens), failed=(rng.random(rows) < 0.6).astype(np.uint8), any=i32(doubt), logits=junk(rng, (rows, tokens), np.float32), known=junk(rng, (rows, 2), np.uint32)); at = [k if some else None for k in ('failed', 'any', 'known')]
    return b, Call('pb_cert_fallback_bf16_rows_kernel', tokens // 8 + 2, 128, ['x', 'head', *at[:2], 'logits', at[2], rows, tokens, HIDDEN]), \
        Call('refine_failed', tokens // 8 + 2, 128, [Slice('x'), Slice('head'), *(Slice(k, None if some else 0) for k in ('failed', 'any')), *out(b, 'logits'), Slice('known', None if some else 0), rows, tokens])


# ---------------------------------------------------------------- interval.rs
SHARE = np.dtype([(k, 'f8') for k in ('most', 'sum', 'logit')] + [('found', 'i4'), ('pad', 'i4')])
BOUNDS = np.dtype([(k, 'f8') for k in ('low_most', 'low_sum', 'high_most', 'high_sum', 'logit')] + [('found', 'i4'), ('exact', 'i4')])
DRAWN = np.dtype([(k, 'f8') for k in ('low_mass', 'high_mass', 'best')] + [('tops', 'f8', 2), ('best_token', 'i4'), ('top_tokens', 'i4', 2), ('valid', 'i4'), ('pad', 'i4', 2)])
FOR_BONUS = 0x42564231


def records(like, n, **fields):
    it = np.zeros(n, like)
    for k, v in fields.items(): it[k] = v
    return it


def bounded(rng, rows, width, exact=0.02):
    """Logits of a target, most of them only bounded, and those of a draft that is close to it."""
    it = rng.gumbel(0, 3, (rows, width)); near = it + rng.normal(0, 1.5, it.shape); it[-1, 5] = -np.inf; near[-1, 9] = -np.inf; words = (width + 31) // 32
    known = rng.random((rows, width)) < exact; known |= it >= np.sort(it, 1)[:, -60:-59]; known = np.pad(known, ((0, 0), (0, words * 32 - width))).reshape(rows, words, 32); known = (known.astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(2).astype(np.uint32)
    return dict(logits=it.astype(np.float32), known=known, **errors(rng, rows, width)), near.astype(np.float32)


def log_z(row, by): row = row[np.isfinite(row)].astype(np.float64) * by; return np.log(np.exp(row - row.max()).sum()) + row.max()


@test('sum_interval', cases=[dict(width=2560, parts=8), dict(width=2563, parts=16), dict(width=9219, parts=8)], flips=16)
def _(rng, width, parts, rows=7):
    b, _ = bounded(rng, 6, width); b.update(rows=i32(0, 5, 3, 1, 2, 4, 4), drafted=FIRST + i32(5, 9, -3, width, width - 1, 5, int(np.argmax(b['logits'][4]))), by=1 / np.array([1, 0.7, 0.3, 1.3, np.inf, 0.05, 1])); b['logits'][0, 7] = np.nan
    b['out'] = junk(rng, (rows * parts, BOUNDS.itemsize), np.uint8); return b, Call('pb_cert_interval_lse_part_kernel', (parts, rows), 256, [*b, rows, width, FIRST, parts]), Call('sum_interval', (parts, rows), 256, [*map(Slice, list(b)[:-1]), Slice('out', rows * parts), FIRST, parts])


def share_bounds(rng, shape):
    n = int(np.prod(shape)); low, total = rng.normal(20, 3, n), rng.uniform(1, 30, n); it = records(BOUNDS, n, low_most=low, high_most=low + 0.1, low_sum=total, high_sum=total * 1.01, logit=-np.inf); empty = rng.random(n) < 0.15; it['low_most'][empty] = it['high_most'][empty] = -1e300; it['low_sum'][empty] = it['high_sum'][empty] = 0; return it.reshape(shape)


@test('join_sums', cases=[dict(parts=n) for n in (8, 16, 5, 1)])
def _(rng, parts, rows=12):
    b = dict(sums=share_bounds(rng, (rows, parts)), out=junk(rng, (rows, BOUNDS.itemsize), np.uint8)); b['sums']['found'][::3, 0] = 1; b['sums']['exact'][::6, 0] = 1; b['sums']['logit'][::3, 0] = 7.25
    return b, Call('pb_cert_interval_lse_final_kernel', rows + 1, 1, [*b, rows, parts]), Call('join_sums', rows + 1, 1, [Slice('sums', rows * parts), Slice('out', rows), parts])


@test('draw_interval', cases=[dict(kinds=False), dict(kinds=True), dict(kinds=True, bad=True)], flips=16)
def _(rng, kinds, bad=False, n=7, width=2560, parts=8):
    b, near = bounded(rng, 6, width); rows, drafts, by, draft_by = i32(0, 5, 3, 1, 2, 5, 4), i32(0, 5, 3, -1, 2, 5, -1), 1 / np.array([1, 0.7, 0.3, 1.3, 0.8, 0.9, 0.2]), 1 / np.array([1, 0.6, 1, 1, 0.8, 0.8, 1])
    z = [np.array([log_z(x[max(r, 0)], t) for r, t in zip(k, ts)]) for x, k, ts in ((b['logits'], rows, by), (near, drafts, draft_by))]; best = FIRST + np.argmax(b['logits'], 1).astype(np.int32)[rows]; log = np.array([0, -0.4, -3, 0, -0.1, -1, 0])
    if bad: by[4] = np.inf; log[0] = -np.inf; b['norms'][1] = np.inf; b['logits'][3, 8] = np.nan
    b.update(drafts=near, rows=rows, draft_rows=drafts, by=by, draft_by=draft_by, log_weights=np.where(np.arange(n) == 5, -np.inf, log - 0.02), high_log_weights=np.minimum(log + 0.02, 0), log_z=z[0] - 0.05, high_log_z=z[0] + 0.05, draft_log_z=z[1], seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64),
             out=junk(rng, (n * parts, DRAWN.itemsize), np.uint8), kinds=np.array([1, 2, 0, 0, 1, 1, 0], np.uint8), named=best, shares=np.array([rng.uniform(0, 0.6), 1, 0, 0, rng.uniform(0.6, 1), rng.uniform(0, 0.6), 0])); given, more = list(b)[:18], ('kinds', 'named', 'shares')
    return b, Call('pb_cert_interval_res_gumbel_part_kernel', (parts, n), 256, [*given, 'out', n, width, FIRST, parts, FOR_BONUS, *(k if kinds else None for k in more)]), \
        Call('draw_interval', (parts, n), 256, [*map(Slice, given), Slice('out', n * parts), FIRST, parts, FOR_BONUS, *(Slice(k, None if kinds else 0) for k in more)])


def drawn(rng, shape, close=0.1):
    """Draws of parts or ranks. The greatest score that a token can have is mostly its own, and else that of a rival."""
    n = int(np.prod(shape)); score = rng.uniform(-6, 6, n); low = rng.uniform(0, 0.4, n); token = rng.integers(0, 90000, n); it = records(DRAWN, n, low_mass=low, high_mass=low * 1.001 + 1e-4, best=score, best_token=token, valid=1)
    rival = rng.random(n) < close; it['tops'] = np.stack([score + 0.01, score - rng.uniform(-0.005, 3, n)], 1); it['top_tokens'] = np.stack([token, token + 1], 1); it['top_tokens'][rival] = it['top_tokens'][rival, ::-1]; none = rng.random(n) < 0.15
    same = rng.random(n) < 0.1; it['best_token'][same] = 5; it['top_tokens'][same] = 5, 6
    it['best_token'][none] = -1; it['best'][none] = -1e300; it['top_tokens'][none, 1] = -1; it['tops'][none, 1] = -1e300; return it.reshape(shape)


@test('join_draws', cases=[dict(parts=n) for n in (8, 16, 5, 1)])
def _(rng, parts, rows=12):
    b = dict(found=drawn(rng, (rows, parts)), out=junk(rng, (rows, DRAWN.itemsize), np.uint8)); b['found']['valid'][3, 0] = 0; b['found'][4] = records(DRAWN, parts, best=-1e300, tops=-1e300, best_token=-1, top_tokens=-1, valid=1)
    if parts > 2: b['found']['best_token'][5, 1] = b['found']['top_tokens'][5, 1, 0] = b['found']['best_token'][5, 2]; b['found']['best'][5, 1] = b['found']['best'][5, 2]
    return b, Call('pb_cert_interval_res_gumbel_final_kernel', rows + 1, 1, [*b, rows, parts]), Call('join_draws', rows + 1, 1, [Slice('found', rows * parts), Slice('out', rows), parts])


# ---------------------------------------------------------------- verdict.rs
WEIGHED = np.dtype([('depth', 'i4'), ('valid', 'i4'), ('log_z', 'f8', (2, 8)), ('draft_log_z', 'f8', 8), ('log_p', 'f8', (2, 8)), ('log_q', 'f8', 8), ('weights', 'f8', (2, 9)), ('log_weights', 'f8', (2, 9)), ('uniforms', 'f8', 9)])


@test('weigh_interval', cases=[dict(ranks=4, kinds=True), dict(ranks=1, kinds=False), dict(ranks=3, kinds=True)])
def _(rng, ranks, kinds, n=24):
    depths = np.concatenate([i32(8, 3, 0, 5, 1, 8), rng.integers(0, 9, n - 6).astype(np.int32)]); starts = (np.cumsum(depths) - depths).astype(np.int32); items = (np.cumsum(depths + 1) - depths - 1).astype(np.int32); total = int(depths.sum()); every = total + n; tokens = np.arange(total)
    sums = share_bounds(rng, (ranks, total)); m = ranks * total; empty = rng.random(m) < 0.15; drafts = records(SHARE, m, most=np.where(empty, -1e300, rng.normal(20, 3, m)), sum=np.where(empty, 0, rng.uniform(1, 30, m)), logit=-np.inf).reshape(ranks, total)
    for it in sums, drafts: owner = rng.integers(0, ranks, total); it['found'][owner, tokens] = 1; it['logit'][owner, tokens] = rng.uniform(15, 25, total)
    sums['exact'] = 1; sums['exact'][:, 9] = 0; sums['found'][:, 13] = 0; drafts['found'][:, 6] = 0; by = 1 / rng.choice([0.6, 1.0, 1.4], total); by[-1] = np.inf
    b = dict(sums=sums, draft_sums=drafts, by=by, draft_by=1 / rng.choice([0.6, 1.0], total), seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64), depths=depths, starts=starts, items=items, out=junk(rng, (n, WEIGHED.itemsize), np.uint8),
             **{k: junk(rng, every, np.float64) for k in ('log_weights', 'high_log_weights', 'log_z', 'high_log_z', 'draft_log_z')}, kinds=rng.integers(0, 3, total).astype(np.uint8), named=rng.integers(0, 2, total).astype(np.int32), shares=np.where(rng.random(total) < 0.3, rng.choice([0.0, 1.0], total), rng.uniform(0, 1, total)), drafted=rng.integers(0, 2, total).astype(np.int32)); names = list(b)
    return b, Call('pb_cert_bv_merge_r1_kernel', n + 1, 32, [*names[:15], n, 0, total, ranks, *(k if kinds else None for k in names[15:])]), \
        Call('weigh_interval', n + 1, 32, [Slice('sums', m), Slice('draft_sums', m), *map(Slice, names[2:9]), Slice('out', 94 * n), *out(b, *names[10:15]), total, ranks, *(Slice(k, None if kinds else 0) for k in names[15:])])


@test('certify', cases=[dict(ranks=4), dict(ranks=1), dict(ranks=3), dict(ranks=1, fork=False), dict(ranks=4, siblings=False)])
def _(rng, ranks, fork=True, siblings=True, n=48):
    depths = np.concatenate([i32(8, 3, 0, 5, 1, 7, 0, 2, 8, 0, 4, 0), rng.integers(0, 9, n - 12).astype(np.int32)]); items = np.cumsum(depths + 1) - depths - 1; total = int(depths.sum()) + 2 * n; low = np.minimum(0, np.cumsum(rng.normal(-0.4, 0.5, (n, 9)), 1)); low[:, 0] = 0; low[3, 2:] = -np.inf; low[5, 4] = -60; high = np.minimum(low + 1e-3, 0)
    slots = records(WEIGHED, n, depth=depths, valid=1, uniforms=rng.uniform(0, 1, (n, 9)), log_weights=np.stack([low, high], 1), weights=np.exp(np.stack([low, high], 1))); slots['valid'][10] = 0; slots['uniforms'][8] = np.exp(low[8]) + 5e-4; found = drawn(rng, (ranks, total)); found['valid'][0, items[1] + 1] = 0; found['low_mass'][:, items[7] + 1] = found['high_mass'][:, items[7] + 1] = 0
    own = np.arange(n) + total - n; forks = own.astype(np.int32); forks[[1, 4]] = -1, total  # each slot's sibling
    if not siblings: forks[:] = -1
    for slot, sure in ((2, 1), (6, 0), (9, 1), (11, 0)):  # slots without tokens, whose next token is the sibling. Not all siblings' own are sure.
        one = found[:, items[slot]]; one['valid'] = 1; one['best_token'] = 7; one['best'] = 3; one['tops'] = 3.01, 1; one['top_tokens'] = 7, 8; other = found[:, own[slot]]; other['valid'] = 1; other['best_token'] = 5; other['best'] = 2; other['tops'] = 2.01, 1 if sure else 1.9999; other['top_tokens'] = 5, 6
        if not sure: other['tops'][:, 1] = 2.005
    b = dict(slots=slots, found=found, items=items.astype(np.int32), rows=rng.permutation(total).astype(np.int32), out=junk(rng, (n, 8), np.int32), failed=np.zeros(total, np.uint8), any=i32(0), forks=forks, fork_depths=np.zeros(n, np.int32), fork_tokens=np.full(n, 7, np.int32)); b['rows'][items[3]] = -1; names = list(b)
    return b, Call('pb_cert_bv_merge_r2_certify_kernel', n + 1, 32, [*names[:7], n, 0, total, ranks, *(k if fork else None for k in names[7:])]), \
        Call('certify', n + 1, 32, [Slice('slots', n), Slice('found', ranks * total), Slice('items'), Slice('rows'), Slice('out', n), *out(b, 'failed'), Slice('any'), total, ranks, *(Slice(k, None if fork else 0) for k in names[7:])])


if __name__ == '__main__': main('head')
