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


if __name__ == '__main__': main('head')
