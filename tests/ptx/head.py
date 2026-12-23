"""The choice of a token, kernels/head."""
from inputs import *
from ptx import At, Call, Slice, main, test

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


if __name__ == '__main__': main('head')
