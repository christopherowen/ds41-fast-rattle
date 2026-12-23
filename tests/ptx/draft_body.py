"""The drafter's body, kernels/draft_body."""
from inputs import *
from ptx import At, Call, Slice, main, test

DTYPE = dict(F32=0, BF16=1)
EPS = 1e-6


def some(name, there): return Slice(name, None if there else 0)
def u32(*it): return np.array(it, np.uint32)


# ---------------------------------------------------------------- taps.rs
TAPS = [dict(batch=b, tail=t, kept=k) for b, t, k in ((1, 1, 1), (0, 1, 0), (1, 0, 1), (0, 0, 1))]


def taps(rng, batch, tail, kept, mean, m=6, taps=3, tap=1, of=4):
    b = dict(streams=bf16(rng, (m, 4 if mean else 1, HIDDEN)), slots=i32(-1, 3, -1, 0, 5, -1), batch=junk(rng, (of, taps, HIDDEN), np.uint16), tail=junk(rng, (128, taps, HIDDEN), np.uint16), kept=junk(rng, (8, taps, HIDDEN), np.uint16))
    names = dict(batch=batch, tail=tail, kept=kept); c = {k: k if v else None for k, v in names.items()}; r = {k: some(k, v) for k, v in names.items()}
    return b, Call('rt_capture_mhc_mean_tap_kernel' if mean else 'rt_sp_scatter_taps_kernel', (20, m), 256, ['streams', 'slots', c['batch'], c['kept'], m, of, taps, tap, HIDDEN, c['tail'], 2]), \
        Call('mean_tap' if mean else 'place_taps', (20, m), 256, [Slice('streams'), Slice('slots'), r['batch'], r['tail'], r['kept'], m, of, taps, tap, 2])


@test('mean_tap', cases=TAPS)
def _(rng, **how): return taps(rng, mean=True, **how)
@test('place_taps', cases=TAPS)
def _(rng, **how): return taps(rng, mean=False, **how)


@test('mean_tap of a shard')
def _(rng, m=5):
    return dict(streams=bf16(rng, (m, 4, HIDDEN)), out=junk(rng, (m, HIDDEN), np.uint16)), Call('rt_sp_mhc_mean_tap_local_kernel', (20, m), 256, ['streams', 'out', m, HIDDEN]), \
        Call('mean_tap', (20, m), 256, [Slice('streams'), Slice('out', 0), Slice('out'), Slice('out', 0), Slice('out', 0), m, m, 1, 0, 0])


def last_hidden(rng, batch, kept, m=6, of=4):
    b = dict(streams=bf16(rng, (m, 4, HIDDEN)), mix=np.abs(floats(rng, (m, 4), -3, 0)), slots=i32(-1, 3, -1, 0, 5, -1), batch=junk(rng, (of, HIDDEN), np.uint16), kept=junk(rng, (8, HIDDEN), np.uint16))
    return b, ['streams', 'mix', 'slots', 'batch' if batch else None, 'kept' if kept else None, m, of, HIDDEN], [Slice('streams'), Slice('mix'), Slice('slots'), some('batch', batch), some('kept', kept), m, of]


@test('last_hidden', cases=[dict(batch=1, kept=1), dict(batch=0, kept=1), dict(batch=1, kept=0)])
def _(rng, **how): b, c, r = last_hidden(rng, **how); return b, Call('rt_capture_last_hidden_kernel<false>', (20, 6), 256, c), Call('last_hidden', (20, 6), 256, r)
@test('last_hidden_early', cases=[dict(batch=1, kept=1), dict(batch=0, kept=1)])
def _(rng, **how): b, c, r = last_hidden(rng, **how); return b, Call('rt_capture_last_hidden_kernel<true>', (20, 6), 256, c), Call('last_hidden_early', (20, 6), 256, r)


@test('join_bands', cases=[dict(bands=4), dict(bands=2), dict(bands=8)])
def _(rng, bands, m=5):
    band = HIDDEN // bands
    return dict(bands=junk(rng, (bands, m, band), np.uint16), joined=junk(rng, (m, HIDDEN), np.uint16)), Call('rt_sp_stitch_nbands_bf16_kernel', (3, m), 256, ['bands', 'joined', m, band, bands]), Call('join_bands', (3, m), 256, [Slice('bands'), Slice('joined'), m, band // 8])


@test('pick_all', cases=[dict(layer=20), dict(layer=17)])
def _(rng, layer, n=9):
    b = dict(positions=np.concatenate([i32(0, 1, 1022, 1023), rng.integers(0, 1023, n - 4)]).astype(np.int32), picks=junk(rng, (n, 512), np.int32), counts=junk(rng, n, np.int32), candidates=junk(rng, n, np.int32))
    return b, Call('rt_csa2_indexer_fast_small_ctx_kernel', n, 256, [*b, n, layer, 2]), Call('pick_all', n, 256, [*map(Slice, b), layer, 2])


@test('record_evens', cases=[dict(width=512), dict(width=128)])
def _(rng, width, n=9, slots=4):
    b = dict(keys=floats(rng, (n, 512)), scores=floats(rng, (n, width)), slots=i32(0, 0, 0, 1, 1, 2, 2, 3, 3), positions=i32(40, 41, 42, 6, 8, 100, 102, 30, 47), bases=i32(39, 8, -1, 30),
             even_keys=junk(rng, (slots, 3, 8, 512), np.float32), even_scores=junk(rng, (slots, 3, 8, 512), np.float32), even_positions=junk(rng, (slots, 3, 8), np.int32))
    return b, Call('rt_csa2_record_spec_even_kernel', (2, n), 256, [*b, n, 1, width]), Call('record_evens', (2, n), 256, [*map(Slice, b), n, 1, width])


@test('check_carry', cases=[dict(), dict(width=0), dict(lone=5), dict(lone=6), dict(at=False, passes=False)])
def _(rng, width=128, lone=None, at=True, passes=True, n=12):
    n = 1 if lone else n
    b = dict(keys=floats(rng, (n, 512)), scores=floats(rng, (n, max(width, 1))), slots=(rng.permutation(64)[:n] - 1).astype(np.int32), positions=np.where(rng.random(n) < 0.8, 2, 1).astype(np.int32) * rng.integers(1, 900, n).astype(np.int32),
             faults=junk(rng, 64, np.uint32), fault_at=junk(rng, 64, np.uint32), passes=junk(rng, 1, np.uint32))
    for row in range(n):
        if row % 3 < 2: b['scores' if width and row % 2 else 'keys'].view(np.uint32)[row, rng.integers(0, width or 512)] = rng.choice([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF])
    return b, Call('rt_csa2_check_even_carry_kernel', n, 256, ['keys', 'scores' if width else None, None if lone else 'slots', None if lone else 'positions', n, width, 'faults', 'fault_at' if at else None, 'passes' if passes else None, 77, 9, lone or -1]), \
        Call('check_carry', n, 256, [Slice('keys'), some('scores', width), some('slots', not lone), some('positions', not lone), n, width, Slice('faults'), some('fault_at', at), some('passes', passes), 77, 9, lone or -1])


if __name__ == '__main__': main('draft_body')
