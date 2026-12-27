"""The drafter's body, kernels/draft_body."""
from inputs import *
from ptx import TESTS, At, Call, Slice, Struct, main, test
from ring import Ring

TESTS.clear()  # Those of the ring run with their own crate.

DTYPE = dict(F32=0, BF16=1)
EPS = 1e-6


def some(name, there): return Slice(name, None if there else 0)
def slices(*names): return [Slice(n) for n in names]


def outs(b, *names):
    """Slices of as many elements as the arrays have. By itself, `Slice` divides by the alignment, which the PTX doesn't have for a
    `DisjointSlice` or a struct."""
    return [Slice(n, b[n].size) for n in names]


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


def last_hidden(rng, batch, kept, m=6, of=4, last=-1):
    b = dict(streams=bf16(rng, (m, 4, HIDDEN)), mix=np.abs(floats(rng, (m, 4), -3, 0)), slots=i32(-1, 3, -1, 0, 5, last), batch=junk(rng, (of, HIDDEN), np.uint16), kept=junk(rng, (8, HIDDEN), np.uint16))
    return b, ['streams', 'mix', 'slots', 'batch' if batch else None, 'kept' if kept else None, m, of, HIDDEN], [Slice('streams'), Slice('mix'), Slice('slots'), some('batch', batch), some('kept', kept), m, of]


@test('last_hidden', cases=[dict(batch=1, kept=1), dict(batch=0, kept=1), dict(batch=1, kept=0), dict(batch=1, kept=1, last=6)])
def _(rng, **how): b, c, r = last_hidden(rng, **how); return b, Call('rt_capture_last_hidden_kernel<false>', (20, 6), 256, c), Call('last_hidden', (20, 6), 256, r)
@test('last_hidden_early', cases=[dict(batch=1, kept=1), dict(batch=0, kept=1), dict(batch=1, kept=1, last=6)])
def _(rng, **how): b, c, r = last_hidden(rng, **how); return b, Call('rt_capture_last_hidden_kernel<true>', (20, 6), 256, c), Call('last_hidden_early', (20, 6), 256, r)


@test('join_bands', cases=[dict(bands=4), dict(bands=2), dict(bands=8)])
def _(rng, bands, m=5):
    band = HIDDEN // bands
    return dict(bands=junk(rng, (bands, m, band), np.uint16), joined=junk(rng, (m, HIDDEN), np.uint16)), Call('rt_sp_stitch_nbands_bf16_kernel', (3, m), 256, ['bands', 'joined', m, band, bands]), Call('join_bands', (3, m), 256, [Slice('bands'), Slice('joined'), m, band // 8])


# v0.19.0 has a second kernel for this, which also writes -1 behind a row's last entry. That is what lies there at first.
@test('pick_all', cases=[dict(layer=20), dict(layer=17), dict(layer=20, clears=True), dict(layer=17, clears=True)])
def _(rng, layer, clears=False, n=9):
    b = dict(positions=np.concatenate([i32(0, 1, 1022, 1023), rng.integers(0, 1023, n - 4)]).astype(np.int32), picks=junk(rng, (n, 512), np.int32), counts=junk(rng, n, np.int32), candidates=junk(rng, n, np.int32))
    if clears: b['picks'][:] = -1
    name = 'rt_dsv41_iota_vis_kernel' if clears else 'rt_csa2_indexer_fast_small_ctx_kernel'
    return b, Call(name, n, 256, [*b, n, layer, 2]), Call('pick_all', n, 256, [*map(Slice, b), layer, 2])


@test('record_evens', cases=[dict(width=512), dict(width=128), dict(width=128, last=44)])
def _(rng, width, n=9, slots=4, last=47):
    b = dict(keys=floats(rng, (n, 512)), scores=floats(rng, (n, width)), slots=i32(0, 0, 0, 1, 1, 2, 2, 3, 3), positions=i32(40, 41, 42, 6, 8, 100, 102, 30, last), bases=i32(39, 8, -1, 30),
             even_keys=junk(rng, (slots, 3, 8, 512), np.float32), even_scores=junk(rng, (slots, 3, 8, 512), np.float32), even_positions=junk(rng, (slots, 3, 8), np.int32))
    return b, Call('rt_csa2_record_spec_even_kernel', (2, n), 256, [*b, n, 1, width]), Call('record_evens', (2, n), 256, [*map(Slice, b), n, 1, width])


@test('check_carry', cases=[dict(), dict(width=0), dict(width=1), dict(width=512), dict(lone=5), dict(lone=6), dict(at=False, passes=False), dict(n=11)])
def _(rng, width=128, lone=None, at=True, passes=True, n=12):
    n = 1 if lone else n
    b = dict(keys=floats(rng, (n, 512)), scores=floats(rng, (n, max(width, 1))), slots=(rng.permutation(64)[:n] - 1).astype(np.int32), positions=np.where(rng.random(n) < 0.8, 2, 1).astype(np.int32) * rng.integers(1, 900, n).astype(np.int32),
             faults=junk(rng, 64, np.uint32), fault_at=junk(rng, 64, np.uint32), passes=junk(rng, 1, np.uint32))
    if n == 11: b['positions'][-1] = 8  # its last row has something to report, and none of the other cases' does
    for row in range(n):
        if row % 3 < 2: b['scores' if width and row % 2 else 'keys'].view(np.uint32)[row, rng.integers(0, width or 512)] = rng.choice([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF])
    return b, Call('rt_csa2_check_even_carry_kernel', n, 256, ['keys', 'scores' if width else None, None if lone else 'slots', None if lone else 'positions', n, width, 'faults', 'fault_at' if at else None, 'passes' if passes else None, 77, 9, lone or -1]), \
        Call('check_carry', n, 256, [Slice('keys'), some('scores', width), some('slots', not lone), some('positions', not lone), n, width, Slice('faults'), some('fault_at', at), some('passes', passes), 77, 9, lone or -1])


# ---------------------------------------------------------------- keys.rs
TURNS = np.float32(1 / 10000 ** (np.arange(0, 64, 2) / 64))


def dense(rng, shape, kind, low=-2, high=2): return dict(wide=floats(rng, shape, low, high), narrow=bf16(rng, shape, low, high)), 'wide' if kind == 'F32' else 'narrow', [some('wide', kind == 'F32'), some('narrow', kind != 'F32')]
def places(rng, n): return np.concatenate([i32(0, 127, 128, 105700, 999_999), rng.integers(0, 300_000, n)]).astype(np.int32)[:n]


KINDS = [dict(kind='F32'), dict(kind='BF16')]


def keys(rng, kind, n=7):
    norm, name, both = dense(rng, 512, kind)
    it = bf16(rng, (n, 512), -9, 3); it[n - 1] = 0; it[n - 2] = bf16(rng, 512, -100, 60)
    return dict(keys=it, **norm, positions=places(rng, n), turns=TURNS, slots=(rng.permutation(n) - 1).astype(np.int32), windows=junk(rng, (n, 128, 512), np.uint16)), name, both


@test('finish_draft_keys', cases=KINDS)
def _(rng, kind, n=7):
    b, name, both = keys(rng, kind)
    return b, Call('rt_dspark_kv_norm_rope_qdq_scatter_kernel', n, 256, ['keys', name, DTYPE[kind], 'positions', 'turns', None, None, n, EPS]), Call('finish_draft_keys', n, 256, [Slice('keys'), *both, Slice('positions'), Slice('turns'), EPS])


@test('keys_to_window', cases=KINDS)
def _(rng, kind, n=7):
    b, name, both = keys(rng, kind); b['slots'] += 1
    return b, Call('rt_dspark_kv_norm_rope_qdq_scatter_kernel', n, 256, ['keys', name, DTYPE[kind], 'positions', 'turns', 'slots', 'windows', n, EPS]), Call('keys_to_window', n, 256, [Slice('keys'), *both, Slice('positions'), Slice('turns'), Slice('slots'), Slice('windows'), EPS])


@test('keys_to_window without a slot', cases=KINDS)
def _(rng, kind, n=7):
    b, name, both = keys(rng, kind)
    return b, Call('dspark_kv_norm_rope_qdq_scatter_pred_kernel', n, 256, ['keys', name, DTYPE[kind], 'positions', 'turns', 'slots', 'windows', n, EPS]), Call('keys_to_window', n, 256, [Slice('keys'), *both, Slice('positions'), Slice('turns'), Slice('slots'), Slice('windows'), EPS])


@test('spread_keys', cases=KINDS)
def _(rng, kind, drafts=2, length=5):
    b, name, both = keys(rng, kind, drafts + 1); n = drafts * length; b['positions'] = places(rng, n); b['full'] = junk(rng, (n, 512), np.uint16)
    return b, Call('dspark_dedup_kv_norm_rope_qdq_kernel', n, 256, ['keys', name, DTYPE[kind], 'positions', 'turns', 'full', drafts, length, EPS]), \
        Call('spread_keys', n, 256, [Slice('keys'), *both, Slice('positions'), Slice('turns'), Slice('full'), drafts, length, EPS])


@test('norm_and_quantize', cases=KINDS)
def _(rng, kind, n=3):
    norm, name, both = dense(rng, HIDDEN, kind)
    b = dict(rows=bf16(rng, (n, HIDDEN), -9, 3), **norm, codes=junk(rng, (n, HIDDEN), np.uint8), scales=junk(rng, (n, HIDDEN // 32), np.uint8)); b['rows'][1] = bf16(rng, HIDDEN, -100, 60); b['rows'][2, :40] = 0
    return b, Call('dspark_main_norm_quant_5120_kernel', n, 256, ['rows', name, DTYPE[kind], 'codes', 'scales', n, EPS]), Call('norm_and_quantize', n, 256, [Slice('rows'), *both, Slice('codes'), Slice('scales'), EPS])


# ---------------------------------------------------------------- adapter.rs


@test('project_states', cases=[dict(m=8), dict(m=11), dict(m=3)])
def _(rng, m):
    b = dict(states=bf16(rng, (m, HIDDEN), -6, 1), weights=bf16(rng, (128, HIDDEN), -9, -3), bias=floats(rng, 128, -3, 1), out=junk(rng, (m, 128), np.float32))
    return b, Call('res16_project_ctx_kernel', (128, (m + 7) // 8), (32, 4), [*b, m, HIDDEN]), Call('project_states', (128, (m + 7) // 8), (32, 4), [*slices('states', 'weights', 'bias'), *outs(b, 'out')])


def network(rng, rows, rank=16, depths=8):
    strengths = np.abs(floats(rng, depths, -3, 1, 0)); strengths[2] = 0
    return dict(context=floats(rng, (rows, 128), -4, 2), first=bf16(rng, (64, 128), -6, 0), conditions=floats(rng, (depths, 64, 4), -4, 1), first_bias=floats(rng, (depths, 64), -4, 1), second=bf16(rng, (depths, rank, 64), -5, 0),
                second_bias=floats(rng, (depths, rank), -4, 0), strengths=strengths)


GIVEN = ('confidence', 'entropy', 'agreement')
STEPS = [dict(step=0), dict(step=1, given=GIVEN[:1]), dict(step=2), dict(step=7, given=()), dict(step=9)]


@test('adapt_step', cases=STEPS)
def _(rng, step, given=GIVEN, n=5, rows=3, at=2):
    net = network(rng, n * rows); b = dict(**net, confidence=floats(rng, n, -4, 1), entropy=floats(rng, n, -2, 3), agreement=floats(rng, n, -4, 1), out=junk(rng, (n, 16), np.float32), strength=junk(rng, n, np.float32))
    return b, Call('res16_mlp_step_kernel', n, 64, [*net, *(g if g in given else None for g in GIVEN), 'out', 'strength', n, rows, step, at, 8]), \
        Call('adapt_step', n, 64, [*slices(*net), *(some(g, g in given) for g in GIVEN), *outs(b, 'out', 'strength'), rows, step, at])


@test('adapt_all', cases=[dict(rows=4), dict(rows=11), dict(rows=0)])
def _(rng, rows, n=12):
    net = network(rng, n); b = dict(**net, out=junk(rng, (n, 16), np.float32), strength=junk(rng, n, np.float32))
    return b, Call('res16_mlp_all_rows_kernel', n, 64, [*b, n, rows, 8]), Call('adapt_all', n, 64, [*slices(*net), *outs(b, 'out', 'strength'), rows])


@test('adapt_gated', cases=[dict(rank=r, **s) for r in (16, 32) for s in STEPS[:4]] + [dict(rank=16, step=3, tokens=False)])
def _(rng, rank, step, given=GIVEN, tokens=True, n=6, rows=3, at=1, known=40):
    net = network(rng, n * rows, rank); wide = dict(gate=bf16(rng, (64, 256), -7, -1), shift=bf16(rng, (64, 256), -7, 0), recurrent=floats(rng, (64, rank), -5, 0))
    b = dict(**net, tokens=i32(-1, 39, 40, 0, 7, 22), embeddings=bf16(rng, (known, 256), -4, 2), **wide, bases=floats(rng, (8, 4), -2, 2), markovs=floats(rng, (8, 4), -2, 2), confidence=np.array([-1, 0.1, 0.3, 0.6, 0.9, np.nan], np.float32),
             entropy=floats(rng, n, -2, 3), agreement=floats(rng, n, -4, 1), last=floats(rng, (n, rank), -3, 2), out=junk(rng, (n, rank), np.float32), **{k: junk(rng, n, np.float32) for k in ('strength', 'base_scale', 'markov_scale')})
    first = ['conditions', 'first_bias', 'second', 'second_bias', 'strengths', 'bases', 'markovs']; last = ['last', 'out', 'strength', 'base_scale', 'markov_scale']; edges = [0.25, 0.5, 0.75]; t = 'tokens' if tokens else None
    return b, Call('res16_mlp_step_v2_kernel', n, (32, 32), ['context', t, 'embeddings', known, 'first', *wide, *first, *edges, *(g if g in given else None for g in GIVEN), *last, n, rows, step, at, 8, rank]), \
        Call('adapt_gated', n, (32, 32), [Slice('context'), some('tokens', tokens), Slice('embeddings'), Slice('first'), *slices(*wide, *first), *(some(g, g in given) for g in GIVEN), *outs(b, *last), *edges, rows, step, at, rank])


TANH = 'the C++ takes tanh the way for small and for large numbers and picks one, and the port takes one'


@test('add_adapter', cases=[dict(rank=16), dict(rank=32)], named=TANH)
def _(rng, rank, n=3, depths=2, step=1, words=600):
    b = dict(tokens=bf16(rng, (words, rank), -7, 1), results=floats(rng, (n, rank), -5, 1), strength=np.array([0.7, 0, 1.4], np.float32), logits=floats(rng, (n * depths, words), -3, 5))
    return b, Call('res16_add_logits_inplace_kernel', (3, n), 256, [*b, n, depths, step, words, rank]), Call('add_adapter', (3, n), 256, [*slices('tokens', 'results', 'strength'), *outs(b, 'logits'), depths, step, words, rank])


# ---------------------------------------------------------------- extras.rs
@test('fast_keys', cases=[dict(rank=16), dict(rank=32), dict(rank=16, markov=False), dict(rank=32, state=False), dict(rank=32, keep=False, markov=False, state=False)])
def _(rng, rank, markov=True, state=True, keep=True, n=5, depths=3, step=1, first=2, known=50, width=256):
    b = dict(tokens=i32(-1, 3, 50, 49, 1), embeddings=bf16(rng, (known, width), -4, 2), states=bf16(rng, (n * depths, HIDDEN), -8, 2), step_keys=junk(rng, (n, rank), np.float32), keys=junk(rng, (20, rank), np.float32))
    b['embeddings'][3] = 0; b['states'][3 * depths + step] = 0; b['states'][4 * depths + step, 77] = 0x7F80; b['embeddings'][1, 5] = 0xFFC0
    return b, Call(f'rt_hfd_compute_keys_strided_kernel<{rank}>', n, 32, ['tokens', 'embeddings' if markov else None, known, width, 'states' if state else None, HIDDEN, 'step_keys', 'keys' if keep else None, 20, first, n, depths, step]), \
        Call(f'fast_keys_{rank}', n, 32, [Slice('tokens'), some('embeddings', markov), some('states', state), *outs(b, 'step_keys'), *(outs(b, 'keys') if keep else [some('keys', False)]), known if markov else 0, width, first, depths, step])


BOUNDS = np.dtype([('length', 'i4'), ('valid', 'i4'), *((k, 'f8', 8) for k in ('zpl', 'zph', 'zq', 'pl', 'ph', 'q')), *((k, 'f8', 9) for k in ('wl', 'wh', 'll', 'lh', 'u'))])
PRIOR = np.dtype([('active', 'u4'), ('longest', 'u4'), ('tokens', 'i4', 5), ('count', 'i4'), ('first_token', 'i4'), ('first_boost', 'f4'), ('padding', 'i4'), ('after', 'i4', 8), ('chain', 'i4', 8), ('boost', 'f4', 8), ('gap', 'u4'),
                  ('followers', [('hash', 'u8'), ('token', 'i4'), ('boost', 'f4')], 128)])


@test('bounds_to_sums')
def _(rng, n=9):
    bounds = np.zeros(n, BOUNDS); bounds['length'] = i32(-2, 0, 1, 3, 5, 7, 8, 9, 4)
    for k in BOUNDS.names[2:]: bounds[k] = rng.normal(0, 2, bounds[k].shape)
    for k in ('wl', 'wh'): bounds[k] = rng.uniform(-0.2, 1.2, bounds[k].shape)
    verdicts = rng.integers(0, 9, (n, 8)).astype(np.int32); verdicts[:, 3] = rng.integers(0, 2, n); verdicts[:, 5] = rng.integers(0, 3, n) * (rng.random(n) < 0.5)
    b = dict(bounds=bounds, verdicts=verdicts.view('V32').reshape(n), sums=junk(rng, n * 480, np.uint8).view('V480'), outcomes=junk(rng, n * 240, np.uint8).view('V240'))
    return b, Call('rt_pbc_to_hfd_bv_bridge_kernel', n, 32, [*b, n]), Call('bounds_to_sums', n, 32, outs(b, *b))


def split_mix(x): x = x + 0x9E3779B97F4A7C15 & U64; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & U64; x = (x ^ x >> 27) * 0x94D049BB133111EB & U64; return x ^ x >> 31
def hash_of(tokens):
    h = split_mix(len(tokens) * 0x517CC1B727220A95 & U64 ^ 0x53504632)
    for t in tokens: h = split_mix(h ^ (t & 0xFFFFFFFF) + 0x9E3779B97F4A7C15 + (h << 6 & U64) + (h >> 2) & U64)
    return h or 1


U64 = (1 << 64) - 1


def priors(rng, n, last, vocabulary):
    """Tables in which some of the endings of what a draft looks back at have a follower."""
    it = np.zeros(n, PRIOR); looks = rng.integers(0, 9, (n, 5)).astype(np.int32); counts = rng.integers(0, 6, n).astype(np.int32)
    for i, p in enumerate(it):
        p['active'], p['longest'] = i % 7 != 6, rng.integers(2, 7); p['tokens'], p['count'] = looks[i], rng.integers(-1, 7); p['first_token'] = rng.integers(-1, 50); p['first_boost'] = rng.uniform(0, 5)
        p['after'] = rng.integers(0, 9, 8); p['after'][::2] = last[i]; p['chain'] = rng.integers(-1, vocabulary, 8); p['boost'] = rng.uniform(0, 4, 8)
        seen = [*looks[i][:counts[i]]]; seen = [*seen, last[i]][-5:] if last[i] >= 0 else seen
        p['followers']['token'] = -1
        for k in range(2, len(seen) + 1):
            if rng.random() < 0.6:
                h = hash_of([int(t) for t in seen[-k:]]); at = h & 127
                for _ in range(rng.integers(0, 3)): p['followers'][at] = (rng.integers(1, 1 << 62), 5, 1); at = at + 1 & 127
                p['followers'][at] = (h, rng.integers(-1, vocabulary + 60), rng.uniform(-0.2, 4))
    return it, looks, counts


@test('start_looking_back')
def _(rng, n=20):
    b = dict(priors=priors(rng, n, np.zeros(n, np.int32), 100)[0], looks=junk(rng, (n, 5), np.int32), counts=junk(rng, n, np.int32))
    return b, Call('rt_p25b_sam_soft_prior_init_ctx_kernel', 1, n, [*b, n]), Call('start_looking_back', 1, 256, outs(b, *b))


@test('raise_suggested', cases=[dict(step=0), dict(step=1), dict(step=2, scaled=False), dict(step=2, scaled=False, scale=0.0), dict(step=1, tokens=False)])
def _(rng, step, scaled=True, scale=1.3, tokens=True, n=40, depths=3, words=90, first=30):
    last = rng.integers(-1, 9, n).astype(np.int32); p, looks, counts = priors(rng, n, last if step and tokens else np.full(n, -1, np.int32), 140)
    b = dict(priors=p, looks=looks, counts=counts, tokens=last, logits=floats(rng, (n * depths, words)), scales=floats(rng, n, -15, 2)); b['logits'][rng.random(b['logits'].shape) < 0.05] = -np.inf; b['scales'][:2] = np.inf, np.nan
    return b, Call('rt_p25b_sam_soft_prior_apply_kernel', 1, n, ['priors', 'looks', 'counts', 'tokens' if tokens else None, 'logits', 'scales' if scaled else None, scale, n, depths, step, words, first]), \
        Call('raise_suggested', 1, 256, [*outs(b, 'priors', 'looks', 'counts'), some('tokens', tokens), *outs(b, 'logits'), some('scales', scaled), scale, depths, step, words, first])


@test('combine_scales', cases=[dict(given=g) for g in ('bmt', 't', 'bt', 'mt', 'b')])
def _(rng, given, n=30):
    b = dict(b=floats(rng, n), m=floats(rng, n), t=floats(rng, n), base=junk(rng, n, np.float32), markov=junk(rng, n, np.float32))
    for k in 'bmt': b[k][rng.integers(0, n, 6)] = np.inf, -np.inf, np.nan, 0, np.nan, np.inf
    return b, Call('rt_p25b_combine_scales_kernel', 1, n, [*(k if k in given else None for k in 'bmt'), 1.25, 0.8, 'base', 'markov', n]), Call('combine_scales', 1, 256, [*(some(k, k in given) for k in 'bmt'), 1.25, 0.8, *outs(b, 'base', 'markov')])


# ---------------------------------------------------------------- rows.rs
KEPT = [dict(kept=5), dict(kept=7), dict(kept=1)]


@test('keep_streams', cases=KEPT)
def _(rng, kept, n=2, length=7):
    b = dict(streams=junk(rng, (n * length, 4 * HIDDEN), np.uint16), norms=junk(rng, n * length, np.float32), positions=junk(rng, n * length, np.int32), kept_streams=junk(rng, (n * kept, 4 * HIDDEN), np.uint16),
             kept_norms=junk(rng, n * kept, np.float32), kept_positions=junk(rng, n * kept, np.int32))
    return b, Call('rt_dspark_compact_mtp2_h4_meta_kernel', (4, n * kept), 256, [*b, n, length, kept, 4 * HIDDEN]), \
        Call('keep_streams', (4, n * kept), 256, [*slices('streams', 'norms', 'positions'), Slice('kept_streams', 2560 * n * kept), *outs(b, 'kept_norms', 'kept_positions'), length, kept])


@test('keep_rows', cases=KEPT)
def _(rng, kept, n=2, length=7, width=1536):
    b = dict(rows=junk(rng, (n * length, width), np.uint16), kept_rows=junk(rng, (n * kept, width), np.uint16))
    return b, Call('rt_dspark_compact_mtp2_rows_bf16_kernel', (1, n * kept), 256, [*b, n, length, kept, width]), Call('keep_rows', (1, n * kept), 256, [Slice('rows'), Slice('kept_rows', n * kept * width // 8), n, length, kept, width // 8])


@test('keep_codes', cases=KEPT)
def _(rng, kept, n=2, length=7):
    b = dict(codes=junk(rng, (n * length, HIDDEN), np.uint8), scales=junk(rng, (n * length, 160), np.uint8), kept_codes=junk(rng, (n * kept, HIDDEN), np.uint8), kept_scales=junk(rng, (n * kept, 160), np.uint8))
    return b, Call('rt_dspark_compact_mtp2_act_fp8_kernel', (2, n * kept), 256, [*b, n, length, kept, HIDDEN]), \
        Call('keep_codes', (2, n * kept), 256, [*slices('codes', 'scales'), Slice('kept_codes', n * kept * 320), *outs(b, 'kept_scales'), n, length, kept])


@test('gather_rows', cases=[dict(first=0), dict(first=2)])
def _(rng, first, n=2, length=7, kept=4):
    b = dict(rows=junk(rng, ((first + n) * length, HIDDEN), np.uint16), kept_rows=junk(rng, (n * kept, HIDDEN), np.uint16))
    return b, Call('rt_dspark_gather_bk_hidden_kernel', (20, n * kept), 256, [*b, first, n, length, kept, HIDDEN]), Call('gather_rows', (20, n * kept), 256, [Slice('rows'), *outs(b, 'kept_rows'), first, n, length, kept])


# ---------------------------------------------------------------- attention.rs
def unit(rng, shape): return bf16(rng, shape, -7, -2)


@test('attend', cases=[dict(kind='F32'), dict(kind='BF16', rows=5), dict(kind='F32', heads=2, per=2), dict(kind='BF16', heads=1, per=1)])
def _(rng, kind, rows=7, heads=8, per=4, n=4, length=7, first_head=8):
    b = dict(queries=unit(rng, (n * rows, heads, 512)), windows=unit(rng, (4, 128, 512)), slots=i32(2, 0, 3, 1), firsts=i32(0, 126, 5, 0), spans=i32(6, 5 | 3 << 8, 7 | 6 << 8 | 1 << 16, 1 << 16 | 7 << 8), draft_keys=unit(rng, (n * length, 512)),
             wide=floats(rng, 80, -2, 2), narrow=bf16(rng, 80, -2, 2), out=junk(rng, (n * rows, heads, 512), np.uint16))
    grid, block, f = (heads // per, n * rows), (32, per), kind == 'F32'; first = [*b][:6]
    return b, Call('rt_dspark_bidir_attn_kernel', grid, block, [*first, 'wide' if f else 'narrow', DTYPE[kind], 'out', 11.3, n, length, heads, first_head, 0 if rows == length else rows]), \
        Call(f'attend_draft_{per}', grid, block, [*slices(*first), some('wide', f), some('narrow', not f), Slice('out', n * rows * heads * 64), 11.3, length, heads, first_head, rows])


# Three sums take a quarter turn from an angle, and the last seldom matters below 105,615.
LARGE = 'the C++ brings large angles down the quick way too, before it does that the long way'


@test('spread_queries', named=LARGE)
def _(rng, n=2, length=5, heads=3):
    b = dict(queries=bf16(rng, (n + 1, heads, 512)), positions=places(rng, n * length), turns=TURNS, full=junk(rng, (n * length, heads, 512), np.uint16))
    return b, Call('dspark_dedup_scatter_rope_tail64_bf16_kernel', (heads, n * length), 64, [*b, n, length, heads, 512]), Call('spread_queries', (heads, n * length), 64, [*slices('queries', 'positions', 'turns'), Slice('full', n * length * heads * 64), n, length, heads])


@test('turn_back_and_quantize')
def _(rng, n=7, heads=3):
    b = dict(results=bf16(rng, (n, heads, 512), -9, 3), positions=places(rng, n), turns=TURNS, codes=junk(rng, (n, heads * 512), np.uint8), scales=junk(rng, (n, heads * 16), np.uint8)); b['results'][1] = bf16(rng, (heads, 512), -100, 60); b['results'][2, 0] = 0
    return b, Call('dspark_inv_rope_tail64_quant_fp8_kernel', (heads, n), 128, [*b, n, heads]), Call('turn_back_and_quantize', (heads, n), 128, [*slices('results', 'positions', 'turns'), Slice('codes', n * heads * 128), *outs(b, 'scales'), heads])


# ---------------------------------------------------------------- routing.rs
@test('route', cases=[dict(kind='F32'), dict(kind='BF16'), dict(kind='F32', experts=384, count=6), dict(kind='BF16', experts=100, count=8)])
def _(rng, kind, experts=128, count=3, n=9):
    bias, name, both = dense(rng, experts, kind, -6, -2)
    b = dict(scores=(1 / (1 + np.exp(-rng.normal(-2, 2, (n, experts))))).astype(np.float32), **bias, chosen=junk(rng, (n, count), np.int32), weights=junk(rng, (n, count), np.float32)); s = b['scores']
    s[1] = np.nan; s[2] = np.nan; s[2, 5] = 0.5; s[3, rng.integers(0, experts, 40)] = np.nan; s[4] = np.round(s[4] * 4) / 4; s[5, 40:42] = np.inf; s[6] = -np.inf; s[6, 33] = 1; s[7] = np.nan; s[7, 1] = 0.25
    return b, Call('rt_router_topk_generic_canonical_kernel', n, 32, ['scores', name, DTYPE[kind], 'chosen', 'weights', n, experts, count]), Call('route', n, 32, [Slice('scores'), *both, *outs(b, 'chosen', 'weights'), n, experts, count])


@test('list_rows', cases=[dict(), dict(experts=384, count=6, n=60), dict(experts=128, count=3, n=100)])
def _(rng, experts=20, count=3, n=7):
    chosen = np.stack([np.sort(rng.permutation(experts)[:count]) for _ in range(n)]).astype(np.int32)
    b = dict(chosen=chosen, weights=floats(rng, (n, count)), actives=junk(rng, experts, np.int32), starts=junk(rng, experts + 1, np.int32), rows=junk(rng, n * count, np.int32), pair_weights=junk(rng, n * count, np.float32),
             pair_of=junk(rng, n * count, np.int32), active_count=junk(rng, 1, np.int32)); o = [*b][2:]
    return b, Call('rt_moe_pack_csr_generic_kernel', 1, 256, ['chosen', 'weights', n, experts, count, *o]), Call('list_rows', 1, 256, [*slices('chosen', 'weights'), *outs(b, *o), count])


@test('combine', cases=[dict(shared=1), dict(shared=0)])
def _(rng, shared, n=5, count=3):
    b = dict(results=floats(rng, (n * count, HIDDEN)), pair_of=rng.permutation(n * count).astype(np.int32), shared=floats(rng, (n, HIDDEN)), out=junk(rng, (n, HIDDEN), np.float32)); b['pair_of'][4] = -1
    return b, Call('rt_moe_canonical_combine_generic_kernel', (20, n), 256, ['results', 'pair_of', 'shared' if shared else None, 'out', n, HIDDEN, count]), \
        Call('combine', (20, n), 256, [*slices('results', 'pair_of'), some('shared', shared), *outs(b, 'out'), n, count])


# ---------------------------------------------------------------- logits.rs
@test('scale_logits')
def _(rng, n=3000): b = dict(logits=floats(rng, n)); return b, Call('rt_scale_f32_inplace_kernel', 4, 256, ['logits', n, 1.37]), Call('scale_logits', 4, 256, [*outs(b, 'logits'), 1.37])


@test('scale_logits_by', cases=[dict(there=1), dict(there=1, wide=4)])
def _(rng, there, wide=12, n=3000):
    b = dict(logits=floats(rng, n), scales=np.array([0.77, 1.2], np.float32))
    return b, Call('rt_scale_f32_inplace_devscale_kernel', wide, 256, ['logits', n, 'scales']), Call('scale_logits_by', wide, 256, [*outs(b, 'logits'), Slice('scales', 1)])


MARKOV = [dict(kinds='FF'), dict(kinds='BB'), dict(kinds='BF', first=0), dict(kinds='BB', both=(1, 1)), dict(kinds='FB', first=3)]


def markov(rng, by, kinds, first=77, both=(0.8, 1.3), n=6, depths=3, step=1, words=70, known=40, width=256):
    e, h = (('wide' if k == 'F' else 'narrow') for k in kinds); rows = words if first == 3 else words + first - 9; at = 0 if first == 3 else first
    b = dict(logits=floats(rng, (n * depths, words)), tokens=i32(0, -1, 39, 40, 5, 6), wide_e=floats(rng, (known, width), -6, 0), narrow_e=bf16(rng, (known, width), -6, 0), wide_h=floats(rng, (rows, width), -6, 0), narrow_h=bf16(rng, (rows, width), -6, 0),
             scales=np.array(both, np.float32))
    t = lambda n, k: [some(f'{x}_{n}', x == k) for x in ('wide', 'narrow')]
    return b, Call('rt_dspark_markov_add_devscale_kernel' if by else 'rt_dspark_markov_add_kernel', (18, n), (32, 4), ['logits', 'tokens', f'{e}_e', int(e != 'wide'), known, f'{h}_h', int(h != 'wide'), rows, n, depths, step, words, first, width,
                *(['scales'] if by else both)]), Call('add_markov_by' if by else 'add_markov', (18, n), (32, 4), [*outs(b, 'logits'), Slice('tokens'), *t('e', e), *t('h', h), depths, step, words, at, width, *([Slice('scales', 1)] if by else both)])


@test('add_markov', cases=MARKOV)
def _(rng, both=(0.8, 1.3), **how): return markov(rng, False, both=tuple(map(float, both)), **how)
@test('add_markov_by', cases=MARKOV)
def _(rng, **how): return markov(rng, True, **how)


@test('confidence', cases=[dict(kinds='BB'), dict(kinds='FF'), dict(kinds='BF', longer=0), dict(kinds='FB', longer=5)])
def _(rng, kinds, longer=256, n=6, length=3, step=1, known=40, width=256):
    e, h = (('wide' if k == 'F' else 'narrow') for k in kinds); size = HIDDEN + longer; t = lambda n, k: [some(f'{x}_{n}', x == k) for x in ('wide', 'narrow')]
    b = dict(states=bf16(rng, (n * length, HIDDEN), -5, 1), tokens=i32(0, -1, 39, 40, 5, 6), wide_e=floats(rng, (known, width), -5, 1), narrow_e=bf16(rng, (known, width), -5, 1), wide_p=floats(rng, size, -8, -2), narrow_p=bf16(rng, size, -8, -2), out=junk(rng, n, np.float32))
    b['states'][5 * length + step, 100] = 0x7F80
    return b, Call('rt_dspark_confidence_step_kernel', n, 256, ['states', 'tokens', f'{e}_e', int(e != 'wide'), known, width, f'{h}_p', int(h != 'wide'), size, 'out', n, length, step, HIDDEN]), \
        Call('confidence', n, 256, [*slices('states', 'tokens'), *t('e', e), *t('p', h), *outs(b, 'out'), length, step, width])


@test('start_second', cases=[dict(fork=7), dict(fork=-1)])
def _(rng, fork):
    b = dict(root=np.array([(5, fork, *rng.integers(0, 99, 10))], np.int32), tokens=junk(rng, 3, np.int32), seeds=junk(rng, 3, np.uint64), positions=junk(rng, 3, np.uint64), temperatures=junk(rng, 3, np.float32), top_ps=junk(rng, 3, np.float32))
    return b, Call('rt_dspark_seed_y_kernel', 1, 1, [*b]), Call('start_second', 1, 1, [Slice('root', 1), *outs(b, *[*b][1:])])


@test('best_two', cases=[dict(), dict(temperature=0.0), dict(coupling=1.7, words=300), dict(coupling=0.0), dict(words=90)])
def _(rng, temperature=0.8, coupling=0.6, words=1500, n=4, first=4000):
    b = dict(logits=rng.normal(0, 4, (n, words)).astype(np.float32), out=junk(rng, n * 64, np.uint8).view('V64')); x = b['logits']; x[1] = np.round(x[1]); x[2, rng.integers(0, words, words // 3)] = -np.inf; x[3] = np.nan; x[3, 7] = 1; x[0, 11] = x[0].min() - 3000
    seed, at = np.uint64(0x1234567890ABCDEF), np.uint64(105_700)
    return b, Call('rt_dspark_local_top2_lse_kernel', n, 256, ['logits', n, words, first, seed, at, np.float64(temperature), np.float64(coupling), 'out']), \
        Call('best_two', n, 256, [Slice('logits'), Slice('out', n), words, first, seed, at, np.float64(temperature), np.float64(coupling)])


# ---------------------------------------------------------------- forks.rs
def forks(count, slot, first, slots, shared): return i32(count, slot, first, *slots, *shared, 0, 0, 0, 0, 0)


@test('pair_forks', cases=[dict(count=2), dict(count=9), dict(count=0), dict(count=1)])
def _(rng, count, n=11):
    b = dict(forks=forks(count, 1, 100, (4, 5, 6, 7), (2, 4, 1, 6)), slots=i32(1, 1, 1, 4, 5, 5, 6, 7, 4, 4, 7), positions=i32(100, 101, 103, 103, 105, 106, 102, 107, 105, 103, 107), pairs=junk(rng, n, np.int32))
    if count == 0: b['slots'][:] = 1
    return b, Call('rt_fork_fix_pair_kernel', 1, 32, [*b, n]), Call('pair_forks', 1, 32, [Slice('forks', 1), *slices('slots', 'positions'), *outs(b, 'pairs')])


@test('share_entries', cases=[dict(ratio=2, first=130, wide=1), dict(ratio=1, first=61, wide=0), dict(ratio=2, first=120, wide=1, count=4)])
def _(rng, ratio, first, wide, count=2, source=1, pages=2, pool=10):
    tables = rng.permutation(pool)[:0]; t = np.full((8, 4, pages), -1, np.int32); free = iter(rng.permutation(pool).tolist()); t[2, source] = [next(free), next(free)]
    for s in (3, 5, 6): t[s, source] = [next(free), next(free)]
    t[6, source, 0] = t[2, source, 0]; t[4, source] = [next(free), -1]
    b = dict(forks=forks(count, 2, first, (3, 5, 6, 4), (7, 3, 5, 7)), tables=t, key=junk(rng, pool * 64 * 512, np.uint16), fp4=junk(rng, pool * 64 * 288, np.uint8), wide=junk(rng, pool * 64 * 128, np.uint16), index=junk(rng, pool * 4352, np.uint8))
    return b, Call('rt_fork_sync_prefix_comp_kv_kernel', 8, 256, ['forks', 'tables', 'key', 'fp4', 'wide' if wide else None, 'index', source, ratio, pages]), \
        Call('share_entries', 8, 256, [Slice('forks', 1), Slice('tables'), Slice('key', pool * 16384), Slice('fp4', pool * 4608), Slice('wide', pool * 4096 * wide), Slice('index', pool * 1088), source, ratio, pages])


# ---------------------------------------------------------------- streams.rs
@test('start_streams', cases=[dict(kinds='FF'), dict(kinds='BB'), dict(kinds='BF')])
def _(rng, kinds, known=6):
    e, w = (('wide' if k == 'F' else 'narrow') for k in kinds); n = 4
    b = dict(tokens=i32(3, -1, 6, 5), wide_e=floats(rng, (known, HIDDEN), -9, 3), narrow_e=bf16(rng, (known, HIDDEN), -9, 3), wide_w=floats(rng, HIDDEN, -2, 2), narrow_w=bf16(rng, HIDDEN, -2, 2), streams=junk(rng, (n, 4, HIDDEN), np.uint16),
             scales=junk(rng, n, np.float32), normed=junk(rng, (n, HIDDEN), np.uint16), codes=junk(rng, (n, HIDDEN), np.uint8), code_scales=junk(rng, (n, HIDDEN // 32), np.uint8)); o = [*b][5:]
    return b, Call('dspark_dedup_embed_mhc_init_norm_quant_kernel', n, 256, ['tokens', f'{e}_e', int(e != 'wide'), f'{w}_w', int(w != 'wide'), *o, n, HIDDEN, known, EPS]), \
        Call('start_streams', n, 256, [Slice('tokens'), some('wide_e', e == 'wide'), some('narrow_e', e != 'wide'), some('wide_w', w == 'wide'), some('narrow_w', w != 'wide'), Slice('streams', n * 2560), Slice('scales', n), Slice('normed', n * 1280),
                                       Slice('codes', n * 1280), Slice('code_scales', n * 160), EPS])


BY_COUNTER = 'the last block to arrive reads what the others wrote'


def projected(rng, n, kinds):
    f, o = (('wide' if k == 'F' else 'narrow') for k in kinds); pick = lambda n, k: [some(f'{x}_{n}', x == k) for x in ('wide', 'narrow')]
    b = dict(scales=np.abs(floats(rng, n, -2, 1, 0)), parts=floats(rng, (n, 24, 8), -6, -1), arrived=np.zeros(1, np.uint32), wide_f=floats(rng, 3, -1, 1), narrow_f=bf16(rng, 3, -1, 1), wide_o=floats(rng, 24, -2, 2), narrow_o=bf16(rng, 24, -2, 2),
             before=junk(rng, (n, 4), np.float32), after=junk(rng, (n, 4), np.float32), matrix=junk(rng, (n, 16), np.float32)); o3 = ['before', 'after', 'matrix']
    return b, [f'{f}_f', int(f != 'wide'), f'{o}_o', int(o != 'wide')], o3, [*pick('f', f), *pick('o', o)], outs(b, *o3)


for wide, name in ((True, 'project_streams_wide'), (False, 'project_streams_narrow')):
    @test(name, cases=[dict(n=5), dict(n=8, kinds='BB'), dict(n=11, flips=0), dict(n=1, kinds='FB')], handover=BY_COUNTER)
    def _(rng, n, kinds='FF', wide=wide, name=name, flips=0):
        b, cpp, theirs, port, ours = projected(rng, n, kinds); b['parts'] = junk(rng, (n, 24, 8), np.float32)
        b |= dict(streams=bf16(rng, (n, 4 * HIDDEN), -9, 1), weights=(floats if wide else bf16)(rng, (24, 4 * HIDDEN), -11, -4))
        return b, Call(f'dspark_mhc_project_sinkhorn_kernel<{int(not wide)}, 8>'.replace('<1', '<true').replace('<0', '<false'), (24, 1, 8), 128, ['streams', 'weights', 'scales', 'parts', 'arrived' if n <= 8 else None, *cpp, *theirs, n, 4 * HIDDEN]), \
            Call(name, 192, 128, [Slice('streams', n * 5120), Slice('weights', 24 * 5120), Slice('scales', n), Slice('parts', n * 48), Slice('arrived', 1), *port, *ours])


@test('balance_draft_mixes', cases=[dict(n=11), dict(n=16, kinds='BB')])
def _(rng, n, kinds='FF'):
    b, cpp, theirs, port, ours = projected(rng, n, kinds); return b, Call('dspark_sinkhorn_tiles_kernel', 2, 128, ['parts', 'scales', *cpp, *theirs, n]), Call('balance_draft_mixes', 2, 128, [Slice('parts', n * 48), Slice('scales', n), *port, *ours])


def updated(rng, mode, kind, drafts=2, length=3):
    n = drafts * length; there = drafts + 1 if mode == 'first' else n; w, name, both = dense(rng, HIDDEN, kind); last = mode in ('mixed', 'plain')
    b = dict(streams=bf16(rng, (there, 4, HIDDEN), -9, 2), after=floats(rng, (there, 4), -1, 1), matrix=floats(rng, (there, 16), -4, 0), before=floats(rng, (there, 4), -2, 1), **w, out=junk(rng, (n, 4, HIDDEN), np.uint16),
             scales=junk(rng, n, np.float32), normed=junk(rng, (n, HIDDEN), np.uint16), codes=junk(rng, (n, HIDDEN), np.uint8), code_scales=junk(rng, (n, HIDDEN // 32), np.uint8), mixed=junk(rng, (n, HIDDEN), np.uint16))
    b['streams'][0, 0, :9] = [0x7F00, 0x0100, 0x0080, 0x2000, 0x5F80, 0x2080, 0x5F7F, 0x8001, 0xDF80]
    a = lambda it, there: it if there else None; o = [a('out', not last), a('scales', not last), 'normed', a('codes', not last), a('code_scales', not last), a('mixed', mode == 'mixed')]; sizes = [n * 2560, n, n * 1280, n * 1280, n * 160, n * 640]
    flags = f'{mode == "first"}, {not last}, {mode == "mixed"}>'.lower(); slots = [drafts, length]
    return b, flags, ['streams', 'after', 'matrix', 'before', name, DTYPE[kind], *o, n, *slots, HIDDEN, EPS], [Slice('streams', there * 2560), *slices('after', 'matrix', 'before'), *both, *[Slice(x or y, k if x else 0) for x, y, k in zip(o, ('out', 'scales', 'normed', 'codes', 'code_scales', 'mixed'), sizes)],
                                                                                                       drafts, length if mode == 'first' else 0, EPS], n


MODES = [dict(mode='first', kind='F32'), dict(mode='codes', kind='BF16'), dict(mode='mixed', kind='F32'), dict(mode='plain', kind='BF16')]


@test('update_draft_streams', cases=MODES)
def _(rng, mode, kind):
    b, flags, cpp, port, n = updated(rng, mode, kind); b['output'] = floats(rng, (n, HIDDEN), -8, 1)
    return b, Call(f'dspark_mhc_post_update_norm_quant_256t_kernel<false, {flags}', n, 256, [cpp[0], 'output', *cpp[1:]]), Call('update_draft_streams', n, 256, [Slice('output'), *port])


class Buffers:
    """The state of a ring whose three slots have four buffers each: this rank's, and those of the others."""
    def __init__(self, rng, rank, each, make, own, lag=0, failed=0):
        self.slab = make(rng, 12 * each // (4 if make is floats else 2), -8, 1); self.state = np.zeros(640, np.uint8); word = lambda at, *it: self.state.__setitem__(slice(at, at + 8 * len(it)), np.array(it, np.uint64).view(np.uint8))
        word(0, 1007, 1000, rank | failed << 32); self.links = {(24 if own == 'send' else 120) + 8 * slot: ('slab', slot * 4 * each) for slot in range(3)} | {48 + 24 * slot + 8 * k: ('slab', (slot * 4 + 1 + k) * each) for slot in range(3) for k in range(3)}


def ringed(rng, quarters, mode, kind, rank, failed=0):
    b, flags, cpp, port, n = updated(rng, mode, kind); r = Buffers(rng, rank, n * HIDDEN * (2 if quarters else 4) // (4 if quarters else 1), bf16 if quarters else floats, 'aux' if quarters else 'send', failed=failed); b |= dict(state=r.state, slab=r.slab)
    return b, Call(f'dspark_ring_fused_mhc_epilogue_256t_kernel<{str(quarters).lower()}, {flags[:-1]}, 4>', n, 256, [None, 'state', np.uint64(0), None, *cpp]), \
        Call('update_streams_from_quarters' if quarters else 'update_streams_from_sums', n, 256, [Slice('state', 1), Slice('slab', r.slab.nbytes // 16), *port]), (), dict(state=r.links)


RANKS = [dict(rank=k, **it) for k, it in enumerate(MODES)] + [dict(rank=2, failed=1, **MODES[1])]


@test('update_streams_from_sums', cases=RANKS)
def _(rng, **how): return ringed(rng, False, **how)
@test('update_streams_from_quarters', cases=RANKS)
def _(rng, **how): return ringed(rng, True, **how)


# ---------------------------------------------------------------- three.rs
def scored(rng, n, experts): return dict(states=bf16(rng, (n, HIDDEN), -6, 1), weights=bf16(rng, (experts, HIDDEN), -8, -2, 0), scores=junk(rng, (n, experts), np.float32))


@test('score_few', cases=[dict(n=5), dict(n=16), dict(n=12, wide=1), dict(n=6, early=False)])
def _(rng, **how): return scored_few(rng, **how)
@test('score_few_early', cases=[dict(n=7), dict(n=16, wide=1)])
def _(rng, **how): return scored_few(rng, early=True, **how)


def scored_few(rng, n, wide=0, experts=24, early=None):
    b = scored(rng, n, experts); b['states'][0, :wide * 2560] = 0x3F80; b['weights'][:3, :wide * 2560] = 0x3C80
    cpp = 'warp_kernel<5120>' if early is None else f'warp_pdl_kernel<5120, {str(early).lower()}>'
    return b, Call('dspark_router_' + cpp, experts // 8, 32, ['states', 'weights', 'scores', n, experts]), Call('score_few' + '_early' * bool(early), experts // 8, 32, [*slices('states', 'weights'), *outs(b, 'scores'), n, experts])


@test('score_many', cases=[dict(n=20), dict(n=37)])
def _(rng, n, experts=16):
    b = scored(rng, n, experts); grid = (experts // 8, -(-n // 32)); b['states'][0, :2560] = 0x3F80; b['weights'][:3, :2560] = 0x3C80
    return b, Call('dspark_router_bf16_tc_kernel<2>', grid, 128, ['states', 'weights', 'scores', n, experts, HIDDEN]), Call('score_many', grid, 128, [*slices('states', 'weights'), *outs(b, 'scores'), n, experts])


@test('route_three', cases=[dict(kind='F32', n=9), dict(kind='BF16', n=70), dict(kind='F32', n=250, few=1), dict(kind='F32', n=9, experts=100)])
def _(rng, **how): return routed(rng, **how)
@test('route_three_of_few', cases=[dict(kind='BF16', n=8, most=8), dict(kind='F32', n=16)])
def _(rng, **how): return routed(rng, early=False, **how)
@test('route_three_of_few_early', cases=[dict(kind='F32', n=16), dict(kind='F32', n=8, most=8), dict(kind='BF16', n=12)])
def _(rng, **how): return routed(rng, early=True, **how)


def routed(rng, kind, n, experts=128, few=0, early=None, most=16):
    bias, name, both = dense(rng, experts, kind, -6, -2); m = 3 * n
    b = dict(scores=(1 / (1 + np.exp(-rng.normal(-2, 2, (n, experts))))).astype(np.float32), **bias, chosen=junk(rng, m, np.int32), weights=junk(rng, m, np.float32), actives=junk(rng, experts, np.int32), starts=junk(rng, experts + 1, np.int32), listed=junk(rng, m, np.int32),
             pair_weights=junk(rng, m, np.float32), pair_of=junk(rng, m, np.int32), turns=junk(rng, m, np.uint8), active_count=junk(rng, 1, np.int32), counters=junk(rng, 2, np.uint32)); s = b['scores']; o = [*b][3:]
    s[:, 40:] *= 1 - 0.9 * few; s[1] = np.nan; s[2] = np.nan; s[2, 5] = 0.5; s[3, rng.integers(0, experts, 40)] = np.nan; s[4] = np.round(s[4] * 4) / 4; s[5, 40:42] = np.inf; s[6] = -np.inf; s[6, 33] = 1; s[7] = np.nan; s[7, 1:3] = 0.25
    if n > 8: s[8] = -b[name][:].astype(np.float32) * (kind == 'F32')
    cpp = 'kernel' if early is None else f'pdl_kernel<{str(early).lower()}, {most}>'
    return b, Call('dspark_router_topk3_csr_' + cpp, 1, 256, ['scores', name, DTYPE[kind], *o, n, experts]), Call('route_three' + '_of_few' * (early is not None) + '_early' * bool(early), 1, 256, [Slice('scores'), *both, *outs(b, *o), n, experts])


# ---------------------------------------------------------------- products.rs
def coded(rng, rows, width, low=118, high=124):
    """e4m3 codes, and scales for 32 of them."""
    return fp8(rng, (rows, width)), rng.integers(low, high, (rows, width // 32)).astype(np.uint8)


@test('first_queries_16', cases=[dict(drafts=2), dict(drafts=15, length=2), dict(drafts=1, length=1)], named=LARGE)
def _(rng, **how): return first_queries(rng, 16, **how)
@test('first_queries_32', cases=[dict(drafts=18, length=2)], named=LARGE)
def _(rng, **how): return first_queries(rng, 32, **how)


def first_queries(rng, rows, drafts, length=5, width=1024, inner=512):
    a, a_scale = coded(rng, drafts + 1, inner); w, w_scale = coded(rng, width, inner); w_scale = w_scale[::32]; n = drafts * length; threads = 8 * rows
    b = dict(rows=a, row_scales=a_scale, weights=w, weight_scales=w_scale.copy(), positions=places(rng, n), frequencies=np.exp(-np.arange(32) / 4).astype(np.float32), queries=junk(rng, (n, width), np.uint16)); names = ['rows', 'row_scales', 'weights', 'weight_scales', 'positions', 'frequencies']
    return b, Call(f'dspark_dedup_wq_b_rope_kernel<{rows // 16}, 4, 8, 2>', width // 32, threads, [*names, 'queries', drafts, length, width, inner, 0]), Call(f'first_queries_{rows}', width // 32, threads, [*slices(*names), Slice('queries', n * width // 2), drafts, length, width, inner // 32])


@test('shared_expert', cases=[dict(n=20), dict(n=40)], handover=BY_COUNTER)
def _(rng, n, width=64):
    a, a_scale = coded(rng, n, HIDDEN); (g, g_scale), (u, u_scale) = coded(rng, width, HIDDEN), coded(rng, width, HIDDEN); grid = (width // 4, -(-n // 32))
    b = dict(rows=a, row_scales=a_scale, gate=g, gate_scales=g_scale[::32].copy(), up=u, up_scales=u_scale[::32].copy(), sums=junk(rng, (2, n, width), np.float32), arrived=np.zeros(grid[1] * width // 32, np.uint32), codes=junk(rng, (n, width), np.uint8), code_scales=junk(rng, (n, width // 32), np.uint8))
    return b, Call('dspark_shared_w1w3_swiglu_quant_m32_kernel<16, 2>', grid, 128, [*b, n, width, HIDDEN]), Call('shared_expert', grid, 128, [*slices(*[*b][:8]), *outs(b, 'codes', 'code_scales'), n, width])


# ---------------------------------------------------------------- experts.rs
def packed_rows(rng, rows, count):
    """Rows of `count` scales, each packed as a least one and one or two bits for each, or as plain bytes, and where each begins."""
    out, at = [], []
    for row in range(rows):
        kind = int(rng.integers(0, 3)); at.append(sum(map(len, out))); least = int(rng.integers(118, 125))
        if kind == 0: out.append(bytes([0]) + rng.integers(118, 128, count).astype(np.uint8).tobytes()); continue
        out.append(bytes([kind, least]) + np.packbits(rng.integers(0, 2, count * kind).astype(np.uint8), bitorder='little').tobytes())
    return np.frombuffer(b''.join(out) + bytes(8), np.uint8).copy(), np.array(at, np.uint32)


class Experts:
    """Rows and the three experts that each has, listed by expert, and the experts' weights. Some experts share theirs, since a test needs only a few."""
    def __init__(self, rng, n, pool, packed):
        self.b, self.links, self.rng, self.packed = {}, {}, rng, packed; self.ids = sorted(int(e) for e in rng.choice(128, pool, replace=False)); weight = 1 / (1 + rng.permutation(pool)); weight = weight / weight.sum()
        pairs = sorted((int(e), row, slot) for row in range(n) for slot, e in enumerate(sorted(rng.choice(self.ids, 3, replace=False, p=weight)))); active = sorted({p[0] for p in pairs}); rest = 128 - len(active); self.pairs = len(pairs)
        self.b |= dict(rows=np.array([p[1] for p in pairs], np.uint32), slots=np.array([p[2] for p in pairs], np.uint8), shares=rng.uniform(0.02, 1.5, len(pairs)).astype(np.float32), active=np.array(active + [0] * rest, np.uint32), count=np.array([len(active)], np.uint32),
                       starts=np.array([sum(p[0] < e for p in pairs) for e in active] + [len(pairs)] * (rest + 1), np.uint32))

    def table(self, name, parts, size):
        """Pointers to an array for each expert, as C++ has them in `name_at`, and with lengths in elements of `size` bytes in `name_of` for Rust."""
        at, of = np.zeros(128, np.uint64), np.zeros((128, 2), np.uint64); self.b |= {name: np.concatenate(parts), name + '_at': at, name + '_of': of}; self.links |= {name + '_at': {}, name + '_of': {}}; starts = np.cumsum([0] + [it.nbytes for it in parts])
        for k, e in enumerate(self.ids):
            which = k % len(parts); of[e, 1] = parts[which].nbytes // size; self.links[name + '_at'][8 * e] = self.links[name + '_of'][16 * e] = (name, int(starts[which]))

    def layer(self, w, s, o, rows, columns, odd=0):
        """The weights of a layer, and its scales, which are packed or not."""
        count = columns // 32; blobs = [packed_rows(self.rng, rows, count) if self.packed else (self.rng.integers(118, 128, rows * count + odd).astype(np.uint8), None) for _ in range(3)]
        self.table(w, [raw(self.rng, rows * columns // 2) for _ in range(3)], 16); self.table(s, [np.concatenate([it, np.zeros(-len(it) % 16, np.uint8)]) for it, _ in blobs], 1)
        if self.packed: self.table(o, [at for _, at in blobs], 4)

    def tables(self, *names):
        """The tables' arguments for C++, and those for Rust."""
        return [n + '_at' if n in self.b else None for n in names], [Slice(n + '_of', 128) if n in self.b else Slice('active', 0) for n in names]


BY_TURNS = 'a row and its columns have a number that says whose turn it is'


class Wire:
    """The ring's control block and the GPU's state before a collective is sent, and its buffers. `way`: a credit that is there, one that the card's flag gives, no flags from the card, a fault known or not, and the first use of the state."""
    def __init__(self, rng, way, n, width):
        size = n * width * 4
        last, first = (1, True) if way == 'first' else (7, False)
        r = Ring(rng, last, 2, send=size, receive=0, aux=0, direct=way != 'plain', settled=not first, balance_from=4096, fault=5 * (way == 'fault'), failed=way == 'known')
        r.slab = junk(rng, 3 * size // 4, np.float32); r.write(r.state, 224, *[r.seq + (way == 'there')] * 2)
        self.b = r.buffers(waves=np.zeros(128, np.uint8)); self.links = dict(state={at: it for at, it in r.links.items() if at < 48})
        self.cpp = [Struct('QQQIIi4x', 'control', 'state', 'waves', 3, 1 << 31 | 5, n)]
        self.port = [Slice('control', 1), Slice('state', 1), Slice('slab', 3 * size // 16), Slice('waves', 1, 80), 3, 1 << 31 | 5]


WAYS = ['there', 'card', 'plain', 'first', 'fault', 'known']


def wired(rng, way, n, width):
    """The buffers and arguments of a kernel that may send its sums."""
    if way is None: return {}, {}, [bytes(40)], [], 'false'
    it = Wire(rng, way, n, width); return it.b, it.links, it.cpp, it.port, 'true'


def last_layers(name, rows, cases, columns=576):
    """Each of four ranks has 576 of the 2304 columns, and each of two 1152."""
    @test(name, cases=cases, handover=BY_TURNS)
    def _(rng, n, pool=9, packed=True, shared=True, way=None, width=128, grid=5, odd=0):
        it = Experts(rng, n, pool, packed); it.layer('w', 's', 'o', width, columns, odd); more, links, cpp, port, sent = wired(rng, way, n, width)
        b = it.b | dict(codes=fp8(rng, (it.pairs, columns)), scales=rng.integers(118, 128, (it.pairs, columns // 32)).astype(np.uint8), sums=junk(rng, (n, width), np.float32), turns=np.zeros((n, width // 64), np.uint32), counter=np.zeros(1, np.uint32)) | more
        if shared: b['shared'] = floats(rng, (n, width))
        theirs, mine = it.tables('w', 's', 'o'); del b['shares']
        return b, Call(f'dspark_moe_w2_fused_combine_kernel<{columns}, {rows // 16}, 2, 3, {sent}>', grid, 128, ['codes', 'scales', 'starts', 'active', 'count', *theirs, 'sums', width, 'counter', 'rows', 'slots', 'shared' if shared else None, 'turns', *cpp]), \
            Call(name, grid, 128, [Slice('codes'), *slices('scales', 'starts', 'active', 'count'), *mine, *slices('rows', 'slots'), Slice('shared') if shared else Slice('codes', 0), Slice('sums', n * width // 4), *slices('turns', 'counter'), width, *port]), (), it.links | links


last_layers('last_layers_16', 16, [dict(n=5), dict(n=40, shared=False), dict(n=3, packed=False)])
last_layers('last_layers_32', 32, [dict(n=60), dict(n=50, packed=False, shared=False)])
last_layers('last_layers_16_to_ring', 16, [dict(n=5, way=way) for way in WAYS])
last_layers('last_layers_32_to_ring', 32, [dict(n=50, way=way) for way in ('there', 'card')])

last_layers('last_layers_16_1152', 16, [dict(n=5), dict(n=40, shared=False), dict(n=3, packed=False)], 1152)
last_layers('last_layers_32_1152', 32, [dict(n=60), dict(n=50, packed=False, shared=False)], 1152)
last_layers('last_layers_16_to_ring_1152', 16, [dict(n=5, way=way) for way in WAYS], 1152)
last_layers('last_layers_32_to_ring_1152', 32, [dict(n=50, way=way) for way in ('there', 'card')], 1152)


def first_layers(name, most, early, cases):
    @test(name, cases=cases)
    def _(rng, n, pool=9, packed=True, width=96, grid=5, odd=0):
        it = Experts(rng, n, pool, packed); it.layer('g', 'gs', 'go', width, HIDDEN, odd); it.layer('u', 'us', 'uo', width, HIDDEN, odd); x, x_scales = coded(rng, n, HIDDEN); m = it.pairs; b = it.b | dict(x=x, x_scales=x_scales)
        for layer in 'gate', 'up': w, scale = coded(rng, width, HIDDEN); b |= {f'shared_{layer}': w, f'shared_{layer}_scales': scale[::32].copy()}
        b |= dict(shared_codes=junk(rng, (n, width), np.uint8), shared_scales=junk(rng, (n, width // 32), np.uint8), codes=junk(rng, (m, width), np.uint8), scales=junk(rng, (m, width // 32), np.uint8), counter=np.zeros(1, np.uint32)); del b['slots']
        theirs, mine = it.tables('g', 'gs', 'go', 'u', 'us', 'uo'); head = ['x', 'x_scales', 'shared_gate', 'shared_gate_scales', 'shared_up', 'shared_up_scales', 'shared_codes', 'shared_scales', 'rows', 'shares', 'starts', 'active']; e = str(early).lower()
        return b, Call(f'dspark_moe_w1w3_fused_pdl_kernel<{e}, {most}>', grid, 128, [*head, *theirs, 'codes', 'scales', n, HIDDEN, width, 'count', 'counter']), \
            Call(name, grid, 128, [*slices(*head[:6]), *outs(b, *head[6:8]), *slices(*head[8:]), *mine, *outs(b, 'codes', 'scales'), n, width, *slices('count', 'counter')]), (), it.links


first_layers('first_layers_8', 8, False, [dict(n=8, packed=False), dict(n=4)])
first_layers('first_layers_16', 16, False, [dict(n=16, packed=False), dict(n=10)])
first_layers('first_layers_8_early', 8, True, [dict(n=3), dict(n=5, packed=False, odd=1)])
first_layers('first_layers_16_early', 16, True, [dict(n=11), dict(n=13, packed=False)])


def all_last_layers(name, most, early, cases, columns=576):
    @test(name, cases=cases, handover=BY_COUNTER if 'ring' in name else None)
    def _(rng, n, pool=7, packed=True, way=None, width=96, odd=0):
        it = Experts(rng, n, pool, packed); it.layer('w', 's', 'o', width, columns, odd); more, links, cpp, port, sent = wired(rng, way, n, width); w, w_scales = coded(rng, width, columns); shared, shared_scales = coded(rng, n, columns); scale = lambda *n: rng.integers(118, 128, n).astype(np.uint8)
        b = it.b | dict(codes=fp8(rng, (it.pairs, columns)), scales=scale(it.pairs, columns // 32), shared_codes=shared, shared_scales=shared_scales, shared_w=w, shared_w_scales=w_scales[::32].copy(), sums=junk(rng, (n, width), np.float32)) | more; del b['shares']
        theirs, mine = it.tables('w', 's', 'o'); tail = ['shared_codes', 'shared_scales', 'shared_w', 'shared_w_scales']; e = str(early).lower()
        return b, Call(f'dspark_moe_w2_compact_pdl_kernel<{e}, {sent}, {most}, {columns}>', width // 32, 128, ['codes', 'scales', 'starts', 'active', 'count', *theirs, 'rows', 'slots', *tail, 'sums', n, width, *cpp]), \
            Call(name, width // 32, 128, [*slices('codes', 'scales', 'starts', 'active', 'count'), *mine, *slices('rows', 'slots', *tail), Slice('sums', n * width // 4), n, width, *port]), (), it.links | links


all_last_layers('all_last_layers_8', 8, False, [dict(n=8, packed=False), dict(n=4)])
all_last_layers('all_last_layers_16', 16, False, [dict(n=16, packed=False), dict(n=10)])
all_last_layers('all_last_layers_8_to_ring', 8, False, [dict(n=8, way='card'), dict(n=5, way='there')])
all_last_layers('all_last_layers_16_to_ring', 16, False, [dict(n=16, way='card'), dict(n=11, way='there')])
all_last_layers('all_last_layers_8_early', 8, True, [dict(n=5), dict(n=7, packed=False)])
all_last_layers('all_last_layers_16_early', 16, True, [dict(n=11), dict(n=15, packed=False)])
all_last_layers('all_last_layers_8_to_ring_early', 8, True, [dict(n=5, way='there'), dict(n=4, way='known'), dict(n=8, way='card', packed=False)])
all_last_layers('all_last_layers_16_to_ring_early', 16, True, [dict(n=11, way='there'), dict(n=9, way='fault'), dict(n=16, way='card', packed=False)])

all_last_layers('all_last_layers_8_1152', 8, False, [dict(n=8, packed=False), dict(n=4)], 1152)
all_last_layers('all_last_layers_16_1152', 16, False, [dict(n=16, packed=False), dict(n=10)], 1152)
all_last_layers('all_last_layers_8_to_ring_1152', 8, False, [dict(n=8, way='card'), dict(n=5, way='there')], 1152)
all_last_layers('all_last_layers_16_to_ring_1152', 16, False, [dict(n=16, way='card'), dict(n=11, way='there')], 1152)
all_last_layers('all_last_layers_8_early_1152', 8, True, [dict(n=5), dict(n=7, packed=False)], 1152)
all_last_layers('all_last_layers_16_early_1152', 16, True, [dict(n=11), dict(n=15, packed=False)], 1152)
all_last_layers('all_last_layers_8_to_ring_early_1152', 8, True, [dict(n=5, way='there'), dict(n=4, way='known'), dict(n=8, way='card', packed=False)], 1152)
all_last_layers('all_last_layers_16_to_ring_early_1152', 16, True, [dict(n=11, way='there'), dict(n=9, way='fault'), dict(n=16, way='card', packed=False)], 1152)


# ---------------------------------------------------------------- setup.rs
BATCH = np.dtype([(k, t, n) for k, t, n in (('slots', '<i4', 64), ('firsts', '<i4', 64), ('counts', '<i4', 64), ('tokens', '<i4', 256), ('positions', '<i4', 256), ('tokens_once', '<i4', 65),
                                            ('last_tokens', '<i4', 64), ('temperatures', '<f4', 64), ('most_likely', '<f4', 64), ('space', '<i4', (1,)), ('seeds', '<u8', 64), ('steps', '<u8', 64),
                                            ('commit_rows', '<i4', 128), ('commit_slots', '<i4', 128), ('commit_positions', '<i4', 128), ('end', 'u1', 56))])
PARTS = 'slots firsts counts tokens positions tokens_once seeds temperatures steps most_likely last_tokens commit_rows commit_slots commit_positions'.split()


@test('unpack_batch', cases=[dict(drafts=5, rows=40, commits=30), dict(drafts=64, rows=256, commits=128), dict(drafts=1, rows=8, commits=0, without=('most_likely', 'last_tokens', 'commit_rows', 'commit_slots', 'commit_positions'))])
def _(rng, drafts, rows, commits, without=()):
    b = dict(batch=junk(rng, (1, 6464), np.uint8).view(BATCH)) | {k: junk(rng, BATCH[k].shape, BATCH[k].base) for k in PARTS if k not in without}
    n = dict(tokens=rows, positions=rows, tokens_once=drafts + 1, commit_rows=commits, commit_slots=commits, commit_positions=commits)
    return b, Call('dspark_unpack_meta_slab_kernel<0>', 1, 256, ['batch', *[k if k in b else None for k in PARTS], drafts, rows, commits]), \
        Call('unpack_batch', 1, 256, [Slice('batch', 1), *[Slice(k, n.get(k, drafts)) if k in b else Slice('batch', 0) for k in PARTS]])


def matrix(rng, n):
    """An int8 matrix. Most of its values are small, as those of the head are."""
    return np.clip(np.rint(rng.normal(0, 22, (n, 5120)) * rng.choice([1, 1, 1, 3], (n, 5120))), -128, 127).astype(np.int8)


@test('pack_draft')
def _(rng, n=2):
    w = matrix(rng, n); w[0, :32] = 3; w[0, 32:64] = -128; w[0, 64:80] = np.arange(16) - 8; b = dict(raw=w, tiles=junk(rng, (n * 10, 320), np.uint8))
    return b, Call('pack_draft5_kernel<0>', 6, 128, ['raw', 'tiles', n * 320]), Call('pack_draft', 6, 128, [Slice('raw'), Slice('tiles', n * 10)])


TILE = np.dtype([('mask', '<u4'), ('offset', '<u4')])


def packed7(w):
    """`pack_head` for seven bits (include/ds41_dspark_packed_head.hpp). A lane has sixteen values, four to a word."""
    n = len(w); it = w.astype(np.uint8).reshape(n * 10, 32, 4, 4).astype(np.uint32); words = lambda x: (x << np.arange(4, dtype=np.uint32) * 8).sum(-1, dtype=np.uint32)
    low = np.stack([words(it[:, :, k] & 63 | (it[:, :, 3] >> 2 * k & 3) << 6) for k in range(3)], 1); places = np.arange(4)[:, None] + 4 * np.arange(4)
    wrong = ((it >> 7 & 1 ^ it >> 6 & 1) << places).sum((-1, -2)).astype(np.uint16); count = (wrong != 0).sum(1)
    tiles = np.zeros(n * 10, TILE); tiles['mask'] = ((wrong != 0).astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(1, dtype=np.uint32); tiles['offset'] = np.cumsum(count) - count
    return dict(tiles=tiles, low=low, seventh=((it >> 6 & 1) << places).sum((-1, -2)).astype(np.uint16), patches=wrong[wrong != 0])


@test('unpack_head')
def _(rng, n=3):
    b = packed7(matrix(rng, n)) | dict(raw=junk(rng, (n, 5120), np.uint8)); view = Struct('QQQQiiiiQ', 'tiles', 'low', 'seventh', 'patches', n, 5120, 7, 0, None)
    return b, Call('unpack_head7_kernel<0>', 4, 256, [view, 'raw']), Call('unpack_head', 4, 256, [Slice('tiles', n * 10), Slice('low'), Slice('seventh'), Slice('patches'), Slice('raw', n * 320)])


# ---------------------------------------------------------------- scores.rs
def flag(x): return str(x).lower()
def given(b, *names): return [k if k in b else None for k in names]


def head(rng, drafts, wide, int8, vocabulary, first, depths, rows=70, adapted=False, scaled=False, whole=False):
    """The logits and the Markov head's two matrices, with a head for the whole vocabulary or for this rank's part."""
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), previous=rng.integers(0, rows, drafts).astype(np.int32), embedding=bf16(rng, (rows, wide), -5, -1), head=bf16(rng, (vocabulary + first * whole - 45 * (not int8), wide), -5, -1))
    if drafts > 2: b['previous'][1:3] = -1, rows
    b['logits'][:, 5] = np.nan; b['logits'][:, 77] = np.inf; b['logits'][-1, 20:300] = 7.5
    if int8: b |= dict(int8=np.clip(np.rint(rng.normal(0, 22, (vocabulary, wide))), -128, 127).astype(np.int8), int8_scales=np.abs(floats(rng, vocabulary, -9, -5, 0)))
    if adapted: b |= dict(u=bf16(rng, (vocabulary, 16), -4, 0), h=floats(rng, (drafts, 16), -4, 0), by=np.where(np.arange(drafts) % 3 == 1, 0, floats(rng, drafts, -1, 1)).astype(np.float32))
    if scaled: b |= dict(base_scales=floats(rng, drafts, -1, 1, 0), scales=floats(rng, drafts, -1, 1, 0))
    return b


HEADS = [(1, 32, 32, 256), (2, 32, 32, 256), (4, 32, 32, 256), (8, 24, 32, 256), (16, 16, 16, 256), (1, 32, 32, 512), (4, 24, 32, 512), (8, 16, 32, 512)]
for rows, warps, tile, wide in HEADS:
    for int8 in (True, False):
        name = f'best{rows}{"_wide" * (wide == 512)}{"_int8" * int8}'
        @test(name, flips=16, named=TANH, cases=[
            dict(count=12), dict(count=12, clean=8, race=4, adapted=True, scaled=True, mixed=True), dict(count=4, clean=4, race=4, parts=1, fewer=True, base_scale=0.7, whole=True),
            dict(count=2, parts=1, bare=True, mixed=True), dict(count=1, clean=4, race=4, parts=1, tiny=True),
            # With one part each kernel goes through its tiles more than once.
            dict(count=12, parts=1), dict(count=12, clean=8, race=4, parts=1), dict(count=2, parts=1), dict(count=1), dict(count=1, clean=4, race=4, parts=1)])
        def _(rng, count, clean=None, race=0, name=name, rows=rows, warps=warps, tile=tile, wide=wide, int8=int8, parts=2, fewer=False, mixed=False, bare=False, tiny=False, base_scale=1.0, whole=False, vocabulary=1501, depths=3, depth=1, scaled=False, **how):
            drafts = rows + 2 * (rows > 4) - (fewer and rows > 2); first = 500 if whole else 64640; clean = clean or count
            b = head(rng, drafts, wide, int8, vocabulary, first, depths, scaled=scaled, whole=whole, **how) | dict(temperatures=rng.choice([0.7, 1.3, 0.05, 0, np.inf], drafts).astype(np.float32), out=junk(rng, (drafts, parts, 28), np.uint32))
            b |= dict(seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64)); b['temperatures'][0] = 1e-42 if tiny else 0.9
            if tiny: b['logits'][:, 100:1400:3] = 0; b['previous'][:] = -1
            if mixed: b |= dict(mixed=junk(rng, (drafts * depths, vocabulary), np.float32))
            if bare: del b['temperatures'], b['seeds'], b['positions']
            stride, base = (0, 1) if rows == 2 else (2, 0) if scaled else (-1, -1); real = (0, 1) if rows == 2 else (2, 0) if scaled else (depths, depth); grid = (parts, -(-drafts // rows)); scale = 1.3 if scaled else 1.0
            names = ['logits', 'previous', 'embedding', 'head', 'int8', 'int8_scales', 'temperatures', 'seeds', 'positions', 'base_scales', 'scales', 'u', 'h', 'by']
            views = {k: Slice(k) if k in b else Slice('logits', 0) for k in names}
            if whole: views['head'] = Slice('head', (len(b['head']) - first) * wide // 8, first * wide * 2)
            return b, Call(f'dspark_markov_asym_p17f_part_kernel<{rows}, {warps}, {tile}, {wide}, {count}, {flag(int8)}, {clean}, {race}, true>', grid, warps * 32, [
                'logits', 'previous', 'embedding', len(b['embedding']), 'head', len(b['head']), *given(b, 'temperatures'), 'out', *given(b, 'mixed'), drafts, depths, depth, vocabulary, first, wide, parts, base_scale, scale, stride, base,
                *given(b, 'base_scales', 'u', 'h', 'by', 'int8', 'int8_scales', 'scales', 'seeds', 'positions')]), \
                Call(name, grid, warps * 32, [*views.values(), Slice('out', drafts * parts), Slice('mixed', b['mixed'].size) if mixed else Slice('logits', 0),
                                              base_scale, scale, drafts, depths, depth, *real, vocabulary, first, parts, count, clean, race])


# ---------------------------------------------------------------- picks.rs
FOUND = np.dtype([('values', '<f4', 12), ('tokens', '<i4', 12), ('log', '<f4'), ('most', '<f4'), ('sum', '<f4'), ('by', '<f4')])


def found(rng, shape, counts, by, first=0):
    """Lists of the best tokens of parts of the vocabulary, sorted, with what the rest weighs."""
    it = np.zeros(shape, FOUND).reshape(-1); by = np.broadcast_to(by, shape).reshape(-1); counts = np.broadcast_to(counts, shape).reshape(-1)
    for i, one in enumerate(it):
        n = counts[i]; one['values'] = -np.inf; one['tokens'] = -1; values = np.sort(rng.normal(4, 3, n).astype(np.float32))[::-1]; values[:2] = values[:1] if n and i % 3 == 0 else values[:2]
        one['values'][:n] = values; one['tokens'][:n] = np.sort(rng.choice(2000, n, replace=False)) + 2000 * i + first
        most, total = ((values[-1] if n else 2) - 0.3) * by[i], rng.uniform(1, 40)
        one['most'], one['sum'], one['by'], one['log'] = (most, total, by[i], most + np.log(total)) if i % 5 != 4 else (-np.inf, 0, by[i], -np.inf)
    return it.reshape(shape)


for name, most, cases in (('join_12', 12, [dict(count=12), dict(count=12, clean=8, race=4, parts=48), dict(count=12, clean=8, race=4, cold=True), dict(count=12, parts=48)]),
                          ('join_8', 8, [dict(count=4, clean=4, race=4), dict(count=2, clean=4, race=4, parts=64), dict(count=1, clean=4, race=4), dict(count=1, clean=4, race=4, tiny=True), dict(count=4, clean=4, race=4, parts=64), dict(count=1, clean=4, race=4, parts=64)]),
                          ('join_4', 4, [dict(count=4), dict(count=2, parts=64), dict(count=1, parts=48)])):
    @test(name, cases=cases)
    def _(rng, count, name=name, most=most, clean=None, race=0, parts=19, cold=False, tiny=False, drafts=3, first=2, step=2):
        clean = clean or count; temperatures = np.array([0.7, 0 if cold else 1.3, 1e-42 if tiny else np.inf if cold else 0.4], np.float32); by = np.where(np.isfinite(temperatures) & (temperatures > 0), 1 / np.where(temperatures == 0, 1, temperatures), 1).astype(np.float32)
        b = dict(found=found(rng, (drafts, parts), rng.integers(0, max(count, clean + race) + 1, (drafts, parts)), by[:, None]), out=junk(rng, (8, 28), np.uint32), seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), temperatures=temperatures)
        if tiny: b['found']['values'][2][b['found']['tokens'][2] >= 0] *= rng.integers(0, 2, (b['found']['tokens'][2] >= 0).sum())
        noise = ['seeds', 'positions', 'temperatures'] if race else [None] * 3
        return b, Call(f'dspark_asym_lse_final_pack_p17f_kernel<{count}, {clean}, {race}, true>', drafts, 256, ['found', 'out', drafts, parts, first, *noise, step]), \
            Call(name, drafts, 256, [Slice('found', drafts * parts), *[Slice(k) if race else Slice('found', 0) for k in ('seeds', 'positions', 'temperatures')], Slice('out', 8), drafts, parts, first, step, count, clean, race])


# ---------------------------------------------------------------- choice.rs
CHOICE = np.dtype([('token', '<i4'), ('second', '<i4'), ('sure', '<f4'), ('p', '<f4'), ('second_p', '<f4'), ('gap', '<f4'), ('switched', 'u1'), ('count', 'u1'), ('flags', '<u2'), ('score_gap', '<f4'), ('third', '<i4'), ('third_p', '<f4'), ('zeros', '<u4', 2)])
MAILBOX = np.dtype([('generation', '<u8'), ('drafts', '<i4'), ('depths', '<i4'), ('steps', '<u4'), ('space', '<u4', 11), ('tokens', '<i4', 512), ('seconds', '<i4', 512), ('thirds', '<i4', 512)])
PUBLICATION = np.dtype([('choices', '<u8'), ('steps', '<u8'), ('draft', '<u8')])
QUOTA = (12, 2, 1, 1)
WEIGHTS = 16 * 5120 + 129280 * 6 + 6 * 16 + 16 * 24 + 16 + 16


@test('choose_drafts', flips=40, named=TANH, cases=[
    # The network, with every list in order, and with one token twice, few tokens or none.
    dict(heat=0.8, sees='publication'), dict(heat=1.0, step=6, sure=False), dict(heat=1.0, twice=True), dict(heat=0.3, counts=(1, 0, 1, 0)), dict(heat=0.7, counts=(0, 0, 0, 0), sees='mailbox', drafts=1),
    # Greedy, and one rank.
    dict(heat=0, sees='mailbox', drafts=1), dict(heat=0, counts=(1, 1, 0, 0), previous=False), dict(heat=0.6, ranks=1, counts=(12,)), dict(heat=0, ranks=1, counts=(2,), bare=True), dict(heat=0.6, ranks=1, counts=(12,), shares=False),
    # More tokens than sixteen, without a race and with one.
    dict(heat=0.8, counts=(12, 12, 9, 12)), dict(heat=0.8, counts=(12, 12, 12, 12), ties=True), dict(heat=0.8, counts=(12, 12, 12, 12), race=True), dict(heat=0.8, counts=(12, 9, 0, 12), race=True, twice=True), dict(heat=1e-42, counts=(12, 12, 12, 12), race=True, flat=True),
    dict(heat=0.8, counts=(5, 4, 3, 1), race=True), dict(heat=0.8, counts=(12, 12), ranks=2), dict(heat=1.3, counts=(12, 5, 12), ranks=3, race=True),
    # The rule, for all tokens and for the second one.
    dict(heat=0.9, learned=False), dict(heat=1.2, learned=False, limit=0.95, spread=0.0), dict(heat=0.9, two=True, apart=5, drafts=2, sees='publication'), dict(heat=8.0, two=True, limit=0.95), dict(heat=1.0, learned=False, counts=(12, 12, 12, 12), left=30),
    # Rules that let many tokens win, some of which are too far below the best one.
    dict(heat=1.4, learned=False, drafts=8, rules=(0.2, 0, 9, 0.1, 0, 0.8)), dict(heat=1.4, learned=False, drafts=8, limit=0.95, rules=(0.1, 0, 0.8, 0.2, 0, 9)), dict(heat=1.4, two=True, drafts=8, rules=(0.2, 0, 9, 0.1, 0, 0.3)),
    # The adapter.
    dict(heat=1.0, adapter=True), dict(heat=1.0, adapter=True, counts=(3, 1, 0, 1), step=5, apart=7, drafts=2, sees='publication'), dict(heat=0.9, adapter=True),
    dict(heat=1.0, adapter=True, race=True, counts=(12, 12, 12, 12)), dict(heat=1.0, adapter=True, ranks=1, counts=(12,)), dict(heat=1.0, adapter=True, learned=False, counts=(12, 12, 9, 12)), dict(heat=1.0, adapter=True, two=True), dict(heat=1.0, adapter=True, race=True, twice=True),
    dict(heat=0, adapter=True), dict(heat=0.9, adapter=True, learned=False), dict(heat=0.9, adapter=True, two=True), dict(heat=1e-42, adapter=True, race=True, flat=True, counts=(12, 12, 12, 12)), dict(heat=0.9, adapter=True, ranks=2, race=True, counts=(12, 12)),
    # Tokens that are all about as likely, and a temperature whose inverse isn't exact, for the rounding of the sums.
    dict(heat=8.0, drafts=8, left=-30), dict(heat=8.0, adapter=True, drafts=8, left=-30), dict(heat=0.9, adapter=True, race=True, counts=(12, 12, 12, 12)), dict(heat=0.9, adapter=True, ranks=3, race=True, counts=(12, 5, 12)),
    dict(heat=0.9, adapter=True, race=True, twice=True, counts=(12, 9, 0, 12)), dict(heat=0.9, adapter=True, counts=(12, 12, 9, 12)), dict(heat=0.9, adapter=True, counts=(12, 12, 12, 12), ties=True)])
def _(rng, heat, ranks=4, counts=QUOTA, drafts=3, step=1, sees=None, sure=True, twice=False, flat=False, ties=False, left=0, bare=False, race=False, shares=True, learned=True, two=False, limit=1.0, spread=0.85, apart=-1, adapter=False, previous=True, stride=7, first=2, rules=(1.5, 0.2, 1.3, 1.1, 0.05, 3.5)):
    heats = np.full(drafts, heat, np.float32); heats[-1:] = heat if drafts < 3 or adapter else heat * 1.1; by = np.where(heats > 0, 1 / np.where(heats > 0, heats, 1), 1).astype(np.float32)
    # Close values, so that the noise can change which one is the best.
    lists = found(rng, (ranks, drafts), np.array(counts)[:, None], by); lists['tokens'] = np.where(lists['tokens'] >= 0, lists['tokens'] + 7000 * np.arange(ranks)[:, None, None], -1); lists['values'] = lists['values'] * 0.7; lists['most'] += left; lists['log'] += left
    if flat: lists['values'] = np.where(lists['tokens'] >= 0, np.round(lists['values']) * (rng.random(lists['values'].shape) < 0.4), lists['values'])
    if ties: lists['values'] = np.where(lists['tokens'] >= 0, np.round(lists['values']) + np.float32(0.3), lists['values'])
    if twice: lists['tokens'][1, :, 0] = lists['tokens'][0, :, 3]
    if ranks > 1: lists['by'][1, 0] = 1.0
    b = dict(lists=lists, seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), heats=heats, limits=np.full(drafts, limit, np.float32), sure=rng.random(drafts).astype(np.float32), choices=junk(rng, 12, CHOICE), previous=junk(rng, drafts, np.int32),
             mailbox=junk(rng, 1, MAILBOX), publication=np.zeros(1, PUBLICATION), proposals=junk(rng, 8, CHOICE), steps=junk(rng, 1, np.uint64)); b['publication']['draft'] = 77
    if adapter: b |= dict(weights=bf16(rng, WEIGHTS, -5, 0), context=rng.uniform(-1, 1, (drafts * stride, 16)).astype(np.float32)); lists['tokens'][0, :, 11] = np.where(lists['tokens'][0, :, 11] >= 0, 129280, -1)
    there = dict(seeds=not bare, positions=not bare, heats=not bare, limits=not bare, sure=sure, choices=True, previous=previous, mailbox=sees == 'mailbox', publication=sees == 'publication', weights=adapter, context=adapter); there = {k: k if v else None for k, v in there.items()}
    config = Struct('dddddddBBBBB3xQ', *rules, spread, shares, learned, race, two, 0, 0)
    of = {k: Slice(k, b[k].size) if there[k] else Slice('lists', 0) for k in there}; order = ['seeds', 'positions', 'heats', 'limits', 'sure']
    return b, Call(f'dspark_reduce_asym_top16_lse_pack_p17f_kernel<{str(adapter).lower()}, true>', drafts, 32, ['lists', ranks, *[there[k] for k in order], config, step, there['choices'], there['previous'], drafts, first, there['mailbox'], there['weights'], there['context'], stride, there['publication'], apart]), \
        Call('choose_drafts', drafts, 32, [Slice('lists', lists.size), *[of[k] for k in (*order, 'choices', 'previous', 'mailbox', 'publication', 'weights', 'context')], *rules, spread, shares, learned, race, two, ranks, drafts, step, first, stride, apart]), \
        (), dict(publication={0: ('proposals', 0), 8: ('steps', 0)})


# ---------------------------------------------------------------- eagle.rs
def f16(rng, shape, low=-8, high=3): return floats(rng, shape, low, high).astype(np.float16).view(np.uint16)


def e2m1(rng, rows, width, *names):
    """e2m1 codes and their scales, some of which are the least or none."""
    b = {}
    for n in names: b[n] = raw(rng, (rows, width // 2)); b[n + '_scales'] = np.where(rng.random((rows, width // 32)) < 0.02, rng.choice([0, 255], (rows, width // 32)), scales(rng, (rows, width // 32), 120, 131)).astype(np.uint8)
    return b, [x for n in names for x in (n, n + '_scales')]


def shape(rows, drafts, most, per=4): return (-(-rows // per), -(-drafts // most))
def cases(most, *extra): return [dict(drafts=n, **more) for n, more in zip({1: (1, 1), 8: (5, 8), 16: (9, 21)}[most], extra)]


def shrink(name, most):
    @test(name, cases=cases(most, dict(), dict(width=80)))
    def _(rng, drafts, width=1040, rows=11, slots=24):
        b = dict(states=bf16(rng, (slots, width)), slots=rng.permutation(slots)[:drafts].astype(np.int32), weights=raw(rng, (rows, width), np.int8), scales=f16(rng, rows, -12, -8), out=junk(rng, (drafts, rows), np.float32)); grid = shape(rows, drafts, most)
        return b, Call(f'rt_eag3_tap_down_silu_kernel<{most}>', grid, 128, ['states', 'slots', 'weights', 'scales', 'out', drafts, rows, width]), Call(name, grid, 128, [*slices('states', 'slots', 'weights', 'scales'), *outs(b, 'out'), width // 16])
for n in (1, 8, 16): shrink(f'shrink_{n}', n)


def multiply(name, most):
    @test(name, cases=[*cases(most, dict(), dict(add=True)), *cases(most, dict(width=13, add=True), dict(width=45)), *cases(most, dict(width=2100, rows=6), dict(width=2100, rows=6, add=True))])
    def _(rng, drafts, width=360, rows=14, add=False):
        b = dict(vectors=floats(rng, (drafts, width)), weights=f16(rng, (rows, width)), out=floats(rng, (drafts, rows))); grid = shape(rows, drafts, most)
        return b, Call(f'rt_eag3_fp16_gemv_kernel<{str(add).lower()}, {most}>', grid, 128, ['vectors', 'weights', 'out', drafts, rows, width]), Call(name, grid, 128, [*slices('vectors', 'weights'), *outs(b, 'out'), drafts, rows, width, add])
for n in (1, 8, 16): multiply(f'multiply_{n}', n)


def project(name, most, cpp, per=4):
    @test(name, cases=cases(most, dict(), dict(width=1120, key_width=24)))
    def _(rng, drafts, width=96, key_width=40):
        q, qs = e2m1(rng, width, width, 'q'); kv, kvs = e2m1(rng, key_width, width, 'k', 'v')
        b = dict(vectors=floats(rng, (drafts, width)), **q, **kv, queries=junk(rng, (drafts, width), np.float32), keys=junk(rng, (drafts, key_width), np.float32), values=junk(rng, (drafts, key_width), np.float32)); grid = shape(width + 2 * key_width, drafts, most, per); o = ['queries', 'keys', 'values']
        return b, Call(cpp, grid, 128, ['vectors', *qs, *kvs, *o, drafts, width, key_width]), Call(name, grid, 128, [*slices('vectors', *qs, *kvs), *outs(b, *o), drafts, width, key_width])
for n in (1, 8): project(f'project_{n}', n, f'rt_eag3_mxfp4_qkv_kernel<{n}>')
project('project_qkv_16', 16, 'rt_eag3_mxfp4_tc_qkv_kernel', 32)


@test('add_token', cases=[dict(), dict(folded=True), dict(rank=256, width=96), dict(width=2080, rank=32), dict(width=2080, rank=256, folded=True)])
def _(rng, folded=False, rank=96, width=64, words=50):
    tokens = i32(3, -1, words, words - 1, 0); n = tokens.size; w, ws = e2m1(rng, words, rank, 'codes')
    b = dict(tokens=tokens, **w, folded=f16(rng, (words, rank)), weights=f16(rng, (width, rank)), states=floats(rng, (n, width)), out=junk(rng, (n, width), np.float32)); grid = shape(width, n, 1)
    return b, Call('rt_eag3_embed_add_state_kernel', grid, 128, ['tokens', *ws, 'folded' if folded else None, 'weights', 'states', 'out', n, words, width, rank]), Call('add_token', grid, 128, [*slices('tokens', *ws), some('folded', folded), *slices('weights', 'states'), *outs(b, 'out'), words, width, rank])


@test('norm', cases=[dict(), dict(width=96), dict(width=4640)])
def _(rng, width=1120, n=4):
    b = dict(rows=floats(rng, (n, width)), weights=f16(rng, width), out=junk(rng, (n, width), np.float32)); b['rows'][1] *= 1e-4; b['rows'][2] = 0
    return b, Call('rt_eag3_rmsnorm_f32_kernel', n, 256, ['rows', 'weights', 'out', n, width, 1e-6]), Call('norm', n, 256, [*slices('rows', 'weights'), *outs(b, 'out'), n, 1e-6])


def multiply_codes(name, most, cpp, per=4):
    @test(name, cases=cases(most, dict(), dict(other=True, width=1120)))
    def _(rng, drafts, other=False, rows=96, width=160):
        w, ws = e2m1(rng, rows, width, 'codes'); b = dict(vectors=floats(rng, (drafts, width)), **w, start=floats(rng, (drafts, rows)), out=floats(rng, (drafts, rows))); grid = shape(rows, drafts, most, per)
        return b, Call(cpp, grid, 128, ['vectors', *ws, 'start' if other else None, 'out', drafts, rows, width]), Call(name, grid, 128, [*slices('vectors', *ws), some('start', other), *outs(b, 'out'), drafts, rows, width])
multiply_codes('multiply_codes', 1, 'rt_eag3_mxfp4_gemv_kernel<true, 1>')
multiply_codes('multiply_codes_16', 16, 'rt_eag3_mxfp4_tc_gemm_kernel<true>', 32)


def gate(name, most, cpp, per=4):
    @test(name, cases=cases(most, dict(), dict(width=1120, rows=32)))
    def _(rng, drafts, rows=96, width=160):
        w, ws = e2m1(rng, rows, width, 'gates', 'codes'); b = dict(vectors=floats(rng, (drafts, width), -10, -1), **w, out=junk(rng, (drafts, rows), np.float32)); grid = shape(rows, drafts, most, per)
        return b, Call(cpp, grid, 128, ['vectors', *ws, 'out', drafts, rows, width]), Call(name, grid, 128, [*slices('vectors', *ws), *outs(b, 'out'), drafts, rows, width])
gate('gate', 1, 'rt_eag3_mxfp4_swiglu_kernel<1>')
gate('gate_16', 16, 'rt_eag3_mxfp4_tc_swiglu_kernel', 32)


@test('attend_to_steps', cases=[dict(step=4), dict(step=0, chosen=0), dict(step=6, head=48, key_heads=4)])
def _(rng, step, chosen=1, head=64, heads=4, key_heads=2, passes=2, most=8, drafts=3):
    wide, narrow = (drafts, heads * head), (drafts, key_heads * head); kept = (drafts, passes, most, key_heads * head)
    b = dict(queries=floats(rng, wide, -4, 1), keys=floats(rng, narrow, -4, 1), values=floats(rng, narrow, -4, 1), kept_keys=floats(rng, kept, -4, 1), kept_values=floats(rng, kept, -4, 1), out=junk(rng, wide, np.float32)); o = ['kept_keys', 'kept_values', 'out']
    return b, Call('rt_eag3_rope_kv_gqa_attn_kernel', (heads, drafts), 32, ['queries', 'keys', 'values', *o, drafts, heads, key_heads, head, passes, chosen, most, step]), Call('attend_to_steps', (heads, drafts), 32, [*slices('queries', 'keys', 'values'), *outs(b, *o), drafts, heads, key_heads, head // 2, passes, chosen, most, step])


def best_token(name, most, cpp):
    @test(name, cases=[*cases(most, dict(), dict(coupling=0.6)), dict(drafts=most, coupling=0.6, warm=True), dict(drafts=most + 1), *cases(most, dict(coupling=0.0), dict(rank=128 if most == 16 else 256, words=300))])
    def _(rng, drafts, rank=96, words=1000, parts=3, coupling=1.0, step=2, warm=False):
        # If `warm`, all drafts have a race among numbers.
        w, ws = e2m1(rng, words, rank, 'codes'); heats = np.where((np.arange(drafts) % 4 == 3) & (not warm), rng.choice([0, np.nan, -1], drafts), 0.7 + 0.1 * np.arange(drafts)).astype(np.float32); heats[0] = 0.8 if warm else rng.choice([0.8, 0])
        b = dict(vectors=floats(rng, (drafts, rank), -7, -2), **w, bias=f16(rng, words), seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), heats=heats, scores=junk(rng, (drafts, parts), np.float64), ids=junk(rng, (drafts, parts), np.int32))
        b['bias'][::97] = 0x7E00; grid = (parts, -(-drafts // most)); g = ['seeds', 'positions', 'heats']
        if drafts > 2 and not warm: b['vectors'][2] = np.nan; b['vectors'][1] = 0; b['bias'][5:400] = b['bias'][5]
        return b, Call(cpp, grid, 128, ['vectors', *ws, 'bias', *g, coupling, step, 'scores', 'ids', drafts, words, rank], 128 * (rank // 2 + rank // 32)), Call(name, grid, 128, [*slices('vectors', *ws, 'bias', *g), *outs(b, 'scores', 'ids'), coupling, step, drafts, rank, parts])
for n in (1, 8): best_token(f'best_token_{n}', n, f'rt_eag3_vocab_head_part_kernel<{n}, 256>')
best_token('best_token_16', 16, 'rt_eag3_vocab_head_part_tc_kernel')


@test('best_of_draft_parts', cases=[dict(parts=192), dict(parts=96), dict(parts=300)])
def _(rng, parts, n=5, depth=6, step=4):
    b = dict(scores=np.round(rng.normal(0, 3, (n, parts))), ids=rng.integers(0, 129280, (n, parts)).astype(np.int32), tokens=junk(rng, n, np.int32), drafts=junk(rng, (n, depth), np.int32)); b['scores'][1] = -1e300; b['scores'][2, 7:] = -1e300
    return b, Call('rt_eag3_vocab_head_final_kernel', n, 256, ['scores', 'ids', 'tokens', 'drafts', n, depth, step, parts]), Call('best_of_draft_parts', n, 256, [*slices('scores', 'ids'), *outs(b, 'tokens', 'drafts'), depth, step, parts])


@test('confidence_of_step', cases=[dict(), dict(width=96), dict(width=4640)])
def _(rng, width=1120, n=6, depth=5, step=2):
    b = dict(rows=floats(rng, (n, width), -9, -1), weights=f16(rng, (3, width), -6, -2), out=junk(rng, (n, depth), np.float32)); b['rows'][1, 5] = np.nan; b['rows'][2] *= 30
    return b, Call('rt_eag3_confidence_step_kernel', n, 256, ['rows', 'weights', 'out', n, depth, step, width]), Call('confidence_of_step', n, 256, [*slices('rows', 'weights'), *outs(b, 'out'), n, depth, step, width])


if __name__ == '__main__': main('draft_body')
