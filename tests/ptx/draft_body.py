"""The drafter's body, kernels/draft_body."""
from inputs import *
from ptx import At, Call, Slice, main, test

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


# ---------------------------------------------------------------- keys.rs
TURNS = np.float32(1 / 10000 ** (np.arange(0, 64, 2) / 64))


def dense(rng, shape, kind, low=-2, high=2): return dict(wide=floats(rng, shape, low, high), narrow=bf16(rng, shape, low, high)), 'wide' if kind == 'F32' else 'narrow', [some('wide', kind == 'F32'), some('narrow', kind != 'F32')]
def places(rng, n): return np.concatenate([i32(0, 127, 128, 105700, 999_999), rng.integers(0, 300_000, n)]).astype(np.int32)[:n]


KINDS = [dict(kind='F32'), dict(kind='BF16')]


def keys(rng, kind, n=7):
    norm, name, both = dense(rng, 512, kind)
    it = bf16(rng, (n, 512), -9, 3); it[n - 1] = 0; it[n - 2] = bf16(rng, 512, -100, 60)
    return dict(keys=it, **norm, positions=places(rng, n), turns=TURNS, slots=(rng.permutation(n) - 1).astype(np.int32), windows=junk(rng, (n, 128, 512), np.uint16)), name, both


@test('finish_keys', cases=KINDS)
def _(rng, kind, n=7):
    b, name, both = keys(rng, kind)
    return b, Call('rt_dspark_kv_norm_rope_qdq_scatter_kernel', n, 256, ['keys', name, DTYPE[kind], 'positions', 'turns', None, None, n, EPS]), Call('finish_keys', n, 256, [Slice('keys'), *both, Slice('positions'), Slice('turns'), EPS])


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


@test('add_adapter', cases=[dict(rank=16), dict(rank=32)])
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


@test('raise_suggested', cases=[dict(step=0), dict(step=1), dict(step=2, scales=False), dict(step=2, scales=False, scale=0.0), dict(step=1, tokens=False)])
def _(rng, step, scales=True, scale=1.3, tokens=True, n=40, depths=3, words=90, first=30):
    last = rng.integers(-1, 9, n).astype(np.int32); p, looks, counts = priors(rng, n, last if step and tokens else np.full(n, -1, np.int32), 140)
    b = dict(priors=p, looks=looks, counts=counts, tokens=last, logits=floats(rng, (n * depths, words)), scales=floats(rng, n, -15, 2)); b['logits'][rng.random(b['logits'].shape) < 0.05] = -np.inf; b['scales'][:2] = np.inf, np.nan
    return b, Call('rt_p25b_sam_soft_prior_apply_kernel', 1, n, ['priors', 'looks', 'counts', 'tokens' if tokens else None, 'logits', 'scales' if scales else None, scale, n, depths, step, words, first]), \
        Call('raise_suggested', 1, 256, [*outs(b, 'priors', 'looks', 'counts'), some('tokens', tokens), *outs(b, 'logits'), some('scales', scales), scale, depths, step, words, first])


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
        Call(f'attend_{per}', grid, block, [*slices(*first), some('wide', f), some('narrow', not f), Slice('out', n * rows * heads * 64), 11.3, length, heads, first_head, rows])


@test('spread_queries')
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


MARKOV = [dict(kinds='FF'), dict(kinds='BB'), dict(kinds='BF', first=0), dict(kinds='BB', scales=(1, 1)), dict(kinds='FB', first=3)]


def markov(rng, by, kinds, first=77, scales=(0.8, 1.3), n=6, depths=3, step=1, words=70, known=40, width=256):
    e, h = (('wide' if k == 'F' else 'narrow') for k in kinds); rows = words if first == 3 else words + first - 9; at = 0 if first == 3 else first
    b = dict(logits=floats(rng, (n * depths, words)), tokens=i32(0, -1, 39, 40, 5, 6), wide_e=floats(rng, (known, width), -6, 0), narrow_e=bf16(rng, (known, width), -6, 0), wide_h=floats(rng, (rows, width), -6, 0), narrow_h=bf16(rng, (rows, width), -6, 0),
             scales=np.array(scales, np.float32))
    t = lambda n, k: [some(f'{x}_{n}', x == k) for x in ('wide', 'narrow')]
    return b, Call('rt_dspark_markov_add_devscale_kernel' if by else 'rt_dspark_markov_add_kernel', (18, n), (32, 4), ['logits', 'tokens', f'{e}_e', int(e != 'wide'), known, f'{h}_h', int(h != 'wide'), rows, n, depths, step, words, first, width,
                *(['scales'] if by else scales)]), Call('add_markov_by' if by else 'add_markov', (18, n), (32, 4), [*outs(b, 'logits'), Slice('tokens'), *t('e', e), *t('h', h), depths, step, words, at, width, *([Slice('scales', 1)] if by else scales)])


@test('add_markov', cases=MARKOV)
def _(rng, scales=(0.8, 1.3), **how): return markov(rng, False, scales=tuple(map(float, scales)), **how)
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


if __name__ == '__main__': main('draft_body')
