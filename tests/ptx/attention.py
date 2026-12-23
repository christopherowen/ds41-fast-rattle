"""Attention, its index and its caches, kernels/attention."""
from inputs import *
from ptx import At, Call, Slice, main, test

DTYPE = dict(F32=0, BF16=1)
DIM = 512


def speeds(): return (10000.0 ** -(np.arange(32) / 32)).astype(np.float32)


def weights(rng, name, n, wide):
    """A norm's weights in one of the two types, and how C++ and Rust name them."""
    b = {name: floats(rng, n, -2, 2) if wide else bf16(rng, n, -2, 2)}; b[f'no_{name}'] = np.zeros(4, np.uint16 if wide else np.float32)
    return b, [name, DTYPE['F32' if wide else 'BF16']], [Slice(name if wide else f'no_{name}', None if wide else 0), Slice(f'no_{name}' if wide else name, 0 if wide else None)]


# ---------------------------------------------------------------- norms.rs
def norm_to_fp8(keep):
    def make(rng, wide, n=3, d=1280):
        w, cpp, rust = weights(rng, 'weight', d, wide); b = dict(x=bf16(rng, (n, d), -12, 3), codes=junk(rng, (n, d), np.uint8), scales=junk(rng, (n, d // 32), np.uint8), **w); b['x'][1, :64] = 0
        return b, Call(f'rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<{"true" if keep else "false"}>', n + 1, 256, ['x', *cpp, 'codes', 'scales', n, d, 1e-6]), Call('norm_and_fp8' if keep else 'norm_to_fp8', n + 1, 256, [Slice('x'), *rust, Slice('codes'), Slice('scales'), n, 1e-6])
    return make


test('norm_and_fp8', cases=[dict(wide=True), dict(wide=False)])(norm_to_fp8(True))
test('norm_to_fp8', cases=[dict(wide=True), dict(wide=False)])(norm_to_fp8(False))


def places(rng, n): return np.array([0, 1, 77, 5000, 204800, 1048575, 131072, 33], np.int32)[:n]


@test('norm_window', cases=[dict(wide=True), dict(wide=False)])
def _(rng, wide, n=6):
    w, cpp, rust = weights(rng, 'weight', DIM, wide); b = dict(x=bf16(rng, (n, DIM), -12, 3), at=places(rng, n), speeds=speeds(), **w); b['x'][1, :64] = 0
    return b, Call('rt_kv_win_norm_rope_fp8qdq_kernel', n + 1, 256, ['x', *cpp, 'at', 'speeds', n, 1e-6]), Call('norm_window', n + 1, 256, [Slice('x'), *rust, Slice('at'), Slice('speeds'), n, 1e-6])


@test('norm_rows', cases=[dict(d=512, told='all'), dict(d=512, told='pairs'), dict(d=512, told='slot'), dict(d=5120, told=None), dict(d=512, told=None, wide=True)])
def _(rng, d, told, wide=False, n=5):
    w, cpp, rust = weights(rng, 'weight', d, wide)
    b = dict(x=bf16(rng, (n, d), -12, 3), faults=junk(rng, 64, np.uint32), first=np.full(64, 2**31, np.uint32), slots=i32(3, 60, 3, 9, 64), pairs=i32(0, 1, 2, 3, 5), at=i32(8, 9, 10, -1, 12), mark=i32(77), **w)
    if told: b['x'][1, 7] = 0x7F80; b['x'][2, 511] = 0x7FC0; b['x'][3, 100] = 0xFF80; b['x'][4, 0] = 0x7F81
    on = lambda *k: told in k
    maybe = lambda yes, name: (name if yes else None, Slice(name, None if yes else 0))
    f, s, p, l, q, m = [maybe(*it) for it in ((told, 'faults'), (on('all', 'pairs'), 'slots'), (on('pairs'), 'pairs'), (told, 'first'), (on('all', 'pairs'), 'at'), (on('all'), 'mark'))]
    return b, Call('rt_rmsnorm_bf16_inplace_kernel', n + 1, 256, ['x', *cpp, n, d, 1e-6, f[0], s[0], 11, p[0], 5, l[0], q[0], m[0]]), \
        Call('norm_rows', n + 1, 256, [Slice('x'), *rust, n, d, 1e-6, f[1], s[1], 11, p[1], 5, l[1], q[1], m[1]])


@test('scale_and_fp8')
def _(rng, n=3, d=HIDDEN):
    b = dict(x=bf16(rng, (n, d), -12, 3), by=np.abs(floats(rng, n, -2, 3, 0)), weight=bf16(rng, d, -2, 2), codes=junk(rng, (n, d), np.uint8), scales=junk(rng, (n, d // 32), np.uint8)); b['x'][1, :64] = 0
    return b, Call('rt_rmsnorm_scale_and_quant_fp8_kernel', n * 10 + 1, 128, ['x', 'by', 'weight', 'codes', 'scales', n, d]), Call('scale_and_fp8', n * 10 + 1, 128, [Slice(k) for k in ('x', 'by', 'weight', 'codes', 'scales')])


def rotate(per):
    def make(rng, heads, d, back, n=6):
        b = dict(x=bf16(rng, (n, heads, d)), at=places(rng, n), speeds=speeds()); grid = (heads // per, n + 1)
        return b, Call('rt_rope_tail64_bf16_kernel', grid, (32, per), ['x', 'at', 'speeds', n, heads, d, back]), Call(f'rotate_{"8_heads" if per == 8 else "head"}', grid, (32, per), [Slice('x'), Slice('at'), Slice('speeds'), n, heads, d, int(back)])
    return make


test('rotate_8_heads', cases=[dict(heads=16, d=512, back=False)])(rotate(8))
test('rotate_head', cases=[dict(heads=16, d=512, back=True), dict(heads=32, d=128, back=False)])(rotate(1))

# ---------------------------------------------------------------- caches.rs
@test('add_engram', cases=[dict(four=False), dict(four=True)])
def _(rng, four, n=3):
    weight = lambda: bf16(rng, (4 if four else 1, HIDDEN), -3, 1)
    b = dict(streams=bf16(rng, (n, 4, HIDDEN)), engram=bf16(rng, (3, 5, HIDDEN)), query=weight(), key=weight(), sources=i32(2, 0, 1), images=np.array([0, 1, 0], np.uint8))
    b['streams'][0, 0, :300] = bf16(rng, 300, -100, 100); b['engram'][1, 2, 9] = 1; b['query'][-1, 3] = 0x0080
    if four: b['streams'][2, 1, 4] = 0x7F80
    return b, Call('rt_engram_gate_add_prefill_kernel', (4, n), 256, ['streams', 'engram', 'query', four, 'key', four, n, 1e-6, 'sources' if four else None, 'images' if four else None]), \
        Call('add_engram', (4, n), 256, [Slice('streams'), Slice('engram'), Slice('query'), Slice('key'), n, 1e-6, Slice('sources', None if four else 0), Slice('images', None if four else 0)])


@test('commit_window', cases=[dict(n=5, kind='slots'), dict(n=140, kind='one'), dict(n=300, kind='mixed')], flips=12)
def _(rng, n, kind):
    slots, at = {'slots': (rng.permutation(6)[:n], rng.integers(0, 5000, n)), 'one': (np.full(n, 2), 60 + np.arange(n)), 'mixed': (np.arange(n) % 2 * 3, 1000 + np.arange(n) // 2)}[kind]
    b = dict(values=junk(rng, (n, DIM), np.uint16), slots=slots.astype(np.int32), at=at.astype(np.int32), ring=junk(rng, (6, 3, 128, DIM), np.uint16))
    return b, Call('rt_kv_win_ring_commit_kernel', (2, n), 256, ['values', 'slots', 'at', 'ring', n, 1, 3, int(kind == 'one')]), Call('commit_window', (2, n), 256, [Slice('values'), Slice('slots'), Slice('at'), Slice('ring'), n, 1, 3, int(kind == 'one')])


@test('move_rows')
def _(rng, n=700): return dict(rows=rng.integers(-1, 400, n).astype(np.int32)), Call('rt_rebase_batch_win_prev_kernel', 3, 256, ['rows', n, 120]), Call('move_rows', 3, 256, [Slice('rows'), 120])


@test('pair_tokens')
def _(rng, n=300):
    slots, at = np.repeat(np.arange(12), 25), np.concatenate([k * 7 + np.arange(25) for k in range(12)]); k = rng.permutation(n) if rng.random() < 0.5 else np.arange(n)
    b = dict(slots=slots[k].astype(np.int32), at=at[k].astype(np.int32), even=junk(rng, n, np.int32), carry=junk(rng, n, np.int32))
    return b, Call('rt_csa2_build_pairs_kernel', 2, 256, ['slots', 'at', 'even', 'carry', n]), Call('pair_tokens', 2, 256, [Slice(k) for k in ('slots', 'at', 'even', 'carry')])


def carries(rng, width, n=6):
    return dict(values=floats(rng, (n, DIM)), scores=floats(rng, (n, width), -3, 3), slots=i32(4, 4, 4, 1, 0, 2), at=i32(6, 7, 8, 11, 12, 31), carry=floats(rng, (6, 3, DIM)), carry_scores=floats(rng, (6, 3, DIM), -3, 3), carried=junk(rng, (6, 3), np.int32))


@test('pool_pairs', cases=[dict(width=512), dict(width=1)])
def _(rng, width, n=6):
    b = dict(carries(rng, width), even=i32(-1, 0, -1, -1, -1, -1), pooled=junk(rng, (n, DIM), np.uint16))
    return b, Call('rt_csa2_pool_2to1_kernel', (2, n), 256, ['values', 'scores', 'slots', 'at', 'even', 'carry', 'carry_scores', 'carried', 'pooled', n, 2, width]), \
        Call('pool_pairs', (2, n), 256, [Slice(k) for k in ('values', 'scores', 'slots', 'at', 'even', 'carry', 'carry_scores', 'carried', 'pooled')] + [n, 2, width])


@test('keep_even', cases=[dict(width=512), dict(width=1)])
def _(rng, width, n=6):
    b = dict(carries(rng, width), keep=i32(0, 0, 1, 0, 1, 0))
    return b, Call('rt_csa2_save_even_carry_kernel', (2, n), 256, ['values', 'scores', 'slots', 'at', 'keep', 'carry', 'carry_scores', 'carried', n, 1, width]), \
        Call('keep_even', (2, n), 256, [Slice(k) for k in ('values', 'scores', 'slots', 'at', 'keep', 'carry', 'carry_scores', 'carried')] + [n, 1, width])


def key_pages(rng, n):
    """Pages of index keys: e2m1 codes, and then a scale for each 32."""
    return np.concatenate([raw(rng, (n, 4096)), scales(rng, (n, 256), 120, 130)], 1)


@test('write_entries', cases=[dict(ratio=2, wide=False, both=False, keep=False), dict(ratio=1, wide=True, both=True, keep=True), dict(ratio=2, wide=False, both=True, keep=False)], flips=16)
def _(rng, ratio, wide, both, keep, n=5):
    w, cpp, rust = weights(rng, 'weight', 128, wide)
    b = dict(latent=bf16(rng, (n, DIM), -4, 3), matrix=floats(rng, (128, DIM), -8, 0) if wide else bf16(rng, (128, DIM), -8, 0), no=np.zeros(4, np.float32), slots=i32(0, 1, 1, 2, 0), at=i32(5, 129, 131, 44, 255), pages=rng.permutation(3 * 4 * 5).reshape(3, 4, 5).astype(np.int32), speeds=speeds(),
             entries_bf16=junk(rng, (60, 64, DIM), np.uint16), entries=junk(rng, (60, 64, 288), np.uint8), keys_bf16=junk(rng, (60, 64, 128), np.uint16), keys=junk(rng, (60, 4352), np.uint8), **w)
    b['latent'][1, 32:64] = 0; b['latent'][0, 5] = 0x8000; b['pages'][1, 2, 131 // ratio // 64] = -1 if both else 7
    some = lambda name: (name if both else None, Slice(name, None if both else 0))
    e, k = some('entries_bf16'), some('keys_bf16')
    return b, Call('rt_csa2_write_compressed_pool_kernel', n, 256, ['latent', 'matrix', DTYPE['F32' if wide else 'BF16'], *cpp, 'slots', 'at', 'pages', 'speeds', e[0], 'entries', k[0], n, 2, ratio, 5, 1e-6, 'keys', keep]), \
        Call('write_entries', n, 256, [Slice('latent'), Slice('matrix' if wide else 'no', None if wide else 0), Slice('no' if wide else 'matrix', 0 if wide else None), *rust, Slice('slots'), Slice('at'), Slice('pages'), Slice('speeds'), e[1], Slice('entries'), k[1], n, 2, ratio, 5, 1e-6, Slice('keys'), int(keep)])


@test('repack_keys')
def _(rng, n=9): return dict(page=i32(3, 1), keys=key_pages(rng, 5)), Call('rt_repack_index_prefix_kernel', n, 128, ['page', 'keys']), Call('repack_keys', n, 128, [Slice('page'), Slice('keys')])

# ---------------------------------------------------------------- verify.rs
SHARE = np.dtype([('most', 'f8'), ('sum', 'f8'), ('logit', 'f8'), ('found', 'i4'), ('pad', 'i4')])
CANDIDATE = np.dtype([('mass', 'f8'), ('score', 'f8'), ('token', 'i4'), ('pad', 'i4')])
PACKET = np.dtype([('candidate', CANDIDATE), ('moments', 'f8', 10), ('probability', 'f8')])
WEIGHTS = np.dtype([(k, 'f8', 8) for k in ('log_z_p', 'log_z_q', 'log_p', 'log_q')] + [(k, 'f8', 9) for k in ('weight', 'log_weight', 'uniform')] + [('depth', 'i4'), ('token_depth', 'i4')])
VERDICT = np.dtype([(k, 'i4') for k in ('accepted', 'token', 'proposed', 'needs_fallback', 'sibling_token', 'pad')] + [(k, 'f8', 9) for k in ('weight', 'log_weight', 'mass')])
SUPPORT = np.dtype([(k, 'i4') for k in ('count', 'depth', 'primary', 'siblings')] + [('sibling', 'i4', 2), ('place', 'i4', 2), ('tokens', 'i4', 32), ('chances', 'f8', (2, 32))])
FORK = np.dtype([('inside', 'f8', 32), ('outside', 'f8'), ('score', 'f8'), ('token', 'i4'), ('valid', 'i4'), ('pad', 'i4', 2)])
DECISION = np.dtype([(k, 'i4') for k in ('accepted', 'sibling', 'token', 'sibling_token', 'needs_fallback', 'path')] + [('chance', 'f8', 2), ('uniform', 'f8', 2), ('mass', 'f8', 3)])
FIRST, FOR_BONUS = 32320, 0x42564231


def records(like, n, **fields):
    it = np.zeros(n, like)
    for k, v in fields.items(): it[k] = v
    return it


def logits(rng, rows, width):
    """Logits of a target and of a draft that is close to it."""
    it = rng.gumbel(0, 3, (rows, width)); near = it + rng.normal(0, 1.5, it.shape); it[-1, 5] = -np.inf; it[0, 7] = np.nan; near[-1, 9] = -np.inf
    return it.astype(np.float32), near.astype(np.float32)


def log_z(row, by): row = row[np.isfinite(row)].astype(np.float64) * by; return np.log(np.exp(row - row.max()).sum()) + row.max()


@test('sum_part', cases=[dict(both=True, width=2560, parts=8), dict(both=False, width=2563, parts=16)], flips=16)
def _(rng, both, width, parts, n=5):
    a, b = logits(rng, 6, width); total = n * (2 if both else 1)
    it = dict(logits=a, draft=b, rows=i32(0, 5, 3, 1, 2), draft_rows=i32(4, 5, -2, 0, 1), tokens=FIRST + i32(5, 9, -3, width, width - 1), by=1 / np.array([1, 0.7, 0.3, 1.3, np.inf]), draft_by=1 / np.array([1, 0.6, 1, 0.01, 0.9]), parts=junk(rng, (total * parts, 32), np.uint8))
    if not both: it['rows'][2] = -1
    d = lambda *names: [(k, Slice(k)) if both else (None, Slice(k, 0)) for k in names]
    (dc, dr), (rc, rr), (bc, br) = d('draft', 'draft_rows', 'draft_by')
    return it, Call('rt_sharded_logsumexp_and_tok_part_kernel', (parts, total), 256, ['logits', dc, 'rows', rc, 'tokens', 'by', bc, 'parts', n, width, FIRST, parts]), \
        Call('sum_part', (parts, total), 256, [Slice('logits'), dr, Slice('rows'), rr, Slice('tokens'), Slice('by'), br, Slice('parts', total * parts), width, FIRST, parts])


def shares(rng, shape):
    n = int(np.prod(shape)); it = records(SHARE, n, most=rng.normal(20, 3, n), sum=rng.uniform(1, 30, n), logit=-np.inf); empty = rng.random(n) < 0.15; it['most'][empty] = -1e300; it['sum'][empty] = 0; return it.reshape(shape)


@test('sum_parts', cases=[dict(parts=8), dict(parts=16), dict(parts=5), dict(parts=1)])
def _(rng, parts, n=12):
    b = dict(parts=shares(rng, (n, parts)), rows=junk(rng, (n, 32), np.uint8)); b['parts']['found'][::3, 0] = 1; b['parts']['logit'][::3, 0] = 7.25
    return b, Call('rt_sharded_logsumexp_and_tok_final_kernel', n, 1, ['parts', 'rows', n, parts]), Call('sum_parts', n, 1, [Slice('parts', n * parts), Slice('rows', n), parts])


@test('draw_part', cases=[dict(kinds=False, moments=False), dict(kinds=True, moments=True), dict(kinds=True, moments=False)], flips=16)
def _(rng, kinds, moments, n=6, width=2560, parts=8):
    a, b = logits(rng, 6, width); rows, drafts, by, draft_by = i32(0, 5, 3, 1, 2, 5), i32(0, 5, 3, -1, 2, 5), 1 / np.array([1, 0.7, 0.3, 1.3, 0.02, 0.9]), 1 / np.array([1, 0.6, 1, 1, 0.8, 0.8])
    z = [np.array([log_z(x[max(r, 0)], t) for r, t in zip(k, ts)]) for x, k, ts in ((a, rows, by), (b, drafts, draft_by))]
    best = FIRST + np.nanargmax(np.where(np.isfinite(a), a, np.nan), 1).astype(np.int32)[rows]
    it = dict(logits=a, draft=b, rows=rows, draft_rows=drafts, by=by, draft_by=draft_by, log_weights=np.array([0, -0.4, -3, 0, -0.1, -np.inf]), log_z_p=z[0], log_z_q=z[1], seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64),
              parts=junk(rng, (n * parts, 24), np.uint8), kinds=np.array([1, 2, 0, 0, 1, 1], np.uint8), named=best, shares=np.array([0.3, 1, 0, 0, 0.9, 0.5]), domains=np.full(n, FOR_BONUS + 1, np.uint32), base=bf16(rng, (6, width), -3, 3), markov=bf16(rng, (6, width), -3, 3), moments=junk(rng, (n * parts, 80), np.uint8), probabilities=junk(rng, n * parts, np.float64))
    k = ('kinds', 'named', 'shares'); m = ('base', 'markov', 'moments', 'probabilities'); size = dict(moments=n * parts)
    return it, Call('rt_sharded_residual_gumbel_argmax_part_kernel', (parts, n), 256, ['logits', 'draft', 'rows', 'draft_rows', 'by', 'draft_by', 'log_weights', 'log_z_p', 'log_z_q', 'seeds', 'positions', 'parts', n, width, FIRST, parts, FOR_BONUS, *(x if kinds else None for x in k), 'domains' if kinds and not moments else None, *(x if moments else None for x in m)]), \
        Call('draw_part', (parts, n), 256, [Slice(x) for x in ('logits', 'draft', 'rows', 'draft_rows', 'by', 'draft_by', 'log_weights', 'log_z_p', 'log_z_q', 'seeds', 'positions')] + [Slice('parts', n * parts), width, FIRST, parts, FOR_BONUS] + [Slice(x, None if kinds else 0) for x in k] + [Slice('domains', None if kinds and not moments else 0)] + [Slice(x, size.get(x) if moments else 0) for x in m])


def candidates(rng, shape):
    n = int(np.prod(shape)); it = records(CANDIDATE, n, mass=rng.uniform(0, 0.4, n), score=rng.integers(-6, 6, n) / 2, token=rng.integers(0, 90000, n)); it['token'][rng.random(n) < 0.15] = -1; it['score'][it['token'] < 0] = -1e300; return it.reshape(shape)


@test('draw_parts', cases=[dict(parts=8, packets=False), dict(parts=8, packets=True), dict(parts=5, packets=True), dict(parts=1, packets=False)])
def _(rng, parts, packets, n=12):
    b = dict(parts=candidates(rng, (n, parts)), rows=junk(rng, (n, 24), np.uint8), moments=rng.normal(0, 1, (n, parts, 10)), probabilities=rng.uniform(0, 1e-3, (n, parts)), packets=junk(rng, (n, 112), np.uint8)); b['parts']['token'][2] = -1; some = n * parts if packets else 0
    return b, Call('rt_sharded_residual_gumbel_argmax_final_kernel', n, 1, ['parts', 'rows', n, parts] + [x if packets else None for x in ('moments', 'probabilities', 'packets')]), \
        Call('draw_parts', n, 1, [Slice('parts', n * parts), Slice('rows', n), parts, Slice('moments', some), Slice('probabilities', some), Slice('packets', n if packets else 0)])


@test('unpack', cases=[dict(ranks=4), dict(ranks=1)])
def _(rng, ranks, n=70):
    b = dict(packets=records(PACKET, (ranks, n), candidate=candidates(rng, (ranks, n)), moments=rng.normal(0, 1, (ranks, n, 10)), probability=rng.uniform(0, 0.1, (ranks, n))), candidates=junk(rng, (ranks * n, 24), np.uint8), moments=junk(rng, (n, 10), np.float64), probabilities=junk(rng, n, np.float64))
    return b, Call('bv_unpack_r2_piggyback_kernel', 2, 64, ['packets', 'candidates' if ranks == 4 else None, 'moments', 'probabilities', n, ranks]), Call('unpack', 2, 64, [Slice('packets', ranks * n), Slice('candidates', ranks * n if ranks == 4 else 0), Slice('moments', n), Slice('probabilities'), ranks])


@test('weigh', cases=[dict(ranks=4, kinds=True), dict(ranks=1, kinds=False), dict(ranks=3, kinds=True)])
def _(rng, ranks, kinds, n=5):
    depths = i32(8, 3, 0, 5, 1); first = np.cumsum(depths) - depths; items = np.cumsum(depths + 1) - depths - 1; total = int(depths.sum()); every = total + n
    by = 1 / rng.choice([0.6, 1.0, 1.4], total); by[-1] = np.inf
    b = dict(sums=shares(rng, (ranks, 2 * total)), by=by, draft_by=1 / rng.choice([0.6, 1.0], total), seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64), depths=depths, first=first.astype(np.int32), items=items.astype(np.int32), slots=junk(rng, (n, WEIGHTS.itemsize), np.uint8),
             log_weights=junk(rng, every, np.float64), log_z_p=junk(rng, every, np.float64), log_z_q=junk(rng, every, np.float64), kinds=rng.integers(0, 3, total).astype(np.uint8), named=rng.integers(0, 2, total).astype(np.int32), shares=rng.choice([0, 0.2, 0.7, 1], total), tokens=rng.integers(0, 2, total).astype(np.int32))
    owner = rng.integers(0, ranks, 2 * total); b['sums']['found'][owner, np.arange(2 * total)] = 1; b['sums']['logit'][owner, np.arange(2 * total)] = rng.uniform(8, 25, 2 * total); b['sums']['found'][:, 6] = 0
    names = ('kinds', 'named', 'shares', 'tokens')
    return b, Call('bv_merge4_lse_compute_w_kernel', n, 32, ['sums', 'by', 'draft_by', 'seeds', 'positions', 'depths', 'first', 'items', 'slots', 'log_weights', 'log_z_p', 'log_z_q', n, 0, total, ranks, *(k if kinds else None for k in names)]), \
        Call('weigh', n, 32, [Slice('sums', 2 * total * ranks), *(Slice(k) for k in ('by', 'draft_by', 'seeds', 'positions', 'depths', 'first', 'items')), Slice('slots', n), *(Slice(k) for k in ('log_weights', 'log_z_p', 'log_z_q')), ranks, *(Slice(k, None if kinds else 0) for k in names)])


@test('choose', cases=[dict(ranks=4), dict(ranks=1), dict(ranks=3)])
def _(rng, ranks, n=6):
    depths = i32(8, 3, 0, 5, 1, 7); items = np.cumsum(depths + 1) - depths - 1; total = int(depths.sum()) + n; log = np.minimum(0, np.cumsum(rng.normal(-0.4, 0.5, (n, 9)), 1)); log[:, 0] = 0; log[3, 2:] = -np.inf; log[5, 4] = -44
    b = dict(slots=records(WEIGHTS, n, weight=np.exp(log), log_weight=log, uniform=rng.uniform(0.2, 1, (n, 9)), depth=depths), candidates=candidates(rng, (ranks, total)), items=items.astype(np.int32), results=junk(rng, (n, VERDICT.itemsize), np.uint8), siblings=i32(4, -1, 0, total, -1, total - 1)); b['candidates']['mass'][:, 2] = 0
    return b, Call('bv_merge4_choose_depth_and_token_kernel', n, 32, ['slots', 'candidates', 'items', 'results', n, 0, total, ranks, 'siblings']), Call('choose', n, 32, [Slice('slots', n), Slice('candidates', ranks * total), Slice('items'), Slice('results', n), total, ranks, Slice('siblings')])


def support(rng, tokens, siblings=2):
    n = len(tokens); chances = rng.dirichlet(np.ones(n) * 0.4, 2) + 1e-9; it = records(SUPPORT, 1, count=n, depth=2, primary=tokens[0], siblings=siblings); it['tokens'] = -1; it['tokens'][0, :n] = tokens; it['chances'][0, :, :n] = chances; it['place'] = [1, 2]; it['sibling'] = tokens[1:3]; return it


@test('fork_part', cases=[dict(kind=0), dict(kind=1), dict(kind=2), dict(kind=0, bad=True)], flips=16)
def _(rng, kind, bad=False, width=2560, parts=8):
    a, b = logits(rng, 3, width); named = FIRST + int(np.nanargmax(np.where(np.isfinite(a[1]), a[1], np.nan))); drawn = -2 if kind == 2 else 2
    it = dict(logits=a, draft=b, w=np.array([-0.3, 5]), p=np.array([log_z(a[1], 1.25), 5]), q=np.array([log_z(b[2], 1.0), 5]), support=support(rng, FIRST + rng.permutation(width + 40)[:20]), parts=junk(rng, (parts, FORK.itemsize), np.uint8)); seed, at = int(rng.integers(0, 2**62)), int(rng.integers(0, 2**33))
    if bad: it['support']['siblings'] = 0
    return it, Call('rt_sharded_sparse_fork_r2_part_kernel', parts, 256, ['logits', 'draft', 1, drawn, 1.25, 1.0, 'w', 'p', 'q', 'support', seed, at, kind, named, 0.4, 'parts', width, FIRST, parts]), \
        Call('fork_part', parts, 256, [Slice('logits'), Slice('draft'), 1, drawn, 1.25, 1.0, Slice('w'), Slice('p'), Slice('q'), Slice('support', 1), seed, at, kind, named, 0.4, Slice('parts', parts), width, FIRST])


def fork_shares(rng, n, inside):
    it = records(FORK, n, outside=rng.uniform(0, 0.02, n), score=rng.integers(-6, 6, n) / 2, token=rng.integers(0, 90000, n), valid=1); it['inside'][:, :inside] = rng.uniform(0, 0.01, (n, inside)) * (rng.random((n, inside)) < 0.4); it['token'][rng.random(n) < 0.2] = -1; return it


@test('fork_parts', cases=[dict(parts=8), dict(parts=5)])
def _(rng, parts, inside=20):
    b = dict(parts=fork_shares(rng, parts, inside), out=junk(rng, FORK.itemsize, np.uint8)); b['parts']['valid'][3] = parts == 8
    return b, Call('rt_sharded_sparse_fork_r2_final_kernel', 1, 1, ['parts', 'out', inside, parts]), Call('fork_parts', 1, 1, [Slice('parts', parts), Slice('out', 1), inside])


@test('resolve_fork', cases=[dict(kind=k, ranks=r) for k, r in (('left', 4), ('left', 1), ('first', 4), ('second', 4), ('one', 3), ('empty', 4), ('nothing', 4), ('elsewhere', 4), ('invalid', 4), ('no_token', 4))], flips=3)
def _(rng, kind, ranks, items=9, inside=20):
    stride = items + 12; all = candidates(rng, (ranks, stride)); s = support(rng, rng.permutation(90000)[:inside].astype(np.int32), 1 if kind == 'one' else 2); all['token'][0, :5] = [11, 12, 13, 14, 15]
    parts = fork_shares(rng, ranks, inside); parts['token'][0] = 77
    if kind == 'first': parts['inside'][:, 1] = 9
    if kind in ('second', 'left', 'one'): parts['inside'][:, 1] = 0
    if kind == 'second': parts['inside'][:, 2] = 9; s['chances'][0, 0, 2] = 1e-3
    if kind == 'left': parts['inside'][:, 2] = 0
    if kind in ('empty', 'nothing'): parts['inside'] = 0; parts['outside'] = 0
    if kind == 'nothing': parts['token'] = -1
    if kind == 'invalid': parts['valid'][ranks - 1] = 0
    all[:, items:] = np.frombuffer(parts.tobytes(), CANDIDATE).reshape(ranks, 12)
    b = dict(results=records(VERDICT, 1, accepted=1 if kind == 'elsewhere' else 2, token=-1 if kind in ('no_token', 'nothing') else 4321), candidates=all, support=s, out=junk(rng, DECISION.itemsize, np.uint8)); seed, at = int(rng.integers(0, 2**62)), int(rng.integers(0, 2**33)); siblings = (-1 if kind == 'no_token' else 3, 4)
    return b, Call('bv_merge4_sparse_ot_fork_decision_kernel', 1, 32, ['results', 'candidates', 'support', 'out', seed, at, *siblings, items, stride, ranks]), Call('resolve_fork', 1, 32, [Slice('results', 1), Slice('candidates', ranks * stride), Slice('support', 1), Slice('out', 1), seed, at, *siblings, items, stride, ranks])


if __name__ == '__main__': main('attention')
