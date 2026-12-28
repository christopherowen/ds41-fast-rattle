"""Attention, its index and its caches, kernels/attention."""
from inputs import *
from ptx import At, Call, Slice, Struct, main, test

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


def places(rng, n, near=False):
    """Positions of rows. From 105,615 on, an angle takes another way, and what the usual one has computed is thrown away. `near` has none of those."""
    return rng.integers(1, 100_000, n).astype(np.int32) if near else np.array([0, 1, 77, 5000, 204800, 1048575, 131072, 33], np.int32)[:n]


LARGE = "the C++ takes the turns off each angle the short way, and then those of a large one again the long way. The port looks first"


@test('norm_window', named=LARGE, cases=[dict(wide=True), dict(wide=False), dict(wide=False, near=True)])
def _(rng, wide, near=False, n=6):
    w, cpp, rust = weights(rng, 'weight', DIM, wide); b = dict(x=bf16(rng, (n, DIM), -12, 3), at=places(rng, n, near), speeds=speeds(), **w); b['x'][1, :64] = 0
    return b, Call('rt_kv_win_norm_rope_fp8qdq_kernel', n + 1, 256, ['x', *cpp, 'at', 'speeds', n, 1e-6]), Call('norm_window', n + 1, 256, [Slice('x'), *rust, Slice('at'), Slice('speeds'), n, 1e-6])


# The flag only says that a row has a NaN or an infinity, and the least position with one comes before it. In C++ it isn't volatile.
@test('norm_in_place', cases=[dict(d=512, told='all'), dict(d=512, told='pairs'), dict(d=512, told='slot'), dict(d=5120, told=None), dict(d=512, told=None, wide=True)], later=('x',))
def _(rng, d, told, wide=False, n=5):
    w, cpp, rust = weights(rng, 'weight', d, wide)
    b = dict(x=bf16(rng, (n, d), -12, 3), faults=junk(rng, 64, np.uint32), first=np.full(64, 2**31, np.uint32), slots=i32(3, 60, 3, 9, 64), pairs=i32(0, 1, 2, 3, 5), at=i32(8, 9, 10, -1, 12), mark=i32(77), **w)
    if told: b['x'][1, 7] = 0x7F80; b['x'][2, 511] = 0x7FC0; b['x'][3, 100] = 0xFF80; b['x'][4, 0] = 0x7F81
    on = lambda *k: told in k
    maybe = lambda yes, name: (name if yes else None, Slice(name, None if yes else 0))
    f, s, p, l, q, m = [maybe(*it) for it in ((told, 'faults'), (on('all', 'pairs'), 'slots'), (on('pairs'), 'pairs'), (told, 'first'), (on('all', 'pairs'), 'at'), (on('all'), 'mark'))]
    return b, Call('rt_rmsnorm_bf16_inplace_kernel', n + 1, 256, ['x', *cpp, n, d, 1e-6, f[0], s[0], 11, p[0], 5, l[0], q[0], m[0]]), \
        Call('norm_in_place', n + 1, 256, [Slice('x'), *rust, n, d, 1e-6, f[1], s[1], 11, p[1], 5, l[1], q[1], m[1]])


@test('scale_and_fp8')
def _(rng, n=3, d=HIDDEN):
    b = dict(x=bf16(rng, (n, d), -12, 3), by=np.abs(floats(rng, n, -2, 3, 0)), weight=bf16(rng, d, -2, 2), codes=junk(rng, (n, d), np.uint8), scales=junk(rng, (n, d // 32), np.uint8)); b['x'][1, :64] = 0
    return b, Call('rt_rmsnorm_scale_and_quant_fp8_kernel', n * 10 + 1, 128, ['x', 'by', 'weight', 'codes', 'scales', n, d]), Call('scale_and_fp8', n * 10 + 1, 128, [Slice(k) for k in ('x', 'by', 'weight', 'codes', 'scales')])


def rotate(per):
    def make(rng, heads, d, back, near=False, n=6):
        b = dict(x=bf16(rng, (n, heads, d)), at=places(rng, n, near), speeds=speeds()); grid = (heads // per, n + 1)
        return b, Call('rt_rope_tail64_bf16_kernel', grid, (32, per), ['x', 'at', 'speeds', n, heads, d, back]), Call(f'rotate_{"8_heads" if per == 8 else "head"}', grid, (32, per), [Slice('x'), Slice('at'), Slice('speeds'), n, heads, d, int(back)])
    return make


test('rotate_8_heads', named=LARGE, cases=[dict(heads=16, d=512, back=False), dict(heads=16, d=512, back=False, near=True)])(rotate(8))
test('rotate_head', named=LARGE, cases=[dict(heads=16, d=512, back=True), dict(heads=32, d=128, back=False), dict(heads=32, d=128, back=False, near=True)])(rotate(1))

# ---------------------------------------------------------------- caches.rs
@test('add_engram', cases=[dict(four=False), dict(four=True)])
def _(rng, four, n=3):
    weight = lambda: bf16(rng, (4 if four else 1, HIDDEN), -3, 1)
    b = dict(streams=bf16(rng, (n, 4, HIDDEN)), engram=bf16(rng, (3, 5, HIDDEN)), query=weight(), key=weight(), sources=i32(2, 0, 1), images=np.array([0, 1, 0], np.uint8))
    b['streams'][0, 0, :300] = bf16(rng, 300, -100, 100); b['engram'][1, 2, 9] = 1; b['query'][-1, 3] = 0x0080
    if four: b['streams'][2, 1, 4] = 0x7F80
    return b, Call('rt_engram_gate_add_prefill_kernel', (4, n), 256, ['streams', 'engram', 'query', four, 'key', four, n, 1e-6, 'sources' if four else None, 'images' if four else None]), \
        Call('add_engram', (4, n), 256, [Slice('streams'), Slice('engram'), Slice('query'), Slice('key'), n, 1e-6, Slice('sources', None if four else 0), Slice('images', None if four else 0)])


@test('commit_bf16_window', cases=[dict(n=5, kind='slots'), dict(n=140, kind='one'), dict(n=300, kind='mixed')], flips=12)
def _(rng, n, kind):
    slots, at = {'slots': (rng.permutation(6)[:n], rng.integers(0, 5000, n)), 'one': (np.full(n, 2), 60 + np.arange(n)), 'mixed': (np.arange(n) % 2 * 3, 1000 + np.arange(n) // 2)}[kind]
    b = dict(values=junk(rng, (n, DIM), np.uint16), slots=slots.astype(np.int32), at=at.astype(np.int32), ring=junk(rng, (6, 3, 128, DIM), np.uint16))
    return b, Call('rt_kv_win_ring_commit_kernel', (2, n), 256, ['values', 'slots', 'at', 'ring', n, 1, 3, int(kind == 'one')]), Call('commit_bf16_window', (2, n), 256, [Slice('values'), Slice('slots'), Slice('at'), Slice('ring'), n, 1, 3, int(kind == 'one')])


@test('move_rows')
def _(rng, n=700): return dict(rows=rng.integers(-1, 400, n).astype(np.int32)), Call('rt_rebase_batch_win_prev_kernel', 3, 256, ['rows', n, 120]), Call('move_rows', 3, 256, [Slice('rows'), 120])


@test('pair_tokens')
def _(rng, n=300):
    slots, at = np.repeat(np.arange(12), 25), np.concatenate([k * 7 + np.arange(25) for k in range(12)]); k = rng.permutation(n) if rng.random() < 0.5 else np.arange(n)
    b = dict(slots=slots[k].astype(np.int32), at=at[k].astype(np.int32), even=junk(rng, n, np.int32), carry=junk(rng, n, np.int32))
    return b, Call('rt_csa2_build_pairs_kernel', 2, 256, ['slots', 'at', 'even', 'carry', n]), Call('pair_tokens', 2, 256, [Slice(k) for k in ('slots', 'at', 'even', 'carry')])


def carries(rng, width, n=6):
    return dict(values=floats(rng, (n, DIM)), scores=floats(rng, (n, width), -3, 3), slots=i32(4, 4, 4, 1, 0, 2), at=i32(6, 7, 8, 11, 12, 31), carry=floats(rng, (6, 3, DIM)), carry_scores=floats(rng, (6, 3, DIM), -3, 3), carried=junk(rng, (6, 3), np.int32))


@test('pool_with_carry', cases=[dict(width=512), dict(width=1)], pairs='each product is the last one of `exp`, by a power of 2, and so exact')
def _(rng, width, n=6):
    b = dict(carries(rng, width), even=i32(-1, 0, -1, -1, -1, -1), pooled=junk(rng, (n, DIM), np.uint16))
    return b, Call('rt_csa2_pool_2to1_kernel', (2, n), 256, ['values', 'scores', 'slots', 'at', 'even', 'carry', 'carry_scores', 'carried', 'pooled', n, 2, width]), \
        Call('pool_with_carry', (2, n), 256, [Slice(k) for k in ('values', 'scores', 'slots', 'at', 'even', 'carry', 'carry_scores', 'carried', 'pooled')] + [n, 2, width])


@test('keep_even', cases=[dict(width=512), dict(width=1)])
def _(rng, width, n=6):
    b = dict(carries(rng, width), keep=i32(0, 0, 1, 0, 1, 1))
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
# What `named.py` finds in both kernels that draw a token.
NOISE = 'the port takes each logarithm in f32 first, for a bound that spares it tokens that can\'t win. Every sum of the C++ has its partner'
LESS = 'ptxas 13.5.79 fuses each scaled logit with the logarithm taken from it, in both kernels, and no other product: without that pair the machine code has one DFMA less'
LEFT = 'ptxas 13.5.79 fuses each scaled chance with the one taken from it, in both kernels, and leaves the mass outside apart'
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


@test('sum_part', fused=LESS, cases=[dict(both=True, width=2560, parts=8), dict(both=False, width=2563, parts=16), dict(both=True, width=2563, parts=3), dict(both=True, width=2564, parts=16)], flips=16, pairs='nvcc unrolled the loops over the up to three logits before and after those that it loads four at a time, and no thread has a second one')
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


@test('draw_part', fused=LESS, named=NOISE, cases=[dict(kinds=False, moments=False), dict(kinds=True, moments=True), dict(kinds=True, moments=False), dict(kinds=True, moments=False, n=120, width=600, parts=1)], flips=16)
def _(rng, kinds, moments, n=8, width=2560, parts=8):
    a, b = logits(rng, 6, width); more = n - 8; rows, drafts, by, draft_by = np.append(i32(0, 5, 3, 1, 2, 5, 4, 3), rng.integers(0, 6, more).astype(np.int32)), np.append(i32(0, 5, 3, -1, 2, 5, 4, 1), rng.integers(0, 6, more).astype(np.int32)), 1 / np.append([1, 0.7, 0.3, 1.3, 0.02, 0.9, 1.1, 0.7], rng.uniform(0.6, 1.4, more)), 1 / np.append([1, 0.6, 1, 1, 0.8, 0.8, 1.2, 0.7], rng.uniform(0.6, 1.4, more))
    z = [np.array([log_z(x[max(r, 0)], t) for r, t in zip(k, ts)]) for x, k, ts in ((a, rows, by), (b, drafts, draft_by))]
    best = FIRST + np.nanargmax(np.where(np.isfinite(a), a, np.nan), 1).astype(np.int32)[rows]
    it = dict(logits=a, draft=b, rows=rows, draft_rows=drafts, by=by, draft_by=draft_by, log_weights=np.array([0, -0.4, -3, 0, -0.1, -np.inf, *-rng.uniform(0.02, 1.5, 2 + more)]), log_z_p=z[0], log_z_q=z[1], seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64),
              parts=junk(rng, (n * parts, 24), np.uint8), kinds=np.array([1, 2, 0, 0, 1, 1, 2, *[1] * (1 + more)], np.uint8), named=best, shares=np.array([0.3, 1, 0, 0, 0.9, 0.5, *rng.uniform(0.02, 0.6, 2 + more)]), domains=np.full(n, FOR_BONUS + 1, np.uint32), base=bf16(rng, (6, width), -3, 3), markov=bf16(rng, (6, width), -3, 3), moments=junk(rng, (n * parts, 80), np.uint8), probabilities=junk(rng, n * parts, np.float64))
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
def _(rng, ranks, kinds, n=20):
    depths = np.append(i32(8, 3, 0, 5, 1), rng.integers(0, 9, n - 5).astype(np.int32)); first = np.cumsum(depths) - depths; items = np.cumsum(depths + 1) - depths - 1; total = int(depths.sum()); every = total + n
    by = 1 / rng.choice([0.6, 1.0, 1.4], total); by[-1] = np.inf
    b = dict(sums=shares(rng, (ranks, 2 * total)), by=by, draft_by=1 / rng.choice([0.6, 1.0], total), seeds=raw(rng, n, np.uint64), positions=rng.integers(0, 2**33, n).astype(np.uint64), depths=depths, first=first.astype(np.int32), items=items.astype(np.int32), slots=junk(rng, (n, WEIGHTS.itemsize), np.uint8),
             log_weights=junk(rng, every, np.float64), log_z_p=junk(rng, every, np.float64), log_z_q=junk(rng, every, np.float64), kinds=rng.integers(0, 3, total).astype(np.uint8), named=rng.integers(0, 2, total).astype(np.int32), shares=np.where(rng.random(total) < 0.3, rng.integers(0, 2, total), rng.uniform(0, 0.8, total)), tokens=rng.integers(0, 2, total).astype(np.int32))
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


@test('fork_part', cases=[dict(kind=0), dict(kind=1), dict(kind=2), dict(kind=0, bad=True), *[dict(kind=1, width=300 + k, parts=1, share=k / 50) for k in range(1, 50)]], flips=16, named=NOISE)
def _(rng, kind, bad=False, width=2560, parts=8, share=0.4):
    a, b = logits(rng, 3, width); near = b[2] if kind == 1 else a[1]; named = FIRST + int(np.nanargmax(np.where(np.isfinite(near), near, np.nan))); drawn = -2 if kind == 2 else 2; by, draft_by = 1 / 0.7, 1 / 1.1
    it = dict(logits=a, draft=b, w=np.array([-rng.uniform(0.05, 1.5), 5]), p=np.array([log_z(a[1], by), 5]), q=np.array([log_z(b[2], draft_by), 5]), support=support(rng, FIRST + rng.permutation(width + 40)[:20]), parts=junk(rng, (parts, FORK.itemsize), np.uint8)); seed, at = int(rng.integers(0, 2**62)), int(rng.integers(0, 2**33))
    if bad: it['support']['siblings'] = 0
    return it, Call('rt_sharded_sparse_fork_r2_part_kernel', parts, 256, ['logits', 'draft', 1, drawn, by, draft_by, 'w', 'p', 'q', 'support', seed, at, kind, named, share, 'parts', width, FIRST, parts]), \
        Call('fork_part', parts, 256, [Slice('logits'), Slice('draft'), 1, drawn, by, draft_by, Slice('w'), Slice('p'), Slice('q'), Slice('support', 1), seed, at, kind, named, share, Slice('parts', parts), width, FIRST])


def fork_shares(rng, n, inside):
    it = records(FORK, n, outside=rng.uniform(0, 0.02, n), score=rng.integers(-6, 6, n) / 2, token=rng.integers(0, 90000, n), valid=1); it['inside'][:, :inside] = rng.uniform(0, 0.01, (n, inside)) * (rng.random((n, inside)) < 0.4); it['token'][rng.random(n) < 0.2] = -1; return it


@test('fork_parts', cases=[dict(parts=8), dict(parts=5)])
def _(rng, parts, inside=20):
    b = dict(parts=fork_shares(rng, parts, inside), out=junk(rng, FORK.itemsize, np.uint8)); b['parts']['valid'][3] = parts == 8
    return b, Call('rt_sharded_sparse_fork_r2_final_kernel', 1, 1, ['parts', 'out', inside, parts]), Call('fork_parts', 1, 1, [Slice('parts', parts), Slice('out', 1), inside])


@test('resolve_fork', fused=LEFT, pairs='the Rust has the mass outside in a register that the loop over the siblings changes, but its product is a mul.rn, and ptxas leaves the C++ apart', cases=[dict(kind=k, ranks=r, inside=n) for k, r, n in (*(('left', 4, k) for k in range(24, 32)), ('left', 1, 20), ('first', 4, 20), ('second', 4, 32), ('one', 3, 31), ('empty', 4, 20), ('nothing', 4, 20), ('elsewhere', 4, 20), ('invalid', 4, 20), ('no_token', 4, 20))] + [dict(kind='left', ranks=4, inside=32, items=k) for k in range(5, 25)], flips=3)
def _(rng, kind, ranks, inside, items=9):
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

# ---------------------------------------------------------------- top_keys.rs
QUERY = np.dtype([('values', np.uint8, (32, 64)), ('scales', np.uint8, (32, 4))])
STRIDE = 24576


def rank_of(x):
    bits = np.asarray(x, np.float32).view(np.uint32); return np.where(bits >> 31, ~bits, bits | 2**31).astype(np.uint32)


def ranks_like(rng, n, kind):
    """Numbers of scores. `spread` has all kinds, `near` has most in one bin, `same` has most equal, and `some` has a few of these."""
    x = rng.normal(1, 3, n).astype(np.float32); x[rng.random(n) < 0.01] = 0; x[rng.random(n) < 0.002] = -np.inf
    if kind == 'near': x = np.where(rng.random(n) < 0.97, 1 + rng.random(n) / 5, 3 * (rng.random(n) < 0.3)).astype(np.float32)
    if kind == 'same': x = np.where(rng.random(n) < 0.97, 1.5, rng.normal(1.2, 0.2, n)).astype(np.float32)
    if kind == 'some': x = np.where(rng.random(n) < 0.9, 1 + rng.integers(0, 64, n) / 1024, 0.5).astype(np.float32); x[rng.permutation(n)[:500]] = 1.2; x[x > 1.2] = 1.1; x[rng.permutation(n)[:100]] = 1.24
    return rank_of(x)


def scored(rng, keys, kind, first=0, stride=STRIDE):
    """What the scorers leave for rows with these numbers of keys, of which the first is `first`."""
    m = len(keys); scores = junk(rng, (m, stride), np.uint32); bins = np.zeros((m, 2048), np.uint32)
    for row, n in enumerate(keys):
        n = max(0, n - first); scores[row, :n] = ranks_like(rng, n, kind); np.add.at(bins[row], scores[row, :n] >> 21, 1)
    return scores, bins


def work(m): return dict(taken=np.zeros(m, np.int32), tie_ranks=np.zeros((m, 4096), np.uint32), tie_places=np.zeros((m, 4096), np.int32), tied=np.zeros(m, np.int32), finer=np.zeros((m, 2048), np.uint32))


def positions_of(keys, ratio): return np.array([k * ratio - 1 + (i % ratio) for i, k in enumerate(keys)], np.int32)


KINDS = [dict(kind='spread'), dict(kind='near'), dict(kind='same', ratio=1), dict(kind='some', keys=(9000, 24576)), dict(kind='spread', keys=(600, 513, 512, 3, 0), parts=1), dict(kind='spread', rank=1, ranks=4, keys=(12003, 24573, 7000)), dict(kind='same', rank=3, ranks=4, keys=(24576, 24000), most=24576)]


@test('filter_keys', cases=KINDS)
def _(rng, kind, keys=(12003, 700, 24573), ratio=2, parts=3, rank=0, ranks=1, most=24576):
    """With the kernel that comes after it, since the order of the keys is that in which the warps come."""
    m = len(keys); each = (most // 64 + ranks - 1) // ranks * 64; scores, bins = scored(rng, [min(k, (rank + 1) * each) for k in keys], kind, rank * each)
    b = dict(scores=scores, bins=bins, positions=positions_of(keys, ratio), tops=junk(rng, (m, 512), np.int32), values=junk(rng, (m, 512), np.float32), n=junk(rng, m, np.int32), **work(m)); both = ranks > 1
    cpp = [Call('lctx_radix_topk_filter_kernel<512>', (parts, m), 256, ['scores', 'bins', 'positions', 'tops', 'values' if both else None, 'taken', 'tie_ranks', 'tie_places', 'tied', 'finer', m, most, ratio, STRIDE, parts, rank, ranks]),
        Call(f'lctx_radix_topk_finalize_kernel<512,{"true" if both else "false"}>', m, 256, ['scores', 'bins', 'finer', 'tie_ranks', 'tie_places', 'taken', 'tied', 'positions', 'tops', 'values' if both else None, None if both else 'n', None, None, m, most, 24, ratio, STRIDE, rank, ranks])]
    rust = [Call('filter_keys', (parts, m), 256, [Slice('scores', m * STRIDE // 4), Slice('bins'), Slice('positions'), Slice('tops'), Slice('values', None if both else 0), Slice('taken'), Slice('tie_ranks'), Slice('tie_places'), Slice('tied'), Slice('finer'), most, ratio, STRIDE, parts, rank, ranks]),
        Call('finish_part' if both else 'finish_keys', m, 256, [Slice(k) for k in ('scores', 'bins', 'finer', 'tie_ranks', 'tie_places', 'taken', 'tied', 'positions', 'tops', 'values' if both else 'n')] + ([most, ratio, STRIDE, rank, ranks] if both else [Slice('n', 0), 24, ratio, STRIDE]))]
    return b, cpp, rust, ('tie_ranks', 'tie_places')


def filtered(rng, keys, kind, first=0):
    """What `filter_keys` leaves."""
    m = len(keys); scores, bins = scored(rng, keys, kind, first); w = work(m); tops = junk(rng, (m, 512), np.int32); values = junk(rng, (m, 512), np.float32)
    for row, n in enumerate(keys):
        n = max(0, n - first)
        if n <= 512: continue
        s = scores[row, :n]; last = np.sort(s)[::-1][511] >> 21; order = rng.permutation(n); above = order[s[order] >> 21 > last]; equal = order[s[order] >> 21 == last]
        tops[row, :len(above)] = above + first; values[row, :len(above)] = np.where(s[above] >> 31, s[above] ^ 2**31, ~s[above]).astype(np.uint32).view(np.float32); w['taken'][row] = len(above)
        if len(equal) <= 4096: w['tie_ranks'][row, :len(equal)] = s[equal]; w['tie_places'][row, :len(equal)] = equal + first; w['tied'][row] = len(equal)
        else: np.add.at(w['finer'][row], s[equal] >> 10 & 2047, 1)
    return dict(scores=scores, bins=bins, tops=tops, values=values, **w)


@test('finish_keys', cases=[dict(kind='spread'), dict(kind='near'), dict(kind='same', ratio=1), dict(kind='some', keys=(9000, 24576)), dict(kind='spread', keys=(600, 513, 512, 3, 0)), dict(kind='spread', layer=20, blocks=True), dict(kind='spread', layer=20, blocks=False, keys=(16384, 500))])
def _(rng, kind, keys=(12003, 700, 24573), ratio=2, layer=24, blocks=True):
    m = len(keys); b = dict(filtered(rng, keys, kind), positions=positions_of(keys, ratio), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32)); del b['values']
    return b, Call('lctx_radix_topk_finalize_kernel<512,false>', m, 256, ['scores', 'bins', 'finer', 'tie_ranks', 'tie_places', 'taken', 'tied', 'positions', 'tops', None, 'n', None, 'blocks' if blocks else None, m, STRIDE, layer, ratio, STRIDE, 0, 1]), \
        Call('finish_keys', m, 256, [Slice('scores'), Slice('bins'), Slice('finer'), Slice('tie_ranks'), Slice('tie_places'), Slice('taken'), Slice('tied'), Slice('positions'), Slice('tops'), Slice('n'), Slice('blocks', None if blocks else 0), layer, ratio, STRIDE])


@test('finish_part', cases=[dict(kind='spread'), dict(kind='near'), dict(kind='same', ratio=1), dict(kind='some', rank=0, ranks=1, keys=(9000, 24576))])
def _(rng, kind, keys=(24573, 6144 + 700, 6144 + 512, 6144 + 5, 700), ratio=2, rank=1, ranks=4):
    m = len(keys); most = STRIDE; each = (most // 64 + ranks - 1) // ranks * 64; b = dict(filtered(rng, [min(k, (rank + 1) * each) for k in keys], kind, rank * each), positions=positions_of(keys, ratio))
    return b, Call('lctx_radix_topk_finalize_kernel<512,true>', m, 256, ['scores', 'bins', 'finer', 'tie_ranks', 'tie_places', 'taken', 'tied', 'positions', 'tops', 'values', None, None, None, m, most, 24, ratio, STRIDE, rank, ranks]), \
        Call('finish_part', m, 256, [Slice('scores'), Slice('bins'), Slice('finer'), Slice('tie_ranks'), Slice('tie_places'), Slice('taken'), Slice('tied'), Slice('positions'), Slice('tops'), Slice('values'), most, ratio, STRIDE, rank, ranks])


@test('merge_ranks', cases=[dict(layer=24), dict(layer=20)])
def _(rng, layer, keys=(24573, 6144 + 100, 700, 512, 4, 16384), ratio=2, ranks=4):
    m = len(keys); values = np.full((ranks, m, 512), -np.inf, np.float32); places = np.full((ranks, m, 512), -1, np.int32); each = 6144
    for rank in range(ranks):
        for row, n in enumerate(keys):
            first = rank * each; n = max(0, min(n, first + each) - first); x = np.where(rng.random(n) < 0.1, 2, rng.normal(1, 3, n)).astype(np.float32)
            order = np.lexsort((np.arange(n), -x))[:512]; values[rank, row, :len(order)] = x[order]; places[rank, row, :len(order)] = order + first
    b = dict(values=values, places=places, positions=positions_of(keys, ratio), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32))
    return b, Call('lctx_csa2_tp4_merge_top512_kernel<true>', m, 256, ['values', 'places', 'positions', 'tops', 'n', None, 'blocks', m, layer, ratio, ranks]), \
        Call('merge_ranks', m, 256, [Slice('values'), Slice('places'), Slice('positions'), Slice('tops'), Slice('n'), Slice('blocks'), layer, ratio, ranks])


@test('choose_blocks', handover='The last block to add to `done` goes on, behind a fence', cases=[dict(kind='spread'), dict(kind='same', parts=1), dict(kind='near', ratio=1, keys=(24570, 16391)), dict(kind='low', keys=(24576, 20001))])
def _(rng, kind, keys=(24573, 16383, 16384), ratio=2, parts=3):
    m = len(keys); scores = scored(rng, keys, 'spread' if kind == 'low' else kind)[0]
    if kind == 'low': scores[:, 2000:] = rank_of(-np.inf)
    b = dict(scores=scores, positions=positions_of(keys, ratio), blocks=junk(rng, (m, 2048), np.int32), n=junk(rng, m, np.int32), maxima=junk(rng, (m, STRIDE // 8), np.uint32), bins=np.zeros((m, 2048), np.uint32), done=np.zeros(m, np.int32))
    return b, Call('lctx_select_l20_blocks_kernel', (parts, m), 256, ['scores', STRIDE, 'positions', ratio, 'blocks', 'n', 'maxima', 'bins', 'done', parts]), \
        Call('choose_blocks', (parts, m), 256, [Slice('scores'), STRIDE, Slice('positions'), ratio, Slice('blocks'), Slice('n'), Slice('maxima'), Slice('bins'), Slice('done'), parts])


@test('choose_candidates', cases=[dict(kind='spread'), dict(kind='near'), dict(kind='same'), dict(kind='some')])
def _(rng, kind, ratio=2):
    keys = np.array([40000, 40003, 3000, 16384, 17000, 300]); n = i32(2048, 1000, 0, 0, 20, 0); m = len(keys)
    count = [(b - 1) * 8 + ((k - 1) & 7) + 1 if b else k for b, k in zip(n, keys)]; blocks = np.full((m, 2048), -1, np.int32)
    for row in range(m): last = (keys[row] - 1) // 8; blocks[row, :n[row]] = np.sort(np.append(rng.permutation(last)[:max(0, n[row] - 1)], last))[:n[row]]
    all = junk(rng, (m, 16384), np.uint32)
    for row in range(m): all[row, :count[row]] = ranks_like(rng, count[row], kind)
    b = dict(low=all[:, :8192].copy(), high=all[:, 8192:].copy(), blocks=blocks, n=n, positions=positions_of(keys, ratio), tops=junk(rng, (m, 512), np.int32), got=junk(rng, m, np.int32))
    return b, Call('lctx_cand_radix_kernel', m, 256, ['low', 'high', 'blocks', 'n', 'positions', ratio, 'tops', 'got']), Call('choose_candidates', m, 256, [Slice('low'), Slice('high'), Slice('blocks'), Slice('n'), Slice('positions'), ratio, Slice('tops'), Slice('got')])


def queries(rng, m): q = np.zeros(m, QUERY); q['values'] = junk(rng, (m, 32, 64), np.uint8); q['scales'] = scales(rng, (m, 32, 4), 122, 129); return q


def index_weights(rng, m): return (np.abs(rng.normal(0, 1, (m, 32))) / 64).astype(np.float32)


@test('find_cutoffs', cases=[dict(), dict(groups=((0, 1, 4, 5, 9),)), dict(rank=2)])
def _(rng, groups=None, rank=0, ratio=2):
    m = 9; keys = [9000, 2048, 2049, 12000, 24000, 6000, 7000, 8000, 9999]; bins = scored(rng, [2048 * 4] * m, 'spread')[1]; q = queries(rng, m); w = index_weights(rng, m); bins[:, :4] = bins[:, -4:] = 0
    q['scales'][3, 4, 1] = 255; q['scales'][4] = 126; bins[5, 2] = 1; bins[8, 2045] = 1; w[6, 3] = 2.0**60; w[7] = 1e-30; w[4] = 1 / 64; b = dict(bins=bins, queries=q, weights=w, positions=positions_of(keys, ratio), cutoffs=junk(rng, m, np.int32))
    if groups: b['groups'] = np.array([len(groups[0]) - 1, *groups[0], *[0] * (33 - len(groups[0]))], np.uint8)
    b['none'] = np.zeros(34, np.uint8); rank_keys = 6144 if rank else STRIDE
    return b, Call('lctx_decode_cutoffs_kernel<512>', m, 256, ['bins', 'queries', 'weights', 'positions', ratio, rank * 64 * 5, rank_keys, 'cutoffs', 'groups' if groups else None]), \
        Call('find_cutoffs', m, 256, [Slice('bins'), Slice('queries', m), Slice('weights'), Slice('positions'), ratio, rank * 64 * 5, rank_keys, Slice('cutoffs'), Slice('groups' if groups else 'none', 1 if groups else 0)])


@test('pack_queries', cases=[dict(both=False), dict(both=True)])
def _(rng, both, m=3):
    b = dict(x=bf16(rng, (m, 32, 128), -12, 3), packed=junk(rng, m, QUERY), rounded=junk(rng, (m, 32, 128), np.uint16)); b['x'][0, 0, :32] = 0; b['x'][1, 1, 5] = 0x7FC0; b['x'][1, 2, 40] = 0x7F80; b['x'][2, 3, 7] = 0x0003
    return b, Call('lctx_pack_iq_bf16_to_mxf4_kernel', m + 1, 128, ['x', 'packed', 'rounded' if both else None, m]), Call('pack_queries', m + 1, 128, [Slice('x', m * 512), Slice('packed', m), Slice('rounded', m * 512 if both else 0)])


def find(name, cpp):
    def make(rng, m=3):
        b = dict(tops=rng.integers(-1, 700, (m, 512)).astype(np.int32), n=i32(512, 300, 0), slots=i32(3, 0, 63), pages=rng.integers(-1, 90000, (64, 4, 11)).astype(np.int32), entries=junk(rng, (m, 512), np.int32))
        return b, Call(cpp, m, 256, ['tops', 'n', 'slots', 'pages', 'entries', m, 2, 11]), Call(name, m, 256, [Slice('tops'), Slice('n'), Slice('slots'), Slice('pages'), Slice('entries'), 2, 11])
    return make


test('find_entries')(find('find_entries', 'lctx_resolve_topk_phys_rows_kernel'))
test('find_entries_early')(find('find_entries_early', 'lctx_resolve_topk_phys_rows_pdl_kernel<true>'))


@test('scale_weights')
def _(rng, n=5 * 32):
    b = dict(weights=floats(rng, n, -6, 2)); return b, Call('lctx_scale_index_weights_kernel', 1, 256, ['weights', n]), Call('scale_weights', 1, 256, [Slice('weights')])

# ---------------------------------------------------------------- key_scores.rs
def index(rng, keys, ratio, slots=None, pages=48, shared=False, low=0.3):
    """Rows with these numbers of keys, their queries, and the store of keys with a page table for each of four slots."""
    m = len(keys); slots = np.zeros(m, np.int32) + 2 if slots is None else np.array(slots, np.int32); n = 4 * 4 * pages; at = rng.permutation(n + 7)[:n].reshape(4, 4, pages).astype(np.int32)
    if shared: at[1:, :, :pages // 2] = at[0, :, :pages // 2]; at[2, :, pages // 2:] = at[1, :, pages // 2:]
    store = key_pages(rng, n + 7); store[:, 4096:] = scales(rng, (n + 7, 256), 112, 118); store[rng.random(n + 7) < low, 4096:] = 110; store[3, 4096 + 21] = 255
    return dict(queries=queries(rng, m), weights=index_weights(rng, m) * rng.choice([-1, 1, 1, 1], (m, 32)).astype(np.float32), slots=slots, positions=positions_of(keys, ratio), pages=at, keys=store)


INDEX = ['queries', 'weights', 'slots', 'positions', 'pages', 'keys']


def index_slices(b): return [Slice('queries', len(b['queries'])), Slice('weights'), Slice('slots'), Slice('positions'), Slice('pages'), Slice('keys', len(b['keys']))]


def scorer(width, forks, screen):
    def make(rng, keys, parts=3, slots=None, seeds=0, rank=0, ranks=1, layer=8, ratio=2, stride=2816):
        m = len(keys); b = dict(index(rng, keys, ratio, slots, shared=forks), scores=junk(rng, (m, stride), np.uint32), bins=rng.integers(0, 9, (m, 2048)).astype(np.uint32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32), cutoffs=rng.choice([0, 90, 112, 115, 119], m).astype(np.int32))
        if screen: b['cutoffs'][:] = 115; b['cutoffs'][-1] = rng.choice([115, 119]); b['cutoffs'][0] = rng.choice([112, 0, 115])
        threads = 192 if width == 6 else 256; grid = (parts, (m + width - 1) // width); most = max(keys) if ranks > 1 else 0; rest = [parts, stride, rank, ranks, most, seeds]
        return b, Call(f'lctx_csa2_indexer_mq_mxf4_radix_score_kernel<{width},512,{str(forks).lower()},{str(screen).lower()}>', grid, threads, INDEX + ['scores', 'bins', 'tops', 'n', 'blocks', m, layer, 1, ratio, 48, *rest, 'cutoffs' if screen else None], shared=8704 + width * 4096), \
            Call(f'score_{width}{"_rows" if width == 8 and not forks else ""}{"_forks" if forks else ""}{"_screened" if screen else ""}', grid, threads, [*index_slices(b), *[Slice(k) for k in ('scores', 'bins', 'tops', 'n', 'blocks')], layer, 1, ratio, 48, *rest, Slice('cutoffs', None if screen else 0)])
    return make


def lengths(width, low, high): return tuple(int(k) for k in np.linspace(low, high, width).round())


for width in (1, 2, 4, 6, 8):
    for forks in (False, True)[:1 if width == 1 else 2]:
        slots = [0, 1, 2, 1, 0, 3, 2, 2, 1][:width + 1] if forks else None; whole = lengths(width, 1500, 501) + (1377,); long = (2751,) + lengths(width, 2816, 2300)[1:] + (2100,)
        name = f'score_{width}{"_rows" if width == 8 and not forks else ""}{"_forks" if forks else ""}'
        test(name, flips=16, cases=[dict(keys=whole, slots=slots), dict(keys=(512, 3, 500, 100, 7, 0, 77, 508, 9)[:width], layer=20), dict(keys=(700,) + whole[1:], rank=1, ranks=4, parts=1, slots=slots), dict(keys=long, seeds=1, slots=slots)])(scorer(width, forks, False))
        test(name + '_screened', flips=16, cases=[dict(keys=long, slots=slots), dict(keys=(2816,) * width, rank=0, ranks=1, parts=2, slots=slots and [1] * width), dict(keys=(100,) * width), dict(keys=long, rank=1, ranks=4, parts=1, slots=slots)])(scorer(width, forks, True))


# ---------------------------------------------------------------- short_search.rs
@test('ask', named=LARGE, cases=[dict(m=1), dict(m=2), dict(m=3, near=True), dict(m=5), dict(m=8)])
def _(rng, m, near=False):
    b = dict(**named(x=matrix(rng, m, 1280), w=right_matrix(rng, 4096, 1280)), normed=bf16(rng, (m, HIDDEN), -12, 3), heads=bf16(rng, (32, HIDDEN), -9, 1), at=places(rng, m, near), speeds=speeds(), queries=junk(rng, m, QUERY), weights=junk(rng, (m, 32), np.float32))
    return b, Call('front_kernel', 132, 128, ['x', 'x_by', 'w', 'w_by', 'normed', 'heads', 'at', 'speeds', 'queries', 'weights', m]), \
        Call('ask', 132, 128, [Slice('x', m * 80), Slice('x_by', m * 5), Slice('w', 4096 * 80), Slice('w_by', 128 * 5), Slice('normed', m * 640), Slice('heads', 32 * 640), Slice('at'), Slice('speeds'), Slice('queries', m), Slice('weights')])


def early_scorer(width):
    def make(rng, keys, parts=3, slots=None, layer=8, ratio=2, stride=2816):
        m = len(keys); b = dict(index(rng, keys, ratio, slots, shared=width > 1), scores=junk(rng, (m, stride), np.uint32), bins=rng.integers(0, 9, (m, 2048)).astype(np.uint32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32)); threads = 192 if width == 6 else 256
        return b, Call(f'score_kernel<{width}>', parts, threads, INDEX + ['scores', 'bins', 'tops', 'n', 'blocks', m, layer, 1, ratio, 48, stride], shared=8704 + width * 4096), Call(f'score_{width}_early', parts, threads, [*index_slices(b), *[Slice(k) for k in ('scores', 'bins', 'tops', 'n', 'blocks')], layer, 1, ratio, 48, stride])
    return make


for width in (1, 2, 4, 6, 8):
    slots = [0, 1, 2, 1, 0, 3, 2, 2][:width]; whole = lengths(width, 1500, 501); long = (2751,) + lengths(width, 2816, 2300)[1:]
    test(f'score_{width}_early', flips=16, cases=[dict(keys=whole, slots=slots), dict(keys=(512, 3, 500, 100, 7, 0, 77, 508)[:width], layer=20), dict(keys=long), dict(keys=whole[:-1] or (2816,), slots=slots[:-1] or None, parts=5), dict(keys=long, ratio=1, layer=20, parts=1, slots=slots[::-1])])(early_scorer(width))


@test('choose_keys', cases=[dict(kind='spread'), dict(kind='near', ratio=1, keys=(16384, 700, 16383)), dict(kind='same', keys=(9000, 513)), dict(kind='some', keys=(12000,)), dict(kind='spread', keys=(600, 513, 512, 3, 0, 511, 640, 8192)), dict(kind='near', layer=20, ratio=1, keys=(16384, 16383, 512, 40))])
def _(rng, kind, keys=(12003, 700, 16384), ratio=2, layer=24, pages=256):
    """With numbers of scores of which some are 0, which is none, after those of the row."""
    m = len(keys); scores, bins = scored(rng, keys, kind); b = dict(scores=scores, bins=bins, slots=rng.integers(0, 4, m).astype(np.int32), positions=positions_of(keys, ratio), pages=np.where(rng.random((4, 4, pages)) < 0.1, -1, rng.integers(0, 90000, (4, 4, pages))).astype(np.int32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32), entries=junk(rng, (m, 512), np.int32))
    return b, Call('select_kernel', m, 256, ['scores', STRIDE, 'bins', 'slots', 'positions', 'pages', 'tops', 'n', 'blocks', 'entries', layer, 2, ratio, pages]), \
        Call('choose_keys', m, 256, [Slice('scores'), STRIDE, Slice('bins'), Slice('slots'), Slice('positions'), Slice('pages'), Slice('tops'), Slice('n'), Slice('blocks'), Slice('entries'), layer, 2, ratio, pages])


# ---------------------------------------------------------------- short_search.rs
@test('ask', named=LARGE, cases=[dict(m=1), dict(m=2), dict(m=3, near=True), dict(m=5), dict(m=8)])
def _(rng, m, near=False):
    b = dict(**named(x=matrix(rng, m, 1280), w=right_matrix(rng, 4096, 1280)), normed=bf16(rng, (m, HIDDEN), -12, 3), heads=bf16(rng, (32, HIDDEN), -9, 1), at=places(rng, m, near), speeds=speeds(), queries=junk(rng, m, QUERY), weights=junk(rng, (m, 32), np.float32))
    return b, Call('front_kernel', 132, 128, ['x', 'x_by', 'w', 'w_by', 'normed', 'heads', 'at', 'speeds', 'queries', 'weights', m]), \
        Call('ask', 132, 128, [Slice('x', m * 80), Slice('x_by', m * 5), Slice('w', 4096 * 80), Slice('w_by', 128 * 5), Slice('normed', m * 640), Slice('heads', 32 * 640), Slice('at'), Slice('speeds'), Slice('queries', m), Slice('weights')])


def early_scorer(width):
    def make(rng, keys, parts=3, slots=None, layer=8, ratio=2, stride=2816):
        m = len(keys); b = dict(index(rng, keys, ratio, slots, shared=width > 1), scores=junk(rng, (m, stride), np.uint32), bins=rng.integers(0, 9, (m, 2048)).astype(np.uint32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32)); threads = 192 if width == 6 else 256
        return b, Call(f'score_kernel<{width}>', parts, threads, INDEX + ['scores', 'bins', 'tops', 'n', 'blocks', m, layer, 1, ratio, 48, stride], shared=8704 + width * 4096), Call(f'score_{width}_early', parts, threads, [*index_slices(b), *[Slice(k) for k in ('scores', 'bins', 'tops', 'n', 'blocks')], layer, 1, ratio, 48, stride])
    return make


for width in (1, 2, 4, 6, 8):
    slots = [0, 1, 2, 1, 0, 3, 2, 2][:width]; whole = lengths(width, 1500, 501); long = (2751,) + lengths(width, 2816, 2300)[1:]
    test(f'score_{width}_early', flips=16, cases=[dict(keys=whole, slots=slots), dict(keys=(512, 3, 500, 100, 7, 0, 77, 508)[:width], layer=20), dict(keys=long), dict(keys=whole[:-1] or (2816,), slots=slots[:-1] or None, parts=5), dict(keys=long, ratio=1, layer=20, parts=1, slots=slots[::-1])])(early_scorer(width))


@test('choose_keys', cases=[dict(kind='spread'), dict(kind='near', ratio=1, keys=(16384, 700, 16383)), dict(kind='same', keys=(9000, 513)), dict(kind='some', keys=(12000,)), dict(kind='spread', keys=(600, 513, 512, 3, 0, 511, 640, 8192)), dict(kind='near', layer=20, ratio=1, keys=(16384, 16383, 512, 40))])
def _(rng, kind, keys=(12003, 700, 16384), ratio=2, layer=24, pages=256):
    """With numbers of scores of which some are 0, which is none, after those of the row."""
    m = len(keys); scores, bins = scored(rng, keys, kind); b = dict(scores=scores, bins=bins, slots=rng.integers(0, 4, m).astype(np.int32), positions=positions_of(keys, ratio), pages=np.where(rng.random((4, 4, pages)) < 0.1, -1, rng.integers(0, 90000, (4, 4, pages))).astype(np.int32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32), entries=junk(rng, (m, 512), np.int32))
    return b, Call('select_kernel', m, 256, ['scores', STRIDE, 'bins', 'slots', 'positions', 'pages', 'tops', 'n', 'blocks', 'entries', layer, 2, ratio, pages]), \
        Call('choose_keys', m, 256, [Slice('scores'), STRIDE, Slice('bins'), Slice('slots'), Slice('positions'), Slice('pages'), Slice('tops'), Slice('n'), Slice('blocks'), Slice('entries'), layer, 2, ratio, pages])


def grouped(screen):
    def make(rng, first, keys, seeds=0, budget=9, most=4, layer=8, ratio=2, stride=2816):
        m = len(keys); slots = np.repeat(np.arange(len(first) - 1) % 4, np.diff(first)); b = dict(index(rng, keys, ratio, slots), scores=junk(rng, (m, stride), np.uint32), bins=np.zeros((m, 2048), np.uint32), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32), cutoffs=np.full(m, 115, np.int32), groups=np.array([len(first) - 1, *first, *[0] * (33 - len(first))], np.uint8))
        return b, Call(f'lctx_csa2_indexer_grouped_radix_score_kernel<512,{str(screen).lower()}>', budget, 256, INDEX + ['scores', 'bins', 'tops', 'n', 'blocks', 'groups', np.array([budget, 1, most], np.int32).tobytes(), layer, 1, ratio, 48, stride, seeds, 'cutoffs' if screen else None], shared=8704 + 8 * 4096), \
            Call('score_groups_screened' if screen else 'score_groups', budget, 256, [*index_slices(b), *[Slice(k) for k in ('scores', 'bins', 'tops', 'n', 'blocks')], Slice('groups', 1), budget, 1, most, layer, 1, ratio, 48, stride, seeds, Slice('cutoffs', None if screen else 0)])
    return make


GROUPS = dict(first=(0, 1, 3, 6, 11), keys=(2816, 2300, 2751, 900, 1200, 513, 2100, 2200, 2300, 400, 2816))
test('score_groups', flips=16, cases=[GROUPS, dict(GROUPS, seeds=1), dict(first=(0, 0), keys=(9,)), dict(first=(0,), keys=(9,)), dict(first=(0, 1, 3), keys=(500, 3, 512), layer=20)])(grouped(False))
test('score_groups_screened', flips=16, cases=[GROUPS, dict(first=(0, 1, 3), keys=(500, 3, 512), layer=20)])(grouped(True))


@test('score_candidates')
def _(rng, ratio=2, parts=3):
    keys = [2500, 3001, 1031, 512, 17000, 2999]; n = np.array([100, 64, 0, 0, 0, 65], np.int32); m = len(keys); blocks = np.full((m, 2048), -1, np.int32)
    for row in range(m): last = (keys[row] - 1) // 8; blocks[row, :n[row]] = np.sort(np.append(rng.permutation(last)[:max(0, n[row] - 1)], last))[:n[row]]
    b = dict(index(rng, keys, ratio, [0, 1, 2, 3, 0, 1], pages=270), blocks=blocks, n=n, low=junk(rng, (m, 8192), np.uint32), high=junk(rng, (m, 8192), np.uint32))
    return b, Call('lctx_csa2_indexer_cand_mxf4_kernel<true>', (parts, m), 256, INDEX + ['blocks', 'n', None, 'low', None, None, m, 1, ratio, 270, parts, 'high']), Call('score_candidates', (parts, m), 256, [*index_slices(b), Slice('blocks'), Slice('n'), Slice('low'), Slice('high'), 1, ratio, 270, parts])

# ---------------------------------------------------------------- search_keys.rs
def searches(rng, keys, ratio, pages, rows, hot=0.1):
    """Rows of one slot in each block of `rows`, with the outputs of a search. Some pages have larger keys, so that the best ones are not all over."""
    b = index(rng, keys, ratio, np.repeat(rng.integers(0, 4, len(keys)), rows)[:len(keys)], pages, low=1 - hot); m = len(keys)
    return dict(b, tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32))


def search(name, rows, room, cpp, threads=256, blocks=True):
    def make(rng, keys, ratio=2, layer=20, pages=48, rising=False, four=False):
        m = len(keys); b = searches(rng, keys, ratio, pages, rows); grid = (m + rows - 1) // rows; args = INDEX + ['tops', 'n', *([None, 'blocks', m, layer] if blocks else [m]), 1, ratio, pages]
        if rising: b['keys'][b['pages'], 4096:] = (110 + np.arange(pages) // 8)[None, None, :, None]
        return b, Call(SEARCH_4, (m + 3) // 4, 256, args + [0, 1, None, None], shared=41472) if four or rows == 4 else Call(cpp, grid, threads, args, shared=room), \
            Call(name, grid, threads, [*index_slices(b), Slice('tops'), Slice('n'), *([Slice('blocks'), layer] if blocks else []), 1, ratio, pages], shared=room + rows * 8)
    return make


SEARCH_4 = 'lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel'
LONG = (2816, 2300, 2751, 900, 1200, 513, 2100, 512, 0)
SEARCHES = [dict(keys=LONG), dict(keys=(512, 3, 500, 100, 7)), dict(keys=(2816,) * 5, rising=True, layer=8), dict(keys=(700, 2799, 2799, 2800, 1, 2, 3, 4, 2049), ratio=1)]
test('search_4', cases=SEARCHES, flips=16)(search('search_4', 4, 41472, SEARCH_4))
# The C++ kernel for eight rows loses keys here, but for short rows. One warp counts new keys while another still reads whether to merge. So the longer rows are compared with those that the kernel for four rows finds.
test('search_8', cases=[dict(keys=(640, 600, 513, 577, 640, 512, 3, 576, 620)), SEARCHES[1], *(dict(it, four=True) for it in SEARCHES)], flips=16)(search('search_8', 8, 49664, 'lctx_csa2_indexer_prefill_mxf4_kernel<1,8>'))
test('search_pairs', cases=SEARCHES, flips=16)(search('search_pairs', 8, 82944, 'lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel', 512, False))

# ---------------------------------------------------------------- bounded_keys.rs
def clustered(rng, keys, ratio, pages, rows, whole=1 << 20):
    """Rows of one slot in each block of `rows`. The keys of a page are near one another, and few pages are near a query, as in a text."""
    m = len(keys); slots = np.repeat(rng.integers(0, 4, m), rows)[:m]; b = index(rng, keys, ratio, slots, pages); n = len(b['keys'])
    codes = np.repeat(raw(rng, (n, 1, 64)), 64, 1); codes ^= np.where(rng.random(codes.shape) < 0.15, rng.choice([1, 16, 17], codes.shape), 0).astype(np.uint8); b['keys'][:, :4096] = codes.reshape(n, -1)
    b['keys'][:, 4096:] = np.repeat(scales(rng, (n, 1, 4), 112, 116), 64, 1).reshape(n, -1); hot = rng.random(n) < 0.05; b['keys'][hot, 4096:] += 2; b['keys'][3, 4096 + 21] = 255; b['weights'] = np.abs(b['weights'])
    return dict(b, tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32)), slots


def centers(rng, pages): n = (pages + 63) // 64; return dict(centers=junk(rng, (n, 4352), np.uint8), low=junk(rng, n * 64, np.float32), high=junk(rng, n * 64, np.float32))


# The C++ declares this array as bytes, with no alignment, and stores 16 of them at a time.
ALIGNED = dict(sm_val=16, sm_sc=4)


def bound(b, slot, pages, total, most, first=0):
    grid = len(b['low']) - first; rest = [slot, 1, pages, total, most, first]
    return Call('csa2_build_page_certs_kernel', grid, 128, ['pages', 'keys', 'centers', 'low', 'high', *rest], aligned=ALIGNED), Call('bound_pages', grid, 128, [Slice('pages'), Slice('keys', len(b['keys'])), Slice('centers', len(b['centers'])), Slice('low'), Slice('high'), *rest])


@test('bound_pages', cases=[dict(most=48 * 64 - 7), dict(most=40 * 64, first=20), dict(most=48 * 64, bad=True)])
def _(rng, most, first=0, bad=False, pages=48):
    b, _ = clustered(rng, (most,), 1, pages, 1); b['pages'][2, 1, 5] = -1; b.update(centers(rng, pages))
    if bad: b['keys'][b['pages'][2, 1, 1:4], 4096 + 9] = 255; b['keys'][b['pages'][2, 1, 9], 4096:] = 254; b['keys'][b['pages'][2, 1, 10], 4096:] = 0; b['keys'][b['pages'][2, 1, 11], :4096] = 0
    return (b, *bound(b, 2, pages, (most + 63) // 64, most, first))


def bounded(name, rows, room, more, cpp, threads):
    def make(rng, keys, ratio=2, pages=48):
        m = len(keys); b, slots = clustered(rng, keys, ratio, pages, m); b.update(centers(rng, pages)); most = max(keys); grid = (m + rows - 1) // rows; ours = [Slice('centers', len(b['centers'])), Slice('low'), Slice('high'), Slice('tops'), Slice('n')]
        theirs = INDEX + ['centers', 'low', 'high', 'tops', 'n', *([None, None, m, 8] if rows == 4 else [m]), 1, ratio, pages, None]; first = bound(b, int(slots[0]), pages, (most + 63) // 64, most)
        return b, [first[0], Call(cpp, grid, threads, theirs, shared=room)], [first[1], Call(name, grid, threads, [*index_slices(b), *ours, 1, ratio, pages], shared=more)]
    return make


BOUNDED = [dict(keys=(2816, 2300, 2751, 900, 1200, 513, 2100, 512, 0)), dict(keys=(512, 3, 500, 100, 7)), dict(keys=(9000, 8900, 8191, 8192, 4097), pages=144, ratio=1), dict(keys=(67000, 66000, 65537, 67001, 1000, 66999), pages=1088)]
test('search_4_bounded', cases=BOUNDED, flips=12)(bounded('search_4_bounded', 4, 41472, 45264, 'csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel', 256))
test('search_pairs_bounded', cases=BOUNDED, flips=12)(bounded('search_pairs_bounded', 8, 89344, 95824, 'csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel', 512))

# ---------------------------------------------------------------- flash.rs
ENTRY = np.dtype([('codes', np.uint8, 256), ('scales', np.uint8, 32)])


def attention(rng, picked, heads=16, layers=2, wide=True, table=True, moved=True, found=True, pages=11, inline=False, compressed=True):
    """Rows with so many keys that the index picked, and how C++ and Rust name what they attend to. Some keys are near the query, so that the weights aren't all alike."""
    m = len(picked); total = 4 * 4 * pages; at = i32(*(300 + r for r in range(m))) if inline else np.resize(i32(500, 2, 126, 127, 128, 60, 100000), m); first = 298 if inline else -1; slots = i32(*([2] * m if inline else rng.integers(0, 4, m)))
    rows = m + 2; b = dict(queries=bf16(rng, (m, heads, 512), -5, 1), current=bf16(rng, (rows, 512), -5, 1), ring=bf16(rng, (4, layers, 128, 512), -5, 1), before=np.where(rng.random((m, 128)) < 0.2, rng.integers(0, rows, (m, 128)), -1).astype(np.int32))
    entries = np.zeros(total * 64, ENTRY); entries['codes'] = junk(rng, (total * 64, 256), np.uint8); entries['scales'] = rng.integers(0x18, 0x34, (total * 64, 32)); entries['scales'][5] = 0; entries['scales'][9] = 0x7E; b['entries'] = entries
    b['pages'] = np.where(rng.random((4, 4, pages)) < 0.1, -1, rng.permutation(total).reshape(4, 4, pages)).astype(np.int32); b['tops'] = np.where(rng.random((m, 512)) < 0.05, -1, rng.integers(0, pages * 64, (m, 512))).astype(np.int32); b['n'] = i32(*picked)
    b['slots'] = slots; b['at'] = at; page = np.take_along_axis(b['pages'][slots, 1], np.maximum(b['tops'], 0) >> 6, 1); b['found'] = np.where((b['tops'] < 0) | (page < 0), -1, page << 6 | b['tops'] & 63).astype(np.int32)
    b['moves'] = i32(1, 0, 3, 2); w, sink, sinks = weights(rng, 'sink', heads + 6, wide); b.update(w, speeds=speeds(), codes=junk(rng, (m, heads, 512), np.uint8), scales=junk(rng, (m, heads, 16), np.uint8))
    maybe = lambda yes, name: (name if yes else None, Slice(name, None if yes else 0)); (t, t2), (f, f2), (v, v2) = maybe(table, 'before'), maybe(found, 'found'), maybe(moved, 'moves')
    cpp = ['queries', 'current', 'ring', t, 'entries', None, 'pages', 'tops', 'n', f, 'slots', 'at', *sink, 'speeds', None, 'codes', 'scales']
    rust = [Slice('queries'), Slice('current'), Slice('ring'), t2, first, Slice('entries', len(entries)), Slice('pages'), Slice('tops'), Slice('n'), f2, Slice('slots'), Slice('at'), v2, *sinks, Slice('speeds'), Slice('codes', m * heads * 32), Slice('scales', m * heads)]
    return b, cpp, rust, [m, heads, 6, 1, layers, *((1, 2) if compressed else (-1, 0)), pages], [heads, 6, 1, layers, 1 if compressed else 4, pages], [first, v]


ROOT = float(np.float32(512 ** -0.5)); PARTED = dict(picked=(512, 5, 0, 200), splits=3); MANY = dict(picked=(77, 3, 0), splits=12, wide=False, found=False); ALONE = dict(picked=(70, 100), splits=1, table=False, moved=False, inline=True); BARE = dict(picked=(0, 0), splits=1, compressed=False)


def attend(name, per, room, cpp):
    def make(rng, splits, **how):
        b, theirs, ours, a, c, last = attention(rng, **how); m, heads = a[:2]; b.update(parts=junk(rng, (m, heads, splits, 256), np.uint64), shares=junk(rng, (m, heads, splits, 2), np.float32)); grid = (splits + 1, heads // per, m + 1)
        return b, Call(f'lctx_csa2_flash_decode_cqsp_splitk_kernel<{cpp}, false>', grid, 128, [*theirs, 'parts', 'shares', ROOT, *a, splits, *last], shared=room), Call(name, (splits * (heads // per + 1), m + 1), 128, [*ours, Slice('parts'), Slice('shares'), ROOT, *c, splits], shared=room)
    return make


for per, room in (16, 50176), (8, 41856), (4, 37760):
    for shared, fine in (0, 0), (1, 0), (0, 1):
        if shared and per == 16: continue
        for early in 0, 1:
            flags = ', '.join(('true' if it else 'false') for it in (shared, early)); name = f'attend_{per}{"_shared" * shared}{"_fine" * fine}{"_early" * early}'
            test(name, cases=[PARTED, MANY, ALONE, BARE] if not early else [PARTED, ALONE], flips=0 if early else 16)(attend(name, per, room, f'{"true" if fine else "false"}, {per}, {flags}'))


@test('attend_16_whole', fused='ptxas 13.5.79 leaves the products apart: the machine code has an FADD before each of the 12 MUFU.EX2, as attend_16 has', cases=[dict(picked=(512, 5, 0, 200)), dict(picked=(70, 100), wide=False, table=False, inline=True)], flips=0)
def _(rng, **how):
    b, theirs, ours, a, c, last = attention(rng, found=False, moved=False, **how); m, heads = a[:2]; b.update(none=np.zeros(1, np.uint64)); theirs = [it for k, it in enumerate(theirs) if k not in (5, 9)]
    return b, Call('rt_csa2_swa_flash_attn_cqsp_v2_kernel<16>', (heads // 16, m + 1), 128, [*theirs, ROOT, *a, *last], shared=50176), Call('attend_16', (heads // 16, m + 1), 128, [*ours, Slice('none', 0), Slice('none', 0), ROOT, *c, 1], shared=50176)


UNUSED = 'the sums that no test runs are in the copy of the end for a launch without 8-bit outputs, where nothing is turned, and which the port leaves out'


def attend_in_turn(name, per, fine):
    def make(rng, **how):
        b, theirs, ours, a, c, last = attention(rng, **how); m, heads = a[:2]; grid = (1, heads // per, m + 1); room = per * 64 * 16 + 32768 + 1664 + per * 4096
        return b, Call(f'lctx_csa2_flash_decode_cqsp_serial3_kernel<{"true" if fine else "false"}, {per}>', grid, 128, [*theirs, ROOT, *a, *last], shared=room), Call(name, grid[1:], 128, [*ours, ROOT, *c], shared=room - 768)
    return make


for per in 8, 4:
    for fine in 0, 1:
        name = f'attend_{per}_in_turn{"_fine" * fine}'; test(name, pairs=UNUSED if per == 4 else None, cases=[dict(picked=(512, 5, 0, 200, 1)), dict(picked=(77, 3), wide=False, found=False), dict(picked=(70, 100), table=False, moved=False, inline=True), dict(picked=(0, 0), compressed=False)], flips=16)(attend_in_turn(name, per, fine))


def join(name, cpp):
    def make(rng, splits, put, m=5, heads=3, layers=2):
        parts = floats(rng, (m, heads, splits, 512), -6, 2); shares = np.stack([rng.uniform(-9, 3, (m, heads, splits)), rng.uniform(0.5, 40, (m, heads, splits))], -1).astype(np.float32); shares[rng.random((m, heads, splits)) < 0.2] = -np.inf, 0; shares[1, 1] = -np.inf, 0; shares[0, 0, 0] = 3000, 0
        b = dict(parts=parts, shares=shares, at=i32(500, 2, 1048575, 127, 128), speeds=speeds(), codes=junk(rng, (m, heads, 512), np.uint8), scales=junk(rng, (m, heads, 16), np.uint8), current=bf16(rng, (m, 512)), ring=junk(rng, (4, layers, 128, 512), np.uint16), slots=i32(3, 0, 1, 2, 1)); parts[2, 1] = 0
        rest = ['current', 'ring', 'slots'] if put else [None] * 3; grid = (heads + 1, m + 1)
        return b, Call(cpp, grid, 128, ['parts', 'shares', None, m, heads, splits, 'at', 'speeds', 'codes', 'scales', *rest, 1, layers]), Call(name, grid, 128, [Slice('parts'), Slice('shares'), Slice('at'), Slice('speeds'), Slice('codes', m * heads * 128), Slice('scales'), Slice('current'), Slice('ring', 4 * layers * 128 * 128), Slice('slots', None if put else 0), 1, layers, heads, splits])
    return make


test('join_splits', cases=[dict(splits=3, put=True), dict(splits=12, put=False), dict(splits=32, put=True)])(join('join_splits', 'lctx_csa2_flash_split_merge_kernel'))
test('join_splits_early', cases=[dict(splits=2, put=True), dict(splits=24, put=False)])(join('join_splits_early', 'lctx_csa2_flash_split_merge_pdl_kernel<true>'))

# ---------------------------------------------------------------- projections.rs
def matrix(rng, rows, k):
    """A matrix in e4m3 with a scale for each 32 codes of a row. One row is zeros."""
    codes = fp8(rng, (rows, k)); codes[rows // 2] = 0; return codes, scales(rng, (rows, k // 32))


def right_matrix(rng, rows, k):
    """The same with a scale for each 32 by 32 codes."""
    return fp8(rng, (rows, k)), scales(rng, (rows // 32, k // 32))


def named(**pairs): return {k: v for name, (codes, by) in pairs.items() for k, v in ((name, codes), (f'{name}_by', by))}


TWICE = [dict(m=130, k=64), dict(m=77, k=128, n=128, n2=32), dict(m=1040, k=192, n=32, n2=64), dict(m=5, k=320), dict(m=129, k=256), dict(m=128, k=576)]


def twice(name, cpp):
    def make(rng, m, k, n=160, n2=96):
        b = dict(**named(a=matrix(rng, m, k), w=right_matrix(rng, n, k), d=right_matrix(rng, n2, k)), out=junk(rng, (m, n), np.uint16), more=junk(rng, (m, n2), np.uint16)); up = lambda x: (x + 127) // 128
        rust = [Slice('a'), Slice('a_by'), Slice('w'), Slice('w_by'), Slice('out', m * n // 8), Slice('d'), Slice('d_by'), Slice('more', m * n2 // 8), m, n, n2, k // 64]
        if cpp: return b, Call(cpp, (up(n) + up(n2), up(m)), 256, ['a', 'a_by', 'w', 'w_by', 'out', m, n, k, 0, 0, k, k, 0, n, 0, 0, None, None, 0, None, None, 'd', 'd_by', 'more', n2]), Call(name, (up(n) + up(n2), up(m)), 256, rust)
        args = Struct('12Q11i4x', 'a', 'a_by', 'w', 'w_by', 'd', 'd_by', 'out', 'more', None, None, None, None, m, n, n2, k, k, k // 32, 0, 0, 0, 0, 0)
        return b, Call(NARROW.format(0), (n + n2) // 32, 256, [args]), Call(name, (n + n2) // 32, 256, rust)
    return make


NARROW = 'rt_prefill_mxfp8_narrow_k64_s4_kernel<(ds41::prefill_attn_opt::NarrowOut){}>'
WIDE = 'rt_prefill_mxfp8_128x128_k64_s3_kernel<true, {}>'
SMALL = [dict(m=128, k=64), dict(m=77, k=128), dict(m=1, k=192), dict(m=33, k=256), dict(m=100, k=320), dict(m=17, k=576)]
test('project_twice', cases=TWICE)(twice('project_twice', WIDE.format('false, false, true, false')))
test('project_twice_narrow', cases=SMALL)(twice('project_twice_narrow', None))


@test('project_queries', cases=[dict(m=130, k=64), dict(m=70, k=256, n=1024), dict(m=1, k=192, n=544)])
def _(rng, m, k, n=512, first=64):
    b = dict(**named(a=matrix(rng, m, k), w=right_matrix(rng, first + n, k)), out=junk(rng, (m, n), np.uint16), at=np.resize(places(rng, 8), m), speeds=speeds()); grid = ((n + 127) // 128, (m + 127) // 128)
    return b, Call(WIDE.format('false, true, false, false'), grid, 256, ['a', 'a_by', 'w', 'w_by', 'out', m, n, k, first, 0, k, k, 0, n, 0, 0, None, None, 0, 'at', 'speeds', None, None, None, 0]), \
        Call('project_queries', grid, 256, [Slice('a'), Slice('a_by'), Slice('w'), Slice('w_by'), Slice('out', m * n // 8), Slice('at'), Slice('speeds'), n, k // 64, first])


def groups(name, cpp):
    def make(rng, m, k, n=None, count=3, first=64):
        """The wide kernel needs a multiple of 128 columns: without that some lanes of a warp would wait for the others."""
        n = n or (128 if cpp else 160)
        b = dict(**named(a=matrix(rng, m, k * count), w=right_matrix(rng, first + n * count, k)), codes=junk(rng, (m, n * count), np.uint8), scales=junk(rng, (m, n * count // 32), np.uint8)); b['a'][m // 3] = 0; step = k // 64
        ours = [Slice('a'), Slice('a_by'), Slice('w'), Slice('w_by'), Slice('codes', m * n * count // 4), Slice('scales'), m, *([n] if cpp else []), step, step * count, step, n * count, n, first, n]
        if cpp: grid = ((n + 127) // 128, (m + 127) // 128, count); return b, Call(cpp, grid, 256, ['a', 'a_by', 'w', 'w_by', None, m, n, k, first, 0, k, k * count, k, n * count, n, n, 'codes', 'scales', 0, None, None, None, None, None, 0]), Call(name, (grid[0] * grid[1], count), 256, ours)
        args = Struct('12Q11i4x', 'a', 'a_by', 'w', 'w_by', None, None, None, None, 'codes', 'scales', None, None, m, n, 0, k, k * count, k * count // 32, k, n * count, n, first, n)
        return b, Call(NARROW.format(1), (n // 32, 1, count), 256, [args]), Call(name, (n // 32, count), 256, ours)
    return make


test('project_groups', cases=[dict(m=130, k=64), dict(m=77, k=128, n=256), dict(m=1040, k=192, count=1), dict(m=5, k=320)])(groups('project_groups', WIDE.format('true, false, false, false')))
test('project_groups_narrow', cases=SMALL)(groups('project_groups_narrow', None))


def shared_expert(name, cpp):
    def make(rng, m, k, n=128, wider=0):
        """The wide kernel needs a multiple of 64 columns. The scales make the sums as large as those of the model, so that the gate isn't always open or shut."""
        a, a_by = matrix(rng, m, k + wider); near = lambda it: (it[0], np.clip(it[1], 117, 122)); up = lambda x, y: (x + y - 1) // y; a_by = np.clip(a_by, 112, 117)
        b = dict(**named(a=(a, a_by), w=near(right_matrix(rng, n, k)), d=near(right_matrix(rng, n, k))), codes=junk(rng, (m, n), np.uint8), scales=junk(rng, (m, n // 32), np.uint8)); stride = (k + wider, (k + wider) // 32)
        ours = [Slice('a'), Slice('a_by'), Slice('w'), Slice('w_by'), Slice('d'), Slice('d_by'), Slice('codes', m * n // (16 if cpp else 4)), Slice('scales')]; last = [m, n, k // 64, stride[0] // 64, stride[1] // 2]
        if cpp: grid = (up(n, 64), up(m, 128)); return b, Call(cpp, grid, 256, ['a', 'a_by', 'w', 'w_by', 'd', 'd_by', 'codes', 'scales', m, n, k, *(stride if wider else (0, 0))]), Call(name, grid, 256, [*ours, *last])
        b.update(pairs=junk(rng, (128, n), np.uint16), arrivals=np.zeros(n // 32, np.uint32)); args = Struct('12Q11i4x', 'a', 'a_by', 'w', 'w_by', 'd', 'd_by', None, None, 'codes', 'scales', 'pairs', 'arrivals', m, n, 0, k, *stride, 0, 0, 0, 0, 0)
        return b, Call(NARROW.format(2), n // 16, 256, [args]), Call(name, n // 16, 256, [*ours, Slice('pairs', 64 * n), Slice('arrivals'), *last])
    return make


test('project_shared', cases=[dict(m=130, k=64), dict(m=77, k=128, wider=64), dict(m=1040, k=192, n=64), dict(m=5, k=320, n=192), dict(m=33, k=576)])(shared_expert('project_shared', 'rt_prefill_shared_w1w3_128x64_k64_s3_kernel'))
test('project_shared_narrow', handover='The last block to add to `arrivals` goes on, and its atomic is acquire and release', cases=[*SMALL, dict(m=60, k=128, n=96, wider=64)])(shared_expert('project_shared_narrow', None))


def router(name, out, how):
    def make(rng, m, k, n=384, high=1):
        b = dict(a=bf16(rng, (m, k), -6, high), w=bf16(rng, (n, k), -6, high), out=junk(rng, (m, n), np.uint16 if out else np.uint32)); grid = ((n + 127) // 128, (m + 63) // 64)
        return b, Call(f'rt_prefill_bf16_64x128_k64_opt_kernel<{"true" if out else "false"}, {how}, false, false>', grid, 256, ['a', 'w', 'out', m, n, k, 0.7, None, Struct('5Qi4x', *[None] * 5, 0)]), Call(name, grid, 256, [Slice('a'), Slice('w'), Slice('out', m * n // 2), m, n, k // 64, *([] if how else [0.7])])
    return make


ROUTED = [dict(m=130, k=64), dict(m=3, k=128, n=130), dict(m=64, k=320, high=2)]
test('project_scores', cases=ROUTED)(router('project_scores', False, 2))
test('project_wide', cases=ROUTED)(router('project_wide', False, 0))
test('project_narrow', cases=ROUTED)(router('project_narrow', True, 0))


@test('project_scores_of_norm', cases=[dict(m=70), dict(m=33, apart=False), dict(m=5, together=False)])
def _(rng, m, apart=True, together=True, stride=HIDDEN + 192):
    b = dict(a=bf16(rng, (m, HIDDEN), -9, 1), w=bf16(rng, (384, HIDDEN), -9, -3), out=junk(rng, (m, 384), np.uint32), weight=bf16(rng, HIDDEN, -2, 1), by=np.abs(floats(rng, m, -1, 2, 0)), codes=junk(rng, (m, HIDDEN), np.uint8), scales=junk(rng, (m, HIDDEN // 32), np.uint8), rows=junk(rng, (m, stride), np.uint8)); b['a'][m // 2, :640] = 0; grid = (3, (m + 63) // 64)
    norm = Struct('5Qi4x', 'weight', 'by', 'codes' if apart else None, 'scales' if apart else None, 'rows' if together else None, stride)
    return b, Call('rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, true, false>', grid, 256, ['a', 'w', 'out', m, 384, HIDDEN, 1.0, None, norm]), \
        Call('project_scores_of_norm', grid, 256, [Slice('a'), Slice('w'), Slice('out', m * 192), Slice('weight'), Slice('by'), Slice('codes', m * 640 * apart), Slice('scales', None if apart else 0), Slice('rows', m * stride // 8 * together), stride])
# ---------------------------------------------------------------- flash_tiles.rs
APART = 'ptxas 13.5.79 leaves the products apart: the machine code has an FADD before each exponential'
TILED = [dict(picked=(512, 5, 0, 200)), dict(picked=(77, 3), wide=False, table=False, inline=True), dict(picked=(0, 40), splits=8, heads=32), dict(picked=(0, 0), splits=2, compressed=False), dict(picked=(300, 9, 130), splits=16, moved=False)]


def in_tiles(rng, splits=1, **how):
    b, theirs, ours, a, c, last = attention(rng, found=False, **how); m, heads = a[:2]; grid = (splits, heads // 16, m + 1)
    b.update(out=junk(rng, (m, heads, 512), np.uint16), parts=junk(rng, (m, heads, splits, 256), np.uint64), shares=junk(rng, (m, heads, splits, 2), np.float32)); places = theirs[:4] + [None] + theirs[6:9] + theirs[10:14]
    return b, Call('rt_csa2_swa_flash_attn_tc_kernel', grid, 256, [*places, 'out', 'parts', 'shares', ROOT, *a, splits, 'entries', *last]), Call('attend_in_tiles', (splits * (heads // 16 + 1), m + 1), 256, [*ours[:9], *ours[10:15], Slice('out', m * heads * 256), Slice('parts'), Slice('shares'), ROOT, *c, splits])


test('attend_in_tiles', cases=TILED, flips=16, fused=APART)(in_tiles)


@test('join_tiles', cases=[dict(splits=2), dict(splits=16)])
def _(rng, splits, m=5, heads=3):
    """Parts of a row's attention, of which some have no keys."""
    parts = floats(rng, (m, heads, splits, 512), -6, 2); shares = np.stack([rng.uniform(-9, 3, (m, heads, splits)), rng.uniform(0.5, 40, (m, heads, splits))], -1).astype(np.float32); shares[rng.random((m, heads, splits)) < 0.2] = -np.inf, 0; shares[:, :, 0] = 1, 1; shares[0, 0, 1] = 300, 2; parts[2, 1] = 0
    b = dict(parts=parts, shares=shares, at=i32(500, 2, 1048575, 127, 128), speeds=speeds(), codes=junk(rng, (m, heads, 512), np.uint8), scales=junk(rng, (m, heads, 16), np.uint8)); grid = (heads + 1, m + 1)
    return b, Call('rt_csa2_flash_split_merge_kernel', grid, 256, ['parts', 'shares', None, m, heads, splits, 'at', 'speeds', 'codes', 'scales']), Call('join_tiles', grid, 256, [Slice('parts'), Slice('shares'), Slice('at'), Slice('speeds'), Slice('codes', m * heads * 256), Slice('scales'), heads, splits])


@test('attend_alone', cases=[dict(picked=(60, 5, 0)), dict(picked=(33, 3), wide=False, table=False, inline=True), dict(picked=(0, 0), compressed=False), dict(picked=(40, 9), store=True, moved=False)], fused=APART)
def _(rng, store=False, **how):
    b, theirs, ours, a, c, last = attention(rng, heads=6, found=False, **how); m, heads = a[:2]; b.update(out=junk(rng, (m, heads, 512), np.uint16), shadow=bf16(rng, (len(b['entries']) if store else 1, 512), -5, 1)); grid = ((heads + 3) // 4, m + 1)
    return b, Call('rt_csa2_swa_flash_attn_kernel', grid, (32, 4), [*theirs[:4], 'shadow' if store else None, *('entries', 'pages', 'tops', 'n'), *theirs[10:14], 'out', ROOT, *a, *last]), Call('attend_alone', grid, (32, 4), [*ours[:5], Slice('shadow', None if store else 0), *ours[5:9], *ours[10:15], Slice('out'), ROOT, *c])

# ---------------------------------------------------------------- wide_keys.rs
def wide_index(rng, keys, ratio, slots, pages, packed):
    """The same with queries in bf16, and keys in bf16 or packed."""
    b = index(rng, keys, ratio, slots, pages, low=0.9); m = len(keys); b['queries'] = bf16(rng, (m, 32, 128), -5, 1); b['queries'][m // 2, 3] = 0; n = len(b['keys']); b['wide'] = bf16(rng, (1 if packed else n, 64, 128), -5, 1)
    b.update(tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), picks=np.array([rng.permutation(max(2048, max(keys) // 8))[:2048] for _ in keys], np.int32), blocks=junk(rng, m, np.int32)); names = ['queries', 'weights', 'slots', 'positions', 'pages']
    return b, [*names, None if packed else 'wide', 'keys' if packed else None], [*[Slice(k) for k in names], Slice('wide', 0 if packed else n), Slice('keys', n if packed else 0)]


@test('search_wide_4', cases=[dict(keys=LONG, packed=False), dict(keys=(512, 3, 500, 100, 7), packed=False), dict(keys=(700, 2799, 2799, 2800, 1, 2, 3, 4, 2049), ratio=1, packed=True, layer=8)], flips=16)
def _(rng, keys, packed, ratio=2, layer=20, pages=48):
    m = len(keys); b, cpp, rust = wide_index(rng, keys, ratio, np.repeat(rng.integers(0, 4, m), 4)[:m], pages, packed); grid = (m + 3) // 4
    return b, Call('rt_csa2_indexer_q4_tc_kernel', grid, 256, [*cpp, 'tops', 'n', None, 'blocks', m, layer, 1, ratio, pages], shared=49664), Call('search_wide_4', grid, 256, [*rust, Slice('tops'), Slice('n'), Slice('blocks'), layer, 1, ratio, pages], shared=49696)


PARTS = [dict(keys=LONG, packed=False), dict(keys=(2800, 512, 700, 1), packed=True, ratio=1, splits=3), dict(keys=(2600, 513), packed=False, splits=24), dict(keys=(17000, 16384, 16383, 600, 20000), packed=True, layer=24, pages=320)]


def in_parts(rng, keys, packed, ratio=2, layer=20, pages=48, splits=1):
    m = len(keys); b, cpp, rust = wide_index(rng, keys, ratio, rng.integers(0, 4, m), pages, packed); names = ['scores', 'found', 'counts']
    b.update(scores=junk(rng, (m, splits, 512), np.float32), found=junk(rng, (m, splits, 512), np.int32), counts=junk(rng, (m, splits), np.int32))
    if layer > 20: b['blocks'][:] = np.resize(i32(90, 300, 90, 90, 0), m)
    return b, Call('rt_csa2_indexer_tc_kernel', (splits, m), 256, [*cpp, 'tops', 'n', 'picks', 'blocks', *names, m, layer, 1, ratio, pages, splits], shared=40960), Call('search_wide', (splits, m), 256, [*rust, Slice('tops'), Slice('n'), Slice('picks'), Slice('blocks'), *map(Slice, names), layer, 1, ratio, pages, splits], shared=49808)


test('search_wide', cases=PARTS, flips=16)(in_parts)


def some_parts(rng, sizes, m=4, keys=9000):
    """Sorted parts of rows, that are a bit smaller where the C++ kernel would go wrong, see below."""
    scores, found, counts = np.zeros((m, len(sizes), 512), np.float32), np.full((m, len(sizes), 512), -1, np.int32), np.zeros((m, len(sizes)), np.int32); scores[:] = -np.inf
    for row in range(m):
        taken = rng.permutation(keys); all_, held, worst = [], 0, (np.inf, 1 << 30)
        for part, size in enumerate(sizes):
            if held + size > 512: worst = sorted(all_)[:512][-1] if len(all_) >= 512 else worst; held = 0
            elif held + 2 * size > 512: size = (512 - held) // 2
            some = sorted((-round(float(rng.normal()), 1), int(taken[part * 512 + i])) for i in range(size)); all_ += some; held += sum(x < worst for x in some); counts[row, part] = size
            for i, (score, key) in enumerate(some): scores[row, part, i], found[row, part, i] = -score, key
    return dict(scores=scores, found=found, counts=counts, positions=i32(*rng.integers(2 * keys, 2 * keys + 900, m)), tops=junk(rng, (m, 512), np.int32), n=junk(rng, m, np.int32), blocks=junk(rng, m, np.int32))


@test('join_wide', cases=[*(dict(sizes=x) for x in ((200, 512, 512, 30, 0, 512), (0, 64, 100, 90, 512, 7), (256, 512, 300, 512), (90, 60))), *PARTS[1:3]], flips=16)
def _(rng, sizes=None, layer=20, ratio=2, **how):
    """The C++ kernel reads how many keys a list has after others may have added to it. So it goes wrong where a part fits, and twice the part doesn't. For such parts the result is that of the C++ search in one part."""
    names = ['scores', 'found', 'counts', 'positions', 'tops', 'n', 'blocks']
    def join(m, splits): return Call('join_wide', m, 256, [*map(Slice, names), layer, ratio, splits])
    if sizes: b = some_parts(rng, sizes); m, splits = b['counts'].shape; return b, Call('rt_csa2_indexer_split_merge_kernel', m, 256, [*names[:6], None, 'blocks', m, layer, ratio, splits]), join(m, splits)
    state = rng.bit_generator.state; b, _, ours = in_parts(rng, layer=layer, ratio=ratio, **how); m, splits = b['counts'].shape; rng.bit_generator.state = state; _, theirs, _ = in_parts(rng, layer=layer, ratio=ratio, **{**how, 'splits': 1})
    return b, theirs, [ours, join(m, splits)], names[:3]


def scores_wide(name, packed):
    def make(rng, keys, splits, ratio=2, layer=20, pages=48, stride=2900):
        m = len(keys); b, cpp, rust = wide_index(rng, keys, ratio, rng.integers(0, 4, m), pages, packed); names = ['scores', 'bins', 'tops', 'n', 'blocks']; b.update(scores=junk(rng, (m, stride), np.uint32), bins=rng.integers(0, 9, (m, 2048)).astype(np.uint32))
        b['pages'][:, 1, 3] = -1; rust = rust[:5] + [rust[6 if packed else 5]]; rest = [layer, 1, ratio, pages, splits, stride]; grid = (splits, m)
        return b, Call(f'lctx_csa2_indexer_mq_splitk_score_kernel<1, 512, {"true" if packed else "false"}>', grid, 256, [*cpp, *names, m, *rest, 0, 1, 0], shared=36992), Call(name, grid, 256, [*rust, *map(Slice, names), *rest], shared=36992)
    return make


for packed in 0, 1: test(f'score_wide{"_packed" * packed}', cases=[dict(keys=(2816, 700, 512, 3, 2301), splits=3), dict(keys=(2801, 513), splits=48, ratio=1, layer=8)], flips=16)(scores_wide(f'score_wide{"_packed" * packed}', packed))


if __name__ == '__main__': main('attention')
