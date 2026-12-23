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


if __name__ == '__main__': main('attention')
