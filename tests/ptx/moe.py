"""The dense layers and the MoE, kernels/moe."""
import os, ptx, sys
from inputs import *
from ptx import TESTS, At, Call, Slice, Struct, expects, fixed, main, spared
from ring import OPS, UNSET, Ring, counters

TESTS.clear()  # Those of the ring run with their own crate.
ONLY_STRANGE = sys.argv[1:2] == ['strange']  # moe.py strange [NAME...] runs each case once, with such inputs, and spoils nothing.


def test(name, module='runtime', cases=({},), **how):
    """`ptx.test` with one more case: the first one, with infinities and the like among its inputs. The kernels have to agree on these too."""
    def keep(make):
        def some(rng, strange=False, **sizes):
            if strange: STRANGE.append(np.random.default_rng(5))
            try:
                with np.errstate(all='ignore' if strange else 'warn'): return make(rng, **sizes)
            finally: STRANGE.clear()
        its = [it | dict(strange=True) for it in cases]
        ptx.test(name, module, **how | (dict(cases=its, seeds=1, flips=0) if ONLY_STRANGE else dict(cases=[*cases, its[0]])))(some); return make
    return keep


DTYPE = dict(F32=0, BF16=1)


def port(b, name, grid, block, args, memory=0, early=False, only=None, **sizes):
    """A call of a Rust kernel. A slice gets its true length: the PTX doesn't tell the size of an output's elements, so that `Slice` alone would
    count bytes. `sizes` has the bytes of an element where they aren't those of the numpy array, as for rows of u128. `memory` is the dynamic shared one. The groups of a grid of three
    dimensions are below each other in the one of the Rust kernel, and `early` runs the kernel's twin that starts before the last one has ended."""
    for it in args:
        if isinstance(it, Slice) and it.length is None: it.length = b[it.name].nbytes // sizes.get(it.name, b[it.name].itemsize)
    if isinstance(grid, tuple) and len(grid) == 3: grid = (grid[0], grid[1] * grid[2])
    return Call(name + '_early' * bool(early), grid, block, args, shared=memory, only=only)


EMPTY = [None, 0]


def either(name, kind):
    """The arguments for the two slices of an array that may be of bf16 or f32."""
    return [Slice(name), *EMPTY] if kind == 'BF16' else [*EMPTY, Slice(name)]



def other(name, kind):
    """The same for a kernel whose first slice is the one of f32."""
    return either(name, 'F32' if kind == 'BF16' else 'BF16')


# ---------------------------------------------------------------- linear.rs
KINDS = dict(plain=('false, 0', np.float32), bf16=('true, 0', np.uint16), chance=('false, 2', np.float32), index=('false, 3', np.float32))


def dense(rust, cpp, kind, block, tile, cases, inner=HIDDEN, **how):
    """A dense layer whose blocks have `tile` rows and columns of the result. `cases` are rows and columns."""
    first, out = KINDS[kind]
    @test(rust, cases=[dict(m=m, n=n) for m, n in cases], **how)
    def _(rng, m, n):
        b = dict(x=bf16(rng, (m, inner), -9, 2), w=bf16(rng, (n, inner), -9, 1), y=junk(rng, (m, n), out)); grid = (-(-n // tile[1]), -(-m // tile[0]))
        return b, Call(f'{cpp[0]}<{first}, {cpp[1]}>', grid, block, ['x', 'w', 'y', m, n, inner, 0.75, None]), port(b, rust, grid, block, [Slice('x'), Slice('w'), Slice('y'), m, n, 0.75], x=16, w=16)


for kind in ('plain', 'bf16', 'chance', 'index'):
    end = '' if kind == 'plain' else f'_{kind}'; small, large = 'rt_linear_bf16_mma_smallm_kernel', 'rt_linear_bf16_mma_large_kernel'
    dense(f'linear_32x32{end}', (large, '32, 32, 2, 4'), kind, 256, (32, 32), [(37, 40), (5, 31)], flips=12)
    if kind == 'index': continue
    dense(f'linear_small{end}', (small, '64, 256'), kind, 256, (16, 64), [(16, 70), (3, 64), (21, 9)], flips=12)
    dense(f'linear_one_warp{end}', (small, '8, 32'), kind, 32, (16, 8), [(21, 13), (3, 8)], flips=12)
    dense(f'linear_64x128{end}', (large, '64, 128, 4, 2'), kind, 256, (64, 128), [(70, 131), (9, 60)], flips=12)
    dense(f'linear_128x128{end}', (large, '128, 128, 4, 2'), kind, 256, (128, 128), [(131, 130), (90, 77)], flips=12)
    for most, exact in ((1, 'true'), (4, 'false'), (6, 'true'), (8, 'false')):
        dense(f'linear_{most}_rows{end}' if most > 1 else f'linear_row{end}', ('rt_linear_bf16_gemv_multi_kernel', f'{most}, {exact}'), kind, (32, 4), (most, 4), [(most, 9)] + ([(most // 2 + 1, 4)] if exact == 'false' else []), flips=12)


for rows, warps, threads in ((16, 1, 128), (32, 2, 128), (64, 4, 128), (96, 6, 192), (128, 8, 256)):
    for kind in ('plain', 'bf16', 'chance'):
        dense(f'decode_{rows}' + ('' if kind == 'plain' else f'_{kind}'), ('rt_linear_bf16_tc_decode_kernel', f'{warps}'), kind, threads, (rows, 8), [(rows - 5, 13), (3, 8)], seeds=1, flips=12)


@test('linear_any', cases=[dict(kind='BF16'), dict(kind='F32')])
def _(rng, kind, m=2, n=6):
    b = dict(x=bf16(rng, (m, HIDDEN), -9, 2), w=bf16(rng, (n, HIDDEN), -9, 1) if kind == 'BF16' else floats(rng, (n, HIDDEN), -9, 1), y=junk(rng, (m, n), np.float32))
    return b, Call('rt_linear_dense_kernel<false>', (2, m), (32, 4), ['x', 'w', DTYPE[kind], 'y', m, n, HIDDEN, 0.75]), port(b, 'linear_any', (2, m), (32, 4), [Slice('x'), *either('w', kind), Slice('y'), m, n, 0.75], x=16, w=16 if kind == 'BF16' else 4)


@test('linear_any_bf16')
def _(rng, m=3, n=5):
    b = dict(x=bf16(rng, (m, HIDDEN), -9, 2), w=bf16(rng, (n, HIDDEN), -9, 1), y=junk(rng, (m, n), np.uint16))
    return b, Call('rt_linear_dense_kernel<true>', (2, m), (32, 4), ['x', 'w', DTYPE['BF16'], 'y', m, n, HIDDEN, 0.75]), port(b, 'linear_any_bf16', (2, m), (32, 4), [Slice('x'), Slice('w'), *EMPTY, Slice('y'), m, n, 0.75], x=16, w=16)


# ---------------------------------------------------------------- coded.rs
def coded(rust, cpp, block, tile, m, n, k, seeds=1, flips=16, groups=1, last=None, codes=False, **how):
    """A layer of codes: some groups of `m` rows times `n` columns, with rows of weights before and after them."""
    wide = 'bf16' in rust; name = f"rt_linear_mxfp8_{cpp[0]}_kernel<{'true' if wide or codes else 'false'}{cpp[1]}>"
    @test(rust, seeds=seeds, flips=flips, **how)
    def _(rng):
        few = 'coded_one' in rust; before, left, groups_ = 32, 64, 1 if few else groups
        x_stride, w_columns, w_rows = k * groups_, k + 128, before + n * groups_ + 32; y_stride = n * groups_ + (0 if few else 32)
        b = dict(x=fp8(rng, (m, x_stride)), xs=scales(rng, (m, x_stride // 32)), w=fp8(rng, (w_rows, w_columns)), ws=scales(rng, (w_rows // 32, w_columns // 32)))
        first = ['x', 'xs', 'w', 'ws']; grid = (-(-n // tile[1]), -(-m // tile[0]), groups_); inner = [k // 32, before, left // 32, w_columns // 32]
        if codes: b |= dict(c=junk(rng, (m, y_stride), np.uint8), cs=junk(rng, (m, y_stride // 32), np.uint8)); out, end, mine = None, ['c', 'cs', False], ['c', 'cs']
        else: b |= dict(y=junk(rng, (m, y_stride), np.uint16 if wide else np.float32)); out, end, mine = 'y', [] if last is None else [None, None, last], ['y']
        strides = [] if few else [y_stride, n, n]; ours = [] if few else [x_stride // 32, k // 32]
        theirs = [] if few else [x_stride, k]
        return (b, Call(name, grid, block, [*first, out, m, n, k, before, left, w_columns, *theirs, *strides, *end]),
                port(b, rust, grid, block, [*map(Slice, first), *map(Slice, mine), m, n, *inner, *ours, *strides, *([last] if last is not None and not wide and not codes else [])], x=16, w=16, c=4, **({'y': 16} if 'tiled' in cpp[0] else {'y': 4} if 'smallm' in cpp[0] else {})))


for end in ('', '_bf16'):
    coded(f'coded_one{end}', ('gemv', ''), (32, 4), (1, 4), 3, 9, 1120)
    coded(f'coded_row{end}', ('gemv_multi', ', 1'), (32, 4), (1, 4), 1, 32, 640, groups=2)
    coded(f'coded_4_rows{end}', ('gemv_multi', ', 4'), (32, 4), (4, 4), 3, 32, 640, groups=2)
    coded(f'coded_8_rows{end}', ('gemv_multi', ', 8'), (32, 4), (8, 4), 7, 32, 640, groups=2)
    coded(f'coded_16x32{end}', ('mma_smallm', ', 32'), 128, (16, 32), 21, 64, 256, groups=2)
    coded(f'coded_16x64{end}', ('mma_smallm', ', 64'), 128, (16, 64), 13, 96, 256, groups=2)
    coded(f'coded_64x64{end}', ('mma_tiled', ', 64, 64, false'), 256, (64, 64), 70, 96, 256, groups=2, last=True)
    coded(f'coded_128x128{end}', ('mma_tiled', ', 128, 128, false'), 256, (128, 128), 140, 160, 320, last=False)
coded('coded_64x64_codes', ('mma_tiled', ', 64, 64, true'), 256, (64, 64), 70, 96, 256, groups=2, codes=True)
coded('coded_128x128_codes', ('mma_tiled', ', 128, 128, true'), 256, (128, 128), 140, 160, 320, codes=True)


def decode(rust, shape, m, n, k, groups=1, second=0):
    """A decode layer: `shape` has warps down and across, blocks of a step, and tiles of a warp. `second` are the columns of a second layer."""
    down, across, step, parts = shape; codes = 'codes' in rust; wide = 'bf16' in rust or codes or second; block = 32 * down * across; tile = (16 * down, 8 * across * parts)
    name = f"rt_linear_mxfp8_tc_decode_kernel<{'true' if wide else 'false'}, {down}, {across}, {step}, {parts}, {'true' if codes else 'false'}, {'true' if second else 'false'}>"
    @test(rust, seeds=1, flips=16)
    def _(rng):
        before, left, more = (0, 0, 0) if second else (32, 64, 32); x_stride, w_columns, w_rows = k * groups, k + 2 * left, before + n * groups + more; y_stride = n * groups + more
        b = dict(x=fp8(rng, (m, x_stride)), xs=scales(rng, (m, x_stride // 32)), w=fp8(rng, (w_rows, w_columns)), ws=scales(rng, (w_rows // 32, w_columns // 32))); first = ['x', 'xs', 'w', 'ws']
        grid = (-(-(n + second) // tile[1]), -(-m // tile[0]), groups); out, codes_, extra, mine, end = 'y', [None, None], [None, None, None, 0], ['y'], []
        if codes: b |= dict(c=junk(rng, (m, y_stride), np.uint8), cs=junk(rng, (m, y_stride // 32), np.uint8)); out, codes_, mine = None, ['c', 'cs'], ['c', 'cs']
        else: b['y'] = junk(rng, (m, y_stride), np.uint16 if wide else np.float32)
        if second: b |= dict(w2=fp8(rng, (second, k)), ws2=scales(rng, (second // 32, k // 32)), y2=junk(rng, (m, second), np.uint16)); extra = ['w2', 'ws2', 'y2', second]; mine = ['y', 'y2']; end = [Slice('w2'), Slice('ws2'), second]
        return b, Call(name, grid, block, [*first, out, m, n, k, before, left, w_columns, x_stride, k, y_stride, n, n, *codes_, *extra]), \
            port(b, rust, grid, block, [*map(Slice, first), *map(Slice, mine), m, n, k // 32, before, left // 32, w_columns // 32, x_stride // 32, k // 32, y_stride, n, n, *end], x=16, w=16, w2=16, y=4, y2=4, c=4)


# A last step with fewer blocks comes with 576 inner elements.
for name, shape, m, n in (('16x16', (1, 2, 8, 1), 11, 32), ('16x32', (1, 4, 8, 1), 16, 64), ('32x16', (2, 2, 8, 1), 21, 32), ('32x32', (2, 4, 8, 1), 32, 64), ('64x16', (4, 2, 8, 1), 100, 32), ('64x32', (4, 4, 4, 1), 81, 64),
                          ('96x16', (6, 2, 4, 1), 70, 32), ('96x32', (6, 2, 4, 2), 95, 64)):
    decode(f'decode_{name}', shape, m, n, 576, groups=2); decode(f'decode_{name}_bf16', shape, m, n, 1280)
    if name in ('16x32', '32x32', '64x32', '96x32'): decode(f'decode_{name}_codes', shape, m, n, 576 if name != '32x32' else 1280, groups=2)
    if name in ('16x16', '32x16', '64x32', '96x32'): decode(f'decode_{name}_two', shape, m, n, 1280 if name != '16x16' else 576, second=32)


# ---------------------------------------------------------------- router.rs
def gate(rng, m, kind='F32', bad=()):
    """The scores of rows and a bias. Some experts tie, and the rows `bad` have too few scores that are numbers."""
    scores = np.abs(floats(rng, (m, 384), -4, 1)); scores[:, 100:110] = scores[:, 200:210]; bias = floats(rng, 384, -6, -1); bias[200:210] = bias[100:110]
    for row in bad: scores[row, 3:] = np.nan
    return dict(scores=scores, bias=bias if kind == 'F32' else (bias.view(np.uint32) >> 16).astype(np.uint16))


def routed(rng, m):
    """Six experts for each row in the order of their ids, with weights. A third of the experts are popular."""
    chance = np.where(np.arange(384) % 3, 1.0, 9.0); ids = np.stack([np.sort(rng.choice(384, 6, False, chance / chance.sum())) for _ in range(m)]).astype(np.int32)
    weights = rng.uniform(0.05, 1, (m, 6)); return ids, (1.5 * weights / weights.sum(1, keepdims=True)).astype(np.float32)


def lists(rng, m, tiles=2048):
    """Places for the lists of the pairs."""
    n = 6 * m; word = np.uint32
    return dict(active=junk(rng, 384, word), starts=junk(rng, 385, word), rows=junk(rng, n, word), listed=junk(rng, n, np.float32), places=junk(rng, n, word), slots=junk(rng, n, np.uint8), actives=junk(rng, 1, word),
                tile_expert=junk(rng, tiles, word), tile_first=junk(rng, tiles, word), tiles=junk(rng, 1, word), work=junk(rng, 2, word))


LISTS = ['active', 'starts', 'rows', 'listed', 'places', 'slots', 'actives']; TILES = ['tile_expert', 'tile_first', 'tiles', 'work']


@test('score_experts', cases=[dict(kind='F32', n=9), dict(kind='BF16', n=4)])
def _(rng, kind, n, m=2):
    b = dict(x=bf16(rng, (m, HIDDEN), -9, 2), w=floats(rng, (n, HIDDEN), -9, 1) if kind == 'F32' else bf16(rng, (n, HIDDEN), -9, 1), y=junk(rng, (m, n), np.float32)); grid = ((n + 3) // 4, m)
    return b, Call('rt_router_scores_kernel', grid, (32, 4), ['x', 'w', DTYPE[kind], 'y', m, n, HIDDEN]), port(b, 'score_experts', grid, (32, 4), [Slice('x'), *other('w', kind), Slice('y'), m, n, HIDDEN])


@test('pick_experts', cases=[dict(kind='F32', stride=5376), dict(kind='BF16', stride=0), dict(kind='F32', stride=5328, images=True, bad=(1, 3)), dict(kind='BF16', stride=0, images=True)])
def _(rng, kind, stride, images=False, bad=(), m=5):
    b = gate(rng, m, kind, bad) | dict(ids=junk(rng, (m, 6), np.uint32), weights=junk(rng, (m, 6), np.float32)); pack, more, mine = [None, stride], [None, 0, None, 0, 1], [*EMPTY * 3, 0, 1]
    if stride: b['packed'] = junk(rng, (m, stride), np.uint8); pack = ['packed', stride]
    if images: b |= dict(other=gate(rng, 1, kind)['bias'], images=rng.integers(0, 2, 4 * m).astype(np.uint8)); more = ['other', DTYPE[kind], 'images', 2, 3]; mine = [*other('other', kind), Slice('images'), 2, 3]
    return b, Call('rt_router_topk6_canonical_kernel', m, 32, ['scores', 'bias', DTYPE[kind], 'ids', 'weights', m, *pack, *more]), \
        port(b, 'pick_experts', m, 32, [Slice('scores'), *other('bias', kind), Slice('ids'), Slice('weights'), m, *([Slice('packed', stride * m // 4)] if stride else EMPTY), stride // 4, *mine, *EMPTY])


@test('pick_and_list', cases=[dict(kind='F32', m=40, tile=3), dict(kind='BF16', m=3, tile=0), dict(kind='F32', m=14, tile=64, bad=(2, 13))])
def _(rng, kind, m, tile, bad=()):
    b = gate(rng, m, kind, bad) | dict(ids=junk(rng, (m, 6), np.uint32), weights=junk(rng, (m, 6), np.float32)) | lists(rng, m)
    return b, Call('rt_router_topk6_pack_csr_fused_kernel', 1, 384, ['scores', 'bias', DTYPE[kind], m, 'ids', 'weights', *LISTS, tile, *TILES]), \
        port(b, 'pick_and_list', 1, 384, [Slice('scores'), *other('bias', kind), m, Slice('ids'), Slice('weights'), *map(Slice, LISTS), tile, *map(Slice, TILES), *EMPTY])


@test('list_pairs', cases=[dict(m=127, tile=5), dict(m=2, tile=0)])
def _(rng, m, tile):
    ids, weights = routed(rng, m); b = dict(ids=ids, weights=weights) | lists(rng, m)
    return b, Call('rt_moe_pack_csr_kernel', 1, 384, ['ids', 'weights', m, *LISTS, tile, *TILES]), port(b, 'list_pairs', 1, 384, [Slice('ids'), Slice('weights'), m, *map(Slice, LISTS), tile, *map(Slice, TILES)])


@test('scatter_pairs', cases=[dict(m=300), dict(m=3)])
def _(rng, m):
    ids, weights = routed(rng, m); every = ids.ravel(); share = (len(every) + 47) // 48; counts = np.zeros((48, 384), int); np.add.at(counts, (np.arange(len(every)) // share, every), 1)
    first = np.cumsum(counts.T.ravel()).reshape(384, 48).T - counts; b = dict(ids=ids, weights=weights, first=first.astype(np.uint32)) | {k: v for k, v in lists(rng, m).items() if k in LISTS[2:6]}
    return b, Call('rt_moe_pack_csr_scatter_kernel', 48, 256, ['ids', 'weights', 6 * m, 'first', *LISTS[2:6]]), port(b, 'scatter_pairs', 48, 256, [Slice(k) for k in ('ids', 'weights', 'first', *LISTS[2:6])])


@test('split_experts', cases=[dict(room=4096, few=16), dict(room=20, few=0)])
def _(rng, room, few):
    active = 311; counts = np.where(rng.random(active) < 0.7, rng.integers(1, 20, active), rng.integers(1, 700, active)); starts = np.full(385, counts.sum()); starts[:active] = np.cumsum(counts) - counts; word = np.uint32
    b = dict(starts=starts.astype(np.int32), actives=i32(active), sparse=junk(rng, 384, word), sparses=junk(rng, 1, word), tile_expert=junk(rng, room, word), tile_first=junk(rng, room, word), tiles=junk(rng, 1, word), work=junk(rng, 1, word))
    outs = list(b)[2:]; return b, Call('rt_moe_split_sparse_dense_w1w3_kernel', 1, 384, ['starts', 'actives', few, 128, room, *outs]), port(b, 'split_experts', 1, 384, [Slice('starts'), Slice('actives'), few, 128, *map(Slice, outs)])


def route(name, most, exact, m):
    @test(name, seeds=1, flips=16, handover='the last block reads the scores after it has counted the others, and each counts once its scores are written')
    def _(rng):
        kind = 'BF16' if m == 3 else 'F32'; b = dict(x=bf16(rng, (m, HIDDEN), -9, 0), gate=bf16(rng, (384, HIDDEN), -9, 0), bias=gate(rng, 1, kind)['bias'], scores=junk(rng, (m, 384), np.float32), ids=junk(rng, (m, 6), np.uint32), weights=junk(rng, (m, 6), np.float32))
        b |= {k: v for k, v in lists(rng, m).items() if k in LISTS} | dict(work=np.zeros(32, np.uint32)); b['work'][:2] = 9; outs = ['scores', 'ids', 'weights', *LISTS]
        return b, Call(f'rt_router_gemv_topk6_csr_fused_kernel<{most}, {exact}>', 48, (32, 8), ['x', 'gate', 'bias', DTYPE[kind], *outs, 'work', m, HIDDEN]), \
            port(b, name, 48, (32, 8), [Slice('x'), Slice('gate'), *other('bias', kind), *map(Slice, outs), Slice('work', 32), m, *EMPTY], x=16, gate=16)


route('route_one_row', 1, 'true', 1); route('route_4_rows', 4, 'false', 3); route('route_6_rows', 6, 'true', 6); route('route_8_rows', 8, 'true', 8); route('route_to_8_rows', 8, 'false', 5)


# ---------------------------------------------------------------- experts.rs
def packed_rows(rng, rows, count):
    """Rows of `count` scales, each packed as a least one and one or two bits for each, or as plain bytes, and where each begins."""
    out, at = [], []
    for row in range(rows):
        kind = int(rng.integers(0, 3)); at.append(sum(map(len, out))); base = int(rng.integers(118, 129))
        if kind == 0: out.append(bytes([0]) + scales(rng, count).tobytes()); continue
        bits = np.packbits(rng.integers(0, 2, count * kind).astype(np.uint8), bitorder='little'); out.append(bytes([kind, base]) + bits.tobytes())
    return np.frombuffer(b''.join(out) + bytes(rng.integers(0, 256, 8, np.uint8)), np.uint8).copy(), np.array(at, np.uint32)


class Experts:
    """Rows and the six experts that each picks, listed by expert, and the experts' weights. Some experts share theirs, since a test needs only a few."""
    def __init__(self, rng, m, inner, width, pool=9, kinds=(False, True, True), odd=0, most=384):
        self.b, self.links, self.rng, self.kinds, self.m, self.inner, self.width = {}, {}, rng, kinds, m, inner, width
        ids = np.sort(rng.choice(most, pool, replace=False)); weight = 1 / (1 + rng.permutation(pool)) ** 1.3
        picks = np.array([np.sort(rng.choice(ids, 6, replace=False, p=weight / weight.sum())) for _ in range(m)])
        pairs = sorted((int(e), row, slot) for row in range(m) for slot, e in enumerate(picks[row])); active = sorted({e for e, _, _ in pairs}); self.n = len(active)
        starts = [sum(p[0] < e for p in pairs) for e in active] + [len(pairs)]; self.ids = [int(e) for e in ids]; self.odd = odd
        self.b |= dict(rows=np.array([p[1] for p in pairs], np.uint32), slots=np.array([p[2] for p in pairs], np.uint8), shares=rng.uniform(0.02, 1.5, len(pairs)).astype(np.float32),
                       starts=np.array(starts + [7] * (384 - self.n), np.uint32), active=np.array(active + [9999] * (384 - self.n), np.uint32), count=np.array([self.n], np.uint32))

    def table(self, name, parts, sizes, size, missing=()):
        """Pointers to an array for each expert in the first 384 numbers of `name_of`, as C++ has them. Then once more with lengths in elements of `size` bytes, for Rust. It is one buffer so that the check of early reads compares both."""
        of = np.zeros(3 * 384, np.uint64); self.b |= {name: fixed(parts), name + '_of': fixed(of)}; links = self.links[name + '_of'] = {}
        starts = np.concatenate([[0], np.cumsum(sizes)])
        for k, e in enumerate(self.ids):
            which = k % len(sizes)
            if which in missing: continue
            of[385 + 2 * e] = sizes[which] // size; links[8 * e] = links[3072 + 16 * e] = (name, int(starts[which]))

    def layer(self, w, s, o, rows, columns):
        """The weights of a layer, and its scales, packed or not."""
        blobs, offsets = [], []; count = columns // 32
        for packed in self.kinds:
            blob, at = packed_rows(self.rng, rows, count) if packed else (np.concatenate([scales(self.rng, rows * count), np.zeros(self.odd, np.uint8)]), np.zeros(0, np.uint32))
            blobs.append(np.concatenate([blob, np.zeros(-len(blob) % 16, np.uint8)])); offsets.append(at)
        self.table(w, raw(self.rng, (len(self.kinds), rows * columns // 2)), [rows * columns // 2] * len(self.kinds), 16)
        self.table(s, np.concatenate(blobs), [len(it) for it in blobs], 1)
        starts = np.cumsum([0] + [len(it) for it in blobs]); self.b[s + '_starts'] = np.concatenate([np.full(len(at), start) for at, start in zip(offsets, starts)] + [np.zeros(0)]).astype(np.uint32)
        self.table(o, np.concatenate([*offsets, np.zeros(1, np.uint32)]), [it.nbytes for it in offsets], 4, [k for k, it in enumerate(self.kinds) if not it])

    def tables(self, *names):
        """The tables' arguments for C++, and those for Rust."""
        return [n + '_of' for n in names], [Slice(n + '_of', 384, 3072) for n in names]


class Sink:
    """Where the sums go: nowhere else (0), or into the ring's send buffer in one piece (1) or in two waves (2)."""
    def __init__(self, rng, mode, m, width, split=64, status=1, **how):
        self.mode = mode; self.b, self.links = {}, {}
        if not mode: self.cpp, self.rust = Struct('QQQIIiiI4x', None, None, None, 0, 0, m, 0, 0), [*EMPTY * 4, 0, 0, m, 0]; return
        r = Ring(rng, send=max(4 * m * width, 4 * m * HIDDEN if mode == 2 else 0), receive=64, aux=64, **how); self.b = r.buffers(waves=counters(20) if mode == 1 else counters(22, 23)); self.links = dict(state=r.links); op, flags = OPS['sum'], 5
        if mode == 2: r.write(r.state, 192, r.seq); r.write(r.state, 200, r.slot(r.seq), OPS['two'], m, dtype=np.uint32)
        self.cpp = Struct('QQQIIiiI4x', 'control', 'state', 'waves', op, flags, m, split if mode == 2 else 0, mode); self.rust = [Slice('control', 1), Slice('state', 1), Slice('waves', 1), Slice('slab'), op, flags, m, split if mode == 2 else 0]


def up(rust, cpp, cases, early=False, **how):
    """The first layers: `cpp` has the kernel's name for a mode, and with PDL. With `early` it runs together with the last layer."""
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 16} | how)
    def _(rng, m, grid=5, pdl=False, inner=96, mode=0, sink={}, **more):
        it = Experts(rng, m, inner, HIDDEN, **more); pairs = 6 * m; b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32))); to = Sink(rng, mode, m, 64, **sink)
        it.layer('w1', 's1', 'o1', inner, HIDDEN); it.layer('w3', 's3', 'o3', inner, HIDDEN); b |= it.b | to.b
        b |= dict(codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8), counts=np.zeros(784, np.uint32)); theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3')
        return b, Call(cpp(mode, pdl), grid, 128, ['x', 'xs', 'rows', 'shares', 'starts', 'active', *theirs, 'codes', 'scales', HIDDEN, inner, 'count', 'counts', to.cpp]), \
            port(b, rust, grid, 128, [Slice('x'), Slice('xs'), Slice('rows'), Slice('shares'), Slice('starts'), Slice('active'), *mine, Slice('codes'), Slice('scales'), inner, Slice('count'), Slice('counts'), mode, *to.rust], early=pdl, x=16, xs=16), (), it.links | to.links


def flag(it): return 'true' if it else 'false'


# Eight rows or fewer, more than 16 for an expert, and experts of all sizes. The ring has a free buffer, none, or has failed.
RINGS = [dict(m=2, mode=1), dict(m=2, mode=2, pdl=True), dict(m=1, mode=1, sink=dict(fault=2)), dict(m=1, mode=2, sink=dict(fault=2)), dict(m=1, mode=1, sink=dict(failed=1)), dict(m=1, mode=2, sink=dict(failed=1))]
for name, shape, few in ('up_16', '{}, false, false', 19), ('up_full', '{}, false, false', 19), ('up_8', '{}, true, false', 8), ('up_mixed', '{}, false, true', 19):
    up(name, lambda mode, pdl, name=name, shape=shape: f"rt_moe_decode_w1w3_lpt_kernel<{flag(name == 'up_full')}, {flag(pdl)}, {shape.format(mode)}>", [dict(m=few, **dict(pool=38) if few == 8 else {}), dict(m=3, pdl=True)] + [it for it in RINGS if few > 8 or it['mode'] == 1])
for name, general in ('up_early_8', False), ('up_early', True):
    up(name, lambda mode, pdl, general=general: f'rt_moe_decode_w1w3_lpt_redasync_kernel<{mode}, {flag(general)}, {flag(general)}>', [dict(m=19 if general else 8, **{} if general else dict(pool=38)), dict(m=3)] + [it | dict(pdl=False) for it in RINGS], early=True)


COUNTED = 'who reads what other blocks wrote for a row has first counted it in `arrived`, with acquire and release: all six pairs, or in turns the one before'


def down(rust, cpp, cases, inner=576, early=False, **how):
    """The last layer: `cpp` has the kernel's name for a mode. With `early` the first ones run at the same time, and `late` experts never get done.
    Then a block may stop before it reads anything, so there all experts have the same `kinds` of scales."""
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 16, 'handover': COUNTED} | how)
    def _(rng, m, mode=0, grid=5, width=128, described=False, shared=True, status=1, late=0, failed=0, spins=3, sink={}, **more):
        it = Experts(rng, m, inner, width, **more); pairs = 6 * m; b = it.b | dict(codes=fp8(rng, (pairs, inner)), scales=scales(rng, (pairs, inner // 32))); to = Sink(rng, mode, m, width, **sink)
        it.layer('w', 's', 'o', width, inner); b |= it.b | to.b
        if described: describe(b)
        else: del b['s_starts']
        counts = np.array([3, 0, 0, 0, 1, status, 7, failed if early else 7] + [18 if early else 9] * 384 + [9] * 392, np.uint32); counts[16:16 + late] = 17
        b |= dict(pairs=junk(rng, (pairs, width), np.float32), sums=junk(rng, (m, width), np.float32), arrived=np.zeros((m, width // 64), np.uint32), counts=counts); bad = late or failed or early and mode and status != 1
        if shared: b['shared'] = floats(rng, (m, width))
        theirs, mine = it.tables('w', 's', 'o')
        return b, Call(cpp(mode), grid, 128, ['codes', 'scales', 'starts', 'active', 'count', *theirs[:2], Struct('QB7x', theirs[2], described), 'rows', 'slots', 'shared' if shared else None, 'pairs', 'sums', 'arrived', 'counts', width, to.cpp, *([spins] if early else [])]), \
            port(b, rust, grid, 128, [Slice('codes'), Slice('scales'), Slice('starts'), Slice('active'), Slice('count'), *mine, described, Slice('rows'), Slice('slots'), *([Slice('shared')] if shared else EMPTY), Slice('pairs'), Slice('sums'), Slice('arrived'), Slice('counts'), width, mode, *to.rust, *([spins] if early else [])],
                 codes=16, shared=16, pairs=16, sums=16), ('pairs', 'slab') if bad else (), it.links | to.links


def describe(b):
    """Puts packed rows of a least scale and a bit for each into their offsets, as `inline_w2::pack` does."""
    for link in range(len(b['o']) - 1):
        blob = b['s'][int(b['s_starts'][link]) + int(b['o'][link]):]; bits = int(blob[2]) | int(blob[3]) << 8 | (int(blob[4]) & 3) << 16
        b['o'][link] = int(blob[1]) << 18 | bits if blob[0] == 1 else 1 << 31 | int(b['o'][link])
    del b['s_starts']


def through(most, few, k=576, modes=(1, 2)):
    """Cases with many rows and with few, and those of a ring that has a buffer or none."""
    return [dict(m=most, described=k == 576), dict(m=few, shared=False, width=64)] + [it for mode in modes for it in (dict(m=few, mode=mode, width=192), dict(m=2, mode=mode, status=2))]


for name, k, way, c1, sizes in (('down_16', 576, 'false, false, false', 'false, false', (19, 3)), ('down_8', 576, 'false, false, false', 'true, false', (8, 3)), ('down_mixed', 576, 'false, false, false', 'false, true', (19, 3)),
                                ('down_32', 576, 'false, true, false', 'false, false', (40, 3)), ('down_32_mixed', 576, 'false, true, false', 'false, true', (40, 3)), ('down_full', 576, 'true, true, false', 'false, false', (40, 3)),
                                ('turns_16', 576, 'false, false, true', 'false, false', (19, 3)), ('turns_32', 576, 'false, true, true', 'false, false', (40, 3)), ('turns_full', 576, 'true, true, true', 'false, false', (40, 3))):
    down(name, lambda mode, k=k, way=way, c1=c1: f'rt_moe_decode_w2_lpt_kernel<{k}, {way}, {mode}, {c1}>', through(*sizes, k, (1,) if name == 'down_8' else (1, 2)), inner=k)
for name, way, sizes in ('down_early_8', 'false, false', (8, 3)), ('down_early_16', 'true, false', (19, 3)), ('down_early_32', 'true, true', (40, 3)):
    down(name, lambda mode, way=way: f'rt_moe_decode_w2_lpt_redasync_kernel<{mode}, {way}, 576, {way.split(",")[0]}>', through(*sizes) + [dict(m=2, late=2, kinds=(True,)), dict(m=2, failed=1)] + [dict(m=2, mode=mode) | more for mode in (1, 2) for more in (dict(status=0), dict(sink=dict(fault=2)), dict(late=2, kinds=(True,), sink=dict(fault=2)))], early=True)


READY = 'who reads an expert\'s codes has first seen it in `counts`, with acquire and release. ' + COUNTED


def both(rust, cpp, cases, inner=576, **how):
    """All three layers in one kernel: `cpp` has the kernel's name for a mode, and with PDL. The last `thieves` blocks may begin with the last layer early."""
    @test(rust, cases=cases, seeds=1, flips=4, handover=READY, **how)
    def _(rng, m, grid=6, mode=0, pdl=False, width=HIDDEN, described=False, shared=True, status=1, least=0, thieves=0, pool=6, sink={}):
        it = Experts(rng, m, inner, width, pool=pool, kinds=(False, True)); pairs = 6 * m; to = Sink(rng, mode, m, width, **sink)
        it.layer('w1', 's1', 'o1', inner, HIDDEN); it.layer('w3', 's3', 'o3', inner, HIDDEN); it.layer('w2', 's2', 'o2', width, inner); b = it.b | to.b
        if described: describe({k: b[k + '2'] for k in 'so'} | dict(s_starts=b.pop('s2_starts')))
        counts = np.zeros(784, np.uint32); counts[4:6] = (1, status) if mode else 0
        b |= dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32)), codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8), pairs=junk(rng, (pairs, width), np.float32), sums=junk(rng, (m, width), np.float32), arrived=np.zeros((m, width // 64), np.uint32), counts=counts)
        if shared: b['shared'] = floats(rng, (m, width))
        theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3', 'w2', 's2', 'o2'); first = ['x', 'xs', 'rows', 'shares', 'slots', 'starts', 'active', 'count']
        return b, Call(cpp(mode, pdl), grid, 128, [*first, *theirs[:8], Struct('QB7x', theirs[8], described), 'codes', 'scales', 'shared' if shared else None, 'pairs', 'sums', 'arrived', 'counts', width, inner, None, least, thieves, to.cpp]), \
            port(b, rust, grid, 128, [*map(Slice, first), *mine, described, Slice('codes'), Slice('scales'), *([Slice('shared')] if shared else EMPTY), Slice('pairs'), Slice('sums'), Slice('arrived'), Slice('counts'), width, least, thieves, mode, *to.rust], early=pdl,
                 x=16, xs=16, shared=16, pairs=16, sums=16), ('pairs',) if mode and status != 1 else (), it.links | to.links


for name, k, shape, c1, modes, most in (('both_16', 576, 'false, false', None, (0, 1, 2), 11), ('both_32', 576, 'false, true', None, (0, 1, 2), 19), ('both_full', 576, 'true, true', None, (0, 1, 2), 19), ('both_8_down', 576, 'false, false', 'false, true', (0, 1), 8),
                                        ('both_8_up', 576, 'false, false', 'true, false', (0, 1), 8), ('both_8', 576, 'false, false', 'true, true', (0, 1), 8)):
    for end, turn in (('', 'false'), ('_in_turn', 'true')):
        if c1 and end: continue
        both(name + end, lambda mode, pdl, k=k, shape=shape, turn=turn, c1=c1: f'rt_moe_decode_lpt_fused_kernel<{k}, {shape}, {flag(pdl)}, {turn}, {mode}, {c1 or "false, false"}>',
             [dict(m=most, described=k == 576, least=2, thieves=2, pdl=True)] + [dict(m=2, mode=mode, shared=mode != 1, pdl=mode == 1, least=1, thieves=3) for mode in modes] + ([dict(m=2, mode=1, status=2)] if name == 'both_16' else []), inner=k)


# ---------------------------------------------------------------- beside.rs
LAST = 'who reads what other blocks wrote has counted all of them in `arrived` before, with acquire and release'


@test('score_and_gate', cases=[dict(m=1), dict(m=8, pdl=True)], seeds=1, flips=16, handover=LAST)
def _(rng, m, pdl=False, inner=576):
    b = dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), plain=bf16(rng, (m, HIDDEN), -9, 2), gate=bf16(rng, (384, HIDDEN), -9, 1), gu=junk(rng, (2 * m, inner), np.float32), arrived=np.zeros(18, np.uint32),
             codes=junk(rng, (m, inner), np.uint8), scales=junk(rng, (m, 18), np.uint8), scores=junk(rng, (m, 384), np.float32)) | {f'w{k}': fp8(rng, (inner, HIDDEN)) for k in (1, 3)} | {f's{k}': scales(rng, (18, 160), 112, 126) for k in (1, 3)}
    names = ['x', 'xs', 'w1', 's1', 'w3', 's3', 'gu', 'arrived', 'codes', 'scales', 'plain', 'gate', 'scores']
    return b, Call(f'router_shared_ldg256<{flag(pdl)}>', 192, 128, [*names, m]), port(b, 'score_and_gate', 192, 128, [*map(Slice, names), m], early=pdl, x=16, w1=16, w3=16, plain=16, gate=16)


@test('prefetch_two', cases=[dict(), dict(normal=True), dict(bulk=(True, False)), dict(bulk=(True, True), normal=True, off=5), dict(sizes=(77, 0)), dict(sizes=(3, 50000), bulk=(True, True), off=9), dict(pause=8)], hints=True)
def _(rng, sizes=(300000, 40001), bulk=(False, False), normal=False, off=0, pause=0, grid=2):
    b = dict(a=raw(rng, sizes[0] + 16), b=raw(rng, sizes[1] + 16)); a, c = At('a', off), At('b', off) if sizes[1] else None
    return b, Call('p20b_attn_window_l2pf_kernel<128>', grid, 128, [a, sizes[0], c, sizes[1], pause, *bulk, normal, None]), Call('prefetch_two', grid, 128, [Slice('a', sizes[0], off), Slice('b', sizes[1], off), pause, *bulk, normal])


# ---------------------------------------------------------------- certified.rs
KEPT = ['bounds', 'kept', 'chosen', 'choices']


def coded_gate(rng, sure=1.0):
    """The router's weights as integers of 8 bits with their scales, and how far a sum can be off: the more `sure`, the less."""
    w = floats(rng, (384, HIDDEN), -9, 0); scale = np.abs(w).max(1) / np.float32(127); codes = np.clip(np.rint(w / scale[:, None]), -127, 127)
    return dict(codes=codes.astype(np.int8), scale=scale, error=((np.linalg.norm(w - codes * scale[:, None], axis=1) + 2e-4 * np.linalg.norm(w, axis=1)) / sure).astype(np.float32))


def bounded(rng, m, kind, bad=(), sure=1.0):
    """What the router's first pass reads and writes. The rows `bad` have an element that is no number, and so have some weights."""
    x = bf16(rng, (m, HIDDEN), -12, -3); b = coded_gate(rng, sure) | dict(bias=gate(rng, 1, kind)['bias'], bounds=junk(rng, (m, 384), np.uint32), kept=junk(rng, (m, 12), np.uint32), chosen=junk(rng, 384, np.uint32), choices=junk(rng, 1, np.uint32), arrived=np.zeros(2, np.uint32))
    # Every third expert has a sum far below zero in one of the rows. Its score is as small as the margin for rounding, so that the margin's own rounding shows.
    size = (x.astype(np.uint32) << 16).view(np.float32)[np.arange(128) % m]; b['codes'][::3] = np.where(size > 0, -1, 1) * rng.integers(30, 100, size.shape)
    b['scale'][::3] = rng.uniform(14, 30, 128) / -(size * b['codes'][::3]).sum(1); b['bias'][::3] = 0
    for row in bad: x[row, 1234] = 0x7f80 + row
    if bad: b['error'][[5, 300]] = np.inf
    return b | dict(plain=x)


@test('code_gate', cases=[dict()])
def _(rng, experts=5):
    w = bf16(rng, (experts, HIDDEN), -14, 0); w[1] = 0; w[2, 4000] = 0x7f80; w[3, 17] = 0xffc1
    b = dict(w=w, codes=junk(rng, (experts, HIDDEN), np.int8), scale=junk(rng, experts, np.float32), error=junk(rng, experts, np.float32))
    return b, Call('p20d_build_cert_int8_router_kernel', experts + 1, 256, [*b, experts, HIDDEN]), port(b, 'code_gate', experts + 1, 256, [*map(Slice, b), experts, HIDDEN])


def bound(rust, cpp, blocks, cases):
    @test(rust, cases=cases, seeds=1, flips=16, handover=LAST)
    def _(rng, m, kind='BF16', bad=(), sure=20.0, pdl=False):
        b = bounded(rng, m, kind, bad, sure); first = ['plain', 'codes', 'scale', 'error']
        return b, Call(f'{cpp}, {flag(pdl)}>', blocks, 128, [*first, 'bias', DTYPE[kind], *KEPT, 'arrived', m, HIDDEN]), \
            port(b, rust, blocks, 128, [*map(Slice, first), *other('bias', kind), *map(Slice, KEPT), Slice('arrived'), *([m] if m > 1 else [])], early=pdl, plain=16, codes=16)


bound('bound_row', 'p20d_cert_router_screen_gemv_96cta_kernel<1, true', 96, [dict(m=1), dict(m=1, kind='F32', pdl=True, sure=1.0), dict(m=1, bad=(0,))])
for most, step in ((8, 32), (16, 32), (32, 16)):
    bound(f'bound_{most}_rows', f'p20d_cert_router_screen_standalone_kernel<{most}, {step}', 48, [dict(m=most, pdl=True), dict(m=most * 3 // 4 - 1, kind='F32', bad=(1, 4))])


@test('bound_and_gate_16', cases=[dict(m=16, pdl=True), dict(m=11, bad=(2,))], seeds=1, flips=16, handover=LAST)
@test('bound_and_gate_8', cases=[dict(m=8, pdl=True), dict(m=3, bad=(2,))], seeds=1, flips=16, handover=LAST)
def _(rng, m, bad=(), pdl=False, inner=576):
    most = 16 if m > 8 else 8
    b = bounded(rng, m, 'BF16', bad, 20.0) | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), gu=junk(rng, (2 * m, inner), np.float32), gated=np.zeros(18, np.uint32), coded=junk(rng, (m, inner), np.uint8), scales=junk(rng, (m, 18), np.uint8))
    b |= {f'w{k}': fp8(rng, (inner, HIDDEN)) for k in (1, 3)} | {f's{k}': scales(rng, (18, 160), 112, 126) for k in (1, 3)}
    first = ['x', 'xs', 'w1', 's1', 'w3', 's3', 'gu', 'gated', 'coded', 'scales']; then = ['plain', 'codes', 'scale', 'error']
    return b, Call(f'p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel<{"16, 8, 3" if most == 16 else "8, 16, 2"}, {flag(pdl)}>', 192, 128, [*first, inner, *then, 'bias', 1, *KEPT, 'arrived', m, HIDDEN]), \
        port(b, f'bound_and_gate_{most}', 192, 128, [*map(Slice, first), *map(Slice, then), *other('bias', 'BF16'), *map(Slice, KEPT), Slice('arrived'), m], early=pdl, x=16, w1=16, w3=16, plain=16, codes=16)


def rescore(rust, cpp, cases):
    @test(rust, cases=cases, seeds=1, flips=16, handover=LAST)
    def _(rng, m, pool, kind='BF16', bad=(), pdl=False):
        some = np.sort(rng.choice(384, pool, False)); kept = np.zeros((m, 384), bool)
        for row in kept: row[some[rng.random(pool) < 0.7] if pool > 12 else some] = True
        kept[0, some] = True; x = bf16(rng, (m, HIDDEN), -9, 0); x[list(bad), 77] = 0x7fc0; chosen = junk(rng, 384, np.uint32); chosen[:pool] = some; word = np.uint32
        b = dict(x=x, gate=bf16(rng, (384, HIDDEN), -9, 0), bias=gate(rng, 1, kind)['bias'], kept=np.packbits(kept, axis=1, bitorder='little').view(word), chosen=chosen, choices=np.array([pool], word), scores=junk(rng, (m, 384), np.float32),
                 ids=junk(rng, (m, 6), word), weights=junk(rng, (m, 6), np.float32)) | {k: v for k, v in lists(rng, m).items() if k in LISTS} | dict(work=np.full(2, 9, word), arrived=np.zeros(2, word))
        then = ['kept', 'chosen', 'choices', 'scores', 'ids', 'weights', *LISTS, 'work', 'arrived']
        return b, Call(f'p20d_cert_router_rescore_topk6_csr_kernel<{cpp}, {flag(pdl)}>', 48, 256, ['x', 'gate', 'bias', DTYPE[kind], *then, m, HIDDEN]), \
            port(b, rust, 48, 256, [Slice('x'), Slice('gate'), *other('bias', kind), *map(Slice, then), m, *EMPTY], early=pdl, x=16, gate=16)


rescore('rescore_row', '1, 1024, 8, 2', [dict(m=1, pool=7, pdl=True), dict(m=1, pool=30, kind='F32'), dict(m=1, pool=384, bad=(0,))])
rescore('rescore_8_rows', '8, 512, 8, 2', [dict(m=8, pool=8), dict(m=5, pool=23, pdl=True, kind='F32'), dict(m=7, pool=110, bad=(3,))])
rescore('rescore_16_rows', '16, 256, 8, 2', [dict(m=16, pool=31, bad=(9,)), dict(m=11, pool=384, pdl=True)])
rescore('rescore_32_rows', '32, 256, 8, 2', [dict(m=32, pool=29, pdl=True), dict(m=21, pool=200, kind='F32')])


# ---------------------------------------------------------------- packed.rs
def squeezed(rng, n, k, kind=1, paired=True, few=0.1):
    """Weights as `z2b::encode` packs them, but random: signs and mantissas, the choice of each exponent, and the extra ones, of which there are a part of `few`, or for each eight rows a part of their own. No weight is a NaN."""
    rows, count = n // 8, k // 64; first = [count // 2 * g // 4 * 2 for g in range(4)] + [count]; shape = rows, count, 32, 16
    if np.ndim(few): choice = np.where(rng.random(shape) < np.resize(few, rows)[:, None, None, None], 3, rng.choice(3, shape, p=[0.6, 0.3, 0.1]))
    else: choice = rng.choice(4, shape, p=[(1 - few) * 0.6, (1 - few) * 0.3, (1 - few) * 0.1, few])
    words = [-(-int((choice[r, first[g]:first[g + 1]] == 3).sum()) // 8) for r in range(rows) for g in range(4)]; starts = np.concatenate([[0], np.cumsum(words)]).astype(np.uint32)
    panels = junk(rng, (rows, count, 96), np.uint32); panels[..., 64:] = (choice.astype(np.uint32) << 2 * np.arange(16, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    if paired:
        two = panels[:, :count // 2 * 2].reshape(rows, count // 2, 2, 96); near = two[..., :64].reshape(rows, -1, 2, 32, 2).transpose(0, 1, 3, 2, 4); codes = two[..., 64:].transpose(0, 1, 3, 2)
        panels[:, :count // 2 * 2] = np.concatenate([near.reshape(rows, -1, 128), codes.reshape(rows, -1, 64)], -1).reshape(rows, -1, 96)
    extra = (rng.integers(0, 15, (max(1, int(starts[-1])), 8)).astype(np.uint32) << 4 * np.arange(8, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    small = [scales(rng, (n // 32, 2 * count)), scales(rng, (n, 2 * count)), junk(rng, (n, count), np.uint8)][kind - 1]
    return dict(panels=panels, extra=extra, starts=starts, small=small, bases=rng.integers(112, 120, n).astype(np.uint8), most=max(int(starts[4 * r + 4] - starts[4 * r]) for r in range(rows)))


FREQUENT = 7 | 6 << 8 | 8 << 16
SMALL, LARGE, CIRCLE = 648, 1608, 256


class Out:
    """Where a projection leaves its results. `how` is None for the output only, `direct`, `waves`, `quarters`, or `count` for waves without the ring."""
    def __init__(self, rng, how, m, width, **ring):
        self.how, self.b, self.links = how, {}, {}; form = 'QQQIII?3x'
        if not how: self.cpp, self.rust = Struct(form, None, None, None, 0, 0, 0, False), [*EMPTY * 4, 0, 0, 0, False]; return
        r = Ring(rng, send=max(4 * m * width, 4 * m * HIDDEN if how in ('waves', 'quarters') else 0), receive=64, aux=64, **ring); self.b = r.buffers(waves=counters(*dict(direct=(20,), count=range(4, 8)).get(how, range(16, 20)))); self.links = dict(state=r.links)
        layout, op, flags, direct = ['', 'waves', 'quarters'].index(how) if how in ('waves', 'quarters') else 0, OPS['sum'], 5, how == 'direct'
        if how == 'count': self.b = dict(waves=self.b['waves']); self.links = {}; self.cpp, self.rust = Struct(form, None, None, 'waves', 0, 0, 0, False), [*EMPTY * 2, Slice('waves', 1), *EMPTY, 0, 0, 0, False]; return
        r.write(r.state, 192, r.seq); r.write(r.state, 200, r.slot(r.seq), OPS['two'], m, dtype=np.uint32)
        self.cpp = Struct(form, 'control', 'state', 'waves', layout, op, flags, direct); self.rust = [Slice('control', 1), Slice('state', 1), Slice('waves', 1), Slice('slab'), layout, op, flags, direct]


def layer(rng, m, n, k, groups, kind, paired, few, room, bf16, out, stride=0, **ring):
    """The buffers of a layer with packed weights, and the arguments that its kernels have in common: those of C++, of Rust before the output, and of Rust behind it."""
    w = squeezed(rng, n * groups, k, kind, paired, few); most = w.pop('most'); assert room == CIRCLE or most + 8 <= room, most
    b = dict(x=fp8(rng, (m, k * groups)), xs=scales(rng, (m, k * groups // 32))) | w; stride = stride or n * groups; to = Out(rng, out, m, stride, **ring); b |= to.b | dict(y=junk(rng, (m, stride), np.uint16 if bf16 else np.uint32))
    view = Struct('QQQQQIIIIIII4x', 'panels', 'extra', 'starts', 'bases', 'small', FREQUENT, n * groups, k, kind, int(paired), 0, 0); shape = [m, n, k * groups, k, stride, n]
    return b, ['x', 'xs', view, 'y', *shape], [Slice('x'), Slice('xs'), Slice('panels'), Slice('extra'), Slice('starts'), Slice('bases'), Slice('small'), FREQUENT, k, kind, paired, Slice('y', b['y'].nbytes // 4), bf16, *shape], to


SENT = 'the blocks are counted with acquire and release, and the last one sends or resets'


def few(rust, cases):
    @test(rust, cases=cases, seeds=1, flips=16, handover=SENT)
    def _(rng, m, n=32, k=512, groups=1, room=SMALL, kind=1, paired=True, few=0.08, bf16=False, early=False, out=None, form=None, **more):
        b, cpp, mine, to = layer(rng, m, n, k, groups, kind, paired, few, room, bf16, out, **more); form = form or 2
        name = f'z2b_mxfp8_decode_seq16_kernel<{flag(bf16)}, 1, true, {flag(early)}, {[SMALL, LARGE, CIRCLE].index(room)}, {form}>'; grid = (n // 8, 1, groups)
        return b, Call(name, grid, 32, [*cpp, to.cpp, None, None, 0]), port(b, rust, grid, 32, [*mine, room, room == CIRCLE, *to.rust], early=early, memory=4 * room, x=4), ('slab',) if out and more else (), to.links


FAST = [dict(m=5, early=True), dict(m=8, bf16=True, groups=2, few=0.03), dict(m=3, k=1024, few=0.15, room=LARGE), dict(m=2, n=5120, k=128, out='direct', early=True), dict(m=1, n=5120, k=128, out='waves'), dict(m=3, n=5120, k=128, out='quarters'), dict(m=2, n=5120, k=128, out='count')]
few('few_8', FAST)


def many(rust, cpp, rows, warps, cases, even=True):
    """The decoders whose warps share the rows. `cpp` makes the name of what the original has for a case. `turn` is the length of a head whose pairs turn, `codes` asks for codes, and `flagged` for a flag at the end."""
    @test(rust, cases=cases, seeds=1, flips=16, handover=SENT)
    def _(rng, m, n=64, k=512, groups=1, room=SMALL, kind=1, paired=True, few=0.08, bf16=False, early=False, out=None, form=None, turn=0, codes=False, flagged=False, **more):
        b, theirs, mine, to = layer(rng, m, n, k, groups, kind, paired, few, room, bf16, out, **more); grid = (-(-n // (8 * warps)), -(-m // rows), groups)
        name, order = cpp(bf16=bf16, room=room, early=early, form=form or (2 if even else int(paired)), odd=k // 64 % 2 == 1, turn=turn)
        ends, tails = dict(turns=[None, None], codes=[None, None], flags=[None, None]), [EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY]
        if turn: b |= dict(positions=rng.integers(0, 300000, m).astype(np.int32), frequencies=(10000.0 ** (-np.arange(32) / 32)).astype(np.float32)); ends['turns'] = ['positions', 'frequencies']; tails[:2] = [Slice('positions')], [Slice('frequencies')]
        if codes: del b['y']; theirs[3] = None; mine[11] = None; mine.insert(12, 0); b |= dict(codes=junk(rng, (m, n * groups), np.uint8), code_scales=junk(rng, (m, n * groups // 32), np.uint8)); ends['codes'] = ['codes', 'code_scales']; tails[2:4] = [Slice('codes')], [Slice('code_scales')]
        if flagged: b |= dict(arrived=np.zeros(1, np.uint32), flag=np.zeros(1, np.uint32)); ends['flags'] = ['arrived', 'flag']; tails[4:] = [Slice('arrived')], [Slice('flag')]
        last = [it for tail in tails[2:] for it in tail]
        return b, Call(name, grid, 32 * warps, [*theirs, *order(to.cpp, turn, ends)]), port(b, rust, grid, 32 * warps, [*mine, room, room == CIRCLE, *to.rust, *tails[0], *tails[1], turn, *last], early=early, memory=4 * room * warps, x=16, codes=4), ('slab',) if out and more else (), to.links


def wide(warps, tiles):
    return lambda bf16, room, early, form, **_: (f'z2b_mxfp8_decode_wide_allwarp_kernel<{flag(bf16)}, {warps}, {tiles}, {[SMALL, LARGE, CIRCLE].index(room)}, {form}, {flag(early)}>', lambda out, turn, ends: [out, *ends['turns'], turn, *ends['codes'], *ends['flags']])


def tide(rows, blocks):
    return lambda bf16, room, early, odd, turn, **_: (f'z2b_mxfp8_decode_tide_sma_kernel<{flag(bf16)}, 4, {rows}, {room - 8}u, {blocks}, {flag(odd)}, {int(turn > 0)}, {turn or 512}, {flag(early)}>', lambda out, turn, ends: [*ends['turns'], *ends['flags'], out])


for tiles in 1, 2, 3:
    rows = 16 * tiles; soon = dict(early=True) if tiles == 1 else {}; big = dict(n=5120, k=128)
    even = [dict(m=rows - 3, **soon), dict(m=rows, bf16=True, groups=2, few=0.03), dict(m=rows - 7, k=1024, few=0.15, room=LARGE), dict(m=min(rows, 32), out='direct', flagged=not soon, **soon), dict(m=rows + 9, bf16=True, turn=128, n=128)]
    even += [dict(m=rows - 1, out='waves', **big), dict(m=rows, out='quarters', **soon, **big), dict(m=rows - 9, bf16=True, codes=True, groups=2, few=0.03), dict(m=rows, bf16=True, codes=True, flagged=True)]
    any = [dict(m=rows - 3, k=576), dict(m=rows, k=576, kind=2, paired=False, bf16=True, n=72), dict(m=rows - 1, k=832, kind=3, **soon), dict(m=rows, k=1088, few=0.6, room=CIRCLE, **soon), dict(m=rows - 5, k=1088, few=0.9, room=CIRCLE, paired=False, kind=3), dict(m=rows, k=1024, few=0.5, room=CIRCLE, form=2)]
    many(f'many_{rows}', wide(4, tiles), rows, 4, even)
    if tiles > 1: many(f'many_{rows}_any', wide(4, tiles), rows, 4, any, even=False)
for rows, blocks, name in (16, 4, 'tide_16'), (8, 4, 'tide_8'), (8, 6, 'tide_8_dense'):
    rooms = (232, 328) if blocks == 4 and rows == 16 else (328,) if blocks == 4 else (232,); turning = (264, 456, 648) if rows == 16 else (456, 648) if blocks == 4 else (264,); kinds = dict(few=0.05, k=512), dict(few=0.05, k=576)
    for odd in False, True:
        cases = [dict(m=rows - 3 * i, room=it, early=i == 0, **kinds[odd]) for i, it in enumerate(rooms)] + [dict(m=rows - 2, room=rooms[-1], early=True, flagged=True, n=5120, k=192 if odd else 128, few=0.05), dict(m=rows - 5, room=rooms[0], n=5120, k=192 if odd else 128, out='count', few=0.05, early=True), dict(m=rows - 1, room=rooms[-1], out='direct', **kinds[odd])]
        if not odd: cases += [dict(m=rows - i, room=it, bf16=True, turn=head, n=512, k=256, early=i != 1) for i, it in enumerate(turning) for head in (128, 512)]
        many(name.replace('_8', '_8_odd').replace('_16', '_16_odd') if odd else name, tide(rows, blocks), rows, 4, cases)


COUNTED_COLUMNS = 'who makes the codes has counted the four blocks that wrote their columns, with acquire and release'
for rows in 8, 16:
    for room, blocks, name in (SMALL, 16, ''), (1288, 12, '_large'), (LARGE, 8, '_huge'):
        @test(f'few_codes_{rows}{name}', cases=[dict(m=rows - 3), dict(m=rows, groups=2, early=True), dict(m=rows - 7, k=1536)], seeds=1, flips=16, handover=COUNTED_COLUMNS)
        def _(rng, m, n=64, k=512, groups=1, early=False, rows=rows, room=room, blocks=blocks, rust=f'few_codes_{rows}{name}'):
            b, cpp, mine, _ = layer(rng, m, n, k, groups, 1, True, 0.05, room, True, None); b |= dict(arrived=np.zeros(n * groups // 32, np.uint32), codes=junk(rng, (m, n * groups), np.uint8), code_scales=junk(rng, (m, n * groups // 32), np.uint8)); grid = (n // 8, 1, groups)
            return b, Call(f'z2b_mxfp8_decode_woa_atomic_quant_kernel<{rows}, {room - 8}u, {blocks}, {flag(early)}>', grid, 32, [*cpp[:4], 'arrived', 'codes', 'code_scales', *cpp[4:]]), \
                port(b, rust, grid, 32, [*mine[:9], mine[11], Slice('arrived'), Slice('codes'), Slice('code_scales'), *mine[13:], room], early=early, memory=4 * room, x=4, codes=4)


def apart(k, cases):
    @test(f'apart_{k}', cases=cases, seeds=1, flips=16)
    def _(rng, m, groups=1, few=0.08, n=64):
        w = squeezed(rng, n * groups, k, 1, True, few); most = w.pop('most'); del w['bases']; room = most + 9 & ~3; b = dict(x=fp8(rng, (m, k * groups)), xs=scales(rng, (m, k * groups // 32)), y=junk(rng, (m, n * groups), np.float32)) | w
        view = Struct('QQQQQIIIIIII4x', 'panels', 'extra', 'starts', None, 'small', FREQUENT, n * groups, k, 1, 1, 0, 0); names = ['x', 'xs', 'panels', 'extra', 'starts', 'small']
        return b, Call(f'wide<{k}u, false>', n * groups // 16, 64, ['x', 'xs', view, 'y', m, room, groups], shared=8 * room), port(b, f'apart_{k}', n * groups // 16, 64, [*map(Slice, names), FREQUENT, n * groups, Slice('y'), m, room, groups], memory=8 * room, x=4)


# Eight rows of the real weights have up to 1273 words of extra exponents, and of 576 columns up to 458. The last of these have as many as there can be: all.
MANY = [0.02, 0.52, 0.65, 0.8, 0.9, 0.97, 0.995, 1.0]
apart(576, [dict(m=5, groups=2), dict(m=8, few=0.02), dict(m=1, few=0.2), dict(m=8, few=MANY), dict(m=1, few=MANY)])


@test('compare_unpacked', cases=[dict(k=1088, kind=1), dict(k=576, kind=2, paired=False), dict(k=448, kind=3), dict(k=64, kind=3, paired=False)], seeds=1, flips=16)
def _(rng, k, kind, paired=True, n=32, few=0.4):
    """The plain weights are random, except that some are right: those of `right`, which is another word of each."""
    w = squeezed(rng, n, k, kind, paired, few); del w['most']; plain = unpacked(w, n, k, paired); rows = n // 32 if kind == 1 else n; small = w['small'].reshape(rows, -1)
    if kind == 3: small = (w['bases'][:, None] + (small[..., None] >> np.array([0, 4]) & 15).reshape(n, -1)).astype(np.uint8)
    plain[rng.random(plain.shape) < 0.05] ^= 4; small = np.where(rng.random(small.shape) < 0.1, small ^ 1, small); b = w | dict(plain=plain, plain_scales=small.astype(np.uint8), wrong=np.array([3], np.uint32))
    view = Struct('QQQQQIIIIIII4x', 'panels', 'extra', 'starts', 'bases', 'small', FREQUENT, n, k, kind, int(paired), 0, 0)
    return b, Call(f'z2b_verify_roundtrip_gpu_kernel<{flag(paired)}>', n // 8, 128, [view, 'plain', 'plain_scales', 'wrong']), port(b, 'compare_unpacked', n // 8, 128, [*map(Slice, ['panels', 'extra', 'starts', 'bases', 'small']), FREQUENT, k, kind, paired, Slice('plain'), Slice('plain_scales'), Slice('wrong')])


def unpacked(w, n, k, paired):
    """The weights that `squeezed` has packed, as words of four codes, a row for each output."""
    rows, count = n // 8, k // 64; panels = w['panels'].reshape(rows, count, 96).copy(); two = count // 2 * 2 if paired else 0; first = [count // 2 * g // 4 * 2 for g in range(4)] + [count]
    pair = panels[:, :two].reshape(rows, two // 2, 192); near = pair[..., :128].reshape(rows, -1, 32, 2, 2).transpose(0, 1, 3, 2, 4).reshape(rows, two, 64); exps = pair[..., 128:].reshape(rows, -1, 32, 2).transpose(0, 1, 3, 2).reshape(rows, two, 32)
    panels[:, :two] = np.concatenate([near, exps], -1); near, choice = panels[..., :64].reshape(rows, count, 32, 2), panels[..., 64:]; out = np.zeros((n, k), np.uint8)
    for r in range(rows):
        for g in range(4):
            words = w['extra'][w['starts'][4 * r + g]:w['starts'][4 * r + g + 1]]; extra = iter([int(it) >> 4 * i & 15 for it in words for i in range(8)])
            for p in range(first[g], first[g + 1]):
                for lane in range(32):
                    c, its = int(choice[r, p, lane]), [int(it) for it in near[r, p, lane]]; slots = [(m, i) for m in range(4) for i in range(4)]; got = {}
                    for m, i in slots: which = c >> 4 * i + 16 * (m & 1) + 2 * (m >> 1) & 3; got[m, i] = next(extra) if which == 3 else w.get('frequent', FREQUENT) >> 8 * which & 255
                    for m, i in slots:
                        low = its[m // 2] >> 8 * i + 4 * (m % 2) & 15; out[8 * r + lane // 4, 64 * p + 16 * m + 4 * (lane % 4) + i] = (low & 8) << 4 | got[m, i] << 3 | low & 7
    return out.view(np.uint32).reshape(n, k // 4)


def as_plain(name, rust, theirs, head, k, room, cases, n, soon, real=None, **how):
    """For up to 16 rows ds41-fast has no packed kernel if eight rows of the matrix have more words of extra exponents than 640, or 320 if k is 576. It takes one for plain weights then. Ours takes these matrices too, and has to give the same bits."""
    out, wide = np.uint16 if head else np.uint32, 32 if head else 16
    @test(f'{name}, as from plain weights', cases=cases, **dict(seeds=2, flips=16) | how)
    def _(rng, m, few=MANY):
        w = real(n, k) if real else squeezed(rng, n, k, 1, True, few); most, frequent = w.pop('most'), w.pop('frequent', FREQUENT); w.pop('bases', 0); assert (320 if k == 576 else 640) < most and most + 8 <= room, most
        b = {name: fixed(it) for name, it in (dict(plain=w['plain'] if real else unpacked(w, n, k, True)) | w).items()} | dict(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32)), y=junk(rng, (m, n), out)); turned = ['positions', 'speeds'] if head else [None, None]
        if head: b |= dict(positions=rng.integers(0, 300000, m).astype(np.int32), speeds=(10000.0 ** (-np.arange(32) / 32)).astype(np.float32))
        cpp = Call(f'rt_linear_mxfp8_tc_decode_p12_kernel<{theirs}>', n // wide, 128 if head else 64, ['x', 'xs', 'plain', 'small', 'y', m, n, k, 0, 0, k, k, 0, n, 0, 0, *turned, None, None, None, None, bytes(40)])
        ours = [*map(Slice, ('x', 'xs', 'panels', 'extra', 'starts')), *EMPTY, Slice('small'), frequent, k, 1, True, Slice('y', b['y'].nbytes // 4), bool(head), m, n, k, k, n, n, room, False, *EMPTY * 4, 0, 0, 0, False]
        ours += [*map(Slice, turned)] if head else EMPTY * 2
        return b, cpp, port(b, rust, (n // 32, 1), 128, [*ours, head, *EMPTY * 4], early=soon, memory=16 * room, x=16)


def packed(plain):
    """Packs weights as `z2b::encode` does. The other way around is `unpacked`."""
    n, k = plain.shape; rows, count = n // 8, k // 64; first = [count // 2 * g // 4 * 2 for g in range(4)] + [count]; two = count // 2 * 2
    its = plain.reshape(rows, 8, count, 4, 4, 4).transpose(0, 2, 1, 4, 3, 5).reshape(rows, count, 32, 4, 4); exps = its >> 3 & 15
    order = np.argsort(-np.bincount(exps.ravel(), minlength=16), kind='stable')[:3]; codes = np.full(16, 3, np.uint32); codes[order] = 0, 1, 2; choice = codes[exps]; low = (its >> 4 & 8 | its & 7).astype(np.uint32)
    m, i = np.mgrid[:4, :4].astype(np.uint32); halves = (low << 8 * i + 4 * (m % 2)).reshape(rows, count, 32, 2, 8).sum(-1, dtype=np.uint32); coded = (choice << 4 * i + 16 * (m % 2) + 2 * (m // 2)).sum((-1, -2), dtype=np.uint32)
    near = halves[:, :two].reshape(rows, -1, 2, 32, 2).transpose(0, 1, 3, 2, 4).reshape(rows, -1, 128); pairs = np.concatenate([near, coded[:, :two].reshape(rows, -1, 2, 32).transpose(0, 1, 3, 2).reshape(rows, -1, 64)], -1).reshape(rows, two, 96)
    panels = np.concatenate([pairs, np.concatenate([halves[:, two:].reshape(rows, -1, 64), coded[:, two:]], -1)], 1)  # The last panel of an odd number is by itself.
    extra, starts = [], [0]
    for r in range(rows):
        for g in range(4):
            part = slice(first[g], first[g + 1]); own = exps[r, part][choice[r, part] == 3].astype(np.uint32); own = np.concatenate([own, np.zeros(-len(own) % 8, np.uint32)]).reshape(-1, 8)
            extra.append((own << 4 * np.arange(8, dtype=np.uint32)).sum(-1, dtype=np.uint32)); starts.append(starts[-1] + len(own))
    return dict(panels=panels, extra=np.concatenate(extra), starts=np.array(starts, np.uint32), most=max(starts[4 * r + 4] - starts[4 * r] for r in range(rows)), frequent=int(order[0] | order[1] << 8 | order[2] << 16))


def of_a_pack(name, most):
    """A matrix as it was cut out of a pack: `NAME.weight`, and `NAME.scale` with coded rows. If it has more than n rows, these are the ones around those with the most words of extra exponents."""
    def real(n, k):
        plain = np.fromfile(f'{REAL}/{name}.weight', np.uint8).reshape(-1, k); its, at, small = np.fromfile(f'{REAL}/{name}.scale', np.uint8), 0, []
        for _ in range(len(plain) // 32):
            bits, least = int(its[at]), its[at + 1]; size = k // 32 if bits == 0 else 1 + -(-k * bits // 256)
            if bits == 0: small.append(its[at + 1:at + 1 + size])
            else: small.append(least + (np.unpackbits(its[at + 2:at + 1 + size], bitorder='little')[:k // 32 * bits].reshape(-1, bits) << np.arange(bits, dtype=np.uint8)).sum(-1).astype(np.uint8))
            at += 1 + size
        assert at == len(its); w = packed(plain); assert w['most'] == most, w['most']; words = np.diff(w['starts'][::4].astype(np.int64)); start = min(int(words.argmax()) * 8 // 32 * 32, len(plain) - n)
        plain, small = plain[start:start + n], np.array(small)[start // 32:(start + n) // 32]; w = packed(plain); assert w['most'] == most, w['most']
        assert (unpacked(w | dict(panels=w['panels'][:8]), 64, k, True) == plain[:64].reshape(-1).view(np.uint32).reshape(64, -1)).all()
        return w | dict(plain=plain.reshape(-1).view(np.uint32).reshape(n, -1), small=small)
    return real


LATE = dict(early='ds41-fast doesn\'t start its kernel for plain weights early')
LOAD = '(ds41::decode_fused::DenseLoad)'
# Real weights aren't in Git. `REAL` is a folder with three matrices that a pack was cut into, the ones with the most words among all ranks' packs.
REAL = os.environ.get('REAL')
for rows, sizes, tide in (8, [dict(m=8), dict(m=1)], 'tide_8'), (16, [dict(m=16), dict(m=9)], 'tide_16'):
    index, few = f'true, 1, 4, 8, 2, 1, 128, false, 16, {LOAD}0, false', dict(seeds=1, flips=2)
    as_plain(f'{tide} of the index', tide, index, 128, 1280, 1288, sizes, 256, True, **LATE)
    if REAL: as_plain(f'{tide} of the real index', tide, index, 128, 1280, 1288, sizes, 4096, True, of_a_pack('rank2.layers.14.attn.indexer.wq_b', 1273), **LATE, **few)
    # Which one the drafter takes is up to `DS41_P41B_DENSE`: 2 if nobody says anything.
    for load, stages in (2, 2), (0, 3), *([(1, 3)] if rows == 8 else []):
        drafter = f'true, 1, 4, 8, {stages}, 1, 512, true, {rows}, {LOAD}{load}, false'
        as_plain(f'{tide} of the drafter ({load})', tide, drafter, 512, 1280, 1288, sizes, 512, True)
        if REAL: as_plain(f'{tide} of the real drafter ({load})', tide, drafter, 512, 1280, 1288, sizes, 1024, True, of_a_pack('rank0.mtp.0.attn.wq_b', 1042), **few)
shared = f'false, 1, 2, 6, 2, 0, 512, true, 16, {LOAD}0, false'
as_plain('tide_16_odd of the shared experts', 'tide_16_odd', shared, 0, 576, 584, [dict(m=16), dict(m=9)], 256, True)
if REAL: as_plain('tide_16_odd of the real shared experts', 'tide_16_odd', shared, 0, 576, 584, [dict(m=16), dict(m=9)], 5120, True, of_a_pack('rank2.layers.39.ffn.shared_experts.w2', 462), seeds=1, flips=2)


for rows, rooms, blocks, name in (8, (264,), 6, '8_dense'), (8, (456, 648), 4, '8'), (16, (264, 456, 648), 4, '16'):
    @test(f'beside_scores_{name}', cases=[dict(m=rows - i, room=it, early=i % 2 == 0) for i, it in enumerate(rooms)] + [dict(m=rows - 5, room=rooms[-1], early=False)], seeds=1, flips=16)
    def _(rng, m, room, early, rows=rows, blocks=blocks, rust=f'beside_scores_{name}', n=4096, k=256):
        w = squeezed(rng, n, k, 1, True, 0.05); assert w.pop('most') + 8 <= room; del w['bases']
        b = w | dict(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32)), y=junk(rng, (m, n), np.uint16), positions=rng.integers(0, 300000, m).astype(np.int32), frequencies=(10000.0 ** (-np.arange(32) / 32)).astype(np.float32), plain=bf16(rng, (m, HIDDEN)), vectors=bf16(rng, (32, HIDDEN)), out=junk(rng, (m, 32), np.float32))
        view = Struct('QQQQQIIIIIII4x', 'panels', 'extra', 'starts', None, 'small', FREQUENT, n, k, 1, 1, 0, 0)
        return b, Call(f'z2b_rides_idx_wqb_plus_iw_kernel<{rows}, {room - 8}u, {blocks}, {flag(early)}>', 161, 128, ['x', 'xs', view, 'y', 'positions', 'frequencies', 'plain', 'vectors', 'out', np.float32(0.37), m]), \
            port(b, rust, 161, 128, [*map(Slice, ['x', 'xs', 'panels', 'extra', 'starts', 'small']), FREQUENT, k, Slice('y'), Slice('positions'), Slice('frequencies'), Slice('plain'), Slice('vectors'), Slice('out'), np.float32(0.37), m, room], early=early, memory=16 * room, x=16, y=4, plain=16, vectors=16)


# ---------------------------------------------------------------- burst.rs
def first(rust, cpp, cases, together=True, **how):
    """The older first layers. `few` lists only some of the experts, and `counted` is whether the blocks take their tasks from a counter."""
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 16} | how)
    def _(rng, m, grid=5, early=False, inner=96, few=None, counted=True, **more):
        it = Experts(rng, m, inner, HIDDEN, **more); pairs = 6 * m; b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32)))
        it.layer('w1', 's1', 'o1', inner, HIDDEN); it.layer('w3', 's3', 'o3', inner, HIDDEN); b |= it.b
        b |= dict(codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8), counts=np.zeros(1, np.uint32)); theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3')
        if few: b |= dict(few=np.sort(rng.choice(it.n, few, replace=False)).astype(np.uint32)); b['count'][0] = few
        return b, Call(cpp.format(flag(early)), grid, 128, ['x', 'xs', 'rows', 'shares', 'starts', 'active', *theirs, 'codes', 'scales', HIDDEN, inner, 'count', 'counts' if counted else None, 'few' if few else None], shared=49152 if rust == 'first_32' else 0), \
            port(b, rust, grid, 128, [*map(Slice, ['x', 'xs', 'rows', 'shares', 'starts', 'active']), *mine, Slice('codes'), Slice('scales'), inner, Slice('count'), *([Slice('counts')] if counted else EMPTY), *(([Slice('few')] if few else EMPTY) if together else [])], early=early, memory=49152 if rust == 'first_32' else 0, x=16, xs=16), (), it.links


first('first_8', 'rt_moe_decode_w1w3_p13c_k32pp_kernel<8, {}>', [dict(m=6, early=True), dict(m=17, pool=8), dict(m=1, grid=20, early=True)])
first('first_16', 'rt_moe_decode_w1w3_p13c_k32pp_kernel<16, {}>', [dict(m=12, early=True), dict(m=40, pool=8), dict(m=9, few=3)])
first('first_32', 'rt_moe_prefill_w1w3_p15m_m32_kernel', [dict(m=9), dict(m=60, pool=8)])
first('first_16_short', 'rt_moe_decode_w1w3_p15i_k16seq_kernel<16, {}>', [dict(m=1, early=True), dict(m=19)])
first('first_8_both', 'rt_moe_decode_w1w3_p13c_k16_m8_kernel', [dict(m=8, counted=False, grid=30), dict(m=17, pool=8)], together=False)

TURN = 'a pick adds to the sum when `turns` says that the pick before it is in, with acquire and release'


def last(rust, inner, rows, waves):
    """The older last layer. With `waves` the sums go to the ring."""
    few = rows == 8; cases = [dict(m=8 if few else 12 if rows == 16 else 40, early=rows < 32), dict(m=3, shared=False), dict(m=20 if rows < 32 else 60, pool=8)] if not waves else \
        [dict(m=2, early=few, apart=few, pool=7), dict(m=4 if few else 12, quarters=True, early=rows == 16), dict(m=1, failed=1, early=few), dict(m=1, shared=False, apart=few, quarters=True)]
    @test(rust, cases=cases, seeds=1, flips=6 if waves else 16, handover=TURN)
    def _(rng, m, grid=6, width=HIDDEN if waves else 128, shared=True, early=False, apart=False, quarters=False, failed=0, **more):
        it = Experts(rng, m, inner, width, **more); pairs = 6 * m; b = it.b | dict(codes=fp8(rng, (pairs, inner)), scales=scales(rng, (pairs, inner // 32)))
        it.layer('w', 's', 'o', width, inner); b |= it.b | dict(sums=junk(rng, (m, width), np.float32), turns=np.zeros((m, width // 64), np.uint32), counts=np.zeros(1, np.uint32)); del b['s_starts']; links = it.links
        if shared: b['shared'] = floats(rng, (m, width))
        theirs, mine = it.tables('w', 's', 'o'); ring = [*EMPTY * 4]; tail = [None, None]
        if waves: r = Ring(rng, send=4 * m * width, receive=64, aux=64, failed=failed); r.write(r.state, 192, r.seq); r.write(r.state, 200, r.slot(r.seq), dtype=np.uint32); b |= r.buffers(waves=counters(*range(8, 12))); links = links | dict(state=r.links); ring = [Slice('control', 1), Slice('state', 1), Slice('waves', 1), Slice('slab')]
        shape = f'{inner}, {1 + (rows == 32)}, 2, true, {flag(early)}, {flag(few)}'; common = ['codes', 'scales', 'starts', 'active', 'count', *theirs, 'sums']; rest = ['counts', 'rows', 'slots', 'shared' if shared else None, 'turns']
        cpp = Call(f'rt_moe_decode_w2_wormhole_p15o_kernel<{shape}, (ds41::wormhole::WormholeTxLayout){1 + quarters}, {flag(apart)}, ds41::comm::GpuDirectRingControl, ds41::comm::GpuRingDevState>', grid, 128, [*common, m, width, *rest, 'control', 'state', 'waves', False, None]) if waves else Call(f'rt_moe_decode_w2_fast_p13c_kernel<{shape}>', grid, 128, [*common, width, *rest, None, None])
        return b, cpp, port(b, rust, grid, 128, [*map(Slice, ['codes', 'scales', 'starts', 'active', 'count']), *mine, Slice('sums'), width, *map(Slice, ['counts', 'rows', 'slots']), *([Slice('shared')] if shared else EMPTY), Slice('turns'), m, *ring, quarters, apart], early=early, codes=16, shared=16, sums=16), (), links


for rows in 8, 16, 32:
    for waves in False, True: last(f'last_{rows}' + '_waves' * waves, 576, rows, waves)


# ---------------------------------------------------------------- decode.rs
def first_alone(rust, cpp, tile, cases, block=128, counted=False, **how):
    """The first layers without the experts' order. With `counted` the blocks take their tasks from a counter, else a block has a place in the grid."""
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 16} | how)
    def _(rng, m, inner=96, grid=5, none=False, **more):
        it = Experts(rng, m, inner, HIDDEN, **more); pairs = 6 * m; b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32)))
        it.layer('w1', 's1', 'o1', inner, HIDDEN); it.layer('w3', 's3', 'o3', inner, HIDDEN); b |= it.b | dict(codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8))
        for k in '13': del b[f's{k}_starts']
        if none: b['count'][0] = 0
        theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3'); b['starts'][it.n:] = pairs; tail = []
        if counted: b['counts'] = np.zeros(1, np.uint32); tail = ['count', 'counts']
        else: grid = (-(-inner // tile), it.n + 1)
        common = ['x', 'xs', 'rows', 'shares', 'starts', 'active']
        return b, Call(cpp, grid, block, [*common, *theirs, 'codes', 'scales', HIDDEN, inner, *tail]), \
            port(b, rust, grid, block, [*map(Slice, common), *mine, Slice('codes'), Slice('scales'), inner, *map(Slice, tail)], x=16, xs=4 if rust.startswith('up_steps') else 1), (), it.links


def last_alone(rust, cpp, tile, cases, item=4, counted=False, **how):
    """The last layer in the same way."""
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 16} | how)
    def _(rng, m, inner=576, width=256, grid=5, none=False, **more):
        it = Experts(rng, m, inner, width, **more); pairs = 6 * m; b = it.b | dict(codes=fp8(rng, (pairs, inner)), scales=scales(rng, (pairs, inner // 32)))
        it.layer('w', 's', 'o', width, inner); b |= it.b | dict(pairs=junk(rng, (pairs, width), np.float32)); del b['s_starts']
        if none: b['count'][0] = 0
        theirs, mine = it.tables('w', 's', 'o'); b['starts'][it.n:] = pairs; common = ['codes', 'scales', 'starts', 'active']; some = []
        if counted: b['counts'] = np.zeros(1, np.uint32); some = ['count']
        else: grid = (-(-width // tile), it.n + 1)
        return b, Call(cpp, grid, 128, [*common, *some, *theirs, 'pairs', *([] if counted else [inner]), width, *(['counts'] if counted else [])]), \
            port(b, rust, grid, 128, [*map(Slice, common + some), *mine, Slice('pairs'), *([] if counted else [inner]), width, *([Slice('counts')] if counted else [])], codes=16, pairs=item), (), it.links


first_alone('up_tiles_16', 'rt_moe_tc_decode_w1w3_kernel<1>', 32, [dict(m=9), dict(m=22, pool=7), dict(m=1, grid=20), dict(m=1, none=True)], counted=True)
first_alone('up_tiles_32', 'rt_moe_tc_decode_w1w3_kernel<2>', 32, [dict(m=9), dict(m=39, pool=7)], counted=True)
first_alone('up_rows', 'rt_moe_exact1214_w1w3_gemv_kernel', 32, [dict(m=1), dict(m=7)])
first_alone('up_steps_16', 'rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4>', 32, [dict(m=9), dict(m=22, pool=7, inner=32)])
first_alone('up_steps_32', 'rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8>', 64, [dict(m=9), dict(m=39, pool=7, inner=64)], block=256)
first_alone('up_steps_64', 'rt_moe_exact1214_w1w3_swiglu_quant_kernel<4, 8>', 64, [dict(m=9), dict(m=71, pool=7, inner=64)], block=256)
last_alone('down_tiles_16', 'rt_moe_tc_decode_w2_fast576_kernel<1>', 128, [dict(m=9), dict(m=22, pool=7), dict(m=1, grid=20), dict(m=1, none=True)], item=16, counted=True)
last_alone('down_tiles_32', 'rt_moe_tc_decode_w2_fast576_kernel<2>', 128, [dict(m=9), dict(m=39, pool=7)], item=16, counted=True)
last_alone('down_some', 'rt_moe_tc_decode_w2_kernel<1>', 64, [dict(m=9, width=128), dict(m=22, pool=7, inner=288, width=64), dict(m=3, inner=512, width=64)], item=8)
last_alone('down_rows', 'rt_moe_exact1214_w2_gemv_kernel', 64, [dict(m=1, width=64), dict(m=1, width=64, inner=288), dict(m=1, width=64, inner=768), dict(m=7, width=128), dict(m=7, width=64, inner=768)])
for rows, m in (16, 22), (32, 39), (64, 71):
    last_alone(f'down_whole_{rows}', f'rt_moe_exact1214_w2_resident_kernel<{rows // 16}, 8>', 256, [dict(m=9), dict(m=m, pool=7, inner=288)])
    last_alone(f'down_steps_{rows}', f'rt_moe_exact1214_w2_kernel<{rows // 16}, 8>', 256, [dict(m=9, inner=768), dict(m=m, pool=7, inner=224)])


# ---------------------------------------------------------------- shared.rs
def gate_tile(rust, cpp, rows, columns, block, cases):
    @test(rust, cases=cases, seeds=1, flips=16)
    def _(rng, m, n=2 * columns):
        b = dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), codes=junk(rng, (m, n), np.uint8), scales=junk(rng, (m, n // 32), np.uint8)) | {f'w{k}': fp8(rng, (n, HIDDEN)) for k in (1, 3)} | {f's{k}': scales(rng, (n // 32, 160), 112, 126) for k in (1, 3)}
        names = ['x', 'xs', 'w1', 's1', 'w3', 's3', 'codes', 'scales']; grid = (-(-n // columns), -(-m // rows))
        return b, Call(cpp, grid, block, [*names, m, n, HIDDEN]), port(b, rust, grid, block, [*map(Slice, names), m, n], x=16, w1=16, w3=16, codes=16 if rows == 128 else 1)


gate_tile('gate_16_rows', 'rt_shared_w1w3_swiglu_quant_decode_kernel<1>', 16, 32, 128, [dict(m=11, n=96), dict(m=19, n=32)])
gate_tile('gate_32_rows', 'rt_shared_w1w3_swiglu_quant_decode_kernel<2>', 32, 32, 128, [dict(m=27), dict(m=41, n=32)])
gate_tile('gate_128_rows', 'rt_shared_w1w3_swiglu_quant_kernel', 128, 64, 256, [dict(m=117), dict(m=130, n=64)])


@test('gate_all')
def _(rng, n=700):
    b = dict(gate=floats(rng, n) * 9, up=floats(rng, n) * 9, y=junk(rng, n, np.uint16)); b['gate'][:5] = b['up'][2:7] = [np.inf, -np.inf, np.nan, -120, 1e9]
    return b, Call('rt_shared_swiglu_clamp_bf16_kernel', 3, 256, ['gate', 'up', 'y', n]), port(b, 'gate_all', 3, 256, [Slice('gate'), Slice('up'), Slice('y'), n])


@test('add_experts', cases=[dict(), dict(shared=False)])
def _(rng, shared=True, m=5, width=HIDDEN):
    b = dict(pairs=floats(rng, (6 * m, width)), of=rng.permutation(6 * m).reshape(m, 6).astype(np.int32), y=junk(rng, (m, width), np.float32)); b['of'][1, 3:] = -1; b['of'][2, 0] = -1
    # The pair ids need not follow their positions in storage. Sum them in the given order, not as a tree.
    b['pairs'][b['of'][0], 0] = [2**25, 1, -(2**25), 2, 0, 0]
    if shared: b['shared'] = floats(rng, (m, width))
    return b, Call('rt_moe_canonical_combine_kernel', (5, m), 256, ['pairs', 'of', 'shared' if shared else None, 'y', m, width]), port(b, 'add_experts', (5, m), 256, [Slice('pairs'), Slice('of'), *([Slice('shared')] if shared else EMPTY), Slice('y'), m, 6 * m], pairs=16, shared=16, y=16)


# ---------------------------------------------------------------- prefill.rs
def tiles_of(it, rows):
    """The tiles of up to `rows` rows of an expert, and three more that aren't in use."""
    count = np.diff(it.b['starts'][:it.n + 1].astype(int)); its = [(e, at) for e in range(it.n) for at in range(0, count[e], rows)]
    it.b |= dict(tile_experts=np.array([e for e, _ in its] + [900] * 3, np.uint32), tile_rows=np.array([at for _, at in its] + [900] * 3, np.uint32), tiles=np.array([len(its)], np.uint32)); return ['tile_experts', 'tile_rows', 'tiles'], len(its)


for rows, m in (64, 75), (128, 150):
    @test(f'up_wide_{rows}', cases=[dict(m=21), dict(m=m, pool=7, inner=96)], seeds=1, flips=16)
    def _(rng, m, inner=192, rows=rows, **more):
        it = Experts(rng, m, inner, HIDDEN, **more); pairs = 6 * m; it.layer('w1', 's1', 'o1', inner, HIDDEN); it.layer('w3', 's3', 'o3', inner, HIDDEN); tiles, n = tiles_of(it, rows); it.b['starts'][it.n:] = pairs
        b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32)), codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8)); del b['s1_starts'], b['s3_starts']
        theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3'); common = ['x', 'xs', 'rows', 'shares', 'starts', 'active', *tiles]; grid, room = (inner // 96, n + 2), {64: 40960, 128: 57344}[rows]
        return b, Call(f'rt_moe_prefill_w1w3_a4_kernel<{rows}>', grid, 384, [*common, *theirs, 'codes', 'scales', HIDDEN, inner], room), port(b, f'up_wide_{rows}', grid, 384, [*map(Slice, common), *mine, Slice('codes'), Slice('scales'), inner], room, x=16, xs=4, codes=16), (), it.links

    @test(f'down_wide_{rows}', cases=[dict(m=21), dict(m=21, shared=False, stride=768, base=256), dict(m=m, pool=7, within=True, across=1)], seeds=1, flips=16, handover=TURN)
    def _(rng, m, shared=True, within=False, stride=0, base=0, first=1, across=2, width=1024, grid=5, rows=rows, **more):
        it = Experts(rng, m, 576, width, **more); pairs = 6 * m; it.layer('w', 's', 'o', width, 576); tiles, n = tiles_of(it, rows); it.b['starts'][it.n:] = pairs
        b = it.b | dict(codes=fp8(rng, (pairs, 576)), scales=scales(rng, (pairs, 18)), band=floats(rng, (m, across * 256)), turns=np.zeros((m, across), np.uint32), y=junk(rng, (m, stride or width), np.float32), counts=np.zeros(1, np.uint32)); del b['s_starts']
        if shared: b['shared'] = floats(rng, (m, width))
        theirs, mine = it.tables('w', 's', 'o'); common = ['codes', 'scales', 'rows', 'slots', 'starts', 'active', *tiles]; room = {64: 49152, 128: 65536}[rows]; tail = [width, first, across, stride, base, within]
        return b, Call(f'rt_moe_prefill_w2_c4_k128_kernel<{rows}>', grid, 512, [*common, *theirs, 'shared' if shared else None, 'band', 'turns', 'y', 'counts', *tail], room), \
            port(b, f'down_wide_{rows}', grid, 512, [*map(Slice, common), *mine, *([Slice('shared')] if shared else EMPTY), *map(Slice, ('band', 'turns', 'y', 'counts')), *tail], room, codes=16, shared=16, band=16, y=16), (), it.links


# ---------------------------------------------------------------- mapped.rs
class Mapped(Experts):
    """The weights are copied by the tensor-memory unit: by a map for each expert, or by one for all, whose weights then follow each other."""
    def __init__(self, rng, m, inner, width, stacked, **more): super().__init__(rng, m, inner, width, most=12 if stacked else 384, **more); self.stacked = stacked

    def mapped(self, w, s, o, rows, columns, box, swizzle):
        """A layer like `layer`. Returns what C++ gets: the map as an argument, and an address of the experts' maps."""
        self.layer(w, s, o, rows, columns); line = columns // 2; del self.b[w + '_of'], self.b[s + '_starts'], self.links[w + '_of']
        if self.stacked:
            self.b[w] = raw(self.rng, (12 * rows, line)); its = tensor_map(12 * rows, line, box, swizzle); self.b[w + '_map'] = its.copy(); self.links[w + '_map'] = {8: (w, 0)}; its = np.frombuffer(its.tobytes(), np.uint64).tolist()
            return Struct('16Q', its[0], w, *its[2:]), None
        self.b[w + '_map'] = maps = np.zeros((384, 128), np.uint8); links = self.links[w + '_map'] = {}
        for k, e in enumerate(self.ids): maps[e] = tensor_map(rows, line, box, swizzle); links[128 * e + 8] = (w, k % len(self.kinds) * rows * line)
        return Struct('16Q', *[0] * 16), w + '_map'


@test('up_mapped', cases=[dict(m=21), dict(m=75, pool=7, inner=96, halved=True), dict(m=9, stacked=True, odd=3, parts=5), dict(m=70, pool=7, inner=96, stacked=True, halved=True, parts=70)], seeds=1, flips=16)
def _(rng, m, inner=192, stacked=False, halved=False, parts=0, **more):
    it = Mapped(rng, m, inner, HIDDEN, stacked, **more); pairs = 6 * m; one, ones = it.mapped('w1', 's1', 'o1', inner, HIDDEN, (64, 96), 64); three, threes = it.mapped('w3', 's3', 'o3', inner, HIDDEN, (64, 96), 64)
    tiles, n = tiles_of(it, 128 if halved else 64); it.b['starts'][it.n:] = pairs; b = it.b | dict(codes=junk(rng, (pairs, inner), np.uint8), scales=junk(rng, (pairs, inner // 32), np.uint8)); x, xs = fp8(rng, (m, HIDDEN)), scales(rng, (m, 160))
    if parts: whole = np.concatenate([x, xs], 1); b |= dict(x=whole[:parts]) | (dict(xb=whole[parts:]) if parts < m else {})
    else: b |= dict(x=x, xs=xs)
    theirs, mine = it.tables('s1', 'o1', 's3', 'o3'); second = 'xb' if 'xb' in b else None; small = None if parts else 'xs'; stride = 5280 if parts else 0; common = ['rows', 'shares', 'starts', 'active', *tiles]; grid = (inner // 96, (n + 1) * (1 + halved))
    return b, Call(f'rt_prefill_moe_w1w3_tma_64x96_kernel<{1 + halved}, {flag(stacked)}>', grid, 192, ['x', small, *common, one, three, ones, *theirs[:2], threes, *theirs[2:], 'codes', 'scales', HIDDEN, inner, second, parts, stride], 43648), \
        port(b, 'up_mapped', grid, 192, [Slice('x'), *([Slice('xb')] if second else EMPTY), *([Slice('xs')] if small else EMPTY), parts, stride, *map(Slice, common), Slice('w1_map'), *mine[:2], Slice('w3_map'), *mine[2:], stacked, halved, Slice('codes'), Slice('scales'), inner], 43648, x=16, xb=16, xs=16, w1_map=128, w3_map=128, codes=2), (), it.links


TURNS = 'a row has a counter for each tile of columns, which says whose turn it is to add'
NOBODY = 2 ** 32 - 1  # A split among ranks that take turns begins at a row that isn't negative.


@test('down_mapped', cases=[dict(m=150, across=1, drop=True, direct=False), dict(across=3, group=2, shared='band', blocks=3, direct=False, stacked=True), dict(shared='outside', across=2, fields='ends', direct=False, drop=True),
                            dict(m=40, across=2, group=2, shared='outside', drop=True), dict(across=3, group=2, shared='band outside', limit=9, split=13, stacked=True, which=5), dict(turn=3, group=1, failed=1, across=2, shared='band'), dict(turn=2, ok=0), dict(ring=False, stacked=True),
                            dict(mode=1, m=18, shared='band', drop=True, failed=1), dict(mode=1, split=7, stacked=True, rank=0, across=2), dict(mode=2, m=26, shared='outside', drop=True), dict(mode=2, split=11, across=3, group=2, shared='outside', stacked=True, rank=3)], seeds=1, flips=16, handover=TURNS)
def _(rng, m=20, pool=7, first=1, across=1, group=0, blocks=2, shared='', limit=0, direct=True, ring=True, which=4, rank=2, ok=1, failed=0, split=0, turn=-1, fields='', mode=0, stacked=False, drop=False):
    columns = (first + across) * 256; it = Mapped(rng, m, 576, columns, stacked, pool=pool); pairs = 6 * m; one, scales_of = it.mapped('w', 's', 'o', columns, 576, (64, 256), 64); tiles, n = tiles_of(it, 128)
    it.b['starts'][it.n:] = pairs; b, links = it.b | dict(x=fp8(rng, (pairs, 576)), xs=scales(rng, (pairs, 18)), next=np.zeros(1, np.uint32)), it.links; del b['shares']; some = min(group or 5, across); stride = across * 256
    maps = []
    for name, rows in (('x_map', 128), ('x_short', 64)): its = tensor_map(pairs, 576, (128, rows), 128); b[name] = its.copy(); links[name] = {8: ('x', 0)}; its = np.frombuffer(its.tobytes(), np.uint64).tolist(); maps.append(Struct('16Q', its[0], 'x', *its[2:]))
    if fields: b['ends'] = np.append(b['starts'][1:it.n + 1], np.full(384 - it.n, 3, np.uint32)); b['starts'] = np.append(b['starts'][:it.n], np.full(385 - it.n, pairs, np.uint32)); b['rows'] = b['rows'] + 1000
    first_row = 1000 if fields else 0; parts = [-(-split // 4), -(-(m - split) // 4)] if split else [0, 0]; q = (sum(parts) if split else -(-m // 4) + (turn > 0)) if direct else m
    b |= dict(own=junk(rng, (q, stride), np.float32), turns=np.zeros((m, some), np.uint32), band=floats(rng, (m, some * 256))); each = q * stride * 4; codes = q * stride * 2; peer = 128 + (codes + q * stride // 32 + 127) // 128 * 128 if mode == 2 else 128 + each if mode else 0
    if 'outside' in shared: b['outside'] = floats(rng, (m, columns))
    if mode == 2: b |= dict(rest=junk(rng, 3 * q * stride, np.uint16), more=junk(rng, 3 * q * stride, np.uint16)); of = b['outside'][:, ::37]; of[:] = np.resize([np.inf, np.nan, 1e-30, 1e-42, 0, -np.inf, 1e-9], of.shape)
    if direct and ring:
        size = 3 * (peer or each); b['slab'] = junk(rng, 3 * size, np.uint8); b['ring'] = state = np.zeros(640, np.uint8); links['ring'] = {}; state[20] = failed
        for k in range(3): state[256 + 64 * k:][:32] = np.array([0, 0, rank, k, ok, 0, 7 + k, 0], np.uint32).view(np.uint8); links['ring'][256 + 64 * k] = 'slab', k * size
    theirs = [None if name not in b else name for name in ('outside', 'ring', 'rest', 'more', 'ends')]; split_by = [q, split, *parts, turn if direct else -1]; offsets = list(it.tables('s', 'o', 's', 'o')[0][:2]); mine = it.tables('s', 'o', 's', 'o')[1][:2]
    optional = lambda name: Slice(name) if name in b else EMPTY; flat = lambda its: [x for y in its for x in (y if isinstance(y, list) else [y])]
    return b, Call(f'rt_prefill_moe_w2_tma_128_kernel<false, {flag(direct)}, {flag(drop)}, {mode}, {flag(stacked)}>', blocks, 512, [*maps, one, 'xs', 'rows', 'slots', 'starts', 'active', *tiles, scales_of, *offsets, theirs[0], 'band', 'turns', 'own', 'next', columns, first, across, stride, first * 256,
        'band' in shared, group, theirs[1], which, q, split, *parts, peer, codes if mode == 2 else 0, theirs[2], theirs[3], theirs[4], first_row, 0, turn, limit], 74112), \
        port(b, 'down_mapped', blocks, 512, flat([Slice('x_map'), Slice('x_short'), Slice('xs'), Slice('rows'), Slice('slots'), Slice('starts'), optional('ends'), Slice('active'), *map(Slice, tiles), Slice('w_map'), stacked, *mine, optional('outside'), limit, 'band' in shared, Slice('band'), Slice('turns'), Slice('own'),
            Slice('next'), columns, first, across, stride, first * 256, group, 0, first_row, np.array([it & NOBODY for it in split_by], np.uint32).tobytes(), optional('ring'), which, mode, peer, codes, optional('slab'), optional('rest'), optional('more'), drop]), 73984, x_map=128, x_short=128, w_map=128, outside=16, band=16, own=16, ring=640, slab=16), (), links


# ---------------------------------------------------------------- engine.rs
@test('norm_rows', module='engine')
def _(rng, m=5):
    b = dict(x=floats(rng, (m, HIDDEN)), weights=bf16(rng, HIDDEN, -2, 2), y=junk(rng, (m, HIDDEN), np.float32)); b['x'][3] = 0; b['x'][4] *= 1e18
    return b, Call('ds41_rmsnorm_bf16_kernel', m, 256, ['x', 'weights', 'y', HIDDEN, 1e-6]), port(b, 'norm_rows', m, 256, [Slice('x'), Slice('weights'), Slice('y'), m, 1e-6])


class Slab(Experts):
    """Weights as the engine has them: those of all experts in one array, and their scales in another with an offset for each row."""
    def __init__(self, rng, m, most, **more):
        super().__init__(rng, m, 0, 0, **more); names = {e: k for k, e in enumerate(self.ids[:most])}; self.most = most; have = self.b['starts'][:self.n + 1].astype(int)
        for k in range(self.n): self.b['active'][k] = k % most

    def slab(self, w, s, o, rows, columns):
        count = columns // 32; its = [packed_rows(self.rng, rows, count) for _ in range(self.most)]; at = np.cumsum([0] + [len(it[0]) for it in its])
        self.b |= {w: raw(self.rng, (self.most, rows, columns // 2)), s: np.concatenate([it[0] for it in its]), o: np.concatenate([it[1] + start for it, start in zip(its, at)]).astype(np.uint32)}


def first_columns(grid, some): return tuple(x + y * grid[0] for y in range(grid[1]) for x in range(some))


# The launches are whole ones, and `some` says how many blocks of a row run here, since they take long.
@test('up_from_slab', module='engine', cases=[dict(m=9), dict(m=22, pool=7, some=1)], seeds=1, flips=16)
def _(rng, m, some=18, **more):
    it = Slab(rng, m, 2, **more); pairs = 6 * m; it.slab('w1', 's1', 'o1', 576, HIDDEN); it.slab('w3', 's3', 'o3', 576, HIDDEN); it.b['starts'][it.n:] = pairs
    b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), y=junk(rng, (pairs, 576), np.float32)); names = ['x', 'xs', 'rows', 'starts', 'active', 'w1', 'o1', 's1', 'w3', 'o3', 's3', 'y']; grid = (18, it.n + 1); only = first_columns(grid, some)
    return b, Call('ds41_moe_blackwell_mxfp8_fp4_w1w3_swiglu_kernel<1>', grid, 128, [*names, HIDDEN, 576], only=only), port(b, 'up_from_slab', grid, 128, [*map(Slice, names)], x=16, xs=4, w1=16, w3=16, only=only)


@test('down_from_slab', module='engine', cases=[dict(m=9), dict(m=22, pool=7, some=1)], seeds=1, flips=16)
def _(rng, m, some=2, **more):
    it = Slab(rng, m, 2, **more); pairs = 6 * m; it.slab('w', 's', 'o', HIDDEN, 576); it.b['starts'][it.n:] = pairs
    b = it.b | dict(codes=fp8(rng, (pairs, 576)), scales=scales(rng, (pairs, 18)), pairs=junk(rng, (pairs, HIDDEN), np.float32)); grid = (20, it.n + 1); only = first_columns(grid, some); tail = ['starts', 'active', 'w', 'o', 's']
    return b, Call('ds41_moe_blackwell_w2_smem_resident_kernel<1, 8, true>', grid, 128, ['codes', 'scales', 'rows', 'shares', *tail, None, None, HIDDEN, 'pairs'], only=only), port(b, 'down_from_slab', grid, 128, [Slice('codes'), Slice('scales'), Slice('shares'), *map(Slice, tail), Slice('pairs')], codes=16, w=16, only=only)


@test('sum_by_pair', module='engine', cases=[dict(), dict(have=3), dict(have=-2), dict(have=90)])
def _(rng, have=None, m=5):
    b = dict(pairs=floats(rng, (6 * m, HIDDEN)), places=rng.permutation(6 * m).reshape(m, 6).astype(np.int32), y=junk(rng, (m, HIDDEN), np.float32), rows=np.array([have or 0], np.int32)); b['places'][1, 2:] = -1; b['places'][0, 3] = -7
    some = have is not None; grid = (20, m)
    return b, Call('ds41_moe_lockfree_gather_reduce_f32_kernel', grid, 256, ['pairs', 'places', 'y', m, 'rows' if some else None, HIDDEN, 6]), port(b, 'sum_by_pair', grid, 256, [Slice('pairs'), Slice('places'), Slice('y'), m, 6 * m, *([Slice('rows')] if some else EMPTY)])


# ---------------------------------------------------------------- beside.rs, the small ones
@test('table_of_scales', cases=[dict(), dict(kinds=(True, False))], seeds=1)
def _(rng, kinds=(True, True, False), grid=(20, 384)):
    it = Experts(rng, 2, 576, HIDDEN, pool=40, kinds=kinds); it.b = {}; it.layer('w', 's', 'o', HIDDEN, 576); b = {k: v for k, v in it.b.items() if k[0] in 'so' and k != 's_starts'} | dict(table=junk(rng, 3072 + 384 * HIDDEN * 4, np.uint8))
    places = it.b['s_starts'].astype(int) + it.b['o'][:len(it.b['s_starts'])]; places = places[b['s'][places] == 1][:3]; b['s'][places + 1] = 255; b['s'][places[0] + 2:places[0] + 5] = 0
    theirs, mine = it.tables('s', 'o'); links = {k: v for k, v in it.links.items() if k != 'w_of'} | dict(table={})
    return b, Call('build_w2_table', grid, 256, ['table', *theirs]), port(b, 'table_of_scales', grid, 256, [Slice('table', 384, 0), Slice('table', 384 * HIDDEN, 3072), *mine]), (), links


@test('stop_ring', cases=[dict(), dict(fault=5), dict(which='c'), dict(which='s')])
def _(rng, fault=0, which='cs'):
    r = Ring(rng, send=64, receive=64, aux=64); b = r.buffers()
    if fault: r.write(b['control'], 0, fault, dtype=np.uint32)
    return b, Call('rt_lpt_poison_direct_mr_kernel', 1, 1, ['control' if 'c' in which else None, 'state' if 's' in which else None]), Call('stop_ring', 1, 1, [*([Slice('control', 1)] if 'c' in which else EMPTY), *([Slice('state', 1)] if 's' in which else EMPTY)]), (), dict(state=r.links)


@test('go_on_fetching', cases=[dict(), dict(at=(0, 1, 1, 0, 1, 40, 2)), dict(sizes=(0, 70000)), dict(sizes=(28673, 0)), dict(sizes=(70001, 40008), at=(3, 3, 2, 2, 2, 2, 2)), dict(budget=0)], hints=True)
def _(rng, sizes=(300000, 40001), at=(0,) * 7, budget=60000):
    b = dict(a=raw(rng, sizes[0] + 16), b=raw(rng, sizes[1] + 16), cursor=np.array([*at, 77, 0, 0] + [5] * 6, np.uint32)); of = [n if size else None for n, size in zip('ab', sizes)]
    return b, Call('l2pf_post_kernel', 1, 224, [Struct('QQQQ', *of, *sizes), 'cursor', budget, 0]), Call('go_on_fetching', 1, 224, [Slice('a', sizes[0]), Slice('b', sizes[1]), Slice('cursor', 1), budget, 0])


# ---------------------------------------------------------------- What two ranks need besides, whose experts have 1152 inner elements on each.
ALONE = 'the original does this in kernels that run alone, and ours says itself when the next one may start'


@test('score_and_gate_1152', cases=[dict(m=1), dict(m=8, pdl=True)], seeds=1, flips=16, handover=LAST, early=ALONE, order='the original has one kernel for the scores and one for the gate here, whose blocks need not count each other')
def _(rng, m, pdl=False, inner=1152):
    b = dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), plain=bf16(rng, (m, HIDDEN), -9, 2), gate=bf16(rng, (384, HIDDEN), -9, 1), gu=junk(rng, (2 * m, inner), np.float32), arrived=np.zeros(inner // 32, np.uint32),
             codes=junk(rng, (m, inner), np.uint8), scales=junk(rng, (m, inner // 32), np.uint8), scores=junk(rng, (m, 384), np.float32)) | {f'w{k}': fp8(rng, (inner, HIDDEN)) for k in (1, 3)} | {f's{k}': scales(rng, (inner // 32, 160), 112, 126) for k in (1, 3)}
    names = ['x', 'xs', 'w1', 's1', 'w3', 's3', 'gu', 'arrived', 'codes', 'scales', 'plain', 'gate', 'scores']
    cpp = [Call('rt_shared_w1w3_swiglu_quant_decode_kernel<1>', (inner // 32, 1), 128, [*names[:6], 'codes', 'scales', m, inner, HIDDEN]), Call('router_shared_ldg256<false>', 192, 128, [*names, m], only=range(48))]  # The first 48 blocks have the scores.
    return b, cpp, port(b, 'score_and_gate_1152', 336, 128, [*map(Slice, names), m], early=pdl, x=16, w1=16, w3=16, plain=16, gate=16), ('gu', 'arrived')


def scale_rows(rng, rows, count, kind):
    """The scales of a layer in the form of our packs: `plain` bytes, rows that are all `packed` with two bits for each, or rows of all three kinds, `mixed`. Returns the bytes, where the rows begin, and the scales themselves."""
    if kind == 'plain': its = scales(rng, (rows, count)); return its.reshape(-1), np.zeros(0, np.uint32), its
    tags = np.full(rows, 2) if kind == 'packed' else rng.integers(0, 3, rows); least = rng.integers(112, 125, rows).astype(np.uint8); more = rng.integers(0, 4, (rows, count)).astype(np.uint8) % (1 << np.maximum(tags, 1))[:, None].astype(np.uint8); its = least[:, None] + more; out = []; its[tags == 0] = scales(rng, (rows, count))[tags == 0]
    for tag, low, delta, row in zip(tags, least, more, its):
        if tag == 0: out.append(bytes([0]) + row.tobytes()); continue
        bits = np.unpackbits(delta[:, None], axis=1, bitorder='little')[:, :tag]; out.append(bytes([tag, low]) + np.packbits(bits.reshape(-1), bitorder='little').tobytes())
    return np.frombuffer(b''.join(out), np.uint8).copy(), np.cumsum([0] + [len(it) for it in out[:-1]]).astype(np.uint32), its


class Slots(Experts):
    """The experts of one or two ranks. The original has an expert's three layers behind one another in a slot, here with a byte for each scale, and ours have each layer by itself, with scales as in the pack."""
    def __init__(self, rng, m, k, pool=9, kinds=('packed', 'plain', 'mixed'), width=HIDDEN):
        super().__init__(rng, m, k, width, pool=pool, kinds=kinds); half, small = k * HIDDEN // 2, k * 160; up = -(-2 * (half + small) // 2 ** 20) * 2 ** 20; size = up + -(-(half + small) // 2 ** 20) * 2 ** 20; self.pairs = 6 * m; self.b['starts'][self.n:] = self.pairs
        slots = np.zeros((len(kinds), size), np.uint8); at = np.zeros(384, np.uint64); self.links['slots_at'] = {}; self.fields = [width, k, 160, k // 32, half, half, half, small, small, small, 0, half, 2 * half, 2 * half + small, 2 * (half + small), up - 2 * (half + small), up, up, up + half, 0, size - up, 0, size, 0, 0, 0]
        for number, rows, columns, first, of_scales in [(1, k, HIDDEN, 0, 2 * half), (3, k, HIDDEN, half, 2 * half + small)] * (width == HIDDEN) + [(2, width, k, up, up + half)]:
            blobs, offsets, its = zip(*(scale_rows(rng, rows, columns // 32, kind) for kind in kinds)); w = raw(rng, (len(kinds), rows * columns // 2)); slots[:, first:first + w.shape[1]] = w
            for j, it in enumerate(its): slots[j, of_scales:of_scales + it.size] = it.reshape(-1)
            padded = [np.concatenate([it, np.zeros(-len(it) % 16, np.uint8)]) for it in blobs]; self.table(f'w{number}', w, [w.shape[1]] * len(kinds), 16); self.table(f's{number}', np.concatenate(padded), [len(it) for it in padded], 1)
            self.table(f'o{number}', np.concatenate([*offsets, np.zeros(1, np.uint32)]), [it.nbytes for it in offsets], 4, [j for j, it in enumerate(kinds) if it == 'plain'])
        for j, e in enumerate(self.ids): self.links['slots_at'][8 * e] = 'slots', j % len(kinds) * size
        # The original puts a pair's sums where its row and its place among the row's six say, and ours where the list has the pair. This place makes both the same, since it begins `ahead` pairs before.
        self.ahead = 6 * m - 6; place = np.arange(self.pairs) - 6 * self.b['rows'].astype(int) + self.ahead; assert place.min() >= 0 and (m > 16 or place.max() < 256)
        self.b |= dict(slots=fixed(slots), slots_at=at, place=place.astype(np.uint8), work_=np.zeros(4, np.uint32), counters_=np.zeros((2, 384 * 73), np.uint32), fault_=np.zeros(1, np.uint32))

    def launch(self, name, grid, some, count, work, sums):
        """A launch of the original's for the experts that a list has, or for all."""
        x = ['x', 'xs'] if 'x' in self.b else [None] * 2; ahead = self.ahead
        if 'x' not in self.b: ahead = 0; self.b |= dict(rows=(np.arange(self.pairs) // 6).astype(np.uint32), place=(np.arange(self.pairs) % 6).astype(np.uint8))  # The last layer needs no row.
        return Call(f'{name}<{self.inner}{", true" if "w2" in name else ""}>', grid, 128, [Struct('16Q4i19Q3I4x', *x, 'rows', 'shares', 'place', 'starts', 'active', some, count, 'slots_at', 'codes', 'scales', At(sums, -ahead * self.width * 4), At('work_', 4 * work), At('counters_', 384 * 73 * 2 * work), 'fault_', *self.fields)])


def down(rust, inner, cases, **how):
    """The experts' last layer by itself, for all experts or some."""
    @test(rust, cases=cases, order='the original marks in shared memory with atomics which rows begin an expert, and ours has the list for that', **{'seeds': 1, 'flips': 8} | how)
    def _(rng, m, grid=5, some=None, k=inner, width=256, **more):
        it = Slots(rng, m, k, width=width, **more); b = it.b; pairs = 6 * m; b |= dict(codes=fp8(rng, (pairs, k)), scales=scales(rng, (pairs, k // 32)), pairs=junk(rng, (pairs, width), np.float32), counts=np.zeros(1, np.uint32)); theirs, mine = it.tables('w2', 's2', 'o2')
        if some: b['some'] = junk(rng, 384, np.uint32); b['some'][:some] = np.sort(rng.choice(it.n, some, replace=False)); b['count'][0] = some
        return b, it.launch('rt_split_w2_strips_kernel', 2, 'some' if some else None, 'count', 0, 'pairs'), port(b, rust, grid, 128, [*map(Slice, ['codes', 'scales', 'starts', 'active', 'count']), *mine, Slice('pairs'), *([] if inner else [k]), width, Slice('counts'), *(([Slice('some')] if some else EMPTY) if rust.endswith('_masked') else [])], codes=16, pairs=16), \
            ('counts', 'work_', 'counters_'), it.links


down('down_tiles_16_1152', 1152, [dict(m=4), dict(m=20, pool=6), dict(m=1, grid=20)])
down('down_tiles_16_1152_masked', 1152, [dict(m=4), dict(m=20, pool=6, some=2), dict(m=2, grid=20, some=1)], early=ALONE)
down('down_tiles_16_chunked', None, [dict(m=4, k=1152), dict(m=20, pool=6, k=1152), dict(m=1, k=2304)])
down('down_tiles_32_chunked', None, [dict(m=4, k=1152), dict(m=36, pool=6, k=1152), dict(m=1, k=2304)])


@test('up_tiles_16_masked', cases=[dict(m=9), dict(m=22, pool=7, parts=[0]), dict(m=22, pool=7, parts=[1]), dict(m=2, grid=20)], seeds=1, flips=16)
def _(rng, m, grid=5, parts=(0, 1), k=64, **more):
    """The first layers of the experts that are in memory, and those of the others. The original gets a launch for each expert that ours takes."""
    it = Experts(rng, m, k, HIDDEN, **more); pairs = 6 * m; b = it.b; it.layer('w1', 's1', 'o1', k, HIDDEN); it.layer('w3', 's3', 'o3', k, HIDDEN); theirs, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3'); b['starts'][it.n:] = pairs; del b['s1_starts'], b['s3_starts']
    cold = rng.random(it.n) < 0.4; cold[:2] = 0, 1; state = np.zeros(16, np.uint32); state[12] = cold.sum(); outs = ['codes', 'scales']
    for e in b['active'][:it.n][cold]: state[e >> 5] |= np.uint32(1 << (e & 31))
    b |= dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, HIDDEN // 32)), codes=junk(rng, (pairs, k), np.uint8), scales=junk(rng, (pairs, k // 32), np.uint8), cold=state, counts=np.zeros(2, np.uint32), one=np.ones(1, np.uint32), theirs=np.zeros(it.n, np.uint32)); common = ['x', 'xs', 'rows', 'shares']
    cpp = [Call('rt_moe_tc_decode_w1w3_kernel<1>', grid, 128, [*common, At('starts', 4 * i), At('active', 4 * i), *theirs, *outs, HIDDEN, k, 'one', At('theirs', 4 * i)]) for i in range(it.n) if cold[i] in parts]
    return b, cpp, [port(b, 'up_tiles_16_masked', grid, 128, [*map(Slice, [*common, 'starts', 'active']), *mine, *map(Slice, outs), k, Slice('count'), Slice('counts', 1, 4 * part), Slice('cold'), part], x=16) for part in parts], ('counts', 'theirs'), it.links


def split(name, cases, zeroed=False, waves=False, **how):
    """All three layers in one launch. The words that count aren't those of the original, and the test says what they have to be at the end. Most kernels leave zeros for the next launch where they count what is ready, and those that begin with zeros leave it to others.
    A launch takes tasks until there are none, for an expert 144 strips of the first two layers and 160 tiles of the last one. The test begins behind most of them, as if other blocks had done them."""
    @test(name, cases=cases, early=ALONE, handover='a warp counts a strip once its results are written, and who reads them has seen the number, with acquire and release', **dict(seeds=1, flips=4) | how)
    def _(rng, m, grid=4, some=1, up=112, down=100, second=False, **more):
        fours = waves and grid == 96; it = Slots(rng, m, 1152, pool=6 * m if fours else 6, **more); b = it.b; pairs, n = it.pairs, it.n; rows = np.diff(b['starts'][:n + 1].astype(int)); picked = np.sort(np.argsort(-rows, kind='stable')[:some]); groups = int((-(-rows[picked] // 8)).sum()); strips, tiles = 144 * groups, 160 * groups
        b |= dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), codes=fp8(rng, (pairs, 1152)), scales=scales(rng, (pairs, 36)), sums=junk(rng, (pairs, HIDDEN), np.float32), some=np.concatenate([picked, np.full(384 - some, 9999)]).astype(np.uint32), number=np.array([some], np.uint32))
        # In waves a ticket is for four tasks. The first two tasks of a block, or four, are its own. Only the first 16 of the 96 blocks run then. One block does all, as any number of them does.
        own, theirs = (384, 64) if fours else (2 * grid,) * 2; tasks = np.arange(tiles); left = tasks[(tasks >= theirs) & (tasks < own + down)]; ready = np.bincount(np.arange(up // 4) // 36, minlength=groups); done = np.bincount(left // 160, minlength=groups); per = 4 if fours else 1
        b['work_'][:2] = up, own + down - theirs; b['counts'] = np.array([up // per, down // per], np.uint32); b['counters_'][0, :groups] = ready; first = 96 * second; words = np.zeros(3648, np.uint32); ups = rng.integers(0, 2 ** 30, 3456) * 4; words[192:] = ups; words[first:first + groups] = ready
        if zeroed: words[96 * (not second):][:96] = 5  # The other launch has these.
        else: words[:groups][done == 160] = 0; words[96:96 + groups] = done % 160  # Who does the last tile of a group leaves zeros.
        after = words.copy(); after[192 + up // 4:192 + 36 * groups] += 4; after[first:first + groups] = 36 if zeroed else 0
        if not zeroed: after[96:192] = 0
        b['counters'] = expects(words, (0, after)); _, mine = it.tables('w1', 's1', 'o1', 'w3', 's3', 'o3', 'w2', 's2', 'o2')
        return b, it.launch('rt_split_experts_kernel', theirs // 2, 'some', 'number', 0, 'sums'), \
            port(b, name, grid, 128, [*map(Slice, ['x', 'xs', 'rows', 'shares', 'starts', 'active', 'some', 'number']), *mine, Slice('codes'), Slice('scales'), Slice('sums'), Slice('counts'), Slice('counters', 3648 - first, 4 * first)], memory=44032, x=16, xs=4, **dict(only=range(16)) if fours else {}), ('counts', 'work_', 'counters_'), it.links


for name in 'early', 'staged', 'unrolled', 'reuse': split('split_experts_1152_' + name, [dict(m=3), dict(m=2, grid=1)] + [dict(m=11, up=256, down=260)] * (name == 'early'))
split('split_experts_1152_precleared', [dict(m=3), dict(m=2, second=True), dict(m=2, grid=1)], zeroed=True); split('split_experts_1152_stride', [dict(m=3, kinds=('packed',)), dict(m=1, kinds=('packed',), grid=1), dict(m=1, kinds=('packed', 'mixed'), some=2, up=256, down=260)])
# Blocks take four tasks at once if there are 96 of them and at least eight experts.
WAVES = dict(m=2, grid=96, some=8, up=1120, down=752, kinds=('packed',)); split('split_experts_1152_group4', [WAVES, dict(m=2, grid=1)], waves=True, flips=2); split('split_experts_1152_group4_precleared', [WAVES, dict(m=2, grid=1)], zeroed=True, waves=True, flips=2)


@test('add_experts_direct', cases=[dict(), dict(m=1), dict(m=16, shared=False), dict(m=3, failed=1)], seeds=1, handover=SENT, early=ALONE)
def _(rng, shared=True, m=5, width=HIDDEN, **ring):
    """`rt_tp2_combine_tx_begin_kernel` waits for a free send buffer, and then the sums go there. The original has a row's experts after one another, so it gets them in this order."""
    r = Ring(rng, send=4 * m * width, receive=64, aux=64, **ring); r.write(r.state, 192, r.seq); r.write(r.state, 200, r.slot(r.seq), OPS['two'], m, dtype=np.uint32); b = r.buffers(waves=counters(20))
    b |= dict(pairs=floats(rng, (6 * m, width)), of=rng.permutation(6 * m).reshape(m, 6).astype(np.int32), fault=np.zeros(1, np.uint32), begun=np.zeros(2, np.uint64)); b['pairs'][b['of'][0], 0] = [2**25, 1, -(2**25), 2, 0, 0]; b['sorted'] = b['pairs'][b['of'].reshape(-1)]
    # Our first block to come notes in the state that it asks for the buffer, and that it is free. The original's asks alone.
    if not r.state[20:24].any(): b['state'] = expects(b['state'], (224, np.array([r.seq + 1] * 2, np.uint64)))
    if shared: b['shared'] = floats(rng, (m, width))
    op, flags = OPS['sum'], 5; tx = Struct('QQII', 'control', 'state', op, flags); first = 'shared' if shared else None
    cpp = [Call('rt_tp2_combine_tx_begin_kernel', 1, 32, ['fault', 'begun', tx]), Call('rt_tp2_canonical_combine_f32_kernel<true>', (width // 128, m), 32, [first, 'sorted', None, m, width, False, 'begun', 0, 0, None, True, 'begun', tx])]
    return b, cpp, port(b, 'add_experts_direct', (5, m), 256, [Slice('pairs'), Slice('of'), *([Slice('shared')] if shared else EMPTY), m, 6 * m, Slice('control', 1), Slice('state', 1), Slice('waves', 1), Slice('slab'), op, flags], pairs=16, shared=16), ('begun',), dict(state=r.links)


@test('publish_forecast', cases=[dict(m=1), dict(m=9), dict(m=16)])
def _(rng, m):
    """Each row's six experts, the best one first. The original's kernel for the router sorts them by number, so here a better one always has a lower number."""
    b = gate(rng, m, 'F32') | dict(words=junk(rng, 97, np.uint32), weights=junk(rng, (m, 6), np.float32)); b['bias'][~np.isfinite(b['bias'])] = 0; sums = b['scores'] + b['bias']; b['scores'][sums > 30] = 1
    for row in range(m): best = np.sort(np.argsort(-sums[row], kind='stable')[:6]); b['scores'][row, best] = 40 - np.arange(6, dtype=np.float32) - b['bias'][best]
    b['weights'] = spared(b['weights']); b['words'] = expects(b['words'], (0, np.uint32(m)))
    return b, Call('rt_router_topk6_canonical_kernel', m, 32, ['scores', 'bias', DTYPE['F32'], At('words', 4), 'weights', m, None, 0, None, 0, None, 0, 1]), port(b, 'publish_forecast', 1, 256, [Slice('scores'), Slice('bias'), Slice('words'), m])


DOOR = 'the CPU side of the original reads another layout, so the test says what ours has to find'


def door(rng, n, cold, waits=None, records=False, ready=384, layer=23, asked=2):
    """Which active experts are in memory, and which the CPU has to read. The maps, the numbers, the bits of the cold ones and the zeros are those of the original. Its doorbell has the bits right before the words that say how many there are, as `cold_state` does.
    With `waits` a wait for the CPU comes after that, which has answered already, or it is the kernel that asks and waits, and leaves nothing else. Then only what the CPU has to find is compared."""
    active = np.sort(rng.choice(384, n, replace=False)).astype(np.uint32); out = rng.choice(active, cold, replace=False); of = np.zeros(3 * 384, np.uint64); links = {}; word = np.uint32
    for e in (int(e) for e in active if e not in out): of[385 + 2 * e] = 4; links[8 * e] = links[3072 + 16 * e] = 'w', 0
    b = dict(active=np.concatenate([active, np.full(384 - n, 9999, word)]), actives=np.array([n], word), w=raw(rng, 64), w_of=of, seq=np.array([asked], np.uint64)) | {k: junk(rng, size, word) for k, size in dict(hot=384, chosen=384, work=4, ready=384, ids=384, needs=1).items()} | dict(fault=np.zeros(1, word))
    # The number of our request is that of the cold experts: where ours notes it, the original has how many it must read from the drive.
    bell = junk(rng, 1600 + 64 * 386 if records else 800, word); bell[:8] = max(cold - 1, 0), cold, 0, 9, 9, 100, 200, 2 ** 32 - 3; base = 1600 + (int(bell[7]) & 63) * 386 if records else 392
    if cold: its = [(0, word(cold)), (12, np.array([layer, n], word)), (24, word(201)), (32, active)]
    else: its = [(4 * base, active), (4 * base + 1536, np.array([layer, n], word)), (3112, word(int(bell[778]) + n & UNSET)), (20, word(101)), (28, word(2 ** 32 - 2))]
    state = np.zeros(1024, word); at = 384 + 128 * (asked + 1 & 3) + 80; state[at // 4:at // 4 + 16] = junk(rng, 16, word); state[32] = asked + 1; state = expects(state, (at + 60, word(0)), *([] if cold else [(at, np.zeros(12, word))])); state.spared = [(0, at), (at + 64, 4096 - at - 64)]
    b |= dict(door=expects(bell, *its), bell=state) | {k: spared(b[k]) for k in ('ids', 'needs', 'seq', 'fault')}
    if waits == 'asks': state.expected = []; state.spared = [(0, 4096)]; b |= {k: spared(b[k]) for k in ('hot', 'chosen', 'work', 'ready')}
    if not ready: b['ready'] = spared(b['ready'])
    cpp = [Call('rt_tp2_split_hot_cold_csr_kernel', 1, 256, ['active', None, None, None, 'actives', 'w_of', None, 'hot', 'chosen', 'ids', At('bell', at + 56), At('bell', at + 48), At('bell', at + 52), 'needs', None, 'work', 'bell', 'seq', 5, layer, 0, 0, 0, False, None, 0, 1000, None, None, None, 0.0, 'ready'])]
    first = [Slice('active'), Slice('actives'), Slice('w_of', 384, 3072), Slice('door')]; port_ = [port(b, 'doorbell_ring_cold_v2', 1, 32, [*first, Slice('bell', 16, at), Slice('work'), Slice('ready', ready), Slice('hot'), Slice('chosen'), layer])]
    if waits: cpp.append(Call('rt_tp2_wait_cold_kernel', 1, 32, ['bell', 'seq', 'needs', At('bell', at + 48), 'fault', 1000, None, None, None, None, None]))
    if waits == 'after': port_.append(port(b, 'doorbell_wait_done', 1, 32, [Slice('door'), Slice('bell', 16, at), *EMPTY, 1000]))
    return b, cpp, [port(b, 'doorbell_wait_cold', 1, 32, [*first, layer, *EMPTY, 1000])] if waits == 'asks' else port_, (), dict(w_of=links)


ASKS = [dict(n=30, cold=5), dict(n=30, cold=0), dict(n=30, cold=0, records=True), dict(n=384, cold=200), dict(n=1, cold=1), dict(n=60, cold=60, records=True)]
test('doorbell_ring_cold_v2', cases=[*ASKS, dict(n=31, cold=3, ready=0)], order=DOOR, bells={'bell+0': 'door+0'})(door)
test('doorbell_wait_done', cases=ASKS[:2], seeds=1, order=DOOR, bells={'bell+0': 'door+0'})(lambda rng, **how: door(rng, waits='after', **how))
test('doorbell_wait_cold', cases=ASKS, order=DOOR, bells={'bell+0': 'door+0'})(lambda rng, **how: door(rng, waits='asks', **how))


FAILED = dict(order=DOOR, bells={'bell+136': 'door+8'})


def waited(rng, name, cold, doorbell, words, count, args, spins, alone, asks=True):
    """`rt_tp2_wait_cold_kernel`, which has its own doorbell and notes a fault in ours too, and our kernel. Both have the number of experts at `count`."""
    r = Ring(rng, send=64, receive=64, aux=64, world=2); word = np.uint32; bell = np.zeros(1024, word); bell[32] = words['door'][1]
    b = words | dict(control=np.array(r.control), bell=spared(bell), needs=np.array([cold > 0], word), seq=np.array([int(words['door'][0]) + asks], np.uint64))
    return b, Call('rt_tp2_wait_cold_kernel', 1, 32, [doorbell, 'seq', 'needs', count, At('door', 8), spins, None if alone else At('control', 28), None, None, None, None]), port(b, name, 1, 32, [*args, *(EMPTY if alone else [Slice('control', 1)]), spins])


@test('doorbell_wait_done, faults', cases=[dict(), dict(cold=0), dict(cold=0, fault=2), dict(fault=2, answered=False), dict(fault=2), dict(fault=5, alone=True), dict(answered=False), dict(answered=False, spins=1, alone=True)], **FAILED)
def _(rng, cold=3, fault=0, answered=True, spins=50, alone=False):
    """A read has failed, or takes too long. Then no expert that isn't in memory may be computed, and the ring stops."""
    state, bell = junk(rng, 16, np.uint32), junk(rng, 800, np.uint32); state[12:14] = cold, 7; bell[:3] = 7, 6 + answered, fault
    return waited(rng, 'doorbell_wait_done', cold, 'bell', dict(door=bell, cold_state=state), At('cold_state', 48), [Slice('door'), Slice('cold_state')], spins, alone, asks=False)


@test('doorbell_wait_cold, faults', cases=[dict(fault=2), dict(), dict(alone=True, spins=1), dict(n=0), dict(n=385), dict(n=385, fault=2)], **FAILED)
def _(rng, n=30, fault=0, spins=50, alone=False, layer=23):
    """The same for the kernel that asks and waits, behind which all active experts are computed. It also refuses a number of them that can't be."""
    word = np.uint32; active = rng.permutation(384).astype(word); bell = junk(rng, 800, word); bell[:8] = 6, 6, fault, 9, 9, 100, 200, 5; its = [(32, active[:n])] if n else []
    if not fault and 0 < n < 385: its += [(0, word(7)), (12, np.array([layer, n], word)), (24, word(201))]
    b = dict(door=expects(bell, *its), active=active, actives=np.array([n], word), w_of=np.zeros(3 * 384, np.uint64))
    return waited(rng, 'doorbell_wait_cold', 1, 'bell' if fault or 0 < n < 385 else None, b, At('actives', 0), [Slice('active'), Slice('actives'), Slice('w_of', 384, 3072), Slice('door'), layer], spins, alone)


if __name__ == '__main__':
    if ONLY_STRANGE: sys.argv[1:] = sys.argv[2:] or ['']  # A part of every name.
    main('moe')
